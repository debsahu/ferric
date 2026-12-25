//! Clean-room pure-Rust GINE/MPNN ¹H and ¹³C NMR chemical shift predictor & `FERRIC_NMRGNN_V1`
//! compact quantized binary codec.
//!
//! Provenance & References:
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 ("Rapid prediction of NMR spectral
//!   properties with quantified uncertainty").
//! - Hu, W.; Liu, B.; Gomes, J.; Zitnik, M.; Liang, P.; Pande, V.; Leskovec, J. *ICLR* **2020**
//!   ("Strategies for Pre-training Graph Neural Networks", GINE convolution with edge features).
//! - Xu, K.; Hu, W.; Leskovec, J.; Jegelka, S. *ICLR* **2019** ("How Powerful are Graph Neural
//!   Networks?", GIN / Jumping Knowledge readout).
//! - Ba, J. L.; Kiros, J. R.; Hinton, G. E. *arXiv:1607.06450* **2016** (Layer Normalization).
//! - Ramachandran, P.; Zoph, B.; Le, Q. V. *arXiv:1710.05941* **2017** (SiLU / Swish activation).
//! - Nix, D. A.; Weigend, A. S. *IEEE ICNN* **1994** & Lakshminarayanan, B.; Pritzel, A.;
//!   Blundell, C. *NeurIPS* **2017** (Heteroscedastic dual-head `(mu, sigma)` Deep Ensembles).
//! - Kamlet, M. J.; Abboud, J.-L. M.; Abraham, M. H.; Taft, R. W. *J. Org. Chem.* **1983**, 48,
//!   2877–2887 (Kamlet-Taft solvatochromic parameters `pi*`, `alpha`, `beta`).
//! - Abraham, M. H. *Chem. Soc. Rev.* **1993**, 22, 73–83 & Marcus, Y. *Chem. Soc. Rev.* **1993**,
//!   22, 409–416 (Solute/solvent hydrogen-bonding scales and physicochemical properties).
//! - Reichardt, C.; Welton, T. *Solvents and Solvent Effects in Organic Chemistry*, 4th ed.;
//!   Wiley-VCH: Weinheim, **2011** (Dielectric constants `eps_r` and solvatochromic scales).
//!   Note: sample concentration, temperature, and trace water/acid are unmodelled.

use crate::chem_analyt::{is_metal_element, AnalytMol, BondStereoTag};
use crate::torsion_db::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

/// Input node feature width per heavy atom (V1).
pub const NODE_FEAT_DIM: usize = 44;
/// Input edge feature width per directed heavy-atom bond (V1).
pub const EDGE_FEAT_DIM: usize = 14;
/// Input node feature width per heavy atom (V2: V1 + X-H classes, chelates, topology).
pub const NODE_FEAT_DIM_V2: usize = 92;
/// Separate T25.1 intramolecular H-bond node feature width (ring closure, counts, RAHB, pKa/pKb proxies).
pub const HBOND_FEAT_DIM: usize = 16;
/// Input node feature width per heavy atom (V2 + T25.1 H-bond block).
pub const NODE_FEAT_DIM_V2_HBOND: usize = NODE_FEAT_DIM_V2 + HBOND_FEAT_DIM;
/// Input edge feature width per directed heavy-atom bond (V2: V1 + amide/ester/exo/arom-arom).
pub const EDGE_FEAT_DIM_V2: usize = 18;
/// Solvent conditioning one-hot width.
pub const SOLVENT_DIM: usize = 7;
/// Missing-flagged continuous solvent physics width (`[solvent_missing, eps_log_norm, alpha, beta, pi_star]`).
pub const SOLVENT_PHYS_DIM: usize = 5;
/// Total T25.1 solvent conditioning width (`SOLVENT_DIM + SOLVENT_PHYS_DIM`).
pub const SOLVENT_TOTAL_DIM_T25_1: usize = SOLVENT_DIM + SOLVENT_PHYS_DIM;

/// Security / DoS safety bounds for graph inference and model deserialization.
pub const MAX_ATOMS: usize = 512;
pub const MAX_BONDS: usize = 2048;
pub const MAX_BUNDLE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_LAYERS: usize = 16;
pub const MAX_HIDDEN_DIM: usize = 512;
pub const MAX_EDGE_DIM: usize = 256;
pub const MAX_ENSEMBLE_MEMBERS: usize = 16;
pub const MAX_METADATA_BYTES: usize = 1024 * 1024;

/// Layer normalization numerical stability epsilon.
pub const LAYER_NORM_EPS: f32 = 1e-5;
/// Minimum positive standard deviation floor (ppm) for softplus readout.
pub const SIGMA_FLOOR: f32 = 1e-3;

/// Per-atom `(mu, sd)` prediction vectors for simultaneous `(13C, 1H)` dual-head GNN forward passes.
pub type DualHeadShiftPairs = (Vec<(f64, f64)>, Vec<(f64, f64)>);

/// Simultaneous `(13C, 1H, scaffold_hash)` predictions returned by ensemble dual-head inference.
pub type DualHeadAtomPredictions = (
    Vec<AtomShiftPrediction>,
    Vec<AtomShiftPrediction>,
    Option<u64>,
);

/// Compact quantized model bundle magic header and format versions.
pub const FERRIC_NMRGNN_MAGIC: &[u8; 8] = b"FNMRGN01";
pub const FERRIC_NMRGNN_VERSION: u32 = 1;
pub const FERRIC_NMRGNN_VERSION_V2: u32 = 2;
const HEADER_BYTES: usize = 52;
const FLAG_WEIGHTS_TRAINED: u32 = 1;
const V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD: u8 = 1 << 0;
const V2_ENSEMBLE_FLAG_HAS_XH_HEAD: u8 = 1 << 1;
const V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS: u8 = 1 << 2;
const V2_ENSEMBLE_FLAG_HAS_COMPACT_VN: u8 = 1 << 3;
const V2_ENSEMBLE_FLAGS_KNOWN: u8 = V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD
    | V2_ENSEMBLE_FLAG_HAS_XH_HEAD
    | V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS
    | V2_ENSEMBLE_FLAG_HAS_COMPACT_VN;

/// Maximum bottleneck rank permitted for optional V2 compact VirtualNode readout blocks.
pub const MAX_VN_RANK: usize = 128;

/// Canonical solvent class names indexed `0..SOLVENT_DIM`.
pub const SOLVENT_NAMES: [&str; SOLVENT_DIM] = [
    "CDCl3",
    "DMSO-d6",
    "CD3OD",
    "D2O",
    "Acetone-d6",
    "C6D6",
    "Other",
];

/// Names of the 5 missing-flagged solvent physics channels (`SOLVENT_PHYS_DIM`).
pub const SOLVENT_PHYS_NAMES: [&str; SOLVENT_PHYS_DIM] = [
    "solvent_missing",
    "eps_log_norm",
    "alpha",
    "beta",
    "pi_star",
];

fn normalize_solvent_str(raw: &str) -> String {
    let base = raw
        .trim()
        .to_ascii_lowercase()
        .replace('₀', "0")
        .replace('₁', "1")
        .replace('₂', "2")
        .replace('₃', "3")
        .replace('₄', "4")
        .replace('₅', "5")
        .replace('₆', "6")
        .replace('₇', "7")
        .replace('₈', "8")
        .replace('₉', "9")
        .replace('\u{2013}', "-")
        .replace("cd3od/d4", "cd3od")
        .replace("v/v", " ")
        .replace("w/w", " ")
        .replace("w/v", " ")
        .replace("v/w", " ");

    // Replace "w/" ("with") when preceded by start or non-alphanumeric (e.g. "cdcl3 w/ 0.03% tms").
    let bytes = base.as_bytes();
    let mut cleaned = String::with_capacity(base.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len()
            && bytes[i] == b'w'
            && bytes[i + 1] == b'/'
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            cleaned.push_str("with ");
            i += 2;
        } else {
            let ch = base[i..].chars().next().unwrap();
            cleaned.push(ch);
            i += ch.len_utf8();
        }
    }
    cleaned
}

fn has_word_token(s: &str, token: &str) -> bool {
    let bytes = s.as_bytes();
    let tbytes = token.as_bytes();
    if tbytes.is_empty() || bytes.len() < tbytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = s[start..].find(token) {
        let idx = start + rel;
        let end = idx + tbytes.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn has_non_canonical_solvent_keyword(s: &str) -> bool {
    s.contains("c6d5cl")
        || s.contains("c6h5cl")
        || s.contains("chlorobenzene")
        || s.contains("bromobenzene")
        || s.contains("fluorobenzene")
        || s.contains("iodobenzene")
        || s.contains("nitrobenzene")
        || s.contains("dichlorobenzene")
        || s.contains("toluene")
        || s.contains("cd3cn")
        || s.contains("acetonitrile")
        || s.contains("pyridine")
        || s.contains("cd2cl2")
        || s.contains("dichloromethane")
        || s.contains("thf")
        || s.contains("tetrahydrofuran")
        || s.contains("dioxane")
        || s.contains("trifluoroacetic")
        || s.contains("tfa")
        || s.contains("nitromethane")
        || s.contains("dmf")
        || s.contains("dimethylformamide")
        || s.contains("ccl4")
        || s.contains("tetrachloroethane")
        || s.contains("hexafluoroacetone")
        || s.contains("acetylacetone")
        || s.contains("fluoroacetone")
        || s.contains("chloroacetone")
        || s.contains("bromoacetone")
}

fn has_d2o_keyword(s: &str) -> bool {
    s.contains("d2o")
        || s.contains("2h2o")
        || s.contains("deuterium oxide")
        || s.contains("deuteriumoxide")
        || s.contains("deuterated water")
        || s.contains("heavy water")
        || s.contains("water-d2")
}

fn has_protic_water_keyword(s: &str) -> bool {
    if has_word_token(s, "h2o") {
        return true;
    }
    if has_word_token(s, "water") {
        let stripped = s
            .replace("heavy water", " ")
            .replace("deuterated water", " ")
            .replace("water-d2", " ");
        return has_word_token(&stripped, "water");
    }
    false
}

fn canonical_class_mask_with_policy(s: &str, legacy_v0192_h2o_as_d2o: bool) -> u8 {
    let mut mask = 0u8;
    if s.contains("cdcl3")
        || s.contains("chcl3")
        || s.contains("ccl3d")
        || s.contains("chloroform")
        || s.contains("trichloromethane")
    {
        mask |= 1 << 0;
    }
    if s.contains("dmso")
        || s.contains("dimethylsulfoxide")
        || s.contains("dimethylsulphoxide")
        || s.contains("dimethyl sulfoxide")
        || s.contains("dimethyl sulphoxide")
        || s.contains("(cd3)2so")
        || s.contains("(ch3)2so")
        || s.contains("cd3socd3")
        || s.contains("me2so")
        || has_word_token(s, "dmco-d6")
    {
        mask |= 1 << 1;
    }
    if s.contains("cd3od")
        || s.contains("cd4o")
        || s.contains("meod")
        || s.contains("methanol")
        || s.contains("cd3oh")
        || s.contains("ch3od")
        || s.contains("ch3oh")
        || has_word_token(s, "meoh")
    {
        mask |= 1 << 2;
    }
    if legacy_v0192_h2o_as_d2o {
        if has_d2o_keyword(s) || has_protic_water_keyword(s) {
            mask |= 1 << 3;
        }
    } else if has_d2o_keyword(s) && !has_protic_water_keyword(s) {
        mask |= 1 << 3;
    }
    if s.contains("acetone")
        || s.contains("(cd3)2co")
        || s.contains("cd3cocd3")
        || has_word_token(s, "cd3cocd")
        || s.contains("propanone-d6")
    {
        mask |= 1 << 4;
    }
    if s.contains("c6d6")
        || s.contains("c6h6")
        || s.contains("deuterobenzene")
        || has_word_token(s, "benzene")
    {
        mask |= 1 << 5;
    }
    mask
}

fn canonical_class_mask(s: &str) -> u8 {
    canonical_class_mask_with_policy(s, false)
}

fn split_mixture_components(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut paren_depth = 0usize;
    for i in 0..bytes.len() {
        let b = bytes[i];
        if b == b'(' {
            paren_depth += 1;
            continue;
        }
        if b == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            continue;
        }
        let is_non_numeric_colon = b == b':'
            && !(i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit());
        // Commas at top level split distinct mixture/additive parts (e.g. "CDCl3, TMS" or
        // "CDCl3, CD3OD"), whereas parenthetical alias lists "(DMSO-D6, C2D6SO)" and IUPAC
        // locants "1,2-dichlorobenzene" must not fragment a single solvent.
        let is_top_level_list_comma = b == b','
            && paren_depth == 0
            && !(i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit());
        if matches!(b, b'+' | b'/' | b'&' | b';') || is_non_numeric_colon || is_top_level_list_comma
        {
            parts.push(s[start..i].trim());
            start = i + 1;
        }
    }
    parts.push(s[start..].trim());
    parts.into_iter().filter(|p| !p.is_empty()).collect()
}

fn is_reference_additive_part(part: &str) -> bool {
    (has_word_token(part, "tms")
        || has_word_token(part, "tetramethylsilane")
        || has_word_token(part, "dss")
        || has_word_token(part, "tsp"))
        && canonical_class_mask(part) == 0
        && !has_non_canonical_solvent_keyword(part)
}

fn is_pure_aqueous_part(part: &str) -> bool {
    !has_non_canonical_solvent_keyword(part)
        && !part.contains("h2so4")
        && !part.contains("sulfuric")
        && !part.contains("h3po4")
        && !part.contains("phosphoric")
        && (canonical_class_mask(part) & !(1 << 3)) == 0
        && (has_d2o_keyword(part) || has_protic_water_keyword(part))
}

fn solvent_to_index_impl(solvent: Option<&str>, legacy_v0192_h2o_as_d2o: bool) -> usize {
    let Some(raw) = solvent else {
        return 6;
    };
    let s = normalize_solvent_str(raw);
    if s.is_empty() {
        return 6;
    }

    // Explicit mixture delimiters (`+`, `/`, `&`, `;`, or non-ratio `:`):
    // map to Other (6), except pure deuterated-water D2O synonyms (which map to D2O = 3)
    // and single solvents paired with an internal NMR reference additive (e.g. TMS/DSS/TSP).
    let raw_parts = split_mixture_components(&s);
    let parts: Vec<&str> = raw_parts
        .into_iter()
        .filter(|p| !is_reference_additive_part(p))
        .collect();
    if parts.len() >= 2 {
        if !legacy_v0192_h2o_as_d2o && has_protic_water_keyword(&s) {
            return 6;
        }
        let mut all_d2o = true;
        for part in &parts {
            if has_non_canonical_solvent_keyword(part)
                || canonical_class_mask_with_policy(part, legacy_v0192_h2o_as_d2o) != (1 << 3)
            {
                all_d2o = false;
                break;
            }
        }
        return if all_d2o { 3 } else { 6 };
    }

    if has_non_canonical_solvent_keyword(&s) {
        return 6;
    }

    let mask = canonical_class_mask_with_policy(&s, legacy_v0192_h2o_as_d2o);
    if mask.count_ones() == 1 {
        mask.trailing_zeros() as usize
    } else {
        6
    }
}

/// Map a solvent string to one of the 7 canonical solvent class indices (`v0.19.3+` semantics).
///
/// Indices:
/// `0 = CDCl3`, `1 = DMSO-d6`, `2 = CD3OD`, `3 = D2O`, `4 = Acetone-d6`, `5 = C6D6`, `6 = Other`.
///
/// Pure deuterated water (`D2O`, `2H2O`, `heavy water`, `deuterated water`, `water-d2`) maps to
/// `3 = D2O`, while protic aqueous `H2O/D2O` mixtures (e.g. `90% H2O / 10% D2O`) and protic `H2O`
/// map to `6 = Other` (carrying aqueous bulk descriptors under `"H2O/D2O"` in `solvent_to_physics`).
pub fn solvent_to_index(solvent: Option<&str>) -> usize {
    solvent_to_index_impl(solvent, false)
}

/// Legacy `v0.19.2` solvent index mapping where protic `H2O`/`water` and `90% H2O/10% D2O`
/// mapped to index `3` (`D2O`), preserved for backwards-compatible inference on `v0.19.2` bundles
/// (`has_solvent_physics == false`).
pub fn solvent_to_index_legacy_v0192(solvent: Option<&str>) -> usize {
    solvent_to_index_impl(solvent, true)
}

/// Model-version-gated solvent index lookup (`v0.19.3+` when `has_solvent_physics == true`,
/// legacy `v0.19.2` index when `has_solvent_physics == false`).
pub fn solvent_to_index_for_model(solvent: Option<&str>, has_solvent_physics: bool) -> usize {
    solvent_to_index_impl(solvent, !has_solvent_physics)
}

/// Canonical solvent label for a `solvent_idx` (`0..SOLVENT_DIM`).
pub fn solvent_name_from_index(idx: usize) -> &'static str {
    SOLVENT_NAMES.get(idx).copied().unwrap_or("Other")
}

/// Physically grounded bulk solvent descriptors with explicit missing-metadata flag.
///
/// Sources (298 K / 25 C bulk solvent scales; sample concentration, temperature, and trace
/// water/acid are unmodelled):
/// - Kamlet, M. J.; Abboud, J.-L. M.; Abraham, M. H.; Taft, R. W. *J. Org. Chem.* **1983**, 48, 2877–2887.
/// - Abraham, M. H. *Chem. Soc. Rev.* **1993**, 22, 73–83; Marcus, Y. *Chem. Soc. Rev.* **1993**, 22, 409–416.
/// - Reichardt, C.; Welton, T. *Solvents and Solvent Effects in Organic Chemistry*, 4th ed., **2011**.
///
/// When `solvent_missing` is `true` (absent, `"unknown"`, `"unreported"`, unquantified mixture,
/// non-solution, or unmapped solvent), all continuous physical descriptors are strictly `0.0`
/// (never invented or imputed).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolventPhysics {
    /// Canonical class index (`0..SOLVENT_DIM`).
    pub solvent_idx: usize,
    /// Stable canonical key (`"CDCl3"`, `"CD3CN"`, `"missing"`, `"other_unmapped"`, ...).
    pub canonical_key: &'static str,
    /// `true` when solvent metadata are absent/unknown/unmapped; continuous fields are zeroed.
    pub solvent_missing: bool,
    /// Relative dielectric constant `eps_r` (`0.0` when `solvent_missing`).
    pub eps_r: f32,
    /// Abraham / Kamlet-Taft hydrogen-bond donor acidity `alpha` (`0.0` when `solvent_missing`).
    pub alpha: f32,
    /// Abraham / Kamlet-Taft hydrogen-bond acceptor basicity `beta` (`0.0` when `solvent_missing`).
    pub beta: f32,
    /// Kamlet-Taft dipolarity/polarizability `pi*` (`0.0` when `solvent_missing`).
    pub pi_star: f32,
}

impl SolventPhysics {
    /// Missing-flagged zero descriptor (`solvent_missing = 1.0`, zero continuous values).
    pub const fn missing(solvent_idx: usize, canonical_key: &'static str) -> Self {
        Self {
            solvent_idx,
            canonical_key,
            solvent_missing: true,
            eps_r: 0.0,
            alpha: 0.0,
            beta: 0.0,
            pi_star: 0.0,
        }
    }

    /// Encode as `[solvent_missing, eps_log_norm, alpha, beta, pi_star]`.
    /// `eps_log_norm = ln(eps_r) / ln(80.0)` when `solvent_missing == false`, else `0.0`.
    pub fn to_feature_array(&self) -> [f32; SOLVENT_PHYS_DIM] {
        if self.solvent_missing || self.eps_r <= 0.0 {
            [1.0, 0.0, 0.0, 0.0, 0.0]
        } else {
            // Normalize dielectric constant logarithmically relative to water (~80) so nonpolar
            // (eps=2..5) and polar (eps=20..78) regimes retain resolution inside [0, 1].
            let eps_log_norm = (self.eps_r.ln() / 80.0f32.ln()).max(0.0);
            [0.0, eps_log_norm, self.alpha, self.beta, self.pi_star]
        }
    }
}

fn known_solvent_physics_from_idx(idx: usize) -> Option<SolventPhysics> {
    let (key, eps, alpha, beta, pi_star) = match idx {
        0 => ("CDCl3", 4.81, 0.44, 0.00, 0.58),
        1 => ("DMSO-d6", 46.7, 0.00, 0.76, 1.00),
        2 => ("CD3OD", 32.7, 0.98, 0.66, 0.60),
        3 => ("D2O", 78.4, 1.17, 0.47, 1.09),
        4 => ("Acetone-d6", 20.7, 0.08, 0.48, 0.71),
        5 => ("C6D6", 2.27, 0.00, 0.10, 0.59),
        _ => return None,
    };
    Some(SolventPhysics {
        solvent_idx: idx,
        canonical_key: key,
        solvent_missing: false,
        eps_r: eps,
        alpha,
        beta,
        pi_star,
    })
}

fn known_non_canonical_solvent_physics(s: &str) -> Option<SolventPhysics> {
    let (key, eps, alpha, beta, pi_star) = if s.contains("c2d2cl4")
        || s.contains("tetrachloroethane")
        || s.contains("tetrachloro-ethane")
        || s.contains("tetrachloro-ethanol")
    {
        ("C2D2Cl4", 8.42, 0.00, 0.00, 0.95)
    } else if s.contains("ccl4")
        || s.contains("tetrachloromethane")
        || s.contains("tetrachloro-methane")
        || s.contains("carbon tetrachloride")
    {
        ("CCl4", 2.24, 0.00, 0.00, 0.28)
    } else if s.contains("pyridine")
        || s.contains("pyridin")
        || s.contains("c5d5n")
        || s.contains("c5h5n")
    {
        ("Pyridine-d5", 12.4, 0.00, 0.64, 0.87)
    } else if has_word_token(s, "ethanol")
        || s.contains("c2d5od")
        || s.contains("cd3cd2od")
        || has_word_token(s, "etoh")
    {
        ("Ethanol", 24.5, 0.86, 0.75, 0.54)
    } else if s.contains("cd3cn")
        || s.contains("acetonitrile")
        || s.contains("ch3cn")
        || has_word_token(s, "mecn")
    {
        ("CD3CN", 35.9, 0.19, 0.40, 0.75)
    } else if s.contains("thf") || s.contains("tetrahydrofuran") {
        ("THF-d8", 7.58, 0.00, 0.55, 0.58)
    } else if s.contains("cd2cl2")
        || s.contains("ch2cl2")
        || s.contains("dichloromethane")
        || s.contains("methylene chloride")
        || s.contains("methylenchloride")
    {
        ("CD2Cl2", 8.93, 0.13, 0.10, 0.82)
    } else if s.contains("cyclohexane") || s.contains("c6d12") || s.contains("c6h12") {
        ("Cyclohexane", 2.02, 0.00, 0.00, 0.00)
    } else if s.contains("toluene") || s.contains("toluol") {
        ("Toluene-d8", 2.38, 0.00, 0.11, 0.54)
    } else if s.contains("dmf") || s.contains("dimethylformamide") {
        ("DMF-d7", 36.7, 0.00, 0.69, 0.88)
    } else if s.contains("dcood") || s.contains("formic acid") || s.contains("hcooh") {
        ("DCOOD", 51.1, 1.23, 0.38, 0.65)
    } else if s.contains("trifluoroacetic") || has_word_token(s, "tfa") || s.contains("tfa-d1") {
        ("TFA-d1", 8.55, 1.96, 0.00, 0.50)
    } else if s.contains("diethylether") || s.contains("diethyl ether") || s.contains("et2o") {
        ("Et2O", 4.33, 0.00, 0.47, 0.27)
    } else if s.contains("dioxane") {
        ("Dioxane", 2.21, 0.00, 0.37, 0.55)
    } else if s.contains("nitromethane") || s.contains("cd3no2") || s.contains("ch3no2") {
        ("CD3NO2", 35.9, 0.22, 0.06, 0.85)
    } else if !s.contains("dichlorobenzene")
        && !s.contains("trichlorobenzene")
        && !s.contains("hexachlorobenzene")
        && (s.contains("c6d5cl")
            || s.contains("c6h5cl")
            || has_word_token(s, "chlorobenzene")
            || s.contains("chlorobenzene-d"))
    {
        ("C6D5Cl", 5.62, 0.00, 0.07, 0.71)
    } else if has_word_token(s, "meoh") {
        ("MeOH", 32.7, 0.98, 0.66, 0.60)
    } else {
        return None;
    };
    Some(SolventPhysics {
        solvent_idx: 6,
        canonical_key: key,
        solvent_missing: false,
        eps_r: eps,
        alpha,
        beta,
        pi_star,
    })
}

fn is_explicitly_missing_solvent_str(s: &str) -> bool {
    if s.is_empty() || s.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if matches!(s, "-" | "?" | "n/a" | "na" | "none" | "null") {
        return true;
    }
    has_word_token(s, "unreported")
        || has_word_token(s, "unknown")
        || has_word_token(s, "unspecified")
        || s.contains("not reported")
        || s.contains("not specified")
        || has_word_token(s, "solid")
        || s.contains("cp-mas")
        || s.contains("cpmas")
        || has_word_token(s, "neat")
        || has_word_token(s, "or")
}

/// Map a solvent string to [`SolventPhysics`] (`solvent_missing`, `eps_r`, `alpha`, `beta`, `pi_star`)
/// without ever inventing continuous descriptors when metadata are absent, unknown, or unmapped.
pub fn solvent_to_physics(solvent: Option<&str>) -> SolventPhysics {
    let idx = solvent_to_index(solvent);
    let Some(raw) = solvent else {
        return SolventPhysics::missing(idx, "missing");
    };
    let s = normalize_solvent_str(raw);
    if is_explicitly_missing_solvent_str(&s) {
        return SolventPhysics::missing(idx, "missing");
    }
    if idx < 6 {
        return known_solvent_physics_from_idx(idx)
            .unwrap_or_else(|| SolventPhysics::missing(idx, "missing"));
    }

    let raw_parts = split_mixture_components(&s);
    let parts: Vec<&str> = raw_parts
        .into_iter()
        .filter(|p| !is_reference_additive_part(p))
        .collect();

    let non_water_mask = canonical_class_mask(&s) & !(1 << 3);
    if !has_non_canonical_solvent_keyword(&s)
        && non_water_mask == 0
        && !parts.is_empty()
        && parts.iter().all(|p| is_pure_aqueous_part(p))
        && known_non_canonical_solvent_physics(&s).is_none()
    {
        return SolventPhysics {
            solvent_idx: 6,
            canonical_key: "H2O/D2O",
            solvent_missing: false,
            eps_r: 78.4,
            alpha: 1.17,
            beta: 0.47,
            pi_star: 1.09,
        };
    }

    if parts.len() >= 2 {
        return SolventPhysics::missing(6, "mixture");
    }

    let mask = canonical_class_mask(&s);
    if mask.count_ones() >= 2 {
        return SolventPhysics::missing(6, "mixture");
    }

    if let Some(p) = known_non_canonical_solvent_physics(&s) {
        if mask != 0 {
            return SolventPhysics::missing(6, "mixture");
        }
        return p;
    }

    SolventPhysics::missing(6, "other_unmapped")
}

/// Return `true` when solvent metadata are absent/unknown/unmapped (no continuous physics available).
pub fn is_solvent_missing(solvent: Option<&str>) -> bool {
    solvent_to_physics(solvent).solvent_missing
}

/// Errors returned by `nmr_gnn` feature extraction, codec parsing, and inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NmrGnnError {
    /// Fail-closed guard: bundle is marked untrained and test opt-in was not enabled.
    UntrainedWeights,
    /// Nucleus ensemble contains zero members.
    EmptyEnsemble(&'static str),
    /// Molecule exceeds `MAX_ATOMS`.
    TooManyAtoms { count: usize, max: usize },
    /// Molecule exceeds `MAX_BONDS`.
    TooManyBonds { count: usize, max: usize },
    /// Bundle exceeds `MAX_BUNDLE_BYTES`.
    BundleTooLarge { bytes: usize, max: usize },
    /// Malformed header, truncated buffer, or out-of-range hyperparameters.
    InvalidFormat(String),
    /// SHA-256 payload digest verification failed.
    ChecksumMismatch { expected: String, actual: String },
    /// Tensor dimension mismatch.
    DimensionMismatch(String),
}

impl fmt::Display for NmrGnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UntrainedWeights => {
                write!(
                    f,
                    "GNN model weights are marked untrained (fail-closed refusal)"
                )
            }
            Self::EmptyEnsemble(nuc) => write!(f, "GNN ensemble for {nuc} has zero members"),
            Self::TooManyAtoms { count, max } => {
                write!(f, "Molecule atom count {count} exceeds MAX_ATOMS ({max})")
            }
            Self::TooManyBonds { count, max } => {
                write!(f, "Molecule bond count {count} exceeds MAX_BONDS ({max})")
            }
            Self::BundleTooLarge { bytes, max } => {
                write!(
                    f,
                    "GNN bundle size {bytes} exceeds MAX_BUNDLE_BYTES ({max})"
                )
            }
            Self::InvalidFormat(msg) => write!(f, "Invalid FERRIC_NMRGNN_V1 bundle: {msg}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "FERRIC_NMRGNN_V1 SHA-256 checksum mismatch: expected {expected}, got {actual}"
            ),
            Self::DimensionMismatch(msg) => write!(f, "GNN dimension mismatch: {msg}"),
        }
    }
}

impl std::error::Error for NmrGnnError {}

/// Deterministic heavy-atom molecular graph and solvent features for GINE shift inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGraphFeatures {
    pub num_atoms: usize,
    pub num_edges: usize,
    /// Row-major `[num_atoms * NODE_FEAT_DIM]` node feature matrix (`f32`).
    pub x_node: Vec<f32>,
    /// Directed edge pairs `[src, dst]` in `0..num_atoms` (two directed edges per heavy bond).
    pub edge_index: Vec<[usize; 2]>,
    /// Row-major `[num_edges * EDGE_FEAT_DIM]` edge feature matrix (`f32`).
    pub edge_attr: Vec<f32>,
    /// Canonical solvent index in `0..SOLVENT_DIM`.
    pub solvent_idx: usize,
    /// One-hot solvent vector of length `SOLVENT_DIM`.
    pub solvent_onehot: [f32; SOLVENT_DIM],
    /// `true` when solvent metadata are absent/unknown/unmapped (continuous descriptors zeroed).
    pub solvent_missing: bool,
    /// Missing-flagged solvent physics `[solvent_missing, eps_log_norm, alpha, beta, pi_star]`.
    pub solvent_physics: [f32; SOLVENT_PHYS_DIM],
    /// Mapping `heavy_idx -> original AnalytMol atom index`.
    pub from_mol: Vec<usize>,
    /// Reverse mapping `original AnalytMol atom index -> Some(heavy_idx)` (or `None` for protium `1H`).
    pub to_heavy: Vec<Option<usize>>,
    /// Element symbol for each heavy atom (`0..num_atoms`).
    pub heavy_elements: Vec<String>,
    /// Total attached protium (`1H`) count for each heavy atom (`0..num_atoms`).
    pub heavy_total_h: Vec<u8>,
}

#[derive(Debug, Clone)]
struct HeavyAtomInfo {
    el: String,
    charge: i8,
    total_h: u8,
}

#[derive(Debug, Clone)]
struct HeavyBondInfo {
    a: usize,
    b: usize,
    order: u8,
    aromatic: bool,
    stereo: BondStereoTag,
    orig_bond_idx: usize,
}

fn is_metal_like(el: &str) -> bool {
    el == "*" || is_metal_element(el)
}

fn detect_hapto(atoms: &[HeavyAtomInfo], bonds: &[HeavyBondInfo]) -> Vec<Option<usize>> {
    let n = atoms.len();
    let mut out = vec![None; n];
    let mut metal_of: HashMap<usize, Vec<usize>> = HashMap::new();
    for b in bonds {
        for &(m, x) in &[(b.a, b.b), (b.b, b.a)] {
            if is_metal_like(&atoms[m].el) && !is_metal_like(&atoms[x].el) && atoms[x].el != "H" {
                metal_of.entry(x).or_default().push(m);
            }
        }
    }
    if metal_of.is_empty() {
        return out;
    }
    for b in bonds {
        if let (Some(ma), Some(mb)) = (metal_of.get(&b.a), metal_of.get(&b.b)) {
            if let Some(&shared) = ma.iter().find(|m| mb.contains(m)) {
                out[b.a] = Some(shared);
                out[b.b] = Some(shared);
            }
        }
    }
    out
}

struct InvariantRingInfo {
    /// Distinct cycle lengths in `3..=15` (via shortest cycles per bond) for each heavy atom.
    atom_ring_sizes: Vec<Vec<usize>>,
    /// True when an atom belongs to >= 2 distinct cycles of size <= 7.
    atom_ring_fused: Vec<bool>,
    /// Minimum cycle length (3..=25) through each heavy bond.
    bond_min_ring: Vec<Option<usize>>,
}

struct DagPathCtx<'a> {
    target: usize,
    target_dist: usize,
    adj: &'a [Vec<(usize, usize)>],
    bonds: &'a [HeavyBondInfo],
    excluded_bond: usize,
    dist_u: &'a [usize],
    dist_v: &'a [usize],
}

fn enumerate_shortest_dag_paths(
    ctx: &DagPathCtx<'_>,
    cur: usize,
    depth: usize,
    path: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if cur == ctx.target {
        let mut sorted = path.clone();
        sorted.sort_unstable();
        out.push(sorted);
        return;
    }
    let next_depth = depth + 1;
    for &(nxt, e_idx) in &ctx.adj[cur] {
        if e_idx == ctx.excluded_bond || ctx.bonds[e_idx].order == 0 {
            continue;
        }
        if ctx.dist_u[nxt] == next_depth
            && ctx.dist_u[nxt].saturating_add(ctx.dist_v[nxt]) == ctx.target_dist
        {
            path.push(nxt);
            enumerate_shortest_dag_paths(ctx, nxt, next_depth, path, out);
            path.pop();
        }
    }
}

fn bfs_distances_and_counts(
    n: usize,
    start: usize,
    max_depth: usize,
    excluded_bond: usize,
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
) -> (Vec<usize>, Vec<u32>) {
    let mut dist = vec![usize::MAX; n];
    let mut paths = vec![0u32; n];
    let mut q = VecDeque::new();
    dist[start] = 0;
    paths[start] = 1;
    q.push_back(start);

    while let Some(cur) = q.pop_front() {
        let d = dist[cur];
        if d >= max_depth {
            continue;
        }
        let cur_paths = paths[cur];
        for &(nxt, e_idx) in &adj[cur] {
            if e_idx == excluded_bond || bonds[e_idx].order == 0 {
                continue;
            }
            if dist[nxt] == usize::MAX {
                dist[nxt] = d + 1;
                paths[nxt] = cur_paths;
                q.push_back(nxt);
            } else if dist[nxt] == d + 1 {
                paths[nxt] = paths[nxt].saturating_add(cur_paths).min(64);
            }
        }
    }
    (dist, paths)
}

fn compute_invariant_rings_and_bonds(
    n: usize,
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
) -> InvariantRingInfo {
    let mut atom_ring_mask = vec![0u16; n];
    let mut bond_min_ring = vec![None; bonds.len()];
    let mut small_cycles: HashSet<Vec<usize>> = HashSet::new();
    let mut force_ring_fusion = vec![false; n];

    for (bi, bond) in bonds.iter().enumerate() {
        if bond.order == 0 || bond.a >= n || bond.b >= n || bond.a == bond.b {
            continue;
        }
        let u = bond.a;
        let v = bond.b;
        let (dist_u, paths_u) = bfs_distances_and_counts(n, u, 24, bi, bonds, adj);
        let d = dist_u[v];
        if d == usize::MAX || d < 2 {
            continue;
        }
        let cyc_len = d + 1;
        bond_min_ring[bi] = Some(cyc_len);

        if cyc_len > 15 {
            continue;
        }

        let (dist_v, paths_v) = bfs_distances_and_counts(n, v, d, bi, bonds, adj);
        for x in 0..n {
            if dist_u[x].saturating_add(dist_v[x]) == d {
                atom_ring_mask[x] |= 1u16 << cyc_len;
            }
        }

        if cyc_len <= 7 {
            if paths_u[v] <= 32 {
                let mut found = Vec::new();
                let mut path = Vec::with_capacity(cyc_len);
                path.push(u);
                let ctx = DagPathCtx {
                    target: v,
                    target_dist: d,
                    adj,
                    bonds,
                    excluded_bond: bi,
                    dist_u: &dist_u,
                    dist_v: &dist_v,
                };
                enumerate_shortest_dag_paths(&ctx, u, 0, &mut path, &mut found);
                for cyc in found {
                    small_cycles.insert(cyc);
                }
            } else {
                // Bounded fallback for dense synthetic graphs with >32 tied shortest cycles:
                // still strictly permutation-invariant.
                for x in 0..n {
                    if dist_u[x].saturating_add(dist_v[x]) == d {
                        if paths_u[x].saturating_mul(paths_v[x]) >= 2 {
                            force_ring_fusion[x] = true;
                        } else {
                            // Unique shortest (u, v)-path passing through x: walk backwards to u and v.
                            let mut cyc = Vec::with_capacity(cyc_len);
                            cyc.push(x);
                            let mut cur = x;
                            while cur != u {
                                let target_d = dist_u[cur] - 1;
                                if let Some(&(nb, _)) = adj[cur].iter().find(|&&(nb, ei)| {
                                    ei != bi && bonds[ei].order > 0 && dist_u[nb] == target_d
                                }) {
                                    cyc.push(nb);
                                    cur = nb;
                                } else {
                                    break;
                                }
                            }
                            cur = x;
                            while cur != v {
                                let target_d = dist_v[cur] - 1;
                                if let Some(&(nb, _)) = adj[cur].iter().find(|&&(nb, ei)| {
                                    ei != bi && bonds[ei].order > 0 && dist_v[nb] == target_d
                                }) {
                                    cyc.push(nb);
                                    cur = nb;
                                } else {
                                    break;
                                }
                            }
                            if cyc.len() == cyc_len {
                                cyc.sort_unstable();
                                small_cycles.insert(cyc);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut small_ring_count = vec![0usize; n];
    for cyc in &small_cycles {
        for &v in cyc {
            small_ring_count[v] += 1;
        }
    }
    let atom_ring_fused: Vec<bool> = (0..n)
        .map(|i| force_ring_fusion[i] || small_ring_count[i] >= 2)
        .collect();

    let atom_ring_sizes: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let mask = atom_ring_mask[i];
            (3..=15).filter(|&l| (mask & (1u16 << l)) != 0).collect()
        })
        .collect();

    InvariantRingInfo {
        atom_ring_sizes,
        atom_ring_fused,
        bond_min_ring,
    }
}

fn perceive_invariant_aromaticity(
    n: usize,
    atoms: &[HeavyAtomInfo],
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
    eta: &[Option<usize>],
) -> (Vec<bool>, Vec<bool>) {
    use std::collections::BTreeSet;
    let mut cov_edges = Vec::new();
    for (bi, b) in bonds.iter().enumerate() {
        if b.order == 0 || b.a >= n || b.b >= n || b.a == b.b {
            continue;
        }
        cov_edges.push((b.a, b.b, bi));
    }

    let (mut arom, mut arom_bonds) =
        crate::chem_mol::stereo::perceive_huckel_graph_aromaticity(
            n,
            &cov_edges,
            bonds.len(),
            |i, block_bonds: &BTreeSet<usize>| {
                let a = &atoms[i];
                let el = a.el.as_str();
                if !matches!(el, "C" | "N" | "O" | "S" | "Se" | "Te" | "B" | "P" | "As") {
                    return None;
                }
                let mut endo_block_double = 0usize;
                let mut endo_block_arom = 0usize;
                let mut exo_double_hetero = false;
                let mut total_heavy_deg = 0usize;
                for &(nb, bi) in &adj[i] {
                    let b = &bonds[bi];
                    if b.order == 0 {
                        continue;
                    }
                    total_heavy_deg += 1;
                    if block_bonds.contains(&bi) {
                        if b.order >= 3 {
                            return None;
                        } else if b.order == 2 {
                            endo_block_double += 1;
                        } else if b.aromatic {
                            endo_block_arom += 1;
                        }
                    } else if b.order >= 3 {
                        return None;
                    } else if b.order == 2 {
                        let nb_el = atoms[nb].el.as_str();
                        if matches!(nb_el, "O" | "S" | "Se" | "Te" | "N") {
                            exo_double_hetero = true;
                        } else {
                            return None;
                        }
                    }
                }
                let total_deg = total_heavy_deg + a.total_h as usize;
                let allow_deg4_pv = el == "P" && a.charge == 0 && total_deg == 4;
                if (total_deg >= 4 && !allow_deg4_pv) || endo_block_double > 1 {
                    return None;
                }
                let block_unkekulized = block_bonds.iter().any(|&bi| bonds[bi].aromatic)
                    && !block_bonds.iter().any(|&bi| bonds[bi].order == 2);
                let has_unkek_arom = block_unkekulized && endo_block_arom > 0;

                match (el, a.charge) {
                    ("C", 0) => {
                        if exo_double_hetero {
                            (endo_block_double == 0 && total_deg == 3).then_some(0)
                        } else if (endo_block_double == 1 || has_unkek_arom) && total_deg == 3 {
                            Some(1)
                        } else {
                            None
                        }
                    }
                    ("C", -1) => (endo_block_double == 0 && !exo_double_hetero && total_deg <= 3)
                        .then_some(2),
                    ("C", 1) => (endo_block_double == 0 && !exo_double_hetero && total_deg <= 3)
                        .then_some(0),
                    ("N" | "P" | "As", 0) => {
                        if exo_double_hetero {
                            None
                        } else if (endo_block_double == 1
                            || (has_unkek_arom && endo_block_double == 0))
                            && (total_deg == 2 || (el == "P" && total_deg == 4))
                        {
                            Some(1)
                        } else if endo_block_double == 0 && total_deg == 3 {
                            Some(2)
                        } else {
                            None
                        }
                    }
                    ("N", 1) => ((endo_block_double == 1 || has_unkek_arom)
                        && !exo_double_hetero
                        && total_deg == 3)
                        .then_some(1),
                    ("N", -1) => (endo_block_double == 0 && !exo_double_hetero && total_deg == 2)
                        .then_some(2),
                    ("O" | "S" | "Se" | "Te", 0) => {
                        (endo_block_double == 0 && !exo_double_hetero && total_deg == 2)
                            .then_some(2)
                    }
                    ("O" | "S" | "Se" | "Te", 1) => ((endo_block_double == 1 || has_unkek_arom)
                        && !exo_double_hetero
                        && total_deg == 2)
                        .then_some(1),
                    ("B", 0) => (endo_block_double == 0 && !exo_double_hetero && total_deg == 3)
                        .then_some(0),
                    ("B", -1) => ((endo_block_double == 1 || has_unkek_arom)
                        && !exo_double_hetero
                        && total_deg == 3)
                        .then_some(1),
                    _ => None,
                }
            },
        );

    for i in 0..n {
        if eta[i].is_some() {
            arom[i] = false;
        }
    }
    for (bi, b) in bonds.iter().enumerate() {
        if eta[b.a].is_some() || eta[b.b].is_some() {
            arom_bonds[bi] = false;
        }
    }
    (arom, arom_bonds)
}

fn legacy_heavy_sssr_rings(
    n: usize,
    bonds: &[HeavyBondInfo],
    adj: &[Vec<(usize, usize)>],
) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let mut rings: Vec<Vec<usize>> = Vec::new();
    let mut seen_sets: Vec<HashSet<usize>> = Vec::new();
    for (bi, bond) in bonds.iter().enumerate() {
        if bond.order == 0 || bond.a >= n || bond.b >= n {
            continue;
        }
        let u = bond.a;
        let v = bond.b;
        let mut dist = vec![usize::MAX; n];
        let mut parent = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[u] = 0;
        q.push_back(u);
        while let Some(cur) = q.pop_front() {
            if cur == v {
                break;
            }
            if dist[cur] >= 14 {
                continue;
            }
            for &(nxt, e_idx) in &adj[cur] {
                if e_idx == bi || bonds[e_idx].order == 0 {
                    continue;
                }
                if dist[nxt] == usize::MAX {
                    dist[nxt] = dist[cur] + 1;
                    parent[nxt] = cur;
                    q.push_back(nxt);
                }
            }
        }
        if dist[v] != usize::MAX {
            let mut cycle = Vec::with_capacity(dist[v] + 1);
            let mut cur = v;
            while cur != usize::MAX {
                cycle.push(cur);
                if cur == u {
                    break;
                }
                cur = parent[cur];
            }
            if cycle.len() >= 3 {
                let set: HashSet<usize> = cycle.iter().copied().collect();
                if !seen_sets.iter().any(|s| s == &set) {
                    seen_sets.push(set);
                    rings.push(cycle);
                }
            }
        }
    }
    rings.sort_by_key(|r| r.len());
    rings
}

/// Diagnostic helper (used by `export_nmrshiftdb_features --compare-ring-fix`):
/// returns the number of heavy atoms whose ring features `[30..37]` differ between the
/// legacy order-dependent `heavy_sssr_rings` perception and the P1-6 invariant perception.
#[doc(hidden)]
pub fn count_p1_6_ring_feature_diffs(mol: &AnalytMol) -> usize {
    let n_orig = mol.atoms.len();
    let mut to_heavy = vec![None; n_orig];
    let mut atoms = Vec::new();
    for (orig_idx, a) in mol.atoms.iter().enumerate() {
        let is_protium = a.element == "H" && a.isotope.unwrap_or(1) == 1;
        if !is_protium {
            let h_idx = atoms.len();
            to_heavy[orig_idx] = Some(h_idx);
            atoms.push(HeavyAtomInfo {
                el: a.element.clone(),
                charge: a.formal_charge,
                total_h: mol.total_h_count(orig_idx),
            });
        }
    }
    let n = atoms.len();
    let mut bonds = Vec::new();
    for (orig_bond_idx, b) in mol.bonds.iter().enumerate() {
        if b.a < n_orig && b.b < n_orig {
            if let (Some(ha), Some(hb)) = (to_heavy[b.a], to_heavy[b.b]) {
                if ha != hb {
                    bonds.push(HeavyBondInfo {
                        a: ha,
                        b: hb,
                        order: b.order,
                        aromatic: b.aromatic,
                        stereo: b.stereo,
                        orig_bond_idx,
                    });
                }
            }
        }
    }
    let mut adj = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        adj[b.a].push((b.b, bi));
        adj[b.b].push((b.a, bi));
    }

    let inv = compute_invariant_rings_and_bonds(n, &bonds, &adj);
    let legacy_rings = legacy_heavy_sssr_rings(n, &bonds, &adj);
    let mut legacy_sizes: Vec<Vec<usize>> = vec![Vec::new(); n];
    for r in &legacy_rings {
        let len = r.len();
        for &v in r {
            legacy_sizes[v].push(len);
        }
    }

    let encode_ring_bits = |sizes: &[usize], fused: bool| -> [bool; 7] {
        let mut bits = [false; 7];
        if !sizes.is_empty() {
            bits[0] = true;
            for &l in sizes {
                match l {
                    3 => bits[1] = true,
                    4 => bits[2] = true,
                    5 => bits[3] = true,
                    6 => bits[4] = true,
                    _ if l >= 7 => bits[5] = true,
                    _ => {}
                }
            }
        }
        bits[6] = fused;
        bits
    };

    let mut changed = 0usize;
    for (leg_sz, (ring_sz, &ring_fused)) in legacy_sizes
        .iter()
        .zip(inv.atom_ring_sizes.iter().zip(inv.atom_ring_fused.iter()))
        .take(n)
    {
        let leg_fused = leg_sz.iter().filter(|&&l| l <= 7).count() >= 2;
        let b_leg = encode_ring_bits(leg_sz, leg_fused);
        let b_inv = encode_ring_bits(ring_sz, ring_fused);
        if b_leg != b_inv {
            changed += 1;
        }
    }
    changed
}

fn element_feature_idx(el: &str) -> usize {
    match el {
        "C" => 0,
        "N" => 1,
        "O" => 2,
        "F" => 3,
        "P" => 4,
        "S" => 5,
        "Cl" => 6,
        "Br" => 7,
        "I" => 8,
        "Si" => 9,
        "B" => 10,
        _ => 11,
    }
}

/// Extract deterministic GINE graph and solvent features from an [`AnalytMol`] (fallible DoS-checked).
///
/// Only non-protium (heavy) atoms are kept as graph nodes; [`NmrGraphFeatures::from_mol`] and
/// [`NmrGraphFeatures::to_heavy`] maintain an exact bidirectional mapping back to `mol.atoms`.
pub fn try_extract_nmr_graph_features(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    try_extract_nmr_graph_features_for_model(mol, solvent, true)
}

/// Extract heavy-atom graph and solvent features with explicit model-version gating for
/// `H2O/D2O`: `has_solvent_physics == false` preserves `v0.19.2` legacy index `3` for protic
/// `H2O`/`90% H2O/10% D2O`, while `true` uses `v0.19.3+` index `6` + `"H2O/D2O"` physics.
pub fn try_extract_nmr_graph_features_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    if mol.atoms.len() > MAX_ATOMS {
        return Err(NmrGnnError::TooManyAtoms {
            count: mol.atoms.len(),
            max: MAX_ATOMS,
        });
    }
    if mol.bonds.len() > MAX_BONDS {
        return Err(NmrGnnError::TooManyBonds {
            count: mol.bonds.len(),
            max: MAX_BONDS,
        });
    }

    let n_orig = mol.atoms.len();
    let mut to_heavy = vec![None; n_orig];
    let mut from_mol = Vec::new();
    let mut atoms = Vec::new();

    for (orig_idx, a) in mol.atoms.iter().enumerate() {
        let is_protium = a.element == "H" && a.isotope.unwrap_or(1) == 1;
        if !is_protium {
            let h_idx = atoms.len();
            to_heavy[orig_idx] = Some(h_idx);
            from_mol.push(orig_idx);
            atoms.push(HeavyAtomInfo {
                el: a.element.clone(),
                charge: a.formal_charge,
                total_h: mol.total_h_count(orig_idx),
            });
        }
    }

    let n = atoms.len();
    let mut bonds = Vec::new();
    for (orig_bond_idx, b) in mol.bonds.iter().enumerate() {
        if b.a < n_orig && b.b < n_orig {
            if let (Some(ha), Some(hb)) = (to_heavy[b.a], to_heavy[b.b]) {
                if ha != hb {
                    bonds.push(HeavyBondInfo {
                        a: ha,
                        b: hb,
                        order: b.order,
                        aromatic: b.aromatic,
                        stereo: b.stereo,
                        orig_bond_idx,
                    });
                }
            }
        }
    }

    let eta = detect_hapto(&atoms, &bonds);
    if eta.iter().any(|m| m.is_some()) {
        for i in 0..n {
            let Some(metal_idx) = eta[i] else {
                continue;
            };
            atoms[i].charge = 0;
            if atoms[i].el != "C" {
                continue;
            }
            let mut used: u8 = 1;
            for b in &bonds {
                let other = if b.a == i {
                    Some(b.b)
                } else if b.b == i {
                    Some(b.a)
                } else {
                    None
                };
                if let Some(o) = other {
                    if !is_metal_like(&atoms[o].el) {
                        used = used.saturating_add(if eta[o] == Some(metal_idx) {
                            1
                        } else {
                            b.order
                        });
                    }
                }
            }
            atoms[i].total_h = 4u8.saturating_sub(used);
        }
    }

    let mut adj = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        adj[b.a].push((b.b, bi));
        adj[b.b].push((b.a, bi));
    }

    let ring_info = compute_invariant_rings_and_bonds(n, &bonds, &adj);
    let (aromatic, aromatic_bonds) = perceive_invariant_aromaticity(n, &atoms, &bonds, &adj, &eta);
    let cov_edges_kv: Vec<(usize, usize, usize)> = bonds
        .iter()
        .enumerate()
        .filter_map(|(bi, b)| {
            (b.order > 0
                && b.a < n
                && b.b < n
                && b.a != b.b
                && eta[b.a].is_none()
                && eta[b.b].is_none())
            .then_some((b.a, b.b, bi))
        })
        .collect();
    let bond_orders_kv: Vec<u8> = bonds.iter().map(|b| b.order).collect();
    let mut kekule_variable_bonds =
        crate::chem_mol::stereo::find_kekule_variable_bonds(n, &cov_edges_kv, &bond_orders_kv);
    let mut atom_has_kv = vec![false; n];
    for (bi, b) in bonds.iter().enumerate() {
        if aromatic_bonds[bi] {
            kekule_variable_bonds[bi] = false;
        } else if kekule_variable_bonds[bi] {
            atom_has_kv[b.a] = true;
            atom_has_kv[b.b] = true;
        }
    }
    let atom_ring_sizes = &ring_info.atom_ring_sizes;
    let atom_ring_fused = &ring_info.atom_ring_fused;
    let bond_min_ring = &ring_info.bond_min_ring;

    // Pi-system and conjugation perception across heavy bonds.
    // All aromatic and Kekule-variable bonds are treated uniformly regardless of arbitrary 1 vs 2 placement.
    let mut has_double_or_triple = vec![false; n];
    let mut has_triple = vec![false; n];
    let mut num_double = vec![0usize; n];
    let mut pi_count = vec![0usize; n];
    for (bi, b) in bonds.iter().enumerate() {
        let is_arom_bond = aromatic_bonds[bi];
        let is_kv_bond = kekule_variable_bonds[bi];
        if b.order >= 2 || is_arom_bond || is_kv_bond {
            pi_count[b.a] += 1;
            pi_count[b.b] += 1;
        }
        if (b.order >= 2 && !is_arom_bond) || is_kv_bond {
            has_double_or_triple[b.a] = true;
            has_double_or_triple[b.b] = true;
        }
        if b.order == 3 {
            has_triple[b.a] = true;
            has_triple[b.b] = true;
        }
        if b.order == 2 && !is_arom_bond && !is_kv_bond {
            num_double[b.a] += 1;
            num_double[b.b] += 1;
        }
    }

    let pi_capable: Vec<bool> = (0..n)
        .map(|i| aromatic[i] || has_double_or_triple[i])
        .collect();
    let lone_pair_hetero: Vec<bool> = (0..n)
        .map(|i| {
            matches!(atoms[i].el.as_str(), "N" | "O" | "S")
                && atoms[i].charge <= 0
                && !has_double_or_triple[i]
        })
        .collect();

    let mut bond_conjugated = vec![false; bonds.len()];
    let mut atom_conjugated = vec![false; n];
    for (bi, b) in bonds.iter().enumerate() {
        let is_arom_bond = aromatic_bonds[bi];
        let is_kv_bond = kekule_variable_bonds[bi];
        let is_conj = if b.order == 0 {
            false
        } else if is_arom_bond || is_kv_bond {
            true
        } else if b.order == 1 {
            (pi_capable[b.a] && (pi_capable[b.b] || lone_pair_hetero[b.b]))
                || (pi_capable[b.b] && (pi_capable[b.a] || lone_pair_hetero[b.a]))
        } else {
            // Multiple bond (`order >= 2`): conjugated if either endpoint participates in another
            // pi bond or connects to a pi-capable / lone-pair conjugating neighbor.
            let end_has_other_conj = |u: usize, other: usize| -> bool {
                if pi_count[u] >= 2 {
                    return true;
                }
                adj[u]
                    .iter()
                    .any(|&(nb, _)| nb != other && (pi_capable[nb] || lone_pair_hetero[nb]))
            };
            end_has_other_conj(b.a, b.b) || end_has_other_conj(b.b, b.a)
        };
        bond_conjugated[bi] = is_conj;
        if is_conj {
            atom_conjugated[b.a] = true;
            atom_conjugated[b.b] = true;
        }
    }

    // Motifs precomputation.
    let mut is_carbonyl_c = vec![false; n];
    let mut is_acid_ester_amide_c = vec![false; n];
    for i in 0..n {
        if atoms[i].el == "C" && !aromatic[i] {
            let has_c_eq_o = adj[i].iter().any(|&(nb, bi)| {
                !aromatic_bonds[bi] && bonds[bi].order == 2 && atoms[nb].el == "O"
            });
            if has_c_eq_o {
                is_carbonyl_c[i] = true;
                let has_hetero_single = adj[i].iter().any(|&(nb, bi)| {
                    bonds[bi].order == 1 && matches!(atoms[nb].el.as_str(), "O" | "N" | "S")
                });
                if has_hetero_single {
                    is_acid_ester_amide_c[i] = true;
                }
            }
        }
    }

    // Build [N, NODE_FEAT_DIM] node feature matrix.
    let mut x_node = vec![0.0f32; n * NODE_FEAT_DIM];
    for i in 0..n {
        let row = &mut x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];
        let el = atoms[i].el.as_str();
        let h = atoms[i].total_h;
        let heavy_deg = adj[i].len();
        let q = atoms[i].charge;

        // [0..12] element one-hot
        row[element_feature_idx(el)] = 1.0;

        // [12..17] total H count (0, 1, 2, 3, >=4)
        row[12 + (h as usize).min(4)] = 1.0;

        // [17..22] heavy degree (0, 1, 2, 3, >=4)
        row[17 + heavy_deg.min(4)] = 1.0;

        // [22..25] formal charge (<0, 0, >0)
        if q < 0 {
            row[22] = 1.0;
        } else if q == 0 {
            row[23] = 1.0;
        } else {
            row[24] = 1.0;
        }

        // [25..29] hybridization (sp, sp2, sp3, other)
        let total_neighbors = heavy_deg + h as usize;
        let hyb_idx = if is_metal_like(el) || el == "*" || total_neighbors > 4 {
            28
        } else if (has_triple[i] || num_double[i] >= 2) && total_neighbors <= 2 {
            25
        } else if aromatic[i]
            || atom_has_kv[i]
            || (num_double[i] == 1 && total_neighbors <= 3)
            || (el == "B" && q == 0 && total_neighbors == 3)
            || (el == "C" && q == 1 && total_neighbors == 3)
        {
            26
        } else if matches!(
            el,
            "C" | "N" | "O" | "S" | "P" | "Si" | "B" | "F" | "Cl" | "Br" | "I" | "Se" | "As"
        ) {
            27
        } else {
            28
        };
        row[hyb_idx] = 1.0;

        // [29] aromatic
        if aromatic[i] {
            row[29] = 1.0;
        }

        // [30..36] ring membership (any, 3, 4, 5, 6, 7+)
        if !atom_ring_sizes[i].is_empty() {
            row[30] = 1.0;
            for &rlen in &atom_ring_sizes[i] {
                match rlen {
                    3 => row[31] = 1.0,
                    4 => row[32] = 1.0,
                    5 => row[33] = 1.0,
                    6 => row[34] = 1.0,
                    l if l >= 7 => row[35] = 1.0,
                    _ => {}
                }
            }
        }

        // [36] ring_fusion (>=2 rings of size<=7)
        if atom_ring_fused[i] {
            row[36] = 1.0;
        }

        // [37] conjugated
        if atom_conjugated[i] {
            row[37] = 1.0;
        }

        // [38..44] motifs (carbonyl_c, acid_ester_amide_c, adj_carbonyl, adj_aromatic, adj_o_n_f, hapto_or_metal)
        if is_carbonyl_c[i] {
            row[38] = 1.0;
        }
        if is_acid_ester_amide_c[i] {
            row[39] = 1.0;
        }
        if adj[i].iter().any(|&(nb, _)| is_carbonyl_c[nb]) {
            row[40] = 1.0;
        }
        if adj[i].iter().any(|&(nb, _)| aromatic[nb]) {
            row[41] = 1.0;
        }
        if adj[i]
            .iter()
            .any(|&(nb, _)| matches!(atoms[nb].el.as_str(), "O" | "N" | "F"))
        {
            row[42] = 1.0;
        }
        if is_metal_like(el) || eta[i].is_some() {
            row[43] = 1.0;
        }
    }

    // E/Z bond perception for edge stereo features.
    let stereo = mol.perceive_cip_stereo();
    let num_edges = bonds.len() * 2;
    let mut edge_index = Vec::with_capacity(num_edges);
    let mut edge_attr = vec![0.0f32; num_edges * EDGE_FEAT_DIM];

    for (bi, b) in bonds.iter().enumerate() {
        let mut feat = [0.0f32; EDGE_FEAT_DIM];

        // [0..4] bond order (1, 2, 3, arom)
        if aromatic_bonds[bi] {
            feat[3] = 1.0;
        } else if kekule_variable_bonds[bi] {
            feat[0] = 0.5;
            feat[1] = 0.5;
        } else {
            match b.order {
                1 => feat[0] = 1.0,
                2 => feat[1] = 1.0,
                3 => feat[2] = 1.0,
                _ => {}
            }
        }

        // [4] in_ring, [5..10] smallest bond ring size (3, 4, 5, 6, 7+)
        if let Some(rlen) = bond_min_ring[bi] {
            feat[4] = 1.0;
            match rlen {
                3 => feat[5] = 1.0,
                4 => feat[6] = 1.0,
                5 => feat[7] = 1.0,
                6 => feat[8] = 1.0,
                l if l >= 7 => feat[9] = 1.0,
                _ => {}
            }
        }

        // [10] conjugated_bond
        if bond_conjugated[bi] {
            feat[10] = 1.0;
        }

        // [11..14] stereo (none, E/trans, Z/cis)
        let ez = if aromatic_bonds[bi] || kekule_variable_bonds[bi] {
            None
        } else {
            match b.stereo {
                BondStereoTag::Trans => Some('E'),
                BondStereoTag::Cis => Some('Z'),
                BondStereoTag::Either => None,
                _ if bond_min_ring[bi].is_some_and(|l| l < 8) => None,
                _ => stereo.bond_ez.get(&b.orig_bond_idx).copied(),
            }
        };
        match ez {
            Some('E') => feat[12] = 1.0,
            Some('Z') => feat[13] = 1.0,
            _ => feat[11] = 1.0,
        }

        for &(src, dst) in &[(b.a, b.b), (b.b, b.a)] {
            let e_idx = edge_index.len();
            edge_index.push([src, dst]);
            edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM].copy_from_slice(&feat);
        }
    }

    let solv_phys = solvent_to_physics(solvent);
    let solvent_idx = if has_solvent_physics {
        solv_phys.solvent_idx
    } else {
        solvent_to_index_legacy_v0192(solvent)
    };
    let mut solvent_onehot = [0.0f32; SOLVENT_DIM];
    solvent_onehot[solvent_idx] = 1.0;

    let heavy_elements = atoms.iter().map(|a| a.el.clone()).collect();
    let heavy_total_h = atoms.iter().map(|a| a.total_h).collect();

    Ok(NmrGraphFeatures {
        num_atoms: n,
        num_edges,
        x_node,
        edge_index,
        edge_attr,
        solvent_idx,
        solvent_onehot,
        solvent_missing: solv_phys.solvent_missing,
        solvent_physics: solv_phys.to_feature_array(),
        from_mol,
        to_heavy,
        heavy_elements,
        heavy_total_h,
    })
}

/// Deterministic heavy-atom graph and solvent feature extractor for `mol`.
///
/// Panics only if `mol` exceeds [`MAX_ATOMS`] or [`MAX_BONDS`]; prefer
/// [`try_extract_nmr_graph_features`] on untrusted inputs.
pub fn extract_nmr_graph_features(mol: &AnalytMol, solvent: Option<&str>) -> NmrGraphFeatures {
    try_extract_nmr_graph_features(mol, solvent)
        .expect("AnalytMol exceeds MAX_ATOMS/MAX_BONDS safety limit")
}

/// Augment V1 [`NmrGraphFeatures`] (`NODE_FEAT_DIM=44`, `EDGE_FEAT_DIM=14`) into strictly
/// atom/bond-order-invariant V2 features (`NODE_FEAT_DIM_V2=92`, `EDGE_FEAT_DIM_V2=18`),
/// including 11 `X-H`/`C-H` sub-classes, exact BFS intramolecular H-bond chelate motifs,
/// shortest topological distances to aromatic/carbonyl/heteroatom centers, and functional descriptors.
pub fn augment_v1_to_v2_features(v1: &NmrGraphFeatures) -> Result<NmrGraphFeatures, NmrGnnError> {
    augment_v1_features_impl(v1, false)
}

/// Augment V1 [`NmrGraphFeatures`] (`NODE_FEAT_DIM=44`, `EDGE_FEAT_DIM=14`) into `T25.1`
/// features (`NODE_FEAT_DIM_V2_HBOND=108`, `EDGE_FEAT_DIM_V2=18`), appending the separate
/// 16-dimensional intramolecular H-bond block `[92..108]` while preserving exact V2 `[0..92]`.
pub fn augment_v1_to_t25_1_features(
    v1: &NmrGraphFeatures,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    augment_v1_features_impl(v1, true)
}

fn augment_v1_features_impl(
    v1: &NmrGraphFeatures,
    include_hbond_t25_1: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    let n = v1.num_atoms;
    let m_edges = v1.num_edges;
    if v1.x_node.len() != n * NODE_FEAT_DIM || v1.edge_attr.len() != m_edges * EDGE_FEAT_DIM {
        return Err(NmrGnnError::DimensionMismatch(
            "augment_v1_to_v2_features requires V1 feature dimensions (44, 14)".to_string(),
        ));
    }

    let out_nf = if include_hbond_t25_1 {
        NODE_FEAT_DIM_V2_HBOND
    } else {
        NODE_FEAT_DIM_V2
    };
    let mut x2 = vec![0.0f32; n * out_nf];
    for i in 0..n {
        x2[i * out_nf..i * out_nf + NODE_FEAT_DIM]
            .copy_from_slice(&v1.x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM]);
    }

    let mut ea2 = vec![0.0f32; m_edges * EDGE_FEAT_DIM_V2];
    for e_idx in 0..m_edges {
        ea2[e_idx * EDGE_FEAT_DIM_V2..e_idx * EDGE_FEAT_DIM_V2 + EDGE_FEAT_DIM]
            .copy_from_slice(&v1.edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM]);
    }

    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut adj_meta: Vec<Vec<AdjMetaEdge>> = vec![Vec::new(); n];
    for (e_idx, &[u, v]) in v1.edge_index.iter().enumerate() {
        if u >= n || v >= n {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "Edge index [{u}, {v}] out of bounds for {n} atoms"
            )));
        }
        let ea_row = &v1.edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM];
        let bo = if ea_row[3] > 0.5 {
            4u8
        } else if ea_row[2] > 0.5 {
            3u8
        } else if ea_row[1] > 0.5 {
            2u8
        } else {
            1u8
        };
        let is_arom_e = ea_row[3] > 0.5;
        let is_conj_e = ea_row[10] > 0.5;
        let is_trans_e = ea_row[12] > 0.5;
        adj[u].push((v, bo));
        adj_meta[u].push((v, bo, is_arom_e, is_conj_e, is_trans_e));
    }

    let mut el_idx = vec![11usize; n];
    let mut has_h = vec![false; n];
    let mut neg_q = vec![false; n];
    let mut pos_q = vec![false; n];
    let mut is_sp = vec![false; n];
    let mut is_sp2 = vec![false; n];
    let mut is_arom = vec![false; n];
    let mut in_ring = vec![false; n];
    let mut in_ring5 = vec![false; n];
    let mut in_ring6 = vec![false; n];
    let mut is_fused = vec![false; n];
    let mut is_carbonyl_c = vec![false; n];

    for i in 0..n {
        let row = &v1.x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];
        let mut best_el = 0usize;
        let mut best_v = row[0];
        for (k, &val) in row[..12].iter().enumerate().skip(1) {
            if val > best_v {
                best_v = val;
                best_el = k;
            }
        }
        el_idx[i] = best_el;
        has_h[i] = row[12] < 0.5;
        neg_q[i] = row[22] > 0.5;
        pos_q[i] = row[24] > 0.5;
        is_sp[i] = row[25] > 0.5;
        is_sp2[i] = row[26] > 0.5;
        is_arom[i] = row[29] > 0.5;
        in_ring[i] = row[30] > 0.5;
        in_ring5[i] = row[33] > 0.5;
        in_ring6[i] = row[34] > 0.5;
        is_fused[i] = row[36] > 0.5;
        is_carbonyl_c[i] = row[38] > 0.5;
    }

    let mut has_triple = vec![false; n];
    let mut c_eq_s_c = vec![false; n];
    let mut is_so_or_so2 = vec![false; n];
    let mut is_po = vec![false; n];
    let mut is_nitro_n = vec![false; n];

    for i in 0..n {
        let mut cnt_o_pi = 0usize;
        for &(nb, bo) in &adj[i] {
            let nb_el = el_idx[nb];
            if bo == 2 {
                if nb_el == 2 {
                    cnt_o_pi += 1;
                }
                if el_idx[i] == 0 && nb_el == 5 {
                    c_eq_s_c[i] = true;
                }
            } else if bo == 3 {
                has_triple[i] = true;
            } else if bo == 1 && nb_el == 2 && neg_q[nb] {
                cnt_o_pi += 1;
            }
        }
        if el_idx[i] == 5 && cnt_o_pi >= 1 {
            is_so_or_so2[i] = true;
        }
        if el_idx[i] == 4 && cnt_o_pi >= 1 {
            is_po[i] = true;
        }
        if el_idx[i] == 1 && cnt_o_pi >= 2 {
            is_nitro_n[i] = true;
        }
    }

    // [44..55] Mutually-exclusive 11 X-H / C-H sub-classes for proton-bearing heavy atoms.
    for i in 0..n {
        if !has_h[i] {
            continue;
        }
        let out = &mut x2[i * out_nf..(i + 1) * out_nf];
        match el_idx[i] {
            0 => out[54] = 1.0,
            2 => {
                if adj[i].iter().any(|&(nb, _)| is_carbonyl_c[nb]) {
                    out[44] = 1.0;
                } else if adj[i].iter().any(|&(nb, _)| is_arom[nb]) {
                    out[45] = 1.0;
                } else if adj[i].iter().any(|&(nb, _)| {
                    el_idx[nb] == 0 && !is_arom[nb] && is_sp2[nb] && !is_carbonyl_c[nb]
                }) {
                    out[46] = 1.0;
                } else {
                    out[47] = 1.0;
                }
            }
            1 => {
                if is_arom[i] {
                    out[49] = 1.0;
                } else if adj[i]
                    .iter()
                    .any(|&(nb, _)| is_carbonyl_c[nb] || c_eq_s_c[nb])
                {
                    out[48] = 1.0;
                } else if adj[i].iter().any(|&(nb, _)| is_so_or_so2[nb] || is_po[nb]) {
                    out[50] = 1.0;
                } else if adj[i].iter().any(|&(nb, _)| is_arom[nb]) {
                    out[51] = 1.0;
                } else {
                    out[52] = 1.0;
                }
            }
            _ => out[53] = 1.0,
        }
    }

    // All-pairs shortest topological path distances (unweighted BFS).
    let mut spd = vec![255u8; n * n];
    let mut queue = VecDeque::with_capacity(n);
    for src in 0..n {
        let dist = &mut spd[src * n..(src + 1) * n];
        dist[src] = 0;
        queue.clear();
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            if du == 254 {
                continue;
            }
            for &(v, _) in &adj[u] {
                if dist[v] == 255 {
                    dist[v] = du + 1;
                    queue.push_back(v);
                }
            }
        }
    }

    // [55..63] Intramolecular H-bond chelate motifs (4/5/6-atom paths: 2, 3, 4 heavy bonds).
    let mut is_o_acceptor = vec![false; n];
    let mut is_n_acceptor = vec![false; n];
    for i in 0..n {
        if el_idx[i] == 2 {
            is_o_acceptor[i] = (neg_q[i] && !has_h[i])
                || adj[i]
                    .iter()
                    .any(|&(nb, bo)| bo == 2 && matches!(el_idx[nb], 0 | 1 | 4 | 5));
        } else if el_idx[i] == 1 && !has_h[i] {
            is_n_acceptor[i] = (is_arom[i] && adj[i].len() <= 2)
                || adj[i].iter().any(|&(nb, bo)| bo == 2 && el_idx[nb] == 0);
        }
    }

    let mut conj_dist = vec![255u8; n];
    for d_idx in 0..n {
        if !(has_h[d_idx] && matches!(el_idx[d_idx], 1 | 2)) {
            continue;
        }
        conj_dist.fill(255);
        conj_dist[d_idx] = 0;
        queue.clear();
        queue.push_back(d_idx);
        let spd_row = &spd[d_idx * n..(d_idx + 1) * n];
        while let Some(u) = queue.pop_front() {
            let du = conj_dist[u];
            if du >= 4 {
                continue;
            }
            for &(v, _) in &adj[u] {
                if spd_row[v] == du + 1 {
                    let u_ok = u == d_idx || is_sp2[u] || is_arom[u];
                    if u_ok && conj_dist[v] > du + 1 {
                        conj_dist[v] = du + 1;
                        if du + 1 < 4 && (is_sp2[v] || is_arom[v]) {
                            queue.push_back(v);
                        }
                    }
                }
            }
        }

        for a_idx in 0..n {
            if !(is_o_acceptor[a_idx] || is_n_acceptor[a_idx]) {
                continue;
            }
            let d = spd_row[a_idx];
            if matches!(d, 2..=4) {
                let d_out = &mut x2[d_idx * out_nf..(d_idx + 1) * out_nf];
                match d {
                    2 => d_out[55] = 1.0,
                    3 => {
                        d_out[56] = 1.0;
                        if conj_dist[a_idx] == 3 {
                            d_out[58] = 1.0;
                        }
                    }
                    4 => {
                        d_out[57] = 1.0;
                        if conj_dist[a_idx] == 4 {
                            d_out[59] = 1.0;
                        }
                    }
                    _ => {}
                }
                if is_o_acceptor[a_idx] {
                    d_out[60] = 1.0;
                }
                if is_n_acceptor[a_idx] {
                    d_out[61] = 1.0;
                }
                x2[a_idx * out_nf + 62] = 1.0;
            }
        }
    }

    // [63..80] Shortest distances to aromatic, carbonyl, heteroatom + aromatic counts within 2/3 hops.
    for i in 0..n {
        let d_row = &spd[i * n..(i + 1) * n];
        let mut da = 255u8;
        let mut dc = 255u8;
        let mut dh = 255u8;
        let mut c2 = 0usize;
        let mut c3 = 0usize;
        for j in 0..n {
            let d = d_row[j];
            if is_arom[j] {
                da = da.min(d);
                if (1..=2).contains(&d) {
                    c2 += 1;
                }
                if (1..=3).contains(&d) {
                    c3 += 1;
                }
            }
            if is_carbonyl_c[j] {
                dc = dc.min(d);
            }
            if matches!(el_idx[j], 1 | 2 | 3 | 5 | 6 | 7 | 8) {
                dh = dh.min(d);
            }
        }
        let out = &mut x2[i * out_nf..(i + 1) * out_nf];
        out[63 + (da as usize).min(4)] = 1.0;
        out[68 + (dc as usize).min(4)] = 1.0;
        out[73 + (dh as usize).min(4)] = 1.0;
        out[78] = (c2.min(6) as f32) / 6.0;
        out[79] = (c3.min(10) as f32) / 10.0;
    }

    // [80..92] Neighbor counts, EWG/heteroaromatic/bridgehead/ring-size/sp-alpha descriptors.
    for i in 0..n {
        let mut c_nb = 0usize;
        let mut n_nb = 0usize;
        let mut o_nb = 0usize;
        let mut s_nb = 0usize;
        let mut hal_nb = 0usize;
        let mut pi_on_nb = 0usize;
        let mut ewg_adj = false;
        let mut alpha_sp = false;
        for &(nb, bo) in &adj[i] {
            let nel = el_idx[nb];
            match nel {
                0 => c_nb += 1,
                1 => n_nb += 1,
                2 => o_nb += 1,
                5 => s_nb += 1,
                3 | 6 | 7 | 8 => hal_nb += 1,
                _ => {}
            }
            if matches!(nel, 1 | 2) && bo >= 2 {
                pi_on_nb += 1;
            }
            if is_nitro_n[nb] || is_so_or_so2[nb] || (nel == 0 && has_triple[nb]) {
                ewg_adj = true;
            }
            if is_sp[nb] {
                alpha_sp = true;
            }
        }
        let hetero_arom_2hop = is_arom[i]
            && (0..n).any(|j| is_arom[j] && matches!(el_idx[j], 1 | 2 | 5) && spd[i * n + j] <= 2);

        let out = &mut x2[i * out_nf..(i + 1) * out_nf];
        out[80] = (c_nb.min(4) as f32) / 4.0;
        out[81] = (n_nb.min(4) as f32) / 4.0;
        out[82] = (o_nb.min(4) as f32) / 4.0;
        out[83] = (s_nb.min(4) as f32) / 4.0;
        out[84] = (hal_nb.min(4) as f32) / 4.0;
        out[85] = (pi_on_nb.min(3) as f32) / 3.0;
        if ewg_adj {
            out[86] = 1.0;
        }
        if hetero_arom_2hop {
            out[87] = 1.0;
        }
        if in_ring[i] && (adj[i].len() >= 3 || is_fused[i]) {
            out[88] = 1.0;
        }
        if is_arom[i] && in_ring5[i] {
            out[89] = 1.0;
        }
        if is_arom[i] && in_ring6[i] {
            out[90] = 1.0;
        }
        if alpha_sp {
            out[91] = 1.0;
        }
    }

    if include_hbond_t25_1 {
        append_t25_1_hbond_features(
            n,
            out_nf,
            &adj_meta,
            &spd,
            &el_idx,
            &has_h,
            &neg_q,
            &pos_q,
            &is_sp,
            &is_sp2,
            &is_arom,
            &is_fused,
            &is_carbonyl_c,
            &has_triple,
            &c_eq_s_c,
            &is_so_or_so2,
            &is_po,
            &is_nitro_n,
            &mut x2,
        );
    }

    // [14..18] V2 extra edge features.
    for (e_idx, &[u, v]) in v1.edge_index.iter().enumerate() {
        let ea1 = &v1.edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM];
        let is_single = ea1[0] > 0.5;
        let is_double = ea1[1] > 0.5;
        let is_arom_e = ea1[3] > 0.5;
        let out = &mut ea2[e_idx * EDGE_FEAT_DIM_V2..(e_idx + 1) * EDGE_FEAT_DIM_V2];
        if is_single {
            if (is_carbonyl_c[u] && el_idx[v] == 1) || (is_carbonyl_c[v] && el_idx[u] == 1) {
                out[14] = 1.0;
            }
            if (is_carbonyl_c[u] && el_idx[v] == 2 && adj[v].len() >= 2)
                || (is_carbonyl_c[v] && el_idx[u] == 2 && adj[u].len() >= 2)
            {
                out[15] = 1.0;
            }
        }
        if is_double && !is_arom_e && (in_ring[u] != in_ring[v]) {
            out[16] = 1.0;
        }
        if is_arom[u] && is_arom[v] {
            out[17] = 1.0;
        }
    }

    Ok(NmrGraphFeatures {
        num_atoms: n,
        num_edges: m_edges,
        x_node: x2,
        edge_index: v1.edge_index.clone(),
        edge_attr: ea2,
        solvent_idx: v1.solvent_idx,
        solvent_onehot: v1.solvent_onehot,
        solvent_missing: v1.solvent_missing,
        solvent_physics: v1.solvent_physics,
        from_mol: v1.from_mol.clone(),
        to_heavy: v1.to_heavy.clone(),
        heavy_elements: v1.heavy_elements.clone(),
        heavy_total_h: v1.heavy_total_h.clone(),
    })
}

type AdjMetaEdge = (usize, u8, bool, bool, bool);

#[allow(clippy::too_many_arguments)]
fn append_t25_1_hbond_features(
    n: usize,
    out_nf: usize,
    adj_meta: &[Vec<AdjMetaEdge>],
    spd: &[u8],
    el_idx: &[usize],
    has_h: &[bool],
    neg_q: &[bool],
    pos_q: &[bool],
    is_sp: &[bool],
    is_sp2: &[bool],
    is_arom: &[bool],
    is_fused: &[bool],
    is_carbonyl_c: &[bool],
    has_triple: &[bool],
    c_eq_s_c: &[bool],
    is_so_or_so2: &[bool],
    is_po: &[bool],
    is_nitro_n: &[bool],
    x2: &mut [f32],
) {
    if n == 0 {
        return;
    }

    let mut is_carboxylate_c = vec![false; n];
    let mut is_amide_c = vec![false; n];
    let mut is_ester_or_acid_c = vec![false; n];
    for i in 0..n {
        if is_carbonyl_c[i] {
            let has_neg_o = adj_meta[i]
                .iter()
                .any(|&(nb, bo, _, _, _)| el_idx[nb] == 2 && bo == 1 && neg_q[nb]);
            let has_n = adj_meta[i]
                .iter()
                .any(|&(nb, bo, _, _, _)| el_idx[nb] == 1 && bo == 1);
            let has_o_single = adj_meta[i]
                .iter()
                .any(|&(nb, bo, _, _, _)| el_idx[nb] == 2 && bo == 1);
            if has_neg_o {
                is_carboxylate_c[i] = true;
            } else if has_n {
                is_amide_c[i] = true;
            } else if has_o_single {
                is_ester_or_acid_c[i] = true;
            }
        }
    }

    let mut is_donor_on = vec![false; n];
    let mut is_donor_any = vec![false; n];
    let mut is_sp3_o_acc = vec![false; n];
    let mut is_strong_acc = vec![false; n];
    let mut acceptor_basicity = vec![0.0f32; n];

    for i in 0..n {
        if has_h[i] && matches!(el_idx[i], 1 | 2) {
            is_donor_on[i] = true;
        }
        if has_h[i] && matches!(el_idx[i], 1 | 2 | 5) {
            is_donor_any[i] = true;
        }

        if el_idx[i] == 2 {
            // Oxygen acceptor classification & basicity proxy.
            let adj_nitro = adj_meta[i].iter().any(|&(nb, _, _, _, _)| is_nitro_n[nb]);
            let adj_carbox = adj_meta[i]
                .iter()
                .any(|&(nb, _, _, _, _)| is_carboxylate_c[nb]);
            let adj_ewg_o = adj_meta[i].iter().any(|&(nb, _, _, _, _)| {
                is_carbonyl_c[nb] || is_so_or_so2[nb] || is_po[nb] || is_nitro_n[nb]
            });
            let double_nb = adj_meta[i]
                .iter()
                .find(|&&(_, bo, _, _, _)| bo == 2)
                .map(|&(nb, _, _, _, _)| nb);

            if adj_nitro {
                acceptor_basicity[i] = 0.20;
                is_strong_acc[i] = true;
            } else if neg_q[i] || adj_carbox {
                acceptor_basicity[i] = 1.00;
                is_strong_acc[i] = true;
            } else if let Some(nb) = double_nb {
                is_strong_acc[i] = true;
                if is_po[nb] {
                    acceptor_basicity[i] = 0.85;
                } else if is_so_or_so2[nb] {
                    let o_pi_cnt = adj_meta[nb]
                        .iter()
                        .filter(|&&(onb, obo, _, _, _)| {
                            el_idx[onb] == 2 && (obo == 2 || neg_q[onb])
                        })
                        .count();
                    acceptor_basicity[i] = if o_pi_cnt == 1 { 0.85 } else { 0.55 };
                } else if is_amide_c[nb] {
                    acceptor_basicity[i] = 0.85;
                } else if is_ester_or_acid_c[nb] {
                    acceptor_basicity[i] = 0.55;
                } else {
                    acceptor_basicity[i] = 0.70;
                }
            } else if !is_arom[i] && !pos_q[i] && !adj_ewg_o {
                is_sp3_o_acc[i] = true;
                acceptor_basicity[i] = 0.40;
            } else if is_arom[i] || adj_ewg_o {
                acceptor_basicity[i] = 0.20;
            }
        } else if el_idx[i] == 1 && !pos_q[i] && !is_nitro_n[i] {
            // Nitrogen acceptor classification & basicity proxy.
            if neg_q[i] {
                acceptor_basicity[i] = 1.00;
                is_strong_acc[i] = true;
            } else if (is_arom[i] && !has_h[i] && adj_meta[i].len() <= 2)
                || (!is_arom[i]
                    && adj_meta[i]
                        .iter()
                        .any(|&(nb, bo, _, _, _)| bo == 2 && el_idx[nb] == 0))
            {
                acceptor_basicity[i] = 0.70;
                is_strong_acc[i] = true;
            } else if !is_arom[i]
                && !is_sp2[i]
                && !adj_meta[i].iter().any(|&(nb, _, _, _, _)| {
                    is_carbonyl_c[nb]
                        || c_eq_s_c[nb]
                        || is_so_or_so2[nb]
                        || is_po[nb]
                        || is_arom[nb]
                })
            {
                acceptor_basicity[i] = 0.85;
                is_strong_acc[i] = true;
            } else if !is_arom[i]
                && adj_meta[i].iter().any(|&(nb, _, _, _, _)| is_arom[nb])
                && !adj_meta[i]
                    .iter()
                    .any(|&(nb, _, _, _, _)| is_carbonyl_c[nb] || is_so_or_so2[nb] || is_po[nb])
            {
                acceptor_basicity[i] = 0.20;
            }
        }
    }

    let is_any_acc: Vec<bool> = (0..n)
        .map(|i| is_strong_acc[i] || is_sp3_o_acc[i])
        .collect();
    let total_donors = is_donor_any.iter().filter(|&&v| v).count();
    let total_acceptors = is_any_acc.iter().filter(|&&v| v).count();
    let mol_donor_density = ((total_donors as f32) / (n.max(1) as f32)).clamp(0.0, 1.0);
    let mol_acc_density = ((total_acceptors as f32) / (n.max(1) as f32)).clamp(0.0, 1.0);

    // Feasible 5- and 6-membered intramolecular H-bond ring closure DAG DP per donor.
    // State per node u at shortest distance du: bit 0 = reachable ending with non-fused aromatic edge,
    // bit 1 = reachable ending with non-aromatic (or fused-pivot) edge; same for conjugated & aryl-locked.
    let mut is_chelated_enol_or_aryl = vec![false; n];
    let mut ring_acc_part = vec![false; n];
    let mut ring_bridge = vec![false; n];
    let mut chelate_partner_basicity = vec![0.0f32; n];
    let mut ring5_closure = vec![false; n];
    let mut ring6_closure = vec![false; n];
    let mut ring_sp3o_closure = vec![false; n];
    let mut ortho_aryl_locked = vec![false; n];

    let mut reach_mask = vec![0u8; n];
    let mut conj_mask = vec![0u8; n];
    let mut aryl_mask = vec![0u8; n];
    let mut back_ok = vec![false; n];
    let mut layer_nodes: [Vec<usize>; 5] = Default::default();

    for d_idx in 0..n {
        if !is_donor_on[d_idx] {
            continue;
        }
        reach_mask.fill(0);
        conj_mask.fill(0);
        aryl_mask.fill(0);
        for lv in &mut layer_nodes {
            lv.clear();
        }
        let spd_row = &spd[d_idx * n..(d_idx + 1) * n];
        reach_mask[d_idx] = 0b10; // start has no prior non-fused aromatic edge
        conj_mask[d_idx] = 0b10;
        layer_nodes[0].push(d_idx);

        for du in 0..4usize {
            let mut next_added = vec![false; n];
            let cur_len = layer_nodes[du].len();
            for idx_in_layer in 0..cur_len {
                let u = layer_nodes[du][idx_in_layer];
                let rm = reach_mask[u];
                if rm == 0 {
                    continue;
                }
                if u != d_idx && is_sp[u] {
                    continue;
                }
                let cm = conj_mask[u];
                let am = aryl_mask[u];
                for &(v, _bo, is_arom_e, is_conj_e, is_trans_e) in &adj_meta[u] {
                    if spd_row[v] as usize != du + 1 || is_trans_e {
                        continue;
                    }
                    // Reject two consecutive aromatic edges across a non-fused ring atom (prevents
                    // false meta/para 3-/4-hydroxypyridine or 3-substituted pyrrole closures).
                    let u_prev_nonarom_or_fused = (rm & 0b10) != 0 || (u != d_idx && is_fused[u]);
                    let allow_via_arom = u_prev_nonarom_or_fused;
                    let mut new_rm = 0u8;
                    if is_arom_e {
                        if allow_via_arom {
                            new_rm |= 0b01;
                        }
                    } else {
                        new_rm |= 0b10;
                    }
                    if new_rm == 0 {
                        continue;
                    }

                    let mut new_am = 0u8;
                    if is_arom_e {
                        if allow_via_arom {
                            new_am |= 0b01;
                        }
                    } else {
                        if (am & 0b10) != 0 || (am & 0b01) != 0 {
                            new_am |= 0b10;
                        }
                    }

                    let mut new_cm = 0u8;
                    let u_conj_ok = u == d_idx || is_sp2[u] || is_arom[u];
                    if u_conj_ok && is_conj_e && cm != 0 {
                        let c_allow_arom = (cm & 0b10) != 0 || (u != d_idx && is_fused[u]);
                        if is_arom_e {
                            if c_allow_arom {
                                new_cm |= 0b01;
                            }
                        } else {
                            new_cm |= 0b10;
                        }
                    }

                    let prev_rm = reach_mask[v];
                    reach_mask[v] |= new_rm;
                    conj_mask[v] |= new_cm;
                    aryl_mask[v] |= new_am;
                    if prev_rm == 0 && reach_mask[v] != 0 && !next_added[v] {
                        next_added[v] = true;
                        layer_nodes[du + 1].push(v);
                    }
                }
            }
        }

        let mut hit_targets: Vec<(usize, usize)> = Vec::new();
        for d in [3usize, 4usize] {
            for &a_idx in &layer_nodes[d] {
                if !is_any_acc[a_idx] || reach_mask[a_idx] == 0 {
                    continue;
                }
                hit_targets.push((a_idx, d));
                if d == 3 {
                    ring5_closure[d_idx] = true;
                } else {
                    ring6_closure[d_idx] = true;
                    if conj_mask[a_idx] != 0 && is_strong_acc[a_idx] {
                        is_chelated_enol_or_aryl[d_idx] = true;
                        is_chelated_enol_or_aryl[a_idx] = true;
                    }
                }
                if is_sp3_o_acc[a_idx] {
                    ring_sp3o_closure[d_idx] = true;
                }
                if aryl_mask[a_idx] != 0 {
                    ortho_aryl_locked[d_idx] = true;
                }
                ring_acc_part[a_idx] = true;
                if acceptor_basicity[a_idx] > chelate_partner_basicity[d_idx] {
                    chelate_partner_basicity[d_idx] = acceptor_basicity[a_idx];
                }
            }
        }

        if !hit_targets.is_empty() {
            back_ok.fill(false);
            for &(a_idx, _) in &hit_targets {
                back_ok[a_idx] = true;
            }
            for dist_back in (1..=3usize).rev() {
                for &u in &layer_nodes[dist_back] {
                    if reach_mask[u] == 0 || is_sp[u] {
                        continue;
                    }
                    let u_leads_to_hit = adj_meta[u].iter().any(|&(v, _, _, _, is_trans_e)| {
                        !is_trans_e && spd_row[v] as usize == dist_back + 1 && back_ok[v]
                    });
                    if u_leads_to_hit {
                        back_ok[u] = true;
                        ring_bridge[u] = true;
                    }
                }
            }
        }
    }

    // EWG-activated conjugated system check (for phenol/enol acidity proxy).
    let mut conj_ewg_within4 = vec![false; n];
    let mut q_ewg = VecDeque::with_capacity(n);
    let mut ewg_dist = vec![255u8; n];
    for i in 0..n {
        if !(has_h[i] && el_idx[i] == 2) {
            continue;
        }
        ewg_dist.fill(255);
        ewg_dist[i] = 0;
        q_ewg.clear();
        q_ewg.push_back(i);
        while let Some(u) = q_ewg.pop_front() {
            let du = ewg_dist[u];
            if du >= 5 {
                continue;
            }
            for &(v, _, _, is_conj_e, _) in &adj_meta[u] {
                if u != i && !is_conj_e {
                    continue;
                }
                if ewg_dist[v] == 255 {
                    ewg_dist[v] = du + 1;
                    if is_nitro_n[v]
                        || is_so_or_so2[v]
                        || is_carbonyl_c[v]
                        || (el_idx[v] == 0 && has_triple[v])
                    {
                        conj_ewg_within4[i] = true;
                        break;
                    }
                    if du + 1 < 5 && (is_arom[v] || is_sp2[v]) {
                        q_ewg.push_back(v);
                    }
                }
            }
            if conj_ewg_within4[i] {
                break;
            }
        }
    }

    // Assemble final 16 features at [92..108].
    for i in 0..n {
        let d_row = &spd[i * n..(i + 1) * n];
        let mut d2 = 0usize;
        let mut d3 = 0usize;
        let mut a2 = 0usize;
        let mut a3 = 0usize;
        for j in 0..n {
            let d = d_row[j];
            if (1..=2).contains(&d) {
                if is_donor_any[j] {
                    d2 += 1;
                }
                if is_any_acc[j] {
                    a2 += 1;
                }
            }
            if (1..=3).contains(&d) {
                if is_donor_any[j] {
                    d3 += 1;
                }
                if is_any_acc[j] {
                    a3 += 1;
                }
            }
        }

        let donor_acidity = if !has_h[i] {
            0.0
        } else if pos_q[i] && matches!(el_idx[i], 1 | 2) {
            1.00
        } else {
            match el_idx[i] {
                2 => {
                    if adj_meta[i]
                        .iter()
                        .any(|&(nb, _, _, _, _)| is_carbonyl_c[nb] || is_so_or_so2[nb] || is_po[nb])
                    {
                        1.00
                    } else if adj_meta[i].iter().any(|&(nb, _, _, _, _)| el_idx[nb] == 1) {
                        0.85
                    } else if adj_meta[i].iter().any(|&(nb, _, _, _, _)| el_idx[nb] == 2) {
                        0.70
                    } else if adj_meta[i].iter().any(|&(nb, _, _, _, _)| {
                        is_arom[nb] || (el_idx[nb] == 0 && is_sp2[nb] && !is_carbonyl_c[nb])
                    }) {
                        if is_chelated_enol_or_aryl[i] || conj_ewg_within4[i] {
                            0.85
                        } else {
                            0.70
                        }
                    } else {
                        0.25
                    }
                }
                1 => {
                    let ewg_nb_cnt = adj_meta[i]
                        .iter()
                        .filter(|&&(nb, _, _, _, _)| {
                            is_carbonyl_c[nb] || c_eq_s_c[nb] || is_so_or_so2[nb] || is_po[nb]
                        })
                        .count();
                    if ewg_nb_cnt >= 2
                        || adj_meta[i]
                            .iter()
                            .any(|&(nb, _, _, _, _)| is_so_or_so2[nb] || is_po[nb])
                    {
                        0.70
                    } else if is_arom[i] {
                        let arom_n_2hop = (0..n)
                            .filter(|&j| is_arom[j] && el_idx[j] == 1 && spd[i * n + j] <= 2)
                            .count();
                        if arom_n_2hop >= 2 {
                            0.70
                        } else {
                            0.55
                        }
                    } else if ewg_nb_cnt >= 1 {
                        0.55
                    } else if adj_meta[i]
                        .iter()
                        .any(|&(nb, _, _, _, _)| is_arom[nb] || el_idx[nb] == 1 || is_sp2[nb])
                    {
                        0.40
                    } else {
                        0.10
                    }
                }
                5 => 0.25,
                _ => 0.0,
            }
        };

        let out = &mut x2[i * out_nf..(i + 1) * out_nf];
        if ring5_closure[i] {
            out[92] = 1.0;
        }
        if ring6_closure[i] {
            out[93] = 1.0;
        }
        if ring_sp3o_closure[i] {
            out[94] = 1.0;
        }
        if ring_acc_part[i] {
            out[95] = 1.0;
        }
        if ring_bridge[i] {
            out[96] = 1.0;
        }
        if is_chelated_enol_or_aryl[i] {
            out[97] = 1.0;
        }
        if ortho_aryl_locked[i] {
            out[98] = 1.0;
        }
        out[99] = (d2.min(4) as f32) / 4.0;
        out[100] = (d3.min(6) as f32) / 6.0;
        out[101] = (a2.min(4) as f32) / 4.0;
        out[102] = (a3.min(6) as f32) / 6.0;
        out[103] = mol_donor_density;
        out[104] = mol_acc_density;
        out[105] = donor_acidity;
        out[106] = acceptor_basicity[i];
        out[107] = chelate_partner_basicity[i];
    }
}

/// Extract V2 heavy-atom graph and solvent features from an [`AnalytMol`] (fallible DoS-checked).
pub fn try_extract_nmr_graph_features_v2(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    try_extract_nmr_graph_features_v2_for_model(mol, solvent, true)
}

/// Extract V2 graph features with explicit model-version gating for `H2O/D2O`.
pub fn try_extract_nmr_graph_features_v2_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    let v1 = try_extract_nmr_graph_features_for_model(mol, solvent, has_solvent_physics)?;
    augment_v1_to_v2_features(&v1)
}

/// Deterministic V2 heavy-atom graph and solvent feature extractor for `mol`.
pub fn extract_nmr_graph_features_v2(mol: &AnalytMol, solvent: Option<&str>) -> NmrGraphFeatures {
    try_extract_nmr_graph_features_v2(mol, solvent)
        .expect("AnalytMol exceeds MAX_ATOMS/MAX_BONDS safety limit")
}

/// Extract `T25.1` heavy-atom graph, missing-flagged solvent physics, and H-bond features (`108`-dim).
pub fn try_extract_nmr_graph_features_t25_1(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    try_extract_nmr_graph_features_t25_1_for_model(mol, solvent, true)
}

/// Extract `T25.1` features (`108`-dim) with explicit model-version gating for `H2O/D2O`.
pub fn try_extract_nmr_graph_features_t25_1_for_model(
    mol: &AnalytMol,
    solvent: Option<&str>,
    has_solvent_physics: bool,
) -> Result<NmrGraphFeatures, NmrGnnError> {
    let v1 = try_extract_nmr_graph_features_for_model(mol, solvent, has_solvent_physics)?;
    augment_v1_to_t25_1_features(&v1)
}

/// Deterministic `T25.1` feature extractor for `mol`.
pub fn extract_nmr_graph_features_t25_1(
    mol: &AnalytMol,
    solvent: Option<&str>,
) -> NmrGraphFeatures {
    try_extract_nmr_graph_features_t25_1(mol, solvent)
        .expect("AnalytMol exceeds MAX_ATOMS/MAX_BONDS safety limit")
}

// ============================================================================
// Quantized Linear Layers, LayerNorm, GINE Layers & Ensembles
// ============================================================================

/// Per-row symmetric `int8` quantized linear layer (`y = (W_q * scale) x + bias`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weights_i8: Vec<i8>,
    pub scales: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Maximum finite parameter bounds for P2-5 / P2-12 deserialization and inference safety.
const MAX_WEIGHT_SCALE: f32 = 1e4;
const MAX_BIAS_ABS: f32 = 1e6;
const MAX_HEAD_BIAS_ABS: f32 = 1e3;
const MAX_NORM_PARAM_ABS: f32 = 1e4;
const MAX_EPS_ABS: f32 = 1e4;
const MIN_SIGMA_SCALE: f32 = 1e-3;
const MAX_SIGMA_SCALE: f32 = 1000.0;

fn check_finite_bounded(val: f32, max_abs: f32, label: &str) -> Result<f32, NmrGnnError> {
    if !val.is_finite() || val.abs() > max_abs {
        return Err(NmrGnnError::InvalidFormat(format!(
            "{label} ({val}) is non-finite or exceeds bound {max_abs}"
        )));
    }
    Ok(val)
}

fn check_positive_bounded(val: f32, max_val: f32, label: &str) -> Result<f32, NmrGnnError> {
    if !val.is_finite() || val <= 0.0 || val > max_val {
        return Err(NmrGnnError::InvalidFormat(format!(
            "{label} ({val}) must be finite in (0, {max_val}]"
        )));
    }
    Ok(val)
}

fn check_sigma_scale(val: f32, label: &str) -> Result<f32, NmrGnnError> {
    if !val.is_finite() || !(MIN_SIGMA_SCALE..=MAX_SIGMA_SCALE).contains(&val) {
        return Err(NmrGnnError::InvalidFormat(format!(
            "{label} ({val}) must be finite in [{MIN_SIGMA_SCALE}, {MAX_SIGMA_SCALE}]"
        )));
    }
    Ok(val)
}

impl QuantLinear {
    /// Quantize an `f32` row-major weight matrix `[out_dim * in_dim]` and `bias [out_dim]`.
    pub fn quantize_from_f32(
        out_dim: usize,
        in_dim: usize,
        weights: &[f32],
        bias: &[f32],
    ) -> Result<Self, NmrGnnError> {
        let expected_len = out_dim.checked_mul(in_dim).ok_or_else(|| {
            NmrGnnError::DimensionMismatch("QuantLinear dim overflow".to_string())
        })?;
        if weights.len() != expected_len {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "QuantLinear weight length {} != {} * {}",
                weights.len(),
                out_dim,
                in_dim
            )));
        }
        if bias.len() != out_dim {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "QuantLinear bias length {} != {}",
                bias.len(),
                out_dim
            )));
        }
        for &w in weights {
            if !w.is_finite() {
                return Err(NmrGnnError::InvalidFormat(
                    "non-finite weight in QuantLinear::quantize_from_f32".to_string(),
                ));
            }
        }
        for &b in bias {
            check_finite_bounded(b, MAX_BIAS_ABS, "QuantLinear bias")?;
        }
        let mut weights_i8 = vec![0i8; expected_len];
        let mut scales = vec![1.0f32; out_dim];

        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            check_positive_bounded(scale, MAX_WEIGHT_SCALE, "QuantLinear scale")?;
            scales[r] = scale;
            let dst = &mut weights_i8[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                let q = (row[c] / scale).round().clamp(-127.0, 127.0) as i8;
                dst[c] = q;
            }
        }

        Ok(Self {
            out_dim,
            in_dim,
            weights_i8,
            scales,
            bias: bias.to_vec(),
        })
    }

    /// Validate structural dimensions and finite parameter bounds.
    pub fn validate(&self, expected_out: usize, expected_in: usize) -> Result<(), NmrGnnError> {
        if self.out_dim != expected_out || self.in_dim != expected_in {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "QuantLinear dims ({}x{}) != expected ({expected_out}x{expected_in})",
                self.out_dim, self.in_dim
            )));
        }
        let expected_len = self.out_dim.checked_mul(self.in_dim).ok_or_else(|| {
            NmrGnnError::DimensionMismatch("QuantLinear dim overflow".to_string())
        })?;
        if self.weights_i8.len() != expected_len
            || self.scales.len() != self.out_dim
            || self.bias.len() != self.out_dim
        {
            return Err(NmrGnnError::DimensionMismatch(
                "QuantLinear internal buffer mismatch".to_string(),
            ));
        }
        for &s in &self.scales {
            check_positive_bounded(s, MAX_WEIGHT_SCALE, "QuantLinear scale")?;
        }
        for &b in &self.bias {
            check_finite_bounded(b, MAX_BIAS_ABS, "QuantLinear bias")?;
        }
        Ok(())
    }

    /// Construct a zero-weight layer (useful for tests).
    pub fn zeros(out_dim: usize, in_dim: usize) -> Self {
        Self {
            out_dim,
            in_dim,
            weights_i8: vec![0i8; out_dim * in_dim],
            scales: vec![1.0f32; out_dim],
            bias: vec![0.0f32; out_dim],
        }
    }

    /// Dequantize weights back to `f32` `[out_dim * in_dim]`.
    pub fn dequantize_weights(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim * self.in_dim];
        for r in 0..self.out_dim {
            let s = self.scales[r];
            let src = &self.weights_i8[r * self.in_dim..(r + 1) * self.in_dim];
            let dst = &mut out[r * self.in_dim..(r + 1) * self.in_dim];
            for c in 0..self.in_dim {
                dst[c] = (src[c] as f32) * s;
            }
        }
        out
    }

    /// Compute `out = W x + bias` where `input.len() == self.in_dim` and `out.len() == self.out_dim`.
    pub fn forward_into(&self, input: &[f32], out: &mut [f32]) {
        assert_eq!(input.len(), self.in_dim);
        assert_eq!(out.len(), self.out_dim);
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        if in_dim == 0 || out_dim == 0 {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: lengths of `weights_i8`, `scales`, `bias`, `input`, and `out` match dims.
            unsafe {
                neon_quant_matvec(
                    &self.weights_i8,
                    &self.scales,
                    &self.bias,
                    input,
                    out,
                    out_dim,
                    in_dim,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for (r, out_val) in out.iter_mut().enumerate() {
            let row = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut r_chunks = row.chunks_exact(4);
            let mut i_chunks = input.chunks_exact(4);
            for (rc, ic) in r_chunks.by_ref().zip(i_chunks.by_ref()) {
                acc0 += (rc[0] as f32) * ic[0];
                acc1 += (rc[1] as f32) * ic[1];
                acc2 += (rc[2] as f32) * ic[2];
                acc3 += (rc[3] as f32) * ic[3];
            }
            let mut tail = 0.0f32;
            for (&rw, &iv) in r_chunks.remainder().iter().zip(i_chunks.remainder()) {
                tail += (rw as f32) * iv;
            }
            *out_val = ((acc0 + acc2) + (acc1 + acc3) + tail) * self.scales[r] + self.bias[r];
        }
    }

    /// Batched `out[b, r] = W x[b, :] + bias[r]` over `batch` contiguous row vectors.
    pub fn forward_batch(&self, inputs: &[f32], batch: usize, outputs: &mut [f32]) {
        self.forward_batch_with_scratch(inputs, batch, outputs, None);
    }

    /// Batched `out[b, r] = W x[b, :] + bias[r]` reusing an optional dequantized-weight scratch
    /// buffer to keep input tiles hot in L1d without per-member allocations.
    pub(crate) fn forward_batch_with_scratch(
        &self,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
        dequant_scratch: Option<&mut Vec<f32>>,
    ) {
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        assert_eq!(inputs.len(), batch * in_dim);
        assert_eq!(outputs.len(), batch * out_dim);
        assert_eq!(self.weights_i8.len(), out_dim * in_dim);
        assert_eq!(self.scales.len(), out_dim);
        assert_eq!(self.bias.len(), out_dim);
        if batch == 0 || in_dim == 0 || out_dim == 0 {
            return;
        }
        if batch == 1 {
            self.forward_into(inputs, outputs);
            return;
        }

        #[cfg(target_arch = "aarch64")]
        {
            if let Some(w_buf) = dequant_scratch {
                if let Some(total) = out_dim.checked_mul(in_dim) {
                    if total <= 131_072 {
                        w_buf.resize(total, 0.0f32);
                        // SAFETY: bounds match `out_dim * in_dim`.
                        unsafe {
                            neon_dequantize_matrix_i8(
                                &self.weights_i8,
                                &self.scales,
                                out_dim,
                                in_dim,
                                w_buf,
                            );
                            neon_gemm_btiled_f32(
                                w_buf, &self.bias, inputs, batch, out_dim, in_dim, outputs,
                            );
                        }
                        return;
                    }
                }
            }
            if in_dim <= 512 && batch >= 4 {
                // SAFETY: `in_dim <= 512` fits in aligned 4-row stack panels.
                unsafe {
                    neon_forward_batch_panel4(
                        &self.weights_i8,
                        &self.scales,
                        &self.bias,
                        inputs,
                        batch,
                        out_dim,
                        in_dim,
                        outputs,
                    );
                }
                return;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = dequant_scratch;

        if in_dim <= 512 && batch >= 4 {
            let mut w0_buf = [0.0f32; 512];
            let mut w1_buf = [0.0f32; 512];
            let mut w2_buf = [0.0f32; 512];
            let mut w3_buf = [0.0f32; 512];
            let w0 = &mut w0_buf[..in_dim];
            let w1 = &mut w1_buf[..in_dim];
            let w2 = &mut w2_buf[..in_dim];
            let w3 = &mut w3_buf[..in_dim];

            let mut r = 0usize;
            while r + 4 <= out_dim {
                let row0 = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let row1 = &self.weights_i8[(r + 1) * in_dim..(r + 2) * in_dim];
                let row2 = &self.weights_i8[(r + 2) * in_dim..(r + 3) * in_dim];
                let row3 = &self.weights_i8[(r + 3) * in_dim..(r + 4) * in_dim];
                let s0 = self.scales[r];
                let s1 = self.scales[r + 1];
                let s2 = self.scales[r + 2];
                let s3 = self.scales[r + 3];
                for c in 0..in_dim {
                    w0[c] = (row0[c] as f32) * s0;
                    w1[c] = (row1[c] as f32) * s1;
                    w2[c] = (row2[c] as f32) * s2;
                    w3[c] = (row3[c] as f32) * s3;
                }
                let b0 = self.bias[r];
                let b1 = self.bias[r + 1];
                let b2 = self.bias[r + 2];
                let b3 = self.bias[r + 3];

                let mut b = 0usize;
                while b + 4 <= batch {
                    let (in0, rest) = inputs[b * in_dim..(b + 4) * in_dim].split_at(in_dim);
                    let (in1, rest) = rest.split_at(in_dim);
                    let (in2, in3) = rest.split_at(in_dim);
                    let mut acc = [[[0.0f32; 4]; 4]; 4];
                    let mut wc0 = w0.chunks_exact(4);
                    let mut wc1 = w1.chunks_exact(4);
                    let mut wc2 = w2.chunks_exact(4);
                    let mut wc3 = w3.chunks_exact(4);
                    let mut c0 = in0.chunks_exact(4);
                    let mut c1 = in1.chunks_exact(4);
                    let mut c2 = in2.chunks_exact(4);
                    let mut c3 = in3.chunks_exact(4);
                    for (((((((wr0, wr1), wr2), wr3), x0), x1), x2), x3) in wc0
                        .by_ref()
                        .zip(wc1.by_ref())
                        .zip(wc2.by_ref())
                        .zip(wc3.by_ref())
                        .zip(c0.by_ref())
                        .zip(c1.by_ref())
                        .zip(c2.by_ref())
                        .zip(c3.by_ref())
                    {
                        let ws = [wr0, wr1, wr2, wr3];
                        let xs = [x0, x1, x2, x3];
                        for rr in 0..4 {
                            for cc in 0..4 {
                                acc[rr][cc][0] += ws[rr][0] * xs[cc][0];
                                acc[rr][cc][1] += ws[rr][1] * xs[cc][1];
                                acc[rr][cc][2] += ws[rr][2] * xs[cc][2];
                                acc[rr][cc][3] += ws[rr][3] * xs[cc][3];
                            }
                        }
                    }
                    let mut tails = [[0.0f32; 4]; 4];
                    for (((((((&wr0, &wr1), &wr2), &wr3), &x0), &x1), &x2), &x3) in wc0
                        .remainder()
                        .iter()
                        .zip(wc1.remainder())
                        .zip(wc2.remainder())
                        .zip(wc3.remainder())
                        .zip(c0.remainder())
                        .zip(c1.remainder())
                        .zip(c2.remainder())
                        .zip(c3.remainder())
                    {
                        let wf = [wr0, wr1, wr2, wr3];
                        let xf = [x0, x1, x2, x3];
                        for rr in 0..4 {
                            for cc in 0..4 {
                                tails[rr][cc] += wf[rr] * xf[cc];
                            }
                        }
                    }
                    let biases = [b0, b1, b2, b3];
                    for cc in 0..4 {
                        let out_col =
                            &mut outputs[(b + cc) * out_dim + r..(b + cc) * out_dim + r + 4];
                        for rr in 0..4 {
                            out_col[rr] = acc[rr][cc][0]
                                + acc[rr][cc][1]
                                + acc[rr][cc][2]
                                + acc[rr][cc][3]
                                + tails[rr][cc]
                                + biases[rr];
                        }
                    }
                    b += 4;
                }
                while b < batch {
                    let in_row = &inputs[b * in_dim..(b + 1) * in_dim];
                    let mut acc = [[0.0f32; 4]; 4];
                    let mut wc0 = w0.chunks_exact(4);
                    let mut wc1 = w1.chunks_exact(4);
                    let mut wc2 = w2.chunks_exact(4);
                    let mut wc3 = w3.chunks_exact(4);
                    let mut ic = in_row.chunks_exact(4);
                    for ((((wr0, wr1), wr2), wr3), x) in wc0
                        .by_ref()
                        .zip(wc1.by_ref())
                        .zip(wc2.by_ref())
                        .zip(wc3.by_ref())
                        .zip(ic.by_ref())
                    {
                        let ws = [wr0, wr1, wr2, wr3];
                        for rr in 0..4 {
                            acc[rr][0] += ws[rr][0] * x[0];
                            acc[rr][1] += ws[rr][1] * x[1];
                            acc[rr][2] += ws[rr][2] * x[2];
                            acc[rr][3] += ws[rr][3] * x[3];
                        }
                    }
                    let mut tails = [0.0f32; 4];
                    for ((((&wr0, &wr1), &wr2), &wr3), &x) in wc0
                        .remainder()
                        .iter()
                        .zip(wc1.remainder())
                        .zip(wc2.remainder())
                        .zip(wc3.remainder())
                        .zip(ic.remainder())
                    {
                        tails[0] += wr0 * x;
                        tails[1] += wr1 * x;
                        tails[2] += wr2 * x;
                        tails[3] += wr3 * x;
                    }
                    let biases = [b0, b1, b2, b3];
                    let out_col = &mut outputs[b * out_dim + r..b * out_dim + r + 4];
                    for rr in 0..4 {
                        out_col[rr] = acc[rr][0]
                            + acc[rr][1]
                            + acc[rr][2]
                            + acc[rr][3]
                            + tails[rr]
                            + biases[rr];
                    }
                    b += 1;
                }
                r += 4;
            }
            while r < out_dim {
                let row = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let sc = self.scales[r];
                let bi = self.bias[r];
                for c in 0..in_dim {
                    w0[c] = (row[c] as f32) * sc;
                }
                for b in 0..batch {
                    let in_row = &inputs[b * in_dim..(b + 1) * in_dim];
                    let mut acc = [0.0f32; 4];
                    let mut wc = w0.chunks_exact(4);
                    let mut ic = in_row.chunks_exact(4);
                    for (wr, x) in wc.by_ref().zip(ic.by_ref()) {
                        acc[0] += wr[0] * x[0];
                        acc[1] += wr[1] * x[1];
                        acc[2] += wr[2] * x[2];
                        acc[3] += wr[3] * x[3];
                    }
                    let mut t = acc[0] + acc[1] + acc[2] + acc[3];
                    for (&wr, &x) in wc.remainder().iter().zip(ic.remainder()) {
                        t += wr * x;
                    }
                    outputs[b * out_dim + r] = t + bi;
                }
                r += 1;
            }
            return;
        }
        let mut b = 0usize;
        while b + 4 <= batch {
            let (in0, rest) = inputs[b * in_dim..(b + 4) * in_dim].split_at(in_dim);
            let (in1, rest) = rest.split_at(in_dim);
            let (in2, in3) = rest.split_at(in_dim);
            let (out0, out_rest) = outputs[b * out_dim..(b + 4) * out_dim].split_at_mut(out_dim);
            let (out1, out_rest) = out_rest.split_at_mut(out_dim);
            let (out2, out3) = out_rest.split_at_mut(out_dim);

            let mut r = 0usize;
            while r + 4 <= out_dim {
                let row0 = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let row1 = &self.weights_i8[(r + 1) * in_dim..(r + 2) * in_dim];
                let row2 = &self.weights_i8[(r + 2) * in_dim..(r + 3) * in_dim];
                let row3 = &self.weights_i8[(r + 3) * in_dim..(r + 4) * in_dim];
                let mut acc = [[[0.0f32; 4]; 4]; 4]; // [row 0..4][col 0..4][lane 0..4]
                let mut rc0 = row0.chunks_exact(4);
                let mut rc1 = row1.chunks_exact(4);
                let mut rc2 = row2.chunks_exact(4);
                let mut rc3 = row3.chunks_exact(4);
                let mut c0 = in0.chunks_exact(4);
                let mut c1 = in1.chunks_exact(4);
                let mut c2 = in2.chunks_exact(4);
                let mut c3 = in3.chunks_exact(4);
                for (((((((wr0, wr1), wr2), wr3), x0), x1), x2), x3) in rc0
                    .by_ref()
                    .zip(rc1.by_ref())
                    .zip(rc2.by_ref())
                    .zip(rc3.by_ref())
                    .zip(c0.by_ref())
                    .zip(c1.by_ref())
                    .zip(c2.by_ref())
                    .zip(c3.by_ref())
                {
                    let xs = [x0, x1, x2, x3];
                    let ws = [wr0, wr1, wr2, wr3];
                    for rr in 0..4 {
                        let w0 = ws[rr][0] as f32;
                        let w1 = ws[rr][1] as f32;
                        let w2 = ws[rr][2] as f32;
                        let w3 = ws[rr][3] as f32;
                        for cc in 0..4 {
                            acc[rr][cc][0] += w0 * xs[cc][0];
                            acc[rr][cc][1] += w1 * xs[cc][1];
                            acc[rr][cc][2] += w2 * xs[cc][2];
                            acc[rr][cc][3] += w3 * xs[cc][3];
                        }
                    }
                }
                let mut tails = [[0.0f32; 4]; 4];
                for (((((((wr0, wr1), wr2), wr3), x0), x1), x2), x3) in rc0
                    .remainder()
                    .iter()
                    .zip(rc1.remainder())
                    .zip(rc2.remainder())
                    .zip(rc3.remainder())
                    .zip(c0.remainder())
                    .zip(c1.remainder())
                    .zip(c2.remainder())
                    .zip(c3.remainder())
                {
                    let wf = [*wr0 as f32, *wr1 as f32, *wr2 as f32, *wr3 as f32];
                    let xf = [*x0, *x1, *x2, *x3];
                    for rr in 0..4 {
                        for cc in 0..4 {
                            tails[rr][cc] += wf[rr] * xf[cc];
                        }
                    }
                }
                for rr in 0..4 {
                    let sc = self.scales[r + rr];
                    let bi = self.bias[r + rr];
                    out0[r + rr] = (acc[rr][0][0]
                        + acc[rr][0][1]
                        + acc[rr][0][2]
                        + acc[rr][0][3]
                        + tails[rr][0])
                        * sc
                        + bi;
                    out1[r + rr] = (acc[rr][1][0]
                        + acc[rr][1][1]
                        + acc[rr][1][2]
                        + acc[rr][1][3]
                        + tails[rr][1])
                        * sc
                        + bi;
                    out2[r + rr] = (acc[rr][2][0]
                        + acc[rr][2][1]
                        + acc[rr][2][2]
                        + acc[rr][2][3]
                        + tails[rr][2])
                        * sc
                        + bi;
                    out3[r + rr] = (acc[rr][3][0]
                        + acc[rr][3][1]
                        + acc[rr][3][2]
                        + acc[rr][3][3]
                        + tails[rr][3])
                        * sc
                        + bi;
                }
                r += 4;
            }
            while r < out_dim {
                let row = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let mut s0 = [0.0f32; 4];
                let mut s1 = [0.0f32; 4];
                let mut s2 = [0.0f32; 4];
                let mut s3 = [0.0f32; 4];
                let mut rc = row.chunks_exact(4);
                let mut c0 = in0.chunks_exact(4);
                let mut c1 = in1.chunks_exact(4);
                let mut c2 = in2.chunks_exact(4);
                let mut c3 = in3.chunks_exact(4);
                for ((((wr, x0), x1), x2), x3) in rc
                    .by_ref()
                    .zip(c0.by_ref())
                    .zip(c1.by_ref())
                    .zip(c2.by_ref())
                    .zip(c3.by_ref())
                {
                    let w0 = wr[0] as f32;
                    let w1 = wr[1] as f32;
                    let w2 = wr[2] as f32;
                    let w3 = wr[3] as f32;
                    s0[0] += w0 * x0[0];
                    s0[1] += w1 * x0[1];
                    s0[2] += w2 * x0[2];
                    s0[3] += w3 * x0[3];
                    s1[0] += w0 * x1[0];
                    s1[1] += w1 * x1[1];
                    s1[2] += w2 * x1[2];
                    s1[3] += w3 * x1[3];
                    s2[0] += w0 * x2[0];
                    s2[1] += w1 * x2[1];
                    s2[2] += w2 * x2[2];
                    s2[3] += w3 * x2[3];
                    s3[0] += w0 * x3[0];
                    s3[1] += w1 * x3[1];
                    s3[2] += w2 * x3[2];
                    s3[3] += w3 * x3[3];
                }
                let mut t0 = s0[0] + s0[1] + s0[2] + s0[3];
                let mut t1 = s1[0] + s1[1] + s1[2] + s1[3];
                let mut t2 = s2[0] + s2[1] + s2[2] + s2[3];
                let mut t3 = s3[0] + s3[1] + s3[2] + s3[3];
                for ((((wr, x0), x1), x2), x3) in rc
                    .remainder()
                    .iter()
                    .zip(c0.remainder())
                    .zip(c1.remainder())
                    .zip(c2.remainder())
                    .zip(c3.remainder())
                {
                    let w = *wr as f32;
                    t0 += w * x0;
                    t1 += w * x1;
                    t2 += w * x2;
                    t3 += w * x3;
                }
                let sc = self.scales[r];
                let bi = self.bias[r];
                out0[r] = t0 * sc + bi;
                out1[r] = t1 * sc + bi;
                out2[r] = t2 * sc + bi;
                out3[r] = t3 * sc + bi;
                r += 1;
            }
            b += 4;
        }
        while b + 2 <= batch {
            let (in0, in1) = inputs[b * in_dim..(b + 2) * in_dim].split_at(in_dim);
            let (out0, out1) = outputs[b * out_dim..(b + 2) * out_dim].split_at_mut(out_dim);
            let mut r = 0usize;
            while r + 4 <= out_dim {
                let row0 = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let row1 = &self.weights_i8[(r + 1) * in_dim..(r + 2) * in_dim];
                let row2 = &self.weights_i8[(r + 2) * in_dim..(r + 3) * in_dim];
                let row3 = &self.weights_i8[(r + 3) * in_dim..(r + 4) * in_dim];
                let mut acc = [[[0.0f32; 4]; 2]; 4];
                let mut rc0 = row0.chunks_exact(4);
                let mut rc1 = row1.chunks_exact(4);
                let mut rc2 = row2.chunks_exact(4);
                let mut rc3 = row3.chunks_exact(4);
                let mut c0 = in0.chunks_exact(4);
                let mut c1 = in1.chunks_exact(4);
                for (((((wr0, wr1), wr2), wr3), x0), x1) in rc0
                    .by_ref()
                    .zip(rc1.by_ref())
                    .zip(rc2.by_ref())
                    .zip(rc3.by_ref())
                    .zip(c0.by_ref())
                    .zip(c1.by_ref())
                {
                    let ws = [wr0, wr1, wr2, wr3];
                    for rr in 0..4 {
                        let w0 = ws[rr][0] as f32;
                        let w1 = ws[rr][1] as f32;
                        let w2 = ws[rr][2] as f32;
                        let w3 = ws[rr][3] as f32;
                        acc[rr][0][0] += w0 * x0[0];
                        acc[rr][0][1] += w1 * x0[1];
                        acc[rr][0][2] += w2 * x0[2];
                        acc[rr][0][3] += w3 * x0[3];
                        acc[rr][1][0] += w0 * x1[0];
                        acc[rr][1][1] += w1 * x1[1];
                        acc[rr][1][2] += w2 * x1[2];
                        acc[rr][1][3] += w3 * x1[3];
                    }
                }
                let mut tails = [[0.0f32; 2]; 4];
                for (((((wr0, wr1), wr2), wr3), x0), x1) in rc0
                    .remainder()
                    .iter()
                    .zip(rc1.remainder())
                    .zip(rc2.remainder())
                    .zip(rc3.remainder())
                    .zip(c0.remainder())
                    .zip(c1.remainder())
                {
                    let wf = [*wr0 as f32, *wr1 as f32, *wr2 as f32, *wr3 as f32];
                    for rr in 0..4 {
                        tails[rr][0] += wf[rr] * x0;
                        tails[rr][1] += wf[rr] * x1;
                    }
                }
                for rr in 0..4 {
                    let sc = self.scales[r + rr];
                    let bi = self.bias[r + rr];
                    out0[r + rr] = (acc[rr][0][0]
                        + acc[rr][0][1]
                        + acc[rr][0][2]
                        + acc[rr][0][3]
                        + tails[rr][0])
                        * sc
                        + bi;
                    out1[r + rr] = (acc[rr][1][0]
                        + acc[rr][1][1]
                        + acc[rr][1][2]
                        + acc[rr][1][3]
                        + tails[rr][1])
                        * sc
                        + bi;
                }
                r += 4;
            }
            while r < out_dim {
                let row = &self.weights_i8[r * in_dim..(r + 1) * in_dim];
                let mut s0 = [0.0f32; 4];
                let mut s1 = [0.0f32; 4];
                let mut rc = row.chunks_exact(4);
                let mut c0 = in0.chunks_exact(4);
                let mut c1 = in1.chunks_exact(4);
                for ((wr, x0), x1) in rc.by_ref().zip(c0.by_ref()).zip(c1.by_ref()) {
                    let w0 = wr[0] as f32;
                    let w1 = wr[1] as f32;
                    let w2 = wr[2] as f32;
                    let w3 = wr[3] as f32;
                    s0[0] += w0 * x0[0];
                    s0[1] += w1 * x0[1];
                    s0[2] += w2 * x0[2];
                    s0[3] += w3 * x0[3];
                    s1[0] += w0 * x1[0];
                    s1[1] += w1 * x1[1];
                    s1[2] += w2 * x1[2];
                    s1[3] += w3 * x1[3];
                }
                let mut t0 = s0[0] + s0[1] + s0[2] + s0[3];
                let mut t1 = s1[0] + s1[1] + s1[2] + s1[3];
                for ((wr, x0), x1) in rc
                    .remainder()
                    .iter()
                    .zip(c0.remainder())
                    .zip(c1.remainder())
                {
                    let w = *wr as f32;
                    t0 += w * x0;
                    t1 += w * x1;
                }
                let sc = self.scales[r];
                let bi = self.bias[r];
                out0[r] = t0 * sc + bi;
                out1[r] = t1 * sc + bi;
                r += 1;
            }
            b += 2;
        }
        while b < batch {
            self.forward_into(
                &inputs[b * in_dim..(b + 1) * in_dim],
                &mut outputs[b * out_dim..(b + 1) * out_dim],
            );
            b += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dequant_row_i8(src: *const i8, scale: f32, len: usize, dst: *mut f32) {
    use std::arch::aarch64::*;
    let sc_vec = vdupq_n_f32(scale);
    let mut c = 0usize;
    while c + 16 <= len {
        let v = vld1q_s8(src.add(c));
        let lo16 = vmovl_s8(vget_low_s8(v));
        let hi16 = vmovl_s8(vget_high_s8(v));
        let q0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), sc_vec);
        let q1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), sc_vec);
        let q2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), sc_vec);
        let q3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), sc_vec);
        vst1q_f32(dst.add(c), q0);
        vst1q_f32(dst.add(c + 4), q1);
        vst1q_f32(dst.add(c + 8), q2);
        vst1q_f32(dst.add(c + 12), q3);
        c += 16;
    }
    while c + 4 <= len {
        let mut tmp = [0i8; 8];
        std::ptr::copy_nonoverlapping(src.add(c), tmp.as_mut_ptr(), 4);
        let v8 = vld1_s8(tmp.as_ptr());
        let v16 = vmovl_s8(v8);
        let v32 = vmovl_s16(vget_low_s16(v16));
        let f = vmulq_f32(vcvtq_f32_s32(v32), sc_vec);
        vst1q_f32(dst.add(c), f);
        c += 4;
    }
    while c < len {
        *dst.add(c) = (*src.add(c) as f32) * scale;
        c += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dequantize_matrix_i8(
    weights_i8: &[i8],
    scales: &[f32],
    out_dim: usize,
    in_dim: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(weights_i8.len(), out_dim * in_dim);
    debug_assert_eq!(scales.len(), out_dim);
    debug_assert_eq!(dst.len(), out_dim * in_dim);
    let src_base = weights_i8.as_ptr();
    let dst_base = dst.as_mut_ptr();
    for r in 0..out_dim {
        let off = r * in_dim;
        neon_dequant_row_i8(
            src_base.add(off),
            *scales.get_unchecked(r),
            in_dim,
            dst_base.add(off),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_quant_matvec(
    weights_i8: &[i8],
    scales: &[f32],
    bias: &[f32],
    input: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::aarch64::*;
    let mut r = 0usize;
    let w_ptr = weights_i8.as_ptr();
    let x_ptr = input.as_ptr();
    let o_ptr = out.as_mut_ptr();

    while r + 4 <= out_dim {
        let row0 = w_ptr.add(r * in_dim);
        let row1 = w_ptr.add((r + 1) * in_dim);
        let row2 = w_ptr.add((r + 2) * in_dim);
        let row3 = w_ptr.add((r + 3) * in_dim);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= in_dim {
            let x_lo = vld1q_f32(x_ptr.add(c));
            let x_hi = vld1q_f32(x_ptr.add(c + 4));

            let w0_16 = vmovl_s8(vld1_s8(row0.add(c)));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0_16))), x_lo);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0_16))), x_hi);

            let w1_16 = vmovl_s8(vld1_s8(row1.add(c)));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1_16))), x_lo);
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1_16))), x_hi);

            let w2_16 = vmovl_s8(vld1_s8(row2.add(c)));
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2_16))), x_lo);
            a2 = vfmaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2_16))), x_hi);

            let w3_16 = vmovl_s8(vld1_s8(row3.add(c)));
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3_16))), x_lo);
            a3 = vfmaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3_16))), x_hi);
            c += 8;
        }
        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        let mut t2 = 0.0f32;
        let mut t3 = 0.0f32;
        while c < in_dim {
            let xv = *x_ptr.add(c);
            t0 += (*row0.add(c) as f32) * xv;
            t1 += (*row1.add(c) as f32) * xv;
            t2 += (*row2.add(c) as f32) * xv;
            t3 += (*row3.add(c) as f32) * xv;
            c += 1;
        }
        let p01 = vpaddq_f32(a0, a1);
        let p23 = vpaddq_f32(a2, a3);
        let sum4 = vpaddq_f32(p01, p23);
        let tail_arr = [t0, t1, t2, t3];
        let tail4 = vld1q_f32(tail_arr.as_ptr());
        let sc4 = vld1q_f32(scales.as_ptr().add(r));
        let b4 = vld1q_f32(bias.as_ptr().add(r));
        let res = vfmaq_f32(b4, vaddq_f32(sum4, tail4), sc4);
        vst1q_f32(o_ptr.add(r), res);
        r += 4;
    }
    while r < out_dim {
        let row = w_ptr.add(r * in_dim);
        let mut a = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= in_dim {
            let x_lo = vld1q_f32(x_ptr.add(c));
            let x_hi = vld1q_f32(x_ptr.add(c + 4));
            let w16 = vmovl_s8(vld1_s8(row.add(c)));
            a = vfmaq_f32(a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))), x_lo);
            a = vfmaq_f32(a, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), x_hi);
            c += 8;
        }
        let mut t = vaddvq_f32(a);
        while c < in_dim {
            t += (*row.add(c) as f32) * *x_ptr.add(c);
            c += 1;
        }
        *o_ptr.add(r) = t * *scales.get_unchecked(r) + *bias.get_unchecked(r);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_gemm_4x4_f32(
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    w3: *const f32,
    bias4: std::arch::aarch64::float32x4_t,
    inputs: *const f32,
    outputs: *mut f32,
    b_start: usize,
    b_end: usize,
    r: usize,
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::aarch64::*;
    let mut b = b_start;
    while b + 4 <= b_end {
        let x0 = inputs.add(b * in_dim);
        let x1 = x0.add(in_dim);
        let x2 = x1.add(in_dim);
        let x3 = x2.add(in_dim);

        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a02 = vdupq_n_f32(0.0);
        let mut a03 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a12 = vdupq_n_f32(0.0);
        let mut a13 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a22 = vdupq_n_f32(0.0);
        let mut a23 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut a32 = vdupq_n_f32(0.0);
        let mut a33 = vdupq_n_f32(0.0);

        let mut c = 0usize;
        while c + 8 <= in_dim {
            let vw0a = vld1q_f32(w0.add(c));
            let vw1a = vld1q_f32(w1.add(c));
            let vw2a = vld1q_f32(w2.add(c));
            let vw3a = vld1q_f32(w3.add(c));
            let vx0a = vld1q_f32(x0.add(c));
            let vx1a = vld1q_f32(x1.add(c));
            let vx2a = vld1q_f32(x2.add(c));
            let vx3a = vld1q_f32(x3.add(c));

            a00 = vfmaq_f32(a00, vw0a, vx0a);
            a01 = vfmaq_f32(a01, vw0a, vx1a);
            a02 = vfmaq_f32(a02, vw0a, vx2a);
            a03 = vfmaq_f32(a03, vw0a, vx3a);
            a10 = vfmaq_f32(a10, vw1a, vx0a);
            a11 = vfmaq_f32(a11, vw1a, vx1a);
            a12 = vfmaq_f32(a12, vw1a, vx2a);
            a13 = vfmaq_f32(a13, vw1a, vx3a);
            a20 = vfmaq_f32(a20, vw2a, vx0a);
            a21 = vfmaq_f32(a21, vw2a, vx1a);
            a22 = vfmaq_f32(a22, vw2a, vx2a);
            a23 = vfmaq_f32(a23, vw2a, vx3a);
            a30 = vfmaq_f32(a30, vw3a, vx0a);
            a31 = vfmaq_f32(a31, vw3a, vx1a);
            a32 = vfmaq_f32(a32, vw3a, vx2a);
            a33 = vfmaq_f32(a33, vw3a, vx3a);

            let vw0b = vld1q_f32(w0.add(c + 4));
            let vw1b = vld1q_f32(w1.add(c + 4));
            let vw2b = vld1q_f32(w2.add(c + 4));
            let vw3b = vld1q_f32(w3.add(c + 4));
            let vx0b = vld1q_f32(x0.add(c + 4));
            let vx1b = vld1q_f32(x1.add(c + 4));
            let vx2b = vld1q_f32(x2.add(c + 4));
            let vx3b = vld1q_f32(x3.add(c + 4));

            a00 = vfmaq_f32(a00, vw0b, vx0b);
            a01 = vfmaq_f32(a01, vw0b, vx1b);
            a02 = vfmaq_f32(a02, vw0b, vx2b);
            a03 = vfmaq_f32(a03, vw0b, vx3b);
            a10 = vfmaq_f32(a10, vw1b, vx0b);
            a11 = vfmaq_f32(a11, vw1b, vx1b);
            a12 = vfmaq_f32(a12, vw1b, vx2b);
            a13 = vfmaq_f32(a13, vw1b, vx3b);
            a20 = vfmaq_f32(a20, vw2b, vx0b);
            a21 = vfmaq_f32(a21, vw2b, vx1b);
            a22 = vfmaq_f32(a22, vw2b, vx2b);
            a23 = vfmaq_f32(a23, vw2b, vx3b);
            a30 = vfmaq_f32(a30, vw3b, vx0b);
            a31 = vfmaq_f32(a31, vw3b, vx1b);
            a32 = vfmaq_f32(a32, vw3b, vx2b);
            a33 = vfmaq_f32(a33, vw3b, vx3b);
            c += 8;
        }
        while c + 4 <= in_dim {
            let vw0a = vld1q_f32(w0.add(c));
            let vw1a = vld1q_f32(w1.add(c));
            let vw2a = vld1q_f32(w2.add(c));
            let vw3a = vld1q_f32(w3.add(c));
            let vx0a = vld1q_f32(x0.add(c));
            let vx1a = vld1q_f32(x1.add(c));
            let vx2a = vld1q_f32(x2.add(c));
            let vx3a = vld1q_f32(x3.add(c));
            a00 = vfmaq_f32(a00, vw0a, vx0a);
            a01 = vfmaq_f32(a01, vw0a, vx1a);
            a02 = vfmaq_f32(a02, vw0a, vx2a);
            a03 = vfmaq_f32(a03, vw0a, vx3a);
            a10 = vfmaq_f32(a10, vw1a, vx0a);
            a11 = vfmaq_f32(a11, vw1a, vx1a);
            a12 = vfmaq_f32(a12, vw1a, vx2a);
            a13 = vfmaq_f32(a13, vw1a, vx3a);
            a20 = vfmaq_f32(a20, vw2a, vx0a);
            a21 = vfmaq_f32(a21, vw2a, vx1a);
            a22 = vfmaq_f32(a22, vw2a, vx2a);
            a23 = vfmaq_f32(a23, vw2a, vx3a);
            a30 = vfmaq_f32(a30, vw3a, vx0a);
            a31 = vfmaq_f32(a31, vw3a, vx1a);
            a32 = vfmaq_f32(a32, vw3a, vx2a);
            a33 = vfmaq_f32(a33, vw3a, vx3a);
            c += 4;
        }
        let mut s0 = vpaddq_f32(vpaddq_f32(a00, a10), vpaddq_f32(a20, a30));
        let mut s1 = vpaddq_f32(vpaddq_f32(a01, a11), vpaddq_f32(a21, a31));
        let mut s2 = vpaddq_f32(vpaddq_f32(a02, a12), vpaddq_f32(a22, a32));
        let mut s3 = vpaddq_f32(vpaddq_f32(a03, a13), vpaddq_f32(a23, a33));
        while c < in_dim {
            let w_arr = [*w0.add(c), *w1.add(c), *w2.add(c), *w3.add(c)];
            let vw = vld1q_f32(w_arr.as_ptr());
            s0 = vfmaq_f32(s0, vw, vdupq_n_f32(*x0.add(c)));
            s1 = vfmaq_f32(s1, vw, vdupq_n_f32(*x1.add(c)));
            s2 = vfmaq_f32(s2, vw, vdupq_n_f32(*x2.add(c)));
            s3 = vfmaq_f32(s3, vw, vdupq_n_f32(*x3.add(c)));
            c += 1;
        }
        vst1q_f32(outputs.add(b * out_dim + r), vaddq_f32(s0, bias4));
        vst1q_f32(outputs.add((b + 1) * out_dim + r), vaddq_f32(s1, bias4));
        vst1q_f32(outputs.add((b + 2) * out_dim + r), vaddq_f32(s2, bias4));
        vst1q_f32(outputs.add((b + 3) * out_dim + r), vaddq_f32(s3, bias4));
        b += 4;
    }
    while b + 2 <= b_end {
        let x0 = inputs.add(b * in_dim);
        let x1 = x0.add(in_dim);
        let mut a00 = vdupq_n_f32(0.0);
        let mut a01 = vdupq_n_f32(0.0);
        let mut a10 = vdupq_n_f32(0.0);
        let mut a11 = vdupq_n_f32(0.0);
        let mut a20 = vdupq_n_f32(0.0);
        let mut a21 = vdupq_n_f32(0.0);
        let mut a30 = vdupq_n_f32(0.0);
        let mut a31 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 4 <= in_dim {
            let vw0 = vld1q_f32(w0.add(c));
            let vw1 = vld1q_f32(w1.add(c));
            let vw2 = vld1q_f32(w2.add(c));
            let vw3 = vld1q_f32(w3.add(c));
            let vx0 = vld1q_f32(x0.add(c));
            let vx1 = vld1q_f32(x1.add(c));
            a00 = vfmaq_f32(a00, vw0, vx0);
            a01 = vfmaq_f32(a01, vw0, vx1);
            a10 = vfmaq_f32(a10, vw1, vx0);
            a11 = vfmaq_f32(a11, vw1, vx1);
            a20 = vfmaq_f32(a20, vw2, vx0);
            a21 = vfmaq_f32(a21, vw2, vx1);
            a30 = vfmaq_f32(a30, vw3, vx0);
            a31 = vfmaq_f32(a31, vw3, vx1);
            c += 4;
        }
        let mut s0 = vpaddq_f32(vpaddq_f32(a00, a10), vpaddq_f32(a20, a30));
        let mut s1 = vpaddq_f32(vpaddq_f32(a01, a11), vpaddq_f32(a21, a31));
        while c < in_dim {
            let w_arr = [*w0.add(c), *w1.add(c), *w2.add(c), *w3.add(c)];
            let vw = vld1q_f32(w_arr.as_ptr());
            s0 = vfmaq_f32(s0, vw, vdupq_n_f32(*x0.add(c)));
            s1 = vfmaq_f32(s1, vw, vdupq_n_f32(*x1.add(c)));
            c += 1;
        }
        vst1q_f32(outputs.add(b * out_dim + r), vaddq_f32(s0, bias4));
        vst1q_f32(outputs.add((b + 1) * out_dim + r), vaddq_f32(s1, bias4));
        b += 2;
    }
    while b < b_end {
        let x0 = inputs.add(b * in_dim);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 4 <= in_dim {
            let vx = vld1q_f32(x0.add(c));
            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(c)), vx);
            a1 = vfmaq_f32(a1, vld1q_f32(w1.add(c)), vx);
            a2 = vfmaq_f32(a2, vld1q_f32(w2.add(c)), vx);
            a3 = vfmaq_f32(a3, vld1q_f32(w3.add(c)), vx);
            c += 4;
        }
        let mut s0 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
        while c < in_dim {
            let w_arr = [*w0.add(c), *w1.add(c), *w2.add(c), *w3.add(c)];
            let vw = vld1q_f32(w_arr.as_ptr());
            s0 = vfmaq_f32(s0, vw, vdupq_n_f32(*x0.add(c)));
            c += 1;
        }
        vst1q_f32(outputs.add(b * out_dim + r), vaddq_f32(s0, bias4));
        b += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_gemm_tail_rows_f32(
    w_base: *const f32,
    bias: &[f32],
    inputs: *const f32,
    outputs: *mut f32,
    b_start: usize,
    b_end: usize,
    r_start: usize,
    out_dim: usize,
    in_dim: usize,
) {
    use std::arch::aarch64::*;
    let mut r = r_start;
    while r + 2 <= out_dim {
        let w0 = w_base.add(r * in_dim);
        let w1 = w_base.add((r + 1) * in_dim);
        let b0 = *bias.get_unchecked(r);
        let b1 = *bias.get_unchecked(r + 1);
        let mut b = b_start;
        while b + 4 <= b_end {
            let x0 = inputs.add(b * in_dim);
            let x1 = x0.add(in_dim);
            let x2 = x1.add(in_dim);
            let x3 = x2.add(in_dim);
            let mut a00 = vdupq_n_f32(0.0);
            let mut a01 = vdupq_n_f32(0.0);
            let mut a02 = vdupq_n_f32(0.0);
            let mut a03 = vdupq_n_f32(0.0);
            let mut a10 = vdupq_n_f32(0.0);
            let mut a11 = vdupq_n_f32(0.0);
            let mut a12 = vdupq_n_f32(0.0);
            let mut a13 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 4 <= in_dim {
                let vw0 = vld1q_f32(w0.add(c));
                let vw1 = vld1q_f32(w1.add(c));
                let vx0 = vld1q_f32(x0.add(c));
                let vx1 = vld1q_f32(x1.add(c));
                let vx2 = vld1q_f32(x2.add(c));
                let vx3 = vld1q_f32(x3.add(c));
                a00 = vfmaq_f32(a00, vw0, vx0);
                a01 = vfmaq_f32(a01, vw0, vx1);
                a02 = vfmaq_f32(a02, vw0, vx2);
                a03 = vfmaq_f32(a03, vw0, vx3);
                a10 = vfmaq_f32(a10, vw1, vx0);
                a11 = vfmaq_f32(a11, vw1, vx1);
                a12 = vfmaq_f32(a12, vw1, vx2);
                a13 = vfmaq_f32(a13, vw1, vx3);
                c += 4;
            }
            let p0 = vpaddq_f32(a00, a10);
            let p1 = vpaddq_f32(a01, a11);
            let p2 = vpaddq_f32(a02, a12);
            let p3 = vpaddq_f32(a03, a13);
            let mut t00 = vgetq_lane_f32(p0, 0) + vgetq_lane_f32(p0, 1);
            let mut t10 = vgetq_lane_f32(p0, 2) + vgetq_lane_f32(p0, 3);
            let mut t01 = vgetq_lane_f32(p1, 0) + vgetq_lane_f32(p1, 1);
            let mut t11 = vgetq_lane_f32(p1, 2) + vgetq_lane_f32(p1, 3);
            let mut t02 = vgetq_lane_f32(p2, 0) + vgetq_lane_f32(p2, 1);
            let mut t12 = vgetq_lane_f32(p2, 2) + vgetq_lane_f32(p2, 3);
            let mut t03 = vgetq_lane_f32(p3, 0) + vgetq_lane_f32(p3, 1);
            let mut t13 = vgetq_lane_f32(p3, 2) + vgetq_lane_f32(p3, 3);
            while c < in_dim {
                let rw0 = *w0.add(c);
                let rw1 = *w1.add(c);
                let fx0 = *x0.add(c);
                let fx1 = *x1.add(c);
                let fx2 = *x2.add(c);
                let fx3 = *x3.add(c);
                t00 += rw0 * fx0;
                t10 += rw1 * fx0;
                t01 += rw0 * fx1;
                t11 += rw1 * fx1;
                t02 += rw0 * fx2;
                t12 += rw1 * fx2;
                t03 += rw0 * fx3;
                t13 += rw1 * fx3;
                c += 1;
            }
            *outputs.add(b * out_dim + r) = t00 + b0;
            *outputs.add(b * out_dim + r + 1) = t10 + b1;
            *outputs.add((b + 1) * out_dim + r) = t01 + b0;
            *outputs.add((b + 1) * out_dim + r + 1) = t11 + b1;
            *outputs.add((b + 2) * out_dim + r) = t02 + b0;
            *outputs.add((b + 2) * out_dim + r + 1) = t12 + b1;
            *outputs.add((b + 3) * out_dim + r) = t03 + b0;
            *outputs.add((b + 3) * out_dim + r + 1) = t13 + b1;
            b += 4;
        }
        while b < b_end {
            let x0 = inputs.add(b * in_dim);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 4 <= in_dim {
                let vx = vld1q_f32(x0.add(c));
                a0 = vfmaq_f32(a0, vld1q_f32(w0.add(c)), vx);
                a1 = vfmaq_f32(a1, vld1q_f32(w1.add(c)), vx);
                c += 4;
            }
            let mut s0 = vaddvq_f32(a0);
            let mut s1 = vaddvq_f32(a1);
            while c < in_dim {
                let xv = *x0.add(c);
                s0 += *w0.add(c) * xv;
                s1 += *w1.add(c) * xv;
                c += 1;
            }
            *outputs.add(b * out_dim + r) = s0 + b0;
            *outputs.add(b * out_dim + r + 1) = s1 + b1;
            b += 1;
        }
        r += 2;
    }
    while r < out_dim {
        let w0 = w_base.add(r * in_dim);
        let bi = *bias.get_unchecked(r);
        for b in b_start..b_end {
            let x0 = inputs.add(b * in_dim);
            let mut a = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 4 <= in_dim {
                a = vfmaq_f32(a, vld1q_f32(w0.add(c)), vld1q_f32(x0.add(c)));
                c += 4;
            }
            let mut s = vaddvq_f32(a);
            while c < in_dim {
                s += *w0.add(c) * *x0.add(c);
                c += 1;
            }
            *outputs.add(b * out_dim + r) = s + bi;
        }
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_gemm_btiled_f32(
    w_dequant: &[f32],
    bias: &[f32],
    inputs: &[f32],
    batch: usize,
    out_dim: usize,
    in_dim: usize,
    outputs: &mut [f32],
) {
    use std::arch::aarch64::*;
    let b_tile = if in_dim <= 192 { 64 } else { 32 };
    let w_ptr = w_dequant.as_ptr();
    let in_ptr = inputs.as_ptr();
    let out_ptr = outputs.as_mut_ptr();
    let bias_ptr = bias.as_ptr();

    let mut b0 = 0usize;
    while b0 < batch {
        let b1 = (b0 + b_tile).min(batch);
        let mut r = 0usize;
        while r + 4 <= out_dim {
            let w0 = w_ptr.add(r * in_dim);
            let w1 = w_ptr.add((r + 1) * in_dim);
            let w2 = w_ptr.add((r + 2) * in_dim);
            let w3 = w_ptr.add((r + 3) * in_dim);
            let bias4 = vld1q_f32(bias_ptr.add(r));
            neon_gemm_4x4_f32(
                w0, w1, w2, w3, bias4, in_ptr, out_ptr, b0, b1, r, out_dim, in_dim,
            );
            r += 4;
        }
        if r < out_dim {
            neon_gemm_tail_rows_f32(w_ptr, bias, in_ptr, out_ptr, b0, b1, r, out_dim, in_dim);
        }
        b0 = b1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_forward_batch_panel4(
    weights_i8: &[i8],
    scales: &[f32],
    bias: &[f32],
    inputs: &[f32],
    batch: usize,
    out_dim: usize,
    in_dim: usize,
    outputs: &mut [f32],
) {
    use std::arch::aarch64::*;
    #[repr(align(16))]
    struct AlignedPanel([f32; 512]);
    let mut w0_buf = AlignedPanel([0.0f32; 512]);
    let mut w1_buf = AlignedPanel([0.0f32; 512]);
    let mut w2_buf = AlignedPanel([0.0f32; 512]);
    let mut w3_buf = AlignedPanel([0.0f32; 512]);

    let src_ptr = weights_i8.as_ptr();
    let in_ptr = inputs.as_ptr();
    let out_ptr = outputs.as_mut_ptr();
    let mut r = 0usize;
    while r + 4 <= out_dim {
        neon_dequant_row_i8(
            src_ptr.add(r * in_dim),
            *scales.get_unchecked(r),
            in_dim,
            w0_buf.0.as_mut_ptr(),
        );
        neon_dequant_row_i8(
            src_ptr.add((r + 1) * in_dim),
            *scales.get_unchecked(r + 1),
            in_dim,
            w1_buf.0.as_mut_ptr(),
        );
        neon_dequant_row_i8(
            src_ptr.add((r + 2) * in_dim),
            *scales.get_unchecked(r + 2),
            in_dim,
            w2_buf.0.as_mut_ptr(),
        );
        neon_dequant_row_i8(
            src_ptr.add((r + 3) * in_dim),
            *scales.get_unchecked(r + 3),
            in_dim,
            w3_buf.0.as_mut_ptr(),
        );
        let bias4 = vld1q_f32(bias.as_ptr().add(r));
        neon_gemm_4x4_f32(
            w0_buf.0.as_ptr(),
            w1_buf.0.as_ptr(),
            w2_buf.0.as_ptr(),
            w3_buf.0.as_ptr(),
            bias4,
            in_ptr,
            out_ptr,
            0,
            batch,
            r,
            out_dim,
            in_dim,
        );
        r += 4;
    }
    while r < out_dim {
        neon_dequant_row_i8(
            src_ptr.add(r * in_dim),
            *scales.get_unchecked(r),
            in_dim,
            w0_buf.0.as_mut_ptr(),
        );
        let bi = *bias.get_unchecked(r);
        let w0 = w0_buf.0.as_ptr();
        for b in 0..batch {
            let x0 = in_ptr.add(b * in_dim);
            let mut a = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 4 <= in_dim {
                a = vfmaq_f32(a, vld1q_f32(w0.add(c)), vld1q_f32(x0.add(c)));
                c += 4;
            }
            let mut s = vaddvq_f32(a);
            while c < in_dim {
                s += *w0.add(c) * *x0.add(c);
                c += 1;
            }
            *out_ptr.add(b * out_dim + r) = s + bi;
        }
        r += 1;
    }
}

/// Affine LayerNorm parameters (`eps = 1e-5` population variance matching `torch.nn.LayerNorm`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerNormParams {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNormParams {
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0f32; dim],
            beta: vec![0.0f32; dim],
        }
    }

    pub fn validate(&self, expected_dim: usize) -> Result<(), NmrGnnError> {
        if self.dim != expected_dim {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "LayerNorm dim {} != expected {expected_dim}",
                self.dim
            )));
        }
        if self.gamma.len() != self.dim || self.beta.len() != self.dim {
            return Err(NmrGnnError::DimensionMismatch(
                "LayerNorm internal buffer mismatch".to_string(),
            ));
        }
        for &g in &self.gamma {
            check_finite_bounded(g, MAX_NORM_PARAM_ABS, "LayerNorm gamma")?;
        }
        for &b in &self.beta {
            check_finite_bounded(b, MAX_NORM_PARAM_ABS, "LayerNorm beta")?;
        }
        Ok(())
    }

    #[inline]
    fn compute_mean_and_inv_std(&self, x: &[f32]) -> (f32, f32) {
        let dim = self.dim;
        let n = dim as f32;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `x.len() == dim`.
        unsafe {
            use std::arch::aarch64::*;
            let xp = x.as_ptr();
            let mut s = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c + 4 <= dim {
                s = vaddq_f32(s, vld1q_f32(xp.add(c)));
                c += 4;
            }
            let mut sum = vaddvq_f32(s);
            while c < dim {
                sum += *xp.add(c);
                c += 1;
            }
            let mean = sum / n;
            let vmean = vdupq_n_f32(mean);
            let mut vv = vdupq_n_f32(0.0);
            c = 0;
            while c + 4 <= dim {
                let d = vsubq_f32(vld1q_f32(xp.add(c)), vmean);
                vv = vfmaq_f32(vv, d, d);
                c += 4;
            }
            let mut vsum = vaddvq_f32(vv);
            while c < dim {
                let d = *xp.add(c) - mean;
                vsum += d * d;
                c += 1;
            }
            let inv_std = 1.0f32 / (vsum / n + LAYER_NORM_EPS).sqrt();
            (mean, inv_std)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut s = [0.0f32; 4];
            let mut xc = x.chunks_exact(4);
            for c in xc.by_ref() {
                s[0] += c[0];
                s[1] += c[1];
                s[2] += c[2];
                s[3] += c[3];
            }
            let mut sum = s[0] + s[1] + s[2] + s[3];
            for &v in xc.remainder() {
                sum += v;
            }
            let mean = sum / n;

            let mut v4 = [0.0f32; 4];
            let mut vc = x.chunks_exact(4);
            for c in vc.by_ref() {
                let d0 = c[0] - mean;
                let d1 = c[1] - mean;
                let d2 = c[2] - mean;
                let d3 = c[3] - mean;
                v4[0] += d0 * d0;
                v4[1] += d1 * d1;
                v4[2] += d2 * d2;
                v4[3] += d3 * d3;
            }
            let mut vsum = v4[0] + v4[1] + v4[2] + v4[3];
            for &v in vc.remainder() {
                let d = v - mean;
                vsum += d * d;
            }
            let inv_std = 1.0f32 / (vsum / n + LAYER_NORM_EPS).sqrt();
            (mean, inv_std)
        }
    }

    pub fn forward_inplace(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim);
        assert_eq!(self.gamma.len(), self.dim);
        assert_eq!(self.beta.len(), self.dim);
        if self.dim == 0 {
            return;
        }
        let (mean, inv_std) = self.compute_mean_and_inv_std(x);
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: lengths checked above.
            unsafe {
                use std::arch::aarch64::*;
                let dim = self.dim;
                let xp = x.as_mut_ptr();
                let gp = self.gamma.as_ptr();
                let bp = self.beta.as_ptr();
                let vmean = vdupq_n_f32(mean);
                let vinv = vdupq_n_f32(inv_std);
                let mut c = 0usize;
                while c + 4 <= dim {
                    let xv = vld1q_f32(xp.add(c));
                    let norm = vmulq_f32(vsubq_f32(xv, vmean), vinv);
                    let res = vfmaq_f32(vld1q_f32(bp.add(c)), norm, vld1q_f32(gp.add(c)));
                    vst1q_f32(xp.add(c), res);
                    c += 4;
                }
                while c < dim {
                    *xp.add(c) = (*xp.add(c) - mean) * inv_std * *gp.add(c) + *bp.add(c);
                    c += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for ((xv, &g), &b) in x.iter_mut().zip(self.gamma.iter()).zip(self.beta.iter()) {
            *xv = (*xv - mean) * inv_std * g + b;
        }
    }

    /// Apply affine LayerNorm immediately followed by SiLU (`x = silu(LN(x))`).
    pub(crate) fn forward_inplace_silu(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim);
        assert_eq!(self.gamma.len(), self.dim);
        assert_eq!(self.beta.len(), self.dim);
        if self.dim == 0 {
            return;
        }
        let (mean, inv_std) = self.compute_mean_and_inv_std(x);
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: lengths checked above.
            unsafe {
                use std::arch::aarch64::*;
                let dim = self.dim;
                let xp = x.as_mut_ptr();
                let gp = self.gamma.as_ptr();
                let bp = self.beta.as_ptr();
                let vmean = vdupq_n_f32(mean);
                let vinv = vdupq_n_f32(inv_std);
                let ones = vdupq_n_f32(1.0);
                let mut c = 0usize;
                while c + 4 <= dim {
                    let xv = vld1q_f32(xp.add(c));
                    let norm = vmulq_f32(vsubq_f32(xv, vmean), vinv);
                    let y = vfmaq_f32(vld1q_f32(bp.add(c)), norm, vld1q_f32(gp.add(c)));
                    let ex = fast_exp_f32x4(vnegq_f32(y));
                    let s = vdivq_f32(y, vaddq_f32(ones, ex));
                    vst1q_f32(xp.add(c), s);
                    c += 4;
                }
                while c < dim {
                    let y = (*xp.add(c) - mean) * inv_std * *gp.add(c) + *bp.add(c);
                    *xp.add(c) = silu(y);
                    c += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for ((xv, &g), &b) in x.iter_mut().zip(self.gamma.iter()).zip(self.beta.iter()) {
            let y = (*xv - mean) * inv_std * g + b;
            *xv = silu(y);
        }
    }

    /// Apply affine LayerNorm + SiLU onto `ee` and add into residual `dst` (`dst += silu(LN(ee))`).
    pub(crate) fn forward_add_silu(&self, ee: &[f32], dst: &mut [f32]) {
        assert_eq!(ee.len(), self.dim);
        assert_eq!(dst.len(), self.dim);
        assert_eq!(self.gamma.len(), self.dim);
        assert_eq!(self.beta.len(), self.dim);
        if self.dim == 0 {
            return;
        }
        let (mean, inv_std) = self.compute_mean_and_inv_std(ee);
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: lengths checked above.
            unsafe {
                use std::arch::aarch64::*;
                let dim = self.dim;
                let ep = ee.as_ptr();
                let dp = dst.as_mut_ptr();
                let gp = self.gamma.as_ptr();
                let bp = self.beta.as_ptr();
                let vmean = vdupq_n_f32(mean);
                let vinv = vdupq_n_f32(inv_std);
                let ones = vdupq_n_f32(1.0);
                let mut c = 0usize;
                while c + 4 <= dim {
                    let xv = vld1q_f32(ep.add(c));
                    let norm = vmulq_f32(vsubq_f32(xv, vmean), vinv);
                    let y = vfmaq_f32(vld1q_f32(bp.add(c)), norm, vld1q_f32(gp.add(c)));
                    let ex = fast_exp_f32x4(vnegq_f32(y));
                    let s = vdivq_f32(y, vaddq_f32(ones, ex));
                    vst1q_f32(dp.add(c), vaddq_f32(vld1q_f32(dp.add(c)), s));
                    c += 4;
                }
                while c < dim {
                    let y = (*ep.add(c) - mean) * inv_std * *gp.add(c) + *bp.add(c);
                    *dp.add(c) += silu(y);
                    c += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for (((&ev, dv), &g), &b) in ee
            .iter()
            .zip(dst.iter_mut())
            .zip(self.gamma.iter())
            .zip(self.beta.iter())
        {
            let y = (ev - mean) * inv_std * g + b;
            *dv += silu(y);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_exp_f32x4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(87.0)), vdupq_n_f32(-87.0));
    let kf = vrndaq_f32(vmulq_f32(xc, vdupq_n_f32(std::f32::consts::LOG2_E)));
    let k = vcvtq_s32_f32(kf);
    let r = vfmsq_f32(
        vfmsq_f32(xc, kf, vdupq_n_f32(0.693_145_75_f32)),
        kf,
        vdupq_n_f32(1.428_606_8e-6_f32),
    );
    let mut p = vfmaq_f32(
        vdupq_n_f32(0.041_666_668_f32),
        r,
        vdupq_n_f32(0.008_333_334_f32),
    );
    p = vfmaq_f32(vdupq_n_f32(0.166_666_67_f32), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5_f32), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0_f32), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0_f32), r, p);
    let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k, vdupq_n_s32(127))));
    vmulq_f32(p, scale)
}

#[inline]
fn accumulate_gated_edge_messages_f64(
    h_src: &[f32],
    gate_row: &[f32],
    me_row: &[f32],
    agg_dst: &mut [f64],
) {
    let d = agg_dst.len();
    assert_eq!(h_src.len(), d);
    assert_eq!(gate_row.len(), d);
    assert_eq!(me_row.len(), d);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths checked equal to `d` above.
        unsafe {
            use std::arch::aarch64::*;
            let hp = h_src.as_ptr();
            let gp = gate_row.as_ptr();
            let mp = me_row.as_ptr();
            let ap = agg_dst.as_mut_ptr();
            let ones = vdupq_n_f32(1.0);
            let mut k = 0usize;
            while k + 4 <= d {
                let x = vaddq_f32(vld1q_f32(hp.add(k)), vld1q_f32(mp.add(k)));
                let g = vld1q_f32(gp.add(k));
                let eg = vaddq_f32(ones, fast_exp_f32x4(vnegq_f32(g)));
                let ex = vaddq_f32(ones, fast_exp_f32x4(vnegq_f32(x)));
                let msg = vdivq_f32(x, vmulq_f32(eg, ex));
                let lo = vcvt_f64_f32(vget_low_f32(msg));
                let hi = vcvt_f64_f32(vget_high_f32(msg));
                vst1q_f64(ap.add(k), vaddq_f64(vld1q_f64(ap.add(k)), lo));
                vst1q_f64(ap.add(k + 2), vaddq_f64(vld1q_f64(ap.add(k + 2)), hi));
                k += 4;
            }
            while k < d {
                let x = *hp.add(k) + *mp.add(k);
                let g = *gp.add(k);
                *ap.add(k) +=
                    (x / ((1.0f32 + fast_exp_f32(-g)) * (1.0f32 + fast_exp_f32(-x)))) as f64;
                k += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ac = agg_dst.chunks_exact_mut(4);
        let mut gc = gate_row.chunks_exact(4);
        let mut hc = h_src.chunks_exact(4);
        let mut mc = me_row.chunks_exact(4);
        for (((ad, g), hs), me) in ac
            .by_ref()
            .zip(gc.by_ref())
            .zip(hc.by_ref())
            .zip(mc.by_ref())
        {
            let x0 = hs[0] + me[0];
            let x1 = hs[1] + me[1];
            let x2 = hs[2] + me[2];
            let x3 = hs[3] + me[3];
            ad[0] += (x0 / ((1.0f32 + fast_exp_f32(-g[0])) * (1.0f32 + fast_exp_f32(-x0)))) as f64;
            ad[1] += (x1 / ((1.0f32 + fast_exp_f32(-g[1])) * (1.0f32 + fast_exp_f32(-x1)))) as f64;
            ad[2] += (x2 / ((1.0f32 + fast_exp_f32(-g[2])) * (1.0f32 + fast_exp_f32(-x2)))) as f64;
            ad[3] += (x3 / ((1.0f32 + fast_exp_f32(-g[3])) * (1.0f32 + fast_exp_f32(-x3)))) as f64;
        }
        for (((ad, &g), &hs), &me) in ac
            .into_remainder()
            .iter_mut()
            .zip(gc.remainder())
            .zip(hc.remainder())
            .zip(mc.remainder())
        {
            let x = hs + me;
            *ad += (x / ((1.0f32 + fast_exp_f32(-g)) * (1.0f32 + fast_exp_f32(-x)))) as f64;
        }
    }
}

#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.0, 87.0);
    let kf = (xc * std::f32::consts::LOG2_E).round();
    let k = kf as i32;
    let r = (xc - kf * 0.693_145_75_f32) - kf * 1.428_606_8e-6_f32;
    let p = 1.0f32
        + r * (1.0f32
            + r * (0.5f32
                + r * (0.166_666_67_f32 + r * (0.041_666_668_f32 + r * 0.008_333_334_f32))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    p * scale
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + fast_exp_f32(-x))
}

#[inline]
fn softplus_sigma(raw: f32) -> f32 {
    let sp = if raw > 20.0 {
        raw
    } else if raw < -20.0 {
        raw.exp()
    } else {
        (1.0f32 + raw.exp()).ln()
    };
    sp + SIGMA_FLOOR
}

// fast_exp-backed sigmoid defined above.

/// Residual Edge-Gated & Edge-Updated message-passing layer (V2) with sum + degree-scaled mean.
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
        Self {
            eps: 0.0,
            edge_u: QuantLinear::zeros(edge_dim, hidden_dim),
            edge_v: QuantLinear::zeros(edge_dim, hidden_dim),
            edge_e: QuantLinear::zeros(edge_dim, edge_dim),
            edge_norm: LayerNormParams::identity(edge_dim),
            gate_e: QuantLinear::zeros(hidden_dim, edge_dim),
            msg_e: QuantLinear::zeros(hidden_dim, edge_dim),
            alpha_mean: vec![0.0f32; hidden_dim],
            mlp1: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm1: LayerNormParams::identity(hidden_dim),
            mlp2: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm2: LayerNormParams::identity(hidden_dim),
        }
    }

    pub fn validate(&self, hidden_dim: usize, edge_dim: usize) -> Result<(), NmrGnnError> {
        check_finite_bounded(self.eps, MAX_EPS_ABS, "EdgeGatedLayerV2 eps")?;
        self.edge_u.validate(edge_dim, hidden_dim)?;
        self.edge_v.validate(edge_dim, hidden_dim)?;
        self.edge_e.validate(edge_dim, edge_dim)?;
        self.edge_norm.validate(edge_dim)?;
        self.gate_e.validate(hidden_dim, edge_dim)?;
        self.msg_e.validate(hidden_dim, edge_dim)?;
        if self.alpha_mean.len() != hidden_dim {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "alpha_mean len {} != hidden_dim {hidden_dim}",
                self.alpha_mean.len()
            )));
        }
        for &a in &self.alpha_mean {
            check_finite_bounded(a, MAX_EPS_ABS, "EdgeGatedLayerV2 alpha_mean")?;
        }
        self.mlp1.validate(hidden_dim, hidden_dim)?;
        self.norm1.validate(hidden_dim)?;
        self.mlp2.validate(hidden_dim, hidden_dim)?;
        self.norm2.validate(hidden_dim)?;
        Ok(())
    }
}

/// Optional bottleneck VirtualNode global readout block (`CompactVN`) applied between V2 MP layers.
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
    /// Construct a zero-initialized `CompactVirtualNodeV2` block with validated dimensions.
    pub fn zeros(
        hidden_dim: usize,
        solvent_dim: usize,
        vn_rank: usize,
    ) -> Result<Self, NmrGnnError> {
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if vn_rank == 0 || vn_rank > MAX_VN_RANK {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "vn_rank {vn_rank} out of 1..={MAX_VN_RANK}"
            )));
        }
        Ok(Self {
            vn_rank,
            vn_init: QuantLinear::zeros(hidden_dim, solvent_dim),
            fc1: QuantLinear::zeros(vn_rank, hidden_dim),
            norm1: LayerNormParams::identity(vn_rank),
            fc2: QuantLinear::zeros(hidden_dim, vn_rank),
            norm2: LayerNormParams::identity(hidden_dim),
        })
    }

    /// Validate bottleneck VirtualNode tensor dimensions and parameter finiteness.
    pub fn validate(&self, hidden_dim: usize, solvent_dim: usize) -> Result<(), NmrGnnError> {
        if self.vn_rank == 0 || self.vn_rank > MAX_VN_RANK {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "vn_rank {} out of 1..={MAX_VN_RANK}",
                self.vn_rank
            )));
        }
        self.vn_init.validate(hidden_dim, solvent_dim)?;
        self.fc1.validate(self.vn_rank, hidden_dim)?;
        self.norm1.validate(self.vn_rank)?;
        self.fc2.validate(hidden_dim, self.vn_rank)?;
        self.norm2.validate(hidden_dim)?;
        Ok(())
    }
}

/// V2 Edge-Gated message-passing network with multi-scale JK `[h_0 || h_2 || h_L || solvent]`
/// and optional shared dual-head (`13C + 1H`) plus dedicated `X-H` residual head.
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
        if self.has_solvent_physics {
            SOLVENT_TOTAL_DIM_T25_1
        } else {
            SOLVENT_DIM
        }
    }

    pub fn xh_feat_slice_dim(&self) -> usize {
        if self.node_feat_dim == NODE_FEAT_DIM_V2_HBOND {
            19 + HBOND_FEAT_DIM
        } else {
            19
        }
    }

    pub fn zeros(
        hidden_dim: usize,
        edge_dim: usize,
        num_layers: usize,
        shared_dual_head: bool,
        has_xh_head: bool,
    ) -> Result<Self, NmrGnnError> {
        Self::zeros_with_dims(
            hidden_dim,
            edge_dim,
            num_layers,
            NODE_FEAT_DIM_V2,
            shared_dual_head,
            has_xh_head,
            false,
        )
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
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if edge_dim == 0 || edge_dim > MAX_EDGE_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_dim {edge_dim} out of 1..={MAX_EDGE_DIM}"
            )));
        }
        if num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "num_layers {num_layers} out of 1..={MAX_LAYERS}"
            )));
        }
        if node_feat_dim != NODE_FEAT_DIM_V2 && node_feat_dim != NODE_FEAT_DIM_V2_HBOND {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "V2 member node_feat_dim must be {NODE_FEAT_DIM_V2} or {NODE_FEAT_DIM_V2_HBOND}, got {node_feat_dim}"
            )));
        }
        let s_dim = if has_solvent_physics {
            SOLVENT_TOTAL_DIM_T25_1
        } else {
            SOLVENT_DIM
        };
        let xh_slice = if node_feat_dim == NODE_FEAT_DIM_V2_HBOND {
            19 + HBOND_FEAT_DIM
        } else {
            19
        };
        let jk_dim = 3 * hidden_dim + s_dim;
        let xh_dim = hidden_dim / 2;
        if has_xh_head && xh_dim == 0 {
            return Err(NmrGnnError::DimensionMismatch(
                "hidden_dim must be >= 2 when has_xh_head=true".to_string(),
            ));
        }
        Ok(Self {
            hidden_dim,
            edge_dim,
            node_feat_dim,
            edge_feat_dim: EDGE_FEAT_DIM_V2,
            shared_dual_head,
            has_xh_head,
            has_solvent_physics,
            compact_vn: None,
            node_enc: QuantLinear::zeros(hidden_dim, node_feat_dim + s_dim),
            node_norm: LayerNormParams::identity(hidden_dim),
            edge_init: QuantLinear::zeros(edge_dim, EDGE_FEAT_DIM_V2),
            edge_init_norm: LayerNormParams::identity(edge_dim),
            layers: (0..num_layers)
                .map(|_| EdgeGatedLayerV2::zeros(hidden_dim, edge_dim))
                .collect(),
            head_fc1: QuantLinear::zeros(hidden_dim, jk_dim),
            head_norm: LayerNormParams::identity(hidden_dim),
            head_fc2: QuantLinear::zeros(2, hidden_dim),
            head_h1_fc1: shared_dual_head.then(|| QuantLinear::zeros(hidden_dim, jk_dim)),
            head_h1_norm: shared_dual_head.then(|| LayerNormParams::identity(hidden_dim)),
            head_h1_fc2: shared_dual_head.then(|| QuantLinear::zeros(2, hidden_dim)),
            xh_fc1: has_xh_head.then(|| QuantLinear::zeros(xh_dim, hidden_dim + xh_slice + s_dim)),
            xh_norm: has_xh_head.then(|| LayerNormParams::identity(xh_dim)),
            xh_fc2: has_xh_head.then(|| QuantLinear::zeros(2, xh_dim)),
        })
    }

    pub fn validate(&self) -> Result<(), NmrGnnError> {
        let d = self.hidden_dim;
        let de = self.edge_dim;
        if d == 0 || d > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {d} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if de == 0 || de > MAX_EDGE_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_dim {de} out of 1..={MAX_EDGE_DIM}"
            )));
        }
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "num_layers {} out of 1..={MAX_LAYERS}",
                self.layers.len()
            )));
        }
        if (self.node_feat_dim != NODE_FEAT_DIM_V2 && self.node_feat_dim != NODE_FEAT_DIM_V2_HBOND)
            || self.edge_feat_dim != EDGE_FEAT_DIM_V2
        {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "V2 member expects ({NODE_FEAT_DIM_V2}|{NODE_FEAT_DIM_V2_HBOND}, {EDGE_FEAT_DIM_V2}), got ({}, {})",
                self.node_feat_dim, self.edge_feat_dim
            )));
        }
        let s_dim = self.solvent_dim();
        let xh_slice = self.xh_feat_slice_dim();
        self.node_enc.validate(d, self.node_feat_dim + s_dim)?;
        self.node_norm.validate(d)?;
        self.edge_init.validate(de, self.edge_feat_dim)?;
        self.edge_init_norm.validate(de)?;
        for layer in &self.layers {
            layer.validate(d, de)?;
        }
        let jk_dim = 3 * d + s_dim;
        self.head_fc1.validate(d, jk_dim)?;
        self.head_norm.validate(d)?;
        self.head_fc2.validate(2, d)?;
        for &b in &self.head_fc2.bias {
            check_finite_bounded(b, MAX_HEAD_BIAS_ABS, "NmrGnnV2Member head_fc2 bias")?;
        }
        if self.shared_dual_head {
            let (Some(fc1), Some(norm), Some(fc2)) =
                (&self.head_h1_fc1, &self.head_h1_norm, &self.head_h1_fc2)
            else {
                return Err(NmrGnnError::InvalidFormat(
                    "shared_dual_head=true missing head_h1 parameters".to_string(),
                ));
            };
            fc1.validate(d, jk_dim)?;
            norm.validate(d)?;
            fc2.validate(2, d)?;
            for &b in &fc2.bias {
                check_finite_bounded(b, MAX_HEAD_BIAS_ABS, "NmrGnnV2Member head_h1_fc2 bias")?;
            }
        } else if self.head_h1_fc1.is_some()
            || self.head_h1_norm.is_some()
            || self.head_h1_fc2.is_some()
        {
            return Err(NmrGnnError::InvalidFormat(
                "shared_dual_head=false has unexpected head_h1 parameters".to_string(),
            ));
        }
        if self.has_xh_head {
            let xh_d = d / 2;
            let (Some(fc1), Some(norm), Some(fc2)) = (&self.xh_fc1, &self.xh_norm, &self.xh_fc2)
            else {
                return Err(NmrGnnError::InvalidFormat(
                    "has_xh_head=true missing xh parameters".to_string(),
                ));
            };
            fc1.validate(xh_d, d + xh_slice + s_dim)?;
            norm.validate(xh_d)?;
            fc2.validate(2, xh_d)?;
            for &b in &fc2.bias {
                check_finite_bounded(b, MAX_HEAD_BIAS_ABS, "NmrGnnV2Member xh_fc2 bias")?;
            }
        } else if self.xh_fc1.is_some() || self.xh_norm.is_some() || self.xh_fc2.is_some() {
            return Err(NmrGnnError::InvalidFormat(
                "has_xh_head=false has unexpected xh parameters".to_string(),
            ));
        }
        if let Some(vn) = &self.compact_vn {
            vn.validate(d, s_dim)?;
        }
        Ok(())
    }

    /// Run V2 forward inference for a single head (`use_h1_head = true` selects the `1H` head
    /// when `self.shared_dual_head == true`).
    pub fn forward(
        &self,
        features: &NmrGraphFeatures,
        use_h1_head: bool,
    ) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        let mut ws = V2ForwardWorkspace::default();
        self.forward_with_ws(features, use_h1_head, &mut ws)
    }

    /// Run V2 forward inference for BOTH `13C` (primary) and `1H` heads in ONE shared trunk pass
    /// when `self.shared_dual_head == true`.
    pub fn forward_both(
        &self,
        features: &NmrGraphFeatures,
    ) -> Result<DualHeadShiftPairs, NmrGnnError> {
        let mut ws = V2ForwardWorkspace::default();
        self.forward_both_with_ws(features, &mut ws)
    }

    pub(crate) fn forward_with_ws(
        &self,
        features: &NmrGraphFeatures,
        use_h1_head: bool,
        ws: &mut V2ForwardWorkspace,
    ) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        self.validate()?;
        if features.num_atoms == 0 {
            return Ok(Vec::new());
        }
        let s_dim = self.solvent_dim();
        let mut solv_vec = [0.0f32; SOLVENT_TOTAL_DIM_T25_1];
        self.populate_solv_vec(features, &mut solv_vec);
        let solv_slice = &solv_vec[..s_dim];
        self.forward_trunk_into_ws(features, solv_slice, ws)?;
        self.eval_head_into_preds(features, solv_slice, use_h1_head, ws)
    }

    pub(crate) fn forward_both_with_ws(
        &self,
        features: &NmrGraphFeatures,
        ws: &mut V2ForwardWorkspace,
    ) -> Result<DualHeadShiftPairs, NmrGnnError> {
        if !self.shared_dual_head {
            return Err(NmrGnnError::InvalidFormat(
                "NmrGnnV2Member::forward_both requires shared_dual_head == true".to_string(),
            ));
        }
        self.validate()?;
        if features.num_atoms == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let s_dim = self.solvent_dim();
        let mut solv_vec = [0.0f32; SOLVENT_TOTAL_DIM_T25_1];
        self.populate_solv_vec(features, &mut solv_vec);
        let solv_slice = &solv_vec[..s_dim];
        self.forward_trunk_into_ws(features, solv_slice, ws)?;
        let c13_preds = self.eval_head_into_preds(features, solv_slice, false, ws)?;
        let h1_preds = self.eval_head_into_preds(features, solv_slice, true, ws)?;
        Ok((c13_preds, h1_preds))
    }

    #[inline]
    fn populate_solv_vec(
        &self,
        features: &NmrGraphFeatures,
        solv_vec: &mut [f32; SOLVENT_TOTAL_DIM_T25_1],
    ) {
        solv_vec[..SOLVENT_DIM].copy_from_slice(&features.solvent_onehot);
        if self.has_solvent_physics {
            solv_vec[SOLVENT_DIM..].copy_from_slice(&features.solvent_physics);
        }
    }

    fn forward_trunk_into_ws(
        &self,
        features: &NmrGraphFeatures,
        solv_slice: &[f32],
        ws: &mut V2ForwardWorkspace,
    ) -> Result<(), NmrGnnError> {
        let n = features.num_atoms;
        let m_edges = features.num_edges;
        let d = self.hidden_dim;
        let de = self.edge_dim;
        let nf = self.node_feat_dim;
        let ef = self.edge_feat_dim;
        let s_dim = self.solvent_dim();
        if n > MAX_ATOMS {
            return Err(NmrGnnError::TooManyAtoms {
                count: n,
                max: MAX_ATOMS,
            });
        }
        if m_edges > MAX_BONDS * 2 {
            return Err(NmrGnnError::TooManyBonds {
                count: m_edges,
                max: MAX_BONDS * 2,
            });
        }
        if features.x_node.len() != n * nf {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "x_node len {} != {} * {nf}",
                features.x_node.len(),
                n
            )));
        }
        if features.edge_index.len() != m_edges {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_index len {} != num_edges {}",
                features.edge_index.len(),
                m_edges
            )));
        }
        if features.edge_attr.len() != m_edges * ef {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_attr len {} != {} * {ef}",
                features.edge_attr.len(),
                m_edges
            )));
        }
        if features.x_node.iter().any(|v| !v.is_finite())
            || features.edge_attr.iter().any(|v| !v.is_finite())
            || features.solvent_onehot.iter().any(|v| !v.is_finite())
            || (self.has_solvent_physics && features.solvent_physics.iter().any(|v| !v.is_finite()))
        {
            return Err(NmrGnnError::InvalidFormat(
                "non-finite input feature in NmrGraphFeatures".to_string(),
            ));
        }

        let node_in_w = nf + s_dim;
        ws.node_in_all.resize(n * node_in_w, 0.0f32);
        for i in 0..n {
            let dst_row = &mut ws.node_in_all[i * node_in_w..(i + 1) * node_in_w];
            dst_row[..nf].copy_from_slice(&features.x_node[i * nf..(i + 1) * nf]);
            dst_row[nf..].copy_from_slice(solv_slice);
        }

        ws.h.resize(n * d, 0.0f32);
        self.node_enc.forward_batch_with_scratch(
            &ws.node_in_all,
            n,
            &mut ws.h,
            Some(&mut ws.w_dequant),
        );
        for h_row in ws.h.chunks_exact_mut(d) {
            self.node_norm.forward_inplace_silu(h_row);
        }
        ws.h_0.resize(n * d, 0.0f32);
        ws.h_0.copy_from_slice(&ws.h);
        ws.h_2.resize(n * d, 0.0f32);
        ws.h_2.copy_from_slice(&ws.h);

        ws.deg.resize(n, 0.0f32);
        ws.deg.fill(0.0f32);
        for &[src, dst] in &features.edge_index {
            if src >= n || dst >= n {
                return Err(NmrGnnError::DimensionMismatch(format!(
                    "Edge index [{src}, {dst}] out of bounds for {n} atoms"
                )));
            }
            ws.deg[dst] += 1.0;
        }

        ws.e_state.resize(m_edges * de, 0.0f32);
        if m_edges > 0 {
            self.edge_init.forward_batch_with_scratch(
                &features.edge_attr,
                m_edges,
                &mut ws.e_state,
                Some(&mut ws.w_dequant),
            );
            for e_row in ws.e_state.chunks_exact_mut(de) {
                self.edge_init_norm.forward_inplace_silu(e_row);
            }
        }
        ws.inv_deg.resize(n, 0.0f32);
        for i in 0..n {
            ws.inv_deg[i] = 1.0f32 / ws.deg[i].max(1.0f32);
        }

        ws.eu.resize(n * de, 0.0f32);
        ws.ev.resize(n * de, 0.0f32);
        ws.ee_all.resize(m_edges * de, 0.0f32);
        ws.gate_all.resize(m_edges * d, 0.0f32);
        ws.me_all.resize(m_edges * d, 0.0f32);
        ws.agg_sum_f64.resize(n * d, 0.0f64);
        ws.agg_sum.resize(n * d, 0.0f32);
        ws.comb_all.resize(n * d, 0.0f32);
        ws.z1_all.resize(n * d, 0.0f32);
        ws.z2_all.resize(n * d, 0.0f32);

        if let Some(vn) = &self.compact_vn {
            ws.vn_state.resize(d, 0.0f32);
            ws.vn_in.resize(d, 0.0f32);
            ws.vn_pool_f64.resize(d, 0.0f64);
            ws.vn_mid.resize(vn.vn_rank, 0.0f32);
            ws.vn_delta.resize(d, 0.0f32);
            vn.vn_init.forward_into(solv_slice, &mut ws.vn_state);
            for v in &mut ws.vn_state {
                *v = silu(*v);
            }
        }

        let jk_tap_idx = if self.layers.len() >= 2 { 1 } else { 0 };
        let n_vn_steps = self.layers.len().saturating_sub(1);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            ws.agg_sum_f64.fill(0.0);
            if m_edges > 0 {
                layer.edge_u.forward_batch_with_scratch(
                    &ws.h,
                    n,
                    &mut ws.eu,
                    Some(&mut ws.w_dequant),
                );
                layer.edge_v.forward_batch_with_scratch(
                    &ws.h,
                    n,
                    &mut ws.ev,
                    Some(&mut ws.w_dequant),
                );
                layer.edge_e.forward_batch_with_scratch(
                    &ws.e_state,
                    m_edges,
                    &mut ws.ee_all,
                    Some(&mut ws.w_dequant),
                );
                for (e_idx, &[src, dst]) in features.edge_index.iter().enumerate() {
                    let e_row = &mut ws.e_state[e_idx * de..(e_idx + 1) * de];
                    let ee_row = &mut ws.ee_all[e_idx * de..(e_idx + 1) * de];
                    let eu_src = &ws.eu[src * de..(src + 1) * de];
                    let ev_dst = &ws.ev[dst * de..(dst + 1) * de];
                    for k in 0..de {
                        ee_row[k] += eu_src[k] + ev_dst[k];
                    }
                    layer.edge_norm.forward_add_silu(ee_row, e_row);
                }
                layer.gate_e.forward_batch_with_scratch(
                    &ws.e_state,
                    m_edges,
                    &mut ws.gate_all,
                    Some(&mut ws.w_dequant),
                );
                layer.msg_e.forward_batch_with_scratch(
                    &ws.e_state,
                    m_edges,
                    &mut ws.me_all,
                    Some(&mut ws.w_dequant),
                );
                for (e_idx, &[src, dst]) in features.edge_index.iter().enumerate() {
                    let h_src = &ws.h[src * d..(src + 1) * d];
                    let gate_row = &ws.gate_all[e_idx * d..(e_idx + 1) * d];
                    let me_row = &ws.me_all[e_idx * d..(e_idx + 1) * d];
                    let agg_dst = &mut ws.agg_sum_f64[dst * d..(dst + 1) * d];
                    accumulate_gated_edge_messages_f64(h_src, gate_row, me_row, agg_dst);
                }
            }
            for k in 0..n * d {
                ws.agg_sum[k] = ws.agg_sum_f64[k] as f32;
            }

            let self_w = 1.0f32 + layer.eps;
            for i in 0..n {
                let h_row = &ws.h[i * d..(i + 1) * d];
                let agg_row = &ws.agg_sum[i * d..(i + 1) * d];
                let comb_row = &mut ws.comb_all[i * d..(i + 1) * d];
                let idg = ws.inv_deg[i];
                for c in 0..d {
                    comb_row[c] =
                        self_w * h_row[c] + agg_row[c] + layer.alpha_mean[c] * (agg_row[c] * idg);
                }
            }
            layer.mlp1.forward_batch_with_scratch(
                &ws.comb_all,
                n,
                &mut ws.z1_all,
                Some(&mut ws.w_dequant),
            );
            for z1_row in ws.z1_all.chunks_exact_mut(d) {
                layer.norm1.forward_inplace_silu(z1_row);
            }
            layer.mlp2.forward_batch_with_scratch(
                &ws.z1_all,
                n,
                &mut ws.z2_all,
                Some(&mut ws.w_dequant),
            );
            for i in 0..n {
                let z2_row = &mut ws.z2_all[i * d..(i + 1) * d];
                layer.norm2.forward_inplace(z2_row);
                let h_row = &mut ws.h[i * d..(i + 1) * d];
                for c in 0..d {
                    h_row[c] += z2_row[c];
                }
            }
            if layer_idx < n_vn_steps {
                if let Some(vn) = &self.compact_vn {
                    ws.vn_pool_f64.fill(0.0);
                    for h_row in ws.h.chunks_exact(d) {
                        for (acc, &hv) in ws.vn_pool_f64.iter_mut().zip(h_row.iter()) {
                            *acc += hv as f64;
                        }
                    }
                    let inv_n = 1.0 / (n as f64);
                    for c in 0..d {
                        ws.vn_in[c] = ws.vn_state[c] + (ws.vn_pool_f64[c] * inv_n) as f32;
                    }
                    vn.fc1.forward_into(&ws.vn_in, &mut ws.vn_mid);
                    vn.norm1.forward_inplace_silu(&mut ws.vn_mid);
                    vn.fc2.forward_into(&ws.vn_mid, &mut ws.vn_delta);
                    vn.norm2.forward_inplace(&mut ws.vn_delta);
                    for c in 0..d {
                        ws.vn_state[c] += ws.vn_delta[c];
                    }
                    for h_row in ws.h.chunks_exact_mut(d) {
                        for (hv, &vv) in h_row.iter_mut().zip(ws.vn_state.iter()) {
                            *hv += vv;
                        }
                    }
                }
            }
            if layer_idx == jk_tap_idx {
                ws.h_2.copy_from_slice(&ws.h);
            }
        }

        let jk_w = 3 * d + s_dim;
        ws.jk_all.resize(n * jk_w, 0.0f32);
        for i in 0..n {
            let jk_row = &mut ws.jk_all[i * jk_w..(i + 1) * jk_w];
            jk_row[..d].copy_from_slice(&ws.h_0[i * d..(i + 1) * d]);
            jk_row[d..2 * d].copy_from_slice(&ws.h_2[i * d..(i + 1) * d]);
            jk_row[2 * d..3 * d].copy_from_slice(&ws.h[i * d..(i + 1) * d]);
            jk_row[3 * d..jk_w].copy_from_slice(solv_slice);
        }
        Ok(())
    }

    fn eval_head_into_preds(
        &self,
        features: &NmrGraphFeatures,
        solv_slice: &[f32],
        use_h1_head: bool,
        ws: &mut V2ForwardWorkspace,
    ) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        let n = features.num_atoms;
        let d = self.hidden_dim;
        let nf = self.node_feat_dim;
        let s_dim = self.solvent_dim();
        let xh_slice = self.xh_feat_slice_dim();

        let (fc1, hnorm, fc2) = if use_h1_head && self.shared_dual_head {
            (
                self.head_h1_fc1.as_ref().unwrap(),
                self.head_h1_norm.as_ref().unwrap(),
                self.head_h1_fc2.as_ref().unwrap(),
            )
        } else {
            (&self.head_fc1, &self.head_norm, &self.head_fc2)
        };

        ws.head_h_all.resize(n * d, 0.0f32);
        ws.head_out_all.resize(n * 2, 0.0f32);
        fc1.forward_batch_with_scratch(&ws.jk_all, n, &mut ws.head_h_all, Some(&mut ws.w_dequant));
        for hh in ws.head_h_all.chunks_exact_mut(d) {
            hnorm.forward_inplace_silu(hh);
        }
        fc2.forward_batch_with_scratch(
            &ws.head_h_all,
            n,
            &mut ws.head_out_all,
            Some(&mut ws.w_dequant),
        );

        let apply_xh = self.has_xh_head && (!self.shared_dual_head || use_h1_head);
        if apply_xh {
            ws.xh_in.resize(d + xh_slice + s_dim, 0.0f32);
            ws.xh_h.resize(d / 2, 0.0f32);
        }
        let mut xh_delta = [0.0f32; 2];

        let mut preds = Vec::with_capacity(n);
        for i in 0..n {
            let mut mu_raw = ws.head_out_all[i * 2];
            let mut sig_raw = ws.head_out_all[i * 2 + 1];

            if apply_xh && features.x_node[i * nf] < 0.5 {
                ws.xh_in[..d].copy_from_slice(&ws.head_h_all[i * d..(i + 1) * d]);
                ws.xh_in[d..d + 19].copy_from_slice(&features.x_node[i * nf + 44..i * nf + 63]);
                if nf == NODE_FEAT_DIM_V2_HBOND {
                    ws.xh_in[d + 19..d + 19 + HBOND_FEAT_DIM].copy_from_slice(
                        &features.x_node
                            [i * nf + NODE_FEAT_DIM_V2..i * nf + NODE_FEAT_DIM_V2_HBOND],
                    );
                }
                ws.xh_in[d + xh_slice..].copy_from_slice(solv_slice);
                self.xh_fc1
                    .as_ref()
                    .unwrap()
                    .forward_into(&ws.xh_in, &mut ws.xh_h);
                self.xh_norm
                    .as_ref()
                    .unwrap()
                    .forward_inplace_silu(&mut ws.xh_h);
                self.xh_fc2
                    .as_ref()
                    .unwrap()
                    .forward_into(&ws.xh_h, &mut xh_delta);
                mu_raw += xh_delta[0];
                sig_raw += xh_delta[1];
            }

            let mu = mu_raw as f64;
            let sigma = softplus_sigma(sig_raw) as f64;
            if !mu.is_finite() || !sigma.is_finite() {
                return Err(NmrGnnError::InvalidFormat(
                    "non-finite V2 GNN output (mu/sigma)".to_string(),
                ));
            }
            preds.push((mu, sigma));
        }
        Ok(preds)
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

/// Deep Ensemble of V2 Edge-Gated members.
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
        if self.members.len() > MAX_ENSEMBLE_MEMBERS {
            return Err(NmrGnnError::InvalidFormat(format!(
                "n_members {} > MAX_ENSEMBLE_MEMBERS ({MAX_ENSEMBLE_MEMBERS})",
                self.members.len()
            )));
        }
        if require_nonempty && self.members.is_empty() {
            return Err(NmrGnnError::InvalidFormat(
                "trained V2 ensemble has zero members".to_string(),
            ));
        }
        if self.hidden_dim == 0 || self.hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::InvalidFormat(format!(
                "hidden_dim {} out of 1..={MAX_HIDDEN_DIM}",
                self.hidden_dim
            )));
        }
        if self.edge_dim == 0 || self.edge_dim > MAX_EDGE_DIM {
            return Err(NmrGnnError::InvalidFormat(format!(
                "edge_dim {} out of 1..={MAX_EDGE_DIM}",
                self.edge_dim
            )));
        }
        if self.num_layers == 0 || self.num_layers > MAX_LAYERS {
            return Err(NmrGnnError::InvalidFormat(format!(
                "num_layers {} out of 1..={MAX_LAYERS}",
                self.num_layers
            )));
        }
        check_sigma_scale(self.sigma_scale, "NmrGnnV2Ensemble sigma_scale")?;
        check_sigma_scale(self.sigma_scale_h1, "NmrGnnV2Ensemble sigma_scale_h1")?;
        for m in &self.members {
            if m.hidden_dim != self.hidden_dim
                || m.edge_dim != self.edge_dim
                || m.layers.len() != self.num_layers
                || m.node_feat_dim != self.node_feat_dim
                || m.edge_feat_dim != self.edge_feat_dim
                || m.shared_dual_head != self.shared_dual_head
                || m.has_xh_head != self.has_xh_head
                || m.has_solvent_physics != self.has_solvent_physics
            {
                return Err(NmrGnnError::DimensionMismatch(
                    "V2 member dims do not match ensemble header".to_string(),
                ));
            }
            m.validate()?;
        }
        Ok(())
    }
}

/// Payload for `FERRIC_NMRGNN_V2` bundles (either shared dual-head trunk or separate trunks).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrGnnV2Bundle {
    pub shared_dual_head: bool,
    pub c13: NmrGnnV2Ensemble,
    pub h1: Option<NmrGnnV2Ensemble>,
}

impl NmrGnnV2Bundle {
    pub fn validate(&self, require_nonempty: bool) -> Result<(), NmrGnnError> {
        if self.c13.shared_dual_head != self.shared_dual_head {
            return Err(NmrGnnError::InvalidFormat(
                "V2 bundle shared_dual_head flag mismatch".to_string(),
            ));
        }
        self.c13.validate(require_nonempty)?;
        if self.shared_dual_head {
            if self.h1.is_some() {
                return Err(NmrGnnError::InvalidFormat(
                    "shared V2 bundle must not contain separate h1 ensemble".to_string(),
                ));
            }
        } else {
            let Some(h1) = &self.h1 else {
                return Err(NmrGnnError::InvalidFormat(
                    "separate V2 bundle missing h1 ensemble".to_string(),
                ));
            };
            if h1.shared_dual_head {
                return Err(NmrGnnError::InvalidFormat(
                    "separate V2 h1 ensemble marked shared_dual_head".to_string(),
                ));
            }
            h1.validate(require_nonempty)?;
        }
        Ok(())
    }
}

/// Single residual GINE message-passing layer (Hu et al. *ICLR* **2020**).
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
        Self {
            eps: 0.0,
            edge_enc: QuantLinear::zeros(hidden_dim, EDGE_FEAT_DIM),
            mlp1: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm1: LayerNormParams::identity(hidden_dim),
            mlp2: QuantLinear::zeros(hidden_dim, hidden_dim),
            norm2: LayerNormParams::identity(hidden_dim),
        }
    }
}

/// Single GINE member network with Jumping-Knowledge `[h_L || h_2 || solvent_onehot]` dual readout.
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
        if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "num_layers {num_layers} out of 1..={MAX_LAYERS}"
            )));
        }
        let jk_dim = 2 * hidden_dim + SOLVENT_DIM;
        Ok(Self {
            hidden_dim,
            node_enc: QuantLinear::zeros(hidden_dim, NODE_FEAT_DIM),
            node_norm: LayerNormParams::identity(hidden_dim),
            layers: (0..num_layers)
                .map(|_| GineLayer::zeros(hidden_dim))
                .collect(),
            head_fc1: QuantLinear::zeros(hidden_dim, jk_dim),
            head_norm: LayerNormParams::identity(hidden_dim),
            head_fc2: QuantLinear::zeros(2, hidden_dim),
        })
    }

    /// Validate member parameter dimensions and finite bounds.
    pub fn validate(&self) -> Result<(), NmrGnnError> {
        let d = self.hidden_dim;
        if d == 0 || d > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "hidden_dim {d} out of 1..={MAX_HIDDEN_DIM}"
            )));
        }
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "num_layers {} out of 1..={MAX_LAYERS}",
                self.layers.len()
            )));
        }
        self.node_enc.validate(d, NODE_FEAT_DIM)?;
        self.node_norm.validate(d)?;
        for layer in &self.layers {
            check_finite_bounded(layer.eps, MAX_EPS_ABS, "GineLayer eps")?;
            layer.edge_enc.validate(d, EDGE_FEAT_DIM)?;
            layer.mlp1.validate(d, d)?;
            layer.norm1.validate(d)?;
            layer.mlp2.validate(d, d)?;
            layer.norm2.validate(d)?;
        }
        self.head_fc1.validate(d, 2 * d + SOLVENT_DIM)?;
        self.head_norm.validate(d)?;
        self.head_fc2.validate(2, d)?;
        for &b in &self.head_fc2.bias {
            check_finite_bounded(b, MAX_HEAD_BIAS_ABS, "GineMember head_fc2 bias")?;
        }
        Ok(())
    }

    /// Run a forward pass on `features`, returning `(mu_ppm, sigma_ppm)` for every heavy atom.
    pub fn forward(&self, features: &NmrGraphFeatures) -> Result<Vec<(f64, f64)>, NmrGnnError> {
        self.validate()?;
        let n = features.num_atoms;
        let d = self.hidden_dim;
        if n > MAX_ATOMS {
            return Err(NmrGnnError::TooManyAtoms {
                count: n,
                max: MAX_ATOMS,
            });
        }
        if features.num_edges > MAX_BONDS * 2 {
            return Err(NmrGnnError::TooManyBonds {
                count: features.num_edges,
                max: MAX_BONDS * 2,
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        if features.x_node.len() != n * NODE_FEAT_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "x_node len {} != {} * {NODE_FEAT_DIM}",
                features.x_node.len(),
                n
            )));
        }
        if features.edge_index.len() != features.num_edges {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_index len {} != num_edges {}",
                features.edge_index.len(),
                features.num_edges
            )));
        }
        if features.edge_attr.len() != features.num_edges * EDGE_FEAT_DIM {
            return Err(NmrGnnError::DimensionMismatch(format!(
                "edge_attr len {} != {} * {EDGE_FEAT_DIM}",
                features.edge_attr.len(),
                features.num_edges
            )));
        }
        if features.x_node.iter().any(|v| !v.is_finite())
            || features.edge_attr.iter().any(|v| !v.is_finite())
            || features.solvent_onehot.iter().any(|v| !v.is_finite())
        {
            return Err(NmrGnnError::InvalidFormat(
                "non-finite input feature in NmrGraphFeatures".to_string(),
            ));
        }

        let mut h = vec![0.0f32; n * d];
        for i in 0..n {
            let x_row = &features.x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];
            let h_row = &mut h[i * d..(i + 1) * d];
            self.node_enc.forward_into(x_row, h_row);
            self.node_norm.forward_inplace(h_row);
            for v in h_row.iter_mut() {
                *v = silu(*v);
            }
        }

        let mut h_2 = vec![0.0f32; n * d];
        let mut agg = vec![0.0f32; n * d];
        let mut edge_buf = vec![0.0f32; d];
        let mut combined = vec![0.0f32; d];
        let mut z1 = vec![0.0f32; d];
        let mut z2 = vec![0.0f32; d];
        let mut h_next = vec![0.0f32; n * d];

        let jk_tap_idx = if self.layers.len() >= 2 { 1 } else { 0 };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            agg.fill(0.0);
            for e_idx in 0..features.num_edges {
                let [src, dst] = features.edge_index[e_idx];
                if src >= n || dst >= n {
                    return Err(NmrGnnError::DimensionMismatch(format!(
                        "Edge index [{src}, {dst}] out of bounds for {n} atoms"
                    )));
                }
                let e_row = &features.edge_attr[e_idx * EDGE_FEAT_DIM..(e_idx + 1) * EDGE_FEAT_DIM];
                layer.edge_enc.forward_into(e_row, &mut edge_buf);
                let h_src = &h[src * d..(src + 1) * d];
                let agg_dst = &mut agg[dst * d..(dst + 1) * d];
                for c in 0..d {
                    let msg = (h_src[c] + edge_buf[c]).max(0.0f32);
                    agg_dst[c] += msg;
                }
            }

            let self_w = 1.0f32 + layer.eps;
            for i in 0..n {
                let h_row = &h[i * d..(i + 1) * d];
                let agg_row = &agg[i * d..(i + 1) * d];
                for c in 0..d {
                    combined[c] = self_w * h_row[c] + agg_row[c];
                }
                layer.mlp1.forward_into(&combined, &mut z1);
                layer.norm1.forward_inplace(&mut z1);
                for v in z1.iter_mut() {
                    *v = silu(*v);
                }
                layer.mlp2.forward_into(&z1, &mut z2);
                layer.norm2.forward_inplace(&mut z2);

                let out_row = &mut h_next[i * d..(i + 1) * d];
                for c in 0..d {
                    out_row[c] = h_row[c] + z2[c];
                }
            }
            h.copy_from_slice(&h_next);
            if layer_idx == jk_tap_idx {
                h_2.copy_from_slice(&h);
            }
        }

        let mut jk_in = vec![0.0f32; 2 * d + SOLVENT_DIM];
        let mut head_h = vec![0.0f32; d];
        let mut head_out = [0.0f32; 2];
        let mut preds = Vec::with_capacity(n);

        for i in 0..n {
            jk_in[..d].copy_from_slice(&h[i * d..(i + 1) * d]);
            jk_in[d..2 * d].copy_from_slice(&h_2[i * d..(i + 1) * d]);
            jk_in[2 * d..2 * d + SOLVENT_DIM].copy_from_slice(&features.solvent_onehot);

            self.head_fc1.forward_into(&jk_in, &mut head_h);
            self.head_norm.forward_inplace(&mut head_h);
            for v in head_h.iter_mut() {
                *v = silu(*v);
            }
            self.head_fc2.forward_into(&head_h, &mut head_out);

            let mu = head_out[0] as f64;
            let sigma = softplus_sigma(head_out[1]) as f64;
            if !mu.is_finite() || !sigma.is_finite() {
                return Err(NmrGnnError::InvalidFormat(
                    "non-finite GNN output (mu/sigma)".to_string(),
                ));
            }
            preds.push((mu, sigma));
        }

        Ok(preds)
    }
}

/// Deep Ensemble of GINE members for a single NMR nucleus (`13C` or `1H`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GineEnsemble {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub sigma_scale: f32,
    pub members: Vec<GineMember>,
}

impl GineEnsemble {
    pub fn empty(hidden_dim: usize, num_layers: usize) -> Self {
        Self {
            hidden_dim,
            num_layers,
            sigma_scale: 1.0,
            members: Vec::new(),
        }
    }

    pub fn validate(&self, require_nonempty: bool) -> Result<(), NmrGnnError> {
        if self.members.len() > MAX_ENSEMBLE_MEMBERS {
            return Err(NmrGnnError::InvalidFormat(format!(
                "n_members {} > MAX_ENSEMBLE_MEMBERS ({MAX_ENSEMBLE_MEMBERS})",
                self.members.len()
            )));
        }
        if require_nonempty && self.members.is_empty() {
            return Err(NmrGnnError::InvalidFormat(
                "trained ensemble has zero members".to_string(),
            ));
        }
        if self.hidden_dim == 0 || self.hidden_dim > MAX_HIDDEN_DIM {
            return Err(NmrGnnError::InvalidFormat(format!(
                "hidden_dim {} out of 1..={MAX_HIDDEN_DIM}",
                self.hidden_dim
            )));
        }
        if self.num_layers == 0 || self.num_layers > MAX_LAYERS {
            return Err(NmrGnnError::InvalidFormat(format!(
                "num_layers {} out of 1..={MAX_LAYERS}",
                self.num_layers
            )));
        }
        check_sigma_scale(self.sigma_scale, "GineEnsemble sigma_scale")?;
        for m in &self.members {
            if m.hidden_dim != self.hidden_dim || m.layers.len() != self.num_layers {
                return Err(NmrGnnError::DimensionMismatch(
                    "member dims do not match ensemble header".to_string(),
                ));
            }
            m.validate()?;
        }
        Ok(())
    }
}

fn default_sigma_scale_h1_xh() -> f32 {
    1.0
}

fn check_cal_scale(val: f64, lo: f64, hi: f64, label: &str) -> Result<f64, NmrGnnError> {
    if !val.is_finite() || val < lo || val > hi {
        return Err(NmrGnnError::InvalidFormat(format!(
            "invalid {label}: {val} (expected finite in [{lo}, {hi}])"
        )));
    }
    Ok(val)
}

/// Separate-dev Student-t (nu = 5) uncertainty calibration parameters (`M6_alea_epi_hose_scaf_ens`).
///
/// Decomposes GNN aleatoric (`s_al`) and epistemic (`s_ep`) variance, sets ensemble GNN scale
/// (`gnn_sd_scale`), calibrates HOSE disagreement variance (`disagree_scale`) and HOSE-hit SD
/// (`s_hose_hit`), and applies novel-scaffold multipliers (`s_novel*`) via the embedded
/// Bemis-Murcko training scaffold table.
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
    /// Validate that all calibration parameters are finite and within physical bounds.
    pub fn validate(&self) -> Result<(), NmrGnnError> {
        if self.method.trim().is_empty() {
            return Err(NmrGnnError::InvalidFormat(
                "UncertaintyCalibrationV1 method must not be empty".to_string(),
            ));
        }
        check_cal_scale(self.student_t_nu, 2.001, 1000.0, "student_t_nu")?;
        check_cal_scale(self.c13_s_al, 1e-3, 1e3, "c13_s_al")?;
        check_cal_scale(self.c13_s_ep, 1e-3, 1e3, "c13_s_ep")?;
        check_cal_scale(self.c13_gnn_sd_scale, 1e-3, 1e3, "c13_gnn_sd_scale")?;
        check_cal_scale(self.c13_disagree_scale, 0.0, 1e3, "c13_disagree_scale")?;
        check_cal_scale(self.c13_s_hose_hit, 1e-3, 1e3, "c13_s_hose_hit")?;
        check_cal_scale(self.c13_s_novel, 1e-3, 1e3, "c13_s_novel")?;
        check_cal_scale(self.h1_ch_s_al, 1e-3, 1e3, "h1_ch_s_al")?;
        check_cal_scale(self.h1_ch_s_ep, 1e-3, 1e3, "h1_ch_s_ep")?;
        check_cal_scale(self.h1_xh_s_al, 1e-3, 1e3, "h1_xh_s_al")?;
        check_cal_scale(self.h1_xh_s_ep, 1e-3, 1e3, "h1_xh_s_ep")?;
        check_cal_scale(self.h1_gnn_sd_scale, 1e-3, 1e3, "h1_gnn_sd_scale")?;
        check_cal_scale(self.h1_disagree_scale, 0.0, 1e3, "h1_disagree_scale")?;
        check_cal_scale(self.h1_s_hose_hit, 1e-3, 1e3, "h1_s_hose_hit")?;
        check_cal_scale(self.h1_ch_s_novel, 1e-3, 1e3, "h1_ch_s_novel")?;
        check_cal_scale(self.h1_xh_s_novel, 1e-3, 1e3, "h1_xh_s_novel")?;
        Ok(())
    }
}

/// Metadata stored inside the `FERRIC_NMRGNN_V1` / `FERRIC_NMRGNN_V2` payload (covered by SHA-256).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GnnBundleMetadata {
    pub format: String,
    pub provenance: String,
    pub created_utc: String,
    pub train_records: u64,
    pub val_mae_c13: Option<f32>,
    pub val_mae_h1: Option<f32>,
    pub solvent_names: Vec<String>,
    /// Additional X-H (`1H` on non-carbon heavy atoms) `sd_ppm` multiplier for `FERRIC_NMRGNN_V2`.
    #[serde(default = "default_sigma_scale_h1_xh")]
    pub sigma_scale_h1_xh: f32,
    /// Optional Student-t (`nu = 5`) uncertainty calibration (`M6_alea_epi_hose_scaf_ens`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_calibration: Option<UncertaintyCalibrationV1>,
    /// Optional target heteronucleus tag (`"19F"`, `"31P"`, `"11B"`, `"29Si"`) for single-nucleus bundles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_nucleus: Option<String>,
    /// Optional SPDX data/weights license tag (e.g. `"CC-BY-4.0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Optional indicator that training excluded sealed holdout `InChIKey-14` sets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_firewall_verified: Option<bool>,
    /// Optional indicator that ensemble `sd_ppm` values were post-hoc calibrated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated: Option<bool>,
    /// Optional scope description for `calibrated` (e.g. `"single-env-scaffold-val-only"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_scope: Option<String>,
}

impl Default for GnnBundleMetadata {
    fn default() -> Self {
        Self {
            format: "FERRIC_NMRGNN_V1".to_string(),
            provenance: "Clean-room GINE (Jonas & Kuhn 2019; Hu et al. ICLR 2020)".to_string(),
            created_utc: String::new(),
            train_records: 0,
            val_mae_c13: None,
            val_mae_h1: None,
            solvent_names: SOLVENT_NAMES.iter().map(|s| (*s).to_string()).collect(),
            sigma_scale_h1_xh: 1.0,
            uncertainty_calibration: None,
            target_nucleus: None,
            license: None,
            holdout_firewall_verified: None,
            calibrated: None,
            calibration_scope: None,
        }
    }
}

/// Per-heavy-atom chemical shift prediction with decomposed aleatoric & epistemic uncertainty.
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

/// Combined quantized `13C` + `1H` GNN ensemble bundle (`FERRIC_NMRGNN_V1` or `FERRIC_NMRGNN_V2`).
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

/// Minimum heavy-atom count before spawning `std::thread::scope` ensemble member workers
/// (determined by cutoff sweep on 1,000-mol R2_DEV Fold-0: `<=3` stays serial; `>=4` runs parallel).
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MEMBER_MIN_HEAVY_ATOMS: usize = 4;

#[cfg(not(target_arch = "wasm32"))]
static ACTIVE_ENSEMBLE_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(not(target_arch = "wasm32"))]
fn cached_parallelism() -> usize {
    static MAX_CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    })
}

#[cfg(not(target_arch = "wasm32"))]
struct EnsembleThreadGuard {
    reserved: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for EnsembleThreadGuard {
    fn drop(&mut self) {
        if self.reserved > 0 {
            ACTIVE_ENSEMBLE_THREADS.fetch_sub(self.reserved, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn enter_ensemble_call(max_extra: usize, allow_parallel: bool) -> (EnsembleThreadGuard, usize) {
    use std::sync::atomic::Ordering;
    let cap = cached_parallelism();
    let prev = ACTIVE_ENSEMBLE_THREADS.fetch_add(1, Ordering::AcqRel);
    let mut reserved_total = 1usize;
    let mut extra = 0usize;
    // Only fan out ensemble members when no other concurrent ensemble call is active,
    // preventing nested oversubscription when external callers parallelize across molecules.
    if allow_parallel && max_extra > 0 && prev == 0 && cap > 1 {
        let want = max_extra.min(cap - 1);
        if ACTIVE_ENSEMBLE_THREADS
            .compare_exchange(1, 1 + want, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            reserved_total += want;
            extra = want;
        }
    }
    (
        EnsembleThreadGuard {
            reserved: reserved_total,
        },
        extra,
    )
}

fn eval_v2_members_ordered<T, F>(
    members: &[NmrGnnV2Member],
    num_atoms: usize,
    eval_fn: F,
) -> Result<Vec<T>, NmrGnnError>
where
    T: Send,
    F: Fn(&NmrGnnV2Member, &mut V2ForwardWorkspace) -> Result<T, NmrGnnError> + Sync,
{
    #[cfg(target_arch = "wasm32")]
    let _ = num_atoms;

    #[cfg(not(target_arch = "wasm32"))]
    {
        let allow_parallel = members.len() > 1 && num_atoms >= PARALLEL_MEMBER_MIN_HEAVY_ATOMS;
        let (_guard, extra) = enter_ensemble_call(members.len().saturating_sub(1), allow_parallel);
        if allow_parallel && extra >= members.len() - 1 {
            return std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(members.len() - 1);
                for member in &members[1..] {
                    handles.push(s.spawn(|| {
                        let mut ws = V2ForwardWorkspace::default();
                        eval_fn(member, &mut ws)
                    }));
                }
                let mut ws0 = V2ForwardWorkspace::default();
                let first = eval_fn(&members[0], &mut ws0);
                let mut out = Vec::with_capacity(members.len());
                out.push(first?);
                for h in handles {
                    out.push(h.join().map_err(|_| {
                        NmrGnnError::InvalidFormat(
                            "worker thread panicked during V2 inference".to_string(),
                        )
                    })??);
                }
                Ok(out)
            });
        } else if allow_parallel && extra > 0 {
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let run_worker = || -> Vec<(usize, Result<T, NmrGnnError>)> {
                let mut ws = V2ForwardWorkspace::default();
                let mut local = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= members.len() {
                        break;
                    }
                    local.push((idx, eval_fn(&members[idx], &mut ws)));
                }
                local
            };
            let chunks: Vec<Vec<(usize, Result<T, NmrGnnError>)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(extra);
                for _ in 0..extra {
                    handles.push(s.spawn(run_worker));
                }
                let mut all = Vec::with_capacity(extra + 1);
                all.push(run_worker());
                for h in handles {
                    all.push(h.join().unwrap_or_else(|_| Vec::new()));
                }
                all
            });
            let mut slots: Vec<Option<Result<T, NmrGnnError>>> =
                (0..members.len()).map(|_| None).collect();
            for chunk in chunks {
                for (idx, res) in chunk {
                    slots[idx] = Some(res);
                }
            }
            let mut out = Vec::with_capacity(members.len());
            for slot in slots {
                let res = slot.ok_or_else(|| {
                    NmrGnnError::InvalidFormat(
                        "worker thread panicked during V2 inference".to_string(),
                    )
                })?;
                out.push(res?);
            }
            return Ok(out);
        }
    }

    let mut ws = V2ForwardWorkspace::default();
    let mut out = Vec::with_capacity(members.len());
    for member in members {
        out.push(eval_fn(member, &mut ws)?);
    }
    Ok(out)
}

impl NmrGnnBundle {
    /// Construct an untrained V1 bundle (fail-closed during normal inference).
    pub fn new_untrained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION,
            weights_trained: false,
            metadata,
            c13,
            h1,
            v2: None,
        }
    }

    /// Construct a trained V1 bundle ready for `FERRIC_NMRGNN_V1` serialization and inference.
    pub fn new_trained(c13: GineEnsemble, h1: GineEnsemble, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION,
            weights_trained: true,
            metadata,
            c13,
            h1,
            v2: None,
        }
    }

    /// Construct an untrained V2 bundle (fail-closed during normal inference).
    pub fn new_v2_untrained(v2: NmrGnnV2Bundle, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION_V2,
            weights_trained: false,
            metadata,
            c13: GineEnsemble::empty(1, 1),
            h1: GineEnsemble::empty(1, 1),
            v2: Some(v2),
        }
    }

    /// Construct a trained V2 bundle ready for `FERRIC_NMRGNN_V2` serialization and inference.
    pub fn new_v2_trained(v2: NmrGnnV2Bundle, metadata: GnnBundleMetadata) -> Self {
        Self {
            version: FERRIC_NMRGNN_VERSION_V2,
            weights_trained: true,
            metadata,
            c13: GineEnsemble::empty(1, 1),
            h1: GineEnsemble::empty(1, 1),
            v2: Some(v2),
        }
    }

    /// Predict ¹³C chemical shifts for all carbon heavy atoms in `mol`.
    /// Fails closed with [`NmrGnnError::UntrainedWeights`] if `!self.weights_trained`.
    pub fn predict_c13(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        self.predict_c13_with_options(mol, solvent, false)
    }

    /// Predict ¹H chemical shifts for all proton-bearing heavy atoms (`total_h > 0`) in `mol`.
    /// Fails closed with [`NmrGnnError::UntrainedWeights`] if `!self.weights_trained`.
    pub fn predict_h1(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        self.predict_h1_with_options(mol, solvent, false)
    }

    /// Predict ¹³C chemical shifts with explicit opt-in for untrained weights (tests only).
    pub fn predict_c13_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        let (preds, _) = self.predict_with_scaffold_hash(mol, solvent, true, allow_untrained)?;
        Ok(preds)
    }

    /// Predict ¹H chemical shifts with explicit opt-in for untrained weights (tests only).
    pub fn predict_h1_with_options(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        let (preds, _) = self.predict_with_scaffold_hash(mol, solvent, false, allow_untrained)?;
        Ok(preds)
    }

    /// Returns `true` when this bundle consumes the 5-d continuous `solvent_physics` features
    /// (`v0.19.3+`). Legacy `v0.19.2` bundles (`false`) preserve legacy index `3` for `H2O/D2O`.
    pub fn uses_solvent_physics(&self) -> bool {
        self.version == FERRIC_NMRGNN_VERSION_V2
            && self.v2.as_ref().is_some_and(|v| {
                v.c13.has_solvent_physics || v.h1.as_ref().is_some_and(|h| h.has_solvent_physics)
            })
    }

    fn extract_graph_features_for_bundle(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
    ) -> Result<NmrGraphFeatures, NmrGnnError> {
        let use_solv_phys = self.uses_solvent_physics();
        if self.version == FERRIC_NMRGNN_VERSION_V2 {
            let nf = self
                .v2
                .as_ref()
                .map(|v| v.c13.node_feat_dim)
                .unwrap_or(NODE_FEAT_DIM_V2);
            if nf == NODE_FEAT_DIM_V2_HBOND {
                try_extract_nmr_graph_features_t25_1_for_model(mol, solvent, use_solv_phys)
            } else {
                try_extract_nmr_graph_features_v2_for_model(mol, solvent, use_solv_phys)
            }
        } else {
            try_extract_nmr_graph_features_for_model(mol, solvent, false)
        }
    }

    /// Predict ¹³C or ¹H chemical shifts along with the component's canonical Murcko scaffold hash
    /// (`None` if acyclic) in a single graph-feature extraction pass.
    pub fn predict_with_scaffold_hash(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        is_c13: bool,
        allow_untrained: bool,
    ) -> Result<(Vec<AtomShiftPrediction>, Option<u64>), NmrGnnError> {
        let features = self.extract_graph_features_for_bundle(mol, solvent)?;
        let scaffold_hash = compute_murcko_scaffold_hash(&features);
        let all = self.forward_all_heavy_atoms(&features, is_c13, allow_untrained)?;
        let filtered = if is_c13 {
            all.into_iter().filter(|p| p.element == "C").collect()
        } else {
            all.into_iter().filter(|p| p.total_h > 0).collect()
        };
        Ok((filtered, scaffold_hash))
    }

    /// Predict BOTH ¹³C and ¹H chemical shifts along with the component's canonical Murcko scaffold
    /// hash (`None` if acyclic) using a single graph extraction and (when `v2.shared_dual_head`)
    /// a single shared GNN trunk pass per ensemble member.
    pub fn predict_both_with_scaffold_hash(
        &self,
        mol: &AnalytMol,
        solvent: Option<&str>,
        allow_untrained: bool,
    ) -> Result<DualHeadAtomPredictions, NmrGnnError> {
        let features = self.extract_graph_features_for_bundle(mol, solvent)?;
        let scaffold_hash = compute_murcko_scaffold_hash(&features);
        let (all_c13, all_h1) = self.forward_both_heavy_atoms(&features, allow_untrained)?;
        let c13_filtered = all_c13.into_iter().filter(|p| p.element == "C").collect();
        let h1_filtered = all_h1.into_iter().filter(|p| p.total_h > 0).collect();
        Ok((c13_filtered, h1_filtered, scaffold_hash))
    }

    fn validate_forward_inputs(
        &self,
        features: &NmrGraphFeatures,
        allow_untrained: bool,
    ) -> Result<(), NmrGnnError> {
        if !self.weights_trained && !allow_untrained {
            return Err(NmrGnnError::UntrainedWeights);
        }
        let n = features.num_atoms;
        if features.from_mol.len() != n
            || features.heavy_elements.len() != n
            || features.heavy_total_h.len() != n
        {
            return Err(NmrGnnError::DimensionMismatch(
                "NmrGraphFeatures metadata vectors do not match num_atoms".to_string(),
            ));
        }
        if let Some(ref cal) = self.metadata.uncertainty_calibration {
            cal.validate()?;
        }
        Ok(())
    }

    /// Run ensemble inference for BOTH ¹³C and ¹H across every heavy atom `0..features.num_atoms`.
    /// Executes one shared trunk pass per ensemble member when `v2.shared_dual_head == true`
    /// and falls back cleanly to dual calls when `false`.
    pub fn forward_both_heavy_atoms(
        &self,
        features: &NmrGraphFeatures,
        allow_untrained: bool,
    ) -> Result<(Vec<AtomShiftPrediction>, Vec<AtomShiftPrediction>), NmrGnnError> {
        self.validate_forward_inputs(features, allow_untrained)?;
        if self.version == FERRIC_NMRGNN_VERSION_V2 {
            let v2 = self.v2.as_ref().ok_or_else(|| {
                NmrGnnError::InvalidFormat("V2 bundle missing v2 payload".to_string())
            })?;
            if v2.shared_dual_head {
                let ens = &v2.c13;
                if ens.members.is_empty() {
                    return Err(NmrGnnError::EmptyEnsemble("13C"));
                }
                check_sigma_scale(ens.sigma_scale, "NmrGnnV2Ensemble sigma_scale")?;
                check_sigma_scale(ens.sigma_scale_h1, "NmrGnnV2Ensemble sigma_scale_h1")?;
                check_sigma_scale(
                    self.metadata.sigma_scale_h1_xh,
                    "GnnBundleMetadata sigma_scale_h1_xh",
                )?;
                let member_pairs =
                    eval_v2_members_ordered(&ens.members, features.num_atoms, |member, ws| {
                        member.forward_both_with_ws(features, ws)
                    })?;
                let mut c13_outputs = Vec::with_capacity(ens.members.len());
                let mut h1_outputs = Vec::with_capacity(ens.members.len());
                for (c_out, h_out) in member_pairs {
                    c13_outputs.push(c_out);
                    h1_outputs.push(h_out);
                }
                let k = ens.members.len();
                let c13_preds = self.aggregate_member_outputs(
                    features,
                    true,
                    k,
                    ens.sigma_scale as f64,
                    &c13_outputs,
                );
                let h1_preds = self.aggregate_member_outputs(
                    features,
                    false,
                    k,
                    ens.sigma_scale_h1 as f64,
                    &h1_outputs,
                );
                return Ok((c13_preds, h1_preds));
            }
        }
        Ok((
            self.forward_all_heavy_atoms(features, true, allow_untrained)?,
            self.forward_all_heavy_atoms(features, false, allow_untrained)?,
        ))
    }

    /// Run ensemble inference for every heavy atom `0..features.num_atoms`.
    pub fn forward_all_heavy_atoms(
        &self,
        features: &NmrGraphFeatures,
        is_c13: bool,
        allow_untrained: bool,
    ) -> Result<Vec<AtomShiftPrediction>, NmrGnnError> {
        self.validate_forward_inputs(features, allow_untrained)?;

        let (k_members, sigma_scale, member_outputs) = if self.version == FERRIC_NMRGNN_VERSION_V2 {
            let v2 = self.v2.as_ref().ok_or_else(|| {
                NmrGnnError::InvalidFormat("V2 bundle missing v2 payload".to_string())
            })?;
            let (ens, use_h1_head, nuc_name) = if v2.shared_dual_head {
                (&v2.c13, !is_c13, if is_c13 { "13C" } else { "1H" })
            } else if is_c13 {
                (&v2.c13, false, "13C")
            } else {
                let h1_ens = v2.h1.as_ref().ok_or(NmrGnnError::EmptyEnsemble("1H"))?;
                (h1_ens, false, "1H")
            };
            if ens.members.is_empty() {
                return Err(NmrGnnError::EmptyEnsemble(nuc_name));
            }
            let raw_scale = if use_h1_head && v2.shared_dual_head {
                ens.sigma_scale_h1
            } else {
                ens.sigma_scale
            };
            check_sigma_scale(raw_scale, "NmrGnnV2Ensemble sigma_scale")?;
            check_sigma_scale(
                self.metadata.sigma_scale_h1_xh,
                "GnnBundleMetadata sigma_scale_h1_xh",
            )?;
            let outputs =
                eval_v2_members_ordered(&ens.members, features.num_atoms, |member, ws| {
                    member.forward_with_ws(features, use_h1_head, ws)
                })?;
            (ens.members.len(), raw_scale as f64, outputs)
        } else {
            let (ens, nuc_name) = if is_c13 {
                (&self.c13, "13C")
            } else {
                (&self.h1, "1H")
            };
            if ens.members.is_empty() {
                return Err(NmrGnnError::EmptyEnsemble(nuc_name));
            }
            check_sigma_scale(ens.sigma_scale, "GineEnsemble sigma_scale")?;
            let mut outputs = Vec::with_capacity(ens.members.len());
            for member in &ens.members {
                outputs.push(member.forward(features)?);
            }
            (ens.members.len(), ens.sigma_scale as f64, outputs)
        };

        Ok(
            self.aggregate_member_outputs(
                features,
                is_c13,
                k_members,
                sigma_scale,
                &member_outputs,
            ),
        )
    }

    fn aggregate_member_outputs(
        &self,
        features: &NmrGraphFeatures,
        is_c13: bool,
        k_members: usize,
        sigma_scale: f64,
        member_outputs: &[Vec<(f64, f64)>],
    ) -> Vec<AtomShiftPrediction> {
        let n = features.num_atoms;
        let node_dim = if features.x_node.len() == n * NODE_FEAT_DIM_V2_HBOND {
            NODE_FEAT_DIM_V2_HBOND
        } else if features.x_node.len() == n * NODE_FEAT_DIM_V2 {
            NODE_FEAT_DIM_V2
        } else {
            NODE_FEAT_DIM
        };
        let has_valid_x = features.x_node.len() == n * node_dim;
        let cal = self.metadata.uncertainty_calibration.as_ref();

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut mus = Vec::with_capacity(k_members);
            let mut sigmas = Vec::with_capacity(k_members);
            let is_ch = has_valid_x && features.x_node[i * node_dim] >= 0.5;
            let (s_al_cal, s_ep_cal) = match cal {
                Some(c) if is_c13 => (c.c13_s_al, c.c13_s_ep),
                Some(c) if is_ch => (c.h1_ch_s_al, c.h1_ch_s_ep),
                Some(c) => (c.h1_xh_s_al, c.h1_xh_s_ep),
                None => (1.0, 1.0),
            };
            let sigma_mult = if cal.is_some() { s_al_cal } else { sigma_scale };
            for m in member_outputs {
                let (mu, sig) = m[i];
                mus.push(mu);
                sigmas.push(sig * sigma_mult);
            }
            let kf = k_members as f64;
            let mu_ens = mus.iter().sum::<f64>() / kf;
            let aleatoric_var = sigmas.iter().map(|&s| s * s).sum::<f64>() / kf;
            let epistemic_var = mus
                .iter()
                .map(|&m| {
                    let d = m - mu_ens;
                    d * d
                })
                .sum::<f64>()
                / kf;
            let (sd_ppm, aleatoric_sd_ppm, epistemic_sd_ppm) = if cal.is_some() {
                let ep_scaled = s_ep_cal * s_ep_cal * epistemic_var;
                (
                    (aleatoric_var + ep_scaled).sqrt(),
                    aleatoric_var.sqrt(),
                    ep_scaled.sqrt(),
                )
            } else {
                let sd_ens = (aleatoric_var + epistemic_var).sqrt();
                let xh_sd_scale = if self.version == FERRIC_NMRGNN_VERSION_V2
                    && !is_c13
                    && (features.x_node.len() == n * NODE_FEAT_DIM_V2
                        || features.x_node.len() == n * NODE_FEAT_DIM_V2_HBOND)
                    && !is_ch
                {
                    self.metadata.sigma_scale_h1_xh as f64
                } else {
                    1.0
                };
                (
                    sd_ens * xh_sd_scale,
                    aleatoric_var.sqrt() * xh_sd_scale,
                    epistemic_var.sqrt() * xh_sd_scale,
                )
            };

            out.push(AtomShiftPrediction {
                heavy_idx: i,
                mol_atom_idx: features.from_mol[i],
                element: features.heavy_elements[i].clone(),
                total_h: features.heavy_total_h[i],
                mu_ppm: mu_ens,
                sd_ppm,
                aleatoric_sd_ppm,
                epistemic_sd_ppm,
                member_mus: mus,
                member_sigmas: sigmas,
            });
        }

        out
    }

    /// Serialize bundle to the compact `FERRIC_NMRGNN_V1` or `FERRIC_NMRGNN_V2` binary format with SHA-256 digest.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NmrGnnError> {
        if let Some(ref cal) = self.metadata.uncertainty_calibration {
            cal.validate()?;
        }
        let mut payload = Vec::new();
        let meta_json = serde_json::to_vec(&self.metadata)
            .map_err(|e| NmrGnnError::InvalidFormat(format!("metadata JSON encode error: {e}")))?;
        if meta_json.len() > MAX_METADATA_BYTES {
            return Err(NmrGnnError::InvalidFormat(format!(
                "metadata JSON length {} exceeds {MAX_METADATA_BYTES}",
                meta_json.len()
            )));
        }
        payload.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        payload.extend_from_slice(&meta_json);

        let version = self.version;
        if version == FERRIC_NMRGNN_VERSION_V2 {
            let v2 = self.v2.as_ref().ok_or_else(|| {
                NmrGnnError::InvalidFormat("V2 bundle missing v2 payload".to_string())
            })?;
            write_v2_bundle(v2, &mut payload)?;
        } else if version == FERRIC_NMRGNN_VERSION {
            write_ensemble(&self.c13, &mut payload)?;
            write_ensemble(&self.h1, &mut payload)?;
        } else {
            return Err(NmrGnnError::InvalidFormat(format!(
                "unsupported version {version}"
            )));
        }

        let total_len = HEADER_BYTES + payload.len();
        if total_len > MAX_BUNDLE_BYTES {
            return Err(NmrGnnError::BundleTooLarge {
                bytes: total_len,
                max: MAX_BUNDLE_BYTES,
            });
        }

        let digest_hex = sha256_hex(&payload);
        let digest_bytes = decode_hex32(&digest_hex)?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(FERRIC_NMRGNN_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        let flags = if self.weights_trained {
            FLAG_WEIGHTS_TRAINED
        } else {
            0u32
        };
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&digest_bytes);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Parse and SHA-256 verify a `FERRIC_NMRGNN_V1` or `FERRIC_NMRGNN_V2` binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NmrGnnError> {
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err(NmrGnnError::BundleTooLarge {
                bytes: bytes.len(),
                max: MAX_BUNDLE_BYTES,
            });
        }
        if bytes.len() < HEADER_BYTES {
            return Err(NmrGnnError::InvalidFormat(
                "truncated FERRIC_NMRGNN header".to_string(),
            ));
        }
        if &bytes[0..8] != FERRIC_NMRGNN_MAGIC {
            return Err(NmrGnnError::InvalidFormat(
                "invalid FERRIC_NMRGNN magic bytes".to_string(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FERRIC_NMRGNN_VERSION && version != FERRIC_NMRGNN_VERSION_V2 {
            return Err(NmrGnnError::InvalidFormat(format!(
                "unsupported version {version}"
            )));
        }
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let weights_trained = (flags & FLAG_WEIGHTS_TRAINED) != 0;
        let payload_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if HEADER_BYTES.checked_add(payload_len) != Some(bytes.len()) {
            return Err(NmrGnnError::InvalidFormat(format!(
                "payload length mismatch: header declares {payload_len} bytes, buffer has {}",
                bytes.len() - HEADER_BYTES
            )));
        }

        let expected_hex = encode_hex(&bytes[20..52]);
        let payload = &bytes[HEADER_BYTES..];
        let actual_hex = sha256_hex(payload);
        if actual_hex != expected_hex {
            return Err(NmrGnnError::ChecksumMismatch {
                expected: expected_hex,
                actual: actual_hex,
            });
        }

        let mut cursor = ByteCursor::new(payload);
        let meta_len = cursor.read_u32()? as usize;
        if meta_len > MAX_METADATA_BYTES {
            return Err(NmrGnnError::InvalidFormat(format!(
                "metadata length {meta_len} exceeds {MAX_METADATA_BYTES}"
            )));
        }
        let meta_bytes = cursor.read_bytes(meta_len)?;
        let metadata: GnnBundleMetadata = serde_json::from_slice(meta_bytes)
            .map_err(|e| NmrGnnError::InvalidFormat(format!("invalid metadata JSON: {e}")))?;
        check_sigma_scale(
            metadata.sigma_scale_h1_xh,
            "GnnBundleMetadata sigma_scale_h1_xh",
        )?;
        if let Some(ref cal) = metadata.uncertainty_calibration {
            cal.validate()?;
        }

        if version == FERRIC_NMRGNN_VERSION_V2 {
            let v2 = read_v2_bundle(&mut cursor)?;
            if cursor.remaining() != 0 {
                return Err(NmrGnnError::InvalidFormat(format!(
                    "{} trailing bytes inside payload",
                    cursor.remaining()
                )));
            }
            v2.validate(weights_trained)?;
            Ok(Self {
                version,
                weights_trained,
                metadata,
                c13: GineEnsemble::empty(1, 1),
                h1: GineEnsemble::empty(1, 1),
                v2: Some(v2),
            })
        } else {
            let c13 = read_ensemble(&mut cursor)?;
            let h1 = read_ensemble(&mut cursor)?;
            if cursor.remaining() != 0 {
                return Err(NmrGnnError::InvalidFormat(format!(
                    "{} trailing bytes inside payload",
                    cursor.remaining()
                )));
            }
            c13.validate(weights_trained)?;
            h1.validate(weights_trained)?;
            Ok(Self {
                version,
                weights_trained,
                metadata,
                c13,
                h1,
                v2: None,
            })
        }
    }
}

// ============================================================================
// Binary Codec Helpers
// ============================================================================

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn decode_hex32(hex: &str) -> Result<[u8; 32], NmrGnnError> {
    if hex.len() != 64 {
        return Err(NmrGnnError::InvalidFormat(
            "SHA-256 hex digest must be 64 chars".to_string(),
        ));
    }
    let mut out = [0u8; 32];
    let raw = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_val(raw[2 * i])?;
        let lo = hex_val(raw[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_val(c: u8) -> Result<u8, NmrGnnError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(NmrGnnError::InvalidFormat(
            "invalid hex character in SHA-256".to_string(),
        )),
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], NmrGnnError> {
        if self.remaining() < len {
            return Err(NmrGnnError::InvalidFormat(
                "unexpected EOF in payload".to_string(),
            ));
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, NmrGnnError> {
        let b = self.read_bytes(1)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, NmrGnnError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, NmrGnnError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, NmrGnnError> {
        let b = self.read_bytes(4)?;
        let val = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !val.is_finite() {
            return Err(NmrGnnError::InvalidFormat(
                "non-finite f32 weight/bias/scale in bundle".to_string(),
            ));
        }
        Ok(val)
    }
}

fn write_quant_linear(q: &QuantLinear, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if q.weights_i8.len() != q.out_dim * q.in_dim
        || q.scales.len() != q.out_dim
        || q.bias.len() != q.out_dim
    {
        return Err(NmrGnnError::DimensionMismatch(
            "QuantLinear internal buffer mismatch".to_string(),
        ));
    }
    out.extend_from_slice(&(q.out_dim as u16).to_le_bytes());
    out.extend_from_slice(&(q.in_dim as u16).to_le_bytes());
    for &w in &q.weights_i8 {
        out.push(w as u8);
    }
    for &s in &q.scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &b in &q.bias {
        out.extend_from_slice(&b.to_le_bytes());
    }
    Ok(())
}

fn read_quant_linear(
    cursor: &mut ByteCursor<'_>,
    expected_out: usize,
    expected_in: usize,
) -> Result<QuantLinear, NmrGnnError> {
    let out_dim = cursor.read_u16()? as usize;
    let in_dim = cursor.read_u16()? as usize;
    if out_dim != expected_out || in_dim != expected_in {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "QuantLinear dims ({out_dim}x{in_dim}) != expected ({expected_out}x{expected_in})"
        )));
    }
    let len = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| NmrGnnError::DimensionMismatch("QuantLinear dim overflow".to_string()))?;
    let w_bytes = cursor.read_bytes(len)?;
    let weights_i8: Vec<i8> = w_bytes.iter().map(|&u| u as i8).collect();
    let mut scales = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        let s = cursor.read_f32()?;
        check_positive_bounded(s, MAX_WEIGHT_SCALE, "QuantLinear scale")?;
        scales.push(s);
    }
    let mut bias = Vec::with_capacity(out_dim);
    for _ in 0..out_dim {
        let b = cursor.read_f32()?;
        check_finite_bounded(b, MAX_BIAS_ABS, "QuantLinear bias")?;
        bias.push(b);
    }
    Ok(QuantLinear {
        out_dim,
        in_dim,
        weights_i8,
        scales,
        bias,
    })
}

fn write_layer_norm(ln: &LayerNormParams, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if ln.gamma.len() != ln.dim || ln.beta.len() != ln.dim {
        return Err(NmrGnnError::DimensionMismatch(
            "LayerNorm internal buffer mismatch".to_string(),
        ));
    }
    out.extend_from_slice(&(ln.dim as u16).to_le_bytes());
    for &g in &ln.gamma {
        out.extend_from_slice(&g.to_le_bytes());
    }
    for &b in &ln.beta {
        out.extend_from_slice(&b.to_le_bytes());
    }
    Ok(())
}

fn read_layer_norm(
    cursor: &mut ByteCursor<'_>,
    expected_dim: usize,
) -> Result<LayerNormParams, NmrGnnError> {
    let dim = cursor.read_u16()? as usize;
    if dim != expected_dim {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "LayerNorm dim {dim} != expected {expected_dim}"
        )));
    }
    let mut gamma = Vec::with_capacity(dim);
    for _ in 0..dim {
        let g = cursor.read_f32()?;
        check_finite_bounded(g, MAX_NORM_PARAM_ABS, "LayerNorm gamma")?;
        gamma.push(g);
    }
    let mut beta = Vec::with_capacity(dim);
    for _ in 0..dim {
        let b = cursor.read_f32()?;
        check_finite_bounded(b, MAX_NORM_PARAM_ABS, "LayerNorm beta")?;
        beta.push(b);
    }
    Ok(LayerNormParams { dim, gamma, beta })
}

fn write_ensemble(ens: &GineEnsemble, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    if ens.members.len() > MAX_ENSEMBLE_MEMBERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "ensemble member count {} > {MAX_ENSEMBLE_MEMBERS}",
            ens.members.len()
        )));
    }
    if ens.hidden_dim == 0 || ens.hidden_dim > MAX_HIDDEN_DIM {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "hidden_dim {} out of bounds",
            ens.hidden_dim
        )));
    }
    if ens.num_layers == 0 || ens.num_layers > MAX_LAYERS {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "num_layers {} out of bounds",
            ens.num_layers
        )));
    }
    out.extend_from_slice(&(ens.members.len() as u16).to_le_bytes());
    out.extend_from_slice(&(ens.hidden_dim as u16).to_le_bytes());
    out.extend_from_slice(&(ens.num_layers as u16).to_le_bytes());
    out.extend_from_slice(&ens.sigma_scale.to_le_bytes());

    for m in &ens.members {
        if m.hidden_dim != ens.hidden_dim || m.layers.len() != ens.num_layers {
            return Err(NmrGnnError::DimensionMismatch(
                "member dims do not match ensemble header".to_string(),
            ));
        }
        write_quant_linear(&m.node_enc, out)?;
        write_layer_norm(&m.node_norm, out)?;
        for l in &m.layers {
            out.extend_from_slice(&l.eps.to_le_bytes());
            write_quant_linear(&l.edge_enc, out)?;
            write_quant_linear(&l.mlp1, out)?;
            write_layer_norm(&l.norm1, out)?;
            write_quant_linear(&l.mlp2, out)?;
            write_layer_norm(&l.norm2, out)?;
        }
        write_quant_linear(&m.head_fc1, out)?;
        write_layer_norm(&m.head_norm, out)?;
        write_quant_linear(&m.head_fc2, out)?;
    }
    Ok(())
}

fn read_ensemble(cursor: &mut ByteCursor<'_>) -> Result<GineEnsemble, NmrGnnError> {
    let n_members = cursor.read_u16()? as usize;
    let hidden_dim = cursor.read_u16()? as usize;
    let num_layers = cursor.read_u16()? as usize;
    let sigma_scale = cursor.read_f32()?;
    check_sigma_scale(sigma_scale, "GineEnsemble sigma_scale")?;

    if n_members > MAX_ENSEMBLE_MEMBERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "n_members {n_members} > MAX_ENSEMBLE_MEMBERS ({MAX_ENSEMBLE_MEMBERS})"
        )));
    }
    if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
        return Err(NmrGnnError::InvalidFormat(format!(
            "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
        )));
    }
    if num_layers == 0 || num_layers > MAX_LAYERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "num_layers {num_layers} out of 1..={MAX_LAYERS}"
        )));
    }

    let jk_dim = 2 * hidden_dim + SOLVENT_DIM;
    let mut members = Vec::with_capacity(n_members);
    for _ in 0..n_members {
        let node_enc = read_quant_linear(cursor, hidden_dim, NODE_FEAT_DIM)?;
        let node_norm = read_layer_norm(cursor, hidden_dim)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let eps = cursor.read_f32()?;
            check_finite_bounded(eps, MAX_EPS_ABS, "GineLayer eps")?;
            let edge_enc = read_quant_linear(cursor, hidden_dim, EDGE_FEAT_DIM)?;
            let mlp1 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm1 = read_layer_norm(cursor, hidden_dim)?;
            let mlp2 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm2 = read_layer_norm(cursor, hidden_dim)?;
            layers.push(GineLayer {
                eps,
                edge_enc,
                mlp1,
                norm1,
                mlp2,
                norm2,
            });
        }
        let head_fc1 = read_quant_linear(cursor, hidden_dim, jk_dim)?;
        let head_norm = read_layer_norm(cursor, hidden_dim)?;
        let head_fc2 = read_quant_linear(cursor, 2, hidden_dim)?;
        members.push(GineMember {
            hidden_dim,
            node_enc,
            node_norm,
            layers,
            head_fc1,
            head_norm,
            head_fc2,
        });
    }

    Ok(GineEnsemble {
        hidden_dim,
        num_layers,
        sigma_scale,
        members,
    })
}

fn write_v2_ensemble(ens: &NmrGnnV2Ensemble, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    ens.validate(false)?;
    out.extend_from_slice(&(ens.members.len() as u16).to_le_bytes());
    out.extend_from_slice(&(ens.hidden_dim as u16).to_le_bytes());
    out.extend_from_slice(&(ens.edge_dim as u16).to_le_bytes());
    out.extend_from_slice(&(ens.num_layers as u16).to_le_bytes());
    out.extend_from_slice(&(ens.node_feat_dim as u16).to_le_bytes());
    out.extend_from_slice(&(ens.edge_feat_dim as u16).to_le_bytes());
    let has_compact_vn = ens.members.iter().any(|m| m.compact_vn.is_some());
    let mut ens_flags = 0u8;
    if ens.shared_dual_head {
        ens_flags |= V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD;
    }
    if ens.has_xh_head {
        ens_flags |= V2_ENSEMBLE_FLAG_HAS_XH_HEAD;
    }
    if ens.has_solvent_physics {
        ens_flags |= V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS;
    }
    if has_compact_vn {
        ens_flags |= V2_ENSEMBLE_FLAG_HAS_COMPACT_VN;
    }
    out.push(ens_flags);
    out.extend_from_slice(&ens.sigma_scale.to_le_bytes());
    out.extend_from_slice(&ens.sigma_scale_h1.to_le_bytes());

    for m in &ens.members {
        if has_compact_vn {
            if let Some(vn) = &m.compact_vn {
                out.extend_from_slice(&(vn.vn_rank as u16).to_le_bytes());
                write_quant_linear(&vn.vn_init, out)?;
                write_quant_linear(&vn.fc1, out)?;
                write_layer_norm(&vn.norm1, out)?;
                write_quant_linear(&vn.fc2, out)?;
                write_layer_norm(&vn.norm2, out)?;
            } else {
                out.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        write_quant_linear(&m.node_enc, out)?;
        write_layer_norm(&m.node_norm, out)?;
        write_quant_linear(&m.edge_init, out)?;
        write_layer_norm(&m.edge_init_norm, out)?;
        for l in &m.layers {
            out.extend_from_slice(&l.eps.to_le_bytes());
            write_quant_linear(&l.edge_u, out)?;
            write_quant_linear(&l.edge_v, out)?;
            write_quant_linear(&l.edge_e, out)?;
            write_layer_norm(&l.edge_norm, out)?;
            write_quant_linear(&l.gate_e, out)?;
            write_quant_linear(&l.msg_e, out)?;
            for &a in &l.alpha_mean {
                out.extend_from_slice(&a.to_le_bytes());
            }
            write_quant_linear(&l.mlp1, out)?;
            write_layer_norm(&l.norm1, out)?;
            write_quant_linear(&l.mlp2, out)?;
            write_layer_norm(&l.norm2, out)?;
        }
        write_quant_linear(&m.head_fc1, out)?;
        write_layer_norm(&m.head_norm, out)?;
        write_quant_linear(&m.head_fc2, out)?;
        if ens.shared_dual_head {
            write_quant_linear(m.head_h1_fc1.as_ref().unwrap(), out)?;
            write_layer_norm(m.head_h1_norm.as_ref().unwrap(), out)?;
            write_quant_linear(m.head_h1_fc2.as_ref().unwrap(), out)?;
        }
        if ens.has_xh_head {
            write_quant_linear(m.xh_fc1.as_ref().unwrap(), out)?;
            write_layer_norm(m.xh_norm.as_ref().unwrap(), out)?;
            write_quant_linear(m.xh_fc2.as_ref().unwrap(), out)?;
        }
    }
    Ok(())
}

fn read_v2_ensemble(cursor: &mut ByteCursor<'_>) -> Result<NmrGnnV2Ensemble, NmrGnnError> {
    let n_members = cursor.read_u16()? as usize;
    let hidden_dim = cursor.read_u16()? as usize;
    let edge_dim = cursor.read_u16()? as usize;
    let num_layers = cursor.read_u16()? as usize;
    let node_feat_dim = cursor.read_u16()? as usize;
    let edge_feat_dim = cursor.read_u16()? as usize;
    let ens_flags = cursor.read_u8()?;
    let unknown_flags = ens_flags & !V2_ENSEMBLE_FLAGS_KNOWN;
    if unknown_flags != 0 {
        return Err(NmrGnnError::InvalidFormat(format!(
            "unsupported V2 ensemble flags 0x{ens_flags:02x}: unknown bits 0x{unknown_flags:02x} (supported mask 0x{V2_ENSEMBLE_FLAGS_KNOWN:02x})"
        )));
    }
    let shared_dual_head = (ens_flags & V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD) != 0;
    let has_xh_head = (ens_flags & V2_ENSEMBLE_FLAG_HAS_XH_HEAD) != 0;
    let has_solvent_physics = (ens_flags & V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS) != 0;
    let has_compact_vn = (ens_flags & V2_ENSEMBLE_FLAG_HAS_COMPACT_VN) != 0;
    let sigma_scale = cursor.read_f32()?;
    let sigma_scale_h1 = cursor.read_f32()?;
    check_sigma_scale(sigma_scale, "NmrGnnV2Ensemble sigma_scale")?;
    check_sigma_scale(sigma_scale_h1, "NmrGnnV2Ensemble sigma_scale_h1")?;

    if n_members > MAX_ENSEMBLE_MEMBERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "n_members {n_members} > MAX_ENSEMBLE_MEMBERS ({MAX_ENSEMBLE_MEMBERS})"
        )));
    }
    if hidden_dim == 0 || hidden_dim > MAX_HIDDEN_DIM {
        return Err(NmrGnnError::InvalidFormat(format!(
            "hidden_dim {hidden_dim} out of 1..={MAX_HIDDEN_DIM}"
        )));
    }
    if edge_dim == 0 || edge_dim > MAX_EDGE_DIM {
        return Err(NmrGnnError::InvalidFormat(format!(
            "edge_dim {edge_dim} out of 1..={MAX_EDGE_DIM}"
        )));
    }
    if num_layers == 0 || num_layers > MAX_LAYERS {
        return Err(NmrGnnError::InvalidFormat(format!(
            "num_layers {num_layers} out of 1..={MAX_LAYERS}"
        )));
    }
    if (node_feat_dim != NODE_FEAT_DIM_V2 && node_feat_dim != NODE_FEAT_DIM_V2_HBOND)
        || edge_feat_dim != EDGE_FEAT_DIM_V2
    {
        return Err(NmrGnnError::DimensionMismatch(format!(
            "V2 feature dims ({node_feat_dim}, {edge_feat_dim}) != ({NODE_FEAT_DIM_V2}|{NODE_FEAT_DIM_V2_HBOND}, {EDGE_FEAT_DIM_V2})"
        )));
    }

    let s_dim = if has_solvent_physics {
        SOLVENT_TOTAL_DIM_T25_1
    } else {
        SOLVENT_DIM
    };
    let xh_slice = if node_feat_dim == NODE_FEAT_DIM_V2_HBOND {
        19 + HBOND_FEAT_DIM
    } else {
        19
    };
    let jk_dim = 3 * hidden_dim + s_dim;
    let xh_dim = hidden_dim / 2;
    if has_xh_head && xh_dim == 0 {
        return Err(NmrGnnError::InvalidFormat(
            "hidden_dim must be >= 2 when has_xh_head=true".to_string(),
        ));
    }

    let mut members = Vec::with_capacity(n_members);
    for _ in 0..n_members {
        let compact_vn = if has_compact_vn {
            let vn_rank = cursor.read_u16()? as usize;
            if vn_rank == 0 {
                None
            } else {
                if vn_rank > MAX_VN_RANK {
                    return Err(NmrGnnError::DimensionMismatch(format!(
                        "vn_rank {vn_rank} > MAX_VN_RANK ({MAX_VN_RANK})"
                    )));
                }
                let vn_init = read_quant_linear(cursor, hidden_dim, s_dim)?;
                let fc1 = read_quant_linear(cursor, vn_rank, hidden_dim)?;
                let norm1 = read_layer_norm(cursor, vn_rank)?;
                let fc2 = read_quant_linear(cursor, hidden_dim, vn_rank)?;
                let norm2 = read_layer_norm(cursor, hidden_dim)?;
                Some(CompactVirtualNodeV2 {
                    vn_rank,
                    vn_init,
                    fc1,
                    norm1,
                    fc2,
                    norm2,
                })
            }
        } else {
            None
        };
        let node_enc = read_quant_linear(cursor, hidden_dim, node_feat_dim + s_dim)?;
        let node_norm = read_layer_norm(cursor, hidden_dim)?;
        let edge_init = read_quant_linear(cursor, edge_dim, edge_feat_dim)?;
        let edge_init_norm = read_layer_norm(cursor, edge_dim)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let eps = cursor.read_f32()?;
            check_finite_bounded(eps, MAX_EPS_ABS, "EdgeGatedLayerV2 eps")?;
            let edge_u = read_quant_linear(cursor, edge_dim, hidden_dim)?;
            let edge_v = read_quant_linear(cursor, edge_dim, hidden_dim)?;
            let edge_e = read_quant_linear(cursor, edge_dim, edge_dim)?;
            let edge_norm = read_layer_norm(cursor, edge_dim)?;
            let gate_e = read_quant_linear(cursor, hidden_dim, edge_dim)?;
            let msg_e = read_quant_linear(cursor, hidden_dim, edge_dim)?;
            let mut alpha_mean = Vec::with_capacity(hidden_dim);
            for _ in 0..hidden_dim {
                let a = cursor.read_f32()?;
                check_finite_bounded(a, MAX_EPS_ABS, "EdgeGatedLayerV2 alpha_mean")?;
                alpha_mean.push(a);
            }
            let mlp1 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm1 = read_layer_norm(cursor, hidden_dim)?;
            let mlp2 = read_quant_linear(cursor, hidden_dim, hidden_dim)?;
            let norm2 = read_layer_norm(cursor, hidden_dim)?;
            layers.push(EdgeGatedLayerV2 {
                eps,
                edge_u,
                edge_v,
                edge_e,
                edge_norm,
                gate_e,
                msg_e,
                alpha_mean,
                mlp1,
                norm1,
                mlp2,
                norm2,
            });
        }
        let head_fc1 = read_quant_linear(cursor, hidden_dim, jk_dim)?;
        let head_norm = read_layer_norm(cursor, hidden_dim)?;
        let head_fc2 = read_quant_linear(cursor, 2, hidden_dim)?;
        let (head_h1_fc1, head_h1_norm, head_h1_fc2) = if shared_dual_head {
            (
                Some(read_quant_linear(cursor, hidden_dim, jk_dim)?),
                Some(read_layer_norm(cursor, hidden_dim)?),
                Some(read_quant_linear(cursor, 2, hidden_dim)?),
            )
        } else {
            (None, None, None)
        };
        let (xh_fc1, xh_norm, xh_fc2) = if has_xh_head {
            (
                Some(read_quant_linear(
                    cursor,
                    xh_dim,
                    hidden_dim + xh_slice + s_dim,
                )?),
                Some(read_layer_norm(cursor, xh_dim)?),
                Some(read_quant_linear(cursor, 2, xh_dim)?),
            )
        } else {
            (None, None, None)
        };
        members.push(NmrGnnV2Member {
            hidden_dim,
            edge_dim,
            node_feat_dim,
            edge_feat_dim,
            shared_dual_head,
            has_xh_head,
            has_solvent_physics,
            compact_vn,
            node_enc,
            node_norm,
            edge_init,
            edge_init_norm,
            layers,
            head_fc1,
            head_norm,
            head_fc2,
            head_h1_fc1,
            head_h1_norm,
            head_h1_fc2,
            xh_fc1,
            xh_norm,
            xh_fc2,
        });
    }

    Ok(NmrGnnV2Ensemble {
        hidden_dim,
        edge_dim,
        num_layers,
        node_feat_dim,
        edge_feat_dim,
        shared_dual_head,
        has_xh_head,
        has_solvent_physics,
        sigma_scale,
        sigma_scale_h1,
        members,
    })
}

fn write_v2_bundle(v2: &NmrGnnV2Bundle, out: &mut Vec<u8>) -> Result<(), NmrGnnError> {
    v2.validate(false)?;
    out.push(u8::from(v2.shared_dual_head));
    write_v2_ensemble(&v2.c13, out)?;
    if !v2.shared_dual_head {
        write_v2_ensemble(v2.h1.as_ref().unwrap(), out)?;
    }
    Ok(())
}

fn read_v2_bundle(cursor: &mut ByteCursor<'_>) -> Result<NmrGnnV2Bundle, NmrGnnError> {
    let shared_byte = cursor.read_u8()?;
    let shared_dual_head = match shared_byte {
        0 => false,
        1 => true,
        other => {
            return Err(NmrGnnError::InvalidFormat(format!(
                "invalid V2 shared_dual_head flag byte {other}"
            )));
        }
    };
    let c13 = read_v2_ensemble(cursor)?;
    let h1 = if shared_dual_head {
        None
    } else {
        Some(read_v2_ensemble(cursor)?)
    };
    Ok(NmrGnnV2Bundle {
        shared_dual_head,
        c13,
        h1,
    })
}

/// Canonical 2D Bemis-Murcko ring-system + linker scaffold 64-bit FNV-1a hash (`None` if acyclic).
///
/// Works identically on V1 (`NODE_FEAT_DIM=44`, `EDGE_FEAT_DIM=14`), V2
/// (`NODE_FEAT_DIM_V2=92`, `EDGE_FEAT_DIM_V2=18`), and `T25.1` (`NODE_FEAT_DIM_V2_HBOND=108`)
/// [`NmrGraphFeatures`].
pub fn compute_murcko_scaffold_hash(features: &NmrGraphFeatures) -> Option<u64> {
    let n = features.num_atoms;
    if n == 0 || features.heavy_elements.len() != n {
        return None;
    }
    let node_dim = if features.x_node.len() == n * NODE_FEAT_DIM_V2_HBOND {
        NODE_FEAT_DIM_V2_HBOND
    } else if features.x_node.len() == n * NODE_FEAT_DIM_V2 {
        NODE_FEAT_DIM_V2
    } else if features.x_node.len() == n * NODE_FEAT_DIM {
        NODE_FEAT_DIM
    } else {
        return None;
    };
    let edge_dim = if features.num_edges == 0 {
        EDGE_FEAT_DIM
    } else if features.edge_attr.len() == features.num_edges * EDGE_FEAT_DIM_V2 {
        EDGE_FEAT_DIM_V2
    } else if features.edge_attr.len() == features.num_edges * EDGE_FEAT_DIM {
        EDGE_FEAT_DIM
    } else {
        return None;
    };

    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    for (ei, &[s, d]) in features.edge_index.iter().enumerate() {
        let e_row = &features.edge_attr[ei * edge_dim..(ei + 1) * edge_dim];
        let b_code = if e_row[3] > 0.5 {
            4u8
        } else if e_row[2] > 0.5 {
            3
        } else if e_row[1] > 0.5 {
            2
        } else {
            1
        };
        adj[s].push((d, b_code));
    }

    // Iteratively peel degree-1 terminal acyclic leaves.
    let mut active = vec![true; n];
    let mut deg: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let mut q: VecDeque<usize> = (0..n).filter(|&i| deg[i] <= 1).collect();
    while let Some(u) = q.pop_front() {
        if !active[u] {
            continue;
        }
        active[u] = false;
        for &(v, _) in &adj[u] {
            if active[v] {
                deg[v] = deg[v].saturating_sub(1);
                if deg[v] <= 1 {
                    q.push_back(v);
                }
            }
        }
    }

    let kept: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
    if kept.is_empty() {
        return None;
    }

    // Canonical 4-round Weisfeiler-Lehman node refinement on the pruned Murcko graph.
    let mut labels: Vec<String> = kept
        .iter()
        .map(|&i| {
            let x_row = &features.x_node[i * node_dim..(i + 1) * node_dim];
            let arom = u8::from(x_row[29] > 0.5);
            format!("{}:{}:{}", features.heavy_elements[i], deg[i], arom)
        })
        .collect();
    let mut local_idx = vec![usize::MAX; n];
    for (li, &orig) in kept.iter().enumerate() {
        local_idx[orig] = li;
    }

    for _ in 0..4 {
        let mut next = Vec::with_capacity(kept.len());
        for (li, &orig) in kept.iter().enumerate() {
            let mut nbs: Vec<String> = adj[orig]
                .iter()
                .filter_map(|&(nb, bcode)| {
                    let lnb = local_idx[nb];
                    (lnb != usize::MAX).then(|| format!("{bcode}:{}", labels[lnb]))
                })
                .collect();
            nbs.sort();
            next.push(format!("{}({})", labels[li], nbs.join(",")));
        }
        labels = next;
    }

    labels.sort();
    let canonical = labels.join("|");
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in canonical.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// Canonical 2D Bemis-Murcko ring-system + linker scaffold hash (`SCAFFOLD_<16-hex>` or `ACYCLIC`).
pub fn compute_murcko_scaffold_key(features: &NmrGraphFeatures) -> String {
    match compute_murcko_scaffold_hash(features) {
        Some(h) => format!("SCAFFOLD_{h:016x}"),
        None => "ACYCLIC".to_string(),
    }
}

/// Magic header for `FERRSCAF` v1 sorted unique `u64` Murcko training scaffold table.
pub const FERRIC_SCAFFOLD_MAGIC: &[u8; 8] = b"FERRSCAF";
pub const FERRIC_SCAFFOLD_VERSION: u32 = 1;

/// Sorted unique `u64` Bemis-Murcko training scaffold hashes for `O(log N)` novelty lookup.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrainScaffoldTable {
    hashes: Vec<u64>,
}

impl TrainScaffoldTable {
    /// Construct a validated table from arbitrary `u64` hashes (sorted and deduplicated).
    pub fn from_hashes(mut hashes: Vec<u64>) -> Self {
        hashes.sort_unstable();
        hashes.dedup();
        Self { hashes }
    }

    /// Number of unique cyclic scaffolds in the table.
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /// Returns `true` if the scaffold table is empty.
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// Returns `true` if `hash` is present in the sorted training scaffold set.
    pub fn contains(&self, hash: u64) -> bool {
        self.hashes.binary_search(&hash).is_ok()
    }

    /// Returns `true` if `scaffold_hash` represents a cyclic scaffold absent from training (`None` = acyclic -> seen).
    pub fn is_novel_hash(&self, scaffold_hash: Option<u64>) -> bool {
        scaffold_hash.is_some_and(|h| !self.contains(h))
    }

    /// Parse and validate a `FERRSCAF` v1 binary buffer (strictly ascending unique `u64` hashes).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[0..8] != FERRIC_SCAFFOLD_MAGIC {
            return Err("Invalid FERRSCAF scaffold table header".to_string());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FERRIC_SCAFFOLD_VERSION {
            return Err(format!("Unsupported FERRSCAF version {version}"));
        }
        let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let expected_len = count
            .checked_mul(8)
            .and_then(|n| n.checked_add(16))
            .ok_or_else(|| "FERRSCAF scaffold table length overflow".to_string())?;
        if bytes.len() != expected_len {
            return Err(format!(
                "FERRSCAF scaffold table length mismatch: expected {expected_len}, got {}",
                bytes.len()
            ));
        }
        let mut hashes = Vec::with_capacity(count);
        for chunk in bytes[16..].chunks_exact(8) {
            let h = u64::from_le_bytes(chunk.try_into().unwrap());
            if let Some(&prev) = hashes.last() {
                if h <= prev {
                    return Err(
                        "FERRSCAF scaffold hashes are not strictly ascending (duplicate or unsorted)"
                            .to_string(),
                    );
                }
            }
            hashes.push(h);
        }
        Ok(Self { hashes })
    }

    /// Serialize to `FERRSCAF` v1 binary format.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let count = u32::try_from(self.hashes.len())
            .map_err(|_| "FERRSCAF scaffold table exceeds u32::MAX entries".to_string())?;
        let mut out = Vec::with_capacity(16 + self.hashes.len() * 8);
        out.extend_from_slice(FERRIC_SCAFFOLD_MAGIC);
        out.extend_from_slice(&FERRIC_SCAFFOLD_VERSION.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        for &h in &self.hashes {
            out.extend_from_slice(&h.to_le_bytes());
        }
        Ok(out)
    }
}
