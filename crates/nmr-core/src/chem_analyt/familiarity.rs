//! Per-atom unfamiliar-chemistry (out-of-distribution) detection for `1H`, `13C`,
//! `19F`, `31P`, `11B`, and `29Si` chemical-shift predictions.
//!
//! Provenance (clean-room implementations of peer-reviewed methods):
//! - Bremser, W. (1978). *HOSE — A Novel Substructure Code*. Analytica Chimica Acta
//!   103(4), 355–365 (local sphere-1 / sphere-2 atom-environment support).
//! - Rogers, D., & Hahn, M. (2010). *Extended-Connectivity Fingerprints*. J. Chem. Inf.
//!   Model. 50(5), 742–754 (canonical iterative Morgan-style radius-1 and radius-2 hashing).
//! - Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). *Simple and Scalable
//!   Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS 30 (ensemble
//!   epistemic disagreement `sd_epistemic`).
//! - Lee, K., Lee, K., Lee, H., & Shin, J. (2018). *A Simple Unified Framework for
//!   Detecting Out-of-Distribution Samples and Adversarial Attacks*. NeurIPS 31
//!   (normalized distance / confidence-gated OOD framing).
//!
//! Design guarantees:
//! - Strictly **per-atom**: an unusual substituent on one side of a molecule never flags
//!   ordinary atoms elsewhere on the same molecule.
//! - **Zero hardcoded molecule rules**: relies solely on canonical bond-environment
//!   support counts (and optional epistemic spread thresholds) fitted on development data.
//! - **Never modifies predicted chemical shifts** (`shift_ppm` / `mu_ppm`); only widens
//!   uncertainty (`sd_ppm`) and produces plain-English warnings naming the atom and reason.
//! - Pure Rust, `wasm32`-clean, lazy-loaded via `OnceLock` + `register_familiarity_table_bytes`.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::heteronuclei_nmrexp::HeteroNucleus;
use super::nmr_predict::{
    iterative_tarjan_bridges, perceive_topological_env, NmrNucleus, TopologicalEnv,
};
use super::AnalytMol;

/// Binary magic header for compact familiarity support tables (`FAMV0001`).
pub const FAMILIARITY_MAGIC: &[u8; 8] = b"FAMV0001";
/// Current `FAMV0001` format version.
pub const FAMILIARITY_VERSION: u32 = 1;
/// Hard safety cap on serialized table size (1 MiB).
pub const MAX_FAMILIARITY_TABLE_BYTES: usize = 1024 * 1024;
/// Hard safety cap on entries per radius level per nucleus.
pub const MAX_ENTRIES_PER_LEVEL: usize = 200_000;
/// Bit flag indicating a nucleus has too little dev data to calibrate reliably.
pub const FAM_FLAG_INSUFFICIENT_DATA: u8 = 1 << 0;

/// Method selector recorded in `FAMV0001` header.
pub const FAM_METHOD_SUPPORT_ONLY: u32 = 1;
pub const FAM_METHOD_EPISTEMIC_ONLY: u32 = 2;
pub const FAM_METHOD_HYBRID: u32 = 3;

/// Nuclei covered by the per-atom familiarity check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FamiliarityNucleus {
    H1 = 0,
    C13 = 1,
    F19 = 2,
    P31 = 3,
    B11 = 4,
    Si29 = 5,
}

impl FamiliarityNucleus {
    pub const ALL: [FamiliarityNucleus; 6] = [
        Self::H1,
        Self::C13,
        Self::F19,
        Self::P31,
        Self::B11,
        Self::Si29,
    ];

    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::H1),
            1 => Some(Self::C13),
            2 => Some(Self::F19),
            3 => Some(Self::P31),
            4 => Some(Self::B11),
            5 => Some(Self::Si29),
            _ => None,
        }
    }

    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::H1 => "1H",
            Self::C13 => "13C",
            Self::F19 => "19F",
            Self::P31 => "31P",
            Self::B11 => "11B",
            Self::Si29 => "29Si",
        }
    }

    pub fn from_nmr_nucleus(n: NmrNucleus) -> Self {
        match n {
            NmrNucleus::H1 => Self::H1,
            NmrNucleus::C13 => Self::C13,
        }
    }

    pub fn from_hetero_nucleus(n: HeteroNucleus) -> Self {
        match n {
            HeteroNucleus::F19 => Self::F19,
            HeteroNucleus::P31 => Self::P31,
            HeteroNucleus::B11 => Self::B11,
            HeteroNucleus::Si29 => Self::Si29,
        }
    }

    pub fn default_max_sigma_ppm(self) -> f64 {
        match self {
            Self::H1 => 5.0,
            Self::C13 => 25.0,
            Self::F19 => 120.0,
            Self::P31 => 150.0,
            Self::B11 => 80.0,
            Self::Si29 => 100.0,
        }
    }
}

impl std::fmt::Display for FamiliarityNucleus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sorted `(u32 hash, u16 count)` lookup table for one radius level.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SupportLevelTable {
    pub hashes: Vec<u32>,
    pub counts: Vec<u16>,
}

impl SupportLevelTable {
    /// Construct from arbitrary `(hash, count)` pairs, sorting and summing duplicates (saturating at `u16::MAX`).
    pub fn from_pairs(mut pairs: Vec<(u32, u32)>) -> Self {
        pairs.sort_by_key(|&(h, _)| h);
        let mut hashes: Vec<u32> = Vec::with_capacity(pairs.len());
        let mut counts: Vec<u16> = Vec::with_capacity(pairs.len());
        for (h, c) in pairs {
            if c == 0 {
                continue;
            }
            if hashes.last() == Some(&h) {
                if let Some(last) = counts.last_mut() {
                    *last = last.saturating_add(c.min(u16::MAX as u32) as u16);
                }
            } else {
                hashes.push(h);
                counts.push(c.min(u16::MAX as u32) as u16);
            }
        }
        Self { hashes, counts }
    }

    #[inline]
    pub fn lookup(&self, hash: u32) -> u32 {
        match self.hashes.binary_search(&hash) {
            Ok(idx) => u32::from(self.counts[idx]),
            Err(_) => 0,
        }
    }

    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }
}

/// Per-nucleus familiarity thresholds and environment support tables.
#[derive(Debug, Clone, PartialEq)]
pub struct NucleusFamiliarityTable {
    pub nucleus: FamiliarityNucleus,
    pub insufficient_data: bool,
    pub min_support_r0: u16,
    pub min_support_r1: u16,
    pub min_support_r2: u16,
    pub unfamiliar_sigma_mult: f32,
    pub epistemic_ratio_thresh: f32,
    pub epistemic_abs_thresh: f32,
    pub max_sigma_ppm: f32,
    pub r0: SupportLevelTable,
    pub r1: SupportLevelTable,
    pub r2: SupportLevelTable,
}

impl NucleusFamiliarityTable {
    pub fn empty(nucleus: FamiliarityNucleus) -> Self {
        Self {
            nucleus,
            insufficient_data: true,
            min_support_r0: 1,
            min_support_r1: 1,
            min_support_r2: 0,
            unfamiliar_sigma_mult: 2.0,
            epistemic_ratio_thresh: 0.0,
            epistemic_abs_thresh: 0.0,
            max_sigma_ppm: nucleus.default_max_sigma_ppm() as f32,
            r0: SupportLevelTable::default(),
            r1: SupportLevelTable::default(),
            r2: SupportLevelTable::default(),
        }
    }
}

/// Complete multi-nucleus familiarity lookup table decoded from `FAMV0001`.
#[derive(Debug, Clone, PartialEq)]
pub struct FamiliarityTable {
    pub method_id: u32,
    pub nuclei: Vec<NucleusFamiliarityTable>,
}

impl FamiliarityTable {
    pub fn for_nucleus(&self, nucleus: FamiliarityNucleus) -> Option<&NucleusFamiliarityTable> {
        self.nuclei.iter().find(|t| t.nucleus == nucleus)
    }
}

/// Per-atom local environment hash tuple computed identically offline and at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AtomEnvHashes {
    /// Coarse immediate bond-pair signature (`el, charge, arom` + sorted `(mark, nb_el, nb_charge, nb_arom)`).
    pub r0: u32,
    /// Bremser/Morgan radius-1 neighborhood hash (Kekulé- & atom-order-invariant).
    pub r1: u32,
    /// Bremser/Morgan radius-2 neighborhood hash (Kekulé- & atom-order-invariant).
    pub r2: u32,
}

/// Per-atom familiarity assessment result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtomFamiliarity {
    pub nucleus: FamiliarityNucleus,
    pub mol_atom_idx: usize,
    pub is_familiar: bool,
    /// Continuous familiarity score in `[0.0, 1.0]` (`1.0` = well-supported, `0.0` = unseen).
    pub score: f64,
    pub support_r0: u32,
    pub support_r1: u32,
    pub support_r2: u32,
    /// Multiplier to apply to `sd_ppm` (`1.0` for familiar atoms, `> 1.0` for unfamiliar).
    pub sigma_multiplier: f64,
    /// Plain-English warning naming the atom and reason when unfamiliar (or when nucleus lacks calibration data).
    pub reason: Option<String>,
    /// True when the nucleus had too little development data to calibrate familiarity thresholds reliably.
    #[serde(default)]
    pub insufficient_data: bool,
}

/// Compact familiarity metadata attached optionally to individual predicted signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalFamiliarity {
    pub is_familiar: bool,
    pub score: f64,
    pub support_r1: u32,
    pub support_r2: u32,
    pub sigma_multiplier: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub insufficient_data: bool,
}

impl From<&AtomFamiliarity> for SignalFamiliarity {
    fn from(af: &AtomFamiliarity) -> Self {
        Self {
            is_familiar: af.is_familiar,
            score: af.score,
            support_r1: af.support_r1,
            support_r2: af.support_r2,
            sigma_multiplier: af.sigma_multiplier,
            reason: af.reason.clone(),
            insufficient_data: af.insufficient_data,
        }
    }
}

/// Stable 64-bit FNV-1a hash helper (platform-independent, deterministic).
#[inline]
fn fnv1a_64_init() -> u64 {
    0xcbf2_9ce4_8422_2325
}

#[inline]
fn fnv1a_64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fold64_to_32(h: u64) -> u32 {
    ((h ^ (h >> 32)) as u32).max(1)
}

#[inline]
fn clamp_charge(q: i8) -> i8 {
    q.clamp(-4, 4)
}

/// Compute ring-membership flags for all heavy atoms in `env` via Tarjan bridges.
pub(crate) fn env_in_ring_flags(env: &TopologicalEnv) -> Vec<bool> {
    let n = env.atoms.len();
    let bridges = iterative_tarjan_bridges(n, &env.bonds);
    let mut in_ring = vec![false; n];
    for (bi, b) in env.bonds.iter().enumerate() {
        if bi < bridges.len() && !bridges[bi] && b.a < n && b.b < n && b.a != b.b {
            in_ring[b.a] = true;
            in_ring[b.b] = true;
        }
    }
    in_ring
}

/// Coarse atom invariant hash (element, formal charge, aromaticity).
fn atom_r0_inv(env: &TopologicalEnv, idx: usize) -> u64 {
    let a = &env.atoms[idx];
    let mut h = fnv1a_64_init();
    h = fnv1a_64_update(h, a.element.as_bytes());
    h = fnv1a_64_update(h, &[0xff]);
    h = fnv1a_64_update(h, &[clamp_charge(a.formal_charge) as u8]);
    h = fnv1a_64_update(h, &[u8::from(env.aromatic[idx])]);
    h
}

/// Fine atom invariant hash (element, formal charge, H count, heavy degree,
/// Kekulé-invariant multiple-bond counts, aromaticity, and ring membership;
/// Rogers & Hahn 2010 connectivity invariant).
fn atom_r1_inv(env: &TopologicalEnv, idx: usize, in_ring: &[bool]) -> u64 {
    let a = &env.atoms[idx];
    let deg = env.edges[idx].len().min(12) as u8;
    let h_cnt = a.h_count.min(6);
    let mut n_dbl: u8 = 0;
    let mut n_trp: u8 = 0;
    let mut n_aro: u8 = 0;
    for e in &env.edges[idx] {
        match e.mark {
            "=" => n_dbl = n_dbl.saturating_add(1),
            "%" | "#" => n_trp = n_trp.saturating_add(1),
            "*" => n_aro = n_aro.saturating_add(1),
            _ => {}
        }
    }
    let mut h = fnv1a_64_init();
    h = fnv1a_64_update(h, a.element.as_bytes());
    h = fnv1a_64_update(h, &[0xfe]);
    h = fnv1a_64_update(
        h,
        &[
            clamp_charge(a.formal_charge) as u8,
            h_cnt,
            deg,
            n_dbl.min(6),
            n_trp.min(4),
            n_aro.min(6),
            u8::from(env.aromatic[idx]),
            u8::from(in_ring[idx]),
        ],
    );
    h
}

/// Compute canonical Kekulé- and atom-order-invariant `(r0, r1, r2)` environment hashes
/// for every heavy atom in `env`.
pub fn compute_env_hashes_all(env: &TopologicalEnv) -> Vec<AtomEnvHashes> {
    let n = env.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let in_ring = env_in_ring_flags(env);
    let r0_inv: Vec<u64> = (0..n).map(|i| atom_r0_inv(env, i)).collect();
    let r1_inv: Vec<u64> = (0..n).map(|i| atom_r1_inv(env, i, &in_ring)).collect();

    let mut r0_hashes = Vec::with_capacity(n);
    let mut r1_64 = Vec::with_capacity(n);
    let mut nbs: Vec<(u8, u64)> = Vec::with_capacity(8);

    for i in 0..n {
        // r0: coarse center + sorted (mark_byte, nb r0_inv)
        nbs.clear();
        for e in &env.edges[i] {
            let mb = e.mark.as_bytes().first().copied().unwrap_or(b'1');
            nbs.push((mb, r0_inv[e.to]));
        }
        nbs.sort_unstable();
        let mut h0 = fnv1a_64_update(r0_inv[i], &[0xf0]);
        for &(mb, nh) in &nbs {
            h0 = fnv1a_64_update(h0, &[mb]);
            h0 = fnv1a_64_update(h0, &nh.to_le_bytes());
        }
        r0_hashes.push(fold64_to_32(h0));

        // r1: fine center + sorted (mark_byte, nb r1_inv)
        nbs.clear();
        for e in &env.edges[i] {
            let mb = e.mark.as_bytes().first().copied().unwrap_or(b'1');
            nbs.push((mb, r1_inv[e.to]));
        }
        nbs.sort_unstable();
        let mut h1 = fnv1a_64_update(r1_inv[i], &[0xf1]);
        for &(mb, nh) in &nbs {
            h1 = fnv1a_64_update(h1, &[mb]);
            h1 = fnv1a_64_update(h1, &nh.to_le_bytes());
        }
        r1_64.push(h1);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        nbs.clear();
        for e in &env.edges[i] {
            let mb = e.mark.as_bytes().first().copied().unwrap_or(b'1');
            nbs.push((mb, r1_64[e.to]));
        }
        nbs.sort_unstable();
        let mut h2 = fnv1a_64_update(r1_64[i], &[0xf2]);
        for &(mb, nh) in &nbs {
            h2 = fnv1a_64_update(h2, &[mb]);
            h2 = fnv1a_64_update(h2, &nh.to_le_bytes());
        }
        out.push(AtomEnvHashes {
            r0: r0_hashes[i],
            r1: fold64_to_32(r1_64[i]),
            r2: fold64_to_32(h2),
        });
    }
    out
}

/// Compute canonical `(r0, r1, r2)` environment hashes for `mol_atom_idx` in `mol`.
/// If `mol_atom_idx` is an explicit hydrogen atom, uses its attached heavy atom.
pub fn compute_atom_env_hashes(mol: &AnalytMol, mol_atom_idx: usize) -> Option<AtomEnvHashes> {
    let env = perceive_topological_env(mol);
    let heavy_idx = resolve_heavy_idx(mol, &env, mol_atom_idx)?;
    compute_env_hashes_all(&env).get(heavy_idx).copied()
}

fn resolve_heavy_idx(mol: &AnalytMol, env: &TopologicalEnv, mol_atom_idx: usize) -> Option<usize> {
    if let Some(pos) = env.from_mol.iter().position(|&m| m == mol_atom_idx) {
        return Some(pos);
    }
    if mol_atom_idx >= mol.atoms.len() {
        return None;
    }
    // Explicit hydrogen: walk to its bonded heavy atom.
    for b in &mol.bonds {
        if let Some(nb) = b.other(mol_atom_idx) {
            if let Some(pos) = env.from_mol.iter().position(|&m| m == nb) {
                return Some(pos);
            }
        }
    }
    None
}

fn format_atom_token(env: &TopologicalEnv, idx: usize, include_h: bool) -> String {
    let a = &env.atoms[idx];
    let el = if env.aromatic[idx] && a.element == "C" {
        "c(arom)"
    } else if env.aromatic[idx] && a.element == "N" {
        "n(arom)"
    } else {
        a.element.as_str()
    };
    if a.formal_charge > 0 {
        let q = if a.formal_charge == 1 {
            "+".to_string()
        } else {
            format!("{}+", a.formal_charge)
        };
        format!("[{el}{q}]")
    } else if a.formal_charge < 0 {
        let q = if a.formal_charge == -1 {
            "-".to_string()
        } else {
            format!("{}-", -a.formal_charge)
        };
        format!("[{el}{q}]")
    } else if include_h && a.element == "C" && a.h_count > 0 && !env.aromatic[idx] {
        if a.h_count == 1 {
            "CH".to_string()
        } else {
            format!("CH{}", a.h_count)
        }
    } else {
        el.to_string()
    }
}

/// Produce a plain-English description of the immediate bonding environment of `heavy_idx`
/// (e.g., `"F bonded to [N+]"` or `"F bonded to S"` or `"F bonded to CH3"`).
pub fn describe_bond_environment(env: &TopologicalEnv, heavy_idx: usize) -> String {
    let center = format_atom_token(env, heavy_idx, false);
    if env.edges[heavy_idx].is_empty() {
        return format!("isolated {center}");
    }
    let mut parts: Vec<String> = env.edges[heavy_idx]
        .iter()
        .map(|e| {
            let tok = format_atom_token(env, e.to, true);
            match e.mark {
                "=" => format!("={tok}"),
                "%" | "#" => format!("≡{tok}"),
                "~" | "^" => format!("~{tok}"),
                _ => tok,
            }
        })
        .collect();
    parts.sort();
    if parts.len() > 4 {
        let extra = parts.len() - 4;
        parts.truncate(4);
        parts.push(format!("+{extra} more"));
    }
    format!("{center} bonded to {}", parts.join(", "))
}

// ============================================================================
// FAMV0001 Binary Codec & Integrity Check
// ============================================================================

fn checksum_64(data: &[u8]) -> u64 {
    fnv1a_64_update(fnv1a_64_init(), data)
}

fn encode_support_level(out: &mut Vec<u8>, tbl: &SupportLevelTable) -> Result<(), String> {
    if tbl.hashes.len() != tbl.counts.len() {
        return Err("support table hash/count length mismatch".to_string());
    }
    if tbl.hashes.len() > MAX_ENTRIES_PER_LEVEL {
        return Err(format!(
            "support table has {} entries (max {})",
            tbl.hashes.len(),
            MAX_ENTRIES_PER_LEVEL
        ));
    }
    for w in tbl.hashes.windows(2) {
        if w[0] >= w[1] {
            return Err("support table hashes must be strictly ascending".to_string());
        }
    }
    for &h in &tbl.hashes {
        out.extend_from_slice(&h.to_le_bytes());
    }
    for &c in &tbl.counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    Ok(())
}

/// Encode a [`FamiliarityTable`] into the compact `FAMV0001` binary format with an 8-byte checksum.
pub fn encode_familiarity_table(table: &FamiliarityTable) -> Result<Vec<u8>, String> {
    if table.nuclei.len() > 16 {
        return Err(format!(
            "too many nuclei in familiarity table ({} > 16)",
            table.nuclei.len()
        ));
    }
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(FAMILIARITY_MAGIC);
    out.extend_from_slice(&FAMILIARITY_VERSION.to_le_bytes());
    out.extend_from_slice(&table.method_id.to_le_bytes());
    out.extend_from_slice(&(table.nuclei.len() as u32).to_le_bytes());

    for nt in &table.nuclei {
        if !nt.unfamiliar_sigma_mult.is_finite() || nt.unfamiliar_sigma_mult < 1.0 {
            return Err(format!(
                "{}: invalid unfamiliar_sigma_mult {}",
                nt.nucleus, nt.unfamiliar_sigma_mult
            ));
        }
        if !nt.max_sigma_ppm.is_finite() || nt.max_sigma_ppm <= 0.0 {
            return Err(format!(
                "{}: invalid max_sigma_ppm {}",
                nt.nucleus, nt.max_sigma_ppm
            ));
        }
        if !nt.epistemic_ratio_thresh.is_finite() || nt.epistemic_ratio_thresh < 0.0 {
            return Err(format!(
                "{}: invalid epistemic_ratio_thresh {}",
                nt.nucleus, nt.epistemic_ratio_thresh
            ));
        }
        if !nt.epistemic_abs_thresh.is_finite() || nt.epistemic_abs_thresh < 0.0 {
            return Err(format!(
                "{}: invalid epistemic_abs_thresh {}",
                nt.nucleus, nt.epistemic_abs_thresh
            ));
        }
        let flags = if nt.insufficient_data {
            FAM_FLAG_INSUFFICIENT_DATA
        } else {
            0
        };
        out.push(nt.nucleus.id());
        out.push(flags);
        out.extend_from_slice(&nt.min_support_r0.to_le_bytes());
        out.extend_from_slice(&nt.min_support_r1.to_le_bytes());
        out.extend_from_slice(&nt.min_support_r2.to_le_bytes());
        out.extend_from_slice(&nt.unfamiliar_sigma_mult.to_le_bytes());
        out.extend_from_slice(&nt.epistemic_ratio_thresh.to_le_bytes());
        out.extend_from_slice(&nt.epistemic_abs_thresh.to_le_bytes());
        out.extend_from_slice(&nt.max_sigma_ppm.to_le_bytes());
        out.extend_from_slice(&(nt.r0.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nt.r1.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nt.r2.len() as u32).to_le_bytes());
        encode_support_level(&mut out, &nt.r0)?;
        encode_support_level(&mut out, &nt.r1)?;
        encode_support_level(&mut out, &nt.r2)?;
    }

    let csum = checksum_64(&out);
    out.extend_from_slice(&csum.to_le_bytes());
    if out.len() > MAX_FAMILIARITY_TABLE_BYTES {
        return Err(format!(
            "encoded familiarity table exceeds size cap ({} > {} bytes)",
            out.len(),
            MAX_FAMILIARITY_TABLE_BYTES
        ));
    }
    Ok(out)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "FAMV0001 offset overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "FAMV0001 truncated: need {n} bytes at {}, only {} available",
                self.pos,
                self.bytes.len().saturating_sub(self.pos)
            ));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

fn decode_support_level(cur: &mut Cursor<'_>, n: usize) -> Result<SupportLevelTable, String> {
    if n > MAX_ENTRIES_PER_LEVEL {
        return Err(format!(
            "FAMV0001 support level count {n} exceeds limit {MAX_ENTRIES_PER_LEVEL}"
        ));
    }
    let h_bytes = cur.take(n.checked_mul(4).ok_or("size overflow")?)?;
    let c_bytes = cur.take(n.checked_mul(2).ok_or("size overflow")?)?;
    let mut hashes = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let mut prev: Option<u32> = None;
    for i in 0..n {
        let hb = &h_bytes[i * 4..i * 4 + 4];
        let h = u32::from_le_bytes([hb[0], hb[1], hb[2], hb[3]]);
        if let Some(p) = prev {
            if h <= p {
                return Err(format!(
                    "FAMV0001 hashes not strictly ascending ({p} >= {h})"
                ));
            }
        }
        prev = Some(h);
        hashes.push(h);

        let cb = &c_bytes[i * 2..i * 2 + 2];
        counts.push(u16::from_le_bytes([cb[0], cb[1]]));
    }
    Ok(SupportLevelTable { hashes, counts })
}

/// Strictly decode and integrity-verify a `FAMV0001` familiarity table.
pub fn decode_familiarity_table(bytes: &[u8]) -> Result<FamiliarityTable, String> {
    if bytes.len() > MAX_FAMILIARITY_TABLE_BYTES {
        return Err(format!(
            "FAMV0001 exceeds max size ({} > {} bytes)",
            bytes.len(),
            MAX_FAMILIARITY_TABLE_BYTES
        ));
    }
    if bytes.len() < 28 {
        return Err("FAMV0001 too short".to_string());
    }
    let payload_len = bytes.len() - 8;
    let payload = &bytes[..payload_len];
    let expected_csum = u64::from_le_bytes(
        bytes[payload_len..]
            .try_into()
            .map_err(|_| "checksum slice error")?,
    );
    let actual_csum = checksum_64(payload);
    if actual_csum != expected_csum {
        return Err(format!(
            "FAMV0001 checksum mismatch (got {actual_csum:#018x}, expected {expected_csum:#018x})"
        ));
    }

    let mut cur = Cursor {
        bytes: payload,
        pos: 0,
    };
    let magic = cur.take(8)?;
    if magic != FAMILIARITY_MAGIC {
        return Err("FAMV0001 invalid magic header".to_string());
    }
    let version = cur.read_u32()?;
    if version != FAMILIARITY_VERSION {
        return Err(format!("FAMV0001 unsupported version {version}"));
    }
    let method_id = cur.read_u32()?;
    let n_nuclei = cur.read_u32()? as usize;
    if n_nuclei > 16 {
        return Err(format!("FAMV0001 invalid nucleus count {n_nuclei}"));
    }

    let mut nuclei = Vec::with_capacity(n_nuclei);
    for _ in 0..n_nuclei {
        let nuc_id = cur.read_u8()?;
        let nucleus = FamiliarityNucleus::from_id(nuc_id)
            .ok_or_else(|| format!("FAMV0001 unknown nucleus id {nuc_id}"))?;
        let flags = cur.read_u8()?;
        let min_support_r0 = cur.read_u16()?;
        let min_support_r1 = cur.read_u16()?;
        let min_support_r2 = cur.read_u16()?;
        let unfamiliar_sigma_mult = cur.read_f32()?;
        let epistemic_ratio_thresh = cur.read_f32()?;
        let epistemic_abs_thresh = cur.read_f32()?;
        let max_sigma_ppm = cur.read_f32()?;
        if !unfamiliar_sigma_mult.is_finite() || unfamiliar_sigma_mult < 1.0 {
            return Err(format!(
                "FAMV0001 {nucleus}: invalid unfamiliar_sigma_mult {unfamiliar_sigma_mult}"
            ));
        }
        if !max_sigma_ppm.is_finite() || max_sigma_ppm <= 0.0 {
            return Err(format!(
                "FAMV0001 {nucleus}: invalid max_sigma_ppm {max_sigma_ppm}"
            ));
        }
        if !epistemic_ratio_thresh.is_finite() || epistemic_ratio_thresh < 0.0 {
            return Err(format!(
                "FAMV0001 {nucleus}: invalid epistemic_ratio_thresh {epistemic_ratio_thresh}"
            ));
        }
        if !epistemic_abs_thresh.is_finite() || epistemic_abs_thresh < 0.0 {
            return Err(format!(
                "FAMV0001 {nucleus}: invalid epistemic_abs_thresh {epistemic_abs_thresh}"
            ));
        }
        let n_r0 = cur.read_u32()? as usize;
        let n_r1 = cur.read_u32()? as usize;
        let n_r2 = cur.read_u32()? as usize;
        let r0 = decode_support_level(&mut cur, n_r0)?;
        let r1 = decode_support_level(&mut cur, n_r1)?;
        let r2 = decode_support_level(&mut cur, n_r2)?;
        nuclei.push(NucleusFamiliarityTable {
            nucleus,
            insufficient_data: (flags & FAM_FLAG_INSUFFICIENT_DATA) != 0,
            min_support_r0,
            min_support_r1,
            min_support_r2,
            unfamiliar_sigma_mult,
            epistemic_ratio_thresh,
            epistemic_abs_thresh,
            max_sigma_ppm,
            r0,
            r1,
            r2,
        });
    }

    if cur.pos != cur.bytes.len() {
        return Err(format!(
            "FAMV0001 trailing bytes: {} unexpected bytes after payload",
            cur.bytes.len() - cur.pos
        ));
    }

    Ok(FamiliarityTable { method_id, nuclei })
}

// ============================================================================
// Lazy Registration & Embedded Table Access
// ============================================================================

#[cfg(feature = "embedded-models")]
const EMBEDDED_FAMILIARITY_V1: &[u8] = include_bytes!("../../data/nmr_familiarity_v1.bin");

static FAMILIARITY_V1_CACHE: OnceLock<FamiliarityTable> = OnceLock::new();

/// Parse-first validation and runtime registration of a `FAMV0001` familiarity table.
/// Corrupt bytes never poison the cache.
pub fn register_familiarity_table_bytes(bytes: &[u8]) -> Result<(), String> {
    let tbl = decode_familiarity_table(bytes)?;
    let _ = FAMILIARITY_V1_CACHE.set(tbl);
    Ok(())
}

/// Returns `true` once a familiarity table is decoded and cached in memory.
pub fn is_familiarity_table_loaded() -> bool {
    FAMILIARITY_V1_CACHE.get().is_some()
}

/// Byte length of the embedded familiarity table (`0` when built without `embedded-models`).
pub fn embedded_familiarity_table_bytes_len() -> usize {
    #[cfg(feature = "embedded-models")]
    {
        EMBEDDED_FAMILIARITY_V1.len()
    }
    #[cfg(not(feature = "embedded-models"))]
    {
        0
    }
}

/// Lazily decode and return the embedded (or runtime-registered) familiarity table.
pub fn try_embedded_familiarity_table() -> Result<&'static FamiliarityTable, String> {
    if let Some(tbl) = FAMILIARITY_V1_CACHE.get() {
        return Ok(tbl);
    }
    #[cfg(feature = "embedded-models")]
    {
        let tbl = decode_familiarity_table(EMBEDDED_FAMILIARITY_V1)?;
        let _ = FAMILIARITY_V1_CACHE.set(tbl);
        FAMILIARITY_V1_CACHE
            .get()
            .ok_or_else(|| "failed to cache embedded familiarity table".to_string())
    }
    #[cfg(not(feature = "embedded-models"))]
    {
        Err("familiarity table is not yet loaded (lazy-load build)".to_string())
    }
}

pub fn embedded_familiarity_table() -> Option<&'static FamiliarityTable> {
    try_embedded_familiarity_table().ok()
}

// ============================================================================
// Per-Atom & Per-Molecule Familiarity Assessment
// ============================================================================

/// Compute continuous familiarity score in `[0.0, 1.0]` from local support counts.
fn support_to_score(r0: u32, r1: u32, r2: u32) -> f64 {
    if r0 == 0 {
        return 0.0;
    }
    let s0 = ((r0 as f64 + 1.0).ln() / (50.0f64).ln()).clamp(0.0, 1.0);
    let s1 = ((r1 as f64 + 1.0).ln() / (25.0f64).ln()).clamp(0.0, 1.0);
    let s2 = ((r2 as f64 + 1.0).ln() / (10.0f64).ln()).clamp(0.0, 1.0);
    (0.25 * s0 + 0.50 * s1 + 0.25 * s2).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn assess_env_atom_with_table(
    env: &TopologicalEnv,
    hashes: &[AtomEnvHashes],
    heavy_idx: usize,
    mol_atom_idx: usize,
    nucleus: FamiliarityNucleus,
    table: &NucleusFamiliarityTable,
    epistemic_sd: Option<f64>,
    aleatoric_sd: Option<f64>,
) -> AtomFamiliarity {
    let h = hashes[heavy_idx];
    let support_r0 = table.r0.lookup(h.r0);
    let support_r1 = table.r1.lookup(h.r1);
    let support_r2 = table.r2.lookup(h.r2);
    let min_r0 = u32::from(table.min_support_r0);
    let min_r1 = u32::from(table.min_support_r1);
    let min_r2 = u32::from(table.min_support_r2);
    let support_enabled = min_r0 > 0 || min_r1 > 0 || min_r2 > 0;
    let score = if support_enabled {
        support_to_score(support_r0, support_r1, support_r2)
    } else {
        1.0
    };

    let mut unfamiliar_reasons: Vec<String> = Vec::new();
    let desc = describe_bond_environment(env, heavy_idx);

    if support_enabled {
        if support_r0 < min_r0 {
            unfamiliar_reasons.push(format!(
                "{desc} ({support_r0} training examples for bond environment, need >= {min_r0})"
            ));
        } else if support_r1 < min_r1 {
            unfamiliar_reasons.push(format!(
                "{desc} ({support_r1} training examples at radius 1, need >= {min_r1})"
            ));
        } else if min_r2 > 0 && support_r2 < min_r2 {
            unfamiliar_reasons.push(format!(
                "{desc} ({support_r2} training examples at radius 2, need >= {min_r2})"
            ));
        }
    }

    // Optional ensemble epistemic disagreement gate (Lakshminarayanan et al. 2017).
    if let Some(ep) = epistemic_sd.filter(|v| v.is_finite() && *v >= 0.0) {
        let abs_t = f64::from(table.epistemic_abs_thresh);
        let ratio_t = f64::from(table.epistemic_ratio_thresh);
        if abs_t > 0.0 && ep > abs_t {
            unfamiliar_reasons.push(format!(
                "{desc} (high ensemble disagreement ±{ep:.2} ppm > {abs_t:.2} ppm)"
            ));
        } else if ratio_t > 0.0 {
            if let Some(al) = aleatoric_sd.filter(|v| v.is_finite() && *v > 1e-3) {
                let ratio = ep / al;
                if ratio > ratio_t {
                    unfamiliar_reasons.push(format!(
                        "{desc} (ensemble disagreement ratio {ratio:.2} > {ratio_t:.2})"
                    ));
                }
            }
        }
    }

    let is_familiar = unfamiliar_reasons.is_empty();
    let (sigma_multiplier, reason) = if table.insufficient_data {
        let msg = if unfamiliar_reasons.is_empty() {
            format!("{nucleus} dataset too small for reliable calibration")
        } else {
            format!(
                "{nucleus} dataset too small for reliable calibration; {}",
                unfamiliar_reasons.join("; ")
            )
        };
        let mult = if !is_familiar {
            f64::from(table.unfamiliar_sigma_mult)
        } else {
            1.0
        };
        (mult, Some(msg))
    } else if !is_familiar {
        (
            f64::from(table.unfamiliar_sigma_mult),
            Some(unfamiliar_reasons.join("; ")),
        )
    } else {
        (1.0, None)
    };

    AtomFamiliarity {
        nucleus,
        mol_atom_idx,
        is_familiar,
        score,
        support_r0,
        support_r1,
        support_r2,
        sigma_multiplier,
        reason,
        insufficient_data: table.insufficient_data,
    }
}

/// Assess familiarity for a single atom using an explicit [`FamiliarityTable`].
pub fn assess_atom_familiarity_with_table(
    mol: &AnalytMol,
    mol_atom_idx: usize,
    nucleus: FamiliarityNucleus,
    table: &FamiliarityTable,
    epistemic_sd: Option<f64>,
    aleatoric_sd: Option<f64>,
) -> Option<AtomFamiliarity> {
    let nt = table.for_nucleus(nucleus)?;
    let env = perceive_topological_env(mol);
    let heavy_idx = resolve_heavy_idx(mol, &env, mol_atom_idx)?;
    let hashes = compute_env_hashes_all(&env);
    Some(assess_env_atom_with_table(
        &env,
        &hashes,
        heavy_idx,
        mol_atom_idx,
        nucleus,
        nt,
        epistemic_sd,
        aleatoric_sd,
    ))
}

/// Assess familiarity for a single atom using the embedded (or registered) familiarity table.
/// Returns `None` if no familiarity table is loaded or the atom index is invalid.
pub fn assess_atom_familiarity(
    mol: &AnalytMol,
    mol_atom_idx: usize,
    nucleus: FamiliarityNucleus,
    epistemic_sd: Option<f64>,
) -> Option<AtomFamiliarity> {
    let table = embedded_familiarity_table()?;
    assess_atom_familiarity_with_table(mol, mol_atom_idx, nucleus, table, epistemic_sd, None)
}

/// Assess familiarity for all relevant heavy atoms of `mol` for `nucleus` using an explicit table.
pub fn assess_molecule_familiarity_with_table(
    mol: &AnalytMol,
    nucleus: FamiliarityNucleus,
    table: &FamiliarityTable,
) -> Vec<AtomFamiliarity> {
    let Some(nt) = table.for_nucleus(nucleus) else {
        return Vec::new();
    };
    let env = perceive_topological_env(mol);
    let hashes = compute_env_hashes_all(&env);
    let mut out = Vec::new();
    for (hi, a) in env.atoms.iter().enumerate() {
        let include = match nucleus {
            FamiliarityNucleus::C13 => a.element == "C",
            FamiliarityNucleus::H1 => a.h_count > 0,
            FamiliarityNucleus::F19 => a.element == "F",
            FamiliarityNucleus::P31 => a.element == "P",
            FamiliarityNucleus::B11 => a.element == "B",
            FamiliarityNucleus::Si29 => a.element == "Si",
        };
        if include {
            out.push(assess_env_atom_with_table(
                &env,
                &hashes,
                hi,
                env.from_mol[hi],
                nucleus,
                nt,
                None,
                None,
            ));
        }
    }
    out
}

/// Assess familiarity for all relevant heavy atoms of `mol` for `nucleus` using the embedded table.
pub fn assess_molecule_familiarity(
    mol: &AnalytMol,
    nucleus: FamiliarityNucleus,
) -> Vec<AtomFamiliarity> {
    let Some(table) = embedded_familiarity_table() else {
        return Vec::new();
    };
    assess_molecule_familiarity_with_table(mol, nucleus, table)
}

/// Widen `sd_ppm` using a familiarity assessment while respecting the nucleus safety cap.
/// Never alters `shift_ppm`.
#[inline]
pub fn widen_sd_ppm(sd_ppm: f64, fam: &AtomFamiliarity, max_sigma_ppm: f64) -> f64 {
    if fam.is_familiar || !sd_ppm.is_finite() || sd_ppm <= 0.0 {
        return sd_ppm;
    }
    let mult = fam.sigma_multiplier.max(1.0);
    (sd_ppm * mult).min(max_sigma_ppm.max(sd_ppm))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "embedded-models")]
    use crate::chem_analyt::heteronuclei_nmrexp::{
        assess_hetero_calibration, assess_hetero_calibration_with_warning,
        embedded_hetero_gnn_bundle, predict_heteronucleus_shifts_with_mode, HeteroNucleus,
        HeteroPredictorMode,
    };
    #[cfg(feature = "embedded-models")]
    use crate::chem_analyt::nmr_gnn::try_extract_nmr_graph_features_t25_1;
    #[cfg(feature = "embedded-models")]
    use crate::chem_analyt::nmr_predict::{
        predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPredictorMode,
    };

    #[test]
    fn famv0001_roundtrip_and_corrupt_rejection() {
        let mut nt = NucleusFamiliarityTable::empty(FamiliarityNucleus::F19);
        nt.insufficient_data = false;
        nt.min_support_r0 = 1;
        nt.min_support_r1 = 5;
        nt.min_support_r2 = 1;
        nt.unfamiliar_sigma_mult = 2.5;
        nt.r0 = SupportLevelTable::from_pairs(vec![(42, 100), (7, 3), (42, 50)]);
        nt.r1 = SupportLevelTable::from_pairs(vec![(11, 20)]);
        nt.r2 = SupportLevelTable::from_pairs(vec![(99, 5)]);

        let tbl = FamiliarityTable {
            method_id: FAM_METHOD_SUPPORT_ONLY,
            nuclei: vec![nt],
        };
        let bytes = encode_familiarity_table(&tbl).expect("encode valid table");
        let dec = decode_familiarity_table(&bytes).expect("decode valid table");
        assert_eq!(dec.nuclei[0].r0.lookup(42), 150);
        assert_eq!(dec.nuclei[0].r0.lookup(7), 3);
        assert_eq!(dec.nuclei[0].r0.lookup(999), 0);

        // Corrupt checksum rejected.
        let mut bad_csum = bytes.clone();
        bad_csum[0] ^= 0xff;
        assert!(decode_familiarity_table(&bad_csum).is_err());

        // Truncated rejected.
        assert!(decode_familiarity_table(&bytes[..10]).is_err());

        // Trailing garbage rejected.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_familiarity_table(&trailing).is_err());

        // Runtime register rejects garbage without panicking/poisoning.
        assert!(register_familiarity_table_bytes(b"BAD!").is_err());
    }

    #[test]
    fn kekule_and_atom_order_invariance() {
        let m1 = AnalytMol::from_smiles("Fc1ccccc1").expect("arom");
        let m2 = AnalytMol::from_smiles("FC1=CC=CC=C1").expect("kekule1");
        let m3 = AnalytMol::from_smiles("C1=CC=C(F)C=C1").expect("reordered");
        let f3 = m3.atoms.iter().position(|a| a.element == "F").unwrap();
        let h1 = compute_atom_env_hashes(&m1, 0).unwrap();
        let h2 = compute_atom_env_hashes(&m2, 0).unwrap();
        let h3 = compute_atom_env_hashes(&m3, f3).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1, h3);
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn embedded_table_size_and_insufficient_data_flag() {
        let sz = embedded_familiarity_table_bytes_len();
        assert!(sz > 0 && sz <= 300 * 1024, "table size {sz} out of budget");
        let tbl = try_embedded_familiarity_table().expect("decode embedded table");
        assert_eq!(tbl.nuclei.len(), 4);
        assert!(
            tbl.for_nucleus(FamiliarityNucleus::H1).is_none(),
            "1H must be disabled in shipped table"
        );
        assert!(
            tbl.for_nucleus(FamiliarityNucleus::C13).is_none(),
            "13C must be disabled in shipped table"
        );
        let f19 = tbl.for_nucleus(FamiliarityNucleus::F19).expect("19F entry");
        assert!(!f19.insufficient_data);
        assert!(f19.min_support_r1 >= 1 && f19.unfamiliar_sigma_mult > 1.0);
        let p31 = tbl.for_nucleus(FamiliarityNucleus::P31).expect("31P entry");
        assert!(!p31.insufficient_data);
        assert_eq!(p31.min_support_r1, 0);
        assert!(p31.epistemic_abs_thresh > 0.0 && p31.unfamiliar_sigma_mult > 1.0);
        let b11 = tbl.for_nucleus(FamiliarityNucleus::B11).expect("11B entry");
        assert!(!b11.insufficient_data);
        assert_eq!(b11.unfamiliar_sigma_mult, 1.0);
        let si = tbl
            .for_nucleus(FamiliarityNucleus::Si29)
            .expect("29Si entry");
        assert!(
            si.insufficient_data,
            "29Si must be honestly flagged insufficient_data"
        );
        assert_eq!(
            si.unfamiliar_sigma_mult, 1.0,
            "29Si must not widen sd_ppm when raw 2-sigma coverage >= 95%"
        );
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn tms_29si_leads_with_insufficient_data_notice() {
        let tms = AnalytMol::from_smiles("C[Si](C)(C)C").expect("parse TMS");
        let preds = predict_heteronucleus_shifts_with_mode(
            &tms,
            HeteroNucleus::Si29,
            Some("CDCl3"),
            HeteroPredictorMode::Gnn,
        )
        .expect("predict 29Si");
        assert!(!preds.is_empty());
        let fam = preds[0].familiarity.as_ref().expect("29Si familiarity");
        assert!(fam.insufficient_data);
        assert_eq!(fam.sigma_multiplier, 1.0);
        let reason = fam.reason.as_deref().expect("29Si reason");
        assert!(
            reason.starts_with("29Si dataset too small for reliable calibration"),
            "TMS 29Si reason should lead with dataset-size notice, got '{reason}'"
        );
        assert!(
            !reason.contains("0 training examples"),
            "TMS 29Si reason must not lead with confusing 0-count message, got '{reason}'"
        );
        let (is_cal, warn) = assess_hetero_calibration_with_warning(&tms, &preds, true);
        assert!(!is_cal);
        assert!(
            warn.starts_with("29Si dataset too small for reliable calibration"),
            "TMS 29Si calibration warning should lead with dataset-size notice, got '{warn}'"
        );
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn regression_ch3f_selectfluor_dast_flagged_without_changing_shift() {
        let bundle = embedded_hetero_gnn_bundle(HeteroNucleus::F19).expect("19F bundle");
        let cases = [
            ("CH3F", "CF", "CH3"),
            ("Selectfluor", "F[N+]12CC[N+](CC1)(CC2)CCl", "[N+]"),
            ("DAST", "CCN(CC)S(F)(F)F", "S"),
        ];
        for (name, smi, expected_token) in cases {
            let mol = AnalytMol::from_smiles(smi).expect("parse regression SMILES");
            let feat = try_extract_nmr_graph_features_t25_1(&mol, Some("CDCl3")).unwrap();
            let raw = bundle.forward_all_heavy_atoms(&feat, true, false).unwrap();

            let preds = predict_heteronucleus_shifts_with_mode(
                &mol,
                HeteroNucleus::F19,
                Some("CDCl3"),
                HeteroPredictorMode::Gnn,
            )
            .expect("predict 19F");
            assert!(!preds.is_empty(), "{name}: empty predictions");

            for p in &preds {
                let atom_idx = p.atom_indices[0];
                let raw_atom = raw
                    .iter()
                    .find(|a| a.mol_atom_idx == atom_idx)
                    .expect("matching raw atom");
                // Predicted shift MUST be completely unchanged.
                assert_eq!(
                    p.shift_ppm, raw_atom.mu_ppm,
                    "{name}: shift_ppm must never be modified by familiarity check"
                );
                // Uncertainty MUST be strictly widened.
                assert!(
                    p.sigma_ppm > raw_atom.sd_ppm,
                    "{name}: expected widened sigma > {}, got {}",
                    raw_atom.sd_ppm,
                    p.sigma_ppm
                );
                let fam = p.familiarity.as_ref().expect("familiarity metadata");
                assert!(
                    !fam.is_familiar,
                    "{name}: F atom must be flagged unfamiliar"
                );
                let reason = fam.reason.as_deref().expect("plain-English reason");
                assert!(
                    reason.contains(expected_token),
                    "{name}: expected reason mentioning '{expected_token}', got '{reason}'"
                );
            }

            let (is_cal, lbl) = assess_hetero_calibration(&mol, &preds, true);
            assert!(!is_cal, "{name}: must NOT be labeled calibrated");
            assert!(
                lbl.to_ascii_lowercase().contains("unfamiliar"),
                "{name}: label should warn about unfamiliar chemistry, got '{lbl}'"
            );
            let (is_cal_w, warn_msg) = assess_hetero_calibration_with_warning(&mol, &preds, true);
            assert!(!is_cal_w);
            assert!(
                warn_msg.contains(expected_token),
                "{name}: rich warning should name '{expected_token}', got '{warn_msg}'"
            );
        }
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn ordinary_druglike_atoms_stay_familiar() {
        for smi in [
            "Fc1ccccc1",
            "FC(F)(F)c1ccccc1",
            "O=S(=O)(F)c1ccccc1",
            "FS(F)(F)(F)(F)c1ccccc1",
        ] {
            let mol = AnalytMol::from_smiles(smi).expect("parse SMILES");
            let preds = predict_heteronucleus_shifts_with_mode(
                &mol,
                HeteroNucleus::F19,
                Some("CDCl3"),
                HeteroPredictorMode::Gnn,
            )
            .expect("predict 19F");
            assert!(!preds.is_empty());
            for p in &preds {
                let fam = p.familiarity.as_ref().expect("familiarity present");
                assert!(
                    fam.is_familiar,
                    "{smi}: ordinary F should stay familiar, got {:?}",
                    fam.reason
                );
                assert_eq!(fam.sigma_multiplier, 1.0);
            }
        }

        // 1H/13C familiarity widening is disabled in nmr_predict.rs (dev_unseen_v2 AUROC <= 0.50).
        let tol = AnalytMol::from_smiles("Cc1ccccc1").unwrap();
        let opts = NmrPredictOptions {
            mode: NmrPredictorMode::Ensemble,
            custom_hose: None,
            custom_gnn: None,
        };
        for nuc in [NmrNucleus::C13, NmrNucleus::H1] {
            let pred = predict_nmr_with_options(&tol, nuc, Some("CDCl3"), &opts);
            assert!(
                pred.uncertainty_warning.is_none(),
                "toluene ({nuc:?}) should have no warning: {:?}",
                pred.uncertainty_warning
            );
            for s in &pred.signals {
                assert!(
                    s.familiarity.is_none(),
                    "1H/13C familiarity must be disabled (None)"
                );
            }
        }
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn mixed_molecule_flags_only_unusual_atom() {
        // Molecule bearing BOTH an unfamiliar N-F group and an ordinary phenyl ring.
        let mol = AnalytMol::from_smiles("F[N+]1(CC1)c1ccccc1").expect("parse mixed mol");
        let f_preds = predict_heteronucleus_shifts_with_mode(
            &mol,
            HeteroNucleus::F19,
            Some("CDCl3"),
            HeteroPredictorMode::Gnn,
        )
        .expect("predict 19F");
        assert!(!f_preds.is_empty());
        assert!(
            !f_preds[0].familiarity.as_ref().unwrap().is_familiar,
            "N-F fluorine must be flagged unfamiliar"
        );

        // 1H/13C familiarity is disabled, so phenyl C and H are never flagged.
        assert!(assess_molecule_familiarity(&mol, FamiliarityNucleus::C13).is_empty());
        assert!(assess_molecule_familiarity(&mol, FamiliarityNucleus::H1).is_empty());
    }

    #[cfg(feature = "embedded-models")]
    #[test]
    fn exotic_19f_unfamiliar_and_common_1h_13c_never_flagged() {
        let opts = NmrPredictOptions {
            mode: NmrPredictorMode::Ensemble,
            custom_hose: None,
            custom_gnn: None,
        };
        for (name, smi) in [
            ("ethanol", "CCO"),
            ("methanol", "CO"),
            ("alanine", "CC(N)C(=O)O"),
            ("toluene", "Cc1ccccc1"),
            ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"),
            ("omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
        ] {
            let mol = AnalytMol::from_smiles(smi).expect("parse common molecule");
            for nuc in [NmrNucleus::C13, NmrNucleus::H1] {
                let pred = predict_nmr_with_options(&mol, nuc, Some("CDCl3"), &opts);
                assert!(
                    pred.uncertainty_warning.is_none(),
                    "{name} ({nuc:?}) must not be falsely flagged"
                );
            }
        }
        for (name, smi) in [
            ("CH3F", "CF"),
            ("DAST", "CCN(CC)S(F)(F)F"),
            ("Selectfluor", "F[N+]12CC[N+](CC1)(CC2)CCl"),
        ] {
            let mol = AnalytMol::from_smiles(smi).expect("parse exotic 19F molecule");
            let res = assess_molecule_familiarity(&mol, FamiliarityNucleus::F19);
            assert!(!res.is_empty(), "{name} 19F familiarity list non-empty");
            assert!(
                res.iter().all(|af| !af.is_familiar),
                "{name} 19F must remain flagged unfamiliar, got: {res:?}"
            );
        }
    }
}
