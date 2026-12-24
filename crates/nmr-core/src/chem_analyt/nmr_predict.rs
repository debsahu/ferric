//! Clean-room 1H and 13C NMR chemical shift predictor, HOSE code engine,
//! `ONMR` v1/v2 binary shift-table reader/writer, empirical literature additivity
//! rules, Student-t5 predictive intervals, and first-order multiplet builder.
//!
//! Provenance (open specifications and peer-reviewed literature):
//! - Bremser (1978) *Anal. Chim. Acta* 103, 355–365 (HOSE spherical environments).
//! - Tarjan (1972) *SIAM J. Comput.* 1(2), 146–160 (iterative bridge detection).
//! - Grant & Paul (1964) *J. Am. Chem. Soc.* 86, 2984–2990; Lindeman & Adams
//!   (1971) *Anal. Chem.* 43, 1245–1252; Dorman, Jautelat & Roberts (1971)
//!   *J. Org. Chem.* 36, 2757–2766; Pascual, Meier & Simon (1966) *Helv. Chim. Acta*
//!   49, 164–168; Pretsch, Bühlmann & Badertscher (2009) *Structure Determination
//!   of Organic Compounds* (empirical 1H/13C additivity increments).
//! - Spec 26 §3.3 (`ONMR` v1/v2 wire format, rolling FNV-1a sphere encoding,
//!   Empirical-Bayes variance smoothing, and Student-t5 intervals).
//! - Delegates Kekulé-variable bond perception directly to
//!   `crate::chem_mol::stereo::find_kekule_variable_bonds`.

use crate::chem_analyt::nmr_gnn::{self, NmrGnnBundle, NmrGnnError, TrainScaffoldTable};
use crate::chem_analyt::{is_metal_element, AnalytAtom, AnalytBond, AnalytMol, BondStereoTag};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::OnceLock;

pub const HOSE_LEVELS: usize = 6;

const EMBEDDED_ONMR_V2: &[u8] = include_bytes!("../../data/nmr_hose_v2.onmr");
const EMBEDDED_GNN_V2: &[u8] = include_bytes!("../../data/nmr_gnn_v2.bin");
const EMBEDDED_TRAIN_SCAFFOLDS_V2: &[u8] = include_bytes!("../../data/nmr_train_scaffolds_v2.bin");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NmrNucleus {
    H1,
    C13,
}

impl NmrNucleus {
    pub fn as_str(&self) -> &'static str {
        match self {
            NmrNucleus::H1 => "1H",
            NmrNucleus::C13 => "13C",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinCoupling {
    pub j_hz: f64,
    pub count: usize,
    pub coupled_atoms: Vec<usize>,
    pub kind: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultipletLine {
    pub offset_hz: f64,
    pub intensity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShiftQuality {
    Good,
    Medium,
    Rough,
}

impl ShiftQuality {
    pub fn as_str(&self) -> &'static str {
        match self {
            ShiftQuality::Good => "Good",
            ShiftQuality::Medium => "Medium",
            ShiftQuality::Rough => "Rough",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ShiftSource {
    Ensemble,
    Hose,
    Gnn,
    #[default]
    Additivity,
}

impl ShiftSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            ShiftSource::Ensemble => "ensemble",
            ShiftSource::Hose => "hose",
            ShiftSource::Gnn => "gnn",
            ShiftSource::Additivity => "additivity",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSignal {
    pub atoms: Vec<usize>,
    pub shift_ppm: f64,
    pub nuclei: usize,
    pub couplings: Vec<SpinCoupling>,
    pub multiplet_lines: Vec<MultipletLine>,
    pub broad: bool,
    pub sd_ppm: f64,
    pub sphere_level: usize,
    pub group_label: String,
    pub hose_hash: String,
    pub hose_code: String,
    pub solvent: Option<String>,
    #[serde(default)]
    pub source: ShiftSource,
}

impl NmrSignal {
    pub fn multiplicity(&self) -> String {
        multiplicity_string(self)
    }

    pub fn quality(&self, nucleus: NmrNucleus) -> ShiftQuality {
        signal_quality(self, nucleus)
    }

    pub fn interval_68_ppm(&self) -> (f64, f64) {
        student_t5_interval_68(self.shift_ppm, self.sd_ppm)
    }

    pub fn interval_95_ppm(&self) -> (f64, f64) {
        student_t5_interval_95(self.shift_ppm, self.sd_ppm)
    }

    pub fn lines_at_mhz(&self, nucleus: NmrNucleus, mhz_1h: f64) -> Vec<(f64, f64)> {
        let mhz = match nucleus {
            NmrNucleus::H1 => mhz_1h.max(1.0),
            NmrNucleus::C13 => mhz_1h.max(1.0) * 0.251_449_53,
        };
        if self.multiplet_lines.is_empty() {
            return vec![(self.shift_ppm, self.nuclei.max(1) as f64)];
        }
        self.multiplet_lines
            .iter()
            .map(|l| (self.shift_ppm + l.offset_hz / mhz, l.intensity))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrPrediction {
    pub nucleus: NmrNucleus,
    pub signals: Vec<NmrSignal>,
    pub solvent: String,
}

impl NmrPrediction {
    pub fn acs_text(&self, mhz_1h: f64) -> String {
        acs_report_text(self, mhz_1h, &self.solvent)
    }

    pub fn details_tsv(&self) -> String {
        details_table_tsv(self)
    }
}

#[derive(Debug, Clone, Default)]
pub struct OnmrShiftTable {
    pub hashes: Vec<u32>,
    pub shifts_centi_ppm: Vec<i16>,
    pub sds_centi_ppm: Vec<u16>,
    pub counts: Vec<u16>,
}

impl OnmrShiftTable {
    pub fn lookup(&self, hash: u32) -> Option<(f64, f64, usize)> {
        let idx = self.hashes.binary_search(&hash).ok()?;
        let shift = f64::from(self.shifts_centi_ppm[idx]) / 100.0;
        let sd = f64::from(self.sds_centi_ppm[idx]) / 100.0;
        let count = usize::from(self.counts[idx]);
        Some((shift, sd, count))
    }

    pub fn validate(&self, label: &str) -> Result<(), String> {
        let n = self.hashes.len();
        if self.shifts_centi_ppm.len() != n
            || self.sds_centi_ppm.len() != n
            || self.counts.len() != n
        {
            return Err(format!("ONMR sub-table '{label}' column length mismatch"));
        }
        for w in self.hashes.windows(2) {
            if w[0] >= w[1] {
                return Err(format!(
                    "ONMR sub-table '{label}' hashes not strictly ascending ({} >= {})",
                    w[0], w[1]
                ));
            }
        }
        Ok(())
    }

    fn from_slice(
        bytes: &[u8],
        offset: &mut usize,
        count: usize,
        label: &str,
    ) -> Result<Self, String> {
        let table_bytes = count
            .checked_mul(10)
            .ok_or_else(|| format!("ONMR sub-table '{label}' size overflow"))?;
        let end = offset
            .checked_add(table_bytes)
            .ok_or_else(|| format!("ONMR sub-table '{label}' offset overflow"))?;
        if end > bytes.len() {
            return Err(format!(
                "ONMR sub-table '{label}' truncated: need {end} bytes, got {}",
                bytes.len()
            ));
        }
        let mut p = *offset;
        let mut hashes = Vec::with_capacity(count);
        for _ in 0..count {
            let arr: [u8; 4] = bytes[p..p + 4].try_into().unwrap();
            hashes.push(u32::from_le_bytes(arr));
            p += 4;
        }
        let mut shifts_centi_ppm = Vec::with_capacity(count);
        for _ in 0..count {
            let arr: [u8; 2] = bytes[p..p + 2].try_into().unwrap();
            shifts_centi_ppm.push(i16::from_le_bytes(arr));
            p += 2;
        }
        let mut sds_centi_ppm = Vec::with_capacity(count);
        for _ in 0..count {
            let arr: [u8; 2] = bytes[p..p + 2].try_into().unwrap();
            sds_centi_ppm.push(u16::from_le_bytes(arr));
            p += 2;
        }
        let mut counts = Vec::with_capacity(count);
        for _ in 0..count {
            let arr: [u8; 2] = bytes[p..p + 2].try_into().unwrap();
            counts.push(u16::from_le_bytes(arr));
            p += 2;
        }
        *offset = p;
        let table = Self {
            hashes,
            shifts_centi_ppm,
            sds_centi_ppm,
            counts,
        };
        table.validate(label)?;
        Ok(table)
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        for &h in &self.hashes {
            out.extend_from_slice(&h.to_le_bytes());
        }
        for &s in &self.shifts_centi_ppm {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &sd in &self.sds_centi_ppm {
            out.extend_from_slice(&sd.to_le_bytes());
        }
        for &c in &self.counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct OnmrTables {
    pub c13: OnmrShiftTable,
    pub h1: OnmrShiftTable,
    pub solvent_c13: Option<OnmrShiftTable>,
    pub solvent_h1: Option<OnmrShiftTable>,
}

impl OnmrTables {
    pub fn validate(&self) -> Result<(), String> {
        self.c13.validate("c13")?;
        self.h1.validate("h1")?;
        if let Some(sc) = &self.solvent_c13 {
            sc.validate("solvent_c13")?;
        }
        if let Some(sh) = &self.solvent_h1 {
            sh.validate("solvent_h1")?;
        }
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err(format!(
                "ONMR header truncated: got {} bytes, need at least 16",
                bytes.len()
            ));
        }
        if &bytes[0..4] != b"ONMR" {
            return Err("invalid ONMR magic header".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let read_u32 =
            |off: usize| -> u32 { u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) };
        match version {
            1 => {
                let n_c13 = read_u32(8) as usize;
                let n_h1 = read_u32(12) as usize;
                let mut offset = 16usize;
                let c13 = OnmrShiftTable::from_slice(bytes, &mut offset, n_c13, "c13")?;
                let h1 = OnmrShiftTable::from_slice(bytes, &mut offset, n_h1, "h1")?;
                if offset != bytes.len() {
                    return Err(format!(
                        "ONMR v1 trailing unparsed bytes: parsed {offset}, total {}",
                        bytes.len()
                    ));
                }
                Ok(Self {
                    c13,
                    h1,
                    solvent_c13: None,
                    solvent_h1: None,
                })
            }
            2 => {
                if bytes.len() < 24 {
                    return Err(format!(
                        "ONMR v2 header truncated: got {} bytes, need 24",
                        bytes.len()
                    ));
                }
                let n_c13 = read_u32(8) as usize;
                let n_h1 = read_u32(12) as usize;
                let n_sc13 = read_u32(16) as usize;
                let n_sh1 = read_u32(20) as usize;
                let mut offset = 24usize;
                let c13 = OnmrShiftTable::from_slice(bytes, &mut offset, n_c13, "c13")?;
                let h1 = OnmrShiftTable::from_slice(bytes, &mut offset, n_h1, "h1")?;
                let solvent_c13 =
                    OnmrShiftTable::from_slice(bytes, &mut offset, n_sc13, "solvent_c13")?;
                let solvent_h1 =
                    OnmrShiftTable::from_slice(bytes, &mut offset, n_sh1, "solvent_h1")?;
                if offset != bytes.len() {
                    return Err(format!(
                        "ONMR v2 trailing unparsed bytes: parsed {offset}, total {}",
                        bytes.len()
                    ));
                }
                Ok(Self {
                    c13,
                    h1,
                    solvent_c13: Some(solvent_c13),
                    solvent_h1: Some(solvent_h1),
                })
            }
            _ => Err(format!("unsupported ONMR version {version}")),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let is_v2 = self.solvent_c13.is_some() && self.solvent_h1.is_some();
        let mut out = Vec::new();
        out.extend_from_slice(b"ONMR");
        if is_v2 {
            let sc = self.solvent_c13.as_ref().unwrap();
            let sh = self.solvent_h1.as_ref().unwrap();
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&(self.c13.hashes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(self.h1.hashes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(sc.hashes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(sh.hashes.len() as u32).to_le_bytes());
            self.c13.write_to(&mut out);
            self.h1.write_to(&mut out);
            sc.write_to(&mut out);
            sh.write_to(&mut out);
        } else {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(self.c13.hashes.len() as u32).to_le_bytes());
            out.extend_from_slice(&(self.h1.hashes.len() as u32).to_le_bytes());
            self.c13.write_to(&mut out);
            self.h1.write_to(&mut out);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct HeavyAtom {
    element: String,
    formal_charge: i8,
    h_count: u8,
}

#[derive(Debug, Clone)]
pub struct EnvEdge {
    to: usize,
    bond_idx: usize,
    mark: &'static str,
}

#[derive(Debug, Clone)]
pub struct TopologicalEnv {
    atoms: Vec<HeavyAtom>,
    bonds: Vec<AnalytBond>,
    edges: Vec<Vec<EnvEdge>>,
    labels: Vec<String>,
    pub symmetry_class: Vec<usize>,
    pub aromatic: Vec<bool>,
    pub kekule_variable_bonds: Vec<bool>,
    pub atom_kekule_variable: Vec<bool>,
    pub eta_metal: Vec<Option<usize>>,
    pub from_mol: Vec<usize>,
}

fn is_protium_atom(el: &str, iso: Option<u16>) -> bool {
    el == "H" && iso.is_none_or(|v| v == 1)
}

fn is_metal_like(el: &str) -> bool {
    el == "*" || is_metal_element(el)
}

/// Non-recursive Tarjan bridge detection on an undirected graph.
fn iterative_tarjan_bridges(n: usize, bonds: &[AnalytBond]) -> Vec<bool> {
    let m = bonds.len();
    let mut is_bridge = vec![false; m];
    if n == 0 || m == 0 {
        return is_bridge;
    }
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        if b.a < n && b.b < n && b.a != b.b {
            adj[b.a].push((b.b, bi));
            adj[b.b].push((b.a, bi));
        }
    }
    let mut disc = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut parent_edge = vec![usize::MAX; n];
    let mut timer = 0usize;

    // Frame: (u, next_adj_pos)
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if disc[root] != usize::MAX {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        stack.push((root, 0));

        while let Some((u, pos)) = stack.last_mut() {
            let u = *u;
            if *pos < adj[u].len() {
                let (v, bi) = adj[u][*pos];
                *pos += 1;
                if bi == parent_edge[u] {
                    continue;
                }
                if disc[v] == usize::MAX {
                    parent_edge[v] = bi;
                    disc[v] = timer;
                    low[v] = timer;
                    timer += 1;
                    stack.push((v, 0));
                } else if disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else {
                stack.pop();
                let pe = parent_edge[u];
                if pe != usize::MAX {
                    if let Some(&(p, _)) = stack.last() {
                        if low[u] < low[p] {
                            low[p] = low[u];
                        }
                        if low[u] > disc[p] {
                            is_bridge[pe] = true;
                        }
                    }
                }
            }
        }
    }
    is_bridge
}

pub fn perceive_topological_env(mol: &AnalytMol) -> TopologicalEnv {
    let (raw_arom_atoms, _) = mol.perceive_aromaticity_flags();

    // 1. Heavy-atom graph normalization: drop protium (H without isotope or isotope == 1).
    let mut to_heavy: Vec<Option<usize>> = vec![None; mol.atoms.len()];
    let mut from_mol: Vec<usize> = Vec::new();
    let mut atoms: Vec<HeavyAtom> = Vec::new();
    let mut aromatic: Vec<bool> = Vec::new();

    for (orig_i, a) in mol.atoms.iter().enumerate() {
        if is_protium_atom(&a.element, a.isotope) {
            continue;
        }
        let h_idx = atoms.len();
        to_heavy[orig_i] = Some(h_idx);
        from_mol.push(orig_i);
        atoms.push(HeavyAtom {
            element: a.element.clone(),
            formal_charge: a.formal_charge,
            h_count: mol.total_h_count(orig_i),
        });
        aromatic.push(raw_arom_atoms.get(orig_i).copied().unwrap_or(false));
    }

    let n = atoms.len();
    let mut bonds: Vec<AnalytBond> = Vec::new();
    for b in &mol.bonds {
        if let (Some(ha), Some(hb)) = (
            to_heavy.get(b.a).copied().flatten(),
            to_heavy.get(b.b).copied().flatten(),
        ) {
            if ha != hb {
                bonds.push(AnalytBond {
                    a: ha,
                    b: hb,
                    order: b.order,
                    aromatic: b.aromatic,
                    stereo: b.stereo,
                });
            }
        }
    }

    // Build heavy adjacency for metal & eta perception.
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        adj[b.a].push((b.b, bi));
        adj[b.b].push((b.a, bi));
    }

    // 2. Metal and η-hapto perception (Spec 26 §3.3).
    let metal_heavy_deg: Vec<usize> = (0..n).map(|i| adj[i].len()).collect();
    let mut adj_metals: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if is_metal_like(&atoms[i].element) {
            continue;
        }
        for &(nb, _) in &adj[i] {
            if is_metal_like(&atoms[nb].element) {
                adj_metals[i].push(nb);
            }
        }
        adj_metals[i].sort_unstable();
        adj_metals[i].dedup();
    }

    let metal_key =
        |m: usize| -> (&str, usize, usize) { (atoms[m].element.as_str(), metal_heavy_deg[m], m) };

    let mut eta_metal: Vec<Option<usize>> = vec![None; n];
    for b in &bonds {
        let u = b.a;
        let v = b.b;
        if is_metal_like(&atoms[u].element) || is_metal_like(&atoms[v].element) {
            continue;
        }
        // Find shared adjacent metal minimizing (element, heavy_degree, heavy_idx).
        let mut best_m: Option<usize> = None;
        for &m in &adj_metals[u] {
            if adj_metals[v].contains(&m) && best_m.is_none_or(|bm| metal_key(m) < metal_key(bm)) {
                best_m = Some(m);
            }
        }
        if let Some(m) = best_m {
            if eta_metal[u].is_none_or(|cur| metal_key(m) < metal_key(cur)) {
                eta_metal[u] = Some(m);
            }
            if eta_metal[v].is_none_or(|cur| metal_key(m) < metal_key(cur)) {
                eta_metal[v] = Some(m);
            }
        }
    }

    // Apply η-coordinated normalization: formal charge 0, carbon H count recomputation, clear aromaticity.
    let orig_eta_metal = eta_metal.clone();
    for i in 0..n {
        let Some(mi) = orig_eta_metal[i] else {
            continue;
        };
        atoms[i].formal_charge = 0;
        aromatic[i] = false;
        if atoms[i].element == "C" {
            let mut used: i32 = 1;
            for &(nb, bi) in &adj[i] {
                if is_metal_like(&atoms[nb].element) {
                    continue;
                }
                if orig_eta_metal[nb] == Some(mi) {
                    used += 1;
                } else {
                    used += i32::from(bonds[bi].order);
                }
            }
            atoms[i].h_count = (4 - used).max(0) as u8;
        }
    }

    // 3. Atom labels: element + single charge sign ('+', '-', or '').
    let labels: Vec<String> = atoms
        .iter()
        .map(|a| {
            let sign = if a.formal_charge > 0 {
                "+"
            } else if a.formal_charge < 0 {
                "-"
            } else {
                ""
            };
            format!("{}{sign}", a.element)
        })
        .collect();

    // 4. Bridges & Kekulé-variable bonds (delegated to chem_mol::stereo).
    let bridges = iterative_tarjan_bridges(n, &bonds);
    let bond_orders: Vec<u8> = bonds.iter().map(|b| b.order).collect();
    let cov_edges: Vec<(usize, usize, usize)> = bonds
        .iter()
        .enumerate()
        .filter(|(_, b)| b.order > 0 && eta_metal[b.a].is_none() && eta_metal[b.b].is_none())
        .map(|(bi, b)| (b.a, b.b, bi))
        .collect();

    let mut kekule_variable_bonds =
        crate::chem_mol::stereo::find_kekule_variable_bonds(n, &cov_edges, &bond_orders);
    if kekule_variable_bonds.len() < bonds.len() {
        kekule_variable_bonds.resize(bonds.len(), false);
    }
    let mut atom_kekule_variable = vec![false; n];
    for (bi, b) in bonds.iter().enumerate() {
        if !bridges[bi] && aromatic[b.a] && aromatic[b.b] {
            kekule_variable_bonds[bi] = false;
        }
        if kekule_variable_bonds[bi] {
            atom_kekule_variable[b.a] = true;
            atom_kekule_variable[b.b] = true;
        }
    }

    // 5. Assign bond marks strictly by Spec 26 §3.3 precedence.
    let mut edges: Vec<Vec<EnvEdge>> = vec![Vec::new(); n];
    for (bi, b) in bonds.iter().enumerate() {
        let u = b.a;
        let v = b.b;
        let mark = if matches!((eta_metal[u], eta_metal[v]), (Some(mu), Some(mv)) if mu == mv) {
            "~"
        } else if eta_metal[u] == Some(v) || eta_metal[v] == Some(u) {
            "^"
        } else if (!bridges[bi] && aromatic[u] && aromatic[v]) || kekule_variable_bonds[bi] {
            "*"
        } else if b.order == 2 {
            "="
        } else if b.order == 3 {
            "%"
        } else {
            ""
        };
        edges[u].push(EnvEdge {
            to: v,
            bond_idx: bi,
            mark,
        });
        edges[v].push(EnvEdge {
            to: u,
            bond_idx: bi,
            mark,
        });
    }

    // 6. Compute Kekulé-invariant Weisfeiler-Lehman symmetry classes (including E/Z double-bond geometry).
    let perceived_stereo = mol.perceive_cip_stereo();
    let mut orig_ez_map: HashMap<(usize, usize), char> = HashMap::new();
    for (&orig_bi, &ch) in &perceived_stereo.bond_ez {
        if let Some(mb) = mol.bonds.get(orig_bi) {
            orig_ez_map.insert((mb.a.min(mb.b), mb.a.max(mb.b)), ch);
        }
    }
    let symmetry_class = compute_symmetry_classes(
        &atoms,
        &aromatic,
        &bonds,
        &kekule_variable_bonds,
        &edges,
        &from_mol,
        &orig_ez_map,
    );

    TopologicalEnv {
        atoms,
        bonds,
        edges,
        labels,
        symmetry_class,
        aromatic,
        kekule_variable_bonds,
        atom_kekule_variable,
        eta_metal,
        from_mol,
    }
}

fn is_in_ring_upto(edges: &[Vec<EnvEdge>], start: usize, partner: usize, max_len: usize) -> bool {
    let mut dist = vec![usize::MAX; edges.len()];
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if dist[u] >= max_len {
            continue;
        }
        for e in &edges[u] {
            if u == start && e.to == partner {
                continue;
            }
            if e.to == partner {
                return true;
            }
            if dist[e.to] == usize::MAX {
                dist[e.to] = dist[u] + 1;
                q.push_back(e.to);
            }
        }
    }
    false
}

fn resolve_bond_ez_tag(
    u: usize,
    v: usize,
    bi: usize,
    bonds: &[AnalytBond],
    edges: &[Vec<EnvEdge>],
    from_mol: &[usize],
    orig_ez_map: &HashMap<(usize, usize), char>,
) -> &'static str {
    let b = &bonds[bi];
    match b.stereo {
        BondStereoTag::Cis => return "Z",
        BondStereoTag::Trans => return "E",
        _ => {}
    }
    let dir_sign = |center: usize, other: usize| -> Option<i8> {
        for e in &edges[center] {
            if e.to == other {
                continue;
            }
            let fb = &bonds[e.bond_idx];
            let raw = match fb.stereo {
                BondStereoTag::Slash => 1i8,
                BondStereoTag::Backslash => -1i8,
                _ => continue,
            };
            return Some(if fb.a == center { raw } else { -raw });
        }
        None
    };
    if let (Some(su), Some(sv)) = (dir_sign(u, v), dir_sign(v, u)) {
        return if su == sv { "Z" } else { "E" };
    }
    let ou = from_mol[u];
    let ov = from_mol[v];
    match orig_ez_map.get(&(ou.min(ov), ou.max(ov))).copied() {
        Some('Z') => "Z",
        Some('E') => "E",
        _ => "",
    }
}

fn compute_symmetry_classes(
    atoms: &[HeavyAtom],
    aromatic: &[bool],
    bonds: &[AnalytBond],
    kekule_variable_bonds: &[bool],
    edges: &[Vec<EnvEdge>],
    from_mol: &[usize],
    orig_ez_map: &HashMap<(usize, usize), char>,
) -> Vec<usize> {
    let n = atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let assign = |keys: &[Vec<String>]| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..keys.len()).collect();
        idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        let mut ranks = vec![0usize; keys.len()];
        let mut r = 0usize;
        for w in 0..idx.len() {
            if w > 0 && keys[idx[w]] != keys[idx[w - 1]] {
                r += 1;
            }
            ranks[idx[w]] = r;
        }
        ranks
    };
    let init: Vec<Vec<String>> = (0..n)
        .map(|i| {
            let a = &atoms[i];
            vec![format!(
                "{}:{}:{}:{}:{}",
                a.element,
                a.formal_charge,
                a.h_count,
                u8::from(aromatic[i]),
                edges[i].len()
            )]
        })
        .collect();
    let mut ranks = assign(&init);
    // Precompute E/Z tags for non-aromatic, non-kekule-variable double bonds not in rings < 8.
    let mut ez_tags: Vec<&'static str> = vec![""; bonds.len()];
    for (bi, b) in bonds.iter().enumerate() {
        if !aromatic[b.a]
            && !aromatic[b.b]
            && !kekule_variable_bonds.get(bi).copied().unwrap_or(false)
            && b.order == 2
            && !is_in_ring_upto(edges, b.a, b.b, 8)
        {
            ez_tags[bi] = resolve_bond_ez_tag(b.a, b.b, bi, bonds, edges, from_mol, orig_ez_map);
        }
    }
    // Use ONLY normalized Kekulé-invariant bond marks (`*`, `~`, `^`, `=`, `%`, `""`),
    // plus E/Z double-bond geometry tags (`E`, `Z`, `""`). Keep R/S enantiotopic halves merged.
    for _ in 0..n {
        let next: Vec<Vec<String>> = (0..n)
            .map(|i| {
                let mut sigs: Vec<String> = edges[i]
                    .iter()
                    .map(|e| {
                        if e.mark == "=" {
                            format!("{}:{}:{}", e.mark, ez_tags[e.bond_idx], ranks[e.to])
                        } else {
                            format!("{}:{}", e.mark, ranks[e.to])
                        }
                    })
                    .collect();
                sigs.sort();
                let mut v = Vec::with_capacity(sigs.len() + 1);
                v.push(ranks[i].to_string());
                v.extend(sigs);
                v
            })
            .collect();
        let next_ranks = assign(&next);
        if next_ranks == ranks {
            break;
        }
        ranks = next_ranks;
    }
    ranks
}

pub fn fnv1a_code_hash(nucleus: NmrNucleus, code: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    let prime: u32 = 0x0100_0193;
    let prefix = match nucleus {
        NmrNucleus::C13 => b"13C:" as &[u8],
        NmrNucleus::H1 => b"1H:" as &[u8],
    };
    for &b in prefix {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(prime);
    }
    for &b in code.as_bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(prime);
    }
    hash
}

pub fn hose_codes(env: &TopologicalEnv, center: usize, levels: usize) -> Vec<String> {
    let n = env.atoms.len();
    if center >= n {
        return Vec::new();
    }
    let head = format!("{}H{}", env.labels[center], env.atoms[center].h_count);
    let level_0 = if env.eta_metal[center].is_some() {
        format!("{head}^")
    } else {
        head.clone()
    };
    let mut codes = Vec::with_capacity(levels + 1);
    codes.push(level_0);
    if levels == 0 {
        return codes;
    }

    let mut dist: Vec<Option<usize>> = vec![None; n];
    dist[center] = Some(0);
    let mut frontier: Vec<(usize, String)> = vec![(center, head.clone())];
    let mut spheres: Vec<String> = Vec::with_capacity(levels);

    for level in 1..=levels {
        let mut reached: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (parent, parent_desc) in &frontier {
            for e in &env.edges[*parent] {
                let v = e.to;
                if dist[v].is_none() {
                    dist[v] = Some(level);
                }
                if dist[v] == Some(level) {
                    reached
                        .entry(v)
                        .or_default()
                        .push(format!("{}{}", e.mark, parent_desc));
                }
            }
        }
        let mut next_frontier: Vec<(usize, String)> = Vec::with_capacity(reached.len());
        let mut sphere_descs: Vec<String> = Vec::with_capacity(reached.len());
        for (v, mut incoming) in reached {
            incoming.sort();
            let incoming_joined = incoming.join(",");
            let mut closures: Vec<String> = Vec::new();
            for e in &env.edges[v] {
                if dist[e.to] == Some(level) {
                    closures.push(format!("{}&", e.mark));
                }
            }
            closures.sort();
            let closures_joined = closures.join("");
            let raw = format!("{}({}){}", env.labels[v], incoming_joined, closures_joined);
            let hex = format!("{:08x}", fnv1a_code_hash(NmrNucleus::H1, &raw));
            sphere_descs.push(hex.clone());
            next_frontier.push((v, hex));
        }
        sphere_descs.sort();
        spheres.push(sphere_descs.join(","));
        codes.push(format!("{head}({})", spheres.join("/")));
        frontier = next_frontier;
    }
    codes
}

pub fn all_hose_codes(env: &TopologicalEnv, center: usize) -> Vec<String> {
    hose_codes(env, center, HOSE_LEVELS)
}

fn normalize_solvent_unicode(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '₀' | '⁰' => '0',
            '₁' | '¹' => '1',
            '₂' | '²' => '2',
            '₃' | '³' => '3',
            '₄' | '⁴' => '4',
            '₅' | '⁵' => '5',
            '₆' | '⁶' => '6',
            '₇' | '⁷' => '7',
            '₈' | '⁸' => '8',
            '₉' | '⁹' => '9',
            _ => c,
        })
        .collect()
}

fn canonical_hose_solvent_for_model(
    solvent: Option<&str>,
    use_v0193_h2o_idx: bool,
) -> Option<&'static str> {
    let raw = solvent?.trim();
    if raw.is_empty() {
        return None;
    }
    let norm = normalize_solvent_unicode(raw);
    let idx = nmr_gnn::solvent_to_index_for_model(Some(norm.as_str()), use_v0193_h2o_idx);
    match idx {
        0 => Some("CDCl3"),
        1 => Some("DMSO-d6"),
        2 => Some("CD3OD"),
        3 => Some("D2O"),
        4 => Some("Acetone-d6"),
        5 => Some("C6D6"),
        _ => None,
    }
}

fn empirical_bayes_hose_var(nucleus: NmrNucleus, level: usize, sd_raw: f64, count: usize) -> f64 {
    let nu0 = 2.0_f64;
    let (sigma_prior, sigma_floor) = match nucleus {
        NmrNucleus::C13 => (
            match level {
                6.. => 1.3,
                5 => 2.0,
                4 => 3.2,
                3 => 3.5,
                2 => 4.5,
                _ => 5.5,
            },
            0.70,
        ),
        NmrNucleus::H1 => (
            match level {
                6.. => 0.12,
                5 => 0.18,
                4 => 0.28,
                3 => 0.35,
                2 => 0.42,
                _ => 0.50,
            },
            0.05,
        ),
    };
    let sd_clean = if sd_raw.is_finite() && (0.0..=100.0).contains(&sd_raw) {
        sd_raw
    } else {
        sigma_prior
    };
    let n = count.max(1) as f64;
    let post_var =
        ((n - 1.0) * sd_clean * sd_clean + nu0 * sigma_prior * sigma_prior) / (n - 1.0 + nu0);
    post_var * (1.0 + 1.0 / n) + sigma_floor * sigma_floor
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HoseLookupHit {
    shift_ppm: f64,
    sd_raw_ppm: f64,
    count: usize,
    level: usize,
    from_solvent: bool,
}

fn lookup_hose_table(
    tables: &OnmrTables,
    nucleus: NmrNucleus,
    codes: &[String],
    canon_sol: Option<&'static str>,
    for_fusion: bool,
) -> Option<HoseLookupHit> {
    let (pool_tbl, sol_tbl) = match nucleus {
        NmrNucleus::C13 => (&tables.c13, tables.solvent_c13.as_ref()),
        NmrNucleus::H1 => (&tables.h1, tables.solvent_h1.as_ref()),
    };
    let max_level = codes.len().saturating_sub(1).min(HOSE_LEVELS);
    let mut pool_hit: Option<HoseLookupHit> = None;
    for level in (0..=max_level).rev() {
        let h = fnv1a_code_hash(nucleus, &codes[level]);
        if let Some((shift, sd, count)) = pool_tbl.lookup(h) {
            if count >= 1 {
                pool_hit = Some(HoseLookupHit {
                    shift_ppm: shift,
                    sd_raw_ppm: sd,
                    count,
                    level,
                    from_solvent: false,
                });
                break;
            }
        }
    }

    let mut sol_hit: Option<HoseLookupHit> = None;
    if let (Some(sol_key), Some(stbl)) = (canon_sol, sol_tbl) {
        for level in (0..=max_level).rev() {
            let keyed = format!("{sol_key}|{}", codes[level]);
            let h = fnv1a_code_hash(nucleus, &keyed);
            if let Some((shift, sd, count)) = stbl.lookup(h) {
                if count >= 1 {
                    sol_hit = Some(HoseLookupHit {
                        shift_ppm: shift,
                        sd_raw_ppm: sd,
                        count,
                        level,
                        from_solvent: true,
                    });
                    break;
                }
            }
        }
    }

    match (sol_hit, pool_hit) {
        (Some(sh), Some(ph)) => {
            let enough = match nucleus {
                NmrNucleus::C13 => sh.count >= 3,
                NmrNucleus::H1 => sh.count >= 2 || ph.count < 2,
            };
            if for_fusion {
                if sh.level >= 4 && enough {
                    Some(sh)
                } else {
                    Some(ph)
                }
            } else if enough && (sh.level >= 4 || sh.level >= ph.level) {
                Some(sh)
            } else {
                Some(ph)
            }
        }
        (Some(sh), None) => {
            if for_fusion {
                if sh.level >= 4 {
                    Some(sh)
                } else {
                    None
                }
            } else {
                Some(sh)
            }
        }
        (None, Some(ph)) => Some(ph),
        (None, None) => None,
    }
}

fn empirical_bayes_hose_sd(nucleus: NmrNucleus, level: usize, sd_raw: f64, count: usize) -> f64 {
    empirical_bayes_hose_var(nucleus, level, sd_raw, count).sqrt()
}

pub fn compute_multiplet_lines(
    couplings: &[SpinCoupling],
    total_nuclei: usize,
) -> Vec<MultipletLine> {
    let mut lines: Vec<(f64, f64)> = vec![(0.0, 1.0)];
    for c in couplings {
        if c.count == 0 || !c.j_hz.is_finite() || c.j_hz.abs() < 1e-6 {
            continue;
        }
        let j = c.j_hz.abs();
        for _ in 0..c.count {
            let mut next = Vec::with_capacity(lines.len() * 2);
            for &(off, amp) in &lines {
                next.push((off - 0.5 * j, 0.5 * amp));
                next.push((off + 0.5 * j, 0.5 * amp));
            }
            next.sort_by(|a, b| a.0.total_cmp(&b.0));
            // Merge nearly coincident lines within 0.05 Hz.
            let mut merged: Vec<(f64, f64)> = Vec::with_capacity(next.len());
            for (off, amp) in next {
                if let Some(last) = merged.last_mut() {
                    if (off - last.0).abs() <= 0.05 {
                        let w = last.1 + amp;
                        last.0 = (last.0 * last.1 + off * amp) / w;
                        last.1 = w;
                        continue;
                    }
                }
                merged.push((off, amp));
            }
            lines = merged;
        }
    }
    let scale = total_nuclei.max(1) as f64;
    lines
        .into_iter()
        .map(|(offset_hz, intensity)| MultipletLine {
            offset_hz,
            intensity: intensity * scale,
        })
        .collect()
}

pub fn is_exchanging_solvent(solvent: &str) -> bool {
    let trimmed = solvent.trim();
    if trimmed.is_empty() {
        return false;
    }
    let norm = normalize_solvent_unicode(trimmed).to_ascii_lowercase();
    let has_d2o = norm.contains("d2o")
        || norm.contains("2h2o")
        || norm.contains("heavy water")
        || norm.contains("deuterated water")
        || norm.contains("deuterium oxide")
        || norm.contains("water-d2");
    let norm_no_2h2o = norm.replace("2h2o", "");
    let has_h2o = norm_no_2h2o.contains("h2o") || norm_no_2h2o.contains("light water");

    if has_d2o && has_h2o {
        // Parse explicit percentage form like "10% H2O/90% D2O" or "90% D2O / 10% H2O".
        let mut d2o_pct: Option<f64> = None;
        let mut h2o_pct: Option<f64> = None;
        for part in norm.split(['/', ',', ';']) {
            let p = part.trim();
            if let Some(pct) = parse_leading_number_before(p, '%') {
                if p.contains("d2o") || p.contains("2h2o") {
                    d2o_pct = Some(pct);
                } else if p.contains("h2o") {
                    h2o_pct = Some(pct);
                }
            }
        }
        if let (Some(dp), Some(hp)) = (d2o_pct, h2o_pct) {
            return dp > hp;
        }
        if let Some(dp) = d2o_pct {
            return dp > 50.0;
        }
        if let Some(hp) = h2o_pct {
            return hp < 50.0;
        }
        // Parse explicit ratio form like "D2O/H2O 9:1" or "H2O/D2O 9:1".
        if let Some(ratio_tok) = norm
            .split_whitespace()
            .find(|t| t.contains(':') && t.split(':').count() == 2)
        {
            let mut it = ratio_tok.split(':');
            if let (Some(a), Some(b)) = (
                it.next().and_then(|s| s.parse::<f64>().ok()),
                it.next().and_then(|s| s.parse::<f64>().ok()),
            ) {
                let d_pos = norm.find("d2o").or_else(|| norm.find("2h2o"));
                let h_pos = norm.find("h2o");
                if let (Some(dp), Some(hp)) = (d_pos, h_pos) {
                    return if dp < hp { a > b } else { b > a };
                }
            }
        }
        // Unquantified H2O/D2O or equal mixture defaults to non-exchanging.
        return false;
    }

    let key: String = norm.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if key == "cd3oh" {
        return false;
    }
    if norm.contains("cd3od")
        || norm.contains("methanol-d4")
        || norm.contains("meod")
        || norm.contains("cd4o")
        || norm.contains("d2o")
        || norm.contains("2h2o")
        || norm.contains("deuteriumoxide")
        || norm.contains("deuterium oxide")
        || norm.contains("heavy water")
        || norm.contains("deuterated water")
    {
        return true;
    }
    matches!(
        key.as_str(),
        "d2o"
            | "deuteriumoxide"
            | "heavywater"
            | "deuteratedwater"
            | "2h2o"
            | "waterd2"
            | "cd4o"
            | "cd3od"
            | "meod"
            | "meodd4"
            | "methanold4"
            | "t2o"
            | "dcl"
            | "d2so4"
            | "tfad"
            | "cd3cood"
            | "acodd4"
    )
}

fn parse_leading_number_before(s: &str, marker: char) -> Option<f64> {
    let idx = s.find(marker)?;
    let before = s[..idx].trim();
    let tok = before.split_whitespace().last()?;
    tok.parse::<f64>().ok().filter(|v| v.is_finite())
}

pub type NmrGnnEnsemble = NmrGnnBundle;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum NmrPredictorMode {
    #[default]
    Ensemble,
    GnnOnly,
    HoseOnly,
    Additivity,
}

impl NmrPredictorMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            NmrPredictorMode::Ensemble => "ensemble",
            NmrPredictorMode::GnnOnly => "gnn",
            NmrPredictorMode::HoseOnly => "hose",
            NmrPredictorMode::Additivity => "additivity",
        }
    }
}

pub fn parse_predictor_mode(raw: &str) -> Result<NmrPredictorMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ensemble" | "auto" | "hybrid" | "fused" => Ok(NmrPredictorMode::Ensemble),
        "gnn" | "gnn-only" | "gnn_only" | "neural" => Ok(NmrPredictorMode::GnnOnly),
        "hose" | "hose-only" | "hose_only" => Ok(NmrPredictorMode::HoseOnly),
        "additivity" | "add" | "empirical" => Ok(NmrPredictorMode::Additivity),
        other => Err(format!(
            "unknown NMR predictor mode '{other}' (expected ensemble, gnn, hose, or additivity)"
        )),
    }
}

impl std::str::FromStr for NmrPredictorMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_predictor_mode(s)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NmrPredictOptions<'a> {
    pub mode: NmrPredictorMode,
    pub custom_hose: Option<&'a OnmrTables>,
    pub custom_gnn: Option<&'a NmrGnnEnsemble>,
}

pub const STUDENT_T5_COVERAGE_1SIGMA: f64 = 0.636_782_532_350_877_3;
pub const STUDENT_T5_COVERAGE_2SIGMA: f64 = 0.898_060_521_170_141_8;
pub const STUDENT_T5_QUANTILE_68: f64 = 1.103_668_272_956_062_3;
pub const STUDENT_T5_QUANTILE_95: f64 = 2.570_581_835_636_314_6;

pub fn student_t5_interval_68(mu_ppm: f64, sd_ppm: f64) -> (f64, f64) {
    let hw = STUDENT_T5_QUANTILE_68 * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

pub fn student_t5_interval_95(mu_ppm: f64, sd_ppm: f64) -> (f64, f64) {
    let hw = STUDENT_T5_QUANTILE_95 * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

pub fn student_t5_sigma_band(mu_ppm: f64, sd_ppm: f64, n_sigma: f64) -> (f64, f64) {
    let hw = n_sigma.max(0.0) * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

pub fn embedded_gnn_ensemble() -> Result<&'static NmrGnnEnsemble, NmrGnnError> {
    static CACHE: OnceLock<Result<NmrGnnEnsemble, NmrGnnError>> = OnceLock::new();
    CACHE
        .get_or_init(|| NmrGnnBundle::from_bytes(EMBEDDED_GNN_V2))
        .as_ref()
        .map_err(Clone::clone)
}

pub fn try_embedded_hose_tables() -> Result<&'static OnmrTables, String> {
    static CACHE: OnceLock<Result<OnmrTables, String>> = OnceLock::new();
    CACHE
        .get_or_init(|| OnmrTables::from_bytes(EMBEDDED_ONMR_V2))
        .as_ref()
        .map_err(Clone::clone)
}

pub fn embedded_hose_tables() -> Option<&'static OnmrTables> {
    try_embedded_hose_tables().ok()
}

pub fn try_embedded_train_scaffolds() -> Result<&'static TrainScaffoldTable, String> {
    static CACHE: OnceLock<Result<TrainScaffoldTable, String>> = OnceLock::new();
    CACHE
        .get_or_init(|| TrainScaffoldTable::from_bytes(EMBEDDED_TRAIN_SCAFFOLDS_V2))
        .as_ref()
        .map_err(Clone::clone)
}

pub fn embedded_train_scaffolds() -> Option<&'static TrainScaffoldTable> {
    try_embedded_train_scaffolds().ok()
}

pub fn predict_nmr(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    custom_tables: Option<&OnmrTables>,
) -> NmrPrediction {
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        custom_hose: custom_tables,
        custom_gnn: None,
    };
    predict_nmr_with_options(mol, nucleus, solvent, &opts)
}

pub fn try_predict_nmr(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    custom_tables: Option<&OnmrTables>,
) -> Result<NmrPrediction, String> {
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        custom_hose: custom_tables,
        custom_gnn: None,
    };
    try_predict_nmr_with_options(mol, nucleus, solvent, &opts)
}

pub fn predict_nmr_with_options(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
) -> NmrPrediction {
    predict_nmr_with_options_and_scaffolds(mol, nucleus, solvent, opts, None)
}

pub fn predict_nmr_with_options_and_scaffolds(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> NmrPrediction {
    try_predict_nmr_with_options_and_scaffolds(mol, nucleus, solvent, opts, custom_scaffolds)
        .unwrap_or_else(|_| {
            let add_opts = NmrPredictOptions {
                mode: NmrPredictorMode::Additivity,
                custom_hose: None,
                custom_gnn: None,
            };
            predict_additivity_only(mol, nucleus, solvent, &add_opts)
        })
}

pub fn try_predict_nmr_with_options(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
) -> Result<NmrPrediction, String> {
    try_predict_nmr_with_options_and_scaffolds(mol, nucleus, solvent, opts, None)
}

#[derive(Debug, Clone, Copy)]
struct NucleusCalib {
    gnn_sd_scale: f64,
    disagree_scale: f64,
    s_hose_hit: f64,
    s_novel_ch: f64,
    s_novel_xh: f64,
}

fn calibration_for_nucleus(gnn: Option<&NmrGnnEnsemble>, nucleus: NmrNucleus) -> NucleusCalib {
    if let Some(cal) = gnn.and_then(|g| g.metadata.uncertainty_calibration.as_ref()) {
        match nucleus {
            NmrNucleus::C13 => NucleusCalib {
                gnn_sd_scale: cal.c13_gnn_sd_scale,
                disagree_scale: cal.c13_disagree_scale,
                s_hose_hit: cal.c13_s_hose_hit,
                s_novel_ch: cal.c13_s_novel,
                s_novel_xh: cal.c13_s_novel,
            },
            NmrNucleus::H1 => NucleusCalib {
                gnn_sd_scale: cal.h1_gnn_sd_scale,
                disagree_scale: cal.h1_disagree_scale,
                s_hose_hit: cal.h1_s_hose_hit,
                s_novel_ch: cal.h1_ch_s_novel,
                s_novel_xh: cal.h1_xh_s_novel,
            },
        }
    } else {
        match nucleus {
            NmrNucleus::C13 => NucleusCalib {
                gnn_sd_scale: 0.85,
                disagree_scale: 1.0,
                s_hose_hit: 1.0,
                s_novel_ch: 1.0,
                s_novel_xh: 1.0,
            },
            NmrNucleus::H1 => NucleusCalib {
                gnn_sd_scale: 1.0,
                disagree_scale: 1.0,
                s_hose_hit: 1.0,
                s_novel_ch: 1.0,
                s_novel_xh: 1.0,
            },
        }
    }
}

fn is_gnn_supported_element(el: &str) -> bool {
    matches!(
        el,
        "H" | "D"
            | "T"
            | "B"
            | "C"
            | "N"
            | "O"
            | "F"
            | "Si"
            | "P"
            | "S"
            | "Cl"
            | "As"
            | "Se"
            | "Br"
            | "I"
    )
}

fn validate_gnn_output(nucleus: NmrNucleus, mu: f64, sd: f64) -> Result<(), String> {
    let ok = match nucleus {
        NmrNucleus::C13 => {
            mu.is_finite()
                && (-100.0..=300.0).contains(&mu)
                && sd.is_finite()
                && sd > 0.0
                && sd <= 100.0
        }
        NmrNucleus::H1 => {
            mu.is_finite()
                && (-20.0..=25.0).contains(&mu)
                && sd.is_finite()
                && sd > 0.0
                && sd <= 20.0
        }
    };
    if !ok {
        return Err(format!(
            "invalid GNN {} prediction (mu={mu}, sd={sd})",
            nucleus.as_str()
        ));
    }
    Ok(())
}

/// Partition `mol` into connected components, returning `(comp_mol, orig_atom_indices)` for
/// every component that contains no metals, wildcards, or out-of-domain elements.
fn gnn_eligible_components(mol: &AnalytMol) -> Vec<(AnalytMol, Vec<usize>)> {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        seen[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &(v, _) in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        let eligible = comp.iter().all(|&i| {
            !is_metal_like(&mol.atoms[i].element) && is_gnn_supported_element(&mol.atoms[i].element)
        });
        if !eligible {
            continue;
        }
        let mut map: HashMap<usize, usize> = HashMap::with_capacity(comp.len());
        let mut sub = AnalytMol::new();
        for &orig_i in &comp {
            let a = &mol.atoms[orig_i];
            let new_i = sub.add_atom(AnalytAtom {
                element: a.element.clone(),
                isotope: a.isotope,
                formal_charge: a.formal_charge,
                implicit_h: Some(mol.implicit_h_count(orig_i)),
                x: a.x,
                y: a.y,
                stereo_tag: a.stereo_tag,
                smiles_neighbor_order: Vec::new(),
            });
            map.insert(orig_i, new_i);
        }
        // Preserve SMILES neighbor order across component split (keeping bracket-H sentinel).
        for &orig_i in &comp {
            let new_i = map[&orig_i];
            let remapped: Vec<usize> = mol.atoms[orig_i]
                .smiles_neighbor_order
                .iter()
                .filter_map(|&nb| {
                    if nb == crate::chem_analyt::SMILES_BRACKET_H_SENTINEL {
                        Some(nb)
                    } else {
                        map.get(&nb).copied()
                    }
                })
                .collect();
            sub.atoms[new_i].smiles_neighbor_order = remapped;
        }
        for b in &mol.bonds {
            if let (Some(&na), Some(&nb)) = (map.get(&b.a), map.get(&b.b)) {
                sub.add_bond(AnalytBond {
                    a: na,
                    b: nb,
                    order: b.order,
                    aromatic: b.aromatic,
                    stereo: b.stereo,
                });
            }
        }
        out.push((sub, comp));
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct GnnAtomHit {
    mu: f64,
    sd: f64,
    is_novel: bool,
}

type GnnHitMap = HashMap<usize, GnnAtomHit>;

fn run_gnn_components_single(
    gnn: &NmrGnnEnsemble,
    mol: &AnalytMol,
    env: &TopologicalEnv,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    scaffolds: Option<&TrainScaffoldTable>,
) -> Result<GnnHitMap, String> {
    if !gnn.weights_trained {
        return Err("custom GNN bundle is untrained".to_string());
    }
    let mol_to_heavy: HashMap<usize, usize> = env
        .from_mol
        .iter()
        .enumerate()
        .map(|(hi, &mi)| (mi, hi))
        .collect();
    let all_in_domain = mol
        .atoms
        .iter()
        .all(|a| !is_metal_like(&a.element) && is_gnn_supported_element(&a.element))
        && mol.atoms.len() <= nmr_gnn::MAX_ATOMS
        && mol.bonds.len() <= nmr_gnn::MAX_BONDS;
    let is_c13 = nucleus == NmrNucleus::C13;
    let mut out = HashMap::new();
    if all_in_domain {
        let (preds, scaffold_hash) = gnn
            .predict_with_scaffold_hash(mol, solvent, is_c13, false)
            .map_err(|e| e.to_string())?;
        let is_novel = scaffolds.is_some_and(|st| st.is_novel_hash(scaffold_hash));
        for p in preds {
            validate_gnn_output(nucleus, p.mu_ppm, p.sd_ppm)?;
            if let Some(&hi) = mol_to_heavy.get(&p.mol_atom_idx) {
                out.insert(
                    hi,
                    GnnAtomHit {
                        mu: p.mu_ppm,
                        sd: p.sd_ppm,
                        is_novel,
                    },
                );
            }
        }
        return Ok(out);
    }
    for (sub, orig_indices) in gnn_eligible_components(mol) {
        let (preds, scaffold_hash) = gnn
            .predict_with_scaffold_hash(&sub, solvent, is_c13, false)
            .map_err(|e| e.to_string())?;
        let is_novel = scaffolds.is_some_and(|st| st.is_novel_hash(scaffold_hash));
        for p in preds {
            validate_gnn_output(nucleus, p.mu_ppm, p.sd_ppm)?;
            if let Some(&orig_atom) = orig_indices.get(p.mol_atom_idx) {
                if let Some(&hi) = mol_to_heavy.get(&orig_atom) {
                    out.insert(
                        hi,
                        GnnAtomHit {
                            mu: p.mu_ppm,
                            sd: p.sd_ppm,
                            is_novel,
                        },
                    );
                }
            }
        }
    }
    Ok(out)
}

fn run_gnn_components_both(
    gnn: &NmrGnnEnsemble,
    mol: &AnalytMol,
    env: &TopologicalEnv,
    solvent: Option<&str>,
    scaffolds: Option<&TrainScaffoldTable>,
) -> Result<(GnnHitMap, GnnHitMap), String> {
    if !gnn.weights_trained {
        return Err("custom GNN bundle is untrained".to_string());
    }
    let mol_to_heavy: HashMap<usize, usize> = env
        .from_mol
        .iter()
        .enumerate()
        .map(|(hi, &mi)| (mi, hi))
        .collect();
    let all_in_domain = mol
        .atoms
        .iter()
        .all(|a| !is_metal_like(&a.element) && is_gnn_supported_element(&a.element))
        && mol.atoms.len() <= nmr_gnn::MAX_ATOMS
        && mol.bonds.len() <= nmr_gnn::MAX_BONDS;
    let mut out_c = HashMap::new();
    let mut out_h = HashMap::new();
    if all_in_domain {
        let (c_preds, h_preds, scaffold_hash) = gnn
            .predict_both_with_scaffold_hash(mol, solvent, false)
            .map_err(|e| e.to_string())?;
        let is_novel = scaffolds.is_some_and(|st| st.is_novel_hash(scaffold_hash));
        for p in c_preds {
            validate_gnn_output(NmrNucleus::C13, p.mu_ppm, p.sd_ppm)?;
            if let Some(&hi) = mol_to_heavy.get(&p.mol_atom_idx) {
                out_c.insert(
                    hi,
                    GnnAtomHit {
                        mu: p.mu_ppm,
                        sd: p.sd_ppm,
                        is_novel,
                    },
                );
            }
        }
        for p in h_preds {
            validate_gnn_output(NmrNucleus::H1, p.mu_ppm, p.sd_ppm)?;
            if let Some(&hi) = mol_to_heavy.get(&p.mol_atom_idx) {
                out_h.insert(
                    hi,
                    GnnAtomHit {
                        mu: p.mu_ppm,
                        sd: p.sd_ppm,
                        is_novel,
                    },
                );
            }
        }
        return Ok((out_c, out_h));
    }
    for (sub, orig_indices) in gnn_eligible_components(mol) {
        let (c_preds, h_preds, scaffold_hash) = gnn
            .predict_both_with_scaffold_hash(&sub, solvent, false)
            .map_err(|e| e.to_string())?;
        let is_novel = scaffolds.is_some_and(|st| st.is_novel_hash(scaffold_hash));
        for p in c_preds {
            validate_gnn_output(NmrNucleus::C13, p.mu_ppm, p.sd_ppm)?;
            if let Some(&orig_atom) = orig_indices.get(p.mol_atom_idx) {
                if let Some(&hi) = mol_to_heavy.get(&orig_atom) {
                    out_c.insert(
                        hi,
                        GnnAtomHit {
                            mu: p.mu_ppm,
                            sd: p.sd_ppm,
                            is_novel,
                        },
                    );
                }
            }
        }
        for p in h_preds {
            validate_gnn_output(NmrNucleus::H1, p.mu_ppm, p.sd_ppm)?;
            if let Some(&orig_atom) = orig_indices.get(p.mol_atom_idx) {
                if let Some(&hi) = mol_to_heavy.get(&orig_atom) {
                    out_h.insert(
                        hi,
                        GnnAtomHit {
                            mu: p.mu_ppm,
                            sd: p.sd_ppm,
                            is_novel,
                        },
                    );
                }
            }
        }
    }
    Ok((out_c, out_h))
}

pub fn try_predict_nmr_with_options_and_scaffolds(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<NmrPrediction, String> {
    let sol_clean = solvent.map(str::trim).filter(|s| !s.is_empty());
    let sol_str = sol_clean.unwrap_or("unreported").to_string();
    let env = perceive_topological_env(mol);

    // Fail-closed validation of custom_hose in BOTH HoseOnly and Ensemble modes.
    let hose_tbl = match opts.mode {
        NmrPredictorMode::Additivity | NmrPredictorMode::GnnOnly => None,
        NmrPredictorMode::HoseOnly | NmrPredictorMode::Ensemble => {
            if let Some(ct) = opts.custom_hose {
                ct.validate()?;
                Some(ct)
            } else {
                try_embedded_hose_tables().ok()
            }
        }
    };

    // Fail-closed validation of custom_gnn.
    let gnn_opt: Option<&NmrGnnEnsemble> = match opts.mode {
        NmrPredictorMode::Additivity | NmrPredictorMode::HoseOnly => None,
        NmrPredictorMode::GnnOnly => {
            let g = match opts.custom_gnn {
                Some(cg) => {
                    if !cg.weights_trained {
                        return Err("custom GNN bundle is untrained".to_string());
                    }
                    cg
                }
                None => embedded_gnn_ensemble().map_err(|e| e.to_string())?,
            };
            Some(g)
        }
        NmrPredictorMode::Ensemble => match opts.custom_gnn {
            Some(cg) => {
                if !cg.weights_trained {
                    return Err("custom GNN bundle is untrained".to_string());
                }
                Some(cg)
            }
            None => embedded_gnn_ensemble().ok(),
        },
    };

    let canon_sol = match opts.mode {
        NmrPredictorMode::Additivity => None,
        _ => {
            let use_v0193 = gnn_opt.is_some_and(|g| g.uses_solvent_physics());
            canonical_hose_solvent_for_model(sol_clean, use_v0193)
        }
    };

    let scaffolds = match custom_scaffolds {
        Some(s) => Some(s),
        None => {
            if gnn_opt.is_some() {
                embedded_train_scaffolds()
            } else {
                None
            }
        }
    };
    let gnn_preds = match (opts.mode, gnn_opt) {
        (NmrPredictorMode::GnnOnly, Some(g)) => Some(run_gnn_components_single(
            g, mol, &env, nucleus, sol_clean, scaffolds,
        )?),
        (NmrPredictorMode::Ensemble, Some(g)) => {
            let res = run_gnn_components_single(g, mol, &env, nucleus, sol_clean, scaffolds);
            match res {
                Ok(m) => Some(m),
                Err(e) if opts.custom_gnn.is_some() => return Err(e),
                Err(_) => None,
            }
        }
        _ => None,
    };

    let calib = calibration_for_nucleus(gnn_opt, nucleus);
    build_signals(
        mol,
        &env,
        nucleus,
        &sol_str,
        canon_sol,
        opts.mode,
        hose_tbl,
        gnn_preds.as_ref(),
        calib,
    )
}

pub fn try_predict_nmr_both_with_options_and_scaffolds(
    mol: &AnalytMol,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<(NmrPrediction, NmrPrediction), String> {
    let sol_clean = solvent.map(str::trim).filter(|s| !s.is_empty());
    let sol_str = sol_clean.unwrap_or("unreported").to_string();
    let env = perceive_topological_env(mol);

    let hose_tbl = match opts.mode {
        NmrPredictorMode::Additivity | NmrPredictorMode::GnnOnly => None,
        NmrPredictorMode::HoseOnly | NmrPredictorMode::Ensemble => {
            if let Some(ct) = opts.custom_hose {
                ct.validate()?;
                Some(ct)
            } else {
                try_embedded_hose_tables().ok()
            }
        }
    };

    let gnn_opt: Option<&NmrGnnEnsemble> = match opts.mode {
        NmrPredictorMode::Additivity | NmrPredictorMode::HoseOnly => None,
        NmrPredictorMode::GnnOnly => {
            let g = match opts.custom_gnn {
                Some(cg) => {
                    if !cg.weights_trained {
                        return Err("custom GNN bundle is untrained".to_string());
                    }
                    cg
                }
                None => embedded_gnn_ensemble().map_err(|e| e.to_string())?,
            };
            Some(g)
        }
        NmrPredictorMode::Ensemble => match opts.custom_gnn {
            Some(cg) => {
                if !cg.weights_trained {
                    return Err("custom GNN bundle is untrained".to_string());
                }
                Some(cg)
            }
            None => embedded_gnn_ensemble().ok(),
        },
    };

    let canon_sol = match opts.mode {
        NmrPredictorMode::Additivity => None,
        _ => {
            let use_v0193 = gnn_opt.is_some_and(|g| g.uses_solvent_physics());
            canonical_hose_solvent_for_model(sol_clean, use_v0193)
        }
    };

    let scaffolds = match custom_scaffolds {
        Some(s) => Some(s),
        None => {
            if gnn_opt.is_some() {
                embedded_train_scaffolds()
            } else {
                None
            }
        }
    };
    let (gnn_c, gnn_h) = match (opts.mode, gnn_opt) {
        (NmrPredictorMode::GnnOnly, Some(g)) => {
            let (c, h) = run_gnn_components_both(g, mol, &env, sol_clean, scaffolds)?;
            (Some(c), Some(h))
        }
        (NmrPredictorMode::Ensemble, Some(g)) => {
            match run_gnn_components_both(g, mol, &env, sol_clean, scaffolds) {
                Ok((c, h)) => (Some(c), Some(h)),
                Err(e) if opts.custom_gnn.is_some() => return Err(e),
                Err(_) => (None, None),
            }
        }
        _ => (None, None),
    };

    let c13 = build_signals(
        mol,
        &env,
        NmrNucleus::C13,
        &sol_str,
        canon_sol,
        opts.mode,
        hose_tbl,
        gnn_c.as_ref(),
        calibration_for_nucleus(gnn_opt, NmrNucleus::C13),
    )?;
    let h1 = build_signals(
        mol,
        &env,
        NmrNucleus::H1,
        &sol_str,
        canon_sol,
        opts.mode,
        hose_tbl,
        gnn_h.as_ref(),
        calibration_for_nucleus(gnn_opt, NmrNucleus::H1),
    )?;
    Ok((c13, h1))
}

pub fn predict_nmr_both_with_options_and_scaffolds(
    mol: &AnalytMol,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> (NmrPrediction, NmrPrediction) {
    try_predict_nmr_both_with_options_and_scaffolds(mol, solvent, opts, custom_scaffolds)
        .unwrap_or_else(|_| {
            let add_opts = NmrPredictOptions {
                mode: NmrPredictorMode::Additivity,
                custom_hose: None,
                custom_gnn: None,
            };
            (
                predict_additivity_only(mol, NmrNucleus::C13, solvent, &add_opts),
                predict_additivity_only(mol, NmrNucleus::H1, solvent, &add_opts),
            )
        })
}

fn predict_additivity_only(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    _opts: &NmrPredictOptions<'_>,
) -> NmrPrediction {
    let sol_str = solvent
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unreported")
        .to_string();
    let env = perceive_topological_env(mol);
    build_signals(
        mol,
        &env,
        nucleus,
        &sol_str,
        None,
        NmrPredictorMode::Additivity,
        None,
        None,
        calibration_for_nucleus(None, nucleus),
    )
    .unwrap_or(NmrPrediction {
        nucleus,
        signals: Vec::new(),
        solvent: sol_str,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_signals(
    _mol: &AnalytMol,
    env: &TopologicalEnv,
    nucleus: NmrNucleus,
    solvent: &str,
    canon_sol: Option<&'static str>,
    mode: NmrPredictorMode,
    hose_tbl: Option<&OnmrTables>,
    gnn_preds: Option<&HashMap<usize, GnnAtomHit>>,
    calib: NucleusCalib,
) -> Result<NmrPrediction, String> {
    let n = env.atoms.len();
    let exchanging = is_exchanging_solvent(solvent);
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let a = &env.atoms[i];
        let is_xh = nucleus == NmrNucleus::H1 && !matches!(a.element.as_str(), "C" | "P");
        let include = match nucleus {
            NmrNucleus::C13 => a.element == "C",
            NmrNucleus::H1 => {
                a.h_count > 0
                    && matches!(a.element.as_str(), "C" | "N" | "O" | "S" | "P")
                    && !(is_xh && exchanging)
            }
        };
        if include {
            groups.entry(env.symmetry_class[i]).or_default().push(i);
        }
    }

    let mut signals = Vec::new();
    for atom_group in groups.into_values() {
        let rep = atom_group[0];
        let a = &env.atoms[rep];
        let total_nuclei = match nucleus {
            NmrNucleus::C13 => atom_group.len(),
            NmrNucleus::H1 => atom_group
                .iter()
                .map(|&idx| usize::from(env.atoms[idx].h_count))
                .sum(),
        };
        let codes = all_hose_codes(env, rep);
        let top_code = codes.last().cloned().unwrap_or_default();
        let top_hash = format!("{:08x}", fnv1a_code_hash(nucleus, &top_code));
        let is_xh = nucleus == NmrNucleus::H1 && !matches!(a.element.as_str(), "C" | "P");
        let broad = is_xh;
        let s_novel_mult = if is_xh {
            calib.s_novel_xh
        } else {
            calib.s_novel_ch
        };

        let (add_mu, add_sd) = additivity_estimate(env, rep, nucleus);
        let for_fusion = mode == NmrPredictorMode::Ensemble;
        let hose_hit = hose_tbl.and_then(|t| {
            let hit = lookup_hose_table(t, nucleus, &codes, canon_sol, for_fusion)?;
            if for_fusion {
                if hit.level < 4 || hit.count < 2 {
                    return None;
                }
                if is_xh && (canon_sol.is_none() || !hit.from_solvent) {
                    return None;
                }
            }
            Some(hit)
        });

        // Average GNN predictions across symmetry-equivalent atoms in the group.
        let gnn_hit: Option<GnnAtomHit> = gnn_preds.and_then(|m| {
            let mut sum_mu = 0.0;
            let mut sum_sd = 0.0;
            let mut cnt = 0usize;
            let mut any_novel = false;
            for &idx in &atom_group {
                if let Some(h) = m.get(&idx) {
                    sum_mu += h.mu;
                    sum_sd += h.sd;
                    any_novel |= h.is_novel;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                Some(GnnAtomHit {
                    mu: sum_mu / cnt as f64,
                    sd: sum_sd / cnt as f64,
                    is_novel: any_novel,
                })
            } else {
                None
            }
        });

        let is_ph = nucleus == NmrNucleus::H1 && a.element == "P";
        let (shift_ppm, sd_ppm, sphere_level, source, sig_solvent) = match (mode, gnn_hit, hose_hit)
        {
            (_, _, _) if is_ph => (add_mu, add_sd, 0, ShiftSource::Additivity, None),
            (NmrPredictorMode::Additivity, _, _) => {
                (add_mu, add_sd, 0, ShiftSource::Additivity, None)
            }
            (NmrPredictorMode::HoseOnly, _, Some(hh)) => (
                hh.shift_ppm,
                empirical_bayes_hose_sd(nucleus, hh.level, hh.sd_raw_ppm, hh.count),
                hh.level,
                ShiftSource::Hose,
                if hh.from_solvent {
                    canon_sol.map(ToString::to_string)
                } else {
                    None
                },
            ),
            (NmrPredictorMode::HoseOnly, _, None) => {
                (add_mu, add_sd, 0, ShiftSource::Additivity, None)
            }
            (NmrPredictorMode::GnnOnly, Some(gh), _) => {
                let sd_g = (gh.sd * calib.gnn_sd_scale).clamp(1e-4, 100.0);
                let sd_final = if gh.is_novel {
                    sd_g * s_novel_mult
                } else {
                    sd_g
                };
                (gh.mu, sd_final, 0, ShiftSource::Gnn, None)
            }
            (NmrPredictorMode::GnnOnly, None, _) => {
                (add_mu, add_sd, 0, ShiftSource::Additivity, None)
            }
            (NmrPredictorMode::Ensemble, Some(gh), Some(hh)) => {
                // Exact Spec 26 §3.1 inverse-variance fusion equation.
                let sd_g = (gh.sd * calib.gnn_sd_scale).clamp(1e-4, 100.0);
                let inv_g = 1.0 / (sd_g * sd_g);
                let var_h_eff =
                    empirical_bayes_hose_var(nucleus, hh.level, hh.sd_raw_ppm, hh.count);
                let inv_h = 1.0 / var_h_eff.clamp(1e-6, 1e4);
                let denom = inv_g + inv_h;
                let w_g = inv_g / denom;
                let w_h = 1.0 - w_g;
                let mu = w_g * gh.mu + w_h * hh.shift_ppm;
                let diff = gh.mu - hh.shift_ppm;
                let sd_base = (1.0 / denom + calib.disagree_scale * w_g * w_h * diff * diff)
                    .max(1e-8)
                    .sqrt()
                    * calib.s_hose_hit;
                let sd_final = if gh.is_novel {
                    sd_base * s_novel_mult
                } else {
                    sd_base
                };
                (
                    mu,
                    sd_final,
                    hh.level,
                    ShiftSource::Ensemble,
                    if hh.from_solvent {
                        canon_sol.map(ToString::to_string)
                    } else {
                        None
                    },
                )
            }
            (NmrPredictorMode::Ensemble, Some(gh), None) => {
                let sd_g = (gh.sd * calib.gnn_sd_scale).clamp(1e-4, 100.0);
                let sd_final = if gh.is_novel {
                    sd_g * s_novel_mult
                } else {
                    sd_g
                };
                (gh.mu, sd_final, 0, ShiftSource::Gnn, None)
            }
            (NmrPredictorMode::Ensemble, None, Some(hh)) => (
                hh.shift_ppm,
                empirical_bayes_hose_sd(nucleus, hh.level, hh.sd_raw_ppm, hh.count),
                hh.level,
                ShiftSource::Hose,
                if hh.from_solvent {
                    canon_sol.map(ToString::to_string)
                } else {
                    None
                },
            ),
            (NmrPredictorMode::Ensemble, None, None) => {
                (add_mu, add_sd, 0, ShiftSource::Additivity, None)
            }
        };

        let couplings = if nucleus == NmrNucleus::H1 && !broad {
            estimate_h1_couplings(_mol, env, rep)
        } else {
            Vec::new()
        };
        let multiplet_lines = if nucleus == NmrNucleus::H1 && !broad {
            compute_multiplet_lines(&couplings, total_nuclei)
        } else {
            vec![MultipletLine {
                offset_hz: 0.0,
                intensity: total_nuclei.max(1) as f64,
            }]
        };

        let group_label = match (a.element.as_str(), a.h_count) {
            (el, 0) => el.to_string(),
            (el, 1) => format!("{el}H"),
            (el, h) => format!("{el}H{h}"),
        };
        let used_code = codes.get(sphere_level).cloned().unwrap_or(top_code);
        let mol_atoms: Vec<usize> = atom_group.iter().map(|&i| env.from_mol[i]).collect();

        // P2-15 sanity clamps (even when a custom ONMR table supplies out-of-range values).
        let (shift_ppm, sd_ppm) = match nucleus {
            NmrNucleus::C13 => (shift_ppm.clamp(-100.0, 300.0), sd_ppm.clamp(0.10, 25.0)),
            NmrNucleus::H1 => (shift_ppm.clamp(-20.0, 25.0), sd_ppm.clamp(0.02, 5.0)),
        };

        signals.push(NmrSignal {
            atoms: mol_atoms,
            shift_ppm,
            nuclei: total_nuclei,
            couplings,
            multiplet_lines,
            broad,
            sd_ppm,
            sphere_level,
            group_label,
            hose_hash: top_hash,
            hose_code: used_code,
            solvent: sig_solvent,
            source,
        });
    }

    // Sort signals descending (standard NMR downfield -> upfield convention).
    signals.sort_by(|a, b| b.shift_ppm.total_cmp(&a.shift_ppm));
    Ok(NmrPrediction {
        nucleus,
        signals,
        solvent: solvent.to_string(),
    })
}

/// Literature empirical additivity estimate (Grant & Paul 1964, Lindeman & Adams 1971,
/// Dorman/Jautelat/Roberts 1971, Pretsch/Bühlmann/Badertscher 2009).
///
/// Strictly Kekulé- and atom-order-invariant: inspects only normalized bond marks
/// (`"*"`, `"="`, `"%"`, `""`, `"~"`, `"^"`), aromaticity flags, element symbols,
/// formal charges, H counts, and canonical graph distances.
fn predict_ridge_additivity(
    env: &TopologicalEnv,
    idx: usize,
    nucleus: NmrNucleus,
) -> Option<(f64, f64)> {
    let head = classify_additivity_head(env, idx, nucleus)?;
    let feats = extract_additivity_features(env, idx, head);
    let (intercept, weights, sd): (f64, &[f64], f64) = match head {
        AdditivityHead::C13Sp3 => (RIDGE_INTERCEPT_C13SP3, &RIDGE_WEIGHTS_C13SP3, 3.5),
        AdditivityHead::C13Alkene => (RIDGE_INTERCEPT_C13ALKENE, &RIDGE_WEIGHTS_C13ALKENE, 4.5),
        AdditivityHead::C13CarbonylImine => (
            RIDGE_INTERCEPT_C13CARBONYLIMINE,
            &RIDGE_WEIGHTS_C13CARBONYLIMINE,
            4.0,
        ),
        AdditivityHead::C13Aromatic => {
            (RIDGE_INTERCEPT_C13AROMATIC, &RIDGE_WEIGHTS_C13AROMATIC, 4.5)
        }
        AdditivityHead::C13Sp => (RIDGE_INTERCEPT_C13SP, &RIDGE_WEIGHTS_C13SP, 4.0),
        AdditivityHead::H1Sp3CH => (RIDGE_INTERCEPT_H1SP3CH, &RIDGE_WEIGHTS_H1SP3CH, 0.35),
        AdditivityHead::H1AlkeneCH => (RIDGE_INTERCEPT_H1ALKENECH, &RIDGE_WEIGHTS_H1ALKENECH, 0.35),
        AdditivityHead::H1AromaticCH => (
            RIDGE_INTERCEPT_H1AROMATICCH,
            &RIDGE_WEIGHTS_H1AROMATICCH,
            0.35,
        ),
        AdditivityHead::H1AldehydeAlkyneCH => (
            RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH,
            &RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH,
            0.35,
        ),
    };
    let raw = dot_linear(intercept, weights, &feats);
    let clamped = match nucleus {
        NmrNucleus::C13 => raw.clamp(-10.0, 240.0),
        NmrNucleus::H1 => raw.clamp(-2.0, 16.0),
    };
    Some((clamped, sd))
}

fn additivity_estimate(env: &TopologicalEnv, idx: usize, nucleus: NmrNucleus) -> (f64, f64) {
    let a = &env.atoms[idx];
    let nbs = &env.edges[idx];
    // General 9-head Pretsch-basis linear Ridge + Huber IRLS model (strictly Kekulé-
    // and atom-order-invariant, zero per-molecule overrides), fit on NMRShiftDB2
    // Open Content Data 80% scaffold training split.
    if let Some(pred) = predict_ridge_additivity(env, idx, nucleus) {
        return pred;
    }
    // Clean general fallbacks strictly for exchangeable protons, TMS/Si-CH3 anchor,
    // imine C=N-H, and unmodeled heteroatom/metal-coordinated atoms outside the 9 heads.
    let is_dbl = |e: &EnvEdge| e.mark == "=";
    let is_tri = |e: &EnvEdge| e.mark == "%";
    let has_dbl_o = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "O");
    let has_dbl_s = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "S");
    let has_dbl_n = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "N");
    let has_dbl_c = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "C");
    let has_triple = nbs.iter().any(is_tri);

    match nucleus {
        NmrNucleus::C13 => {
            if env.aromatic[idx] {
                (128.0, 4.5)
            } else if has_dbl_o || has_dbl_s {
                (180.0, 4.5)
            } else if has_dbl_n {
                (158.0, 4.5)
            } else if has_triple {
                (90.0, 4.5)
            } else if has_dbl_c {
                (130.0, 4.5)
            } else if a.h_count == 3 && nbs.iter().any(|e| env.atoms[e.to].element == "Si") {
                (0.0, 3.0)
            } else if a.h_count >= 3 {
                (6.0, 12.0)
            } else if a.h_count == 2 {
                (18.0, 12.0)
            } else if a.h_count == 1 {
                (28.0, 12.0)
            } else {
                (40.0, 12.0)
            }
        }
        NmrNucleus::H1 => {
            if a.element == "O" {
                let on_acid = nbs.iter().any(|e| {
                    env.atoms[e.to].element == "C"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "O")
                });
                let on_arom = nbs.iter().any(|e| env.aromatic[e.to]);
                let shift = if on_acid {
                    11.5
                } else if on_arom {
                    5.8
                } else {
                    2.6
                };
                return (shift, 0.45);
            }
            if a.element == "N" {
                let on_co = nbs.iter().any(|e| {
                    env.atoms[e.to].element == "C"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "O")
                });
                return (if on_co { 7.4 } else { 2.1 }, 0.45);
            }
            if a.element == "S" {
                return (1.6, 0.40);
            }
            if a.element == "P" {
                return (6.80, 0.35);
            }
            if a.element == "C"
                && a.h_count == 3
                && nbs.len() == 1
                && env.atoms[nbs[0].to].element == "Si"
            {
                return (0.00, 0.25);
            }
            if env.aromatic[idx] {
                (7.30, 0.40)
            } else if has_dbl_o {
                (9.80, 0.40)
            } else if has_dbl_n {
                (8.20, 0.40)
            } else if has_triple {
                (2.40, 0.40)
            } else if has_dbl_c {
                (5.60, 0.40)
            } else if a.element == "C"
                && nbs.iter().any(|e| {
                    let el = env.atoms[e.to].element.as_str();
                    el != "H" && (!is_in_additivity_basis(el) || el == "Si")
                })
            {
                if a.h_count >= 3 {
                    (1.3, 0.8)
                } else if a.h_count == 2 {
                    (1.8, 0.8)
                } else {
                    (2.2, 0.8)
                }
            } else {
                (2.00, 0.40)
            }
        }
    }
}

fn in_small_ring(env: &TopologicalEnv, start: usize, target_len: usize) -> bool {
    // BFS checking if start lies on a cycle of exact length `target_len`.
    for e in &env.edges[start] {
        let nb = e.to;
        let mut dist = vec![usize::MAX; env.atoms.len()];
        let mut q = VecDeque::new();
        dist[nb] = 1;
        q.push_back(nb);
        while let Some(u) = q.pop_front() {
            if dist[u] >= target_len {
                continue;
            }
            for e2 in &env.edges[u] {
                if u == nb && e2.to == start {
                    continue;
                }
                if e2.to == start {
                    if dist[u] + 1 == target_len {
                        return true;
                    }
                    continue;
                }
                if dist[e2.to] == usize::MAX {
                    dist[e2.to] = dist[u] + 1;
                    q.push_back(e2.to);
                }
            }
        }
    }
    false
}

#[inline]
fn is_in_additivity_basis(el: &str) -> bool {
    matches!(
        el,
        "C" | "H" | "N" | "O" | "S" | "P" | "F" | "Cl" | "Br" | "I" | "Si" | "B"
    )
}

fn shared_ring_atoms(
    env: &TopologicalEnv,
    start: usize,
    lengths: &[usize],
    arom_only: bool,
) -> Vec<bool> {
    let n = env.atoms.len();
    let max_len = *lengths.iter().max().unwrap_or(&6);
    let mut allowed = vec![false; n];
    allowed[start] = true;
    let mut path = Vec::with_capacity(max_len);
    let mut in_path = vec![false; n];
    path.push(start);
    in_path[start] = true;
    let steps = 0usize;

    struct RingDfsCtx<'a> {
        env: &'a TopologicalEnv,
        start: usize,
        lengths: &'a [usize],
        max_len: usize,
        arom_only: bool,
        path: Vec<usize>,
        in_path: Vec<bool>,
        allowed: Vec<bool>,
        steps: usize,
    }

    fn dfs(ctx: &mut RingDfsCtx<'_>, cur: usize) {
        if ctx.steps > 4096 {
            return;
        }
        ctx.steps += 1;
        let len = ctx.path.len();
        for e in &ctx.env.edges[cur] {
            if ctx.arom_only && (!ctx.env.aromatic[e.to] || e.mark != "*") {
                continue;
            }
            if e.to == ctx.start && ctx.lengths.contains(&len) {
                for &v in &ctx.path {
                    ctx.allowed[v] = true;
                }
                continue;
            }
            if len < ctx.max_len && !ctx.in_path[e.to] {
                ctx.in_path[e.to] = true;
                ctx.path.push(e.to);
                dfs(ctx, e.to);
                ctx.path.pop();
                ctx.in_path[e.to] = false;
            }
        }
    }

    let mut ctx = RingDfsCtx {
        env,
        start,
        lengths,
        max_len,
        arom_only,
        path,
        in_path,
        allowed,
        steps,
    };
    dfs(&mut ctx, start);
    ctx.allowed
}

fn same_ring_arom_distances(env: &TopologicalEnv, start: usize, max_d: usize) -> Vec<usize> {
    // True SSSR 5/6-ring-scoped BFS: strictly traverses aromatic bonds inside 5- or
    // 6-membered aromatic rings that contain `start`, preventing fused-ring leakage
    // (e.g., coumarin pyrone O/C=O into the benzene ring, quinoline N into C5..C8).
    let allowed = shared_ring_atoms(env, start, &[5, 6], true);
    let mut dist = vec![usize::MAX; env.atoms.len()];
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if dist[u] >= max_d {
            continue;
        }
        for e in &env.edges[u] {
            if !allowed[e.to] || !env.aromatic[e.to] || e.mark != "*" {
                continue;
            }
            if dist[e.to] == usize::MAX {
                dist[e.to] = dist[u] + 1;
                q.push_back(e.to);
            }
        }
    }
    dist
}

fn same_6ring_heavy_distances(env: &TopologicalEnv, start: usize, max_d: usize) -> Vec<usize> {
    // Ring-scoped BFS over 6-membered heavy-atom cycles containing `start` (ignoring
    // aromaticity flags so 2-pyrone/4-pyrone/coumarin/pyridone C=O stay ring-local).
    let allowed = shared_ring_atoms(env, start, &[6], false);
    let mut dist = vec![usize::MAX; env.atoms.len()];
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if dist[u] >= max_d {
            continue;
        }
        for e in &env.edges[u] {
            if !allowed[e.to] {
                continue;
            }
            if dist[e.to] == usize::MAX {
                dist[e.to] = dist[u] + 1;
                q.push_back(e.to);
            }
        }
    }
    dist
}

fn heavy_ring_distances(env: &TopologicalEnv, start: usize, max_d: usize) -> Vec<usize> {
    let mut dist = vec![usize::MAX; env.atoms.len()];
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if dist[u] >= max_d {
            continue;
        }
        for e in &env.edges[u] {
            if dist[e.to] == usize::MAX {
                dist[e.to] = dist[u] + 1;
                q.push_back(e.to);
            }
        }
    }
    dist
}

/// Kekulé- and atom-order-invariant sp3 13C chemical shift estimator
/// (Grant & Paul 1964, Lindeman & Adams 1971, Pretsch et al. 2009).
fn estimate_h1_couplings(mol: &AnalytMol, env: &TopologicalEnv, idx: usize) -> Vec<SpinCoupling> {
    // Phosphorus-bound 1H (e.g., phosphonate / H-phosphite P-H): large 1J_PH doublet (~690 Hz).
    if env.atoms[idx].element == "P" && env.atoms[idx].h_count > 0 {
        return vec![SpinCoupling {
            j_hz: 690.0,
            count: 1,
            coupled_atoms: vec![env.from_mol[idx]],
            kind: "1J_PH".to_string(),
        }];
    }

    let sym = env.symmetry_class[idx];
    let ez_map = mol.perceive_cip_stereo().bond_ez;
    let mut by_partner: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for e in &env.edges[idx] {
        let nb = e.to;
        if env.atoms[nb].element != "C" || env.atoms[nb].h_count == 0 {
            continue;
        }
        if env.symmetry_class[nb] == sym {
            continue;
        }
        by_partner
            .entry(env.symmetry_class[nb])
            .or_default()
            .push(nb);
    }

    let mut couplings = Vec::new();
    for (_psym, nbs) in by_partner {
        let p0 = nbs[0];
        let count: usize = nbs.iter().map(|&i| usize::from(env.atoms[i].h_count)).sum();
        if count == 0 {
            continue;
        }
        let is_dbl_pair = env.edges[idx]
            .iter()
            .any(|e| e.to == p0 && env.bonds[e.bond_idx].order == 2);
        let idx_is_alkene = env.edges[idx].iter().any(|e| {
            !env.aromatic[idx] && env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].element == "C"
        });
        let p0_is_alkene = env.edges[p0].iter().any(|e| {
            !env.aromatic[p0] && env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].element == "C"
        });

        let (j_hz, kind) = if env.aromatic[idx] && env.aromatic[p0] {
            (7.8, "3J_ortho")
        } else if is_dbl_pair {
            let b_st = env.edges[idx]
                .iter()
                .find(|e| e.to == p0)
                .map(|e| env.bonds[e.bond_idx].stereo)
                .unwrap_or(BondStereoTag::None);
            match b_st {
                BondStereoTag::Cis => (10.5, "3J_cis"),
                BondStereoTag::Trans => (15.0, "3J_trans"),
                _ => {
                    let dir_sign = |center: usize, other: usize| -> Option<i8> {
                        for e in &env.edges[center] {
                            if e.to == other {
                                continue;
                            }
                            let b = &env.bonds[e.bond_idx];
                            let raw = match b.stereo {
                                BondStereoTag::Slash => 1i8,
                                BondStereoTag::Backslash => -1i8,
                                _ => continue,
                            };
                            return Some(if b.a == center { raw } else { -raw });
                        }
                        None
                    };
                    match (dir_sign(idx, p0), dir_sign(p0, idx)) {
                        (Some(su), Some(sv)) if su == sv => (10.5, "3J_cis"),
                        (Some(su), Some(sv)) if su != sv => (15.0, "3J_trans"),
                        _ => {
                            let orig_bi = mol.bond_between(env.from_mol[idx], env.from_mol[p0]);
                            match orig_bi.and_then(|bi| ez_map.get(&bi).copied()) {
                                Some('Z') => (10.5, "3J_cis"),
                                Some('E') => (15.0, "3J_trans"),
                                _ => (15.0, "3J_trans"),
                            }
                        }
                    }
                }
            }
        } else if idx_is_alkene || p0_is_alkene {
            (6.8, "3J_vinyl")
        } else {
            (7.0, "3J_alkyl")
        };
        couplings.push(SpinCoupling {
            j_hz,
            count,
            coupled_atoms: nbs.into_iter().map(|i| env.from_mol[i]).collect(),
            kind: kind.to_string(),
        });
    }

    // Aromatic 4J_meta couplings (~2.0 Hz) between non-equivalent aromatic C-H protons
    // at topological distance 2 on the same 6-membered aromatic ring.
    if env.aromatic[idx] && in_small_ring(env, idx, 6) {
        let dist = heavy_ring_distances(env, idx, 2);
        let mut meta_by_sym: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (other, &d) in dist.iter().enumerate() {
            if d == 2
                && other != idx
                && env.aromatic[other]
                && env.atoms[other].element == "C"
                && env.atoms[other].h_count > 0
                && env.symmetry_class[other] != sym
                && in_small_ring(env, other, 6)
            {
                // Verify both lie on a common 6-membered ring path of length 2.
                let shares_6_ring = env.edges[idx]
                    .iter()
                    .any(|e| env.aromatic[e.to] && env.edges[e.to].iter().any(|e2| e2.to == other));
                if shares_6_ring {
                    meta_by_sym
                        .entry(env.symmetry_class[other])
                        .or_default()
                        .push(other);
                }
            }
        }
        for (_msym, mnbs) in meta_by_sym {
            let count: usize = mnbs
                .iter()
                .map(|&i| usize::from(env.atoms[i].h_count))
                .sum();
            if count > 0 {
                couplings.push(SpinCoupling {
                    j_hz: 2.0,
                    count,
                    coupled_atoms: mnbs.into_iter().map(|i| env.from_mol[i]).collect(),
                    kind: "4J_meta".to_string(),
                });
            }
        }
    }

    // Merge couplings within 0.6 Hz into a single averaged J with combined multiplicity.
    couplings.sort_by(|a, b| b.j_hz.total_cmp(&a.j_hz));
    let mut merged: Vec<SpinCoupling> = Vec::with_capacity(couplings.len());
    for c in couplings {
        if let Some(prev) = merged.last_mut() {
            if (prev.j_hz - c.j_hz).abs() <= 0.6 {
                let total_cnt = prev.count + c.count;
                prev.j_hz =
                    (prev.j_hz * prev.count as f64 + c.j_hz * c.count as f64) / total_cnt as f64;
                prev.count = total_cnt;
                for ca in c.coupled_atoms {
                    if !prev.coupled_atoms.contains(&ca) {
                        prev.coupled_atoms.push(ca);
                    }
                }
                continue;
            }
        }
        merged.push(c);
    }
    merged
}

pub fn multiplicity_string(s: &NmrSignal) -> String {
    if s.broad {
        return "br s".to_string();
    }
    if s.couplings.is_empty() {
        return "s".to_string();
    }
    let mut parts = Vec::new();
    for c in &s.couplings {
        let token = match c.count {
            0 => continue,
            1 => "d",
            2 => "t",
            3 => "q",
            4 => "quin",
            5 => "sext",
            6 => "sept",
            _ => "m",
        };
        parts.push(token);
    }
    if parts.is_empty() {
        "s".to_string()
    } else {
        parts.join("")
    }
}

pub fn signal_quality(s: &NmrSignal, nucleus: NmrNucleus) -> ShiftQuality {
    if s.source == ShiftSource::Additivity {
        return ShiftQuality::Rough;
    }
    let (good, med) = match nucleus {
        NmrNucleus::C13 => (1.5, 3.0),
        NmrNucleus::H1 => (0.15, 0.30),
    };
    if s.sd_ppm <= good {
        ShiftQuality::Good
    } else if s.sd_ppm <= med {
        ShiftQuality::Medium
    } else {
        ShiftQuality::Rough
    }
}

pub fn acs_report_text(p: &NmrPrediction, mhz_1h: f64, solvent: &str) -> String {
    let (nuc_label, nuc_mhz) = match p.nucleus {
        NmrNucleus::H1 => ("¹H", mhz_1h.round() as u32),
        NmrNucleus::C13 => ("¹³C", (mhz_1h * 0.251_449_53).round() as u32),
    };
    let sol = if solvent.trim().is_empty() {
        "neat"
    } else {
        solvent.trim()
    };
    let mut items = Vec::with_capacity(p.signals.len());
    for s in &p.signals {
        match p.nucleus {
            NmrNucleus::H1 => {
                let mult = multiplicity_string(s);
                let mut desc = format!("{:.2} ({mult}", s.shift_ppm);
                if !s.couplings.is_empty() && !s.broad && mult != "m" {
                    let js: Vec<String> = s
                        .couplings
                        .iter()
                        .map(|c| format!("{:.1}", c.j_hz))
                        .collect();
                    desc.push_str(&format!(", J = {} Hz", js.join(", ")));
                }
                desc.push_str(&format!(", {}H)", s.nuclei));
                items.push(desc);
            }
            NmrNucleus::C13 => {
                items.push(format!("{:.1}", s.shift_ppm));
            }
        }
    }
    format!(
        "{nuc_label} NMR ({nuc_mhz} MHz, {sol}) δ {}.",
        items.join(", ")
    )
}

pub fn details_table_tsv(p: &NmrPrediction) -> String {
    let mut out = match p.nucleus {
        NmrNucleus::H1 => String::from(
            "Group\tδ (ppm)\tMultiplicity\tJ (Hz)\tIntegral\tSpheres matched\tMeasured in\tSpread (ppm)\tQuality\tSource\n",
        ),
        NmrNucleus::C13 => String::from(
            "Group\tδ (ppm)\tCarbons\tSpheres matched\tMeasured in\tSpread (ppm)\tQuality\tSource\n",
        ),
    };
    let prec = match p.nucleus {
        NmrNucleus::H1 => 2,
        NmrNucleus::C13 => 1,
    };
    for s in &p.signals {
        let measured_in = match s.source {
            ShiftSource::Gnn | ShiftSource::Additivity => "-",
            ShiftSource::Hose | ShiftSource::Ensemble => {
                s.solvent.as_deref().unwrap_or("any solvent")
            }
        };
        let q = signal_quality(s, p.nucleus).as_str();
        match p.nucleus {
            NmrNucleus::H1 => {
                let mult = multiplicity_string(s);
                let js = if s.couplings.is_empty() || s.broad || mult == "m" {
                    "-".to_string()
                } else {
                    s.couplings
                        .iter()
                        .map(|c| format!("{:.1}", c.j_hz))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                out.push_str(&format!(
                    "{}\t{:.prec$}\t{mult}\t{js}\t{}\t{}\t{measured_in}\t{:.prec$}\t{q}\t{}\n",
                    s.group_label,
                    s.shift_ppm,
                    s.nuclei,
                    s.sphere_level,
                    s.sd_ppm,
                    s.source.as_str(),
                    prec = prec
                ));
            }
            NmrNucleus::C13 => {
                out.push_str(&format!(
                    "{}\t{:.prec$}\t{}\t{}\t{measured_in}\t{:.prec$}\t{q}\t{}\n",
                    s.group_label,
                    s.shift_ppm,
                    s.nuclei,
                    s.sphere_level,
                    s.sd_ppm,
                    s.source.as_str(),
                    prec = prec
                ));
            }
        }
    }
    out
}

// ============================================================================
// Pretsch-Basis Linear Ridge Additivity Model (strictly Kekulé- and atom-order-invariant)
//
// Provenance (open standards & peer-reviewed literature):
// - Grant & Paul (1964) J. Am. Chem. Soc. 86, 2984-2990.
// - Lindeman & Adams (1971) Anal. Chem. 43, 1245-1252.
// - Pascual, Meier & Simon (1966) Helv. Chim. Acta 49, 164-168.
// - Pretsch, Bühlmann & Badertscher (2009) Structure Determination of Organic Compounds.
// - Weights fit via L2-regularized Ridge + Huber IRLS (5-fold CV inside train)
//   strictly on the public NMRShiftDB2 Open Content Data 80% scaffold training split.
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdditivityHead {
    C13Sp3,
    C13Alkene,
    C13CarbonylImine,
    C13Aromatic,
    C13Sp,
    H1Sp3CH,
    H1AlkeneCH,
    H1AromaticCH,
    H1AldehydeAlkyneCH,
}

impl AdditivityHead {
    pub const ALL: [AdditivityHead; 9] = [
        Self::C13Sp3,
        Self::C13Alkene,
        Self::C13CarbonylImine,
        Self::C13Aromatic,
        Self::C13Sp,
        Self::H1Sp3CH,
        Self::H1AlkeneCH,
        Self::H1AromaticCH,
        Self::H1AldehydeAlkyneCH,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::C13Sp3 => "C13Sp3",
            Self::C13Alkene => "C13Alkene",
            Self::C13CarbonylImine => "C13CarbonylImine",
            Self::C13Aromatic => "C13Aromatic",
            Self::C13Sp => "C13Sp",
            Self::H1Sp3CH => "H1Sp3CH",
            Self::H1AlkeneCH => "H1AlkeneCH",
            Self::H1AromaticCH => "H1AromaticCH",
            Self::H1AldehydeAlkyneCH => "H1AldehydeAlkyneCH",
        }
    }

    pub fn n_features(self) -> usize {
        match self {
            Self::C13Sp3 | Self::H1Sp3CH => 508,
            Self::C13Aromatic | Self::H1AromaticCH => 522,
            Self::C13Alkene | Self::H1AlkeneCH => 188,
            Self::C13CarbonylImine => 170,
            Self::C13Sp | Self::H1AldehydeAlkyneCH => 150,
        }
    }
}

pub fn classify_additivity_head(
    env: &TopologicalEnv,
    idx: usize,
    nucleus: NmrNucleus,
) -> Option<AdditivityHead> {
    let a = &env.atoms[idx];
    if a.element != "C" {
        return None;
    }
    if nucleus == NmrNucleus::H1 && a.h_count == 0 {
        return None;
    }
    let nbs = &env.edges[idx];
    // Skip metal-coordinated, η-hapto, or out-of-basis heavy-atom carbons (fall back safely).
    if env.eta_metal[idx].is_some()
        || !is_in_additivity_basis(&a.element)
        || nbs.iter().any(|e| {
            let el = env.atoms[e.to].element.as_str();
            is_metal_like(el)
                || !is_in_additivity_basis(el)
                || (el != "H" && pretsch_group_id(env, e.to).is_none())
        })
    {
        return None;
    }
    let is_dbl_osn = nbs
        .iter()
        .any(|e| e.mark == "=" && matches!(env.atoms[e.to].element.as_str(), "O" | "S" | "N"));
    let is_triple = nbs.iter().any(|e| e.mark == "%");
    let is_alkene = nbs
        .iter()
        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
        || (!env.aromatic[idx]
            && nbs
                .iter()
                .any(|e| e.mark == "*" && env.atoms[e.to].element == "C"));

    match nucleus {
        NmrNucleus::C13 => {
            if env.aromatic[idx] {
                Some(AdditivityHead::C13Aromatic)
            } else if is_dbl_osn {
                Some(AdditivityHead::C13CarbonylImine)
            } else if is_triple {
                Some(AdditivityHead::C13Sp)
            } else if is_alkene {
                Some(AdditivityHead::C13Alkene)
            } else {
                Some(AdditivityHead::C13Sp3)
            }
        }
        NmrNucleus::H1 => {
            if env.aromatic[idx] {
                Some(AdditivityHead::H1AromaticCH)
            } else if is_dbl_osn || is_triple {
                // Keep textbook rules for imine C=N-H? Only include aldehyde (C=O) and alkyne (C#C).
                let is_ald = nbs
                    .iter()
                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "O");
                let is_alk = nbs
                    .iter()
                    .any(|e| e.mark == "%" && env.atoms[e.to].element == "C");
                if is_ald || is_alk {
                    Some(AdditivityHead::H1AldehydeAlkyneCH)
                } else {
                    None
                }
            } else if is_alkene {
                Some(AdditivityHead::H1AlkeneCH)
            } else {
                Some(AdditivityHead::H1Sp3CH)
            }
        }
    }
}

#[inline]
fn env_is_carbonyl_c(env: &TopologicalEnv, u: usize) -> bool {
    env.atoms[u].element == "C"
        && env.edges[u]
            .iter()
            .any(|e| e.mark == "=" && env.atoms[e.to].element == "O")
}

#[inline]
fn env_is_thiocarbonyl_c(env: &TopologicalEnv, u: usize) -> bool {
    env.atoms[u].element == "C"
        && env.edges[u]
            .iter()
            .any(|e| e.mark == "=" && env.atoms[e.to].element == "S")
}

/// Smallest cycle containing `start` (up to `max_len`), plus count of distinct edges of `start`
/// participating in a cycle of size <= 7 (proxy for ring membership / bridgehead).
fn env_ring_info(env: &TopologicalEnv, start: usize) -> (bool, [bool; 5], usize) {
    let mut sizes = [false; 5]; // 3, 4, 5, 6, 7+
    let mut ring_edge_count = 0usize;
    let n = env.atoms.len();
    for e0 in &env.edges[start] {
        let nb = e0.to;
        let mut dist = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[nb] = 1;
        q.push_back(nb);
        let mut min_cycle = usize::MAX;
        while let Some(u) = q.pop_front() {
            if dist[u] >= 8 {
                continue;
            }
            for e in &env.edges[u] {
                if u == nb && e.to == start {
                    continue;
                }
                if e.to == start {
                    let cyc = dist[u] + 1;
                    if cyc < min_cycle {
                        min_cycle = cyc;
                    }
                    match cyc {
                        3 => sizes[0] = true,
                        4 => sizes[1] = true,
                        5 => sizes[2] = true,
                        6 => sizes[3] = true,
                        _ => sizes[4] = true,
                    }
                    continue;
                }
                if dist[e.to] == usize::MAX {
                    dist[e.to] = dist[u] + 1;
                    q.push_back(e.to);
                }
            }
        }
        if min_cycle != usize::MAX {
            ring_edge_count += 1;
        }
    }
    let in_ring = sizes.iter().any(|&x| x);
    (in_ring, sizes, ring_edge_count)
}

/// 36 standard Pretsch chemical group classes (purely Kekulé-invariant via `TopologicalEnv`).
#[inline]
fn pretsch_group_id(env: &TopologicalEnv, u: usize) -> Option<usize> {
    let a = &env.atoms[u];
    let nbs = &env.edges[u];
    match a.element.as_str() {
        "C" => {
            if env.aromatic[u] {
                let arom_deg = nbs.iter().filter(|e| env.aromatic[e.to]).count();
                if arom_deg >= 3 {
                    Some(8) // arom_C_bh
                } else if in_small_ring(env, u, 5) && !in_small_ring(env, u, 6) {
                    Some(7) // arom_C_5
                } else {
                    Some(6) // arom_C_6
                }
            } else if nbs.iter().any(|e| e.mark == "%") {
                if nbs
                    .iter()
                    .any(|e| e.mark == "%" && env.atoms[e.to].element == "N")
                {
                    Some(15) // nitrile_CN
                } else {
                    Some(5) // alkyne_C
                }
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "S")
            {
                Some(14) // cs_thio
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O")
            {
                let n_o_sgl = nbs
                    .iter()
                    .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "O")
                    .count();
                let n_n_sgl = nbs
                    .iter()
                    .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                    .count();
                if n_n_sgl >= 2 || (n_n_sgl >= 1 && n_o_sgl >= 1) {
                    Some(13) // carbamate/urea
                } else if n_n_sgl == 1 {
                    Some(12) // amide
                } else if n_o_sgl >= 1 {
                    Some(11) // acid/ester
                } else if a.h_count >= 1 {
                    Some(10) // aldehyde
                } else {
                    Some(9) // ketone
                }
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "N")
            {
                Some(16) // imine/oxime
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            {
                Some(4) // alkene_C
            } else {
                match a.h_count {
                    3 | 4 => Some(0), // sp3_CH3
                    2 => Some(1),     // sp3_CH2
                    1 => Some(2),     // sp3_CH
                    _ => Some(3),     // sp3_C4
                }
            }
        }
        "O" => {
            if nbs.len() == 1 && a.h_count >= 1 {
                Some(17) // OH
            } else if nbs.len() == 2 && nbs.iter().any(|e| env_is_carbonyl_c(env, e.to)) {
                Some(20) // OCOR ester
            } else if nbs.iter().any(|e| env.aromatic[e.to]) && !env.aromatic[u] {
                Some(19) // OAr
            } else if env.aromatic[u]
                || in_small_ring(env, u, 3)
                || in_small_ring(env, u, 4)
                || in_small_ring(env, u, 5)
                || in_small_ring(env, u, 6)
            {
                Some(21) // O_ring
            } else {
                Some(18) // OR_aliph
            }
        }
        "N" => {
            if a.formal_charge > 0 {
                if nbs
                    .iter()
                    .filter(|e| env.atoms[e.to].element == "O")
                    .count()
                    >= 2
                {
                    Some(26) // NO2
                } else {
                    Some(27) // N+
                }
            } else if env.aromatic[u] {
                Some(25) // N_arom
            } else if nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "O")
                .count()
                >= 2
            {
                Some(26) // NO2
            } else if nbs
                .iter()
                .any(|e| env_is_carbonyl_c(env, e.to) || env_is_thiocarbonyl_c(env, e.to))
            {
                Some(24) // N_amide
            } else if a.h_count >= 1 {
                Some(22) // NH2/NH_aliph
            } else {
                Some(23) // NR2/NR3_aliph
            }
        }
        "F" => Some(28),
        "Cl" => Some(29),
        "Br" => Some(30),
        "I" => Some(31),
        "S" => {
            let s_ox = nbs
                .iter()
                .filter(|e| {
                    env.atoms[e.to].element == "O" && (e.mark == "=" || env.edges[e.to].len() == 1)
                })
                .count();
            if s_ox >= 1 {
                Some(33) // S_ox (SO / SO2 / SO3H)
            } else {
                Some(32) // S_thio
            }
        }
        "P" => Some(34),
        "Si" | "B" => Some(35),
        _ => None,
    }
}

/// Aromatic exocyclic substituent class (0..29) attached from aromatic atom `j` to non-same-ring `sub`.
fn arom_sub_class(env: &TopologicalEnv, j: usize, sub: usize, edge: &EnvEdge) -> Option<usize> {
    if env.aromatic[sub] {
        if edge.mark.is_empty() && env.atoms[sub].element == "C" {
            return if in_small_ring(env, sub, 5) && !in_small_ring(env, sub, 6) {
                Some(27) // biaryl_5_C
            } else {
                Some(26) // biaryl_6_C
            };
        }
        return None;
    }
    let a = &env.atoms[sub];
    let nbs = &env.edges[sub];
    match a.element.as_str() {
        "O" => {
            if nbs.len() == 1 {
                Some(0) // OH
            } else if nbs
                .iter()
                .any(|e| e.to != j && env_is_carbonyl_c(env, e.to))
            {
                Some(3) // OCOR
            } else if nbs.iter().any(|e| e.to != j && env.aromatic[e.to]) {
                Some(2) // OAr
            } else {
                Some(1) // OR_aliph
            }
        }
        "N" => {
            let o_cnt = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "O")
                .count();
            let is_pure_sp3_c = |u: usize| {
                env.atoms[u].element == "C"
                    && !env.aromatic[u]
                    && env.edges[u].iter().all(|e| e.mark.is_empty())
            };
            let any_dbl_or_tri = nbs.iter().any(|e| e.mark == "=" || e.mark == "%");
            let has_so2 = nbs.iter().any(|e| {
                e.to != j
                    && env.atoms[e.to].element == "S"
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
            });
            let has_dbl_c = nbs
                .iter()
                .any(|e| e.to != j && e.mark == "=" && env.atoms[e.to].element == "C");
            let has_dbl_n = nbs
                .iter()
                .any(|e| e.to != j && e.mark == "=" && env.atoms[e.to].element == "N");
            let has_dbl_o = nbs
                .iter()
                .any(|e| e.to != j && e.mark == "=" && env.atoms[e.to].element == "O");
            let has_sgl_n = nbs
                .iter()
                .any(|e| e.to != j && e.mark.is_empty() && env.atoms[e.to].element == "N");
            let all_non_j_sp3_c = nbs
                .iter()
                .all(|e| e.to == j || (e.mark.is_empty() && is_pure_sp3_c(e.to)));
            let any_non_c_het = nbs
                .iter()
                .any(|e| e.to != j && !matches!(env.atoms[e.to].element.as_str(), "C" | "H"));
            if o_cnt >= 2 {
                Some(8) // NO2
            } else if has_dbl_o {
                Some(33) // Ar-N=O nitroso
            } else if a.formal_charge > 0 {
                if has_dbl_n || nbs.iter().any(|e| e.mark == "%") {
                    Some(31) // Ar-N3 / diazonium
                } else {
                    Some(9) // N+
                }
            } else if has_so2 {
                Some(32) // Ar-N-SO2R sulfonamide
            } else if has_dbl_n || has_sgl_n {
                Some(30) // Ar-N=N / Ar-NH-N azo/hydrazine
            } else if has_dbl_c {
                Some(29) // Ar-N=C imine
            } else if nbs.iter().any(|e| e.to != j && env.aromatic[e.to]) {
                Some(7) // N_arom_exo
            } else if nbs.iter().any(|e| {
                e.to != j && (env_is_carbonyl_c(env, e.to) || env_is_thiocarbonyl_c(env, e.to))
            }) {
                Some(6) // NHCOR
            } else if a.h_count >= 1 && !any_dbl_or_tri && !any_non_c_het && all_non_j_sp3_c {
                Some(4) // pure sp3 NH2/NHR
            } else if a.h_count == 0
                && nbs.len() == 3
                && !any_dbl_or_tri
                && !any_non_c_het
                && all_non_j_sp3_c
            {
                Some(5) // pure sp3 NR2
            } else {
                Some(29) // other unsaturated/non-sp3 N
            }
        }
        "F" => Some(10),
        "Cl" => Some(11),
        "Br" => Some(12),
        "I" => Some(13),
        "C" => {
            if nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "F")
                .count()
                >= 3
            {
                Some(14) // CF3
            } else if nbs
                .iter()
                .any(|e| e.mark == "%" && env.atoms[e.to].element == "N")
            {
                Some(15) // CN
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O")
            {
                if nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                {
                    Some(19) // CONR2
                } else if nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "O")
                {
                    Some(18) // COOH/COOR
                } else if a.h_count >= 1 {
                    Some(16) // CHO
                } else {
                    Some(17) // COR_ket
                }
            } else if nbs.iter().any(|e| e.mark == "%") {
                Some(25) // alkyne
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            {
                Some(24) // alkene
            } else if a.h_count == 3 {
                Some(22) // CH3
            } else {
                Some(23) // CH2/CH/C4
            }
        }
        "S" => {
            let s_ox = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "O" && e.mark == "=")
                .count();
            if s_ox >= 1 {
                Some(21) // SO/SO2
            } else {
                Some(20) // SR
            }
        }
        "Si" | "P" | "B" => Some(28),
        _ => None,
    }
}

/// Compact substituent class (0..26) for alkene sides.
fn alkene_sub_class(env: &TopologicalEnv, sub: usize) -> Option<usize> {
    let a = &env.atoms[sub];
    let nbs = &env.edges[sub];
    if env.aromatic[sub] {
        return if in_small_ring(env, sub, 5) && !in_small_ring(env, sub, 6) {
            Some(5) // arom_5
        } else {
            Some(4) // arom_6
        };
    }
    match a.element.as_str() {
        "C" => {
            if nbs
                .iter()
                .any(|e| e.mark == "%" && env.atoms[e.to].element == "N")
            {
                Some(10) // CN
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O")
            {
                if nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                {
                    Some(9) // CONR2
                } else if nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "O")
                {
                    Some(8) // COOH/COOR
                } else if a.h_count >= 1 {
                    Some(6) // CHO
                } else {
                    Some(7) // COR
                }
            } else if nbs.iter().any(|e| e.mark == "%") {
                Some(3) // alkyne
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            {
                Some(2) // alkene
            } else if a.h_count == 3 {
                Some(0) // CH3
            } else {
                Some(1) // CH2/CH/C4
            }
        }
        "O" => {
            if nbs.len() == 1 {
                Some(11) // OH
            } else if nbs.iter().any(|e| env_is_carbonyl_c(env, e.to)) {
                Some(14) // OCOR
            } else if nbs.iter().any(|e| env.aromatic[e.to]) {
                Some(13) // OAr
            } else {
                Some(12) // OR
            }
        }
        "N" => {
            let o_cnt = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "O")
                .count();
            if o_cnt >= 2 {
                Some(19) // NO2
            } else if nbs.iter().any(|e| env.aromatic[e.to]) {
                Some(18) // N_arom
            } else if nbs.iter().any(|e| env_is_carbonyl_c(env, e.to)) {
                Some(17) // N_amide
            } else if a.h_count >= 1 {
                Some(15) // NH2/NH
            } else {
                Some(16) // NR2
            }
        }
        "F" => Some(20),
        "Cl" => Some(21),
        "Br" => Some(22),
        "I" => Some(23),
        "S" => {
            if nbs
                .iter()
                .any(|e| env.atoms[e.to].element == "O" && e.mark == "=")
            {
                Some(25) // S_ox
            } else {
                Some(24) // S_thio
            }
        }
        "Si" | "P" | "B" => Some(26),
        _ => None,
    }
}

/// Carbonyl/Imine direct substituent class (0..25).
fn carbonyl_sub_class(env: &TopologicalEnv, sub: usize, center: usize) -> Option<usize> {
    let a = &env.atoms[sub];
    let nbs = &env.edges[sub];
    if env.aromatic[sub] && a.element == "C" {
        return if in_small_ring(env, sub, 5) && !in_small_ring(env, sub, 6) {
            Some(7) // arom_5_C
        } else {
            Some(6) // arom_6_C
        };
    }
    match a.element.as_str() {
        "C" => {
            if nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "F")
                .count()
                >= 3
            {
                Some(23) // CF3
            } else if nbs.iter().any(|e| {
                e.to != center
                    && matches!(env.atoms[e.to].element.as_str(), "F" | "Cl" | "Br" | "I")
            }) {
                Some(24) // CH2-hal
            } else if nbs.iter().any(|e| e.mark == "%") {
                Some(5) // alkyne/CN
            } else if nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            {
                Some(4) // alkene
            } else if a.h_count == 3 {
                Some(1) // CH3
            } else if a.h_count == 2 {
                Some(2) // CH2
            } else {
                Some(3) // CH/C4
            }
        }
        "O" => {
            if nbs.len() == 1 {
                Some(8) // OH
            } else if nbs
                .iter()
                .any(|e| e.to != center && env_is_carbonyl_c(env, e.to))
            {
                Some(11) // OCOR anhydride
            } else if nbs.iter().any(|e| e.to != center && env.aromatic[e.to]) {
                Some(10) // OAr
            } else {
                Some(9) // OR
            }
        }
        "N" => {
            if env.aromatic[sub] {
                Some(15) // N_arom
            } else if nbs
                .iter()
                .any(|e| e.to != center && env_is_carbonyl_c(env, e.to))
            {
                Some(17) // N_co (imide)
            } else if in_small_ring(env, sub, 5) || in_small_ring(env, sub, 6) {
                Some(16) // N_ring
            } else if a.h_count >= 2 {
                Some(12) // NH2
            } else if a.h_count == 1 {
                Some(13) // NHR
            } else {
                Some(14) // NR2
            }
        }
        "F" => Some(18),
        "Cl" => Some(19),
        "Br" => Some(20),
        "S" => {
            if nbs
                .iter()
                .any(|e| env.atoms[e.to].element == "O" && e.mark == "=")
            {
                Some(22) // S_ox
            } else {
                Some(21) // S_thio
            }
        }
        _ => None,
    }
}

pub fn extract_additivity_features(
    env: &TopologicalEnv,
    idx: usize,
    head: AdditivityHead,
) -> Vec<f64> {
    let mut x = vec![0.0f64; head.n_features()];
    let n = env.atoms.len();
    let a = &env.atoms[idx];
    let nbs = &env.edges[idx];
    let (in_ring, r_sizes, n_ring_edges) = env_ring_info(env, idx);

    match head {
        AdditivityHead::C13Sp3 | AdditivityHead::H1Sp3CH => {
            // 0..21: self state & ring topology
            if (a.h_count as usize) <= 3 {
                x[a.h_count as usize] = 1.0;
            }
            if a.formal_charge > 0 {
                x[4] = 1.0;
            } else if a.formal_charge < 0 {
                x[5] = 1.0;
            }
            if in_ring {
                x[6] = 1.0;
            }
            for (k, &rs) in r_sizes.iter().enumerate() {
                if rs {
                    x[7 + k] = 1.0;
                }
            }
            if n_ring_edges >= 3 {
                x[12] = 1.0;
            }
            if n_ring_edges >= 4 {
                x[13] = 1.0;
            }
            if n_ring_edges >= 3 && nbs.len() >= 3 {
                x[14] = 1.0; // bridgehead
            }
            // BFS up to d=4, tracking parent so we distinguish beta-via-CO vs beta-non-CO.
            let mut dist = vec![usize::MAX; n];
            let mut first_nb = vec![usize::MAX; n];
            let mut q = VecDeque::new();
            dist[idx] = 0;
            for e in nbs {
                dist[e.to] = 1;
                first_nb[e.to] = e.to;
                q.push_back(e.to);
            }
            while let Some(u) = q.pop_front() {
                if dist[u] >= 4 {
                    continue;
                }
                for e in &env.edges[u] {
                    if dist[e.to] == usize::MAX {
                        dist[e.to] = dist[u] + 1;
                        first_nb[e.to] = first_nb[u];
                        q.push_back(e.to);
                    }
                }
            }
            // Ring heteroatom/unsat flags (atoms at d<=3 sharing ring membership with idx).
            let mut ring_o = false;
            let mut ring_n = false;
            let mut ring_s = false;
            let mut ring_co = false;
            let mut ring_dbl = false;
            let mut ring_arom = false;
            let mut alpha_c = 0usize;
            let mut alpha_o = 0usize;
            let mut alpha_n = 0usize;
            let mut alpha_f = 0usize;
            let mut alpha_cl = 0usize;
            let mut alpha_br = 0usize;
            let mut alpha_co = 0usize;
            let mut alpha_arom = 0usize;
            let mut alpha_alkene = 0usize;
            let mut beta_o = 0usize;
            let mut max_c_deg = 0usize;
            for j in 0..n {
                if j == idx || dist[j] > 4 {
                    continue;
                }
                let d = dist[j];
                let via_co = first_nb[j] != usize::MAX && env_is_carbonyl_c(env, first_nb[j]);
                if in_ring && d <= 2 && env.edges[j].len() >= 2 {
                    match env.atoms[j].element.as_str() {
                        "O" => ring_o = true,
                        "N" => ring_n = true,
                        "S" => ring_s = true,
                        "C" => {
                            if env_is_carbonyl_c(env, j) {
                                ring_co = true;
                            }
                            if env.edges[j]
                                .iter()
                                .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
                            {
                                ring_dbl = true;
                            }
                            if env.aromatic[j] {
                                ring_arom = true;
                            }
                        }
                        _ => {}
                    }
                }
                let g = pretsch_group_id(env, j);
                match d {
                    1 => {
                        if let Some(gid) = g {
                            x[21 + gid] += 1.0;
                        }
                        match env.atoms[j].element.as_str() {
                            "C" => {
                                alpha_c += 1;
                                max_c_deg = max_c_deg.max(env.edges[j].len());
                                if env_is_carbonyl_c(env, j) {
                                    alpha_co += 1;
                                }
                                if env.aromatic[j] {
                                    alpha_arom += 1;
                                }
                                if env.edges[j]
                                    .iter()
                                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
                                {
                                    alpha_alkene += 1;
                                }
                            }
                            "O" => alpha_o += 1,
                            "N" => alpha_n += 1,
                            "F" => alpha_f += 1,
                            "Cl" => alpha_cl += 1,
                            "Br" => alpha_br += 1,
                            _ => {}
                        }
                    }
                    2 => {
                        if via_co {
                            let slot = match env.atoms[j].element.as_str() {
                                "C" if env.aromatic[j] => 3,
                                "C" if env_is_carbonyl_c(env, j) => 5,
                                "C" if env.edges[j]
                                    .iter()
                                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "C") =>
                                {
                                    4
                                }
                                "C" => 0,
                                "O" => 1,
                                "N" => 2,
                                "S" => 7,
                                "F" => 8,
                                "Cl" => 9,
                                "Br" => 10,
                                "I" => 6,
                                _ => 11,
                            };
                            x[93 + slot] += 1.0;
                        } else {
                            if let Some(gid) = g {
                                x[57 + gid] += 1.0;
                            }
                            if env.atoms[j].element == "O"
                                && !env.edges[j]
                                    .iter()
                                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
                            {
                                beta_o += 1;
                            }
                        }
                    }
                    3 => {
                        if let Some(gid) = g {
                            x[105 + gid] += 1.0;
                        }
                    }
                    4 => {
                        let slot = match env.atoms[j].element.as_str() {
                            "C" if env.aromatic[j] => Some(4),
                            "C" if env_is_carbonyl_c(env, j) => Some(5),
                            "C" => Some(0),
                            "O" => Some(1),
                            "N" => Some(2),
                            "F" | "Cl" | "Br" | "I" => Some(3),
                            _ => None,
                        };
                        if let Some(s) = slot {
                            x[141 + s] += 1.0;
                        }
                    }
                    _ => {}
                }
            }
            if ring_o {
                x[15] = 1.0;
            }
            if ring_n {
                x[16] = 1.0;
            }
            if ring_s {
                x[17] = 1.0;
            }
            if ring_co {
                x[18] = 1.0;
            }
            if ring_dbl {
                x[19] = 1.0;
            }
            if ring_arom {
                x[20] = 1.0;
            }
            // 147..170: pairwise α-interactions & ring-heteroatom interactions
            x[147] = if alpha_o >= 2 { 1.0 } else { 0.0 };
            x[148] = if alpha_o >= 1 && alpha_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[149] = if alpha_f == 2 { 1.0 } else { 0.0 };
            x[150] = if alpha_f >= 3 { 1.0 } else { 0.0 };
            x[151] = if alpha_cl == 2 { 1.0 } else { 0.0 };
            x[152] = if alpha_cl >= 3 { 1.0 } else { 0.0 };
            x[153] = if alpha_br >= 2 { 1.0 } else { 0.0 };
            x[154] = if alpha_co >= 2 { 1.0 } else { 0.0 };
            x[155] = if alpha_co >= 1 && alpha_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[156] = if alpha_co >= 1 && alpha_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[157] = if alpha_c >= 3 { 1.0 } else { 0.0 };
            x[158] = if alpha_c >= 4 { 1.0 } else { 0.0 };
            x[159] = if max_c_deg == 4 { 1.0 } else { 0.0 };
            x[160] = if alpha_o >= 1 && beta_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[161] = if alpha_o >= 1 && alpha_arom >= 1 {
                1.0
            } else {
                0.0
            };
            x[162] = if alpha_o >= 1 && alpha_alkene >= 1 {
                1.0
            } else {
                0.0
            };
            x[163] = if r_sizes[0] && alpha_o >= 1 { 1.0 } else { 0.0 };
            x[164] = if r_sizes[2] && alpha_o >= 1 { 1.0 } else { 0.0 };
            x[165] = if r_sizes[3] && alpha_o >= 1 { 1.0 } else { 0.0 };
            x[166] = if r_sizes[2] && alpha_n >= 1 { 1.0 } else { 0.0 };
            x[167] = if r_sizes[3] && alpha_n >= 1 { 1.0 } else { 0.0 };
            x[168] = if r_sizes[2] && alpha_co >= 1 {
                1.0
            } else {
                0.0
            };
            x[169] = if r_sizes[3] && alpha_co >= 1 {
                1.0
            } else {
                0.0
            };
            // 170..218: h_count (0..3) x 12 primary α-group counts (exact Pretsch Table C-6 / H-2 matrix)
            let hc_bin = (a.h_count as usize).min(3);
            let h_base = 170 + hc_bin * 12;
            for e in nbs {
                let nb = e.to;
                let slot = match env.atoms[nb].element.as_str() {
                    "C" if env.aromatic[nb] => Some(9),
                    "C" if env_is_carbonyl_c(env, nb) => Some(8),
                    "C" if env.edges[nb]
                        .iter()
                        .any(|e2| e2.mark == "%" && env.atoms[e2.to].element == "N") =>
                    {
                        Some(11)
                    }
                    "C" if env.edges[nb]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C") =>
                    {
                        Some(10)
                    }
                    "C" => Some(0),
                    "O" => Some(1),
                    "N" => Some(2),
                    "F" => Some(3),
                    "Cl" => Some(4),
                    "Br" => Some(5),
                    "I" => Some(6),
                    "S" => Some(7),
                    _ => None,
                };
                if let Some(s) = slot {
                    x[h_base + s] += 1.0;
                }
            }
            // 218..246: general Pretsch interactions (S_ox x h_count, gem-di/tri-halomethanes x h_count,
            // cyclic acetals, 5/6-ring carbocycle/ketone/ether/amine, beta-oxime, Se).
            let alpha_s_ox = nbs
                .iter()
                .filter(|e| {
                    env.atoms[e.to].element == "S"
                        && env.edges[e.to].iter().any(|e2| {
                            env.atoms[e2.to].element == "O"
                                && (e2.mark == "=" || env.edges[e2.to].len() == 1)
                        })
                })
                .count();
            let alpha_se = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "Se")
                .count();
            let beta_oxime_n = (0..n).any(|j| {
                dist[j] == 2
                    && env.atoms[j].element == "N"
                    && env.edges[j]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C" && dist[e.to] == 1)
                    && env.edges[j].iter().any(|e| env.atoms[e.to].element == "O")
            });
            if alpha_s_ox >= 1 {
                x[218 + hc_bin] = 1.0;
            }
            if alpha_cl >= 2 {
                x[222 + hc_bin] = 1.0;
            }
            if alpha_cl >= 3 {
                x[226 + hc_bin] = 1.0;
            }
            x[230] = if r_sizes[2] && alpha_o >= 2 { 1.0 } else { 0.0 };
            x[231] = if r_sizes[3] && alpha_o >= 2 { 1.0 } else { 0.0 };
            x[232] = if r_sizes[2] && !ring_o && !ring_n && !ring_s && !ring_co {
                1.0
            } else {
                0.0
            };
            x[233] = if r_sizes[3] && !ring_o && !ring_n && !ring_s && !ring_co {
                1.0
            } else {
                0.0
            };
            x[234] = if r_sizes[2] && ring_co { 1.0 } else { 0.0 };
            x[235] = if r_sizes[3] && ring_co { 1.0 } else { 0.0 };
            x[236] = if r_sizes[2] && ring_o { 1.0 } else { 0.0 };
            x[237] = if r_sizes[3] && ring_o { 1.0 } else { 0.0 };
            x[238] = if r_sizes[2] && ring_n { 1.0 } else { 0.0 };
            x[239] = if r_sizes[3] && ring_n { 1.0 } else { 0.0 };
            x[240] = if beta_oxime_n { 1.0 } else { 0.0 };
            x[241] = if alpha_se >= 1 { 1.0 } else { 0.0 };
            if alpha_f >= 2 {
                x[242 + hc_bin] = 1.0;
            }
            // 246..254: additional general Pretsch features (CHF2/CF2, 5-ring acetal,
            // acyclic quaternary alkane, 5-ring lactam C4, methyl ketone, alpha-oxime).
            let beta_quaternary_c = (0..n).any(|j| {
                dist[j] == 2
                    && env.atoms[j].element == "C"
                    && !env.aromatic[j]
                    && env.edges[j]
                        .iter()
                        .filter(|e| env.atoms[e.to].element == "C")
                        .count()
                        >= 4
            });
            let alpha_me_ketone = nbs.iter().any(|e| {
                env_is_carbonyl_c(env, e.to)
                    && env.edges[e.to].iter().any(|e2| {
                        e2.to != idx
                            && env.atoms[e2.to].element == "C"
                            && env.atoms[e2.to].h_count == 3
                    })
            });
            x[246] = if alpha_f == 2 && a.h_count == 1 {
                1.0
            } else {
                0.0
            };
            x[247] = if alpha_f == 2 && a.h_count == 0 {
                1.0
            } else {
                0.0
            };
            x[248] = if r_sizes[2] && alpha_o == 2 && a.h_count == 2 {
                1.0
            } else {
                0.0
            };
            x[249] = if alpha_c == 4 && !in_ring { 1.0 } else { 0.0 };
            x[250] = if alpha_c == 2 && !in_ring && beta_quaternary_c {
                1.0
            } else {
                0.0
            };
            x[251] = if r_sizes[2] && ring_co && ring_n && alpha_n == 0 && alpha_co == 0 {
                1.0
            } else {
                0.0
            };
            x[252] = if alpha_me_ketone { 1.0 } else { 0.0 };
            x[253] = if beta_oxime_n { 1.0 } else { 0.0 };
            // 254..302: exact poly-substitution nonlinear indicators (count == 1,2,3,4)
            // for 12 alpha classes (heavy-atom spin-orbit shielding CBr2/CBr3/CI2/CCl2/CCl3/CF2/CF3).
            let mut poly_cnt = [0usize; 12];
            for e in nbs {
                let u = e.to;
                let cls = match env.atoms[u].element.as_str() {
                    "F" => Some(0),
                    "Cl" => Some(1),
                    "Br" => Some(2),
                    "I" => Some(3),
                    "O" => Some(4),
                    "N" => Some(5),
                    "S" => Some(6),
                    "C" if env.aromatic[u] => Some(7),
                    "C" if env_is_carbonyl_c(env, u) => Some(8),
                    "C" if env.edges[u]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C") =>
                    {
                        Some(9)
                    }
                    "C" if env.edges[u].iter().any(|e2| e2.mark == "%") => Some(10),
                    "C" => Some(11),
                    _ => None,
                };
                if let Some(c) = cls {
                    poly_cnt[c] += 1;
                }
            }
            for (c, &cnt) in poly_cnt.iter().enumerate() {
                if (1..=4).contains(&cnt) {
                    x[254 + c * 4 + (cnt - 1)] = 1.0;
                }
            }
            // 302..313: alpha_c_deg (1..4), beta_c_deg (1..4), gem_O_O / gem_N_O / gem_halo_halo.
            for e in nbs {
                if env.atoms[e.to].element == "C" && !env.aromatic[e.to] {
                    let deg = env.edges[e.to].len().clamp(1, 4) - 1;
                    x[302 + deg] = 1.0;
                }
            }
            for (j, &dj) in dist.iter().enumerate().take(n) {
                if dj == 2 && env.atoms[j].element == "C" && !env.aromatic[j] {
                    let deg = env.edges[j].len().clamp(1, 4) - 1;
                    x[306 + deg] = 1.0;
                }
            }
            let n_hal_tot = poly_cnt[0] + poly_cnt[1] + poly_cnt[2] + poly_cnt[3];
            x[310] = if poly_cnt[4] >= 2 { 1.0 } else { 0.0 };
            x[311] = if poly_cnt[4] >= 1 && poly_cnt[5] >= 1 {
                1.0
            } else {
                0.0
            };
            x[312] = if n_hal_tot >= 2 { 1.0 } else { 0.0 };
            // 313..353: ring_size (3,4,5,6,7+) x 8 heteroatom/position features.
            let alpha_ring_o = nbs.iter().any(|e| {
                env.atoms[e.to].element == "O" && env.edges[e.to].len() >= 2 && !env.aromatic[e.to]
            });
            let alpha_ring_n = nbs.iter().any(|e| {
                env.atoms[e.to].element == "N" && env.edges[e.to].len() >= 2 && !env.aromatic[e.to]
            });
            let alpha_ring_s = nbs.iter().any(|e| {
                env.atoms[e.to].element == "S" && env.edges[e.to].len() >= 2 && !env.aromatic[e.to]
            });
            let alpha_ring_co = nbs
                .iter()
                .any(|e| env_is_carbonyl_c(env, e.to) && env_ring_info(env, e.to).0);
            let beta_ring_o = !alpha_ring_o
                && dist.iter().enumerate().take(n).any(|(j, &dj)| {
                    dj == 2
                        && env.atoms[j].element == "O"
                        && env.edges[j].len() >= 2
                        && !env.aromatic[j]
                        && env_ring_info(env, j).0
                });
            let beta_ring_n = !alpha_ring_n
                && dist.iter().enumerate().take(n).any(|(j, &dj)| {
                    dj == 2
                        && env.atoms[j].element == "N"
                        && env.edges[j].len() >= 2
                        && !env.aromatic[j]
                        && env_ring_info(env, j).0
                });
            let anomeric_ocho = poly_cnt[4] >= 2 && a.h_count == 1 && in_ring;
            let bh_sp3 = n_ring_edges >= 3 && nbs.len() >= 3;
            for (k, &rs) in r_sizes.iter().enumerate() {
                if !rs {
                    continue;
                }
                let base = 313 + k * 8;
                if alpha_ring_o {
                    x[base] = 1.0;
                }
                if beta_ring_o {
                    x[base + 1] = 1.0;
                }
                if alpha_ring_n {
                    x[base + 2] = 1.0;
                }
                if beta_ring_n {
                    x[base + 3] = 1.0;
                }
                if alpha_ring_s {
                    x[base + 4] = 1.0;
                }
                if anomeric_ocho {
                    x[base + 5] = 1.0;
                }
                if alpha_ring_co {
                    x[base + 6] = 1.0;
                }
                if bh_sp3 {
                    x[base + 7] = 1.0;
                }
            }
            // 353..358: heavy-atom halogen x h_count spin-orbit interactions.
            if poly_cnt[2] >= 1 && (1..=3).contains(&(a.h_count as usize)) {
                x[352 + a.h_count as usize] = 1.0;
            }
            x[356] = if poly_cnt[1] == 3 && a.h_count == 1 {
                1.0
            } else {
                0.0
            };
            x[357] = if poly_cnt[1] == 2 && a.h_count == 2 {
                1.0
            } else {
                0.0
            };

            // R9-2 Family 3 (358..370): geminal & beta poly-halogen nonlinear features.
            let a_f = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "F")
                .count();
            let a_cl = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "Cl")
                .count();
            let a_br = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "Br")
                .count();
            let mut b_f = 0usize;
            let mut b_cl = 0usize;
            let mut b_br = 0usize;
            let mut b_oh = false;
            let mut b_or = false;
            let mut b_oco = false;
            let mut b_n = false;
            let mut b_halo = false;
            let mut b_aryl = false;
            let mut b_co = false;
            let mut in_5ring_beta_o = false;
            let mut a_oxime = false;
            let mut a_imine = false;
            let mut a_co_any = false;
            for e in nbs {
                let u = e.to;
                if env.aromatic[u] {
                    continue;
                }
                let u_el = env.atoms[u].element.as_str();
                if env_is_carbonyl_c(env, u) {
                    a_co_any = true;
                } else if env.atoms[u].element == "C" {
                    let has_dbl_n = env.edges[u]
                        .iter()
                        .find(|e2| e2.mark == "=" && env.atoms[e2.to].element == "N");
                    if let Some(en) = has_dbl_n {
                        let is_ox = env.edges[en.to]
                            .iter()
                            .any(|e3| e3.to != u && env.atoms[e3.to].element == "O");
                        if is_ox {
                            a_oxime = true;
                        } else {
                            a_imine = true;
                        }
                    }
                }
                for e2 in &env.edges[u] {
                    let v = e2.to;
                    if v == idx {
                        continue;
                    }
                    let vel = env.atoms[v].element.as_str();
                    match vel {
                        "F" => {
                            b_f += 1;
                            b_halo = true;
                        }
                        "Cl" => {
                            b_cl += 1;
                            b_halo = true;
                        }
                        "Br" => {
                            b_br += 1;
                            b_halo = true;
                        }
                        "I" => b_halo = true,
                        "O" => {
                            if u_el == "C" && env_is_carbonyl_c(env, u) {
                                b_co = true;
                            } else if env.edges[v].len() == 1 {
                                b_oh = true;
                            } else if env.edges[v]
                                .iter()
                                .any(|e3| e3.to != u && env_is_carbonyl_c(env, e3.to))
                            {
                                b_oco = true;
                            } else {
                                b_or = true;
                            }
                            if r_sizes[2] && env_ring_info(env, v).0 {
                                in_5ring_beta_o = true;
                            }
                        }
                        "N" => b_n = true,
                        "C" if env.aromatic[v] => b_aryl = true,
                        _ => {}
                    }
                }
            }
            if a_f == 2 && a.h_count == 1 {
                x[358] = 1.0;
            }
            if a_f == 2 && a.h_count == 0 {
                x[359] = 1.0;
            }
            if a_f == 3 {
                x[360] = 1.0;
            }
            if a_cl == 3 && a.h_count == 1 {
                x[361] = 1.0;
            }
            if a_br == 3 && a.h_count == 1 {
                x[362] = 1.0;
            }
            if (1..=3).contains(&b_f) {
                x[362 + b_f] = 1.0;
            }
            if b_cl == 2 {
                x[366] = 1.0;
            } else if b_cl >= 3 {
                x[367] = 1.0;
            }
            if b_br == 2 {
                x[368] = 1.0;
            } else if b_br >= 3 {
                x[369] = 1.0;
            }

            // R9-2/R9b-1 Family 4 (370..426): Grant-Paul / Lindeman-Adams steric branching,
            // strictly guarded to pure sp3 alkane/cycloalkane carbons (`alpha_het == 0`) so it
            // never distorts C-O (ethanol) or C-F (1,1-difluoroethane) carbons.
            let alpha_het_cnt = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element != "C" && env.atoms[e.to].element != "H")
                .count();
            let ring_ctx = if r_sizes[3] {
                1usize
            } else if r_sizes[2] {
                2usize
            } else {
                0usize
            };
            let h_b = (a.h_count as usize).min(3);
            let mut is_alpha_to_3deg = false;
            let mut is_beta_to_3deg = false;
            let mut n_adj_c_1deg = 0usize;
            let mut n_adj_c_2deg = 0usize;
            let mut n_adj_c_4deg = 0usize;
            let q_cdeg = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "C")
                .count();
            for e in nbs {
                let u = e.to;
                if env.atoms[u].element != "C" || env.aromatic[u] {
                    continue;
                }
                let u_cdeg = env.edges[u]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "C")
                    .count()
                    .clamp(1, 4);
                match u_cdeg {
                    1 => n_adj_c_1deg += 1,
                    2 => n_adj_c_2deg += 1,
                    3 => is_alpha_to_3deg = true,
                    4 => n_adj_c_4deg += 1,
                    _ => {}
                }
            }
            if alpha_het_cnt == 0 {
                for e in nbs {
                    let u = e.to;
                    if env.atoms[u].element != "C" || env.aromatic[u] {
                        continue;
                    }
                    let u_cdeg = env.edges[u]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "C")
                        .count()
                        .clamp(1, 4);
                    x[370 + ring_ctx * 16 + h_b * 4 + (u_cdeg - 1)] += 1.0;
                    for e2 in &env.edges[u] {
                        let v = e2.to;
                        if v == idx || env.atoms[v].element != "C" || env.aromatic[v] {
                            continue;
                        }
                        let v_cdeg = env.edges[v]
                            .iter()
                            .filter(|e3| env.atoms[e3.to].element == "C")
                            .count();
                        if v_cdeg == 3 {
                            is_beta_to_3deg = true;
                        }
                    }
                }
                let gdists = heavy_ring_distances(env, idx, 4);
                let gamma_heavy = (0..n).filter(|&u| gdists[u] == 3).count();
                if gamma_heavy >= 1 {
                    x[418 + (gamma_heavy.min(4) - 1)] = 1.0;
                }
                x[422] = (gamma_heavy.min(6) as f64) / 6.0;
                if r_sizes[3] && q_cdeg == 3 {
                    x[423] = 1.0;
                }
                if r_sizes[3] && is_alpha_to_3deg {
                    x[424] = 1.0;
                }
                if r_sizes[3] && is_beta_to_3deg {
                    x[425] = 1.0;
                }
            }

            // R9-2/R9b-1 Family 5 (426..435 aliphatic both_O_sp3, 472..481 any_O_arom benzodioxole).
            let any_o_arom = nbs.iter().any(|e| {
                env.atoms[e.to].element == "O"
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != idx && env.aromatic[e2.to])
            });
            if alpha_o >= 2 {
                let rs_b = if r_sizes[2] {
                    0usize
                } else if r_sizes[3] {
                    1usize
                } else {
                    2usize
                };
                let hb = match a.h_count {
                    2 => 0usize,
                    1 => 1usize,
                    _ => 2usize,
                };
                if any_o_arom {
                    x[472 + rs_b * 3 + hb] = 1.0;
                } else {
                    x[426 + rs_b * 3 + hb] = 1.0;
                }
            }
            // R9b-1/R9c-1 extra pure-alkane/gem-F/dioxolane/primary-alcohol features (470, 471, 481..486).
            if !in_ring && alpha_het_cnt == 0 && a.h_count == 0 && n_adj_c_2deg >= 2 {
                x[470] = 1.0;
            }
            let has_alpha_c_pure_alkyl = nbs.iter().any(|e| {
                env.atoms[e.to].element == "C"
                    && !env.aromatic[e.to]
                    && env.edges[e.to].iter().all(|e2| {
                        e2.to == idx || matches!(env.atoms[e2.to].element.as_str(), "C" | "H")
                    })
            });
            if a_f == 2 && a.h_count == 1 && has_alpha_c_pure_alkyl {
                x[471] = 1.0;
            }
            if !in_ring
                && alpha_het_cnt == 0
                && a.h_count == 2
                && n_adj_c_4deg >= 1
                && n_adj_c_1deg >= 1
            {
                x[481] = 1.0;
            }
            let all_ring_o_adj_ch2 = alpha_o >= 2
                && nbs
                    .iter()
                    .filter(|e| env.atoms[e.to].element == "O")
                    .all(|eo| {
                        env.edges[eo.to].iter().all(|e2| {
                            e2.to == idx
                                || (env.atoms[e2.to].element == "C"
                                    && !env.aromatic[e2.to]
                                    && env.atoms[e2.to].h_count == 2)
                        })
                    });
            if r_sizes[2] && alpha_o >= 2 && !any_o_arom && a.h_count == 2 && all_ring_o_adj_ch2 {
                x[482] = 1.0;
            }
            let has_alpha_oh = nbs.iter().any(|e| {
                env.atoms[e.to].element == "O"
                    && env.edges[e.to]
                        .iter()
                        .all(|e2| e2.to == idx || env.atoms[e2.to].element == "H")
            });
            if a.h_count == 2 && has_alpha_oh && n_adj_c_1deg >= 1 {
                x[483] = 1.0;
            }
            if a.h_count == 2 && has_alpha_oh && alpha_het_cnt == 1 && has_alpha_c_pure_alkyl {
                x[484] = 1.0;
            }
            if a_f == 2 && a.h_count == 1 && has_alpha_c_pure_alkyl && alpha_het_cnt == 2 {
                x[485] = 1.0;
            }
            // R10-2/R10-3 (486..500): iodine spin-orbit shielding + clean sp3/H1 features.
            let a_i_cnt = nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "I")
                .count();
            if a_i_cnt == 1 {
                x[486] = 1.0;
            } else if a_i_cnt == 2 {
                x[487] = 1.0;
            } else if a_i_cnt >= 3 {
                x[488] = 1.0;
            }
            if a_i_cnt == 1 && a.h_count == 3 {
                x[489] = 1.0; // CH3I
            } else if a_i_cnt == 2 && a.h_count == 2 {
                x[490] = 1.0; // CH2I2
            } else if a_i_cnt == 3 && a.h_count == 1 {
                x[491] = 1.0; // CHI3
            }
            let in_fused_sp3 =
                n_ring_edges >= 3 || nbs.iter().any(|e| env_ring_info(env, e.to).2 >= 3);
            let alpha_c_sp3_only = nbs.iter().all(|e| {
                env.atoms[e.to].element == "O"
                    || env.atoms[e.to].element == "H"
                    || (env.atoms[e.to].element == "C"
                        && !env.aromatic[e.to]
                        && env.edges[e.to].iter().all(|e2| e2.mark.is_empty()))
            });
            if r_sizes[2] && !in_fused_sp3 && alpha_o == 1 && a.h_count == 2 && alpha_c_sp3_only {
                x[492] = 1.0; // THF C2/C5 class
                if alpha_het_cnt == 1 {
                    x[493] = 1.0;
                }
            }
            if r_sizes[3]
                && !in_fused_sp3
                && alpha_het_cnt == 0
                && a.h_count == 1
                && n_adj_c_1deg >= 1
            {
                x[494] = 1.0; // methylcyclohexane C1 class
            }
            if r_sizes[3]
                && !in_fused_sp3
                && alpha_het_cnt == 0
                && a.h_count == 2
                && is_alpha_to_3deg
            {
                x[495] = 1.0; // methylcyclohexane C2/C6 class
            }
            if !in_ring && alpha_het_cnt == 0 && a.h_count == 0 && n_adj_c_2deg >= 2 {
                x[496] = 1.0; // 3,3-dimethylpentane C3 class
            }
            if a_f == 2 && a.h_count == 1 && n_adj_c_1deg >= 1 {
                x[497] = 1.0; // 1,1-difluoroethane CHF2 class
            }
            if a_oxime && a.h_count == 3 && b_aryl {
                x[498] = 1.0; // acetophenone oxime CH3 class
            }
            if a.h_count == 3 && b_oh && n_adj_c_2deg >= 1 {
                x[499] = 1.0; // ethanol CH3 class
            }
            // R10b Fix 2 (500..508): split S_ox into Sulfoxide (1 O) vs Sulfone/Sulfonamide/Sulfonate (2+ O).
            let mut a_so1 = false;
            let mut a_so2 = false;
            let mut a_so2_o = false;
            let mut a_so2_n = false;
            let mut a_so2_cl = false;
            let mut a_so2_c = false;
            for e in nbs {
                if env.atoms[e.to].element != "S" {
                    continue;
                }
                let snbs = &env.edges[e.to];
                let n_o_dbl = snbs
                    .iter()
                    .filter(|e2| {
                        env.atoms[e2.to].element == "O"
                            && (e2.mark == "=" || env.edges[e2.to].len() == 1)
                    })
                    .count();
                if n_o_dbl == 1 {
                    a_so1 = true;
                } else if n_o_dbl >= 2 {
                    a_so2 = true;
                    let has_sgl_o = snbs
                        .iter()
                        .any(|e2| env.atoms[e2.to].element == "O" && env.edges[e2.to].len() >= 2);
                    let has_sgl_n = snbs.iter().any(|e2| env.atoms[e2.to].element == "N");
                    let has_cl = snbs.iter().any(|e2| env.atoms[e2.to].element == "Cl");
                    let c_cnt = snbs
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "C")
                        .count();
                    if has_sgl_o {
                        a_so2_o = true;
                    } else if has_sgl_n {
                        a_so2_n = true;
                    } else if has_cl {
                        a_so2_cl = true;
                    } else if c_cnt >= 2 {
                        a_so2_c = true;
                    }
                }
            }
            if a_so1 && a.h_count == 3 {
                x[500] = 1.0; // sulfoxide CH3 (DMSO)
            } else if a_so1 {
                x[501] = 1.0; // sulfoxide CH2/CH
            }
            if a_so2 && a.h_count == 3 {
                x[502] = 1.0; // sulfone/sulfonamide/sulfonate CH3 (DMSO2)
            } else if a_so2 {
                x[503] = 1.0; // sulfone CH2/CH
            }
            if a_so2_o {
                x[504] = 1.0;
            }
            if a_so2_n {
                x[505] = 1.0;
            }
            if a_so2_cl {
                x[506] = 1.0;
            }
            if a_so2_c {
                x[507] = 1.0;
            }

            // R9-2 Family 6 (435..441): alpha-oxime vs alpha-imine vs alpha-carbonyl x (h==3 vs h<=2).
            let h3_b = if a.h_count == 3 { 0usize } else { 1usize };
            if a_oxime {
                x[435 + h3_b] = 1.0;
            }
            if a_imine {
                x[437 + h3_b] = 1.0;
            }
            if a_co_any {
                x[439 + h3_b] = 1.0;
            }

            // R9-2 Family 10 (441..465): H1Sp3CH h_count (3,2,1) x 8 beta-heteroatom classes.
            if (1..=3).contains(&a.h_count) {
                let hi = (3 - a.h_count) as usize;
                let base = 441 + hi * 8;
                if b_oh {
                    x[base] = 1.0;
                }
                if b_or {
                    x[base + 1] = 1.0;
                }
                if b_oco {
                    x[base + 2] = 1.0;
                }
                if b_n {
                    x[base + 3] = 1.0;
                }
                if b_halo {
                    x[base + 4] = 1.0;
                }
                if b_aryl {
                    x[base + 5] = 1.0;
                }
                if b_co {
                    x[base + 6] = 1.0;
                }
                if in_5ring_beta_o {
                    x[base + 7] = 1.0;
                }
            }
            // 465..470: targeted ethanol/alkane/ring interactions.
            if a.h_count == 3 && b_oh {
                x[465] = 1.0;
            }
            if a_f == 1 && b_f == 0 {
                x[466] = 1.0;
            }
            if r_sizes[3] && a.h_count == 2 && is_alpha_to_3deg {
                x[467] = 1.0;
            }
            if r_sizes[3] && a.h_count == 1 && q_cdeg == 3 {
                x[468] = 1.0;
            }
            if r_sizes[2] && a_co_any && a.h_count == 2 {
                x[469] = 1.0;
            }
        }
        AdditivityHead::C13Aromatic | AdditivityHead::H1AromaticCH => {
            let in_5 = r_sizes[2];
            let in_6 = r_sizes[3];
            let is_bh = |u: usize| -> bool {
                env.edges[u].iter().filter(|e| env.aromatic[e.to]).count() >= 3
            };
            let dist = same_ring_arom_distances(env, idx, 4);
            let fused_dist = heavy_ring_distances(env, idx, 5);
            let mut n_bh_fused = 0usize;
            let mut arom_ns_ring = Vec::new();
            let mut r_o = 0usize;
            let mut r_s = 0usize;
            let mut r_se = 0usize;
            let mut r_co = 0usize;
            for u in 0..n {
                if env.aromatic[u] && fused_dist[u] <= 4 && is_bh(u) {
                    n_bh_fused += 1;
                }
                if env.aromatic[u] && dist[u] <= 3 {
                    match env.atoms[u].element.as_str() {
                        "N" => arom_ns_ring.push(u),
                        "O" => r_o += 1,
                        "S" => r_s += 1,
                        "Se" => r_se += 1,
                        "C" if env.edges[u].iter().any(|e| {
                            !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark == "="
                        }) =>
                        {
                            r_co += 1;
                        }
                        _ => {}
                    }
                }
            }
            let adj_bh_cnt = nbs
                .iter()
                .filter(|e| env.aromatic[e.to] && is_bh(e.to))
                .count();
            let adj_n = nbs
                .iter()
                .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N")
                .count();
            let adj_o = nbs
                .iter()
                .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "O")
                .count();
            let adj_s = nbs
                .iter()
                .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "S")
                .count();
            let adj_se = nbs
                .iter()
                .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "Se")
                .count();
            let mut beta_n = 0usize;
            let mut gamma_n = 0usize;
            let mut beta_o = 0usize;
            let mut beta_s = 0usize;
            for &nu in &arom_ns_ring {
                match dist[nu] {
                    2 => beta_n += 1,
                    3 => gamma_n += 1,
                    _ => {}
                }
            }
            for (u, &du) in dist.iter().enumerate().take(n) {
                if env.aromatic[u] && du == 2 {
                    match env.atoms[u].element.as_str() {
                        "O" => beta_o += 1,
                        "S" => beta_s += 1,
                        _ => {}
                    }
                }
            }
            x[0] = if in_5 { 1.0 } else { 0.0 };
            x[1] = if in_6 { 1.0 } else { 0.0 };
            x[2] = if in_6 && n_bh_fused >= 2 && !in_5 {
                1.0
            } else {
                0.0
            };
            x[3] = if (in_6 || in_5)
                && n_bh_fused >= 2
                && (r_sizes[2] && r_sizes[3]
                    || fused_dist
                        .iter()
                        .enumerate()
                        .any(|(u, &fd)| fd <= 3 && env.aromatic[u] && in_small_ring(env, u, 5)))
            {
                1.0
            } else {
                0.0
            };
            x[4] = if r_sizes[1] && in_6 { 1.0 } else { 0.0 };
            x[5] = if n_bh_fused >= 3 { 1.0 } else { 0.0 };
            x[6] = if is_bh(idx) { 1.0 } else { 0.0 };
            x[7] = if adj_bh_cnt >= 1 { 1.0 } else { 0.0 };
            x[8] = if adj_bh_cnt >= 2 { 1.0 } else { 0.0 };
            x[9] = adj_n as f64;
            x[10] = if adj_n >= 2 { 1.0 } else { 0.0 };
            x[11] = beta_n as f64;
            x[12] = gamma_n as f64;
            x[13] = adj_o as f64;
            x[14] = beta_o as f64;
            x[15] = adj_s as f64;
            x[16] = beta_s as f64;
            x[17] = adj_se as f64;
            let has_exo_o_dbl = nbs
                .iter()
                .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark == "=");
            let has_exo_s_dbl = nbs
                .iter()
                .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "S" && e.mark == "=");
            x[18] = if has_exo_o_dbl { 1.0 } else { 0.0 };
            x[19] = if has_exo_s_dbl { 1.0 } else { 0.0 };
            if arom_ns_ring.len() == 2 {
                let d_nn = same_ring_arom_distances(env, arom_ns_ring[0], 4)[arom_ns_ring[1]];
                if d_nn == 1 {
                    x[20] = 1.0;
                } else if d_nn == 2 {
                    x[21] = 1.0;
                } else if d_nn == 3 {
                    x[22] = 1.0;
                }
                if in_5 {
                    let nn_bond = env.edges[arom_ns_ring[0]]
                        .iter()
                        .any(|e| e.to == arom_ns_ring[1] && e.mark == "*");
                    x[23] = if nn_bond { 1.0 } else { 0.0 };
                    x[24] = if !nn_bond { 1.0 } else { 0.0 };
                }
            }
            if in_5 && !in_6 {
                x[25] = if arom_ns_ring.len() == 1 { 1.0 } else { 0.0 };
                x[26] = if arom_ns_ring.len() == 2 { 1.0 } else { 0.0 };
                x[27] = if arom_ns_ring.len() >= 3 { 1.0 } else { 0.0 };
                x[28] = if r_o >= 1 { 1.0 } else { 0.0 };
                x[29] = if r_s >= 1 { 1.0 } else { 0.0 };
                x[30] = if r_se >= 1 { 1.0 } else { 0.0 };
            }
            // PAH bay/meso indicator.
            if n_bh_fused >= 2 && adj_bh_cnt == 1 && !is_bh(idx) {
                let partner_adj_bh = nbs.iter().any(|e| {
                    env.aromatic[e.to]
                        && !is_bh(e.to)
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && env.aromatic[e2.to] && is_bh(e2.to))
                });
                let my_bh_adj_bh = nbs.iter().any(|e| {
                    env.aromatic[e.to]
                        && is_bh(e.to)
                        && env.edges[e.to]
                            .iter()
                            .filter(|e2| env.aromatic[e2.to] && is_bh(e2.to))
                            .count()
                            >= 2
                });
                if !partner_adj_bh && my_bh_adj_bh {
                    x[37] = 1.0; // true bay H
                }
            }
            if adj_bh_cnt >= 2 && !is_bh(idx) {
                x[37] = 1.0; // meso H (anthracene C9/10)
            }
            // 38..154: ipso (d=0), ortho (d=1), meta (d=2), para (d=3) across 29 substituent classes
            let mut n_ortho = 0usize;
            let mut has_ipso_acc = false;
            let mut has_para_don = false;
            let mut has_ipso_biaryl = false;
            let mut has_ortho_oh = false;
            let mut has_ortho_co = false;
            for (j, &dj) in dist.iter().enumerate().take(n) {
                if !env.aromatic[j] || dj > 3 {
                    continue;
                }
                let d = dj;
                for ej in &env.edges[j] {
                    if let Some(sc) = arom_sub_class(env, j, ej.to, ej) {
                        if sc < 29 {
                            x[38 + sc * 4 + d] += 1.0;
                        } else if sc <= 33 {
                            x[478 + (sc - 29) * 4 + d] += 1.0;
                        }
                        if d == 1 {
                            n_ortho += 1;
                            if sc == 0 {
                                has_ortho_oh = true;
                            }
                            if (16..=19).contains(&sc) {
                                has_ortho_co = true;
                            }
                        }
                        if d == 0 && matches!(sc, 8 | 14 | 15 | 16 | 17 | 18 | 19 | 21) {
                            has_ipso_acc = true;
                        }
                        if d == 3 && matches!(sc, 0 | 1 | 4 | 5) {
                            has_para_don = true;
                        }
                        if d == 0 && matches!(sc, 26 | 27) {
                            has_ipso_biaryl = true;
                        }
                    }
                }
            }
            let has_ipso_sub = (0..29).any(|sc| x[38 + sc * 4] > 0.0);
            let has_exo_dbl_n = nbs
                .iter()
                .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "N" && e.mark == "=");
            // 154..166: interactions
            x[154] = if n_ortho >= 2 { 1.0 } else { 0.0 };
            x[155] = if has_ipso_sub && adj_n >= 1 { 1.0 } else { 0.0 };
            x[156] = if has_para_don && has_ipso_acc {
                1.0
            } else {
                0.0
            };
            x[157] = if has_ortho_oh && has_ortho_co {
                1.0
            } else {
                0.0
            };
            x[158] = if r_co >= 1
                && nbs.iter().any(|e| {
                    env.aromatic[e.to]
                        && env.edges[e.to].iter().any(|e2| {
                            !env.aromatic[e2.to]
                                && env.atoms[e2.to].element == "O"
                                && e2.mark == "="
                        })
                }) {
                1.0
            } else {
                0.0
            };
            x[159] = if r_sizes[1] && is_bh(idx) { 1.0 } else { 0.0 };
            x[160] = if in_6 && r_co >= 1 { 1.0 } else { 0.0 };
            x[161] = if in_6 && r_co >= 2 { 1.0 } else { 0.0 };
            x[162] = if in_5 && adj_n >= 1 && adj_s >= 1 {
                1.0
            } else {
                0.0
            };
            x[163] = if in_5 && adj_n >= 1 && adj_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[164] = if adj_n >= 1 && has_ipso_biaryl {
                1.0
            } else {
                0.0
            };
            x[165] = if has_exo_dbl_n { 1.0 } else { 0.0 };
            // Also populate 31..37 with key fused heterocycle positions
            if in_6 && !in_5 && arom_ns_ring.len() == 1 && r_s == 0 && r_o == 0 {
                let n_idx = arom_ns_ring[0];
                let d_n = dist[n_idx];
                if n_bh_fused >= 2 {
                    if d_n == 1 {
                        x[31] = 1.0; // quin C2
                    } else if d_n == 2 && adj_bh_cnt == 0 {
                        x[32] = 1.0; // quin C3
                    } else if d_n == 3 && adj_bh_cnt >= 1 {
                        x[33] = 1.0; // quin C4
                    } else if d_n == 2 && adj_bh_cnt >= 1 {
                        x[34] = 1.0; // quin C8
                    }
                }
            }
            if in_5 && !in_6 && arom_ns_ring.len() == 1 && n_bh_fused >= 2 {
                let d_n = dist[arom_ns_ring[0]];
                if d_n == 1 {
                    x[35] = 1.0; // indole C2
                } else {
                    x[36] = 1.0; // indole C3
                }
            }
            // 166..202: C vs CH, in_5 x substituent, exact fused position & ring-heteroatom distances
            x[166] = if a.h_count > 0 { 1.0 } else { 0.0 };
            x[167] = if a.formal_charge != 0 { 1.0 } else { 0.0 };
            x[168] = if in_5 && a.h_count > 0 { 1.0 } else { 0.0 };
            x[169] = if in_6 && a.h_count > 0 { 1.0 } else { 0.0 };
            x[170] =
                if in_5 && !in_6 && adj_n >= 1 && r_o == 0 && r_s == 0 && arom_ns_ring.len() == 1 {
                    1.0
                } else {
                    0.0
                };
            x[171] = if in_5 && !in_6 && adj_o >= 1 && arom_ns_ring.is_empty() {
                1.0
            } else {
                0.0
            };
            x[172] = if in_5 && !in_6 && adj_s >= 1 && arom_ns_ring.is_empty() {
                1.0
            } else {
                0.0
            };
            x[173] = if in_5 && !in_6 && beta_o >= 1 && arom_ns_ring.is_empty() {
                1.0
            } else {
                0.0
            };
            x[174] = if in_5 && !in_6 && beta_s >= 1 && arom_ns_ring.is_empty() {
                1.0
            } else {
                0.0
            };
            // 5-ring x ipso/ortho substituent interactions (compact 6 classes x 2)
            if in_5 && !in_6 {
                let sum_c5 = |sc_range: &[usize], d_off: usize| -> f64 {
                    sc_range.iter().map(|&sc| x[38 + sc * 4 + d_off]).sum()
                };
                let vals = [
                    sum_c5(&[0, 1, 2, 3], 0),
                    sum_c5(&[0, 1, 2, 3], 1),
                    sum_c5(&[4, 5, 6, 7, 8], 0),
                    sum_c5(&[4, 5, 6, 7, 8], 1),
                    sum_c5(&[10, 11, 12, 13], 0),
                    sum_c5(&[10, 11, 12, 13], 1),
                    sum_c5(&[14, 15, 16, 17, 18, 19], 0),
                    sum_c5(&[14, 15, 16, 17, 18, 19], 1),
                    sum_c5(&[22, 23], 0),
                    sum_c5(&[22, 23], 1),
                    sum_c5(&[26, 27], 0),
                    sum_c5(&[26, 27], 1),
                ];
                x[175..187].copy_from_slice(&vals);
            }
            // Exact same-ring distances to aromatic N / O / S in fused 6+6 / 6+5 systems
            if n_bh_fused >= 2 && in_6 {
                x[187] = if arom_ns_ring.iter().any(|&nu| fused_dist[nu] == 1) {
                    1.0
                } else {
                    0.0
                };
                x[188] = if arom_ns_ring.iter().any(|&nu| fused_dist[nu] == 2) {
                    1.0
                } else {
                    0.0
                };
                x[189] = if arom_ns_ring.iter().any(|&nu| fused_dist[nu] == 3) {
                    1.0
                } else {
                    0.0
                };
                x[190] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "N" && fused_dist[u] == 1)
                {
                    1.0
                } else {
                    0.0
                };
                x[191] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "N" && fused_dist[u] == 2)
                {
                    1.0
                } else {
                    0.0
                };
                x[192] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "N" && fused_dist[u] == 3)
                {
                    1.0
                } else {
                    0.0
                };
                x[193] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "O" && fused_dist[u] == 1)
                {
                    1.0
                } else {
                    0.0
                };
                x[194] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "O" && fused_dist[u] == 2)
                {
                    1.0
                } else {
                    0.0
                };
                x[195] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "S" && fused_dist[u] == 1)
                {
                    1.0
                } else {
                    0.0
                };
                x[196] = if (0..n)
                    .any(|u| env.aromatic[u] && env.atoms[u].element == "S" && fused_dist[u] == 2)
                {
                    1.0
                } else {
                    0.0
                };
                // Fused benzene ring adjacent to non-aromatic heteroatom (e.g. chromane/benzodioxole/indane)
                x[197] = if nbs
                    .iter()
                    .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "O")
                    && adj_bh_cnt == 0
                {
                    1.0
                } else {
                    0.0
                };
                x[198] = if is_bh(idx)
                    && nbs
                        .iter()
                        .any(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N")
                {
                    1.0
                } else {
                    0.0
                };
                x[199] = if is_bh(idx)
                    && nbs
                        .iter()
                        .any(|e| env.aromatic[e.to] && env.atoms[e.to].element == "O")
                {
                    1.0
                } else {
                    0.0
                };
                x[200] = if is_bh(idx)
                    && nbs
                        .iter()
                        .any(|e| env.aromatic[e.to] && env.atoms[e.to].element == "S")
                {
                    1.0
                } else {
                    0.0
                };
                x[201] = if is_bh(idx) && n_bh_fused >= 4 {
                    1.0
                } else {
                    0.0
                };
            }
            // 202..226: pyrrole-like (pi-donor) vs pyridine-like (pi-acceptor) ring N,
            // Se beta/alpha, ureide/pyridone, and fused 6+6 / 6+5 ring positions.
            let is_pyrrole_n = |u: usize| {
                env.aromatic[u]
                    && env.atoms[u].element == "N"
                    && (env.atoms[u].h_count >= 1 || env.edges[u].len() >= 3)
            };
            let is_pyridine_n = |u: usize| {
                env.aromatic[u]
                    && env.atoms[u].element == "N"
                    && env.atoms[u].h_count == 0
                    && env.edges[u].len() == 2
            };
            let mut adj_pyrrole_n = 0usize;
            let mut beta_pyrrole_n = 0usize;
            let mut gamma_pyrrole_n = 0usize;
            let mut adj_pyridine_n = 0usize;
            let mut beta_pyridine_n = 0usize;
            let mut gamma_pyridine_n = 0usize;
            let mut r_n_pyrrole = 0usize;
            let mut beta_se = 0usize;
            for &nu in &arom_ns_ring {
                if is_pyrrole_n(nu) {
                    r_n_pyrrole += 1;
                    match dist[nu] {
                        1 => adj_pyrrole_n += 1,
                        2 => beta_pyrrole_n += 1,
                        3 => gamma_pyrrole_n += 1,
                        _ => {}
                    }
                } else if is_pyridine_n(nu) {
                    match dist[nu] {
                        1 => adj_pyridine_n += 1,
                        2 => beta_pyridine_n += 1,
                        3 => gamma_pyridine_n += 1,
                        _ => {}
                    }
                }
            }
            for (u, &du) in dist.iter().enumerate().take(n) {
                if env.aromatic[u] && du == 2 && env.atoms[u].element == "Se" {
                    beta_se += 1;
                }
            }
            x[202] = adj_pyrrole_n as f64;
            x[203] = beta_pyrrole_n as f64;
            x[204] = gamma_pyrrole_n as f64;
            x[205] = adj_pyridine_n as f64;
            x[206] = beta_pyridine_n as f64;
            x[207] = gamma_pyridine_n as f64;
            x[208] = if is_bh(idx) && adj_pyrrole_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[209] = if is_bh(idx) && adj_pyridine_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[210] = if in_5 && in_6 && is_bh(idx) { 1.0 } else { 0.0 };
            x[211] = beta_se as f64;
            x[212] = if in_5 && r_se >= 1 && adj_se >= 1 {
                1.0
            } else {
                0.0
            };
            x[213] = if in_5 && r_se >= 1 && beta_se >= 1 {
                1.0
            } else {
                0.0
            };
            x[214] = if has_exo_o_dbl && adj_n >= 2 {
                1.0
            } else {
                0.0
            };
            x[215] = if has_exo_o_dbl && adj_n == 1 && adj_bh_cnt >= 1 {
                1.0
            } else {
                0.0
            };
            x[216] = if in_6
                && adj_pyridine_n >= 1
                && beta_pyridine_n == 0
                && !is_bh(idx)
                && n_bh_fused >= 2
            {
                1.0
            } else {
                0.0
            };
            x[217] = if in_6 && beta_pyridine_n >= 1 && !is_bh(idx) && n_bh_fused >= 2 {
                1.0
            } else {
                0.0
            };
            x[218] = if in_6 && gamma_pyridine_n >= 1 && !is_bh(idx) && n_bh_fused >= 2 {
                1.0
            } else {
                0.0
            };
            x[219] = if in_6 && has_exo_o_dbl && adj_n >= 1 && !has_exo_s_dbl {
                1.0
            } else {
                0.0
            };
            x[220] = if in_5 && r_n_pyrrole >= 1 && adj_pyridine_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[221] = if in_5 && r_n_pyrrole >= 1 && adj_bh_cnt >= 1 && adj_n == 0 {
                1.0
            } else {
                0.0
            };
            x[222] = if in_5 && r_n_pyrrole >= 1 && adj_pyrrole_n >= 1 && adj_bh_cnt == 0 {
                1.0
            } else {
                0.0
            };
            x[223] = if in_6 && adj_o >= 1 && beta_o == 0 && has_exo_o_dbl {
                1.0
            } else {
                0.0
            };
            x[224] = if in_5 && r_o >= 1 && adj_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[225] = if in_5 && r_s >= 1 && adj_s >= 1 {
                1.0
            } else {
                0.0
            };
            // 226..240: 2-alkoxy/amino pyridine, pyridazine/pyrimidine exact positions,
            // oxazole positions, coumarin/2-pyrone fused lactone, and ipso-isocyanate.
            let ipso_or_oh = nbs.iter().any(|e| {
                !env.aromatic[e.to]
                    && env.atoms[e.to].element == "O"
                    && !env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != idx && env_is_carbonyl_c(env, e2.to))
            });
            let ipso_nr2 = nbs
                .iter()
                .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "N");
            let ipso_isocyanate = nbs.iter().any(|e| {
                !env.aromatic[e.to]
                    && env.atoms[e.to].element == "N"
                    && env.edges[e.to].iter().any(|e2| {
                        e2.to != idx
                            && env.atoms[e2.to].element == "C"
                            && env.edges[e2.to]
                                .iter()
                                .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                            && env.edges[e2.to]
                                .iter()
                                .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "N")
                    })
            });
            let d_nn_ring = if arom_ns_ring.len() == 2 {
                same_ring_arom_distances(env, arom_ns_ring[0], 4)[arom_ns_ring[1]]
            } else {
                usize::MAX
            };
            x[226] = if adj_pyridine_n >= 1 && ipso_or_oh {
                1.0
            } else {
                0.0
            };
            x[227] = if adj_pyridine_n >= 1 && ipso_nr2 {
                1.0
            } else {
                0.0
            };
            x[228] = if in_6 && !in_5 && d_nn_ring == 1 && adj_pyridine_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[229] = if in_6 && !in_5 && d_nn_ring == 1 && beta_pyridine_n >= 1 {
                1.0
            } else {
                0.0
            };
            x[230] = if in_6 && !in_5 && d_nn_ring == 2 && adj_pyridine_n >= 2 {
                1.0
            } else {
                0.0
            };
            x[231] = if in_6 && !in_5 && d_nn_ring == 2 && adj_pyridine_n == 1 {
                1.0
            } else {
                0.0
            };
            x[232] = if in_6 && !in_5 && d_nn_ring == 2 && adj_pyridine_n == 0 {
                1.0
            } else {
                0.0
            };
            x[233] = if in_5 && r_o >= 1 && arom_ns_ring.len() == 1 && adj_n >= 1 && adj_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[234] = if in_5 && r_o >= 1 && arom_ns_ring.len() == 1 && adj_o >= 1 && adj_n == 0 {
                1.0
            } else {
                0.0
            };
            x[235] = if in_5 && r_o >= 1 && arom_ns_ring.len() == 1 && adj_n >= 1 && adj_o == 0 {
                1.0
            } else {
                0.0
            };
            x[236] = if in_6 && n_bh_fused >= 2 && has_exo_o_dbl && adj_o >= 1 {
                1.0
            } else {
                0.0
            };
            x[237] = if in_6 && n_bh_fused >= 2 && r_o >= 1 && beta_o == 1 && is_bh(idx) {
                1.0
            } else {
                0.0
            };
            x[238] = if in_6 && n_bh_fused >= 2 && r_o >= 1 && r_co >= 1 && !is_bh(idx) {
                1.0
            } else {
                0.0
            };
            x[239] = if ipso_isocyanate { 1.0 } else { 0.0 };
            // 240..248: exact aromatic ring-system class indicators.
            let fused_5_adj = (0..n).any(|u| {
                env.aromatic[u]
                    && fused_dist[u] <= 3
                    && in_small_ring(env, u, 5)
                    && !in_small_ring(env, u, 6)
            });
            let mono6 = in_6 && !in_5 && n_bh_fused == 0;
            let mono5 = in_5 && !in_6 && n_bh_fused == 0;
            let fused_6_6 = in_6 && !in_5 && !fused_5_adj && n_bh_fused == 2 && !is_bh(idx);
            let fused_6_5_on6 = in_6 && !in_5 && fused_5_adj && n_bh_fused >= 2 && !is_bh(idx);
            let fused_6_5_on5 = in_5 && !in_6 && n_bh_fused >= 2 && !is_bh(idx);
            let fused_6_6_bh = is_bh(idx) && n_bh_fused == 2 && !fused_5_adj && !in_5;
            let fused_6_5_bh = is_bh(idx) && (in_5 || fused_5_adj);
            let poly_3plus = n_bh_fused >= 3;
            x[240] = if mono6 { 1.0 } else { 0.0 };
            x[241] = if mono5 { 1.0 } else { 0.0 };
            x[242] = if fused_6_6 { 1.0 } else { 0.0 };
            x[243] = if fused_6_5_on6 { 1.0 } else { 0.0 };
            x[244] = if fused_6_5_on5 { 1.0 } else { 0.0 };
            x[245] = if fused_6_6_bh { 1.0 } else { 0.0 };
            x[246] = if fused_6_5_bh { 1.0 } else { 0.0 };
            x[247] = if poly_3plus { 1.0 } else { 0.0 };

            // 248..296: 2 path-types (same-ring, cross-ring) x 6 targets
            // (bh, pyridine-N, pyrrole-N, furan-O, thiophene-S, ring-CO) x 4 dists (0,1,2,3).
            for u in 0..n {
                if !env.aromatic[u] {
                    continue;
                }
                let t_idx = if is_bh(u) {
                    Some(0usize)
                } else if is_pyridine_n(u) {
                    Some(1)
                } else if is_pyrrole_n(u) {
                    Some(2)
                } else if env.atoms[u].element == "O" {
                    Some(3)
                } else if env.atoms[u].element == "S" {
                    Some(4)
                } else if env.edges[u]
                    .iter()
                    .any(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark == "=")
                {
                    Some(5)
                } else {
                    None
                };
                if let Some(ti) = t_idx {
                    let sd = dist[u];
                    if sd <= 3 {
                        x[248 + ti * 4 + sd] = 1.0;
                    }
                    let fd = fused_dist[u];
                    if fd <= 3 && sd > 3 {
                        x[272 + ti * 4 + fd] = 1.0;
                    }
                }
            }

            // Helper: coarse substituent class for cross-features:
            // 0=EDG(OH/OR/OAr/OCOR/NH2/NR2/NHCOR), 1=EWG(NO2/CN/CHO/COR/COOH/COOR/CONR2/CF3/SO2),
            // 2=alkyl(CH3/CH2/CH/C4/alkene/alkyne), 3=halo(F/Cl/Br/I), plus fine 0..5 for fused.
            let coarse_exo = |sc: usize| -> Option<usize> {
                match sc {
                    0..=7 => Some(0),
                    8 | 9 | 14..=19 | 21 => Some(1),
                    22..=25 => Some(2),
                    10..=13 => Some(3),
                    _ => None,
                }
            };
            let fine_exo = |sc: usize| -> Option<usize> {
                match sc {
                    0..=3 => Some(0),                // OH/OR
                    4..=7 => Some(1),                // NR2/NHCOR
                    8 | 9 | 14..=19 | 21 => Some(2), // EWG
                    22..=25 => Some(3),              // alkyl
                    10..=13 => Some(4),              // halo
                    _ => None,
                }
            };

            // 296..328: 5-ring heteroaromatic position (alpha vs beta) x exo class x same_ring_d (0,1,2)
            // + mono5 x {O,S,NH,=N-} x {alpha, beta}.
            if in_5 && !in_6 {
                let is_5_alpha =
                    adj_o >= 1 || adj_s >= 1 || adj_pyrrole_n >= 1 || adj_pyridine_n >= 1;
                let pos_off = usize::from(!is_5_alpha);
                for (j, &dj) in dist.iter().enumerate().take(n) {
                    if !env.aromatic[j] || dj > 2 {
                        continue;
                    }
                    for ej in &env.edges[j] {
                        if let Some(sc) = arom_sub_class(env, j, ej.to, ej) {
                            if let Some(ce) = coarse_exo(sc) {
                                x[296 + pos_off * 12 + ce * 3 + dj] += 1.0;
                            }
                        }
                    }
                }
                if mono5 {
                    let ht = if r_o >= 1 {
                        Some(0usize)
                    } else if r_s >= 1 {
                        Some(1)
                    } else if r_n_pyrrole >= 1 {
                        Some(2)
                    } else if !arom_ns_ring.is_empty() {
                        Some(3)
                    } else {
                        None
                    };
                    if let Some(h_i) = ht {
                        x[320 + h_i * 2 + pos_off] = 1.0;
                    }
                }
            }

            // 328..368: fused 6+6 / 6+5 position x exo substituent class (same-ring & cross-ring).
            if n_bh_fused >= 2 {
                let pos_flags = [
                    adj_bh_cnt >= 1 && !is_bh(idx),                // 0: alpha_to_bh
                    adj_bh_cnt == 0 && !is_bh(idx),                // 1: beta_to_bh
                    is_bh(idx),                                    // 2: bh
                    adj_pyridine_n >= 1 || adj_pyrrole_n >= 1,     // 3: alpha_to_N
                    beta_pyridine_n >= 1 || beta_pyrrole_n >= 1,   // 4: beta_to_N
                    gamma_pyridine_n >= 1 || gamma_pyrrole_n >= 1, // 5: gamma_to_N
                ];
                for (j, &fd) in fused_dist.iter().enumerate().take(n) {
                    if !env.aromatic[j] || fd > 4 {
                        continue;
                    }
                    let sd = dist[j];
                    for ej in &env.edges[j] {
                        if let Some(sc) = arom_sub_class(env, j, ej.to, ej) {
                            if let Some(fe) = fine_exo(sc) {
                                if sd <= 3 {
                                    for (pi, &pf) in pos_flags.iter().enumerate() {
                                        if pf {
                                            x[328 + pi * 5 + fe] += 1.0;
                                        }
                                    }
                                } else if (2..=4).contains(&fd) {
                                    let bh_off = usize::from(is_bh(idx));
                                    x[358 + bh_off * 5 + fe] += 1.0;
                                }
                            }
                        }
                    }
                }
            }

            // 368..380: push-pull aromatic resonance cross-features on same 6-ring:
            // strong EDG (-OH/-OR/-NH2/-NR2) + strong EWG (-NO2/-CN/-CHO/-COR/-COOR/-CONR2)
            // at ortho (1), meta (2), or para (3) x query atom's same_ring_d to the EDG (0..3).
            if in_6 {
                let mut edg_sites = Vec::new();
                let mut ewg_sites = Vec::new();
                for (j, &dj) in dist.iter().enumerate().take(n) {
                    if !env.aromatic[j] || dj > 3 {
                        continue;
                    }
                    for ej in &env.edges[j] {
                        if let Some(sc) = arom_sub_class(env, j, ej.to, ej) {
                            if matches!(sc, 0 | 1 | 4 | 5) {
                                edg_sites.push(j);
                            } else if matches!(sc, 8 | 15 | 16 | 17 | 18 | 19) {
                                ewg_sites.push(j);
                            }
                        }
                    }
                }
                for &edg in &edg_sites {
                    let edg_d = dist[edg];
                    if edg_d > 3 {
                        continue;
                    }
                    let d_from_edg = same_ring_arom_distances(env, edg, 4);
                    for &ewg in &ewg_sites {
                        let rel = d_from_edg[ewg];
                        if (1..=3).contains(&rel) {
                            x[368 + (rel - 1) * 4 + edg_d] = 1.0;
                        }
                    }
                }
            }

            // R9-2 Family 1 (380..410): 5-ring di-/tri-heteroatom aromatic topology
            // (1,3-oxazole, isoxazole, 1,3-thiazole, isothiazole, imidazole, pyrazole, tri/tetrazole)
            // plus fused-to-6 variants.
            if in_5 {
                let is_pyrrole_n = |u: usize| -> bool {
                    env.atoms[u].element == "N"
                        && env.aromatic[u]
                        && (env.atoms[u].h_count >= 1
                            || env.edges[u].iter().any(|e| !env.aromatic[e.to]))
                };
                let n_pyr_5 = arom_ns_ring.iter().filter(|&&u| is_pyrrole_n(u)).count();
                let n_py_5 = arom_ns_ring.len() - n_pyr_5;
                let adj_to_el = |el: &str| {
                    dist.iter()
                        .enumerate()
                        .take(n)
                        .any(|(u, &du)| du == 1 && env.aromatic[u] && env.atoms[u].element == el)
                };
                let adj_to_py_n = arom_ns_ring
                    .iter()
                    .any(|&u| !is_pyrrole_n(u) && dist[u] == 1);
                let adj_to_pyr_n = arom_ns_ring
                    .iter()
                    .any(|&u| is_pyrrole_n(u) && dist[u] == 1);
                let fused_b = usize::from(n_bh_fused >= 2);
                if r_o == 1 && n_py_5 == 1 && arom_ns_ring.len() == 1 {
                    let o_u = (0..n)
                        .find(|&u| env.aromatic[u] && dist[u] <= 3 && env.atoms[u].element == "O");
                    let nu = arom_ns_ring[0];
                    let o_n_adj =
                        o_u.is_some_and(|ou| same_ring_arom_distances(env, ou, 3)[nu] == 1);
                    if !o_n_adj {
                        // 1,3-oxazole
                        if adj_to_el("O") && adj_to_py_n {
                            x[380 + fused_b] = 1.0; // C2
                        } else if adj_to_el("O") {
                            x[382 + fused_b] = 1.0; // C5
                        } else if adj_to_py_n {
                            x[384 + fused_b] = 1.0; // C4
                        }
                    } else if adj_to_py_n {
                        x[386] = 1.0; // isoxazole C3
                    } else if adj_to_el("O") {
                        x[387] = 1.0; // isoxazole C5
                    } else {
                        x[388] = 1.0; // isoxazole C4
                    }
                } else if r_s == 1 && n_py_5 == 1 && arom_ns_ring.len() == 1 {
                    let s_u = (0..n)
                        .find(|&u| env.aromatic[u] && dist[u] <= 3 && env.atoms[u].element == "S");
                    let nu = arom_ns_ring[0];
                    let s_n_adj =
                        s_u.is_some_and(|su| same_ring_arom_distances(env, su, 3)[nu] == 1);
                    if !s_n_adj {
                        // 1,3-thiazole
                        if adj_to_el("S") && adj_to_py_n {
                            x[389 + fused_b] = 1.0; // C2
                        } else if adj_to_el("S") {
                            x[391 + fused_b] = 1.0; // C5
                        } else if adj_to_py_n {
                            x[393 + fused_b] = 1.0; // C4
                        }
                    } else if adj_to_py_n {
                        x[395] = 1.0; // isothiazole C3
                    } else if adj_to_el("S") {
                        x[396] = 1.0; // isothiazole C5
                    } else {
                        x[397] = 1.0; // isothiazole C4
                    }
                } else if r_o == 0 && r_s == 0 && arom_ns_ring.len() == 2 {
                    let d_nn = same_ring_arom_distances(env, arom_ns_ring[0], 3)[arom_ns_ring[1]];
                    if d_nn == 2 {
                        // imidazole
                        if adj_to_py_n && adj_to_pyr_n {
                            x[398 + fused_b] = 1.0; // C2
                        } else if adj_to_py_n {
                            x[400 + fused_b] = 1.0; // C4
                        } else if adj_to_pyr_n {
                            x[402 + fused_b] = 1.0; // C5
                        }
                    } else if adj_to_py_n || adj_to_pyr_n {
                        x[404 + fused_b] = 1.0; // pyrazole C3/C5
                    } else {
                        x[406] = 1.0; // pyrazole C4
                    }
                } else if arom_ns_ring.len() >= 3 {
                    let adj_n_cnt = arom_ns_ring.iter().filter(|&&u| dist[u] == 1).count();
                    x[407] = 1.0;
                    if adj_n_cnt >= 2 {
                        x[408] = 1.0;
                    } else if adj_n_cnt == 1 {
                        x[409] = 1.0;
                    }
                }
            }

            // R9-2 Family 2 (410..426): aromatic/conjugated 6-ring with endocyclic C=O
            // (coumarin/pyrone/pyridone/quinolinone) x d_to_ring_CO (0..3) x (mono vs fused).
            if in_6 && r_co >= 1 {
                let d_rco = (0..n)
                    .filter(|&u| {
                        env.aromatic[u]
                            && dist[u] <= 3
                            && env.atoms[u].element == "C"
                            && env.edges[u].iter().any(|e| {
                                !env.aromatic[e.to]
                                    && env.atoms[e.to].element == "O"
                                    && e.mark == "="
                            })
                    })
                    .map(|u| dist[u])
                    .min()
                    .unwrap_or(9);
                let fused_b = usize::from(n_bh_fused >= 2);
                if d_rco <= 3 {
                    if r_o >= 1 {
                        x[410 + fused_b * 4 + d_rco] = 1.0;
                    }
                    if !arom_ns_ring.is_empty() {
                        x[418 + fused_b * 4 + d_rco] = 1.0;
                    }
                }
            }

            // R9-2 Family 7 (426..434): heterocumulene (-N=C=O, -N=C=S, -N=C=N-) x dist 0..3.
            for (j, &dj) in dist.iter().enumerate().take(n) {
                if !env.aromatic[j] || dj > 3 {
                    continue;
                }
                for ej in &env.edges[j] {
                    if env.aromatic[ej.to] || env.atoms[ej.to].element != "N" {
                        continue;
                    }
                    for e2 in &env.edges[ej.to] {
                        if e2.to == j || e2.mark != "=" || env.atoms[e2.to].element != "C" {
                            continue;
                        }
                        let is_nco = env.edges[e2.to].iter().any(|e3| {
                            e3.to != ej.to && e3.mark == "=" && env.atoms[e3.to].element == "O"
                        });
                        let is_ncs_or_ncn = env.edges[e2.to].iter().any(|e3| {
                            e3.to != ej.to
                                && e3.mark == "="
                                && matches!(env.atoms[e3.to].element.as_str(), "S" | "N")
                        });
                        if is_nco {
                            x[426 + dj] = 1.0;
                        } else if is_ncs_or_ncn {
                            x[430 + dj] = 1.0;
                        }
                    }
                }
            }

            // R9-2 Family 9 (434..456): fused multi-aza & amino/EDG-naphthalene + purine/xanthine.
            if n_bh_fused >= 2 {
                let n_arom_fused = (0..n)
                    .filter(|&u| {
                        env.aromatic[u] && fused_dist[u] <= 4 && env.atoms[u].element == "N"
                    })
                    .count();
                if in_6 && n_arom_fused >= 2 {
                    for u in 0..n {
                        if env.aromatic[u] && env.atoms[u].element == "N" {
                            let sr = dist[u];
                            let cr = fused_dist[u];
                            if sr <= 3 {
                                x[434 + sr] = 1.0;
                            } else if (1..=4).contains(&cr) {
                                x[438 + cr - 1] = 1.0;
                            }
                        }
                    }
                }
                // Cross-ring distance to EDG (and specifically NH2/NR2) on fused 6,6 systems.
                if in_6 {
                    for u in 0..n {
                        if !env.aromatic[u] || dist[u] <= 3 {
                            continue;
                        }
                        let cr = fused_dist[u];
                        if !(1..=4).contains(&cr) {
                            continue;
                        }
                        for eu in &env.edges[u] {
                            if let Some(sc) = arom_sub_class(env, u, eu.to, eu) {
                                if matches!(sc, 0 | 1 | 4 | 5) {
                                    x[442 + cr - 1] = 1.0;
                                }
                                if matches!(sc, 4 | 5) {
                                    x[446 + cr - 1] = 1.0;
                                }
                            }
                        }
                    }
                }
                // Purine / xanthine (>=3 fused ring N + ring C=O).
                let n_rco_fused = (0..n)
                    .filter(|&u| {
                        env.aromatic[u]
                            && fused_dist[u] <= 4
                            && env.atoms[u].element == "C"
                            && env.edges[u].iter().any(|e| {
                                !env.aromatic[e.to]
                                    && env.atoms[e.to].element == "O"
                                    && e.mark == "="
                            })
                    })
                    .count();
                if n_arom_fused >= 3 && n_rco_fused >= 1 {
                    x[450] = 1.0;
                    let adj_n = nbs
                        .iter()
                        .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N")
                        .count();
                    if adj_n >= 2 {
                        x[451] = 1.0;
                    } else if adj_n == 1 {
                        x[452] = 1.0;
                    }
                    if is_bh(idx) {
                        x[453] = 1.0;
                    }
                    if nbs.iter().any(|e| {
                        !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark == "="
                    }) {
                        x[454] = 1.0;
                    }
                    if a.h_count == 1 {
                        x[455] = 1.0;
                    }
                }
            }

            // R9b-1/R10-3 Fix 3 (456..478, 498..514): strictly ring-scoped 6-ring
            // alpha,beta-unsaturated lactone/pyrone/coumarin/pyridone & fused bicyclic
            // gamma-to-fusion position crossed with same-ring / cross-ring N / EDG.
            if n_bh_fused >= 2 && in_6 {
                let adj_b = usize::from(!is_bh(idx) && adj_bh_cnt == 1);
                let has_sr_n = arom_ns_ring.iter().any(|&u| dist[u] <= 3);
                let has_cr_n = (0..n).any(|u| {
                    env.aromatic[u]
                        && dist[u] > 3
                        && fused_dist[u] <= 4
                        && env.atoms[u].element == "N"
                });
                let has_cr_edg = (0..n).any(|u| {
                    env.aromatic[u]
                        && dist[u] > 3
                        && fused_dist[u] <= 4
                        && env.edges[u].iter().any(|eu| {
                            arom_sub_class(env, u, eu.to, eu)
                                .is_some_and(|sc| matches!(sc, 0 | 1 | 4 | 5))
                        })
                });
                if has_sr_n {
                    x[498 + adj_b * 4] = 1.0;
                }
                if has_cr_n {
                    x[498 + adj_b * 4 + 1] = 1.0;
                }
                if has_cr_edg {
                    x[498 + adj_b * 4 + 2] = 1.0;
                }
                if !has_sr_n && !has_cr_n && !has_cr_edg {
                    x[498 + adj_b * 4 + 3] = 1.0;
                }
                // R10-3/R10b Fix 1 (514..522): peri/ortho cross-ring bridgehead substituent on
                // fused rings split by partner ring size: 5-ring (514..518: benzofuran C7, indole C7,
                // benzothiophene C7) vs 6-ring (518..522: coumarin/chromone C8/C5, quinoline C8).
                if !is_bh(idx) && adj_bh_cnt == 1 {
                    for e in nbs {
                        if !env.aromatic[e.to] || !is_bh(e.to) {
                            continue;
                        }
                        for e2 in &env.edges[e.to] {
                            let v = e2.to;
                            if v == idx || dist[v] <= 3 {
                                continue;
                            }
                            let p_off = if in_small_ring(env, v, 6) && !in_small_ring(env, v, 5) {
                                4usize
                            } else {
                                0usize
                            };
                            if env.atoms[v].element == "O" {
                                x[514 + p_off] = 1.0;
                            } else if env.atoms[v].element == "C"
                                && env.edges[v].iter().any(|e3| {
                                    !env.aromatic[e3.to]
                                        && env.atoms[e3.to].element == "O"
                                        && e3.mark == "="
                                })
                            {
                                x[515 + p_off] = 1.0;
                            } else if env.atoms[v].element == "N" {
                                x[516 + p_off] = 1.0;
                            } else if env.atoms[v].element == "S" {
                                x[517 + p_off] = 1.0;
                            }
                        }
                    }
                }
            }
            if in_6 {
                let rd = same_6ring_heavy_distances(env, idx, 4);
                let has_any_ring_o = (0..n).any(|u| rd[u] <= 3 && env.atoms[u].element == "O");
                let has_any_ring_n = (0..n).any(|u| rd[u] <= 3 && env.atoms[u].element == "N");
                let d_any_rco = (0..n)
                    .filter(|&u| {
                        rd[u] <= 3
                            && env.atoms[u].element == "C"
                            && env.edges[u].iter().any(|e| {
                                !env.aromatic[e.to]
                                    && env.atoms[e.to].element == "O"
                                    && e.mark == "="
                            })
                    })
                    .map(|u| rd[u])
                    .min()
                    .unwrap_or(9);
                let fused_b = usize::from(n_bh_fused >= 2);
                if d_any_rco <= 3 {
                    if has_any_ring_o {
                        x[456 + fused_b * 4 + d_any_rco] = 1.0;
                    }
                    if has_any_ring_n {
                        x[464 + fused_b * 4 + d_any_rco] = 1.0;
                    }
                    // R9c-1/R10-3 Fix 2 (472..478, 506..514): strictly ring-scoped
                    // 2-pyrone/coumarin vs 4-pyrone.
                    if has_any_ring_o {
                        let adj_to_ring_o = nbs
                            .iter()
                            .any(|e| rd[e.to] == 1 && env.atoms[e.to].element == "O");
                        let d_to_ring_o = (0..n)
                            .filter(|&u| rd[u] <= 3 && env.atoms[u].element == "O")
                            .map(|u| rd[u])
                            .min()
                            .unwrap_or(9);
                        if !adj_to_ring_o && !is_bh(idx) {
                            x[506 + d_any_rco] = 1.0;
                        }
                        if d_to_ring_o == 3 {
                            x[510 + d_any_rco] = 1.0;
                        }
                        if d_any_rco == 2 && !adj_to_ring_o && !is_bh(idx) {
                            x[472] = 1.0; // coumarin/2-pyrone C4
                            if fused_b == 1 {
                                x[477] = 1.0;
                            }
                        } else if d_any_rco == 2 && adj_to_ring_o {
                            x[473] = 1.0; // 4-pyrone C2/C6
                        } else if d_any_rco == 2 && is_bh(idx) {
                            x[474] = 1.0;
                        }
                        if d_any_rco == 0 && adj_to_ring_o {
                            x[475] = 1.0; // 2-pyrone/coumarin C=O
                        } else if d_any_rco == 0 && !adj_to_ring_o && d_to_ring_o == 3 {
                            x[476] = 1.0; // 4-pyrone C=O
                        }
                    }
                }
            }
        }
        AdditivityHead::C13Alkene | AdditivityHead::H1AlkeneCH => {
            if (a.h_count as usize) <= 2 {
                x[a.h_count as usize] = 1.0;
            }
            for (k, &rs) in r_sizes.iter().enumerate() {
                if rs {
                    x[3 + k] = 1.0;
                }
            }
            if in_ring {
                x[8] = 1.0;
            }
            // Collect ALL matching alkene partner edges and average features symmetrically
            // so Kekulé-variable antiaromatic polyenes (e.g. pentalene) are strictly
            // atom-order-invariant regardless of edge iteration order.
            let partner_edges: Vec<&EnvEdge> = nbs
                .iter()
                .filter(|e| {
                    (e.mark == "=" || (!env.aromatic[idx] && e.mark == "*"))
                        && env.atoms[e.to].element == "C"
                })
                .collect();
            if !partner_edges.is_empty() {
                let inv_k = 1.0 / partner_edges.len() as f64;
                for pe in &partner_edges {
                    let p = pe.to;
                    let is_antiarom_star = pe.mark == "*";
                    let fb = &env.bonds[pe.bond_idx];
                    let ez_state: i8 = if is_antiarom_star || is_in_ring_upto(&env.edges, idx, p, 8)
                    {
                        0
                    } else {
                        match fb.stereo {
                            BondStereoTag::Trans => 1, // E
                            BondStereoTag::Cis => -1,  // Z
                            _ => {
                                let dir_sign = |center: usize, other: usize| -> Option<i8> {
                                    let mut seen_sign: Option<i8> = None;
                                    for e in &env.edges[center] {
                                        if e.to == other {
                                            continue;
                                        }
                                        let eb = &env.bonds[e.bond_idx];
                                        let raw = match eb.stereo {
                                            BondStereoTag::Slash => 1i8,
                                            BondStereoTag::Backslash => -1i8,
                                            _ => continue,
                                        };
                                        let s = if eb.a == center { raw } else { -raw };
                                        if seen_sign.is_none() {
                                            seen_sign = Some(s);
                                        }
                                    }
                                    seen_sign
                                };
                                match (dir_sign(idx, p), dir_sign(p, idx)) {
                                    (Some(su), Some(sv)) if su == sv => -1, // Z
                                    (Some(su), Some(sv)) if su != sv => 1,  // E
                                    _ => 0,
                                }
                            }
                        }
                    };
                    if ez_state == 1 {
                        x[9] += inv_k;
                    } else if ez_state == -1 {
                        x[10] += inv_k;
                    } else {
                        x[11] += inv_k;
                    }
                    let mut n_alpha_alkyl = 0usize;
                    let mut n_alpha_co = 0usize;
                    let mut n_beta_co = 0usize;
                    let mut is_alpha_ketone = false;
                    let mut is_beta_ketone = false;
                    let mut has_conj = false;
                    let mut has_allenic = false;
                    let mut has_enol_enamine = false;
                    let is_ketone_c = |u: usize| {
                        env_is_carbonyl_c(env, u)
                            && !env.edges[u].iter().any(|e2| {
                                e2.mark.is_empty()
                                    && matches!(env.atoms[e2.to].element.as_str(), "O" | "N" | "Cl")
                            })
                            && env.atoms[u].h_count == 0
                    };
                    for e in nbs {
                        if e.to == p {
                            continue;
                        }
                        if e.mark == "=" && env.atoms[e.to].element == "C" {
                            has_allenic = true;
                        }
                        if env_is_carbonyl_c(env, e.to) {
                            n_alpha_co += 1;
                            if is_ketone_c(e.to) {
                                is_alpha_ketone = true;
                            }
                        }
                        if env.edges[e.to].iter().any(|e2| {
                            e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C"
                        }) {
                            has_conj = true;
                        }
                        if matches!(env.atoms[e.to].element.as_str(), "O" | "N") {
                            has_enol_enamine = true;
                        }
                        if env.atoms[e.to].element == "C"
                            && !env.aromatic[e.to]
                            && !env_is_carbonyl_c(env, e.to)
                        {
                            n_alpha_alkyl += 1;
                        }
                        if let Some(sc) = alkene_sub_class(env, e.to) {
                            x[18 + sc] += inv_k; // geminal
                        }
                    }
                    let p_subs: Vec<usize> = env.edges[p]
                        .iter()
                        .filter(|e| e.to != idx)
                        .map(|e| e.to)
                        .collect();
                    let p_hc = env.atoms[p].h_count;
                    for &ps in &p_subs {
                        if env_is_carbonyl_c(env, ps) {
                            n_beta_co += 1;
                            if is_ketone_c(ps) {
                                is_beta_ketone = true;
                            }
                        }
                        if let Some(sc) = alkene_sub_class(env, ps) {
                            if p_subs.len() == 1 {
                                match ez_state {
                                    1 => x[18 + 26 + sc] += inv_k,  // E => H is cis to sub
                                    -1 => x[18 + 52 + sc] += inv_k, // Z => H is trans to sub
                                    _ => x[18 + 78 + sc] += inv_k,  // unknown
                                }
                            } else {
                                x[18 + 78 + sc] += inv_k; // gem-disub partner avg
                            }
                        }
                    }
                    if has_conj {
                        x[12] += inv_k;
                    }
                    if has_allenic {
                        x[13] += inv_k;
                    }
                    if n_alpha_co >= 1 {
                        x[14] += inv_k;
                    }
                    if n_beta_co >= 1 {
                        x[15] += inv_k;
                    }
                    if n_alpha_co >= 1 && n_beta_co >= 1 {
                        x[16] += inv_k;
                        x[123] += inv_k;
                    }
                    if has_enol_enamine {
                        x[17] += inv_k;
                    }
                    if n_alpha_alkyl >= 2 {
                        x[122] += inv_k;
                    }
                    if is_antiarom_star {
                        x[124] += inv_k;
                    }
                    if r_sizes[3] && n_beta_co >= 1 && n_alpha_alkyl >= 1 {
                        x[125] += inv_k;
                    }
                    if r_sizes[3] && n_alpha_co >= 1 && n_beta_co >= 1 {
                        x[126] += inv_k;
                    }
                    if r_sizes[3]
                        && (n_alpha_co >= 1 || n_beta_co >= 1)
                        && nbs
                            .iter()
                            .chain(env.edges[p].iter())
                            .any(|e| env.atoms[e.to].element == "O" && e.mark.is_empty())
                    {
                        x[127] += inv_k;
                    }
                    // 128..136: terminal & acyclic enone alpha/beta features.
                    if n_alpha_co >= 1 && a.h_count == 1 && p_hc == 2 {
                        x[128] += inv_k;
                    }
                    if n_beta_co >= 1 && a.h_count == 2 && p_hc == 1 {
                        x[129] += inv_k;
                    }
                    if n_alpha_co >= 1 && n_beta_co == 0 && !in_ring {
                        x[130] += inv_k;
                    }
                    if n_beta_co >= 1 && n_alpha_co == 0 && !in_ring {
                        x[131] += inv_k;
                    }
                    if n_alpha_co >= 1 && is_alpha_ketone {
                        x[132] += inv_k;
                    }
                    if n_beta_co >= 1 && is_beta_ketone {
                        x[133] += inv_k;
                    }
                    if in_ring && r_sizes[3] && n_alpha_co >= 1 {
                        x[134] += inv_k;
                    }
                    if in_ring && r_sizes[3] && n_beta_co >= 1 {
                        x[135] += inv_k;
                    }
                    // 136..160: general alkene cross-features (averaged over all =/* partner edges).
                    let is_ewg_u = |u: usize| {
                        env_is_carbonyl_c(env, u)
                            || env.edges[u].iter().any(|e2| {
                                (e2.mark == "%" && env.atoms[e2.to].element == "N")
                                    || (env.atoms[u].element == "N"
                                        && env.atoms[e2.to].element == "O")
                                    || (env.atoms[u].element == "S"
                                        && env.atoms[e2.to].element == "O")
                            })
                    };
                    let is_edg_u = |u: usize| {
                        matches!(env.atoms[u].element.as_str(), "O" | "N" | "S")
                            && !env.edges[u]
                                .iter()
                                .any(|e2| env.atoms[e2.to].element == "O")
                    };
                    let is_hal_u =
                        |u: usize| matches!(env.atoms[u].element.as_str(), "F" | "Cl" | "Br" | "I");
                    let beta_ewg = p_subs.iter().any(|&ps| is_ewg_u(ps));
                    let beta_edg = p_subs.iter().any(|&ps| is_edg_u(ps));
                    let beta_aryl = p_subs.iter().any(|&ps| env.aromatic[ps]);
                    let beta_alk = p_subs.iter().any(|&ps| {
                        !env.aromatic[ps]
                            && env.edges[ps].iter().any(|e2| {
                                e2.to != p && e2.mark == "=" && env.atoms[e2.to].element == "C"
                            })
                    });
                    let beta_alkyl = p_subs.iter().any(|&ps| {
                        env.atoms[ps].element == "C"
                            && !env.aromatic[ps]
                            && !env_is_carbonyl_c(env, ps)
                    });
                    let beta_hal = p_subs.iter().any(|&ps| is_hal_u(ps));
                    let alpha_ewg = nbs.iter().any(|e| e.to != p && is_ewg_u(e.to));
                    let alpha_edg = nbs.iter().any(|e| e.to != p && is_edg_u(e.to));
                    if a.h_count == 2 {
                        if beta_ewg {
                            x[136] += inv_k;
                        }
                        if beta_edg {
                            x[137] += inv_k;
                        }
                        if beta_aryl {
                            x[138] += inv_k;
                        }
                        if beta_alk {
                            x[139] += inv_k;
                        }
                        if beta_alkyl {
                            x[140] += inv_k;
                        }
                        if beta_hal {
                            x[141] += inv_k;
                        }
                    } else if a.h_count == 1 {
                        if alpha_ewg {
                            x[142] += inv_k;
                        }
                        if beta_ewg {
                            x[143] += inv_k;
                        }
                        if alpha_edg {
                            x[144] += inv_k;
                        }
                        if beta_edg {
                            x[145] += inv_k;
                        }
                    }
                    if in_ring && r_sizes[2] && is_alpha_ketone {
                        x[146] += inv_k;
                    }
                    if in_ring && r_sizes[2] && is_beta_ketone {
                        x[147] += inv_k;
                    }
                    if in_ring && r_sizes[3] && is_alpha_ketone {
                        x[148] += inv_k;
                    }
                    if in_ring && r_sizes[3] && is_beta_ketone {
                        x[149] += inv_k;
                    }
                    if !in_ring && is_alpha_ketone {
                        x[150] += inv_k;
                    }
                    if !in_ring && is_beta_ketone {
                        x[151] += inv_k;
                    }
                    for (k, &rs) in r_sizes.iter().enumerate() {
                        if in_ring && rs {
                            x[152 + k] += inv_k;
                        }
                    }
                    if p_subs.iter().any(|&ps| env.atoms[ps].element == "O") {
                        x[157] += inv_k;
                    }
                    if p_subs.iter().any(|&ps| env.atoms[ps].element == "N") {
                        x[158] += inv_k;
                    }
                    if beta_aryl && a.h_count == 1 {
                        x[159] += inv_k;
                    }
                    // R9-2 Family 2 (160..172): enone_beta_disubstituted, enone_beta_deg, and
                    // 6-ring conjugated lactone/lactam enones.
                    let beta_c_subs = p_subs
                        .iter()
                        .filter(|&&ps| env.atoms[ps].element == "C")
                        .count();
                    if is_beta_ketone && a.h_count == 0 {
                        x[160] += inv_k;
                    }
                    if is_beta_ketone && a.h_count == 1 {
                        x[161] += inv_k;
                    }
                    if is_beta_ketone && a.h_count == 2 {
                        x[162] += inv_k;
                    }
                    if is_alpha_ketone && a.h_count == 0 {
                        x[163] += inv_k;
                    }
                    if is_beta_ketone {
                        x[164 + beta_c_subs.min(2)] += inv_k;
                    }
                    if is_alpha_ketone && !in_ring && beta_c_subs >= 2 {
                        x[167] += inv_k;
                    }
                    if in_ring && r_sizes[3] {
                        let r_dists = heavy_ring_distances(env, idx, 4);
                        let has_ring_o =
                            (0..n).any(|u| r_dists[u] <= 3 && env.atoms[u].element == "O");
                        let has_ring_n =
                            (0..n).any(|u| r_dists[u] <= 3 && env.atoms[u].element == "N");
                        if has_ring_o && is_alpha_ketone {
                            x[168] += inv_k;
                        }
                        if has_ring_o && is_beta_ketone {
                            x[169] += inv_k;
                        }
                        if has_ring_n && is_alpha_ketone {
                            x[170] += inv_k;
                        }
                        if has_ring_n && is_beta_ketone {
                            x[171] += inv_k;
                        }
                    }
                    // R9b-1 Fix 3 (172..184): 6-ring conjugated lactone/pyrone/coumarin/pyridone
                    // WITHOUT requiring `env.aromatic[co] == true` (alpha/beta x O/N x mono/fused).
                    if in_ring && r_sizes[3] {
                        let rd = heavy_ring_distances(env, idx, 4);
                        let has_ro = (0..n).any(|u| {
                            rd[u] <= 3 && env.atoms[u].element == "O" && env_ring_info(env, u).0
                        });
                        let has_rn = (0..n).any(|u| {
                            rd[u] <= 3 && env.atoms[u].element == "N" && env_ring_info(env, u).0
                        });
                        let d_rco_any = (0..n)
                            .filter(|&u| {
                                rd[u] <= 3
                                    && env.atoms[u].element == "C"
                                    && env_ring_info(env, u).0
                                    && env.edges[u]
                                        .iter()
                                        .any(|e| env.atoms[e.to].element == "O" && e.mark == "=")
                            })
                            .map(|u| rd[u])
                            .min()
                            .unwrap_or(9);
                        let fused_ring = (0..n).any(|u| {
                            rd[u] <= 3
                                && env.edges[u].iter().filter(|e| env.aromatic[e.to]).count() >= 2
                        });
                        let fb = usize::from(fused_ring);
                        if d_rco_any == 1 && has_ro {
                            x[172 + fb] += inv_k;
                        }
                        if d_rco_any == 2 && has_ro {
                            x[174 + fb] += inv_k;
                        }
                        if d_rco_any == 1 && has_rn {
                            x[176 + fb] += inv_k;
                        }
                        if d_rco_any == 2 && has_rn {
                            x[178 + fb] += inv_k;
                        }
                        if is_beta_ketone && has_ro && fused_ring {
                            x[180] += inv_k;
                        }
                        if is_alpha_ketone && has_ro && fused_ring {
                            x[181] += inv_k;
                        }
                        if is_beta_ketone {
                            let b_deg = p_subs
                                .iter()
                                .filter(|&&ps| env.atoms[ps].element == "C")
                                .count();
                            if b_deg == 1 {
                                x[182] += inv_k;
                            } else if b_deg >= 2 {
                                x[183] += inv_k;
                            }
                        }
                        // R9c-1 Fix 2 (184..188): distinguish 2-pyrone/coumarin C4 vs 4-pyrone C2/C6.
                        if d_rco_any == 2 && has_ro {
                            let adj_to_ro = nbs.iter().any(|e| {
                                env.atoms[e.to].element == "O" && env_ring_info(env, e.to).0
                            });
                            let is_bh_alk = nbs.iter().filter(|e| env.aromatic[e.to]).count() >= 2;
                            if !adj_to_ro && !is_bh_alk {
                                x[184] += inv_k;
                                if fused_ring {
                                    x[187] += inv_k;
                                }
                            } else if adj_to_ro {
                                x[185] += inv_k;
                            } else if is_bh_alk {
                                x[186] += inv_k;
                            }
                        }
                    }
                }
            }
        }
        AdditivityHead::C13CarbonylImine => {
            let is_co = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O");
            let is_cs = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "S");
            let is_cn = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "N");
            let is_oxime = is_cn
                && nbs.iter().any(|e| {
                    e.mark == "="
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| env.atoms[e2.to].element == "O")
                });
            let is_iso = is_co && is_cn;
            let n_o_sgl = nbs
                .iter()
                .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "O")
                .count();
            let n_n_sgl = nbs
                .iter()
                .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                .count();
            let is_guan = is_cn && n_n_sgl >= 2;
            x[0] = if is_co { 1.0 } else { 0.0 };
            x[1] = if is_cs { 1.0 } else { 0.0 };
            x[2] = if is_cn { 1.0 } else { 0.0 };
            x[3] = if is_oxime { 1.0 } else { 0.0 };
            x[4] = if is_iso { 1.0 } else { 0.0 };
            x[5] = if is_guan { 1.0 } else { 0.0 };
            for (k, &rs) in r_sizes.iter().enumerate() {
                if rs {
                    x[6 + k] = 1.0;
                }
            }
            let n_alk_nbs = nbs
                .iter()
                .filter(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "C"
                        && !env.aromatic[e.to]
                        && env.edges[e.to].iter().any(|e2| {
                            e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C"
                        })
                })
                .count();
            let n_arom_nbs = nbs
                .iter()
                .filter(|e| {
                    e.mark.is_empty() && env.aromatic[e.to] && env.atoms[e.to].element == "C"
                })
                .count();
            x[11] = if r_sizes[3] && n_alk_nbs >= 2 {
                1.0
            } else {
                0.0
            };
            x[12] = if r_sizes[3] && n_arom_nbs >= 2 {
                1.0
            } else {
                0.0
            };
            x[13] = if in_ring && n_o_sgl >= 1 { 1.0 } else { 0.0 };
            x[14] = if in_ring && n_n_sgl >= 1 { 1.0 } else { 0.0 };
            x[15] = if n_n_sgl >= 1
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .filter(|e2| env_is_carbonyl_c(env, e2.to))
                            .count()
                            >= 2
                }) {
                1.0
            } else {
                0.0
            };
            x[16] = if n_o_sgl >= 1
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "O"
                        && env.edges[e.to]
                            .iter()
                            .filter(|e2| env_is_carbonyl_c(env, e2.to))
                            .count()
                            >= 2
                }) {
                1.0
            } else {
                0.0
            };
            x[17] = a.h_count as f64;
            if a.h_count >= 1 {
                x[18] += a.h_count as f64;
            }
            for e in nbs {
                if !e.mark.is_empty() {
                    continue;
                }
                if let Some(sc) = carbonyl_sub_class(env, e.to, idx) {
                    x[18 + sc] += 1.0;
                }
                for e2 in &env.edges[e.to] {
                    if e2.to == idx {
                        continue;
                    }
                    if let Some(sc2) = carbonyl_sub_class(env, e2.to, e.to) {
                        x[43 + sc2] += 1.0;
                    }
                }
            }
            x[68] = if n_n_sgl >= 2 { 1.0 } else { 0.0 };
            x[69] = if n_o_sgl >= 2 { 1.0 } else { 0.0 };
            x[70] = if n_o_sgl >= 1 && n_n_sgl >= 1 {
                1.0
            } else {
                0.0
            };
            x[71] = if nbs
                .iter()
                .any(|e| e.mark.is_empty() && env.aromatic[e.to] && !in_small_ring(env, e.to, 5))
            {
                1.0
            } else {
                0.0
            };
            x[72] = if nbs.iter().any(|e| {
                e.mark.is_empty()
                    && env.aromatic[e.to]
                    && in_small_ring(env, e.to, 5)
                    && !in_small_ring(env, e.to, 6)
            }) {
                1.0
            } else {
                0.0
            };
            x[73] = if n_alk_nbs >= 1 { 1.0 } else { 0.0 };
            x[74] = if n_alk_nbs >= 2 { 1.0 } else { 0.0 };
            x[75] = if n_arom_nbs >= 2 { 1.0 } else { 0.0 };
            x[76] = if n_n_sgl >= 1
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "S")
            {
                1.0
            } else {
                0.0
            };
            x[77] = if nbs
                .iter()
                .any(|e| env.atoms[e.to].element == "O" && env.atoms[e.to].formal_charge < 0)
            {
                1.0
            } else {
                0.0
            };
            x[78] = if a.formal_charge > 0 { 1.0 } else { 0.0 };
            x[79] = if n_arom_nbs >= 1 && n_alk_nbs >= 1 {
                1.0
            } else {
                0.0
            };
            // 80..96: ring-size strain interactions for ketones, lactones, lactams, aryl carbonyls.
            let is_ketone = is_co && n_o_sgl == 0 && n_n_sgl == 0 && a.h_count == 0;
            let is_ester = is_co
                && n_o_sgl == 1
                && n_n_sgl == 0
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "O"
                        && env.edges[e.to].len() >= 2
                });
            let is_acid = is_co && n_o_sgl == 1 && n_n_sgl == 0 && !is_ester;
            let is_amide = is_co && n_n_sgl == 1 && n_o_sgl == 0;
            for (k, &rs) in r_sizes.iter().enumerate() {
                if is_ketone && rs {
                    x[80 + k] = 1.0;
                }
            }
            for k in 0..3 {
                if is_ester && r_sizes[2 + k] {
                    x[85 + k] = 1.0;
                }
                if is_amide && r_sizes[2 + k] {
                    x[88 + k] = 1.0;
                }
            }
            x[91] = if is_ketone && n_arom_nbs == 1 {
                1.0
            } else {
                0.0
            };
            x[92] = if is_ketone && n_alk_nbs == 1 {
                1.0
            } else {
                0.0
            };
            x[93] = if is_ester && n_arom_nbs == 1 {
                1.0
            } else {
                0.0
            };
            x[94] = if is_acid && n_arom_nbs == 1 { 1.0 } else { 0.0 };
            x[95] = if is_amide && a.h_count >= 1 { 1.0 } else { 0.0 };
            // 96..104: isocyanate, dialkyl/methyl ketones, aryl oxime, 5-ring lactam/lactone, enone.
            let n_me_nbs = nbs
                .iter()
                .filter(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "C"
                        && env.atoms[e.to].h_count == 3
                })
                .count();
            x[96] = if is_iso { 1.0 } else { 0.0 };
            x[97] = if is_ketone && !in_ring && n_me_nbs >= 2 {
                1.0
            } else {
                0.0
            };
            x[98] = if is_ketone && !in_ring && n_me_nbs == 1 && n_alk_nbs == 1 {
                1.0
            } else {
                0.0
            };
            x[99] = if is_ketone && !in_ring && n_me_nbs == 1 && n_arom_nbs == 0 && n_alk_nbs == 0 {
                1.0
            } else {
                0.0
            };
            x[100] = if is_oxime && n_arom_nbs == 1 {
                1.0
            } else {
                0.0
            };
            x[101] = if is_amide && r_sizes[2] && !is_cs {
                1.0
            } else {
                0.0
            };
            x[102] = if is_ester && r_sizes[2] { 1.0 } else { 0.0 };
            x[103] = if is_co && n_arom_nbs == 0 && n_alk_nbs == 1 && a.h_count == 0 {
                1.0
            } else {
                0.0
            };
            // 104..160: exact carbonyl/imine subclasses, detailed alpha-C environments,
            // ring ketone size, total alpha-branching counts, acyl halides, thio derivatives.
            let n_hal_sgl = nbs
                .iter()
                .filter(|e| {
                    e.mark.is_empty()
                        && matches!(env.atoms[e.to].element.as_str(), "F" | "Cl" | "Br" | "I")
                })
                .count();
            let n_s_sgl = nbs
                .iter()
                .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "S")
                .count();
            let is_anhydride = is_ester
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "O"
                        && env.edges[e.to]
                            .iter()
                            .filter(|e2| env_is_carbonyl_c(env, e2.to))
                            .count()
                            >= 2
                });
            let is_imide = is_amide
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .filter(|e2| env_is_carbonyl_c(env, e2.to))
                            .count()
                            >= 2
                });
            let amide_deg = nbs
                .iter()
                .find(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                .map(|e| env.edges[e.to].len().saturating_sub(1));
            let is_hydrazone = is_cn
                && nbs.iter().any(|e| {
                    e.mark == "="
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| env.atoms[e2.to].element == "N")
                });
            let is_quinone = is_co && r_sizes[3] && n_alk_nbs >= 2;
            x[104] = if is_acid { 1.0 } else { 0.0 };
            x[105] = if is_ester && !in_ring { 1.0 } else { 0.0 };
            x[106] = if is_ester && r_sizes[2] { 1.0 } else { 0.0 };
            x[107] = if is_ester && r_sizes[3] { 1.0 } else { 0.0 };
            x[108] = if is_amide && amide_deg == Some(0) {
                1.0
            } else {
                0.0
            };
            x[109] = if is_amide && amide_deg == Some(1) {
                1.0
            } else {
                0.0
            };
            x[110] = if is_amide && amide_deg.is_some_and(|d| d >= 2) {
                1.0
            } else {
                0.0
            };
            x[111] = if is_amide && a.h_count >= 1 { 1.0 } else { 0.0 };
            x[112] = if is_amide && r_sizes[2] && !is_imide {
                1.0
            } else {
                0.0
            };
            x[113] = if is_amide && r_sizes[3] && !is_imide {
                1.0
            } else {
                0.0
            };
            x[114] = if is_imide && r_sizes[2] { 1.0 } else { 0.0 };
            x[115] = if is_imide && r_sizes[3] { 1.0 } else { 0.0 };
            x[116] = if is_co && n_n_sgl >= 2 { 1.0 } else { 0.0 };
            x[117] = if is_co && n_o_sgl >= 1 && n_n_sgl >= 1 {
                1.0
            } else {
                0.0
            };
            x[118] = if is_ketone { 1.0 } else { 0.0 };
            x[119] = if is_co && a.h_count >= 1 && n_o_sgl == 0 && n_n_sgl == 0 {
                1.0
            } else {
                0.0
            };
            x[120] = if is_quinone { 1.0 } else { 0.0 };
            x[121] = if is_anhydride { 1.0 } else { 0.0 };
            x[122] = if is_co && n_hal_sgl >= 1 { 1.0 } else { 0.0 };
            x[123] = if is_hydrazone { 1.0 } else { 0.0 };

            let mut n_alpha_ch = 0usize;
            let mut n_alpha_cq = 0usize;
            let mut n_alpha_ring_c = 0usize;
            let mut n_alpha_aryl = 0usize;
            for e in nbs {
                if !e.mark.is_empty() || env.atoms[e.to].element != "C" {
                    continue;
                }
                let u = e.to;
                if env.aromatic[u] {
                    x[133] += 1.0;
                    n_alpha_aryl += 1;
                    let d_ar = same_ring_arom_distances(env, u, 4);
                    for (au, &du) in d_ar.iter().enumerate().take(n) {
                        if !env.aromatic[au] {
                            continue;
                        }
                        if du == 1
                            && env.edges[au].iter().any(|ea| {
                                !env.aromatic[ea.to]
                                    && env.atoms[ea.to].element == "O"
                                    && env.edges[ea.to].len() == 1
                            })
                        {
                            x[134] = 1.0; // aryl_ortho_OH
                        }
                        if du == 3 {
                            for ea in &env.edges[au] {
                                if let Some(sc) = arom_sub_class(env, au, ea.to, ea) {
                                    if matches!(sc, 0 | 1 | 4 | 5) {
                                        x[135] = 1.0; // aryl_para_EDG
                                    } else if matches!(sc, 8 | 15 | 16 | 17 | 18 | 19) {
                                        x[136] = 1.0; // aryl_para_EWG
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                let (u_in_r, u_rs, _) = env_ring_info(env, u);
                if u_in_r {
                    n_alpha_ring_c += 1;
                    for (k, &rs) in u_rs.iter().enumerate() {
                        if rs {
                            x[128 + k] += 1.0;
                        }
                    }
                }
                match env.atoms[u].h_count {
                    3 => x[124] += 1.0,
                    2 => x[125] += 1.0,
                    1 => {
                        x[126] += 1.0;
                        n_alpha_ch += 1;
                    }
                    _ => {
                        x[127] += 1.0;
                        n_alpha_cq += 1;
                    }
                }
                if env.edges[u]
                    .iter()
                    .any(|e2| e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C")
                {
                    x[137] += 1.0;
                }
                if env.edges[u].iter().any(|e2| {
                    e2.to != idx
                        && matches!(env.atoms[e2.to].element.as_str(), "F" | "Cl" | "Br" | "I")
                }) {
                    x[138] += 1.0;
                }
                if env.edges[u]
                    .iter()
                    .any(|e2| e2.to != idx && env.atoms[e2.to].element == "O")
                {
                    x[139] += 1.0;
                }
                if env.edges[u]
                    .iter()
                    .any(|e2| e2.to != idx && env.atoms[e2.to].element == "N")
                {
                    x[140] += 1.0;
                }
                if env.edges[u]
                    .iter()
                    .any(|e2| e2.to != idx && env_is_carbonyl_c(env, e2.to))
                {
                    x[141] += 1.0; // beta-dicarbonyl
                }
            }
            for k in 1..5 {
                if is_ketone && r_sizes[k] {
                    x[142 + (k - 1)] = 1.0;
                }
            }
            x[146] = n_alpha_ch as f64;
            x[147] = n_alpha_cq as f64;
            x[148] = n_alpha_ring_c as f64;
            x[149] = n_alpha_aryl as f64;
            x[150] = if is_oxime && n_alpha_aryl >= 1 {
                1.0
            } else {
                0.0
            };
            x[151] = if is_oxime && n_alpha_aryl == 0 {
                1.0
            } else {
                0.0
            };
            x[152] = if is_acid && (n_alpha_ch + n_alpha_cq) >= 1 {
                1.0
            } else {
                0.0
            };
            x[153] = if is_ester
                && nbs.iter().any(|e| {
                    e.mark.is_empty()
                        && env.atoms[e.to].element == "O"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && env.aromatic[e2.to])
                }) {
                1.0
            } else {
                0.0
            };
            x[154] = if is_co
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "Cl")
            {
                1.0
            } else {
                0.0
            };
            x[155] = if is_co
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "Br")
            {
                1.0
            } else {
                0.0
            };
            x[156] = if is_co
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "F")
            {
                1.0
            } else {
                0.0
            };
            x[157] = if is_co && n_s_sgl >= 1 { 1.0 } else { 0.0 };
            x[158] = if is_cs && n_n_sgl >= 2 { 1.0 } else { 0.0 };
            x[159] = if is_cs && n_n_sgl == 1 { 1.0 } else { 0.0 };
            // R9-2 Family 7 (160..168): heterocumulenes, oximes, conjugated lactones/lactams.
            let is_nco = is_co && is_cn;
            let is_ncs = is_cs && is_cn;
            let is_ncn = is_cn
                && nbs
                    .iter()
                    .filter(|e| e.mark == "=" && env.atoms[e.to].element == "N")
                    .count()
                    >= 2;
            let is_oxime_any = is_cn
                && nbs.iter().any(|e| {
                    e.mark == "="
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && env.atoms[e2.to].element == "O")
                });
            let is_oxime_oh = is_cn
                && nbs.iter().any(|e| {
                    e.mark == "="
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to].iter().any(|e2| {
                            e2.to != idx
                                && env.atoms[e2.to].element == "O"
                                && env.edges[e2.to].len() == 1
                        })
                });
            x[160] = if is_nco { 1.0 } else { 0.0 };
            x[161] = if is_ncs { 1.0 } else { 0.0 };
            x[162] = if is_ncn { 1.0 } else { 0.0 };
            x[163] = if is_oxime_oh { 1.0 } else { 0.0 };
            x[164] = if is_oxime_any && !is_oxime_oh {
                1.0
            } else {
                0.0
            };
            x[165] = if is_co && in_ring && r_sizes[3] && n_o_sgl >= 1 {
                1.0
            } else {
                0.0
            };
            x[166] = if is_co && in_ring && r_sizes[3] && n_n_sgl >= 1 {
                1.0
            } else {
                0.0
            };
            x[167] = if is_co
                && nbs.iter().any(|e| {
                    !env.aromatic[e.to]
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to].iter().any(|e2| {
                            e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C"
                        })
                }) {
                1.0
            } else {
                0.0
            };
            // R10b Fix 3 (168..170): explicit guanidine C (C(=N)(N)N) vs amidine C (C(=N)N).
            let has_dbl_n_local = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "N");
            let n_sgl_n_local = nbs
                .iter()
                .filter(|e| e.mark.is_empty() && env.atoms[e.to].element == "N")
                .count();
            if has_dbl_n_local && n_sgl_n_local >= 2 {
                x[168] = 1.0; // guanidine C (~157.5 ppm)
            } else if has_dbl_n_local && n_sgl_n_local == 1 {
                x[169] = 1.0; // amidine C (~164 ppm)
            }
        }
        AdditivityHead::C13Sp | AdditivityHead::H1AldehydeAlkyneCH => {
            let is_nitrile = nbs
                .iter()
                .any(|e| e.mark == "%" && env.atoms[e.to].element == "N");
            let is_alkyne = nbs
                .iter()
                .any(|e| e.mark == "%" && env.atoms[e.to].element == "C");
            let is_ald = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O");
            let is_formate = is_ald
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "O");
            let is_formamide = is_ald
                && nbs
                    .iter()
                    .any(|e| e.mark.is_empty() && env.atoms[e.to].element == "N");
            x[0] = if is_nitrile { 1.0 } else { 0.0 };
            x[1] = if is_alkyne { 1.0 } else { 0.0 };
            x[2] = if is_ald { 1.0 } else { 0.0 };
            x[3] = if is_formate { 1.0 } else { 0.0 };
            x[4] = if is_formamide { 1.0 } else { 0.0 };
            x[5] = if a.h_count == 0 { 1.0 } else { 0.0 };
            x[6] = if a.h_count >= 1 { 1.0 } else { 0.0 };
            x[7] = if in_ring { 1.0 } else { 0.0 };
            // BFS d=1,2 avoiding the triple-bond/double-O partner when on nitrile/aldehyde.
            let mut d1 = Vec::new();
            let mut d2 = Vec::new();
            let mut seen = vec![false; n];
            seen[idx] = true;
            for e in nbs {
                if is_ald && e.mark == "=" && env.atoms[e.to].element == "O" {
                    continue;
                }
                if is_nitrile && e.mark == "%" && env.atoms[e.to].element == "N" {
                    continue;
                }
                if !seen[e.to] {
                    seen[e.to] = true;
                    d1.push(e.to);
                }
            }
            for &u in &d1 {
                for e in &env.edges[u] {
                    if !seen[e.to] {
                        seen[e.to] = true;
                        d2.push(e.to);
                    }
                }
            }
            x[8] = if d1.iter().chain(d2.iter()).any(|&u| env.aromatic[u]) {
                1.0
            } else {
                0.0
            };
            x[9] = if d1.iter().chain(d2.iter()).any(|&u| {
                !env.aromatic[u]
                    && env.edges[u]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            }) {
                1.0
            } else {
                0.0
            };
            for &u in &d1 {
                if let Some(sc) = alkene_sub_class(env, u) {
                    if sc < 26 {
                        x[10 + sc] += 1.0;
                    }
                }
            }
            for &u in &d2 {
                let slot = match env.atoms[u].element.as_str() {
                    "C" if env.aromatic[u]
                        && in_small_ring(env, u, 5)
                        && !in_small_ring(env, u, 6) =>
                    {
                        Some(4)
                    }
                    "C" if env.aromatic[u] => Some(3),
                    "C" if env_is_carbonyl_c(env, u) => Some(10),
                    "C" if env.edges[u]
                        .iter()
                        .any(|e| e.mark == "%" && env.atoms[e.to].element == "N") =>
                    {
                        Some(11)
                    }
                    "C" if env.edges[u].iter().any(|e| e.mark == "%") => Some(2),
                    "C" if env.edges[u]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C") =>
                    {
                        Some(1)
                    }
                    "C" => Some(0),
                    "O" if env.edges[u].len() == 1 => Some(5),
                    "O" => Some(6),
                    "N" if env.edges[u]
                        .iter()
                        .filter(|e| env.atoms[e.to].element == "O")
                        .count()
                        >= 2 =>
                    {
                        Some(9)
                    }
                    "N" if env.atoms[u].h_count >= 1 => Some(7),
                    "N" => Some(8),
                    "F" => Some(12),
                    "Cl" => Some(13),
                    "Br" => Some(14),
                    "S" => Some(15),
                    _ => None,
                };
                if let Some(s) = slot {
                    x[36 + s] += 1.0;
                }
            }
            // 52..64: terminal/internal alkyne, nitrile, and aldehyde x alkyl/aryl interactions.
            let d1_is_arom = d1.iter().any(|&u| env.aromatic[u]);
            let d1_is_arom_5 = d1
                .iter()
                .any(|&u| env.aromatic[u] && in_small_ring(env, u, 5) && !in_small_ring(env, u, 6));
            let d1_is_alkyl = d1
                .iter()
                .any(|&u| env.atoms[u].element == "C" && !env.aromatic[u]);
            let d2_is_arom = d2.iter().any(|&u| env.aromatic[u]);
            let d2_is_alkyl = d2
                .iter()
                .any(|&u| env.atoms[u].element == "C" && !env.aromatic[u]);
            x[52] = if is_alkyne && a.h_count >= 1 {
                1.0
            } else {
                0.0
            };
            x[53] = if is_alkyne && a.h_count == 0 {
                1.0
            } else {
                0.0
            };
            x[54] = if is_alkyne && a.h_count >= 1 && d1_is_alkyl {
                1.0
            } else {
                0.0
            };
            x[55] = if is_alkyne && a.h_count == 0 && d1_is_alkyl {
                1.0
            } else {
                0.0
            };
            x[56] = if is_alkyne && d2_is_arom { 1.0 } else { 0.0 };
            x[57] = if is_alkyne && d1_is_arom { 1.0 } else { 0.0 };
            x[58] = if is_alkyne && d2_is_alkyl && a.h_count == 0 {
                1.0
            } else {
                0.0
            };
            x[59] = if is_nitrile && d1_is_arom { 1.0 } else { 0.0 };
            x[60] = if is_nitrile && d1_is_alkyl { 1.0 } else { 0.0 };
            x[61] = if is_ald && d1_is_arom && !d1_is_arom_5 {
                1.0
            } else {
                0.0
            };
            x[62] = if is_ald && d1_is_arom_5 { 1.0 } else { 0.0 };
            x[63] = if is_ald && d1_is_alkyl { 1.0 } else { 0.0 };
            // 64..68: exact terminal vs internal aliphatic/aryl alkyne split.
            x[64] = if is_alkyne && a.h_count == 1 && !d1_is_arom && !d2_is_arom {
                1.0
            } else {
                0.0
            };
            x[65] = if is_alkyne && a.h_count == 0 && d1_is_alkyl && !d2_is_arom {
                1.0
            } else {
                0.0
            };
            x[66] = if is_alkyne && a.h_count == 1 && d2_is_arom {
                1.0
            } else {
                0.0
            };
            x[67] = if is_alkyne && a.h_count == 0 && d1_is_arom {
                1.0
            } else {
                0.0
            };
            // 68..80: nitrile/alkyne/aldehyde x aryl EDG/EWG/ortho, alkene, Si, CO, hal, branching.
            let arom_para_edg = d1.iter().any(|&u| {
                env.aromatic[u] && {
                    let sd = same_ring_arom_distances(env, u, 4);
                    (0..n).any(|au| {
                        env.aromatic[au]
                            && sd[au] == 3
                            && env.edges[au].iter().any(|ea| {
                                arom_sub_class(env, au, ea.to, ea)
                                    .is_some_and(|sc| matches!(sc, 0 | 1 | 4 | 5))
                            })
                    })
                }
            });
            let arom_para_ewg = d1.iter().any(|&u| {
                env.aromatic[u] && {
                    let sd = same_ring_arom_distances(env, u, 4);
                    (0..n).any(|au| {
                        env.aromatic[au]
                            && sd[au] == 3
                            && env.edges[au].iter().any(|ea| {
                                arom_sub_class(env, au, ea.to, ea)
                                    .is_some_and(|sc| matches!(sc, 8 | 15 | 16 | 17 | 18 | 19))
                            })
                    })
                }
            });
            let arom_ortho_oh = d1.iter().any(|&u| {
                env.aromatic[u] && {
                    let sd = same_ring_arom_distances(env, u, 4);
                    (0..n).any(|au| {
                        env.aromatic[au]
                            && sd[au] == 1
                            && env.edges[au].iter().any(|ea| {
                                !env.aromatic[ea.to]
                                    && env.atoms[ea.to].element == "O"
                                    && env.edges[ea.to].len() == 1
                            })
                    })
                }
            });
            let arom_ortho_sub = d1.iter().any(|&u| {
                env.aromatic[u] && {
                    let sd = same_ring_arom_distances(env, u, 4);
                    (0..n).any(|au| {
                        env.aromatic[au]
                            && sd[au] == 1
                            && env.edges[au].iter().any(|ea| !env.aromatic[ea.to])
                    })
                }
            });
            let d1_is_alk = d1.iter().any(|&u| {
                !env.aromatic[u]
                    && env.edges[u]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C")
            });
            let d1_is_si = d1.iter().any(|&u| env.atoms[u].element == "Si");
            let d1_is_co = d1.iter().any(|&u| env_is_carbonyl_c(env, u));
            let d1_is_hal = d1
                .iter()
                .any(|&u| matches!(env.atoms[u].element.as_str(), "F" | "Cl" | "Br" | "I"));
            let d1_branch = d1.iter().any(|&u| {
                env.atoms[u].element == "C" && !env.aromatic[u] && env.atoms[u].h_count <= 1
            });
            x[68] = if is_nitrile && arom_para_edg {
                1.0
            } else {
                0.0
            };
            x[69] = if is_nitrile && arom_para_ewg {
                1.0
            } else {
                0.0
            };
            x[70] = if is_nitrile && arom_ortho_sub {
                1.0
            } else {
                0.0
            };
            x[71] = if is_nitrile && d1_is_alk { 1.0 } else { 0.0 };
            x[72] = if is_alkyne && d1_is_si { 1.0 } else { 0.0 };
            x[73] = if is_alkyne && d1_is_co { 1.0 } else { 0.0 };
            x[74] = if is_alkyne && d1_is_hal { 1.0 } else { 0.0 };
            x[75] = if is_ald && arom_para_edg { 1.0 } else { 0.0 };
            x[76] = if is_ald && arom_para_ewg { 1.0 } else { 0.0 };
            x[77] = if is_ald && arom_ortho_oh { 1.0 } else { 0.0 };
            x[78] = if is_ald && d1_is_alk { 1.0 } else { 0.0 };
            x[79] = if is_ald && d1_branch { 1.0 } else { 0.0 };

            // R9-2 Family 8 (80..129): C13Sp explicit subclass (7) x attached group (7).
            let is_nco = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "N")
                && nbs
                    .iter()
                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "O");
            let is_ncs = nbs
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "N")
                && nbs
                    .iter()
                    .any(|e| e.mark == "=" && env.atoms[e.to].element == "S");
            let is_isonitrile = nbs
                .iter()
                .any(|e| e.mark == "%" && env.atoms[e.to].element == "N")
                && env.atoms[idx].formal_charge == -1;
            let is_allene = nbs
                .iter()
                .filter(|e| e.mark == "=" && env.atoms[e.to].element == "C")
                .count()
                >= 2;
            let sp_sub: Option<usize> = if is_alkyne && a.h_count == 1 {
                Some(0)
            } else if is_alkyne && a.h_count == 0 {
                Some(1)
            } else if is_isonitrile {
                Some(3)
            } else if is_nitrile {
                Some(2)
            } else if is_nco {
                Some(4)
            } else if is_ncs {
                Some(5)
            } else if is_allene {
                Some(6)
            } else {
                None
            };
            if let Some(sc) = sp_sub {
                // Inspect attached group (for NCO/NCS walk one step across =N-).
                let mut att_nodes: Vec<usize> = d1.clone();
                if is_nco || is_ncs {
                    for e in nbs {
                        if e.mark == "=" && env.atoms[e.to].element == "N" {
                            for e2 in &env.edges[e.to] {
                                if e2.to != idx {
                                    att_nodes.push(e2.to);
                                }
                            }
                        }
                    }
                }
                for u in att_nodes {
                    let g: Option<usize> =
                        if matches!(env.atoms[u].element.as_str(), "F" | "Cl" | "Br" | "I") {
                            Some(6)
                        } else if env.aromatic[u] {
                            Some(4)
                        } else if env.atoms[u].element == "C"
                            && env.edges[u].iter().any(|e2| {
                                e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C"
                            })
                        {
                            Some(5)
                        } else if env.atoms[u].element == "C" {
                            Some(match env.atoms[u].h_count {
                                3 => 0,
                                2 => 1,
                                1 => 2,
                                _ => 3,
                            })
                        } else {
                            None
                        };
                    if let Some(gi) = g {
                        x[80 + sc * 7 + gi] = 1.0;
                    }
                }
            }

            // R9-2 Family 10 (129..136): H1AldehydeAlkyneCH explicit subclass.
            if is_formamide {
                x[129] = 1.0;
            } else if is_formate {
                x[130] = 1.0;
            } else if is_ald && d1.iter().any(|&u| env.aromatic[u]) {
                x[132] = 1.0;
            } else if is_ald && d1_is_alk {
                x[133] = 1.0;
            } else if is_ald {
                x[131] = 1.0;
            } else if is_alkyne && a.h_count == 1 {
                x[134] = 1.0;
            } else {
                x[135] = 1.0;
            }

            // R9b-1 Fix 4 (136..150): Split terminal & internal alkynes by pure_alkyl
            // (`alpha_het == 0` on alpha-C) vs propargyl_hetero (`alpha_het > 0`) vs aryl/alkenyl/Si/CO.
            if is_alkyne {
                let tri_partner = nbs
                    .iter()
                    .find(|e| e.mark == "%" && env.atoms[e.to].element == "C")
                    .map(|e| e.to);
                let attached_non_partner: Vec<usize> = nbs
                    .iter()
                    .filter(|e| e.mark != "%" && env.atoms[e.to].element != "H")
                    .map(|e| e.to)
                    .collect();
                let mut ref_u: Vec<usize> = attached_non_partner.clone();
                if a.h_count == 1 {
                    if let Some(tp) = tri_partner {
                        for e2 in &env.edges[tp] {
                            if e2.to != idx && env.atoms[e2.to].element != "H" {
                                ref_u.push(e2.to);
                            }
                        }
                    }
                }
                let is_prop_het = ref_u.iter().any(|&u| {
                    env.atoms[u].element == "C"
                        && !env.aromatic[u]
                        && env.edges[u].iter().any(|e2| {
                            e2.to != idx
                                && tri_partner != Some(e2.to)
                                && !matches!(env.atoms[e2.to].element.as_str(), "C" | "H")
                        })
                });
                let is_pure_alk = ref_u
                    .iter()
                    .any(|&u| env.atoms[u].element == "C" && !env.aromatic[u] && !is_prop_het)
                    && !is_prop_het;
                let is_ar_att = ref_u.iter().any(|&u| env.aromatic[u]);
                let is_alk_att = ref_u.iter().any(|&u| {
                    !env.aromatic[u]
                        && env.edges[u].iter().any(|e2| {
                            e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C"
                        })
                });
                let is_si_att = ref_u.iter().any(|&u| env.atoms[u].element == "Si");
                let is_co_att = ref_u.iter().any(|&u| env_is_carbonyl_c(env, u));
                if a.h_count == 1 {
                    if is_pure_alk {
                        x[136] = 1.0;
                    }
                    if is_prop_het {
                        x[137] = 1.0;
                    }
                    if is_ar_att {
                        x[138] = 1.0;
                    }
                    if is_alk_att {
                        x[139] = 1.0;
                    }
                    if is_si_att {
                        x[140] = 1.0;
                    }
                    if is_co_att {
                        x[141] = 1.0;
                    }
                } else if tri_partner.is_some_and(|tp| env.atoms[tp].h_count == 1) {
                    if is_pure_alk {
                        x[142] = 1.0;
                    }
                    if is_prop_het {
                        x[143] = 1.0;
                    }
                    if is_ar_att {
                        x[144] = 1.0;
                    }
                    if is_alk_att {
                        x[145] = 1.0;
                    }
                } else {
                    if is_pure_alk {
                        x[146] = 1.0;
                    }
                    if is_prop_het {
                        x[147] = 1.0;
                    }
                    if is_ar_att {
                        x[148] = 1.0;
                    }
                    if is_alk_att {
                        x[149] = 1.0;
                    }
                }
            }
        }
    }
    x
}

#[inline]
fn dot_linear(intercept: f64, weights: &[f64], feats: &[f64]) -> f64 {
    let mut s = intercept;
    for (&w, &f) in weights.iter().zip(feats.iter()) {
        if f != 0.0 {
            s += w * f;
        }
    }
    s
}

// Auto-generated on NMRShiftDB2 Open Content Data 80% scaffold train split.
// Reproduce via scripts/fit_additivity_ridge.py (zero per-molecule overrides).
const RIDGE_INTERCEPT_C13SP3: f64 = 224.202164;
const RIDGE_WEIGHTS_C13SP3: [f64; 508] = [
    103.719159,
    58.354718,
    -32.454465,
    -129.619430,
    181.836250,
    -93.177298,
    -3.440566,
    -16.631447,
    0.713925,
    3.723100,
    0.334751,
    2.801965,
    -0.168667,
    0.115420,
    -0.168667,
    0.634155,
    1.802456,
    -0.689530,
    0.440313,
    -0.611427,
    -1.146572,
    -26.453841,
    -26.921639,
    -24.988617,
    -29.620248,
    -55.626155,
    -24.651017,
    -47.634904,
    -53.456291,
    0.000000,
    -18.300292,
    -17.825174,
    -24.988285,
    -30.477474,
    0.000000,
    -15.686303,
    -54.884266,
    -33.342876,
    -22.412925,
    -16.533380,
    -18.469348,
    -19.928662,
    -16.705727,
    -29.007692,
    -24.674962,
    -31.131545,
    -28.784379,
    -6.591054,
    -19.682222,
    -27.319685,
    -44.081371,
    -54.098358,
    -61.792856,
    -47.798057,
    -38.903859,
    -93.582451,
    -107.866741,
    4.042843,
    3.288314,
    3.044713,
    3.103829,
    3.600966,
    4.268337,
    4.133080,
    4.076428,
    3.090026,
    2.438827,
    -1.219502,
    4.553786,
    3.914293,
    5.818388,
    6.957297,
    3.310092,
    4.085725,
    3.954745,
    3.287313,
    3.055234,
    2.938005,
    3.195333,
    3.999614,
    3.238564,
    3.283555,
    4.868970,
    5.794001,
    2.479580,
    0.671063,
    2.108949,
    2.518495,
    4.375078,
    6.462513,
    4.561772,
    4.935921,
    2.412340,
    -0.222703,
    0.460006,
    6.239326,
    -2.279770,
    -2.038445,
    -1.989145,
    0.000000,
    3.241005,
    -16.193251,
    -0.809776,
    -0.242995,
    11.333098,
    -1.213903,
    -0.775332,
    -0.547065,
    -0.426031,
    -1.046271,
    -1.091353,
    -0.854949,
    -1.040048,
    -0.906425,
    -0.865908,
    -0.682099,
    -0.604209,
    -0.755891,
    -0.583034,
    -0.314847,
    -0.858646,
    -0.346296,
    -2.391007,
    -2.179966,
    -3.513204,
    -2.603275,
    -2.051964,
    -2.371453,
    -2.065135,
    -2.033079,
    -2.502305,
    -1.982638,
    -2.730203,
    -2.011215,
    -1.396137,
    -0.555691,
    0.733206,
    -0.461210,
    -0.887261,
    0.768255,
    1.265726,
    0.109085,
    0.053693,
    0.091057,
    0.069109,
    0.274085,
    -0.058059,
    -15.668791,
    -3.177223,
    -1.549881,
    -8.388321,
    -5.770986,
    -7.225834,
    -17.050604,
    -22.336736,
    -0.778275,
    -4.209904,
    -6.150426,
    -17.368040,
    2.025540,
    -2.637762,
    -2.199028,
    -0.576066,
    3.817754,
    0.133903,
    2.232697,
    2.581110,
    2.039856,
    -0.432916,
    -0.935759,
    -37.185060,
    -20.697458,
    -30.621549,
    -7.236516,
    -2.742314,
    -7.064584,
    -8.336173,
    -12.753128,
    -20.207133,
    -16.033011,
    -8.935515,
    -4.364271,
    -52.272559,
    -27.460099,
    -39.591691,
    -12.157252,
    -11.997290,
    -18.864223,
    -19.731092,
    -23.219161,
    -31.854693,
    -28.797182,
    -20.902833,
    -19.257726,
    -54.215166,
    -24.841086,
    -37.385418,
    -8.481910,
    -15.381900,
    -13.544043,
    -29.653032,
    -25.710468,
    -30.777695,
    -29.451945,
    -21.678515,
    -23.487351,
    -37.991759,
    -21.051401,
    -32.273197,
    0.555993,
    -13.959867,
    -14.625507,
    -4.072560,
    -25.019159,
    -8.751704,
    -26.809057,
    -4.109293,
    -7.774919,
    -4.503781,
    -0.723557,
    3.776401,
    4.402932,
    -3.807222,
    -8.258964,
    -0.930635,
    0.000000,
    -4.447875,
    -2.777959,
    0.000000,
    0.000000,
    0.477235,
    -7.325468,
    0.089346,
    -0.641282,
    0.058901,
    0.939098,
    0.136713,
    -1.642704,
    -2.023049,
    -2.136760,
    3.144629,
    0.000000,
    -7.692921,
    -2.245281,
    0.000000,
    0.000000,
    -2.245281,
    0.695400,
    -0.354161,
    -6.380778,
    -1.484797,
    -0.471692,
    -1.155515,
    3.144629,
    0.945039,
    -1.549881,
    -8.388321,
    0.000000,
    -10.861896,
    -5.770986,
    -7.225834,
    0.000000,
    -1.447106,
    1.499439,
    -18.550043,
    0.000000,
    -8.125223,
    -26.833817,
    0.000000,
    0.000000,
    -2.796354,
    17.306299,
    -6.034073,
    -26.941017,
    -2.867219,
    -4.908156,
    -13.407580,
    -21.741396,
    -8.506649,
    -17.758656,
    -14.225985,
    0.000000,
    -5.882562,
    -10.534526,
    -17.799089,
    -5.185579,
    -3.323446,
    3.108429,
    -7.296023,
    -18.149142,
    -6.393756,
    -11.030066,
    -11.891329,
    2.125430,
    -17.278467,
    -31.128408,
    0.000000,
    0.000000,
    -2.584109,
    -6.912474,
    -14.125666,
    -24.556868,
    -1.761490,
    0.296676,
    -0.713377,
    2.025540,
    0.905340,
    0.276652,
    -0.254902,
    -0.833279,
    -15.668791,
    -3.177223,
    -5.888610,
    -4.387038,
    -1.083338,
    0.697526,
    -0.722403,
    10.265037,
    0.000000,
    0.074248,
    -0.981496,
    4.541168,
    0.398823,
    2.217392,
    -0.849547,
    2.047139,
    -3.120258,
    6.670874,
    -1.246928,
    0.916746,
    -0.175524,
    -0.902050,
    -0.646580,
    2.264604,
    -2.163934,
    -3.010187,
    0.717240,
    -1.367699,
    -1.728589,
    0.804677,
    -0.506817,
    0.356080,
    2.775595,
    0.607452,
    -2.612139,
    -0.653595,
    0.046365,
    -0.557027,
    -0.123000,
    3.115304,
    1.164003,
    0.404974,
    -1.662482,
    -1.927783,
    -13.544043,
    -14.625507,
    -2.777959,
    -0.930635,
    -2.245281,
    0.695400,
    -8.388321,
    -2.777959,
    0.000000,
    -2.028754,
    -0.875025,
    -5.317673,
    4.879268,
    7.374231,
    5.635757,
    8.284470,
    3.119256,
    3.679289,
    2.507101,
    2.596355,
    0.257228,
    1.748772,
    2.405868,
    2.800294,
    -1.700604,
    0.386362,
    1.668607,
    4.206845,
    -18.270459,
    -16.055092,
    -13.754410,
    -10.547714,
    1.735798,
    2.169156,
    2.821776,
    1.951010,
    1.372824,
    1.993139,
    2.374186,
    5.328374,
    -0.815261,
    0.243964,
    -0.740155,
    5.056026,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    2.096605,
    3.366042,
    2.035601,
    1.306699,
    1.783240,
    1.745404,
    1.136388,
    5.640049,
    -2.117850,
    -1.280690,
    0.941604,
    4.331722,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.278515,
    -0.073651,
    -0.192407,
    -0.289192,
    -0.831114,
    1.365812,
    0.260061,
    0.662881,
    -1.990084,
    -2.350025,
    -1.539071,
    3.658415,
    1.670034,
    0.814084,
    -5.301225,
    -6.046876,
    -9.465239,
    -0.870987,
    4.015615,
    6.202806,
    9.997727,
    -8.751704,
    -16.908478,
    1.875246,
    3.075256,
    2.686978,
    2.526513,
    8.040590,
    0.955798,
    -8.751704,
    0.000000,
    3.046517,
    2.494007,
    1.721985,
    1.104224,
    5.400420,
    0.546330,
    0.830420,
    -2.511765,
    1.664060,
    -0.112127,
    -0.420672,
    -0.735771,
    1.538791,
    1.129409,
    0.363912,
    -1.571544,
    1.875246,
    2.800359,
    1.545054,
    -1.623292,
    1.664940,
    0.066058,
    2.884645,
    1.635923,
    0.186091,
    4.534400,
    7.750839,
    4.173382,
    0.082662,
    -5.967185,
    -7.514917,
    0.000000,
    -1.747839,
    -6.448629,
    -1.441530,
    0.977790,
    2.884645,
    -8.125223,
    -26.833817,
    0.000000,
    -4.072560,
    0.000000,
    0.000000,
    -1.174014,
    -1.174014,
    -0.154468,
    0.994049,
    0.066058,
    -2.503828,
    1.083785,
    0.444022,
    2.372329,
    1.449446,
    2.030603,
    -2.900383,
    -6.892633,
    -4.595284,
    9.545355,
    0.677526,
];

const RIDGE_INTERCEPT_C13ALKENE: f64 = 144.331472;
const RIDGE_WEIGHTS_C13ALKENE: [f64; 188] = [
    17.231441, -0.001151, -17.230292, -8.738933, 3.713700, 2.594196, -0.114765, 1.333959,
    -1.188599, 1.365163, 0.077915, -1.443078, -1.271645, 59.896969, 0.642791, 8.151282, -2.852017,
    6.137555, -10.363787, -6.622276, -8.221443, -25.022114, -7.974159, -17.882668, -9.472620,
    -11.467926, -18.738309, -17.800381, -36.224835, 2.104312, 0.288485, -6.077139, -7.974310,
    -9.534559, -8.431644, -17.198832, -11.868829, -1.295120, 11.132517, -15.024096, -25.519405,
    -52.645912, -10.124227, -6.233714, -8.314668, -8.590231, -5.170663, 2.422381, -11.150419,
    -11.619814, 10.625296, 2.602240, 2.916349, -0.098926, 11.629337, -28.734175, -26.379008,
    -24.484986, -22.149533, -29.263850, -37.893560, -18.484022, -26.853085, 5.131200, -29.909587,
    -8.355150, -2.601651, 1.193832, -10.899899, 3.701324, -7.940287, -7.974479, -7.552852,
    3.595228, -9.317543, -8.877755, 8.532067, 6.683978, 2.514901, 1.874323, 12.418021, -35.336292,
    -26.731356, -34.945280, -21.824871, -30.993828, -32.962475, -17.348735, -30.839053, 15.226409,
    -32.078595, -7.462347, -3.322359, 1.529666, -27.823697, 6.401526, -6.018590, -6.411493,
    -6.458037, 5.458195, -6.095654, -8.292081, 13.771510, 6.214132, 3.995536, 1.695335, 11.834186,
    -27.547879, -24.061997, -29.393156, -15.999063, -27.870627, -23.960520, -17.792380, -24.854615,
    5.927229, -23.015357, -4.508197, -0.107915, 6.018747, -8.108684, 2.964287, 0.638036, -2.852017,
    0.000000, -0.820030, -7.563319, -0.770346, 2.196394, -3.726011, 2.812309, -3.113679, 5.977331,
    0.866138, 3.914194, 0.918786, -0.513269, -5.998336, -2.738680, 0.404074, -2.688136, 0.141576,
    -0.811691, -0.746403, 1.181727, -2.926830, -1.725384, 3.279052, -1.898053, -0.428518,
    -7.221785, -3.446306, -8.738933, 3.713700, 2.594196, -0.114765, 1.333959, -2.014304, -4.410944,
    0.232365, 3.241800, 0.959695, -3.335358, -1.375872, 0.000000, 1.953014, -1.086876, 2.573547,
    -1.898053, -0.428518, 2.349264, -5.370735, -0.386486, 0.679480, -1.804095, 1.647323, -1.719220,
    -1.239248, 0.526539, 0.075317, -4.141672, -0.476945, -1.426254, 0.997735, -0.240382, 0.083609,
    0.000000, -0.090159,
];

const RIDGE_INTERCEPT_C13CARBONYLIMINE: f64 = 206.340504;
const RIDGE_WEIGHTS_C13CARBONYLIMINE: [f64; 170] = [
    -33.276095, 6.959015, -39.760077, -6.027621, -11.093426, 3.874245, -0.192828, -5.636236,
    0.255618, -4.753814, -3.303449, 8.762762, -7.015760, -0.707345, 1.504803, 0.855343, -4.828885,
    -3.180481, -3.180481, 1.704925, -0.038316, -1.936738, -1.136642, -6.374453, -1.938041,
    -4.561091, 9.602286, -9.223666, -9.002813, -7.989965, 0.470589, -11.035716, -14.258874,
    -15.342891, -12.717530, -12.937008, -12.176850, -21.316915, -26.888850, -7.101040, 0.000000,
    -1.441020, 0.371714, 0.000000, 8.414128, 7.548266, 6.492153, 5.468448, 2.401628, 5.815944,
    5.039097, 3.371520, 2.072987, -0.219101, 0.648429, 6.184646, 6.375086, 4.537315, 4.057959,
    4.581439, 5.923370, 1.094749, 0.284797, -0.087409, 3.739651, -0.230623, 1.973221, 3.212891,
    -11.263159, -14.362425, -1.268358, 2.290014, 1.506763, 2.436997, -3.436999, 0.191266, 1.492327,
    3.533993, -36.177868, -0.327389, 0.000000, 1.960006, 3.082659, 0.159254, 1.741204, 0.438321,
    -1.223243, 0.050273, 0.909215, -0.148522, 1.677699, -2.812616, -4.489894, 0.029006, -2.862321,
    0.727725, -11.093426, 1.722105, 1.892391, -0.023223, -1.137967, 0.909215, 0.438321, -0.645895,
    -11.155699, -3.939008, 0.438321, -1.223243, -4.046421, -0.956710, -6.908413, 0.727725,
    0.715527, -1.125401, 0.193688, 0.976878, 0.849212, -11.514313, 24.921572, 25.248487,
    -12.990871, -1.015739, -13.840744, -16.091862, 1.704925, -1.566620, -2.712655, -6.276179,
    -1.982989, -0.039658, -0.912172, 0.225152, 1.023773, -6.499133, 4.144114, -0.550793, -0.863980,
    -1.000002, -1.069306, 1.429967, -2.808395, -4.073523, 1.960006, 3.082659, 0.159254, 1.741204,
    -2.712655, -6.276179, 0.823764, -6.499133, -1.137967, -4.889655, 0.275754, -0.363740, 7.513616,
    8.819257, -12.176850, -4.285549, -15.986615, -16.177871, -11.093426, -36.987660, -26.661274,
    -3.538773, -2.488849, 2.045651, 1.748745, -0.329624, 3.874245, -3.691385,
];

const RIDGE_INTERCEPT_C13AROMATIC: f64 = 141.799721;
const RIDGE_WEIGHTS_C13AROMATIC: [f64; 522] = [
    2.105921, -2.362196, 1.020011, -1.955467, 6.696567, 0.331783, -1.731396, -2.267495, -2.367143,
    1.287254, -5.177805, -2.511139, 1.794730, 2.199992, -9.089076, 25.953485, 5.333458, 0.000000,
    5.762625, 39.103794, -0.901862, 8.017263, 0.440707, 6.366719, 2.136442, -3.915627, 0.173603,
    10.154697, 3.374482, 2.798038, 0.000000, 2.133273, -0.997400, 1.097331, -0.585102, -0.914455,
    -1.253498, -1.293620, 19.207257, -12.772888, 0.953241, -8.669100, 20.775304, -13.711321,
    0.448618, -7.454348, 16.676476, -10.389438, 0.747024, -5.061449, 11.485516, -7.153477,
    0.512459, -3.054964, 8.490959, -14.615841, 0.326087, -10.697916, 10.271515, -16.156512,
    0.573103, -11.170080, 0.109527, -8.936457, 0.142730, -4.636733, 4.631800, -11.531288, 0.002983,
    -6.542447, 9.058391, -4.632113, 0.633625, 4.803062, 6.224993, -8.092354, 0.692390, 0.457016,
    22.797932, -12.378149, 1.320631, -4.243155, -5.602871, -0.050101, 0.847155, -1.751022,
    -16.615208, 2.560165, 1.003735, -1.032972, -40.365539, 7.879481, 1.253722, -0.013102,
    -8.559978, -2.766517, 0.420257, 3.011963, -27.119472, 3.420555, 0.373065, 4.098040, -2.793288,
    1.369464, 0.344129, 5.546559, -3.874062, -0.125557, -0.121139, 5.033128, -9.549733, 0.925887,
    -0.157413, 3.958852, -6.646895, -2.090962, -0.027600, 3.521410, -2.953457, -0.048658, 0.083467,
    -2.045665, 0.772633, -1.243420, 0.502312, 4.941383, -1.070107, 0.372381, -0.281764, -2.427294,
    0.678632, -1.327453, -0.353666, -1.226075, -3.095882, -1.369777, -0.180188, 0.352963,
    -16.310355, 3.028647, -0.380035, -0.044042, 2.519334, 1.423567, 0.064222, 0.116307, -1.651371,
    2.739037, 2.431262, 0.671417, -5.600556, 5.035008, -0.578522, 1.614720, -0.399981, -1.824303,
    0.311274, -1.025972, 14.267455, 17.222239, 5.541110, 0.254552, 0.663979, -11.784401, 3.744113,
    -0.649761, -9.453238, -8.003574, -5.576090, -0.915024, -1.192875, -3.722995, -4.229840,
    -9.090065, 0.277439, -5.926119, -0.711298, 0.116691, 2.388866, -7.499191, -1.550697, 1.987895,
    1.514041, -0.071793, -2.182733, -3.991801, 0.130290, -0.417862, 2.902001, -2.254219, 0.922634,
    -0.379185, 1.029710, 0.436464, -2.890594, -1.025493, 0.082204, 1.364815, 0.319446, -0.820163,
    -1.940731, 0.469417, 2.040183, -4.058598, 2.843265, 11.377158, 1.547459, -1.048535, -4.202294,
    -5.346399, 4.659087, 0.000000, 0.000000, 0.000000, -5.998489, 0.448641, -0.529135, 0.089974,
    2.575552, -20.697611, -3.651143, -6.028337, -0.764190, -12.608722, -5.268962, 0.368017,
    -15.491546, -9.021603, 10.026650, -1.961659, -7.302611, -8.444668, -10.663513, -13.961105,
    4.380657, 4.100250, -2.886270, 0.428820, 2.177295, -6.983577, -0.143069, 2.528859, -0.006255,
    -0.591785, -1.626795, -0.386242, 1.023018, 0.331783, -1.731396, -1.103881, -1.322647,
    -1.776307, 0.000000, 7.800094, -4.111056, 7.139629, 0.000000, 2.793621, 0.709196, 1.122522,
    0.000000, 20.385190, 0.776849, 10.480109, 0.000000, -22.054487, -6.470502, 8.678965, 5.762625,
    -8.582920, -0.594200, 1.531105, 0.000000, 2.675450, -1.163965, -0.099965, 0.000000, 20.381903,
    -0.765402, 0.169001, 0.000000, 0.000000, -8.186212, -0.604849, 0.000000, 14.265532, -5.432922,
    -0.033859, 0.000000, 0.000000, -1.314682, 0.558982, 0.000000, 8.565573, -1.119600, -0.946822,
    -0.535150, -2.080330, -5.498028, -4.219206, 2.419234, 2.158939, -2.887131, 1.194194, -0.433757,
    -4.390602, -2.192626, -0.522444, -0.024264, -4.375183, -2.005868, -4.280396, 3.934315,
    1.003476, -3.314041, 1.579225, -0.524487, -3.108589, 0.641929, -1.024117, -5.994994, -5.659913,
    -5.417925, -5.566718, -9.740934, -11.936158, 0.000000, 0.000000, 0.054334, 0.100400, 0.520635,
    0.007835, 0.206515, -0.046929, 0.389237, 0.125219, 0.600736, 0.078140, 1.257804, 1.223100,
    -0.305723, 0.412216, -0.155543, 0.083552, -0.047331, -0.861573, -0.378555, -1.145425, 0.651417,
    -0.501746, 0.307578, -0.283799, 0.511986, -1.801538, -1.306304, 0.866107, 0.723507, 0.059621,
    0.674269, -0.736416, 0.687642, -0.375568, 0.340121, 0.264704, -0.542258, 0.382645, -0.153967,
    -0.354038, 1.080096, 0.675536, 0.434519, -0.052291, 0.478297, 0.020646, -0.160546, -0.230759,
    -0.810821, -0.520948, 1.108552, -0.102647, 12.928336, 17.921365, -5.363454, -4.357898,
    -16.463755, -5.619409, 11.770910, 15.900105, -5.275690, 5.754235, 9.206534, -4.747914,
    -1.324877, -0.510628, 1.522086, 13.659314, 24.783159, 3.795781, -11.329612, -7.300769,
    -13.933201, -11.928357, -10.736242, -11.676597, 2.536114, -0.574071, -6.792693, -2.173257,
    4.639310, -0.096689, -4.302869, -5.923982, -3.759551, -2.319834, -6.113775, 1.520553,
    -6.481541, 6.301636, 1.188985, 0.812701, -1.775079, -6.592794, 2.577022, 0.071346, -4.443232,
    -8.790906, -6.983577, 3.121141, 0.563323, 0.562935, -15.582982, 4.082915, 0.463727, 1.563610,
    0.000000, 0.827183, -1.138735, 0.749523, 1.129033, -0.362693, 0.026649, 0.496299, 9.234618,
    -2.242378, -0.944776, 0.427299, 0.000000, 1.082314, 0.813197, 0.085616, -0.128501, -1.921291,
    0.380775, -0.954720, 0.591727, 0.036383, -4.302869, 6.558746, -0.707480, -1.031403, -6.113775,
    -1.071008, -1.285212, -8.743503, 1.188985, -3.728564, -0.344198, -6.455847, 2.577022,
    -2.990921, 2.857461, -2.047965, 0.890509, 0.344287, -3.227488, -12.608722, 2.192078, 6.831124,
    8.146881, -7.246349, 0.360319, -3.057890, 7.576507, -8.848804, 0.609074, -3.616948, -9.162408,
    -3.031138, 1.774877, 3.263556, -2.462758, -2.552058, 0.982130, -0.341175, 26.062880, -7.085528,
    0.493836, 6.083724, -2.155098, -0.299272, 0.169840, -0.063278, -1.583489, -0.556531, 0.384782,
    0.787531, 2.192078, -5.759993, 0.890509, -5.007648, 2.192078, 0.000000, -2.905092, 0.000000,
    -4.306815, 0.477645, -1.538748, -0.407459, -0.085104, 3.929033, 2.465906, 2.261609,
];

const RIDGE_INTERCEPT_C13SP: f64 = 133.812555;
const RIDGE_WEIGHTS_C13SP: [f64; 150] = [
    4.993756, -4.993756, 0.000000, 0.000000, 0.000000, 5.412587, -5.412587, 10.898949, 1.003477,
    -3.366713, -11.493868, 6.034901, -2.215552, -23.578977, -3.885719, -6.615023, -1.128697,
    -1.688088, -5.984732, -3.306503, -14.935650, 0.000000, -15.802825, -23.568425, -18.361432,
    -25.813201, -18.634437, -14.453050, -20.564189, 0.000000, 15.028808, 9.199229, -9.230106,
    -43.295713, -32.996001, -7.648814, -6.155132, 0.340612, -10.760369, -7.290006, -6.598056,
    -7.602531, -9.999556, -6.831339, -10.483201, -13.374659, -6.681604, -10.969620, -10.320085,
    -9.779416, -11.708986, -8.604903, -5.412587, 0.418831, -5.412587, 0.418831, 3.630532,
    -3.515587, -4.995654, -6.985154, -17.664827, 0.000000, 0.000000, 0.000000, -7.995892,
    -0.628396, 2.583305, -3.515587, 0.015564, -0.868949, -2.339450, -5.896314, 0.201492, 0.267617,
    -28.297782, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -5.412587, 0.000000, 0.000000, 0.000000, -11.264410, -15.729822, -7.561288, 5.065613,
    -3.515587, -4.861647, -28.297782, -0.229458, -14.081449, -6.128058, 0.128042, -6.985154,
    2.646095, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -5.412587,
    5.412587, 5.938806, 9.703988, 2.583305, 7.928235, 25.685627, 2.950712, -6.385115, -11.287899,
    -2.672948, 0.329596, -7.700349, -10.265220, -0.842640, -5.191243,
];

const RIDGE_INTERCEPT_H1SP3CH: f64 = 2.919500;
const RIDGE_WEIGHTS_H1SP3CH: [f64; 508] = [
    0.000000, 13.728370, 8.867006, 2.986104, 9.163287, -5.239203, -0.068385, -0.793248, 0.421452,
    0.130231, -0.197501, 0.218911, 0.058847, 0.000000, 0.058847, -0.020663, -0.000712, 0.105974,
    0.198446, -0.064874, -0.035672, -1.399925, -1.477687, -1.484905, -1.013176, -2.655867,
    -0.526309, -2.262518, -2.346081, 0.000000, -0.621585, -0.954174, -0.427677, -0.537486,
    0.000000, -0.483046, -2.100233, -0.781736, -1.054959, -0.904903, -0.749136, -0.549765,
    -0.962044, -1.505429, -1.473416, -1.356143, -0.986437, -0.300886, -0.649775, -1.410435,
    -1.818543, -1.817847, -0.994090, -2.151008, -2.022935, -4.979514, -5.851632, -0.074399,
    -0.057264, 0.009307, 0.297761, 0.133849, 0.060720, 0.209484, 0.158417, 0.276058, 0.166372,
    0.115426, 0.156519, 0.211239, 0.148113, 0.641042, 0.200161, 0.324898, -0.050157, 0.053623,
    0.211579, 0.180838, 0.097933, 0.217436, 0.307749, 0.188977, 0.292559, 0.685757, 0.510397,
    0.201702, 0.334200, 0.457541, 0.476114, 0.273291, 0.299406, 0.255329, 0.066474, -0.312185,
    -0.587101, -0.439000, -0.006274, -0.347992, -0.121416, 0.314283, -0.087287, 0.380796, 0.068035,
    0.062385, -0.052185, -0.024011, -0.013842, 0.023484, 0.108088, 0.039434, 0.128114, 0.068931,
    0.109943, 0.216578, 0.128065, 0.141910, 0.073214, 0.066421, 0.040585, 0.237934, 0.133974,
    0.028875, 0.055640, 0.055103, 0.032063, 0.083651, 0.056868, 0.051806, 0.057657, 0.004476,
    0.145189, 0.156090, 0.175406, 0.070698, 0.124108, 0.146694, 0.162070, 0.131597, 0.118117,
    0.134818, -0.006360, -0.021317, 0.010317, 0.019655, 0.018056, 0.001713, 0.009683, -1.120359,
    -0.255287, -0.389002, 0.000000, -0.331568, -0.181230, -0.544465, -0.920489, -0.019565,
    -0.320671, -0.545721, 0.000000, -0.170539, -0.112539, -0.177416, -0.103885, 0.348045, 0.136604,
    -0.056021, 0.208091, 0.063129, -0.141950, -0.351197, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -2.895328,
    -1.490389, -2.317791, -0.718922, -0.680603, -0.656634, -0.149961, -1.338041, -1.141947,
    -1.490107, -1.438963, -1.184441, -3.251584, -1.559232, -2.178075, -0.709178, -0.766309,
    -1.161212, -0.484260, -1.529834, -1.345647, -1.721606, -1.796738, -1.639871, -1.019871,
    -1.171185, -1.776219, 0.017665, -0.371630, 0.000000, -0.359868, -1.306067, -0.053328,
    -1.396887, 0.579834, 0.724079, 0.000000, -0.388578, 0.023670, 0.151672, 0.000000, -0.359079,
    -0.153719, 0.000000, 0.000000, -0.181230, 0.000000, 0.000000, -0.080767, 0.161010, 0.012022,
    0.181610, -0.108088, 0.200291, -0.038801, 0.145796, 0.046878, 0.031051, 0.028451, 0.000000,
    0.000000, -0.389002, 0.000000, 0.000000, -0.389002, 0.000000, 0.157256, 0.000000, 0.086857,
    -0.026305, 0.024312, 0.028451, -0.632432, -0.389002, 0.000000, 0.000000, -0.611715, -0.331568,
    -0.181230, 0.000000, -0.144064, 0.040387, -0.584852, 0.000000, -0.994090, 0.000000, 0.000000,
    0.000000, -0.583687, 0.276042, -1.396401, 0.000000, -0.142407, -0.497022, -1.711878, 0.000000,
    -0.359531, -0.817088, -0.726746, 0.000000, -0.510395, -1.076651, -0.648301, 0.000000,
    -0.006367, -0.226912, -0.693577, 0.000000, -0.158496, -0.396955, -0.567820, 0.000000,
    -0.641319, -0.992612, 0.000000, 0.000000, -0.386441, -0.867405, -1.506407, 0.000000, -0.096121,
    -0.041721, -0.012237, -0.170539, -0.046860, 0.013824, 0.000856, -0.230567, -1.120359,
    -0.255287, -0.180462, -0.382961, -0.359143, -0.149064, -0.178593, 0.522469, 0.000000,
    -0.245736, 0.242357, 0.145087, 0.571776, -0.224455, 0.074656, -0.045735, 0.000000, -0.279265,
    -0.107491, -0.072357, -0.015381, -0.141132, -0.051115, 0.191423, -0.238023, -0.193152,
    0.107741, 0.043018, -0.045541, 0.067326, 0.028216, 0.090674, -0.080843, 0.039486, -0.176503,
    -0.038656, -0.099192, 0.024021, -0.038932, -0.124799, 0.400315, 0.019488, -0.159027, -0.453947,
    -0.234582, 0.000000, -0.181230, -0.153719, -0.389002, 0.000000, 0.000000, -0.181230, -0.584852,
    0.024845, -0.035938, -0.222024, -0.064904, 0.039473, -0.150316, -0.126173, 0.000000, 0.000000,
    0.000000, 0.000000, 0.035972, 0.129559, 0.134172, 0.032752, -0.054755, -0.004981, 0.063541,
    -0.132218, -2.104718, -2.082875, -2.034281, -2.067136, 0.000000, 0.000000, 0.000000, 0.000000,
    -0.033589, -0.169452, -0.158144, -0.368631, 0.107854, 0.082909, 0.050032, 0.036874, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.138212, 0.181889,
    0.118008, 0.034370, 0.109420, 0.060933, 0.021648, 0.012901, 0.000000, 0.000000, 0.000000,
    0.000000, 0.079812, 0.071738, 0.052048, 0.064417, -0.175753, 0.463504, -0.079225, 0.028761,
    0.034929, 0.403992, 0.000000, 0.241853, -0.142394, 0.000000, -0.162237, -0.411042, 0.000000,
    -0.024736, 0.053187, 0.078122, -0.038971, -0.053328, -0.873528, 0.134555, 0.183628, 0.144924,
    -0.033331, 0.263962, 0.058982, -0.053328, 0.000000, 0.207511, 0.166008, 0.098804, -0.041264,
    0.040875, -0.003951, -0.384935, 0.025537, 0.020800, -0.060258, -0.003531, -0.090445, -0.214330,
    0.040908, -0.488593, 0.115757, 0.134555, 0.419422, 0.049527, 0.463504, -0.044803, 0.000000,
    0.007573, 0.122328, -0.642015, 0.000000, 0.000000, -0.387853, 0.000000, -0.157744, -0.020175,
    0.000000, 0.067027, 0.062749, 0.040104, 0.138984, 0.007573, -0.994090, 0.000000, 0.000000,
    -0.359868, 0.000000, 0.000000, 0.049645, 0.049645, -0.135013, 0.008524, 0.000000, -0.693867,
    0.051576, 0.005384, 0.026618, -0.258378, 0.125054, -0.106529, 0.011555, -0.219629, 0.567959,
    -0.109895,
];

const RIDGE_INTERCEPT_H1ALKENECH: f64 = 5.942482;
const RIDGE_WEIGHTS_H1ALKENECH: [f64; 188] = [
    0.000000, 0.653089, -0.653089, 0.000000, 0.151894, 0.103954, 0.043100, -0.020414, 0.278535,
    0.099292, -0.079496, -0.019796, -0.022294, 0.000000, -0.208377, -0.069739, -0.211517,
    -0.082041, -0.661551, -0.673545, -0.036221, -0.612644, 0.172676, 0.493358, 0.123062, -0.207040,
    -0.106317, -0.018081, -0.233763, 0.346324, -0.009018, -0.277195, 0.863767, 0.437111, 0.411409,
    0.235656, 1.218682, 0.721739, -0.079199, -0.279268, 0.067416, 0.294834, 0.011342, 0.130392,
    -0.547112, -0.398900, -0.086085, 0.428035, -0.008135, 0.137027, 0.142447, 0.587565, 0.192513,
    0.221947, -0.248702, -0.722934, -1.049381, 0.000000, 0.628114, 0.026194, -0.333354, 0.604871,
    -0.360076, 0.222547, 0.000000, 0.005506, 0.205075, 0.000000, 1.040376, 0.810074, 0.252437,
    -0.389065, -0.337702, 0.137537, -0.380167, 1.039713, -0.083014, 0.089610, -0.091004, 0.221947,
    0.044682, -0.494966, -0.575805, -0.753280, 0.585883, -0.664350, 0.429443, -0.170044, 0.000000,
    0.000000, 0.000000, 0.046639, 0.329180, 0.547445, 1.291674, 0.095000, -0.378018, -0.219580,
    -0.087511, 0.220639, 0.046737, -0.035693, 0.186269, 0.582863, 0.354526, 0.290980, 0.298419,
    -0.388386, -0.879450, -0.173653, -0.230195, -0.544812, -0.291381, 0.165173, -0.441284,
    0.999423, -0.232917, 0.223252, 0.368839, 0.587451, 0.328174, 0.518899, 0.693387, -0.211517,
    0.000000, 0.393773, 0.248489, 0.293831, -0.073759, 0.044734, 0.246866, 0.071973, 0.452335,
    -0.478279, -0.245431, -0.298624, 0.448045, -0.469775, 0.213983, 0.023154, 0.125893, 0.022639,
    -0.320532, 0.574471, -0.061915, -0.498344, -0.058249, 0.926148, -0.002130, 0.269214, 0.139965,
    0.567280, 0.000000, 0.151894, 0.103954, 0.043100, -0.020414, 0.274916, 0.175935, 0.302375,
    0.000000, -0.189966, -0.288313, 0.000000, 0.000000, -0.242696, -0.235584, 0.076553, -0.002130,
    0.269214, 0.423873, 0.246772, 0.225649, 0.000000, -0.036180, -0.051321, -0.035477, -0.325877,
    -0.319969, -0.167412, -0.154217, 0.000000, 0.083252, 0.185963, -0.267750, 0.180249, 0.000000,
    0.002565,
];

const RIDGE_INTERCEPT_H1AROMATICCH: f64 = 7.450104;
const RIDGE_WEIGHTS_H1AROMATICCH: [f64; 522] = [
    -0.238340, 0.222941, -0.468836, -0.099882, 0.000000, 0.069999, 0.000000, 0.386092, 0.160185,
    0.766296, -0.201912, 0.018674, 0.224293, 0.311491, 0.131219, 0.299269, 0.103283, 0.000000,
    0.000000, 0.000000, 0.077836, -0.286095, 0.106734, -0.045072, -0.173918, -0.498712, -0.218990,
    0.019182, 0.065346, 0.026149, 0.000000, 0.170471, 0.119912, 0.172294, 0.148011, -0.019492,
    -0.242663, 0.319611, 0.000000, -0.499681, -0.121832, -0.458765, 0.000000, -0.431482, -0.079499,
    -0.351327, 0.000000, -0.367790, -0.023729, -0.278322, 0.000000, -0.214568, 0.019892, -0.080071,
    0.000000, -0.717552, -0.239386, -0.656765, 0.000000, -0.656463, -0.141822, -0.555683, 0.000000,
    0.249994, -0.031870, -0.231006, 0.000000, -0.105212, -0.021740, -0.262532, 0.000000, 0.782008,
    0.182038, 0.278764, 0.000000, 0.048141, 0.024773, -0.130502, 0.000000, -0.245649, 0.000907,
    -0.193100, 0.000000, 0.014902, -0.029502, -0.083539, 0.000000, 0.179370, -0.063780, -0.011640,
    0.000000, 0.355550, -0.159121, -0.020244, 0.000000, 0.275835, 0.126468, 0.197612, 0.000000,
    0.286864, 0.110887, 0.202039, 0.000000, 0.480343, 0.117592, 0.223138, 0.000000, 0.554808,
    0.115122, 0.208897, 0.000000, 0.608165, 0.082641, 0.205541, 0.000000, 0.469803, 0.103369,
    0.235746, 0.000000, -0.051998, -0.070340, -0.152544, 0.000000, 0.511727, 0.168817, 0.291400,
    0.000000, -0.191373, -0.106361, -0.165261, 0.000000, -0.066605, -0.040168, -0.078391, 0.000000,
    0.169973, 0.002529, -0.055775, 0.000000, 0.113489, -0.039814, -0.003064, 0.000000, -0.206093,
    -0.098194, -0.002815, 0.000000, -0.117442, 0.098500, -0.031980, 0.000000, 0.295798, 0.035956,
    0.063247, 0.042489, 0.000000, 0.000000, -0.078640, -0.028182, 0.000000, -0.514193, -0.651286,
    0.374594, -0.133799, 0.000000, 0.000000, 0.000000, -0.100011, -0.238340, 0.222941, -0.598572,
    -0.146242, -0.307765, -0.454868, -0.295759, 0.000000, -0.043214, 0.000000, 0.230165, 0.000000,
    -0.159761, 0.000000, 0.196345, 0.000000, -0.103998, 0.000000, -0.175601, 0.164865, -0.318246,
    -0.129446, 0.164865, 0.146793, 0.080251, 0.086453, 0.065242, 0.000000, 0.365201, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.479895, 0.090817, 0.161359, 0.186405, -0.072144,
    0.062933, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -0.086988, 0.359585, 0.287212, 0.000000, -0.277442, -0.247361, -0.079230, 0.000000, 0.325243,
    0.299269, 0.000000, 0.000000, -0.178706, 0.109369, -0.151141, -0.123140, 0.162103, -0.133799,
    0.605285, 0.447872, 0.000000, 0.000000, -0.067695, 0.000000, -0.531688, -0.280893, 0.032218,
    -0.228430, 0.042553, 0.000000, 0.000000, 0.069999, 0.000000, 0.008030, 0.042017, -0.026332,
    0.000000, 0.207302, 0.001255, 0.062933, 0.000000, 0.219256, 0.247323, 0.665150, 0.000000,
    0.411499, 0.131219, 0.090787, 0.000000, 0.299269, 0.103283, 0.000000, 0.000000, -0.028182,
    0.058833, 0.204779, 0.000000, 0.378062, -0.068756, 0.043302, 0.000000, 0.200003, 0.092290,
    0.092607, 0.000000, -0.100007, -0.170634, 0.015155, 0.000000, -0.100008, -0.381615, 0.162482,
    0.000000, 0.000000, -0.068118, 0.231096, 0.000000, -0.162715, -0.169570, -0.117925, 0.000000,
    0.073502, -0.173856, 0.000000, -0.196106, 0.016956, 0.000000, 0.051600, -0.081996, 0.000000,
    -0.007580, -0.072441, 0.000000, -0.259915, -0.121636, 0.000000, -0.081777, -0.037263, 0.000000,
    -0.030721, -0.077759, 0.000000, -0.152182, -0.297102, -0.196194, -0.026080, 0.124768, 0.496802,
    -0.121027, -0.259150, 0.000000, 0.000000, -0.007343, -0.005591, -0.009460, 0.030368, -0.038545,
    -0.009183, 0.062479, -0.060910, 0.016298, 0.011211, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, -0.029628, -0.205599, 0.093267, 0.057085, 0.034908, 0.050763, -0.226703, -0.124091,
    -0.025031, -0.027205, 0.101154, 0.042689, 0.397591, -0.038253, 0.083609, -0.006364, -0.056327,
    0.133577, -0.001566, -0.011033, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.010727, -0.036978, -0.079082, 0.000000, -0.013281, 0.001461, 0.019667, 0.000000, -0.066021,
    0.068953, 0.000000, 0.000000, -0.133799, -0.125992, 0.100033, -0.099980, -0.100037, 0.247937,
    0.631243, -0.152888, 0.075635, 0.228093, 0.107470, -0.175900, 0.033601, -0.011499, 0.000000,
    0.000000, 0.000000, 0.028629, -0.005365, 0.054123, -0.317134, 0.016540, 0.049290, -0.098773,
    0.046605, -0.263810, 0.019182, 0.144467, -0.125285, 0.000000, -0.024862, 0.190988, -0.107178,
    0.000000, -0.121533, 0.109173, -0.055335, 0.000000, -0.043379, -0.240509, -0.130738, 0.000000,
    0.054465, -0.022487, -0.062512, 0.000000, 0.014151, 0.005113, 0.088173, 0.000000, 0.057232,
    0.026146, 0.146024, 0.000000, -0.104375, 0.190184, -0.038808, 0.000000, -0.049337, 0.066622,
    0.051485, 0.000000, 0.273142, 0.049204, 0.058732, 0.000000, -0.163513, -0.101873, -0.054603,
    -0.071921, 0.029694, -0.164784, 0.000000, 0.000000, -0.071921, 0.000000, -0.024862, 0.190988,
    -0.107178, 0.000000, -0.121533, 0.109173, -0.055335, 0.000000, -0.043379, -0.240509, -0.130738,
    0.000000, 0.054465, -0.022487, -0.062512, 0.090691, 0.209469, 0.000000, 0.000000, 0.000000,
    -0.100494, 0.000000, -0.299222, -0.120039, -0.304222, 0.000000, 0.186009, 0.002477, -0.202083,
    0.000000, 0.200000, -0.042403, 0.000000, 0.000000, 0.001651, -0.011364, -0.097544, 0.000000,
    0.490648, 0.180913, 0.277351, -0.358890, 0.022740, -0.051708, -0.014950, -0.148316, 0.014751,
    -0.073219, -0.057621, 0.000000, -0.146395, 0.090691, -0.162512, 0.000000, 0.000000, 0.090691,
    0.000000, 0.121248, -0.085557, -0.132256, -0.019393, -0.079003, -0.050994, -0.327546,
    -0.291682,
];

const RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH: f64 = 7.383429;
const RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH: [f64; 150] = [
    0.000000, -0.752869, 0.752869, -0.034347, -0.076605, 0.000000, 0.000000, 0.000000, -0.004275,
    -0.133843, 0.430552, 0.238762, 0.053689, -0.470882, 0.318958, 0.284287, 0.000000, 0.363880,
    -0.238763, 0.000000, 0.000000, 0.087278, 0.000000, 0.000000, -0.121626, 0.000000, 0.000000,
    0.092834, 0.021691, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.119799, 0.222275, 0.281987, 0.287501, 0.303320, -1.876922, -0.141482, 0.177446, 0.095915,
    0.000000, 0.342591, 0.361405, 0.000000, -0.117135, -0.340372, 0.001269, -0.752869, 0.000000,
    -0.752869, 0.000000, -0.088598, 0.000000, 0.000000, 0.000000, 0.000000, 0.318958, 0.284287,
    1.130107, -0.664271, 0.000000, -0.088598, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.308114, 0.171493, -0.038508, 0.053689, -0.046320, 0.000000,
    0.000000, 0.000000, -0.752869, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.076605, -0.034347, 0.015756, 0.794376, 0.053689, -0.752869,
    0.000000, -0.573537, -0.090734, -0.088598, 1.012687, 0.000000, 0.145671, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
];
