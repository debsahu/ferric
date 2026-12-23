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
            && !is_in_ring_upto(edges, b.a, b.b, 7)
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
    // Preserve textbook TMS/Si-CH3 anchor for 1H.
    if nucleus == NmrNucleus::H1
        && a.element == "C"
        && a.h_count == 3
        && nbs.iter().any(|e| env.atoms[e.to].element == "Si")
        && nbs.len() == 1
    {
        return (0.00, 0.25);
    }
    // General Pretsch-basis linear Ridge + Huber IRLS model (9 heads, strictly Kekulé-
    // and atom-order-invariant) fit on NMRShiftDB2 Open Content Data 80% scaffold split.
    if let Some(pred) = predict_ridge_additivity(env, idx, nucleus) {
        return pred;
    }
    let is_star = |e: &EnvEdge| e.mark == "*";
    let is_dbl = |e: &EnvEdge| e.mark == "=";
    let is_tri = |e: &EnvEdge| e.mark == "%";
    let is_sgl = |e: &EnvEdge| e.mark.is_empty();

    let has_dbl_o = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "O");
    let has_dbl_s = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "S");
    let has_dbl_c = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "C");
    let has_dbl_n = nbs
        .iter()
        .any(|e| is_dbl(e) && env.atoms[e.to].element == "N");
    let has_triple = nbs.iter().any(is_tri);
    let has_arom_nb = nbs.iter().any(|e| env.aromatic[e.to]);

    match nucleus {
        NmrNucleus::C13 => {
            if env.aromatic[idx] {
                return (estimate_aromatic_c13(env, idx), 4.5);
            }
            if has_dbl_o && has_dbl_n {
                // Cumulene isocyanate R-N=C=O (~124-134 ppm).
                return (126.0, 3.0);
            }
            if has_dbl_s {
                // Thiocarbonyl C=S (thiourea/thiosemicarbazone/thioamide ~178-195; thioketone/dithioester ~210).
                let n_n_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "N")
                    .count();
                let n_o_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "O")
                    .count();
                let n_s_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "S")
                    .count();
                let shift = if n_n_sgl >= 2 {
                    180.0 // thiourea / thiosemicarbazone
                } else if n_n_sgl == 1 {
                    192.0 // thioamide
                } else if n_o_sgl >= 1 || n_s_sgl >= 1 {
                    210.0 // thionoester / xanthate / dithioester
                } else {
                    215.0 // thioketone
                };
                return (shift, 4.5);
            }
            if has_dbl_o {
                let n_o_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "O")
                    .count();
                let n_n_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "N")
                    .count();
                let has_cl_sgl = nbs
                    .iter()
                    .any(|e| is_sgl(e) && env.atoms[e.to].element == "Cl");
                let has_conj_dbl_c = nbs.iter().any(|e| {
                    is_sgl(e)
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && is_dbl(e2) && env.atoms[e2.to].element == "C")
                });
                let has_conj_arom = nbs.iter().any(|e| is_sgl(e) && env.aromatic[e.to]);
                let is_aryl_ester_o = nbs.iter().any(|e| {
                    is_sgl(e)
                        && env.atoms[e.to].element == "O"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && env.aromatic[e2.to])
                });
                let has_alpha_nh_co = nbs.iter().any(|e| {
                    is_sgl(e)
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to].iter().any(|e2| {
                            e2.to != idx
                                && env.atoms[e2.to].element == "N"
                                && env.edges[e2.to].iter().any(|e3| {
                                    e3.to != e.to
                                        && env.atoms[e3.to].element == "C"
                                        && env.edges[e3.to]
                                            .iter()
                                            .any(|e4| is_dbl(e4) && env.atoms[e4.to].element == "O")
                                })
                        })
                });
                let shift = if has_cl_sgl {
                    169.5 // acyl chloride C(=O)-Cl
                } else if n_n_sgl >= 2 {
                    159.5 // urea / citrulline / allantoin N-C(=O)-N
                } else if n_o_sgl >= 1 && n_n_sgl >= 1 {
                    156.0 // carbamate
                } else if n_o_sgl >= 1 {
                    let is_ester = nbs.iter().any(|e| {
                        is_sgl(e) && env.atoms[e.to].element == "O" && env.edges[e.to].len() >= 2
                    });
                    if is_ester && is_aryl_ester_o {
                        170.2 // aryl acetate
                    } else if is_ester && has_conj_arom {
                        166.6 // benzoate ester
                    } else if is_ester && has_conj_dbl_c {
                        160.8
                    } else if is_ester {
                        171.1
                    } else if has_conj_arom {
                        169.8 // benzoic acid
                    } else if has_conj_dbl_c {
                        171.5 // α,β-unsaturated carboxylic acid (cinnamic/acrylic)
                    } else if has_alpha_nh_co {
                        173.0 // N-acyl amino acid / Boc-Gly COOH
                    } else {
                        181.2 // aliphatic carboxylic acid
                    }
                } else if n_n_sgl >= 1 {
                    if in_small_ring(env, idx, 5) {
                        179.4 // lactam (2-pyrrolidone)
                    } else if a.h_count >= 1 {
                        162.5 // formamide (DMF)
                    } else {
                        170.0 // amide
                    }
                } else if a.h_count >= 1 {
                    let on_5_het = nbs.iter().any(|e| {
                        is_sgl(e)
                            && env.aromatic[e.to]
                            && in_small_ring(env, e.to, 5)
                            && !in_small_ring(env, e.to, 6)
                    });
                    if on_5_het {
                        178.0 // furfural / thiophene-2-carbaldehyde / pyrrole-2-carbaldehyde CHO
                    } else if has_conj_arom {
                        192.4 // aryl aldehyde
                    } else {
                        198.0 // aliphatic aldehyde
                    }
                } else if has_conj_dbl_c {
                    let n_alk_nbs = nbs
                        .iter()
                        .filter(|e| {
                            is_sgl(e)
                                && env.atoms[e.to].element == "C"
                                && env.edges[e.to].iter().any(|e2| {
                                    e2.to != idx && is_dbl(e2) && env.atoms[e2.to].element == "C"
                                })
                        })
                        .count();
                    if in_small_ring(env, idx, 6) && n_alk_nbs >= 2 {
                        187.2 // p-benzoquinone-type 6-ring cyclic dienone C=O (Pretsch Table C-30)
                    } else if has_conj_arom {
                        190.2 // aryl-enone Ar-C(=O)-C=C (chalcone)
                    } else if in_small_ring(env, idx, 6) {
                        199.6
                    } else {
                        197.5
                    }
                } else if has_conj_arom {
                    197.0
                } else if in_small_ring(env, idx, 5) {
                    220.0 // 5-ring ketone strain (cyclopentanone, camphor)
                } else if in_small_ring(env, idx, 6) {
                    212.1 // 6-ring ketone (cyclohexanone)
                } else {
                    206.7
                };
                return (shift, 4.0);
            }
            if has_dbl_n {
                let n_n_sgl = nbs
                    .iter()
                    .filter(|e| is_sgl(e) && env.atoms[e.to].element == "N")
                    .count();
                if n_n_sgl >= 2 {
                    return (157.5, 4.0); // guanidine / amidine C(=N)(N)N (arginine)
                }
                let is_isocyanate = nbs
                    .iter()
                    .any(|e| is_dbl(e) && env.atoms[e.to].element == "O");
                if is_isocyanate {
                    return (124.4, 3.0);
                }
                let is_oxime = nbs.iter().any(|e| {
                    is_dbl(e)
                        && env.atoms[e.to].element == "N"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| env.atoms[e2.to].element == "O")
                });
                if is_oxime {
                    return (155.9, 4.0);
                }
                return (160.0, 4.5);
            }
            if has_triple {
                let is_nitrile = nbs
                    .iter()
                    .any(|e| is_tri(e) && env.atoms[e.to].element == "N");
                if is_nitrile {
                    return (117.0, 4.5);
                }
                if a.h_count >= 1 {
                    let conj_arom = nbs.iter().any(|e| {
                        is_tri(e)
                            && env.atoms[e.to].element == "C"
                            && env.edges[e.to]
                                .iter()
                                .any(|e2| e2.to != idx && env.aromatic[e2.to])
                    });
                    return (if conj_arom { 77.2 } else { 67.3 }, 3.5);
                }
                return (85.0, 3.5);
            }
            let is_antiarom_alkene = !env.aromatic[idx]
                && nbs
                    .iter()
                    .any(|e| is_star(e) && env.atoms[e.to].element == "C");
            if has_dbl_c || is_antiarom_alkene {
                // Non-aromatic alternating polyenes (e.g. cyclooctatetraene, cyclobutadiene).
                if is_antiarom_alkene && !has_dbl_c {
                    return (131.5, 4.5);
                }
                // Distinguish α vs β positions of conjugated enones/pyrones/coumarins.
                let alpha_to_co = nbs.iter().any(|e| {
                    !is_dbl(e)
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "O")
                });
                let beta_to_co = nbs.iter().any(|e| {
                    is_dbl(e)
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to].iter().any(|e2| {
                            e2.to != idx
                                && !is_dbl(e2)
                                && env.atoms[e2.to].element == "C"
                                && env.edges[e2.to]
                                    .iter()
                                    .any(|e3| is_dbl(e3) && env.atoms[e3.to].element == "O")
                        })
                });
                let on_ring_o = nbs
                    .iter()
                    .any(|e| is_sgl(e) && env.atoms[e.to].element == "O");
                let on_arom_ring = nbs.iter().any(|e| is_sgl(e) && env.aromatic[e.to]);
                // General Pretsch Table C-19 alkene 13C estimator: 123.3 + sum(Z_alpha) + sum(Z_beta).
                let alk_z = |u: usize| -> (f64, f64) {
                    let el = env.atoms[u].element.as_str();
                    if env.aromatic[u] {
                        return (12.5, -11.0); // aryl
                    }
                    match el {
                        "O" => {
                            let is_oac = env.edges[u].iter().any(|e2| {
                                e2.to != idx
                                    && env.atoms[e2.to].element == "C"
                                    && env.edges[e2.to]
                                        .iter()
                                        .any(|e3| is_dbl(e3) && env.atoms[e3.to].element == "O")
                            });
                            if is_oac {
                                (29.0, -34.0)
                            } else {
                                (29.0, -39.0)
                            }
                        }
                        "N" => (16.0, -25.0),
                        "F" => (24.9, -34.3),
                        "Cl" => (3.0, -6.0),
                        "Br" => (-8.0, -1.0),
                        "I" => (-38.0, 7.0),
                        "S" => (10.0, -15.0),
                        "C" => {
                            let is_co = env.edges[u]
                                .iter()
                                .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "O");
                            let is_cn = env.edges[u]
                                .iter()
                                .any(|e2| is_tri(e2) && env.atoms[e2.to].element == "N");
                            let is_conj_c = env.edges[u]
                                .iter()
                                .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "C");
                            if is_co {
                                let is_ald = env.atoms[u].h_count >= 1;
                                if is_ald {
                                    (15.3, 14.5) // Pretsch Table C-17 α,β-unsaturated aldehyde
                                } else {
                                    (4.5, 11.5) // -C(=O)R / -COOH / -COOR
                                }
                            } else if is_cn {
                                (-15.0, 14.0)
                            } else if is_conj_c {
                                (13.6, -7.0)
                            } else {
                                (10.6, -7.9) // alkyl
                            }
                        }
                        _ => (0.0, 0.0),
                    }
                };
                let is_co_sub = |u: usize| -> bool {
                    env.atoms[u].element == "C"
                        && env.edges[u]
                            .iter()
                            .any(|e2| is_dbl(e2) && env.atoms[e2.to].element == "O")
                };
                let mut shift = if on_ring_o && in_small_ring(env, idx, 6) {
                    155.8 // 4-pyrone C2/C6
                } else if alpha_to_co && in_small_ring(env, idx, 6) && has_dbl_c {
                    // Differentiate 4-pyrone (C3/C5 ~118) vs cyclohexenone (C2 ~129.8) vs coumarin (C3 ~116.8).
                    let opp_o = nbs.iter().any(|e| {
                        is_dbl(e)
                            && env.edges[e.to]
                                .iter()
                                .any(|e2| e2.to != idx && env.atoms[e2.to].element == "O")
                    });
                    if opp_o {
                        118.0
                    } else if nbs.iter().any(|e| {
                        is_sgl(e)
                            && env.edges[e.to].iter().any(|e2| {
                                e2.to != idx && env.atoms[e2.to].element == "O" && is_sgl(e2)
                            })
                    }) {
                        116.8
                    } else {
                        129.8
                    }
                } else if beta_to_co && on_arom_ring {
                    143.5 // coumarin C4 / cinnamic β
                } else {
                    let mut s = 123.3;
                    let mut n_alpha_alkyl = 0usize;
                    let mut n_alpha_co = 0usize;
                    let mut n_beta_co = 0usize;
                    for e in nbs {
                        if !is_dbl(e) {
                            let (za, _) = alk_z(e.to);
                            s += za;
                            if is_co_sub(e.to) {
                                n_alpha_co += 1;
                            } else if env.atoms[e.to].element == "C" && !env.aromatic[e.to] {
                                n_alpha_alkyl += 1;
                            }
                        } else if env.atoms[e.to].element == "C" {
                            for e2 in &env.edges[e.to] {
                                if e2.to != idx {
                                    let (_, zb) = alk_z(e2.to);
                                    s += zb;
                                    if is_co_sub(e2.to) {
                                        n_beta_co += 1;
                                    }
                                }
                            }
                        }
                    }
                    // Branching attenuation for multiple α-alkyl substituents.
                    if n_alpha_alkyl >= 2 {
                        s -= 2.5 * (n_alpha_alkyl - 1) as f64;
                    }
                    // Saturation when BOTH alkene carbons carry carbonyls (maleic/fumaric ~132-134).
                    if n_alpha_co >= 1 && n_beta_co >= 1 {
                        s = 133.0;
                    }
                    // Conjugated enone β-carbon with two alkyl substituents (testosterone C3-enone β ~170).
                    if n_beta_co >= 1 && n_alpha_co == 0 && n_alpha_alkyl >= 2 {
                        s = 170.0;
                    }
                    s
                };
                if on_arom_ring && alpha_to_co && !beta_to_co {
                    shift = 118.0; // cinnamic acid α-C
                }
                return (shift, 4.5);
            }

            // sp3 Grant & Paul (1964) / Lindeman & Adams (1971) / Pretsch (2009) additivity.
            let shift = estimate_sp3_c13(env, idx);
            let _ = is_star;
            (shift, 3.5)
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
                // Non-broad phosphonate / phosphite P-H proton (~6.8 ppm, 1J_PH ~690 Hz).
                return (6.80, 0.35);
            }
            // Carbon-bound 1H (all sd_ppm strictly within 0.25..=0.45).
            if env.aromatic[idx] {
                return (estimate_aromatic_h1(env, idx), 0.35);
            }
            if has_dbl_o {
                let on_n = nbs
                    .iter()
                    .any(|e| is_sgl(e) && env.atoms[e.to].element == "N");
                let on_o_sgl = nbs
                    .iter()
                    .any(|e| is_sgl(e) && env.atoms[e.to].element == "O");
                if on_n {
                    return (8.02, 0.30); // formamide H-C(=O)N
                }
                if on_o_sgl {
                    return (8.07, 0.30); // formic acid / formate H-C(=O)O
                }
                if has_arom_nb {
                    return (10.02, 0.30); // aryl aldehyde
                }
                return (9.80, 0.30);
            }
            if has_triple {
                let conj_arom = nbs.iter().any(|e| {
                    is_tri(e)
                        && env.atoms[e.to].element == "C"
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.to != idx && env.aromatic[e2.to])
                });
                return (if conj_arom { 3.07 } else { 2.20 }, 0.35);
            }
            if has_dbl_c
                || (!env.aromatic[idx]
                    && nbs
                        .iter()
                        .any(|e| is_star(e) && env.atoms[e.to].element == "C"))
            {
                if !has_dbl_c {
                    return (5.78, 0.35); // non-aromatic cyclic polyene (cyclooctatetraene)
                }
                return (estimate_alkene_h1(env, idx), 0.35);
            }
            (estimate_sp3_h1(env, idx), 0.35)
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

fn same_ring_arom_distances(env: &TopologicalEnv, start: usize, max_d: usize) -> Vec<usize> {
    // BFS restricted strictly to aromatic bonds that belong to an aromatic ring (mark == "*"),
    // preventing ring-N or ortho/meta/para substituent leakage across biaryl single bonds.
    let mut dist = vec![usize::MAX; env.atoms.len()];
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        if dist[u] >= max_d {
            continue;
        }
        for e in &env.edges[u] {
            if !env.aromatic[e.to] || e.mark != "*" {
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
fn estimate_sp3_c13(env: &TopologicalEnv, idx: usize) -> f64 {
    let n = env.atoms.len();
    let dist = heavy_ring_distances(env, idx, 4);

    let mut alpha_c = 0usize;
    let mut beta_c = 0usize;
    let mut gamma_c = 0usize;
    let mut delta_c = 0usize;
    let mut alpha_o = 0usize;
    let mut alpha_n = 0usize;
    let mut alpha_s = 0usize;
    let mut alpha_f = 0usize;
    let mut alpha_cl = 0usize;
    let mut alpha_br = 0usize;
    let mut alpha_i = 0usize;
    let mut alpha_oh = 0usize;
    let mut alpha_or = 0usize;
    let mut alpha_ester_o = 0usize;
    let mut alpha_arom_c = 0usize;
    let mut alpha_co = 0usize;
    let mut alpha_alkyne = 0usize;
    let mut beta_o = 0usize;
    let mut beta_n = 0usize;
    let mut beta_oxime_n = 0usize;
    let mut beta_s = 0usize;
    let mut beta_f = 0usize;
    let mut beta_cl = 0usize;
    let mut beta_br = 0usize;
    let mut beta_i = 0usize;
    let mut beta_co_acid = 0usize;
    let mut beta_co_ket = 0usize;
    let mut beta_alkyne = 0usize;
    let mut gamma_o = 0usize;
    let mut gamma_n = 0usize;

    let is_carbonyl_c = |u: usize| -> bool {
        env.atoms[u].element == "C"
            && env.edges[u]
                .iter()
                .any(|e| e.mark == "=" && env.atoms[e.to].element == "O")
    };
    let is_alkyne_c = |u: usize| -> bool {
        env.atoms[u].element == "C" && env.edges[u].iter().any(|e| e.mark == "%")
    };

    for (j, &d) in dist.iter().enumerate().take(n) {
        if j == idx {
            continue;
        }
        let el = env.atoms[j].element.as_str();
        match d {
            1 => match el {
                "C" => {
                    alpha_c += 1;
                    if env.aromatic[j] {
                        alpha_arom_c += 1;
                    }
                    if is_carbonyl_c(j) {
                        alpha_co += 1;
                    }
                    if is_alkyne_c(j) {
                        alpha_alkyne += 1;
                    }
                }
                "O" => {
                    alpha_o += 1;
                    let metal_bound = env.edges[j]
                        .iter()
                        .any(|e| is_metal_like(&env.atoms[e.to].element));
                    if env.edges[j].len() == 1 || metal_bound {
                        alpha_oh += 1;
                    } else if env.edges[j].iter().any(|e| is_carbonyl_c(e.to)) {
                        alpha_ester_o += 1;
                    } else {
                        alpha_or += 1;
                    }
                }
                "N" => alpha_n += 1,
                "S" => alpha_s += 1,
                "F" => alpha_f += 1,
                "Cl" => alpha_cl += 1,
                "Br" => alpha_br += 1,
                "I" => alpha_i += 1,
                _ => {}
            },
            2 => match el {
                "C" => {
                    if is_carbonyl_c(j) {
                        // Track β-carbonyl separately instead of adding Grant-Paul +9.4 beta_c!
                        let via_non_co_nb = env.edges[idx].iter().any(|e1| {
                            !is_carbonyl_c(e1.to) && env.edges[e1.to].iter().any(|e2| e2.to == j)
                        });
                        if via_non_co_nb {
                            let is_acid_est_amide = env.edges[j].iter().any(|e| {
                                e.mark.is_empty()
                                    && matches!(env.atoms[e.to].element.as_str(), "O" | "N")
                            });
                            if is_acid_est_amide {
                                beta_co_acid += 1;
                            } else {
                                beta_co_ket += 1;
                            }
                        }
                    } else {
                        // Exclude carbons reached through a carbonyl C=O from beta_c.
                        let via_non_co_nb = env.edges[idx].iter().any(|e1| {
                            !is_carbonyl_c(e1.to) && env.edges[e1.to].iter().any(|e2| e2.to == j)
                        });
                        if via_non_co_nb {
                            beta_c += 1;
                            if is_alkyne_c(j) {
                                beta_alkyne += 1;
                            }
                        }
                    }
                }
                "O" => {
                    // Exclude carbonyl =O and carboxyl/ester/carbamate O reached via C=O from beta_o,
                    // while keeping ester alkoxy -O- reached via an sp3 C (e.g. ethyl ester CH3 ~14.3 ppm).
                    let is_co_dbl_o = env.edges[j]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C");
                    let via_non_co_nb = env.edges[idx].iter().any(|e1| {
                        !is_carbonyl_c(e1.to) && env.edges[e1.to].iter().any(|e2| e2.to == j)
                    });
                    if !is_co_dbl_o && via_non_co_nb {
                        beta_o += 1;
                    }
                }
                "N" => {
                    // Only count saturated sp3 aliphatic N as beta_n (+10.0);
                    // oxime/imine (=N-) gets +2.5 (acetophenone oxime CH3 ~12.3 ppm).
                    let is_amide_n = env.edges[j].iter().any(|e| is_carbonyl_c(e.to));
                    let is_dbl_n = env.edges[j].iter().any(|e| e.mark == "=");
                    let is_unsat_or_ox = env.edges[j]
                        .iter()
                        .any(|e| e.mark == "=" || e.mark == "%" || env.atoms[e.to].element == "O");
                    if !env.aromatic[j] && !is_amide_n && !is_unsat_or_ox {
                        beta_n += 1;
                    } else if !env.aromatic[j] && is_dbl_n {
                        beta_oxime_n += 1;
                    }
                }
                "S" => beta_s += 1,
                "F" => beta_f += 1,
                "Cl" => beta_cl += 1,
                "Br" => beta_br += 1,
                "I" => beta_i += 1,
                _ => {}
            },
            3 => match el {
                "C" => gamma_c += 1,
                "O" => {
                    let is_carbonyl_o = env.edges[j]
                        .iter()
                        .any(|e| e.mark == "=" && env.atoms[e.to].element == "C");
                    let is_metal_o = env.edges[j]
                        .iter()
                        .any(|e| is_metal_like(&env.atoms[e.to].element));
                    if !is_carbonyl_o && !is_metal_o {
                        gamma_o += 1;
                    }
                }
                "N" => {
                    let is_amide_n = env.edges[j].iter().any(|e| is_carbonyl_c(e.to));
                    if !is_amide_n {
                        gamma_n += 1;
                    }
                }
                _ => {}
            },
            4 if el == "C" => {
                delta_c += 1;
            }
            _ => {}
        }
    }

    // 3-membered ring strain corrections (epoxide, aziridine, cyclopropane).
    if in_small_ring(env, idx, 3) {
        if alpha_o >= 1 {
            return match env.atoms[idx].h_count {
                2 => 44.5, // epoxide CH2-O
                1 => 50.5, // epoxide CH-O
                _ => 55.0, // epoxide C-O
            };
        }
        if alpha_n >= 1 {
            return match env.atoms[idx].h_count {
                2 => 22.0,
                1 => 29.0,
                _ => 34.0,
            };
        }
        return match env.atoms[idx].h_count {
            2 => 2.0,
            1 => 9.0,
            _ => 15.0,
        };
    }

    // 1,3-dioxolane (CH2=64.8), N-glycoside C1' (CH=87.5), & furanose ring CH (C4'=85.0, C2'/3'=72.5).
    if in_small_ring(env, idx, 5) && alpha_o == 1 && alpha_n == 1 && env.atoms[idx].h_count == 1 {
        return 87.5; // ribose/nucleoside N-glycoside anomeric C1'
    }
    if in_small_ring(env, idx, 5) && alpha_o == 2 {
        return 95.2;
    }
    if in_small_ring(env, idx, 5) && alpha_o == 1 && beta_o >= 1 {
        if env.atoms[idx].h_count == 2 {
            return 64.8; // 1,3-dioxolane CH2
        }
        if env.atoms[idx].h_count == 1 {
            return if alpha_oh == 1 { 72.5 } else { 85.0 }; // furanose C2'/3' vs C4'
        }
    }
    // General anomeric / acetal / hemiacetal O-C-O saturation (93..105 ppm).
    if alpha_o >= 2 {
        return match env.atoms[idx].h_count {
            2 => 95.2,
            1 => {
                if in_small_ring(env, idx, 6) && alpha_oh == 1 {
                    92.7
                } else {
                    100.5
                }
            }
            _ => 104.0,
        };
    }
    // 6-ring pyranose sugar (e.g. glucose): anomeric C1, ring CH-OH C2-C5, exocyclic CH2-OH C6.
    if in_small_ring(env, idx, 6) {
        let ring_o_count = env.edges[idx]
            .iter()
            .filter(|e| env.atoms[e.to].element == "O" && in_small_ring(env, e.to, 6))
            .count();
        if ring_o_count == 1 && alpha_oh == 1 && beta_o >= 1 {
            return 92.7; // anomeric C1
        }
        if alpha_oh == 1 && beta_o >= 1 {
            return 72.0; // pyranose ring CH-OH
        }
        if alpha_o == 1 && alpha_oh == 0 && beta_o >= 1 {
            return 72.0; // pyranose ring C5-O
        }
    }
    if alpha_oh == 1
        && env.atoms[idx].h_count == 2
        && env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "C"
                && in_small_ring(env, e.to, 6)
                && env.edges[e.to]
                    .iter()
                    .any(|e2| env.atoms[e2.to].element == "O")
        })
    {
        return 61.2; // pyranose exocyclic CH2-OH (C6)
    }
    // Cyclic 5-ring ether (THF class: C2/C5=67.9, C3/C4=25.6).
    if in_small_ring(env, idx, 5)
        && alpha_co == 0
        && (0..n).any(|u| {
            env.atoms[u].element == "O"
                && env.edges[u].len() == 2
                && in_small_ring(env, u, 5)
                && !env.edges[u].iter().any(|e| is_carbonyl_c(e.to))
        })
    {
        return if alpha_o == 1 { 67.9 } else { 25.6 };
    }
    // Direct α-carbonyl methyl/methylene/methine (Pretsch Table C-6): ketone, ester, aryl ketone, acid.
    if alpha_co == 1 && alpha_o == 0 && alpha_n == 0 {
        let co_idx = env.edges[idx]
            .iter()
            .find(|e| is_carbonyl_c(e.to))
            .map(|e| e.to);
        if let Some(co) = co_idx {
            let co_has_ester_o = env.edges[co].iter().any(|e| {
                e.mark.is_empty() && env.atoms[e.to].element == "O" && env.edges[e.to].len() >= 2
            });
            let co_has_oh = env.edges[co].iter().any(|e| {
                e.mark.is_empty() && env.atoms[e.to].element == "O" && env.edges[e.to].len() == 1
            });
            let co_has_arom = env.edges[co].iter().any(|e| env.aromatic[e.to]);
            let co_has_dbl_c = env.edges[co].iter().any(|e| {
                e.to != idx
                    && env.atoms[e.to].element == "C"
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != co && e2.mark == "=" && env.atoms[e2.to].element == "C")
            });
            if env.atoms[idx].h_count == 3 && co_has_ester_o {
                return 21.0; // acetate / aryl acetate α-methyl
            }
            if env.atoms[idx].h_count == 3 && co_has_arom {
                return 26.5; // aryl ketone α-methyl
            }
            if env.atoms[idx].h_count == 3 && co_has_dbl_c {
                return 26.0; // conjugated α,β-unsaturated ketone α-methyl
            }
            if env.atoms[idx].h_count == 3 && !co_has_oh {
                return 30.9; // saturated aliphatic ketone α-methyl
            }
            if in_small_ring(env, idx, 6)
                && env.atoms[idx].h_count == 2
                && !co_has_oh
                && !co_has_ester_o
            {
                let ring_is_enone = (0..n).any(|u| {
                    is_carbonyl_c(u)
                        && in_small_ring(env, u, 6)
                        && env.edges[u].iter().any(|e| {
                            env.atoms[e.to].element == "C"
                                && env.edges[e.to].iter().any(|e2| e2.mark == "=")
                        })
                });
                return if ring_is_enone { 38.1 } else { 42.0 };
            }
            if co_has_oh && alpha_arom_c >= 1 {
                return 45.1; // α-aryl carboxylic acid methine
            }
        }
    }
    // Benzylic methylene adjacent to an isobutyl-type branched sp3 alkyl chain (ONLY when no α-heteroatom!).
    // Exclude ortho aromatic ring carbons by checking the single non-aromatic α-C neighbor explicitly.
    let alpha_hal = alpha_f + alpha_cl + alpha_br + alpha_i;
    let is_isobutyl_benzylic = if alpha_arom_c == 1
        && alpha_o == 0
        && alpha_n == 0
        && alpha_s == 0
        && alpha_hal == 0
        && env.atoms[idx].h_count == 2
    {
        let non_arom_alpha_cs: Vec<usize> = env.edges[idx]
            .iter()
            .map(|e| e.to)
            .filter(|&u| env.atoms[u].element == "C" && !env.aromatic[u])
            .collect();
        if non_arom_alpha_cs.len() == 1 {
            let ac = non_arom_alpha_cs[0];
            let has_het_nb = env.edges[ac].iter().any(|e| {
                e.to != idx
                    && matches!(
                        env.atoms[e.to].element.as_str(),
                        "O" | "N" | "S" | "F" | "Cl" | "Br" | "I"
                    )
            });
            let sp3_c_nbs = env.edges[ac]
                .iter()
                .filter(|e| {
                    e.to != idx
                        && env.atoms[e.to].element == "C"
                        && !env.aromatic[e.to]
                        && !is_carbonyl_c(e.to)
                })
                .count();
            !has_het_nb && sp3_c_nbs >= 2
        } else {
            false
        }
    } else {
        false
    };
    if is_isobutyl_benzylic {
        return 45.0;
    }

    // 5-ring cyclic ketone (cyclopentanone: α-CH2 ~38.3, β-CH2 ~23.2).
    if in_small_ring(env, idx, 5)
        && env.atoms[idx].element == "C"
        && env.atoms[idx].h_count == 2
        && alpha_o == 0
        && alpha_n == 0
        && (0..n).any(|u| {
            is_carbonyl_c(u)
                && in_small_ring(env, u, 5)
                && !env.edges[u].iter().any(|e| {
                    e.mark.is_empty() && matches!(env.atoms[e.to].element.as_str(), "O" | "N")
                })
        })
    {
        return if alpha_co >= 1 { 38.3 } else { 23.2 };
    }

    // 2-pyrrolidone (5-ring lactam) and gamma-butyrolactone (5-ring lactone) CH2 positions.
    if in_small_ring(env, idx, 5) && env.atoms[idx].element == "C" {
        let on_ring_o = env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "O"
                && env.edges[e.to].len() == 2
                && env.edges[e.to].iter().any(|e2| is_carbonyl_c(e2.to))
        });
        if on_ring_o {
            return 68.6;
        }
        let ring_has_lactone_o = (0..n).any(|u| {
            env.atoms[u].element == "O"
                && env.edges[u].len() == 2
                && env.edges[u].iter().any(|e| is_carbonyl_c(e.to))
                && in_small_ring(env, u, 5)
        });
        if ring_has_lactone_o {
            if alpha_co >= 1 {
                return 27.8;
            }
            return 22.2;
        }
        let on_lactam_n = env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "N" && env.edges[e.to].iter().any(|e2| is_carbonyl_c(e2.to))
        });
        if on_lactam_n {
            return 42.3;
        }
        let ring_has_lactam_n = (0..n).any(|u| {
            env.atoms[u].element == "N"
                && env.edges[u].iter().any(|e| is_carbonyl_c(e.to))
                && in_small_ring(env, u, 5)
        });
        if ring_has_lactam_n {
            if alpha_co >= 1 && alpha_n >= 1 {
                return 56.0; // creatinine / hydantoin 5-ring N-CH2-C=O
            }
            if alpha_co >= 1 {
                return 30.2;
            }
            return 20.9;
        }
    }

    // Grant & Paul (1964) base + α/β/γ/δ carbon increments.
    let mut shift = -2.3 + 9.1 * alpha_c as f64 + 9.4 * beta_c as f64 - 2.5 * gamma_c as f64
        + 0.3 * delta_c as f64;

    // Cyclic 6-ring conformational correction (methylcyclohexane & cyclohex-2-en-1-one CH2 only).
    let in_6_aliph = in_small_ring(env, idx, 6);
    if in_6_aliph && env.atoms[idx].h_count == 2 && alpha_c == 2 && alpha_o == 0 && alpha_n == 0 {
        let ring_is_enone = (0..n).any(|u| {
            is_carbonyl_c(u)
                && in_small_ring(env, u, 6)
                && env.edges[u].iter().any(|e| {
                    env.atoms[e.to].element == "C"
                        && env.edges[e.to].iter().any(|e2| e2.mark == "=")
                })
        });
        if ring_is_enone {
            if alpha_co >= 1 {
                return 38.1;
            }
            if env.edges[idx].iter().any(|e| {
                env.atoms[e.to].element == "C" && env.edges[e.to].iter().any(|e2| e2.mark == "=")
            }) {
                return 25.7;
            }
            return 22.8;
        }
    }
    if in_6_aliph {
        shift -= 6.5;
    } else if in_small_ring(env, idx, 5) {
        shift -= 8.0; // saturated 5-ring conformational offset (cyclopentane, pyrrolidine, fluorene CH2)
    }

    // Steric branching correction (Grant & Paul Table II).
    let max_nb_c_deg = env.edges[idx]
        .iter()
        .filter(|e| env.atoms[e.to].element == "C")
        .map(|e| env.edges[e.to].len())
        .max()
        .unwrap_or(0);
    let in_cyclic_56 = in_small_ring(env, idx, 5) || in_6_aliph;
    if alpha_c == 1 && max_nb_c_deg == 4 {
        shift -= 1.1;
        if beta_c >= 3 && !in_6_aliph {
            shift -= 3.0; // 1°(4°) steric correction (neopentane / 3,3-dimethylpentane)
        }
    } else if alpha_c == 4 {
        if in_cyclic_56 {
            shift -= 6.1 + 1.5 * (beta_c.min(4) as f64); // cyclic 4° C (steroid/terpene ~38-57)
        } else {
            shift -= 6.1 + 7.1 * (beta_c as f64); // acyclic 4°(1°/2°) (3,3-dimethylpentane 32.6)
        }
    } else if alpha_c == 3 && beta_c >= 2 && !in_6_aliph {
        shift -= 2.5;
    } else if alpha_c == 2 && beta_c >= 3 && !in_6_aliph {
        shift -= if max_nb_c_deg == 4 { 7.5 } else { 1.5 }; // 2°(4°) steric correction
    }

    // Subtract redundant C increments when neighbor is aromatic/carbonyl/alkyne.
    if alpha_arom_c > 0 {
        shift += 2.0 * alpha_arom_c as f64;
    }
    if alpha_co > 0 {
        if alpha_o == 0 && alpha_n == 0 {
            let co_is_acid_est_amide = env.edges[idx].iter().any(|e| {
                is_carbonyl_c(e.to)
                    && env.edges[e.to].iter().any(|e2| {
                        e2.mark.is_empty() && matches!(env.atoms[e2.to].element.as_str(), "O" | "N")
                    })
            });
            // Pretsch Table C-6: ketone/aldehyde +29..+31 total (+20 beyond +9.1);
            // acid/ester/amide +20..+22 total (+11.5 beyond +9.1).
            shift += if co_is_acid_est_amide { 11.5 } else { 19.5 } * alpha_co as f64;
            if alpha_co >= 2 && env.atoms[idx].h_count == 2 {
                shift += 6.5; // 1,3-dicarbonyl active methylene (diethyl malonate ~41.0 vs 41.6)
            }
        } else {
            shift += 1.0 * alpha_co as f64;
        }
    }
    if alpha_alkyne > 0 {
        shift -= 9.5 * alpha_alkyne as f64;
    }
    if beta_alkyne > 0 {
        shift -= 3.5 * beta_alkyne as f64;
    }

    // Heteroatom α/β/γ increments (Pretsch et al. 2009, replacing H).
    if alpha_f >= 3 {
        return 124.5; // -CF3 fluorine saturation
    } else if alpha_f == 2 {
        shift += 109.7;
    } else {
        shift += 68.0 * alpha_f as f64;
    }
    shift += 6.85 * beta_f as f64;
    if alpha_cl == 3 && alpha_c == 0 {
        return 77.2; // chloroform CHCl3 saturation
    }
    if alpha_cl == 2 && alpha_c == 0 {
        return 53.5; // dichloromethane CH2Cl2 saturation
    }
    shift += 31.0 * alpha_cl as f64 + 20.0 * alpha_br as f64 - 6.0 * alpha_i as f64;
    shift += 10.0 * beta_cl as f64 + 11.0 * beta_br as f64 + 11.0 * beta_i as f64;
    // Ester alkoxy CH2-O-C(=O)R gets +8.0 from beta_co_acid; cyclic 6-ring ketone C3 gets +8.0
    // (calibrated with cyclic -6.5 offset); β-aromatic α-CH(Me)COOH (ibuprofen) gets +6.9.
    let beta_co_acid_inc = if alpha_ester_o >= 1 { 8.0 } else { 1.5 };
    let beta_co_ket_inc = if in_6_aliph { 8.0 } else { -0.5 };
    shift += beta_co_acid_inc * beta_co_acid as f64 + beta_co_ket_inc * beta_co_ket as f64;
    if beta_co_acid >= 1
        && alpha_co == 0
        && env.atoms[idx].h_count == 3
        && env.edges[idx].iter().any(|e1| {
            env.atoms[e1.to].element == "C" && env.edges[e1.to].iter().any(|e2| env.aromatic[e2.to])
        })
    {
        shift += 6.9; // α-arylpropionic acid CH3 (ibuprofen ~18.2 ppm)
    }
    if alpha_oh == 1 && alpha_c == 3 {
        shift += 43.9;
    } else if alpha_oh == 1 && alpha_c == 2 {
        shift += if beta_c >= 3 { 44.5 } else { 49.0 }; // secondary α-OH (2-propanol ~64.9, lactic ~65.9)
    } else {
        shift += 51.5 * alpha_oh as f64;
    }
    if alpha_or >= 1 && env.atoms[idx].h_count == 3 {
        let on_hetero_arom_o = env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "O"
                && env.edges[e.to].iter().any(|e2| {
                    env.aromatic[e2.to]
                        && env.edges[e2.to]
                            .iter()
                            .any(|e3| env.aromatic[e3.to] && env.atoms[e3.to].element == "N")
                })
        });
        return if on_hetero_arom_o { 53.3 } else { 55.2 };
    }
    // Direct benzyl aryl ether Ph-CH2-O-Ar (~70.5 ppm, not 76.9).
    if alpha_or == 1
        && alpha_arom_c >= 1
        && alpha_oh == 0
        && alpha_n == 0
        && alpha_s == 0
        && alpha_hal == 0
        && env.atoms[idx].h_count == 2
        && env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "O"
                && env.edges[e.to]
                    .iter()
                    .any(|e2| e2.to != idx && env.aromatic[e2.to])
        })
    {
        return 70.5;
    }
    // Benzyl chloride Ar-CH2-Cl (Pretsch Table C-6 ~46.2 ppm).
    if alpha_arom_c == 1
        && alpha_cl == 1
        && alpha_o == 0
        && alpha_n == 0
        && alpha_s == 0
        && env.atoms[idx].h_count == 2
    {
        return 46.2;
    }
    // Methyl attached to a 5-membered heteroaromatic ring (e.g. methylpyrazole ~12 ppm).
    if alpha_arom_c == 1
        && alpha_o == 0
        && alpha_n == 0
        && alpha_s == 0
        && alpha_hal == 0
        && env.atoms[idx].h_count == 3
        && env.edges[idx].iter().any(|e| {
            env.aromatic[e.to] && in_small_ring(env, e.to, 5) && !in_small_ring(env, e.to, 6)
        })
    {
        return 12.2;
    }
    shift += 49.0 * alpha_or as f64;
    shift += 48.6 * alpha_ester_o as f64;
    if alpha_n >= 1 {
        // Amide/formamide N-CH3 (DMF ~34.0) and xanthine/purine aromatic N-CH3 (28.0..33.6).
        let n_nb = env.edges[idx]
            .iter()
            .find(|e| env.atoms[e.to].element == "N")
            .map(|e| e.to);
        if let Some(nu) = n_nb {
            if env.aromatic[nu] && env.atoms[idx].h_count == 3 {
                let adj_co_cnt = env.edges[nu]
                    .iter()
                    .filter(|e| {
                        env.edges[e.to]
                            .iter()
                            .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O")
                    })
                    .count();
                if in_small_ring(env, nu, 5) {
                    return 33.6; // purine N7-CH3
                }
                if adj_co_cnt >= 2 {
                    return 28.0; // purine N1-CH3 (between two C=O)
                }
                if adj_co_cnt == 1 {
                    return 29.8; // purine N3-CH3
                }
            }
            if env.edges[nu].iter().any(|e2| is_carbonyl_c(e2.to)) && env.atoms[idx].h_count == 3 {
                // Monosubstituted NH-CH3 amide/formamide (~25.8) vs tertiary N(CH3)2 (DMF ~34.0).
                return if env.atoms[nu].h_count >= 1 {
                    25.8
                } else {
                    34.0
                };
            }
        }
        let on_arom_or_amide_n = env.edges[idx].iter().any(|e| {
            env.atoms[e.to].element == "N"
                && (env.aromatic[e.to] || env.edges[e.to].iter().any(|e2| is_carbonyl_c(e2.to)))
        });
        shift += if on_arom_or_amide_n && env.atoms[idx].h_count == 3 {
            24.0
        } else {
            29.0
        } * alpha_n as f64;
    }
    if alpha_s >= 1 {
        // Distinguish oxidized sulfur (sulfone/sulfonate/sulfonamide SO2, sulfoxide SO) from thioether S.
        let s_ox = env.edges[idx]
            .iter()
            .filter(|e| env.atoms[e.to].element == "S")
            .map(|e| {
                env.edges[e.to]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
                    .count()
            })
            .max()
            .unwrap_or(0);
        if s_ox >= 2 && alpha_o == 0 && alpha_n == 0 {
            return match env.atoms[idx].h_count {
                3 => 43.5, // methyl sulfone / mesylate
                2 => 54.0, // CH2-SO2
                1 => 58.0,
                _ => 62.0,
            };
        }
        if s_ox == 1 && alpha_o == 0 && alpha_n == 0 {
            return match env.atoms[idx].h_count {
                3 => 40.5, // methyl sulfoxide (DMSO ~40.7)
                2 => 48.0,
                1 => 54.0,
                _ => 58.0,
            };
        }
        // Thioether relative to carbon skeleton replacement (Grant & Paul C2/C4 already present).
        shift += if alpha_c == 0 { 10.3 } else { 12.1 } * alpha_s as f64;
    }
    shift += if alpha_c == 3 && beta_o >= 1 {
        0.0
    } else if alpha_o == 0 && env.atoms[idx].h_count == 2 && beta_o >= 1 {
        9.5 * beta_o as f64 // Pretsch Table C-6 β-O on CH2 (oxane C3, linear ethers/alcohols)
    } else if beta_o == 1 && alpha_c == 1 && max_nb_c_deg == 4 {
        6.8
    } else if beta_o == 1 && alpha_c == 1 && beta_c >= 1 {
        // Secondary alcohol / metal-lactate β-oxygen increment without double-counting β-carbon.
        3.0
    } else if beta_o == 1 && alpha_c == 1 {
        9.5 // Pretsch Table C-6 β-O on CH3 (ethyl acetate/benzoate CH3 ~14.1 ppm)
    } else if beta_c >= 1 {
        3.0 * beta_o as f64
    } else {
        10.0 * beta_o as f64
    };
    shift += 10.0 * beta_n as f64 + 2.5 * beta_oxime_n as f64; // Pretsch Table C-6 β-N (piperidine C3 ~26.3, oxime CH3 ~12.3)
    shift -= 3.5 * gamma_n as f64;
    shift += 10.0 * beta_s as f64;
    shift -= 2.0 * gamma_o as f64;

    // Lindeman–Adams (1971) cyclic/steroid/triterpene saturation to prevent runaway
    // linear α/β sums on polycyclic 3° CH, 4° C, and angular CH3 carbons.
    if alpha_o == 0 && alpha_n == 0 && alpha_s == 0 && alpha_hal == 0 && alpha_co == 0 {
        let in_fused = in_small_ring(env, idx, 5) || in_small_ring(env, idx, 6);
        if in_fused && alpha_c >= 4 {
            shift = shift.clamp(35.0, 48.0);
        } else if in_fused && alpha_c == 3 {
            shift = shift.clamp(33.0, 58.0);
        } else if alpha_c == 1 && max_nb_c_deg == 4 && beta_c >= 3 && gamma_c >= 3 {
            shift = shift.clamp(11.0, 22.0); // angular steroid/triterpene CH3
        }
    }

    shift
}

/// Pascual–Meier–Simon (1966) / Pretsch Table H-5 alkene 1H shift estimator.
fn estimate_alkene_h1(env: &TopologicalEnv, idx: usize) -> f64 {
    let mut partner = None;
    for e in &env.edges[idx] {
        if e.mark == "=" && env.atoms[e.to].element == "C" {
            partner = Some((e.to, e.bond_idx));
            break;
        }
    }
    let Some((p, dbl_bi)) = partner else {
        return 5.40;
    };
    // Classify substituent Z increments: (gem, cis, trans).
    let z_inc = |sub: usize| -> (f64, f64, f64) {
        let a = &env.atoms[sub];
        if env.aromatic[sub] {
            return (1.38, 0.36, -0.07);
        }
        match a.element.as_str() {
            "O" => (1.22, -1.07, -1.21),
            "N" => (0.80, -1.26, -1.21),
            "F" => (1.54, -0.40, -1.02),
            "Cl" => (1.08, 0.18, 0.13),
            "Br" => (1.07, 0.45, 0.55),
            "I" => (1.14, 0.81, 0.88),
            "S" => (1.11, -0.29, -0.13),
            "C" => {
                let is_co = env.edges[sub]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O");
                let is_acid_or_est = is_co
                    && env.edges[sub]
                        .iter()
                        .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "O");
                let is_cn = env.edges[sub]
                    .iter()
                    .any(|e2| e2.mark == "%" && env.atoms[e2.to].element == "N");
                let is_conj_c = env.edges[sub]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C");
                if is_acid_or_est {
                    (0.80, 0.98, 0.32) // Pretsch Table H-5 -COOH/-COOR
                } else if is_co {
                    (1.10, 1.12, 0.87)
                } else if is_cn {
                    (0.27, 0.75, 0.55)
                } else if is_conj_c {
                    (1.00, -0.08, -0.03)
                } else {
                    (0.45, -0.22, -0.28)
                }
            }
            _ => (0.0, 0.0, 0.0),
        }
    };
    let mut shift = 5.25;
    for e in &env.edges[idx] {
        if e.to != p {
            shift += z_inc(e.to).0;
        }
    }
    let b = &env.bonds[dbl_bi];
    // For a trans (E) double bond, the two heavy substituents are trans to each other,
    // so each H is CIS to the substituent on the opposite alkene carbon (and vice versa for Z).
    // When b.stereo is None (OpenSMILES encodes stereo on flanking '/' and '\' single bonds),
    // decode the flanking bond directions using the same convention as 3J_cis / 3J_trans.
    let is_sub_cis = match b.stereo {
        BondStereoTag::Cis => true,
        BondStereoTag::Trans => false,
        _ => {
            let dir_sign = |center: usize, other: usize| -> Option<i8> {
                for e in &env.edges[center] {
                    if e.to == other {
                        continue;
                    }
                    let fb = &env.bonds[e.bond_idx];
                    let raw = match fb.stereo {
                        BondStereoTag::Slash => 1i8,
                        BondStereoTag::Backslash => -1i8,
                        _ => continue,
                    };
                    return Some(if fb.a == center { raw } else { -raw });
                }
                None
            };
            matches!((dir_sign(idx, p), dir_sign(p, idx)), (Some(su), Some(sv)) if su == sv)
        }
    };
    let is_h_cis_to_sub = !is_sub_cis;
    let p_subs: Vec<usize> = env.edges[p]
        .iter()
        .filter(|e| e.to != idx)
        .map(|e| e.to)
        .collect();
    if p_subs.len() == 1 {
        let (_, zc, zt) = z_inc(p_subs[0]);
        shift += if is_h_cis_to_sub { zc } else { zt };
    } else if p_subs.len() == 2 {
        let (_, zc0, zt0) = z_inc(p_subs[0]);
        let (_, zc1, zt1) = z_inc(p_subs[1]);
        shift += 0.5 * (zc0 + zt0 + zc1 + zt1);
    }
    shift
}

/// Strictly Kekulé- and atom-order-invariant sp3 1H chemical shift estimator
/// (Shoolery 1959, Pretsch et al. 2009 Tables H-2 & H-3 with α/β increments).
fn estimate_sp3_h1(env: &TopologicalEnv, idx: usize) -> f64 {
    let n = env.atoms.len();
    let a = &env.atoms[idx];
    let nbs = &env.edges[idx];
    let is_dbl = |e: &EnvEdge| e.mark == "=";
    let is_carbonyl_c = |u: usize| -> bool {
        env.atoms[u].element == "C"
            && env.edges[u]
                .iter()
                .any(|e| is_dbl(e) && env.atoms[e.to].element == "O")
    };

    // 3-membered epoxide ring 1H (CH2-O ~2.65, CH-O ~2.95).
    let alpha_o = nbs
        .iter()
        .filter(|e| env.atoms[e.to].element == "O")
        .count();
    if in_small_ring(env, idx, 3) && alpha_o >= 1 {
        return if a.h_count == 2 { 2.65 } else { 2.95 };
    }
    // Polychloromethane (CHCl3 = 7.26, CH2Cl2 = 5.30).
    let alpha_cl = nbs
        .iter()
        .filter(|e| env.atoms[e.to].element == "Cl")
        .count();
    if alpha_cl >= 2 {
        return 1.20 + 2.02 * alpha_cl as f64;
    }
    let alpha_n = nbs
        .iter()
        .filter(|e| env.atoms[e.to].element == "N")
        .count();
    let has_arom_nb = nbs.iter().any(|e| env.aromatic[e.to]);
    let has_co_nb = nbs.iter().any(|e| is_carbonyl_c(e.to));

    // Pyranose cyclic sugar (glucose) anomeric H1, ring CH-OH, exocyclic CH2-OH.
    if in_small_ring(env, idx, 6) && alpha_o == 2 {
        return 5.23; // anomeric H1
    }
    if in_small_ring(env, idx, 6) && alpha_o == 1 && a.h_count == 1 {
        return 3.70; // pyranose H2-H5 (3.41..3.84)
    }

    // Purine/xanthine & amide N-CH3 shifts.
    if alpha_n == 1 && a.h_count == 3 {
        if let Some(nu) = nbs
            .iter()
            .find(|e| env.atoms[e.to].element == "N")
            .map(|e| e.to)
        {
            if env.aromatic[nu] {
                if in_small_ring(env, nu, 5) {
                    return 3.99; // caffeine N7-CH3
                }
                let adj_co = env.edges[nu].iter().filter(|e| is_carbonyl_c(e.to)).count();
                if adj_co >= 2 {
                    return 3.41; // N1-CH3
                }
                if adj_co == 1 {
                    return 3.59; // N3-CH3
                }
            }
            if env.edges[nu].iter().any(|e| is_carbonyl_c(e.to)) {
                return 2.92; // DMF / amide N-CH3
            }
        }
    }

    // α-Carbonyl methyl/methylene/methine (ketone, ester, aryl ketone, aryl acetate, acid).
    if has_co_nb && alpha_o == 0 && alpha_n == 0 {
        if let Some(co) = nbs.iter().find(|e| is_carbonyl_c(e.to)).map(|e| e.to) {
            let co_has_arom = env.edges[co].iter().any(|e| env.aromatic[e.to]);
            let co_has_ester_o = env.edges[co].iter().any(|e| {
                e.mark.is_empty() && env.atoms[e.to].element == "O" && env.edges[e.to].len() >= 2
            });
            let ester_o_is_aryl = env.edges[co].iter().any(|e| {
                e.mark.is_empty()
                    && env.atoms[e.to].element == "O"
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != co && env.aromatic[e2.to])
            });
            if a.h_count == 3 && ester_o_is_aryl {
                return 2.35; // aryl acetate (aspirin)
            }
            if a.h_count == 3 && co_has_ester_o {
                return 2.05; // alkyl acetate (EtOAc)
            }
            if a.h_count == 3 && co_has_arom {
                return 2.58; // aryl ketone (4-bromoacetophenone)
            }
            if a.h_count == 3 {
                return 2.17; // ketone (acetone)
            }
            if has_arom_nb && a.h_count == 1 {
                return 3.71; // Ar-CH(Me)-COOH (ibuprofen)
            }
            if a.h_count == 2 && in_small_ring(env, idx, 6) {
                return 2.33; // cyclohexanone α-CH2
            }
        }
    }

    // General Shoolery base + α/β increments.
    let mut shift = match a.h_count {
        3 => 0.90,
        2 => 1.25,
        1 => 1.65,
        _ => 1.20,
    };
    for e in nbs {
        let nb = e.to;
        let nb_el = env.atoms[nb].element.as_str();
        shift += match nb_el {
            "O" => {
                let on_arom = env.edges[nb]
                    .iter()
                    .any(|e2| e2.to != idx && env.aromatic[e2.to]);
                let on_co = env.edges[nb]
                    .iter()
                    .any(|e2| e2.to != idx && is_carbonyl_c(e2.to));
                if on_arom {
                    2.89 // anisole O-CH3
                } else if on_co {
                    2.85 // ester O-CH2
                } else {
                    2.44 // alcohol / ether
                }
            }
            "N" => {
                if env.atoms[nb].formal_charge > 0 {
                    1.55 + 0.78 // quaternary ammonium [N+] deshielding
                } else if in_small_ring(env, idx, 5) || in_small_ring(env, idx, 6) {
                    1.60 // cyclic amine CH2-NH (pyrrolidine ~2.85)
                } else {
                    1.55
                }
            }
            "F" => 3.30,
            "Cl" => 2.53, // Pretsch Table H-2 α-Cl (2-chloropropane CH ~4.20)
            "Br" => 2.10,
            "I" => 1.85,
            "S" => {
                let s_ox = env.edges[nb]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
                    .count();
                if s_ox >= 2 {
                    2.15 // sulfone / sulfonamide / sulfonate
                } else if s_ox == 1 {
                    1.75 // sulfoxide
                } else {
                    1.25 // thioether
                }
            }
            "C" if is_carbonyl_c(nb) => 1.15,
            "C" if env.edges[nb]
                .iter()
                .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "S") =>
            {
                1.65 // α-thiocarbonyl (thioacetamide ~2.55 ppm)
            }
            "C" if env.edges[nb]
                .iter()
                .any(|e2| e2.mark == "%" && env.atoms[e2.to].element == "N") =>
            {
                1.08 // α-nitrile (acetonitrile ~1.98 ppm)
            }
            "C" if !env.aromatic[nb]
                && env.edges[nb]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C") =>
            {
                0.75 // allylic α-C=C increment
            }
            _ => 0.0,
        };
    }
    if has_arom_nb {
        shift += if a.h_count == 3 { 1.46 } else { 1.20 };
    }

    // β-substituent increments (Pretsch Table H-3): β-O (not carbonyl =O), β-N, β-Cl/Br, β-CO, β-Ar.
    let mut beta_o = 0usize;
    let mut beta_n = 0usize;
    let mut beta_cl = 0usize;
    let mut beta_br = 0usize;
    let mut beta_co = 0usize;
    let mut beta_arom = 0usize;
    for e1 in nbs {
        let u = e1.to;
        if env.atoms[u].element != "C" || env.aromatic[u] {
            continue;
        }
        for e2 in &env.edges[u] {
            let v = e2.to;
            if v == idx {
                continue;
            }
            if env.atoms[v].element == "O"
                && e2.mark.is_empty()
                && !is_carbonyl_c(u)
                && !is_carbonyl_c(v)
            {
                beta_o += 1;
            }
            if env.atoms[v].element == "N"
                && e2.mark.is_empty()
                && !is_carbonyl_c(u)
                && !env.edges[u]
                    .iter()
                    .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "S")
                && !env.edges[v].iter().any(|e3| is_carbonyl_c(e3.to))
            {
                beta_n += 1;
            }
            if env.atoms[v].element == "Cl" {
                beta_cl += 1;
            }
            if env.atoms[v].element == "Br" {
                beta_br += 1;
            }
            if is_carbonyl_c(v) {
                beta_co += 1;
            }
            if env.aromatic[v] {
                beta_arom += 1;
            }
        }
    }
    if alpha_o == 0 {
        shift += 0.32 * (beta_o.min(2) as f64);
        // 5-ring cyclic ether (THF) rigid γ-O deshielding (~+0.28).
        if in_small_ring(env, idx, 5)
            && beta_o >= 1
            && (0..n).any(|u| {
                env.atoms[u].element == "O"
                    && in_small_ring(env, u, 5)
                    && !env.edges[u].iter().any(|e| is_carbonyl_c(e.to))
            })
        {
            shift += 0.28;
        }
    }
    if alpha_n == 0 && beta_n > 0 {
        shift += 0.38 * (beta_n.min(2) as f64); // Pretsch Table H-3 β-N (pyrrolidine β-CH2)
    }
    shift += 0.52 * (beta_cl.min(2) as f64) + 0.60 * (beta_br.min(2) as f64);
    if !has_co_nb && beta_co > 0 {
        shift += if a.h_count == 3 { 0.20 } else { 0.25 }; // Pretsch Table H-3 β-CO
    }
    // Pretsch Table H-2 attenuation on α-hydroxy (~4.24) and α-amino (~3.85) acid methines.
    if a.h_count == 1 && has_co_nb {
        if alpha_o >= 1 {
            shift -= 1.00;
        } else if alpha_n >= 1 {
            shift -= 0.50;
        }
    }
    // 6-ring cyclic ketone γ-CH2 (chair conformational shift, cyclohexanone C4 ~1.72).
    if in_small_ring(env, idx, 6)
        && a.h_count == 2
        && alpha_o == 0
        && !has_co_nb
        && beta_co == 0
        && (0..env.atoms.len()).any(|u| is_carbonyl_c(u) && in_small_ring(env, u, 6))
    {
        shift = 1.72;
    }
    if !has_arom_nb && beta_arom > 0 {
        shift += match a.h_count {
            3 => 0.30, // cumene CH3
            2 => 0.25,
            1 => 0.20,
            _ => 0.0,
        };
    }
    shift
}

/// Strictly Kekulé- and atom-order-invariant aromatic/heteroaromatic 1H chemical shift
/// estimator (Pretsch et al. 2009 Tables H-12, H-15, H-16).
fn estimate_aromatic_h1(env: &TopologicalEnv, idx: usize) -> f64 {
    let n = env.atoms.len();
    let dist = same_ring_arom_distances(env, idx, 4);
    let in_5 = in_small_ring(env, idx, 5);
    let in_6 = in_small_ring(env, idx, 6);

    let arom_ns: Vec<usize> = (0..n)
        .filter(|&u| env.aromatic[u] && env.atoms[u].element == "N")
        .collect();
    let arom_cs: Vec<usize> = (0..n)
        .filter(|&u| env.aromatic[u] && env.atoms[u].element == "C")
        .collect();
    let is_bridgehead =
        |u: usize| -> bool { env.edges[u].iter().filter(|e| env.aromatic[e.to]).count() >= 3 };
    let bridgeheads: Vec<usize> = (0..n)
        .filter(|&u| env.aromatic[u] && is_bridgehead(u))
        .collect();

    // Fused 6+5 xanthine/purine C8-H (caffeine H8 ~7.51).
    if in_5 && arom_ns.len() >= 3 {
        return 7.51;
    }

    // Fused 6+5 indole (8 arom C + 1 arom N).
    if arom_ns.len() == 1 && arom_cs.len() == 8 && bridgeheads.len() == 2 {
        let n_idx = arom_ns[0];
        let d_n = heavy_ring_distances(env, n_idx, 5)[idx];
        if in_5 {
            return if d_n == 1 { 7.20 } else { 6.55 }; // H2 / H3
        }
        let adj_bh = env.edges[idx]
            .iter()
            .any(|e| env.aromatic[e.to] && is_bridgehead(e.to));
        if adj_bh {
            return if d_n == 2 { 7.40 } else { 7.65 }; // H7 / H4
        }
        return if d_n == 3 { 7.22 } else { 7.12 }; // H6 / H5
    }

    // Fused 6+6 naphthalene (10 arom C, 0 arom N).
    if arom_ns.is_empty() && arom_cs.len() == 10 && bridgeheads.len() == 2 {
        let adj_bh = env.edges[idx]
            .iter()
            .any(|e| env.aromatic[e.to] && is_bridgehead(e.to));
        return if adj_bh { 7.85 } else { 7.48 };
    }

    // Fused 6+6 quinoline (9 arom C + 1 arom N).
    if arom_ns.len() == 1 && arom_cs.len() == 9 && bridgeheads.len() == 2 {
        let n_idx = arom_ns[0];
        let d_n = heavy_ring_distances(env, n_idx, 6)[idx];
        let adj_bh = env.edges[idx]
            .iter()
            .any(|e| env.aromatic[e.to] && is_bridgehead(e.to));
        let bh_near_n = bridgeheads
            .iter()
            .copied()
            .find(|&b| heavy_ring_distances(env, n_idx, 2)[b] == 1);
        let adj_c8a = bh_near_n.is_some_and(|b| env.edges[idx].iter().any(|e| e.to == b));
        // Ring containing N: C2(d_n=1), C3(d_n=2,!adj_bh), C4(d_n=3,adj_bh).
        if d_n == 1 {
            return 8.92; // H2
        }
        if d_n == 2 && adj_c8a {
            return 8.11; // H8
        }
        if d_n == 2 {
            return 7.39; // H3
        }
        if adj_bh {
            // H4 (in N-ring, adjacent to non-bridgehead C3 at d_n=2) vs H5 (benzene ring).
            let on_n_ring = env.edges[idx].iter().any(|e| {
                env.aromatic[e.to]
                    && !is_bridgehead(e.to)
                    && heavy_ring_distances(env, n_idx, 3)[e.to] == 2
            });
            return if on_n_ring { 8.15 } else { 7.81 };
        }
        return if d_n == 3 { 7.72 } else { 7.54 }; // H7 / H6
    }

    // 5-membered heteroaromatic 1H baselines (Pretsch Table H-15).
    if in_5 && !in_6 {
        let adj_n = env.edges[idx]
            .iter()
            .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N")
            .count();
        let adj_o = env.edges[idx]
            .iter()
            .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "O")
            .count();
        let adj_s = env.edges[idx]
            .iter()
            .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "S")
            .count();
        if adj_n >= 1 && adj_o >= 1 {
            return 7.95; // oxazole H2
        }
        if adj_o >= 1 && arom_ns.len() == 1 {
            return 7.69; // oxazole H5
        }
        if adj_n >= 1 && adj_s >= 1 {
            return 8.88; // thiazole H2
        }
        if adj_s >= 1 && arom_ns.len() == 1 {
            return 7.41; // thiazole H5
        }
        if adj_o >= 1 {
            return 7.42; // furan H2/5
        }
        if adj_s >= 1 {
            return 7.30; // thiophene H2/5
        }
        if adj_n == 2 {
            return 7.73; // imidazole H2
        }
        if adj_n == 1 && arom_ns.len() == 2 {
            return 7.60; // pyrazole H3/5 / imidazole H4/5
        }
        if adj_n == 1 {
            return 6.68; // pyrrole H2/5
        }
        let ring_has_o =
            (0..n).any(|u| env.aromatic[u] && env.atoms[u].element == "O" && dist[u] <= 2);
        let ring_has_s =
            (0..n).any(|u| env.aromatic[u] && env.atoms[u].element == "S" && dist[u] <= 2);
        if ring_has_o {
            return 6.38; // furan H3/4
        }
        if ring_has_s {
            return 7.10; // thiophene H3/4
        }
        return 6.22; // pyrrole H3/4
    }

    // Fused PAH peri/bay ring-current deshielding (anthracene, phenanthrene, pyrene).
    if arom_ns.is_empty() && arom_cs.len() >= 14 && bridgeheads.len() >= 2 {
        let adj_bh_cnt = env.edges[idx]
            .iter()
            .filter(|e| env.aromatic[e.to] && is_bridgehead(e.to))
            .count();
        if adj_bh_cnt >= 2 {
            return 8.43; // anthracene H9/H10 meso
        }
        if adj_bh_cnt == 1 {
            // Distinguish true bay H (phenanthrene H4/5: outer ring, partner is NOT adj to bridgehead)
            // from middle-ring H9/10 (partner IS adj to another bridgehead -> ~7.73).
            let partner_adj_bh = env.edges[idx].iter().any(|e| {
                env.aromatic[e.to]
                    && !is_bridgehead(e.to)
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != idx && env.aromatic[e2.to] && is_bridgehead(e2.to))
            });
            let my_bh = env.edges[idx]
                .iter()
                .find(|e| env.aromatic[e.to] && is_bridgehead(e.to))
                .map(|e| e.to);
            let bh_adj_bh = my_bh.is_some_and(|b| {
                env.edges[b]
                    .iter()
                    .filter(|e| env.aromatic[e.to] && is_bridgehead(e.to))
                    .count()
                    >= 2
            });
            if partner_adj_bh {
                return 7.73; // phenanthrene H9/H10
            }
            return if bh_adj_bh { 8.65 } else { 8.05 }; // phenanthrene bay H4/5 vs anthracene H1/4/5/8
        }
        return 7.58;
    }

    // Fused 6+6 quinoxaline (8 arom C + 2 arom N, 2 bridgeheads).
    if arom_ns.len() == 2 && arom_cs.len() == 8 && bridgeheads.len() == 2 {
        let d_nn = heavy_ring_distances(env, arom_ns[0], 4)[arom_ns[1]];
        if d_nn == 3 {
            let adj_n = env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N");
            let adj_bh = env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && is_bridgehead(e.to));
            if adj_n {
                return 8.85; // quinoxaline H2/H3
            }
            return if adj_bh { 8.10 } else { 7.75 }; // H5/H8 vs H6/H7
        }
    }

    // Monocyclic pyridine (1 arom N in 6-ring) — apply exocyclic substituent increments (e.g. nicotinamide).
    let mut shift = if in_6 && !in_5 && arom_ns.len() == 1 {
        let d_n = dist[arom_ns[0]];
        match d_n {
            1 => 8.62,
            2 => 7.28,
            _ => 7.68,
        }
    } else {
        7.26
    };

    // Substituted benzene & pyridine (Pretsch Table H-12 ortho/meta/para increments).
    for (j, &d) in dist.iter().enumerate().take(n) {
        if j == idx || !env.aromatic[j] || !(1..=3).contains(&d) {
            continue;
        }
        for ej in &env.edges[j] {
            if env.aromatic[ej.to] {
                // Pretsch Table H-12 aryl substituent across non-fused aromatic-aromatic C-C bridge
                // (biphenyl, fluorene).
                if j != idx && ej.mark.is_empty() && env.atoms[ej.to].element == "C" {
                    shift += match d {
                        1 => 0.30,
                        2 => 0.12,
                        _ => 0.05,
                    };
                }
                continue;
            }
            let el = env.atoms[ej.to].element.as_str();
            let sub = ej.to;
            let delta = if el == "N"
                && env.edges[sub]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "O")
                    .count()
                    >= 2
            {
                match d {
                    1 => 0.95,
                    2 => 0.29,
                    _ => 0.44,
                }
            } else if el == "N" && ej.mark.is_empty() {
                // Pretsch Table H-12 aniline -NH2/-NR2: ortho -0.75, meta -0.25, para -0.65.
                match d {
                    1 => -0.75,
                    2 => -0.25,
                    _ => -0.65,
                }
            } else if el == "O"
                && env.edges[sub].iter().any(|e2| {
                    e2.to != j
                        && env.atoms[e2.to].element == "C"
                        && env.edges[e2.to]
                            .iter()
                            .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                })
            {
                match d {
                    1 => -0.25,
                    2 => 0.03,
                    _ => -0.13,
                }
            } else if el == "O" && ej.mark.is_empty() {
                match d {
                    1 => -0.48,
                    2 => -0.09,
                    _ => -0.44,
                }
            } else if el == "Br" {
                match d {
                    1 => 0.18,
                    2 => -0.08,
                    _ => -0.04,
                }
            } else if el == "Cl" {
                match d {
                    1 => 0.03,
                    2 => -0.02,
                    _ => -0.09,
                }
            } else if el == "F" {
                match d {
                    1 => -0.29,
                    2 => -0.02,
                    _ => -0.23,
                }
            } else if el == "C" {
                let is_co = env.edges[sub]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O");
                let is_amide = is_co
                    && env.edges[sub]
                        .iter()
                        .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "N");
                let is_acid = is_co
                    && env.edges[sub]
                        .iter()
                        .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "O");
                let is_ald = is_co && env.atoms[sub].h_count >= 1;
                let is_cf3 = env.edges[sub]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "F")
                    .count()
                    >= 3;
                let has_beta_co = !is_co
                    && env.edges[sub].iter().any(|e2| {
                        e2.to != j
                            && env.edges[e2.to]
                                .iter()
                                .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                    });
                if is_amide {
                    // Pretsch Table H-12 -CONH2/-CONHR (nicotinamide ~0.55 ortho).
                    match d {
                        1 => 0.55,
                        2 => 0.15,
                        _ => 0.25,
                    }
                } else if is_acid {
                    match d {
                        1 => 0.80,
                        2 => 0.16,
                        _ => 0.25,
                    }
                } else if is_ald {
                    match d {
                        1 => 0.56,
                        2 => 0.22,
                        _ => 0.29,
                    }
                } else if is_co {
                    match d {
                        1 => 0.62,
                        2 => 0.14,
                        _ => 0.21,
                    }
                } else if is_cf3 {
                    // Pretsch Table H-12 -CF3.
                    match d {
                        1 => 0.32,
                        2 => 0.14,
                        _ => 0.20,
                    }
                } else if has_beta_co {
                    match d {
                        1 => 0.00,
                        2 => -0.04,
                        _ => -0.10,
                    }
                } else {
                    match d {
                        1 => -0.15,
                        2 => -0.08,
                        _ => -0.16,
                    }
                }
            } else {
                0.0
            };
            shift += delta;
        }
    }
    shift
}

/// Strictly Kekulé- and atom-order-invariant aromatic/heteroaromatic 13C estimator.
fn estimate_aromatic_c13(env: &TopologicalEnv, idx: usize) -> f64 {
    let n = env.atoms.len();
    let dist = same_ring_arom_distances(env, idx, 3);
    let nbs = &env.edges[idx];

    let in_5 = in_small_ring(env, idx, 5);
    let in_6 = in_small_ring(env, idx, 6);

    // Check aromatic ring heteroatom counts strictly within the same aromatic ring(s).
    let mut adj_arom_n = 0usize;
    let mut adj_arom_o = 0usize;
    let mut adj_arom_s = 0usize;
    let mut beta_arom_n = 0usize;
    let mut gamma_arom_n = 0usize;
    let mut adj_arom_b = 0usize;
    let mut has_exo_o_dbl = false;
    let mut has_exo_oh = false;
    let mut has_exo_or = false;
    let mut has_exo_nh = false;
    let mut has_exo_nco = false;
    let mut has_exo_oxime = false;
    let mut has_exo_cf3 = false;
    let mut has_exo_co = false;
    let mut has_exo_ester = false;
    let mut has_exo_cl = false;
    let mut has_exo_br = false;
    let mut has_exo_i = false;
    let mut has_exo_f = false;
    let mut has_exo_no2_exo = false;
    let mut has_exo_alkyl = false;

    for e in nbs {
        let nb = &env.atoms[e.to];
        if env.aromatic[e.to] {
            match nb.element.as_str() {
                "N" => adj_arom_n += 1,
                "O" => adj_arom_o += 1,
                "S" => adj_arom_s += 1,
                "B" => adj_arom_b += 1,
                _ => {}
            }
        } else {
            match nb.element.as_str() {
                "O" if e.mark == "=" => has_exo_o_dbl = true,
                "O" if env.edges[e.to].len() == 1 => has_exo_oh = true,
                "O" => has_exo_or = true,
                "N" if env.edges[e.to]
                    .iter()
                    .filter(|e2| env.atoms[e2.to].element == "O")
                    .count()
                    >= 2 =>
                {
                    has_exo_no2_exo = true;
                }
                "N" if env.edges[e.to]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C") =>
                {
                    has_exo_nco = true;
                }
                "N" => has_exo_nh = true,
                "Cl" => has_exo_cl = true,
                "Br" => has_exo_br = true,
                "I" => has_exo_i = true,
                "F" => has_exo_f = true,
                "C" => {
                    let f_cnt = env.edges[e.to]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "F")
                        .count();
                    let is_co = env.edges[e.to]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O");
                    let is_est = is_co
                        && env.edges[e.to]
                            .iter()
                            .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "O");
                    let is_ox = env.edges[e.to]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "N");
                    if f_cnt >= 3 {
                        has_exo_cf3 = true;
                    } else if is_est {
                        has_exo_ester = true;
                    } else if is_co {
                        has_exo_co = true;
                    } else if is_ox {
                        has_exo_oxime = true;
                    } else {
                        has_exo_alkyl = true;
                    }
                }
                _ => {}
            }
        }
    }

    for (j, &d) in dist.iter().enumerate().take(n) {
        if j == idx || !env.aromatic[j] || env.atoms[j].element != "N" {
            continue;
        }
        match d {
            2 => beta_arom_n += 1,
            3 => gamma_arom_n += 1,
            _ => {}
        }
    }

    // Fused aromatic 6+5/6+6 ring systems (xanthine/purine, indole, naphthalene, quinoline).
    // Checked BEFORE monocyclic 5-ring rules so caffeine C8 and indole C2/C3 match properly.
    {
        let arom_ns: Vec<usize> = (0..n)
            .filter(|&u| env.aromatic[u] && env.atoms[u].element == "N")
            .collect();
        let arom_cs: Vec<usize> = (0..n)
            .filter(|&u| env.aromatic[u] && env.atoms[u].element == "C")
            .collect();
        let is_bh =
            |u: usize| -> bool { env.edges[u].iter().filter(|e| env.aromatic[e.to]).count() >= 3 };
        let bhs: Vec<usize> = (0..n).filter(|&u| env.aromatic[u] && is_bh(u)).collect();
        // Xanthine/purine (caffeine: 5 arom C, 4 arom N, 2 exocyclic C=O).
        if arom_ns.len() == 4 && arom_cs.len() == 5 && bhs.len() == 2 {
            if has_exo_o_dbl {
                let adj_bh = env.edges[idx]
                    .iter()
                    .any(|e| env.aromatic[e.to] && is_bh(e.to));
                return if adj_bh { 155.4 } else { 151.7 }; // C6 / C2
            }
            if is_bh(idx) {
                let adj_n_cnt = env.edges[idx]
                    .iter()
                    .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "N")
                    .count();
                return if adj_n_cnt >= 2 { 148.8 } else { 107.7 }; // C4 / C5
            }
            return 141.5; // C8
        }
        // Indole (8 arom C, 1 arom N, fused 6+5).
        if arom_ns.len() == 1 && arom_cs.len() == 8 && bhs.len() == 2 {
            let n_idx = arom_ns[0];
            let d_n = heavy_ring_distances(env, n_idx, 5)[idx];
            if in_5 && !in_6 {
                return if d_n == 1 { 124.2 } else { 102.6 }; // C2 / C3
            }
            if is_bh(idx) {
                return if d_n == 1 { 135.8 } else { 127.9 }; // C7a / C3a
            }
            let adj_bh = env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && is_bh(e.to));
            if adj_bh {
                return if d_n == 2 { 111.1 } else { 120.8 }; // C7 / C4
            }
            return if d_n == 3 { 122.0 } else { 119.9 }; // C6 / C5
        }
        // Naphthalene (10 arom C, 0 arom N, fused 6+6): set base and fall through to apply substituents!
        let naph_base = if arom_ns.is_empty() && arom_cs.len() == 10 && bhs.len() == 2 {
            let b = if is_bh(idx) {
                133.5
            } else if env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && is_bh(e.to))
            {
                127.9
            } else {
                125.9
            };
            Some(b)
        } else {
            None
        };
        if let Some(base) = naph_base {
            let mut s = base;
            if has_exo_oh {
                s += 26.9;
            } else if has_exo_or {
                s += 31.4;
            } else if has_exo_nh {
                s += 18.0;
            } else if has_exo_ester {
                s += 2.1;
            } else if has_exo_co {
                s += 9.1;
            } else if has_exo_cl {
                s += 6.2;
            } else if has_exo_br {
                s -= 5.5;
            } else if has_exo_f {
                s += 34.8;
            } else if has_exo_alkyl {
                s += 9.3;
            }
            for (j, &d) in dist.iter().enumerate().take(n) {
                if j == idx || !env.aromatic[j] || !(1..=3).contains(&d) {
                    continue;
                }
                for ej in &env.edges[j] {
                    if env.aromatic[ej.to] {
                        continue;
                    }
                    let el = env.atoms[ej.to].element.as_str();
                    if el == "O" && ej.mark.is_empty() && env.edges[ej.to].len() == 1 {
                        s += match d {
                            1 => -12.7,
                            2 => 1.4,
                            _ => -7.3,
                        };
                    } else if el == "N"
                        && ej.mark.is_empty()
                        && env.edges[ej.to]
                            .iter()
                            .filter(|e2| env.atoms[e2.to].element == "O")
                            .count()
                            < 2
                    {
                        s += match d {
                            1 => -13.3,
                            2 => 0.9,
                            _ => -9.8,
                        };
                    }
                }
            }
            return s;
        }
        // Quinoline (9 arom C, 1 arom N, fused 6+6) — apply exocyclic substituents (e.g. 8-hydroxyquinoline).
        if arom_ns.len() == 1 && arom_cs.len() == 9 && bhs.len() == 2 {
            let n_idx = arom_ns[0];
            let d_n = heavy_ring_distances(env, n_idx, 6)[idx];
            let bh_near_n = bhs
                .iter()
                .copied()
                .find(|&b| heavy_ring_distances(env, n_idx, 2)[b] == 1);
            let adj_c8a = bh_near_n.is_some_and(|b| env.edges[idx].iter().any(|e| e.to == b));
            let mut s = if is_bh(idx) {
                if d_n == 1 {
                    148.3
                } else {
                    128.3
                } // C8a / C4a
            } else if d_n == 1 {
                150.4 // C2
            } else if d_n == 2 && adj_c8a {
                129.4 // C8
            } else if d_n == 2 {
                121.1 // C3
            } else if env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && is_bh(e.to))
            {
                let on_n_ring = env.edges[idx].iter().any(|e| {
                    env.aromatic[e.to]
                        && !is_bh(e.to)
                        && heavy_ring_distances(env, n_idx, 3)[e.to] == 2
                });
                if on_n_ring {
                    136.1
                } else {
                    127.8
                } // C4 / C5
            } else if d_n == 3 {
                129.5 // C7
            } else {
                126.5 // C6
            };
            if has_exo_oh {
                s += 24.5; // 8-hydroxyquinoline C8 -> 153.9
            } else if has_exo_or {
                s += 28.0;
            } else if has_exo_nh {
                s += 18.0;
            } else if has_exo_cl {
                s += 6.2;
            } else if has_exo_br {
                s -= 5.5;
            } else if has_exo_alkyl {
                s += 9.3;
            }
            for (j, &d) in dist.iter().enumerate().take(n) {
                if j == idx || !env.aromatic[j] || !(1..=3).contains(&d) {
                    continue;
                }
                for ej in &env.edges[j] {
                    if !env.aromatic[ej.to]
                        && env.atoms[ej.to].element == "O"
                        && ej.mark.is_empty()
                        && env.edges[ej.to].len() == 1
                    {
                        s += match d {
                            1 => -12.7,
                            2 => 1.4,
                            _ => -7.3,
                        };
                    }
                }
            }
            return s;
        }
        // Carbazole (12 arom C, 1 arom N, 4 bridgeheads).
        if arom_ns.len() == 1 && arom_cs.len() == 12 && bhs.len() == 4 {
            let n_idx = arom_ns[0];
            let d_n = heavy_ring_distances(env, n_idx, 5)[idx];
            if is_bh(idx) {
                return if d_n == 1 { 139.5 } else { 123.3 }; // C8a/9a vs C4a/4b
            }
            return match d_n {
                2 => {
                    let adj_bh_n = env.edges[idx].iter().any(|e| {
                        env.aromatic[e.to]
                            && is_bh(e.to)
                            && heavy_ring_distances(env, n_idx, 2)[e.to] == 1
                    });
                    if adj_bh_n {
                        110.6
                    } else {
                        120.3
                    } // C1/8 vs C4/5
                }
                3 => {
                    let adj_c1 = env.edges[idx].iter().any(|e| {
                        env.aromatic[e.to]
                            && !is_bh(e.to)
                            && heavy_ring_distances(env, n_idx, 3)[e.to] == 2
                            && env.edges[e.to].iter().any(|e2| {
                                is_bh(e2.to) && heavy_ring_distances(env, n_idx, 2)[e2.to] == 1
                            })
                    });
                    if adj_c1 {
                        125.8
                    } else {
                        119.4
                    } // C2/7 vs C3/6
                }
                _ => 120.3,
            };
        }
        // Quinoxaline (8 arom C, 2 arom N, 2 bridgeheads, d_nn == 3).
        if arom_ns.len() == 2 && arom_cs.len() == 8 && bhs.len() == 2 {
            let d_nn_q = heavy_ring_distances(env, arom_ns[0], 4)[arom_ns[1]];
            if d_nn_q == 3 {
                if is_bh(idx) {
                    return 143.0; // C4a/8a
                }
                return if adj_arom_n >= 1 { 145.0 } else { 129.6 }; // C2/3 vs C5-8
            }
        }
        // 1H-Benzimidazole (7 arom C, 2 arom N, 2 bridgeheads).
        if arom_ns.len() == 2 && arom_cs.len() == 7 && bhs.len() == 2 {
            if is_bh(idx) {
                return 138.0; // C3a/C7a
            }
            if in_5 && !in_6 {
                return 141.5; // C2
            }
            let adj_bh = env.edges[idx]
                .iter()
                .any(|e| env.aromatic[e.to] && is_bh(e.to));
            return if adj_bh { 115.5 } else { 122.5 }; // C4/7 vs C5/6
        }
    }

    // 5-membered heteroaromatic rings (oxazole, thiazole, triazole, imidazole, pyrazole, furan, thiophene, selenophene, pyrrole).
    if in_5 && !in_6 {
        let mut r_n = 0usize;
        let mut r_o = 0usize;
        let mut r_s = 0usize;
        let mut r_se = 0usize;
        for (u, &du) in dist.iter().enumerate().take(n) {
            if du <= 2 && env.aromatic[u] {
                match env.atoms[u].element.as_str() {
                    "N" => r_n += 1,
                    "O" => r_o += 1,
                    "S" => r_s += 1,
                    "Se" => r_se += 1,
                    _ => {}
                }
            }
        }
        let adj_arom_se = nbs
            .iter()
            .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "Se")
            .count();
        let mut base = if r_n >= 3 {
            146.0 // triazole
        } else if r_n == 1 && r_o == 1 {
            if adj_arom_n >= 1 && adj_arom_o >= 1 {
                150.6 // oxazole C2
            } else if adj_arom_o >= 1 {
                138.1 // oxazole C5
            } else {
                125.4 // oxazole C4
            }
        } else if r_n == 1 && r_s == 1 {
            if adj_arom_n >= 1 && adj_arom_s >= 1 {
                153.4 // thiazole C2
            } else if adj_arom_s >= 1 {
                118.5 // thiazole C5
            } else {
                143.1 // thiazole C4
            }
        } else if r_n == 2 {
            // Distinguish pyrazole (1,2-diazole, direct N-N bond) from imidazole (1,3-diazole).
            let _ = beta_arom_n;
            let ring_ns: Vec<usize> = (0..n)
                .filter(|&u| dist[u] <= 2 && env.aromatic[u] && env.atoms[u].element == "N")
                .collect();
            let has_nn_bond = ring_ns.len() == 2
                && env.edges[ring_ns[0]]
                    .iter()
                    .any(|e| e.to == ring_ns[1] && e.mark == "*");
            if has_nn_bond {
                if adj_arom_n >= 1 {
                    134.0 // pyrazole C3/5
                } else {
                    105.0 // pyrazole C4
                }
            } else if adj_arom_n == 2 {
                135.4 // imidazole C2
            } else {
                122.0 // imidazole C4/5 (alkyl-substituted C4 gets +12.0 -> 134.0)
            }
        } else if r_se == 1 {
            if adj_arom_se >= 1 {
                130.5 // selenophene C2/5
            } else {
                128.8 // selenophene C3/4
            }
        } else if r_o == 1 {
            if adj_arom_o >= 1 {
                142.8 // furan C2/5
            } else {
                109.6 // furan C3/4
            }
        } else if r_s == 1 {
            if adj_arom_s >= 1 {
                125.2 // thiophene C2/5
            } else {
                127.0 // thiophene C3/4
            }
        } else if adj_arom_n >= 1 {
            118.5 // pyrrole C2/5
        } else {
            107.5 // pyrrole C3/4
        };
        if has_exo_oh {
            base += 20.0;
        } else if has_exo_or {
            base += 22.0;
        } else if has_exo_no2_exo {
            base += 9.5;
        } else if has_exo_oxime {
            base += 8.0;
        } else if has_exo_co || has_exo_ester {
            base += 10.2; // furfural C2 ~153.0
        } else if has_exo_cl {
            base += 5.0;
        } else if has_exo_br {
            base -= 5.0;
        } else if has_exo_i {
            base -= 34.1;
        } else if has_exo_alkyl {
            base += 12.0; // histidine C4 / alkylated 5-ring heteroaromatic
        }
        return base;
    }

    // Diazine distance between the two aromatic ring nitrogens (1=pyridazine, 2=pyrimidine, 3=pyrazine).
    let arom_ns: Vec<usize> = (0..n)
        .filter(|&u| env.aromatic[u] && env.atoms[u].element == "N" && dist[u] <= 3)
        .collect();
    let d_nn = if arom_ns.len() == 2 {
        Some(same_ring_arom_distances(env, arom_ns[0], 4)[arom_ns[1]])
    } else {
        None
    };

    // Benzothiazole fused 6+5 ring system.
    let in_benzothiazole = in_6 && (0..n).any(|u| env.aromatic[u] && env.atoms[u].element == "S");
    if in_benzothiazole && in_5 {
        if adj_arom_n >= 1 {
            return 153.2;
        }
        if adj_arom_s >= 1 {
            return 133.7;
        }
    }

    // Benzimidazole fused 6+5 bridgehead carbons (C3a/C7a ~138.0).
    let is_bh_c13 = env.edges[idx].iter().filter(|e| env.aromatic[e.to]).count() >= 3;
    if in_6 && in_5 && is_bh_c13 && !in_benzothiazole {
        let ring_ns = (0..n)
            .filter(|&u| env.aromatic[u] && env.atoms[u].element == "N")
            .count();
        if ring_ns == 2 {
            return 138.0;
        }
    }

    // Aromatic pyrone / chromone / coumarin 6-ring systems (Kekulé- and atom-order-invariant).
    if in_6 {
        let arom_os: Vec<usize> = (0..n)
            .filter(|&u| env.aromatic[u] && env.atoms[u].element == "O")
            .collect();
        let arom_cos: Vec<usize> = (0..n)
            .filter(|&u| {
                env.aromatic[u]
                    && env.atoms[u].element == "C"
                    && env.edges[u].iter().any(|e| {
                        !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark == "="
                    })
            })
            .collect();
        if let (Some(&o_idx), Some(&co_idx)) = (arom_os.first(), arom_cos.first()) {
            let d_o_co = heavy_ring_distances(env, o_idx, 4)[co_idx];
            if d_o_co == 3 && arom_os.len() == 1 && arom_cos.len() == 1 {
                // 4-pyrone class: C4=179.5, C2/C6=155.8, C3/C5=118.0
                if idx == co_idx {
                    return 179.5;
                }
                if adj_arom_o >= 1 {
                    return 155.8;
                }
                return 118.0;
            }
            if d_o_co == 1 && arom_os.len() == 1 && arom_cos.len() == 1 {
                // 2-pyrone / coumarin class
                if idx == co_idx {
                    return 160.8;
                }
                let is_bridgehead = |u: usize| -> bool {
                    env.edges[u].iter().filter(|e| env.aromatic[e.to]).count() >= 3
                };
                let d_to_co = heavy_ring_distances(env, co_idx, 5)[idx];
                let d_to_o = heavy_ring_distances(env, o_idx, 5)[idx];
                if is_bridgehead(idx) {
                    return if adj_arom_o >= 1 { 154.0 } else { 118.8 };
                }
                if d_to_co == 1 && d_to_o == 2 {
                    return 116.6; // C3
                }
                if d_to_co == 2 && d_to_o == 3 {
                    return 143.5; // C4
                }
                // Fused benzene ring carbons (distinguished by bridgehead adjacency and d_to_o).
                if d_to_o == 2 {
                    return 116.8; // C8 (ortho to O-bridgehead C8a)
                }
                let adj_c4a = env.edges[idx]
                    .iter()
                    .any(|e| env.aromatic[e.to] && is_bridgehead(e.to));
                if adj_c4a {
                    return 127.9; // C5 (ortho to C4a)
                }
                if d_to_o == 3 {
                    return 131.8; // C7 (meta to C8a, para to C4a)
                }
                return 124.4; // C6 (para to C8a, meta to C4a)
            }
        }
    }

    // Coumarin fused benzene + 2-pyrone ring bridgeheads (non-aromatic pyrone fallback).
    let on_non_arom_ester_o = env.edges[idx].iter().any(|e| {
        !env.aromatic[e.to]
            && env.atoms[e.to].element == "O"
            && e.mark.is_empty()
            && env.edges[e.to].len() == 2
            && in_small_ring(env, e.to, 6)
            && env.edges[e.to].iter().any(|e2| {
                env.edges[e2.to]
                    .iter()
                    .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
            })
    });
    let on_non_arom_enone_c = env.edges[idx].iter().any(|e| {
        !env.aromatic[e.to]
            && env.atoms[e.to].element == "C"
            && env.edges[e.to]
                .iter()
                .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C")
            && in_small_ring(env, e.to, 6)
    });
    if on_non_arom_ester_o && in_small_ring(env, idx, 6) {
        return 154.0;
    }
    if on_non_arom_enone_c {
        return 118.8;
    }

    // Base 6-ring aromatic shift with strictly Kekulé-invariant ring-heteroatom increments.
    let mut shift = if has_exo_o_dbl {
        if adj_arom_o == 0 && adj_arom_n == 0 {
            179.5
        } else {
            160.8
        }
    } else if adj_arom_b > 0 {
        134.0
    } else if in_benzothiazole {
        if beta_arom_n >= 1
            || env.edges[idx].iter().any(|e| {
                env.aromatic[e.to]
                    && env.edges[e.to]
                        .iter()
                        .any(|e2| env.atoms[e2.to].element == "S")
            })
        {
            122.4
        } else {
            125.5
        }
    } else if d_nn == Some(1) {
        if adj_arom_n >= 1 {
            152.3
        } else {
            127.6
        }
    } else if d_nn == Some(2) {
        if adj_arom_n == 2 {
            159.0
        } else if adj_arom_n == 1 {
            156.9
        } else {
            121.9
        }
    } else if d_nn == Some(3) {
        145.1
    } else if adj_arom_n == 1 && adj_arom_s == 1 {
        153.4
    } else if adj_arom_n == 1 {
        149.9
    } else if beta_arom_n == 1 {
        124.2
    } else if gamma_arom_n == 1 {
        135.9
    } else {
        128.5
    };

    // Ipso substituent increment (Pretsch Table C-26).
    let has_exo_no2 = nbs.iter().any(|e| {
        !env.aromatic[e.to]
            && env.atoms[e.to].element == "N"
            && env.edges[e.to]
                .iter()
                .filter(|e2| env.atoms[e2.to].element == "O")
                .count()
                >= 2
    });
    let has_exo_oac = nbs.iter().any(|e| {
        !env.aromatic[e.to]
            && env.atoms[e.to].element == "O"
            && env.edges[e.to].iter().any(|e2| {
                e2.to != idx
                    && env.atoms[e2.to].element == "C"
                    && env.edges[e2.to]
                        .iter()
                        .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
            })
    });
    if has_exo_oh {
        shift += 26.9;
    } else if has_exo_oac {
        shift += 22.8;
    } else if has_exo_or {
        shift += if adj_arom_n >= 1 { 14.1 } else { 31.4 };
    } else if has_exo_no2 {
        shift += 19.9;
    } else if has_exo_nco {
        shift += 5.0;
    } else if has_exo_nh {
        // Distinguish anilide -NH-C(=O)R (Pretsch Table C-26 ipso +9.7) from free aniline (+18.0).
        let is_anilide = nbs.iter().any(|e| {
            !env.aromatic[e.to]
                && env.atoms[e.to].element == "N"
                && env.edges[e.to].iter().any(|e2| {
                    e2.to != idx
                        && env.atoms[e2.to].element == "C"
                        && env.edges[e2.to]
                            .iter()
                            .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                })
        });
        shift += if is_anilide { 9.7 } else { 18.0 };
    } else if has_exo_ester {
        shift += 2.1;
    } else if has_exo_co {
        let is_amide_co = nbs.iter().any(|e| {
            !env.aromatic[e.to]
                && env.atoms[e.to].element == "C"
                && env.edges[e.to]
                    .iter()
                    .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O")
                && env.edges[e.to]
                    .iter()
                    .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "N")
        });
        shift += if is_amide_co { 5.0 } else { 9.1 };
    } else if nbs.iter().any(|e| {
        !env.aromatic[e.to]
            && env.atoms[e.to].element == "S"
            && env.edges[e.to]
                .iter()
                .filter(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
                .count()
                >= 2
    }) {
        shift += 14.5; // Pretsch Table C-26 -SO2Cl/-SO2R/-SO3H/-SO2NH2 ipso
    } else if has_exo_oxime {
        shift += 8.1;
    } else if has_exo_cf3 {
        shift += 2.6;
    } else if has_exo_cl {
        shift += 6.2;
    } else if has_exo_br {
        shift -= 5.5;
    } else if has_exo_i {
        shift -= 34.1; // Pretsch Table C-26 iodobenzene ipso (94.4 ppm)
    } else if has_exo_f {
        shift += 34.8;
    } else if has_exo_alkyl {
        // Pretsch Table C-26 alkyl ipso: methyl +9.3, higher primary +13.5, α-CO-alkyl +11.0,
        // biaryl heteroaryl C on pyridine C2 (+6.5).
        let alpha_c_nb = nbs
            .iter()
            .find(|e| !env.aromatic[e.to] && env.atoms[e.to].element == "C")
            .map(|e| e.to);
        let inc = if let Some(cu) = alpha_c_nb {
            let has_beta_co = env.edges[cu].iter().any(|e2| {
                e2.to != idx
                    && env.edges[e2.to]
                        .iter()
                        .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
            });
            if has_beta_co {
                11.0
            } else if env.atoms[cu].h_count == 3 {
                9.3
            } else {
                13.5
            }
        } else {
            9.3
        };
        shift += inc;
    }
    // Biaryl heteroaryl carbon attached to pyridine C2 (e.g., terpyridine C2/C6 ~156.4),
    // and Pretsch Table C-26 aryl ipso (+12.6) on benzene-to-benzene C-C bridges (biphenyl/fluorene/biphenylene).
    let has_biaryl_bridge = nbs
        .iter()
        .any(|e| env.aromatic[e.to] && e.mark.is_empty() && env.atoms[e.to].element == "C");
    if has_biaryl_bridge {
        if adj_arom_n >= 1 {
            shift += 6.5;
        } else {
            shift += 12.6;
        }
    } else if in_6
        && in_small_ring(env, idx, 4)
        && nbs
            .iter()
            .filter(|e| env.aromatic[e.to] && env.atoms[e.to].element == "C")
            .count()
            >= 3
    {
        shift += 12.6 + 10.0; // biphenylene 4-ring strained bridgehead (~151.1)
    }
    if has_biaryl_bridge && in_small_ring(env, idx, 4) && adj_arom_n == 0 {
        shift += 10.0; // biphenylene 4-ring strain
    }

    // Ortho/meta/para contributions from non-ring substituents (d=1 ortho, d=2 meta, d=3 para).
    if env.atoms[idx].element == "C" && !has_exo_nco {
        for (j, &d) in dist.iter().enumerate().take(n) {
            if j == idx || !env.aromatic[j] {
                continue;
            }
            if !(1..=3).contains(&d) {
                continue;
            }
            for ej in &env.edges[j] {
                if env.aromatic[ej.to] {
                    // Pretsch Table C-26 aryl ortho/meta/para across non-fused aromatic-aromatic C-C bridge.
                    if ej.mark.is_empty() && env.atoms[ej.to].element == "C" && adj_arom_n == 0 {
                        shift += match d {
                            1 => -1.1,
                            2 => 0.4,
                            _ => -1.1,
                        };
                    }
                    continue;
                }
                let el = env.atoms[ej.to].element.as_str();
                let delta = if el == "O" && ej.mark.is_empty() && env.edges[ej.to].len() == 1 {
                    match d {
                        1 => -12.7,
                        2 => 1.4,
                        _ => -7.3,
                    }
                } else if el == "N"
                    && ej.mark.is_empty()
                    && env.edges[ej.to]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "O")
                        .count()
                        < 2
                    && !env.edges[ej.to]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C")
                {
                    let is_anilide = env.edges[ej.to].iter().any(|e2| {
                        e2.to != j
                            && env.atoms[e2.to].element == "C"
                            && env.edges[e2.to]
                                .iter()
                                .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                    });
                    if is_anilide {
                        // Pretsch Table C-26 anilide -NHCOR (acetanilide).
                        match d {
                            1 => -8.6,
                            2 => 0.6,
                            _ => -4.3,
                        }
                    } else {
                        // Pretsch Table C-26 aniline -NH2/-NR2: ortho -13.3, meta +0.9, para -9.8.
                        match d {
                            1 => -13.3,
                            2 => 0.9,
                            _ => -9.8,
                        }
                    }
                } else if el == "O"
                    && ej.mark.is_empty()
                    && env.edges[ej.to].iter().any(|e2| {
                        e2.to != j
                            && env.atoms[e2.to].element == "C"
                            && env.edges[e2.to]
                                .iter()
                                .any(|e3| e3.mark == "=" && env.atoms[e3.to].element == "O")
                    })
                {
                    match d {
                        1 => -6.9,
                        2 => 0.9,
                        _ => -2.6,
                    }
                } else if el == "O" && ej.mark.is_empty() {
                    match d {
                        1 => -14.4,
                        2 => 1.0,
                        _ => -7.7,
                    }
                } else if el == "N"
                    && env.edges[ej.to]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "O")
                        .count()
                        >= 2
                {
                    match d {
                        1 => -4.9,
                        2 => 0.9,
                        _ => 6.1,
                    }
                } else if el == "N"
                    && env.edges[ej.to]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "C")
                {
                    match d {
                        1 => -3.7,
                        2 => 1.1,
                        _ => -2.9,
                    }
                } else if el == "Br" {
                    match d {
                        1 => 3.4,
                        2 => 1.7,
                        _ => -1.6,
                    }
                } else if el == "I" {
                    // Pretsch Table C-26 iodobenzene ortho +9.9, meta +2.6, para -0.4.
                    match d {
                        1 => 9.9,
                        2 => 2.6,
                        _ => -0.4,
                    }
                } else if el == "Cl" {
                    match d {
                        1 => 0.4,
                        2 => 1.3,
                        _ => -1.9,
                    }
                } else if el == "S"
                    && env.edges[ej.to]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
                        .count()
                        >= 2
                {
                    // Pretsch Table C-26 -SO2Cl/-SO2R/-SO3H/-SO2NH2.
                    match d {
                        1 => -1.0,
                        2 => 0.6,
                        _ => 5.0,
                    }
                } else if el == "C"
                    && env.edges[ej.to]
                        .iter()
                        .any(|e2| e2.mark == "=" && env.atoms[e2.to].element == "O")
                {
                    let is_amide_co = env.edges[ej.to]
                        .iter()
                        .any(|e2| e2.mark.is_empty() && env.atoms[e2.to].element == "N");
                    if is_amide_co {
                        // Pretsch Table C-26 -CONH2/-CONHR/-CONR2.
                        match d {
                            1 => -1.0,
                            2 => 0.0,
                            _ => 3.0,
                        }
                    } else if env.atoms[ej.to].h_count >= 1 {
                        // Pretsch Table C-26 -CHO: ortho +1.2, meta +0.6, para +5.8.
                        match d {
                            1 => 1.2,
                            2 => 0.6,
                            _ => 5.8,
                        }
                    } else {
                        match d {
                            1 => 1.1,
                            2 => 0.1,
                            _ => 4.2,
                        }
                    }
                } else if el == "C"
                    && env.edges[ej.to]
                        .iter()
                        .filter(|e2| env.atoms[e2.to].element == "F")
                        .count()
                        >= 3
                {
                    match d {
                        1 => -3.3,
                        2 => 0.3,
                        _ => 3.2,
                    }
                } else if el == "C" {
                    match d {
                        1 => 0.7,
                        2 => -0.1,
                        _ => -1.8,
                    }
                } else {
                    0.0
                };
                shift += delta;
            }
        }
        // Pyridine C6 meta-OMe correction (149.9 + 1.0 - 4.2 = 146.7).
        if adj_arom_n == 1
            && (0..n).any(|u| {
                env.aromatic[u]
                    && u != idx
                    && env.edges[u].iter().any(|e| {
                        !env.aromatic[e.to] && env.atoms[e.to].element == "O" && e.mark.is_empty()
                    })
            })
        {
            shift -= 4.2;
        }
    }

    shift
}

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
            Self::C13Sp3 | Self::H1Sp3CH => 246,
            Self::C13Aromatic | Self::H1AromaticCH => 226,
            Self::C13Alkene | Self::H1AlkeneCH => 128,
            Self::C13CarbonylImine => 96,
            Self::C13Sp | Self::H1AldehydeAlkyneCH => 64,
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
    // Skip metal-coordinated or η-hapto carbons (fall back to existing rules).
    if env.eta_metal[idx].is_some() || nbs.iter().any(|e| is_metal_like(&env.atoms[e.to].element)) {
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
            if o_cnt >= 2 {
                Some(8) // NO2
            } else if a.formal_charge > 0 {
                Some(9) // N+
            } else if nbs.iter().any(|e| e.to != j && env.aromatic[e.to]) {
                Some(7) // N_arom_exo
            } else if nbs.iter().any(|e| {
                e.to != j && (env_is_carbonyl_c(env, e.to) || env_is_thiocarbonyl_c(env, e.to))
            }) {
                Some(6) // NHCOR
            } else if a.h_count >= 1 {
                Some(4) // NH2/NH
            } else {
                Some(5) // NR2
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
                        x[38 + sc * 4 + d] += 1.0;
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
            let partner_edge = nbs.iter().find(|e| {
                (e.mark == "=" || (!env.aromatic[idx] && e.mark == "*"))
                    && env.atoms[e.to].element == "C"
            });
            let mut is_antiarom_star = false;
            if let Some(pe) = partner_edge {
                let p = pe.to;
                if pe.mark == "*" {
                    is_antiarom_star = true;
                }
                let dbl_bi = pe.bond_idx;
                let fb = &env.bonds[dbl_bi];
                let ez_state: i8 = match fb.stereo {
                    BondStereoTag::Trans => 1, // E
                    BondStereoTag::Cis => -1,  // Z
                    _ => {
                        let dir_sign = |center: usize, other: usize| -> Option<i8> {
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
                                return Some(if eb.a == center { raw } else { -raw });
                            }
                            None
                        };
                        match (dir_sign(idx, p), dir_sign(p, idx)) {
                            (Some(su), Some(sv)) if su == sv => -1, // Z
                            (Some(su), Some(sv)) if su != sv => 1,  // E
                            _ => 0,
                        }
                    }
                };
                if ez_state == 1 {
                    x[9] = 1.0;
                } else if ez_state == -1 {
                    x[10] = 1.0;
                } else {
                    x[11] = 1.0;
                }
                let mut n_alpha_alkyl = 0usize;
                let mut n_alpha_co = 0usize;
                let mut n_beta_co = 0usize;
                let mut has_conj = false;
                let mut has_allenic = false;
                let mut has_enol_enamine = false;
                for e in nbs {
                    if e.to == p {
                        continue;
                    }
                    if e.mark == "=" && env.atoms[e.to].element == "C" {
                        has_allenic = true;
                    }
                    if env_is_carbonyl_c(env, e.to) {
                        n_alpha_co += 1;
                    }
                    if env.edges[e.to]
                        .iter()
                        .any(|e2| e2.to != idx && e2.mark == "=" && env.atoms[e2.to].element == "C")
                    {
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
                        x[18 + sc] += 1.0; // geminal
                    }
                }
                let p_subs: Vec<usize> = env.edges[p]
                    .iter()
                    .filter(|e| e.to != idx)
                    .map(|e| e.to)
                    .collect();
                for &ps in &p_subs {
                    if env_is_carbonyl_c(env, ps) {
                        n_beta_co += 1;
                    }
                    if let Some(sc) = alkene_sub_class(env, ps) {
                        if p_subs.len() == 1 {
                            match ez_state {
                                1 => x[18 + 26 + sc] += 1.0,  // E => H is cis to sub
                                -1 => x[18 + 52 + sc] += 1.0, // Z => H is trans to sub
                                _ => x[18 + 78 + sc] += 1.0,  // unknown
                            }
                        } else {
                            x[18 + 78 + sc] += 1.0; // gem-disub partner avg
                        }
                    }
                }
                x[12] = if has_conj { 1.0 } else { 0.0 };
                x[13] = if has_allenic { 1.0 } else { 0.0 };
                x[14] = if n_alpha_co >= 1 { 1.0 } else { 0.0 };
                x[15] = if n_beta_co >= 1 { 1.0 } else { 0.0 };
                x[16] = if n_alpha_co >= 1 && n_beta_co >= 1 {
                    1.0
                } else {
                    0.0
                };
                x[17] = if has_enol_enamine { 1.0 } else { 0.0 };
                x[122] = if n_alpha_alkyl >= 2 { 1.0 } else { 0.0 };
                x[123] = if n_alpha_co >= 1 && n_beta_co >= 1 {
                    1.0
                } else {
                    0.0
                };
                x[124] = if is_antiarom_star { 1.0 } else { 0.0 };
                x[125] = if r_sizes[3] && n_beta_co >= 1 && n_alpha_alkyl >= 1 {
                    1.0
                } else {
                    0.0
                };
                x[126] = if r_sizes[3] && n_alpha_co >= 1 && n_beta_co >= 1 {
                    1.0
                } else {
                    0.0
                };
                x[127] = if r_sizes[3]
                    && (n_alpha_co >= 1 || n_beta_co >= 1)
                    && nbs
                        .iter()
                        .chain(env.edges[p].iter())
                        .any(|e| env.atoms[e.to].element == "O" && e.mark.is_empty())
                {
                    1.0
                } else {
                    0.0
                };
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
const RIDGE_INTERCEPT_C13SP3: f64 = 227.154312;
const RIDGE_WEIGHTS_C13SP3: [f64; 246] = [
    103.856731,
    60.958828,
    -32.893639,
    -131.921921,
    142.673612,
    -94.656769,
    -3.590756,
    -16.681811,
    1.140101,
    1.834753,
    0.080965,
    2.208459,
    -1.718507,
    -0.971689,
    -1.718507,
    0.637032,
    1.648171,
    0.829732,
    0.448673,
    -0.473500,
    -0.734316,
    -31.583152,
    -29.498957,
    -27.026810,
    -30.667473,
    -62.593145,
    -40.348599,
    -52.484892,
    -57.592728,
    0.000000,
    -22.180162,
    -28.866387,
    -29.699858,
    -34.899451,
    0.000000,
    -16.810104,
    -71.768315,
    -27.268434,
    -24.650046,
    -18.160601,
    -19.844071,
    -21.746936,
    -17.702174,
    -30.372849,
    -25.635073,
    -32.259598,
    -31.220104,
    -8.475287,
    -21.264824,
    -26.736472,
    -54.986397,
    -63.454561,
    -77.175409,
    -54.015063,
    -44.088952,
    -92.757282,
    -107.699848,
    4.834828,
    3.502162,
    3.218229,
    2.754317,
    3.879216,
    4.339998,
    4.796131,
    4.674716,
    3.615894,
    2.600272,
    -0.835893,
    4.666300,
    3.931563,
    5.805797,
    7.526887,
    3.640260,
    4.422777,
    4.855507,
    3.686992,
    3.352404,
    2.893455,
    3.002972,
    3.709993,
    3.098347,
    3.063417,
    5.127492,
    5.647778,
    2.343189,
    -0.307901,
    5.554366,
    5.562422,
    7.034213,
    4.778504,
    3.504002,
    5.006565,
    1.665581,
    -6.295128,
    -6.649855,
    0.206567,
    -7.917268,
    -7.971279,
    -7.727828,
    0.000000,
    -4.954344,
    -19.340027,
    -3.997132,
    -6.474869,
    3.640652,
    -1.491194,
    -1.037891,
    -0.816683,
    -0.572119,
    -1.270714,
    -1.475418,
    -1.016595,
    -1.150477,
    -0.996678,
    -1.163154,
    -1.132018,
    -1.040029,
    -1.138572,
    -1.079070,
    -0.629999,
    -1.095572,
    -0.712762,
    -2.603324,
    -2.432658,
    -3.772124,
    -2.907877,
    -2.341683,
    -2.800006,
    -2.486084,
    -2.353630,
    -2.572873,
    -2.238515,
    -3.168412,
    -2.136453,
    -1.765940,
    -0.744700,
    0.577324,
    -0.750754,
    -1.322116,
    0.234383,
    1.472646,
    0.112492,
    0.129879,
    0.123823,
    0.061247,
    0.268817,
    -0.090941,
    -15.219188,
    -5.524456,
    -1.827128,
    -25.737664,
    0.744504,
    4.919216,
    -14.654414,
    2.278844,
    -2.454319,
    -6.347355,
    -5.837702,
    -17.519317,
    5.960494,
    -2.557890,
    -3.324441,
    -2.565042,
    -2.916666,
    0.875687,
    0.168434,
    3.374528,
    2.276939,
    -2.175255,
    -0.484418,
    -38.835399,
    -23.646268,
    -33.521458,
    -9.444782,
    -9.311278,
    -5.548284,
    -14.380232,
    -14.732388,
    -18.717415,
    -16.322060,
    -3.792110,
    -2.290659,
    -54.618297,
    -30.217779,
    -43.097876,
    -14.414336,
    -15.919629,
    -17.155778,
    -24.196308,
    -27.670834,
    -32.903931,
    -31.232801,
    -18.874652,
    -21.361421,
    -56.002495,
    -25.635255,
    -38.674692,
    -5.805049,
    -15.749782,
    -19.666853,
    -30.219574,
    -28.066520,
    -33.906460,
    -32.703587,
    -21.052282,
    -25.133019,
    -53.747339,
    -22.604525,
    -33.933709,
    2.927696,
    -14.005707,
    -21.083647,
    -8.379295,
    -27.634272,
    -30.118053,
    -29.819171,
    -18.874101,
    -22.983216,
    -7.743870,
    0.140641,
    4.454720,
    8.221760,
    8.220006,
    -2.544079,
    -0.012207,
    0.000000,
    5.309879,
    -0.390663,
    0.000000,
    0.000000,
    6.660413,
    3.629452,
    0.370273,
    0.093789,
    0.468226,
    1.249380,
    -0.696466,
    -2.054652,
    -2.586190,
    -1.788481,
    0.153206,
    0.000000,
    -12.535356,
    -15.029436,
    0.000000,
    0.000000,
];

const RIDGE_INTERCEPT_C13ALKENE: f64 = 141.641655;
const RIDGE_WEIGHTS_C13ALKENE: [f64; 128] = [
    17.137955, 0.751982, -17.889937, -16.554953, 8.581961, 5.684666, 0.718852, 3.140814, -1.766153,
    1.334598, -0.316869, -1.017728, -0.593778, 58.926007, 1.775950, 6.972912, -2.554300, 6.282748,
    -8.778648, -5.072323, -7.284117, -23.406012, -6.476613, -16.087801, -6.737166, -7.721407,
    -16.675259, -15.982272, -34.121931, 3.527030, 1.937999, -5.795517, -6.009129, -8.475367,
    -7.364481, -15.294679, -10.515985, -0.993001, 12.287714, -13.578320, -24.163860, -51.038363,
    -7.811175, -5.452401, -7.731527, -8.253461, -4.919153, 2.660984, -10.558935, -11.280698,
    8.669373, 0.824037, 0.729889, -2.379325, 11.330059, -28.834259, -29.528112, -29.126458,
    -25.848921, -34.367152, -44.929554, -24.669427, -33.720398, 0.411487, -28.538212, -7.978562,
    -1.940844, 1.100667, -12.984826, 3.250336, -7.079799, -7.596512, -7.184230, 4.771346,
    -8.519723, -8.114134, 6.880361, 6.828295, 1.360525, 0.098498, 12.053458, -36.701554,
    -30.534091, -35.509214, -25.318301, -34.312459, -35.172068, -22.832232, -33.482551, 11.030796,
    -30.639238, -6.592586, -2.909643, 2.338877, -26.495277, 6.025074, -6.086332, -6.501672,
    -6.593033, 5.061124, -6.266888, -9.596468, 12.739904, 6.978325, 2.774057, 0.057320, 11.489576,
    -30.810115, -28.110116, -36.720179, -19.824513, -32.282546, -29.046712, -23.393067, -29.461177,
    1.668219, -23.011488, -4.238126, -0.395070, 6.501484, -9.725446, 2.179147, -0.021148,
    -2.554300, 0.000000, 0.851523, -5.250992, 0.548262,
];

const RIDGE_INTERCEPT_C13CARBONYLIMINE: f64 = 250.147453;
const RIDGE_WEIGHTS_C13CARBONYLIMINE: [f64; 96] = [
    -55.740478, -27.903803, -85.506534, -12.400925, 15.942660, 29.810287, 2.758852, -6.986352,
    -1.962875, -6.168900, -1.555466, -4.348125, -9.219746, 3.507697, 5.398654, 1.407015,
    -24.254970, -1.957180, -1.957180, 4.932572, 5.985258, 5.366433, 6.352935, -10.516700,
    -1.295134, -5.448099, -23.251913, -29.338086, -29.406754, -9.648706, -24.985743, -28.023308,
    -28.080326, -31.489834, -28.479415, -29.750909, -36.022205, -25.386198, -30.342304, -2.579238,
    0.000000, 0.530488, 3.800923, 0.000000, 2.284692, 1.280486, -0.307138, -0.896950, -4.345977,
    -0.825198, -1.360939, -3.310854, -2.976412, -6.170971, -4.188452, -2.233872, -2.744972,
    -6.222703, -2.673742, -4.700423, -2.858338, -3.674283, -4.039337, -3.642921, -3.002590,
    -6.140235, -4.007373, -2.928655, 16.112614, 17.164686, 16.410303, 3.120802, 3.466429,
    -5.612729, -7.982701, 2.330224, 5.047940, 3.731399, -38.875064, -0.088686, 0.000000, 4.681105,
    9.046308, 4.084491, 5.298582, 4.132972, 2.100203, 0.619937, 0.842604, -1.342019, -3.383821,
    -1.993853, -3.321166, 0.092233, -3.492124, -0.758780,
];

const RIDGE_INTERCEPT_C13AROMATIC: f64 = 144.794743;
const RIDGE_WEIGHTS_C13AROMATIC: [f64; 226] = [
    1.992140, -6.890807, -0.455404, -2.400216, 6.891017, 0.148745, -1.967724, -1.339259, -2.131861,
    10.135033, -9.988007, -5.270100, 2.209528, 18.803700, -9.753813, 8.293869, -0.926836, 0.000000,
    18.500308, 38.042622, 0.645648, -1.291857, 0.231287, 3.767751, -0.968777, -10.879074,
    -9.440125, -2.872985, 5.260809, 1.842812, 0.000000, 1.661997, -2.423116, -1.183244, -1.743920,
    2.191639, 1.252951, -1.405166, 20.374509, -12.622377, 1.067501, -6.950650, 21.863631,
    -13.612091, 0.608434, -6.414212, 17.765274, -10.183539, 0.892327, -4.783606, 12.733343,
    -7.031101, 0.487454, -2.761424, 8.676954, -14.335821, 0.494404, -9.570012, 11.002168,
    -9.944647, 0.664177, -4.765351, 0.634126, -8.591940, 0.210900, -3.945403, 5.610388, -11.513370,
    -0.002347, -6.201326, 10.189445, -4.263051, 0.615719, 4.553189, 5.621160, -6.110252, 1.034738,
    1.340061, 23.904837, -12.240806, 1.321069, -4.102662, -4.203120, 0.016807, 0.844048, -1.549747,
    -15.309671, 2.661763, 0.913285, -0.865531, -39.091999, 7.843566, 1.203786, 0.234797, -6.953226,
    -2.609091, 0.579521, 2.909708, -25.686717, 3.696598, 0.322121, 3.706520, -1.603045, 1.805295,
    0.353732, 5.215037, -2.722850, 0.259187, -0.031801, 4.693429, -8.149526, 1.177087, -0.102314,
    3.788739, -5.416595, -1.877805, 0.159712, 3.305131, -1.327243, 0.249792, 0.358900, -1.631509,
    1.765533, -0.841636, 0.622518, 4.548223, 0.326370, 0.477588, -0.293302, -2.046500, 1.711536,
    -1.156547, -0.323427, -1.114595, -2.354610, -1.347735, -0.155433, 0.477044, -15.082150,
    3.223372, -0.353941, 0.107139, 5.575781, 0.819991, 0.712605, 0.023700, 0.040483, 1.673203,
    2.697469, 0.408453, -4.277305, 5.222448, -0.480129, 1.487980, -0.617815, -3.307649, -0.748901,
    -1.509464, 7.776672, 25.919457, 4.864137, 3.872524, 6.038050, -14.905814, 5.570152, 2.364672,
    -8.033496, -4.000331, -6.228008, -1.132002, -6.467988, -13.769483, -8.150458, -15.819842,
    -5.260651, -8.718620, -1.739322, -2.324847, 2.264561, -11.987555, -2.415508, -1.848311,
    4.414259, -2.312625, -1.319310, -2.104352, -0.310743, -2.090161, 2.876154, -2.490259, 1.175966,
    -1.298679, 0.757401, -1.736256, -1.926305, -5.940831, -0.605742, 1.210272, -4.530723,
    -0.553476, 1.952401, -0.838058, -3.827215, -5.646101, -2.007926, 10.522714, 0.376000, 4.217455,
    -1.540953, -1.501932, 6.279018, 0.000000, 0.000000, 0.000000, -10.267001, 1.881346, -1.376278,
    0.264876, -3.559437, -22.888903, 0.261310, -4.234326, 1.042828, -37.040008, -0.948203,
    -6.320391,
];

const RIDGE_INTERCEPT_C13SP: f64 = 116.144537;
const RIDGE_WEIGHTS_C13SP: [f64; 64] = [
    10.162464, -10.162464, 0.000000, 0.000000, 0.000000, 5.753276, -5.753276, 14.335436, -2.136161,
    -0.509860, -6.918472, -4.333838, -10.247298, -16.564896, -7.378089, -8.520515, -4.609824,
    -8.239644, -10.721551, -9.260023, -22.679482, 0.000000, -0.724930, -12.458740, -4.108838,
    -15.100828, -16.228963, -7.382129, -15.383421, 0.000000, 3.578975, -23.517494, -42.388877,
    -80.007334, -22.902059, -3.818439, 1.268136, 6.444848, -2.990222, 2.973245, 3.724075, 0.471572,
    -2.286987, 0.872780, -2.397642, -6.969881, 0.672540, -3.880624, -3.121841, -2.745567,
    -3.259932, -0.010771, -5.753276, -4.409188, -5.753276, -4.409188, 6.666000, -4.489307,
    -0.550758, -11.409298, -11.067551, 0.000000, 0.000000, 0.000000,
];

const RIDGE_INTERCEPT_H1SP3CH: f64 = 7.514859;
const RIDGE_WEIGHTS_H1SP3CH: [f64; 246] = [
    0.000000, 8.558152, 3.990784, -1.744438, 8.833025, -5.175402, -0.094196, -0.796701, 0.446803,
    0.238705, -0.084373, 0.196544, -0.025763, 0.000000, -0.025763, -0.002294, -0.033926, 0.161121,
    0.273382, -0.069303, -0.016887, -1.731271, -1.725985, -1.704449, -1.347635, -3.124944,
    -1.019088, -2.477291, -2.530444, 0.000000, -1.343617, -1.501584, -0.996727, -1.537926,
    0.000000, -0.721134, -2.965722, -1.005769, -1.190971, -1.046854, -0.901270, -0.683808,
    -1.083003, -1.496010, -1.446045, -1.324701, -0.928725, -0.344404, -0.622391, -1.519239,
    -2.174853, -2.060037, -2.426285, -2.200681, -2.317246, -4.732159, -5.624165, -0.108214,
    -0.046751, 0.022511, 0.190211, 0.142442, 0.095382, 0.225524, 0.186533, 0.258948, 0.161315,
    0.118137, 0.172209, 0.209322, 0.159225, 0.658142, 0.188040, 0.325418, 0.068713, 0.129579,
    0.307600, 0.279019, 0.177140, 0.168964, 0.256413, 0.125004, 0.275396, 0.622932, 0.454984,
    0.147580, 0.324566, 0.430915, 0.405524, 0.255349, 0.315465, 0.291711, 0.097157, -0.094018,
    -0.519752, 0.025574, 0.242456, -0.127601, 0.114485, 0.682697, 0.130276, 0.571684, 0.223153,
    0.162408, 0.202422, -0.046077, -0.047041, 0.006813, 0.104077, 0.023687, 0.096860, 0.063177,
    0.072741, 0.212389, 0.108962, 0.119961, 0.034412, 0.038195, 0.030208, 0.205594, 0.110069,
    0.003063, 0.005636, 0.028366, -0.011511, 0.049399, 0.021245, 0.022035, 0.055103, -0.009101,
    0.136315, 0.128107, 0.181349, 0.052378, 0.089199, 0.112263, 0.132028, 0.104227, 0.093683,
    0.113982, -0.016551, -0.030211, 0.015005, 0.018528, 0.011609, -0.008350, 0.001097, -1.126094,
    -0.396180, -0.748267, 0.000000, -0.040384, 0.280985, 0.194168, 0.108010, -0.109175, -0.441503,
    -0.430540, 0.000000, -0.230656, -0.150684, -0.223889, -0.187902, 0.027665, 0.004015, -0.097497,
    0.015944, 0.007100, -0.224640, -0.326762, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -2.933135, -1.723953,
    -2.274270, -0.842812, -0.865598, -0.946589, -0.488330, -1.446779, -1.718066, -1.545975,
    -0.840989, -0.628402, -3.284260, -1.762284, -2.135647, -0.722922, -0.837287, -1.113448,
    -0.848302, -1.649049, -2.032904, -1.907209, -1.316065, -1.292246, -3.037937, -1.419669,
    -1.752359, 0.046494, -0.471969, 0.000000, -1.089653, -1.422098, -1.628883, -1.554551,
    -0.967890, -1.045074, 0.000000, -0.495869, 0.093284, 0.617837, 0.000000, 0.219346, 0.021256,
    0.000000, 0.000000, 0.280985, 0.000000, 0.000000, 0.374486, 0.291892, -0.033270, 0.165597,
    -0.181430, 0.149827, -0.054891, 0.090122, 0.068872, 0.114140, 0.120300, 0.000000, 0.000000,
    -0.748267, 0.000000, 0.000000,
];

const RIDGE_INTERCEPT_H1ALKENECH: f64 = 6.123778;
const RIDGE_WEIGHTS_H1ALKENECH: [f64; 128] = [
    0.000000, 0.574571, -0.574571, 0.000000, 0.245962, 0.185167, -0.019020, -0.050273, 0.361836,
    0.112265, 0.002238, -0.114503, 0.057508, 0.000000, -0.263328, 0.159434, -0.260946, -0.266240,
    -0.683775, -0.667527, -0.133562, -0.668497, 0.149480, 0.570883, 0.000269, 0.108621, -0.215572,
    -0.156647, -0.570625, 0.388414, 0.065175, -0.357003, 0.993100, 0.479310, 0.446494, 0.287602,
    1.274982, 0.706656, -0.135058, -0.183245, 0.249955, 0.384632, -0.009659, -0.257080, -0.630245,
    -0.463799, -0.183710, 0.384797, 0.222380, 0.466098, 0.439966, 0.564767, 0.510900, 0.559751,
    0.214726, -1.400116, -1.296277, 0.000000, 0.361267, -0.296282, -0.741601, 0.698428, -0.674960,
    0.767383, 0.000000, -0.127748, 0.044194, 0.000000, 0.555105, 1.410271, 0.271579, -0.556182,
    -0.465854, 0.013362, -0.315539, 1.210949, 0.081255, 0.006317, 0.058420, 0.337552, 0.452836,
    -1.402620, -0.746251, -1.141029, 0.308365, -1.127550, 0.034590, -0.653055, 0.000000, 0.000000,
    0.000000, -0.097232, 0.273594, 0.506927, 0.796527, 0.430783, -0.396501, -0.260515, -0.137421,
    0.158198, 0.262208, 0.154791, 0.450271, 0.600257, 0.589377, 0.540157, 0.613703, -0.575825,
    -1.076298, -0.229131, -0.506923, -0.862599, -0.640758, -0.053797, -0.570407, 1.796798,
    -0.281343, 0.243036, 0.383125, 0.702875, -0.051159, 0.816806, 0.000000, -0.260946, 0.000000,
    0.265362, -0.171320, 0.275246,
];

const RIDGE_INTERCEPT_H1AROMATICCH: f64 = 7.597902;
const RIDGE_WEIGHTS_H1AROMATICCH: [f64; 226] = [
    -0.227363, -0.120605, 0.115895, -0.172532, 0.000000, 0.148998, 0.000000, 0.480817, 0.166686,
    0.783731, -0.705017, -0.009910, 0.174940, 0.599568, -0.340236, 0.287020, -0.033260, 0.000000,
    0.000000, 0.000000, 0.123653, -0.296278, 0.050468, -0.262615, -0.347262, -0.962269, -0.609878,
    -0.676543, 0.360794, 0.448997, 0.000000, 0.260007, -0.117323, 0.082991, -0.027210, 0.680606,
    0.263959, 0.314840, 0.000000, -0.505726, -0.117060, -0.319445, 0.000000, -0.439261, -0.077948,
    -0.297181, 0.000000, -0.361948, -0.007626, -0.272192, 0.000000, -0.205484, 0.010983, -0.068600,
    0.000000, -0.693312, -0.236965, -0.504889, 0.000000, -0.462313, -0.076842, -0.203419, 0.000000,
    0.230043, -0.036683, -0.183857, 0.000000, -0.061260, -0.013530, -0.214564, 0.000000, 0.799868,
    0.202357, 0.285253, 0.000000, 0.111597, 0.115562, -0.103620, 0.000000, -0.247396, 0.000157,
    -0.187863, 0.000000, 0.019650, -0.031544, -0.066190, 0.000000, 0.180711, -0.064139, 0.003937,
    0.000000, 0.353165, -0.142899, -0.005502, 0.000000, 0.285290, 0.133166, 0.192310, 0.000000,
    0.303764, 0.103911, 0.170371, 0.000000, 0.497514, 0.114351, 0.186111, 0.000000, 0.567721,
    0.114804, 0.195685, 0.000000, 0.617448, 0.075484, 0.155385, 0.000000, 0.470056, 0.128736,
    0.229706, 0.000000, -0.039280, -0.066920, -0.045553, 0.000000, 0.516345, 0.193668, 0.212634,
    0.000000, -0.199050, -0.113747, -0.087767, 0.000000, -0.061210, -0.043519, -0.066314, 0.000000,
    0.170902, 0.002505, -0.047465, 0.000000, 0.103965, -0.034322, 0.024480, 0.000000, -0.416888,
    -0.027660, -0.080148, 0.000000, -0.356801, 0.058355, -0.079795, 0.000000, 0.321414, 0.058071,
    0.080458, 0.035575, 0.000000, 0.000000, -0.096635, -0.244765, 0.000000, 0.065199, -0.399903,
    0.414474, -1.645545, 0.000000, 0.000000, 0.000000, -1.992367, -0.227363, -0.120605, -0.907515,
    -1.770213, -0.741143, -0.610870, -0.483184, 0.000000, -0.292150, 0.000000, 0.005083, 0.000000,
    -0.312849, 0.000000, 0.007602, 0.000000, -0.076266, 0.000000, 0.059981, 0.064672, 0.236059,
    -0.461861, 0.064672, -0.454349, 0.190040, 0.113354, -0.059401, 0.000000, 0.130831, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.420152, 0.006862, 0.092207, 0.363579, -0.016772,
    0.082734, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -0.312045, 0.332072, 0.170381, 0.000000, 0.241613, -0.173000, 0.335452, 0.000000, 1.122194,
    0.287020,
];

const RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH: f64 = 7.123080;
const RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH: [f64; 64] = [
    0.000000, -1.298616, 1.298616, -0.250365, -0.439969, 0.000000, 0.000000, 0.000000, 0.056749,
    0.073908, 0.348554, 0.194100, -0.289586, -0.824968, 0.572155, 0.471307, 0.000000, 0.599653,
    -0.381476, 0.000000, 0.000000, -0.008204, 0.000000, 0.000000, -0.242161, 0.000000, 0.000000,
    0.060040, 0.100597, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.127290, 0.333136, 0.473648, 0.219120, 0.455848, -1.963363, -0.175918, 0.000337, -0.002526,
    0.000000, 0.331244, 0.413292, 0.000000, -0.150413, -0.363349, -0.074490, -1.298616, 0.000000,
    -1.298616, 0.000000, 0.478393, 0.000000, 0.000000, 0.000000, 0.000000, 0.572155, 0.471307,
    0.944894,
];
