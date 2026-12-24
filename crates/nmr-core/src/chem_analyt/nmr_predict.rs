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
            } else if nbs
                .iter()
                .filter(|e| env.atoms[e.to].element == "I")
                .count()
                >= 2
            {
                let n_i = nbs
                    .iter()
                    .filter(|e| env.atoms[e.to].element == "I")
                    .count();
                // General multi-iodo heavy-atom relativistic spin-orbit shielding.
                (
                    (-25.0 * (n_i as f64 - 1.0) - 24.0).clamp(-150.0, 20.0),
                    15.0,
                )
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
                && nbs
                    .iter()
                    .filter(|e| env.atoms[e.to].element == "I")
                    .count()
                    >= 2
            {
                let n_i = nbs
                    .iter()
                    .filter(|e| env.atoms[e.to].element == "I")
                    .count();
                // General multi-iodo heavy-atom spin-orbit proton shift estimate.
                ((1.1 + 1.4 * n_i as f64).clamp(1.0, 6.0), 0.8)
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
            Self::C13Sp3 | Self::H1Sp3CH => 518,
            Self::C13Aromatic | Self::H1AromaticCH => 526,
            Self::C13Alkene | Self::H1AlkeneCH => 192,
            Self::C13CarbonylImine => 170,
            Self::C13Sp | Self::H1AldehydeAlkyneCH => 152,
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

    // Multi-iodo sp3 carbons (a_i >= 2) are unrepresented in H1 training data;
    // route to the general spin-orbit fallback in `additivity_estimate`.
    let is_sp3_c = !env.aromatic[idx] && !is_dbl_osn && !is_triple && !is_alkene;
    if is_sp3_c
        && nbs
            .iter()
            .filter(|e| env.atoms[e.to].element == "I")
            .count()
            >= 2
    {
        return None;
    }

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

/// 37 standard Pretsch chemical group classes (purely Kekulé-invariant via `TopologicalEnv`),
/// splitting S_ox into sulfoxide (33) vs sulfone/sulfonamide/sulfonate (36).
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
            if s_ox >= 2 {
                Some(36) // SO2 / sulfone / sulfonamide / sulfonate
            } else if s_ox == 1 {
                Some(33) // SO / sulfoxide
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
                            if gid < 36 {
                                x[21 + gid] += 1.0;
                            } else if gid == 36 {
                                x[508] += 1.0; // alpha SO2
                            }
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
                                if gid < 36 {
                                    x[57 + gid] += 1.0;
                                } else if gid == 36 {
                                    x[509] += 1.0; // beta SO2
                                }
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
                            if gid < 36 {
                                x[105 + gid] += 1.0;
                            } else if gid == 36 {
                                x[510] += 1.0; // gamma SO2
                            }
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
                x[492] = 1.0; // monocyclic 5-ring ether alpha-CH2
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
                x[494] = 1.0; // monocyclic 6-ring CH with methyl branch
            }
            if r_sizes[3]
                && !in_fused_sp3
                && alpha_het_cnt == 0
                && a.h_count == 2
                && is_alpha_to_3deg
            {
                x[495] = 1.0; // monocyclic 6-ring CH2 alpha to tertiary C
            }
            if !in_ring && alpha_het_cnt == 0 && a.h_count == 0 && n_adj_c_2deg >= 2 {
                x[496] = 1.0; // acyclic quaternary C with >=2 CH2 neighbors
            }
            if a_f == 2 && a.h_count == 1 && n_adj_c_1deg >= 1 {
                x[497] = 1.0; // gem-difluoro methine alpha to CH3
            }
            if a_oxime && a.h_count == 3 && b_aryl {
                x[498] = 1.0; // oxime alpha-CH3 beta to aryl
            }
            if a.h_count == 3 && b_oh && n_adj_c_2deg >= 1 {
                x[499] = 1.0; // primary alcohol beta-CH3
            }
            // R11 general chemical-class features (511..518):
            if !in_ring && alpha_het_cnt == 0 && a.h_count == 0 && q_cdeg == 4 {
                x[511] = 1.0; // acyclic quaternary alkyl carbon
            }
            if !in_ring && alpha_het_cnt == 0 && a.h_count == 2 && n_adj_c_4deg >= 1 {
                x[512] = 1.0; // acyclic CH2 alpha to quaternary carbon
            }
            if a_f == 2 && a.h_count == 1 && alpha_het_cnt == 2 {
                x[513] = 1.0; // general gem-difluoro methine (R-CHF2)
            }
            if a_f == 2 && a.h_count == 0 && alpha_het_cnt == 2 {
                x[514] = 1.0; // general gem-difluoro quaternary (R2CF2)
            }
            if r_sizes[2] && !in_fused_sp3 && alpha_o == 1 && a.h_count == 2 {
                let rd5 = heavy_ring_distances(env, idx, 3);
                let r5_o_cnt = (0..n)
                    .filter(|&u| {
                        rd5[u] <= 2 && env.atoms[u].element == "O" && env_ring_info(env, u).1[2]
                    })
                    .count();
                let r5_ns_cnt = (0..n)
                    .filter(|&u| {
                        rd5[u] <= 2
                            && matches!(env.atoms[u].element.as_str(), "N" | "S")
                            && env_ring_info(env, u).1[2]
                    })
                    .count();
                if r5_o_cnt == 1 && r5_ns_cnt == 0 {
                    x[515] = 1.0; // monocyclic 5-ring mono-ether alpha-CH2
                }
            }
            let a_oxime_free = nbs.iter().any(|e| {
                env.atoms[e.to].element == "C"
                    && !env.aromatic[e.to]
                    && env.edges[e.to].iter().any(|e2| {
                        e2.mark == "="
                            && env.atoms[e2.to].element == "N"
                            && env.edges[e2.to].iter().any(|e3| {
                                e3.to != e.to
                                    && env.atoms[e3.to].element == "O"
                                    && env.edges[e3.to].len() == 1
                            })
                    })
            });
            if a_oxime_free && a.h_count == 3 {
                x[516] = 1.0; // free oxime (C=N-OH) alpha-CH3
            }
            if r_sizes[3]
                && !in_fused_sp3
                && alpha_het_cnt == 0
                && a.h_count == 1
                && n_adj_c_2deg >= 2
            {
                x[517] = 1.0; // monocyclic 6-ring mono-substituted CH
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
                        // R11 (522..526): split d_rco == 1 alpha-C by lactone C=O (2-pyrone-like)
                        // vs non-lactone C=O (4-pyrone-like) x (mono vs fused).
                        if d_any_rco == 1 {
                            let co_is_lactone = nbs.iter().any(|e| {
                                rd[e.to] == 1
                                    && env.atoms[e.to].element == "C"
                                    && env.edges[e.to].iter().any(|e2| {
                                        !env.aromatic[e2.to]
                                            && env.atoms[e2.to].element == "O"
                                            && e2.mark == "="
                                    })
                                    && env.edges[e.to]
                                        .iter()
                                        .any(|e2| rd[e2.to] <= 3 && env.atoms[e2.to].element == "O")
                            });
                            let base_l = if co_is_lactone { 522usize } else { 524usize };
                            x[base_l + fused_b] = 1.0;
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
                            // R11 (188..192): split d_rco == 1 alpha-C by lactone C=O vs non-lactone C=O.
                            let co_is_lactone = nbs.iter().any(|e| {
                                rd[e.to] == 1
                                    && env.atoms[e.to].element == "C"
                                    && env.edges[e.to]
                                        .iter()
                                        .any(|e2| env.atoms[e2.to].element == "O" && e2.mark == "=")
                                    && env.edges[e.to].iter().any(|e2| {
                                        rd[e2.to] <= 3
                                            && env.atoms[e2.to].element == "O"
                                            && env_ring_info(env, e2.to).0
                                    })
                            });
                            let base_l = if co_is_lactone { 188usize } else { 190usize };
                            x[base_l + fb] += inv_k;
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
                        // R11 (150..152): internal mono-alkyl alkyne C alpha to CH2 / no beta-heteroatom.
                        let alpha_c_h2 = attached_non_partner.iter().any(|&u| {
                            env.atoms[u].element == "C"
                                && !env.aromatic[u]
                                && env.atoms[u].h_count == 2
                        });
                        let beta_het = attached_non_partner.iter().any(|&u| {
                            env.edges[u].iter().any(|e2| {
                                e2.to != idx
                                    && !matches!(env.atoms[e2.to].element.as_str(), "C" | "H")
                            })
                        });
                        if alpha_c_h2 {
                            x[150] = 1.0;
                        }
                        if !beta_het {
                            x[151] = 1.0;
                        }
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
const RIDGE_INTERCEPT_C13SP3: f64 = 224.367807;
const RIDGE_WEIGHTS_C13SP3: [f64; 518] = [
    104.666197,
    58.382903,
    -32.983359,
    -130.065742,
    181.755078,
    -93.091307,
    -3.508253,
    -16.737238,
    0.602572,
    3.702406,
    0.377371,
    2.810032,
    -0.169484,
    0.208870,
    -0.169484,
    0.559425,
    1.917041,
    -0.595426,
    0.392301,
    -0.635313,
    -1.128103,
    -26.533721,
    -26.984575,
    -25.032790,
    -29.677406,
    -55.771916,
    -24.701805,
    -47.697978,
    -53.513193,
    0.000000,
    -18.389283,
    -17.951600,
    -25.065463,
    -30.461770,
    0.000000,
    -15.747950,
    -55.007040,
    -33.383988,
    -22.580710,
    -16.637857,
    -18.580474,
    -20.047882,
    -16.728984,
    -29.147802,
    -24.781226,
    -31.253972,
    -28.858376,
    -6.687540,
    -19.761380,
    -28.733967,
    -43.973227,
    -53.882939,
    -29.035405,
    -42.979109,
    -23.920181,
    -93.362268,
    -107.530044,
    4.041245,
    3.276957,
    3.039066,
    3.119882,
    3.597700,
    4.251062,
    4.125454,
    4.067841,
    3.078908,
    2.509209,
    -1.155159,
    4.613447,
    3.977888,
    5.933748,
    6.985646,
    3.294558,
    4.081511,
    3.949869,
    3.284474,
    3.054581,
    2.935776,
    3.192024,
    3.967208,
    3.222415,
    3.288684,
    4.857737,
    5.893932,
    2.524501,
    0.390794,
    2.045467,
    2.443843,
    4.305069,
    6.443778,
    2.823189,
    5.050678,
    2.447702,
    -0.245887,
    0.415404,
    6.095520,
    -2.312810,
    -2.040554,
    -1.901157,
    0.000000,
    3.202601,
    -16.567784,
    -0.943663,
    -0.618819,
    11.308853,
    -1.220371,
    -0.789219,
    -0.564624,
    -0.446499,
    -1.065601,
    -1.105733,
    -0.869337,
    -1.054201,
    -0.917871,
    -0.890234,
    -0.691907,
    -0.623066,
    -0.787955,
    -0.621008,
    -0.350819,
    -0.862445,
    -0.366686,
    -2.408932,
    -2.254439,
    -3.522490,
    -2.615010,
    -2.070414,
    -2.384778,
    -2.068021,
    -2.057232,
    -2.517560,
    -2.000151,
    -2.762359,
    -2.005338,
    -1.421578,
    -0.563928,
    0.716053,
    -0.481664,
    -0.670114,
    0.749014,
    1.245241,
    0.113873,
    0.057169,
    0.092366,
    0.081751,
    0.273605,
    -0.052938,
    -15.590560,
    -3.363461,
    -4.718287,
    -7.480887,
    -5.565533,
    -7.424067,
    -17.166883,
    -22.406861,
    -0.818687,
    -4.257033,
    -5.375971,
    -16.374254,
    2.040051,
    -2.580215,
    -2.205455,
    -0.620824,
    3.963824,
    0.228388,
    2.217890,
    2.587657,
    2.003618,
    -0.375452,
    -0.959129,
    -37.856146,
    -20.663201,
    -30.669163,
    -7.720306,
    -2.167884,
    -6.906489,
    1.137773,
    -16.485014,
    -20.756578,
    -16.642999,
    -9.542683,
    -4.929089,
    -52.365731,
    -27.650113,
    -39.807733,
    -12.484112,
    -12.190548,
    -17.937264,
    -10.410944,
    -26.981029,
    -31.914068,
    -28.925531,
    -20.916449,
    -19.299241,
    -54.020069,
    -25.045586,
    -37.571347,
    -8.806237,
    -15.536700,
    -13.989526,
    -20.323374,
    -29.327083,
    -30.518520,
    -29.199206,
    -21.444874,
    -23.260112,
    -37.820299,
    -21.217007,
    -32.442054,
    0.276688,
    -14.078095,
    -15.049660,
    0.561140,
    -28.614495,
    -8.678951,
    -26.443435,
    -3.867910,
    -7.518598,
    -6.025394,
    -2.716765,
    1.755432,
    1.184793,
    -4.660462,
    -7.776013,
    -0.553125,
    0.000000,
    -4.874734,
    -2.549333,
    0.000000,
    0.000000,
    0.549247,
    -7.473263,
    0.127067,
    -0.628718,
    0.080093,
    1.002917,
    0.217829,
    -1.546976,
    -2.092351,
    -2.243343,
    3.214773,
    0.000000,
    -4.388613,
    -7.810561,
    0.000000,
    0.000000,
    -7.810561,
    3.092274,
    -0.145445,
    -3.239477,
    -1.505546,
    -0.424112,
    -1.147958,
    3.214773,
    3.145268,
    -4.718287,
    -7.480887,
    0.000000,
    -10.569961,
    -5.565533,
    -7.424067,
    0.000000,
    -0.529309,
    1.852982,
    -19.019864,
    0.000000,
    -29.035405,
    0.000000,
    0.000000,
    0.000000,
    -2.209775,
    17.993408,
    -5.982919,
    -27.601049,
    -2.286835,
    -4.262925,
    -13.664748,
    -22.170842,
    -9.411424,
    -19.788461,
    -17.473091,
    0.000000,
    -5.880082,
    -10.517301,
    -17.944471,
    -5.115769,
    -3.283634,
    3.228323,
    -7.499607,
    -18.135576,
    -6.368475,
    -10.946205,
    -11.942734,
    2.079292,
    -17.302328,
    -31.203258,
    0.000000,
    0.000000,
    -2.584399,
    -6.953475,
    -14.149112,
    -24.605438,
    -1.763204,
    0.287522,
    -0.721785,
    2.040051,
    0.881631,
    0.272385,
    -0.250827,
    -0.836364,
    -15.590560,
    -3.363461,
    -6.601748,
    -4.454633,
    -0.894582,
    0.751100,
    -0.749263,
    10.427219,
    0.000000,
    0.023462,
    -1.038929,
    4.611423,
    0.468038,
    2.184221,
    -0.860299,
    2.040595,
    -3.176632,
    6.836008,
    -1.274721,
    0.585111,
    -0.683710,
    -0.866447,
    -0.499783,
    2.165796,
    -2.219907,
    -3.034182,
    0.704524,
    -1.446254,
    -1.711125,
    0.857132,
    -0.503456,
    0.257009,
    2.839339,
    0.609239,
    -2.636569,
    -0.609603,
    0.201209,
    -0.587889,
    -0.162967,
    3.087648,
    1.025257,
    0.455099,
    -1.660397,
    -3.720189,
    -13.989526,
    -15.049660,
    -2.549333,
    -0.553125,
    -7.810561,
    3.092274,
    -7.480887,
    -2.549333,
    0.000000,
    -1.753679,
    -0.445630,
    -5.059888,
    4.962489,
    7.330290,
    5.703144,
    8.364249,
    3.184848,
    3.758970,
    2.589729,
    2.668932,
    0.106364,
    1.626211,
    2.314172,
    2.724991,
    -1.621813,
    0.474963,
    1.773833,
    5.395945,
    -18.085039,
    -15.869205,
    -13.561395,
    -10.370120,
    1.771999,
    2.215149,
    2.883596,
    2.021259,
    1.452909,
    2.053915,
    2.438410,
    5.395319,
    -0.745897,
    0.330164,
    -0.676045,
    5.151311,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    2.198926,
    3.415873,
    2.117294,
    1.316411,
    1.687995,
    1.627368,
    1.027885,
    5.517685,
    -2.199350,
    -1.199234,
    1.046213,
    4.463035,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.253351,
    -0.046526,
    -0.162958,
    -0.256472,
    -0.846459,
    1.650380,
    0.270320,
    0.675519,
    -1.979242,
    -2.336342,
    -1.696408,
    3.927138,
    1.534505,
    0.662126,
    -5.107180,
    -6.235801,
    -9.713091,
    -0.564447,
    3.779220,
    6.201704,
    9.991730,
    -8.678951,
    -17.011544,
    1.865627,
    3.064652,
    2.673090,
    2.536096,
    8.084321,
    0.962641,
    -8.678951,
    0.000000,
    3.015554,
    2.483221,
    1.700527,
    1.141814,
    5.453955,
    0.563123,
    0.896817,
    -1.693814,
    1.632463,
    -0.167303,
    -0.451871,
    -0.751805,
    1.618692,
    1.156012,
    0.483322,
    -1.233012,
    1.865627,
    2.577179,
    1.568195,
    -2.467218,
    1.643301,
    0.052553,
    2.736247,
    1.833797,
    0.116435,
    4.611007,
    8.147439,
    4.009197,
    0.071579,
    -5.782863,
    -7.652855,
    0.000000,
    -1.222660,
    -6.419173,
    -1.404537,
    1.040161,
    2.736247,
    -29.035405,
    0.000000,
    0.000000,
    0.561140,
    0.000000,
    0.000000,
    -1.686407,
    -1.686407,
    -0.197824,
    0.998689,
    0.052553,
    -2.756162,
    1.557181,
    0.448349,
    -4.573536,
    -6.604795,
    5.758329,
    -0.381932,
    -6.969727,
    -4.659535,
    9.589403,
    0.638061,
    -34.508331,
    5.167290,
    -0.968063,
    -3.239477,
    -1.627994,
    27.506836,
    4.885636,
    2.285359,
    -1.089925,
    -0.004918,
];

const RIDGE_INTERCEPT_C13ALKENE: f64 = 144.330813;
const RIDGE_WEIGHTS_C13ALKENE: [f64; 192] = [
    17.227670, -0.008480, -17.219192, -8.761293, 3.698974, 2.573250, -0.134278, 1.319597,
    -1.162134, 1.357631, 0.089337, -1.446969, -1.251409, 59.910909, 0.781782, 8.135671, -2.849777,
    6.129821, -10.366088, -6.605264, -8.227413, -25.016026, -7.968912, -17.874020, -9.488348,
    -11.507767, -18.858703, -17.821681, -36.232073, 2.095741, 0.284910, -6.059687, -7.964128,
    -9.505065, -8.408266, -17.163023, -11.847715, -1.234106, 11.114300, -15.028182, -25.522814,
    -52.643499, -10.133370, -6.184814, -8.312274, -8.585104, -5.165852, 2.433559, -11.163822,
    -11.633426, 10.649838, 2.593930, 2.945130, -0.072990, 11.638751, -28.988456, -26.486179,
    -24.571010, -22.228315, -29.427264, -37.903373, -18.538709, -26.780420, 5.042352, -29.894069,
    -8.350021, -2.592655, 1.193812, -10.838857, 3.728382, -7.958542, -7.988105, -7.607833,
    3.584542, -9.344080, -8.875304, 8.541277, 6.644509, 2.524909, 1.874027, 12.418226, -35.560990,
    -26.822524, -35.120245, -21.908961, -31.208933, -33.175441, -17.377946, -30.982938, 15.115948,
    -32.056285, -7.450329, -3.328141, 1.529084, -27.823937, 6.409226, -6.019737, -6.408472,
    -6.459491, 5.468446, -6.096905, -8.315728, 13.787600, 6.201117, 4.014082, 1.682832, 11.840309,
    -27.672137, -24.108634, -29.481971, -16.108318, -27.914805, -23.948998, -17.805003, -24.879856,
    5.825301, -23.012172, -4.502612, -0.107107, 6.017548, -8.075707, 2.957795, 0.634453, -2.849777,
    0.000000, -0.776811, -7.566763, -0.685904, 2.221473, -3.727534, 2.814157, -3.123739, 5.870667,
    0.867899, 3.469009, 0.872875, -0.503945, -6.061529, -2.743701, 0.408877, -2.697898, 0.138196,
    -0.880654, -0.737511, 1.194674, -2.994868, -1.615435, 3.297197, -1.595440, -0.425650,
    -7.141468, -3.412608, -8.761293, 3.698974, 2.573250, -0.134278, 1.319597, -1.875897, -4.324561,
    0.258272, 3.251711, 0.958931, -3.342742, -1.459204, 0.000000, 1.953175, -1.085276, 2.580717,
    -1.595440, -0.425650, 2.223351, -5.341424, -0.076108, 0.468649, -1.817263, 1.640213, -1.554282,
    -1.071697, 0.553404, 0.054715, -4.145646, -0.176953, -1.437790, 1.012140, -0.236634, 0.059584,
    0.000000, -0.075107, 0.756934, 0.645602, -0.833042, -0.176953,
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

const RIDGE_INTERCEPT_C13AROMATIC: f64 = 141.797192;
const RIDGE_WEIGHTS_C13AROMATIC: [f64; 526] = [
    2.109343, -2.356651, 1.011585, -1.955086, 6.697077, 0.330932, -1.730800, -2.257091, -2.367991,
    1.290456, -5.168599, -2.504669, 1.803638, 2.205757, -9.263319, 25.959855, 5.233333, 0.000000,
    5.756050, 39.089037, -0.859607, 8.012987, 0.445255, 6.341894, 2.155506, -3.928987, 0.169165,
    10.154509, 3.352571, 2.804987, 0.000000, 2.138509, -0.963375, 1.109006, -0.543619, -0.908396,
    -1.267071, -1.298311, 19.204237, -12.772106, 0.948566, -8.667312, 20.772922, -13.715189,
    0.446466, -7.452871, 16.676059, -10.390335, 0.746235, -5.062718, 11.484793, -7.153936,
    0.503934, -3.057156, 8.490961, -14.615054, 0.324749, -10.697360, 10.269655, -16.154257,
    0.572867, -11.170512, 0.107319, -8.929899, 0.141956, -4.637638, 4.630799, -11.531992, 0.002080,
    -6.543861, 9.062753, -4.633005, 0.633733, 4.802587, 6.221680, -8.092436, 0.691963, 0.454676,
    22.797874, -12.378408, 1.319697, -4.244028, -5.603241, -0.049665, 0.846616, -1.749247,
    -16.615112, 2.560079, 1.003394, -1.032821, -40.366185, 7.879966, 1.253003, -0.014036,
    -8.559974, -2.768342, 0.419463, 3.011864, -27.115525, 3.419568, 0.373190, 4.097087, -2.782522,
    1.368954, 0.345361, 5.545691, -3.897071, -0.126347, -0.121803, 5.033072, -9.522393, 0.923669,
    -0.156771, 3.954521, -6.657630, -2.091682, -0.035169, 3.520291, -2.954426, -0.048726, 0.082142,
    -2.046427, 0.772806, -1.243859, 0.500406, 4.938528, -1.061952, 0.373830, -0.282591, -2.431330,
    0.677065, -1.326478, -0.354035, -1.227098, -3.096614, -1.373996, -0.180339, 0.360845,
    -16.311046, 3.027594, -0.380378, -0.046238, 2.535920, 1.426268, 0.067321, 0.122197, -1.637186,
    2.740606, 2.433479, 0.673529, -5.601988, 5.033890, -0.579359, 1.613516, -0.399442, -1.829864,
    0.308905, -1.061677, 14.284713, 17.226596, 5.547394, 0.212888, 0.666416, -11.789139, 3.748200,
    -0.660156, -9.448912, -8.003478, -5.583143, -0.919597, -1.191946, -3.717574, -4.228414,
    -9.082397, 0.294885, -5.920424, -0.708025, 0.110972, 2.387806, -7.498930, -1.551664, 1.980335,
    1.513919, -0.073981, -2.186480, -3.997336, 0.128241, -0.418058, 2.878948, -2.243146, 0.941067,
    -0.372679, 1.031359, 0.428289, -2.898192, -0.989786, 0.066369, 1.364987, 0.312857, -0.837681,
    -1.971022, 0.468797, 2.036036, -4.048117, 2.840508, 11.367771, 1.543448, -1.036870, -4.205842,
    -5.342336, 4.661507, 0.000000, 0.000000, 0.000000, -5.986530, 0.462974, -0.529872, 0.095261,
    2.589415, -20.692815, -3.671863, -6.023969, -0.761728, -12.607048, -5.278461, 0.355157,
    -15.485007, -9.016541, 10.015537, -1.991106, -7.300113, -8.443848, -10.636366, -13.940121,
    4.403344, 4.121296, -2.877225, 0.415223, 2.164826, -6.982477, -0.144699, 2.535719, -0.007944,
    -0.592200, -1.624767, -0.393699, 1.022898, 0.330932, -1.730800, -1.110733, -1.317636,
    -1.772850, 0.000000, 7.806694, -4.116648, 7.117514, 0.000000, 2.795446, 0.708541, 1.129329,
    0.000000, 20.396063, 0.959055, 10.507864, 0.000000, -22.066256, -6.402378, 8.685360, 5.756050,
    -8.494933, -0.585459, 1.521477, 0.000000, 2.657688, -1.159212, -0.100533, 0.000000, 20.379715,
    -0.768424, 0.167261, 0.000000, 0.000000, -8.186657, -0.606322, 0.000000, 14.262169, -5.433504,
    -0.036330, 0.000000, 0.000000, -1.304740, 0.557131, 0.000000, 8.565149, -1.118379, -0.949876,
    -0.530733, -2.079497, -5.496318, -4.218419, 2.416322, 2.158330, -2.888190, 1.196287, -0.435601,
    -4.387650, -2.193505, -0.524610, -0.026394, -4.383463, -2.004226, -4.285169, 3.934156,
    1.003094, -3.319985, 1.580538, -0.525298, -3.111281, 0.641841, -1.023866, -5.987990, -5.657128,
    -5.411593, -5.562680, -9.736753, -11.941533, 0.000000, 0.000000, 0.059104, 0.101686, 0.522162,
    0.006292, 0.206112, -0.045372, 0.390944, 0.124811, 0.603001, 0.078350, 1.265552, 1.224634,
    -0.307175, 0.414624, -0.151598, 0.086809, -0.049543, -0.862205, -0.379334, -1.144094, 0.633329,
    -0.498136, 0.310911, -0.282506, 0.510920, -1.798210, -1.303788, 0.862750, 0.719627, 0.062783,
    0.674864, -0.735978, 0.688248, -0.375069, 0.339544, 0.267605, -0.539739, 0.385315, -0.156146,
    -0.356450, 1.081711, 0.656036, 0.439197, -0.048495, 0.471251, 0.023286, -0.161631, -0.225522,
    -0.809686, -0.517584, 1.109925, -0.128360, 12.940119, 17.916811, -5.364204, -4.341522,
    -16.461238, -5.633482, 11.766019, 15.901640, -5.244015, 5.769269, 9.215412, -4.730598,
    -1.291420, -0.479594, 1.561799, 13.686152, 24.802011, 3.827522, -11.337411, -7.306725,
    -13.944366, -11.941414, -10.755578, -11.686308, 2.517159, -0.590762, -6.818645, -2.179443,
    4.645950, -0.090149, -4.307329, -5.341559, -3.787704, -2.332519, -6.111965, 1.312008,
    -6.493225, 6.315530, 1.191286, 0.567234, -1.802703, -6.606395, 2.576295, -0.096726, -4.465631,
    -8.800866, -6.982477, 3.120916, 0.563572, 0.559546, -15.581361, 4.082658, 0.464094, 1.561039,
    0.000000, 0.828963, -1.128363, 0.743915, 1.122519, -0.362445, 0.025736, 0.496261, 9.238479,
    -2.245122, -0.944760, 0.425635, 0.000000, 1.083323, 0.811161, 0.087254, -0.125427, -1.928704,
    0.371238, -0.917807, 0.575919, 0.041336, -4.307329, 2.495517, -0.709827, -1.031647, -6.111965,
    -0.525329, -1.289858, -8.751982, 1.191286, -3.609390, -0.336971, -6.461832, 2.576295,
    -2.980327, 2.860514, -2.039993, 0.893057, 0.346858, -3.239600, -12.607048, 2.187754, 6.821583,
    8.144915, -7.246804, 0.359280, -3.059304, 7.575534, -8.850312, 0.608367, -3.618776, -9.160213,
    -3.031361, 1.773106, 3.262314, -2.463816, -2.552648, 0.981737, -0.341720, 26.060051, -7.086346,
    0.492655, 6.083100, -2.177774, -0.300393, 0.167087, -0.064546, -1.615647, -0.559381, 0.385638,
    0.785386, 2.187754, -6.069726, 0.893057, -4.998155, 2.187754, 0.000000, -2.915454, 0.000000,
    -4.298909, 0.479941, -1.543533, -0.401635, -0.080169, 3.930792, 2.462503, 2.268640, -2.540812,
    0.005214, 5.036329, -0.530543,
];

const RIDGE_INTERCEPT_C13SP: f64 = 134.290903;
const RIDGE_WEIGHTS_C13SP: [f64; 152] = [
    4.956070, -4.956070, 0.000000, 0.000000, 0.000000, 5.433975, -5.433975, 11.113916, 1.035826,
    -3.427209, -11.730758, 6.294878, -1.736387, -23.772095, -3.921941, -6.614336, -0.727137,
    -1.303796, -5.513506, -3.086646, -14.948197, 0.000000, -16.236737, -23.653834, -18.812679,
    -26.090668, -18.719620, -14.797405, -20.777903, 0.000000, 15.023704, 9.056443, -9.269833,
    -43.357220, -33.278557, -7.215705, -6.352154, 0.185381, -10.971428, -7.510167, -6.857728,
    -8.065781, -10.270547, -7.073780, -10.709200, -13.576406, -6.860268, -11.179623, -10.588251,
    -9.966258, -11.959694, -8.816607, -5.433975, 0.477905, -5.433975, 0.477905, 3.659244,
    -3.532134, -5.119168, -7.004144, -17.951296, 0.000000, 0.000000, 0.000000, -7.989322,
    -0.625992, 2.555347, -3.532134, 0.012219, -0.871304, -2.336351, -6.036822, 0.237965, -0.104513,
    -28.546907, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -5.433975, 0.000000, 0.000000, 0.000000, -11.489341, -16.541243, -7.796865, 5.544702,
    -3.532134, -4.252060, -28.546907, -0.241417, -14.339497, -6.145496, 0.259440, -7.004144,
    2.515674, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -5.433975,
    5.433975, 5.913575, 9.678474, 2.555347, 7.946514, 25.465079, 2.932508, -4.601847, -10.926379,
    -2.456187, 2.288239, -7.827366, -10.260685, -1.075947, -6.540300, 4.210001, -4.601847,
];

const RIDGE_INTERCEPT_H1SP3CH: f64 = 2.915936;
const RIDGE_WEIGHTS_H1SP3CH: [f64; 518] = [
    0.000000, 13.699106, 8.828845, 2.965079, 9.141854, -5.220197, -0.055726, -0.768714, 0.424430,
    0.131051, -0.200339, 0.211522, 0.058329, 0.000000, 0.058329, -0.031083, -0.004257, 0.106671,
    0.194673, -0.067212, -0.037615, -1.399194, -1.474866, -1.482189, -0.990600, -2.645861,
    -0.520309, -2.255798, -2.337312, 0.000000, -0.624987, -0.950394, -0.430575, -0.534991,
    0.000000, -0.491485, -2.085215, -0.774822, -1.054427, -0.901279, -0.745000, -0.546754,
    -0.956956, -1.502087, -1.469668, -1.353657, -0.982793, -0.291444, -0.645762, -1.521235,
    -1.807596, -1.808641, -0.987723, -1.892025, -1.124829, -4.957673, -5.826337, -0.077209,
    -0.057782, 0.008017, 0.294112, 0.133326, 0.059730, 0.208954, 0.157196, 0.273633, 0.164588,
    0.116562, 0.155342, 0.210754, 0.148431, 0.639314, 0.197181, 0.325245, -0.050518, 0.051606,
    0.209819, 0.178478, 0.096272, 0.215842, 0.306265, 0.188287, 0.291758, 0.685121, 0.509504,
    0.198791, 0.331462, 0.456435, 0.476933, 0.273351, 0.364108, 0.253341, 0.064530, -0.307875,
    -0.581039, -0.439952, -0.001186, -0.341722, -0.116671, 0.317382, -0.081284, 0.399150, 0.073600,
    0.068258, -0.046288, -0.023603, -0.012785, 0.024266, 0.109168, 0.039983, 0.128988, 0.069352,
    0.109167, 0.216855, 0.128807, 0.142636, 0.074518, 0.066569, 0.041072, 0.237928, 0.129271,
    0.030239, 0.056324, 0.056081, 0.032846, 0.084128, 0.056114, 0.051107, 0.058282, 0.004392,
    0.146617, 0.157146, 0.176177, 0.072548, 0.125051, 0.146054, 0.163206, 0.132029, 0.129735,
    0.136495, -0.004495, -0.021490, 0.010245, 0.019833, 0.018402, 0.002006, 0.010005, -1.117878,
    -0.259362, -0.533297, 0.000000, -0.328817, -0.182122, -0.542459, -0.919227, -0.020897,
    -0.324170, -0.523788, 0.000000, -0.181030, -0.111087, -0.179112, -0.113507, 0.317382, 0.128975,
    -0.065373, 0.196208, 0.054336, -0.137938, -0.359039, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -2.896325,
    -1.477746, -2.305939, -0.756748, -0.678497, -0.660043, -0.149828, -1.535221, -1.150004,
    -1.496803, -1.441609, -1.186757, -3.235802, -1.557896, -2.171589, -0.746495, -0.762938,
    -1.148598, -0.480757, -1.727642, -1.341003, -1.712470, -1.791483, -1.632957, -1.001337,
    -1.168775, -1.767882, -0.017992, -0.366162, 0.000000, -0.357138, -1.502026, -0.049939,
    -1.383837, 0.587232, 0.734500, 0.000000, -0.546463, -0.139304, -0.065344, 0.000000, -0.360977,
    -0.149962, 0.000000, 0.000000, -0.182122, 0.000000, 0.000000, -0.071130, 0.166915, 0.016081,
    0.180022, -0.108173, 0.203096, -0.030149, 0.154752, 0.053055, 0.033959, 0.029580, 0.000000,
    0.000000, -0.533297, 0.000000, 0.000000, -0.533297, 0.000000, 0.171187, 0.000000, 0.082515,
    -0.024493, 0.022430, 0.029580, -0.454641, -0.533297, 0.000000, 0.000000, -0.603596, -0.328817,
    -0.182122, 0.000000, -0.139858, 0.041406, -0.583865, 0.000000, -0.987723, 0.000000, 0.000000,
    0.000000, -0.565307, 0.285477, -1.403355, 0.000000, -0.129555, -0.489918, -1.712006, 0.000000,
    -0.398091, -0.907566, -0.850555, 0.000000, -0.505805, -1.068475, -0.650119, 0.000000,
    -0.003140, -0.219874, -0.699353, 0.000000, -0.155085, -0.389821, -0.570378, 0.000000,
    -0.643456, -0.981034, 0.000000, 0.000000, -0.386177, -0.865573, -1.498611, 0.000000, -0.094122,
    -0.042103, -0.012690, -0.181030, -0.043840, 0.013629, 0.000576, -0.228162, -1.117878,
    -0.259362, -0.180406, -0.379150, -0.355942, -0.172752, -0.188237, 0.486956, 0.000000,
    -0.240276, 0.230043, 0.137729, 0.574070, -0.230869, 0.074731, -0.060945, 0.000000, -0.281101,
    -0.103424, -0.088863, -0.039154, -0.141849, -0.046167, 0.180540, -0.242317, -0.190363,
    0.106791, 0.040171, -0.044978, 0.067573, 0.028902, 0.080741, -0.088169, 0.048430, -0.167128,
    -0.035744, -0.088948, 0.023628, -0.042258, -0.119666, 0.390827, 0.019844, -0.154277, -0.442560,
    -0.239757, 0.000000, -0.182122, -0.149962, -0.533297, 0.000000, 0.000000, -0.182122, -0.583865,
    0.025993, -0.063255, -0.218944, -0.068203, 0.039997, -0.147153, -0.119503, 0.000000, 0.000000,
    0.000000, 0.000000, 0.037485, 0.127358, 0.127865, 0.012153, -0.053030, -0.003786, 0.063881,
    -0.194911, -2.102602, -2.079551, -2.030409, -2.062071, 0.000000, 0.000000, 0.000000, 0.000000,
    -0.029945, -0.180598, -0.170204, -0.377298, 0.102664, 0.080821, 0.039071, 0.036132, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.136046, 0.179033,
    0.114852, 0.025662, 0.094845, 0.052806, 0.016968, 0.008902, 0.000000, 0.000000, 0.000000,
    0.000000, 0.079570, 0.071483, 0.051851, 0.063591, -0.175246, 0.461977, -0.062545, 0.029079,
    0.040919, 0.395371, 0.000000, 0.255083, -0.153253, 0.000000, -0.144917, -0.425595, 0.000000,
    -0.016816, 0.046396, 0.075141, -0.042511, -0.049939, -0.872428, 0.135108, 0.185695, 0.147692,
    -0.032311, 0.267704, 0.058038, -0.049939, 0.000000, 0.207310, 0.167162, 0.100697, -0.039608,
    0.044075, -0.005064, -0.382845, 0.068157, 0.019421, -0.060768, -0.002600, -0.091264, -0.214351,
    0.042047, -0.489582, 0.129397, 0.135108, 0.413033, 0.044211, 0.461977, -0.048091, 0.000000,
    -0.036177, 0.130267, -0.637688, 0.000000, 0.000000, -0.398413, 0.000000, -0.141048, -0.038605,
    0.000000, -0.033899, 0.061341, 0.042415, 0.144180, -0.036177, -0.987723, 0.000000, 0.000000,
    -0.357138, 0.000000, 0.000000, 0.021948, 0.021948, -0.155340, 0.008079, 0.000000, -0.735195,
    0.102124, 0.005131, -0.393853, -0.730976, 0.328509, 0.045210, 0.011551, -0.219187, 0.572991,
    -0.110063, -1.748034, 0.289340, 0.117779, 0.000000, 0.167815, 1.126808, 0.000000, 0.147071,
    -0.130526, 0.063500,
];

const RIDGE_INTERCEPT_H1ALKENECH: f64 = 5.942583;
const RIDGE_WEIGHTS_H1ALKENECH: [f64; 192] = [
    0.000000, 0.653108, -0.653108, 0.000000, 0.151898, 0.103907, 0.043177, -0.020352, 0.278630,
    0.099320, -0.079539, -0.019781, -0.022246, 0.000000, -0.207639, -0.069957, -0.211794,
    -0.082023, -0.661687, -0.673673, -0.036350, -0.612532, 0.172578, 0.493271, 0.124603, -0.206785,
    -0.104476, -0.020980, -0.234020, 0.346089, -0.008876, -0.277142, 0.863693, 0.436768, 0.411316,
    0.235408, 1.218683, 0.722085, -0.079177, -0.279450, 0.067407, 0.294857, 0.011167, 0.130173,
    -0.547201, -0.398932, -0.086129, 0.427826, -0.008142, 0.137004, 0.142116, 0.587540, 0.192039,
    0.221348, -0.248681, -0.722935, -1.049281, 0.000000, 0.628266, 0.026112, -0.333439, 0.604860,
    -0.360173, 0.222438, 0.000000, 0.005444, 0.205065, 0.000000, 1.040711, 0.809808, 0.252363,
    -0.389050, -0.337690, 0.137462, -0.380141, 1.039814, -0.083184, 0.089667, -0.091427, 0.222265,
    0.044777, -0.494967, -0.575324, -0.753022, 0.586037, -0.664349, 0.429589, -0.170062, 0.000000,
    0.000000, 0.000000, 0.046623, 0.328953, 0.547218, 1.291935, 0.095078, -0.378067, -0.219691,
    -0.087671, 0.220411, 0.046713, -0.035756, 0.186089, 0.582828, 0.354358, 0.291686, 0.298439,
    -0.386907, -0.879465, -0.173454, -0.230037, -0.547074, -0.289879, 0.165314, -0.441736,
    0.999482, -0.232918, 0.223195, 0.368902, 0.587418, 0.328207, 0.519007, 0.693323, -0.211794,
    0.000000, 0.391395, 0.250152, 0.290360, -0.072749, 0.044475, 0.244318, 0.072565, 0.449380,
    -0.478399, -0.169372, -0.295806, 0.447750, -0.469874, 0.213919, 0.023261, 0.125923, 0.022620,
    -0.320350, 0.574411, -0.061992, -0.498416, -0.056399, 0.926872, -0.041068, 0.269316, 0.143873,
    0.567342, 0.000000, 0.151898, 0.103907, 0.043177, -0.020352, 0.274785, 0.176055, 0.302349,
    0.000000, -0.190146, -0.288254, 0.000000, 0.000000, -0.242821, -0.235578, 0.076981, -0.041068,
    0.269316, 0.430260, 0.246471, 0.111504, 0.000000, -0.036182, -0.050983, -0.050515, -0.330856,
    -0.320504, -0.167589, -0.154790, 0.000000, 0.083510, 0.185806, -0.268050, 0.180885, 0.000000,
    0.002106, -0.032342, 0.000000, 0.143847, 0.000000,
];

const RIDGE_INTERCEPT_H1AROMATICCH: f64 = 7.449993;
const RIDGE_WEIGHTS_H1AROMATICCH: [f64; 526] = [
    -0.237246, 0.223021, -0.466138, -0.101191, 0.000000, 0.070029, 0.000000, 0.386009, 0.160167,
    0.766291, -0.201869, 0.018931, 0.224297, 0.312951, 0.136238, 0.299781, 0.104393, 0.000000,
    0.000000, 0.000000, 0.076586, -0.286110, 0.107040, -0.044351, -0.174500, -0.498783, -0.218851,
    0.018670, 0.059589, 0.024708, 0.000000, 0.169575, 0.119434, 0.172632, 0.148592, -0.019526,
    -0.242862, 0.320203, 0.000000, -0.499540, -0.121712, -0.458545, 0.000000, -0.431320, -0.079440,
    -0.351166, 0.000000, -0.367688, -0.023720, -0.278321, 0.000000, -0.214564, 0.019927, -0.079965,
    0.000000, -0.717088, -0.239215, -0.656765, 0.000000, -0.656323, -0.141773, -0.555657, 0.000000,
    0.247243, -0.031850, -0.231011, 0.000000, -0.105031, -0.021641, -0.262699, 0.000000, 0.782253,
    0.181973, 0.278683, 0.000000, 0.048115, 0.024733, -0.130642, 0.000000, -0.245391, 0.000869,
    -0.193179, 0.000000, 0.015135, -0.029499, -0.083574, 0.000000, 0.179657, -0.063789, -0.011747,
    0.000000, 0.355807, -0.159189, -0.020217, 0.000000, 0.276731, 0.126464, 0.197382, 0.000000,
    0.287092, 0.110820, 0.201814, 0.000000, 0.480527, 0.117516, 0.223047, 0.000000, 0.555010,
    0.115093, 0.208853, 0.000000, 0.608236, 0.082684, 0.205547, 0.000000, 0.469975, 0.103433,
    0.235604, 0.000000, -0.051877, -0.070367, -0.152460, 0.000000, 0.511710, 0.168671, 0.291335,
    0.000000, -0.191091, -0.106351, -0.165318, 0.000000, -0.066500, -0.040214, -0.078428, 0.000000,
    0.170123, 0.002508, -0.055759, 0.000000, 0.113573, -0.039839, -0.003067, 0.000000, -0.208658,
    -0.099981, -0.005884, 0.000000, -0.118711, 0.097861, -0.035030, 0.000000, 0.295780, 0.035997,
    0.063403, 0.041787, 0.000000, 0.000000, -0.078532, -0.025021, 0.000000, -0.516564, -0.650870,
    0.374935, -0.134030, 0.000000, 0.000000, 0.000000, -0.100011, -0.237246, 0.223021, -0.598710,
    -0.144979, -0.307422, -0.458293, -0.297539, 0.000000, -0.043874, 0.000000, 0.230265, 0.000000,
    -0.159828, 0.000000, 0.196615, 0.000000, -0.103944, 0.000000, -0.174002, 0.165390, -0.318297,
    -0.129572, 0.165390, 0.147669, 0.080746, 0.086011, 0.078202, 0.000000, 0.366767, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.480652, 0.091206, 0.161379, 0.185642, -0.072275,
    0.062918, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -0.086651, 0.360098, 0.286646, 0.000000, -0.277641, -0.246261, -0.079950, 0.000000, 0.327157,
    0.299781, 0.000000, 0.000000, -0.179460, 0.111355, -0.150282, -0.123551, 0.162223, -0.134030,
    0.606166, 0.446364, 0.000000, 0.000000, -0.047837, 0.000000, -0.531787, -0.282770, 0.032889,
    -0.226937, 0.045524, 0.000000, 0.000000, 0.070029, 0.000000, 0.006463, 0.039511, -0.027593,
    0.000000, 0.208045, 0.001074, 0.062918, 0.000000, 0.218886, 0.246841, 0.665076, 0.000000,
    0.412960, 0.136238, 0.090266, 0.000000, 0.299781, 0.104393, 0.000000, 0.000000, -0.025021,
    0.059208, 0.202866, 0.000000, 0.379546, -0.069892, 0.043718, 0.000000, 0.200004, 0.092307,
    0.093297, 0.000000, -0.100007, -0.170756, 0.015832, 0.000000, -0.100009, -0.386775, 0.164237,
    0.000000, 0.000000, -0.070009, 0.231462, 0.000000, -0.162618, -0.169517, -0.115977, 0.000000,
    0.073188, -0.174200, 0.000000, -0.196422, 0.016832, 0.000000, 0.051546, -0.082161, 0.000000,
    -0.007817, -0.072492, 0.000000, -0.259023, -0.121857, 0.000000, -0.081879, -0.036908, 0.000000,
    -0.030457, -0.077807, 0.000000, -0.152010, -0.297045, -0.196624, -0.027474, 0.124311, 0.497280,
    -0.120494, -0.259761, 0.000000, 0.000000, -0.008290, -0.005834, -0.009634, 0.030139, -0.038221,
    -0.008387, 0.057662, -0.061047, 0.015265, 0.010844, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, -0.029121, -0.201962, 0.093342, 0.057484, 0.035310, 0.051567, -0.223503, -0.124645,
    -0.024850, -0.027300, 0.102348, 0.043260, 0.396978, -0.037492, 0.082952, -0.007605, -0.056423,
    0.133639, -0.001297, -0.011032, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.010724, -0.037006, -0.079284, 0.000000, -0.013079, 0.001300, 0.019488, 0.000000, -0.065816,
    0.068893, 0.000000, 0.000000, -0.134030, -0.125628, 0.100033, -0.099978, -0.100036, 0.246425,
    0.631761, -0.155638, 0.075673, 0.227932, 0.107820, -0.176466, 0.033367, -0.011512, 0.000000,
    0.000000, 0.000000, 0.028894, -0.005723, 0.054032, -0.316808, 0.016812, 0.048293, -0.098766,
    0.046504, -0.263464, 0.018670, 0.143377, -0.124707, 0.000000, -0.038670, 0.193436, -0.105612,
    0.000000, -0.085778, 0.104075, -0.066134, 0.000000, -0.045298, -0.239855, -0.129101, 0.000000,
    0.052378, -0.022160, -0.060794, 0.000000, 0.014197, 0.005215, 0.088028, 0.000000, 0.057444,
    0.026376, 0.145857, 0.000000, -0.104875, 0.189820, -0.038105, 0.000000, -0.050536, 0.066166,
    0.052099, 0.000000, 0.274453, 0.046832, 0.056688, 0.000000, -0.166108, -0.101364, -0.054648,
    -0.072206, 0.029823, -0.164914, 0.000000, 0.000000, -0.072206, 0.000000, -0.038670, 0.193436,
    -0.105612, 0.000000, -0.085778, 0.104075, -0.066134, 0.000000, -0.045298, -0.239855, -0.129101,
    0.000000, 0.052378, -0.022160, -0.060794, 0.090174, 0.207337, 0.000000, 0.000000, 0.000000,
    -0.103471, 0.000000, -0.299219, -0.120294, -0.304261, 0.000000, 0.186395, 0.002479, -0.202053,
    0.000000, 0.200000, -0.042460, 0.000000, 0.000000, 0.001727, -0.011685, -0.097514, 0.000000,
    0.490644, 0.181008, 0.277376, -0.358701, 0.021691, -0.048153, -0.013679, -0.148552, 0.015186,
    -0.070988, -0.056305, 0.000000, -0.124448, 0.090174, -0.171747, 0.000000, 0.000000, 0.090174,
    0.000000, 0.114999, -0.085258, -0.132500, -0.019181, -0.084747, -0.052645, -0.327621,
    -0.293419, -0.042830, -0.194655, 0.004159, 0.108877,
];

const RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH: f64 = 7.383429;
const RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH: [f64; 152] = [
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
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
];
