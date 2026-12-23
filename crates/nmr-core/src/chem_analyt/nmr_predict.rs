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
            } else {
                (40.0, 4.5)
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
            Self::C13Sp3 | Self::H1Sp3CH => 358,
            Self::C13Aromatic | Self::H1AromaticCH => 380,
            Self::C13Alkene | Self::H1AlkeneCH => 160,
            Self::C13CarbonylImine => 160,
            Self::C13Sp | Self::H1AldehydeAlkyneCH => 80,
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
const RIDGE_INTERCEPT_C13SP3: f64 = 225.757182;
const RIDGE_WEIGHTS_C13SP3: [f64; 358] = [
    103.377727,
    58.953728,
    -31.898811,
    -130.432644,
    105.149138,
    -84.280698,
    -3.718958,
    -16.658417,
    1.032518,
    2.135059,
    0.933575,
    3.053528,
    -0.132971,
    -1.007887,
    -0.132971,
    0.828288,
    2.044234,
    0.149339,
    0.616199,
    -0.499286,
    -0.872849,
    -29.853264,
    -29.281995,
    -26.764850,
    -30.137243,
    -57.613046,
    -26.617055,
    -49.276646,
    -54.509728,
    0.000000,
    -18.466287,
    -22.237202,
    -26.174317,
    -32.267059,
    0.000000,
    -16.719720,
    -57.446017,
    -26.606504,
    -23.560412,
    -16.997003,
    -18.636495,
    -20.495598,
    -16.607268,
    -28.424866,
    -23.500264,
    -30.192862,
    -28.648091,
    -5.523752,
    -18.795482,
    -28.120398,
    -44.264352,
    -54.346071,
    -70.770771,
    -48.474389,
    -35.596273,
    -91.608582,
    -106.979145,
    4.002673,
    3.047023,
    2.767388,
    2.585882,
    3.328778,
    3.854784,
    4.231861,
    4.124754,
    3.031088,
    2.122506,
    -1.229523,
    4.237728,
    3.500244,
    5.501575,
    7.085886,
    3.182584,
    3.948978,
    4.747680,
    3.287549,
    3.041629,
    2.565720,
    2.745864,
    3.388239,
    2.672393,
    2.616968,
    4.569350,
    4.981034,
    1.912581,
    -0.742443,
    5.210457,
    5.344668,
    6.809636,
    4.578119,
    3.079578,
    4.406514,
    1.010997,
    -3.393990,
    -3.372807,
    4.316683,
    -4.978230,
    -5.128171,
    -4.989882,
    0.000000,
    -1.873919,
    -16.349264,
    -0.824219,
    -2.523958,
    5.946678,
    -1.303850,
    -0.843181,
    -0.673504,
    -0.404737,
    -1.057153,
    -1.306185,
    -0.820787,
    -0.975257,
    -0.872491,
    -1.007301,
    -0.833276,
    -0.849782,
    -0.902666,
    -0.731524,
    -0.511592,
    -1.013410,
    -0.516764,
    -2.505268,
    -2.225441,
    -3.676735,
    -2.755141,
    -2.244558,
    -2.651109,
    -2.337679,
    -2.236280,
    -2.403885,
    -2.044104,
    -3.110401,
    -2.384069,
    -1.583110,
    -0.559519,
    0.778561,
    -0.583566,
    -1.117168,
    0.514438,
    1.515548,
    0.098876,
    0.114006,
    0.094694,
    0.058637,
    0.258462,
    -0.097631,
    -17.257609,
    -2.542179,
    -0.587876,
    -9.967301,
    -6.003042,
    -6.601563,
    -16.697873,
    -24.601822,
    -1.040487,
    -4.701809,
    -4.088349,
    -12.425189,
    2.841239,
    -2.718711,
    -2.036790,
    -1.027044,
    2.296592,
    -0.165046,
    -0.059957,
    3.266792,
    1.007273,
    0.118955,
    -1.143065,
    -34.250269,
    -21.442831,
    -29.936307,
    -8.712922,
    -5.754160,
    -8.156960,
    -11.602878,
    -11.844727,
    -16.588062,
    -16.772271,
    -5.032527,
    -1.293990,
    -49.241468,
    -28.354235,
    -38.927116,
    -13.422535,
    -12.615294,
    -19.801192,
    -21.783571,
    -23.147182,
    -28.581570,
    -29.030589,
    -17.265311,
    -16.725759,
    -51.802030,
    -24.965085,
    -35.500337,
    -7.265489,
    -14.016164,
    -12.882767,
    -29.900673,
    -24.892208,
    -29.051551,
    -30.507255,
    -18.981911,
    -21.050225,
    -50.686865,
    -21.534624,
    -30.721557,
    1.280549,
    -11.878734,
    -13.505152,
    -7.483650,
    -24.186545,
    -24.923682,
    -27.476259,
    -16.333297,
    -18.376044,
    -9.749592,
    -4.585936,
    1.928696,
    5.835845,
    0.250077,
    -9.915064,
    -2.939619,
    0.000000,
    -2.794074,
    -3.807489,
    0.000000,
    0.000000,
    8.106061,
    -0.183042,
    0.609295,
    -0.236936,
    0.438741,
    0.840018,
    0.512918,
    -1.601181,
    -2.248895,
    -2.494858,
    -0.014427,
    0.000000,
    -7.116749,
    -3.438428,
    0.000000,
    0.000000,
    -3.438428,
    2.850552,
    -0.919849,
    -1.274875,
    -1.462971,
    -1.013989,
    -0.929834,
    -0.014427,
    2.957256,
    -0.587876,
    -9.967301,
    0.000000,
    -12.453577,
    -6.003042,
    -6.601563,
    0.000000,
    -2.977647,
    1.274804,
    -17.972677,
    0.000000,
    -7.287475,
    -31.741648,
    0.000000,
    0.000000,
    -2.123130,
    16.096375,
    -7.049542,
    -26.304442,
    -5.219886,
    -9.354123,
    -16.661990,
    -15.292804,
    -8.836361,
    -18.541941,
    -12.716806,
    0.000000,
    -4.985575,
    -8.770511,
    -12.949117,
    -10.603107,
    -15.163143,
    -2.415205,
    -9.595157,
    -12.591460,
    -7.008348,
    -12.652221,
    -12.772144,
    3.254044,
    -17.657465,
    -33.202804,
    0.000000,
    0.000000,
    -2.765756,
    -7.460875,
    -14.452915,
    -24.579332,
    -2.599508,
    -0.549942,
    -0.284880,
    2.841239,
    0.935558,
    0.198643,
    -0.144816,
    -0.639070,
    -17.257609,
    -2.542179,
    -5.598053,
    -5.150887,
    -0.482943,
    -0.685428,
    -0.169471,
    8.531034,
    0.000000,
    -0.422018,
    -1.188828,
    1.466709,
    0.531633,
    1.175404,
    -1.465377,
    1.144605,
    2.231084,
    3.877100,
    -1.331132,
    -0.256387,
    -1.997696,
    -0.945501,
    -0.660783,
    3.055669,
    -4.892438,
    -2.901563,
    1.165384,
    -0.739694,
    -1.174847,
    1.197565,
    0.004154,
    -0.779576,
    3.642014,
    0.537513,
    -2.338089,
    -1.301015,
    0.232400,
    -1.058591,
    -0.840913,
    2.035888,
    -1.756158,
    0.113940,
    -2.225086,
    -2.347841,
    -12.882767,
    -13.505152,
    -3.807489,
    -2.939619,
];

const RIDGE_INTERCEPT_C13ALKENE: f64 = 142.261419;
const RIDGE_WEIGHTS_C13ALKENE: [f64; 160] = [
    15.327676, 0.036863, -15.364539, -8.902228, 3.517695, 2.415482, -0.298301, 1.180197, -0.845294,
    1.256994, 0.010845, -1.267838, -0.909779, 61.912067, 0.409286, 9.314202, -2.711772, 5.581025,
    -8.519163, -4.797816, -6.763512, -23.227520, -6.130948, -15.906436, -7.348549, -10.042371,
    -16.669255, -16.169717, -34.548741, 4.253642, 2.689883, -4.109060, -5.439098, -8.176916,
    -6.827872, -14.916899, -10.129518, 0.681917, 13.040396, -13.118683, -23.634499, -50.498695,
    -8.153950, -4.585385, -7.755840, -8.322375, -4.930354, 2.679527, -10.823283, -11.212342,
    9.615115, 4.920064, 1.952801, -1.076456, 12.579025, -23.592678, -23.296037, -19.641123,
    -19.031269, -27.299404, -35.576428, -16.498783, -23.654426, 7.333004, -27.106908, -7.971575,
    -2.275616, 1.533917, -10.587897, 4.443274, -7.612545, -7.738366, -7.217475, 3.795261,
    -8.848267, -8.152029, 6.948535, 10.489452, 1.474465, 0.914126, 13.124096, -31.321288,
    -23.739811, -30.860951, -18.534071, -28.044788, -24.773621, -15.195930, -28.048795, 17.313801,
    -25.159448, -7.222485, -3.063663, 1.696824, -24.172865, 6.801784, -5.963449, -6.352184,
    -6.452376, 5.493405, -5.994345, -7.956448, 12.911572, 5.841124, 3.120984, 1.045583, 12.261436,
    -25.163507, -22.027917, -24.379268, -13.435856, -26.833848, -22.767831, -16.471247, -23.064067,
    8.214822, -22.886821, -4.428612, -0.104252, 6.197487, -8.091866, 3.209640, 0.821385, -2.711772,
    0.000000, 0.311686, -6.646841, -0.375443, 2.003319, -3.632299, 2.598218, -2.274496, 5.747685,
    3.292635, 3.669367, -0.336361, -2.018228, -5.887401, -2.770874, 0.458661, -2.742975, 0.169277,
    -0.296241, -1.519369, 1.315182, -2.897243, -1.792455, 3.933472, -3.369733, -2.420934,
    -6.256157, -6.123915, -8.902228, 3.517695, 2.415482, -0.298301, 1.180197, -4.521692, -5.593379,
    0.145956,
];

const RIDGE_INTERCEPT_C13CARBONYLIMINE: f64 = 219.389965;
const RIDGE_WEIGHTS_C13CARBONYLIMINE: [f64; 160] = [
    -57.627423, -17.861839, -64.741212, -7.778889, 1.511011, 8.740916, 0.136880, -5.595461,
    0.586940, -4.115001, -3.028868, 8.714288, -7.059976, -0.889456, 1.408473, 0.784570, -3.678904,
    -0.218226, -0.218226, 4.567542, 1.602653, -0.280539, 0.511799, -4.594014, -0.853836, -3.385892,
    14.605579, -3.415427, -3.195381, -3.209185, 2.618934, -8.960466, -12.183108, -13.185688,
    -10.683392, -10.740537, -9.743472, -15.473652, -21.194356, -1.465844, 0.000000, -0.869803,
    0.930552, 0.000000, 8.494720, 7.626975, 6.578652, 5.552155, 2.500376, 5.911236, 5.130546,
    3.613006, 2.291922, -0.060508, 0.826063, 6.276032, 6.464899, 4.644859, 4.152663, 4.675366,
    6.018660, 1.157402, 0.336177, -0.035672, 3.821182, -0.153581, 2.046151, 3.288471, -4.876652,
    -14.801299, -1.061319, 2.327297, 1.421785, 2.373932, -3.447874, -0.009018, 1.457506, 3.525178,
    -39.117638, -0.390264, 0.000000, 1.938351, 2.887456, -0.151929, 1.577303, 0.276956, -0.575350,
    -0.356755, 0.802833, 0.672044, 1.492537, -2.940917, -4.533788, -0.024324, -2.941235, 0.638520,
    1.511011, 1.654152, 1.860891, -0.085527, -1.773622, 0.802833, 0.276956, -0.748840, -10.568796,
    -4.251495, 0.276956, -0.575350, -0.658267, 2.438139, -3.587518, 0.638520, 0.722358, -0.664090,
    0.080475, 1.336134, 1.493183, -8.479702, 24.847721, 24.836091, -12.919157, -1.134146,
    -13.062328, -15.931890, 4.567542, 2.425093, -0.761531, -4.362914, -2.006703, -0.044804,
    -0.902708, 0.188981, 1.021290, -4.239729, 4.135125, -0.574065, -1.183092, -1.073942, 0.060749,
    1.294437, -2.814957, -4.078695, 1.938351, 2.887456, -0.151929, 1.577303, -0.761531, -4.362914,
    0.836255, -4.239729, -1.773622, -6.005267, 0.262023, -0.383791, 6.585411, 8.038386, -9.743472,
    -4.302257, -15.110751, -12.608222,
];

const RIDGE_INTERCEPT_C13AROMATIC: f64 = 148.615295;
const RIDGE_WEIGHTS_C13AROMATIC: [f64; 380] = [
    1.844271, -10.313419, 0.126084, -1.918290, 6.829034, 0.234902, -1.741192, -2.075252, -1.273326,
    5.642060, -5.448175, -4.318419, 0.574122, -2.722512, -6.975126, 25.680218, 2.998103, 0.000000,
    8.858644, 37.415677, -3.336556, -1.231228, 0.268227, 8.959537, -0.182581, -1.682301, -3.706264,
    1.877578, 4.477637, -1.329817, 0.000000, 1.421922, -1.748551, -1.336965, -0.832299, 0.847354,
    -5.015256, -1.757106, 20.414897, -12.737985, 0.825918, -7.871342, 22.027463, -13.735709,
    0.258332, -6.772800, 17.990295, -10.321975, 0.715816, -4.986804, 12.782493, -7.208776,
    0.434838, -2.952850, 9.372877, -14.502616, 0.242201, -9.833420, 11.301547, -10.118473,
    0.400703, -5.090843, 1.015092, -8.721264, 0.169856, -4.196550, 6.073294, -11.507708, -0.097379,
    -6.558510, 10.399912, -4.551593, 0.678653, 4.563558, 5.744396, -6.258469, 0.965046, 1.475724,
    24.082443, -12.343909, 1.275142, -4.136040, -4.246575, -0.041215, 0.840059, -1.627167,
    -15.269293, 2.568885, 0.983001, -0.892739, -39.144041, 7.873420, 1.186876, 0.066449, -6.903202,
    -2.718069, 0.446603, 2.884212, -25.633246, 3.510728, 0.455003, 3.854112, -1.630088, 1.437422,
    0.289621, 5.130507, -2.802619, -0.065990, -0.052987, 4.634046, -8.155299, 0.939670, -0.112367,
    3.802687, -5.492131, -2.074082, 0.034791, 3.150316, -1.557625, 0.032094, 0.182554, -1.738195,
    1.863990, -1.070805, 0.532595, 4.494566, 0.340133, 0.356492, -0.340846, -2.107014, 1.851220,
    -1.250952, -0.431725, -1.203081, -2.040594, -1.397962, -0.226572, 0.320256, -14.976630,
    3.032122, -0.371178, -0.065565, 5.987645, 1.197138, -0.498804, -0.356790, 1.643353, 4.304293,
    2.739399, 0.245418, -4.323919, 5.101563, -0.646594, 1.380325, -0.550178, -1.552895, -1.687286,
    -1.243881, 4.322368, 29.451103, 2.647824, 0.973620, 7.195643, -16.468657, 3.931659, 0.342860,
    -11.343599, -8.001293, -3.879290, 2.333116, -8.314414, -12.668992, -0.716252, -8.629269,
    0.510535, -12.596109, 0.461646, -2.123960, 2.188683, -8.759512, -1.614085, -0.157974, 1.336157,
    0.450375, -2.693148, -6.330693, -0.431466, -4.083648, 0.310310, -3.304754, 4.604947, 0.275747,
    1.501301, -0.142229, 0.202555, -1.226944, -0.032722, 0.813308, -1.913281, -2.688097, -0.327409,
    -0.312902, -2.489977, -5.558643, 2.231848, 9.961836, 1.240224, -1.657726, -4.810776, -4.087882,
    5.928188, 0.000000, 0.000000, 0.000000, -8.621893, 0.237479, -1.518483, 0.861226, -2.465608,
    -21.005291, -1.646640, -4.970462, -3.536638, -35.195009, -2.551271, -3.119066, -15.444245,
    -8.912832, 9.919569, 1.053129, -1.299185, 2.059174, -0.058621, -4.246512, 0.248421, -0.327502,
    -3.525705, 0.183261, 0.062166, -5.524360, -0.340312, -1.466015, -0.009185, -1.715480,
    -5.056419, -0.762915, 0.063020, 0.234902, -1.741192, 0.737637, -1.275883, -0.899313, 0.000000,
    4.840211, -2.009365, 7.981138, 0.000000, 3.926277, -0.011549, -0.139523, 0.000000, 23.865853,
    -5.038652, 1.397830, 0.000000, -21.669931, -4.344410, 1.918106, 8.858644, 4.322368, -1.257783,
    3.006179, 0.000000, 0.889811, -1.940520, 1.050194, 0.000000, 0.000000, -2.993790, -1.555604,
    0.000000, 0.000000, -2.818440, -0.576981, 0.000000, 0.000000, -7.162461, -2.225977, 0.000000,
    0.000000, -0.629237, -0.759873, 0.000000, 0.000000, -6.915583, -1.249738, 3.398864, 0.898118,
    -5.511945, -3.104341, 3.271615, 2.051193, -4.284625, 1.748213, -0.899149, -4.859581, -2.480670,
    -1.194077, 3.635520, -6.921747, -4.283715, -3.399612, 3.896443, 0.761541, -5.226694, 1.538458,
    -0.817032, -3.899931, 0.866585, -1.419591, -1.248100, -5.591573, -4.199871, -3.429340,
    -5.791982, -11.919371, 0.000000, 0.000000, 1.020391, 1.384931, -0.950570, -0.111228, 0.384850,
    0.346435, 0.540430, -0.267719, 0.548614, 0.139425, 1.610496, 1.216985, -0.632057, 0.866242,
    -0.010078, 0.216013, -0.669234, -0.483110, -0.376018, -0.796633, 0.957901, 0.113974, 0.505274,
    -0.011598, 0.287716, -0.579695, 0.326439, -0.295267, -0.227570, -0.397011, 1.009438, -0.289203,
    0.904089, -0.082238, 0.291150, 0.404188, -0.134960, 0.553930, 0.092980, -0.383890, 1.172489,
    0.516056, 0.685504, -0.779021, 0.617775, 0.195733, -0.045860, -0.703141, -0.547782, -0.521225,
    0.945930, 1.598537,
];

const RIDGE_INTERCEPT_C13SP: f64 = 117.096770;
const RIDGE_WEIGHTS_C13SP: [f64; 80] = [
    8.481952, -8.481952, 0.000000, 0.000000, 0.000000, 5.000653, -5.000653, 13.285498, -1.690652,
    -1.460806, -6.741364, -4.123700, -9.996704, -16.191742, -5.606918, -7.174792, -3.987986,
    -7.146411, -10.096692, -7.383247, -7.217474, 0.000000, 0.179235, -10.432092, -3.701148,
    -11.774064, -14.434280, -7.447498, -14.222545, 0.000000, 14.398130, 7.791100, -10.708493,
    -42.653813, -21.286749, -3.106505, 1.328861, 7.274856, -2.960571, 2.509508, 3.736474, 0.333680,
    -2.471232, 0.554272, -2.104051, -4.647844, 0.967854, -3.984714, -3.087940, -2.556903,
    -2.867731, -0.336126, -5.000653, -3.481299, -5.000653, -3.481299, 1.526405, -2.479992,
    -0.599319, -10.301719, -9.825117, 0.000000, 0.000000, 0.000000, -5.741963, -4.266393, 0.741310,
    -2.479992, 0.527620, -0.727163, -2.361777, 0.090073, -0.186787, 0.934150, -31.173077, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000,
];

const RIDGE_INTERCEPT_H1SP3CH: f64 = 8.727206;
const RIDGE_WEIGHTS_H1SP3CH: [f64; 358] = [
    0.000000, 6.680522, 2.373326, -3.115597, 6.157386, -4.681276, -0.033432, -0.892207, 0.399313,
    0.227927, -0.090973, 0.190672, 0.059938, 0.000000, 0.059938, -0.020614, -0.042813, 0.146499,
    0.243707, -0.076078, -0.035267, -1.479085, -1.528446, -1.542521, -1.161735, -2.840212,
    -0.595509, -2.029282, -2.084163, 0.000000, -0.684136, -1.155584, -0.681292, -0.648071,
    0.000000, -0.541735, -2.286233, -0.841557, -0.947642, -0.811884, -0.664944, -0.451600,
    -0.893357, -1.416635, -1.315575, -1.198995, -0.822142, -0.238960, -0.498614, -1.173961,
    -1.582187, -1.678743, -1.313275, -1.822052, -1.795642, -4.474886, -5.353511, -0.115799,
    -0.096084, -0.014006, 0.306604, 0.105026, 0.032152, 0.187453, 0.146730, 0.227539, 0.133242,
    0.064127, 0.137030, 0.181625, 0.118822, 0.632179, 0.149953, 0.275714, 0.046657, 0.103506,
    0.279894, 0.239775, 0.150069, 0.129454, 0.209676, 0.085210, 0.236351, 0.605560, 0.404076,
    0.129359, 0.293695, 0.397918, 0.395423, 0.213486, 0.266728, 0.226837, 0.031894, -0.454186,
    -0.554573, -0.583018, -0.128047, -0.511946, -0.250062, 0.317689, -0.246043, 0.191656,
    -0.143196, -0.236864, -0.191345, -0.035988, -0.041396, 0.007166, 0.102171, 0.027247, 0.107605,
    0.063562, 0.078230, 0.211634, 0.111160, 0.125874, 0.050646, 0.049346, 0.037814, 0.214229,
    0.118283, 0.013948, 0.027250, 0.034297, -0.002190, 0.060550, 0.037311, 0.029723, 0.051553,
    -0.005421, 0.131687, 0.136214, 0.169610, 0.042762, 0.097420, 0.130219, 0.145911, 0.112178,
    0.105758, 0.119643, -0.026373, -0.024725, 0.013128, 0.019799, 0.014776, -0.004822, 0.004002,
    -1.049808, -0.236725, -0.450930, 0.000000, -0.269804, -0.152864, -0.426792, -0.964837,
    -0.070348, -0.365328, -0.303256, 0.000000, -0.098326, -0.174638, -0.163195, -0.118063,
    0.146004, -0.008106, -0.201907, 0.118996, -0.095063, -0.090513, -0.288119, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, -2.363171, -1.325271, -1.993943, -0.686257, -0.607446, -0.517669, -0.122748,
    -1.068751, -1.025888, -1.270378, -0.761162, -0.479167, -2.747124, -1.387734, -1.926893,
    -0.609934, -0.660708, -1.161073, -0.476836, -1.374440, -1.260908, -1.582058, -1.191079,
    -1.026716, -2.580294, -1.056422, -1.570084, 0.122231, -0.314033, 0.000000, -0.713690,
    -1.174502, -0.882287, -1.261009, -0.887972, -0.780350, 0.000000, -0.620544, 0.017346, 0.517430,
    0.000000, -0.239008, -0.183660, 0.000000, 0.000000, -0.152864, 0.000000, 0.000000, 0.208116,
    0.564154, -0.038618, 0.163338, -0.145924, 0.151365, -0.117126, 0.109466, 0.078577, 0.096785,
    0.056490, 0.000000, 0.000000, -0.450930, 0.000000, 0.000000, -0.450930, 0.000000, 0.087282,
    0.000000, 0.092068, -0.083215, 0.019173, 0.056490, -0.272101, -0.450930, 0.000000, 0.000000,
    -0.583986, -0.269804, -0.152864, 0.000000, -0.096159, 0.302207, -0.728999, 0.000000, -1.313275,
    0.000000, 0.000000, 0.000000, -0.405272, 0.214731, -1.264539, 0.000000, -0.082547, -0.389727,
    -1.542973, 0.000000, -0.437040, -1.049957, -0.360246, 0.000000, -0.519202, -1.128181,
    -0.445960, 0.000000, -0.874868, -0.600297, -0.364540, 0.000000, -0.173265, -0.429897,
    -0.602385, 0.000000, -0.676408, -1.102667, 0.000000, 0.000000, -0.419796, -0.940246, -1.598264,
    0.000000, -0.142563, -0.061430, 0.029798, -0.098326, -0.035105, 0.020610, -0.015514, -0.259322,
    -1.049808, -0.236725, -0.240722, -0.129565, -0.366409, -0.143508, -0.097007, 0.410245,
    0.000000, -0.299751, 0.265953, 0.172174, 0.463393, -0.224554, 0.053967, -0.079219, 0.000000,
    -0.416810, -0.072435, 0.093779, 0.092388, -0.179567, -0.004609, 0.029469, 0.120834, -0.217920,
    0.078914, 0.141575, -0.062031, 0.099447, 0.019948, -0.052653, -0.343623, 0.031860, -0.206314,
    0.004393, -0.063419, 0.066447, 0.005889, -0.161719, 0.471184, 0.039303, -0.138017, -0.479079,
    -0.043872, 0.000000, -0.152864, -0.183660,
];

const RIDGE_INTERCEPT_H1ALKENECH: f64 = 5.939465;
const RIDGE_WEIGHTS_H1ALKENECH: [f64; 160] = [
    0.000000, 0.650984, -0.650984, 0.000000, 0.152482, 0.103248, 0.041521, -0.021715, 0.275536,
    0.097851, -0.080573, -0.017278, -0.031658, 0.000000, -0.201825, -0.083471, -0.208658,
    -0.083529, -0.661175, -0.670838, -0.024856, -0.611594, 0.176678, 0.491925, 0.127889, -0.203612,
    -0.104064, -0.022038, -0.232216, 0.338988, -0.003527, -0.277352, 0.865293, 0.433700, 0.410165,
    0.195365, 1.241070, 0.721944, -0.088135, -0.276073, 0.070843, 0.296777, 0.010900, 0.127361,
    -0.544858, -0.395986, -0.082017, 0.428049, -0.001380, 0.139579, 0.146316, 0.633712, 0.196455,
    0.225802, -0.241619, -0.722944, -1.052906, 0.000000, 0.625467, -0.005601, -0.366947, 0.603339,
    -0.399538, 0.223912, 0.000000, 0.008437, 0.210237, 0.000000, 1.008279, 0.814361, 0.257736,
    -0.385676, -0.333452, 0.141300, -0.366456, 1.029658, -0.080505, 0.134045, -0.086886, 0.231773,
    0.050584, -0.494966, -0.594787, -0.755535, 0.582775, -0.693726, 0.433337, -0.190209, 0.000000,
    0.000000, 0.000000, 0.050777, 0.330110, 0.548375, 1.256656, 0.099847, -0.377310, -0.217986,
    -0.084363, 0.223094, 0.046805, -0.056180, 0.192639, 0.585052, 0.361792, 0.298750, 0.301747,
    -0.447578, -0.879342, -0.193951, -0.225705, -0.544050, -0.303914, 0.203124, -0.413467,
    1.001061, -0.220115, 0.235256, 0.385444, 0.608130, 0.306784, 0.532255, 0.679885, -0.208658,
    0.000000, 0.470674, 0.076798, 0.309360, -0.075182, 0.047495, 0.242474, 0.088586, 0.450376,
    -0.782384, -0.146327, -0.359960, 0.428943, -0.455027, 0.212368, 0.023045, 0.122725, 0.009984,
    -0.319939, 0.571176, -0.059370, -0.467479, -0.063810, 0.816890, 0.051978, 0.674449, 0.155333,
    0.395583, 0.000000, 0.152482, 0.103248, 0.041521, -0.021715, 0.252151, 0.185711, 0.297505,
];

const RIDGE_INTERCEPT_H1AROMATICCH: f64 = 7.566304;
const RIDGE_WEIGHTS_H1AROMATICCH: [f64; 380] = [
    -0.271337, 0.129403, -0.393790, -0.118214, 0.000000, 0.059756, 0.000000, 0.195000, 0.145493,
    0.577196, -0.540190, 0.015138, 0.140851, 0.309967, -0.145341, 0.212627, 0.031428, 0.000000,
    0.000000, 0.000000, -0.068154, -0.155840, -0.004417, -0.002293, -0.168961, -0.322514,
    -0.171253, -0.285948, 0.172351, 0.105026, 0.000000, 0.188632, -0.110039, 0.046332, -0.015938,
    0.026749, -0.125134, 0.332117, 0.000000, -0.512505, -0.126890, -0.356039, 0.000000, -0.446578,
    -0.093010, -0.304294, 0.000000, -0.362114, -0.013246, -0.268347, 0.000000, -0.216743,
    -0.000707, -0.087705, 0.000000, -0.702642, -0.247559, -0.534139, 0.000000, -0.458326,
    -0.095121, -0.231678, 0.000000, 0.198106, -0.037850, -0.199999, 0.000000, -0.087979, -0.036631,
    -0.228571, 0.000000, 0.784092, 0.206077, 0.292223, 0.000000, 0.085959, 0.038359, -0.058791,
    0.000000, -0.255389, 0.000539, -0.184746, 0.000000, 0.011069, -0.030442, -0.068285, 0.000000,
    0.169067, -0.061715, -0.002598, 0.000000, 0.327028, -0.122476, -0.010225, 0.000000, 0.270521,
    0.121729, 0.179537, 0.000000, 0.289701, 0.113369, 0.186790, 0.000000, 0.473088, 0.129683,
    0.195041, 0.000000, 0.550976, 0.124748, 0.190532, 0.000000, 0.606626, 0.090815, 0.158901,
    0.000000, 0.453350, 0.127780, 0.214521, 0.000000, -0.055043, -0.059708, -0.042329, 0.000000,
    0.508091, 0.183095, 0.186019, 0.000000, -0.202617, -0.112341, -0.103105, 0.000000, -0.070376,
    -0.047689, -0.080736, 0.000000, 0.161031, 0.003161, -0.037427, 0.000000, 0.097967, -0.029561,
    0.015063, 0.000000, -0.046286, 0.030708, -0.086620, 0.000000, 0.022445, 0.199371, -0.096068,
    0.000000, 0.285362, 0.039327, 0.060097, 0.046075, 0.000000, 0.000000, -0.102881, -0.056763,
    0.000000, -0.232419, -0.377388, 0.359855, -0.099923, 0.000000, 0.000000, 0.000000, -0.050000,
    -0.271337, 0.129403, -0.575029, -0.071935, -0.190265, -0.098082, 0.038835, 0.000000, -0.091905,
    0.000000, 0.153075, 0.000000, -0.156578, 0.000000, 0.096460, 0.000000, -0.125062, 0.000000,
    -0.163716, 0.147345, -0.026808, -0.413642, 0.147345, -0.011129, 0.222752, 0.055271, -0.203505,
    0.000000, 0.177410, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.519186, -0.048637,
    0.126525, 0.058009, 0.063775, 0.014326, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.341202, 0.204003, 0.138676, 0.000000, 0.015856, -0.219390,
    0.030246, 0.000000, 0.216779, 0.212627, 0.000000, 0.000000, -0.068020, 0.246703, 0.207637,
    -0.002119, -0.089300, -0.099923, 0.338636, 0.300081, 0.000000, 0.000000, 0.072940, 0.000000,
    -0.456410, -0.299686, 0.003206, -0.214890, 0.028349, 0.000000, 0.000000, 0.059756, 0.000000,
    0.195000, 0.026380, 0.032352, 0.000000, 0.516015, -0.102544, 0.096427, 0.000000, 0.112761,
    0.066898, 0.076275, 0.000000, 0.309967, -0.073623, 0.054779, 0.000000, 0.212627, 0.031428,
    0.270238, 0.000000, -0.056763, 0.111697, 0.199599, 0.000000, 0.000000, -0.325867, -0.095982,
    0.000000, 0.000000, 0.000000, 0.317941, 0.000000, 0.000000, 0.000000, -0.034765, 0.000000,
    0.000000, 0.000000, 0.311371, 0.000000, 0.000000, 0.000000, -0.010177, 0.000000, 0.000000,
    0.000000, 0.017240, 0.000000, 0.118308, -0.083507, 0.000000, -0.168639, 0.002021, 0.000000,
    0.064732, -0.098014, 0.000000, -0.011955, -0.068426, 0.000000, -0.257485, -0.229605, 0.000000,
    0.025098, -0.063052, 0.000000, 0.002275, -0.084151, 0.000000, -0.144623, -0.310551, -0.170196,
    -0.046116, 0.144647, 0.205203, -0.141669, -0.141540, 0.000000, 0.000000, 0.118876, 0.158400,
    0.067248, 0.086593, -0.001423, 0.073402, 0.107623, -0.052334, 0.024580, 0.027154, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, -0.210475, -0.042508, 0.014969, -0.012905, -0.091057,
    0.029039, -0.145054, -0.054643, -0.075207, -0.007890, 0.019054, 0.062684, -0.007140, -0.039895,
    0.088305, 0.011329, -0.072198, 0.054425, 0.000302, -0.019717, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.008419, -0.032811, -0.164999, 0.000000, 0.009179, 0.003885,
    -0.031942, 0.000000, -0.053152, 0.066510, 0.125066,
];

const RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH: f64 = 7.179733;
const RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH: [f64; 80] = [
    0.000000, -1.087672, 1.087672, -0.143272, -0.300517, 0.000000, 0.000000, 0.000000, -0.011613,
    0.103440, 0.415992, 0.223187, -0.110070, -0.662731, 0.592434, 0.582023, 0.000000, 0.363959,
    -0.287432, 0.000000, 0.000000, 0.039090, 0.000000, 0.000000, -0.182362, 0.000000, 0.000000,
    0.108477, -0.021876, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.110049, 0.332279, 0.424941, 0.342338, 0.365313, -1.974253, -0.130096, 0.176444, 0.027590,
    0.000000, 0.388483, 0.362279, 0.000000, -0.117651, -0.340691, 0.013499, -1.087672, 0.000000,
    -1.087672, 0.000000, -0.206765, 0.000000, 0.000000, 0.000000, 0.000000, 0.592434, 0.582023,
    1.030577, -0.880906, 0.000000, -0.206765, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.274859, 0.147214, -0.025340, -0.110070, -0.045212,
];
