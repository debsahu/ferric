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
            Self::C13Sp3 | Self::H1Sp3CH => 486,
            Self::C13Aromatic | Self::H1AromaticCH => 478,
            Self::C13Alkene | Self::H1AlkeneCH => 188,
            Self::C13CarbonylImine => 168,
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
                    match u_cdeg {
                        1 => n_adj_c_1deg += 1,
                        2 => n_adj_c_2deg += 1,
                        3 => is_alpha_to_3deg = true,
                        4 => n_adj_c_4deg += 1,
                        _ => {}
                    }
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

            // R9b-1 Fix 3 (456..472): 6-ring alpha,beta-unsaturated lactone/pyrone/coumarin/pyridone
            // detected via general 6-ring membership WITHOUT requiring `env.aromatic[co] == true`.
            if in_6 {
                let rd = heavy_ring_distances(env, idx, 4);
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
                    // R9c-1 Fix 2 (472..478): distinguish 2-pyrone/coumarin vs 4-pyrone.
                    if has_any_ring_o {
                        let adj_to_ring_o = nbs.iter().any(|e| env.atoms[e.to].element == "O");
                        let d_to_ring_o = (0..n)
                            .filter(|&u| rd[u] <= 3 && env.atoms[u].element == "O")
                            .map(|u| rd[u])
                            .min()
                            .unwrap_or(9);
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
const RIDGE_INTERCEPT_C13SP3: f64 = 213.416986;
const RIDGE_WEIGHTS_C13SP3: [f64; 486] = [
    100.141474,
    56.292619,
    -32.397105,
    -124.036988,
    105.152790,
    -83.419742,
    -3.540577,
    -17.359422,
    0.476198,
    3.487660,
    0.812674,
    2.894924,
    -0.085190,
    0.012322,
    -0.085190,
    0.532908,
    1.968560,
    -0.692568,
    0.417931,
    -0.518001,
    -1.130985,
    -25.815067,
    -25.566448,
    -23.303143,
    -27.289803,
    -51.788121,
    -23.641377,
    -43.817537,
    -49.612759,
    0.000000,
    -14.932280,
    -15.911378,
    -20.056300,
    -26.423920,
    0.000000,
    -14.037607,
    -51.557292,
    -30.068677,
    -21.222125,
    -14.628126,
    -16.547361,
    -18.064806,
    -14.877293,
    -26.893836,
    -21.985542,
    -28.574859,
    -25.972154,
    -3.271128,
    -16.664904,
    -23.948927,
    -40.407197,
    -50.488162,
    -66.400397,
    -45.665468,
    -31.348809,
    -86.825425,
    -101.383877,
    3.617017,
    2.820356,
    2.574038,
    2.652100,
    3.102773,
    3.800108,
    3.591439,
    3.545790,
    2.552941,
    1.986756,
    -1.627685,
    4.113062,
    3.453491,
    5.322299,
    6.452769,
    2.876672,
    3.568249,
    3.369081,
    2.489990,
    2.317742,
    2.323588,
    2.546741,
    3.477733,
    2.651101,
    2.655643,
    4.309315,
    5.394993,
    1.872324,
    0.084172,
    1.646753,
    2.018527,
    3.841695,
    5.920437,
    4.044550,
    4.429667,
    1.807485,
    -1.822875,
    -2.785141,
    3.862646,
    -3.893046,
    -3.663103,
    -3.489745,
    0.000000,
    1.551140,
    -17.632072,
    -2.333294,
    -1.946177,
    9.181911,
    -1.193679,
    -0.755232,
    -0.537262,
    -0.418446,
    -1.030383,
    -1.080620,
    -0.831933,
    -1.020689,
    -0.903227,
    -0.857060,
    -0.712952,
    -0.597184,
    -0.706652,
    -0.500322,
    -0.263636,
    -0.830209,
    -0.299364,
    -2.372510,
    -2.162714,
    -3.495926,
    -2.600064,
    -2.023639,
    -2.362785,
    -2.028881,
    -1.993934,
    -2.479132,
    -1.934518,
    -2.719751,
    -1.991925,
    -1.392764,
    -0.547950,
    0.750885,
    -0.440015,
    -0.868304,
    0.819345,
    1.287152,
    0.114190,
    0.063819,
    0.094035,
    0.058637,
    0.279099,
    -0.055434,
    -14.377698,
    -3.318257,
    -1.153124,
    -7.915442,
    -5.213115,
    -6.500431,
    -16.040141,
    -19.286315,
    -0.681260,
    -4.035298,
    -8.109626,
    -18.715447,
    2.009517,
    -2.568679,
    -2.299525,
    -0.401411,
    3.346809,
    0.149508,
    1.906702,
    3.067886,
    1.859856,
    -0.152548,
    -0.978013,
    -34.219887,
    -19.289714,
    -27.581606,
    -7.299906,
    -3.221704,
    -7.292945,
    -9.508358,
    -11.645376,
    -16.485549,
    -14.747199,
    -8.243480,
    -4.005860,
    -49.351377,
    -25.534006,
    -35.917888,
    -11.638303,
    -11.635573,
    -17.135076,
    -20.806756,
    -21.148689,
    -27.812797,
    -27.019464,
    -20.161216,
    -18.684740,
    -50.461887,
    -21.959629,
    -32.290592,
    -6.733229,
    -13.774353,
    -12.686363,
    -29.205944,
    -22.255432,
    -25.877302,
    -27.032939,
    -19.818378,
    -21.814206,
    -35.688971,
    -18.556362,
    -27.572336,
    1.722511,
    -11.775568,
    -13.373778,
    -6.879338,
    -21.964780,
    -7.148230,
    -24.630693,
    -3.565048,
    -7.052486,
    -7.928438,
    -6.511459,
    -1.304051,
    1.244223,
    -3.664122,
    -7.430987,
    -0.618437,
    0.000000,
    -3.797976,
    -2.702455,
    0.000000,
    0.000000,
    0.749223,
    -7.378880,
    0.161479,
    -0.658188,
    0.109657,
    0.945617,
    0.397834,
    -1.551314,
    -1.976056,
    -2.198494,
    2.513144,
    0.000000,
    -7.230441,
    -1.838125,
    0.000000,
    0.000000,
    -1.838125,
    0.685001,
    0.504489,
    -6.350960,
    -1.481390,
    -0.492758,
    -1.125469,
    2.513144,
    2.103648,
    -1.153124,
    -7.915442,
    0.000000,
    -10.479675,
    -5.213115,
    -6.500431,
    0.000000,
    -1.166902,
    1.200837,
    -17.240978,
    0.000000,
    -6.462306,
    -29.969045,
    0.000000,
    0.000000,
    -1.566837,
    16.105453,
    -5.948824,
    -24.534327,
    -4.163740,
    -7.376921,
    -14.474877,
    -15.255052,
    -8.054386,
    -17.162622,
    -11.544882,
    0.000000,
    -5.892068,
    -10.348109,
    -17.061117,
    -3.914664,
    -3.280524,
    1.740225,
    -6.582357,
    -14.444183,
    -6.313768,
    -10.709055,
    -11.216014,
    2.397950,
    -16.477532,
    -29.360569,
    0.000000,
    0.000000,
    -2.087311,
    -5.960672,
    -12.999863,
    -23.268125,
    -1.563413,
    0.154878,
    -0.554842,
    2.009517,
    0.933313,
    0.319401,
    -0.254905,
    -0.915282,
    -14.377698,
    -3.318257,
    -7.411835,
    -4.199119,
    -1.157523,
    0.511750,
    -0.590626,
    10.415191,
    0.000000,
    -0.020441,
    -1.094610,
    4.418470,
    0.052568,
    2.046932,
    -0.811919,
    1.965615,
    -2.931364,
    5.619509,
    -1.452228,
    0.245647,
    0.112098,
    -1.194582,
    -0.803821,
    2.769963,
    -1.524836,
    -3.243238,
    0.832283,
    -1.309180,
    -1.798336,
    0.824006,
    -0.492058,
    0.295426,
    2.721802,
    0.632198,
    -2.774664,
    -0.684829,
    -0.161534,
    -0.692890,
    -0.145670,
    2.906840,
    0.986007,
    0.383183,
    -1.743359,
    -3.153056,
    -12.686363,
    -13.373778,
    -2.702455,
    -0.618437,
    -1.838125,
    0.685001,
    -7.915442,
    -2.702455,
    0.000000,
    -1.983202,
    -0.788389,
    -5.295327,
    4.904599,
    7.255004,
    5.605411,
    7.641381,
    3.495147,
    3.850810,
    2.602972,
    2.356222,
    1.089239,
    2.405384,
    3.028752,
    3.302486,
    -1.456227,
    0.534888,
    1.731779,
    4.172565,
    -16.748083,
    -14.697950,
    -12.581466,
    -9.427237,
    1.952361,
    2.262801,
    2.527246,
    1.741569,
    2.581119,
    3.292269,
    3.146086,
    6.392833,
    -0.765235,
    0.236015,
    -0.244045,
    4.864411,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    2.484477,
    3.651279,
    2.328062,
    1.347922,
    2.547710,
    2.502104,
    1.829889,
    6.250878,
    -1.569814,
    -0.927397,
    1.209809,
    4.480342,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.067448,
    0.151251,
    0.027427,
    -0.074814,
    -0.790717,
    3.027897,
    0.968451,
    0.665770,
    -1.532457,
    -2.013449,
    -1.998861,
    4.361722,
    2.095379,
    -0.129559,
    -4.664948,
    -5.647060,
    -10.640215,
    -1.166597,
    3.679740,
    4.575309,
    8.326801,
    -7.148230,
    -15.418610,
    1.990522,
    3.226304,
    2.737251,
    2.484621,
    7.997452,
    1.004687,
    -7.148230,
    0.000000,
    3.173240,
    2.705800,
    1.828386,
    1.018499,
    5.433793,
    0.594676,
    0.827720,
    -3.286518,
    1.725715,
    0.069316,
    -0.460795,
    -0.708234,
    1.609292,
    1.154468,
    0.122757,
    -1.556438,
    1.990522,
    2.140520,
    0.550144,
    -5.355328,
    1.610505,
    0.012897,
    3.045343,
    2.036946,
    0.488613,
    3.768431,
    7.680511,
    4.574429,
    -0.741061,
    -5.359388,
    -6.656730,
    0.000000,
    -1.787938,
    -5.864040,
    0.000000,
    1.239919,
    3.045343,
];

const RIDGE_INTERCEPT_C13ALKENE: f64 = 142.177843;
const RIDGE_WEIGHTS_C13ALKENE: [f64; 188] = [
    15.357763, 0.008885, -15.366648, -8.687733, 3.696675, 2.582830, -0.133806, 1.320104, -1.225312,
    1.265378, -0.010410, -1.254968, -1.434781, 61.454363, 0.560808, 8.368118, -2.820832, 6.054289,
    -8.475530, -4.697862, -6.155350, -23.097908, -6.083153, -15.974070, -7.549765, -9.778090,
    -16.742033, -15.865852, -34.378291, 4.040069, 2.243952, -4.052908, -5.956281, -7.474169,
    -6.418347, -15.143774, -9.722745, 0.560375, 12.970584, -13.115387, -23.587152, -50.509439,
    -8.228596, -4.297598, -7.739922, -8.248837, -4.817594, 2.748439, -10.791665, -11.195165,
    10.517971, 2.631179, 2.840470, -0.170321, 11.820766, -23.950912, -23.605427, -19.926268,
    -19.261626, -26.925185, -35.280242, -16.464381, -23.172804, 6.686944, -27.200240, -7.982367,
    -2.249217, 1.487715, -10.421971, 3.869196, -7.595967, -7.658886, -7.186939, 3.870021,
    -8.953201, -8.435481, 8.374739, 6.618544, 2.500637, 1.777036, 12.556044, -31.346564,
    -23.905735, -31.024296, -18.766293, -27.995069, -24.752493, -15.025055, -28.206813, 16.422426,
    -25.158859, -7.065139, -2.987201, 1.803912, -24.051526, 6.301980, -5.966488, -6.323164,
    -6.337351, 5.510694, -5.990954, -7.779876, 13.595014, 6.017041, 3.832761, 1.517993, 11.850556,
    -25.371188, -22.051688, -26.833731, -13.672707, -26.626824, -22.711782, -16.404745, -23.518781,
    7.350210, -22.879219, -4.458910, -0.052759, 6.067952, -8.031672, 3.074534, 0.613059, -2.820832,
    0.000000, -0.770359, -7.557289, -0.660881, 2.239380, -3.651565, 2.784534, -2.981588, 6.241931,
    0.878032, 3.965674, 0.793427, -0.651942, -5.833970, -2.724815, 0.347495, -2.694273, 0.098045,
    -0.773103, -0.672712, 1.198349, -2.860348, -1.702474, 3.290394, -1.923608, -0.403873,
    -7.172968, -3.484587, -8.687733, 3.696675, 2.582830, -0.133806, 1.320104, -4.267017, -5.750627,
    0.225499, 3.252173, 0.923061, -3.297202, -1.367997, 0.000000, 1.923620, -1.045588, 2.623937,
    -1.923608, -0.403873, 2.315015, -5.306535, -0.371057, 0.123878, -1.765998, 1.541468, -1.725721,
    -1.059229, 0.473482, -0.001606, -3.980922, -0.175434, -1.350290, 0.946418, -0.243134, 0.018604,
    0.000000, -0.040718,
];

const RIDGE_INTERCEPT_C13CARBONYLIMINE: f64 = 205.707051;
const RIDGE_WEIGHTS_C13CARBONYLIMINE: [f64; 168] = [
    -32.998815, 7.176476, -39.714546, -6.032594, -10.922385, 8.632450, -0.201112, -5.642810,
    0.272822, -4.746982, -3.317734, 8.795005, -7.032427, -0.693680, 1.441015, 0.808073, -4.816340,
    -3.034229, -3.034229, 1.846327, 0.045542, -1.846060, -1.046231, -6.305370, -1.901336,
    -4.470641, 9.657628, -9.016868, -8.793706, -7.767849, -2.760924, -14.247473, -17.465372,
    -18.484338, -15.916690, -16.095910, -12.080833, -21.164747, -26.616442, -6.840760, 0.000000,
    -1.399895, 0.398217, 0.000000, 8.410467, 7.544640, 6.487112, 5.462266, 2.406352, 5.814286,
    5.031656, 3.364108, 2.067707, -0.220307, 0.643602, 6.193382, 6.381797, 4.554363, 4.058753,
    4.587206, 5.934242, 1.085966, 0.278489, -0.096742, 3.729480, -0.237067, 1.971331, 3.206081,
    -5.132858, -14.415356, -1.183523, 2.321356, 1.467607, 2.421037, -3.428823, 0.189094, 1.494283,
    3.530511, -36.350041, -0.327932, 0.000000, 1.961332, 3.074674, 0.153175, 1.741444, 0.386161,
    -1.297789, -0.077483, 0.925908, -0.125868, 1.746718, -2.820169, -4.490730, 0.039442, -2.860014,
    0.721811, -10.922385, 1.716432, 1.888824, -0.027326, -1.159687, 0.925908, 0.386161, -0.641681,
    -11.136195, -4.066767, 0.386161, -1.297789, -0.745961, 2.330615, -3.619152, 0.721811, 0.721637,
    -1.117340, 0.204272, 0.991473, 1.503901, -8.228856, 24.718377, 25.036443, -13.023031,
    -1.040296, -13.762257, -16.074890, 1.846327, -1.365577, -2.613264, -6.174956, -1.988192,
    -0.042788, -0.915014, 0.225472, 1.026135, -6.371978, 4.127367, -0.568151, -1.187109, -1.007786,
    -1.001678, 1.431524, -2.822101, -4.072954, 1.961332, 3.074674, 0.153175, 1.741444, -2.613264,
    -6.174956, 0.825706, -6.371978, -1.159687, -4.872907, 0.276269, -0.376909, 7.566322, 8.749403,
    -12.080833, -4.270361, -15.269208, -12.809207, -10.922385, -36.618226, -26.087697, -3.550946,
    -2.481648, 2.043318, 1.763253, -0.312118,
];

const RIDGE_INTERCEPT_C13AROMATIC: f64 = 148.457615;
const RIDGE_WEIGHTS_C13AROMATIC: [f64; 478] = [
    1.867916, -9.906108, -0.044306, -1.919175, 6.876368, 0.246159, -1.358691, -0.837103, -1.281334,
    3.994737, -5.576241, -3.504390, 0.718549, -5.053586, -7.216445, 25.231460, 1.950319, 0.000000,
    4.333244, 39.723717, -3.151056, 1.883125, -0.087268, 5.239211, 0.259031, -6.174249, -1.643869,
    1.708673, 2.699405, -1.406647, 0.000000, 1.125695, -2.151043, -1.784022, -1.206480, 1.377192,
    -1.008513, -1.781434, 20.075388, -12.748302, 0.879018, -7.908250, 21.757174, -13.761935,
    0.262383, -6.813081, 17.596957, -10.357629, 0.684942, -5.007306, 10.636993, -6.838420,
    0.404578, -2.987528, 9.352951, -14.560766, 0.216001, -9.846220, 11.018280, -10.318910,
    0.388898, -5.217095, 1.110332, -8.895861, 0.068721, -4.435301, 5.866406, -11.486361, -0.079386,
    -6.480965, 10.203226, -4.468229, 0.649319, 4.634213, 5.493664, -6.328363, 0.935942, 1.454791,
    23.856663, -12.362247, 1.268536, -4.141251, -4.474760, -0.064520, 0.826944, -1.632966,
    -15.536037, 2.544384, 0.985810, -0.904923, -39.308832, 7.850670, 1.165847, 0.121549, -7.151171,
    -2.755470, 0.403088, 2.928197, -25.765905, 3.548242, 0.439661, 3.860991, -0.073186, 1.884678,
    0.364923, 5.125891, -1.196334, 0.452650, -0.043422, 4.625458, -6.604631, 1.368880, -0.085128,
    3.809315, -3.324267, -1.847741, 0.054024, 3.112671, -1.853631, -0.023478, 0.176231, -1.781913,
    1.534970, -1.100948, 0.524081, 4.431442, 0.043814, 0.334024, -0.342062, -2.129373, 1.674923,
    -1.298159, -0.454054, -1.213061, -2.272594, -1.414345, -0.250107, 0.331034, -15.224131,
    3.002103, -0.391121, -0.075616, 6.595623, 1.035734, -0.306189, -0.367690, 1.869634, 3.898662,
    2.902740, 0.248020, -4.457110, 5.035214, -0.668009, 1.388879, -0.515136, -1.445882, -1.633268,
    -1.150951, 6.189157, 27.576949, 2.206907, 0.364185, 4.226658, -9.559245, 3.720626, 1.636014,
    -11.620461, -8.000809, -2.861513, 2.383181, -3.747224, -5.976831, -4.932688, -11.138129,
    -1.832903, -5.632449, -1.993268, -0.712458, 1.718752, -8.285967, -1.582666, -0.340012,
    0.520108, -0.010146, -2.469398, -7.757839, 0.200511, -3.840212, -0.698513, -2.932753, 3.725760,
    0.517704, 1.516124, 3.892602, -3.316995, -3.864702, -2.100156, 0.495281, -0.235293, -3.228343,
    0.480261, -0.934159, -2.043248, -5.329588, 2.170229, 10.131319, 1.825198, -1.451680, -4.854734,
    -5.596518, 5.403618, 0.000000, 0.000000, 0.000000, -6.347535, 1.621951, -1.320697, 1.737207,
    -2.672040, -22.015517, -3.149111, -4.939221, -2.752031, -36.264241, -1.802157, -2.188521,
    -15.854114, -9.118712, 10.441394, 0.125426, -3.007003, -1.654983, -4.113779, -7.964624,
    4.012969, -1.891822, -2.261764, 0.887783, 0.294701, -2.836454, -0.329694, -2.113195, 0.031678,
    -1.731664, -5.834408, -1.346685, -0.155796, 0.246159, -1.358691, -0.399535, -1.451446,
    -0.780231, 0.000000, 6.325480, -3.149090, 7.816031, 0.000000, 3.228833, 0.440850, -0.275097,
    0.000000, 21.986571, -1.365384, 1.681101, 0.000000, -19.320937, -0.934960, 1.748495, 4.333244,
    6.189157, -0.356234, 3.663843, 0.000000, -0.533676, -1.757114, 1.094508, 0.000000, 0.000000,
    -2.846970, -1.556162, 0.000000, 0.000000, -2.853294, -0.566571, 0.000000, 0.000000, -3.629421,
    -2.041709, 0.000000, 0.000000, 1.044896, -0.583680, 0.000000, 0.000000, -3.925308, -0.803606,
    1.177913, 1.320305, -5.231785, -4.081469, 3.101866, 1.954684, -3.370322, 1.503307, -0.638067,
    -4.743869, -2.374621, -0.950975, -0.731444, -4.172742, -4.185074, -3.409253, 4.398821,
    0.602936, -3.976880, 1.582306, -0.913448, -3.542098, 0.791955, -1.522423, -2.822720, -4.573069,
    -1.891750, -3.374660, -4.168291, -8.810904, 0.000000, 0.000000, 0.963966, 1.434970, -0.951709,
    -0.093229, 0.366195, 0.533256, 0.645884, -0.166365, 0.572327, 0.163443, 1.690544, 1.100405,
    -0.734818, 0.740862, -0.040002, 0.307314, -0.417599, -0.360247, -0.169120, -1.048089, 1.117422,
    0.530563, 0.397191, -0.022428, 0.530253, -0.656697, -0.094335, -0.363125, -0.166496, -0.333370,
    1.166882, -0.711200, 0.949769, -0.046791, 0.294627, 1.039056, -0.603984, 0.271068, -0.126709,
    -0.605505, -0.346177, 0.605783, 0.581432, -0.673810, 0.736843, 0.162287, -0.000879, -0.587499,
    -0.481372, -0.324257, 0.872358, 1.581512, 5.037299, 7.795203, -5.732437, -3.818999, -13.297130,
    -1.939361, 14.495072, 15.669786, -6.399433, 2.894135, 6.750000, -3.601228, -2.147505,
    -2.103637, -0.840081, 12.313910, 25.871172, 4.194566, -6.403048, 0.499920, -9.727998,
    -4.550207, -5.835298, -4.771933, 1.887728, 2.175937, -3.566595, -5.405794, 9.287455, 3.917520,
    -6.893185, -6.562315, 3.840237, -7.322705, -3.807867, -2.066857, -2.454208, 1.742270,
    -1.653283, -1.811581, 3.384816, -9.334414, 0.001799, -1.148065, -0.755625, -1.663193,
    -2.836454, 4.774097, 0.604042, 2.003188, -7.633084, 5.840643, 0.741787, 2.828370, 0.000000,
    1.202979, -0.381420, -0.441671, 2.734108, -1.203918, 0.001896, 0.474935, 0.000000, -4.916605,
    -0.874914, -0.062999, 0.000000, 4.442490, 2.208815, 0.501521, -0.103385, 0.052969, -0.465117,
    -1.289619, -2.871961, -0.828970, 10.007837, -1.718160, 0.079506, -0.351307, 1.798658,
    -2.159432, -0.034716, -1.152232, -7.718653, -0.874041, 0.446738, -0.117083, -1.284398,
    -1.240954, 1.527348, 1.261928, -0.783157, 1.702245, -0.874298, 11.806495, 0.000000, -0.235344,
];

const RIDGE_INTERCEPT_C13SP: f64 = 133.806259;
const RIDGE_WEIGHTS_C13SP: [f64; 150] = [
    4.992866, -4.992866, 0.000000, 0.000000, 0.000000, 5.412534, -5.412534, 10.898645, 1.002935,
    -3.370656, -11.492843, 6.028125, -2.221412, -23.581257, -3.896752, -6.611411, -1.123464,
    -1.686344, -5.974844, -3.305904, -14.935491, 0.000000, -15.807010, -23.568218, -18.366078,
    -25.808760, -18.632733, -14.459231, -20.558273, 0.000000, 15.028832, 9.198408, -9.229735,
    -43.295664, -32.991369, -7.653095, -6.152415, 0.348147, -10.757875, -7.286929, -6.582047,
    -7.602326, -10.001409, -6.826241, -10.473722, -13.339537, -6.678426, -10.966656, -10.314640,
    -9.776796, -11.706837, -8.613049, -5.412534, 0.419668, -5.412534, 0.419668, 3.631491,
    -3.514362, -4.990958, -6.993801, -17.659589, 0.000000, 0.000000, 0.000000, -7.997653,
    -0.626704, 2.585119, -3.514362, 0.234513, -0.867851, -2.372577, -5.889736, 0.191802, 0.263569,
    -28.298159, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    -5.412534, 0.000000, 0.000000, 0.000000, -11.264159, -15.725359, -7.558856, 5.064249,
    -3.514362, -4.862232, -28.298159, -0.228684, -14.075253, -6.125421, 0.128950, -6.993801,
    2.640820, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -5.412534,
    5.412534, 5.945265, 9.710446, 2.585119, 7.927374, 25.694728, 2.950264, -6.387880, -11.284269,
    -2.669715, 0.330198, -7.702203, -10.266629, -0.844647, -5.192431,
];

const RIDGE_INTERCEPT_H1SP3CH: f64 = 8.714691;
const RIDGE_WEIGHTS_H1SP3CH: [f64; 486] = [
    0.000000, 6.902939, 2.263868, -3.222663, 6.196089, -4.878011, -0.066039, -0.817580, 0.404748,
    0.152438, -0.162179, 0.208242, 0.059248, 0.000000, 0.059248, -0.016614, 0.004790, 0.105351,
    0.199278, -0.070837, -0.048577, -1.359413, -1.435332, -1.424073, -0.931270, -2.484378,
    -0.448807, -2.021524, -2.101757, 0.000000, -0.507052, -0.873830, -0.214936, -0.446162,
    0.000000, -0.433735, -1.943329, -0.679127, -0.955685, -0.804820, -0.654022, -0.438817,
    -0.858028, -1.389207, -1.339741, -1.222469, -0.865963, -0.164570, -0.522943, -1.216339,
    -1.566692, -1.593858, -1.299124, -1.837330, -1.666998, -4.529848, -5.399188, -0.089052,
    -0.071033, -0.001001, 0.294052, 0.127542, 0.048229, 0.205608, 0.156394, 0.275441, 0.155832,
    0.097630, 0.146208, 0.196852, 0.135722, 0.621828, 0.177334, 0.306056, -0.059258, 0.040831,
    0.190407, 0.160495, 0.080705, 0.212509, 0.304691, 0.183523, 0.284819, 0.688794, 0.496170,
    0.186228, 0.315358, 0.434425, 0.461854, 0.257153, 0.290343, 0.246335, 0.059049, -0.342954,
    -0.721129, -0.437630, -0.034086, -0.381890, -0.157293, 0.253912, -0.118173, 0.425932, 0.013960,
    0.026404, -0.081960, -0.024283, -0.018017, 0.021182, 0.111023, 0.037508, 0.124749, 0.069808,
    0.106662, 0.216197, 0.126920, 0.149684, 0.076002, 0.063255, 0.044892, 0.242974, 0.130125,
    0.027280, 0.055385, 0.053589, 0.018372, 0.081508, 0.051155, 0.056856, 0.062065, 0.004679,
    0.145610, 0.159311, 0.178311, 0.063989, 0.123116, 0.145690, 0.167478, 0.131044, 0.121991,
    0.129135, -0.013555, -0.020808, 0.009490, 0.020221, 0.016430, -0.000467, 0.010499, -0.993605,
    -0.254154, -0.359475, 0.000000, -0.289138, -0.147091, -0.474922, -0.754102, -0.004848,
    -0.293206, -0.744670, 0.000000, -0.177335, -0.102928, -0.176983, -0.078103, 0.341637, 0.128797,
    -0.083941, 0.206673, 0.044396, -0.151265, -0.363756, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -2.619244,
    -1.379148, -2.108405, -0.712846, -0.648722, -0.615828, -0.203250, -1.150133, -0.932163,
    -1.344605, -1.280355, -1.034921, -2.931612, -1.361781, -1.899703, -0.604209, -0.665068,
    -0.978029, -0.465165, -1.285537, -1.064003, -1.553041, -1.569600, -1.408247, -1.160901,
    -0.970444, -1.496784, 0.100717, -0.252903, 0.000000, -0.630709, -1.068658, -0.045813,
    -1.225635, 0.365577, 0.499839, 0.000000, -0.601413, -0.177080, 0.199670, 0.000000, -0.296753,
    -0.139476, 0.000000, 0.000000, -0.147091, 0.000000, 0.000000, -0.082512, 0.145474, -0.000579,
    0.178679, -0.110973, 0.196840, -0.045082, 0.146186, 0.042612, 0.032246, 0.010820, 0.000000,
    0.000000, -0.359475, 0.000000, 0.000000, -0.359475, 0.000000, 0.142632, 0.000000, 0.089626,
    -0.031921, 0.027227, 0.010820, -0.497388, -0.359475, 0.000000, 0.000000, -0.547143, -0.289138,
    -0.147091, 0.000000, -0.135085, 0.034007, -0.508929, 0.000000, -1.299124, 0.000000, 0.000000,
    0.000000, -0.460647, 0.269911, -1.263516, 0.000000, -0.113029, -0.457817, -1.492076, 0.000000,
    -0.489195, -1.108143, -0.266283, 0.000000, -0.521276, -1.082247, -0.479170, 0.000000,
    -0.039998, -0.260324, -0.493778, 0.000000, -0.160752, -0.388793, -0.515347, 0.000000,
    -0.640728, -0.875704, 0.000000, 0.000000, -0.345201, -0.795129, -1.442497, 0.000000, -0.104362,
    -0.039041, -0.015239, -0.177335, -0.045595, 0.017453, 0.002316, -0.233089, -0.993605,
    -0.254154, -0.191826, -0.374376, -0.272097, -0.154426, -0.161337, 0.485738, 0.000000,
    -0.191555, 0.239572, 0.156557, 0.532986, -0.203388, 0.083282, -0.060287, 0.000000, -0.317324,
    -0.096484, -0.066855, -0.021727, -0.164252, -0.047763, 0.161975, -0.225144, -0.192165,
    0.089513, 0.036222, -0.045547, 0.058982, 0.016075, 0.049358, -0.081066, 0.053001, -0.167663,
    -0.026837, -0.074033, 0.021149, -0.042688, -0.130691, 0.399030, 0.025592, -0.153983, -0.383073,
    -0.226934, 0.000000, -0.147091, -0.139476, -0.359475, 0.000000, 0.000000, -0.147091, -0.508929,
    0.023624, -0.010859, -0.180201, -0.035849, 0.038288, -0.109519, -0.098980, 0.000000, 0.000000,
    0.000000, 0.000000, 0.110966, 0.205876, 0.199802, 0.080923, -0.040387, 0.003681, 0.071695,
    -0.125925, -1.636002, -1.618686, -1.570229, -1.606203, 0.000000, 0.000000, 0.000000, 0.000000,
    0.023128, -0.071595, -0.104828, -0.269878, 0.107570, 0.074750, 0.122834, 0.025623, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.205326, 0.258864,
    0.179152, 0.109687, 0.101881, 0.056396, 0.015570, 0.012091, 0.000000, 0.000000, 0.000000,
    0.000000, 0.091941, 0.086547, 0.064795, 0.076310, -0.162878, 0.395787, 0.007677, 0.026791,
    0.019754, 0.402861, 0.000000, 0.226540, -0.103885, 0.000000, -0.177858, -0.375311, 0.000000,
    -0.026472, 0.037292, 0.016698, -0.091639, -0.045813, -0.748287, 0.135321, 0.186081, 0.150753,
    -0.038886, 0.280526, 0.057495, -0.045813, 0.000000, 0.199120, 0.158026, 0.094801, -0.051425,
    0.044695, 0.004811, -0.328941, 0.058782, 0.011777, -0.068653, -0.004628, -0.096298, -0.213166,
    0.035994, -0.419346, 0.120116, 0.135321, 0.410911, -0.138560, 0.395787, -0.029674, 0.000000,
    0.110269, 0.122878, -0.628005, 0.000000, 0.000000, -0.326809, 0.000000, -0.179105, 0.025335,
    0.000000, 0.067431, 0.051319, 0.000000, 0.130747, 0.110269,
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

const RIDGE_INTERCEPT_H1AROMATICCH: f64 = 7.583431;
const RIDGE_WEIGHTS_H1AROMATICCH: [f64; 478] = [
    -0.274384, 0.123771, -0.389904, -0.111706, 0.000000, 0.063306, 0.000000, 0.189896, 0.132305,
    0.636868, -0.655439, 0.017116, 0.172910, 0.242143, -0.154394, 0.232621, 0.043288, 0.000000,
    0.000000, 0.000000, -0.070393, -0.136608, -0.024542, -0.015051, -0.117173, -0.338035,
    -0.132224, -0.245560, 0.225218, 0.123737, 0.000000, 0.075992, -0.110601, 0.079228, -0.045111,
    0.036983, -0.083016, 0.349786, 0.000000, -0.512059, -0.126080, -0.353288, 0.000000, -0.445093,
    -0.090828, -0.302431, 0.000000, -0.362644, -0.012391, -0.265773, 0.000000, -0.212230, 0.002404,
    -0.086082, 0.000000, -0.696424, -0.239214, -0.552722, 0.000000, -0.452660, -0.089256,
    -0.223868, 0.000000, 0.194760, -0.024423, -0.203717, 0.000000, -0.091119, -0.035909, -0.224945,
    0.000000, 0.784283, 0.207838, 0.294519, 0.000000, 0.087919, 0.033121, -0.080099, 0.000000,
    -0.255838, 0.000519, -0.184719, 0.000000, 0.009510, -0.029504, -0.068717, 0.000000, 0.168785,
    -0.061536, -0.006041, 0.000000, 0.332456, -0.133178, -0.013203, 0.000000, 0.266150, 0.121529,
    0.176486, 0.000000, 0.291467, 0.123046, 0.209471, 0.000000, 0.351909, 0.129993, 0.193787,
    0.000000, 0.428553, 0.122536, 0.194320, 0.000000, 0.481991, 0.088073, 0.172029, 0.000000,
    0.375480, 0.122765, 0.222010, 0.000000, -0.054116, -0.059001, -0.057602, 0.000000, 0.508882,
    0.185755, 0.206418, 0.000000, -0.201693, -0.110181, -0.106996, 0.000000, -0.069235, -0.046198,
    -0.079636, 0.000000, 0.161097, 0.003228, -0.040217, 0.000000, 0.100207, -0.029660, 0.017338,
    0.000000, -0.058806, 0.024234, -0.092253, 0.000000, 0.017729, 0.183936, -0.103588, 0.000000,
    0.280471, 0.042302, 0.062098, 0.048555, 0.000000, 0.000000, -0.108050, 0.025092, 0.000000,
    -0.133178, -0.294476, 0.286286, -0.099986, 0.000000, 0.000000, 0.000000, -0.050000, -0.274384,
    0.123771, -0.539911, -0.059127, -0.262521, -0.143980, 0.000890, 0.000000, -0.089974, 0.000000,
    0.156133, 0.000000, -0.159153, 0.000000, 0.221432, 0.000000, -0.126173, 0.000000, -0.168617,
    0.139269, -0.069000, -0.412946, 0.139269, 0.010753, 0.132113, 0.007705, -0.081537, 0.000000,
    0.184431, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.534394, -0.041108, 0.146721,
    0.102474, 0.058224, 0.026189, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, -0.242735, 0.169858, 0.153949, 0.000000, 0.000065, -0.269968, -0.208275,
    0.000000, 0.258110, 0.232621, 0.000000, 0.000000, -0.096279, 0.280846, 0.185987, -0.036938,
    -0.077991, -0.099986, 0.367225, 0.300438, 0.000000, 0.000000, -0.024738, 0.000000, -0.464848,
    -0.307045, 0.011122, -0.201727, 0.032661, 0.000000, 0.000000, 0.063306, 0.000000, 0.189896,
    0.016629, 0.022614, 0.000000, 0.424174, -0.083956, 0.080534, 0.000000, 0.227794, 0.094997,
    0.085196, 0.000000, 0.242143, -0.081002, 0.009484, 0.000000, 0.232621, 0.043288, 0.272823,
    0.000000, 0.025092, 0.058497, 0.224065, 0.000000, 0.000000, -0.313456, -0.098081, 0.000000,
    0.000000, 0.000000, 0.339988, 0.000000, 0.000000, 0.000000, -0.035580, 0.000000, 0.000000,
    0.000000, 0.316052, 0.000000, 0.000000, 0.000000, -0.031290, 0.000000, 0.000000, 0.000000,
    0.040437, 0.000000, 0.114140, -0.118609, 0.000000, -0.114914, 0.005573, 0.000000, 0.065566,
    -0.091360, 0.000000, -0.007736, -0.077006, 0.000000, -0.252681, -0.240098, 0.000000, 0.018855,
    -0.056557, 0.000000, 0.000860, -0.088468, 0.000000, -0.151417, -0.280528, -0.151849, -0.038249,
    0.129582, 0.194836, -0.130605, -0.160739, 0.000000, 0.000000, 0.102774, 0.168244, 0.051968,
    0.077765, -0.003452, 0.064827, 0.077151, -0.066041, 0.023876, 0.027726, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.183236, -0.071210, -0.038111, -0.027091, -0.112258, 0.037031,
    -0.176487, -0.077187, -0.063700, 0.025251, 0.010470, 0.007647, -0.058336, -0.052224, 0.041862,
    0.043806, -0.077617, 0.065058, -0.005559, -0.022117, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.011630, -0.029212, -0.164822, 0.000000, 0.000051, 0.002458, -0.034297,
    0.000000, -0.056949, 0.069791, 0.140963, 0.000000, -0.099986, -0.032720, 0.049992, -0.049985,
    -0.049965, 0.200321, 0.399955, -0.079872, 0.050334, 0.160640, -0.045852, -0.268636, -0.096706,
    -0.049996, 0.000000, 0.000000, 0.000000, 0.076626, 0.050743, -0.222855, -0.026656, -0.079168,
    0.032611, -0.019338, -0.053634, -0.080174, -0.245560, 0.535838, 0.197553, 0.000000, -0.021581,
    0.176469, -0.193393, 0.000000, -0.078919, 0.088234, -0.034052, 0.000000, -0.130064, -0.533636,
    -0.313275, 0.000000, -0.043367, -0.268323, -0.333504, 0.000000, -0.400055, -0.085775,
    -0.006170, 0.000000, -0.370759, -0.041726, 0.055998, 0.000000, -0.047132, 0.057395, 0.025897,
    0.000000, -0.190493, 0.129116, 0.064798, 0.000000, 0.000000, -0.078505, -0.026747, 0.000000,
    0.000000, -0.055998, 0.054236, -0.148508, -0.136605, 0.075501, 0.000000, 0.000000, -0.148508,
    0.000000, -0.151645, 0.075404, 0.000426, 0.000000, -0.222347, 0.063855, -0.078523, 0.000000,
    -0.130064, -0.056388, 0.010580, 0.000000, 0.056632, 0.213870, 0.209204, 0.055212, 0.084047,
    0.000000, 0.000000, 0.000000, 0.006140,
];

const RIDGE_INTERCEPT_H1ALDEHYDEALKYNECH: f64 = 7.382578;
const RIDGE_WEIGHTS_H1ALDEHYDEALKYNECH: [f64; 150] = [
    0.000000, -0.752630, 0.752630, -0.033945, -0.083730, 0.000000, 0.000000, 0.000000, -0.033502,
    -0.128852, 0.431395, 0.240033, 0.052892, -0.471125, 0.295460, 0.292591, 0.000000, 0.363851,
    -0.239882, 0.000000, 0.000000, 0.087522, 0.000000, 0.000000, -0.121467, 0.000000, 0.000000,
    0.107655, 0.021732, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.119696, 0.219566, 0.281505, 0.318013, 0.321556, -1.879150, -0.150219, 0.177446, 0.053689,
    0.000000, 0.359120, 0.361237, 0.000000, -0.117937, -0.341027, -0.007797, -0.752630, 0.000000,
    -0.752630, 0.000000, -0.088311, 0.000000, 0.000000, 0.000000, 0.000000, 0.295460, 0.292591,
    1.129794, -0.664319, 0.000000, -0.088311, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.279214, 0.134841, -0.023800, 0.052892, -0.044572, 0.000000,
    0.000000, 0.000000, -0.752630, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, -0.083730, -0.033945, 0.016244, 0.801169, 0.052892, -0.752630,
    0.000000, -0.573529, -0.090790, -0.088311, 1.010585, 0.000000, 0.132603, 0.000000, 0.000000,
    0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
];
