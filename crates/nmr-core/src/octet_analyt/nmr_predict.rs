//! Small-molecule ¹H and ¹³C NMR chemical shift, topological equivalence, J-coupling,
//! multiplet splitting tree, and ACS characterization string predictor.
//!
//! Provenance & Licence:
//! Ported/adapted from Octet-Draw by Sam Ellis (<https://github.com/SamChemMan/Octet-Draw>, Apache-2.0)
//! and published chemical shift additivity / IUPAC nomenclature rules (empirical E7 additivity
//! rules are literature-initialized from the sources below and tuned on `R2_DEV`):
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355-365 (HOSE 6-sphere topological codes).
//! - Morgan, H. L. *J. Chem. Doc.* **1965**, 5, 107-113 (extended connectivity symmetry classes).
//! - Grant, D. M.; Paul, E. G. *J. Am. Chem. Soc.* **1964**, 86, 2984-2990 (13C alkane additivity).
//! - Lindeman, L. P.; Adams, J. Q. *Anal. Chem.* **1971**, 43, 1245-1252 (13C branched paraffin increments).
//! - Dorman, D. E.; Jautelat, M.; Roberts, J. D. *J. Org. Chem.* **1971**, 36, 2757-2766 (13C alkene additivity).
//! - Pascual, C.; Meier, J.; Simon, W. *Helv. Chim. Acta* **1966**, 49, 164-168 (vinylic 1H additivity).
//! - Pretsch, E.; Buhlmann, P.; Badertscher, M. *Structure Determination of Organic Compounds:
//!   Tables of Spectral Data*, 4th ed., Springer, 2009 (1H/13C substituent increments & J-couplings).
//! - Kalinowski, H.-O.; Berger, S.; Braun, S. *Carbon-13 NMR Spectroscopy*, Wiley, 1988.
//! - Silverstein, R. M.; Webster, F. X.; Kiemle, D. J. *Spectrometric Identification of Organic Compounds*,
//!   7th ed., Wiley, 2005.

use crate::octet_analyt::nmr_gnn::{self, NmrGnnBundle, NmrGnnError, TrainScaffoldTable};
use crate::octet_analyt::{is_metal_element, AnalytBond, AnalytMol, BondStereoTag};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

/// Number of HOSE code spheres generated per heavy center.
pub const HOSE_LEVELS: usize = 6;

/// Target NMR nucleus (`1H` or `13C`).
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

/// First-order scalar spin-spin coupling entry (`J` in Hz to `n` equivalent protons).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpinCoupling {
    /// Coupling constant `J` in Hz.
    pub j_hz: f64,
    /// Number of equivalent coupled protons (`n` gives `n + 1` lines with binomial intensities).
    pub count: usize,
    /// Indices of coupled heavy atoms in the original `AnalytMol`.
    pub coupled_atoms: Vec<usize>,
    /// Classification (`"3J_alkyl"`, `"3J_trans"`, `"3J_cis"`, `"2J_gem"`, `"3J_ortho"`, `"4J_meta"`, `"3J_ald"`, `"3J_hapto"`).
    pub kind: String,
}

/// Individual sub-peak in an exact first-order multiplet splitting tree.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultipletLine {
    /// Offset from multiplet center in Hz.
    pub offset_hz: f64,
    /// Relative intensity normalized so the sum of `rel_intensity` across the multiplet equals `nuclei`.
    pub intensity: f64,
}

/// Confidence tier of a predicted shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShiftQuality {
    Good,
    Medium,
    Rough,
}

impl ShiftQuality {
    pub fn as_str(&self) -> &'static str {
        match self {
            ShiftQuality::Good => "good",
            ShiftQuality::Medium => "medium",
            ShiftQuality::Rough => "rough",
        }
    }
}

/// Provenance of a predicted chemical shift.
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

/// Predicted ¹H or ¹³C NMR resonance group (chemically equivalent nuclei).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSignal {
    /// Indices of symmetry-equivalent heavy atoms in `AnalytMol` (for ¹H, the heavy atoms bearing the protons).
    pub atoms: Vec<usize>,
    /// Predicted chemical shift `δ` in ppm.
    pub shift_ppm: f64,
    /// Integral count (number of ¹H protons or ¹³C carbons).
    pub nuclei: usize,
    /// Scalar couplings sorted from largest `J` to smallest `J`.
    pub couplings: Vec<SpinCoupling>,
    /// Exact first-order multiplet splitting tree lines.
    pub multiplet_lines: Vec<MultipletLine>,
    /// True for labile exchangeable `OH` / `NH` / `SH` resonances.
    pub broad: bool,
    /// Estimated uncertainty (standard deviation in ppm).
    pub sd_ppm: f64,
    /// Effective sphere match depth (`0..=6`).
    pub sphere_level: usize,
    /// Human-readable group label (e.g. `"CH3"`, `"2 × CH"`, `"OH"`).
    pub group_label: String,
    /// Base-36 FNV-1a hash of the 6-sphere HOSE code (canonical equivalence class identifier).
    pub hose_hash: String,
    /// Full 6-sphere HOSE code string.
    pub hose_code: String,
    /// Solvent name if predicted for a specific deuterated solvent.
    pub solvent: Option<String>,
    /// Provenance of the shift prediction (`hose`, `gnn`, `ensemble`, or `additivity`).
    #[serde(default)]
    pub source: ShiftSource,
}

impl NmrSignal {
    /// Standard chemist's multiplicity abbreviation (`s`, `d`, `t`, `q`, `quint`, `sext`, `sept`, `dd`, `dt`, `td`, `ddd`, `m`, `br s`).
    pub fn multiplicity(&self) -> String {
        multiplicity_string(self)
    }

    /// Prediction quality tier (`good`, `medium`, `rough`).
    pub fn quality(&self, nucleus: NmrNucleus) -> ShiftQuality {
        signal_quality(self, nucleus)
    }

    /// Nominal 68% Student-t (`nu = 5`) prediction interval `(lo, hi)` in ppm
    /// (`shift_ppm ± 1.103668 * sd_ppm`), kept distinct from the `±1 * sd_ppm` (~63.7%) band.
    pub fn interval_68_ppm(&self) -> (f64, f64) {
        student_t5_interval_68(self.shift_ppm, self.sd_ppm)
    }

    /// Nominal 95% Student-t (`nu = 5`) prediction interval `(lo, hi)` in ppm
    /// (`shift_ppm ± 2.570582 * sd_ppm`), kept distinct from the `±2 * sd_ppm` (~89.8%) band.
    pub fn interval_95_ppm(&self) -> (f64, f64) {
        student_t5_interval_95(self.shift_ppm, self.sd_ppm)
    }

    /// Realized sub-peak `(ppm, intensity)` pairs at a given ¹H spectrometer frequency (`mhz_1h`).
    pub fn lines_at_mhz(&self, nucleus: NmrNucleus, mhz_1h: f64) -> Vec<(f64, f64)> {
        let obs_mhz = match nucleus {
            NmrNucleus::H1 => mhz_1h.max(1.0),
            NmrNucleus::C13 => (mhz_1h * 0.25145).max(1.0),
        };
        if self.multiplet_lines.is_empty() {
            return vec![(self.shift_ppm, self.nuclei as f64)];
        }
        self.multiplet_lines
            .iter()
            .map(|l| (self.shift_ppm + l.offset_hz / obs_mhz, l.intensity))
            .collect()
    }
}

/// Complete 1D ¹H or ¹³C NMR prediction result for a molecule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrPrediction {
    pub nucleus: NmrNucleus,
    /// Signals ordered from downfield (high δ) to upfield (low δ).
    pub signals: Vec<NmrSignal>,
    pub solvent: String,
}

impl NmrPrediction {
    /// Format an ACS journal characterization report line:
    /// - `¹H NMR (400 MHz, CDCl₃) δ 7.83 (d, J = 8.0 Hz, 2H), ...`
    /// - `¹³C NMR (101 MHz, CDCl₃) δ 197.0, 135.8, ...`
    pub fn acs_text(&self, mhz_1h: f64) -> String {
        acs_report_text(self, mhz_1h, &self.solvent)
    }

    /// Tab-separated summary table matching Octet-Draw's `detailsTable`.
    pub fn details_tsv(&self) -> String {
        details_table_tsv(self)
    }
}

/// Optional binary HOSE lookup table (`ONMR` v1/v2 format from Octet-Draw).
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
        Some((
            self.shifts_centi_ppm[idx] as f64 / 100.0,
            self.sds_centi_ppm[idx] as f64 / 100.0,
            self.counts[idx] as usize,
        ))
    }

    pub fn validate(&self, label: &str) -> Result<(), String> {
        let n = self.hashes.len();
        if self.shifts_centi_ppm.len() != n
            || self.sds_centi_ppm.len() != n
            || self.counts.len() != n
        {
            return Err(format!(
                "ONMR {label} shift table column lengths do not match"
            ));
        }
        if self.hashes.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!(
                "ONMR {label} shift table hashes are not strictly sorted ascending"
            ));
        }
        Ok(())
    }
}

/// Pair of ¹³C and ¹H `ONMR` binary shift tables.
#[derive(Debug, Clone, Default)]
pub struct OnmrTables {
    pub c13: OnmrShiftTable,
    pub h1: OnmrShiftTable,
    pub solvent_c13: Option<OnmrShiftTable>,
    pub solvent_h1: Option<OnmrShiftTable>,
}

impl OnmrTables {
    /// Validate table lengths and strictly ascending unique hashes across all sub-tables.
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

    /// Parse an `ONMR` v1 or v2 binary buffer (`readTables` in `nmr.ts`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[0..4] != b"ONMR" {
            return Err("Not an ONMR shift table".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != 1 && version != 2 {
            return Err(format!("Unsupported ONMR table version {version}"));
        }
        let parts = if version == 2 { 4usize } else { 2usize };
        let head = 8 + 4 * parts;
        if bytes.len() < head {
            return Err("ONMR shift table header is truncated".to_string());
        }
        let mut counts = Vec::with_capacity(parts);
        for k in 0..parts {
            let off = 8 + 4 * k;
            counts.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize);
        }
        let mut at = head;
        let mut parsed = Vec::with_capacity(parts);
        for &count in &counts {
            let entry_bytes = count
                .checked_mul(10)
                .ok_or_else(|| "ONMR shift table entry count overflow".to_string())?;
            let next_at = at
                .checked_add(entry_bytes)
                .ok_or_else(|| "ONMR shift table offset overflow".to_string())?;
            if next_at > bytes.len() {
                return Err("ONMR shift table body is truncated".to_string());
            }
            let mut hashes = Vec::with_capacity(count);
            for _ in 0..count {
                hashes.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                at += 4;
            }
            if hashes.windows(2).any(|w| w[0] >= w[1]) {
                return Err(
                    "ONMR shift table hashes are not strictly sorted ascending (duplicate or unsorted hash)"
                        .to_string(),
                );
            }
            let mut shifts = Vec::with_capacity(count);
            for _ in 0..count {
                shifts.push(i16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()));
                at += 2;
            }
            let mut sds = Vec::with_capacity(count);
            for _ in 0..count {
                sds.push(u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()));
                at += 2;
            }
            let mut ns = Vec::with_capacity(count);
            for _ in 0..count {
                ns.push(u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()));
                at += 2;
            }
            parsed.push(OnmrShiftTable {
                hashes,
                shifts_centi_ppm: shifts,
                sds_centi_ppm: sds,
                counts: ns,
            });
        }
        if at != bytes.len() {
            return Err(format!(
                "ONMR shift table has {} trailing unparsed bytes",
                bytes.len() - at
            ));
        }
        Ok(Self {
            c13: parsed[0].clone(),
            h1: parsed[1].clone(),
            solvent_c13: if parts == 4 {
                Some(parsed[2].clone())
            } else {
                None
            },
            solvent_h1: if parts == 4 {
                Some(parsed[3].clone())
            } else {
                None
            },
        })
    }

    /// Serialize to `ONMR` v1/v2 binary format (`writeTables` in `nmr.ts`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let has_solv = self.solvent_c13.is_some() && self.solvent_h1.is_some();
        let mut parts = vec![&self.c13, &self.h1];
        if has_solv {
            parts.push(self.solvent_c13.as_ref().unwrap());
            parts.push(self.solvent_h1.as_ref().unwrap());
        }
        let head = 8 + 4 * parts.len();
        let body: usize = parts.iter().map(|p| p.hashes.len() * 10).sum();
        let mut out = Vec::with_capacity(head + body);
        out.extend_from_slice(b"ONMR");
        out.extend_from_slice(&(if has_solv { 2u32 } else { 1u32 }).to_le_bytes());
        for p in &parts {
            out.extend_from_slice(&(p.hashes.len() as u32).to_le_bytes());
        }
        for p in &parts {
            for &h in &p.hashes {
                out.extend_from_slice(&h.to_le_bytes());
            }
            for &s in &p.shifts_centi_ppm {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for &sd in &p.sds_centi_ppm {
                out.extend_from_slice(&sd.to_le_bytes());
            }
            for &n in &p.counts {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        out
    }
}

// --- Heavy-atom normalization, η-hapto perception, Morgan symmetry & HOSE codes ---

#[derive(Debug, Clone)]
struct HeavyAtom {
    el: String,
    charge: i8,
    h: u8,
}

#[derive(Debug, Clone)]
struct HeavyGraph {
    atoms: Vec<HeavyAtom>,
    bonds: Vec<AnalytBond>,
    from_mol: Vec<usize>,
}

#[derive(Debug, Clone)]
struct EnvEdge {
    to: usize,
    bond_sym: &'static str,
    bond_idx: usize,
}

/// Topological environment of a heavy-atom molecular graph (`environment` in `nmr.ts`).
#[derive(Debug, Clone)]
pub struct TopologicalEnv {
    atoms: Vec<HeavyAtom>,
    bonds: Vec<AnalytBond>,
    edges: Vec<Vec<EnvEdge>>,
    labels: Vec<String>,
    /// Canonical symmetry equivalence class per heavy atom (`0..num_classes`).
    pub symmetry_class: Vec<usize>,
    pub aromatic: Vec<bool>,
    /// Bonds whose single vs double assignment alternates across valid Kekule forms.
    pub kekule_variable_bonds: Vec<bool>,
    /// Non-aromatic heavy atoms participating in at least one non-aromatic Kekule-variable bond.
    pub atom_kekule_variable: Vec<bool>,
    /// Index of η-coordinated metal atom in `HeavyGraph` if hapto-bonded, else `None`.
    pub eta_metal: Vec<Option<usize>>,
    /// Map from heavy-atom index back to atom index in the original `AnalytMol`.
    pub from_mol: Vec<usize>,
}

fn is_metal_like(el: &str) -> bool {
    el == "*" || is_metal_element(el)
}

fn detect_hapto(atoms: &[HeavyAtom], bonds: &[AnalytBond]) -> Vec<Option<usize>> {
    let n = atoms.len();
    let mut out = vec![None; n];
    let mut deg = vec![0usize; n];
    let mut metal_of: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for b in bonds {
        if b.a < n && b.b < n {
            deg[b.a] += 1;
            deg[b.b] += 1;
        }
        for &(m, x) in &[(b.a, b.b), (b.b, b.a)] {
            if is_metal_like(&atoms[m].el) && !is_metal_like(&atoms[x].el) && atoms[x].el != "H" {
                metal_of.entry(x).or_default().insert(m);
            }
        }
    }
    if metal_of.is_empty() {
        return out;
    }
    for b in bonds {
        if is_metal_like(&atoms[b.a].el) || is_metal_like(&atoms[b.b].el) {
            continue;
        }
        if let (Some(ma), Some(mb)) = (metal_of.get(&b.a), metal_of.get(&b.b)) {
            if let Some(&shared) = ma.intersection(mb).min_by(|&&m1, &&m2| {
                (atoms[m1].el.as_str(), deg[m1], m1).cmp(&(atoms[m2].el.as_str(), deg[m2], m2))
            }) {
                out[b.a] = Some(shared);
                out[b.b] = Some(shared);
            }
        }
    }
    out
}

fn build_heavy_graph(mol: &AnalytMol) -> HeavyGraph {
    let n = mol.atoms.len();
    let mut keep = vec![false; n];
    let mut to_heavy = vec![usize::MAX; n];
    let mut from_mol = Vec::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        let is_protium = a.element == "H" && a.isotope.unwrap_or(1) == 1;
        if !is_protium {
            to_heavy[i] = from_mol.len();
            from_mol.push(i);
            keep[i] = true;
        }
    }
    let mut atoms: Vec<HeavyAtom> = from_mol
        .iter()
        .map(|&orig| HeavyAtom {
            el: mol.atoms[orig].element.clone(),
            charge: mol.atoms[orig].formal_charge,
            h: mol.total_h_count(orig),
        })
        .collect();

    let mut bonds = Vec::new();
    for b in &mol.bonds {
        if b.a < n && b.b < n && keep[b.a] && keep[b.b] {
            let mut nb = b.clone();
            nb.a = to_heavy[b.a];
            nb.b = to_heavy[b.b];
            bonds.push(nb);
        }
    }

    let eta = detect_hapto(&atoms, &bonds);
    if eta.iter().any(|m| m.is_some()) {
        for i in 0..atoms.len() {
            let Some(metal_idx) = eta[i] else {
                continue;
            };
            atoms[i].charge = 0;
            if atoms[i].el != "C" {
                continue;
            }
            let mut used: u8 = 1;
            for b in &bonds {
                if let Some(o) = b.other(i) {
                    if !is_metal_like(&atoms[o].el) {
                        used = used.saturating_add(if eta[o] == Some(metal_idx) {
                            1
                        } else {
                            b.order
                        });
                    }
                }
            }
            atoms[i].h = 4u8.saturating_sub(used);
        }
    }

    HeavyGraph {
        atoms,
        bonds,
        from_mol,
    }
}

/// Non-recursive Tarjan bridge detection (`bridges` in `nmr.ts`).
fn tarjan_bridges(n: usize, adj: &[Vec<(usize, usize)>]) -> HashSet<usize> {
    let mut order = vec![-1isize; n];
    let mut low = vec![0isize; n];
    let mut out = HashSet::new();
    let mut t = 0isize;

    for s in 0..n {
        if order[s] >= 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize, usize)> = vec![(s, usize::MAX, 0)];
        order[s] = t;
        low[s] = t;
        t += 1;
        while let Some((v, via, idx)) = stack.last_mut() {
            let v_cur = *v;
            let via_cur = *via;
            if *idx < adj[v_cur].len() {
                let (to, k) = adj[v_cur][*idx];
                *idx += 1;
                if k == via_cur {
                    continue;
                }
                if order[to] < 0 {
                    order[to] = t;
                    low[to] = t;
                    t += 1;
                    stack.push((to, k, 0));
                } else if order[to] < low[v_cur] {
                    low[v_cur] = order[to];
                }
            } else {
                stack.pop();
                if let Some((up_v, _, _)) = stack.last() {
                    let up = *up_v;
                    if low[v_cur] < low[up] {
                        low[up] = low[v_cur];
                    }
                    if low[v_cur] > order[up] {
                        out.insert(via_cur);
                    }
                }
            }
        }
    }
    out
}

/// Compute refined Morgan topological symmetry classes and bond environments on `mol`.
pub fn perceive_topological_env(mol: &AnalytMol) -> TopologicalEnv {
    let hg = build_heavy_graph(mol);
    let n = hg.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for (k, b) in hg.bonds.iter().enumerate() {
        adj[b.a].push((b.b, k));
        adj[b.b].push((b.a, k));
    }

    let eta = detect_hapto(&hg.atoms, &hg.bonds);

    // Perceive aromaticity on the original molecule and project to non-hapto heavy atoms.
    let mol_arom = mol.aromatic_atoms();
    let aromatic: Vec<bool> = (0..n)
        .map(|i| mol_arom[hg.from_mol[i]] && eta[i].is_none())
        .collect();

    let bridge_set = tarjan_bridges(n, &adj);

    let cov_edges_kv: Vec<(usize, usize, usize)> = hg
        .bonds
        .iter()
        .enumerate()
        .filter_map(|(k, b)| {
            (b.order > 0
                && b.a < n
                && b.b < n
                && b.a != b.b
                && eta[b.a].is_none()
                && eta[b.b].is_none())
            .then_some((b.a, b.b, k))
        })
        .collect();
    let bond_orders_kv: Vec<u8> = hg.bonds.iter().map(|b| b.order).collect();
    let mut kekule_variable_bonds =
        crate::octet_mol::stereo::find_kekule_variable_bonds(n, &cov_edges_kv, &bond_orders_kv);
    let mut atom_kekule_variable = vec![false; n];
    for (k, b) in hg.bonds.iter().enumerate() {
        if aromatic[b.a] && aromatic[b.b] && !bridge_set.contains(&k) {
            kekule_variable_bonds[k] = false;
        } else if kekule_variable_bonds[k] {
            atom_kekule_variable[b.a] = true;
            atom_kekule_variable[b.b] = true;
        }
    }

    // Perceive E/Z double-bond stereochemistry so trans vs cis substituents on unsymmetrical alkenes
    // (e.g. RCH=CH2 or R1R2C=CHR3) split properly in symmetry classes when geometrically distinct.
    let stereo = mol.perceive_cip_stereo();

    let sym = |k: usize| -> &'static str {
        let b = &hg.bonds[k];
        if eta[b.a].is_some() && eta[b.a] == eta[b.b] {
            return "~";
        }
        if eta[b.a] == Some(b.b) || eta[b.b] == Some(b.a) {
            return "^";
        }
        if (aromatic[b.a] && aromatic[b.b] && !bridge_set.contains(&k)) || kekule_variable_bonds[k]
        {
            "*"
        } else if b.order == 2 {
            "="
        } else if b.order == 3 {
            "%"
        } else {
            ""
        }
    };

    let edges: Vec<Vec<EnvEdge>> = (0..n)
        .map(|i| {
            let mut list: Vec<EnvEdge> = adj[i]
                .iter()
                .map(|&(to, k)| EnvEdge {
                    to,
                    bond_sym: sym(k),
                    bond_idx: k,
                })
                .collect();
            list.sort_by(|a, b| {
                (a.bond_sym, a.to, a.bond_idx).cmp(&(b.bond_sym, b.to, b.bond_idx))
            });
            list
        })
        .collect();

    let labels: Vec<String> = hg
        .atoms
        .iter()
        .map(|a| {
            let q = if a.charge > 0 {
                "+"
            } else if a.charge < 0 {
                "-"
            } else {
                ""
            };
            format!("{}{q}", a.el)
        })
        .collect();

    let rank_keys = |keys: &[String]| -> (Vec<usize>, usize) {
        let unique: BTreeSet<&String> = keys.iter().collect();
        let map: HashMap<&String, usize> = unique
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        let classes = keys.iter().map(|k| map[k]).collect();
        (classes, map.len())
    };

    // Initial atom invariants (note: neutral resonating oxygens on -COO- or -NO2 normalize symmetrically via Morgan if charges match,
    // and we also symmetrize resonance-equivalent nitro/carboxylate oxygens).
    let init_keys: Vec<String> = (0..n)
        .map(|i| {
            format!(
                "{}|{}|{}|{}",
                labels[i],
                hg.atoms[i].h,
                usize::from(aromatic[i]),
                edges[i].len()
            )
        })
        .collect();

    let (mut cls, mut count) = rank_keys(&init_keys);
    for _ in 0..n {
        let next_keys: Vec<String> = (0..n)
            .map(|i| {
                let mut nb_tags: Vec<String> = edges[i]
                    .iter()
                    .map(|e| {
                        // Include E/Z bond descriptor on double bonds if present
                        let ez_tag = if e.bond_sym == "=" {
                            let orig_b = mol
                                .bond_between(hg.from_mol[i], hg.from_mol[e.to])
                                .and_then(|bi| stereo.bond_ez.get(&bi).copied());
                            match orig_b {
                                Some('E') => "E",
                                Some('Z') => "Z",
                                _ => "",
                            }
                        } else {
                            ""
                        };
                        format!("{}{ez_tag}{}", e.bond_sym, cls[e.to])
                    })
                    .collect();
                nb_tags.sort();
                format!("{}|{}", cls[i], nb_tags.join(","))
            })
            .collect();
        let (next_cls, next_count) = rank_keys(&next_keys);
        cls = next_cls;
        if next_count == count {
            break;
        }
        count = next_count;
    }

    TopologicalEnv {
        atoms: hg.atoms,
        bonds: hg.bonds,
        edges,
        labels,
        symmetry_class: cls,
        aromatic,
        kekule_variable_bonds,
        atom_kekule_variable,
        eta_metal: eta,
        from_mol: hg.from_mol,
    }
}

/// 32-bit FNV-1a hash of `"{nucleus}:{code}"` matching Octet-Draw's `codeHash`.
pub fn fnv1a_code_hash(nucleus: NmrNucleus, code: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in nucleus
        .as_str()
        .bytes()
        .chain(std::iter::once(b':'))
        .chain(code.bytes())
    {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn short_hex(s: &str) -> String {
    format!("{:08x}", fnv1a_code_hash(NmrNucleus::H1, s))
}

/// Generate canonical Bremser-style 1..=`levels` sphere HOSE codes (`hose` in `nmr.ts`).
pub fn hose_codes(env: &TopologicalEnv, center: usize, levels: usize) -> Vec<String> {
    let mut dist: BTreeMap<usize, usize> = BTreeMap::new();
    dist.insert(center, 0);
    let head = format!("{}H{}", env.labels[center], env.atoms[center].h);
    let mut desc: BTreeMap<usize, String> = BTreeMap::new();
    desc.insert(center, head.clone());

    let mut spheres: Vec<String> = Vec::with_capacity(levels);
    let mut out: Vec<String> = Vec::with_capacity(levels);

    for level in 1..=levels {
        let mut reached: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (&p, d) in &desc {
            for e in &env.edges[p] {
                if let Some(&at) = dist.get(&e.to) {
                    if at != level {
                        continue;
                    }
                } else {
                    dist.insert(e.to, level);
                }
                reached
                    .entry(e.to)
                    .or_default()
                    .push(format!("{}{d}", e.bond_sym));
            }
        }
        let mut next: BTreeMap<usize, String> = BTreeMap::new();
        for (v, mut from) in reached {
            from.sort();
            let mut ring_closures: Vec<String> = env.edges[v]
                .iter()
                .filter(|e| dist.get(&e.to) == Some(&level))
                .map(|e| format!("{}&", e.bond_sym))
                .collect();
            ring_closures.sort();
            let raw = format!(
                "{}({}){}",
                env.labels[v],
                from.join(","),
                ring_closures.join("")
            );
            next.insert(v, short_hex(&raw));
        }
        let mut sphere_vals: Vec<String> = next.values().cloned().collect();
        sphere_vals.sort();
        spheres.push(sphere_vals.join(","));
        out.push(format!("{head}({})", spheres.join("/")));
        desc = next;
    }
    out
}

/// Level `0..=HOSE_LEVELS` codes for `center` (`codes` in `nmr.ts`).
pub fn all_hose_codes(env: &TopologicalEnv, center: usize) -> Vec<String> {
    let mut v = Vec::with_capacity(HOSE_LEVELS + 1);
    let hat = if env.eta_metal[center].is_some() {
        "^"
    } else {
        ""
    };
    v.push(format!(
        "{}H{}{hat}",
        env.labels[center], env.atoms[center].h
    ));
    v.extend(hose_codes(env, center, HOSE_LEVELS));
    v
}

// --- Functional-group & Substituent Additivity Chemical Shift Engine ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CarbonHybrid {
    Sp3,
    Sp2Alkene,
    Sp2Imine,
    Sp2Aromatic,
    Sp2Carbonyl,
    SpAlkyne,
    SpNitrile,
    SpAllene,
    SpCumulene,
    HaptoCp,
    HaptoArene,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SubstituentKind {
    Alkyl,
    Aryl,
    Alkenyl,
    Imine,
    Alkynyl,
    CarbonylKetoneAld,
    CarbonylAcidEsterAmide,
    Nitrile,
    Nitro,
    Sulfonyl,
    Sulfinyl,
    Thio,
    Hydroxy,
    Alkoxy,
    Acyloxy,
    Amino,
    Ammonium,
    AmidoN,
    Fluoro,
    Chloro,
    Bromo,
    Iodo,
    Silyl,
    Phosphoryl,
    Boron,
    Other,
}

fn classify_carbon_hybrid(env: &TopologicalEnv, i: usize) -> CarbonHybrid {
    if let Some(m) = env.eta_metal[i] {
        // Count hapto ring size
        let mut ring = HashSet::new();
        let mut q = VecDeque::new();
        ring.insert(i);
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            for e in &env.edges[u] {
                if env.eta_metal[e.to] == Some(m) && ring.insert(e.to) {
                    q.push_back(e.to);
                }
            }
        }
        return if ring.len() == 5 {
            CarbonHybrid::HaptoCp
        } else {
            CarbonHybrid::HaptoArene
        };
    }
    let mut n_double = 0usize;
    let mut n_triple = 0usize;
    let mut double_to_terminal_o_s = false;
    let mut double_to_n = false;
    let mut all_double_to_c = true;
    let mut double_partner_c: Option<usize> = None;
    let mut triple_to_n = false;
    for e in &env.edges[i] {
        let b = &env.bonds[e.bond_idx];
        if b.order == 2 {
            n_double += 1;
            let el_to = env.atoms[e.to].el.as_str();
            if el_to != "C" {
                all_double_to_c = false;
            } else {
                double_partner_c = Some(e.to);
            }
            if el_to == "N" {
                double_to_n = true;
            }
            if matches!(el_to, "O" | "S") && env.edges[e.to].len() == 1 {
                double_to_terminal_o_s = true;
            }
        } else if b.order == 3 {
            n_triple += 1;
            if env.atoms[e.to].el == "N" {
                triple_to_n = true;
            }
        }
    }
    // Cumulenes (allenes, isocyanates O=C=N-, isothiocyanates S=C=N-, carbodiimides, ketenes)
    // must be checked before terminal =O/=S so O=C=N-R is not misclassified as an amide carbonyl.
    if n_double >= 2 && !env.aromatic[i] {
        if all_double_to_c {
            return CarbonHybrid::SpAllene;
        } else {
            return CarbonHybrid::SpCumulene;
        }
    }
    // Exocyclic =O / =S carbons (including pyridones, xanthines, coumarins) are carbonyls,
    // even when aromaticity perception includes the ring in a 4n+2 perimeter.
    if double_to_terminal_o_s {
        return CarbonHybrid::Sp2Carbonyl;
    }
    if env.aromatic[i] {
        return CarbonHybrid::Sp2Aromatic;
    }
    if n_triple >= 1 {
        if triple_to_n {
            CarbonHybrid::SpNitrile
        } else {
            CarbonHybrid::SpAlkyne
        }
    } else if env.atom_kekule_variable[i] {
        CarbonHybrid::Sp2Alkene
    } else if n_double == 1 {
        if double_to_n {
            CarbonHybrid::Sp2Imine
        } else if let Some(partner) = double_partner_c {
            // Terminal allene (=CH2 / =CHR) bonded to central allene carbon
            let partner_doubles = env.edges[partner]
                .iter()
                .filter(|e| env.bonds[e.bond_idx].order == 2)
                .count();
            let partner_all_c = env.edges[partner]
                .iter()
                .filter(|e| env.bonds[e.bond_idx].order == 2)
                .all(|e| env.atoms[e.to].el == "C");
            if partner_doubles >= 2 && partner_all_c {
                CarbonHybrid::SpAllene
            } else {
                CarbonHybrid::Sp2Alkene
            }
        } else {
            CarbonHybrid::Sp2Alkene
        }
    } else {
        CarbonHybrid::Sp3
    }
}

fn is_carbonyl_carbon(env: &TopologicalEnv, idx: usize) -> bool {
    if env.atoms[idx].el != "C" {
        return false;
    }
    let mut n_double = 0usize;
    let mut has_term_os = false;
    for e in &env.edges[idx] {
        if env.bonds[e.bond_idx].order == 2 {
            n_double += 1;
            if matches!(env.atoms[e.to].el.as_str(), "O" | "S") && env.edges[e.to].len() == 1 {
                has_term_os = true;
            }
        }
    }
    has_term_os && n_double == 1
}

fn is_acid_ester_amide_carbonyl(env: &TopologicalEnv, idx: usize) -> bool {
    if !is_carbonyl_carbon(env, idx) {
        return false;
    }
    env.edges[idx].iter().any(|e| {
        !(env.bonds[e.bond_idx].order == 2
            && matches!(env.atoms[e.to].el.as_str(), "O" | "S")
            && env.edges[e.to].len() == 1)
            && matches!(env.atoms[e.to].el.as_str(), "O" | "N" | "F" | "Cl" | "Br")
    })
}

fn is_nitro_group(env: &TopologicalEnv, idx: usize) -> bool {
    if env.atoms[idx].el != "N" {
        return false;
    }
    let ox_count = env.edges[idx]
        .iter()
        .filter(|e| env.atoms[e.to].el == "O" && env.edges[e.to].len() == 1)
        .count();
    ox_count >= 2
}

/// Classify substituent `sub` attached to `center` by a single bond.
fn classify_substituent(env: &TopologicalEnv, center: usize, sub: usize) -> SubstituentKind {
    let el = env.atoms[sub].el.as_str();
    match el {
        "F" => SubstituentKind::Fluoro,
        "Cl" => SubstituentKind::Chloro,
        "Br" => SubstituentKind::Bromo,
        "I" => SubstituentKind::Iodo,
        "Si" => SubstituentKind::Silyl,
        "B" => SubstituentKind::Boron,
        "P" => SubstituentKind::Phosphoryl,
        "O" => {
            if env.atoms[sub].h >= 1 || env.atoms[sub].charge < 0 {
                SubstituentKind::Hydroxy
            } else if env.edges[sub]
                .iter()
                .any(|e| e.to != center && is_carbonyl_carbon(env, e.to))
            {
                SubstituentKind::Acyloxy
            } else {
                SubstituentKind::Alkoxy
            }
        }
        "N" => {
            if is_nitro_group(env, sub) {
                SubstituentKind::Nitro
            } else if env.atoms[sub].charge > 0
                && env.edges[sub].len() + env.atoms[sub].h as usize >= 4
            {
                SubstituentKind::Ammonium
            } else if env.edges[sub]
                .iter()
                .any(|e| e.to != center && is_carbonyl_carbon(env, e.to))
            {
                SubstituentKind::AmidoN
            } else {
                SubstituentKind::Amino
            }
        }
        "S" => {
            let ox = env.edges[sub]
                .iter()
                .filter(|e| env.atoms[e.to].el == "O" && env.edges[e.to].len() == 1)
                .count();
            if ox >= 2 {
                SubstituentKind::Sulfonyl
            } else if ox == 1 {
                SubstituentKind::Sulfinyl
            } else {
                SubstituentKind::Thio
            }
        }
        "C" => match classify_carbon_hybrid(env, sub) {
            CarbonHybrid::Sp2Aromatic => SubstituentKind::Aryl,
            CarbonHybrid::Sp2Alkene | CarbonHybrid::SpAllene => SubstituentKind::Alkenyl,
            CarbonHybrid::Sp2Imine => SubstituentKind::Imine,
            CarbonHybrid::SpAlkyne => SubstituentKind::Alkynyl,
            CarbonHybrid::SpNitrile => SubstituentKind::Nitrile,
            CarbonHybrid::Sp2Carbonyl => {
                if is_acid_ester_amide_carbonyl(env, sub) {
                    SubstituentKind::CarbonylAcidEsterAmide
                } else {
                    SubstituentKind::CarbonylKetoneAld
                }
            }
            _ => SubstituentKind::Alkyl,
        },
        _ => SubstituentKind::Other,
    }
}

/// Aromatic substituent increments `(d_ipso, d_ortho, d_meta, d_para)` for 13C (base 128.5 ppm)
/// and `(h_ortho, h_meta, h_para)` for 1H (base 7.27 ppm); literature-initialized from
/// Pretsch et al. (2009), tuned on `R2_DEV`.
fn benzene_substituent_increments(
    env: &TopologicalEnv,
    ring_c: usize,
    sub: usize,
) -> ([f64; 4], [f64; 3]) {
    match classify_substituent(env, ring_c, sub) {
        SubstituentKind::Alkyl => {
            let c_deg = env.edges[sub].len();
            match c_deg {
                1 => ([9.3, 0.7, -0.1, -2.9], [-0.15, -0.10, -0.18]), // -CH3
                2 => ([15.6, -0.4, -0.1, -2.6], [-0.14, -0.06, -0.17]), // -CH2R (e.g. -CH2iPr)
                3 => ([20.1, -2.0, -0.0, -2.5], [-0.10, -0.04, -0.14]), // -CHR2
                _ => {
                    let n_f = env.edges[sub]
                        .iter()
                        .filter(|e| e.to != ring_c && env.atoms[e.to].el == "F")
                        .count();
                    if n_f >= 3 {
                        ([2.3, -3.1, 0.5, 3.5], [0.32, 0.16, 0.22]) // -CF3
                    } else if n_f == 2 {
                        ([6.5, -2.5, 0.3, 2.2], [0.24, 0.12, 0.16]) // -CF2R
                    } else {
                        ([22.4, -3.1, -0.2, -2.9], [0.02, -0.08, -0.16]) // -CR3
                    }
                }
            }
        }
        SubstituentKind::Aryl => {
            let r5s = find_all_aromatic_5rings_containing(env, sub);
            if !r5s.is_empty() {
                let mut c_sum = [0.0; 4];
                let mut h_sum = [0.0; 3];
                for r5 in &r5s {
                    let n_het = r5.iter().filter(|&&rv| env.atoms[rv].el != "C").count();
                    let (ci, hi) = if n_het >= 2 {
                        ([6.5, -1.0, 0.3, 0.5], [0.35, 0.12, 0.12])
                    } else {
                        ([9.5, -1.5, 0.4, -0.5], [0.30, 0.12, 0.10])
                    };
                    for k in 0..4 {
                        c_sum[k] += ci[k];
                    }
                    for k in 0..3 {
                        h_sum[k] += hi[k];
                    }
                }
                let inv = 1.0 / (r5s.len() as f64);
                (
                    [
                        c_sum[0] * inv,
                        c_sum[1] * inv,
                        c_sum[2] * inv,
                        c_sum[3] * inv,
                    ],
                    [h_sum[0] * inv, h_sum[1] * inv, h_sum[2] * inv],
                )
            } else {
                let r6s = find_all_aromatic_6rings_containing(env, sub);
                if !r6s.is_empty() {
                    let mut c_sum = [0.0; 4];
                    let mut h_sum = [0.0; 3];
                    for r6 in &r6s {
                        let n_het = r6.iter().filter(|&&rv| env.atoms[rv].el != "C").count();
                        let (ci, hi) = if n_het >= 2 {
                            ([8.5, -0.5, 0.4, 0.5], [0.38, 0.14, 0.14])
                        } else if n_het == 1 {
                            ([10.5, -0.8, 0.4, 0.0], [0.34, 0.13, 0.12])
                        } else {
                            ([13.1, -1.1, 0.4, -1.2], [0.30, 0.12, 0.10])
                        };
                        for k in 0..4 {
                            c_sum[k] += ci[k];
                        }
                        for k in 0..3 {
                            h_sum[k] += hi[k];
                        }
                    }
                    let inv = 1.0 / (r6s.len() as f64);
                    (
                        [
                            c_sum[0] * inv,
                            c_sum[1] * inv,
                            c_sum[2] * inv,
                            c_sum[3] * inv,
                        ],
                        [h_sum[0] * inv, h_sum[1] * inv, h_sum[2] * inv],
                    )
                } else {
                    ([13.1, -1.1, 0.4, -1.2], [0.30, 0.12, 0.10])
                }
            }
        }
        SubstituentKind::Alkenyl => ([9.1, -2.3, 0.2, -0.8], [0.13, 0.04, -0.05]),
        SubstituentKind::Imine => ([6.5, -0.8, 0.2, 1.5], [0.35, 0.10, 0.15]),
        SubstituentKind::Alkynyl => ([-6.2, 3.6, -0.4, -0.3], [0.19, 0.02, 0.05]),
        SubstituentKind::CarbonylKetoneAld => {
            if env.atoms[sub].h >= 1 {
                ([8.2, 1.2, 0.6, 5.8], [0.58, 0.21, 0.27]) // -CHO
            } else {
                ([8.9, 0.1, -0.1, 4.4], [0.62, 0.14, 0.21]) // -COR (acetophenone)
            }
        }
        SubstituentKind::CarbonylAcidEsterAmide => {
            let has_oh = env.edges[sub]
                .iter()
                .any(|e| env.atoms[e.to].el == "O" && env.atoms[e.to].h >= 1);
            let has_n = env.edges[sub]
                .iter()
                .any(|e| e.to != ring_c && env.atoms[e.to].el == "N");
            if has_oh {
                ([2.1, 1.6, -0.1, 5.2], [0.80, 0.16, 0.25]) // -COOH
            } else if has_n {
                ([5.0, -1.2, 0.1, 3.4], [0.55, 0.12, 0.18]) // -CONR2
            } else {
                ([2.0, 1.2, -0.1, 4.3], [0.74, 0.14, 0.20]) // -COOR
            }
        }
        SubstituentKind::Nitrile => ([-15.7, 3.6, 0.7, 4.3], [0.36, 0.18, 0.28]),
        SubstituentKind::Nitro => ([19.9, -4.9, 0.9, 6.1], [0.95, 0.26, 0.38]),
        SubstituentKind::Sulfonyl => ([12.3, -1.4, 0.8, 5.1], [0.68, 0.25, 0.32]),
        SubstituentKind::Sulfinyl => ([17.6, -5.0, 1.1, 2.4], [0.40, 0.16, 0.18]),
        SubstituentKind::Thio => ([10.1, -1.6, 0.2, -3.5], [0.05, -0.06, -0.12]),
        SubstituentKind::Hydroxy => ([26.9, -12.8, 1.4, -7.4], [-0.53, -0.14, -0.42]),
        SubstituentKind::Alkoxy => ([31.4, -14.4, 1.0, -7.7], [-0.45, -0.09, -0.37]),
        SubstituentKind::Acyloxy => ([22.4, -7.1, 0.4, -3.2], [-0.21, 0.08, -0.08]),
        SubstituentKind::Amino => {
            if env.aromatic[sub] {
                ([11.5, -8.2, 0.8, -3.5], [0.05, 0.05, -0.08]) // N-aryl pyrrole/indole/azole
            } else if env.edges[sub].iter().any(|e| {
                e.to != ring_c
                    && env.bonds[e.bond_idx].order == 2
                    && env.atoms[e.to].el == "C"
                    && classify_carbon_hybrid(env, e.to) == CarbonHybrid::SpCumulene
            }) {
                ([5.0, -3.8, 1.1, -2.8], [-0.20, 0.05, -0.10]) // -N=C=O / -N=C=S
            } else if env.edges[sub].iter().any(|e| {
                e.to != ring_c
                    && (env.bonds[e.bond_idx].order == 2 || env.kekule_variable_bonds[e.bond_idx])
                    && env.atoms[e.to].el == "C"
            }) {
                ([23.0, -7.5, 0.8, -2.5], [-0.05, 0.05, -0.10]) // -N=CR2 Schiff base
            } else if env.atoms[sub].h == 2 {
                ([18.2, -13.4, 0.8, -10.0], [-0.65, -0.18, -0.58]) // -NH2
            } else {
                ([21.5, -16.0, 0.7, -11.8], [-0.66, -0.16, -0.62]) // -NHR / -NR2
            }
        }
        SubstituentKind::Ammonium => ([0.1, -5.8, 2.2, 2.0], [0.40, 0.26, 0.25]),
        SubstituentKind::AmidoN => ([9.7, -8.1, 0.2, -4.4], [0.24, 0.02, -0.18]),
        SubstituentKind::Fluoro => ([34.8, -12.9, 1.4, -4.5], [-0.30, -0.02, -0.22]),
        SubstituentKind::Chloro => ([6.3, 0.4, 1.4, -1.9], [0.03, -0.02, -0.09]),
        SubstituentKind::Bromo => ([-5.8, 3.2, 1.6, -1.6], [0.21, -0.08, -0.04]),
        SubstituentKind::Iodo => ([-34.1, 8.9, 1.6, -1.1], [0.40, -0.25, -0.03]),
        SubstituentKind::Silyl => ([11.7, 4.9, -0.7, 0.4], [0.22, 0.06, 0.04]),
        SubstituentKind::Phosphoryl => ([4.0, 3.5, 0.2, 3.2], [0.45, 0.15, 0.20]),
        SubstituentKind::Boron => ([3.0, 6.4, -0.6, 2.4], [0.52, 0.11, 0.16]),
        SubstituentKind::Other => ([2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    }
}

/// Predict 13C chemical shift for imine / oxime / hydrazone / amidine / guanidine carbons (C=N),
/// literature-initialized from Pretsch et al. (2009) Ch. 5 and Kalinowski et al. (1988), tuned on `R2_DEV`.
fn predict_imine_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    let dbl_n = env.edges[c]
        .iter()
        .find(|e| env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].el == "N")
        .map(|e| e.to);
    predict_imine_c13_for_dbl(env, c, dbl_n)
}

fn predict_imine_c13_for_dbl(
    env: &TopologicalEnv,
    c: usize,
    dbl_n: Option<usize>,
) -> (f64, f64, usize) {
    let mut n_sub_is_o = false;
    let mut n_sub_is_n = false;
    let mut n_sub_is_acyl = false;
    if let Some(n_idx) = dbl_n {
        for e in &env.edges[n_idx] {
            if e.to == c {
                continue;
            }
            match env.atoms[e.to].el.as_str() {
                "O" => n_sub_is_o = true,
                "N" => n_sub_is_n = true,
                "C" if is_carbonyl_carbon(env, e.to) => n_sub_is_acyl = true,
                _ => {}
            }
        }
    }

    let mut n_o = 0usize;
    let mut n_n = 0usize;
    let mut n_s = 0usize;
    let mut n_hal = 0usize;
    let mut n_aryl = 0usize;
    let mut n_alkenyl = 0usize;
    let mut n_alkyl = 0usize;
    for e in &env.edges[c] {
        if Some(e.to) == dbl_n {
            continue;
        }
        match classify_substituent(env, c, e.to) {
            SubstituentKind::Hydroxy | SubstituentKind::Alkoxy | SubstituentKind::Acyloxy => {
                n_o += 1
            }
            SubstituentKind::Amino | SubstituentKind::Ammonium | SubstituentKind::AmidoN => {
                n_n += 1
            }
            SubstituentKind::Thio | SubstituentKind::Sulfonyl | SubstituentKind::Sulfinyl => {
                n_s += 1
            }
            SubstituentKind::Fluoro
            | SubstituentKind::Chloro
            | SubstituentKind::Bromo
            | SubstituentKind::Iodo => n_hal += 1,
            SubstituentKind::Aryl => n_aryl += 1,
            SubstituentKind::Alkenyl | SubstituentKind::Imine => n_alkenyl += 1,
            SubstituentKind::Alkyl => n_alkyl += 1,
            _ => {}
        }
    }
    let is_aldimine =
        env.atoms[c].h >= 1 || (n_o + n_n + n_s + n_hal + n_aryl + n_alkenyl + n_alkyl) <= 1;
    let in_5ring = !find_all_simple_cycles_containing(env, c, 5, false).is_empty();
    let in_6ring = !in_5ring && !find_all_simple_cycles_containing(env, c, 6, false).is_empty();

    let mut shift = if n_n >= 2 {
        154.5 // guanidine / aminotriazole
    } else if n_n == 1 && n_o >= 1 {
        156.5 // isourea / amino-oxazoline
    } else if n_n == 1 && n_s >= 1 {
        161.0 // isothiourea / amino-thiazoline
    } else if n_n == 1 {
        if n_aryl >= 1 {
            155.5 // aryl amidine
        } else {
            153.8 // amidine / hydrazonamide
        }
    } else if n_o >= 1 {
        if is_aldimine {
            159.0 // formimidate
        } else if n_aryl >= 1 {
            160.5 // aryl imidate / oxazoline
        } else {
            162.5 // alkyl imidate / oxazoline
        }
    } else if n_s >= 1 {
        if is_aldimine {
            159.5
        } else if n_aryl >= 1 {
            165.5 // aryl thiazoline
        } else {
            168.5 // thioimidate / thiazoline
        }
    } else if n_hal >= 1 {
        143.0 // imidoyl halide
    } else if n_sub_is_o {
        // Oxime / O-alkyl oxime
        if is_aldimine {
            if n_aryl >= 1 {
                149.5
            } else {
                150.5
            }
        } else if n_aryl >= 1 {
            155.5
        } else {
            158.0
        }
    } else if n_sub_is_n {
        // Hydrazone / semicarbazone / azine
        if is_aldimine {
            if n_aryl >= 1 {
                145.5
            } else {
                142.5
            }
        } else if n_aryl >= 1 {
            151.5
        } else {
            153.0
        }
    } else if n_sub_is_acyl {
        if is_aldimine {
            156.0
        } else {
            163.0
        }
    } else {
        // Standard aldimine / ketimine (Schiff base)
        if is_aldimine {
            if n_aryl >= 1 {
                159.5
            } else if n_alkenyl >= 1 {
                158.0
            } else {
                161.5
            }
        } else if n_aryl >= 2 {
            164.5
        } else if n_aryl == 1 {
            163.0
        } else {
            167.0
        }
    };

    if in_5ring && (n_sub_is_n || n_n >= 1) {
        shift += 5.5;
    } else if in_5ring && (n_o == 0 && n_s == 0 && n_n == 0) {
        shift += 2.5;
    } else if in_6ring && !n_sub_is_o && !n_sub_is_n && (n_o == 0 && n_s == 0 && n_n == 0) {
        shift -= 3.5;
    }
    (shift, 4.0, 0)
}

/// Predict 13C chemical shift for C=C alkene carbons: literature-initialized from Pretsch et al.
/// (2009) Ch. 4 and Dorman-Jautelat-Roberts (1971) (base 123.3 ppm, alpha/beta substituent
/// increments), with beta-alkyl, geminal, push-pull conjugation, and 5/6-ring terms tuned on `R2_DEV`.
fn predict_alkene_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    if env.atom_kekule_variable[c] {
        let mut shifts: Vec<f64> = env.edges[c]
            .iter()
            .filter(|e| env.kekule_variable_bonds[e.bond_idx])
            .map(|e| {
                if env.atoms[e.to].el == "N" {
                    predict_imine_c13_for_dbl(env, c, Some(e.to)).0
                } else {
                    predict_alkene_c13_for_dbl(env, c, Some(e.to)).0
                }
            })
            .collect();
        if !shifts.is_empty() {
            shifts.sort_by(f64::total_cmp);
            let mean = shifts.iter().sum::<f64>() / (shifts.len() as f64);
            return (mean, 3.5, 0);
        }
    }
    let dbl = env.edges[c]
        .iter()
        .find(|e| env.bonds[e.bond_idx].order == 2)
        .map(|e| e.to);
    predict_alkene_c13_for_dbl(env, c, dbl)
}

fn predict_alkene_c13_for_dbl(
    env: &TopologicalEnv,
    c: usize,
    dbl: Option<usize>,
) -> (f64, f64, usize) {
    let mut shift = 123.3;

    let mut n_self_c = 0usize;
    let mut self_has_acceptor = false;
    let mut self_incs: Vec<f64> = Vec::new();

    for e in &env.edges[c] {
        if Some(e.to) == dbl {
            continue;
        }
        let kind = classify_substituent(env, c, e.to);
        if matches!(
            kind,
            SubstituentKind::Alkyl
                | SubstituentKind::Aryl
                | SubstituentKind::Alkenyl
                | SubstituentKind::Imine
                | SubstituentKind::Alkynyl
                | SubstituentKind::CarbonylKetoneAld
                | SubstituentKind::CarbonylAcidEsterAmide
                | SubstituentKind::Nitrile
        ) {
            n_self_c += 1;
        }
        if matches!(
            kind,
            SubstituentKind::CarbonylKetoneAld
                | SubstituentKind::CarbonylAcidEsterAmide
                | SubstituentKind::Nitrile
                | SubstituentKind::Nitro
                | SubstituentKind::Sulfonyl
        ) {
            self_has_acceptor = true;
        }
        let inc = match kind {
            SubstituentKind::Alkyl => {
                let mut beta_c = 0usize;
                let mut beta_ewg = false;
                for x in &env.edges[e.to] {
                    if x.to == c {
                        continue;
                    }
                    if env.atoms[x.to].el == "C" {
                        beta_c += 1;
                    } else if matches!(
                        env.atoms[x.to].el.as_str(),
                        "O" | "N" | "F" | "Cl" | "Br" | "I"
                    ) {
                        beta_ewg = true;
                    }
                }
                let beta_inc = match beta_c {
                    0 => 0.0,
                    1 => 6.2,
                    2 => 10.6,
                    _ => 13.5,
                };
                let ewg_adj = if beta_ewg { -3.2 } else { 0.0 };
                10.6 + beta_inc + ewg_adj // alpha-CH3 = +10.6 (Pretsch); beta_inc/ewg tuned on R2_DEV
            }
            SubstituentKind::Aryl => 13.2,
            SubstituentKind::Alkenyl => 13.6,
            SubstituentKind::Imine => 9.0,
            SubstituentKind::Alkynyl => 0.5,
            SubstituentKind::CarbonylKetoneAld => 12.2,
            SubstituentKind::CarbonylAcidEsterAmide => 5.2,
            SubstituentKind::Nitrile => -15.0,
            SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => 27.5,
            SubstituentKind::Acyloxy => 18.0,
            SubstituentKind::Amino => {
                let aryl_n = env.edges[e.to]
                    .iter()
                    .any(|x| x.to != c && env.aromatic[x.to]);
                if aryl_n {
                    13.0
                } else {
                    22.0
                }
            }
            SubstituentKind::AmidoN => 13.0,
            SubstituentKind::Thio => 8.0,
            SubstituentKind::Sulfonyl => 15.0,
            SubstituentKind::Sulfinyl => 12.0,
            SubstituentKind::Chloro => 2.8,
            SubstituentKind::Bromo => -8.0,
            SubstituentKind::Iodo => -38.0,
            SubstituentKind::Fluoro => 24.9,
            SubstituentKind::Nitro => 22.0,
            SubstituentKind::Silyl => 12.0,
            SubstituentKind::Phosphoryl => 8.5,
            SubstituentKind::Boron => 10.0,
            _ => 4.0,
        };
        self_incs.push(inc);
    }
    self_incs.sort_by(f64::total_cmp);
    for inc in self_incs {
        shift += inc;
    }

    if n_self_c >= 2 {
        shift -= 4.5; // geminal C-C steric compression on sp2 carbon (Dorman-Jautelat-Roberts / R2_DEV)
    }

    let mut other_has_strong_donor = false;
    let mut n_other_subs = 0usize;
    let mut n_other_c = 0usize;
    if let Some(other_c) = dbl {
        let mut other_incs: Vec<f64> = Vec::new();
        for e in &env.edges[other_c] {
            if e.to == c {
                continue;
            }
            n_other_subs += 1;
            let kind = classify_substituent(env, other_c, e.to);
            if matches!(
                kind,
                SubstituentKind::Alkyl
                    | SubstituentKind::Aryl
                    | SubstituentKind::Alkenyl
                    | SubstituentKind::Imine
                    | SubstituentKind::Alkynyl
                    | SubstituentKind::CarbonylKetoneAld
                    | SubstituentKind::CarbonylAcidEsterAmide
                    | SubstituentKind::Nitrile
            ) {
                n_other_c += 1;
            }
            if kind == SubstituentKind::Amino
                && !env.edges[e.to]
                    .iter()
                    .any(|x| x.to != other_c && env.aromatic[x.to])
            {
                other_has_strong_donor = true;
            }
            let inc = match kind {
                SubstituentKind::Alkyl => {
                    let beta_c = env.edges[e.to]
                        .iter()
                        .filter(|x| x.to != other_c && env.atoms[x.to].el == "C")
                        .count();
                    -7.9 - (beta_c.min(3) as f64) * 0.9 // beta-CH3 = -7.9 (Pretsch); chain slope tuned on R2_DEV
                }
                SubstituentKind::Aryl => -10.5,
                SubstituentKind::Alkenyl => -6.5,
                SubstituentKind::Imine => -4.5,
                SubstituentKind::Alkynyl => 5.5,
                SubstituentKind::CarbonylKetoneAld => 9.0,
                SubstituentKind::CarbonylAcidEsterAmide => 8.8,
                SubstituentKind::Nitrile => 14.0,
                SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => -37.0,
                SubstituentKind::Acyloxy => -25.0,
                SubstituentKind::Amino => {
                    let aryl_n = env.edges[e.to]
                        .iter()
                        .any(|x| x.to != other_c && env.aromatic[x.to]);
                    if aryl_n {
                        -20.5
                    } else {
                        -31.5
                    }
                }
                SubstituentKind::AmidoN => -20.0,
                SubstituentKind::Thio => -9.0,
                SubstituentKind::Sulfonyl => 10.0,
                SubstituentKind::Sulfinyl => 8.0,
                SubstituentKind::Chloro => -6.0,
                SubstituentKind::Bromo => -1.5,
                SubstituentKind::Iodo => 7.0,
                SubstituentKind::Fluoro => -33.0,
                SubstituentKind::Nitro => -5.0,
                SubstituentKind::Silyl => 6.0,
                SubstituentKind::Phosphoryl => 6.0,
                SubstituentKind::Boron => 8.0,
                _ => -2.0,
            };
            other_incs.push(inc);
        }
        other_incs.sort_by(f64::total_cmp);
        for inc in other_incs {
            shift += inc;
        }
    }

    if n_other_c >= 2 {
        shift += 2.0; // geminal disubstitution on other_c relieves beta shielding (Dorman-Jautelat-Roberts / R2_DEV)
    }
    if self_has_acceptor && other_has_strong_donor {
        shift -= 3.5;
    }

    // Ring strain & cis crowding corrections for endocyclic alkenes (tuned on R2_DEV)
    let in_5ring = !find_all_simple_cycles_containing(env, c, 5, false).is_empty();
    let in_6ring = !in_5ring && !find_all_simple_cycles_containing(env, c, 6, false).is_empty();
    if in_6ring && n_self_c >= 1 && n_other_subs >= 1 {
        shift -= if n_self_c >= 2 || n_other_c >= 2 {
            4.2
        } else {
            2.0
        };
    } else if in_5ring && n_self_c >= 1 && n_other_subs >= 1 {
        shift += 3.5;
    }

    (shift, 3.5, 0)
}

/// Predict 13C chemical shift `(ppm, sd_ppm, level)` for carbon `c` using substituent additivity
/// (literature-initialized from Grant-Paul, Lindeman-Adams, Pretsch, Kalinowski, and Silverstein;
/// tuned on `R2_DEV`).
fn predict_c13_additivity(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    match classify_carbon_hybrid(env, c) {
        CarbonHybrid::HaptoCp => {
            let sub_count = env.edges[c]
                .iter()
                .filter(|e| e.bond_sym != "~" && e.bond_sym != "^")
                .count();
            let shift = 68.5 + (sub_count as f64) * 10.5;
            (shift, 3.8, 0)
        }
        CarbonHybrid::HaptoArene => (86.0, 4.2, 0),
        CarbonHybrid::SpNitrile => {
            let mut shift = 117.6;
            for e in &env.edges[c] {
                if env.bonds[e.bond_idx].order == 1 {
                    match classify_substituent(env, c, e.to) {
                        SubstituentKind::Aryl => shift = 117.5,
                        SubstituentKind::Alkenyl | SubstituentKind::Imine => shift = 115.8,
                        SubstituentKind::Alkyl => {
                            let has_ewg = env.edges[e.to].iter().any(|x| {
                                x.to != c
                                    && is_electronegative_hetero_kind(classify_substituent(
                                        env, e.to, x.to,
                                    ))
                            });
                            if has_ewg {
                                shift = 115.2;
                            }
                        }
                        _ => {}
                    }
                }
            }
            (shift, 2.8, 0)
        }
        CarbonHybrid::SpAlkyne => {
            // Literature-initialized from Pretsch (2009) Ch. 4 alkyne 13C increments (base 71.9 ppm), tuned on R2_DEV
            let mut shift = 71.9;
            let triple_nb = env.edges[c]
                .iter()
                .find(|e| env.bonds[e.bond_idx].order == 3)
                .map(|e| e.to);
            let mut self_incs = Vec::new();
            for e in &env.edges[c] {
                if Some(e.to) == triple_nb {
                    continue;
                }
                self_incs.push(match classify_substituent(env, c, e.to) {
                    SubstituentKind::Alkyl => {
                        let c_deg = env.edges[e.to].len();
                        let has_hetero = env.edges[e.to].iter().any(|x| {
                            x.to != c
                                && matches!(
                                    env.atoms[x.to].el.as_str(),
                                    "O" | "N" | "F" | "Cl" | "Br" | "I"
                                )
                        });
                        let base_inc = match c_deg {
                            1 => 10.5,
                            2 => 15.5,
                            3 => 19.5,
                            _ => 22.0,
                        };
                        if has_hetero {
                            base_inc - 5.0
                        } else {
                            base_inc
                        }
                    }
                    SubstituentKind::Aryl => 11.5,
                    SubstituentKind::Alkenyl | SubstituentKind::Imine => 10.0,
                    SubstituentKind::Alkynyl => -4.5,
                    SubstituentKind::CarbonylKetoneAld
                    | SubstituentKind::CarbonylAcidEsterAmide => 4.5,
                    SubstituentKind::Silyl => 16.0,
                    SubstituentKind::Alkoxy => 28.0,
                    _ => 5.0,
                });
            }
            self_incs.sort_by(f64::total_cmp);
            for inc in self_incs {
                shift += inc;
            }
            if let Some(other_c) = triple_nb {
                let mut other_incs = Vec::new();
                for e in &env.edges[other_c] {
                    if e.to == c {
                        continue;
                    }
                    other_incs.push(match classify_substituent(env, other_c, e.to) {
                        SubstituentKind::Alkyl => {
                            let c_deg = env.edges[e.to].len();
                            match c_deg {
                                1 => -5.5,
                                2 => -4.5,
                                _ => -3.5,
                            }
                        }
                        SubstituentKind::Aryl => 5.0,
                        SubstituentKind::Alkenyl | SubstituentKind::Imine => 4.0,
                        SubstituentKind::Alkynyl => -4.0,
                        SubstituentKind::CarbonylKetoneAld
                        | SubstituentKind::CarbonylAcidEsterAmide => 8.0,
                        SubstituentKind::Silyl => 20.0,
                        SubstituentKind::Alkoxy => -38.0,
                        _ => 0.0,
                    });
                }
                other_incs.sort_by(f64::total_cmp);
                for inc in other_incs {
                    shift += inc;
                }
            }
            (shift, 3.2, 0)
        }
        CarbonHybrid::SpAllene => {
            let is_central = env.edges[c]
                .iter()
                .filter(|e| env.bonds[e.bond_idx].order == 2)
                .count()
                >= 2;
            if is_central {
                (208.0, 4.2, 0)
            } else {
                (76.5, 4.0, 0)
            }
        }
        CarbonHybrid::SpCumulene => {
            let has_o = env.edges[c]
                .iter()
                .any(|e| env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].el == "O");
            let has_s = env.edges[c]
                .iter()
                .any(|e| env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].el == "S");
            let n_n = env.edges[c]
                .iter()
                .filter(|e| env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].el == "N")
                .count();
            let shift = if has_o && n_n >= 1 {
                123.5 // isocyanate R-N=C=O
            } else if has_s && n_n >= 1 {
                133.5 // isothiocyanate R-N=C=S
            } else if n_n >= 2 {
                138.5 // carbodiimide R-N=C=N-R
            } else if has_o {
                194.0 // ketene C=C=O
            } else {
                140.0
            };
            (shift, 3.8, 0)
        }
        CarbonHybrid::Sp2Imine => predict_imine_c13(env, c),
        CarbonHybrid::Sp2Carbonyl => {
            // Check hetero/aryl/alkyl neighbors on the carbonyl carbon
            let mut has_thio = false;
            let mut n_oh = 0;
            let mut n_or = 0;
            let mut n_nr2 = 0;
            let mut n_sr = 0;
            let mut n_hal = 0;
            let mut n_aryl = 0;
            let mut n_alkenyl = 0;
            let mut n_alkyl = 0;
            let mut alpha_amino = false;
            let mut alpha_ewg_sp3 = false;
            let mut alpha_polyhalo = false;
            let mut aryl_neighbor_in_5ring = false;
            let mut alkenyl_with_beta_o = false;
            let mut alkenyl_with_beta_n = false;
            for e in &env.edges[c] {
                let b = &env.bonds[e.bond_idx];
                if b.order == 2
                    && matches!(env.atoms[e.to].el.as_str(), "O" | "S")
                    && env.edges[e.to].len() == 1
                {
                    if env.atoms[e.to].el == "S" {
                        has_thio = true;
                    }
                    continue;
                }
                match classify_substituent(env, c, e.to) {
                    SubstituentKind::Hydroxy => n_oh += 1,
                    SubstituentKind::Alkoxy | SubstituentKind::Acyloxy => n_or += 1,
                    SubstituentKind::Amino | SubstituentKind::AmidoN => n_nr2 += 1,
                    SubstituentKind::Thio => n_sr += 1,
                    SubstituentKind::Fluoro
                    | SubstituentKind::Chloro
                    | SubstituentKind::Bromo
                    | SubstituentKind::Iodo => n_hal += 1,
                    SubstituentKind::Aryl => {
                        n_aryl += 1;
                        if !find_all_simple_cycles_containing(env, e.to, 5, true).is_empty() {
                            aryl_neighbor_in_5ring = true;
                        }
                    }
                    SubstituentKind::Alkenyl
                    | SubstituentKind::Imine
                    | SubstituentKind::Alkynyl => {
                        n_alkenyl += 1;
                        // Check if conjugated beta-atom across C=C has O or N (chromone/pyrone/enaminone)
                        for x in &env.edges[e.to] {
                            if x.to == c
                                || !(env.bonds[x.bond_idx].order == 2
                                    || env.kekule_variable_bonds[x.bond_idx])
                            {
                                continue;
                            }
                            let dbl = x.to;
                            if env.edges[dbl]
                                .iter()
                                .any(|y| y.to != e.to && env.atoms[y.to].el == "O")
                            {
                                alkenyl_with_beta_o = true;
                            }
                            if env.edges[dbl]
                                .iter()
                                .any(|y| y.to != e.to && env.atoms[y.to].el == "N")
                            {
                                alkenyl_with_beta_n = true;
                            }
                        }
                    }
                    SubstituentKind::Alkyl => {
                        n_alkyl += 1;
                        let mut hal_cnt = 0usize;
                        for x in &env.edges[e.to] {
                            if x.to == c {
                                continue;
                            }
                            let xk = classify_substituent(env, e.to, x.to);
                            if matches!(xk, SubstituentKind::Amino | SubstituentKind::Ammonium) {
                                alpha_amino = true;
                            }
                            if matches!(
                                xk,
                                SubstituentKind::Hydroxy
                                    | SubstituentKind::Alkoxy
                                    | SubstituentKind::Acyloxy
                                    | SubstituentKind::AmidoN
                                    | SubstituentKind::Fluoro
                                    | SubstituentKind::Chloro
                                    | SubstituentKind::Bromo
                                    | SubstituentKind::Iodo
                                    | SubstituentKind::Sulfonyl
                                    | SubstituentKind::Nitrile
                            ) {
                                alpha_ewg_sp3 = true;
                            }
                            if matches!(xk, SubstituentKind::Fluoro | SubstituentKind::Chloro) {
                                hal_cnt += 1;
                            }
                        }
                        if hal_cnt >= 2 {
                            alpha_polyhalo = true;
                        }
                    }
                    _ => {}
                }
            }
            let rings6 = find_all_simple_cycles_containing(env, c, 6, false);
            let in_6ring = !rings6.is_empty();
            let in_5ring =
                !in_6ring && !find_all_simple_cycles_containing(env, c, 5, false).is_empty();
            let in_4ring = !in_6ring
                && !in_5ring
                && !find_all_simple_cycles_containing(env, c, 4, false).is_empty();
            let ring6_has_beta_o = rings6.iter().any(|r| {
                r.iter()
                    .any(|&rv| env.atoms[rv].el == "O" && env.edges[rv].iter().all(|x| x.to != c))
            });
            let is_quinone = rings6.iter().any(|r| {
                r.iter()
                    .filter(|&&rv| rv != c && is_carbonyl_carbon(env, rv))
                    .count()
                    >= 1
            });

            let mut shift = if n_sr >= 1 && (n_or + n_oh + n_nr2) == 0 && !has_thio {
                195.5 // thioester RC(=O)SR
            } else if n_sr >= 2 && has_thio {
                198.0 // trithiocarbonate (shift += 24 below -> 222)
            } else if n_sr >= 1 && n_nr2 >= 1 {
                if has_thio {
                    174.0
                } else {
                    167.0
                } // dithiocarbamate / thiocarbamate
            } else if n_sr >= 1 && (n_or + n_oh) >= 1 {
                if has_thio {
                    190.0
                } else {
                    171.0
                } // xanthate / thiocarbonate
            } else if n_or + n_oh >= 2 {
                154.5 // carbonate / carbonic acid
            } else if (n_or + n_oh == 1) && n_nr2 == 1 {
                156.5 // carbamate
            } else if n_nr2 >= 2 {
                if env.aromatic[c] || in_6ring {
                    152.0 // cyclic conjugated / xanthine / uracil C2=O urea
                } else {
                    158.0 // acyclic urea
                }
            } else if n_oh == 1 {
                if alpha_amino {
                    175.5 // alpha-amino acid COOH / COO-
                } else if n_aryl >= 1 {
                    169.8 // benzoic acid
                } else if n_alkenyl >= 1 {
                    169.2 // alpha,beta-unsaturated carboxylic acid
                } else if env.atoms[c].h >= 1 {
                    166.3 // formic acid
                } else if alpha_polyhalo {
                    162.5 // CF3COOH / CCl3COOH
                } else if alpha_ewg_sp3 {
                    170.8 // alpha-hetero carboxylic acid
                } else {
                    177.2 // aliphatic carboxylic acid (Ibuprofen ~179.7 with branching)
                }
            } else if n_or == 1 {
                if in_5ring && n_alkenyl == 0 && n_aryl == 0 {
                    177.0 // gamma-lactone
                } else if in_5ring {
                    172.5 // butenolide / phthalide
                } else if in_6ring && (n_aryl >= 1 || n_alkenyl >= 1) {
                    162.0 // coumarin / 2-pyrone
                } else if in_6ring {
                    171.5 // delta-lactone
                } else if n_aryl >= 1 || n_alkenyl >= 1 {
                    166.5 // benzoate / acrylate / cinnamate ester
                } else if env.atoms[c].h >= 1 {
                    161.0 // formate ester
                } else if alpha_polyhalo {
                    158.5 // trifluoroacetate / trichloroacetate
                } else if alpha_ewg_sp3 {
                    167.5 // alpha-hetero ester
                } else {
                    171.2 // aliphatic ester (ethyl acetate = 171.2)
                }
            } else if n_nr2 == 1 {
                if n_aryl >= 1 {
                    if env.aromatic[c] && aryl_neighbor_in_5ring {
                        156.0 // xanthine / purinone C6=O conjugated with 5-ring
                    } else if env.aromatic[c] || in_6ring {
                        162.5 // pyridone / quinolone / cyclic conjugated lactam
                    } else {
                        167.5 // benzamide
                    }
                } else if n_alkenyl >= 1 {
                    165.5 // acrylamide / pyridone / conjugated lactam
                } else if env.atoms[c].h >= 1 {
                    162.5 // formamide (DMF = 162.5)
                } else if in_4ring {
                    167.0 // beta-lactam
                } else if in_5ring {
                    176.5 // gamma-lactam
                } else if in_6ring {
                    169.5 // delta-lactam
                } else if alpha_polyhalo {
                    158.0 // trifluoroacetamide
                } else if alpha_ewg_sp3 {
                    168.0 // alpha-hetero amide
                } else {
                    171.5
                }
            } else if n_hal >= 1 {
                169.5 // acyl halide
            } else if env.atoms[c].h >= 1 {
                if n_aryl >= 1 {
                    if aryl_neighbor_in_5ring {
                        180.5 // furfural / thiophene-2-carbaldehyde / pyrrole-2-carbaldehyde
                    } else {
                        192.0 // benzaldehyde
                    }
                } else if n_alkenyl >= 1 {
                    if alkenyl_with_beta_o || alkenyl_with_beta_n {
                        188.0 // push-pull enal
                    } else {
                        193.0 // acrolein / cinnamaldehyde
                    }
                } else {
                    201.5 // aliphatic aldehyde
                }
            } else {
                // Ketone
                if is_quinone {
                    182.5 // quinone
                } else if in_6ring && ring6_has_beta_o && (n_alkenyl >= 1 || n_aryl >= 1) {
                    178.0 // 4-pyrone / chromone / flavone / xanthone
                } else if n_aryl >= 1 && n_alkenyl >= 1 {
                    189.0 // chalcone / aryl-alkenyl ketone
                } else if n_aryl >= 2 {
                    196.0 // benzophenone
                } else if n_aryl == 1 {
                    196.8 // acetophenone / 4-bromoacetophenone ~197.0
                } else if n_alkenyl >= 2 {
                    186.5 // cross-conjugated dienone
                } else if n_alkenyl >= 1 {
                    if in_5ring {
                        206.5 // cyclopentenone
                    } else if in_6ring {
                        196.0 // cyclohexenone / cyclic enone
                    } else if alkenyl_with_beta_o || alkenyl_with_beta_n {
                        190.5 // enaminone / beta-diketone enol
                    } else {
                        196.8 // acyclic enone
                    }
                } else if in_5ring {
                    218.0 // cyclopentanone C=O
                } else if in_6ring {
                    211.0 // cyclohexanone C=O
                } else if in_4ring {
                    208.0 // cyclobutanone
                } else {
                    207.5 // dialkyl ketone
                }
            };
            // Slight branching adjustment on saturated aliphatic acids/ketones (not conjugated/aryl)
            if (n_oh == 1 || (n_oh == 0 && n_or == 0 && n_nr2 == 0 && n_sr == 0))
                && n_alkyl >= 1
                && n_aryl == 0
                && n_alkenyl == 0
                && !alpha_amino
                && !alpha_ewg_sp3
            {
                let mut bonus: f64 = 0.0;
                for e in &env.edges[c] {
                    if env.bonds[e.bond_idx].order == 1
                        && env.atoms[e.to].el == "C"
                        && !env.aromatic[e.to]
                        && classify_carbon_hybrid(env, e.to) == CarbonHybrid::Sp3
                    {
                        let branch = env.edges[e.to].len().saturating_sub(1);
                        if branch >= 2 {
                            bonus += 2.5;
                        }
                    }
                }
                shift += bonus.min(2.5);
            }
            let sd = if has_thio {
                let thio_delta = if env.aromatic[c] || in_6ring || in_5ring || n_nr2 >= 2 {
                    20.0
                } else {
                    24.0
                };
                shift += thio_delta;
                4.0
            } else if env.aromatic[c] || in_6ring {
                3.2
            } else {
                2.5
            };
            (shift, sd, 0)
        }
        CarbonHybrid::Sp2Alkene => predict_alkene_c13(env, c),
        CarbonHybrid::Sp2Aromatic => predict_aromatic_c13(env, c),
        CarbonHybrid::Sp3 => predict_sp3_c13(env, c),
    }
}

fn are_adjacent_in_env(env: &TopologicalEnv, a: usize, b: usize) -> bool {
    env.edges[a].iter().any(|e| e.to == b)
}

type AtomTopoSig = (usize, String, u8, Vec<(usize, String, &'static str, u8)>);

fn canonical_atom_sig(env: &TopologicalEnv, v: usize) -> (usize, &str, u8, usize) {
    (
        env.symmetry_class[v],
        env.labels[v].as_str(),
        env.atoms[v].h,
        env.edges[v].len(),
    )
}

fn atom_topo_sig(env: &TopologicalEnv, v: usize) -> AtomTopoSig {
    let mut nbs: Vec<(usize, String, &'static str, u8)> = env.edges[v]
        .iter()
        .map(|e| {
            (
                env.symmetry_class[e.to],
                env.labels[e.to].clone(),
                e.bond_sym,
                env.atoms[e.to].h,
            )
        })
        .collect();
    nbs.sort();
    (
        env.symmetry_class[v],
        env.labels[v].clone(),
        env.atoms[v].h,
        nbs,
    )
}

fn orient_cycle_canonically(env: &TopologicalEnv, cyc: &mut [usize]) {
    let m = cyc.len();
    if m <= 2 {
        return;
    }
    let mut fwd_better = (1..m).find_map(|k| {
        let a = canonical_atom_sig(env, cyc[k]);
        let b = canonical_atom_sig(env, cyc[m - k]);
        match a.cmp(&b) {
            std::cmp::Ordering::Less => Some(true),
            std::cmp::Ordering::Greater => Some(false),
            std::cmp::Ordering::Equal => None,
        }
    });
    if fwd_better.is_none() {
        fwd_better = (1..m).find_map(|k| {
            let a = atom_topo_sig(env, cyc[k]);
            let b = atom_topo_sig(env, cyc[m - k]);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => Some(true),
                std::cmp::Ordering::Greater => Some(false),
                std::cmp::Ordering::Equal => None,
            }
        });
    }
    if fwd_better == Some(false) {
        cyc[1..].reverse();
    }
}

fn is_path_chordless(env: &TopologicalEnv, path: &[usize]) -> bool {
    let len = path.len();
    if len < 4 {
        return true;
    }
    for i in 0..len {
        for j in (i + 2)..len {
            if i == 0 && j == len - 1 {
                continue;
            }
            if are_adjacent_in_env(env, path[i], path[j]) {
                return false;
            }
        }
    }
    true
}

/// Enumerate all chordless simple cycles of length `target_len` containing `c`,
/// deduplicated by vertex set, canonically oriented, and sorted by topological signature.
fn find_all_simple_cycles_containing(
    env: &TopologicalEnv,
    c: usize,
    target_len: usize,
    aromatic_no_carbonyl: bool,
) -> Vec<Vec<usize>> {
    if target_len < 3 || (aromatic_no_carbonyl && (!env.aromatic[c] || is_carbonyl_carbon(env, c)))
    {
        return Vec::new();
    }
    let mut path = vec![c];
    let mut seen_sets: BTreeSet<BTreeSet<usize>> = BTreeSet::new();
    let mut cycles: Vec<Vec<usize>> = Vec::new();

    fn dfs(
        env: &TopologicalEnv,
        cur: usize,
        target_len: usize,
        aromatic_no_carbonyl: bool,
        path: &mut Vec<usize>,
        seen_sets: &mut BTreeSet<BTreeSet<usize>>,
        cycles: &mut Vec<Vec<usize>>,
    ) {
        let start = path[0];
        if path.len() == target_len {
            let closes = env.edges[cur].iter().any(|e| {
                e.to == start
                    && (!aromatic_no_carbonyl || e.bond_sym == "*")
                    && e.bond_sym != "~"
                    && e.bond_sym != "^"
            });
            if closes && is_path_chordless(env, path) {
                let set: BTreeSet<usize> = path.iter().copied().collect();
                if seen_sets.insert(set) {
                    let mut cyc = path.clone();
                    orient_cycle_canonically(env, &mut cyc);
                    cycles.push(cyc);
                }
            }
            return;
        }
        for e in &env.edges[cur] {
            if e.bond_sym == "~" || e.bond_sym == "^" {
                continue;
            }
            if aromatic_no_carbonyl
                && (e.bond_sym != "*" || !env.aromatic[e.to] || is_carbonyl_carbon(env, e.to))
            {
                continue;
            }
            if !path.contains(&e.to) {
                path.push(e.to);
                dfs(
                    env,
                    e.to,
                    target_len,
                    aromatic_no_carbonyl,
                    path,
                    seen_sets,
                    cycles,
                );
                path.pop();
            }
        }
    }

    dfs(
        env,
        c,
        target_len,
        aromatic_no_carbonyl,
        &mut path,
        &mut seen_sets,
        &mut cycles,
    );
    cycles.sort_by_cached_key(|cyc| {
        cyc.iter()
            .map(|&v| atom_topo_sig(env, v))
            .collect::<Vec<_>>()
    });
    cycles
}

fn find_all_aromatic_6rings_containing(env: &TopologicalEnv, c: usize) -> Vec<Vec<usize>> {
    find_all_simple_cycles_containing(env, c, 6, true)
}

fn find_all_aromatic_5rings_containing(env: &TopologicalEnv, c: usize) -> Vec<Vec<usize>> {
    find_all_simple_cycles_containing(env, c, 5, true)
}

#[derive(Debug, Clone)]
struct FusedPartnerRing {
    pos_u: usize,
    pos_v: usize,
    partner: Vec<usize>, // starts with [u, v, ...]
}

fn find_fused_partner_rings(env: &TopologicalEnv, ring: &[usize]) -> Vec<FusedPartnerRing> {
    let m = ring.len();
    let mut out = Vec::new();
    let mut seen_sets: BTreeSet<BTreeSet<usize>> = BTreeSet::new();
    for pos_u in 0..m {
        let pos_v = (pos_u + 1) % m;
        let u = ring[pos_u];
        let v = ring[pos_v];
        for target_len in [5usize, 6usize] {
            let mut path = vec![u, v];
            fn dfs_partner(
                env: &TopologicalEnv,
                cur: usize,
                target_len: usize,
                ring: &[usize],
                path: &mut Vec<usize>,
                out: &mut Vec<FusedPartnerRing>,
                seen_sets: &mut BTreeSet<BTreeSet<usize>>,
            ) {
                if path.len() == target_len {
                    if are_adjacent_in_env(env, cur, path[0]) && is_path_chordless(env, path) {
                        let exo_count = path.iter().filter(|x| !ring.contains(x)).count();
                        if exo_count >= 2 {
                            let set: BTreeSet<usize> = path.iter().copied().collect();
                            if seen_sets.insert(set) {
                                // Caller sets pos_u/pos_v
                                out.push(FusedPartnerRing {
                                    pos_u: 0,
                                    pos_v: 0,
                                    partner: path.clone(),
                                });
                            }
                        }
                    }
                    return;
                }
                for e in &env.edges[cur] {
                    if e.bond_sym == "~" || e.bond_sym == "^" || !env.aromatic[e.to] {
                        continue;
                    }
                    if !path.contains(&e.to) {
                        path.push(e.to);
                        dfs_partner(env, e.to, target_len, ring, path, out, seen_sets);
                        path.pop();
                    }
                }
            }
            let before = out.len();
            dfs_partner(
                env,
                v,
                target_len,
                ring,
                &mut path,
                &mut out,
                &mut seen_sets,
            );
            for item in &mut out[before..] {
                item.pos_u = pos_u;
                item.pos_v = pos_v;
            }
        }
    }
    out.sort_by_cached_key(|fp| {
        let sig: Vec<AtomTopoSig> = fp.partner.iter().map(|&v| atom_topo_sig(env, v)).collect();
        (
            fp.partner.len(),
            fp.pos_u.min(m - fp.pos_u),
            fp.pos_v.min(m - fp.pos_v),
            sig,
        )
    });
    out
}

#[derive(Debug, Clone)]
struct Ring5Donor {
    elem_rank: u8,
    dist: usize,
    sig: AtomTopoSig,
    rv: usize,
    el: &'static str,
}

fn collect_ring5_donors_and_azines(
    env: &TopologicalEnv,
    ring5: &[usize],
) -> (Vec<Ring5Donor>, Vec<(usize, AtomTopoSig, usize)>) {
    let mut donors: Vec<Ring5Donor> = Vec::new();
    let mut azine_ns: Vec<(usize, AtomTopoSig, usize)> = Vec::new();
    for (pos, &rv) in ring5.iter().enumerate() {
        if pos == 0 {
            continue;
        }
        let d = pos.min(5 - pos);
        match env.atoms[rv].el.as_str() {
            "O" => donors.push(Ring5Donor {
                elem_rank: 0,
                dist: d,
                sig: atom_topo_sig(env, rv),
                rv,
                el: "O",
            }),
            "S" => donors.push(Ring5Donor {
                elem_rank: 1,
                dist: d,
                sig: atom_topo_sig(env, rv),
                rv,
                el: "S",
            }),
            "N" => {
                if env.atoms[rv].h >= 1 || env.edges[rv].len() == 3 {
                    donors.push(Ring5Donor {
                        elem_rank: 2,
                        dist: d,
                        sig: atom_topo_sig(env, rv),
                        rv,
                        el: "N",
                    });
                } else {
                    azine_ns.push((d, atom_topo_sig(env, rv), rv));
                }
            }
            _ => {}
        }
    }
    donors.sort_by(|a, b| (a.elem_rank, a.dist, &a.sig).cmp(&(b.elem_rank, b.dist, &b.sig)));
    azine_ns.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    (donors, azine_ns)
}

fn predict_aromatic_6ring_c13(env: &TopologicalEnv, c: usize, ring6: &[usize]) -> (f64, f64) {
    let mut shift = 128.5;
    let fused_partners = find_fused_partner_rings(env, ring6);
    let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
    for fp in &fused_partners {
        for &w in &fp.partner {
            if !ring6.contains(&w) {
                fused_exo_atoms.insert(w);
            }
        }
    }

    // Count ring nitrogens and exocyclic substituents inside `ring6`
    let mut ring6_n_positions = Vec::new();
    let mut ring_n_incs: Vec<f64> = Vec::new();
    let mut sub_incs: Vec<f64> = Vec::new();
    let mut c_ortho_subs = 0usize;
    let mut c_ortho_donors = 0usize;
    let mut c_ipso_candidates: Vec<(AtomTopoSig, SubstituentKind, f64)> = Vec::new();

    for (pos, &rv) in ring6.iter().enumerate() {
        let d_steps = pos.min(6 - pos);
        if env.atoms[rv].el == "N" {
            ring6_n_positions.push(pos);
            ring_n_incs.push(match d_steps {
                1 => 21.4,
                2 => -4.7,
                3 => 7.4,
                _ => 0.0,
            });
            continue;
        }
        for e in &env.edges[rv] {
            if !ring6.contains(&e.to) && !fused_exo_atoms.contains(&e.to) {
                let kind = classify_substituent(env, rv, e.to);
                let (mut inc_c, _) = benzene_substituent_increments(env, rv, e.to);
                if pos == 0 {
                    c_ipso_candidates.push((atom_topo_sig(env, e.to), kind, inc_c[0]));
                } else if d_steps == 1 {
                    c_ortho_subs += 1;
                    if matches!(
                        kind,
                        SubstituentKind::Hydroxy
                            | SubstituentKind::Alkoxy
                            | SubstituentKind::Amino
                            | SubstituentKind::Acyloxy
                    ) {
                        c_ortho_donors += 1;
                    }
                }
                // Benzylic sp3 alpha-EWG / alpha-aryl attenuation
                if env.atoms[e.to].el == "C"
                    && classify_carbon_hybrid(env, e.to) == CarbonHybrid::Sp3
                {
                    let mut has_ewg = false;
                    let mut has_pi = false;
                    let mut n_beta_alk = 0usize;
                    for x in &env.edges[e.to] {
                        if x.to == rv {
                            continue;
                        }
                        let xk = classify_substituent(env, e.to, x.to);
                        if matches!(
                            xk,
                            SubstituentKind::CarbonylAcidEsterAmide
                                | SubstituentKind::CarbonylKetoneAld
                                | SubstituentKind::Nitrile
                                | SubstituentKind::Hydroxy
                                | SubstituentKind::Alkoxy
                                | SubstituentKind::Acyloxy
                                | SubstituentKind::Amino
                                | SubstituentKind::Ammonium
                                | SubstituentKind::AmidoN
                                | SubstituentKind::Sulfonyl
                                | SubstituentKind::Sulfinyl
                                | SubstituentKind::Thio
                                | SubstituentKind::Fluoro
                                | SubstituentKind::Chloro
                                | SubstituentKind::Bromo
                                | SubstituentKind::Iodo
                                | SubstituentKind::Nitro
                                | SubstituentKind::Phosphoryl
                        ) {
                            has_ewg = true;
                        } else if matches!(
                            xk,
                            SubstituentKind::Aryl
                                | SubstituentKind::Alkenyl
                                | SubstituentKind::Alkynyl
                                | SubstituentKind::Imine
                        ) {
                            has_pi = true;
                        } else if xk == SubstituentKind::Alkyl {
                            n_beta_alk += 1;
                        }
                    }
                    if has_ewg {
                        inc_c[0] -= 7.5;
                        inc_c[1] += 0.8;
                    } else if has_pi {
                        inc_c[0] -= 3.5;
                    } else if env.edges[e.to].len() == 2 && n_beta_alk >= 1 {
                        inc_c[0] -= 1.5;
                    } else if env.edges[e.to].len() == 3 && n_beta_alk >= 1 {
                        inc_c[0] -= 3.0;
                    }
                }
                sub_incs.push(inc_c[d_steps]);
            }
        }
    }
    ring_n_incs.sort_by(f64::total_cmp);
    for inc in ring_n_incs {
        shift += inc;
    }
    sub_incs.sort_by(f64::total_cmp);
    for inc in sub_incs {
        shift += inc;
    }

    // Diazine / triazine multi-N saturation and adjacent N-N correction (Pretsch Ch. 5 / R2_DEV)
    if ring6_n_positions.len() >= 2 {
        let n_ortho_n = ring6_n_positions
            .iter()
            .filter(|&&p| p == 1 || p == 5)
            .count();
        let n_meta_n = ring6_n_positions
            .iter()
            .filter(|&&p| p == 2 || p == 4)
            .count();
        let n_para_n = ring6_n_positions.iter().filter(|&&p| p == 3).count();
        if n_ortho_n >= 2 {
            shift -= 12.8; // Pyrimidine C2 / 1,3,5-triazine saturation
        }
        // Check adjacent N-N (pyridazine / 1,2,4-triazine)
        let has_nn_pair = ring6_n_positions
            .iter()
            .any(|&p1| ring6_n_positions.iter().any(|&p2| (p1 + 1) % 6 == p2));
        if has_nn_pair {
            if n_ortho_n == 1 && n_meta_n == 1 && n_para_n == 0 {
                shift += 7.5; // Pyridazine C3/C6
            } else if n_ortho_n == 0 && n_meta_n == 1 && n_para_n == 1 {
                shift -= 3.5; // Pyridazine C4/C5
            }
        }
    }

    // 2- / 4-substituted azine ipso saturation (2-methoxypyridine, 2-aminopyridine, etc.)
    c_ipso_candidates.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(&(_, ipso_k, ipso_inc0)) = c_ipso_candidates.first() {
        let n_ortho_n = ring6_n_positions
            .iter()
            .filter(|&&p| p == 1 || p == 5)
            .count();
        let n_para_n = ring6_n_positions.iter().filter(|&&p| p == 3).count();
        if n_ortho_n >= 1 || n_para_n >= 1 {
            let damp_frac = if n_ortho_n >= 2 {
                0.58
            } else if n_ortho_n == 1 {
                0.42
            } else {
                0.22
            };
            if matches!(
                ipso_k,
                SubstituentKind::Hydroxy
                    | SubstituentKind::Alkoxy
                    | SubstituentKind::Acyloxy
                    | SubstituentKind::Amino
                    | SubstituentKind::AmidoN
                    | SubstituentKind::Thio
                    | SubstituentKind::Fluoro
                    | SubstituentKind::Chloro
                    | SubstituentKind::Bromo
                    | SubstituentKind::Iodo
            ) {
                shift -= ipso_inc0 * damp_frac;
            }
        }

        // Ortho-crowding saturation for strong +M donors & heavy halogens (catechols, 2,6-disubstituted phenols/anisoles/iodoarenes)
        if matches!(ipso_k, SubstituentKind::Hydroxy | SubstituentKind::Alkoxy) {
            if c_ortho_donors >= 1 {
                shift += 3.0 * (c_ortho_donors as f64);
            } else if c_ortho_subs >= 2 {
                shift += 3.0;
            }
        } else if ipso_k == SubstituentKind::Amino && c_ortho_subs >= 2 {
            shift -= 4.0; // steric deconjugation of 2,6-disubstituted aniline -NR2
        } else if ipso_k == SubstituentKind::Iodo && c_ortho_subs >= 1 {
            shift += 4.5 * (c_ortho_subs as f64);
        }
    }

    // Non-aromatic fused ring junctions (tetralin, indane, chromane, dihydrobenzofuran, indoline)
    let mut exo_nbs: Vec<(AtomTopoSig, usize)> = env.edges[c]
        .iter()
        .filter(|e| !ring6.contains(&e.to) && !fused_exo_atoms.contains(&e.to))
        .map(|e| (atom_topo_sig(env, e.to), e.to))
        .collect();
    exo_nbs.sort();
    let mut adj_verts = [
        (atom_topo_sig(env, ring6[1]), ring6[1]),
        (atom_topo_sig(env, ring6[5]), ring6[5]),
    ];
    adj_verts.sort();
    'nonarom_fuse: for (_, ex) in exo_nbs {
        for &(_, adj_v) in &adj_verts {
            for cyc_len in [5usize, 6usize] {
                let cycs = find_all_simple_cycles_containing(env, c, cyc_len, false);
                if cycs
                    .iter()
                    .any(|cyc| cyc.contains(&ex) && cyc.contains(&adj_v))
                {
                    let delta = match (cyc_len, env.atoms[ex].el.as_str()) {
                        (6, "C") => -4.2,
                        (6, "O" | "N") => -2.2,
                        (5, "C") => -1.8,
                        _ => -1.0,
                    };
                    shift += delta;
                    break 'nonarom_fuse;
                }
            }
        }
    }

    // Apply ortho-fused partner ring increments (Naphthalene, Quinoline, Indole, etc.)
    let mut fused_deltas: Vec<f64> = Vec::new();
    for fp in &fused_partners {
        let d_u = fp.pos_u.min(6 - fp.pos_u);
        let d_v = fp.pos_v.min(6 - fp.pos_v);
        let d_min = d_u.min(d_v);
        let mut delta = 0.0;
        if fp.partner.len() == 6 {
            // [6,6] fusion (Naphthalene / Quinoline / Isoquinoline / Quinoxaline / Coumarin / Chromone)
            let partner_n_count = fp
                .partner
                .iter()
                .filter(|&&w| {
                    !ring6.contains(&w) && env.atoms[w].el == "N" && !is_carbonyl_carbon(env, w)
                })
                .count();
            let partner_has_o = fp
                .partner
                .iter()
                .any(|&w| !ring6.contains(&w) && env.atoms[w].el == "O");
            let self_has_n = !ring6_n_positions.is_empty();
            if !self_has_n && partner_has_o {
                // Coumarin / Chromone / Flavone / Xanthone / Xanthene benzene ring
                let o_adj_u = env.atoms[fp.partner[5]].el == "O";
                let o_adj_v = env.atoms[fp.partner[2]].el == "O";
                if o_adj_u || o_adj_v {
                    let (d_o_bh, d_other_bh) = if o_adj_u { (d_u, d_v) } else { (d_v, d_u) };
                    delta += match (d_o_bh, d_other_bh) {
                        (0, 1) => 26.5,  // C8a (bonded to ring O)
                        (1, 0) => -6.5,  // C4a (bridgehead ortho to O)
                        (1, 2) => -11.0, // C8 (ortho to C8a-O)
                        (2, 1) => -1.5,  // C5
                        (2, 3) => 3.5,   // C7
                        (3, 2) => -3.5,  // C6
                        _ => 0.0,
                    };
                } else {
                    delta += match d_min {
                        0 => 4.0,
                        1 => -1.5,
                        _ => -1.5,
                    };
                }
            } else if !self_has_n {
                // Naphthalene-like benzenoid ring: +5.0 bridgehead, -0.6 alpha, -2.6 beta
                delta += match d_min {
                    0 => 5.0,
                    1 => -0.6,
                    _ => -2.6,
                };
                if partner_n_count >= 1 {
                    // Peri-like perturbation from pyridine N in fused ring (Quinoline / Quinoxaline benzene ring)
                    // partner[0] = u, partner[1] = v; partner[5] is bonded to u, partner[2] is bonded to v.
                    let n_adj_u = env.atoms[fp.partner[5]].el == "N";
                    let n_adj_v = env.atoms[fp.partner[2]].el == "N";
                    if n_adj_u && n_adj_v {
                        // Quinoxaline / cinnoline-like symmetric N at both peri positions
                        delta += match d_min {
                            0 => 9.5,
                            1 => 1.2,
                            _ => 1.5,
                        };
                    } else if n_adj_u || n_adj_v {
                        let (d_n_bh, d_other_bh) = if n_adj_u { (d_u, d_v) } else { (d_v, d_u) };
                        delta += match (d_n_bh, d_other_bh) {
                            (0, 1) => 14.8, // C8a
                            (1, 0) => -5.2, // C4a
                            (1, 2) => 1.5,  // C8 (peri to N)
                            (2, 3) => 3.6,  // C7
                            (3, 2) => 0.6,  // C6
                            (2, 1) => -0.1, // C5
                            _ => 0.0,
                        };
                    } else {
                        // Isoquinoline-style N at beta position
                        delta += match d_min {
                            0 => 1.5,
                            1 => 0.5,
                            _ => 1.5,
                        };
                    }
                }
            } else if ring6_n_positions.len() == 1 {
                // Pyridine ring fused to benzene (Quinoline / Isoquinoline pyridine ring)
                let n_pos = ring6_n_positions[0];
                let d_c_to_n = n_pos.min(6 - n_pos);
                let n_adj_to_bh = (n_pos + 1) % 6 == fp.pos_u
                    || (fp.pos_u + 1) % 6 == n_pos
                    || (n_pos + 1) % 6 == fp.pos_v
                    || (fp.pos_v + 1) % 6 == n_pos;
                if n_adj_to_bh {
                    delta += match (d_min, d_c_to_n) {
                        (0, 1) => -1.6, // C8a (bridgehead alpha to N)
                        (0, 2) => 4.5,  // C4a (bridgehead beta to N)
                        (2, 1) => 0.5,  // C2
                        (2, 2) => -2.7, // C3
                        (1, 3) => 0.2,  // C4
                        _ => -1.0,
                    };
                } else {
                    delta += match d_min {
                        0 => 3.0,
                        1 => 0.0,
                        _ => -1.5,
                    };
                }
            } else {
                // Diazine fused to benzene (Quinoxaline / Quinazoline)
                delta += match d_min {
                    0 => -2.5,
                    1 => 0.0,
                    _ => -1.5,
                };
            }
        } else if fp.partner.len() == 5 {
            // [6,5] fusion (Indole / Benzofuran / Benzothiophene / Benzimidazole / Benzoxazole / Benzothiazole)
            // partner[0] = u, partner[1] = v; partner[4] bonded to u, partner[2] bonded to v.
            let el_u = env.atoms[fp.partner[4]].el.as_str();
            let el_v = env.atoms[fp.partner[2]].el.as_str();
            let het_at_u = matches!(el_u, "N" | "O" | "S");
            let het_at_v = matches!(el_v, "N" | "O" | "S");
            if het_at_u && het_at_v {
                // Benzimidazole / Benzoxazole / Benzothiazole (heteroatoms at both positions 4 and 2)
                let has_o = el_u == "O" || el_v == "O";
                let has_s = el_u == "S" || el_v == "S";
                if has_o {
                    // Benzoxazole benzene ring
                    let (d_o_bh, d_n_bh) = if el_u == "O" { (d_u, d_v) } else { (d_v, d_u) };
                    delta += match (d_o_bh, d_n_bh) {
                        (0, 1) => 21.6,
                        (1, 0) => 13.5,
                        (1, 2) => -17.7,
                        (2, 1) => -8.5,
                        (2, 3) => -3.3,
                        (3, 2) => -4.0,
                        _ => 0.0,
                    };
                } else if has_s {
                    // Benzothiazole benzene ring
                    let (d_s_bh, d_n_bh) = if el_u == "S" { (d_u, d_v) } else { (d_v, d_u) };
                    delta += match (d_s_bh, d_n_bh) {
                        (0, 1) => 5.2,
                        (1, 0) => 24.8,
                        (1, 2) => -6.9,
                        (2, 1) => -5.2,
                        (2, 3) => -3.3,
                        (3, 2) => -2.6,
                        _ => 0.0,
                    };
                } else {
                    // Benzimidazole
                    delta += match d_min {
                        0 => 9.5,
                        1 => -13.3,
                        _ => -6.1,
                    };
                }
            } else if het_at_u || het_at_v {
                let (het_idx, d_h_bh, d_c_bh) = if het_at_u {
                    (fp.partner[4], d_u, d_v)
                } else {
                    (fp.partner[2], d_v, d_u)
                };
                delta += match env.atoms[het_idx].el.as_str() {
                    "N" => match (d_h_bh, d_c_bh) {
                        (0, 1) => 7.3,   // Indole C7a
                        (1, 0) => -0.6,  // Indole C3a
                        (1, 2) => -17.4, // Indole C7
                        (2, 1) => -7.7,  // Indole C4
                        (2, 3) => -6.5,  // Indole C6
                        (3, 2) => -8.6,  // Indole C5
                        _ => 0.0,
                    },
                    "O" => match (d_h_bh, d_c_bh) {
                        (0, 1) => 26.5,
                        (1, 0) => -1.0,
                        (1, 2) => -17.0,
                        (2, 1) => -7.2,
                        (2, 3) => -4.2,
                        (3, 2) => -5.7,
                        _ => 0.0,
                    },
                    "S" => match (d_h_bh, d_c_bh) {
                        (0, 1) => 11.2,
                        (1, 0) => 11.1,
                        (1, 2) => -6.0,
                        (2, 1) => -4.8,
                        (2, 3) => -4.2,
                        (3, 2) => -4.1,
                        _ => 0.0,
                    },
                    _ => 0.0,
                };
            } else {
                delta += match d_min {
                    0 => 4.0,
                    1 => -1.5,
                    _ => -2.0,
                };
            }
        }
        fused_deltas.push(delta);
    }
    fused_deltas.sort_by(f64::total_cmp);
    for d in fused_deltas {
        shift += d;
    }

    let sd = if fused_partners.is_empty() { 2.5 } else { 3.5 };
    (shift, sd)
}

fn predict_aromatic_5ring_c13(env: &TopologicalEnv, c: usize, ring5: &[usize]) -> (f64, f64) {
    // Order-independent 5-ring heteroaromatic shift calculation
    let fused_partners = find_fused_partner_rings(env, ring5);
    let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
    for fp in &fused_partners {
        for &w in &fp.partner {
            if !ring5.contains(&w) {
                fused_exo_atoms.insert(w);
            }
        }
    }

    // Collect all pi-donor heteroatoms (O, S, pyrrole-like N) and azine =N- canonically
    let (donors, azine_ns) = collect_ring5_donors_and_azines(env, ring5);
    let azine_n_dists: Vec<usize> = azine_ns.iter().map(|a| a.0).collect();
    let n_donor_n = donors.iter().filter(|d| d.el == "N").count();
    let donor_pos = donors.first().map(|d| (d.dist, d.el));

    let mut base = 125.0;
    if let Some(primary) = donors.first() {
        base = match primary.el {
            "O" => {
                if primary.dist == 1 {
                    142.8
                } else {
                    109.6
                }
            }
            "S" => {
                if primary.dist == 1 {
                    125.4
                } else {
                    127.2
                }
            }
            "N" => {
                if primary.dist == 1 {
                    118.2
                } else {
                    107.9
                }
            }
            _ => 125.0,
        };
        let mut sec_incs: Vec<f64> = donors[1..]
            .iter()
            .filter(|sec| sec.el == "N")
            .map(|sec| if sec.dist == 1 { 12.0 } else { -2.0 })
            .collect();
        sec_incs.sort_by(f64::total_cmp);
        for inc in sec_incs {
            base += inc;
        }
    }

    // Refined 5-ring azole base calibrations (literature-initialized from Pretsch Ch. 5, tuned on R2_DEV)
    match (donor_pos, azine_n_dists.as_slice()) {
        (Some((1, "O")), [1]) => base = 151.0, // Oxazole C2
        (Some((2, "O")), [1]) => {
            let adj_on = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_on { 149.1 } else { 125.4 }; // Isoxazole C3 vs Oxazole C4
        }
        (Some((1, "O")), [2]) => {
            let adj_on = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_on { 157.9 } else { 138.1 }; // Isoxazole C5 vs Oxazole C5
        }
        (Some((2, "O")), [2]) => base = 103.7, // Isoxazole C4
        (Some((1, "S")), [1]) => base = 153.4, // Thiazole C2
        (Some((2, "S")), [1]) => {
            let adj_sn = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_sn { 157.0 } else { 143.1 }; // Isothiazole C3 vs Thiazole C4
        }
        (Some((1, "S")), [2]) => {
            let adj_sn = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_sn { 147.8 } else { 118.5 }; // Isothiazole C5 vs Thiazole C5
        }
        (Some((2, "S")), [2]) => base = 123.4, // Isothiazole C4
        (Some((1, "N")), [2]) if n_donor_n == 1 => {
            let adj_nn = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_nn { 130.5 } else { 122.0 }; // Pyrazole C5 vs Imidazole C5
        }
        (Some((2, "N")), [1]) if n_donor_n == 1 => {
            let adj_nn = are_adjacent_in_env(env, donors[0].rv, azine_ns[0].2);
            base = if adj_nn { 135.5 } else { 122.0 }; // Pyrazole C3 vs Imidazole C4
        }
        _ => {
            let mut az_incs: Vec<f64> = azine_n_dists
                .iter()
                .map(|&d| if d == 1 { 17.0 } else { -2.0 })
                .collect();
            az_incs.sort_by(f64::total_cmp);
            for inc in az_incs {
                base += inc;
            }
            if azine_n_dists.len() >= 2 {
                // Triazole / tetrazole / oxadiazole / thiadiazole saturation
                let n_d1 = azine_n_dists.iter().filter(|&&d| d == 1).count();
                if n_d1 >= 2 {
                    base -= 6.0;
                }
                if donor_pos.is_some_and(|(_, el)| el == "S") {
                    base += 14.0; // Thiadiazole
                } else if donor_pos.is_some_and(|(_, el)| el == "O") {
                    base += 4.0; // Oxadiazole
                }
            }
        }
    }

    // Fused 6-ring effects on 5-ring carbons (indole, benzazole, and purinone/xanthine systems;
    // literature-initialized, tuned on R2_DEV)
    let mut fused_deltas: Vec<f64> = Vec::new();
    for fp in &fused_partners {
        if fp.partner.len() == 6 {
            let partner_has_co = fp
                .partner
                .iter()
                .any(|&w| !ring5.contains(&w) && is_carbonyl_carbon(env, w));
            let is_bh = fp.pos_u == 0 || fp.pos_v == 0;
            if partner_has_co {
                // Purinone / xanthine fused pyrimidinedione
                if !is_bh {
                    fused_deltas.push(5.0); // C8-type position
                } else {
                    let bonded_to_n_exo = env.edges[c]
                        .iter()
                        .any(|e| !ring5.contains(&e.to) && env.atoms[e.to].el == "N");
                    if bonded_to_n_exo {
                        fused_deltas.push(26.8); // Junction C4-type position bonded to exocyclic N
                    } else {
                        fused_deltas.push(-14.3); // Junction C5-type position (push-pull C=O conjugation)
                    }
                }
            } else if !is_bh {
                // Indole / Benzofuran / Benzothiophene / Benzazole 5-ring CH
                if azine_n_dists.contains(&1) && donor_pos.is_some_and(|(d, _)| d == 1) {
                    // C2 of benzimidazole / benzoxazole / benzothiazole
                    fused_deltas.push(match donor_pos.map(|(_, el)| el) {
                        Some("O") => 1.6,
                        Some("S") => 0.0,
                        _ => 5.3,
                    });
                } else if let Some((d_het, _)) = donor_pos {
                    fused_deltas.push(if d_het == 1 { 6.0 } else { -5.3 });
                }
            }
        }
    }
    fused_deltas.sort_by(f64::total_cmp);
    for d in fused_deltas {
        base += d;
    }

    // Substituents on ring5 (both ipso on c and transmitted from other ring5 carbons/nitrogens)
    let mut sub_incs: Vec<f64> = Vec::new();
    for (pos, &rv) in ring5.iter().enumerate() {
        let d = pos.min(5 - pos);
        for e in &env.edges[rv] {
            if !ring5.contains(&e.to) && !fused_exo_atoms.contains(&e.to) {
                let (inc_c, _) = benzene_substituent_increments(env, rv, e.to);
                if d == 0 {
                    sub_incs.push(inc_c[0] * 0.94);
                } else if env.atoms[rv].el == "C" {
                    let weight = if d == 1 { 0.45 } else { 0.30 };
                    sub_incs.push(inc_c[d] * weight);
                }
            }
        }
    }
    sub_incs.sort_by(f64::total_cmp);
    for inc in sub_incs {
        base += inc;
    }
    (base, 4.0)
}

fn predict_aromatic_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    let rings6 = find_all_aromatic_6rings_containing(env, c);
    if !rings6.is_empty() {
        let mut shifts = Vec::with_capacity(rings6.len());
        let mut sds = Vec::with_capacity(rings6.len());
        for ring6 in &rings6 {
            let (sh, sd) = predict_aromatic_6ring_c13(env, c, ring6);
            shifts.push(sh);
            sds.push(sd);
        }
        shifts.sort_by(f64::total_cmp);
        sds.sort_by(f64::total_cmp);
        let k = rings6.len() as f64;
        return (
            shifts.iter().sum::<f64>() / k,
            sds.iter().sum::<f64>() / k,
            0,
        );
    }

    let rings5 = find_all_aromatic_5rings_containing(env, c);
    if !rings5.is_empty() {
        let mut shifts = Vec::with_capacity(rings5.len());
        let mut sds = Vec::with_capacity(rings5.len());
        for ring5 in &rings5 {
            let (sh, sd) = predict_aromatic_5ring_c13(env, c, ring5);
            shifts.push(sh);
            sds.push(sd);
        }
        shifts.sort_by(f64::total_cmp);
        sds.sort_by(f64::total_cmp);
        let k = rings5.len() as f64;
        return (
            shifts.iter().sum::<f64>() / k,
            sds.iter().sum::<f64>() / k,
            0,
        );
    }

    // Fallback for aromatic-tagged 6-membered or 5-membered rings containing carbonyls
    // (coumarins, 2-pyrones, 4-pyrones, chromones, flavones, pyridones, uracils, furanones)
    let co_rings6: Vec<Vec<usize>> = find_all_simple_cycles_containing(env, c, 6, false)
        .into_iter()
        .filter(|ring6| {
            ring6
                .iter()
                .enumerate()
                .any(|(p, &rv)| p != 0 && is_carbonyl_carbon(env, rv))
        })
        .collect();
    if !co_rings6.is_empty() {
        let mut ring_shifts = Vec::with_capacity(co_rings6.len());
        for ring6 in &co_rings6 {
            let mut co_dists: Vec<usize> = ring6
                .iter()
                .enumerate()
                .filter(|&(p, &rv)| p != 0 && is_carbonyl_carbon(env, rv))
                .map(|(p, _)| p.min(6 - p))
                .collect();
            co_dists.sort_unstable();
            let mut o_dists: Vec<usize> = ring6
                .iter()
                .enumerate()
                .filter(|&(p, &rv)| p != 0 && env.atoms[rv].el == "O")
                .map(|(p, _)| p.min(6 - p))
                .collect();
            o_dists.sort_unstable();
            let mut n_dists: Vec<usize> = ring6
                .iter()
                .enumerate()
                .filter(|&(p, &rv)| p != 0 && env.atoms[rv].el == "N")
                .map(|(p, _)| p.min(6 - p))
                .collect();
            n_dists.sort_unstable();

            let mut shift = if !o_dists.is_empty() && n_dists.is_empty() {
                // 2-Pyrone / Coumarin / 4-Pyrone / Chromone
                match (o_dists[0], co_dists[0]) {
                    (2, 1) => 116.5, // 2-pyrone C3 / 4-pyrone C3
                    (1, 3) => 155.5, // 4-pyrone C2,6
                    (1, 2) => 151.0, // 2-pyrone C6
                    (3, 2) => 143.5, // 2-pyrone C4
                    _ => 124.5,
                }
            } else if n_dists.len() >= 2 {
                // Uracil / Thymine / Pyrimidinone
                let n_d1 = n_dists.iter().filter(|&&d| d == 1).count();
                if n_d1 >= 1 {
                    142.0
                } else {
                    102.0
                }
            } else if n_dists.len() == 1 {
                // 2-Pyridone / 4-Pyridone / Quinolone
                match (n_dists[0], co_dists[0]) {
                    (1, 3) => 139.5, // 4-pyridone C2,6
                    (2, 1) => 119.5, // 2-pyridone C3 / 4-pyridone C3
                    (1, 2) => 136.0, // 2-pyridone C6
                    (3, 2) => 141.0, // 2-pyridone C4
                    (2, 3) => 107.0, // 2-pyridone C5
                    _ => 128.5,
                }
            } else {
                // Quinone / cyclohexadienone C=C
                if co_dists[0] == 1 {
                    134.5
                } else {
                    145.0
                }
            };
            let mut sub_incs = Vec::new();
            for (pos, &rv) in ring6.iter().enumerate() {
                if env.atoms[rv].el != "C" || is_carbonyl_carbon(env, rv) {
                    continue;
                }
                let d = pos.min(6 - pos);
                for e in &env.edges[rv] {
                    if !ring6.contains(&e.to) {
                        let (inc_c, _) = benzene_substituent_increments(env, rv, e.to);
                        let wt = if d == 0 { 0.72 } else { 0.45 };
                        sub_incs.push(inc_c[d] * wt);
                    }
                }
            }
            sub_incs.sort_by(f64::total_cmp);
            for inc in sub_incs {
                shift += inc;
            }
            ring_shifts.push(shift);
        }
        ring_shifts.sort_by(f64::total_cmp);
        return (
            ring_shifts.iter().sum::<f64>() / (co_rings6.len() as f64),
            4.5,
            0,
        );
    }

    let rings5_fallback = find_all_simple_cycles_containing(env, c, 5, false);
    if !rings5_fallback.is_empty() {
        let mut ring_shifts = Vec::with_capacity(rings5_fallback.len());
        for ring5 in &rings5_fallback {
            let mut shift = 128.5;
            let mut incs = Vec::new();
            for (pos, &rv) in ring5.iter().enumerate() {
                if pos == 0 {
                    continue;
                }
                let d = pos.min(5 - pos);
                if is_carbonyl_carbon(env, rv) {
                    incs.push(if d == 1 { -10.0 } else { 15.0 });
                } else if env.atoms[rv].el == "O" {
                    incs.push(if d == 1 { 20.0 } else { -8.0 });
                } else if env.atoms[rv].el == "N" {
                    incs.push(if d == 1 { 12.0 } else { -5.0 });
                } else if env.atoms[rv].el == "S" {
                    incs.push(if d == 1 { 5.0 } else { 2.0 });
                }
            }
            for e in &env.edges[c] {
                if !ring5.contains(&e.to) {
                    let (inc_c, _) = benzene_substituent_increments(env, c, e.to);
                    incs.push(inc_c[0] * 0.75);
                }
            }
            incs.sort_by(f64::total_cmp);
            for inc in incs {
                shift += inc;
            }
            ring_shifts.push(shift);
        }
        ring_shifts.sort_by(f64::total_cmp);
        return (
            ring_shifts.iter().sum::<f64>() / (rings5_fallback.len() as f64),
            4.5,
            0,
        );
    }

    (132.0, 4.5, 0)
}

fn bfs_sp3_distances(env: &TopologicalEnv, root: usize) -> Vec<usize> {
    let n = env.atoms.len();
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    dist[root] = 0;
    q.push_back(root);
    while let Some(u) = q.pop_front() {
        let du = dist[u];
        if du >= 3 {
            continue;
        }
        // Only traverse through sp3 / ether / aliphatic-amine / thio linkers (do not walk past sp2/aromatic/carbonyl/nitro)
        if du >= 1 {
            let allow_through = match env.atoms[u].el.as_str() {
                "C" => classify_carbon_hybrid(env, u) == CarbonHybrid::Sp3,
                "O" => !env.edges[u]
                    .iter()
                    .any(|e| e.to != root && is_carbonyl_carbon(env, e.to)),
                "N" => {
                    !env.aromatic[u]
                        && !is_nitro_group(env, u)
                        && !env.edges[u]
                            .iter()
                            .any(|e| e.to != root && is_carbonyl_carbon(env, e.to))
                }
                "S" => env.edges[u].iter().all(|e| env.atoms[e.to].el != "O"),
                _ => false,
            };
            if !allow_through {
                continue;
            }
        }
        for e in &env.edges[u] {
            if dist[e.to] == usize::MAX {
                dist[e.to] = du + 1;
                q.push_back(e.to);
            }
        }
    }
    dist
}

fn is_electronegative_hetero_kind(k: SubstituentKind) -> bool {
    matches!(
        k,
        SubstituentKind::Hydroxy
            | SubstituentKind::Alkoxy
            | SubstituentKind::Acyloxy
            | SubstituentKind::Amino
            | SubstituentKind::Ammonium
            | SubstituentKind::AmidoN
            | SubstituentKind::Nitro
            | SubstituentKind::Sulfonyl
            | SubstituentKind::Sulfinyl
            | SubstituentKind::Fluoro
            | SubstituentKind::Chloro
            | SubstituentKind::Bromo
            | SubstituentKind::Iodo
    )
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum HeteroBucket {
    HeavyHal,
    Fluoro,
    Thio,
    Onf,
}

fn substituent_kind_rank(k: SubstituentKind) -> u8 {
    match k {
        SubstituentKind::Alkyl => 0,
        SubstituentKind::Aryl => 1,
        SubstituentKind::Alkenyl => 2,
        SubstituentKind::Imine => 3,
        SubstituentKind::Alkynyl => 4,
        SubstituentKind::CarbonylKetoneAld => 5,
        SubstituentKind::CarbonylAcidEsterAmide => 6,
        SubstituentKind::Nitrile => 7,
        SubstituentKind::Nitro => 8,
        SubstituentKind::Sulfonyl => 9,
        SubstituentKind::Sulfinyl => 10,
        SubstituentKind::Thio => 11,
        SubstituentKind::Hydroxy => 12,
        SubstituentKind::Alkoxy => 13,
        SubstituentKind::Acyloxy => 14,
        SubstituentKind::Amino => 15,
        SubstituentKind::Ammonium => 16,
        SubstituentKind::AmidoN => 17,
        SubstituentKind::Fluoro => 18,
        SubstituentKind::Chloro => 19,
        SubstituentKind::Bromo => 20,
        SubstituentKind::Iodo => 21,
        SubstituentKind::Silyl => 22,
        SubstituentKind::Phosphoryl => 23,
        SubstituentKind::Boron => 24,
        SubstituentKind::Other => 25,
    }
}

fn predict_sp3_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    // Base chemical shift + literature-initialized Grant-Paul (1964) / Lindeman-Adams (1971) /
    // Pretsch (2009) increments, tuned on R2_DEV
    let mut non_hetero_alpha_incs: Vec<f64> = Vec::new();
    let mut hetero_alpha_incs: Vec<(HeteroBucket, f64)> = Vec::new();
    let mut n_alpha_c = 0usize;
    let mut n_alpha_f = 0usize;
    let mut has_alpha_aryl = false;
    let mut has_alpha_carbonyl = false;
    let mut has_alpha_hetero = false;

    for e1 in &env.edges[c] {
        let a = e1.to;
        let kind = classify_substituent(env, c, a);
        match kind {
            SubstituentKind::Alkyl => {
                n_alpha_c += 1;
                non_hetero_alpha_incs.push(9.1);
            }
            SubstituentKind::Aryl => {
                n_alpha_c += 1;
                has_alpha_aryl = true;
                non_hetero_alpha_incs.push(22.8);
            }
            SubstituentKind::Alkenyl | SubstituentKind::Imine => {
                n_alpha_c += 1;
                non_hetero_alpha_incs.push(if kind == SubstituentKind::Imine {
                    15.5
                } else {
                    19.5
                });
            }
            SubstituentKind::Alkynyl => {
                n_alpha_c += 1;
                non_hetero_alpha_incs.push(4.5);
            }
            SubstituentKind::CarbonylKetoneAld => {
                has_alpha_carbonyl = true;
                non_hetero_alpha_incs.push(30.0);
            }
            SubstituentKind::CarbonylAcidEsterAmide => {
                has_alpha_carbonyl = true;
                non_hetero_alpha_incs.push(22.5);
            }
            SubstituentKind::Nitrile => {
                non_hetero_alpha_incs.push(3.2);
            }
            SubstituentKind::Silyl => {
                let extra_c = env.edges[a]
                    .iter()
                    .filter(|x| x.to != c && env.atoms[x.to].el == "C")
                    .count();
                non_hetero_alpha_incs.push(1.2 + (extra_c as f64) * 0.4);
            }
            SubstituentKind::Phosphoryl => {
                let has_o = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.atoms[x.to].el == "O");
                non_hetero_alpha_incs.push(if has_o { 23.0 } else { 15.0 });
            }
            SubstituentKind::Boron => {
                non_hetero_alpha_incs.push(18.0);
            }
            SubstituentKind::Hydroxy => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::Onf, 49.5));
            }
            SubstituentKind::Alkoxy => {
                has_alpha_hetero = true;
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                let inc = if aryl_o { 57.5 } else { 56.4 };
                hetero_alpha_incs.push((HeteroBucket::Onf, inc));
            }
            SubstituentKind::Acyloxy => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::Onf, 53.5));
            }
            SubstituentKind::Amino => {
                has_alpha_hetero = true;
                let inc = if env.aromatic[a] {
                    36.0
                } else if env.edges[a].len() >= 3 {
                    35.0
                } else if env.atoms[a].h == 1 {
                    31.5
                } else {
                    29.5
                };
                hetero_alpha_incs.push((HeteroBucket::Onf, inc));
            }
            SubstituentKind::Ammonium => {
                has_alpha_hetero = true;
                let is_quat_n = env.edges[a].len() >= 4;
                let inc = if is_quat_n { 49.5 } else { 41.0 };
                hetero_alpha_incs.push((HeteroBucket::Onf, inc));
            }
            SubstituentKind::AmidoN => {
                has_alpha_hetero = true;
                let n_co = env.edges[a]
                    .iter()
                    .filter(|x| x.to != c && is_carbonyl_carbon(env, x.to))
                    .count();
                let has_ar = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.aromatic[x.to] && !is_carbonyl_carbon(env, x.to));
                let inc = if n_co >= 2 || (n_co >= 1 && has_ar) {
                    31.5 // imide / purinone N1/N3
                } else {
                    // Simple amide (e.g., DMF): include +2.5 for any second alkyl substituent on N;
                    // secondary -NH-C(=O)R has weaker alpha shift than tertiary -NR-C(=O)R.
                    let extra_alkyl = env.edges[a]
                        .iter()
                        .filter(|x| {
                            x.to != c
                                && classify_substituent(env, a, x.to) == SubstituentKind::Alkyl
                        })
                        .count();
                    if extra_alkyl == 0 {
                        29.5
                    } else {
                        33.5 + (extra_alkyl as f64) * 2.5
                    }
                };
                hetero_alpha_incs.push((HeteroBucket::Onf, inc));
            }
            SubstituentKind::Nitro => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::Onf, 63.5));
            }
            SubstituentKind::Sulfonyl => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::Onf, 41.0));
            }
            SubstituentKind::Sulfinyl => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::Onf, 38.0));
            }
            SubstituentKind::Thio => {
                has_alpha_hetero = true;
                let is_thiol = env.atoms[a].h >= 1;
                let is_aryl_s = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                let inc = if is_thiol {
                    11.0
                } else if is_aryl_s {
                    17.0
                } else {
                    17.5
                };
                hetero_alpha_incs.push((HeteroBucket::Thio, inc));
            }
            SubstituentKind::Fluoro => {
                has_alpha_hetero = true;
                n_alpha_f += 1;
                hetero_alpha_incs.push((HeteroBucket::Fluoro, 69.0));
            }
            SubstituentKind::Chloro => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::HeavyHal, 31.0));
            }
            SubstituentKind::Bromo => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::HeavyHal, 19.5));
            }
            SubstituentKind::Iodo => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((HeteroBucket::HeavyHal, -6.0));
            }
            _ => {
                non_hetero_alpha_incs.push(8.0);
            }
        }
    }
    non_hetero_alpha_incs.sort_by(f64::total_cmp);
    let mut non_hetero_alpha_sum: f64 = non_hetero_alpha_incs.into_iter().sum();

    // Geminal poly-heteroatom saturation damping
    hetero_alpha_incs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut hetero_alpha_sum = 0.0;
    let mut heavy_hal_idx = 0usize;
    let mut fluoro_idx = 0usize;
    let mut thio_idx = 0usize;
    let mut onf_idx = 0usize;
    let n_alpha_alkoxy_only = env.edges[c]
        .iter()
        .filter(|e| {
            matches!(
                classify_substituent(env, c, e.to),
                SubstituentKind::Alkoxy | SubstituentKind::Acyloxy
            )
        })
        .count();
    for &(bucket, inc) in &hetero_alpha_incs {
        let w = match bucket {
            HeteroBucket::HeavyHal => {
                let wt = match heavy_hal_idx {
                    0 => 1.00,
                    1 => 0.82,
                    2 => 0.74,
                    _ => 0.63,
                };
                heavy_hal_idx += 1;
                wt
            }
            HeteroBucket::Fluoro => {
                let wt = match fluoro_idx {
                    0 => 1.00,
                    1 => 0.62,
                    _ => 0.08,
                };
                fluoro_idx += 1;
                wt
            }
            HeteroBucket::Thio => {
                let wt = match thio_idx {
                    0 => 1.00,
                    1 => 0.90,
                    _ => 0.75,
                };
                thio_idx += 1;
                wt
            }
            HeteroBucket::Onf => {
                let wt = match onf_idx {
                    0 => 1.00,
                    1 => {
                        if n_alpha_alkoxy_only >= 2 && hetero_alpha_incs.len() == 2 {
                            0.71 // acetal / ketal / 1,3-dioxolane (R-O-CH2-O-R)
                        } else {
                            0.67
                        }
                    }
                    2 => 0.50,
                    _ => 0.36,
                };
                onf_idx += 1;
                wt
            }
        };
        hetero_alpha_sum += inc * w;
    }

    // Polyfluoro / polyhetero saturation of carbon alpha increments (e.g., CF3-Ph, CF3-CH2R)
    if n_alpha_f >= 2 {
        non_hetero_alpha_sum *= if n_alpha_f >= 3 { 0.48 } else { 0.70 };
    }

    let mut shift = -2.3 + non_hetero_alpha_sum + hetero_alpha_sum;

    // Geminal pi/EWG saturation for benzylic alpha-carbonyl/hydroxy (e.g., Ibuprofen CH(Me)COOH)
    if has_alpha_aryl && (has_alpha_carbonyl || has_alpha_hetero) {
        shift -= 6.0;
    }

    // Ring-size-aware BFS shortest-path beta (dist == 2) & gamma (dist == 3) increments
    let dist = bfs_sp3_distances(env, c);
    let n_alpha_hetero = hetero_alpha_incs.len();
    let in_3ring = !find_all_simple_cycles_containing(env, c, 3, false).is_empty();
    let in_4ring = !in_3ring && !find_all_simple_cycles_containing(env, c, 4, false).is_empty();
    let in_5ring =
        !in_3ring && !in_4ring && !find_all_simple_cycles_containing(env, c, 5, false).is_empty();
    let in_6ring = !in_3ring
        && !in_4ring
        && !in_5ring
        && !find_all_simple_cycles_containing(env, c, 6, false).is_empty();

    let mut n_beta_c = 0usize;
    let mut beta_c_incs: Vec<f64> = Vec::new();
    let mut beta_hetero_incs: Vec<f64> = Vec::new();
    let mut n_gamma_paths = 0usize;

    // Inspect unique atoms at distance 2 (beta) via canonical primary parent `a` at distance 1
    let mut beta_nodes: Vec<(AtomTopoSig, usize)> = dist
        .iter()
        .enumerate()
        .filter(|&(_, &db)| db == 2)
        .map(|(b, _)| (atom_topo_sig(env, b), b))
        .collect();
    beta_nodes.sort();
    for (_, b) in beta_nodes {
        // Choose canonical primary alpha parent `a` (prefer Alkyl over heteroatom)
        let mut parent_candidates: Vec<(u8, u8, AtomTopoSig, usize, SubstituentKind)> = env.edges
            [b]
            .iter()
            .filter(|e| dist[e.to] == 1)
            .map(|e| {
                let ak = classify_substituent(env, c, e.to);
                let is_not_alkyl = u8::from(ak != SubstituentKind::Alkyl);
                (
                    is_not_alkyl,
                    substituent_kind_rank(ak),
                    atom_topo_sig(env, e.to),
                    e.to,
                    ak,
                )
            })
            .collect();
        parent_candidates.sort();
        let Some(&(_, _, _, a, a_kind)) = parent_candidates.first() else {
            continue;
        };
        let b_kind = classify_substituent(env, a, b);

        match a_kind {
            SubstituentKind::Alkyl => {
                let a_has_hetero = env.edges[a].iter().any(|x| {
                    x.to != c && is_electronegative_hetero_kind(classify_substituent(env, a, x.to))
                });
                match b_kind {
                    SubstituentKind::Alkyl => {
                        n_beta_c += 1;
                        let factor = if n_alpha_f >= 2 {
                            0.35
                        } else if n_alpha_hetero >= 2 {
                            0.45
                        } else if n_alpha_hetero == 1 && a_has_hetero {
                            0.55
                        } else if n_alpha_hetero == 1 {
                            0.84
                        } else if a_has_hetero {
                            0.85
                        } else {
                            1.0
                        };
                        beta_c_incs.push(9.4 * factor);
                    }
                    SubstituentKind::Aryl => {
                        n_beta_c += 1;
                        let factor = if n_alpha_hetero >= 1 { 0.72 } else { 1.0 };
                        beta_c_incs.push(9.5 * factor);
                    }
                    SubstituentKind::Alkenyl | SubstituentKind::Imine => {
                        n_beta_c += 1;
                        beta_c_incs.push(7.0);
                    }
                    SubstituentKind::CarbonylKetoneAld => beta_c_incs.push(2.0),
                    SubstituentKind::CarbonylAcidEsterAmide => beta_c_incs.push(2.2),
                    SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => {
                        beta_hetero_incs.push(9.8)
                    }
                    SubstituentKind::Acyloxy => beta_hetero_incs.push(6.5),
                    SubstituentKind::Amino
                    | SubstituentKind::Ammonium
                    | SubstituentKind::AmidoN => beta_hetero_incs.push(8.0),
                    SubstituentKind::Chloro | SubstituentKind::Bromo => beta_hetero_incs.push(10.0),
                    SubstituentKind::Fluoro => beta_hetero_incs.push(7.8),
                    SubstituentKind::Thio => beta_hetero_incs.push(6.0),
                    SubstituentKind::Nitro => beta_c_incs.push(3.0),
                    _ => beta_c_incs.push(4.5),
                }
            }
            SubstituentKind::Alkoxy => {
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                if !aryl_o && b_kind == SubstituentKind::Alkyl {
                    let f = if n_alpha_hetero >= 2 { 0.45 } else { 1.0 };
                    beta_c_incs.push(3.0 * f);
                }
            }
            SubstituentKind::Thio => {
                if b_kind == SubstituentKind::Alkyl || b_kind == SubstituentKind::Aryl {
                    let f = if n_alpha_hetero >= 2 { 0.55 } else { 1.0 };
                    beta_c_incs.push(4.5 * f);
                }
            }
            SubstituentKind::Amino => {
                if !env.aromatic[a]
                    && (b_kind == SubstituentKind::Alkyl || b_kind == SubstituentKind::Aryl)
                {
                    let inc = if b_kind == SubstituentKind::Aryl {
                        5.0
                    } else {
                        6.2
                    };
                    let f = if n_alpha_hetero >= 2 { 0.65 } else { 1.0 };
                    beta_c_incs.push(inc * f);
                }
            }
            SubstituentKind::Ammonium => {
                if b_kind == SubstituentKind::Alkyl || b_kind == SubstituentKind::Aryl {
                    beta_c_incs.push(2.5);
                }
            }
            SubstituentKind::AmidoN => {
                let n_co = env.edges[a]
                    .iter()
                    .filter(|x| x.to != c && is_carbonyl_carbon(env, x.to))
                    .count();
                let has_ar = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.aromatic[x.to] && !is_carbonyl_carbon(env, x.to));
                if n_co == 1 && !has_ar && b_kind == SubstituentKind::Alkyl {
                    beta_c_incs.push(2.5);
                }
            }
            _ => {}
        }
    }
    beta_c_incs.sort_by(f64::total_cmp);
    let beta_c_sum: f64 = beta_c_incs.into_iter().sum();

    // Saturation damping for beta heteroatoms when c has alpha heteroatoms or multiple beta heteroatoms
    beta_hetero_incs.sort_by(|a, b| b.total_cmp(a));
    let mut beta_hetero_sum = 0.0;
    for (idx, &inc) in beta_hetero_incs.iter().enumerate() {
        let w = if n_alpha_hetero >= 2 {
            match idx {
                0 => 0.35,
                1 => 0.20,
                _ => 0.15,
            }
        } else if n_alpha_hetero == 1 {
            match idx {
                0 => 0.62,
                1 => 0.32,
                _ => 0.20,
            }
        } else {
            match idx {
                0 => 1.00,
                1 => 0.72,
                _ => 0.55,
            }
        };
        beta_hetero_sum += inc * w;
    }

    shift += beta_c_sum + beta_hetero_sum;

    // Gamma steric gauche effect (-2.5 ppm) for unique distance-3 atoms reached via Sp3/ether/amine chains.
    for (g, &dg) in dist.iter().enumerate() {
        if dg != 3 {
            continue;
        }
        let via_sp3 = env.edges[g].iter().any(|e| {
            dist[e.to] == 2
                && env.atoms[e.to].el == "C"
                && classify_carbon_hybrid(env, e.to) == CarbonHybrid::Sp3
        });
        let via_hetero = env.edges[g]
            .iter()
            .any(|e| dist[e.to] == 2 && matches!(env.atoms[e.to].el.as_str(), "O" | "N" | "S"));
        if via_sp3 {
            n_gamma_paths += 1;
        } else if via_hetero {
            shift -= 1.5;
        }
    }
    shift -= (n_gamma_paths as f64) * 2.5;

    // Ring-size corrections (3-ring, 4-ring, 5-ring, 6-ring chair 1,4-gauche)
    let has_beta_carbonyl = dist
        .iter()
        .enumerate()
        .any(|(b, &db)| db == 2 && is_carbonyl_carbon(env, b));
    let total_heavy_deg = env.edges[c].len();
    if in_3ring {
        shift -= if has_alpha_hetero {
            21.0 // epoxide / aziridine
        } else if n_beta_c == 0 {
            18.5 // unsubstituted cyclopropane
        } else {
            12.5 // substituted cyclopropane
        };
    } else if in_4ring {
        shift -= if n_alpha_hetero == 0 && total_heavy_deg == 2 {
            3.5
        } else {
            1.5
        };
    } else if in_5ring {
        shift -= if has_alpha_hetero {
            4.0
        } else if !beta_hetero_incs.is_empty() {
            6.5
        } else {
            3.5
        };
    } else if in_6ring {
        if has_beta_carbonyl {
            shift += 2.5; // Planar C=O at beta position relieves 1,3-diaxial steric shielding (cyclohexanone C3,5)
        } else if !has_alpha_carbonyl {
            shift -= if n_alpha_hetero == 0 && !beta_hetero_incs.is_empty() {
                4.0 // 6-membered hetero-ring chair C3/C5 (e.g., THP, piperidine, morpholine)
            } else {
                2.5
            };
        }
    }

    // Grant-Paul (1964) / Lindeman-Adams (1971) per-bond branching steric crowding correction
    if n_alpha_hetero == 0 && !has_alpha_carbonyl {
        if n_alpha_c >= 3 {
            let mut gp_incs: Vec<f64> = Vec::new();
            for e1 in &env.edges[c] {
                let a = e1.to;
                if matches!(
                    classify_substituent(env, c, a),
                    SubstituentKind::Alkyl | SubstituentKind::Aryl | SubstituentKind::Alkenyl
                ) {
                    let a_deg = env.edges[a].len();
                    gp_incs.push(if n_alpha_c == 3 {
                        match a_deg {
                            1 => 0.0,
                            2 => -2.9,
                            3 => -6.0,
                            _ => -7.8,
                        }
                    } else {
                        match a_deg {
                            1 => -1.5,
                            2 => -7.5,
                            3 => -8.0,
                            _ => -9.5,
                        }
                    });
                }
            }
            gp_incs.sort_by(f64::total_cmp);
            shift += gp_incs.into_iter().sum::<f64>();
        } else if n_alpha_c == 2 && n_beta_c >= 1 {
            let mut corr = match n_beta_c {
                1 => -1.1,
                2 => -2.5,
                _ => -3.5,
            };
            let has_quat_alpha = env.edges[c].iter().any(|e1| {
                classify_substituent(env, c, e1.to) == SubstituentKind::Alkyl
                    && env.edges[e1.to].len() >= 4
            });
            if has_quat_alpha {
                corr -= 2.5;
            }
            shift += corr;
        } else if n_alpha_c == 1 && total_heavy_deg == 1 {
            let a = env.edges[c][0].to;
            if env.atoms[a].el == "C" && env.edges[a].len() >= 4 {
                shift -= 2.6; // neopentyl / tert-butyl methyl steric compression
            }
        }
    } else if n_alpha_hetero == 1 && total_heavy_deg >= 3 {
        // Steric crowding attenuation for 3- and 4-substituted mono-hetero sp3 carbons
        let has_oh = env.edges[c]
            .iter()
            .any(|e| classify_substituent(env, c, e.to) == SubstituentKind::Hydroxy);
        let has_alkoxy = env.edges[c]
            .iter()
            .any(|e| classify_substituent(env, c, e.to) == SubstituentKind::Alkoxy);
        let has_acyloxy = env.edges[c]
            .iter()
            .any(|e| classify_substituent(env, c, e.to) == SubstituentKind::Acyloxy);
        let has_amine = env.edges[c]
            .iter()
            .any(|e| classify_substituent(env, c, e.to) == SubstituentKind::Amino);
        let has_amido_nh = env.edges[c].iter().any(|e| {
            classify_substituent(env, c, e.to) == SubstituentKind::AmidoN
                && env.edges[e.to].len() <= 2
        });
        let has_amido_nr = env.edges[c].iter().any(|e| {
            classify_substituent(env, c, e.to) == SubstituentKind::AmidoN
                && env.edges[e.to].len() >= 3
        });
        if total_heavy_deg == 4 {
            if has_acyloxy {
                shift -= 0.8;
            } else if has_oh {
                shift += -7.0 - (n_beta_c.min(3) as f64) * 2.5;
            } else {
                let base_crowd = if has_alkoxy { -9.0 } else { -5.0 };
                shift += base_crowd - (n_beta_c.min(3) as f64) * 1.4;
            }
        } else if total_heavy_deg == 3 && n_alpha_c >= 2 {
            shift -= if has_oh {
                4.8
            } else if has_acyloxy {
                7.0
            } else if has_alkoxy {
                3.5
            } else if has_amine {
                9.8
            } else if has_amido_nh {
                6.5
            } else if has_amido_nr {
                4.5
            } else {
                2.0
            };
        } else if total_heavy_deg == 3 && has_alpha_carbonyl {
            shift -= if has_amido_nh || has_amido_nr {
                5.0
            } else {
                2.0
            };
        }
    }

    // Special well-known methyl-ketone / acetate methyl calibration:
    // CH3-C(=O)O-R (~21.0 ppm), CH3-C(=O)-Ar (~26.5 ppm), CH3-C(=O)-R (~29.5 ppm)
    if env.edges[c].len() == 1 {
        let nb = env.edges[c][0].to;
        if is_carbonyl_carbon(env, nb) {
            if is_acid_ester_amide_carbonyl(env, nb) {
                shift = 21.0;
            } else if env.edges[nb]
                .iter()
                .any(|x| x.to != c && env.aromatic[x.to])
            {
                shift = 26.5;
            } else if env.atoms[nb].h >= 1 {
                shift = 30.8;
            } else {
                shift = 29.5;
            }
        }
    }

    let sd = if n_alpha_hetero >= 2 || (n_alpha_hetero >= 1 && !beta_hetero_incs.is_empty()) {
        4.2
    } else if in_3ring || in_4ring || in_5ring || in_6ring || (has_alpha_aryl && has_alpha_carbonyl)
    {
        3.5
    } else {
        2.5
    };
    (shift.max(-5.0), sd, 0)
}

/// Predict ¹H chemical shift `(ppm, sd_ppm, level)` for protons attached to heavy atom `c`.
fn predict_h1_additivity(
    mol: &AnalytMol,
    env: &TopologicalEnv,
    c: usize,
    solvent: Option<&str>,
) -> (f64, f64, usize) {
    let el = env.atoms[c].el.as_str();
    let is_dmso = solvent.is_some_and(|s| s.to_ascii_uppercase().contains("DMSO"));

    match el {
        "O" => {
            // Carboxylic acid, phenol, or aliphatic alcohol
            if env.edges[c].iter().any(|e| is_carbonyl_carbon(env, e.to)) {
                return (if is_dmso { 12.20 } else { 11.40 }, 0.40, 0);
            }
            if env.edges[c].iter().any(|e| env.aromatic[e.to]) {
                return (if is_dmso { 9.35 } else { 5.35 }, 0.38, 0);
            }
            return (if is_dmso { 4.55 } else { 2.45 }, 0.42, 0);
        }
        "N" => {
            if env.atoms[c].charge > 0 {
                return (7.85, 0.40, 0);
            }
            if env.aromatic[c] {
                // Pyrrole / indole NH
                return (if is_dmso { 10.80 } else { 8.40 }, 0.35, 0);
            }
            if env.edges[c].iter().any(|e| is_carbonyl_carbon(env, e.to)) {
                // Amide NH
                return (if is_dmso { 7.90 } else { 6.35 }, 0.35, 0);
            }
            if env.edges[c].iter().any(|e| env.aromatic[e.to]) {
                // Aniline NH2
                return (if is_dmso { 5.05 } else { 3.65 }, 0.35, 0);
            }
            return (1.65, 0.42, 0);
        }
        "S" => {
            let aryl = env.edges[c].iter().any(|e| env.aromatic[e.to]);
            return (if aryl { 3.45 } else { 1.55 }, 0.38, 0);
        }
        "C" => {}
        _ => return (2.00, 0.45, 0),
    }

    match classify_carbon_hybrid(env, c) {
        CarbonHybrid::HaptoCp => (4.16, 0.28, 0), // Ferrocene / Cp ~4.15 ppm
        CarbonHybrid::HaptoArene => (5.30, 0.35, 0),
        CarbonHybrid::SpAlkyne => {
            let mut shift = 1.95;
            for e in &env.edges[c] {
                if env.bonds[e.bond_idx].order == 3 {
                    let other_c = e.to;
                    for e2 in &env.edges[other_c] {
                        if e2.to != c {
                            match classify_substituent(env, other_c, e2.to) {
                                SubstituentKind::Aryl => shift = 3.07,
                                SubstituentKind::CarbonylKetoneAld
                                | SubstituentKind::CarbonylAcidEsterAmide => shift = 3.20,
                                _ => {}
                            }
                        }
                    }
                }
            }
            (shift, 0.28, 0)
        }
        CarbonHybrid::SpAllene => (4.85, 0.35, 0),
        CarbonHybrid::SpCumulene => (4.50, 0.40, 0),
        CarbonHybrid::SpNitrile => (2.0, 0.40, 0),
        CarbonHybrid::Sp2Imine => {
            let dbl_n = env.edges[c]
                .iter()
                .find(|e| env.bonds[e.bond_idx].order == 2 && env.atoms[e.to].el == "N")
                .map(|e| e.to);
            predict_imine_h1_for_dbl(env, c, dbl_n)
        }
        CarbonHybrid::Sp2Carbonyl => {
            // Aldehyde or formyl H
            let mut shift = 9.76;
            for e in &env.edges[c] {
                if env.bonds[e.bond_idx].order == 1 {
                    match classify_substituent(env, c, e.to) {
                        SubstituentKind::Aryl => shift = 10.00,
                        SubstituentKind::Alkenyl => shift = 9.55,
                        SubstituentKind::Alkoxy => shift = 8.08, // formate
                        SubstituentKind::Amino | SubstituentKind::AmidoN => shift = 8.02, // formamide
                        SubstituentKind::Hydroxy => shift = 8.06, // formic acid
                        _ => {}
                    }
                }
            }
            (shift, 0.25, 0)
        }
        CarbonHybrid::Sp2Alkene => predict_alkene_h1(mol, env, c),
        CarbonHybrid::Sp2Aromatic => predict_aromatic_h1(env, c),
        CarbonHybrid::Sp3 => predict_sp3_h1(env, c),
    }
}

fn predict_imine_h1_for_dbl(
    env: &TopologicalEnv,
    c: usize,
    dbl_n: Option<usize>,
) -> (f64, f64, usize) {
    let mut shift = 8.15;
    if let Some(n_idx) = dbl_n {
        if env.edges[n_idx]
            .iter()
            .any(|e| e.to != c && env.atoms[e.to].el == "O")
        {
            shift = 7.65; // aldoxime
        } else if env.edges[n_idx]
            .iter()
            .any(|e| e.to != c && env.atoms[e.to].el == "N")
        {
            shift = 7.75; // hydrazone
        }
    }
    if env.edges[c].iter().any(|e| env.aromatic[e.to]) {
        shift += 0.35;
    }
    (shift, 0.35, 0)
}

fn predict_alkene_h1(mol: &AnalytMol, env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    if env.atom_kekule_variable[c] {
        let mut shifts: Vec<f64> = env.edges[c]
            .iter()
            .filter(|e| env.kekule_variable_bonds[e.bond_idx])
            .map(|e| {
                if env.atoms[e.to].el == "N" {
                    predict_imine_h1_for_dbl(env, c, Some(e.to)).0
                } else {
                    predict_alkene_h1_for_dbl(mol, env, c, Some(e.to), true).0
                }
            })
            .collect();
        if !shifts.is_empty() {
            shifts.sort_by(f64::total_cmp);
            let mean = shifts.iter().sum::<f64>() / (shifts.len() as f64);
            return (mean, 0.28, 0);
        }
    }
    let dbl_nb = env.edges[c]
        .iter()
        .find(|e| env.bonds[e.bond_idx].order == 2)
        .map(|e| e.to);
    predict_alkene_h1_for_dbl(mol, env, c, dbl_nb, false)
}

fn predict_alkene_h1_for_dbl(
    mol: &AnalytMol,
    env: &TopologicalEnv,
    c: usize,
    dbl_nb: Option<usize>,
    ignore_stereo: bool,
) -> (f64, f64, usize) {
    // Pascual-Meier-Simon rule (1966): delta = 5.25 + Z_gem + Z_cis + Z_trans
    let mut shift = 5.25;

    let pms_inc = |kind: SubstituentKind| -> (f64, f64, f64) {
        // (Z_gem, Z_cis, Z_trans)
        match kind {
            SubstituentKind::Alkyl => (0.45, -0.22, -0.28),
            SubstituentKind::Aryl => (1.38, 0.36, -0.07),
            SubstituentKind::Alkenyl => (1.00, -0.09, -0.23),
            SubstituentKind::Imine => (0.75, 0.45, 0.25),
            SubstituentKind::Alkynyl => (0.47, 0.38, 0.12),
            SubstituentKind::CarbonylKetoneAld => (1.10, 0.98, 0.32),
            SubstituentKind::CarbonylAcidEsterAmide => (0.80, 0.98, 0.32),
            SubstituentKind::Nitrile => (0.27, 0.75, 0.55),
            SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => (1.22, -1.07, -1.21),
            SubstituentKind::Acyloxy => (2.11, -0.35, -0.64),
            SubstituentKind::Amino | SubstituentKind::AmidoN => (0.80, -1.26, -1.21),
            SubstituentKind::Chloro => (1.08, 0.18, 0.13),
            SubstituentKind::Bromo => (1.07, 0.45, 0.55),
            SubstituentKind::Fluoro => (1.54, -0.40, -1.02),
            SubstituentKind::Iodo => (1.14, 0.81, 0.88),
            SubstituentKind::Nitro => (1.87, 1.30, 0.62),
            _ => (0.30, 0.0, 0.0),
        }
    };

    let mut zg_incs: Vec<f64> = env.edges[c]
        .iter()
        .filter(|e| Some(e.to) != dbl_nb)
        .map(|e| pms_inc(classify_substituent(env, c, e.to)).0)
        .collect();
    zg_incs.sort_by(f64::total_cmp);
    for zg in zg_incs {
        shift += zg;
    }

    if let Some(other) = dbl_nb {
        let mut other_subs: Vec<(AtomTopoSig, usize)> = env.edges[other]
            .iter()
            .filter(|e| e.to != c)
            .map(|e| (atom_topo_sig(env, e.to), e.to))
            .collect();
        other_subs.sort();
        if other_subs.len() == 2 {
            let (_, zc0, zt0) = pms_inc(classify_substituent(env, other, other_subs[0].1));
            let (_, zc1, zt1) = pms_inc(classify_substituent(env, other, other_subs[1].1));
            shift += 0.5 * (zc0 + zt0 + zc1 + zt1);
        } else if other_subs.len() == 1 {
            let sub = other_subs[0].1;
            let (_, z_cis, z_trans) = pms_inc(classify_substituent(env, other, sub));
            let c_subs: Vec<usize> = env.edges[c]
                .iter()
                .filter(|e| e.to != other)
                .map(|e| e.to)
                .collect();
            let rel = if !ignore_stereo && c_subs.len() == 1 {
                alkene_heavy_subs_trans(
                    mol,
                    env.from_mol[c],
                    env.from_mol[other],
                    env.from_mol[c_subs[0]],
                    env.from_mol[sub],
                )
            } else {
                None
            };
            match rel {
                Some(true) => shift += z_cis,
                Some(false) => shift += z_trans,
                None => shift += 0.5 * (z_cis + z_trans),
            }
        }
    }

    (shift, 0.28, 0)
}

fn predict_aromatic_6ring_h1(env: &TopologicalEnv, ring6: &[usize]) -> (f64, f64) {
    let mut shift = 7.27;
    let fused_partners = find_fused_partner_rings(env, ring6);
    let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
    for fp in &fused_partners {
        for &w in &fp.partner {
            if !ring6.contains(&w) {
                fused_exo_atoms.insert(w);
            }
        }
    }

    let mut ring6_n_positions = Vec::new();
    let mut n_incs: Vec<f64> = Vec::new();
    let mut sub_incs: Vec<f64> = Vec::new();
    for (pos, &rv) in ring6.iter().enumerate() {
        if pos == 0 {
            continue;
        }
        let d = pos.min(6 - pos); // 1=ortho, 2=meta, 3=para
        if env.atoms[rv].el == "N" {
            ring6_n_positions.push(pos);
            n_incs.push(match d {
                1 => 1.33, // pyridine H2 ~ 8.60
                2 => 0.01, // pyridine H3 ~ 7.28
                3 => 0.41, // pyridine H4 ~ 7.68
                _ => 0.0,
            });
            continue;
        }
        for e in &env.edges[rv] {
            if !ring6.contains(&e.to) && !fused_exo_atoms.contains(&e.to) {
                let (_, mut inc_h) = benzene_substituent_increments(env, rv, e.to);
                if env.atoms[e.to].el == "C"
                    && classify_carbon_hybrid(env, e.to) == CarbonHybrid::Sp3
                {
                    let has_alpha_ewg = env.edges[e.to].iter().any(|x| {
                        x.to != rv
                            && matches!(
                                classify_substituent(env, e.to, x.to),
                                SubstituentKind::CarbonylAcidEsterAmide
                                    | SubstituentKind::CarbonylKetoneAld
                                    | SubstituentKind::Nitrile
                                    | SubstituentKind::Hydroxy
                            )
                    });
                    if has_alpha_ewg {
                        inc_h[0] += 0.12;
                        inc_h[1] += 0.03;
                    }
                }
                sub_incs.push(inc_h[d - 1]);
            }
        }
    }
    n_incs.sort_by(f64::total_cmp);
    for inc in n_incs {
        shift += inc;
    }
    sub_incs.sort_by(f64::total_cmp);
    for inc in sub_incs {
        shift += inc;
    }

    let mut fused_deltas: Vec<f64> = Vec::new();
    for fp in &fused_partners {
        let d_u = fp.pos_u.min(6 - fp.pos_u);
        let d_v = fp.pos_v.min(6 - fp.pos_v);
        let d_min = d_u.min(d_v);
        let mut delta = 0.0;
        if fp.partner.len() == 6 {
            let partner_has_n = fp.partner.iter().any(|&w| {
                !ring6.contains(&w) && env.atoms[w].el == "N" && !is_carbonyl_carbon(env, w)
            });
            let self_has_n = !ring6_n_positions.is_empty();
            if !self_has_n {
                // Naphthalene ring current: alpha +0.58 (7.85), beta +0.21 (7.48)
                delta += if d_min == 1 { 0.58 } else { 0.21 };
                if partner_has_n {
                    let n_adj_u = env.atoms[fp.partner[5]].el == "N";
                    let n_adj_v = env.atoms[fp.partner[2]].el == "N";
                    if n_adj_u || n_adj_v {
                        let (d_n_bh, d_other_bh) = if n_adj_u { (d_u, d_v) } else { (d_v, d_u) };
                        delta += match (d_n_bh, d_other_bh) {
                            (1, 2) => 0.26,  // Quinoline H8 (peri to N1 -> 8.11)
                            (2, 3) => 0.24,  // Quinoline H7 (~7.72)
                            (3, 2) => 0.06,  // Quinoline H6 (~7.54)
                            (2, 1) => -0.04, // Quinoline H5 (~7.81)
                            _ => 0.0,
                        };
                    }
                }
            } else {
                // Pyridine ring fused to benzene (Quinoline H2/H3/H4)
                let n_pos = ring6_n_positions[0];
                let d_c_to_n = n_pos.min(6 - n_pos);
                delta += match (d_min, d_c_to_n) {
                    (2, 1) => 0.32, // H2 (~8.92)
                    (2, 2) => 0.11, // H3 (~7.39)
                    (1, 3) => 0.47, // H4 (~8.15)
                    _ => 0.20,
                };
            }
        } else if fp.partner.len() == 5 {
            let het_at_u = matches!(env.atoms[fp.partner[4]].el.as_str(), "N" | "O" | "S");
            let het_at_v = matches!(env.atoms[fp.partner[2]].el.as_str(), "N" | "O" | "S");
            if het_at_u || het_at_v {
                let (het_idx, d_h_bh, d_c_bh) = if het_at_u {
                    (fp.partner[4], d_u, d_v)
                } else {
                    (fp.partner[2], d_v, d_u)
                };
                if env.atoms[het_idx].el == "N" {
                    delta += match (d_h_bh, d_c_bh) {
                        (1, 2) => 0.13,  // Indole H7 (~7.40)
                        (2, 1) => 0.38,  // Indole H4 (~7.65)
                        (2, 3) => -0.05, // Indole H6 (~7.22)
                        (3, 2) => -0.15, // Indole H5 (~7.12)
                        _ => 0.0,
                    };
                } else {
                    delta += if d_min == 1 { 0.25 } else { 0.0 };
                }
            }
        }
        fused_deltas.push(delta);
    }
    fused_deltas.sort_by(f64::total_cmp);
    for d in fused_deltas {
        shift += d;
    }

    let sd = if fused_partners.is_empty() {
        0.26
    } else {
        0.34
    };
    (shift, sd)
}

fn predict_aromatic_5ring_h1(env: &TopologicalEnv, ring5: &[usize]) -> (f64, f64) {
    let fused_partners = find_fused_partner_rings(env, ring5);
    let (donors, azine_ns) = collect_ring5_donors_and_azines(env, ring5);
    let donor_pos = donors.first().map(|d| (d.dist, d.el));
    let mut shift = 7.10;
    if let Some(primary) = donors.first() {
        shift = match primary.el {
            "O" => {
                if primary.dist == 1 {
                    7.42
                } else {
                    6.38
                }
            }
            "S" => {
                if primary.dist == 1 {
                    7.31
                } else {
                    7.10
                }
            }
            "N" => {
                if primary.dist == 1 {
                    6.80
                } else {
                    6.22
                }
            }
            _ => 7.10,
        };
        let mut sec_incs: Vec<f64> = donors[1..]
            .iter()
            .filter(|sec| sec.el == "N")
            .map(|sec| if sec.dist == 1 { 0.50 } else { 0.10 })
            .collect();
        sec_incs.sort_by(f64::total_cmp);
        for inc in sec_incs {
            shift += inc;
        }
    }
    let mut az_incs: Vec<f64> = azine_ns
        .iter()
        .map(|&(d, _, _)| if d == 1 { 0.72 } else { 0.15 }) // Imidazole / purinone-type H8
        .collect();
    az_incs.sort_by(f64::total_cmp);
    for inc in az_incs {
        shift += inc;
    }
    let mut fused_deltas: Vec<f64> = Vec::new();
    for fp in &fused_partners {
        if fp.partner.len() == 6 {
            let partner_has_co = fp
                .partner
                .iter()
                .any(|&w| !ring5.contains(&w) && is_carbonyl_carbon(env, w));
            if !partner_has_co {
                if let Some((d_het, _)) = donor_pos {
                    fused_deltas.push(if d_het == 1 { 0.40 } else { 0.33 }); // Indole H2 (7.20), H3 (6.55)
                }
            }
        }
    }
    fused_deltas.sort_by(f64::total_cmp);
    for d in fused_deltas {
        shift += d;
    }
    (shift, 0.35)
}

fn predict_aromatic_h1(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    let rings6 = find_all_aromatic_6rings_containing(env, c);
    if !rings6.is_empty() {
        let mut shifts = Vec::with_capacity(rings6.len());
        let mut sds = Vec::with_capacity(rings6.len());
        for ring6 in &rings6 {
            let (sh, sd) = predict_aromatic_6ring_h1(env, ring6);
            shifts.push(sh);
            sds.push(sd);
        }
        shifts.sort_by(f64::total_cmp);
        sds.sort_by(f64::total_cmp);
        let k = rings6.len() as f64;
        return (
            shifts.iter().sum::<f64>() / k,
            sds.iter().sum::<f64>() / k,
            0,
        );
    }

    let rings5 = find_all_aromatic_5rings_containing(env, c);
    if !rings5.is_empty() {
        let mut shifts = Vec::with_capacity(rings5.len());
        let mut sds = Vec::with_capacity(rings5.len());
        for ring5 in &rings5 {
            let (sh, sd) = predict_aromatic_5ring_h1(env, ring5);
            shifts.push(sh);
            sds.push(sd);
        }
        shifts.sort_by(f64::total_cmp);
        sds.sort_by(f64::total_cmp);
        let k = rings5.len() as f64;
        return (
            shifts.iter().sum::<f64>() / k,
            sds.iter().sum::<f64>() / k,
            0,
        );
    }

    (7.27, 0.38, 0)
}

fn predict_sp3_h1(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    let h = env.atoms[c].h;
    // Base sp3 shift (literature-initialized from Pretsch/Shoolery, tuned on R2_DEV):
    // CH3 = 0.88, CH2 = 1.25, CH = 1.55 (methane = 0.23)
    let base = match h {
        4 => 0.23,
        3 => 0.88,
        2 => 1.25,
        _ => 1.55,
    };
    let mut shift = base;

    // Alpha substituent increments (Curzon / Shoolery / Pretsch, tuned on R2_DEV)
    let mut non_alkyl_alpha = 0usize;
    let mut n_alpha_o_n_f = 0usize;
    let mut n_alpha_heavy_hal = 0usize;
    let mut has_alpha_hetero = false;
    let mut has_amide_or_arom_n = false;
    let mut alpha_incs: Vec<f64> = Vec::new();

    for e in &env.edges[c] {
        let a = e.to;
        let kind = classify_substituent(env, c, a);
        if kind != SubstituentKind::Alkyl {
            non_alkyl_alpha += 1;
        }
        if is_electronegative_hetero_kind(kind) {
            has_alpha_hetero = true;
        }
        let inc = match kind {
            SubstituentKind::Alkyl => 0.0,
            SubstituentKind::Aryl => 1.38,
            SubstituentKind::Alkenyl => 0.78,
            SubstituentKind::Imine => 0.95,
            SubstituentKind::Alkynyl => 0.95,
            SubstituentKind::CarbonylKetoneAld => {
                if env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]) {
                    1.70 // ArC(=O)-CH3
                } else {
                    1.24 // RC(=O)-CH3
                }
            }
            SubstituentKind::CarbonylAcidEsterAmide => {
                let has_or_oh = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.atoms[x.to].el == "O");
                if has_or_oh {
                    1.17 // CH3C(=O)OR
                } else {
                    1.10 // amide
                }
            }
            SubstituentKind::Nitrile => 1.25,
            SubstituentKind::Hydroxy => {
                n_alpha_o_n_f += 1;
                2.42 // CH3CH2OH
            }
            SubstituentKind::Alkoxy => {
                n_alpha_o_n_f += 1;
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                if aryl_o {
                    2.91 // Ar-O-CH3
                } else {
                    2.28
                }
            }
            SubstituentKind::Acyloxy => {
                n_alpha_o_n_f += 1;
                2.87 // CH3COOCH2CH3
            }
            SubstituentKind::Amino => {
                n_alpha_o_n_f += 1;
                if env.aromatic[a] {
                    has_amide_or_arom_n = true;
                    // Check if aromatic 5-ring also has an azine =N- (azole/purine N-alkyl)
                    let in_azole = find_all_aromatic_5rings_containing(env, a).iter().any(|r| {
                        r.iter().any(|&rv| {
                            rv != a && env.atoms[rv].el == "N" && env.edges[rv].len() == 2
                        })
                    });
                    if in_azole {
                        3.05 // Azole N-CH3
                    } else {
                        2.85 // Pyrrole/indole N-CH3
                    }
                } else {
                    1.55
                }
            }
            SubstituentKind::Ammonium => {
                n_alpha_o_n_f += 1;
                2.10
            }
            SubstituentKind::AmidoN => {
                n_alpha_o_n_f += 1;
                has_amide_or_arom_n = true;
                let n_co = env.edges[a]
                    .iter()
                    .filter(|x| x.to != c && is_carbonyl_carbon(env, x.to))
                    .count();
                let has_ar = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.aromatic[x.to] && !is_carbonyl_carbon(env, x.to));
                if n_co >= 2 {
                    2.52 // Imide / cyclic urea N-CH3
                } else if n_co == 1 && has_ar {
                    2.70 // Heteroaromatic urea N-CH3
                } else {
                    2.04 // Amide N-CH3 (DMF)
                }
            }
            SubstituentKind::Nitro => {
                n_alpha_o_n_f += 1;
                3.38
            }
            SubstituentKind::Sulfonyl => 1.95,
            SubstituentKind::Sulfinyl => 1.55,
            SubstituentKind::Thio => 1.25,
            SubstituentKind::Fluoro => {
                n_alpha_o_n_f += 1;
                3.35
            }
            SubstituentKind::Chloro => {
                n_alpha_heavy_hal += 1;
                2.20
            }
            SubstituentKind::Bromo => {
                n_alpha_heavy_hal += 1;
                2.05
            }
            SubstituentKind::Iodo => {
                n_alpha_heavy_hal += 1;
                1.85
            }
            SubstituentKind::Silyl => -0.85,
            _ => 0.40,
        };
        alpha_incs.push(inc);
    }
    alpha_incs.sort_by(f64::total_cmp);
    for inc in alpha_incs {
        shift += inc;
    }

    // Geminal multi-substituent saturation damping on sp3 carbon
    if non_alkyl_alpha >= 2 {
        let excess = shift - base;
        let damp = if n_alpha_o_n_f >= 2 {
            0.78 // Geminal di-oxygen / acetal / anomeric CH (e.g., alpha-D-glucose H1)
        } else if n_alpha_heavy_hal >= 3 {
            0.86 // Polyhalo CHCl3
        } else {
            0.84 // Mixed alpha-amino acid / alpha-arylpropionic acid
        };
        shift = base + excess * damp;
    }

    // Beta substituent increments (attached to an sp3 carbon neighbor `a` of `c`)
    let mut n_beta_oxy = 0usize;
    let mut beta_incs: Vec<f64> = Vec::new();
    for e in &env.edges[c] {
        let a = e.to;
        if classify_substituent(env, c, a) != SubstituentKind::Alkyl {
            continue;
        }
        for e2 in &env.edges[a] {
            if e2.to == c {
                continue;
            }
            let bk = classify_substituent(env, a, e2.to);
            let beta_inc = match bk {
                SubstituentKind::Alkyl => 0.02,
                SubstituentKind::Aryl => 0.32,
                SubstituentKind::Alkenyl | SubstituentKind::Alkynyl => 0.12,
                SubstituentKind::CarbonylKetoneAld => 0.22,
                SubstituentKind::CarbonylAcidEsterAmide => 0.28,
                SubstituentKind::Nitrile => 0.35,
                SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => {
                    n_beta_oxy += 1;
                    if has_alpha_hetero {
                        0.07 // Polyol / sugar saturation damping
                    } else {
                        0.34 // CH3-CH2-OH
                    }
                }
                SubstituentKind::Acyloxy => {
                    n_beta_oxy += 1;
                    if has_alpha_hetero {
                        0.09
                    } else {
                        0.38
                    }
                }
                SubstituentKind::Amino => {
                    if has_alpha_hetero {
                        0.08
                    } else {
                        0.25
                    }
                }
                SubstituentKind::Ammonium => 0.45,
                SubstituentKind::AmidoN => {
                    if has_alpha_hetero {
                        0.08
                    } else {
                        0.28
                    }
                }
                SubstituentKind::Nitro => 0.62,
                SubstituentKind::Sulfonyl => 0.42,
                SubstituentKind::Fluoro => 0.42,
                SubstituentKind::Chloro => 0.52,
                SubstituentKind::Bromo => 0.62,
                SubstituentKind::Iodo => 0.68,
                _ => 0.05,
            };
            beta_incs.push(beta_inc);
        }
    }
    beta_incs.sort_by(f64::total_cmp);
    for inc in beta_incs {
        shift += inc;
    }

    // Ring corrections: cyclopropane upfield, 5/6-membered cyclic ethers/polyols/alicyclics
    let in_3ring = !find_all_simple_cycles_containing(env, c, 3, false).is_empty();
    let in_5ring = !in_3ring && !find_all_simple_cycles_containing(env, c, 5, false).is_empty();
    let in_6ring =
        !in_3ring && !in_5ring && !find_all_simple_cycles_containing(env, c, 6, false).is_empty();
    let is_polyol_ch =
        h == 1 && has_alpha_hetero && non_alkyl_alpha == 1 && n_beta_oxy >= 1 && in_6ring;

    if in_3ring {
        shift -= 0.70;
    } else if in_5ring && h == 2 {
        shift += 0.20; // 5-ring CH2 deshielding (THF: 3.75 / 1.81 ppm)
    } else if is_polyol_ch {
        // Pyranose / cyclitol secondary CH(OH)/CH(OR) axial/equatorial average
        shift -= 0.35;
    } else if in_6ring && h == 2 && !has_alpha_hetero && non_alkyl_alpha == 0 {
        shift += 0.16; // Cyclohexane / cyclohexanone C3,4,5 CH2
    }

    let sd = if n_alpha_heavy_hal >= 2 || n_alpha_o_n_f >= 2 || is_polyol_ch || has_amide_or_arom_n
    {
        0.35
    } else if in_5ring || in_6ring || has_alpha_hetero {
        0.30
    } else {
        0.25
    };
    (shift, sd, 0)
}

/// Determine whether two heavy substituents `sub_u` on `u` and `sub_v` on `v` across double bond `u=v`
/// are *trans* (`Some(true)`), *cis* (`Some(false)`), or geometrically unspecified (`None`).
fn alkene_heavy_subs_trans(
    mol: &AnalytMol,
    u: usize,
    v: usize,
    sub_u: usize,
    sub_v: usize,
) -> Option<bool> {
    let dbl_idx = mol.bond_between(u, v)?;
    let dbl = &mol.bonds[dbl_idx];
    match dbl.stereo {
        BondStereoTag::Trans => return Some(true),
        BondStereoTag::Cis => return Some(false),
        BondStereoTag::Either => return None,
        _ => {}
    }

    let bu = mol.bond_between(u, sub_u)?;
    let bv = mol.bond_between(v, sub_v)?;

    let side_on = |center: usize, b_idx: usize| -> Option<i8> {
        let sb = &mol.bonds[b_idx];
        match sb.stereo {
            BondStereoTag::Slash => Some(if sb.a == center { 1 } else { -1 }),
            BondStereoTag::Backslash => Some(if sb.a == center { -1 } else { 1 }),
            _ => None,
        }
    };

    if let (Some(su), Some(sv)) = (side_on(u, bu), side_on(v, bv)) {
        return Some(su != sv);
    }

    // Check 2D coordinates if explicitly provided (not auto-generated from SMILES without `/` `\`)
    if mol.atoms[u].smiles_neighbor_order.is_empty() {
        let ax = mol.atoms[v].x - mol.atoms[u].x;
        let ay = mol.atoms[v].y - mol.atoms[u].y;
        let ux = mol.atoms[sub_u].x - mol.atoms[u].x;
        let uy = mol.atoms[sub_u].y - mol.atoms[u].y;
        let vx = mol.atoms[sub_v].x - mol.atoms[v].x;
        let vy = mol.atoms[sub_v].y - mol.atoms[v].y;
        let cu = ax * uy - ay * ux;
        let cv = ax * vy - ay * vx;
        if (cu * cv).abs() > 1e-6 {
            return Some(cu * cv < 0.0);
        }
    }

    None
}

/// Estimate vicinal `³J_HH` (in Hz) between protons on adjacent heavy atoms `a` and `b`.
fn estimate_vicinal_j(
    mol: &AnalytMol,
    env: &TopologicalEnv,
    a: usize,
    b: usize,
) -> (f64, &'static str) {
    let Some(edge) = env.edges[a].iter().find(|e| e.to == b) else {
        return (7.0, "3J_alkyl");
    };
    if edge.bond_sym == "~" {
        // Hapto ring (Cp = 2.5 Hz, η6-arene = 6.5 Hz)
        let mut ring = HashSet::new();
        let mut q = VecDeque::new();
        ring.insert(a);
        q.push_back(a);
        while let Some(u) = q.pop_front() {
            for x in &env.edges[u] {
                if x.bond_sym == "~" && ring.insert(x.to) {
                    q.push_back(x.to);
                }
            }
        }
        return if ring.len() == 5 {
            (2.5, "3J_hapto")
        } else {
            (6.5, "3J_hapto")
        };
    }
    if edge.bond_sym == "*" {
        return (8.0, "3J_ortho");
    }
    if edge.bond_sym == "=" {
        // Alkene 3J_HH: check cis (~10.5 Hz) vs trans (~15.5 Hz)
        let subs_a: Vec<usize> = env.edges[a]
            .iter()
            .filter(|x| x.to != b)
            .map(|x| x.to)
            .collect();
        let subs_b: Vec<usize> = env.edges[b]
            .iter()
            .filter(|x| x.to != a)
            .map(|x| x.to)
            .collect();
        if subs_a.len() == 1 && subs_b.len() == 1 {
            match alkene_heavy_subs_trans(
                mol,
                env.from_mol[a],
                env.from_mol[b],
                env.from_mol[subs_a[0]],
                env.from_mol[subs_b[0]],
            ) {
                Some(true) => return (15.5, "3J_trans"),
                Some(false) => return (10.5, "3J_cis"),
                None => {}
            }
        }
        return (12.0, "3J_alkene");
    }

    let is_aldehyde = |i: usize| {
        env.edges[i]
            .iter()
            .any(|x| x.bond_sym == "=" && env.labels[x.to] == "O")
            && env.atoms[i].h == 1
    };
    if is_aldehyde(a) || is_aldehyde(b) {
        return (2.5, "3J_ald");
    }

    let is_sp2 = |i: usize| {
        env.edges[i]
            .iter()
            .any(|x| x.bond_sym == "=" || x.bond_sym == "*")
    };
    if is_sp2(a) || is_sp2(b) {
        (7.2, "3J_allylic")
    } else {
        (7.0, "3J_alkyl")
    }
}

/// Compute exact first-order multiplet splitting tree lines normalized to `total_nuclei`.
pub fn compute_multiplet_lines(
    couplings: &[SpinCoupling],
    total_nuclei: usize,
) -> Vec<MultipletLine> {
    let mut tree: BTreeMap<i64, f64> = BTreeMap::new(); // key = offset in 0.001 Hz
    tree.insert(0, total_nuclei as f64);

    for c in couplings {
        if c.count == 0 || c.j_hz <= 0.0 {
            continue;
        }
        let n = c.count;
        // Binomial coefficients C(n, k) / 2^n
        let mut binom = vec![1.0f64; n + 1];
        for k in 1..=n {
            binom[k] = binom[k - 1] * ((n - k + 1) as f64) / (k as f64);
        }
        let norm = 2.0_f64.powi(n as i32);
        let mut next: BTreeMap<i64, f64> = BTreeMap::new();
        for (&base_milli_hz, &amp) in &tree {
            for (k, &bk) in binom.iter().enumerate() {
                // Shifts from -n/2 * J to +n/2 * J in steps of J
                let shift_hz = (k as f64 - 0.5 * (n as f64)) * c.j_hz;
                let key = base_milli_hz + (shift_hz * 1000.0).round() as i64;
                *next.entry(key).or_insert(0.0) += amp * (bk / norm);
            }
        }
        tree = next;
    }

    // Merge lines within 0.05 Hz (50 milli-Hz)
    let mut merged: Vec<MultipletLine> = Vec::with_capacity(tree.len());
    for (k, intensity) in tree {
        let hz = k as f64 / 1000.0;
        if let Some(last) = merged.last_mut() {
            if (hz - last.offset_hz).abs() < 0.05 {
                let total = last.intensity + intensity;
                if total > 0.0 {
                    last.offset_hz = (last.offset_hz * last.intensity + hz * intensity) / total;
                }
                last.intensity = total;
                continue;
            }
        }
        merged.push(MultipletLine {
            offset_hz: hz,
            intensity,
        });
    }
    merged
}

fn has_protic_h2o_token(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 3 {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = s[start..].find("H2O") {
        let idx = start + rel;
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = idx + 3 == bytes.len() || !bytes[idx + 3].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn parse_trailing_pct(prefix: &str) -> Option<f64> {
    let pct_pos = prefix.rfind('%')?;
    let before = prefix[..pct_pos].trim_end();
    let num_start = before
        .rfind(|c: char| !(c.is_ascii_digit() || c == '.'))
        .map_or(0, |i| i + 1);
    before[num_start..].parse::<f64>().ok()
}

fn aqueous_h2o_fraction(s: &str) -> Option<f64> {
    if !has_protic_h2o_token(s) {
        return None;
    }
    let has_d2o = s.contains("D2O")
        || s.contains("2H2O")
        || s.contains("DEUTERIUM OXIDE")
        || s.contains("DEUTERIUMOXIDE")
        || s.contains("HEAVY WATER")
        || s.contains("DEUTERATED WATER")
        || s.contains("WATER-D2");

    // 1. Look for explicit percentages in `/`, `+`, `&`, `;`-delimited parts.
    let mut h2o_pct: Option<f64> = None;
    let mut d2o_pct: Option<f64> = None;
    for part in s.split(['/', '+', '&', ';']) {
        let part_trim = part.trim();
        let part_h2o = has_protic_h2o_token(part_trim);
        let part_d2o = part_trim.contains("D2O")
            || part_trim.contains("2H2O")
            || part_trim.contains("DEUTERIUM");
        if part_h2o && !part_d2o {
            if let Some(p) = parse_trailing_pct(part_trim) {
                h2o_pct = Some(h2o_pct.unwrap_or(0.0) + p);
            }
        } else if part_d2o && !part_h2o {
            if let Some(p) = parse_trailing_pct(part_trim) {
                d2o_pct = Some(d2o_pct.unwrap_or(0.0) + p);
            }
        }
    }
    if let (Some(h), Some(d)) = (h2o_pct, d2o_pct) {
        if h + d > 0.0 {
            return Some(h / (h + d));
        }
    } else if let Some(h) = h2o_pct {
        return Some((h / 100.0).clamp(0.0, 1.0));
    } else if let Some(d) = d2o_pct {
        return Some((1.0 - d / 100.0).clamp(0.0, 1.0));
    }

    // 2. Look for an explicit `A:B` volume ratio alongside H2O/D2O.
    if has_d2o {
        let bytes = s.as_bytes();
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b':'
                && idx > 0
                && idx + 1 < bytes.len()
                && bytes[idx - 1].is_ascii_digit()
                && bytes[idx + 1].is_ascii_digit()
            {
                let a_start = s[..idx]
                    .rfind(|c: char| !(c.is_ascii_digit() || c == '.'))
                    .map_or(0, |i| i + 1);
                let b_end = s[idx + 1..]
                    .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                    .map_or(s.len(), |i| idx + 1 + i);
                if let (Ok(a), Ok(b)) = (
                    s[a_start..idx].parse::<f64>(),
                    s[idx + 1..b_end].parse::<f64>(),
                ) {
                    if a + b > 0.0 {
                        let h2o_pos = s.find("H2O").unwrap_or(usize::MAX);
                        let d2o_pos = s
                            .find("D2O")
                            .or_else(|| s.find("2H2O"))
                            .or_else(|| s.find("DEUTERIUM"))
                            .unwrap_or(usize::MAX);
                        return Some(if h2o_pos <= d2o_pos {
                            a / (a + b)
                        } else {
                            b / (a + b)
                        });
                    }
                }
            }
        }
        // Ambiguous H2O/D2O mixture without explicit proportions: retain labile protons.
        return Some(0.5);
    }

    Some(1.0)
}

/// Solvents whose deuterium exchanges out labile `OH`, `NH`, and `SH` protons in ¹H NMR.
pub fn is_exchanging_solvent(solvent: &str) -> bool {
    let s = solvent
        .trim()
        .to_ascii_uppercase()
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
        .replace('²', "2")
        .replace('\u{2013}', "-");
    if s.is_empty() {
        return false;
    }
    if aqueous_h2o_fraction(&s).is_some_and(|frac| frac >= 0.5 - 1e-9) {
        return false;
    }
    s.contains("D2O")
        || s.contains("2H2O")
        || s.contains("DEUTERIUM OXIDE")
        || s.contains("DEUTERIUMOXIDE")
        || s.contains("HEAVY WATER")
        || s.contains("DEUTERATED WATER")
        || s == "WATER"
        || s.contains("WATER-D2")
        || s.contains("CD3OD")
        || s.contains("CD4O")
        || s.contains("MEOD")
        || s.contains("METHANOL-D4")
        || s.contains("METHANOL D4")
        || s.contains("METHANOLD4")
}

/// Type alias for the trained GINE chemical-shift ensemble bundle.
pub type NmrGnnEnsemble = NmrGnnBundle;

/// Chemical-shift prediction mode for small-molecule `1H` and `13C` NMR.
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

/// Parse an [`NmrPredictorMode`] from CLI/API string labels.
pub fn parse_predictor_mode(raw: &str) -> Result<NmrPredictorMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ensemble" => Ok(NmrPredictorMode::Ensemble),
        "gnn" | "gnn-only" | "gnn_only" => Ok(NmrPredictorMode::GnnOnly),
        "hose" | "hose-only" | "hose_only" => Ok(NmrPredictorMode::HoseOnly),
        "additivity" => Ok(NmrPredictorMode::Additivity),
        other => Err(format!(
            "Unknown NMR predictor mode '{other}' (expected ensemble, gnn, hose, or additivity)"
        )),
    }
}

impl std::str::FromStr for NmrPredictorMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_predictor_mode(s)
    }
}

/// Optional overrides and mode selection for [`predict_nmr_with_options`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NmrPredictOptions<'a> {
    pub mode: NmrPredictorMode,
    pub custom_hose: Option<&'a OnmrTables>,
    pub custom_gnn: Option<&'a NmrGnnEnsemble>,
}

static EMBEDDED_GNN_ENSEMBLE: OnceLock<Result<NmrGnnEnsemble, NmrGnnError>> = OnceLock::new();
static EMBEDDED_HOSE_TABLES: OnceLock<Result<OnmrTables, String>> = OnceLock::new();
static EMBEDDED_TRAIN_SCAFFOLDS: OnceLock<Result<TrainScaffoldTable, String>> = OnceLock::new();

/// Student-t (`nu = 5`) theoretical standardized `1-sigma` (`±1.0 * sd_ppm`) coverage (~63.68%).
pub const STUDENT_T5_COVERAGE_1SIGMA: f64 = 0.636_782_532_350_877_3;
/// Student-t (`nu = 5`) theoretical standardized `2-sigma` (`±2.0 * sd_ppm`) coverage (~89.81%).
pub const STUDENT_T5_COVERAGE_2SIGMA: f64 = 0.898_060_521_170_141_8;
/// Student-t (`nu = 5`) quantile multiplier for a nominal `68%` interval (`t_{5, 0.84}`).
pub const STUDENT_T5_QUANTILE_68: f64 = 1.103_668_272_956_062_3;
/// Student-t (`nu = 5`) quantile multiplier for a nominal `95%` interval (`t_{5, 0.975}`).
pub const STUDENT_T5_QUANTILE_95: f64 = 2.570_581_835_636_314_6;

/// Compute the nominal `68%` Student-t (`nu = 5`) prediction interval `(lo, hi)` in ppm
/// (`mu_ppm ± 1.103668 * sd_ppm`), kept distinct from standardized `±1 * sd_ppm` (~63.7%).
pub fn student_t5_interval_68(mu_ppm: f64, sd_ppm: f64) -> (f64, f64) {
    let hw = STUDENT_T5_QUANTILE_68 * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

/// Compute the nominal `95%` Student-t (`nu = 5`) prediction interval `(lo, hi)` in ppm
/// (`mu_ppm ± 2.570582 * sd_ppm`), kept distinct from standardized `±2 * sd_ppm` (~89.8%).
pub fn student_t5_interval_95(mu_ppm: f64, sd_ppm: f64) -> (f64, f64) {
    let hw = STUDENT_T5_QUANTILE_95 * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

/// Compute the standardized `±n_sigma * sd_ppm` band `(lo, hi)` (`1-sigma` ~63.7%, `2-sigma` ~89.8%
/// under Student-t `nu = 5`), kept distinct from nominal `68%` / `95%` quantile intervals.
pub fn student_t5_sigma_band(mu_ppm: f64, sd_ppm: f64, n_sigma: f64) -> (f64, f64) {
    let hw = n_sigma.max(0.0) * sd_ppm.max(0.0);
    (mu_ppm - hw, mu_ppm + hw)
}

/// Lazily decode and SHA-256 verify the embedded V2 Edge-Gated ensemble (`nmr_gnn_v2.bin`).
pub fn embedded_gnn_ensemble() -> Result<&'static NmrGnnEnsemble, NmrGnnError> {
    EMBEDDED_GNN_ENSEMBLE
        .get_or_init(|| {
            let bytes = include_bytes!("../../data/nmr_gnn_v2.bin");
            NmrGnnBundle::from_bytes(bytes)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Lazily decode and validate the embedded Option-1 train-only HOSE lookup table (`nmr_hose_v2.onmr`),
/// returning any decode or validation error rather than discarding it silently.
pub fn try_embedded_hose_tables() -> Result<&'static OnmrTables, String> {
    EMBEDDED_HOSE_TABLES
        .get_or_init(|| {
            let bytes = include_bytes!("../../data/nmr_hose_v2.onmr");
            OnmrTables::from_bytes(bytes)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Lazily decode the embedded Option-1 train-only HOSE lookup table (`nmr_hose_v2.onmr`).
pub fn embedded_hose_tables() -> Option<&'static OnmrTables> {
    try_embedded_hose_tables().ok()
}

/// Lazily decode and validate the embedded sorted `u64` Bemis-Murcko training scaffold table
/// (`nmr_train_scaffolds_v2.bin`).
pub fn try_embedded_train_scaffolds() -> Result<&'static TrainScaffoldTable, String> {
    EMBEDDED_TRAIN_SCAFFOLDS
        .get_or_init(|| {
            let bytes = include_bytes!("../../data/nmr_train_scaffolds_v2.bin");
            TrainScaffoldTable::from_bytes(bytes)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Lazily decode the embedded Bemis-Murcko training scaffold table (`nmr_train_scaffolds_v2.bin`).
pub fn embedded_train_scaffolds() -> Option<&'static TrainScaffoldTable> {
    try_embedded_train_scaffolds().ok()
}

fn is_gnn_organic_element(el: &str) -> bool {
    matches!(
        el,
        "C" | "N" | "O" | "F" | "P" | "S" | "Cl" | "Br" | "I" | "Si" | "B" | "Se" | "As"
    )
}

#[derive(Debug, Clone)]
struct HoseLookupHit {
    shift_ppm: f64,
    sd_raw_ppm: f64,
    count: usize,
    level: usize,
    solvent: Option<String>,
}

/// Look up the deepest matching pooled and solvent-specific HOSE spheres (`6..=0`) in `tables`
/// and apply the OOF-tuned E6 solvent-gating rule (`prefer_solv_ge3` for `13C`, `prefer_solv_ge2` for `1H`).
fn lookup_hose_table(
    tables: &OnmrTables,
    nucleus: NmrNucleus,
    codes: &[String],
    canon_solv: Option<&str>,
    for_fusion: bool,
) -> Option<HoseLookupHit> {
    let main_t = match nucleus {
        NmrNucleus::C13 => &tables.c13,
        NmrNucleus::H1 => &tables.h1,
    };
    let solv_t = match nucleus {
        NmrNucleus::C13 => tables.solvent_c13.as_ref(),
        NmrNucleus::H1 => tables.solvent_h1.as_ref(),
    };
    let mut pool_hit: Option<HoseLookupHit> = None;
    for level in (0..codes.len()).rev() {
        if let Some((sh, sd, cnt)) = main_t.lookup(fnv1a_code_hash(nucleus, &codes[level])) {
            if cnt >= 1 {
                pool_hit = Some(HoseLookupHit {
                    shift_ppm: sh,
                    sd_raw_ppm: sd,
                    count: cnt,
                    level,
                    solvent: None,
                });
                break;
            }
        }
    }
    let mut solv_hit: Option<HoseLookupHit> = None;
    if let (Some(st), Some(sv)) = (solv_t, canon_solv) {
        for level in (0..codes.len()).rev() {
            let sh_key = format!("{sv}|{}", codes[level]);
            if let Some((s_sh, s_sd, s_cnt)) = st.lookup(fnv1a_code_hash(nucleus, &sh_key)) {
                if s_cnt >= 1 {
                    solv_hit = Some(HoseLookupHit {
                        shift_ppm: s_sh,
                        sd_raw_ppm: s_sd,
                        count: s_cnt,
                        level,
                        solvent: Some(sv.to_string()),
                    });
                    break;
                }
            }
        }
    }
    if for_fusion {
        let min_lv = 4usize;
        if let Some(s) = solv_hit {
            let use_solv = match nucleus {
                NmrNucleus::C13 => s.level >= min_lv && s.count >= 3,
                NmrNucleus::H1 => {
                    s.level >= min_lv
                        && (s.count >= 2 || pool_hit.as_ref().is_none_or(|p| p.count < 2))
                }
            };
            if use_solv {
                return Some(s);
            }
        }
        return pool_hit;
    }
    if let Some(s) = solv_hit {
        let use_solv = match nucleus {
            NmrNucleus::C13 => {
                s.count >= 3
                    && (s.level >= 4 || pool_hit.as_ref().is_none_or(|p| s.level >= p.level))
            }
            NmrNucleus::H1 => {
                (s.count >= 2 || pool_hit.as_ref().is_none_or(|p| p.count < 2))
                    && (s.level >= 4 || pool_hit.as_ref().is_none_or(|p| s.level >= p.level))
            }
        };
        if use_solv || pool_hit.is_none() {
            return Some(s);
        }
    }
    pool_hit
}

fn empirical_bayes_hose_var(nucleus: NmrNucleus, level: usize, sd_raw: f64, count: usize) -> f64 {
    let nu0 = 2.0;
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
    let n = count.max(1) as f64;
    let df = n - 1.0;
    let sd_clean = if sd_raw.is_finite() && (0.0..=100.0).contains(&sd_raw) {
        sd_raw
    } else {
        sigma_prior
    };
    let post_var = (df * sd_clean * sd_clean + nu0 * sigma_prior * sigma_prior) / (df + nu0);
    post_var * (1.0 + 1.0 / n) + sigma_floor * sigma_floor
}

fn fuse_gnn_and_hose(
    mu_gnn: f64,
    sd_gnn: f64,
    mu_hose: f64,
    var_hose_eff: f64,
    gnn_sd_scale: f64,
    disagree_scale: f64,
    s_hose_hit: f64,
) -> (f64, f64) {
    let sd_g = (sd_gnn * gnn_sd_scale).clamp(1e-4, 100.0);
    let inv_g = 1.0 / (sd_g * sd_g);
    let inv_h = 1.0 / var_hose_eff.clamp(1e-6, 1e4);
    let inv_sum = inv_g + inv_h;
    let w_g = inv_g / inv_sum;
    let w_h = inv_h / inv_sum;
    let mu = w_g * mu_gnn + w_h * mu_hose;
    let diff = mu_gnn - mu_hose;
    let var = (1.0 / inv_sum) + disagree_scale * w_g * w_h * diff * diff;
    (mu, var.max(1e-8).sqrt() * s_hose_hit)
}

fn is_valid_gnn_atom_pred(nucleus: NmrNucleus, mu_ppm: f64, sd_ppm: f64) -> bool {
    let (mu_lo, mu_hi, sd_hi) = match nucleus {
        NmrNucleus::C13 => (-100.0, 300.0, 100.0),
        NmrNucleus::H1 => (-20.0, 25.0, 20.0),
    };
    mu_ppm.is_finite()
        && sd_ppm.is_finite()
        && (mu_lo..=mu_hi).contains(&mu_ppm)
        && sd_ppm > 0.0
        && sd_ppm <= sd_hi
}

fn sanitize_shift_and_sd(nucleus: NmrNucleus, shift_ppm: f64, sd_ppm: f64) -> (f64, f64) {
    let (sh_lo, sh_hi, sh_def, sd_lo, sd_hi, sd_def) = match nucleus {
        NmrNucleus::C13 => (-100.0, 300.0, 50.0, 0.10, 25.0, 4.0),
        NmrNucleus::H1 => (-20.0, 25.0, 3.0, 0.02, 5.0, 0.40),
    };
    let clean_shift = if shift_ppm.is_finite() {
        shift_ppm.clamp(sh_lo, sh_hi)
    } else {
        sh_def
    };
    let clean_sd = if sd_ppm.is_finite() && sd_ppm > 0.0 {
        sd_ppm.clamp(sd_lo, sd_hi)
    } else {
        sd_def
    };
    (clean_shift, clean_sd)
}

fn is_isolated_halide_acid(env: &TopologicalEnv, idx: usize) -> bool {
    env.edges[idx].is_empty() && matches!(env.atoms[idx].el.as_str(), "F" | "Cl" | "Br" | "I")
}

type InDomainComponent = (Vec<usize>, Vec<usize>);
type AtomShiftMetaMap = HashMap<usize, (f64, f64, bool)>;

fn partition_in_domain_components(mol: &AnalytMol) -> (Vec<InDomainComponent>, bool) {
    let n = mol.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.a < n && b.b < n {
            adj[b.a].push((b.b, bi));
            adj[b.b].push((b.a, bi));
        }
    }

    let mut visited = vec![false; n];
    let mut in_domain_comps: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    let mut all_comps_in_domain = true;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut comp_atoms = Vec::new();
        let mut comp_bond_set = BTreeSet::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp_atoms.push(u);
            for &(v, bi) in &adj[u] {
                comp_bond_set.insert(bi);
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        let has_heavy = comp_atoms.iter().any(|&idx| {
            !(mol.atoms[idx].element == "H" && mol.atoms[idx].isotope.unwrap_or(1) == 1)
        });
        let valid_elements = comp_atoms.iter().all(|&idx| {
            let a = &mol.atoms[idx];
            (a.element == "H" && a.isotope.unwrap_or(1) == 1) || is_gnn_organic_element(&a.element)
        });
        let fits_limits =
            comp_atoms.len() <= nmr_gnn::MAX_ATOMS && comp_bond_set.len() <= nmr_gnn::MAX_BONDS;
        if has_heavy && valid_elements && fits_limits {
            in_domain_comps.push((comp_atoms, comp_bond_set.into_iter().collect()));
        } else {
            all_comps_in_domain = false;
        }
    }
    (in_domain_comps, all_comps_in_domain)
}

fn extract_in_domain_submol(
    mol: &AnalytMol,
    comp_atoms: &[usize],
    comp_bonds: &[usize],
) -> AnalytMol {
    let n = mol.atoms.len();
    let mut orig_to_sub = vec![None; n];
    for (sub_i, &orig_i) in comp_atoms.iter().enumerate() {
        orig_to_sub[orig_i] = Some(sub_i);
    }
    let mut sub_mol = AnalytMol::new();
    for &orig_i in comp_atoms {
        let mut atom = mol.atoms[orig_i].clone();
        if !atom.smiles_neighbor_order.is_empty() {
            atom.smiles_neighbor_order = atom
                .smiles_neighbor_order
                .iter()
                .map(|&nb| {
                    if nb == crate::octet_analyt::SMILES_BRACKET_H_SENTINEL {
                        crate::octet_analyt::SMILES_BRACKET_H_SENTINEL
                    } else if nb < n {
                        orig_to_sub[nb].unwrap_or(usize::MAX - 1)
                    } else {
                        usize::MAX - 1
                    }
                })
                .collect();
        }
        sub_mol.atoms.push(atom);
    }
    for &bi in comp_bonds {
        let b = &mol.bonds[bi];
        if let (Some(sa), Some(sb)) = (orig_to_sub[b.a], orig_to_sub[b.b]) {
            let mut nb = b.clone();
            nb.a = sa;
            nb.b = sb;
            sub_mol.bonds.push(nb);
        }
    }
    sub_mol
}

fn record_gnn_preds(
    nucleus: NmrNucleus,
    preds: Vec<nmr_gnn::AtomShiftPrediction>,
    is_novel: bool,
    comp_atoms: Option<&[usize]>,
    out: &mut HashMap<usize, (f64, f64, bool)>,
) -> Result<(), String> {
    for p in preds {
        if !is_valid_gnn_atom_pred(nucleus, p.mu_ppm, p.sd_ppm) {
            return Err(format!(
                "Out-of-bounds GNN {} prediction at atom {}: mu={}, sd={}",
                nucleus.as_str(),
                p.mol_atom_idx,
                p.mu_ppm,
                p.sd_ppm
            ));
        }
        let orig_idx = match comp_atoms {
            Some(atoms) => atoms.get(p.mol_atom_idx).copied(),
            None => Some(p.mol_atom_idx),
        };
        if let Some(idx) = orig_idx {
            out.insert(idx, (p.mu_ppm, p.sd_ppm, is_novel));
        }
    }
    Ok(())
}

fn predict_gnn_in_domain_atoms(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    gnn: &NmrGnnEnsemble,
    train_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<HashMap<usize, (f64, f64, bool)>, String> {
    if !gnn.weights_trained {
        return Err(NmrGnnError::UntrainedWeights.to_string());
    }
    let mut out = HashMap::new();
    if mol.atoms.is_empty() {
        return Ok(out);
    }

    let (in_domain_comps, all_comps_in_domain) = partition_in_domain_components(mol);
    if in_domain_comps.is_empty() {
        return Ok(out);
    }

    let is_c13 = nucleus == NmrNucleus::C13;
    let run_on_mol =
        |target: &AnalytMol| -> Result<(Vec<nmr_gnn::AtomShiftPrediction>, bool), String> {
            let (preds, scaf_hash) = gnn
                .predict_with_scaffold_hash(target, solvent, is_c13, false)
                .map_err(|e| e.to_string())?;
            let is_novel = train_scaffolds.is_some_and(|tbl| tbl.is_novel_hash(scaf_hash));
            Ok((preds, is_novel))
        };

    if all_comps_in_domain
        && mol.atoms.len() <= nmr_gnn::MAX_ATOMS
        && mol.bonds.len() <= nmr_gnn::MAX_BONDS
    {
        let (preds, is_novel) = run_on_mol(mol)?;
        record_gnn_preds(nucleus, preds, is_novel, None, &mut out)?;
        return Ok(out);
    }

    for (comp_atoms, comp_bonds) in in_domain_comps {
        let sub_mol = extract_in_domain_submol(mol, &comp_atoms, &comp_bonds);
        let (preds, is_novel) = run_on_mol(&sub_mol)?;
        record_gnn_preds(nucleus, preds, is_novel, Some(&comp_atoms), &mut out)?;
    }
    Ok(out)
}

fn predict_gnn_both_in_domain_atoms(
    mol: &AnalytMol,
    solvent: Option<&str>,
    gnn: &NmrGnnEnsemble,
    train_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<(AtomShiftMetaMap, AtomShiftMetaMap), String> {
    if !gnn.weights_trained {
        return Err(NmrGnnError::UntrainedWeights.to_string());
    }
    let mut out_c13 = HashMap::new();
    let mut out_h1 = HashMap::new();
    if mol.atoms.is_empty() {
        return Ok((out_c13, out_h1));
    }

    let (in_domain_comps, all_comps_in_domain) = partition_in_domain_components(mol);
    if in_domain_comps.is_empty() {
        return Ok((out_c13, out_h1));
    }

    let run_both_on_mol = |target: &AnalytMol| -> Result<
        (
            Vec<nmr_gnn::AtomShiftPrediction>,
            Vec<nmr_gnn::AtomShiftPrediction>,
            bool,
        ),
        String,
    > {
        let (c_preds, h_preds, scaf_hash) = gnn
            .predict_both_with_scaffold_hash(target, solvent, false)
            .map_err(|e| e.to_string())?;
        let is_novel = train_scaffolds.is_some_and(|tbl| tbl.is_novel_hash(scaf_hash));
        Ok((c_preds, h_preds, is_novel))
    };

    if all_comps_in_domain
        && mol.atoms.len() <= nmr_gnn::MAX_ATOMS
        && mol.bonds.len() <= nmr_gnn::MAX_BONDS
    {
        let (c_preds, h_preds, is_novel) = run_both_on_mol(mol)?;
        record_gnn_preds(NmrNucleus::C13, c_preds, is_novel, None, &mut out_c13)?;
        record_gnn_preds(NmrNucleus::H1, h_preds, is_novel, None, &mut out_h1)?;
        return Ok((out_c13, out_h1));
    }

    for (comp_atoms, comp_bonds) in in_domain_comps {
        let sub_mol = extract_in_domain_submol(mol, &comp_atoms, &comp_bonds);
        let (c_preds, h_preds, is_novel) = run_both_on_mol(&sub_mol)?;
        record_gnn_preds(
            NmrNucleus::C13,
            c_preds,
            is_novel,
            Some(&comp_atoms),
            &mut out_c13,
        )?;
        record_gnn_preds(
            NmrNucleus::H1,
            h_preds,
            is_novel,
            Some(&comp_atoms),
            &mut out_h1,
        )?;
    }
    Ok((out_c13, out_h1))
}

fn cmp_signals_canonical(a: &NmrSignal, b: &NmrSignal) -> std::cmp::Ordering {
    b.shift_ppm
        .total_cmp(&a.shift_ppm)
        .then_with(|| a.hose_code.cmp(&b.hose_code))
        .then_with(|| a.group_label.cmp(&b.group_label))
        .then_with(|| b.nuclei.cmp(&a.nuclei))
        .then_with(|| a.sd_ppm.total_cmp(&b.sd_ppm))
}

fn sort_couplings_canonical(couplings: &mut [SpinCoupling]) {
    couplings.sort_by(|a, b| {
        b.j_hz
            .total_cmp(&a.j_hz)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.kind.cmp(&b.kind))
    });
}

/// Predict 1D ¹H or ¹³C NMR shifts, equivalence groups, J-couplings, and multiplet splitting trees.
///
/// Uses the default [`NmrPredictorMode::Ensemble`] (Bayesian inverse-variance fusion of the embedded
/// GINE ensemble and HOSE lookup tables, falling back cleanly to empirical additivity on out-of-domain
/// or metal-containing components). If `custom_tables` is provided, it overrides the embedded HOSE
/// tables.
pub fn predict_nmr(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    custom_tables: Option<&OnmrTables>,
) -> NmrPrediction {
    predict_nmr_with_options(
        mol,
        nucleus,
        solvent,
        &NmrPredictOptions {
            mode: NmrPredictorMode::Ensemble,
            custom_hose: custom_tables,
            custom_gnn: None,
        },
    )
}

/// Fallible 1D ¹H or ¹³C NMR prediction returning explicit validation/inference errors instead of
/// silently swallowing malformed weights or tables.
pub fn try_predict_nmr(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    custom_tables: Option<&OnmrTables>,
) -> Result<NmrPrediction, String> {
    try_predict_nmr_with_options(
        mol,
        nucleus,
        solvent,
        &NmrPredictOptions {
            mode: NmrPredictorMode::Ensemble,
            custom_hose: custom_tables,
            custom_gnn: None,
        },
    )
}

/// Predict 1D ¹H or ¹³C NMR shifts with explicit predictor mode and optional custom HOSE / GNN overrides.
///
/// Fails closed (panics) if embedded artifacts or caller-supplied custom GNN/HOSE assets fail validation
/// or produce out-of-bounds predictions. Call [`try_predict_nmr_with_options`] to handle errors explicitly.
pub fn predict_nmr_with_options(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
) -> NmrPrediction {
    try_predict_nmr_with_options(mol, nucleus, solvent, opts)
        .unwrap_or_else(|e| panic!("NMR prediction failed closed: {e}"))
}

/// Predict 1D ¹H or ¹³C NMR shifts with explicit predictor mode, custom HOSE / GNN, and custom scaffold table overrides.
pub fn predict_nmr_with_options_and_scaffolds(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> NmrPrediction {
    try_predict_nmr_with_options_and_scaffolds(mol, nucleus, solvent, opts, custom_scaffolds)
        .unwrap_or_else(|e| panic!("NMR prediction failed closed: {e}"))
}

/// Fallible 1D ¹H or ¹³C NMR prediction with explicit predictor mode and optional custom HOSE / GNN overrides.
pub fn try_predict_nmr_with_options(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
) -> Result<NmrPrediction, String> {
    try_predict_nmr_with_options_and_scaffolds(mol, nucleus, solvent, opts, None)
}

struct ResolvedPredictContext<'a> {
    solvent_clean: Option<&'a str>,
    solv_display: String,
    hose_tables: Option<&'a OnmrTables>,
    gnn_opt: Option<&'a NmrGnnEnsemble>,
    canon_solv: Option<&'static str>,
    gnn_cal: Option<&'a nmr_gnn::UncertaintyCalibrationV1>,
    scaffolds: Option<&'a TrainScaffoldTable>,
}

fn resolve_predict_context<'a>(
    solvent: Option<&'a str>,
    opts: &NmrPredictOptions<'a>,
    custom_scaffolds: Option<&'a TrainScaffoldTable>,
) -> Result<ResolvedPredictContext<'a>, String> {
    let solvent_clean = solvent.map(str::trim).filter(|s| !s.is_empty());
    let solv_display = solvent_clean.unwrap_or("unreported").to_string();

    let hose_tables = match opts.mode {
        NmrPredictorMode::Ensemble | NmrPredictorMode::HoseOnly => match opts.custom_hose {
            Some(t) => {
                t.validate()?;
                Some(t)
            }
            None => Some(try_embedded_hose_tables()?),
        },
        NmrPredictorMode::GnnOnly | NmrPredictorMode::Additivity => {
            if let Some(t) = opts.custom_hose {
                t.validate()?;
            }
            None
        }
    };
    let gnn_opt = match opts.mode {
        NmrPredictorMode::Ensemble | NmrPredictorMode::GnnOnly => Some(match opts.custom_gnn {
            Some(g) => g,
            None => embedded_gnn_ensemble().map_err(|e| e.to_string())?,
        }),
        NmrPredictorMode::HoseOnly | NmrPredictorMode::Additivity => None,
    };
    // Gate the H2O/D2O -> s6 index change on a loaded v0.19.3+ GNN bundle (`uses_solvent_physics() == true`).
    // When no GNN is loaded (HoseOnly / Additivity) or a v0.19.2 GNN is loaded, keep legacy index 3
    // so shipped ONMR v2 HOSE solvent tables and v0.19.2 GNN weights both see legacy D2O for "90% H2O/10% D2O".
    let use_v0193_h2o_idx = gnn_opt.is_some_and(|g| g.uses_solvent_physics());
    let solv_idx = nmr_gnn::solvent_to_index_for_model(solvent_clean, use_v0193_h2o_idx);
    let canon_solv = (solv_idx < 6).then(|| nmr_gnn::solvent_name_from_index(solv_idx));

    let (gnn_cal, scaffolds) = match gnn_opt {
        Some(gnn) => {
            let cal = gnn.metadata.uncertainty_calibration.as_ref();
            if let Some(c) = cal {
                c.validate().map_err(|e| e.to_string())?;
            }
            let scafs = if cal.is_some() {
                match custom_scaffolds {
                    Some(s) => Some(s),
                    None => Some(try_embedded_train_scaffolds()?),
                }
            } else {
                None
            };
            (cal, scafs)
        }
        None => (None, None),
    };

    Ok(ResolvedPredictContext {
        solvent_clean,
        solv_display,
        hose_tables,
        gnn_opt,
        canon_solv,
        gnn_cal,
        scaffolds,
    })
}

fn synthesize_prediction_for_nucleus(
    mol: &AnalytMol,
    env: &TopologicalEnv,
    nucleus: NmrNucleus,
    ctx: &ResolvedPredictContext<'_>,
    opts: &NmrPredictOptions<'_>,
    gnn_preds: &HashMap<usize, (f64, f64, bool)>,
) -> NmrPrediction {
    let gone = nucleus == NmrNucleus::H1 && ctx.solvent_clean.is_some_and(is_exchanging_solvent);
    let is_labile = |i: usize| matches!(env.atoms[i].el.as_str(), "O" | "N" | "S");

    let centers: Vec<usize> = (0..env.atoms.len())
        .filter(|&i| match nucleus {
            NmrNucleus::C13 => env.atoms[i].el == "C",
            NmrNucleus::H1 => {
                env.atoms[i].h > 0 && !is_isolated_halide_acid(env, i) && !(gone && is_labile(i))
            }
        })
        .collect();

    let mut done_classes: HashSet<usize> = HashSet::new();
    let mut signals: Vec<NmrSignal> = Vec::new();

    for &c in &centers {
        let cls = env.symmetry_class[c];
        if !done_classes.insert(cls) {
            continue;
        }

        let members: Vec<usize> = centers
            .iter()
            .copied()
            .filter(|&i| env.symmetry_class[i] == cls)
            .collect();

        let codes = all_hose_codes(env, c);
        let full_hose = codes.last().cloned().unwrap_or_default();

        let additivity_fallback = || match nucleus {
            NmrNucleus::C13 => {
                let (sh, sd, lv) = predict_c13_additivity(env, c);
                (sh, sd, lv, None, ShiftSource::Additivity)
            }
            NmrNucleus::H1 => {
                let (sh, sd, lv) = predict_h1_additivity(mol, env, c, ctx.solvent_clean);
                (sh, sd, lv, None, ShiftSource::Additivity)
            }
        };

        let mut member_gnn: Option<Vec<(f64, f64, bool)>> = if matches!(
            opts.mode,
            NmrPredictorMode::Ensemble | NmrPredictorMode::GnnOnly
        ) && !gnn_preds.is_empty()
        {
            members
                .iter()
                .map(|&m| gnn_preds.get(&env.from_mol[m]).copied())
                .collect()
        } else {
            None
        };
        if let Some(preds) = member_gnn.as_mut() {
            preds.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
        }

        let is_xh = env.atoms[c].el != "C";
        let (gnn_sd_scale, disagree_scale, s_hose_hit, s_novel_mult) = match ctx.gnn_cal {
            Some(cal) => match nucleus {
                NmrNucleus::C13 => (
                    cal.c13_gnn_sd_scale,
                    cal.c13_disagree_scale,
                    cal.c13_s_hose_hit,
                    cal.c13_s_novel,
                ),
                NmrNucleus::H1 => (
                    cal.h1_gnn_sd_scale,
                    cal.h1_disagree_scale,
                    cal.h1_s_hose_hit,
                    if is_xh {
                        cal.h1_xh_s_novel
                    } else {
                        cal.h1_ch_s_novel
                    },
                ),
            },
            None => (
                match nucleus {
                    NmrNucleus::C13 => 0.85,
                    NmrNucleus::H1 => 1.0,
                },
                1.0,
                1.0,
                1.0,
            ),
        };

        let (raw_shift_ppm, raw_sd_ppm, sphere_level, matched_solv, source) = match opts.mode {
            NmrPredictorMode::Additivity => additivity_fallback(),
            NmrPredictorMode::HoseOnly => {
                if let Some(hit) = ctx
                    .hose_tables
                    .and_then(|t| lookup_hose_table(t, nucleus, &codes, ctx.canon_solv, false))
                {
                    let sd_eb =
                        empirical_bayes_hose_var(nucleus, hit.level, hit.sd_raw_ppm, hit.count)
                            .sqrt();
                    (
                        hit.shift_ppm,
                        sd_eb,
                        hit.level,
                        hit.solvent,
                        ShiftSource::Hose,
                    )
                } else {
                    additivity_fallback()
                }
            }
            NmrPredictorMode::GnnOnly => {
                if let Some(preds) = member_gnn {
                    let k = preds.len() as f64;
                    let mu_avg = preds.iter().map(|p| p.0).sum::<f64>() / k;
                    let sd_avg = preds
                        .iter()
                        .map(|p| {
                            let base_sd = if ctx.gnn_cal.is_some() {
                                (p.1 * gnn_sd_scale).clamp(1e-4, 100.0)
                            } else {
                                p.1.max(1e-3)
                            };
                            if p.2 {
                                base_sd * s_novel_mult
                            } else {
                                base_sd
                            }
                        })
                        .sum::<f64>()
                        / k;
                    (mu_avg, sd_avg, 0, None, ShiftSource::Gnn)
                } else {
                    additivity_fallback()
                }
            }
            NmrPredictorMode::Ensemble => {
                if let Some(preds) = member_gnn {
                    let hose_hit = ctx
                        .hose_tables
                        .and_then(|t| lookup_hose_table(t, nucleus, &codes, ctx.canon_solv, true))
                        .filter(|hit| {
                            hit.level >= 4
                                && hit.count >= 2
                                && (nucleus != NmrNucleus::H1
                                    || !is_xh
                                    || (ctx.canon_solv.is_some() && hit.solvent.is_some()))
                        });
                    if let Some(hit) = hose_hit {
                        let var_h =
                            empirical_bayes_hose_var(nucleus, hit.level, hit.sd_raw_ppm, hit.count);
                        let mut mu_sum = 0.0;
                        let mut sd_sum = 0.0;
                        for (mu_g, sd_g, is_novel) in &preds {
                            let (mu_f, sd_f) = fuse_gnn_and_hose(
                                *mu_g,
                                *sd_g,
                                hit.shift_ppm,
                                var_h,
                                gnn_sd_scale,
                                disagree_scale,
                                s_hose_hit,
                            );
                            mu_sum += mu_f;
                            sd_sum += if *is_novel { sd_f * s_novel_mult } else { sd_f };
                        }
                        let k = preds.len() as f64;
                        (
                            mu_sum / k,
                            sd_sum / k,
                            hit.level,
                            hit.solvent,
                            ShiftSource::Ensemble,
                        )
                    } else {
                        let k = preds.len() as f64;
                        let mu_avg = preds.iter().map(|p| p.0).sum::<f64>() / k;
                        let sd_avg = preds
                            .iter()
                            .map(|p| {
                                let base_sd = if ctx.gnn_cal.is_some() {
                                    (p.1 * gnn_sd_scale).clamp(1e-4, 100.0)
                                } else {
                                    p.1.max(1e-3)
                                };
                                if p.2 {
                                    base_sd * s_novel_mult
                                } else {
                                    base_sd
                                }
                            })
                            .sum::<f64>()
                            / k;
                        (mu_avg, sd_avg, 0, None, ShiftSource::Gnn)
                    }
                } else if let Some(hit) = ctx
                    .hose_tables
                    .and_then(|t| lookup_hose_table(t, nucleus, &codes, ctx.canon_solv, false))
                {
                    let sd_eb =
                        empirical_bayes_hose_var(nucleus, hit.level, hit.sd_raw_ppm, hit.count)
                            .sqrt();
                    (
                        hit.shift_ppm,
                        sd_eb,
                        hit.level,
                        hit.solvent,
                        ShiftSource::Hose,
                    )
                } else {
                    additivity_fallback()
                }
            }
        };
        let (shift_ppm, sd_ppm) = sanitize_shift_and_sd(nucleus, raw_shift_ppm, raw_sd_ppm);

        let nuclei: usize = match nucleus {
            NmrNucleus::C13 => members.len(),
            NmrNucleus::H1 => members.iter().map(|&i| env.atoms[i].h as usize).sum(),
        };

        let mut couplings: Vec<SpinCoupling> = Vec::new();
        let broad = nucleus == NmrNucleus::H1 && is_labile(c);

        if nucleus == NmrNucleus::H1 && !broad {
            let mut raw_couplings: Vec<(f64, usize, usize, &'static str, usize)> = Vec::new();
            // 3J vicinal couplings across bonds to non-equivalent CHx neighbors
            for e in &env.edges[c] {
                let nb = e.to;
                if env.atoms[nb].h > 0 && !is_labile(nb) && env.symmetry_class[nb] != cls {
                    let (j, kind) = estimate_vicinal_j(mol, env, c, nb);
                    raw_couplings.push((
                        j,
                        env.atoms[nb].h as usize,
                        env.symmetry_class[nb],
                        kind,
                        nb,
                    ));
                }
            }

            // 4J meta-aromatic couplings (~2.0 Hz) on aromatic rings to non-equivalent ring CH
            if env.aromatic[c] {
                let mut meta_set: BTreeSet<usize> = BTreeSet::new();
                for e in &env.edges[c] {
                    if e.bond_sym == "*" {
                        for f in &env.edges[e.to] {
                            if f.bond_sym == "*"
                                && f.to != c
                                && env.edges[c].iter().all(|x| x.to != f.to)
                            {
                                meta_set.insert(f.to);
                            }
                        }
                    }
                }
                for m in meta_set {
                    if env.atoms[m].h > 0 && !is_labile(m) && env.symmetry_class[m] != cls {
                        raw_couplings.push((
                            2.0,
                            env.atoms[m].h as usize,
                            env.symmetry_class[m],
                            "4J_meta",
                            m,
                        ));
                    }
                }
            }

            raw_couplings.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.3.cmp(b.3))
                    .then_with(|| a.2.cmp(&b.2))
            });

            for (j, n_h, _, kind, to_heavy) in raw_couplings {
                let orig_to = env.from_mol[to_heavy];
                if let Some(same) = couplings.iter_mut().find(|x| (x.j_hz - j).abs() < 0.6) {
                    same.count += n_h;
                    if !same.coupled_atoms.contains(&orig_to) {
                        same.coupled_atoms.push(orig_to);
                    }
                } else {
                    couplings.push(SpinCoupling {
                        j_hz: j,
                        count: n_h,
                        coupled_atoms: vec![orig_to],
                        kind: kind.to_string(),
                    });
                }
            }
        }

        sort_couplings_canonical(&mut couplings);

        let multiplet_lines = if broad || couplings.is_empty() {
            vec![MultipletLine {
                offset_hz: 0.0,
                intensity: nuclei as f64,
            }]
        } else {
            compute_multiplet_lines(&couplings, nuclei)
        };

        let h_on_c = env.atoms[c].h;
        let h_suffix = if h_on_c == 0 {
            String::new()
        } else if h_on_c == 1 {
            "H".to_string()
        } else {
            format!("H{h_on_c}")
        };
        let mult_prefix = if members.len() > 1 {
            format!("{} × ", members.len())
        } else {
            String::new()
        };
        let group_label = format!("{mult_prefix}{}{h_suffix}", env.atoms[c].el);

        let hash_val = fnv1a_code_hash(nucleus, &full_hose);
        let hose_hash = to_base36(hash_val);

        signals.push(NmrSignal {
            atoms: members.iter().map(|&i| env.from_mol[i]).collect(),
            shift_ppm: (shift_ppm * 100.0).round() / 100.0,
            nuclei,
            couplings,
            multiplet_lines,
            broad,
            sd_ppm,
            sphere_level,
            group_label,
            hose_hash,
            hose_code: full_hose,
            solvent: matched_solv,
            source,
        });
    }

    signals.sort_by(cmp_signals_canonical);

    NmrPrediction {
        nucleus,
        signals,
        solvent: ctx.solv_display.clone(),
    }
}

/// Fallible 1D ¹H or ¹³C NMR prediction with optional custom training scaffold table override (for tests).
///
/// Solvent conditioning uses missing-flagged bulk solvent descriptors (`solvent_missing`, dielectric
/// constant `eps_r`, and Kamlet-Taft/Abraham `alpha`, `beta`, `pi*`; Abraham 1993,
/// Kamlet-Abboud-Abraham-Taft 1983, Reichardt 4th ed.) zeroed whenever solvent metadata are absent
/// or unmapped. Sample concentration, temperature, and trace water/acid are unmodelled.
pub fn try_predict_nmr_with_options_and_scaffolds(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<NmrPrediction, String> {
    let ctx = resolve_predict_context(solvent, opts, custom_scaffolds)?;
    let env = perceive_topological_env(mol);
    let gnn_preds = match ctx.gnn_opt {
        Some(gnn) => {
            predict_gnn_in_domain_atoms(mol, nucleus, ctx.solvent_clean, gnn, ctx.scaffolds)?
        }
        None => HashMap::new(),
    };
    Ok(synthesize_prediction_for_nucleus(
        mol, &env, nucleus, &ctx, opts, &gnn_preds,
    ))
}

/// Fallible joint `(13C, 1H)` 1D NMR prediction sharing topology perception and (for shared
/// dual-head V2 GNN bundles) a single GNN trunk pass across both nuclei.
pub fn try_predict_nmr_both_with_options_and_scaffolds(
    mol: &AnalytMol,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> Result<(NmrPrediction, NmrPrediction), String> {
    let ctx = resolve_predict_context(solvent, opts, custom_scaffolds)?;
    let env = perceive_topological_env(mol);
    let (c13_gnn_preds, h1_gnn_preds) = match ctx.gnn_opt {
        Some(gnn) => predict_gnn_both_in_domain_atoms(mol, ctx.solvent_clean, gnn, ctx.scaffolds)?,
        None => (HashMap::new(), HashMap::new()),
    };
    let c13 =
        synthesize_prediction_for_nucleus(mol, &env, NmrNucleus::C13, &ctx, opts, &c13_gnn_preds);
    let h1 =
        synthesize_prediction_for_nucleus(mol, &env, NmrNucleus::H1, &ctx, opts, &h1_gnn_preds);
    Ok((c13, h1))
}

/// Predict BOTH `13C` and `1H` 1D NMR spectra using one shared GNN trunk pass when supported,
/// panicking fail-closed if assets or inference fail validation.
pub fn predict_nmr_both_with_options_and_scaffolds(
    mol: &AnalytMol,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
) -> (NmrPrediction, NmrPrediction) {
    try_predict_nmr_both_with_options_and_scaffolds(mol, solvent, opts, custom_scaffolds)
        .unwrap_or_else(|e| panic!("NMR dual-nucleus prediction failed closed: {e}"))
}

fn to_base36(mut v: u32) -> String {
    if v == 0 {
        return "0".to_string();
    }
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = Vec::new();
    while v > 0 {
        buf.push(DIGITS[(v % 36) as usize] as char);
        v /= 36;
    }
    buf.iter().rev().collect()
}

/// Chemist's multiplicity label (`s`, `d`, `t`, `q`, `quint`, `sext`, `sept`, `dd`, `dt`, `td`, `ddd`, `m`, `br s`),
/// matching `multiplicity` in `nmr.ts`.
pub fn multiplicity_string(s: &NmrSignal) -> String {
    if s.broad {
        return "br s".to_string();
    }
    const NAMES: [&str; 7] = ["s", "d", "t", "q", "quint", "sext", "sept"];
    let mut c = s.couplings.clone();
    sort_couplings_canonical(&mut c);
    if c.len() <= 1 {
        let n = c.first().map(|x| x.count).unwrap_or(0);
        return if n > 6 {
            "m".to_string()
        } else {
            NAMES[n].to_string()
        };
    }
    if c.len() > 3 || c.iter().any(|x| x.count > 3) {
        "m".to_string()
    } else {
        c.iter()
            .map(|x| NAMES[x.count])
            .collect::<Vec<_>>()
            .join("")
    }
}

/// Confidence quality rating (`good`, `medium`, `rough`).
///
/// For `Gnn` and `Ensemble` predictions, derives directly from calibrated uncertainty (`sd_ppm`),
/// whereas `Hose` predictions combine sphere depth and empirical-Bayes spread, and `Additivity`
/// fallbacks remain `rough`.
pub fn signal_quality(s: &NmrSignal, nucleus: NmrNucleus) -> ShiftQuality {
    let tight = match nucleus {
        NmrNucleus::H1 => 0.15,
        NmrNucleus::C13 => 1.5,
    };
    if !s.sd_ppm.is_finite() || s.sd_ppm <= 0.0 {
        return ShiftQuality::Rough;
    }
    match s.source {
        ShiftSource::Additivity => ShiftQuality::Rough,
        ShiftSource::Gnn | ShiftSource::Ensemble => {
            if s.sd_ppm > 2.0 * tight {
                ShiftQuality::Rough
            } else if s.sd_ppm <= tight {
                ShiftQuality::Good
            } else {
                ShiftQuality::Medium
            }
        }
        ShiftSource::Hose => {
            if s.sphere_level <= 2 || s.sd_ppm > 2.0 * tight {
                ShiftQuality::Rough
            } else if s.sphere_level >= 4 && s.sd_ppm <= tight {
                ShiftQuality::Good
            } else {
                ShiftQuality::Medium
            }
        }
    }
}

/// ACS style ¹H or ¹³C NMR characterization string (`acsText` in `nmr.ts`).
pub fn acs_report_text(p: &NmrPrediction, mhz_1h: f64, solvent: &str) -> String {
    let mut signals = p.signals.clone();
    signals.sort_by(cmp_signals_canonical);
    if p.nucleus == NmrNucleus::C13 {
        let c_mhz = (mhz_1h * 0.25145).round() as usize;
        let list = signals
            .iter()
            .map(|s| format!("{:.1}", s.shift_ppm))
            .collect::<Vec<_>>()
            .join(", ");
        return format!("¹³C NMR ({c_mhz} MHz, {solvent}) δ {list}.");
    }
    let mhz_int = mhz_1h.round() as usize;
    let items: Vec<String> = signals
        .iter()
        .map(|s| {
            let m = multiplicity_string(s);
            let j_part = if !s.couplings.is_empty() && m != "m" && !s.broad {
                let mut cs = s.couplings.clone();
                sort_couplings_canonical(&mut cs);
                let js = cs
                    .iter()
                    .map(|c| format!("{:.1}", c.j_hz))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(", J = {js} Hz")
            } else {
                String::new()
            };
            format!("{:.2} ({m}{j_part}, {}H)", s.shift_ppm, s.nuclei)
        })
        .collect();
    format!("¹H NMR ({mhz_int} MHz, {solvent}) δ {}.", items.join(", "))
}

fn format_measured_in(s: &NmrSignal) -> String {
    match s.source {
        ShiftSource::Hose | ShiftSource::Ensemble => s
            .solvent
            .clone()
            .unwrap_or_else(|| "any solvent".to_string()),
        ShiftSource::Gnn | ShiftSource::Additivity => "-".to_string(),
    }
}

/// Tab-separated details table (`detailsTable` in `nmr.ts`).
pub fn details_table_tsv(p: &NmrPrediction) -> String {
    let mut signals = p.signals.clone();
    signals.sort_by(cmp_signals_canonical);
    let mut lines: Vec<String> = Vec::with_capacity(signals.len() + 1);
    if p.nucleus == NmrNucleus::H1 {
        lines.push(
            [
                "Group",
                "δ (ppm)",
                "Multiplicity",
                "J (Hz)",
                "Integral",
                "Spheres matched",
                "Measured in",
                "Spread (ppm)",
                "Quality",
                "Source",
            ]
            .join("\t"),
        );
        for s in &signals {
            let js = s
                .couplings
                .iter()
                .map(|c| format!("{:.1}", c.j_hz))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(
                [
                    s.group_label.clone(),
                    format!("{:.2}", s.shift_ppm),
                    multiplicity_string(s),
                    js,
                    format!("{}H", s.nuclei),
                    s.sphere_level.to_string(),
                    format_measured_in(s),
                    format!("{:.2}", s.sd_ppm),
                    signal_quality(s, p.nucleus).as_str().to_string(),
                    s.source.as_str().to_string(),
                ]
                .join("\t"),
            );
        }
    } else {
        lines.push(
            [
                "Group",
                "δ (ppm)",
                "Carbons",
                "Spheres matched",
                "Measured in",
                "Spread (ppm)",
                "Quality",
                "Source",
            ]
            .join("\t"),
        );
        for s in &signals {
            lines.push(
                [
                    s.group_label.clone(),
                    format!("{:.1}", s.shift_ppm),
                    s.nuclei.to_string(),
                    s.sphere_level.to_string(),
                    format_measured_in(s),
                    format!("{:.1}", s.sd_ppm),
                    signal_quality(s, p.nucleus).as_str().to_string(),
                    s.source.as_str().to_string(),
                ]
                .join("\t"),
            );
        }
    }
    lines.join("\n")
}
