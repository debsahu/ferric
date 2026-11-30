//! Small-molecule ¹H and ¹³C NMR chemical shift, topological equivalence, J-coupling,
//! multiplet splitting tree, and ACS characterization string predictor.
//!
//! Provenance & Licence:
//! Ported/adapted from Octet-Draw by Sam Ellis (<https://github.com/SamChemMan/Octet-Draw>, Apache-2.0)
//! and published chemical shift additivity / IUPAC nomenclature rules:
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355–365 (HOSE 6-sphere topological codes).
//! - Morgan, H. L. *J. Chem. Doc.* **1965**, 5, 107–113 (extended connectivity symmetry classes).
//! - Grant, D. M.; Paul, E. G. *J. Am. Chem. Soc.* **1964**, 86, 2984–2990 (¹³C alkane additivity).
//! - Pascual, C.; Meier, J.; Simon, W. *Helv. Chim. Acta* **1966**, 49, 164–168 (vinylic ¹H additivity).
//! - Pretsch, E.; Bühlmann, P.; Badertscher, M. *Structure Determination of Organic Compounds:
//!   Tables of Spectral Data*, 4th ed., Springer, 2009 (¹H/¹³C substituent increments & J-couplings).

use crate::octet_analyt::nmr_gnn::{self, NmrGnnBundle, NmrGnnError};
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
            if hashes.windows(2).any(|w| w[0] > w[1]) {
                return Err("ONMR shift table hashes are not sorted ascending".to_string());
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
        if aromatic[b.a] && aromatic[b.b] && !bridge_set.contains(&k) {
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
            adj[i]
                .iter()
                .map(|&(to, k)| EnvEdge {
                    to,
                    bond_sym: sym(k),
                    bond_idx: k,
                })
                .collect()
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
    let mut dist: HashMap<usize, usize> = HashMap::new();
    dist.insert(center, 0);
    let head = format!("{}H{}", env.labels[center], env.atoms[center].h);
    let mut desc: HashMap<usize, String> = HashMap::new();
    desc.insert(center, head.clone());

    let mut spheres: Vec<String> = Vec::with_capacity(levels);
    let mut out: Vec<String> = Vec::with_capacity(levels);

    for level in 1..=levels {
        let mut reached: HashMap<usize, Vec<String>> = HashMap::new();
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
        let mut next: HashMap<usize, String> = HashMap::new();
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
    Sp2Aromatic,
    Sp2Carbonyl,
    SpAlkyne,
    SpNitrile,
    SpAllene,
    HaptoCp,
    HaptoArene,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubstituentKind {
    Alkyl,
    Aryl,
    Alkenyl,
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
    let mut triple_to_n = false;
    for e in &env.edges[i] {
        let b = &env.bonds[e.bond_idx];
        if b.order == 2 {
            n_double += 1;
            if matches!(env.atoms[e.to].el.as_str(), "O" | "S") && env.edges[e.to].len() == 1 {
                double_to_terminal_o_s = true;
            }
        } else if b.order == 3 {
            n_triple += 1;
            if env.atoms[e.to].el == "N" {
                triple_to_n = true;
            }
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
    } else if n_double >= 2 {
        CarbonHybrid::SpAllene
    } else if n_double == 1 {
        CarbonHybrid::Sp2Alkene
    } else {
        CarbonHybrid::Sp3
    }
}

fn is_carbonyl_carbon(env: &TopologicalEnv, idx: usize) -> bool {
    env.atoms[idx].el == "C"
        && env.edges[idx].iter().any(|e| {
            env.bonds[e.bond_idx].order == 2
                && matches!(env.atoms[e.to].el.as_str(), "O" | "S")
                && env.edges[e.to].len() == 1
        })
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

/// Aromatic substituent increments `(d_ipso, d_ortho, d_meta, d_para)` for ¹³C (base 128.5 ppm)
/// and `(h_ortho, h_meta, h_para)` for ¹H (base 7.27 ppm), from Pretsch et al. (2009).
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
                3 => ([20.1, -2.0, -0.0, -2.5], [-0.10, -0.04, -0.14]), // -CHR2 (e.g. -CH(Me)COOH ~12.5 if COOH on alpha)
                _ => ([22.4, -3.1, -0.2, -2.9], [0.02, -0.08, -0.16]),  // -CR3
            }
        }
        SubstituentKind::Aryl => ([13.1, -1.1, 0.4, -1.2], [0.30, 0.12, 0.10]),
        SubstituentKind::Alkenyl => ([9.1, -2.3, 0.2, -0.8], [0.13, 0.04, -0.05]),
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
            if env.atoms[sub].h == 2 {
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

/// Predict ¹³C chemical shift `(ppm, sd_ppm, level)` for carbon `c` using substituent additivity.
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
            let mut shift = 118.2;
            for e in &env.edges[c] {
                if env.bonds[e.bond_idx].order == 1 && env.aromatic[e.to] {
                    shift = 118.8;
                }
            }
            (shift, 2.8, 0)
        }
        CarbonHybrid::SpAlkyne => {
            let mut shift = if env.atoms[c].h >= 1 { 71.5 } else { 80.5 };
            for e in &env.edges[c] {
                if env.bonds[e.bond_idx].order == 1 {
                    match classify_substituent(env, c, e.to) {
                        SubstituentKind::Alkyl => shift += 9.5,
                        SubstituentKind::Aryl => shift += 12.0,
                        SubstituentKind::CarbonylKetoneAld
                        | SubstituentKind::CarbonylAcidEsterAmide => shift += 4.5,
                        SubstituentKind::Silyl => shift += 18.0,
                        _ => shift += 5.0,
                    }
                }
            }
            (shift, 3.0, 0)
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
                (76.0, 4.0, 0)
            }
        }
        CarbonHybrid::Sp2Carbonyl => {
            // Check hetero/aryl/alkyl neighbors on the carbonyl carbon
            let mut has_thio = false;
            let mut n_oh = 0;
            let mut n_or = 0;
            let mut n_nr2 = 0;
            let mut n_hal = 0;
            let mut n_aryl = 0;
            let mut n_alkenyl = 0;
            let mut n_alkyl = 0;
            let mut alpha_amino = false;
            let mut aryl_neighbor_in_5ring = false;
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
                    SubstituentKind::Fluoro
                    | SubstituentKind::Chloro
                    | SubstituentKind::Bromo
                    | SubstituentKind::Iodo => n_hal += 1,
                    SubstituentKind::Aryl => {
                        n_aryl += 1;
                        if find_simple_cycle_containing(env, e.to, 5, true).is_some() {
                            aryl_neighbor_in_5ring = true;
                        }
                    }
                    SubstituentKind::Alkenyl | SubstituentKind::Alkynyl => n_alkenyl += 1,
                    SubstituentKind::Alkyl => {
                        n_alkyl += 1;
                        if env.edges[e.to].iter().any(|x| {
                            x.to != c
                                && matches!(
                                    classify_substituent(env, e.to, x.to),
                                    SubstituentKind::Amino | SubstituentKind::Ammonium
                                )
                        }) {
                            alpha_amino = true;
                        }
                    }
                    _ => {}
                }
            }
            let in_6ring = find_simple_cycle_containing(env, c, 6, false).is_some();
            let mut shift = if n_or + n_oh >= 2 {
                155.0 // carbonate / carbonic acid
            } else if (n_or + n_oh == 1) && n_nr2 == 1 {
                156.5 // carbamate
            } else if n_nr2 >= 2 {
                if env.aromatic[c] || in_6ring {
                    152.0 // cyclic conjugated / xanthine / uracil C2=O urea
                } else {
                    158.5 // acyclic urea
                }
            } else if n_oh == 1 {
                if alpha_amino {
                    176.5 // alpha-amino acid COOH / COO-
                } else if n_aryl >= 1 {
                    172.0 // benzoic acid
                } else if env.atoms[c].h >= 1 {
                    166.3 // formic acid
                } else {
                    178.5 // aliphatic carboxylic acid (e.g. ibuprofen ~180.5 with branching)
                }
            } else if n_or == 1 {
                if n_aryl >= 1 {
                    166.5 // benzoate ester
                } else if env.atoms[c].h >= 1 {
                    161.0 // formate ester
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
                        168.0 // benzamide
                    }
                } else if env.atoms[c].h >= 1 {
                    162.5 // formamide (DMF = 162.5)
                } else {
                    172.5
                }
            } else if n_hal >= 1 {
                170.5 // acyl halide
            } else if env.atoms[c].h >= 1 {
                if n_aryl >= 1 {
                    192.0 // benzaldehyde
                } else if n_alkenyl >= 1 {
                    194.0
                } else {
                    201.5 // aliphatic aldehyde
                }
            } else {
                // Ketone
                if n_aryl >= 2 {
                    196.5 // benzophenone
                } else if n_aryl == 1 {
                    197.4 // acetophenone / 4-bromoacetophenone ~197.0
                } else if n_alkenyl >= 1 {
                    198.5 // enone
                } else if in_6ring {
                    211.0 // cyclohexanone C=O
                } else {
                    207.5 // dialkyl ketone
                }
            };
            // Slight branching adjustment on aliphatic acids/ketones
            if (n_oh == 1 || (n_oh == 0 && n_or == 0 && n_nr2 == 0)) && n_alkyl >= 1 && !alpha_amino
            {
                for e in &env.edges[c] {
                    if env.bonds[e.bond_idx].order == 1
                        && env.atoms[e.to].el == "C"
                        && !env.aromatic[e.to]
                    {
                        let branch = env.edges[e.to].len().saturating_sub(1);
                        if branch >= 2 {
                            shift += 2.0;
                        }
                    }
                }
            }
            let sd = if has_thio {
                shift += 25.0;
                3.5
            } else if env.aromatic[c] || in_6ring {
                3.2
            } else {
                2.5
            };
            (shift, sd, 0)
        }
        CarbonHybrid::Sp2Alkene => {
            // Pascual-Meier-Simon / Pretsch alkene 13C additivity (base 123.3 ppm)
            let mut shift = 123.3;
            let dbl = env.edges[c]
                .iter()
                .find(|e| env.bonds[e.bond_idx].order == 2)
                .map(|e| e.to);
            for e in &env.edges[c] {
                if Some(e.to) == dbl {
                    continue;
                }
                shift += match classify_substituent(env, c, e.to) {
                    SubstituentKind::Alkyl => {
                        let extra_c = env.edges[e.to]
                            .iter()
                            .filter(|x| x.to != c && env.atoms[x.to].el == "C")
                            .count();
                        10.6 + (extra_c as f64) * 4.5
                    }
                    SubstituentKind::Aryl => 12.5,
                    SubstituentKind::Alkenyl => 13.6,
                    SubstituentKind::CarbonylKetoneAld => 15.0,
                    SubstituentKind::CarbonylAcidEsterAmide => 6.0,
                    SubstituentKind::Nitrile => -15.0,
                    SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => 29.0,
                    SubstituentKind::Acyloxy => 18.0,
                    SubstituentKind::Amino => 28.0,
                    SubstituentKind::Chloro => 2.8,
                    SubstituentKind::Bromo => -8.0,
                    SubstituentKind::Iodo => -38.0,
                    SubstituentKind::Fluoro => 24.9,
                    SubstituentKind::Nitro => 22.0,
                    _ => 5.0,
                };
            }
            if let Some(other_c) = dbl {
                for e in &env.edges[other_c] {
                    if e.to == c {
                        continue;
                    }
                    shift += match classify_substituent(env, other_c, e.to) {
                        SubstituentKind::Alkyl => -7.9,
                        SubstituentKind::Aryl => -11.0,
                        SubstituentKind::Alkenyl => -7.0,
                        SubstituentKind::CarbonylKetoneAld => 13.5,
                        SubstituentKind::CarbonylAcidEsterAmide => 9.5,
                        SubstituentKind::Nitrile => 15.0,
                        SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => -38.0,
                        SubstituentKind::Acyloxy => -27.0,
                        SubstituentKind::Amino => -32.0,
                        SubstituentKind::Chloro => -6.0,
                        SubstituentKind::Bromo => -1.5,
                        SubstituentKind::Iodo => 7.0,
                        SubstituentKind::Fluoro => -34.0,
                        SubstituentKind::Nitro => -5.0,
                        _ => -2.0,
                    };
                }
            }
            (shift, 3.2, 0)
        }
        CarbonHybrid::Sp2Aromatic => predict_aromatic_c13(env, c),
        CarbonHybrid::Sp3 => predict_sp3_c13(env, c),
    }
}

fn are_adjacent_in_env(env: &TopologicalEnv, a: usize, b: usize) -> bool {
    env.edges[a].iter().any(|e| e.to == b)
}

fn find_simple_cycle_containing(
    env: &TopologicalEnv,
    c: usize,
    target_len: usize,
    aromatic_no_carbonyl: bool,
) -> Option<Vec<usize>> {
    if aromatic_no_carbonyl && (!env.aromatic[c] || is_carbonyl_carbon(env, c)) {
        return None;
    }
    let mut path = vec![c];
    fn dfs(
        env: &TopologicalEnv,
        start: usize,
        cur: usize,
        target_len: usize,
        aromatic_no_carbonyl: bool,
        path: &mut Vec<usize>,
    ) -> bool {
        if path.len() == target_len {
            let closes = env.edges[cur].iter().any(|e| {
                e.to == start
                    && (!aromatic_no_carbonyl || e.bond_sym == "*")
                    && e.bond_sym != "~"
                    && e.bond_sym != "^"
            });
            if !closes {
                return false;
            }
            // Chordless check for cycles >= 4
            if target_len >= 4 {
                for i in 0..target_len {
                    for j in (i + 2)..target_len {
                        if i == 0 && j == target_len - 1 {
                            continue;
                        }
                        if are_adjacent_in_env(env, path[i], path[j]) {
                            return false;
                        }
                    }
                }
            }
            return true;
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
                if dfs(env, start, e.to, target_len, aromatic_no_carbonyl, path) {
                    return true;
                }
                path.pop();
            }
        }
        false
    }
    if dfs(env, c, c, target_len, aromatic_no_carbonyl, &mut path) {
        Some(path)
    } else {
        None
    }
}

fn find_aromatic_6ring_containing(env: &TopologicalEnv, c: usize) -> Option<Vec<usize>> {
    find_simple_cycle_containing(env, c, 6, true)
}

fn find_aromatic_5ring_containing(env: &TopologicalEnv, c: usize) -> Option<Vec<usize>> {
    find_simple_cycle_containing(env, c, 5, true)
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
    let mut seen_sets: Vec<BTreeSet<usize>> = Vec::new();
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
                seen_sets: &mut Vec<BTreeSet<usize>>,
            ) {
                if path.len() == target_len {
                    if are_adjacent_in_env(env, cur, path[0]) {
                        let exo_count = path.iter().filter(|x| !ring.contains(x)).count();
                        if exo_count >= 2 {
                            let set: BTreeSet<usize> = path.iter().copied().collect();
                            if !seen_sets.contains(&set) {
                                seen_sets.push(set);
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
    out
}

fn predict_aromatic_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    if let Some(ring6) = find_aromatic_6ring_containing(env, c) {
        let mut shift = 128.5;
        let fused_partners = find_fused_partner_rings(env, &ring6);
        let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
        for fp in &fused_partners {
            for &w in &fp.partner {
                if !ring6.contains(&w) {
                    fused_exo_atoms.insert(w);
                }
            }
        }

        // Count ring nitrogens inside `ring6`
        let mut ring6_n_positions = Vec::new();
        for (pos, &rv) in ring6.iter().enumerate() {
            let d_steps = pos.min(6 - pos);
            if env.atoms[rv].el == "N" {
                ring6_n_positions.push(pos);
                shift += match d_steps {
                    1 => 21.4,
                    2 => -4.7,
                    3 => 7.4,
                    _ => 0.0,
                };
                continue;
            }
            for e in &env.edges[rv] {
                if !ring6.contains(&e.to) && !fused_exo_atoms.contains(&e.to) {
                    let (mut inc_c, _) = benzene_substituent_increments(env, rv, e.to);
                    // Benzylic sp3 alpha-EWG attenuation (e.g. ibuprofen -CH(Me)COOH)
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
                            inc_c[0] -= 7.8;
                            inc_c[1] += 0.8;
                        }
                    }
                    shift += inc_c[d_steps];
                }
            }
        }

        // Apply ortho-fused partner ring increments (Naphthalene, Quinoline, Indole, etc.)
        for fp in &fused_partners {
            let d_u = fp.pos_u.min(6 - fp.pos_u);
            let d_v = fp.pos_v.min(6 - fp.pos_v);
            let d_min = d_u.min(d_v);
            if fp.partner.len() == 6 {
                // [6,6] fusion (Naphthalene / Quinoline / Isoquinoline)
                let partner_has_n = fp.partner.iter().any(|&w| {
                    !ring6.contains(&w) && env.atoms[w].el == "N" && !is_carbonyl_carbon(env, w)
                });
                let self_has_n = !ring6_n_positions.is_empty();
                if !self_has_n {
                    // Naphthalene-like benzenoid ring: +5.0 bridgehead, -0.6 alpha, -2.6 beta
                    shift += match d_min {
                        0 => 5.0,
                        1 => -0.6,
                        _ => -2.6,
                    };
                    if partner_has_n {
                        // Peri-like perturbation from pyridine N in fused ring (Quinoline benzene ring)
                        // partner[0] = u, partner[1] = v; partner[5] is bonded to u, partner[2] is bonded to v.
                        let n_adj_u = env.atoms[fp.partner[5]].el == "N";
                        let n_adj_v = env.atoms[fp.partner[2]].el == "N";
                        if n_adj_u || n_adj_v {
                            let (d_n_bh, d_other_bh) =
                                if n_adj_u { (d_u, d_v) } else { (d_v, d_u) };
                            shift += match (d_n_bh, d_other_bh) {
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
                            shift += match d_min {
                                0 => 1.5,
                                1 => 0.5,
                                _ => 1.5,
                            };
                        }
                    }
                } else {
                    // Pyridine ring fused to benzene (Quinoline pyridine ring)
                    let n_pos = ring6_n_positions[0];
                    let d_c_to_n = n_pos.min(6 - n_pos);
                    let n_adj_to_bh = (n_pos + 1) % 6 == fp.pos_u
                        || (fp.pos_u + 1) % 6 == n_pos
                        || (n_pos + 1) % 6 == fp.pos_v
                        || (fp.pos_v + 1) % 6 == n_pos;
                    if n_adj_to_bh {
                        // Quinoline pyridine ring
                        shift += match (d_min, d_c_to_n) {
                            (0, 1) => -1.6, // C8a (bridgehead alpha to N)
                            (0, 2) => 4.5,  // C4a (bridgehead beta to N)
                            (2, 1) => 0.5,  // C2
                            (2, 2) => -2.7, // C3
                            (1, 3) => 0.2,  // C4
                            _ => -1.0,
                        };
                    } else {
                        // Isoquinoline pyridine ring
                        shift += match d_min {
                            0 => 3.0,
                            1 => 0.0,
                            _ => -1.5,
                        };
                    }
                }
            } else if fp.partner.len() == 5 {
                // [6,5] fusion (Indole / Benzofuran / Benzothiophene / Benzimidazole)
                // partner[0] = u, partner[1] = v; partner[4] bonded to u, partner[2] bonded to v.
                let het_at_u = matches!(env.atoms[fp.partner[4]].el.as_str(), "N" | "O" | "S");
                let het_at_v = matches!(env.atoms[fp.partner[2]].el.as_str(), "N" | "O" | "S");
                if het_at_u || het_at_v {
                    let (het_idx, d_h_bh, d_c_bh) = if het_at_u {
                        (fp.partner[4], d_u, d_v)
                    } else {
                        (fp.partner[2], d_v, d_u)
                    };
                    let inc = match env.atoms[het_idx].el.as_str() {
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
                    shift += inc;
                } else {
                    shift += match d_min {
                        0 => 4.0,
                        1 => -1.5,
                        _ => -2.0,
                    };
                }
            }
        }

        let sd = if fused_partners.is_empty() { 2.5 } else { 3.5 };
        return (shift, sd, 0);
    }

    if let Some(ring5) = find_aromatic_5ring_containing(env, c) {
        // Order-independent 5-ring heteroaromatic shift calculation
        let fused_partners = find_fused_partner_rings(env, &ring5);
        let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
        for fp in &fused_partners {
            for &w in &fp.partner {
                if !ring5.contains(&w) {
                    fused_exo_atoms.insert(w);
                }
            }
        }

        // First identify primary pi-donor heteroatom (O, S, or pyrrole-like N)
        let mut base = 125.0;
        let mut donor_pos: Option<(usize, &str)> = None;
        let mut azine_n_dists: Vec<usize> = Vec::new();
        for (pos, &rv) in ring5.iter().enumerate() {
            if pos == 0 {
                continue;
            }
            let d = pos.min(5 - pos);
            match env.atoms[rv].el.as_str() {
                "O" => {
                    if donor_pos.is_none() {
                        donor_pos = Some((d, "O"));
                        base = if d == 1 { 142.8 } else { 109.6 };
                    }
                }
                "S" => {
                    if donor_pos.is_none() {
                        donor_pos = Some((d, "S"));
                        base = if d == 1 { 125.4 } else { 127.2 };
                    }
                }
                "N" => {
                    if env.atoms[rv].h >= 1 || env.edges[rv].len() == 3 {
                        if donor_pos.is_none() {
                            donor_pos = Some((d, "N"));
                            base = if d == 1 { 118.2 } else { 107.9 };
                        } else {
                            base += if d == 1 { 12.0 } else { -2.0 };
                        }
                    } else {
                        azine_n_dists.push(d);
                    }
                }
                _ => {}
            }
        }
        for d in azine_n_dists {
            base += if d == 1 { 18.0 } else { -2.0 };
        }

        // Fused 6-ring effects on 5-ring carbons (Indole C2/C3, Caffeine C4/C5/C8)
        for fp in &fused_partners {
            if fp.partner.len() == 6 {
                let partner_has_co = fp
                    .partner
                    .iter()
                    .any(|&w| !ring5.contains(&w) && is_carbonyl_carbon(env, w));
                let is_bh = fp.pos_u == 0 || fp.pos_v == 0;
                if partner_has_co {
                    // Xanthine / purinone fused pyrimidinedione (e.g. Caffeine)
                    if !is_bh {
                        base += 5.0; // C8 in xanthine (~141.2 vs 141.5 exp)
                    } else {
                        let bonded_to_n_exo = env.edges[c]
                            .iter()
                            .any(|e| !ring5.contains(&e.to) && env.atoms[e.to].el == "N");
                        if bonded_to_n_exo {
                            base += 22.8; // C4 (~148.7 vs 148.8 exp)
                        } else {
                            base -= 8.5; // C5 (~107.7 vs 107.7 exp, push-pull C=O conjugation)
                        }
                    }
                } else if !is_bh {
                    // Indole / Benzofuran / Benzothiophene 5-ring CH
                    if let Some((d_het, _)) = donor_pos {
                        base += if d_het == 1 { 6.0 } else { -5.3 }; // C2 +6.0 (124.2), C3 -5.3 (102.6)
                    }
                }
            }
        }

        for e in &env.edges[c] {
            if !ring5.contains(&e.to) && !fused_exo_atoms.contains(&e.to) {
                let (inc_c, _) = benzene_substituent_increments(env, c, e.to);
                base += inc_c[0] * 0.75;
            }
        }
        return (base, 4.0, 0);
    }

    (128.5, 4.5, 0)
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

fn predict_sp3_c13(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    // Base chemical shift + Grant-Paul & Pretsch alpha/beta/gamma substituent increments
    let mut non_hetero_alpha_sum = 0.0;
    let mut hetero_alpha_incs: Vec<(bool, f64)> = Vec::new(); // (is_heavy_hal, inc)
    let mut n_alpha_c = 0usize;
    let mut has_alpha_aryl = false;
    let mut has_alpha_carbonyl = false;
    let mut has_alpha_hetero = false;

    for e1 in &env.edges[c] {
        let a = e1.to;
        let kind = classify_substituent(env, c, a);
        match kind {
            SubstituentKind::Alkyl => {
                n_alpha_c += 1;
                non_hetero_alpha_sum += 9.1;
            }
            SubstituentKind::Aryl => {
                n_alpha_c += 1;
                has_alpha_aryl = true;
                non_hetero_alpha_sum += 22.8;
            }
            SubstituentKind::Alkenyl => {
                n_alpha_c += 1;
                non_hetero_alpha_sum += 19.5;
            }
            SubstituentKind::Alkynyl => {
                n_alpha_c += 1;
                non_hetero_alpha_sum += 4.5;
            }
            SubstituentKind::CarbonylKetoneAld => {
                has_alpha_carbonyl = true;
                non_hetero_alpha_sum += 30.0;
            }
            SubstituentKind::CarbonylAcidEsterAmide => {
                has_alpha_carbonyl = true;
                non_hetero_alpha_sum += 22.5;
            }
            SubstituentKind::Nitrile => {
                non_hetero_alpha_sum += 3.2;
            }
            SubstituentKind::Silyl => {
                non_hetero_alpha_sum += -2.5;
            }
            SubstituentKind::Hydroxy => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 50.5));
            }
            SubstituentKind::Alkoxy => {
                has_alpha_hetero = true;
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                let inc = if aryl_o { 57.5 } else { 53.5 };
                hetero_alpha_incs.push((false, inc));
            }
            SubstituentKind::Acyloxy => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 53.5));
            }
            SubstituentKind::Amino | SubstituentKind::Ammonium => {
                has_alpha_hetero = true;
                let inc = if env.aromatic[a] { 36.0 } else { 30.0 };
                hetero_alpha_incs.push((false, inc));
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
                    31.5 // imide / xanthine N1/N3
                } else {
                    // Simple amide (e.g., DMF): include +2.5 for any second alkyl substituent on N
                    let extra_alkyl = env.edges[a]
                        .iter()
                        .filter(|x| {
                            x.to != c
                                && classify_substituent(env, a, x.to) == SubstituentKind::Alkyl
                        })
                        .count();
                    33.5 + (extra_alkyl as f64) * 2.5
                };
                hetero_alpha_incs.push((false, inc));
            }
            SubstituentKind::Nitro => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 63.5));
            }
            SubstituentKind::Sulfonyl => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 41.0));
            }
            SubstituentKind::Sulfinyl => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 38.0));
            }
            SubstituentKind::Thio => {
                hetero_alpha_incs.push((false, 11.5));
            }
            SubstituentKind::Fluoro => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((false, 70.0));
            }
            SubstituentKind::Chloro => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((true, 31.0));
            }
            SubstituentKind::Bromo => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((true, 19.5));
            }
            SubstituentKind::Iodo => {
                has_alpha_hetero = true;
                hetero_alpha_incs.push((true, -6.0));
            }
            _ => {
                non_hetero_alpha_sum += 8.0;
            }
        }
    }

    // Geminal poly-heteroatom saturation damping
    hetero_alpha_incs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut hetero_alpha_sum = 0.0;
    let mut heavy_hal_idx = 0usize;
    let mut onf_idx = 0usize;
    for &(is_hal, inc) in &hetero_alpha_incs {
        let w = if is_hal {
            let wt = match heavy_hal_idx {
                0 => 1.00,
                1 => 0.82,
                2 => 0.74,
                _ => 0.63,
            };
            heavy_hal_idx += 1;
            wt
        } else {
            let wt = match onf_idx {
                0 => 1.00,
                1 => 0.64,
                2 => 0.48,
                _ => 0.36,
            };
            onf_idx += 1;
            wt
        };
        hetero_alpha_sum += inc * w;
    }

    let mut shift = -2.3 + non_hetero_alpha_sum + hetero_alpha_sum;

    // Geminal pi/EWG saturation for benzylic alpha-carbonyl/hydroxy (e.g., Ibuprofen CH(Me)COOH)
    if has_alpha_aryl && (has_alpha_carbonyl || has_alpha_hetero) {
        shift -= 6.0;
    }

    // Ring-size-aware BFS shortest-path beta (dist == 2) & gamma (dist == 3) increments
    let dist = bfs_sp3_distances(env, c);
    let n_alpha_hetero = hetero_alpha_incs.len();
    let in_3ring = find_simple_cycle_containing(env, c, 3, false).is_some();
    let in_5ring = !in_3ring && find_simple_cycle_containing(env, c, 5, false).is_some();
    let in_6ring =
        !in_3ring && !in_5ring && find_simple_cycle_containing(env, c, 6, false).is_some();

    let mut n_beta_c = 0usize;
    let mut beta_c_sum = 0.0;
    let mut beta_hetero_incs: Vec<f64> = Vec::new();
    let mut n_gamma_paths = 0usize;

    // Inspect unique atoms at distance 2 (beta) via valid parent `a` at distance 1
    for (b, &db) in dist.iter().enumerate() {
        if db != 2 {
            continue;
        }
        // Choose primary alpha parent `a` (prefer Alkyl over heteroatom)
        let mut parent_a: Option<(usize, SubstituentKind)> = None;
        for e in &env.edges[b] {
            if dist[e.to] == 1 {
                let ak = classify_substituent(env, c, e.to);
                if ak == SubstituentKind::Alkyl {
                    parent_a = Some((e.to, ak));
                    break;
                }
                if parent_a.is_none() {
                    parent_a = Some((e.to, ak));
                }
            }
        }
        let Some((a, a_kind)) = parent_a else {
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
                        let factor = if n_alpha_hetero >= 2 {
                            0.45
                        } else if n_alpha_hetero == 1 && a_has_hetero {
                            0.55
                        } else if n_alpha_hetero == 1 {
                            0.88
                        } else {
                            1.0
                        };
                        beta_c_sum += 9.4 * factor;
                    }
                    SubstituentKind::Aryl => {
                        n_beta_c += 1;
                        beta_c_sum += 9.5;
                    }
                    SubstituentKind::Alkenyl => {
                        n_beta_c += 1;
                        beta_c_sum += 7.0;
                    }
                    SubstituentKind::CarbonylKetoneAld => beta_c_sum += 2.0,
                    SubstituentKind::CarbonylAcidEsterAmide => beta_c_sum += 2.2,
                    SubstituentKind::Hydroxy | SubstituentKind::Alkoxy => {
                        beta_hetero_incs.push(9.8)
                    }
                    SubstituentKind::Acyloxy => beta_hetero_incs.push(6.5),
                    SubstituentKind::Amino
                    | SubstituentKind::Ammonium
                    | SubstituentKind::AmidoN => beta_hetero_incs.push(8.0),
                    SubstituentKind::Chloro | SubstituentKind::Bromo => beta_hetero_incs.push(10.0),
                    SubstituentKind::Fluoro => beta_hetero_incs.push(7.8),
                    SubstituentKind::Nitro => beta_c_sum += 3.0,
                    _ => beta_c_sum += 5.0,
                }
            }
            SubstituentKind::Alkoxy => {
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                if !aryl_o && b_kind == SubstituentKind::Alkyl {
                    let f = if n_alpha_hetero >= 2 { 0.45 } else { 1.0 };
                    beta_c_sum += 3.0 * f;
                }
            }
            SubstituentKind::Amino => {
                if !env.aromatic[a] && b_kind == SubstituentKind::Alkyl {
                    beta_c_sum += 8.5;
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
                    beta_c_sum += 2.5;
                }
            }
            _ => {}
        }
    }

    // Saturation damping for beta heteroatoms when c has alpha heteroatoms or multiple beta heteroatoms
    beta_hetero_incs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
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
    // Note: in a 6-membered chair ring, the C4 across-ring atom has two gauche paths, which
    // we account for by counting unique dist==3 atoms plus a 6-ring chair gauche adjustment.
    for (g, &dg) in dist.iter().enumerate() {
        if dg != 3 {
            continue;
        }
        // Only count gamma reached from an Sp3 carbon at dist==2 (or ether/amine with non-carbonyl link)
        let via_sp3 = env.edges[g].iter().any(|e| {
            dist[e.to] == 2
                && env.atoms[e.to].el == "C"
                && classify_carbon_hybrid(env, e.to) == CarbonHybrid::Sp3
        });
        let via_hetero = env.edges[g]
            .iter()
            .any(|e| dist[e.to] == 2 && matches!(env.atoms[e.to].el.as_str(), "O" | "N"));
        if via_sp3 {
            n_gamma_paths += 1;
        } else if via_hetero {
            // Milder gamma across O/N (e.g., C-O-C-C)
            shift -= 1.5;
        }
    }
    shift -= (n_gamma_paths as f64) * 2.5;

    // Ring-size corrections (cyclopentane/THF 5-ring shielding; cyclohexane/pyranose chair 1,4-gauche)
    let has_beta_carbonyl = dist
        .iter()
        .enumerate()
        .any(|(b, &db)| db == 2 && is_carbonyl_carbon(env, b));
    if in_3ring {
        shift -= 18.0;
    } else if in_5ring {
        shift -= if has_alpha_hetero { 4.0 } else { 6.5 };
    } else if in_6ring {
        if has_beta_carbonyl {
            shift += 2.5; // Planar C=O at beta position relieves 1,3-diaxial steric shielding (cyclohexanone C3,5)
        } else if !has_alpha_carbonyl {
            shift -= 2.5;
        }
    }

    // Grant-Paul branching steric crowding correction
    if n_alpha_c >= 2 && n_beta_c >= 1 {
        let corr = match (n_alpha_c, n_beta_c) {
            (2, 1) => -1.1,
            (2, 2) => -2.5,
            (2, _) => -3.5,
            (3, 1) => -3.7,
            (3, _) => -5.5,
            (4, _) => -7.5,
            _ => 0.0,
        };
        shift += corr;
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
    } else if in_3ring || in_5ring || in_6ring || (has_alpha_aryl && has_alpha_carbonyl) {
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
            let nb = env.edges[c].first().map(|e| e.to);
            if let Some(n) = nb {
                if is_carbonyl_carbon(env, n) {
                    return (if is_dmso { 12.20 } else { 11.40 }, 0.40, 0);
                }
                if env.aromatic[n] {
                    return (if is_dmso { 9.35 } else { 5.35 }, 0.38, 0);
                }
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
        CarbonHybrid::SpNitrile => (2.0, 0.40, 0),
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

fn predict_alkene_h1(mol: &AnalytMol, env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    // Pascual-Meier-Simon rule: delta = 5.25 + Z_gem + Z_cis + Z_trans
    let mut shift = 5.25;
    let dbl_nb = env.edges[c]
        .iter()
        .find(|e| env.bonds[e.bond_idx].order == 2)
        .map(|e| e.to);

    let pms_inc = |kind: SubstituentKind| -> (f64, f64, f64) {
        // (Z_gem, Z_cis, Z_trans)
        match kind {
            SubstituentKind::Alkyl => (0.45, -0.22, -0.28),
            SubstituentKind::Aryl => (1.38, 0.36, -0.07),
            SubstituentKind::Alkenyl => (1.00, -0.09, -0.23),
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

    for e in &env.edges[c] {
        if Some(e.to) == dbl_nb {
            continue;
        }
        let (zg, _, _) = pms_inc(classify_substituent(env, c, e.to));
        shift += zg;
    }

    if let Some(other) = dbl_nb {
        let other_subs: Vec<usize> = env.edges[other]
            .iter()
            .filter(|e| e.to != c)
            .map(|e| e.to)
            .collect();
        if other_subs.len() == 2 {
            let (_, zc0, zt0) = pms_inc(classify_substituent(env, other, other_subs[0]));
            let (_, zc1, zt1) = pms_inc(classify_substituent(env, other, other_subs[1]));
            shift += 0.5 * (zc0 + zt0 + zc1 + zt1);
        } else if other_subs.len() == 1 {
            let sub = other_subs[0];
            let (_, z_cis, z_trans) = pms_inc(classify_substituent(env, other, sub));
            let c_subs: Vec<usize> = env.edges[c]
                .iter()
                .filter(|e| e.to != other)
                .map(|e| e.to)
                .collect();
            let rel = if c_subs.len() == 1 {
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

fn predict_aromatic_h1(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    if let Some(ring6) = find_aromatic_6ring_containing(env, c) {
        let mut shift = 7.27;
        let fused_partners = find_fused_partner_rings(env, &ring6);
        let mut fused_exo_atoms: HashSet<usize> = HashSet::new();
        for fp in &fused_partners {
            for &w in &fp.partner {
                if !ring6.contains(&w) {
                    fused_exo_atoms.insert(w);
                }
            }
        }

        let mut ring6_n_positions = Vec::new();
        for (pos, &rv) in ring6.iter().enumerate() {
            if pos == 0 {
                continue;
            }
            let d = pos.min(6 - pos); // 1=ortho, 2=meta, 3=para
            if env.atoms[rv].el == "N" {
                ring6_n_positions.push(pos);
                shift += match d {
                    1 => 1.33, // pyridine H2 ~ 8.60
                    2 => 0.01, // pyridine H3 ~ 7.28
                    3 => 0.41, // pyridine H4 ~ 7.68
                    _ => 0.0,
                };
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
                    shift += inc_h[d - 1];
                }
            }
        }

        for fp in &fused_partners {
            let d_u = fp.pos_u.min(6 - fp.pos_u);
            let d_v = fp.pos_v.min(6 - fp.pos_v);
            let d_min = d_u.min(d_v);
            if fp.partner.len() == 6 {
                let partner_has_n = fp.partner.iter().any(|&w| {
                    !ring6.contains(&w) && env.atoms[w].el == "N" && !is_carbonyl_carbon(env, w)
                });
                let self_has_n = !ring6_n_positions.is_empty();
                if !self_has_n {
                    // Naphthalene ring current: alpha +0.58 (7.85), beta +0.21 (7.48)
                    shift += if d_min == 1 { 0.58 } else { 0.21 };
                    if partner_has_n {
                        let n_adj_u = env.atoms[fp.partner[5]].el == "N";
                        let n_adj_v = env.atoms[fp.partner[2]].el == "N";
                        if n_adj_u || n_adj_v {
                            let (d_n_bh, d_other_bh) =
                                if n_adj_u { (d_u, d_v) } else { (d_v, d_u) };
                            shift += match (d_n_bh, d_other_bh) {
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
                    shift += match (d_min, d_c_to_n) {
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
                        shift += match (d_h_bh, d_c_bh) {
                            (1, 2) => 0.13,  // Indole H7 (~7.40)
                            (2, 1) => 0.38,  // Indole H4 (~7.65)
                            (2, 3) => -0.05, // Indole H6 (~7.22)
                            (3, 2) => -0.15, // Indole H5 (~7.12)
                            _ => 0.0,
                        };
                    } else {
                        shift += if d_min == 1 { 0.25 } else { 0.0 };
                    }
                }
            }
        }

        let sd = if fused_partners.is_empty() {
            0.26
        } else {
            0.34
        };
        return (shift, sd, 0);
    }

    if let Some(ring5) = find_aromatic_5ring_containing(env, c) {
        let fused_partners = find_fused_partner_rings(env, &ring5);
        let mut shift = 7.10;
        let mut donor_pos: Option<(usize, &str)> = None;
        let mut azine_n_dists: Vec<usize> = Vec::new();
        for (pos, &rv) in ring5.iter().enumerate() {
            if pos == 0 {
                continue;
            }
            let d = pos.min(5 - pos);
            match env.atoms[rv].el.as_str() {
                "O" => {
                    if donor_pos.is_none() {
                        donor_pos = Some((d, "O"));
                        shift = if d == 1 { 7.42 } else { 6.38 };
                    }
                }
                "S" => {
                    if donor_pos.is_none() {
                        donor_pos = Some((d, "S"));
                        shift = if d == 1 { 7.31 } else { 7.10 };
                    }
                }
                "N" => {
                    if env.atoms[rv].h >= 1 || env.edges[rv].len() == 3 {
                        if donor_pos.is_none() {
                            donor_pos = Some((d, "N"));
                            shift = if d == 1 { 6.80 } else { 6.22 };
                        } else {
                            shift += if d == 1 { 0.50 } else { 0.10 };
                        }
                    } else {
                        azine_n_dists.push(d);
                    }
                }
                _ => {}
            }
        }
        for d in azine_n_dists {
            shift += if d == 1 { 0.72 } else { 0.15 }; // Imidazole / Caffeine H8 ~ 7.52
        }
        for fp in &fused_partners {
            if fp.partner.len() == 6 {
                let partner_has_co = fp
                    .partner
                    .iter()
                    .any(|&w| !ring5.contains(&w) && is_carbonyl_carbon(env, w));
                if !partner_has_co {
                    if let Some((d_het, _)) = donor_pos {
                        shift += if d_het == 1 { 0.40 } else { 0.33 }; // Indole H2 (7.20), H3 (6.55)
                    }
                }
            }
        }
        return (shift, 0.35, 0);
    }

    (7.27, 0.38, 0)
}

fn predict_sp3_h1(env: &TopologicalEnv, c: usize) -> (f64, f64, usize) {
    let h = env.atoms[c].h;
    // Base sp3 shift: CH3 = 0.88, CH2 = 1.25, CH = 1.55 (methane = 0.23)
    let base = match h {
        4 => 0.23,
        3 => 0.88,
        2 => 1.25,
        _ => 1.55,
    };
    let mut shift = base;

    // Alpha substituent increments (Curzon / Shoolery / Pretsch)
    let mut non_alkyl_alpha = 0usize;
    let mut n_alpha_o_n_f = 0usize;
    let mut n_alpha_heavy_hal = 0usize;
    let mut has_alpha_hetero = false;
    let mut has_amide_or_arom_n = false;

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
            SubstituentKind::Alkynyl => 0.95,
            SubstituentKind::CarbonylKetoneAld => {
                if env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]) {
                    1.70 // ArC(=O)-CH3 -> 0.88 + 1.70 = 2.58 ppm!
                } else {
                    1.24 // RC(=O)-CH3 -> 2.12 ppm
                }
            }
            SubstituentKind::CarbonylAcidEsterAmide => {
                let has_or_oh = env.edges[a]
                    .iter()
                    .any(|x| x.to != c && env.atoms[x.to].el == "O");
                if has_or_oh {
                    1.17 // CH3C(=O)OR -> 0.88 + 1.17 = 2.05 ppm!
                } else {
                    1.10 // amide
                }
            }
            SubstituentKind::Nitrile => 1.25,
            SubstituentKind::Hydroxy => {
                n_alpha_o_n_f += 1;
                2.42 // CH3CH2OH -> 1.25 + 2.42 = 3.67 ppm!
            }
            SubstituentKind::Alkoxy => {
                n_alpha_o_n_f += 1;
                let aryl_o = env.edges[a].iter().any(|x| x.to != c && env.aromatic[x.to]);
                if aryl_o {
                    2.91 // Anisole Ar-O-CH3 -> 0.88 + 2.91 = 3.79 ppm!
                } else {
                    2.28
                }
            }
            SubstituentKind::Acyloxy => {
                n_alpha_o_n_f += 1;
                2.87 // CH3COOCH2CH3 -> 1.25 + 2.87 = 4.12 ppm!
            }
            SubstituentKind::Amino => {
                n_alpha_o_n_f += 1;
                if env.aromatic[a] {
                    has_amide_or_arom_n = true;
                    // Check if aromatic 5-ring also has an azine =N- (e.g. imidazole / caffeine N7-Me)
                    let in_azole = find_aromatic_5ring_containing(env, a).is_some_and(|r| {
                        r.iter().any(|&rv| {
                            rv != a && env.atoms[rv].el == "N" && env.edges[rv].len() == 2
                        })
                    });
                    if in_azole {
                        3.05 // Caffeine N7-CH3 -> 3.93 ppm
                    } else {
                        2.85 // Pyrrole/indole N-CH3 -> 3.73 ppm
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
                    2.52 // Imide / cyclic urea N1-CH3 in caffeine -> 3.40 ppm
                } else if n_co == 1 && has_ar {
                    2.70 // Heteroaromatic urea N3-CH3 in caffeine -> 3.58 ppm
                } else {
                    2.04 // Amide N-CH3 (DMF -> 0.88 + 2.04 = 2.92 ppm)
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
        shift += inc;
    }

    // Geminal multi-substituent saturation damping on sp3 carbon
    if non_alkyl_alpha >= 2 {
        let excess = shift - base;
        let damp = if n_alpha_o_n_f >= 2 {
            0.78 // Geminal di-oxygen / acetal / anomeric CH (e.g., alpha-D-glucose H1 ~5.23)
        } else if n_alpha_heavy_hal >= 3 {
            0.86 // Polyhalo CHCl3 (~7.23 ppm)
        } else {
            0.84 // Mixed alpha-amino acid / ibuprofen
        };
        shift = base + excess * damp;
    }

    // Beta substituent increments (attached to an sp3 carbon neighbor `a` of `c`)
    let mut n_beta_oxy = 0usize;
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
                        0.34 // CH3-CH2-OH -> 0.88 + 0.34 = 1.22 ppm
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
            shift += beta_inc;
        }
    }

    // Ring corrections: cyclopropane upfield, 5/6-membered cyclic ethers/polyols/alicyclics
    let in_3ring = find_simple_cycle_containing(env, c, 3, false).is_some();
    let in_5ring = !in_3ring && find_simple_cycle_containing(env, c, 5, false).is_some();
    let in_6ring =
        !in_3ring && !in_5ring && find_simple_cycle_containing(env, c, 6, false).is_some();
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

/// Solvents whose deuterium exchanges out labile `OH`, `NH`, and `SH` protons in ¹H NMR.
pub fn is_exchanging_solvent(solvent: &str) -> bool {
    let s = solvent
        .trim()
        .to_ascii_uppercase()
        .replace('₃', "3")
        .replace('₂', "2");
    if s.is_empty() {
        return false;
    }
    s.contains("D2O")
        || s.contains("DEUTERIUM OXIDE")
        || s.contains("DEUTERIUMOXIDE")
        || s == "WATER"
        || s.contains("WATER-D2")
        || s.contains("CD3OD")
        || s.contains("MEOD")
        || s.contains("METHANOL-D4")
        || s.contains("METHANOL D4")
        || s.contains("METHANOLD4")
        || s.contains("CD3OH")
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

/// Lazily decode and SHA-256 verify the embedded Option-1 GINE ensemble (`nmr_gnn_v1.bin`).
pub fn embedded_gnn_ensemble() -> Result<&'static NmrGnnEnsemble, NmrGnnError> {
    EMBEDDED_GNN_ENSEMBLE
        .get_or_init(|| {
            let bytes = include_bytes!("../../data/nmr_gnn_v1.bin");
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

/// Look up the deepest matching HOSE sphere (`6..=0`) in `tables`, matching Python's
/// `lookup_hose_for_records` order so level/count gates are applied to the deepest hit
/// rather than falling through to shallower spheres on a count-1 match.
fn lookup_hose_table(
    tables: &OnmrTables,
    nucleus: NmrNucleus,
    codes: &[String],
    canon_solv: Option<&str>,
) -> Option<HoseLookupHit> {
    let main_t = match nucleus {
        NmrNucleus::C13 => &tables.c13,
        NmrNucleus::H1 => &tables.h1,
    };
    let solv_t = match nucleus {
        NmrNucleus::C13 => tables.solvent_c13.as_ref(),
        NmrNucleus::H1 => tables.solvent_h1.as_ref(),
    };
    for level in (0..codes.len()).rev() {
        let main_hit = main_t.lookup(fnv1a_code_hash(nucleus, &codes[level]));
        if let (Some(st), Some(sv)) = (solv_t, canon_solv) {
            let sh_key = format!("{sv}|{}", codes[level]);
            if let Some((s_sh, s_sd, s_cnt)) = st.lookup(fnv1a_code_hash(nucleus, &sh_key)) {
                if s_cnt >= 1 && (s_cnt >= 2 || main_hit.is_none_or(|(_, _, c)| c < 2)) {
                    return Some(HoseLookupHit {
                        shift_ppm: s_sh,
                        sd_raw_ppm: s_sd,
                        count: s_cnt,
                        level,
                        solvent: Some(sv.to_string()),
                    });
                }
            }
        }
        if let Some((sh, sd, cnt)) = main_hit {
            if cnt >= 1 {
                return Some(HoseLookupHit {
                    shift_ppm: sh,
                    sd_raw_ppm: sd,
                    count: cnt,
                    level,
                    solvent: None,
                });
            }
        }
    }
    None
}

fn empirical_bayes_hose_var(nucleus: NmrNucleus, level: usize, sd_raw: f64, count: usize) -> f64 {
    let nu0 = 2.0;
    let (sigma_prior, sigma_floor) = match nucleus {
        NmrNucleus::C13 => (
            match level {
                6.. => 1.0,
                5 => 1.5,
                4 => 2.5,
                3 => 3.5,
                2 => 4.5,
                _ => 5.5,
            },
            0.50,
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
            0.06,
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

fn fuse_gnn_and_hose(mu_gnn: f64, sd_gnn: f64, mu_hose: f64, var_hose_eff: f64) -> (f64, f64) {
    let sd_g = sd_gnn.clamp(1e-3, 100.0);
    let inv_g = 1.0 / (sd_g * sd_g);
    let inv_h = 1.0 / var_hose_eff.clamp(1e-6, 1e4);
    let inv_sum = inv_g + inv_h;
    let w_g = inv_g / inv_sum;
    let w_h = inv_h / inv_sum;
    let mu = w_g * mu_gnn + w_h * mu_hose;
    let diff = mu_gnn - mu_hose;
    let var = (1.0 / inv_sum) + w_g * w_h * diff * diff;
    (mu, var.sqrt())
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

fn predict_gnn_in_domain_atoms(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    gnn: &NmrGnnEnsemble,
) -> HashMap<usize, (f64, f64)> {
    let mut out = HashMap::new();
    let n = mol.atoms.len();
    if n == 0 {
        return out;
    }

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

    if in_domain_comps.is_empty() {
        return out;
    }

    let run_on_mol = |target: &AnalytMol| -> Option<Vec<nmr_gnn::AtomShiftPrediction>> {
        let res = match nucleus {
            NmrNucleus::C13 => gnn.predict_c13(target, solvent),
            NmrNucleus::H1 => gnn.predict_h1(target, solvent),
        };
        res.ok()
    };

    if all_comps_in_domain
        && mol.atoms.len() <= nmr_gnn::MAX_ATOMS
        && mol.bonds.len() <= nmr_gnn::MAX_BONDS
    {
        if let Some(preds) = run_on_mol(mol) {
            for p in preds {
                if is_valid_gnn_atom_pred(nucleus, p.mu_ppm, p.sd_ppm) {
                    out.insert(p.mol_atom_idx, (p.mu_ppm, p.sd_ppm));
                }
            }
        }
        return out;
    }

    for (comp_atoms, comp_bonds) in in_domain_comps {
        let mut orig_to_sub = vec![None; n];
        for (sub_i, &orig_i) in comp_atoms.iter().enumerate() {
            orig_to_sub[orig_i] = Some(sub_i);
        }
        let mut sub_mol = AnalytMol::new();
        for &orig_i in &comp_atoms {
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
        for bi in comp_bonds {
            let b = &mol.bonds[bi];
            if let (Some(sa), Some(sb)) = (orig_to_sub[b.a], orig_to_sub[b.b]) {
                let mut nb = b.clone();
                nb.a = sa;
                nb.b = sb;
                sub_mol.bonds.push(nb);
            }
        }
        if let Some(preds) = run_on_mol(&sub_mol) {
            for p in preds {
                if is_valid_gnn_atom_pred(nucleus, p.mu_ppm, p.sd_ppm) {
                    if let Some(&orig_idx) = comp_atoms.get(p.mol_atom_idx) {
                        out.insert(orig_idx, (p.mu_ppm, p.sd_ppm));
                    }
                }
            }
        }
    }
    out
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

/// Predict 1D ¹H or ¹³C NMR shifts with explicit predictor mode and optional custom HOSE / GNN overrides.
pub fn predict_nmr_with_options(
    mol: &AnalytMol,
    nucleus: NmrNucleus,
    solvent: Option<&str>,
    opts: &NmrPredictOptions<'_>,
) -> NmrPrediction {
    let solvent_clean = solvent.map(str::trim).filter(|s| !s.is_empty());
    let solv_display = solvent_clean.unwrap_or("unreported").to_string();
    let solv_idx = nmr_gnn::solvent_to_index(solvent_clean);
    let canon_solv = (solv_idx < 6).then(|| nmr_gnn::solvent_name_from_index(solv_idx));

    let env = perceive_topological_env(mol);
    let gone = nucleus == NmrNucleus::H1 && solvent_clean.is_some_and(is_exchanging_solvent);
    let is_labile = |i: usize| matches!(env.atoms[i].el.as_str(), "O" | "N" | "S");

    let hose_tables = match opts.custom_hose {
        Some(t) => Some(t),
        None => embedded_hose_tables(),
    };
    let gnn_preds = match opts.mode {
        NmrPredictorMode::Ensemble | NmrPredictorMode::GnnOnly => {
            let gnn_opt = opts.custom_gnn.or_else(|| embedded_gnn_ensemble().ok());
            gnn_opt
                .map(|gnn| predict_gnn_in_domain_atoms(mol, nucleus, solvent_clean, gnn))
                .unwrap_or_default()
        }
        NmrPredictorMode::HoseOnly | NmrPredictorMode::Additivity => HashMap::new(),
    };

    let centers: Vec<usize> = (0..env.atoms.len())
        .filter(|&i| match nucleus {
            NmrNucleus::C13 => env.atoms[i].el == "C",
            NmrNucleus::H1 => {
                env.atoms[i].h > 0 && !is_isolated_halide_acid(&env, i) && !(gone && is_labile(i))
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

        let codes = all_hose_codes(&env, c);
        let full_hose = codes.last().cloned().unwrap_or_default();

        let additivity_fallback = || match nucleus {
            NmrNucleus::C13 => {
                let (sh, sd, lv) = predict_c13_additivity(&env, c);
                (sh, sd, lv, None, ShiftSource::Additivity)
            }
            NmrNucleus::H1 => {
                let (sh, sd, lv) = predict_h1_additivity(mol, &env, c, solvent_clean);
                (sh, sd, lv, None, ShiftSource::Additivity)
            }
        };

        let member_gnn: Option<Vec<(f64, f64)>> = if matches!(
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

        let (raw_shift_ppm, raw_sd_ppm, sphere_level, matched_solv, source) = match opts.mode {
            NmrPredictorMode::Additivity => additivity_fallback(),
            NmrPredictorMode::HoseOnly => {
                if let Some(hit) =
                    hose_tables.and_then(|t| lookup_hose_table(t, nucleus, &codes, canon_solv))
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
                    let sd_avg = preds.iter().map(|p| p.1.max(1e-3)).sum::<f64>() / k;
                    (mu_avg, sd_avg, 0, None, ShiftSource::Gnn)
                } else {
                    additivity_fallback()
                }
            }
            NmrPredictorMode::Ensemble => {
                if let Some(preds) = member_gnn {
                    let hose_hit = hose_tables
                        .and_then(|t| lookup_hose_table(t, nucleus, &codes, canon_solv))
                        .filter(|hit| hit.level >= 4 && hit.count >= 2);
                    if let Some(hit) = hose_hit {
                        let var_h =
                            empirical_bayes_hose_var(nucleus, hit.level, hit.sd_raw_ppm, hit.count);
                        let mut mu_sum = 0.0;
                        let mut sd_sum = 0.0;
                        for (mu_g, sd_g) in &preds {
                            let (mu_f, sd_f) =
                                fuse_gnn_and_hose(*mu_g, *sd_g, hit.shift_ppm, var_h);
                            mu_sum += mu_f;
                            sd_sum += sd_f;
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
                        let sd_avg = preds.iter().map(|p| p.1.max(1e-3)).sum::<f64>() / k;
                        (mu_avg, sd_avg, 0, None, ShiftSource::Gnn)
                    }
                } else if let Some(hit) =
                    hose_tables.and_then(|t| lookup_hose_table(t, nucleus, &codes, canon_solv))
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
            let mut add_coupling = |j: f64, n_h: usize, to_heavy: usize, kind: &str| {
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
            };

            // 3J vicinal couplings across bonds to non-equivalent CHx neighbors
            for e in &env.edges[c] {
                let nb = e.to;
                if env.atoms[nb].h > 0 && !is_labile(nb) && env.symmetry_class[nb] != cls {
                    let (j, kind) = estimate_vicinal_j(mol, &env, c, nb);
                    add_coupling(j, env.atoms[nb].h as usize, nb, kind);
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
                        add_coupling(2.0, env.atoms[m].h as usize, m, "4J_meta");
                    }
                }
            }
        }

        couplings.sort_by(|a, b| {
            b.j_hz
                .partial_cmp(&a.j_hz)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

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

    signals.sort_by(|a, b| {
        b.shift_ppm
            .partial_cmp(&a.shift_ppm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    NmrPrediction {
        nucleus,
        signals,
        solvent: solv_display,
    }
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
    c.sort_by(|a, b| {
        b.j_hz
            .partial_cmp(&a.j_hz)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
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
    signals.sort_by(|a, b| {
        b.shift_ppm
            .partial_cmp(&a.shift_ppm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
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
                cs.sort_by(|a, b| {
                    b.j_hz
                        .partial_cmp(&a.j_hz)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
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
    signals.sort_by(|a, b| {
        b.shift_ppm
            .partial_cmp(&a.shift_ppm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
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
