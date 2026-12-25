//! Clean-room XEASY & CARA `.prot` chemical-shift and 2D/3D/4D `.peaks` list interchange.
//!
//! Provenance: Clean-room original implementation based strictly on:
//! - Bartels, C., Xia, T.-H., Billeter, M., Güntert, P. & Wüthrich, K.,
//!   "The program XEASY for computer-supported NMR spectral analysis of biological
//!   macromolecules", *J. Biomol. NMR* **6** (1995), 1–10.
//! - Openly documented XEASY and CARA `.prot` / `.peaks` ASCII interchange format
//!   specifications (`# Number of dimensions`, `#INAME`, `#SPECTRUM`, `999.000`
//!   unassigned chemical-shift sentinel, and `0`/`-` unassigned peak-dimension tokens).
//!
//! Zero proprietary binaries, source code, or parameter files were consulted.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::nef::{
    infer_element_and_isotope, NefAssignedShift, NefDocument, NefMolecularSystem, NefPeak,
    NefPeakList, NefShiftList, NefSpectrumDimension,
};
use crate::nmrstar::Reference;
use crate::peaks::Peak;
use crate::priors::ATOMS;

/// Chemical-shift sentinel representing an unassigned resonance in XEASY/CARA `.prot` files.
pub const UNASSIGNED_SHIFT_SENTINEL: f64 = 999.0;

/// Tolerance used to recognize the `999.000` unassigned chemical-shift sentinel.
const UNASSIGNED_SENTINEL_TOL: f64 = 1e-3;

/// Safety limits guarding against oversized or adversarial inputs.
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_PROT_ENTRIES: usize = 500_000;
const MAX_PEAK_ENTRIES: usize = 500_000;
const MAX_COMMENTS: usize = 10_000;
const MAX_RES_SEQ_SPAN: i64 = 100_000;
const SEQ_COMMENT_PREFIX: &str = "FERRIC-SEQ ";

/// Single chemical-shift row in an XEASY/CARA `.prot` atom list.
///
/// Format: `<atom_id> <shift_ppm> <shift_err> <atom_name> <res_seq>` (with optional trailing `# comment`).
/// A `shift_ppm` value of `None` encodes the `999.000` unassigned sentinel.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtEntry {
    /// Positive 1-based atom identifier referenced by `.peaks` assignment columns.
    pub atom_id: u32,
    /// Chemical shift in ppm, or `None` for the `999.000` unassigned sentinel.
    pub shift_ppm: Option<f64>,
    /// Chemical-shift uncertainty in ppm (`>= 0.0`).
    pub shift_err: f64,
    /// Atom name (e.g. `H`, `HN`, `N`, `CA`, `CB`, `C`, `HB2`).
    pub atom_name: String,
    /// Residue sequence number (supports negative cloning-tag numbering).
    pub res_seq: i32,
    /// Optional trailing inline comment (without leading `#`).
    pub comment: Option<String>,
}

/// Parsed XEASY/CARA `.prot` chemical-shift list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProtList {
    pub entries: Vec<ProtEntry>,
    /// Standalone `#` comment lines preserved verbatim (without leading `#` stripping or newline).
    pub comments: Vec<String>,
}

impl ProtList {
    /// Number of entries with an assigned (non-sentinel) chemical shift.
    pub fn assigned_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.shift_ppm.is_some())
            .count()
    }

    /// Number of entries encoded with the `999.000` unassigned sentinel.
    pub fn unassigned_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.shift_ppm.is_none())
            .count()
    }

    /// Extract optional residue-name metadata embedded by [`ProtList::from_reference`].
    pub fn embedded_sequence_map(&self) -> BTreeMap<i32, String> {
        let mut map = BTreeMap::new();
        for c in &self.comments {
            let trimmed = c.trim_start_matches('#').trim();
            if let Some(rest) = trimmed.strip_prefix(SEQ_COMMENT_PREFIX) {
                for tok in rest.split_whitespace() {
                    if let Some((sid_s, comp)) = tok.split_once(':') {
                        if let Ok(sid) = sid_s.parse::<i32>() {
                            let comp_up = comp.trim().to_ascii_uppercase();
                            if !comp_up.is_empty() {
                                map.insert(sid, comp_up);
                            }
                        }
                    }
                }
            }
        }
        map
    }

    /// Build a [`ProtList`] from an [`nmrstar::Reference`](Reference), sorting deterministically
    /// and embedding compact `# FERRIC-SEQ` metadata so NMR-STAR / NEF round-trips preserve residue types.
    pub fn from_reference(ref_data: &Reference) -> Self {
        let mut comments = Vec::new();
        if !ref_data.sequence.is_empty() {
            let mut chunk = Vec::with_capacity(10);
            for (i, res) in ref_data.sequence.iter().enumerate() {
                let sid = ref_data.seq_ids.get(i).copied().unwrap_or((i + 1) as i32);
                chunk.push(format!("{sid}:{}", res.to_ascii_uppercase()));
                if chunk.len() == 10 {
                    comments.push(format!("# {SEQ_COMMENT_PREFIX}{}", chunk.join(" ")));
                    chunk.clear();
                }
            }
            if !chunk.is_empty() {
                comments.push(format!("# {SEQ_COMMENT_PREFIX}{}", chunk.join(" ")));
            }
        }

        let mut sorted: Vec<(usize, &str, f64)> = ref_data
            .shifts
            .iter()
            .filter(|&(_, &v)| v.is_finite())
            .map(|(&(idx, ref atom), &val)| (idx, atom.as_str(), val))
            .collect();
        sorted.sort_by(|&(ia, aa, _), &(ib, ab, _)| {
            let oa = ATOMS.iter().position(|&a| a == aa).unwrap_or(99);
            let ob = ATOMS.iter().position(|&a| a == ab).unwrap_or(99);
            let sa = ref_data.seq_ids.get(ia).copied().unwrap_or((ia + 1) as i32);
            let sb = ref_data.seq_ids.get(ib).copied().unwrap_or((ib + 1) as i32);
            (sa, oa, aa).cmp(&(sb, ob, ab))
        });

        let mut entries = Vec::with_capacity(sorted.len());
        for (idx_row, (res_idx, atom, val)) in sorted.into_iter().enumerate() {
            let res_seq = ref_data
                .seq_ids
                .get(res_idx)
                .copied()
                .unwrap_or((res_idx + 1) as i32);
            let shift_err = default_shift_uncertainty(atom);
            entries.push(ProtEntry {
                atom_id: (idx_row + 1) as u32,
                shift_ppm: Some(val),
                shift_err,
                atom_name: atom.to_string(),
                res_seq,
                comment: None,
            });
        }

        Self { entries, comments }
    }

    /// Convert this `.prot` list to an [`nmrstar::Reference`](Reference), skipping `999.000`
    /// unassigned sentinel entries and using embedded `# FERRIC-SEQ` residue names (or `"UNK"`).
    pub fn to_reference(&self) -> Result<Reference, String> {
        self.to_reference_with_sequence(None)
    }

    /// Convert this `.prot` list to an [`nmrstar::Reference`](Reference), optionally supplying
    /// an explicit `res_seq -> COMP_ID` map (takes precedence over embedded `# FERRIC-SEQ` comments).
    pub fn to_reference_with_sequence(
        &self,
        seq_override: Option<&BTreeMap<i32, String>>,
    ) -> Result<Reference, String> {
        let mut seq_map = self.embedded_sequence_map();
        if let Some(ov) = seq_override {
            for (&sid, comp) in ov {
                seq_map.insert(sid, comp.to_ascii_uppercase());
            }
        }

        let mut seen_sids: BTreeSet<i32> = seq_map.keys().copied().collect();
        for e in &self.entries {
            seen_sids.insert(e.res_seq);
        }
        let (&lo, &hi) = match (seen_sids.iter().next(), seen_sids.iter().next_back()) {
            (Some(lo), Some(hi)) => (lo, hi),
            _ => return Err("empty XEASY/CARA .prot list (no residues found)".to_string()),
        };

        let span = i64::from(hi) - i64::from(lo);
        if !(0..=MAX_RES_SEQ_SPAN).contains(&span) {
            return Err(format!(
                "XEASY/CARA .prot residue span {lo}..={hi} ({} residues) exceeds safety limit ({MAX_RES_SEQ_SPAN})",
                span.saturating_add(1)
            ));
        }

        let seq_ids: Vec<i32> = (lo..=hi).collect();
        let sequence: Vec<String> = seq_ids
            .iter()
            .map(|sid| {
                seq_map
                    .get(sid)
                    .cloned()
                    .unwrap_or_else(|| "UNK".to_string())
            })
            .collect();

        let mut ref_data = Reference::new(sequence, seq_ids);
        for e in &self.entries {
            let Some(val) = e.shift_ppm else {
                // Skip 999.000 unassigned sentinel so it never corrupts assigned shifts.
                continue;
            };
            if !val.is_finite() {
                return Err(format!(
                    "non-finite chemical shift for atom_id {} ({} {})",
                    e.atom_id, e.res_seq, e.atom_name
                ));
            }
            let atom = canonical_atom_name(&e.atom_name);
            if atom.is_empty() {
                continue;
            }
            let idx = (i64::from(e.res_seq) - i64::from(lo)) as usize;
            ref_data.shifts.insert((idx, atom), val);
        }

        Ok(ref_data)
    }

    /// Build a lookup map `atom_id -> &ProtEntry` for resolving `.peaks` assignments.
    pub fn by_atom_id(&self) -> BTreeMap<u32, &ProtEntry> {
        self.entries.iter().map(|e| (e.atom_id, e)).collect()
    }
}

/// Single peak row in an XEASY/CARA 2D/3D/4D `.peaks` list.
///
/// Format: `<id> <coord_1..N> <color> <spec_code> <volume> <vol_err> <int_method> <assign_1..N> [# comment]`
#[derive(Clone, Debug, PartialEq)]
pub struct XeasyPeak {
    pub id: u32,
    /// Chemical-shift coordinates in ppm (`coords.len() == ndim`).
    pub coords: Vec<f64>,
    pub color_code: i32,
    pub spec_code: String,
    pub volume: f64,
    pub vol_err: f64,
    pub int_method: String,
    /// Per-dimension `.prot` atom IDs (`None` encodes `0` or `-`).
    pub assignments: Vec<Option<u32>>,
    /// Optional trailing inline comment (without leading `#`).
    pub comment: Option<String>,
}

/// Parsed XEASY/CARA 2D/3D/4D `.peaks` list.
#[derive(Clone, Debug, PartialEq)]
pub struct XeasyPeakList {
    /// Number of spectral dimensions (`2..=4`).
    pub ndim: usize,
    /// Axis names indexed `0..ndim` (populated from `#INAME d NAME`).
    pub axis_names: Vec<String>,
    /// Optional spectrum/experiment name (from `#SPECTRUM <name>`).
    pub spectrum: Option<String>,
    /// Additional `#` header/metadata lines preserved verbatim in order.
    pub header_comments: Vec<String>,
    pub peaks: Vec<XeasyPeak>,
}

impl XeasyPeakList {
    /// Build a deterministic [`XeasyPeakList`] from flat [`Peak`] entries for a single experiment.
    pub fn from_peaks(exp: &str, peaks: &[Peak]) -> Result<Self, String> {
        let exp_norm = normalize_experiment_name(exp);
        let (ndim, axis_names) = default_axes_for_exp(&exp_norm, peaks);
        let mut out_peaks = Vec::with_capacity(peaks.len());

        for (i, p) in peaks.iter().enumerate() {
            let coords = peak_coords_for_exp(&exp_norm, ndim, p);
            for (d, &v) in coords.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "peak {} ({exp_norm}) has non-finite coordinate on dimension {}",
                        i + 1,
                        d + 1
                    ));
                }
            }

            let sign_f = if p.sign < 0 { -1.0 } else { 1.0 };
            let (volume, comment) = match (p.volume, p.height) {
                (Some(v), Some(h)) => {
                    if !v.is_finite() || !h.is_finite() {
                        return Err(format!(
                            "peak {} ({exp_norm}) has non-finite intensity",
                            i + 1
                        ));
                    }
                    (sign_f * v.abs(), Some(format!("height={:.2}", h.abs())))
                }
                (Some(v), None) => {
                    if !v.is_finite() {
                        return Err(format!("peak {} ({exp_norm}) has non-finite volume", i + 1));
                    }
                    (sign_f * v.abs(), None)
                }
                (None, Some(h)) => {
                    if !h.is_finite() {
                        return Err(format!("peak {} ({exp_norm}) has non-finite height", i + 1));
                    }
                    (
                        sign_f * h.abs(),
                        Some(format!("height={:.2}; vol=none", h.abs())),
                    )
                }
                (None, None) => {
                    let c = if p.sign < 0 {
                        Some("sign=-1".to_string())
                    } else {
                        None
                    };
                    (0.0, c)
                }
            };

            let color_code = if p.sign < 0 { 2 } else { 1 };
            out_peaks.push(XeasyPeak {
                id: (i + 1) as u32,
                coords,
                color_code,
                spec_code: "U".to_string(),
                volume,
                vol_err: 0.0,
                int_method: "e".to_string(),
                assignments: vec![None; ndim],
                comment,
            });
        }

        Ok(Self {
            ndim,
            axis_names,
            spectrum: Some(exp_norm),
            header_comments: Vec::new(),
            peaks: out_peaks,
        })
    }

    /// Group a flat slice of [`Peak`] entries by experiment (preserving first-seen order)
    /// and convert each group to its own [`XeasyPeakList`].
    pub fn from_peaks_grouped(peaks: &[Peak]) -> Result<Vec<Self>, String> {
        let mut order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, Vec<Peak>> = BTreeMap::new();
        for p in peaks {
            let exp = normalize_experiment_name(&p.exp);
            if !grouped.contains_key(&exp) {
                order.push(exp.clone());
            }
            grouped.entry(exp).or_default().push(p.clone());
        }
        let mut out = Vec::with_capacity(order.len());
        for exp in order {
            if let Some(list) = grouped.get(&exp) {
                out.push(Self::from_peaks(&exp, list)?);
            }
        }
        Ok(out)
    }

    /// Convert this `.peaks` list into flat [`Peak`] entries.
    ///
    /// If `exp_override` is `None`, uses `#SPECTRUM` if present, otherwise infers a standard
    /// experiment name from `ndim` and `#INAME` axis labels.
    pub fn to_peaks(&self, exp_override: Option<&str>) -> Result<Vec<Peak>, String> {
        if !(2..=4).contains(&self.ndim) {
            return Err(format!(
                "invalid dimension count {}; expected 2..=4",
                self.ndim
            ));
        }
        let exp = match exp_override {
            Some(e) if !e.trim().is_empty() => normalize_experiment_name(e),
            _ => match &self.spectrum {
                Some(s) if !s.trim().is_empty() => normalize_experiment_name(s),
                _ => infer_experiment_from_axes(self.ndim, &self.axis_names),
            },
        };

        let mut out = Vec::with_capacity(self.peaks.len());
        for pk in &self.peaks {
            if pk.coords.len() != self.ndim {
                return Err(format!(
                    "peak id {} has {} coordinates, expected {}",
                    pk.id,
                    pk.coords.len(),
                    self.ndim
                ));
            }
            for (d, &v) in pk.coords.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "peak id {} has non-finite coordinate on dimension {}",
                        pk.id,
                        d + 1
                    ));
                }
            }
            if !pk.volume.is_finite() {
                return Err(format!("peak id {} has non-finite volume", pk.id));
            }

            let (comment_height, vol_none, comment_neg) =
                parse_intensity_comment(pk.comment.as_deref());
            let sign = if pk.volume < 0.0 || comment_neg {
                -1
            } else {
                1
            };
            let volume = if vol_none || pk.volume == 0.0 {
                None
            } else {
                Some(pk.volume.abs())
            };
            let height = comment_height;

            let (h, n, c, h2) = match self.ndim {
                2 => {
                    if is_c13_2d_exp(&exp) {
                        (pk.coords[0], 0.0, Some(pk.coords[1]), None)
                    } else {
                        (pk.coords[0], pk.coords[1], None, None)
                    }
                }
                3 => match exp.as_str() {
                    "NOESY15N" => (pk.coords[0], pk.coords[1], None, Some(pk.coords[2])),
                    "NOESY13C" => (pk.coords[0], 0.0, Some(pk.coords[1]), Some(pk.coords[2])),
                    "HCCCONH" => (
                        pk.coords[0],
                        pk.coords[1],
                        Some(pk.coords[2]),
                        Some(pk.coords[2]),
                    ),
                    "HCCHTOCSY" | "HCCHCOSY" | "AROM_HCCH_TOCSY" => (
                        pk.coords[0],
                        pk.coords[1],
                        Some(pk.coords[1]),
                        Some(pk.coords[2]),
                    ),
                    "HNCAHA" | "HBHACONH" => (pk.coords[0], pk.coords[1], Some(pk.coords[2]), None),
                    _ => (pk.coords[0], pk.coords[1], Some(pk.coords[2]), None),
                },
                4 => (
                    pk.coords[0],
                    pk.coords[1],
                    Some(pk.coords[2]),
                    Some(pk.coords[3]),
                ),
                _ => unreachable!(),
            };

            out.push(Peak {
                exp: exp.clone(),
                h,
                n,
                c,
                sign,
                height,
                volume,
                h2,
            });
        }
        Ok(out)
    }
}

/// Normalize an atom name into `nmr-core`'s canonical uppercase representation (`HN -> H`, `CO -> C`).
fn canonical_atom_name(raw: &str) -> String {
    let up = raw.trim().to_ascii_uppercase();
    match up.as_str() {
        "HN" => "H".to_string(),
        "CO" => "C".to_string(),
        _ => up,
    }
}

fn default_shift_uncertainty(atom: &str) -> f64 {
    let first = atom
        .chars()
        .find(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase());
    match first {
        Some('H') | Some('Q') => 0.020,
        Some('N') => 0.200,
        _ => 0.150,
    }
}

fn normalize_experiment_name(raw: &str) -> String {
    let cleaned = raw
        .trim()
        .to_ascii_uppercase()
        .replace(['(', ')', '-', ' '], "");
    match cleaned.as_str() {
        "HN_CA_HA" | "HNCA_HA" => "HNCAHA".to_string(),
        "HBHACONNH" | "HBHACOCANH" | "HBHA_CO_NH" | "HBHA_CONH" => "HBHACONH".to_string(),
        "AROMC13HSQC" => "AROM_C13HSQC".to_string(),
        "AROMHCCHTOCSY" | "AROMHCCHCOSY" => "AROM_HCCH_TOCSY".to_string(),
        "HISLRN15HMQC" | "LRN15HMQC" => "HIS_LR_N15HMQC".to_string(),
        "TRPINDN15HSQC" => "TRP_IND_N15HSQC".to_string(),
        "AROMHBNOE" => "AROM_HB_NOE".to_string(),
        "HBCBGCDCE" => "HBCBCGCDCEHE".to_string(),
        "HBCBGCDHD" => "HBCBCGCDHD".to_string(),
        other => other.to_string(),
    }
}

fn is_c13_2d_exp(exp: &str) -> bool {
    matches!(exp, "C13HSQC" | "AROM_C13HSQC")
}

fn default_axes_for_exp(exp: &str, peaks: &[Peak]) -> (usize, Vec<String>) {
    match exp {
        "HSQC" | "HIS_LR_N15HMQC" | "TRP_IND_N15HSQC" => {
            (2, vec!["1H".to_string(), "15N".to_string()])
        }
        "C13HSQC" | "AROM_C13HSQC" => (2, vec!["1H".to_string(), "13C".to_string()]),
        "NOESY15N" | "HCCCONH" => (
            3,
            vec!["1H".to_string(), "15N".to_string(), "1H".to_string()],
        ),
        "NOESY13C" | "HCCHTOCSY" | "HCCHCOSY" | "AROM_HCCH_TOCSY" => (
            3,
            vec!["1H".to_string(), "13C".to_string(), "1H".to_string()],
        ),
        "HNCAHA" | "HBHACONH" => (
            3,
            vec!["1H".to_string(), "15N".to_string(), "1H".to_string()],
        ),
        _ => {
            let has_c = peaks.iter().any(|p| p.c.is_some());
            let has_h2 = peaks.iter().any(|p| p.h2.is_some());
            if has_c && has_h2 {
                (
                    4,
                    vec![
                        "1H".to_string(),
                        "15N".to_string(),
                        "13C".to_string(),
                        "1H".to_string(),
                    ],
                )
            } else if has_c || has_h2 {
                (
                    3,
                    vec!["1H".to_string(), "15N".to_string(), "13C".to_string()],
                )
            } else {
                (2, vec!["1H".to_string(), "15N".to_string()])
            }
        }
    }
}

fn peak_coords_for_exp(exp: &str, ndim: usize, p: &Peak) -> Vec<f64> {
    match ndim {
        2 => {
            if is_c13_2d_exp(exp) {
                vec![p.h, p.c.unwrap_or(0.0)]
            } else {
                vec![p.h, p.n]
            }
        }
        3 => match exp {
            "NOESY15N" | "HCCCONH" => vec![p.h, p.n, p.h2.or(p.c).unwrap_or(0.0)],
            "NOESY13C" | "HCCHTOCSY" | "HCCHCOSY" | "AROM_HCCH_TOCSY" => {
                vec![p.h, p.c.unwrap_or(p.n), p.h2.unwrap_or(0.0)]
            }
            "HNCAHA" | "HBHACONH" => vec![p.h, p.n, p.c.or(p.h2).unwrap_or(0.0)],
            _ => vec![p.h, p.n, p.c.or(p.h2).unwrap_or(0.0)],
        },
        4 => vec![p.h, p.n, p.c.unwrap_or(0.0), p.h2.unwrap_or(0.0)],
        _ => vec![p.h, p.n],
    }
}

fn infer_experiment_from_axes(ndim: usize, axis_names: &[String]) -> String {
    let ax = |i: usize| {
        axis_names
            .get(i)
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_default()
    };
    let a1 = ax(1);
    let a2 = ax(2);
    match ndim {
        2 => {
            if a1.contains('C') {
                "C13HSQC".to_string()
            } else {
                "HSQC".to_string()
            }
        }
        3 => {
            if a1.contains('C') && a2.contains('H') {
                "NOESY13C".to_string()
            } else if a1.contains('N') && a2.contains('H') {
                "NOESY15N".to_string()
            } else {
                "HNCA".to_string()
            }
        }
        _ => "NOESY15N".to_string(),
    }
}

fn parse_intensity_comment(comment: Option<&str>) -> (Option<f64>, bool, bool) {
    let Some(c) = comment else {
        return (None, false, false);
    };
    let mut height = None;
    let mut vol_none = false;
    let mut neg = false;
    for part in c.split(';').map(str::trim) {
        if let Some(val_s) = part.strip_prefix("height=") {
            if let Ok(v) = val_s.trim().parse::<f64>() {
                if v.is_finite() {
                    height = Some(v);
                }
            }
        } else if part.eq_ignore_ascii_case("vol=none") {
            vol_none = true;
        } else if part.eq_ignore_ascii_case("sign=-1") {
            neg = true;
        }
    }
    (height, vol_none, neg)
}

fn is_unassigned_shift(v: f64) -> bool {
    (v - UNASSIGNED_SHIFT_SENTINEL).abs() < UNASSIGNED_SENTINEL_TOL
}

fn split_inline_comment(line: &str) -> (&str, Option<String>) {
    match line.split_once('#') {
        Some((data, cmt)) => {
            let trimmed = cmt.trim();
            let opt = (!trimmed.is_empty()).then(|| trimmed.to_string());
            (data, opt)
        }
        None => (line, None),
    }
}

/// Parse an XEASY/CARA `.prot` chemical-shift list from text.
pub fn parse_prot_str(text: &str) -> Result<ProtList, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "XEASY/CARA .prot input exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            text.len()
        ));
    }

    let mut entries = Vec::new();
    let mut comments = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            if comments.len() >= MAX_COMMENTS {
                return Err(format!(
                    "line {line_no}: .prot comment count exceeds safety limit ({MAX_COMMENTS})"
                ));
            }
            comments.push(trimmed.to_string());
            continue;
        }
        if entries.len() >= MAX_PROT_ENTRIES {
            return Err(format!(
                "line {line_no}: .prot entry count exceeds safety limit ({MAX_PROT_ENTRIES})"
            ));
        }

        let (data_part, comment) = split_inline_comment(raw_line);
        let cols: Vec<&str> = data_part.split_whitespace().collect();
        if cols.len() != 5 {
            return Err(format!(
                "line {line_no}: expected 5 columns in .prot row (atom_id shift_ppm shift_err atom_name res_seq), got {}",
                cols.len()
            ));
        }

        let atom_id = cols[0]
            .parse::<u32>()
            .map_err(|e| format!("line {line_no}: invalid atom_id {:?}: {e}", cols[0]))?;
        if atom_id == 0 {
            return Err(format!(
                "line {line_no}: atom_id must be >= 1 in .prot (0 is reserved for unassigned)"
            ));
        }

        let raw_shift = cols[1]
            .parse::<f64>()
            .map_err(|e| format!("line {line_no}: invalid chemical shift {:?}: {e}", cols[1]))?;
        if !raw_shift.is_finite() {
            return Err(format!(
                "line {line_no}: non-finite chemical shift {:?}",
                cols[1]
            ));
        }
        let shift_ppm = if is_unassigned_shift(raw_shift) {
            None
        } else {
            Some(raw_shift)
        };

        let shift_err = cols[2].parse::<f64>().map_err(|e| {
            format!(
                "line {line_no}: invalid shift uncertainty {:?}: {e}",
                cols[2]
            )
        })?;
        if !shift_err.is_finite() || shift_err < 0.0 {
            return Err(format!(
                "line {line_no}: shift uncertainty must be finite and >= 0, got {:?}",
                cols[2]
            ));
        }

        let atom_name = cols[3].to_string();
        if atom_name.is_empty() {
            return Err(format!("line {line_no}: empty atom_name in .prot row"));
        }

        let res_seq = cols[4].parse::<i32>().map_err(|e| {
            format!(
                "line {line_no}: invalid residue sequence number {:?}: {e}",
                cols[4]
            )
        })?;

        entries.push(ProtEntry {
            atom_id,
            shift_ppm,
            shift_err,
            atom_name,
            res_seq,
            comment,
        });
    }

    Ok(ProtList { entries, comments })
}

/// Read an XEASY/CARA `.prot` file from disk.
pub fn read_prot(path: impl AsRef<Path>) -> Result<ProtList, String> {
    let meta = fs::metadata(path.as_ref())
        .map_err(|e| format!("failed to stat {}: {e}", path.as_ref().display()))?;
    if meta.len() > MAX_INPUT_BYTES as u64 {
        return Err(format!(
            "XEASY/CARA .prot file {} exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            path.as_ref().display(),
            meta.len()
        ));
    }
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
    parse_prot_str(&text).map_err(|e| format!("{} in {}", e, path.as_ref().display()))
}

/// Format a [`ProtList`] into deterministic fixed-width XEASY/CARA `.prot` text.
pub fn format_prot(prot: &ProtList) -> String {
    let mut out = String::new();
    for c in &prot.comments {
        if c.starts_with('#') {
            out.push_str(c);
        } else {
            out.push_str("# ");
            out.push_str(c);
        }
        out.push('\n');
    }
    for e in &prot.entries {
        let shift = e.shift_ppm.unwrap_or(UNASSIGNED_SHIFT_SENTINEL);
        out.push_str(&format!(
            "{:>6} {:>9.3} {:>7.3} {:<6} {:>5}",
            e.atom_id, shift, e.shift_err, e.atom_name, e.res_seq
        ));
        if let Some(cmt) = &e.comment {
            if !cmt.is_empty() {
                out.push_str("  # ");
                out.push_str(cmt);
            }
        }
        out.push('\n');
    }
    out
}

/// Write a [`ProtList`] to disk.
pub fn write_prot(path: impl AsRef<Path>, prot: &ProtList) -> Result<(), String> {
    let text = format_prot(prot);
    fs::write(path.as_ref(), text)
        .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
}

/// Parse an XEASY/CARA 2D/3D/4D `.peaks` list from text.
pub fn parse_peaks_str(text: &str) -> Result<XeasyPeakList, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "XEASY/CARA .peaks input exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            text.len()
        ));
    }

    let mut ndim: Option<usize> = None;
    let mut iname_map: BTreeMap<usize, String> = BTreeMap::new();
    let mut spectrum: Option<String> = None;
    let mut header_comments: Vec<String> = Vec::new();
    let mut peaks: Vec<XeasyPeak> = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            let body = trimmed.trim_start_matches('#').trim();
            let low = body.to_ascii_lowercase();
            if let Some(rest) = low.strip_prefix("number of dimensions") {
                let val_str = rest.trim().trim_start_matches([':', '=']).trim();
                let n = val_str.parse::<usize>().map_err(|e| {
                    format!("line {line_no}: invalid dimension count {:?}: {e}", val_str)
                })?;
                if !(2..=4).contains(&n) {
                    return Err(format!(
                        "line {line_no}: unsupported number of dimensions {n}; expected 2..=4"
                    ));
                }
                ndim = Some(n);
                continue;
            }
            if let Some(rest) = body
                .strip_prefix("INAME")
                .or_else(|| body.strip_prefix("iname"))
            {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 2 {
                    let dim_idx = parts[0].parse::<usize>().map_err(|e| {
                        format!(
                            "line {line_no}: invalid #INAME dimension index {:?}: {e}",
                            parts[0]
                        )
                    })?;
                    if dim_idx == 0 || dim_idx > 4 {
                        return Err(format!(
                            "line {line_no}: #INAME dimension index {dim_idx} out of range 1..=4"
                        ));
                    }
                    iname_map.insert(dim_idx, parts[1].to_string());
                    continue;
                }
            }
            if let Some(rest) = body
                .strip_prefix("SPECTRUM")
                .or_else(|| body.strip_prefix("spectrum"))
            {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if let Some(first) = parts.first() {
                    if !first.is_empty() {
                        spectrum = Some((*first).to_string());
                    }
                }
                if header_comments.len() >= MAX_COMMENTS {
                    return Err(format!(
                        "line {line_no}: .peaks header comment count exceeds safety limit ({MAX_COMMENTS})"
                    ));
                }
                header_comments.push(trimmed.to_string());
                continue;
            }
            if header_comments.len() >= MAX_COMMENTS {
                return Err(format!(
                    "line {line_no}: .peaks header comment count exceeds safety limit ({MAX_COMMENTS})"
                ));
            }
            header_comments.push(trimmed.to_string());
            continue;
        }

        let n = ndim.ok_or_else(|| {
            format!("line {line_no}: peak row encountered before '# Number of dimensions N' header")
        })?;
        if peaks.len() >= MAX_PEAK_ENTRIES {
            return Err(format!(
                "line {line_no}: .peaks entry count exceeds safety limit ({MAX_PEAK_ENTRIES})"
            ));
        }

        let (data_part, comment) = split_inline_comment(raw_line);
        let cols: Vec<&str> = data_part.split_whitespace().collect();
        let expected_cols = 2 * n + 6;
        if cols.len() != expected_cols {
            return Err(format!(
                "line {line_no}: expected {expected_cols} columns for {n}D .peaks row, got {}",
                cols.len()
            ));
        }

        let id = cols[0]
            .parse::<u32>()
            .map_err(|e| format!("line {line_no}: invalid peak id {:?}: {e}", cols[0]))?;

        let mut coords = Vec::with_capacity(n);
        for d in 0..n {
            let tok = cols[1 + d];
            let val = tok.parse::<f64>().map_err(|e| {
                format!(
                    "line {line_no}: invalid coordinate on dim {} ({tok:?}): {e}",
                    d + 1
                )
            })?;
            if !val.is_finite() {
                return Err(format!(
                    "line {line_no}: non-finite coordinate on dim {} ({tok:?})",
                    d + 1
                ));
            }
            coords.push(val);
        }

        let base = 1 + n;
        let color_code = cols[base]
            .parse::<i32>()
            .map_err(|e| format!("line {line_no}: invalid color code {:?}: {e}", cols[base]))?;
        let spec_code = cols[base + 1].to_string();
        let volume = cols[base + 2]
            .parse::<f64>()
            .map_err(|e| format!("line {line_no}: invalid volume {:?}: {e}", cols[base + 2]))?;
        if !volume.is_finite() {
            return Err(format!(
                "line {line_no}: non-finite volume {:?}",
                cols[base + 2]
            ));
        }
        let vol_err = cols[base + 3].parse::<f64>().map_err(|e| {
            format!(
                "line {line_no}: invalid volume uncertainty {:?}: {e}",
                cols[base + 3]
            )
        })?;
        if !vol_err.is_finite() || vol_err < 0.0 {
            return Err(format!(
                "line {line_no}: volume uncertainty must be finite and >= 0, got {:?}",
                cols[base + 3]
            ));
        }
        let int_method = cols[base + 4].to_string();

        let assign_base = base + 5;
        let mut assignments = Vec::with_capacity(n);
        for d in 0..n {
            let tok = cols[assign_base + d];
            if tok == "0" || tok == "-" {
                assignments.push(None);
            } else {
                let aid = tok.parse::<u32>().map_err(|e| {
                    format!(
                        "line {line_no}: invalid assignment token on dim {} ({tok:?}): {e}",
                        d + 1
                    )
                })?;
                if aid == 0 {
                    assignments.push(None);
                } else {
                    assignments.push(Some(aid));
                }
            }
        }

        peaks.push(XeasyPeak {
            id,
            coords,
            color_code,
            spec_code,
            volume,
            vol_err,
            int_method,
            assignments,
            comment,
        });
    }

    let n =
        ndim.ok_or_else(|| "missing '# Number of dimensions N' header in .peaks".to_string())?;
    for &dim_idx in iname_map.keys() {
        if dim_idx > n {
            return Err(format!(
                "#INAME dimension index {dim_idx} exceeds declared dimensionality {n}"
            ));
        }
    }
    let axis_names: Vec<String> = (1..=n)
        .map(|d| iname_map.remove(&d).unwrap_or_else(|| format!("w{d}")))
        .collect();

    Ok(XeasyPeakList {
        ndim: n,
        axis_names,
        spectrum,
        header_comments,
        peaks,
    })
}

/// Read an XEASY/CARA `.peaks` file from disk.
pub fn read_xeasy_peaks(path: impl AsRef<Path>) -> Result<XeasyPeakList, String> {
    let meta = fs::metadata(path.as_ref())
        .map_err(|e| format!("failed to stat {}: {e}", path.as_ref().display()))?;
    if meta.len() > MAX_INPUT_BYTES as u64 {
        return Err(format!(
            "XEASY/CARA .peaks file {} exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            path.as_ref().display(),
            meta.len()
        ));
    }
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
    parse_peaks_str(&text).map_err(|e| format!("{} in {}", e, path.as_ref().display()))
}

/// Format an [`XeasyPeakList`] into deterministic XEASY/CARA `.peaks` text.
pub fn format_peaks(list: &XeasyPeakList) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Number of dimensions {}\n", list.ndim));
    for d in 0..list.ndim {
        let name = list.axis_names.get(d).map(String::as_str).unwrap_or("w");
        out.push_str(&format!("#INAME {} {}\n", d + 1, name));
    }
    let has_spectrum_comment = list.header_comments.iter().any(|c| {
        let low = c.trim_start_matches('#').trim().to_ascii_lowercase();
        low.starts_with("spectrum")
    });
    if let Some(spec) = &list.spectrum {
        if !has_spectrum_comment && !spec.trim().is_empty() {
            out.push_str(&format!("#SPECTRUM {}\n", spec.trim()));
        }
    }
    for c in &list.header_comments {
        if c.starts_with('#') {
            out.push_str(c);
        } else {
            out.push_str("# ");
            out.push_str(c);
        }
        out.push('\n');
    }

    for pk in &list.peaks {
        out.push_str(&format!("{:>6}", pk.id));
        for &coord in &pk.coords {
            out.push_str(&format!(" {:>9.4}", coord));
        }
        out.push_str(&format!(
            " {:>2} {:<2} {:>10.3e} {:>10.3e} {:<2}",
            pk.color_code, pk.spec_code, pk.volume, pk.vol_err, pk.int_method
        ));
        for aid in &pk.assignments {
            match aid {
                Some(id) => out.push_str(&format!(" {:>6}", id)),
                None => out.push_str("      0"),
            }
        }
        if let Some(cmt) = &pk.comment {
            if !cmt.is_empty() {
                out.push_str("  # ");
                out.push_str(cmt);
            }
        }
        out.push('\n');
    }
    out
}

/// Write an [`XeasyPeakList`] to disk.
pub fn write_xeasy_peaks(path: impl AsRef<Path>, list: &XeasyPeakList) -> Result<(), String> {
    let text = format_peaks(list);
    fs::write(path.as_ref(), text)
        .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
}

/// Convert an XEASY/CARA [`ProtList`] and optional [`XeasyPeakList`] slice into a [`NefDocument`].
pub fn to_nef_document(
    project_name: &str,
    prot: &ProtList,
    peak_lists: &[XeasyPeakList],
    exp_override: Option<&str>,
) -> Result<NefDocument, String> {
    let ref_data = prot.to_reference()?;
    let atom_map = prot.by_atom_id();
    let seq_map: BTreeMap<i32, String> = ref_data
        .seq_ids
        .iter()
        .zip(ref_data.sequence.iter())
        .map(|(&sid, comp)| (sid, comp.clone()))
        .collect();

    let mut doc = NefDocument::new(project_name);
    doc.molecular_system = NefMolecularSystem::from_reference(&ref_data, "A");

    let mut nef_shifts = Vec::with_capacity(prot.assigned_count());
    for e in &prot.entries {
        let Some(val) = e.shift_ppm else {
            continue;
        };
        let atom = canonical_atom_name(&e.atom_name);
        let res_name = seq_map
            .get(&e.res_seq)
            .cloned()
            .unwrap_or_else(|| "UNK".to_string());
        let (element, isotope_number) = infer_element_and_isotope(&atom);
        nef_shifts.push(NefAssignedShift {
            chain_code: "A".to_string(),
            sequence_code: Some(e.res_seq),
            residue_name: res_name,
            atom_name: atom,
            element,
            isotope_number,
            value: val,
            value_uncertainty: Some(e.shift_err),
        });
    }
    if !nef_shifts.is_empty() {
        doc.shift_lists.push(NefShiftList {
            name: "default".to_string(),
            atom_chem_shift_units: "ppm".to_string(),
            shifts: nef_shifts,
            shift_insertion_codes: BTreeMap::new(),
        });
    }

    for (list_idx, pl) in peak_lists.iter().enumerate() {
        if !(2..=4).contains(&pl.ndim) {
            return Err(format!(
                "peak list {} has unsupported dimension count {}; expected 2..=4",
                list_idx + 1,
                pl.ndim
            ));
        }
        let spec_name = match exp_override {
            Some(e) if !e.trim().is_empty() => normalize_experiment_name(e),
            _ => match &pl.spectrum {
                Some(s) if !s.trim().is_empty() => normalize_experiment_name(s),
                _ => infer_experiment_from_axes(pl.ndim, &pl.axis_names),
            },
        };
        let dims: Vec<NefSpectrumDimension> = (0..pl.ndim)
            .map(|d| {
                let raw_ax = pl
                    .axis_names
                    .get(d)
                    .map(String::as_str)
                    .unwrap_or("1H")
                    .to_ascii_uppercase();
                let (code, freq) = if raw_ax.contains('N') {
                    ("15N", 60.81)
                } else if raw_ax.contains('C') {
                    ("13C", 150.90)
                } else {
                    ("1H", 600.13)
                };
                NefSpectrumDimension::ppm_axis(d + 1, code, freq, d == 0)
            })
            .collect();

        let mut nef_peaks = Vec::with_capacity(pl.peaks.len());
        for (i, pk) in pl.peaks.iter().enumerate() {
            if pk.coords.len() != pl.ndim {
                return Err(format!(
                    "peak list {} peak id {} has {} coordinates, expected {}",
                    list_idx + 1,
                    pk.id,
                    pk.coords.len(),
                    pl.ndim
                ));
            }
            for (d, &v) in pk.coords.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "peak list {} peak id {} has non-finite coordinate on dimension {}",
                        list_idx + 1,
                        pk.id,
                        d + 1
                    ));
                }
            }
            if !pk.volume.is_finite() {
                return Err(format!(
                    "peak list {} peak id {} has non-finite volume",
                    list_idx + 1,
                    pk.id
                ));
            }
            let (comment_height, vol_none, comment_neg) =
                parse_intensity_comment(pk.comment.as_deref());
            let vol = if vol_none || pk.volume == 0.0 {
                None
            } else {
                Some(pk.volume)
            };
            let details = if comment_neg {
                Some("sign=-1".to_string())
            } else {
                pk.comment.clone()
            };
            let mut np = NefPeak::unassigned(
                i + 1,
                pk.id as usize,
                pk.coords.clone(),
                comment_height,
                vol,
                details,
            );
            np.volume_uncertainty = Some(pk.vol_err);
            for (d, aid_opt) in pk.assignments.iter().enumerate().take(pl.ndim) {
                if let Some(aid) = aid_opt {
                    if let Some(entry) = atom_map.get(aid) {
                        np.chain_codes[d] = Some("A".to_string());
                        np.sequence_codes[d] = Some(entry.res_seq);
                        np.residue_names[d] = Some(
                            seq_map
                                .get(&entry.res_seq)
                                .cloned()
                                .unwrap_or_else(|| "UNK".to_string()),
                        );
                        np.atom_names[d] = Some(canonical_atom_name(&entry.atom_name));
                    }
                }
            }
            nef_peaks.push(np);
        }

        doc.peak_lists.push(NefPeakList {
            spectrum_name: spec_name.clone(),
            experiment_classification: None,
            experiment_type: Some(spec_name),
            chemical_shift_list: "default".to_string(),
            dimensions: dims,
            peaks: nef_peaks,
        });
    }

    Ok(doc)
}

/// Convert a [`NefDocument`] into an XEASY/CARA [`ProtList`] and per-spectrum [`XeasyPeakList`]s.
pub fn from_nef_document(doc: &NefDocument) -> Result<(ProtList, Vec<XeasyPeakList>), String> {
    let ref_data = doc.to_reference()?;
    let mut prot = ProtList::from_reference(&ref_data);

    // Override default uncertainties when NEF provides explicit uncertainties.
    if let Some(slist) = doc.shift_lists.first() {
        let mut unc_map: BTreeMap<(i32, String), f64> = BTreeMap::new();
        for sh in &slist.shifts {
            if let (Some(sid), Some(u)) = (sh.sequence_code, sh.value_uncertainty) {
                if u.is_finite() && u >= 0.0 {
                    unc_map.insert((sid, canonical_atom_name(&sh.atom_name)), u);
                }
            }
        }
        for e in &mut prot.entries {
            if let Some(&u) = unc_map.get(&(e.res_seq, canonical_atom_name(&e.atom_name))) {
                e.shift_err = u;
            }
        }
    }

    let lookup_atom_id: BTreeMap<(i32, String), u32> = prot
        .entries
        .iter()
        .map(|e| ((e.res_seq, canonical_atom_name(&e.atom_name)), e.atom_id))
        .collect();

    let mut peak_lists = Vec::with_capacity(doc.peak_lists.len());
    for npl in &doc.peak_lists {
        let ndim = npl.dimensions.len();
        if !(2..=4).contains(&ndim) {
            return Err(format!(
                "NEF spectrum '{}' has unsupported dimension count {ndim}; expected 2..=4",
                npl.spectrum_name
            ));
        }
        let axis_names: Vec<String> = npl.dimensions.iter().map(|d| d.axis_code.clone()).collect();
        let mut peaks = Vec::with_capacity(npl.peaks.len());
        for (i, np) in npl.peaks.iter().enumerate() {
            if np.positions.len() != ndim {
                return Err(format!(
                    "NEF spectrum '{}' peak {} has {} positions, expected {ndim}",
                    npl.spectrum_name,
                    np.peak_id,
                    np.positions.len()
                ));
            }
            let vol = np.volume.or(np.height).unwrap_or(0.0);
            let vol_err = np.volume_uncertainty.unwrap_or(0.0).max(0.0);
            let mut assignments = vec![None; ndim];
            for (d, slot) in assignments.iter_mut().enumerate().take(ndim) {
                if let (Some(sid), Some(atom)) = (
                    np.sequence_codes.get(d).copied().flatten(),
                    np.atom_names.get(d).and_then(|o| o.as_deref()),
                ) {
                    if let Some(&aid) = lookup_atom_id.get(&(sid, canonical_atom_name(atom))) {
                        *slot = Some(aid);
                    }
                }
            }
            let comment = match (np.height, np.volume) {
                (Some(h), Some(_)) => Some(format!("height={:.2}", h.abs())),
                (Some(h), None) => Some(format!("height={:.2}; vol=none", h.abs())),
                (None, _) => np.details.clone(),
            };
            peaks.push(XeasyPeak {
                id: if np.peak_id > 0 {
                    np.peak_id as u32
                } else {
                    (i + 1) as u32
                },
                coords: np.positions.clone(),
                color_code: if vol < 0.0 || np.details.as_deref() == Some("sign=-1") {
                    2
                } else {
                    1
                },
                spec_code: "U".to_string(),
                volume: vol,
                vol_err,
                int_method: "e".to_string(),
                assignments,
                comment,
            });
        }
        peak_lists.push(XeasyPeakList {
            ndim,
            axis_names,
            spectrum: Some(normalize_experiment_name(&npl.spectrum_name)),
            header_comments: Vec::new(),
            peaks,
        });
    }

    Ok((prot, peak_lists))
}

/// Heuristic sniff for XEASY/CARA `.prot` content (used by GUI drag-and-drop).
pub fn looks_like_prot_str(text: &str) -> bool {
    let mut checked = 0usize;
    let mut valid = 0usize;
    for raw in text.lines() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let (data, _) = split_inline_comment(raw);
        let cols: Vec<&str> = data.split_whitespace().collect();
        if cols.len() != 5 {
            return false;
        }
        let ok = cols[0].parse::<u32>().is_ok_and(|id| id >= 1)
            && cols[1].parse::<f64>().is_ok_and(f64::is_finite)
            && cols[2]
                .parse::<f64>()
                .is_ok_and(|e| e.is_finite() && e >= 0.0)
            && cols[3].chars().any(|c| c.is_ascii_alphabetic())
            && cols[4].parse::<i32>().is_ok();
        if !ok {
            return false;
        }
        valid += 1;
        checked += 1;
        if checked >= 5 {
            break;
        }
    }
    valid > 0
}

/// Heuristic sniff for XEASY/CARA `.peaks` content (used by GUI drag-and-drop).
pub fn looks_like_xeasy_peaks_str(text: &str) -> bool {
    for raw in text.lines().take(32) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('#') {
            let low = t.trim_start_matches('#').trim().to_ascii_lowercase();
            if low.starts_with("number of dimensions") {
                return true;
            }
            continue;
        }
        break;
    }
    false
}
