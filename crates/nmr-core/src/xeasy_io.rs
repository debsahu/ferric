//! Clean-room XEASY & CARA `.prot` chemical-shift and 2D/3D/4D `.peaks` list interchange.
//!
//! Provenance: Clean-room original implementation based strictly on:
//! - Bartels, C., Xia, T.-H., Billeter, M., Güntert, P. & Wüthrich, K.,
//!   "The program XEASY for computer-supported NMR spectral analysis of biological
//!   macromolecules", *J. Biomol. NMR* **6** (1995), 1–10.
//! - Openly documented XEASY and CARA `.prot` / `.peaks` ASCII interchange format
//!   specifications (`# Number of dimensions`, `#INAME`, `#SPECTRUM`, generic axis-format
//!   header lines, documented unused integer column between integration method and atom
//!   assignments, continuation lines for ambiguous assignments, magnitude `> 900 ppm`
//!   unassigned chemical-shift sentinel, and `0`/`-` unassigned peak-dimension tokens).
//!
//! Zero proprietary binaries, source code, or parameter files were consulted.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::nef::{
    infer_element_and_isotope, NefAssignedShift, NefDocument, NefMolecularSystem, NefPeak,
    NefPeakList, NefShiftList, NefSpectrumDimension, NefXeasyProtMeta, NefXeasyProtMetaRow,
};
use crate::nmrstar::Reference;
use crate::peaks::Peak;
use crate::priors::ATOMS;

/// Canonical chemical-shift sentinel written for unassigned resonances in `.prot` files.
pub const UNASSIGNED_SHIFT_SENTINEL: f64 = 999.0;

/// Threshold (ppm magnitude) above which a `.prot` chemical shift is treated as unassigned.
pub const UNASSIGNED_SHIFT_THRESHOLD_PPM: f64 = 900.0;

/// Safety limits guarding against oversized or adversarial inputs.
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_PROT_ENTRIES: usize = 500_000;
const MAX_PEAK_ENTRIES: usize = 500_000;
const MAX_ALT_ASSIGNMENTS_PER_PEAK: usize = 10_000;
const MAX_COMMENTS: usize = 10_000;
const MAX_RES_SEQ_SPAN: i64 = 100_000;
const SEQ_COMMENT_PREFIX: &str = "FERRIC-SEQ ";

/// Classified NMR nucleus for a spectral dimension axis label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisNucleus {
    H1,
    N15,
    C13,
    Unknown,
}

/// Classify a spectral dimension label (e.g. `1H`, `HN`, `HC`, `N`, `15N`, `C`, `13C`, `CA`, `w1`)
/// into its NMR-active nucleus without confusing `HN` with `15N` or `HC` with `13C`.
pub fn classify_axis_nucleus(label: &str) -> AxisNucleus {
    let raw = label.trim().to_ascii_uppercase();
    if raw.is_empty() {
        return AxisNucleus::Unknown;
    }
    match raw.as_str() {
        "1H" | "H1" | "H" | "HN" | "HC" | "HA" | "HB" | "HG" | "HD" | "HE" | "HZ" | "HH"
        | "H_ALI" | "H_ARO" | "H_AMIDE" | "H_DIR" | "H_IND" => return AxisNucleus::H1,
        "15N" | "N15" | "N" | "NH" | "N_AMIDE" | "N_IND" => return AxisNucleus::N15,
        "13C" | "C13" | "C" | "CA" | "CB" | "CG" | "CD" | "CE" | "CZ" | "CO" | "C'" | "CAB"
        | "C_ALI" | "C_ARO" => return AxisNucleus::C13,
        _ => {}
    }
    if raw.starts_with("1H") || raw.starts_with("H1") {
        return AxisNucleus::H1;
    }
    if raw.starts_with("15N") || raw.starts_with("N15") {
        return AxisNucleus::N15;
    }
    if raw.starts_with("13C") || raw.starts_with("C13") {
        return AxisNucleus::C13;
    }
    if raw.starts_with('W') && raw[1..].chars().all(|c| c.is_ascii_digit()) {
        return AxisNucleus::Unknown;
    }
    let bytes = raw.as_bytes();
    match bytes[0] {
        b'H' => {
            if bytes.len() == 1
                || bytes[1].is_ascii_digit()
                || matches!(
                    bytes[1],
                    b'_' | b'N' | b'C' | b'A' | b'B' | b'G' | b'D' | b'E' | b'Z' | b'H' | b'I'
                )
            {
                AxisNucleus::H1
            } else {
                AxisNucleus::Unknown
            }
        }
        b'N' => {
            if bytes.len() == 1 || bytes[1].is_ascii_digit() || matches!(bytes[1], b'_' | b'H') {
                AxisNucleus::N15
            } else {
                AxisNucleus::Unknown
            }
        }
        b'C' => {
            if bytes.len() == 1
                || bytes[1].is_ascii_digit()
                || matches!(
                    bytes[1],
                    b'_' | b'A' | b'B' | b'G' | b'D' | b'E' | b'Z' | b'O' | b'\'' | b'H'
                )
            {
                AxisNucleus::C13
            } else {
                AxisNucleus::Unknown
            }
        }
        _ => AxisNucleus::Unknown,
    }
}

/// Strip an optional leading UTF-8 byte-order mark (`\u{feff}`).
#[inline]
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

/// True when a `.prot` chemical shift value is an unassigned sentinel (`|shift| > 900 ppm`).
#[inline]
fn is_unassigned_shift(v: f64) -> bool {
    v.abs() > UNASSIGNED_SHIFT_THRESHOLD_PPM
}

/// Format an `f64` with full precision and no unnecessary trailing zeroes (e.g. `0.0012`, `1000`).
fn format_compact_f64(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    let s = format!("{v:.10}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" {
        format!("{v}")
    } else {
        s.to_string()
    }
}

/// Single chemical-shift row in an XEASY/CARA `.prot` atom list.
///
/// Supported row layouts:
/// - 5 columns: `<atom_id> <shift_ppm> <shift_err> <atom_name> <res_seq>`
/// - 6 columns: `<atom_id> <shift_ppm> <shift_err> <atom_name> <res_seq> <res_name>`
/// - 7 columns: `<atom_id> <shift_ppm> <shift_err> <atom_name> <res_seq> <res_name> <one_letter>`
///
/// A `shift_ppm` value of `None` encodes an unassigned sentinel (`|shift| > 900 ppm`, written as `999.000`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProtEntry {
    /// Positive 1-based atom identifier referenced by `.peaks` assignment columns.
    pub atom_id: u32,
    /// Chemical shift in ppm, or `None` for an unassigned sentinel (`|shift| > 900 ppm`).
    pub shift_ppm: Option<f64>,
    /// Chemical-shift uncertainty in ppm (`>= 0.0`).
    pub shift_err: f64,
    /// Atom name (e.g. `H`, `HN`, `N`, `CA`, `CB`, `C`, `HB2`).
    pub atom_name: String,
    /// Residue sequence number (supports negative cloning-tag numbering).
    pub res_seq: i32,
    /// Optional single-letter chain prefix parsed from chain-prefixed residue tokens (e.g. `A1`).
    pub chain_code: Option<String>,
    /// Optional 3-letter residue name from 6- or 7-column `.prot` files.
    pub res_name: Option<String>,
    /// Optional 1-letter residue code from 7-column `.prot` files.
    pub one_letter: Option<String>,
    /// Optional trailing inline comment (without leading `#`).
    pub comment: Option<String>,
    /// Whether the original inline `#` comment had leading whitespace (`# text` vs `#MAP 403`).
    pub comment_space: bool,
}

/// Parsed XEASY/CARA `.prot` chemical-shift list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProtList {
    pub entries: Vec<ProtEntry>,
    /// Standalone `#` comment lines preserved verbatim (without trailing newline).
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

    /// Number of entries encoded with an unassigned sentinel (`|shift| > 900 ppm`).
    pub fn unassigned_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.shift_ppm.is_none())
            .count()
    }

    /// Detect duplicate `(res_seq, canonical_atom_name)` entries (e.g., `H` and `HN` on the same residue).
    pub fn duplicate_shift_warnings(&self) -> Vec<String> {
        let mut seen: BTreeMap<(i32, String), (u32, String)> = BTreeMap::new();
        let mut warnings = Vec::new();
        for e in &self.entries {
            if e.shift_ppm.is_none() {
                continue;
            }
            let canon = canonical_atom_name(&e.atom_name);
            let key = (e.res_seq, canon.clone());
            if let Some((prev_id, prev_name)) = seen.get(&key) {
                warnings.push(format!(
                    "duplicate shift for residue {} atom '{}' (atom_id {} '{}' duplicates atom_id {} '{}')",
                    e.res_seq, canon, e.atom_id, e.atom_name, prev_id, prev_name
                ));
            } else {
                seen.insert(key, (e.atom_id, e.atom_name.clone()));
            }
        }
        warnings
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
                chain_code: None,
                res_name: None,
                one_letter: None,
                comment: None,
                comment_space: true,
            });
        }

        Self { entries, comments }
    }

    /// Convert this `.prot` list to an [`nmrstar::Reference`](Reference), skipping unassigned
    /// sentinel entries (`|shift| > 900 ppm`) and using row/embedded residue names (or `"UNK"`).
    pub fn to_reference(&self) -> Result<Reference, String> {
        self.to_reference_with_sequence(None)
    }

    /// Convert this `.prot` list to an [`nmrstar::Reference`](Reference), optionally supplying
    /// an explicit `res_seq -> COMP_ID` map (takes precedence over row/embedded names).
    pub fn to_reference_with_sequence(
        &self,
        seq_override: Option<&BTreeMap<i32, String>>,
    ) -> Result<Reference, String> {
        self.to_reference_with_warnings(seq_override)
            .map(|(r, _)| r)
    }

    /// Return distinct chain codes present in this `.prot` list (defaulting unprefixed rows to
    /// `"A"` when at least one row carries an explicit chain prefix).
    pub fn distinct_chains(&self) -> Vec<String> {
        let has_explicit = self.entries.iter().any(|e| e.chain_code.is_some());
        let mut chains = BTreeSet::new();
        for e in &self.entries {
            if let Some(ch) = &e.chain_code {
                let up = ch.trim().to_ascii_uppercase();
                if !up.is_empty() {
                    chains.insert(up);
                }
            } else if has_explicit {
                chains.insert("A".to_string());
            }
        }
        chains.into_iter().collect()
    }

    /// Ensure this `.prot` list contains at most one chain; return an explicit error on
    /// multi-chain input rather than silently dropping or merging chains.
    pub fn ensure_single_chain(&self) -> Result<Option<String>, String> {
        let chains = self.distinct_chains();
        if chains.len() > 1 {
            return Err(format!(
                "multi-chain .prot is not supported (found chains [{}]); split into one .prot per chain before importing",
                chains.join(", ")
            ));
        }
        Ok(chains.into_iter().next())
    }

    /// Convert this `.prot` list to an [`nmrstar::Reference`](Reference) and return explicit
    /// warnings for any unresolved `"UNK"` residues or duplicate `(res_seq, atom)` shifts.
    ///
    /// Residue names inside the `.prot` file (row column 6 or embedded `# FERRIC-SEQ`) ALWAYS
    /// take precedence over `seq_override`. `seq_override` is only consulted to fill missing
    /// residue names, never adds extra residues not present in `.prot`, and warns on conflicts.
    pub fn to_reference_with_warnings(
        &self,
        seq_override: Option<&BTreeMap<i32, String>>,
    ) -> Result<(Reference, Vec<String>), String> {
        self.ensure_single_chain()?;
        let mut seq_map = self.embedded_sequence_map();
        for e in &self.entries {
            if let Some(rn) = &e.res_name {
                let up = rn.trim().to_ascii_uppercase();
                if !up.is_empty() && up != "UNK" {
                    seq_map.insert(e.res_seq, up);
                }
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

        let mut warnings = self.duplicate_shift_warnings();
        if let Some(ov) = seq_override {
            let mut filled = 0usize;
            for &sid in &seen_sids {
                if let Some(ov_name) = ov.get(&sid) {
                    let ov_up = ov_name.trim().to_ascii_uppercase();
                    if ov_up.is_empty() || ov_up == "UNK" {
                        continue;
                    }
                    if let Some(file_name) = seq_map.get(&sid) {
                        if file_name != &ov_up {
                            warnings.push(format!(
                                "residue {sid} name conflict: kept .prot '{file_name}' over provided sequence '{ov_up}'"
                            ));
                        }
                    } else {
                        seq_map.insert(sid, ov_up);
                        filled += 1;
                    }
                }
            }
            if filled > 0 {
                warnings.push(format!(
                    "filled {filled} missing residue name(s) from provided sequence"
                ));
            }
        }

        let seq_ids: Vec<i32> = (lo..=hi).collect();
        let mut unk_count = 0usize;
        let sequence: Vec<String> = seq_ids
            .iter()
            .map(|sid| {
                seq_map.get(sid).cloned().unwrap_or_else(|| {
                    unk_count += 1;
                    "UNK".to_string()
                })
            })
            .collect();

        if unk_count > 0 {
            warnings.push(format!(
                "{unk_count} of {} residue(s) have unknown type 'UNK' (supply --seq or 6/7-column .prot with residue names)",
                sequence.len()
            ));
        }

        let mut ref_data = Reference::new(sequence, seq_ids);
        for e in &self.entries {
            let Some(val) = e.shift_ppm else {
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

        Ok((ref_data, warnings))
    }

    /// Build a lookup map `atom_id -> &ProtEntry` for resolving `.peaks` assignments.
    pub fn by_atom_id(&self) -> BTreeMap<u32, &ProtEntry> {
        self.entries.iter().map(|e| (e.atom_id, e)).collect()
    }

    /// Carry over original `.prot` metadata (atom IDs, chain prefix, residue names, uncertainties,
    /// comments, and matching unassigned `999.000` rows) onto a `ProtList` built from current
    /// project shifts (`pred_ref` or `reference`), never replacing current shifts or sequence.
    pub fn merge_metadata_from(&mut self, loaded: &ProtList) {
        let mut by_key: BTreeMap<(i32, String), &ProtEntry> = BTreeMap::new();
        for e in &loaded.entries {
            by_key
                .entry((e.res_seq, canonical_atom_name(&e.atom_name)))
                .or_insert(e);
        }
        let mut used_ids: BTreeSet<u32> = BTreeSet::new();
        let mut assigned_keys: BTreeSet<(i32, String)> = BTreeSet::new();
        let mut res_set: BTreeSet<i32> = BTreeSet::new();
        let mut matched_flags = vec![false; self.entries.len()];
        for (i, e) in self.entries.iter_mut().enumerate() {
            let key = (e.res_seq, canonical_atom_name(&e.atom_name));
            assigned_keys.insert(key.clone());
            res_set.insert(e.res_seq);
            if let Some(orig) = by_key.get(&key) {
                if orig.atom_id >= 1 && !used_ids.contains(&orig.atom_id) {
                    e.atom_id = orig.atom_id;
                    used_ids.insert(orig.atom_id);
                    matched_flags[i] = true;
                }
                if e.atom_name != orig.atom_name {
                    e.atom_name = orig.atom_name.clone();
                }
                if e.chain_code.is_none() {
                    e.chain_code = orig.chain_code.clone();
                }
                if e.res_name.is_none() {
                    e.res_name = orig.res_name.clone();
                }
                if e.one_letter.is_none() {
                    e.one_letter = orig.one_letter.clone();
                }
                e.shift_err = orig.shift_err;
                if e.comment.is_none() {
                    e.comment = orig.comment.clone();
                    e.comment_space = orig.comment_space;
                }
            }
        }
        // Reserve every atom_id that appeared anywhere in `loaded` so newly added atoms can
        // never steal the ID of an old dropped atom (R4 B1).
        let reserved_orig_ids: BTreeSet<u32> = loaded.entries.iter().map(|e| e.atom_id).collect();
        let mut next_id = self
            .entries
            .iter()
            .map(|e| e.atom_id)
            .chain(used_ids.iter().copied())
            .chain(reserved_orig_ids.iter().copied())
            .max()
            .unwrap_or(0)
            + 1;
        for (i, e) in self.entries.iter_mut().enumerate() {
            if matched_flags[i] {
                continue;
            }
            if e.atom_id == 0
                || used_ids.contains(&e.atom_id)
                || reserved_orig_ids.contains(&e.atom_id)
            {
                while used_ids.contains(&next_id) || reserved_orig_ids.contains(&next_id) {
                    next_id += 1;
                }
                e.atom_id = next_id;
                next_id += 1;
            }
            used_ids.insert(e.atom_id);
        }
        // Carry over unassigned 999.000 rows belonging to residues in the current protein.
        for orig in &loaded.entries {
            if orig.shift_ppm.is_some() || !res_set.contains(&orig.res_seq) {
                continue;
            }
            let key = (orig.res_seq, canonical_atom_name(&orig.atom_name));
            if assigned_keys.contains(&key) {
                continue;
            }
            let atom_id = if orig.atom_id >= 1 && !used_ids.contains(&orig.atom_id) {
                orig.atom_id
            } else {
                while used_ids.contains(&next_id) {
                    next_id += 1;
                }
                let id = next_id;
                next_id += 1;
                id
            };
            used_ids.insert(atom_id);
            assigned_keys.insert(key);
            let mut row = orig.clone();
            row.atom_id = atom_id;
            self.entries.push(row);
        }
        self.entries.sort_by_key(|e| (e.res_seq, e.atom_id));
    }
}

/// Carry over original `.peaks` metadata (assignments, continuations, unused integer, integration
/// method, spectrum code, volume uncertainty, trailing int, and inline comments) onto peak lists
/// generated from the current `peaks` slice. Added peaks keep fresh rows; deleted peaks stay omitted.
pub fn merge_peak_list_metadata(current: &mut [XeasyPeakList], loaded: &[XeasyPeakList]) {
    let round_ppm = |v: f64| -> i64 { (v * 1000.0).round() as i64 };
    type PeakKey = (String, i64, i64, Option<i64>, Option<i64>);
    let mut by_key: BTreeMap<PeakKey, &XeasyPeak> = BTreeMap::new();
    for list in loaded {
        if let Ok(conv) = list.to_peaks(None) {
            for (pk, orig) in conv.iter().zip(&list.peaks) {
                let key = (
                    normalize_experiment_name(&pk.exp),
                    round_ppm(pk.h),
                    round_ppm(pk.n),
                    pk.c.map(round_ppm),
                    pk.h2.map(round_ppm),
                );
                by_key.entry(key).or_insert(orig);
            }
        }
    }
    for list in current.iter_mut() {
        let Ok(conv) = list.to_peaks(None) else {
            continue;
        };
        for (pk, target) in conv.iter().zip(list.peaks.iter_mut()) {
            let key = (
                normalize_experiment_name(&pk.exp),
                round_ppm(pk.h),
                round_ppm(pk.n),
                pk.c.map(round_ppm),
                pk.h2.map(round_ppm),
            );
            if let Some(orig) = by_key.get(&key) {
                target.assignments = orig.assignments.clone();
                target.text_assignments = orig.text_assignments.clone();
                target.alt_assignments = orig.alt_assignments.clone();
                target.unused_int = orig.unused_int;
                target.int_method = orig.int_method.clone();
                target.spec_code = orig.spec_code.clone();
                target.vol_err = orig.vol_err;
                target.trailing_int = orig.trailing_int;
                target.comment = orig.comment.clone();
                target.comment_space = orig.comment_space;
            }
        }
    }
}

/// Alternative (ambiguous) assignment tuple parsed from a continuation line following a peak row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XeasyAltAssignment {
    /// Per-dimension `.prot` atom IDs (`None` encodes `0` or `-`).
    pub assignments: Vec<Option<u32>>,
    /// Optional inline comment/tags on the continuation line (e.g. `VC 0 #QU 0.85 #SUP 0.90`).
    pub comment: Option<String>,
    /// Whether the original inline `#` comment had leading whitespace (`# text` vs `#VC 0.479`).
    pub comment_space: bool,
}

/// Single peak row in an XEASY/CARA 2D/3D/4D `.peaks` list.
///
/// Documented layout (Bartels et al. 1995):
/// `<id> <coord_1..N> <color> <spec_code> <volume> <vol_err> <int_method> <unused_int> <assign_1..N> [# comment]`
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
    /// Documented unused integer column between `int_method` and assignment atom numbers (default `0`).
    pub unused_int: i32,
    /// Per-dimension `.prot` atom IDs (`None` encodes `0` or `-`).
    pub assignments: Vec<Option<u32>>,
    /// Optional per-dimension text assignment tokens (e.g. `H.A2`, `N.A4`) when input uses labels.
    pub text_assignments: Vec<Option<String>>,
    /// Optional trailing integer token from 3rd-party trailing-zero rows (e.g. `Some(0)`).
    pub trailing_int: Option<i32>,
    /// Additional ambiguous assignment tuples parsed from continuation lines.
    pub alt_assignments: Vec<XeasyAltAssignment>,
    /// Optional trailing inline comment (without leading `#`).
    pub comment: Option<String>,
    /// Whether the original inline `#` comment had leading whitespace (`# text` vs `#MAP 403`).
    pub comment_space: bool,
}

/// Parsed XEASY/CARA 2D/3D/4D `.peaks` list.
#[derive(Clone, Debug, PartialEq)]
pub struct XeasyPeakList {
    /// Number of spectral dimensions (`2..=4`).
    pub ndim: usize,
    /// Axis names indexed `0..ndim` (from `#INAME d NAME`, generic `*FORMAT` header, or `#SPECTRUM`).
    pub axis_names: Vec<String>,
    /// Optional case-sensitive compact axis-format code (e.g. `NhH`, `ChH`, `hCH`, `HhC`),
    /// where uppercase `H` denotes the direct proton attached to the heavy atom and lowercase `h`
    /// denotes the indirect proton.
    pub axis_format_code: Option<String>,
    /// Optional explicit 0-based index of the direct/acquired proton dimension (e.g. from NEF `is_acquisition`).
    pub direct_proton_dim: Option<usize>,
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
                    (
                        sign_f * v.abs(),
                        Some(format!("height={}", format_compact_f64(h.abs()))),
                    )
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
                        Some(format!("height={}; vol=none", format_compact_f64(h.abs()))),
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
                unused_int: 0,
                assignments: vec![None; ndim],
                text_assignments: vec![None; ndim],
                trailing_int: None,
                alt_assignments: Vec::new(),
                comment_space: nef_comment_has_space(comment.as_deref()),
                comment,
            });
        }

        Ok(Self {
            ndim,
            axis_names,
            axis_format_code: None,
            direct_proton_dim: Some(0),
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

    /// Convert this `.peaks` list into flat [`Peak`] entries, permuting coordinates according
    /// to `#INAME`, case-sensitive compact format codes (e.g. `NhH`, `ChH`, `hCH`, `HhC`),
    /// `#SPECTRUM` axis labels, or explicit `axes_override`.
    ///
    /// Returns an explicit error if the axis mapping is ambiguous/unknown without `--axes` or
    /// if coordinates fall outside physical chemical-shift ranges for the assumed nuclei.
    pub fn to_peaks(&self, exp_override: Option<&str>) -> Result<Vec<Peak>, String> {
        self.to_peaks_with_axes(exp_override, None)
    }

    /// Convert this `.peaks` list into flat [`Peak`] entries with optional explicit `--exp` and
    /// `--axes` overrides (accepting either comma-separated labels or a compact case-sensitive
    /// format code such as `NhH`).
    pub fn to_peaks_with_axes(
        &self,
        exp_override: Option<&str>,
        axes_override: Option<&[String]>,
    ) -> Result<Vec<Peak>, String> {
        if !(2..=4).contains(&self.ndim) {
            return Err(format!(
                "invalid dimension count {}; expected 2..=4",
                self.ndim
            ));
        }
        let explicit_exp = exp_override
            .filter(|e| !e.trim().is_empty())
            .map(normalize_experiment_name);
        let spec_exp = self
            .spectrum
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(normalize_experiment_name);

        let (eff_axes, eff_compact, eff_direct_hint) = if let Some(ov) = axes_override {
            if ov.len() == 1 && is_compact_format_code(&ov[0]) && ov[0].len() == self.ndim {
                let expanded: Vec<String> = ov[0].chars().map(|c| c.to_string()).collect();
                (expanded, Some(ov[0].clone()), None)
            } else if ov.len() == self.ndim {
                (ov.to_vec(), None, None)
            } else {
                return Err(format!(
                    "--axes specified {} label(s) ({ov:?}), expected {} for {}D .peaks",
                    ov.len(),
                    self.ndim,
                    self.ndim
                ));
            }
        } else {
            (
                self.axis_names.clone(),
                self.axis_format_code.clone(),
                self.direct_proton_dim,
            )
        };

        let nuclei = resolve_nuclei(self.ndim, &eff_axes, eff_compact.as_deref());
        let all_known = nuclei.iter().all(|&nuc| nuc != AxisNucleus::Unknown);
        if !all_known {
            return Err(format!(
                "cannot determine nucleus order for {}D .peaks with axis labels {:?}; pass explicit --axes (e.g. --axes N,h,H or --axes 13C,15N,1H)",
                self.ndim, eff_axes
            ));
        }

        let exp = if let Some(e) = explicit_exp {
            e
        } else if let Some(s) = spec_exp {
            s
        } else {
            infer_experiment_from_nuclei(&nuclei)?
        };

        let perm = resolve_axis_permutation(
            self.ndim,
            &eff_axes,
            eff_compact.as_deref(),
            eff_direct_hint,
            &nuclei,
            &exp,
        )?;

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
                validate_shift_range(pk.id, d, v, nuclei[d])?;
            }
            if !pk.volume.is_finite() {
                return Err(format!("peak id {} has non-finite volume", pk.id));
            }

            let meta = parse_peak_comment_meta(pk.comment.as_deref());
            let sign = if pk.volume < 0.0 || meta.sign_neg {
                -1
            } else {
                1
            };
            let volume = if meta.vol_none || pk.volume == 0.0 {
                None
            } else {
                Some(pk.volume.abs())
            };
            let height = meta.height;

            let (h, n, c, h2) = apply_axis_mapping(&perm, &exp, &pk.coords);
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

/// Parse a CLI `--axes` specification (either comma-separated labels like `N,h,H` or a
/// compact case-sensitive format code like `NhH`).
pub fn parse_axes_spec(spec: &str) -> Vec<String> {
    let trimmed = spec.trim();
    if trimmed.contains(',') {
        trimmed
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else if trimmed.contains(char::is_whitespace) {
        trimmed.split_whitespace().map(str::to_string).collect()
    } else {
        vec![trimmed.to_string()]
    }
}

fn is_compact_format_code(tok: &str) -> bool {
    let len = tok.len();
    (2..=4).contains(&len)
        && tok
            .bytes()
            .all(|b| matches!(b, b'H' | b'h' | b'N' | b'n' | b'C' | b'c'))
}

fn resolve_nuclei(
    ndim: usize,
    axis_names: &[String],
    compact_code: Option<&str>,
) -> Vec<AxisNucleus> {
    if let Some(code) = compact_code {
        if code.len() == ndim && is_compact_format_code(code) {
            return code
                .bytes()
                .map(|b| match b {
                    b'H' | b'h' => AxisNucleus::H1,
                    b'N' | b'n' => AxisNucleus::N15,
                    b'C' | b'c' => AxisNucleus::C13,
                    _ => AxisNucleus::Unknown,
                })
                .collect();
        }
    }
    (0..ndim)
        .map(|d| {
            axis_names
                .get(d)
                .map(|s| classify_axis_nucleus(s))
                .unwrap_or(AxisNucleus::Unknown)
        })
        .collect()
}

fn validate_shift_range(
    peak_id: u32,
    dim_idx: usize,
    val: f64,
    nuc: AxisNucleus,
) -> Result<(), String> {
    match nuc {
        AxisNucleus::H1 if !(-5.0..=20.0).contains(&val) => Err(format!(
            "peak id {peak_id} dim {} value {val} ppm is outside physical 1H range [-5, 20] ppm; check axis order or pass --axes",
            dim_idx + 1
        )),
        AxisNucleus::N15 if !(0.0..=300.0).contains(&val) => Err(format!(
            "peak id {peak_id} dim {} value {val} ppm is outside physical 15N range [0, 300] ppm; check axis order or pass --axes",
            dim_idx + 1
        )),
        AxisNucleus::C13 if !(-20.0..=250.0).contains(&val) => Err(format!(
            "peak id {peak_id} dim {} value {val} ppm is outside physical 13C range [-20, 250] ppm; check axis order or pass --axes",
            dim_idx + 1
        )),
        _ => Ok(()),
    }
}

enum AxisMapping {
    Mapped {
        h: usize,
        n: Option<usize>,
        c: Option<usize>,
        h2: Option<usize>,
        mirror_n_to_c: bool,
        mirror_c_to_h2: bool,
    },
}

fn infer_experiment_from_nuclei(nuclei: &[AxisNucleus]) -> Result<String, String> {
    let nh = nuclei.iter().filter(|&&x| x == AxisNucleus::H1).count();
    let nn = nuclei.iter().filter(|&&x| x == AxisNucleus::N15).count();
    let nc = nuclei.iter().filter(|&&x| x == AxisNucleus::C13).count();
    match (nuclei.len(), nh, nn, nc) {
        (2, 1, 1, 0) => Ok("HSQC".to_string()),
        (2, 1, 0, 1) => Ok("C13HSQC".to_string()),
        (3, 1, 1, 1) => Ok("HNCA".to_string()),
        (3, 2, 1, 0) => Ok("NOESY15N".to_string()),
        (3, 2, 0, 1) => Ok("NOESY13C".to_string()),
        (4, 2, 1, 1) => Ok("NOESY4D".to_string()),
        _ => Err(format!(
            "unsupported or ambiguous nucleus composition ({nh}x1H, {nn}x15N, {nc}x13C) for {}D .peaks; specify --exp and --axes",
            nuclei.len()
        )),
    }
}

/// Select the direct proton dimension strictly from explicit metadata, case-sensitive compact
/// format code (`H` vs `h`), or unambiguous `#INAME` cues (`HN`/`HC` or uppercase `H` vs lowercase `h`).
/// Never treats positional column names like `H1` as direct; errors cleanly when ambiguous.
fn select_direct_proton(
    ndim: usize,
    axis_names: &[String],
    compact_code: Option<&str>,
    direct_hint: Option<usize>,
    h_indices: &[usize],
) -> Result<usize, String> {
    if h_indices.len() == 1 {
        return Ok(h_indices[0]);
    }
    if let Some(hint) = direct_hint {
        if h_indices.contains(&hint) {
            return Ok(hint);
        }
    }
    if let Some(code) = compact_code {
        if code.len() == ndim && is_compact_format_code(code) {
            let bytes = code.as_bytes();
            let upper_h: Vec<usize> = h_indices
                .iter()
                .copied()
                .filter(|&i| bytes[i] == b'H')
                .collect();
            if upper_h.len() == 1 {
                return Ok(upper_h[0]);
            }
        }
    }
    let explicit_dir: Vec<usize> = h_indices
        .iter()
        .copied()
        .filter(|&i| {
            let up = axis_names
                .get(i)
                .map(|s| s.to_ascii_uppercase())
                .unwrap_or_default();
            matches!(up.as_str(), "HN" | "HC" | "H_DIR" | "H_AMIDE")
        })
        .collect();
    if explicit_dir.len() == 1 {
        return Ok(explicit_dir[0]);
    }
    let upper_lbl: Vec<usize> = h_indices
        .iter()
        .copied()
        .filter(|&i| {
            axis_names
                .get(i)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| c == 'H')
        })
        .collect();
    let lower_lbl: Vec<usize> = h_indices
        .iter()
        .copied()
        .filter(|&i| {
            axis_names
                .get(i)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| c == 'h')
        })
        .collect();
    if upper_lbl.len() == 1 && lower_lbl.len() == h_indices.len() - 1 {
        return Ok(upper_lbl[0]);
    }
    Err(format!(
        "ambiguous direct vs indirect proton axes in {:?} (compact format code {:?}); pass --axes with explicit case or HN/HC label (e.g. --axes N,h,H)",
        axis_names, compact_code
    ))
}

fn resolve_axis_permutation(
    ndim: usize,
    axis_names: &[String],
    compact_code: Option<&str>,
    direct_hint: Option<usize>,
    nuclei: &[AxisNucleus],
    exp: &str,
) -> Result<AxisMapping, String> {
    let h_idx: Vec<usize> = nuclei
        .iter()
        .enumerate()
        .filter(|(_, &x)| x == AxisNucleus::H1)
        .map(|(i, _)| i)
        .collect();
    let n_idx: Vec<usize> = nuclei
        .iter()
        .enumerate()
        .filter(|(_, &x)| x == AxisNucleus::N15)
        .map(|(i, _)| i)
        .collect();
    let c_idx: Vec<usize> = nuclei
        .iter()
        .enumerate()
        .filter(|(_, &x)| x == AxisNucleus::C13)
        .map(|(i, _)| i)
        .collect();

    match (ndim, h_idx.len(), n_idx.len(), c_idx.len()) {
        (2, 1, 1, 0) => Ok(AxisMapping::Mapped {
            h: h_idx[0],
            n: Some(n_idx[0]),
            c: None,
            h2: None,
            mirror_n_to_c: false,
            mirror_c_to_h2: false,
        }),
        (2, 1, 0, 1) => Ok(AxisMapping::Mapped {
            h: h_idx[0],
            n: None,
            c: Some(c_idx[0]),
            h2: None,
            mirror_n_to_c: false,
            mirror_c_to_h2: false,
        }),
        (3, 1, 1, 1) => Ok(AxisMapping::Mapped {
            h: h_idx[0],
            n: Some(n_idx[0]),
            c: Some(c_idx[0]),
            h2: None,
            mirror_n_to_c: false,
            mirror_c_to_h2: false,
        }),
        (3, 2, 1, 0) => {
            let h_dir = select_direct_proton(ndim, axis_names, compact_code, direct_hint, &h_idx)?;
            let h_ind = if h_idx[0] == h_dir {
                h_idx[1]
            } else {
                h_idx[0]
            };
            if matches!(exp, "HNCAHA" | "HBHACONH") {
                Ok(AxisMapping::Mapped {
                    h: h_dir,
                    n: Some(n_idx[0]),
                    c: Some(h_ind),
                    h2: None,
                    mirror_n_to_c: false,
                    mirror_c_to_h2: false,
                })
            } else if exp == "HCCCONH" {
                Ok(AxisMapping::Mapped {
                    h: h_dir,
                    n: Some(n_idx[0]),
                    c: Some(h_ind),
                    h2: Some(h_ind),
                    mirror_n_to_c: false,
                    mirror_c_to_h2: false,
                })
            } else {
                Ok(AxisMapping::Mapped {
                    h: h_dir,
                    n: Some(n_idx[0]),
                    c: None,
                    h2: Some(h_ind),
                    mirror_n_to_c: false,
                    mirror_c_to_h2: false,
                })
            }
        }
        (3, 2, 0, 1) => {
            let h_dir = select_direct_proton(ndim, axis_names, compact_code, direct_hint, &h_idx)?;
            let h_ind = if h_idx[0] == h_dir {
                h_idx[1]
            } else {
                h_idx[0]
            };
            let mirror = matches!(exp, "HCCHTOCSY" | "HCCHCOSY" | "AROM_HCCH_TOCSY");
            Ok(AxisMapping::Mapped {
                h: h_dir,
                n: None,
                c: Some(c_idx[0]),
                h2: Some(h_ind),
                mirror_n_to_c: mirror,
                mirror_c_to_h2: false,
            })
        }
        (4, 2, 1, 1) => {
            let h_dir = select_direct_proton(ndim, axis_names, compact_code, direct_hint, &h_idx)?;
            let h_ind = if h_idx[0] == h_dir {
                h_idx[1]
            } else {
                h_idx[0]
            };
            Ok(AxisMapping::Mapped {
                h: h_dir,
                n: Some(n_idx[0]),
                c: Some(c_idx[0]),
                h2: Some(h_ind),
                mirror_n_to_c: false,
                mirror_c_to_h2: false,
            })
        }
        _ => Err(format!(
            "cannot map {}D axis labels {:?} ({}x1H, {}x15N, {}x13C) for experiment '{exp}'; pass explicit --axes",
            ndim,
            axis_names,
            h_idx.len(),
            n_idx.len(),
            c_idx.len()
        )),
    }
}

fn apply_axis_mapping(
    perm: &AxisMapping,
    _exp: &str,
    coords: &[f64],
) -> (f64, f64, Option<f64>, Option<f64>) {
    match perm {
        AxisMapping::Mapped {
            h,
            n,
            c,
            h2,
            mirror_n_to_c,
            mirror_c_to_h2,
        } => {
            let hv = coords[*h];
            let cv = c.map(|i| coords[i]);
            let nv = match n {
                Some(i) => coords[*i],
                None if *mirror_n_to_c => cv.unwrap_or(0.0),
                None => 0.0,
            };
            let h2v = match h2 {
                Some(i) => Some(coords[*i]),
                None if *mirror_c_to_h2 => cv,
                None => None,
            };
            (hv, nv, cv, h2v)
        }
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
    let strictly_3d = matches!(
        exp,
        "NOESY15N"
            | "HCCCONH"
            | "NOESY13C"
            | "HCCHTOCSY"
            | "HCCHCOSY"
            | "AROM_HCCH_TOCSY"
            | "HNCAHA"
            | "HBHACONH"
    );
    if exp == "NOESY4D" || (!strictly_3d && peaks.iter().any(|p| p.c.is_some() && p.h2.is_some())) {
        return (
            4,
            vec![
                "1H".to_string(),
                "15N".to_string(),
                "13C".to_string(),
                "1H".to_string(),
            ],
        );
    }

    match exp {
        "HSQC" | "HIS_LR_N15HMQC" | "TRP_IND_N15HSQC" => {
            (2, vec!["1H".to_string(), "15N".to_string()])
        }
        "C13HSQC" | "AROM_C13HSQC" => (2, vec!["1H".to_string(), "13C".to_string()]),
        "NOESY15N" | "HCCCONH" | "HNCAHA" | "HBHACONH" => (
            3,
            vec!["1H".to_string(), "15N".to_string(), "1H".to_string()],
        ),
        "NOESY13C" | "HCCHTOCSY" | "HCCHCOSY" | "AROM_HCCH_TOCSY" => (
            3,
            vec!["1H".to_string(), "13C".to_string(), "1H".to_string()],
        ),
        _ => {
            if peaks.iter().any(|p| p.c.is_some() || p.h2.is_some()) {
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

struct PeakCommentMeta {
    height: Option<f64>,
    vol_none: bool,
    sign_neg: bool,
    method: Option<String>,
    spec_code: Option<String>,
    color_code: Option<i32>,
    unused_int: Option<i32>,
    user_parts: Vec<String>,
}

fn parse_peak_comment_meta(comment: Option<&str>) -> PeakCommentMeta {
    let mut meta = PeakCommentMeta {
        height: None,
        vol_none: false,
        sign_neg: false,
        method: None,
        spec_code: None,
        color_code: None,
        unused_int: None,
        user_parts: Vec::new(),
    };
    let Some(c) = comment else {
        return meta;
    };
    for part in c.split(';').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some(val_s) = part.strip_prefix("height=") {
            if let Ok(v) = val_s.trim().parse::<f64>() {
                if v.is_finite() {
                    meta.height = Some(v);
                    continue;
                }
            }
        } else if part.eq_ignore_ascii_case("vol=none") {
            meta.vol_none = true;
            continue;
        } else if part.eq_ignore_ascii_case("sign=-1") {
            meta.sign_neg = true;
            continue;
        } else if let Some(m) = part.strip_prefix("method=") {
            if !m.trim().is_empty() {
                meta.method = Some(m.trim().to_string());
                continue;
            }
        } else if let Some(sc) = part.strip_prefix("spec=") {
            if !sc.trim().is_empty() {
                meta.spec_code = Some(sc.trim().to_string());
                continue;
            }
        } else if let Some(cc) = part.strip_prefix("color=") {
            if let Ok(v) = cc.trim().parse::<i32>() {
                meta.color_code = Some(v);
                continue;
            }
        } else if let Some(ui) = part.strip_prefix("unused=") {
            if let Ok(v) = ui.trim().parse::<i32>() {
                meta.unused_int = Some(v);
                continue;
            }
        }
        meta.user_parts.push(part.to_string());
    }
    meta
}

fn split_inline_comment_with_space(line: &str) -> (&str, Option<String>, bool) {
    match line.split_once('#') {
        Some((data, cmt)) => {
            let has_space = cmt.chars().next().is_none_or(char::is_whitespace);
            let trimmed = cmt.trim();
            let opt = (!trimmed.is_empty()).then(|| trimmed.to_string());
            (data, opt, has_space)
        }
        None => (line, None, true),
    }
}

fn split_inline_comment(line: &str) -> (&str, Option<String>) {
    let (data, opt, _) = split_inline_comment_with_space(line);
    (data, opt)
}

/// Generate unique deterministic filenames for one or more exported `.peaks` lists so
/// lists sharing the same experiment name never overwrite each other.
pub fn unique_peak_list_filenames(lists: &[XeasyPeakList], stem: &str, ext: &str) -> Vec<String> {
    let clean_ext = ext.trim().trim_start_matches('.');
    let clean_ext = if clean_ext.is_empty() {
        "peaks"
    } else {
        clean_ext
    };
    let clean_stem = if stem.trim().is_empty() {
        "peaks"
    } else {
        stem.trim()
    };

    let labels: Vec<String> = lists
        .iter()
        .enumerate()
        .map(|(i, pl)| {
            let raw = pl
                .spectrum
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("spec{}", i + 1));
            raw.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        })
        .collect();

    let mut total_counts: BTreeMap<String, usize> = BTreeMap::new();
    for lbl in &labels {
        *total_counts.entry(lbl.clone()).or_insert(0) += 1;
    }

    let mut next_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::with_capacity(lists.len());
    for lbl in labels {
        let count = total_counts.get(&lbl).copied().unwrap_or(1);
        let candidate = if count == 1 {
            format!("{clean_stem}_{lbl}.{clean_ext}")
        } else {
            let n = next_idx.entry(lbl.clone()).or_insert(0);
            *n += 1;
            format!("{clean_stem}_{lbl}_{n}.{clean_ext}")
        };
        let mut final_name = candidate;
        if used.contains(&final_name) {
            let mut k = 2usize;
            loop {
                let alt = format!("{clean_stem}_{lbl}_{k}.{clean_ext}");
                if !used.contains(&alt) {
                    final_name = alt;
                    break;
                }
                k += 1;
            }
        }
        used.insert(final_name.clone());
        out.push(final_name);
    }
    out
}

/// Parse an XEASY/CARA `.prot` chemical-shift list from text (5-, 6-, or 7-column rows).
pub fn parse_prot_str(text: &str) -> Result<ProtList, String> {
    let text = strip_bom(text);
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "XEASY/CARA .prot input exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            text.len()
        ));
    }

    let mut entries = Vec::new();
    let mut comments = Vec::new();
    let mut seen_ids: BTreeMap<u32, usize> = BTreeMap::new();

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

        let (data_part, comment, comment_space) = split_inline_comment_with_space(raw_line);
        let cols: Vec<&str> = data_part.split_whitespace().collect();
        if !(5..=7).contains(&cols.len()) {
            return Err(format!(
                "line {line_no}: expected 5, 6, or 7 columns in .prot row (atom_id shift_ppm shift_err atom_name res_seq [res_name [one_letter]]), got {}",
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
        if let Some(&prev_line) = seen_ids.get(&atom_id) {
            return Err(format!(
                "line {line_no}: duplicate atom_id {atom_id} in .prot (first seen on line {prev_line})"
            ));
        }
        seen_ids.insert(atom_id, line_no);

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

        let (chain_code, res_seq) = parse_prot_res_seq(cols[4]).map_err(|e| {
            format!(
                "line {line_no}: invalid residue sequence number {:?}: {e}",
                cols[4]
            )
        })?;

        let res_name = cols.get(5).map(|s| s.to_ascii_uppercase());
        let one_letter = cols.get(6).map(|s| s.to_string());

        entries.push(ProtEntry {
            atom_id,
            shift_ppm,
            shift_err,
            atom_name,
            res_seq,
            chain_code,
            res_name,
            one_letter,
            comment,
            comment_space,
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
        let res_tok = match &e.chain_code {
            Some(ch) if !ch.is_empty() => format!("{ch}{}", e.res_seq),
            _ => e.res_seq.to_string(),
        };
        out.push_str(&format!(
            "{:>6} {:>9.3} {:>7.3} {:<6} {:>5}",
            e.atom_id, shift, e.shift_err, e.atom_name, res_tok
        ));
        if let Some(rn) = &e.res_name {
            out.push_str(&format!(" {:<4}", rn));
            if let Some(ol) = &e.one_letter {
                out.push_str(&format!(" {ol}"));
            }
        }
        if let Some(cmt) = &e.comment {
            if !cmt.is_empty() {
                push_inline_comment(&mut out, cmt, e.comment_space);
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

fn parse_assignment_token(tok: &str) -> Result<(Option<u32>, Option<String>), String> {
    if tok == "0" || tok == "-" {
        return Ok((None, None));
    }
    if let Ok(aid) = tok.parse::<u32>() {
        return Ok((if aid == 0 { None } else { Some(aid) }, None));
    }
    if tok.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return Ok((None, Some(tok.to_string())));
    }
    Err(format!("invalid assignment token {tok:?}"))
}

fn parse_strict_int_assignment_token(tok: &str) -> Result<Option<u32>, String> {
    if tok == "0" || tok == "-" {
        return Ok(None);
    }
    let aid = tok
        .parse::<u32>()
        .map_err(|e| format!("invalid continuation assignment token {tok:?}: {e}"))?;
    Ok(if aid == 0 { None } else { Some(aid) })
}

/// Parse an XEASY/CARA 2D/3D/4D `.peaks` list from text, supporting all 4 documented/public
/// row layouts plus continuation lines carrying ambiguous assignments.
pub fn parse_peaks_str(text: &str) -> Result<XeasyPeakList, String> {
    let text = strip_bom(text);
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "XEASY/CARA .peaks input exceeds maximum size ({} bytes > {MAX_INPUT_BYTES})",
            text.len()
        ));
    }

    let mut ndim: Option<usize> = None;
    let mut iname_map: BTreeMap<usize, String> = BTreeMap::new();
    let mut format_header_axes: Vec<String> = Vec::new();
    let mut axis_format_code: Option<String> = None;
    let mut spectrum_axes: Vec<String> = Vec::new();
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
            if let Some((tag, rest)) = body.split_once(char::is_whitespace) {
                let tag_up = tag.to_ascii_uppercase();
                if tag_up.ends_with("FORMAT") {
                    let labels: Vec<String> = rest.split_whitespace().map(str::to_string).collect();
                    if labels.len() == 1 && is_compact_format_code(&labels[0]) {
                        axis_format_code = Some(labels[0].clone());
                    } else if (2..=4).contains(&labels.len()) {
                        format_header_axes = labels;
                    }
                    if header_comments.len() >= MAX_COMMENTS {
                        return Err(format!(
                            "line {line_no}: .peaks header comment count exceeds safety limit ({MAX_COMMENTS})"
                        ));
                    }
                    header_comments.push(trimmed.to_string());
                    continue;
                }
                if tag_up == "SPECTRUM" {
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if let Some(first) = parts.first() {
                        if !first.is_empty() {
                            spectrum = Some((*first).to_string());
                        }
                    }
                    if parts.len() >= 3 {
                        let tail: Vec<String> =
                            parts[1..].iter().map(|s| (*s).to_string()).collect();
                        if (2..=4).contains(&tail.len()) {
                            spectrum_axes = tail;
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

        let (data_part, comment, comment_space) = split_inline_comment_with_space(raw_line);
        let cols: Vec<&str> = data_part.split_whitespace().collect();

        // Ambiguous-assignment continuation line: exactly `n` atom-ID tokens (+ optional `#VC/#QU/#SUP` comment).
        if cols.len() == n {
            let Some(last_peak) = peaks.last_mut() else {
                return Err(format!(
                    "line {line_no}: continuation assignment row appeared before any peak row"
                ));
            };
            if last_peak.alt_assignments.len() >= MAX_ALT_ASSIGNMENTS_PER_PEAK {
                return Err(format!(
                    "line {line_no}: continuation assignment count exceeds safety limit ({MAX_ALT_ASSIGNMENTS_PER_PEAK})"
                ));
            }
            let mut alt = Vec::with_capacity(n);
            for (d, &tok) in cols.iter().enumerate() {
                let aid = parse_strict_int_assignment_token(tok)
                    .map_err(|e| format!("line {line_no}: dim {}: {e}", d + 1))?;
                alt.push(aid);
            }
            last_peak.alt_assignments.push(XeasyAltAssignment {
                assignments: alt,
                comment,
                comment_space,
            });
            continue;
        }

        if peaks.len() >= MAX_PEAK_ENTRIES {
            return Err(format!(
                "line {line_no}: .peaks entry count exceeds safety limit ({MAX_PEAK_ENTRIES})"
            ));
        }

        let base = 1 + n;
        let short_cols = base + 4; // id coord1..N color spec_code volume vol_err
        let doc_cols = 2 * n + 7; // ... int_method unused_int a1..aN
        let trail_cols = 2 * n + 8; // ... int_method unused_int a1..aN trailing_int

        if cols.len() != short_cols && cols.len() != doc_cols && cols.len() != trail_cols {
            return Err(format!(
                "line {line_no}: expected {doc_cols} (documented), {trail_cols} (trailing int), or {short_cols} (short unassigned) columns for {n}D .peaks row, got {}",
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

        let (int_method, unused_int, assignments, text_assignments, trailing_int) = if cols.len()
            == short_cols
        {
            ("-".to_string(), 0, vec![None; n], vec![None; n], None)
        } else {
            let int_method = cols[base + 4].to_string();
            let unused_int = cols[base + 5].parse::<i32>().map_err(|e| {
                    format!(
                        "line {line_no}: invalid unused integer column {:?} (expected documented integer after integration method): {e}",
                        cols[base + 5]
                    )
                })?;
            let assign_base = base + 6;
            let mut assignments = Vec::with_capacity(n);
            let mut text_assignments = Vec::with_capacity(n);
            for d in 0..n {
                let tok = cols[assign_base + d];
                let (aid, txt) = parse_assignment_token(tok)
                    .map_err(|e| format!("line {line_no}: dim {}: {e}", d + 1))?;
                assignments.push(aid);
                text_assignments.push(txt);
            }
            let trailing_int = if cols.len() == trail_cols {
                let t_tok = cols[assign_base + n];
                let tv = t_tok.parse::<i32>().map_err(|e| {
                    format!("line {line_no}: invalid trailing integer column {t_tok:?}: {e}")
                })?;
                Some(tv)
            } else {
                None
            };
            (
                int_method,
                unused_int,
                assignments,
                text_assignments,
                trailing_int,
            )
        };

        peaks.push(XeasyPeak {
            id,
            coords,
            color_code,
            spec_code,
            volume,
            vol_err,
            int_method,
            unused_int,
            assignments,
            text_assignments,
            trailing_int,
            alt_assignments: Vec::new(),
            comment,
            comment_space,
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
        .map(|d| {
            if let Some(name) = iname_map.remove(&d) {
                name
            } else if format_header_axes.len() == n {
                format_header_axes[d - 1].clone()
            } else if spectrum_axes.len() == n {
                spectrum_axes[d - 1].clone()
            } else {
                format!("w{d}")
            }
        })
        .collect();

    Ok(XeasyPeakList {
        ndim: n,
        axis_names,
        axis_format_code,
        direct_proton_dim: None,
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

/// Format an [`XeasyPeakList`] into deterministic documented XEASY/CARA `.peaks` text,
/// emitting the unused integer column between `int_method` and assignment atom numbers and
/// preserving continuation lines for ambiguous assignments.
pub fn format_peaks(list: &XeasyPeakList) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Number of dimensions {}\n", list.ndim));
    for d in 0..list.ndim {
        let name = list.axis_names.get(d).map(String::as_str).unwrap_or("w");
        out.push_str(&format!("#INAME {} {}\n", d + 1, name));
    }
    let has_format_comment = list.header_comments.iter().any(|c| {
        c.trim_start_matches('#')
            .split_whitespace()
            .next()
            .is_some_and(|tag| tag.to_ascii_uppercase().ends_with("FORMAT"))
    });
    if let Some(code) = &list.axis_format_code {
        if !has_format_comment && !code.trim().is_empty() {
            out.push_str(&format!("#AXISFORMAT {}\n", code.trim()));
        }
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
        let mut prefix = format!("{:>6}", pk.id);
        for &coord in &pk.coords {
            prefix.push_str(&format!(" {:>9.4}", coord));
        }
        prefix.push_str(&format!(
            " {:>2} {:<2} {:>13.6e} {:>13.6e} {:<2} {:>2}",
            pk.color_code, pk.spec_code, pk.volume, pk.vol_err, pk.int_method, pk.unused_int
        ));
        let prefix_len = prefix.len();
        out.push_str(&prefix);

        for d in 0..list.ndim {
            if let Some(Some(id)) = pk.assignments.get(d) {
                out.push_str(&format!(" {:>6}", id));
            } else if let Some(Some(txt)) = pk.text_assignments.get(d) {
                out.push_str(&format!(" {:>6}", txt));
            } else {
                out.push_str("      0");
            }
        }
        if let Some(extra) = pk.trailing_int {
            out.push_str(&format!(" {extra}"));
        }
        if let Some(cmt) = &pk.comment {
            if !cmt.is_empty() {
                push_inline_comment(&mut out, cmt, pk.comment_space);
            }
        }
        out.push('\n');

        for alt in &pk.alt_assignments {
            out.push_str(&" ".repeat(prefix_len));
            for aid in &alt.assignments {
                match aid {
                    Some(id) => out.push_str(&format!(" {:>6}", id)),
                    None => out.push_str("      0"),
                }
            }
            if let Some(cmt) = &alt.comment {
                if !cmt.is_empty() {
                    push_inline_comment(&mut out, cmt, alt.comment_space);
                }
            }
            out.push('\n');
        }
    }
    out
}

/// Write an [`XeasyPeakList`] to disk.
pub fn write_xeasy_peaks(path: impl AsRef<Path>, list: &XeasyPeakList) -> Result<(), String> {
    let text = format_peaks(list);
    fs::write(path.as_ref(), text)
        .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
}

fn parse_text_atom_assignment(tok: &str) -> Result<(String, i32, String), String> {
    let Some((atom_part, rest)) = tok.split_once('.') else {
        return Err(format!(
            "cannot resolve text peak assignment {tok:?}; expected ATOM.SEQ or ATOM.CHAINSEQ"
        ));
    };
    let atom = canonical_atom_name(atom_part);
    if atom.is_empty() {
        return Err(format!("empty atom in text peak assignment {tok:?}"));
    }
    if let Ok(seq) = rest.parse::<i32>() {
        return Ok(("A".to_string(), seq, atom));
    }
    let split_idx = rest
        .find(|c: char| c.is_ascii_digit() || c == '-')
        .ok_or_else(|| format!("missing residue number in text peak assignment {tok:?}"))?;
    let chain = if split_idx == 0 {
        "A".to_string()
    } else {
        rest[..split_idx].to_string()
    };
    let seq = rest[split_idx..]
        .parse::<i32>()
        .map_err(|e| format!("invalid residue number in text peak assignment {tok:?}: {e}"))?;
    Ok((chain, seq, atom))
}

fn build_nef_peak_details(pk: &XeasyPeak, comment_neg: bool) -> Option<String> {
    let mut parts = Vec::new();
    let meta = parse_peak_comment_meta(pk.comment.as_deref());
    if let Some(h) = meta.height {
        parts.push(format!("height={}", format_compact_f64(h)));
    }
    if meta.vol_none {
        parts.push("vol=none".to_string());
    }
    if comment_neg {
        parts.push("sign=-1".to_string());
    }
    if !pk.int_method.is_empty() && pk.int_method != "e" {
        parts.push(format!("method={}", pk.int_method));
    }
    if !pk.spec_code.is_empty() && pk.spec_code != "U" {
        parts.push(format!("spec={}", pk.spec_code));
    }
    let default_color = if pk.volume < 0.0 || comment_neg { 2 } else { 1 };
    if pk.color_code != default_color {
        parts.push(format!("color={}", pk.color_code));
    }
    if pk.unused_int != 0 {
        parts.push(format!("unused={}", pk.unused_int));
    }
    parts.extend(meta.user_parts);
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// Convert an XEASY/CARA [`ProtList`] and optional [`XeasyPeakList`] slice into a [`NefDocument`].
pub fn to_nef_document(
    project_name: &str,
    prot: &ProtList,
    peak_lists: &[XeasyPeakList],
    exp_override: Option<&str>,
) -> Result<NefDocument, String> {
    to_nef_document_with_warnings(project_name, prot, peak_lists, exp_override).map(|(d, _)| d)
}

/// Convert an XEASY/CARA [`ProtList`] and optional [`XeasyPeakList`] slice into a [`NefDocument`],
/// returning explicit warnings for missing atom IDs, `UNK` residues, or duplicate shifts.
pub fn to_nef_document_with_warnings(
    project_name: &str,
    prot: &ProtList,
    peak_lists: &[XeasyPeakList],
    exp_override: Option<&str>,
) -> Result<(NefDocument, Vec<String>), String> {
    let single_chain = prot
        .ensure_single_chain()?
        .unwrap_or_else(|| "A".to_string());
    let (ref_data, mut warnings) = prot.to_reference_with_warnings(None)?;
    let atom_map = prot.by_atom_id();
    let seq_map: BTreeMap<i32, String> = ref_data
        .seq_ids
        .iter()
        .zip(ref_data.sequence.iter())
        .map(|(&sid, comp)| (sid, comp.clone()))
        .collect();

    let mut doc = NefDocument::new(project_name);
    doc.molecular_system = NefMolecularSystem::from_reference(&ref_data, &single_chain);

    let mut nef_shifts = Vec::with_capacity(prot.assigned_count());
    let mut meta_rows = Vec::with_capacity(prot.entries.len());
    for e in &prot.entries {
        meta_rows.push(NefXeasyProtMetaRow {
            atom_id: e.atom_id,
            res_seq: e.res_seq,
            chain_code: e.chain_code.clone(),
            atom_name: e.atom_name.clone(),
            shift_ppm: e.shift_ppm,
            shift_err: e.shift_err,
            res_name: e.res_name.clone(),
            one_letter: e.one_letter.clone(),
            comment: e.comment.clone(),
        });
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
            chain_code: single_chain.clone(),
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
    if !meta_rows.is_empty() || !prot.comments.is_empty() {
        doc.xeasy_prot_meta = Some(NefXeasyProtMeta {
            rows: meta_rows,
            comments: prot.comments.clone(),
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
                _ => {
                    let nuclei: Vec<AxisNucleus> = (0..pl.ndim)
                        .map(|d| {
                            pl.axis_names
                                .get(d)
                                .map(|s| classify_axis_nucleus(s))
                                .unwrap_or(AxisNucleus::Unknown)
                        })
                        .collect();
                    infer_experiment_from_nuclei(&nuclei)?
                }
            },
        };

        let nuclei = resolve_nuclei(pl.ndim, &pl.axis_names, pl.axis_format_code.as_deref());
        let h_indices: Vec<usize> = nuclei
            .iter()
            .enumerate()
            .filter(|(_, &x)| x == AxisNucleus::H1)
            .map(|(i, _)| i)
            .collect();
        let acquired_dim: usize = if h_indices.is_empty() {
            0
        } else {
            select_direct_proton(
                pl.ndim,
                &pl.axis_names,
                pl.axis_format_code.as_deref(),
                pl.direct_proton_dim,
                &h_indices,
            )?
        };

        let mut dims = Vec::with_capacity(pl.ndim);
        for (d, &nuc) in nuclei.iter().enumerate().take(pl.ndim) {
            let raw_ax = pl.axis_names.get(d).map(String::as_str).unwrap_or("");
            let (code, freq) = match nuc {
                AxisNucleus::H1 => ("1H", 600.13),
                AxisNucleus::N15 => ("15N", 60.81),
                AxisNucleus::C13 => ("13C", 150.90),
                AxisNucleus::Unknown => {
                    return Err(format!(
                        "peak list {} ('{spec_name}') dimension {}: cannot determine NEF nucleus from axis label {raw_ax:?}",
                        list_idx + 1,
                        d + 1
                    ));
                }
            };
            dims.push(NefSpectrumDimension::ppm_axis(
                d + 1,
                code,
                freq,
                d == acquired_dim,
            ));
        }

        let mut nef_peaks = Vec::with_capacity(pl.peaks.len());
        let mut next_row_idx = 1usize;
        for pk in &pl.peaks {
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

            let meta = parse_peak_comment_meta(pk.comment.as_deref());
            let vol = if meta.vol_none || pk.volume == 0.0 {
                None
            } else {
                Some(pk.volume)
            };
            let details = build_nef_peak_details(pk, meta.sign_neg);
            let mut np = NefPeak::unassigned(
                next_row_idx,
                pk.id as usize,
                pk.coords.clone(),
                meta.height,
                vol,
                details,
            );
            next_row_idx += 1;
            np.volume_uncertainty = Some(pk.vol_err);

            for d in 0..pl.ndim {
                if let Some(Some(aid)) = pk.assignments.get(d) {
                    if let Some(entry) = atom_map.get(aid) {
                        np.chain_codes[d] = Some(single_chain.clone());
                        np.sequence_codes[d] = Some(entry.res_seq);
                        np.residue_names[d] = Some(
                            seq_map
                                .get(&entry.res_seq)
                                .cloned()
                                .unwrap_or_else(|| "UNK".to_string()),
                        );
                        np.atom_names[d] = Some(canonical_atom_name(&entry.atom_name));
                    } else {
                        warnings.push(format!(
                            "peak list '{spec_name}' peak {} dim {} references missing .prot atom_id {aid}",
                            pk.id,
                            d + 1
                        ));
                    }
                } else if let Some(Some(txt)) = pk.text_assignments.get(d) {
                    let (ch, sid, atom) = parse_text_atom_assignment(txt)?;
                    let matched_prot = prot.entries.iter().any(|e| {
                        let e_ch = e.chain_code.as_deref().unwrap_or("A");
                        e.res_seq == sid
                            && canonical_atom_name(&e.atom_name) == atom
                            && (e.chain_code.is_none() || e_ch == ch)
                    });
                    if !matched_prot {
                        warnings.push(format!(
                            "peak list '{spec_name}' peak {} dim {} text assignment '{txt}' does not match any .prot atom",
                            pk.id,
                            d + 1
                        ));
                    }
                    np.chain_codes[d] = Some(ch);
                    np.sequence_codes[d] = Some(sid);
                    np.residue_names[d] = Some(
                        seq_map
                            .get(&sid)
                            .cloned()
                            .unwrap_or_else(|| "UNK".to_string()),
                    );
                    np.atom_names[d] = Some(atom);
                }
            }
            nef_peaks.push(np);

            // Emit continuation ambiguous assignments as additional NEF rows sharing `peak_id`.
            for alt in &pk.alt_assignments {
                let mut alt_np = NefPeak::unassigned(
                    next_row_idx,
                    pk.id as usize,
                    pk.coords.clone(),
                    meta.height,
                    vol,
                    alt.comment.clone(),
                );
                next_row_idx += 1;
                alt_np.volume_uncertainty = Some(pk.vol_err);
                for (d, aid_opt) in alt.assignments.iter().enumerate().take(pl.ndim) {
                    if let Some(aid) = aid_opt {
                        if let Some(entry) = atom_map.get(aid) {
                            alt_np.chain_codes[d] = Some(single_chain.clone());
                            alt_np.sequence_codes[d] = Some(entry.res_seq);
                            alt_np.residue_names[d] = Some(
                                seq_map
                                    .get(&entry.res_seq)
                                    .cloned()
                                    .unwrap_or_else(|| "UNK".to_string()),
                            );
                            alt_np.atom_names[d] = Some(canonical_atom_name(&entry.atom_name));
                        } else {
                            warnings.push(format!(
                                "peak list '{spec_name}' peak {} continuation dim {} references missing .prot atom_id {aid}",
                                pk.id,
                                d + 1
                            ));
                        }
                    }
                }
                nef_peaks.push(alt_np);
            }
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

    Ok((doc, warnings))
}

/// Convert a [`NefDocument`] into an XEASY/CARA [`ProtList`] and per-spectrum [`XeasyPeakList`]s.
pub fn from_nef_document(doc: &NefDocument) -> Result<(ProtList, Vec<XeasyPeakList>), String> {
    from_nef_document_with_warnings(doc).map(|(p, ls, _)| (p, ls))
}

/// Convert a [`NefDocument`] into an XEASY/CARA [`ProtList`] and per-spectrum [`XeasyPeakList`]s,
/// preserving `save_ferric_xeasy_prot` metadata when present, exporting all chains, and returning
/// warnings for multi-chain entries or unresolvable assignments.
pub fn from_nef_document_with_warnings(
    doc: &NefDocument,
) -> Result<(ProtList, Vec<XeasyPeakList>, Vec<String>), String> {
    let mut warnings = Vec::new();
    let mut chains: BTreeSet<String> = doc
        .molecular_system
        .residues
        .iter()
        .map(|r| r.chain_code.clone())
        .collect();
    if let Some(slist) = doc.shift_lists.first() {
        for sh in &slist.shifts {
            if !sh.chain_code.is_empty() && sh.chain_code != "." {
                chains.insert(sh.chain_code.clone());
            }
        }
    }
    if chains.len() > 1 {
        let list: Vec<String> = chains.into_iter().collect();
        warnings.push(format!(
            "multi-chain NEF detected ({}); all chains exported into .prot with # chain=<ID> comments",
            list.join(", ")
        ));
    }

    let prot = if let Some(ref meta) = doc.xeasy_prot_meta {
        let entries = meta
            .rows
            .iter()
            .map(|r| ProtEntry {
                atom_id: r.atom_id,
                shift_ppm: r.shift_ppm,
                shift_err: r.shift_err,
                atom_name: r.atom_name.clone(),
                res_seq: r.res_seq,
                chain_code: r.chain_code.clone(),
                res_name: r.res_name.clone(),
                one_letter: r.one_letter.clone(),
                comment: r.comment.clone(),
                comment_space: true,
            })
            .collect();
        ProtList {
            entries,
            comments: meta.comments.clone(),
        }
    } else {
        let mut comments = Vec::new();
        let mut seen_seq: BTreeMap<i32, String> = BTreeMap::new();
        for r in &doc.molecular_system.residues {
            seen_seq
                .entry(r.sequence_code)
                .or_insert_with(|| r.residue_name.to_ascii_uppercase());
        }
        if !seen_seq.is_empty() {
            let mut chunk = Vec::with_capacity(10);
            for (&sid, comp) in &seen_seq {
                chunk.push(format!("{sid}:{comp}"));
                if chunk.len() == 10 {
                    comments.push(format!("# {SEQ_COMMENT_PREFIX}{}", chunk.join(" ")));
                    chunk.clear();
                }
            }
            if !chunk.is_empty() {
                comments.push(format!("# {SEQ_COMMENT_PREFIX}{}", chunk.join(" ")));
            }
        }

        let mut entries = Vec::new();
        if let Some(slist) = doc.shift_lists.first() {
            let first_chain = doc
                .molecular_system
                .residues
                .first()
                .map(|r| r.chain_code.as_str());
            let mut sorted_shifts = slist.shifts.clone();
            sorted_shifts.sort_by(|a, b| {
                let oa = ATOMS
                    .iter()
                    .position(|&x| x == canonical_atom_name(&a.atom_name))
                    .unwrap_or(99);
                let ob = ATOMS
                    .iter()
                    .position(|&x| x == canonical_atom_name(&b.atom_name))
                    .unwrap_or(99);
                (
                    &a.chain_code,
                    a.sequence_code.unwrap_or(0),
                    oa,
                    &a.atom_name,
                )
                    .cmp(&(
                        &b.chain_code,
                        b.sequence_code.unwrap_or(0),
                        ob,
                        &b.atom_name,
                    ))
            });
            for (idx, sh) in sorted_shifts.into_iter().enumerate() {
                let Some(sid) = sh.sequence_code else {
                    continue;
                };
                let atom = canonical_atom_name(&sh.atom_name);
                let shift_err = sh
                    .value_uncertainty
                    .filter(|u| u.is_finite() && *u >= 0.0)
                    .unwrap_or_else(|| default_shift_uncertainty(&atom));
                let comment = if first_chain.is_some_and(|fc| sh.chain_code != fc) {
                    Some(format!("chain={}", sh.chain_code))
                } else {
                    None
                };
                entries.push(ProtEntry {
                    atom_id: (idx + 1) as u32,
                    shift_ppm: Some(sh.value),
                    shift_err,
                    atom_name: atom,
                    res_seq: sid,
                    chain_code: None,
                    res_name: Some(sh.residue_name.to_ascii_uppercase()),
                    one_letter: None,
                    comment,
                    comment_space: true,
                });
            }
        }
        ProtList { entries, comments }
    };

    // Build lookup by `(chain, seq, atom)` and fallback `(seq, atom)` for resolving peak assignments.
    let mut lookup_chain: BTreeMap<(String, i32, String), u32> = BTreeMap::new();
    let mut lookup_seq: BTreeMap<(i32, String), u32> = BTreeMap::new();
    for e in &prot.entries {
        let ch = e
            .comment
            .as_deref()
            .and_then(|c| c.strip_prefix("chain="))
            .map(str::trim)
            .unwrap_or("A")
            .to_string();
        let canon = canonical_atom_name(&e.atom_name);
        lookup_chain.insert((ch, e.res_seq, canon.clone()), e.atom_id);
        lookup_seq.entry((e.res_seq, canon)).or_insert(e.atom_id);
    }

    let mut peak_lists = Vec::with_capacity(doc.peak_lists.len());
    for npl in &doc.peak_lists {
        let ndim = npl.dimensions.len();
        if !(2..=4).contains(&ndim) {
            return Err(format!(
                "NEF spectrum '{}' has unsupported dimension count {ndim}; expected 2..=4",
                npl.spectrum_name
            ));
        }
        let mut axis_names: Vec<String> =
            npl.dimensions.iter().map(|d| d.axis_code.clone()).collect();
        let h_dims: Vec<usize> = npl
            .dimensions
            .iter()
            .enumerate()
            .filter(|(_, d)| classify_axis_nucleus(&d.axis_code) == AxisNucleus::H1)
            .map(|(i, _)| i)
            .collect();
        let direct_proton_dim = if h_dims.len() == 1 {
            Some(h_dims[0])
        } else {
            npl.dimensions
                .iter()
                .enumerate()
                .find(|(i, d)| d.is_acquisition && h_dims.contains(i))
                .map(|(i, _)| i)
        };
        let axis_format_code = if h_dims.len() >= 2 {
            if let Some(dir_i) = direct_proton_dim {
                let has_n = npl
                    .dimensions
                    .iter()
                    .any(|d| classify_axis_nucleus(&d.axis_code) == AxisNucleus::N15);
                let code: String = npl
                    .dimensions
                    .iter()
                    .enumerate()
                    .map(|(i, d)| match classify_axis_nucleus(&d.axis_code) {
                        AxisNucleus::H1 => {
                            if i == dir_i {
                                'H'
                            } else {
                                'h'
                            }
                        }
                        AxisNucleus::N15 => 'N',
                        AxisNucleus::C13 => 'C',
                        AxisNucleus::Unknown => '?',
                    })
                    .collect();
                for &hi in &h_dims {
                    if hi == dir_i {
                        axis_names[hi] = if has_n {
                            "HN".to_string()
                        } else {
                            "H".to_string()
                        };
                    } else {
                        axis_names[hi] = "h".to_string();
                    }
                }
                (!code.contains('?')).then_some(code)
            } else {
                None
            }
        } else {
            None
        };
        let mut peaks: Vec<XeasyPeak> = Vec::with_capacity(npl.peaks.len());
        let mut pid_to_idx: BTreeMap<usize, usize> = BTreeMap::new();

        for (i, np) in npl.peaks.iter().enumerate() {
            if np.positions.len() != ndim {
                return Err(format!(
                    "NEF spectrum '{}' peak {} has {} positions, expected {ndim}",
                    npl.spectrum_name,
                    np.peak_id,
                    np.positions.len()
                ));
            }
            let mut assignments = vec![None; ndim];
            for (d, slot) in assignments.iter_mut().enumerate().take(ndim) {
                if let (Some(sid), Some(atom)) = (
                    np.sequence_codes.get(d).copied().flatten(),
                    np.atom_names.get(d).and_then(|o| o.as_deref()),
                ) {
                    let canon = canonical_atom_name(atom);
                    let ch = np
                        .chain_codes
                        .get(d)
                        .and_then(|o| o.as_deref())
                        .unwrap_or("A");
                    if let Some(&aid) = lookup_chain
                        .get(&(ch.to_string(), sid, canon.clone()))
                        .or_else(|| lookup_seq.get(&(sid, canon)))
                    {
                        *slot = Some(aid);
                    }
                }
            }

            if np.peak_id > 0 {
                if let Some(&existing_idx) = pid_to_idx.get(&np.peak_id) {
                    peaks[existing_idx]
                        .alt_assignments
                        .push(XeasyAltAssignment {
                            assignments,
                            comment_space: nef_comment_has_space(np.details.as_deref()),
                            comment: np.details.clone(),
                        });
                    continue;
                }
            }

            let meta = parse_peak_comment_meta(np.details.as_deref());
            let vol = if meta.vol_none {
                np.height.unwrap_or(0.0)
            } else {
                np.volume.or(np.height).unwrap_or(0.0)
            };
            let vol_err = np.volume_uncertainty.unwrap_or(0.0).max(0.0);
            let int_method = meta.method.unwrap_or_else(|| "e".to_string());
            let spec_code = meta.spec_code.unwrap_or_else(|| "U".to_string());
            let color_code =
                meta.color_code
                    .unwrap_or(if vol < 0.0 || meta.sign_neg { 2 } else { 1 });
            let unused_int = meta.unused_int.unwrap_or(0);

            let mut cmt_parts = Vec::new();
            if let Some(h) = meta.height.or(np.height) {
                cmt_parts.push(format!("height={}", format_compact_f64(h.abs())));
            }
            if meta.vol_none || (np.height.is_some() && np.volume.is_none()) {
                cmt_parts.push("vol=none".to_string());
            }
            if meta.sign_neg && vol == 0.0 {
                cmt_parts.push("sign=-1".to_string());
            }
            cmt_parts.extend(meta.user_parts);
            let comment = (!cmt_parts.is_empty()).then(|| cmt_parts.join("; "));

            let idx_out = peaks.len();
            if np.peak_id > 0 {
                pid_to_idx.insert(np.peak_id, idx_out);
            }
            peaks.push(XeasyPeak {
                id: if np.peak_id > 0 {
                    np.peak_id as u32
                } else {
                    (i + 1) as u32
                },
                coords: np.positions.clone(),
                color_code,
                spec_code,
                volume: vol,
                vol_err,
                int_method,
                unused_int,
                assignments,
                text_assignments: vec![None; ndim],
                trailing_int: None,
                alt_assignments: Vec::new(),
                comment_space: nef_comment_has_space(comment.as_deref()),
                comment,
            });
        }

        peak_lists.push(XeasyPeakList {
            ndim,
            axis_names,
            axis_format_code,
            direct_proton_dim,
            spectrum: Some(normalize_experiment_name(&npl.spectrum_name)),
            header_comments: Vec::new(),
            peaks,
        });
    }

    Ok((prot, peak_lists, warnings))
}

/// Heuristic sniff for XEASY/CARA `.prot` content (used by GUI drag-and-drop).
pub fn looks_like_prot_str(text: &str) -> bool {
    let text = strip_bom(text);
    let mut checked = 0usize;
    let mut valid = 0usize;
    for raw in text.lines() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let (data, _) = split_inline_comment(raw);
        let cols: Vec<&str> = data.split_whitespace().collect();
        if !(5..=7).contains(&cols.len()) {
            return false;
        }
        let ok = cols[0].parse::<u32>().is_ok_and(|id| id >= 1)
            && cols[1].parse::<f64>().is_ok_and(f64::is_finite)
            && cols[2]
                .parse::<f64>()
                .is_ok_and(|e| e.is_finite() && e >= 0.0)
            && cols[3].chars().any(|c| c.is_ascii_alphabetic())
            && parse_prot_res_seq(cols[4]).is_ok();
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

fn parse_prot_res_seq(tok: &str) -> Result<(Option<String>, i32), String> {
    let t = tok.trim();
    if let Ok(seq) = t.parse::<i32>() {
        return Ok((None, seq));
    }
    let mut chars = t.chars();
    if let Some(first) = chars.next() {
        if first.is_ascii_alphabetic() {
            let rest = chars.as_str();
            if let Ok(seq) = rest.parse::<i32>() {
                return Ok((Some(first.to_ascii_uppercase().to_string()), seq));
            }
        }
    }
    Err(format!(
        "expected integer or single-letter chain-prefixed residue number (e.g. '1' or 'A1'), got {tok:?}"
    ))
}

/// Single-source-of-truth atom-ID remapper for exported `.peaks` lists.
///
/// For every non-zero atom number in every peak row and continuation (`alt_assignments`) row:
/// 1. Looks up `(res_seq, canonical_atom_name, shift_ppm)` in `orig_prot`.
/// 2. Finds that same `(res_seq, canonical_atom_name)` in `exported_prot`.
/// 3. Verifies the atom's chemical shift did not move by more than tolerance (`0.05 ppm` for 1H,
///    `0.5 ppm` for 15N/13C) — comparing **old shift vs new shift**, never shift vs peak position,
///    so valid assignments on folded/aliased peaks are preserved.
/// 4. Writes the new `atom_id`, or clears to `None` (`0`) and increments the dropped count.
pub fn remap_peak_assignments_against_prot(
    lists: &mut [XeasyPeakList],
    orig_prot: &ProtList,
    exported_prot: &ProtList,
) -> usize {
    let orig_by_id: BTreeMap<u32, (i32, String, Option<f64>)> = orig_prot
        .entries
        .iter()
        .map(|e| {
            (
                e.atom_id,
                (e.res_seq, canonical_atom_name(&e.atom_name), e.shift_ppm),
            )
        })
        .collect();
    let exp_by_key: BTreeMap<(i32, String), (u32, Option<f64>)> = exported_prot
        .entries
        .iter()
        .map(|e| {
            (
                (e.res_seq, canonical_atom_name(&e.atom_name)),
                (e.atom_id, e.shift_ppm),
            )
        })
        .collect();

    let is_proton = |atom: &str| atom.starts_with('H') || atom.starts_with('Q');

    let mut dropped = 0usize;
    let remap_slot = |slot: &mut Option<u32>, dropped_cnt: &mut usize| {
        if let Some(old_id) = *slot {
            let Some((rs, canon, orig_shift)) = orig_by_id.get(&old_id) else {
                *slot = None;
                *dropped_cnt += 1;
                return;
            };
            let Some(&(new_id, exp_shift)) = exp_by_key.get(&(*rs, canon.clone())) else {
                *slot = None;
                *dropped_cnt += 1;
                return;
            };
            let shifted_too_far = match (*orig_shift, exp_shift) {
                (Some(old_s), Some(new_s)) => {
                    let tol = if is_proton(canon) { 0.05 } else { 0.5 };
                    (new_s - old_s).abs() > tol
                }
                (Some(_), None) => true,
                _ => false,
            };
            if shifted_too_far {
                *slot = None;
                *dropped_cnt += 1;
            } else {
                *slot = Some(new_id);
            }
        }
    };

    for list in lists.iter_mut() {
        for pk in &mut list.peaks {
            for slot in &mut pk.assignments {
                remap_slot(slot, &mut dropped);
            }
            for alt in &mut pk.alt_assignments {
                for slot in &mut alt.assignments {
                    remap_slot(slot, &mut dropped);
                }
            }
        }
    }
    dropped
}

/// Clear all primary and continuation atom assignments to `None` (`0`), returning the cleared count.
pub fn clear_peak_assignments(lists: &mut [XeasyPeakList]) -> usize {
    let mut cleared = 0usize;
    for list in lists.iter_mut() {
        for pk in &mut list.peaks {
            for slot in &mut pk.assignments {
                if slot.take().is_some() {
                    cleared += 1;
                }
            }
            for alt in &mut pk.alt_assignments {
                for slot in &mut alt.assignments {
                    if slot.take().is_some() {
                        cleared += 1;
                    }
                }
            }
        }
    }
    cleared
}

fn nef_comment_has_space(comment: Option<&str>) -> bool {
    let Some(cmt) = comment else {
        return true;
    };
    let Some(first) = cmt.split_whitespace().next() else {
        return true;
    };
    !matches!(first, "VC" | "QU" | "SUP" | "MAP" | "ERR" | "NOE")
}

/// Write an inline `#` comment preserving exact spacing after `#` (`# text` vs `#VC 0.479`).
fn push_inline_comment(out: &mut String, cmt: &str, with_space: bool) {
    if with_space {
        out.push_str("  # ");
    } else {
        out.push_str("  #");
    }
    out.push_str(cmt);
}

/// Heuristic sniff for XEASY/CARA `.peaks` content (used by GUI drag-and-drop).
pub fn looks_like_xeasy_peaks_str(text: &str) -> bool {
    let text = strip_bom(text);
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
