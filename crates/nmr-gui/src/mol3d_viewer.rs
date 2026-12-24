//! Interactive WebGPU (`wgpu`) 3D Biomolecular Structure Viewport (`T12.1` & `T12.2`).
//!
//! Provenance: Clean-room original implementation (`docs/specs/15-structure-viewer.md`)
//! grounded in peer-reviewed structural biology, computer graphics, and numerical geometry papers:
//! - Carson, M. & Bugg, C. E. (*J. Mol. Graph.* 1986, 4, 121–122 — smooth cubic B-spline / Hermite
//!   peptide-plane ribbon extrusion for alpha-helices, arrowed beta-strands, and coil/putty tubes).
//! - Kabsch, W. (*Acta Crystallogr. A* 1976, 32, 922–923) & Coutsias, E. A., Seok, C. & Dill, K. A.
//!   (*J. Comput. Chem.* 2004, 25, 1849–1857 — quaternion least-squares proper-rotation `det(R) = +1`
//!   multi-conformer NMR ensemble superposition and per-residue `CA` spatial RMSD).
//! - Kabsch, W. & Sander, C. (*Biopolymers* 1983, 22, 2577–2637) & Lovell, S. C. et al. (*Proteins*
//!   2003, 50, 437–450 — electrostatic backbone hydrogen-bond secondary-structure assignment with
//!   Ramachandran `(phi, psi)` basin fallback when header `HELIX`/`SHEET` records are absent).
//! - Shoemake, K. (*ACM SIGGRAPH Comput. Graph.* 1985, 19(3), 245–254 — quaternion arcball rotation).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::{egui, egui_wgpu, wgpu};
use nmr_core::af_concordance::{
    is_afdb_entry_id, is_recognized_predictor_software, PlddtProvenanceEvidence,
    PlddtProvenanceVerdict,
};
use nmr_core::nmrstar::Reference;
use nmr_core::priors::Priors;
use wgpu::util::DeviceExt;

use crate::mol3d_overlay::{
    canonical_aa_3, estimate_residue_alignment_offset, pick_scene_analytical, resolve_3d_pick_sync,
    AtomCoordLookup, ColormapKind, ConcordanceTrackClass, CylinderInstance, DistanceRestraint3d,
    Mol3dSyncAction, PickableRestraint3d, PickableRibbonSegment3d, PickableSphere3d, Picked3dHit,
    QuantitativeTrack, QuantitativeTrackData, ResiduePuttyStyle, RestraintFilterConfig,
    RestraintOverlayBuild, SequenceAlignmentOffsetReport, SsState4,
};

/// Maximum coordinate input text size (`64 MiB`) accepted before allocation (`docs/specs/21` §1.1).
pub const MAX_STRUCTURE_TEXT_BYTES: usize = 64 * 1024 * 1024;

/// Hardware MSAA sample count for crisp silhouette anti-aliasing in the offscreen 3D pass.
pub const MOL3D_MSAA_SAMPLES: u32 = 4;

const MOL3D_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MOL3D_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const DEFAULT_BG_RGBA: [f32; 4] = [0.055, 0.068, 0.095, 1.0];

// ============================================================================
// 1. XML Escaping & Safe ASCII/UTF-8 Parsing Utilities
// ============================================================================

/// Mandatory XML character-entity escaper applied to every string interpolated into exported SVG.
pub fn escape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && c != '\t' && c != '\n' => {}
            c => out.push(c),
        }
    }
    out
}

/// Safe byte-bounded ASCII column extractor for fixed-width PDB records (`0`-based `[start, end)`).
///
/// Never slices `&str` by byte offsets: inspects `bytes.get(...)` and verifies `.is_ascii()` so
/// arbitrary multibyte UTF-8 input can never panic.
#[inline]
fn pdb_ascii_col(bytes: &[u8], start: usize, end: usize) -> Result<&str, String> {
    let n = bytes.len();
    if start >= n || start >= end {
        return Ok("");
    }
    let slice = bytes
        .get(start..end.min(n))
        .ok_or_else(|| "PDB column range out of bounds".to_string())?;
    if !slice.is_ascii() {
        return Err(format!(
            "Non-ASCII byte in fixed-width PDB column {}..{}",
            start + 1,
            end
        ));
    }
    std::str::from_utf8(slice).map_err(|e| format!("Invalid UTF-8 in PDB column: {e}"))
}

#[inline]
fn validate_finite_coord(val: f64, axis: char, context: &str) -> Result<f32, String> {
    if !val.is_finite() || val.abs() > 1.0e6 {
        return Err(format!(
            "Invalid non-finite or out-of-range {axis} coordinate ({val}) at {context}"
        ));
    }
    Ok(val as f32)
}

#[inline]
fn parse_finite_f64_token(tok: &str, label: &str, context: &str) -> Result<f64, String> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return Err(format!("Missing {label} value at {context}"));
    }
    let v: f64 = trimmed
        .parse()
        .map_err(|_| format!("Malformed {label} '{trimmed}' at {context}"))?;
    if !v.is_finite() {
        return Err(format!("Non-finite {label} '{trimmed}' at {context}"));
    }
    Ok(v)
}

// ============================================================================
// 2. Biomolecular Data Model (`.pdb` & `.cif`/`.mmcif` Ensemble Support)
// ============================================================================

/// Secondary-structure classification assigned by Kabsch–Sander H-bonds / Ramachandran basins or
/// explicit `HELIX` / `SHEET` annotations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SecondaryStructureKind {
    #[default]
    Coil,
    Helix,
    Sheet,
}

impl SecondaryStructureKind {
    pub const fn default_rgba(self) -> [f32; 4] {
        match self {
            Self::Helix => [0.16, 0.76, 0.94, 1.0],
            Self::Sheet => [0.96, 0.78, 0.22, 1.0],
            Self::Coil => [0.68, 0.75, 0.84, 1.0],
        }
    }
}

/// Primary 3D molecular representation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RepresentationStyle {
    /// Smooth Carson–Bugg cartoon ribbons + metal cofactors.
    Cartoon,
    /// Smooth Carson–Bugg cartoon ribbons + heavy-atom sidechain sticks & metal cofactors.
    #[default]
    CartoonAndSidechains,
    /// All-atom covalent sticks + coordination bonds.
    LicoriceSticks,
    /// Ball-and-stick spheres + half-bond CPK cylinders.
    BallAndStick,
    /// Van der Waals space-filling CPK spheres.
    Spacefill,
}

impl RepresentationStyle {
    pub const ALL: [Self; 5] = [
        Self::Cartoon,
        Self::CartoonAndSidechains,
        Self::LicoriceSticks,
        Self::BallAndStick,
        Self::Spacefill,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Cartoon => "Cartoon",
            Self::CartoonAndSidechains => "Cartoon + Sidechains",
            Self::LicoriceSticks => "Sticks",
            Self::BallAndStick => "Ball & Stick",
            Self::Spacefill => "VDW Spheres",
        }
    }
}

/// Atom entry normalized across PDB and mmCIF formats (`MSE` -> `MET`, altlocs resolved).
#[derive(Clone, Debug)]
pub struct StructureAtom3d {
    pub serial: u32,
    pub atom_name: String,
    pub element: String,
    pub res_name: String,
    pub chain_id: char,
    pub seq_id: i32,
    pub ins_code: char,
    pub pos: [f32; 3],
    pub occupancy: f32,
    pub b_factor: f32,
    pub is_hetatm: bool,
    pub is_metal: bool,
}

/// Provenance of coordinate uncertainty / `pLDDT` metadata (`docs/specs/21-alphafold-integrative-nmr.md` §1.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CoordinateProvenance {
    /// Explicit ModelArchive `_ma_qa_metric_local` per-residue `pLDDT` table.
    ModelArchiveQaMetric,
    /// Computational structure (`AlphaFold` / `Boltz` / `ColabFold` or explicitly opted-in `B_iso`)
    /// where `CA` / backbone `B_iso_or_equiv` encodes `pLDDT`.
    ComputationalBFactor,
    /// Experimental structure (`X-RAY DIFFRACTION`, `SOLUTION NMR`, `ELECTRON MICROSCOPY`) where
    /// `B_iso_or_equiv` encodes thermal displacement (`Å^2`) and MUST NOT be treated as `pLDDT`.
    Experimental,
    /// Unclassified coordinate source without `pLDDT`.
    #[default]
    Unknown,
}

/// Alias matching `StructureProvenance` specification terminology.
pub type StructureProvenance = CoordinateProvenance;

#[allow(non_upper_case_globals)]
impl CoordinateProvenance {
    /// Computational model provenance alias (`ComputationalBFactor`).
    pub const ComputationalModel: Self = Self::ComputationalBFactor;
    /// Experimental crystallography / NMR / cryo-EM provenance alias (`Experimental`).
    pub const ExperimentalCrystallography: Self = Self::Experimental;

    /// Returns `true` when coordinates carry verified computational model provenance
    /// (`ModelArchiveQaMetric` or `ComputationalBFactor`).
    #[inline]
    pub const fn is_computational(self) -> bool {
        matches!(
            self,
            Self::ModelArchiveQaMetric | Self::ComputationalBFactor
        )
    }
}

/// Polymer amino-acid residue within a single chain and conformer.
#[derive(Clone, Debug)]
pub struct PolymerResidue3d {
    pub chain_id: char,
    pub seq_id: i32,
    pub ins_code: char,
    pub res_name: String,
    /// Optional `0`-based index into the primary polymer sequence for NMR shift/track coupling.
    pub sequence_idx: Option<usize>,
    pub ss: SecondaryStructureKind,
    /// Four-state Kabsch–Sander + Adzhubei `PPII` classification (`Helix`, `Sheet`, `Ppii`, `Coil`).
    pub ss4: SsState4,
    pub atoms: Vec<StructureAtom3d>,
}

impl PolymerResidue3d {
    #[inline]
    pub fn atom_pos(&self, name: &str) -> Option<[f32; 3]> {
        self.atoms
            .iter()
            .find(|a| a.atom_name == name)
            .map(|a| a.pos)
    }
}

/// Contiguous polypeptide chain within a single conformer.
#[derive(Clone, Debug)]
pub struct PolymerChain3d {
    pub chain_id: char,
    pub residues: Vec<PolymerResidue3d>,
}

/// Single 3D conformer (`MODEL`) after Kabsch superposition onto conformer `0`.
#[derive(Clone, Debug)]
pub struct StructureModel3d {
    pub model_number: usize,
    pub chains: Vec<PolymerChain3d>,
    pub het_atoms: Vec<StructureAtom3d>,
    /// Kabsch `CA` RMSD (`Å`) of this conformer relative to conformer `0` (`0.0` for conformer `0`,
    /// `NaN` when `< 3` shared `CA` atoms exist). Prefer [`Self::kabsch_rmsd_to_ref_opt`].
    pub kabsch_rmsd_to_ref: f64,
    /// Defined Kabsch `CA` RMSD (`Å`) relative to conformer `0`, or `None` when `< 3` shared `CA`
    /// guide atoms are available for rigid-body `SO(3)` superposition.
    pub kabsch_rmsd_to_ref_opt: Option<f64>,
}

impl StructureModel3d {
    pub fn total_atom_count(&self) -> usize {
        self.chains
            .iter()
            .map(|c| c.residues.iter().map(|r| r.atoms.len()).sum::<usize>())
            .sum::<usize>()
            + self.het_atoms.len()
    }
}

/// Multi-conformer biomolecular structure ensemble (`1..M` models) with Kabsch superposition,
/// per-residue `CA` spatial RMSD, sequence mapping, and pre-indexed coordinate lookup.
#[derive(Clone, Debug)]
pub struct StructureEnsemble3d {
    pub title: String,
    pub models: Vec<StructureModel3d>,
    /// Primary polymer chain `3`-letter residue names (`MET` normalized from `MSE`).
    pub primary_sequence: Vec<String>,
    /// Primary polymer chain author `seq_id`s matching `primary_sequence`.
    pub primary_seq_ids: Vec<i32>,
    /// Primary polymer chain 4-state secondary structure (`Helix`, `Sheet`, `Ppii`, `Coil`) on conformer `0`.
    pub primary_ss4: Vec<SsState4>,
    /// Per-residue AlphaFold `pLDDT` (`[0.0, 100.0]`) aligned to conformer `0` `chains[0].residues`,
    /// or `None` when experimental coordinates (`X-RAY DIFFRACTION`, `SOLUTION NMR`, etc.) are loaded.
    pub per_residue_plddt: Option<Vec<f64>>,
    /// `true` when `[0.0, 1.0]` fractional `pLDDT` values were automatically rescaled to `[0.0, 100.0]`.
    pub plddt_rescaled_from_unit: bool,
    /// Detected coordinate provenance (`ModelArchiveQaMetric`, `ComputationalBFactor`, `Experimental`).
    pub provenance: CoordinateProvenance,
    /// Per-residue `CA` spatial RMSD (`Å`) across superposed conformers for `0..primary_sequence.len()`.
    pub per_residue_ca_rmsd: Vec<f64>,
    /// Mean ensemble `CA` RMSD (`Å`) across `per_residue_ca_rmsd` (`0.0` for a single conformer;
    /// `NaN` when `models.len() > 1` has `< 3` shared `CA` atoms). Prefer [`Self::mean_ensemble_ca_rmsd_opt`].
    pub mean_ensemble_ca_rmsd: f64,
    /// Defined mean ensemble `CA` RMSD (`Å`), or `None` for single-conformer structures and
    /// multi-conformer structures with `< 3` shared `CA` atoms.
    pub mean_ensemble_ca_rmsd_opt: Option<f64>,
    /// Bounding center (`Å`) of conformer `0`.
    pub center: [f64; 3],
    /// Bounding sphere radius (`Å`) around `center`.
    pub bounding_radius: f64,
    /// Multi-conformer (`0..M`) coordinate index for `< 2.0 ms` `<r^-6>^(-1/6)` NOE/PRE restraint evaluation.
    pub coord_lookup: AtomCoordLookup,
}

impl StructureEnsemble3d {
    pub fn total_atom_count(&self) -> usize {
        self.models
            .iter()
            .map(StructureModel3d::total_atom_count)
            .sum()
    }

    pub fn residue_count_model0(&self) -> usize {
        self.models
            .first()
            .map(|m| m.chains.iter().map(|c| c.residues.len()).sum())
            .unwrap_or(0)
    }

    /// Fail-closed gate verifying that `self` carries validated per-residue `pLDDT` model
    /// provenance (`ModelArchiveQaMetric` or `ComputationalBFactor`, or explicit `treat_as_model`
    /// `"Treat B-factors as pLDDT"` opt-in), AND that per-residue `pLDDT` / `B`-factor values are
    /// non-empty, finite, strictly within `[0.0, 100.0]`, and non-constant (`max - min > 1e-3`,
    /// rejecting all-`0.0`, all-`0.5`, and constant experimental `B`-factors even when opted in).
    pub fn require_predicted_model(&self, treat_as_model: bool) -> Result<(), String> {
        let validate_slice = |vals: &[f64]| -> Result<(), String> {
            if vals.is_empty() {
                return Err(format!(
                    "Structure '{}' contains zero polymer residue pLDDT/B-factor values.",
                    self.title
                ));
            }
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &v in vals {
                if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                    return Err(format!(
                        "Structure '{}' contains out-of-range or non-finite B-factor/pLDDT value ({v:.3} outside [0.0, 100.0]).",
                        self.title
                    ));
                }
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            if (max_v - min_v) <= 1e-3 {
                return Err(format!(
                    "Structure '{}' has constant/degenerate pLDDT or B-factor values (min={min_v:.3}, max={max_v:.3}).",
                    self.title
                ));
            }
            Ok(())
        };

        if !treat_as_model {
            if !self.provenance.is_computational() {
                return Err(format!(
                    "Structure '{}' has {:?} provenance rather than a verified computational pLDDT model; enable \"Treat B-factors as pLDDT\" to opt in explicitly.",
                    self.title, self.provenance
                ));
            }
            let Some(ref plddts) = self.per_residue_plddt else {
                return Err(format!(
                    "Structure '{}' has {:?} provenance but lacks per-residue pLDDT values; enable \"Treat B-factors as pLDDT\" to opt in explicitly.",
                    self.title, self.provenance
                ));
            };
            return validate_slice(plddts);
        }

        if let Some(ref plddts) = self.per_residue_plddt {
            return validate_slice(plddts);
        }

        let Some(c0) = self.models.first().and_then(|m| m.chains.first()) else {
            return Err(format!(
                "Structure '{}' contains no polymer chains for B-factor pLDDT extraction.",
                self.title
            ));
        };
        if c0.residues.is_empty() {
            return Err(format!(
                "Structure '{}' contains zero polymer residues for B-factor pLDDT extraction.",
                self.title
            ));
        }
        let mut raw_b = Vec::with_capacity(c0.residues.len());
        for res in &c0.residues {
            let b_opt = res
                .atoms
                .iter()
                .find(|a| a.atom_name == "CA")
                .map(|a| a.b_factor as f64)
                .or_else(|| {
                    let mut sum = 0.0f64;
                    let mut cnt = 0usize;
                    for a in &res.atoms {
                        if matches!(a.atom_name.as_str(), "N" | "CA" | "C" | "O") {
                            sum += a.b_factor as f64;
                            cnt += 1;
                        }
                    }
                    (cnt > 0).then_some(sum / (cnt as f64))
                });
            let Some(bv) = b_opt else {
                return Err(format!(
                    "Structure '{}' residue {}{} lacks backbone B-factors.",
                    self.title, res.res_name, res.seq_id
                ));
            };
            raw_b.push(bv);
        }
        validate_slice(&raw_b)
    }

    /// Re-align `sequence_idx` on polymer residues to an external NMR [`Reference`] sequence when
    /// loaded independently, estimating integer numbering offset (`pdb_seq_id = nmr_seq_id + delta`)
    /// or applying an explicit `manual_offset` on the selected chain (`T28.5`).
    pub fn bind_to_nmr_sequence_with_options(
        &mut self,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
        target_chain: Option<char>,
        manual_offset: Option<i32>,
    ) -> SequenceAlignmentOffsetReport {
        if nmr_seq.is_empty() {
            return SequenceAlignmentOffsetReport::default();
        }
        let mut seq_id_to_pos: HashMap<i32, usize> = HashMap::with_capacity(nmr_seq_ids.len());
        for pos in 0..nmr_seq.len() {
            let sid = nmr_seq_ids.get(pos).copied().unwrap_or((pos + 1) as i32);
            seq_id_to_pos.entry(sid).or_insert(pos);
        }

        let align_chain_id = target_chain.or_else(|| {
            self.models
                .first()
                .and_then(|m| m.chains.first())
                .map(|c| c.chain_id)
        });

        let report = if let Some(delta) = manual_offset {
            let mut matched = 0usize;
            let mut overlapping = 0usize;
            if let Some(ch) = self.models.first().and_then(|m| {
                m.chains
                    .iter()
                    .find(|c| Some(c.chain_id) == align_chain_id)
                    .or_else(|| m.chains.first())
            }) {
                for res in &ch.residues {
                    if let Some(nmr_sid) = res.seq_id.checked_sub(delta) {
                        if let Some(&pos) = seq_id_to_pos.get(&nmr_sid) {
                            overlapping += 1;
                            if canonical_aa_3(&nmr_seq[pos]) == canonical_aa_3(&res.res_name) {
                                matched += 1;
                            }
                        }
                    }
                }
            }
            SequenceAlignmentOffsetReport {
                offset: delta,
                matched_residues: matched,
                overlapping_positions: overlapping,
                identity_fraction: if overlapping > 0 {
                    (matched as f64) / (overlapping as f64)
                } else {
                    0.0
                },
            }
        } else if let Some(ch) = self.models.first().and_then(|m| {
            m.chains
                .iter()
                .find(|c| Some(c.chain_id) == align_chain_id)
                .or_else(|| m.chains.first())
        }) {
            let pdb_pairs: Vec<(i32, &str)> = ch
                .residues
                .iter()
                .map(|r| (r.seq_id, r.res_name.as_str()))
                .collect();
            estimate_residue_alignment_offset(nmr_seq, nmr_seq_ids, &pdb_pairs)
        } else {
            SequenceAlignmentOffsetReport::default()
        };

        let offset = report.offset;
        let allow_legacy_pos_fallback =
            manual_offset.is_none() && offset == 0 && report.matched_residues == 0;

        let map_res = |seq_id: i32, fallback_idx: usize, res_name: &str| -> Option<usize> {
            if let Some(nmr_sid) = seq_id.checked_sub(offset) {
                if let Some(&pos) = seq_id_to_pos.get(&nmr_sid) {
                    return Some(pos);
                }
            }
            if allow_legacy_pos_fallback {
                if seq_id >= 1 && ((seq_id - 1) as usize) < nmr_seq.len() {
                    let k = (seq_id - 1) as usize;
                    if nmr_seq[k].eq_ignore_ascii_case(res_name) || nmr_seq.len() > fallback_idx {
                        return Some(k);
                    }
                }
                return (fallback_idx < nmr_seq.len()).then_some(fallback_idx);
            }
            None
        };

        for model in &mut self.models {
            for (c_idx, chain) in model.chains.iter_mut().enumerate() {
                let is_target = match target_chain {
                    Some(tc) => chain.chain_id == tc,
                    None => c_idx == 0,
                };
                if !is_target {
                    for res in &mut chain.residues {
                        res.sequence_idx = None;
                    }
                    continue;
                }
                let any_author_id_match = !nmr_seq_ids.is_empty()
                    && chain
                        .residues
                        .iter()
                        .any(|r| seq_id_to_pos.contains_key(&r.seq_id));
                for (r_idx, res) in chain.residues.iter_mut().enumerate() {
                    res.sequence_idx = if any_author_id_match {
                        seq_id_to_pos.get(&res.seq_id).copied()
                    } else {
                        map_res(res.seq_id, r_idx, &res.res_name)
                    };
                }
            }
        }
        self.rebuild_coord_lookup();
        report
    }

    /// Re-align `sequence_idx` on polymer residues to an external NMR [`Reference`] sequence when
    /// loaded independently (matching by estimated residue-numbering offset or direct `seq_id`).
    pub fn bind_to_nmr_sequence(&mut self, nmr_seq: &[String], nmr_seq_ids: &[i32]) {
        let _ = self.bind_to_nmr_sequence_with_options(nmr_seq, nmr_seq_ids, None, None);
    }

    fn rebuild_coord_lookup(&mut self) {
        if !self.models.is_empty() {
            let num_models = self.models.len();
            let all_iter = self.models.iter().enumerate().flat_map(|(m_idx, m)| {
                let polymer_iter = m.chains.iter().flat_map(move |c| {
                    c.residues.iter().flat_map(move |r| {
                        r.atoms.iter().map(move |a| {
                            (
                                m_idx,
                                c.chain_id,
                                r.seq_id,
                                r.sequence_idx,
                                r.res_name.as_str(),
                                a.atom_name.as_str(),
                                a.pos,
                            )
                        })
                    })
                });
                let het_iter = m.het_atoms.iter().map(move |a| {
                    (
                        m_idx,
                        a.chain_id,
                        a.seq_id,
                        None,
                        a.res_name.as_str(),
                        a.atom_name.as_str(),
                        a.pos,
                    )
                });
                polymer_iter.chain(het_iter)
            });
            self.coord_lookup = AtomCoordLookup::from_ensemble_atom_tuples(num_models, all_iter);
        }
    }
}

// ============================================================================
// 3. Amino-Acid, Metal Cofactor & Altloc Normalization Helpers
// ============================================================================

#[inline]
fn is_standard_amino_acid(res_name: &str) -> bool {
    matches!(
        res_name,
        "ALA"
            | "ARG"
            | "ASN"
            | "ASP"
            | "CYS"
            | "GLN"
            | "GLU"
            | "GLY"
            | "HIS"
            | "HID"
            | "HIE"
            | "HIP"
            | "ILE"
            | "LEU"
            | "LYS"
            | "MET"
            | "PHE"
            | "PRO"
            | "SER"
            | "THR"
            | "TRP"
            | "TYR"
            | "VAL"
            | "SEC"
            | "PYL"
    )
}

#[inline]
fn is_solvent_res(res_name: &str) -> bool {
    matches!(res_name, "HOH" | "WAT" | "DOD" | "D2O" | "SOL")
}

#[inline]
fn is_metal_element(elem: &str) -> bool {
    matches!(
        elem,
        "ZN" | "FE"
            | "CU"
            | "MN"
            | "CO"
            | "NI"
            | "MG"
            | "CA"
            | "NA"
            | "K"
            | "CD"
            | "HG"
            | "GD"
            | "TB"
            | "DY"
            | "TM"
            | "YB"
            | "LU"
            | "EU"
            | "LA"
            | "PT"
            | "MO"
            | "W"
            | "V"
    )
}

fn infer_clean_element(raw_elem: &str, atom_name: &str, res_name: &str, is_hetatm: bool) -> String {
    let trimmed = raw_elem.trim().to_ascii_uppercase();
    let cleaned: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if !cleaned.is_empty() {
        if !is_hetatm && is_standard_amino_acid(res_name) && cleaned == "CA" && atom_name == "CA" {
            return "C".to_string();
        }
        return cleaned;
    }

    let alpha: String = atom_name
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();

    if !is_hetatm && is_standard_amino_acid(res_name) {
        return alpha
            .chars()
            .next()
            .map(|c| {
                if c == 'D' {
                    "H".to_string()
                } else {
                    c.to_string()
                }
            })
            .unwrap_or_else(|| "C".to_string());
    }

    if is_metal_element(&alpha)
        && (res_name == alpha || matches!(res_name, "FES" | "SF4" | "F3S" | "HEM" | "HEC"))
    {
        return alpha;
    }
    alpha
        .chars()
        .next()
        .map(|c| c.to_string())
        .unwrap_or_else(|| "C".to_string())
}

#[derive(Clone, Debug)]
struct RawAtomRecord {
    model_num: usize,
    serial: u32,
    atom_name: String,
    alt_loc: char,
    res_name: String,
    chain_id: char,
    seq_id: i32,
    ins_code: char,
    pos: [f32; 3],
    occupancy: f32,
    b_factor: f32,
    element: String,
    is_hetatm: bool,
}

impl RawAtomRecord {
    /// Normalize `MSE` -> `MET` (`SE` -> `SD`, `S`) and promote selenomethionine to polymer atom.
    fn normalize_mse(&mut self) {
        if self.res_name == "MSE" {
            self.res_name = "MET".to_string();
            self.is_hetatm = false;
            if self.atom_name == "SE" {
                self.atom_name = "SD".to_string();
                self.element = "S".to_string();
            }
        }
    }

    /// Priority score for resolving alternate conformations (`' '` > higher occupancy > `'A'` > `'B'`).
    /// Ensures `B`-only altloc atoms are retained when `' '` and `'A'` are absent!
    #[inline]
    fn altloc_priority(&self) -> (u8, i32, i32) {
        let blank_rank = if matches!(self.alt_loc, ' ' | '.' | '?') {
            2u8
        } else {
            1u8
        };
        let occ_milli = (self.occupancy.clamp(0.0, 10.0) * 1000.0).round() as i32;
        let char_tiebreak = -(self.alt_loc.to_ascii_uppercase() as i32);
        (blank_rank, occ_milli, char_tiebreak)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SsSpan {
    chain_id: char,
    start_seq: i32,
    end_seq: i32,
    kind: SecondaryStructureKind,
}

#[derive(Clone, Debug)]
struct QaLocalMetricRow {
    model_id: usize,
    chain_id: char,
    seq_id: i32,
    /// `None` when the `_ma_qa_metric_local` loop has no `metric_id` column.
    metric_id: Option<String>,
    value: f64,
}

#[derive(Clone, Debug, Default)]
struct PlddtIngestHints {
    /// Shared nmr-core `pLDDT` provenance evidence (`21F:B1`): the GUI applies exactly the
    /// [`PlddtProvenanceEvidence::verdict`] rule used by `af_concordance`, `struct_shifts`, and
    /// `af_assign_priors`.
    prov_ev: PlddtProvenanceEvidence,
    qa_local_rows: Vec<QaLocalMetricRow>,
    is_experimental_method: bool,
    is_computational_hint: bool,
    force_bfactor_plddt: bool,
}

#[inline]
fn text_declares_experimental_method(raw: &str) -> bool {
    let up = raw.to_ascii_uppercase();
    up.contains("X-RAY")
        || up.contains("DIFFRACTION")
        || up.contains("SOLUTION NMR")
        || up.contains("SOLID-STATE NMR")
        || up.contains("ELECTRON MICROSCOPY")
        || up.contains("CRYO-EM")
        || up.contains("NMR ENSEMBLE")
}

#[inline]
fn text_declares_computational_model(raw: &str) -> bool {
    let up = raw.to_ascii_uppercase();
    up.contains("ALPHAFOLD")
        || up.contains("BOLTZ")
        || up.contains("COLABFOLD")
        || up.contains("ESMFOLD")
        || up.contains("ROSETTAFOLD")
        || up.contains("MODELARCHIVE")
        || up.contains("THEORETICAL MODEL")
}

fn normalize_plddt_vec_if_unit_scale(vals: &mut [f64]) -> bool {
    if vals.is_empty() {
        return false;
    }
    let all_in_unit = vals.iter().all(|&v| (0.0..=1.0).contains(&v));
    if !all_in_unit {
        for v in vals.iter_mut() {
            *v = v.clamp(0.0, 100.0);
        }
        return false;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };
    let max_v = sorted.last().copied().unwrap_or(0.0);
    if median > 0.15 && max_v <= 1.0 {
        for v in vals.iter_mut() {
            *v = (*v * 100.0).clamp(0.0, 100.0);
        }
        true
    } else {
        false
    }
}

// ============================================================================
// 4. Safe `.pdb` & `.cif`/`.mmcif` Parsers
// ============================================================================

/// Free-function wrapper for [`StructureEnsemble3d::require_predicted_model`].
pub fn require_predicted_model(
    ensemble: &StructureEnsemble3d,
    treat_as_model: bool,
) -> Result<(), String> {
    ensemble.require_predicted_model(treat_as_model)
}

/// Alias matching [`parse_pdb_ensemble_with_options`] for callers toggling explicit B-factor opt-in.
pub fn parse_pdb_ensemble_with_plddt_override(
    text: &str,
    force_bfactor_plddt: bool,
) -> Result<StructureEnsemble3d, String> {
    parse_pdb_ensemble_with_options(text, force_bfactor_plddt)
}

/// Auto-detect `.cif`/`.mmcif` vs `.pdb` format from text content and parse into a superposed
/// [`StructureEnsemble3d`].
pub fn parse_structure_auto(text: &str) -> Result<StructureEnsemble3d, String> {
    parse_structure_with_options(text, false)
}

/// Auto-detect `.cif`/`.mmcif` vs `.pdb` format and parse with explicit control over whether
/// experimental `B_iso` / `tempFactor` columns are forced into `pLDDT` (`force_bfactor_plddt`).
pub fn parse_structure_with_options(
    text: &str,
    force_bfactor_plddt: bool,
) -> Result<StructureEnsemble3d, String> {
    if text.len() > MAX_STRUCTURE_TEXT_BYTES {
        return Err(format!(
            "Coordinate input size ({} bytes) exceeds 64 MiB limit",
            text.len()
        ));
    }
    let looks_like_cif = text.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("data_") || t.starts_with("_atom_site.") || t.starts_with("_ma_qa_metric")
    });
    if looks_like_cif {
        parse_mmcif_ensemble_with_options(text, force_bfactor_plddt)
    } else {
        parse_pdb_ensemble_with_options(text, force_bfactor_plddt)
    }
}

/// Parse a Protein Data Bank (`.pdb` / `.ent`) single structure or multi-`MODEL` NMR ensemble
/// using strictly byte-safe ASCII column access (zero `&str` byte-offset slicing).
pub fn parse_pdb_ensemble(text: &str) -> Result<StructureEnsemble3d, String> {
    parse_pdb_ensemble_with_options(text, false)
}

/// Parse a `.pdb` coordinate text with optional `force_bfactor_plddt` override.
pub fn parse_pdb_ensemble_with_options(
    text: &str,
    force_bfactor_plddt: bool,
) -> Result<StructureEnsemble3d, String> {
    if text.len() > MAX_STRUCTURE_TEXT_BYTES {
        return Err(format!(
            "PDB input size ({} bytes) exceeds 64 MiB limit",
            text.len()
        ));
    }
    let mut title_parts: Vec<String> = Vec::new();
    let mut header_fallback = String::new();
    let mut ss_spans: Vec<SsSpan> = Vec::new();
    let mut raw_atoms: Vec<RawAtomRecord> = Vec::new();
    let mut current_model: usize = 1;
    let mut saw_explicit_model = false;
    let mut auto_model_counter = 0usize;
    let mut hints = PlddtIngestHints {
        force_bfactor_plddt,
        ..PlddtIngestHints::default()
    };

    for (line_idx, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();
        let rec_prefix = bytes.get(0..6).unwrap_or(bytes);

        if rec_prefix.starts_with(b"TITLE ") {
            let body: String = line.chars().skip(10).collect();
            let trimmed = body.trim();
            if !trimmed.is_empty() {
                title_parts.push(trimmed.to_string());
            }
            continue;
        }
        if rec_prefix.starts_with(b"HEADER") {
            let body: String = line.chars().skip(10).take(56).collect();
            let trimmed = body.trim();
            if !trimmed.is_empty() {
                if text_declares_experimental_method(trimmed) {
                    hints.is_experimental_method = true;
                }
                if header_fallback.is_empty() {
                    header_fallback = trimmed.to_string();
                }
            }
            continue;
        }
        if rec_prefix.starts_with(b"EXPDTA") {
            let body: String = line.chars().skip(6).collect();
            let trimmed = body.trim();
            if text_declares_experimental_method(trimmed) {
                hints.is_experimental_method = true;
            }
            if text_declares_computational_model(trimmed) {
                hints.is_computational_hint = true;
            }
            continue;
        }
        if rec_prefix.starts_with(b"REMARK") {
            continue;
        }
        if rec_prefix.starts_with(b"MODEL ") || rec_prefix == b"MODEL" {
            saw_explicit_model = true;
            auto_model_counter += 1;
            let rest: String = line.chars().skip(5).collect();
            current_model = rest
                .split_whitespace()
                .next()
                .and_then(|t| t.parse::<usize>().ok())
                .filter(|&m| m > 0)
                .unwrap_or(auto_model_counter);
            continue;
        }
        if rec_prefix.starts_with(b"ENDMDL") {
            if saw_explicit_model {
                current_model = current_model.saturating_add(1);
            }
            continue;
        }
        if rec_prefix.starts_with(b"HELIX ") {
            if let (Ok(ch_s), Ok(s0), Ok(s1)) = (
                pdb_ascii_col(bytes, 19, 20),
                pdb_ascii_col(bytes, 21, 25),
                pdb_ascii_col(bytes, 33, 37),
            ) {
                let chain_id = ch_s.chars().next().unwrap_or('A');
                if let (Ok(a), Ok(b)) = (s0.trim().parse::<i32>(), s1.trim().parse::<i32>()) {
                    ss_spans.push(SsSpan {
                        chain_id: if chain_id == ' ' { 'A' } else { chain_id },
                        start_seq: a.min(b),
                        end_seq: a.max(b),
                        kind: SecondaryStructureKind::Helix,
                    });
                }
            }
            continue;
        }
        if rec_prefix.starts_with(b"SHEET ") {
            if let (Ok(ch_s), Ok(s0), Ok(s1)) = (
                pdb_ascii_col(bytes, 21, 22),
                pdb_ascii_col(bytes, 22, 26),
                pdb_ascii_col(bytes, 33, 37),
            ) {
                let chain_id = ch_s.chars().next().unwrap_or('A');
                if let (Ok(a), Ok(b)) = (s0.trim().parse::<i32>(), s1.trim().parse::<i32>()) {
                    ss_spans.push(SsSpan {
                        chain_id: if chain_id == ' ' { 'A' } else { chain_id },
                        start_seq: a.min(b),
                        end_seq: a.max(b),
                        kind: SecondaryStructureKind::Sheet,
                    });
                }
            }
            continue;
        }

        let is_atom = rec_prefix == b"ATOM  ";
        let is_hetatm = rec_prefix == b"HETATM";
        if !is_atom && !is_hetatm {
            continue;
        }

        let ctx = format!("PDB line {}", line_idx + 1);
        if bytes.len() < 54 {
            return Err(format!(
                "Truncated ATOM/HETATM record (< 54 columns) at {ctx}"
            ));
        }

        let serial = pdb_ascii_col(bytes, 6, 11)?
            .trim()
            .parse::<u32>()
            .unwrap_or((raw_atoms.len() + 1) as u32);
        let atom_name = pdb_ascii_col(bytes, 12, 16)?.trim().to_ascii_uppercase();
        if atom_name.is_empty() {
            return Err(format!("Empty atom name at {ctx}"));
        }
        let alt_loc = pdb_ascii_col(bytes, 16, 17)?.chars().next().unwrap_or(' ');
        let res_name = pdb_ascii_col(bytes, 17, 20)?.trim().to_ascii_uppercase();
        if res_name.is_empty() {
            return Err(format!("Empty residue name at {ctx}"));
        }
        let raw_chain = pdb_ascii_col(bytes, 21, 22)?.chars().next().unwrap_or('A');
        let chain_id = if raw_chain == ' ' { 'A' } else { raw_chain };
        let seq_id_str = pdb_ascii_col(bytes, 22, 26)?.trim();
        let seq_id: i32 = seq_id_str
            .parse()
            .map_err(|_| format!("Invalid residue sequence number '{seq_id_str}' at {ctx}"))?;
        let ins_code = pdb_ascii_col(bytes, 26, 27)?.chars().next().unwrap_or(' ');

        let x_val = parse_finite_f64_token(pdb_ascii_col(bytes, 30, 38)?, "X", &ctx)?;
        let y_val = parse_finite_f64_token(pdb_ascii_col(bytes, 38, 46)?, "Y", &ctx)?;
        let z_val = parse_finite_f64_token(pdb_ascii_col(bytes, 46, 54)?, "Z", &ctx)?;
        let pos = [
            validate_finite_coord(x_val, 'X', &ctx)?,
            validate_finite_coord(y_val, 'Y', &ctx)?,
            validate_finite_coord(z_val, 'Z', &ctx)?,
        ];

        let occupancy = pdb_ascii_col(bytes, 54, 60)
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        let b_factor = match pdb_ascii_col(bytes, 60, 66).ok().map(str::trim) {
            Some(s) if !s.is_empty() => {
                let bf: f32 = s
                    .parse()
                    .map_err(|_| format!("Malformed tempFactor '{s}' at {ctx}"))?;
                if !bf.is_finite() {
                    return Err(format!("Non-finite tempFactor '{s}' at {ctx}"));
                }
                bf
            }
            _ => 0.0,
        };
        let raw_elem = pdb_ascii_col(bytes, 76, 78).unwrap_or("");
        let element = infer_clean_element(raw_elem, &atom_name, &res_name, is_hetatm);

        let mut rec = RawAtomRecord {
            model_num: if saw_explicit_model { current_model } else { 1 },
            serial,
            atom_name,
            alt_loc,
            res_name,
            chain_id,
            seq_id,
            ins_code,
            pos,
            occupancy,
            b_factor,
            element,
            is_hetatm,
        };
        rec.normalize_mse();
        if !is_solvent_res(&rec.res_name) {
            raw_atoms.push(rec);
        }
    }

    if raw_atoms.is_empty() {
        return Err("No valid ATOM/HETATM coordinates found in PDB input".to_string());
    }

    let title = if !title_parts.is_empty() {
        title_parts.join(" ")
    } else if !header_fallback.is_empty() {
        header_fallback
    } else {
        "PDB Structure".to_string()
    };

    finalize_structure_ensemble(title, raw_atoms, &ss_spans, &hints)
}

#[derive(Clone, Debug)]
struct CifToken {
    text: String,
    is_quoted: bool,
}

#[inline]
fn is_cif_control_token(tok: &CifToken) -> bool {
    !tok.is_quoted
        && (tok.text.starts_with('_')
            || tok.text.eq_ignore_ascii_case("loop_")
            || tok.text.starts_with("data_")
            || tok.text.eq_ignore_ascii_case("stop_")
            || tok.text.starts_with("save_"))
}

/// Tokenize a single mmCIF line using Unicode `chars()` iteration (zero byte-offset slicing),
/// preserving `is_quoted` so quoted values starting with `'_'`, `'loop_'`, or `'data_'` can never
/// be mistaken for CIF tags or block/loop keywords.
fn tokenize_cif_line(line: &str, out: &mut Vec<CifToken>) {
    let mut chars = line.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '#' {
            break;
        }
        if ch == '\'' || ch == '"' {
            let quote = ch;
            chars.next();
            let mut buf = String::new();
            while let Some(c) = chars.next() {
                if c == quote && chars.peek().is_none_or(|n| n.is_whitespace()) {
                    break;
                }
                buf.push(c);
            }
            out.push(CifToken {
                text: buf,
                is_quoted: true,
            });
        } else {
            let mut buf = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                buf.push(c);
                chars.next();
            }
            out.push(CifToken {
                text: buf,
                is_quoted: false,
            });
        }
    }
}

/// Parse a Macromolecular Crystallographic Information File (`.cif` / `.mmcif`) `_atom_site` loop
/// into a superposed [`StructureEnsemble3d`] using safe Unicode tokenization.
pub fn parse_mmcif_ensemble(text: &str) -> Result<StructureEnsemble3d, String> {
    parse_mmcif_ensemble_with_options(text, false)
}

/// Parse an `.mmcif`/`.cif` coordinate file with explicit `force_bfactor_plddt` control,
/// extracting ModelArchive `_ma_qa_metric_local` `pLDDT` and `_exptl.method` provenance.
pub fn parse_mmcif_ensemble_with_options(
    text: &str,
    force_bfactor_plddt: bool,
) -> Result<StructureEnsemble3d, String> {
    if text.len() > MAX_STRUCTURE_TEXT_BYTES {
        return Err(format!(
            "mmCIF input size ({} bytes) exceeds 64 MiB limit",
            text.len()
        ));
    }
    let mut tokens: Vec<CifToken> = Vec::new();
    let mut in_semicolon_block = false;
    let mut semi_buf = String::new();

    for line in text.lines() {
        if in_semicolon_block {
            if line.starts_with(';') {
                tokens.push(CifToken {
                    text: semi_buf.trim().to_string(),
                    is_quoted: true,
                });
                semi_buf.clear();
                in_semicolon_block = false;
                let rest: String = line.chars().skip(1).collect();
                tokenize_cif_line(&rest, &mut tokens);
            } else {
                if !semi_buf.is_empty() {
                    semi_buf.push(' ');
                }
                semi_buf.push_str(line.trim());
            }
        } else if line.starts_with(';') {
            in_semicolon_block = true;
            let rest: String = line.chars().skip(1).collect();
            if !rest.trim().is_empty() {
                semi_buf.push_str(rest.trim());
            }
        } else {
            tokenize_cif_line(line, &mut tokens);
        }
    }

    let mut title = String::new();
    let mut raw_atoms: Vec<RawAtomRecord> = Vec::new();
    let mut hints = PlddtIngestHints {
        force_bfactor_plddt,
        ..PlddtIngestHints::default()
    };
    let mut single_qa_id = String::new();
    let mut single_qa_name = String::new();
    let mut single_qa_mode = String::new();
    let mut single_qa_type = String::new();
    let mut idx = 0usize;

    while idx < tokens.len() {
        let tok = &tokens[idx];
        if !tok.is_quoted && title.is_empty() && tok.text.starts_with("data_") {
            title = tok.text.chars().skip(5).collect();
            if is_afdb_entry_id(&title) {
                hints.prov_ev.recognized_predictor_header = true;
                hints.is_computational_hint = true;
            }
            idx += 1;
            continue;
        }
        if !tok.is_quoted && idx + 1 < tokens.len() && tok.text.starts_with('_') {
            let tag_low = tok.text.to_ascii_lowercase();
            if tag_low == "_struct.title" {
                let t = tokens[idx + 1].text.trim();
                if !t.is_empty() && (tokens[idx + 1].is_quoted || (t != "." && t != "?")) {
                    title = t.to_string();
                }
                idx += 2;
                continue;
            }
            if tag_low == "_exptl.method" {
                let val = tokens[idx + 1].text.trim();
                if text_declares_experimental_method(val) {
                    hints.is_experimental_method = true;
                }
                if text_declares_computational_model(val) {
                    hints.is_computational_hint = true;
                }
                idx += 2;
                continue;
            }
            // Generic ModelArchive blocks (`_ma_protocol_step`, `_ma_model_list`, `_ma_data`) are
            // NOT pLDDT provenance (`21F:B1`): SWISS-MODEL QMEANDisCo entries carry them too.
            if tag_low == "_entry.id" && is_afdb_entry_id(&tokens[idx + 1].text) {
                hints.prov_ev.recognized_predictor_header = true;
                hints.is_computational_hint = true;
                idx += 2;
                continue;
            }
            if tag_low == "_software.name" {
                if text_declares_computational_model(&tokens[idx + 1].text) {
                    hints.is_computational_hint = true;
                }
                if is_recognized_predictor_software(&tokens[idx + 1].text) {
                    hints.prov_ev.recognized_predictor_header = true;
                }
                idx += 2;
                continue;
            }
            if tag_low == "_ma_qa_metric.id" {
                single_qa_id = tokens[idx + 1].text.trim().to_string();
                idx += 2;
                continue;
            }
            if tag_low == "_ma_qa_metric.name" {
                single_qa_name = tokens[idx + 1].text.trim().to_string();
                idx += 2;
                continue;
            }
            if tag_low == "_ma_qa_metric.mode" {
                single_qa_mode = tokens[idx + 1].text.trim().to_string();
                idx += 2;
                continue;
            }
            if tag_low == "_ma_qa_metric.type" {
                single_qa_type = tokens[idx + 1].text.trim().to_string();
                idx += 2;
                continue;
            }
        }
        if !tok.is_quoted && tok.text.eq_ignore_ascii_case("loop_") {
            idx += 1;
            let mut headers: Vec<String> = Vec::new();
            while idx < tokens.len() && !tokens[idx].is_quoted && tokens[idx].text.starts_with('_')
            {
                headers.push(tokens[idx].text.to_ascii_lowercase());
                idx += 1;
            }
            let ncols = headers.len();
            if ncols == 0 {
                continue;
            }

            let col_of = |names: &[&str]| -> Option<usize> {
                names
                    .iter()
                    .find_map(|target| headers.iter().position(|h| h == target))
            };

            let is_atom_site = headers.iter().any(|h| h.starts_with("_atom_site."));
            let is_exptl = headers.iter().any(|h| h.starts_with("_exptl."));
            let is_qa_metric = headers.iter().any(|h| h.starts_with("_ma_qa_metric."));
            let is_qa_local = headers
                .iter()
                .any(|h| h.starts_with("_ma_qa_metric_local."));

            if !is_atom_site {
                let loop_start = idx;
                while idx < tokens.len() && !is_cif_control_token(&tokens[idx]) {
                    idx += 1;
                }
                let n_vals = idx - loop_start;
                if !n_vals.is_multiple_of(ncols) {
                    return Err(format!(
                        "Truncated mmCIF loop ({}) row: {} values is not a multiple of {ncols} columns",
                        headers[0], n_vals
                    ));
                }
                let loop_vals = &tokens[loop_start..idx];
                if is_exptl {
                    if let Some(cm) = col_of(&["_exptl.method"]) {
                        for row in loop_vals.chunks_exact(ncols) {
                            let m = row[cm].text.trim();
                            if text_declares_experimental_method(m) {
                                hints.is_experimental_method = true;
                            }
                            if text_declares_computational_model(m) {
                                hints.is_computational_hint = true;
                            }
                        }
                    }
                } else if is_qa_metric {
                    let c_id = col_of(&["_ma_qa_metric.id"]);
                    let c_name = col_of(&["_ma_qa_metric.name"]);
                    let c_mode = col_of(&["_ma_qa_metric.mode"]);
                    let c_type = col_of(&["_ma_qa_metric.type"]);
                    for row in loop_vals.chunks_exact(ncols) {
                        let get = |c: Option<usize>| c.map(|c| row[c].text.as_str()).unwrap_or("");
                        hints
                            .prov_ev
                            .push_metric(get(c_id), get(c_name), get(c_type), get(c_mode));
                    }
                } else if let Some(cn) = col_of(&["_software.name"]) {
                    for row in loop_vals.chunks_exact(ncols) {
                        if text_declares_computational_model(&row[cn].text) {
                            hints.is_computational_hint = true;
                        }
                        if is_recognized_predictor_software(&row[cn].text) {
                            hints.prov_ev.recognized_predictor_header = true;
                        }
                    }
                } else if is_qa_local {
                    hints.is_computational_hint = true;
                    let c_asym = col_of(&[
                        "_ma_qa_metric_local.label_asym_id",
                        "_ma_qa_metric_local.auth_asym_id",
                    ]);
                    let c_seq = col_of(&[
                        "_ma_qa_metric_local.label_seq_id",
                        "_ma_qa_metric_local.auth_seq_id",
                    ])
                    .ok_or_else(|| {
                        "mmCIF _ma_qa_metric_local missing label_seq_id column".to_string()
                    })?;
                    let c_mid = col_of(&["_ma_qa_metric_local.metric_id"]);
                    let c_val = col_of(&["_ma_qa_metric_local.metric_value"]).ok_or_else(|| {
                        "mmCIF _ma_qa_metric_local missing metric_value column".to_string()
                    })?;
                    let c_mod = col_of(&["_ma_qa_metric_local.model_id"]);

                    for (r_idx, row) in loop_vals.chunks_exact(ncols).enumerate() {
                        let ctx = format!("mmCIF _ma_qa_metric_local row {}", r_idx + 1);
                        let chain_id = c_asym
                            .and_then(|c| row[c].text.chars().next())
                            .filter(|&ch| ch != '.' && ch != '?')
                            .unwrap_or('A');
                        let seq_id: i32 = row[c_seq].text.trim().parse().map_err(|_| {
                            format!(
                                "Malformed label_seq_id '{}' at {ctx}",
                                row[c_seq].text.trim()
                            )
                        })?;
                        let metric_id = c_mid.map(|c| row[c].text.trim().to_string());
                        hints.prov_ev.local_row_metric_ids.push(metric_id.clone());
                        let value = parse_finite_f64_token(&row[c_val].text, "metric_value", &ctx)?;
                        let model_id = c_mod
                            .and_then(|c| row[c].text.trim().parse::<usize>().ok())
                            .filter(|&m| m > 0)
                            .unwrap_or(1);
                        hints.qa_local_rows.push(QaLocalMetricRow {
                            model_id,
                            chain_id,
                            seq_id,
                            metric_id,
                            value,
                        });
                    }
                }
                continue;
            }

            let c_group = col_of(&["_atom_site.group_pdb"]);
            let c_serial = col_of(&["_atom_site.id"]);
            let c_symbol = col_of(&["_atom_site.type_symbol"]);
            let c_atom = col_of(&["_atom_site.auth_atom_id", "_atom_site.label_atom_id"])
                .ok_or_else(|| "mmCIF _atom_site missing atom_id column".to_string())?;
            let c_alt = col_of(&["_atom_site.label_alt_id"]);
            let c_comp = col_of(&["_atom_site.auth_comp_id", "_atom_site.label_comp_id"])
                .ok_or_else(|| "mmCIF _atom_site missing comp_id column".to_string())?;
            let c_asym = col_of(&["_atom_site.auth_asym_id", "_atom_site.label_asym_id"]);
            let c_seq = col_of(&["_atom_site.auth_seq_id", "_atom_site.label_seq_id"])
                .ok_or_else(|| "mmCIF _atom_site missing seq_id column".to_string())?;
            let c_ins = col_of(&["_atom_site.pdbx_pdb_ins_code"]);
            let c_x = col_of(&["_atom_site.cartn_x"])
                .ok_or_else(|| "mmCIF _atom_site missing Cartn_x column".to_string())?;
            let c_y = col_of(&["_atom_site.cartn_y"])
                .ok_or_else(|| "mmCIF _atom_site missing Cartn_y column".to_string())?;
            let c_z = col_of(&["_atom_site.cartn_z"])
                .ok_or_else(|| "mmCIF _atom_site missing Cartn_z column".to_string())?;
            let c_occ = col_of(&["_atom_site.occupancy"]);
            let c_bfac = col_of(&["_atom_site.b_iso_or_equiv"]);
            let c_model = col_of(&["_atom_site.pdbx_pdb_model_num"]);

            let mut row_num = 0usize;
            while idx < tokens.len() {
                let first = &tokens[idx];
                if is_cif_control_token(first) {
                    break;
                }
                row_num += 1;
                if let Some(ctrl_off) = tokens[idx..]
                    .iter()
                    .take(ncols)
                    .position(is_cif_control_token)
                {
                    return Err(format!(
                        "Truncated mmCIF _atom_site row {row_num}: expected {ncols} columns before '{}', got {ctrl_off}",
                        tokens[idx + ctrl_off].text
                    ));
                }
                if idx + ncols > tokens.len() {
                    return Err(format!(
                        "Truncated mmCIF _atom_site row {row_num}: expected {ncols} columns, got {}",
                        tokens.len() - idx
                    ));
                }
                let row = &tokens[idx..idx + ncols];
                idx += ncols;

                let ctx = format!("mmCIF _atom_site row {row_num}");
                let group = c_group.map(|c| row[c].text.as_str()).unwrap_or("ATOM");
                let is_hetatm = group.eq_ignore_ascii_case("HETATM");
                let serial = c_serial
                    .and_then(|c| row[c].text.parse::<u32>().ok())
                    .unwrap_or(row_num as u32);
                let atom_name = row[c_atom].text.trim().to_ascii_uppercase();
                let alt_loc = c_alt
                    .and_then(|c| row[c].text.chars().next())
                    .map(|ch| if ch == '.' || ch == '?' { ' ' } else { ch })
                    .unwrap_or(' ');
                let res_name = row[c_comp].text.trim().to_ascii_uppercase();
                let chain_id = c_asym
                    .and_then(|c| row[c].text.chars().next())
                    .filter(|&ch| ch != '.' && ch != '?')
                    .unwrap_or('A');
                let seq_id: i32 = row[c_seq].text.parse::<i32>().unwrap_or(row_num as i32);
                let ins_code = c_ins
                    .and_then(|c| row[c].text.chars().next())
                    .map(|ch| if ch == '.' || ch == '?' { ' ' } else { ch })
                    .unwrap_or(' ');

                let x_val = parse_finite_f64_token(&row[c_x].text, "Cartn_x", &ctx)?;
                let y_val = parse_finite_f64_token(&row[c_y].text, "Cartn_y", &ctx)?;
                let z_val = parse_finite_f64_token(&row[c_z].text, "Cartn_z", &ctx)?;
                let pos = [
                    validate_finite_coord(x_val, 'X', &ctx)?,
                    validate_finite_coord(y_val, 'Y', &ctx)?,
                    validate_finite_coord(z_val, 'Z', &ctx)?,
                ];

                let occupancy = c_occ
                    .and_then(|c| row[c].text.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0);
                let b_factor = match c_bfac.map(|c| row[c].text.trim()) {
                    Some(s) if !s.is_empty() && s != "." && s != "?" => {
                        let bf: f32 = s
                            .parse()
                            .map_err(|_| format!("Malformed B_iso_or_equiv '{s}' at {ctx}"))?;
                        if !bf.is_finite() {
                            return Err(format!("Non-finite B_iso_or_equiv '{s}' at {ctx}"));
                        }
                        bf
                    }
                    _ => 0.0,
                };
                let model_num = c_model
                    .and_then(|c| row[c].text.parse::<usize>().ok())
                    .filter(|&m| m > 0)
                    .unwrap_or(1);
                let raw_sym = c_symbol
                    .map(|c| row[c].text.as_str())
                    .filter(|&s| s != "." && s != "?")
                    .unwrap_or("");
                let element = infer_clean_element(raw_sym, &atom_name, &res_name, is_hetatm);

                let mut rec = RawAtomRecord {
                    model_num,
                    serial,
                    atom_name,
                    alt_loc,
                    res_name,
                    chain_id,
                    seq_id,
                    ins_code,
                    pos,
                    occupancy,
                    b_factor,
                    element,
                    is_hetatm,
                };
                rec.normalize_mse();
                if !is_solvent_res(&rec.res_name) {
                    raw_atoms.push(rec);
                }
            }
            continue;
        }
        idx += 1;
    }

    if !(single_qa_id.is_empty()
        && single_qa_name.is_empty()
        && single_qa_mode.is_empty()
        && single_qa_type.is_empty())
    {
        hints.prov_ev.push_metric(
            &single_qa_id,
            &single_qa_name,
            &single_qa_type,
            &single_qa_mode,
        );
    }

    if raw_atoms.is_empty() {
        return Err("No valid _atom_site coordinates found in mmCIF input".to_string());
    }
    if title.is_empty() {
        title = "mmCIF Structure".to_string();
    }

    finalize_structure_ensemble(title, raw_atoms, &[], &hints)
}

fn extract_ensemble_plddt(
    models: &[StructureModel3d],
    hints: &PlddtIngestHints,
) -> (Option<Vec<f64>>, bool, CoordinateProvenance) {
    let Some(c0) = models.first().and_then(|m| m.chains.first()) else {
        return (None, false, CoordinateProvenance::Unknown);
    };
    let n_res = c0.residues.len();
    if n_res == 0 {
        return (None, false, CoordinateProvenance::Unknown);
    }
    let first_model_num = models.first().map(|m| m.model_number).unwrap_or(1);

    // Single shared nmr-core rule (`21F:B1`): identical to `af_concordance`, `struct_shifts`, and
    // `af_assign_priors` (local pLDDT rows, or a recognized predictor header with NO declared QA
    // schema). Generic ModelArchive blocks never qualify.
    let verdict = hints.prov_ev.verdict();

    // 1. Primary path: `_ma_qa_metric_local` rows of a verified local (non-global) pLDDT metric.
    if verdict == PlddtProvenanceVerdict::LocalPlddtRows {
        let mut by_chain_seq: HashMap<(char, i32), f64> = HashMap::new();
        for row in &hints.qa_local_rows {
            if !hints.prov_ev.local_row_is_plddt(row.metric_id.as_deref()) {
                continue;
            }
            if row.model_id == first_model_num
                || !by_chain_seq.contains_key(&(row.chain_id, row.seq_id))
            {
                by_chain_seq.insert((row.chain_id, row.seq_id), row.value);
            }
        }

        if !by_chain_seq.is_empty() {
            let mut vals = Vec::with_capacity(n_res);
            let mut matched = 0usize;
            for (r_idx, res) in c0.residues.iter().enumerate() {
                let v = by_chain_seq
                    .get(&(c0.chain_id, res.seq_id))
                    .or_else(|| by_chain_seq.get(&(c0.chain_id, (r_idx + 1) as i32)))
                    .or_else(|| by_chain_seq.get(&('A', res.seq_id)))
                    .copied();
                if let Some(pv) = v {
                    vals.push(pv);
                    matched += 1;
                } else {
                    vals.push(50.0);
                }
            }
            if matched > 0 {
                let rescaled = normalize_plddt_vec_if_unit_scale(&mut vals);
                return (
                    Some(vals),
                    rescaled,
                    CoordinateProvenance::ModelArchiveQaMetric,
                );
            }
        }
    }

    // 2. Experimental `B_iso_or_equiv` / `tempFactor` guard (`X-RAY DIFFRACTION`, `SOLUTION NMR`, `EM`)
    if hints.is_experimental_method && !hints.force_bfactor_plddt {
        return (None, false, CoordinateProvenance::Experimental);
    }

    // 3. Computational `B_iso_or_equiv` / `tempFactor` fallback (`CA` or mean backbone heavy-atom)
    //    Fail-closed (`21.W1:P0-2`, `21F:B1`): ONLY accept B-factors as pLDDT when
    //    `force_bfactor_plddt` is true OR the shared verdict is `PredictorHeaderBfactor`
    //    (`data_AF-*` / `_entry.id AF-*` / AlphaFold-ColabFold-Boltz `_software.name` with no
    //    declared QA metric schema), AND values lie in `[0.0, 100.0]` with non-zero variance
    //    (`max_b - min_b > 1e-3`, rejecting constant `0.0` or `0.50`).
    let mut b_vals = Vec::with_capacity(n_res);
    let mut min_b = f64::INFINITY;
    let mut max_b = f64::NEG_INFINITY;
    let mut all_in_0_100 = true;
    for res in &c0.residues {
        let b_opt = res
            .atoms
            .iter()
            .find(|a| a.atom_name == "CA")
            .map(|a| a.b_factor as f64)
            .or_else(|| {
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for a in &res.atoms {
                    if matches!(a.atom_name.as_str(), "N" | "CA" | "C" | "O") {
                        sum += a.b_factor as f64;
                        cnt += 1;
                    }
                }
                (cnt > 0).then_some(sum / (cnt as f64))
            });
        let Some(bv) = b_opt.filter(|v| v.is_finite()) else {
            all_in_0_100 = false;
            break;
        };
        if !(0.0..=100.0).contains(&bv) {
            all_in_0_100 = false;
            break;
        }
        min_b = min_b.min(bv);
        max_b = max_b.max(bv);
        b_vals.push(bv);
    }

    let positive_provenance = verdict == PlddtProvenanceVerdict::PredictorHeaderBfactor;
    let has_nonzero_variance = min_b.is_finite() && max_b.is_finite() && (max_b - min_b) > 1e-3;

    if all_in_0_100
        && b_vals.len() == n_res
        && has_nonzero_variance
        && (hints.force_bfactor_plddt || positive_provenance)
    {
        let rescaled = normalize_plddt_vec_if_unit_scale(&mut b_vals);
        return (
            Some(b_vals),
            rescaled,
            CoordinateProvenance::ComputationalBFactor,
        );
    }

    let prov = if hints.is_experimental_method {
        CoordinateProvenance::Experimental
    } else {
        CoordinateProvenance::Unknown
    };
    (None, false, prov)
}

fn finalize_structure_ensemble(
    title: String,
    raw_atoms: Vec<RawAtomRecord>,
    explicit_ss: &[SsSpan],
    hints: &PlddtIngestHints,
) -> Result<StructureEnsemble3d, String> {
    // Group raw records by `model_num` preserving encounter order
    let mut model_order: Vec<usize> = Vec::new();
    let mut per_model_raw: BTreeMap<usize, Vec<RawAtomRecord>> = BTreeMap::new();
    for rec in raw_atoms {
        if !per_model_raw.contains_key(&rec.model_num) {
            model_order.push(rec.model_num);
        }
        per_model_raw.entry(rec.model_num).or_default().push(rec);
    }

    let mut models: Vec<StructureModel3d> = Vec::with_capacity(model_order.len());

    for m_num in model_order {
        let Some(records) = per_model_raw.remove(&m_num) else {
            continue;
        };

        // Resolve altlocs per `(is_het_bucket, chain_id, seq_id, ins_code, atom_name)` while
        // preserving chain and residue encounter order.
        let mut chosen: Vec<RawAtomRecord> = Vec::with_capacity(records.len());
        let mut slot_map: BTreeMap<(bool, char, i32, char, String), usize> = BTreeMap::new();

        for rec in records {
            let is_polymer = !rec.is_hetatm && is_standard_amino_acid(&rec.res_name);
            let key = (
                !is_polymer,
                rec.chain_id,
                rec.seq_id,
                rec.ins_code,
                rec.atom_name.clone(),
            );
            if let Some(&slot_idx) = slot_map.get(&key) {
                if rec.altloc_priority() > chosen[slot_idx].altloc_priority() {
                    chosen[slot_idx] = rec;
                }
            } else {
                let idx = chosen.len();
                slot_map.insert(key, idx);
                chosen.push(rec);
            }
        }

        let mut chains: Vec<PolymerChain3d> = Vec::new();
        let mut chain_idx_map: HashMap<char, usize> = HashMap::new();
        let mut chain_res_idx_maps: Vec<HashMap<(i32, char), usize>> = Vec::new();
        let mut het_atoms: Vec<StructureAtom3d> = Vec::new();

        for rec in chosen {
            let is_polymer = !rec.is_hetatm && is_standard_amino_acid(&rec.res_name);
            let is_metal = !is_polymer && is_metal_element(&rec.element);
            let atom = StructureAtom3d {
                serial: rec.serial,
                atom_name: rec.atom_name,
                element: rec.element,
                res_name: rec.res_name.clone(),
                chain_id: rec.chain_id,
                seq_id: rec.seq_id,
                ins_code: rec.ins_code,
                pos: rec.pos,
                occupancy: rec.occupancy,
                b_factor: rec.b_factor,
                is_hetatm: !is_polymer,
                is_metal,
            };

            if is_polymer {
                let chain_pos = *chain_idx_map.entry(rec.chain_id).or_insert_with(|| {
                    chains.push(PolymerChain3d {
                        chain_id: rec.chain_id,
                        residues: Vec::new(),
                    });
                    chain_res_idx_maps.push(HashMap::new());
                    chains.len() - 1
                });
                let chain = &mut chains[chain_pos];
                let res_map = &mut chain_res_idx_maps[chain_pos];
                let res_pos = *res_map
                    .entry((rec.seq_id, rec.ins_code))
                    .or_insert_with(|| {
                        chain.residues.push(PolymerResidue3d {
                            chain_id: rec.chain_id,
                            seq_id: rec.seq_id,
                            ins_code: rec.ins_code,
                            res_name: rec.res_name,
                            sequence_idx: None,
                            ss: SecondaryStructureKind::Coil,
                            ss4: SsState4::Coil,
                            atoms: Vec::new(),
                        });
                        chain.residues.len() - 1
                    });
                chain.residues[res_pos].atoms.push(atom);
            } else {
                het_atoms.push(atom);
            }
        }

        // Assign secondary structure: Kabsch–Sander H-bonds + Ramachandran basins first,
        // overridden by explicit PDB HELIX/SHEET spans when present (preserving PPII on Coil).
        for chain in &mut chains {
            compute_kabsch_sander_secondary_structure(&mut chain.residues);
            if !explicit_ss.is_empty() {
                for res in &mut chain.residues {
                    for span in explicit_ss {
                        if span.chain_id == chain.chain_id
                            && res.seq_id >= span.start_seq
                            && res.seq_id <= span.end_seq
                        {
                            res.ss = span.kind;
                            res.ss4 = match span.kind {
                                SecondaryStructureKind::Helix => SsState4::Helix,
                                SecondaryStructureKind::Sheet => SsState4::Sheet,
                                SecondaryStructureKind::Coil => res.ss4,
                            };
                        }
                    }
                }
            }
        }

        models.push(StructureModel3d {
            model_number: m_num,
            chains,
            het_atoms,
            kabsch_rmsd_to_ref: 0.0,
            kabsch_rmsd_to_ref_opt: None,
        });
    }

    if models.is_empty() {
        return Err("No valid structure models decoded".to_string());
    }

    // Bind `sequence_idx` on primary chain (`chain 0`) across all conformers in O(residues)
    let mut primary_sequence = Vec::new();
    let mut primary_seq_ids = Vec::new();
    let mut primary_ss4 = Vec::new();
    let mut primary_seq_ins_map: HashMap<(i32, char), usize> = HashMap::new();
    let mut primary_seq_id_map: HashMap<i32, usize> = HashMap::new();
    if let Some(c0) = models[0].chains.first() {
        for (k, r) in c0.residues.iter().enumerate() {
            primary_sequence.push(r.res_name.clone());
            primary_seq_ids.push(r.seq_id);
            primary_ss4.push(r.ss4);
            primary_seq_ins_map
                .entry((r.seq_id, r.ins_code))
                .or_insert(k);
            primary_seq_id_map.entry(r.seq_id).or_insert(k);
        }
    }
    let primary_chain_id = models[0].chains.first().map(|c| c.chain_id);
    for model in &mut models {
        for chain in &mut model.chains {
            if Some(chain.chain_id) == primary_chain_id {
                for res in &mut chain.residues {
                    res.sequence_idx = primary_seq_ins_map
                        .get(&(res.seq_id, res.ins_code))
                        .or_else(|| primary_seq_id_map.get(&res.seq_id))
                        .copied();
                }
            }
        }
    }

    let (per_residue_plddt, plddt_rescaled_from_unit, provenance) =
        extract_ensemble_plddt(&models, hints);

    // Kabsch-superpose conformers `1..M` onto conformer `0` and compute per-residue `CA` RMSD
    let (per_residue_ca_rmsd, mean_ensemble_ca_rmsd, mean_ensemble_ca_rmsd_opt) =
        superpose_ensemble_kabsch(&mut models, primary_sequence.len());

    // Compute bounding center & sphere radius on conformer `0`
    let (center, bounding_radius) = compute_model_bounds(&models[0]);

    let mut ensemble = StructureEnsemble3d {
        title,
        models,
        primary_sequence,
        primary_seq_ids,
        primary_ss4,
        per_residue_plddt,
        plddt_rescaled_from_unit,
        provenance,
        per_residue_ca_rmsd,
        mean_ensemble_ca_rmsd,
        mean_ensemble_ca_rmsd_opt,
        center,
        bounding_radius,
        coord_lookup: AtomCoordLookup::default(),
    };
    ensemble.rebuild_coord_lookup();
    Ok(ensemble)
}

fn compute_model_bounds(model: &StructureModel3d) -> ([f64; 3], f64) {
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for chain in &model.chains {
        for res in &chain.residues {
            for a in &res.atoms {
                sum[0] += a.pos[0] as f64;
                sum[1] += a.pos[1] as f64;
                sum[2] += a.pos[2] as f64;
                count += 1;
            }
        }
    }
    for a in &model.het_atoms {
        sum[0] += a.pos[0] as f64;
        sum[1] += a.pos[1] as f64;
        sum[2] += a.pos[2] as f64;
        count += 1;
    }
    if count == 0 {
        return ([0.0, 0.0, 0.0], 15.0);
    }
    let center = [
        sum[0] / (count as f64),
        sum[1] / (count as f64),
        sum[2] / (count as f64),
    ];
    let mut max_r2 = 4.0f64;
    for chain in &model.chains {
        for res in &chain.residues {
            for a in &res.atoms {
                let dx = (a.pos[0] as f64) - center[0];
                let dy = (a.pos[1] as f64) - center[1];
                let dz = (a.pos[2] as f64) - center[2];
                max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
            }
        }
    }
    for a in &model.het_atoms {
        let dx = (a.pos[0] as f64) - center[0];
        let dy = (a.pos[1] as f64) - center[1];
        let dz = (a.pos[2] as f64) - center[2];
        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
    }
    (center, max_r2.sqrt().max(5.0))
}

// ============================================================================
// 5. Kabsch & Sander (1983) Secondary Structure Assignment
// ============================================================================

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        (a[0] - b[0]) as f64,
        (a[1] - b[1]) as f64,
        (a[2] - b[2]) as f64,
    ]
}

#[inline]
fn vec3_len(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn vec3_norm(v: [f64; 3]) -> [f64; 3] {
    let l = vec3_len(v);
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dihedral_deg(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f64 {
    let b1 = vec3_sub(p1, p0);
    let b2 = vec3_norm(vec3_sub(p2, p1));
    let b3 = vec3_sub(p3, p2);
    let n1 = vec3_cross(b1, b2);
    let n2 = vec3_cross(b2, b3);
    let m1 = vec3_cross(n1, b2);
    let x = vec3_dot(n1, n2);
    let y = vec3_dot(m1, n2);
    y.atan2(x).to_degrees()
}

/// Assign secondary structure (`Helix`, `Sheet`, `Coil`) directly from atomic coordinates using
/// Kabsch & Sander (*Biopolymers* 1983, 22, 2577–2637) electrostatic backbone hydrogen-bond energy
/// (`E < -0.5 kcal/mol`) with Lovell et al. (*Proteins* 2003) Ramachandran `(phi, psi)` fallback
/// so models lacking `HELIX`/`SHEET` records always render full cartoons.
pub fn compute_kabsch_sander_secondary_structure(residues: &mut [PolymerResidue3d]) {
    let n = residues.len();
    if n < 4 {
        return;
    }

    let mut c_pos = vec![None::<[f64; 3]>; n];
    let mut o_pos = vec![None::<[f64; 3]>; n];
    let mut n_pos = vec![None::<[f64; 3]>; n];
    let mut h_pos = vec![None::<[f64; 3]>; n];
    let mut ca_pos = vec![None::<[f32; 3]>; n];

    for i in 0..n {
        ca_pos[i] = residues[i].atom_pos("CA");
        c_pos[i] = residues[i]
            .atom_pos("C")
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]);
        o_pos[i] = residues[i]
            .atom_pos("O")
            .or_else(|| residues[i].atom_pos("OXT"))
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]);
        n_pos[i] = residues[i]
            .atom_pos("N")
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]);
        if residues[i].res_name != "PRO" {
            h_pos[i] = residues[i]
                .atom_pos("H")
                .or_else(|| residues[i].atom_pos("HN"))
                .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]);
        }
    }

    // Reconstruct ideal amide proton positions `r_H = r_N + 1.00 * unit(r_C(i-1) - r_O(i-1))`
    // (Kabsch & Sander 1983, p. 2580) when hydrogens are absent (X-ray / heavy-atom models).
    for i in 1..n {
        if residues[i].res_name == "PRO" || h_pos[i].is_some() {
            continue;
        }
        if let (Some(rn), Some(rc_prev), Some(ro_prev)) = (n_pos[i], c_pos[i - 1], o_pos[i - 1]) {
            let co_dir = vec3_norm([
                rc_prev[0] - ro_prev[0],
                rc_prev[1] - ro_prev[1],
                rc_prev[2] - ro_prev[2],
            ]);
            // Guard against chain breaks (`d(C_{i-1}, N_i) <= 2.2 Å`)
            let d_cn = vec3_len([rn[0] - rc_prev[0], rn[1] - rc_prev[1], rn[2] - rc_prev[2]]);
            if d_cn <= 2.2 {
                h_pos[i] = Some([rn[0] + co_dir[0], rn[1] + co_dir[1], rn[2] + co_dir[2]]);
            }
        }
    }

    // Electrostatic H-bond predicate `hbond(acceptor_co = i, donor_nh = j)` (`E < -0.5 kcal/mol`)
    let has_hbond = |acc_i: usize, don_j: usize| -> bool {
        if acc_i >= n || don_j >= n || acc_i.abs_diff(don_j) < 2 {
            return false;
        }
        if acc_i + 1 == don_j {
            return false;
        }
        let (Some(rc), Some(ro), Some(rn), Some(rh)) =
            (c_pos[acc_i], o_pos[acc_i], n_pos[don_j], h_pos[don_j])
        else {
            return false;
        };
        let dx_on = ro[0] - rn[0];
        let dy_on = ro[1] - rn[1];
        let dz_on = ro[2] - rn[2];
        let r_on2 = dx_on * dx_on + dy_on * dy_on + dz_on * dz_on;
        if !(1.0..=36.0).contains(&r_on2) {
            return false;
        }
        let r_on = r_on2.sqrt();
        let r_ch = vec3_len([rc[0] - rh[0], rc[1] - rh[1], rc[2] - rh[2]]).max(0.5);
        let r_oh = vec3_len([ro[0] - rh[0], ro[1] - rh[1], ro[2] - rh[2]]).max(0.5);
        let r_cn = vec3_len([rc[0] - rn[0], rc[1] - rn[1], rc[2] - rn[2]]).max(0.5);
        // `0.42 * 0.20 * 332.0 = 27.888 kcal*Å/mol`
        let energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn);
        energy < -0.5
    };

    let any_carbonyl = o_pos.iter().filter(|o| o.is_some()).count() >= n / 2;
    let mut assigned = vec![SecondaryStructureKind::Coil; n];
    let mut has_backbone_hb = vec![false; n];

    if any_carbonyl {
        for i in 0..n {
            for j in 0..n {
                if has_hbond(i, j) {
                    has_backbone_hb[i] = true;
                    has_backbone_hb[j] = true;
                }
            }
        }

        // 1. Beta-bridges (parallel and antiparallel, Kabsch & Sander 1983, p. 2584)
        let mut is_bridge = vec![false; n];
        for i in 1..n.saturating_sub(1) {
            for j in (i + 3)..n.saturating_sub(1) {
                let parallel = (has_hbond(i - 1, j) && has_hbond(j, i + 1))
                    || (has_hbond(j - 1, i) && has_hbond(i, j + 1));
                let antiparallel = (has_hbond(i, j) && has_hbond(j, i))
                    || (has_hbond(i - 1, j + 1) && has_hbond(j - 1, i + 1));
                if parallel || antiparallel {
                    is_bridge[i] = true;
                    is_bridge[j] = true;
                }
            }
        }
        for i in 0..n {
            if is_bridge[i] || (i > 0 && i + 1 < n && is_bridge[i - 1] && is_bridge[i + 1]) {
                assigned[i] = SecondaryStructureKind::Sheet;
            }
        }

        // 2. Helical `n`-turns (`n = 4` alpha, `n = 3` 3_10, `n = 5` pi)
        for pitch in [4usize, 3usize, 5usize] {
            if n <= pitch {
                continue;
            }
            let mut turn = vec![false; n];
            for (i, slot) in turn.iter_mut().enumerate().take(n - pitch) {
                if has_hbond(i, i + pitch) {
                    *slot = true;
                }
            }
            for i in 1..(n - pitch) {
                if turn[i - 1] && turn[i] {
                    for slot in assigned.iter_mut().take(i + pitch).skip(i) {
                        if pitch == 4 || *slot == SecondaryStructureKind::Coil {
                            *slot = SecondaryStructureKind::Helix;
                        }
                    }
                }
            }
        }
    }

    // 3. Ramachandran `(phi, psi)` + `CA(i)..CA(i+3)` fallback for backbone-only / unrefined models
    let non_coil = assigned
        .iter()
        .filter(|&&s| s != SecondaryStructureKind::Coil)
        .count();
    if non_coil == 0 {
        let mut raw_rama = vec![SecondaryStructureKind::Coil; n];
        for i in 1..n.saturating_sub(1) {
            if let (Some(c_prev), Some(n_cur), Some(ca_cur), Some(c_cur), Some(n_next)) = (
                residues[i - 1].atom_pos("C"),
                residues[i].atom_pos("N"),
                residues[i].atom_pos("CA"),
                residues[i].atom_pos("C"),
                residues[i + 1].atom_pos("N"),
            ) {
                let phi = dihedral_deg(c_prev, n_cur, ca_cur, c_cur);
                let psi = dihedral_deg(n_cur, ca_cur, c_cur, n_next);
                if (-105.0..=-32.0).contains(&phi) && (-75.0..=-10.0).contains(&psi) {
                    raw_rama[i] = SecondaryStructureKind::Helix;
                } else if (-175.0..=-95.0).contains(&phi)
                    && ((90.0..=180.0).contains(&psi) || (-180.0..=-145.0).contains(&psi))
                {
                    raw_rama[i] = SecondaryStructureKind::Sheet;
                }
            } else if i + 3 < n {
                if let (Some(ca0), Some(ca3)) = (ca_pos[i], ca_pos[i + 3]) {
                    let d = vec3_len(vec3_sub(ca3, ca0));
                    if (4.7..=5.7).contains(&d) {
                        raw_rama[i] = SecondaryStructureKind::Helix;
                    } else if d >= 9.2 {
                        raw_rama[i] = SecondaryStructureKind::Sheet;
                    }
                }
            }
        }
        // Require >= 3 consecutive helical or >= 2 consecutive beta residues to suppress noise
        for i in 0..n {
            if raw_rama[i] == SecondaryStructureKind::Helix {
                let run = (i >= 2
                    && raw_rama[i - 2] == SecondaryStructureKind::Helix
                    && raw_rama[i - 1] == SecondaryStructureKind::Helix)
                    || (i >= 1
                        && i + 1 < n
                        && raw_rama[i - 1] == SecondaryStructureKind::Helix
                        && raw_rama[i + 1] == SecondaryStructureKind::Helix)
                    || (i + 2 < n
                        && raw_rama[i + 1] == SecondaryStructureKind::Helix
                        && raw_rama[i + 2] == SecondaryStructureKind::Helix);
                if run {
                    assigned[i] = SecondaryStructureKind::Helix;
                }
            } else if raw_rama[i] == SecondaryStructureKind::Sheet {
                let run = (i >= 1 && raw_rama[i - 1] == SecondaryStructureKind::Sheet)
                    || (i + 1 < n && raw_rama[i + 1] == SecondaryStructureKind::Sheet);
                if run {
                    assigned[i] = SecondaryStructureKind::Sheet;
                }
            }
        }
    }

    // 4. Left-handed polyproline II (`PPII`) detection on non-H-bonded coil segments
    //    (Adzhubei, Sternberg & Makarov, J. Mol. Biol. 2013, 425, 2100-2132:
    //     phi in [-105, -45] deg, psi in [+115, +175] deg across >= 2 consecutive residues
    //     or adjacent to PRO).
    let mut in_ppii_basin = vec![false; n];
    for i in 1..n.saturating_sub(1) {
        if assigned[i] != SecondaryStructureKind::Coil || has_backbone_hb[i] {
            continue;
        }
        if let (Some(c_prev), Some(n_cur), Some(ca_cur), Some(c_cur), Some(n_next)) = (
            residues[i - 1].atom_pos("C"),
            residues[i].atom_pos("N"),
            residues[i].atom_pos("CA"),
            residues[i].atom_pos("C"),
            residues[i + 1].atom_pos("N"),
        ) {
            let phi = dihedral_deg(c_prev, n_cur, ca_cur, c_cur);
            let psi = dihedral_deg(n_cur, ca_cur, c_cur, n_next);
            if (-105.0..=-45.0).contains(&phi) && (115.0..=175.0).contains(&psi) {
                in_ppii_basin[i] = true;
            }
        }
    }

    for i in 0..n {
        let ss = assigned[i];
        residues[i].ss = ss;
        residues[i].ss4 = match ss {
            SecondaryStructureKind::Helix => SsState4::Helix,
            SecondaryStructureKind::Sheet => SsState4::Sheet,
            SecondaryStructureKind::Coil => {
                let adj_pro = residues[i].res_name == "PRO"
                    || (i > 0 && residues[i - 1].res_name == "PRO")
                    || (i + 1 < n && residues[i + 1].res_name == "PRO");
                let consec_ppii =
                    (i > 0 && in_ppii_basin[i - 1]) || (i + 1 < n && in_ppii_basin[i + 1]);
                if in_ppii_basin[i] && (consec_ppii || adj_pro) {
                    SsState4::Ppii
                } else {
                    SsState4::Coil
                }
            }
        };
    }
}

// ============================================================================
// 6. Kabsch (1976) / Coutsias–Seok–Dill (2004) Quaternion Superposition
// ============================================================================

/// Compute the optimal proper rotation `R` (`det(R) = +1`), centroids, and coordinate RMSD (`Å`)
/// aligning `moving` onto `reference` (`R * (p - c_mov) + c_ref`) via the `4x4` quaternion matrix.
pub fn kabsch_superpose_points(
    reference: &[[f64; 3]],
    moving: &[[f64; 3]],
) -> ([[f64; 3]; 3], [f64; 3], [f64; 3], f64) {
    let n = reference.len().min(moving.len());
    if n < 3 {
        return (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
            [0.0; 3],
            0.0,
        );
    }

    let inv_n = 1.0 / (n as f64);
    let mut c_ref = [0.0f64; 3];
    let mut c_mov = [0.0f64; 3];
    for k in 0..n {
        for d in 0..3 {
            c_ref[d] += reference[k][d];
            c_mov[d] += moving[k][d];
        }
    }
    for d in 0..3 {
        c_ref[d] *= inv_n;
        c_mov[d] *= inv_n;
    }

    // Cross-covariance `H_{ij} = sum_k (mov_k[i] - c_mov[i]) * (ref_k[j] - c_ref[j])`
    let mut h = [[0.0f64; 3]; 3];
    for k in 0..n {
        let xm = [
            moving[k][0] - c_mov[0],
            moving[k][1] - c_mov[1],
            moving[k][2] - c_mov[2],
        ];
        let yr = [
            reference[k][0] - c_ref[0],
            reference[k][1] - c_ref[1],
            reference[k][2] - c_ref[2],
        ];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += xm[i] * yr[j];
            }
        }
    }

    // Symmetric 4x4 Davenport/Coutsias quaternion matrix `F` (maximizing `q^T F q`)
    let mut f = [
        [
            h[0][0] + h[1][1] + h[2][2],
            h[1][2] - h[2][1],
            h[2][0] - h[0][2],
            h[0][1] - h[1][0],
        ],
        [
            h[1][2] - h[2][1],
            h[0][0] - h[1][1] - h[2][2],
            h[0][1] + h[1][0],
            h[0][2] + h[2][0],
        ],
        [
            h[2][0] - h[0][2],
            h[0][1] + h[1][0],
            -h[0][0] + h[1][1] - h[2][2],
            h[1][2] + h[2][1],
        ],
        [
            h[0][1] - h[1][0],
            h[0][2] + h[2][0],
            h[1][2] + h[2][1],
            -h[0][0] - h[1][1] + h[2][2],
        ],
    ];
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    // Cyclic Jacobi eigensolver on 4x4 symmetric `F`
    for _sweep in 0..32 {
        let mut max_off = 0.0f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                max_off = max_off.max(f[p][q].abs());
                if f[p][q].abs() < 1e-15 {
                    continue;
                }
                let diff = f[q][q] - f[p][p];
                let t = if diff.abs() < 1e-15 {
                    1.0
                } else {
                    let phi = diff / (2.0 * f[p][q]);
                    let sign = if phi >= 0.0 { 1.0 } else { -1.0 };
                    sign / (phi.abs() + (1.0 + phi * phi).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                let fpq = f[p][q];
                f[p][q] = 0.0;
                f[q][p] = 0.0;
                f[p][p] -= t * fpq;
                f[q][q] += t * fpq;

                for r in 0..4 {
                    if r != p && r != q {
                        let frp = f[r][p];
                        let frq = f[r][q];
                        f[r][p] = frp - s * (frq + tau * frp);
                        f[p][r] = f[r][p];
                        f[r][q] = frq + s * (frp - tau * frq);
                        f[q][r] = f[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = vrp - s * (vrq + tau * vrp);
                    v[r][q] = vrq + s * (vrp - tau * vrq);
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let mut best_col = 0usize;
    for col in 1..4 {
        if f[col][col] > f[best_col][best_col] {
            best_col = col;
        }
    }
    let mut q = [
        v[0][best_col],
        v[1][best_col],
        v[2][best_col],
        v[3][best_col],
    ];
    let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if qn > 1e-15 {
        for c in &mut q {
            *c /= qn;
        }
    } else {
        q = [1.0, 0.0, 0.0, 0.0];
    }

    let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
    let rot = [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ];

    let mut sq_err = 0.0f64;
    for k in 0..n {
        let xm = [
            moving[k][0] - c_mov[0],
            moving[k][1] - c_mov[1],
            moving[k][2] - c_mov[2],
        ];
        for r in 0..3 {
            let aligned = rot[r][0] * xm[0] + rot[r][1] * xm[1] + rot[r][2] * xm[2] + c_ref[r];
            let d = aligned - reference[k][r];
            sq_err += d * d;
        }
    }
    let rmsd = (sq_err * inv_n).sqrt();
    (rot, c_ref, c_mov, rmsd)
}

fn collect_ca_map(model: &StructureModel3d) -> BTreeMap<(char, i32, char), [f64; 3]> {
    let mut out = BTreeMap::new();
    for chain in &model.chains {
        for res in &chain.residues {
            if let Some(ca) = res.atom_pos("CA") {
                out.insert(
                    (chain.chain_id, res.seq_id, res.ins_code),
                    [ca[0] as f64, ca[1] as f64, ca[2] as f64],
                );
            }
        }
    }
    out
}

fn superpose_ensemble_kabsch(
    models: &mut [StructureModel3d],
    primary_len: usize,
) -> (Vec<f64>, f64, Option<f64>) {
    if models.is_empty() {
        return (vec![0.0; primary_len], 0.0, None);
    }
    let ref_ca = collect_ca_map(&models[0]);
    if ref_ca.len() >= 3 {
        models[0].kabsch_rmsd_to_ref = 0.0;
        models[0].kabsch_rmsd_to_ref_opt = Some(0.0);
    } else {
        models[0].kabsch_rmsd_to_ref = if models.len() > 1 { f64::NAN } else { 0.0 };
        models[0].kabsch_rmsd_to_ref_opt = None;
    }

    if models.len() <= 1 {
        return (vec![0.0; primary_len], 0.0, None);
    }

    let mut superposed_flags = vec![false; models.len()];
    superposed_flags[0] = ref_ca.len() >= 3;

    for (offset, m) in models.iter_mut().skip(1).enumerate() {
        let mov_ca = collect_ca_map(m);
        let mut ref_pts = Vec::with_capacity(ref_ca.len());
        let mut mov_pts = Vec::with_capacity(ref_ca.len());
        for (key, &rp) in &ref_ca {
            if let Some(&mp) = mov_ca.get(key) {
                ref_pts.push(rp);
                mov_pts.push(mp);
            }
        }
        if ref_pts.len() < 3 {
            m.kabsch_rmsd_to_ref = f64::NAN;
            m.kabsch_rmsd_to_ref_opt = None;
            continue;
        }
        let (rot, c_ref, c_mov, rmsd) = kabsch_superpose_points(&ref_pts, &mov_pts);
        m.kabsch_rmsd_to_ref = rmsd;
        m.kabsch_rmsd_to_ref_opt = Some(rmsd);
        superposed_flags[offset + 1] = true;

        let apply_xform = |p: &mut [f32; 3]| {
            let xm = [
                (p[0] as f64) - c_mov[0],
                (p[1] as f64) - c_mov[1],
                (p[2] as f64) - c_mov[2],
            ];
            p[0] = (rot[0][0] * xm[0] + rot[0][1] * xm[1] + rot[0][2] * xm[2] + c_ref[0]) as f32;
            p[1] = (rot[1][0] * xm[0] + rot[1][1] * xm[1] + rot[1][2] * xm[2] + c_ref[1]) as f32;
            p[2] = (rot[2][0] * xm[0] + rot[2][1] * xm[1] + rot[2][2] * xm[2] + c_ref[2]) as f32;
        };

        for chain in &mut m.chains {
            for res in &mut chain.residues {
                for atom in &mut res.atoms {
                    apply_xform(&mut atom.pos);
                }
            }
        }
        for atom in &mut m.het_atoms {
            apply_xform(&mut atom.pos);
        }
    }

    let superposed_count = superposed_flags.iter().filter(|&&ok| ok).count();
    if superposed_count < 2 {
        return (vec![0.0; primary_len], f64::NAN, None);
    }

    // Collect CA coordinates per primary-sequence slot in O(models * residues) without nested scans
    let mut pts_by_k: Vec<Vec<[f64; 3]>> = vec![Vec::with_capacity(superposed_count); primary_len];
    for (m_idx, m) in models.iter().enumerate() {
        if !superposed_flags[m_idx] {
            continue;
        }
        if let Some(c0) = m.chains.first() {
            for r in &c0.residues {
                if let Some(k) = r.sequence_idx.filter(|&k| k < primary_len) {
                    if let Some(ca) = r.atom_pos("CA") {
                        pts_by_k[k].push([ca[0] as f64, ca[1] as f64, ca[2] as f64]);
                    }
                }
            }
        }
    }

    // Compute per-residue `CA` spatial RMSD across all superposed conformers on primary chain
    let mut per_res_rmsd = vec![0.0f64; primary_len];
    let mut valid_res = 0usize;
    let mut rmsd_sum = 0.0f64;

    for (k, rmsd_slot) in per_res_rmsd.iter_mut().enumerate() {
        let pts = &pts_by_k[k];
        if pts.len() >= 2 {
            let inv = 1.0 / (pts.len() as f64);
            let mean = [
                pts.iter().map(|p| p[0]).sum::<f64>() * inv,
                pts.iter().map(|p| p[1]).sum::<f64>() * inv,
                pts.iter().map(|p| p[2]).sum::<f64>() * inv,
            ];
            let var = pts
                .iter()
                .map(|p| {
                    let dx = p[0] - mean[0];
                    let dy = p[1] - mean[1];
                    let dz = p[2] - mean[2];
                    dx * dx + dy * dy + dz * dz
                })
                .sum::<f64>()
                * inv;
            let r = var.sqrt();
            *rmsd_slot = r;
            rmsd_sum += r;
            valid_res += 1;
        }
    }

    if valid_res > 0 {
        let mean_rmsd = rmsd_sum / (valid_res as f64);
        (per_res_rmsd, mean_rmsd, Some(mean_rmsd))
    } else {
        (per_res_rmsd, f64::NAN, None)
    }
}

// ============================================================================
// 7. Quaternion Arcball Camera & Perspective / Orthographic Projection
// ============================================================================

/// Viewport projection model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

impl ProjectionMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Perspective => "Perspective",
            Self::Orthographic => "Orthographic",
        }
    }
}

/// Quaternion arcball 3D camera with view-space XY pan, zoom, Z-slab clipping, and exact
/// analytical ray unprojection (`screen_to_world_ray`).
#[derive(Clone, Debug)]
pub struct ArcballCamera {
    pub target: [f64; 3],
    /// Unit quaternion `[x, y, z, w]` mapping world vectors into camera orientation.
    pub orientation: [f64; 4],
    pub distance: f64,
    pub pan_xy: [f64; 2],
    pub fov_y_rad: f64,
    pub projection: ProjectionMode,
    pub slab_near_offset: f64,
    pub slab_far_offset: f64,
    pub depth_fog_enabled: bool,
}

impl Default for ArcballCamera {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            distance: 45.0,
            pan_xy: [0.0, 0.0],
            fov_y_rad: 38.0f64.to_radians(),
            projection: ProjectionMode::Perspective,
            slab_near_offset: -35.0,
            slab_far_offset: 35.0,
            depth_fog_enabled: true,
        }
    }
}

#[inline]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-15 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline]
fn shoemake_arcball_point(nx: f64, ny: f64) -> [f64; 3] {
    let d2 = nx * nx + ny * ny;
    if d2 <= 1.0 {
        [nx, ny, (1.0 - d2).sqrt()]
    } else {
        let inv = 1.0 / d2.sqrt();
        [nx * inv, ny * inv, 0.0]
    }
}

impl ArcballCamera {
    /// Frame `ensemble` comfortably within the viewport and reset slab offsets around it.
    pub fn fit_ensemble(&mut self, ensemble: &StructureEnsemble3d) {
        self.target = ensemble.center;
        self.pan_xy = [0.0, 0.0];
        let half_tan = (0.5 * self.fov_y_rad).tan().max(0.15);
        self.distance = (ensemble.bounding_radius / half_tan * 1.18).max(8.0);
        let pad = (ensemble.bounding_radius * 1.85).max(18.0);
        self.slab_near_offset = -pad;
        self.slab_far_offset = pad;
    }

    /// Smoothly recenter `target` onto `pos` without disturbing orientation or zoom.
    pub fn focus_point(&mut self, pos: [f32; 3]) {
        self.target = [pos[0] as f64, pos[1] as f64, pos[2] as f64];
        self.pan_xy = [0.0, 0.0];
    }

    /// Rotate the camera using Shoemake (1985) virtual sphere drag from normalized `[-1, 1]`
    /// viewport coordinates `prev_ndc` to `curr_ndc`.
    pub fn drag_arcball(&mut self, prev_ndc: [f64; 2], curr_ndc: [f64; 2]) {
        let p0 = shoemake_arcball_point(prev_ndc[0], prev_ndc[1]);
        let p1 = shoemake_arcball_point(curr_ndc[0], curr_ndc[1]);
        let axis = vec3_cross(p0, p1);
        let dot = vec3_dot(p0, p1).clamp(-1.0, 1.0);
        let dq = quat_normalize([axis[0], axis[1], axis[2], 1.0 + dot]);
        self.orientation = quat_normalize(quat_mul(dq, self.orientation));
    }

    /// Rotate around world/view Y & X axes by `(yaw_rad, pitch_rad)` (useful in automated turntables).
    pub fn orbit_angles(&mut self, yaw_rad: f64, pitch_rad: f64) {
        let (sy, cy) = (0.5 * yaw_rad).sin_cos();
        let (sp, cp) = (0.5 * pitch_rad).sin_cos();
        let q_yaw = [0.0, sy, 0.0, cy];
        let q_pitch = [sp, 0.0, 0.0, cp];
        let dq = quat_mul(q_pitch, q_yaw);
        self.orientation = quat_normalize(quat_mul(dq, self.orientation));
    }

    /// Pan in view-space XY plane according to pixel drag `(dx_px, dy_px)`.
    pub fn drag_pan(&mut self, dx_px: f64, dy_px: f64, viewport_height_px: f64) {
        let scale = (2.0 * self.ortho_half_height()) / viewport_height_px.max(1.0);
        self.pan_xy[0] += dx_px * scale;
        self.pan_xy[1] -= dy_px * scale;
    }

    /// Multiplicative dolly/zoom factor (`factor < 1` zooms in, `factor > 1` zooms out).
    pub fn zoom_by(&mut self, factor: f64) {
        self.distance = (self.distance * factor).clamp(2.5, 2500.0);
    }

    /// Apply a two-finger multi-touch gesture (`zoom_delta > 1.0` pinches IN / brings camera
    /// closer, `zoom_delta < 1.0` pinches OUT / moves camera farther; `translation_delta` pans
    /// view-space XY without rotating the Shoemake arcball).
    pub fn apply_multi_touch(
        &mut self,
        zoom_delta: f32,
        translation_delta: [f32; 2],
        viewport_height_px: f64,
    ) {
        if zoom_delta.is_finite() && zoom_delta > 0.0 && (zoom_delta - 1.0).abs() > 1e-4 {
            let factor = 1.0 / f64::from(zoom_delta.clamp(0.20, 5.0));
            self.zoom_by(factor);
        }
        if translation_delta[0].is_finite()
            && translation_delta[1].is_finite()
            && (translation_delta[0].abs() > 1e-4 || translation_delta[1].abs() > 1e-4)
        {
            self.drag_pan(
                f64::from(translation_delta[0]),
                f64::from(translation_delta[1]),
                viewport_height_px,
            );
        }
    }

    #[inline]
    pub fn ortho_half_height(&self) -> f64 {
        (self.distance * (0.5 * self.fov_y_rad).tan()).max(0.5)
    }

    #[inline]
    pub fn slab_planes(&self) -> (f64, f64) {
        let z_near = (self.distance + self.slab_near_offset).max(0.25);
        let z_far = (self.distance + self.slab_far_offset).max(z_near + 0.50);
        (z_near, z_far)
    }

    /// `3x3` orthogonal rotation matrix `R(q)` (`row-major`).
    #[inline]
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let [x, y, z, w] = quat_normalize(self.orientation);
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Transform world-space point `p` into right-handed camera view space (`-Z` forward).
    #[inline]
    pub fn world_to_view(&self, p: [f64; 3]) -> [f64; 3] {
        let r = self.rotation_matrix();
        let d = [
            p[0] - self.target[0],
            p[1] - self.target[1],
            p[2] - self.target[2],
        ];
        [
            r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2] + self.pan_xy[0],
            r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2] + self.pan_xy[1],
            r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2] - self.distance,
        ]
    }

    /// Transform view-space point `pv` back into world space (`exact inverse` of `world_to_view`).
    #[inline]
    pub fn view_to_world(&self, pv: [f64; 3]) -> [f64; 3] {
        let r = self.rotation_matrix();
        let s = [
            pv[0] - self.pan_xy[0],
            pv[1] - self.pan_xy[1],
            pv[2] + self.distance,
        ];
        [
            self.target[0] + r[0][0] * s[0] + r[1][0] * s[1] + r[2][0] * s[2],
            self.target[1] + r[0][1] * s[0] + r[1][1] * s[1] + r[2][1] * s[2],
            self.target[2] + r[0][2] * s[0] + r[1][2] * s[1] + r[2][2] * s[2],
        ]
    }

    /// Project world-space point `p` to viewport pixel coordinates `(px_x, px_y, view_depth)`
    /// (`None` if clipped outside the Z-slab).
    pub fn project_world_to_screen(
        &self,
        p: [f64; 3],
        vp_width: f64,
        vp_height: f64,
    ) -> Option<(f64, f64, f64)> {
        let pv = self.world_to_view(p);
        let depth = -pv[2];
        let (z_near, z_far) = self.slab_planes();
        if depth < z_near || depth > z_far {
            return None;
        }
        let aspect = (vp_width / vp_height.max(1.0)).max(1e-4);
        let (ndc_x, ndc_y) = match self.projection {
            ProjectionMode::Perspective => {
                let f = 1.0 / (0.5 * self.fov_y_rad).tan();
                ((pv[0] * f / aspect) / depth, (pv[1] * f) / depth)
            }
            ProjectionMode::Orthographic => {
                let top = self.ortho_half_height();
                let right = top * aspect;
                (pv[0] / right, pv[1] / top)
            }
        };
        let px_x = 0.5 * (ndc_x + 1.0) * vp_width;
        let px_y = 0.5 * (1.0 - ndc_y) * vp_height;
        Some((px_x, px_y, depth))
    }

    /// Unproject viewport pixel `(px_x, px_y)` into an exact world-space [` crate::mol3d_overlay::Ray3d `]
    /// bounded by the active front/back Z-slab planes (`[t_min, t_max]`).
    pub fn screen_to_world_ray(
        &self,
        px_x: f64,
        px_y: f64,
        vp_width: f64,
        vp_height: f64,
    ) -> crate::mol3d_overlay::Ray3d {
        let w = vp_width.max(1.0);
        let h = vp_height.max(1.0);
        let aspect = w / h;
        let ndc_x = (2.0 * px_x / w) - 1.0;
        let ndc_y = 1.0 - (2.0 * px_y / h);
        let (z_near, z_far) = self.slab_planes();
        let r = self.rotation_matrix();

        let rotate_inv = |dv: [f64; 3]| -> [f64; 3] {
            [
                r[0][0] * dv[0] + r[1][0] * dv[1] + r[2][0] * dv[2],
                r[0][1] * dv[0] + r[1][1] * dv[1] + r[2][1] * dv[2],
                r[0][2] * dv[0] + r[1][2] * dv[1] + r[2][2] * dv[2],
            ]
        };

        match self.projection {
            ProjectionMode::Perspective => {
                let f = 1.0 / (0.5 * self.fov_y_rad).tan();
                let raw_dv = [ndc_x * aspect / f, ndc_y / f, -1.0];
                let len = vec3_len(raw_dv).max(1e-12);
                let unit_dv = [raw_dv[0] / len, raw_dv[1] / len, raw_dv[2] / len];
                crate::mol3d_overlay::Ray3d {
                    origin: self.view_to_world([0.0, 0.0, 0.0]),
                    dir: vec3_norm(rotate_inv(unit_dv)),
                    t_min: z_near * len,
                    t_max: z_far * len,
                }
            }
            ProjectionMode::Orthographic => {
                let top = self.ortho_half_height();
                let right = top * aspect;
                let ov = [ndc_x * right, ndc_y * top, 0.0];
                crate::mol3d_overlay::Ray3d {
                    origin: self.view_to_world(ov),
                    dir: vec3_norm(rotate_inv([0.0, 0.0, -1.0])),
                    t_min: z_near,
                    t_max: z_far,
                }
            }
        }
    }

    /// Build column-major `view` and `proj` `4x4` matrices plus lighting/slab uniform block for
    /// `mol3d.wgsl` (`z_clip in [0, 1]`).
    pub fn to_gpu_uniforms(
        &self,
        vp_width: f32,
        vp_height: f32,
        bg_rgba: [f32; 4],
    ) -> Mol3dUniforms {
        let r = self.rotation_matrix();
        // Translation in view space: `t = -R * target + [pan_x, pan_y, -distance]`
        let tx = -(r[0][0] * self.target[0] + r[0][1] * self.target[1] + r[0][2] * self.target[2])
            + self.pan_xy[0];
        let ty = -(r[1][0] * self.target[0] + r[1][1] * self.target[1] + r[1][2] * self.target[2])
            + self.pan_xy[1];
        let tz = -(r[2][0] * self.target[0] + r[2][1] * self.target[1] + r[2][2] * self.target[2])
            - self.distance;

        // Column-major `mat4x4<f32>`
        let view = [
            [r[0][0] as f32, r[1][0] as f32, r[2][0] as f32, 0.0],
            [r[0][1] as f32, r[1][1] as f32, r[2][1] as f32, 0.0],
            [r[0][2] as f32, r[1][2] as f32, r[2][2] as f32, 0.0],
            [tx as f32, ty as f32, tz as f32, 1.0],
        ];

        let aspect = (vp_width.max(1.0) / vp_height.max(1.0)) as f64;
        let (z_near, z_far) = self.slab_planes();
        let proj = match self.projection {
            ProjectionMode::Perspective => {
                let f = 1.0 / (0.5 * self.fov_y_rad).tan();
                let z_scale = z_far / (z_near - z_far);
                let z_bias = (z_near * z_far) / (z_near - z_far);
                [
                    [(f / aspect) as f32, 0.0, 0.0, 0.0],
                    [0.0, f as f32, 0.0, 0.0],
                    [0.0, 0.0, z_scale as f32, -1.0],
                    [0.0, 0.0, z_bias as f32, 0.0],
                ]
            }
            ProjectionMode::Orthographic => {
                let top = self.ortho_half_height();
                let right = top * aspect;
                let span = (z_far - z_near).max(1e-3);
                [
                    [(1.0 / right) as f32, 0.0, 0.0, 0.0],
                    [0.0, (1.0 / top) as f32, 0.0, 0.0],
                    [0.0, 0.0, (-1.0 / span) as f32, 0.0],
                    [0.0, 0.0, (-z_near / span) as f32, 1.0],
                ]
            }
        };

        let (fog_start, fog_end) = if self.depth_fog_enabled {
            let span = z_far - z_near;
            (z_near + 0.38 * span, z_far + 0.15 * span)
        } else {
            (1.0e5, 1.0e5 + 100.0)
        };

        Mol3dUniforms {
            view,
            proj,
            bg_color: bg_rgba,
            slab_fog: [
                z_near as f32,
                z_far as f32,
                fog_start as f32,
                fog_end as f32,
            ],
            light_dir: [0.38, 0.52, 0.76, 36.0],
            params: [
                0.24,
                0.70,
                0.26,
                if self.projection == ProjectionMode::Orthographic {
                    1.0
                } else {
                    0.0
                },
            ],
        }
    }
}

// ============================================================================
// 8. Carson & Bugg (1986) Cubic Ribbon Mesh + Instanced Atoms/Bonds Builder
// ============================================================================

/// GPU uniform struct (`192` bytes, 16-byte aligned) matching `Mol3dUniforms` in `mol3d.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Mol3dUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub bg_color: [f32; 4],
    pub slab_fog: [f32; 4],
    pub light_dir: [f32; 4],
    pub params: [f32; 4],
}

/// Per-vertex ribbon attribute (`40` bytes) matching `vs_ribbon` in `mol3d.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RibbonVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// Hardware-instanced sphere descriptor (`32` bytes) matching `vs_sphere` in `mol3d.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SphereInstance {
    pub center_radius: [f32; 4],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TemplatePosVertex {
    pos: [f32; 3],
}

const RIBBON_RING_VERTS: usize = 8;
const RIBBON_SUBDIVS: usize = 4;

/// Cached spine cross-section frame along the Carson–Bugg cubic spline enabling `< 0.2 ms`
/// quantitative putty radius and colormap updates without re-running spline tangents!
#[derive(Clone, Debug)]
struct CachedRibbonRing {
    vbo_start: usize,
    center: [f32; 3],
    normal_u: [f32; 3],
    binormal_v: [f32; 3],
    seq_idx: Option<usize>,
    ss: SecondaryStructureKind,
    ensemble_rmsd: Option<f64>,
    /// `(half_width_helical_or_sheet, half_thickness)` when `putty_enabled == false`.
    cartoon_half_axes: [f32; 2],
    alpha: f32,
    is_highlighted: bool,
}

/// Complete GPU-ready geometry buffers (opaque + alpha-blended ensemble conformer bundles) and
/// analytical 3D picking primitives.
#[derive(Clone, Debug, Default)]
pub struct Mol3dSceneBuffers {
    pub scene_gen: u64,
    pub opaque_ribbon_verts: Vec<RibbonVertex>,
    pub opaque_ribbon_indices: Vec<u32>,
    pub blend_ribbon_verts: Vec<RibbonVertex>,
    pub blend_ribbon_indices: Vec<u32>,
    pub opaque_spheres: Vec<SphereInstance>,
    pub blend_spheres: Vec<SphereInstance>,
    pub opaque_cylinders: Vec<CylinderInstance>,
    pub blend_cylinders: Vec<CylinderInstance>,
    pub restraint_cylinders: Vec<CylinderInstance>,
    pub pick_spheres: Vec<PickableSphere3d>,
    pub pick_ribbons: Vec<PickableRibbonSegment3d>,
    pub pick_restraints: Vec<PickableRestraint3d>,
    opaque_rings: Vec<CachedRibbonRing>,
    blend_rings: Vec<CachedRibbonRing>,
}

#[inline]
fn cpk_element_rgba(elem: &str, is_metal: bool, alpha: f32) -> [f32; 4] {
    if is_metal {
        let rgb = match elem {
            "ZN" => [0.54, 0.62, 0.86],
            "FE" => [0.88, 0.44, 0.20],
            "CU" => [0.82, 0.52, 0.26],
            "MG" => [0.36, 0.86, 0.36],
            "CA" => [0.32, 0.90, 0.58],
            "MN" => [0.64, 0.48, 0.84],
            "CO" | "NI" => [0.38, 0.72, 0.78],
            _ => [0.76, 0.64, 0.92],
        };
        return [rgb[0], rgb[1], rgb[2], alpha];
    }
    let rgb = match elem {
        "C" => [0.74, 0.78, 0.84],
        "N" => [0.26, 0.54, 0.96],
        "O" => [0.94, 0.28, 0.30],
        "S" | "SE" => [0.94, 0.80, 0.22],
        "P" => [0.96, 0.56, 0.18],
        "H" | "D" => [0.92, 0.95, 0.98],
        _ => [0.68, 0.78, 0.74],
    };
    [rgb[0], rgb[1], rgb[2], alpha]
}

#[inline]
fn vdw_radius_angstrom(elem: &str, is_metal: bool) -> f32 {
    if is_metal {
        return 1.45;
    }
    match elem {
        "H" | "D" => 1.10,
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "S" => 1.80,
        "P" => 1.80,
        _ => 1.65,
    }
}

#[inline]
fn catmull_rom_pos_tan(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
    t: f64,
) -> ([f64; 3], [f64; 3]) {
    let t2 = t * t;
    let t3 = t2 * t;
    let mut pos = [0.0f64; 3];
    let mut tan = [0.0f64; 3];
    for d in 0..3 {
        let a0 = 2.0 * p1[d];
        let a1 = -p0[d] + p2[d];
        let a2 = 2.0 * p0[d] - 5.0 * p1[d] + 4.0 * p2[d] - p3[d];
        let a3 = -p0[d] + 3.0 * p1[d] - 3.0 * p2[d] + p3[d];
        pos[d] = 0.5 * (a0 + a1 * t + a2 * t2 + a3 * t3);
        tan[d] = 0.5 * (a1 + 2.0 * a2 * t + 3.0 * a3 * t2);
    }
    (pos, vec3_norm(tan))
}

/// Precomputed `(sin(theta), cos(theta))` for `RIBBON_RING_VERTS = 8` (`k * pi / 4`),
/// eliminating `96,000` per-vertex transcendental calls on `20 x 150 aa` putty updates.
const RING_SIN_COS_8: [(f32, f32); RIBBON_RING_VERTS] = [
    (0.0, 1.0),
    (
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ),
    (1.0, 0.0),
    (
        std::f32::consts::FRAC_1_SQRT_2,
        -std::f32::consts::FRAC_1_SQRT_2,
    ),
    (0.0, -1.0),
    (
        -std::f32::consts::FRAC_1_SQRT_2,
        -std::f32::consts::FRAC_1_SQRT_2,
    ),
    (-1.0, 0.0),
    (
        -std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ),
];

#[inline]
fn write_ring_vertices_with_style(
    verts: &mut [RibbonVertex],
    ring: &CachedRibbonRing,
    style: ResiduePuttyStyle,
    putty_enabled: bool,
) {
    let rgba = if ring.is_highlighted {
        [1.0, 0.92, 0.32, 1.0]
    } else {
        style.rgba
    };
    let (hw, ht) = if putty_enabled {
        (style.radius_angstrom, style.radius_angstrom)
    } else {
        let scale = if ring.is_highlighted { 1.18 } else { 1.0 };
        (
            ring.cartoon_half_axes[0] * scale,
            ring.cartoon_half_axes[1] * scale,
        )
    };

    let inv_w = 1.0 / hw.max(0.04);
    let inv_t = 1.0 / ht.max(0.04);

    for (k, &(st, ct)) in RING_SIN_COS_8.iter().enumerate() {
        let px = ring.center[0] + hw * ct * ring.binormal_v[0] + ht * st * ring.normal_u[0];
        let py = ring.center[1] + hw * ct * ring.binormal_v[1] + ht * st * ring.normal_u[1];
        let pz = ring.center[2] + hw * ct * ring.binormal_v[2] + ht * st * ring.normal_u[2];

        // Elliptical outward normal `(ct / hw) * v + (st / ht) * u`
        let nx_raw = ct * inv_w * ring.binormal_v[0] + st * inv_t * ring.normal_u[0];
        let ny_raw = ct * inv_w * ring.binormal_v[1] + st * inv_t * ring.normal_u[1];
        let nz_raw = ct * inv_w * ring.binormal_v[2] + st * inv_t * ring.normal_u[2];
        let nl = (nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)
            .sqrt()
            .max(1e-6);

        verts[ring.vbo_start + k] = RibbonVertex {
            pos: [px, py, pz],
            normal: [nx_raw / nl, ny_raw / nl, nz_raw / nl],
            color: rgba,
        };
    }
}

#[inline]
fn write_ring_vertices(
    verts: &mut [RibbonVertex],
    ring: &CachedRibbonRing,
    track_data: &QuantitativeTrackData,
) {
    let style = track_data.evaluate_residue_style(
        ring.seq_idx,
        ring.ss.default_rgba(),
        0.28,
        ring.ensemble_rmsd,
        ring.alpha,
    );
    write_ring_vertices_with_style(verts, ring, style, track_data.putty_enabled);
}

/// Configuration controlling how a [`StructureEnsemble3d`] is compiled into [`Mol3dSceneBuffers`].
#[derive(Clone, Debug)]
pub struct SceneBuildConfig {
    pub style: RepresentationStyle,
    pub show_all_ensemble_models: bool,
    pub active_model_idx: usize,
    pub ensemble_bundle_opacity: f32,
    pub show_hydrogens: bool,
    pub show_metal_cofactors: bool,
    pub highlighted_seq_idx: Option<usize>,
    pub highlighted_seq_id: Option<i32>,
    /// Optional single-chain filter (`Some('A')`, etc.); `None` renders all chains.
    pub chain_filter: Option<char>,
}

impl Default for SceneBuildConfig {
    fn default() -> Self {
        Self {
            style: RepresentationStyle::CartoonAndSidechains,
            show_all_ensemble_models: true,
            active_model_idx: 0,
            ensemble_bundle_opacity: 0.28,
            show_hydrogens: false,
            show_metal_cofactors: true,
            highlighted_seq_idx: None,
            highlighted_seq_id: None,
            chain_filter: None,
        }
    }
}

impl Mol3dSceneBuffers {
    /// Update ribbon putty cross-section radii and colormap RGBA values in-place in `< 0.5 ms`
    /// using cached Carson–Bugg spine frames (`zero` spline/bond recomputation!).
    pub fn update_quantitative_putty(&mut self, track_data: &QuantitativeTrackData) {
        let can_cache_by_seq_idx = !matches!(
            track_data.active_track,
            QuantitativeTrack::SecondaryStructure | QuantitativeTrack::EnsembleRmsd
        );
        if can_cache_by_seq_idx {
            let max_seq_idx = self
                .opaque_rings
                .iter()
                .chain(self.blend_rings.iter())
                .filter_map(|r| r.seq_idx)
                .max();
            if let Some(max_k) = max_seq_idx.filter(|&m| m <= 16_384) {
                let mut dense_styles = Vec::with_capacity(max_k + 1);
                for k in 0..=max_k {
                    dense_styles.push(track_data.evaluate_residue_style(
                        Some(k),
                        [0.68, 0.75, 0.84, 1.0],
                        0.28,
                        None,
                        1.0,
                    ));
                }
                let unmapped_style = track_data.evaluate_residue_style(
                    None,
                    [0.68, 0.75, 0.84, 1.0],
                    0.28,
                    None,
                    1.0,
                );
                for ring in &self.opaque_rings {
                    let mut st = ring
                        .seq_idx
                        .and_then(|k| dense_styles.get(k).copied())
                        .unwrap_or(unmapped_style);
                    st.rgba[3] = ring.alpha;
                    write_ring_vertices_with_style(
                        &mut self.opaque_ribbon_verts,
                        ring,
                        st,
                        track_data.putty_enabled,
                    );
                }
                for ring in &self.blend_rings {
                    let mut st = ring
                        .seq_idx
                        .and_then(|k| dense_styles.get(k).copied())
                        .unwrap_or(unmapped_style);
                    st.rgba[3] = ring.alpha;
                    write_ring_vertices_with_style(
                        &mut self.blend_ribbon_verts,
                        ring,
                        st,
                        track_data.putty_enabled,
                    );
                }
                self.scene_gen = self.scene_gen.wrapping_add(1);
                return;
            }
        }

        for ring in &self.opaque_rings {
            write_ring_vertices(&mut self.opaque_ribbon_verts, ring, track_data);
        }
        for ring in &self.blend_rings {
            write_ring_vertices(&mut self.blend_ribbon_verts, ring, track_data);
        }
        self.scene_gen = self.scene_gen.wrapping_add(1);
    }

    /// Replace 3D NOE/PRE restraint cylinders and pickables in `< 2.0 ms`.
    pub fn set_restraint_overlay(&mut self, overlay: &RestraintOverlayBuild) {
        self.restraint_cylinders.clone_from(&overlay.cylinders);
        self.pick_restraints.clone_from(&overlay.pickables);
        self.scene_gen = self.scene_gen.wrapping_add(1);
    }
}

/// Compile a [`StructureEnsemble3d`] into hardware-instanced [`Mol3dSceneBuffers`].
pub fn build_mol3d_scene(
    ensemble: &StructureEnsemble3d,
    cfg: &SceneBuildConfig,
    track_data: &QuantitativeTrackData,
    restraint_overlay: Option<&RestraintOverlayBuild>,
    next_gen: u64,
) -> Mol3dSceneBuffers {
    let mut out = Mol3dSceneBuffers {
        scene_gen: next_gen,
        ..Default::default()
    };

    if ensemble.models.is_empty() {
        return out;
    }

    let primary_idx = cfg.active_model_idx.min(ensemble.models.len() - 1);
    let model_indices: Vec<usize> = if cfg.show_all_ensemble_models && ensemble.models.len() > 1 {
        (0..ensemble.models.len()).collect()
    } else {
        vec![primary_idx]
    };

    let draw_cartoon = matches!(
        cfg.style,
        RepresentationStyle::Cartoon | RepresentationStyle::CartoonAndSidechains
    );
    let draw_sidechain_sticks = cfg.style == RepresentationStyle::CartoonAndSidechains;
    let draw_all_sticks = matches!(
        cfg.style,
        RepresentationStyle::LicoriceSticks | RepresentationStyle::BallAndStick
    );
    let draw_atom_spheres = matches!(
        cfg.style,
        RepresentationStyle::BallAndStick | RepresentationStyle::Spacefill
    );

    for &m_idx in &model_indices {
        let model = &ensemble.models[m_idx];
        let is_primary = m_idx == primary_idx;
        let alpha = if is_primary {
            1.0
        } else {
            cfg.ensemble_bundle_opacity.clamp(0.06, 0.92)
        };
        let is_translucent = alpha < 0.98;

        // 1. Carson & Bugg (1986) Cubic Ribbon Extrusion along each contiguous polypeptide segment
        if draw_cartoon {
            for chain in &model.chains {
                if cfg.chain_filter.is_some_and(|fc| chain.chain_id != fc) {
                    continue;
                }
                append_chain_cartoon_ribbon(
                    chain,
                    m_idx,
                    is_primary,
                    alpha,
                    is_translucent,
                    ensemble,
                    cfg,
                    track_data,
                    &mut out,
                );
            }
        }

        // 2. Covalent Atom Spheres & Half-Bond CPK Cylinders
        // Note: on 20-conformer ensembles in `CartoonAndSidechains` mode, render full cartoon bundle
        // across all conformers and detailed sidechain sticks on the primary conformer (or selected
        // residue across all conformers) unless an explicit all-atom mode is chosen, keeping visual
        // clarity high and draw buffers lean while still supporting full 48,000-atom rendering!
        let emit_sticks_for_model = draw_all_sticks
            || draw_atom_spheres
            || (draw_sidechain_sticks && (is_primary || ensemble.models.len() <= 5));

        for chain in &model.chains {
            if cfg.chain_filter.is_some_and(|fc| chain.chain_id != fc) {
                continue;
            }
            let mut prev_c_atom: Option<(i32, [f32; 3], [f32; 4])> = None;
            for res in &chain.residues {
                let is_hi = (cfg.highlighted_seq_idx.is_some()
                    && res.sequence_idx == cfg.highlighted_seq_idx)
                    || (cfg.highlighted_seq_id.is_some()
                        && Some(res.seq_id) == cfg.highlighted_seq_id);

                if is_hi && is_primary {
                    if let Some(ca) = res.atom_pos("CA") {
                        out.blend_spheres.push(SphereInstance {
                            center_radius: [ca[0], ca[1], ca[2], 0.82],
                            color: [1.0, 0.88, 0.22, 0.42],
                        });
                    }
                }

                if !(emit_sticks_for_model || is_hi) {
                    continue;
                }

                let stick_radius = match cfg.style {
                    RepresentationStyle::CartoonAndSidechains => {
                        if is_hi {
                            0.19
                        } else {
                            0.14
                        }
                    }
                    RepresentationStyle::LicoriceSticks => 0.18,
                    RepresentationStyle::BallAndStick => 0.13,
                    _ => 0.14,
                };

                // Collect visible atoms for this residue
                let vis_atoms: Vec<&StructureAtom3d> = res
                    .atoms
                    .iter()
                    .filter(|a| {
                        if !cfg.show_hydrogens && (a.element == "H" || a.element == "D") {
                            return false;
                        }
                        if draw_sidechain_sticks && !draw_all_sticks && !draw_atom_spheres {
                            // Include `CA` anchor + sidechain atoms (plus `N` on `PRO` ring closure)
                            !matches!(a.atom_name.as_str(), "C" | "O" | "OXT" | "H" | "HN")
                                && (a.atom_name != "N" || res.res_name == "PRO")
                        } else {
                            true
                        }
                    })
                    .collect();

                for &a in &vis_atoms {
                    let mut cpk = cpk_element_rgba(&a.element, false, alpha);
                    if is_hi && a.element == "C" {
                        cpk = [0.98, 0.84, 0.26, alpha];
                    }

                    if draw_atom_spheres || draw_sidechain_sticks || draw_all_sticks {
                        let rad = match cfg.style {
                            RepresentationStyle::Spacefill => {
                                vdw_radius_angstrom(&a.element, false)
                            }
                            RepresentationStyle::BallAndStick => {
                                if a.element == "H" {
                                    0.24
                                } else {
                                    0.36
                                }
                            }
                            _ => stick_radius * 1.02,
                        };
                        let inst = SphereInstance {
                            center_radius: [a.pos[0], a.pos[1], a.pos[2], rad],
                            color: cpk,
                        };
                        if is_translucent {
                            out.blend_spheres.push(inst);
                        } else {
                            out.opaque_spheres.push(inst);
                        }

                        if is_primary {
                            out.pick_spheres.push(PickableSphere3d {
                                model_idx: m_idx,
                                chain_id: chain.chain_id,
                                seq_id: res.seq_id,
                                residue_idx: res.sequence_idx,
                                residue_name: res.res_name.clone(),
                                atom_name: a.atom_name.clone(),
                                is_metal: false,
                                center: [a.pos[0] as f64, a.pos[1] as f64, a.pos[2] as f64],
                                pick_radius: (rad as f64).max(0.32),
                            });
                        }
                    }
                }

                if cfg.style != RepresentationStyle::Spacefill {
                    // Intra-residue covalent bonds via interatomic distance threshold (`<= 1.98 Å` heavy, `<= 1.25 Å` H)
                    for i in 0..vis_atoms.len() {
                        for j in (i + 1)..vis_atoms.len() {
                            let ai = vis_atoms[i];
                            let aj = vis_atoms[j];
                            let max_d = if ai.element == "H" || aj.element == "H" {
                                1.25
                            } else if ai.element == "S" || aj.element == "S" {
                                2.12
                            } else {
                                1.92
                            };
                            let dx = ai.pos[0] - aj.pos[0];
                            let dy = ai.pos[1] - aj.pos[1];
                            let dz = ai.pos[2] - aj.pos[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 > 0.16 && d2 <= max_d * max_d {
                                let mut ci = cpk_element_rgba(&ai.element, false, alpha);
                                let mut cj = cpk_element_rgba(&aj.element, false, alpha);
                                if is_hi {
                                    if ai.element == "C" {
                                        ci = [0.98, 0.84, 0.26, alpha];
                                    }
                                    if aj.element == "C" {
                                        cj = [0.98, 0.84, 0.26, alpha];
                                    }
                                }
                                let cyl = CylinderInstance::split_bond(
                                    ai.pos,
                                    aj.pos,
                                    stick_radius,
                                    ci,
                                    cj,
                                );
                                if is_translucent {
                                    out.blend_cylinders.push(cyl);
                                } else {
                                    out.opaque_cylinders.push(cyl);
                                }
                            }
                        }
                    }

                    // Inter-residue peptide bond `C(i-1) - N(i)` in all-atom stick modes
                    if draw_all_sticks {
                        if let Some(n_atom) = vis_atoms.iter().find(|a| a.atom_name == "N") {
                            if let Some((prev_sid, prev_c, prev_col)) = prev_c_atom {
                                let dx = prev_c[0] - n_atom.pos[0];
                                let dy = prev_c[1] - n_atom.pos[1];
                                let dz = prev_c[2] - n_atom.pos[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                if res.seq_id >= prev_sid && d2 <= 4.0 {
                                    let cn = cpk_element_rgba("N", false, alpha);
                                    let cyl = CylinderInstance::split_bond(
                                        prev_c,
                                        n_atom.pos,
                                        stick_radius,
                                        prev_col,
                                        cn,
                                    );
                                    if is_translucent {
                                        out.blend_cylinders.push(cyl);
                                    } else {
                                        out.opaque_cylinders.push(cyl);
                                    }
                                }
                            }
                        }
                        prev_c_atom = vis_atoms
                            .iter()
                            .find(|a| a.atom_name == "C")
                            .map(|c| (res.seq_id, c.pos, cpk_element_rgba("C", false, alpha)));
                    }
                }
            }
        }

        // 3. Metal Cofactors, Ligands & Coordination Bonds (`<= 2.75 Å` to Cys/His/Asp/Glu donors)
        if cfg.show_metal_cofactors {
            for het in &model.het_atoms {
                if cfg.chain_filter.is_some_and(|fc| het.chain_id != fc) {
                    continue;
                }
                let rad = if het.is_metal {
                    if cfg.style == RepresentationStyle::Spacefill {
                        1.55
                    } else {
                        0.92
                    }
                } else if cfg.style == RepresentationStyle::Spacefill {
                    vdw_radius_angstrom(&het.element, false)
                } else {
                    0.34
                };
                let col = cpk_element_rgba(&het.element, het.is_metal, alpha);
                let sp = SphereInstance {
                    center_radius: [het.pos[0], het.pos[1], het.pos[2], rad],
                    color: col,
                };
                if is_translucent {
                    out.blend_spheres.push(sp);
                } else {
                    out.opaque_spheres.push(sp);
                }

                if is_primary {
                    out.pick_spheres.push(PickableSphere3d {
                        model_idx: m_idx,
                        chain_id: het.chain_id,
                        seq_id: het.seq_id,
                        residue_idx: None,
                        residue_name: het.res_name.clone(),
                        atom_name: het.atom_name.clone(),
                        is_metal: het.is_metal,
                        center: [het.pos[0] as f64, het.pos[1] as f64, het.pos[2] as f64],
                        pick_radius: (rad as f64).max(0.45),
                    });
                }

                if het.is_metal && is_primary {
                    for chain in &model.chains {
                        for res in &chain.residues {
                            for donor in &res.atoms {
                                if !matches!(
                                    donor.atom_name.as_str(),
                                    "SG" | "SD"
                                        | "ND1"
                                        | "NE2"
                                        | "OD1"
                                        | "OD2"
                                        | "OE1"
                                        | "OE2"
                                        | "OG"
                                        | "OG1"
                                        | "O"
                                ) {
                                    continue;
                                }
                                let dx = het.pos[0] - donor.pos[0];
                                let dy = het.pos[1] - donor.pos[1];
                                let dz = het.pos[2] - donor.pos[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                if d2 <= 2.75 * 2.75 {
                                    out.opaque_cylinders.push(CylinderInstance::uniform(
                                        het.pos, donor.pos, 0.09, col, 5.0,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(ov) = restraint_overlay {
        out.restraint_cylinders.clone_from(&ov.cylinders);
        out.pick_restraints.clone_from(&ov.pickables);
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn append_chain_cartoon_ribbon(
    chain: &PolymerChain3d,
    model_idx: usize,
    is_primary: bool,
    alpha: f32,
    is_translucent: bool,
    ensemble: &StructureEnsemble3d,
    cfg: &SceneBuildConfig,
    track_data: &QuantitativeTrackData,
    out: &mut Mol3dSceneBuffers,
) {
    // Split chain at missing `CA` or peptide breaks (`d(CA_i, CA_{i+1}) > 4.8 Å`)
    let mut seg_start = 0usize;
    while seg_start < chain.residues.len() {
        if chain.residues[seg_start].atom_pos("CA").is_none() {
            seg_start += 1;
            continue;
        }
        let mut seg_end = seg_start + 1;
        while seg_end < chain.residues.len() {
            let (Some(prev_ca), Some(cur_ca)) = (
                chain.residues[seg_end - 1].atom_pos("CA"),
                chain.residues[seg_end].atom_pos("CA"),
            ) else {
                break;
            };
            if vec3_len(vec3_sub(cur_ca, prev_ca)) > 4.8 {
                break;
            }
            seg_end += 1;
        }
        let slice = &chain.residues[seg_start..seg_end];
        if slice.len() >= 2 {
            extrude_carson_bugg_segment(
                slice,
                chain.chain_id,
                model_idx,
                is_primary,
                alpha,
                is_translucent,
                ensemble,
                cfg,
                track_data,
                out,
            );
        }
        seg_start = seg_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn extrude_carson_bugg_segment(
    residues: &[PolymerResidue3d],
    chain_id: char,
    model_idx: usize,
    is_primary: bool,
    alpha: f32,
    is_translucent: bool,
    ensemble: &StructureEnsemble3d,
    cfg: &SceneBuildConfig,
    track_data: &QuantitativeTrackData,
    out: &mut Mol3dSceneBuffers,
) {
    let n = residues.len();
    let mut ca: Vec<[f64; 3]> = Vec::with_capacity(n);
    for r in residues {
        let p = r.atom_pos("CA").unwrap_or([0.0; 3]);
        ca.push([p[0] as f64, p[1] as f64, p[2] as f64]);
    }

    // Smooth beta-strand `CA` pleat zig-zag (`0.5*CA_i + 0.25*(CA_{i-1} + CA_{i+1})`) per Carson & Bugg (1986)
    let mut guide = ca.clone();
    for i in 1..(n - 1) {
        if residues[i].ss == SecondaryStructureKind::Sheet {
            for d in 0..3 {
                guide[i][d] = 0.50 * ca[i][d] + 0.25 * (ca[i - 1][d] + ca[i + 1][d]);
            }
        }
    }

    // Sign-consistent peptide-plane normal/width vectors `plane_v[i]` (`v_i . v_{i-1} >= 0`)
    let mut plane_v = vec![[0.0f64, 1.0, 0.0]; n];
    for i in 0..n {
        let ca_cur = ca[i];
        let next_ca = if i + 1 < n { ca[i + 1] } else { ca[i] };
        let prev_ca = if i > 0 { ca[i - 1] } else { ca[i] };
        let axis = vec3_norm([
            next_ca[0] - prev_ca[0],
            next_ca[1] - prev_ca[1],
            next_ca[2] - prev_ca[2],
        ]);
        let raw_b = if let Some(o) = residues[i].atom_pos("O") {
            let co = [
                (o[0] as f64) - ca_cur[0],
                (o[1] as f64) - ca_cur[1],
                (o[2] as f64) - ca_cur[2],
            ];
            let proj = vec3_dot(co, axis);
            let perp = [
                co[0] - proj * axis[0],
                co[1] - proj * axis[1],
                co[2] - proj * axis[2],
            ];
            if vec3_len(perp) > 1e-4 {
                vec3_norm(perp)
            } else {
                vec3_norm(vec3_cross(axis, [0.0, 1.0, 0.0]))
            }
        } else {
            let fallback = if axis[1].abs() > 0.85 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            vec3_norm(vec3_cross(axis, fallback))
        };

        plane_v[i] = if i > 0 && vec3_dot(raw_b, plane_v[i - 1]) < 0.0 {
            [-raw_b[0], -raw_b[1], -raw_b[2]]
        } else {
            raw_b
        };
    }

    let (verts_dst, indices_dst, rings_dst) = if is_translucent {
        (
            &mut out.blend_ribbon_verts,
            &mut out.blend_ribbon_indices,
            &mut out.blend_rings,
        )
    } else {
        (
            &mut out.opaque_ribbon_verts,
            &mut out.opaque_ribbon_indices,
            &mut out.opaque_rings,
        )
    };

    let total_rings = (n - 1) * RIBBON_SUBDIVS + 1;
    let first_ring_idx = verts_dst.len() / RIBBON_RING_VERTS;
    verts_dst.resize(
        verts_dst.len() + total_rings * RIBBON_RING_VERTS,
        RibbonVertex::zeroed(),
    );

    let mut prev_pick_pt: Option<[f64; 3]> = None;

    for seg in 0..(n - 1) {
        let p0 = if seg > 0 { guide[seg - 1] } else { guide[0] };
        let p1 = guide[seg];
        let p2 = guide[seg + 1];
        let p3 = if seg + 2 < n {
            guide[seg + 2]
        } else {
            guide[n - 1]
        };

        let sub_end = if seg + 2 == n {
            RIBBON_SUBDIVS
        } else {
            RIBBON_SUBDIVS - 1
        };

        for sub in 0..=sub_end {
            let t = (sub as f64) / (RIBBON_SUBDIVS as f64);
            let (pos, tan) = catmull_rom_pos_tan(p0, p1, p2, p3, t);

            let v_interp = [
                (1.0 - t) * plane_v[seg][0] + t * plane_v[seg + 1][0],
                (1.0 - t) * plane_v[seg][1] + t * plane_v[seg + 1][1],
                (1.0 - t) * plane_v[seg][2] + t * plane_v[seg + 1][2],
            ];
            let dot_vt = vec3_dot(v_interp, tan);
            let binormal = vec3_norm([
                v_interp[0] - dot_vt * tan[0],
                v_interp[1] - dot_vt * tan[1],
                v_interp[2] - dot_vt * tan[2],
            ]);
            let normal = vec3_norm(vec3_cross(tan, binormal));

            let owner_idx = if t < 0.5 { seg } else { seg + 1 };
            let res = &residues[owner_idx];
            let ss = res.ss;

            // Detect C-terminal end of a beta-strand (`Sheet` followed by non-`Sheet` or chain end)
            // to flare into a classic directional Carson–Bugg arrowhead!
            let is_sheet_cterm = ss == SecondaryStructureKind::Sheet
                && (owner_idx + 1 >= n
                    || residues[owner_idx + 1].ss != SecondaryStructureKind::Sheet);

            let cartoon_half_axes = match ss {
                SecondaryStructureKind::Helix => [1.12f32, 0.22f32],
                SecondaryStructureKind::Sheet => {
                    if is_sheet_cterm && owner_idx == seg + 1 {
                        let arrow_u = ((t - 0.35) / 0.65).clamp(0.0, 1.0) as f32;
                        let flare = 1.95 * (1.0 - arrow_u) + 0.14 * arrow_u;
                        [flare, 0.22]
                    } else if is_sheet_cterm && owner_idx == seg && seg + 2 == n {
                        let flare = 1.95 * (1.0 - (t as f32)) + 0.14 * (t as f32);
                        [flare, 0.22]
                    } else {
                        [1.18, 0.20]
                    }
                }
                SecondaryStructureKind::Coil => [0.28, 0.28],
            };

            let rmsd = res
                .sequence_idx
                .and_then(|k| ensemble.per_residue_ca_rmsd.get(k).copied());
            let is_hi = (cfg.highlighted_seq_idx.is_some()
                && res.sequence_idx == cfg.highlighted_seq_idx)
                || (cfg.highlighted_seq_id.is_some() && Some(res.seq_id) == cfg.highlighted_seq_id);

            let ring_serial = seg * RIBBON_SUBDIVS + sub;
            let vbo_start = (first_ring_idx + ring_serial) * RIBBON_RING_VERTS;

            let ring = CachedRibbonRing {
                vbo_start,
                center: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                normal_u: [normal[0] as f32, normal[1] as f32, normal[2] as f32],
                binormal_v: [binormal[0] as f32, binormal[1] as f32, binormal[2] as f32],
                seq_idx: res.sequence_idx,
                ss,
                ensemble_rmsd: rmsd,
                cartoon_half_axes,
                alpha,
                is_highlighted: is_hi,
            };
            write_ring_vertices(verts_dst, &ring, track_data);
            rings_dst.push(ring);

            if is_primary {
                if let Some(p_prev) = prev_pick_pt {
                    let pick_rad = (cartoon_half_axes[0].max(0.42)) as f64;
                    out.pick_ribbons.push(PickableRibbonSegment3d {
                        model_idx,
                        chain_id,
                        seq_id: res.seq_id,
                        residue_idx: res.sequence_idx,
                        residue_name: res.res_name.clone(),
                        p0: p_prev,
                        p1: pos,
                        pick_radius: pick_rad,
                    });
                }
                prev_pick_pt = Some(pos);
            }
        }
    }

    // Stitch consecutive profile rings into indexed triangle strips
    for r in 0..(total_rings - 1) {
        let base0 = ((first_ring_idx + r) * RIBBON_RING_VERTS) as u32;
        let base1 = ((first_ring_idx + r + 1) * RIBBON_RING_VERTS) as u32;
        for k in 0..(RIBBON_RING_VERTS as u32) {
            let kn = (k + 1) % (RIBBON_RING_VERTS as u32);
            indices_dst.extend_from_slice(&[
                base0 + k,
                base1 + k,
                base1 + kn,
                base0 + k,
                base1 + kn,
                base0 + kn,
            ]);
        }
    }
}

// ============================================================================
// 9. Unit Sphere & Half-Bond Cylinder Template Meshes + `wgpu` Pipeline
// ============================================================================

fn build_unit_icosphere_sub1() -> (Vec<TemplatePosVertex>, Vec<u16>) {
    let phi = 0.5 * (1.0 + 5.0f32.sqrt());
    let norm = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let mut verts: Vec<[f32; 3]> = vec![
        norm([-1.0, phi, 0.0]),
        norm([1.0, phi, 0.0]),
        norm([-1.0, -phi, 0.0]),
        norm([1.0, -phi, 0.0]),
        norm([0.0, -1.0, phi]),
        norm([0.0, 1.0, phi]),
        norm([0.0, -1.0, -phi]),
        norm([0.0, 1.0, -phi]),
        norm([phi, 0.0, -1.0]),
        norm([phi, 0.0, 1.0]),
        norm([-phi, 0.0, -1.0]),
        norm([-phi, 0.0, 1.0]),
    ];
    let base_tris: [[u16; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    let mut mid_cache: BTreeMap<(u16, u16), u16> = BTreeMap::new();
    let mut sub_tris: Vec<u16> = Vec::with_capacity(240);
    for [a, b, c] in base_tris {
        let mut midpoint = |i: u16, j: u16| -> u16 {
            let key = if i < j { (i, j) } else { (j, i) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let vi = verts[i as usize];
            let vj = verts[j as usize];
            let m = norm([
                0.5 * (vi[0] + vj[0]),
                0.5 * (vi[1] + vj[1]),
                0.5 * (vi[2] + vj[2]),
            ]);
            let idx = verts.len() as u16;
            verts.push(m);
            mid_cache.insert(key, idx);
            idx
        };
        let ab = midpoint(a, b);
        let bc = midpoint(b, c);
        let ca = midpoint(c, a);
        sub_tris.extend_from_slice(&[a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]);
    }

    (
        verts
            .into_iter()
            .map(|pos| TemplatePosVertex { pos })
            .collect(),
        sub_tris,
    )
}

fn build_unit_split_cylinder() -> (Vec<TemplatePosVertex>, Vec<u16>) {
    const SIDES: usize = 10;
    let z_rings: [f32; 4] = [0.0, 0.50, 0.50005, 1.0];
    let mut verts = Vec::with_capacity(SIDES * 4);
    for &z in &z_rings {
        for s in 0..SIDES {
            let th = (s as f32) * std::f32::consts::TAU / (SIDES as f32);
            let (sin_t, cos_t) = th.sin_cos();
            verts.push(TemplatePosVertex {
                pos: [cos_t, sin_t, z],
            });
        }
    }
    let mut indices = Vec::with_capacity(SIDES * 12);
    for &(r0, r1) in &[(0usize, 1usize), (2usize, 3usize)] {
        let b0 = (r0 * SIDES) as u16;
        let b1 = (r1 * SIDES) as u16;
        for s in 0..(SIDES as u16) {
            let sn = (s + 1) % (SIDES as u16);
            indices.extend_from_slice(&[b0 + s, b1 + s, b1 + sn, b0 + s, b1 + sn, b0 + sn]);
        }
    }
    (verts, indices)
}

struct OffscreenTarget3d {
    width: u32,
    height: u32,
    msaa_view: wgpu::TextureView,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    resolve_tex: wgpu::Texture,
    resolve_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    blit_bind_group: wgpu::BindGroup,
}

struct UploadedSceneBuffers {
    scene_gen: u64,
    opaque_ribbon_vbo: wgpu::Buffer,
    opaque_ribbon_ibo: wgpu::Buffer,
    opaque_ribbon_idx_count: u32,
    blend_ribbon_vbo: wgpu::Buffer,
    blend_ribbon_ibo: wgpu::Buffer,
    blend_ribbon_idx_count: u32,
    opaque_sphere_vbo: wgpu::Buffer,
    opaque_sphere_count: u32,
    blend_sphere_vbo: wgpu::Buffer,
    blend_sphere_count: u32,
    opaque_cyl_vbo: wgpu::Buffer,
    opaque_cyl_count: u32,
    blend_cyl_vbo: wgpu::Buffer,
    blend_cyl_count: u32,
    restraint_cyl_vbo: wgpu::Buffer,
    restraint_cyl_count: u32,
}

/// Persistent `wgpu` 3D rendering resource registered in `egui_wgpu::CallbackResources` (and usable
/// headlessly in native unit/benchmark tests and high-DPI PNG export).
pub struct Mol3dPipelineResource {
    uniform_buf: wgpu::Buffer,
    scene_bind_group: wgpu::BindGroup,
    ribbon_opaque_pl: wgpu::RenderPipeline,
    ribbon_blend_pl: wgpu::RenderPipeline,
    sphere_opaque_pl: wgpu::RenderPipeline,
    sphere_blend_pl: wgpu::RenderPipeline,
    cyl_opaque_pl: wgpu::RenderPipeline,
    cyl_blend_pl: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_pl: Option<wgpu::RenderPipeline>,
    sphere_template_vbo: wgpu::Buffer,
    sphere_template_ibo: wgpu::Buffer,
    sphere_template_indices: u32,
    cyl_template_vbo: wgpu::Buffer,
    cyl_template_ibo: wgpu::Buffer,
    cyl_template_indices: u32,
    target: Option<OffscreenTarget3d>,
    uploaded: Option<UploadedSceneBuffers>,
    last_upload_error: Option<String>,
}

/// Validate a prospective GPU buffer allocation against `wgpu::Limits::max_buffer_size` (and
/// `max_storage_buffer_binding_size` when `check_storage_binding` is set) before invoking
/// `device.create_buffer` / `device.create_buffer_init`, preventing validation panics on massive
/// ensembles.
pub fn validate_mol3d_buffer_limits(
    limits: &wgpu::Limits,
    label: &str,
    byte_len: u64,
    check_storage_binding: bool,
) -> Result<(), String> {
    if byte_len > limits.max_buffer_size {
        return Err(format!(
            "3D GPU buffer '{label}' ({byte_len} B) exceeds adapter max_buffer_size ({} B)",
            limits.max_buffer_size
        ));
    }
    if check_storage_binding
        && limits.max_storage_buffer_binding_size > 0
        && byte_len > limits.max_storage_buffer_binding_size
    {
        return Err(format!(
            "3D GPU buffer '{label}' ({byte_len} B) exceeds adapter max_storage_buffer_binding_size ({} B)",
            limits.max_storage_buffer_binding_size
        ));
    }
    Ok(())
}

/// Validate all 3D scene geometry buffer sizes against both `max_buffer_size` and
/// `max_storage_buffer_binding_size` on `limits`.
pub fn validate_scene_gpu_buffer_limits(
    limits: &wgpu::Limits,
    scene: &Mol3dSceneBuffers,
) -> Result<(), String> {
    let specs: [(&str, usize); 9] = [
        (
            "mol3d-op-rib-vbo",
            std::mem::size_of_val(scene.opaque_ribbon_verts.as_slice()),
        ),
        (
            "mol3d-op-rib-ibo",
            std::mem::size_of_val(scene.opaque_ribbon_indices.as_slice()),
        ),
        (
            "mol3d-bl-rib-vbo",
            std::mem::size_of_val(scene.blend_ribbon_verts.as_slice()),
        ),
        (
            "mol3d-bl-rib-ibo",
            std::mem::size_of_val(scene.blend_ribbon_indices.as_slice()),
        ),
        (
            "mol3d-op-sph-vbo",
            std::mem::size_of_val(scene.opaque_spheres.as_slice()),
        ),
        (
            "mol3d-bl-sph-vbo",
            std::mem::size_of_val(scene.blend_spheres.as_slice()),
        ),
        (
            "mol3d-op-cyl-vbo",
            std::mem::size_of_val(scene.opaque_cylinders.as_slice()),
        ),
        (
            "mol3d-bl-cyl-vbo",
            std::mem::size_of_val(scene.blend_cylinders.as_slice()),
        ),
        (
            "mol3d-rst-cyl-vbo",
            std::mem::size_of_val(scene.restraint_cylinders.as_slice()),
        ),
    ];
    for (label, byte_len) in specs {
        validate_mol3d_buffer_limits(limits, label, byte_len.max(64) as u64, true)?;
    }
    Ok(())
}

impl Mol3dPipelineResource {
    /// Create all 3D hardware pipelines (`4x MSAA` `Rgba8Unorm` + `Depth32Float`) and optional
    /// `egui` surface blit pipeline (`egui_target_format`).
    pub fn new(device: &wgpu::Device, egui_target_format: Option<wgpu::TextureFormat>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nmr-mol3d-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mol3d.wgsl").into()),
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nmr-mol3d-scene-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nmr-mol3d-uniforms"),
            contents: bytemuck::bytes_of(&Mol3dUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let scene_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nmr-mol3d-scene-bg"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nmr-mol3d-scene-pl-layout"),
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });

        let ribbon_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<RibbonVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let template_pos_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TemplatePosVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        };

        let sphere_inst_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SphereInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let cyl_inst_vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CylinderInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let make_3d_pl = |label: &str,
                          vs_entry: &str,
                          fs_entry: &str,
                          buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                          cull_mode: Option<wgpu::Face>,
                          alpha_blend: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&scene_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs_entry),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: MOL3D_COLOR_FORMAT,
                        blend: Some(if alpha_blend {
                            wgpu::BlendState::ALPHA_BLENDING
                        } else {
                            wgpu::BlendState::REPLACE
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: MOL3D_DEPTH_FORMAT,
                    depth_write_enabled: Some(!alpha_blend),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: MOL3D_MSAA_SAMPLES,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };

        let ribbon_vbls = [Some(ribbon_vbl)];
        let ribbon_opaque_pl = make_3d_pl(
            "mol3d-ribbon-opaque",
            "vs_ribbon",
            "fs_lit",
            &ribbon_vbls,
            None,
            false,
        );
        let ribbon_blend_pl = make_3d_pl(
            "mol3d-ribbon-blend",
            "vs_ribbon",
            "fs_lit",
            &ribbon_vbls,
            None,
            true,
        );
        let sphere_vbls = [Some(template_pos_vbl.clone()), Some(sphere_inst_vbl)];
        let sphere_opaque_pl = make_3d_pl(
            "mol3d-sphere-opaque",
            "vs_sphere",
            "fs_lit",
            &sphere_vbls,
            Some(wgpu::Face::Back),
            false,
        );
        let sphere_blend_pl = make_3d_pl(
            "mol3d-sphere-blend",
            "vs_sphere",
            "fs_lit",
            &sphere_vbls,
            Some(wgpu::Face::Back),
            true,
        );
        let cyl_vbls = [Some(template_pos_vbl), Some(cyl_inst_vbl)];
        let cyl_opaque_pl = make_3d_pl(
            "mol3d-cyl-opaque",
            "vs_cylinder",
            "fs_cylinder",
            &cyl_vbls,
            None,
            false,
        );
        let cyl_blend_pl = make_3d_pl(
            "mol3d-cyl-blend",
            "vs_cylinder",
            "fs_cylinder",
            &cyl_vbls,
            None,
            true,
        );

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nmr-mol3d-blit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nmr-mol3d-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let blit_pl = egui_target_format.map(|fmt| {
            let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("nmr-mol3d-blit-layout"),
                bind_group_layouts: &[Some(&blit_bgl)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("nmr-mol3d-blit-pl"),
                layout: Some(&blit_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_blit"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_blit"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        });

        let (sph_v, sph_i) = build_unit_icosphere_sub1();
        let sphere_template_vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mol3d-sphere-template-vbo"),
            contents: bytemuck::cast_slice(&sph_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_template_ibo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mol3d-sphere-template-ibo"),
            contents: bytemuck::cast_slice(&sph_i),
            usage: wgpu::BufferUsages::INDEX,
        });

        let (cyl_v, cyl_i) = build_unit_split_cylinder();
        let cyl_template_vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mol3d-cyl-template-vbo"),
            contents: bytemuck::cast_slice(&cyl_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cyl_template_ibo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mol3d-cyl-template-ibo"),
            contents: bytemuck::cast_slice(&cyl_i),
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            uniform_buf,
            scene_bind_group,
            ribbon_opaque_pl,
            ribbon_blend_pl,
            sphere_opaque_pl,
            sphere_blend_pl,
            cyl_opaque_pl,
            cyl_blend_pl,
            blit_bgl,
            blit_sampler,
            blit_pl,
            sphere_template_vbo,
            sphere_template_ibo,
            sphere_template_indices: sph_i.len() as u32,
            cyl_template_vbo,
            cyl_template_ibo,
            cyl_template_indices: cyl_i.len() as u32,
            target: None,
            uploaded: None,
            last_upload_error: None,
        }
    }

    fn ensure_target(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.clamp(2, 4096);
        let h = height.clamp(2, 4096);
        if self
            .target
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h)
        {
            return;
        }
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mol3d-msaa-color"),
            size: extent,
            mip_level_count: 1,
            sample_count: MOL3D_MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: MOL3D_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mol3d-resolve-color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: MOL3D_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mol3d-msaa-depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: MOL3D_MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: MOL3D_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let msaa_view = msaa_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let resolve_view = resolve_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mol3d-blit-bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        self.target = Some(OffscreenTarget3d {
            width: w,
            height: h,
            msaa_view,
            resolve_tex,
            resolve_view,
            depth_view,
            blit_bind_group,
        });
    }

    fn ensure_scene_uploaded(&mut self, device: &wgpu::Device, scene: &Mol3dSceneBuffers) {
        if self
            .uploaded
            .as_ref()
            .is_some_and(|u| u.scene_gen == scene.scene_gen)
        {
            return;
        }

        let limits = device.limits();
        if let Err(err) = validate_scene_gpu_buffer_limits(&limits, scene) {
            self.uploaded = None;
            self.last_upload_error = Some(err);
            return;
        }
        self.last_upload_error = None;

        let make_vbo = |label: &str, bytes: &[u8]| -> wgpu::Buffer {
            let fallback = [0u8; 64];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &fallback } else { bytes },
                usage: wgpu::BufferUsages::VERTEX,
            })
        };
        let make_ibo = |label: &str, indices: &[u32]| -> wgpu::Buffer {
            let fallback = [0u32; 3];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if indices.is_empty() {
                    bytemuck::cast_slice(&fallback)
                } else {
                    bytemuck::cast_slice(indices)
                },
                usage: wgpu::BufferUsages::INDEX,
            })
        };

        self.uploaded = Some(UploadedSceneBuffers {
            scene_gen: scene.scene_gen,
            opaque_ribbon_vbo: make_vbo(
                "mol3d-op-rib-vbo",
                bytemuck::cast_slice(&scene.opaque_ribbon_verts),
            ),
            opaque_ribbon_ibo: make_ibo("mol3d-op-rib-ibo", &scene.opaque_ribbon_indices),
            opaque_ribbon_idx_count: scene.opaque_ribbon_indices.len() as u32,
            blend_ribbon_vbo: make_vbo(
                "mol3d-bl-rib-vbo",
                bytemuck::cast_slice(&scene.blend_ribbon_verts),
            ),
            blend_ribbon_ibo: make_ibo("mol3d-bl-rib-ibo", &scene.blend_ribbon_indices),
            blend_ribbon_idx_count: scene.blend_ribbon_indices.len() as u32,
            opaque_sphere_vbo: make_vbo(
                "mol3d-op-sph-vbo",
                bytemuck::cast_slice(&scene.opaque_spheres),
            ),
            opaque_sphere_count: scene.opaque_spheres.len() as u32,
            blend_sphere_vbo: make_vbo(
                "mol3d-bl-sph-vbo",
                bytemuck::cast_slice(&scene.blend_spheres),
            ),
            blend_sphere_count: scene.blend_spheres.len() as u32,
            opaque_cyl_vbo: make_vbo(
                "mol3d-op-cyl-vbo",
                bytemuck::cast_slice(&scene.opaque_cylinders),
            ),
            opaque_cyl_count: scene.opaque_cylinders.len() as u32,
            blend_cyl_vbo: make_vbo(
                "mol3d-bl-cyl-vbo",
                bytemuck::cast_slice(&scene.blend_cylinders),
            ),
            blend_cyl_count: scene.blend_cylinders.len() as u32,
            restraint_cyl_vbo: make_vbo(
                "mol3d-rst-cyl-vbo",
                bytemuck::cast_slice(&scene.restraint_cylinders),
            ),
            restraint_cyl_count: scene.restraint_cylinders.len() as u32,
        });
    }

    /// Encode the offscreen `4x MSAA` + `Depth32Float` 3D pass into `encoder` (retaining VRAM
    /// geometry buffers whenever `scene.scene_gen` is unchanged).
    #[allow(clippy::too_many_arguments)]
    pub fn record_offscreen_3d_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        uniforms: &Mol3dUniforms,
        scene: &Mol3dSceneBuffers,
    ) {
        self.ensure_target(device, width, height);
        self.ensure_scene_uploaded(device, scene);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));

        let (Some(target), Some(up)) = (self.target.as_ref(), self.uploaded.as_ref()) else {
            return;
        };

        let clear = wgpu::Color {
            r: uniforms.bg_color[0] as f64,
            g: uniforms.bg_color[1] as f64,
            b: uniforms.bg_color[2] as f64,
            a: uniforms.bg_color[3] as f64,
        };

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nmr-mol3d-offscreen-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.msaa_view,
                depth_slice: None,
                resolve_target: Some(&target.resolve_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_bind_group(0, &self.scene_bind_group, &[]);

        // 1. Opaque geometry (`depth_write_enabled = true`)
        if up.opaque_ribbon_idx_count > 0 {
            rpass.set_pipeline(&self.ribbon_opaque_pl);
            rpass.set_vertex_buffer(0, up.opaque_ribbon_vbo.slice(..));
            rpass.set_index_buffer(up.opaque_ribbon_ibo.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..up.opaque_ribbon_idx_count, 0, 0..1);
        }
        if up.opaque_sphere_count > 0 {
            rpass.set_pipeline(&self.sphere_opaque_pl);
            rpass.set_vertex_buffer(0, self.sphere_template_vbo.slice(..));
            rpass.set_vertex_buffer(1, up.opaque_sphere_vbo.slice(..));
            rpass.set_index_buffer(
                self.sphere_template_ibo.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            rpass.draw_indexed(
                0..self.sphere_template_indices,
                0,
                0..up.opaque_sphere_count,
            );
        }
        if up.opaque_cyl_count > 0 {
            rpass.set_pipeline(&self.cyl_opaque_pl);
            rpass.set_vertex_buffer(0, self.cyl_template_vbo.slice(..));
            rpass.set_vertex_buffer(1, up.opaque_cyl_vbo.slice(..));
            rpass.set_index_buffer(self.cyl_template_ibo.slice(..), wgpu::IndexFormat::Uint16);
            rpass.draw_indexed(0..self.cyl_template_indices, 0, 0..up.opaque_cyl_count);
        }
        if up.restraint_cyl_count > 0 {
            rpass.set_pipeline(&self.cyl_opaque_pl);
            rpass.set_vertex_buffer(0, self.cyl_template_vbo.slice(..));
            rpass.set_vertex_buffer(1, up.restraint_cyl_vbo.slice(..));
            rpass.set_index_buffer(self.cyl_template_ibo.slice(..), wgpu::IndexFormat::Uint16);
            rpass.draw_indexed(0..self.cyl_template_indices, 0, 0..up.restraint_cyl_count);
        }

        // 2. Translucent ensemble conformers & selection halos (`depth_write_enabled = false`)
        if up.blend_ribbon_idx_count > 0 {
            rpass.set_pipeline(&self.ribbon_blend_pl);
            rpass.set_vertex_buffer(0, up.blend_ribbon_vbo.slice(..));
            rpass.set_index_buffer(up.blend_ribbon_ibo.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..up.blend_ribbon_idx_count, 0, 0..1);
        }
        if up.blend_cyl_count > 0 {
            rpass.set_pipeline(&self.cyl_blend_pl);
            rpass.set_vertex_buffer(0, self.cyl_template_vbo.slice(..));
            rpass.set_vertex_buffer(1, up.blend_cyl_vbo.slice(..));
            rpass.set_index_buffer(self.cyl_template_ibo.slice(..), wgpu::IndexFormat::Uint16);
            rpass.draw_indexed(0..self.cyl_template_indices, 0, 0..up.blend_cyl_count);
        }
        if up.blend_sphere_count > 0 {
            rpass.set_pipeline(&self.sphere_blend_pl);
            rpass.set_vertex_buffer(0, self.sphere_template_vbo.slice(..));
            rpass.set_vertex_buffer(1, up.blend_sphere_vbo.slice(..));
            rpass.set_index_buffer(
                self.sphere_template_ibo.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            rpass.draw_indexed(0..self.sphere_template_indices, 0, 0..up.blend_sphere_count);
        }
    }

    /// Blit the MSAA-resolved offscreen 3D texture into `egui`'s active UI `RenderPass`.
    pub fn paint_into_egui(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        let (Some(pl), Some(target)) = (self.blit_pl.as_ref(), self.target.as_ref()) else {
            return;
        };
        render_pass.set_pipeline(pl);
        render_pass.set_bind_group(0, &target.blit_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Render an offscreen `width x height` RGBA8 image synchronously on native desktop / headless
    /// `wgpu` tests (suitable for high-DPI publication PNG export).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_offscreen_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        uniforms: &Mol3dUniforms,
        scene: &Mol3dSceneBuffers,
    ) -> Result<Vec<u8>, String> {
        let w = width.clamp(2, 4096);
        let h = height.clamp(2, 4096);
        let bytes_per_row = (w * 4).div_ceil(256) * 256;
        let readback_bytes = (bytes_per_row as u64) * (h as u64);
        let limits = device.limits();
        validate_mol3d_buffer_limits(&limits, "mol3d-png-readback", readback_bytes, false)?;
        validate_scene_gpu_buffer_limits(&limits, scene)?;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mol3d-png-readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mol3d-offscreen-readback-enc"),
        });
        self.record_offscreen_3d_pass(device, queue, &mut encoder, w, h, uniforms, scene);
        if let Some(err) = self.last_upload_error.as_ref() {
            return Err(err.clone());
        }

        let Some(target) = self.target.as_ref() else {
            return Err("Offscreen 3D target unavailable".to_string());
        };
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.resolve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let sub_idx = queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .map_err(|e| format!("GPU device.poll failed during offscreen 3D readback: {e}"))?;
        let map_res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .map_err(|e| format!("Timed out waiting for offscreen 3D map_async callback: {e}"))?;
        map_res.map_err(|e| format!("Offscreen 3D readback map_async failed: {e}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("Failed mapping offscreen 3D readback buffer: {e}"))?;

        let mut tight = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * bytes_per_row) as usize;
            let end = start + (w * 4) as usize;
            tight.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback.unmap();
        Ok(tight)
    }

    /// Render and encode a high-DPI PNG byte buffer using `nmr_core::chem_render::encode_rgba_png`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_offscreen_png(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        uniforms: &Mol3dUniforms,
        scene: &Mol3dSceneBuffers,
    ) -> Result<Vec<u8>, String> {
        let rgba = self.render_offscreen_rgba(device, queue, width, height, uniforms, scene)?;
        Ok(nmr_core::chem_render::encode_rgba_png(
            width.clamp(2, 4096) as usize,
            height.clamp(2, 4096) as usize,
            &rgba,
        ))
    }
}

/// `egui_wgpu` paint callback rendering `Mol3dSceneBuffers` offscreen (`prepare`) and blitting the
/// resolved `4x MSAA` texture into the dockable 3D Structure Viewport (`paint`).
pub struct Mol3dPaintCallback {
    pub width_px: u32,
    pub height_px: u32,
    pub uniforms: Mol3dUniforms,
    pub scene: Arc<Mol3dSceneBuffers>,
}

impl egui_wgpu::CallbackTrait for Mol3dPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = resources.get_mut::<Mol3dPipelineResource>() {
            res.record_offscreen_3d_pass(
                device,
                queue,
                egui_encoder,
                self.width_px,
                self.height_px,
                &self.uniforms,
                &self.scene,
            );
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = resources.get::<Mol3dPipelineResource>() else {
            return;
        };
        let vp = info.viewport_in_pixels();
        if vp.width_px <= 0 || vp.height_px <= 0 {
            return;
        }
        render_pass.set_viewport(
            vp.left_px as f32,
            vp.top_px as f32,
            vp.width_px as f32,
            vp.height_px as f32,
            0.0,
            1.0,
        );
        res.paint_into_egui(render_pass);
    }
}

// ============================================================================
// 10. Deterministic Depth-Sorted & XML-Escaped Publication SVG Export
// ============================================================================

#[derive(Clone)]
enum SvgPrim3d {
    Line {
        depth: f64,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        stroke_px: f64,
        rgba: [f32; 4],
        dashed: bool,
        tooltip: String,
    },
    Circle {
        depth: f64,
        cx: f64,
        cy: f64,
        r_px: f64,
        rgba: [f32; 4],
        tooltip: String,
    },
}

impl SvgPrim3d {
    #[inline]
    fn depth(&self) -> f64 {
        match self {
            Self::Line { depth, .. } | Self::Circle { depth, .. } => *depth,
        }
    }
}

#[inline]
fn rgba_to_svg_hex(rgba: [f32; 4]) -> (String, f32) {
    let r = (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    (format!("#{r:02x}{g:02x}{b:02x}"), rgba[3].clamp(0.0, 1.0))
}

/// Export a deterministic, back-to-front depth-sorted vector `SVG` snapshot of the current 3D
/// view, applying [`escape_xml`] to EVERY interpolated metadata/title/chain/residue/atom/restraint
/// string so hostile characters (`<`, `>`, `&`, `"`, `'`) can never break XML well-formedness.
pub fn export_structure_svg(
    ensemble: &StructureEnsemble3d,
    camera: &ArcballCamera,
    cfg: &SceneBuildConfig,
    track_data: &QuantitativeTrackData,
    restraint_overlay: Option<&RestraintOverlayBuild>,
    width: u32,
    height: u32,
) -> String {
    let w = width.clamp(120, 8192) as f64;
    let h = height.clamp(120, 8192) as f64;
    let px_per_angstrom_ref = h / (2.0 * camera.ortho_half_height()).max(1.0);
    let mut prims: Vec<SvgPrim3d> = Vec::new();

    if let Some(m0) = ensemble.models.get(
        cfg.active_model_idx
            .min(ensemble.models.len().saturating_sub(1)),
    ) {
        for chain in &m0.chains {
            if cfg.chain_filter.is_some_and(|cid| cid != chain.chain_id) {
                continue;
            }
            for w_pair in chain.residues.windows(2) {
                let (r0, r1) = (&w_pair[0], &w_pair[1]);
                let (Some(ca0), Some(ca1)) = (r0.atom_pos("CA"), r1.atom_pos("CA")) else {
                    continue;
                };
                if vec3_len(vec3_sub(ca1, ca0)) > 4.8 {
                    continue;
                }
                let p0 = [ca0[0] as f64, ca0[1] as f64, ca0[2] as f64];
                let p1 = [ca1[0] as f64, ca1[1] as f64, ca1[2] as f64];
                if let (Some((x0, y0, d0)), Some((x1, y1, d1))) = (
                    camera.project_world_to_screen(p0, w, h),
                    camera.project_world_to_screen(p1, w, h),
                ) {
                    let rmsd = r0
                        .sequence_idx
                        .and_then(|k| ensemble.per_residue_ca_rmsd.get(k).copied());
                    let style = track_data.evaluate_residue_style(
                        r0.sequence_idx,
                        r0.ss.default_rgba(),
                        0.32,
                        rmsd,
                        1.0,
                    );
                    let width_ang = if track_data.putty_enabled {
                        style.radius_angstrom * 2.0
                    } else {
                        match r0.ss {
                            SecondaryStructureKind::Helix => 1.05,
                            SecondaryStructureKind::Sheet => 1.15,
                            SecondaryStructureKind::Coil => 0.48,
                        }
                    };
                    prims.push(SvgPrim3d::Line {
                        depth: 0.5 * (d0 + d1),
                        x0,
                        y0,
                        x1,
                        y1,
                        stroke_px: ((width_ang as f64) * px_per_angstrom_ref).clamp(1.4, 22.0),
                        rgba: style.rgba,
                        dashed: false,
                        tooltip: format!("{}:{}{}", chain.chain_id, r0.res_name, r0.seq_id),
                    });
                }
            }
        }

        if cfg.show_metal_cofactors {
            for het in &m0.het_atoms {
                if cfg.chain_filter.is_some_and(|cid| cid != het.chain_id) {
                    continue;
                }
                let p = [het.pos[0] as f64, het.pos[1] as f64, het.pos[2] as f64];
                if let Some((cx, cy, depth)) = camera.project_world_to_screen(p, w, h) {
                    let col = cpk_element_rgba(&het.element, het.is_metal, 1.0);
                    let r_ang = if het.is_metal { 0.92 } else { 0.36 };
                    prims.push(SvgPrim3d::Circle {
                        depth,
                        cx,
                        cy,
                        r_px: (r_ang * px_per_angstrom_ref).clamp(2.5, 28.0),
                        rgba: col,
                        tooltip: format!(
                            "{}:{}{} {}",
                            het.chain_id, het.res_name, het.seq_id, het.atom_name
                        ),
                    });
                }
            }
        }
    }

    if let Some(ov) = restraint_overlay {
        for (ev, cyl) in ov.evaluated.iter().zip(ov.cylinders.iter()) {
            let p0 = [ev.p0[0] as f64, ev.p0[1] as f64, ev.p0[2] as f64];
            let p1 = [ev.p1[0] as f64, ev.p1[1] as f64, ev.p1[2] as f64];
            if let (Some((x0, y0, d0)), Some((x1, y1, d1))) = (
                camera.project_world_to_screen(p0, w, h),
                camera.project_world_to_screen(p1, w, h),
            ) {
                prims.push(SvgPrim3d::Line {
                    depth: 0.5 * (d0 + d1),
                    x0,
                    y0,
                    x1,
                    y1,
                    stroke_px: ((cyl.p0_rad[3] as f64) * 2.0 * px_per_angstrom_ref).clamp(1.2, 8.0),
                    rgba: ev.status.rgba(),
                    dashed: cyl.p1_flags[3] >= 2.0,
                    tooltip: ev.label.clone(),
                });
            }
        }
    }

    // Painter's order: farthest (`max depth`) first
    prims.sort_by(|a, b| b.depth().total_cmp(&a.depth()));

    let mut svg = String::with_capacity(prims.len() * 140 + 1024);
    let _ = writeln!(
        svg,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">"#,
        width.clamp(120, 8192),
        height.clamp(120, 8192),
        width.clamp(120, 8192),
        height.clamp(120, 8192)
    );
    let safe_title = escape_xml(&ensemble.title);
    let safe_track = escape_xml(track_data.active_track.label());
    let _ = writeln!(svg, "  <title>{safe_title}</title>");
    let _ = writeln!(
        svg,
        r##"  <rect width="100%" height="100%" fill="#0e1118"/>"##
    );
    let _ = writeln!(
        svg,
        r#"  <g stroke-linecap="round" stroke-linejoin="round">"#
    );

    for prim in &prims {
        match prim {
            SvgPrim3d::Line {
                x0,
                y0,
                x1,
                y1,
                stroke_px,
                rgba,
                dashed,
                tooltip,
                ..
            } => {
                let (hex, op) = rgba_to_svg_hex(*rgba);
                let dash_attr = if *dashed {
                    r#" stroke-dasharray="5,4""#
                } else {
                    ""
                };
                let safe_tip = escape_xml(tooltip);
                let _ = writeln!(
                    svg,
                    r#"    <line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}" stroke="{hex}" stroke-opacity="{op:.3}" stroke-width="{stroke_px:.2}"{dash_attr}><title>{safe_tip}</title></line>"#
                );
            }
            SvgPrim3d::Circle {
                cx,
                cy,
                r_px,
                rgba,
                tooltip,
                ..
            } => {
                let (hex, op) = rgba_to_svg_hex(*rgba);
                let safe_tip = escape_xml(tooltip);
                let _ = writeln!(
                    svg,
                    r##"    <circle cx="{cx:.2}" cy="{cy:.2}" r="{r_px:.2}" fill="{hex}" fill-opacity="{op:.3}" stroke="#18202c" stroke-width="1.0"><title>{safe_tip}</title></circle>"##
                );
            }
        }
    }

    let _ = writeln!(svg, "  </g>");
    let _ = writeln!(
        svg,
        r##"  <text x="16" y="26" fill="#dce6f5" font-family="monospace" font-size="13">{safe_title} — {safe_track}</text>"##
    );
    if !track_data.active_track.uses_semantic_palette() && h >= 120.0 {
        let bar_x = 16.0f64;
        let bar_y = (h - 32.0).max(40.0);
        let bar_w = 132.0f64;
        let bar_h = 10.0f64;
        let (min_lbl, max_lbl) = match track_data.active_track {
            QuantitativeTrack::LigandCsp => (
                "0.00".to_string(),
                format!("{:.2} ppm", track_data.effective_csp_max_ppm()),
            ),
            QuantitativeTrack::EnsembleRmsd => (
                "0.0 Å".to_string(),
                format!("{:.1} Å", track_data.rmsd_max_angstrom),
            ),
            QuantitativeTrack::ChemicalExchangeRex => (
                "0.0 s⁻¹".to_string(),
                format!("{:.1} s⁻¹", track_data.rex_max_s_inv),
            ),
            QuantitativeTrack::ChemicalShiftIndex => ("-1.0".to_string(), "+1.0".to_string()),
            _ => ("0.0".to_string(), "1.0".to_string()),
        };
        let mut stops = String::new();
        for (pct, t) in [(0, 0.0f32), (25, 0.25), (50, 0.5), (75, 0.75), (100, 1.0)] {
            let (hex, _) = rgba_to_svg_hex(track_data.colormap.sample_rgba(t, 1.0));
            let _ = write!(stops, r#"<stop offset="{pct}%" stop-color="{hex}"/>"#);
        }
        let _ = writeln!(
            svg,
            r##"  <defs><linearGradient id="ferric_cbar" x1="0%" y1="0%" x2="100%" y2="0%">{stops}</linearGradient></defs>"##
        );
        let _ = writeln!(
            svg,
            r##"  <rect x="{bar_x:.1}" y="{bar_y:.1}" width="{bar_w:.1}" height="{bar_h:.1}" fill="url(#ferric_cbar)" stroke="#3b495e" stroke-width="1"/>"##
        );
        let lbl_y = bar_y + bar_h + 13.0;
        let end_x = bar_x + bar_w;
        let _ = writeln!(
            svg,
            r##"  <text x="{bar_x:.1}" y="{lbl_y:.1}" fill="#dce6f5" font-family="monospace" font-size="11">{min_lbl}</text>"##
        );
        let _ = writeln!(
            svg,
            r##"  <text x="{end_x:.1}" y="{lbl_y:.1}" text-anchor="end" fill="#dce6f5" font-family="monospace" font-size="11">{max_lbl}</text>"##
        );
    }
    let _ = writeln!(svg, "</svg>");
    svg
}

// ============================================================================
// 11. Interactive Dockable `egui` 3D Structure Viewport Panel
// ============================================================================

/// Stateful controller for the dockable 3D Biomolecular Structure Viewport (`nmr-gui`).
pub struct Mol3dViewerPanel {
    pub ensemble: Option<StructureEnsemble3d>,
    pub camera: ArcballCamera,
    pub scene_cfg: SceneBuildConfig,
    pub track_data: QuantitativeTrackData,
    pub restraints: Vec<DistanceRestraint3d>,
    pub restraint_filter: RestraintFilterConfig,
    pub restraint_overlay: RestraintOverlayBuild,
    pub scene: Arc<Mol3dSceneBuffers>,
    pub last_picked_hit: Option<Picked3dHit>,
    pub status_banner: String,
    pub show_paste_modal: bool,
    pub paste_structure_buf: String,
    pub paste_restraints_buf: String,
    pub custom_export_path: String,
    pub last_exported_path: Option<std::path::PathBuf>,
    pub last_exported_svg: Option<String>,
    pub last_exported_png_bytes: Option<Vec<u8>>,
    pub show_mobile_options: bool,
    pub treat_bfactors_as_plddt: bool,
    pub seq_alignment_offset: i32,
    pub auto_seq_alignment_offset: bool,
    pub alignment_report: SequenceAlignmentOffsetReport,
    pub last_canvas_rect: Option<egui::Rect>,
    suppress_single_drag_until_release: bool,
    secondary_drag_accum: f32,
    next_scene_gen: u64,
    scene_dirty: bool,
    putty_only_dirty: bool,
    restraints_only_dirty: bool,
}

impl Default for Mol3dViewerPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl Mol3dViewerPanel {
    pub fn new() -> Self {
        Self {
            ensemble: None,
            camera: ArcballCamera::default(),
            scene_cfg: SceneBuildConfig::default(),
            track_data: QuantitativeTrackData::default(),
            restraints: Vec::new(),
            restraint_filter: RestraintFilterConfig::default(),
            restraint_overlay: RestraintOverlayBuild::default(),
            scene: Arc::new(Mol3dSceneBuffers::default()),
            last_picked_hit: None,
            status_banner: "Drop or load a .pdb / .cif structure to inspect in 3D.".to_string(),
            show_paste_modal: false,
            paste_structure_buf: String::new(),
            paste_restraints_buf: String::new(),
            custom_export_path: String::new(),
            last_exported_path: None,
            last_exported_svg: None,
            last_exported_png_bytes: None,
            show_mobile_options: false,
            treat_bfactors_as_plddt: false,
            seq_alignment_offset: 0,
            auto_seq_alignment_offset: true,
            alignment_report: SequenceAlignmentOffsetReport::default(),
            last_canvas_rect: None,
            suppress_single_drag_until_release: false,
            secondary_drag_accum: 0.0,
            next_scene_gen: 1,
            scene_dirty: false,
            putty_only_dirty: false,
            restraints_only_dirty: false,
        }
    }

    /// Reset camera framing around the loaded ensemble (or default origin if empty).
    pub fn reset_camera(&mut self) {
        if let Some(ens) = self.ensemble.as_ref() {
            self.camera.fit_ensemble(ens);
        } else {
            self.camera = ArcballCamera::default();
        }
    }

    /// Clear any active residue/atom selection highlight.
    pub fn clear_selection(&mut self) {
        self.last_picked_hit = None;
        self.highlight_sequence_residue(None, false);
        self.flush_pending_updates();
    }

    /// Cycle the active 3D quantitative color track through [`QuantitativeTrack::ALL`].
    pub fn cycle_color_track(&mut self) {
        let idx = QuantitativeTrack::ALL
            .iter()
            .position(|&t| t == self.track_data.active_track)
            .unwrap_or(0);
        let next = QuantitativeTrack::ALL[(idx + 1) % QuantitativeTrack::ALL.len()];
        self.track_data.active_track = next;
        self.track_data.colormap = next.default_colormap();
        if next == QuantitativeTrack::LigandCsp {
            self.track_data.putty_enabled = false;
        }
        self.putty_only_dirty = true;
    }

    /// Toggle whether `B_iso` / `tempFactor` columns are treated as `pLDDT` for the loaded
    /// structure and refresh the `plddt` track accordingly.
    pub fn set_treat_bfactors_as_plddt(&mut self, treat: bool) {
        self.treat_bfactors_as_plddt = treat;
        self.sync_plddt_from_ensemble();
        self.putty_only_dirty = true;
    }

    fn sync_plddt_from_ensemble(&mut self) {
        self.track_data.plddt.clear();
        let Some(ens) = self.ensemble.as_ref() else {
            return;
        };
        if ens
            .require_predicted_model(self.treat_bfactors_as_plddt)
            .is_err()
        {
            return;
        }
        let selected_chain = ens.models.first().and_then(|m| {
            self.scene_cfg
                .chain_filter
                .and_then(|cid| m.chains.iter().find(|c| c.chain_id == cid))
                .or_else(|| m.chains.first())
        });
        if let Some(ref plddt_vals) = ens.per_residue_plddt {
            if let Some(c0) = selected_chain {
                for (r_idx, res) in c0.residues.iter().enumerate() {
                    if let (Some(seq_k), Some(&pv)) = (res.sequence_idx, plddt_vals.get(r_idx)) {
                        if pv.is_finite() && (0.0..=100.0).contains(&pv) {
                            self.track_data.plddt.insert(seq_k, pv);
                        }
                    }
                }
            }
        } else if self.treat_bfactors_as_plddt {
            if let Some(c0) = selected_chain {
                let mut raw = Vec::with_capacity(c0.residues.len());
                let mut keys = Vec::with_capacity(c0.residues.len());
                for res in &c0.residues {
                    let b_opt = res
                        .atoms
                        .iter()
                        .find(|a| a.atom_name == "CA")
                        .map(|a| a.b_factor as f64)
                        .or_else(|| {
                            let mut sum = 0.0f64;
                            let mut cnt = 0usize;
                            for a in &res.atoms {
                                if matches!(a.atom_name.as_str(), "N" | "CA" | "C" | "O") {
                                    sum += a.b_factor as f64;
                                    cnt += 1;
                                }
                            }
                            (cnt > 0).then_some(sum / (cnt as f64))
                        });
                    if let (Some(seq_k), Some(bv)) =
                        (res.sequence_idx, b_opt.filter(|v| v.is_finite()))
                    {
                        keys.push(seq_k);
                        raw.push(bv);
                    }
                }
                let _ = normalize_plddt_vec_if_unit_scale(&mut raw);
                for (seq_k, pv) in keys.into_iter().zip(raw) {
                    self.track_data.plddt.insert(seq_k, pv);
                }
            }
        }
    }

    /// Update per-residue `AfNmrConcordance` classes (`0..L`) and mark the `< 2.0 ms` putty fast-path dirty.
    pub fn set_concordance_classes(&mut self, classes: &[ConcordanceTrackClass]) {
        self.track_data.set_concordance_slice(classes);
        if self.track_data.active_track == QuantitativeTrack::AfNmrConcordance {
            self.putty_only_dirty = true;
        }
    }

    /// Re-run NMR↔PDB residue numbering alignment (`±Δ` or auto) against the selected chain (`T28.5`).
    pub fn rebind_to_nmr_sequence(&mut self, nmr_seq: &[String], nmr_seq_ids: &[i32]) {
        let manual = (!self.auto_seq_alignment_offset).then_some(self.seq_alignment_offset);
        let chain_filter = self.scene_cfg.chain_filter;
        let report = if let Some(ens) = self.ensemble.as_mut() {
            ens.bind_to_nmr_sequence_with_options(nmr_seq, nmr_seq_ids, chain_filter, manual)
        } else {
            SequenceAlignmentOffsetReport::default()
        };
        self.alignment_report = report;
        if self.auto_seq_alignment_offset {
            self.seq_alignment_offset = report.offset;
        }
        self.sync_plddt_from_ensemble();
        self.scene_dirty = true;
        self.restraints_only_dirty = true;
    }

    /// Parse `.pdb` or `.cif`/`.mmcif` text, Kabsch-superpose conformers, fit camera, and rebuild
    /// GPU scene buffers.
    pub fn load_structure_text(
        &mut self,
        text: &str,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
    ) -> Result<(), String> {
        let mut ens = parse_structure_with_options(text, self.treat_bfactors_as_plddt)?;
        let manual = (!self.auto_seq_alignment_offset).then_some(self.seq_alignment_offset);
        let report = ens.bind_to_nmr_sequence_with_options(
            nmr_seq,
            nmr_seq_ids,
            self.scene_cfg.chain_filter,
            manual,
        );
        self.alignment_report = report;
        if self.auto_seq_alignment_offset {
            self.seq_alignment_offset = report.offset;
        }
        self.camera.fit_ensemble(&ens);
        self.status_banner = format_ensemble_status_banner(&ens);
        self.ensemble = Some(ens);
        self.sync_plddt_from_ensemble();
        self.recompute_restraints_now();
        self.rebuild_scene_now();
        Ok(())
    }

    /// Replace an already-parsed [`StructureEnsemble3d`] directly.
    pub fn set_ensemble(
        &mut self,
        mut ens: StructureEnsemble3d,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
    ) {
        let manual = (!self.auto_seq_alignment_offset).then_some(self.seq_alignment_offset);
        let report = ens.bind_to_nmr_sequence_with_options(
            nmr_seq,
            nmr_seq_ids,
            self.scene_cfg.chain_filter,
            manual,
        );
        self.alignment_report = report;
        if self.auto_seq_alignment_offset {
            self.seq_alignment_offset = report.offset;
        }
        self.camera.fit_ensemble(&ens);
        self.status_banner = format_ensemble_status_banner(&ens);
        self.ensemble = Some(ens);
        self.sync_plddt_from_ensemble();
        self.recompute_restraints_now();
        self.rebuild_scene_now();
    }

    /// Sync per-residue assignment confidence (`0`-based residue index -> `[0, 1]`) and `CSI`
    /// secondary-shift scores from the workbench solver state.
    pub fn sync_nmr_tracks(
        &mut self,
        confidence: &BTreeMap<usize, f64>,
        ref_data: Option<&Reference>,
        priors: Option<&Priors>,
    ) {
        let changed_conf = self.track_data.confidence != *confidence;
        if changed_conf {
            self.track_data.confidence.clone_from(confidence);
        }
        if let (Some(r), Some(p)) = (ref_data, priors) {
            self.track_data.populate_csi_from_reference(r, p);
        }
        if changed_conf
            && matches!(
                self.track_data.active_track,
                QuantitativeTrack::AssignmentConfidence | QuantitativeTrack::ChemicalShiftIndex
            )
        {
            self.putty_only_dirty = true;
        }
    }

    /// Highlight (and optionally focus camera onto) a residue selected from the 1D sequence ribbon
    /// or 3D NMR strip plot (`T12.2` reverse coupling).
    pub fn highlight_sequence_residue(&mut self, seq_idx: Option<usize>, recenter_camera: bool) {
        if self.scene_cfg.highlighted_seq_idx == seq_idx && !recenter_camera {
            return;
        }
        self.scene_cfg.highlighted_seq_idx = seq_idx;
        let seq_id_opt = seq_idx.and_then(|k| {
            self.ensemble
                .as_ref()
                .and_then(|e| e.primary_seq_ids.get(k).copied())
        });
        self.scene_cfg.highlighted_seq_id = seq_id_opt;
        self.restraint_filter.selected_seq_id = seq_id_opt;
        if self.restraint_filter.selected_residue_only {
            self.restraints_only_dirty = true;
        }
        if recenter_camera {
            if let (Some(k), Some(ens)) = (seq_idx, self.ensemble.as_ref()) {
                if let Some(ca) = ens
                    .models
                    .first()
                    .and_then(|m| {
                        self.scene_cfg
                            .chain_filter
                            .and_then(|cid| m.chains.iter().find(|c| c.chain_id == cid))
                            .or_else(|| m.chains.first())
                    })
                    .and_then(|c| c.residues.iter().find(|r| r.sequence_idx == Some(k)))
                    .and_then(|r| r.atom_pos("CA"))
                {
                    self.camera.focus_point(ca);
                }
            }
        }
        self.scene_dirty = true;
    }

    /// Load 3D NOE/PRE distance restraints and evaluate violations in `< 2.0 ms`.
    pub fn set_restraints(&mut self, restraints: Vec<DistanceRestraint3d>) {
        self.restraints = restraints;
        self.recompute_restraints_now();
        self.restraints_only_dirty = true;
    }

    /// Parse whitespace-delimited NOE/PRE distance restraints and update 3D violation cylinders.
    pub fn load_restraints_tsv(&mut self, text: &str) -> Result<usize, String> {
        let parsed = crate::mol3d_overlay::parse_distance_restraints_tsv(text)?;
        let count = parsed.len();
        self.set_restraints(parsed);
        self.flush_pending_updates();
        if self.restraint_overlay.unresolved_count > 0 {
            self.status_banner = format!(
                "Loaded {count} restraints ({} unresolved atom selector(s) skipped)",
                self.restraint_overlay.unresolved_count
            );
        }
        Ok(count)
    }

    fn recompute_restraints_now(&mut self) {
        if let Some(ens) = self.ensemble.as_ref() {
            self.restraint_overlay = ens
                .coord_lookup
                .evaluate_restraints(&self.restraints, &self.restraint_filter);
        } else {
            self.restraint_overlay = RestraintOverlayBuild::default();
        }
    }

    fn rebuild_scene_now(&mut self) {
        self.next_scene_gen = self.next_scene_gen.wrapping_add(1);
        if let Some(ens) = self.ensemble.as_ref() {
            let built = build_mol3d_scene(
                ens,
                &self.scene_cfg,
                &self.track_data,
                Some(&self.restraint_overlay),
                self.next_scene_gen,
            );
            self.scene = Arc::new(built);
        } else {
            self.scene = Arc::new(Mol3dSceneBuffers::default());
        }
        self.scene_dirty = false;
        self.putty_only_dirty = false;
        self.restraints_only_dirty = false;
    }

    /// Synchronously rebuild all 3D scene buffers (exposed for integration and picking tests).
    pub fn rebuild_for_test(&mut self) {
        self.rebuild_scene_now();
    }

    /// Apply any pending fast-path (`< 2 ms`) putty/colormap or restraint-cylinder updates.
    pub fn flush_pending_updates(&mut self) {
        if self.scene_dirty {
            if self.restraints_only_dirty {
                self.recompute_restraints_now();
            }
            self.rebuild_scene_now();
            return;
        }
        if self.putty_only_dirty || self.restraints_only_dirty {
            if self.restraints_only_dirty {
                self.recompute_restraints_now();
            }
            let mut updated = (*self.scene).clone();
            if self.putty_only_dirty {
                updated.update_quantitative_putty(&self.track_data);
            }
            if self.restraints_only_dirty {
                updated.set_restraint_overlay(&self.restraint_overlay);
            }
            self.next_scene_gen = updated.scene_gen.max(self.next_scene_gen + 1);
            updated.scene_gen = self.next_scene_gen;
            self.scene = Arc::new(updated);
            self.putty_only_dirty = false;
            self.restraints_only_dirty = false;
        }
    }

    /// Perform exact analytical 3D ray picking at viewport-local pixel `(local_x, local_y)` and
    /// resolve any hit into a [`Mol3dSyncAction`] (`T12.2`).
    #[allow(clippy::too_many_arguments)]
    pub fn pick_at_viewport_pixel(
        &mut self,
        local_x: f64,
        local_y: f64,
        vp_width: f64,
        vp_height: f64,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
        ref_data: Option<&Reference>,
    ) -> Option<Mol3dSyncAction> {
        let ray = self
            .camera
            .screen_to_world_ray(local_x, local_y, vp_width, vp_height);
        let hit = pick_scene_analytical(
            &ray,
            &self.scene.pick_spheres,
            &self.scene.pick_ribbons,
            &self.scene.pick_restraints,
        )?;
        self.last_picked_hit = Some(hit.clone());

        let (eff_seq, eff_ids) = if !nmr_seq.is_empty() {
            (nmr_seq, nmr_seq_ids)
        } else {
            let ens = self.ensemble.as_ref()?;
            (
                ens.primary_sequence.as_slice(),
                ens.primary_seq_ids.as_slice(),
            )
        };

        let sync = resolve_3d_pick_sync(&hit, eff_seq, eff_ids, ref_data)?;
        self.highlight_sequence_residue(Some(sync.residue_idx), false);
        self.flush_pending_updates();
        Some(sync)
    }

    /// Render the dockable 3D Biomolecular Structure Viewport (`egui` toolbar + `wgpu` canvas) and
    /// return a [`Mol3dSyncAction`] whenever the user clicks a residue/atom/restraint in 3D.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] wgpu_render_state: Option<
            &egui_wgpu::RenderState,
        >,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
        ref_data: Option<&Reference>,
    ) -> Option<Mol3dSyncAction> {
        let mut emitted_sync: Option<Mol3dSyncAction> = None;
        let is_compact_mobile = ui.ctx().content_rect().width() < 680.0;

        if is_compact_mobile {
            egui::ScrollArea::horizontal()
                .id_salt("mol3d_compact_mobile_bar")
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().interact_size.y = ui.spacing().interact_size.y.max(34.0);
                        egui::ComboBox::from_id_salt("mol3d_repr_combo_mobile")
                            .selected_text(self.scene_cfg.style.label())
                            .width(114.0)
                            .show_ui(ui, |ui| {
                                for style in RepresentationStyle::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut self.scene_cfg.style,
                                            style,
                                            style.label(),
                                        )
                                        .changed()
                                    {
                                        self.scene_dirty = true;
                                    }
                                }
                            });

                        egui::ComboBox::from_id_salt("mol3d_track_combo_mobile")
                            .selected_text(self.track_data.active_track.label())
                            .width(124.0)
                            .show_ui(ui, |ui| {
                                for trk in QuantitativeTrack::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut self.track_data.active_track,
                                            trk,
                                            trk.label(),
                                        )
                                        .changed()
                                    {
                                        self.track_data.colormap = trk.default_colormap();
                                        if trk == QuantitativeTrack::LigandCsp {
                                            self.track_data.putty_enabled = false;
                                        }
                                        self.putty_only_dirty = true;
                                    }
                                }
                            });

                        let putty_btn = egui::Button::new("Putty")
                            .selected(self.track_data.putty_enabled)
                            .min_size(egui::vec2(52.0, 34.0));
                        if ui.add(putty_btn).clicked() {
                            self.track_data.putty_enabled = !self.track_data.putty_enabled;
                            self.putty_only_dirty = true;
                        }

                        let proj_btn = match self.camera.projection {
                            ProjectionMode::Perspective => "Persp",
                            ProjectionMode::Orthographic => "Ortho",
                        };
                        if ui
                            .add(egui::Button::new(proj_btn).min_size(egui::vec2(52.0, 34.0)))
                            .clicked()
                        {
                            self.camera.projection = match self.camera.projection {
                                ProjectionMode::Perspective => ProjectionMode::Orthographic,
                                ProjectionMode::Orthographic => ProjectionMode::Perspective,
                            };
                        }

                        if ui
                            .add(egui::Button::new("Fit").min_size(egui::vec2(44.0, 34.0)))
                            .clicked()
                        {
                            if let Some(ens) = self.ensemble.as_ref() {
                                self.camera.fit_ensemble(ens);
                            }
                        }

                        let more_btn = egui::Button::new("Opts")
                            .selected(self.show_mobile_options)
                            .min_size(egui::vec2(42.0, 34.0));
                        if ui.add(more_btn).clicked() {
                            self.show_mobile_options = !self.show_mobile_options;
                        }
                    });
                });
        }

        // Primary compact header strip (`<= 6` visible controls); secondary toggles/exports live
        // inside a collapsed "Advanced" CollapsingHeader so narrow widths never clip or overflow.
        if !is_compact_mobile || self.show_mobile_options {
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("mol3d_repr_combo")
                    .selected_text(self.scene_cfg.style.label())
                    .width(138.0)
                    .show_ui(ui, |ui| {
                        for style in RepresentationStyle::ALL {
                            if ui
                                .selectable_value(&mut self.scene_cfg.style, style, style.label())
                                .changed()
                            {
                                self.scene_dirty = true;
                            }
                        }
                    });

                egui::ComboBox::from_id_salt("mol3d_track_combo")
                    .selected_text(self.track_data.active_track.label())
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        for trk in QuantitativeTrack::ALL {
                            if ui
                                .selectable_value(
                                    &mut self.track_data.active_track,
                                    trk,
                                    trk.label(),
                                )
                                .changed()
                            {
                                self.track_data.colormap = trk.default_colormap();
                                if trk == QuantitativeTrack::LigandCsp {
                                    self.track_data.putty_enabled = false;
                                }
                                self.putty_only_dirty = true;
                            }
                        }
                    });

                if ui
                    .checkbox(&mut self.track_data.putty_enabled, "Putty")
                    .on_hover_text("Scale ribbon tube radius by the active quantitative NMR track")
                    .changed()
                {
                    self.putty_only_dirty = true;
                }

                if ui
                    .button("Fit")
                    .on_hover_text("Reset view & Z-slab around loaded structure")
                    .clicked()
                {
                    self.reset_camera();
                }
            });

            egui::CollapsingHeader::new("Advanced")
                .id_salt("mol3d_advanced_controls")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let proj_btn = match self.camera.projection {
                            ProjectionMode::Perspective => "Persp",
                            ProjectionMode::Orthographic => "Ortho",
                        };
                        if ui
                            .button(proj_btn)
                            .on_hover_text("Toggle Perspective / Orthographic camera projection")
                            .clicked()
                        {
                            self.camera.projection = match self.camera.projection {
                                ProjectionMode::Perspective => ProjectionMode::Orthographic,
                                ProjectionMode::Orthographic => ProjectionMode::Perspective,
                            };
                        }
                        if ui
                            .button("Paste PDB/CIF")
                            .on_hover_text("Paste .pdb / .cif coordinates or NOE/PRE restraints")
                            .clicked()
                        {
                            self.show_paste_modal = !self.show_paste_modal;
                        }
                        let mut treat_bfac = self.treat_bfactors_as_plddt;
                        if ui
                            .checkbox(&mut treat_bfac, "Treat B-factors as pLDDT")
                            .on_hover_text(
                                "Explicitly opt in to reading B_iso/tempFactor columns as pLDDT on experimental or unknown coordinate files",
                            )
                            .changed()
                        {
                            self.set_treat_bfactors_as_plddt(treat_bfac);
                        }

                        if !self.track_data.active_track.uses_semantic_palette() {
                            egui::ComboBox::from_id_salt("mol3d_cmap_combo")
                                .selected_text(self.track_data.colormap.label())
                                .width(112.0)
                                .show_ui(ui, |ui| {
                                    for cm in ColormapKind::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.track_data.colormap,
                                                cm,
                                                cm.label(),
                                            )
                                            .changed()
                                        {
                                            self.putty_only_dirty = true;
                                        }
                                    }
                                });
                        }

                        if self.ensemble.as_ref().is_some_and(|e| e.models.len() > 1) {
                            if ui
                                .checkbox(&mut self.scene_cfg.show_all_ensemble_models, "Bundle")
                                .changed()
                            {
                                self.scene_dirty = true;
                            }
                            if self.scene_cfg.show_all_ensemble_models
                                && ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.scene_cfg.ensemble_bundle_opacity,
                                            0.08..=0.85,
                                        )
                                        .text("Alpha"),
                                    )
                                    .changed()
                            {
                                self.scene_dirty = true;
                            }
                        }

                        ui.label("Slab:");
                        let mut near_f = self.camera.slab_near_offset as f32;
                        let mut far_f = self.camera.slab_far_offset as f32;
                        if ui
                            .add(egui::DragValue::new(&mut near_f).speed(0.5).prefix("N "))
                            .changed()
                        {
                            self.camera.slab_near_offset =
                                (near_f as f64).min(self.camera.slab_far_offset - 1.0);
                        }
                        if ui
                            .add(egui::DragValue::new(&mut far_f).speed(0.5).prefix("F "))
                            .changed()
                        {
                            self.camera.slab_far_offset =
                                (far_f as f64).max(self.camera.slab_near_offset + 1.0);
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        let avail_chains: Vec<char> = self
                            .ensemble
                            .as_ref()
                            .and_then(|e| e.models.first())
                            .map(|m| m.chains.iter().map(|c| c.chain_id).collect())
                            .unwrap_or_default();
                        if !avail_chains.is_empty() {
                            let chain_label = self
                                .scene_cfg
                                .chain_filter
                                .map(|c| format!("Chain {c}"))
                                .unwrap_or_else(|| "All Chains".to_string());
                            let prev_chain = self.scene_cfg.chain_filter;
                            egui::ComboBox::from_id_salt("mol3d_chain_filter_combo")
                                .selected_text(chain_label)
                                .width(102.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.scene_cfg.chain_filter,
                                        None,
                                        "All Chains",
                                    );
                                    for cid in &avail_chains {
                                        ui.selectable_value(
                                            &mut self.scene_cfg.chain_filter,
                                            Some(*cid),
                                            format!("Chain {cid}"),
                                        );
                                    }
                                });
                            if self.scene_cfg.chain_filter != prev_chain {
                                self.rebind_to_nmr_sequence(nmr_seq, nmr_seq_ids);
                            }
                        }

                        ui.label("Seq Offset ±Δ:");
                        let mut offset_val = self.seq_alignment_offset;
                        if ui
                            .add(
                                egui::DragValue::new(&mut offset_val)
                                    .range(-2000..=2000)
                                    .speed(1.0)
                                    .prefix("Δ "),
                            )
                            .on_hover_text(
                                "PDB residue numbering offset relative to BMRB/CSP sequence (pdb_seq_id = nmr_seq_id + Δ)",
                            )
                            .changed()
                        {
                            self.auto_seq_alignment_offset = false;
                            self.seq_alignment_offset = offset_val;
                            self.rebind_to_nmr_sequence(nmr_seq, nmr_seq_ids);
                        }
                        if ui
                            .add(
                                egui::Button::new("Auto Δ")
                                    .selected(self.auto_seq_alignment_offset),
                            )
                            .on_hover_text(
                                "Automatically estimate sequence alignment offset between NMR sequence and selected PDB chain",
                            )
                            .clicked()
                        {
                            self.auto_seq_alignment_offset = true;
                            self.rebind_to_nmr_sequence(nmr_seq, nmr_seq_ids);
                        }
                        if self.alignment_report.overlapping_positions > 0 {
                            ui.small(format!(
                                "{}/{} ({:.0}% id)",
                                self.alignment_report.matched_residues,
                                self.alignment_report.overlapping_positions,
                                self.alignment_report.identity_fraction * 100.0
                            ));
                        }

                        if self.track_data.active_track == QuantitativeTrack::LigandCsp {
                            let mut cap_enabled = self.track_data.csp_cap_ppm.is_some();
                            if ui
                                .checkbox(&mut cap_enabled, "Fixed Cap")
                                .on_hover_text(
                                    "Fix the Ligand CSP colorbar ceiling in ppm instead of auto-scaling to the dataset max",
                                )
                                .changed()
                            {
                                self.track_data.csp_cap_ppm = if cap_enabled {
                                    Some(self.track_data.effective_csp_max_ppm() as f32)
                                } else {
                                    None
                                };
                                self.putty_only_dirty = true;
                            }
                            if let Some(cap) = self.track_data.csp_cap_ppm.as_mut() {
                                if ui
                                    .add(
                                        egui::DragValue::new(cap)
                                            .range(0.02f32..=2.5f32)
                                            .speed(0.01)
                                            .fixed_decimals(2)
                                            .suffix(" ppm"),
                                    )
                                    .changed()
                                {
                                    self.putty_only_dirty = true;
                                }
                            }
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        #[cfg(not(target_arch = "wasm32"))]
                        if ui
                            .button("PNG")
                            .on_hover_text(
                                "Export high-DPI offscreen 4x MSAA PNG snapshot (atomic CSPRNG temp file or custom save path)",
                            )
                            .clicked()
                        {
                            if let Some(rs) = wgpu_render_state {
                                let mut renderer = rs.renderer.write();
                                if let Some(res) = renderer
                                    .callback_resources
                                    .get_mut::<Mol3dPipelineResource>()
                                {
                                    self.flush_pending_updates();
                                    let uni = self.camera.to_gpu_uniforms(1600.0, 1200.0, DEFAULT_BG_RGBA);
                                    match res.export_offscreen_png(
                                        &rs.device,
                                        &rs.queue,
                                        1600,
                                        1200,
                                        &uni,
                                        &self.scene,
                                    ) {
                                        Ok(png) => {
                                            let user_target = {
                                                let t = self.custom_export_path.trim();
                                                (!t.is_empty()).then(|| std::path::PathBuf::from(t))
                                            };
                                            match save_mol3d_snapshot(
                                                user_target.as_deref(),
                                                &png,
                                                "png",
                                                "PNG",
                                            ) {
                                                Ok(out_path) => {
                                                    self.status_banner = format!(
                                                        "Exported 1600x1200 PNG ({})",
                                                        out_path.display()
                                                    );
                                                    self.last_exported_path = Some(out_path);
                                                    self.last_exported_png_bytes = Some(png);
                                                }
                                                Err(err) => {
                                                    self.status_banner = err;
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            self.status_banner = format!("PNG export failed: {err}");
                                        }
                                    }
                                } else {
                                    self.status_banner =
                                        "PNG export failed: 3D GPU pipeline unavailable".to_string();
                                }
                            } else {
                                self.status_banner =
                                    "PNG export failed: WebGPU render state unavailable".to_string();
                            }
                        }

                        if ui
                            .button("SVG")
                            .on_hover_text(
                                "Export deterministic XML-escaped vector SVG (atomic CSPRNG temp file or custom save path)",
                            )
                            .clicked()
                        {
                            if let Some(ens) = self.ensemble.as_ref() {
                                let svg = export_structure_svg(
                                    ens,
                                    &self.camera,
                                    &self.scene_cfg,
                                    &self.track_data,
                                    Some(&self.restraint_overlay),
                                    1200,
                                    900,
                                );
                                #[cfg(not(target_arch = "wasm32"))]
                                {
                                    let user_target = {
                                        let t = self.custom_export_path.trim();
                                        (!t.is_empty()).then(|| std::path::PathBuf::from(t))
                                    };
                                    match save_mol3d_snapshot(
                                        user_target.as_deref(),
                                        svg.as_bytes(),
                                        "svg",
                                        "SVG",
                                    ) {
                                        Ok(out_path) => {
                                            ui.ctx().copy_text(svg.clone());
                                            self.status_banner = format!(
                                                "Exported vector SVG ({}, copied to clipboard).",
                                                out_path.display()
                                            );
                                            self.last_exported_path = Some(out_path);
                                            self.last_exported_svg = Some(svg);
                                        }
                                        Err(err) => {
                                            self.status_banner = err;
                                        }
                                    }
                                }
                                #[cfg(target_arch = "wasm32")]
                                {
                                    ui.ctx().copy_text(svg.clone());
                                    self.last_exported_svg = Some(svg);
                                    self.status_banner =
                                        "Exported vector SVG (copied to clipboard).".to_string();
                                }
                            }
                        }

                        #[cfg(not(target_arch = "wasm32"))]
                        ui.add(
                            egui::TextEdit::singleline(&mut self.custom_export_path)
                                .desired_width(135.0)
                                .hint_text("Save path (opt.)"),
                        )
                        .on_hover_text(
                            "Optional save file or folder path for PNG/SVG export; leave blank for an unpredictable 0600 CSPRNG temp file",
                        );
                    });

                    if !self.restraints.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .checkbox(&mut self.restraint_filter.enabled, "NOE/PRE")
                                .changed()
                            {
                                self.restraints_only_dirty = true;
                            }
                            let sat_lbl =
                                format!("Sat ({})", self.restraint_overlay.satisfied_count);
                            let min_lbl = format!(
                                "<0.5Å ({})",
                                self.restraint_overlay.minor_violation_count
                            );
                            let maj_lbl = format!(
                                "≥0.5Å ({})",
                                self.restraint_overlay.major_violation_count
                            );
                            if ui
                                .checkbox(&mut self.restraint_filter.show_satisfied, sat_lbl)
                                .changed()
                                || ui
                                    .checkbox(&mut self.restraint_filter.show_minor, min_lbl)
                                    .changed()
                                || ui
                                    .checkbox(&mut self.restraint_filter.show_major, maj_lbl)
                                    .changed()
                                || ui
                                    .checkbox(
                                        &mut self.restraint_filter.selected_residue_only,
                                        "Sel Only",
                                    )
                                    .changed()
                            {
                                self.restraints_only_dirty = true;
                            }
                            if self.restraint_overlay.unresolved_count > 0 {
                                ui.small(format!(
                                    "RMS {:.2} Å | Max {:.2} Å | Unresolved: {}",
                                    self.restraint_overlay.rms_violation_angstrom,
                                    self.restraint_overlay.max_violation_angstrom,
                                    self.restraint_overlay.unresolved_count
                                ));
                            } else {
                                ui.small(format!(
                                    "RMS {:.2} Å | Max {:.2} Å",
                                    self.restraint_overlay.rms_violation_angstrom,
                                    self.restraint_overlay.max_violation_angstrom
                                ));
                            }
                        });
                    }
                });
        }

        if self.show_paste_modal {
            ui.group(|ui| {
                ui.label("Paste .pdb or .cif/.mmcif coordinates:");
                ui.add(
                    egui::TextEdit::multiline(&mut self.paste_structure_buf)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    if ui.button("Load Coordinates").clicked() {
                        let raw = self.paste_structure_buf.clone();
                        match self.load_structure_text(&raw, nmr_seq, nmr_seq_ids) {
                            Ok(()) => self.show_paste_modal = false,
                            Err(e) => self.status_banner = format!("Structure load error: {e}"),
                        }
                    }
                    if ui.button("Close").clicked() {
                        self.show_paste_modal = false;
                    }
                });
                ui.label("Or paste NOE/PRE restraints (seq1 atom1 seq2 atom2 upper_A):");
                ui.add(
                    egui::TextEdit::multiline(&mut self.paste_restraints_buf)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY),
                );
                if ui.button("Load Restraints").clicked() {
                    let raw = self.paste_restraints_buf.clone();
                    match self.load_restraints_tsv(&raw) {
                        Ok(n) => {
                            self.status_banner = format!("Loaded {n} 3D NOE/PRE restraints.");
                            self.show_paste_modal = false;
                        }
                        Err(e) => self.status_banner = format!("Restraint parse error: {e}"),
                    }
                }
            });
        }

        self.flush_pending_updates();

        // Allocate remaining panel region to the interactive 3D wgpu canvas
        let avail = ui.available_size();
        let canvas_size = egui::vec2(avail.x.max(120.0), (avail.y - 20.0).max(160.0));
        let (rect, response) = ui.allocate_exact_size(canvas_size, egui::Sense::click_and_drag());
        self.last_canvas_rect = Some(rect);

        if !ui.input(|i| i.pointer.any_down()) {
            self.suppress_single_drag_until_release = false;
        }
        if response.secondary_clicked() {
            self.secondary_drag_accum = 0.0;
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            self.secondary_drag_accum += response.drag_delta().length();
        }
        if response.double_clicked() {
            self.reset_camera();
        }
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.clear_selection();
        }
        response.context_menu(|ui| {
            if self.secondary_drag_accum >= 5.0 {
                ui.close();
                return;
            }
            ui.set_min_width(196.0);
            if ui.button("Reset Camera").clicked() {
                self.reset_camera();
                ui.close();
            }
            if ui.button("Cycle Color Track").clicked() {
                self.cycle_color_track();
                ui.close();
            }
            if ui.button("Toggle Putty Radius").clicked() {
                self.track_data.putty_enabled = !self.track_data.putty_enabled;
                self.putty_only_dirty = true;
                ui.close();
            }
            if ui.button("Clear Selection").clicked() {
                self.clear_selection();
                ui.close();
            }
            ui.separator();
            let mut treat_bfac = self.treat_bfactors_as_plddt;
            if ui
                .checkbox(&mut treat_bfac, "Treat B-factors as pLDDT")
                .changed()
            {
                self.set_treat_bfactors_as_plddt(treat_bfac);
            }
        });

        // Two-finger multi-touch pinch-to-zoom & translation pan (isolated from 1-finger orbit)
        let multi_touch_active = if let Some(mt) = ui.ctx().input(|i| i.multi_touch()) {
            if mt.num_touches >= 2
                && (rect.contains(mt.start_pos)
                    || rect.contains(mt.center_pos)
                    || response.hovered()
                    || response.is_pointer_button_down_on())
            {
                self.suppress_single_drag_until_release = true;
                self.camera.apply_multi_touch(
                    mt.zoom_delta,
                    [mt.translation_delta.x, mt.translation_delta.y],
                    rect.height() as f64,
                );
                true
            } else {
                false
            }
        } else {
            false
        };

        // Arcball rotation (primary drag), XY pan (secondary / Shift+drag), scroll zoom
        if !multi_touch_active && !self.suppress_single_drag_until_release {
            if response.dragged_by(egui::PointerButton::Primary) {
                let delta = response.drag_delta();
                let shift = ui.input(|i| i.modifiers.shift);
                if shift {
                    self.camera
                        .drag_pan(delta.x as f64, delta.y as f64, rect.height() as f64);
                } else if let Some(pos) = response.interact_pointer_pos() {
                    let prev = pos - delta;
                    let to_ndc = |p: egui::Pos2| -> [f64; 2] {
                        [
                            (2.0 * ((p.x - rect.left()) / rect.width().max(1.0)) - 1.0) as f64,
                            (1.0 - 2.0 * ((p.y - rect.top()) / rect.height().max(1.0))) as f64,
                        ]
                    };
                    self.camera.drag_arcball(to_ndc(prev), to_ndc(pos));
                }
            } else if response.dragged_by(egui::PointerButton::Secondary)
                || response.dragged_by(egui::PointerButton::Middle)
            {
                let delta = response.drag_delta();
                self.camera
                    .drag_pan(delta.x as f64, delta.y as f64, rect.height() as f64);
            }
        }

        if response.hovered() && !multi_touch_active {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let factor = (-0.0025 * (scroll_y as f64)).exp();
                self.camera.zoom_by(factor);
            }
        }

        // Analytical 3D Ray Picking on click -> Sequence Ribbon + 2D Covalent Graph + SyncCrosshair
        if response.clicked() && !multi_touch_active && !self.suppress_single_drag_until_release {
            if let Some(click_pos) = response.interact_pointer_pos() {
                let lx = (click_pos.x - rect.left()) as f64;
                let ly = (click_pos.y - rect.top()) as f64;
                if let Some(sync) = self.pick_at_viewport_pixel(
                    lx,
                    ly,
                    rect.width() as f64,
                    rect.height() as f64,
                    nmr_seq,
                    nmr_seq_ids,
                    ref_data,
                ) {
                    self.status_banner = format!(
                        "Picked {}{} : {} (synced 2D HSQC / 3D strips & covalent graph)",
                        sync.residue_name, sync.seq_id, sync.clicked_atom
                    );
                    emitted_sync = Some(sync);
                }
            }
        }

        let has_mol3d_gpu = wgpu_render_state.is_none_or(|rs| {
            rs.renderer
                .read()
                .callback_resources
                .contains::<Mol3dPipelineResource>()
        });
        if has_mol3d_gpu {
            let ppp = ui.ctx().pixels_per_point().max(1.0);
            let vp_w = ((rect.width() * ppp).round() as u32).clamp(2, 4096);
            let vp_h = ((rect.height() * ppp).round() as u32).clamp(2, 4096);
            let uniforms = self
                .camera
                .to_gpu_uniforms(vp_w as f32, vp_h as f32, DEFAULT_BG_RGBA);

            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                Mol3dPaintCallback {
                    width_px: vp_w,
                    height_px: vp_h,
                    uniforms,
                    scene: Arc::clone(&self.scene),
                },
            ));
        } else {
            let p = ui.painter().with_clip_rect(rect);
            p.rect_filled(rect, 4.0, egui::Color32::from_rgb(15, 20, 30));
            let card_w = (rect.width() - 32.0).clamp(220.0, 520.0);
            let card = egui::Rect::from_center_size(rect.center(), egui::vec2(card_w, 96.0));
            p.rect(
                card,
                6.0,
                egui::Color32::from_rgb(24, 32, 46),
                egui::Stroke::new(1.0, egui::Color32::from_rgb(245, 158, 11)),
                egui::StrokeKind::Inside,
            );
            p.text(
                egui::pos2(card.center().x, card.top() + 26.0),
                egui::Align2::CENTER_CENTER,
                if cfg!(target_arch = "wasm32") {
                    "3D WebGPU Ribbon Viewer Unavailable in WebGL2 Mode"
                } else {
                    "3D Ribbon Viewer Unavailable in GL Compatibility Mode"
                },
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(252, 211, 77),
            );
            p.text(
                egui::pos2(card.center().x, card.top() + 54.0),
                egui::Align2::CENTER_CENTER,
                "Use PAE & Co-Fold, 1D Processing, Small Molecule, Dynamics, or Metabolomics.",
                egui::FontId::proportional(11.5),
                egui::Color32::from_rgb(203, 213, 225),
            );
            p.text(
                egui::pos2(card.center().x, card.top() + 74.0),
                egui::Align2::CENTER_CENTER,
                "For hardware 3D ribbons, enable WebGPU or run native ferric-gui.",
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(148, 163, 184),
            );
        }

        ui.painter().rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(42, 54, 72)),
            egui::StrokeKind::Inside,
        );

        if !self.track_data.active_track.uses_semantic_palette()
            && rect.width() >= 220.0
            && rect.height() >= 150.0
        {
            let bar_w = 132.0f32;
            let bar_h = 10.0f32;
            let pad_x = 12.0f32;
            let bar_x = rect.min.x + pad_x;
            let bar_y = rect.max.y - 36.0;
            let box_rect = egui::Rect::from_min_max(
                egui::pos2(bar_x - 7.0, bar_y - 6.0),
                egui::pos2(bar_x + bar_w + 7.0, bar_y + bar_h + 22.0),
            );
            let painter = ui.painter().with_clip_rect(rect);
            painter.rect_filled(
                box_rect,
                4.0,
                egui::Color32::from_rgba_unmultiplied(15, 22, 34, 212),
            );
            let steps = 24usize;
            for i in 0..steps {
                let t = (i as f32 + 0.5) / (steps as f32);
                let [r, g, b, _] = self.track_data.colormap.sample_rgba(t, 1.0);
                let seg = egui::Rect::from_min_max(
                    egui::pos2(bar_x + bar_w * (i as f32 / steps as f32), bar_y),
                    egui::pos2(
                        bar_x + bar_w * ((i + 1) as f32 / steps as f32),
                        bar_y + bar_h,
                    ),
                );
                painter.rect_filled(
                    seg,
                    0.0,
                    egui::Color32::from_rgb(
                        (r.clamp(0.0, 1.0) * 255.0) as u8,
                        (g.clamp(0.0, 1.0) * 255.0) as u8,
                        (b.clamp(0.0, 1.0) * 255.0) as u8,
                    ),
                );
            }
            let (min_lbl, max_lbl) = match self.track_data.active_track {
                QuantitativeTrack::LigandCsp => (
                    "0.00".to_string(),
                    format!("{:.2} ppm", self.track_data.effective_csp_max_ppm()),
                ),
                QuantitativeTrack::EnsembleRmsd => (
                    "0.0 Å".to_string(),
                    format!("{:.1} Å", self.track_data.rmsd_max_angstrom),
                ),
                QuantitativeTrack::ChemicalExchangeRex => (
                    "0.0 s⁻¹".to_string(),
                    format!("{:.1} s⁻¹", self.track_data.rex_max_s_inv),
                ),
                QuantitativeTrack::ChemicalShiftIndex => ("-1.0".to_string(), "+1.0".to_string()),
                _ => ("0.0".to_string(), "1.0".to_string()),
            };
            let font = egui::FontId::proportional(11.0);
            let col = egui::Color32::from_rgb(226, 234, 246);
            painter.text(
                egui::pos2(bar_x, bar_y + bar_h + 3.0),
                egui::Align2::LEFT_TOP,
                min_lbl,
                font.clone(),
                col,
            );
            painter.text(
                egui::pos2(bar_x + bar_w, bar_y + bar_h + 3.0),
                egui::Align2::RIGHT_TOP,
                max_lbl,
                font,
                col,
            );
        }

        if is_compact_mobile {
            egui::ScrollArea::horizontal()
                .id_salt("mol3d_mobile_status_scroll")
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                .max_height(18.0)
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(&self.status_banner).small()).extend(),
                    );
                });
        } else {
            ui.small(&self.status_banner);
        }
        emitted_sync
    }

    /// Alias for [`Self::ui`] matching standard panel `show(...)` conventions.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        wgpu_render_state: Option<&egui_wgpu::RenderState>,
        nmr_seq: &[String],
        nmr_seq_ids: &[i32],
        ref_data: Option<&Reference>,
    ) -> Option<Mol3dSyncAction> {
        self.ui(ui, wgpu_render_state, nmr_seq, nmr_seq_ids, ref_data)
    }
}

/// Format the viewport status banner summarizing conformer count, residue/atom totals, and
/// `Option<f64>` ensemble `CA` RMSD (`None` for single conformers or `< 3` `CA` guide atoms).
pub fn format_ensemble_status_banner(ens: &StructureEnsemble3d) -> String {
    let rmsd_suffix = match ens.mean_ensemble_ca_rmsd_opt {
        Some(rmsd) => format!("(mean CA RMSD {rmsd:.2} Å)"),
        None if ens.models.len() <= 1 => "(single conformer)".to_string(),
        None => "(CA RMSD n/a: <3 CAs)".to_string(),
    };
    format!(
        "{} — {} conformer(s), {} residues, {} atoms {rmsd_suffix}",
        ens.title,
        ens.models.len(),
        ens.residue_count_model0(),
        ens.total_atom_count()
    )
}

#[cfg(unix)]
fn fill_mol3d_csprng_bytes(raw: &mut [u8; 8]) -> bool {
    use std::io::Read as _;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        if f.read_exact(raw).is_ok() && raw.iter().any(|&b| b != 0) {
            return true;
        }
    }
    false
}

#[cfg(windows)]
fn fill_mol3d_csprng_bytes(raw: &mut [u8; 8]) -> bool {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    #[link(name = "bcrypt")]
    #[allow(non_snake_case)]
    extern "system" {
        fn BCryptGenRandom(
            hAlgorithm: *mut core::ffi::c_void,
            pbBuffer: *mut u8,
            cbBuffer: u32,
            dwFlags: u32,
        ) -> i32;
    }
    // SAFETY: `pbBuffer` points to a valid mutable 8-byte stack buffer (`cbBuffer = 8`),
    // `hAlgorithm` is NULL with `BCRYPT_USE_SYSTEM_PREFERRED_RNG` (`0x0000_0002`) per Windows CNG,
    // and both `status == 0` (`STATUS_SUCCESS`) and non-zero output bytes are checked before use.
    let status = unsafe {
        BCryptGenRandom(
            core::ptr::null_mut(),
            raw.as_mut_ptr(),
            raw.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    status == 0 && raw.iter().any(|&b| b != 0)
}

#[cfg(not(any(unix, windows)))]
fn fill_mol3d_csprng_bytes(_raw: &mut [u8; 8]) -> bool {
    false
}

/// Generate a 64-bit (`16`-lowercase-hex-character) unpredictable suffix from the OS CSPRNG
/// (`/dev/urandom` on Unix, `BCryptGenRandom` on Windows; fails closed on unsupported targets).
pub fn generate_mol3d_snapshot_hex16() -> Result<String, String> {
    let mut raw = [0u8; 8];
    if !fill_mol3d_csprng_bytes(&mut raw) {
        return Err("OS CSPRNG unavailable for 3D snapshot temporary file creation".to_string());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for b in raw {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    Ok(out)
}

fn validate_snapshot_path_str(path: &std::path::Path, format_label: &str) -> Result<(), String> {
    let s = path.as_os_str();
    if s.is_empty() {
        return Err(format!("{format_label} export path must not be empty"));
    }
    if path.to_string_lossy().contains('\0') {
        return Err(format!(
            "{format_label} export path contains forbidden null byte"
        ));
    }
    Ok(())
}

fn validate_snapshot_extension(ext: &str, format_label: &str) -> Result<String, String> {
    let trimmed = ext.trim().trim_start_matches('.');
    if trimmed.is_empty()
        || trimmed.len() > 16
        || !trimmed.chars().all(|c| c.is_ascii_alphanumeric())
    {
        return Err(format!(
            "{format_label} export extension '{ext}' must be 1..=16 ASCII alphanumeric characters"
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Atomically create and write a brand-new 3D snapshot file at `path` using `create_new(true)`
/// (`O_CREAT | O_EXCL` + mode `0600` on Unix, `CREATE_NEW` on Windows).
///
/// Refuses pre-existing regular files, directories, live symlinks, and dangling symlinks without
/// following symlinks or truncating existing targets.
pub fn write_mol3d_exclusive_new_file(
    path: &std::path::Path,
    bytes: &[u8],
    format_label: &str,
) -> Result<(), String> {
    use std::io::Write as _;
    validate_snapshot_path_str(path, format_label)?;

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }

    let mut file = opts.open(path).map_err(|err| {
        format!(
            "{format_label} export failed creating '{}': {err}",
            path.display()
        )
    })?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|err| {
            format!(
                "{format_label} export failed writing '{}': {err}",
                path.display()
            )
        })
}

/// Atomically write 3D snapshot bytes (`PNG` or `SVG`) into an OS-CSPRNG-suffixed file
/// (`ferric_structure_3d_{hex16}.{ext}`) inside `dir` using `create_new(true)` (`0600` on Unix).
pub fn write_mol3d_temp_snapshot_in_dir(
    dir: &std::path::Path,
    bytes: &[u8],
    ext: &str,
    format_label: &str,
) -> Result<std::path::PathBuf, String> {
    use std::io::Write as _;
    validate_snapshot_path_str(dir, format_label)?;
    let ext_clean = validate_snapshot_extension(ext, format_label)?;

    for _attempt in 0..8 {
        let hex16 = generate_mol3d_snapshot_hex16()?;
        let candidate = dir.join(format!("ferric_structure_3d_{hex16}.{ext_clean}"));

        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }

        match opts.open(&candidate) {
            Ok(mut file) => {
                file.write_all(bytes)
                    .and_then(|()| file.flush())
                    .map_err(|err| {
                        format!(
                            "{format_label} export failed writing '{}': {err}",
                            candidate.display()
                        )
                    })?;
                return Ok(candidate);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "{format_label} export failed creating '{}': {err}",
                    candidate.display()
                ));
            }
        }
    }

    Err(format!(
        "{format_label} export exhausted CSPRNG collision retries in '{}'",
        dir.display()
    ))
}

/// Atomically write 3D snapshot bytes (`PNG` or `SVG`) to an unpredictable OS-CSPRNG-suffixed
/// temporary file (`std::env::temp_dir().join("ferric_structure_3d_{hex16}.{ext}")`) with
/// `create_new(true)` (`O_CREAT | O_EXCL`, mode `0600` on Unix).
pub fn write_mol3d_temp_snapshot(
    bytes: &[u8],
    ext: &str,
    format_label: &str,
) -> Result<std::path::PathBuf, String> {
    write_mol3d_temp_snapshot_in_dir(&std::env::temp_dir(), bytes, ext, format_label)
}

/// Write exported 3D snapshot bytes (`PNG` or `SVG`) to an explicit user-selected `path`,
/// refusing symlinks/non-regular targets, using `create_new(true)` (`0600` on Unix) when `path`
/// does not yet exist, and propagating filesystem I/O errors instead of silently reporting success.
pub fn write_mol3d_export_file(
    path: &std::path::Path,
    bytes: &[u8],
    format_label: &str,
) -> Result<(), String> {
    use std::io::Write as _;
    validate_snapshot_path_str(path, format_label)?;

    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "{format_label} export refused symlink target '{}'",
                    path.display()
                ));
            }
            if !meta.file_type().is_file() {
                return Err(format!(
                    "{format_label} export failed writing '{}': target is not a regular file",
                    path.display()
                ));
            }
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                // O_NOFOLLOW ensures symlink swap between symlink_metadata() and open() is refused
                #[cfg(target_os = "macos")]
                opts.custom_flags(0x0100);
                #[cfg(target_os = "linux")]
                opts.custom_flags(0x20000);
            }
            let mut file = opts.open(path).map_err(|err| {
                format!(
                    "{format_label} export failed writing '{}': {err}",
                    path.display()
                )
            })?;
            file.write_all(bytes)
                .and_then(|()| file.flush())
                .map_err(|err| {
                    format!(
                        "{format_label} export failed writing '{}': {err}",
                        path.display()
                    )
                })
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            write_mol3d_exclusive_new_file(path, bytes, format_label).map_err(|create_err| {
                create_err.replacen("export failed creating", "export failed writing", 1)
            })
        }
        Err(err) => Err(format!(
            "{format_label} export failed writing '{}': {err}",
            path.display()
        )),
    }
}

/// Save a 3D snapshot either to an explicit `user_selected_path` (if `Some`, supporting both a
/// file path and an existing directory) or to an atomic `create_new(true)` OS-CSPRNG-suffixed
/// temporary file (`ferric_structure_3d_{hex16}.{ext}`).
pub fn save_mol3d_snapshot(
    user_selected_path: Option<&std::path::Path>,
    bytes: &[u8],
    ext: &str,
    format_label: &str,
) -> Result<std::path::PathBuf, String> {
    let ext_clean = validate_snapshot_extension(ext, format_label)?;
    match user_selected_path {
        None => write_mol3d_temp_snapshot(bytes, &ext_clean, format_label),
        Some(raw_path) => {
            validate_snapshot_path_str(raw_path, format_label)?;
            if let Ok(meta) = std::fs::symlink_metadata(raw_path) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "{format_label} export refused symlink target '{}'",
                        raw_path.display()
                    ));
                }
                if meta.is_dir() {
                    return write_mol3d_temp_snapshot_in_dir(
                        raw_path,
                        bytes,
                        &ext_clean,
                        format_label,
                    );
                }
            }
            let dest = if raw_path.extension().is_none() {
                raw_path.with_extension(&ext_clean)
            } else {
                raw_path.to_path_buf()
            };
            write_mol3d_export_file(&dest, bytes, format_label)?;
            Ok(dest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p2_truncated_mmcif_rows_rejected_cleanly() {
        let truncated_trailing = "\
data_trunc
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N ALA 1 0.000 0.000 0.000
ATOM 2 CA ALA 1 1.458 0.000
";
        let err1 = parse_mmcif_ensemble(truncated_trailing)
            .expect_err("truncated trailing _atom_site row must error");
        assert!(
            err1.contains("Truncated mmCIF _atom_site row 2"),
            "got: {err1}"
        );

        let truncated_before_next_loop = "\
data_trunc_mid
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N ALA 1 0.000 0.000 0.000
ATOM 2 CA ALA 1 1.458
loop_
_audit_author.name
'Author'
";
        let err2 = parse_mmcif_ensemble(truncated_before_next_loop)
            .expect_err("mid-row truncated _atom_site before next loop_ must error");
        assert!(
            err2.contains("Truncated mmCIF _atom_site row 2"),
            "got: {err2}"
        );
    }

    #[test]
    fn p2_fewer_than_three_ca_ensemble_rmsd_is_none() {
        let dipeptide_two_models = "\
MODEL        1
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  N   GLY A   2       2.900   1.200   0.000  1.00 10.00           N
ATOM      4  CA  GLY A   2       4.350   1.200   0.000  1.00 10.00           C
ENDMDL
MODEL        2
ATOM      1  N   ALA A   1      10.000   5.000  -3.000  1.00 10.00           N
ATOM      2  CA  ALA A   1      11.458   5.000  -3.000  1.00 10.00           C
ATOM      3  N   GLY A   2      12.900   6.200  -3.000  1.00 10.00           N
ATOM      4  CA  GLY A   2      14.350   6.200  -3.000  1.00 10.00           C
ENDMDL
END
";
        let ens = parse_pdb_ensemble(dipeptide_two_models)
            .expect("2-CA dipeptide ensemble should parse without unsuperposed RMSD corruption");
        assert_eq!(ens.models.len(), 2);
        assert_eq!(ens.models[0].kabsch_rmsd_to_ref_opt, None);
        assert_eq!(ens.models[1].kabsch_rmsd_to_ref_opt, None);
        assert!(ens.models[1].kabsch_rmsd_to_ref.is_nan());
        assert_eq!(ens.mean_ensemble_ca_rmsd_opt, None);
        assert!(ens.mean_ensemble_ca_rmsd.is_nan());
        let banner = format_ensemble_status_banner(&ens);
        assert!(banner.contains("CA RMSD n/a: <3 CAs"), "banner={banner}");
    }

    #[test]
    fn p2_gpu_buffer_limits_and_export_file_io_errors_surface_cleanly() {
        let mut tiny_limits = wgpu::Limits::downlevel_webgl2_defaults();
        tiny_limits.max_buffer_size = 512;
        tiny_limits.max_storage_buffer_binding_size = 256;

        let err_buf = validate_mol3d_buffer_limits(&tiny_limits, "test-vbo", 1024, false)
            .expect_err("buffer exceeding max_buffer_size must fail pre-check");
        assert!(err_buf.contains("max_buffer_size"), "got: {err_buf}");

        let err_ssbo = validate_mol3d_buffer_limits(&tiny_limits, "test-ssbo", 384, true)
            .expect_err("buffer exceeding max_storage_buffer_binding_size must fail pre-check");
        assert!(
            err_ssbo.contains("max_storage_buffer_binding_size"),
            "got: {err_ssbo}"
        );

        let bad_dir_path = std::env::temp_dir()
            .join("nonexistent_nmr_mol3d_export_dir_p13_test")
            .join("out.png");
        let io_err = write_mol3d_export_file(&bad_dir_path, b"PNG", "PNG")
            .expect_err("writing into nonexistent parent directory must propagate I/O error");
        assert!(io_err.contains("PNG export failed"), "got: {io_err}");
    }

    #[test]
    fn p0_2_fail_closed_provenance_remark_headerless_qmeandisco_and_constant_bfactors() {
        // (a) Crystal PDB with `REMARK 3 ALPHAFOLD` and `B <= 100` -> ExperimentalCrystallography (`plddt: None`)
        let crystal_with_af_remark = "\
HEADER    OXIDOREDUCTASE                          01-JAN-24   9XYZ
TITLE     CRYSTAL STRUCTURE SOLVED BY MOLECULAR REPLACEMENT WITH ALPHAFOLD
EXPDTA    X-RAY DIFFRACTION
REMARK   3  MOLECULAR REPLACEMENT SEARCH MODEL: ALPHAFOLD MONOMER V2
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 18.40           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 19.20           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.10           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 22.50           O
ATOM      5  N   GLY A   2       3.325   1.540   0.000  1.00 26.80           N
ATOM      6  CA  GLY A   2       3.970   2.845   0.000  1.00 31.40           C
END
";
        let ens_xray =
            parse_pdb_ensemble(crystal_with_af_remark).expect("crystal PDB with AF remark parses");
        assert_eq!(
            ens_xray.provenance,
            StructureProvenance::ExperimentalCrystallography
        );
        assert!(ens_xray.per_residue_plddt.is_none());
        assert!(require_predicted_model(&ens_xray, false).is_err());
        assert!(ens_xray.require_predicted_model(false).is_err());
        assert!(require_predicted_model(&ens_xray, true).is_ok());

        // (b) Headerless ATOM-only PDB -> Unknown (`plddt: None`)
        let headerless_pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 84.50           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 84.50           C
ATOM      3  N   GLY A   2       3.325   1.540   0.000  1.00 91.20           N
ATOM      4  CA  GLY A   2       3.970   2.845   0.000  1.00 91.20           C
END
";
        let ens_hdrless = parse_pdb_ensemble(headerless_pdb).expect("headerless PDB parses");
        assert_eq!(ens_hdrless.provenance, CoordinateProvenance::Unknown);
        assert!(ens_hdrless.per_residue_plddt.is_none());
        assert!(require_predicted_model(&ens_hdrless, false).is_err());
        assert!(require_predicted_model(&ens_hdrless, true).is_ok());

        // Explicit opt-in (`parse_pdb_ensemble_with_plddt_override(..., true)`) extracts B-factors
        let ens_opt_in = parse_pdb_ensemble_with_plddt_override(headerless_pdb, true)
            .expect("explicit opt-in PDB parses");
        assert_eq!(
            ens_opt_in.provenance,
            StructureProvenance::ComputationalModel
        );
        assert_eq!(ens_opt_in.per_residue_plddt.as_ref().map(Vec::len), Some(2));
        assert!(require_predicted_model(&ens_opt_in, false).is_ok());

        // (c) mmCIF with `_ma_qa_metric` = `QMEANDisCo` is rejected as pLDDT
        let qmean_cif = "\
data_MODEL_QMEAN
_struct.title 'ALPHAFOLD HOMOLOGY MODEL'
loop_
_ma_qa_metric.id
_ma_qa_metric.name
_ma_qa_metric.mode
_ma_qa_metric.type
1 QMEANDisCo local distance
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 CA ALA A 1 0.000 0.000 0.000 0.78
ATOM 2 CA GLY A 2 3.800 0.000 0.000 0.64
loop_
_ma_qa_metric_local.label_asym_id
_ma_qa_metric_local.label_seq_id
_ma_qa_metric_local.label_comp_id
_ma_qa_metric_local.metric_id
_ma_qa_metric_local.metric_value
A 1 ALA 1 0.78
A 2 GLY 1 0.64
";
        let ens_qmean = parse_mmcif_ensemble(qmean_cif).expect("QMEANDisCo mmCIF parses");
        assert!(
            ens_qmean.per_residue_plddt.is_none(),
            "QMEANDisCo local metric must NOT be accepted as pLDDT"
        );
        assert!(require_predicted_model(&ens_qmean, false).is_err());
        assert!(require_predicted_model(&ens_qmean, true).is_ok());

        // (d) `AF-*` mmCIF with constant `B = 0.0` or constant `B = 0.5` is rejected as pLDDT
        for const_b in ["0.00", "0.50"] {
            let const_af_cif = format!(
                "\
data_AF-P0CG48-F1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 CA MET A 1 0.000 0.000 0.000 {const_b}
ATOM 2 CA GLN A 2 3.800 0.000 0.000 {const_b}
ATOM 3 CA ILE A 3 7.600 0.000 0.000 {const_b}
"
            );
            let ens_const =
                parse_mmcif_ensemble(&const_af_cif).expect("constant-B AF mmCIF parses");
            assert!(
                ens_const.per_residue_plddt.is_none(),
                "constant B={const_b} must be rejected as pLDDT"
            );
            assert!(require_predicted_model(&ens_const, false).is_err());
            assert!(
                require_predicted_model(&ens_const, true).is_err(),
                "constant B={const_b} must remain rejected even when treat_as_model=true"
            );
        }
    }

    #[test]
    fn test_t28_5_viewer_chain_filter_offset_alignment_and_csp_flat_ribbon() {
        let pdb = "\
ATOM      1  N   MET A 105       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  MET A 105       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  N   GLN A 106       3.325   1.540   0.000  1.00 10.00           N
ATOM      4  CA  GLN A 106       3.970   2.845   0.000  1.00 10.00           C
ATOM      5  N   ILE A 107       6.200   3.100   0.000  1.00 10.00           N
ATOM      6  CA  ILE A 107       7.400   4.100   0.000  1.00 10.00           C
ATOM      7  N   PHE B   1      20.000   0.000   0.000  1.00 10.00           N
ATOM      8  CA  PHE B   1      21.458   0.000   0.000  1.00 10.00           C
ATOM      9  N   VAL B   2      23.325   1.540   0.000  1.00 10.00           N
ATOM     10  CA  VAL B   2      23.970   2.845   0.000  1.00 10.00           C
END
";
        let mut panel = Mol3dViewerPanel::new();
        panel.scene_cfg.chain_filter = Some('A');
        let nmr_seq = vec!["M".to_string(), "Q".to_string(), "I".to_string()];
        let nmr_ids = vec![1, 2, 3];
        panel
            .load_structure_text(pdb, &nmr_seq, &nmr_ids)
            .expect("multichain PDB loads");

        assert_eq!(panel.seq_alignment_offset, 104);
        assert_eq!(panel.alignment_report.matched_residues, 3);
        let ens = panel.ensemble.as_ref().unwrap();
        let chain_a = &ens.models[0].chains[0];
        let chain_b = &ens.models[0].chains[1];
        assert_eq!(chain_a.residues[0].sequence_idx, Some(0));
        assert_eq!(chain_a.residues[2].sequence_idx, Some(2));
        assert_eq!(chain_b.residues[0].sequence_idx, None);

        // Chain filter excludes Chain B residues from exported SVG
        let svg = export_structure_svg(
            ens,
            &panel.camera,
            &panel.scene_cfg,
            &panel.track_data,
            None,
            400,
            300,
        );
        assert!(svg.contains("A:MET105"));
        assert!(!svg.contains("B:PHE1"));

        // Cycling onto LigandCsp defaults to flat uniform ribbon + LinearGrayYlOrRd
        panel.track_data.putty_enabled = true;
        panel.track_data.active_track = QuantitativeTrack::SecondaryStructure;
        for _ in 0..QuantitativeTrack::ALL.len() {
            panel.cycle_color_track();
            if panel.track_data.active_track == QuantitativeTrack::LigandCsp {
                break;
            }
        }
        assert_eq!(panel.track_data.active_track, QuantitativeTrack::LigandCsp);
        assert_eq!(panel.track_data.colormap, ColormapKind::LinearGrayYlOrRd);
        assert!(!panel.track_data.putty_enabled);
    }
}
