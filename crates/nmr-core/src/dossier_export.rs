//! Self-contained clickable assignment dossier export (`HTML5 + inline SVG + vanilla JS`)
//! and shared cross-spectrum correlation / residual resolver for publication vector `%PDF-1.4`
//! rendering (`T30.7`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Original clean-room implementation grounded in peer-reviewed NMR reporting,
//! structure elucidation, and archival data standards:
//! - Ulrich, E. L. et al. "NMR-STAR v3.2: BMRB archive exchange format, chemical-shift
//!   referencing, and ambiguity codes", *J. Biomol. NMR* **2019**, 73, 5-9.
//! - Elyashberg, M. E.; Williams, A. J.; Blinov, K. A. *Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**
//!   (separation of anchored spectral observations, resonances, and structural targets with
//!   explicit ambiguity and swap sets).
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, **1959** & Castellano, S.; Bothner-By, A. A. *J. Chem. Phys.*
//!   **1964**, 41, 3863-3869 (signed-$J$ second-order multiplet reporting).
//! - Harris, R. K. et al. *Pure Appl. Chem.* **2001**, 73, 1795-1818 & Fulmer, G. R. et al.
//!   *Organometallics* **2010**, 29, 2176-2179 (IUPAC unified chemical-shift referencing audit
//!   and residual solvent/impurity identification).
//!
//! All HTML/SVG/JS output is 100% self-contained with zero external network URLs or CDNs and
//! strict `wasm32-unknown-unknown` compatibility (no `std::fs` or `std::time::Instant`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::mass_props::compute_phys_chem_props;
use crate::chem_analyt::AnalytMol;
use crate::chem_mol::{clean_2d, parse_smiles, write_canonical_smiles, Molecule};
use crate::chem_render::{
    compile_scene_primitives, DocumentStyle, JournalStyle, PathCmd, RenderScene, RgbaColor,
    VectorPrimitive,
};
use crate::evidence_graph::{
    AssignmentAlternativeSet, AssignmentMode, EvidenceGraph, EvidenceNucleus, ExperimentKind,
    ReferencingAudit, SpectralAnchor, SpectralObservation,
};
use crate::nmr1d::Spectrum1D;
use crate::qm_multiplet::{
    format_se_display_hz, format_se_display_ppm, format_se_sigfigs, CouplingSignStatus,
    MultipletFitModel, QmFitResult, QmSpinSystem,
};

/// Canonical JSON schema version emitted by [`AssignmentDossierInput`].
pub const DOSSIER_SCHEMA_VERSION: &str = "ferric.assignment_dossier.v1";

// ============================================================================
// 1. Public Data Model (`AssignmentDossierInput` & Supporting Structs)
// ============================================================================

/// Assignment certainty badge derived from [`EvidenceGraph`] links and [`AssignmentAlternativeSet`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DossierAssignmentBadge {
    ExactLocked,
    Exact,
    Collective,
    Ambiguous,
    SwapSet,
    Provisional,
    Unassigned,
}

impl DossierAssignmentBadge {
    /// Human-readable badge label for HTML pills and PDF tables.
    pub fn label(self) -> &'static str {
        match self {
            Self::ExactLocked => "EXACT · LOCKED",
            Self::Exact => "EXACT",
            Self::Collective => "COLLECTIVE",
            Self::Ambiguous => "AMBIGUOUS",
            Self::SwapSet => "SWAP SET",
            Self::Provisional => "LINKED · PROVISIONAL",
            Self::Unassigned => "UNASSIGNED",
        }
    }

    /// CSS modifier suffix for HTML badge styling.
    pub fn css_class(self) -> &'static str {
        match self {
            Self::ExactLocked => "exact-locked",
            Self::Exact => "exact",
            Self::Collective => "collective",
            Self::Ambiguous => "ambiguous",
            Self::SwapSet => "swap-set",
            Self::Provisional => "provisional",
            Self::Unassigned => "unassigned",
        }
    }

    /// Publication color associated with this assignment certainty class.
    pub fn color_rgb(self) -> RgbaColor {
        match self {
            Self::ExactLocked => RgbaColor::rgb(0x05, 0x96, 0x69), // Emerald
            Self::Exact => RgbaColor::rgb(0x02, 0x84, 0xC7),       // Cobalt
            Self::Collective => RgbaColor::rgb(0x0D, 0x94, 0x88),  // Teal
            Self::Ambiguous => RgbaColor::rgb(0xD9, 0x77, 0x06),   // Amber
            Self::SwapSet => RgbaColor::rgb(0x7C, 0x3A, 0xED),     // Violet
            Self::Provisional => RgbaColor::rgb(0x03, 0x69, 0xA1), // Sky
            Self::Unassigned => RgbaColor::rgb(0x64, 0x74, 0x8B),  // Slate
        }
    }

    /// Hex color string (`#rrggbb`) matching [`Self::color_rgb`].
    pub fn hex_color(self) -> &'static str {
        match self {
            Self::ExactLocked => "#059669",
            Self::Exact => "#0284c7",
            Self::Collective => "#0d9488",
            Self::Ambiguous => "#d97706",
            Self::SwapSet => "#7c3aed",
            Self::Provisional => "#0369a1",
            Self::Unassigned => "#64748b",
        }
    }

    /// Merge two certainty classes conservatively (never overclaiming unresolved ambiguity).
    fn combine(self, other: Self) -> Self {
        use DossierAssignmentBadge as B;
        match (self, other) {
            (B::SwapSet, _) | (_, B::SwapSet) => B::SwapSet,
            (B::Ambiguous, _) | (_, B::Ambiguous) => B::Ambiguous,
            (B::Collective, _) | (_, B::Collective) => B::Collective,
            (B::ExactLocked, _) | (_, B::ExactLocked) => B::ExactLocked,
            (B::Exact, _) | (_, B::Exact) => B::Exact,
            (B::Provisional, _) | (_, B::Provisional) => B::Provisional,
            (B::Unassigned, B::Unassigned) => B::Unassigned,
        }
    }
}

/// Chemical-shift referencing audit entry surfaced in the dossier referencing table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DossierReferencingRecord {
    pub source_id: String,
    pub spectrum_label: String,
    pub nucleus: String,
    pub reference_compound: String,
    pub f2_offset_ppm: f64,
    pub f1_offset_ppm: Option<f64>,
    pub verified: bool,
    pub notes: String,
}

/// Experimental 1D spectrum with optional fitted model and residual arrays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DossierSpectrum1D {
    pub id: String,
    pub label: String,
    pub nucleus: String,
    #[serde(default)]
    pub spectrometer_mhz: Option<f64>,
    #[serde(default)]
    pub solvent: Option<String>,
    #[serde(default)]
    pub referencing: Option<ReferencingAudit>,
    /// Chemical-shift axis values in ppm (ascending or descending; normalized automatically).
    pub ppm: Vec<f64>,
    /// Observed intensity samples matching `ppm`.
    pub observed: Vec<f64>,
    /// Optional fitted model trace matching `ppm`.
    #[serde(default)]
    pub fitted: Vec<f64>,
    /// Optional residual trace (`fitted - observed`); auto-derived when empty and `fitted` is set.
    #[serde(default)]
    pub residual: Vec<f64>,
}

impl DossierSpectrum1D {
    /// Construct a 1D spectrum entry from `(ppm, observed)` arrays.
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        nucleus: impl Into<String>,
        ppm: Vec<f64>,
        observed: Vec<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            nucleus: nucleus.into(),
            spectrometer_mhz: None,
            solvent: None,
            referencing: None,
            ppm,
            observed,
            fitted: Vec::new(),
            residual: Vec::new(),
        }
    }

    /// Attach fitted and residual intensity arrays (chainable builder).
    pub fn with_fitted_and_residual(mut self, fitted: Vec<f64>, residual: Vec<f64>) -> Self {
        self.fitted = fitted;
        self.residual = residual;
        self
    }

    /// Build a [`DossierSpectrum1D`] directly from a processed [`Spectrum1D`].
    pub fn from_spectrum_1d(
        id: impl Into<String>,
        spec: &Spectrum1D,
        fitted: Option<&[f64]>,
        residual: Option<&[f64]>,
    ) -> Self {
        let ppm: Vec<f64> = (0..spec.len()).map(|i| spec.ppm_at(i)).collect();
        let referencing = spec
            .applied_reference_shift_ppm
            .map(|offset| ReferencingAudit {
                reference_compound: spec
                    .solvent
                    .as_deref()
                    .map(|s| format!("{s} solvent lock"))
                    .unwrap_or_else(|| "Applied axis calibration".to_string()),
                f2_offset_ppm: offset,
                f1_offset_ppm: None,
                notes: format!(
                    "phase=({:.1}, {:.1})",
                    spec.phase_applied.0, spec.phase_applied.1
                ),
            });
        Self {
            id: id.into(),
            label: spec.name.clone(),
            nucleus: spec.experiment.nucleus().as_str().to_string(),
            spectrometer_mhz: (spec.axis.obs_mhz.is_finite() && spec.axis.obs_mhz > 0.0)
                .then_some(spec.axis.obs_mhz),
            solvent: spec.solvent.clone(),
            referencing,
            ppm,
            observed: spec.real.clone(),
            fitted: fitted.map(|v| v.to_vec()).unwrap_or_default(),
            residual: residual.map(|v| v.to_vec()).unwrap_or_default(),
        }
    }
}

/// Signed-$J$ quantum-mechanical multiplet fit record linked into the dossier evidence graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmMultipletFitResult {
    pub id: String,
    pub label: String,
    pub nucleus: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    #[serde(default)]
    pub ppm_grid: Vec<f64>,
    #[serde(default)]
    pub observed_trace: Vec<f64>,
    pub fit: QmFitResult,
    #[serde(default)]
    pub observation_id: Option<String>,
    #[serde(default)]
    pub resonance_ids: Vec<String>,
    #[serde(default)]
    pub target_ids: Vec<String>,
    #[serde(default)]
    pub atom_indices: Vec<usize>,
    #[serde(default)]
    pub multiplicity: Option<String>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub rms_over_sigma: Option<f64>,
    #[serde(default)]
    pub reciprocity_warnings: Vec<String>,
}

impl QmMultipletFitResult {
    /// Wrap a [`QmFitResult`] with its local ppm grid, observed trace, and metadata.
    pub fn from_qm_fit(
        id: impl Into<String>,
        label: impl Into<String>,
        nucleus: impl Into<String>,
        ppm_grid: Vec<f64>,
        observed_trace: Vec<f64>,
        fit: QmFitResult,
    ) -> Self {
        let (lo_ppm, hi_ppm) = infer_multiplet_bounds(&ppm_grid, &fit);
        Self {
            id: id.into(),
            label: label.into(),
            nucleus: nucleus.into(),
            lo_ppm,
            hi_ppm,
            ppm_grid,
            observed_trace,
            fit,
            observation_id: None,
            resonance_ids: Vec::new(),
            target_ids: Vec::new(),
            atom_indices: Vec::new(),
            multiplicity: None,
            notes: String::new(),
            rms_over_sigma: None,
            reciprocity_warnings: Vec::new(),
        }
    }

    /// Attach fit residual / baseline noise `RMS / sigma` ratio for dossier quality badges.
    pub fn with_rms_over_sigma(mut self, rms_over_sigma: f64) -> Self {
        if rms_over_sigma.is_finite() && rms_over_sigma >= 0.0 {
            self.rms_over_sigma = Some(rms_over_sigma);
        }
        self
    }

    /// Attach cross-signal J-coupling reciprocity warnings for dossier visibility.
    pub fn with_reciprocity_warnings(mut self, warnings: Vec<String>) -> Self {
        self.reciprocity_warnings = warnings;
        self
    }

    /// Attach explicit observation, resonance, target, and atom links (chainable builder).
    pub fn with_links(
        mut self,
        observation_id: Option<String>,
        resonance_ids: Vec<String>,
        target_ids: Vec<String>,
        atom_indices: Vec<usize>,
    ) -> Self {
        self.observation_id = observation_id;
        self.resonance_ids = resonance_ids;
        self.target_ids = target_ids;
        self.atom_indices = atom_indices;
        self
    }

    /// Center chemical shift in ppm of the multiplet window.
    pub fn center_ppm(&self) -> f64 {
        0.5 * (self.lo_ppm + self.hi_ppm)
    }
}

fn infer_multiplet_bounds(ppm_grid: &[f64], fit: &QmFitResult) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &p in ppm_grid {
        if p.is_finite() {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        return (lo, hi);
    }
    for t in &fit.transitions {
        if t.shift_ppm.is_finite() {
            lo = lo.min(t.shift_ppm);
            hi = hi.max(t.shift_ppm);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        return (lo - 0.05, hi + 0.05);
    }
    for s in &fit.fitted_system.spins {
        if s.shift_ppm.is_finite() {
            lo = lo.min(s.shift_ppm);
            hi = hi.max(s.shift_ppm);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        (lo - 0.05, hi + 0.05)
    } else {
        (0.0, 0.0)
    }
}

/// Unassigned spectral residual window surfaced in the residual audit & spectrum overlays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnassignedResidualWindow {
    pub id: String,
    pub experiment_label: String,
    pub nucleus: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    #[serde(default)]
    pub peak_ppm: Option<f64>,
    pub rms_residual: f64,
    pub max_abs_residual: f64,
    #[serde(default)]
    pub area_fraction: Option<f64>,
    #[serde(default)]
    pub classification: Option<String>,
    #[serde(default)]
    pub notes: String,
}

impl UnassignedResidualWindow {
    /// Construct an unassigned residual window with ordered `[lo_ppm, hi_ppm]` bounds.
    pub fn new(
        id: impl Into<String>,
        experiment_label: impl Into<String>,
        nucleus: impl Into<String>,
        a_ppm: f64,
        b_ppm: f64,
        rms_residual: f64,
        max_abs_residual: f64,
    ) -> Self {
        let (lo_ppm, hi_ppm) = if a_ppm <= b_ppm {
            (a_ppm, b_ppm)
        } else {
            (b_ppm, a_ppm)
        };
        Self {
            id: id.into(),
            experiment_label: experiment_label.into(),
            nucleus: nucleus.into(),
            lo_ppm,
            hi_ppm,
            peak_ppm: Some(0.5 * (lo_ppm + hi_ppm)),
            rms_residual,
            max_abs_residual,
            area_fraction: None,
            classification: None,
            notes: String::new(),
        }
    }
}

/// Complete portable bundle required to export an interactive HTML or vector PDF assignment dossier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentDossierInput {
    pub schema_version: String,
    pub title: String,
    #[serde(default)]
    pub sample_name: Option<String>,
    #[serde(default)]
    pub formula: Option<String>,
    #[serde(default)]
    pub solvent: Option<String>,
    #[serde(default)]
    pub spectrometer_mhz: Option<f64>,
    #[serde(default)]
    pub generated_timestamp_utc: Option<String>,
    pub evidence: EvidenceGraph,
    #[serde(default)]
    pub molecule: Option<Molecule>,
    #[serde(default)]
    pub structure_scene: Option<RenderScene>,
    #[serde(default)]
    pub structure_svg: Option<String>,
    #[serde(default)]
    pub spectra_1d: Vec<DossierSpectrum1D>,
    #[serde(default)]
    pub multiplets: Vec<QmMultipletFitResult>,
    #[serde(default)]
    pub unassigned_residuals: Vec<UnassignedResidualWindow>,
    /// Residual excursion windows falling inside already-fitted multiplet windows (fit-quality diagnostics, not unassigned signals).
    #[serde(default)]
    pub fit_residual_windows: Vec<UnassignedResidualWindow>,
    /// Recognized solvent residual and internal chemical-shift reference peaks (excluded from unassigned audit).
    #[serde(default)]
    pub solvent_reference_windows: Vec<UnassignedResidualWindow>,
    #[serde(default)]
    pub referencing_audits: Vec<DossierReferencingRecord>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl AssignmentDossierInput {
    /// Construct an assignment dossier input around an [`EvidenceGraph`].
    pub fn new(title: impl Into<String>, evidence: EvidenceGraph) -> Self {
        let sample_name = evidence.structure_label.clone();
        Self {
            schema_version: DOSSIER_SCHEMA_VERSION.to_string(),
            title: title.into(),
            sample_name,
            formula: None,
            solvent: None,
            spectrometer_mhz: None,
            generated_timestamp_utc: None,
            evidence,
            molecule: None,
            structure_scene: None,
            structure_svg: None,
            spectra_1d: Vec::new(),
            multiplets: Vec::new(),
            unassigned_residuals: Vec::new(),
            fit_residual_windows: Vec::new(),
            solvent_reference_windows: Vec::new(),
            referencing_audits: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn with_molecule(mut self, mol: Molecule) -> Self {
        self.molecule = Some(mol);
        self
    }

    pub fn with_structure_scene(mut self, scene: RenderScene) -> Self {
        self.structure_scene = Some(scene);
        self
    }

    pub fn with_structure_svg(mut self, svg: impl Into<String>) -> Self {
        self.structure_svg = Some(svg.into());
        self
    }

    pub fn with_spectrum_1d(mut self, spectrum: DossierSpectrum1D) -> Self {
        self.spectra_1d.push(spectrum);
        self
    }

    pub fn with_multiplet(mut self, multiplet: QmMultipletFitResult) -> Self {
        self.multiplets.push(multiplet);
        self
    }

    pub fn with_unassigned_residual(mut self, window: UnassignedResidualWindow) -> Self {
        self.unassigned_residuals.push(window);
        self
    }

    pub fn with_fit_residual(mut self, window: UnassignedResidualWindow) -> Self {
        self.fit_residual_windows.push(window);
        self
    }

    pub fn with_solvent_reference(mut self, window: UnassignedResidualWindow) -> Self {
        self.solvent_reference_windows.push(window);
        self
    }

    pub fn with_referencing_audit(mut self, record: DossierReferencingRecord) -> Self {
        self.referencing_audits.push(record);
        self
    }

    pub fn with_solvent(mut self, solvent: impl Into<String>) -> Self {
        self.solvent = Some(solvent.into());
        self
    }

    pub fn with_spectrometer_mhz(mut self, mhz: f64) -> Self {
        if mhz.is_finite() && mhz > 0.0 {
            self.spectrometer_mhz = Some(mhz);
        }
        self
    }

    /// Resolve a 2D [`RenderScene`] from `structure_scene`, `molecule` (auto-laying out
    /// degenerate coordinates via `clean_2d`), or `evidence.canonical_smiles`.
    pub fn resolved_structure_scene(&self) -> Option<RenderScene> {
        if let Some(ref sc) = self.structure_scene {
            return Some(sc.clone());
        }
        if let Some(ref mol) = self.molecule {
            return Some(molecule_to_clean_scene(mol));
        }
        if let Some(ref smi) = self.evidence.canonical_smiles {
            if !smi.trim().is_empty() {
                if let Ok(mol) = parse_smiles(smi.trim()) {
                    return Some(molecule_to_clean_scene(&mol));
                }
            }
        }
        None
    }

    /// Validate `evidence` referential integrity plus array/bound consistency across spectra,
    /// multiplets, and residual windows.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if let Err(ev_errs) = self.evidence.validate() {
            for e in ev_errs {
                errors.push(format!("evidence: {e}"));
            }
        }
        for spec in &self.spectra_1d {
            if spec.ppm.len() != spec.observed.len() {
                errors.push(format!(
                    "spectrum '{}' ppm length ({}) != observed length ({})",
                    spec.id,
                    spec.ppm.len(),
                    spec.observed.len()
                ));
            }
            if !spec.fitted.is_empty() && spec.fitted.len() != spec.ppm.len() {
                errors.push(format!(
                    "spectrum '{}' fitted length ({}) != ppm length ({})",
                    spec.id,
                    spec.fitted.len(),
                    spec.ppm.len()
                ));
            }
            if !spec.residual.is_empty() && spec.residual.len() != spec.ppm.len() {
                errors.push(format!(
                    "spectrum '{}' residual length ({}) != ppm length ({})",
                    spec.id,
                    spec.residual.len(),
                    spec.ppm.len()
                ));
            }
        }
        for mult in &self.multiplets {
            if !mult.lo_ppm.is_finite() || !mult.hi_ppm.is_finite() {
                errors.push(format!("multiplet '{}' has non-finite ppm bounds", mult.id));
            }
            if !mult.ppm_grid.is_empty() && mult.ppm_grid.len() != mult.fit.fitted_trace.len() {
                errors.push(format!(
                    "multiplet '{}' ppm_grid length ({}) != fitted_trace length ({})",
                    mult.id,
                    mult.ppm_grid.len(),
                    mult.fit.fitted_trace.len()
                ));
            }
        }
        for win in &self.unassigned_residuals {
            if !win.lo_ppm.is_finite()
                || !win.hi_ppm.is_finite()
                || !win.rms_residual.is_finite()
                || !win.max_abs_residual.is_finite()
            {
                errors.push(format!(
                    "unassigned residual window '{}' contains non-finite numbers",
                    win.id
                ));
            }
        }
        for win in &self.fit_residual_windows {
            if !win.lo_ppm.is_finite()
                || !win.hi_ppm.is_finite()
                || !win.rms_residual.is_finite()
                || !win.max_abs_residual.is_finite()
            {
                errors.push(format!(
                    "fit residual window '{}' contains non-finite numbers",
                    win.id
                ));
            }
        }
        for win in &self.solvent_reference_windows {
            if !win.lo_ppm.is_finite()
                || !win.hi_ppm.is_finite()
                || !win.rms_residual.is_finite()
                || !win.max_abs_residual.is_finite()
            {
                errors.push(format!(
                    "solvent/reference window '{}' contains non-finite numbers",
                    win.id
                ));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Serialize to deterministic pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Parse [`AssignmentDossierInput`] from JSON and validate it.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let parsed: Self = serde_json::from_str(raw)
            .map_err(|e| format!("failed to parse AssignmentDossierInput JSON: {e}"))?;
        if let Err(errs) = parsed.validate() {
            return Err(errs.join("; "));
        }
        Ok(parsed)
    }
}

fn molecule_to_clean_scene(mol: &Molecule) -> RenderScene {
    if mol.atoms.len() > 1 {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for a in &mol.atoms {
            if a.x.is_finite() && a.y.is_finite() {
                min_x = min_x.min(a.x);
                max_x = max_x.max(a.x);
                min_y = min_y.min(a.y);
                max_y = max_y.max(a.y);
            }
        }
        let span = (max_x - min_x).abs().max((max_y - min_y).abs());
        if !span.is_finite() || span < 1e-6 {
            let mut work = mol.clone();
            clean_2d(&mut work);
            return RenderScene::from(&work);
        }
    }
    RenderScene::from(mol)
}

// ============================================================================
// 2. HTML Escaping, Residual Detection & Spectrum Helpers
// ============================================================================

/// Strict HTML5 character escaping for `&`, `<`, `>`, `"`, and `'`.
pub fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escape `<`, `>`, `&`, `'`, and Unicode line separators inside `<script>` JSON literals
/// so arbitrary text fields (e.g., `</script>`) can never terminate the HTML script element.
fn escape_json_for_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

/// Extract a caller-supplied SVG payload if it contains `<svg` (case-insensitive) for inert
/// `<img src="data:image/svg+xml;base64,...">` embedding.
fn extract_custom_svg_for_data_uri(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let svg_start = lower.find("<svg")?;
    Some(&trimmed[svg_start..])
}

/// Robust MAD-based 1D baseline noise standard deviation (`sigma ≈ 1.4826 * MAD`)
/// computed over finite samples of a 1D residual or baseline trace.
pub fn estimate_robust_noise_sigma_1d(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 1e-12;
    }
    finite.sort_by(f64::total_cmp);
    let med = finite[finite.len() / 2];
    let mut devs: Vec<f64> = finite.iter().map(|v| (v - med).abs()).collect();
    devs.sort_by(f64::total_cmp);
    let mad = devs[devs.len() / 2];
    let max_abs_dev = devs.last().copied().unwrap_or(0.0);
    if max_abs_dev <= 1e-12 {
        return 1e-12;
    }
    (1.4826 * mad).max(max_abs_dev * 1e-4).max(1e-12)
}

/// Result of the unified 1D residual audit shared across the workbench UI and exported dossier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualAudit1D {
    pub noise_sigma: f64,
    pub unassigned_windows: Vec<UnassignedResidualWindow>,
    pub fit_residual_windows: Vec<UnassignedResidualWindow>,
    pub solvent_reference_windows: Vec<UnassignedResidualWindow>,
}

fn detect_residual_windows_with_sigma(
    ppm: &[f64],
    residual: &[f64],
    observed: &[f64],
    experiment_label: &str,
    nucleus: &str,
    min_snr_sigma: f64,
) -> (f64, Vec<UnassignedResidualWindow>) {
    let n = ppm.len().min(residual.len());
    if n < 5 {
        return (1e-12, Vec::new());
    }
    let has_obs = observed.len() == ppm.len();
    let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let p = ppm[i];
        let r = residual[i];
        let o = if has_obs && observed[i].is_finite() {
            observed[i]
        } else {
            0.0
        };
        if p.is_finite() && r.is_finite() {
            pts.push((p, r, o));
        }
    }
    if pts.len() < 5 {
        return (1e-12, Vec::new());
    }
    pts.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut sorted_r: Vec<f64> = pts.iter().map(|t| t.1).collect();
    sorted_r.sort_by(f64::total_cmp);
    let med = sorted_r[sorted_r.len() / 2];
    let sigma = estimate_robust_noise_sigma_1d(&sorted_r);
    if sigma <= 1e-12 && sorted_r.iter().all(|&r| (r - med).abs() <= 1e-12) {
        return (1e-12, Vec::new());
    }
    let snr_gate = if min_snr_sigma.is_finite() && min_snr_sigma >= 2.0 {
        min_snr_sigma
    } else {
        5.0
    };
    let thr = snr_gate * sigma;

    let total_obs_area: f64 = if has_obs {
        pts.iter().map(|t| t.2.abs()).sum::<f64>()
    } else {
        0.0
    };

    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut gap = 0usize;
    let mut above_pts = 0usize;
    let mut max_run_abs = 0.0_f64;
    for (idx, &(_, r, _)) in pts.iter().enumerate() {
        let dev = (r - med).abs();
        if dev > thr {
            if cur_start.is_none() {
                cur_start = Some(idx);
                above_pts = 0;
                max_run_abs = 0.0;
            }
            cur_end = idx;
            gap = 0;
            above_pts += 1;
            max_run_abs = max_run_abs.max(dev);
        } else if cur_start.is_some() {
            gap += 1;
            if gap > 3 {
                if let Some(s) = cur_start.take() {
                    if above_pts >= 2 || max_run_abs >= 6.5 * sigma {
                        raw_runs.push((s, cur_end));
                    }
                }
            }
        }
    }
    if let Some(s) = cur_start {
        if above_pts >= 2 || max_run_abs >= 6.5 * sigma {
            raw_runs.push((s, cur_end));
        }
    }

    let mut windows = Vec::with_capacity(raw_runs.len());
    for (wi, (s, e)) in raw_runs.into_iter().enumerate() {
        let pad_s = s.saturating_sub(1);
        let pad_e = (e + 1).min(pts.len() - 1);
        let slice = &pts[pad_s..=pad_e];
        let mut sq_sum = 0.0_f64;
        let mut max_abs = 0.0_f64;
        let mut peak_ppm = slice[0].0;
        let mut area_res = 0.0_f64;
        for &(p, r, _) in slice {
            let ar = r.abs();
            sq_sum += r * r;
            area_res += ar;
            if ar > max_abs {
                max_abs = ar;
                peak_ppm = p;
            }
        }
        let rms = (sq_sum / (slice.len() as f64)).sqrt();
        let hi_ppm = slice[0].0;
        let lo_ppm = slice[slice.len() - 1].0;
        let area_frac = (total_obs_area > 1e-12).then_some(area_res / total_obs_area);
        let mut win = UnassignedResidualWindow::new(
            format!("res_win_{}", wi + 1),
            experiment_label,
            nucleus,
            lo_ppm,
            hi_ppm,
            rms,
            max_abs,
        );
        let clean_peak_ppm = if peak_ppm.abs() < 5e-4 { 0.0 } else { peak_ppm };
        win.peak_ppm = Some(clean_peak_ppm);
        win.area_fraction = area_frac;
        win.classification = Some("unmodeled_residual".to_string());
        win.notes = format!(
            "peak {:.3} ppm ({:.1} sigma above MAD baseline)",
            clean_peak_ppm,
            max_abs / sigma
        );
        windows.push(win);
    }
    (sigma, windows)
}

/// Detect contiguous unassigned residual windows from `(ppm, residual)` using robust MAD noise
/// (`1.4826 * median(|r - median|)`) above `min_snr_sigma` standard deviations.
pub fn detect_unassigned_residual_windows(
    ppm: &[f64],
    residual: &[f64],
    observed: &[f64],
    experiment_label: &str,
    nucleus: &str,
    min_snr_sigma: f64,
) -> Vec<UnassignedResidualWindow> {
    detect_residual_windows_with_sigma(
        ppm,
        residual,
        observed,
        experiment_label,
        nucleus,
        min_snr_sigma,
    )
    .1
}

fn window_matches_range(win: &UnassignedResidualWindow, a: f64, b: f64) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let pk = win.peak_ppm.unwrap_or(0.5 * (win.lo_ppm + win.hi_ppm));
    let span = (win.hi_ppm - win.lo_ppm).max(1e-9);
    let r_lo = a.min(b);
    let r_hi = a.max(b);
    if (pk >= r_lo && pk <= r_hi) || (win.lo_ppm >= r_lo && win.hi_ppm <= r_hi) {
        return true;
    }
    let overlap = (win.hi_ppm.min(r_hi) - win.lo_ppm.max(r_lo)).max(0.0);
    overlap > 0.5 * span
}

/// Unified 1D residual audit partitioning residual windows into:
/// - `fit_residual_windows` inside `fitted_ranges`,
/// - `solvent_reference_windows` matching `solvent_reference_hints` (`(lo, hi, label)`),
/// - `unassigned_windows` (unmodeled candidate resonances).
#[allow(clippy::too_many_arguments)]
pub fn audit_1d_residuals(
    ppm: &[f64],
    residual: &[f64],
    observed: &[f64],
    fitted_ranges: &[(f64, f64)],
    solvent_reference_hints: &[(f64, f64, &str)],
    experiment_label: &str,
    nucleus: &str,
    min_snr_sigma: f64,
) -> ResidualAudit1D {
    let (noise_sigma, raw) = detect_residual_windows_with_sigma(
        ppm,
        residual,
        observed,
        experiment_label,
        nucleus,
        min_snr_sigma,
    );
    let mut unassigned_windows: Vec<UnassignedResidualWindow> = Vec::new();
    let mut fit_residual_windows: Vec<UnassignedResidualWindow> = Vec::new();
    let mut solvent_reference_windows: Vec<UnassignedResidualWindow> = Vec::new();

    let mut hint_slot: Vec<Option<usize>> = vec![None; solvent_reference_hints.len()];

    for mut win in raw {
        if fitted_ranges
            .iter()
            .any(|&(a, b)| window_matches_range(&win, a, b))
        {
            win.id = format!("fit_res_win_{}", fit_residual_windows.len() + 1);
            win.classification = Some("fit_residual".to_string());
            fit_residual_windows.push(win);
        } else if let Some((hi_idx, &(_, _, label))) = solvent_reference_hints
            .iter()
            .enumerate()
            .find(|(_, &(a, b, _))| window_matches_range(&win, a, b))
        {
            if let Some(prev_idx) = hint_slot[hi_idx] {
                let prev = &mut solvent_reference_windows[prev_idx];
                prev.lo_ppm = prev.lo_ppm.min(win.lo_ppm);
                prev.hi_ppm = prev.hi_ppm.max(win.hi_ppm);
                prev.area_fraction = match (prev.area_fraction, win.area_fraction) {
                    (Some(a), Some(b)) => Some(a + b),
                    (a, b) => a.or(b),
                };
                if win.max_abs_residual > prev.max_abs_residual {
                    prev.max_abs_residual = win.max_abs_residual;
                    prev.rms_residual = win.rms_residual;
                    prev.peak_ppm = win.peak_ppm;
                    prev.notes = format!("{label}; {}", win.notes);
                }
            } else {
                let slot = solvent_reference_windows.len();
                hint_slot[hi_idx] = Some(slot);
                win.id = format!("solv_ref_win_{}", slot + 1);
                win.classification = Some("solvent_reference".to_string());
                win.notes = format!("{label}; {}", win.notes);
                solvent_reference_windows.push(win);
            }
        } else {
            win.id = format!("res_win_{}", unassigned_windows.len() + 1);
            win.classification = Some("unmodeled_residual".to_string());
            unassigned_windows.push(win);
        }
    }

    ResidualAudit1D {
        noise_sigma,
        unassigned_windows,
        fit_residual_windows,
        solvent_reference_windows,
    }
}

/// Partition detected residual windows into `(unassigned_windows, fit_residual_windows)`.
///
/// Any residual window whose peak or majority span falls inside one of `fitted_ranges` is
/// classified as `"fit_residual"` (`fit_residual_windows`, a fit-quality diagnostic) rather than
/// an unassigned signal (`unassigned_windows`, `"unmodeled_residual"`).
pub fn detect_residual_windows_partitioned(
    ppm: &[f64],
    residual: &[f64],
    observed: &[f64],
    fitted_ranges: &[(f64, f64)],
    experiment_label: &str,
    nucleus: &str,
    min_snr_sigma: f64,
) -> (Vec<UnassignedResidualWindow>, Vec<UnassignedResidualWindow>) {
    let audit = audit_1d_residuals(
        ppm,
        residual,
        observed,
        fitted_ranges,
        &[],
        experiment_label,
        nucleus,
        min_snr_sigma,
    );
    (audit.unassigned_windows, audit.fit_residual_windows)
}

// ============================================================================
// 3. Shared Resolved Correlation & Normalized Spectrum Context (`pub(crate)`)
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct NormalizedSample1D {
    pub ppm: f64,
    pub obs: f64,
    pub fit: Option<f64>,
    pub res: Option<f64>,
}

#[derive(Debug, Clone)]
pub(crate) struct NormalizedSpectrum1D {
    pub id: String,
    pub label: String,
    pub nucleus: String,
    pub samples: Vec<NormalizedSample1D>,
    pub has_fit: bool,
    pub has_res: bool,
    pub ppm_lo: f64,
    pub ppm_hi: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedMultiplet {
    pub data: QmMultipletFitResult,
    pub resonance_ids: Vec<String>,
    pub target_ids: Vec<String>,
    pub atom_indices: Vec<usize>,
    pub obs_2d_ids: Vec<String>,
    pub badge: DossierAssignmentBadge,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedObs2D {
    pub id: String,
    pub experiment: ExperimentKind,
    pub experiment_label: String,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    pub f2_tol_ppm: f64,
    pub f1_tol_ppm: f64,
    pub is_homonuclear: bool,
    pub resonance_ids: Vec<String>,
    pub target_ids: Vec<String>,
    pub atom_indices: Vec<usize>,
    pub multiplet_ids: Vec<String>,
    pub badge: DossierAssignmentBadge,
    pub notes: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedAtomMeta {
    pub atom_idx: usize,
    pub target_ids: Vec<String>,
    pub resonance_ids: Vec<String>,
    pub multiplet_ids: Vec<String>,
    pub obs_2d_ids: Vec<String>,
    pub badge: DossierAssignmentBadge,
    pub summary_label: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedLinkMeta {
    pub id: String,
    pub resonance_id: String,
    pub resonance_label: String,
    pub shift_ppm: Option<f64>,
    pub target_id: String,
    pub target_label: String,
    pub atom_indices: Vec<usize>,
    pub confidence: f64,
    pub badge: DossierAssignmentBadge,
    pub rationale: String,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedDossierContext {
    pub validation_errors: Vec<String>,
    pub scene: Option<RenderScene>,
    pub computed_formula: Option<String>,
    pub computed_mw: Option<f64>,
    pub canonical_smiles: Option<String>,
    pub spectra_1d: Vec<NormalizedSpectrum1D>,
    pub multiplets: Vec<ResolvedMultiplet>,
    pub obs_2d: Vec<ResolvedObs2D>,
    pub atom_meta: BTreeMap<usize, ResolvedAtomMeta>,
    pub link_meta: Vec<ResolvedLinkMeta>,
    pub referencing: Vec<DossierReferencingRecord>,
    pub unassigned_obs_ids: Vec<String>,
    pub target_to_res: BTreeMap<String, Vec<String>>,
    pub res_to_targets: BTreeMap<String, Vec<String>>,
    pub res_to_atoms: BTreeMap<String, Vec<usize>>,
    pub swap_res_ids: BTreeSet<String>,
    pub swap_target_ids: BTreeSet<String>,
}

pub(crate) fn experiment_short_name(kind: &ExperimentKind) -> String {
    match kind {
        ExperimentKind::H1 => "1H".to_string(),
        ExperimentKind::C13 => "13C".to_string(),
        ExperimentKind::Hsqc => "HSQC".to_string(),
        ExperimentKind::Hmbc => "HMBC".to_string(),
        ExperimentKind::Cosy => "COSY".to_string(),
        ExperimentKind::Noesy => "NOESY".to_string(),
        ExperimentKind::Tocsy => "TOCSY".to_string(),
        ExperimentKind::Dept135 => "DEPT-135".to_string(),
        ExperimentKind::Other(s) => s.clone(),
    }
}

fn nucleus_matches_str(nuc: &EvidenceNucleus, raw: &str) -> bool {
    let norm = raw.trim().to_ascii_uppercase().replace(['-', ' '], "");
    match nuc {
        EvidenceNucleus::H1 => norm == "1H" || norm == "H1" || norm == "H",
        EvidenceNucleus::C13 => norm == "13C" || norm == "C13" || norm == "C",
        EvidenceNucleus::N15 => norm == "15N" || norm == "N15" || norm == "N",
        EvidenceNucleus::P31 => norm == "31P" || norm == "P31" || norm == "P",
        EvidenceNucleus::F19 => norm == "19F" || norm == "F19" || norm == "F",
        EvidenceNucleus::B11 => norm == "11B" || norm == "B11" || norm == "B",
        EvidenceNucleus::Si29 => norm == "29SI" || norm == "SI29" || norm == "SI",
        EvidenceNucleus::Other(s) => s.eq_ignore_ascii_case(raw.trim()),
    }
}

pub(crate) fn normalize_spectrum_1d(spec: &DossierSpectrum1D) -> Option<NormalizedSpectrum1D> {
    let n = spec.ppm.len().min(spec.observed.len());
    if n == 0 {
        return None;
    }
    let has_fit_arr = spec.fitted.len() == spec.ppm.len();
    let has_explicit_res = spec.residual.len() == spec.ppm.len();
    let compute_res = !has_explicit_res && has_fit_arr;

    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let ppm = spec.ppm[i];
        let obs = spec.observed[i];
        if !ppm.is_finite() || !obs.is_finite() {
            continue;
        }
        let fit = if has_fit_arr && spec.fitted[i].is_finite() {
            Some(spec.fitted[i])
        } else {
            None
        };
        let res = if has_explicit_res && spec.residual[i].is_finite() {
            Some(spec.residual[i])
        } else if compute_res {
            fit.map(|f| f - obs)
        } else {
            None
        };
        samples.push(NormalizedSample1D { ppm, obs, fit, res });
    }
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
    let ppm_hi = samples[0].ppm;
    let ppm_lo = samples[samples.len() - 1].ppm;
    let has_fit = samples.iter().any(|s| s.fit.is_some());
    let has_res = samples.iter().any(|s| s.res.is_some());
    Some(NormalizedSpectrum1D {
        id: spec.id.clone(),
        label: spec.label.clone(),
        nucleus: spec.nucleus.clone(),
        samples,
        has_fit,
        has_res,
        ppm_lo,
        ppm_hi,
    })
}

/// Peak-preserving min/max decimation for dense 1D traces so large spectra stay lightweight
/// without losing sharp multiplet maxima or negative residual excursions.
pub(crate) fn decimate_samples_peak_preserving(
    samples: &[NormalizedSample1D],
    max_points: usize,
) -> Vec<NormalizedSample1D> {
    if samples.len() <= max_points || max_points < 8 {
        return samples.to_vec();
    }
    let buckets = (max_points / 2).max(2);
    let n = samples.len();
    let mut out = Vec::with_capacity(buckets * 2 + 2);
    for b in 0..buckets {
        let start = (b * n) / buckets;
        let end = (((b + 1) * n) / buckets).min(n);
        if start >= end {
            continue;
        }
        let mut min_idx = start;
        let mut max_idx = start;
        let mut min_val = samples[start].obs;
        let mut max_val = samples[start].obs;
        for (idx, s) in samples.iter().enumerate().take(end).skip(start) {
            let v = s.obs;
            if v < min_val {
                min_val = v;
                min_idx = idx;
            }
            if v > max_val {
                max_val = v;
                max_idx = idx;
            }
        }
        if min_idx == max_idx {
            out.push(samples[min_idx].clone());
        } else if min_idx < max_idx {
            out.push(samples[min_idx].clone());
            out.push(samples[max_idx].clone());
        } else {
            out.push(samples[max_idx].clone());
            out.push(samples[min_idx].clone());
        }
    }
    out
}

pub(crate) fn resolve_dossier_context(input: &AssignmentDossierInput) -> ResolvedDossierContext {
    let validation_errors = match input.validate() {
        Ok(()) => Vec::new(),
        Err(errs) => errs,
    };

    let ev = &input.evidence;
    let scene = input.resolved_structure_scene();

    let (computed_formula, computed_mw, canonical_smiles) = if let Some(ref mol) = input.molecule {
        let analyt = AnalytMol::from(mol);
        let (f, mw) = match compute_phys_chem_props(&analyt) {
            Ok(p) => (Some(p.formula), Some(p.molecular_weight)),
            Err(_) => (None, None),
        };
        let smi = ev
            .canonical_smiles
            .clone()
            .or_else(|| Some(write_canonical_smiles(mol)));
        (f, mw, smi)
    } else {
        (None, None, ev.canonical_smiles.clone())
    };

    // Index swap sets
    let mut swap_res_ids: BTreeSet<String> = BTreeSet::new();
    let mut swap_target_ids: BTreeSet<String> = BTreeSet::new();
    for alt in &ev.alternative_sets {
        for cand in &alt.candidates {
            for p in &cand.pairings {
                swap_res_ids.insert(p.resonance_id.clone());
                swap_target_ids.insert(p.target_id.clone());
            }
        }
    }

    // Index targets -> atoms & atoms -> targets
    let mut target_to_atoms: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut atom_to_targets: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for tgt in &ev.targets {
        let mut atoms = tgt.atom_indices.clone();
        atoms.sort_unstable();
        atoms.dedup();
        for &ai in &atoms {
            atom_to_targets
                .entry(ai)
                .or_default()
                .insert(tgt.id.clone());
        }
        target_to_atoms.insert(tgt.id.clone(), atoms);
    }

    // Symmetric observation <-> resonance map
    let mut obs_to_res: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut res_to_obs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for obs in &ev.observations {
        for rid in &obs.assigned_resonance_ids {
            obs_to_res
                .entry(obs.id.clone())
                .or_default()
                .insert(rid.clone());
            res_to_obs
                .entry(rid.clone())
                .or_default()
                .insert(obs.id.clone());
        }
    }
    for res in &ev.resonances {
        for oid in &res.observation_ids {
            obs_to_res
                .entry(oid.clone())
                .or_default()
                .insert(res.id.clone());
            res_to_obs
                .entry(res.id.clone())
                .or_default()
                .insert(oid.clone());
        }
    }

    // Resonance <-> Target links (direct + swap sets)
    let mut res_to_targets_set: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut target_to_res_set: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut res_badge: BTreeMap<String, DossierAssignmentBadge> = BTreeMap::new();
    let mut target_badge: BTreeMap<String, DossierAssignmentBadge> = BTreeMap::new();

    for link in &ev.links {
        res_to_targets_set
            .entry(link.resonance_id.clone())
            .or_default()
            .insert(link.target_id.clone());
        target_to_res_set
            .entry(link.target_id.clone())
            .or_default()
            .insert(link.resonance_id.clone());
        let b = match link.mode {
            AssignmentMode::Exact if link.locked => DossierAssignmentBadge::ExactLocked,
            AssignmentMode::Exact => DossierAssignmentBadge::Exact,
            AssignmentMode::Collective => DossierAssignmentBadge::Collective,
            AssignmentMode::Ambiguous => DossierAssignmentBadge::Ambiguous,
        };
        res_badge
            .entry(link.resonance_id.clone())
            .and_modify(|cur| *cur = cur.combine(b))
            .or_insert(b);
        target_badge
            .entry(link.target_id.clone())
            .and_modify(|cur| *cur = cur.combine(b))
            .or_insert(b);
    }
    for alt in &ev.alternative_sets {
        for cand in &alt.candidates {
            for p in &cand.pairings {
                res_to_targets_set
                    .entry(p.resonance_id.clone())
                    .or_default()
                    .insert(p.target_id.clone());
                target_to_res_set
                    .entry(p.target_id.clone())
                    .or_default()
                    .insert(p.resonance_id.clone());
                res_badge
                    .entry(p.resonance_id.clone())
                    .and_modify(|cur| *cur = cur.combine(DossierAssignmentBadge::SwapSet))
                    .or_insert(DossierAssignmentBadge::SwapSet);
                target_badge
                    .entry(p.target_id.clone())
                    .and_modify(|cur| *cur = cur.combine(DossierAssignmentBadge::SwapSet))
                    .or_insert(DossierAssignmentBadge::SwapSet);
            }
        }
    }

    let mut res_to_targets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut res_to_atoms: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (rid, tids) in &res_to_targets_set {
        let tv: Vec<String> = tids.iter().cloned().collect();
        let mut aset = BTreeSet::new();
        for tid in &tv {
            if let Some(atoms) = target_to_atoms.get(tid) {
                aset.extend(atoms.iter().copied());
            }
        }
        res_to_atoms.insert(rid.clone(), aset.into_iter().collect());
        res_to_targets.insert(rid.clone(), tv);
    }
    let target_to_res: BTreeMap<String, Vec<String>> = target_to_res_set
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect();

    // Identify 2D observations
    let obs_2d_raw: Vec<&SpectralObservation> = ev
        .observations
        .iter()
        .filter(|o| matches!(o.anchor, SpectralAnchor::CrossPeak2D { .. }))
        .collect();
    let obs_2d_id_set: BTreeSet<String> = obs_2d_raw.iter().map(|o| o.id.clone()).collect();

    // Resolve multiplets + bidirectional propagation
    let mut resolved_multiplets: Vec<ResolvedMultiplet> =
        Vec::with_capacity(input.multiplets.len());
    let mut obs_to_mults: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut res_to_mults: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut target_to_mults: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut atom_to_mults: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();

    for m in &input.multiplets {
        let mut obs_ids = BTreeSet::new();
        if let Some(ref oid) = m.observation_id {
            obs_ids.insert(oid.clone());
        }
        let mut res_ids: BTreeSet<String> = m.resonance_ids.iter().cloned().collect();
        let mut tgt_ids: BTreeSet<String> = m.target_ids.iter().cloned().collect();
        let mut atom_idxs: BTreeSet<usize> = m.atom_indices.iter().copied().collect();

        // Fallback ppm match only when caller supplied zero explicit IDs/atoms
        if obs_ids.is_empty() && res_ids.is_empty() && tgt_ids.is_empty() && atom_idxs.is_empty() {
            let (lo, hi) = (m.lo_ppm.min(m.hi_ppm) - 0.02, m.lo_ppm.max(m.hi_ppm) + 0.02);
            for res in &ev.resonances {
                if nucleus_matches_str(&res.nucleus, &m.nucleus)
                    && res.shift_ppm >= lo
                    && res.shift_ppm <= hi
                {
                    res_ids.insert(res.id.clone());
                }
            }
        }

        // Propagate obs <-> res <-> targets <-> atoms
        for oid in obs_ids.iter().cloned().collect::<Vec<_>>() {
            if let Some(rset) = obs_to_res.get(&oid) {
                res_ids.extend(rset.iter().cloned());
            }
        }
        for &ai in &atom_idxs {
            if let Some(tset) = atom_to_targets.get(&ai) {
                tgt_ids.extend(tset.iter().cloned());
            }
        }
        for tid in tgt_ids.iter().cloned().collect::<Vec<_>>() {
            if let Some(rvec) = target_to_res.get(&tid) {
                res_ids.extend(rvec.iter().cloned());
            }
            if let Some(avec) = target_to_atoms.get(&tid) {
                atom_idxs.extend(avec.iter().copied());
            }
        }
        for rid in res_ids.iter().cloned().collect::<Vec<_>>() {
            if let Some(oset) = res_to_obs.get(&rid) {
                obs_ids.extend(oset.iter().cloned());
            }
            if let Some(tvec) = res_to_targets.get(&rid) {
                tgt_ids.extend(tvec.iter().cloned());
            }
            if let Some(avec) = res_to_atoms.get(&rid) {
                atom_idxs.extend(avec.iter().copied());
            }
        }

        let obs_2d_ids: Vec<String> = obs_ids
            .iter()
            .filter(|id| obs_2d_id_set.contains(*id))
            .cloned()
            .collect();

        let mut badge = DossierAssignmentBadge::Unassigned;
        for rid in &res_ids {
            if let Some(&b) = res_badge.get(rid) {
                badge = if badge == DossierAssignmentBadge::Unassigned {
                    b
                } else {
                    badge.combine(b)
                };
            }
        }
        for tid in &tgt_ids {
            if let Some(&b) = target_badge.get(tid) {
                badge = if badge == DossierAssignmentBadge::Unassigned {
                    b
                } else {
                    badge.combine(b)
                };
            }
        }
        if badge == DossierAssignmentBadge::Unassigned && !atom_idxs.is_empty() {
            badge = DossierAssignmentBadge::Provisional;
        }

        for oid in &obs_ids {
            obs_to_mults
                .entry(oid.clone())
                .or_default()
                .insert(m.id.clone());
        }
        for rid in &res_ids {
            res_to_mults
                .entry(rid.clone())
                .or_default()
                .insert(m.id.clone());
        }
        for tid in &tgt_ids {
            target_to_mults
                .entry(tid.clone())
                .or_default()
                .insert(m.id.clone());
        }
        for &ai in &atom_idxs {
            atom_to_mults.entry(ai).or_default().insert(m.id.clone());
        }

        resolved_multiplets.push(ResolvedMultiplet {
            data: m.clone(),
            resonance_ids: res_ids.into_iter().collect(),
            target_ids: tgt_ids.into_iter().collect(),
            atom_indices: atom_idxs.into_iter().collect(),
            obs_2d_ids,
            badge,
        });
    }

    // Resolve 2D observations
    let mut resolved_obs_2d = Vec::with_capacity(obs_2d_raw.len());
    let mut atom_to_obs2d: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for obs in obs_2d_raw {
        let SpectralAnchor::CrossPeak2D {
            f2_ppm,
            f1_ppm,
            f2_tol_ppm,
            f1_tol_ppm,
        } = obs.anchor
        else {
            continue;
        };
        let res_ids: Vec<String> = obs_to_res
            .get(&obs.id)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        let mut tgt_set = BTreeSet::new();
        let mut atom_set = BTreeSet::new();
        let mut mult_set = BTreeSet::new();
        let mut badge = DossierAssignmentBadge::Unassigned;

        if let Some(mset) = obs_to_mults.get(&obs.id) {
            mult_set.extend(mset.iter().cloned());
        }
        for rid in &res_ids {
            if let Some(tvec) = res_to_targets.get(rid) {
                tgt_set.extend(tvec.iter().cloned());
            }
            if let Some(avec) = res_to_atoms.get(rid) {
                atom_set.extend(avec.iter().copied());
            }
            if let Some(mset) = res_to_mults.get(rid) {
                mult_set.extend(mset.iter().cloned());
            }
            if let Some(&b) = res_badge.get(rid) {
                badge = if badge == DossierAssignmentBadge::Unassigned {
                    b
                } else {
                    badge.combine(b)
                };
            }
        }
        for &ai in &atom_set {
            atom_to_obs2d.entry(ai).or_default().insert(obs.id.clone());
        }
        let is_homonuclear = matches!(
            obs.experiment,
            ExperimentKind::Cosy | ExperimentKind::Noesy | ExperimentKind::Tocsy
        ) || (matches!(obs.experiment, ExperimentKind::Other(_))
            && f1_ppm <= 25.0);

        resolved_obs_2d.push(ResolvedObs2D {
            id: obs.id.clone(),
            experiment: obs.experiment.clone(),
            experiment_label: obs.experiment_label.clone(),
            f2_ppm,
            f1_ppm,
            f2_tol_ppm,
            f1_tol_ppm,
            is_homonuclear,
            resonance_ids: res_ids,
            target_ids: tgt_set.into_iter().collect(),
            atom_indices: atom_set.into_iter().collect(),
            multiplet_ids: mult_set.into_iter().collect(),
            badge,
            notes: obs.notes.clone(),
        });
    }

    // Build per-atom metadata across all molecule/scene/target atoms
    let n_scene_atoms = scene.as_ref().map(|s| s.atoms.len()).unwrap_or(0);
    let max_target_atom = atom_to_targets
        .keys()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let max_mult_atom = atom_to_mults
        .keys()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let total_atoms = n_scene_atoms.max(max_target_atom).max(max_mult_atom);

    let mut atom_meta = BTreeMap::new();
    for ai in 0..total_atoms {
        let tids: Vec<String> = atom_to_targets
            .get(&ai)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        let mut rset = BTreeSet::new();
        let mut mset = BTreeSet::new();
        let mut o2set = BTreeSet::new();
        let mut badge = DossierAssignmentBadge::Unassigned;

        if let Some(ms) = atom_to_mults.get(&ai) {
            mset.extend(ms.iter().cloned());
        }
        if let Some(o2s) = atom_to_obs2d.get(&ai) {
            o2set.extend(o2s.iter().cloned());
        }
        for tid in &tids {
            if let Some(rvec) = target_to_res.get(tid) {
                rset.extend(rvec.iter().cloned());
            }
            if let Some(ms) = target_to_mults.get(tid) {
                mset.extend(ms.iter().cloned());
            }
            if let Some(&b) = target_badge.get(tid) {
                badge = if badge == DossierAssignmentBadge::Unassigned {
                    b
                } else {
                    badge.combine(b)
                };
            }
        }
        if badge == DossierAssignmentBadge::Unassigned && !mset.is_empty() {
            badge = DossierAssignmentBadge::Provisional;
        }
        let target_labels: Vec<String> = tids
            .iter()
            .filter_map(|tid| {
                ev.targets
                    .iter()
                    .find(|t| &t.id == tid)
                    .map(|t| t.label.clone())
            })
            .collect();
        let summary_label = if target_labels.is_empty() {
            format!("Atom #{}", ai + 1)
        } else {
            target_labels.join(", ")
        };

        atom_meta.insert(
            ai,
            ResolvedAtomMeta {
                atom_idx: ai,
                target_ids: tids,
                resonance_ids: rset.into_iter().collect(),
                multiplet_ids: mset.into_iter().collect(),
                obs_2d_ids: o2set.into_iter().collect(),
                badge,
                summary_label,
            },
        );
    }

    // Resolve links table
    let res_map: BTreeMap<&str, &crate::evidence_graph::ResonanceEntity> =
        ev.resonances.iter().map(|r| (r.id.as_str(), r)).collect();
    let tgt_map: BTreeMap<&str, &crate::evidence_graph::MolecularTarget> =
        ev.targets.iter().map(|t| (t.id.as_str(), t)).collect();
    let mut link_meta = Vec::with_capacity(ev.links.len());
    for lnk in &ev.links {
        let res_opt = res_map.get(lnk.resonance_id.as_str()).copied();
        let tgt_opt = tgt_map.get(lnk.target_id.as_str()).copied();
        let mut badge = match lnk.mode {
            AssignmentMode::Exact if lnk.locked => DossierAssignmentBadge::ExactLocked,
            AssignmentMode::Exact => DossierAssignmentBadge::Exact,
            AssignmentMode::Collective => DossierAssignmentBadge::Collective,
            AssignmentMode::Ambiguous => DossierAssignmentBadge::Ambiguous,
        };
        if swap_res_ids.contains(&lnk.resonance_id) || swap_target_ids.contains(&lnk.target_id) {
            badge = badge.combine(DossierAssignmentBadge::SwapSet);
        }
        link_meta.push(ResolvedLinkMeta {
            id: lnk.id.clone(),
            resonance_id: lnk.resonance_id.clone(),
            resonance_label: res_opt
                .map(|r| r.label.clone())
                .unwrap_or_else(|| lnk.resonance_id.clone()),
            shift_ppm: res_opt.map(|r| r.shift_ppm),
            target_id: lnk.target_id.clone(),
            target_label: tgt_opt
                .map(|t| t.label.clone())
                .unwrap_or_else(|| lnk.target_id.clone()),
            atom_indices: tgt_opt.map(|t| t.atom_indices.clone()).unwrap_or_default(),
            confidence: lnk.confidence,
            badge,
            rationale: lnk.rationale.clone(),
        });
    }

    // Normalize 1D spectra (or synthesize overview from multiplet grids when spectra_1d is empty)
    let mut spectra_1d: Vec<NormalizedSpectrum1D> = input
        .spectra_1d
        .iter()
        .filter_map(normalize_spectrum_1d)
        .collect();
    if spectra_1d.is_empty() {
        if let Some(synth) = synthesize_overview_from_multiplets(&input.multiplets) {
            spectra_1d.push(synth);
        }
    }

    // Aggregate referencing audit records cleanly
    let mut referencing = input.referencing_audits.clone();
    let mut seen_ref_keys: BTreeSet<(String, String)> = referencing
        .iter()
        .map(|r| (r.source_id.clone(), r.reference_compound.clone()))
        .collect();
    for spec in &input.spectra_1d {
        if let Some(ref rf) = spec.referencing {
            let key = (spec.id.clone(), rf.reference_compound.clone());
            if seen_ref_keys.insert(key) {
                referencing.push(DossierReferencingRecord {
                    source_id: spec.id.clone(),
                    spectrum_label: spec.label.clone(),
                    nucleus: spec.nucleus.clone(),
                    reference_compound: rf.reference_compound.clone(),
                    f2_offset_ppm: rf.f2_offset_ppm,
                    f1_offset_ppm: rf.f1_offset_ppm,
                    verified: !rf.reference_compound.trim().is_empty(),
                    notes: rf.notes.clone(),
                });
            }
        }
    }
    for obs in &ev.observations {
        if let Some(ref rf) = obs.referencing {
            let key = (obs.experiment_label.clone(), rf.reference_compound.clone());
            if seen_ref_keys.insert(key) {
                referencing.push(DossierReferencingRecord {
                    source_id: obs.id.clone(),
                    spectrum_label: obs.experiment_label.clone(),
                    nucleus: experiment_short_name(&obs.experiment),
                    reference_compound: rf.reference_compound.clone(),
                    f2_offset_ppm: rf.f2_offset_ppm,
                    f1_offset_ppm: rf.f1_offset_ppm,
                    verified: !rf.reference_compound.trim().is_empty(),
                    notes: rf.notes.clone(),
                });
            }
        }
    }

    let unassigned_obs_ids: Vec<String> = ev
        .unassigned_observations()
        .into_iter()
        .map(|o| o.id.clone())
        .collect();

    ResolvedDossierContext {
        validation_errors,
        scene,
        computed_formula,
        computed_mw,
        canonical_smiles,
        spectra_1d,
        multiplets: resolved_multiplets,
        obs_2d: resolved_obs_2d,
        atom_meta,
        link_meta,
        referencing,
        unassigned_obs_ids,
        target_to_res,
        res_to_targets,
        res_to_atoms,
        swap_res_ids,
        swap_target_ids,
    }
}

fn synthesize_overview_from_multiplets(
    multiplets: &[QmMultipletFitResult],
) -> Option<NormalizedSpectrum1D> {
    let mut samples = Vec::new();
    let mut nucleus = String::from("1H");
    for m in multiplets {
        if m.ppm_grid.is_empty() || m.ppm_grid.len() != m.fit.fitted_trace.len() {
            continue;
        }
        nucleus = m.nucleus.clone();
        let has_obs = m.observed_trace.len() == m.ppm_grid.len();
        let has_res = m.fit.residual_trace.len() == m.ppm_grid.len();
        for i in 0..m.ppm_grid.len() {
            let ppm = m.ppm_grid[i];
            let fit_v = m.fit.fitted_trace[i];
            let obs_v = if has_obs { m.observed_trace[i] } else { fit_v };
            let res_v = if has_res {
                Some(m.fit.residual_trace[i])
            } else if has_obs {
                Some(fit_v - obs_v)
            } else {
                None
            };
            if ppm.is_finite() && obs_v.is_finite() && fit_v.is_finite() {
                samples.push(NormalizedSample1D {
                    ppm,
                    obs: obs_v,
                    fit: Some(fit_v),
                    res: res_v,
                });
            }
        }
    }
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
    let ppm_hi = samples[0].ppm;
    let ppm_lo = samples[samples.len() - 1].ppm;
    Some(NormalizedSpectrum1D {
        id: "qm_stitched_1d".to_string(),
        label: "QM Multiplet Traces".to_string(),
        nucleus,
        samples,
        has_fit: true,
        has_res: true,
        ppm_lo,
        ppm_hi,
    })
}

pub(crate) fn nice_ticks_generic(start: f64, end: f64, target_count: usize) -> (Vec<f64>, usize) {
    if !start.is_finite() || !end.is_finite() {
        return (Vec::new(), 1);
    }
    let lo = start.min(end);
    let hi = start.max(end);
    let span = hi - lo;
    if span <= 1e-12 {
        return (vec![lo], 2);
    }
    let raw_step = span / (target_count.max(2) as f64);
    let mag = 10.0_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let mult = if norm <= 1.2 {
        1.0
    } else if norm <= 2.4 {
        2.0
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    let step = mult * mag;
    let k0 = (lo / step - 1e-9).ceil() as i64;
    let k1 = (hi / step + 1e-9).floor() as i64;
    let mut ticks = Vec::new();
    if k1 >= k0 && (k1 - k0) <= 64 {
        for k in k0..=k1 {
            let mut v = (k as f64) * step;
            if v.abs() < 1e-12 {
                v = 0.0;
            }
            if v >= lo - 1e-9 * span && v <= hi + 1e-9 * span {
                ticks.push(v);
            }
        }
    }
    let decimals = if step >= 1.0 - 1e-9 {
        0
    } else if step >= 0.1 - 1e-9 {
        1
    } else if step >= 0.01 - 1e-9 {
        2
    } else {
        3
    };
    (ticks, decimals)
}

// ============================================================================
// 4. Interactive Self-Contained HTML5 + SVG Dossier Renderer
// ============================================================================

/// Render a portable, single-file, zero-CDN interactive HTML5 + inline SVG + vanilla JS
/// assignment dossier from [`AssignmentDossierInput`].
pub fn render_assignment_dossier_html(input: &AssignmentDossierInput) -> String {
    let ctx = resolve_dossier_context(input);

    let mut html = String::with_capacity(96 * 1024);
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str(&format!("<title>{}</title>\n", escape_html(&input.title)));
    html.push_str(DOSSIER_CSS);
    html.push_str("</head>\n<body>\n<div class=\"dossier-shell\">\n");

    // 1. Header & Metadata
    render_html_header(&mut html, input, &ctx);

    // 2. Integrity / Warning Banners (Swap Sets, Unassigned Residuals, Referencing, Validation)
    render_html_audit_banners(&mut html, input, &ctx);

    // 3. Executive KPI Cards + Active Selection Bar
    render_html_kpi_and_selection_bar(&mut html, input, &ctx);

    // 4. Main Coordinated Workbench Grid: 2D Structure + Zoomable 1D Spectrum/Residual
    html.push_str("<div class=\"workbench-grid\">\n");
    render_html_structure_panel(&mut html, input, &ctx);
    render_html_spectrum1d_panel(&mut html, input, &ctx);
    html.push_str("</div>\n");

    // 5. 2D Correlation Plot & Table (HSQC / HMBC / COSY / NOESY / TOCSY)
    render_html_correlations_2d_panel(&mut html, &ctx);

    // 6. Signed-J QM Multiplet Fit Table + Local Fit Sparkline Cards
    render_html_multiplets_panel(&mut html, &ctx);

    // 7. Evidence Links & Swap-Set Alternatives (`AssignmentAlternativeSet`)
    render_html_evidence_and_alternatives_panel(&mut html, input, &ctx);

    // 8. Referencing Audit + Unassigned Residual & Observation Audit
    render_html_referencing_and_residuals_panel(&mut html, input, &ctx);

    // 9. Footer
    html.push_str(&format!(
        "<footer class=\"dossier-footer\">Generated offline by <code>FERRIC</code> v{} &bull; Schema <code>{}</code> &bull; Zero-CDN self-contained HTML5/SVG dossier</footer>\n",
        escape_html(crate::VERSION),
        escape_html(&input.schema_version)
    ));
    html.push_str("</div>\n");

    // 10. Embedded JSON payload + Vanilla Inline JS Controller
    render_html_embedded_json_and_js(&mut html, input, &ctx);
    html.push_str("</body>\n</html>\n");
    html
}

/// Convenience wrapper delegating to [`crate::fig_pdf::render_assignment_dossier_pdf`].
pub fn render_assignment_dossier_pdf(input: &AssignmentDossierInput) -> Vec<u8> {
    crate::fig_pdf::render_assignment_dossier_pdf(input)
}

fn render_html_header(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    html.push_str("<header class=\"dossier-header\">\n<div class=\"header-main\">\n");
    html.push_str("<div class=\"eyebrow\">FERRIC Assignment Dossier &bull; Auditable Multi-Spectrum Report</div>\n");
    html.push_str(&format!("<h1>{}</h1>\n", escape_html(&input.title)));

    let mut pills = Vec::new();
    if let Some(ref s) = input.sample_name {
        if !s.trim().is_empty() {
            pills.push(format!(
                "Sample: <strong>{}</strong>",
                escape_html(s.trim())
            ));
        }
    }
    let formula_opt = input.formula.as_ref().or(ctx.computed_formula.as_ref());
    if let Some(f) = formula_opt {
        pills.push(format!("Formula: <strong>{}</strong>", escape_html(f)));
    }
    if let Some(mw) = ctx.computed_mw {
        pills.push(format!("MW: <strong>{mw:.2} g/mol</strong>"));
    }
    if let Some(ref solv) = input.solvent {
        if !solv.trim().is_empty() {
            pills.push(format!(
                "Solvent: <strong>{}</strong>",
                escape_html(solv.trim())
            ));
        }
    }
    if let Some(mhz) = input.spectrometer_mhz {
        pills.push(format!("Field: <strong>{mhz:.2} MHz</strong>"));
    }
    if let Some(ref ts) = input.generated_timestamp_utc {
        if !ts.trim().is_empty() {
            pills.push(format!("UTC: <code>{}</code>", escape_html(ts.trim())));
        }
    }
    if !pills.is_empty() {
        html.push_str(&format!(
            "<p class=\"subtitle\">{}</p>\n",
            pills.join(" &nbsp;&bull;&nbsp; ")
        ));
    }
    if let Some(ref smi) = ctx.canonical_smiles {
        if !smi.trim().is_empty() {
            html.push_str(&format!(
                "<p class=\"smiles-line\">SMILES: <code>{}</code></p>\n",
                escape_html(smi.trim())
            ));
        }
    }
    html.push_str("</div>\n<div class=\"header-status\">\n");
    let has_assignments =
        !input.evidence.observations.is_empty() || !input.evidence.links.is_empty();
    let n_provisional = ctx
        .multiplets
        .iter()
        .filter(|m| m.badge == DossierAssignmentBadge::Provisional)
        .count();
    if ctx.validation_errors.is_empty() {
        if has_assignments {
            html.push_str(
                "<span class=\"status-pill status-ok\">GRAPH INTEGRITY: VALIDATED</span>\n",
            );
        } else if n_provisional > 0 {
            let link_noun = if n_provisional == 1 { "link" } else { "links" };
            html.push_str(&format!(
                "<span class=\"status-pill status-provisional\">Graph valid &mdash; {n_provisional} provisional {link_noun} (unconfirmed)</span>\n"
            ));
        } else {
            html.push_str(
                "<span class=\"status-pill status-neutral\">Graph valid &mdash; 0 assignments</span>\n",
            );
        }
    } else {
        html.push_str(&format!(
            "<span class=\"status-pill status-warn\">INTEGRITY WARNINGS: {}</span>\n",
            ctx.validation_errors.len()
        ));
    }
    if !input.evidence.alternative_sets.is_empty() {
        html.push_str(&format!(
            "<span class=\"status-pill status-swap\">SWAP SETS: {}</span>\n",
            input.evidence.alternative_sets.len()
        ));
    }
    if !input.unassigned_residuals.is_empty() || !ctx.unassigned_obs_ids.is_empty() {
        html.push_str(&format!(
            "<span class=\"status-pill status-res\">UNASSIGNED AUDIT: {}</span>\n",
            input.unassigned_residuals.len() + ctx.unassigned_obs_ids.len()
        ));
    }
    html.push_str("</div>\n</header>\n");
}

fn render_html_audit_banners(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    if !ctx.validation_errors.is_empty() {
        html.push_str("<section class=\"audit-banner banner-danger\" id=\"banner-validation\">\n");
        html.push_str("<strong>Evidence Graph / Dossier Validation Alerts:</strong><ul>\n");
        for e in &ctx.validation_errors {
            html.push_str(&format!("<li>{}</li>\n", escape_html(e)));
        }
        html.push_str("</ul>\n</section>\n");
    }
    if !input.evidence.alternative_sets.is_empty() {
        html.push_str("<section class=\"audit-banner banner-swap\" id=\"banner-swap-sets\">\n");
        html.push_str(&format!(
            "<strong>Ambiguous / Mutually Exclusive Swap Sets Active ({}):</strong> Unresolved diastereotopic or regioisomeric pairings are preserved explicitly as mutually exclusive alternatives without overclaiming stereochemistry.\n",
            input.evidence.alternative_sets.len()
        ));
        html.push_str("</section>\n");
    }
    if !input.unassigned_residuals.is_empty() {
        html.push_str(
            "<section class=\"audit-banner banner-warn\" id=\"banner-unassigned-residuals\">\n",
        );
        html.push_str(&format!(
            "<strong>Unassigned Residual Signals Flagged ({} window(s)):</strong> Inspect the Unassigned Residual Audit below before finalizing assignment completeness.\n",
            input.unassigned_residuals.len()
        ));
        html.push_str("</section>\n");
    }
    if !input.notes.is_empty() {
        html.push_str("<section class=\"audit-banner banner-info\" id=\"banner-notes\">\n");
        html.push_str("<strong>Analyst Notes:</strong><ul>\n");
        for n in &input.notes {
            html.push_str(&format!("<li>{}</li>\n", escape_html(n)));
        }
        html.push_str("</ul>\n</section>\n");
    }
}

fn render_html_kpi_and_selection_bar(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    let ev = &input.evidence;
    let n_obs_2d = ctx.obs_2d.len();
    let n_obs_1d = ev.observations.len().saturating_sub(n_obs_2d);
    let n_exact = ev
        .links
        .iter()
        .filter(|l| l.mode == AssignmentMode::Exact)
        .count();
    let n_ambig = ev
        .links
        .iter()
        .filter(|l| l.mode != AssignmentMode::Exact)
        .count();

    let mean_r2 = if input.multiplets.is_empty() {
        None
    } else {
        let vals: Vec<f64> = input
            .multiplets
            .iter()
            .map(|m| m.fit.r_squared)
            .filter(|v| v.is_finite())
            .collect();
        (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / (vals.len() as f64))
    };

    let n_provisional = ctx
        .multiplets
        .iter()
        .filter(|m| m.badge == DossierAssignmentBadge::Provisional)
        .count();
    let n_1d_traces = ctx.spectra_1d.len();
    let n_locked = ev.links.iter().filter(|l| l.locked).count();

    html.push_str("<section class=\"kpi-grid\" id=\"section-kpis\">\n");
    if ev.observations.is_empty() && (n_1d_traces > 0 || !ctx.multiplets.is_empty()) {
        push_kpi(
            html,
            "Observations / Traces",
            &format!("{n_1d_traces} 1D / {n_obs_2d} 2D"),
            &format!(
                "{} multiplet signal(s), {} graph obs",
                ctx.multiplets.len(),
                ev.observations.len()
            ),
        );
    } else {
        push_kpi(
            html,
            "Observations",
            &format!(
                "{} ({} 1D / {} 2D)",
                ev.observations.len(),
                n_obs_1d,
                n_obs_2d
            ),
            &format!("{} resonances", ev.resonances.len()),
        );
    }
    if ev.links.is_empty() && ev.targets.is_empty() && n_provisional > 0 {
        let link_noun = if n_provisional == 1 { "link" } else { "links" };
        push_kpi(
            html,
            "Provisional Links",
            &format!("{n_provisional} signal {link_noun} ({n_locked} locked)"),
            &format!("{n_provisional} unconfirmed atom {link_noun}"),
        );
    } else {
        push_kpi(
            html,
            "Targets & Links",
            &format!("{} targets / {} links", ev.targets.len(), ev.links.len()),
            &format!("{n_exact} exact, {n_ambig} collective/ambig."),
        );
    }
    push_kpi(
        html,
        "QM Multiplet Fits",
        &format!("{}", input.multiplets.len()),
        &match mean_r2 {
            Some(r2) => format!("Mean R² = {r2:.4}"),
            None => "No QM fits attached".to_string(),
        },
    );
    push_kpi(
        html,
        "Swap Sets & Ambiguity",
        &format!("{} swap set(s)", ev.alternative_sets.len()),
        &format!(
            "{} res / {} targets in swap sets",
            ctx.swap_res_ids.len(),
            ctx.swap_target_ids.len()
        ),
    );
    push_kpi(
        html,
        "Referencing Audit",
        &format!("{} record(s)", ctx.referencing.len()),
        if ctx.referencing.iter().all(|r| r.verified) && !ctx.referencing.is_empty() {
            "Verified chemical-shift ref"
        } else {
            "Check referencing table"
        },
    );
    push_kpi(
        html,
        "Unassigned Residuals",
        &format!("{}", input.unassigned_residuals.len()),
        &format!("{} unassigned obs", ctx.unassigned_obs_ids.len()),
    );
    html.push_str("</section>\n");

    html.push_str("<div class=\"selection-bar\" id=\"selection-bar\">\n");
    html.push_str("<span class=\"sel-title\">Correlation Focus:</span>\n");
    html.push_str("<span id=\"selection-summary\" class=\"sel-summary\">Click or hover any atom, 1D multiplet, 2D cross-peak, or evidence row to trace bidirectional links.</span>\n");
    html.push_str("<button type=\"button\" id=\"btn-clear-selection\" class=\"btn-mini\">Clear Selection (Esc)</button>\n");
    html.push_str("</div>\n");
}

fn push_kpi(html: &mut String, label: &str, value: &str, detail: &str) {
    html.push_str(&format!(
        "<div class=\"kpi-card\"><div class=\"kpi-label\">{}</div><div class=\"kpi-value\">{}</div><div class=\"kpi-detail\">{}</div></div>\n",
        escape_html(label),
        escape_html(value),
        escape_html(detail)
    ));
}

fn render_html_structure_panel(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    html.push_str("<section class=\"panel\" id=\"panel-structure\">\n");
    html.push_str("<div class=\"panel-head\">\n<div><h2>1. Interactive 2D Structure &amp; Atom Mapping</h2>\n");
    html.push_str("<p class=\"panel-caption\">Click or hover atoms to highlight correlated 1D multiplets, 2D cross-peaks, and swap-set alternatives.</p></div>\n");
    html.push_str("<div class=\"panel-controls\">\n<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-atom-numbers\" checked> Atom #</label>\n</div>\n</div>\n");

    html.push_str("<div class=\"structure-stage\">\n");
    if let Some(ref custom_svg) = input.structure_svg {
        if let Some(svg_payload) = extract_custom_svg_for_data_uri(custom_svg) {
            let b64 = crate::mcp::encode_base64(svg_payload.as_bytes());
            html.push_str("<div class=\"svg-wrap\" id=\"custom-structure-svg-wrap\">");
            html.push_str(&format!(
                "<img class=\"custom-structure-img\" alt=\"2D molecular structure\" src=\"data:image/svg+xml;base64,{b64}\" style=\"max-width:100%;height:auto;display:block;margin:0 auto;\">"
            ));
            html.push_str("</div>\n");
        } else {
            html.push_str(
                "<div class=\"empty-box\">Custom structure SVG could not be parsed.</div>\n",
            );
        }
    } else if let Some(ref scene) = ctx.scene {
        html.push_str("<div class=\"svg-wrap structure-svg-wrap\">");
        html.push_str(&render_interactive_structure_svg(scene, ctx));
        html.push_str("</div>\n");
    } else {
        html.push_str(
            "<div class=\"empty-box\">No 2D molecular structure or SVG provided.</div>\n",
        );
    }

    // Legend & target chips
    html.push_str("<div class=\"badge-legend\">\n");
    for badge in [
        DossierAssignmentBadge::ExactLocked,
        DossierAssignmentBadge::Exact,
        DossierAssignmentBadge::Collective,
        DossierAssignmentBadge::Ambiguous,
        DossierAssignmentBadge::SwapSet,
        DossierAssignmentBadge::Provisional,
        DossierAssignmentBadge::Unassigned,
    ] {
        html.push_str(&format!(
            "<span class=\"badge badge-{}\">{}</span>\n",
            badge.css_class(),
            escape_html(badge.label())
        ));
    }
    html.push_str("</div>\n");

    if !input.evidence.targets.is_empty() {
        html.push_str("<div class=\"target-chip-strip\">\n");
        for tgt in &input.evidence.targets {
            let mut b = DossierAssignmentBadge::Unassigned;
            for l in &input.evidence.links {
                if l.target_id == tgt.id {
                    let lb = match l.mode {
                        AssignmentMode::Exact if l.locked => DossierAssignmentBadge::ExactLocked,
                        AssignmentMode::Exact => DossierAssignmentBadge::Exact,
                        AssignmentMode::Collective => DossierAssignmentBadge::Collective,
                        AssignmentMode::Ambiguous => DossierAssignmentBadge::Ambiguous,
                    };
                    b = if b == DossierAssignmentBadge::Unassigned {
                        lb
                    } else {
                        b.combine(lb)
                    };
                }
            }
            if ctx.swap_target_ids.contains(&tgt.id) {
                b = b.combine(DossierAssignmentBadge::SwapSet);
            }
            html.push_str(&format!(
                "<button type=\"button\" class=\"target-chip corr-target\" data-target-id=\"{}\"><span class=\"dot\" style=\"background:{}\"></span>{}</button>\n",
                escape_html(&tgt.id),
                b.hex_color(),
                escape_html(&tgt.label)
            ));
        }
        html.push_str("</div>\n");
    }

    html.push_str("</div>\n</section>\n");
}

fn render_interactive_structure_svg(scene: &RenderScene, ctx: &ResolvedDossierContext) -> String {
    let mut style = DocumentStyle::from_preset(JournalStyle::Acs1996);
    style.color_by_element = true;
    style.background = None;
    style.export_padding_pt = 18.0;
    let compiled = compile_scene_primitives(scene, &style);
    let w = compiled.width_pt.max(60.0);
    let h = compiled.height_pt.max(60.0);
    let bl = style.bond_length_pt.max(2.0);

    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        "<svg id=\"dossier-structure-svg\" xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.2} {h:.2}\" width=\"100%\" stroke-linecap=\"round\" stroke-linejoin=\"round\" role=\"img\" aria-label=\"Interactive 2D chemical structure\">"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"#ffffff\"/>"
    );

    // 1. Precompute atom positions in compiled coordinates
    let atom_coords: Vec<(usize, [f64; 2])> = scene
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.is_multi_center())
        .map(|(i, a)| {
            (
                i,
                [
                    a.x * bl + compiled.shift_x_pt,
                    -a.y * bl + compiled.shift_y_pt,
                ],
            )
        })
        .collect();

    // 2. Status halos behind bonds/text
    svg.push_str("  <g id=\"structure-status-halos\">\n");
    for &(ai, pt) in &atom_coords {
        if let Some(meta) = ctx.atom_meta.get(&ai) {
            if meta.badge != DossierAssignmentBadge::Unassigned {
                let col = meta.badge.hex_color();
                let dash = if matches!(
                    meta.badge,
                    DossierAssignmentBadge::Ambiguous | DossierAssignmentBadge::SwapSet
                ) {
                    " stroke-dasharray=\"2.4,1.8\""
                } else {
                    ""
                };
                let _ = writeln!(
                    svg,
                    "    <circle class=\"atom-status-ring\" data-atom-idx=\"{ai}\" cx=\"{:.2}\" cy=\"{:.2}\" r=\"6.8\" fill=\"{col}\" fill-opacity=\"0.14\" stroke=\"{col}\" stroke-width=\"1.15\"{dash}/>",
                    pt[0], pt[1]
                );
            }
        }
    }
    svg.push_str("  </g>\n");

    // 3. Vector chemical primitives from clean-room chem_render compiler
    svg.push_str("  <g id=\"structure-geometry\">\n");
    for pr in &compiled.primitives {
        emit_svg_primitive(&mut svg, pr, &style);
    }
    svg.push_str("  </g>\n");

    // 4. Optional atom numbers (`#1, #2...` SDF numbering placed radially outward away from bonds)
    svg.push_str("  <g id=\"structure-atom-labels\">\n");
    for &(ai, pt) in &atom_coords {
        let a_ref = &scene.atoms[ai];
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut deg = 0usize;
        for bond in &scene.bonds {
            let nb = if bond.a == ai {
                Some(bond.b)
            } else if bond.b == ai {
                Some(bond.a)
            } else {
                None
            };
            if let Some(ni) = nb {
                if let Some(na) = scene.atoms.get(ni) {
                    if !na.is_multi_center() {
                        let dx = na.x - a_ref.x;
                        let dy = -(na.y - a_ref.y);
                        let len = (dx * dx + dy * dy).sqrt();
                        if len > 1e-6 {
                            sx += dx / len;
                            sy += dy / len;
                            deg += 1;
                        }
                    }
                }
            }
        }
        let (ux, uy) = if deg > 0 && (sx * sx + sy * sy) > 1e-4 {
            let norm = (sx * sx + sy * sy).sqrt();
            (-sx / norm, -sy / norm)
        } else {
            (0.65, -0.76)
        };
        let off_dist = if deg >= 2 { 8.4 } else { 7.4 };
        let lbl = format!("{}", ai + 1);
        let _ = writeln!(
            svg,
            "    <text class=\"atom-num-lbl\" x=\"{:.2}\" y=\"{:.2}\" font-family=\"Helvetica, Arial, sans-serif\" font-size=\"4.4\" font-weight=\"700\" fill=\"#475569\" paint-order=\"stroke\" stroke=\"#ffffff\" stroke-width=\"1.4\" dominant-baseline=\"middle\" text-anchor=\"middle\" pointer-events=\"none\">{lbl}</text>",
            pt[0] + ux * off_dist,
            pt[1] + uy * off_dist
        );
    }
    svg.push_str("  </g>\n");

    // 5. Interactive hit targets + active rings on top
    svg.push_str("  <g id=\"structure-hit-targets\">\n");
    for &(ai, pt) in &atom_coords {
        let sym = &scene.atoms[ai].label;
        let meta = ctx.atom_meta.get(&ai);
        let badge_lbl = meta.map(|m| m.badge.label()).unwrap_or("UNASSIGNED");
        let summary = meta
            .map(|m| m.summary_label.as_str())
            .unwrap_or("Unassigned");
        let tip = format!("Atom #{} ({sym}) | {summary} [{badge_lbl}]", ai + 1);
        let _ = writeln!(
            svg,
            "    <circle class=\"dossier-atom\" data-atom-idx=\"{ai}\" cx=\"{:.2}\" cy=\"{:.2}\" r=\"8.5\" fill=\"transparent\" stroke=\"transparent\" stroke-width=\"2.2\" style=\"cursor:pointer\"><title>{}</title></circle>",
            pt[0],
            pt[1],
            escape_html(&tip)
        );
    }
    svg.push_str("  </g>\n</svg>\n");
    svg
}

fn emit_svg_primitive(out: &mut String, pr: &VectorPrimitive, style: &DocumentStyle) {
    match pr {
        VectorPrimitive::Line {
            p1,
            p2,
            width_pt,
            color,
            dash_pt,
        } => {
            let dash = match dash_pt {
                Some([d1, d2]) => format!(" stroke-dasharray=\"{d1:.2},{d2:.2}\""),
                None => String::new(),
            };
            let _ = writeln!(
                out,
                "    <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{:.2}\"{dash}/>",
                p1[0],
                p1[1],
                p2[0],
                p2[1],
                color.to_svg_hex(),
                width_pt
            );
        }
        VectorPrimitive::Polygon {
            points,
            fill,
            stroke,
        } => {
            let pts = points
                .iter()
                .map(|p| format!("{:.2},{:.2}", p[0], p[1]))
                .collect::<Vec<_>>()
                .join(" ");
            let fill_attr = match fill {
                Some(c) if c.a > 0 => c.to_svg_hex(),
                _ => "none".to_string(),
            };
            let stroke_attr = match stroke {
                Some((sw, sc)) => {
                    format!(" stroke=\"{}\" stroke-width=\"{sw:.2}\"", sc.to_svg_hex())
                }
                None => " stroke=\"none\"".to_string(),
            };
            let _ = writeln!(
                out,
                "    <polygon points=\"{pts}\" fill=\"{fill_attr}\"{stroke_attr}/>"
            );
        }
        VectorPrimitive::Path {
            cmds,
            fill,
            stroke,
            dash_pt,
        } => {
            let mut d = String::new();
            for cmd in cmds {
                match *cmd {
                    PathCmd::MoveTo(x, y) => {
                        let _ = write!(d, "M {x:.2} {y:.2} ");
                    }
                    PathCmd::LineTo(x, y) => {
                        let _ = write!(d, "L {x:.2} {y:.2} ");
                    }
                    PathCmd::CubicTo(x1, y1, x2, y2, x, y) => {
                        let _ = write!(d, "C {x1:.2} {y1:.2} {x2:.2} {y2:.2} {x:.2} {y:.2} ");
                    }
                    PathCmd::Close => d.push_str("Z "),
                }
            }
            let fill_attr = match fill {
                Some(c) if c.a > 0 => c.to_svg_hex(),
                _ => "none".to_string(),
            };
            let stroke_attr = match stroke {
                Some((sw, sc)) => {
                    format!(" stroke=\"{}\" stroke-width=\"{sw:.2}\"", sc.to_svg_hex())
                }
                None => " stroke=\"none\"".to_string(),
            };
            let dash = match dash_pt {
                Some([d1, d2]) => format!(" stroke-dasharray=\"{d1:.2},{d2:.2}\""),
                None => String::new(),
            };
            let _ = writeln!(
                out,
                "    <path d=\"{}\" fill=\"{fill_attr}\"{stroke_attr}{dash}/>",
                d.trim()
            );
        }
        VectorPrimitive::Circle {
            center,
            radius_pt,
            fill,
            stroke,
            dash_pt,
        } => {
            let fill_attr = match fill {
                Some(c) if c.a > 0 => c.to_svg_hex(),
                _ => "none".to_string(),
            };
            let stroke_attr = match stroke {
                Some((sw, sc)) => {
                    format!(" stroke=\"{}\" stroke-width=\"{sw:.2}\"", sc.to_svg_hex())
                }
                None => " stroke=\"none\"".to_string(),
            };
            let dash = match dash_pt {
                Some([d1, d2]) => format!(" stroke-dasharray=\"{d1:.2},{d2:.2}\""),
                None => String::new(),
            };
            let _ = writeln!(
                out,
                "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{fill_attr}\"{stroke_attr}{dash}/>",
                center[0], center[1], radius_pt
            );
        }
        VectorPrimitive::Text {
            pos,
            text,
            font_size_pt,
            bold,
            italic,
            color,
        } => {
            let weight = if *bold { " font-weight=\"bold\"" } else { "" };
            let fstyle = if *italic {
                " font-style=\"italic\""
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "    <text x=\"{:.2}\" y=\"{:.2}\" font-family=\"{}, Helvetica, Arial, sans-serif\" font-size=\"{:.2}\" fill=\"{}\"{weight}{fstyle}>{}</text>",
                pos[0],
                pos[1],
                escape_html(&style.atom_label_font),
                font_size_pt,
                color.to_svg_hex(),
                escape_html(text)
            );
        }
    }
}

fn render_html_spectrum1d_panel(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    html.push_str("<section class=\"panel\" id=\"panel-spectrum1d\">\n");
    html.push_str("<div class=\"panel-head\">\n<div><h2>2. Zoomable 1D Spectrum, Fitted Model &amp; Residual</h2>\n");
    html.push_str("<p class=\"panel-caption\">Drag horizontally to zoom in, Shift+drag to pan, mouse-wheel to zoom around cursor, or double-click to reset.</p></div>\n");

    // Controls toolbar
    html.push_str("<div class=\"panel-controls\">\n");
    if ctx.spectra_1d.len() > 1 {
        html.push_str("<select id=\"sel-spectrum-1d\" class=\"ctrl-select\">\n");
        for (idx, sp) in ctx.spectra_1d.iter().enumerate() {
            html.push_str(&format!(
                "<option value=\"{idx}\">{} ({})</option>\n",
                escape_html(&sp.label),
                escape_html(&sp.nucleus)
            ));
        }
        html.push_str("</select>\n");
    }
    html.push_str("<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-layer-obs\" checked> Observed</label>\n");
    html.push_str("<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-layer-fit\" checked> Fitted</label>\n");
    html.push_str("<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-layer-res\" checked> Residual</label>\n");
    html.push_str("<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-layer-trn\" checked> Transitions</label>\n");
    html.push_str("<label class=\"chk-inline\"><input type=\"checkbox\" id=\"chk-layer-win\" checked> Unassigned</label>\n");
    html.push_str("<button type=\"button\" id=\"btn-zoom-in\" class=\"btn-mini\">+</button>\n");
    html.push_str(
        "<button type=\"button\" id=\"btn-zoom-out\" class=\"btn-mini\">&minus;</button>\n",
    );
    html.push_str(
        "<button type=\"button\" id=\"btn-zoom-reset\" class=\"btn-mini\">Reset</button>\n",
    );
    html.push_str("</div>\n</div>\n");

    html.push_str("<div class=\"spec-readout\" id=\"spec1d-readout\">Hover spectrum to inspect &delta; (ppm) &bull; Observed / Fitted / Residual</div>\n");

    let has_any_assignment = !input.evidence.links.is_empty()
        || input
            .evidence
            .observations
            .iter()
            .any(|o| !o.assigned_resonance_ids.is_empty());
    let suppress_per_peak_unassigned =
        !has_any_assignment && !input.unassigned_residuals.is_empty();
    if suppress_per_peak_unassigned {
        html.push_str(&format!(
            "<div class=\"audit-banner banner-warn\" style=\"margin-bottom:8px;\"><strong>Unassigned Spectrum ({} unresolved signal windows):</strong> Per-peak yellow overlays are collapsed until at least one resonance assignment is linked.</div>\n",
            input.unassigned_residuals.len()
        ));
    }

    if let Some(first_spec) = ctx.spectra_1d.first() {
        html.push_str("<div class=\"svg-wrap\">");
        html.push_str(&render_initial_spectrum1d_svg(
            first_spec,
            &ctx.multiplets,
            &input.unassigned_residuals,
            suppress_per_peak_unassigned,
        ));
        html.push_str("</div>\n");
    } else {
        html.push_str("<div class=\"empty-box\">No 1D spectral trace or fitted multiplet grid provided.</div>\n");
    }
    html.push_str("</section>\n");
}

fn render_initial_spectrum1d_svg(
    spec: &NormalizedSpectrum1D,
    multiplets: &[ResolvedMultiplet],
    residuals: &[UnassignedResidualWindow],
    suppress_per_peak_unassigned: bool,
) -> String {
    let w = 820.0_f64;
    let h = 340.0_f64;
    let pad_l = 52.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 18.0_f64;
    let plot_w = w - pad_l - pad_r;

    let main_y0 = pad_t;
    let main_y1 = 216.0_f64;
    let res_y0 = 232.0_f64;
    let res_y1 = 304.0_f64;

    let dec = decimate_samples_peak_preserving(&spec.samples, 1600);
    let hi_ppm = spec.ppm_hi;
    let lo_ppm = spec.ppm_lo;
    let span = (hi_ppm - lo_ppm).max(1e-6);

    let map_x = |ppm: f64| -> f64 { pad_l + ((hi_ppm - ppm) / span).clamp(0.0, 1.0) * plot_w };

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut res_max = 1e-9_f64;
    for s in &dec {
        y_min = y_min.min(s.obs);
        y_max = y_max.max(s.obs);
        if let Some(f) = s.fit {
            y_min = y_min.min(f);
            y_max = y_max.max(f);
        }
        if let Some(r) = s.res {
            res_max = res_max.max(r.abs());
        }
    }
    if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -0.1;
        y_max = 1.0;
    }
    let y_pad = 0.08 * (y_max - y_min).max(1e-6);
    let y_lo = y_min - 0.5 * y_pad;
    let y_hi = y_max + y_pad;
    let map_main_y = |v: f64| -> f64 {
        let t = ((v - y_lo) / (y_hi - y_lo).max(1e-12)).clamp(0.0, 1.0);
        main_y1 - t * (main_y1 - main_y0)
    };
    let res_lim = (res_max * 1.15).max(1e-6);
    let map_res_y = |v: f64| -> f64 {
        let mid = 0.5 * (res_y0 + res_y1);
        let half = 0.5 * (res_y1 - res_y0);
        mid - (v / res_lim).clamp(-1.0, 1.0) * half
    };

    let mut svg = String::with_capacity(24_576);
    let _ = writeln!(
        svg,
        "<svg id=\"dossier-spec1d-svg\" xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"100%\" role=\"img\" aria-label=\"Interactive 1D NMR spectrum and residual\">"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w:.0}\" height=\"{h:.0}\" fill=\"#ffffff\"/>"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"{pad_l:.1}\" y=\"{main_y0:.1}\" width=\"{plot_w:.1}\" height=\"{:.1}\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>",
        main_y1 - main_y0
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"{pad_l:.1}\" y=\"{res_y0:.1}\" width=\"{plot_w:.1}\" height=\"{:.1}\" fill=\"#fffafa\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>",
        res_y1 - res_y0
    );

    // Zero baseline for residual
    let res_zero = 0.5 * (res_y0 + res_y1);
    let _ = writeln!(
        svg,
        "  <line x1=\"{pad_l:.1}\" y1=\"{res_zero:.1}\" x2=\"{:.1}\" y2=\"{res_zero:.1}\" stroke=\"#94a3b8\" stroke-width=\"0.9\" stroke-dasharray=\"3,2\"/>",
        pad_l + plot_w
    );

    // Unassigned residual bands (suppressed into a single banner when nothing is assigned yet)
    svg.push_str("  <g id=\"spec1d-unassigned-bands\">\n");
    if !suppress_per_peak_unassigned {
        for win in residuals {
            if win.hi_ppm < lo_ppm || win.lo_ppm > hi_ppm {
                continue;
            }
            let x0 = map_x(win.hi_ppm.min(hi_ppm));
            let x1 = map_x(win.lo_ppm.max(lo_ppm));
            let bw = (x1 - x0).max(4.0);
            let _ = writeln!(
                svg,
                "    <rect class=\"residual-band\" data-residual-id=\"{}\" x=\"{x0:.2}\" y=\"{main_y0:.1}\" width=\"{bw:.2}\" height=\"{:.1}\" fill=\"#fef3c7\" fill-opacity=\"0.6\" stroke=\"#d97706\" stroke-width=\"1\" stroke-dasharray=\"3,2\"><title>{}: {:.3}-{:.3} ppm (max |res|={:.3e})</title></rect>",
                escape_html(&win.id),
                res_y1 - main_y0,
                escape_html(&win.id),
                win.lo_ppm,
                win.hi_ppm,
                win.max_abs_residual
            );
        }
    }
    svg.push_str("  </g>\n");

    // Multiplet bands
    svg.push_str("  <g id=\"spec1d-multiplet-bands\">\n");
    for m in multiplets {
        if m.data.hi_ppm < lo_ppm || m.data.lo_ppm > hi_ppm {
            continue;
        }
        let x0 = map_x(m.data.hi_ppm.min(hi_ppm));
        let x1 = map_x(m.data.lo_ppm.max(lo_ppm));
        let bw = (x1 - x0).max(6.0);
        let col = m.badge.hex_color();
        let _ = writeln!(
            svg,
            "    <rect class=\"multiplet-band\" data-multiplet-id=\"{}\" x=\"{x0:.2}\" y=\"{main_y0:.1}\" width=\"{bw:.2}\" height=\"{:.1}\" fill=\"{col}\" fill-opacity=\"0.12\" stroke=\"{col}\" stroke-width=\"1\" style=\"cursor:pointer\"><title>{} ({:.3}-{:.3} ppm, R²={:.4})</title></rect>",
            escape_html(&m.data.id),
            main_y1 - main_y0,
            escape_html(&m.data.label),
            m.data.lo_ppm,
            m.data.hi_ppm,
            m.data.fit.r_squared
        );
    }
    svg.push_str("  </g>\n");

    // QM transition stick lines
    svg.push_str("  <g id=\"spec1d-transitions\">\n");
    for m in multiplets {
        let max_int = m
            .data
            .fit
            .transitions
            .iter()
            .map(|t| t.intensity.abs())
            .fold(0.0_f64, f64::max);
        if max_int <= 1e-12 {
            continue;
        }
        let col = m.badge.hex_color();
        let base_y = map_main_y(0.0_f64.clamp(y_lo, y_hi));
        for tr in &m.data.fit.transitions {
            if !tr.shift_ppm.is_finite() || tr.shift_ppm < lo_ppm || tr.shift_ppm > hi_ppm {
                continue;
            }
            let tx = map_x(tr.shift_ppm);
            let frac = (tr.intensity.abs() / max_int).clamp(0.0, 1.0);
            let top_y = base_y - frac * (base_y - main_y0) * 0.45;
            let _ = writeln!(
                svg,
                "    <line x1=\"{tx:.2}\" y1=\"{base_y:.2}\" x2=\"{tx:.2}\" y2=\"{top_y:.2}\" stroke=\"{col}\" stroke-width=\"0.9\" stroke-opacity=\"0.65\"/>"
            );
        }
    }
    svg.push_str("  </g>\n");

    // X ticks
    let (ticks, dec_prec) = nice_ticks_generic(lo_ppm, hi_ppm, 8);
    svg.push_str("  <g id=\"spec1d-ticks\">\n");
    for xt in ticks {
        let px = map_x(xt);
        let _ = writeln!(
            svg,
            "    <line x1=\"{px:.2}\" y1=\"{main_y0:.1}\" x2=\"{px:.2}\" y2=\"{res_y1:.1}\" stroke=\"#e2e8f0\" stroke-width=\"0.8\"/>\n    <text x=\"{px:.2}\" y=\"{:.1}\" font-size=\"10\" fill=\"#475569\" text-anchor=\"middle\">{:.prec$}</text>",
            res_y1 + 13.0,
            xt,
            prec = dec_prec
        );
    }
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10.5\" font-weight=\"600\" fill=\"#334155\" text-anchor=\"middle\">{} &delta; (ppm)</text>",
        pad_l + 0.5 * plot_w,
        h - 7.0,
        escape_html(&spec.nucleus)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"14\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"600\" fill=\"#334155\" transform=\"rotate(-90 14 {:.1})\" text-anchor=\"middle\">Intensity</text>",
        0.5 * (main_y0 + main_y1),
        0.5 * (main_y0 + main_y1)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"14\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"600\" fill=\"#b91c1c\" transform=\"rotate(-90 14 {:.1})\" text-anchor=\"middle\">Residual</text>",
        0.5 * (res_y0 + res_y1),
        0.5 * (res_y0 + res_y1)
    );
    svg.push_str("  </g>\n");

    // Traces
    let mut obs_path = String::with_capacity(dec.len() * 14);
    let mut fit_path = String::with_capacity(dec.len() * 14);
    let mut res_path = String::with_capacity(dec.len() * 14);
    for (i, s) in dec.iter().enumerate() {
        let px = map_x(s.ppm);
        let py = map_main_y(s.obs);
        let cmd = if i == 0 { 'M' } else { 'L' };
        let _ = write!(obs_path, "{cmd}{px:.2},{py:.2} ");
        if let Some(f) = s.fit {
            let fy = map_main_y(f);
            let fcmd = if fit_path.is_empty() { 'M' } else { 'L' };
            let _ = write!(fit_path, "{fcmd}{px:.2},{fy:.2} ");
        }
        if let Some(r) = s.res {
            let ry = map_res_y(r);
            let rcmd = if res_path.is_empty() { 'M' } else { 'L' };
            let _ = write!(res_path, "{rcmd}{px:.2},{ry:.2} ");
        }
    }
    svg.push_str("  <g id=\"spec1d-traces\">\n");
    if !obs_path.is_empty() {
        let _ = writeln!(
            svg,
            "    <path id=\"trace-obs\" d=\"{}\" fill=\"none\" stroke=\"#0f172a\" stroke-width=\"1.25\"/>",
            obs_path.trim()
        );
    }
    if !fit_path.is_empty() {
        let _ = writeln!(
            svg,
            "    <path id=\"trace-fit\" d=\"{}\" fill=\"none\" stroke=\"#0284c7\" stroke-width=\"1.25\" stroke-opacity=\"0.9\"/>",
            fit_path.trim()
        );
    }
    if !res_path.is_empty() {
        let _ = writeln!(
            svg,
            "    <path id=\"trace-res\" d=\"{}\" fill=\"none\" stroke=\"#dc2626\" stroke-width=\"1.1\"/>",
            res_path.trim()
        );
    }
    svg.push_str("  </g>\n");

    // Interactive zoom brush & hover crosshair placeholders
    svg.push_str("  <rect id=\"spec1d-zoom-brush\" x=\"0\" y=\"0\" width=\"0\" height=\"0\" fill=\"#0284c7\" fill-opacity=\"0.16\" stroke=\"#0284c7\" stroke-width=\"1\" visibility=\"hidden\"/>\n");
    svg.push_str("  <line id=\"spec1d-cursor-line\" x1=\"0\" y1=\"18\" x2=\"0\" y2=\"304\" stroke=\"#475569\" stroke-width=\"0.9\" stroke-dasharray=\"2,2\" visibility=\"hidden\"/>\n");
    svg.push_str("</svg>\n");
    svg
}

fn render_html_correlations_2d_panel(html: &mut String, ctx: &ResolvedDossierContext) {
    html.push_str("<section class=\"panel\" id=\"panel-corr2d\">\n");
    html.push_str("<div class=\"panel-head\"><div><h2>3. Cross-Spectrum 2D Correlations (HSQC / HMBC / COSY / NOESY / TOCSY)</h2>\n");
    html.push_str("<p class=\"panel-caption\">Anchored <code>CrossPeak2D</code> coordinates coupled bidirectionally with structure atoms and 1D multiplets.</p></div></div>\n");

    if ctx.obs_2d.is_empty() {
        html.push_str("<div class=\"empty-box\">No 2D <code>CrossPeak2D</code> observations present in EvidenceGraph.</div>\n");
        html.push_str("</section>\n");
        return;
    }

    let hetero: Vec<&ResolvedObs2D> = ctx.obs_2d.iter().filter(|o| !o.is_homonuclear).collect();
    let homo: Vec<&ResolvedObs2D> = ctx.obs_2d.iter().filter(|o| o.is_homonuclear).collect();

    html.push_str("<div class=\"corr2d-grid\">\n");
    if !hetero.is_empty() {
        html.push_str("<div class=\"svg-wrap\">");
        html.push_str(&render_corr2d_svg(
            "dossier-corr2d-hetero-svg",
            "Heteronuclear 2D (1H F2 vs 13C/15N F1)",
            "F2 1H (ppm)",
            "F1 X (ppm)",
            &hetero,
            false,
        ));
        html.push_str("</div>\n");
    }
    if !homo.is_empty() {
        html.push_str("<div class=\"svg-wrap\">");
        html.push_str(&render_corr2d_svg(
            "dossier-corr2d-homo-svg",
            "Homonuclear 2D (1H F2 vs 1H F1)",
            "F2 1H (ppm)",
            "F1 1H (ppm)",
            &homo,
            true,
        ));
        html.push_str("</div>\n");
    }
    html.push_str("</div>\n");

    html.push_str("<div class=\"table-scroll\" style=\"margin-top:12px;\">\n<table class=\"dossier-table\">\n<thead><tr><th>Obs ID</th><th>Experiment</th><th>F2 (ppm)</th><th>F1 (ppm)</th><th>Resonances</th><th>Targets / Atoms</th><th>Status</th><th>Notes</th></tr></thead>\n<tbody>\n");
    for o in &ctx.obs_2d {
        let exp_name = experiment_short_name(&o.experiment);
        let atom_str = if o.atom_indices.is_empty() {
            "\u{2014}".to_string()
        } else {
            o.atom_indices
                .iter()
                .map(|i| format!("#{}", i + 1))
                .collect::<Vec<_>>()
                .join(", ")
        };
        html.push_str(&format!(
            "<tr class=\"corr-row\" data-obs2d-id=\"{}\" style=\"cursor:pointer\"><td><code>{}</code></td><td><strong>{}</strong> <span class=\"muted\">({})</span></td><td>{:.3}</td><td>{:.2}</td><td>{}</td><td>{}</td><td><span class=\"badge badge-{}\">{}</span></td><td>{}</td></tr>\n",
            escape_html(&o.id),
            escape_html(&o.id),
            escape_html(&exp_name),
            escape_html(&o.experiment_label),
            o.f2_ppm,
            o.f1_ppm,
            escape_html(&o.resonance_ids.join(", ")),
            escape_html(&atom_str),
            o.badge.css_class(),
            escape_html(o.badge.label()),
            escape_html(&o.notes)
        ));
    }
    html.push_str("</tbody>\n</table>\n</div>\n</section>\n");
}

fn experiment_color(kind: &ExperimentKind) -> &'static str {
    match kind {
        ExperimentKind::Hsqc => "#0284c7",
        ExperimentKind::Hmbc => "#7c3aed",
        ExperimentKind::Cosy => "#059669",
        ExperimentKind::Noesy => "#dc2626",
        ExperimentKind::Tocsy => "#d97706",
        _ => "#334155",
    }
}

fn render_corr2d_svg(
    svg_id: &str,
    title: &str,
    x_label: &str,
    y_label: &str,
    peaks: &[&ResolvedObs2D],
    draw_diagonal: bool,
) -> String {
    let w = 480.0_f64;
    let h = 290.0_f64;
    let pad_l = 52.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 28.0_f64;
    let pad_b = 36.0_f64;
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;

    let mut f2_min = f64::INFINITY;
    let mut f2_max = f64::NEG_INFINITY;
    let mut f1_min = f64::INFINITY;
    let mut f1_max = f64::NEG_INFINITY;
    for p in peaks {
        f2_min = f2_min.min(p.f2_ppm - p.f2_tol_ppm);
        f2_max = f2_max.max(p.f2_ppm + p.f2_tol_ppm);
        f1_min = f1_min.min(p.f1_ppm - p.f1_tol_ppm);
        f1_max = f1_max.max(p.f1_ppm + p.f1_tol_ppm);
    }
    if draw_diagonal {
        let lo = f2_min.min(f1_min);
        let hi = f2_max.max(f1_max);
        f2_min = lo;
        f1_min = lo;
        f2_max = hi;
        f1_max = hi;
    }
    let f2_pad = ((f2_max - f2_min) * 0.14).max(0.4);
    let f1_pad = ((f1_max - f1_min) * 0.14).max(if draw_diagonal { 0.4 } else { 5.0 });
    let x_lo = f2_min - f2_pad;
    let x_hi = f2_max + f2_pad;
    let y_lo = f1_min - f1_pad;
    let y_hi = f1_max + f1_pad;

    let map_x = |f2: f64| -> f64 { pad_l + ((x_hi - f2) / (x_hi - x_lo).max(1e-6)) * pw };
    let map_y = |f1: f64| -> f64 { pad_t + ((y_hi - f1) / (y_hi - y_lo).max(1e-6)) * ph };

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        "<svg id=\"{}\" class=\"corr2d-svg\" xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"100%\" role=\"img\" aria-label=\"{}\">",
        escape_html(svg_id),
        escape_html(title)
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w:.0}\" height=\"{h:.0}\" fill=\"#ffffff\"/>\n  <text x=\"{pad_l:.1}\" y=\"17\" font-size=\"11\" font-weight=\"700\" fill=\"#0f172a\">{}</text>\n  <rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{pw:.1}\" height=\"{ph:.1}\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>",
        escape_html(title)
    );

    let (xt, xdec) = nice_ticks_generic(x_lo, x_hi, 6);
    for v in xt {
        let px = map_x(v);
        let _ = writeln!(
            svg,
            "  <line x1=\"{px:.1}\" y1=\"{pad_t:.1}\" x2=\"{px:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"0.8\"/>\n  <text x=\"{px:.1}\" y=\"{:.1}\" font-size=\"9.5\" fill=\"#64748b\" text-anchor=\"middle\">{v:.prec$}</text>",
            pad_t + ph,
            pad_t + ph + 13.0,
            prec = xdec
        );
    }
    let (yt, ydec) = nice_ticks_generic(y_lo, y_hi, 5);
    for v in yt {
        let py = map_y(v);
        let _ = writeln!(
            svg,
            "  <line x1=\"{pad_l:.1}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#e2e8f0\" stroke-width=\"0.8\"/>\n  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" fill=\"#64748b\" text-anchor=\"end\">{v:.prec$}</text>",
            pad_l + pw,
            pad_l - 5.0,
            py + 3.0,
            prec = ydec
        );
    }

    if draw_diagonal {
        let _ = writeln!(
            svg,
            "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#94a3b8\" stroke-width=\"1\" stroke-dasharray=\"4,3\"/>",
            map_x(x_hi),
            map_y(y_hi),
            map_x(x_lo),
            map_y(y_lo)
        );
    }

    for p in peaks {
        let cx = map_x(p.f2_ppm);
        let cy = map_y(p.f1_ppm);
        let rx = ((p.f2_tol_ppm / (x_hi - x_lo).max(1e-6)) * pw).clamp(3.0, 20.0);
        let ry = ((p.f1_tol_ppm / (y_hi - y_lo).max(1e-6)) * ph).clamp(3.0, 20.0);
        let col = experiment_color(&p.experiment);
        let exp = experiment_short_name(&p.experiment);
        let tip = format!(
            "{} ({}) ({:.3}, {:.2}) ppm | Atoms: {}",
            p.id,
            exp,
            p.f2_ppm,
            p.f1_ppm,
            p.atom_indices
                .iter()
                .map(|a| format!("#{}", a + 1))
                .collect::<Vec<_>>()
                .join(",")
        );
        let _ = writeln!(
            svg,
            "  <g class=\"dossier-obs2d\" data-obs2d-id=\"{}\" style=\"cursor:pointer\"><ellipse cx=\"{cx:.2}\" cy=\"{cy:.2}\" rx=\"{rx:.2}\" ry=\"{ry:.2}\" fill=\"{col}\" fill-opacity=\"0.14\" stroke=\"{col}\" stroke-width=\"1.1\"/><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"3.6\" fill=\"{col}\" stroke=\"#ffffff\" stroke-width=\"1\"/><text x=\"{:.2}\" y=\"{:.2}\" font-size=\"8.5\" font-weight=\"600\" fill=\"{col}\">{}</text><title>{}</title></g>",
            escape_html(&p.id),
            cx + 5.0,
            cy - 4.0,
            escape_html(&exp),
            escape_html(&tip)
        );
    }

    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10\" font-weight=\"600\" fill=\"#334155\" text-anchor=\"middle\">{}</text>\n  <text x=\"13\" y=\"{:.1}\" font-size=\"10\" font-weight=\"600\" fill=\"#334155\" transform=\"rotate(-90 13 {:.1})\" text-anchor=\"middle\">{}</text>",
        pad_l + 0.5 * pw,
        h - 6.0,
        escape_html(x_label),
        pad_t + 0.5 * ph,
        pad_t + 0.5 * ph,
        escape_html(y_label)
    );
    svg.push_str("</svg>\n");
    svg
}

#[derive(Debug, Clone)]
pub(crate) struct ReconciledSignInfo {
    pub status: CouplingSignStatus,
    pub effective_j_hz: f64,
    pub source_label: String,
    pub source_delta_chi2: f64,
}

pub(crate) fn reconcile_multiplet_coupling_signs(
    multiplets: &[ResolvedMultiplet],
) -> Vec<Vec<Option<ReconciledSignInfo>>> {
    let status_rank = |st: CouplingSignStatus| -> u8 {
        match st {
            CouplingSignStatus::Determined => 2,
            CouplingSignStatus::GaugeRelative => 1,
            CouplingSignStatus::Undetermined => 0,
        }
    };
    let canon_pair = |a: &str, b: &str| -> (String, String) {
        if a <= b {
            (a.to_string(), b.to_string())
        } else {
            (b.to_string(), a.to_string())
        }
    };

    struct ReciprocalSignCandidate {
        m_idx: usize,
        label: String,
        status: CouplingSignStatus,
        delta_chi2: f64,
        j_hz: f64,
    }

    let mut best_by_pair: BTreeMap<(String, String), ReciprocalSignCandidate> = BTreeMap::new();
    for (m_idx, m) in multiplets.iter().enumerate() {
        let fit = &m.data.fit;
        let is_provisional = fit.iterations == 0 && !fit.converged;
        if is_provisional || fit.fit_model == MultipletFitModel::FirstOrder {
            continue;
        }
        let grouped = fit.grouped_couplings();
        let endpoints = fit.grouped_coupling_endpoints();
        for (gc, ep_opt) in grouped.iter().zip(endpoints.iter()) {
            if gc.sign_status == CouplingSignStatus::Undetermined {
                continue;
            }
            if let Some((a, b)) = ep_opt {
                let key = canon_pair(a, b);
                let replace = match best_by_pair.get(&key) {
                    None => true,
                    Some(prev) => {
                        let r_new = status_rank(gc.sign_status);
                        let r_old = status_rank(prev.status);
                        r_new > r_old
                            || (r_new == r_old && gc.delta_chi2.total_cmp(&prev.delta_chi2).is_gt())
                    }
                };
                if replace {
                    best_by_pair.insert(
                        key,
                        ReciprocalSignCandidate {
                            m_idx,
                            label: m.data.label.clone(),
                            status: gc.sign_status,
                            delta_chi2: gc.delta_chi2,
                            j_hz: gc.j_hz,
                        },
                    );
                }
            }
        }
    }

    multiplets
        .iter()
        .enumerate()
        .map(|(m_idx, m)| {
            let fit = &m.data.fit;
            let is_provisional = fit.iterations == 0 && !fit.converged;
            let grouped = fit.grouped_couplings();
            if is_provisional || fit.fit_model == MultipletFitModel::FirstOrder {
                return vec![None; grouped.len()];
            }
            let endpoints = fit.grouped_coupling_endpoints();
            grouped
                .iter()
                .zip(endpoints.iter())
                .map(|(gc, ep_opt)| {
                    if gc.sign_status != CouplingSignStatus::Undetermined {
                        return None;
                    }
                    let (a, b) = ep_opt.as_ref()?;
                    let key = canon_pair(a, b);
                    let src = best_by_pair.get(&key)?;
                    if src.m_idx == m_idx || (src.j_hz.abs() - gc.j_hz.abs()).abs() > 0.5 {
                        return None;
                    }
                    Some(ReconciledSignInfo {
                        status: src.status,
                        effective_j_hz: gc.j_hz.abs().copysign(src.j_hz),
                        source_label: src.label.clone(),
                        source_delta_chi2: src.delta_chi2,
                    })
                })
                .collect()
        })
        .collect()
}

pub(crate) fn format_fixed_background_couplings(system: &QmSpinSystem) -> Option<String> {
    let items: Vec<String> = system
        .couplings
        .iter()
        .filter(|c| c.fixed)
        .map(|c| {
            let s1 = system
                .spins
                .get(c.spin_i)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            let s2 = system
                .spins
                .get(c.spin_j)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            format!("J({s1},{s2}) = {:+.2} Hz", c.j_hz)
        })
        .collect();
    if items.is_empty() {
        None
    } else {
        Some(format!(
            "Fixed background J (not fitted): {}",
            items.join(", ")
        ))
    }
}

fn render_html_multiplets_panel(html: &mut String, ctx: &ResolvedDossierContext) {
    html.push_str("<section class=\"panel\" id=\"panel-multiplets\">\n");
    html.push_str("<h2>4. Multiplet Fits (QM Spin-Hamiltonian &amp; First-Order)</h2>\n");
    html.push_str("<p class=\"panel-caption\">Quantum-mechanical spin-Hamiltonian fits from H-H topology and structure-free first-order fits, reporting eigendecomposition standard errors (or n.i. when unidentifiable), per-coupling sign status (&Delta;&chi;&sup2;), and residual sparklines. Reported SEs and &Delta;&chi;&sup2; values are conditional on held-fixed partner shifts and fixed background J values.</p>\n");

    if ctx.multiplets.is_empty() {
        html.push_str(
            "<div class=\"empty-box\">No multiplet fit results included.</div>\n</section>\n",
        );
        return;
    }

    fn format_se_span(se: f64, is_ppm: bool) -> (bool, String) {
        let exact = format_se_sigfigs(se);
        if exact == "n.i." {
            (
                false,
                "<span title=\"Not identifiable from fit covariance (zero or near-null eigendirection)\">n.i.</span>"
                    .to_string(),
            )
        } else {
            let disp = if is_ppm {
                format_se_display_ppm(se)
            } else {
                format_se_display_hz(se)
            };
            let is_floor = disp.starts_with("< ");
            let span = format!(
                "<span title=\"Statistical SE (covariance): {}\">{}</span>",
                escape_html(&exact),
                escape_html(&disp)
            );
            (is_floor, span)
        }
    }

    fn format_val_and_se_html(val_html: &str, unit: &str, se: Option<f64>, is_ppm: bool) -> String {
        match se {
            Some(s) if s.is_finite() && s > 0.0 => {
                let (is_floor, span) = format_se_span(s, is_ppm);
                if is_floor {
                    format!("{val_html} {unit} (SE {span})")
                } else {
                    format!("{val_html} &plusmn; {span} {unit}")
                }
            }
            _ => format!(
                "{val_html} {unit} (<span title=\"Not identifiable from fit covariance (zero or near-null eigendirection)\">n.i.</span>)"
            ),
        }
    }

    fn strip_equiv_hash(lbl: &str) -> &str {
        if let Some(pos) = lbl.rfind('#') {
            if pos > 0 && lbl[pos + 1..].chars().all(|ch| ch.is_ascii_digit()) {
                return &lbl[..pos];
            }
        }
        lbl
    }

    let reconciled = reconcile_multiplet_coupling_signs(&ctx.multiplets);
    html.push_str("<div class=\"table-scroll\">\n<table class=\"dossier-table\">\n<thead><tr><th>Multiplet</th><th>Window (ppm)</th><th>Spins (&delta; &plusmn; SE)</th><th>J Couplings (Hz &plusmn; SE)</th><th>FWHM / &eta;</th><th>Fit Quality</th><th>Linked Atoms</th><th>Status</th><th>Actions</th></tr></thead>\n<tbody>\n");
    for (m_idx, m) in ctx.multiplets.iter().enumerate() {
        let fit = &m.data.fit;
        let is_provisional = fit.iterations == 0 && !fit.converged;
        let is_first_order = fit.fit_model == MultipletFitModel::FirstOrder;
        let mut seen_sg: Vec<usize> = Vec::new();
        let mut spins_html: Vec<String> = Vec::new();
        for (i, sp) in fit.fitted_system.spins.iter().enumerate() {
            if sp.active && !sp.fixed_shift {
                if let Some(sg) = sp.shift_group {
                    if seen_sg.contains(&sg) {
                        continue;
                    }
                    seen_sg.push(sg);
                    let sg_cnt = fit
                        .fitted_system
                        .spins
                        .iter()
                        .filter(|s| s.active && !s.fixed_shift && s.shift_group == Some(sg))
                        .count();
                    let base_lbl = strip_equiv_hash(&sp.label);
                    let mult_tag = if sg_cnt > 1 {
                        format!(" (&times;{sg_cnt})")
                    } else {
                        String::new()
                    };
                    let entry = if is_provisional {
                        format!(
                            "<code>{}</code>{mult_tag}: {:.4} ppm <span class=\"muted\" title=\"Provisional peak pick; refine to compute SE\">(provisional)</span>",
                            escape_html(base_lbl),
                            sp.shift_ppm
                        )
                    } else {
                        let se_opt = fit.param_std_errors.shift_se(i);
                        let val_s = format!("{:.4}", sp.shift_ppm);
                        format!(
                            "<code>{}</code>{mult_tag}: {}",
                            escape_html(base_lbl),
                            format_val_and_se_html(&val_s, "ppm", se_opt, true)
                        )
                    };
                    spins_html.push(entry);
                    continue;
                }
            }
            let entry = if !sp.active {
                format!(
                    "<code>{}</code>: {:.4} ppm <span class=\"muted\" title=\"Coupled partner spin held fixed\">(fixed)</span>",
                    escape_html(&sp.label),
                    sp.shift_ppm
                )
            } else if sp.fixed_shift {
                format!(
                    "<code>{}</code>: {:.4} ppm <span class=\"muted\" title=\"Partner shift held fixed outside local fit window\">(fixed partner)</span>",
                    escape_html(&sp.label),
                    sp.shift_ppm
                )
            } else if is_provisional {
                format!(
                    "<code>{}</code>: {:.4} ppm <span class=\"muted\" title=\"Provisional peak pick; refine to compute SE\">(provisional)</span>",
                    escape_html(&sp.label),
                    sp.shift_ppm
                )
            } else {
                let se_opt = fit.param_std_errors.shift_se(i);
                let val_s = format!("{:.4}", sp.shift_ppm);
                format!(
                    "<code>{}</code>: {}",
                    escape_html(&sp.label),
                    format_val_and_se_html(&val_s, "ppm", se_opt, true)
                )
            };
            spins_html.push(entry);
        }

        let grouped_c = fit.grouped_couplings();
        let sign_tested = !fit.coupling_sign_delta_chi2.is_empty()
            && !fit.sign_convention_note.contains("not tested")
            && !fit.sign_convention_note.contains("disabled");
        let rec_row = reconciled.get(m_idx);
        let mut any_reconciled = false;
        let mut couplings_html: Vec<String> = grouped_c
            .iter()
            .enumerate()
            .map(|(k, gc)| {
                if gc.is_provisional {
                    format!(
                        "<div><code>|J{}|</code>: <strong>|J| = {:.2}</strong> Hz <span class=\"badge\" title=\"Provisional splitting before refinement; sign untested\">provisional</span></div>",
                        k + 1,
                        gc.j_hz.abs()
                    )
                } else if gc.is_first_order {
                    let j_part = format!("<strong>|J| = {:.2}</strong>", gc.j_hz.abs());
                    let j_se = format_val_and_se_html(&j_part, "Hz", gc.se_hz, false);
                    format!(
                        "<div><code>{}</code>: {j_se} <span class=\"badge\" title=\"Structure-free first-order Pascal fit: only magnitude |J| is measurable\">First-order</span></div>",
                        escape_html(&gc.label),
                    )
                } else {
                    let dc2_str = if sign_tested {
                        format!("{:.2}", gc.delta_chi2)
                    } else {
                        "n/t".to_string()
                    };
                    let rec_opt = rec_row.and_then(|r| r.get(k)).and_then(|x| x.as_ref());
                    let (eff_status, eff_j, badge_text, tip) = if let Some(rec) = rec_opt {
                        any_reconciled = true;
                        (
                            rec.status,
                            rec.effective_j_hz,
                            format!(
                                "{} · from {} Δχ²={:.1}",
                                rec.status.short_label(),
                                rec.source_label,
                                rec.source_delta_chi2
                            ),
                            if sign_tested {
                                format!(
                                    "Sign reconciled from reciprocal fit of {} (Δχ²={:.2}); local fit Δχ²={dc2_str} was below threshold",
                                    rec.source_label, rec.source_delta_chi2
                                )
                            } else {
                                format!(
                                    "Sign reconciled from reciprocal fit of {} (Δχ²={:.2}); local sign-flip test was not run (Δχ²=n/t)",
                                    rec.source_label, rec.source_delta_chi2
                                )
                            },
                        )
                    } else {
                        let tip = match gc.sign_status {
                            CouplingSignStatus::GaugeRelative => format!(
                                "Sign measured relative to convention (global J -> -J is invariant in 1D); delta_chi2={dc2_str}"
                            ),
                            CouplingSignStatus::Undetermined => format!(
                                "Only magnitude |J| is measurable from this 1D spectrum (delta_chi2={dc2_str})"
                            ),
                            CouplingSignStatus::Determined => format!(
                                "Sign determined (delta_chi2={dc2_str})"
                            ),
                        };
                        (
                            gc.sign_status,
                            gc.j_hz,
                            gc.sign_status.short_label().to_string(),
                            tip,
                        )
                    };
                    let status_pill = format!(
                        " <span class=\"badge badge-collective\" title=\"{}\">{}</span>",
                        escape_html(&tip),
                        escape_html(&badge_text)
                    );
                    if eff_status == CouplingSignStatus::Undetermined {
                        let j_part = format!("<strong>|J| = {:.2}</strong>", eff_j.abs());
                        let j_se = format_val_and_se_html(&j_part, "Hz", gc.se_hz, false);
                        format!(
                            "<div><code>{}</code>: {j_se}{status_pill}</div>",
                            escape_html(&gc.label),
                        )
                    } else {
                        let sign_badge = if eff_j < 0.0 {
                            " <span class=\"j-neg-pill\">J&lt;0</span>"
                        } else {
                            ""
                        };
                        let j_part = format!("<strong>{:+.2}</strong>", eff_j);
                        let j_se = format_val_and_se_html(&j_part, "Hz", gc.se_hz, false);
                        format!(
                            "<div><code>{}</code>: {j_se}{sign_badge}{status_pill}</div>",
                            escape_html(&gc.label),
                        )
                    }
                }
            })
            .collect();
        if let Some(fixed_line) = format_fixed_background_couplings(&fit.fitted_system) {
            couplings_html.push(format!(
                "<div class=\"muted\" style=\"margin-top:3px;\">{}</div>",
                escape_html(&fixed_line)
            ));
        }
        for warn in &m.data.reciprocity_warnings {
            couplings_html.push(format!(
                "<div class=\"badge badge-ambiguous\" style=\"margin-top:3px;\" title=\"Coupled partner signals disagree by > 0.05 Hz\">&Delta;J reciprocity: {}</div>",
                escape_html(warn)
            ));
        }
        let convention_note_effective = if any_reconciled
            && fit
                .sign_convention_note
                .to_ascii_lowercase()
                .contains("undetermined")
        {
            "Local fit |J| only; sign reconciled from reciprocal multiplet fit"
        } else {
            fit.sign_convention_note.as_str()
        };
        let convention_html = if convention_note_effective.trim().is_empty() {
            String::new()
        } else {
            format!(
                "<div class=\"muted\" style=\"margin-top:4px;\">{}</div>",
                escape_html(convention_note_effective)
            )
        };

        let model_tag = if is_provisional {
            " <span class=\"badge\">provisional</span>"
        } else if is_first_order {
            " <span class=\"badge\" title=\"Explicit first-order fit (no active structure)\">First-order</span>"
        } else {
            " <span class=\"badge badge-exact\" title=\"Second-order QM spin-Hamiltonian fit\">QM</span>"
        };
        let fwhm_display = if is_provisional {
            format!("{:.2} Hz", fit.lineshape.fwhm_hz)
        } else {
            let v = format!("{:.2}", fit.lineshape.fwhm_hz);
            format_val_and_se_html(&v, "Hz", fit.param_std_errors.fwhm_se(), false)
        };
        let rms_sigma_html = match m.data.rms_over_sigma {
            Some(r) if r > 2.0 => format!(
                " &bull; <span class=\"badge badge-ambiguous\" title=\"Fit residual RMS exceeds 2x baseline noise sigma; check J-partner assignment or lineshape\">RMS/&sigma;={r:.2}</span>"
            ),
            Some(r) => format!(
                " &bull; <span title=\"Fit residual RMS relative to baseline MAD noise sigma\">RMS/&sigma;={r:.2}</span>"
            ),
            None => String::new(),
        };
        let atoms_str = if m.atom_indices.is_empty() {
            "\u{2014}".to_string()
        } else {
            m.atom_indices
                .iter()
                .map(|a| format!("#{}", a + 1))
                .collect::<Vec<_>>()
                .join(", ")
        };

        html.push_str(&format!(
            "<tr class=\"multiplet-row\" data-multiplet-id=\"{}\" style=\"cursor:pointer\">\
             <td><strong>{}</strong>{model_tag}<div class=\"muted\"><code>{}</code> &bull; {}</div></td>\
             <td>{:.3}&ndash;{:.3}</td>\
             <td>{}</td>\
             <td>{}{}</td>\
             <td>{fwhm_display}<div class=\"muted\" title=\"Pseudo-Voigt Gaussian mixing fraction eta (0 = Lorentzian)\">&eta;={:.2}</div></td>\
             <td>R&sup2;={:.4}<div class=\"muted\" title=\"Sign-flip local minima probed during fitting\">RMS={:.2e}{rms_sigma_html} &bull; flips={}</div></td>\
             <td>{}</td>\
             <td><span class=\"badge badge-{}\">{}</span></td>\
             <td><button type=\"button\" class=\"btn-mini btn-zoom-multiplet\" data-lo=\"{:.6}\" data-hi=\"{:.6}\" data-multiplet-id=\"{}\">Zoom</button></td></tr>\n",
            escape_html(&m.data.id),
            escape_html(&m.data.label),
            escape_html(&m.data.id),
            escape_html(m.data.multiplicity.as_deref().unwrap_or(&m.data.nucleus)),
            m.data.lo_ppm,
            m.data.hi_ppm,
            if spins_html.is_empty() { "\u{2014}".to_string() } else { spins_html.join("<br>") },
            if couplings_html.is_empty() { "\u{2014}".to_string() } else { couplings_html.join("") },
            convention_html,
            fit.lineshape.gaussian_fraction,
            fit.r_squared,
            fit.rms_residual,
            fit.sign_flips_tested,
            escape_html(&atoms_str),
            m.badge.css_class(),
            escape_html(m.badge.label()),
            m.data.lo_ppm,
            m.data.hi_ppm,
            escape_html(&m.data.id)
        ));
    }
    html.push_str("</tbody>\n</table>\n</div>\n");

    // Local multiplet detail cards with inline SVG overlay sparklines
    let with_grids: Vec<&ResolvedMultiplet> = ctx
        .multiplets
        .iter()
        .filter(|m| {
            !m.data.ppm_grid.is_empty() && m.data.ppm_grid.len() == m.data.fit.fitted_trace.len()
        })
        .collect();
    if !with_grids.is_empty() {
        html.push_str("<div class=\"multiplet-card-grid\" style=\"margin-top:14px;\">\n");
        for m in with_grids {
            html.push_str(&format!(
                "<div class=\"multiplet-card\" data-multiplet-id=\"{}\">\n<div class=\"multiplet-card-head\"><strong>{}</strong><span class=\"badge badge-{}\">{}</span></div>\n",
                escape_html(&m.data.id),
                escape_html(&m.data.label),
                m.badge.css_class(),
                escape_html(m.badge.label())
            ));
            html.push_str(&render_multiplet_sparkline_svg(m));
            html.push_str("</div>\n");
        }
        html.push_str("</div>\n");
    }

    html.push_str("</section>\n");
}

fn render_multiplet_sparkline_svg(m: &ResolvedMultiplet) -> String {
    let w = 320.0_f64;
    let h = 115.0_f64;
    let pad_x = 12.0_f64;
    let main_y0 = 8.0_f64;
    let main_y1 = 76.0_f64;
    let res_y0 = 84.0_f64;
    let res_y1 = 108.0_f64;

    let mut pts: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(m.data.ppm_grid.len());
    let has_obs = m.data.observed_trace.len() == m.data.ppm_grid.len();
    let has_res = m.data.fit.residual_trace.len() == m.data.ppm_grid.len();
    for i in 0..m.data.ppm_grid.len() {
        let p = m.data.ppm_grid[i];
        let f = m.data.fit.fitted_trace[i];
        let o = if has_obs { m.data.observed_trace[i] } else { f };
        let r = if has_res {
            m.data.fit.residual_trace[i]
        } else {
            f - o
        };
        if p.is_finite() && f.is_finite() && o.is_finite() && r.is_finite() {
            pts.push((p, o, f, r));
        }
    }
    if pts.len() < 2 {
        return "<div class=\"empty-box\">Insufficient points</div>".to_string();
    }
    pts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let hi = pts[0].0;
    let lo = pts[pts.len() - 1].0;
    let span = (hi - lo).max(1e-6);
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut rmax = 1e-9_f64;
    for &(_, o, f, r) in &pts {
        ymin = ymin.min(o).min(f);
        ymax = ymax.max(o).max(f);
        rmax = rmax.max(r.abs());
    }
    let ypad = 0.08 * (ymax - ymin).max(1e-6);
    let ylo = ymin - 0.5 * ypad;
    let yhi = ymax + ypad;
    let pw = w - 2.0 * pad_x;

    let map_x = |p: f64| pad_x + ((hi - p) / span) * pw;
    let map_y = |v: f64| main_y1 - ((v - ylo) / (yhi - ylo).max(1e-12)) * (main_y1 - main_y0);
    let map_r = |v: f64| {
        0.5 * (res_y0 + res_y1)
            - (v / (rmax * 1.15).max(1e-6)).clamp(-1.0, 1.0) * 0.5 * (res_y1 - res_y0)
    };

    let mut opath = String::new();
    let mut fpath = String::new();
    let mut rpath = String::new();
    for (i, &(p, o, f, r)) in pts.iter().enumerate() {
        let cmd = if i == 0 { 'M' } else { 'L' };
        let px = map_x(p);
        let _ = write!(opath, "{cmd}{px:.1},{:.1} ", map_y(o));
        let _ = write!(fpath, "{cmd}{px:.1},{:.1} ", map_y(f));
        let _ = write!(rpath, "{cmd}{px:.1},{:.1} ", map_r(r));
    }

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"100%\">\
         <rect x=\"{pad_x:.0}\" y=\"{main_y0:.0}\" width=\"{pw:.0}\" height=\"{:.0}\" fill=\"#f8fafc\" stroke=\"#e2e8f0\"/>\
         <rect x=\"{pad_x:.0}\" y=\"{res_y0:.0}\" width=\"{pw:.0}\" height=\"{:.0}\" fill=\"#fffafa\" stroke=\"#e2e8f0\"/>\
         <path d=\"{}\" fill=\"none\" stroke=\"#0f172a\" stroke-width=\"1.2\"/>\
         <path d=\"{}\" fill=\"none\" stroke=\"#0284c7\" stroke-width=\"1.2\"/>\
         <path d=\"{}\" fill=\"none\" stroke=\"#dc2626\" stroke-width=\"1.0\"/>\
         </svg>",
        main_y1 - main_y0,
        res_y1 - res_y0,
        opath.trim(),
        fpath.trim(),
        rpath.trim()
    )
}

fn render_html_evidence_and_alternatives_panel(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    html.push_str("<section class=\"panel\" id=\"panel-evidence\">\n");
    html.push_str("<h2>5. Evidence Graph Links &amp; Swap-Set Alternatives</h2>\n");

    if !input.evidence.alternative_sets.is_empty() {
        html.push_str("<div class=\"alt-set-grid\">\n");
        for alt in &input.evidence.alternative_sets {
            render_html_alt_set_card(html, alt, input);
        }
        html.push_str("</div>\n");
    }

    if ctx.link_meta.is_empty() {
        html.push_str("<div class=\"empty-box\">No direct resonance-to-target assignment links present.</div>\n");
    } else {
        html.push_str("<div class=\"table-scroll\" style=\"margin-top:12px;\">\n<table class=\"dossier-table\">\n<thead><tr><th>Link ID</th><th>Resonance</th><th>Shift (ppm)</th><th>Target &amp; Atoms</th><th>Mode / Status</th><th>Confidence</th><th>Rationale</th></tr></thead>\n<tbody>\n");
        for l in &ctx.link_meta {
            let shift_str = l
                .shift_ppm
                .map(|s| format!("{s:.3}"))
                .unwrap_or_else(|| "\u{2014}".to_string());
            let atoms_str = if l.atom_indices.is_empty() {
                String::new()
            } else {
                format!(
                    " ({})",
                    l.atom_indices
                        .iter()
                        .map(|a| format!("#{}", a + 1))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            html.push_str(&format!(
                "<tr class=\"corr-link-row\" data-res-id=\"{}\" data-target-id=\"{}\" style=\"cursor:pointer\"><td><code>{}</code></td><td>{}</td><td>{shift_str}</td><td><strong>{}</strong><span class=\"muted\">{}</span></td><td><span class=\"badge badge-{}\">{}</span></td><td>{:.0}%</td><td>{}</td></tr>\n",
                escape_html(&l.resonance_id),
                escape_html(&l.target_id),
                escape_html(&l.id),
                escape_html(&l.resonance_label),
                escape_html(&l.target_label),
                escape_html(&atoms_str),
                l.badge.css_class(),
                escape_html(l.badge.label()),
                l.confidence * 100.0,
                escape_html(&l.rationale)
            ));
        }
        html.push_str("</tbody>\n</table>\n</div>\n");
    }

    html.push_str("</section>\n");
}

fn render_html_alt_set_card(
    html: &mut String,
    alt: &AssignmentAlternativeSet,
    input: &AssignmentDossierInput,
) {
    let ev = &input.evidence;
    html.push_str(&format!(
        "<div class=\"alt-card\" id=\"alt-set-{}\">\n<div class=\"alt-card-head\"><div><span class=\"badge badge-swap-set\">SWAP SET</span> <strong>{}</strong></div><code>{}</code></div>\n",
        escape_html(&alt.id),
        escape_html(&alt.label),
        escape_html(&alt.id)
    ));
    html.push_str("<div class=\"alt-cand-list\">\n");
    for cand in &alt.candidates {
        let prob_str = cand
            .posterior_prob
            .map(|p| format!(" (p = {:.1}%)", p * 100.0))
            .unwrap_or_default();
        let pairs_str: Vec<String> = cand
            .pairings
            .iter()
            .map(|p| {
                let r_lbl = ev
                    .resonances
                    .iter()
                    .find(|r| r.id == p.resonance_id)
                    .map(|r| r.label.as_str())
                    .unwrap_or(&p.resonance_id);
                let t_lbl = ev
                    .targets
                    .iter()
                    .find(|t| t.id == p.target_id)
                    .map(|t| t.label.as_str())
                    .unwrap_or(&p.target_id);
                format!(
                    "<code>{}</code> &harr; <strong>{}</strong>",
                    escape_html(r_lbl),
                    escape_html(t_lbl)
                )
            })
            .collect();
        let pairs_json = serde_json::to_string(&cand.pairings).unwrap_or_else(|_| "[]".to_string());
        html.push_str(&format!(
            "<div class=\"alt-cand-row\">\
             <div><strong>{}</strong>{prob_str}: {}<div class=\"muted\">{}</div></div>\
             <button type=\"button\" class=\"btn-mini btn-preview-alt\" data-alt-id=\"{}\" data-cand-id=\"{}\" data-pairings=\"{}\">Preview</button>\
             </div>\n",
            escape_html(&cand.candidate_id),
            pairs_str.join(" &bull; "),
            escape_html(&cand.note),
            escape_html(&alt.id),
            escape_html(&cand.candidate_id),
            escape_html(&pairs_json)
        ));
    }
    html.push_str("</div>\n</div>\n");
}

fn render_html_referencing_and_residuals_panel(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    html.push_str("<div class=\"two-col-audit\">\n");

    // Referencing Audit
    html.push_str("<section class=\"panel\" id=\"panel-referencing\">\n");
    html.push_str("<h2>6a. Chemical-Shift Referencing Audit</h2>\n");
    if ctx.referencing.is_empty() {
        html.push_str("<div class=\"empty-box\">No explicit chemical-shift referencing audit records attached.</div>\n");
    } else {
        html.push_str("<div class=\"table-scroll\">\n<table class=\"dossier-table\">\n<thead><tr><th>Spectrum / Obs</th><th>Nucleus</th><th>Reference</th><th>&Delta;&delta; F2 (ppm)</th><th>&Delta;&delta; F1 (ppm)</th><th>Status</th><th>Notes</th></tr></thead>\n<tbody>\n");
        for rf in &ctx.referencing {
            let f1_str = rf
                .f1_offset_ppm
                .map(|v| format!("{v:+.4}"))
                .unwrap_or_else(|| "\u{2014}".to_string());
            let (status_cls, status_lbl) = if rf.verified {
                ("exact-locked", "VERIFIED")
            } else {
                ("ambiguous", "UNVERIFIED")
            };
            html.push_str(&format!(
                "<tr><td><strong>{}</strong><div class=\"muted\"><code>{}</code></div></td><td>{}</td><td><code>{}</code></td><td>{:+.4}</td><td>{f1_str}</td><td><span class=\"badge badge-{status_cls}\">{status_lbl}</span></td><td>{}</td></tr>\n",
                escape_html(&rf.spectrum_label),
                escape_html(&rf.source_id),
                escape_html(&rf.nucleus),
                escape_html(&rf.reference_compound),
                rf.f2_offset_ppm,
                escape_html(&rf.notes)
            ));
        }
        html.push_str("</tbody>\n</table>\n</div>\n");
    }
    html.push_str("</section>\n");

    // Unassigned Residual Audit
    html.push_str("<section class=\"panel\" id=\"panel-residuals\">\n");
    html.push_str("<h2>6b. Unassigned Residual &amp; Observation Audit</h2>\n");
    if input.unassigned_residuals.is_empty() && ctx.unassigned_obs_ids.is_empty() {
        html.push_str("<div class=\"empty-box\">Zero unassigned residual windows or orphan spectral observations.</div>\n");
    } else {
        if !input.unassigned_residuals.is_empty() {
            html.push_str("<div class=\"table-scroll\">\n<table class=\"dossier-table\">\n<thead><tr><th>Window</th><th>Range (ppm)</th><th>RMS / Max |Res|</th><th>Class</th><th>Notes</th><th>Zoom</th></tr></thead>\n<tbody>\n");
            for win in &input.unassigned_residuals {
                html.push_str(&format!(
                    "<tr class=\"residual-row\" data-residual-id=\"{}\"><td><strong>{}</strong><div class=\"muted\">{} ({})</div></td><td>{:.3}&ndash;{:.3}</td><td>{:.2e} / {:.2e}</td><td><span class=\"badge badge-ambiguous\">{}</span></td><td>{}</td><td><button type=\"button\" class=\"btn-mini btn-zoom-multiplet\" data-lo=\"{:.6}\" data-hi=\"{:.6}\">Zoom</button></td></tr>\n",
                    escape_html(&win.id),
                    escape_html(&win.id),
                    escape_html(&win.experiment_label),
                    escape_html(&win.nucleus),
                    win.lo_ppm,
                    win.hi_ppm,
                    win.rms_residual,
                    win.max_abs_residual,
                    escape_html(win.classification.as_deref().unwrap_or("unassigned")),
                    escape_html(&win.notes),
                    win.lo_ppm,
                    win.hi_ppm
                ));
            }
            html.push_str("</tbody>\n</table>\n</div>\n");
        }
        if !ctx.unassigned_obs_ids.is_empty() {
            html.push_str("<p class=\"panel-caption\" style=\"margin-top:10px;\"><strong>Unassigned EvidenceGraph Observations:</strong> ");
            let items: Vec<String> = ctx
                .unassigned_obs_ids
                .iter()
                .map(|id| format!("<code>{}</code>", escape_html(id)))
                .collect();
            html.push_str(&items.join(", "));
            html.push_str("</p>\n");
        }
    }
    html.push_str("</section>\n</div>\n");

    let mut next_sub = b'c';
    if !input.fit_residual_windows.is_empty() {
        let sub_lbl = next_sub as char;
        next_sub += 1;
        html.push_str("<section class=\"panel\" id=\"panel-fit-residuals\">\n");
        html.push_str(&format!(
            "<h2>6{sub_lbl}. Fit-Residual Windows (Fit-Quality Diagnostics)</h2>\n"
        ));
        html.push_str("<p class=\"panel-caption\">Residual excursions located inside already-fitted multiplet windows (lineshape/model discrepancy diagnostics, not unassigned peaks).</p>\n");
        html.push_str("<div class=\"table-scroll\">\n<table class=\"dossier-table\">\n<thead><tr><th>Window</th><th>Range (ppm)</th><th>RMS / Max |Res|</th><th>Class</th><th>Notes</th><th>Zoom</th></tr></thead>\n<tbody>\n");
        for win in &input.fit_residual_windows {
            html.push_str(&format!(
                "<tr class=\"fit-residual-row\" data-residual-id=\"{}\"><td><strong>{}</strong><div class=\"muted\">{} ({})</div></td><td>{:.3}&ndash;{:.3}</td><td>{:.2e} / {:.2e}</td><td><span class=\"badge badge-exact\">{}</span></td><td>{}</td><td><button type=\"button\" class=\"btn-mini btn-zoom-multiplet\" data-lo=\"{:.6}\" data-hi=\"{:.6}\">Zoom</button></td></tr>\n",
                escape_html(&win.id),
                escape_html(&win.id),
                escape_html(&win.experiment_label),
                escape_html(&win.nucleus),
                win.lo_ppm,
                win.hi_ppm,
                win.rms_residual,
                win.max_abs_residual,
                escape_html(win.classification.as_deref().unwrap_or("fit_residual")),
                escape_html(&win.notes),
                win.lo_ppm,
                win.hi_ppm
            ));
        }
        html.push_str("</tbody>\n</table>\n</div>\n</section>\n");
    }
    if !input.solvent_reference_windows.is_empty() {
        let sub_lbl = next_sub as char;
        html.push_str("<section class=\"panel\" id=\"panel-solvent-ref\">\n");
        html.push_str(&format!(
            "<h2>6{sub_lbl}. Solvent &amp; Reference Peaks</h2>\n"
        ));
        html.push_str("<p class=\"panel-caption\">Identified solvent residual and chemical-shift reference signals (excluded from the unassigned-signal audit).</p>\n");
        html.push_str("<div class=\"table-scroll\">\n<table class=\"dossier-table\">\n<thead><tr><th>Window</th><th>Range (ppm)</th><th>RMS / Max |Res|</th><th>Class</th><th>Notes</th><th>Zoom</th></tr></thead>\n<tbody>\n");
        for win in &input.solvent_reference_windows {
            html.push_str(&format!(
                "<tr class=\"solvent-ref-row\" data-residual-id=\"{}\"><td><strong>{}</strong><div class=\"muted\">{} ({})</div></td><td>{:.3}&ndash;{:.3}</td><td>{:.2e} / {:.2e}</td><td><span class=\"badge badge-unassigned\">{}</span></td><td>{}</td><td><button type=\"button\" class=\"btn-mini btn-zoom-multiplet\" data-lo=\"{:.6}\" data-hi=\"{:.6}\">Zoom</button></td></tr>\n",
                escape_html(&win.id),
                escape_html(&win.id),
                escape_html(&win.experiment_label),
                escape_html(&win.nucleus),
                win.lo_ppm,
                win.hi_ppm,
                win.rms_residual,
                win.max_abs_residual,
                escape_html(win.classification.as_deref().unwrap_or("solvent_reference")),
                escape_html(&win.notes),
                win.lo_ppm,
                win.hi_ppm
            ));
        }
        html.push_str("</tbody>\n</table>\n</div>\n</section>\n");
    }
}

#[derive(Serialize)]
struct JsPayload<'a> {
    spectra: Vec<JsSpectrum>,
    multiplets: Vec<JsMultiplet>,
    obs2d: Vec<JsObs2d>,
    atoms: Vec<JsAtom>,
    targets: Vec<JsTarget>,
    resonances: Vec<JsResonance>,
    residuals: &'a [UnassignedResidualWindow],
}

#[derive(Serialize)]
struct JsSpectrum {
    id: String,
    label: String,
    nucleus: String,
    ppm_lo: f64,
    ppm_hi: f64,
    ppm: Vec<f64>,
    obs: Vec<f64>,
    fit: Option<Vec<f64>>,
    res: Option<Vec<f64>>,
}

#[derive(Serialize)]
struct JsTransition {
    shift_ppm: f64,
    rel_intensity: f64,
}

#[derive(Serialize)]
struct JsMultiplet {
    id: String,
    label: String,
    lo_ppm: f64,
    hi_ppm: f64,
    color: String,
    badge: String,
    atom_indices: Vec<usize>,
    resonance_ids: Vec<String>,
    target_ids: Vec<String>,
    obs2d_ids: Vec<String>,
    transitions: Vec<JsTransition>,
}

#[derive(Serialize)]
struct JsObs2d {
    id: String,
    experiment: String,
    f2_ppm: f64,
    f1_ppm: f64,
    atom_indices: Vec<usize>,
    resonance_ids: Vec<String>,
    target_ids: Vec<String>,
    multiplet_ids: Vec<String>,
}

#[derive(Serialize)]
struct JsAtom {
    atom_idx: usize,
    summary: String,
    badge: String,
    target_ids: Vec<String>,
    resonance_ids: Vec<String>,
    multiplet_ids: Vec<String>,
    obs2d_ids: Vec<String>,
}

#[derive(Serialize)]
struct JsTarget {
    id: String,
    label: String,
    atom_indices: Vec<usize>,
    resonance_ids: Vec<String>,
    multiplet_ids: Vec<String>,
}

#[derive(Serialize)]
struct JsResonance {
    id: String,
    label: String,
    shift_ppm: f64,
    atom_indices: Vec<usize>,
    target_ids: Vec<String>,
    multiplet_ids: Vec<String>,
}

fn render_html_embedded_json_and_js(
    html: &mut String,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    let spectra: Vec<JsSpectrum> = ctx
        .spectra_1d
        .iter()
        .map(|sp| {
            let dec = decimate_samples_peak_preserving(&sp.samples, 3600);
            let ppm = dec.iter().map(|s| s.ppm).collect();
            let obs = dec.iter().map(|s| s.obs).collect();
            let fit = sp
                .has_fit
                .then(|| dec.iter().map(|s| s.fit.unwrap_or(0.0)).collect());
            let res = sp
                .has_res
                .then(|| dec.iter().map(|s| s.res.unwrap_or(0.0)).collect());
            JsSpectrum {
                id: sp.id.clone(),
                label: sp.label.clone(),
                nucleus: sp.nucleus.clone(),
                ppm_lo: sp.ppm_lo,
                ppm_hi: sp.ppm_hi,
                ppm,
                obs,
                fit,
                res,
            }
        })
        .collect();

    let multiplets: Vec<JsMultiplet> = ctx
        .multiplets
        .iter()
        .map(|m| {
            let max_i = m
                .data
                .fit
                .transitions
                .iter()
                .map(|t| t.intensity.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            let transitions = m
                .data
                .fit
                .transitions
                .iter()
                .filter(|t| t.shift_ppm.is_finite())
                .map(|t| JsTransition {
                    shift_ppm: t.shift_ppm,
                    rel_intensity: (t.intensity.abs() / max_i).clamp(0.0, 1.0),
                })
                .collect();
            JsMultiplet {
                id: m.data.id.clone(),
                label: m.data.label.clone(),
                lo_ppm: m.data.lo_ppm,
                hi_ppm: m.data.hi_ppm,
                color: m.badge.hex_color().to_string(),
                badge: m.badge.label().to_string(),
                atom_indices: m.atom_indices.clone(),
                resonance_ids: m.resonance_ids.clone(),
                target_ids: m.target_ids.clone(),
                obs2d_ids: m.obs_2d_ids.clone(),
                transitions,
            }
        })
        .collect();

    let obs2d: Vec<JsObs2d> = ctx
        .obs_2d
        .iter()
        .map(|o| JsObs2d {
            id: o.id.clone(),
            experiment: experiment_short_name(&o.experiment),
            f2_ppm: o.f2_ppm,
            f1_ppm: o.f1_ppm,
            atom_indices: o.atom_indices.clone(),
            resonance_ids: o.resonance_ids.clone(),
            target_ids: o.target_ids.clone(),
            multiplet_ids: o.multiplet_ids.clone(),
        })
        .collect();

    let atoms: Vec<JsAtom> = ctx
        .atom_meta
        .values()
        .map(|a| JsAtom {
            atom_idx: a.atom_idx,
            summary: a.summary_label.clone(),
            badge: a.badge.label().to_string(),
            target_ids: a.target_ids.clone(),
            resonance_ids: a.resonance_ids.clone(),
            multiplet_ids: a.multiplet_ids.clone(),
            obs2d_ids: a.obs_2d_ids.clone(),
        })
        .collect();

    let targets: Vec<JsTarget> = input
        .evidence
        .targets
        .iter()
        .map(|t| {
            let rids = ctx.target_to_res.get(&t.id).cloned().unwrap_or_default();
            let mut mset = BTreeSet::new();
            for m in &ctx.multiplets {
                if m.target_ids.contains(&t.id) {
                    mset.insert(m.data.id.clone());
                }
            }
            JsTarget {
                id: t.id.clone(),
                label: t.label.clone(),
                atom_indices: t.atom_indices.clone(),
                resonance_ids: rids,
                multiplet_ids: mset.into_iter().collect(),
            }
        })
        .collect();

    let resonances: Vec<JsResonance> = input
        .evidence
        .resonances
        .iter()
        .map(|r| {
            let mut mset = BTreeSet::new();
            for m in &ctx.multiplets {
                if m.resonance_ids.contains(&r.id) {
                    mset.insert(m.data.id.clone());
                }
            }
            JsResonance {
                id: r.id.clone(),
                label: r.label.clone(),
                shift_ppm: r.shift_ppm,
                atom_indices: ctx.res_to_atoms.get(&r.id).cloned().unwrap_or_default(),
                target_ids: ctx.res_to_targets.get(&r.id).cloned().unwrap_or_default(),
                multiplet_ids: mset.into_iter().collect(),
            }
        })
        .collect();

    let has_assignments =
        !input.evidence.observations.is_empty() || !input.evidence.links.is_empty();
    let payload = JsPayload {
        spectra,
        multiplets,
        obs2d,
        atoms,
        targets,
        resonances,
        residuals: if has_assignments {
            &input.unassigned_residuals
        } else {
            &[]
        },
    };
    let json_raw = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
    let json_safe = escape_json_for_script(&json_raw);

    html.push_str("<script id=\"dossier-data\" type=\"application/json\">");
    html.push_str(&json_safe);
    html.push_str("</script>\n");
    html.push_str("<script>\n");
    html.push_str(DOSSIER_JS);
    html.push_str("</script>\n");
}

// ============================================================================
// 5. Embedded Zero-CDN CSS & Vanilla JS
// ============================================================================

const DOSSIER_CSS: &str = r###"<style>
:root {
  --bg: #f1f5f9;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --line: #cbd5e1;
  --accent: #0284c7;
  --exact: #0284c7;
  --exact-locked: #059669;
  --collective: #0d9488;
  --ambiguous: #d97706;
  --swap-set: #7c3aed;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 13.5px;
  line-height: 1.48;
}
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 12px;
  background: #f1f5f9;
  padding: 1px 4px;
  border-radius: 3px;
}
.dossier-shell {
  max-width: 1440px;
  margin: 0 auto;
  padding: 20px 22px 36px;
}
.dossier-header {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
  color: #f8fafc;
  padding: 18px 22px;
  border-radius: 10px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 14px;
}
.eyebrow {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #7dd3fc;
  font-weight: 700;
}
.dossier-header h1 {
  margin: 4px 0 6px;
  font-size: 21px;
  line-height: 1.25;
}
.subtitle, .smiles-line {
  margin: 2px 0;
  font-size: 12.5px;
  color: #cbd5e1;
}
.smiles-line code {
  background: rgba(255,255,255,0.12);
  color: #f8fafc;
}
.header-status {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 6px;
}
.status-pill {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.status-ok { background: #065f46; color: #d1fae5; }
.status-provisional { background: #0369a1; color: #e0f2fe; border: 1px solid #38bdf8; }
.status-neutral { background: #334155; color: #e2e8f0; border: 1px solid #64748b; }
.status-warn { background: #991b1b; color: #fee2e2; }
.status-swap { background: #5b21b6; color: #ede9fe; }
.status-res { background: #92400e; color: #fef3c7; }
.audit-banner {
  padding: 10px 14px;
  border-radius: 7px;
  margin-bottom: 10px;
  border-left: 4px solid var(--line);
  font-size: 12.5px;
}
.audit-banner ul { margin: 4px 0 0 18px; padding: 0; }
.banner-danger { background: #fef2f2; border-color: #dc2626; color: #991b1b; }
.banner-swap { background: #f5f3ff; border-color: #7c3aed; color: #4c1d95; }
.banner-warn { background: #fffbeb; border-color: #d97706; color: #92400e; }
.banner-info { background: #f0f9ff; border-color: #0284c7; color: #075985; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px 12px;
}
.kpi-label { font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.kpi-value { font-size: 16px; font-weight: 700; margin: 2px 0; color: var(--ink); }
.kpi-detail { font-size: 11.5px; color: var(--muted); }
.selection-bar {
  background: #ffffff;
  border: 1px solid #93c5fd;
  border-radius: 8px;
  padding: 8px 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 14px;
}
.sel-title { font-weight: 700; color: #0369a1; white-space: nowrap; }
.sel-summary { flex: 1; font-size: 12.5px; color: var(--ink); }
.workbench-grid {
  display: grid;
  grid-template-columns: minmax(320px, 5fr) minmax(420px, 7fr);
  gap: 14px;
  margin-bottom: 14px;
}
.two-col-audit {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}
.corr2d-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 12px;
}
@media (max-width: 980px) {
  .workbench-grid, .two-col-audit { grid-template-columns: 1fr; }
}
.panel {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 14px 16px;
  margin-bottom: 14px;
}
.workbench-grid .panel, .two-col-audit .panel { margin-bottom: 0; }
.panel-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px;
  margin-bottom: 8px;
}
.panel h2 {
  margin: 0 0 3px;
  font-size: 15px;
  color: var(--ink);
}
.panel-caption {
  margin: 0 0 8px;
  font-size: 12px;
  color: var(--muted);
}
.panel-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.chk-inline { font-size: 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 3px; cursor: pointer; }
.ctrl-select {
  font-size: 12px;
  padding: 3px 6px;
  border: 1px solid var(--line);
  border-radius: 5px;
  background: #fff;
}
.btn-mini {
  border: 1px solid var(--line);
  background: #f8fafc;
  color: var(--ink);
  font-size: 11.5px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 5px;
  cursor: pointer;
}
.btn-mini:hover { background: #e2e8f0; }
.spec-readout {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 11.5px;
  color: var(--muted);
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 5px;
  padding: 4px 8px;
  margin-bottom: 8px;
}
.svg-wrap {
  width: 100%;
  overflow: hidden;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  background: #fff;
}
.structure-svg-wrap {
  max-width: 440px;
  max-height: 290px;
  margin: 0 auto;
}
.structure-svg-wrap svg {
  max-height: 286px;
  width: 100%;
  height: auto;
  display: block;
}
.empty-box {
  padding: 20px;
  text-align: center;
  color: var(--muted);
  background: #f8fafc;
  border: 1px dashed var(--line);
  border-radius: 6px;
  font-size: 12.5px;
}
.badge-legend, .target-chip-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}
.target-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: #f8fafc;
  font-size: 11.5px;
  cursor: pointer;
}
.target-chip .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.badge {
  display: inline-block;
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.03em;
}
.badge-exact-locked { background: #d1fae5; color: #065f46; }
.badge-exact { background: #e0f2fe; color: #075985; }
.badge-collective { background: #ccfbf1; color: #115e59; }
.badge-ambiguous { background: #fef3c7; color: #92400e; }
.badge-swap-set { background: #ede9fe; color: #5b21b6; }
.badge-provisional { background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; }
.badge-unassigned { background: #e2e8f0; color: #475569; }
.j-neg-pill {
  display: inline-block;
  padding: 0 4px;
  border-radius: 3px;
  background: #fee2e2;
  color: #991b1b;
  font-size: 10px;
  font-weight: 700;
}
.table-scroll { overflow-x: auto; }
.dossier-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}
.dossier-table th, .dossier-table td {
  padding: 6px 8px;
  border-bottom: 1px solid #e2e8f0;
  text-align: left;
  vertical-align: top;
}
.dossier-table th {
  background: #f8fafc;
  font-weight: 700;
  color: var(--muted);
  font-size: 11px;
  text-transform: uppercase;
}
.muted { color: var(--muted); font-size: 11px; }
.multiplet-card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px;
}
.multiplet-card {
  border: 1px solid var(--line);
  border-radius: 7px;
  padding: 8px;
  background: #ffffff;
  cursor: pointer;
}
.multiplet-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
  font-size: 12px;
}
.alt-set-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 10px;
}
.alt-card {
  border: 1px solid #c4b5fd;
  background: #faf5ff;
  border-radius: 7px;
  padding: 10px 12px;
}
.alt-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.alt-cand-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
  background: #ffffff;
  border: 1px solid #e9d5ff;
  border-radius: 5px;
  margin-bottom: 6px;
  font-size: 12px;
}
.dossier-footer {
  text-align: center;
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 18px;
}
/* Interactive highlight states */
.is-active {
  background-color: #e0f2fe !important;
  outline: 2px solid #0284c7;
}
.is-hover {
  background-color: #f0f9ff !important;
}
circle.dossier-atom.is-active {
  stroke: #dc2626 !important;
  fill: rgba(220, 38, 38, 0.16) !important;
  stroke-width: 2.6 !important;
}
circle.dossier-atom.is-hover {
  stroke: #0284c7 !important;
  fill: rgba(2, 132, 199, 0.14) !important;
}
rect.multiplet-band.is-active {
  fill-opacity: 0.30 !important;
  stroke-width: 2.2 !important;
}
.dossier-obs2d.is-active ellipse {
  fill-opacity: 0.32 !important;
  stroke-width: 2.2 !important;
}
.dossier-obs2d.is-active circle {
  r: 5.5;
  stroke: #0f172a !important;
  stroke-width: 1.8 !important;
}
</style>
"###;

const DOSSIER_JS: &str = r###"(function() {
  var dataEl = document.getElementById("dossier-data");
  if (!dataEl) return;
  var D = JSON.parse(dataEl.textContent || "{}");

  var state = {
    pinned: null,
    hover: null,
    specIdx: 0,
    viewHi: null,
    viewLo: null,
    showObs: true,
    showFit: true,
    showRes: true,
    showTrn: true,
    showWin: true
  };

  function escHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  var atomMap = {};
  (D.atoms || []).forEach(function(a) { atomMap[a.atom_idx] = a; });
  var multMap = {};
  (D.multiplets || []).forEach(function(m) { multMap[m.id] = m; });
  var obs2dMap = {};
  (D.obs2d || []).forEach(function(o) { obs2dMap[o.id] = o; });
  var tgtMap = {};
  (D.targets || []).forEach(function(t) { tgtMap[t.id] = t; });
  var resMap = {};
  (D.resonances || []).forEach(function(r) { resMap[r.id] = r; });

  function addAll(setObj, arr) {
    if (!arr) return;
    for (var i = 0; i < arr.length; i++) setObj[String(arr[i])] = true;
  }

  function expandSelection(sel) {
    var out = { atoms: {}, multiplets: {}, obs2d: {}, targets: {}, resonances: {}, label: "" };
    if (!sel) return out;
    if (sel.kind === "atom" && atomMap[sel.id]) {
      var a = atomMap[sel.id];
      out.atoms[String(a.atom_idx)] = true;
      addAll(out.targets, a.target_ids);
      addAll(out.resonances, a.resonance_ids);
      addAll(out.multiplets, a.multiplet_ids);
      addAll(out.obs2d, a.obs2d_ids);
      out.label = "Atom #" + (a.atom_idx + 1) + " (" + a.summary + " [" + a.badge + "])";
    } else if (sel.kind === "multiplet" && multMap[sel.id]) {
      var m = multMap[sel.id];
      out.multiplets[m.id] = true;
      addAll(out.atoms, m.atom_indices);
      addAll(out.resonances, m.resonance_ids);
      addAll(out.targets, m.target_ids);
      addAll(out.obs2d, m.obs2d_ids);
      out.label = "Multiplet " + m.label + " (" + m.lo_ppm.toFixed(3) + "-" + m.hi_ppm.toFixed(3) + " ppm)";
    } else if (sel.kind === "obs2d" && obs2dMap[sel.id]) {
      var o = obs2dMap[sel.id];
      out.obs2d[o.id] = true;
      addAll(out.atoms, o.atom_indices);
      addAll(out.resonances, o.resonance_ids);
      addAll(out.targets, o.target_ids);
      addAll(out.multiplets, o.multiplet_ids);
      out.label = "2D " + o.experiment + " " + o.id + " (" + o.f2_ppm.toFixed(3) + ", " + o.f1_ppm.toFixed(2) + " ppm)";
    } else if (sel.kind === "target" && tgtMap[sel.id]) {
      var t = tgtMap[sel.id];
      out.targets[t.id] = true;
      addAll(out.atoms, t.atom_indices);
      addAll(out.resonances, t.resonance_ids);
      addAll(out.multiplets, t.multiplet_ids);
      for (var k in obs2dMap) {
        if ((obs2dMap[k].target_ids || []).indexOf(t.id) >= 0) out.obs2d[k] = true;
      }
      out.label = "Target " + t.label;
    } else if (sel.kind === "link") {
      if (sel.resId && resMap[sel.resId]) {
        var r = resMap[sel.resId];
        out.resonances[r.id] = true;
        addAll(out.atoms, r.atom_indices);
        addAll(out.targets, r.target_ids);
        addAll(out.multiplets, r.multiplet_ids);
      }
      if (sel.targetId && tgtMap[sel.targetId]) {
        var tt = tgtMap[sel.targetId];
        out.targets[tt.id] = true;
        addAll(out.atoms, tt.atom_indices);
        addAll(out.multiplets, tt.multiplet_ids);
      }
      out.label = "Link " + (sel.resId || "") + " <-> " + (sel.targetId || "");
    } else if (sel.kind === "alt" && sel.pairings) {
      for (var p = 0; p < sel.pairings.length; p++) {
        var pr = sel.pairings[p];
        out.resonances[pr.resonance_id] = true;
        out.targets[pr.target_id] = true;
        if (tgtMap[pr.target_id]) addAll(out.atoms, tgtMap[pr.target_id].atom_indices);
        if (resMap[pr.resonance_id]) addAll(out.multiplets, resMap[pr.resonance_id].multiplet_ids);
      }
      out.label = "[SWAP-SET PREVIEW] " + sel.altId + " / " + sel.candId;
    }
    return out;
  }

  function applyHighlightClasses() {
    var active = expandSelection(state.pinned);
    var hover = expandSelection(state.hover);
    var summaryEl = document.getElementById("selection-summary");
    if (summaryEl) {
      if (state.pinned && active.label) {
        summaryEl.textContent = "Pinned: " + active.label;
      } else if (state.hover && hover.label) {
        summaryEl.textContent = "Hover: " + hover.label;
      } else {
        summaryEl.textContent = "Click or hover any atom, 1D multiplet, 2D cross-peak, or evidence row to trace bidirectional links.";
      }
    }

    function mark(selector, attr, activeMap, hoverMap) {
      var els = document.querySelectorAll(selector);
      for (var i = 0; i < els.length; i++) {
        var val = els[i].getAttribute(attr);
        els[i].classList.toggle("is-active", !!activeMap[val]);
        els[i].classList.toggle("is-hover", !!hoverMap[val] && !activeMap[val]);
      }
    }
    mark(".dossier-atom", "data-atom-idx", active.atoms, hover.atoms);
    mark(".multiplet-band, .multiplet-row, .multiplet-card", "data-multiplet-id", active.multiplets, hover.multiplets);
    mark(".dossier-obs2d, .corr-row", "data-obs2d-id", active.obs2d, hover.obs2d);
    mark(".target-chip", "data-target-id", active.targets, hover.targets);

    var links = document.querySelectorAll(".corr-link-row");
    for (var j = 0; j < links.length; j++) {
      var rid = links[j].getAttribute("data-res-id");
      var tid = links[j].getAttribute("data-target-id");
      var onAct = !!(active.resonances[rid] || active.targets[tid]);
      var onHov = !onAct && !!(hover.resonances[rid] || hover.targets[tid]);
      links[j].classList.toggle("is-active", onAct);
      links[j].classList.toggle("is-hover", onHov);
    }
  }

  function togglePin(sel) {
    if (state.pinned && JSON.stringify(state.pinned) === JSON.stringify(sel)) {
      state.pinned = null;
    } else {
      state.pinned = sel;
    }
    applyHighlightClasses();
  }

  function bindBidirectionalEvents() {
    var atoms = document.querySelectorAll(".dossier-atom");
    for (var i = 0; i < atoms.length; i++) {
      (function(el) {
        var idx = parseInt(el.getAttribute("data-atom-idx"), 10);
        el.addEventListener("click", function() { togglePin({ kind: "atom", id: idx }); });
        el.addEventListener("mouseenter", function() { state.hover = { kind: "atom", id: idx }; applyHighlightClasses(); });
        el.addEventListener("mouseleave", function() { state.hover = null; applyHighlightClasses(); });
      })(atoms[i]);
    }
    var mEls = document.querySelectorAll(".multiplet-band, .multiplet-row, .multiplet-card");
    for (var j = 0; j < mEls.length; j++) {
      (function(el) {
        var mid = el.getAttribute("data-multiplet-id");
        el.addEventListener("click", function(ev) {
          if (ev.target && ev.target.classList && ev.target.classList.contains("btn-zoom-multiplet")) return;
          togglePin({ kind: "multiplet", id: mid });
        });
        el.addEventListener("mouseenter", function() { state.hover = { kind: "multiplet", id: mid }; applyHighlightClasses(); });
        el.addEventListener("mouseleave", function() { state.hover = null; applyHighlightClasses(); });
      })(mEls[j]);
    }
    var oEls = document.querySelectorAll(".dossier-obs2d, .corr-row");
    for (var k = 0; k < oEls.length; k++) {
      (function(el) {
        var oid = el.getAttribute("data-obs2d-id");
        el.addEventListener("click", function() { togglePin({ kind: "obs2d", id: oid }); });
        el.addEventListener("mouseenter", function() { state.hover = { kind: "obs2d", id: oid }; applyHighlightClasses(); });
        el.addEventListener("mouseleave", function() { state.hover = null; applyHighlightClasses(); });
      })(oEls[k]);
    }
    var tEls = document.querySelectorAll(".target-chip");
    for (var t = 0; t < tEls.length; t++) {
      (function(el) {
        var tid = el.getAttribute("data-target-id");
        el.addEventListener("click", function() { togglePin({ kind: "target", id: tid }); });
      })(tEls[t]);
    }
    var lEls = document.querySelectorAll(".corr-link-row");
    for (var l = 0; l < lEls.length; l++) {
      (function(el) {
        var rid = el.getAttribute("data-res-id");
        var tid = el.getAttribute("data-target-id");
        el.addEventListener("click", function() { togglePin({ kind: "link", resId: rid, targetId: tid }); });
      })(lEls[l]);
    }
    var altBtns = document.querySelectorAll(".btn-preview-alt");
    for (var b = 0; b < altBtns.length; b++) {
      (function(el) {
        el.addEventListener("click", function() {
          var pairings = JSON.parse(el.getAttribute("data-pairings") || "[]");
          togglePin({
            kind: "alt",
            altId: el.getAttribute("data-alt-id"),
            candId: el.getAttribute("data-cand-id"),
            pairings: pairings
          });
        });
      })(altBtns[b]);
    }
  }

  var clearBtn = document.getElementById("btn-clear-selection");
  if (clearBtn) {
    clearBtn.addEventListener("click", function() { state.pinned = null; state.hover = null; applyHighlightClasses(); });
  }
  document.addEventListener("keydown", function(ev) {
    if (ev.key === "Escape") { state.pinned = null; state.hover = null; applyHighlightClasses(); }
  });

  var chkAtomNums = document.getElementById("chk-atom-numbers");
  if (chkAtomNums) {
    chkAtomNums.addEventListener("change", function() {
      var g = document.getElementById("structure-atom-labels");
      if (g) g.style.display = chkAtomNums.checked ? "inline" : "none";
    });
  }

  // ---- Interactive 1D Spectrum Zoom & Pan ----
  function currentSpec() {
    return (D.spectra && D.spectra[state.specIdx]) ? D.spectra[state.specIdx] : null;
  }

  function niceTicks(lo, hi, count) {
    var span = hi - lo;
    if (!(span > 1e-12)) return { ticks: [lo], dec: 2 };
    var raw = span / Math.max(2, count);
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / mag;
    var mult = norm <= 1.2 ? 1 : (norm <= 2.4 ? 2 : (norm <= 5.5 ? 5 : 10));
    var step = mult * mag;
    var k0 = Math.ceil(lo / step - 1e-9);
    var k1 = Math.floor(hi / step + 1e-9);
    var ticks = [];
    for (var k = k0; k <= k1 && ticks.length < 32; k++) {
      var v = k * step;
      if (Math.abs(v) < 1e-12) v = 0;
      if (v >= lo - 1e-9 * span && v <= hi + 1e-9 * span) ticks.push(v);
    }
    var dec = step >= 0.999 ? 0 : (step >= 0.099 ? 1 : (step >= 0.0099 ? 2 : 3));
    return { ticks: ticks, dec: dec };
  }

  function renderSpec1D() {
    var sp = currentSpec();
    var svg = document.getElementById("dossier-spec1d-svg");
    if (!sp || !svg) return;

    var hi = state.viewHi !== null ? state.viewHi : sp.ppm_hi;
    var lo = state.viewLo !== null ? state.viewLo : sp.ppm_lo;
    var span = Math.max(1e-6, hi - lo);
    var padL = 52, padR = 18, plotW = 750;
    var mainY0 = 18, mainY1 = 216, resY0 = 232, resY1 = 304;
    var mapX = function(p) { return padL + ((hi - p) / span) * plotW; };

    var idxs = [];
    for (var i = 0; i < sp.ppm.length; i++) {
      var p = sp.ppm[i];
      if (p <= hi + span * 0.02 && p >= lo - span * 0.02) idxs.push(i);
    }
    if (idxs.length < 2) {
      idxs = [];
      for (var k = 0; k < sp.ppm.length; k++) idxs.push(k);
    }
    var yMin = Infinity, yMax = -Infinity, rMax = 1e-9;
    for (var j = 0; j < idxs.length; j++) {
      var idx = idxs[j];
      var vo = sp.obs[idx];
      if (vo < yMin) yMin = vo;
      if (vo > yMax) yMax = vo;
      if (sp.fit && state.showFit) {
        var vf = sp.fit[idx];
        if (vf < yMin) yMin = vf;
        if (vf > yMax) yMax = vf;
      }
      if (sp.res) rMax = Math.max(rMax, Math.abs(sp.res[idx]));
    }
    if (!isFinite(yMin) || !isFinite(yMax) || Math.abs(yMax - yMin) < 1e-12) { yMin = -0.1; yMax = 1.0; }
    var yPad = 0.08 * Math.max(1e-6, yMax - yMin);
    var yLo = yMin - 0.5 * yPad, yHi = yMax + yPad;
    var mapY = function(v) { return mainY1 - Math.max(0, Math.min(1, (v - yLo) / (yHi - yLo))) * (mainY1 - mainY0); };
    var rLim = Math.max(1e-6, rMax * 1.15);
    var mapR = function(v) {
      var mid = 0.5 * (resY0 + resY1);
      var half = 0.5 * (resY1 - resY0);
      return mid - Math.max(-1, Math.min(1, v / rLim)) * half;
    };

    var buildPath = function(arr, yFn) {
      var d = [];
      for (var m = 0; m < idxs.length; m++) {
        var ix = idxs[m];
        var px = mapX(sp.ppm[ix]);
        if (px < padL - 2 || px > padL + plotW + 2) continue;
        d.push((d.length === 0 ? "M" : "L") + px.toFixed(2) + "," + yFn(arr[ix]).toFixed(2));
      }
      return d.join(" ");
    };

    var obsEl = document.getElementById("trace-obs");
    if (obsEl) {
      obsEl.style.display = state.showObs ? "inline" : "none";
      if (state.showObs) obsEl.setAttribute("d", buildPath(sp.obs, mapY));
    }
    var fitEl = document.getElementById("trace-fit");
    if (fitEl) {
      fitEl.style.display = (state.showFit && sp.fit) ? "inline" : "none";
      if (state.showFit && sp.fit) fitEl.setAttribute("d", buildPath(sp.fit, mapY));
    }
    var resEl = document.getElementById("trace-res");
    if (resEl) {
      resEl.style.display = (state.showRes && sp.res) ? "inline" : "none";
      if (state.showRes && sp.res) resEl.setAttribute("d", buildPath(sp.res, mapR));
    }

    var tickG = document.getElementById("spec1d-ticks");
    if (tickG) {
      var nt = niceTicks(lo, hi, 8);
      var htmlStr = "";
      for (var t = 0; t < nt.ticks.length; t++) {
        var tv = nt.ticks[t];
        var px = mapX(tv);
        htmlStr += '<line x1="' + px.toFixed(2) + '" y1="18" x2="' + px.toFixed(2) + '" y2="304" stroke="#e2e8f0" stroke-width="0.8"/>';
        htmlStr += '<text x="' + px.toFixed(2) + '" y="317" font-size="10" fill="#475569" text-anchor="middle">' + tv.toFixed(nt.dec) + '</text>';
      }
      htmlStr += '<text x="427" y="333" font-size="10.5" font-weight="600" fill="#334155" text-anchor="middle">' + escHtml(sp.nucleus) + ' \u03b4 (ppm)</text>';
      htmlStr += '<text x="14" y="117" font-size="9.5" font-weight="600" fill="#334155" transform="rotate(-90 14 117)" text-anchor="middle">Intensity</text>';
      htmlStr += '<text x="14" y="268" font-size="9.5" font-weight="600" fill="#b91c1c" transform="rotate(-90 14 268)" text-anchor="middle">Residual</text>';
      tickG.innerHTML = htmlStr;
    }

    var multG = document.getElementById("spec1d-multiplet-bands");
    if (multG) {
      var mHtml = "";
      (D.multiplets || []).forEach(function(m) {
        if (m.hi_ppm < lo || m.lo_ppm > hi) return;
        var x0 = mapX(Math.min(hi, m.hi_ppm));
        var x1 = mapX(Math.max(lo, m.lo_ppm));
        var bw = Math.max(6, x1 - x0);
        mHtml += '<rect class="multiplet-band" data-multiplet-id="' + escHtml(m.id) + '" x="' + x0.toFixed(2) + '" y="18" width="' + bw.toFixed(2) + '" height="198" fill="' + escHtml(m.color) + '" fill-opacity="0.12" stroke="' + escHtml(m.color) + '" stroke-width="1" style="cursor:pointer"><title>' + escHtml(m.label) + '</title></rect>';
      });
      multG.innerHTML = mHtml;
      var newBands = multG.querySelectorAll(".multiplet-band");
      for (var nb = 0; nb < newBands.length; nb++) {
        (function(el) {
          var mid = el.getAttribute("data-multiplet-id");
          el.addEventListener("click", function() { togglePin({ kind: "multiplet", id: mid }); });
          el.addEventListener("mouseenter", function() { state.hover = { kind: "multiplet", id: mid }; applyHighlightClasses(); });
          el.addEventListener("mouseleave", function() { state.hover = null; applyHighlightClasses(); });
        })(newBands[nb]);
      }
    }

    var trnG = document.getElementById("spec1d-transitions");
    if (trnG) {
      trnG.style.display = state.showTrn ? "inline" : "none";
      if (state.showTrn) {
        var tHtml = "";
        var baseY = mapY(Math.max(yLo, Math.min(yHi, 0)));
        (D.multiplets || []).forEach(function(m) {
          (m.transitions || []).forEach(function(tr) {
            if (tr.shift_ppm < lo || tr.shift_ppm > hi) return;
            var tx = mapX(tr.shift_ppm);
            var topY = baseY - tr.rel_intensity * (baseY - mainY0) * 0.45;
            tHtml += '<line x1="' + tx.toFixed(2) + '" y1="' + baseY.toFixed(2) + '" x2="' + tx.toFixed(2) + '" y2="' + topY.toFixed(2) + '" stroke="' + escHtml(m.color) + '" stroke-width="0.9" stroke-opacity="0.65"/>';
          });
        });
        trnG.innerHTML = tHtml;
      }
    }

    var resG = document.getElementById("spec1d-unassigned-bands");
    if (resG) {
      resG.style.display = state.showWin ? "inline" : "none";
      if (state.showWin) {
        var rHtml = "";
        (D.residuals || []).forEach(function(win) {
          if (win.hi_ppm < lo || win.lo_ppm > hi) return;
          var x0 = mapX(Math.min(hi, win.hi_ppm));
          var x1 = mapX(Math.max(lo, win.lo_ppm));
          var bw = Math.max(4, x1 - x0);
          rHtml += '<rect class="residual-band" data-residual-id="' + escHtml(win.id) + '" x="' + x0.toFixed(2) + '" y="18" width="' + bw.toFixed(2) + '" height="286" fill="#fef3c7" fill-opacity="0.6" stroke="#d97706" stroke-width="1" stroke-dasharray="3,2"/>';
        });
        resG.innerHTML = rHtml;
      }
    }
    applyHighlightClasses();
  }

  function zoomToRange(lo, hi) {
    var sp = currentSpec();
    if (!sp) return;
    var pad = Math.max(0.08, (hi - lo) * 0.45);
    state.viewLo = Math.max(sp.ppm_lo, lo - pad);
    state.viewHi = Math.min(sp.ppm_hi, hi + pad);
    renderSpec1D();
  }

  function zoomFactor(factor, centerPpm) {
    var sp = currentSpec();
    if (!sp) return;
    var hi = state.viewHi !== null ? state.viewHi : sp.ppm_hi;
    var lo = state.viewLo !== null ? state.viewLo : sp.ppm_lo;
    var c = (centerPpm !== undefined && centerPpm !== null) ? centerPpm : 0.5 * (hi + lo);
    var newSpan = Math.max(0.04, Math.min(sp.ppm_hi - sp.ppm_lo, (hi - lo) * factor));
    var frac = (hi - c) / Math.max(1e-9, hi - lo);
    var nHi = c + frac * newSpan;
    var nLo = nHi - newSpan;
    if (nLo < sp.ppm_lo) { nLo = sp.ppm_lo; nHi = Math.min(sp.ppm_hi, nLo + newSpan); }
    if (nHi > sp.ppm_hi) { nHi = sp.ppm_hi; nLo = Math.max(sp.ppm_lo, nHi - newSpan); }
    state.viewLo = nLo;
    state.viewHi = nHi;
    renderSpec1D();
  }

  function resetZoom() {
    state.viewHi = null;
    state.viewLo = null;
    renderSpec1D();
  }

  var selSpec = document.getElementById("sel-spectrum-1d");
  if (selSpec) selSpec.addEventListener("change", function() {
    state.specIdx = parseInt(selSpec.value, 10) || 0;
    resetZoom();
  });
  var bindChk = function(id, key) {
    var el = document.getElementById(id);
    if (el) el.addEventListener("change", function() { state[key] = el.checked; renderSpec1D(); });
  };
  bindChk("chk-layer-obs", "showObs");
  bindChk("chk-layer-fit", "showFit");
  bindChk("chk-layer-res", "showRes");
  bindChk("chk-layer-trn", "showTrn");
  bindChk("chk-layer-win", "showWin");

  var zin = document.getElementById("btn-zoom-in");
  if (zin) zin.addEventListener("click", function() { zoomFactor(0.5); });
  var zout = document.getElementById("btn-zoom-out");
  if (zout) zout.addEventListener("click", function() { zoomFactor(2.0); });
  var zrst = document.getElementById("btn-zoom-reset");
  if (zrst) zrst.addEventListener("click", resetZoom);

  var zoomBtns = document.querySelectorAll(".btn-zoom-multiplet");
  for (var zb = 0; zb < zoomBtns.length; zb++) {
    (function(btn) {
      btn.addEventListener("click", function() {
        var lo = parseFloat(btn.getAttribute("data-lo"));
        var hi = parseFloat(btn.getAttribute("data-hi"));
        var mid = btn.getAttribute("data-multiplet-id");
        if (isFinite(lo) && isFinite(hi)) zoomToRange(lo, hi);
        if (mid) { state.pinned = { kind: "multiplet", id: mid }; applyHighlightClasses(); }
      });
    })(zoomBtns[zb]);
  }

  var specSvg = document.getElementById("dossier-spec1d-svg");
  if (specSvg) {
    var dragMode = null, dragX0 = 0, dragLo0 = 0, dragHi0 = 0;
    var clientToSvgX = function(clientX) {
      var r = specSvg.getBoundingClientRect();
      return ((clientX - r.left) / Math.max(1, r.width)) * 820.0;
    };
    var svgXToPpm = function(sx) {
      var sp = currentSpec();
      if (!sp) return 0;
      var hi = state.viewHi !== null ? state.viewHi : sp.ppm_hi;
      var lo = state.viewLo !== null ? state.viewLo : sp.ppm_lo;
      var t = Math.max(0, Math.min(1, (sx - 52.0) / 750.0));
      return hi - t * (hi - lo);
    };

    specSvg.addEventListener("mousedown", function(ev) {
      var sx = clientToSvgX(ev.clientX);
      if (sx < 52 || sx > 802) return;
      var sp = currentSpec();
      if (!sp) return;
      dragX0 = sx;
      dragHi0 = state.viewHi !== null ? state.viewHi : sp.ppm_hi;
      dragLo0 = state.viewLo !== null ? state.viewLo : sp.ppm_lo;
      dragMode = ev.shiftKey ? "pan" : "brush";
    });

    window.addEventListener("mousemove", function(ev) {
      var sp = currentSpec();
      if (!sp) return;
      var sx = clientToSvgX(ev.clientX);
      var readout = document.getElementById("spec1d-readout");
      var curLine = document.getElementById("spec1d-cursor-line");
      if (sx >= 52 && sx <= 802 && readout) {
        var ppm = svgXToPpm(sx);
        if (curLine) {
          curLine.setAttribute("x1", sx.toFixed(1));
          curLine.setAttribute("x2", sx.toFixed(1));
          curLine.setAttribute("visibility", "visible");
        }
        var nearest = 0, bestD = Infinity;
        for (var i = 0; i < sp.ppm.length; i++) {
          var d = Math.abs(sp.ppm[i] - ppm);
          if (d < bestD) { bestD = d; nearest = i; }
        }
        var msg = "\u03b4 = " + ppm.toFixed(3) + " ppm | obs = " + sp.obs[nearest].toExponential(2);
        if (sp.fit) msg += " | fit = " + sp.fit[nearest].toExponential(2);
        if (sp.res) msg += " | res = " + sp.res[nearest].toExponential(2);
        readout.textContent = msg;
      }
      if (!dragMode) return;
      if (dragMode === "brush") {
        var bx = Math.min(dragX0, Math.max(52, Math.min(802, sx)));
        var bw = Math.abs(Math.max(52, Math.min(802, sx)) - dragX0);
        var brush = document.getElementById("spec1d-zoom-brush");
        if (brush) {
          brush.setAttribute("x", bx.toFixed(1));
          brush.setAttribute("y", "18");
          brush.setAttribute("width", bw.toFixed(1));
          brush.setAttribute("height", "286");
          brush.setAttribute("visibility", "visible");
        }
      } else if (dragMode === "pan") {
        var span = dragHi0 - dragLo0;
        var dppm = ((sx - dragX0) / 750.0) * span;
        var nHi = Math.min(sp.ppm_hi, Math.max(sp.ppm_lo + span, dragHi0 + dppm));
        var nLo = nHi - span;
        state.viewHi = nHi;
        state.viewLo = nLo;
        renderSpec1D();
      }
    });

    window.addEventListener("mouseup", function(ev) {
      if (!dragMode) return;
      var sx = Math.max(52, Math.min(802, clientToSvgX(ev.clientX)));
      var brush = document.getElementById("spec1d-zoom-brush");
      if (brush) brush.setAttribute("visibility", "hidden");
      if (dragMode === "brush" && Math.abs(sx - dragX0) > 8) {
        var p1 = svgXToPpm(dragX0);
        var p2 = svgXToPpm(sx);
        state.viewLo = Math.min(p1, p2);
        state.viewHi = Math.max(p1, p2);
        renderSpec1D();
      }
      dragMode = null;
    });

    specSvg.addEventListener("wheel", function(ev) {
      ev.preventDefault();
      var sx = clientToSvgX(ev.clientX);
      var cPpm = svgXToPpm(sx);
      zoomFactor(ev.deltaY < 0 ? 0.78 : 1.28, cPpm);
    }, { passive: false });

    specSvg.addEventListener("dblclick", resetZoom);
  }

  bindBidirectionalEvents();
  applyHighlightClasses();
})();
"###;
