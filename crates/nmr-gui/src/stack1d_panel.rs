//! Interactive Multi-Spectrum 1D Comparison, Overlay, Tilted Stack, Difference & Kinetics Array
//! Studio (`T14.3`, native desktop & `wasm32-unknown-unknown`).
//!
//! Provenance: Clean-room original implementation derived strictly from peer-reviewed literature
//! and open numerical analysis / spectroscopic visualization principles (zero external source
//! code, macros, or proprietary product conventions inspected):
//! - Savorani, F., Tomasi, G. & Engelsen, S. B. (*J. Magn. Reson.* **2010**, 202, 190–202) —
//!   interval correlation shifting via fast Fourier transform (`FFT`) cross-correlation
//!   for regional peak-drift alignment across 1D NMR spectral arrays.
//! - Cooley, J. W. & Tukey, J. W. (*Math. Comput.* **1965**, 19, 297–301) — radix-2 fast Fourier
//!   transform (`FFT` / `IFFT`) for zero-padded linear cross-correlation.
//! - Keys, R. G. (*IEEE Trans. Acoust. Speech Signal Process.* **1981**, 29, 1153–1160) — cubic
//!   convolution (`Catmull–Rom`) sub-sample spectral interpolation.
//! - Craig, A., Cloarec, O., Holmes, E., Nicholson, J. K. & Lindon, J. C. (*Anal. Chem.* **2006**,
//!   78, 2262–2267) — scaling and normalization methods (total spectral area and internal
//!   reference peak height / integral scaling) for quantitative 1D NMR array analysis.
//! - Mayer, M. & Meyer, B. (*Angew. Chem. Int. Ed.* **1999**, 38, 1784–1788) — Saturation Transfer
//!   Difference (`STD`) NMR difference spectroscopy ($S_{\text{off}}(\delta) - \alpha S_{\text{on}}(\delta)$).
//! - Dalvit, C., Fogliatto, G., Stewart, A., Veronesi, M. & Stockman, B. (*J. Biomol. NMR*
//!   **2001**, 21, 349–359) — Water-Ligand Observed via Gradient Spectroscopy (`WaterLOGSY`) 1D
//!   ligand-binding arrays.

use std::f64::consts::PI;
use std::fmt::Write as _;

use eframe::egui;
use nmr_core::metabolomics::CohortSample1D;
use nmr_core::multiplet::{
    analyze_multiplet_peaks, build_tree_levels, format_journal_nmr_report, CouplingConstant,
    JournalNmrReport, LeaningDirection, MultipletAnalysis, MultipletClass, MultipletConfig,
    MultipletSubPeak, PublicationStyle, ReportNucleus, ReportedSignal, TextEncoding,
};
use nmr_core::nmr1d::{
    apply_apodization_1d, apply_phase_1d, auto_calibrate_solvent_1d, auto_phase_and_apply_1d,
    correct_baseline_1d, estimate_noise_sigma_1d, fft_1d, hilbert_reconstruct_imaginary_1d,
    lookup_deuterated_solvent, match_trace_impurities, pick_peaks_1d, solvent_residual_shifts,
    synthesize_fid_1d, zero_fill_pow2_1d, Apodization1D, AutoPhase1DConfig, BaselineConfig1D,
    BaselineMethod1D, Experiment1DKind, Nucleus1D, PeakPickConfig1D, Pivot1D, Spectrum1D,
    SyntheticLine1D,
};
use nmr_core::ops::fft_arbitrary_in_place;
use nmr_core::spectrum::AxisPpm;

use crate::chem_canvas::{ChemDrawPanel, HoverTarget};
use crate::interaction_grammar::{gain_after, SignalDirection};
use crate::label_layout::{
    band_offsets_below, default_offsets_above, place_labels, LabelCandidate,
};
use crate::undo_journal::{KeyedSnapshotStack, SpectrumKey};
use crate::vnmrj_rail::{
    draw_folder_tab_themed, paint_rail_backdrop, paint_rail_slot, RailColorGroup, RAIL_SLOT_GAP_PX,
    RAIL_SLOT_SIZE, RAIL_WIDTH_PX,
};
use crate::workbench_mode::TYPE_CAPTION_PX;
use nmr_core::chem_mol::{
    build_symmetry_constraint_map, parse_smiles, write_canonical_smiles, Molecule,
    SymmetryConstraintMap,
};
use nmr_core::chem_render::{BondOrder, RenderScene, SpectrumSignal1D};
use nmr_core::dossier_export::{
    audit_1d_residuals, render_assignment_dossier_html, render_assignment_dossier_pdf,
    AssignmentDossierInput, DossierSpectrum1D, QmMultipletFitResult, ResidualAudit1D,
    UnassignedResidualWindow,
};
use nmr_core::evidence_graph::{
    EvidenceGraph, ExperimentKind, MultipletFitSummary, ReferencingAudit, SpectralAnchor,
};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_first_order_multiplet, fit_qm_multiplet, format_se_sigfigs,
    format_value_with_se_hz, format_value_with_se_ppm, CouplingSignStatus, MultipletFitModel,
    QmCoupling, QmFitConfig, QmFitResult, QmLineshapeConfig, QmParamStdErrors, QmSpin,
    QmSpinSystem, QmStopReason, QmTransition, MAX_QM_SPINS,
};
use nmr_core::qm_whole_mol::{
    fit_whole_molecule_1d, simulate_partitioned_transitions, ContinuationSchedule,
    NuisanceMaskConfig, WholeMolFitConfig, WholeMolPartitionConfig,
};

/// Primary interactive tool mode on the 1D NMR canvas and left vertical tool rail.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToolMode1d {
    /// Two-click (`Click 1 -> Click 2`) or click-and-drag horizontal chemical-shift zoom (`Z`).
    #[default]
    Zoom,
    /// Free horizontal chemical-shift + vertical baseline drag pan (`H`).
    Pan,
    /// Real-time `60 fps` mouse-drag interactive `PH0` (Left-Drag) & `PH1` (Right/Alt-Drag) phasing (`P`).
    Phase,
    /// Click-peak chemical-shift axis calibration popover (`R`).
    Reference,
    /// Drag-to-integrate region creation + click-integral normalization popover (`I`).
    IntegrateRoi,
    /// Drag-to-multiplet Hoye recursive `J`-tree analysis (`M`).
    Multiplet,
    /// Draggable SNR threshold bar + click-to-add/remove peak picking (`K`).
    PeakPick,
    /// 1D horizontal ppm window / 2D box context lasso (`L`).
    RegionLasso,
}

impl ToolMode1d {
    pub const ALL: [Self; 8] = [
        Self::Zoom,
        Self::Pan,
        Self::Phase,
        Self::Reference,
        Self::IntegrateRoi,
        Self::Multiplet,
        Self::PeakPick,
        Self::RegionLasso,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Zoom => "Zoom Box (zm)",
            Self::Pan => "Pan (mv)",
            Self::Phase => "Phase (ph)",
            Self::Reference => "Reference (rf)",
            Self::IntegrateRoi => "Integrate (pi)",
            Self::Multiplet => "Multiplet (mp)",
            Self::PeakPick => "Peaks (kr)",
            Self::RegionLasso => "Lasso (rl)",
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Zoom => "zm",
            Self::Pan => "mv",
            Self::Phase => "ph",
            Self::Reference => "rf",
            Self::IntegrateRoi => "pi",
            Self::Multiplet => "mp",
            Self::PeakPick => "kr",
            Self::RegionLasso => "rl",
        }
    }

    pub const fn icon(self) -> Icon1d {
        match self {
            Self::Zoom => Icon1d::Zoom,
            Self::Pan => Icon1d::Pan,
            Self::Phase => Icon1d::Phase,
            Self::Reference => Icon1d::Reference,
            Self::IntegrateRoi => Icon1d::Integrate,
            Self::Multiplet => Icon1d::Multiplet,
            Self::PeakPick => Icon1d::PeakPick,
            Self::RegionLasso => Icon1d::RegionLasso,
        }
    }

    /// VnmrJ functional color-coding family for this 1D mouse mode.
    pub const fn color_group(self) -> RailColorGroup {
        match self {
            Self::Zoom | Self::Pan => RailColorGroup::Navigation,
            Self::Reference | Self::RegionLasso => RailColorGroup::MeasureReference,
            Self::PeakPick | Self::IntegrateRoi | Self::Multiplet => RailColorGroup::PickQuantify,
            Self::Phase => RailColorGroup::ProcessingScale,
        }
    }

    pub const fn tooltip(self) -> &'static str {
        match self {
            Self::Zoom => {
                "Zoom [Z]: Click 1st point -> Click 2nd point (or Click-Drag) to zoom horizontally; Scroll wheel scales peak intensity"
            }
            Self::Pan => {
                "Pan [H]: Drag horizontally across chemical shift and vertically to position the baseline"
            }
            Self::Phase => {
                "Interactive Phase [P]: Drag Up/Down = PH0; Right-Drag (or Alt/Ctrl+Drag) Up/Down = PH1 around Pivot; Click/Space sets Pivot"
            }
            Self::Reference => {
                "Chemical Shift Reference [R]: Click any resonance peak to calibrate its chemical shift (TMS, CDCl3, DMSO-d6, D2O, or custom ppm)"
            }
            Self::IntegrateRoi => {
                "Integrate [I]: Drag horizontally across a peak/multiplet to integrate; Click an integral bracket to normalize (1H/2H/3H), split, or delete"
            }
            Self::Multiplet => {
                "Multiplet Analysis [M]: Drag across a coupled multiplet to extract J-couplings, splitting tree rungs, and journal report entry"
            }
            Self::PeakPick => {
                "Peak Pick & Threshold [K]: Drag the horizontal SNR threshold line, click spectrum to add a manual peak, or click x on a peak flag to remove"
            }
            Self::RegionLasso => {
                "Region Lasso [L]: Drag a 1D ppm window (or 2D HSQC box) to capture peaks, multiplets, residuals, and EvidenceGraph context"
            }
        }
    }
}

/// Active analytical tab in the 1D workstation / unified 3-zone bottom drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorTab1d {
    #[default]
    Peaks,
    Multiplets,
    Integrals,
    PhaseBaseline,
    MultiTraceStack,
    Signals,
    Assignments,
    Residuals,
    Simulation,
}

impl InspectorTab1d {
    /// Coordinated 6-tab small-molecule QM workbench drawer (`Spec 24 T30.3 Zone 3`).
    pub const SMALL_MOL_TABS: [Self; 6] = [
        Self::Signals,
        Self::Peaks,
        Self::Integrals,
        Self::Assignments,
        Self::Residuals,
        Self::Simulation,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Peaks => "Peaks",
            Self::Multiplets => "Multiplets",
            Self::Integrals => "Integrals",
            Self::PhaseBaseline => "Processing",
            Self::MultiTraceStack => "Stack",
            Self::Signals => "Signals",
            Self::Assignments => "Assignments",
            Self::Residuals => "Residuals",
            Self::Simulation => "Simulation",
        }
    }
}

/// Summary of a picked 1D or 2D peak inside a UI region lasso (`Spec 24 T30.6`).
/// Original workbench UI projection built over `nmr_core::evidence_graph`.
#[derive(Clone, Debug, PartialEq)]
pub struct UiRegionPeakSummary {
    pub ppm: f64,
    pub f1_ppm: Option<f64>,
    pub intensity: f64,
    pub snr: Option<f64>,
    pub fwhm_hz: Option<f64>,
    pub label: String,
}

/// Summary of a fitted multiplet inside a UI region lasso (`Spec 24 T30.6`).
/// Original workbench UI projection carrying signed couplings from `nmr_core::qm_multiplet`.
#[derive(Clone, Debug, PartialEq)]
pub struct UiRegionMultipletSummary {
    pub label: String,
    pub center_ppm: f64,
    pub multiplicity: String,
    pub couplings_hz: Vec<f64>,
    pub fwhm_hz: Option<f64>,
    pub rms_residual: Option<f64>,
    pub r_squared: Option<f64>,
    pub integral: Option<f64>,
    pub fit_model: Option<MultipletFitModel>,
}

/// Interactive 1D horizontal ppm-window or 2D box selection exported to clipboard / MCP (`T30.6`).
/// Mirrors `mcp_bridge::ActiveRegionSelection` field-for-field for zero-copy adapter wiring.
#[derive(Clone, Debug, PartialEq)]
pub struct UiRegionSelection {
    pub experiment: ExperimentKind,
    pub experiment_label: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub f1_lo_ppm: Option<f64>,
    pub f1_hi_ppm: Option<f64>,
    pub point_count: usize,
    pub rms_residual: Option<f64>,
    pub max_abs_residual: Option<f64>,
    pub nearby_peaks: Vec<UiRegionPeakSummary>,
    pub fitted_multiplets: Vec<UiRegionMultipletSummary>,
    pub linked_observation_ids: Vec<String>,
    pub linked_resonance_ids: Vec<String>,
    pub linked_target_ids: Vec<String>,
    pub linked_alternative_set_ids: Vec<String>,
    pub summary_markdown: Option<String>,
}

impl UiRegionSelection {
    /// Format a structured markdown context digest suitable for clipboard copy (`ctx.copy_text`)
    /// or MCP region inspection.
    pub fn build_context_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "## NMR Region Selection ({})", self.experiment_label);
        if let (Some(f1_lo), Some(f1_hi)) = (self.f1_lo_ppm, self.f1_hi_ppm) {
            let _ = writeln!(
                out,
                "- Window: F2 `{:.4}..{:.4} ppm`, F1 `{:.2}..{:.2} ppm` ({} pts)",
                self.lo_ppm, self.hi_ppm, f1_lo, f1_hi, self.point_count
            );
        } else {
            let _ = writeln!(
                out,
                "- Window: F2 `{:.4}..{:.4} ppm` ({} pts)",
                self.lo_ppm, self.hi_ppm, self.point_count
            );
        }
        if let Some(rms) = self.rms_residual {
            let max_r = self.max_abs_residual.unwrap_or(rms);
            let _ = writeln!(
                out,
                "- Fit Residual: RMS `{:.4e}`, max |res| `{:.4e}`",
                rms, max_r
            );
        }
        if !self.nearby_peaks.is_empty() {
            let _ = writeln!(out, "- Nearby Peaks ({}):", self.nearby_peaks.len());
            for pk in &self.nearby_peaks {
                if let Some(f1) = pk.f1_ppm {
                    let _ = writeln!(
                        out,
                        "  - `{:.4}` / `{:.2}` ppm (I={:.3}) {}",
                        pk.ppm, f1, pk.intensity, pk.label
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  - `{:.4} ppm` (I={:.3}) {}",
                        pk.ppm, pk.intensity, pk.label
                    );
                }
            }
        }
        if !self.fitted_multiplets.is_empty() {
            let _ = writeln!(
                out,
                "- Fitted Multiplets ({}):",
                self.fitted_multiplets.len()
            );
            for m in &self.fitted_multiplets {
                let is_first_order = m.fit_model == Some(MultipletFitModel::FirstOrder);
                let model_tag = match m.fit_model {
                    Some(MultipletFitModel::FirstOrder) => "First-order ",
                    Some(MultipletFitModel::Qm) => "QM ",
                    None => "",
                };
                let js: Vec<String> = m
                    .couplings_hz
                    .iter()
                    .map(|j| {
                        if is_first_order || m.fit_model.is_none() {
                            format!("|J|={:.2} Hz", j.abs())
                        } else {
                            format!("{j:+.2} Hz")
                        }
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "  - {} @ `{:.4} ppm` ({model_tag}{}) J=[{}] RMS={}",
                    m.label,
                    m.center_ppm,
                    m.multiplicity,
                    js.join(", "),
                    m.rms_residual
                        .map(|v| format!("{v:.4e}"))
                        .unwrap_or_else(|| "-".to_string())
                );
            }
        }
        if !self.linked_target_ids.is_empty() || !self.linked_observation_ids.is_empty() {
            let _ = writeln!(
                out,
                "- Evidence Graph: obs={:?}, res={:?}, targets={:?}, alts={:?}",
                self.linked_observation_ids,
                self.linked_resonance_ids,
                self.linked_target_ids,
                self.linked_alternative_set_ids
            );
        }
        out
    }

    /// Serialize to a deterministic `serde_json::Value` mirroring `ActiveRegionSelection`.
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "experiment": format!("{:?}", self.experiment),
            "experiment_label": self.experiment_label,
            "lo_ppm": self.lo_ppm,
            "hi_ppm": self.hi_ppm,
            "f1_lo_ppm": self.f1_lo_ppm,
            "f1_hi_ppm": self.f1_hi_ppm,
            "point_count": self.point_count,
            "rms_residual": self.rms_residual,
            "max_abs_residual": self.max_abs_residual,
            "nearby_peaks": self.nearby_peaks.iter().map(|p| serde_json::json!({
                "ppm": p.ppm,
                "f1_ppm": p.f1_ppm,
                "intensity": p.intensity,
                "snr": p.snr,
                "fwhm_hz": p.fwhm_hz,
                "label": p.label,
            })).collect::<Vec<_>>(),
            "fitted_multiplets": self.fitted_multiplets.iter().map(|m| serde_json::json!({
                "label": m.label,
                "center_ppm": m.center_ppm,
                "multiplicity": m.multiplicity,
                "couplings_hz": m.couplings_hz,
                "fwhm_hz": m.fwhm_hz,
                "rms_residual": m.rms_residual,
                "r_squared": m.r_squared,
                "integral": m.integral,
                "fit_model": m.fit_model,
            })).collect::<Vec<_>>(),
            "linked_observation_ids": self.linked_observation_ids,
            "linked_resonance_ids": self.linked_resonance_ids,
            "linked_target_ids": self.linked_target_ids,
            "linked_alternative_set_ids": self.linked_alternative_set_ids,
            "summary_markdown": self.summary_markdown,
        })
    }
}

/// Suppress negative-zero float formatting artifacts (`-0.000` -> `0.000`).
#[inline]
pub fn clean_zero(v: f64, eps: f64) -> f64 {
    if !v.is_finite() || v.abs() < eps {
        0.0
    } else {
        v
    }
}

/// Proton resonance group in an active 2D molecular structure (`Spec 24 B5`).
#[derive(Clone, Debug, PartialEq)]
pub struct StructureHGroup {
    pub group_id: usize,
    pub atom_indices: Vec<usize>,
    pub label: String,
    pub n_protons: usize,
    pub shift_ppm: f64,
    pub is_aromatic: bool,
}

/// Heavy-atom-bond-mediated homonuclear H-H scalar coupling edge between two [`StructureHGroup`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct StructureHEdge {
    pub target_group: usize,
    pub partner_group: usize,
    pub heavy_bond_dist: usize,
    pub est_j_hz: f64,
}

/// Homonuclear ¹H coupling topology extracted from an active structure + predicted/experimental shifts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StructureHTopology {
    pub groups: Vec<StructureHGroup>,
    pub edges: Vec<StructureHEdge>,
}

impl StructureHTopology {
    /// Extract magnetically grouped proton resonances and 3/4-bond H-H couplings from `scene` + `cached_1h`.
    pub fn from_scene_and_1h(
        scene: &RenderScene,
        cached_1h: &[SpectrumSignal1D],
        signals: &[FittedSignalRecord],
    ) -> Option<Self> {
        if scene.atoms.is_empty() || cached_1h.is_empty() {
            return None;
        }
        let n_atoms = scene.atoms.len();
        let mut adj: Vec<Vec<(usize, BondOrder)>> = vec![Vec::new(); n_atoms];
        let mut atom_is_aromatic = vec![false; n_atoms];
        for b in &scene.bonds {
            if b.a < n_atoms && b.b < n_atoms && b.a != b.b {
                adj[b.a].push((b.b, b.order));
                adj[b.b].push((b.a, b.order));
                if b.order == BondOrder::Aromatic {
                    atom_is_aromatic[b.a] = true;
                    atom_is_aromatic[b.b] = true;
                }
            }
        }
        // Also detect alternating 6-membered conjugated rings when aromatic bonds were imported as alternating C=C.
        for start in 0..n_atoms {
            if atom_is_aromatic[start] || scene.atoms[start].label != "C" {
                continue;
            }
            let has_dbl = adj[start].iter().any(|&(_, o)| o == BondOrder::Double);
            if !has_dbl {
                continue;
            }
            // BFS length-5 path back to `start` using ring atoms
            let mut stack = vec![(start, 0usize, 1u64 << (start.min(63)))];
            while let Some((cur, depth, mask)) = stack.pop() {
                if depth == 5 {
                    if adj[cur].iter().any(|&(nb, _)| nb == start) {
                        atom_is_aromatic[start] = true;
                        break;
                    }
                    continue;
                }
                for &(nb, o) in &adj[cur] {
                    if nb < 64
                        && (mask & (1u64 << nb)) == 0
                        && matches!(
                            o,
                            BondOrder::Single | BondOrder::Double | BondOrder::Aromatic
                        )
                    {
                        stack.push((nb, depth + 1, mask | (1u64 << nb)));
                    }
                }
            }
        }

        let mut groups = Vec::with_capacity(cached_1h.len());
        for (idx, hs) in cached_1h.iter().enumerate() {
            let mut shift_ppm = hs.ppm;
            if let Some(matched_sig) = signals.iter().find(|s| {
                !s.atom_indices.is_empty()
                    && s.atom_indices.iter().any(|a| hs.atom_indices.contains(a))
                    && (s.center_ppm - hs.ppm).abs() <= 0.65
            }) {
                shift_ppm = matched_sig.center_ppm;
            } else if let Some(near_sig) = signals
                .iter()
                .min_by(|a, b| {
                    (a.center_ppm - hs.ppm)
                        .abs()
                        .total_cmp(&(b.center_ppm - hs.ppm).abs())
                })
                .filter(|s| (s.center_ppm - hs.ppm).abs() <= 0.25)
            {
                shift_ppm = near_sig.center_ppm;
            }
            let label = hs
                .assignment_label
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    hs.atom_indices
                        .first()
                        .and_then(|&ai| scene.atoms.get(ai))
                        .map(|a| format!("H-{}{}", a.label, ai_plus1(&hs.atom_indices)))
                        .unwrap_or_else(|| format!("H-{}", idx + 1))
                });
            let is_aromatic = hs
                .atom_indices
                .iter()
                .any(|&ai| ai < n_atoms && atom_is_aromatic[ai]);
            groups.push(StructureHGroup {
                group_id: idx,
                atom_indices: hs.atom_indices.clone(),
                label,
                n_protons: (hs.integral.round() as usize).clamp(1, 9),
                shift_ppm,
                is_aromatic,
            });
        }

        let mut edges = Vec::new();
        for a in 0..groups.len() {
            let mut dist = vec![usize::MAX; n_atoms];
            let mut prev = vec![usize::MAX; n_atoms];
            let mut q = std::collections::VecDeque::new();
            for &ai in &groups[a].atom_indices {
                if ai < n_atoms {
                    dist[ai] = 0;
                    q.push_back(ai);
                }
            }
            while let Some(u) = q.pop_front() {
                if dist[u] >= 2 {
                    continue;
                }
                for &(v, _) in &adj[u] {
                    if dist[v] == usize::MAX {
                        dist[v] = dist[u] + 1;
                        prev[v] = u;
                        q.push_back(v);
                    }
                }
            }
            for b in 0..groups.len() {
                if a == b {
                    continue;
                }
                let best_atom = groups[b]
                    .atom_indices
                    .iter()
                    .copied()
                    .filter(|&ai| ai < n_atoms && dist[ai] != usize::MAX)
                    .min_by_key(|&ai| dist[ai]);
                let Some(end_ai) = best_atom else {
                    continue;
                };
                let d = dist[end_ai];
                if d == 1 {
                    let est_j = if groups[a].is_aromatic && groups[b].is_aromatic {
                        7.7
                    } else {
                        7.1
                    };
                    edges.push(StructureHEdge {
                        target_group: a,
                        partner_group: b,
                        heavy_bond_dist: 1,
                        est_j_hz: est_j,
                    });
                } else if d == 2 && groups[a].is_aromatic && groups[b].is_aromatic {
                    let mid = prev[end_ai];
                    let path_all_aromatic = mid < n_atoms && atom_is_aromatic[mid];
                    if path_all_aromatic {
                        edges.push(StructureHEdge {
                            target_group: a,
                            partner_group: b,
                            heavy_bond_dist: 2,
                            est_j_hz: 1.6,
                        });
                    }
                }
            }
        }
        Some(Self { groups, edges })
    }
}

fn ai_plus1(indices: &[usize]) -> usize {
    indices.first().map(|i| i + 1).unwrap_or(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PeakFlagLayoutKey {
    plot_min_x_bits: u32,
    plot_min_y_bits: u32,
    plot_max_x_bits: u32,
    plot_max_y_bits: u32,
    lo_bits: u64,
    hi_bits: u64,
    y_base_bits: u32,
    y_px_per_unit_bits: u64,
    ref_trace_idx: usize,
    selected_peak_idx: Option<usize>,
    show_peak_labels: bool,
    peak_labels_in_hz: bool,
    show_multiplet_boxes: bool,
    show_integral_curves: bool,
    peak_pick_mode: bool,
    n_peaks: usize,
    peaks_hash: u64,
}

fn compute_peak_flag_layout_key(
    state: &Stack1dState,
    plot_rect: egui::Rect,
    lo: f64,
    hi: f64,
    y_base: f32,
    y_px_per_unit: f64,
) -> PeakFlagLayoutKey {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for pk in &state.picked_peaks {
        mix(&mut h, &pk.ppm.to_bits().to_le_bytes());
        mix(&mut h, &pk.height.to_bits().to_le_bytes());
        mix(&mut h, &[u8::from(pk.is_solvent_or_impurity)]);
    }
    for sig in &state.fitted_signals {
        mix(&mut h, &sig.center_ppm.to_bits().to_le_bytes());
    }
    for (&sig_idx, &off) in &state.multiplet_label_offsets {
        mix(&mut h, &sig_idx.to_le_bytes());
        mix(&mut h, &off.x.to_bits().to_le_bytes());
        mix(&mut h, &off.y.to_bits().to_le_bytes());
    }
    PeakFlagLayoutKey {
        plot_min_x_bits: plot_rect.min.x.to_bits(),
        plot_min_y_bits: plot_rect.min.y.to_bits(),
        plot_max_x_bits: plot_rect.max.x.to_bits(),
        plot_max_y_bits: plot_rect.max.y.to_bits(),
        lo_bits: lo.to_bits(),
        hi_bits: hi.to_bits(),
        y_base_bits: y_base.to_bits(),
        y_px_per_unit_bits: y_px_per_unit.to_bits(),
        ref_trace_idx: state.safe_ref_trace_idx(),
        selected_peak_idx: state.selected_peak_idx,
        show_peak_labels: state.show_peak_labels,
        peak_labels_in_hz: state.peak_labels_in_hz,
        show_multiplet_boxes: state.show_multiplet_boxes,
        show_integral_curves: state.show_integral_curves,
        peak_pick_mode: state.tool_mode == ToolMode1d::PeakPick,
        n_peaks: state.picked_peaks.len(),
        peaks_hash: h,
    }
}

#[derive(Debug, Clone)]
struct ReconciledSignalSignInfo {
    status: CouplingSignStatus,
    effective_j_hz: f64,
    source_label: String,
    source_delta_chi2: f64,
}

/// Mirror `nmr_core::dossier_export::reconcile_multiplet_coupling_signs` so the GUI Signal Detail
/// card reconciles `Undetermined` couplings with stronger reciprocal partner fits
/// (`[rel · H-5]` / `[det · H-5]`), matching the HTML/PDF dossier export.
fn reconcile_signal_coupling_signs(
    signals: &[FittedSignalRecord],
    target_idx: usize,
) -> Vec<Option<ReconciledSignalSignInfo>> {
    let status_rank = |st: CouplingSignStatus| -> u8 {
        match st {
            CouplingSignStatus::Determined => 2,
            CouplingSignStatus::GaugeRelative => 1,
            CouplingSignStatus::Undetermined => 0,
        }
    };
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum ReciprocalPairKey {
        Atoms(Vec<usize>, Vec<usize>),
        Labels(String, String),
    }
    let build_pair_key = |sig: &FittedSignalRecord,
                          k: usize,
                          ep_opt: Option<&(String, String)>|
     -> Option<ReciprocalPairKey> {
        let lbl_ok = sig.coupling_labels.get(k).is_none_or(|l| !l.contains('/'));
        if lbl_ok && !sig.atom_indices.is_empty() {
            if let Some(pa) = sig.coupling_partner_atoms.get(k).filter(|p| !p.is_empty()) {
                let mut a_ids = sig.atom_indices.clone();
                let mut b_ids = pa.clone();
                a_ids.sort_unstable();
                a_ids.dedup();
                b_ids.sort_unstable();
                b_ids.dedup();
                if a_ids != b_ids {
                    let (lo, hi) = if a_ids <= b_ids {
                        (a_ids, b_ids)
                    } else {
                        (b_ids, a_ids)
                    };
                    return Some(ReciprocalPairKey::Atoms(lo, hi));
                }
            }
        }
        let (a, b) = ep_opt?;
        if a == b {
            return None;
        }
        if a <= b {
            Some(ReciprocalPairKey::Labels(a.clone(), b.clone()))
        } else {
            Some(ReciprocalPairKey::Labels(b.clone(), a.clone()))
        }
    };

    struct ReciprocalSignCandidate {
        s_idx: usize,
        label: String,
        status: CouplingSignStatus,
        delta_chi2: f64,
        j_hz: f64,
    }

    let mut best_by_pair: std::collections::BTreeMap<ReciprocalPairKey, ReciprocalSignCandidate> =
        std::collections::BTreeMap::new();
    for (s_idx, sig) in signals.iter().enumerate() {
        let Some(ref fit) = sig.last_qm_fit else {
            continue;
        };
        let is_provisional = fit.iterations == 0 && !fit.converged;
        if is_provisional || fit.fit_model == MultipletFitModel::FirstOrder {
            continue;
        }
        let grouped = fit.grouped_couplings();
        let endpoints = fit.grouped_coupling_endpoints();
        for (k, (gc, ep_opt)) in grouped.iter().zip(endpoints.iter()).enumerate() {
            if gc.sign_status == CouplingSignStatus::Undetermined {
                continue;
            }
            if let Some(key) = build_pair_key(sig, k, ep_opt.as_ref()) {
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
                    let src_label = if sig.atom_label.trim().is_empty() {
                        ep_opt
                            .as_ref()
                            .map(|(a, _)| a.clone())
                            .unwrap_or_else(|| "partner".to_string())
                    } else {
                        sig.atom_label.clone()
                    };
                    best_by_pair.insert(
                        key,
                        ReciprocalSignCandidate {
                            s_idx,
                            label: src_label,
                            status: gc.sign_status,
                            delta_chi2: gc.delta_chi2,
                            j_hz: gc.j_hz,
                        },
                    );
                }
            }
        }
    }

    let Some(target) = signals.get(target_idx) else {
        return Vec::new();
    };
    let Some(ref fit) = target.last_qm_fit else {
        return vec![None; target.signed_couplings_hz.len()];
    };
    let is_provisional = fit.iterations == 0 && !fit.converged;
    let grouped = fit.grouped_couplings();
    if is_provisional || fit.fit_model == MultipletFitModel::FirstOrder {
        return vec![None; grouped.len()];
    }
    let endpoints = fit.grouped_coupling_endpoints();
    grouped
        .iter()
        .zip(endpoints.iter())
        .enumerate()
        .map(|(k, (gc, ep_opt))| {
            if gc.sign_status != CouplingSignStatus::Undetermined {
                return None;
            }
            let key = build_pair_key(target, k, ep_opt.as_ref())?;
            let src = best_by_pair.get(&key)?;
            if src.s_idx == target_idx || (src.j_hz.abs() - gc.j_hz.abs()).abs() > 0.5 {
                return None;
            }
            Some(ReconciledSignalSignInfo {
                status: src.status,
                effective_j_hz: gc.j_hz.abs().copysign(src.j_hz),
                source_label: src.label.clone(),
                source_delta_chi2: src.delta_chi2,
            })
        })
        .collect()
}

/// Fitted small-molecule signal card record linking 1D QM multiplet parameters, residual
/// diagnostics, and structure atom / EvidenceGraph targets (`Spec 24 T30.3`).
#[derive(Clone, Debug, PartialEq)]
pub struct FittedSignalRecord {
    pub signal_id: String,
    pub multiplet_idx: Option<usize>,
    pub observation_id: Option<String>,
    pub target_id: Option<String>,
    pub atom_indices: Vec<usize>,
    pub atom_label: String,
    pub center_ppm: f64,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub multiplicity: String,
    /// Scalar couplings (Hz): signed only after active-spin QM refinement; unsigned magnitude before fit or in `FirstOrder`.
    pub signed_couplings_hz: Vec<f64>,
    pub coupling_sign_status: Vec<CouplingSignStatus>,
    pub sign_convention_note: String,
    pub line_centers_ppm: Vec<f64>,
    pub line_amplitudes: Vec<f64>,
    pub fwhm_hz: f64,
    pub rms_residual: f64,
    pub r_squared: f64,
    pub integral: f64,
    pub qm_refined: bool,
    /// Whether the fit was full Liouville QM from structure H-H topology or structure-free `FirstOrder`.
    pub fit_model: MultipletFitModel,
    /// Full core fit result preserved verbatim for dossier export & honest covariance SE reporting (`F1`, `B5`).
    pub last_qm_fit: Option<QmFitResult>,
    /// Fitted shift standard error from $J^T J$ eigendecomposition (`None` => unidentifiable `"n.i."` or un-refined).
    pub shift_se_ppm: Option<f64>,
    /// Per-coupling-group standard errors (`None` => `"n.i."`).
    pub coupling_se_hz: Vec<Option<f64>>,
    /// Per-coupling-group human labels (e.g. `"H-C5"` or `"|J1|"`).
    pub coupling_labels: Vec<String>,
    /// Equivalent active partner spin count per displayed coupling (`1`, `2`, `3`, ...).
    pub coupling_multiplicity_n: Vec<usize>,
    /// Heavy-atom indices of the coupled partner group aligned with `coupling_labels` (`B8`).
    pub coupling_partner_atoms: Vec<Vec<usize>>,
    pub window_ppm: Vec<f64>,
    pub window_fitted: Vec<f64>,
    pub residual_sparkline: Vec<f64>,
    /// Fit residual RMS relative to baseline MAD noise sigma (`B8`).
    pub rms_over_sigma: Option<f64>,
    /// Cross-signal J-coupling reciprocity warnings (`|J_AB - J_BA| > 0.05 Hz`) (`B8`).
    pub reciprocity_warnings: Vec<String>,
}

impl Default for FittedSignalRecord {
    fn default() -> Self {
        Self {
            signal_id: String::new(),
            multiplet_idx: None,
            observation_id: None,
            target_id: None,
            atom_indices: Vec::new(),
            atom_label: String::new(),
            center_ppm: 0.0,
            lo_ppm: 0.0,
            hi_ppm: 0.0,
            multiplicity: "m".to_string(),
            signed_couplings_hz: Vec::new(),
            coupling_sign_status: Vec::new(),
            sign_convention_note: String::new(),
            line_centers_ppm: Vec::new(),
            line_amplitudes: Vec::new(),
            fwhm_hz: 1.4,
            rms_residual: 0.0,
            r_squared: 1.0,
            integral: 1.0,
            qm_refined: false,
            fit_model: MultipletFitModel::FirstOrder,
            last_qm_fit: None,
            shift_se_ppm: None,
            coupling_se_hz: Vec::new(),
            coupling_labels: Vec::new(),
            coupling_multiplicity_n: Vec::new(),
            coupling_partner_atoms: Vec::new(),
            window_ppm: Vec::new(),
            window_fitted: Vec::new(),
            residual_sparkline: Vec::new(),
            rms_over_sigma: None,
            reciprocity_warnings: Vec::new(),
        }
    }
}

/// Per-window residual diagnostic summary for the Zone 3 Residuals tab (`Spec 24 T30.3`).
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualWindowSummary {
    pub label: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub rms_residual: f64,
    pub max_abs_residual: f64,
    pub r_squared: f64,
    pub sparkline: Vec<f64>,
    pub unassigned_lines: usize,
}

/// Synchronized 2D cross-peak record (`1H-13C` HSQC / HMBC) linked to 2D atoms and 1D signals.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossPeak2dLink {
    pub id: String,
    pub experiment: ExperimentKind,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    pub intensity: f64,
    pub atom_indices: Vec<usize>,
    pub observation_id: Option<String>,
    pub target_id: Option<String>,
    pub label: String,
}

/// Parse total hydrogen count from a Hill molecular formula string (e.g. `"C9H8O4"` -> `Some(8)`).
pub fn parse_formula_proton_count(formula: &str) -> Option<usize> {
    let trimmed = formula.trim();
    if trimmed.is_empty() || trimmed == "-" {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut total_h = 0usize;
    let mut saw_element = false;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_uppercase() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            let sym = &trimmed[start..i];
            saw_element = true;
            let count_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let cnt: usize = if i > count_start {
                trimmed[count_start..i].parse().unwrap_or(1)
            } else {
                1
            };
            if sym == "H" {
                total_h = total_h.saturating_add(cnt);
            }
        } else {
            i += 1;
        }
    }
    saw_element.then_some(total_h)
}

/// Floating popover state opened beside a clicked peak in [`ToolMode1d::Reference`].
#[derive(Clone, Debug, PartialEq)]
pub struct RefPeakPopoverState {
    pub observed_ppm: f64,
    pub target_ppm: f64,
}

/// Vector icon catalog drawn with `egui::Painter` (zero cartoon emojis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon1d {
    Zoom,
    Pan,
    Phase,
    Reference,
    Integrate,
    Multiplet,
    PeakPick,
    FullView,
    Undo,
    FitY,
    GainDouble,
    GainHalf,
    WaterSuppress,
    DeletePeak,
    ThemeToggle,
    RegionLasso,
}

/// Draw a crisp `15x15` geometric vector icon inside `rect` with `egui::Painter`.
pub fn paint_1d_icon(painter: &egui::Painter, rect: egui::Rect, icon: Icon1d, col: egui::Color32) {
    let c = rect.center();
    let r = (rect.width().min(rect.height()) * 0.42).max(4.5);
    let sw = egui::Stroke::new(1.4, col);
    let sw_thin = egui::Stroke::new(1.15, col);
    match icon {
        Icon1d::Zoom => {
            let gc = egui::pos2(c.x - 1.5, c.y - 1.5);
            let gr = r * 0.68;
            painter.circle_stroke(gc, gr, sw);
            painter.line_segment(
                [
                    egui::pos2(gc.x + gr * 0.68, gc.y + gr * 0.68),
                    egui::pos2(c.x + r * 0.85, c.y + r * 0.85),
                ],
                egui::Stroke::new(1.7, col),
            );
            painter.line_segment(
                [egui::pos2(gc.x - 2.2, gc.y), egui::pos2(gc.x + 2.2, gc.y)],
                sw_thin,
            );
            painter.line_segment(
                [egui::pos2(gc.x, gc.y - 2.2), egui::pos2(gc.x, gc.y + 2.2)],
                sw_thin,
            );
        }
        Icon1d::Pan => {
            painter.line_segment([egui::pos2(c.x - r, c.y), egui::pos2(c.x + r, c.y)], sw);
            painter.line_segment([egui::pos2(c.x, c.y - r), egui::pos2(c.x, c.y + r)], sw);
            for (dx, dy, px, py) in [
                (-r, 0.0, -r + 2.5, 2.2),
                (r, 0.0, r - 2.5, 2.2),
                (0.0, -r, 2.2, -r + 2.5),
                (0.0, r, 2.2, r - 2.5),
            ] {
                painter.line_segment(
                    [
                        egui::pos2(c.x + dx, c.y + dy),
                        egui::pos2(c.x + px, c.y + py),
                    ],
                    sw_thin,
                );
                let mx = if dx == 0.0 { -px } else { px };
                let my = if dy == 0.0 { -py } else { py };
                painter.line_segment(
                    [
                        egui::pos2(c.x + dx, c.y + dy),
                        egui::pos2(c.x + mx, c.y + my),
                    ],
                    sw_thin,
                );
            }
        }
        Icon1d::Phase => {
            painter.circle_stroke(c, r * 0.62, sw);
            painter.line_segment(
                [
                    egui::pos2(c.x, c.y - r * 0.95),
                    egui::pos2(c.x, c.y + r * 0.95),
                ],
                sw,
            );
        }
        Icon1d::Reference => {
            painter.circle_stroke(c, r * 0.68, sw);
            painter.circle_filled(c, 1.4, col);
            painter.line_segment(
                [egui::pos2(c.x - r, c.y), egui::pos2(c.x - r * 0.45, c.y)],
                sw_thin,
            );
            painter.line_segment(
                [egui::pos2(c.x + r * 0.45, c.y), egui::pos2(c.x + r, c.y)],
                sw_thin,
            );
            painter.line_segment(
                [egui::pos2(c.x, c.y - r), egui::pos2(c.x, c.y - r * 0.45)],
                sw_thin,
            );
            painter.line_segment(
                [egui::pos2(c.x, c.y + r * 0.45), egui::pos2(c.x, c.y + r)],
                sw_thin,
            );
        }
        Icon1d::Integrate => {
            let pts = [
                egui::pos2(c.x - r * 0.75, c.y + r * 0.80),
                egui::pos2(c.x - r * 0.25, c.y + r * 0.72),
                egui::pos2(c.x, c.y),
                egui::pos2(c.x + r * 0.25, c.y - r * 0.72),
                egui::pos2(c.x + r * 0.75, c.y - r * 0.80),
            ];
            painter.add(egui::Shape::line(pts.to_vec(), sw));
        }
        Icon1d::Multiplet => {
            let top = egui::pos2(c.x, c.y - r * 0.85);
            let m1 = egui::pos2(c.x - r * 0.48, c.y - r * 0.10);
            let m2 = egui::pos2(c.x + r * 0.48, c.y - r * 0.10);
            painter.line_segment([top, m1], sw_thin);
            painter.line_segment([top, m2], sw_thin);
            for (p, d1, d2) in [(m1, -0.34, 0.24), (m2, -0.24, 0.34)] {
                painter.line_segment([p, egui::pos2(p.x + r * d1, c.y + r * 0.80)], sw_thin);
                painter.line_segment([p, egui::pos2(p.x + r * d2, c.y + r * 0.80)], sw_thin);
            }
        }
        Icon1d::PeakPick => {
            let pts = vec![
                egui::pos2(c.x - r * 0.88, c.y + r * 0.75),
                egui::pos2(c.x - r * 0.32, c.y + r * 0.65),
                egui::pos2(c.x, c.y - r * 0.75),
                egui::pos2(c.x + r * 0.32, c.y + r * 0.65),
                egui::pos2(c.x + r * 0.88, c.y + r * 0.75),
            ];
            painter.add(egui::Shape::line(pts, sw));
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.85, c.y - r * 0.15),
                    egui::pos2(c.x + r * 0.85, c.y - r * 0.15),
                ],
                sw_thin,
            );
        }
        Icon1d::FullView => {
            let b = r * 0.82;
            let k = r * 0.42;
            for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let corner = egui::pos2(c.x + sx * b, c.y + sy * b);
                painter.line_segment([corner, egui::pos2(corner.x - sx * k, corner.y)], sw);
                painter.line_segment([corner, egui::pos2(corner.x, corner.y - sy * k)], sw);
            }
        }
        Icon1d::Undo => {
            let left = egui::pos2(c.x - r * 0.75, c.y - r * 0.15);
            painter.line_segment([left, egui::pos2(c.x + r * 0.55, c.y - r * 0.15)], sw);
            painter.line_segment(
                [
                    egui::pos2(c.x + r * 0.55, c.y - r * 0.15),
                    egui::pos2(c.x + r * 0.55, c.y + r * 0.55),
                ],
                sw,
            );
            painter.line_segment([left, egui::pos2(left.x + 3.5, left.y - 3.2)], sw);
            painter.line_segment([left, egui::pos2(left.x + 3.5, left.y + 3.2)], sw);
        }
        Icon1d::FitY => {
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.65, c.y - r * 0.85),
                    egui::pos2(c.x + r * 0.65, c.y - r * 0.85),
                ],
                sw_thin,
            );
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.65, c.y + r * 0.85),
                    egui::pos2(c.x + r * 0.65, c.y + r * 0.85),
                ],
                sw_thin,
            );
            painter.line_segment(
                [
                    egui::pos2(c.x, c.y - r * 0.65),
                    egui::pos2(c.x, c.y + r * 0.65),
                ],
                sw,
            );
        }
        Icon1d::GainDouble => {
            // Pure-vector vertical scale up ('+' with upward tick)
            let arm = r * 0.68;
            painter.line_segment([egui::pos2(c.x - arm, c.y), egui::pos2(c.x + arm, c.y)], sw);
            painter.line_segment([egui::pos2(c.x, c.y - arm), egui::pos2(c.x, c.y + arm)], sw);
        }
        Icon1d::GainHalf => {
            // Pure-vector vertical scale down ('-')
            let arm = r * 0.72;
            painter.line_segment([egui::pos2(c.x - arm, c.y), egui::pos2(c.x + arm, c.y)], sw);
        }
        Icon1d::WaterSuppress => {
            let mut drop_pts = Vec::with_capacity(13);
            drop_pts.push(egui::pos2(c.x, c.y - r * 0.88));
            drop_pts.push(egui::pos2(c.x + r * 0.62, c.y + r * 0.08));
            for k in 0..=8 {
                let a = (k as f32 / 8.0) * std::f32::consts::PI;
                drop_pts.push(egui::pos2(
                    c.x + a.cos() * (r * 0.62),
                    c.y + r * 0.22 + a.sin() * (r * 0.62),
                ));
            }
            drop_pts.push(egui::pos2(c.x - r * 0.62, c.y + r * 0.08));
            drop_pts.push(egui::pos2(c.x, c.y - r * 0.88));
            painter.add(egui::Shape::line(drop_pts, sw_thin));
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.86, c.y + r * 0.14),
                    egui::pos2(c.x + r * 0.86, c.y + r * 0.14),
                ],
                sw,
            );
        }
        Icon1d::DeletePeak => {
            // Peak triangle outline with crisp coral/red curate X
            let k = r * 0.64;
            painter.line_segment(
                [egui::pos2(c.x - k, c.y - k), egui::pos2(c.x + k, c.y + k)],
                egui::Stroke::new(1.6, col),
            );
            painter.line_segment(
                [egui::pos2(c.x + k, c.y - k), egui::pos2(c.x - k, c.y + k)],
                egui::Stroke::new(1.6, col),
            );
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.82, c.y + r * 0.82),
                    egui::pos2(c.x + r * 0.82, c.y + r * 0.82),
                ],
                sw_thin,
            );
        }
        Icon1d::ThemeToggle => {
            painter.circle_stroke(c, r * 0.65, sw);
            painter.add(egui::Shape::circle_filled(
                egui::pos2(c.x - r * 0.18, c.y),
                r * 0.34,
                col,
            ));
        }
        Icon1d::RegionLasso => {
            // Dashed-corner marquee box representing 1D/2D region context selection
            let b = r * 0.78;
            let seg = r * 0.44;
            for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let corner = egui::pos2(c.x + sx * b, c.y + sy * b);
                painter.line_segment([corner, egui::pos2(corner.x - sx * seg, corner.y)], sw);
                painter.line_segment([corner, egui::pos2(corner.x, corner.y - sy * seg)], sw);
            }
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.34, c.y),
                    egui::pos2(c.x + r * 0.34, c.y),
                ],
                sw_thin,
            );
            painter.add(egui::Shape::circle_filled(c, 1.6, col));
        }
    }
}

/// Complete color palette for either Publication Paper White (`#FFFFFF`) or Dark Oscilloscope (`#0B0F17`).
#[derive(Clone, Copy, Debug)]
struct CanvasTheme1d {
    paper_white: bool,
    outer_bg: egui::Color32,
    plot_bg: egui::Color32,
    plot_border: egui::Color32,
    grid_col: egui::Color32,
    baseline_col: egui::Color32,
    ruler_stroke: egui::Color32,
    ruler_text: egui::Color32,
    primary_trace: egui::Color32,
    integral_curve: egui::Color32,
    integral_label: egui::Color32,
    multiplet_bg: egui::Color32,
    multiplet_border: egui::Color32,
    multiplet_text: egui::Color32,
    j_tree_col: egui::Color32,
    peak_tick: egui::Color32,
    peak_text: egui::Color32,
    solvent_text: egui::Color32,
    selected_accent: egui::Color32,
    card_bg: egui::Color32,
    card_border: egui::Color32,
    card_title: egui::Color32,
    card_body: egui::Color32,
    card_muted: egui::Color32,
    crosshair_line: egui::Color32,
    minimap_bg: egui::Color32,
    minimap_trace: egui::Color32,
    minimap_shade: egui::Color32,
}

impl CanvasTheme1d {
    fn new(paper_white: bool) -> Self {
        if paper_white {
            Self {
                paper_white: true,
                outer_bg: egui::Color32::from_rgb(248, 250, 252),
                plot_bg: egui::Color32::from_rgb(255, 255, 255),
                plot_border: egui::Color32::from_rgb(148, 163, 184),
                grid_col: egui::Color32::from_rgba_unmultiplied(148, 163, 184, 52),
                baseline_col: egui::Color32::from_rgba_unmultiplied(100, 116, 139, 95),
                ruler_stroke: egui::Color32::from_rgb(17, 24, 39),
                ruler_text: egui::Color32::from_rgb(17, 24, 39),
                primary_trace: egui::Color32::from_rgb(15, 61, 145), // #0F3D91 royal cobalt
                integral_curve: egui::Color32::from_rgb(4, 120, 87), // #047857 emerald
                integral_label: egui::Color32::from_rgb(6, 95, 70),
                multiplet_bg: egui::Color32::from_rgba_unmultiplied(254, 242, 242, 238),
                multiplet_border: egui::Color32::from_rgb(153, 27, 27), // #991B1B crimson
                multiplet_text: egui::Color32::from_rgb(127, 29, 29),
                j_tree_col: egui::Color32::from_rgb(153, 27, 27),
                peak_tick: egui::Color32::from_rgba_unmultiplied(153, 27, 27, 150),
                peak_text: egui::Color32::from_rgb(153, 27, 27),
                solvent_text: egui::Color32::from_rgb(146, 64, 14),
                selected_accent: egui::Color32::from_rgb(2, 132, 199),
                card_bg: egui::Color32::from_rgba_unmultiplied(248, 250, 252, 242), // #F8FAFC
                card_border: egui::Color32::from_rgb(203, 213, 225),
                card_title: egui::Color32::from_rgb(15, 23, 42),
                card_body: egui::Color32::from_rgb(30, 41, 59),
                card_muted: egui::Color32::from_rgb(100, 116, 139),
                crosshair_line: egui::Color32::from_rgba_unmultiplied(30, 41, 59, 135),
                minimap_bg: egui::Color32::from_rgb(241, 245, 249),
                minimap_trace: egui::Color32::from_rgb(15, 61, 145),
                minimap_shade: egui::Color32::from_rgba_unmultiplied(15, 23, 42, 36),
            }
        } else {
            Self {
                paper_white: false,
                outer_bg: egui::Color32::from_rgb(11, 15, 23),
                plot_bg: egui::Color32::from_rgb(11, 15, 23), // #0B0F17
                plot_border: egui::Color32::from_rgb(51, 65, 85),
                grid_col: egui::Color32::from_rgba_unmultiplied(51, 65, 85, 75),
                baseline_col: egui::Color32::from_rgba_unmultiplied(100, 116, 139, 95),
                ruler_stroke: egui::Color32::from_rgb(148, 163, 184),
                ruler_text: egui::Color32::from_rgb(226, 232, 240), // #E2E8F0
                primary_trace: egui::Color32::from_rgb(56, 189, 248), // #38BDF8
                integral_curve: egui::Color32::from_rgb(52, 211, 153), // #34D399
                integral_label: egui::Color32::from_rgb(110, 231, 183),
                multiplet_bg: egui::Color32::from_rgba_unmultiplied(30, 41, 59, 225),
                multiplet_border: egui::Color32::from_rgb(251, 191, 36), // #FBBF24
                multiplet_text: egui::Color32::from_rgb(254, 243, 199),
                j_tree_col: egui::Color32::from_rgb(251, 191, 36),
                peak_tick: egui::Color32::from_rgba_unmultiplied(148, 163, 184, 155),
                peak_text: egui::Color32::from_rgb(226, 232, 240),
                solvent_text: egui::Color32::from_rgb(252, 211, 77),
                selected_accent: egui::Color32::from_rgb(56, 189, 248),
                card_bg: egui::Color32::from_rgba_unmultiplied(15, 23, 42, 232),
                card_border: egui::Color32::from_rgb(51, 65, 85),
                card_title: egui::Color32::from_rgb(248, 250, 252),
                card_body: egui::Color32::from_rgb(203, 213, 225),
                card_muted: egui::Color32::from_rgb(148, 163, 184),
                crosshair_line: egui::Color32::from_rgba_unmultiplied(226, 232, 240, 160),
                minimap_bg: egui::Color32::from_rgb(17, 24, 39),
                minimap_trace: egui::Color32::from_rgb(56, 189, 248),
                minimap_shade: egui::Color32::from_rgba_unmultiplied(8, 12, 20, 145),
            }
        }
    }

    fn trace_color(&self, idx: usize, raw_rgba: [u8; 4]) -> egui::Color32 {
        if !self.paper_white {
            let [r, g, b, a] = raw_rgba;
            return egui::Color32::from_rgba_unmultiplied(r, g, b, a);
        }
        if idx == 0 && raw_rgba == STACK1D_TRACE_PALETTE[0] {
            return self.primary_trace;
        }
        const PAPER_PALETTE: [(u8, u8, u8); 8] = [
            (15, 61, 145),  // Royal cobalt
            (4, 120, 87),   // Deep emerald
            (180, 83, 9),   // Burnt ochre
            (109, 40, 217), // Royal violet
            (190, 18, 60),  // Carmine
            (13, 148, 136), // Deep teal
            (161, 98, 7),   // Dark amber
            (67, 56, 202),  // Indigo
        ];
        let (r, g, b) = PAPER_PALETTE[idx % PAPER_PALETTE.len()];
        egui::Color32::from_rgb(r, g, b)
    }
}

/// Selectable automatic baseline correction model for the 1D Phase & Baseline tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BaselineModelChoice1d {
    #[default]
    Whittaker,
    AsymmetricWhittaker,
    Bernstein,
}

impl BaselineModelChoice1d {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Whittaker => "Whittaker (Wavelet)",
            Self::AsymmetricWhittaker => "Asymmetric Whittaker",
            Self::Bernstein => "Bernstein Polynomial",
        }
    }
}

/// First-order phase (`PHC1`) pivot selection rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PivotMode1d {
    #[default]
    MaxPeak,
    AtPpm,
}

/// Picked 1D resonance peak entry with frequency, SNR, linewidth, and solvent/impurity annotation.
#[derive(Clone, Debug, PartialEq)]
pub struct Peak1dEntry {
    pub ppm: f64,
    pub hz: f64,
    pub height: f64,
    pub snr: f64,
    pub fwhm_hz: f64,
    pub note: String,
    pub is_solvent_or_impurity: bool,
}

/// Format a 0-based multiplet index into spreadsheet-style uppercase letters (`0 -> "A"`, `26 -> "AA"`).
pub fn multiplet_letter_id(mut idx: usize) -> String {
    let mut chars = Vec::new();
    loop {
        chars.push((b'A' + (idx % 26) as u8) as char);
        if idx < 26 {
            break;
        }
        idx = idx / 26 - 1;
    }
    chars.into_iter().rev().collect()
}

/// Curated dark-workbench color palette (`[r, g, b, a]`) for overlaid & stacked 1D NMR traces.
pub const STACK1D_TRACE_PALETTE: [[u8; 4]; 8] = [
    [56, 189, 248, 255],  // Sky cyan
    [52, 211, 153, 255],  // Emerald mint
    [251, 191, 36, 255],  // Solar amber
    [192, 132, 252, 255], // Orchid violet
    [251, 113, 133, 255], // Coral rose
    [45, 212, 191, 255],  // Aqua teal
    [250, 204, 21, 255],  // Bright gold
    [129, 140, 248, 255], // Periwinkle indigo
];

/// Return a default `[r, g, b, a]` trace color cycling cleanly by trace index.
#[inline]
pub const fn default_trace_color(idx: usize) -> [u8; 4] {
    STACK1D_TRACE_PALETTE[idx % STACK1D_TRACE_PALETTE.len()]
}

/// Primary display mode for the multi-spectrum 1D comparison & kinetics studio (`T14.3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Stack1dViewMode {
    /// Color-coded multi-trace overlay sharing a common baseline with per-trace scale,
    /// vertical offset, chemical-shift offset, visibility, and lock.
    #[default]
    SuperimposedOverlay,
    /// Vertical + horizontal/oblique angle offset stack for titration, time-course, and
    /// multiplicity-edited (`13C` / `DEPT-90` / `DEPT-135`) clarity.
    StackedOffset,
    /// Residual / difference trace $D_i(\delta) = S_i(\delta) - \alpha_i S_{\text{ref}}(\delta)$
    /// with interactive manual $\alpha$ or ordinary least-squares (`OLS`) auto-matched $\alpha_i$
    /// over a selectable reference region (`STD-NMR`, batch impurity QC, reaction monitoring).
    DifferenceSpectrum,
    /// Pseudo-2D raster intensity heatmap across array index / time / ligand equivalents / pH /
    /// temperature (`x` = inverted NMR ppm high-to-low, `y` = array trace / covariate).
    Pseudo2dHeatmap,
}

impl Stack1dViewMode {
    /// Ordered catalog of all 4 [`Stack1dViewMode`] options.
    pub const ALL: [Self; 4] = [
        Self::SuperimposedOverlay,
        Self::StackedOffset,
        Self::DifferenceSpectrum,
        Self::Pseudo2dHeatmap,
    ];

    /// Short human-readable UI tab label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SuperimposedOverlay => "Overlay",
            Self::StackedOffset => "Tilted Stack",
            Self::DifferenceSpectrum => "Difference (S_i - α·S_ref)",
            Self::Pseudo2dHeatmap => "Pseudo-2D Heatmap",
        }
    }
}

/// Physical meaning of the numeric per-trace array covariate (`time`, `[L]/[P]`, `pH`, `T`, etc.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CovariateKind {
    #[default]
    ArrayIndex,
    TimeSeconds,
    TimeMinutes,
    LigandEquivalents,
    ConcentrationMicromolar,
    Ph,
    TemperatureKelvin,
}

impl CovariateKind {
    pub const ALL: [Self; 7] = [
        Self::ArrayIndex,
        Self::TimeSeconds,
        Self::TimeMinutes,
        Self::LigandEquivalents,
        Self::ConcentrationMicromolar,
        Self::Ph,
        Self::TemperatureKelvin,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ArrayIndex => "Array Index (#)",
            Self::TimeSeconds => "Time (s)",
            Self::TimeMinutes => "Time (min)",
            Self::LigandEquivalents => "Ligand ([L]/[P] eq)",
            Self::ConcentrationMicromolar => "Concentration (μM)",
            Self::Ph => "pH",
            Self::TemperatureKelvin => "Temperature (K)",
        }
    }

    pub const fn unit_suffix(self) -> &'static str {
        match self {
            Self::ArrayIndex => "",
            Self::TimeSeconds => " s",
            Self::TimeMinutes => " min",
            Self::LigandEquivalents => " eq",
            Self::ConcentrationMicromolar => " μM",
            Self::Ph => "",
            Self::TemperatureKelvin => " K",
        }
    }
}

/// Cross-spectrum intensity normalization rule (Craig et al., *Anal. Chem.* 2006, 78, 2262–2267).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum NormalizationMode {
    /// Preserve raw or manually scaled trace intensities (`scale = 1.0`).
    #[default]
    None,
    /// Normalize each unlocked trace so its signed trapezoidal total spectral integral equals `1.0`
    /// (automatically falling back to absolute area if the net signed integral vanishes).
    TotalArea,
    /// Normalize each unlocked trace so $\int |S_i(\delta)|\,d\delta = 1.0$ (suitable for
    /// multiplicity-edited `DEPT-135` traces with inverted `CH2` resonances).
    TotalAbsArea,
    /// Normalize each unlocked trace so $\max_{\delta \in [\text{ppm\_min}, \text{ppm\_max}]} |S_i(\delta)| = 1.0$.
    ReferencePeakHeight { ppm_min: f64, ppm_max: f64 },
    /// Normalize each unlocked trace so its trapezoidal integral over `[ppm_min, ppm_max]` equals
    /// `1.0` (invariant to $T_2^*$ line-broadening across temperature/pH/titration series).
    ReferenceRegionIntegral { ppm_min: f64, ppm_max: f64 },
}

/// Estimation rule for the scaling factor $\alpha_i$ in $D_i(\delta) = S_i(\delta) - \alpha_i S_{\text{ref}}(\delta)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DifferenceAlphaMode {
    /// Apply `manual_alpha` (or per-trace `Trace1d::alpha_override` if set).
    Manual,
    /// Analytically minimize $\sum_{\delta \in [\text{ppm\_min}, \text{ppm\_max}]} (S_i(\delta) - \alpha_i S_{\text{ref}}(\delta) - \beta_i)^2$
    /// over `[ppm_min, ppm_max]` (`fit_intercept = false` solves pure `S_i - alpha * S_ref`).
    LeastSquaresRegion {
        ppm_min: f64,
        ppm_max: f64,
        fit_intercept: bool,
    },
}

impl Default for DifferenceAlphaMode {
    fn default() -> Self {
        Self::LeastSquaresRegion {
            ppm_min: 0.80,
            ppm_max: 1.60,
            fit_intercept: false,
        }
    }
}

/// Scope of interval-correlation FFT cross-correlation peak-shift alignment (Savorani et al., 2010).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlignmentScope {
    /// Estimate sub-sample chemical-shift drift inside the first configured reference interval
    /// and apply a uniform whole-trace `shift_offset_ppm` correction.
    GlobalShiftFromRegion,
    /// Independently shift each configured `[ppm_min, ppm_max]` interval in-place using cubic
    /// convolution resampling and endpoint boundary fill (Savorani et al., 2010).
    #[default]
    LocalIntervals,
}

impl AlignmentScope {
    pub const fn label(self) -> &'static str {
        match self {
            Self::GlobalShiftFromRegion => "Global Shift (from Region)",
            Self::LocalIntervals => "Local Intervals (FFT)",
        }
    }
}

/// User-defined chemical-shift interval `[ppm_min, ppm_max]` for regional FFT alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignmentInterval {
    pub ppm_min: f64,
    pub ppm_max: f64,
    /// Maximum allowed lag search half-window in ppm (`> 0`).
    pub max_shift_ppm: f64,
}

impl AlignmentInterval {
    pub fn new(ppm_a: f64, ppm_b: f64, max_shift_ppm: f64) -> Self {
        Self {
            ppm_min: ppm_a.min(ppm_b),
            ppm_max: ppm_a.max(ppm_b),
            max_shift_ppm: max_shift_ppm.abs().max(1e-4),
        }
    }
}

/// Diagnostic record produced for each aligned `(trace, interval)` pair during FFT alignment.
#[derive(Clone, Debug, PartialEq)]
pub struct IntervalShiftRecord {
    pub trace_id: String,
    pub ppm_min: f64,
    pub ppm_max: f64,
    /// Estimated sub-sample lag $\hat{\tau}$ in grid points.
    pub shift_points: f64,
    /// Applied chemical shift correction $\Delta\delta_{\text{corr}}$ in ppm.
    pub shift_ppm: f64,
    /// Normalized zero-mean cross-correlation peak height in `[-1.0, 1.0]`.
    pub correlation: f64,
}

/// Selected chemical-shift region of interest (`ROI`) `[ppm_min, ppm_max]` integrated across all
/// traces to build kinetics, titration, or reaction-progress matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct RoiRegion1d {
    pub label: String,
    pub ppm_min: f64,
    pub ppm_max: f64,
    /// Subtract straight-line chord connecting `S(ppm_min)` and `S(ppm_max)` when `true`.
    pub edge_baseline_correction: bool,
}

impl RoiRegion1d {
    pub fn new(label: impl Into<String>, ppm_a: f64, ppm_b: f64) -> Self {
        Self {
            label: label.into(),
            ppm_min: ppm_a.min(ppm_b),
            ppm_max: ppm_a.max(ppm_b),
            edge_baseline_correction: false,
        }
    }

    #[inline]
    pub fn ordered_bounds(&self) -> (f64, f64) {
        (
            self.ppm_min.min(self.ppm_max),
            self.ppm_min.max(self.ppm_max),
        )
    }
}

/// Formula defining `normalized_ratio` in the multi-trace ROI kinetics / titration table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RoiRatioFormula {
    /// Smart kinetics/titration default:
    /// - When `k >= 2` ROIs exist: `area_region_1 / sum_{j=1..k} area_region_j` (reaction progress / mole fraction).
    /// - When `k == 1` ROI exists: `area_region_1(trace_i) / area_region_1(ref_trace)` (normalized decay/growth).
    #[default]
    AutoReactionOrDecay,
    /// Mole-fraction / conversion ratio `area_region_1 / sum_{j=1..k} area_region_j`.
    FirstOverSum,
    /// Internal-standard ratio `area[target_idx] / area[ref_idx]`.
    TargetOverRefRegion { target_idx: usize, ref_idx: usize },
    /// Relative to reference trace `area_i[region_idx] / area_ref[region_idx]`.
    RelativeToRefTrace { region_idx: usize },
}

impl RoiRatioFormula {
    pub const fn label(self) -> &'static str {
        match self {
            Self::AutoReactionOrDecay => "Auto (A1 / ΣA or I/I_ref)",
            Self::FirstOverSum => "Mole Fraction (A1 / ΣA)",
            Self::TargetOverRefRegion { .. } => "Internal Std (A1 / A_ref)",
            Self::RelativeToRefTrace { .. } => "Decay Ratio (A1_i / A1_ref)",
        }
    }
}

/// One trace row of the multi-trace ROI integration table.
#[derive(Clone, Debug, PartialEq)]
pub struct RoiMatrixRow {
    pub trace_id: String,
    pub covariate: f64,
    pub areas: Vec<f64>,
    pub normalized_ratio: f64,
}

/// Complete multi-trace ROI integration matrix across `N` traces and `K` chemical-shift regions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoiMatrix {
    pub regions: Vec<RoiRegion1d>,
    pub rows: Vec<RoiMatrixRow>,
}

impl RoiMatrix {
    /// Format the ROI matrix as a clean tab-separated values (`TSV`) document with canonical
    /// columns: `trace_id`, `covariate`, `area_region_1..k`, `normalized_ratio`.
    pub fn to_tsv_string(&self) -> String {
        let k = self.regions.len();
        let mut out = String::with_capacity(128 + self.rows.len() * (32 + 18 * k));
        out.push_str("trace_id\tcovariate");
        for j in 0..k {
            let _ = write!(out, "\tarea_region_{}", j + 1);
        }
        out.push_str("\tnormalized_ratio\n");

        for row in &self.rows {
            let clean_id: String = row
                .trace_id
                .chars()
                .map(|c| {
                    if c == '\t' || c == '\n' || c == '\r' {
                        '_'
                    } else {
                        c
                    }
                })
                .collect();
            let _ = write!(out, "{clean_id}\t{:.6}", row.covariate);
            for &area in &row.areas {
                let _ = write!(out, "\t{:.9e}", area);
            }
            let _ = writeln!(out, "\t{:.9}", row.normalized_ratio);
        }
        out
    }
}

/// Evaluated difference trace $D_i(\delta) = S_i(\delta) - (\alpha_i S_{\text{ref}}(\delta) + \beta_i)$.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferenceTraceResult {
    pub ppm: Vec<f64>,
    pub diff_intensities: Vec<f64>,
    pub alpha: f64,
    pub beta: f64,
    pub residual_rms: f64,
}

// ============================================================================
// Level-of-Detail (`LOD`) Min/Max Pyramid for 60+ fps 32 × 64k Rendering
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
struct LodBucket {
    min_val: f64,
    max_val: f64,
    min_idx: u32,
    max_idx: u32,
}

/// Multi-resolution power-of-two min/max envelope pyramid guaranteeing zero peak-apex loss and
/// sub-millisecond viewport decimation across `32+` stacked `64k`-point 1D NMR traces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LodPyramid1d {
    /// Level `l` (`0`-indexed) summarizes blocks of size `2^(l + 1)` samples from `intensities`.
    levels: Vec<Vec<LodBucket>>,
}

impl LodPyramid1d {
    /// Build a complete dyadic min/max pyramid from `intensities` in $O(N)$ time.
    pub fn build(intensities: &[f64]) -> Self {
        let n = intensities.len();
        if n < 4 {
            return Self { levels: Vec::new() };
        }
        let mut levels: Vec<Vec<LodBucket>> = Vec::new();

        // Level 0: stride-2 pairs
        let n0 = n.div_ceil(2);
        let mut lvl0 = Vec::with_capacity(n0);
        for b in 0..n0 {
            let i0 = 2 * b;
            let i1 = (i0 + 1).min(n - 1);
            let v0 = intensities[i0];
            let v1 = intensities[i1];
            let (min_val, min_idx) = if v0 <= v1 {
                (v0, i0 as u32)
            } else {
                (v1, i1 as u32)
            };
            let (max_val, max_idx) = if v0 >= v1 {
                (v0, i0 as u32)
            } else {
                (v1, i1 as u32)
            };
            lvl0.push(LodBucket {
                min_val,
                max_val,
                min_idx,
                max_idx,
            });
        }
        levels.push(lvl0);

        while let Some(prev) = levels.last() {
            if prev.len() <= 64 {
                break;
            }
            let next_len = prev.len().div_ceil(2);
            let mut next = Vec::with_capacity(next_len);
            for b in 0..next_len {
                let a = prev[2 * b];
                let c = prev[(2 * b + 1).min(prev.len() - 1)];
                let (min_val, min_idx) = if a.min_val <= c.min_val {
                    (a.min_val, a.min_idx)
                } else {
                    (c.min_val, c.min_idx)
                };
                let (max_val, max_idx) = if a.max_val >= c.max_val {
                    (a.max_val, a.max_idx)
                } else {
                    (c.max_val, c.max_idx)
                };
                next.push(LodBucket {
                    min_val,
                    max_val,
                    min_idx,
                    max_idx,
                });
            }
            levels.push(next);
        }

        Self { levels }
    }
}

/// Equality-preserving wrapper attaching a full [`Spectrum1D`] (real + optional imaginary + axis/solvent metadata)
/// to a [`Trace1d`] for live interactive phasing, baseline correction, solvent calibration, and multiplet analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct AttachedSpectrum1d(pub Spectrum1D);

/// Per-page interactive curation state stored on each [`Trace1d`] so switching between 1D workbook
/// pages or appending new 1D/2D pages preserves curated peaks, labels, integral ROIs, phase, and undo.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SavedTraceCuration1d {
    pub initialized: bool,
    pub picked_peaks: Vec<Peak1dEntry>,
    pub user_rois: Vec<RoiRegion1d>,
    pub integral_norm_scale: f64,
    pub phc0_deg: f64,
    pub phc1_deg: f64,
    pub phase_pivot_ppm: f64,
    pub water_undo_spec: Vec<AttachedSpectrum1d>,
    pub view_bounds: Option<(f64, f64, f64)>,
}

/// Single 1D NMR spectrum trace inside [`Stack1dState`].
#[derive(Clone, Debug, PartialEq)]
pub struct Trace1d {
    pub id: String,
    pub label: String,
    pub covariate: f64,
    ppm: Vec<f64>,
    is_descending: bool,
    raw_intensities: Vec<f64>,
    intensities: Vec<f64>,
    pub color_rgba: [u8; 4],
    pub scale: f64,
    pub vertical_offset: f64,
    /// Uniform chemical-shift alignment delta added to `ppm[i]` (`effective_ppm = ppm[i] + shift_offset_ppm`).
    pub shift_offset_ppm: f64,
    /// Optional per-trace manual $\alpha$ override in `DifferenceSpectrum` mode.
    pub alpha_override: Option<f64>,
    pub visible: bool,
    /// True when the user explicitly pinned this trace on via the sidebar overlay toggle.
    pub overlay_pinned: bool,
    pub locked: bool,
    /// True when populated by a built-in synthetic demo so real user drops replace demo traces cleanly.
    pub is_demo: bool,
    /// True when this trace is a predicted/synthesized spectrum rather than measured experimental data.
    pub is_predicted: bool,
    /// Optional underlying [`Spectrum1D`] enabling live interactive `PHC0`/`PHC1` phasing & multiplet analysis.
    pub raw_spec: Option<AttachedSpectrum1d>,
    /// Per-page saved peak/ROI/phase/water-undo/view state for multi-page workbook switching.
    pub curation: SavedTraceCuration1d,
    generation: u64,
    lod: LodPyramid1d,
}

impl Trace1d {
    /// Construct a validated monotonic 1D NMR trace from `ppm` and `intensities`.
    ///
    /// Supports both standard Bruker/NMRPipe descending `ppm` axes (`high -> low`) and ascending
    /// `ppm` axes (`low -> high`). Non-finite samples are sanitized to `0.0`, and unsorted axes
    /// are sorted into canonical descending NMR order automatically.
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        covariate: f64,
        ppm: Vec<f64>,
        intensities: Vec<f64>,
    ) -> Self {
        let len = ppm.len().min(intensities.len());
        let mut pairs: Vec<(f64, f64)> = ppm
            .into_iter()
            .zip(intensities)
            .take(len)
            .filter(|(p, _)| p.is_finite())
            .map(|(p, y)| (p, if y.is_finite() { y } else { 0.0 }))
            .collect();

        let is_strictly_desc = pairs.windows(2).all(|w| w[0].0 > w[1].0);
        let is_strictly_asc = pairs.windows(2).all(|w| w[0].0 < w[1].0);
        let is_descending = if is_strictly_desc {
            true
        } else if is_strictly_asc {
            false
        } else {
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            pairs.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-13);
            true
        };

        let clean_ppm: Vec<f64> = pairs.iter().map(|&(p, _)| p).collect();
        let clean_y: Vec<f64> = pairs.iter().map(|&(_, y)| y).collect();
        let lod = LodPyramid1d::build(&clean_y);

        Self {
            id: id.into(),
            label: label.into(),
            covariate: if covariate.is_finite() {
                covariate
            } else {
                0.0
            },
            ppm: clean_ppm,
            is_descending,
            raw_intensities: clean_y.clone(),
            intensities: clean_y,
            color_rgba: STACK1D_TRACE_PALETTE[0],
            scale: 1.0,
            vertical_offset: 0.0,
            shift_offset_ppm: 0.0,
            alpha_override: None,
            visible: true,
            overlay_pinned: false,
            locked: false,
            is_demo: false,
            is_predicted: false,
            raw_spec: None,
            curation: SavedTraceCuration1d::default(),
            generation: 1,
            lod,
        }
    }

    /// Construct a [`Trace1d`] from a full [`Spectrum1D`], retaining `raw_spec` for live interactive
    /// phasing (`PHC0`/`PHC1`), Whittaker baseline correction, solvent calibration, and multiplet reporting.
    pub fn from_spectrum1d(id: impl Into<String>, covariate: f64, spec: Spectrum1D) -> Self {
        let ppm: Vec<f64> = (0..spec.len()).map(|i| spec.ppm_at(i)).collect();
        let y = spec.real.clone();
        let lbl = spec.name.clone();
        let mut tr = Self::new(id, lbl, covariate, ppm, y);
        tr.raw_spec = Some(AttachedSpectrum1d(spec));
        tr
    }

    /// Mark whether this trace belongs to a synthetic demo preset.
    #[inline]
    pub fn with_demo(mut self, is_demo: bool) -> Self {
        self.is_demo = is_demo;
        self
    }

    /// Mark whether this trace is a predicted/synthesized spectrum rather than measured experimental data.
    #[inline]
    pub fn with_predicted(mut self, is_predicted: bool) -> Self {
        self.is_predicted = is_predicted;
        self
    }

    /// Synchronize `ppm` and working `intensities` after mutating an attached [`Spectrum1D`].
    pub fn sync_from_spectrum1d(&mut self, spec: &Spectrum1D) {
        if self.locked {
            return;
        }
        let ppm_vec: Vec<f64> = (0..spec.len()).map(|i| spec.ppm_at(i)).collect();
        if ppm_vec.len() == spec.real.len() && ppm_vec.len() >= 2 {
            self.ppm = ppm_vec;
            self.is_descending = self.ppm.windows(2).all(|w| w[0] > w[1]);
            self.intensities = spec.real.clone();
            self.lod = LodPyramid1d::build(&self.intensities);
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// Construct a [`Trace1d`] directly from an [`AxisPpm`] descriptor and `f32` spectral slice.
    pub fn from_axis_and_f32(
        id: impl Into<String>,
        label: impl Into<String>,
        covariate: f64,
        axis: &AxisPpm,
        data: &[f32],
    ) -> Self {
        let n = axis.size.min(data.len());
        let mut ppm = Vec::with_capacity(n);
        let mut intensities = Vec::with_capacity(n);
        for (i, &val) in data.iter().take(n).enumerate() {
            ppm.push(axis.index_to_ppm(i as f64));
            intensities.push(val as f64);
        }
        Self::new(id, label, covariate, ppm, intensities)
    }

    /// Builder helper assigning the trace display color (`[r, g, b, a]`).
    #[inline]
    pub fn with_color(mut self, color_rgba: [u8; 4]) -> Self {
        self.color_rgba = color_rgba;
        self
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ppm.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ppm.is_empty()
    }

    #[inline]
    pub fn raw_ppm(&self) -> &[f64] {
        &self.ppm
    }

    #[inline]
    pub fn raw_intensities(&self) -> &[f64] {
        &self.raw_intensities
    }

    #[inline]
    pub fn intensities(&self) -> &[f64] {
        &self.intensities
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Effective chemical shift at sample `idx` incorporating `shift_offset_ppm`.
    #[inline]
    pub fn effective_ppm(&self, idx: usize) -> f64 {
        self.ppm[idx] + self.shift_offset_ppm
    }

    /// Effective scaled intensity at sample `idx` incorporating `scale`.
    #[inline]
    pub fn effective_intensity(&self, idx: usize) -> f64 {
        self.intensities[idx] * self.scale
    }

    /// Replace working `intensities` (rebuilding the LOD pyramid) unless `self.locked` is set.
    pub fn set_working_intensities(&mut self, next: Vec<f64>) {
        if self.locked || next.len() != self.ppm.len() {
            return;
        }
        self.intensities = next;
        self.lod = LodPyramid1d::build(&self.intensities);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Restore raw unaligned, unnormalized intensities and reset `scale = 1.0`, `shift_offset_ppm = 0.0`
    /// unless `self.locked` is set.
    pub fn reset_to_raw(&mut self) {
        if self.locked {
            return;
        }
        self.intensities.clone_from(&self.raw_intensities);
        self.scale = 1.0;
        self.shift_offset_ppm = 0.0;
        self.lod = LodPyramid1d::build(&self.intensities);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Ordered `(min_ppm, max_ppm)` chemical shift bounds incorporating `shift_offset_ppm`.
    pub fn ppm_bounds(&self) -> Option<(f64, f64)> {
        let first = *self.ppm.first()? + self.shift_offset_ppm;
        let last = *self.ppm.last()? + self.shift_offset_ppm;
        Some((first.min(last), first.max(last)))
    }

    /// Mean unsigned grid step $|\Delta\delta|$ in ppm.
    pub fn mean_step_ppm(&self) -> f64 {
        if self.ppm.len() < 2 {
            return 1e-3;
        }
        let (lo, hi) = self.ppm_bounds().unwrap_or((0.0, 1.0));
        ((hi - lo) / ((self.ppm.len() - 1) as f64)).max(1e-9)
    }

    /// Maximum absolute effective intensity $\max_k |S_i(\delta_k)|$ across the trace.
    pub fn max_abs_effective(&self) -> f64 {
        let s = self.scale.abs();
        if let Some(top) = self.lod.levels.last() {
            top.iter().fold(0.0_f64, |acc, b| {
                acc.max(b.min_val.abs()).max(b.max_val.abs())
            }) * s
        } else {
            self.intensities
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                * s
        }
    }

    /// Inclusive native index span `[i_start, i_end]` covering `[ppm_min, ppm_max]` (with 1-sample
    /// margin on each side for clean boundary clipping).
    pub fn index_range_for_ppm(&self, ppm_a: f64, ppm_b: f64) -> Option<(usize, usize)> {
        let n = self.ppm.len();
        if n == 0 {
            return None;
        }
        let lo = ppm_a.min(ppm_b) - self.shift_offset_ppm;
        let hi = ppm_a.max(ppm_b) - self.shift_offset_ppm;

        if self.is_descending {
            // ppm[0] >= ppm[1] >= ... >= ppm[n-1]
            if hi < self.ppm[n - 1] || lo > self.ppm[0] {
                return None;
            }
            let i0 = self.ppm.partition_point(|&p| p > hi).saturating_sub(1);
            let i1 = self.ppm.partition_point(|&p| p >= lo).min(n - 1);
            Some((i0.min(i1), i0.max(i1)))
        } else {
            // ppm[0] <= ppm[1] <= ... <= ppm[n-1]
            if hi < self.ppm[0] || lo > self.ppm[n - 1] {
                return None;
            }
            let i0 = self.ppm.partition_point(|&p| p < lo).saturating_sub(1);
            let i1 = self.ppm.partition_point(|&p| p <= hi).min(n - 1);
            Some((i0.min(i1), i0.max(i1)))
        }
    }

    /// Evaluate exact piecewise-linear interpolated scaled intensity $S_i(\delta)$ at `target_ppm`
    /// in $O(\log N)$ time (returning `0.0` outside the trace's chemical-shift domain).
    pub fn sample_at_ppm(&self, target_ppm: f64) -> f64 {
        let n = self.ppm.len();
        if n == 0 || !target_ppm.is_finite() {
            return 0.0;
        }
        let raw_q = target_ppm - self.shift_offset_ppm;
        if n == 1 {
            return if (raw_q - self.ppm[0]).abs() <= 1e-6 {
                self.effective_intensity(0)
            } else {
                0.0
            };
        }

        if self.is_descending {
            if raw_q > self.ppm[0] || raw_q < self.ppm[n - 1] {
                return 0.0;
            }
            let idx = self.ppm.partition_point(|&p| p > raw_q);
            if idx == 0 {
                return self.effective_intensity(0);
            }
            if idx >= n {
                return self.effective_intensity(n - 1);
            }
            let p0 = self.ppm[idx - 1];
            let p1 = self.ppm[idx];
            let denom = p1 - p0;
            if denom.abs() <= 1e-18 {
                return self.effective_intensity(idx);
            }
            let t = ((raw_q - p0) / denom).clamp(0.0, 1.0);
            let y0 = self.effective_intensity(idx - 1);
            let y1 = self.effective_intensity(idx);
            y0 + t * (y1 - y0)
        } else {
            if raw_q < self.ppm[0] || raw_q > self.ppm[n - 1] {
                return 0.0;
            }
            let idx = self.ppm.partition_point(|&p| p < raw_q);
            if idx == 0 {
                return self.effective_intensity(0);
            }
            if idx >= n {
                return self.effective_intensity(n - 1);
            }
            let p0 = self.ppm[idx - 1];
            let p1 = self.ppm[idx];
            let denom = p1 - p0;
            if denom.abs() <= 1e-18 {
                return self.effective_intensity(idx);
            }
            let t = ((raw_q - p0) / denom).clamp(0.0, 1.0);
            let y0 = self.effective_intensity(idx - 1);
            let y1 = self.effective_intensity(idx);
            y0 + t * (y1 - y0)
        }
    }

    /// Extract a peak-preserving `(effective_ppm, effective_intensity)` polyline within
    /// `[view_ppm_min, view_ppm_max]` bounded to at most `~2 * target_columns` vertices using the
    /// precomputed dyadic [`LodPyramid1d`].
    pub fn decimate_for_viewport(
        &self,
        view_ppm_min: f64,
        view_ppm_max: f64,
        target_columns: usize,
    ) -> Vec<(f64, f64)> {
        let Some((i0, i1)) = self.index_range_for_ppm(view_ppm_min, view_ppm_max) else {
            return Vec::new();
        };
        let visible_len = i1 - i0 + 1;
        let max_cols = target_columns.max(32);

        // Exact full-resolution path when zoomed in
        if visible_len <= 2 * max_cols || self.lod.levels.is_empty() {
            let mut out = Vec::with_capacity(visible_len);
            for idx in i0..=i1 {
                out.push((self.effective_ppm(idx), self.effective_intensity(idx)));
            }
            return out;
        }

        // Choose highest dyadic pyramid level whose bucket count over [i0..=i1] stays >= max_cols
        let mut chosen_lvl = 0usize;
        for l in 0..self.lod.levels.len() {
            let stride = 1usize << (l + 1);
            if visible_len / stride >= max_cols {
                chosen_lvl = l;
            } else {
                break;
            }
        }

        let stride = 1usize << (chosen_lvl + 1);
        let buckets = &self.lod.levels[chosen_lvl];
        let b0 = i0 / stride;
        let b1 = (i1 / stride).min(buckets.len().saturating_sub(1));
        let mut out = Vec::with_capacity((b1.saturating_sub(b0) + 1) * 2 + 2);
        let scale = self.scale;

        for &bk in &buckets[b0..=b1] {
            let idx_min = bk.min_idx as usize;
            let idx_max = bk.max_idx as usize;
            let (first_i, first_v, second_i, second_v) = if scale >= 0.0 {
                if idx_min <= idx_max {
                    (idx_min, bk.min_val * scale, idx_max, bk.max_val * scale)
                } else {
                    (idx_max, bk.max_val * scale, idx_min, bk.min_val * scale)
                }
            } else if idx_min <= idx_max {
                (idx_min, bk.min_val * scale, idx_max, bk.max_val * scale)
            } else {
                (idx_max, bk.max_val * scale, idx_min, bk.min_val * scale)
            };

            if first_i >= i0 && first_i <= i1 {
                out.push((self.effective_ppm(first_i), first_v));
            }
            if second_i != first_i && second_i >= i0 && second_i <= i1 {
                out.push((self.effective_ppm(second_i), second_v));
            }
        }
        out
    }
}

// ============================================================================
// Pure `f64` Quantitative Algorithms: Integration, Normalization, OLS Difference & FFT Interval Alignment
// ============================================================================

/// Integrate a `Trace1d` over `[ppm_min, ppm_max]` using exact continuous piecewise-linear
/// trapezoidal quadrature (including exact linear interpolation at both `[ppm_min, ppm_max]`
/// boundaries so grid-misaligned or shifted traces retain `< 1e-12` analytical accuracy).
pub fn integrate_trace_region_f64(
    trace: &Trace1d,
    ppm_a: f64,
    ppm_b: f64,
    subtract_edge_baseline: bool,
) -> f64 {
    let lo_req = ppm_a.min(ppm_b);
    let hi_req = ppm_a.max(ppm_b);
    if !lo_req.is_finite() || !hi_req.is_finite() || hi_req <= lo_req || trace.len() < 2 {
        return 0.0;
    }
    let Some((trace_min, trace_max)) = trace.ppm_bounds() else {
        return 0.0;
    };
    let lo = lo_req.max(trace_min);
    let hi = hi_req.min(trace_max);
    if hi <= lo {
        return 0.0;
    }

    let y_lo = trace.sample_at_ppm(lo);
    let y_hi = trace.sample_at_ppm(hi);

    let Some((i0, i1)) = trace.index_range_for_ppm(lo, hi) else {
        return 0.0;
    };

    let mut area = 0.0_f64;
    let mut prev_p = lo;
    let mut prev_y = y_lo;

    if trace.is_descending {
        // Iterate from i1 down to i0 so effective_ppm increases monotonically from lo -> hi
        for idx in (i0..=i1).rev() {
            let p = trace.effective_ppm(idx);
            if p > lo && p < hi {
                let y = trace.effective_intensity(idx);
                area += 0.5 * (prev_y + y) * (p - prev_p);
                prev_p = p;
                prev_y = y;
            }
        }
    } else {
        for idx in i0..=i1 {
            let p = trace.effective_ppm(idx);
            if p > lo && p < hi {
                let y = trace.effective_intensity(idx);
                area += 0.5 * (prev_y + y) * (p - prev_p);
                prev_p = p;
                prev_y = y;
            }
        }
    }

    if hi > prev_p {
        area += 0.5 * (prev_y + y_hi) * (hi - prev_p);
    }

    if subtract_edge_baseline {
        area -= 0.5 * (y_lo + y_hi) * (hi - lo);
    }
    area
}

/// Integrate $\int_{\text{ppm\_min}}^{\text{ppm\_max}} |S_i(\delta)|\,d\delta$ across `trace`.
pub fn integrate_trace_abs_region_f64(trace: &Trace1d, ppm_a: f64, ppm_b: f64) -> f64 {
    let lo_req = ppm_a.min(ppm_b);
    let hi_req = ppm_a.max(ppm_b);
    if !lo_req.is_finite() || !hi_req.is_finite() || hi_req <= lo_req || trace.len() < 2 {
        return 0.0;
    }
    let Some((trace_min, trace_max)) = trace.ppm_bounds() else {
        return 0.0;
    };
    let lo = lo_req.max(trace_min);
    let hi = hi_req.min(trace_max);
    if hi <= lo {
        return 0.0;
    }

    let Some((i0, i1)) = trace.index_range_for_ppm(lo, hi) else {
        return 0.0;
    };

    let mut knots: Vec<(f64, f64)> = Vec::with_capacity(i1 - i0 + 3);
    knots.push((lo, trace.sample_at_ppm(lo)));
    if trace.is_descending {
        for idx in (i0..=i1).rev() {
            let p = trace.effective_ppm(idx);
            if p > lo && p < hi {
                knots.push((p, trace.effective_intensity(idx)));
            }
        }
    } else {
        for idx in i0..=i1 {
            let p = trace.effective_ppm(idx);
            if p > lo && p < hi {
                knots.push((p, trace.effective_intensity(idx)));
            }
        }
    }
    knots.push((hi, trace.sample_at_ppm(hi)));

    let mut area = 0.0_f64;
    for w in knots.windows(2) {
        let (p0, y0) = w[0];
        let (p1, y1) = w[1];
        let dp = p1 - p0;
        if dp <= 0.0 {
            continue;
        }
        if (y0 >= 0.0 && y1 >= 0.0) || (y0 <= 0.0 && y1 <= 0.0) {
            area += 0.5 * (y0.abs() + y1.abs()) * dp;
        } else {
            // Exact zero-crossing split for piecewise-linear |S(delta)|
            let frac = y0.abs() / (y0.abs() + y1.abs());
            area += 0.5 * y0.abs() * (dp * frac) + 0.5 * y1.abs() * (dp * (1.0 - frac));
        }
    }
    area
}

/// Normalize unlocked traces in-place according to `mode` (Craig et al., *Anal. Chem.* 2006, 78,
/// 2262–2267). Locked traces (`trace.locked == true`) are strictly preserved untouched.
pub fn normalize_traces(traces: &mut [Trace1d], mode: NormalizationMode) {
    for trace in traces.iter_mut() {
        if trace.locked || trace.is_empty() {
            continue;
        }
        match mode {
            NormalizationMode::None => {
                trace.scale = 1.0;
                trace.generation = trace.generation.wrapping_add(1);
            }
            NormalizationMode::TotalArea => {
                // Evaluate unscaled integral by temporarily reading scale = 1.0
                let saved_scale = trace.scale;
                trace.scale = 1.0;
                let (lo, hi) = trace.ppm_bounds().unwrap_or((0.0, 1.0));
                let signed = integrate_trace_region_f64(trace, lo, hi, false);
                let norm = if signed.abs() > 1e-15 {
                    signed.abs()
                } else {
                    integrate_trace_abs_region_f64(trace, lo, hi)
                };
                trace.scale = if norm > 1e-30 {
                    if signed < -1e-15 {
                        -1.0 / norm
                    } else {
                        1.0 / norm
                    }
                } else {
                    saved_scale
                };
                trace.generation = trace.generation.wrapping_add(1);
            }
            NormalizationMode::TotalAbsArea => {
                let saved_scale = trace.scale;
                trace.scale = 1.0;
                let (lo, hi) = trace.ppm_bounds().unwrap_or((0.0, 1.0));
                let norm = integrate_trace_abs_region_f64(trace, lo, hi);
                trace.scale = if norm > 1e-30 {
                    1.0 / norm
                } else {
                    saved_scale
                };
                trace.generation = trace.generation.wrapping_add(1);
            }
            NormalizationMode::ReferencePeakHeight { ppm_min, ppm_max } => {
                let saved_scale = trace.scale;
                trace.scale = 1.0;
                let lo = ppm_min.min(ppm_max);
                let hi = ppm_min.max(ppm_max);
                let mut peak_abs = 0.0_f64;
                if let Some((i0, i1)) = trace.index_range_for_ppm(lo, hi) {
                    for idx in i0..=i1 {
                        let p = trace.effective_ppm(idx);
                        if p >= lo && p <= hi {
                            peak_abs = peak_abs.max(trace.intensities[idx].abs());
                        }
                    }
                }
                peak_abs = peak_abs
                    .max(trace.sample_at_ppm(lo).abs())
                    .max(trace.sample_at_ppm(hi).abs());
                if peak_abs > 1e-30 {
                    trace.scale = 1.0 / peak_abs;
                    trace.generation = trace.generation.wrapping_add(1);
                } else {
                    trace.scale = saved_scale;
                }
            }
            NormalizationMode::ReferenceRegionIntegral { ppm_min, ppm_max } => {
                let saved_scale = trace.scale;
                trace.scale = 1.0;
                let signed = integrate_trace_region_f64(trace, ppm_min, ppm_max, false);
                let norm = if signed.abs() > 1e-15 {
                    signed
                } else {
                    integrate_trace_abs_region_f64(trace, ppm_min, ppm_max)
                };
                trace.scale = if norm.abs() > 1e-30 {
                    1.0 / norm
                } else {
                    saved_scale
                };
                trace.generation = trace.generation.wrapping_add(1);
            }
        }
    }
}

/// Estimate ordinary least-squares (`OLS`) scaling factor $\alpha$ (and optional baseline offset $\beta$)
/// minimizing $\sum_{\delta_k \in [\text{ppm\_min}, \text{ppm\_max}]} (S_{\text{target}}(\delta_k) - (\alpha S_{\text{ref}}(\delta_k) + \beta))^2$.
///
/// Returns `(alpha, beta, residual_rms)`.
pub fn estimate_difference_alpha_ols(
    target: &Trace1d,
    reference: &Trace1d,
    ppm_a: f64,
    ppm_b: f64,
    fit_intercept: bool,
) -> (f64, f64, f64) {
    let lo = ppm_a.min(ppm_b);
    let hi = ppm_a.max(ppm_b);
    let Some((i0, i1)) = target.index_range_for_ppm(lo, hi) else {
        return (1.0, 0.0, 0.0);
    };

    let mut xs = Vec::with_capacity(i1 - i0 + 1);
    let mut ys = Vec::with_capacity(i1 - i0 + 1);
    for idx in i0..=i1 {
        let p = target.effective_ppm(idx);
        if p >= lo && p <= hi {
            let y_tgt = target.effective_intensity(idx);
            let x_ref = if target.ppm.len() == reference.ppm.len()
                && (target.effective_ppm(idx) - reference.effective_ppm(idx)).abs() <= 1e-13
            {
                reference.effective_intensity(idx)
            } else {
                reference.sample_at_ppm(p)
            };
            xs.push(x_ref);
            ys.push(y_tgt);
        }
    }

    let n = xs.len();
    if n == 0 {
        return (1.0, 0.0, 0.0);
    }

    let (alpha, beta) = if fit_intercept && n >= 2 {
        let inv_n = 1.0 / (n as f64);
        let mean_x = xs.iter().sum::<f64>() * inv_n;
        let mean_y = ys.iter().sum::<f64>() * inv_n;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&x, &y) in xs.iter().zip(&ys) {
            let dx = x - mean_x;
            sxx += dx * dx;
            sxy += dx * (y - mean_y);
        }
        if sxx > 1e-30 {
            let a = sxy / sxx;
            let b = mean_y - a * mean_x;
            (a, b)
        } else {
            (1.0, mean_y - mean_x)
        }
    } else {
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (&x, &y) in xs.iter().zip(&ys) {
            sxx += x * x;
            sxy += x * y;
        }
        let a = if sxx > 1e-30 { sxy / sxx } else { 1.0 };
        (a, 0.0)
    };

    let mut rss = 0.0_f64;
    for (&x, &y) in xs.iter().zip(&ys) {
        let r = y - (alpha * x + beta);
        rss += r * r;
    }
    let rms = (rss / (n as f64)).sqrt();
    (alpha, beta, rms)
}

/// Compute the full difference spectrum $D_i(\delta) = S_i(\delta) - (\alpha_i S_{\text{ref}}(\delta) + \beta_i)$
/// on `target`'s chemical-shift grid.
pub fn compute_difference_trace(
    target: &Trace1d,
    reference: &Trace1d,
    alpha_mode: DifferenceAlphaMode,
    manual_alpha: f64,
) -> DifferenceTraceResult {
    let (alpha, beta, residual_rms) = if let Some(override_a) = target.alpha_override {
        (override_a, 0.0, 0.0)
    } else {
        match alpha_mode {
            DifferenceAlphaMode::Manual => (manual_alpha, 0.0, 0.0),
            DifferenceAlphaMode::LeastSquaresRegion {
                ppm_min,
                ppm_max,
                fit_intercept,
            } => estimate_difference_alpha_ols(target, reference, ppm_min, ppm_max, fit_intercept),
        }
    };

    let n = target.len();
    let mut ppm = Vec::with_capacity(n);
    let mut diff_intensities = Vec::with_capacity(n);
    let same_grid = n == reference.len()
        && n > 0
        && (target.effective_ppm(0) - reference.effective_ppm(0)).abs() <= 1e-13
        && (target.effective_ppm(n - 1) - reference.effective_ppm(n - 1)).abs() <= 1e-13;

    for idx in 0..n {
        let p = target.effective_ppm(idx);
        let s_i = target.effective_intensity(idx);
        let s_ref = if same_grid {
            reference.effective_intensity(idx)
        } else {
            reference.sample_at_ppm(p)
        };
        ppm.push(p);
        diff_intensities.push(s_i - (alpha * s_ref + beta));
    }

    DifferenceTraceResult {
        ppm,
        diff_intensities,
        alpha,
        beta,
        residual_rms,
    }
}

/// Iterative in-place radix-2 Cooley–Tukey FFT / IFFT (`buf.len()` must be a power of two).
///
/// Provenance: Cooley & Tukey (*Math. Comput.* **1965**, 19, 297–301).
pub fn fft_radix2_in_place(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    debug_assert!(
        n.is_power_of_two(),
        "FFT buffer length must be a power of two"
    );

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let theta = sign * 2.0 * PI / (len as f64);
        let w_step = (theta.cos(), theta.sin());
        let mut start = 0usize;
        while start < n {
            let mut w = (1.0_f64, 0.0_f64);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half];
                let tv = (v.0 * w.0 - v.1 * w.1, v.0 * w.1 + v.1 * w.0);
                buf[start + k] = (u.0 + tv.0, u.1 + tv.1);
                buf[start + k + half] = (u.0 - tv.0, u.1 - tv.1);
                w = (
                    w.0 * w_step.0 - w.1 * w_step.1,
                    w.0 * w_step.1 + w.1 * w_step.0,
                );
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.0 *= inv_n;
            c.1 *= inv_n;
        }
    }
}

/// Estimate sub-sample lag $\hat{\tau}$ (in samples, bounded by `[-max_shift_pts, +max_shift_pts]`)
/// maximizing the zero-padded FFT cross-correlation $C[m] = \sum_p \tilde{r}[p]\,\tilde{s}[p + m]$
/// such that resampling $s_{\text{aligned}}[p] = s(p + \hat{\tau})$ aligns `target_seg` onto `ref_seg`.
///
/// Provenance: Savorani, Tomasi & Engelsen (*J. Magn. Reson.* **2010**, 202, 190–202, §2.1).
/// Returns `(lag_points, normalized_correlation)`.
pub fn estimate_fft_shift_points(
    ref_seg: &[f64],
    target_seg: &[f64],
    max_shift_pts: usize,
) -> (f64, f64) {
    let l = ref_seg.len().min(target_seg.len());
    if l < 3 {
        return (0.0, 0.0);
    }
    let capped_shift = max_shift_pts.min(l.saturating_sub(2));
    if capped_shift == 0 {
        return (0.0, 1.0);
    }

    let inv_l = 1.0 / (l as f64);
    let mean_r = ref_seg[..l].iter().sum::<f64>() * inv_l;
    let mean_s = target_seg[..l].iter().sum::<f64>() * inv_l;

    let mut norm_r2 = 0.0_f64;
    let mut norm_s2 = 0.0_f64;
    for k in 0..l {
        let dr = ref_seg[k] - mean_r;
        let ds = target_seg[k] - mean_s;
        norm_r2 += dr * dr;
        norm_s2 += ds * ds;
    }
    let denom = (norm_r2 * norm_s2).sqrt();
    if denom <= 1e-30 {
        return (0.0, 0.0);
    }

    // Zero-pad to >= 2 * L power-of-two to eliminate circular wrap-around aliasing
    let m_fft = (2 * l).next_power_of_two().max(8);
    let mut f_r = vec![(0.0_f64, 0.0_f64); m_fft];
    let mut f_s = vec![(0.0_f64, 0.0_f64); m_fft];
    for k in 0..l {
        f_r[k].0 = ref_seg[k] - mean_r;
        f_s[k].0 = target_seg[k] - mean_s;
    }

    fft_radix2_in_place(&mut f_r, false);
    fft_radix2_in_place(&mut f_s, false);

    // Cross-spectrum: conj(F_r[k]) * F_s[k] -> IFFT[m] = sum_p r[p] * s[p + m]
    for k in 0..m_fft {
        let r = f_r[k];
        let s = f_s[k];
        f_r[k] = (r.0 * s.0 + r.1 * s.1, r.0 * s.1 - r.1 * s.0);
    }
    fft_radix2_in_place(&mut f_r, true);

    let corr_at = |lag: isize| -> f64 {
        let idx = if lag >= 0 {
            (lag as usize) % m_fft
        } else {
            (m_fft as isize + lag).rem_euclid(m_fft as isize) as usize
        };
        f_r[idx].0
    };

    let bound = capped_shift as isize;
    let mut best_lag = 0isize;
    let mut best_val = corr_at(0);
    for lag in -bound..=bound {
        let v = corr_at(lag);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }

    // Sub-sample 3-point parabolic peak refinement (when strictly interior to search window)
    let sub_delta = if best_lag > -bound && best_lag < bound {
        let c_m1 = corr_at(best_lag - 1);
        let c_0 = best_val;
        let c_p1 = corr_at(best_lag + 1);
        let curv = c_m1 - 2.0 * c_0 + c_p1;
        if curv < -1e-18 {
            ((c_m1 - c_p1) / (2.0 * curv)).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let refined_lag = (best_lag as f64) + sub_delta;

    // Evaluate true overlap-window Pearson correlation at `refined_lag` (free of zero-pad edge bias)
    let mut ov_pairs: Vec<(f64, f64)> = Vec::with_capacity(l);
    let max_idx = (l - 1) as f64;
    for (p, &r_val) in ref_seg.iter().take(l).enumerate() {
        let q = (p as f64) + refined_lag;
        if q >= 0.0 && q <= max_idx {
            ov_pairs.push((r_val, cubic_catmull_rom_sample(&target_seg[..l], q)));
        }
    }
    let norm_corr = if ov_pairs.len() >= 3 {
        let inv_m = 1.0 / (ov_pairs.len() as f64);
        let mr = ov_pairs.iter().map(|&(r, _)| r).sum::<f64>() * inv_m;
        let ms = ov_pairs.iter().map(|&(_, s)| s).sum::<f64>() * inv_m;
        let (mut sr2, mut ss2, mut srs) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &(r, s) in &ov_pairs {
            let dr = r - mr;
            let ds = s - ms;
            sr2 += dr * dr;
            ss2 += ds * ds;
            srs += dr * ds;
        }
        let d = (sr2 * ss2).sqrt();
        if d > 1e-30 {
            (srs / d).clamp(-1.0, 1.0)
        } else {
            (best_val / denom).clamp(-1.0, 1.0)
        }
    } else {
        (best_val / denom).clamp(-1.0, 1.0)
    };
    (refined_lag, norm_corr)
}

/// 4-point Catmull–Rom cubic convolution interpolator (`Keys` 1981) with endpoint clamping
/// (interval boundary value fill, Savorani et al. 2010 §2.2).
#[inline]
pub fn cubic_catmull_rom_sample(seg: &[f64], pos: f64) -> f64 {
    let n = seg.len();
    if n == 0 {
        return 0.0;
    }
    if pos <= 0.0 {
        return seg[0];
    }
    let last = (n - 1) as f64;
    if pos >= last {
        return seg[n - 1];
    }

    let i1 = pos.floor() as isize;
    let t = pos - (i1 as f64);
    let get = |idx: isize| -> f64 { seg[idx.clamp(0, (n - 1) as isize) as usize] };

    let y0 = get(i1 - 1);
    let y1 = get(i1);
    let y2 = get(i1 + 1);
    let y3 = get(i1 + 2);

    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let a2 = -0.5 * y0 + 0.5 * y2;
    let a3 = y1;
    ((a0 * t + a1) * t + a2) * t + a3
}

/// Resample `data[start..=end_inclusive]` in-place by fractional lag `lag_points`
/// (`aligned[k] = raw(k + lag_points)`).
pub fn shift_interval_in_place(
    data: &mut [f64],
    start: usize,
    end_inclusive: usize,
    lag_points: f64,
) {
    if start >= end_inclusive || end_inclusive >= data.len() || lag_points.abs() <= 1e-12 {
        return;
    }
    let orig: Vec<f64> = data[start..=end_inclusive].to_vec();
    for (k, slot) in data[start..=end_inclusive].iter_mut().enumerate() {
        *slot = cubic_catmull_rom_sample(&orig, (k as f64) + lag_points);
    }
}

/// Align all unlocked traces in `traces` (`i != ref_idx`) against `traces[ref_idx]` across
/// `intervals` via interval correlation-shifting FFT cross-correlation (Savorani et al.,
/// *J. Magn. Reson.* **2010**, 202, 190–202).
pub fn align_traces_interval_fft(
    traces: &mut [Trace1d],
    ref_idx: usize,
    intervals: &[AlignmentInterval],
    scope: AlignmentScope,
) -> Vec<IntervalShiftRecord> {
    if ref_idx >= traces.len() || intervals.is_empty() {
        return Vec::new();
    }
    let ref_snapshot = traces[ref_idx].clone();
    let ref_dt_ppm = ref_snapshot.mean_step_ppm();
    let mut records = Vec::new();

    for (idx, trace) in traces.iter_mut().enumerate() {
        if idx == ref_idx || trace.locked || trace.len() < 4 {
            continue;
        }
        match scope {
            AlignmentScope::GlobalShiftFromRegion => {
                let iv = intervals[0];
                let lo = iv.ppm_min.min(iv.ppm_max);
                let hi = iv.ppm_min.max(iv.ppm_max);
                if hi <= lo {
                    continue;
                }
                let dt = ref_dt_ppm.min(trace.mean_step_ppm()).max(1e-6);
                let n_pts = (((hi - lo) / dt).round() as usize + 1).clamp(8, 131_072);
                let step = (hi - lo) / ((n_pts - 1) as f64);

                let mut ref_seg = Vec::with_capacity(n_pts);
                let mut tgt_seg = Vec::with_capacity(n_pts);
                for k in 0..n_pts {
                    let p = lo + (k as f64) * step;
                    ref_seg.push(ref_snapshot.sample_at_ppm(p));
                    tgt_seg.push(trace.sample_at_ppm(p));
                }
                let max_pts = ((iv.max_shift_ppm / step).round() as usize).max(1);
                let (lag_pts, corr) = estimate_fft_shift_points(&ref_seg, &tgt_seg, max_pts);
                let delta_ppm = -lag_pts * step;
                trace.shift_offset_ppm += delta_ppm;
                trace.generation = trace.generation.wrapping_add(1);
                records.push(IntervalShiftRecord {
                    trace_id: trace.id.clone(),
                    ppm_min: lo,
                    ppm_max: hi,
                    shift_points: lag_pts,
                    shift_ppm: delta_ppm,
                    correlation: corr,
                });
            }
            AlignmentScope::LocalIntervals => {
                let mut modified = false;
                let mut updated = trace.intensities.clone();
                let signed_step = if trace.len() >= 2 {
                    trace.ppm[1] - trace.ppm[0]
                } else {
                    -ref_dt_ppm
                };

                for iv in intervals {
                    let lo = iv.ppm_min.min(iv.ppm_max);
                    let hi = iv.ppm_min.max(iv.ppm_max);
                    let Some((i0, i1)) = trace.index_range_for_ppm(lo, hi) else {
                        continue;
                    };
                    let seg_len = i1 - i0 + 1;
                    if seg_len < 6 {
                        continue;
                    }
                    let mut ref_seg = Vec::with_capacity(seg_len);
                    let mut tgt_seg = Vec::with_capacity(seg_len);
                    for (k, &upd_val) in updated.iter().enumerate().take(i1 + 1).skip(i0) {
                        ref_seg.push(ref_snapshot.sample_at_ppm(trace.effective_ppm(k)));
                        tgt_seg.push(upd_val * trace.scale);
                    }
                    let max_pts =
                        ((iv.max_shift_ppm / signed_step.abs().max(1e-9)).round() as usize).max(1);
                    let (lag_pts, corr) = estimate_fft_shift_points(&ref_seg, &tgt_seg, max_pts);
                    shift_interval_in_place(&mut updated, i0, i1, lag_pts);
                    modified = true;
                    records.push(IntervalShiftRecord {
                        trace_id: trace.id.clone(),
                        ppm_min: lo,
                        ppm_max: hi,
                        shift_points: lag_pts,
                        shift_ppm: -lag_pts * signed_step,
                        correlation: corr,
                    });
                }

                if modified {
                    trace.set_working_intensities(updated);
                }
            }
        }
    }

    records
}

/// Evaluate all `regions` across `traces` to produce a quantitative kinetics / titration /
/// reaction-progress [`RoiMatrix`].
pub fn compute_roi_matrix(
    traces: &[Trace1d],
    regions: &[RoiRegion1d],
    ref_trace_idx: usize,
    formula: RoiRatioFormula,
) -> RoiMatrix {
    let k = regions.len();
    let mut raw_areas: Vec<Vec<f64>> = Vec::with_capacity(traces.len());
    for trace in traces {
        let mut row_areas = Vec::with_capacity(k);
        for reg in regions {
            let (lo, hi) = reg.ordered_bounds();
            row_areas.push(integrate_trace_region_f64(
                trace,
                lo,
                hi,
                reg.edge_baseline_correction,
            ));
        }
        raw_areas.push(row_areas);
    }

    let safe_ref = ref_trace_idx.min(traces.len().saturating_sub(1));
    let mut rows = Vec::with_capacity(traces.len());

    for (i, trace) in traces.iter().enumerate() {
        let areas = &raw_areas[i];
        let normalized_ratio = if areas.is_empty() {
            0.0
        } else {
            match formula {
                RoiRatioFormula::AutoReactionOrDecay => {
                    if k >= 2 {
                        let sum: f64 = areas.iter().sum();
                        if sum.abs() > 1e-30 {
                            areas[0] / sum
                        } else {
                            0.0
                        }
                    } else {
                        let denom = raw_areas
                            .get(safe_ref)
                            .and_then(|r| r.first())
                            .copied()
                            .unwrap_or(0.0);
                        if denom.abs() > 1e-30 {
                            areas[0] / denom
                        } else {
                            0.0
                        }
                    }
                }
                RoiRatioFormula::FirstOverSum => {
                    let sum: f64 = areas.iter().sum();
                    if sum.abs() > 1e-30 {
                        areas[0] / sum
                    } else {
                        0.0
                    }
                }
                RoiRatioFormula::TargetOverRefRegion {
                    target_idx,
                    ref_idx,
                } => {
                    let num = areas.get(target_idx).copied().unwrap_or(0.0);
                    let den = areas.get(ref_idx).copied().unwrap_or(0.0);
                    if den.abs() > 1e-30 {
                        num / den
                    } else {
                        0.0
                    }
                }
                RoiRatioFormula::RelativeToRefTrace { region_idx } => {
                    let num = areas.get(region_idx).copied().unwrap_or(0.0);
                    let den = raw_areas
                        .get(safe_ref)
                        .and_then(|r| r.get(region_idx))
                        .copied()
                        .unwrap_or(0.0);
                    if den.abs() > 1e-30 {
                        num / den
                    } else {
                        0.0
                    }
                }
            }
        };

        rows.push(RoiMatrixRow {
            trace_id: trace.id.clone(),
            covariate: trace.covariate,
            areas: areas.clone(),
            normalized_ratio,
        });
    }

    RoiMatrix {
        regions: regions.to_vec(),
        rows,
    }
}

/// Diverging dark-workbench colormap mapping signed normalized intensity `v in [-1.0, 1.0]` to RGBA.
#[inline]
fn diverging_heatmap_rgba(v: f64) -> [u8; 4] {
    let clamped = v.clamp(-1.0, 1.0);
    // Base dark canvas: (14, 18, 26)
    if clamped >= 0.0 {
        let t = clamped.sqrt();
        if t < 0.55 {
            let u = t / 0.55;
            [
                (14.0 + u * (30.0 - 14.0)).round() as u8,
                (18.0 + u * (175.0 - 18.0)).round() as u8,
                (26.0 + u * (238.0 - 26.0)).round() as u8,
                255,
            ]
        } else {
            let u = (t - 0.55) / 0.45;
            [
                (30.0 + u * (252.0 - 30.0)).round() as u8,
                (175.0 + u * (246.0 - 175.0)).round() as u8,
                (238.0 + u * (198.0 - 238.0)).round() as u8,
                255,
            ]
        }
    } else {
        let t = (-clamped).sqrt();
        [
            (14.0 + t * (244.0 - 14.0)).round() as u8,
            (18.0 + t * (68.0 - 18.0)).round() as u8,
            (26.0 + t * (102.0 - 26.0)).round() as u8,
            255,
        ]
    }
}

/// Synthesize a `width × height` unmultiplied RGBA buffer (`4 * width * height` bytes) for
/// [`Stack1dViewMode::Pseudo2dHeatmap`] across `[view_ppm_max -> view_ppm_min]` (left-to-right
/// inverted NMR axis) and visible traces along `y`.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_pseudo2d_rgba(
    traces: &[Trace1d],
    view_ppm_min: f64,
    view_ppm_max: f64,
    width: usize,
    height: usize,
    contrast_floor_frac: f64,
    contrast_ceil_frac: f64,
    sort_by_covariate: bool,
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut rgba = vec![0u8; w * h * 4];

    let mut ordered_indices: Vec<usize> = traces
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.visible.then_some(i))
        .collect();

    if ordered_indices.is_empty() {
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[14, 18, 26, 255]);
        }
        return rgba;
    }

    if sort_by_covariate {
        ordered_indices.sort_by(|&a, &b| traces[a].covariate.total_cmp(&traces[b].covariate));
    }

    let global_max = ordered_indices
        .iter()
        .fold(0.0_f64, |acc, &i| acc.max(traces[i].max_abs_effective()))
        .max(1e-18);

    let floor = contrast_floor_frac.clamp(0.0, 0.90) * global_max;
    let ceil = (contrast_ceil_frac.clamp(0.02, 1.0) * global_max).max(floor + 1e-18);
    let inv_span = 1.0 / (ceil - floor);

    let lo = view_ppm_min.min(view_ppm_max);
    let hi = view_ppm_min.max(view_ppm_max);
    let ppm_span = (hi - lo).max(1e-9);
    let n_vis = ordered_indices.len();

    // Precompute column chemical-shift bounds (inverted NMR axis: col 0 = hi ppm, col w-1 = lo ppm)
    let col_ppm_edges: Vec<(f64, f64)> = (0..w)
        .map(|cx| {
            let p_left = hi - (cx as f64 / w as f64) * ppm_span;
            let p_right = hi - ((cx + 1) as f64 / w as f64) * ppm_span;
            (p_right.min(p_left), p_right.max(p_left))
        })
        .collect();

    // Precompute one `[w]` intensity row per visible trace using peak-preserving max-abs bin pooling
    let mut trace_rows: Vec<Vec<f64>> = Vec::with_capacity(n_vis);
    for &t_idx in &ordered_indices {
        let tr = &traces[t_idx];
        let mut row = vec![0.0_f64; w];
        for (cx, &(bin_lo, bin_hi)) in col_ppm_edges.iter().enumerate() {
            let mid = 0.5 * (bin_lo + bin_hi);
            let mut best = tr.sample_at_ppm(mid);
            if let Some((i0, i1)) = tr.index_range_for_ppm(bin_lo, bin_hi) {
                if i1 - i0 <= 64 {
                    for idx in i0..=i1 {
                        let p = tr.effective_ppm(idx);
                        if p >= bin_lo && p <= bin_hi {
                            let val = tr.effective_intensity(idx);
                            if val.abs() > best.abs() {
                                best = val;
                            }
                        }
                    }
                } else {
                    // Use decimated extrema when zooming out on huge traces
                    let pts = tr.decimate_for_viewport(bin_lo, bin_hi, 2);
                    for &(_, val) in &pts {
                        if val.abs() > best.abs() {
                            best = val;
                        }
                    }
                }
            }
            row[cx] = best;
        }
        trace_rows.push(row);
    }

    for ry in 0..h {
        let pos_f = if h <= 1 || n_vis <= 1 {
            0.0
        } else {
            (ry as f64 / (h - 1) as f64) * ((n_vis - 1) as f64)
        };
        let r0 = (pos_f.floor() as usize).min(n_vis - 1);
        let r1 = (r0 + 1).min(n_vis - 1);
        let frac = pos_f - (r0 as f64);

        let row_offset = ry * w * 4;
        let row0 = &trace_rows[r0];
        let row1 = &trace_rows[r1];
        for (cx, (&v0, &v1)) in row0.iter().zip(row1).enumerate() {
            let val = v0 * (1.0 - frac) + v1 * frac;
            let mag = val.abs();
            let norm_signed = if mag <= floor {
                0.0
            } else {
                val.signum() * ((mag - floor) * inv_span).min(1.0)
            };
            let color = diverging_heatmap_rgba(norm_signed);
            let off = row_offset + cx * 4;
            rgba[off..off + 4].copy_from_slice(&color);
        }
    }

    rgba
}

// ============================================================================
// Synthetic Analytical 1D Demo Builders (Kinetics & STD-NMR Titration)
// ============================================================================

fn add_lorentzian(y: &mut [f64], ppm: &[f64], center: f64, fwhm_ppm: f64, area: f64) {
    let gamma = (0.5 * fwhm_ppm).max(1e-5);
    let g2 = gamma * gamma;
    let inv_pi = 1.0 / PI;
    for (slot, &p) in y.iter_mut().zip(ppm) {
        let dp = p - center;
        *slot += area * inv_pi * gamma / (dp * dp + g2);
    }
}

/// Build a textbook `600 MHz` `1H` small-molecule showcase spectrum (`Ethyl 2-acetoxybenzoate`,
/// `12 H` in `CDCl3` with `dd`, `td`, `q`, `s`, `t` multiplets, residual `CDCl3` at `7.260 ppm`,
/// and `TMS` at `0.000 ppm`) backed by complex causal `Spectrum1D` data for live `PH0`/`PH1` phasing.
pub fn build_clean_1h_showcase_trace() -> Trace1d {
    let obs_mhz = 600.0_f64;
    let sw_hz = 6000.0_f64; // 10.0 ppm sweep width centered at 4.50 ppm (-0.50 .. +9.50 ppm)
    let carrier_ppm = 4.50_f64;
    let n_td = 8192usize;
    let mut lines: Vec<SyntheticLine1D> = Vec::with_capacity(32);

    fn push_dd(
        lines: &mut Vec<SyntheticLine1D>,
        obs_mhz: f64,
        center_ppm: f64,
        j1_hz: f64,
        j2_hz: f64,
        area: f64,
    ) {
        for s1 in [-0.5, 0.5] {
            for s2 in [-0.5, 0.5] {
                let p = center_ppm + (s1 * j1_hz + s2 * j2_hz) / obs_mhz;
                lines.push(SyntheticLine1D::lorentzian(p, 0.25 * area, 0.95));
            }
        }
    }
    fn push_td(
        lines: &mut Vec<SyntheticLine1D>,
        obs_mhz: f64,
        center_ppm: f64,
        j_t_hz: f64,
        j_d_hz: f64,
        area: f64,
    ) {
        for &(m_t, w_t) in &[(-1.0, 0.25), (0.0, 0.50), (1.0, 0.25)] {
            for s_d in [-0.5, 0.5] {
                let p = center_ppm + (m_t * j_t_hz + s_d * j_d_hz) / obs_mhz;
                lines.push(SyntheticLine1D::lorentzian(p, 0.5 * w_t * area, 0.95));
            }
        }
    }

    // Aromatic ring (4H): H-6 (dd, 8.03), H-4 (td, 7.55), H-5 (td, 7.31), H-3 (dd, 7.10)
    push_dd(&mut lines, obs_mhz, 8.03, 7.9, 1.7, 1.0);
    push_td(&mut lines, obs_mhz, 7.55, 7.7, 1.7, 1.0);
    push_td(&mut lines, obs_mhz, 7.31, 7.6, 1.2, 1.0);
    push_dd(&mut lines, obs_mhz, 7.10, 8.1, 1.2, 1.0);

    // Quartet -OCH2- (2H, 4.36 ppm, J = 7.1 Hz)
    for &(m, w) in &[(-1.5, 0.125), (-0.5, 0.375), (0.5, 0.375), (1.5, 0.125)] {
        lines.push(SyntheticLine1D::lorentzian(
            4.36 + (m * 7.1) / obs_mhz,
            2.0 * w,
            0.90,
        ));
    }
    // Acetyl singlet -COCH3 (3H, 2.35 ppm)
    lines.push(SyntheticLine1D::lorentzian(2.35, 3.0, 0.90));
    // Triplet -CH3 (3H, 1.38 ppm, J = 7.1 Hz)
    for &(m, w) in &[(-1.0, 0.25), (0.0, 0.50), (1.0, 0.25)] {
        lines.push(SyntheticLine1D::lorentzian(
            1.38 + (m * 7.1) / obs_mhz,
            3.0 * w,
            0.90,
        ));
    }
    // Residual CHCl3 (7.260 ppm) & TMS internal reference (0.000 ppm)
    lines.push(SyntheticLine1D::lorentzian(7.260, 0.18, 0.85));
    lines.push(SyntheticLine1D::lorentzian(0.000, 0.35, 0.80));

    let mut fid = synthesize_fid_1d(
        "10 · 1H Ethyl 2-acetoxybenzoate",
        Experiment1DKind::Proton1D,
        n_td,
        sw_hz,
        obs_mhz,
        carrier_ppm,
        &lines,
    );
    apply_apodization_1d(&mut fid, Apodization1D::Exponential { lb_hz: 0.70 }, 0.5);
    zero_fill_pow2_1d(&mut fid, 2);
    let mut spec = fft_1d(&fid);
    spec.solvent = Some("CDCl3".to_string());
    Trace1d::from_spectrum1d("showcase_1h", 0.0, spec)
        .with_color(default_trace_color(0))
        .with_demo(true)
}

/// Build a deterministic 8-timepoint first-order reaction kinetics 1D `1H` array (`A -> B`,
/// `k = 0.045 min^-1`) with an invariant internal standard (`1.20 ppm`) and slight realistic
/// temperature/shim pH peak drift so users can test Overlay, Tilted Stack, regional FFT alignment, and ROI
/// Kinetics TSV export in one click.
pub fn build_kinetics_demo_traces() -> (Vec<Trace1d>, Vec<RoiRegion1d>) {
    let n_pts = 4096usize;
    let hi_ppm = 8.60_f64;
    let lo_ppm = 0.40_f64;
    let step = (lo_ppm - hi_ppm) / ((n_pts - 1) as f64);
    let ppm: Vec<f64> = (0..n_pts).map(|i| hi_ppm + (i as f64) * step).collect();

    let times_min = [0.0, 5.0, 12.0, 20.0, 32.0, 48.0, 70.0, 100.0];
    let k_rate = 0.042_f64;
    let mut traces = Vec::with_capacity(times_min.len());

    for (idx, &t_min) in times_min.iter().enumerate() {
        let frac_a = (-k_rate * t_min).exp();
        let frac_b = 1.0 - frac_a;
        let slight_drift = 0.0035 * ((idx as f64) - 3.0) * 0.35;

        let mut y = vec![0.0_f64; n_pts];
        // Reactant A: aromatic doublet near 7.65 ppm + quartet CH2 near 4.18 ppm
        add_lorentzian(&mut y, &ppm, 7.665 + slight_drift, 0.008, 1.0 * frac_a);
        add_lorentzian(&mut y, &ppm, 7.635 + slight_drift, 0.008, 1.0 * frac_a);
        for (m, w) in [(-1.5, 1.0), (-0.5, 3.0), (0.5, 3.0), (1.5, 1.0)] {
            add_lorentzian(
                &mut y,
                &ppm,
                4.18 + m * 0.012 + slight_drift * 0.5,
                0.007,
                (w / 4.0) * frac_a,
            );
        }

        // Product B: shifted aromatic doublet near 7.22 ppm + singlet near 3.68 ppm
        add_lorentzian(&mut y, &ppm, 7.235 + slight_drift, 0.008, 1.0 * frac_b);
        add_lorentzian(&mut y, &ppm, 7.205 + slight_drift, 0.008, 1.0 * frac_b);
        add_lorentzian(&mut y, &ppm, 3.68 + slight_drift * 0.4, 0.007, 2.0 * frac_b);

        // Internal reference standard at 1.20 ppm (constant 3H singlet)
        add_lorentzian(&mut y, &ppm, 1.20, 0.007, 1.5);

        let tr = Trace1d::new(
            format!("t_{idx:02}_{t_min:.0}m"),
            format!("t = {t_min:.0} min"),
            t_min,
            ppm.clone(),
            y,
        )
        .with_color(default_trace_color(idx))
        .with_demo(true);
        traces.push(tr);
    }

    let rois = vec![
        RoiRegion1d::new("Product ArH", 7.12, 7.32),
        RoiRegion1d::new("Reactant ArH", 7.55, 7.76),
    ];
    (traces, rois)
}

/// Build a deterministic `STD-NMR` / batch-impurity difference demo (`S_off` reference + `S_on`
/// saturation series where a non-binding co-solute at `1.20 ppm` cancels under OLS $\alpha$ while
/// ligand epitopes at `7.42 ppm` and `3.85 ppm` emerge cleanly in `DifferenceSpectrum` mode).
pub fn build_std_difference_demo_traces() -> (Vec<Trace1d>, Vec<RoiRegion1d>) {
    let n_pts = 4096usize;
    let hi_ppm = 8.40_f64;
    let lo_ppm = 0.50_f64;
    let step = (lo_ppm - hi_ppm) / ((n_pts - 1) as f64);
    let ppm: Vec<f64> = (0..n_pts).map(|i| hi_ppm + (i as f64) * step).collect();

    let sat_times_s: [f64; 5] = [0.0, 0.5, 1.0, 2.0, 4.0];
    let mut traces = Vec::with_capacity(sat_times_s.len());

    for (idx, &t_sat) in sat_times_s.iter().enumerate() {
        // Receiver gain / scan-count scaling perturbation recovered by OLS alpha on [1.05, 1.35] ppm
        let scan_scale = 1.0 - 0.04 * (idx as f64);
        let std_ar = 0.28 * (1.0 - (-0.85 * t_sat).exp());
        let std_aliph = 0.14 * (1.0 - (-0.70 * t_sat).exp());

        let mut y = vec![0.0_f64; n_pts];
        // Binding ligand aromatic epitope (attenuated in S_on, positive in S_on - alpha*S_off or S_off - S_on)
        add_lorentzian(&mut y, &ppm, 7.43, 0.009, scan_scale * (1.0 - std_ar));
        add_lorentzian(&mut y, &ppm, 7.40, 0.009, scan_scale * (1.0 - std_ar));
        // Binding ligand aliphatic epitope
        add_lorentzian(&mut y, &ppm, 3.85, 0.008, scan_scale * (1.2 - std_aliph));
        // Non-binding internal matrix peak at 1.20 ppm (0% STD transfer)
        add_lorentzian(&mut y, &ppm, 1.20, 0.008, scan_scale * 2.0);

        let lbl = if idx == 0 {
            "Off-Resonance (S_ref)".to_string()
        } else {
            format!("On-Resonance ({t_sat:.1} s)")
        };
        traces.push(
            Trace1d::new(format!("std_{idx}"), lbl, t_sat, ppm.clone(), y)
                .with_color(default_trace_color(idx))
                .with_demo(true),
        );
    }

    let rois = vec![
        RoiRegion1d::new("Aromatic Epitope", 7.30, 7.54),
        RoiRegion1d::new("Aliphatic Epitope", 3.74, 3.96),
    ];
    (traces, rois)
}

// ============================================================================
// XML-Escaped Publication Vector SVG Exporter
// ============================================================================

#[inline]
fn xml_escape(raw: &str) -> String {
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

fn nice_nmr_tick_step(span_ppm: f64, target_ticks: usize) -> f64 {
    let raw = (span_ppm.abs() / (target_ticks.max(2) as f64)).max(1e-6);
    let exp = raw.log10().floor();
    let base = 10.0_f64.powf(exp);
    let frac = raw / base;
    let mult = if frac <= 1.5 {
        1.0
    } else if frac <= 3.5 {
        2.0
    } else if frac <= 7.5 {
        5.0
    } else {
        10.0
    };
    mult * base
}

/// Decimate a [`Spectrum1D`] onto `(ppm, intensity)` points over `[lo_ppm, hi_ppm]` for smooth
/// `60 fps` canvas and SVG rendering without mutating or allocating a full [`Trace1d`].
fn sample_spectrum1d_for_viewport(
    spec: &Spectrum1D,
    lo_ppm: f64,
    hi_ppm: f64,
    max_cols: usize,
) -> Vec<(f64, f64)> {
    let n = spec.real.len();
    if n < 2 {
        return Vec::new();
    }
    let lo = lo_ppm.min(hi_ppm);
    let hi = lo_ppm.max(hi_ppm);
    let span = (hi - lo).max(1e-9);
    let mut visible: Vec<(f64, f64)> = Vec::new();
    for (idx, &val) in spec.real.iter().enumerate() {
        let p = spec.axis.index_to_ppm(idx as f64);
        if p >= lo && p <= hi && val.is_finite() {
            visible.push((p, val));
        }
    }
    if visible.len() <= max_cols.saturating_mul(2).max(64) {
        return visible;
    }
    let cols = max_cols.max(32);
    let mut min_pt: Vec<Option<(f64, f64)>> = vec![None; cols];
    let mut max_pt: Vec<Option<(f64, f64)>> = vec![None; cols];
    for (p, v) in visible {
        let frac = ((hi - p) / span).clamp(0.0, 0.999_999);
        let col = (frac * (cols as f64)) as usize;
        let c = col.min(cols - 1);
        match min_pt[c] {
            None => min_pt[c] = Some((p, v)),
            Some((_, mv)) if v < mv => min_pt[c] = Some((p, v)),
            _ => {}
        }
        match max_pt[c] {
            None => max_pt[c] = Some((p, v)),
            Some((_, mv)) if v > mv => max_pt[c] = Some((p, v)),
            _ => {}
        }
    }
    let mut out = Vec::with_capacity(cols * 2);
    for c in 0..cols {
        if let Some(a) = min_pt[c] {
            out.push(a);
            if let Some(b) = max_pt[c] {
                if (b.1 - a.1).abs() > 1e-12 || (b.0 - a.0).abs() > 1e-12 {
                    out.push(b);
                }
            }
        }
    }
    out
}

/// Export the active [`Stack1dState`] viewport as a deterministic, XML-escaped publication SVG
/// document (`SuperimposedOverlay`, `StackedOffset`, or `DifferenceSpectrum`) with an inverted
/// NMR chemical-shift ruler.
pub fn export_stack1d_svg(state: &Stack1dState, width: u32, height: u32) -> String {
    let w = width.max(320) as f64;
    let h = height.max(220) as f64;
    let pad_l = 48.0;
    let pad_r = 28.0;
    let pad_t = 26.0;
    let pad_b = 44.0;
    let plot_w = (w - pad_l - pad_r).max(60.0);
    let plot_h = (h - pad_t - pad_b).max(60.0);

    let lo = state.view_ppm_min.min(state.view_ppm_max);
    let hi = state.view_ppm_min.max(state.view_ppm_max);
    let span = (hi - lo).max(1e-6);
    let ppm_to_x = |ppm: f64| -> f64 { pad_l + ((hi - ppm) / span) * plot_w };

    let mut svg = String::with_capacity(16_384);
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        width.max(320),
        height.max(220),
        width.max(320),
        height.max(220)
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w:.1}\" height=\"{h:.1}\" fill=\"#0e121a\"/>"
    );
    let _ = writeln!(
        svg,
        "  <defs><clipPath id=\"plotClip\"><rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\"/></clipPath></defs>"
    );

    // ROI highlight bands
    for roi in &state.roi_regions {
        let (r_lo, r_hi) = roi.ordered_bounds();
        let x0 = ppm_to_x(r_hi).clamp(pad_l, pad_l + plot_w);
        let x1 = ppm_to_x(r_lo).clamp(pad_l, pad_l + plot_w);
        if x1 > x0 {
            let _ = writeln!(
                svg,
                "  <rect x=\"{x0:.2}\" y=\"{pad_t:.1}\" width=\"{:.2}\" height=\"{plot_h:.1}\" fill=\"#38bdf8\" fill-opacity=\"0.09\"/>",
                x1 - x0
            );
            let _ = writeln!(
                svg,
                "  <text x=\"{:.2}\" y=\"{:.1}\" fill=\"#7dd3fc\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"middle\">{}</text>",
                0.5 * (x0 + x1),
                pad_t + 13.0,
                xml_escape(&roi.label)
            );
        }
    }

    let pred_mirror_active = state.show_predicted_overlay
        && state.predicted_overlay_matches_active_nucleus()
        && state.predicted_overlay_mirror;
    let y_base = if pred_mirror_active {
        pad_t + plot_h * 0.56
    } else {
        pad_t + plot_h * 0.84
    };
    let max_int = state.reference_intensity_ceiling().max(1e-12);
    let y_px_per_unit = if pred_mirror_active {
        (plot_h * 0.46 * state.y_gain) / max_int
    } else {
        (plot_h * 0.70 * state.y_gain) / max_int
    };

    let _ = writeln!(svg, "  <g clip-path=\"url(#plotClip)\">");
    let vis_indices = state.ordered_visible_trace_indices();
    let ref_idx = state.safe_ref_trace_idx();

    for (stack_ord, &t_idx) in vis_indices.iter().enumerate() {
        let Some(tr) = state.traces.get(t_idx) else {
            continue;
        };
        if state.view_mode == Stack1dViewMode::DifferenceSpectrum
            && state.hide_ref_in_difference
            && t_idx == ref_idx
        {
            continue;
        }

        let (dx_px, dy_px) = if state.view_mode == Stack1dViewMode::StackedOffset {
            let step_v = state.stack_vertical_step_px * (stack_ord as f64);
            let tilt_rad = state.stack_tilt_deg.to_radians();
            (step_v * tilt_rad.tan(), -step_v)
        } else {
            (0.0, 0.0)
        };
        let v_off_px = -tr.vertical_offset * plot_h * 0.5;

        let pts: Vec<(f64, f64)> = if state.view_mode == Stack1dViewMode::DifferenceSpectrum
            && t_idx < state.traces.len()
            && !state.traces.is_empty()
        {
            let diff = compute_difference_trace(
                tr,
                &state.traces[ref_idx],
                state.diff_alpha_mode,
                state.manual_alpha,
            );
            let tmp = Trace1d::new(
                tr.id.clone(),
                tr.label.clone(),
                tr.covariate,
                diff.ppm,
                diff.diff_intensities,
            );
            tmp.decimate_for_viewport(lo, hi, plot_w.ceil() as usize)
        } else {
            tr.decimate_for_viewport(lo, hi, plot_w.ceil() as usize)
        };

        if pts.len() >= 2 {
            let [r, g, b, _] = tr.color_rgba;
            let mut path = String::with_capacity(pts.len() * 16);
            for (k, &(p, val)) in pts.iter().enumerate() {
                let sx = ppm_to_x(p) + dx_px;
                let sy = y_base + dy_px + v_off_px - val * y_px_per_unit;
                if k == 0 {
                    let _ = write!(path, "M{sx:.2},{sy:.2}");
                } else {
                    let _ = write!(path, " L{sx:.2},{sy:.2}");
                }
            }
            let _ = writeln!(
                svg,
                "    <path d=\"{path}\" fill=\"none\" stroke=\"#{r:02x}{g:02x}{b:02x}\" stroke-width=\"1.25\"/>"
            );
        }
    }
    if state.show_predicted_overlay && state.predicted_overlay_matches_active_nucleus() {
        if let Some(ref pred_spec) = state.predicted_overlay_spectrum {
            let pred_pts =
                sample_spectrum1d_for_viewport(pred_spec, lo, hi, plot_w.ceil() as usize);
            let pred_max = pred_spec
                .real
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1e-12);
            let y_mirror_base = (y_base + 24.0).min(pad_t + plot_h - 20.0);
            let pred_amp_px = if state.predicted_overlay_mirror {
                (pad_t + plot_h - y_mirror_base - 6.0).max(16.0) * 0.90
            } else {
                plot_h * 0.58
            };
            if pred_pts.len() >= 2 {
                let mut path = String::with_capacity(pred_pts.len() * 16);
                for (k, &(p, val)) in pred_pts.iter().enumerate() {
                    let sx = ppm_to_x(p);
                    let norm_v = val / pred_max;
                    let sy = if state.predicted_overlay_mirror {
                        y_mirror_base + norm_v * pred_amp_px
                    } else {
                        y_base - norm_v * pred_amp_px
                    };
                    if k == 0 {
                        let _ = write!(path, "M{sx:.2},{sy:.2}");
                    } else {
                        let _ = write!(path, " L{sx:.2},{sy:.2}");
                    }
                }
                let _ = writeln!(
                    svg,
                    "    <path d=\"{path}\" fill=\"none\" stroke=\"#0d9488\" stroke-width=\"1.35\" stroke-dasharray=\"5,3\" stroke-opacity=\"0.92\"/>"
                );
            }
        }
    }
    let _ = writeln!(svg, "  </g>");

    // Plot frame + inverted chemical-shift ruler
    let _ = writeln!(
        svg,
        "  <rect x=\"{pad_l:.1}\" y=\"{pad_t:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" fill=\"none\" stroke=\"#334155\" stroke-width=\"1\"/>"
    );
    let tick_step = nice_nmr_tick_step(span, 9);
    let first_tick = (lo / tick_step).ceil() as i64;
    let last_tick = (hi / tick_step).floor() as i64;
    let axis_y = pad_t + plot_h;
    for k in first_tick..=last_tick {
        let p = (k as f64) * tick_step;
        let tx = ppm_to_x(p);
        let _ = writeln!(
            svg,
            "  <line x1=\"{tx:.2}\" y1=\"{axis_y:.1}\" x2=\"{tx:.2}\" y2=\"{:.1}\" stroke=\"#94a3b8\" stroke-width=\"1\"/>",
            axis_y + 5.0
        );
        let _ = writeln!(
            svg,
            "  <text x=\"{tx:.2}\" y=\"{:.1}\" fill=\"#cbd5e1\" font-family=\"monospace\" font-size=\"10\" text-anchor=\"middle\">{p:.2}</text>",
            axis_y + 17.0
        );
    }
    let _ = writeln!(
        svg,
        "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"11\" text-anchor=\"middle\">Chemical Shift δ (ppm)</text>",
        pad_l + 0.5 * plot_w,
        h - 8.0
    );
    let _ = writeln!(svg, "</svg>");
    svg
}

// ============================================================================
// Interactive `Stack1dState` & `render_stack1d_panel` (`egui` Desktop + `wasm32`)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
struct HeatmapCacheKey {
    width: usize,
    height: usize,
    view_min_bits: u64,
    view_max_bits: u64,
    floor_bits: u64,
    ceil_bits: u64,
    sort_by_cov: bool,
    trace_sig: u64,
}

/// Reversible snapshot of a 1D trace, its picked peaks, and its ROI integral regions (`UI-C2`).
#[derive(Clone, Debug)]
pub struct Stack1dUndoSnapshot {
    pub label: String,
    pub trace_idx: usize,
    pub trace: Trace1d,
    pub picked_peaks: Vec<Peak1dEntry>,
    pub roi_regions: Vec<RoiRegion1d>,
}

/// Self-contained state for the Interactive Multi-Spectrum 1D Comparison, Overlay, Stack,
/// Difference & Kinetics Array Studio (`T14.3`).
#[derive(Clone)]
pub struct Stack1dState {
    pub traces: Vec<Trace1d>,
    pub view_mode: Stack1dViewMode,
    pub covariate_kind: CovariateKind,
    pub ref_trace_idx: usize,

    // Viewport & zoom/gain controls (inverted NMR axis: high ppm left -> low ppm right)
    pub view_ppm_min: f64,
    pub view_ppm_max: f64,
    pub y_gain: f64,
    pub show_integral_curves: bool,
    pub draw_roi_drag_mode: bool,

    // Tilted / vertical stack controls
    pub stack_vertical_step_px: f64,
    pub stack_tilt_deg: f64,
    pub stack_reverse_order: bool,

    // Difference mode (`S_i - alpha * S_ref`) controls
    pub diff_alpha_mode: DifferenceAlphaMode,
    pub manual_alpha: f64,
    pub diff_ref_ppm_min: f64,
    pub diff_ref_ppm_max: f64,
    pub diff_fit_intercept: bool,
    pub show_scaled_ref_overlay: bool,
    pub hide_ref_in_difference: bool,

    // Pseudo-2D heatmap controls & cached GPU texture
    pub heatmap_floor_frac: f64,
    pub heatmap_ceil_frac: f64,
    pub heatmap_sort_by_covariate: bool,
    heatmap_texture: Option<egui::TextureHandle>,
    heatmap_cache_key: Option<HeatmapCacheKey>,

    // Normalization & regional FFT alignment controls
    pub norm_region_ppm_min: f64,
    pub norm_region_ppm_max: f64,
    pub alignment_scope: AlignmentScope,
    pub alignment_intervals: Vec<AlignmentInterval>,
    pub draft_align_ppm_min: f64,
    pub draft_align_ppm_max: f64,
    pub draft_align_max_shift_ppm: f64,
    pub last_alignment_records: Vec<IntervalShiftRecord>,

    // Multi-trace ROI integration & TSV/SVG export state
    pub roi_regions: Vec<RoiRegion1d>,
    pub roi_ratio_formula: RoiRatioFormula,
    pub draft_roi_label: String,
    pub draft_roi_ppm_min: f64,
    pub draft_roi_ppm_max: f64,
    pub active_roi_drag_start_ppm: Option<f64>,
    pub cursor_ppm: Option<f64>,
    pub last_exported_tsv: Option<String>,
    pub last_exported_svg: Option<String>,
    pub show_tsv_preview: bool,
    pub status_message: String,

    // Interactive 1D Phase, Baseline, Multiplet & Journal Report controls
    pub show_1d_analysis_drawer: bool,
    pub show_native_open_bar: bool,
    pub native_open_path_input: String,
    pub pending_open_native_path: Option<String>,
    pub pending_send_to_metabolomics: bool,
    pub pending_open_reaction_studio: bool,
    cached_reaction_drift_key: u64,
    cached_reaction_drift_alert: Option<crate::reaction_panel::Stack1dDriftAlert>,
    pub phc0_deg: f64,
    pub phc1_deg: f64,
    pub solvent_choice: String,
    pub target_total_protons: f64,
    pub journal_style: PublicationStyle,
    pub detected_multiplets: Vec<MultipletAnalysis>,
    pub detected_multiplet_integrals: Vec<f64>,
    pub formatted_journal_report: String,

    // Spectroscopist 1D Workstation Navigation, Peak Table & Referencing controls
    pub tool_mode: ToolMode1d,
    pub zoom_anchor_ppm: Option<f64>,
    pub active_zoom_drag_start_ppm: Option<f64>,
    active_zoom_drag_start_pos: Option<egui::Pos2>,
    pub zoom_history: Vec<(f64, f64)>,
    pub zoom_redo_stack: Vec<(f64, f64)>,
    pub baseline_y_frac: f32,
    pub selected_inspector_tab: InspectorTab1d,
    pub picked_peaks: Vec<Peak1dEntry>,
    pub selected_peak_idx: Option<usize>,
    pub selected_multiplet_idx: Option<usize>,
    pub picker_min_snr: f64,
    pub estimated_noise_sigma: f64,
    pub show_peak_labels: bool,
    pub peak_label_font_px: f32,
    pub peak_labels_in_hz: bool,
    pub show_j_trees: bool,
    pub show_multiplet_boxes: bool,
    pub show_threshold_bar: bool,
    dragging_threshold_bar: bool,
    pub custom_ref_target_ppm: f64,
    pub phase_pivot_mode: PivotMode1d,
    pub phase_pivot_ppm: f64,
    pub phase_pivot_pick_armed: bool,
    pub baseline_model_choice: BaselineModelChoice1d,
    pub baseline_lambda_log10: f64,
    pub baseline_bernstein_deg: usize,
    pub reprocess_lb_hz: f64,
    pub reprocess_zf_factor: usize,
    pub paper_white_override: Option<bool>,
    pub integral_norm_scale: f64,
    pub custom_integral_norm_input: f64,
    pub active_ref_popover: Option<RefPeakPopoverState>,
    pub active_integral_popover: Option<usize>,
    pub active_multiplet_drag_start_ppm: Option<f64>,
    pub dragging_peak_idx: Option<usize>,
    /// Per-signal (multiplet) label drag offsets in screen pixels (wide-sweep center labels, `U1`).
    pub multiplet_label_offsets: std::collections::BTreeMap<usize, egui::Vec2>,
    /// Active fitted-signal index whose wide-sweep multiplet label is currently being dragged.
    pub dragging_multiplet_label_idx: Option<usize>,
    dragging_multiplet_label_start_pos: Option<egui::Pos2>,
    dragging_multiplet_label_start_offset: egui::Vec2,
    pub context_menu_ppm: Option<f64>,
    pub pending_water_suppress_1d: bool,
    /// Multi-level ID-keyed water-suppression snapshot stack (`v0150:P1-6`).
    pub water_undo: KeyedSnapshotStack<Spectrum1D>,
    /// Pre-mutation undo snapshots queued for `main.rs` unified `UndoJournal` (`UI-C2`).
    pub pending_undo: Vec<Stack1dUndoSnapshot>,
    /// Standalone redo stack used when `render_small_molecule_3zone_workbench` runs without a host journal.
    standalone_redo: Vec<Stack1dUndoSnapshot>,
    /// Host workbench undo coordination flags (set by `NmrWorkbenchApp::draw_small_molecule_view`).
    pub host_manages_undo: bool,
    pub host_can_undo: bool,
    pub host_can_redo: bool,
    pub pending_edit_undo: bool,
    pub pending_edit_redo: bool,
    /// Label rects (peak + integral) placed during the last rendered frame (`UI-B4`).
    pub last_label_rects: Vec<egui::Rect>,
    /// Integral value text rects placed below baseline during the last frame (`U10r`).
    pub last_integral_label_rects: Vec<egui::Rect>,
    /// Discretized spectrum + stem ink obstacle rects from the last rendered frame (`U10r`).
    pub last_spectrum_ink_rects: Vec<egui::Rect>,
    /// Discretized downward predicted-mirror curve rects from the last rendered frame (`U10r`).
    pub last_predicted_mirror_rects: Vec<egui::Rect>,
    /// Segment AABB obstacles along rendered 1D integral S-curves (`U10r`).
    pub last_integral_curve_rects: Vec<egui::Rect>,
    /// Bounding rectangle of the committed `"Lasso lo..hi"` canvas caption (`U10r`).
    pub last_lasso_caption_rect: Option<egui::Rect>,
    /// Last rendered Zone 2 `"2D Structure & Cross-Links"` card and drawn molecule bounding rects (`U16`).
    pub last_structure_card_rect: Option<egui::Rect>,
    pub last_structure_bbox_rect: Option<egui::Rect>,
    /// Last rendered Zone 2 HSQC mini-plot inner plot rect, marker rects, and rendered 13C ticks (`U18`).
    pub last_hsqc_plot_rect: Option<egui::Rect>,
    pub last_hsqc_marker_rects: Vec<egui::Rect>,
    pub last_hsqc_c13_ticks: Vec<f64>,
    /// Strict inner 1D plot canvas rectangle from the most recent frame (`UI-B6`).
    pub last_plot_rect: Option<egui::Rect>,
    /// Compact "Go to ppm" input buffer in the cursor readout bar (`UI-C11`).
    pub goto_ppm_input: String,
    last_peak_pick_click: Option<(f64, egui::Pos2, Stack1dUndoSnapshot)>,
    pub show_params_card: bool,
    pub show_journal_card: bool,

    // Predict 1H / 13C popover, amber/mirror predicted overlay, 1-click export & VnmrJ rail state
    /// Optional SMILES string typed into the 1D `Predict 1H / 13C` quick popover (empty = pull active Octet molecule).
    pub predict_smiles_input: String,
    /// Optional explicit solvent override for 1D overlay prediction (`None` = follow active spectrum / `solvent_choice`,
    /// `Some("")` = Unreported, `Some("DMSO-d6")` = explicit solvent).
    pub prediction_solvent_override: Option<String>,
    /// Optional active Octet molecule SMILES hint supplied by the host workbench.
    pub active_octet_smiles_hint: Option<String>,
    /// Queued prediction request `(smiles_or_empty_for_octet, is_13c)` consumed by the host workbench.
    pub pending_predict_1d_request: Option<(String, bool)>,
    /// Set by UI controls or visible rule-based overlays to request lazy web ML/HOSE models.
    pub pending_model_load_request: bool,
    /// Set when the user clicks the clickable `"Rule-based (approx.)"` badge to retry after dismiss.
    pub pending_model_retry_request: bool,
    /// Source of the currently displayed predicted overlay (`true` = rule-based fallback).
    /// Bound to the displayed trace itself so badge colour/text never drifts with global state.
    pub predicted_overlay_is_rule_based: bool,
    /// `true` while the lazy small-molecule model download is actively in flight (synced by host).
    pub model_download_in_flight: bool,
    /// Last prediction source `(smiles_or_empty_for_octet, is_13c)` used for overlay refresh on solvent change.
    pub last_predicted_overlay_source: Option<(String, bool)>,
    /// Full parameters `(smiles_or_empty, is_13c, proton_mhz, solvent)` of the attached predicted overlay.
    pub last_predicted_overlay_params: Option<(String, bool, f64, Option<String>)>,
    /// Optional predicted `1H` or `13C` [`Spectrum1D`] rendered as an amber/mirror overlay on the same ppm scale.
    pub predicted_overlay_spectrum: Option<Spectrum1D>,
    /// Human-readable label shown for [`Self::predicted_overlay_spectrum`].
    pub predicted_overlay_label: String,
    /// Toggle showing [`Self::predicted_overlay_spectrum`] on the 1D canvas and SVG export.
    pub show_predicted_overlay: bool,
    /// Render the predicted overlay inverted below the baseline (`true` = mirror plot, `false` = upright overlay).
    pub predicted_overlay_mirror: bool,
    /// Most recent ACS journal report string copied via the 1-Click Export bar.
    pub last_copied_acs_report: Option<String>,
    /// Bounding rectangle of the left VnmrJ vertical mouse-mode rail from the most recent frame.
    pub last_rail_rect: Option<egui::Rect>,
    /// Per-mode icon slot rectangles on the 1D left VnmrJ vertical rail from the most recent frame.
    pub last_tool_rail_rects: Vec<(ToolMode1d, egui::Rect)>,

    // ---- Spec 24 T30.3 / T30.6: Unified 3-Zone Small-Molecule QM & Region Lasso State ----
    /// Show the measured 1D spectrum polyline on Zone 1 canvas (`true` by default).
    pub show_measured_trace: bool,
    /// Show the QM / multiplet fitted model trace overlay (`true` by default when populated).
    pub show_fitted_trace: bool,
    /// Show the aligned `fitted - observed` difference residual curve (`true` by default when populated).
    pub show_residual_trace: bool,
    /// Descending ppm axis matching `fitted_trace_intensities` & `residual_trace_intensities`.
    pub fitted_trace_ppm: Vec<f64>,
    /// Model / QM fitted trace samples aligned to `fitted_trace_ppm`.
    pub fitted_trace_intensities: Vec<f64>,
    /// Signed difference residual `fitted[i] - observed[i]` aligned to `fitted_trace_ppm`.
    pub residual_trace_intensities: Vec<f64>,
    /// True when `fitted_trace_*` and `residual_trace_intensities` were computed for a `13C` trace.
    pub fitted_trace_is_13c: bool,
    /// Global RMS residual across fitted windows (`None` when no fit trace active).
    pub global_fit_rms_residual: Option<f64>,
    /// Global coefficient of determination $R^2$ for the fitted overlay.
    pub global_fit_r_squared: Option<f64>,
    /// Enable the unified 3-zone small-molecule inspector & 6-tab drawer view.
    pub small_mol_3zone_mode: bool,
    /// Show/hide the Zone 2 right inspector inside unified 3-zone mode.
    pub show_right_small_mol_inspector: bool,
    /// Fitted signal records displayed in Zone 2 detail card and Zone 3 Signals tab.
    pub fitted_signals: Vec<FittedSignalRecord>,
    /// Trace `id` that currently owns `fitted_signals` (`None` if unowned or empty).
    pub fitted_signals_trace_id: Option<String>,
    /// Canonical SMILES of the structure for which `fitted_signals` were built/refined (`S1`).
    pub fit_structure_smiles: Option<String>,
    /// Order-sensitive atom+bond topology hash matching exact atom indices in `fitted_signals` (`S2`).
    pub fit_structure_sig: Option<u64>,
    /// Monotonic counter for allocating collision-free `user_1d_<n>` trace IDs.
    pub next_user_trace_id: u64,
    /// Active signal selected across Zone 1, Zone 2, and Zone 3.
    pub selected_signal_idx: Option<usize>,
    /// Per-window residual diagnostic rows for the Zone 3 Residuals tab.
    pub residual_windows: Vec<ResidualWindowSummary>,
    /// Unified 1D residual audit shared across Workbench diagnostics and Dossier export (`F11`).
    pub last_residual_audit: Option<ResidualAudit1D>,
    /// Linked assignment evidence graph (observations <-> resonances <-> molecular targets).
    pub evidence_graph: Option<EvidenceGraph>,
    /// Synchronized 2D cross-peaks (HSQC / HMBC) linked to atoms and 1D signals.
    pub cross_peaks_2d: Vec<CrossPeak2dLink>,
    /// Heavy atom indices currently highlighted across 2D structure, 1D peaks, and 2D cross-peaks.
    pub highlighted_atom_indices: Vec<usize>,
    /// Currently hovered 2D cross-peak index in `cross_peaks_2d`.
    pub hovered_cross_peak_idx: Option<usize>,
    /// Currently selected 2D cross-peak index in `cross_peaks_2d`.
    pub selected_cross_peak_idx: Option<usize>,
    /// Expected proton count derived from the sketched molecule's formula.
    pub expected_formula_protons: Option<usize>,
    /// Last `ChemDrawPanel::prediction_revision` synchronized into this workbench state.
    pub last_synced_octet_revision: u64,
    /// Fingerprint of the last `ChemDrawPanel::auto_assign_result` synced into `evidence_graph`
    /// so external / MCP `EvidenceGraph` updates are not overwritten on subsequent frames.
    last_synced_octet_assign_sig: Option<u64>,
    /// Probe signed coupling flips ($J_k \to -J_k$) during 1-click QM Refine.
    pub qm_custom_try_sign_flips: bool,
    /// Allow Lorentzian/Gaussian mixing parameter fit during 1-click QM Refine.
    pub qm_custom_fit_gaussian: bool,
    /// Active 1D horizontal lasso drag anchor in ppm.
    pub active_lasso_drag_start_ppm: Option<f64>,
    /// Active 1D horizontal lasso live pointer position in ppm.
    pub active_lasso_drag_current_ppm: Option<f64>,
    /// Active 2D box lasso anchor `[f2_ppm, f1_ppm]` inside Zone 2 HSQC mini-canvas.
    pub active_2d_lasso_drag_start: Option<[f64; 2]>,
    /// Active 2D box lasso live cursor `[f2_ppm, f1_ppm]`.
    pub active_2d_lasso_drag_current: Option<[f64; 2]>,
    /// Latest committed 1D or 2D region selection (`T30.6`).
    pub active_region_selection: Option<UiRegionSelection>,
    /// Last markdown context copied by 1-click "Copy Selection Context".
    pub last_copied_selection_context: Option<String>,
    /// Synchronized homonuclear 1H coupling topology extracted from the active 2D structure (`B5`).
    pub structure_h_topology: Option<StructureHTopology>,
    /// Cached molecular graph (`Molecule`) synchronized from `ChemDrawPanel` for whole-molecule
    /// symmetry-constrained QM fitting (`fit_whole_molecule_1d`).
    pub active_structure_molecule: Option<Molecule>,
    /// Cached hit rectangles from the most recent rendered peak-flag layout (`placed_peaks`),
    /// `(peak_idx, matched_multiplet_sig_idx, label_hit_rect, delete_btn_rect)`,
    /// ensuring click/drag hit testing matches exact drawn positions after obstacle avoidance.
    last_peak_flag_hits: Vec<(usize, Option<usize>, egui::Rect, Option<egui::Rect>)>,
    last_peak_flag_key: Option<PeakFlagLayoutKey>,
    /// Recently refined `(signal_idx, event_time_s)` for brief highlight flash feedback (`U4`).
    pub recently_refined_signal: Option<(usize, f64)>,
    /// Active dossier export notification banner `(message, is_error, expiry_time_s)` (`U4`).
    pub export_toast: Option<(String, bool, f64)>,
    /// Bottom Zone 3 drawer visibility and remembered height in pixels (`U7`).
    pub bottom_drawer_open: bool,
    pub bottom_drawer_height: f32,
    /// Queued assignment dossier HTML export triggered from the 3-zone Small-Molecule Workbench.
    pub pending_export_dossier_html: bool,
    /// Queued assignment dossier PDF export triggered from the 3-zone Small-Molecule Workbench.
    pub pending_export_dossier_pdf: bool,
    /// Queued view switch to `SmallMoleculeView::Sketcher` triggered by clicking `"1. Draw"` (`U14`).
    pub pending_switch_to_sketcher: bool,
    /// Last assignment dossier HTML rendered from the Small-Molecule Workbench.
    pub last_exported_dossier_html: Option<String>,
    /// Byte length of the last `%PDF-1.4` assignment dossier rendered from the Small-Molecule Workbench.
    pub last_exported_dossier_pdf_bytes: usize,
}

impl std::fmt::Debug for Stack1dState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stack1dState")
            .field("n_traces", &self.traces.len())
            .field("view_mode", &self.view_mode)
            .field("view_ppm_min", &self.view_ppm_min)
            .field("view_ppm_max", &self.view_ppm_max)
            .field("n_rois", &self.roi_regions.len())
            .field("n_peaks", &self.picked_peaks.len())
            .field(
                "has_region_selection",
                &self.active_region_selection.is_some(),
            )
            .finish()
    }
}

impl Default for Stack1dState {
    fn default() -> Self {
        Self {
            traces: Vec::new(),
            view_mode: Stack1dViewMode::SuperimposedOverlay,
            covariate_kind: CovariateKind::TimeMinutes,
            ref_trace_idx: 0,
            view_ppm_min: 0.0,
            view_ppm_max: 10.0,
            y_gain: 1.0,
            show_integral_curves: true,
            draw_roi_drag_mode: false,
            stack_vertical_step_px: 26.0,
            stack_tilt_deg: 18.0,
            stack_reverse_order: false,
            diff_alpha_mode: DifferenceAlphaMode::LeastSquaresRegion {
                ppm_min: 1.05,
                ppm_max: 1.35,
                fit_intercept: false,
            },
            manual_alpha: 1.0,
            diff_ref_ppm_min: 1.05,
            diff_ref_ppm_max: 1.35,
            diff_fit_intercept: false,
            show_scaled_ref_overlay: false,
            hide_ref_in_difference: true,
            heatmap_floor_frac: 0.015,
            heatmap_ceil_frac: 0.65,
            heatmap_sort_by_covariate: false,
            heatmap_texture: None,
            heatmap_cache_key: None,
            norm_region_ppm_min: 1.05,
            norm_region_ppm_max: 1.35,
            alignment_scope: AlignmentScope::LocalIntervals,
            alignment_intervals: vec![
                AlignmentInterval::new(7.10, 7.80, 0.06),
                AlignmentInterval::new(3.55, 4.35, 0.06),
            ],
            draft_align_ppm_min: 7.10,
            draft_align_ppm_max: 7.80,
            draft_align_max_shift_ppm: 0.05,
            last_alignment_records: Vec::new(),
            roi_regions: Vec::new(),
            roi_ratio_formula: RoiRatioFormula::AutoReactionOrDecay,
            draft_roi_label: "Region".to_string(),
            draft_roi_ppm_min: 7.12,
            draft_roi_ppm_max: 7.32,
            active_roi_drag_start_ppm: None,
            cursor_ppm: None,
            last_exported_tsv: None,
            last_exported_svg: None,
            show_tsv_preview: false,
            status_message: String::new(),
            show_1d_analysis_drawer: false,
            show_native_open_bar: false,
            native_open_path_input: String::new(),
            pending_open_native_path: None,
            pending_send_to_metabolomics: false,
            pending_open_reaction_studio: false,
            cached_reaction_drift_key: 0,
            cached_reaction_drift_alert: None,
            phc0_deg: 0.0,
            phc1_deg: 0.0,
            solvent_choice: String::new(),
            target_total_protons: 0.0,
            journal_style: PublicationStyle::Acs,
            detected_multiplets: Vec::new(),
            detected_multiplet_integrals: Vec::new(),
            formatted_journal_report: String::new(),
            tool_mode: ToolMode1d::Zoom,
            zoom_anchor_ppm: None,
            active_zoom_drag_start_ppm: None,
            active_zoom_drag_start_pos: None,
            zoom_history: Vec::new(),
            zoom_redo_stack: Vec::new(),
            baseline_y_frac: 0.82,
            selected_inspector_tab: InspectorTab1d::Peaks,
            picked_peaks: Vec::new(),
            selected_peak_idx: None,
            selected_multiplet_idx: None,
            picker_min_snr: 6.0,
            estimated_noise_sigma: 1e-6,
            show_peak_labels: true,
            peak_label_font_px: TYPE_CAPTION_PX,
            peak_labels_in_hz: false,
            show_j_trees: true,
            show_multiplet_boxes: false,
            show_threshold_bar: false,
            dragging_threshold_bar: false,
            custom_ref_target_ppm: 0.0,
            phase_pivot_mode: PivotMode1d::MaxPeak,
            phase_pivot_ppm: 7.26,
            phase_pivot_pick_armed: false,
            baseline_model_choice: BaselineModelChoice1d::Whittaker,
            baseline_lambda_log10: 6.0,
            baseline_bernstein_deg: 6,
            reprocess_lb_hz: 0.3,
            reprocess_zf_factor: 2,
            paper_white_override: None,
            integral_norm_scale: 0.0,
            custom_integral_norm_input: 1.0,
            active_ref_popover: None,
            active_integral_popover: None,
            active_multiplet_drag_start_ppm: None,
            dragging_peak_idx: None,
            multiplet_label_offsets: std::collections::BTreeMap::new(),
            dragging_multiplet_label_idx: None,
            dragging_multiplet_label_start_pos: None,
            dragging_multiplet_label_start_offset: egui::Vec2::ZERO,
            context_menu_ppm: None,
            pending_water_suppress_1d: false,
            water_undo: KeyedSnapshotStack::default(),
            pending_undo: Vec::new(),
            standalone_redo: Vec::new(),
            host_manages_undo: false,
            host_can_undo: false,
            host_can_redo: false,
            pending_edit_undo: false,
            pending_edit_redo: false,
            last_label_rects: Vec::new(),
            last_integral_label_rects: Vec::new(),
            last_spectrum_ink_rects: Vec::new(),
            last_predicted_mirror_rects: Vec::new(),
            last_integral_curve_rects: Vec::new(),
            last_lasso_caption_rect: None,
            last_structure_card_rect: None,
            last_structure_bbox_rect: None,
            last_hsqc_plot_rect: None,
            last_hsqc_marker_rects: Vec::new(),
            last_hsqc_c13_ticks: Vec::new(),
            last_plot_rect: None,
            goto_ppm_input: String::new(),
            last_peak_pick_click: None,
            show_params_card: false,
            show_journal_card: false,
            predict_smiles_input: String::new(),
            prediction_solvent_override: None,
            active_octet_smiles_hint: None,
            pending_predict_1d_request: None,
            pending_model_load_request: false,
            pending_model_retry_request: false,
            predicted_overlay_is_rule_based: false,
            model_download_in_flight: false,
            last_predicted_overlay_source: None,
            last_predicted_overlay_params: None,
            predicted_overlay_spectrum: None,
            predicted_overlay_label: "Predicted 1H".to_string(),
            show_predicted_overlay: false,
            predicted_overlay_mirror: true,
            last_copied_acs_report: None,
            last_rail_rect: None,
            last_tool_rail_rects: Vec::new(),
            show_measured_trace: true,
            show_fitted_trace: true,
            show_residual_trace: true,
            fitted_trace_ppm: Vec::new(),
            fitted_trace_intensities: Vec::new(),
            residual_trace_intensities: Vec::new(),
            fitted_trace_is_13c: false,
            global_fit_rms_residual: None,
            global_fit_r_squared: None,
            small_mol_3zone_mode: false,
            show_right_small_mol_inspector: true,
            fitted_signals: Vec::new(),
            fitted_signals_trace_id: None,
            fit_structure_smiles: None,
            fit_structure_sig: None,
            next_user_trace_id: 0,
            selected_signal_idx: None,
            residual_windows: Vec::new(),
            last_residual_audit: None,
            evidence_graph: None,
            cross_peaks_2d: Vec::new(),
            highlighted_atom_indices: Vec::new(),
            hovered_cross_peak_idx: None,
            selected_cross_peak_idx: None,
            expected_formula_protons: None,
            last_synced_octet_revision: 0,
            last_synced_octet_assign_sig: None,
            qm_custom_try_sign_flips: true,
            qm_custom_fit_gaussian: true,
            active_lasso_drag_start_ppm: None,
            active_lasso_drag_current_ppm: None,
            active_2d_lasso_drag_start: None,
            active_2d_lasso_drag_current: None,
            active_region_selection: None,
            last_copied_selection_context: None,
            structure_h_topology: None,
            active_structure_molecule: None,
            last_peak_flag_hits: Vec::new(),
            last_peak_flag_key: None,
            recently_refined_signal: None,
            export_toast: None,
            bottom_drawer_open: true,
            bottom_drawer_height: 228.0,
            pending_export_dossier_html: false,
            pending_export_dossier_pdf: false,
            pending_switch_to_sketcher: false,
            last_exported_dossier_html: None,
            last_exported_dossier_pdf_bytes: 0,
        }
    }
}

impl Stack1dState {
    /// Active reference spectrometer observe frequency in MHz (`None` when unannotated / unknown).
    pub fn active_measured_obs_mhz(&self) -> Option<f64> {
        if self.traces.is_empty() {
            return None;
        }
        let idx = self.safe_ref_trace_idx();
        self.traces
            .get(idx)
            .and_then(|t| t.raw_spec.as_ref())
            .map(|att| att.0.axis.obs_mhz)
            .filter(|f| f.is_finite() && *f > 0.0)
    }

    /// Active reference spectrometer observe frequency in MHz (fallback `500.0 MHz` for Hz-axis display).
    pub fn active_obs_mhz(&self) -> f64 {
        self.active_measured_obs_mhz().unwrap_or(500.0)
    }

    /// Active reference nucleus (`1H` fallback when unannotated).
    pub fn active_nucleus(&self) -> Nucleus1D {
        if self.traces.is_empty() {
            return Nucleus1D::H1;
        }
        let idx = self.safe_ref_trace_idx();
        self.traces
            .get(idx)
            .and_then(|t| t.raw_spec.as_ref())
            .map(|att| att.0.experiment.nucleus())
            .unwrap_or(Nucleus1D::H1)
    }

    /// Return the `id` of the currently active reference 1D trace, if any.
    pub fn active_trace_id(&self) -> Option<&str> {
        self.traces.get(self.ref_trace_idx).map(|t| t.id.as_str())
    }

    /// True when `fitted_signals` are owned by a trace other than the currently active trace
    /// (or when signals have an owner trace ID while no active trace is selected).
    pub fn active_trace_does_not_own_signals(&self) -> bool {
        match (
            self.fitted_signals_trace_id.as_deref(),
            self.active_trace_id(),
        ) {
            (Some(owner), Some(active)) => owner != active,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// Return the display label of the trace matching `fitted_signals_trace_id`, if present.
    pub fn signal_owner_trace_label(&self) -> Option<&str> {
        let owner_id = self.fitted_signals_trace_id.as_deref()?;
        self.traces
            .iter()
            .find(|t| t.id == owner_id)
            .map(|t| t.label.as_str())
    }

    /// Return the index of the trace matching `fitted_signals_trace_id`, if present.
    pub fn signal_owner_trace_idx(&self) -> Option<usize> {
        let owner_id = self.fitted_signals_trace_id.as_deref()?;
        self.traces.iter().position(|t| t.id == owner_id)
    }

    /// Allocate a collision-free `user_1d_<n>` trace ID not present in `traces`
    /// or `fitted_signals_trace_id`.
    pub fn allocate_unique_user_trace_id(&mut self) -> String {
        loop {
            let cand = format!("user_1d_{}", self.next_user_trace_id);
            self.next_user_trace_id = self.next_user_trace_id.wrapping_add(1);
            if !self.traces.iter().any(|t| t.id == cand)
                && self.fitted_signals_trace_id.as_deref() != Some(cand.as_str())
            {
                return cand;
            }
        }
    }

    /// Return the preferred `1H` trace index: the `1H` trace owning `fitted_signals` if present,
    /// otherwise the first `1H` trace.
    pub fn preferred_1h_trace_idx(&self) -> Option<usize> {
        if let Some(ref owner_id) = self.fitted_signals_trace_id {
            if let Some(idx) = self
                .traces
                .iter()
                .position(|t| t.id == *owner_id && crate::workbook::trace_1d_nucleus(t) == "1H")
            {
                return Some(idx);
            }
        }
        self.traces
            .iter()
            .position(|t| crate::workbook::trace_1d_nucleus(t) == "1H")
    }

    /// True when the cached global fitted & residual curves correspond to the active trace.
    pub fn fitted_curves_match_active_trace(&self) -> bool {
        if self.fitted_trace_is_13c != self.active_trace_is_13c() {
            return false;
        }
        match (
            self.fitted_signals_trace_id.as_deref(),
            self.active_trace_id(),
        ) {
            (Some(owner), Some(active)) => owner == active,
            (None, _) => true,
            (Some(_), None) => false,
        }
    }

    /// Clear `fitted_signals`, trace ownership, and all derived fit/residual overlays.
    pub fn clear_fitted_signals_and_overlays(&mut self) {
        self.fitted_signals.clear();
        self.fitted_signals_trace_id = None;
        self.fit_structure_smiles = None;
        self.fit_structure_sig = None;
        self.selected_signal_idx = None;
        self.fitted_trace_ppm.clear();
        self.fitted_trace_intensities.clear();
        self.residual_trace_intensities.clear();
        self.fitted_trace_is_13c = false;
        self.residual_windows.clear();
        self.last_residual_audit = None;
        self.global_fit_rms_residual = None;
        self.global_fit_r_squared = None;
    }

    /// True when the active reference trace is a ¹³C spectrum (used to hide ¹H-only fit/residual/multiplet overlays).
    pub fn active_trace_is_13c(&self) -> bool {
        let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) else {
            return false;
        };
        crate::workbook::trace_1d_nucleus(tr) == "13C"
    }

    /// True when an active reference trace is loaded and its nucleus is not `1H`
    /// (e.g. `13C`, `15N`, `19F`, `31P`).
    pub fn active_trace_is_non_1h(&self) -> bool {
        let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) else {
            return false;
        };
        crate::workbook::trace_1d_nucleus(tr) != "1H"
    }

    /// Returns `Some(true)` if the attached predicted overlay is `13C`, `Some(false)` if `1H`,
    /// or `None` when no predicted overlay is attached.
    pub fn predicted_overlay_is_13c(&self) -> Option<bool> {
        let pred_spec = self.predicted_overlay_spectrum.as_ref()?;
        Some(
            matches!(
                pred_spec.experiment,
                Experiment1DKind::Carbon13Decoupled
                    | Experiment1DKind::Dept90
                    | Experiment1DKind::Dept135
            ) || matches!(pred_spec.experiment.nucleus(), Nucleus1D::C13)
                || pred_spec.axis.label.trim().eq_ignore_ascii_case("13C"),
        )
    }

    /// Returns the inferred `1H` spectrometer frequency (MHz) of the attached predicted overlay.
    pub fn predicted_overlay_proton_mhz(&self) -> Option<f64> {
        let pred_spec = self.predicted_overlay_spectrum.as_ref()?;
        let obs = pred_spec.axis.obs_mhz;
        if !obs.is_finite() || obs <= 0.0 {
            return None;
        }
        if self.predicted_overlay_is_13c() == Some(true) {
            Some(obs / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO)
        } else {
            Some(obs)
        }
    }

    /// True when `predicted_overlay_spectrum` is present and matches the active trace nucleus (`1H` vs `13C`).
    pub fn predicted_overlay_matches_active_nucleus(&self) -> bool {
        self.predicted_overlay_is_13c() == Some(self.active_trace_is_13c())
    }

    /// True when the active reference trace is a predicted/synthesized spectrum rather than measured experimental data.
    pub fn active_trace_is_predicted(&self) -> bool {
        let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) else {
            return false;
        };
        tr.is_predicted || tr.label.to_ascii_lowercase().contains("predicted")
    }

    /// Resolve `(ReportNucleus, proton_decoupled, measured_obs_mhz, solvent_opt)` from the active
    /// 1D trace without fabricating unknown frequency or forcing `1H` on heteronuclear traces.
    fn active_report_metadata(&self) -> (ReportNucleus, bool, Option<f64>, Option<String>) {
        let idx = self.safe_ref_trace_idx();
        let trace_opt = self.traces.get(idx);
        if let Some(att) = trace_opt.and_then(|t| t.raw_spec.as_ref()) {
            let (rn, dec) = match &att.0.experiment {
                Experiment1DKind::Proton1D => (ReportNucleus::H1, false),
                Experiment1DKind::Carbon13Decoupled => (ReportNucleus::C13, true),
                Experiment1DKind::Dept90 | Experiment1DKind::Dept135 => (ReportNucleus::C13, false),
                Experiment1DKind::Fluorine19 => (ReportNucleus::F19, false),
                Experiment1DKind::Phosphorus31 => (ReportNucleus::P31, false),
                Experiment1DKind::Custom(nuc1d) => match nuc1d {
                    Nucleus1D::H1 => (ReportNucleus::H1, false),
                    Nucleus1D::C13 => (ReportNucleus::C13, true),
                    Nucleus1D::F19 => (ReportNucleus::F19, false),
                    Nucleus1D::P31 => (ReportNucleus::P31, false),
                    Nucleus1D::N15 => (ReportNucleus::N15, false),
                    Nucleus1D::Other(name) => {
                        let up = name.to_ascii_uppercase();
                        let rn = ReportNucleus::from_ascii_token(name)
                            .or_else(|| ReportNucleus::from_ascii_token(&att.0.axis.label))
                            .or_else(|| {
                                if up.contains("13C") || up.contains("C13") || up.contains("DEPT") {
                                    Some(ReportNucleus::C13)
                                } else if up.contains("19F") || up.contains("F19") {
                                    Some(ReportNucleus::F19)
                                } else if up.contains("31P") || up.contains("P31") {
                                    Some(ReportNucleus::P31)
                                } else if up.contains("15N") || up.contains("N15") {
                                    Some(ReportNucleus::N15)
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(ReportNucleus::H1);
                        let dec =
                            rn == ReportNucleus::C13 && (up.contains("{1H}") || up.contains("DEC"));
                        (rn, dec)
                    }
                },
            };
            let mhz = (att.0.axis.obs_mhz.is_finite() && att.0.axis.obs_mhz > 0.0)
                .then_some(att.0.axis.obs_mhz);
            let solv = att
                .0
                .solvent
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    let s = self.solvent_choice.trim();
                    (!s.is_empty()).then(|| s.to_string())
                });
            return (rn, dec, mhz, solv);
        }

        let (rn, dec) = if let Some(tr) = trace_opt {
            let up = tr.label.to_ascii_uppercase();
            let max_ppm = tr
                .ppm
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if up.contains("13C") || up.contains("C13") || up.contains("DEPT") || max_ppm > 30.0 {
                (ReportNucleus::C13, !up.contains("DEPT"))
            } else if up.contains("19F") || up.contains("F19") {
                (ReportNucleus::F19, false)
            } else if up.contains("31P") || up.contains("P31") {
                (ReportNucleus::P31, false)
            } else if up.contains("15N") || up.contains("N15") {
                (ReportNucleus::N15, false)
            } else {
                (ReportNucleus::H1, false)
            }
        } else {
            (ReportNucleus::H1, false)
        };
        let solv = {
            let s = self.solvent_choice.trim();
            (!s.is_empty()).then(|| s.to_string())
        };
        (rn, dec, None, solv)
    }

    /// Push the current `[view_ppm_min, view_ppm_max]` onto `zoom_history` and zoom horizontally into `[ppm_a, ppm_b]`.
    pub fn push_zoom_window(&mut self, ppm_a: f64, ppm_b: f64) {
        let new_lo = ppm_a.min(ppm_b);
        let new_hi = ppm_a.max(ppm_b);
        if !new_lo.is_finite() || !new_hi.is_finite() || (new_hi - new_lo) < 1e-4 {
            return;
        }
        let cur_lo = self.view_ppm_min.min(self.view_ppm_max);
        let cur_hi = self.view_ppm_min.max(self.view_ppm_max);
        if (cur_lo - new_lo).abs() > 1e-6 || (cur_hi - new_hi).abs() > 1e-6 {
            if self.zoom_history.len() >= 64 {
                self.zoom_history.remove(0);
            }
            self.zoom_history.push((cur_lo, cur_hi));
            self.zoom_redo_stack.clear();
        }
        self.view_ppm_min = new_lo;
        self.view_ppm_max = new_hi;
        self.zoom_anchor_ppm = None;
        self.active_zoom_drag_start_ppm = None;
        self.active_zoom_drag_start_pos = None;
    }

    /// Handle two-click spectroscopist zoom (`Click 1` sets `zoom_anchor_ppm`; `Click 2` zooms into `[p1, p2]`).
    /// Returns `true` when the second click completes a zoom transition.
    pub fn handle_canvas_zoom_click(&mut self, click_ppm: f64) -> bool {
        if !click_ppm.is_finite() {
            return false;
        }
        match self.zoom_anchor_ppm {
            None => {
                self.zoom_anchor_ppm = Some(click_ppm);
                false
            }
            Some(p1) => {
                if (click_ppm - p1).abs() >= 1e-4 {
                    self.push_zoom_window(p1, click_ppm);
                    true
                } else {
                    self.zoom_anchor_ppm = None;
                    false
                }
            }
        }
    }

    /// Cancel an active 1st-click zoom anchor (`Esc` or Right-Click).
    pub fn cancel_zoom_anchor(&mut self) {
        self.zoom_anchor_ppm = None;
        self.active_zoom_drag_start_ppm = None;
        self.active_zoom_drag_start_pos = None;
    }

    /// Pop the previous horizontal chemical-shift window from `zoom_history`.
    pub fn undo_zoom(&mut self) -> bool {
        if let Some((prev_lo, prev_hi)) = self.zoom_history.pop() {
            let cur_lo = self.view_ppm_min.min(self.view_ppm_max);
            let cur_hi = self.view_ppm_min.max(self.view_ppm_max);
            self.zoom_redo_stack.push((cur_lo, cur_hi));
            self.view_ppm_min = prev_lo;
            self.view_ppm_max = prev_hi;
            self.zoom_anchor_ppm = None;
            true
        } else {
            false
        }
    }

    /// Re-apply an undone horizontal chemical-shift window from `zoom_redo_stack`.
    pub fn redo_zoom(&mut self) -> bool {
        if let Some((next_lo, next_hi)) = self.zoom_redo_stack.pop() {
            let cur_lo = self.view_ppm_min.min(self.view_ppm_max);
            let cur_hi = self.view_ppm_min.max(self.view_ppm_max);
            self.zoom_history.push((cur_lo, cur_hi));
            self.view_ppm_min = next_lo;
            self.view_ppm_max = next_hi;
            self.zoom_anchor_ppm = None;
            true
        } else {
            false
        }
    }

    /// Reset horizontal `[view_ppm_min, view_ppm_max]` to full trace bounds while preserving `y_gain`.
    pub fn fit_full_x_only(&mut self) {
        if let Some((lo, hi)) = self.global_ppm_bounds() {
            let pad = 0.015 * (hi - lo).max(0.1);
            self.push_zoom_window(lo - pad, hi + pad);
        }
    }

    /// Auto-scale `y_gain` (`0.001..=100_000.0`) so the tallest visible peak inside `[ppm_a, ppm_b]`
    /// sits cleanly at ~75% of the plot headroom above `baseline_y_frac`.
    pub fn fit_y_to_region(&mut self, ppm_a: f64, ppm_b: f64) {
        if self.traces.is_empty() {
            return;
        }
        let lo = ppm_a.min(ppm_b);
        let hi = ppm_a.max(ppm_b);
        let global_ceil = self.reference_intensity_ceiling();
        let mut local_max = 0.0_f64;
        for tr in self.traces.iter().filter(|t| t.visible) {
            if let Some((i0, i1)) = tr.index_range_for_ppm(lo, hi) {
                if i1 - i0 <= 4096 {
                    for idx in i0..=i1 {
                        let p = tr.effective_ppm(idx);
                        if p >= lo && p <= hi {
                            local_max = local_max.max(tr.effective_intensity(idx).abs());
                        }
                    }
                } else {
                    for &(_, v) in &tr.decimate_for_viewport(lo, hi, 512) {
                        local_max = local_max.max(v.abs());
                    }
                }
            }
        }
        if local_max > 1e-18 {
            let target_frac = (0.75 * (self.baseline_y_frac as f64)).clamp(0.18, 0.72);
            let gain = (target_frac / 0.70) * (global_ceil / local_max);
            self.y_gain = gain.clamp(0.001, 100_000.0);
        }
    }

    /// Auto-scale `y_gain` to fit the tallest peak inside the current `[view_ppm_min, view_ppm_max]`.
    pub fn fit_y_to_visible_window(&mut self) {
        self.fit_y_to_region(self.view_ppm_min, self.view_ppm_max);
    }

    /// Spectroscopist vertical scroll rule: plain vertical wheel scales `y_gain` (`0.001..=100_000×`)
    /// without altering `view_ppm_min..view_ppm_max`; `Shift + Scroll` shifts `baseline_y_frac`.
    pub fn apply_vertical_scroll_gain(&mut self, scroll_y: f32, shift_down: bool) {
        if !scroll_y.is_finite() || scroll_y.abs() <= 1e-5 {
            return;
        }
        if shift_down {
            self.baseline_y_frac = (self.baseline_y_frac - scroll_y * 0.0015).clamp(0.12, 0.94);
        } else {
            let g_factor = (scroll_y as f64 * 0.0045).exp().clamp(0.25, 4.0);
            self.y_gain = (self.y_gain * g_factor).clamp(0.001, 100_000.0);
        }
    }

    /// Zoom horizontally to picked peak `peak_idx` and auto-scale `y_gain` so its apex sits at ~75% height.
    pub fn zoom_to_peak(&mut self, peak_idx: usize) {
        let Some(pk) = self.picked_peaks.get(peak_idx).cloned() else {
            return;
        };
        self.selected_peak_idx = Some(peak_idx);
        self.phase_pivot_ppm = pk.ppm;
        let pad = match self.active_nucleus() {
            Nucleus1D::H1 => 0.12,
            _ => 2.0,
        };
        self.push_zoom_window(pk.ppm - pad, pk.ppm + pad);
        self.fit_y_to_region(pk.ppm - 0.5 * pad, pk.ppm + 0.5 * pad);
    }

    /// Zoom horizontally to detected multiplet `mult_idx` and auto-scale `y_gain` to fit its lines.
    pub fn zoom_to_multiplet(&mut self, mult_idx: usize) {
        let Some(m) = self.detected_multiplets.get(mult_idx).cloned() else {
            return;
        };
        self.selected_multiplet_idx = Some(mult_idx);
        let m_lo = m.range_ppm.0.min(m.range_ppm.1);
        let m_hi = m.range_ppm.0.max(m.range_ppm.1);
        let margin = (m_hi - m_lo).max(0.06) * 0.8;
        self.push_zoom_window(m_lo - margin, m_hi + margin);
        self.fit_y_to_region(m_lo - 0.02, m_hi + 0.02);
    }

    /// Normalize multiplet `mult_idx` to `target_protons` (e.g. `1.0`, `2.0`, `3.0` H), rescaling
    /// all multiplet integrals and regenerating the journal characterization report.
    pub fn normalize_multiplet_integral_to(&mut self, mult_idx: usize, target_protons: f64) {
        if target_protons <= 0.0 || mult_idx >= self.detected_multiplet_integrals.len() {
            return;
        }
        let cur = self.detected_multiplet_integrals[mult_idx];
        if cur <= 1e-12 {
            return;
        }
        self.push_undo_snapshot("Normalize 1D multiplet integral");
        let factor = target_protons / cur;
        let mut sum_h = 0.0_f64;
        for (an, integ) in self
            .detected_multiplets
            .iter_mut()
            .zip(self.detected_multiplet_integrals.iter_mut())
        {
            *integ *= factor;
            sum_h += *integ;
            an.proton_count = Some((*integ).round().max(1.0) as usize);
        }
        self.target_total_protons = sum_h;
        self.reformat_journal_report();
        self.status_message = format!(
            "Normalized multiplet {} ({:.2} ppm) to {:.2} H (total = {:.1} H).",
            multiplet_letter_id(mult_idx),
            self.detected_multiplets[mult_idx].center_ppm,
            target_protons,
            sum_h
        );
    }

    /// Switch the active 1D interactive tool mode cleanly, initializing tool-specific state.
    pub fn select_tool_mode(&mut self, mode: ToolMode1d) {
        self.tool_mode = mode;
        self.draw_roi_drag_mode = mode == ToolMode1d::IntegrateRoi;
        if mode != ToolMode1d::Zoom {
            self.cancel_zoom_anchor();
        }
        if mode != ToolMode1d::Reference {
            self.active_ref_popover = None;
        }
        if mode != ToolMode1d::RegionLasso {
            self.active_lasso_drag_start_ppm = None;
            self.active_lasso_drag_current_ppm = None;
        }
        if mode == ToolMode1d::Phase {
            self.phase_pivot_mode = PivotMode1d::AtPpm;
            // Default pivot to tallest picked peak when entering Phase mode if current pivot is out of bounds
            if let Some((lo, hi)) = self.global_ppm_bounds() {
                if self.phase_pivot_ppm < lo || self.phase_pivot_ppm > hi {
                    if let Some(tallest) = self
                        .picked_peaks
                        .iter()
                        .max_by(|a, b| a.height.abs().total_cmp(&b.height.abs()))
                    {
                        self.phase_pivot_ppm = tallest.ppm;
                    } else {
                        self.phase_pivot_ppm = 0.5 * (lo + hi);
                    }
                }
            }
        }
        if mode == ToolMode1d::Multiplet {
            self.show_multiplet_boxes = true;
        }
        if mode == ToolMode1d::PeakPick {
            self.show_threshold_bar = true;
            self.show_peak_labels = true;
        }
    }

    /// Dispatch a single-letter 1D tool key (`h`/`p`/`r`/`i`/`m`/`k`/`l`, case-insensitive) from
    /// `ChordDispatcher` when no two-letter chord is pending (`UI-C1`). Returns `false` if no
    /// traces are loaded or `key` does not map to a 1D tool.
    pub fn apply_single_key_tool(&mut self, key: char) -> bool {
        if self.traces.is_empty() {
            return false;
        }
        let mode = match key.to_ascii_lowercase() {
            'h' => ToolMode1d::Pan,
            'p' => ToolMode1d::Phase,
            'r' => ToolMode1d::Reference,
            'i' => ToolMode1d::IntegrateRoi,
            'm' => ToolMode1d::Multiplet,
            'k' => ToolMode1d::PeakPick,
            'l' => ToolMode1d::RegionLasso,
            _ => return false,
        };
        self.select_tool_mode(mode);
        true
    }

    /// Capture a reversible snapshot of the active 1D trace, picked peaks, and ROI regions (`UI-C2`).
    pub fn capture_undo_snapshot(&self, label: &str) -> Option<Stack1dUndoSnapshot> {
        if self.traces.is_empty() {
            return None;
        }
        let idx = self.safe_ref_trace_idx();
        Some(Stack1dUndoSnapshot {
            label: label.to_string(),
            trace_idx: idx,
            trace: self.traces[idx].clone(),
            picked_peaks: self.picked_peaks.clone(),
            roi_regions: self.roi_regions.clone(),
        })
    }

    /// Restore `snap` onto `self` and return the pre-restore state for redo (`UI-C2`).
    pub fn restore_undo_snapshot(
        &mut self,
        snap: Stack1dUndoSnapshot,
    ) -> Option<Stack1dUndoSnapshot> {
        if snap.trace_idx >= self.traces.len() {
            return None;
        }
        self.ref_trace_idx = snap.trace_idx;
        let redo = self.capture_undo_snapshot(&snap.label)?;
        self.traces[snap.trace_idx] = snap.trace;
        self.picked_peaks = snap.picked_peaks;
        self.roi_regions = snap.roi_regions;
        self.dragging_peak_idx = None;
        if self
            .selected_peak_idx
            .is_some_and(|s| s >= self.picked_peaks.len())
        {
            self.selected_peak_idx = None;
        }
        if let Some(sel) = self.selected_peak_idx {
            self.custom_ref_target_ppm = self.picked_peaks[sel].ppm;
        } else {
            self.custom_ref_target_ppm = self.picked_peaks.first().map(|p| p.ppm).unwrap_or(0.0);
        }
        self.active_integral_popover = None;
        self.phc0_deg = 0.0;
        self.phc1_deg = 0.0;
        Some(redo)
    }

    /// Drain all queued pre-mutation snapshots accumulated inside the 1D panel (`UI-C2`).
    pub fn drain_pending_undo(&mut self) -> Vec<Stack1dUndoSnapshot> {
        std::mem::take(&mut self.pending_undo)
    }

    fn push_undo_snapshot(&mut self, label: &str) {
        if let Some(snap) = self.capture_undo_snapshot(label) {
            self.pending_undo.push(snap);
            self.standalone_redo.clear();
        }
    }

    /// Recentre the visible chemical-shift window around `center_ppm` while keeping the current span (`UI-C11`).
    pub fn recenter_to_ppm(&mut self, center_ppm: f64) {
        if !center_ppm.is_finite() {
            return;
        }
        let cur_lo = self.view_ppm_min.min(self.view_ppm_max);
        let cur_hi = self.view_ppm_min.max(self.view_ppm_max);
        let half = 0.5 * (cur_hi - cur_lo).max(0.01);
        self.push_zoom_window(center_ppm - half, center_ppm + half);
        self.cursor_ppm = Some(center_ppm);
    }

    /// Apply real-time mouse-drag phase increments (`delta_ph0_deg`, `delta_ph1_deg`) around `phase_pivot_ppm`.
    pub fn apply_drag_phase_delta(&mut self, delta_ph0_deg: f64, delta_ph1_deg: f64) {
        if !delta_ph0_deg.is_finite() || !delta_ph1_deg.is_finite() {
            return;
        }
        let wrap = |mut a: f64| -> f64 {
            while a > 180.0 {
                a -= 360.0;
            }
            while a < -180.0 {
                a += 360.0;
            }
            a
        };
        self.phc0_deg = wrap(self.phc0_deg + delta_ph0_deg);
        self.phc1_deg = wrap(self.phc1_deg + delta_ph1_deg);
        self.apply_live_phase_to_active_trace();
    }

    /// Find the dominant picked peak within `tol_ppm` of `query_ppm` (or local apex fallback).
    pub fn nearest_peak_or_apex_ppm(&self, query_ppm: f64, tol_ppm: f64) -> f64 {
        if let Some(pk) = self
            .picked_peaks
            .iter()
            .filter(|p| (p.ppm - query_ppm).abs() <= tol_ppm.abs())
            .max_by(|a, b| {
                let sa = a.height.abs() / ((a.ppm - query_ppm).abs() + 0.004);
                let sb = b.height.abs() / ((b.ppm - query_ppm).abs() + 0.004);
                sa.total_cmp(&sb)
            })
        {
            return pk.ppm;
        }
        if let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) {
            if let Some((i0, i1)) = tr.index_range_for_ppm(query_ppm - tol_ppm, query_ppm + tol_ppm)
            {
                let mut best_i = i0;
                let mut best_v = f64::NEG_INFINITY;
                for idx in i0..=i1 {
                    let v = tr.effective_intensity(idx);
                    if v > best_v {
                        best_v = v;
                        best_i = idx;
                    }
                }
                return tr.effective_ppm(best_i);
            }
        }
        query_ppm
    }

    /// Find the local 1D trace apex within `[query_ppm - tol_ppm, query_ppm + tol_ppm]` directly from
    /// the active spectrum intensities (with 3-point parabolic sub-bin refinement), ignoring `picked_peaks`.
    pub fn local_trace_apex_ppm(&self, query_ppm: f64, tol_ppm: f64) -> f64 {
        let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) else {
            return query_ppm;
        };
        let Some((i0, i1)) = tr.index_range_for_ppm(query_ppm - tol_ppm, query_ppm + tol_ppm)
        else {
            return query_ppm;
        };
        let mut best_i = i0;
        let mut best_v = f64::NEG_INFINITY;
        for idx in i0..=i1 {
            let v = tr.effective_intensity(idx);
            if v > best_v {
                best_v = v;
                best_i = idx;
            }
        }
        if best_i > 0 && best_i + 1 < tr.len() {
            let ym = tr.effective_intensity(best_i - 1);
            let yc = best_v;
            let yp = tr.effective_intensity(best_i + 1);
            let denom = ym - 2.0 * yc + yp;
            if denom < -1e-12 {
                let delta = (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5);
                let p_c = tr.effective_ppm(best_i);
                let step = if delta >= 0.0 {
                    tr.effective_ppm(best_i + 1) - p_c
                } else {
                    p_c - tr.effective_ppm(best_i - 1)
                };
                return p_c + delta * step;
            }
        }
        tr.effective_ppm(best_i)
    }

    /// Reference arbitrary observed chemical shift `obs_ppm` to `target_ppm`, shifting active and
    /// unlocked sibling traces, viewport, zoom history, ROI brackets, peaks, and multiplets.
    pub fn reference_peak_at_ppm(&mut self, obs_ppm: f64, target_ppm: f64) {
        if !obs_ppm.is_finite() || !target_ppm.is_finite() {
            return;
        }
        let Some(ref_i) = self.ensure_active_raw_spec() else {
            return;
        };
        self.push_undo_snapshot("Reference 1D spectrum");
        let delta = target_ppm - obs_ppm;
        if let Some(ref mut att) = self.traces[ref_i].raw_spec {
            let _ = att.0.calibrate_reference_peak(obs_ppm, target_ppm);
            let updated = att.0.clone();
            self.traces[ref_i].sync_from_spectrum1d(&updated);
        }
        for (i, tr) in self.traces.iter_mut().enumerate() {
            if i != ref_i && !tr.locked {
                if let Some(ref mut att) = tr.raw_spec {
                    att.0.axis.first_ppm += delta;
                    let updated = att.0.clone();
                    tr.sync_from_spectrum1d(&updated);
                } else {
                    tr.shift_offset_ppm += delta;
                    tr.generation = tr.generation.wrapping_add(1);
                }
            }
        }
        self.view_ppm_min += delta;
        self.view_ppm_max += delta;
        self.phase_pivot_ppm += delta;
        if let Some(ref mut anc) = self.zoom_anchor_ppm {
            *anc += delta;
        }
        for (lo, hi) in &mut self.zoom_history {
            *lo += delta;
            *hi += delta;
        }
        for roi in &mut self.roi_regions {
            roi.ppm_min += delta;
            roi.ppm_max += delta;
        }
        self.active_ref_popover = None;
        self.refresh_active_trace_peaks_and_multiplets();
        self.selected_peak_idx = self
            .picked_peaks
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.ppm - target_ppm)
                    .abs()
                    .total_cmp(&(b.ppm - target_ppm).abs())
            })
            .map(|(k, _)| k);
        self.status_message = format!(
            "Referenced {:.4} -> {:.4} ppm (Δδ = {:+.4} ppm).",
            obs_ppm, target_ppm, delta
        );
    }

    /// Reference picked peak `peak_idx` to `target_ppm`, shifting the active trace (and unlocked sibling
    /// traces), viewport bounds, ROI brackets, picked peaks, and multiplets consistently.
    pub fn reference_selected_peak_to_ppm(&mut self, peak_idx: usize, target_ppm: f64) {
        let Some(obs_ppm) = self.picked_peaks.get(peak_idx).map(|p| p.ppm) else {
            return;
        };
        self.reference_peak_at_ppm(obs_ppm, target_ppm);
    }

    /// Add an integrated ROI bracket over `[ppm_a, ppm_b]` (with slope/chord baseline correction),
    /// initializing `integral_norm_scale` so the first integrated region defaults to `1.00 H`.
    pub fn add_integral_region_drag(&mut self, ppm_a: f64, ppm_b: f64) -> Option<usize> {
        let lo = ppm_a.min(ppm_b);
        let hi = ppm_a.max(ppm_b);
        if !lo.is_finite() || !hi.is_finite() || (hi - lo) < 1e-3 {
            return None;
        }
        self.push_undo_snapshot("Add 1D integral");
        let idx = self.roi_regions.len() + 1;
        let mut reg = RoiRegion1d::new(format!("I{idx}"), lo, hi);
        reg.edge_baseline_correction = true;
        self.roi_regions.push(reg);
        let new_i = self.roi_regions.len() - 1;
        if self.integral_norm_scale <= 0.0 && !self.traces.is_empty() {
            let ref_i = self.safe_ref_trace_idx();
            let area = integrate_trace_region_f64(&self.traces[ref_i], lo, hi, true).abs();
            if area > 1e-12 {
                self.integral_norm_scale = 1.0 / area;
            }
        }
        self.status_message = format!("Integrated region I{idx} [{lo:.3}, {hi:.3}] ppm.");
        Some(new_i)
    }

    /// Normalized integral value for `roi_regions[roi_idx]` on the active reference trace.
    pub fn normalized_roi_integral(&self, roi_idx: usize) -> f64 {
        let Some(roi) = self.roi_regions.get(roi_idx) else {
            return 0.0;
        };
        if self.traces.is_empty() {
            return 0.0;
        }
        let (lo, hi) = roi.ordered_bounds();
        let raw = integrate_trace_region_f64(
            &self.traces[self.safe_ref_trace_idx()],
            lo,
            hi,
            roi.edge_baseline_correction,
        );
        if self.integral_norm_scale > 0.0 {
            raw * self.integral_norm_scale
        } else {
            raw
        }
    }

    /// Calibrate `integral_norm_scale` so `roi_regions[roi_idx]` equals `target_protons` (e.g. `1.0`, `2.0`, `3.0`).
    pub fn normalize_roi_integral_to(&mut self, roi_idx: usize, target_protons: f64) {
        if target_protons <= 0.0 || self.traces.is_empty() {
            return;
        }
        let Some(roi) = self.roi_regions.get(roi_idx) else {
            return;
        };
        let (lo, hi) = roi.ordered_bounds();
        let raw = integrate_trace_region_f64(
            &self.traces[self.safe_ref_trace_idx()],
            lo,
            hi,
            roi.edge_baseline_correction,
        )
        .abs();
        if raw > 1e-12 {
            let roi_lbl = roi.label.clone();
            self.push_undo_snapshot("Normalize 1D integral");
            self.integral_norm_scale = target_protons / raw;
            self.status_message = format!(
                "Normalized integral {roi_lbl} ([{lo:.3}, {hi:.3}] ppm) to {target_protons:.2} H."
            );
        }
    }

    /// Split `roi_regions[roi_idx]` into two adjacent integral brackets at the local valley near its midpoint.
    pub fn split_roi_integral_at_midpoint(&mut self, roi_idx: usize) -> bool {
        let Some(orig) = self.roi_regions.get(roi_idx).cloned() else {
            return false;
        };
        let (lo, hi) = orig.ordered_bounds();
        if (hi - lo) < 0.006 {
            return false;
        }
        self.push_undo_snapshot("Split 1D integral");
        let mut split_ppm = 0.5 * (lo + hi);
        if let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) {
            let inner_lo = lo + 0.25 * (hi - lo);
            let inner_hi = hi - 0.25 * (hi - lo);
            if let Some((i0, i1)) = tr.index_range_for_ppm(inner_lo, inner_hi) {
                let mut min_v = f64::INFINITY;
                for idx in i0..=i1 {
                    let p = tr.effective_ppm(idx);
                    if p >= inner_lo && p <= inner_hi {
                        let v = tr.effective_intensity(idx).abs();
                        if v < min_v {
                            min_v = v;
                            split_ppm = p;
                        }
                    }
                }
            }
        }
        let mut left = RoiRegion1d::new(format!("{}a", orig.label), split_ppm, hi);
        left.edge_baseline_correction = orig.edge_baseline_correction;
        let mut right = RoiRegion1d::new(format!("{}b", orig.label), lo, split_ppm);
        right.edge_baseline_correction = orig.edge_baseline_correction;
        self.roi_regions[roi_idx] = left;
        self.roi_regions.insert(roi_idx + 1, right);
        if let Some(sel) = self.selected_peak_idx {
            self.custom_ref_target_ppm = self.picked_peaks[sel].ppm;
        } else {
            self.custom_ref_target_ppm = self.picked_peaks.first().map(|p| p.ppm).unwrap_or(0.0);
        }
        self.active_integral_popover = None;
        true
    }

    /// Zoom horizontally to `roi_regions[roi_idx]` and auto-scale `y_gain` to ~75% height.
    pub fn zoom_to_roi(&mut self, roi_idx: usize) {
        let Some(roi) = self.roi_regions.get(roi_idx) else {
            return;
        };
        let (lo, hi) = roi.ordered_bounds();
        let margin = (hi - lo).max(0.06) * 0.6;
        self.push_zoom_window(lo - margin, hi + margin);
        self.fit_y_to_region(lo, hi);
    }

    /// Analyze a user-dragged chemical-shift window `[ppm_a, ppm_b]` as a coupled multiplet (`Hoye`
    /// recursive `J`-tree), inserting/updating `detected_multiplets` and reformatting the journal report.
    pub fn analyze_multiplet_in_region(&mut self, ppm_a: f64, ppm_b: f64) -> Option<usize> {
        let lo = ppm_a.min(ppm_b);
        let hi = ppm_a.max(ppm_b);
        if !lo.is_finite() || !hi.is_finite() || (hi - lo) < 1e-3 {
            return None;
        }
        let idx = self.ensure_active_raw_spec()?;
        let ph0 = self.phc0_deg;
        let ph1 = self.phc1_deg;
        let piv = self.current_pivot();
        let att = self.traces[idx].raw_spec.as_ref()?;
        let mut working = att.0.clone();
        if ph0.abs() > 1e-6 || ph1.abs() > 1e-6 {
            apply_phase_1d(&mut working, ph0, ph1, piv);
        }
        let mhz = working.axis.obs_mhz.max(60.0);
        let pcfg = PeakPickConfig1D {
            min_snr: (self.picker_min_snr * 0.5).max(2.0),
            min_rel_height: 0.0002,
            ..PeakPickConfig1D::default()
        };
        let mut sub_peaks: Vec<MultipletSubPeak> = pick_peaks_1d(&working, &pcfg)
            .into_iter()
            .filter(|p| p.ppm >= lo && p.ppm <= hi && p.height > 0.0)
            .map(|p| MultipletSubPeak::new(p.ppm, p.height).with_fwhm_hz(p.est_fwhm_hz.max(0.8)))
            .collect();
        if sub_peaks.is_empty() {
            // Fallback to highest local apex inside `[lo, hi]`
            let apex_ppm = self.nearest_peak_or_apex_ppm(0.5 * (lo + hi), 0.5 * (hi - lo));
            let h = self.traces[idx].sample_at_ppm(apex_ppm).max(1e-9);
            sub_peaks.push(MultipletSubPeak::new(apex_ppm, h).with_fwhm_hz(1.2));
        }
        sub_peaks.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));

        let mut an = analyze_multiplet_peaks(&sub_peaks, mhz, &MultipletConfig::default()).ok()?;
        let area = integrate_trace_region_f64(&self.traces[idx], lo, hi, true).max(0.0);
        let h_val = if self.integral_norm_scale > 0.0 {
            area * self.integral_norm_scale
        } else {
            1.0
        };
        an.proton_count = Some(h_val.round().max(1.0) as usize);

        // Remove any existing multiplet whose range overlaps `[lo, hi]`
        let mut i = 0;
        while i < self.detected_multiplets.len() {
            let (m0, m1) = self.detected_multiplets[i].range_ppm;
            let o_lo = m0.min(m1);
            let o_hi = m0.max(m1);
            if o_hi >= lo && o_lo <= hi {
                self.detected_multiplets.remove(i);
                if i < self.detected_multiplet_integrals.len() {
                    self.detected_multiplet_integrals.remove(i);
                }
            } else {
                i += 1;
            }
        }
        let pos = self
            .detected_multiplets
            .partition_point(|m| m.center_ppm > an.center_ppm);
        let c_ppm = an.center_ppm;
        let cls_str = an.class.as_str().to_string();
        self.detected_multiplets.insert(pos, an);
        self.detected_multiplet_integrals.insert(pos, h_val);
        self.selected_multiplet_idx = Some(pos);
        self.reformat_journal_report();
        self.status_message = format!(
            "Analyzed multiplet {} ({cls_str}) at {c_ppm:.3} ppm.",
            multiplet_letter_id(pos)
        );
        Some(pos)
    }

    /// Manually pick/insert the local resonance apex near `click_ppm` into `picked_peaks`.
    pub fn add_manual_peak_near_ppm(&mut self, click_ppm: f64) -> Option<usize> {
        self.add_manual_peak_at_or_near_ppm(click_ppm, true)
    }

    /// Manually insert a 1D peak either snapped to the local apex within `±0.015 ppm` (`snap_to_apex == true`)
    /// or placed at the exact `click_ppm` cursor coordinate (`snap_to_apex == false`, e.g. `Alt+Click`).
    pub fn add_manual_peak_at_or_near_ppm(
        &mut self,
        click_ppm: f64,
        snap_to_apex: bool,
    ) -> Option<usize> {
        if self.traces.is_empty() || !click_ppm.is_finite() {
            return None;
        }
        let apex_ppm = if snap_to_apex {
            self.local_trace_apex_ppm(click_ppm, 0.02)
        } else {
            click_ppm
        };
        let dup_tol = if snap_to_apex { 0.0018 } else { 0.0004 };
        if let Some(existing) = self
            .picked_peaks
            .iter()
            .position(|p| (p.ppm - apex_ppm).abs() <= dup_tol)
        {
            self.selected_peak_idx = Some(existing);
            self.custom_ref_target_ppm = self.picked_peaks[existing].ppm;
            return Some(existing);
        }
        self.push_undo_snapshot("Add 1D peak");
        let ref_i = self.safe_ref_trace_idx();
        let height = self
            .traces
            .get(ref_i)
            .map(|tr| tr.sample_at_ppm(apex_ppm))
            .unwrap_or(0.0);
        let mhz = self.active_obs_mhz();
        let snr = (height.abs() / self.estimated_noise_sigma.max(1e-12)).min(99_999.0);
        let entry = Peak1dEntry {
            ppm: apex_ppm,
            hz: apex_ppm * mhz,
            height,
            snr,
            fwhm_hz: 1.2,
            note: "Manual".to_string(),
            is_solvent_or_impurity: false,
        };
        let pos = self.picked_peaks.partition_point(|p| p.ppm > entry.ppm);
        self.picked_peaks.insert(pos, entry);
        self.selected_peak_idx = Some(pos);
        self.custom_ref_target_ppm = apex_ppm;
        self.status_message = format!("Added 1D peak #{} at {apex_ppm:.4} ppm.", pos + 1);
        Some(pos)
    }

    /// Move an existing picked 1D peak `idx` to `new_ppm`, resampling trace height/Hz and preserving descending `ppm` order.
    pub fn move_picked_peak_to_ppm(&mut self, idx: usize, new_ppm: f64) -> Option<usize> {
        if idx >= self.picked_peaks.len() || self.traces.is_empty() || !new_ppm.is_finite() {
            return None;
        }
        if self.dragging_peak_idx.is_none() {
            self.push_undo_snapshot("Move 1D peak");
        }
        let (lo, hi) = self.global_ppm_bounds().unwrap_or((-50.0, 250.0));
        let clamped_ppm = new_ppm.clamp(lo - 1.0, hi + 1.0);
        let ref_i = self.safe_ref_trace_idx();
        let mhz = self.active_obs_mhz();
        let height = self
            .traces
            .get(ref_i)
            .map(|tr| tr.sample_at_ppm(clamped_ppm))
            .unwrap_or(0.0);
        let snr = (height.abs() / self.estimated_noise_sigma.max(1e-12)).min(99_999.0);
        let mut entry = self.picked_peaks.remove(idx);
        entry.ppm = clamped_ppm;
        entry.hz = clamped_ppm * mhz;
        entry.height = height;
        entry.snr = snr;
        let new_pos = self.picked_peaks.partition_point(|p| p.ppm > entry.ppm);
        self.picked_peaks.insert(new_pos, entry);
        self.selected_peak_idx = Some(new_pos);
        self.custom_ref_target_ppm = clamped_ppm;
        Some(new_pos)
    }

    /// Snap picked 1D peak `idx` to the nearest local trace extremum within `±0.03 ppm`.
    pub fn snap_picked_peak_to_apex(&mut self, idx: usize) -> Option<usize> {
        let cur_ppm = self.picked_peaks.get(idx)?.ppm;
        let apex = self.local_trace_apex_ppm(cur_ppm, 0.03);
        let pos = self.move_picked_peak_to_ppm(idx, apex)?;
        self.status_message = format!("Snapped peak #{} to apex {apex:.4} ppm.", pos + 1);
        Some(pos)
    }

    /// Delete picked 1D peak `idx` and keep selection indices coherent.
    pub fn delete_picked_peak(&mut self, idx: usize) -> bool {
        if idx >= self.picked_peaks.len() {
            return false;
        }
        self.push_undo_snapshot("Delete 1D peak");
        let removed = self.picked_peaks.remove(idx);
        self.dragging_peak_idx = None;
        if self.selected_peak_idx == Some(idx) {
            self.selected_peak_idx = None;
        } else if let Some(sel) = self.selected_peak_idx {
            if sel > idx {
                self.selected_peak_idx = Some(sel - 1);
            }
        }
        self.status_message = format!("Deleted 1D peak at {:.4} ppm.", removed.ppm);
        true
    }

    fn active_water_key(&self) -> Option<SpectrumKey> {
        let idx = self.safe_ref_trace_idx();
        self.traces
            .get(idx)
            .map(|tr| SpectrumKey::Trace1d(tr.id.clone()))
    }

    /// Whether the active 1D trace has at least one water-suppression snapshot to undo (`v0150:P1-6`).
    pub fn has_water_undo_active(&self) -> bool {
        self.active_water_key()
            .is_some_and(|k| self.water_undo.has(&k))
    }

    /// Record a pre-water-suppression `Spectrum1D` snapshot for the active 1D trace (`v0150:P1-6`).
    pub fn push_water_undo_active(&mut self, spec: Spectrum1D) {
        if let Some(key) = self.active_water_key() {
            self.push_undo_snapshot("Water suppression 1D");
            self.water_undo.push(key, spec);
        }
    }

    /// Pop ONE level of pre-water-suppression `Spectrum1D` snapshot on the active trace (`v0150:P1-6`).
    pub fn undo_water_suppression_active_trace(&mut self) -> bool {
        let Some(key) = self.active_water_key() else {
            return false;
        };
        let Some(prev_spec) = self.water_undo.pop(&key) else {
            return false;
        };
        let idx = self.safe_ref_trace_idx();
        if idx >= self.traces.len() {
            return false;
        }
        self.push_undo_snapshot("Undo water suppression 1D");
        self.traces[idx].raw_spec = Some(AttachedSpectrum1d(prev_spec.clone()));
        self.traces[idx].sync_from_spectrum1d(&prev_spec);
        self.phc0_deg = 0.0;
        self.phc1_deg = 0.0;
        self.refresh_active_trace_peaks_and_multiplets();
        self.status_message = format!(
            "Restored pre-water-suppression spectrum on '{}'.",
            self.traces[idx].label
        );
        true
    }

    /// Format `self.picked_peaks` as a clean TSV table for clipboard export.
    pub fn export_peaks_tsv(&self) -> String {
        let mut out = String::from("index\tppm\thz\tintensity\tsnr\tfwhm_hz\tnote\n");
        for (i, pk) in self.picked_peaks.iter().enumerate() {
            let _ = writeln!(
                out,
                "{}\t{:.4}\t{:.2}\t{:.6e}\t{:.1}\t{:.2}\t{}",
                i + 1,
                pk.ppm,
                pk.hz,
                pk.height,
                pk.snr,
                pk.fwhm_hz,
                pk.note
            );
        }
        out
    }

    /// Save the active 1D trace's curated peaks, integral ROIs, live phase, water-undo snapshot,
    /// and viewport window onto `self.traces[self.ref_trace_idx].curation`.
    pub fn save_active_trace_curation_state(&mut self) {
        if self.traces.is_empty() {
            return;
        }
        let idx = self.safe_ref_trace_idx();
        let key = SpectrumKey::Trace1d(self.traces[idx].id.clone());
        let mut popped = Vec::with_capacity(self.water_undo.levels(&key));
        while let Some(sp) = self.water_undo.pop(&key) {
            popped.push(sp);
        }
        popped.reverse();
        for sp in &popped {
            self.water_undo.push(key.clone(), sp.clone());
        }
        let water_undo_spec = popped.into_iter().map(AttachedSpectrum1d).collect();
        self.traces[idx].curation = SavedTraceCuration1d {
            initialized: true,
            picked_peaks: self.picked_peaks.clone(),
            user_rois: self.roi_regions.clone(),
            integral_norm_scale: self.integral_norm_scale,
            phc0_deg: self.phc0_deg,
            phc1_deg: self.phc1_deg,
            phase_pivot_ppm: self.phase_pivot_ppm,
            water_undo_spec,
            view_bounds: Some((self.view_ppm_min, self.view_ppm_max, self.y_gain)),
        };
    }

    /// Restore `self.traces[idx].curation` (or initialize fresh peaks/multiplets on first visit)
    /// without saving the outgoing trace (used after `remove` or after saving outgoing state).
    pub fn restore_or_init_trace_page_without_saving(&mut self, idx: usize) {
        if idx >= self.traces.len() {
            return;
        }
        for (k, tr) in self.traces.iter_mut().enumerate() {
            tr.visible = k == idx || tr.overlay_pinned;
        }
        self.ref_trace_idx = idx;
        self.view_mode = Stack1dViewMode::SuperimposedOverlay;
        self.selected_peak_idx = None;
        self.dragging_peak_idx = None;
        self.zoom_history.clear();
        self.zoom_redo_stack.clear();
        self.zoom_anchor_ppm = None;

        let key = SpectrumKey::Trace1d(self.traces[idx].id.clone());
        let saved = self.traces[idx].curation.clone();
        if saved.initialized {
            self.phc0_deg = saved.phc0_deg;
            self.phc1_deg = saved.phc1_deg;
            self.phase_pivot_ppm = saved.phase_pivot_ppm;
            self.water_undo.remove_key(&key);
            for att in saved.water_undo_spec {
                self.water_undo.push(key.clone(), att.0);
            }
            if self.phc0_deg.abs() > 1e-6 || self.phc1_deg.abs() > 1e-6 {
                self.apply_live_phase_to_active_trace();
            }
            self.refresh_active_trace_peaks_and_multiplets();
            self.picked_peaks = saved.picked_peaks;
            self.roi_regions = saved.user_rois;
            self.integral_norm_scale = saved.integral_norm_scale;
            if let Some((vmin, vmax, yg)) = saved.view_bounds {
                self.view_ppm_min = vmin;
                self.view_ppm_max = vmax;
                self.y_gain = yg;
            } else {
                self.fit_full_ppm_bounds();
                self.y_gain = 1.0;
            }
        } else {
            self.phc0_deg = 0.0;
            self.phc1_deg = 0.0;
            self.roi_regions.clear();
            self.integral_norm_scale = 0.0;
            self.water_undo.remove_key(&key);
            self.fit_full_ppm_bounds();
            self.y_gain = 1.0;
            self.refresh_active_trace_peaks_and_multiplets();
            self.save_active_trace_curation_state();
        }
        // G2: Rebuild 1H fit/residual curves and residual windows when returning to the owning 1H trace
        // whose derived overlays were cleared or deferred (e.g. saved & reopened while on 13C).
        let owner_matches_active = self.fitted_signals_trace_id.is_none()
            || self.fitted_signals_trace_id.as_deref() == self.active_trace_id();
        if !self.active_trace_is_non_1h()
            && owner_matches_active
            && !self.fitted_signals.is_empty()
            && (self.fitted_trace_ppm.is_empty()
                || self.fitted_trace_is_13c
                || self.residual_trace_intensities.len() != self.fitted_trace_ppm.len())
        {
            self.rebuild_global_fitted_and_residual_traces();
            self.rebuild_residual_windows();
        }
    }

    /// Switch the active 1D workbook page to `idx`, saving outgoing curation state and restoring `idx`.
    pub fn activate_trace_page(&mut self, idx: usize) {
        if idx >= self.traces.len() {
            return;
        }
        self.save_active_trace_curation_state();
        self.restore_or_init_trace_page_without_saving(idx);
    }

    /// Evict built-in synthetic demo 1D traces (`is_demo == true`) while keeping any user traces intact.
    pub fn evict_demo_traces(&mut self) {
        if self.traces.iter().any(|t| t.is_demo) {
            let all_demo = self.traces.iter().all(|t| t.is_demo);
            for tr in self.traces.iter().filter(|t| t.is_demo) {
                self.water_undo
                    .remove_key(&SpectrumKey::Trace1d(tr.id.clone()));
            }
            self.traces.retain(|t| !t.is_demo);
            if all_demo || self.traces.is_empty() {
                self.ref_trace_idx = 0;
                self.roi_regions.clear();
                self.picked_peaks.clear();
                self.water_undo.clear();
                self.integral_norm_scale = 0.0;
                self.clear_fitted_signals_and_overlays();
            } else if self.ref_trace_idx >= self.traces.len() {
                self.ref_trace_idx = self.traces.len() - 1;
            }
        }
    }

    /// Load real user 1D [`Spectrum1D`] traces into `Stack1dState` (evicting built-in demo traces on
    /// first user load, strictly appending to existing user traces while preserving their per-trace
    /// curated peaks/ROIs/phase, and auto-picking the newly added active trace).
    pub fn load_user_spectra(&mut self, spectra: Vec<Spectrum1D>) {
        if spectra.is_empty() {
            return;
        }
        let prev_eff_solv = self.effective_prediction_solvent();
        let batch_count = spectra.len();
        if self.traces.iter().all(|t| t.is_demo) {
            self.traces.clear();
            self.roi_regions.clear();
            self.picked_peaks.clear();
            self.water_undo.clear();
            self.integral_norm_scale = 0.0;
            self.clear_fitted_signals_and_overlays();
        } else {
            self.save_active_trace_curation_state();
        }
        let base_idx = self.traces.len();
        for (k, mut spec) in spectra.into_iter().enumerate() {
            if spec.imag.is_none() {
                hilbert_reconstruct_imaginary_1d(&mut spec);
            }
            if k == 0 {
                if let Some(ref s) = spec.solvent {
                    self.solvent_choice = s.clone();
                }
            }
            let idx = base_idx + k;
            let trace_id = self.allocate_unique_user_trace_id();
            let tr = Trace1d::from_spectrum1d(trace_id, idx as f64, spec)
                .with_color(default_trace_color(idx));
            self.traces.push(tr);
        }
        for (k, tr) in self.traces.iter_mut().enumerate() {
            if batch_count == 1 {
                tr.visible = k == base_idx || tr.overlay_pinned;
            } else {
                tr.visible = k >= base_idx || tr.overlay_pinned;
            }
        }
        self.ref_trace_idx = base_idx.min(self.traces.len().saturating_sub(1));
        self.phc0_deg = 0.0;
        self.phc1_deg = 0.0;
        self.roi_regions.clear();
        self.integral_norm_scale = 0.0;
        if let Some(key) = self.active_water_key() {
            self.water_undo.remove_key(&key);
        }
        self.show_1d_analysis_drawer = false;
        self.zoom_history.clear();
        self.zoom_redo_stack.clear();
        self.zoom_anchor_ppm = None;
        if batch_count >= 2 {
            self.view_mode = Stack1dViewMode::StackedOffset;
            self.selected_inspector_tab = InspectorTab1d::MultiTraceStack;
        } else {
            self.view_mode = Stack1dViewMode::SuperimposedOverlay;
            self.selected_inspector_tab = InspectorTab1d::Peaks;
        }
        self.fit_full_ppm_bounds();
        self.y_gain = 1.0;
        self.refresh_active_trace_peaks_and_multiplets();
        self.save_active_trace_curation_state();
        if self.effective_prediction_solvent() != prev_eff_solv {
            self.on_prediction_solvent_changed();
        }
    }

    fn ensure_active_raw_spec(&mut self) -> Option<usize> {
        if self.traces.is_empty() {
            return None;
        }
        let idx = self.safe_ref_trace_idx();
        self.ref_trace_idx = idx;
        if self.traces[idx].raw_spec.is_none() {
            let tr = &self.traces[idx];
            if tr.ppm.len() >= 2 {
                let first = tr.ppm[0] + tr.shift_offset_ppm;
                let last = *tr.ppm.last().unwrap_or(&tr.ppm[0]) + tr.shift_offset_ppm;
                let up = tr.label.to_ascii_uppercase();
                let is_c13 = up.contains("13C")
                    || up.contains("C13")
                    || up.contains("DEPT")
                    || first.max(last) > 30.0;
                let (nuc_str, kind, default_mhz) = if is_c13 {
                    ("13C", Experiment1DKind::Carbon13Decoupled, 0.0)
                } else {
                    ("1H", Experiment1DKind::Proton1D, 0.0)
                };
                let axis = AxisPpm::from_bounds(nuc_str, tr.ppm.len(), first, last, default_mhz);
                let mut sp =
                    Spectrum1D::new(tr.label.clone(), kind, axis, tr.intensities.clone(), None);
                hilbert_reconstruct_imaginary_1d(&mut sp);
                self.traces[idx].raw_spec = Some(AttachedSpectrum1d(sp));
            }
        } else if let Some(ref mut att) = self.traces[idx].raw_spec {
            if att.0.imag.is_none() {
                hilbert_reconstruct_imaginary_1d(&mut att.0);
            }
        }
        Some(idx)
    }

    fn current_pivot(&self) -> Pivot1D {
        match self.phase_pivot_mode {
            PivotMode1d::MaxPeak => Pivot1D::MaxPeak,
            PivotMode1d::AtPpm => Pivot1D::Ppm(self.phase_pivot_ppm),
        }
    }

    /// Apply `(self.phc0_deg, self.phc1_deg)` relative to the stored `raw_spec` on the active reference trace.
    pub fn apply_live_phase_to_active_trace(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        let ph0 = self.phc0_deg;
        let ph1 = self.phc1_deg;
        let piv = self.current_pivot();
        if let Some(ref att) = self.traces[idx].raw_spec {
            let mut phased = att.0.clone();
            apply_phase_1d(&mut phased, ph0, ph1, piv);
            self.traces[idx].sync_from_spectrum1d(&phased);
        }
    }

    /// Commit live `(phc0_deg, phc1_deg)` permanently into `raw_spec` and refresh peaks/multiplets.
    pub fn commit_live_phase_active_trace(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        self.push_undo_snapshot("Commit 1D phase");
        let ph0 = self.phc0_deg;
        let ph1 = self.phc1_deg;
        let piv = self.current_pivot();
        if let Some(ref mut att) = self.traces[idx].raw_spec {
            apply_phase_1d(&mut att.0, ph0, ph1, piv);
            let updated = att.0.clone();
            self.traces[idx].sync_from_spectrum1d(&updated);
            self.phc0_deg = 0.0;
            self.phc1_deg = 0.0;
        }
        self.refresh_active_trace_peaks_and_multiplets();
    }

    /// Run minimum-entropy automatic phase correction on the active reference trace and commit it.
    pub fn auto_phase_active_trace(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        self.push_undo_snapshot("Auto-phase 1D");
        let mut msg = String::new();
        if let Some(ref mut att) = self.traces[idx].raw_spec {
            let res = auto_phase_and_apply_1d(&mut att.0, &AutoPhase1DConfig::default());
            let updated = att.0.clone();
            self.traces[idx].sync_from_spectrum1d(&updated);
            self.phc0_deg = 0.0;
            self.phc1_deg = 0.0;
            msg = format!(
                "Auto-phased '{}' (ΔPHC0 = {:.1}°, ΔPHC1 = {:.1}°).",
                self.traces[idx].label, res.phc0_deg, res.phc1_deg
            );
        }
        self.refresh_active_trace_peaks_and_multiplets();
        if !msg.is_empty() {
            self.status_message = msg;
        }
    }

    /// Run automatic baseline flattening (`Whittaker`, `AsymmetricWhittaker`, or `Bernstein`) on the active trace.
    pub fn baseline_correct_active_trace(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        self.push_undo_snapshot("Baseline correction 1D");
        let ph0 = self.phc0_deg;
        let ph1 = self.phc1_deg;
        let piv = self.current_pivot();
        let lambda = 10.0_f64.powf(self.baseline_lambda_log10.clamp(2.0, 9.0));
        let method = match self.baseline_model_choice {
            BaselineModelChoice1d::Whittaker => BaselineMethod1D::Whittaker { lambda },
            BaselineModelChoice1d::AsymmetricWhittaker => BaselineMethod1D::AsymmetricWhittaker {
                lambda,
                asymmetry_p: 0.002,
            },
            BaselineModelChoice1d::Bernstein => BaselineMethod1D::Bernstein {
                degree: self.baseline_bernstein_deg.clamp(2, 12),
            },
        };
        let model_lbl = self.baseline_model_choice.label();
        let mut lbl_trace = String::new();
        if let Some(ref mut att) = self.traces[idx].raw_spec {
            if ph0.abs() > 1e-6 || ph1.abs() > 1e-6 {
                apply_phase_1d(&mut att.0, ph0, ph1, piv);
                self.phc0_deg = 0.0;
                self.phc1_deg = 0.0;
            }
            let cfg = BaselineConfig1D {
                method,
                ..BaselineConfig1D::default()
            };
            let _ = correct_baseline_1d(&mut att.0, &cfg);
            if att.0.imag.is_some() {
                hilbert_reconstruct_imaginary_1d(&mut att.0);
            }
            let updated = att.0.clone();
            self.traces[idx].sync_from_spectrum1d(&updated);
            lbl_trace = self.traces[idx].label.clone();
        }
        self.refresh_active_trace_peaks_and_multiplets();
        if !lbl_trace.is_empty() {
            self.status_message =
                format!("Applied {model_lbl} baseline correction to '{lbl_trace}'.");
        }
    }

    /// Reprocess active trace via causal pseudo-FID reconstruction, exponential line broadening (`reprocess_lb_hz`),
    /// and optional zero-filling (`reprocess_zf_factor`).
    pub fn reprocess_active_trace_lb_zf(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        self.push_undo_snapshot("Reprocess LB/ZF 1D");
        let lb = self.reprocess_lb_hz.clamp(0.0, 30.0);
        let zf = self.reprocess_zf_factor.clamp(1, 4);
        let mut msg = String::new();
        if let Some(ref mut att) = self.traces[idx].raw_spec {
            let n = att.0.len();
            if n >= 8 {
                let half = n / 2;
                let mut work = vec![[0.0, 0.0]; n];
                for (m, dst) in work.iter_mut().enumerate() {
                    let j = (half + n - (m % n)) % n;
                    *dst = [att.0.real[j], 0.0];
                }
                fft_arbitrary_in_place(&mut work, true);
                if n.is_multiple_of(2) {
                    for c in work.iter_mut().take(half).skip(1) {
                        c[0] *= 2.0;
                        c[1] *= 2.0;
                    }
                    for c in work.iter_mut().skip(half + 1) {
                        *c = [0.0, 0.0];
                    }
                } else {
                    for c in work.iter_mut().take(half + 1).skip(1) {
                        c[0] *= 2.0;
                        c[1] *= 2.0;
                    }
                    for c in work.iter_mut().skip(half + 1) {
                        *c = [0.0, 0.0];
                    }
                }
                let sw_hz = ((n as f64) * att.0.bin_width_hz()).max(1.0);
                let dt = 1.0 / sw_hz;
                if lb > 0.0 {
                    for (k, c) in work.iter_mut().enumerate().take(half + 1) {
                        let w = (-PI * lb * (k as f64) * dt).exp();
                        c[0] *= w;
                        c[1] *= w;
                    }
                }
                let n_zf = (n * zf).min(131_072).max(n);
                let mut work_zf = vec![[0.0, 0.0]; n_zf];
                let copy_len = (half + 1).min(n_zf);
                work_zf[..copy_len].copy_from_slice(&work[..copy_len]);
                fft_arbitrary_in_place(&mut work_zf, false);

                let half_zf = n_zf / 2;
                let mut real = Vec::with_capacity(n_zf);
                let mut imag = Vec::with_capacity(n_zf);
                for j in 0..n_zf {
                    let m = (half_zf + n_zf - (j % n_zf)) % n_zf;
                    real.push(work_zf[m][0]);
                    imag.push(work_zf[m][1]);
                }
                let first_ppm = att.0.axis.first_ppm;
                let last_ppm = att.0.ppm_at(n - 1);
                let new_axis = AxisPpm::from_bounds(
                    &att.0.axis.label,
                    n_zf,
                    first_ppm,
                    last_ppm,
                    att.0.axis.obs_mhz,
                );
                att.0.axis = new_axis;
                att.0.real = real;
                att.0.imag = Some(imag);
                let updated = att.0.clone();
                self.traces[idx].sync_from_spectrum1d(&updated);
                msg = format!(
                    "Applied LB = {:.2} Hz, ZF = {}× ({} pts) to '{}'.",
                    lb, zf, n_zf, self.traces[idx].label
                );
            }
        }
        self.refresh_active_trace_peaks_and_multiplets();
        if !msg.is_empty() {
            self.status_message = msg;
        }
    }

    /// Calibrate the chemical-shift axis of the active trace against residual `self.solvent_choice`.
    pub fn calibrate_solvent_active_trace(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            return;
        };
        let pre_snap = self.capture_undo_snapshot("Solvent calibration 1D");
        let solv = self.solvent_choice.trim().to_string();
        let mut ok_delta = None;
        let mut err_msg = None;
        if let Some(ref mut att) = self.traces[idx].raw_spec {
            match auto_calibrate_solvent_1d(&mut att.0, &solv, 0.35) {
                Ok(delta_ppm) => {
                    att.0.solvent = Some(solv.clone());
                    let updated = att.0.clone();
                    self.traces[idx].sync_from_spectrum1d(&updated);
                    ok_delta = Some(delta_ppm);
                }
                Err(e) => {
                    err_msg = Some(e);
                }
            }
        }
        if let Some(delta_ppm) = ok_delta {
            if let Some(snap) = pre_snap {
                self.pending_undo.push(snap);
            }
            self.fit_full_ppm_bounds();
            self.refresh_active_trace_peaks_and_multiplets();
            self.status_message = format!(
                "Calibrated '{}' to {} residual peak (Δδ = {:+.4} ppm).",
                self.traces[idx].label, solv, delta_ppm
            );
        } else if let Some(e) = err_msg {
            self.status_message = format!("Solvent calibration note: {e}");
        }
    }

    /// Pick 1D peaks on the active reference trace, annotate residual solvents & trace laboratory
    /// impurities, cluster `1H` peaks into multiplets (`Hoye`), and format the journal report.
    pub fn refresh_active_trace_peaks_and_multiplets(&mut self) {
        let Some(idx) = self.ensure_active_raw_spec() else {
            self.picked_peaks.clear();
            self.detected_multiplets.clear();
            self.detected_multiplet_integrals.clear();
            self.formatted_journal_report.clear();
            return;
        };
        let ph0 = self.phc0_deg;
        let ph1 = self.phc1_deg;
        let piv = self.current_pivot();
        let Some(ref att) = self.traces[idx].raw_spec else {
            return;
        };
        let mut working = att.0.clone();
        if ph0.abs() > 1e-6 || ph1.abs() > 1e-6 {
            apply_phase_1d(&mut working, ph0, ph1, piv);
        }

        let mhz = if working.axis.obs_mhz.is_finite() && working.axis.obs_mhz > 0.0 {
            working.axis.obs_mhz
        } else {
            500.0
        };
        let nuc = working.experiment.nucleus();
        let solv_name = working
            .solvent
            .clone()
            .unwrap_or_else(|| self.solvent_choice.clone());
        let max_abs = working
            .real
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.abs()))
            .max(1e-12);
        let est_sigma = estimate_noise_sigma_1d(&working)
            .max(max_abs * 1e-4)
            .max(1e-12);
        self.estimated_noise_sigma = est_sigma;

        let pcfg = PeakPickConfig1D {
            min_snr: self.picker_min_snr.clamp(1.5, 5000.0),
            min_rel_height: 0.0005,
            ..PeakPickConfig1D::default()
        };
        let mut raw_peaks = pick_peaks_1d(&working, &pcfg);
        if raw_peaks.len() > 256 {
            raw_peaks.sort_by(|a, b| b.height.abs().total_cmp(&a.height.abs()));
            raw_peaks.truncate(256);
        }
        raw_peaks.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));

        let solv_tol = match nuc {
            Nucleus1D::H1 => 0.018,
            _ => 0.40,
        };
        let solv_entry = lookup_deuterated_solvent(&solv_name);
        let solv_refs = solvent_residual_shifts(&solv_name, &nuc).unwrap_or(&[]);

        let mut entries = Vec::with_capacity(raw_peaks.len());
        for pk in &raw_peaks {
            let mut note = String::new();
            let mut is_solv = false;
            if pk.ppm.abs() <= solv_tol {
                note = "TMS / DSS".to_string();
                is_solv = true;
            } else if let Some(r) = solv_refs
                .iter()
                .find(|r| (pk.ppm - r.ppm).abs() <= solv_tol)
            {
                note = format!("{} ({})", solv_name, r.site_label);
                is_solv = true;
            } else if nuc == Nucleus1D::H1
                && solv_entry.is_some_and(|se| (pk.ppm - se.h2o_h1_ppm).abs() <= 0.025)
            {
                note = "H2O / HDO".to_string();
                is_solv = true;
            } else if let Some(imp) =
                match_trace_impurities(&solv_name, &nuc, pk.ppm, 0.012).first()
            {
                // Annotate possible trace laboratory impurities in the Peak Table without excluding
                // genuine analyte aliphatic/aromatic multiplets from multiplet clustering.
                note = format!("Possible {} ({})", imp.entry.compound, imp.entry.site);
            }
            let snr_eff = if pk.snr.is_finite() && pk.snr > 0.0 {
                pk.snr.min(99_999.0)
            } else {
                (pk.height.abs() / est_sigma).min(99_999.0)
            };
            entries.push(Peak1dEntry {
                ppm: pk.ppm,
                hz: pk.ppm * mhz,
                height: pk.height,
                snr: snr_eff,
                fwhm_hz: pk.est_fwhm_hz.max(0.5),
                note,
                is_solvent_or_impurity: is_solv,
            });
        }
        self.picked_peaks = entries;
        if self
            .selected_peak_idx
            .is_some_and(|s| s >= self.picked_peaks.len())
        {
            self.selected_peak_idx = None;
        }

        if raw_peaks.is_empty() {
            self.detected_multiplets.clear();
            self.detected_multiplet_integrals.clear();
            self.formatted_journal_report.clear();
            return;
        }

        // Cluster positive non-TMS/non-solvent peaks (falling back to all positive peaks if all matched)
        let non_solv_pos: Vec<_> = raw_peaks
            .iter()
            .zip(self.picked_peaks.iter())
            .filter(|(pk, ent)| pk.height > 0.0 && !ent.is_solvent_or_impurity)
            .map(|(pk, _)| *pk)
            .collect();
        let cluster_source: Vec<_> = if non_solv_pos.is_empty() {
            raw_peaks.into_iter().filter(|pk| pk.height > 0.0).collect()
        } else {
            non_solv_pos
        };

        let gap_ppm = match nuc {
            Nucleus1D::H1 => (28.0 / mhz).max(0.035),
            _ => (6.0 / mhz).max(0.02),
        };
        let mut clusters: Vec<Vec<MultipletSubPeak>> = Vec::new();
        for pk in cluster_source {
            let sub =
                MultipletSubPeak::new(pk.ppm, pk.height).with_fwhm_hz(pk.est_fwhm_hz.max(0.8));
            if let Some(last_cluster) = clusters.last_mut() {
                let prev_ppm = last_cluster.last().map(|s| s.ppm).unwrap_or(pk.ppm);
                if (prev_ppm - pk.ppm).abs() <= gap_ppm && last_cluster.len() < 24 {
                    last_cluster.push(sub);
                    continue;
                }
            }
            clusters.push(vec![sub]);
        }

        let mcfg = MultipletConfig::default();
        let mut analyses: Vec<MultipletAnalysis> = Vec::new();
        let mut areas: Vec<f64> = Vec::new();
        for cl in clusters.into_iter().take(48) {
            if let Ok(an) = analyze_multiplet_peaks(&cl, mhz, &mcfg) {
                let lo = an.range_ppm.0.min(an.range_ppm.1) - 0.015;
                let hi = an.range_ppm.0.max(an.range_ppm.1) + 0.015;
                let area = integrate_trace_region_f64(&self.traces[idx], lo, hi, true).max(0.0);
                areas.push(area);
                analyses.push(an);
            }
        }

        let total_area: f64 = areas.iter().sum();
        let mut norm_integrals = Vec::with_capacity(areas.len());
        if nuc == Nucleus1D::H1 && self.target_total_protons > 0.0 && total_area > 1e-12 {
            for (an, &area) in analyses.iter_mut().zip(&areas) {
                let h_est = (area / total_area) * self.target_total_protons;
                an.proton_count = Some(h_est.round().max(1.0) as usize);
                norm_integrals.push(h_est);
            }
        } else {
            norm_integrals.extend_from_slice(&areas);
        }

        self.detected_multiplets = analyses;
        self.detected_multiplet_integrals = norm_integrals;
        if self
            .selected_multiplet_idx
            .is_some_and(|s| s >= self.detected_multiplets.len())
        {
            self.selected_multiplet_idx = None;
        }
        self.reformat_journal_report();
    }

    /// Pick 1D peaks, cluster into multiplets, deconvolve coupling trees (`Hoye`), and format the
    /// publication characterization line (`ACS` / `JOC` / `RSC` / `Nature`).
    pub fn analyze_active_trace_multiplets(&mut self) {
        self.refresh_active_trace_peaks_and_multiplets();
        if self.picked_peaks.is_empty() {
            self.status_message =
                "No 1D peaks above SNR threshold found on active trace.".to_string();
        } else if let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) {
            self.status_message = format!(
                "Picked {} peak(s) and analyzed {} multiplet(s) on '{}'.",
                self.picked_peaks.len(),
                self.detected_multiplets.len(),
                tr.label
            );
        }
    }

    /// Format an honest ACS NMR header prefix (`¹H NMR (400 MHz, CDCl3)`, `¹³C{¹H} NMR (100.6 MHz)`,
    /// `¹H NMR`, etc.) omitting any unknown frequency or solvent cleanly.
    fn format_honest_nmr_header(
        nuc: ReportNucleus,
        decoupled: bool,
        mhz_opt: Option<f64>,
        solv_opt: Option<&str>,
    ) -> String {
        let nuc_str = match (nuc, decoupled) {
            (ReportNucleus::H1, _) => "¹H NMR",
            (ReportNucleus::C13, true) => "¹³C{¹H} NMR",
            (ReportNucleus::C13, false) => "¹³C NMR",
            (ReportNucleus::F19, _) => "¹⁹F NMR",
            (ReportNucleus::P31, _) => "³¹P NMR",
            (ReportNucleus::N15, _) => "¹⁵N NMR",
        };
        let freq_str = mhz_opt.filter(|f| f.is_finite() && *f > 0.0).map(|mhz| {
            if (mhz - mhz.round()).abs() < 0.05 {
                format!("{} MHz", mhz.round() as i64)
            } else {
                format!("{mhz:.1} MHz")
            }
        });
        let solv_str = solv_opt.map(str::trim).filter(|s| !s.is_empty());
        match (freq_str, solv_str) {
            (Some(f), Some(s)) => format!("{nuc_str} ({f}, {s})"),
            (Some(f), None) => format!("{nuc_str} ({f})"),
            (None, Some(s)) => format!("{nuc_str} ({s})"),
            (None, None) => nuc_str.to_string(),
        }
    }

    /// Regenerate `self.formatted_journal_report` from `self.detected_multiplets` under `self.journal_style`.
    pub fn reformat_journal_report(&mut self) {
        if self.detected_multiplets.is_empty() {
            self.formatted_journal_report.clear();
            return;
        }
        let (nuc, decoupled, mhz_opt, solv_opt) = self.active_report_metadata();

        let signals: Vec<ReportedSignal> = self
            .detected_multiplets
            .iter()
            .filter(|an| an.center_ppm.is_finite())
            .map(|an| {
                if decoupled || nuc == ReportNucleus::C13 {
                    ReportedSignal::new_decoupled(an.center_ppm)
                } else {
                    ReportedSignal::from_analysis(an, an.proton_count, None)
                }
            })
            .collect();
        if signals.is_empty() {
            self.formatted_journal_report.clear();
            return;
        }

        if let (Some(mhz), Some(solv)) = (mhz_opt, solv_opt.as_ref()) {
            let rep = JournalNmrReport {
                nucleus: nuc,
                proton_decoupled: decoupled,
                mhz,
                solvent: solv.clone(),
                signals,
            };
            self.formatted_journal_report =
                format_journal_nmr_report(&rep, self.journal_style, TextEncoding::Unicode);
        } else {
            // Format signal list via core formatter, then attach honest header omitting unknown MHz/solvent
            let rep = JournalNmrReport {
                nucleus: nuc,
                proton_decoupled: decoupled,
                mhz: mhz_opt.unwrap_or(500.0),
                solvent: solv_opt.clone().unwrap_or_else(|| "UNKNOWN".to_string()),
                signals,
            };
            let full = format_journal_nmr_report(&rep, self.journal_style, TextEncoding::Unicode);
            let header =
                Self::format_honest_nmr_header(nuc, decoupled, mhz_opt, solv_opt.as_deref());
            self.formatted_journal_report = if let Some((_, tail)) = full.split_once(" δ ") {
                format!("{header} δ {tail}")
            } else if let Some((_, tail)) = full.split_once(": δ ") {
                format!("{header}: δ {tail}")
            } else {
                full
            };
        }
    }

    /// Queue a `1H` (`is_13c = false`) or `13C` (`is_13c = true`) 1D spectrum prediction request
    /// from an explicit SMILES string (or empty string to pull the active Octet molecule).
    ///
    /// Fails closed on invalid non-empty SMILES without queueing a broken request.
    pub fn request_predict_1d(&mut self, smiles: impl Into<String>, is_13c: bool) {
        let s = smiles.into().trim().to_string();
        let nuc = if is_13c { "13C" } else { "1H" };
        if s.is_empty() {
            self.status_message = format!("Requested {nuc} prediction from active 2D molecule.");
            self.last_predicted_overlay_source = Some((s.clone(), is_13c));
            self.pending_predict_1d_request = Some((s, is_13c));
            return;
        }
        if let Err(err) = nmr_core::chem_mol::parse_smiles(&s) {
            self.pending_predict_1d_request = None;
            self.status_message = format!("Invalid SMILES '{s}': {err}");
            return;
        }
        self.status_message = format!("Requested {nuc} prediction for SMILES '{s}'.");
        self.last_predicted_overlay_source = Some((s.clone(), is_13c));
        self.pending_predict_1d_request = Some((s, is_13c));
    }

    /// Update `prediction_solvent_override` and immediately clear or recompute any active
    /// predicted 1D overlay so stale overlays never remain.
    pub fn set_prediction_solvent_override(&mut self, next: Option<String>) {
        if next != self.prediction_solvent_override {
            self.prediction_solvent_override = next;
            self.on_prediction_solvent_changed();
        }
    }

    /// Immediately clear any stale predicted 1D overlay after a 1D solvent change, and
    /// recompute (or re-queue for Octet) if a previous prediction source was active.
    pub fn on_prediction_solvent_changed(&mut self) {
        let prev_overlay = self.predicted_overlay_spectrum.take();
        self.show_predicted_overlay = false;
        let Some(old_spec) = prev_overlay else {
            return;
        };
        let is_13c_fallback = matches!(
            old_spec.experiment,
            Experiment1DKind::Carbon13Decoupled
                | Experiment1DKind::Dept90
                | Experiment1DKind::Dept135
        ) || old_spec.axis.label.eq_ignore_ascii_case("13C");
        let (target_smiles, is_13c) = match self.last_predicted_overlay_source.clone() {
            Some(src) => src,
            None => (
                self.predict_smiles_input.trim().to_string(),
                is_13c_fallback,
            ),
        };
        if !target_smiles.trim().is_empty() {
            if let Err(err) = self.predict_1d_overlay_from_smiles(&target_smiles, is_13c) {
                self.status_message = format!("1D prediction failed: {err}");
            }
        } else {
            self.pending_predict_1d_request = Some((String::new(), is_13c));
            self.status_message =
                "Cleared stale predicted overlay; refreshing 2D structure prediction.".to_string();
        }
    }

    /// Resolve the effective solvent for 1D overlay prediction:
    /// - `prediction_solvent_override == Some(s)` uses `s` (`""` / `"Unreported"` -> `None`),
    /// - `None` follows the active trace's solvent or `solvent_choice`.
    pub fn effective_prediction_solvent(&self) -> Option<String> {
        if let Some(ref ov) = self.prediction_solvent_override {
            let trimmed = ov.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("unreported")
                || trimmed.eq_ignore_ascii_case("none")
            {
                return None;
            }
            return Some(trimmed.to_string());
        }
        self.active_report_metadata().3
    }

    /// Predict a `1H` or `13C` overlay directly from a SMILES string using the pure non-clobbering
    /// standalone predictor (`chem_canvas::predict_1d_from_smiles_standalone_with_solvent`)
    /// conditioned on `effective_prediction_solvent()`, failing closed on invalid SMILES without
    /// touching the Octet canvas scene.
    pub fn predict_1d_overlay_from_smiles(
        &mut self,
        smiles: &str,
        is_13c: bool,
    ) -> Result<(), String> {
        let (rn, _, mhz_opt, _) = self.active_report_metadata();
        let proton_mhz = match (rn, mhz_opt) {
            (ReportNucleus::C13, Some(c_mhz)) if c_mhz > 0.0 => {
                c_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO
            }
            (_, Some(h_mhz)) if h_mhz > 0.0 => h_mhz,
            _ => 500.0,
        };
        let solv_opt = self.effective_prediction_solvent();
        let (spec, label) = crate::chem_canvas::predict_1d_from_smiles_standalone_with_solvent(
            smiles,
            is_13c,
            proton_mhz,
            solv_opt.as_deref(),
        )?;
        self.last_predicted_overlay_source = Some((smiles.trim().to_string(), is_13c));
        self.last_predicted_overlay_params =
            Some((smiles.trim().to_string(), is_13c, proton_mhz, solv_opt));
        self.pending_model_load_request = true;
        self.set_predicted_overlay(spec, label);
        Ok(())
    }

    /// Attach an optional predicted `1H` or `13C` [`Spectrum1D`] overlay and enable amber/mirror rendering.
    pub fn set_predicted_overlay(&mut self, spec: Spectrum1D, label: impl Into<String>) {
        let lbl = label.into();
        let base = if lbl.trim().is_empty() {
            "Predicted 1D".to_string()
        } else {
            lbl
        };
        let src_tag = nmr_core::chem_analyt::nmr_predict::small_mol_model_source_tag();
        let is_rule_based = !nmr_core::chem_analyt::nmr_predict::is_small_mol_ml_available();
        self.predicted_overlay_is_rule_based = is_rule_based;
        self.predicted_overlay_label = if is_rule_based && !base.contains(src_tag) {
            format!("{base} [{src_tag}]")
        } else {
            base
        };
        self.predicted_overlay_spectrum = Some(spec);
        self.show_predicted_overlay = true;
        self.status_message = format!(
            "Loaded predicted overlay '{}'.",
            self.predicted_overlay_label
        );
    }

    /// Clear any attached predicted `1H`/`13C` overlay spectrum.
    pub fn clear_predicted_overlay(&mut self) {
        self.predicted_overlay_spectrum = None;
        self.show_predicted_overlay = false;
        self.predicted_overlay_is_rule_based = false;
        self.last_predicted_overlay_source = None;
        self.last_predicted_overlay_params = None;
        self.status_message = "Cleared predicted 1D overlay.".to_string();
    }

    /// Build and return a publication-ready ACS journal NMR characterization string for the active
    /// 1D trace, populating [`Self::formatted_journal_report`] and [`Self::last_copied_acs_report`].
    pub fn build_acs_journal_string(&mut self) -> String {
        if self.detected_multiplets.is_empty() && !self.traces.is_empty() {
            self.refresh_active_trace_peaks_and_multiplets();
        }
        let prev_style = self.journal_style;
        self.journal_style = PublicationStyle::Acs;
        self.reformat_journal_report();
        self.journal_style = prev_style;

        let report = if self.formatted_journal_report.trim().is_empty() {
            let (nuc, decoupled, mhz_opt, solv_opt) = self.active_report_metadata();
            let header =
                Self::format_honest_nmr_header(nuc, decoupled, mhz_opt, solv_opt.as_deref());
            let decimals = nuc.default_shift_decimals();
            let mut finite_ppms: Vec<f64> = self
                .picked_peaks
                .iter()
                .map(|p| p.ppm)
                .filter(|p| p.is_finite())
                .collect();
            finite_ppms.sort_by(|a, b| b.total_cmp(a));
            finite_ppms.truncate(24);
            if finite_ppms.is_empty() {
                format!("{header} δ (no peaks picked).")
            } else {
                let ppms: Vec<String> = finite_ppms
                    .into_iter()
                    .map(|p| format!("{p:.decimals$}"))
                    .collect();
                format!("{header} δ {}.", ppms.join(", "))
            }
        } else {
            self.formatted_journal_report.clone()
        };
        self.formatted_journal_report = report.clone();
        self.last_copied_acs_report = Some(report.clone());
        self.status_message = "Copied ACS journal NMR string to clipboard.".to_string();
        report
    }

    /// Export the active 1D viewport as a deterministic publication SVG and cache it in
    /// [`Self::last_exported_svg`].
    pub fn export_current_svg(&mut self, width: u32, height: u32) -> String {
        let svg = export_stack1d_svg(self, width, height);
        self.last_exported_svg = Some(svg.clone());
        self.status_message = format!("Exported {width}x{height} 1D spectrum SVG.");
        svg
    }

    /// Look up the last rendered screen rect of a [`ToolMode1d`] slot on the 1D left VnmrJ rail.
    pub fn tool_rail_slot_rect(&self, mode: ToolMode1d) -> Option<egui::Rect> {
        self.last_tool_rail_rects
            .iter()
            .find_map(|&(m, r)| (m == mode).then_some(r))
    }

    // ========================================================================
    // Spec 24 T30.3 / T30.6: Region Lasso, EvidenceGraph, Bidirectional Links & QM Refine
    // ========================================================================

    /// Clean accessor exposing the latest committed region lasso (`Spec 24 T30.6`).
    pub fn active_region_selection(&self) -> Option<&UiRegionSelection> {
        self.active_region_selection.as_ref()
    }

    /// Install an explicit [`UiRegionSelection`] snapshot on the workbench state.
    pub fn set_region_selection(&mut self, mut sel: UiRegionSelection) {
        if sel.summary_markdown.is_none() {
            sel.summary_markdown = Some(sel.build_context_markdown());
        }
        self.active_region_selection = Some(sel);
    }

    /// Clear any active 1D / 2D region lasso selection.
    pub fn clear_region_selection(&mut self) {
        self.active_region_selection = None;
        self.active_lasso_drag_start_ppm = None;
        self.active_lasso_drag_current_ppm = None;
        self.active_2d_lasso_drag_start = None;
        self.active_2d_lasso_drag_current = None;
    }

    /// Clean accessor exposing the active [`EvidenceGraph`] for coordinator / MCP inspection.
    pub fn active_evidence_graph(&self) -> Option<&EvidenceGraph> {
        self.evidence_graph.as_ref()
    }

    /// Replace the active [`EvidenceGraph`] and refresh residual / cross-link diagnostics.
    pub fn set_evidence_graph(&mut self, graph: EvidenceGraph) {
        self.evidence_graph = Some(graph);
        self.rebuild_residual_windows();
    }

    /// Copy and cache the active region selection's markdown summary (`T30.6`).
    pub fn copy_selection_context_markdown(&mut self) -> Option<String> {
        let md = self.active_region_selection.as_ref().map(|sel| {
            sel.summary_markdown
                .clone()
                .unwrap_or_else(|| sel.build_context_markdown())
        })?;
        self.last_copied_selection_context = Some(md.clone());
        self.status_message = "Copied region selection context to clipboard.".to_string();
        Some(md)
    }

    /// Select a 1D horizontal ppm window `[ppm_a, ppm_b]`, computing residual stats, nearby peaks,
    /// fitted multiplets, and linked [`EvidenceGraph`] IDs (`T30.6`).
    pub fn select_region_window(&mut self, ppm_a: f64, ppm_b: f64) -> &UiRegionSelection {
        self.select_region_window_internal(ppm_a, ppm_b, None, None, None)
    }

    /// Select a 2D HSQC/HMBC rectangular box `[f2_a, f2_b] x [f1_a, f1_b]` (`T30.6`).
    pub fn select_region_window_2d(
        &mut self,
        f2_a: f64,
        f2_b: f64,
        f1_a: f64,
        f1_b: f64,
        experiment: Option<ExperimentKind>,
    ) -> &UiRegionSelection {
        self.select_region_window_internal(f2_a, f2_b, Some(f1_a), Some(f1_b), experiment)
    }

    fn select_region_window_internal(
        &mut self,
        ppm_a: f64,
        ppm_b: f64,
        f1_a: Option<f64>,
        f1_b: Option<f64>,
        exp_override: Option<ExperimentKind>,
    ) -> &UiRegionSelection {
        let (lo_raw, hi_raw) = (ppm_a.min(ppm_b), ppm_a.max(ppm_b));
        let (lo_ppm, hi_ppm) = if (hi_raw - lo_raw).abs() < 1e-4 {
            (lo_raw - 0.05, hi_raw + 0.05)
        } else {
            (lo_raw, hi_raw)
        };
        let (f1_lo_ppm, f1_hi_ppm) = match (f1_a, f1_b) {
            (Some(a), Some(b)) => {
                let (l, h) = (a.min(b), a.max(b));
                if (h - l).abs() < 0.05 {
                    (Some(l - 1.0), Some(h + 1.0))
                } else {
                    (Some(l), Some(h))
                }
            }
            _ => (None, None),
        };

        let is_c13 = matches!(self.active_nucleus(), Nucleus1D::C13);
        let experiment = exp_override.unwrap_or(if f1_lo_ppm.is_some() {
            ExperimentKind::Hsqc
        } else if is_c13 {
            ExperimentKind::C13
        } else {
            ExperimentKind::H1
        });
        let ref_idx = self.safe_ref_trace_idx();
        let experiment_label = self
            .traces
            .get(ref_idx)
            .map(|t| t.label.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{:?}", experiment));

        let mut point_count = 0usize;
        if let Some(tr) = self.traces.get(ref_idx) {
            for idx in 0..tr.len() {
                let p = tr.effective_ppm(idx);
                if p >= lo_ppm && p <= hi_ppm {
                    point_count += 1;
                }
            }
        }
        let mut res_sq_sum = 0.0_f64;
        let mut res_n = 0usize;
        let mut max_abs_res = 0.0_f64;
        for (&p, &r) in self
            .fitted_trace_ppm
            .iter()
            .zip(self.residual_trace_intensities.iter())
        {
            if p >= lo_ppm && p <= hi_ppm && r.is_finite() {
                res_sq_sum += r * r;
                max_abs_res = max_abs_res.max(r.abs());
                res_n += 1;
            }
        }
        if point_count == 0 {
            point_count = res_n;
        }
        let (rms_residual, max_abs_residual) = if res_n > 0 {
            (
                Some((res_sq_sum / (res_n as f64)).sqrt()),
                Some(max_abs_res),
            )
        } else {
            (None, None)
        };

        let mut nearby_peaks: Vec<UiRegionPeakSummary> = self
            .picked_peaks
            .iter()
            .filter(|pk| pk.ppm >= lo_ppm - 0.03 && pk.ppm <= hi_ppm + 0.03)
            .map(|pk| UiRegionPeakSummary {
                ppm: pk.ppm,
                f1_ppm: None,
                intensity: pk.height,
                snr: Some(pk.snr),
                fwhm_hz: Some(pk.fwhm_hz),
                label: pk.note.clone(),
            })
            .collect();
        for cp in &self.cross_peaks_2d {
            let in_f2 = cp.f2_ppm >= lo_ppm - 0.04 && cp.f2_ppm <= hi_ppm + 0.04;
            let in_f1 = match (f1_lo_ppm, f1_hi_ppm) {
                (Some(f1_lo), Some(f1_hi)) => cp.f1_ppm >= f1_lo - 1.5 && cp.f1_ppm <= f1_hi + 1.5,
                _ => true,
            };
            if in_f2 && in_f1 && (f1_lo_ppm.is_some() || nearby_peaks.is_empty()) {
                nearby_peaks.push(UiRegionPeakSummary {
                    ppm: cp.f2_ppm,
                    f1_ppm: Some(cp.f1_ppm),
                    intensity: cp.intensity,
                    snr: None,
                    fwhm_hz: None,
                    label: cp.label.clone(),
                });
            }
        }

        let mut fitted_multiplets: Vec<UiRegionMultipletSummary> = Vec::new();
        for sig in &self.fitted_signals {
            if sig.hi_ppm >= lo_ppm - 0.05 && sig.lo_ppm <= hi_ppm + 0.05 {
                fitted_multiplets.push(UiRegionMultipletSummary {
                    label: sig.atom_label.clone(),
                    center_ppm: sig.center_ppm,
                    multiplicity: sig.multiplicity.clone(),
                    couplings_hz: sig.signed_couplings_hz.clone(),
                    fwhm_hz: Some(sig.fwhm_hz),
                    rms_residual: Some(sig.rms_residual),
                    r_squared: Some(sig.r_squared),
                    integral: Some(sig.integral),
                    fit_model: sig.qm_refined.then_some(sig.fit_model),
                });
            }
        }
        if fitted_multiplets.is_empty() {
            for (mi, m) in self.detected_multiplets.iter().enumerate() {
                let m_lo = m.range_ppm.0.min(m.range_ppm.1);
                let m_hi = m.range_ppm.0.max(m.range_ppm.1);
                if m_hi >= lo_ppm - 0.05 && m_lo <= hi_ppm + 0.05 {
                    fitted_multiplets.push(UiRegionMultipletSummary {
                        label: multiplet_letter_id(mi),
                        center_ppm: m.center_ppm,
                        multiplicity: m.label.clone(),
                        couplings_hz: m.j_values_hz(),
                        fwhm_hz: m.peaks.first().and_then(|p| p.fwhm_hz).filter(|&w| w > 0.0),
                        rms_residual: None,
                        r_squared: None,
                        integral: self.detected_multiplet_integrals.get(mi).copied(),
                        fit_model: None,
                    });
                }
            }
        }

        let mut obs_ids = Vec::new();
        let mut res_ids = Vec::new();
        let mut tgt_ids = Vec::new();
        let mut alt_ids = Vec::new();
        if let Some(ref g) = self.evidence_graph {
            for obs in &g.observations {
                let matches_obs = match &obs.anchor {
                    SpectralAnchor::Point1D {
                        ppm,
                        lo_ppm: o_lo,
                        hi_ppm: o_hi,
                    } => {
                        (*ppm >= lo_ppm - 0.05 && *ppm <= hi_ppm + 0.05)
                            || (*o_hi >= lo_ppm && *o_lo <= hi_ppm)
                    }
                    SpectralAnchor::Region1D {
                        lo_ppm: o_lo,
                        hi_ppm: o_hi,
                    } => *o_hi >= lo_ppm && *o_lo <= hi_ppm,
                    SpectralAnchor::CrossPeak2D {
                        f2_ppm,
                        f1_ppm,
                        f2_tol_ppm,
                        f1_tol_ppm,
                    } => {
                        let f2_hit =
                            *f2_ppm + *f2_tol_ppm >= lo_ppm && *f2_ppm - *f2_tol_ppm <= hi_ppm;
                        let f1_hit = match (f1_lo_ppm, f1_hi_ppm) {
                            (Some(fl), Some(fh)) => {
                                *f1_ppm + *f1_tol_ppm >= fl && *f1_ppm - *f1_tol_ppm <= fh
                            }
                            _ => true,
                        };
                        f2_hit && f1_hit
                    }
                };
                if matches_obs {
                    obs_ids.push(obs.id.clone());
                    for rid in &obs.assigned_resonance_ids {
                        if !res_ids.contains(rid) {
                            res_ids.push(rid.clone());
                        }
                    }
                    for r in &g.resonances {
                        if r.observation_ids.contains(&obs.id) && !res_ids.contains(&r.id) {
                            res_ids.push(r.id.clone());
                        }
                    }
                    for (tgt, _) in g.targets_for_observation(&obs.id) {
                        if !tgt_ids.contains(&tgt.id) {
                            tgt_ids.push(tgt.id.clone());
                        }
                    }
                }
            }
            for alt in &g.alternative_sets {
                let hits = alt.candidates.iter().any(|c| {
                    c.pairings.iter().any(|p| {
                        res_ids.contains(&p.resonance_id) || tgt_ids.contains(&p.target_id)
                    })
                });
                if hits && !alt_ids.contains(&alt.id) {
                    alt_ids.push(alt.id.clone());
                }
            }
        }

        let mut sel = UiRegionSelection {
            experiment,
            experiment_label,
            lo_ppm,
            hi_ppm,
            f1_lo_ppm,
            f1_hi_ppm,
            point_count,
            rms_residual,
            max_abs_residual,
            nearby_peaks,
            fitted_multiplets,
            linked_observation_ids: obs_ids,
            linked_resonance_ids: res_ids,
            linked_target_ids: tgt_ids,
            linked_alternative_set_ids: alt_ids,
            summary_markdown: None,
        };
        sel.summary_markdown = Some(sel.build_context_markdown());
        self.status_message = if let (Some(fl), Some(fh)) = (sel.f1_lo_ppm, sel.f1_hi_ppm) {
            format!(
                "Lassoed 2D box F2 {:.3}..{:.3} / F1 {:.1}..{:.1} ppm ({} peaks)",
                sel.lo_ppm,
                sel.hi_ppm,
                fl,
                fh,
                sel.nearby_peaks.len()
            )
        } else {
            format!(
                "Lassoed 1D region {:.3}..{:.3} ppm ({} peaks, {} multiplets)",
                sel.lo_ppm,
                sel.hi_ppm,
                sel.nearby_peaks.len(),
                sel.fitted_multiplets.len()
            )
        };
        self.active_region_selection = Some(sel);
        self.active_region_selection.as_ref().unwrap()
    }

    /// Zoom both X-view and Y-scale cleanly onto fitted signal `sig_idx`.
    pub fn zoom_to_signal(&mut self, sig_idx: usize) {
        self.selected_signal_idx = Some(sig_idx);
        let Some(sig) = self.fitted_signals.get(sig_idx).cloned() else {
            return;
        };
        let span = (sig.hi_ppm - sig.lo_ppm).abs().max(0.05);
        let pad = (span * 0.22).clamp(0.03, 0.12);
        let (mut z_lo, mut z_hi) = (sig.lo_ppm - pad, sig.hi_ppm + pad);
        if let Some((g_lo, g_hi)) = self.global_ppm_bounds() {
            z_lo = z_lo.max(g_lo);
            z_hi = z_hi.min(g_hi);
        }
        self.push_zoom_window(z_lo, z_hi);
        self.fit_y_to_region(sig.lo_ppm - 0.5 * pad, sig.hi_ppm + 0.5 * pad);
        self.status_message = format!(
            "Zoomed to signal {} @ {:.3} ppm ({})",
            sig.atom_label, sig.center_ppm, sig.multiplicity
        );
    }

    /// Extract ascending `(ppm_grid, observed)` slice inside `[lo_ppm, hi_ppm]`
    /// from the active 1D trace for quantum-mechanical lineshape fitting.
    pub fn extract_active_trace_window(
        &self,
        lo_ppm: f64,
        hi_ppm: f64,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let ref_idx = self.safe_ref_trace_idx();
        let tr = self.traces.get(ref_idx)?;
        let (a, b) = (lo_ppm.min(hi_ppm), lo_ppm.max(hi_ppm));
        let mut pts: Vec<(f64, f64)> = (0..tr.len())
            .filter_map(|idx| {
                let p = tr.effective_ppm(idx);
                (p >= a && p <= b).then_some((p, tr.effective_intensity(idx)))
            })
            .collect();
        if pts.len() < 5 {
            return None;
        }
        pts.sort_by(|x, y| x.0.total_cmp(&y.0));
        let ppm: Vec<f64> = pts.iter().map(|&(p, _)| p).collect();
        let obs: Vec<f64> = pts.iter().map(|&(_, y)| y).collect();
        Some((ppm, obs))
    }

    /// 1-click QM multiplet refinement of signal `sig_idx` using real molecular H-H topology
    /// when a structure is active, or explicit first-order Pascal multiplet fitting when no
    /// structure is active (`B5`). Automatically updates fitted/residual overlays and dossier state.
    pub fn refine_signal_with_qm(&mut self, sig_idx: usize) -> Result<QmFitResult, String> {
        self.refine_signal_with_qm_inner(sig_idx, true)
    }

    fn refine_signal_with_qm_inner(
        &mut self,
        sig_idx: usize,
        check_structure_guard: bool,
    ) -> Result<QmFitResult, String> {
        if self.active_trace_is_non_1h() {
            return Err(
                "QM multiplet refinement is only available for 1H spectra; switch to a 1H trace first."
                    .to_string(),
            );
        }
        if self.active_trace_does_not_own_signals() {
            let owner_lbl = self.signal_owner_trace_label().unwrap_or("unknown trace");
            return Err(format!(
                "Current signals belong to another 1H page ('{owner_lbl}'); switch to that page or click 2. Predict in Workbench to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
            ));
        }
        if check_structure_guard
            && self.fitted_signals.iter().any(|s| s.qm_refined)
            && !self.active_structure_matches_fit()
        {
            return Err(
                "Current refined fits belong to an earlier structure — restore the original molecule or click 2. Predict in Workbench before refining."
                    .to_string(),
            );
        }
        let Some(sig) = self.fitted_signals.get(sig_idx).cloned() else {
            return Err(format!("Signal index {sig_idx} out of bounds"));
        };
        let obs_mhz = self.active_obs_mhz().max(100.0);
        let center = sig.center_ppm;
        let j_abs_sum: f64 = sig.signed_couplings_hz.iter().map(|j| j.abs()).sum();
        let half_span = ((sig.hi_ppm - sig.lo_ppm) * 0.65)
            .max((j_abs_sum + 18.0) / obs_mhz)
            .max(0.05);
        let lo = sig.lo_ppm.min(center - half_span);
        let hi = sig.hi_ppm.max(center + half_span);

        let lineshape = QmLineshapeConfig {
            fwhm_hz: sig.fwhm_hz.clamp(0.4, 25.0),
            gaussian_fraction: 0.0,
            scale: 1.0,
            baseline_offset: 0.0,
            baseline_slope: 0.0,
        };
        let mut cfg = QmFitConfig {
            fit_shifts: true,
            fit_couplings: true,
            fit_fwhm: true,
            fit_gaussian_fraction: self.qm_custom_fit_gaussian,
            fit_baseline: true,
            try_sign_flips: self.qm_custom_try_sign_flips,
            shift_bounds_ppm: Some((lo, hi)),
            ..QmFitConfig::default()
        };

        type SpinSystemSeed = (QmSpinSystem, Vec<String>, Vec<usize>, Vec<Vec<usize>>);
        struct TopoSpinSeedExt {
            candidates: Vec<SpinSystemSeed>,
            alt_grouped: Option<SpinSystemSeed>,
        }
        let mut topo_spin_system: Option<TopoSpinSeedExt> = None;
        if let Some(ref topo) = self.structure_h_topology {
            let matched_group_id = topo
                .groups
                .iter()
                .find(|g| {
                    !sig.atom_indices.is_empty()
                        && g.atom_indices.iter().any(|a| sig.atom_indices.contains(a))
                })
                .or_else(|| {
                    topo.groups
                        .iter()
                        .min_by(|a, b| {
                            (a.shift_ppm - center)
                                .abs()
                                .total_cmp(&(b.shift_ppm - center).abs())
                        })
                        .filter(|g| (g.shift_ppm - center).abs() <= 0.45)
                })
                .map(|g| g.group_id);

            if let Some(gid) = matched_group_id {
                let mut edges: Vec<&StructureHEdge> = topo
                    .edges
                    .iter()
                    .filter(|e| e.target_group == gid)
                    .collect();
                edges.sort_by(|a, b| {
                    a.heavy_bond_dist
                        .cmp(&b.heavy_bond_dist)
                        .then_with(|| b.est_j_hz.abs().total_cmp(&a.est_j_hz.abs()))
                });

                let mult_lower = sig.multiplicity.trim().to_ascii_lowercase();
                let target_is_singlet = matches!(mult_lower.as_str(), "s" | "br" | "brs")
                    || (edges.is_empty() && sig.signed_couplings_hz.is_empty());

                if target_is_singlet && edges.is_empty() {
                    let sys = QmSpinSystem {
                        spins: vec![QmSpin::new(sig.atom_label.clone(), center)],
                        couplings: Vec::new(),
                        field_mhz: obs_mhz,
                    };
                    topo_spin_system = Some(TopoSpinSeedExt {
                        candidates: vec![(sys, Vec::new(), Vec::new(), Vec::new())],
                        alt_grouped: None,
                    });
                } else if !edges.is_empty() {
                    let mut init_js: Vec<f64> = sig
                        .signed_couplings_hz
                        .iter()
                        .copied()
                        .filter(|j| j.is_finite() && j.abs() > 0.1)
                        .collect();
                    init_js.sort_by(|a, b| b.abs().total_cmp(&a.abs()));

                    let vicinal_single: Vec<&StructureHEdge> = edges
                        .iter()
                        .copied()
                        .filter(|e| {
                            e.heavy_bond_dist == 1 && topo.groups[e.partner_group].n_protons == 1
                        })
                        .collect();
                    let meta_single: Vec<&StructureHEdge> = edges
                        .iter()
                        .copied()
                        .filter(|e| {
                            e.heavy_bond_dist == 2 && topo.groups[e.partner_group].n_protons == 1
                        })
                        .collect();

                    // Group two vicinal 1H partners as equal ONLY when magnetically/symmetry equivalent
                    // (or keep as candidate for BIC model selection vs ungrouped `ddd`).
                    let vicinal_sym_equiv = vicinal_single.len() == 2 && {
                        let p0 = &topo.groups[vicinal_single[0].partner_group];
                        let p1 = &topo.groups[vicinal_single[1].partner_group];
                        (p0.shift_ppm - p1.shift_ppm).abs() <= 0.005
                            && p0.is_aromatic == p1.is_aromatic
                    };

                    let target_n_raw = topo.groups[gid].n_protons.clamp(1, 6);
                    let push_target_spins = |spins: &mut Vec<QmSpin>, n_t: usize| {
                        for t_sub in 0..n_t {
                            if n_t == 1 {
                                spins.push(QmSpin::new(sig.atom_label.clone(), center));
                            } else {
                                spins.push(
                                    QmSpin::new(
                                        format!("{}#{}", sig.atom_label, t_sub + 1),
                                        center,
                                    )
                                    .with_shift_group(0),
                                );
                            }
                        }
                    };

                    let push_partner_partner_fixed =
                        |partner_slots: &[(usize, usize, usize)],
                         couplings: &mut Vec<QmCoupling>| {
                            for (i, &(ga, start_a, n_a)) in partner_slots.iter().enumerate() {
                                for &(gb, start_b, n_b) in partner_slots.iter().skip(i + 1) {
                                    if ga == gb {
                                        continue;
                                    }
                                    if let Some(edge) = topo
                                        .edges
                                        .iter()
                                        .find(|e| e.target_group == ga && e.partner_group == gb)
                                    {
                                        let j_pp = self
                                            .lookup_pair_j(
                                                &topo.groups[ga].atom_indices,
                                                &topo.groups[gb].atom_indices,
                                            )
                                            .unwrap_or(edge.est_j_hz);
                                        if j_pp.is_finite() && j_pp.abs() > 0.05 {
                                            for sa in start_a..(start_a + n_a) {
                                                for sb in start_b..(start_b + n_b) {
                                                    couplings.push(
                                                        QmCoupling::new(sa, sb, j_pp)
                                                            .with_fixed(true),
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        };

                    let build_grouped_vicinal = || -> SpinSystemSeed {
                        let n_partners_g = 2usize + usize::from(!meta_single.is_empty());
                        let n_t = if target_n_raw + n_partners_g <= MAX_QM_SPINS {
                            target_n_raw
                        } else {
                            1
                        };
                        let mut spins = Vec::with_capacity(n_t + n_partners_g);
                        push_target_spins(&mut spins, n_t);
                        let mut couplings = Vec::new();
                        let mut group_labels = Vec::new();
                        let mut group_counts = Vec::new();
                        let mut group_atoms = Vec::new();

                        let j_t = init_js
                            .first()
                            .copied()
                            .unwrap_or(vicinal_single[0].est_j_hz);
                        let p0 = &topo.groups[vicinal_single[0].partner_group];
                        let p1 = &topo.groups[vicinal_single[1].partner_group];
                        let inside0 =
                            p0.shift_ppm >= sig.lo_ppm - 0.01 && p0.shift_ppm <= sig.hi_ppm + 0.01;
                        let inside1 =
                            p1.shift_ppm >= sig.lo_ppm - 0.01 && p1.shift_ppm <= sig.hi_ppm + 0.01;
                        let idx0 = spins.len();
                        spins.push(if inside0 {
                            QmSpin::new(p0.label.clone(), p0.shift_ppm)
                        } else {
                            QmSpin::fixed_active(p0.label.clone(), p0.shift_ppm)
                        });
                        let idx1 = spins.len();
                        spins.push(if inside1 {
                            QmSpin::new(p1.label.clone(), p1.shift_ppm)
                        } else {
                            QmSpin::fixed_active(p1.label.clone(), p1.shift_ppm)
                        });
                        for t_idx in 0..n_t {
                            couplings.push(QmCoupling::new(t_idx, idx0, j_t).with_group(0));
                            couplings.push(QmCoupling::new(t_idx, idx1, j_t).with_group(0));
                        }
                        group_labels.push(format!("{}/{}", p0.label, p1.label));
                        group_counts.push(2usize);
                        let mut combined_atoms = p0.atom_indices.clone();
                        combined_atoms.extend_from_slice(&p1.atom_indices);
                        group_atoms.push(combined_atoms);

                        let mut partner_slots = vec![
                            (vicinal_single[0].partner_group, idx0, 1usize),
                            (vicinal_single[1].partner_group, idx1, 1usize),
                        ];

                        if let Some(m_edge) = meta_single.first() {
                            let pm = &topo.groups[m_edge.partner_group];
                            let j_d = init_js
                                .iter()
                                .copied()
                                .find(|j| j.abs() < 4.0)
                                .unwrap_or(m_edge.est_j_hz);
                            let inside_m = pm.shift_ppm >= sig.lo_ppm - 0.01
                                && pm.shift_ppm <= sig.hi_ppm + 0.01;
                            let idx_m = spins.len();
                            spins.push(if inside_m {
                                QmSpin::new(pm.label.clone(), pm.shift_ppm)
                            } else {
                                QmSpin::fixed_active(pm.label.clone(), pm.shift_ppm)
                            });
                            for t_idx in 0..n_t {
                                couplings.push(QmCoupling::new(t_idx, idx_m, j_d).with_group(1));
                            }
                            group_labels.push(pm.label.clone());
                            group_counts.push(1usize);
                            group_atoms.push(pm.atom_indices.clone());
                            partner_slots.push((m_edge.partner_group, idx_m, 1usize));
                        }
                        push_partner_partner_fixed(&partner_slots, &mut couplings);
                        (
                            QmSpinSystem {
                                spins,
                                couplings,
                                field_mhz: obs_mhz,
                            },
                            group_labels,
                            group_counts,
                            group_atoms,
                        )
                    };

                    let build_ungrouped = |vic_js: &[f64]| -> SpinSystemSeed {
                        let first_partner_n = edges
                            .first()
                            .map(|e| topo.groups[e.partner_group].n_protons)
                            .unwrap_or(0);
                        let n_t =
                            if target_n_raw > 1 && target_n_raw + first_partner_n <= MAX_QM_SPINS {
                                target_n_raw
                            } else {
                                1
                            };
                        let spin_cap = if n_t > 1 { MAX_QM_SPINS } else { 8 };
                        let mut spins = Vec::with_capacity(n_t + 4);
                        push_target_spins(&mut spins, n_t);
                        let mut couplings = Vec::new();
                        let mut group_labels = Vec::new();
                        let mut group_counts = Vec::new();
                        let mut group_atoms = Vec::new();

                        let meta_js: Vec<f64> =
                            init_js.iter().copied().filter(|j| j.abs() < 4.0).collect();
                        let mut vic_cursor = 0usize;
                        let mut other_ortho_cursor = vicinal_single.len();
                        let mut meta_cursor = 0usize;
                        let mut partner_slots: Vec<(usize, usize, usize)> = Vec::new();

                        for edge in &edges {
                            let partner = &topo.groups[edge.partner_group];
                            if spins.len() + partner.n_protons > spin_cap {
                                continue;
                            }
                            let grp_id = group_labels.len();
                            let j_guess = if edge.heavy_bond_dist == 1 && partner.n_protons == 1 {
                                let jv = vic_js.get(vic_cursor).copied().unwrap_or(edge.est_j_hz);
                                vic_cursor += 1;
                                jv
                            } else if edge.heavy_bond_dist == 1 {
                                let jv = init_js
                                    .iter()
                                    .copied()
                                    .filter(|j| j.abs() >= 4.0)
                                    .nth(other_ortho_cursor)
                                    .unwrap_or(edge.est_j_hz);
                                other_ortho_cursor += 1;
                                jv
                            } else if let Some(&j_m) = meta_js.get(meta_cursor) {
                                meta_cursor += 1;
                                j_m
                            } else {
                                meta_cursor += 1;
                                edge.est_j_hz
                            };
                            let inside_win = partner.shift_ppm >= sig.lo_ppm - 0.01
                                && partner.shift_ppm <= sig.hi_ppm + 0.01;
                            let p_start = spins.len();
                            for p_sub in 0..partner.n_protons {
                                let p_lbl = if partner.n_protons == 1 {
                                    partner.label.clone()
                                } else {
                                    format!("{}_{}", partner.label, p_sub + 1)
                                };
                                let p_spin = if inside_win && partner.n_protons == 1 {
                                    QmSpin::new(p_lbl, partner.shift_ppm)
                                } else {
                                    QmSpin::fixed_active(p_lbl, partner.shift_ppm)
                                };
                                let p_idx = spins.len();
                                spins.push(p_spin);
                                for t_idx in 0..n_t {
                                    couplings.push(
                                        QmCoupling::new(t_idx, p_idx, j_guess).with_group(grp_id),
                                    );
                                }
                            }
                            partner_slots.push((edge.partner_group, p_start, partner.n_protons));
                            group_labels.push(partner.label.clone());
                            group_counts.push(partner.n_protons);
                            group_atoms.push(partner.atom_indices.clone());
                        }
                        push_partner_partner_fixed(&partner_slots, &mut couplings);
                        (
                            QmSpinSystem {
                                spins,
                                couplings,
                                field_mhz: obs_mhz,
                            },
                            group_labels,
                            group_counts,
                            group_atoms,
                        )
                    };

                    let build_vicinal_seed_candidates = || -> Vec<Vec<f64>> {
                        let k = vicinal_single.len();
                        if k == 0 {
                            return vec![Vec::new()];
                        }
                        let ortho_js: Vec<f64> =
                            init_js.iter().copied().filter(|j| j.abs() >= 4.0).collect();
                        let mut base: Vec<f64> = if k == 2 && ortho_js.len() == 1 {
                            let j0 = ortho_js[0];
                            let s = if j0 < 0.0 { -1.0 } else { 1.0 };
                            vec![j0 + 0.45 * s, (j0.abs() - 0.45).max(1.0) * s]
                        } else {
                            (0..k)
                                .map(|i| {
                                    ortho_js
                                        .get(i)
                                        .copied()
                                        .unwrap_or(vicinal_single[i].est_j_hz)
                                })
                                .collect()
                        };
                        let mut cands: Vec<Vec<f64>> = Vec::new();
                        let mut push_unique = |cand: Vec<f64>| {
                            let dup = cands.iter().any(|prev| {
                                prev.iter()
                                    .zip(cand.iter())
                                    .all(|(a, b)| (a - b).abs() < 0.05)
                            });
                            if !dup {
                                cands.push(cand);
                            }
                        };

                        if !vicinal_sym_equiv && k == 2 {
                            push_unique(base.clone());
                            push_unique(vec![base[1], base[0]]);
                            if (base[0] - base[1]).abs() < 0.45 {
                                let avg = 0.5 * (base[0].abs() + base[1].abs());
                                let hi_s = avg + 0.55;
                                let lo_s = (avg - 0.55).max(1.0);
                                push_unique(vec![hi_s, lo_s]);
                                push_unique(vec![lo_s, hi_s]);
                            }
                        } else if !vicinal_sym_equiv && k == 3 {
                            let perms = [
                                [0usize, 1, 2],
                                [0, 2, 1],
                                [1, 0, 2],
                                [1, 2, 0],
                                [2, 0, 1],
                                [2, 1, 0],
                            ];
                            for p in perms {
                                push_unique(vec![base[p[0]], base[p[1]], base[p[2]]]);
                            }
                        } else {
                            push_unique(base.clone());
                        }

                        // Seed from any already-refined partner signals for fast reciprocity alignment (`B8`)
                        let mut recip_seed = base.clone();
                        let mut any_recip = false;
                        for (vi, edge) in vicinal_single.iter().enumerate() {
                            let p_atoms = &topo.groups[edge.partner_group].atom_indices;
                            if let Some(j_recip) = self.lookup_reciprocal_j(p_atoms, &sig) {
                                recip_seed[vi] = j_recip;
                                any_recip = true;
                            }
                        }
                        if any_recip {
                            if !vicinal_sym_equiv && k == 2 {
                                if (recip_seed[0] - recip_seed[1]).abs() < 0.05 {
                                    recip_seed[1] = if (base[0] - recip_seed[0]).abs()
                                        > (base[1] - recip_seed[0]).abs()
                                    {
                                        base[0]
                                    } else {
                                        base[1]
                                    };
                                }
                                let rev = vec![recip_seed[1], recip_seed[0]];
                                push_unique(recip_seed);
                                push_unique(rev);
                            } else {
                                push_unique(recip_seed);
                            }
                        }
                        base.clear();
                        cands
                    };

                    let candidates: Vec<SpinSystemSeed> = if vicinal_sym_equiv {
                        vec![build_grouped_vicinal()]
                    } else {
                        build_vicinal_seed_candidates()
                            .into_iter()
                            .map(|js| build_ungrouped(&js))
                            .collect()
                    };
                    let alt_grouped = (!vicinal_sym_equiv && vicinal_single.len() == 2)
                        .then(build_grouped_vicinal);
                    topo_spin_system = Some(TopoSpinSeedExt {
                        candidates,
                        alt_grouped,
                    });
                }
            }
        }

        if let Some(seed_bundle) = topo_spin_system {
            let candidates = seed_bundle.candidates;
            let alt_grouped = seed_bundle.alt_grouped;
            let first_cands_couplings_empty = candidates
                .first()
                .map(|c| c.0.couplings.is_empty())
                .unwrap_or(true);
            if first_cands_couplings_empty {
                cfg.fit_couplings = false;
            }
            let win_lo = sig.lo_ppm.min(lo).min(sig.center_ppm - 0.03);
            let win_hi = sig.hi_ppm.max(hi).max(sig.center_ppm + 0.03);
            let (win_ppm, win_obs) = self
                .extract_active_trace_window(win_lo, win_hi)
                .ok_or_else(|| "Insufficient 1D samples in signal window for QM fit".to_string())?;

            let count_free_params = |sys: &QmSpinSystem| -> usize {
                let n_shifts = sys
                    .spins
                    .iter()
                    .filter(|s| s.active && !s.fixed_shift)
                    .count();
                let mut grp_ids = std::collections::BTreeSet::new();
                let mut ungrouped_c = 0usize;
                for c in &sys.couplings {
                    if c.fixed {
                        continue;
                    }
                    if let Some(g) = c.coupling_group {
                        grp_ids.insert(g);
                    } else {
                        ungrouped_c += 1;
                    }
                }
                n_shifts + grp_ids.len() + ungrouped_c + 4
            };
            let n_pts = (win_ppm.len().max(1)) as f64;
            let bic_score = |r: &QmFitResult, sys: &QmSpinSystem| -> f64 {
                let rss_over_n = (r.rms_residual * r.rms_residual).max(1e-24);
                let k = count_free_params(sys) as f64;
                n_pts * rss_over_n.ln() + k * n_pts.ln()
            };

            struct BestSpinFit {
                res: QmFitResult,
                seed: SpinSystemSeed,
            }
            let mut best_fit: Option<BestSpinFit> = None;
            let mut last_err: Option<String> = None;
            for cand_seed in candidates {
                match fit_qm_multiplet(&win_ppm, &win_obs, &cand_seed.0, &lineshape, &cfg) {
                    Ok(cand_res) => {
                        let take = match &best_fit {
                            None => true,
                            Some(prev) => {
                                cand_res.rms_residual.is_finite()
                                    && cand_res.r_squared.is_finite()
                                    && cand_res.rms_residual < prev.res.rms_residual
                            }
                        };
                        if take {
                            best_fit = Some(BestSpinFit {
                                res: cand_res,
                                seed: cand_seed,
                            });
                        }
                    }
                    Err(e) => {
                        last_err = Some(e.to_string());
                    }
                }
            }
            let BestSpinFit {
                res: mut best_res,
                seed: (best_sys, mut best_labels, mut best_counts, mut best_atoms),
            } = best_fit
                .ok_or_else(|| last_err.unwrap_or_else(|| "QM multiplet fit failed".to_string()))?;
            let best_bic = bic_score(&best_res, &best_sys);

            if let Some((grp_sys, grp_l, grp_c, grp_a)) = alt_grouped {
                if let Ok(grp_res) =
                    fit_qm_multiplet(&win_ppm, &win_obs, &grp_sys, &lineshape, &cfg)
                {
                    let grp_bic = bic_score(&grp_res, &grp_sys);
                    if grp_res.r_squared.is_finite() && grp_bic < best_bic {
                        best_res = grp_res;
                        best_labels = grp_l;
                        best_counts = grp_c;
                        best_atoms = grp_a;
                    }
                }
            }

            self.apply_fit_result_to_signal(sig_idx, &sig, win_lo, win_hi, &win_ppm, &best_res);
            if let Some(target_sig) = self.fitted_signals.get_mut(sig_idx) {
                if !best_labels.is_empty()
                    && best_labels.len() == target_sig.signed_couplings_hz.len()
                {
                    target_sig.coupling_labels = best_labels;
                    target_sig.coupling_multiplicity_n = best_counts;
                    target_sig.coupling_partner_atoms = best_atoms;
                }
            }
            self.refresh_coupling_reciprocity_warnings();
            return Ok(best_res);
        }

        self.fit_first_order_in_window(sig_idx, lineshape, cfg)
    }

    /// Refine every signal in `fitted_signals`, then resolve any reciprocal J-coupling
    /// partner assignments where `|J(A,B)| - |J(B,A)| > 0.05` Hz (`B8`).
    pub fn refine_all_signals_with_qm(&mut self) -> usize {
        if self.active_trace_is_non_1h() {
            self.status_message =
                "QM multiplet refinement is only available for 1H spectra; switch to a 1H trace first."
                    .to_string();
            return 0;
        }
        if self.active_trace_does_not_own_signals() {
            let owner_lbl = self
                .signal_owner_trace_label()
                .unwrap_or("unknown trace")
                .to_string();
            self.status_message = format!(
                "Current signals belong to another 1H page ('{owner_lbl}'); switch to that page or click 2. Predict in Workbench to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
            );
            return 0;
        }
        if self.fitted_signals.iter().any(|s| s.qm_refined) && !self.active_structure_matches_fit()
        {
            self.status_message =
                "Current refined fits belong to an earlier structure — restore the original molecule or click 2. Predict in Workbench before refining."
                    .to_string();
            return 0;
        }
        let total_sigs = self.fitted_signals.len();
        let mut ok_count = 0usize;
        let mut refused_count = 0usize;
        for i in 0..total_sigs {
            match self.refine_signal_with_qm_inner(i, false) {
                Ok(_) => ok_count += 1,
                Err(_) => refused_count += 1,
            }
        }
        self.check_and_resolve_coupling_reciprocity();

        // Pass 2: if any signal uses fixed partner-partner background couplings whose initial
        // estimate differed from the now-refined mutual coupling (or left RMS/sigma > 1.5),
        // re-refine it once so results are independent of signal ordering (`F15`).
        let to_refit: Vec<usize> = (0..self.fitted_signals.len())
            .filter(|&i| {
                let sig = &self.fitted_signals[i];
                let Some(ref fit) = sig.last_qm_fit else {
                    return false;
                };
                let fixed_couplings: Vec<QmCoupling> = fit
                    .fitted_system
                    .couplings
                    .iter()
                    .copied()
                    .filter(|c| c.fixed)
                    .collect();
                if fixed_couplings.is_empty() {
                    return false;
                }
                if sig.rms_over_sigma.is_some_and(|r| r > 1.5) {
                    return true;
                }
                let find_atoms_near = |ppm: f64| -> Option<&[usize]> {
                    self.fitted_signals
                        .iter()
                        .filter(|s| !s.atom_indices.is_empty())
                        .min_by(|a, b| {
                            (a.center_ppm - ppm)
                                .abs()
                                .total_cmp(&(b.center_ppm - ppm).abs())
                        })
                        .filter(|s| (s.center_ppm - ppm).abs() <= 0.10)
                        .map(|s| s.atom_indices.as_slice())
                };
                fixed_couplings.iter().any(|c| {
                    let Some(sa) = fit.fitted_system.spins.get(c.spin_i) else {
                        return false;
                    };
                    let Some(sb) = fit.fitted_system.spins.get(c.spin_j) else {
                        return false;
                    };
                    let (Some(aa), Some(ab)) =
                        (find_atoms_near(sa.shift_ppm), find_atoms_near(sb.shift_ppm))
                    else {
                        return false;
                    };
                    self.lookup_pair_j(aa, ab)
                        .is_some_and(|j_now| (j_now.abs() - c.j_hz.abs()).abs() > 0.05)
                })
            })
            .collect();
        let any_refit = !to_refit.is_empty();
        for i in to_refit {
            let _ = self.refine_signal_with_qm_inner(i, false);
        }
        if any_refit {
            self.check_and_resolve_coupling_reciprocity();
        }
        if refused_count > 0 {
            self.status_message = format!(
                "Refined {ok_count}/{total_sigs} signals ({refused_count} refused/failed)."
            );
        }
        ok_count
    }

    /// Fit the entire active molecule's coupled 1H spin network (`>10` spins supported) using
    /// `nmr_core::qm_whole_mol::fit_whole_molecule_1d` with weak-coupling cluster partitioning,
    /// molecular symmetry constraints, and solvent nuisance handling.
    ///
    /// Updates the global fitted/residual traces, per-signal fitted shifts/couplings/R^2/RMS/sigma,
    /// residual audit, and surfaces cluster count & overall masked `R^2` in status/toast.
    /// Returns the number of `fitted_signals` updated.
    pub fn refine_whole_molecule_with_qm(&mut self) -> Result<usize, String> {
        if self.active_trace_is_non_1h() {
            return Err(
                "Whole-molecule QM refinement is only available for 1H spectra; switch to a 1H trace first."
                    .to_string(),
            );
        }
        if self.active_trace_does_not_own_signals() {
            let owner_lbl = self.signal_owner_trace_label().unwrap_or("unknown trace");
            return Err(format!(
                "Current signals belong to another 1H page ('{owner_lbl}'); switch to that page or click 2. Predict in Workbench to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
            ));
        }
        if self.fitted_signals.iter().any(|s| s.qm_refined) && !self.active_structure_matches_fit()
        {
            return Err(
                "Current refined fits belong to an earlier structure — restore the original molecule or click 2. Predict in Workbench before refining."
                    .to_string(),
            );
        }
        let ref_idx = self.safe_ref_trace_idx();
        let Some(tr) = self.traces.get(ref_idx) else {
            return Err("No active 1D trace loaded for whole-molecule QM fit".to_string());
        };
        if tr.len() < 5 {
            return Err("Active 1D trace must contain at least 5 samples".to_string());
        }
        let topo = self.structure_h_topology.clone().ok_or_else(|| {
            "Whole-molecule QM fit requires an active molecular structure with 1H topology"
                .to_string()
        })?;
        if topo.groups.is_empty() {
            return Err("Active molecular structure has no proton spin groups".to_string());
        }

        let obs_mhz = self.active_obs_mhz().max(100.0);
        let (_, _, _, solv_opt) = self.active_report_metadata();

        // Extract finite spectrum bins sorted strictly ascending for `fit_whole_molecule_1d`.
        let raw_len = tr.len();
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(raw_len);
        for i in 0..raw_len {
            let p = tr.effective_ppm(i);
            let y = tr.effective_intensity(i);
            if p.is_finite() && y.is_finite() {
                pairs.push((p, y));
            }
        }
        if pairs.len() < 5 {
            return Err("Active 1D trace has fewer than 5 finite samples".to_string());
        }
        let orig_descending = pairs
            .first()
            .is_some_and(|a| pairs.last().is_some_and(|b| a.0 > b.0));
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ppm_asc: Vec<f64> = Vec::with_capacity(pairs.len());
        let mut obs_asc: Vec<f64> = Vec::with_capacity(pairs.len());
        for (p, y) in pairs {
            if ppm_asc.last().is_none_or(|&prev| p > prev + 1e-12) {
                ppm_asc.push(p);
                obs_asc.push(y);
            }
        }
        if ppm_asc.len() < 5 {
            return Err("Active 1D trace ppm axis has fewer than 5 unique points".to_string());
        }

        // Match each topology group to an existing signal (if any) to seed shifts/couplings.
        let match_group_for_sig = |sig: &FittedSignalRecord| -> Option<usize> {
            topo.groups
                .iter()
                .find(|g| {
                    !sig.atom_indices.is_empty()
                        && g.atom_indices.iter().any(|a| sig.atom_indices.contains(a))
                })
                .or_else(|| {
                    topo.groups
                        .iter()
                        .min_by(|a, b| {
                            (a.shift_ppm - sig.center_ppm)
                                .abs()
                                .total_cmp(&(b.shift_ppm - sig.center_ppm).abs())
                        })
                        .filter(|g| (g.shift_ppm - sig.center_ppm).abs() <= 0.45)
                })
                .map(|g| g.group_id)
        };
        let mut group_to_sig: Vec<Option<usize>> = vec![None; topo.groups.len()];
        for (si, sig) in self.fitted_signals.iter().enumerate() {
            if let Some(gid) = match_group_for_sig(sig) {
                if gid < group_to_sig.len() && group_to_sig[gid].is_none() {
                    group_to_sig[gid] = Some(si);
                }
            }
        }

        // Resolve optional molecular `SymmetryConstraintMap` for orbit tying and geminal topicity.
        let fallback_mol: Option<Molecule> = if self.active_structure_molecule.is_none() {
            self.active_octet_smiles_hint
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(|s| parse_smiles(s).ok())
        } else {
            None
        };
        let sym_map: Option<SymmetryConstraintMap> = self
            .active_structure_molecule
            .as_ref()
            .or(fallback_mol.as_ref())
            .and_then(|mol| build_symmetry_constraint_map(mol).ok());

        // Expand proton groups into individual spin-1/2 nuclei and track spin -> mol atom map.
        let mut spins: Vec<QmSpin> = Vec::new();
        let mut spin_to_mol_atom: Vec<usize> = Vec::new();
        let mut group_spin_indices: Vec<Vec<usize>> = vec![Vec::new(); topo.groups.len()];
        let mut spin_to_group: Vec<usize> = Vec::new();
        let mut has_full_atom_map = sym_map.is_some();

        for (gid, grp) in topo.groups.iter().enumerate() {
            let n_h = grp.n_protons.clamp(1, 9);
            let init_shift = group_to_sig
                .get(gid)
                .and_then(|&o| o)
                .and_then(|si| self.fitted_signals.get(si))
                .map(|s| s.center_ppm)
                .filter(|v| v.is_finite())
                .unwrap_or(grp.shift_ppm);
            if !init_shift.is_finite() {
                continue;
            }
            for sub in 0..n_h {
                let lbl = if n_h == 1 {
                    grp.label.clone()
                } else {
                    format!("{}#{}", grp.label, sub + 1)
                };
                let mut sp = QmSpin::new(lbl, init_shift);
                if n_h > 1 {
                    sp = sp.with_shift_group(gid);
                }
                let si = spins.len();
                spins.push(sp);
                group_spin_indices[gid].push(si);
                spin_to_group.push(gid);

                if let Some(ref sym) = sym_map {
                    if grp.atom_indices.is_empty() {
                        has_full_atom_map = false;
                    } else {
                        let a_idx = if grp.atom_indices.len() == n_h {
                            grp.atom_indices[sub]
                        } else if n_h % grp.atom_indices.len() == 0 {
                            let per_atom = n_h / grp.atom_indices.len();
                            grp.atom_indices[sub / per_atom]
                        } else {
                            grp.atom_indices[sub % grp.atom_indices.len()]
                        };
                        if a_idx < sym.num_mol_atoms {
                            spin_to_mol_atom.push(a_idx);
                        } else {
                            has_full_atom_map = false;
                        }
                    }
                }
            }
        }
        if spins.is_empty() {
            return Err("No valid finite-shift spins found in active structure".to_string());
        }
        let use_sym = sym_map
            .as_ref()
            .filter(|_| has_full_atom_map && spin_to_mol_atom.len() == spins.len());
        let use_s2a = use_sym.map(|_| spin_to_mol_atom.as_slice());

        // Build unique inter-group scalar couplings from topology edges + existing fit seeds.
        let mut couplings: Vec<QmCoupling> = Vec::new();
        let mut seen_group_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        let mut seen_spin_pairs: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        let mut next_coup_grp = 0usize;
        for edge in &topo.edges {
            if edge.target_group >= topo.groups.len() || edge.partner_group >= topo.groups.len() {
                continue;
            }
            let (ga, gb) = if edge.target_group < edge.partner_group {
                (edge.target_group, edge.partner_group)
            } else {
                (edge.partner_group, edge.target_group)
            };
            if ga == gb || !seen_group_pairs.insert((ga, gb)) {
                continue;
            }
            let g_a = &topo.groups[ga];
            let g_b = &topo.groups[gb];
            let j_seed = self
                .lookup_pair_j(&g_a.atom_indices, &g_b.atom_indices)
                .filter(|j| j.is_finite() && j.abs() > 0.05)
                .unwrap_or(edge.est_j_hz);
            if !j_seed.is_finite() || j_seed.abs() <= 0.05 {
                continue;
            }
            let grp_id = next_coup_grp;
            next_coup_grp += 1;
            for &sa in &group_spin_indices[ga] {
                for &sb in &group_spin_indices[gb] {
                    let (i_lo, i_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
                    if i_lo != i_hi && seen_spin_pairs.insert((i_lo, i_hi)) {
                        let mut c = QmCoupling::new(i_lo, i_hi, j_seed);
                        // Let `SymmetryConstraintMap` govern coupling orbits when available so
                        // diastereotopic geminal protons remain untied; tie by group otherwise.
                        if use_sym.is_none() {
                            c = c.with_group(grp_id);
                        }
                        couplings.push(c);
                    }
                }
            }
        }

        let initial_sys = QmSpinSystem {
            spins,
            couplings,
            field_mhz: obs_mhz,
        };
        let mut fwhms: Vec<f64> = self
            .fitted_signals
            .iter()
            .map(|s| s.fwhm_hz)
            .filter(|w| w.is_finite() && *w > 0.1)
            .collect();
        fwhms.sort_by(|a, b| a.total_cmp(b));
        let init_fwhm = fwhms
            .get(fwhms.len() / 2)
            .copied()
            .unwrap_or(1.2)
            .clamp(0.4, 10.0);
        let init_ls = QmLineshapeConfig {
            fwhm_hz: init_fwhm,
            gaussian_fraction: 0.0,
            scale: 1.0,
            baseline_offset: 0.0,
            baseline_slope: 0.0,
        };

        let mut cfg = WholeMolFitConfig {
            partition: WholeMolPartitionConfig {
                keep_connected_components_up_to: 6,
                ..WholeMolPartitionConfig::default()
            },
            continuation: ContinuationSchedule::default(),
            nuisance_mask: NuisanceMaskConfig {
                solvent: solv_opt,
                mask_known_solvents: true,
                fit_overlapping_known_solvents: true,
                mask_unmodeled_singlets: false,
                ..NuisanceMaskConfig::default()
            },
            apply_nuisance_mask: true,
            fit_per_cluster_fwhm: true,
            ..WholeMolFitConfig::default()
        };
        cfg.fit.fit_fwhm = true;
        cfg.fit.fit_baseline = true;
        cfg.fit.fit_gaussian_fraction = self.qm_custom_fit_gaussian;
        cfg.fit.try_sign_flips = self.qm_custom_try_sign_flips;
        cfg.fit.assess_sign_identifiability = false;

        let report = fit_whole_molecule_1d(
            &ppm_asc,
            &obs_asc,
            &initial_sys,
            &init_ls,
            use_sym,
            use_s2a,
            &cfg,
        )
        .map_err(|e| e.to_string())?;

        let all_transitions =
            simulate_partitioned_transitions(&report.partition, &cfg.partition, 1e-6)
                .unwrap_or_default();

        self.push_undo_snapshot("Whole-Mol QM fit");
        self.show_fitted_trace = true;
        self.show_residual_trace = true;

        // Compute masked (r2, rms) helper for local signal windows.
        let masked_stats = |obs_s: &[f64], fit_s: &[f64], w_s: &[f64]| -> (f64, f64) {
            let mut w_sum = 0.0_f64;
            let mut wy_sum = 0.0_f64;
            for (&y, &w) in obs_s.iter().zip(w_s.iter()) {
                if w > 0.0 {
                    w_sum += w;
                    wy_sum += w * y;
                }
            }
            if w_sum <= 1e-18 {
                return (1.0, 0.0);
            }
            let mean = wy_sum / w_sum;
            let mut sst = 0.0_f64;
            let mut sse = 0.0_f64;
            for ((&y, &p), &w) in obs_s.iter().zip(fit_s.iter()).zip(w_s.iter()) {
                if w > 0.0 {
                    let dy = y - mean;
                    let dr = p - y;
                    sst += w * dy * dy;
                    sse += w * dr * dr;
                }
            }
            let rms = (sse / w_sum).sqrt();
            let r2 = if sst > 1e-18 {
                (1.0 - sse / sst).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            (r2, rms)
        };

        let n_clusters = report.partition.clusters.len();
        let n_spins = report.fitted_system.spins.len();
        let conv_note = format!(
            "Whole-molecule partitioned QM fit ({n_spins} spins, {n_clusters} clusters; per-signal sign Δχ² not tested)"
        );
        let mut updated_count = 0usize;
        let mut kept_better_count = 0usize;

        for sig_idx in 0..self.fitted_signals.len() {
            let sig_snap = self.fitted_signals[sig_idx].clone();
            let Some(gid) = match_group_for_sig(&sig_snap) else {
                continue;
            };
            if gid >= group_spin_indices.len() || group_spin_indices[gid].is_empty() {
                continue;
            }
            let t_spins = &group_spin_indices[gid];
            let new_center_ppm = t_spins
                .iter()
                .map(|&si| report.fitted_system.spins[si].shift_ppm)
                .sum::<f64>()
                / (t_spins.len() as f64);

            // Group fitted couplings touching `t_spins` by partner group ID.
            let mut partner_map: std::collections::BTreeMap<usize, Vec<f64>> =
                std::collections::BTreeMap::new();
            let mut partner_set_order: Vec<usize> = Vec::new();
            for c in &report.fitted_system.couplings {
                let ga = spin_to_group[c.spin_i];
                let gb = spin_to_group[c.spin_j];
                let partner_g = if ga == gid && gb != gid {
                    Some(gb)
                } else if gb == gid && ga != gid {
                    Some(ga)
                } else {
                    None
                };
                if let Some(pg) = partner_g {
                    partner_map.entry(pg).or_default().push(c.j_hz);
                    if !partner_set_order.contains(&pg) {
                        partner_set_order.push(pg);
                    }
                }
            }
            let mut grouped_entries: Vec<(usize, f64, usize, String, Vec<usize>)> =
                partner_set_order
                    .into_iter()
                    .filter_map(|pg| {
                        let js = partner_map.get(&pg)?;
                        if js.is_empty() {
                            return None;
                        }
                        let avg_j = js.iter().sum::<f64>() / (js.len() as f64);
                        if !avg_j.is_finite() || avg_j.abs() <= 0.05 {
                            return None;
                        }
                        let p_grp = &topo.groups[pg];
                        let n_eq = group_spin_indices[pg].len().max(1);
                        Some((
                            pg,
                            avg_j,
                            n_eq,
                            p_grp.label.clone(),
                            p_grp.atom_indices.clone(),
                        ))
                    })
                    .collect();
            grouped_entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));

            // Build compact local `QmSpinSystem` snapshot for dossier/UI inspection & Stage B polish.
            let mut local_spins = Vec::new();
            let mut global_to_local: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for &gi in t_spins {
                let sp = &report.fitted_system.spins[gi];
                let mut lsp = QmSpin::new(sp.label.clone(), sp.shift_ppm);
                if t_spins.len() > 1 {
                    lsp = lsp.with_shift_group(0);
                }
                global_to_local.insert(gi, local_spins.len());
                local_spins.push(lsp);
            }
            for &(pg, _, _, _, _) in &grouped_entries {
                for &gi in &group_spin_indices[pg] {
                    let sp = &report.fitted_system.spins[gi];
                    global_to_local.insert(gi, local_spins.len());
                    local_spins.push(QmSpin::fixed_active(sp.label.clone(), sp.shift_ppm));
                }
            }
            let mut local_couplings = Vec::new();
            for (cg_idx, &(pg, avg_j, _, _, _)) in grouped_entries.iter().enumerate() {
                for &gt in t_spins {
                    for &gp in &group_spin_indices[pg] {
                        let (la, lb) = (global_to_local[&gt], global_to_local[&gp]);
                        let (i_lo, i_hi) = if la < lb { (la, lb) } else { (lb, la) };
                        local_couplings.push(QmCoupling::new(i_lo, i_hi, avg_j).with_group(cg_idx));
                    }
                }
            }
            for c in &report.fitted_system.couplings {
                let ga = spin_to_group[c.spin_i];
                let gb = spin_to_group[c.spin_j];
                if ga != gid && gb != gid {
                    if let (Some(&la), Some(&lb)) = (
                        global_to_local.get(&c.spin_i),
                        global_to_local.get(&c.spin_j),
                    ) {
                        let (i_lo, i_hi) = if la < lb { (la, lb) } else { (lb, la) };
                        local_couplings.push(QmCoupling::new(i_lo, i_hi, c.j_hz).with_fixed(true));
                    }
                }
            }

            let w_lo = sig_snap.lo_ppm.min(new_center_ppm - 0.03);
            let w_hi = sig_snap.hi_ppm.max(new_center_ppm + 0.03);
            let mut win_ppm = Vec::new();
            let mut win_obs = Vec::new();
            let mut win_fit = Vec::new();
            let mut win_res = Vec::new();
            let mut win_w = Vec::new();
            for i in 0..ppm_asc.len() {
                let p = ppm_asc[i];
                if p >= w_lo && p <= w_hi {
                    win_ppm.push(p);
                    win_obs.push(obs_asc[i]);
                    win_fit.push(report.fitted_trace[i]);
                    win_res.push(report.residual_trace[i]);
                    win_w.push(report.nuisance_mask.weights.get(i).copied().unwrap_or(1.0));
                }
            }
            let cluster_rep = report
                .cluster_reports
                .iter()
                .find(|cr| cr.spin_indices.contains(&t_spins[0]));
            let cluster_fwhm = cluster_rep
                .map(|c| c.fwhm_hz)
                .filter(|v| v.is_finite() && *v > 0.05)
                .unwrap_or(report.lineshape.fwhm_hz);
            let stage_a_scale = cluster_rep
                .map(|c| c.peak_height_scale)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(report.lineshape.scale);
            let (loc_r2, loc_rms) = if win_w.iter().filter(|&&w| w > 0.0).count() >= 3 {
                masked_stats(&win_obs, &win_fit, &win_w)
            } else if let Some(cr) = cluster_rep {
                (cr.local_masked_r_squared, cr.local_rms_residual)
            } else {
                (report.global_masked_r_squared, report.masked_rms_residual)
            };
            let y_span = {
                let ymin = win_obs.iter().copied().fold(f64::INFINITY, f64::min);
                let ymax = win_obs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (ymax - ymin).max(1e-12)
            };
            let local_tr: Vec<QmTransition> = all_transitions
                .iter()
                .filter(|t| t.shift_ppm >= w_lo && t.shift_ppm <= w_hi)
                .cloned()
                .collect();
            let n_ls_spins = local_spins.len();
            let n_ls_coupl = local_couplings.len();
            let local_sys = QmSpinSystem {
                spins: local_spins,
                couplings: local_couplings,
                field_mhz: obs_mhz,
            };
            let stage_a_ls = QmLineshapeConfig {
                fwhm_hz: cluster_fwhm,
                scale: stage_a_scale,
                ..report.lineshape
            };
            let stage_a_local_fit = QmFitResult {
                fit_model: MultipletFitModel::Qm,
                fitted_system: local_sys.clone(),
                first_order_couplings: Vec::new(),
                lineshape: stage_a_ls,
                transitions: local_tr.clone(),
                fitted_trace: win_fit.clone(),
                residual_trace: win_res.clone(),
                rms_residual: loc_rms,
                normalized_rms: loc_rms / y_span,
                r_squared: loc_r2,
                iterations: cluster_rep
                    .map(|c| c.iterations)
                    .unwrap_or(report.total_iterations),
                total_iterations_all_hypotheses: report.total_iterations,
                converged: report.converged,
                stop_reason: if report.converged {
                    QmStopReason::Converged
                } else {
                    QmStopReason::MaxIterations
                },
                sign_flips_tested: usize::from(cfg.fit.try_sign_flips),
                param_std_errors: QmParamStdErrors {
                    shift_ppm_se: vec![f64::NAN; n_ls_spins],
                    coupling_hz_se: vec![f64::NAN; n_ls_coupl],
                    fwhm_hz_se: None,
                    shift_ppm_identifiable: vec![false; n_ls_spins],
                    coupling_hz_identifiable: vec![false; n_ls_coupl],
                    fwhm_identifiable: false,
                },
                coupling_sign_status: vec![CouplingSignStatus::Undetermined; n_ls_coupl],
                coupling_sign_delta_chi2: Vec::new(),
                sign_convention_note: conv_note.clone(),
            };

            // Stage B: local QM polish & Δχ² sign-identifiability pass seeded from Stage A.
            let stage_b_res = if win_ppm.len() >= 5 {
                let b_ls = QmLineshapeConfig {
                    fwhm_hz: cluster_fwhm,
                    gaussian_fraction: report.lineshape.gaussian_fraction,
                    scale: stage_a_scale,
                    baseline_offset: 0.0,
                    baseline_slope: 0.0,
                };
                let b_cfg = QmFitConfig {
                    fit_couplings: local_sys.couplings.iter().any(|c| !c.fixed),
                    fit_fwhm: true,
                    fit_baseline: true,
                    fit_gaussian_fraction: self.qm_custom_fit_gaussian,
                    try_sign_flips: self.qm_custom_try_sign_flips,
                    assess_sign_identifiability: true,
                    max_iters: 40,
                    ..QmFitConfig::default()
                };
                fit_qm_multiplet(&win_ppm, &win_obs, &local_sys, &b_ls, &b_cfg).ok()
            } else {
                None
            };
            let use_stage_b = stage_b_res.filter(|b| {
                b.rms_residual.is_finite()
                    && b.r_squared.is_finite()
                    && (!loc_rms.is_finite() || b.rms_residual <= loc_rms * 1.005)
            });

            let cand_rms = use_stage_b
                .as_ref()
                .map(|b| b.rms_residual)
                .unwrap_or(loc_rms);
            if sig_snap.qm_refined
                && sig_snap.last_qm_fit.is_some()
                && sig_snap.rms_residual.is_finite()
                && sig_snap.rms_residual > 0.0
                && cand_rms > sig_snap.rms_residual * 1.05
            {
                kept_better_count += 1;
                continue;
            }

            if let Some(b_res) = use_stage_b {
                let b_labels: Vec<String> = grouped_entries.iter().map(|e| e.3.clone()).collect();
                let b_counts: Vec<usize> = grouped_entries.iter().map(|e| e.2).collect();
                let b_atoms: Vec<Vec<usize>> =
                    grouped_entries.iter().map(|e| e.4.clone()).collect();
                self.apply_fit_result_to_signal(sig_idx, &sig_snap, w_lo, w_hi, &win_ppm, &b_res);
                if let Some(target_sig) = self.fitted_signals.get_mut(sig_idx) {
                    if !b_labels.is_empty()
                        && b_labels.len() == target_sig.signed_couplings_hz.len()
                    {
                        target_sig.coupling_labels = b_labels;
                        target_sig.coupling_multiplicity_n = b_counts;
                        target_sig.coupling_partner_atoms = b_atoms;
                    }
                }
                updated_count += 1;
                continue;
            }

            let fitted_couplings: Vec<f64> = grouped_entries.iter().map(|e| e.1).collect();
            let coupling_mults: Vec<usize> = grouped_entries.iter().map(|e| e.2).collect();
            let coupling_labels: Vec<String> =
                grouped_entries.iter().map(|e| e.3.clone()).collect();
            let coupling_atoms: Vec<Vec<usize>> =
                grouped_entries.iter().map(|e| e.4.clone()).collect();
            let rebuilt_couplings: Vec<CouplingConstant> = grouped_entries
                .iter()
                .map(|e| CouplingConstant {
                    j_hz: e.1.abs(),
                    equivalent_partners: e.2.max(1),
                    leaning_sin2theta: 0.0,
                    estimated_delta_nu_over_j: None,
                    leaning_direction: LeaningDirection::None,
                })
                .collect();
            let rebuilt_class = MultipletClass::from_coupling_multiplicities(&coupling_mults);
            let updated_mult_label = if rebuilt_class != MultipletClass::Multiplet
                && !sig_snap.multiplicity.eq_ignore_ascii_case("abx")
            {
                rebuilt_class.as_str().to_string()
            } else {
                sig_snap.multiplicity.clone()
            };
            let line_centers_ppm: Vec<f64> = local_tr.iter().map(|t| t.shift_ppm).collect();
            let line_amplitudes: Vec<f64> = local_tr.iter().map(|t| t.intensity).collect();
            let spark = sample_residual_sparkline(&win_res, 40);
            let n_grp = grouped_entries.len();

            if let Some(target_sig) = self.fitted_signals.get_mut(sig_idx) {
                target_sig.center_ppm = new_center_ppm;
                target_sig.multiplicity = updated_mult_label.clone();
                target_sig.signed_couplings_hz = fitted_couplings.clone();
                target_sig.coupling_sign_status = vec![CouplingSignStatus::Undetermined; n_grp];
                target_sig.coupling_se_hz = vec![None; n_grp];
                target_sig.coupling_labels = coupling_labels;
                target_sig.coupling_multiplicity_n = coupling_mults;
                target_sig.coupling_partner_atoms = coupling_atoms;
                target_sig.shift_se_ppm = None;
                target_sig.fit_model = MultipletFitModel::Qm;
                target_sig.last_qm_fit = Some(stage_a_local_fit);
                target_sig.sign_convention_note = conv_note.clone();
                target_sig.fwhm_hz = cluster_fwhm;
                target_sig.rms_residual = loc_rms;
                target_sig.r_squared = loc_r2;
                target_sig.line_centers_ppm = line_centers_ppm;
                target_sig.line_amplitudes = line_amplitudes;
                target_sig.qm_refined = true;
                if self.fit_structure_smiles.is_none() {
                    self.fit_structure_smiles = self
                        .active_structure_molecule
                        .as_ref()
                        .map(write_canonical_smiles)
                        .filter(|s| !s.trim().is_empty());
                }
                if self.fit_structure_sig.is_none() {
                    self.fit_structure_sig = self
                        .active_structure_molecule
                        .as_ref()
                        .map(Self::hash_ordered_molecule);
                }
                target_sig.window_ppm = win_ppm;
                target_sig.window_fitted = win_fit;
                target_sig.residual_sparkline = spark;
                target_sig.lo_ppm = target_sig.lo_ppm.min(w_lo);
                target_sig.hi_ppm = target_sig.hi_ppm.max(w_hi);
            }

            let matched_mult_idx = sig_snap
                .multiplet_idx
                .filter(|&mi| mi < self.detected_multiplets.len())
                .or_else(|| {
                    self.detected_multiplets
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            (a.center_ppm - new_center_ppm)
                                .abs()
                                .total_cmp(&(b.center_ppm - new_center_ppm).abs())
                        })
                        .filter(|(_, m)| {
                            let m_lo = m.range_ppm.0.min(m.range_ppm.1);
                            let m_hi = m.range_ppm.0.max(m.range_ppm.1);
                            (m.center_ppm - new_center_ppm).abs() <= 0.08
                                || (m_hi >= w_lo && m_lo <= w_hi)
                        })
                        .map(|(mi, _)| mi)
                });
            if let Some(mi) = matched_mult_idx {
                if let Some(m) = self.detected_multiplets.get_mut(mi) {
                    let mhz = m.spectrometer_mhz.max(obs_mhz).max(60.0);
                    m.center_ppm = new_center_ppm;
                    m.class = rebuilt_class;
                    m.label = rebuilt_class.as_str().to_string();
                    m.couplings = rebuilt_couplings.clone();
                    m.hoye_peeled_j_hz = rebuilt_couplings
                        .iter()
                        .flat_map(|c| std::iter::repeat_n(c.j_hz, c.equivalent_partners))
                        .collect();
                    m.tree_levels = build_tree_levels(new_center_ppm * mhz, &m.couplings, 0.0);
                }
                self.reformat_journal_report();
            }

            if let (Some(ref mut graph), Some(obs_id)) =
                (&mut self.evidence_graph, sig_snap.observation_id.clone())
            {
                if let Some(obs) = graph.observations.iter_mut().find(|o| o.id == obs_id) {
                    obs.fit_summary = Some(MultipletFitSummary {
                        multiplicity: updated_mult_label,
                        couplings_hz: fitted_couplings,
                        fwhm_hz: Some(cluster_fwhm),
                        rms_residual: Some(loc_rms),
                        r_squared: Some(loc_r2),
                        integral: Some(sig_snap.integral),
                    });
                }
            }
            updated_count += 1;
        }

        let _ = orig_descending;
        self.rebuild_global_fitted_and_residual_traces();
        self.rebuild_residual_windows();
        self.refresh_coupling_reciprocity_warnings();

        let max_rms_over_sigma = self
            .fitted_signals
            .iter()
            .filter_map(|s| s.rms_over_sigma)
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        let kept_suffix = if kept_better_count > 0 {
            format!(", {kept_better_count} kept better")
        } else {
            String::new()
        };
        let display_r2 = self
            .global_fit_r_squared
            .filter(|v| v.is_finite())
            .unwrap_or(report.global_masked_r_squared);
        let msg = format!(
            "Whole-Mol QM ({n_spins} spins, {n_clusters} clusters): R² {:.4}, max RMS/σ {:.2} ({updated_count} updated{kept_suffix})",
            display_r2, max_rms_over_sigma
        );
        self.status_message = msg.clone();
        self.export_toast = Some((msg, false, f64::INFINITY));
        Ok(updated_count)
    }

    fn lookup_pair_j(&self, atoms_a: &[usize], atoms_b: &[usize]) -> Option<f64> {
        if atoms_a.is_empty() || atoms_b.is_empty() {
            return None;
        }
        let find_directed = |src_atoms: &[usize], dst_atoms: &[usize]| -> Option<(f64, f64)> {
            let mut best: Option<(f64, f64)> = None;
            for ps in &self.fitted_signals {
                if !ps.qm_refined || !ps.atom_indices.iter().any(|a| src_atoms.contains(a)) {
                    continue;
                }
                for (k, pa) in ps.coupling_partner_atoms.iter().enumerate() {
                    let lbl_ok = ps.coupling_labels.get(k).is_some_and(|l| !l.contains('/'));
                    if lbl_ok && pa.iter().any(|a| dst_atoms.contains(a)) {
                        if let Some(&j_val) = ps.signed_couplings_hz.get(k) {
                            if j_val.is_finite() {
                                let rms = if ps.rms_residual.is_finite() {
                                    ps.rms_residual
                                } else {
                                    f64::INFINITY
                                };
                                if best.is_none_or(|(_, br)| rms < br) {
                                    best = Some((j_val, rms));
                                }
                            }
                        }
                    }
                }
            }
            best
        };
        match (
            find_directed(atoms_a, atoms_b),
            find_directed(atoms_b, atoms_a),
        ) {
            (Some((ja, ra)), Some((jb, rb))) => Some(if ra <= rb { ja } else { jb }),
            (Some((j, _)), None) | (None, Some((j, _))) => Some(j),
            (None, None) => None,
        }
    }

    fn lookup_reciprocal_j(
        &self,
        partner_atoms: &[usize],
        target_sig: &FittedSignalRecord,
    ) -> Option<f64> {
        if partner_atoms.is_empty() || target_sig.atom_indices.is_empty() {
            return None;
        }
        for ps in &self.fitted_signals {
            if !ps.qm_refined || ps.signal_id == target_sig.signal_id {
                continue;
            }
            if !ps.atom_indices.iter().any(|a| partner_atoms.contains(a)) {
                continue;
            }
            for (k, pa) in ps.coupling_partner_atoms.iter().enumerate() {
                let lbl_ok = ps.coupling_labels.get(k).is_some_and(|l| !l.contains('/'));
                if lbl_ok && pa.iter().any(|a| target_sig.atom_indices.contains(a)) {
                    if let Some(&j_val) = ps.signed_couplings_hz.get(k) {
                        if j_val.is_finite() {
                            return Some(j_val);
                        }
                    }
                }
            }
        }
        None
    }

    fn collect_reciprocal_j_pairs(&self) -> Vec<(usize, usize, usize, usize)> {
        let mut pairs = Vec::new();
        let n = self.fitted_signals.len();
        for i in 0..n {
            let si = &self.fitted_signals[i];
            if !si.qm_refined || si.fit_model != MultipletFitModel::Qm || si.atom_indices.is_empty()
            {
                continue;
            }
            for j in (i + 1)..n {
                let sj = &self.fitted_signals[j];
                if !sj.qm_refined
                    || sj.fit_model != MultipletFitModel::Qm
                    || sj.atom_indices.is_empty()
                {
                    continue;
                }
                for (ka, pa) in si.coupling_partner_atoms.iter().enumerate() {
                    let lbl_ok_i = si.coupling_labels.get(ka).is_some_and(|l| !l.contains('/'));
                    if !lbl_ok_i || !pa.iter().any(|a| sj.atom_indices.contains(a)) {
                        continue;
                    }
                    for (kb, pb) in sj.coupling_partner_atoms.iter().enumerate() {
                        let lbl_ok_j = sj.coupling_labels.get(kb).is_some_and(|l| !l.contains('/'));
                        if !lbl_ok_j || !pb.iter().any(|a| si.atom_indices.contains(a)) {
                            continue;
                        }
                        if ka < si.signed_couplings_hz.len() && kb < sj.signed_couplings_hz.len() {
                            pairs.push((i, ka, j, kb));
                        }
                    }
                }
            }
        }
        pairs
    }

    /// Update per-signal `reciprocity_warnings` when paired couplings disagree by `> 0.05` Hz.
    pub fn refresh_coupling_reciprocity_warnings(&mut self) {
        for sig in &mut self.fitted_signals {
            sig.reciprocity_warnings.clear();
        }
        let pairs = self.collect_reciprocal_j_pairs();
        for (i, ka, j, kb) in pairs {
            let j_ij = self.fitted_signals[i].signed_couplings_hz[ka].abs();
            let j_ji = self.fitted_signals[j].signed_couplings_hz[kb].abs();
            if (j_ij - j_ji).abs() > 0.05 {
                let a_lbl = format!(
                    "{}@{:.2}",
                    self.fitted_signals[i].atom_label, self.fitted_signals[i].center_ppm
                );
                let b_lbl = format!(
                    "{}@{:.2}",
                    self.fitted_signals[j].atom_label, self.fitted_signals[j].center_ppm
                );
                let msg =
                    format!("J({a_lbl},{b_lbl})={j_ij:.2} vs J({b_lbl},{a_lbl})={j_ji:.2} Hz");
                self.fitted_signals[i]
                    .reciprocity_warnings
                    .push(msg.clone());
                self.fitted_signals[j].reciprocity_warnings.push(msg);
            }
        }
    }

    /// Attempt reciprocal-seeded refit on any pair whose `|J_AB - J_BA| > 0.05` Hz (`B8`).
    pub fn check_and_resolve_coupling_reciprocity(&mut self) {
        for pass in 0..2 {
            let _ = pass;
            let pairs = self.collect_reciprocal_j_pairs();
            let mut changed = false;
            for (i, ka, j, kb) in pairs {
                let si = &self.fitted_signals[i];
                let sj = &self.fitted_signals[j];
                let j_ij = si.signed_couplings_hz[ka];
                let j_ji = sj.signed_couplings_hz[kb];
                if (j_ij.abs() - j_ji.abs()).abs() <= 0.05 {
                    continue;
                }
                let (worst_idx, worst_k, best_j) = if si.rms_residual >= sj.rms_residual {
                    (i, ka, j_ji)
                } else {
                    (j, kb, j_ij)
                };
                let worst = self.fitted_signals[worst_idx].clone();
                let Some(ref old_fit) = worst.last_qm_fit else {
                    continue;
                };
                let mut seed_sys = old_fit.fitted_system.clone();
                let grouped = old_fit.grouped_couplings();
                if worst_k >= grouped.len() {
                    continue;
                }
                // Group coupling indices cleanly matching `ReportedCouplingGroup` order
                let mut slots: Vec<Vec<usize>> = Vec::new();
                let mut gid_to_slot: std::collections::BTreeMap<usize, usize> =
                    std::collections::BTreeMap::new();
                for (ci, c) in seed_sys.couplings.iter().enumerate() {
                    if c.fixed {
                        continue;
                    }
                    if let Some(g) = c.coupling_group {
                        if let Some(&s_idx) = gid_to_slot.get(&g) {
                            slots[s_idx].push(ci);
                        } else {
                            let s_idx = slots.len();
                            gid_to_slot.insert(g, s_idx);
                            slots.push(vec![ci]);
                        }
                    } else {
                        slots.push(vec![ci]);
                    }
                }
                if worst_k >= slots.len() {
                    continue;
                }
                let swap_partner_k = grouped.iter().enumerate().position(|(k, gc)| {
                    k != worst_k
                        && k < slots.len()
                        && (gc.j_hz.abs() - best_j.abs()).abs()
                            < (grouped[worst_k].j_hz.abs() - best_j.abs()).abs()
                        && gc.j_hz.abs() >= 4.0
                        && grouped[worst_k].j_hz.abs() >= 4.0
                });
                let old_j_worst = grouped[worst_k].j_hz;
                for &ci in &slots[worst_k] {
                    seed_sys.couplings[ci].j_hz = best_j;
                }
                if let Some(sk) = swap_partner_k {
                    for &ci in &slots[sk] {
                        seed_sys.couplings[ci].j_hz = old_j_worst;
                    }
                }
                let pad = 0.03;
                let win_lo = worst.lo_ppm.min(worst.center_ppm - pad);
                let win_hi = worst.hi_ppm.max(worst.center_ppm + pad);
                if let Some((win_ppm, win_obs)) = self.extract_active_trace_window(win_lo, win_hi) {
                    let cfg = QmFitConfig {
                        try_sign_flips: self.qm_custom_try_sign_flips,
                        fit_gaussian_fraction: self.qm_custom_fit_gaussian,
                        shift_bounds_ppm: Some((win_lo, win_hi)),
                        ..QmFitConfig::default()
                    };
                    if let Ok(new_res) =
                        fit_qm_multiplet(&win_ppm, &win_obs, &seed_sys, &old_fit.lineshape, &cfg)
                    {
                        let new_grouped = new_res.grouped_couplings();
                        if let Some(ng) = new_grouped.get(worst_k) {
                            let resolved = (ng.j_hz.abs() - best_j.abs()).abs() <= 0.05;
                            if resolved && new_res.rms_residual <= old_fit.rms_residual * 1.05 {
                                let saved_labels = worst.coupling_labels.clone();
                                let saved_counts = worst.coupling_multiplicity_n.clone();
                                let saved_atoms = worst.coupling_partner_atoms.clone();
                                self.apply_fit_result_to_signal(
                                    worst_idx, &worst, win_lo, win_hi, &win_ppm, &new_res,
                                );
                                if let Some(ts) = self.fitted_signals.get_mut(worst_idx) {
                                    if saved_labels.len() == ts.signed_couplings_hz.len() {
                                        ts.coupling_labels = saved_labels;
                                        ts.coupling_multiplicity_n = saved_counts;
                                        ts.coupling_partner_atoms = saved_atoms;
                                    }
                                }
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.refresh_coupling_reciprocity_warnings();
    }

    fn solvent_reference_hints_for_trace(&self) -> Vec<(f64, f64, String)> {
        let mut hints = Vec::new();
        let nuc = self.active_nucleus();
        let (_, _, _, solv_opt) = self.active_report_metadata();
        let is_proton = matches!(nuc, Nucleus1D::H1);
        if is_proton {
            hints.push((-0.08, 0.08, "TMS reference (0.00 ppm)".to_string()));
            let solv = solv_opt.unwrap_or_default().to_ascii_lowercase();
            if solv.contains("cdcl3") || solv.contains("chloroform") || solv.contains("chcl3") {
                hints.push((7.21, 7.31, "CDCl3 solvent (7.26 ppm)".to_string()));
            } else if solv.contains("dmso") {
                hints.push((2.45, 2.55, "DMSO-d6 solvent (2.50 ppm)".to_string()));
            } else if solv.contains("cd3od") || solv.contains("meod") || solv.contains("methanol") {
                hints.push((3.26, 3.36, "CD3OD solvent (3.31 ppm)".to_string()));
            } else if solv.contains("d2o") || solv.contains("water") || solv.contains("h2o") {
                hints.push((4.70, 4.88, "HDO / D2O solvent (4.79 ppm)".to_string()));
            } else if solv.contains("cd3cn") || solv.contains("acetonitrile") {
                hints.push((1.89, 1.99, "CD3CN solvent (1.94 ppm)".to_string()));
            } else if solv.contains("acetone") {
                hints.push((2.00, 2.10, "Acetone-d6 solvent (2.05 ppm)".to_string()));
            } else if solv.contains("c6d6") || solv.contains("benzene") {
                hints.push((7.11, 7.21, "C6D6 solvent (7.16 ppm)".to_string()));
            }
        }
        for pk in &self.picked_peaks {
            if pk.is_solvent_or_impurity && pk.ppm.is_finite() {
                let lbl = if pk.note.trim().is_empty() {
                    format!("Solvent/Ref ({:.3} ppm)", pk.ppm)
                } else {
                    format!("{} ({:.3} ppm)", pk.note.trim(), pk.ppm)
                };
                hints.push((pk.ppm - 0.04, pk.ppm + 0.04, lbl));
            }
        }
        hints
    }

    /// Fit signal `sig_idx` with explicit structure-free first-order Pascal splitting
    /// (`MultipletFitModel::FirstOrder`).
    pub fn fit_first_order_in_window(
        &mut self,
        sig_idx: usize,
        initial_lineshape: QmLineshapeConfig,
        config: QmFitConfig,
    ) -> Result<QmFitResult, String> {
        let Some(sig) = self.fitted_signals.get(sig_idx).cloned() else {
            return Err(format!("Signal index {sig_idx} out of bounds"));
        };
        let obs_mhz = self.active_obs_mhz().max(100.0);
        let pad = 0.03;
        let lo = sig.lo_ppm.min(sig.center_ppm - pad);
        let hi = sig.hi_ppm.max(sig.center_ppm + pad);
        let (win_ppm, win_obs) = self.extract_active_trace_window(lo, hi).ok_or_else(|| {
            "Insufficient 1D samples in signal window for first-order fit".to_string()
        })?;

        let res = fit_first_order_multiplet(
            &win_ppm,
            &win_obs,
            obs_mhz,
            &sig.atom_label,
            sig.center_ppm,
            &sig.multiplicity,
            &sig.signed_couplings_hz,
            &initial_lineshape,
            &config,
        )
        .map_err(|e| e.to_string())?;

        self.apply_fit_result_to_signal(sig_idx, &sig, lo, hi, &win_ppm, &res);
        Ok(res)
    }

    fn apply_fit_result_to_signal(
        &mut self,
        sig_idx: usize,
        sig_snapshot: &FittedSignalRecord,
        lo: f64,
        hi: f64,
        win_ppm: &[f64],
        res: &QmFitResult,
    ) {
        let grouped = res.grouped_couplings();
        let fitted_couplings: Vec<f64> = grouped.iter().map(|g| g.j_hz).collect();
        let coupling_se_hz: Vec<Option<f64>> = grouped.iter().map(|g| g.se_hz).collect();
        let coupling_sign_status: Vec<CouplingSignStatus> =
            grouped.iter().map(|g| g.sign_status).collect();
        let coupling_labels: Vec<String> = grouped.iter().map(|g| g.label.clone()).collect();
        let coupling_multiplicity_n: Vec<usize> = grouped.iter().map(|g| g.n_equivalent).collect();
        let shift_se_ppm = res
            .fitted_system
            .spins
            .iter()
            .position(|s| s.active)
            .and_then(|idx| res.param_std_errors.shift_se(idx));
        let line_centers_ppm: Vec<f64> = res.transitions.iter().map(|t| t.shift_ppm).collect();
        let line_amplitudes: Vec<f64> = res.transitions.iter().map(|t| t.intensity).collect();
        let spark = sample_residual_sparkline(&res.residual_trace, 40);

        // F12: build sorted descending multiplet couplings & canonical class from fitted J's
        let mut rebuilt_couplings: Vec<CouplingConstant> = grouped
            .iter()
            .filter(|g| g.j_hz.is_finite() && g.j_hz.abs() > 0.05)
            .map(|g| CouplingConstant {
                j_hz: g.j_hz.abs(),
                equivalent_partners: g.n_equivalent.max(1),
                leaning_sin2theta: 0.0,
                estimated_delta_nu_over_j: None,
                leaning_direction: LeaningDirection::None,
            })
            .collect();
        rebuilt_couplings.sort_by(|a, b| b.j_hz.total_cmp(&a.j_hz));
        let rebuilt_mults: Vec<usize> = rebuilt_couplings
            .iter()
            .map(|c| c.equivalent_partners)
            .collect();
        let rebuilt_class = MultipletClass::from_coupling_multiplicities(&rebuilt_mults);
        let new_center_ppm = res
            .fitted_system
            .spins
            .iter()
            .find(|s| s.active)
            .map(|s| s.shift_ppm)
            .unwrap_or(sig_snapshot.center_ppm);
        let updated_mult_label = if rebuilt_class != MultipletClass::Multiplet
            && !sig_snapshot.multiplicity.eq_ignore_ascii_case("abx")
        {
            rebuilt_class.as_str().to_string()
        } else {
            sig_snapshot.multiplicity.clone()
        };

        if let Some(target_sig) = self.fitted_signals.get_mut(sig_idx) {
            target_sig.center_ppm = new_center_ppm;
            target_sig.multiplicity = updated_mult_label.clone();
            target_sig.signed_couplings_hz = fitted_couplings.clone();
            target_sig.coupling_sign_status = coupling_sign_status;
            target_sig.coupling_se_hz = coupling_se_hz;
            target_sig.coupling_labels = coupling_labels;
            target_sig.coupling_multiplicity_n = coupling_multiplicity_n;
            target_sig.shift_se_ppm = shift_se_ppm;
            target_sig.fit_model = res.fit_model;
            target_sig.last_qm_fit = Some(res.clone());
            target_sig.sign_convention_note = res.sign_convention_note.clone();
            target_sig.fwhm_hz = res.lineshape.fwhm_hz;
            target_sig.rms_residual = res.rms_residual;
            target_sig.r_squared = res.r_squared;
            target_sig.line_centers_ppm = line_centers_ppm;
            target_sig.line_amplitudes = line_amplitudes;
            target_sig.qm_refined = true;
            if self.fit_structure_smiles.is_none() {
                self.fit_structure_smiles = self
                    .active_structure_molecule
                    .as_ref()
                    .map(write_canonical_smiles)
                    .filter(|s| !s.trim().is_empty());
            }
            if self.fit_structure_sig.is_none() {
                self.fit_structure_sig = self
                    .active_structure_molecule
                    .as_ref()
                    .map(Self::hash_ordered_molecule);
            }
            target_sig.window_ppm = win_ppm.to_vec();
            target_sig.window_fitted = res.fitted_trace.clone();
            target_sig.residual_sparkline = spark;
            target_sig.lo_ppm = target_sig.lo_ppm.min(lo);
            target_sig.hi_ppm = target_sig.hi_ppm.max(hi);
        }

        // F12: sync matching detected_multiplets entry so zoomed J=... tree matches fitted J's
        let matched_mult_idx = sig_snapshot
            .multiplet_idx
            .filter(|&mi| mi < self.detected_multiplets.len())
            .or_else(|| {
                self.detected_multiplets
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (a.center_ppm - new_center_ppm)
                            .abs()
                            .total_cmp(&(b.center_ppm - new_center_ppm).abs())
                    })
                    .filter(|(_, m)| {
                        let m_lo = m.range_ppm.0.min(m.range_ppm.1);
                        let m_hi = m.range_ppm.0.max(m.range_ppm.1);
                        (m.center_ppm - new_center_ppm).abs() <= 0.08 || (m_hi >= lo && m_lo <= hi)
                    })
                    .map(|(mi, _)| mi)
            });
        if let Some(mi) = matched_mult_idx {
            if let Some(m) = self.detected_multiplets.get_mut(mi) {
                let mhz = m
                    .spectrometer_mhz
                    .max(res.fitted_system.field_mhz)
                    .max(60.0);
                m.center_ppm = new_center_ppm;
                m.class = rebuilt_class;
                m.label = rebuilt_class.as_str().to_string();
                m.couplings = rebuilt_couplings.clone();
                m.hoye_peeled_j_hz = rebuilt_couplings
                    .iter()
                    .flat_map(|c| std::iter::repeat_n(c.j_hz, c.equivalent_partners))
                    .collect();
                m.tree_levels = build_tree_levels(new_center_ppm * mhz, &m.couplings, 0.0);
            }
            self.reformat_journal_report();
        }

        let obs_id_opt = self
            .fitted_signals
            .get(sig_idx)
            .and_then(|s| s.observation_id.clone());
        if let (Some(ref mut graph), Some(obs_id)) = (&mut self.evidence_graph, obs_id_opt) {
            if let Some(obs) = graph.observations.iter_mut().find(|o| o.id == obs_id) {
                obs.fit_summary = Some(MultipletFitSummary {
                    multiplicity: updated_mult_label,
                    couplings_hz: fitted_couplings,
                    fwhm_hz: Some(res.lineshape.fwhm_hz),
                    rms_residual: Some(res.rms_residual),
                    r_squared: Some(res.r_squared),
                    integral: Some(sig_snapshot.integral),
                });
            }
        }

        self.show_fitted_trace = true;
        self.show_residual_trace = true;
        self.recently_refined_signal = Some((sig_idx, f64::INFINITY));
        self.rebuild_global_fitted_and_residual_traces();
        self.rebuild_residual_windows();
        self.refresh_coupling_reciprocity_warnings();
        let mode_lbl = if res.fit_model == MultipletFitModel::FirstOrder {
            "First-order"
        } else {
            "QM"
        };
        self.status_message = format!(
            "{mode_lbl} refined {} ({} iters, RMS {:.4e}, R2 {:.4})",
            sig_snapshot.atom_label, res.iterations, res.rms_residual, res.r_squared
        );
    }

    /// Fit an explicit N-spin [`QmSpinSystem`] against the active trace inside signal `sig_idx`'s
    /// spectral window using `nmr_core::qm_multiplet::fit_qm_multiplet`.
    pub fn fit_qm_spin_system_in_window(
        &mut self,
        sig_idx: usize,
        initial_system: QmSpinSystem,
        initial_lineshape: QmLineshapeConfig,
        config: QmFitConfig,
    ) -> Result<QmFitResult, String> {
        let Some(sig) = self.fitted_signals.get(sig_idx).cloned() else {
            return Err(format!("Signal index {sig_idx} out of bounds"));
        };
        let pad = 0.03;
        let lo = sig.lo_ppm.min(sig.center_ppm - pad);
        let hi = sig.hi_ppm.max(sig.center_ppm + pad);
        let (win_ppm, win_obs) = self
            .extract_active_trace_window(lo, hi)
            .ok_or_else(|| "Insufficient 1D samples in signal window for QM fit".to_string())?;

        let res = fit_qm_multiplet(
            &win_ppm,
            &win_obs,
            &initial_system,
            &initial_lineshape,
            &config,
        )
        .map_err(|e| e.to_string())?;

        self.apply_fit_result_to_signal(sig_idx, &sig, lo, hi, &win_ppm, &res);
        Ok(res)
    }

    /// Reconstruct the canvas-wide `fitted_trace_*` and aligned `residual_trace_*` (`fitted - observed`)
    /// arrays over the active trace from all `fitted_signals` (`F11` full-axis evaluation + unified audit).
    pub fn rebuild_global_fitted_and_residual_traces(&mut self) {
        if self.active_trace_is_non_1h() || self.active_trace_does_not_own_signals() {
            return;
        }
        let ref_idx = self.safe_ref_trace_idx();
        let Some(tr) = self.traces.get(ref_idx) else {
            return;
        };
        if tr.is_empty() || self.fitted_signals.is_empty() {
            self.fitted_trace_ppm.clear();
            self.fitted_trace_intensities.clear();
            self.residual_trace_intensities.clear();
            self.fitted_trace_is_13c = false;
            self.global_fit_rms_residual = None;
            self.global_fit_r_squared = None;
            self.last_residual_audit = None;
            return;
        }
        let obs_mhz = self.active_obs_mhz().max(100.0);
        let n = tr.len();
        let mut ppm_axis = Vec::with_capacity(n);
        let mut obs = Vec::with_capacity(n);
        for i in 0..n {
            ppm_axis.push(tr.effective_ppm(i));
            obs.push(tr.effective_intensity(i));
        }
        let mut fitted = vec![0.0_f64; n];
        for sig in &self.fitted_signals {
            if let Some(ref fit) = sig.last_qm_fit {
                if !fit.transitions.is_empty() {
                    let (w_lo, w_hi) = if sig.window_ppm.len() >= 2 {
                        (
                            sig.window_ppm[0].min(*sig.window_ppm.last().unwrap()),
                            sig.window_ppm[0].max(*sig.window_ppm.last().unwrap()),
                        )
                    } else {
                        (sig.lo_ppm.min(sig.hi_ppm), sig.lo_ppm.max(sig.hi_ppm))
                    };
                    // Only evaluate transitions belonging to THIS signal's local multiplet window so
                    // active-partner spin transitions elsewhere in the spectrum are never double-counted.
                    let local_tr: Vec<QmTransition> = fit
                        .transitions
                        .iter()
                        .filter(|t| {
                            let in_win = t.shift_ppm >= w_lo && t.shift_ppm <= w_hi;
                            let nearest_non_fixed = fit
                                .fitted_system
                                .spins
                                .iter()
                                .filter(|s| s.active)
                                .min_by(|a, b| {
                                    (a.shift_ppm - t.shift_ppm)
                                        .abs()
                                        .total_cmp(&(b.shift_ppm - t.shift_ppm).abs())
                                })
                                .is_some_and(|s| !s.fixed_shift);
                            in_win && nearest_non_fixed
                        })
                        .cloned()
                        .collect();
                    let ls_zero = QmLineshapeConfig {
                        baseline_offset: 0.0,
                        baseline_slope: 0.0,
                        ..fit.lineshape
                    };
                    let sig_y = evaluate_qm_spectrum(
                        &ppm_axis,
                        &local_tr,
                        fit.fitted_system.field_mhz,
                        &ls_zero,
                    );
                    for (dst, y) in fitted.iter_mut().zip(sig_y) {
                        *dst += y;
                    }
                    continue;
                }
            }
            if !sig.line_centers_ppm.is_empty()
                && sig.line_centers_ppm.len() == sig.line_amplitudes.len()
            {
                let half_w = ((sig.fwhm_hz.max(0.4) * 0.5) / obs_mhz).max(1e-6);
                let mut raw_win_max = 0.0_f64;
                let mut win_fit_max = 0.0_f64;
                if sig.window_ppm.len() >= 2 && sig.window_fitted.len() == sig.window_ppm.len() {
                    win_fit_max = sig
                        .window_fitted
                        .iter()
                        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    for &p in &sig.window_ppm {
                        let mut v = 0.0_f64;
                        for (&c_ppm, &amp) in
                            sig.line_centers_ppm.iter().zip(sig.line_amplitudes.iter())
                        {
                            let dx = (p - c_ppm) / half_w;
                            v += amp / (1.0 + dx * dx);
                        }
                        raw_win_max = raw_win_max.max(v.abs());
                    }
                }
                let amp_scale = if raw_win_max > 1e-12 && win_fit_max > 1e-12 {
                    win_fit_max / raw_win_max
                } else {
                    1.0
                };
                for (i, &p) in ppm_axis.iter().enumerate() {
                    let mut v = 0.0_f64;
                    for (&c_ppm, &amp) in
                        sig.line_centers_ppm.iter().zip(sig.line_amplitudes.iter())
                    {
                        let dx = (p - c_ppm) / half_w;
                        v += amp / (1.0 + dx * dx);
                    }
                    fitted[i] += amp_scale * v;
                }
            } else if sig.window_ppm.len() >= 2 && sig.window_fitted.len() == sig.window_ppm.len() {
                let w_lo = sig.window_ppm[0];
                let w_hi = sig.window_ppm[sig.window_ppm.len() - 1];
                let y_lo = sig.window_fitted[0];
                let y_hi = sig.window_fitted[sig.window_fitted.len() - 1];
                let half_w = ((sig.fwhm_hz.max(0.4) * 0.5) / obs_mhz).max(1e-6);
                for (i, &p) in ppm_axis.iter().enumerate() {
                    if p >= w_lo && p <= w_hi {
                        fitted[i] += interp_ascending_slice(&sig.window_ppm, &sig.window_fitted, p);
                    } else if p < w_lo {
                        let dx = (p - w_lo) / half_w;
                        fitted[i] += y_lo / (1.0 + dx * dx);
                    } else {
                        let dx = (p - w_hi) / half_w;
                        fitted[i] += y_hi / (1.0 + dx * dx);
                    }
                }
            }
        }

        let mut residual = Vec::with_capacity(n);
        let mut sse = 0.0_f64;
        let mut sum_y = 0.0_f64;
        for i in 0..n {
            let r = fitted[i] - obs[i];
            residual.push(r);
            sse += r * r;
            sum_y += obs[i];
        }
        let mean_y = sum_y / (n.max(1) as f64);
        let sst: f64 = obs.iter().map(|&y| (y - mean_y) * (y - mean_y)).sum();
        self.fitted_trace_ppm = ppm_axis;
        self.fitted_trace_intensities = fitted;
        self.residual_trace_intensities = residual;
        self.fitted_trace_is_13c = self.active_trace_is_13c();
        self.global_fit_rms_residual = Some((sse / (n.max(1) as f64)).sqrt());
        self.global_fit_r_squared = if sst > 1e-18 {
            Some((1.0 - sse / sst).clamp(-1.0, 1.0))
        } else {
            None
        };

        self.refresh_residual_audit_from_global(None);
    }

    fn refresh_residual_audit_from_global(&mut self, fallback_sigma: Option<f64>) {
        let ref_idx = self.safe_ref_trace_idx();
        let Some(tr) = self.traces.get(ref_idx) else {
            return;
        };
        if self.fitted_trace_ppm.is_empty()
            || self.residual_trace_intensities.len() != self.fitted_trace_ppm.len()
        {
            return;
        }
        let obs: Vec<f64> = if tr.len() == self.fitted_trace_ppm.len() {
            (0..tr.len()).map(|i| tr.effective_intensity(i)).collect()
        } else {
            self.fitted_trace_ppm
                .iter()
                .map(|&p| tr.sample_at_ppm(p))
                .collect()
        };
        let (nuc_lbl, exp_lbl) = {
            let rn = match self.active_nucleus() {
                Nucleus1D::H1 => "1H".to_string(),
                Nucleus1D::C13 => "13C".to_string(),
                Nucleus1D::F19 => "19F".to_string(),
                Nucleus1D::P31 => "31P".to_string(),
                Nucleus1D::N15 => "15N".to_string(),
                Nucleus1D::Other(s) => s,
            };
            let lbl = self
                .traces
                .get(ref_idx)
                .map(|t| t.label.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{rn} 1D"));
            (rn, lbl)
        };
        let fitted_ranges: Vec<(f64, f64)> = self
            .fitted_signals
            .iter()
            .filter(|s| s.lo_ppm.is_finite() && s.hi_ppm.is_finite())
            .map(|s| {
                (
                    s.lo_ppm.min(s.hi_ppm) - 0.035,
                    s.lo_ppm.max(s.hi_ppm) + 0.035,
                )
            })
            .collect();
        let hints = self.solvent_reference_hints_for_trace();
        let hint_refs: Vec<(f64, f64, &str)> =
            hints.iter().map(|(a, b, s)| (*a, *b, s.as_str())).collect();
        let audit = audit_1d_residuals(
            &self.fitted_trace_ppm,
            &self.residual_trace_intensities,
            &obs,
            &fitted_ranges,
            &hint_refs,
            &exp_lbl,
            &nuc_lbl,
            5.0,
        );
        let noise_sigma = if audit.noise_sigma.is_finite() && audit.noise_sigma > 1e-12 {
            audit.noise_sigma
        } else {
            fallback_sigma
                .filter(|s| s.is_finite() && *s > 1e-12)
                .unwrap_or(1e-12)
        };
        for sig in &mut self.fitted_signals {
            if sig.rms_residual.is_finite() {
                sig.rms_over_sigma = Some(sig.rms_residual / noise_sigma);
            }
        }
        self.last_residual_audit = Some(audit);
    }

    /// Recompute per-signal residual windows for Zone 3 `Residuals` tab and sparklines.
    pub fn rebuild_residual_windows(&mut self) {
        if self.active_trace_is_non_1h() || self.active_trace_does_not_own_signals() {
            return;
        }
        let mut windows = Vec::with_capacity(self.fitted_signals.len());
        for sig in &self.fitted_signals {
            let mut max_abs = 0.0_f64;
            let mut sq_sum = 0.0_f64;
            let mut count = 0usize;
            let mut raw_res = Vec::new();
            for (&p, &r) in self
                .fitted_trace_ppm
                .iter()
                .zip(self.residual_trace_intensities.iter())
            {
                if p >= sig.lo_ppm && p <= sig.hi_ppm {
                    sq_sum += r * r;
                    max_abs = max_abs.max(r.abs());
                    raw_res.push(r);
                    count += 1;
                }
            }
            let rms = if count > 0 {
                (sq_sum / (count as f64)).sqrt()
            } else {
                sig.rms_residual
            };
            let spark = if !raw_res.is_empty() {
                sample_residual_sparkline(&raw_res, 36)
            } else {
                sig.residual_sparkline.clone()
            };
            let unassigned = self
                .picked_peaks
                .iter()
                .filter(|pk| {
                    !pk.is_solvent_or_impurity
                        && pk.ppm >= sig.lo_ppm
                        && pk.ppm <= sig.hi_ppm
                        && sig.target_id.is_none()
                })
                .count();
            windows.push(ResidualWindowSummary {
                label: sig.atom_label.clone(),
                lo_ppm: sig.lo_ppm,
                hi_ppm: sig.hi_ppm,
                rms_residual: rms,
                max_abs_residual: max_abs,
                r_squared: sig.r_squared,
                sparkline: spark,
                unassigned_lines: unassigned,
            });
        }
        self.residual_windows = windows;
    }

    /// Compute compact provisional fit diagnostics:
    /// `(rms_residual, measured_total_h, h_discrepancy, unassigned_line_count)`.
    pub fn provisional_fit_diagnostics(&self) -> (Option<f64>, Option<f64>, Option<f64>, usize) {
        let rms = self.global_fit_rms_residual.or_else(|| {
            if self.fitted_signals.is_empty() {
                None
            } else {
                let sum: f64 = self.fitted_signals.iter().map(|s| s.rms_residual).sum();
                Some(sum / (self.fitted_signals.len() as f64))
            }
        });

        let measured_h = if !self.roi_regions.is_empty() {
            Some(
                (0..self.roi_regions.len())
                    .map(|idx| self.normalized_roi_integral(idx))
                    .sum(),
            )
        } else if !self.detected_multiplet_integrals.is_empty() {
            Some(self.detected_multiplet_integrals.iter().sum())
        } else if !self.fitted_signals.is_empty() {
            Some(self.fitted_signals.iter().map(|s| s.integral).sum())
        } else {
            None
        };

        let h_discrepancy = match (measured_h, self.expected_formula_protons) {
            (Some(m), Some(exp)) => Some(m - (exp as f64)),
            _ => None,
        };

        let unassigned_lines = if let Some(ref audit) = self.last_residual_audit {
            let ev_unass = self
                .evidence_graph
                .as_ref()
                .map(|g| g.unassigned_observations().len())
                .unwrap_or(0);
            audit.unassigned_windows.len().max(ev_unass)
        } else if let Some(ref g) = self.evidence_graph {
            g.unassigned_observations().len()
        } else {
            self.picked_peaks
                .iter()
                .filter(|pk| {
                    !pk.is_solvent_or_impurity
                        && !self.fitted_signals.iter().any(|s| {
                            pk.ppm >= s.lo_ppm && pk.ppm <= s.hi_ppm && s.target_id.is_some()
                        })
                })
                .count()
        };

        (rms, measured_h, h_discrepancy, unassigned_lines)
    }

    /// FNV-1a 64-bit hash of the exact ordered atoms and bonds of `mol` (`S2`).
    /// Sensitive to atom-index permutations even when canonical SMILES are identical.
    pub fn hash_ordered_molecule(mol: &Molecule) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        feed(&(mol.atoms.len() as u64).to_le_bytes());
        for a in &mol.atoms {
            feed(&[
                a.z,
                a.formal_charge as u8,
                a.explicit_hydrogens.unwrap_or(0),
                a.aromatic as u8,
            ]);
            feed(&a.isotope.unwrap_or(0).to_le_bytes());
            feed(a.symbol.as_bytes());
            feed(&[0xff]);
        }
        feed(&(mol.bonds.len() as u64).to_le_bytes());
        for b in &mol.bonds {
            feed(&(b.a as u32).to_le_bytes());
            feed(&(b.b as u32).to_le_bytes());
            let kind = format!("{:?}", b.kind);
            feed(kind.as_bytes());
        }
        h
    }

    /// Canonical active molecule extracted from `octet` (using `active_molecule_subgraph()`,
    /// falling back to `octet.scene` only when the subgraph is empty). Shared by all `fit_structure_*`
    /// storage and verification paths so salts/multi-fragment canvases always agree (`R6 S1`).
    pub fn current_octet_active_molecule(octet: &ChemDrawPanel) -> Option<Molecule> {
        let active = octet.active_molecule_subgraph();
        let scene = if !active.atoms.is_empty() {
            &active
        } else if !octet.scene.atoms.is_empty() {
            &octet.scene
        } else {
            return None;
        };
        let mol = Molecule::from(scene);
        (!mol.atoms.is_empty()).then_some(mol)
    }

    /// Order-sensitive structure signature of the active molecule displayed in `octet` (`S2`).
    pub fn current_octet_structure_sig(octet: &ChemDrawPanel) -> Option<u64> {
        Self::current_octet_active_molecule(octet).map(|mol| Self::hash_ordered_molecule(&mol))
    }

    fn active_structure_matches_fit(&self) -> bool {
        let Some(ref mol) = self.active_structure_molecule else {
            return true;
        };
        let has_refined = self.fitted_signals.iter().any(|s| s.qm_refined);
        let smiles_ok = match self.fit_structure_smiles.as_deref() {
            Some(fit_smi) => write_canonical_smiles(mol) == fit_smi,
            None => !has_refined,
        };
        let sig_ok = match self.fit_structure_sig {
            Some(fit_sig) => Self::hash_ordered_molecule(mol) == fit_sig,
            None => !has_refined,
        };
        smiles_ok && sig_ok
    }

    /// Canonical SMILES of the active molecule displayed in `octet`, if non-empty (`S1`).
    pub fn current_octet_canonical_smiles(octet: &ChemDrawPanel) -> Option<String> {
        let mol = Self::current_octet_active_molecule(octet)?;
        let smi = write_canonical_smiles(&mol);
        (!smi.trim().is_empty()).then_some(smi)
    }

    /// True when the current `octet` structure (canonical SMILES AND exact atom ordering) matches
    /// the structure `fitted_signals` belong to (`S1` / `S2`).
    pub fn fitted_signals_match_structure(&self, octet: &ChemDrawPanel) -> bool {
        let cur_smi = Self::current_octet_canonical_smiles(octet);
        let cur_sig = Self::current_octet_structure_sig(octet);
        let has_refined = self.fitted_signals.iter().any(|s| s.qm_refined);
        let smiles_ok = match (self.fit_structure_smiles.as_deref(), cur_smi.as_deref()) {
            (Some(fit_smi), Some(cur_smi)) => fit_smi == cur_smi,
            (Some(_), None) => false,
            (None, Some(_)) => !has_refined,
            (None, None) => true,
        };
        let sig_ok = match (self.fit_structure_sig, cur_sig) {
            (Some(fit_sig), Some(cur_sig)) => fit_sig == cur_sig,
            (Some(_), None) => false,
            (None, Some(_)) => !has_refined,
            (None, None) => true,
        };
        smiles_ok && sig_ok
    }

    /// Select signal `sig_idx` and propagate bidirectional highlight across 1D peaks,
    /// 2D cross-peaks, and 2D structure atoms.
    ///
    /// When `fitted_signals` were made for an earlier structure (`S1`), atom and cross-peak
    /// highlights are suppressed so zero wrong atoms on the new molecule are highlighted.
    pub fn select_signal_and_cross_highlight(&mut self, sig_idx: usize, octet: &mut ChemDrawPanel) {
        self.selected_signal_idx = Some(sig_idx);
        let Some(sig) = self.fitted_signals.get(sig_idx).cloned() else {
            return;
        };
        let struct_matches = self.fitted_signals_match_structure(octet);
        if struct_matches {
            let canvas_atoms = octet.active_local_atoms_to_canvas(&sig.atom_indices);
            self.highlighted_atom_indices = canvas_atoms.clone();
            octet.highlighted_nmr_atoms = canvas_atoms.iter().copied().collect();
            octet.hovered_atom_idx = canvas_atoms.first().copied();
            self.selected_cross_peak_idx = self.cross_peaks_2d.iter().position(|cp| {
                cp.atom_indices.iter().any(|a| sig.atom_indices.contains(a))
                    || (cp.f2_ppm - sig.center_ppm).abs() <= 0.12
            });
        } else {
            self.highlighted_atom_indices.clear();
            octet.highlighted_nmr_atoms.clear();
            octet.hovered_atom_idx = None;
            self.selected_cross_peak_idx = None;
        }
        self.selected_peak_idx = self
            .picked_peaks
            .iter()
            .enumerate()
            .filter(|(_, pk)| !pk.is_solvent_or_impurity)
            .min_by(|(_, a), (_, b)| {
                (a.ppm - sig.center_ppm)
                    .abs()
                    .total_cmp(&(b.ppm - sig.center_ppm).abs())
            })
            .filter(|(_, pk)| (pk.ppm - sig.center_ppm).abs() <= 0.15)
            .map(|(idx, _)| idx);
        octet.hovered_peak_idx = self.selected_peak_idx;
    }

    /// Bidirectional link: given a whole-canvas 2D atom index, highlight matching 1D peaks,
    /// fitted signals, and 2D cross-peaks (converting to active-molecule local numbering).
    pub fn highlight_from_atom(&mut self, atom_idx: usize, octet: &mut ChemDrawPanel) {
        self.highlighted_atom_indices = vec![atom_idx];
        octet.hovered_atom_idx = Some(atom_idx);
        octet.highlighted_nmr_atoms.clear();
        octet.highlighted_nmr_atoms.insert(atom_idx);
        let local_idx = octet.canvas_atom_to_active_local(atom_idx);
        if self.fitted_signals_match_structure(octet) {
            if let Some(li) = local_idx {
                if let Some(sig_idx) = self
                    .fitted_signals
                    .iter()
                    .position(|s| s.atom_indices.contains(&li))
                {
                    self.selected_signal_idx = Some(sig_idx);
                    let center = self.fitted_signals[sig_idx].center_ppm;
                    self.selected_peak_idx = self
                        .picked_peaks
                        .iter()
                        .position(|pk| (pk.ppm - center).abs() <= 0.15);
                    octet.hovered_peak_idx = self.selected_peak_idx;
                }
            }
        }
        self.selected_cross_peak_idx = local_idx.and_then(|li| {
            self.cross_peaks_2d
                .iter()
                .position(|cp| cp.atom_indices.contains(&li))
        });
    }

    /// Bidirectional link: given a 2D HSQC cross-peak index, highlight its 2D atoms (mapped to
    /// whole-canvas numbering), 1D peaks, and fitted signal.
    pub fn highlight_from_cross_peak(&mut self, cp_idx: usize, octet: &mut ChemDrawPanel) {
        self.selected_cross_peak_idx = Some(cp_idx);
        let Some(cp) = self.cross_peaks_2d.get(cp_idx).cloned() else {
            return;
        };
        let canvas_atoms = octet.active_local_atoms_to_canvas(&cp.atom_indices);
        self.highlighted_atom_indices = canvas_atoms.clone();
        octet.highlighted_nmr_atoms = canvas_atoms.iter().copied().collect();
        octet.hovered_atom_idx = canvas_atoms.first().copied();
        self.selected_peak_idx = self
            .picked_peaks
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.ppm - cp.f2_ppm)
                    .abs()
                    .total_cmp(&(b.ppm - cp.f2_ppm).abs())
            })
            .filter(|(_, pk)| (pk.ppm - cp.f2_ppm).abs() <= 0.15)
            .map(|(idx, _)| idx);
        octet.hovered_peak_idx = self.selected_peak_idx;
        if self.fitted_signals_match_structure(octet) {
            if let Some(sig_idx) = self.fitted_signals.iter().position(|s| {
                s.atom_indices.iter().any(|a| cp.atom_indices.contains(a))
                    || (s.center_ppm - cp.f2_ppm).abs() <= 0.12
            }) {
                self.selected_signal_idx = Some(sig_idx);
            }
        }
    }

    /// Synchronize 2D structure predictions, expected proton count, EvidenceGraph,
    /// provisional signals, and 2D cross-peaks from [`ChemDrawPanel`].
    ///
    /// Explicit callers (e.g. `2. Predict`) may replace another trace's refined `fitted_signals`.
    pub fn sync_from_octet_workbench(
        &mut self,
        octet: &ChemDrawPanel,
        external_cross_peaks: &[CrossPeak2dLink],
    ) {
        self.sync_from_octet_workbench_inner(octet, external_cross_peaks, true);
    }

    /// Passive sync from [`ChemDrawPanel`] that ALWAYS refreshes non-signal metadata (expected
    /// proton count, `EvidenceGraph`, and predicted 2D HSQC cross-peaks) while preserving another
    /// 1H trace's QM-refined `fitted_signals` (`B1` / `S1`).
    pub fn sync_from_octet_workbench_preserving_foreign_refined(
        &mut self,
        octet: &ChemDrawPanel,
        external_cross_peaks: &[CrossPeak2dLink],
    ) {
        self.sync_from_octet_workbench_inner(octet, external_cross_peaks, false);
    }

    fn sync_from_octet_workbench_inner(
        &mut self,
        octet: &ChemDrawPanel,
        external_cross_peaks: &[CrossPeak2dLink],
        allow_replace_foreign_refined: bool,
    ) {
        self.expected_formula_protons =
            parse_formula_proton_count(&octet.cached_props.formula_hill);

        if let Some(ref assign) = octet.auto_assign_result {
            let sig = octet_auto_assign_signature(assign);
            let changed = self
                .last_synced_octet_assign_sig
                .is_some_and(|prev| prev != sig);
            if self.evidence_graph.is_none() || changed {
                let exp_lbl = format!("{} 1D", assign.nucleus);
                if let Ok(graph) = EvidenceGraph::from_chem_assignments(assign, &exp_lbl) {
                    self.evidence_graph = Some(graph);
                }
            }
            self.last_synced_octet_assign_sig = Some(sig);
        } else {
            self.last_synced_octet_assign_sig = None;
        }

        let has_1h_trace = self
            .traces
            .iter()
            .any(|t| crate::workbook::trace_1d_nucleus(t) == "1H");
        let protect_1h_on_non_1h = self.active_trace_is_non_1h() && has_1h_trace;

        let local_to_canvas = octet.active_molecule_local_to_canvas_map();
        if !external_cross_peaks.is_empty() {
            self.cross_peaks_2d = external_cross_peaks.to_vec();
        } else if (!protect_1h_on_non_1h
            && self.last_synced_octet_revision != octet.prediction_revision)
            || self.cross_peaks_2d.is_empty()
        {
            let mut hsqc = Vec::new();
            for (hi, hs) in octet.cached_1h.iter().enumerate() {
                if let Some(cs) = octet
                    .cached_13c
                    .iter()
                    .find(|c| c.atom_indices.iter().any(|a| hs.atom_indices.contains(a)))
                {
                    let label = hs
                        .atom_indices
                        .first()
                        .and_then(|&li| local_to_canvas.get(li).copied())
                        .and_then(|ci| octet.scene.atoms.get(ci).map(|a| (a, ci)))
                        .map(|(a, ci)| format!("{}{}:CH", a.label, ci + 1))
                        .unwrap_or_else(|| format!("HSQC-{}", hi + 1));
                    hsqc.push(CrossPeak2dLink {
                        id: format!("hsqc_{}", hi),
                        experiment: ExperimentKind::Hsqc,
                        f2_ppm: hs.ppm,
                        f1_ppm: cs.ppm,
                        intensity: hs.integral.max(1.0),
                        atom_indices: hs.atom_indices.clone(),
                        observation_id: None,
                        target_id: None,
                        label,
                    });
                }
            }
            self.cross_peaks_2d = hsqc;
        }

        let active_id = self.active_trace_id().map(str::to_string);
        let trace_changed = self.fitted_signals_trace_id != active_id;
        // S2: A passive sync must NEVER replace QM-refined fits — not even on the owner's own
        // page. Keep refined fits intact until the user explicitly clicks `2. Predict`.
        let preserve_refined =
            !allow_replace_foreign_refined && self.fitted_signals.iter().any(|s| s.qm_refined);
        let need_signal_rebuild = !protect_1h_on_non_1h
            && !preserve_refined
            && (self.fitted_signals.is_empty()
                || self.last_synced_octet_revision != octet.prediction_revision
                || trace_changed);
        if need_signal_rebuild {
            let mut one_to_one_pred_map: Vec<Option<usize>> =
                vec![None; self.detected_multiplets.len()];
            if octet.auto_assign_result.is_none()
                && !self.detected_multiplets.is_empty()
                && !octet.cached_1h.is_empty()
            {
                let is_solvent_mult = |m_center: f64| {
                    self.picked_peaks
                        .iter()
                        .any(|pk| pk.is_solvent_or_impurity && (pk.ppm - m_center).abs() <= 0.03)
                };
                let major_j_count = |mult_str: &str, js: &[f64]| -> usize {
                    let ml = mult_str.trim().to_ascii_lowercase();
                    match ml.as_str() {
                        "s" | "br" | "brs" => 0,
                        "q" | "qd" => 3,
                        "t" | "td" | "dt" => 2,
                        _ => {
                            let big = js.iter().filter(|j| j.is_finite() && j.abs() > 3.5).count();
                            big.max(1)
                        }
                    }
                };
                let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
                for (mi, m) in self.detected_multiplets.iter().enumerate() {
                    if is_solvent_mult(m.center_ppm) {
                        continue;
                    }
                    let m_maj = major_j_count(&m.label, &m.j_values_hz());
                    for (pi, hs) in octet.cached_1h.iter().enumerate() {
                        let shift_diff = (hs.ppm - m.center_ppm).abs();
                        if shift_diff > 0.90 {
                            continue;
                        }
                        let p_maj = major_j_count(&hs.multiplicity, &hs.couplings_hz);
                        let mult_pen = if (m_maj == 0) != (p_maj == 0) {
                            1.2
                        } else if m_maj != p_maj {
                            0.45
                        } else {
                            0.0
                        };
                        pairs.push((shift_diff + mult_pen, mi, pi));
                    }
                }
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut used_m = vec![false; self.detected_multiplets.len()];
                let mut used_p = vec![false; octet.cached_1h.len()];
                for (score, mi, pi) in pairs {
                    if !used_m[mi] && !used_p[pi] && score <= 1.25 {
                        used_m[mi] = true;
                        used_p[pi] = true;
                        one_to_one_pred_map[mi] = Some(pi);
                    }
                }
            }

            let mut next_sigs = Vec::new();
            if !self.detected_multiplets.is_empty() {
                for (mi, m) in self.detected_multiplets.iter().enumerate() {
                    let m_lo = m.range_ppm.0.min(m.range_ppm.1) - 0.02;
                    let m_hi = m.range_ppm.0.max(m.range_ppm.1) + 0.02;
                    let matched_assign = octet.auto_assign_result.as_ref().and_then(|a| {
                        a.assignments.iter().find(|entry| {
                            entry
                                .experimental_ppm
                                .is_some_and(|p| (p - m.center_ppm).abs() <= 0.12)
                        })
                    });
                    let matched_pred_idx = if matched_assign.is_none() {
                        one_to_one_pred_map.get(mi).copied().flatten()
                    } else {
                        None
                    };
                    let atom_indices = matched_assign
                        .map(|a| a.atom_indices.clone())
                        .or_else(|| {
                            matched_pred_idx
                                .and_then(|pi| octet.cached_1h.get(pi))
                                .map(|s| s.atom_indices.clone())
                        })
                        .unwrap_or_default();
                    let target_id = matched_assign
                        .map(|a| format!("tgt_grp_{}", a.group_idx))
                        .or_else(|| matched_pred_idx.map(|pi| format!("tgt_grp_{pi}")));
                    let atom_label = matched_assign
                        .map(|a| a.label.clone())
                        .or_else(|| {
                            matched_pred_idx
                                .and_then(|pi| octet.cached_1h.get(pi))
                                .and_then(|hs| {
                                    hs.assignment_label.clone().or_else(|| {
                                        hs.atom_indices
                                            .first()
                                            .and_then(|&li| local_to_canvas.get(li).copied())
                                            .and_then(|ci| {
                                                octet
                                                    .scene
                                                    .atoms
                                                    .get(ci)
                                                    .map(|a| format!("{}{}", a.label, ci + 1))
                                            })
                                    })
                                })
                        })
                        .unwrap_or_else(|| format!("Sig-{}", multiplet_letter_id(mi)));
                    let integral = self
                        .detected_multiplet_integrals
                        .get(mi)
                        .copied()
                        .unwrap_or(1.0);
                    let fwhm = m
                        .peaks
                        .first()
                        .and_then(|p| p.fwhm_hz)
                        .filter(|&w| w > 0.0)
                        .unwrap_or(1.4);
                    let mut sig = FittedSignalRecord {
                        signal_id: format!("sig_{mi}"),
                        multiplet_idx: Some(mi),
                        observation_id: None,
                        target_id,
                        atom_indices,
                        atom_label,
                        center_ppm: m.center_ppm,
                        lo_ppm: m_lo,
                        hi_ppm: m_hi,
                        multiplicity: m.label.clone(),
                        signed_couplings_hz: m.j_values_hz(),
                        line_centers_ppm: m.peaks.iter().map(|p| p.ppm).collect(),
                        line_amplitudes: m.peaks.iter().map(|p| p.intensity).collect(),
                        fwhm_hz: fwhm,
                        rms_residual: m.intensity_rmsd,
                        r_squared: (1.0 - m.intensity_rmsd).clamp(0.0, 1.0),
                        integral,
                        fit_model: MultipletFitModel::FirstOrder,
                        ..FittedSignalRecord::default()
                    };
                    if let Some((w_ppm, w_obs)) = self.extract_active_trace_window(m_lo, m_hi) {
                        let obs_mhz = self.active_obs_mhz().max(100.0);
                        let half_w_ppm = (fwhm * 0.5) / obs_mhz;
                        let mut fit_y = vec![0.0_f64; w_ppm.len()];
                        for (c_ppm, amp) in m.peaks.iter().map(|p| (p.ppm, p.intensity)) {
                            for (k, &p) in w_ppm.iter().enumerate() {
                                let dx = (p - c_ppm) / half_w_ppm.max(1e-6);
                                fit_y[k] += amp / (1.0 + dx * dx);
                            }
                        }
                        let raw_res: Vec<f64> = fit_y
                            .iter()
                            .zip(w_obs.iter())
                            .map(|(&f, &o)| f - o)
                            .collect();
                        let sse: f64 = raw_res.iter().map(|r| r * r).sum();
                        sig.rms_residual = (sse / (raw_res.len().max(1) as f64)).sqrt();
                        sig.window_ppm = w_ppm;
                        sig.window_fitted = fit_y;
                        sig.residual_sparkline = sample_residual_sparkline(&raw_res, 36);
                    }
                    next_sigs.push(sig);
                }
            } else {
                for (hi, hs) in octet.cached_1h.iter().enumerate() {
                    let span = (hs.couplings_hz.iter().map(|j| j.abs()).sum::<f64>() + 12.0)
                        / octet.spectrometer_mhz.max(100.0);
                    let lo = hs.ppm - span.max(0.04);
                    let hi_b = hs.ppm + span.max(0.04);
                    let atom_label = hs
                        .atom_indices
                        .first()
                        .and_then(|&li| local_to_canvas.get(li).copied())
                        .and_then(|ci| octet.scene.atoms.get(ci).map(|a| (a, ci)))
                        .map(|(a, ci)| format!("{}{}", a.label, ci + 1))
                        .unwrap_or_else(|| format!("H-{}", hi + 1));
                    let mut sig = FittedSignalRecord {
                        signal_id: format!("pred_sig_{hi}"),
                        multiplet_idx: None,
                        observation_id: None,
                        target_id: Some(format!("tgt_grp_{hi}")),
                        atom_indices: hs.atom_indices.clone(),
                        atom_label,
                        center_ppm: hs.ppm,
                        lo_ppm: lo,
                        hi_ppm: hi_b,
                        multiplicity: hs.multiplicity.as_str().to_string(),
                        signed_couplings_hz: hs.couplings_hz.clone(),
                        line_centers_ppm: vec![hs.ppm],
                        line_amplitudes: vec![hs.integral.max(1.0)],
                        fwhm_hz: 1.5,
                        rms_residual: 0.0,
                        r_squared: 1.0,
                        integral: hs.integral,
                        fit_model: MultipletFitModel::FirstOrder,
                        ..FittedSignalRecord::default()
                    };
                    if let Some((w_ppm, w_obs)) = self.extract_active_trace_window(lo, hi_b) {
                        let obs_mhz = self.active_obs_mhz().max(100.0);
                        let lines = nmr_core::chem_render::expand_multiplet_lines_hz(
                            hs.multiplicity.as_str(),
                            &hs.couplings_hz,
                        );
                        let half_w = 0.75 / obs_mhz;
                        let obs_max = w_obs
                            .iter()
                            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                            .max(1e-6);
                        let mut fit_y = vec![0.0_f64; w_ppm.len()];
                        for (off_hz, rel_amp) in lines {
                            let lp = hs.ppm + off_hz / obs_mhz;
                            let la = rel_amp * hs.integral.max(1.0);
                            for (k, &p) in w_ppm.iter().enumerate() {
                                let dx = (p - lp) / half_w.max(1e-6);
                                fit_y[k] += la / (1.0 + dx * dx);
                            }
                        }
                        let fit_max = fit_y
                            .iter()
                            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                            .max(1e-6);
                        let scale = obs_max / fit_max;
                        for y in &mut fit_y {
                            *y *= scale;
                        }
                        let raw_res: Vec<f64> = fit_y
                            .iter()
                            .zip(w_obs.iter())
                            .map(|(&f, &o)| f - o)
                            .collect();
                        let sse: f64 = raw_res.iter().map(|r| r * r).sum();
                        sig.rms_residual = (sse / (raw_res.len().max(1) as f64)).sqrt();
                        sig.window_ppm = w_ppm;
                        sig.window_fitted = fit_y;
                        sig.residual_sparkline = sample_residual_sparkline(&raw_res, 36);
                    }
                    next_sigs.push(sig);
                }
            }
            self.fitted_signals = next_sigs;
            self.fitted_signals_trace_id = active_id;
            self.fit_structure_smiles = Self::current_octet_canonical_smiles(octet);
            self.fit_structure_sig = Self::current_octet_structure_sig(octet);
            if self.fitted_signals.is_empty() {
                self.selected_signal_idx = None;
            } else if trace_changed
                || self
                    .selected_signal_idx
                    .is_none_or(|i| i >= self.fitted_signals.len())
            {
                self.selected_signal_idx = Some(0);
            }
            self.rebuild_global_fitted_and_residual_traces();
            self.rebuild_residual_windows();
            self.last_synced_octet_revision = octet.prediction_revision;
        } else if !preserve_refined
            && !self.active_trace_is_non_1h()
            && !self.fitted_signals.is_empty()
            && (self.fitted_trace_ppm.is_empty()
                || self.fitted_trace_is_13c
                || self.residual_trace_intensities.len() != self.fitted_trace_ppm.len())
        {
            self.rebuild_global_fitted_and_residual_traces();
            self.rebuild_residual_windows();
        }
        let active_sub = octet.active_molecule_subgraph();
        let topo_scene = if !active_sub.atoms.is_empty() {
            &active_sub
        } else {
            &octet.scene
        };
        self.structure_h_topology = StructureHTopology::from_scene_and_1h(
            topo_scene,
            &octet.cached_1h,
            &self.fitted_signals,
        );
        self.active_structure_molecule = Self::current_octet_active_molecule(octet);

        if !self.fitted_signals.is_empty() && !self.fitted_signals_match_structure(octet) {
            // M2: immediately clear stale atom highlights when the structure no longer matches.
            self.highlighted_atom_indices.clear();
            self.selected_cross_peak_idx = None;
        }
        if let Some(ai) = octet.hovered_atom_idx {
            if !self.highlighted_atom_indices.contains(&ai) {
                self.highlighted_atom_indices = vec![ai];
            }
            if let Some(li) = octet.canvas_atom_to_active_local(ai) {
                if let Some(cp_i) = self
                    .cross_peaks_2d
                    .iter()
                    .position(|cp| cp.atom_indices.contains(&li))
                {
                    self.hovered_cross_peak_idx = Some(cp_i);
                }
                if let Some(sig_i) = self
                    .fitted_signals
                    .iter()
                    .position(|s| s.atom_indices.contains(&li))
                {
                    self.selected_signal_idx = Some(sig_i);
                }
            }
        }
    }

    /// Build a complete, validated [`AssignmentDossierInput`] from the live 3-zone Small-Molecule
    /// Workbench state (`ChemDrawPanel` 2D scene/molecule + `Stack1dState` 1D traces, fitted
    /// multiplets, unassigned residual windows, and active [`EvidenceGraph`]).
    pub fn build_assignment_dossier_input(
        &self,
        octet: &ChemDrawPanel,
        title_override: Option<&str>,
    ) -> AssignmentDossierInput {
        let octet_is_stale = octet.is_prediction_stale();
        let fresh_octet;
        let octet_ref: &ChemDrawPanel = if octet_is_stale {
            fresh_octet = octet.fresh_readonly_snapshot();
            &fresh_octet
        } else {
            octet
        };
        let active_is_non_1h = self.active_trace_is_non_1h();
        let h1_idx_opt = if active_is_non_1h {
            self.preferred_1h_trace_idx()
        } else {
            None
        };
        if let Some(h1_idx) = h1_idx_opt {
            let mut tmp = self.clone();
            tmp.activate_trace_page(h1_idx);
            if tmp.last_synced_octet_revision != octet_ref.prediction_revision
                || tmp.fitted_signals_trace_id.as_deref() != tmp.active_trace_id()
                || tmp.fitted_signals.is_empty()
                || octet_is_stale
            {
                tmp.sync_from_octet_workbench(octet_ref, &[]);
            }
            return tmp.build_assignment_dossier_input_inner(octet_ref, title_override);
        }
        // S1: Only preserve refined fits in the dossier when they belong to the ACTIVE trace.
        // When another trace (e.g. H2) is active, rebuild strictly for that active trace!
        let keep_refined = self.fitted_signals_trace_id.as_deref() == self.active_trace_id()
            && self.fitted_signals.iter().any(|s| s.qm_refined);
        if !active_is_non_1h
            && !keep_refined
            && (self.fitted_signals_trace_id.as_deref() != self.active_trace_id()
                || self.last_synced_octet_revision != octet_ref.prediction_revision
                || octet_is_stale)
        {
            let mut tmp = self.clone();
            tmp.sync_from_octet_workbench(octet_ref, &[]);
            return tmp.build_assignment_dossier_input_inner(octet_ref, title_override);
        }
        self.build_assignment_dossier_input_inner(octet_ref, title_override)
    }

    fn build_assignment_dossier_input_inner(
        &self,
        octet: &ChemDrawPanel,
        title_override: Option<&str>,
    ) -> AssignmentDossierInput {
        let active_sub = octet.active_molecule_subgraph();
        let scene_opt = if !active_sub.atoms.is_empty() {
            Some(active_sub)
        } else if !octet.scene.atoms.is_empty() {
            Some(octet.scene.clone())
        } else {
            None
        };
        let molecule_opt = scene_opt.as_ref().map(Molecule::from);
        let canonical_smiles = molecule_opt
            .as_ref()
            .map(write_canonical_smiles)
            .filter(|s| !s.trim().is_empty());

        let formula_opt = (!octet.cached_props.formula_hill.trim().is_empty()
            && octet.cached_props.formula_hill != "-")
            .then(|| octet.cached_props.formula_hill.clone());

        let ref_idx = self.safe_ref_trace_idx();
        let ref_trace_label = self
            .traces
            .get(ref_idx)
            .map(|t| t.label.trim().to_string())
            .filter(|s| !s.is_empty());

        let sample_name = self
            .evidence_graph
            .as_ref()
            .and_then(|g| g.structure_label.clone())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| formula_opt.clone())
            .or_else(|| ref_trace_label.clone());

        let title = title_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| match &sample_name {
                Some(s) => format!("FERRIC Assignment Dossier - {s}"),
                None => "FERRIC Small-Molecule Assignment Dossier".to_string(),
            });

        let solvent = octet
            .prediction_solvent_opt()
            .map(str::to_string)
            .or_else(|| self.effective_prediction_solvent());
        let spectrometer_mhz = self.active_measured_obs_mhz().or_else(|| {
            (octet.spectrometer_mhz.is_finite() && octet.spectrometer_mhz > 0.0)
                .then_some(octet.spectrometer_mhz)
        });

        let mut evidence = if let Some(ref g) = self.evidence_graph {
            g.clone()
        } else if let Some(ref assign) = octet.auto_assign_result {
            let exp_lbl = format!("{} 1D", assign.nucleus);
            EvidenceGraph::from_chem_assignments(assign, &exp_lbl).unwrap_or_else(|_| {
                EvidenceGraph::new(sample_name.clone(), canonical_smiles.clone())
            })
        } else {
            EvidenceGraph::new(sample_name.clone(), canonical_smiles.clone())
        };
        if evidence.structure_label.is_none() {
            evidence.structure_label = sample_name.clone();
        }
        if evidence.canonical_smiles.is_none() {
            evidence.canonical_smiles = canonical_smiles.clone();
        }

        let mut dossier = AssignmentDossierInput::new(title, evidence);
        dossier.sample_name = sample_name;
        dossier.formula = formula_opt;
        dossier.solvent = solvent.clone();
        dossier.spectrometer_mhz = spectrometer_mhz;
        if let Some(mol) = molecule_opt {
            dossier = dossier.with_molecule(mol);
        }
        if let Some(sc) = scene_opt {
            dossier = dossier.with_structure_scene(sc);
        }

        let default_nuc = self.active_nucleus().as_str().to_string();
        for (idx, tr) in self.traces.iter().enumerate() {
            if !(tr.visible || idx == ref_idx) || tr.is_empty() {
                continue;
            }
            let ppm: Vec<f64> = (0..tr.len()).map(|i| tr.effective_ppm(i)).collect();
            let observed: Vec<f64> = (0..tr.len()).map(|i| tr.effective_intensity(i)).collect();
            let (nucleus, tr_mhz, tr_solv, tr_ref) = if let Some(ref att) = tr.raw_spec {
                let sp = &att.0;
                let rf = sp
                    .applied_reference_shift_ppm
                    .map(|offset| ReferencingAudit {
                        reference_compound: sp
                            .solvent
                            .as_deref()
                            .map(|s| format!("{s} solvent lock"))
                            .unwrap_or_else(|| "Applied axis calibration".to_string()),
                        f2_offset_ppm: offset,
                        f1_offset_ppm: None,
                        notes: format!(
                            "phase=({:.1}, {:.1})",
                            sp.phase_applied.0, sp.phase_applied.1
                        ),
                    });
                (
                    sp.experiment.nucleus().as_str().to_string(),
                    (sp.axis.obs_mhz.is_finite() && sp.axis.obs_mhz > 0.0)
                        .then_some(sp.axis.obs_mhz),
                    sp.solvent.clone().or_else(|| solvent.clone()),
                    rf,
                )
            } else {
                (default_nuc.clone(), spectrometer_mhz, solvent.clone(), None)
            };

            let (fitted, residual) = if idx == ref_idx
                && self.fitted_trace_ppm.len() == ppm.len()
                && self.fitted_trace_intensities.len() == ppm.len()
            {
                let res = if self.residual_trace_intensities.len() == ppm.len() {
                    self.residual_trace_intensities.clone()
                } else {
                    Vec::new()
                };
                (self.fitted_trace_intensities.clone(), res)
            } else {
                (Vec::new(), Vec::new())
            };

            let mut spec_entry = DossierSpectrum1D::new(
                if tr.id.trim().is_empty() {
                    format!("spec_1d_{idx}")
                } else {
                    tr.id.clone()
                },
                if tr.label.trim().is_empty() {
                    format!("{nucleus} Spectrum {}", idx + 1)
                } else {
                    tr.label.clone()
                },
                nucleus,
                ppm,
                observed,
            )
            .with_fitted_and_residual(fitted, residual);
            spec_entry.spectrometer_mhz = tr_mhz;
            spec_entry.solvent = tr_solv;
            spec_entry.referencing = tr_ref;
            dossier.spectra_1d.push(spec_entry);
        }

        if dossier.spectra_1d.is_empty() {
            if let Some(ref pred_spec) = self.predicted_overlay_spectrum {
                dossier.spectra_1d.push(DossierSpectrum1D::from_spectrum_1d(
                    "pred_1d", pred_spec, None, None,
                ));
            }
        }

        let obs_mhz = self.active_obs_mhz().max(100.0);
        let mut seen_mult_ids = std::collections::BTreeSet::new();
        for (idx, sig) in self.fitted_signals.iter().enumerate() {
            let (fit, ppm_grid, observed_trace) = if let Some(ref stored_fit) = sig.last_qm_fit {
                let fit = stored_fit.clone();
                let has_grid = sig.window_ppm.len() == fit.fitted_trace.len()
                    && !sig.window_ppm.is_empty()
                    && sig.window_ppm.iter().all(|v| v.is_finite())
                    && fit.fitted_trace.iter().all(|v| v.is_finite());
                let ppm_grid = if has_grid {
                    sig.window_ppm.clone()
                } else {
                    Vec::new()
                };
                let obs_tr: Vec<f64> = if !ppm_grid.is_empty() {
                    let lo_g = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
                    let hi_g = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if let Some((w_ppm, w_obs)) = self.extract_active_trace_window(lo_g, hi_g) {
                        if w_ppm.len() == ppm_grid.len() {
                            w_obs
                        } else {
                            ppm_grid
                                .iter()
                                .map(|&p| interp_ascending_slice(&w_ppm, &w_obs, p))
                                .collect()
                        }
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                (fit, ppm_grid, obs_tr)
            } else {
                let fitted_system = QmSpinSystem {
                    spins: vec![QmSpin::new(sig.atom_label.clone(), sig.center_ppm)],
                    couplings: Vec::new(),
                    field_mhz: obs_mhz,
                };
                let first_order_couplings: Vec<nmr_core::qm_multiplet::FirstOrderCouplingResult> =
                    sig.signed_couplings_hz
                        .iter()
                        .enumerate()
                        .filter(|(_, &j)| j.is_finite())
                        .map(|(k, &j)| nmr_core::qm_multiplet::FirstOrderCouplingResult {
                            label: sig
                                .coupling_labels
                                .get(k)
                                .cloned()
                                .unwrap_or_else(|| format!("|J{}|", k + 1)),
                            n_equivalent: sig
                                .coupling_multiplicity_n
                                .get(k)
                                .copied()
                                .unwrap_or(1)
                                .max(1),
                            j_hz: j.abs(),
                            j_se_hz: 0.0,
                            identifiable: false,
                        })
                        .collect();

                let mut transitions: Vec<QmTransition> = sig
                    .line_centers_ppm
                    .iter()
                    .zip(sig.line_amplitudes.iter())
                    .filter(|(p, a)| p.is_finite() && a.is_finite())
                    .map(|(&shift_ppm, &intensity)| QmTransition {
                        freq_hz: shift_ppm * obs_mhz,
                        shift_ppm,
                        intensity,
                        lower_block: 0,
                        upper_block: 1,
                    })
                    .collect();
                if transitions.is_empty() && sig.center_ppm.is_finite() {
                    transitions.push(QmTransition {
                        freq_hz: sig.center_ppm * obs_mhz,
                        shift_ppm: sig.center_ppm,
                        intensity: sig.integral.max(1.0),
                        lower_block: 0,
                        upper_block: 1,
                    });
                }

                let has_grid = sig.window_ppm.len() == sig.window_fitted.len()
                    && !sig.window_ppm.is_empty()
                    && sig.window_ppm.iter().all(|v| v.is_finite())
                    && sig.window_fitted.iter().all(|v| v.is_finite());
                let (ppm_grid, fitted_trace) = if has_grid {
                    (sig.window_ppm.clone(), sig.window_fitted.clone())
                } else {
                    (Vec::new(), Vec::new())
                };
                let (observed_trace, residual_trace) = if !ppm_grid.is_empty() {
                    let lo_g = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
                    let hi_g = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let obs_tr: Vec<f64> = if let Some((w_ppm, w_obs)) =
                        self.extract_active_trace_window(lo_g, hi_g)
                    {
                        if w_ppm.len() == ppm_grid.len() {
                            w_obs
                        } else {
                            ppm_grid
                                .iter()
                                .map(|&p| interp_ascending_slice(&w_ppm, &w_obs, p))
                                .collect()
                        }
                    } else {
                        Vec::new()
                    };
                    let res_tr = if obs_tr.len() == fitted_trace.len() {
                        fitted_trace
                            .iter()
                            .zip(obs_tr.iter())
                            .map(|(&f, &o)| f - o)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    (obs_tr, res_tr)
                } else {
                    (Vec::new(), Vec::new())
                };

                let fwhm_hz = if sig.fwhm_hz.is_finite() && sig.fwhm_hz > 0.0 {
                    sig.fwhm_hz
                } else {
                    1.4
                };
                let fit = QmFitResult {
                    fit_model: MultipletFitModel::FirstOrder,
                    fitted_system,
                    first_order_couplings,
                    lineshape: QmLineshapeConfig {
                        fwhm_hz,
                        ..QmLineshapeConfig::default()
                    },
                    transitions,
                    fitted_trace,
                    residual_trace,
                    rms_residual: if sig.rms_residual.is_finite() {
                        sig.rms_residual
                    } else {
                        0.0
                    },
                    normalized_rms: if sig.rms_residual.is_finite() {
                        sig.rms_residual
                    } else {
                        0.0
                    },
                    r_squared: if sig.r_squared.is_finite() {
                        sig.r_squared
                    } else {
                        0.0
                    },
                    iterations: 0,
                    total_iterations_all_hypotheses: 0,
                    converged: false,
                    stop_reason: QmStopReason::default(),
                    sign_flips_tested: 0,
                    param_std_errors: QmParamStdErrors {
                        shift_ppm_se: vec![0.0],
                        coupling_hz_se: Vec::new(),
                        fwhm_hz_se: None,
                        shift_ppm_identifiable: vec![false],
                        coupling_hz_identifiable: Vec::new(),
                        fwhm_identifiable: false,
                    },
                    coupling_sign_status: Vec::new(),
                    coupling_sign_delta_chi2: Vec::new(),
                    sign_convention_note: String::new(),
                };
                (fit, ppm_grid, observed_trace)
            };

            let base_id = if sig.signal_id.trim().is_empty() {
                format!("mult_{idx}")
            } else {
                sig.signal_id.clone()
            };
            let mut mult_id = base_id.clone();
            let mut suffix = 1usize;
            while !seen_mult_ids.insert(mult_id.clone()) {
                mult_id = format!("{base_id}_{suffix}");
                suffix += 1;
            }

            let is_first_order = fit.fit_model == MultipletFitModel::FirstOrder;
            let mut mult = QmMultipletFitResult::from_qm_fit(
                mult_id,
                sig.atom_label.clone(),
                default_nuc.clone(),
                ppm_grid,
                observed_trace,
                fit,
            );
            if sig.lo_ppm.is_finite() && sig.hi_ppm.is_finite() {
                mult.lo_ppm = sig.lo_ppm.min(sig.hi_ppm);
                mult.hi_ppm = sig.lo_ppm.max(sig.hi_ppm);
            }
            let valid_obs_id = sig
                .observation_id
                .as_ref()
                .filter(|oid| dossier.evidence.observations.iter().any(|o| &o.id == *oid))
                .cloned();
            let valid_res_ids = valid_obs_id
                .as_ref()
                .and_then(|oid| dossier.evidence.observations.iter().find(|o| &o.id == oid))
                .map(|o| o.assigned_resonance_ids.clone())
                .unwrap_or_default();
            let valid_tgt_ids: Vec<String> = sig
                .target_id
                .iter()
                .filter(|tid| dossier.evidence.targets.iter().any(|t| &t.id == *tid))
                .cloned()
                .collect();
            mult = mult.with_links(
                valid_obs_id,
                valid_res_ids,
                valid_tgt_ids,
                sig.atom_indices.clone(),
            );
            mult.multiplicity = Some(sig.multiplicity.clone());
            if let Some(ratio) = sig.rms_over_sigma {
                mult = mult.with_rms_over_sigma(ratio);
            }
            if !sig.reciprocity_warnings.is_empty() {
                mult = mult.with_reciprocity_warnings(sig.reciprocity_warnings.clone());
            }
            if sig.qm_refined {
                mult.notes = if is_first_order {
                    "First-order multiplet fit (no active structure)".to_string()
                } else {
                    "QM lineshape refined".to_string()
                };
            }
            dossier.multiplets.push(mult);
        }

        let primary_exp_label = dossier
            .spectra_1d
            .first()
            .map(|s| s.label.clone())
            .unwrap_or_else(|| format!("{default_nuc} 1D"));
        let fitted_ranges: Vec<(f64, f64)> = self
            .fitted_signals
            .iter()
            .filter(|s| s.lo_ppm.is_finite() && s.hi_ppm.is_finite())
            .map(|s| {
                (
                    s.lo_ppm.min(s.hi_ppm) - 0.035,
                    s.lo_ppm.max(s.hi_ppm) + 0.035,
                )
            })
            .collect();
        let solv_hints = self.solvent_reference_hints_for_trace();
        if let Some(ref audit) = self.last_residual_audit {
            dossier
                .unassigned_residuals
                .extend(audit.unassigned_windows.iter().cloned());
            dossier
                .fit_residual_windows
                .extend(audit.fit_residual_windows.iter().cloned());
            dossier
                .solvent_reference_windows
                .extend(audit.solvent_reference_windows.iter().cloned());
        } else if self.fitted_trace_ppm.len() >= 5
            && self.fitted_trace_ppm.len() == self.residual_trace_intensities.len()
        {
            let obs_slice = dossier
                .spectra_1d
                .first()
                .filter(|s| s.observed.len() == self.fitted_trace_ppm.len())
                .map(|s| s.observed.as_slice())
                .unwrap_or(&[]);
            let hint_refs: Vec<(f64, f64, &str)> = solv_hints
                .iter()
                .map(|(a, b, s)| (*a, *b, s.as_str()))
                .collect();
            let audit = audit_1d_residuals(
                &self.fitted_trace_ppm,
                &self.residual_trace_intensities,
                obs_slice,
                &fitted_ranges,
                &hint_refs,
                &primary_exp_label,
                &default_nuc,
                5.0,
            );
            dossier
                .unassigned_residuals
                .extend(audit.unassigned_windows);
            dossier
                .fit_residual_windows
                .extend(audit.fit_residual_windows);
            dossier
                .solvent_reference_windows
                .extend(audit.solvent_reference_windows);
        }
        for (wi, rw) in self.residual_windows.iter().enumerate() {
            if rw.unassigned_lines == 0
                || !rw.lo_ppm.is_finite()
                || !rw.hi_ppm.is_finite()
                || !rw.rms_residual.is_finite()
                || !rw.max_abs_residual.is_finite()
            {
                continue;
            }
            let (w_lo, w_hi) = (rw.lo_ppm.min(rw.hi_ppm), rw.lo_ppm.max(rw.hi_ppm));
            let inside_fitted = fitted_ranges
                .iter()
                .any(|&(f_lo, f_hi)| f_hi >= w_lo && f_lo <= w_hi);
            if inside_fitted {
                continue;
            }
            let inside_solv = solv_hints
                .iter()
                .any(|&(s_lo, s_hi, _)| s_hi.max(s_lo) >= w_lo && s_lo.min(s_hi) <= w_hi);
            if inside_solv {
                continue;
            }
            let overlaps = dossier
                .unassigned_residuals
                .iter()
                .any(|existing| existing.hi_ppm >= w_lo && existing.lo_ppm <= w_hi);
            if !overlaps {
                let mut win = UnassignedResidualWindow::new(
                    format!("win_unass_{wi}"),
                    &primary_exp_label,
                    &default_nuc,
                    w_lo,
                    w_hi,
                    rw.rms_residual,
                    rw.max_abs_residual,
                );
                win.classification = Some("unassigned_lines".to_string());
                win.notes = format!("{} unassigned peak(s) in window", rw.unassigned_lines);
                dossier.unassigned_residuals.push(win);
            }
        }

        if !self.fitted_signals.is_empty() && !self.fitted_signals_match_structure(octet) {
            dossier.notes.push(
                "Warning: Refined 1D fits were made for an earlier structure and do not match the currently displayed molecule (atom links suppressed)."
                    .to_string(),
            );
        }
        if let Some(ref sel) = self.active_region_selection {
            dossier.notes.push(format!(
                "Active region lasso: {} ({:.4}..{:.4} ppm, {} pts)",
                sel.experiment_label, sel.lo_ppm, sel.hi_ppm, sel.point_count
            ));
        }

        dossier
    }

    /// Build and render a self-contained zero-CDN HTML5/SVG assignment dossier from the active
    /// small-molecule workbench state, caching the output in [`Self::last_exported_dossier_html`].
    pub fn export_assignment_dossier_html(
        &mut self,
        octet: &ChemDrawPanel,
        title_override: Option<&str>,
    ) -> Result<String, String> {
        let input = self.build_assignment_dossier_input(octet, title_override);
        if let Err(errs) = input.validate() {
            return Err(errs.join("; "));
        }
        let html = render_assignment_dossier_html(&input);
        self.last_exported_dossier_html = Some(html.clone());
        self.status_message = format!(
            "Rendered assignment dossier HTML ({:.1} KB).",
            (html.len() as f64) / 1024.0
        );
        Ok(html)
    }

    /// Build and render a multi-page publication vector `%PDF-1.4` assignment dossier from the
    /// active small-molecule workbench state, caching byte length in
    /// [`Self::last_exported_dossier_pdf_bytes`].
    pub fn export_assignment_dossier_pdf(
        &mut self,
        octet: &ChemDrawPanel,
        title_override: Option<&str>,
    ) -> Result<Vec<u8>, String> {
        let input = self.build_assignment_dossier_input(octet, title_override);
        if let Err(errs) = input.validate() {
            return Err(errs.join("; "));
        }
        let pdf = render_assignment_dossier_pdf(&input);
        self.last_exported_dossier_pdf_bytes = pdf.len();
        self.status_message = format!(
            "Rendered assignment dossier PDF ({:.1} KB).",
            (pdf.len() as f64) / 1024.0
        );
        Ok(pdf)
    }

    /// Convert visible traces (`>= 3`) into [`CohortSample1D`] records for one-click Metabolomics handoff.
    pub fn build_metabolomics_cohort_samples(&self) -> Vec<CohortSample1D> {
        let vis: Vec<&Trace1d> = self.traces.iter().filter(|t| t.visible).collect();
        let half = vis.len() / 2;
        vis.into_iter()
            .enumerate()
            .map(|(i, tr)| {
                let spec = if let Some(ref att) = tr.raw_spec {
                    att.0.clone()
                } else {
                    let first = tr.ppm.first().copied().unwrap_or(10.0);
                    let last = tr.ppm.last().copied().unwrap_or(0.0);
                    let axis = AxisPpm::from_bounds("1H", tr.ppm.len(), first, last, 600.0);
                    Spectrum1D::new(
                        tr.label.clone(),
                        Experiment1DKind::Proton1D,
                        axis,
                        tr.intensities.clone(),
                        None,
                    )
                };
                let group = if i < half.max(1) {
                    "Group A"
                } else {
                    "Group B"
                };
                CohortSample1D {
                    id: tr.label.clone(),
                    group: group.to_string(),
                    spectrum: spec,
                    covariates: std::collections::BTreeMap::new(),
                }
            })
            .collect()
    }

    /// Create a fresh [`Stack1dState`] pre-populated with `traces`, fitted to their chemical
    /// shift envelope, and auto-picked for immediate peak & multiplet inspection.
    pub fn with_traces(traces: Vec<Trace1d>) -> Self {
        let mut s = Self {
            traces,
            ..Self::default()
        };
        s.fit_full_ppm_bounds();
        s.refresh_active_trace_peaks_and_multiplets();
        s
    }

    /// Append a [`Trace1d`] and expand/fit the viewport if this is the first trace loaded.
    pub fn add_trace(&mut self, mut trace: Trace1d) {
        if trace.color_rgba == STACK1D_TRACE_PALETTE[0] && !self.traces.is_empty() {
            trace.color_rgba = default_trace_color(self.traces.len());
        }
        let was_empty = self.traces.is_empty();
        self.traces.push(trace);
        if was_empty {
            self.fit_full_ppm_bounds();
            self.refresh_active_trace_peaks_and_multiplets();
        }
    }

    /// Global `(min_ppm, max_ppm)` chemical-shift envelope across all loaded traces.
    pub fn global_ppm_bounds(&self) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for tr in &self.traces {
            if let Some((a, b)) = tr.ppm_bounds() {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        if lo.is_finite() && hi.is_finite() && hi > lo {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Compute the smart default chemical-shift window (`UI-B4`):
    /// when the active trace is `1H` and the raw sweep exceeds `16 ppm`, fits the data-driven
    /// signal bounding box (points above `noise_median + 6 * MAD`, plus picked peaks) with a 10%
    /// margin clamped inside `[-1.0, 12.0]`, falling back to `[-0.5, 10.5]`.
    fn compute_default_ppm_bounds(&self) -> Option<(f64, f64)> {
        let (lo, hi) = self.global_ppm_bounds()?;
        let is_1h = self
            .traces
            .get(self.safe_ref_trace_idx())
            .is_some_and(|tr| {
                if tr.raw_spec.is_some() {
                    crate::workbook::trace_1d_nucleus(tr) == "1H"
                } else {
                    crate::workbook::trace_1d_nucleus(tr) == "1H"
                        || tr.label.to_ascii_uppercase().contains("1H")
                        || tr.id.to_ascii_lowercase().contains("1h")
                }
            });

        if is_1h && (hi - lo) > 16.0 {
            if let Some(tr) = self.traces.get(self.safe_ref_trace_idx()) {
                let n = tr.len();
                let stride = (n / 16_384).max(1);
                let mut sample_vals: Vec<f64> = (0..n)
                    .step_by(stride)
                    .map(|i| tr.effective_intensity(i))
                    .filter(|v| v.is_finite())
                    .collect();
                if !sample_vals.is_empty() {
                    sample_vals.sort_by(|a, b| a.total_cmp(b));
                    let median = sample_vals[sample_vals.len() / 2];
                    let mut devs: Vec<f64> =
                        sample_vals.iter().map(|&v| (v - median).abs()).collect();
                    devs.sort_by(|a, b| a.total_cmp(b));
                    let mad = devs[devs.len() / 2];
                    let max_abs = tr.max_abs_effective();
                    let thresh = if mad > 1e-18 {
                        median + 6.0 * mad
                    } else if max_abs > 1e-18 {
                        median + max_abs * 1e-3
                    } else {
                        f64::INFINITY
                    };

                    let mut sig_lo = f64::INFINITY;
                    let mut sig_hi = f64::NEG_INFINITY;
                    for i in 0..n {
                        let p = tr.effective_ppm(i);
                        if (-1.5..=13.5).contains(&p) && tr.effective_intensity(i) > thresh {
                            sig_lo = sig_lo.min(p);
                            sig_hi = sig_hi.max(p);
                        }
                    }
                    for pk in &self.picked_peaks {
                        if (-1.5..=13.5).contains(&pk.ppm) {
                            sig_lo = sig_lo.min(pk.ppm);
                            sig_hi = sig_hi.max(pk.ppm);
                        }
                    }
                    if sig_lo.is_finite() && sig_hi.is_finite() && sig_hi >= sig_lo {
                        let span = (sig_hi - sig_lo).max(0.5);
                        let margin = span * 0.10;
                        let w_lo = (sig_lo - margin).clamp(-1.0, 12.0);
                        let w_hi = (sig_hi + margin).clamp(-1.0, 12.0);
                        if w_hi - w_lo >= 0.2 {
                            return Some((w_lo, w_hi));
                        }
                    }
                }
            }
            return Some((-0.5, 10.5));
        }

        let pad = 0.015 * (hi - lo).max(0.1);
        Some((lo - pad, hi + pad))
    }

    /// Reset `(view_ppm_min, view_ppm_max)`, `y_gain`, and `baseline_y_frac` to the smart default
    /// bounds (`UI-B4`: signal window for wide `1H` sweeps, full bounds otherwise).
    pub fn fit_full_ppm_bounds(&mut self) {
        if let Some((w_lo, w_hi)) = self.compute_default_ppm_bounds() {
            self.view_ppm_min = w_lo;
            self.view_ppm_max = w_hi;
        }
        self.y_gain = 1.0;
        self.baseline_y_frac = 0.82;
        self.zoom_anchor_ppm = None;
        self.multiplet_label_offsets.clear();
    }

    /// Interactive view reset (double-click, rail Full View, context-menu "Reset Full View (zf)"):
    /// pushes the previous window onto `zoom_history` before resetting to the smart default bounds (`UI-C8`).
    pub fn reset_full_view(&mut self) {
        if let Some((w_lo, w_hi)) = self.compute_default_ppm_bounds() {
            self.push_zoom_window(w_lo, w_hi);
        }
        self.y_gain = 1.0;
        self.baseline_y_frac = 0.82;
        self.zoom_anchor_ppm = None;
        self.multiplet_label_offsets.clear();
    }

    /// Fit the raw full acquisition sweep across all loaded traces (used by `zf` / "Full Sweep"),
    /// pushing the previous window onto `zoom_history` (`UI-B4`, `UI-C8`).
    pub fn fit_full_sweep_bounds(&mut self) {
        if let Some((lo, hi)) = self.global_ppm_bounds() {
            let pad = 0.015 * (hi - lo).max(0.1);
            self.push_zoom_window(lo - pad, hi + pad);
        }
        self.y_gain = 1.0;
        self.baseline_y_frac = 0.82;
        self.zoom_anchor_ppm = None;
        self.multiplet_label_offsets.clear();
    }

    #[inline]
    pub fn safe_ref_trace_idx(&self) -> usize {
        self.ref_trace_idx.min(self.traces.len().saturating_sub(1))
    }

    /// Compute the current ROI integration matrix across all traces.
    pub fn evaluate_roi_matrix(&self) -> RoiMatrix {
        compute_roi_matrix(
            &self.traces,
            &self.roi_regions,
            self.safe_ref_trace_idx(),
            self.roi_ratio_formula,
        )
    }

    /// Export the multi-trace ROI kinetics / titration table as a TSV string.
    pub fn export_roi_tsv(&mut self) -> String {
        let tsv = self.evaluate_roi_matrix().to_tsv_string();
        self.last_exported_tsv = Some(tsv.clone());
        tsv
    }

    fn sync_diff_alpha_mode_bounds(&mut self) {
        if matches!(
            self.diff_alpha_mode,
            DifferenceAlphaMode::LeastSquaresRegion { .. }
        ) {
            self.diff_alpha_mode = DifferenceAlphaMode::LeastSquaresRegion {
                ppm_min: self.diff_ref_ppm_min.min(self.diff_ref_ppm_max),
                ppm_max: self.diff_ref_ppm_min.max(self.diff_ref_ppm_max),
                fit_intercept: self.diff_fit_intercept,
            };
        }
    }

    fn ordered_visible_trace_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .traces
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.visible.then_some(i))
            .collect();
        if self.view_mode == Stack1dViewMode::StackedOffset && self.stack_reverse_order {
            indices.reverse();
        }
        indices
    }

    fn reference_intensity_ceiling(&self) -> f64 {
        let max_v = self
            .traces
            .iter()
            .filter(|t| t.visible)
            .fold(0.0_f64, |acc, t| acc.max(t.max_abs_effective()));
        max_v.max(1e-9)
    }

    fn trace_signature_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for (i, tr) in self.traces.iter().enumerate() {
            h ^= (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for &b in tr.id.as_bytes() {
                h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b);
            }
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ (tr.len() as u64);
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ tr.generation;
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ tr.scale.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ tr.shift_offset_ppm.to_bits();
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(tr.visible);
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ tr.covariate.to_bits();
            if let Some((p_lo, p_hi)) = tr.ppm_bounds() {
                h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ p_lo.to_bits();
                h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ p_hi.to_bits();
            }
            if let Some(top) = tr.lod.levels.last() {
                for bk in top {
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ bk.min_val.to_bits();
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ bk.max_val.to_bits();
                }
            } else {
                for &v in &tr.intensities {
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ v.to_bits();
                }
            }
        }
        h
    }
}

/// Render the slim `~38 px` color-coded VnmrJ left vertical mouse-mode rail for the 1D Suite.
///
/// Uses the same five functional color groups as the 2D/3D rail:
/// - **Cyan/Blue** = Navigation (`Zoom`, `Pan`, `Full View`, `Undo Zoom`, `Fit Y`)
/// - **Amber/Gold** = Measure & Reference (`Reference`)
/// - **Emerald/Green** = Pick & Quantify (`Integrate`, `Multiplet`, `Peak Pick`)
/// - **Violet/Purple** = Processing & Scale (`Phase`, `Gain +`, `Gain -`, `Water Suppress`)
/// - **Coral/Red** = Curate (`Delete Selected Peak / Peak Curation`)
fn render_left_vnmrj_rail_1d(ui: &mut egui::Ui, state: &mut Stack1dState, paper_white: bool) {
    #[derive(Clone, Copy)]
    enum Instant1d {
        FullView,
        UndoZoom,
        FitY,
        GainDouble,
        GainHalf,
        WaterSuppress,
        DeleteCurate,
    }

    const INSTANTS: [(Instant1d, Icon1d, RailColorGroup, &str); 7] = [
        (
            Instant1d::FullView,
            Icon1d::FullView,
            RailColorGroup::Navigation,
            "Full View (zf) [Navigation]: Reset chemical-shift bounds and vertical gain = 1x",
        ),
        (
            Instant1d::UndoZoom,
            Icon1d::Undo,
            RailColorGroup::Navigation,
            "Undo Zoom (zp) [Navigation]: Return to previous horizontal zoom window",
        ),
        (
            Instant1d::FitY,
            Icon1d::FitY,
            RailColorGroup::Navigation,
            "Fit Y [Navigation]: Auto-scale vertical peak height to ~75% of current window",
        ),
        (
            Instant1d::GainDouble,
            Icon1d::GainDouble,
            RailColorGroup::ProcessingScale,
            "Increase Vertical Scale (+) [Processing & Scale]: Double vertical peak intensity",
        ),
        (
            Instant1d::GainHalf,
            Icon1d::GainHalf,
            RailColorGroup::ProcessingScale,
            "Decrease Vertical Scale (-) [Processing & Scale]: Halve vertical peak intensity",
        ),
        (
            Instant1d::WaterSuppress,
            Icon1d::WaterSuppress,
            RailColorGroup::ProcessingScale,
            "Water Suppress (ws/wu) [Processing & Scale]: Attenuate residual H2O / HDO solvent resonance (click again to undo)",
        ),
        (
            Instant1d::DeleteCurate,
            Icon1d::DeletePeak,
            RailColorGroup::Curate,
            "Curate / Delete Peak [Curate]: Delete selected peak or enter Peak Curate mode (click × on any peak flag)",
        ),
    ];

    let pad_y = 4.0_f32;
    let divider_h = 8.0_f32;
    let n_modes = ToolMode1d::ALL.len();
    let n_inst = INSTANTS.len();
    let total_h = pad_y * 2.0
        + (n_modes as f32) * RAIL_SLOT_SIZE.y
        + ((n_modes.saturating_sub(1)) as f32) * RAIL_SLOT_GAP_PX
        + divider_h
        + (n_inst as f32) * RAIL_SLOT_SIZE.y
        + ((n_inst.saturating_sub(1)) as f32) * RAIL_SLOT_GAP_PX;

    let (rail_rect, resp) =
        ui.allocate_exact_size(egui::vec2(RAIL_WIDTH_PX, total_h), egui::Sense::click());
    state.last_rail_rect = Some(rail_rect);
    state.last_tool_rail_rects.clear();

    let painter = ui.painter();
    paint_rail_backdrop(painter, rail_rect, paper_white);

    let slot_x = rail_rect.center().x - RAIL_SLOT_SIZE.x * 0.5;
    let mut y = rail_rect.top() + pad_y;
    let mut mode_slots: Vec<(ToolMode1d, egui::Rect)> = Vec::with_capacity(n_modes);
    for tm in ToolMode1d::ALL {
        let r = egui::Rect::from_min_size(egui::pos2(slot_x, y), RAIL_SLOT_SIZE);
        mode_slots.push((tm, r));
        state.last_tool_rail_rects.push((tm, r));
        y += RAIL_SLOT_SIZE.y + RAIL_SLOT_GAP_PX;
    }

    let div_y = y - RAIL_SLOT_GAP_PX + divider_h * 0.5;
    let div_col = if paper_white {
        egui::Color32::from_rgb(203, 213, 225)
    } else {
        egui::Color32::from_rgb(51, 65, 85)
    };
    painter.line_segment(
        [
            egui::pos2(rail_rect.left() + 6.0, div_y),
            egui::pos2(rail_rect.right() - 6.0, div_y),
        ],
        egui::Stroke::new(1.0, div_col),
    );
    y = div_y + divider_h * 0.5;

    let mut inst_slots: Vec<(usize, egui::Rect)> = Vec::with_capacity(n_inst);
    for idx in 0..n_inst {
        let r = egui::Rect::from_min_size(egui::pos2(slot_x, y), RAIL_SLOT_SIZE);
        inst_slots.push((idx, r));
        y += RAIL_SLOT_SIZE.y + RAIL_SLOT_GAP_PX;
    }

    let hover_pos = resp.hover_pos();
    let click_pos = if resp.clicked() {
        resp.interact_pointer_pos()
            .or_else(|| ui.ctx().pointer_latest_pos())
    } else {
        None
    };

    let mut hovered_tooltip: Option<&'static str> = None;

    for (tm, r) in mode_slots {
        let hovered = hover_pos.is_some_and(|p| r.contains(p));
        if hovered {
            hovered_tooltip = Some(tm.tooltip());
        }
        if click_pos.is_some_and(|p| r.contains(p)) {
            state.select_tool_mode(tm);
        }
        let fg = paint_rail_slot(
            painter,
            r,
            tm.color_group(),
            paper_white,
            state.tool_mode == tm,
            hovered,
            true,
        );
        let icon_rect = egui::Rect::from_center_size(
            egui::pos2(r.center().x + 1.5, r.center().y),
            egui::vec2(15.0, 15.0),
        );
        paint_1d_icon(painter, icon_rect, tm.icon(), fg);
    }

    for (idx, r) in inst_slots {
        let (kind, icon, group, tip) = INSTANTS[idx];
        let enabled = match kind {
            Instant1d::UndoZoom => !state.zoom_history.is_empty(),
            Instant1d::WaterSuppress => !state.traces.is_empty(),
            _ => true,
        };
        let active = match kind {
            Instant1d::WaterSuppress => state.has_water_undo_active(),
            Instant1d::DeleteCurate => state.selected_peak_idx.is_some(),
            _ => false,
        };
        let hovered = enabled && hover_pos.is_some_and(|p| r.contains(p));
        if hovered {
            hovered_tooltip = Some(tip);
        }
        if enabled && click_pos.is_some_and(|p| r.contains(p)) {
            match kind {
                Instant1d::FullView => state.reset_full_view(),
                Instant1d::UndoZoom => {
                    let _ = state.undo_zoom();
                }
                Instant1d::FitY => state.fit_y_to_visible_window(),
                Instant1d::GainDouble => {
                    state.y_gain = (state.y_gain * 2.0).clamp(0.001, 100_000.0);
                }
                Instant1d::GainHalf => {
                    state.y_gain = (state.y_gain * 0.5).clamp(0.001, 100_000.0);
                }
                Instant1d::WaterSuppress => {
                    if state.has_water_undo_active() {
                        let _ = state.undo_water_suppression_active_trace();
                    } else {
                        state.pending_water_suppress_1d = true;
                    }
                }
                Instant1d::DeleteCurate => {
                    if let Some(sel) = state.selected_peak_idx {
                        let _ = state.delete_picked_peak(sel);
                    } else {
                        state.select_tool_mode(ToolMode1d::PeakPick);
                        state.status_message =
                            "Peak Curate active: click × on any peak flag or press Delete."
                                .to_string();
                    }
                }
            }
        }
        let fg = paint_rail_slot(painter, r, group, paper_white, active, hovered, enabled);
        let icon_rect = egui::Rect::from_center_size(
            egui::pos2(r.center().x + 1.5, r.center().y),
            egui::vec2(15.0, 15.0),
        );
        paint_1d_icon(painter, icon_rect, icon, fg);
    }

    if let Some(tip) = hovered_tooltip {
        let _ = resp
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(tip);
    }
}

/// Render the self-contained Interactive Multi-Spectrum 1D Comparison, Overlay, Stack, Difference
/// & Kinetics Array Studio inside `ui`.
pub fn render_stack1d_panel(ui: &mut egui::Ui, state: &mut Stack1dState) {
    // Zero-conflict workbook bridge (`(embed_in_workbook, paper_white_canvas)`)
    let (in_workbook, wb_paper_white) = ui
        .ctx()
        .data(|d| d.get_temp::<(bool, bool)>(egui::Id::unique("ferric_wb_cfg")))
        .unwrap_or((false, false));
    let paper_white = state.paper_white_override.unwrap_or(wb_paper_white);

    // Keep legacy `draw_roi_drag_mode` synced if set programmatically
    if state.draw_roi_drag_mode && state.tool_mode == ToolMode1d::Zoom {
        state.tool_mode = ToolMode1d::IntegrateRoi;
    }

    let _ = in_workbook;

    // 1. Single consolidated 1D Process toolbar (`<= 12` primary controls incl. VnmrJ left rail):
    //    Auto-Phase + Baseline + Water + Pick Peaks + Predict 1H/13C + Overlay Pred + Export SVG +
    //    Copy ACS + Table + Advanced (10 top controls + 1 left vertical rail = 11 <= 12)
    //    Optional lightweight Reaction Monitoring banner ONLY when 2+ 1D spectra are open.
    if state.traces.len() >= 2 {
        let mut key: u64 = (state.traces.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for tr in &state.traces {
            let y = tr.intensities();
            key = key.rotate_left(5) ^ (y.len() as u64);
            if let Some(&first) = y.first() {
                key = key.rotate_left(3) ^ first.to_bits();
            }
            if let Some(&mid) = y.get(y.len() / 2) {
                key = key.rotate_left(3) ^ mid.to_bits();
            }
            if let Some(&last) = y.last() {
                key = key.rotate_left(3) ^ last.to_bits();
            }
            key = key.rotate_left(3) ^ tr.covariate.to_bits();
        }
        if key != state.cached_reaction_drift_key {
            state.cached_reaction_drift_key = key;
            state.cached_reaction_drift_alert =
                crate::reaction_panel::quick_detect_stack1d_drift(&state.traces);
        }

        if let Some(alert) = state
            .cached_reaction_drift_alert
            .as_ref()
            .filter(|a| a.is_reacting)
        {
            let fill = egui::Color32::from_rgb(76, 40, 14);
            let fg = egui::Color32::from_rgb(253, 224, 71);
            egui::Frame::NONE
                .fill(fill)
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(alert.summary.as_str())
                                .size(TYPE_CAPTION_PX)
                                .color(fg),
                        );
                        if ui
                            .small_button("Open Reaction Studio")
                            .on_hover_text(
                                "Open Reaction Monitoring Studio with the currently loaded 1D spectra",
                            )
                            .clicked()
                        {
                            state.pending_open_reaction_studio = true;
                        }
                    });
                });
        }
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;

        if ui
            .button(egui::RichText::new("Auto-Phase").size(12.5))
            .on_hover_text("Auto-phase active 1D trace")
            .clicked()
        {
            state.auto_phase_active_trace();
        }
        if ui
            .button(egui::RichText::new("Baseline").size(12.5))
            .on_hover_text("Apply baseline correction to active 1D trace")
            .clicked()
        {
            state.baseline_correct_active_trace();
        }
        let water_lbl = if state.has_water_undo_active() {
            "Undo Water"
        } else {
            "Water"
        };
        if ui
            .button(egui::RichText::new(water_lbl).size(12.5))
            .on_hover_text("Suppress residual H2O / HDO resonance (ws) or restore (wu)")
            .clicked()
        {
            if state.has_water_undo_active() {
                let _ = state.undo_water_suppression_active_trace();
            } else {
                state.pending_water_suppress_1d = true;
            }
        }
        if ui
            .button(egui::RichText::new("Pick Peaks").size(12.5))
            .on_hover_text("Auto-pick peaks and coupled multiplets on active 1D trace")
            .clicked()
        {
            state.refresh_active_trace_peaks_and_multiplets();
        }

        // Predict 1H / 13C quick popover (SMILES or active Octet molecule)
        ui.menu_button(egui::RichText::new("Predict 1H/13C").size(12.5), |ui| {
            ui.set_min_width(275.0);
            ui.label(
                egui::RichText::new("Predict 1D Spectrum (SMILES or 2D Editor)")
                    .size(12.5)
                    .strong(),
            );
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("SMILES:").size(TYPE_CAPTION_PX));
                ui.add(
                    egui::TextEdit::singleline(&mut state.predict_smiles_input)
                        .id_salt("stack1d_predict_smiles_input")
                        .hint_text("e.g. CC(=O)Oc1ccccc1C(=O)O (blank = 2D Editor)")
                        .desired_width(205.0),
                );
            });
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Solvent:").size(TYPE_CAPTION_PX));
                let eff_solv = state.effective_prediction_solvent();
                let selected_lbl = match &state.prediction_solvent_override {
                    None => match eff_solv {
                        Some(s) => format!("Auto ({s})"),
                        None => "Auto (Unreported)".to_string(),
                    },
                    Some(ov) if ov.trim().is_empty() => "Unreported".to_string(),
                    Some(ov) => ov.clone(),
                };
                let prev_override = state.prediction_solvent_override.clone();
                egui::ComboBox::from_id_salt("stack1d_predict_solvent_combo")
                    .selected_text(egui::RichText::new(selected_lbl).size(TYPE_CAPTION_PX))
                    .width(145.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut state.prediction_solvent_override,
                            None,
                            "Auto (Spectrum)",
                        );
                        ui.selectable_value(
                            &mut state.prediction_solvent_override,
                            Some(String::new()),
                            "Unreported",
                        );
                        for s in [
                            "CDCl3",
                            "DMSO-d6",
                            "D2O",
                            "CD3OD",
                            "Acetone-d6",
                            "CD3CN",
                            "C6D6",
                        ] {
                            ui.selectable_value(
                                &mut state.prediction_solvent_override,
                                Some(s.to_string()),
                                s,
                            );
                        }
                    });
                if state.prediction_solvent_override != prev_override {
                    state.on_prediction_solvent_changed();
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let typed = state.predict_smiles_input.trim().to_string();
                let target_smiles = if !typed.is_empty() {
                    typed
                } else {
                    state.active_octet_smiles_hint.clone().unwrap_or_default()
                };
                if ui
                    .button(egui::RichText::new("Predict 1H").size(12.5))
                    .on_hover_text("Queue 1H chemical-shift spectrum prediction")
                    .clicked()
                {
                    state.request_predict_1d(target_smiles.clone(), false);
                    ui.close();
                }
                if ui
                    .button(egui::RichText::new("Predict 13C").size(12.5))
                    .on_hover_text("Queue 13C chemical-shift spectrum prediction")
                    .clicked()
                {
                    state.request_predict_1d(target_smiles, true);
                    ui.close();
                }
            });
            ui.horizontal(|ui| {
                let octet_smiles = state.active_octet_smiles_hint.clone().unwrap_or_default();
                if ui
                    .button(egui::RichText::new("Use Structure (1H)").size(TYPE_CAPTION_PX))
                    .on_hover_text("Pull active molecule from the 2D Structure Studio and predict 1H")
                    .clicked()
                {
                    state.request_predict_1d(octet_smiles.clone(), false);
                    ui.close();
                }
                if ui
                    .button(egui::RichText::new("Use Structure (13C)").size(TYPE_CAPTION_PX))
                    .on_hover_text("Pull active molecule from the 2D Structure Studio and predict 13C")
                    .clicked()
                {
                    state.request_predict_1d(octet_smiles, true);
                    ui.close();
                }
            });
            if state.predicted_overlay_spectrum.is_some() {
                ui.separator();
                ui.checkbox(
                    &mut state.show_predicted_overlay,
                    "Overlay Predicted 1H / 13C",
                );
                ui.checkbox(
                    &mut state.predicted_overlay_mirror,
                    "Amber Mirror Mode (Inverted Below Baseline)",
                );
                if ui.button("Clear Predicted Overlay").clicked() {
                    state.clear_predicted_overlay();
                    ui.close();
                }
            }
        });

        // Direct Overlay Predicted 1H / 13C toggle pill
        let has_pred = state.predicted_overlay_spectrum.is_some();
        let pred_matches_active = state.predicted_overlay_matches_active_nucleus();
        let pred_active = has_pred && pred_matches_active && state.show_predicted_overlay;
        let pred_txt = if pred_active {
            egui::RichText::new("Overlay Pred")
                .size(12.5)
                .strong()
                .color(if paper_white {
                    egui::Color32::from_rgb(180, 83, 9)
                } else {
                    egui::Color32::from_rgb(251, 191, 36)
                })
        } else {
            egui::RichText::new("Overlay Pred").size(12.5)
        };
        if ui
            .add(egui::Button::selectable(pred_active, pred_txt))
            .on_hover_text(if has_pred && pred_matches_active {
                "Toggle amber/mirror overlay of predicted 1H / 13C spectrum on the same ppm scale"
            } else if has_pred {
                "Attached predicted overlay belongs to a different nucleus; click to predict for the active trace"
            } else {
                "No predicted spectrum attached yet; use Predict 1H/13C to generate an amber/mirror overlay"
            })
            .clicked()
        {
            if has_pred && pred_matches_active {
                state.show_predicted_overlay = !state.show_predicted_overlay;
                state.status_message = if state.show_predicted_overlay {
                    format!("Showing predicted overlay '{}'.", state.predicted_overlay_label)
                } else {
                    "Hidden predicted 1D overlay.".to_string()
                };
            } else {
                let target = if !state.predict_smiles_input.trim().is_empty() {
                    state.predict_smiles_input.trim().to_string()
                } else {
                    state.active_octet_smiles_hint.clone().unwrap_or_default()
                };
                state.request_predict_1d(target, state.active_trace_is_13c());
                state.pending_model_load_request = true;
                state.show_predicted_overlay = true;
            }
        }

        // 1-Click Export bar: Export SVG + Copy ACS Journal String
        if ui
            .button(egui::RichText::new("Export SVG").size(12.5))
            .on_hover_text("1-Click Export: copy publication 1200x640 vector SVG to clipboard")
            .clicked()
        {
            let svg = state.export_current_svg(1200, 640);
            ui.ctx().copy_text(svg);
        }
        if ui
            .button(egui::RichText::new("Copy ACS").size(12.5))
            .on_hover_text("1-Click Export: copy ACS-formatted NMR journal string to clipboard")
            .clicked()
        {
            let acs = state.build_acs_journal_string();
            ui.ctx().copy_text(acs);
        }

        let insp_summary = if !state.show_1d_analysis_drawer {
            format!("Table ({} pk)", state.picked_peaks.len())
        } else {
            match state.selected_inspector_tab {
                InspectorTab1d::Peaks => format!("Table: Peaks ({})", state.picked_peaks.len()),
                InspectorTab1d::Multiplets => {
                    format!("Table: Multiplets ({})", state.detected_multiplets.len())
                }
                InspectorTab1d::Integrals => {
                    format!("Table: Integrals ({})", state.roi_regions.len())
                }
                InspectorTab1d::PhaseBaseline => "Table: Processing".to_string(),
                InspectorTab1d::MultiTraceStack => {
                    format!("Table: Stack ({})", state.traces.len())
                }
                InspectorTab1d::Signals => {
                    format!("Table: Signals ({})", state.fitted_signals.len())
                }
                InspectorTab1d::Assignments => "Table: Assignments".to_string(),
                InspectorTab1d::Residuals => {
                    format!("Table: Residuals ({})", state.residual_windows.len())
                }
                InspectorTab1d::Simulation => "Table: Simulation".to_string(),
            }
        };
        egui::ComboBox::from_id_salt("stack1d_inspector_combo")
            .selected_text(insp_summary)
            .width(136.0)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(!state.show_1d_analysis_drawer, "Hidden")
                    .clicked()
                {
                    state.show_1d_analysis_drawer = false;
                }
                ui.separator();
                let pk_lbl = format!("Peaks ({})", state.picked_peaks.len());
                let mp_lbl = format!("Multiplets ({})", state.detected_multiplets.len());
                let in_lbl = format!("Integrals ({})", state.roi_regions.len());
                let st_lbl = format!("Stack ({})", state.traces.len());
                let sg_lbl = format!("Signals ({})", state.fitted_signals.len());
                let rs_lbl = format!("Residuals ({})", state.residual_windows.len());
                let mut entries = vec![
                    (InspectorTab1d::Peaks, pk_lbl.as_str()),
                    (InspectorTab1d::Multiplets, mp_lbl.as_str()),
                    (InspectorTab1d::Integrals, in_lbl.as_str()),
                    (InspectorTab1d::PhaseBaseline, "Processing"),
                    (InspectorTab1d::MultiTraceStack, st_lbl.as_str()),
                ];
                if state.small_mol_3zone_mode || !state.fitted_signals.is_empty() {
                    entries.extend([
                        (InspectorTab1d::Signals, sg_lbl.as_str()),
                        (InspectorTab1d::Assignments, "Assignments"),
                        (InspectorTab1d::Residuals, rs_lbl.as_str()),
                        (InspectorTab1d::Simulation, "Simulation"),
                    ]);
                }
                for (tab, label) in entries {
                    if ui
                        .selectable_label(
                            state.show_1d_analysis_drawer && state.selected_inspector_tab == tab,
                            label,
                        )
                        .clicked()
                    {
                        state.selected_inspector_tab = tab;
                        state.show_1d_analysis_drawer = true;
                    }
                }
            });

        ui.menu_button(egui::RichText::new("Advanced").size(12.5), |ui| {
            ui.set_min_width(220.0);
            if ui.button("Full View (zf)").clicked() {
                state.reset_full_view();
                ui.close();
            }
            if ui.button("Fit Y to Window").clicked() {
                state.fit_y_to_visible_window();
                ui.close();
            }
            if ui
                .add_enabled(
                    !state.zoom_history.is_empty(),
                    egui::Button::new("Undo Zoom (zp)"),
                )
                .clicked()
            {
                state.undo_zoom();
                ui.close();
            }
            ui.checkbox(&mut state.show_params_card, "Acquisition Params Card");
            ui.checkbox(&mut state.show_journal_card, "Journal Multiplet Card");
            if !state.fitted_trace_intensities.is_empty() || state.small_mol_3zone_mode {
                ui.separator();
                let is_13c = state.active_trace_is_13c();
                let primary_lbl = if state.active_trace_is_predicted() {
                    if is_13c {
                        "Predicted 13C"
                    } else {
                        "Predicted"
                    }
                } else {
                    "Measured"
                };
                ui.checkbox(&mut state.show_measured_trace, primary_lbl);
                let fit_matches_active =
                    !state.fitted_trace_ppm.is_empty() && state.fitted_curves_match_active_trace();
                if !is_13c || fit_matches_active {
                    ui.checkbox(&mut state.show_fitted_trace, "Fitted");
                    ui.checkbox(&mut state.show_residual_trace, "Residual");
                }
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Go to ppm:").size(11.0));
                let go_resp = ui.add(
                    egui::TextEdit::singleline(&mut state.goto_ppm_input)
                        .hint_text("ppm")
                        .desired_width(68.0),
                );
                let enter = go_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if ui.small_button("Go").clicked() || enter {
                    if let Ok(target_ppm) = state.goto_ppm_input.trim().parse::<f64>() {
                        state.recenter_to_ppm(target_ppm);
                        ui.close();
                    }
                }
            });
            ui.separator();
            ui.label(egui::RichText::new("View Mode").size(11.0).weak());
            for mode in Stack1dViewMode::ALL {
                if ui
                    .selectable_value(&mut state.view_mode, mode, mode.label())
                    .changed()
                    && mode != Stack1dViewMode::SuperimposedOverlay
                {
                    state.selected_inspector_tab = InspectorTab1d::MultiTraceStack;
                    state.show_1d_analysis_drawer = true;
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("1H Showcase").clicked() {
                let tr = build_clean_1h_showcase_trace();
                state.traces = vec![tr];
                state.roi_regions.clear();
                state.ref_trace_idx = 0;
                state.view_mode = Stack1dViewMode::SuperimposedOverlay;
                state.target_total_protons = 12.0;
                state.zoom_history.clear();
                state.zoom_redo_stack.clear();
                state.fit_full_ppm_bounds();
                state.refresh_active_trace_peaks_and_multiplets();
                state.status_message =
                    "Loaded 600 MHz Ethyl 2-acetoxybenzoate 1H showcase spectrum.".to_string();
                ui.close();
            }
            if ui.button("Kinetics Sample").clicked() {
                let (traces, rois) = build_kinetics_demo_traces();
                state.traces = traces;
                state.roi_regions = rois;
                state.covariate_kind = CovariateKind::TimeMinutes;
                state.ref_trace_idx = 0;
                state.zoom_history.clear();
                state.zoom_redo_stack.clear();
                state.fit_full_ppm_bounds();
                state.refresh_active_trace_peaks_and_multiplets();
                state.status_message = "Loaded 8-trace reaction kinetics 1D array.".to_string();
                ui.close();
            }
            if ui.button("STD Sample").clicked() {
                let (traces, rois) = build_std_difference_demo_traces();
                state.traces = traces;
                state.roi_regions = rois;
                state.covariate_kind = CovariateKind::TimeSeconds;
                state.ref_trace_idx = 0;
                state.view_mode = Stack1dViewMode::DifferenceSpectrum;
                state.selected_inspector_tab = InspectorTab1d::MultiTraceStack;
                state.diff_ref_ppm_min = 1.05;
                state.diff_ref_ppm_max = 1.35;
                state.diff_alpha_mode = DifferenceAlphaMode::LeastSquaresRegion {
                    ppm_min: 1.05,
                    ppm_max: 1.35,
                    fit_intercept: false,
                };
                state.zoom_history.clear();
                state.zoom_redo_stack.clear();
                state.fit_full_ppm_bounds();
                state.y_gain = 3.2;
                state.refresh_active_trace_peaks_and_multiplets();
                state.status_message =
                    "Loaded 5-trace STD-NMR difference array (OLS α matched on [1.05, 1.35] ppm)."
                        .to_string();
                ui.close();
            }
            if !state.traces.is_empty() {
                ui.separator();
                if state.traces.len() >= 3 && ui.button("Send to Metabolomics").clicked() {
                    state.pending_send_to_metabolomics = true;
                    ui.close();
                }
                if ui.button("Clear Traces").clicked() {
                    state.traces.clear();
                    state.roi_regions.clear();
                    state.picked_peaks.clear();
                    state.detected_multiplets.clear();
                    state.detected_multiplet_integrals.clear();
                    state.formatted_journal_report.clear();
                    state.zoom_history.clear();
                    state.zoom_redo_stack.clear();
                    state.zoom_anchor_ppm = None;
                    state.status_message = "Cleared 1D traces.".to_string();
                    ui.close();
                }
            }
            let theme_lbl = if paper_white {
                "Dark Theme"
            } else {
                "Paper Theme"
            };
            if ui.button(theme_lbl).clicked() {
                state.paper_white_override = Some(!paper_white);
                ui.close();
            }
        });

        if let Some(c_ppm) = state.cursor_ppm {
            if let Some(ref_tr) = state.traces.get(state.safe_ref_trace_idx()) {
                let obs_mhz = state.active_obs_mhz();
                let val = ref_tr.sample_at_ppm(c_ppm);
                let snr = val.abs() / state.estimated_noise_sigma.max(1e-12);
                ui.separator();
                ui.label(
                    egui::RichText::new(format!(
                        "δ {c_ppm:.4} ppm | {:.1} Hz | I {val:.2e} | S/N {snr:.1}",
                        c_ppm * obs_mhz
                    ))
                    .monospace()
                    .size(TYPE_CAPTION_PX),
                );
            }
        }
    });

    #[cfg(not(target_arch = "wasm32"))]
    if state.show_native_open_bar {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("1D Folder / File Path:").strong());
            let resp = ui.add(
                egui::TextEdit::singleline(&mut state.native_open_path_input)
                    .hint_text(
                        "Enter Bruker folder, pdata/1, 1r, fid, .jdx, .ucsf/.usf, or .zip path…",
                    )
                    .desired_width(440.0),
            );
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (ui.button("Load Path").clicked() || enter)
                && !state.native_open_path_input.trim().is_empty()
            {
                let cleaned =
                    crate::ingest_panel::sanitize_user_path_input(&state.native_open_path_input);
                if !cleaned.is_empty() {
                    state.native_open_path_input = cleaned.clone();
                    state.pending_open_native_path = Some(cleaned);
                }
            }
            if ui.small_button("×").clicked() {
                state.show_native_open_bar = false;
            }
        });
    }

    if state.traces.is_empty() {
        state.last_plot_rect = None;
        state.last_rail_rect = None;
        state.last_tool_rail_rects.clear();
        ui.add_space(10.0);
        ui.label(
            "No 1D spectra loaded. Drop a Bruker folder, .zip, .jdx, or .ucsf/.usf onto the window to begin.",
        );
        return;
    }

    // Ensure picked peaks exist on first render if traces were populated directly into `state.traces`
    if state.picked_peaks.is_empty() && state.detected_multiplets.is_empty() {
        state.refresh_active_trace_peaks_and_multiplets();
    }

    // Keep `last_exported_tsv` synced when `show_tsv_preview` is enabled
    if state.show_tsv_preview && !state.roi_regions.is_empty() {
        state.last_exported_tsv = Some(state.evaluate_roi_matrix().to_tsv_string());
    }

    // Optional 1-line inline contextual sub-bar ONLY when an interactive modal tool is active
    match state.tool_mode {
        ToolMode1d::IntegrateRoi => {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Integrate [I]: Drag across any peak/multiplet to add an integral; click an integral bracket on plot to normalize (1H/2H/3H), split, or delete.",
                    )
                    .size(11.0)
                    .weak(),
                );
                if ui.small_button("Done").clicked() {
                    state.select_tool_mode(ToolMode1d::Zoom);
                }
            });
        }
        ToolMode1d::Multiplet => {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Multiplet [M]: Drag across a coupled multiplet to extract J-couplings, splitting tree rungs, and journal characterization.",
                    )
                    .size(11.0)
                    .weak(),
                );
                if ui.small_button("Auto-Analyze All").clicked() {
                    state.analyze_active_trace_multiplets();
                }
                if ui.small_button("Done").clicked() {
                    state.select_tool_mode(ToolMode1d::Zoom);
                }
            });
        }
        ToolMode1d::Reference => {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Reference [R]: Hover & click any peak on the spectrum to set its exact chemical shift (TMS, CDCl3, DMSO-d6, D2O, or custom ppm).",
                    )
                    .size(11.0)
                    .weak(),
                );
                if ui.small_button("Done").clicked() {
                    state.select_tool_mode(ToolMode1d::Zoom);
                }
            });
        }
        ToolMode1d::RegionLasso => {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Region Lasso [L]: Drag a 1D ppm window on canvas to capture peaks, fitted multiplets, residuals & EvidenceGraph links.",
                    )
                    .size(11.0)
                    .weak(),
                );
                if state.active_region_selection.is_some()
                    && ui
                        .button(egui::RichText::new("Copy Selection Context").size(11.5))
                        .clicked()
                {
                    if let Some(md) = state.copy_selection_context_markdown() {
                        ui.ctx().copy_text(md);
                    }
                }
                if state.active_region_selection.is_some()
                    && ui.button(egui::RichText::new("Clear").size(11.5)).clicked()
                {
                    state.clear_region_selection();
                }
                if ui.small_button("Done").clicked() {
                    state.select_tool_mode(ToolMode1d::Zoom);
                }
            });
        }
        _ => {}
    }

    // 2. Slim color-coded VnmrJ left vertical rail + 1D Spectrum Canvas (`>= 65%` viewport area)
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        render_left_vnmrj_rail_1d(ui, state, paper_white);
        paint_interactive_1d_canvas(ui, state, paper_white);
    });

    if !state.show_1d_analysis_drawer {
        return;
    }

    ui.add_space(3.0);
    // Connected folder-style tabs seamlessly joined to the inspector frame below
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let pk_lbl = format!("Peaks ({})", state.picked_peaks.len());
        let mp_lbl = format!("Multiplets ({})", state.detected_multiplets.len());
        let in_lbl = format!("Integrals ({})", state.roi_regions.len());
        let st_lbl = format!("Stack ({})", state.traces.len());
        let sg_lbl = format!("Signals ({})", state.fitted_signals.len());
        let rs_lbl = format!("Residuals ({})", state.residual_windows.len());
        let tabs: Vec<(InspectorTab1d, &str)> = if state.small_mol_3zone_mode {
            vec![
                (InspectorTab1d::Signals, sg_lbl.as_str()),
                (InspectorTab1d::Peaks, pk_lbl.as_str()),
                (InspectorTab1d::Integrals, in_lbl.as_str()),
                (InspectorTab1d::Assignments, "Assignments"),
                (InspectorTab1d::Residuals, rs_lbl.as_str()),
                (InspectorTab1d::Simulation, "Simulation"),
            ]
        } else {
            vec![
                (InspectorTab1d::Peaks, pk_lbl.as_str()),
                (InspectorTab1d::Multiplets, mp_lbl.as_str()),
                (InspectorTab1d::Integrals, in_lbl.as_str()),
                (InspectorTab1d::PhaseBaseline, "Processing"),
                (InspectorTab1d::MultiTraceStack, st_lbl.as_str()),
            ]
        };
        for (tab, label) in tabs {
            if draw_folder_tab_themed(ui, label, state.selected_inspector_tab == tab, paper_white)
                .clicked()
            {
                state.selected_inspector_tab = tab;
            }
        }
    });
    let (drawer_fill, drawer_border) = if paper_white {
        (
            egui::Color32::from_rgb(255, 255, 255),
            egui::Color32::from_rgb(148, 163, 184),
        )
    } else {
        (
            egui::Color32::from_rgb(15, 21, 32),
            egui::Color32::from_rgb(68, 86, 114),
        )
    };
    egui::Frame::group(ui.style())
        .fill(drawer_fill)
        .stroke(egui::Stroke::new(1.0, drawer_border))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.scope(|ui| {
                // Keep drawer text, headers, striped rows, and controls legible whenever
                // `paper_white` disagrees with the outer `egui::Context` theme.
                let target_dark = !paper_white;
                if ui.style().visuals.dark_mode != target_dark {
                    ui.style_mut().visuals = if paper_white {
                        egui::Visuals::light()
                    } else {
                        egui::Visuals::dark()
                    };
                }
                match state.selected_inspector_tab {
                    InspectorTab1d::Peaks => render_peaks_inspector_tab(ui, state),
                    InspectorTab1d::Multiplets => render_multiplets_inspector_tab(ui, state),
                    InspectorTab1d::Integrals => render_integrals_inspector_tab(ui, state),
                    InspectorTab1d::PhaseBaseline => render_phase_baseline_inspector_tab(ui, state),
                    InspectorTab1d::MultiTraceStack => {
                        render_multitrace_stack_inspector_tab(ui, state)
                    }
                    InspectorTab1d::Signals => render_signals_inspector_tab(ui, state, None),
                    InspectorTab1d::Assignments => {
                        render_assignments_inspector_tab(ui, state, None)
                    }
                    InspectorTab1d::Residuals => render_residuals_inspector_tab(ui, state),
                    InspectorTab1d::Simulation => render_simulation_inspector_tab(ui, state, None),
                }
            });
        });
}

fn render_peaks_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    ui.horizontal_wrapped(|ui| {
        ui.strong("Peak Picker:");
        ui.label("Min SNR:");
        if ui
            .add(
                egui::DragValue::new(&mut state.picker_min_snr)
                    .range(1.5..=5000.0)
                    .speed(0.2)
                    .fixed_decimals(1),
            )
            .changed()
        {
            state.refresh_active_trace_peaks_and_multiplets();
        }
        if ui.button("Re-Pick Peaks").clicked() {
            state.refresh_active_trace_peaks_and_multiplets();
        }
        if ui
            .button("+ Add Peak")
            .on_hover_text("Add a peak near cursor (or viewport center); or Left-Click in [K] mode / Right-Click anywhere on plot")
            .clicked()
        {
            let seed_ppm = state
                .cursor_ppm
                .unwrap_or(0.5 * (state.view_ppm_min + state.view_ppm_max));
            let _ = state.add_manual_peak_at_or_near_ppm(seed_ppm, true);
        }
        if !state.picked_peaks.is_empty()
            && ui
                .button("Clear Peaks")
                .on_hover_text("Clear all picked 1D peaks")
                .clicked()
        {
            state.push_undo_snapshot("Clear 1D peaks");
            state.picked_peaks.clear();
            state.selected_peak_idx = None;
        }
        ui.checkbox(&mut state.show_threshold_bar, "Threshold Bar");
        ui.checkbox(&mut state.show_peak_labels, "Peak Labels");
        ui.checkbox(&mut state.peak_labels_in_hz, "Hz Units");
        if !state.picked_peaks.is_empty() && ui.button("Copy Peaks TSV").clicked() {
            let tsv = state.export_peaks_tsv();
            ui.ctx().copy_text(tsv);
            state.status_message = format!(
                "Copied {} picked peaks (TSV) to clipboard.",
                state.picked_peaks.len()
            );
        }
    });
    ui.label(
        egui::RichText::new(
            "Click/drag peak flags on plot to select/move · Right-click plot to add · Edit δ/Note inline",
        )
        .weak()
        .size(11.0),
    );

    if let Some(sel_idx) = state.selected_peak_idx {
        if let Some(sel_pk) = state.picked_peaks.get(sel_idx).cloned() {
            ui.add_space(2.0);
            let mut snap_sel = false;
            let mut delete_sel = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Selected Peak #{} ({:.4} ppm):",
                        sel_idx + 1,
                        sel_pk.ppm
                    ))
                    .color(egui::Color32::from_rgb(125, 211, 252))
                    .strong(),
                );
                if ui
                    .small_button("Snap Apex")
                    .on_hover_text("Snap selected peak to local trace maximum")
                    .clicked()
                {
                    snap_sel = true;
                }
                if ui
                    .small_button("Delete Peak")
                    .on_hover_text("Remove selected peak (Delete / Backspace)")
                    .clicked()
                {
                    delete_sel = true;
                }
                ui.separator();
                ui.label("Reference ->");
                let mut ref_target: Option<f64> = None;
                let presets: &[(&str, f64)] = match state.active_nucleus() {
                    Nucleus1D::C13 => &[
                        ("TMS 0.00", 0.00),
                        ("CDCl3 77.16", 77.16),
                        ("DMSO-d6 39.52", 39.52),
                        ("CD3OD 49.00", 49.00),
                        ("Acetone 29.84", 29.84),
                    ],
                    _ => &[
                        ("TMS 0.00", 0.00),
                        ("CDCl3 7.26", 7.26),
                        ("DMSO-d6 2.50", 2.50),
                        ("D2O 4.79", 4.79),
                        ("CD3OD 3.31", 3.31),
                        ("CD3CN 1.94", 1.94),
                    ],
                };
                for &(lbl, tgt) in presets {
                    if ui.small_button(lbl).clicked() {
                        ref_target = Some(tgt);
                    }
                }
                ui.separator();
                ui.label("Target δ:");
                ui.add(
                    egui::DragValue::new(&mut state.custom_ref_target_ppm)
                        .speed(0.01)
                        .fixed_decimals(4),
                );
                if ui.small_button("Apply").clicked() {
                    ref_target = Some(state.custom_ref_target_ppm);
                }
                if let Some(tgt) = ref_target {
                    state.reference_selected_peak_to_ppm(sel_idx, tgt);
                }
            });
            if delete_sel {
                let _ = state.delete_picked_peak(sel_idx);
            } else if snap_sel {
                let _ = state.snap_picked_peak_to_apex(sel_idx);
            }
        }
    }

    if state.picked_peaks.is_empty() {
        ui.label(
            egui::RichText::new(
                "No peaks picked. Click '+ Add Peak', right-click anywhere on the 1D trace, use [K] Peak Pick, or lower 'Min SNR'.",
            )
            .weak(),
        );
        return;
    }

    let mut zoom_req: Option<usize> = None;
    let mut delete_req: Option<usize> = None;
    let mut move_req: Option<(usize, f64)> = None;
    let total_peaks = state.picked_peaks.len();
    let page_size = if state.small_mol_3zone_mode {
        let avail_rows_h = (ui.available_height() - 44.0).max(60.0);
        ((avail_rows_h / 23.0).floor() as usize).clamp(3, 18)
    } else {
        6usize
    };
    let mut page_start = if state.small_mol_3zone_mode && total_peaks > page_size {
        let id = egui::Id::unique("zone3_peaks_page_offset");
        let saved = ui.ctx().data(|d| d.get_temp::<usize>(id)).unwrap_or(0);
        saved.min(total_peaks.saturating_sub(page_size))
    } else {
        0
    };
    if state.small_mol_3zone_mode && total_peaks > page_size {
        ui.horizontal(|ui| {
            let end = (page_start + page_size).min(total_peaks);
            ui.label(
                egui::RichText::new(format!(
                    "Peaks {}-{} of {}",
                    page_start + 1,
                    end,
                    total_peaks
                ))
                .size(11.0)
                .weak(),
            );
            if page_start > 0 && ui.button(egui::RichText::new("Prev").size(11.0)).clicked() {
                page_start = page_start.saturating_sub(page_size);
            }
            if end < total_peaks && ui.button(egui::RichText::new("Next").size(11.0)).clicked() {
                page_start = (page_start + page_size).min(total_peaks.saturating_sub(1));
            }
        });
        ui.ctx().data_mut(|d| {
            d.insert_temp::<usize>(egui::Id::unique("zone3_peaks_page_offset"), page_start);
        });
    }
    let page_end = if state.small_mol_3zone_mode && total_peaks > page_size {
        (page_start + page_size).min(total_peaks)
    } else {
        total_peaks
    };
    let scroll_h = if state.small_mol_3zone_mode {
        (ui.available_height() - 2.0).clamp(60.0, 420.0)
    } else {
        145.0
    };
    egui::ScrollArea::vertical()
        .id_salt("stack1d_peaks_table_scroll")
        .max_height(scroll_h)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_peaks_grid")
                .striped(true)
                .spacing([10.0, 2.0])
                .show(ui, |ui| {
                    ui.strong("#");
                    ui.strong("δ (ppm)");
                    ui.strong("ν (Hz)");
                    ui.strong("Intensity");
                    ui.strong("SNR");
                    ui.strong("FWHM (Hz)");
                    ui.strong("Note / Label");
                    ui.strong("");
                    ui.end_row();

                    for i in page_start..page_end {
                        let is_sel = state.selected_peak_idx == Some(i);
                        let (mut ppm_edit, hz_val, height_val, snr_val, fwhm_val, is_solv) = {
                            let pk = &state.picked_peaks[i];
                            (
                                pk.ppm,
                                pk.hz,
                                pk.height,
                                pk.snr,
                                pk.fwhm_hz,
                                pk.is_solvent_or_impurity,
                            )
                        };
                        let _ = is_solv;
                        if ui
                            .selectable_label(is_sel, format!("{}", i + 1))
                            .on_hover_text("Click to zoom to peak & auto-fit Y")
                            .clicked()
                        {
                            zoom_req = Some(i);
                        }
                        if ui
                            .add(
                                egui::DragValue::new(&mut ppm_edit)
                                    .speed(0.0005)
                                    .fixed_decimals(4),
                            )
                            .on_hover_text("Drag or type to adjust peak chemical shift (ppm)")
                            .changed()
                        {
                            move_req = Some((i, ppm_edit));
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(format!("{hz_val:.1}")).monospace(),
                            )
                            .clicked()
                        {
                            zoom_req = Some(i);
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(format!("{height_val:.3e}")).monospace(),
                            )
                            .clicked()
                        {
                            zoom_req = Some(i);
                        }
                        ui.monospace(format!("{snr_val:.1}"));
                        ui.monospace(format!("{fwhm_val:.2}"));
                        ui.add(
                            egui::TextEdit::singleline(&mut state.picked_peaks[i].note)
                                .desired_width(135.0)
                                .hint_text("assignment / note"),
                        );
                        ui.horizontal(|ui| {
                            if ui
                                .small_button("Jump")
                                .on_hover_text("Center & zoom 1D viewport onto this peak")
                                .clicked()
                            {
                                zoom_req = Some(i);
                            }
                            if ui.small_button("×").on_hover_text("Delete peak").clicked() {
                                delete_req = Some(i);
                            }
                        });
                        ui.end_row();
                    }
                });
        });

    if let Some(rm) = delete_req {
        let _ = state.delete_picked_peak(rm);
    } else if let Some((mi, new_ppm)) = move_req {
        let _ = state.move_picked_peak_to_ppm(mi, new_ppm);
    } else if let Some(zi) = zoom_req {
        state.custom_ref_target_ppm = state.picked_peaks.get(zi).map(|p| p.ppm).unwrap_or(0.0);
        state.zoom_to_peak(zi);
    }
}

fn render_multiplets_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    ui.horizontal_wrapped(|ui| {
        if ui.button("Analyze Multiplets").clicked() {
            state.analyze_active_trace_multiplets();
        }
        ui.label("Total H:");
        if ui
            .add(
                egui::DragValue::new(&mut state.target_total_protons)
                    .range(0.0..=500.0)
                    .speed(0.5)
                    .fixed_decimals(1),
            )
            .changed()
        {
            state.refresh_active_trace_peaks_and_multiplets();
        }
        ui.checkbox(&mut state.show_multiplet_boxes, "Header Boxes");
        ui.checkbox(&mut state.show_j_trees, "Splitting J-Trees");
        ui.checkbox(&mut state.show_journal_card, "On-Canvas Report Card");
        ui.separator();
        let mut style_changed = false;
        for (st, lbl) in [
            (PublicationStyle::Acs, "ACS"),
            (PublicationStyle::Joc, "JOC"),
            (PublicationStyle::Rsc, "RSC"),
            (PublicationStyle::Nature, "Nature"),
        ] {
            if ui
                .selectable_value(&mut state.journal_style, st, lbl)
                .changed()
            {
                style_changed = true;
            }
        }
        if style_changed {
            state.reformat_journal_report();
        }
        if !state.formatted_journal_report.is_empty() && ui.button("Copy Report").clicked() {
            ui.ctx().copy_text(state.formatted_journal_report.clone());
            state.status_message =
                "Copied journal NMR characterization report to clipboard.".to_string();
        }
    });

    if state.detected_multiplets.is_empty() {
        ui.label(
            egui::RichText::new(
                "No multiplets detected yet. Click 'Analyze Multiplets' or drag across a multiplet with the [M] tool.",
            )
            .weak(),
        );
        return;
    }

    let mut zoom_mult: Option<usize> = None;
    let mut norm_req: Option<(usize, f64)> = None;
    let mut del_mult: Option<usize> = None;
    ui.add_space(2.0);
    egui::ScrollArea::vertical()
        .id_salt("stack1d_multiplet_table_scroll")
        .max_height(135.0)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_multiplet_grid")
                .striped(true)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    ui.strong("ID");
                    ui.strong("Range (ppm)");
                    ui.strong("δ (ppm)");
                    ui.strong("Class");
                    ui.strong("J (Hz)");
                    ui.strong("Integral (H)");
                    ui.strong("Normalize");
                    ui.strong("");
                    ui.end_row();
                    for (mi, m) in state.detected_multiplets.iter().enumerate() {
                        let is_sel = state.selected_multiplet_idx == Some(mi);
                        let id_str = multiplet_letter_id(mi);
                        let m_lo = m.range_ppm.0.min(m.range_ppm.1);
                        let m_hi = m.range_ppm.0.max(m.range_ppm.1);
                        if ui
                            .selectable_label(is_sel, egui::RichText::new(&id_str).strong())
                            .on_hover_text("Click to zoom into multiplet & auto-fit Y")
                            .clicked()
                        {
                            zoom_mult = Some(mi);
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(format!("{m_hi:.3}..{m_lo:.3}")).monospace(),
                            )
                            .clicked()
                        {
                            zoom_mult = Some(mi);
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(format!("{:.3}", m.center_ppm)).monospace(),
                            )
                            .clicked()
                        {
                            zoom_mult = Some(mi);
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(m.class.as_str()).monospace(),
                            )
                            .clicked()
                        {
                            zoom_mult = Some(mi);
                        }
                        let js = m
                            .j_values_hz()
                            .into_iter()
                            .map(|j| format!("{j:.1}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        ui.monospace(if js.is_empty() { "—".to_string() } else { js });
                        let integ = state
                            .detected_multiplet_integrals
                            .get(mi)
                            .copied()
                            .unwrap_or(0.0);
                        let h_txt = match m.proton_count {
                            Some(pc) => format!("{integ:.2} ({pc}H)"),
                            None => format!("{integ:.2e}"),
                        };
                        ui.monospace(h_txt);
                        ui.horizontal(|ui| {
                            for (lbl, nh) in [("1H", 1.0), ("2H", 2.0), ("3H", 3.0)] {
                                if ui.small_button(lbl).clicked() {
                                    norm_req = Some((mi, nh));
                                }
                            }
                        });
                        if ui.small_button("×").clicked() {
                            del_mult = Some(mi);
                        }
                        ui.end_row();
                    }
                });
        });

    if let Some((mi, nh)) = norm_req {
        state.normalize_multiplet_integral_to(mi, nh);
    } else if let Some(rm) = del_mult {
        if rm < state.detected_multiplets.len() {
            state.detected_multiplets.remove(rm);
            if rm < state.detected_multiplet_integrals.len() {
                state.detected_multiplet_integrals.remove(rm);
            }
            if state.selected_multiplet_idx == Some(rm) {
                state.selected_multiplet_idx = None;
            }
            state.reformat_journal_report();
        }
    } else if let Some(mi) = zoom_mult {
        state.zoom_to_multiplet(mi);
    }
}

fn render_integrals_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    ui.horizontal_wrapped(|ui| {
        ui.strong("Integral Regions:");
        ui.checkbox(&mut state.show_integral_curves, "Show S-Curves");
        if ui
            .button("Use Integrate Tool [I]")
            .on_hover_text("Activate drag-to-integrate tool on the spectrum")
            .clicked()
        {
            state.select_tool_mode(ToolMode1d::IntegrateRoi);
        }
        if !state.roi_regions.is_empty() && ui.button("Copy Integrals TSV").clicked() {
            let tsv = state.export_roi_tsv();
            ui.ctx().copy_text(tsv);
            state.status_message = "Copied ROI integrals TSV to clipboard.".to_string();
        }
        if !state.roi_regions.is_empty() && ui.button("Clear All").clicked() {
            state.push_undo_snapshot("Clear 1D integrals");
            state.roi_regions.clear();
            state.active_integral_popover = None;
        }
        ui.label(
            egui::RichText::new(
                "Drag across peaks with [I] to add; Shift+Drag zooms; click row to zoom & fit Y",
            )
            .weak()
            .size(TYPE_CAPTION_PX),
        );
    });

    if state.roi_regions.is_empty() {
        ui.label(
            egui::RichText::new("No manual integral regions yet. Select [I] on the left tool rail and drag across any peak.")
                .weak(),
        );
        return;
    }

    let mut zoom_roi: Option<usize> = None;
    let mut norm_roi: Option<(usize, f64)> = None;
    let mut split_roi: Option<usize> = None;
    let mut del_roi: Option<usize> = None;
    egui::ScrollArea::vertical()
        .id_salt("stack1d_integrals_table_scroll")
        .max_height(135.0)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_integrals_grid")
                .striped(true)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    ui.strong("Region");
                    ui.strong("Bounds (ppm)");
                    ui.strong("Norm (H)");
                    ui.strong("Raw Area");
                    ui.strong("Slope Corr");
                    ui.strong("Actions");
                    ui.end_row();

                    let ref_tr_opt = state.traces.get(state.safe_ref_trace_idx());
                    let norm_scale = state.integral_norm_scale;
                    for j in 0..state.roi_regions.len() {
                        let (lo, hi) = state.roi_regions[j].ordered_bounds();
                        let slope = state.roi_regions[j].edge_baseline_correction;
                        let lbl_str = state.roi_regions[j].label.clone();
                        let raw_a = ref_tr_opt
                            .map(|tr| integrate_trace_region_f64(tr, lo, hi, slope))
                            .unwrap_or(0.0);
                        let norm_a = if norm_scale > 0.0 {
                            raw_a * norm_scale
                        } else {
                            raw_a
                        };
                        let is_sel = state.active_integral_popover == Some(j);
                        if ui.selectable_label(is_sel, &lbl_str).clicked() {
                            zoom_roi = Some(j);
                        }
                        if ui
                            .selectable_label(
                                is_sel,
                                egui::RichText::new(format!("{hi:.3} .. {lo:.3}")).monospace(),
                            )
                            .clicked()
                        {
                            zoom_roi = Some(j);
                        }
                        ui.monospace(format!("{norm_a:.2}"));
                        ui.monospace(format!("{raw_a:.4e}"));
                        ui.checkbox(&mut state.roi_regions[j].edge_baseline_correction, "");
                        ui.horizontal(|ui| {
                            for (bl, nh) in [("1H", 1.0), ("2H", 2.0), ("3H", 3.0), ("6H", 6.0)] {
                                if ui.small_button(bl).clicked() {
                                    norm_roi = Some((j, nh));
                                }
                            }
                            if ui.small_button("Split").clicked() {
                                split_roi = Some(j);
                            }
                            if ui.small_button("×").clicked() {
                                del_roi = Some(j);
                            }
                        });
                        ui.end_row();
                    }
                });
        });

    if let Some((j, nh)) = norm_roi {
        state.normalize_roi_integral_to(j, nh);
    } else if let Some(j) = split_roi {
        state.split_roi_integral_at_midpoint(j);
    } else if let Some(j) = del_roi {
        if j < state.roi_regions.len() {
            state.push_undo_snapshot("Delete 1D integral");
            state.roi_regions.remove(j);
            state.active_integral_popover = None;
        }
    } else if let Some(j) = zoom_roi {
        state.zoom_to_roi(j);
    }
}

fn render_phase_baseline_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    ui.horizontal_wrapped(|ui| {
        ui.strong("Interactive Phase:");
        if ui
            .button("Live Drag Phase [P]")
            .on_hover_text("Drag vertically on spectrum: Left-Drag = PH0, Right/Alt-Drag = PH1")
            .clicked()
        {
            state.select_tool_mode(ToolMode1d::Phase);
        }
        let mut p_changed = false;
        p_changed |= ui
            .add(
                egui::Slider::new(&mut state.phc0_deg, -180.0..=180.0)
                    .text("PHC0 (°)")
                    .fixed_decimals(1),
            )
            .changed();
        for (lbl, d0) in [("-1°", -1.0), ("-0.1°", -0.1), ("+0.1°", 0.1), ("+1°", 1.0)] {
            if ui.small_button(lbl).clicked() {
                state.phc0_deg = (state.phc0_deg + d0).clamp(-180.0, 180.0);
                p_changed = true;
            }
        }
        ui.separator();
        p_changed |= ui
            .add(
                egui::Slider::new(&mut state.phc1_deg, -180.0..=180.0)
                    .text("PHC1 (°)")
                    .fixed_decimals(1),
            )
            .changed();
        for (lbl, d1) in [("-1°", -1.0), ("+1°", 1.0)] {
            if ui.small_button(lbl).clicked() {
                state.phc1_deg = (state.phc1_deg + d1).clamp(-180.0, 180.0);
                p_changed = true;
            }
        }
        if p_changed {
            state.apply_live_phase_to_active_trace();
        }
        if ui
            .button("Commit Phase")
            .on_hover_text("Bake current PHC0/PHC1 into spectrum and update peaks/multiplets")
            .clicked()
        {
            state.commit_live_phase_active_trace();
        }
        if ui.button("Auto-Phase").clicked() {
            state.auto_phase_active_trace();
        }
    });

    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.label("PHC1 Pivot:");
        let p_mode_changed_a = ui
            .selectable_value(
                &mut state.phase_pivot_mode,
                PivotMode1d::MaxPeak,
                "Max Peak",
            )
            .changed();
        let p_mode_changed_b = ui
            .selectable_value(
                &mut state.phase_pivot_mode,
                PivotMode1d::AtPpm,
                "At δ (ppm)",
            )
            .changed();
        let piv_drag = ui
            .add_enabled(
                state.phase_pivot_mode == PivotMode1d::AtPpm,
                egui::DragValue::new(&mut state.phase_pivot_ppm)
                    .speed(0.01)
                    .fixed_decimals(3)
                    .suffix(" ppm"),
            )
            .changed();
        if ui
            .toggle_value(&mut state.phase_pivot_pick_armed, "Click Pivot on Plot")
            .on_hover_text("Click any peak on the 1D plot to place the first-order phase pivot")
            .clicked()
            && state.phase_pivot_pick_armed
        {
            state.phase_pivot_mode = PivotMode1d::AtPpm;
        }
        if p_mode_changed_a || p_mode_changed_b || piv_drag {
            state.apply_live_phase_to_active_trace();
        }

        ui.separator();
        ui.strong("Baseline:");
        egui::ComboBox::from_id_salt("stack1d_baseline_model_combo")
            .selected_text(state.baseline_model_choice.label())
            .width(155.0)
            .show_ui(ui, |ui| {
                for m in [
                    BaselineModelChoice1d::Whittaker,
                    BaselineModelChoice1d::AsymmetricWhittaker,
                    BaselineModelChoice1d::Bernstein,
                ] {
                    ui.selectable_value(&mut state.baseline_model_choice, m, m.label());
                }
            });
        if state.baseline_model_choice == BaselineModelChoice1d::Bernstein {
            ui.add(
                egui::DragValue::new(&mut state.baseline_bernstein_deg)
                    .range(2..=12)
                    .prefix("deg "),
            );
        } else {
            ui.add(
                egui::DragValue::new(&mut state.baseline_lambda_log10)
                    .range(2.0..=9.0)
                    .speed(0.1)
                    .fixed_decimals(1)
                    .prefix("log₁₀λ "),
            );
        }
        if ui.button("Apply Baseline").clicked() {
            state.baseline_correct_active_trace();
        }
    });

    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.strong("Solvent Ref:");
        let prev_eff_solv = state.effective_prediction_solvent();
        let solvent_display = if state.solvent_choice.trim().is_empty() {
            "Unspecified"
        } else {
            state.solvent_choice.as_str()
        };
        egui::ComboBox::from_id_salt("stack1d_solvent_combo")
            .selected_text(solvent_display)
            .width(105.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.solvent_choice, String::new(), "Unspecified");
                for s in ["CDCl3", "DMSO-d6", "D2O", "CD3OD", "Acetone-d6", "C6D6"] {
                    ui.selectable_value(&mut state.solvent_choice, s.to_string(), s);
                }
            });
        if state.effective_prediction_solvent() != prev_eff_solv {
            state.on_prediction_solvent_changed();
        }
        if ui.button("Auto-Calibrate δ").clicked() {
            state.calibrate_solvent_active_trace();
        }
        ui.separator();
        ui.strong("Apodization & Zero-Fill:");
        ui.add(
            egui::DragValue::new(&mut state.reprocess_lb_hz)
                .range(0.0..=30.0)
                .speed(0.05)
                .fixed_decimals(2)
                .prefix("LB ")
                .suffix(" Hz"),
        );
        for zf in [1usize, 2, 4] {
            ui.selectable_value(&mut state.reprocess_zf_factor, zf, format!("{zf}× ZF"));
        }
        if ui
            .button("Apply LB / ZF")
            .on_hover_text(
                "Apply exponential line broadening & zero-filling via causal pseudo-FID FFT",
            )
            .clicked()
        {
            state.reprocess_active_trace_lb_zf();
        }
    });
}

fn render_multitrace_stack_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    match state.view_mode {
        Stack1dViewMode::SuperimposedOverlay => {}
        Stack1dViewMode::StackedOffset => {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Stack Layout:").weak());
                ui.add(
                    egui::Slider::new(&mut state.stack_vertical_step_px, 0.0..=90.0)
                        .text("Vertical step (px)"),
                );
                ui.add(
                    egui::Slider::new(&mut state.stack_tilt_deg, -45.0..=60.0)
                        .text("Oblique angle (°)"),
                );
                ui.checkbox(&mut state.stack_reverse_order, "Top-to-bottom reverse");
            });
        }
        Stack1dViewMode::DifferenceSpectrum => {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Difference S_i - α·S_ref:").weak());
                let mut is_auto = matches!(
                    state.diff_alpha_mode,
                    DifferenceAlphaMode::LeastSquaresRegion { .. }
                );
                if ui.radio_value(&mut is_auto, false, "Manual α").changed() && !is_auto {
                    state.diff_alpha_mode = DifferenceAlphaMode::Manual;
                }
                if ui
                    .radio_value(&mut is_auto, true, "Least-Squares Auto α")
                    .changed()
                    && is_auto
                {
                    state.sync_diff_alpha_mode_bounds();
                }

                if is_auto {
                    ui.label("Ref region [ppm]:");
                    let c1 = ui
                        .add(
                            egui::DragValue::new(&mut state.diff_ref_ppm_min)
                                .speed(0.01)
                                .fixed_decimals(3),
                        )
                        .changed();
                    ui.label("..");
                    let c2 = ui
                        .add(
                            egui::DragValue::new(&mut state.diff_ref_ppm_max)
                                .speed(0.01)
                                .fixed_decimals(3),
                        )
                        .changed();
                    let c3 = ui
                        .checkbox(&mut state.diff_fit_intercept, "+ β baseline")
                        .changed();
                    if c1 || c2 || c3 {
                        state.sync_diff_alpha_mode_bounds();
                    }
                } else {
                    ui.add(
                        egui::Slider::new(&mut state.manual_alpha, -2.0..=3.0)
                            .text("α")
                            .fixed_decimals(4),
                    );
                }
                ui.checkbox(&mut state.show_scaled_ref_overlay, "Show α·S_ref");
                ui.checkbox(&mut state.hide_ref_in_difference, "Hide S_ref (0)");
            });
        }
        Stack1dViewMode::Pseudo2dHeatmap => {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Pseudo-2D Raster:").weak());
                ui.add(
                    egui::Slider::new(&mut state.heatmap_floor_frac, 0.0..=0.40)
                        .text("Noise floor"),
                );
                ui.add(egui::Slider::new(&mut state.heatmap_ceil_frac, 0.05..=1.0).text("Ceiling"));
                ui.checkbox(&mut state.heatmap_sort_by_covariate, "Sort Y by covariate");
            });
        }
    }

    ui.horizontal_wrapped(|ui| {
        ui.strong("Normalize:");
        if ui.button("Total Area").clicked() {
            normalize_traces(&mut state.traces, NormalizationMode::TotalArea);
            state.status_message =
                "Applied total-area normalization across unlocked traces.".to_string();
        }
        if ui
            .button("Total |Area|")
            .on_hover_text("Normalize by integral of |S(δ)| (ideal for DEPT-135)")
            .clicked()
        {
            normalize_traces(&mut state.traces, NormalizationMode::TotalAbsArea);
            state.status_message = "Applied absolute total-area normalization.".to_string();
        }
        ui.label("Ref [ppm]:");
        ui.add(
            egui::DragValue::new(&mut state.norm_region_ppm_min)
                .speed(0.01)
                .fixed_decimals(3),
        );
        ui.label("..");
        ui.add(
            egui::DragValue::new(&mut state.norm_region_ppm_max)
                .speed(0.01)
                .fixed_decimals(3),
        );
        if ui.button("Ref Peak").clicked() {
            normalize_traces(
                &mut state.traces,
                NormalizationMode::ReferencePeakHeight {
                    ppm_min: state.norm_region_ppm_min,
                    ppm_max: state.norm_region_ppm_max,
                },
            );
        }
        if ui.button("Ref Integral").clicked() {
            normalize_traces(
                &mut state.traces,
                NormalizationMode::ReferenceRegionIntegral {
                    ppm_min: state.norm_region_ppm_min,
                    ppm_max: state.norm_region_ppm_max,
                },
            );
        }
        if ui.button("Reset Raw").clicked() {
            for tr in &mut state.traces {
                tr.reset_to_raw();
            }
            state.last_alignment_records.clear();
        }
        ui.separator();
        if ui
            .button("Run FFT Alignment")
            .on_hover_text("Align unlocked traces to reference trace via FFT cross-correlation")
            .clicked()
        {
            if state.alignment_intervals.is_empty() {
                state.alignment_intervals.push(AlignmentInterval::new(
                    state.draft_align_ppm_min,
                    state.draft_align_ppm_max,
                    state.draft_align_max_shift_ppm,
                ));
            }
            let ref_i = state.safe_ref_trace_idx();
            let intervals = state.alignment_intervals.clone();
            let scope = state.alignment_scope;
            let recs = align_traces_interval_fft(&mut state.traces, ref_i, &intervals, scope);
            state.last_alignment_records = recs;
        }
        if ui.button("Copy ROI TSV").clicked() {
            let tsv = state.export_roi_tsv();
            ui.ctx().copy_text(tsv);
            state.show_tsv_preview = true;
        }
        ui.checkbox(&mut state.show_tsv_preview, "TSV Preview");
    });

    egui::CollapsingHeader::new(format!("Traces & Covariates ({})", state.traces.len()))
        .id_salt("stack1d_trace_table_header")
        .default_open(state.traces.len() > 1)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Covariate Axis:");
                egui::ComboBox::from_id_salt("stack1d_cov_kind_combo")
                    .selected_text(state.covariate_kind.label())
                    .show_ui(ui, |ui| {
                        for ck in CovariateKind::ALL {
                            ui.selectable_value(&mut state.covariate_kind, ck, ck.label());
                        }
                    });
            });

            let ref_idx = state.safe_ref_trace_idx();
            egui::ScrollArea::vertical()
                .id_salt("stack1d_trace_table_scroll")
                .max_height(125.0)
                .show(ui, |ui| {
                    egui::Grid::new("stack1d_trace_grid")
                        .striped(true)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            ui.strong("Vis");
                            ui.strong("Lock");
                            ui.strong("Color");
                            ui.strong("Trace");
                            ui.strong(state.covariate_kind.label());
                            ui.strong("Scale");
                            ui.strong("V-Offset");
                            ui.strong("Δδ (ppm)");
                            ui.end_row();

                            for (idx, tr) in state.traces.iter_mut().enumerate() {
                                ui.checkbox(&mut tr.visible, "");
                                ui.checkbox(&mut tr.locked, "");
                                let (swatch_rect, swatch_resp) = ui.allocate_exact_size(
                                    egui::vec2(16.0, 14.0),
                                    egui::Sense::click(),
                                );
                                let [r, g, b, a] = tr.color_rgba;
                                ui.painter().rect_filled(
                                    swatch_rect,
                                    3.0,
                                    egui::Color32::from_rgba_unmultiplied(r, g, b, a),
                                );
                                if swatch_resp.clicked() {
                                    let next_p = STACK1D_TRACE_PALETTE
                                        .iter()
                                        .position(|&c| c == tr.color_rgba)
                                        .map(|p| (p + 1) % STACK1D_TRACE_PALETTE.len())
                                        .unwrap_or(0);
                                    tr.color_rgba = STACK1D_TRACE_PALETTE[next_p];
                                }
                                let badge = if idx == ref_idx {
                                    format!("* {}", tr.label)
                                } else {
                                    tr.label.clone()
                                };
                                ui.label(badge);
                                ui.add_enabled(
                                    !tr.locked,
                                    egui::DragValue::new(&mut tr.covariate)
                                        .speed(0.1)
                                        .fixed_decimals(2),
                                );
                                if ui
                                    .add_enabled(
                                        !tr.locked,
                                        egui::DragValue::new(&mut tr.scale)
                                            .speed(0.02)
                                            .fixed_decimals(4),
                                    )
                                    .changed()
                                {
                                    tr.generation = tr.generation.wrapping_add(1);
                                }
                                ui.add_enabled(
                                    !tr.locked,
                                    egui::DragValue::new(&mut tr.vertical_offset)
                                        .speed(0.01)
                                        .fixed_decimals(3),
                                );
                                if ui
                                    .add_enabled(
                                        !tr.locked,
                                        egui::DragValue::new(&mut tr.shift_offset_ppm)
                                            .speed(0.001)
                                            .fixed_decimals(4),
                                    )
                                    .changed()
                                {
                                    tr.generation = tr.generation.wrapping_add(1);
                                }
                                ui.end_row();
                            }
                        });
                });
        });

    egui::CollapsingHeader::new(format!(
        "Multi-Trace ROI Kinetics Matrix ({} ROIs)",
        state.roi_regions.len()
    ))
    .id_salt("stack1d_roi_matrix_header")
    .default_open(!state.roi_regions.is_empty() && state.traces.len() > 1)
    .show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("New ROI:");
            ui.add(egui::TextEdit::singleline(&mut state.draft_roi_label).desired_width(90.0));
            ui.add(
                egui::DragValue::new(&mut state.draft_roi_ppm_min)
                    .speed(0.01)
                    .fixed_decimals(3)
                    .prefix("min "),
            );
            ui.add(
                egui::DragValue::new(&mut state.draft_roi_ppm_max)
                    .speed(0.01)
                    .fixed_decimals(3)
                    .prefix("max "),
            );
            if ui.button("+ Add ROI").clicked() {
                state.push_undo_snapshot("Add 1D integral");
                let lbl = if state.draft_roi_label.trim().is_empty() {
                    format!("region_{}", state.roi_regions.len() + 1)
                } else {
                    state.draft_roi_label.trim().to_string()
                };
                state.roi_regions.push(RoiRegion1d::new(
                    lbl,
                    state.draft_roi_ppm_min,
                    state.draft_roi_ppm_max,
                ));
            }
            if !state.roi_regions.is_empty() && ui.button("Clear ROIs").clicked() {
                state.push_undo_snapshot("Clear 1D integrals");
                state.roi_regions.clear();
            }
        });

        if !state.roi_regions.is_empty() {
            let matrix = state.evaluate_roi_matrix();
            if state.show_tsv_preview {
                let mut tsv = matrix.to_tsv_string();
                state.last_exported_tsv = Some(tsv.clone());
                ui.add(
                    egui::TextEdit::multiline(&mut tsv)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
            }
        }
    });
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
enum CanvasOverlayAction1d {
    CloseParamsCard,
    OpenParamsCard,
    CloseJournalCard,
    OpenJournalCard,
    SetJournalStyle(PublicationStyle),
    CopyJournalReport,
    PhaseAuto,
    PhaseZero,
    PhaseDone,
    ZoomMultiplet(usize),
    OpenIntegralPopover(usize),
    RemovePeak(usize),
}

fn accumulate_polyline_ink_bins(
    pts: &[egui::Pos2],
    plot_rect: egui::Rect,
    bin_w: f32,
    bins: &mut [(f32, f32)],
) {
    let n_bins = bins.len();
    if n_bins == 0 || pts.is_empty() {
        return;
    }
    let x_start = plot_rect.left();
    let push_bin = |b: usize, y: f32, bins: &mut [(f32, f32)]| {
        if !y.is_finite() {
            return;
        }
        let yc = y.clamp(plot_rect.top(), plot_rect.bottom());
        if yc < bins[b].0 {
            bins[b].0 = yc;
        }
        if yc > bins[b].1 {
            bins[b].1 = yc;
        }
    };
    for p in pts {
        if p.x >= plot_rect.left() && p.x <= plot_rect.right() {
            let b = (((p.x - x_start) / bin_w).floor() as isize).clamp(0, (n_bins - 1) as isize)
                as usize;
            push_bin(b, p.y, bins);
        }
    }
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        let min_x = a.x.min(b.x).max(plot_rect.left());
        let max_x = a.x.max(b.x).min(plot_rect.right());
        if max_x < plot_rect.left() || min_x > plot_rect.right() {
            continue;
        }
        let b0 =
            (((min_x - x_start) / bin_w).floor() as isize).clamp(0, (n_bins - 1) as isize) as usize;
        let b1 =
            (((max_x - x_start) / bin_w).floor() as isize).clamp(0, (n_bins - 1) as isize) as usize;
        let dx = b.x - a.x;
        for col in b0..=b1 {
            if dx.abs() < 1e-3 {
                push_bin(col, a.y, bins);
                push_bin(col, b.y, bins);
            } else {
                let cx0 = x_start + (col as f32) * bin_w;
                let cx1 = (cx0 + bin_w).min(max_x);
                let t0 = ((cx0.max(min_x) - a.x) / dx).clamp(0.0, 1.0);
                let t1 = ((cx1.max(min_x) - a.x) / dx).clamp(0.0, 1.0);
                push_bin(col, a.y + (b.y - a.y) * t0, bins);
                push_bin(col, a.y + (b.y - a.y) * t1, bins);
            }
        }
    }
}

fn push_stem_aabbs(p_bot: egui::Pos2, p_top: egui::Pos2, out: &mut Vec<egui::Rect>) {
    let n_segs = if (p_bot.x - p_top.x).abs() > 2.0 {
        (((p_bot.y - p_top.y).abs() / 3.0).ceil() as usize).clamp(8, 28)
    } else {
        1
    };
    for si in 0..n_segs {
        let t0 = (si as f32) / (n_segs as f32);
        let t1 = ((si + 1) as f32) / (n_segs as f32);
        let a = p_bot.lerp(p_top, t0);
        let b = p_bot.lerp(p_top, t1);
        out.push(egui::Rect::from_min_max(
            egui::pos2(a.x.min(b.x) - 0.5, a.y.min(b.y)),
            egui::pos2(a.x.max(b.x) + 0.5, a.y.max(b.y)),
        ));
    }
}

fn segment_intersects_rect(a: egui::Pos2, b: egui::Pos2, r: egui::Rect) -> bool {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    for (p, q) in [
        (-dx, a.x - r.left()),
        (dx, r.right() - a.x),
        (-dy, a.y - r.top()),
        (dy, r.bottom() - a.y),
    ] {
        if p.abs() <= 1e-6 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                if t > t1 {
                    return false;
                }
                if t > t0 {
                    t0 = t;
                }
            } else {
                if t < t0 {
                    return false;
                }
                if t < t1 {
                    t1 = t;
                }
            }
        }
    }
    t0 <= t1
}

struct PlacedPeakFlag {
    p_idx: usize,
    multiplet_sig_idx: Option<usize>,
    full_lbl: String,
    sx: f32,
    apex_y: f32,
    rect: egui::Rect,
    del_r: Option<egui::Rect>,
}

fn compute_1d_peak_flag_layout(
    painter: &egui::Painter,
    state: &Stack1dState,
    plot_rect: egui::Rect,
    (lo, hi): (f64, f64),
    (y_base, y_px_per_unit, top_flag_ceil): (f32, f64, f32),
    extra_obstacles: &[egui::Rect],
) -> Vec<PlacedPeakFlag> {
    if !state.show_peak_labels
        || state.view_mode == Stack1dViewMode::Pseudo2dHeatmap
        || state.traces.is_empty()
    {
        return Vec::new();
    }
    let cur_span = (hi - lo).max(1e-6);
    let ref_idx = state.safe_ref_trace_idx();
    let ref_scale = state.traces[ref_idx].scale;

    struct RawPeakLabelCandidate {
        p_idx: usize,
        multiplet_sig_idx: Option<usize>,
        ppm: f64,
        full_lbl: String,
        sx: f32,
        apex_y: f32,
        g_size: egui::Vec2,
        priority: f32,
        is_sel: bool,
        is_solv: bool,
    }
    let mut raw_items: Vec<RawPeakLabelCandidate> = Vec::new();
    let mut obstacles: Vec<egui::Rect> = extra_obstacles.to_vec();

    for (p_idx, pk) in state.picked_peaks.iter().enumerate() {
        if pk.ppm < lo || pk.ppm > hi {
            continue;
        }
        let sx = plot_rect.left() + (((hi - pk.ppm) / cur_span) as f32) * plot_rect.width();
        if sx < plot_rect.left() + 14.0 || sx > plot_rect.right() - 14.0 {
            continue;
        }
        let apex_y = (y_base - (pk.height * ref_scale * y_px_per_unit) as f32).clamp(
            top_flag_ceil + 18.0,
            (y_base - 4.0).max(top_flag_ceil + 18.0),
        );
        obstacles.push(egui::Rect::from_min_max(
            egui::pos2(sx - 2.5, apex_y - 2.0),
            egui::pos2(sx + 2.5, y_base.max(apex_y + 2.0)),
        ));

        // N4: on wide sweeps (> 2.0 ppm), label the fitted/multiplet center δ instead of an outer sub-peak
        let matched_sig =
            if cur_span > 2.0 && !pk.is_solvent_or_impurity && !state.peak_labels_in_hz {
                state
                    .fitted_signals
                    .iter()
                    .enumerate()
                    .filter(|(_, sig)| {
                        sig.center_ppm.is_finite()
                            && pk.ppm >= sig.lo_ppm.min(sig.hi_ppm) - 0.015
                            && pk.ppm <= sig.lo_ppm.max(sig.hi_ppm) + 0.015
                    })
                    .min_by(|(_, a), (_, b)| {
                        (a.center_ppm - pk.ppm)
                            .abs()
                            .total_cmp(&(b.center_ppm - pk.ppm).abs())
                    })
            } else {
                None
            };
        let multiplet_sig_idx = matched_sig.map(|(si, _)| si);
        let label_ppm = matched_sig.map(|(_, s)| s.center_ppm).unwrap_or(pk.ppm);
        let txt = if state.peak_labels_in_hz {
            format!("{:.1}", clean_zero(pk.hz, 0.05))
        } else if cur_span <= 1.5 {
            format!("{:.4}", clean_zero(pk.ppm, 5e-5))
        } else {
            format!("{:.3}", clean_zero(label_ppm, 5e-4))
        };
        let full_lbl = if pk.is_solvent_or_impurity && !pk.note.is_empty() && cur_span <= 4.0 {
            let short_solv = pk.note.split_whitespace().next().unwrap_or(&pk.note);
            format!("{txt} ({short_solv})")
        } else if state.tool_mode == ToolMode1d::PeakPick {
            format!("{txt} ×")
        } else {
            txt
        };
        let is_sel = state.selected_peak_idx == Some(p_idx);
        let base_px = state.peak_label_font_px.clamp(7.0, 28.0);
        let font_px = if is_sel {
            (base_px + 1.0).min(28.0)
        } else {
            base_px
        };
        let g_size = painter
            .layout_no_wrap(
                full_lbl.clone(),
                egui::FontId::monospace(font_px),
                egui::Color32::WHITE,
            )
            .size();
        let priority = if is_sel {
            1.0e30
        } else if !pk.is_solvent_or_impurity {
            1.0e6 + (pk.height.abs() as f32).max(1e-6)
        } else {
            (pk.height.abs() as f32).max(1e-6)
        };
        raw_items.push(RawPeakLabelCandidate {
            p_idx,
            multiplet_sig_idx,
            ppm: label_ppm,
            full_lbl,
            sx,
            apex_y,
            g_size,
            priority,
            is_sel,
            is_solv: pk.is_solvent_or_impurity,
        });
    }

    if raw_items.is_empty() {
        return Vec::new();
    }

    // U10r: On wide sweeps (> 2.0 ppm), emit one representative label per multiplet cluster so sub-peaks never crowd
    raw_items.sort_by(|a, b| b.priority.total_cmp(&a.priority));
    let mut items: Vec<RawPeakLabelCandidate> = Vec::new();
    let mut kept_ppms: Vec<(f64, bool)> = Vec::new();
    for cand in raw_items {
        if cur_span > 2.0 && !cand.is_sel {
            let too_close = kept_ppms.iter().any(|&(kp, kp_solv)| {
                let min_sep = if cand.is_solv != kp_solv { 0.04 } else { 0.065 };
                (cand.ppm - kp).abs() < min_sep
            });
            if too_close {
                continue;
            }
        }
        kept_ppms.push((cand.ppm, cand.is_solv));
        items.push(cand);
    }

    let peak_bounds = egui::Rect::from_min_max(
        egui::pos2(plot_rect.left() + 2.0, plot_rect.top() + 2.0),
        egui::pos2(
            plot_rect.right() - 2.0,
            (y_base - 2.0).max(plot_rect.top() + 26.0),
        ),
    );

    // U10r: Place labels sequentially in priority order, rejecting ANY placement whose rect OR leader stem
    // intersects already-placed labels, stems, spectrum ink, integral curves, or lasso caption.
    let mut placed_rects: Vec<egui::Rect> = Vec::new();
    let mut out = Vec::with_capacity(items.len());
    for RawPeakLabelCandidate {
        p_idx,
        multiplet_sig_idx,
        full_lbl,
        sx,
        apex_y,
        g_size: size,
        ..
    } in items
    {
        let step = size.y + 2.5;
        let side_x = size.x * 0.6 + 8.0;
        let mut offsets = default_offsets_above(8.0, size.y);
        offsets.extend([
            egui::vec2(-0.6 * step - 8.0, -8.0 - 2.0 * step),
            egui::vec2(0.6 * step + 8.0, -8.0 - 2.0 * step),
            egui::vec2(-side_x, -8.0 - 1.5 * step),
            egui::vec2(side_x, -8.0 - 1.5 * step),
            egui::vec2(-1.5 * side_x, -8.0 - 1.5 * step),
            egui::vec2(1.5 * side_x, -8.0 - 1.5 * step),
            egui::vec2(0.0, -8.0 - 4.0 * step),
            egui::vec2(-0.6 * step - 8.0, -8.0 - 3.0 * step),
            egui::vec2(0.6 * step + 8.0, -8.0 - 3.0 * step),
            egui::vec2(-side_x, -8.0 - 2.5 * step),
            egui::vec2(side_x, -8.0 - 2.5 * step),
        ]);

        let x_shifts = [
            0.0_f32,
            -0.5 * side_x,
            0.5 * side_x,
            -side_x,
            side_x,
            -1.5 * side_x,
            1.5 * side_x,
            -2.0 * side_x,
            2.0 * side_x,
            -2.5 * side_x,
            2.5 * side_x,
            -3.0 * side_x,
            3.0 * side_x,
        ];
        // R7-B2 / N4r: Explicitly probe just above the tallest obstacle (e.g. integral S-curve)
        // overlapping this peak's column, plus sweep vertically all the way to `peak_bounds.top()`.
        let highest_col_obstacle_top = obstacles
            .iter()
            .filter(|ob| {
                ob.right() >= sx - size.x * 0.55
                    && ob.left() <= sx + size.x * 0.55
                    && ob.bottom() <= apex_y + 4.0
            })
            .fold(f32::INFINITY, |acc, ob| acc.min(ob.top()));
        if highest_col_obstacle_top.is_finite() {
            let above_dy = (highest_col_obstacle_top - size.y * 0.5 - 5.0) - apex_y;
            if above_dy < -8.0 {
                for extra_rows in [0.0_f32, 1.0, 2.0] {
                    let dy = above_dy - extra_rows * step;
                    for &dx in &x_shifts {
                        offsets.push(egui::vec2(dx, dy));
                    }
                }
            }
        }
        let max_k = (((apex_y - peak_bounds.top()) / step).ceil() as usize).clamp(12, 42);
        for k in 3..=max_k {
            let dy = -8.0 - (k as f32) * step;
            for &dx in &x_shifts {
                offsets.push(egui::vec2(dx, dy));
            }
        }
        let anchor = egui::pos2(sx, apex_y);
        let mut chosen_r: Option<egui::Rect> = None;
        for off in offsets {
            let center = anchor + off;
            let mut r = egui::Rect::from_center_size(center, size);
            let dx = (peak_bounds.left() - r.left()).max(0.0)
                - (r.right() - peak_bounds.right()).max(0.0);
            let dy = (peak_bounds.top() - r.top()).max(0.0)
                - (r.bottom() - peak_bounds.bottom()).max(0.0);
            r = r.translate(egui::vec2(dx, dy));
            if !peak_bounds.contains_rect(r) {
                continue;
            }
            let r_pad = r.expand(2.0);
            if obstacles.iter().any(|ob| ob.intersects(r_pad))
                || placed_rects
                    .iter()
                    .any(|pr| pr.expand(2.0).intersects(r_pad))
            {
                continue;
            }
            let stem_top_x = sx.clamp(r.left() + 3.0, r.right() - 3.0);
            if apex_y - 2.0 > r.bottom() + 1.0 {
                let p_bot = egui::pos2(sx, apex_y - 2.0);
                let p_top = egui::pos2(stem_top_x, r.bottom() + 1.0);
                let mut stem_aabbs = Vec::new();
                push_stem_aabbs(p_bot, p_top, &mut stem_aabbs);
                if placed_rects.iter().any(|pr| {
                    segment_intersects_rect(p_bot, p_top, pr.expand(0.5))
                        || stem_aabbs.iter().any(|sb| pr.intersects(*sb))
                }) {
                    continue;
                }
            }
            chosen_r = Some(r);
            break;
        }
        if let Some(mut rect) = chosen_r {
            if let Some(sig_idx) = multiplet_sig_idx {
                if let Some(&user_off) = state.multiplet_label_offsets.get(&sig_idx) {
                    rect = rect.translate(user_off);
                    let dx = (peak_bounds.left() - rect.left()).max(0.0)
                        - (rect.right() - peak_bounds.right()).max(0.0);
                    let dy = (peak_bounds.top() - rect.top()).max(0.0)
                        - (rect.bottom() - peak_bounds.bottom()).max(0.0);
                    rect = rect.translate(egui::vec2(dx, dy));
                }
            }
            placed_rects.push(rect);
            obstacles.push(rect.expand(2.0));
            let stem_top_x = sx.clamp(rect.left() + 3.0, rect.right() - 3.0);
            if apex_y - 2.0 > rect.bottom() + 1.0 {
                let p_bot = egui::pos2(sx, apex_y - 2.0);
                let p_top = egui::pos2(stem_top_x, rect.bottom() + 1.0);
                push_stem_aabbs(p_bot, p_top, &mut obstacles);
            }
            let del_r = (state.tool_mode == ToolMode1d::PeakPick).then(|| {
                egui::Rect::from_min_max(
                    egui::pos2((rect.right() - 14.0).max(rect.left()), rect.top() - 2.0),
                    egui::pos2(rect.right() + 4.0, rect.bottom() + 2.0),
                )
            });
            out.push(PlacedPeakFlag {
                p_idx,
                multiplet_sig_idx,
                full_lbl,
                sx,
                apex_y,
                rect,
                del_r,
            });
        }
    }
    out
}

/// Downsample a raw residual slice while preserving signed extremal deviations (`fitted - observed`).
fn sample_residual_sparkline(raw: &[f64], max_bins: usize) -> Vec<f64> {
    if raw.is_empty() || max_bins == 0 {
        return Vec::new();
    }
    if raw.len() <= max_bins {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(max_bins);
    for b in 0..max_bins {
        let i0 = (b * raw.len()) / max_bins;
        let i1 = (((b + 1) * raw.len()) / max_bins)
            .max(i0 + 1)
            .min(raw.len());
        let mut best = 0.0_f64;
        for &v in &raw[i0..i1] {
            if v.is_finite() && v.abs() >= best.abs() {
                best = v;
            }
        }
        out.push(best);
    }
    out
}

/// Linearly interpolate an ascending `(xs, ys)` slice at `x`.
fn interp_ascending_slice(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() || xs.len() != ys.len() {
        return 0.0;
    }
    let idx = xs.partition_point(|&v| v < x);
    if idx == 0 {
        ys[0]
    } else if idx >= xs.len() {
        ys[xs.len() - 1]
    } else {
        let x0 = xs[idx - 1];
        let x1 = xs[idx];
        let dx = (x1 - x0).abs();
        if dx < 1e-12 {
            ys[idx]
        } else {
            let t = ((x - x0) / dx).clamp(0.0, 1.0);
            ys[idx - 1] * (1.0 - t) + ys[idx] * t
        }
    }
}

/// Paint an inline `egui::Painter` residual sparkline with horizontal zero baseline.
fn paint_residual_sparkline(ui: &mut egui::Ui, spark: &[f64], size: egui::Vec2, paper_white: bool) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let bg = if paper_white {
        egui::Color32::from_rgb(248, 250, 252)
    } else {
        egui::Color32::from_rgb(15, 23, 42)
    };
    let border = if paper_white {
        egui::Color32::from_rgb(203, 213, 225)
    } else {
        egui::Color32::from_rgb(51, 65, 85)
    };
    painter.rect(
        rect,
        2.0,
        bg,
        egui::Stroke::new(0.8, border),
        egui::StrokeKind::Inside,
    );
    let mid_y = rect.center().y;
    painter.line_segment(
        [
            egui::pos2(rect.left() + 2.0, mid_y),
            egui::pos2(rect.right() - 2.0, mid_y),
        ],
        egui::Stroke::new(0.7, border),
    );
    if spark.len() >= 2 {
        let max_abs = spark
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
            .max(1e-9);
        let half_h = (rect.height() * 0.42).max(2.0);
        let pts: Vec<egui::Pos2> = spark
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let t = k as f32 / (spark.len() - 1) as f32;
                let x = rect.left() + 2.0 + t * (rect.width() - 4.0).max(1.0);
                let y = mid_y - ((v / max_abs) as f32) * half_h;
                egui::pos2(x, y)
            })
            .collect();
        let line_col = if paper_white {
            egui::Color32::from_rgb(147, 51, 234)
        } else {
            egui::Color32::from_rgb(217, 70, 239)
        };
        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.25, line_col)));
    }
}

fn resolve_paper_white(state: &Stack1dState, ctx: &egui::Context) -> bool {
    let (wb_paper_white, _) = ctx
        .data(|d| d.get_temp::<(bool, bool)>(egui::Id::unique("ferric_wb_cfg")))
        .unwrap_or((false, false));
    state.paper_white_override.unwrap_or(wb_paper_white)
}

/// Format the amber ownership banner message shown when the active trace does not own `fitted_signals`.
pub fn foreign_signal_owner_banner_text(state: &Stack1dState) -> String {
    let owner_lbl = state
        .signal_owner_trace_label()
        .unwrap_or("another 1H trace");
    if state.active_trace_is_non_1h() {
        let nuc = state
            .traces
            .get(state.safe_ref_trace_idx())
            .map(crate::workbook::trace_1d_nucleus)
            .unwrap_or("non-1H");
        format!(
            "Showing {nuc} spectrum — 1H signals belong to '{owner_lbl}'; switch to 1H to view or refine signals."
        )
    } else if state.small_mol_3zone_mode {
        format!(
            "Signals belong to '{owner_lbl}' — switch to that page or click 2. Predict to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
        )
    } else {
        format!(
            "Signals belong to '{owner_lbl}' — switch to that page or click 2. Predict in Workbench to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
        )
    }
}

fn render_foreign_signal_owner_banner(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    paper_white: bool,
) {
    let owner_lbl = state
        .signal_owner_trace_label()
        .unwrap_or("another 1H trace")
        .to_string();
    let banner_msg = foreign_signal_owner_banner_text(state);
    let owner_idx = state.signal_owner_trace_idx();
    let (bg, border, fg) = if paper_white {
        (
            egui::Color32::from_rgb(254, 243, 199),
            egui::Color32::from_rgb(217, 119, 6),
            egui::Color32::from_rgb(120, 53, 15),
        )
    } else {
        (
            egui::Color32::from_rgb(66, 44, 14),
            egui::Color32::from_rgb(217, 119, 6),
            egui::Color32::from_rgb(254, 240, 138),
        )
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, border))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new(banner_msg).size(11.5).color(fg));
                if let Some(idx) = owner_idx {
                    if ui
                        .button(egui::RichText::new(format!("Go to {owner_lbl}")).size(11.5))
                        .clicked()
                    {
                        state.activate_trace_page(idx);
                    }
                }
            });
        });
}

fn refine_disabled_reason(state: &Stack1dState) -> Option<String> {
    if state.active_trace_is_non_1h() {
        Some("QM multiplet refinement is available for 1H spectra only; switch to 1H.".to_string())
    } else if state.active_trace_does_not_own_signals() {
        let owner_lbl = state
            .signal_owner_trace_label()
            .unwrap_or("another 1H trace");
        if state.small_mol_3zone_mode {
            Some(format!(
                "Current signals belong to '{owner_lbl}' — switch to that page or click 2. Predict to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
            ))
        } else {
            Some(format!(
                "Current signals belong to '{owner_lbl}' — switch to that page or click 2. Predict in Workbench to sync this spectrum (replaces '{owner_lbl}'s refined fits)."
            ))
        }
    } else {
        None
    }
}

fn render_signals_inspector_tab(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    mut octet_opt: Option<&mut ChemDrawPanel>,
) {
    let paper_white = resolve_paper_white(state, ui.ctx());
    let signals_owned_elsewhere = state.active_trace_does_not_own_signals();
    let refine_disabled_tip = refine_disabled_reason(state);
    let refine_disabled = refine_disabled_tip.is_some();
    let disabled_tip_str = refine_disabled_tip.as_deref().unwrap_or("");
    if signals_owned_elsewhere {
        render_foreign_signal_owner_banner(ui, state, paper_white);
        ui.add_space(4.0);
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Fitted Signals:").size(12.0).strong());
        let refine_all_lbl = if state.structure_h_topology.is_some() {
            "Refine All (QM)"
        } else {
            "Refine All (First-order)"
        };
        let refine_all_tip = if state.structure_h_topology.is_some() {
            "Run active-spin quantum-mechanical multiplet fit over every listed signal"
        } else {
            "Run structure-free first-order Pascal multiplet fit over every listed signal"
        };
        if ui
            .add_enabled(
                !refine_disabled,
                egui::Button::new(egui::RichText::new(refine_all_lbl).size(11.5)),
            )
            .on_hover_text(refine_all_tip)
            .on_disabled_hover_text(disabled_tip_str)
            .clicked()
        {
            let _ = state.refine_all_signals_with_qm();
        }
        let whole_mol_enabled =
            !refine_disabled && state.structure_h_topology.is_some() && !state.traces.is_empty();
        let whole_mol_tip = if let Some(ref reason) = refine_disabled_tip {
            reason.as_str()
        } else if whole_mol_enabled {
            "Fit the entire coupled proton spin network (>10 spins via weak-coupling partitioning, symmetry tying, and solvent nuisance handling)"
        } else {
            "Load a 1D trace and sketch a molecular structure to run whole-molecule QM refinement"
        };
        if ui
            .add_enabled(
                whole_mol_enabled,
                egui::Button::new(egui::RichText::new("Whole-Mol QM").size(11.5)),
            )
            .on_hover_text(whole_mol_tip)
            .on_disabled_hover_text(whole_mol_tip)
            .clicked()
        {
            let now_s = ui.input(|i| i.time);
            match state.refine_whole_molecule_with_qm() {
                Ok(_) => {
                    if let Some((_, _, ref mut exp_t)) = state.export_toast {
                        *exp_t = now_s + 8.0;
                    }
                }
                Err(err) => {
                    let msg = format!("Whole-Mol QM failed: {err}");
                    state.status_message = msg.clone();
                    state.export_toast = Some((msg, true, now_s + 8.0));
                }
            }
        }
        if state.selected_signal_idx.is_some()
            && ui
                .button(egui::RichText::new("Zoom Selected").size(11.5))
                .clicked()
        {
            if let Some(si) = state.selected_signal_idx {
                state.zoom_to_signal(si);
            }
        }
    });
    if state.fitted_signals.is_empty() {
        ui.label(
            egui::RichText::new("No fitted signals yet. Analyze multiplets or sketch a molecule.")
                .size(11.5)
                .weak(),
        );
        return;
    }

    let mut zoom_idx: Option<usize> = None;
    let mut refine_idx: Option<usize> = None;
    let mut select_idx: Option<usize> = None;
    let scroll_h = (ui.available_height() - 2.0).clamp(96.0, 420.0);
    egui::ScrollArea::vertical()
        .id_salt("stack1d_signals_tab_scroll")
        .max_height(scroll_h)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_signals_tab_grid")
                .num_columns(8)
                .striped(true)
                .spacing([9.0, 2.0])
                .show(ui, |ui| {
                    for hdr in [
                        "Signal",
                        "Shift (ppm)",
                        "Mult",
                        "J (Hz)",
                        "FWHM",
                        "RMS",
                        "Residual",
                        "Actions",
                    ] {
                        ui.label(egui::RichText::new(hdr).size(11.5).strong());
                    }
                    ui.end_row();
                    for (i, sig) in state.fitted_signals.iter().enumerate() {
                        let sel = state.selected_signal_idx == Some(i);
                        let lbl = if !sig.qm_refined {
                            sig.atom_label.clone()
                        } else if sig.fit_model == MultipletFitModel::FirstOrder {
                            format!("{} [First-order]", sig.atom_label)
                        } else {
                            format!("{} [QM]", sig.atom_label)
                        };
                        let sig_resp = ui.selectable_label(sel, egui::RichText::new(lbl).size(11.5));
                        let sig_resp = if sig.qm_refined && sig.fit_model == MultipletFitModel::FirstOrder {
                            sig_resp.on_hover_text("Explicit first-order Pascal multiplet fit (no active molecular structure).")
                        } else {
                            sig_resp.on_hover_text("Detected 1H signal cluster; click to inspect or refine.")
                        };
                        if sig_resp.clicked() {
                            select_idx = Some(i);
                        }
                        ui.label(
                            egui::RichText::new(format!("{:.4}", clean_zero(sig.center_ppm, 1e-6)))
                                .size(11.5)
                                .monospace(),
                        );
                        ui.label(egui::RichText::new(&sig.multiplicity).size(11.5));
                        let js = if sig.signed_couplings_hz.is_empty() {
                            "-".to_string()
                        } else if !sig.qm_refined || sig.fit_model == MultipletFitModel::FirstOrder {
                            let vals = sig
                                .signed_couplings_hz
                                .iter()
                                .map(|j| format!("{:.2}", j.abs()))
                                .collect::<Vec<_>>()
                                .join(", ");
                            format!("|J| = {vals}")
                        } else {
                            let all_undetermined = sig.signed_couplings_hz.iter().enumerate().all(|(k, _)| {
                                sig.coupling_sign_status
                                    .get(k)
                                    .copied()
                                    .unwrap_or(CouplingSignStatus::Undetermined)
                                    == CouplingSignStatus::Undetermined
                            });
                            if all_undetermined {
                                let vals = sig
                                    .signed_couplings_hz
                                    .iter()
                                    .map(|j| format!("{:.2}", j.abs()))
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("|J| = {vals}")
                            } else {
                                sig.signed_couplings_hz
                                    .iter()
                                    .enumerate()
                                    .map(|(k, &j)| {
                                        let status = sig
                                            .coupling_sign_status
                                            .get(k)
                                            .copied()
                                            .unwrap_or(CouplingSignStatus::Undetermined);
                                        match status {
                                            CouplingSignStatus::Determined
                                            | CouplingSignStatus::GaugeRelative => {
                                                format!("{j:+.2}")
                                            }
                                            CouplingSignStatus::Undetermined => {
                                                format!("|J| = {:.2}", j.abs())
                                            }
                                        }
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            }
                        };
                        ui.label(egui::RichText::new(js).size(11.5).monospace());
                        ui.label(
                            egui::RichText::new(format!("{:.2} Hz", sig.fwhm_hz))
                                .size(11.5)
                                .monospace(),
                        );
                        ui.label(
                            egui::RichText::new(format!("{:.3e}", sig.rms_residual))
                                .size(11.5)
                                .monospace(),
                        );
                        paint_residual_sparkline(
                            ui,
                            &sig.residual_sparkline,
                            egui::vec2(72.0, 17.0),
                            paper_white,
                        );
                        ui.horizontal(|ui| {
                            if ui.button(egui::RichText::new("Zoom").size(11.5)).clicked() {
                                zoom_idx = Some(i);
                            }
                            if ui
                                .add_enabled(
                                    !refine_disabled,
                                    egui::Button::new(egui::RichText::new("Refine").size(11.5)),
                                )
                                .on_disabled_hover_text(disabled_tip_str)
                                .clicked()
                            {
                                refine_idx = Some(i);
                            }
                        });
                        ui.end_row();
                    }
                });
        });

    let select_sig =
        |state: &mut Stack1dState, octet_opt: &mut Option<&mut ChemDrawPanel>, i: usize| {
            if let Some(octet) = octet_opt.as_mut() {
                state.select_signal_and_cross_highlight(i, octet);
            } else {
                state.selected_signal_idx = Some(i);
                if let Some(sig) = state.fitted_signals.get(i) {
                    state.highlighted_atom_indices = sig.atom_indices.clone();
                }
            }
        };
    if let Some(i) = select_idx {
        select_sig(state, &mut octet_opt, i);
    }
    if let Some(i) = zoom_idx {
        state.zoom_to_signal(i);
        select_sig(state, &mut octet_opt, i);
    }
    if let Some(i) = refine_idx {
        select_sig(state, &mut octet_opt, i);
        let _ = state.refine_signal_with_qm(i);
    }
}

fn render_residuals_inspector_tab(ui: &mut egui::Ui, state: &mut Stack1dState) {
    let paper_white = resolve_paper_white(state, ui.ctx());
    let signals_owned_elsewhere = state.active_trace_does_not_own_signals();
    let refine_disabled_tip = refine_disabled_reason(state);
    let refine_disabled = refine_disabled_tip.is_some();
    let disabled_tip_str = refine_disabled_tip.as_deref().unwrap_or("");
    if signals_owned_elsewhere {
        render_foreign_signal_owner_banner(ui, state, paper_white);
        ui.add_space(4.0);
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Residual Windows:").size(12.0).strong());
        if let Some(rms) = state.global_fit_rms_residual {
            ui.label(
                egui::RichText::new(format!("Global RMS: {rms:.4e}"))
                    .size(11.5)
                    .monospace(),
            );
        }
        if let Some(r2) = state.global_fit_r_squared {
            ui.label(
                egui::RichText::new(format!("R2: {r2:.4}"))
                    .size(11.5)
                    .monospace(),
            );
        }
        if ui
            .add_enabled(
                !refine_disabled,
                egui::Button::new(egui::RichText::new("Recompute").size(11.5)),
            )
            .on_disabled_hover_text(disabled_tip_str)
            .clicked()
        {
            state.rebuild_global_fitted_and_residual_traces();
            state.rebuild_residual_windows();
        }
    });
    if state.residual_windows.is_empty() {
        ui.label(
            egui::RichText::new("No residual windows computed yet.")
                .size(11.5)
                .weak(),
        );
        return;
    }

    let mut zoom_target: Option<(usize, f64, f64)> = None;
    let res_scroll_h = (ui.available_height() - 2.0).clamp(96.0, 420.0);
    egui::ScrollArea::vertical()
        .id_salt("stack1d_residuals_tab_scroll")
        .max_height(res_scroll_h)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_residuals_tab_grid")
                .num_columns(7)
                .striped(true)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    for hdr in [
                        "Window",
                        "Range (ppm)",
                        "RMS",
                        "Max |Res|",
                        "Unassigned",
                        "Sparkline",
                        "Zoom",
                    ] {
                        ui.label(egui::RichText::new(hdr).size(11.5).strong());
                    }
                    ui.end_row();
                    for (i, rw) in state.residual_windows.iter().enumerate() {
                        ui.label(egui::RichText::new(&rw.label).size(11.5).strong());
                        ui.label(
                            egui::RichText::new(format!("{:.3}..{:.3}", rw.lo_ppm, rw.hi_ppm))
                                .size(11.5)
                                .monospace(),
                        );
                        ui.label(
                            egui::RichText::new(format!("{:.3e}", rw.rms_residual))
                                .size(11.5)
                                .monospace(),
                        );
                        ui.label(
                            egui::RichText::new(format!("{:.3e}", rw.max_abs_residual))
                                .size(11.5)
                                .monospace(),
                        );
                        ui.label(
                            egui::RichText::new(format!("{}", rw.unassigned_lines))
                                .size(11.5)
                                .monospace(),
                        );
                        paint_residual_sparkline(
                            ui,
                            &rw.sparkline,
                            egui::vec2(86.0, 20.0),
                            paper_white,
                        );
                        if ui.button(egui::RichText::new("Zoom").size(11.5)).clicked() {
                            zoom_target = Some((i, rw.lo_ppm, rw.hi_ppm));
                        }
                        ui.end_row();
                    }
                });
        });

    if let Some((idx, lo_w, hi_w)) = zoom_target {
        if idx < state.fitted_signals.len() {
            state.zoom_to_signal(idx);
        } else {
            state.push_zoom_window(lo_w - 0.04, hi_w + 0.04);
            state.fit_y_to_region(lo_w - 0.02, hi_w + 0.02);
        }
    }
}

fn render_assignments_inspector_tab(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet_opt: Option<&mut ChemDrawPanel>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new("EvidenceGraph Links:")
                .size(12.0)
                .strong(),
        );
        if let Some(ref g) = state.evidence_graph {
            let unass = g.unassigned_observations().len();
            ui.label(
                egui::RichText::new(format!(
                    "{} obs | {} targets | {} unassigned | {} alt sets",
                    g.observations.len(),
                    g.targets.len(),
                    unass,
                    g.alternative_sets.len()
                ))
                .size(11.5),
            );
        } else {
            ui.label(
                egui::RichText::new("No EvidenceGraph attached yet.")
                    .size(11.5)
                    .weak(),
            );
        }
    });

    let Some(ref g) = state.evidence_graph else {
        return;
    };
    let mut highlight_atoms: Option<Vec<usize>> = None;
    let mut zoom_ppm: Option<f64> = None;

    egui::ScrollArea::vertical()
        .id_salt("stack1d_assignments_tab_scroll")
        .max_height(190.0)
        .show(ui, |ui| {
            egui::Grid::new("stack1d_assignments_tab_grid")
                .num_columns(5)
                .striped(true)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    for hdr in ["Observation", "Shift", "Linked Targets", "Fit", "Zoom"] {
                        ui.label(egui::RichText::new(hdr).size(11.5).strong());
                    }
                    ui.end_row();
                    for obs in &g.observations {
                        let tgts = g.targets_for_observation(&obs.id);
                        let tgt_lbl = if tgts.is_empty() {
                            "Unassigned".to_string()
                        } else {
                            tgts.iter()
                                .map(|(t, mode)| format!("{} ({:?})", t.label, mode))
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        let atom_list: Vec<usize> = tgts
                            .iter()
                            .flat_map(|(t, _)| t.atom_indices.iter().copied())
                            .collect();
                        if ui
                            .selectable_label(false, egui::RichText::new(&obs.id).size(11.5))
                            .clicked()
                        {
                            highlight_atoms = Some(atom_list.clone());
                        }
                        let shift_txt = match &obs.anchor {
                            SpectralAnchor::Point1D { ppm, .. } => format!("{ppm:.4} ppm"),
                            SpectralAnchor::Region1D { lo_ppm, hi_ppm } => {
                                format!("{lo_ppm:.3}..{hi_ppm:.3}")
                            }
                            SpectralAnchor::CrossPeak2D { f2_ppm, f1_ppm, .. } => {
                                format!("{f2_ppm:.3}/{f1_ppm:.1}")
                            }
                        };
                        ui.label(egui::RichText::new(shift_txt).size(11.5).monospace());
                        ui.label(egui::RichText::new(tgt_lbl).size(11.5));
                        let fit_txt = obs
                            .fit_summary
                            .as_ref()
                            .map(|f| format!("{} ({} J)", f.multiplicity, f.couplings_hz.len()))
                            .unwrap_or_else(|| "-".to_string());
                        ui.label(egui::RichText::new(fit_txt).size(11.5));
                        if ui.button(egui::RichText::new("Zoom").size(11.5)).clicked() {
                            highlight_atoms = Some(atom_list);
                            zoom_ppm = match &obs.anchor {
                                SpectralAnchor::Point1D { ppm, .. } => Some(*ppm),
                                SpectralAnchor::Region1D { lo_ppm, hi_ppm } => {
                                    Some(0.5 * (lo_ppm + hi_ppm))
                                }
                                SpectralAnchor::CrossPeak2D { f2_ppm, .. } => Some(*f2_ppm),
                            };
                        }
                        ui.end_row();
                    }
                });
        });

    if let Some(atoms) = highlight_atoms {
        let canvas_atoms = octet_opt
            .as_deref()
            .map(|o| o.active_local_atoms_to_canvas(&atoms))
            .unwrap_or_else(|| atoms.clone());
        state.highlighted_atom_indices = canvas_atoms.clone();
        if let Some(octet) = octet_opt {
            octet.highlighted_nmr_atoms = canvas_atoms.iter().copied().collect();
            octet.hovered_atom_idx = canvas_atoms.first().copied();
        }
    }
    if let Some(p) = zoom_ppm {
        state.push_zoom_window(p - 0.12, p + 0.12);
        state.fit_y_to_region(p - 0.08, p + 0.08);
    }
}

fn render_simulation_inspector_tab(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet_opt: Option<&mut ChemDrawPanel>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new("Live GNN + HOSE 1D Simulation:")
                .size(12.0)
                .strong(),
        );
        if let Some(ref octet) = octet_opt {
            let status_txt = if octet.is_prediction_debounce_pending() {
                "Debouncing..."
            } else {
                "Synced"
            };
            ui.label(
                egui::RichText::new(format!(
                    "{} | Solvent: {} | {:.1} MHz | Rev {}",
                    status_txt,
                    octet.prediction_solvent_opt().unwrap_or("Unreported"),
                    octet.spectrometer_mhz,
                    octet.prediction_revision
                ))
                .size(11.5),
            );
        }
    });

    if let Some(octet) = octet_opt {
        if ui
            .button(egui::RichText::new("Recompute Now").size(11.5))
            .clicked()
        {
            octet.recompute_live_analytics();
            state.last_synced_octet_revision = 0;
        }
        let mut click_atom: Option<usize> = None;
        egui::ScrollArea::vertical()
            .id_salt("stack1d_sim_tab_scroll")
            .max_height(175.0)
            .show(ui, |ui| {
                egui::Grid::new("stack1d_sim_tab_grid")
                    .num_columns(5)
                    .striped(true)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        for hdr in ["Nucleus", "Atoms", "Shift (ppm)", "Mult", "J (Hz)"] {
                            ui.label(egui::RichText::new(hdr).size(11.5).strong());
                        }
                        ui.end_row();
                        let local_to_canvas = octet.active_molecule_local_to_canvas_map();
                        for (nuc, list) in [("1H", &octet.cached_1h), ("13C", &octet.cached_13c)] {
                            for s in list {
                                let at_lbl = s
                                    .atom_indices
                                    .iter()
                                    .map(|&li| {
                                        let ci = local_to_canvas.get(li).copied();
                                        ci.and_then(|idx| {
                                            octet.scene.atoms.get(idx).map(|a| (a, idx))
                                        })
                                        .map(|(a, idx)| format!("{}{}", a.label, idx + 1))
                                        .unwrap_or_else(|| format!("#{}", li + 1))
                                    })
                                    .collect::<Vec<_>>()
                                    .join(",");
                                let is_sel = s.atom_indices.iter().any(|&li| {
                                    state.highlighted_atom_indices.iter().any(|&ci| {
                                        octet.canvas_atom_to_active_local(ci) == Some(li)
                                    })
                                });
                                if ui
                                    .selectable_label(is_sel, egui::RichText::new(nuc).size(11.5))
                                    .clicked()
                                {
                                    click_atom = s
                                        .atom_indices
                                        .first()
                                        .and_then(|&li| local_to_canvas.get(li).copied());
                                }
                                ui.label(egui::RichText::new(at_lbl).size(11.5));
                                ui.label(
                                    egui::RichText::new(format!("{:.3}", s.ppm))
                                        .size(11.5)
                                        .monospace(),
                                );
                                ui.label(egui::RichText::new(s.multiplicity.as_str()).size(11.5));
                                let js = if s.couplings_hz.is_empty() {
                                    "-".to_string()
                                } else {
                                    s.couplings_hz
                                        .iter()
                                        .map(|j| format!("{j:.1}"))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                };
                                ui.label(egui::RichText::new(js).size(11.5).monospace());
                                ui.end_row();
                            }
                        }
                    });
            });
        if let Some(ai) = click_atom {
            state.highlight_from_atom(ai, octet);
        }
    } else if !state.fitted_signals.is_empty() {
        ui.label(
            egui::RichText::new(format!(
                "{} fitted/simulated signals synchronized.",
                state.fitted_signals.len()
            ))
            .size(11.5),
        );
    }
}

/// Draw the compact interactive 2D chemical structure inside Zone 2 Inspector with bidirectional
/// highlight rings (`atom <-> 1D peak <-> 2D cross-peak`) and single-keystroke heteroatom hotkeys.
fn draw_2d_structure_mini_panel(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet: &mut ChemDrawPanel,
    paper_white: bool,
    height_px: f32,
) {
    state.last_structure_card_rect = None;
    state.last_structure_bbox_rect = None;
    let w = (ui.available_width() - 6.0).max(200.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, height_px), egui::Sense::click());
    state.last_structure_card_rect = Some(rect);
    let painter = ui.painter_at(rect);
    let bg = if paper_white {
        egui::Color32::from_rgb(255, 255, 255)
    } else {
        egui::Color32::from_rgb(12, 18, 30)
    };
    let border = if paper_white {
        egui::Color32::from_rgb(203, 213, 225)
    } else {
        egui::Color32::from_rgb(51, 65, 85)
    };
    painter.rect(
        rect,
        4.0,
        bg,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    if octet.scene.atoms.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No structure sketched",
            egui::FontId::proportional(11.5),
            egui::Color32::GRAY,
        );
        return;
    }

    let mut raw_min_x = f64::INFINITY;
    let mut raw_max_x = f64::NEG_INFINITY;
    let mut raw_min_y = f64::INFINITY;
    let mut raw_max_y = f64::NEG_INFINITY;
    for a in &octet.scene.atoms {
        if a.is_multi_center() {
            continue;
        }
        raw_min_x = raw_min_x.min(a.x);
        raw_max_x = raw_max_x.max(a.x);
        raw_min_y = raw_min_y.min(a.y);
        raw_max_y = raw_max_y.max(a.y);
    }
    for arr in &octet.scene.reaction_arrows {
        raw_min_x = raw_min_x.min(arr.from[0]).min(arr.to[0]);
        raw_max_x = raw_max_x.max(arr.from[0]).max(arr.to[0]);
        raw_min_y = raw_min_y.min(arr.from[1]).min(arr.to[1]);
        raw_max_y = raw_max_y.max(arr.from[1]).max(arr.to[1]);
    }
    // Tight padding so heteroatom labels clear borders while filling >= 55% of card height (U16)
    let min_x = raw_min_x - 0.25;
    let max_x = raw_max_x + 0.25;
    let min_y = raw_min_y - 0.25;
    let max_y = raw_max_y + 0.25;
    let span_x = (max_x - min_x).max(1.5);
    let span_y = (max_y - min_y).max(1.5);
    let pad = 6.0_f32;
    let scale = (((rect.width() - pad * 2.0) / span_x as f32)
        .min((rect.height() - pad * 2.0) / span_y as f32))
    .clamp(2.0, 80.0);
    let cx_mol = 0.5 * (min_x + max_x);
    let cy_mol = 0.5 * (min_y + max_y);
    let to_scr = |xm: f64, ym: f64| -> egui::Pos2 {
        egui::pos2(
            rect.center().x + ((xm - cx_mol) as f32) * scale,
            rect.center().y - ((ym - cy_mol) as f32) * scale,
        )
    };
    if raw_min_x.is_finite()
        && raw_max_x.is_finite()
        && raw_min_y.is_finite()
        && raw_max_y.is_finite()
    {
        let scr_tl = to_scr(raw_min_x, raw_max_y);
        let scr_br = to_scr(raw_max_x, raw_min_y);
        state.last_structure_bbox_rect = Some(
            egui::Rect::from_two_pos(scr_tl, scr_br)
                .expand(6.0)
                .intersect(rect),
        );
    }

    let bond_col = if paper_white {
        egui::Color32::from_rgb(15, 23, 42)
    } else {
        egui::Color32::from_rgb(226, 232, 240)
    };
    for b in &octet.scene.bonds {
        let (Some(a1), Some(a2)) = (octet.scene.atoms.get(b.a), octet.scene.atoms.get(b.b)) else {
            continue;
        };
        let p1 = to_scr(a1.x, a1.y);
        let p2 = to_scr(a2.x, a2.y);
        let d = p2 - p1;
        let l = d.length().max(1.0);
        let perp = egui::vec2(-d.y / l, d.x / l);
        match b.order {
            nmr_core::chem_render::BondOrder::Double => {
                let off = perp * 2.0;
                painter.line_segment([p1 + off, p2 + off], egui::Stroke::new(1.3, bond_col));
                painter.line_segment([p1 - off, p2 - off], egui::Stroke::new(1.3, bond_col));
            }
            nmr_core::chem_render::BondOrder::Triple => {
                let off = perp * 2.6;
                painter.line_segment([p1, p2], egui::Stroke::new(1.3, bond_col));
                painter.line_segment([p1 + off, p2 + off], egui::Stroke::new(1.2, bond_col));
                painter.line_segment([p1 - off, p2 - off], egui::Stroke::new(1.2, bond_col));
            }
            nmr_core::chem_render::BondOrder::Aromatic => {
                painter.line_segment([p1, p2], egui::Stroke::new(1.4, bond_col));
                let off = perp * 2.2;
                painter.line_segment(
                    [p1 + off * 0.8 + d * 0.15, p2 + off * 0.8 - d * 0.15],
                    egui::Stroke::new(1.0, bond_col),
                );
            }
            _ => {
                painter.line_segment([p1, p2], egui::Stroke::new(1.4, bond_col));
            }
        }
    }

    let mut hovered_ai: Option<usize> = None;
    if let Some(hp) = resp.hover_pos() {
        let mut best_d = 14.0_f32;
        for (i, a) in octet.scene.atoms.iter().enumerate() {
            if a.is_multi_center() {
                continue;
            }
            let dist = to_scr(a.x, a.y).distance(hp);
            if dist < best_d {
                best_d = dist;
                hovered_ai = Some(i);
            }
        }
        if let Some(ai) = hovered_ai {
            octet.hovered_atom_idx = Some(ai);
            octet.hover_target = Some(HoverTarget::Atom(ai));
        }
    }

    for (i, a) in octet.scene.atoms.iter().enumerate() {
        if a.is_multi_center() {
            continue;
        }
        let p = to_scr(a.x, a.y);
        let is_hl = state.highlighted_atom_indices.contains(&i)
            || octet.highlighted_nmr_atoms.contains(&i)
            || octet.hovered_atom_idx == Some(i)
            || octet.selected_atoms.contains(&i);
        if is_hl {
            let ring_col = if octet.hovered_atom_idx == Some(i) {
                egui::Color32::from_rgb(245, 158, 11)
            } else {
                egui::Color32::from_rgb(56, 189, 248)
            };
            painter.circle_filled(
                p,
                9.5,
                egui::Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 44),
            );
            painter.circle_stroke(p, 9.5, egui::Stroke::new(1.8, ring_col));
        }
        if a.label != "C" || a.show_carbon || a.text.is_some() {
            let txt = a.text.as_deref().unwrap_or(a.label.as_str());
            let txt_col = match a.label.as_str() {
                "N" => egui::Color32::from_rgb(59, 130, 246),
                "O" => egui::Color32::from_rgb(239, 68, 68),
                "S" => egui::Color32::from_rgb(202, 138, 4),
                "F" | "Cl" => egui::Color32::from_rgb(22, 163, 74),
                "Br" => egui::Color32::from_rgb(153, 27, 27),
                "I" => egui::Color32::from_rgb(126, 34, 206),
                _ => bond_col,
            };
            painter.circle_filled(p, 6.5, bg);
            painter.text(
                p,
                egui::Align2::CENTER_CENTER,
                txt,
                egui::FontId::proportional(11.0),
                txt_col,
            );
        }
    }

    if resp.clicked() {
        if let Some(ai) = hovered_ai {
            state.highlight_from_atom(ai, octet);
        }
    }

    if resp.hovered() && !ui.ctx().egui_wants_keyboard_input() {
        if let Some(ai) = hovered_ai.or(octet.hovered_atom_idx) {
            let now_s = ui.input(|i| i.time);
            let sym_opt = ui.input(|i| {
                if i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt {
                    return None;
                }
                if i.key_pressed(egui::Key::L) {
                    Some("Cl")
                } else if i.key_pressed(egui::Key::B) {
                    Some(if i.modifiers.shift { "B" } else { "Br" })
                } else {
                    [
                        (egui::Key::C, "C"),
                        (egui::Key::N, "N"),
                        (egui::Key::O, "O"),
                        (egui::Key::S, "S"),
                        (egui::Key::P, "P"),
                        (egui::Key::F, "F"),
                        (egui::Key::I, "I"),
                    ]
                    .into_iter()
                    .find_map(|(k, s)| i.key_pressed(k).then_some(s))
                }
            });
            if let Some(sym) = sym_opt {
                if let Some(a) = octet.scene.atoms.get_mut(ai) {
                    a.label = sym.to_string();
                    a.text = None;
                    a.show_carbon = sym == "C";
                    octet.mark_structure_or_solvent_edited(now_s);
                    state.last_synced_octet_revision = 0;
                }
            }
        }
    }
}

/// Draw the 2D HSQC cross-peak correlation mini-plot with labeled ¹H/¹³C axes, ticks,
/// auto-fitted bounds, readable cross-peaks, and 2D box lasso selection (`Spec 24 U8`).
fn draw_2d_hsqc_mini_panel(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet: &mut ChemDrawPanel,
    paper_white: bool,
    height_px: f32,
) {
    let w = (ui.available_width() - 6.0).max(200.0);
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(w, height_px), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let bg = if paper_white {
        egui::Color32::from_rgb(248, 250, 252)
    } else {
        egui::Color32::from_rgb(10, 15, 26)
    };
    let border = if paper_white {
        egui::Color32::from_rgb(148, 163, 184)
    } else {
        egui::Color32::from_rgb(51, 65, 85)
    };
    let grid_col = if paper_white {
        egui::Color32::from_rgba_unmultiplied(148, 163, 184, 70)
    } else {
        egui::Color32::from_rgba_unmultiplied(71, 85, 105, 80)
    };
    painter.rect(
        rect,
        4.0,
        bg,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    let plot = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 40.0, rect.top() + 16.0),
        egui::pos2(rect.right() - 18.0, rect.bottom() - 20.0),
    );
    state.last_hsqc_plot_rect = Some(plot);
    state.last_hsqc_marker_rects.clear();
    state.last_hsqc_c13_ticks.clear();
    let (f2_lo, f2_hi, f1_lo, f1_hi) = if state.cross_peaks_2d.is_empty() {
        (-0.5_f64, 10.5_f64, -10.0_f64, 175.0_f64)
    } else {
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        let mut c_min = f64::INFINITY;
        let mut c_max = f64::NEG_INFINITY;
        for cp in &state.cross_peaks_2d {
            if cp.f2_ppm.is_finite() {
                h_min = h_min.min(cp.f2_ppm);
                h_max = h_max.max(cp.f2_ppm);
            }
            if cp.f1_ppm.is_finite() {
                c_min = c_min.min(cp.f1_ppm);
                c_max = c_max.max(cp.f1_ppm);
            }
        }
        let f2_lo = if h_min.is_finite() {
            (h_min - 0.7).max(-0.5)
        } else {
            0.0
        };
        let f2_hi = if h_max.is_finite() {
            (h_max + 0.7).max(f2_lo + 1.8)
        } else {
            10.5
        };
        let c_span_raw = if c_min.is_finite() && c_max.is_finite() {
            (c_max - c_min).max(20.0)
        } else {
            160.0
        };
        let c_pad = (c_span_raw * 0.16).max(20.0);
        let f1_lo = if c_min.is_finite() {
            (c_min - c_pad).clamp(-10.0, 0.0)
        } else {
            -10.0
        };
        let f1_hi = if c_max.is_finite() {
            (c_max + c_pad).max(168.0)
        } else {
            175.0
        };
        (f2_lo, f2_hi, f1_lo, f1_hi)
    };

    let marker_pad = 5.5_f32.min(plot.width() * 0.2).min(plot.height() * 0.2);
    let inner_plot = plot.shrink(marker_pad);
    let to_scr = |f2: f64, f1: f64| -> egui::Pos2 {
        let tx = ((f2_hi - f2) / (f2_hi - f2_lo)).clamp(0.0, 1.0) as f32;
        let ty = ((f1 - f1_lo) / (f1_hi - f1_lo)).clamp(0.0, 1.0) as f32;
        egui::pos2(
            inner_plot.left() + tx * inner_plot.width(),
            inner_plot.top() + ty * inner_plot.height(),
        )
    };
    let to_ppm = |pos: egui::Pos2| -> [f64; 2] {
        let tx = ((pos.x - inner_plot.left()) / inner_plot.width().max(1.0)).clamp(0.0, 1.0) as f64;
        let ty = ((pos.y - inner_plot.top()) / inner_plot.height().max(1.0)).clamp(0.0, 1.0) as f64;
        [f2_hi - tx * (f2_hi - f2_lo), f1_lo + ty * (f1_hi - f1_lo)]
    };

    let txt_col = if paper_white {
        egui::Color32::from_rgb(51, 65, 85)
    } else {
        egui::Color32::from_rgb(148, 163, 184)
    };
    painter.text(
        egui::pos2(plot.left(), rect.top() + 3.0),
        egui::Align2::LEFT_TOP,
        "2D HSQC",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        txt_col,
    );

    // Nice-number (1/2/5 * 10^k) axis ticks + light gridlines (U8r, >= 11px font)
    let h_span = (f2_hi - f2_lo).max(1e-6);
    let h_step = nice_nmr_tick_step(h_span, 4);
    let h_first = (f2_lo / h_step).ceil() as i64;
    let h_last = (f2_hi / h_step).floor() as i64;
    let h_decimals = if h_step >= 1.0 - 1e-9 {
        0
    } else if h_step >= 0.1 - 1e-9 {
        1
    } else {
        2
    };
    let mut prev_hx: Option<f32> = None;
    for k in (h_first..=h_last).rev() {
        let h_val = clean_zero((k as f64) * h_step, 1e-6);
        let t = ((f2_hi - h_val) / h_span).clamp(0.0, 1.0);
        let sx = inner_plot.left() + (t as f32) * inner_plot.width();
        if sx < inner_plot.left() + 1.0 || sx > inner_plot.right() - 1.0 {
            continue;
        }
        painter.line_segment(
            [egui::pos2(sx, plot.top()), egui::pos2(sx, plot.bottom())],
            egui::Stroke::new(0.6, grid_col),
        );
        painter.line_segment(
            [
                egui::pos2(sx, plot.bottom()),
                egui::pos2(sx, plot.bottom() + 3.5),
            ],
            egui::Stroke::new(1.0, border),
        );
        if prev_hx.is_none_or(|px| (sx - px).abs() >= 24.0) {
            prev_hx = Some(sx);
            painter.text(
                egui::pos2(sx, plot.bottom() + 4.5),
                egui::Align2::CENTER_TOP,
                format!("{h_val:.h_decimals$}"),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                txt_col,
            );
        }
    }

    let c_span = (f1_hi - f1_lo).max(1e-6);
    let c_step = if (110.0..=220.0).contains(&c_span) {
        50.0
    } else {
        nice_nmr_tick_step(c_span, 3)
    };
    let c_first = (f1_lo / c_step).ceil() as i64;
    let c_last = (f1_hi / c_step).floor() as i64;
    let c_decimals = if c_step >= 1.0 - 1e-9 { 0 } else { 1 };
    let mut prev_cy: Option<f32> = None;
    for k in c_first..=c_last {
        let c_val = clean_zero((k as f64) * c_step, 1e-6);
        let t = ((c_val - f1_lo) / c_span).clamp(0.0, 1.0);
        let sy = inner_plot.top() + (t as f32) * inner_plot.height();
        if sy < inner_plot.top() + 1.0 || sy > inner_plot.bottom() - 1.0 {
            continue;
        }
        painter.line_segment(
            [egui::pos2(plot.left(), sy), egui::pos2(plot.right(), sy)],
            egui::Stroke::new(0.6, grid_col),
        );
        painter.line_segment(
            [
                egui::pos2(plot.left() - 3.5, sy),
                egui::pos2(plot.left(), sy),
            ],
            egui::Stroke::new(1.0, border),
        );
        if prev_cy.is_none_or(|py| (sy - py).abs() >= 11.0) {
            prev_cy = Some(sy);
            state.last_hsqc_c13_ticks.push(c_val);
            painter.text(
                egui::pos2(plot.left() - 5.0, sy),
                egui::Align2::RIGHT_CENTER,
                format!("{c_val:.c_decimals$}"),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                txt_col,
            );
        }
    }
    painter.rect_stroke(
        plot,
        0.0,
        egui::Stroke::new(0.9, border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        egui::pos2(plot.right(), rect.top() + 3.0),
        egui::Align2::RIGHT_TOP,
        "¹H / ¹³C",
        egui::FontId::monospace(TYPE_CAPTION_PX),
        txt_col,
    );

    let mut hovered_cp: Option<usize> = None;
    if let Some(hp) = resp.hover_pos() {
        let mut best_d = 14.0_f32;
        for (i, cp) in state.cross_peaks_2d.iter().enumerate() {
            let d = to_scr(cp.f2_ppm, cp.f1_ppm).distance(hp);
            if d < best_d {
                best_d = d;
                hovered_cp = Some(i);
            }
        }
        state.hovered_cross_peak_idx = hovered_cp;
    }

    let local_hl: Vec<usize> = state
        .highlighted_atom_indices
        .iter()
        .filter_map(|&ci| octet.canvas_atom_to_active_local(ci))
        .collect();
    let marker_painter = painter.with_clip_rect(plot);
    for (i, cp) in state.cross_peaks_2d.iter().enumerate() {
        let p = to_scr(cp.f2_ppm, cp.f1_ppm);
        state
            .last_hsqc_marker_rects
            .push(egui::Rect::from_center_size(p, egui::vec2(10.0, 10.0)));
        let atom_hl = cp.atom_indices.iter().any(|a| local_hl.contains(a));
        let is_hl = atom_hl
            || state.selected_cross_peak_idx == Some(i)
            || state.hovered_cross_peak_idx == Some(i);
        let dot_col = if is_hl {
            egui::Color32::from_rgb(245, 158, 11)
        } else {
            egui::Color32::from_rgb(14, 165, 233)
        };
        marker_painter.circle_filled(p, if is_hl { 5.5 } else { 4.5 }, dot_col);
        marker_painter.circle_stroke(
            p,
            if is_hl { 8.5 } else { 4.8 },
            egui::Stroke::new(
                if is_hl { 1.6 } else { 0.8 },
                if is_hl {
                    egui::Color32::from_rgb(56, 189, 248)
                } else {
                    egui::Color32::from_rgba_unmultiplied(2, 132, 199, 140)
                },
            ),
        );
    }
    if let Some(cp_i) = hovered_cp {
        if let Some(cp) = state.cross_peaks_2d.get(cp_i) {
            resp.clone().on_hover_text(format!(
                "{} | δ¹H {:.2} ppm, δ¹³C {:.1} ppm",
                cp.label, cp.f2_ppm, cp.f1_ppm
            ));
        }
    }

    if let Some(sel) = &state.active_region_selection {
        if let (Some(f1_lo_s), Some(f1_hi_s)) = (sel.f1_lo_ppm, sel.f1_hi_ppm) {
            let r =
                egui::Rect::from_two_pos(to_scr(sel.hi_ppm, f1_lo_s), to_scr(sel.lo_ppm, f1_hi_s));
            painter.rect(
                r,
                2.0,
                egui::Color32::from_rgba_unmultiplied(14, 165, 233, 38),
                egui::Stroke::new(1.4, egui::Color32::from_rgb(14, 165, 233)),
                egui::StrokeKind::Inside,
            );
        }
    }
    if let (Some(a), Some(b)) = (
        state.active_2d_lasso_drag_start,
        state.active_2d_lasso_drag_current,
    ) {
        let r = egui::Rect::from_two_pos(to_scr(a[0], a[1]), to_scr(b[0], b[1]));
        painter.rect(
            r,
            2.0,
            egui::Color32::from_rgba_unmultiplied(56, 189, 248, 45),
            egui::Stroke::new(1.5, egui::Color32::from_rgb(56, 189, 248)),
            egui::StrokeKind::Inside,
        );
    }

    if resp.drag_started() {
        if let Some(p) = resp.interact_pointer_pos() {
            let pt = to_ppm(p);
            state.active_2d_lasso_drag_start = Some(pt);
            state.active_2d_lasso_drag_current = Some(pt);
        }
    }
    if resp.dragged() {
        if let Some(p) = resp.interact_pointer_pos() {
            state.active_2d_lasso_drag_current = Some(to_ppm(p));
        }
    }
    if resp.drag_stopped() {
        if let (Some(a), Some(b)) = (
            state.active_2d_lasso_drag_start.take(),
            state.active_2d_lasso_drag_current.take(),
        ) {
            state.select_region_window_2d(a[0], b[0], a[1], b[1], Some(ExperimentKind::Hsqc));
        }
    } else if resp.clicked() {
        if let Some(cp_i) = hovered_cp {
            state.highlight_from_cross_peak(cp_i, octet);
        }
    }
}

/// Zone 2 Right Inspector: interactive 2D structure + 2D HSQC cross-peak plot, provisional fit
/// diagnostics (RMS residual, H-count discrepancies, unassigned lines), and zoomed Signal detail
/// card with signed couplings and 1-click QM Refine.
fn draw_small_molecule_zone2_inspector(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet: &mut ChemDrawPanel,
    paper_white: bool,
) {
    let avail_h = ui.available_height();
    let (struct_h, hsqc_h) = if avail_h < 640.0 {
        (132.0, 114.0)
    } else if avail_h < 700.0 {
        (168.0, 122.0)
    } else {
        (204.0, 148.0)
    };
    let now_s = ui.input(|i| i.time);
    egui::ScrollArea::vertical()
        .id_salt("small_mol_zone2_scroll")
        .show(ui, |ui| {
            let content_max_w = (ui.available_width() - 24.0).max(180.0);
            ui.set_max_width(content_max_w);
            ui.label(
                egui::RichText::new("2D Structure & Cross-Links")
                    .size(12.5)
                    .strong(),
            );
            ui.scope(|ui| {
                ui.set_max_width(content_max_w);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    for (lbl, tid) in [
                        ("Ph", "benzene"),
                        ("Cy", "cyclohexane"),
                        ("C5", "cyclopentane"),
                        ("Py", "pyridine"),
                    ] {
                        if ui.button(egui::RichText::new(lbl).size(11.0)).clicked() {
                            let prev_atoms = octet.scene.atoms.len();
                            let prev_bonds = octet.scene.bonds.len();
                            let prev_rev = octet.prediction_revision;
                            octet.stamp_quick_ring(tid);
                            if octet.scene.atoms.len() != prev_atoms
                                || octet.scene.bonds.len() != prev_bonds
                                || octet.prediction_revision != prev_rev
                            {
                                state.last_synced_octet_revision = 0;
                                refresh_predicted_overlay_if_enabled(state, octet);
                            }
                        }
                    }
                    for grp in ["OH", "OMe", "NH2", "CO2H", "CF3", "CN"] {
                        if ui
                            .button(egui::RichText::new(format!("+{grp}")).size(11.0))
                            .clicked()
                        {
                            if octet.sprout_functional_group(grp) {
                                state.last_synced_octet_revision = 0;
                                refresh_predicted_overlay_if_enabled(state, octet);
                            } else if !octet.status_msg.is_empty() {
                                state.status_message = octet.status_msg.clone();
                                state.export_toast =
                                    Some((octet.status_msg.clone(), true, now_s + 4.0));
                            }
                        }
                    }
                });
            });

            draw_2d_structure_mini_panel(ui, state, octet, paper_white, struct_h);
            ui.add_space(if avail_h < 640.0 { 2.0 } else { 4.0 });
            draw_2d_hsqc_mini_panel(ui, state, octet, paper_white, hsqc_h);
            ui.add_space(if avail_h < 640.0 { 2.0 } else { 6.0 });

            let active_is_13c = state.active_trace_is_13c();
            if active_is_13c {
                let kind_lbl = if state.active_trace_is_predicted() {
                    "Predicted 13C"
                } else {
                    "13C spectrum"
                };
                egui::Frame::group(ui.style())
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_max_width((content_max_w - 22.0).max(160.0));
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(format!(
                                    "{kind_lbl} · {} peaks (switch to 1H for multiplet fitting & diagnostics)",
                                    state.picked_peaks.len()
                                ))
                                .size(11.5)
                                .weak(),
                            )
                            .wrap(),
                        );
                    });
            } else {
            let (rms_opt, meas_h_opt, h_disc_opt, unassigned_cnt) =
                state.provisional_fit_diagnostics();
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(egui::RichText::new("Fit Diagnostics").size(12.0).strong());
                egui::Grid::new("small_mol_diag_grid")
                    .num_columns(2)
                    .spacing([8.0, 2.0])
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("RMS Residual:").size(11.5));
                        ui.label(
                            egui::RichText::new(
                                rms_opt
                                    .map(|r| {
                                        if r >= 1e-4 {
                                            format!("{r:.4}")
                                        } else {
                                            format!("{r:.2e}")
                                        }
                                    })
                                    .unwrap_or_else(|| "-".to_string()),
                            )
                            .size(11.5)
                            .monospace(),
                        );
                        ui.end_row();

                        ui.label(egui::RichText::new("H Count (Exp/Meas):").size(11.5));
                        let exp_txt = state
                            .expected_formula_protons
                            .map(|h| format!("{h}H"))
                            .unwrap_or_else(|| "-".to_string());
                        let meas_txt = meas_h_opt
                            .map(|h| format!("{h:.2}H"))
                            .unwrap_or_else(|| "-".to_string());
                        let diff_txt = h_disc_opt
                            .map(|d| format!(" ({d:+.2}H)"))
                            .unwrap_or_default();
                        let h_col = if h_disc_opt.is_some_and(|d| d.abs() > 0.45) {
                            egui::Color32::from_rgb(234, 88, 12)
                        } else {
                            ui.visuals().text_color()
                        };
                        ui.label(
                            egui::RichText::new(format!("{exp_txt} / {meas_txt}{diff_txt}"))
                                .size(11.5)
                                .monospace()
                                .color(h_col),
                        );
                        ui.end_row();

                        let solv_cnt = state
                            .last_residual_audit
                            .as_ref()
                            .map(|a| a.solvent_reference_windows.len())
                            .unwrap_or(0);
                        ui.label(egui::RichText::new("Unassigned Lines:").size(11.5));
                        let unass_lbl = if solv_cnt > 0 {
                            format!("{unassigned_cnt} ({solv_cnt} solvent/ref)")
                        } else {
                            format!("{unassigned_cnt}")
                        };
                        ui.label(
                            egui::RichText::new(unass_lbl)
                                .size(11.5)
                                .monospace(),
                        );
                        ui.end_row();
                    });
            });
            ui.add_space(6.0);

            egui::Frame::group(ui.style())
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_max_width((content_max_w - 22.0).max(160.0));
                    if let Some(sig_idx) = state.selected_signal_idx {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Signal Detail").size(12.0).strong());
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button(egui::RichText::new("Zoom").size(11.5)).clicked() {
                                        state.zoom_to_signal(sig_idx);
                                    }
                                    let has_struct = state.structure_h_topology.is_some();
                                    let btn_lbl = if has_struct {
                                        "Refine (QM)"
                                    } else {
                                        "Refine (First-order)"
                                    };
                                    let btn_tip = if has_struct {
                                        "Fit active-spin QM spin system from 2D H-H coupling topology"
                                    } else {
                                        "Fit explicit structure-free first-order Pascal multiplet in window"
                                    };
                                    let disabled_tip = refine_disabled_reason(state);
                                    if ui
                                        .add_enabled(
                                            disabled_tip.is_none(),
                                            egui::Button::new(
                                                egui::RichText::new(btn_lbl).size(11.5),
                                            ),
                                        )
                                        .on_hover_text(btn_tip)
                                        .on_disabled_hover_text(disabled_tip.as_deref().unwrap_or(""))
                                        .clicked()
                                    {
                                        let _ = state.refine_signal_with_qm(sig_idx);
                                    }
                                },
                            );
                        });
                        if let Some(sig) = state.fitted_signals.get(sig_idx).cloned() {
                            ui.horizontal_wrapped(|ui| {
                                let shift_disp = if sig.qm_refined {
                                    format!(
                                        "{} @ {} ({})",
                                        sig.atom_label,
                                        format_value_with_se_ppm(
                                            clean_zero(sig.center_ppm, 1e-6),
                                            4,
                                            sig.shift_se_ppm,
                                        ),
                                        sig.multiplicity
                                    )
                                } else {
                                    format!(
                                        "{} @ {:.4} ppm ({})",
                                        sig.atom_label,
                                        clean_zero(sig.center_ppm, 1e-6),
                                        sig.multiplicity
                                    )
                                };
                                let shift_hover = match sig.shift_se_ppm {
                                    Some(se) if se.is_finite() && se > 0.0 => format!(
                                        "Detected 1H signal cluster; statistical SE (covariance): {} ppm",
                                        format_se_sigfigs(se)
                                    ),
                                    _ => "Detected 1H signal cluster; click to inspect or refine."
                                        .to_string(),
                                };
                                ui.label(egui::RichText::new(shift_disp).size(11.5).strong())
                                    .on_hover_text(shift_hover);

                                let (badge_txt, badge_col, badge_tip) = if !sig.qm_refined {
                                    (
                                        "[Provisional]",
                                        egui::Color32::from_rgb(148, 163, 184),
                                        "Provisional peak-picked estimate; click Refine to fit lineshape.",
                                    )
                                } else if sig.fit_model == MultipletFitModel::FirstOrder {
                                    (
                                        "[First-order]",
                                        egui::Color32::from_rgb(14, 165, 233),
                                        "Explicit first-order Pascal multiplet fit (no active molecular structure).",
                                    )
                                } else {
                                    (
                                        "[QM Refined]",
                                        egui::Color32::from_rgb(16, 185, 129),
                                        "Full quantum-mechanical spin-Hamiltonian fit from H-H topology.",
                                    )
                                };
                                ui.label(egui::RichText::new(badge_txt).size(11.0).strong().color(badge_col))
                                    .on_hover_text(badge_tip);
                            });

                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let (fwhm_txt, fwhm_tip) = if let Some(ref fit) = sig.last_qm_fit {
                                    let fse_opt = fit.param_std_errors.fwhm_se();
                                    let tip = fse_opt
                                        .filter(|se| se.is_finite() && *se > 0.0)
                                        .map(|se| {
                                            format!(
                                                "Statistical linewidth SE (covariance): {} Hz",
                                                format_se_sigfigs(se)
                                            )
                                        })
                                        .unwrap_or_else(|| "Linewidth fit parameter".to_string());
                                    (
                                        format!(
                                            "FWHM {}",
                                            format_value_with_se_hz(sig.fwhm_hz, 2, fse_opt, false)
                                        ),
                                        tip,
                                    )
                                } else {
                                    (
                                        format!("FWHM {:.2} Hz", sig.fwhm_hz),
                                        "Estimated FWHM linewidth (Hz)".to_string(),
                                    )
                                };
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(fwhm_txt).size(11.0).monospace(),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                )
                                .on_hover_text(fwhm_tip);
                                let rms_fmt = if sig.rms_residual >= 1e-4 {
                                    format!("RMS {:.4}", sig.rms_residual)
                                } else {
                                    format!("RMS {:.2e}", sig.rms_residual)
                                };
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(rms_fmt).size(11.0).monospace(),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!("R2 {:.4}", sig.r_squared))
                                            .size(11.0)
                                            .monospace(),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                                if let Some(ratio) = sig.rms_over_sigma {
                                    let r_col = if ratio > 2.0 {
                                        egui::Color32::from_rgb(217, 119, 6)
                                    } else {
                                        ui.visuals().text_color()
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!("RMS/σ {ratio:.2}"))
                                                .size(11.0)
                                                .monospace()
                                                .color(r_col),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    )
                                    .on_hover_text(
                                        "Residual RMS divided by robust MAD baseline noise sigma (~1.0 = noise floor; >2.0 suggests swap/model discrepancy).",
                                    );
                                }
                                if let Some(ref fit) = sig.last_qm_fit {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(format!(
                                                "η={:.2}",
                                                fit.lineshape.gaussian_fraction
                                            ))
                                            .size(11.0)
                                            .monospace(),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    )
                                    .on_hover_text(
                                        "Voigt Gaussian mixing fraction (0 = pure Lorentzian, 1 = pure Gaussian).",
                                    );
                                    if sig.fit_model == MultipletFitModel::Qm {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "flips={}",
                                                    fit.sign_flips_tested
                                                ))
                                                .size(11.0)
                                                .monospace(),
                                            )
                                            .wrap_mode(egui::TextWrapMode::Extend),
                                        )
                                        .on_hover_text(
                                            "Number of coupling sign-flip hypotheses tested during QM refinement.",
                                        );
                                    }
                                }
                            });

                            let j_heading = if !sig.qm_refined {
                                "Estimated |J| (provisional):"
                            } else if sig.fit_model == MultipletFitModel::FirstOrder {
                                "First-order |J| (Hz):"
                            } else {
                                "Fitted Scalar Couplings (QM):"
                            };
                            if sig.qm_refined && !state.fitted_signals_match_structure(octet) {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(
                                            "Warning: made for an earlier structure — atom links hidden until restored or 2. Predict is clicked.",
                                        )
                                        .size(11.0)
                                        .color(egui::Color32::from_rgb(217, 119, 6)),
                                    )
                                    .wrap(),
                                );
                            }
                            ui.label(egui::RichText::new(j_heading).size(11.0).weak());
                            if sig.signed_couplings_hz.is_empty() {
                                ui.label(
                                    egui::RichText::new("Singlet (no resolved J)")
                                        .size(11.0)
                                        .weak(),
                                );
                            } else {
                                let sign_tested = sig.last_qm_fit.as_ref().is_some_and(|f| {
                                    !f.coupling_sign_delta_chi2.is_empty()
                                        && !f.sign_convention_note.contains("not tested")
                                        && !f.sign_convention_note.contains("disabled")
                                });
                                let dchi2_vec = if sign_tested {
                                    sig.last_qm_fit
                                        .as_ref()
                                        .map(|f| {
                                            f.grouped_couplings()
                                                .into_iter()
                                                .map(|g| g.delta_chi2)
                                                .collect::<Vec<_>>()
                                        })
                                        .unwrap_or_default()
                                } else {
                                    Vec::new()
                                };
                                let endpoints_vec = sig
                                    .last_qm_fit
                                    .as_ref()
                                    .map(|f| f.grouped_coupling_endpoints())
                                    .unwrap_or_default();
                                let rec_row =
                                    reconcile_signal_coupling_signs(&state.fitted_signals, sig_idx);
                                for (k, &j) in sig.signed_couplings_hz.iter().enumerate() {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        let j_lbl = sig
                                            .coupling_labels
                                            .get(k)
                                            .cloned()
                                            .filter(|s| !s.is_empty())
                                            .unwrap_or_else(|| format!("J{}", k + 1));
                                        let n_eq = sig
                                            .coupling_multiplicity_n
                                            .get(k)
                                            .copied()
                                            .unwrap_or(1);
                                        let mult_hint = if n_eq > 1 {
                                            format!(" (×{n_eq})")
                                        } else {
                                            String::new()
                                        };

                                        if !sig.qm_refined {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "|J| = {:.2} Hz ({j_lbl}{mult_hint})",
                                                    j.abs()
                                                ))
                                                .size(11.5)
                                                .monospace(),
                                            );
                                        } else if sig.fit_model == MultipletFitModel::FirstOrder {
                                            let se_opt =
                                                sig.coupling_se_hz.get(k).copied().flatten();
                                            let j_txt = format!(
                                                "|J{}|{mult_hint} = {}",
                                                k + 1,
                                                format_value_with_se_hz(
                                                    j.abs(),
                                                    2,
                                                    se_opt,
                                                    false,
                                                )
                                            );
                                            let tip = match se_opt {
                                                Some(se) if se.is_finite() && se > 0.0 => format!(
                                                    "Statistical SE (covariance): {} Hz",
                                                    format_se_sigfigs(se)
                                                ),
                                                _ => "Not identifiable from fit covariance (zero or near-null JᵀJ eigendirection)."
                                                    .to_string(),
                                            };
                                            ui.label(
                                                egui::RichText::new(j_txt)
                                                    .size(11.5)
                                                    .monospace(),
                                            )
                                            .on_hover_text(tip);
                                        } else {
                                            let se_opt =
                                                sig.coupling_se_hz.get(k).copied().flatten();
                                            let rec_opt = rec_row
                                                .get(k)
                                                .and_then(|x| x.as_ref());
                                            let ep_opt = endpoints_vec
                                                .get(k)
                                                .and_then(|x| x.as_ref());
                                            let local_status = sig
                                                .coupling_sign_status
                                                .get(k)
                                                .copied()
                                                .unwrap_or(CouplingSignStatus::Undetermined);
                                            let (eff_status, eff_j) = if let Some(rec) = rec_opt {
                                                (rec.status, rec.effective_j_hz)
                                            } else {
                                                (local_status, j)
                                            };
                                            let is_signed = matches!(
                                                eff_status,
                                                CouplingSignStatus::Determined
                                                    | CouplingSignStatus::GaugeRelative
                                            );
                                            let j_pair_lbl = if let Some((a, b)) = ep_opt {
                                                format!("{a},{b}")
                                            } else {
                                                j_lbl.clone()
                                            };
                                            let j_txt = if is_signed {
                                                format!(
                                                    "J({j_pair_lbl}){mult_hint} = {}",
                                                    format_value_with_se_hz(eff_j, 2, se_opt, true)
                                                )
                                            } else {
                                                format!(
                                                    "|J| = {}",
                                                    format_value_with_se_hz(
                                                        eff_j.abs(),
                                                        2,
                                                        se_opt,
                                                        false,
                                                    )
                                                )
                                            };
                                            let tip = match se_opt {
                                                Some(se) if se.is_finite() && se > 0.0 => format!(
                                                    "Statistical SE (covariance): {} Hz",
                                                    format_se_sigfigs(se)
                                                ),
                                                _ => "Not identifiable from fit covariance (zero or near-null JᵀJ eigendirection)."
                                                    .to_string(),
                                            };
                                            ui.label(
                                                egui::RichText::new(j_txt)
                                                    .size(11.5)
                                                    .monospace(),
                                            )
                                            .on_hover_text(tip);
                                            if !is_signed {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "({j_lbl}{mult_hint})"
                                                    ))
                                                    .size(11.0)
                                                    .monospace()
                                                    .weak(),
                                                );
                                            }
                                            let fmt_dc2 = |v: f64| -> String {
                                                if v >= 1000.0 {
                                                    format!("{v:.1e}")
                                                } else {
                                                    format!("{v:.1}")
                                                }
                                            };
                                            let status_ref = sig.coupling_sign_status.get(k);
                                            let dc2_opt = dchi2_vec.get(k).copied();
                                            let (badge_txt, badge_tip) = if let Some(rec) = rec_opt
                                            {
                                                let sl = rec.status.short_label();
                                                let r_tip = match dc2_opt {
                                                    Some(dc2) => format!(
                                                        "Sign reconciled from reciprocal fit of {} (Δχ²={:.2}); local fit Δχ²={:.2} was below threshold.",
                                                        rec.source_label, rec.source_delta_chi2, dc2
                                                    ),
                                                    None => format!(
                                                        "Sign reconciled from reciprocal fit of {} (Δχ²={:.2}).",
                                                        rec.source_label, rec.source_delta_chi2
                                                    ),
                                                };
                                                (
                                                    Some(format!(
                                                        "[{sl} · {}]",
                                                        rec.source_label
                                                    )),
                                                    r_tip,
                                                )
                                            } else {
                                                match (status_ref, dc2_opt) {
                                                    (Some(st_r), Some(dc2)) => {
                                                        let sl = st_r.short_label();
                                                        let s_tip = match st_r {
                                                            CouplingSignStatus::Determined => {
                                                                "Sign determined directly by second-order asymmetry (Δχ² test)."
                                                            }
                                                            CouplingSignStatus::GaugeRelative => {
                                                                "Sign measured relative to the reference coupling; the global sign is a convention."
                                                            }
                                                            CouplingSignStatus::Undetermined => {
                                                                "Only the magnitude can be measured from this 1D spectrum."
                                                            }
                                                        };
                                                        (
                                                            Some(format!(
                                                                "[{sl}] Δχ²={}",
                                                                fmt_dc2(dc2)
                                                            )),
                                                            format!(
                                                                "{s_tip}\nΔχ²: change in weighted chi-squared when flipping this coupling's sign."
                                                            ),
                                                        )
                                                    }
                                                    (Some(st_r), None) => {
                                                        let sl = st_r.short_label();
                                                        let s_tip = match st_r {
                                                            CouplingSignStatus::Determined => {
                                                                "Sign determined directly by second-order asymmetry (Δχ² test)."
                                                            }
                                                            CouplingSignStatus::GaugeRelative => {
                                                                "Sign measured relative to the reference coupling; the global sign is a convention."
                                                            }
                                                            CouplingSignStatus::Undetermined => {
                                                                "Only the magnitude can be measured from this 1D spectrum."
                                                            }
                                                        };
                                                        if !sign_tested {
                                                            (
                                                                Some(format!("[{sl}] Δχ²=n/t")),
                                                                format!(
                                                                    "{s_tip}\nΔχ²=n/t: sign-flip test was not run for this fit."
                                                                ),
                                                            )
                                                        } else {
                                                            (Some(format!("[{sl}]")), s_tip.to_string())
                                                        }
                                                    }
                                                    (None, Some(dc2)) => (
                                                        Some(format!("Δχ²={}", fmt_dc2(dc2))),
                                                        "Change in weighted chi-squared when flipping this coupling's sign."
                                                            .to_string(),
                                                    ),
                                                    (None, None) => (None, String::new()),
                                                }
                                            };
                                            if let Some(b_txt) = badge_txt {
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(b_txt)
                                                            .size(11.0)
                                                            .monospace()
                                                            .strong(),
                                                    )
                                                    .wrap_mode(egui::TextWrapMode::Extend),
                                                )
                                                .on_hover_text(badge_tip);
                                            }
                                        }
                                    });
                                }
                                if !sig.reciprocity_warnings.is_empty() {
                                    for w in &sig.reciprocity_warnings {
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(format!(
                                                    "Reciprocity warning: {w}"
                                                ))
                                                .size(11.0)
                                                .color(egui::Color32::from_rgb(217, 119, 6)),
                                            )
                                            .wrap(),
                                        );
                                    }
                                }
                                if !sig.sign_convention_note.trim().is_empty()
                                    && sig.qm_refined
                                    && sig.fit_model == MultipletFitModel::Qm
                                {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&sig.sign_convention_note)
                                                .size(11.0)
                                                .weak(),
                                        )
                                        .wrap(),
                                    );
                                }
                            }
                        }
                    } else {
                        ui.label(egui::RichText::new("Signal Detail").size(12.0).strong());
                        ui.label(
                            egui::RichText::new("Select any 1D signal, peak, or atom to inspect.")
                                .size(11.5)
                                .weak(),
                        );
                    }
                });
            }
        });
}

fn refresh_predicted_overlay_if_enabled(state: &mut Stack1dState, octet: &mut ChemDrawPanel) {
    // M1: never turn Predicted overlay back on when the user switched it off.
    if !state.show_predicted_overlay {
        return;
    }
    let is_c13 = state.active_trace_is_13c();
    let proton_mhz = match (is_c13, state.active_measured_obs_mhz()) {
        (true, Some(c_mhz)) if c_mhz > 0.0 => c_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO,
        (false, Some(h_mhz)) if h_mhz > 0.0 => h_mhz,
        _ => octet.spectrometer_mhz.max(60.0),
    };
    let solv = octet.prediction_solvent_opt().map(str::to_string);
    match octet.predict_1d_from_current_scene_with_solvent(is_c13, proton_mhz, solv.as_deref()) {
        Ok((spec, lbl)) => state.set_predicted_overlay(spec, lbl),
        Err(_) => {
            state.predicted_overlay_spectrum = None;
            state.show_predicted_overlay = false;
        }
    }
}

/// Render the Unified 3-Zone Small-Molecule QM Workbench (`Spec 24 T30.3 + T30.6 + R3`):
/// - Top 4-Step Strip: `1. Draw → 2. Predict → 3. Fit → 4. Export`
/// - Grouped Toolbar (`View | Select | Export | More`) + Lasso Chip + Export Toast
/// - Zone 1 (Left Upper): Main 1D Canvas (`Measured`, `Fitted`, `Residual`, `Predicted` + Region Lasso)
/// - Zone 2 (Right): Interactive 2D Structure, 2D HSQC cross-peaks, Diagnostics, Signal Detail
/// - Zone 3 (Left Lower): Resizable, collapsible remembered 6-tab Drawer
pub fn render_small_molecule_3zone_workbench(
    ui: &mut egui::Ui,
    state: &mut Stack1dState,
    octet: &mut ChemDrawPanel,
) {
    state.small_mol_3zone_mode = true;
    if !matches!(
        state.selected_inspector_tab,
        InspectorTab1d::Signals
            | InspectorTab1d::Peaks
            | InspectorTab1d::Integrals
            | InspectorTab1d::Assignments
            | InspectorTab1d::Residuals
            | InspectorTab1d::Simulation
    ) {
        state.selected_inspector_tab = InspectorTab1d::Signals;
    }
    // Refresh non-signal metadata (proton count, EvidenceGraph, HSQC peaks) while preserving
    // another 1H trace's QM-refined fitted_signals during passive Workbench sync (B1 / S1).
    state.sync_from_octet_workbench_preserving_foreign_refined(octet, &[]);
    let wb_anchor = ui.available_rect_before_wrap();
    let paper_white = resolve_paper_white(state, ui.ctx());
    let now_s = ui.input(|i| i.time);

    // U15: Unified Cmd/Ctrl+Z & Cmd/Ctrl+Shift+Z / Cmd+Y Undo/Redo inside 3-Zone Workbench
    let mut trigger_undo = false;
    let mut trigger_redo = false;
    if !ui.ctx().egui_wants_keyboard_input() {
        let (do_undo, do_redo) = ui.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let z = i.key_pressed(egui::Key::Z);
            let y = i.key_pressed(egui::Key::Y);
            (
                cmd && !i.modifiers.shift && !i.modifiers.alt && z,
                !i.modifiers.alt
                    && ((cmd && i.modifiers.shift && z) || (cmd && !i.modifiers.shift && y)),
            )
        });
        trigger_undo |= do_undo;
        trigger_redo |= do_redo;
    }

    // U7: load remembered drawer state from egui memory if persisted previously
    let mem_open_id = ui.make_persistent_id("sm_workbench_drawer_open");
    let mem_h_id = ui.make_persistent_id("sm_workbench_drawer_h");
    ui.ctx().data(|d| {
        if let Some(open) = d.get_temp::<bool>(mem_open_id) {
            state.bottom_drawer_open = open;
        }
        if let Some(h) = d.get_temp::<f32>(mem_h_id) {
            state.bottom_drawer_height = h.clamp(110.0, 460.0);
        }
    });

    // Clear expired export toast automatically
    if let Some((_, _, exp_t)) = state.export_toast {
        if now_s > exp_t && exp_t > 0.0 {
            state.export_toast = None;
        }
    }

    // U1 / U14: Visible interactive 4-step workflow strip: Draw → Predict → Fit → Export
    let has_struct = !octet.scene.atoms.is_empty();
    let has_refined = state.fitted_signals.iter().any(|s| s.qm_refined);
    let has_exported =
        state.last_exported_dossier_html.is_some() || state.last_exported_dossier_pdf_bytes > 0;
    let active_step: usize = if !has_struct {
        0
    } else if !has_refined && state.fitted_signals.is_empty() {
        1
    } else if has_exported {
        3
    } else if has_refined {
        2
    } else {
        1
    };

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let accent_fill = if paper_white {
            egui::Color32::from_rgb(2, 112, 179)
        } else {
            egui::Color32::from_rgb(2, 132, 199)
        };
        let done_col = if paper_white {
            egui::Color32::from_rgb(4, 120, 87)
        } else {
            egui::Color32::from_rgb(110, 231, 183)
        };
        let done_fill = if paper_white {
            egui::Color32::from_rgb(236, 253, 245)
        } else {
            egui::Color32::from_rgb(6, 78, 59)
        };
        let idle_fill = if paper_white {
            egui::Color32::from_rgb(241, 245, 249)
        } else {
            egui::Color32::from_rgb(30, 41, 59)
        };
        let step_items = [
            (
                0,
                "1. Draw",
                "Switch to 2D Sketcher to draw or paste a molecule",
            ),
            (
                1,
                "2. Predict",
                "Refresh live 1H / 13C / HSQC predictions from structure",
            ),
            (
                2,
                "3. Fit",
                "Open Signals drawer and select a 1H multiplet to refine",
            ),
            (
                3,
                "4. Export",
                "Export interactive HTML/PDF assignment dossier",
            ),
        ];
        for (idx, lbl, tip) in step_items {
            let is_cur = active_step == idx;
            let is_done = idx < active_step
                || (idx == 0 && has_struct)
                || (idx == 2 && has_refined)
                || (idx == 3 && has_exported);
            let (pill_fill, pill_stroke, txt_col) = if is_cur {
                (
                    accent_fill,
                    egui::Stroke::new(1.0, accent_fill),
                    egui::Color32::WHITE,
                )
            } else if is_done {
                (done_fill, egui::Stroke::new(1.0, done_col), done_col)
            } else {
                (
                    idle_fill,
                    egui::Stroke::new(1.0, ui.visuals().widgets.inactive.bg_stroke.color),
                    ui.visuals().text_color(),
                )
            };
            let btn =
                egui::Button::new(egui::RichText::new(lbl).size(11.5).strong().color(txt_col))
                    .fill(pill_fill)
                    .stroke(pill_stroke)
                    .corner_radius(4.0);
            if ui.add(btn).on_hover_text(tip).clicked() {
                match idx {
                    0 => {
                        state.pending_switch_to_sketcher = true;
                        octet.show_unified_workbench = false;
                        state.small_mol_3zone_mode = false;
                        ui.ctx().request_repaint();
                    }
                    1 => {
                        if octet.is_prediction_stale()
                            || (octet.cached_1h.is_empty() && octet.cached_13c.is_empty())
                        {
                            octet.recompute_live_analytics();
                        }
                        let active_id = state.active_trace_id();
                        if state.fitted_signals.is_empty()
                            || state.last_synced_octet_revision != octet.prediction_revision
                            || state.fitted_signals_trace_id.as_deref() != active_id
                        {
                            state.sync_from_octet_workbench(octet, &[]);
                        }
                        let is_c13 = state.active_trace_is_13c();
                        let proton_mhz = match (is_c13, state.active_measured_obs_mhz()) {
                            (true, Some(c_mhz)) if c_mhz > 0.0 => {
                                c_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO
                            }
                            (false, Some(h_mhz)) if h_mhz > 0.0 => h_mhz,
                            _ => octet.spectrometer_mhz.max(60.0),
                        };
                        let solv = octet.prediction_solvent_opt().map(str::to_string);
                        state.pending_model_load_request = true;
                        if let Ok((spec, lbl)) = octet.predict_1d_from_current_scene_with_solvent(
                            is_c13,
                            proton_mhz,
                            solv.as_deref(),
                        ) {
                            state.last_predicted_overlay_params =
                                Some((String::new(), is_c13, proton_mhz, solv));
                            state.set_predicted_overlay(spec, lbl);
                        }
                        state.show_predicted_overlay = true;
                    }
                    2 => {
                        state.bottom_drawer_open = true;
                        ui.ctx().data_mut(|d| d.insert_temp(mem_open_id, true));
                        state.selected_inspector_tab = InspectorTab1d::Signals;
                        if let Some(si) = state
                            .selected_signal_idx
                            .or_else(|| (!state.fitted_signals.is_empty()).then_some(0))
                        {
                            state.select_signal_and_cross_highlight(si, octet);
                        }
                    }
                    3 => {
                        state.pending_export_dossier_html = true;
                    }
                    _ => {}
                }
            }
            if idx < 3 {
                ui.label(egui::RichText::new("→").size(11.5).weak());
            }
        }
    });

    // U3 / U4r: Grouped toolbar: View | Select | Export | More (+ inline Lasso chip)
    let mut clear_lasso = false;
    let mut refine_lasso = false;
    ui.horizontal_wrapped(|ui| {
        ui.set_min_height(24.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        let preferred_1h = state.preferred_1h_trace_idx();
        let first_13c = state
            .traces
            .iter()
            .position(|t| crate::workbook::trace_1d_nucleus(t) == "13C");
        if let (Some(idx_1h), Some(idx_13c)) = (preferred_1h, first_13c) {
            let cur_is_13c = state.active_trace_is_13c();
            if ui
                .selectable_label(!cur_is_13c, egui::RichText::new("1H").size(12.0).strong())
                .on_hover_text("Switch Workbench to the 1H trace")
                .clicked()
                && cur_is_13c
            {
                state.activate_trace_page(idx_1h);
                state.small_mol_3zone_mode = true;
                state.fit_full_ppm_bounds();
                octet.nmr_tab = crate::chem_canvas::NmrViewTab::Proton1H;
            }
            if ui
                .selectable_label(cur_is_13c, egui::RichText::new("13C").size(12.0).strong())
                .on_hover_text("Switch Workbench to the 13C trace")
                .clicked()
                && !cur_is_13c
            {
                state.activate_trace_page(idx_13c);
                state.small_mol_3zone_mode = true;
                state.fit_full_ppm_bounds();
                octet.nmr_tab = crate::chem_canvas::NmrViewTab::Carbon13C;
            }
            ui.separator();
        }
        let active_is_13c = state.active_trace_is_13c();
        let active_is_pred = state.active_trace_is_predicted();
        let primary_lbl = if active_is_pred {
            if active_is_13c {
                "Predicted 13C"
            } else {
                "Predicted"
            }
        } else {
            "Measured"
        };
        ui.label(egui::RichText::new("View").size(11.5).weak());
        ui.checkbox(
            &mut state.show_measured_trace,
            egui::RichText::new(primary_lbl).size(12.0),
        );
        let fit_matches_active =
            !state.fitted_trace_ppm.is_empty() && state.fitted_curves_match_active_trace();
        let pred_matches_active = state.predicted_overlay_matches_active_nucleus();
        if !active_is_13c || fit_matches_active {
            ui.checkbox(
                &mut state.show_fitted_trace,
                egui::RichText::new("Fitted").size(12.0),
            );
            ui.checkbox(
                &mut state.show_residual_trace,
                egui::RichText::new("Residual").size(12.0),
            );
        }
        if !active_is_13c || pred_matches_active {
            let mut show_pred_active = state.show_predicted_overlay && pred_matches_active;
            if ui
                .checkbox(
                    &mut show_pred_active,
                    egui::RichText::new("Predicted").size(12.0),
                )
                .on_hover_text("Toggle simulated spectrum predicted from the active 2D structure")
                .changed()
            {
                if show_pred_active {
                    if !pred_matches_active {
                        let proton_mhz = match (active_is_13c, state.active_measured_obs_mhz()) {
                            (true, Some(c_mhz)) if c_mhz > 0.0 => {
                                c_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO
                            }
                            (false, Some(h_mhz)) if h_mhz > 0.0 => h_mhz,
                            _ => octet.spectrometer_mhz.max(60.0),
                        };
                        let solv = octet.prediction_solvent_opt().map(str::to_string);
                        state.pending_model_load_request = true;
                        if let Ok((spec, lbl)) = octet.predict_1d_from_current_scene_with_solvent(
                            active_is_13c,
                            proton_mhz,
                            solv.as_deref(),
                        ) {
                            state.last_predicted_overlay_params =
                                Some((String::new(), active_is_13c, proton_mhz, solv));
                            state.set_predicted_overlay(spec, lbl);
                        }
                    } else {
                        state.pending_model_load_request = true;
                        state.show_predicted_overlay = true;
                    }
                } else {
                    state.show_predicted_overlay = false;
                }
            }
        }

        ui.separator();
        ui.label(egui::RichText::new("Select").size(11.5).weak());
        let lasso_active = state.tool_mode == ToolMode1d::RegionLasso;
        if ui
            .selectable_label(lasso_active, egui::RichText::new("Lasso [L]").size(12.0))
            .on_hover_text("Drag horizontally on the 1D spectrum or box on HSQC to select a region")
            .clicked()
        {
            state.select_tool_mode(if lasso_active {
                ToolMode1d::Zoom
            } else {
                ToolMode1d::RegionLasso
            });
        }

        ui.separator();
        let can_undo =
            state.host_can_undo || !state.pending_undo.is_empty() || octet.undo_len() > 0;
        let can_redo =
            state.host_can_redo || !state.standalone_redo.is_empty() || octet.redo_len() > 0;
        if ui
            .add_enabled(
                can_undo,
                egui::Button::new(egui::RichText::new("Undo").size(12.0)),
            )
            .on_hover_text("Undo last edit (Cmd/Ctrl+Z)")
            .clicked()
        {
            trigger_undo = true;
        }
        if ui
            .add_enabled(
                can_redo,
                egui::Button::new(egui::RichText::new("Redo").size(12.0)),
            )
            .on_hover_text("Redo last undone edit (Cmd/Ctrl+Shift+Z)")
            .clicked()
        {
            trigger_redo = true;
        }

        ui.separator();
        ui.menu_button(egui::RichText::new("Export").size(12.0), |ui| {
            if ui
                .button(egui::RichText::new("Dossier HTML").size(11.5))
                .on_hover_text(
                    "Export self-contained zero-CDN interactive HTML5/SVG assignment dossier",
                )
                .clicked()
            {
                state.pending_export_dossier_html = true;
                ui.close();
            }
            if ui
                .button(egui::RichText::new("Dossier PDF").size(11.5))
                .on_hover_text("Export multi-page publication vector %PDF-1.4 assignment dossier")
                .clicked()
            {
                state.pending_export_dossier_pdf = true;
                ui.close();
            }
            ui.separator();
            if ui
                .button(egui::RichText::new("1D SVG (Clipboard)").size(11.5))
                .clicked()
            {
                let svg = state.export_current_svg(1200, 640);
                ui.ctx().copy_text(svg);
                state.export_toast =
                    Some(("Copied 1D SVG to clipboard".to_string(), false, now_s + 4.0));
                ui.close();
            }
            if ui
                .button(egui::RichText::new("Copy ACS String").size(11.5))
                .clicked()
            {
                let acs = state.build_acs_journal_string();
                ui.ctx().copy_text(acs);
                state.export_toast = Some((
                    "Copied ACS NMR report string to clipboard".to_string(),
                    false,
                    now_s + 4.0,
                ));
                ui.close();
            }
        });

        ui.menu_button(egui::RichText::new("More").size(12.0), |ui| {
            ui.set_min_width(210.0);
            let cur_solv = octet
                .prediction_solvent_opt()
                .unwrap_or("Unreported")
                .to_string();
            ui.label(
                egui::RichText::new(format!("Solvent ({cur_solv}):"))
                    .size(11.5)
                    .strong(),
            );
            ui.horizontal_wrapped(|ui| {
                for val in ["CDCl3", "DMSO-d6", "D2O", "CD3OD", "Acetone-d6", "C6D6"] {
                    if ui
                        .selectable_label(cur_solv == val, egui::RichText::new(val).size(11.0))
                        .clicked()
                    {
                        octet.set_prediction_solvent_debounced(val, now_s);
                        ui.close();
                    }
                }
            });
            ui.separator();
            if ui
                .add_enabled(
                    state.active_region_selection.is_some(),
                    egui::Button::new(egui::RichText::new("Copy Selection Context").size(11.5)),
                )
                .on_hover_text("Copy active 1D/2D region lasso markdown summary to clipboard")
                .clicked()
            {
                if let Some(md) = state.copy_selection_context_markdown() {
                    ui.ctx().copy_text(md);
                }
                ui.close();
            }
            if ui
                .selectable_label(
                    octet.show_hotkey_legend,
                    egui::RichText::new("Hotkeys (F1 / ?)").size(11.5),
                )
                .clicked()
            {
                octet.show_hotkey_legend = !octet.show_hotkey_legend;
                ui.close();
            }
            ui.separator();
            if ui
                .button(egui::RichText::new("Load Ethyl 2-acetoxybenzoate Demo").size(11.5))
                .clicked()
            {
                octet.load_ethyl_2_acetoxybenzoate_demo();
                let (tr, rois) = crate::workbook::build_showcase_small_molecule_1h_trace();
                state.traces = vec![tr];
                state.roi_regions = rois;
                state.ref_trace_idx = 0;
                state.target_total_protons = 12.0;
                state.fit_full_ppm_bounds();
                state.refresh_active_trace_peaks_and_multiplets();
                state.analyze_active_trace_multiplets();
                let mhz = state
                    .active_measured_obs_mhz()
                    .unwrap_or_else(|| octet.spectrometer_mhz.max(60.0));
                let solv = octet.prediction_solvent_opt().map(str::to_string);
                state.pending_model_load_request = true;
                if let Ok((spec, lbl)) =
                    octet.predict_1d_from_current_scene_with_solvent(false, mhz, solv.as_deref())
                {
                    state.last_predicted_overlay_params = Some((String::new(), false, mhz, solv));
                    state.set_predicted_overlay(spec, lbl);
                }
                state.last_synced_octet_revision = 0;
                ui.close();
            }
        });

        // U4r: Inline Lasso summary chip on grouped toolbar row (zero vertical shift)
        if let Some(sel) = state.active_region_selection.clone() {
            ui.separator();
            let sig_tag = sel
                .fitted_multiplets
                .first()
                .map(|m| m.label.clone())
                .unwrap_or_else(|| format!("{} mults", sel.fitted_multiplets.len()));
            let n_pks = sel.nearby_peaks.len();
            let chip_txt = format!(
                "{:.2}–{:.2} ppm · {n_pks}p · {sig_tag}",
                sel.lo_ppm, sel.hi_ppm
            );
            let is_dark = ui.visuals().dark_mode;
            let (frame_col, txt_col) = if is_dark {
                (
                    egui::Color32::from_rgb(12, 74, 110),
                    egui::Color32::from_rgb(224, 242, 254),
                )
            } else {
                (
                    egui::Color32::from_rgb(224, 242, 254),
                    egui::Color32::from_rgb(12, 74, 110),
                )
            };
            egui::Frame::new()
                .fill(frame_col)
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(6, 0))
                .stroke(egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgb(14, 165, 233),
                ))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            egui::RichText::new(chip_txt)
                                .size(11.0)
                                .strong()
                                .color(txt_col),
                        );
                        if let Some(first_sig_ppm) =
                            sel.fitted_multiplets.first().map(|m| m.center_ppm)
                        {
                            let disabled_tip = refine_disabled_reason(state);
                            if ui
                                .add_enabled(
                                    disabled_tip.is_none(),
                                    egui::Button::new("Refine").small(),
                                )
                                .on_disabled_hover_text(disabled_tip.as_deref().unwrap_or(""))
                                .clicked()
                            {
                                if let Some(s_i) = state
                                    .fitted_signals
                                    .iter()
                                    .position(|s| (s.center_ppm - first_sig_ppm).abs() <= 0.15)
                                {
                                    state.selected_signal_idx = Some(s_i);
                                    refine_lasso = true;
                                }
                            }
                        }
                        if ui
                            .small_button("×")
                            .on_hover_text("Clear lasso selection")
                            .clicked()
                        {
                            clear_lasso = true;
                        }
                    });
                });
        }
    });
    if refine_lasso {
        if let Some(si) = state.selected_signal_idx {
            let _ = state.refine_signal_with_qm(si);
        }
    }
    if clear_lasso {
        state.clear_region_selection();
    }
    if trigger_undo {
        if state.host_manages_undo {
            state.pending_edit_undo = true;
        } else if let Some(snap) = state.pending_undo.pop() {
            if let Some(redo_snap) = state.restore_undo_snapshot(snap) {
                state.standalone_redo.push(redo_snap);
                state.status_message = "Undo: restored previous 1D state.".to_string();
            }
        } else if octet.undo_len() > 0 {
            octet.undo();
            state.last_synced_octet_revision = 0;
            state.sync_from_octet_workbench_preserving_foreign_refined(octet, &[]);
        }
    } else if trigger_redo {
        if state.host_manages_undo {
            state.pending_edit_redo = true;
        } else if let Some(redo_snap) = state.standalone_redo.pop() {
            if let Some(undo_snap) = state.restore_undo_snapshot(redo_snap) {
                state.pending_undo.push(undo_snap);
                state.status_message = "Redo: re-applied 1D state.".to_string();
            }
        } else if octet.redo_len() > 0 {
            octet.redo();
            state.last_synced_octet_revision = 0;
            state.sync_from_octet_workbench_preserving_foreign_refined(octet, &[]);
        }
    }

    // U4r: Floating top-right toast overlay (zero vertical layout shift)
    if let Some((toast_msg, is_err, _)) = state.export_toast.clone() {
        let mut dismiss = false;
        let is_dark = ui.visuals().dark_mode;
        let (fill, txt_col) = if is_err {
            (
                egui::Color32::from_rgb(127, 29, 29),
                egui::Color32::from_rgb(254, 226, 226),
            )
        } else if is_dark {
            (
                egui::Color32::from_rgb(6, 78, 59),
                egui::Color32::from_rgb(209, 250, 229),
            )
        } else {
            (
                egui::Color32::from_rgb(209, 250, 229),
                egui::Color32::from_rgb(6, 78, 59),
            )
        };
        let stroke_col = if is_err {
            egui::Color32::from_rgb(239, 68, 68)
        } else {
            egui::Color32::from_rgb(16, 185, 129)
        };
        let toast_w = (wb_anchor.width() - 24.0).clamp(220.0, 600.0);
        egui::Area::new(egui::Id::unique("sm_workbench_export_toast_overlay"))
            .order(egui::Order::Foreground)
            .pivot(egui::Align2::RIGHT_TOP)
            .fixed_pos(egui::pos2(wb_anchor.right() - 8.0, wb_anchor.top() + 2.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::new()
                    .fill(fill)
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .stroke(egui::Stroke::new(1.0, stroke_col))
                    .show(ui, |ui| {
                        ui.set_max_width(toast_w);
                        ui.horizontal(|ui| {
                            let label_max_w = (toast_w - 28.0).max(150.0);
                            ui.vertical(|ui| {
                                ui.set_max_width(label_max_w);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&toast_msg)
                                            .size(11.5)
                                            .strong()
                                            .color(txt_col),
                                    )
                                    .wrap(),
                                )
                                .on_hover_text(&toast_msg);
                            });
                            if ui.small_button("×").clicked() {
                                dismiss = true;
                            }
                        });
                    });
            });
        if dismiss {
            state.export_toast = None;
        }
    }
    ui.separator();

    let avail = ui.available_size();
    let eff_drawer_h = if state.bottom_drawer_open {
        let max_dh = (avail.y - 260.0).clamp(110.0, 420.0);
        state.bottom_drawer_height.clamp(110.0, max_dh)
    } else {
        0.0
    };
    let target_canvas_h = if state.bottom_drawer_open {
        (avail.y - eff_drawer_h - 60.0).clamp(210.0, 1200.0)
    } else {
        (avail.y - 36.0).clamp(210.0, 1200.0)
    };
    let right_w = if state.show_right_small_mol_inspector {
        (avail.x * 0.34).clamp(285.0, 410.0)
    } else {
        0.0
    };
    let left_w = (avail.x - right_w - 8.0).max(320.0);

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(left_w, avail.y.max(320.0)),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                let col_bottom = ui.max_rect().bottom();
                let saved_drawer = state.show_1d_analysis_drawer;
                state.show_1d_analysis_drawer = true;
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    egui::ScrollArea::vertical()
                        .id_salt("sm_left_rail_scroll")
                        .max_height(target_canvas_h)
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            render_left_vnmrj_rail_1d(ui, state, paper_white);
                        });
                    paint_interactive_1d_canvas(ui, state, paper_white);
                });
                state.show_1d_analysis_drawer = saved_drawer;

                // U7: Resizable splitter bar between spectrum canvas and Zone 3 drawer
                if state.bottom_drawer_open {
                    let (split_r, split_resp) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width().max(120.0), 6.0),
                        egui::Sense::drag(),
                    );
                    let bar_col = if split_resp.hovered() || split_resp.dragged() {
                        egui::Color32::from_rgb(14, 165, 233)
                    } else if paper_white {
                        egui::Color32::from_rgb(203, 213, 225)
                    } else {
                        egui::Color32::from_rgb(51, 65, 85)
                    };
                    ui.painter().line_segment(
                        [
                            egui::pos2(split_r.left(), split_r.center().y),
                            egui::pos2(split_r.right(), split_r.center().y),
                        ],
                        egui::Stroke::new(2.0, bar_col),
                    );
                    if split_resp.hovered() || split_resp.dragged() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
                    }
                    if split_resp.dragged() {
                        state.bottom_drawer_height = (state.bottom_drawer_height
                            - split_resp.drag_delta().y)
                            .clamp(110.0, (avail.y * 0.56).max(160.0));
                        ui.ctx().data_mut(|d| {
                            d.insert_temp(mem_h_id, state.bottom_drawer_height);
                        });
                    }
                }

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    let toggle_lbl = if state.bottom_drawer_open {
                        "▾ Drawer"
                    } else {
                        "▴ Drawer"
                    };
                    if ui
                        .button(egui::RichText::new(toggle_lbl).size(11.0))
                        .on_hover_text("Collapse or expand the bottom inspection drawer")
                        .clicked()
                    {
                        state.bottom_drawer_open = !state.bottom_drawer_open;
                        ui.ctx().data_mut(|d| {
                            d.insert_temp(mem_open_id, state.bottom_drawer_open);
                        });
                    }
                    let sg_lbl = format!("Signals ({})", state.fitted_signals.len());
                    let pk_lbl = format!("Peaks ({})", state.picked_peaks.len());
                    let in_lbl = format!("Integrals ({})", state.roi_regions.len());
                    let rs_lbl = format!("Residuals ({})", state.residual_windows.len());
                    for tab in InspectorTab1d::SMALL_MOL_TABS {
                        let lbl = match tab {
                            InspectorTab1d::Signals => sg_lbl.as_str(),
                            InspectorTab1d::Peaks => pk_lbl.as_str(),
                            InspectorTab1d::Integrals => in_lbl.as_str(),
                            InspectorTab1d::Residuals => rs_lbl.as_str(),
                            other => other.label(),
                        };
                        if draw_folder_tab_themed(
                            ui,
                            lbl,
                            state.selected_inspector_tab == tab,
                            paper_white,
                        )
                        .clicked()
                        {
                            state.selected_inspector_tab = tab;
                            if !state.bottom_drawer_open {
                                state.bottom_drawer_open = true;
                                ui.ctx().data_mut(|d| d.insert_temp(mem_open_id, true));
                            }
                        }
                    }
                });
                if state.bottom_drawer_open {
                    let remaining_h = (col_bottom - ui.cursor().top() - 14.0).max(72.0);
                    let frame_h = eff_drawer_h.min(remaining_h);
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_height(frame_h);
                        ui.set_max_height(frame_h);
                        match state.selected_inspector_tab {
                            InspectorTab1d::Signals => {
                                render_signals_inspector_tab(ui, state, Some(octet));
                            }
                            InspectorTab1d::Peaks => render_peaks_inspector_tab(ui, state),
                            InspectorTab1d::Integrals => render_integrals_inspector_tab(ui, state),
                            InspectorTab1d::Assignments => {
                                render_assignments_inspector_tab(ui, state, Some(octet));
                            }
                            InspectorTab1d::Residuals => render_residuals_inspector_tab(ui, state),
                            InspectorTab1d::Simulation => {
                                render_simulation_inspector_tab(ui, state, Some(octet));
                            }
                            InspectorTab1d::Multiplets => {
                                render_multiplets_inspector_tab(ui, state)
                            }
                            InspectorTab1d::PhaseBaseline => {
                                render_phase_baseline_inspector_tab(ui, state);
                            }
                            InspectorTab1d::MultiTraceStack => {
                                render_multitrace_stack_inspector_tab(ui, state);
                            }
                        }
                    });
                }
            },
        );

        if state.show_right_small_mol_inspector {
            ui.separator();
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, avail.y.max(320.0)),
                egui::Layout::top_down(egui::Align::LEFT),
                |ui| {
                    draw_small_molecule_zone2_inspector(ui, state, octet, paper_white);
                },
            );
        }
    });
}

fn draw_dashed_polyline(
    painter: &egui::Painter,
    pts: &[egui::Pos2],
    stroke: egui::Stroke,
    dash_px: f32,
    gap_px: f32,
) {
    if pts.len() < 2 || dash_px <= 0.0 || gap_px <= 0.0 {
        return;
    }
    let period = dash_px + gap_px;
    let mut dist = 0.0_f32;
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        let delta = b - a;
        let seg_len = delta.length();
        if seg_len <= 1e-4 {
            continue;
        }
        let dir = delta / seg_len;
        let mut t = 0.0_f32;
        while t < seg_len {
            let phase = (dist + t).rem_euclid(period);
            let rem = seg_len - t;
            if phase < dash_px {
                let step = (dash_px - phase).min(rem);
                if step > 0.25 {
                    painter.line_segment([a + dir * t, a + dir * (t + step)], stroke);
                }
                t += step;
            } else {
                let skip = (period - phase).min(rem);
                t += skip;
            }
        }
        dist += seg_len;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_integral_s_curve_with_rects(
    ref_tr: &Trace1d,
    r_lo: f64,
    r_hi: f64,
    x0: f32,
    x1: f32,
    plot_rect: egui::Rect,
    lo: f64,
    hi: f64,
    y_base: f32,
    int_h_frac: f32,
    int_h_max: f32,
    max_steps: usize,
) -> (Vec<egui::Pos2>, Vec<egui::Rect>) {
    let span = (hi - lo).max(1e-6);
    let to_x =
        |ppm: f64| -> f32 { plot_rect.left() + (((hi - ppm) / span) as f32) * plot_rect.width() };
    let steps = ((x1 - x0).ceil() as usize).clamp(8, max_steps);
    let mut cum_pts = Vec::with_capacity(steps + 1);
    let mut running = 0.0_f64;
    let dp = (r_hi - r_lo) / (steps as f64);
    let mut prev_val = ref_tr.sample_at_ppm(r_hi);
    cum_pts.push((r_hi, 0.0_f64));
    for s in 1..=steps {
        let cur_p = r_hi - (s as f64) * dp;
        let cur_val = ref_tr.sample_at_ppm(cur_p);
        running += 0.5 * (prev_val + cur_val) * dp;
        prev_val = cur_val;
        cum_pts.push((cur_p, running));
    }
    let max_cum = cum_pts
        .iter()
        .fold(0.0_f64, |acc, &(_, c)| acc.max(c.abs()))
        .max(1e-18);
    let base_int_y = (y_base - plot_rect.height() * 0.14).max(plot_rect.top() + 55.0);
    let int_h = (plot_rect.height() * int_h_frac).min(int_h_max);
    let curve_pos: Vec<egui::Pos2> = cum_pts
        .into_iter()
        .map(|(p, c)| egui::pos2(to_x(p), base_int_y - ((c / max_cum) as f32) * int_h))
        .collect();
    // Chunk curve polyline into tight AABBs (~6-8 segments per bucket) so S-curve ramp
    // and plateau accurately block labels without swallowing unused whitespace.
    let mut rects = Vec::new();
    let chunk = (curve_pos.len() / 12).max(2);
    let mut idx = 0usize;
    while idx + 1 < curve_pos.len() {
        let end = (idx + chunk).min(curve_pos.len() - 1);
        let mut r = egui::Rect::from_two_pos(curve_pos[idx], curve_pos[idx]);
        for &pt in &curve_pos[idx..=end] {
            r.extend_with(pt);
        }
        rects.push(r.expand2(egui::vec2(1.5, 3.0)));
        idx = end;
    }
    (curve_pos, rects)
}

fn compute_lasso_caption_layout(
    painter: &egui::Painter,
    state: &Stack1dState,
    plot_rect: egui::Rect,
    lo: f64,
    hi: f64,
) -> Option<(egui::Pos2, String, egui::Color32, egui::Rect)> {
    let sel = state.active_region_selection.as_ref()?;
    if sel.hi_ppm < lo || sel.lo_ppm > hi {
        return None;
    }
    let span = (hi - lo).max(1e-6);
    let to_x =
        |ppm: f64| -> f32 { plot_rect.left() + (((hi - ppm) / span) as f32) * plot_rect.width() };
    let sx0 = to_x(sel.hi_ppm).clamp(plot_rect.left(), plot_rect.right());
    let sx1 = to_x(sel.lo_ppm).clamp(plot_rect.left(), plot_rect.right());
    if (sx1 - sx0) < 2.0 {
        return None;
    }
    let lasso_col = egui::Color32::from_rgb(14, 165, 233);
    let txt = format!("Lasso {:.2}..{:.2}", sel.lo_ppm, sel.hi_ppm);
    let cap_sz = painter
        .layout_no_wrap(
            txt.clone(),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            lasso_col,
        )
        .size();
    let cap_x = (sx0 + 4.0).clamp(
        plot_rect.left() + 4.0,
        (plot_rect.right() - cap_sz.x - 4.0).max(plot_rect.left() + 4.0),
    );
    let cap_pos = egui::pos2(cap_x, plot_rect.top() + 4.0);
    let cap_rect = egui::Rect::from_min_size(cap_pos, cap_sz).expand(6.0);
    Some((cap_pos, txt, lasso_col, cap_rect))
}

fn paint_interactive_1d_canvas(ui: &mut egui::Ui, state: &mut Stack1dState, paper_white: bool) {
    state.last_label_rects.clear();
    state.last_integral_label_rects.clear();
    state.last_spectrum_ink_rects.clear();
    state.last_predicted_mirror_rects.clear();
    state.last_integral_curve_rects.clear();
    state.last_lasso_caption_rect = None;
    let theme = CanvasTheme1d::new(paper_white);
    let avail_w = ui.available_width().max(280.0);
    let canvas_h = if state.small_mol_3zone_mode {
        let drawer_reserve = if state.bottom_drawer_open {
            let max_dh = (ui.available_height() - 260.0).clamp(110.0, 420.0);
            state.bottom_drawer_height.clamp(110.0, max_dh) + 60.0
        } else {
            36.0
        };
        (ui.available_height() - drawer_reserve).clamp(210.0, 1200.0)
    } else if state.show_1d_analysis_drawer {
        (ui.available_height() * 0.64).clamp(360.0, 720.0)
    } else {
        (ui.available_height() - 4.0).clamp(360.0, 1600.0)
    };
    let (canvas_rect, resp) =
        ui.allocate_exact_size(egui::vec2(avail_w, canvas_h), egui::Sense::click_and_drag());

    let pad_l = 12.0_f32;
    let pad_r = 12.0_f32;
    let pad_t = 10.0_f32;
    let ruler_h = 24.0_f32;
    let minimap_h = 34.0_f32;
    let bottom_reserve = ruler_h + minimap_h + 10.0;

    let plot_rect = egui::Rect::from_min_max(
        egui::pos2(canvas_rect.left() + pad_l, canvas_rect.top() + pad_t),
        egui::pos2(
            (canvas_rect.right() - pad_r).max(canvas_rect.left() + pad_l + 40.0),
            (canvas_rect.bottom() - bottom_reserve).max(canvas_rect.top() + pad_t + 80.0),
        ),
    );
    state.last_plot_rect = Some(plot_rect);
    let minimap_rect = egui::Rect::from_min_max(
        egui::pos2(plot_rect.left(), canvas_rect.bottom() - minimap_h - 4.0),
        egui::pos2(plot_rect.right(), canvas_rect.bottom() - 4.0),
    );

    if state.traces.is_empty() {
        let painter = ui.painter_at(canvas_rect);
        painter.rect_filled(canvas_rect, 4.0, theme.outer_bg);
        painter.rect_filled(plot_rect, 3.0, theme.plot_bg);
        painter.rect_stroke(
            plot_rect,
            3.0,
            egui::Stroke::new(1.0, theme.plot_border),
            egui::StrokeKind::Inside,
        );
        let cx = plot_rect.center().x;
        let cy = plot_rect.center().y;
        painter.text(
            egui::pos2(cx, cy - 12.0),
            egui::Align2::CENTER_CENTER,
            "No 1D spectrum loaded",
            egui::FontId::proportional(14.0),
            theme.card_title,
        );
        painter.text(
            egui::pos2(cx, cy + 12.0),
            egui::Align2::CENTER_CENTER,
            "Draw a structure, load a starting point, or drop a vendor FID / JCAMP-DX / processed spectrum.",
            egui::FontId::proportional(11.5),
            theme.card_muted,
        );
        painter.rect_filled(minimap_rect, 2.0, theme.minimap_bg);
        painter.rect_stroke(
            minimap_rect,
            2.0,
            egui::Stroke::new(1.0, theme.plot_border),
            egui::StrokeKind::Inside,
        );
        state.cursor_ppm = None;
        state.last_peak_flag_hits.clear();
        state.last_peak_flag_key = None;
        return;
    }

    let (g_lo_raw, g_hi_raw) = state.global_ppm_bounds().unwrap_or((0.0, 10.0));
    let g_pad = 0.015 * (g_hi_raw - g_lo_raw).max(0.1);
    let g_lo = g_lo_raw - g_pad;
    let g_hi = g_hi_raw + g_pad;
    let g_span = (g_hi - g_lo).max(1e-6);

    let mut lo = state.view_ppm_min.min(state.view_ppm_max);
    let mut hi = state.view_ppm_min.max(state.view_ppm_max);
    if (hi - lo) < 1e-5 {
        hi = lo + 1e-5;
    }

    let screen_x_to_ppm = |sx: f32, cur_lo: f64, cur_hi: f64| -> f64 {
        let frac = ((sx - plot_rect.left()) / plot_rect.width().max(1.0)) as f64;
        cur_hi - frac * (cur_hi - cur_lo)
    };
    let minimap_x_to_ppm = |sx: f32| -> f64 {
        let frac =
            ((sx - minimap_rect.left()) / minimap_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        g_hi - frac * g_span
    };

    // Keyboard shortcuts when no TextEdit has focus (two-letter chords are dispatched globally by ChordDispatcher)
    let wants_kb = ui.ctx().egui_wants_keyboard_input();
    if !wants_kb {
        let (
            esc,
            del_key,
            back_key,
            space_pressed,
            plus_pressed,
            minus_pressed,
            arr_left,
            arr_right,
            arr_up,
            arr_down,
            shift_mod,
            plain_mod,
        ) = ui.input(|i| {
            let no_cmd = !i.modifiers.command && !i.modifiers.ctrl && !i.modifiers.alt;
            let plus = no_cmd
                && (i.key_pressed(egui::Key::Plus)
                    || i.key_pressed(egui::Key::Equals)
                    || i.events
                        .iter()
                        .any(|ev| matches!(ev, egui::Event::Text(t) if t == "+" || t == "=")));
            let minus = no_cmd
                && (i.key_pressed(egui::Key::Minus)
                    || i.events
                        .iter()
                        .any(|ev| matches!(ev, egui::Event::Text(t) if t == "-")));
            let ev_shift = i.events.iter().any(|ev| {
                matches!(
                    ev,
                    egui::Event::Key {
                        key: egui::Key::ArrowLeft | egui::Key::ArrowRight,
                        pressed: true,
                        modifiers,
                        ..
                    } if modifiers.shift && !modifiers.command && !modifiers.ctrl && !modifiers.alt
                )
            });
            (
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::Delete),
                i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Space),
                plus,
                minus,
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::ArrowDown),
                (no_cmd && i.modifiers.shift) || ev_shift,
                no_cmd && !i.modifiers.shift && !ev_shift,
            )
        });
        if esc {
            state.cancel_zoom_anchor();
            state.phase_pivot_pick_armed = false;
            state.active_ref_popover = None;
            state.active_integral_popover = None;
            state.active_multiplet_drag_start_ppm = None;
            state.active_lasso_drag_start_ppm = None;
            state.active_lasso_drag_current_ppm = None;
            state.dragging_peak_idx = None;
            state.selected_peak_idx = None;
        }
        if resp.hovered() {
            if plus_pressed {
                state.y_gain = gain_after(state.y_gain, SignalDirection::More);
            } else if minus_pressed {
                state.y_gain = gain_after(state.y_gain, SignalDirection::Less);
            }
        }
        if resp.hovered() || resp.has_focus() || state.selected_peak_idx.is_some() {
            if shift_mod && (arr_left || arr_right) {
                if let Some(sel) = state
                    .selected_peak_idx
                    .filter(|&s| s < state.picked_peaks.len())
                {
                    let step = ((hi - lo).abs() * 0.005).clamp(1e-4, 0.05);
                    let d_ppm = if arr_left { step } else { -step };
                    let next_ppm = state.picked_peaks[sel].ppm + d_ppm;
                    let _ = state.move_picked_peak_to_ppm(sel, next_ppm);
                }
            } else if plain_mod && (resp.hovered() || resp.has_focus()) {
                if arr_left || arr_right {
                    let pan_d = if arr_left {
                        0.10 * (hi - lo)
                    } else {
                        -0.10 * (hi - lo)
                    };
                    lo += pan_d;
                    hi += pan_d;
                    state.view_ppm_min = lo;
                    state.view_ppm_max = hi;
                } else if arr_up {
                    state.y_gain = gain_after(state.y_gain, SignalDirection::More);
                } else if arr_down {
                    state.y_gain = gain_after(state.y_gain, SignalDirection::Less);
                }
            }
        }
        let _ = space_pressed;
        if del_key
            || (back_key && state.selected_peak_idx.is_some() && state.zoom_anchor_ppm.is_none())
        {
            if let Some(sel) = state.selected_peak_idx {
                let _ = state.delete_picked_peak(sel);
            }
        }
    }

    // Right-click (no drag) opens context menu in ALL tool modes including Phase (`UI-C9`)
    if resp.secondary_clicked() {
        if let Some(p) = resp
            .interact_pointer_pos()
            .or_else(|| resp.hover_pos())
            .filter(|p| plot_rect.contains(*p))
        {
            state.context_menu_ppm = Some(screen_x_to_ppm(p.x, lo, hi));
        }
        state.cancel_zoom_anchor();
        state.phase_pivot_pick_armed = false;
        state.active_ref_popover = None;
        state.active_integral_popover = None;
    }

    resp.context_menu(|ui| {
        ui.set_min_width(215.0);
        let target_ppm = state
            .context_menu_ppm
            .or(state.cursor_ppm)
            .unwrap_or(0.5 * (state.view_ppm_min + state.view_ppm_max));
        ui.label(
            egui::RichText::new(format!("1D Cursor: {target_ppm:.4} ppm"))
                .size(TYPE_CAPTION_PX)
                .monospace()
                .weak(),
        );
        ui.separator();
        if state.tool_mode == ToolMode1d::Phase {
            if ui.button("Set Phase Pivot Here").clicked() {
                state.phase_pivot_ppm = state.nearest_peak_or_apex_ppm(target_ppm, 0.08);
                state.phase_pivot_mode = PivotMode1d::AtPpm;
                state.apply_live_phase_to_active_trace();
                state.status_message =
                    format!("Set phase pivot to {:.4} ppm.", state.phase_pivot_ppm);
                ui.close();
            }
            if ui.button("Auto-Phase").clicked() {
                state.auto_phase_active_trace();
                ui.close();
            }
            if ui.button("Zero Phase").clicked() {
                state.push_undo_snapshot("Zero 1D phase");
                state.phc0_deg = 0.0;
                state.phc1_deg = 0.0;
                state.apply_live_phase_to_active_trace();
                ui.close();
            }
            if ui.button("Commit Phase").clicked() {
                state.commit_live_phase_active_trace();
                ui.close();
            }
            if ui.button("Exit Phase Mode").clicked() {
                state.select_tool_mode(ToolMode1d::Zoom);
                ui.close();
            }
            ui.separator();
        }
        if ui.button("+ Add Peak (Snap to Apex)").clicked() {
            let _ = state.add_manual_peak_at_or_near_ppm(target_ppm, true);
            state.show_1d_analysis_drawer = true;
            state.selected_inspector_tab = InspectorTab1d::Peaks;
            ui.close();
        }
        if ui.button("+ Add Peak (Exact Cursor)").clicked() {
            let _ = state.add_manual_peak_at_or_near_ppm(target_ppm, false);
            state.show_1d_analysis_drawer = true;
            state.selected_inspector_tab = InspectorTab1d::Peaks;
            ui.close();
        }
        if let Some(sel) = state
            .selected_peak_idx
            .filter(|&s| s < state.picked_peaks.len())
        {
            let sel_ppm = state.picked_peaks[sel].ppm;
            ui.separator();
            if ui
                .button(format!("Snap Peak #{} ({sel_ppm:.4}) to Apex", sel + 1))
                .clicked()
            {
                let _ = state.snap_picked_peak_to_apex(sel);
                ui.close();
            }
            if ui
                .button(format!("Delete Peak #{} ({sel_ppm:.4})", sel + 1))
                .clicked()
            {
                let _ = state.delete_picked_peak(sel);
                ui.close();
            }
        }
        ui.separator();
        if ui.button("Suppress Water Peak").clicked() {
            state.pending_water_suppress_1d = true;
            ui.close();
        }
        if state.has_water_undo_active() && ui.button("Undo Water Suppression").clicked() {
            let _ = state.undo_water_suppression_active_trace();
            ui.close();
        }
        if ui.button("Reset Full View (zf)").clicked() {
            state.reset_full_view();
            ui.close();
        }
        if ui.button("Full Sweep").clicked() {
            state.fit_full_sweep_bounds();
            ui.close();
        }
    });

    // Double-click on a dragged multiplet label resets that label's offset;
    // double-click elsewhere inside plot resets full NMR view (pushes zoom history; never adds a peak in PeakPick mode)
    if resp.double_clicked()
        && resp
            .interact_pointer_pos()
            .is_none_or(|p| plot_rect.contains(p))
    {
        let reset_label_sig = resp.interact_pointer_pos().and_then(|pos| {
            state
                .last_peak_flag_hits
                .iter()
                .filter(|(_, sig_opt, hr, _)| {
                    sig_opt.is_some_and(|si| state.multiplet_label_offsets.contains_key(&si))
                        && hr.contains(pos)
                })
                .min_by(|(_, _, ra, _), (_, _, rb, _)| {
                    ra.center()
                        .distance_sq(pos)
                        .total_cmp(&rb.center().distance_sq(pos))
                })
                .and_then(|(_, sig_opt, _, _)| *sig_opt)
        });
        if let Some(sig_idx) = reset_label_sig {
            state.multiplet_label_offsets.remove(&sig_idx);
            state.status_message = "Reset multiplet label position.".to_string();
        } else {
            if let Some((t0, p0, snap)) = state.last_peak_pick_click.take() {
                let now = ui.input(|i| i.time);
                let close_pos = resp
                    .interact_pointer_pos()
                    .is_none_or(|p| p.distance(p0) <= 8.0);
                if (now - t0).abs() <= 0.6 && close_pos {
                    let _ = state.restore_undo_snapshot(snap);
                    let _ = state.pending_undo.pop();
                }
            }
            state.reset_full_view();
            lo = state.view_ppm_min.min(state.view_ppm_max);
            hi = state.view_ppm_min.max(state.view_ppm_max);
        }
    }

    // Hover & Wheel: plain vertical scroll scales `y_gain` (`0.001..=100_000x`), Shift+Scroll shifts baseline,
    // Ctrl/Cmd+Scroll or pinch zooms horizontally (pushing zoom history), and vertical scroll is ALWAYS consumed inside `canvas_rect`.
    if let Some(hover_pos) = resp.hover_pos() {
        if plot_rect.contains(hover_pos) {
            state.cursor_ppm = Some(screen_x_to_ppm(hover_pos.x, lo, hi));
        } else {
            state.cursor_ppm = None;
        }

        if canvas_rect.contains(hover_pos) {
            let (wheel_sy, smooth_sy, scroll_x, zoom_delta, shift_down, cmd_or_ctrl) =
                ui.input(|i| {
                    let mut wy = 0.0f32;
                    let mut esh = false;
                    let mut ecm = false;
                    for ev in &i.events {
                        if let egui::Event::MouseWheel {
                            delta, modifiers, ..
                        } = ev
                        {
                            wy += delta.y;
                            esh |= modifiers.shift;
                            ecm |= modifiers.command || modifiers.ctrl;
                        }
                    }
                    (
                        wy,
                        i.smooth_scroll_delta.y,
                        i.smooth_scroll_delta.x,
                        i.zoom_delta(),
                        i.modifiers.shift || esh,
                        i.modifiers.command || i.modifiers.ctrl || ecm,
                    )
                });
            let sy = if smooth_sy.abs() >= (wheel_sy * 16.0).abs() {
                smooth_sy
            } else {
                wheel_sy * 16.0
            };
            if smooth_sy.abs() > 0.0 || wheel_sy.abs() > 0.0 {
                ui.input_mut(|i| {
                    i.smooth_scroll_delta.y = 0.0;
                });
            }

            let anchor_ppm = screen_x_to_ppm(
                hover_pos.x.clamp(plot_rect.left(), plot_rect.right()),
                lo,
                hi,
            );
            if (zoom_delta - 1.0).abs() > 1e-4 {
                let factor = (1.0 / (zoom_delta as f64)).clamp(0.25, 4.0);
                let new_lo = anchor_ppm - (anchor_ppm - lo) * factor;
                let new_hi = anchor_ppm + (hi - anchor_ppm) * factor;
                if (new_hi - new_lo) >= 1e-4 && (new_hi - new_lo) <= 1000.0 {
                    state.push_zoom_window(new_lo, new_hi);
                    lo = state.view_ppm_min.min(state.view_ppm_max);
                    hi = state.view_ppm_min.max(state.view_ppm_max);
                }
            } else if cmd_or_ctrl && sy.abs() > 0.05 {
                let z_factor = (-sy as f64 * 0.0035).exp().clamp(0.4, 2.5);
                let new_lo = anchor_ppm - (anchor_ppm - lo) * z_factor;
                let new_hi = anchor_ppm + (hi - anchor_ppm) * z_factor;
                if (new_hi - new_lo) >= 1e-4 && (new_hi - new_lo) <= 1000.0 {
                    state.push_zoom_window(new_lo, new_hi);
                    lo = state.view_ppm_min.min(state.view_ppm_max);
                    hi = state.view_ppm_min.max(state.view_ppm_max);
                }
            } else if shift_down && sy.abs() > 0.05 {
                let d_ppm = (sy / plot_rect.width().max(1.0)) as f64 * (hi - lo);
                lo += d_ppm;
                hi += d_ppm;
                state.view_ppm_min = lo;
                state.view_ppm_max = hi;
            } else if sy.abs() > 0.05 {
                state.apply_vertical_scroll_gain(sy, false);
            }

            if scroll_x.abs() > 0.1 {
                let d_ppm = (scroll_x / plot_rect.width().max(1.0)) as f64 * (hi - lo);
                lo += d_ppm;
                hi += d_ppm;
                state.view_ppm_min = lo;
                state.view_ppm_max = hi;
            }
        }
    } else {
        state.cursor_ppm = None;
    }

    let max_int = state.reference_intensity_ceiling();
    let active_is_13c = state.active_trace_is_13c();
    let active_is_pred = state.active_trace_is_predicted();
    let pred_matches_active = state.predicted_overlay_matches_active_nucleus();
    let fit_matches_active =
        !state.fitted_trace_ppm.is_empty() && state.fitted_curves_match_active_trace();
    let pred_mirror_active = pred_matches_active
        && state.show_predicted_overlay
        && state.predicted_overlay_mirror
        && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap;
    let compute_y_layout = |baseline_y_frac: f32, y_gain: f64| -> (f32, f64) {
        if pred_mirror_active {
            (
                plot_rect.top() + plot_rect.height() * 0.56,
                ((plot_rect.height() as f64) * 0.46 * y_gain) / max_int,
            )
        } else {
            (
                plot_rect.top() + plot_rect.height() * baseline_y_frac,
                ((plot_rect.height() as f64) * 0.70 * y_gain) / max_int,
            )
        }
    };
    let (y_base, y_px_per_unit) = compute_y_layout(state.baseline_y_frac, state.y_gain);
    let thr_show = state.show_threshold_bar || state.tool_mode == ToolMode1d::PeakPick;
    let thr_int = state.picker_min_snr * state.estimated_noise_sigma;
    let thr_y = (y_base - (thr_int * y_px_per_unit) as f32)
        .clamp(plot_rect.top() + 8.0, plot_rect.bottom() - 8.0);

    // Precompute overlay card rectangles & interactive hit buttons BEFORE canvas click/drag routing
    let mut overlay_btns: Vec<(egui::Rect, CanvasOverlayAction1d)> = Vec::new();
    let mut overlay_block_rects: Vec<egui::Rect> = Vec::new();

    // A) Top-Right Acquisition Parameters Card geometry (hidden completely when `show_params_card` is false — `UI-B4`)
    let params_card_rect = if state.show_params_card && plot_rect.width() >= 480.0 {
        let r = egui::Rect::from_min_size(
            egui::pos2(plot_rect.right() - 210.0, plot_rect.top() + 6.0),
            egui::vec2(204.0, 112.0),
        );
        let close_r = egui::Rect::from_min_size(
            egui::pos2(r.right() - 18.0, r.top() + 3.0),
            egui::vec2(15.0, 15.0),
        );
        overlay_btns.push((close_r, CanvasOverlayAction1d::CloseParamsCard));
        overlay_block_rects.push(r);
        Some((r, true))
    } else {
        None
    };

    // B) Top-Left Journal Multiplet Summary Card geometry (hidden completely when `show_journal_card` is false — `UI-B4`)
    let has_report = !state.formatted_journal_report.is_empty();
    let journal_card_rect = if has_report && state.show_journal_card && plot_rect.width() >= 540.0 {
        let card_w = (plot_rect.width() * 0.44).clamp(276.0, 410.0);
        let r = egui::Rect::from_min_size(
            egui::pos2(plot_rect.left() + 6.0, plot_rect.top() + 6.0),
            egui::vec2(card_w, 76.0),
        );
        let styles = [
            (PublicationStyle::Acs, "ACS"),
            (PublicationStyle::Joc, "JOC"),
            (PublicationStyle::Rsc, "RSC"),
            (PublicationStyle::Nature, "Nat"),
        ];
        let mut bx = r.left() + 74.0;
        for (st, _) in styles {
            let br =
                egui::Rect::from_min_size(egui::pos2(bx, r.top() + 3.0), egui::vec2(32.0, 16.0));
            overlay_btns.push((br, CanvasOverlayAction1d::SetJournalStyle(st)));
            bx += 34.0;
        }
        let copy_r = egui::Rect::from_min_size(
            egui::pos2(r.right() - 62.0, r.top() + 3.0),
            egui::vec2(40.0, 16.0),
        );
        let close_r = egui::Rect::from_min_size(
            egui::pos2(r.right() - 18.0, r.top() + 3.0),
            egui::vec2(15.0, 16.0),
        );
        overlay_btns.push((copy_r, CanvasOverlayAction1d::CopyJournalReport));
        overlay_btns.push((close_r, CanvasOverlayAction1d::CloseJournalCard));
        overlay_block_rects.push(r);
        Some((r, true))
    } else {
        None
    };

    // C) Top-Center Live Phase HUD Pill when `ToolMode1d::Phase` is active
    let phase_hud_rect = if state.tool_mode == ToolMode1d::Phase {
        let w = 436.0_f32.min(plot_rect.width() - 16.0);
        let r = egui::Rect::from_min_size(
            egui::pos2(plot_rect.center().x - 0.5 * w, plot_rect.top() + 6.0),
            egui::vec2(w, 26.0),
        );
        let b_done = egui::Rect::from_min_size(
            egui::pos2(r.right() - 48.0, r.top() + 4.0),
            egui::vec2(42.0, 18.0),
        );
        let b_zero = egui::Rect::from_min_size(
            egui::pos2(r.right() - 94.0, r.top() + 4.0),
            egui::vec2(42.0, 18.0),
        );
        let b_auto = egui::Rect::from_min_size(
            egui::pos2(r.right() - 178.0, r.top() + 4.0),
            egui::vec2(80.0, 18.0),
        );
        overlay_btns.push((b_auto, CanvasOverlayAction1d::PhaseAuto));
        overlay_btns.push((b_zero, CanvasOverlayAction1d::PhaseZero));
        overlay_btns.push((b_done, CanvasOverlayAction1d::PhaseDone));
        overlay_block_rects.push(r);
        Some((r, b_auto, b_zero, b_done))
    } else {
        None
    };

    // C2) Inline corner plot legend (`Measured / Fitted / Residual / Predicted`, `U11`)
    let inline_legend_rect = if state.view_mode != Stack1dViewMode::Pseudo2dHeatmap
        && plot_rect.width() >= 340.0
        && plot_rect.height() >= 150.0
    {
        let show_fit_res_legend = !active_is_13c || fit_matches_active;
        let show_pred_legend = !active_is_13c || pred_matches_active;
        let leg_entries =
            1usize + if show_fit_res_legend { 2 } else { 0 } + usize::from(show_pred_legend);
        let leg_w = if active_is_13c && leg_entries == 1 {
            126.0_f32
        } else {
            114.0_f32
        };
        let leg_h = 10.0_f32 + (leg_entries as f32) * 15.5_f32;
        let leg_y = if let Some((pr, true)) = params_card_rect {
            pr.bottom() + 6.0
        } else {
            plot_rect.top() + 8.0
        };
        let r = egui::Rect::from_min_size(
            egui::pos2(plot_rect.right() - leg_w - 8.0, leg_y),
            egui::vec2(leg_w, leg_h),
        );
        if r.bottom() < plot_rect.bottom() - 28.0 {
            overlay_block_rects.push(r);
            Some(r)
        } else {
            None
        }
    } else {
        None
    };

    // D) Multiplet header pill rects across `plot_rect`
    let cur_span = (hi - lo).max(1e-6);
    let multiplet_top_y =
        if journal_card_rect.is_some_and(|(_, open)| open) || phase_hud_rect.is_some() {
            plot_rect.top() + 86.0
        } else {
            plot_rect.top() + 30.0
        };
    let mut multiplet_pill_rects: Vec<(usize, egui::Rect)> = Vec::new();
    if state.show_multiplet_boxes && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        let mut last_pill_right = plot_rect.left() - 10.0;
        for (mi, m) in state.detected_multiplets.iter().enumerate() {
            let m_lo = m.range_ppm.0.min(m.range_ppm.1);
            let m_hi = m.range_ppm.0.max(m.range_ppm.1);
            if m_hi < lo || m_lo > hi {
                continue;
            }
            let cx =
                plot_rect.left() + (((hi - m.center_ppm) / cur_span) as f32) * plot_rect.width();
            if cx < plot_rect.left() + 18.0 || cx > plot_rect.right() - 18.0 {
                continue;
            }
            let js_short = m
                .j_values_hz()
                .into_iter()
                .take(2)
                .map(|j| format!("{j:.1}"))
                .collect::<Vec<_>>()
                .join(",");
            let pill_w = if !js_short.is_empty() && cur_span <= 3.0 {
                144.0_f32
            } else {
                104.0_f32
            };
            let pill_h = 18.0_f32;
            let x0 = (cx - 0.5 * pill_w).max(last_pill_right + 4.0);
            if x0 + pill_w > plot_rect.right() - 4.0 {
                continue;
            }
            let rect = egui::Rect::from_min_size(
                egui::pos2(x0, multiplet_top_y),
                egui::vec2(pill_w, pill_h),
            );
            if overlay_block_rects.iter().any(|ob| ob.intersects(rect)) {
                continue;
            }
            last_pill_right = rect.right();
            overlay_btns.push((rect, CanvasOverlayAction1d::ZoomMultiplet(mi)));
            multiplet_pill_rects.push((mi, rect));
        }
    }

    // E) Clickable ROI integral bracket hit-rects near baseline/bottom
    for (j, roi) in state.roi_regions.iter().enumerate() {
        let (r_lo, r_hi) = roi.ordered_bounds();
        if r_hi < lo || r_lo > hi {
            continue;
        }
        let x0 = (plot_rect.left() + (((hi - r_hi) / cur_span) as f32) * plot_rect.width())
            .clamp(plot_rect.left(), plot_rect.right());
        let x1 = (plot_rect.left() + (((hi - r_lo) / cur_span) as f32) * plot_rect.width())
            .clamp(plot_rect.left(), plot_rect.right());
        if x1 > x0 + 4.0 {
            let hit_r = egui::Rect::from_min_max(
                egui::pos2(x0, (y_base + 2.0).min(plot_rect.bottom() - 20.0)),
                egui::pos2(x1, plot_rect.bottom()),
            );
            overlay_btns.push((hit_r, CanvasOverlayAction1d::OpenIntegralPopover(j)));
        }
    }

    // F) Precompute 1D Peak Flag & Leader-Tick hit rects using `place_labels`
    let top_flag_ceil = if state.show_multiplet_boxes {
        multiplet_top_y + 22.0
    } else {
        multiplet_top_y
    };
    let mut pre_obstacles = overlay_block_rects.clone();
    pre_obstacles.extend(multiplet_pill_rects.iter().map(|(_, r)| *r));
    pre_obstacles.extend(state.last_spectrum_ink_rects.iter().copied());
    if let Some((_, _, _, cap_r)) =
        compute_lasso_caption_layout(ui.painter(), state, plot_rect, lo, hi)
    {
        pre_obstacles.push(cap_r);
    }
    if state.show_integral_curves && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        if let Some(ref_tr_pre) = state.traces.get(state.safe_ref_trace_idx()) {
            let pre_span = (hi - lo).max(1e-6);
            let to_x_pre = |ppm: f64| -> f32 {
                plot_rect.left() + (((hi - ppm) / pre_span) as f32) * plot_rect.width()
            };
            if !state.roi_regions.is_empty() {
                for roi in &state.roi_regions {
                    let (r_lo, r_hi) = roi.ordered_bounds();
                    if r_hi < lo || r_lo > hi {
                        continue;
                    }
                    let rx0 = to_x_pre(r_hi).clamp(plot_rect.left(), plot_rect.right());
                    let rx1 = to_x_pre(r_lo).clamp(plot_rect.left(), plot_rect.right());
                    if (rx1 - rx0) >= 6.0 {
                        let (_, rects) = build_integral_s_curve_with_rects(
                            ref_tr_pre, r_lo, r_hi, rx0, rx1, plot_rect, lo, hi, y_base, 0.20,
                            72.0, 48,
                        );
                        pre_obstacles.extend(rects);
                    }
                }
            } else {
                for m in &state.detected_multiplets {
                    let m_lo = m.range_ppm.0.min(m.range_ppm.1) - 0.012;
                    let m_hi = m.range_ppm.0.max(m.range_ppm.1) + 0.012;
                    if m_hi < lo || m_lo > hi {
                        continue;
                    }
                    let mx0 = to_x_pre(m_hi).clamp(plot_rect.left(), plot_rect.right());
                    let mx1 = to_x_pre(m_lo).clamp(plot_rect.left(), plot_rect.right());
                    if (mx1 - mx0) >= 8.0 {
                        let (_, rects) = build_integral_s_curve_with_rects(
                            ref_tr_pre, m_lo, m_hi, mx0, mx1, plot_rect, lo, hi, y_base, 0.18,
                            64.0, 48,
                        );
                        pre_obstacles.extend(rects);
                    }
                }
            }
        }
    }
    let peak_flag_key =
        compute_peak_flag_layout_key(state, plot_rect, lo, hi, y_base, y_px_per_unit);
    let hits_geom_match = state.last_peak_flag_key.is_some_and(|k| {
        k.plot_min_x_bits == peak_flag_key.plot_min_x_bits
            && k.plot_min_y_bits == peak_flag_key.plot_min_y_bits
            && k.plot_max_x_bits == peak_flag_key.plot_max_x_bits
            && k.plot_max_y_bits == peak_flag_key.plot_max_y_bits
            && k.lo_bits == peak_flag_key.lo_bits
            && k.hi_bits == peak_flag_key.hi_bits
            && k.y_base_bits == peak_flag_key.y_base_bits
            && k.y_px_per_unit_bits == peak_flag_key.y_px_per_unit_bits
            && k.selected_peak_idx == peak_flag_key.selected_peak_idx
            && k.show_peak_labels == peak_flag_key.show_peak_labels
            && k.n_peaks == peak_flag_key.n_peaks
            && k.peaks_hash == peak_flag_key.peaks_hash
    });
    let peak_flag_hits: Vec<(usize, Option<usize>, egui::Rect, Option<egui::Rect>)> =
        if !state.last_peak_flag_hits.is_empty() && hits_geom_match {
            state.last_peak_flag_hits.clone()
        } else {
            let pre_peak_layout = compute_1d_peak_flag_layout(
                ui.painter(),
                state,
                plot_rect,
                (lo, hi),
                (y_base, y_px_per_unit, top_flag_ceil),
                &pre_obstacles,
            );
            pre_peak_layout
                .iter()
                .map(|flag| {
                    (
                        flag.p_idx,
                        flag.multiplet_sig_idx,
                        flag.rect.expand(6.0),
                        flag.del_r,
                    )
                })
                .collect()
        };

    let (shift_held, alt_held, ctrl_or_cmd_held, space_held, sec_down, mid_down) = ui.input(|i| {
        (
            i.modifiers.shift,
            i.modifiers.alt,
            i.modifiers.ctrl || i.modifiers.command,
            i.key_down(egui::Key::Space),
            i.pointer.secondary_down(),
            i.pointer.middle_down(),
        )
    });
    let alt_or_ctrl_held = alt_held || ctrl_or_cmd_held;
    let roi_drag_wanted = state.tool_mode == ToolMode1d::IntegrateRoi && !shift_held;
    let pan_drag_wanted = !shift_held
        && (state.tool_mode == ToolMode1d::Pan
            || space_held
            || mid_down
            || (sec_down && state.tool_mode != ToolMode1d::Phase));

    let ptr_pos = resp.interact_pointer_pos();
    let in_overlay_card =
        ptr_pos.is_some_and(|p| overlay_block_rects.iter().any(|r| r.contains(p)));

    // Minimap click / drag jump
    if (resp.clicked() || resp.dragged())
        && ptr_pos.is_some_and(|p| minimap_rect.contains(p))
        && !state.dragging_threshold_bar
        && state.active_roi_drag_start_ppm.is_none()
        && state.active_zoom_drag_start_ppm.is_none()
        && state.active_multiplet_drag_start_ppm.is_none()
    {
        if let Some(p) = ptr_pos {
            let center = minimap_x_to_ppm(p.x);
            let cur_w = (hi - lo).min(g_span);
            let mut new_lo = center - 0.5 * cur_w;
            let mut new_hi = center + 0.5 * cur_w;
            if new_lo < g_lo {
                new_hi += g_lo - new_lo;
                new_lo = g_lo;
            }
            if new_hi > g_hi {
                new_lo -= new_hi - g_hi;
                new_hi = g_hi;
            }
            lo = new_lo;
            hi = new_hi;
            state.view_ppm_min = lo;
            state.view_ppm_max = hi;
        }
    } else {
        // Primary single click: check overlay buttons first, then mode-specific plot actions
        if resp.clicked_by(egui::PointerButton::Primary) && !resp.double_clicked() {
            if let Some(pos) = ptr_pos {
                if let Some(&(_, action)) = overlay_btns.iter().find(|(r, _)| r.contains(pos)) {
                    match action {
                        CanvasOverlayAction1d::CloseParamsCard => state.show_params_card = false,
                        CanvasOverlayAction1d::OpenParamsCard => state.show_params_card = true,
                        CanvasOverlayAction1d::CloseJournalCard => state.show_journal_card = false,
                        CanvasOverlayAction1d::OpenJournalCard => state.show_journal_card = true,
                        CanvasOverlayAction1d::SetJournalStyle(st) => {
                            state.journal_style = st;
                            state.reformat_journal_report();
                        }
                        CanvasOverlayAction1d::CopyJournalReport => {
                            ui.ctx().copy_text(state.formatted_journal_report.clone());
                            state.status_message =
                                "Copied journal NMR report to clipboard.".to_string();
                        }
                        CanvasOverlayAction1d::PhaseAuto => state.auto_phase_active_trace(),
                        CanvasOverlayAction1d::PhaseZero => {
                            state.push_undo_snapshot("Zero 1D phase");
                            state.phc0_deg = 0.0;
                            state.phc1_deg = 0.0;
                            state.apply_live_phase_to_active_trace();
                        }
                        CanvasOverlayAction1d::PhaseDone => {
                            state.commit_live_phase_active_trace();
                            state.select_tool_mode(ToolMode1d::Zoom);
                        }
                        CanvasOverlayAction1d::ZoomMultiplet(mi) => {
                            state.zoom_to_multiplet(mi);
                            lo = state.view_ppm_min.min(state.view_ppm_max);
                            hi = state.view_ppm_min.max(state.view_ppm_max);
                        }
                        CanvasOverlayAction1d::OpenIntegralPopover(ri) => {
                            state.active_integral_popover = Some(ri);
                            state.custom_integral_norm_input =
                                state.normalized_roi_integral(ri).abs().max(1.0);
                        }
                        CanvasOverlayAction1d::RemovePeak(pi) => {
                            let _ = state.delete_picked_peak(pi);
                        }
                    }
                } else if plot_rect.contains(pos) && !in_overlay_card {
                    resp.request_focus();
                    let click_ppm = screen_x_to_ppm(pos.x, lo, hi);
                    let flag_hit = peak_flag_hits
                        .iter()
                        .filter(|(_, _, hr, _)| hr.contains(pos))
                        .min_by(|(_, _, ra, _), (_, _, rb, _)| {
                            ra.center()
                                .distance_sq(pos)
                                .total_cmp(&rb.center().distance_sq(pos))
                        })
                        .copied();
                    if state.phase_pivot_pick_armed || state.tool_mode == ToolMode1d::Phase {
                        let piv_ppm =
                            state.nearest_peak_or_apex_ppm(click_ppm, (cur_span * 0.03).max(0.02));
                        state.phase_pivot_ppm = piv_ppm;
                        state.phase_pivot_mode = PivotMode1d::AtPpm;
                        state.phase_pivot_pick_armed = false;
                        state.apply_live_phase_to_active_trace();
                        state.status_message =
                            format!("Set PHC1 phase pivot at δ = {piv_ppm:.4} ppm.");
                    } else if state.tool_mode == ToolMode1d::Reference {
                        let obs =
                            state.nearest_peak_or_apex_ppm(click_ppm, (cur_span * 0.04).max(0.03));
                        state.active_ref_popover = Some(RefPeakPopoverState {
                            observed_ppm: obs,
                            target_ppm: obs,
                        });
                    } else if let Some((hit_pi, _, _, del_r)) = flag_hit {
                        if del_r.is_some_and(|dr| dr.contains(pos)) {
                            let _ = state.delete_picked_peak(hit_pi);
                        } else {
                            state.selected_peak_idx = Some(hit_pi);
                            if let Some(pk) = state.picked_peaks.get(hit_pi) {
                                state.custom_ref_target_ppm = pk.ppm;
                                state.status_message = format!(
                                    "Selected 1D peak #{} ({:.4} ppm) — drag horizontally to move, Shift+Arrow to nudge, or press Delete.",
                                    hit_pi + 1,
                                    pk.ppm
                                );
                            }
                            state.selected_inspector_tab = InspectorTab1d::Peaks;
                        }
                    } else if state.tool_mode == ToolMode1d::PeakPick || ctrl_or_cmd_held {
                        let pre_snap = state.capture_undo_snapshot("pre_dblclick_pick");
                        let undo_before = state.pending_undo.len();
                        let _ = state.add_manual_peak_at_or_near_ppm(click_ppm, !alt_held);
                        if state.pending_undo.len() > undo_before {
                            state.last_peak_pick_click =
                                pre_snap.map(|s| (ui.input(|i| i.time), pos, s));
                        }
                        state.selected_inspector_tab = InspectorTab1d::Peaks;
                    } else if state.tool_mode == ToolMode1d::RegionLasso && !shift_held && !sec_down
                    {
                        state.select_region_window(click_ppm - 0.08, click_ppm + 0.08);
                    } else if state.tool_mode == ToolMode1d::Zoom
                        && !shift_held
                        && !space_held
                        && state.handle_canvas_zoom_click(click_ppm)
                    {
                        lo = state.view_ppm_min.min(state.view_ppm_max);
                        hi = state.view_ppm_min.max(state.view_ppm_max);
                    }
                }
            }
        }

        // Drag start inside `plot_rect` (`Shift+drag` ALWAYS = zoom box in every tool mode, `UI-C7`)
        if resp.drag_started() {
            if let Some(pos) = ptr_pos {
                let press_pos = ui.input(|i| i.pointer.press_origin()).unwrap_or(pos);
                let drag_origin = if plot_rect.contains(press_pos) {
                    press_pos
                } else {
                    pos
                };
                if plot_rect.contains(drag_origin) && !in_overlay_card {
                    if shift_held && !mid_down && !sec_down {
                        state.active_zoom_drag_start_ppm =
                            Some(screen_x_to_ppm(drag_origin.x, lo, hi));
                        state.active_zoom_drag_start_pos = Some(drag_origin);
                        state.active_roi_drag_start_ppm = None;
                        state.active_multiplet_drag_start_ppm = None;
                        state.dragging_peak_idx = None;
                        state.dragging_multiplet_label_idx = None;
                        state.dragging_multiplet_label_start_pos = None;
                        state.dragging_threshold_bar = false;
                    } else {
                        let drag_flag_hit = (!pan_drag_wanted
                            && !matches!(
                                state.tool_mode,
                                ToolMode1d::Phase
                                    | ToolMode1d::Reference
                                    | ToolMode1d::RegionLasso
                                    | ToolMode1d::IntegrateRoi
                                    | ToolMode1d::Multiplet
                            ))
                        .then(|| {
                            peak_flag_hits
                                .iter()
                                .filter(|(_, _, hr, _)| hr.contains(drag_origin))
                                .min_by(|(_, _, ra, _), (_, _, rb, _)| {
                                    ra.center()
                                        .distance_sq(drag_origin)
                                        .total_cmp(&rb.center().distance_sq(drag_origin))
                                })
                                .map(|&(pi, sig_opt, _, _)| (pi, sig_opt))
                        })
                        .flatten();
                        if let Some((pi, sig_opt)) = drag_flag_hit {
                            if let Some(sig_idx) = sig_opt {
                                // Wide-sweep multiplet center label: drag moves ONLY the label offset.
                                let start_off = state
                                    .multiplet_label_offsets
                                    .get(&sig_idx)
                                    .copied()
                                    .unwrap_or(egui::Vec2::ZERO);
                                state.dragging_multiplet_label_idx = Some(sig_idx);
                                state.dragging_multiplet_label_start_pos = Some(drag_origin);
                                state.dragging_multiplet_label_start_offset = start_off;
                                state.dragging_peak_idx = None;
                            } else {
                                // Individual non-multiplet picked-peak flag: drag moves peak with undo snapshot.
                                state.push_undo_snapshot("Move 1D peak");
                                state.dragging_peak_idx = Some(pi);
                                state.selected_peak_idx = Some(pi);
                                state.dragging_multiplet_label_idx = None;
                                state.dragging_multiplet_label_start_pos = None;
                            }
                            state.zoom_anchor_ppm = None;
                            state.dragging_threshold_bar = false;
                            state.active_roi_drag_start_ppm = None;
                            state.active_zoom_drag_start_ppm = None;
                            state.active_zoom_drag_start_pos = None;
                            state.active_multiplet_drag_start_ppm = None;
                        } else if thr_show && (pos.y - thr_y).abs() <= 8.5 && !sec_down {
                            state.dragging_threshold_bar = true;
                            state.active_roi_drag_start_ppm = None;
                            state.active_zoom_drag_start_ppm = None;
                            state.active_zoom_drag_start_pos = None;
                            state.active_multiplet_drag_start_ppm = None;
                        } else if state.tool_mode == ToolMode1d::Multiplet
                            && !pan_drag_wanted
                            && !sec_down
                        {
                            state.active_multiplet_drag_start_ppm =
                                Some(screen_x_to_ppm(pos.x, lo, hi));
                        } else if roi_drag_wanted
                            && state.tool_mode != ToolMode1d::Phase
                            && !sec_down
                        {
                            state.active_roi_drag_start_ppm = Some(screen_x_to_ppm(pos.x, lo, hi));
                            state.active_zoom_drag_start_ppm = None;
                            state.active_zoom_drag_start_pos = None;
                        } else if state.tool_mode == ToolMode1d::RegionLasso
                            && !pan_drag_wanted
                            && !sec_down
                        {
                            let start_x = ui
                                .input(|i| i.pointer.press_origin())
                                .map(|o| o.x)
                                .unwrap_or(pos.x);
                            let p0 = screen_x_to_ppm(start_x, lo, hi);
                            let p1 = screen_x_to_ppm(pos.x, lo, hi);
                            state.active_lasso_drag_start_ppm = Some(p0);
                            state.active_lasso_drag_current_ppm = Some(p1);
                            state.active_roi_drag_start_ppm = None;
                            state.active_zoom_drag_start_ppm = None;
                            state.active_zoom_drag_start_pos = None;
                        } else if !pan_drag_wanted
                            && state.tool_mode == ToolMode1d::Zoom
                            && !sec_down
                            && !multiplet_pill_rects
                                .iter()
                                .any(|(_, r)| r.contains(drag_origin))
                        {
                            state.active_zoom_drag_start_ppm = Some(screen_x_to_ppm(pos.x, lo, hi));
                            state.active_zoom_drag_start_pos = Some(pos);
                            state.active_roi_drag_start_ppm = None;
                        }
                    }
                }
            }
        }

        // Active drag motion
        if resp.dragged() {
            if let Some(sig_idx) = state.dragging_multiplet_label_idx {
                if let (Some(start_pos), Some(pos)) =
                    (state.dragging_multiplet_label_start_pos, ptr_pos)
                {
                    let next_off = state.dragging_multiplet_label_start_offset + (pos - start_pos);
                    state.multiplet_label_offsets.insert(sig_idx, next_off);
                }
            } else if let Some(drag_pi) = state.dragging_peak_idx {
                if let Some(pos) = ptr_pos {
                    let target_ppm =
                        screen_x_to_ppm(pos.x.clamp(plot_rect.left(), plot_rect.right()), lo, hi);
                    if let Some(new_pi) = state.move_picked_peak_to_ppm(drag_pi, target_ppm) {
                        state.dragging_peak_idx = Some(new_pi);
                    }
                }
            } else if state.dragging_threshold_bar {
                if let Some(pos) = ptr_pos {
                    let new_int = ((y_base - pos.y) as f64 / y_px_per_unit.max(1e-18))
                        .max(state.estimated_noise_sigma * 1.5);
                    state.picker_min_snr =
                        (new_int / state.estimated_noise_sigma.max(1e-18)).clamp(1.5, 5000.0);
                    state.refresh_active_trace_peaks_and_multiplets();
                }
            } else if let (Some(s_pos), Some(cur_pos)) = (state.active_zoom_drag_start_pos, ptr_pos)
            {
                if (cur_pos.x - s_pos.x).abs() >= 6.0 {
                    state.zoom_anchor_ppm = None;
                }
            } else if state.tool_mode == ToolMode1d::Phase && !in_overlay_card {
                let dy = resp.drag_delta().y as f64;
                if dy.abs() > 0.0 {
                    if sec_down || alt_or_ctrl_held {
                        let rate = if shift_held { 0.05 } else { 0.40 };
                        state.apply_drag_phase_delta(0.0, -dy * rate);
                    } else {
                        let rate = if shift_held { 0.03 } else { 0.25 };
                        state.apply_drag_phase_delta(-dy * rate, 0.0);
                    }
                }
            } else if state.active_roi_drag_start_ppm.is_none()
                && state.active_zoom_drag_start_ppm.is_none()
                && state.active_multiplet_drag_start_ppm.is_none()
                && pan_drag_wanted
            {
                let d = resp.drag_delta();
                if d.x.abs() > 0.0 {
                    let d_ppm = (d.x / plot_rect.width().max(1.0)) as f64 * (hi - lo);
                    lo += d_ppm;
                    hi += d_ppm;
                    state.view_ppm_min = lo;
                    state.view_ppm_max = hi;
                }
                if state.tool_mode == ToolMode1d::Pan && d.y.abs() > 0.0 {
                    state.baseline_y_frac = (state.baseline_y_frac
                        + d.y / plot_rect.height().max(1.0))
                    .clamp(0.12, 0.94);
                }
            }
            if state.active_lasso_drag_start_ppm.is_some() {
                if let Some(pos) = ptr_pos {
                    state.active_lasso_drag_current_ppm = Some(screen_x_to_ppm(pos.x, lo, hi));
                }
            }
        }

        // Drag completion
        if resp.drag_stopped() {
            state.dragging_threshold_bar = false;
            if state.dragging_multiplet_label_idx.take().is_some() {
                state.dragging_multiplet_label_start_pos = None;
                state.dragging_multiplet_label_start_offset = egui::Vec2::ZERO;
                state.status_message =
                    "Moved multiplet label (double-click label or Reset View to restore)."
                        .to_string();
            }
            if let Some(done_pi) = state.dragging_peak_idx.take() {
                if let Some(pk) = state.picked_peaks.get(done_pi) {
                    state.status_message =
                        format!("Moved 1D peak #{} to {:.4} ppm.", done_pi + 1, pk.ppm);
                }
            }
            if let (Some(start_ppm), Some(end_pos)) =
                (state.active_multiplet_drag_start_ppm.take(), ptr_pos)
            {
                let end_ppm = screen_x_to_ppm(end_pos.x, lo, hi);
                state.analyze_multiplet_in_region(start_ppm, end_ppm);
            }
            if let (Some(start_ppm), Some(end_pos)) =
                (state.active_roi_drag_start_ppm.take(), ptr_pos)
            {
                let end_ppm = screen_x_to_ppm(end_pos.x, lo, hi);
                state.add_integral_region_drag(start_ppm, end_ppm);
            }
            if let (Some(start_ppm), Some(end_pos)) =
                (state.active_lasso_drag_start_ppm.take(), ptr_pos)
            {
                state.active_lasso_drag_current_ppm = None;
                let end_ppm = screen_x_to_ppm(end_pos.x, lo, hi);
                state.select_region_window(start_ppm, end_ppm);
            }
            if let (Some(start_ppm), Some(s_pos), Some(end_pos)) = (
                state.active_zoom_drag_start_ppm.take(),
                state.active_zoom_drag_start_pos.take(),
                ptr_pos,
            ) {
                if (end_pos.x - s_pos.x).abs() >= 6.0 {
                    let end_ppm = screen_x_to_ppm(end_pos.x, lo, hi);
                    if (end_ppm - start_ppm).abs() >= 1e-4 {
                        state.push_zoom_window(start_ppm, end_ppm);
                        lo = state.view_ppm_min.min(state.view_ppm_max);
                        hi = state.view_ppm_min.max(state.view_ppm_max);
                    }
                }
            } else {
                state.active_zoom_drag_start_ppm = None;
                state.active_zoom_drag_start_pos = None;
            }
        }
    }

    let span = (hi - lo).max(1e-6);
    let ppm_to_screen_x =
        |ppm: f64| -> f32 { plot_rect.left() + (((hi - ppm) / span) as f32) * plot_rect.width() };

    let painter = ui.painter_at(canvas_rect);
    painter.rect(
        canvas_rect,
        5.0,
        theme.outer_bg,
        egui::Stroke::new(1.0, theme.plot_border),
        egui::StrokeKind::Inside,
    );
    painter.rect_filled(plot_rect, 0.0, theme.plot_bg);

    let plot_painter = painter.with_clip_rect(plot_rect);

    // Subtle vertical chemical-shift gridlines
    let tick_step = nice_nmr_tick_step(span, ((plot_rect.width() / 92.0) as usize).max(4));
    let first_tick = (lo / tick_step).ceil() as i64;
    let last_tick = (hi / tick_step).floor() as i64;
    for k in first_tick..=last_tick {
        let p = (k as f64) * tick_step;
        let sx = ppm_to_screen_x(p);
        plot_painter.line_segment(
            [
                egui::pos2(sx, plot_rect.top()),
                egui::pos2(sx, plot_rect.bottom()),
            ],
            egui::Stroke::new(1.0, theme.grid_col),
        );
    }

    // Difference OLS reference window shading when active
    if state.view_mode == Stack1dViewMode::DifferenceSpectrum {
        if let DifferenceAlphaMode::LeastSquaresRegion {
            ppm_min, ppm_max, ..
        } = state.diff_alpha_mode
        {
            let x0 =
                ppm_to_screen_x(ppm_min.max(ppm_max)).clamp(plot_rect.left(), plot_rect.right());
            let x1 =
                ppm_to_screen_x(ppm_min.min(ppm_max)).clamp(plot_rect.left(), plot_rect.right());
            if x1 > x0 {
                plot_painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::pos2(x0, plot_rect.top()),
                        egui::pos2(x1, plot_rect.bottom()),
                    ),
                    0.0,
                    egui::Color32::from_rgba_unmultiplied(251, 191, 36, 28),
                );
                plot_painter.text(
                    egui::pos2(0.5 * (x0 + x1), plot_rect.top() + 8.0),
                    egui::Align2::CENTER_TOP,
                    "OLS α Ref",
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    egui::Color32::from_rgb(180, 83, 9),
                );
            }
        }
    }

    let ref_idx = state.safe_ref_trace_idx();
    let (y_base, y_px_per_unit) = compute_y_layout(state.baseline_y_frac, state.y_gain);

    // U10r: Precompute exact integral S-curve obstacle rects & Lasso caption rect BEFORE peak placement
    let mut precomputed_mult_integrals: Vec<(usize, Vec<egui::Pos2>)> = Vec::new();
    let mut precomputed_roi_integrals: Vec<(usize, Vec<egui::Pos2>)> = Vec::new();
    if state.show_integral_curves && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        if let Some(ref_tr) = state.traces.get(ref_idx) {
            if !state.roi_regions.is_empty() {
                for (j, roi) in state.roi_regions.iter().enumerate() {
                    let (r_lo, r_hi) = roi.ordered_bounds();
                    if r_hi < lo || r_lo > hi {
                        continue;
                    }
                    let x0 = ppm_to_screen_x(r_hi).clamp(plot_rect.left(), plot_rect.right());
                    let x1 = ppm_to_screen_x(r_lo).clamp(plot_rect.left(), plot_rect.right());
                    if (x1 - x0) >= 6.0 {
                        let (pts, rects) = build_integral_s_curve_with_rects(
                            ref_tr, r_lo, r_hi, x0, x1, plot_rect, lo, hi, y_base, 0.20, 72.0, 84,
                        );
                        state.last_integral_curve_rects.extend(rects);
                        precomputed_roi_integrals.push((j, pts));
                    }
                }
            } else {
                for (mi, m) in state.detected_multiplets.iter().enumerate() {
                    let m_lo = m.range_ppm.0.min(m.range_ppm.1) - 0.012;
                    let m_hi = m.range_ppm.0.max(m.range_ppm.1) + 0.012;
                    if m_hi < lo || m_lo > hi {
                        continue;
                    }
                    let x0 = ppm_to_screen_x(m_hi).clamp(plot_rect.left(), plot_rect.right());
                    let x1 = ppm_to_screen_x(m_lo).clamp(plot_rect.left(), plot_rect.right());
                    if (x1 - x0) >= 8.0 {
                        let (pts, rects) = build_integral_s_curve_with_rects(
                            ref_tr, m_lo, m_hi, x0, x1, plot_rect, lo, hi, y_base, 0.18, 64.0, 72,
                        );
                        state.last_integral_curve_rects.extend(rects);
                        precomputed_mult_integrals.push((mi, pts));
                    }
                }
            }
        }
    }
    let precomputed_lasso_caption =
        compute_lasso_caption_layout(&painter, state, plot_rect, lo, hi);
    if let Some((_, _, _, cap_rect)) = &precomputed_lasso_caption {
        state.last_lasso_caption_rect = Some(*cap_rect);
    }

    let mut residual_ink_rects: Vec<egui::Rect> = Vec::new();
    // Render Mode Body
    if state.view_mode == Stack1dViewMode::Pseudo2dHeatmap {
        let tex_w = (plot_rect.width().round() as usize).clamp(64, 2048);
        let tex_h = (plot_rect.height().round() as usize).clamp(32, 1024);
        let key = HeatmapCacheKey {
            width: tex_w,
            height: tex_h,
            view_min_bits: lo.to_bits(),
            view_max_bits: hi.to_bits(),
            floor_bits: state.heatmap_floor_frac.to_bits(),
            ceil_bits: state.heatmap_ceil_frac.to_bits(),
            sort_by_cov: state.heatmap_sort_by_covariate,
            trace_sig: state.trace_signature_hash(),
        };

        if state.heatmap_cache_key.as_ref() != Some(&key) || state.heatmap_texture.is_none() {
            let rgba = synthesize_pseudo2d_rgba(
                &state.traces,
                lo,
                hi,
                tex_w,
                tex_h,
                state.heatmap_floor_frac,
                state.heatmap_ceil_frac,
                state.heatmap_sort_by_covariate,
            );
            let img = egui::ColorImage::from_rgba_unmultiplied([tex_w, tex_h], &rgba);
            if let Some(ref mut handle) = state.heatmap_texture {
                handle.set(img, egui::TextureOptions::LINEAR);
            } else {
                state.heatmap_texture = Some(ui.ctx().load_texture(
                    "stack1d_pseudo2d_heatmap",
                    img,
                    egui::TextureOptions::LINEAR,
                ));
            }
            state.heatmap_cache_key = Some(key);
        }

        if let Some(ref tex) = state.heatmap_texture {
            plot_painter.image(
                tex.id(),
                plot_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
    } else {
        // Zero baseline reference line
        plot_painter.line_segment(
            [
                egui::pos2(plot_rect.left(), y_base),
                egui::pos2(plot_rect.right(), y_base),
            ],
            egui::Stroke::new(1.0, theme.baseline_col),
        );

        let vis_indices = state.ordered_visible_trace_indices();
        let max_cols = (plot_rect.width().ceil() as usize).max(64);
        let n_ink_bins = ((plot_rect.width() / 4.0).ceil() as usize).clamp(1, 512);
        let mut ink_bins = vec![(f32::INFINITY, f32::NEG_INFINITY); n_ink_bins];
        let mut mirror_bins = vec![(f32::INFINITY, f32::NEG_INFINITY); n_ink_bins];
        let mut residual_bins = vec![(f32::INFINITY, f32::NEG_INFINITY); n_ink_bins];

        for (stack_ord, &t_idx) in vis_indices.iter().enumerate() {
            let Some(tr) = state.traces.get(t_idx) else {
                continue;
            };
            if state.view_mode == Stack1dViewMode::DifferenceSpectrum
                && state.hide_ref_in_difference
                && t_idx == ref_idx
            {
                continue;
            }

            let (dx_px, dy_px) = if state.view_mode == Stack1dViewMode::StackedOffset {
                let step_v = (state.stack_vertical_step_px as f32) * (stack_ord as f32);
                let tilt_rad = (state.stack_tilt_deg as f32).to_radians();
                (step_v * tilt_rad.tan(), -step_v)
            } else {
                (0.0, 0.0)
            };
            let v_off_px = -(tr.vertical_offset as f32) * plot_rect.height() * 0.5;
            let color = theme.trace_color(t_idx, tr.color_rgba);

            if state.show_measured_trace {
                if state.view_mode == Stack1dViewMode::DifferenceSpectrum {
                    let diff = compute_difference_trace(
                        tr,
                        &state.traces[ref_idx],
                        state.diff_alpha_mode,
                        state.manual_alpha,
                    );
                    if state.show_scaled_ref_overlay && t_idx != ref_idx {
                        let mut scaled_ref = state.traces[ref_idx].clone();
                        scaled_ref.scale *= diff.alpha;
                        let ref_pts = scaled_ref.decimate_for_viewport(lo, hi, max_cols);
                        if ref_pts.len() >= 2 {
                            let screen_ref: Vec<egui::Pos2> = ref_pts
                                .into_iter()
                                .map(|(p, val)| {
                                    egui::pos2(
                                        ppm_to_screen_x(p),
                                        y_base + v_off_px
                                            - ((val + diff.beta) * y_px_per_unit) as f32,
                                    )
                                })
                                .collect();
                            plot_painter.add(egui::Shape::line(
                                screen_ref,
                                egui::Stroke::new(
                                    1.0,
                                    egui::Color32::from_rgba_unmultiplied(148, 163, 184, 120),
                                ),
                            ));
                        }
                    }
                    let diff_tr = Trace1d::new(
                        tr.id.clone(),
                        tr.label.clone(),
                        tr.covariate,
                        diff.ppm,
                        diff.diff_intensities,
                    );
                    let pts = diff_tr.decimate_for_viewport(lo, hi, max_cols);
                    if pts.len() >= 2 {
                        let screen_pts: Vec<egui::Pos2> = pts
                            .into_iter()
                            .map(|(p, val)| {
                                egui::pos2(
                                    ppm_to_screen_x(p),
                                    y_base + v_off_px - (val * y_px_per_unit) as f32,
                                )
                            })
                            .collect();
                        accumulate_polyline_ink_bins(&screen_pts, plot_rect, 4.0, &mut ink_bins);
                        plot_painter
                            .add(egui::Shape::line(screen_pts, egui::Stroke::new(1.3, color)));
                    }
                } else {
                    let pts = tr.decimate_for_viewport(lo, hi, max_cols);
                    if pts.len() >= 2 {
                        let screen_pts: Vec<egui::Pos2> = pts
                            .into_iter()
                            .map(|(p, val)| {
                                egui::pos2(
                                    ppm_to_screen_x(p) + dx_px,
                                    y_base + dy_px + v_off_px - (val * y_px_per_unit) as f32,
                                )
                            })
                            .collect();
                        if state.view_mode != Stack1dViewMode::StackedOffset || stack_ord == 0 {
                            accumulate_polyline_ink_bins(
                                &screen_pts,
                                plot_rect,
                                4.0,
                                &mut ink_bins,
                            );
                        }
                        plot_painter
                            .add(egui::Shape::line(screen_pts, egui::Stroke::new(1.3, color)));
                    }
                    if state.view_mode == Stack1dViewMode::StackedOffset {
                        plot_painter.text(
                            egui::pos2(
                                (plot_rect.right() - 8.0 + dx_px.min(0.0))
                                    .min(plot_rect.right() - 4.0),
                                (y_base + dy_px + v_off_px - 2.0)
                                    .clamp(plot_rect.top() + 8.0, plot_rect.bottom() - 4.0),
                            ),
                            egui::Align2::RIGHT_BOTTOM,
                            &tr.label,
                            egui::FontId::monospace(TYPE_CAPTION_PX),
                            color,
                        );
                    }
                }
            }
        }

        // Optional predicted Spectrum1D overlay (1H or 13C matched to active trace) in mirror/overlay mode
        if pred_matches_active && state.show_predicted_overlay {
            if let Some(ref pred_spec) = state.predicted_overlay_spectrum {
                let pred_pts = sample_spectrum1d_for_viewport(pred_spec, lo, hi, max_cols);
                let pred_max = pred_spec
                    .real
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                    .max(1e-12);
                let pred_col = if paper_white {
                    egui::Color32::from_rgb(13, 148, 136) // U11r: Teal-600 (#0d9488)
                } else {
                    egui::Color32::from_rgb(45, 212, 191) // U11r: Teal-400
                };
                let y_mirror_base = (y_base + 24.0).min(plot_rect.bottom() - 22.0);
                let pred_amp_px = if state.predicted_overlay_mirror {
                    ((plot_rect.bottom() - y_mirror_base - 6.0).max(16.0) as f64) * 0.90
                } else {
                    (plot_rect.height() as f64) * 0.58
                };
                if pred_pts.len() >= 2 {
                    let screen_pred: Vec<egui::Pos2> = pred_pts
                        .into_iter()
                        .map(|(p, val)| {
                            let norm_v = val / pred_max;
                            let sy = if state.predicted_overlay_mirror {
                                y_mirror_base + (norm_v * pred_amp_px) as f32
                            } else {
                                y_base - (norm_v * pred_amp_px) as f32
                            };
                            egui::pos2(ppm_to_screen_x(p), sy)
                        })
                        .collect();
                    if state.predicted_overlay_mirror {
                        accumulate_polyline_ink_bins(
                            &screen_pred,
                            plot_rect,
                            4.0,
                            &mut mirror_bins,
                        );
                    }
                    draw_dashed_polyline(
                        &plot_painter,
                        &screen_pred,
                        egui::Stroke::new(1.35, pred_col),
                        6.0,
                        4.0,
                    );
                }
                let is_rule_based = state.predicted_overlay_is_rule_based;
                if is_rule_based {
                    state.pending_model_load_request = true;
                }
                let badge_txt = if state.predicted_overlay_mirror {
                    format!("{} (Mirror)", state.predicted_overlay_label)
                } else {
                    format!("{} (Overlay)", state.predicted_overlay_label)
                };
                if !state.small_mol_3zone_mode || is_rule_based {
                    // Positioned cleanly above the bottom-left hover cursor readout (`bottom() - 24.0`).
                    let badge_pos = egui::pos2(plot_rect.left() + 8.0, plot_rect.bottom() - 32.0);
                    let badge_col = if is_rule_based {
                        egui::Color32::from_rgb(245, 196, 81)
                    } else {
                        pred_col
                    };
                    let is_narrow = plot_rect.width() <= 520.0;
                    let is_loading = state.model_download_in_flight;
                    let badge_display = if is_rule_based {
                        if is_loading {
                            if is_narrow {
                                "Rule-based (loading…)".to_string()
                            } else {
                                "Rule-based — loading models…".to_string()
                            }
                        } else if is_narrow {
                            "Rule-based (tap to load)".to_string()
                        } else if state.small_mol_3zone_mode {
                            "Rule-based (approx.) — click to load models".to_string()
                        } else {
                            format!("{badge_txt} — click to load models")
                        }
                    } else {
                        badge_txt
                    };
                    let badge_galley = plot_painter.layout_no_wrap(
                        badge_display,
                        egui::FontId::monospace(TYPE_CAPTION_PX),
                        badge_col,
                    );
                    let badge_rect = egui::Rect::from_min_size(
                        egui::pos2(badge_pos.x, badge_pos.y - badge_galley.size().y - 2.0),
                        badge_galley.size() + egui::vec2(8.0, 4.0),
                    );
                    if is_rule_based {
                        plot_painter.rect(
                            badge_rect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(30, 24, 12, 220),
                            egui::Stroke::new(1.0, badge_col),
                            egui::StrokeKind::Inside,
                        );
                    }
                    plot_painter.galley(
                        badge_rect.min + egui::vec2(4.0, 2.0),
                        badge_galley,
                        badge_col,
                    );
                    if is_rule_based && !is_loading {
                        let resp = ui
                            .interact(
                                badge_rect,
                                egui::Id::unique("pred_rule_based_badge"),
                                egui::Sense::click(),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text("Click to load or retry GNN+HOSE NMR models");
                        if resp.clicked() {
                            state.pending_model_retry_request = true;
                        }
                    }
                    overlay_block_rects.push(badge_rect.expand(2.0));
                }
            }
        }

        // Zone 1 Model Fitted Trace & Aligned Residual Difference Overlays (`Spec 24 T30.3`)
        if fit_matches_active
            && state.fitted_trace_ppm.len() == state.fitted_trace_intensities.len()
        {
            let fit_samples: Vec<(f64, f64)> = state
                .fitted_trace_ppm
                .iter()
                .zip(state.fitted_trace_intensities.iter())
                .filter(|(&p, _)| p >= lo && p <= hi)
                .map(|(&p, &v)| (p, v))
                .collect();
            if state.show_fitted_trace && fit_samples.len() >= 2 {
                let fit_col = if paper_white {
                    egui::Color32::from_rgba_unmultiplied(225, 29, 72, 195) // U11r: Coral-rose (#e11d48)
                } else {
                    egui::Color32::from_rgba_unmultiplied(251, 113, 133, 205)
                };
                let fit_pts: Vec<egui::Pos2> = fit_samples
                    .iter()
                    .map(|&(p, v)| {
                        egui::pos2(ppm_to_screen_x(p), y_base - (v * y_px_per_unit) as f32)
                    })
                    .collect();
                accumulate_polyline_ink_bins(&fit_pts, plot_rect, 4.0, &mut ink_bins);
                plot_painter.add(egui::Shape::line(fit_pts, egui::Stroke::new(1.2, fit_col)));
            }
            if state.show_residual_trace
                && state.residual_trace_intensities.len() == state.fitted_trace_ppm.len()
            {
                let res_samples: Vec<(f64, f64)> = state
                    .fitted_trace_ppm
                    .iter()
                    .zip(state.residual_trace_intensities.iter())
                    .filter(|(&p, _)| p >= lo && p <= hi)
                    .map(|(&p, &r)| (p, r))
                    .collect();
                if res_samples.len() >= 2 {
                    let res_base_y = if (plot_rect.bottom() - y_base) >= 48.0 {
                        0.5 * ((y_base + 22.0) + plot_rect.bottom())
                    } else if (plot_rect.bottom() - y_base) >= 34.0 {
                        0.5 * (y_base + plot_rect.bottom())
                    } else {
                        (plot_rect.top() + 26.0).min(y_base - 18.0)
                    };
                    let res_col = if paper_white {
                        egui::Color32::from_rgb(147, 51, 234)
                    } else {
                        egui::Color32::from_rgb(217, 70, 239)
                    };
                    plot_painter.line_segment(
                        [
                            egui::pos2(plot_rect.left(), res_base_y),
                            egui::pos2(plot_rect.right(), res_base_y),
                        ],
                        egui::Stroke::new(
                            0.7,
                            egui::Color32::from_rgba_unmultiplied(148, 163, 184, 120),
                        ),
                    );
                    let res_pts: Vec<egui::Pos2> = res_samples
                        .iter()
                        .map(|&(p, r)| {
                            egui::pos2(ppm_to_screen_x(p), res_base_y - (r * y_px_per_unit) as f32)
                        })
                        .collect();
                    accumulate_polyline_ink_bins(&res_pts, plot_rect, 4.0, &mut residual_bins);
                    plot_painter.add(egui::Shape::line(res_pts, egui::Stroke::new(1.25, res_col)));
                    let (res_pos, res_align) = if plot_rect.bottom() - res_base_y >= 16.0 {
                        (
                            egui::pos2(plot_rect.left() + 6.0, res_base_y + 2.0),
                            egui::Align2::LEFT_TOP,
                        )
                    } else {
                        (
                            egui::pos2(plot_rect.left() + 6.0, res_base_y - 2.0),
                            egui::Align2::LEFT_BOTTOM,
                        )
                    };
                    let res_font = egui::FontId::monospace(TYPE_CAPTION_PX);
                    let res_size = plot_painter
                        .layout_no_wrap("Residual".to_string(), res_font.clone(), res_col)
                        .size();
                    let res_rect = res_align.anchor_size(res_pos, res_size);
                    if plot_rect.contains_rect(res_rect)
                        && !overlay_block_rects.iter().any(|ob| ob.intersects(res_rect))
                    {
                        let drawn_r =
                            plot_painter.text(res_pos, res_align, "Residual", res_font, res_col);
                        overlay_block_rects.push(drawn_r.expand(2.0));
                    }
                }
            }
        }
        for (bi, &(ymin, ymax)) in ink_bins.iter().enumerate() {
            if ymin.is_finite() && ymax.is_finite() && ymax >= ymin {
                let bx0 = plot_rect.left() + (bi as f32) * 4.0;
                let bx1 = (bx0 + 4.0).min(plot_rect.right());
                state.last_spectrum_ink_rects.push(egui::Rect::from_min_max(
                    egui::pos2(bx0, (ymin - 2.0).max(plot_rect.top())),
                    egui::pos2(bx1, (ymax + 2.0).min(plot_rect.bottom())),
                ));
            }
        }
        for (bi, &(ymin, ymax)) in mirror_bins.iter().enumerate() {
            if ymin.is_finite() && ymax.is_finite() && ymax >= ymin {
                let bx0 = plot_rect.left() + (bi as f32) * 4.0;
                let bx1 = (bx0 + 4.0).min(plot_rect.right());
                state
                    .last_predicted_mirror_rects
                    .push(egui::Rect::from_min_max(
                        egui::pos2(bx0, (ymin - 1.5).max(plot_rect.top())),
                        egui::pos2(bx1, (ymax + 1.5).min(plot_rect.bottom())),
                    ));
            }
        }
        for (bi, &(ymin, ymax)) in residual_bins.iter().enumerate() {
            if ymin.is_finite() && ymax.is_finite() && ymax >= ymin {
                let bx0 = plot_rect.left() + (bi as f32) * 4.0;
                let bx1 = (bx0 + 4.0).min(plot_rect.right());
                residual_ink_rects.push(egui::Rect::from_min_max(
                    egui::pos2(bx0, (ymin - 1.5).max(plot_rect.top())),
                    egui::pos2(bx1, (ymax + 1.5).min(plot_rect.bottom())),
                ));
            }
        }
    }

    // Draggable horizontal peak-picking SNR threshold line
    if thr_show && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        let thr_y_live = (y_base
            - (state.picker_min_snr * state.estimated_noise_sigma * y_px_per_unit) as f32)
            .clamp(plot_rect.top() + 8.0, plot_rect.bottom() - 8.0);
        let mut x_cur = plot_rect.left();
        let thr_col = if paper_white {
            egui::Color32::from_rgb(194, 65, 12)
        } else {
            egui::Color32::from_rgb(251, 146, 60)
        };
        while x_cur < plot_rect.right() {
            let x_end = (x_cur + 6.0).min(plot_rect.right());
            plot_painter.line_segment(
                [egui::pos2(x_cur, thr_y_live), egui::pos2(x_end, thr_y_live)],
                egui::Stroke::new(1.3, thr_col),
            );
            x_cur += 10.0;
        }
        plot_painter.text(
            egui::pos2(
                plot_rect.right() - 8.0,
                (thr_y_live - 3.0).max(plot_rect.top() + 14.0),
            ),
            egui::Align2::RIGHT_BOTTOM,
            format!("Threshold SNR ≥ {:.1} (drag)", state.picker_min_snr),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            thr_col,
        );
    }

    // Phase pivot vertical marker (`▲ Pivot`) when in Phase mode or Phase & Baseline tab
    if (state.tool_mode == ToolMode1d::Phase
        || state.selected_inspector_tab == InspectorTab1d::PhaseBaseline)
        && state.phase_pivot_mode == PivotMode1d::AtPpm
    {
        let px = ppm_to_screen_x(state.phase_pivot_ppm);
        if px >= plot_rect.left() && px <= plot_rect.right() {
            let piv_col = if paper_white {
                egui::Color32::from_rgb(180, 83, 9)
            } else {
                egui::Color32::from_rgb(250, 204, 21)
            };
            plot_painter.line_segment(
                [
                    egui::pos2(px, plot_rect.top() + 30.0),
                    egui::pos2(px, plot_rect.bottom()),
                ],
                egui::Stroke::new(1.3, piv_col),
            );
            let tri_y = (y_base + 7.0).min(plot_rect.bottom() - 6.0);
            plot_painter.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(px, tri_y - 5.0),
                    egui::pos2(px - 4.5, tri_y + 3.0),
                    egui::pos2(px + 4.5, tri_y + 3.0),
                ],
                piv_col,
                egui::Stroke::NONE,
            ));
            plot_painter.text(
                egui::pos2(px + 6.0, tri_y - 2.0),
                egui::Align2::LEFT_CENTER,
                format!("Pivot {:.3}", state.phase_pivot_ppm),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                piv_col,
            );
        }
    }

    // Reference mode hover target reticle on nearest peak
    if state.tool_mode == ToolMode1d::Reference {
        if let Some(c_ppm) = state.cursor_ppm {
            if let Some(ref_tr) = state.traces.get(ref_idx) {
                let near_ppm = state.nearest_peak_or_apex_ppm(c_ppm, (span * 0.04).max(0.03));
                let rx = ppm_to_screen_x(near_ppm);
                let ry = (y_base - (ref_tr.sample_at_ppm(near_ppm) * y_px_per_unit) as f32)
                    .clamp(plot_rect.top() + 18.0, y_base);
                plot_painter.circle_stroke(
                    egui::pos2(rx, ry),
                    6.5,
                    egui::Stroke::new(1.6, theme.selected_accent),
                );
            }
        }
    }

    // On-Canvas Picked Peak Leader Ticks & Collision-Avoided Chemical Shift Flags (`place_labels`)
    let mut draw_obstacles = overlay_block_rects.clone();
    draw_obstacles.extend(multiplet_pill_rects.iter().map(|(_, r)| *r));
    // U10r: Reserve precomputed spectrum ink, integral S-curve segment rects, and Lasso caption rect BEFORE peak labels
    draw_obstacles.extend(state.last_spectrum_ink_rects.iter().copied());
    draw_obstacles.extend(state.last_integral_curve_rects.iter().copied());
    if let Some(cap_r) = state.last_lasso_caption_rect {
        draw_obstacles.push(cap_r);
    }
    let placed_peaks = compute_1d_peak_flag_layout(
        &painter,
        state,
        plot_rect,
        (lo, hi),
        (y_base, y_px_per_unit, top_flag_ceil),
        &draw_obstacles,
    );
    state.last_peak_flag_hits.clear();
    for flag in &placed_peaks {
        let Some(pk) = state.picked_peaks.get(flag.p_idx) else {
            continue;
        };
        let is_sel = state.selected_peak_idx == Some(flag.p_idx);
        let (tick_col, txt_col) = if is_sel {
            (theme.selected_accent, theme.selected_accent)
        } else if pk.is_solvent_or_impurity {
            (theme.peak_tick, theme.solvent_text)
        } else {
            (theme.peak_tick, theme.peak_text)
        };
        let rect = flag.rect;
        let stem_top_x = flag.sx.clamp(rect.left() + 3.0, rect.right() - 3.0);
        if flag.apex_y - 2.0 > rect.bottom() + 1.0 {
            let p_bot = egui::pos2(flag.sx, flag.apex_y - 2.0);
            let p_top = egui::pos2(stem_top_x, rect.bottom() + 1.0);
            plot_painter.line_segment(
                [p_bot, p_top],
                egui::Stroke::new(if is_sel { 1.5 } else { 1.0 }, tick_col),
            );
            push_stem_aabbs(p_bot, p_top, &mut state.last_spectrum_ink_rects);
        } else if rect.top() - 1.0 > flag.apex_y + 2.0 {
            let p_bot = egui::pos2(flag.sx, flag.apex_y + 2.0);
            let p_top = egui::pos2(stem_top_x, rect.top() - 1.0);
            plot_painter.line_segment(
                [p_bot, p_top],
                egui::Stroke::new(if is_sel { 1.5 } else { 1.0 }, tick_col),
            );
            push_stem_aabbs(p_bot, p_top, &mut state.last_spectrum_ink_rects);
        }
        plot_painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            &flag.full_lbl,
            egui::FontId::monospace(if is_sel { 11.5 } else { TYPE_CAPTION_PX }),
            txt_col,
        );
        state.last_label_rects.push(rect);
        state.last_peak_flag_hits.push((
            flag.p_idx,
            flag.multiplet_sig_idx,
            rect.expand(6.0),
            flag.del_r,
        ));
    }
    state.last_peak_flag_key = Some(compute_peak_flag_layout_key(
        state,
        plot_rect,
        lo,
        hi,
        y_base,
        y_px_per_unit,
    ));

    // Collect integral value labels to place in a dedicated band BELOW the baseline via `band_offsets_below` (`UI-B4`)
    let mut pending_integral_labels: Vec<(f32, String, egui::Color32, f32)> = Vec::new();

    // On-Canvas Multiplet Header Pills, Recursive J-Splitting Trees & Pedestal S-Curve Integrals
    if state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        for &(mi, pill_rect) in &multiplet_pill_rects {
            let Some(m) = state.detected_multiplets.get(mi) else {
                continue;
            };
            let is_sel = state.selected_multiplet_idx == Some(mi);
            let id_str = multiplet_letter_id(mi);
            let stroke_col = if is_sel {
                theme.selected_accent
            } else {
                theme.multiplet_border
            };
            plot_painter.rect(
                pill_rect,
                3.0,
                theme.multiplet_bg,
                egui::Stroke::new(if is_sel { 1.5 } else { 1.0 }, stroke_col),
                egui::StrokeKind::Inside,
            );
            let js_short = m
                .j_values_hz()
                .into_iter()
                .take(2)
                .map(|j| format!("{j:.1}"))
                .collect::<Vec<_>>()
                .join(",");
            let pill_txt = if !js_short.is_empty() && pill_rect.width() > 110.0 {
                format!(
                    "{id_str} ({}) {:.2} J={js_short}",
                    m.class.as_str(),
                    m.center_ppm
                )
            } else {
                format!("{id_str} ({}) {:.2}", m.class.as_str(), m.center_ppm)
            };
            plot_painter.text(
                pill_rect.center(),
                egui::Align2::CENTER_CENTER,
                pill_txt,
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.multiplet_text,
            );
        }

        for (mi, m) in state.detected_multiplets.iter().enumerate() {
            let m_lo = m.range_ppm.0.min(m.range_ppm.1) - 0.012;
            let m_hi = m.range_ppm.0.max(m.range_ppm.1) + 0.012;
            if m_hi < lo || m_lo > hi {
                continue;
            }
            let x0 = ppm_to_screen_x(m_hi).clamp(plot_rect.left(), plot_rect.right());
            let x1 = ppm_to_screen_x(m_lo).clamp(plot_rect.left(), plot_rect.right());

            if state.show_j_trees
                && !m.couplings.is_empty()
                && m.tree_levels.len() >= 2
                && (span <= 2.2 || state.selected_multiplet_idx == Some(mi))
            {
                let mhz = m.spectrometer_mhz.max(60.0);
                let top_y = multiplet_top_y + 21.0;
                let step_y = 14.0_f32;
                for d in 0..(m.tree_levels.len() - 1) {
                    let parent_lvl = &m.tree_levels[d];
                    let child_lvl = &m.tree_levels[d + 1];
                    let Some(j_hz) = child_lvl.applied_j_hz else {
                        continue;
                    };
                    let n_eq = child_lvl.equivalent_partners.max(1);
                    let y_p = top_y + (d as f32) * step_y;
                    let y_c = top_y + ((d + 1) as f32) * step_y;
                    for &(nu_p, _) in &parent_lvl.nodes_hz {
                        let sx_p = ppm_to_screen_x(nu_p / mhz);
                        for k in 0..=n_eq {
                            let offset_hz = (0.5 * (n_eq as f64) - (k as f64)) * j_hz;
                            let sx_c = ppm_to_screen_x((nu_p + offset_hz) / mhz);
                            plot_painter.line_segment(
                                [egui::pos2(sx_p, y_p), egui::pos2(sx_c, y_c)],
                                egui::Stroke::new(1.15, theme.j_tree_col),
                            );
                        }
                    }
                    if let Some(&(nu_first, _)) = parent_lvl.nodes_hz.first() {
                        let lbl_x = ppm_to_screen_x(nu_first / mhz);
                        let j_txt = format!("J={j_hz:.1}");
                        let j_gal = painter.layout_no_wrap(
                            j_txt.clone(),
                            egui::FontId::monospace(TYPE_CAPTION_PX),
                            theme.j_tree_col,
                        );
                        let j_sz = j_gal.size();
                        let candidates = [
                            egui::pos2(lbl_x, y_p - 1.0),
                            egui::pos2(lbl_x - 20.0, y_p - 1.0),
                            egui::pos2(lbl_x + 20.0, y_p - 1.0),
                            egui::pos2(lbl_x, y_p - 13.0),
                        ];
                        if let Some(chosen) = candidates.into_iter().find(|&pos| {
                            let r = egui::Rect::from_center_size(
                                egui::pos2(pos.x, pos.y - 0.5 * j_sz.y),
                                j_sz + egui::vec2(2.0, 2.0),
                            );
                            r.left() >= plot_rect.left()
                                && r.right() <= plot_rect.right()
                                && r.top() >= plot_rect.top()
                                && r.bottom() <= plot_rect.bottom()
                                && !state.last_label_rects.iter().any(|o| o.intersects(r))
                                && !draw_obstacles.iter().any(|o| o.intersects(r))
                        }) {
                            let j_rect = egui::Rect::from_center_size(
                                egui::pos2(chosen.x, chosen.y - 0.5 * j_sz.y),
                                j_sz,
                            );
                            plot_painter.galley(j_rect.min, j_gal, theme.j_tree_col);
                            state.last_label_rects.push(j_rect);
                        }
                    }
                }
            }

            if state.show_integral_curves && state.roi_regions.is_empty() && (x1 - x0) >= 8.0 {
                if let Some((_, curve_pos)) = precomputed_mult_integrals
                    .iter()
                    .find(|(idx, _)| *idx == mi)
                {
                    plot_painter.add(egui::Shape::line(
                        curve_pos.clone(),
                        egui::Stroke::new(1.2, theme.integral_curve),
                    ));
                }

                if let Some(&h_val) = state.detected_multiplet_integrals.get(mi) {
                    let ped_y = (y_base + 2.5).min(plot_rect.bottom() - 18.0);
                    plot_painter.line_segment(
                        [egui::pos2(x0, ped_y - 3.0), egui::pos2(x0, ped_y)],
                        egui::Stroke::new(1.1, theme.integral_label),
                    );
                    plot_painter.line_segment(
                        [egui::pos2(x0, ped_y), egui::pos2(x1, ped_y)],
                        egui::Stroke::new(1.1, theme.integral_label),
                    );
                    plot_painter.line_segment(
                        [egui::pos2(x1, ped_y - 3.0), egui::pos2(x1, ped_y)],
                        egui::Stroke::new(1.1, theme.integral_label),
                    );
                    if (x1 - x0) >= 12.0 {
                        pending_integral_labels.push((
                            0.5 * (x0 + x1),
                            format!("{h_val:.2}"),
                            theme.integral_label,
                            h_val.abs() as f32,
                        ));
                    }
                }
            }
        }
    }

    // ROI Integral Bracket Overlays + Smooth S-Curves + Clickable Pedestal Labels
    for j in 0..state.roi_regions.len() {
        let (r_lo, r_hi) = state.roi_regions[j].ordered_bounds();
        if r_hi < lo || r_lo > hi {
            continue;
        }
        let x0 = ppm_to_screen_x(r_hi).clamp(plot_rect.left(), plot_rect.right());
        let x1 = ppm_to_screen_x(r_lo).clamp(plot_rect.left(), plot_rect.right());
        if x1 > x0 {
            let is_sel_roi = state.active_integral_popover == Some(j);
            let b_col = if is_sel_roi {
                theme.selected_accent
            } else {
                theme.integral_label
            };
            let by = (y_base + 2.5).min(plot_rect.bottom() - 18.0);
            plot_painter.line_segment(
                [egui::pos2(x0, by - 3.5), egui::pos2(x0, by)],
                egui::Stroke::new(1.4, b_col),
            );
            plot_painter.line_segment(
                [egui::pos2(x0, by), egui::pos2(x1, by)],
                egui::Stroke::new(1.4, b_col),
            );
            plot_painter.line_segment(
                [egui::pos2(x1, by - 3.5), egui::pos2(x1, by)],
                egui::Stroke::new(1.4, b_col),
            );

            let norm_val = state.normalized_roi_integral(j);
            pending_integral_labels.push((
                0.5 * (x0 + x1),
                format!("{norm_val:.2}"),
                b_col,
                norm_val.abs() as f32,
            ));

            if state.show_integral_curves
                && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap
                && (x1 - x0) >= 6.0
            {
                if let Some((_, curve_pos)) =
                    precomputed_roi_integrals.iter().find(|(idx, _)| *idx == j)
                {
                    plot_painter.add(egui::Shape::line(
                        curve_pos.clone(),
                        egui::Stroke::new(1.3, theme.integral_curve),
                    ));
                }
            }
        }
    }

    // Place & draw integral value labels in dedicated band BELOW baseline / pedestals and ABOVE mirror trace (`U10r`)
    if !pending_integral_labels.is_empty() && state.view_mode != Stack1dViewMode::Pseudo2dHeatmap {
        let mut int_candidates = Vec::with_capacity(pending_integral_labels.len());
        let band_start_y = (y_base + 5.0).min(plot_rect.bottom() - 14.0);
        for (cx, txt, _, prio) in &pending_integral_labels {
            let g_size = painter
                .layout_no_wrap(
                    txt.clone(),
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    egui::Color32::WHITE,
                )
                .size();
            let anchor = egui::pos2(*cx, band_start_y);
            let mut offsets = band_offsets_below(anchor, band_start_y, 0.0, g_size.y, 2);
            let row0_y = offsets[0].y;
            let dx_sm = 0.55 * g_size.x + 3.0;
            let dx_lg = 0.95 * g_size.x + 4.0;
            offsets.push(egui::vec2(-dx_sm, row0_y));
            offsets.push(egui::vec2(dx_sm, row0_y));
            if let Some(row1_off) = offsets.get(1).copied() {
                offsets.push(egui::vec2(-dx_sm, row1_off.y));
                offsets.push(egui::vec2(dx_sm, row1_off.y));
            }
            offsets.push(egui::vec2(-dx_lg, row0_y));
            offsets.push(egui::vec2(dx_lg, row0_y));
            int_candidates.push(LabelCandidate {
                anchor,
                size: g_size,
                priority: *prio,
                offsets,
            });
        }
        let mut int_obstacles = state.last_label_rects.clone();
        int_obstacles.extend(draw_obstacles.iter().copied());
        int_obstacles.extend(state.last_predicted_mirror_rects.iter().copied());
        int_obstacles.extend(residual_ink_rects.iter().copied());
        let int_bounds = egui::Rect::from_min_max(
            egui::pos2(plot_rect.left() + 2.0, band_start_y),
            egui::pos2(plot_rect.right() - 2.0, plot_rect.bottom()),
        );
        let placed_ints = place_labels(&int_candidates, &int_obstacles, int_bounds, 2.0);
        for ((_, txt, col, _), maybe_r) in pending_integral_labels.into_iter().zip(placed_ints) {
            if let Some(rect) = maybe_r {
                plot_painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    txt,
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    col,
                );
                state.last_label_rects.push(rect);
                state.last_integral_label_rects.push(rect);
            }
        }
    }

    // Active drag rubber-band preview for Integrate [I], Multiplet [M], or Region Lasso [L]
    for (drag_start, band_col) in [
        (state.active_roi_drag_start_ppm, theme.integral_curve),
        (
            state.active_multiplet_drag_start_ppm,
            theme.multiplet_border,
        ),
        (
            state.active_lasso_drag_start_ppm,
            egui::Color32::from_rgb(14, 165, 233),
        ),
    ] {
        if let (Some(start_ppm), Some(cur_pos)) = (drag_start, resp.interact_pointer_pos()) {
            let cur_ppm = screen_x_to_ppm(cur_pos.x, lo, hi);
            let x0 =
                ppm_to_screen_x(start_ppm.max(cur_ppm)).clamp(plot_rect.left(), plot_rect.right());
            let x1 =
                ppm_to_screen_x(start_ppm.min(cur_ppm)).clamp(plot_rect.left(), plot_rect.right());
            plot_painter.rect(
                egui::Rect::from_min_max(
                    egui::pos2(x0, plot_rect.top()),
                    egui::pos2(x1, plot_rect.bottom()),
                ),
                2.0,
                egui::Color32::from_rgba_unmultiplied(band_col.r(), band_col.g(), band_col.b(), 32),
                egui::Stroke::new(1.4, band_col),
                egui::StrokeKind::Inside,
            );
        }
    }

    // U4: Briefly highlight recently refined signal window after Refine
    if let Some((sig_i, ref mut exp_t)) = state.recently_refined_signal {
        let now_s = ui.input(|i| i.time);
        if exp_t.is_infinite() {
            *exp_t = now_s + 2.5;
        }
        if now_s <= *exp_t {
            if let Some(sig) = state.fitted_signals.get(sig_i) {
                let sx0 = ppm_to_screen_x(sig.hi_ppm).clamp(plot_rect.left(), plot_rect.right());
                let sx1 = ppm_to_screen_x(sig.lo_ppm).clamp(plot_rect.left(), plot_rect.right());
                if (sx1 - sx0) >= 2.0 {
                    let frac = ((*exp_t - now_s) / 2.5).clamp(0.15, 1.0) as f32;
                    let hl_col = egui::Color32::from_rgb(16, 185, 129);
                    plot_painter.rect(
                        egui::Rect::from_min_max(
                            egui::pos2(sx0, plot_rect.top()),
                            egui::pos2(sx1, plot_rect.bottom()),
                        ),
                        2.0,
                        egui::Color32::from_rgba_unmultiplied(16, 185, 129, (34.0 * frac) as u8),
                        egui::Stroke::new(1.6, hl_col),
                        egui::StrokeKind::Inside,
                    );
                }
            }
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(80));
        } else {
            state.recently_refined_signal = None;
        }
    }

    // Committed T30.6 UI region lasso overlay band
    if let Some(ref sel) = state.active_region_selection {
        let sx0 = ppm_to_screen_x(sel.hi_ppm).clamp(plot_rect.left(), plot_rect.right());
        let sx1 = ppm_to_screen_x(sel.lo_ppm).clamp(plot_rect.left(), plot_rect.right());
        if (sx1 - sx0) >= 2.0 && sel.hi_ppm >= lo && sel.lo_ppm <= hi {
            let lasso_col = egui::Color32::from_rgb(14, 165, 233);
            plot_painter.rect(
                egui::Rect::from_min_max(
                    egui::pos2(sx0, plot_rect.top()),
                    egui::pos2(sx1, plot_rect.bottom()),
                ),
                2.0,
                egui::Color32::from_rgba_unmultiplied(14, 165, 233, 24),
                egui::Stroke::new(1.2, lasso_col),
                egui::StrokeKind::Inside,
            );
            if let Some((cap_pos, cap_txt, cap_col, _)) = precomputed_lasso_caption {
                plot_painter.text(
                    cap_pos,
                    egui::Align2::LEFT_TOP,
                    cap_txt,
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    cap_col,
                );
            }
        }
    }

    // Active 2-Click Zoom Anchor OR Click-Drag Horizontal Zoom Band + Live Δδ / Δν Caliper Pill
    let zoom_band: Option<(f64, Option<f64>, bool)> =
        if let (Some(s_ppm), Some(s_pos), Some(c_pos)) = (
            state.active_zoom_drag_start_ppm,
            state.active_zoom_drag_start_pos,
            resp.interact_pointer_pos(),
        ) {
            if (c_pos.x - s_pos.x).abs() >= 6.0 {
                Some((s_ppm, Some(screen_x_to_ppm(c_pos.x, lo, hi)), true))
            } else {
                state
                    .zoom_anchor_ppm
                    .map(|p1| (p1, state.cursor_ppm, false))
            }
        } else {
            state
                .zoom_anchor_ppm
                .map(|p1| (p1, state.cursor_ppm, false))
        };

    if let Some((p1, maybe_p2, is_drag)) = zoom_band {
        let sx1 = ppm_to_screen_x(p1).clamp(plot_rect.left(), plot_rect.right());
        let z_col = if paper_white {
            egui::Color32::from_rgb(2, 132, 199)
        } else {
            egui::Color32::from_rgb(250, 204, 21)
        };
        plot_painter.line_segment(
            [
                egui::pos2(sx1, plot_rect.top()),
                egui::pos2(sx1, plot_rect.bottom()),
            ],
            egui::Stroke::new(1.7, z_col),
        );
        if let Some(p2) = maybe_p2 {
            let sx2 = ppm_to_screen_x(p2).clamp(plot_rect.left(), plot_rect.right());
            let bx0 = sx1.min(sx2);
            let bx1 = sx1.max(sx2);
            if bx1 > bx0 {
                plot_painter.rect(
                    egui::Rect::from_min_max(
                        egui::pos2(bx0, plot_rect.top()),
                        egui::pos2(bx1, plot_rect.bottom()),
                    ),
                    2.0,
                    egui::Color32::from_rgba_unmultiplied(z_col.r(), z_col.g(), z_col.b(), 30),
                    egui::Stroke::new(1.3, z_col),
                    egui::StrokeKind::Inside,
                );
            }
            let dp = (p2 - p1).abs();
            let dhz = dp * state.active_obs_mhz();
            let hint = if is_drag {
                "Release to zoom"
            } else {
                "Click 2nd point to zoom · Esc/Right-click cancel"
            };
            let z_txt =
                format!("{p1:.3} -> {p2:.3} ppm  (Δδ = {dp:.4} ppm | Δν = {dhz:.2} Hz)  · {hint}");
            let galley = painter.layout_no_wrap(
                z_txt,
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_title,
            );
            let z_rect = egui::Rect::from_min_size(
                egui::pos2(
                    (plot_rect.center().x - 0.5 * (galley.size().x + 12.0))
                        .max(plot_rect.left() + 8.0),
                    plot_rect.bottom() - 28.0,
                ),
                galley.size() + egui::vec2(12.0, 6.0),
            );
            plot_painter.rect(
                z_rect,
                4.0,
                theme.card_bg,
                egui::Stroke::new(1.0, z_col),
                egui::StrokeKind::Inside,
            );
            plot_painter.galley(z_rect.min + egui::vec2(6.0, 3.0), galley, theme.card_title);
        }
    }

    // Crosshair Cursor & Live Bottom-Left Readout (`d ppm, Hz, intensity, S/N`)
    if let Some(c_ppm) = state.cursor_ppm {
        let cx = ppm_to_screen_x(c_ppm);
        if cx >= plot_rect.left() && cx <= plot_rect.right() && !in_overlay_card {
            plot_painter.line_segment(
                [
                    egui::pos2(cx, plot_rect.top()),
                    egui::pos2(cx, plot_rect.bottom()),
                ],
                egui::Stroke::new(1.0, theme.crosshair_line),
            );
            let obs_mhz = state.active_obs_mhz();
            let val = state
                .traces
                .get(ref_idx)
                .map(|tr| tr.sample_at_ppm(c_ppm))
                .unwrap_or(0.0);
            let snr = val.abs() / state.estimated_noise_sigma.max(1e-12);
            let c_clean = clean_zero(c_ppm, 5e-5);
            let hud = format!(
                "δ = {c_clean:.4} ppm  |  ν = {:.1} Hz  |  I = {val:.3e}  |  S/N = {snr:.1}",
                clean_zero(c_clean * obs_mhz, 0.05)
            );
            let galley = painter.layout_no_wrap(
                hud,
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_body,
            );
            let hud_rect = egui::Rect::from_min_size(
                egui::pos2(plot_rect.left() + 6.0, plot_rect.bottom() - 24.0),
                galley.size() + egui::vec2(10.0, 4.0),
            );
            if zoom_band.is_none() {
                plot_painter.rect(
                    hud_rect,
                    3.0,
                    theme.card_bg,
                    egui::Stroke::new(1.0, theme.card_border),
                    egui::StrokeKind::Inside,
                );
                plot_painter.galley(hud_rect.min + egui::vec2(5.0, 2.0), galley, theme.card_body);
            }
        }
    }

    // Render inline corner plot legend (`Measured / Fitted / Residual / Predicted`, `U11`)
    if let Some(lr) = inline_legend_rect {
        plot_painter.rect(
            lr,
            4.0,
            theme.card_bg,
            egui::Stroke::new(1.0, theme.card_border),
            egui::StrokeKind::Inside,
        );
        let meas_col = state
            .traces
            .get(ref_idx)
            .map(|t| theme.trace_color(ref_idx, t.color_rgba))
            .unwrap_or(theme.card_body);
        let fit_col = if paper_white {
            egui::Color32::from_rgb(225, 29, 72)
        } else {
            egui::Color32::from_rgb(251, 113, 133)
        };
        let res_col = if paper_white {
            egui::Color32::from_rgb(147, 51, 234)
        } else {
            egui::Color32::from_rgb(217, 70, 239)
        };
        let pred_col = if paper_white {
            egui::Color32::from_rgb(13, 148, 136)
        } else {
            egui::Color32::from_rgb(45, 212, 191)
        };
        let primary_lbl = if active_is_pred {
            if active_is_13c {
                "Predicted 13C"
            } else {
                "Predicted"
            }
        } else if active_is_13c {
            "Measured 13C"
        } else {
            "Measured"
        };
        let mut entries: Vec<(&str, egui::Color32, bool, bool, f32)> = vec![(
            primary_lbl,
            meas_col,
            state.show_measured_trace,
            false,
            2.0_f32,
        )];
        if !active_is_13c || fit_matches_active {
            entries.push((
                "Fitted",
                fit_col,
                state.show_fitted_trace && fit_matches_active,
                false,
                1.3_f32,
            ));
            entries.push((
                "Residual",
                res_col,
                state.show_residual_trace && fit_matches_active,
                false,
                1.6_f32,
            ));
        }
        if !active_is_13c || pred_matches_active {
            entries.push((
                "Predicted",
                pred_col,
                state.show_predicted_overlay && pred_matches_active,
                true,
                1.6_f32,
            ));
        }
        for (idx, (lbl, col, active, is_dashed, sw_w)) in entries.into_iter().enumerate() {
            let cy = lr.top() + 12.0 + (idx as f32) * 15.5;
            let sw_col = if active {
                col
            } else {
                egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 85)
            };
            let tx_col = if active {
                theme.card_body
            } else {
                theme.card_muted
            };
            if is_dashed {
                plot_painter.line_segment(
                    [
                        egui::pos2(lr.left() + 8.0, cy),
                        egui::pos2(lr.left() + 14.0, cy),
                    ],
                    egui::Stroke::new(sw_w, sw_col),
                );
                plot_painter.line_segment(
                    [
                        egui::pos2(lr.left() + 18.0, cy),
                        egui::pos2(lr.left() + 24.0, cy),
                    ],
                    egui::Stroke::new(sw_w, sw_col),
                );
            } else {
                plot_painter.line_segment(
                    [
                        egui::pos2(lr.left() + 8.0, cy),
                        egui::pos2(lr.left() + 24.0, cy),
                    ],
                    egui::Stroke::new(sw_w, sw_col),
                );
            }
            plot_painter.text(
                egui::pos2(lr.left() + 30.0, cy),
                egui::Align2::LEFT_CENTER,
                lbl,
                egui::FontId::monospace(TYPE_CAPTION_PX),
                tx_col,
            );
        }
    }

    // Render Floating On-Canvas Cards (Parameters Top-Right, Journal Summary Top-Left, Phase HUD Top-Center)
    if let Some((r, is_open)) = params_card_rect {
        plot_painter.rect(
            r,
            4.0,
            theme.card_bg,
            egui::Stroke::new(1.0, theme.card_border),
            egui::StrokeKind::Inside,
        );
        if is_open {
            let Some(ref_tr) = state.traces.get(ref_idx) else {
                return;
            };
            let mhz = state.active_obs_mhz();
            let nuc_str = state.active_nucleus().as_str().to_string();
            let solv = ref_tr
                .raw_spec
                .as_ref()
                .and_then(|s| s.0.solvent.clone())
                .unwrap_or_else(|| state.solvent_choice.clone());
            let pts = ref_tr.len();
            let sw_ppm = (g_hi_raw - g_lo_raw).max(0.1);
            let sw_hz = sw_ppm * mhz;
            let hz_pt = sw_hz / (pts.max(1) as f64);

            plot_painter.text(
                egui::pos2(r.left() + 7.0, r.top() + 4.0),
                egui::Align2::LEFT_TOP,
                "Parameters",
                egui::FontId::proportional(TYPE_CAPTION_PX),
                theme.card_title,
            );
            plot_painter.text(
                egui::pos2(r.right() - 10.5, r.top() + 4.0),
                egui::Align2::CENTER_TOP,
                "×",
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_muted,
            );
            let rows = [
                ("Nucleus", nuc_str),
                ("Freq", format!("{mhz:.2} MHz")),
                ("Solvent", solv),
                ("Points", format!("{pts}")),
                ("SW", format!("{sw_hz:.0} Hz ({sw_ppm:.1} ppm)")),
                ("Res", format!("{hz_pt:.2} Hz/pt")),
            ];
            for (ri, (k, v)) in rows.iter().enumerate() {
                let ry = r.top() + 22.0 + (ri as f32) * 14.0;
                plot_painter.text(
                    egui::pos2(r.left() + 7.0, ry),
                    egui::Align2::LEFT_TOP,
                    *k,
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    theme.card_muted,
                );
                plot_painter.text(
                    egui::pos2(r.right() - 7.0, ry),
                    egui::Align2::RIGHT_TOP,
                    v,
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    theme.card_body,
                );
            }
        } else {
            plot_painter.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                "Params",
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_title,
            );
        }
    }

    if let Some((r, is_open)) = journal_card_rect {
        plot_painter.rect(
            r,
            4.0,
            theme.card_bg,
            egui::Stroke::new(1.0, theme.card_border),
            egui::StrokeKind::Inside,
        );
        if is_open {
            plot_painter.text(
                egui::pos2(r.left() + 7.0, r.top() + 4.0),
                egui::Align2::LEFT_TOP,
                "Multiplets",
                egui::FontId::proportional(TYPE_CAPTION_PX),
                theme.card_title,
            );
            let mut bx = r.left() + 74.0;
            for (st, lbl) in [
                (PublicationStyle::Acs, "ACS"),
                (PublicationStyle::Joc, "JOC"),
                (PublicationStyle::Rsc, "RSC"),
                (PublicationStyle::Nature, "Nat"),
            ] {
                let br = egui::Rect::from_min_size(
                    egui::pos2(bx, r.top() + 3.0),
                    egui::vec2(32.0, 16.0),
                );
                let sel = state.journal_style == st;
                if sel {
                    plot_painter.rect_filled(br, 2.5, theme.selected_accent);
                }
                plot_painter.text(
                    br.center(),
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    if sel {
                        egui::Color32::WHITE
                    } else {
                        theme.card_muted
                    },
                );
                bx += 34.0;
            }
            let copy_r = egui::Rect::from_min_size(
                egui::pos2(r.right() - 62.0, r.top() + 3.0),
                egui::vec2(40.0, 16.0),
            );
            plot_painter.rect_stroke(
                copy_r,
                2.5,
                egui::Stroke::new(1.0, theme.card_border),
                egui::StrokeKind::Inside,
            );
            plot_painter.text(
                copy_r.center(),
                egui::Align2::CENTER_CENTER,
                "Copy",
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_title,
            );
            plot_painter.text(
                egui::pos2(r.right() - 10.5, r.top() + 4.0),
                egui::Align2::CENTER_TOP,
                "×",
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_muted,
            );

            let job = egui::text::LayoutJob::simple(
                state.formatted_journal_report.clone(),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_body,
                r.width() - 14.0,
            );
            let rep_galley = painter.layout_job(job);
            let clip_rep = plot_painter.with_clip_rect(egui::Rect::from_min_max(
                egui::pos2(r.left() + 6.0, r.top() + 22.0),
                egui::pos2(r.right() - 6.0, r.bottom() - 4.0),
            ));
            clip_rep.galley(
                egui::pos2(r.left() + 7.0, r.top() + 22.0),
                rep_galley,
                theme.card_body,
            );
        } else {
            plot_painter.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                "Report",
                egui::FontId::monospace(TYPE_CAPTION_PX),
                theme.card_title,
            );
        }
    }

    if let Some((r, b_auto, b_zero, b_done)) = phase_hud_rect {
        plot_painter.rect(
            r,
            4.0,
            theme.card_bg,
            egui::Stroke::new(1.2, theme.selected_accent),
            egui::StrokeKind::Inside,
        );
        plot_painter.text(
            egui::pos2(r.left() + 8.0, r.center().y),
            egui::Align2::LEFT_CENTER,
            format!(
                "PH0 {:+.1}° · PH1 {:+.1}° · Piv {:.2}",
                state.phc0_deg, state.phc1_deg, state.phase_pivot_ppm
            ),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            theme.card_title,
        );
        for (br, lbl, accent) in [
            (b_auto, "Auto-Phase", false),
            (b_zero, "Zero", false),
            (b_done, "Done", true),
        ] {
            if accent {
                plot_painter.rect_filled(br, 3.0, theme.selected_accent);
            } else {
                plot_painter.rect_stroke(
                    br,
                    3.0,
                    egui::Stroke::new(1.0, theme.card_border),
                    egui::StrokeKind::Inside,
                );
            }
            plot_painter.text(
                br.center(),
                egui::Align2::CENTER_CENTER,
                lbl,
                egui::FontId::monospace(TYPE_CAPTION_PX),
                if accent {
                    egui::Color32::WHITE
                } else {
                    theme.card_title
                },
            );
        }
    }

    // Bottom NMR Chemical Shift Ruler with Major + Minor Ticks & `"f1 (ppm)"` Title
    painter.rect_stroke(
        plot_rect,
        0.0,
        egui::Stroke::new(1.0, theme.plot_border),
        egui::StrokeKind::Inside,
    );
    let axis_y = plot_rect.bottom();
    let minor_step = tick_step / 5.0;
    let first_minor = (lo / minor_step).ceil() as i64;
    let last_minor = (hi / minor_step).floor() as i64;
    if (last_minor - first_minor) <= 250 {
        for mk in first_minor..=last_minor {
            let mp = (mk as f64) * minor_step;
            let sx = ppm_to_screen_x(mp);
            if sx >= plot_rect.left() && sx <= plot_rect.right() {
                painter.line_segment(
                    [egui::pos2(sx, axis_y), egui::pos2(sx, axis_y + 2.5)],
                    egui::Stroke::new(1.0, theme.ruler_stroke),
                );
            }
        }
    }
    for k in first_tick..=last_tick {
        let p = clean_zero((k as f64) * tick_step, 1e-9);
        let sx = ppm_to_screen_x(p);
        if sx >= plot_rect.left() && sx <= plot_rect.right() {
            painter.line_segment(
                [egui::pos2(sx, axis_y), egui::pos2(sx, axis_y + 5.0)],
                egui::Stroke::new(1.2, theme.ruler_stroke),
            );
            if sx > plot_rect.left() + 20.0 && sx < plot_rect.right() - 62.0 {
                painter.text(
                    egui::pos2(sx, axis_y + 6.0),
                    egui::Align2::CENTER_TOP,
                    if span <= 0.8 {
                        format!("{p:.3}")
                    } else {
                        format!("{p:.2}")
                    },
                    egui::FontId::monospace(TYPE_CAPTION_PX),
                    theme.ruler_text,
                );
            }
        }
    }
    painter.text(
        egui::pos2(plot_rect.right() - 2.0, axis_y + 6.0),
        egui::Align2::RIGHT_TOP,
        "f1 (ppm)",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        theme.ruler_text,
    );

    // 34 px Full-Spectrum Overview Minimap Strip
    let mm_painter = painter.with_clip_rect(minimap_rect);
    mm_painter.rect(
        minimap_rect,
        3.0,
        theme.minimap_bg,
        egui::Stroke::new(1.0, theme.plot_border),
        egui::StrokeKind::Inside,
    );
    if let Some(ref_tr) = state.traces.get(ref_idx) {
        let mm_cols = (minimap_rect.width().ceil() as usize).clamp(48, 512);
        let mm_pts = ref_tr.decimate_for_viewport(g_lo, g_hi, mm_cols);
        let mm_ceil = ref_tr.max_abs_effective().max(1e-12);
        if mm_pts.len() >= 2 {
            let mm_base = minimap_rect.top() + minimap_rect.height() * 0.84;
            let mm_scale = (minimap_rect.height() as f64 * 0.72) / mm_ceil;
            let line_pts: Vec<egui::Pos2> = mm_pts
                .into_iter()
                .map(|(p, v)| {
                    let x =
                        minimap_rect.left() + (((g_hi - p) / g_span) as f32) * minimap_rect.width();
                    let y = (mm_base - (v * mm_scale) as f32)
                        .clamp(minimap_rect.top() + 2.0, minimap_rect.bottom() - 2.0);
                    egui::pos2(x, y)
                })
                .collect();
            mm_painter.add(egui::Shape::line(
                line_pts,
                egui::Stroke::new(1.0, theme.minimap_trace),
            ));
        }
    }

    let vx0 = (minimap_rect.left() + (((g_hi - hi) / g_span) as f32) * minimap_rect.width())
        .clamp(minimap_rect.left(), minimap_rect.right());
    let vx1 = (minimap_rect.left() + (((g_hi - lo) / g_span) as f32) * minimap_rect.width())
        .clamp(minimap_rect.left(), minimap_rect.right());
    let win_x0 = vx0.min(vx1);
    let win_x1 = vx0.max(vx1).max(win_x0 + 4.0);
    if win_x0 > minimap_rect.left() {
        mm_painter.rect_filled(
            egui::Rect::from_min_max(minimap_rect.min, egui::pos2(win_x0, minimap_rect.bottom())),
            0.0,
            theme.minimap_shade,
        );
    }
    if win_x1 < minimap_rect.right() {
        mm_painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(win_x1, minimap_rect.top()), minimap_rect.max),
            0.0,
            theme.minimap_shade,
        );
    }
    mm_painter.rect(
        egui::Rect::from_min_max(
            egui::pos2(win_x0, minimap_rect.top() + 1.0),
            egui::pos2(win_x1, minimap_rect.bottom() - 1.0),
        ),
        2.0,
        egui::Color32::from_rgba_unmultiplied(
            theme.selected_accent.r(),
            theme.selected_accent.g(),
            theme.selected_accent.b(),
            28,
        ),
        egui::Stroke::new(1.4, theme.selected_accent),
        egui::StrokeKind::Inside,
    );

    // Floating Popover 1: Click-Peak Chemical Shift Reference (`ToolMode1d::Reference`)
    if let Some(mut pop) = state.active_ref_popover.clone() {
        let px = ppm_to_screen_x(pop.observed_ppm).clamp(
            plot_rect.left() + 20.0,
            (plot_rect.right() - 290.0).max(plot_rect.left() + 8.0),
        );
        let py = (plot_rect.top() + 56.0).min(plot_rect.bottom() - 90.0);
        let mut commit_tgt: Option<f64> = None;
        let mut close_pop = false;
        egui::Window::new("stack1d_ref_peak_popover")
            .id(egui::Id::unique("stack1d_ref_peak_popover_win"))
            .title_bar(false)
            .resizable(false)
            .fixed_pos(egui::pos2(px, py))
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Observed: {:.4} ppm  ->", pop.observed_ppm));
                    ui.label("Target δ:");
                    ui.add(
                        egui::DragValue::new(&mut pop.target_ppm)
                            .speed(0.005)
                            .fixed_decimals(4)
                            .suffix(" ppm"),
                    );
                    if ui.button("Apply").clicked() {
                        commit_tgt = Some(pop.target_ppm);
                    }
                    if ui.small_button("×").clicked() {
                        close_pop = true;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let presets: &[(&str, f64)] = match state.active_nucleus() {
                        Nucleus1D::C13 => &[
                            ("TMS 0.00", 0.00),
                            ("CDCl3 77.16", 77.16),
                            ("DMSO 39.52", 39.52),
                            ("CD3OD 49.00", 49.00),
                        ],
                        _ => &[
                            ("TMS 0.00", 0.00),
                            ("CDCl3 7.26", 7.26),
                            ("DMSO-d6 2.50", 2.50),
                            ("D2O 4.79", 4.79),
                            ("CD3OD 3.31", 3.31),
                            ("CD3CN 1.94", 1.94),
                        ],
                    };
                    for &(lbl, tgt) in presets {
                        if ui.small_button(lbl).clicked() {
                            commit_tgt = Some(tgt);
                        }
                    }
                });
            });
        if let Some(tgt) = commit_tgt {
            state.reference_peak_at_ppm(pop.observed_ppm, tgt);
        } else if close_pop {
            state.active_ref_popover = None;
        } else {
            state.active_ref_popover = Some(pop);
        }
    }

    // Floating Popover 2: Click-Integral Normalize / Split / Delete
    if let Some(ri) = state.active_integral_popover {
        if let Some(roi) = state.roi_regions.get(ri).cloned() {
            let (r_lo, r_hi) = roi.ordered_bounds();
            let mid_x = ppm_to_screen_x(0.5 * (r_lo + r_hi)).clamp(
                plot_rect.left() + 12.0,
                (plot_rect.right() - 320.0).max(plot_rect.left() + 8.0),
            );
            let pop_y = (y_base - 58.0).clamp(plot_rect.top() + 30.0, plot_rect.bottom() - 64.0);
            let mut norm_to: Option<f64> = None;
            let mut do_split = false;
            let mut do_delete = false;
            let mut do_close = false;
            egui::Window::new("stack1d_integral_popover")
                .id(egui::Id::unique("stack1d_integral_popover_win"))
                .title_bar(false)
                .resizable(false)
                .fixed_pos(egui::pos2(mid_x, pop_y))
                .show(ui.ctx(), |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(format!("Integral {}:", roi.label));
                        for (lbl, nh) in [
                            ("1H", 1.0),
                            ("2H", 2.0),
                            ("3H", 3.0),
                            ("6H", 6.0),
                            ("9H", 9.0),
                        ] {
                            if ui.small_button(lbl).clicked() {
                                norm_to = Some(nh);
                            }
                        }
                        ui.add(
                            egui::DragValue::new(&mut state.custom_integral_norm_input)
                                .range(0.01..=500.0)
                                .speed(0.1)
                                .fixed_decimals(2)
                                .suffix(" H"),
                        );
                        if ui.small_button("Set").clicked() {
                            norm_to = Some(state.custom_integral_norm_input);
                        }
                        ui.separator();
                        if ui.small_button("Split").clicked() {
                            do_split = true;
                        }
                        if ui.small_button("Delete").clicked() {
                            do_delete = true;
                        }
                        if ui.small_button("×").clicked() {
                            do_close = true;
                        }
                    });
                });
            if let Some(nh) = norm_to {
                state.normalize_roi_integral_to(ri, nh);
                state.active_integral_popover = None;
            } else if do_split {
                state.split_roi_integral_at_midpoint(ri);
            } else if do_delete {
                if ri < state.roi_regions.len() {
                    state.push_undo_snapshot("Delete 1D integral");
                    state.roi_regions.remove(ri);
                }
                state.active_integral_popover = None;
            } else if do_close {
                state.active_integral_popover = None;
            }
        } else {
            state.active_integral_popover = None;
        }
    }
}

fn octet_auto_assign_signature(assign: &nmr_core::chem_assign::AutoAssign1DResult) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(assign.nucleus.as_bytes());
    mix(&assign.spectrometer_mhz.to_bits().to_le_bytes());
    mix(assign.solvent.as_bytes());
    mix(&assign.matched_count.to_le_bytes());
    mix(&assign.total_cost.to_bits().to_le_bytes());
    mix(&assign.assignments.len().to_le_bytes());
    for entry in &assign.assignments {
        mix(&entry.group_idx.to_le_bytes());
        mix(&[u8::from(entry.locked)]);
        let pk_idx = entry.peak_idx.unwrap_or(usize::MAX);
        mix(&pk_idx.to_le_bytes());
        mix(&entry.confidence.to_bits().to_le_bytes());
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_total_area_and_reference_peak_normalization() {
        let n = 2001usize;
        let ppm: Vec<f64> = (0..n).map(|i| 10.0 - (i as f64) * 0.005).collect();

        let mut y1 = vec![0.0_f64; n];
        add_lorentzian(&mut y1, &ppm, 7.20, 0.02, 2.0);
        add_lorentzian(&mut y1, &ppm, 1.50, 0.02, 1.0);

        let y2: Vec<f64> = y1.iter().map(|&v| v * 3.75).collect();
        let y3_locked: Vec<f64> = y1.iter().map(|&v| v * 5.0).collect();

        let t1 = Trace1d::new("s1", "S1", 0.0, ppm.clone(), y1);
        let t2 = Trace1d::new("s2", "S2", 1.0, ppm.clone(), y2);
        let mut t3 = Trace1d::new("s3", "S3_locked", 2.0, ppm.clone(), y3_locked);
        t3.locked = true;

        let mut traces = vec![t1, t2, t3];
        normalize_traces(&mut traces, NormalizationMode::TotalArea);

        let area_1 = integrate_trace_region_f64(&traces[0], 0.0, 10.0, false);
        let area_2 = integrate_trace_region_f64(&traces[1], 0.0, 10.0, false);
        assert!((area_1 - 1.0).abs() < 1e-12, "area_1 = {area_1}");
        assert!((area_2 - 1.0).abs() < 1e-12, "area_2 = {area_2}");
        for idx in 0..n {
            assert!(
                (traces[0].effective_intensity(idx) - traces[1].effective_intensity(idx)).abs()
                    < 1e-12
            );
        }
        // Locked trace must remain strictly untouched (scale == 1.0)
        assert_eq!(traces[2].scale, 1.0);

        // Reference peak-height normalization on [1.30, 1.70] ppm (including negative prior `scale = -2.0`)
        traces[0].scale = -2.0;
        normalize_traces(
            &mut traces,
            NormalizationMode::ReferencePeakHeight {
                ppm_min: 1.30,
                ppm_max: 1.70,
            },
        );
        let apex_1 = traces[0].sample_at_ppm(1.50);
        let apex_2 = traces[1].sample_at_ppm(1.50);
        assert!((apex_1 - 1.0).abs() < 1e-12, "apex_1 = {apex_1}");
        assert!((apex_2 - 1.0).abs() < 1e-12, "apex_2 = {apex_2}");

        // Out-of-bounds empty region preserves prior negative scale untouched
        traces[0].scale = -2.0;
        normalize_traces(
            &mut traces,
            NormalizationMode::ReferencePeakHeight {
                ppm_min: 25.0,
                ppm_max: 30.0,
            },
        );
        assert_eq!(traces[0].scale, -2.0);
        normalize_traces(
            &mut traces,
            NormalizationMode::ReferencePeakHeight {
                ppm_min: 1.30,
                ppm_max: 1.70,
            },
        );
        assert!((traces[0].sample_at_ppm(1.50) - 1.0).abs() < 1e-12);

        // Verify `trace_signature_hash` invalidates when fresh traces of equal length (`gen=1, scale=1`) are swapped in
        let s_a = Stack1dState::with_traces(vec![Trace1d::new(
            "fresh_a",
            "A",
            0.0,
            ppm.clone(),
            vec![1.0; n],
        )]);
        let s_b = Stack1dState::with_traces(vec![Trace1d::new(
            "fresh_b",
            "B",
            0.0,
            ppm.clone(),
            vec![1.0; n],
        )]);
        assert_ne!(s_a.trace_signature_hash(), s_b.trace_signature_hash());

        // Reference region-integral normalization on [1.30, 1.70] ppm
        normalize_traces(
            &mut traces,
            NormalizationMode::ReferenceRegionIntegral {
                ppm_min: 1.30,
                ppm_max: 1.70,
            },
        );
        let ref_int_1 = integrate_trace_region_f64(&traces[0], 1.30, 1.70, false);
        let ref_int_2 = integrate_trace_region_f64(&traces[1], 1.30, 1.70, false);
        assert!((ref_int_1 - 1.0).abs() < 1e-12);
        assert!((ref_int_2 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_difference_spectrum_least_squares_alpha_estimation() {
        let n = 4001usize;
        let ppm: Vec<f64> = (0..n).map(|i| 9.0 - (i as f64) * 0.002).collect();

        // Reference matrix spectrum: large co-solute peak at 1.25 ppm + scaffold peak at 3.50 ppm
        let mut y_ref = vec![0.0_f64; n];
        add_lorentzian(&mut y_ref, &ppm, 1.25, 0.014, 4.0);
        add_lorentzian(&mut y_ref, &ppm, 3.50, 0.016, 2.5);

        // 1. Machine-precision (< 1e-14) OLS recovery when analyte peak has Gaussian support (zero wing in [1.05, 1.45])
        let true_alpha = 0.635_f64;
        let y_gauss_analyte: Vec<f64> = ppm
            .iter()
            .map(|&p| 120.0 * (-((p - 7.45) / 0.012).powi(2)).exp())
            .collect();
        let y_gauss_sample: Vec<f64> = y_ref
            .iter()
            .zip(&y_gauss_analyte)
            .map(|(&r, &a)| true_alpha * r + a)
            .collect();

        let tr_ref = Trace1d::new("ref", "S_ref", 0.0, ppm.clone(), y_ref.clone());
        let tr_gauss_smp = Trace1d::new("gsmp", "S_gauss_sample", 1.0, ppm.clone(), y_gauss_sample);
        let gdiff = compute_difference_trace(
            &tr_gauss_smp,
            &tr_ref,
            DifferenceAlphaMode::LeastSquaresRegion {
                ppm_min: 1.05,
                ppm_max: 1.45,
                fit_intercept: false,
            },
            1.0,
        );
        assert!(
            (gdiff.alpha - true_alpha).abs() < 1e-14,
            "exact OLS alpha = {}, expected {true_alpha}",
            gdiff.alpha
        );
        let gdiff_tr = Trace1d::new("gdiff", "GDiff", 1.0, gdiff.ppm, gdiff.diff_intensities);
        assert!(integrate_trace_abs_region_f64(&gdiff_tr, 1.05, 1.45) < 1e-13);

        // 2. Realistic Lorentzian sample (where algebraic 1/dx^2 Cauchy wing at dx = 6.2 ppm is ~2.2e-5 of 4.0 = 99.9994% cancellation)
        let mut y_sample: Vec<f64> = y_ref.iter().map(|&v| true_alpha * v).collect();
        let mut y_analyte_only = vec![0.0_f64; n];
        add_lorentzian(&mut y_analyte_only, &ppm, 7.45, 0.012, 1.2);
        for (s, &a) in y_sample.iter_mut().zip(&y_analyte_only) {
            *s += a;
        }
        let tr_smp = Trace1d::new("smp", "S_sample", 1.0, ppm.clone(), y_sample);

        let diff = compute_difference_trace(
            &tr_smp,
            &tr_ref,
            DifferenceAlphaMode::LeastSquaresRegion {
                ppm_min: 1.05,
                ppm_max: 1.45,
                fit_intercept: false,
            },
            1.0,
        );
        assert!(
            (diff.alpha - true_alpha).abs() < 1e-6,
            "recovered alpha = {}, expected {true_alpha}",
            diff.alpha
        );

        let diff_tr = Trace1d::new("diff", "Diff", 1.0, diff.ppm, diff.diff_intensities);
        let residual_matrix_area = integrate_trace_abs_region_f64(&diff_tr, 1.05, 1.45);
        assert!(
            residual_matrix_area < 3e-5,
            "matrix residual area = {residual_matrix_area}"
        );

        let analyte_ref = Trace1d::new("ana", "Analyte", 1.0, ppm, y_analyte_only);
        let expected_area = integrate_trace_region_f64(&analyte_ref, 7.20, 7.70, false);
        let diff_analyte_area = integrate_trace_region_f64(&diff_tr, 7.20, 7.70, false);
        assert!(
            (diff_analyte_area - expected_area).abs() < 1e-5,
            "diff_analyte_area = {diff_analyte_area} vs {expected_area}"
        );
        println!(
            "W1_METRIC_JSON:{{\"task\":\"T14.3\",\"kind\":\"t14_3_difference_ols\",\"gauss_alpha_err\":{:.3e},\"lorentz_alpha_err\":{:.3e},\"residual_matrix_area\":{:.3e},\"analyte_area_err\":{:.3e}}}",
            (gdiff.alpha - true_alpha).abs(),
            (diff.alpha - true_alpha).abs(),
            residual_matrix_area,
            (diff_analyte_area - expected_area).abs()
        );
    }

    #[test]
    fn test_fft_interval_regional_and_multi_interval_alignment() {
        // 1. Verify FFT / IFFT roundtrip precision (< 1e-12)
        let mut buf: Vec<(f64, f64)> = (0..64)
            .map(|k| ((0.3 * k as f64).sin(), (0.17 * k as f64).cos()))
            .collect();
        let orig = buf.clone();
        fft_radix2_in_place(&mut buf, false);
        fft_radix2_in_place(&mut buf, true);
        for (a, b) in buf.iter().zip(&orig) {
            assert!((a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12);
        }

        // 2. Multi-interval correlation-shifting alignment with opposite regional pH shifts (+0.032 ppm and -0.024 ppm)
        let n = 4096usize;
        let ppm: Vec<f64> = (0..n)
            .map(|i| 9.0 - (i as f64) * (8.0 / (n - 1) as f64))
            .collect();

        let mut y_ref = vec![0.0_f64; n];
        add_lorentzian(&mut y_ref, &ppm, 7.500, 0.016, 1.5);
        add_lorentzian(&mut y_ref, &ppm, 3.200, 0.016, 1.2);

        let drift_ar = 0.032_f64; // shifted downfield to 7.532 ppm
        let drift_al = -0.024_f64; // shifted upfield to 3.176 ppm
        let mut y_drifted = vec![0.0_f64; n];
        add_lorentzian(&mut y_drifted, &ppm, 7.500 + drift_ar, 0.016, 1.5);
        add_lorentzian(&mut y_drifted, &ppm, 3.200 + drift_al, 0.016, 1.2);

        let mut traces = vec![
            Trace1d::new("ref", "Ref", 0.0, ppm.clone(), y_ref),
            Trace1d::new("tgt", "Drifted", 1.0, ppm.clone(), y_drifted.clone()),
        ];

        let intervals = vec![
            AlignmentInterval::new(7.20, 7.80, 0.08),
            AlignmentInterval::new(2.90, 3.50, 0.08),
        ];

        let recs =
            align_traces_interval_fft(&mut traces, 0, &intervals, AlignmentScope::LocalIntervals);
        assert_eq!(recs.len(), 2);
        let ar_err = (recs[0].shift_ppm - (-drift_ar)).abs();
        let al_err = (recs[1].shift_ppm - (-drift_al)).abs();
        assert!(
            ar_err < 1e-3,
            "Ar shift_ppm = {}, expected {}",
            recs[0].shift_ppm,
            -drift_ar
        );
        assert!(
            al_err < 1e-3,
            "Aliph shift_ppm = {}, expected {}",
            recs[1].shift_ppm,
            -drift_al
        );
        assert!(recs[0].correlation > 0.999);
        assert!(recs[1].correlation > 0.999);

        // Verify aligned peak maxima now sit directly at 7.500 ppm and 3.200 ppm
        assert!(traces[1].sample_at_ppm(7.500) > 0.98 * traces[0].sample_at_ppm(7.500));
        assert!(traces[1].sample_at_ppm(3.200) > 0.98 * traces[0].sample_at_ppm(3.200));

        // 3. Global shift mode from single reference region
        let mut y_global_drift = vec![0.0_f64; n];
        add_lorentzian(&mut y_global_drift, &ppm, 7.500 - 0.0185, 0.016, 1.5);
        add_lorentzian(&mut y_global_drift, &ppm, 3.200 - 0.0185, 0.016, 1.2);
        let mut global_traces = vec![
            traces[0].clone(),
            Trace1d::new("glob", "GlobalDrift", 2.0, ppm, y_global_drift),
        ];
        let grecs = align_traces_interval_fft(
            &mut global_traces,
            0,
            &intervals[..1],
            AlignmentScope::GlobalShiftFromRegion,
        );
        assert_eq!(grecs.len(), 1);
        let glob_err = (global_traces[1].shift_offset_ppm - 0.0185).abs();
        assert!(
            glob_err < 1e-3,
            "shift_offset_ppm = {}",
            global_traces[1].shift_offset_ppm
        );
        println!(
            "W1_METRIC_JSON:{{\"task\":\"T14.3\",\"kind\":\"t14_3_interval_fft_align\",\"ar_shift_err_ppm\":{:.3e},\"aliph_shift_err_ppm\":{:.3e},\"global_shift_err_ppm\":{:.3e},\"min_corr\":{:.6}}}",
            ar_err,
            al_err,
            glob_err,
            recs[0].correlation.min(recs[1].correlation)
        );
    }

    #[test]
    fn test_roi_integration_accuracy_and_tsv_matrix_export() {
        // Exact analytical integration check against f(x) = 2*x + 1 on [1.25, 3.75]:
        // Integral = [x^2 + x]_{1.25}^{3.75} = (14.0625 + 3.75) - (1.5625 + 1.25) = 15.0
        let ppm_asc: Vec<f64> = (0..=500).map(|i| (i as f64) * 0.01).collect();
        let y_lin: Vec<f64> = ppm_asc.iter().map(|&x| 2.0 * x + 1.0).collect();
        let tr_lin = Trace1d::new("lin", "Linear", 0.0, ppm_asc, y_lin);
        let exact_int = integrate_trace_region_f64(&tr_lin, 1.253, 3.747, false);
        let analytic = (3.747_f64.powi(2) + 3.747) - (1.253_f64.powi(2) + 1.253);
        assert!(
            (exact_int - analytic).abs() < 1e-12,
            "exact_int = {exact_int}, analytic = {analytic}"
        );

        // Kinetics ROI matrix & TSV formatting check
        let (traces, rois) = build_kinetics_demo_traces();
        let mut state = Stack1dState::with_traces(traces);
        state.roi_regions = rois;
        let tsv = state.export_roi_tsv();

        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(
            lines[0],
            "trace_id\tcovariate\tarea_region_1\tarea_region_2\tnormalized_ratio"
        );
        assert_eq!(lines.len(), 9); // header + 8 timepoints

        let mat = state.evaluate_roi_matrix();
        // At t = 0 min, product conversion ratio ~ 0.0; at t = 100 min, 1 - exp(-4.2) ~ 0.985
        assert!(mat.rows[0].normalized_ratio < 0.01);
        assert!(mat.rows[7].normalized_ratio > 0.97 && mat.rows[7].normalized_ratio <= 1.0);
        for w in mat.rows.windows(2) {
            assert!(
                w[1].normalized_ratio > w[0].normalized_ratio,
                "Product conversion must increase monotonically over time"
            );
        }
        println!(
            "W1_METRIC_JSON:{{\"task\":\"T14.3\",\"kind\":\"t14_3_kinetics_roi_matrix\",\"quadrature_err\":{:.3e},\"n_traces\":{},\"conv_t0\":{:.6},\"conv_t100\":{:.6}}}",
            (exact_int - analytic).abs(),
            mat.rows.len(),
            mat.rows[0].normalized_ratio,
            mat.rows[7].normalized_ratio
        );
    }

    #[test]
    fn test_lod_pyramid_preserves_sharp_apices_across_32x64k_traces() {
        let n_pts = 65_536usize;
        let ppm: Vec<f64> = (0..n_pts)
            .map(|i| 12.0 - (i as f64) * (13.0 / (n_pts - 1) as f64))
            .collect();

        let mut base_y = vec![0.0_f64; n_pts];
        base_y[12_345] = 42.5; // 1-point razor-sharp positive singlet
        base_y[44_321] = -19.25; // 1-point inverted DEPT-135 CH2 singlet

        let traces: Vec<Trace1d> = (0..32)
            .map(|k| {
                Trace1d::new(
                    format!("t{k}"),
                    format!("Trace {k}"),
                    k as f64,
                    ppm.clone(),
                    base_y.clone(),
                )
            })
            .collect();

        for tr in &traces {
            let decimated = tr.decimate_for_viewport(-1.0, 12.0, 512);
            assert!(decimated.len() <= 2050);
            let max_v = decimated
                .iter()
                .fold(f64::NEG_INFINITY, |m, &(_, v)| m.max(v));
            let min_v = decimated.iter().fold(f64::INFINITY, |m, &(_, v)| m.min(v));
            assert!((max_v - 42.5).abs() < 1e-12);
            assert!((min_v - (-19.25)).abs() < 1e-12);
        }

        // Also check Pseudo-2D RGBA synthesis & SVG export hygiene
        let state = Stack1dState::with_traces(traces[..4].to_vec());
        let rgba = synthesize_pseudo2d_rgba(&state.traces, -1.0, 12.0, 256, 64, 0.01, 0.8, false);
        assert_eq!(rgba.len(), 256 * 64 * 4);

        let svg = export_stack1d_svg(&state, 800, 400);
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Chemical Shift δ (ppm)"));
    }

    #[test]
    fn test_headless_egui_render_all_4_view_modes() {
        let egui_ctx = egui::Context::default();
        let mut state = Stack1dState::default();

        // 1. Empty state frame
        let mut out0 = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
            render_stack1d_panel(ui, &mut state);
        });
        out0.textures_delta.clear();

        // 2. Populate kinetics demo and render across all 4 display modes + TSV preview + crosshair
        let (traces, rois) = build_kinetics_demo_traces();
        state.traces = traces;
        state.roi_regions = rois;
        state.fit_full_ppm_bounds();
        state.show_tsv_preview = true;
        state.show_scaled_ref_overlay = true;

        for mode in Stack1dViewMode::ALL {
            state.view_mode = mode;
            state.cursor_ppm = Some(7.22);
            let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
                render_stack1d_panel(ui, &mut state);
            });
            out.textures_delta.clear();
        }
        assert!(state.last_exported_tsv.is_some());
        println!(
            "W1_METRIC_JSON:{{\"task\":\"T14.3\",\"kind\":\"t14_3_headless_gui\",\"view_modes_rendered\":{},\"lod_32x64k_ok\":true}}",
            Stack1dViewMode::ALL.len()
        );
    }

    #[test]
    fn test_user_spectrum1d_live_phase_and_multiplet_journal_report() {
        let mut state = Stack1dState::default();
        let (demo_traces, _) = build_kinetics_demo_traces();
        state.traces = demo_traces;
        assert!(state.traces.iter().all(|t| t.is_demo));

        // Build a synthetic 500 MHz 1H Spectrum1D with an aromatic doublet (7.40 ppm, J = 8.0 Hz) + methyl singlet (1.25 ppm)
        let n = 4096usize;
        let axis = AxisPpm::from_bounds("1H", n, 9.0, 0.0, 500.0);
        let ppm: Vec<f64> = (0..n).map(|i| axis.index_to_ppm(i as f64)).collect();
        let mut y = vec![0.0_f64; n];
        let dj = 8.0 / 500.0;
        add_lorentzian(&mut y, &ppm, 7.40 + 0.5 * dj, 0.004, 1.0);
        add_lorentzian(&mut y, &ppm, 7.40 - 0.5 * dj, 0.004, 1.0);
        add_lorentzian(&mut y, &ppm, 1.25, 0.004, 3.0);
        let mut spec = Spectrum1D::new("ibuprofen_test", Experiment1DKind::Proton1D, axis, y, None);
        spec.solvent = Some("CDCl3".to_string());

        state.target_total_protons = 5.0;
        state.load_user_spectra(vec![spec]);

        // Demo traces were replaced cleanly by the real user spectrum (with calm drawer-closed default per `UI-B4`)
        assert_eq!(state.traces.len(), 1);
        assert!(!state.traces[0].is_demo);
        assert!(!state.show_1d_analysis_drawer);
        assert!(state.detected_multiplets.len() >= 2);
        assert!(state.formatted_journal_report.contains("NMR (500 MHz"));

        // Live phase adjustment + auto-phase recovery
        state.phc0_deg = 35.0;
        state.apply_live_phase_to_active_trace();
        state.auto_phase_active_trace();
        state.journal_style = PublicationStyle::Nature;
        state.reformat_journal_report();
        assert!(state.formatted_journal_report.contains("500 MHz"));
    }

    #[test]
    fn test_peak_and_multiplet_click_zoom_and_auto_y_gain() {
        let n = 4096usize;
        let axis = AxisPpm::from_bounds("1H", n, 9.0, 0.0, 500.0);
        let ppm: Vec<f64> = (0..n).map(|i| axis.index_to_ppm(i as f64)).collect();
        let mut y = vec![0.0_f64; n];
        // Giant methyl singlet (area 30) at 1.20 ppm + weak aromatic doublet (area 1 each) at 7.80 ppm
        let dj = 8.0 / 500.0;
        add_lorentzian(&mut y, &ppm, 7.80 + 0.5 * dj, 0.004, 1.0);
        add_lorentzian(&mut y, &ppm, 7.80 - 0.5 * dj, 0.004, 1.0);
        add_lorentzian(&mut y, &ppm, 1.20, 0.004, 30.0);
        let spec = Spectrum1D::new(
            "dynamic_range_1d",
            Experiment1DKind::Proton1D,
            axis,
            y,
            None,
        );

        let mut state = Stack1dState::default();
        state.load_user_spectra(vec![spec]);
        assert!(state.picked_peaks.len() >= 3);
        assert!(state.detected_multiplets.len() >= 2);
        assert!((state.y_gain - 1.0).abs() < 1e-9);

        // 1. Click weak aromatic peak (~7.808 ppm) -> zooms to [pk - 0.12, pk + 0.12] and boosts y_gain >> 10x!
        let ar_pk_idx = state
            .picked_peaks
            .iter()
            .position(|p| (p.ppm - 7.80).abs() < 0.05)
            .expect("aromatic peak picked");
        let ar_ppm = state.picked_peaks[ar_pk_idx].ppm;
        state.zoom_to_peak(ar_pk_idx);
        assert_eq!(state.selected_peak_idx, Some(ar_pk_idx));
        assert!((state.view_ppm_min - (ar_ppm - 0.12)).abs() < 1e-6);
        assert!((state.view_ppm_max - (ar_ppm + 0.12)).abs() < 1e-6);
        assert!(
            state.y_gain > 15.0,
            "expected y_gain boosted for weak aromatic peak, got {}",
            state.y_gain
        );
        assert_eq!(state.zoom_history.len(), 1);

        // 2. Click aromatic multiplet row -> zooms around multiplet range + auto-fits y_gain
        let ar_mult_idx = state
            .detected_multiplets
            .iter()
            .position(|m| (m.center_ppm - 7.80).abs() < 0.05)
            .expect("aromatic multiplet detected");
        state.zoom_to_multiplet(ar_mult_idx);
        assert_eq!(state.selected_multiplet_idx, Some(ar_mult_idx));
        assert!(state.view_ppm_min > 7.60 && state.view_ppm_max < 8.00);
        assert!(state.y_gain > 15.0);

        // Quick 2H integral normalization on aromatic doublet makes aliphatic singlet ~30H
        state.normalize_multiplet_integral_to(ar_mult_idx, 2.0);
        assert!((state.detected_multiplet_integrals[ar_mult_idx] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_two_click_zoom_history_and_undo_redo() {
        let (traces, _) = build_kinetics_demo_traces();
        let mut state = Stack1dState::with_traces(traces);
        let full_lo = state.view_ppm_min;
        let full_hi = state.view_ppm_max;

        // 1st click sets zoom_anchor_ppm without changing view bounds
        assert!(!state.handle_canvas_zoom_click(7.80));
        assert_eq!(state.zoom_anchor_ppm, Some(7.80));
        assert!((state.view_ppm_min - full_lo).abs() < 1e-9);
        assert!((state.view_ppm_max - full_hi).abs() < 1e-9);

        // Esc / cancel clears anchor cleanly
        state.cancel_zoom_anchor();
        assert!(state.zoom_anchor_ppm.is_none());

        // 1st click -> 2nd click zooms to [7.10, 7.80] and records full bounds in zoom_history
        assert!(!state.handle_canvas_zoom_click(7.80));
        assert!(state.handle_canvas_zoom_click(7.10));
        assert!(state.zoom_anchor_ppm.is_none());
        assert!((state.view_ppm_min - 7.10).abs() < 1e-9);
        assert!((state.view_ppm_max - 7.80).abs() < 1e-9);
        assert_eq!(state.zoom_history.len(), 1);

        // Undo restores full bounds; Redo re-applies [7.10, 7.80]
        assert!(state.undo_zoom());
        assert!((state.view_ppm_min - full_lo).abs() < 1e-9);
        assert!((state.view_ppm_max - full_hi).abs() < 1e-9);
        assert!(state.redo_zoom());
        assert!((state.view_ppm_min - 7.10).abs() < 1e-9);
        assert!((state.view_ppm_max - 7.80).abs() < 1e-9);
    }

    #[test]
    fn test_plain_vertical_scroll_scales_y_gain_without_changing_ppm_bounds() {
        let (traces, _) = build_kinetics_demo_traces();
        let mut state = Stack1dState::with_traces(traces);
        state.push_zoom_window(7.10, 7.80);
        let lo_before = state.view_ppm_min;
        let hi_before = state.view_ppm_max;
        let base_before = state.baseline_y_frac;

        // Plain scroll up increases y_gain well past 250x up toward 100,000x while keeping ppm bounds identical
        for _ in 0..40 {
            state.apply_vertical_scroll_gain(120.0, false);
        }
        assert!(
            state.y_gain > 1_000.0 && state.y_gain <= 100_000.0,
            "y_gain = {}",
            state.y_gain
        );
        assert_eq!(state.view_ppm_min, lo_before);
        assert_eq!(state.view_ppm_max, hi_before);
        assert_eq!(state.baseline_y_frac, base_before);

        // Shift + Scroll adjusts baseline_y_frac without changing ppm bounds or y_gain
        let gain_locked = state.y_gain;
        state.apply_vertical_scroll_gain(60.0, true);
        assert!(state.baseline_y_frac < base_before);
        assert_eq!(state.y_gain, gain_locked);
        assert_eq!(state.view_ppm_min, lo_before);
        assert_eq!(state.view_ppm_max, hi_before);
    }

    #[test]
    fn test_single_peak_chemical_shift_referencing_shifts_trace_peaks_and_multiplets() {
        let n = 4096usize;
        let axis = AxisPpm::from_bounds("1H", n, 9.0, -0.5, 500.0);
        let ppm: Vec<f64> = (0..n).map(|i| axis.index_to_ppm(i as f64)).collect();
        let mut y = vec![0.0_f64; n];
        // Uncalibrated TMS sitting at +0.140 ppm and CDCl3 residual at 7.400 ppm (+0.14 ppm offset)
        let dj = 7.5 / 500.0;
        add_lorentzian(&mut y, &ppm, 7.400, 0.004, 1.0);
        add_lorentzian(&mut y, &ppm, 4.260 + 0.5 * dj, 0.004, 2.0);
        add_lorentzian(&mut y, &ppm, 4.260 - 0.5 * dj, 0.004, 2.0);
        add_lorentzian(&mut y, &ppm, 0.140, 0.004, 3.0);
        let mut spec = Spectrum1D::new("uncal_1h", Experiment1DKind::Proton1D, axis, y, None);
        spec.solvent = Some("CDCl3".to_string());

        let mut state = Stack1dState::default();
        state.load_user_spectra(vec![spec]);

        let tms_idx = state
            .picked_peaks
            .iter()
            .position(|p| (p.ppm - 0.140).abs() < 0.01)
            .expect("uncalibrated TMS peak");
        state.reference_selected_peak_to_ppm(tms_idx, 0.000);

        // Verify TMS is now at 0.000 ppm, CDCl3 residual is at 7.260 ppm (annotated as CDCl3!), and doublet is at 4.120 ppm
        let new_tms = state
            .picked_peaks
            .iter()
            .find(|p| p.ppm.abs() < 0.005)
            .expect("referenced TMS at 0.00 ppm");
        assert!(new_tms.is_solvent_or_impurity);

        let cdcl3_pk = state
            .picked_peaks
            .iter()
            .find(|p| (p.ppm - 7.260).abs() < 0.01)
            .expect("CDCl3 peak at 7.26 ppm");
        assert!(cdcl3_pk.is_solvent_or_impurity);
        assert!(cdcl3_pk.note.contains("CDCl3"));

        let dbl = state
            .detected_multiplets
            .iter()
            .find(|m| (m.center_ppm - 4.120).abs() < 0.01)
            .expect("doublet shifted to 4.120 ppm");
        assert_eq!(dbl.class.as_str(), "d");

        // Exercise headless egui rendering across all 4 bottom-dock tabs + threshold bar + J-trees
        let egui_ctx = egui::Context::default();
        state.show_threshold_bar = true;
        state.zoom_anchor_ppm = Some(4.20);
        state.cursor_ppm = Some(4.05);
        for tab in [
            InspectorTab1d::Peaks,
            InspectorTab1d::Multiplets,
            InspectorTab1d::Integrals,
            InspectorTab1d::PhaseBaseline,
            InspectorTab1d::MultiTraceStack,
        ] {
            state.selected_inspector_tab = tab;
            let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
                render_stack1d_panel(ui, &mut state);
            });
            out.textures_delta.clear();
        }
    }

    #[test]
    fn test_live_mouse_drag_phase_math() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        assert!((state.active_obs_mhz() - 600.0).abs() < 1e-6);
        assert!(state.picked_peaks.len() >= 18);

        state.select_tool_mode(ToolMode1d::Phase);
        state.phase_pivot_ppm = 2.35;
        let orig_apex = state.traces[0].sample_at_ppm(2.35);
        let orig_far = state.traces[0].sample_at_ppm(8.03);

        // Apply +90° PH0 -> absorption singlet at pivot becomes dispersive (near-zero at center)
        state.apply_drag_phase_delta(90.0, 0.0);
        assert!((state.phc0_deg - 90.0).abs() < 1e-9);
        assert!(state.traces[0].sample_at_ppm(2.35).abs() < 0.25 * orig_apex.abs());

        // Restore PH0 to 0°, then apply PH1 = +120° around pivot 2.35 ppm:
        // peak AT pivot (2.35 ppm) remains unchanged while distant aromatic (8.03 ppm) rotates!
        state.apply_drag_phase_delta(-90.0, 120.0);
        assert!(state.phc0_deg.abs() < 1e-9);
        assert!((state.phc1_deg - 120.0).abs() < 1e-9);
        let piv_after = state.traces[0].sample_at_ppm(2.35);
        let far_after = state.traces[0].sample_at_ppm(8.03);
        assert!(
            (piv_after - orig_apex).abs() < 0.05 * orig_apex.abs(),
            "pivot peak must stay stationary under PH1"
        );
        assert!((far_after - orig_far).abs() > 0.05 * orig_far.abs());

        // Auto-phase recovers pure positive absorption
        state.auto_phase_active_trace();
        assert!(state.phc0_deg.abs() < 1e-9 && state.phc1_deg.abs() < 1e-9);
    }

    #[test]
    fn test_click_peak_reference_at_ppm() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        state.select_tool_mode(ToolMode1d::Reference);

        // Snap near the acetyl singlet (2.350 ppm) and shift it to 2.500 ppm (+0.150 ppm)
        let snapped = state.nearest_peak_or_apex_ppm(2.342, 0.03);
        assert!((snapped - 2.350).abs() < 0.005);
        state.reference_peak_at_ppm(snapped, 2.500);

        let new_acetyl = state.nearest_peak_or_apex_ppm(2.500, 0.02);
        assert!((new_acetyl - 2.500).abs() < 0.003);
        let shifted_tms = state.nearest_peak_or_apex_ppm(0.150, 0.02);
        assert!((shifted_tms - 0.150).abs() < 0.004);
    }

    #[test]
    fn test_drag_to_integrate_normalization_and_split() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        state.select_tool_mode(ToolMode1d::IntegrateRoi);

        // 1st drag across quartet (-OCH2-, 2H at 4.36 ppm) defaults to 1.00 before calibration
        let r_q = state
            .add_integral_region_drag(4.44, 4.28)
            .expect("quartet ROI");
        // 2nd drag across acetyl singlet (-COCH3, 3H at 2.35 ppm)
        let r_s = state
            .add_integral_region_drag(2.42, 2.28)
            .expect("singlet ROI");
        assert!((state.normalized_roi_integral(r_q) - 1.0).abs() < 1e-6);

        // Calibrate quartet to 2.00 H -> acetyl singlet scales to ~3.00 H!
        state.normalize_roi_integral_to(r_q, 2.0);
        assert!((state.normalized_roi_integral(r_q) - 2.0).abs() < 1e-6);
        let acetyl_h = state.normalized_roi_integral(r_s);
        assert!(
            (acetyl_h - 3.0).abs() < 0.15,
            "expected ~3.00 H on acetyl singlet, got {acetyl_h}"
        );

        // Drag across adjacent aromatic H-5 (7.31) + H-3 (7.10) and split at valley
        let r_pair = state
            .add_integral_region_drag(7.38, 7.03)
            .expect("pair ROI");
        let n_before = state.roi_regions.len();
        assert!(state.split_roi_integral_at_midpoint(r_pair));
        assert_eq!(state.roi_regions.len(), n_before + 1);
    }

    #[test]
    fn test_drag_to_multiplet_and_paper_white_workbook_bridge() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        state.detected_multiplets.clear();
        state.detected_multiplet_integrals.clear();
        state.select_tool_mode(ToolMode1d::Multiplet);

        // Drag across H-6 aromatic dd around 8.03 ppm (J = 7.9, 1.7 Hz)
        let mi = state
            .analyze_multiplet_in_region(8.08, 7.98)
            .expect("dd multiplet analyzed");
        assert_eq!(state.detected_multiplets[mi].class.as_str(), "dd");
        let js = state.detected_multiplets[mi].j_values_hz();
        assert_eq!(js.len(), 2);
        assert!((js[0] - 7.9).abs() < 0.35 && (js[1] - 1.7).abs() < 0.35);
        assert!(state.formatted_journal_report.contains("dd"));

        // Verify zero-conflict workbook bridge (`ferric_wb_cfg`) in both Paper White & Dark Oscilloscope
        let egui_ctx = egui::Context::default();
        for (in_wb, paper_w, tool) in [
            (true, true, ToolMode1d::Zoom),
            (true, false, ToolMode1d::Phase),
            (true, true, ToolMode1d::Reference),
            (true, true, ToolMode1d::IntegrateRoi),
            (true, true, ToolMode1d::PeakPick),
        ] {
            state.select_tool_mode(tool);
            if tool == ToolMode1d::Reference {
                state.active_ref_popover = Some(RefPeakPopoverState {
                    observed_ppm: 7.260,
                    target_ppm: 7.260,
                });
            }
            let mut out = egui_ctx.run_ui(egui::RawInput::default(), |ui| {
                ui.ctx().data_mut(|d| {
                    d.insert_temp::<(bool, bool)>(
                        egui::Id::unique("ferric_wb_cfg"),
                        (in_wb, paper_w),
                    );
                });
                render_stack1d_panel(ui, &mut state);
            });
            out.textures_delta.clear();
        }
    }

    #[test]
    fn test_manual_1d_peak_add_move_snap_label_and_delete() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        state.picked_peaks.clear();

        // 1. Manual peak add with snap-to-apex near acetyl singlet (2.350 ppm)
        let idx_snap = state
            .add_manual_peak_at_or_near_ppm(2.362, true)
            .expect("snapped manual 1D peak");
        assert!((state.picked_peaks[idx_snap].ppm - 2.350).abs() < 0.005);
        state.picked_peaks[idx_snap].note = "Ac-CH3".to_string();

        // 2. Manual peak add at exact cursor (5.550 ppm)
        let idx_exact = state
            .add_manual_peak_at_or_near_ppm(5.550, false)
            .expect("exact manual 1D peak");
        assert!((state.picked_peaks[idx_exact].ppm - 5.550).abs() < 1e-4);

        // 3. Drag-move the Ac-CH3 peak to 2.365 ppm -> preserves label & updates selected_peak_idx
        let ac_pos = state
            .picked_peaks
            .iter()
            .position(|p| p.note == "Ac-CH3")
            .expect("Ac-CH3 peak present");
        let new_pos = state
            .move_picked_peak_to_ppm(ac_pos, 2.365)
            .expect("moved 1D peak");
        assert!((state.picked_peaks[new_pos].ppm - 2.365).abs() < 1e-4);
        assert_eq!(state.picked_peaks[new_pos].note, "Ac-CH3");
        assert_eq!(state.selected_peak_idx, Some(new_pos));

        // 4. Snap moved peak back to true parabolic apex (~2.350 ppm)
        let snapped_pos = state
            .snap_picked_peak_to_apex(new_pos)
            .expect("re-snapped 1D peak");
        assert!((state.picked_peaks[snapped_pos].ppm - 2.350).abs() < 0.005);
        assert_eq!(state.picked_peaks[snapped_pos].note, "Ac-CH3");

        // 5. Delete exact peak and verify remaining count
        let exact_pos = state
            .picked_peaks
            .iter()
            .position(|p| (p.ppm - 5.550).abs() < 1e-3)
            .expect("5.550 ppm peak present");
        assert!(state.delete_picked_peak(exact_pos));
        assert_eq!(state.picked_peaks.len(), 1);
        assert_eq!(state.picked_peaks[0].note, "Ac-CH3");
    }

    #[test]
    fn test_apply_single_key_tool_and_no_raw_key_hijack() {
        let mut empty = Stack1dState::default();
        assert!(!empty.apply_single_key_tool('p'));

        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        assert_eq!(state.tool_mode, ToolMode1d::Zoom);

        // Raw Key::P inside render_stack1d_panel must NOT hijack tool_mode (ChordDispatcher owns it)
        let egui_ctx = egui::Context::default();
        let raw_p = egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::P,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut out = egui_ctx.run_ui(raw_p, |ui| {
            render_stack1d_panel(ui, &mut state);
        });
        out.textures_delta.clear();
        assert_eq!(state.tool_mode, ToolMode1d::Zoom);

        for (ch, expected) in [
            ('h', ToolMode1d::Pan),
            ('p', ToolMode1d::Phase),
            ('r', ToolMode1d::Reference),
            ('i', ToolMode1d::IntegrateRoi),
            ('m', ToolMode1d::Multiplet),
            ('k', ToolMode1d::PeakPick),
        ] {
            assert!(state.apply_single_key_tool(ch));
            assert_eq!(state.tool_mode, expected);
        }
        assert!(!state.apply_single_key_tool('x'));
    }

    #[test]
    fn test_1h_wide_sweep_default_signal_zoom_and_full_sweep_history() {
        let n = 8192usize;
        let axis = AxisPpm::from_bounds("1H", n, 150.0, -50.0, 600.0);
        let ppm: Vec<f64> = (0..n).map(|i| axis.index_to_ppm(i as f64)).collect();
        let mut y = vec![0.0_f64; n];
        add_lorentzian(&mut y, &ppm, 7.60, 0.03, 2.0);
        add_lorentzian(&mut y, &ppm, 1.25, 0.03, 3.0);
        let spec = Spectrum1D::new("wide_1h", Experiment1DKind::Proton1D, axis, y, None);
        let tr = Trace1d::from_spectrum1d("wide_1h", 0.0, spec);

        let mut state = Stack1dState::with_traces(vec![tr]);
        // Never a 200 ppm mostly-empty sweep: clamped inside [-1.0, 12.0] around [1.25, 7.60]
        assert!(
            state.view_ppm_min >= -1.0 && state.view_ppm_max <= 12.0,
            "got [{} .. {}]",
            state.view_ppm_min,
            state.view_ppm_max
        );
        assert!(state.view_ppm_max - state.view_ppm_min < 14.0);
        let signal_win = (state.view_ppm_min, state.view_ppm_max);

        // Full sweep expands to ~[-53, 153] and pushes signal_win onto zoom_history
        state.fit_full_sweep_bounds();
        assert!(state.view_ppm_max - state.view_ppm_min > 195.0);
        assert!(state.undo_zoom());
        assert!((state.view_ppm_min - signal_win.0).abs() < 1e-6);
        assert!((state.view_ppm_max - signal_win.1).abs() < 1e-6);

        // Flat empty 200 ppm 1H spectrum falls back to [-0.5, 10.5]
        let flat_axis = AxisPpm::from_bounds("1H", 1024, 150.0, -50.0, 600.0);
        let flat_spec = Spectrum1D::new(
            "flat_1h",
            Experiment1DKind::Proton1D,
            flat_axis,
            vec![0.0; 1024],
            None,
        );
        let flat_state =
            Stack1dState::with_traces(vec![Trace1d::from_spectrum1d("f", 0.0, flat_spec)]);
        assert!((flat_state.view_ppm_min - (-0.5)).abs() < 1e-9);
        assert!((flat_state.view_ppm_max - 10.5).abs() < 1e-9);
    }

    #[test]
    fn test_ui_b4_defaults_and_zero_label_collisions() {
        use crate::label_layout::count_collisions;

        let def = Stack1dState::default();
        assert!(!def.show_params_card);
        assert!(!def.show_journal_card);
        assert!(!def.show_multiplet_boxes);
        assert!(!def.show_1d_analysis_drawer);

        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        let _ = state.add_integral_region_drag(8.12, 7.02);
        let _ = state.add_integral_region_drag(4.45, 4.25);
        let _ = state.add_integral_region_drag(2.44, 2.26);
        let _ = state.add_integral_region_drag(1.48, 1.28);

        let egui_ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut out = egui_ctx.run_ui(raw, |ui| {
            render_stack1d_panel(ui, &mut state);
        });
        out.textures_delta.clear();

        assert!(!state.last_label_rects.is_empty());
        assert_eq!(count_collisions(&state.last_label_rects), 0);
    }

    #[test]
    fn test_multi_level_water_undo_ws_ws_wu_wu_and_page_roundtrip() {
        let tr0 = build_clean_1h_showcase_trace();
        let mut tr1 = build_clean_1h_showcase_trace();
        tr1.id = "showcase_1h_b".to_string();
        let mut state = Stack1dState::with_traces(vec![tr0, tr1]);
        assert!(!state.has_water_undo_active());

        let orig_spec = state.traces[0].raw_spec.as_ref().expect("raw").0.clone();
        let orig_y0 = orig_spec.real[100];

        // 1st ws
        state.push_water_undo_active(orig_spec.clone());
        let mut mid_spec = orig_spec.clone();
        for v in &mut mid_spec.real {
            *v *= 0.5;
        }
        state.traces[0].raw_spec = Some(AttachedSpectrum1d(mid_spec.clone()));
        state.traces[0].sync_from_spectrum1d(&mid_spec);
        let mid_y0 = mid_spec.real[100];

        // 2nd ws
        state.push_water_undo_active(mid_spec.clone());
        let mut post_spec = mid_spec.clone();
        for v in &mut post_spec.real {
            *v *= 0.2;
        }
        state.traces[0].raw_spec = Some(AttachedSpectrum1d(post_spec.clone()));
        state.traces[0].sync_from_spectrum1d(&post_spec);

        // Switch page 0 -> 1 -> 0 and verify multi-level stack survives per-page roundtrip
        state.activate_trace_page(1);
        assert!(!state.has_water_undo_active());
        state.activate_trace_page(0);
        assert!(state.has_water_undo_active());

        // 1st wu restores intermediate
        assert!(state.undo_water_suppression_active_trace());
        let cur_mid = state.traces[0].raw_spec.as_ref().expect("raw").0.real[100];
        assert!((cur_mid - mid_y0).abs() < 1e-12);
        assert!(state.has_water_undo_active());

        // 2nd wu restores exact original
        assert!(state.undo_water_suppression_active_trace());
        let cur_orig = state.traces[0].raw_spec.as_ref().expect("raw").0.real[100];
        assert!((cur_orig - orig_y0).abs() < 1e-12);
        assert!(!state.has_water_undo_active());
        assert!(!state.undo_water_suppression_active_trace());
    }

    #[test]
    fn test_stack1d_undo_snapshots_capture_restore_and_drain() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        let _ = state.drain_pending_undo();
        let initial_peaks = state.picked_peaks.len();

        let added = state
            .add_manual_peak_at_or_near_ppm(5.550, false)
            .expect("manual peak");
        assert_eq!(state.picked_peaks.len(), initial_peaks + 1);
        let mut snaps = state.drain_pending_undo();
        assert_eq!(snaps.len(), 1);

        // Undo restores original peak list and returns redo snapshot
        let pre_add = snaps.pop().expect("snap");
        let redo_snap = state.restore_undo_snapshot(pre_add).expect("redo");
        assert_eq!(state.picked_peaks.len(), initial_peaks);

        // Redo re-applies added peak
        let _ = state.restore_undo_snapshot(redo_snap).expect("undo again");
        assert_eq!(state.picked_peaks.len(), initial_peaks + 1);

        // Move & delete also queue snapshots
        let _ = state.drain_pending_undo();
        let moved = state.move_picked_peak_to_ppm(added, 5.600).expect("moved");
        assert!(state.delete_picked_peak(moved));
        assert_eq!(state.drain_pending_undo().len(), 2);
    }

    #[test]
    fn test_stack1d_recenter_to_ppm_and_reset_view_zoom_history() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        state.push_zoom_window(7.0, 8.0);
        assert_eq!(state.zoom_history.len(), 1);

        state.recenter_to_ppm(2.35);
        assert!((state.view_ppm_min - 1.85).abs() < 1e-6);
        assert!((state.view_ppm_max - 2.85).abs() < 1e-6);
        assert_eq!(state.zoom_history.len(), 2);

        state.reset_full_view();
        assert_eq!(state.zoom_history.len(), 3);
        assert!(state.undo_zoom());
        assert!((state.view_ppm_min - 1.85).abs() < 1e-6);
    }

    #[test]
    fn test_stack1d_canvas_keys_gain_pan_nudge_and_font_floor() {
        let showcase = build_clean_1h_showcase_trace();
        let mut state = Stack1dState::with_traces(vec![showcase]);
        assert!(!state.picked_peaks.is_empty());
        state.selected_peak_idx = Some(0);
        let p0_before = state.picked_peaks[0].ppm;
        let _ = state.drain_pending_undo();

        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        let hover_canvas = egui::pos2(640.0, 420.0);
        let egui_ctx = egui::Context::default();

        // Warm-up pass at 1280x800 + font floor audit
        let mut out0 = egui_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::PointerMoved(hover_canvas)],
                ..Default::default()
            },
            |ui| {
                render_stack1d_panel(ui, &mut state);
            },
        );
        let audit = crate::workbench_mode::audit_text_layout(&out0.shapes, screen);
        out0.textures_delta.clear();
        assert!(
            audit.min_font_px >= 11.0,
            "stack1d font below 11px floor: {}",
            audit.min_font_px
        );

        // '+' raises y_gain via gain_after when hovered
        let g_before = state.y_gain;
        let mut out_plus = egui_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(hover_canvas),
                    egui::Event::Text("+".to_string()),
                ],
                ..Default::default()
            },
            |ui| {
                render_stack1d_panel(ui, &mut state);
            },
        );
        out_plus.textures_delta.clear();
        assert!(state.y_gain > g_before);

        // ArrowLeft pans view window by +10% of visible span
        let lo_before = state.view_ppm_min;
        let span = state.view_ppm_max - state.view_ppm_min;
        let mut out_pan = egui_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(hover_canvas),
                    egui::Event::Key {
                        key: egui::Key::ArrowLeft,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                render_stack1d_panel(ui, &mut state);
            },
        );
        out_pan.textures_delta.clear();
        assert!((state.view_ppm_min - (lo_before + 0.10 * span)).abs() < 1e-5);

        // Shift+ArrowLeft nudges selected peak and records undo snapshot
        let mut out_nudge = egui_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(hover_canvas),
                    egui::Event::Key {
                        key: egui::Key::ArrowLeft,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::SHIFT,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                render_stack1d_panel(ui, &mut state);
            },
        );
        out_nudge.textures_delta.clear();
        let sel = state.selected_peak_idx.expect("selected");
        assert!(state.picked_peaks[sel].ppm > p0_before);
        assert_eq!(state.drain_pending_undo().len(), 1);
    }

    #[test]
    fn p0_1_stack1d_copy_acs_uses_real_nucleus_and_frequency() {
        // 1. 100.6 MHz 13C{1H} spectrum (400 MHz magnet) -> must report 13C{1H} and 100.6 MHz, never 1H / 600 MHz!
        let n = 4096usize;
        let c13_mhz = 100.6_f64;
        let axis = AxisPpm::from_bounds("13C", n, 200.0, 0.0, c13_mhz);
        let ppm: Vec<f64> = (0..n).map(|i| axis.index_to_ppm(i as f64)).collect();
        let mut y = vec![0.0_f64; n];
        for &shift in &[171.1, 60.4, 21.0, 14.2] {
            add_lorentzian(&mut y, &ppm, shift, 0.12, 5.0);
        }
        let mut spec_13c = Spectrum1D::new(
            "ethyl_acetate_13c",
            Experiment1DKind::Carbon13Decoupled,
            axis,
            y,
            None,
        );
        spec_13c.solvent = Some("CDCl3".to_string());

        let mut state = Stack1dState::default();
        state.load_user_spectra(vec![spec_13c]);
        let acs_13c = state.build_acs_journal_string();
        assert!(
            acs_13c.starts_with("¹³C{¹H} NMR (100.6 MHz"),
            "13C Copy ACS must use real 13C nucleus and 100.6 MHz frequency: {acs_13c}"
        );
        assert!(!acs_13c.contains("1H NMR"));
        assert!(!acs_13c.contains("¹H NMR"));
        assert!(!acs_13c.contains("600 MHz"));
        assert!(!acs_13c.contains("500 MHz"));
        assert!(!acs_13c.contains("): δ"));
        assert!(acs_13c.contains("171.1") && acs_13c.contains("14.2"));

        // 2. Fallback path when no multiplets are detected (e.g. empty peak list on 13C)
        state.detected_multiplets.clear();
        state.picked_peaks.clear();
        state.formatted_journal_report.clear();
        let mut empty_c13 = Stack1dState::default();
        let flat_axis = AxisPpm::from_bounds("13C", 512, 200.0, 0.0, 125.76);
        let mut flat_spec = Spectrum1D::new(
            "blank_13c",
            Experiment1DKind::Carbon13Decoupled,
            flat_axis,
            vec![0.0; 512],
            None,
        );
        flat_spec.solvent = Some("DMSO-d6".to_string());
        empty_c13.load_user_spectra(vec![flat_spec]);
        let acs_empty = empty_c13.build_acs_journal_string();
        assert!(
            acs_empty.starts_with("¹³C{¹H} NMR (125.8 MHz, DMSO-d6) δ "),
            "Empty 13C fallback must preserve 13C nucleus, real MHz, and no colon: {acs_empty}"
        );

        // 3. 400 MHz 1H spectrum -> must report 400 MHz, never 500/600 MHz
        let axis_1h = AxisPpm::from_bounds("1H", n, 10.0, 0.0, 400.0);
        let ppm_1h: Vec<f64> = (0..n).map(|i| axis_1h.index_to_ppm(i as f64)).collect();
        let mut y_1h = vec![0.0_f64; n];
        add_lorentzian(&mut y_1h, &ppm_1h, 2.05, 0.006, 3.0);
        let mut spec_1h =
            Spectrum1D::new("ea_1h_400", Experiment1DKind::Proton1D, axis_1h, y_1h, None);
        spec_1h.solvent = Some("CDCl3".to_string());
        let mut state_1h = Stack1dState::default();
        state_1h.load_user_spectra(vec![spec_1h]);
        let acs_1h = state_1h.build_acs_journal_string();
        assert!(
            acs_1h.starts_with("¹H NMR (400 MHz"),
            "1H Copy ACS must report 400 MHz: {acs_1h}"
        );
        assert!(!acs_1h.contains("500 MHz") && !acs_1h.contains("600 MHz"));
    }

    #[test]
    fn p1_3_request_predict_1d_fails_closed_on_invalid_smiles() {
        let mut state = Stack1dState::default();
        state.request_predict_1d("C((not-valid-smiles!!!", false);
        assert!(
            state.pending_predict_1d_request.is_none(),
            "Invalid SMILES must fail closed and not queue prediction"
        );
        assert!(state.status_message.contains("Invalid SMILES"));

        // Standalone overlay helper also fails closed on invalid SMILES and succeeds on valid SMILES
        assert!(state
            .predict_1d_overlay_from_smiles("C((bad!!!", false)
            .is_err());
        assert!(state.predicted_overlay_spectrum.is_none());

        state
            .predict_1d_overlay_from_smiles("CCOC(=O)C", true)
            .expect("valid ethyl acetate 13C prediction");
        let ov = state
            .predicted_overlay_spectrum
            .as_ref()
            .expect("overlay attached");
        assert!((ov.axis.obs_mhz - 500.0 * 0.251_45).abs() < 1e-4);

        // P1-9: solvent override propagates into standalone 1D overlay prediction
        state.prediction_solvent_override = Some("D2O".to_string());
        state
            .predict_1d_overlay_from_smiles("CCO", false)
            .expect("ethanol in D2O");
        let ov_d2o = state.predicted_overlay_spectrum.as_ref().unwrap();
        assert_eq!(ov_d2o.solvent.as_deref(), Some("D2O"));
        assert!(state.predicted_overlay_label.contains("D2O"));
    }

    #[test]
    fn p2_9_solvent_change_clears_and_refreshes_predicted_overlay() {
        let mut state = Stack1dState::default();
        state.set_prediction_solvent_override(Some("CDCl3".to_string()));
        state
            .predict_1d_overlay_from_smiles("CCO", false)
            .expect("ethanol in CDCl3");
        assert_eq!(
            state
                .predicted_overlay_spectrum
                .as_ref()
                .and_then(|s| s.solvent.as_deref()),
            Some("CDCl3")
        );

        // Switching solvent override immediately refreshes SMILES overlay to D2O (no stale CDCl3)
        state.set_prediction_solvent_override(Some("D2O".to_string()));
        let ov_d2o = state
            .predicted_overlay_spectrum
            .as_ref()
            .expect("overlay refreshed to D2O");
        assert_eq!(ov_d2o.solvent.as_deref(), Some("D2O"));
        assert!(state.predicted_overlay_label.contains("D2O"));

        // Switching to Unreported immediately refreshes overlay to unreported solvent (None)
        state.set_prediction_solvent_override(Some(String::new()));
        let ov_unrep = state
            .predicted_overlay_spectrum
            .as_ref()
            .expect("overlay refreshed to Unreported");
        assert_eq!(ov_unrep.solvent, None);

        // For an Octet-sourced overlay (empty SMILES source), changing solvent immediately clears
        // the stale overlay and queues a fresh Octet prediction request.
        state.last_predicted_overlay_source = Some((String::new(), false));
        state.set_prediction_solvent_override(Some("DMSO-d6".to_string()));
        assert!(
            state.predicted_overlay_spectrum.is_none(),
            "stale overlay must be cleared immediately when Octet re-prediction is queued"
        );
        assert!(!state.show_predicted_overlay);
        assert_eq!(
            state.pending_predict_1d_request,
            Some((String::new(), false))
        );
    }
}
