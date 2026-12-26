//! Workbench state bridge connecting `FerricProject` v1 containers (`nmr_core::project`) and
//! browser/desktop persistence helpers (`crate::project_io`) to live GUI state
//! (`WorkbenchSessionState`, `Stack1dState`, and `ChemDrawPanel`).
//!
//! Provenance: Clean-room original implementation of
//! `docs/specs/25-projects-save-files-and-shareable-starting-points.md`:
//! - Container format, storage modes, starting points, and `#p=v1:` URL fragment codecs from
//!   `nmr_core::project` and `nmr_core::archive_io` (PKWARE ZIP, RFC 1951 Deflate, RFC 4648
//!   base64url, FIPS 180-4 SHA-256, IEEE-754 XOR-delta byte-plane shuffle, and opt-in Zender 2016
//!   alternating mantissa bit-grooming).
//! - Cross-platform native + `wasm32-unknown-unknown` architecture (zero `std::fs`, zero
//!   `std::time::Instant`).
//! - Note on serialization: `nmr-gui` depends on `serde_json` directly (without `serde`), so
//!   [`SmallMolSnapshot`] implements explicit `to_json_value` / `from_json_value` codecs matching
//!   `crate::project_io` and `crate::stack1d_panel`, reusing `serde_json::to_value` / `from_value`
//!   for every `nmr_core` model that derives `Serialize` / `Deserialize`.

use nmr_core::archive_io::{ArrayCodec, FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME};
use nmr_core::chem_assign::AutoAssign1DResult;
use nmr_core::chem_mol::{clean_2d, parse_smiles, BondKind, Molecule};
use nmr_core::chem_render::{
    BondOrder, BondStereo, DocumentStyle, JournalStyle, RenderScene, SceneAtom, SceneBond,
    SceneSpectrum1D,
};
use nmr_core::dossier_export::ResidualAudit1D;
use nmr_core::evidence_graph::{EvidenceGraph, ExperimentKind};
use nmr_core::multiplet::{MultipletAnalysis, PublicationStyle};
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::project::{
    decode_share_fragment, encode_share_fragment_with_title_mode, load_builtin_starting_point,
    ArrayData, AssetStorage, FerricProject, ProjectKind, ProvenanceEvent, RegenerateRecipe,
    SanitizeOptions, SpectrumAsset, StorageMode, DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
    PROJECT_SCHEMA_VERSION,
};
use nmr_core::qm_multiplet::{
    simulate_qm_transitions, CouplingSignStatus, MultipletFitModel, QmCoupling, QmFitResult,
    QmSpin, QmSpinSystem,
};
use nmr_core::session::WorkbenchSessionState;
use nmr_core::spectrum::AxisPpm;
use nmr_core::torsion_db::sha256_hex;
use serde_json::{json, Map, Value};

use crate::chem_canvas::{ChemDrawPanel, NmrViewTab};
use crate::project_io::{
    format_project_hash_fragment, is_project_filename, is_template_filename,
    parse_project_hash_fragment, URL_FRAGMENT_PREFIX,
};
use crate::stack1d_panel::{
    default_trace_color, integrate_trace_region_f64, AlignmentInterval, AlignmentScope,
    BaselineModelChoice1d, CovariateKind, CrossPeak2dLink, DifferenceAlphaMode, FittedSignalRecord,
    InspectorTab1d, Peak1dEntry, PivotMode1d, ResidualWindowSummary, RoiRatioFormula, RoiRegion1d,
    SavedTraceCuration1d, Stack1dState, Stack1dViewMode, StructureHTopology, ToolMode1d, Trace1d,
};
use crate::workbook::build_showcase_small_molecule_1h_trace;

/// Schema version tag stored inside serialized [`SmallMolSnapshot`] JSON objects.
pub const SMALL_MOL_SNAPSHOT_VERSION: u32 = 1;
/// Discriminator written under `"format"` so raw starter metadata JSON is never misparsed.
pub const SMALL_MOL_SNAPSHOT_FORMAT: &str = "ferric_small_mol_snapshot";

/// Options controlling [`capture_project_from_workbench`].
#[derive(Clone, Debug)]
pub struct WorkbenchCaptureOptions<'a> {
    pub project_id: &'a str,
    pub title: &'a str,
    pub description: &'a str,
    pub authors: Vec<String>,
    pub tags: Vec<String>,
    pub kind: ProjectKind,
    pub storage_mode: StorageMode,
    /// Opt-in Zender (2016) mantissa precision for trace arrays (`None` = bit-exact lossless
    /// `ShuffleDeltaDeflateF64`, `Some(12)` = `BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits: 12 }`).
    pub bit_groom_bits: Option<u8>,
    pub created_utc: &'a str,
    pub updated_utc: &'a str,
    pub sanitize: Option<SanitizeOptions>,
    pub private_notes: Option<String>,
}

impl Default for WorkbenchCaptureOptions<'static> {
    fn default() -> Self {
        Self {
            project_id: "untitled-project",
            title: "Untitled Project",
            description: "",
            authors: Vec::new(),
            tags: Vec::new(),
            kind: ProjectKind::Project,
            storage_mode: StorageMode::default(),
            bit_groom_bits: None,
            created_utc: "",
            updated_utc: "",
            sanitize: None,
            private_notes: None,
        }
    }
}

/// Summary returned by [`apply_project_to_workbench`] after restoring project state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectLoadSummary {
    pub project_id: String,
    pub title: String,
    pub kind: ProjectKind,
    /// `true` when opening a `.ferric-template` or built-in starting point so callers treat the
    /// loaded document as a fresh untitled copy rather than overwriting the source template.
    pub opened_as_untitled_copy: bool,
    pub restored_small_molecule: bool,
    /// `true` when the saved small-molecule snapshot was last viewed in Process 1D (`!small_mol_3zone_mode`)
    /// with at least one 1D trace, so reopening preserves Process mode without triggering Workbench sync.
    pub restored_small_molecule_in_process_1d: bool,
    pub restored_traces: usize,
    pub restored_peaks: usize,
    pub restored_rois: usize,
    pub restored_fitted_signals: usize,
    pub restored_atoms: usize,
    pub restored_bonds: usize,
    pub missing_or_linked_spectra: Vec<String>,
    pub warnings: Vec<String>,
}

/// Result of [`create_share_link_from_workbench`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareLinkOutput {
    pub url: String,
    pub fragment: String,
    pub byte_len: usize,
    pub exceeds_warn_threshold: bool,
    pub warning: Option<String>,
    pub protein_data_omitted: bool,
    pub small_molecule_data_omitted: bool,
}

// ---------------------------------------------------------------------------
// Serializable small-molecule workbench snapshot DTOs
// ---------------------------------------------------------------------------

/// Serializable snapshot of the live small-molecule workbench (`Stack1dState` + `ChemDrawPanel`).
///
/// Bulk 1D intensity vectors (`raw_y`, optional `working_y`, optional `imag`, and optional
/// non-uniform `ppm` axes) are stored as [`SpectrumAsset`] entries inside `FerricProject::spectra`
/// so the JSON snapshot remains compact and supports lossless/bit-groomed codecs and storage modes.
#[derive(Clone, Debug, PartialEq)]
pub struct SmallMolSnapshot {
    pub snapshot_version: u32,
    pub octet: ChemCanvasSnapshot,
    pub traces: Vec<Trace1dSnapshot>,
    pub rois: Vec<RoiRegionSnapshot>,
    pub picked_peaks: Vec<Peak1dSnapshot>,
    pub selected_peak_idx: Option<usize>,
    pub selected_multiplet_idx: Option<usize>,
    pub detected_multiplets: Vec<MultipletAnalysis>,
    pub detected_multiplet_integrals: Vec<f64>,
    pub formatted_journal_report: String,
    pub fitted_signals: Vec<FittedSignalSnapshot>,
    pub fitted_signals_trace_id: Option<String>,
    pub fit_structure_smiles: Option<String>,
    pub fit_structure_sig: Option<u64>,
    pub signals_sync_stale: bool,
    pub selected_signal_idx: Option<usize>,
    pub residual_windows: Vec<ResidualWindowSnapshot>,
    pub last_residual_audit: Option<ResidualAudit1D>,
    pub evidence_graph: Option<EvidenceGraph>,
    pub cross_peaks_2d: Vec<CrossPeak2dSnapshot>,
    pub expected_formula_protons: Option<usize>,
    pub view: Stack1dViewSnapshot,
    pub overlays: Stack1dOverlayToggles,
    /// Optional Reaction Monitoring Studio snapshot (`"reaction_monitor"` key).
    /// Omitted from serialized JSON when `None`; older `.ferric` archives omitting it load cleanly.
    pub reaction_monitor: Option<Value>,
    /// Optional active workspace view when saved (`"protein_assign"` | `"small_molecule"` | `"process_1d"`).
    /// Omitted from serialized JSON when `None`; older `.ferric` archives load cleanly.
    pub saved_workspace_view: Option<String>,
}

/// Serializable chemical structure & prediction state from [`ChemDrawPanel`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChemCanvasSnapshot {
    pub scene: RenderScene,
    /// Optional publication style (`None` restores `JournalStyle::Acs1996` in compact share links).
    pub style: Option<DocumentStyle>,
    pub name_or_smiles_input: String,
    pub active_molecule_index: usize,
    pub prediction_solvent: String,
    pub experimental_solvent: Option<String>,
    pub spectrometer_mhz: f64,
    pub ref_scale_mmol: f64,
    pub nmr_tab: String,
    pub mirror_experimental: bool,
    pub show_grid: bool,
    pub snap_angles: bool,
    pub show_right_drawer: bool,
    pub show_bottom_nmr_panel: bool,
    pub show_unified_workbench: bool,
    pub live_auto_predict_1d: bool,
    pub cam_center_mol: [f64; 2],
    pub pixels_per_bond: f32,
    pub experimental_spectra: Vec<SceneSpectrum1D>,
    pub experimental_spectra_solvents: Vec<Option<String>>,
    /// Binary `SpectrumAsset` IDs holding flattened `[x, y]` pairs for editor-only experimental spectra.
    pub experimental_trace_asset_ids: Vec<Option<String>>,
    /// Indices into `traces` for experimental spectra mirrored from `Stack1dState::traces` (rebuilt on load).
    pub experimental_mirrored_trace_indices: Vec<Option<usize>>,
    /// Binary `SpectrumAsset` IDs holding flattened `[x, y]` pairs for `scene.spectra_1d[].custom_trace`.
    pub scene_spectrum_trace_asset_ids: Vec<Option<String>>,
    pub selected_experimental_idx: Option<usize>,
    pub auto_assign_result: Option<AutoAssign1DResult>,
    pub peptide_seq_input: String,
    pub active_text_caption: String,
    pub arrow_above_input: String,
    pub arrow_below_input: String,
    pub bracket_sub_input: String,
}

/// Serializable [`AxisPpm`] descriptor for reconstructing uniform 1D chemical-shift axes.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisPpmSnapshot {
    pub label: String,
    pub size: usize,
    pub first_ppm: f64,
    pub step_ppm: f64,
    pub obs_mhz: f64,
}

impl From<&AxisPpm> for AxisPpmSnapshot {
    fn from(a: &AxisPpm) -> Self {
        Self {
            label: a.label.clone(),
            size: a.size,
            first_ppm: a.first_ppm,
            step_ppm: a.step_ppm,
            obs_mhz: a.obs_mhz,
        }
    }
}

impl AxisPpmSnapshot {
    fn to_axis(&self) -> AxisPpm {
        AxisPpm {
            label: self.label.clone(),
            size: self.size,
            first_ppm: self.first_ppm,
            step_ppm: self.step_ppm,
            obs_mhz: self.obs_mhz,
        }
    }
}

/// Serializable metadata header for an attached [`Spectrum1D`].
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrum1dMetaSnapshot {
    pub name: String,
    pub experiment: Experiment1DKind,
    pub axis: AxisPpmSnapshot,
    pub solvent: Option<String>,
    pub temperature_k: Option<f64>,
    pub phase_applied: (f64, f64, f64),
    pub applied_reference_shift_ppm: Option<f64>,
    pub processing_warnings: Vec<String>,
}

/// Serializable per-trace curation state matching [`SavedTraceCuration1d`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraceCurationSnapshot {
    pub initialized: bool,
    pub picked_peaks: Vec<Peak1dSnapshot>,
    pub user_rois: Vec<RoiRegionSnapshot>,
    pub integral_norm_scale: f64,
    pub phc0_deg: f64,
    pub phc1_deg: f64,
    pub phase_pivot_ppm: f64,
    pub view_bounds: Option<(f64, f64, f64)>,
}

/// Metadata descriptor for one [`Trace1d`] linked to bulk [`SpectrumAsset`] arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace1dSnapshot {
    pub id: String,
    pub label: String,
    pub covariate: f64,
    pub is_descending: bool,
    pub point_count: usize,
    pub raw_y_asset_id: String,
    pub working_y_asset_id: Option<String>,
    pub imag_asset_id: Option<String>,
    pub ppm_asset_id: Option<String>,
    pub color_rgba: [u8; 4],
    pub scale: f64,
    pub vertical_offset: f64,
    pub shift_offset_ppm: f64,
    pub alpha_override: Option<f64>,
    pub visible: bool,
    pub overlay_pinned: bool,
    pub locked: bool,
    pub is_demo: bool,
    pub is_predicted: bool,
    pub raw_spec_meta: Option<Spectrum1dMetaSnapshot>,
    pub curation: TraceCurationSnapshot,
}

/// Serializable [`RoiRegion1d`].
#[derive(Clone, Debug, PartialEq)]
pub struct RoiRegionSnapshot {
    pub label: String,
    pub ppm_min: f64,
    pub ppm_max: f64,
    pub edge_baseline_correction: bool,
}

impl From<&RoiRegion1d> for RoiRegionSnapshot {
    fn from(r: &RoiRegion1d) -> Self {
        Self {
            label: r.label.clone(),
            ppm_min: r.ppm_min,
            ppm_max: r.ppm_max,
            edge_baseline_correction: r.edge_baseline_correction,
        }
    }
}

impl From<&RoiRegionSnapshot> for RoiRegion1d {
    fn from(r: &RoiRegionSnapshot) -> Self {
        Self {
            label: r.label.clone(),
            ppm_min: r.ppm_min,
            ppm_max: r.ppm_max,
            edge_baseline_correction: r.edge_baseline_correction,
        }
    }
}

/// Serializable [`Peak1dEntry`].
#[derive(Clone, Debug, PartialEq)]
pub struct Peak1dSnapshot {
    pub ppm: f64,
    pub hz: f64,
    pub height: f64,
    pub snr: f64,
    pub fwhm_hz: f64,
    pub note: String,
    pub is_solvent_or_impurity: bool,
}

impl From<&Peak1dEntry> for Peak1dSnapshot {
    fn from(p: &Peak1dEntry) -> Self {
        Self {
            ppm: p.ppm,
            hz: p.hz,
            height: p.height,
            snr: p.snr,
            fwhm_hz: p.fwhm_hz,
            note: p.note.clone(),
            is_solvent_or_impurity: p.is_solvent_or_impurity,
        }
    }
}

impl From<&Peak1dSnapshot> for Peak1dEntry {
    fn from(p: &Peak1dSnapshot) -> Self {
        Self {
            ppm: p.ppm,
            hz: p.hz,
            height: p.height,
            snr: p.snr,
            fwhm_hz: p.fwhm_hz,
            note: p.note.clone(),
            is_solvent_or_impurity: p.is_solvent_or_impurity,
        }
    }
}

/// Serializable [`FittedSignalRecord`] preserving multiplet assignments and optional QM fits.
#[derive(Clone, Debug, PartialEq)]
pub struct FittedSignalSnapshot {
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
    pub fit_model: MultipletFitModel,
    pub last_qm_fit: Option<QmFitResult>,
    pub shift_se_ppm: Option<f64>,
    pub coupling_se_hz: Vec<Option<f64>>,
    pub coupling_labels: Vec<String>,
    pub coupling_multiplicity_n: Vec<usize>,
    pub coupling_partner_atoms: Vec<Vec<usize>>,
    pub window_ppm: Vec<f64>,
    pub window_fitted: Vec<f64>,
    pub residual_sparkline: Vec<f64>,
    pub rms_over_sigma: Option<f64>,
    pub reciprocity_warnings: Vec<String>,
}

/// Serializable [`ResidualWindowSummary`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualWindowSnapshot {
    pub label: String,
    pub lo_ppm: f64,
    pub hi_ppm: f64,
    pub rms_residual: f64,
    pub max_abs_residual: f64,
    pub r_squared: f64,
    pub sparkline: Vec<f64>,
    pub unassigned_lines: usize,
}

/// Serializable [`CrossPeak2dLink`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrossPeak2dSnapshot {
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

/// Serializable view bounds, tool mode, processing parameters, and stack settings from [`Stack1dState`].
#[derive(Clone, Debug, PartialEq)]
pub struct Stack1dViewSnapshot {
    pub view_mode: Stack1dViewMode,
    pub covariate_kind: CovariateKind,
    pub ref_trace_idx: usize,
    pub view_ppm_min: f64,
    pub view_ppm_max: f64,
    pub y_gain: f64,
    pub baseline_y_frac: f32,
    pub stack_vertical_step_px: f64,
    pub stack_tilt_deg: f64,
    pub stack_reverse_order: bool,
    pub diff_alpha_mode: DifferenceAlphaMode,
    pub manual_alpha: f64,
    pub diff_ref_ppm_min: f64,
    pub diff_ref_ppm_max: f64,
    pub diff_fit_intercept: bool,
    pub show_scaled_ref_overlay: bool,
    pub hide_ref_in_difference: bool,
    pub heatmap_floor_frac: f64,
    pub heatmap_ceil_frac: f64,
    pub heatmap_sort_by_covariate: bool,
    pub norm_region_ppm_min: f64,
    pub norm_region_ppm_max: f64,
    pub alignment_scope: AlignmentScope,
    pub alignment_intervals: Vec<AlignmentInterval>,
    pub roi_ratio_formula: RoiRatioFormula,
    pub tool_mode: ToolMode1d,
    pub selected_inspector_tab: InspectorTab1d,
    pub phc0_deg: f64,
    pub phc1_deg: f64,
    pub solvent_choice: String,
    pub target_total_protons: f64,
    pub journal_style: PublicationStyle,
    pub picker_min_snr: f64,
    pub estimated_noise_sigma: f64,
    pub phase_pivot_mode: PivotMode1d,
    pub phase_pivot_ppm: f64,
    pub baseline_model_choice: BaselineModelChoice1d,
    pub baseline_lambda_log10: f64,
    pub baseline_bernstein_deg: usize,
    pub reprocess_lb_hz: f64,
    pub reprocess_zf_factor: usize,
    pub integral_norm_scale: f64,
    pub qm_custom_try_sign_flips: bool,
    pub qm_custom_fit_gaussian: bool,
    pub predict_smiles_input: String,
    pub prediction_solvent_override: Option<String>,
    pub active_octet_smiles_hint: Option<String>,
    pub predicted_overlay_label: String,
    pub peak_label_font_px: f32,
    pub bottom_drawer_height: f32,
}

/// Serializable display/overlay toggles from [`Stack1dState`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stack1dOverlayToggles {
    pub show_integral_curves: bool,
    pub show_peak_labels: bool,
    pub peak_labels_in_hz: bool,
    pub show_j_trees: bool,
    pub show_multiplet_boxes: bool,
    pub show_threshold_bar: bool,
    pub show_predicted_overlay: bool,
    pub predicted_overlay_mirror: bool,
    pub show_measured_trace: bool,
    pub show_fitted_trace: bool,
    pub show_residual_trace: bool,
    pub small_mol_3zone_mode: bool,
    pub show_right_small_mol_inspector: bool,
    pub bottom_drawer_open: bool,
    pub paper_white_override: Option<bool>,
    pub show_1d_analysis_drawer: bool,
    pub show_params_card: bool,
    pub show_journal_card: bool,
}

impl SmallMolSnapshot {
    /// Return `true` when `value` carries the [`SMALL_MOL_SNAPSHOT_FORMAT`] discriminator.
    pub fn is_snapshot_value(value: &Value) -> bool {
        value
            .get("format")
            .and_then(Value::as_str)
            .is_some_and(|s| s == SMALL_MOL_SNAPSHOT_FORMAT)
    }

    /// Capture small-molecule workbench state together with external [`SpectrumAsset`] payloads.
    pub fn capture(
        stack1d: &Stack1dState,
        octet: &ChemDrawPanel,
        bit_groom_bits: Option<u8>,
    ) -> Result<(Self, Vec<SpectrumAsset>), String> {
        let bit_groom_codec = match bit_groom_bits {
            None => None,
            Some(bits) if (1..=23).contains(&bits) => {
                Some(ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
                    keep_mantissa_bits: bits,
                })
            }
            Some(bits) => {
                return Err(format!(
                    "bit_groom_bits must be in 1..=23 for IEEE-754 f32, got {bits}"
                ));
            }
        };

        let mut assets = Vec::new();
        let mut traces = Vec::with_capacity(stack1d.traces.len());
        for (idx, tr) in stack1d.traces.iter().enumerate() {
            let slug = format!("trace1d_{idx:02}_{}", sanitize_slug(&tr.id));
            let exp_label = tr
                .raw_spec
                .as_ref()
                .map(|a| format!("{:?}", a.0.experiment))
                .unwrap_or_else(|| "1D".to_string());

            let raw_y_asset_id = format!("{slug}_raw_y");
            assets.push(build_trace_array_asset(
                &raw_y_asset_id,
                &format!("{} (raw)", tr.label),
                &exp_label,
                tr.raw_intensities(),
                bit_groom_codec,
            ));

            let working_y = tr.intensities();
            let raw_y = tr.raw_intensities();
            let working_differs = working_y.len() != raw_y.len()
                || working_y
                    .iter()
                    .zip(raw_y.iter())
                    .any(|(a, b)| a.to_bits() != b.to_bits());
            let working_y_asset_id = if working_differs {
                let wid = format!("{slug}_work_y");
                assets.push(build_trace_array_asset(
                    &wid,
                    &format!("{} (working)", tr.label),
                    &exp_label,
                    working_y,
                    bit_groom_codec,
                ));
                Some(wid)
            } else {
                None
            };

            let imag_asset_id =
                if let Some(imag) = tr.raw_spec.as_ref().and_then(|a| a.0.imag.as_ref()) {
                    let iid = format!("{slug}_imag");
                    assets.push(build_trace_array_asset(
                        &iid,
                        &format!("{} (imag)", tr.label),
                        &exp_label,
                        imag,
                        bit_groom_codec,
                    ));
                    Some(iid)
                } else {
                    None
                };

            let raw_spec_meta = tr.raw_spec.as_ref().map(|att| Spectrum1dMetaSnapshot {
                name: att.0.name.clone(),
                experiment: att.0.experiment.clone(),
                axis: AxisPpmSnapshot::from(&att.0.axis),
                solvent: att.0.solvent.clone(),
                temperature_k: att.0.temperature_k,
                phase_applied: att.0.phase_applied,
                applied_reference_shift_ppm: att.0.applied_reference_shift_ppm,
                processing_warnings: att.0.processing_warnings.clone(),
            });

            // Always keep chemical-shift axes lossless f64 whenever no matching AxisPpm is present.
            let ppm_matches_axis = tr.raw_spec.as_ref().is_some_and(|att| {
                att.0.len() == tr.len()
                    && (0..tr.len()).all(|i| att.0.ppm_at(i).to_bits() == tr.raw_ppm()[i].to_bits())
            });
            let ppm_asset_id = if !ppm_matches_axis && !tr.is_empty() {
                let pid = format!("{slug}_ppm");
                assets.push(build_trace_array_asset(
                    &pid,
                    &format!("{} (ppm axis)", tr.label),
                    &exp_label,
                    tr.raw_ppm(),
                    None,
                ));
                Some(pid)
            } else {
                None
            };

            let is_descending = tr.raw_ppm().windows(2).all(|w| w[0] > w[1]);

            traces.push(Trace1dSnapshot {
                id: tr.id.clone(),
                label: tr.label.clone(),
                covariate: tr.covariate,
                is_descending,
                point_count: tr.len(),
                raw_y_asset_id,
                working_y_asset_id,
                imag_asset_id,
                ppm_asset_id,
                color_rgba: tr.color_rgba,
                scale: tr.scale,
                vertical_offset: tr.vertical_offset,
                shift_offset_ppm: tr.shift_offset_ppm,
                alpha_override: tr.alpha_override,
                visible: tr.visible,
                overlay_pinned: tr.overlay_pinned,
                locked: tr.locked,
                is_demo: tr.is_demo,
                is_predicted: tr.is_predicted,
                raw_spec_meta,
                curation: TraceCurationSnapshot {
                    initialized: tr.curation.initialized,
                    picked_peaks: tr
                        .curation
                        .picked_peaks
                        .iter()
                        .map(Peak1dSnapshot::from)
                        .collect(),
                    user_rois: tr
                        .curation
                        .user_rois
                        .iter()
                        .map(RoiRegionSnapshot::from)
                        .collect(),
                    integral_norm_scale: tr.curation.integral_norm_scale,
                    phc0_deg: tr.curation.phc0_deg,
                    phc1_deg: tr.curation.phc1_deg,
                    phase_pivot_ppm: tr.curation.phase_pivot_ppm,
                    view_bounds: tr.curation.view_bounds,
                },
            });
        }

        let mut snapshot = Self::build_snapshot_metadata(stack1d, octet, traces);
        // Strip bulk `custom_trace` arrays out of `molecule.json` (B1):
        // - Mirrored `Stack1dState` traces store only their trace index and rebuild on load.
        // - Direct-pasted editor spectra store flattened `[x, y]` pairs in a compressed binary asset.
        let mut exp_trace_asset_ids: Vec<Option<String>> =
            Vec::with_capacity(octet.experimental_spectra.len());
        let mut exp_mirrored_indices: Vec<Option<usize>> =
            Vec::with_capacity(octet.experimental_spectra.len());
        for (i, (spec, snap_spec)) in octet
            .experimental_spectra
            .iter()
            .zip(snapshot.octet.experimental_spectra.iter_mut())
            .enumerate()
        {
            if spec.custom_trace.is_empty() {
                exp_trace_asset_ids.push(None);
                exp_mirrored_indices.push(None);
                continue;
            }
            let mirrored_ti = if stack1d.traces.len() == octet.experimental_spectra.len()
                && stack1d
                    .traces
                    .get(i)
                    .is_some_and(|tr| scene_spec_matches_trace(spec, tr))
            {
                Some(i)
            } else {
                stack1d
                    .traces
                    .iter()
                    .position(|tr| scene_spec_matches_trace(spec, tr))
            };
            if let Some(ti) = mirrored_ti {
                snap_spec.custom_trace.clear();
                exp_trace_asset_ids.push(None);
                exp_mirrored_indices.push(Some(ti));
            } else {
                let mut flat = Vec::with_capacity(spec.custom_trace.len() * 2);
                for &[x, y] in &spec.custom_trace {
                    flat.push(x);
                    flat.push(y);
                }
                let asset_id = format!("editor_exp_{i:03}");
                let title = spec
                    .title
                    .clone()
                    .unwrap_or_else(|| format!("Editor Spectrum {i}"));
                let mut asset = build_trace_array_asset(
                    &asset_id,
                    &title,
                    &spec.nucleus,
                    &flat,
                    bit_groom_codec,
                );
                asset.dims = vec![spec.custom_trace.len(), 2];
                assets.push(asset);
                snap_spec.custom_trace.clear();
                exp_trace_asset_ids.push(Some(asset_id));
                exp_mirrored_indices.push(None);
            }
        }
        snapshot.octet.experimental_trace_asset_ids = exp_trace_asset_ids;
        snapshot.octet.experimental_mirrored_trace_indices = exp_mirrored_indices;

        // Externalize `scene.spectra_1d[].custom_trace` into binary `ArrayData::F64` assets (D1)
        // so pasted/embedded 1D plots on the chemical canvas never bloat `molecule.json`.
        let mut scene_spec_asset_ids: Vec<Option<String>> =
            Vec::with_capacity(octet.scene.spectra_1d.len());
        for (i, (spec, snap_spec)) in octet
            .scene
            .spectra_1d
            .iter()
            .zip(snapshot.octet.scene.spectra_1d.iter_mut())
            .enumerate()
        {
            if spec.custom_trace.is_empty() {
                scene_spec_asset_ids.push(None);
                continue;
            }
            let mut flat = Vec::with_capacity(spec.custom_trace.len() * 2);
            for &[x, y] in &spec.custom_trace {
                flat.push(x);
                flat.push(y);
            }
            let asset_id = format!("scene_spec_{i:03}");
            let title = spec
                .title
                .clone()
                .unwrap_or_else(|| format!("Scene Spectrum {i}"));
            let mut asset = build_trace_array_asset(&asset_id, &title, &spec.nucleus, &flat, None);
            asset.dims = vec![spec.custom_trace.len(), 2];
            assets.push(asset);
            snap_spec.custom_trace.clear();
            scene_spec_asset_ids.push(Some(asset_id));
        }
        snapshot.octet.scene_spectrum_trace_asset_ids = scene_spec_asset_ids;
        Ok((snapshot, assets))
    }

    /// Build a compact recipe/structure-only snapshot suitable for `#p=v1:` URL fragments.
    pub fn compact_for_share_link(
        stack1d: &Stack1dState,
        octet: &ChemDrawPanel,
    ) -> (Self, Vec<SpectrumAsset>) {
        let mut snap = Self::build_snapshot_metadata(stack1d, octet, Vec::new());
        // Strip heavy per-sample curves and large auxiliary tables so fragments stay < 8 KiB.
        snap.octet.style = None;
        snap.octet.experimental_spectra.clear();
        snap.octet.experimental_spectra_solvents.clear();
        snap.octet.experimental_trace_asset_ids.clear();
        snap.octet.experimental_mirrored_trace_indices.clear();
        snap.octet.scene_spectrum_trace_asset_ids.clear();
        snap.octet.selected_experimental_idx = None;
        snap.octet.auto_assign_result = None;
        snap.octet.peptide_seq_input.clear();
        snap.octet.active_text_caption.clear();
        snap.octet.arrow_above_input.clear();
        snap.octet.arrow_below_input.clear();
        snap.octet.bracket_sub_input.clear();
        snap.detected_multiplets.clear();
        snap.detected_multiplet_integrals.clear();
        snap.formatted_journal_report.clear();
        snap.residual_windows.clear();
        snap.last_residual_audit = None;
        snap.evidence_graph = None;
        snap.cross_peaks_2d.clear();
        for sig in &mut snap.fitted_signals {
            sig.last_qm_fit = None;
            sig.window_ppm.clear();
            sig.window_fitted.clear();
            sig.residual_sparkline.clear();
            sig.line_centers_ppm.clear();
            sig.line_amplitudes.clear();
            sig.sign_convention_note.clear();
            sig.coupling_se_hz.clear();
            sig.coupling_partner_atoms.clear();
            sig.reciprocity_warnings.clear();
        }
        if snap.fitted_signals.len() > 24 {
            snap.fitted_signals.truncate(24);
        }

        let mut recipe_assets = Vec::new();
        for (idx, tr) in stack1d.traces.iter().enumerate() {
            let exp_kind = tr
                .raw_spec
                .as_ref()
                .map(|a| format!("{:?}", a.0.experiment))
                .unwrap_or_else(|| "1D".to_string());
            let (first_ppm, step_ppm, obs_mhz, solvent) = if let Some(ref att) = tr.raw_spec {
                (
                    att.0.axis.first_ppm,
                    att.0.axis.step_ppm,
                    att.0.axis.obs_mhz,
                    att.0.solvent.clone(),
                )
            } else {
                let first = tr.raw_ppm().first().copied().unwrap_or(10.0);
                let step = tr.mean_step_ppm();
                (first, -step.abs(), octet.spectrometer_mhz, None)
            };
            let recipe = RegenerateRecipe {
                kind: "small_mol_1d_reference".to_string(),
                source_ref: None,
                params: json!({
                    "trace_id": tr.id,
                    "label": tr.label,
                    "experiment": exp_kind,
                    "n_points": tr.len(),
                    "first_ppm": first_ppm,
                    "step_ppm": step_ppm,
                    "obs_mhz": obs_mhz,
                    "solvent": solvent,
                    "smiles_hint": octet.name_or_smiles_input,
                }),
            };
            let recipe_bytes = serde_json::to_vec(&recipe).unwrap_or_default();
            recipe_assets.push(SpectrumAsset {
                id: format!("share_recipe_{idx:02}_{}", sanitize_slug(&tr.id)),
                title: tr.label.clone(),
                experiment: exp_kind,
                dims: vec![tr.len()],
                sha256: sha256_hex(&recipe_bytes),
                storage: AssetStorage::RegenerateFromRecipe { recipe },
                storage_override: Some(StorageMode::Compact),
                codec_override: None,
                notes: None,
                inline_data: None,
            });
        }
        (snap, recipe_assets)
    }

    fn build_snapshot_metadata(
        stack1d: &Stack1dState,
        octet: &ChemDrawPanel,
        traces: Vec<Trace1dSnapshot>,
    ) -> Self {
        let fitted_signals = stack1d
            .fitted_signals
            .iter()
            .map(|s| FittedSignalSnapshot {
                signal_id: s.signal_id.clone(),
                multiplet_idx: s.multiplet_idx,
                observation_id: s.observation_id.clone(),
                target_id: s.target_id.clone(),
                atom_indices: s.atom_indices.clone(),
                atom_label: s.atom_label.clone(),
                center_ppm: s.center_ppm,
                lo_ppm: s.lo_ppm,
                hi_ppm: s.hi_ppm,
                multiplicity: s.multiplicity.clone(),
                signed_couplings_hz: s.signed_couplings_hz.clone(),
                coupling_sign_status: s.coupling_sign_status.clone(),
                sign_convention_note: s.sign_convention_note.clone(),
                line_centers_ppm: s.line_centers_ppm.clone(),
                line_amplitudes: s.line_amplitudes.clone(),
                fwhm_hz: s.fwhm_hz,
                rms_residual: s.rms_residual,
                r_squared: s.r_squared,
                integral: s.integral,
                qm_refined: s.qm_refined,
                fit_model: s.fit_model,
                last_qm_fit: s.last_qm_fit.clone(),
                shift_se_ppm: s.shift_se_ppm,
                coupling_se_hz: s.coupling_se_hz.clone(),
                coupling_labels: s.coupling_labels.clone(),
                coupling_multiplicity_n: s.coupling_multiplicity_n.clone(),
                coupling_partner_atoms: s.coupling_partner_atoms.clone(),
                window_ppm: s.window_ppm.clone(),
                window_fitted: s.window_fitted.clone(),
                residual_sparkline: s.residual_sparkline.clone(),
                rms_over_sigma: s.rms_over_sigma,
                reciprocity_warnings: s.reciprocity_warnings.clone(),
            })
            .collect();

        let residual_windows = stack1d
            .residual_windows
            .iter()
            .map(|w| ResidualWindowSnapshot {
                label: w.label.clone(),
                lo_ppm: w.lo_ppm,
                hi_ppm: w.hi_ppm,
                rms_residual: w.rms_residual,
                max_abs_residual: w.max_abs_residual,
                r_squared: w.r_squared,
                sparkline: w.sparkline.clone(),
                unassigned_lines: w.unassigned_lines,
            })
            .collect();

        let cross_peaks_2d = stack1d
            .cross_peaks_2d
            .iter()
            .map(|cp| CrossPeak2dSnapshot {
                id: cp.id.clone(),
                experiment: cp.experiment.clone(),
                f2_ppm: cp.f2_ppm,
                f1_ppm: cp.f1_ppm,
                intensity: cp.intensity,
                atom_indices: cp.atom_indices.clone(),
                observation_id: cp.observation_id.clone(),
                target_id: cp.target_id.clone(),
                label: cp.label.clone(),
            })
            .collect();

        let signals_sync_stale = !stack1d.fitted_signals.is_empty()
            && (stack1d.last_synced_octet_revision != octet.prediction_revision
                || octet.is_prediction_stale());
        Self {
            snapshot_version: SMALL_MOL_SNAPSHOT_VERSION,
            octet: ChemCanvasSnapshot {
                scene: octet.scene.clone(),
                style: Some(octet.style.clone()),
                name_or_smiles_input: octet.name_or_smiles_input.clone(),
                active_molecule_index: octet.active_molecule_index,
                prediction_solvent: octet.prediction_solvent.clone(),
                experimental_solvent: octet.experimental_solvent.clone(),
                spectrometer_mhz: octet.spectrometer_mhz,
                ref_scale_mmol: octet.ref_scale_mmol,
                nmr_tab: match octet.nmr_tab {
                    NmrViewTab::Proton1H => "1H".to_string(),
                    NmrViewTab::Carbon13C => "13C".to_string(),
                },
                mirror_experimental: octet.mirror_experimental,
                show_grid: octet.show_grid,
                snap_angles: octet.snap_angles,
                show_right_drawer: octet.show_right_drawer,
                show_bottom_nmr_panel: octet.show_bottom_nmr_panel,
                show_unified_workbench: octet.show_unified_workbench,
                live_auto_predict_1d: octet.live_auto_predict_1d,
                cam_center_mol: octet.cam_center_mol,
                pixels_per_bond: octet.pixels_per_bond,
                experimental_spectra: octet.experimental_spectra.clone(),
                experimental_spectra_solvents: octet.experimental_spectra_solvents.clone(),
                experimental_trace_asset_ids: Vec::new(),
                experimental_mirrored_trace_indices: Vec::new(),
                scene_spectrum_trace_asset_ids: Vec::new(),
                selected_experimental_idx: octet.selected_experimental_idx,
                auto_assign_result: octet.auto_assign_result.clone(),
                peptide_seq_input: octet.peptide_seq_input.clone(),
                active_text_caption: octet.active_text_caption.clone(),
                arrow_above_input: octet.arrow_above_input.clone(),
                arrow_below_input: octet.arrow_below_input.clone(),
                bracket_sub_input: octet.bracket_sub_input.clone(),
            },
            traces,
            rois: stack1d
                .roi_regions
                .iter()
                .map(RoiRegionSnapshot::from)
                .collect(),
            picked_peaks: stack1d
                .picked_peaks
                .iter()
                .map(Peak1dSnapshot::from)
                .collect(),
            selected_peak_idx: stack1d.selected_peak_idx,
            selected_multiplet_idx: stack1d.selected_multiplet_idx,
            detected_multiplets: stack1d.detected_multiplets.clone(),
            detected_multiplet_integrals: stack1d.detected_multiplet_integrals.clone(),
            formatted_journal_report: stack1d.formatted_journal_report.clone(),
            fitted_signals,
            fitted_signals_trace_id: stack1d.fitted_signals_trace_id.clone(),
            fit_structure_smiles: stack1d.fit_structure_smiles.clone().or_else(|| {
                (!stack1d.fitted_signals.is_empty())
                    .then(|| Stack1dState::current_octet_canonical_smiles(octet))
                    .flatten()
            }),
            fit_structure_sig: stack1d.fit_structure_sig.or_else(|| {
                (!stack1d.fitted_signals.is_empty())
                    .then(|| Stack1dState::current_octet_structure_sig(octet))
                    .flatten()
            }),
            signals_sync_stale,
            selected_signal_idx: stack1d.selected_signal_idx,
            residual_windows,
            last_residual_audit: stack1d.last_residual_audit.clone(),
            evidence_graph: stack1d.evidence_graph.clone(),
            cross_peaks_2d,
            expected_formula_protons: stack1d.expected_formula_protons,
            view: Stack1dViewSnapshot {
                view_mode: stack1d.view_mode,
                covariate_kind: stack1d.covariate_kind,
                ref_trace_idx: stack1d.ref_trace_idx,
                view_ppm_min: stack1d.view_ppm_min,
                view_ppm_max: stack1d.view_ppm_max,
                y_gain: stack1d.y_gain,
                baseline_y_frac: stack1d.baseline_y_frac,
                stack_vertical_step_px: stack1d.stack_vertical_step_px,
                stack_tilt_deg: stack1d.stack_tilt_deg,
                stack_reverse_order: stack1d.stack_reverse_order,
                diff_alpha_mode: stack1d.diff_alpha_mode,
                manual_alpha: stack1d.manual_alpha,
                diff_ref_ppm_min: stack1d.diff_ref_ppm_min,
                diff_ref_ppm_max: stack1d.diff_ref_ppm_max,
                diff_fit_intercept: stack1d.diff_fit_intercept,
                show_scaled_ref_overlay: stack1d.show_scaled_ref_overlay,
                hide_ref_in_difference: stack1d.hide_ref_in_difference,
                heatmap_floor_frac: stack1d.heatmap_floor_frac,
                heatmap_ceil_frac: stack1d.heatmap_ceil_frac,
                heatmap_sort_by_covariate: stack1d.heatmap_sort_by_covariate,
                norm_region_ppm_min: stack1d.norm_region_ppm_min,
                norm_region_ppm_max: stack1d.norm_region_ppm_max,
                alignment_scope: stack1d.alignment_scope,
                alignment_intervals: stack1d.alignment_intervals.clone(),
                roi_ratio_formula: stack1d.roi_ratio_formula,
                tool_mode: stack1d.tool_mode,
                selected_inspector_tab: stack1d.selected_inspector_tab,
                phc0_deg: stack1d.phc0_deg,
                phc1_deg: stack1d.phc1_deg,
                solvent_choice: stack1d.solvent_choice.clone(),
                target_total_protons: stack1d.target_total_protons,
                journal_style: stack1d.journal_style,
                picker_min_snr: stack1d.picker_min_snr,
                estimated_noise_sigma: stack1d.estimated_noise_sigma,
                phase_pivot_mode: stack1d.phase_pivot_mode,
                phase_pivot_ppm: stack1d.phase_pivot_ppm,
                baseline_model_choice: stack1d.baseline_model_choice,
                baseline_lambda_log10: stack1d.baseline_lambda_log10,
                baseline_bernstein_deg: stack1d.baseline_bernstein_deg,
                reprocess_lb_hz: stack1d.reprocess_lb_hz,
                reprocess_zf_factor: stack1d.reprocess_zf_factor,
                integral_norm_scale: stack1d.integral_norm_scale,
                qm_custom_try_sign_flips: stack1d.qm_custom_try_sign_flips,
                qm_custom_fit_gaussian: stack1d.qm_custom_fit_gaussian,
                predict_smiles_input: stack1d.predict_smiles_input.clone(),
                prediction_solvent_override: stack1d.prediction_solvent_override.clone(),
                active_octet_smiles_hint: stack1d.active_octet_smiles_hint.clone(),
                predicted_overlay_label: stack1d.predicted_overlay_label.clone(),
                peak_label_font_px: stack1d.peak_label_font_px,
                bottom_drawer_height: stack1d.bottom_drawer_height,
            },
            overlays: Stack1dOverlayToggles {
                show_integral_curves: stack1d.show_integral_curves,
                show_peak_labels: stack1d.show_peak_labels,
                peak_labels_in_hz: stack1d.peak_labels_in_hz,
                show_j_trees: stack1d.show_j_trees,
                show_multiplet_boxes: stack1d.show_multiplet_boxes,
                show_threshold_bar: stack1d.show_threshold_bar,
                show_predicted_overlay: stack1d.show_predicted_overlay,
                predicted_overlay_mirror: stack1d.predicted_overlay_mirror,
                show_measured_trace: stack1d.show_measured_trace,
                show_fitted_trace: stack1d.show_fitted_trace,
                show_residual_trace: stack1d.show_residual_trace,
                small_mol_3zone_mode: stack1d.small_mol_3zone_mode,
                show_right_small_mol_inspector: stack1d.show_right_small_mol_inspector,
                bottom_drawer_open: stack1d.bottom_drawer_open,
                paper_white_override: stack1d.paper_white_override,
                show_1d_analysis_drawer: stack1d.show_1d_analysis_drawer,
                show_params_card: stack1d.show_params_card,
                show_journal_card: stack1d.show_journal_card,
            },
            reaction_monitor: None,
            saved_workspace_view: None,
        }
    }

    /// Serialize this snapshot to a JSON [`Value`].
    pub fn to_json_value(&self) -> Result<Value, String> {
        let octet_val = json!({
            "scene": serde_json::to_value(&self.octet.scene).map_err(|e| e.to_string())?,
            "style": opt_to_value!(&self.octet.style),
            "name_or_smiles_input": self.octet.name_or_smiles_input,
            "active_molecule_index": self.octet.active_molecule_index,
            "prediction_solvent": self.octet.prediction_solvent,
            "experimental_solvent": self.octet.experimental_solvent,
            "spectrometer_mhz": self.octet.spectrometer_mhz,
            "ref_scale_mmol": self.octet.ref_scale_mmol,
            "nmr_tab": self.octet.nmr_tab,
            "mirror_experimental": self.octet.mirror_experimental,
            "show_grid": self.octet.show_grid,
            "snap_angles": self.octet.snap_angles,
            "show_right_drawer": self.octet.show_right_drawer,
            "show_bottom_nmr_panel": self.octet.show_bottom_nmr_panel,
            "show_unified_workbench": self.octet.show_unified_workbench,
            "live_auto_predict_1d": self.octet.live_auto_predict_1d,
            "cam_center_mol": self.octet.cam_center_mol,
            "pixels_per_bond": self.octet.pixels_per_bond,
            "experimental_spectra": serde_json::to_value(&self.octet.experimental_spectra).map_err(|e| e.to_string())?,
            "experimental_spectra_solvents": self.octet.experimental_spectra_solvents,
            "experimental_trace_asset_ids": self.octet.experimental_trace_asset_ids,
            "experimental_mirrored_trace_indices": self.octet.experimental_mirrored_trace_indices,
            "scene_spectrum_trace_asset_ids": self.octet.scene_spectrum_trace_asset_ids,
            "selected_experimental_idx": self.octet.selected_experimental_idx,
            "auto_assign_result": opt_to_value!(&self.octet.auto_assign_result),
            "peptide_seq_input": self.octet.peptide_seq_input,
            "active_text_caption": self.octet.active_text_caption,
            "arrow_above_input": self.octet.arrow_above_input,
            "arrow_below_input": self.octet.arrow_below_input,
            "bracket_sub_input": self.octet.bracket_sub_input,
        });

        let traces_val: Vec<Value> = self
            .traces
            .iter()
            .map(trace_snapshot_to_value)
            .collect::<Result<_, _>>()?;
        let rois_val: Vec<Value> = self.rois.iter().map(roi_snapshot_to_value).collect();
        let peaks_val: Vec<Value> = self
            .picked_peaks
            .iter()
            .map(peak_snapshot_to_value)
            .collect();
        let fitted_val: Vec<Value> = self
            .fitted_signals
            .iter()
            .map(fitted_signal_snapshot_to_value)
            .collect::<Result<_, _>>()?;
        let res_win_val: Vec<Value> = self
            .residual_windows
            .iter()
            .map(residual_window_to_value)
            .collect();
        let cp_val: Vec<Value> = self
            .cross_peaks_2d
            .iter()
            .map(cross_peak_to_value)
            .collect::<Result<_, _>>()?;

        let mut map = json!({
            "format": SMALL_MOL_SNAPSHOT_FORMAT,
            "snapshot_version": self.snapshot_version,
            "chem_canvas": octet_val,
            "traces": traces_val,
            "rois": rois_val,
            "picked_peaks": peaks_val,
            "selected_peak_idx": self.selected_peak_idx,
            "selected_multiplet_idx": self.selected_multiplet_idx,
            "detected_multiplets": serde_json::to_value(&self.detected_multiplets).map_err(|e| e.to_string())?,
            "detected_multiplet_integrals": self.detected_multiplet_integrals,
            "formatted_journal_report": self.formatted_journal_report,
            "fitted_signals": fitted_val,
            "fitted_signals_trace_id": self.fitted_signals_trace_id,
            "fit_structure_smiles": self.fit_structure_smiles,
            "fit_structure_sig": self.fit_structure_sig,
            "signals_sync_stale": self.signals_sync_stale,
            "selected_signal_idx": self.selected_signal_idx,
            "residual_windows": res_win_val,
            "last_residual_audit": opt_to_value!(&self.last_residual_audit),
            "evidence_graph": opt_to_value!(&self.evidence_graph),
            "cross_peaks_2d": cp_val,
            "expected_formula_protons": self.expected_formula_protons,
            "view": view_snapshot_to_value(&self.view)?,
            "overlays": overlays_to_value(&self.overlays),
        });
        if let (Some(rm), Some(obj)) = (self.reaction_monitor.as_ref(), map.as_object_mut()) {
            obj.insert("reaction_monitor".to_string(), rm.clone());
        }
        if let (Some(view), Some(obj)) = (self.saved_workspace_view.as_deref(), map.as_object_mut())
        {
            obj.insert(
                "saved_workspace_view".to_string(),
                Value::String(view.to_string()),
            );
        }
        Ok(map)
    }

    /// Deserialize a [`SmallMolSnapshot`] from a JSON [`Value`].
    pub fn from_json_value(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "SmallMolSnapshot root must be a JSON object".to_string())?;
        if !Self::is_snapshot_value(value) {
            return Err("JSON object is missing ferric_small_mol_snapshot format tag".to_string());
        }
        let snapshot_version = get_u64(obj, "snapshot_version").unwrap_or(0) as u32;
        if snapshot_version != SMALL_MOL_SNAPSHOT_VERSION {
            return Err(format!(
                "unsupported SmallMolSnapshot version {snapshot_version} (expected {SMALL_MOL_SNAPSHOT_VERSION})"
            ));
        }

        // Equivalent to `#[serde(alias = "octet")]`: accept legacy v0.20.2 `"octet"` snapshots
        // while newly saved snapshots emit the neutral `"chem_canvas"` key.
        let octet_obj = obj
            .get("chem_canvas")
            .or_else(|| obj.get("octet"))
            .and_then(Value::as_object)
            .ok_or_else(|| {
                "SmallMolSnapshot missing 'chem_canvas' (or legacy 'octet') object".to_string()
            })?;
        let scene: RenderScene = serde_json::from_value(
            octet_obj
                .get("scene")
                .cloned()
                .ok_or_else(|| "SmallMolSnapshot.chem_canvas missing 'scene'".to_string())?,
        )
        .map_err(|e| format!("failed to parse RenderScene: {e}"))?;
        let style: Option<DocumentStyle> = opt_from_field!(octet_obj, "style");
        let experimental_spectra: Vec<SceneSpectrum1D> = octet_obj
            .get("experimental_spectra")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| format!("failed to parse experimental_spectra: {e}"))?
            .unwrap_or_default();
        let experimental_spectra_solvents: Vec<Option<String>> = octet_obj
            .get("experimental_spectra_solvents")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let experimental_trace_asset_ids: Vec<Option<String>> = octet_obj
            .get("experimental_trace_asset_ids")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let experimental_mirrored_trace_indices: Vec<Option<usize>> = octet_obj
            .get("experimental_mirrored_trace_indices")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let scene_spectrum_trace_asset_ids: Vec<Option<String>> = octet_obj
            .get("scene_spectrum_trace_asset_ids")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let auto_assign_result: Option<AutoAssign1DResult> =
            opt_from_field!(octet_obj, "auto_assign_result");
        let cam_center_mol = octet_obj
            .get("cam_center_mol")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)])
            .unwrap_or([0.0, 0.0]);

        let octet = ChemCanvasSnapshot {
            scene,
            style,
            name_or_smiles_input: get_string(octet_obj, "name_or_smiles_input"),
            active_molecule_index: get_usize(octet_obj, "active_molecule_index").unwrap_or(0),
            prediction_solvent: get_string_or(octet_obj, "prediction_solvent", "CDCl3"),
            experimental_solvent: get_opt_string(octet_obj, "experimental_solvent"),
            spectrometer_mhz: get_f64(octet_obj, "spectrometer_mhz").unwrap_or(500.0),
            ref_scale_mmol: get_f64(octet_obj, "ref_scale_mmol").unwrap_or(1.0),
            nmr_tab: get_string_or(octet_obj, "nmr_tab", "1H"),
            mirror_experimental: get_bool(octet_obj, "mirror_experimental", false),
            show_grid: get_bool(octet_obj, "show_grid", true),
            snap_angles: get_bool(octet_obj, "snap_angles", true),
            show_right_drawer: get_bool(octet_obj, "show_right_drawer", true),
            show_bottom_nmr_panel: get_bool(octet_obj, "show_bottom_nmr_panel", false),
            show_unified_workbench: get_bool(octet_obj, "show_unified_workbench", false),
            live_auto_predict_1d: get_bool(octet_obj, "live_auto_predict_1d", true),
            cam_center_mol,
            pixels_per_bond: get_f64(octet_obj, "pixels_per_bond").unwrap_or(38.0) as f32,
            experimental_spectra,
            experimental_spectra_solvents,
            experimental_trace_asset_ids,
            experimental_mirrored_trace_indices,
            scene_spectrum_trace_asset_ids,
            selected_experimental_idx: get_usize(octet_obj, "selected_experimental_idx"),
            auto_assign_result,
            peptide_seq_input: get_string(octet_obj, "peptide_seq_input"),
            active_text_caption: get_string(octet_obj, "active_text_caption"),
            arrow_above_input: get_string(octet_obj, "arrow_above_input"),
            arrow_below_input: get_string(octet_obj, "arrow_below_input"),
            bracket_sub_input: get_string(octet_obj, "bracket_sub_input"),
        };

        let traces = obj
            .get("traces")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(trace_snapshot_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let rois = obj
            .get("rois")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(roi_snapshot_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let picked_peaks = obj
            .get("picked_peaks")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(peak_snapshot_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let detected_multiplets: Vec<MultipletAnalysis> = obj
            .get("detected_multiplets")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| format!("failed to parse detected_multiplets: {e}"))?
            .unwrap_or_default();
        let detected_multiplet_integrals: Vec<f64> = obj
            .get("detected_multiplet_integrals")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
            .unwrap_or_default();
        let fitted_signals = obj
            .get("fitted_signals")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(fitted_signal_snapshot_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let residual_windows = obj
            .get("residual_windows")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(residual_window_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let last_residual_audit: Option<ResidualAudit1D> =
            opt_from_field!(obj, "last_residual_audit");
        let evidence_graph: Option<EvidenceGraph> = opt_from_field!(obj, "evidence_graph");
        let cross_peaks_2d = obj
            .get("cross_peaks_2d")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(cross_peak_from_value)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();

        let view_obj = obj
            .get("view")
            .and_then(Value::as_object)
            .ok_or_else(|| "SmallMolSnapshot missing 'view' object".to_string())?;
        let view = view_snapshot_from_value(view_obj)?;

        let overlays_obj = obj
            .get("overlays")
            .and_then(Value::as_object)
            .ok_or_else(|| "SmallMolSnapshot missing 'overlays' object".to_string())?;
        let overlays = overlays_from_value(overlays_obj);

        Ok(Self {
            snapshot_version,
            octet,
            traces,
            rois,
            picked_peaks,
            selected_peak_idx: get_usize(obj, "selected_peak_idx"),
            selected_multiplet_idx: get_usize(obj, "selected_multiplet_idx"),
            detected_multiplets,
            detected_multiplet_integrals,
            formatted_journal_report: get_string(obj, "formatted_journal_report"),
            fitted_signals,
            fitted_signals_trace_id: get_opt_string(obj, "fitted_signals_trace_id"),
            fit_structure_smiles: get_opt_string(obj, "fit_structure_smiles"),
            fit_structure_sig: obj.get("fit_structure_sig").and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            }),
            signals_sync_stale: get_bool(obj, "signals_sync_stale", false),
            selected_signal_idx: get_usize(obj, "selected_signal_idx"),
            residual_windows,
            last_residual_audit,
            evidence_graph,
            cross_peaks_2d,
            expected_formula_protons: get_usize(obj, "expected_formula_protons"),
            view,
            overlays,
            reaction_monitor: obj
                .get("reaction_monitor")
                .filter(|v| !v.is_null())
                .cloned(),
            saved_workspace_view: get_opt_string(obj, "saved_workspace_view"),
        })
    }

    /// Serialize to compact JSON text.
    pub fn to_json_string(&self) -> Result<String, String> {
        let val = self.to_json_value()?;
        serde_json::to_string(&val)
            .map_err(|e| format!("failed to serialize SmallMolSnapshot: {e}"))
    }

    /// Deserialize from JSON text.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let val: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse SmallMolSnapshot JSON: {e}"))?;
        Self::from_json_value(&val)
    }
}

// ---------------------------------------------------------------------------
// Public workbench bridge API
// ---------------------------------------------------------------------------

/// Collect all [`SpectrumAsset`] entries from `project` that are NOT owned by the live
/// `SmallMolSnapshot` 1D trace arrays (e.g., `spec_13c`, `dosy_2comp`, `r1_series`, `r2_series`,
/// `hetnoe_pair`, or secondary/linked spectra) so they survive GUI save/reopen cycles.
pub fn collect_non_snapshot_assets(project: &FerricProject) -> Vec<SpectrumAsset> {
    let Some(ref sm_val) = project.small_molecule else {
        return project.spectra.clone();
    };
    if !SmallMolSnapshot::is_snapshot_value(sm_val) {
        return project.spectra.clone();
    }
    let Ok(snap) = SmallMolSnapshot::from_json_value(sm_val) else {
        return project.spectra.clone();
    };
    let mut live_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for tr in &snap.traces {
        live_ids.insert(tr.raw_y_asset_id.clone());
        if let Some(ref id) = tr.working_y_asset_id {
            live_ids.insert(id.clone());
        }
        if let Some(ref id) = tr.imag_asset_id {
            live_ids.insert(id.clone());
        }
        if let Some(ref id) = tr.ppm_asset_id {
            live_ids.insert(id.clone());
        }
    }
    for aid in snap.octet.experimental_trace_asset_ids.iter().flatten() {
        live_ids.insert(aid.clone());
    }
    for aid in snap.octet.scene_spectrum_trace_asset_ids.iter().flatten() {
        live_ids.insert(aid.clone());
    }
    project
        .spectra
        .iter()
        .filter(|asset| !live_ids.contains(&asset.id))
        .cloned()
        .collect()
}

/// Retrieve the optional backward-compatible `"reaction_monitor"` snapshot payload
/// embedded inside a [`FerricProject`], if present.
pub fn get_project_reaction_monitor_snapshot(project: &FerricProject) -> Option<&Value> {
    project
        .small_molecule
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|obj| obj.get("reaction_monitor"))
        .filter(|v| !v.is_null())
}

/// Attach (or clear) the optional backward-compatible `"reaction_monitor"` snapshot payload
/// inside `project.small_molecule` without breaking older `.ferric` archives that omit it.
pub fn set_project_reaction_monitor_snapshot(
    project: &mut FerricProject,
    snapshot: Option<Value>,
) -> Result<(), String> {
    match snapshot {
        Some(val) => match project.small_molecule.as_mut() {
            Some(Value::Object(obj)) => {
                obj.insert("reaction_monitor".to_string(), val);
            }
            None => {
                let mut obj = Map::new();
                obj.insert("reaction_monitor".to_string(), val);
                project.small_molecule = Some(Value::Object(obj));
            }
            Some(_) => {
                return Err(
                    "project.small_molecule is not a JSON object; cannot attach reaction_monitor"
                        .to_string(),
                );
            }
        },
        None => {
            if let Some(Value::Object(obj)) = project.small_molecule.as_mut() {
                obj.remove("reaction_monitor");
            }
        }
    }
    Ok(())
}

/// Retrieve the optional backward-compatible `"saved_workspace_view"` tag embedded inside
/// a [`FerricProject`], if present (`"protein_assign"` | `"small_molecule"` | `"process_1d"`).
pub fn get_project_saved_workspace_view(project: &FerricProject) -> Option<&str> {
    project
        .small_molecule
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|obj| obj.get("saved_workspace_view"))
        .and_then(Value::as_str)
}

/// Attach (or clear) the optional backward-compatible `"saved_workspace_view"` tag inside
/// `project.small_molecule` so reopening a project carrying both protein and small-molecule
/// data returns to the view that was active when saved.
pub fn set_project_saved_workspace_view(project: &mut FerricProject, view: Option<&str>) {
    match view {
        Some(v) => {
            if let Some(Value::Object(obj)) = project.small_molecule.as_mut() {
                obj.insert(
                    "saved_workspace_view".to_string(),
                    Value::String(v.to_string()),
                );
            }
        }
        None => {
            if let Some(Value::Object(obj)) = project.small_molecule.as_mut() {
                obj.remove("saved_workspace_view");
            }
        }
    }
}

/// Return `true` when `project` carries a `dosy_synthetic_mixture` recipe or DOSY mixture metadata.
pub fn is_dosy_project(project: &FerricProject) -> bool {
    let has_recipe = project.spectra.iter().any(|s| {
        matches!(
            &s.storage,
            AssetStorage::RegenerateFromRecipe { recipe }
                if recipe.kind == "dosy_synthetic_mixture"
        )
    });
    if has_recipe {
        return true;
    }
    project.small_molecule.as_ref().is_some_and(|v| {
        v.get("kind").and_then(Value::as_str) == Some("mixture")
            && v.get("components").and_then(Value::as_array).is_some()
    })
}

/// Capture live protein + small-molecule workbench state into a [`FerricProject`] v1 container.
///
/// Supports all four [`StorageMode`] variants and opt-in Zender (2016) bit-grooming for 1D trace
/// intensity arrays (`bit_groom_bits = None` preserves bit-exact `f64` samples via
/// `ShuffleDeltaDeflateF64`; `Some(bits)` encodes `f32` via
/// `BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits: bits }`).
pub fn capture_project_from_workbench(
    session: &WorkbenchSessionState,
    stack1d: &Stack1dState,
    octet: &ChemDrawPanel,
    opts: &WorkbenchCaptureOptions<'_>,
) -> Result<FerricProject, String> {
    capture_project_from_workbench_with_retained(session, stack1d, octet, opts, &[], None)
}

/// Capture live workbench state into a [`FerricProject`] v1 container while preserving any
/// retained secondary/recipe [`SpectrumAsset`] entries (e.g., `spec_13c`, `dosy_2comp`, relaxation
/// recipes) and non-snapshot `small_molecule` metadata (e.g., DOSY component definitions).
pub fn capture_project_from_workbench_with_retained(
    session: &WorkbenchSessionState,
    stack1d: &Stack1dState,
    octet: &ChemDrawPanel,
    opts: &WorkbenchCaptureOptions<'_>,
    retained_spectra: &[SpectrumAsset],
    retained_small_mol_meta: Option<&Value>,
) -> Result<FerricProject, String> {
    session
        .validate_invariants()
        .map_err(|e| format!("invalid workbench session state: {e}"))?;

    let mut project = FerricProject::new(opts.project_id, opts.title, session.clone());
    project.description = opts.description.to_string();
    project.authors = opts.authors.clone();
    project.tags = opts.tags.clone();
    project.created_utc = opts.created_utc.to_string();
    project.updated_utc = opts.updated_utc.to_string();
    project.kind = opts.kind;
    project.storage_mode = opts.storage_mode;
    project.private_notes = opts.private_notes.clone();

    let has_small_mol = !octet.scene.is_empty()
        || !octet.experimental_spectra.is_empty()
        || !stack1d.traces.is_empty()
        || !stack1d.picked_peaks.is_empty()
        || !stack1d.roi_regions.is_empty()
        || !stack1d.fitted_signals.is_empty()
        || stack1d.small_mol_3zone_mode;

    if has_small_mol {
        let (snap, assets) = SmallMolSnapshot::capture(stack1d, octet, opts.bit_groom_bits)?;
        project.small_molecule = Some(snap.to_json_value()?);
        project.spectra = assets;
    } else if let Some(meta) = retained_small_mol_meta {
        project.small_molecule = Some(meta.clone());
    }

    for retained in retained_spectra {
        if !project.spectra.iter().any(|a| a.id == retained.id) {
            project.spectra.push(retained.clone());
        }
    }

    let action = match opts.bit_groom_bits {
        None => "captured workbench snapshot (lossless shuffle-delta)".to_string(),
        Some(bits) => format!(
            "captured workbench snapshot (opt-in Zender bit-grooming, keep_mantissa_bits={bits})"
        ),
    };
    project.provenance.push(ProvenanceEvent {
        timestamp_utc: opts.updated_utc.to_string(),
        actor: opts.authors.first().cloned(),
        action,
        input_sha256: Vec::new(),
        output_sha256: None,
        tool_version: nmr_core::VERSION.to_string(),
        note: None,
    });

    if let Some(sanitize_opts) = opts.sanitize {
        project = project.sanitize_for_sharing(sanitize_opts);
    } else {
        project.sync_manifest();
    }
    Ok(project)
}

/// Apply a [`FerricProject`] onto live workbench state, restoring session, molecular scene,
/// 1D traces, peaks, ROIs, fits, view/overlays, and rebuilding derived overlays.
///
/// Loading a [`ProjectKind::Template`] or [`ProjectKind::StartingPoint`] sets
/// [`ProjectLoadSummary::opened_as_untitled_copy`] to `true`.
pub fn apply_project_to_workbench(
    project: &FerricProject,
    session: &mut WorkbenchSessionState,
    stack1d: &mut Stack1dState,
    octet: &mut ChemDrawPanel,
) -> Result<ProjectLoadSummary, String> {
    if project.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(format!(
            "unsupported project schema_version {} (expected {PROJECT_SCHEMA_VERSION})",
            project.schema_version
        ));
    }
    project
        .session
        .validate_invariants()
        .map_err(|e| format!("invalid project session state: {e}"))?;

    *session = project.session.clone();
    octet.set_loaded_protein_sequence(session.sequence.clone());

    let mut summary = ProjectLoadSummary {
        project_id: project.project_id.clone(),
        title: project.title.clone(),
        kind: project.kind,
        opened_as_untitled_copy: matches!(
            project.kind,
            ProjectKind::Template | ProjectKind::StartingPoint
        ),
        restored_small_molecule: false,
        restored_small_molecule_in_process_1d: false,
        restored_traces: 0,
        restored_peaks: 0,
        restored_rois: 0,
        restored_fitted_signals: 0,
        restored_atoms: 0,
        restored_bonds: 0,
        missing_or_linked_spectra: Vec::new(),
        warnings: Vec::new(),
    };

    let Some(ref sm_val) = project.small_molecule else {
        *stack1d = Stack1dState::default();
        octet.scene = RenderScene::new();
        octet.selected_atoms.clear();
        octet.highlighted_nmr_atoms.clear();
        octet.hover_target = None;
        octet.hovered_atom_idx = None;
        octet.hovered_peak_idx = None;
        octet.auto_assign_result = None;
        octet.recompute_live_analytics();
        return Ok(summary);
    };

    if !SmallMolSnapshot::is_snapshot_value(sm_val) {
        *stack1d = Stack1dState::default();
        octet.scene = RenderScene::new();
        octet.selected_atoms.clear();
        octet.highlighted_nmr_atoms.clear();
        octet.hover_target = None;
        octet.hovered_atom_idx = None;
        octet.hovered_peak_idx = None;
        octet.auto_assign_result = None;
        octet.recompute_live_analytics();
        summary.warnings.push(
            "small_molecule JSON is metadata-only (not a SmallMolSnapshot); canvas cleared."
                .to_string(),
        );
        return Ok(summary);
    }

    let snap = SmallMolSnapshot::from_json_value(sm_val)?;

    // 1. Restore Octet draw state without pushing irrelevant undo history.
    octet.scene = snap.octet.scene.clone();
    octet.style = snap
        .octet
        .style
        .clone()
        .unwrap_or_else(|| JournalStyle::Acs1996.to_style());
    octet.name_or_smiles_input = snap.octet.name_or_smiles_input.clone();
    octet.active_molecule_index = snap.octet.active_molecule_index;
    octet.prediction_solvent = snap.octet.prediction_solvent.clone();
    octet.experimental_solvent = snap.octet.experimental_solvent.clone();
    octet.spectrometer_mhz = snap.octet.spectrometer_mhz;
    octet.ref_scale_mmol = snap.octet.ref_scale_mmol;
    octet.nmr_tab = if snap.octet.nmr_tab == "13C" {
        NmrViewTab::Carbon13C
    } else {
        NmrViewTab::Proton1H
    };
    octet.mirror_experimental = snap.octet.mirror_experimental;
    octet.show_grid = snap.octet.show_grid;
    octet.snap_angles = snap.octet.snap_angles;
    octet.show_right_drawer = snap.octet.show_right_drawer;
    octet.show_bottom_nmr_panel = snap.octet.show_bottom_nmr_panel;
    octet.show_unified_workbench = snap.octet.show_unified_workbench;
    octet.live_auto_predict_1d = snap.octet.live_auto_predict_1d;
    octet.experimental_spectra = snap.octet.experimental_spectra.clone();
    octet.experimental_spectra_solvents = snap.octet.experimental_spectra_solvents.clone();
    octet.selected_experimental_idx = snap
        .octet
        .selected_experimental_idx
        .filter(|&i| i < octet.experimental_spectra.len());
    octet.peptide_seq_input = snap.octet.peptide_seq_input.clone();
    octet.active_text_caption = snap.octet.active_text_caption.clone();
    octet.arrow_above_input = snap.octet.arrow_above_input.clone();
    octet.arrow_below_input = snap.octet.arrow_below_input.clone();
    octet.bracket_sub_input = snap.octet.bracket_sub_input.clone();
    octet.selected_atoms.clear();
    octet.highlighted_nmr_atoms.clear();
    octet.hover_target = None;
    octet.hovered_atom_idx = None;
    octet.hovered_peak_idx = None;
    octet.recompute_live_analytics();
    octet.auto_assign_result = snap.octet.auto_assign_result.clone();
    if snap.octet.pixels_per_bond.is_finite() && snap.octet.pixels_per_bond > 0.0 {
        octet.cam_center_mol = snap.octet.cam_center_mol;
        octet.pixels_per_bond = snap.octet.pixels_per_bond;
    } else {
        octet.fit_camera_to_scene();
    }

    // 2. Restore Stack1dState traces from external SpectrumAssets.
    let mut next_stack = Stack1dState::default();
    let mut restored_traces = Vec::with_capacity(snap.traces.len());
    for ts in &snap.traces {
        let Some(raw_y) = lookup_asset_f64(&project.spectra, &ts.raw_y_asset_id) else {
            summary
                .missing_or_linked_spectra
                .push(ts.raw_y_asset_id.clone());
            continue;
        };

        let imag = ts
            .imag_asset_id
            .as_deref()
            .and_then(|id| lookup_asset_f64(&project.spectra, id));
        if let Some(ref iid) = ts.imag_asset_id {
            if imag.is_none() {
                summary.warnings.push(format!(
                    "imaginary channel asset {iid:?} unavailable; restored real-only trace"
                ));
            }
        }

        let working_y = ts
            .working_y_asset_id
            .as_deref()
            .and_then(|id| lookup_asset_f64(&project.spectra, id));

        let mut trace = if let Some(ref meta) = ts.raw_spec_meta {
            let axis = meta.axis.to_axis();
            let mut spec = Spectrum1D::new(
                meta.name.clone(),
                meta.experiment.clone(),
                axis,
                raw_y.clone(),
                imag.filter(|v| v.len() == raw_y.len()),
            );
            spec.solvent = meta.solvent.clone();
            spec.temperature_k = meta.temperature_k;
            spec.phase_applied = meta.phase_applied;
            spec.applied_reference_shift_ppm = meta.applied_reference_shift_ppm;
            spec.processing_warnings = meta.processing_warnings.clone();
            let mut tr = Trace1d::from_spectrum1d(&ts.id, ts.covariate, spec);
            tr.label = ts.label.clone();
            tr
        } else {
            let ppm = ts
                .ppm_asset_id
                .as_deref()
                .and_then(|id| lookup_asset_f64(&project.spectra, id))
                .unwrap_or_else(|| (0..raw_y.len()).map(|i| -(i as f64) * 0.001).collect());
            Trace1d::new(&ts.id, &ts.label, ts.covariate, ppm, raw_y)
        };

        if let Some(wy) = working_y {
            if wy.len() == trace.len() {
                trace.set_working_intensities(wy.clone());
                if let Some(ref mut att) = trace.raw_spec {
                    att.0.real = wy;
                }
            }
        }

        trace.color_rgba = ts.color_rgba;
        trace.scale = ts.scale;
        trace.vertical_offset = ts.vertical_offset;
        trace.shift_offset_ppm = ts.shift_offset_ppm;
        trace.alpha_override = ts.alpha_override;
        trace.visible = ts.visible;
        trace.overlay_pinned = ts.overlay_pinned;
        trace.locked = ts.locked;
        trace.is_demo = ts.is_demo;
        trace.is_predicted = ts.is_predicted;
        trace.curation = SavedTraceCuration1d {
            initialized: ts.curation.initialized,
            picked_peaks: ts
                .curation
                .picked_peaks
                .iter()
                .map(Peak1dEntry::from)
                .collect(),
            user_rois: ts
                .curation
                .user_rois
                .iter()
                .map(RoiRegion1d::from)
                .collect(),
            integral_norm_scale: ts.curation.integral_norm_scale,
            phc0_deg: ts.curation.phc0_deg,
            phc1_deg: ts.curation.phc1_deg,
            phase_pivot_ppm: ts.curation.phase_pivot_ppm,
            water_undo_spec: Vec::new(),
            view_bounds: ts.curation.view_bounds,
        };
        restored_traces.push(trace);
    }

    // Also record recipe-only spectra when no trace asset was attached (e.g. share links).
    if restored_traces.is_empty() {
        for spec in &project.spectra {
            if !matches!(spec.storage, AssetStorage::Embedded { .. })
                && !summary.missing_or_linked_spectra.contains(&spec.id)
            {
                summary.missing_or_linked_spectra.push(spec.id.clone());
            }
        }
    }

    next_stack.traces = restored_traces;
    // Restore stripped `custom_trace` curves (B1) from binary assets or mirrored 1D traces;
    // keep inline `custom_trace` intact for backward compatibility with older `.ferric` files.
    for (i, spec) in octet.experimental_spectra.iter_mut().enumerate() {
        if !spec.custom_trace.is_empty() {
            continue;
        }
        if let Some(Some(aid)) = snap.octet.experimental_trace_asset_ids.get(i) {
            if let Some(flat) = lookup_asset_f64(&project.spectra, aid) {
                spec.custom_trace = flat
                    .chunks_exact(2)
                    .map(|pair| [pair[0], pair[1]])
                    .collect();
            } else if !summary.missing_or_linked_spectra.contains(aid) {
                summary.missing_or_linked_spectra.push(aid.clone());
            }
            continue;
        }
        let mirrored_tr = snap
            .octet
            .experimental_mirrored_trace_indices
            .get(i)
            .and_then(|o| *o)
            .and_then(|ti| next_stack.traces.get(ti))
            .filter(|tr| scene_spec_matches_trace(spec, tr))
            .or_else(|| {
                next_stack
                    .traces
                    .iter()
                    .find(|tr| scene_spec_matches_trace(spec, tr))
            });
        if let Some(tr) = mirrored_tr {
            let ppms = tr.raw_ppm();
            let vals = tr.intensities();
            let max_y = vals
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0.0f64, f64::max)
                .max(1e-12);
            let norm_vals: Vec<f64> = vals.iter().map(|&y| (y / max_y).clamp(-0.2, 1.0)).collect();
            spec.custom_trace =
                nmr_core::chem_assign::decimate_trace_peak_preserving(ppms, &norm_vals, 1024);
        }
    }
    // Restore externalized `scene.spectra_1d[].custom_trace` curves (D1) from binary assets;
    // keep inline `custom_trace` intact for backward compatibility with older `.ferric` files.
    for (i, spec) in octet.scene.spectra_1d.iter_mut().enumerate() {
        if !spec.custom_trace.is_empty() {
            continue;
        }
        if let Some(Some(aid)) = snap.octet.scene_spectrum_trace_asset_ids.get(i) {
            if let Some(flat) = lookup_asset_f64(&project.spectra, aid) {
                spec.custom_trace = flat
                    .chunks_exact(2)
                    .map(|pair| [pair[0], pair[1]])
                    .collect();
            } else if !summary.missing_or_linked_spectra.contains(aid) {
                summary.missing_or_linked_spectra.push(aid.clone());
            }
        }
    }
    next_stack.roi_regions = snap.rois.iter().map(RoiRegion1d::from).collect();
    next_stack.picked_peaks = snap.picked_peaks.iter().map(Peak1dEntry::from).collect();
    next_stack.selected_peak_idx = snap
        .selected_peak_idx
        .filter(|&i| i < next_stack.picked_peaks.len());
    next_stack.selected_multiplet_idx = snap.selected_multiplet_idx;
    next_stack.detected_multiplets = snap.detected_multiplets.clone();
    next_stack.detected_multiplet_integrals = snap.detected_multiplet_integrals.clone();
    next_stack.formatted_journal_report = snap.formatted_journal_report.clone();
    next_stack.fitted_signals = snap
        .fitted_signals
        .iter()
        .map(|s| FittedSignalRecord {
            signal_id: s.signal_id.clone(),
            multiplet_idx: s.multiplet_idx,
            observation_id: s.observation_id.clone(),
            target_id: s.target_id.clone(),
            atom_indices: s.atom_indices.clone(),
            atom_label: s.atom_label.clone(),
            center_ppm: s.center_ppm,
            lo_ppm: s.lo_ppm,
            hi_ppm: s.hi_ppm,
            multiplicity: s.multiplicity.clone(),
            signed_couplings_hz: s.signed_couplings_hz.clone(),
            coupling_sign_status: s.coupling_sign_status.clone(),
            sign_convention_note: s.sign_convention_note.clone(),
            line_centers_ppm: s.line_centers_ppm.clone(),
            line_amplitudes: s.line_amplitudes.clone(),
            fwhm_hz: s.fwhm_hz,
            rms_residual: s.rms_residual,
            r_squared: s.r_squared,
            integral: s.integral,
            qm_refined: s.qm_refined,
            fit_model: s.fit_model,
            last_qm_fit: s.last_qm_fit.clone(),
            shift_se_ppm: s.shift_se_ppm,
            coupling_se_hz: s.coupling_se_hz.clone(),
            coupling_labels: s.coupling_labels.clone(),
            coupling_multiplicity_n: s.coupling_multiplicity_n.clone(),
            coupling_partner_atoms: s.coupling_partner_atoms.clone(),
            window_ppm: s.window_ppm.clone(),
            window_fitted: s.window_fitted.clone(),
            residual_sparkline: s.residual_sparkline.clone(),
            rms_over_sigma: s.rms_over_sigma,
            reciprocity_warnings: s.reciprocity_warnings.clone(),
        })
        .collect();
    next_stack.selected_signal_idx = snap
        .selected_signal_idx
        .filter(|&i| i < next_stack.fitted_signals.len());
    next_stack.residual_windows = snap
        .residual_windows
        .iter()
        .map(|w| ResidualWindowSummary {
            label: w.label.clone(),
            lo_ppm: w.lo_ppm,
            hi_ppm: w.hi_ppm,
            rms_residual: w.rms_residual,
            max_abs_residual: w.max_abs_residual,
            r_squared: w.r_squared,
            sparkline: w.sparkline.clone(),
            unassigned_lines: w.unassigned_lines,
        })
        .collect();
    next_stack.last_residual_audit = snap.last_residual_audit.clone();
    next_stack.evidence_graph = snap.evidence_graph.clone();
    next_stack.cross_peaks_2d = snap
        .cross_peaks_2d
        .iter()
        .map(|cp| CrossPeak2dLink {
            id: cp.id.clone(),
            experiment: cp.experiment.clone(),
            f2_ppm: cp.f2_ppm,
            f1_ppm: cp.f1_ppm,
            intensity: cp.intensity,
            atom_indices: cp.atom_indices.clone(),
            observation_id: cp.observation_id.clone(),
            target_id: cp.target_id.clone(),
            label: cp.label.clone(),
        })
        .collect();
    next_stack.expected_formula_protons = snap.expected_formula_protons;

    apply_view_snapshot(&mut next_stack, &snap.view);
    apply_overlay_toggles(&mut next_stack, &snap.overlays);

    if next_stack.ref_trace_idx >= next_stack.traces.len() {
        next_stack.ref_trace_idx = 0;
    }

    // 3. Rebuild derived overlays and structure H-H coupling topology.
    next_stack.fitted_signals_trace_id = snap.fitted_signals_trace_id.clone().or_else(|| {
        (!next_stack.fitted_signals.is_empty())
            .then(|| {
                next_stack
                    .traces
                    .iter()
                    .find(|t| crate::workbook::trace_1d_nucleus(t) == "1H")
                    .or_else(|| next_stack.traces.get(next_stack.ref_trace_idx))
                    .map(|t| t.id.clone())
            })
            .flatten()
    });
    let mut next_user_id = 0_u64;
    for id in next_stack
        .traces
        .iter()
        .map(|t| t.id.as_str())
        .chain(next_stack.fitted_signals_trace_id.as_deref())
    {
        if let Some(n) = id
            .strip_prefix("user_1d_")
            .and_then(|s| s.parse::<u64>().ok())
        {
            next_user_id = next_user_id.max(n.saturating_add(1));
        }
    }
    next_stack.next_user_trace_id = next_user_id;
    if !next_stack.traces.is_empty()
        && !next_stack.fitted_signals.is_empty()
        && !next_stack.active_trace_is_non_1h()
        && !next_stack.active_trace_does_not_own_signals()
        && !snap.signals_sync_stale
    {
        next_stack.rebuild_global_fitted_and_residual_traces();
        next_stack.rebuild_residual_windows();
    }
    let active_sub = octet.active_molecule_subgraph();
    let topo_scene = if !active_sub.atoms.is_empty() {
        &active_sub
    } else {
        &octet.scene
    };
    next_stack.active_structure_molecule = Stack1dState::current_octet_active_molecule(octet);
    next_stack.fit_structure_smiles = snap.fit_structure_smiles.clone().or_else(|| {
        (!next_stack.fitted_signals.is_empty())
            .then(|| Stack1dState::current_octet_canonical_smiles(octet))
            .flatten()
    });
    next_stack.fit_structure_sig = snap.fit_structure_sig.or_else(|| {
        (!next_stack.fitted_signals.is_empty())
            .then(|| Stack1dState::current_octet_structure_sig(octet))
            .flatten()
    });
    next_stack.structure_h_topology = StructureHTopology::from_scene_and_1h(
        topo_scene,
        &octet.cached_1h,
        &next_stack.fitted_signals,
    );
    next_stack.last_synced_octet_revision = if snap.signals_sync_stale {
        0
    } else {
        octet.prediction_revision
    };

    // Consume `small_mol_13c_analytical` recipe assets when no 13C trace is already loaded (`N3b`).
    attach_predicted_13c_from_recipe(project, &mut next_stack, octet, &mut summary);

    summary.restored_small_molecule = true;
    summary.restored_small_molecule_in_process_1d =
        !snap.overlays.small_mol_3zone_mode && !next_stack.traces.is_empty();
    summary.restored_traces = next_stack.traces.len();
    summary.restored_peaks = next_stack.picked_peaks.len();
    summary.restored_rois = next_stack.roi_regions.len();
    summary.restored_fitted_signals = next_stack.fitted_signals.len();
    summary.restored_atoms = octet.scene.atoms.len();
    summary.restored_bonds = octet.scene.bonds.len();

    *stack1d = next_stack;
    Ok(summary)
}

/// Generate and attach a predicted ¹³C spectrum when the project carries a
/// `small_mol_13c_analytical` recipe and `stack1d` has no ¹³C trace yet (`N3b`).
fn attach_predicted_13c_from_recipe(
    project: &FerricProject,
    stack1d: &mut Stack1dState,
    octet: &ChemDrawPanel,
    summary: &mut ProjectLoadSummary,
) {
    let has_13c = stack1d.traces.iter().any(|tr| {
        tr.raw_spec.as_ref().is_some_and(|att| {
            att.0.experiment == Experiment1DKind::Carbon13Decoupled
                || att.0.axis.label.eq_ignore_ascii_case("13C")
        })
    });
    if has_13c {
        return;
    }
    let Some(spec_asset) = project.spectra.iter().find(|s| {
        matches!(
            &s.storage,
            AssetStorage::RegenerateFromRecipe { recipe }
                if recipe.kind == "small_mol_13c_analytical"
        )
    }) else {
        return;
    };
    let AssetStorage::RegenerateFromRecipe { ref recipe } = spec_asset.storage else {
        return;
    };
    let smiles = recipe
        .params
        .get("smiles")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| octet.name_or_smiles_input.trim().to_string());
    if smiles.is_empty() {
        return;
    }
    let solvent = recipe
        .params
        .get("solvent")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let s = octet.prediction_solvent.trim();
            (!s.is_empty()).then_some(s)
        });
    // M5: Prefer explicit `h1_field_mhz`, then interpret `field_mhz` according to `nucleus`
    // (always dividing ¹³C Larmor frequency by the gyromagnetic ratio even at 1 GHz = 251.44 MHz);
    // fall back to the >250 MHz heuristic only for legacy recipes lacking both fields.
    let proton_mhz = if let Some(h1_mhz) = recipe
        .params
        .get("h1_field_mhz")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite() && *f > 0.0)
    {
        h1_mhz
    } else if let Some(raw_mhz) = recipe
        .params
        .get("field_mhz")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite() && *f > 0.0)
    {
        match recipe
            .params
            .get("nucleus")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_uppercase())
            .as_deref()
        {
            Some("13C") | Some("C13") => raw_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO,
            Some("1H") | Some("H1") => raw_mhz,
            _ if raw_mhz > 250.0 => raw_mhz,
            _ => raw_mhz / nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO,
        }
    } else {
        octet.spectrometer_mhz.max(200.0)
    };
    match ChemDrawPanel::predict_1d_from_smiles_standalone_with_solvent(
        &smiles, true, proton_mhz, solvent,
    ) {
        Ok((mut spec_13c, _label)) => {
            let base_title = spec_asset.title.trim();
            spec_13c.name = if base_title.to_ascii_lowercase().contains("predicted") {
                base_title.to_string()
            } else if base_title.is_empty() {
                "Predicted 13C".to_string()
            } else {
                format!("Predicted 13C — {base_title}")
            };
            if spec_13c.solvent.is_none() {
                spec_13c.solvent = solvent.map(str::to_string);
            }
            let color = default_trace_color(stack1d.traces.len());
            let trace = Trace1d::from_spectrum1d(spec_asset.id.clone(), 0.0, spec_13c)
                .with_color(color)
                .with_demo(true)
                .with_predicted(true);
            stack1d.traces.push(trace);
        }
        Err(e) => {
            summary.warnings.push(format!(
                "could not synthesize 13C spectrum from recipe '{}': {e}",
                spec_asset.id
            ));
        }
    }
}

/// Hydrate one of the 8 built-in starting points from [`load_builtin_starting_point`] into a
/// playable [`FerricProject`] with real small-molecule scenes and 1D traces where appropriate.
pub fn hydrate_builtin_starting_point(starter_id: &str) -> Result<FerricProject, String> {
    let mut base = load_builtin_starting_point(starter_id).map_err(|e| e.to_string())?;
    base.kind = ProjectKind::StartingPoint;

    match starter_id {
        "small-mol-ethyl-2-acetoxybenzoate" => {
            let octet = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
            let (tr, rois) = build_showcase_small_molecule_1h_trace();
            let mut stack1d = Stack1dState::with_traces(vec![tr]);
            stack1d.ref_trace_idx = 0;
            stack1d.roi_regions = rois;
            stack1d.target_total_protons = 12.0;
            stack1d.solvent_choice = "CDCl3".to_string();
            stack1d.small_mol_3zone_mode = true;
            calibrate_stack1d_roi_scale(&mut stack1d, 12.0);
            stack1d.fit_full_ppm_bounds();
            stack1d.refresh_active_trace_peaks_and_multiplets();
            stack1d.analyze_active_trace_multiplets();
            stack1d.sync_from_octet_workbench(&octet, &[]);

            let (snap, mut assets) = SmallMolSnapshot::capture(&stack1d, &octet, None)?;
            // Preserve the starter's 13C recipe asset alongside the embedded 1H trace arrays.
            for spec in base.spectra {
                if spec.id == "spec_13c" {
                    assets.push(spec);
                }
            }
            base.small_molecule = Some(snap.to_json_value()?);
            base.spectra = assets;
            base.storage_mode = StorageMode::AutoHybrid {
                max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
            };
            base.sync_manifest();
            Ok(base)
        }
        "small-mol-aspirin-1h-13c" | "small-mol-ibuprofen-chiral" => {
            let smiles = base
                .small_molecule
                .as_ref()
                .and_then(|v| v.get("smiles"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let solvent = base
                .small_molecule
                .as_ref()
                .and_then(|v| v.get("solvent"))
                .and_then(Value::as_str)
                .unwrap_or("CDCl3")
                .to_string();
            let field_mhz = base
                .small_molecule
                .as_ref()
                .and_then(|v| v.get("field_mhz"))
                .and_then(Value::as_f64)
                .unwrap_or(400.0);

            let mut mol = parse_smiles(&smiles)
                .map_err(|e| format!("failed to parse starter SMILES {smiles:?}: {e}"))?;
            clean_2d(&mut mol);
            let scene = molecule_to_render_scene(&mol);

            let mut octet = ChemDrawPanel::new();
            octet.scene = scene;
            octet.name_or_smiles_input = base.title.clone();
            octet.prediction_solvent = solvent.clone();
            octet.spectrometer_mhz = field_mhz;
            octet.selected_atoms.clear();
            octet.fit_camera_to_scene();
            octet.recompute_live_analytics();

            let (trace, rois, target_h) = if starter_id == "small-mol-aspirin-1h-13c" {
                build_aspirin_starter_1h_trace(&base.title, field_mhz, &solvent)
            } else {
                build_ibuprofen_starter_1h_trace(&base.title, field_mhz, &solvent)
            };
            let mut stack1d = Stack1dState::with_traces(vec![trace]);
            stack1d.ref_trace_idx = 0;
            stack1d.solvent_choice = solvent;
            stack1d.small_mol_3zone_mode = true;
            stack1d.target_total_protons = target_h;
            stack1d.roi_regions = rois;
            calibrate_stack1d_roi_scale(&mut stack1d, target_h);
            stack1d.fit_full_ppm_bounds();
            stack1d.refresh_active_trace_peaks_and_multiplets();
            stack1d.analyze_active_trace_multiplets();
            stack1d.sync_from_octet_workbench(&octet, &[]);

            let (snap, mut assets) = SmallMolSnapshot::capture(&stack1d, &octet, None)?;
            for spec in base.spectra {
                if spec.id == "spec_13c" {
                    assets.push(spec);
                }
            }
            base.small_molecule = Some(snap.to_json_value()?);
            base.spectra = assets;
            base.storage_mode = StorageMode::AutoHybrid {
                max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
            };
            base.sync_manifest();
            Ok(base)
        }
        "protein-gb1-idp-hn" => {
            // GB1 is a folded beta-grasp domain, not an IDP; keep the legacy ID for compatibility.
            base.title = "GB1 Backbone (56 aa)".to_string();
            base.session.protein_name = "GB1".to_string();
            base.tags.retain(|t| t != "idp");
            base.sync_manifest();
            Ok(base)
        }
        "blank-small-molecule" => {
            let mut octet = ChemDrawPanel::new();
            octet.scene = RenderScene::new();
            octet.name_or_smiles_input.clear();
            octet.prediction_solvent = "CDCl3".to_string();
            octet.experimental_solvent = None;
            octet.spectrometer_mhz = 500.0;
            octet.selected_atoms.clear();
            octet.show_unified_workbench = true;
            octet.fit_camera_to_scene();
            octet.recompute_live_analytics();

            let mut stack1d = Stack1dState::default();
            stack1d.small_mol_3zone_mode = true;
            stack1d.view_ppm_min = 0.0;
            stack1d.view_ppm_max = 10.0;
            let (snap, assets) = SmallMolSnapshot::capture(&stack1d, &octet, None)?;
            base.small_molecule = Some(snap.to_json_value()?);
            base.spectra = assets;
            base.storage_mode = StorageMode::Compact;
            base.sync_manifest();
            Ok(base)
        }
        _ => Ok(base),
    }
}

/// Build a compact recipe/structure-only `#p=v1:` share link from live workbench state.
///
/// Paths, authors, timestamps, private notes, and secret-matching JSON keys are always scrubbed
/// by [`encode_share_fragment_with_title_mode`]; `sanitize` toggles blind-review redaction of the
/// project title, ID, protein name, and spectrum titles.
pub fn create_share_link_from_workbench(
    base_url: &str,
    session: &WorkbenchSessionState,
    stack1d: &Stack1dState,
    octet: &ChemDrawPanel,
    title: &str,
    sanitize: bool,
) -> Result<ShareLinkOutput, String> {
    create_share_link_from_workbench_with_view(
        base_url, session, stack1d, octet, title, sanitize, false,
    )
}

/// Build a `#p=v1:` share link, keeping protein `session` data when `prefer_protein` is `true`
/// and explicitly flagging [`ShareLinkOutput::protein_data_omitted`] or
/// [`ShareLinkOutput::small_molecule_data_omitted`] whenever the other domain's data is omitted.
pub fn create_share_link_from_workbench_with_view(
    base_url: &str,
    session: &WorkbenchSessionState,
    stack1d: &Stack1dState,
    octet: &ChemDrawPanel,
    title: &str,
    sanitize: bool,
    prefer_protein: bool,
) -> Result<ShareLinkOutput, String> {
    session
        .validate_invariants()
        .map_err(|e| format!("invalid workbench session state: {e}"))?;

    let has_protein_data = !session.sequence.is_empty()
        || !session.peaks.is_empty()
        || !session.assignments.is_empty()
        || !session.reference_shifts.is_empty();
    const DEMO_SHOWCASE_ROI_LABELS: &[&str] = &[
        "Ar-H6 (1H)",
        "Ar-H4 (1H)",
        "Ar-H5 (1H)",
        "Ar-H3 (1H)",
        "OCH2 (2H)",
        "COCH3 (3H)",
        "CH3 (3H)",
    ];
    let has_user_molecule = octet.has_user_molecule_work();
    let has_user_1d_traces = stack1d.traces.iter().any(|t| !t.is_demo);
    let has_user_1d_annotations = stack1d.traces.is_empty()
        && (!stack1d.picked_peaks.is_empty() || !stack1d.roi_regions.is_empty());
    let has_user_roi_on_demo = !stack1d.traces.is_empty()
        && !has_user_1d_traces
        && stack1d
            .roi_regions
            .iter()
            .any(|r| !DEMO_SHOWCASE_ROI_LABELS.contains(&r.label.as_str()));
    let has_small_mol_work =
        has_user_molecule || has_user_1d_traces || has_user_1d_annotations || has_user_roi_on_demo;
    let has_any_small_mol_for_share = has_small_mol_work
        || !stack1d.traces.is_empty()
        || !stack1d.picked_peaks.is_empty()
        || !stack1d.roi_regions.is_empty()
        || stack1d.small_mol_3zone_mode;
    let keep_protein = has_protein_data && (prefer_protein || !has_any_small_mol_for_share);
    let is_small_mol_share =
        !keep_protein && (has_any_small_mol_for_share || !octet.scene.is_empty());
    let protein_data_omitted = has_protein_data && is_small_mol_share;
    let small_molecule_data_omitted = keep_protein && has_small_mol_work;
    let share_session = if is_small_mol_share {
        // Strip unrelated protein peak/assignment tables so default small-molecule demo links stay < 8 KiB.
        WorkbenchSessionState {
            protein_name: session.protein_name.clone(),
            chain_code: session.chain_code.clone(),
            ..WorkbenchSessionState::default()
        }
    } else {
        session.clone()
    };
    let mut project = FerricProject::new("share-snapshot", title, share_session);
    project.kind = ProjectKind::StartingPoint;
    project.storage_mode = StorageMode::Compact;

    if keep_protein && has_any_small_mol_for_share {
        // When sharing from Assign view with protein data + 1D traces, omit heavy small-mol
        // payloads so the protein session fits within the URL fragment budget.
        let empty_stack = Stack1dState::default();
        let empty_octet = ChemDrawPanel::new();
        let (snap, recipe_assets) =
            SmallMolSnapshot::compact_for_share_link(&empty_stack, &empty_octet);
        let mut snap_val = snap.to_json_value()?;
        compact_snapshot_json_for_share(&mut snap_val);
        project.small_molecule = Some(snap_val);
        project.spectra = recipe_assets;
    } else {
        let (snap, recipe_assets) = SmallMolSnapshot::compact_for_share_link(stack1d, octet);
        let mut snap_val = snap.to_json_value()?;
        compact_snapshot_json_for_share(&mut snap_val);
        project.small_molecule = Some(snap_val);
        project.spectra = recipe_assets;
    }
    project.sync_manifest();

    let encoded =
        encode_share_fragment_with_title_mode(&project, sanitize).map_err(|e| e.to_string())?;
    let raw_payload = encoded
        .fragment
        .strip_prefix(URL_FRAGMENT_PREFIX)
        .unwrap_or(&encoded.fragment);
    let formatted = format_project_hash_fragment(raw_payload)?;
    let url = format!(
        "{}{}",
        base_url.trim().trim_end_matches('#'),
        formatted.fragment
    );
    let warning = if protein_data_omitted {
        let note = "Protein data was omitted from this small-molecule share link; switch to Assign view to share protein data.";
        Some(match formatted.warning {
            Some(existing) => format!("{existing} {note}"),
            None => note.to_string(),
        })
    } else if small_molecule_data_omitted {
        let note = "1D spectrum / small-molecule work was omitted from this protein share link; switch to Small Molecule view to share small-molecule data.";
        Some(match formatted.warning {
            Some(existing) => format!("{existing} {note}"),
            None => note.to_string(),
        })
    } else {
        formatted.warning
    };
    Ok(ShareLinkOutput {
        url,
        fragment: formatted.fragment,
        byte_len: encoded.byte_len,
        exceeds_warn_threshold: encoded.exceeds_warn_threshold,
        warning,
        protein_data_omitted,
        small_molecule_data_omitted,
    })
}

/// Decode a `#p=v1:` URL location hash fragment into a validated [`FerricProject`].
pub fn project_from_share_fragment(hash: &str) -> Result<FerricProject, String> {
    let payload = parse_project_hash_fragment(hash)?
        .ok_or_else(|| "URL fragment does not contain a #p=v1: project payload".to_string())?;
    let full = format!("{URL_FRAGMENT_PREFIX}{payload}");
    decode_share_fragment(&full).map_err(|e| e.to_string())
}

/// Detect whether a dragged-and-dropped file represents a `.ferric` or `.ferric-template` archive
/// using extension matching or the fixed-offset ZIP entry #0 `mimetype` magic bytes.
pub fn is_ferric_project_drop(filename: &str, bytes: &[u8]) -> bool {
    is_project_filename(filename)
        || is_template_filename(filename)
        || has_ferric_zip_mimetype_header(bytes)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn compact_snapshot_json_for_share(val: &mut Value) {
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    obj.retain(|k, v| {
        if k == "format"
            || k == "snapshot_version"
            || k == "chem_canvas"
            || k == "octet"
            || k == "view"
            || k == "overlays"
        {
            return true;
        }
        !is_empty_json_value(v)
    });
    let canvas_key = if obj.contains_key("chem_canvas") {
        "chem_canvas"
    } else {
        "octet"
    };
    if let Some(canvas) = obj.get_mut(canvas_key).and_then(Value::as_object_mut) {
        canvas.retain(|k, v| k == "scene" || !is_empty_json_value(v));
    }
    if let Some(sigs) = obj.get_mut("fitted_signals").and_then(Value::as_array_mut) {
        for sig in sigs {
            if let Some(so) = sig.as_object_mut() {
                so.retain(|_, v| !is_empty_json_value(v));
            }
        }
    }
    if let Some(peaks) = obj.get_mut("picked_peaks").and_then(Value::as_array_mut) {
        for pk in peaks {
            if let Some(po) = pk.as_object_mut() {
                po.retain(|_, v| !is_empty_json_value(v));
            }
        }
    }
    if let Some(view) = obj.get_mut("view").and_then(Value::as_object_mut) {
        view.retain(|_, v| !is_empty_json_value(v));
    }
    if let Some(ov) = obj.get_mut("overlays").and_then(Value::as_object_mut) {
        ov.retain(|_, v| !is_empty_json_value(v));
    }
}

fn is_empty_json_value(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

fn has_ferric_zip_mimetype_header(bytes: &[u8]) -> bool {
    // PKWARE local file header: 30 bytes + 8-byte filename "mimetype" = payload at offset 38.
    if bytes.len() < 38 || &bytes[0..4] != b"PK\x03\x04" {
        return false;
    }
    let method = u16::from_le_bytes([bytes[8], bytes[9]]);
    let comp_len = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
    let uncomp_len = u32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]) as usize;
    let name_len = u16::from_le_bytes([bytes[26], bytes[27]]);
    let extra_len = u16::from_le_bytes([bytes[28], bytes[29]]);
    if method != 0 || name_len != 8 || extra_len != 0 || &bytes[30..38] != b"mimetype" {
        return false;
    }
    if comp_len != uncomp_len {
        return false;
    }
    let end = match 38usize.checked_add(uncomp_len) {
        Some(e) if e <= bytes.len() => e,
        _ => return false,
    };
    let mime = &bytes[38..end];
    mime == FERRIC_PROJECT_MIME.as_bytes() || mime == FERRIC_TEMPLATE_MIME.as_bytes()
}

fn build_trace_array_asset(
    id: &str,
    title: &str,
    experiment: &str,
    values: &[f64],
    bit_groom_codec: Option<ArrayCodec>,
) -> SpectrumAsset {
    let (data, codec_override) = match bit_groom_codec {
        Some(codec) => {
            let f32_vals: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            (ArrayData::F32(f32_vals), Some(codec))
        }
        None => (
            ArrayData::F64(values.to_vec()),
            Some(ArrayCodec::ShuffleDeltaDeflateF64),
        ),
    };
    let sha256 = data.sha256_hex();
    SpectrumAsset {
        id: id.to_string(),
        title: title.to_string(),
        experiment: experiment.to_string(),
        dims: vec![data.len()],
        sha256: sha256.clone(),
        storage: AssetStorage::Linked {
            relative_path: format!("{}.bin", sanitize_slug(id)),
            original_path_hint: None,
            expected_sha256: sha256,
        },
        storage_override: None,
        codec_override,
        notes: None,
        inline_data: Some(data),
    }
}

fn canonical_scene_nucleus(raw: &str) -> &'static str {
    let up = raw.trim().to_ascii_uppercase();
    if up.contains("13C") || up == "C13" || up == "C" {
        "13C"
    } else if up.contains("19F") || up == "F19" {
        "19F"
    } else if up.contains("31P") || up == "P31" {
        "31P"
    } else if up.contains("15N") || up == "N15" {
        "15N"
    } else {
        "1H"
    }
}

fn scene_spec_matches_trace(spec: &SceneSpectrum1D, tr: &Trace1d) -> bool {
    if spec.title.as_deref() != Some(tr.label.as_str()) {
        return false;
    }
    if canonical_scene_nucleus(&spec.nucleus) != crate::workbook::trace_1d_nucleus(tr) {
        return false;
    }
    let Some((tr_lo, tr_hi)) = tr.ppm_bounds() else {
        return false;
    };
    let spec_lo = spec.ppm_min.min(spec.ppm_max);
    let spec_hi = spec.ppm_min.max(spec.ppm_max);
    let span = (tr_hi - tr_lo).abs().max(1.0);
    let tol = (0.05 * span).max(0.5);
    (spec_lo - tr_lo).abs() <= tol && (spec_hi - tr_hi).abs() <= tol
}

fn lookup_asset_f64(spectra: &[SpectrumAsset], id: &str) -> Option<Vec<f64>> {
    let asset = spectra.iter().find(|s| s.id == id)?;
    match asset.inline_data.as_ref()? {
        ArrayData::F64(v) => Some(v.clone()),
        ArrayData::F32(v) => Some(v.iter().map(|&x| x as f64).collect()),
    }
}

fn sanitize_slug(id: &str) -> String {
    let slug: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if slug.is_empty() {
        "trace".to_string()
    } else {
        slug
    }
}

fn molecule_to_render_scene(mol: &Molecule) -> RenderScene {
    let mut scene = RenderScene::new();
    let avg_bond_len = if mol.bonds.is_empty() {
        1.54
    } else {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for b in &mol.bonds {
            if let (Some(a), Some(c)) = (mol.atoms.get(b.a), mol.atoms.get(b.b)) {
                let d = (a.x - c.x).hypot(a.y - c.y);
                if d > 1e-4 {
                    sum += d;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            sum / cnt as f64
        } else {
            1.54
        }
    };
    let scale = if avg_bond_len > 1e-3 {
        1.0 / avg_bond_len
    } else {
        1.0 / 1.54
    };
    for a in &mol.atoms {
        let mut sa = SceneAtom::new(&a.symbol, a.x * scale, a.y * scale);
        sa.charge = a.formal_charge;
        sa.text = a.superatom_label.clone();
        sa.z = a.z_coord.unwrap_or(0.0) * scale;
        scene.add_atom(sa);
    }
    for b in &mol.bonds {
        let ord = match b.kind {
            BondKind::Double => BondOrder::Double,
            BondKind::Triple => BondOrder::Triple,
            BondKind::Aromatic => BondOrder::Aromatic,
            BondKind::Hydrogen => BondOrder::HydrogenBond,
            BondKind::Dative | BondKind::Ionic => BondOrder::Single,
            _ => BondOrder::Single,
        };
        let mut sb = SceneBond::new(b.a, b.b, ord);
        sb.stereo = match b.kind {
            BondKind::WedgeUp => BondStereo::UpWedge,
            BondKind::HashDown => BondStereo::DownHash,
            BondKind::HollowWedge => BondStereo::UpHollow,
            BondKind::Wavy => BondStereo::Wavy,
            BondKind::Dative => BondStereo::Dative,
            BondKind::Bold => BondStereo::Bold,
            BondKind::Dashed => BondStereo::Dashed,
            _ => BondStereo::None,
        };
        scene.add_bond(sb);
    }
    let [cx, cy] = scene.atom_centroid();
    scene.translate(-cx, -cy);
    scene
}

fn add_complex_lorentzian(
    real: &mut [f64],
    imag: &mut [f64],
    axis: &AxisPpm,
    center_ppm: f64,
    fwhm_hz: f64,
    integral_area: f64,
) {
    let mhz = axis.obs_mhz.max(60.0);
    let gamma_ppm = (0.5 * fwhm_hz / mhz).max(1e-6);
    let g2 = gamma_ppm * gamma_ppm;
    let inv_pi = 1.0 / std::f64::consts::PI;
    for (i, (r_slot, im_slot)) in real
        .iter_mut()
        .zip(imag.iter_mut())
        .take(axis.size)
        .enumerate()
    {
        let dp = axis.index_to_ppm(i as f64) - center_ppm;
        let denom = dp * dp + g2;
        *r_slot += integral_area * inv_pi * gamma_ppm / denom;
        *im_slot += integral_area * inv_pi * (-dp) / denom;
    }
}

fn add_qm_spin_system_complex(
    real: &mut [f64],
    imag: &mut [f64],
    axis: &AxisPpm,
    system: &QmSpinSystem,
    fwhm_hz: f64,
) {
    let transitions =
        simulate_qm_transitions(system, 1e-6).expect("starter QM spin system must validate");
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(transitions.len());
    for tr in transitions {
        if let Some((last_ppm, last_amp)) = merged.last_mut() {
            if (*last_ppm - tr.shift_ppm).abs() <= 1e-7 {
                let total = *last_amp + tr.intensity;
                if total > 0.0 {
                    *last_ppm = (*last_ppm * *last_amp + tr.shift_ppm * tr.intensity) / total;
                    *last_amp = total;
                }
                continue;
            }
        }
        merged.push((tr.shift_ppm, tr.intensity));
    }
    for (shift_ppm, intensity) in merged {
        add_complex_lorentzian(real, imag, axis, shift_ppm, fwhm_hz, intensity);
    }
}

fn add_deterministic_1h_noise(real: &mut [f64], seed: u64, scale: f64) {
    let mut s = seed;
    for r in real {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 32) as f64 / (u32::MAX as f64)) - 0.5;
        *r += u * scale;
    }
}

fn calibrate_stack1d_roi_scale(stack: &mut Stack1dState, target_protons: f64) {
    if target_protons <= 0.0 || stack.traces.is_empty() || stack.roi_regions.is_empty() {
        return;
    }
    let tr = &stack.traces[stack.safe_ref_trace_idx()];
    let raw_sum: f64 = stack
        .roi_regions
        .iter()
        .map(|roi| {
            let (lo, hi) = roi.ordered_bounds();
            integrate_trace_region_f64(tr, lo, hi, roi.edge_baseline_correction).max(0.0)
        })
        .sum();
    if raw_sum > 1e-12 {
        stack.integral_norm_scale = target_protons / raw_sum;
    }
}

fn build_aspirin_starter_1h_trace(
    title: &str,
    field_mhz: f64,
    solvent: &str,
) -> (Trace1d, Vec<RoiRegion1d>, f64) {
    let n_pts = 32_768usize;
    let obs_mhz = field_mhz.max(200.0);
    let axis = AxisPpm::from_bounds("1H", n_pts, 12.20, -0.40, obs_mhz);
    let mut real = vec![0.0_f64; n_pts];
    let mut imag = vec![0.0_f64; n_pts];

    // 1. Aromatic ABCD 4-spin system (H-6 dd 8.12, H-4 td 7.62, H-5 td 7.35, H-3 dd 7.14).
    let aromatic = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-6", 8.120),
            QmSpin::new("H-4", 7.620),
            QmSpin::new("H-5", 7.350),
            QmSpin::new("H-3", 7.140),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 7.80), // J(H-6, H-5)
            QmCoupling::new(2, 1, 7.50), // J(H-5, H-4)
            QmCoupling::new(1, 3, 8.10), // J(H-4, H-3)
            QmCoupling::new(0, 1, 1.70), // J(H-6, H-4)
            QmCoupling::new(2, 3, 1.20), // J(H-5, H-3)
        ],
        field_mhz: obs_mhz,
    };
    add_qm_spin_system_complex(&mut real, &mut imag, &axis, &aromatic, 1.05);

    // 2. Acetyl methyl singlet (3H @ 2.350 ppm) and carboxylic acid broad singlet (1H @ 11.150 ppm).
    add_complex_lorentzian(&mut real, &mut imag, &axis, 2.350, 1.05, 3.0);
    add_complex_lorentzian(&mut real, &mut imag, &axis, 11.150, 6.00, 1.0);

    // Residual CHCl3 (7.260 ppm) and TMS reference (0.000 ppm), outside calibrated ROIs.
    add_complex_lorentzian(&mut real, &mut imag, &axis, 7.260, 0.95, 0.14);
    add_complex_lorentzian(&mut real, &mut imag, &axis, 0.000, 1.00, 0.16);
    add_deterministic_1h_noise(&mut real, 0xA591_1001_u64, 0.012);

    let mut spec = Spectrum1D::new(
        format!("{title} ¹H"),
        Experiment1DKind::Proton1D,
        axis,
        real,
        Some(imag),
    );
    spec.solvent = Some(solvent.to_string());
    let trace = Trace1d::from_spectrum1d("small-mol-aspirin-1h-13c_1h", 0.0, spec)
        .with_color(default_trace_color(0))
        .with_demo(true);

    let rois = vec![
        RoiRegion1d::new("COOH (1H)", 10.90, 11.40),
        RoiRegion1d::new("Ar-H6 (1H)", 8.04, 8.20),
        RoiRegion1d::new("Ar-H4 (1H)", 7.54, 7.70),
        RoiRegion1d::new("Ar-H5 (1H)", 7.29, 7.42),
        RoiRegion1d::new("Ar-H3 (1H)", 7.06, 7.21),
        RoiRegion1d::new("COCH3 (3H)", 2.29, 2.41),
    ];
    (trace, rois, 8.0)
}

fn build_ibuprofen_starter_1h_trace(
    title: &str,
    field_mhz: f64,
    solvent: &str,
) -> (Trace1d, Vec<RoiRegion1d>, f64) {
    let n_pts = 32_768usize;
    let obs_mhz = field_mhz.max(200.0);
    let axis = AxisPpm::from_bounds("1H", n_pts, 12.20, -0.40, obs_mhz);
    let mut real = vec![0.0_f64; n_pts];
    let mut imag = vec![0.0_f64; n_pts];

    // 1. Aromatic AA'BB' doublets (2H @ 7.220, 2H @ 7.100, J = 8.1 Hz).
    let aromatic = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-2", 7.220),
            QmSpin::new("H-6", 7.220),
            QmSpin::new("H-3", 7.100),
            QmSpin::new("H-5", 7.100),
        ],
        couplings: vec![QmCoupling::new(0, 2, 8.10), QmCoupling::new(1, 3, 8.10)],
        field_mhz: obs_mhz,
    };
    add_qm_spin_system_complex(&mut real, &mut imag, &axis, &aromatic, 1.05);

    // 2. Chiral benzylic CH quartet (1H @ 3.720) coupled to alpha-CH3 doublet (3H @ 1.500, J = 7.2 Hz).
    let chiral = QmSpinSystem {
        spins: vec![
            QmSpin::new("CH", 3.720),
            QmSpin::new("Me-a", 1.500),
            QmSpin::new("Me-b", 1.500),
            QmSpin::new("Me-c", 1.500),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.20),
            QmCoupling::new(0, 2, 7.20),
            QmCoupling::new(0, 3, 7.20),
        ],
        field_mhz: obs_mhz,
    };
    add_qm_spin_system_complex(&mut real, &mut imag, &axis, &chiral, 1.05);

    // 3. Isobutyl CH2 doublet (2H @ 2.450, J = 7.2 Hz).
    let j_ch2 = 7.20 / obs_mhz;
    for sgn in [-0.5_f64, 0.5] {
        add_complex_lorentzian(&mut real, &mut imag, &axis, 2.450 + sgn * j_ch2, 1.05, 1.0);
    }

    // 4. Isobutyl CH nonet multiplet (1H @ 1.850, J ~ 6.8 Hz; binomial 1:8:28:56:70:56:28:8:1 / 256).
    let j_ch = 6.80 / obs_mhz;
    let nonet = [1.0_f64, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0];
    for (k, &w) in nonet.iter().enumerate() {
        let offset = (k as f64 - 4.0) * j_ch;
        add_complex_lorentzian(&mut real, &mut imag, &axis, 1.850 + offset, 1.05, w / 256.0);
    }

    // 5. Isobutyl 2xCH3 doublet (6H @ 0.900, J = 6.6 Hz).
    let j_ime = 6.60 / obs_mhz;
    for sgn in [-0.5_f64, 0.5] {
        add_complex_lorentzian(&mut real, &mut imag, &axis, 0.900 + sgn * j_ime, 1.05, 3.0);
    }

    // 6. Carboxylic acid broad singlet (1H @ 11.100 ppm) + TMS (0.000 ppm).
    add_complex_lorentzian(&mut real, &mut imag, &axis, 11.100, 6.00, 1.0);
    add_complex_lorentzian(&mut real, &mut imag, &axis, 0.000, 1.00, 0.20);
    add_deterministic_1h_noise(&mut real, 0x1B09_2002_u64, 0.012);

    let mut spec = Spectrum1D::new(
        format!("{title} ¹H"),
        Experiment1DKind::Proton1D,
        axis,
        real,
        Some(imag),
    );
    spec.solvent = Some(solvent.to_string());
    let trace = Trace1d::from_spectrum1d("small-mol-ibuprofen-chiral_1h", 0.0, spec)
        .with_color(default_trace_color(0))
        .with_demo(true);

    let rois = vec![
        RoiRegion1d::new("COOH (1H)", 10.85, 11.35),
        RoiRegion1d::new("Ar-H2,6 (2H)", 7.16, 7.28),
        RoiRegion1d::new("Ar-H3,5 (2H)", 7.04, 7.155),
        RoiRegion1d::new("CH (1H)", 3.65, 3.79),
        RoiRegion1d::new("iBu-CH2 (2H)", 2.39, 2.51),
        RoiRegion1d::new("iBu-CH (1H)", 1.75, 1.95),
        RoiRegion1d::new("a-CH3 (3H)", 1.44, 1.56),
        RoiRegion1d::new("iBu-2xCH3 (6H)", 0.84, 0.96),
    ];
    (trace, rois, 18.0)
}

fn apply_view_snapshot(stack: &mut Stack1dState, v: &Stack1dViewSnapshot) {
    stack.view_mode = v.view_mode;
    stack.covariate_kind = v.covariate_kind;
    stack.ref_trace_idx = v.ref_trace_idx;
    stack.view_ppm_min = v.view_ppm_min;
    stack.view_ppm_max = v.view_ppm_max;
    stack.y_gain = v.y_gain;
    stack.baseline_y_frac = v.baseline_y_frac;
    stack.stack_vertical_step_px = v.stack_vertical_step_px;
    stack.stack_tilt_deg = v.stack_tilt_deg;
    stack.stack_reverse_order = v.stack_reverse_order;
    stack.diff_alpha_mode = v.diff_alpha_mode;
    stack.manual_alpha = v.manual_alpha;
    stack.diff_ref_ppm_min = v.diff_ref_ppm_min;
    stack.diff_ref_ppm_max = v.diff_ref_ppm_max;
    stack.diff_fit_intercept = v.diff_fit_intercept;
    stack.show_scaled_ref_overlay = v.show_scaled_ref_overlay;
    stack.hide_ref_in_difference = v.hide_ref_in_difference;
    stack.heatmap_floor_frac = v.heatmap_floor_frac;
    stack.heatmap_ceil_frac = v.heatmap_ceil_frac;
    stack.heatmap_sort_by_covariate = v.heatmap_sort_by_covariate;
    stack.norm_region_ppm_min = v.norm_region_ppm_min;
    stack.norm_region_ppm_max = v.norm_region_ppm_max;
    stack.alignment_scope = v.alignment_scope;
    stack.alignment_intervals = v.alignment_intervals.clone();
    stack.roi_ratio_formula = v.roi_ratio_formula;
    stack.tool_mode = v.tool_mode;
    stack.selected_inspector_tab = v.selected_inspector_tab;
    stack.phc0_deg = v.phc0_deg;
    stack.phc1_deg = v.phc1_deg;
    stack.solvent_choice = v.solvent_choice.clone();
    stack.target_total_protons = v.target_total_protons;
    stack.journal_style = v.journal_style;
    stack.picker_min_snr = v.picker_min_snr;
    stack.estimated_noise_sigma = v.estimated_noise_sigma;
    stack.phase_pivot_mode = v.phase_pivot_mode;
    stack.phase_pivot_ppm = v.phase_pivot_ppm;
    stack.baseline_model_choice = v.baseline_model_choice;
    stack.baseline_lambda_log10 = v.baseline_lambda_log10;
    stack.baseline_bernstein_deg = v.baseline_bernstein_deg;
    stack.reprocess_lb_hz = v.reprocess_lb_hz;
    stack.reprocess_zf_factor = v.reprocess_zf_factor;
    stack.integral_norm_scale = v.integral_norm_scale;
    stack.qm_custom_try_sign_flips = v.qm_custom_try_sign_flips;
    stack.qm_custom_fit_gaussian = v.qm_custom_fit_gaussian;
    stack.predict_smiles_input = v.predict_smiles_input.clone();
    stack.prediction_solvent_override = v.prediction_solvent_override.clone();
    stack.active_octet_smiles_hint = v.active_octet_smiles_hint.clone();
    stack.predicted_overlay_label = v.predicted_overlay_label.clone();
    stack.peak_label_font_px = v.peak_label_font_px;
    stack.bottom_drawer_height = v.bottom_drawer_height;
}

fn apply_overlay_toggles(stack: &mut Stack1dState, o: &Stack1dOverlayToggles) {
    stack.show_integral_curves = o.show_integral_curves;
    stack.show_peak_labels = o.show_peak_labels;
    stack.peak_labels_in_hz = o.peak_labels_in_hz;
    stack.show_j_trees = o.show_j_trees;
    stack.show_multiplet_boxes = o.show_multiplet_boxes;
    stack.show_threshold_bar = o.show_threshold_bar;
    stack.show_predicted_overlay = o.show_predicted_overlay;
    stack.predicted_overlay_mirror = o.predicted_overlay_mirror;
    stack.show_measured_trace = o.show_measured_trace;
    stack.show_fitted_trace = o.show_fitted_trace;
    stack.show_residual_trace = o.show_residual_trace;
    stack.small_mol_3zone_mode = o.small_mol_3zone_mode;
    stack.show_right_small_mol_inspector = o.show_right_small_mol_inspector;
    stack.bottom_drawer_open = o.bottom_drawer_open;
    stack.paper_white_override = o.paper_white_override;
    stack.show_1d_analysis_drawer = o.show_1d_analysis_drawer;
    stack.show_params_card = o.show_params_card;
    stack.show_journal_card = o.show_journal_card;
}

// ---------------------------------------------------------------------------
// JSON encoding / decoding helpers
// ---------------------------------------------------------------------------

// Macros avoid importing `serde` directly while keeping `nmr-gui` on `serde_json` only.
macro_rules! opt_to_value {
    ($expr:expr) => {
        match $expr {
            Some(inner) => serde_json::to_value(inner).map_err(|e| e.to_string())?,
            None => Value::Null,
        }
    };
}

macro_rules! opt_from_field {
    ($obj:expr, $key:expr) => {
        match $obj.get($key) {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("failed to parse field {:?}: {e}", $key))?,
            ),
        }
    };
}

use opt_from_field;
use opt_to_value;
fn get_string(obj: &Map<String, Value>, key: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn get_string_or(obj: &Map<String, Value>, key: &str, default: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_string()
}

fn get_opt_string(obj: &Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn get_f64(obj: &Map<String, Value>, key: &str) -> Option<f64> {
    obj.get(key).and_then(Value::as_f64)
}

fn get_u64(obj: &Map<String, Value>, key: &str) -> Option<u64> {
    obj.get(key).and_then(Value::as_u64)
}

fn get_usize(obj: &Map<String, Value>, key: &str) -> Option<usize> {
    obj.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

fn get_bool(obj: &Map<String, Value>, key: &str, default: bool) -> bool {
    obj.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn trace_snapshot_to_value(t: &Trace1dSnapshot) -> Result<Value, String> {
    let raw_spec_meta = match &t.raw_spec_meta {
        Some(m) => json!({
            "name": m.name,
            "experiment": serde_json::to_value(&m.experiment).map_err(|e| e.to_string())?,
            "axis": {
                "label": m.axis.label,
                "size": m.axis.size,
                "first_ppm": m.axis.first_ppm,
                "step_ppm": m.axis.step_ppm,
                "obs_mhz": m.axis.obs_mhz,
            },
            "solvent": m.solvent,
            "temperature_k": m.temperature_k,
            "phase_applied": [m.phase_applied.0, m.phase_applied.1, m.phase_applied.2],
            "applied_reference_shift_ppm": m.applied_reference_shift_ppm,
            "processing_warnings": m.processing_warnings,
        }),
        None => Value::Null,
    };
    Ok(json!({
        "id": t.id,
        "label": t.label,
        "covariate": t.covariate,
        "is_descending": t.is_descending,
        "point_count": t.point_count,
        "raw_y_asset_id": t.raw_y_asset_id,
        "working_y_asset_id": t.working_y_asset_id,
        "imag_asset_id": t.imag_asset_id,
        "ppm_asset_id": t.ppm_asset_id,
        "color_rgba": t.color_rgba,
        "scale": t.scale,
        "vertical_offset": t.vertical_offset,
        "shift_offset_ppm": t.shift_offset_ppm,
        "alpha_override": t.alpha_override,
        "visible": t.visible,
        "overlay_pinned": t.overlay_pinned,
        "locked": t.locked,
        "is_demo": t.is_demo,
        "is_predicted": t.is_predicted,
        "raw_spec_meta": raw_spec_meta,
        "curation": {
            "initialized": t.curation.initialized,
            "picked_peaks": t.curation.picked_peaks.iter().map(peak_snapshot_to_value).collect::<Vec<_>>(),
            "user_rois": t.curation.user_rois.iter().map(roi_snapshot_to_value).collect::<Vec<_>>(),
            "integral_norm_scale": t.curation.integral_norm_scale,
            "phc0_deg": t.curation.phc0_deg,
            "phc1_deg": t.curation.phc1_deg,
            "phase_pivot_ppm": t.curation.phase_pivot_ppm,
            "view_bounds": t.curation.view_bounds.map(|(a, b, c)| vec![a, b, c]),
        }
    }))
}

fn trace_snapshot_from_value(v: &Value) -> Result<Trace1dSnapshot, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| "trace snapshot must be a JSON object".to_string())?;
    let color_rgba = obj
        .get("color_rgba")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .map(|a| {
            [
                a[0].as_u64().unwrap_or(56) as u8,
                a[1].as_u64().unwrap_or(189) as u8,
                a[2].as_u64().unwrap_or(248) as u8,
                a[3].as_u64().unwrap_or(255) as u8,
            ]
        })
        .unwrap_or_else(|| default_trace_color(0));

    let raw_spec_meta = match obj.get("raw_spec_meta") {
        None | Some(Value::Null) => None,
        Some(mv) => {
            let mo = mv
                .as_object()
                .ok_or_else(|| "raw_spec_meta must be an object".to_string())?;
            let ao = mo
                .get("axis")
                .and_then(Value::as_object)
                .ok_or_else(|| "raw_spec_meta missing 'axis'".to_string())?;
            let exp: Experiment1DKind = serde_json::from_value(
                mo.get("experiment")
                    .cloned()
                    .ok_or_else(|| "raw_spec_meta missing 'experiment'".to_string())?,
            )
            .map_err(|e| format!("failed to parse Experiment1DKind: {e}"))?;
            let phase_applied = mo
                .get("phase_applied")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .map(|a| {
                    (
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(0.0),
                        a[2].as_f64().unwrap_or(0.0),
                    )
                })
                .unwrap_or((0.0, 0.0, 0.0));
            let processing_warnings = mo
                .get("processing_warnings")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            Some(Spectrum1dMetaSnapshot {
                name: get_string(mo, "name"),
                experiment: exp,
                axis: AxisPpmSnapshot {
                    label: get_string_or(ao, "label", "1H"),
                    size: get_usize(ao, "size").unwrap_or(0),
                    first_ppm: get_f64(ao, "first_ppm").unwrap_or(10.0),
                    step_ppm: get_f64(ao, "step_ppm").unwrap_or(-0.001),
                    obs_mhz: get_f64(ao, "obs_mhz").unwrap_or(500.0),
                },
                solvent: get_opt_string(mo, "solvent"),
                temperature_k: get_f64(mo, "temperature_k"),
                phase_applied,
                applied_reference_shift_ppm: get_f64(mo, "applied_reference_shift_ppm"),
                processing_warnings,
            })
        }
    };

    let curation = match obj.get("curation").and_then(Value::as_object) {
        None => TraceCurationSnapshot::default(),
        Some(co) => TraceCurationSnapshot {
            initialized: get_bool(co, "initialized", false),
            picked_peaks: co
                .get("picked_peaks")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(peak_snapshot_from_value)
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
                .unwrap_or_default(),
            user_rois: co
                .get("user_rois")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(roi_snapshot_from_value)
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
                .unwrap_or_default(),
            integral_norm_scale: get_f64(co, "integral_norm_scale").unwrap_or(0.0),
            phc0_deg: get_f64(co, "phc0_deg").unwrap_or(0.0),
            phc1_deg: get_f64(co, "phc1_deg").unwrap_or(0.0),
            phase_pivot_ppm: get_f64(co, "phase_pivot_ppm").unwrap_or(0.0),
            view_bounds: co
                .get("view_bounds")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .map(|a| {
                    (
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(10.0),
                        a[2].as_f64().unwrap_or(1.0),
                    )
                }),
        },
    };

    Ok(Trace1dSnapshot {
        id: get_string(obj, "id"),
        label: get_string(obj, "label"),
        covariate: get_f64(obj, "covariate").unwrap_or(0.0),
        is_descending: get_bool(obj, "is_descending", true),
        point_count: get_usize(obj, "point_count").unwrap_or(0),
        raw_y_asset_id: get_string(obj, "raw_y_asset_id"),
        working_y_asset_id: get_opt_string(obj, "working_y_asset_id"),
        imag_asset_id: get_opt_string(obj, "imag_asset_id"),
        ppm_asset_id: get_opt_string(obj, "ppm_asset_id"),
        color_rgba,
        scale: get_f64(obj, "scale").unwrap_or(1.0),
        vertical_offset: get_f64(obj, "vertical_offset").unwrap_or(0.0),
        shift_offset_ppm: get_f64(obj, "shift_offset_ppm").unwrap_or(0.0),
        alpha_override: get_f64(obj, "alpha_override"),
        visible: get_bool(obj, "visible", true),
        overlay_pinned: get_bool(obj, "overlay_pinned", false),
        locked: get_bool(obj, "locked", false),
        is_demo: get_bool(obj, "is_demo", false),
        is_predicted: get_bool(obj, "is_predicted", false),
        raw_spec_meta,
        curation,
    })
}

fn roi_snapshot_to_value(r: &RoiRegionSnapshot) -> Value {
    json!({
        "label": r.label,
        "ppm_min": r.ppm_min,
        "ppm_max": r.ppm_max,
        "edge_baseline_correction": r.edge_baseline_correction,
    })
}

fn roi_snapshot_from_value(v: &Value) -> Result<RoiRegionSnapshot, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "ROI snapshot must be an object".to_string())?;
    Ok(RoiRegionSnapshot {
        label: get_string(o, "label"),
        ppm_min: get_f64(o, "ppm_min").unwrap_or(0.0),
        ppm_max: get_f64(o, "ppm_max").unwrap_or(1.0),
        edge_baseline_correction: get_bool(o, "edge_baseline_correction", false),
    })
}

fn peak_snapshot_to_value(p: &Peak1dSnapshot) -> Value {
    json!({
        "ppm": p.ppm,
        "hz": p.hz,
        "height": p.height,
        "snr": p.snr,
        "fwhm_hz": p.fwhm_hz,
        "note": p.note,
        "is_solvent_or_impurity": p.is_solvent_or_impurity,
    })
}

fn peak_snapshot_from_value(v: &Value) -> Result<Peak1dSnapshot, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "peak snapshot must be an object".to_string())?;
    Ok(Peak1dSnapshot {
        ppm: get_f64(o, "ppm").unwrap_or(0.0),
        hz: get_f64(o, "hz").unwrap_or(0.0),
        height: get_f64(o, "height").unwrap_or(0.0),
        snr: get_f64(o, "snr").unwrap_or(0.0),
        fwhm_hz: get_f64(o, "fwhm_hz").unwrap_or(0.0),
        note: get_string(o, "note"),
        is_solvent_or_impurity: get_bool(o, "is_solvent_or_impurity", false),
    })
}

fn fitted_signal_snapshot_to_value(s: &FittedSignalSnapshot) -> Result<Value, String> {
    Ok(json!({
        "signal_id": s.signal_id,
        "multiplet_idx": s.multiplet_idx,
        "observation_id": s.observation_id,
        "target_id": s.target_id,
        "atom_indices": s.atom_indices,
        "atom_label": s.atom_label,
        "center_ppm": s.center_ppm,
        "lo_ppm": s.lo_ppm,
        "hi_ppm": s.hi_ppm,
        "multiplicity": s.multiplicity,
        "signed_couplings_hz": s.signed_couplings_hz,
        "coupling_sign_status": serde_json::to_value(&s.coupling_sign_status).map_err(|e| e.to_string())?,
        "sign_convention_note": s.sign_convention_note,
        "line_centers_ppm": s.line_centers_ppm,
        "line_amplitudes": s.line_amplitudes,
        "fwhm_hz": s.fwhm_hz,
        "rms_residual": s.rms_residual,
        "r_squared": s.r_squared,
        "integral": s.integral,
        "qm_refined": s.qm_refined,
        "fit_model": serde_json::to_value(s.fit_model).map_err(|e| e.to_string())?,
        "last_qm_fit": match &s.last_qm_fit {
            Some(fit) => serde_json::to_value(fit).map_err(|e| e.to_string())?,
            None => Value::Null,
        },
        "shift_se_ppm": s.shift_se_ppm,
        "coupling_se_hz": s.coupling_se_hz,
        "coupling_labels": s.coupling_labels,
        "coupling_multiplicity_n": s.coupling_multiplicity_n,
        "coupling_partner_atoms": s.coupling_partner_atoms,
        "window_ppm": s.window_ppm,
        "window_fitted": s.window_fitted,
        "residual_sparkline": s.residual_sparkline,
        "rms_over_sigma": s.rms_over_sigma,
        "reciprocity_warnings": s.reciprocity_warnings,
    }))
}

fn fitted_signal_snapshot_from_value(v: &Value) -> Result<FittedSignalSnapshot, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "fitted signal snapshot must be an object".to_string())?;
    let coupling_sign_status: Vec<CouplingSignStatus> = o
        .get("coupling_sign_status")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| format!("failed to parse coupling_sign_status: {e}"))?
        .unwrap_or_default();
    let fit_model: MultipletFitModel = o
        .get("fit_model")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| format!("failed to parse fit_model: {e}"))?
        .unwrap_or(MultipletFitModel::FirstOrder);
    let last_qm_fit: Option<QmFitResult> = match o.get("last_qm_fit") {
        None | Some(Value::Null) => None,
        Some(fv) => Some(
            serde_json::from_value(fv.clone())
                .map_err(|e| format!("failed to parse last_qm_fit: {e}"))?,
        ),
    };
    Ok(FittedSignalSnapshot {
        signal_id: get_string(o, "signal_id"),
        multiplet_idx: get_usize(o, "multiplet_idx"),
        observation_id: get_opt_string(o, "observation_id"),
        target_id: get_opt_string(o, "target_id"),
        atom_indices: vec_usize(o, "atom_indices"),
        atom_label: get_string(o, "atom_label"),
        center_ppm: get_f64(o, "center_ppm").unwrap_or(0.0),
        lo_ppm: get_f64(o, "lo_ppm").unwrap_or(0.0),
        hi_ppm: get_f64(o, "hi_ppm").unwrap_or(0.0),
        multiplicity: get_string_or(o, "multiplicity", "m"),
        signed_couplings_hz: vec_f64(o, "signed_couplings_hz"),
        coupling_sign_status,
        sign_convention_note: get_string(o, "sign_convention_note"),
        line_centers_ppm: vec_f64(o, "line_centers_ppm"),
        line_amplitudes: vec_f64(o, "line_amplitudes"),
        fwhm_hz: get_f64(o, "fwhm_hz").unwrap_or(1.4),
        rms_residual: get_f64(o, "rms_residual").unwrap_or(0.0),
        r_squared: get_f64(o, "r_squared").unwrap_or(1.0),
        integral: get_f64(o, "integral").unwrap_or(1.0),
        qm_refined: get_bool(o, "qm_refined", false),
        fit_model,
        last_qm_fit,
        shift_se_ppm: get_f64(o, "shift_se_ppm"),
        coupling_se_hz: o
            .get("coupling_se_hz")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(Value::as_f64).collect())
            .unwrap_or_default(),
        coupling_labels: vec_string(o, "coupling_labels"),
        coupling_multiplicity_n: vec_usize(o, "coupling_multiplicity_n"),
        coupling_partner_atoms: o
            .get("coupling_partner_atoms")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|row| {
                        row.as_array()
                            .map(|r| {
                                r.iter()
                                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                                    .collect()
                            })
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .unwrap_or_default(),
        window_ppm: vec_f64(o, "window_ppm"),
        window_fitted: vec_f64(o, "window_fitted"),
        residual_sparkline: vec_f64(o, "residual_sparkline"),
        rms_over_sigma: get_f64(o, "rms_over_sigma"),
        reciprocity_warnings: vec_string(o, "reciprocity_warnings"),
    })
}

fn residual_window_to_value(w: &ResidualWindowSnapshot) -> Value {
    json!({
        "label": w.label,
        "lo_ppm": w.lo_ppm,
        "hi_ppm": w.hi_ppm,
        "rms_residual": w.rms_residual,
        "max_abs_residual": w.max_abs_residual,
        "r_squared": w.r_squared,
        "sparkline": w.sparkline,
        "unassigned_lines": w.unassigned_lines,
    })
}

fn residual_window_from_value(v: &Value) -> Result<ResidualWindowSnapshot, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "residual window snapshot must be an object".to_string())?;
    Ok(ResidualWindowSnapshot {
        label: get_string(o, "label"),
        lo_ppm: get_f64(o, "lo_ppm").unwrap_or(0.0),
        hi_ppm: get_f64(o, "hi_ppm").unwrap_or(0.0),
        rms_residual: get_f64(o, "rms_residual").unwrap_or(0.0),
        max_abs_residual: get_f64(o, "max_abs_residual").unwrap_or(0.0),
        r_squared: get_f64(o, "r_squared").unwrap_or(1.0),
        sparkline: vec_f64(o, "sparkline"),
        unassigned_lines: get_usize(o, "unassigned_lines").unwrap_or(0),
    })
}

fn cross_peak_to_value(cp: &CrossPeak2dSnapshot) -> Result<Value, String> {
    Ok(json!({
        "id": cp.id,
        "experiment": serde_json::to_value(&cp.experiment).map_err(|e| e.to_string())?,
        "f2_ppm": cp.f2_ppm,
        "f1_ppm": cp.f1_ppm,
        "intensity": cp.intensity,
        "atom_indices": cp.atom_indices,
        "observation_id": cp.observation_id,
        "target_id": cp.target_id,
        "label": cp.label,
    }))
}

fn cross_peak_from_value(v: &Value) -> Result<CrossPeak2dSnapshot, String> {
    let o = v
        .as_object()
        .ok_or_else(|| "cross-peak snapshot must be an object".to_string())?;
    let experiment: ExperimentKind = serde_json::from_value(
        o.get("experiment")
            .cloned()
            .ok_or_else(|| "cross-peak snapshot missing 'experiment'".to_string())?,
    )
    .map_err(|e| format!("failed to parse ExperimentKind: {e}"))?;
    Ok(CrossPeak2dSnapshot {
        id: get_string(o, "id"),
        experiment,
        f2_ppm: get_f64(o, "f2_ppm").unwrap_or(0.0),
        f1_ppm: get_f64(o, "f1_ppm").unwrap_or(0.0),
        intensity: get_f64(o, "intensity").unwrap_or(0.0),
        atom_indices: vec_usize(o, "atom_indices"),
        observation_id: get_opt_string(o, "observation_id"),
        target_id: get_opt_string(o, "target_id"),
        label: get_string(o, "label"),
    })
}

fn view_snapshot_to_value(v: &Stack1dViewSnapshot) -> Result<Value, String> {
    let diff_alpha_mode = match v.diff_alpha_mode {
        DifferenceAlphaMode::Manual => json!({ "kind": "manual" }),
        DifferenceAlphaMode::LeastSquaresRegion {
            ppm_min,
            ppm_max,
            fit_intercept,
        } => json!({
            "kind": "least_squares_region",
            "ppm_min": ppm_min,
            "ppm_max": ppm_max,
            "fit_intercept": fit_intercept,
        }),
    };
    let roi_ratio_formula = match v.roi_ratio_formula {
        RoiRatioFormula::AutoReactionOrDecay => json!({ "kind": "auto_reaction_or_decay" }),
        RoiRatioFormula::FirstOverSum => json!({ "kind": "first_over_sum" }),
        RoiRatioFormula::TargetOverRefRegion {
            target_idx,
            ref_idx,
        } => json!({
            "kind": "target_over_ref_region",
            "target_idx": target_idx,
            "ref_idx": ref_idx,
        }),
        RoiRatioFormula::RelativeToRefTrace { region_idx } => json!({
            "kind": "relative_to_ref_trace",
            "region_idx": region_idx,
        }),
    };
    let intervals: Vec<Value> = v
        .alignment_intervals
        .iter()
        .map(|iv| {
            json!({
                "ppm_min": iv.ppm_min,
                "ppm_max": iv.ppm_max,
                "max_shift_ppm": iv.max_shift_ppm,
            })
        })
        .collect();

    let mut m = Map::new();
    m.insert("view_mode".into(), json!(view_mode_str(v.view_mode)));
    m.insert(
        "covariate_kind".into(),
        json!(covariate_kind_str(v.covariate_kind)),
    );
    m.insert("ref_trace_idx".into(), json!(v.ref_trace_idx));
    m.insert("view_ppm_min".into(), json!(v.view_ppm_min));
    m.insert("view_ppm_max".into(), json!(v.view_ppm_max));
    m.insert("y_gain".into(), json!(v.y_gain));
    m.insert("baseline_y_frac".into(), json!(v.baseline_y_frac));
    m.insert(
        "stack_vertical_step_px".into(),
        json!(v.stack_vertical_step_px),
    );
    m.insert("stack_tilt_deg".into(), json!(v.stack_tilt_deg));
    m.insert("stack_reverse_order".into(), json!(v.stack_reverse_order));
    m.insert("diff_alpha_mode".into(), diff_alpha_mode);
    m.insert("manual_alpha".into(), json!(v.manual_alpha));
    m.insert("diff_ref_ppm_min".into(), json!(v.diff_ref_ppm_min));
    m.insert("diff_ref_ppm_max".into(), json!(v.diff_ref_ppm_max));
    m.insert("diff_fit_intercept".into(), json!(v.diff_fit_intercept));
    m.insert(
        "show_scaled_ref_overlay".into(),
        json!(v.show_scaled_ref_overlay),
    );
    m.insert(
        "hide_ref_in_difference".into(),
        json!(v.hide_ref_in_difference),
    );
    m.insert("heatmap_floor_frac".into(), json!(v.heatmap_floor_frac));
    m.insert("heatmap_ceil_frac".into(), json!(v.heatmap_ceil_frac));
    m.insert(
        "heatmap_sort_by_covariate".into(),
        json!(v.heatmap_sort_by_covariate),
    );
    m.insert("norm_region_ppm_min".into(), json!(v.norm_region_ppm_min));
    m.insert("norm_region_ppm_max".into(), json!(v.norm_region_ppm_max));
    m.insert(
        "alignment_scope".into(),
        json!(alignment_scope_str(v.alignment_scope)),
    );
    m.insert("alignment_intervals".into(), json!(intervals));
    m.insert("roi_ratio_formula".into(), roi_ratio_formula);
    m.insert("tool_mode".into(), json!(tool_mode_str(v.tool_mode)));
    m.insert(
        "selected_inspector_tab".into(),
        json!(inspector_tab_str(v.selected_inspector_tab)),
    );
    m.insert("phc0_deg".into(), json!(v.phc0_deg));
    m.insert("phc1_deg".into(), json!(v.phc1_deg));
    m.insert("solvent_choice".into(), json!(v.solvent_choice));
    m.insert("target_total_protons".into(), json!(v.target_total_protons));
    m.insert(
        "journal_style".into(),
        serde_json::to_value(v.journal_style).map_err(|e| e.to_string())?,
    );
    m.insert("picker_min_snr".into(), json!(v.picker_min_snr));
    m.insert(
        "estimated_noise_sigma".into(),
        json!(v.estimated_noise_sigma),
    );
    m.insert(
        "phase_pivot_mode".into(),
        json!(pivot_mode_str(v.phase_pivot_mode)),
    );
    m.insert("phase_pivot_ppm".into(), json!(v.phase_pivot_ppm));
    m.insert(
        "baseline_model_choice".into(),
        json!(baseline_model_str(v.baseline_model_choice)),
    );
    m.insert(
        "baseline_lambda_log10".into(),
        json!(v.baseline_lambda_log10),
    );
    m.insert(
        "baseline_bernstein_deg".into(),
        json!(v.baseline_bernstein_deg),
    );
    m.insert("reprocess_lb_hz".into(), json!(v.reprocess_lb_hz));
    m.insert("reprocess_zf_factor".into(), json!(v.reprocess_zf_factor));
    m.insert("integral_norm_scale".into(), json!(v.integral_norm_scale));
    m.insert(
        "qm_custom_try_sign_flips".into(),
        json!(v.qm_custom_try_sign_flips),
    );
    m.insert(
        "qm_custom_fit_gaussian".into(),
        json!(v.qm_custom_fit_gaussian),
    );
    m.insert("predict_smiles_input".into(), json!(v.predict_smiles_input));
    m.insert(
        "prediction_solvent_override".into(),
        json!(v.prediction_solvent_override),
    );
    m.insert(
        "active_chem_smiles_hint".into(),
        json!(v.active_octet_smiles_hint),
    );
    m.insert(
        "predicted_overlay_label".into(),
        json!(v.predicted_overlay_label),
    );
    m.insert("peak_label_font_px".into(), json!(v.peak_label_font_px));
    m.insert("bottom_drawer_height".into(), json!(v.bottom_drawer_height));
    Ok(Value::Object(m))
}

fn view_snapshot_from_value(o: &Map<String, Value>) -> Result<Stack1dViewSnapshot, String> {
    let diff_alpha_mode = match o.get("diff_alpha_mode").and_then(Value::as_object) {
        Some(mo) if mo.get("kind").and_then(Value::as_str) == Some("manual") => {
            DifferenceAlphaMode::Manual
        }
        Some(mo) => DifferenceAlphaMode::LeastSquaresRegion {
            ppm_min: get_f64(mo, "ppm_min").unwrap_or(1.05),
            ppm_max: get_f64(mo, "ppm_max").unwrap_or(1.35),
            fit_intercept: get_bool(mo, "fit_intercept", false),
        },
        None => DifferenceAlphaMode::default(),
    };
    let roi_ratio_formula = match o.get("roi_ratio_formula").and_then(Value::as_object) {
        Some(fo) => match fo.get("kind").and_then(Value::as_str) {
            Some("first_over_sum") => RoiRatioFormula::FirstOverSum,
            Some("target_over_ref_region") => RoiRatioFormula::TargetOverRefRegion {
                target_idx: get_usize(fo, "target_idx").unwrap_or(0),
                ref_idx: get_usize(fo, "ref_idx").unwrap_or(0),
            },
            Some("relative_to_ref_trace") => RoiRatioFormula::RelativeToRefTrace {
                region_idx: get_usize(fo, "region_idx").unwrap_or(0),
            },
            _ => RoiRatioFormula::AutoReactionOrDecay,
        },
        None => RoiRatioFormula::AutoReactionOrDecay,
    };
    let alignment_intervals = o
        .get("alignment_intervals")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_object)
                .map(|iv| {
                    AlignmentInterval::new(
                        get_f64(iv, "ppm_min").unwrap_or(0.0),
                        get_f64(iv, "ppm_max").unwrap_or(1.0),
                        get_f64(iv, "max_shift_ppm").unwrap_or(0.05),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let journal_style: PublicationStyle = o
        .get("journal_style")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| format!("failed to parse PublicationStyle: {e}"))?
        .unwrap_or(PublicationStyle::Acs);

    Ok(Stack1dViewSnapshot {
        view_mode: parse_view_mode(&get_string(o, "view_mode")),
        covariate_kind: parse_covariate_kind(&get_string(o, "covariate_kind")),
        ref_trace_idx: get_usize(o, "ref_trace_idx").unwrap_or(0),
        view_ppm_min: get_f64(o, "view_ppm_min").unwrap_or(0.0),
        view_ppm_max: get_f64(o, "view_ppm_max").unwrap_or(10.0),
        y_gain: get_f64(o, "y_gain").unwrap_or(1.0),
        baseline_y_frac: get_f64(o, "baseline_y_frac").unwrap_or(0.82) as f32,
        stack_vertical_step_px: get_f64(o, "stack_vertical_step_px").unwrap_or(26.0),
        stack_tilt_deg: get_f64(o, "stack_tilt_deg").unwrap_or(18.0),
        stack_reverse_order: get_bool(o, "stack_reverse_order", false),
        diff_alpha_mode,
        manual_alpha: get_f64(o, "manual_alpha").unwrap_or(1.0),
        diff_ref_ppm_min: get_f64(o, "diff_ref_ppm_min").unwrap_or(1.05),
        diff_ref_ppm_max: get_f64(o, "diff_ref_ppm_max").unwrap_or(1.35),
        diff_fit_intercept: get_bool(o, "diff_fit_intercept", false),
        show_scaled_ref_overlay: get_bool(o, "show_scaled_ref_overlay", false),
        hide_ref_in_difference: get_bool(o, "hide_ref_in_difference", true),
        heatmap_floor_frac: get_f64(o, "heatmap_floor_frac").unwrap_or(0.015),
        heatmap_ceil_frac: get_f64(o, "heatmap_ceil_frac").unwrap_or(0.65),
        heatmap_sort_by_covariate: get_bool(o, "heatmap_sort_by_covariate", false),
        norm_region_ppm_min: get_f64(o, "norm_region_ppm_min").unwrap_or(1.05),
        norm_region_ppm_max: get_f64(o, "norm_region_ppm_max").unwrap_or(1.35),
        alignment_scope: parse_alignment_scope(&get_string(o, "alignment_scope")),
        alignment_intervals,
        roi_ratio_formula,
        tool_mode: parse_tool_mode(&get_string(o, "tool_mode")),
        selected_inspector_tab: parse_inspector_tab(&get_string(o, "selected_inspector_tab")),
        phc0_deg: get_f64(o, "phc0_deg").unwrap_or(0.0),
        phc1_deg: get_f64(o, "phc1_deg").unwrap_or(0.0),
        solvent_choice: get_string(o, "solvent_choice"),
        target_total_protons: get_f64(o, "target_total_protons").unwrap_or(0.0),
        journal_style,
        picker_min_snr: get_f64(o, "picker_min_snr").unwrap_or(6.0),
        estimated_noise_sigma: get_f64(o, "estimated_noise_sigma").unwrap_or(1e-6),
        phase_pivot_mode: parse_pivot_mode(&get_string(o, "phase_pivot_mode")),
        phase_pivot_ppm: get_f64(o, "phase_pivot_ppm").unwrap_or(7.26),
        baseline_model_choice: parse_baseline_model(&get_string(o, "baseline_model_choice")),
        baseline_lambda_log10: get_f64(o, "baseline_lambda_log10").unwrap_or(6.0),
        baseline_bernstein_deg: get_usize(o, "baseline_bernstein_deg").unwrap_or(6),
        reprocess_lb_hz: get_f64(o, "reprocess_lb_hz").unwrap_or(0.3),
        reprocess_zf_factor: get_usize(o, "reprocess_zf_factor").unwrap_or(2),
        integral_norm_scale: get_f64(o, "integral_norm_scale").unwrap_or(0.0),
        qm_custom_try_sign_flips: get_bool(o, "qm_custom_try_sign_flips", true),
        qm_custom_fit_gaussian: get_bool(o, "qm_custom_fit_gaussian", true),
        predict_smiles_input: get_string(o, "predict_smiles_input"),
        prediction_solvent_override: get_opt_string(o, "prediction_solvent_override"),
        active_octet_smiles_hint: if o.contains_key("active_chem_smiles_hint") {
            get_opt_string(o, "active_chem_smiles_hint")
        } else {
            // Backward compatibility with legacy v0.20.2 snapshots.
            get_opt_string(o, "active_octet_smiles_hint")
        },
        predicted_overlay_label: get_string_or(o, "predicted_overlay_label", "Predicted 1H"),
        peak_label_font_px: get_f64(o, "peak_label_font_px").unwrap_or(10.5) as f32,
        bottom_drawer_height: get_f64(o, "bottom_drawer_height").unwrap_or(228.0) as f32,
    })
}

fn overlays_to_value(o: &Stack1dOverlayToggles) -> Value {
    json!({
        "show_integral_curves": o.show_integral_curves,
        "show_peak_labels": o.show_peak_labels,
        "peak_labels_in_hz": o.peak_labels_in_hz,
        "show_j_trees": o.show_j_trees,
        "show_multiplet_boxes": o.show_multiplet_boxes,
        "show_threshold_bar": o.show_threshold_bar,
        "show_predicted_overlay": o.show_predicted_overlay,
        "predicted_overlay_mirror": o.predicted_overlay_mirror,
        "show_measured_trace": o.show_measured_trace,
        "show_fitted_trace": o.show_fitted_trace,
        "show_residual_trace": o.show_residual_trace,
        "small_mol_3zone_mode": o.small_mol_3zone_mode,
        "show_right_small_mol_inspector": o.show_right_small_mol_inspector,
        "bottom_drawer_open": o.bottom_drawer_open,
        "paper_white_override": o.paper_white_override,
        "show_1d_analysis_drawer": o.show_1d_analysis_drawer,
        "show_params_card": o.show_params_card,
        "show_journal_card": o.show_journal_card,
    })
}

fn overlays_from_value(o: &Map<String, Value>) -> Stack1dOverlayToggles {
    Stack1dOverlayToggles {
        show_integral_curves: get_bool(o, "show_integral_curves", true),
        show_peak_labels: get_bool(o, "show_peak_labels", true),
        peak_labels_in_hz: get_bool(o, "peak_labels_in_hz", false),
        show_j_trees: get_bool(o, "show_j_trees", true),
        show_multiplet_boxes: get_bool(o, "show_multiplet_boxes", false),
        show_threshold_bar: get_bool(o, "show_threshold_bar", false),
        show_predicted_overlay: get_bool(o, "show_predicted_overlay", false),
        predicted_overlay_mirror: get_bool(o, "predicted_overlay_mirror", true),
        show_measured_trace: get_bool(o, "show_measured_trace", true),
        show_fitted_trace: get_bool(o, "show_fitted_trace", true),
        show_residual_trace: get_bool(o, "show_residual_trace", true),
        small_mol_3zone_mode: get_bool(o, "small_mol_3zone_mode", false),
        show_right_small_mol_inspector: get_bool(o, "show_right_small_mol_inspector", true),
        bottom_drawer_open: get_bool(o, "bottom_drawer_open", true),
        paper_white_override: o.get("paper_white_override").and_then(Value::as_bool),
        show_1d_analysis_drawer: get_bool(o, "show_1d_analysis_drawer", false),
        show_params_card: get_bool(o, "show_params_card", false),
        show_journal_card: get_bool(o, "show_journal_card", false),
    }
}

fn vec_f64(o: &Map<String, Value>, key: &str) -> Vec<f64> {
    o.get(key)
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default()
}

fn vec_usize(o: &Map<String, Value>, key: &str) -> Vec<usize> {
    o.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default()
}

fn vec_string(o: &Map<String, Value>, key: &str) -> Vec<String> {
    o.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn view_mode_str(m: Stack1dViewMode) -> &'static str {
    match m {
        Stack1dViewMode::SuperimposedOverlay => "superimposed_overlay",
        Stack1dViewMode::StackedOffset => "stacked_offset",
        Stack1dViewMode::DifferenceSpectrum => "difference_spectrum",
        Stack1dViewMode::Pseudo2dHeatmap => "pseudo2d_heatmap",
    }
}

fn parse_view_mode(s: &str) -> Stack1dViewMode {
    match s {
        "stacked_offset" => Stack1dViewMode::StackedOffset,
        "difference_spectrum" => Stack1dViewMode::DifferenceSpectrum,
        "pseudo2d_heatmap" => Stack1dViewMode::Pseudo2dHeatmap,
        _ => Stack1dViewMode::SuperimposedOverlay,
    }
}

fn covariate_kind_str(k: CovariateKind) -> &'static str {
    match k {
        CovariateKind::ArrayIndex => "array_index",
        CovariateKind::TimeSeconds => "time_seconds",
        CovariateKind::TimeMinutes => "time_minutes",
        CovariateKind::LigandEquivalents => "ligand_equivalents",
        CovariateKind::ConcentrationMicromolar => "concentration_micromolar",
        CovariateKind::Ph => "ph",
        CovariateKind::TemperatureKelvin => "temperature_kelvin",
    }
}

fn parse_covariate_kind(s: &str) -> CovariateKind {
    match s {
        "array_index" => CovariateKind::ArrayIndex,
        "time_seconds" => CovariateKind::TimeSeconds,
        "ligand_equivalents" => CovariateKind::LigandEquivalents,
        "concentration_micromolar" => CovariateKind::ConcentrationMicromolar,
        "ph" => CovariateKind::Ph,
        "temperature_kelvin" => CovariateKind::TemperatureKelvin,
        _ => CovariateKind::TimeMinutes,
    }
}

fn alignment_scope_str(s: AlignmentScope) -> &'static str {
    match s {
        AlignmentScope::GlobalShiftFromRegion => "global_shift_from_region",
        AlignmentScope::LocalIntervals => "local_intervals",
    }
}

fn parse_alignment_scope(s: &str) -> AlignmentScope {
    match s {
        "global_shift_from_region" => AlignmentScope::GlobalShiftFromRegion,
        _ => AlignmentScope::LocalIntervals,
    }
}

fn tool_mode_str(t: ToolMode1d) -> &'static str {
    match t {
        ToolMode1d::Zoom => "zoom",
        ToolMode1d::Pan => "pan",
        ToolMode1d::Phase => "phase",
        ToolMode1d::Reference => "reference",
        ToolMode1d::IntegrateRoi => "integrate_roi",
        ToolMode1d::Multiplet => "multiplet",
        ToolMode1d::PeakPick => "peak_pick",
        ToolMode1d::RegionLasso => "region_lasso",
    }
}

fn parse_tool_mode(s: &str) -> ToolMode1d {
    match s {
        "pan" => ToolMode1d::Pan,
        "phase" => ToolMode1d::Phase,
        "reference" => ToolMode1d::Reference,
        "integrate_roi" => ToolMode1d::IntegrateRoi,
        "multiplet" => ToolMode1d::Multiplet,
        "peak_pick" => ToolMode1d::PeakPick,
        "region_lasso" => ToolMode1d::RegionLasso,
        _ => ToolMode1d::Zoom,
    }
}

fn inspector_tab_str(t: InspectorTab1d) -> &'static str {
    match t {
        InspectorTab1d::Peaks => "peaks",
        InspectorTab1d::Multiplets => "multiplets",
        InspectorTab1d::Integrals => "integrals",
        InspectorTab1d::PhaseBaseline => "phase_baseline",
        InspectorTab1d::MultiTraceStack => "multi_trace_stack",
        InspectorTab1d::Signals => "signals",
        InspectorTab1d::Assignments => "assignments",
        InspectorTab1d::Residuals => "residuals",
        InspectorTab1d::Simulation => "simulation",
    }
}

fn parse_inspector_tab(s: &str) -> InspectorTab1d {
    match s {
        "multiplets" => InspectorTab1d::Multiplets,
        "integrals" => InspectorTab1d::Integrals,
        "phase_baseline" => InspectorTab1d::PhaseBaseline,
        "multi_trace_stack" => InspectorTab1d::MultiTraceStack,
        "signals" => InspectorTab1d::Signals,
        "assignments" => InspectorTab1d::Assignments,
        "residuals" => InspectorTab1d::Residuals,
        "simulation" => InspectorTab1d::Simulation,
        _ => InspectorTab1d::Peaks,
    }
}

fn pivot_mode_str(p: PivotMode1d) -> &'static str {
    match p {
        PivotMode1d::MaxPeak => "max_peak",
        PivotMode1d::AtPpm => "at_ppm",
    }
}

fn parse_pivot_mode(s: &str) -> PivotMode1d {
    match s {
        "at_ppm" => PivotMode1d::AtPpm,
        _ => PivotMode1d::MaxPeak,
    }
}

fn baseline_model_str(b: BaselineModelChoice1d) -> &'static str {
    match b {
        BaselineModelChoice1d::Whittaker => "whittaker",
        BaselineModelChoice1d::AsymmetricWhittaker => "asymmetric_whittaker",
        BaselineModelChoice1d::Bernstein => "bernstein",
    }
}

fn parse_baseline_model(s: &str) -> BaselineModelChoice1d {
    match s {
        "asymmetric_whittaker" => BaselineModelChoice1d::AsymmetricWhittaker,
        "bernstein" => BaselineModelChoice1d::Bernstein,
        _ => BaselineModelChoice1d::Whittaker,
    }
}
