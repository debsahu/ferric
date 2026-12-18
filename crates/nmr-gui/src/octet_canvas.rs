//! Interactive `egui` Chemical Structure, Reaction Scheme, Clipware & 1D NMR Studio (`OctetDrawPanel`).
//!
//! Ported/adapted from Octet-Draw by Sam Ellis (https://github.com/SamChemMan/Octet-Draw, Apache-2.0)
//! Copyright (c) 2026 Sam Ellis (`edit.ts`, `snap.ts`, `hit.ts`, `history.ts`, `keys.ts`, `tools.tsx`, `pageplot.ts`).
//!
//! Cross-platform native desktop + WebAssembly (`wasm32-unknown-unknown`) implementation:
//! uses zero `std::fs` and zero `std::time::Instant`.
//!
//! Exposes [`OctetDrawPanel`] (aliased as [`OctetDrawApp`]) with `pub fn ui(&mut self, ui: &mut egui::Ui)`,
//! `pub fn set_loaded_protein_sequence(&mut self, residues: Vec<String>)`, and pluggable
//! [`OctetBackendAdapter`] hooks so `integrator` can wire `octet_mol` + `octet_analyt` + `octet_render`
//! directly into `crates/nmr-gui/src/main.rs`.

use eframe::egui;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::f64::consts::PI;

use nmr_core::octet_analyt::nmr_predict::{predict_nmr, NmrNucleus};
use nmr_core::octet_analyt::AnalytMol;
use nmr_core::octet_assign::{
    auto_assign_1d_to_structure_with_locks, c13_frequency_mhz, decimate_trace_peak_preserving,
    deduplicate_couplings_hz, extract_experimental_peaks_from_spectrum,
    format_acs_with_atom_labels, is_carbon_nucleus, predicted_groups_from_signals,
    swap_or_lock_assignment, AutoAssign1DResult,
};
use nmr_core::octet_mol::{
    clean_2d, expand_abbreviations, parse_inchi, parse_smiles, read_cdxml, read_mol, read_sdf,
    BondKind, Molecule,
};
use nmr_core::octet_render::{
    build_peptide_scene, chair_sprout_vectors, compile_scene_primitives, expand_multiplet_lines_hz,
    flatten_path_commands, fuse_polygon_on_bond, implicit_hydrogens, parse_peptide_sequence,
    perceive_small_rings, regular_polygon_scene, render_scene_pdf, render_scene_png,
    render_scene_svg, ArrowKind, BondOrder, BondStereo, BracketStyle, DocumentStyle, JournalStyle,
    OrbitalShading, OrbitalType, PushingArrowKind, RenderScene, RgbaColor, SceneAtom, SceneBond,
    SceneBracket, SceneCurvedArrow, SceneOrbital, SceneReactionArrow, SceneSpectrum1D, SceneText,
    SpectrumSignal1D, TemplateCategory, TemplateLibrary, VectorPrimitive, HIGHLIGHT_PALETTE,
};

/// Top-level aliases so callers can instantiate `OctetDrawPanel`, `OctetCanvasPanel`, or `OctetDrawApp`.
pub type OctetDrawApp = OctetDrawPanel;
pub type OctetCanvasPanel = OctetDrawPanel;
pub type OctetGraph = RenderScene;

// ============================================================================
// 1. Pluggable Backend Hooks for `octet_mol` & `octet_analyt` Integration
// ============================================================================

/// Supported chemical & publication import/export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoFormat {
    OctJson,
    Cdxml,
    CdxHex,
    MolV2000,
    Sdf,
    Smiles,
    InChI,
    JcampDx,
    Svg,
    Pdf,
    Png,
}

impl IoFormat {
    pub const ALL: &'static [IoFormat] = &[
        IoFormat::Cdxml,
        IoFormat::CdxHex,
        IoFormat::OctJson,
        IoFormat::MolV2000,
        IoFormat::Sdf,
        IoFormat::Smiles,
        IoFormat::InChI,
        IoFormat::JcampDx,
        IoFormat::Svg,
        IoFormat::Pdf,
        IoFormat::Png,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OctJson => "OCT (.oct JSON)",
            Self::Cdxml => "CDXML (.cdxml)",
            Self::CdxHex => "CDX Binary (.cdx hex)",
            Self::MolV2000 => "MOL V2000 (.mol)",
            Self::Sdf => "SDF (.sdf)",
            Self::Smiles => "SMILES (.smi)",
            Self::InChI => "InChI",
            Self::JcampDx => "JCAMP-DX 1D NMR (.jdx)",
            Self::Svg => "SVG Vector (.svg)",
            Self::Pdf => "PDF 1.4 Vector (.pdf)",
            Self::Png => "PNG Raster (.png)",
        }
    }

    pub fn can_import(self) -> bool {
        matches!(
            self,
            Self::OctJson
                | Self::Cdxml
                | Self::CdxHex
                | Self::MolV2000
                | Self::Sdf
                | Self::Smiles
                | Self::InChI
                | Self::JcampDx
        )
    }
}

/// Live molecular formula, mass, and elemental composition summary.
#[derive(Debug, Clone, Default)]
pub struct MolecularPropertiesSummary {
    pub formula_hill: String,
    pub molecular_weight: f64,
    pub exact_mass: f64,
    pub elemental_analysis: String,
    pub heavy_atoms: usize,
    pub rings: usize,
    pub h_bond_donors: usize,
    pub h_bond_acceptors: usize,
}

/// Row in the live Reaction Stoichiometry Drawer.
#[derive(Debug, Clone)]
pub struct StoichiometryRow {
    pub role: String,
    pub formula: String,
    pub mw: f64,
    pub equiv: f64,
    pub mmol: f64,
    pub mass_mg: f64,
}

/// Per-signal calibrated uncertainty and predictor provenance surfaced in the Octet UI
/// without modifying [`SpectrumSignal1D`]'s fields.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalPredictionMeta {
    pub sd_ppm: f64,
    pub source: String,
    pub sphere_level: usize,
    pub quality: String,
}

impl Default for SignalPredictionMeta {
    fn default() -> Self {
        Self {
            sd_ppm: 0.0,
            source: "additivity".to_string(),
            sphere_level: 0,
            quality: "medium".to_string(),
        }
    }
}

/// Pair of `(signal, calibrated uncertainty/source metadata)` for `1H` and `13C`.
pub type PredictedSignalWithMeta = (SpectrumSignal1D, SignalPredictionMeta);
/// Combined `(1H signals with meta, 13C signals with meta)` prediction output.
pub type PredictedSignals1h13cWithMeta =
    (Vec<PredictedSignalWithMeta>, Vec<PredictedSignalWithMeta>);

/// Optional adapter trait allowing `integrator` in `crates/nmr-gui/src/main.rs` to delegate
/// SMILES/InChI/CDX/CDXML, Clean 2D, IUPAC naming, exact properties, and HOSE NMR prediction
/// directly to `nmr_core::octet_mol` and `nmr_core::octet_analyt`!
///
/// Every method defaults to `None` so `OctetDrawPanel` falls back seamlessly to its built-in
/// self-contained engines whenever a hook is not overridden.
pub trait OctetBackendAdapter: Send {
    fn clean_2d(&self, _scene: &RenderScene) -> Option<RenderScene> {
        None
    }
    fn name_or_smiles_to_scene(&self, _query: &str) -> Option<Result<RenderScene, String>> {
        None
    }
    fn scene_to_name_and_smiles(&self, _scene: &RenderScene) -> Option<(String, String)> {
        None
    }
    fn compute_properties(&self, _scene: &RenderScene) -> Option<MolecularPropertiesSummary> {
        None
    }
    fn predict_nmr_1h_13c(
        &self,
        _scene: &RenderScene,
        _freq_mhz: f64,
    ) -> Option<(Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>)> {
        None
    }
    fn predict_nmr_1h_13c_in_solvent(
        &self,
        scene: &RenderScene,
        freq_mhz: f64,
        _solvent: Option<&str>,
    ) -> Option<(Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>)> {
        self.predict_nmr_1h_13c(scene, freq_mhz)
    }
    fn predict_nmr_1h_13c_with_meta(
        &self,
        scene: &RenderScene,
        freq_mhz: f64,
        solvent: Option<&str>,
    ) -> Option<PredictedSignals1h13cWithMeta> {
        let (h1, c13) = self.predict_nmr_1h_13c_in_solvent(scene, freq_mhz, solvent)?;
        let wrap = |sigs: Vec<SpectrumSignal1D>| {
            sigs.into_iter()
                .map(|s| (s, SignalPredictionMeta::default()))
                .collect()
        };
        Some((wrap(h1), wrap(c13)))
    }
    fn export_custom(
        &self,
        _scene: &RenderScene,
        _style: &DocumentStyle,
        _format: IoFormat,
    ) -> Option<Result<String, String>> {
        None
    }
    fn export_custom_with_solvent(
        &self,
        scene: &RenderScene,
        style: &DocumentStyle,
        format: IoFormat,
        _solvent: Option<&str>,
    ) -> Option<Result<String, String>> {
        self.export_custom(scene, style, format)
    }
    fn import_custom(
        &self,
        _format: IoFormat,
        _input: &str,
    ) -> Option<Result<RenderScene, String>> {
        None
    }
}

// ============================================================================
// 2. Editor Tools, Hit Targets, and Drag Interactions
// ============================================================================

/// Active interactive drawing tool on the Octet canvas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrawTool {
    /// Box / click selection & move (`V`).
    SelectBox,
    /// Freehand polygon lasso selection.
    Lasso,
    /// Camera pan tool (also accessible anytime via Space+Drag or Middle/Right-Drag).
    Pan,
    /// Bond sprouting & dragging tool (`1`, `2`, `3`, `W`, `H`).
    Bond {
        order: BondOrder,
        stereo: BondStereo,
    },
    /// Multi-carbon 120° zig-zag alkane chain tool.
    Chain,
    /// Quick ring stamp / bond-fusion tool (`3..=8`, benzene, chair flips).
    RingStamp { template_id: String },
    /// Straight reaction arrow (`Solid`, `Equilibrium`, `Retrosynthetic`, `Resonance`, `NoGo`).
    ReactionArrow { kind: ArrowKind },
    /// Curved Bezier electron-pushing arrow (`2e⁻` full or `1e⁻` fishhook).
    CurvedArrow { kind: PushingArrowKind },
    /// Polymer / transition-state enclosure bracket (`[ ]_n`, `( )_n`, `{ }_n`).
    Bracket { style: BracketStyle },
    /// Atomic or hybrid orbital stamp (`s`, `p`, `d`, `dz2`, `sp3`).
    Orbital { orbital_type: OrbitalType },
    /// Thin-layer chromatography plate stamp.
    TlcPlate,
    /// Text caption or condensed functional-group label tool (`T`).
    TextLabel,
    /// Atom/bond/object eraser (`Delete`/`Backspace`).
    Eraser,
}

impl DrawTool {
    pub fn short_label(&self) -> String {
        match self {
            Self::SelectBox => "Select (V)".to_string(),
            Self::Lasso => "Lasso".to_string(),
            Self::Pan => "Pan".to_string(),
            Self::Eraser => "Eraser".to_string(),
            Self::Bond { order, stereo } => match (*order, *stereo) {
                (BondOrder::Single, BondStereo::None) => "Single Bond (1)".to_string(),
                (BondOrder::Double, BondStereo::None) => "Double Bond (2)".to_string(),
                (BondOrder::Triple, BondStereo::None) => "Triple Bond (3)".to_string(),
                (BondOrder::Single, BondStereo::UpWedge) => "Up Wedge (W)".to_string(),
                (BondOrder::Single, BondStereo::DownHash) => "Down Hash (H)".to_string(),
                (BondOrder::Single, BondStereo::Wavy) => "Wavy Bond".to_string(),
                (BondOrder::Single, BondStereo::Dative) => "Dative Bond".to_string(),
                (BondOrder::Aromatic, _) => "Aromatic Bond".to_string(),
                _ => "Bond".to_string(),
            },
            Self::Chain => "Chain 120 deg".to_string(),
            Self::RingStamp { template_id } => format!("Ring: {template_id}"),
            Self::ReactionArrow { kind } => format!("Rxn Arrow ({kind:?})"),
            Self::CurvedArrow { kind } => match kind {
                PushingArrowKind::FullTwoElectron => "Curved 2e-".to_string(),
                PushingArrowKind::FishhookOneElectron => "Fishhook 1e-".to_string(),
            },
            Self::Bracket { style } => format!("Bracket ({style:?})"),
            Self::Orbital { orbital_type } => format!("Orbital ({orbital_type:?})"),
            Self::TlcPlate => "TLC Plate".to_string(),
            Self::TextLabel => "Text Label".to_string(),
        }
    }
}

/// Canvas object under the mouse cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoverTarget {
    Atom(usize),
    Bond(usize),
    ReactionArrow(usize),
    CurvedArrow(usize),
    Bracket(usize),
    Orbital(usize),
    TlcPlate(usize),
    Spectrum1D(usize),
    Text(usize),
}

/// Active mouse drag gesture on the molecular canvas.
#[derive(Debug, Clone)]
enum ActiveDrag {
    BoxSelect {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
    },
    LassoSelect {
        points_mol: Vec<[f64; 2]>,
    },
    MoveSelection {
        last_mol: [f64; 2],
        pushed_undo: bool,
    },
    DrawBond {
        from_atom: Option<usize>,
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        order: BondOrder,
        stereo: BondStereo,
    },
    DrawChain {
        from_atom: Option<usize>,
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
    },
    DrawReactionArrow {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        kind: ArrowKind,
    },
    DrawCurvedArrow {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        kind: PushingArrowKind,
        bow_sgn: f64,
    },
    DrawBracket {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        style: BracketStyle,
    },
}

/// Which nucleus tab is active in the live NMR spectrum inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NmrViewTab {
    Proton1H,
    Carbon13C,
}

// ============================================================================
// 3. Main `OctetDrawPanel` Studio State
// ============================================================================

pub struct OctetDrawPanel {
    /// Current 2D chemical structure, reaction, clipware & embedded spectrum scene.
    pub scene: RenderScene,
    /// Active publication document style (`ACS Document 1996` by default).
    pub style: DocumentStyle,
    /// Built-in gallery of 50+ ready-to-stamp templates.
    pub library: TemplateLibrary,
    /// Active interactive drawing tool.
    pub active_tool: DrawTool,
    /// Snap dragged bonds/arrows to 30° / 15° increments.
    pub snap_angles: bool,
    /// Show subtle molecular coordinate grid on canvas.
    pub show_grid: bool,

    // --- Camera (pan in molecular bond-lengths + zoom in screen pixels per bond-length) ---
    pub cam_center_mol: [f64; 2],
    pub pixels_per_bond: f32,

    // --- Selection, Hover & Undo/Redo History ---
    pub selected_atoms: HashSet<usize>,
    pub hover_target: Option<HoverTarget>,
    /// Atom indices highlighted by hovering a 1D NMR multiplet peak in the inspector!
    pub highlighted_nmr_atoms: HashSet<usize>,
    undo_stack: Vec<RenderScene>,
    redo_stack: Vec<RenderScene>,
    active_drag: Option<ActiveDrag>,

    // --- Workflow Input Bars ---
    pub peptide_seq_input: String,
    /// Residue codes (`["MET", "GLN", ...]`) synchronized from `NmrWorkbenchApp`'s loaded protein!
    pub loaded_protein_sequence: Vec<String>,
    pub protein_import_max_res: usize,
    pub name_or_smiles_input: String,
    pub active_text_caption: String,
    pub arrow_above_input: String,
    pub arrow_below_input: String,
    pub bracket_sub_input: String,

    // --- Template Gallery & Import/Export Modals ---
    pub show_template_gallery: bool,
    pub template_category_filter: TemplateCategory,
    pub template_search_query: String,
    pub show_io_modal: bool,
    pub selected_io_format: IoFormat,
    pub io_text_buffer: String,
    pub last_png_bytes_len: usize,
    pub last_pdf_bytes_len: usize,

    // --- Live Chemistry Properties, Stoichiometry & Predicted 1D NMR ---
    pub show_right_drawer: bool,
    pub show_bottom_nmr_panel: bool,
    pub nmr_tab: NmrViewTab,
    pub spectrometer_mhz: f64,
    pub ref_scale_mmol: f64,
    /// Selected connected-component molecule index (`0` = leftmost reactant by default).
    pub active_molecule_index: usize,
    /// Total connected-component molecules currently present on the canvas.
    pub total_molecules: usize,
    /// Last rendered interactive canvas `Rect` (for viewport layout verification).
    pub last_canvas_rect: Option<egui::Rect>,
    /// Last rendered left vertical vector icon rail `Rect`.
    pub last_tool_rail_rect: Option<egui::Rect>,
    /// Hit rects for the 16 geometric vector tool buttons on the left rail.
    pub last_tool_slot_rects: Vec<(DrawTool, egui::Rect)>,
    /// Hit rects for the connected `[1H NMR, 13C{1H} NMR]` folder tabs.
    pub last_nmr_tab_rects: [Option<egui::Rect>; 2],
    secondary_drag_accum: f32,
    pub cached_props: MolecularPropertiesSummary,
    pub cached_stoich: Vec<StoichiometryRow>,
    pub cached_1h: Vec<SpectrumSignal1D>,
    pub cached_13c: Vec<SpectrumSignal1D>,
    pub cached_1h_meta: Vec<SignalPredictionMeta>,
    pub cached_13c_meta: Vec<SignalPredictionMeta>,
    pub prediction_solvent: String,
    /// Pending predicted 1D spectrum queued by `Send to 1D Suite` for `main.rs` to consume.
    pub pending_send_to_1d: Option<SceneSpectrum1D>,
    /// Collected experimental 1D spectra (`1H` / `13C`) available for overlay, mirror, and auto-assign.
    pub experimental_spectra: Vec<SceneSpectrum1D>,
    /// Per-spectrum experimental solvent annotations aligned by index with `experimental_spectra`.
    pub experimental_spectra_solvents: Vec<Option<String>>,
    /// Optional measured experimental NMR solvent (e.g. `Some("CDCl3".into())`); `None` when unknown
    /// (never fabricated in ACS output).
    pub experimental_solvent: Option<String>,
    /// Active index into `experimental_spectra` (`None` = predicted only).
    pub selected_experimental_idx: Option<usize>,
    /// When true, mirror experimental trace inverted below midline; when false, overlay upward.
    pub mirror_experimental: bool,
    /// Latest experimental-to-structure 1D Hungarian auto-assignment result.
    pub auto_assign_result: Option<AutoAssign1DResult>,
    /// Currently hovered atom index (synchronized between 2D canvas and 1D NMR inspector).
    pub hovered_atom_idx: Option<usize>,
    /// Currently hovered experimental peak index in the 1D NMR inspector.
    pub hovered_peak_idx: Option<usize>,
    /// Pending source predicted group index during click-to-swap manual override.
    swap_source_group: Option<usize>,
    scene_dirty: bool,
    /// Toggleable floating hotkey legend window for rapid 2D sketching.
    pub show_hotkey_legend: bool,
    /// One-step SMILES / MOL / CDXML / InChI quick-paste input buffer.
    pub quick_paste_buffer: String,
    /// Validation or parse error from the Quick Sketch paste bar (kept open on error).
    quick_paste_error: Option<String>,
    /// Toggle between classic sketcher drawers and the unified 3-zone small-molecule workbench.
    pub show_unified_workbench: bool,
    /// Enable debounced live 1D `nmr_predict` updates on structure or solvent edits.
    pub live_auto_predict_1d: bool,
    /// Monotonic debounce window in seconds (`ctx.input(|i| i.time)`).
    pub prediction_debounce_secs: f64,
    pending_live_predict: bool,
    last_edit_time_s: Option<f64>,
    /// Monotonic timestamp (`egui` seconds) of the most recently completed live prediction.
    pub last_prediction_time_s: Option<f64>,
    /// Monotonically incremented whenever live NMR predictions refresh.
    pub prediction_revision: u64,
    current_frame_time_s: f64,

    /// Status message displayed in the studio footer/header.
    pub status_msg: String,
    /// Floating toast notification on sketcher refusal or action (`(message, is_error, expiry_s)`) (`U17`).
    pub sprout_toast: Option<(String, bool, f64)>,
    /// Optional pluggable hook to `octet_mol` + `octet_analyt`.
    backend: Option<Box<dyn OctetBackendAdapter>>,
}

impl Default for OctetDrawPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl OctetDrawPanel {
    /// Create a new interactive Octet Chemical Draw & 1D NMR Studio initialized with an
    /// aspirin -> salicylic acid demo scheme so the user sees live stoichiometry & 1D NMR immediately.
    pub fn new() -> Self {
        let library = TemplateLibrary::builtin();
        let style = JournalStyle::Acs1996.to_style();
        let demo_scene = build_default_showcase_scene(&library);

        let mut panel = Self {
            scene: demo_scene,
            style,
            library,
            active_tool: DrawTool::Bond {
                order: BondOrder::Single,
                stereo: BondStereo::None,
            },
            snap_angles: true,
            show_grid: true,
            cam_center_mol: [0.0, 0.0],
            pixels_per_bond: 38.0,
            selected_atoms: HashSet::new(),
            hover_target: None,
            highlighted_nmr_atoms: HashSet::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            active_drag: None,
            peptide_seq_input: "Ala-Pro-Tyr-Lys".to_string(),
            loaded_protein_sequence: Vec::new(),
            protein_import_max_res: 8,
            name_or_smiles_input: "aspirin".to_string(),
            active_text_caption: "NaOH, H₂O".to_string(),
            arrow_above_input: "NaOH, H₂O".to_string(),
            arrow_below_input: "25 °C, 95%".to_string(),
            bracket_sub_input: "n".to_string(),
            show_template_gallery: false,
            template_category_filter: TemplateCategory::Rings,
            template_search_query: String::new(),
            show_io_modal: false,
            selected_io_format: IoFormat::Svg,
            io_text_buffer: String::new(),
            last_png_bytes_len: 0,
            last_pdf_bytes_len: 0,
            show_right_drawer: true,
            show_bottom_nmr_panel: false,
            nmr_tab: NmrViewTab::Proton1H,
            spectrometer_mhz: 500.0,
            ref_scale_mmol: 1.0,
            active_molecule_index: 0,
            total_molecules: 0,
            last_canvas_rect: None,
            last_tool_rail_rect: None,
            last_tool_slot_rects: Vec::new(),
            last_nmr_tab_rects: [None, None],
            secondary_drag_accum: 0.0,
            cached_props: MolecularPropertiesSummary::default(),
            cached_stoich: Vec::new(),
            cached_1h: Vec::new(),
            cached_13c: Vec::new(),
            cached_1h_meta: Vec::new(),
            cached_13c_meta: Vec::new(),
            prediction_solvent: "CDCl3".to_string(),
            pending_send_to_1d: None,
            experimental_spectra: Vec::new(),
            experimental_spectra_solvents: Vec::new(),
            experimental_solvent: None,
            selected_experimental_idx: None,
            mirror_experimental: false,
            auto_assign_result: None,
            hovered_atom_idx: None,
            hovered_peak_idx: None,
            swap_source_group: None,
            scene_dirty: true,
            show_hotkey_legend: false,
            quick_paste_buffer: String::new(),
            quick_paste_error: None,
            show_unified_workbench: false,
            live_auto_predict_1d: true,
            prediction_debounce_secs: 0.08,
            pending_live_predict: false,
            last_edit_time_s: None,
            last_prediction_time_s: None,
            prediction_revision: 0,
            current_frame_time_s: 0.0,
            status_msg: "Octet Chemical Studio ready - click/drag to draw bonds, right-click for canvas menu, V to select, 1/2/3/W/H for bond styles.".to_string(),
            sprout_toast: None,
            backend: None,
        };
        panel.fit_camera_to_scene();
        panel.recompute_live_analytics();
        panel
    }

    /// Create an Octet studio initialized with **Ethyl 2-acetoxybenzoate** (`C11H12O4`, `12 H`),
    /// matching the default 600 MHz ¹H workbench demo spectrum (`U6`).
    pub fn new_ethyl_2_acetoxybenzoate_demo() -> Self {
        let mut panel = Self::new();
        panel.load_ethyl_2_acetoxybenzoate_demo();
        panel
    }

    /// Replace the active scene with **Ethyl 2-acetoxybenzoate** (`C11H12O4`, `12 H`) without
    /// altering undo/redo test semantics of [`Self::new`].
    pub fn load_ethyl_2_acetoxybenzoate_demo(&mut self) {
        self.scene = build_ethyl_2_acetoxybenzoate_scene(&self.library);
        self.selected_atoms.clear();
        self.clear_stale_assignment_and_hover_state();
        self.active_molecule_index = 0;
        self.prediction_solvent = "CDCl3".to_string();
        self.spectrometer_mhz = 600.13;
        self.name_or_smiles_input = "ethyl 2-acetoxybenzoate".to_string();
        self.scene_dirty = true;
        self.fit_camera_to_scene();
        self.recompute_live_analytics();
    }

    /// Connect an [`OctetBackendAdapter`] bridging `octet_mol` and `octet_analyt`.
    pub fn set_backend_adapter(&mut self, adapter: Box<dyn OctetBackendAdapter>) {
        self.backend = Some(adapter);
        self.scene_dirty = true;
        self.recompute_live_analytics();
    }

    /// Update the protein residue sequence loaded in the main NMR assignment workbench
    /// (`e.g. ["MET", "GLN", "ILE", "PHE", "VAL", "LYS", ...]`) so 1-click import works!
    pub fn set_loaded_protein_sequence(&mut self, residues: Vec<String>) {
        self.loaded_protein_sequence = residues;
    }

    /// Borrow the current [`RenderScene`].
    pub fn scene(&self) -> &RenderScene {
        &self.scene
    }

    /// Return normalized prediction solvent (`None` when unreported/empty).
    pub fn prediction_solvent_opt(&self) -> Option<&str> {
        normalize_prediction_solvent_opt(&self.prediction_solvent)
    }

    /// Update the live 1D prediction solvent, clear stale auto-assignments, and refresh predictions.
    pub fn set_prediction_solvent(&mut self, solvent: impl AsRef<str>) {
        let next = normalize_prediction_solvent_string(solvent.as_ref());
        if next != self.prediction_solvent {
            self.prediction_solvent = next;
            self.auto_assign_result = None;
            self.swap_source_group = None;
            self.scene_dirty = true;
            self.recompute_live_analytics();
        }
    }

    /// Update the measured experimental 1D solvent and clear stale auto-assignments if changed.
    pub fn set_experimental_solvent(&mut self, solvent: Option<String>) {
        let next = solvent
            .as_deref()
            .and_then(normalize_prediction_solvent_opt)
            .map(str::to_string);
        if next != self.experimental_solvent {
            self.experimental_solvent = next;
            self.auto_assign_result = None;
            self.swap_source_group = None;
        }
    }

    /// Replace synced experimental 1D spectra and per-spectrum solvent annotations, propagating
    /// the selected/active spectrum's solvent into `experimental_solvent` and `prediction_solvent`.
    pub fn sync_experimental_spectra_with_solvents(
        &mut self,
        spectra: Vec<SceneSpectrum1D>,
        solvents: Vec<Option<String>>,
        active_trace_idx: usize,
    ) {
        self.experimental_spectra = spectra;
        self.experimental_spectra_solvents = solvents;
        if self
            .selected_experimental_idx
            .is_some_and(|i| i >= self.experimental_spectra.len())
        {
            self.selected_experimental_idx = None;
        }
        self.auto_assign_result = None;
        self.swap_source_group = None;
        let lookup_idx = self.selected_experimental_idx.unwrap_or(active_trace_idx);
        let synced_solv = self
            .experimental_spectra_solvents
            .get(lookup_idx)
            .and_then(|s| s.as_deref())
            .and_then(normalize_prediction_solvent_opt)
            .map(str::to_string);
        self.experimental_solvent = synced_solv.clone();
        if let Some(solv) = synced_solv {
            self.set_prediction_solvent(solv);
        }
    }

    /// Clear transient 1D assignment, hover, highlight, and swap state whenever the scene changes.
    fn clear_stale_assignment_and_hover_state(&mut self) {
        self.highlighted_nmr_atoms.clear();
        self.hover_target = None;
        self.hovered_atom_idx = None;
        self.hovered_peak_idx = None;
        self.swap_source_group = None;
        self.auto_assign_result = None;
    }

    /// Replace the active [`RenderScene`] (recording an undo snapshot) and clear any stale
    /// auto-assignment, hover, or lock-swap state from the previous structure.
    pub fn set_scene(&mut self, new_scene: RenderScene) {
        self.push_undo();
        self.scene = new_scene;
        self.quick_paste_error = None;
        self.selected_atoms.clear();
        self.clear_stale_assignment_and_hover_state();
        self.active_molecule_index = 0;
        self.scene_dirty = true;
        self.fit_camera_to_scene();
        self.recompute_live_analytics();
    }

    /// Push current scene onto the undo stack before mutating `self.scene`.
    /// Clears stale auto-assignment and swap state so locked pairs cannot re-attach to
    /// different atoms after topology or atom-count-preserving edits.
    pub fn push_undo(&mut self) {
        if self.undo_stack.len() >= 128 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.scene.clone());
        self.redo_stack.clear();
        self.auto_assign_result = None;
        self.swap_source_group = None;
        self.scene_dirty = true;
    }

    pub fn undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.scene.clone());
            self.scene = prev;
            self.selected_atoms.clear();
            self.clear_stale_assignment_and_hover_state();
            self.scene_dirty = true;
            self.recompute_live_analytics();
            self.status_msg = format!("Undo ({} steps remaining)", self.undo_stack.len());
        }
    }

    pub fn redo(&mut self) {
        if let Some(nxt) = self.redo_stack.pop() {
            self.undo_stack.push(self.scene.clone());
            self.scene = nxt;
            self.selected_atoms.clear();
            self.clear_stale_assignment_and_hover_state();
            self.scene_dirty = true;
            self.recompute_live_analytics();
            self.status_msg = format!("Redo ({} steps remaining)", self.redo_stack.len());
        }
    }

    /// Number of undo snapshots currently stored on the sketcher undo stack.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of redo snapshots currently stored on the sketcher redo stack.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn fit_camera_to_scene(&mut self) {
        if self.scene.atoms.is_empty() {
            self.cam_center_mol = [0.0, 0.0];
            self.pixels_per_bond = 38.0;
            return;
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for a in &self.scene.atoms {
            min_x = min_x.min(a.x);
            max_x = max_x.max(a.x);
            min_y = min_y.min(a.y);
            max_y = max_y.max(a.y);
        }
        for sp in &self.scene.spectra_1d {
            min_x = min_x.min(sp.origin[0]);
            max_x = max_x.max(sp.origin[0] + sp.width_mol);
            min_y = min_y.min(sp.origin[1]);
            max_y = max_y.max(sp.origin[1] + sp.height_mol);
        }
        self.cam_center_mol = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)];
        let span = (max_x - min_x).max(max_y - min_y).max(4.0);
        self.pixels_per_bond = (420.0 / span as f32).clamp(18.0, 64.0);
    }

    // ========================================================================
    // Geometry, Snapping, Sprouting, Clean 2D & Peptide/Name Actions
    // ========================================================================

    /// Compute optimal ChemDraw / Octet-Draw next bond direction `(dx, dy)` in molecular y-up space
    /// from `atom_idx` (including automatic chair axial -> equatorial sprouting, and always pointing
    /// outward away from attached ring centroids and neighbor vectors).
    pub fn next_sprout_direction(&self, atom_idx: usize) -> [f64; 2] {
        if atom_idx >= self.scene.atoms.len() {
            let a = 30.0_f64.to_radians();
            return [a.cos(), a.sin()];
        }
        if let Some(chair_sv) = chair_sprout_vectors(&self.scene, atom_idx) {
            return chair_sv.next_recommended;
        }
        let here = [self.scene.atoms[atom_idx].x, self.scene.atoms[atom_idx].y];
        let mut nbrs: Vec<(usize, BondOrder)> = Vec::new();
        for b in &self.scene.bonds {
            if b.order == BondOrder::HydrogenBond || b.a == b.b {
                continue;
            }
            if b.a == atom_idx && b.b < self.scene.atoms.len() {
                nbrs.push((b.b, b.order));
            } else if b.b == atom_idx && b.a < self.scene.atoms.len() {
                nbrs.push((b.a, b.order));
            }
        }
        if nbrs.is_empty() {
            let a = 30.0_f64.to_radians();
            return [a.cos(), a.sin()];
        }
        let unit_to = |j: usize| -> [f64; 2] {
            let dx = self.scene.atoms[j].x - here[0];
            let dy = self.scene.atoms[j].y - here[1];
            let l = dx.hypot(dy).max(1e-6);
            [dx / l, dy / l]
        };
        if nbrs.len() == 1 {
            let (j, ord) = nbrs[0];
            let d0 = unit_to(j);
            // sp triple bond continues straight at 180°!
            if ord == BondOrder::Triple {
                return [-d0[0], -d0[1]];
            }
            let rot = |v: [f64; 2], deg: f64| -> [f64; 2] {
                let r = deg.to_radians();
                [
                    v[0] * r.cos() - v[1] * r.sin(),
                    v[0] * r.sin() + v[1] * r.cos(),
                ]
            };
            let cand_a = rot(d0, 120.0);
            let cand_b = rot(d0, -120.0);
            // Check neighbour's own neighbour for trans zig-zag continuation
            let prev: Vec<usize> = self
                .scene
                .bonds
                .iter()
                .filter_map(|b| {
                    if b.order == BondOrder::HydrogenBond {
                        return None;
                    }
                    if b.a == j && b.b != atom_idx {
                        Some(b.b)
                    } else if b.b == j && b.a != atom_idx {
                        Some(b.a)
                    } else {
                        None
                    }
                })
                .collect();
            if prev.len() == 1 {
                let axis = [
                    here[0] - self.scene.atoms[j].x,
                    here[1] - self.scene.atoms[j].y,
                ];
                let pv = [
                    self.scene.atoms[prev[0]].x - self.scene.atoms[j].x,
                    self.scene.atoms[prev[0]].y - self.scene.atoms[j].y,
                ];
                let cross_prev = axis[0] * pv[1] - axis[1] * pv[0];
                let cross_a = axis[0] * cand_a[1] - axis[1] * cand_a[0];
                return if cross_prev * cross_a > 0.0 {
                    cand_b
                } else {
                    cand_a
                };
            }
            return if cand_a[1] >= cand_b[1] {
                cand_a
            } else {
                cand_b
            };
        }

        // Gather attached ring interior arcs and outward vectors so sprouting never enters a ring.
        let rings = perceive_small_rings(self.scene.atoms.len(), &self.scene.bonds);
        struct RingSector {
            start_ccw: f64,
            span_ccw: f64,
            out_unit: [f64; 2],
        }
        let wrap_2pi = |ang: f64| -> f64 { ang.rem_euclid(2.0 * PI) };
        let mut ring_sectors: Vec<RingSector> = Vec::new();
        for ring in &rings {
            let Some(pos) = ring.iter().position(|&idx| idx == atom_idx) else {
                continue;
            };
            let len = ring.len();
            if len < 3 {
                continue;
            }
            let cx = ring.iter().map(|&idx| self.scene.atoms[idx].x).sum::<f64>() / (len as f64);
            let cy = ring.iter().map(|&idx| self.scene.atoms[idx].y).sum::<f64>() / (len as f64);
            let ox = here[0] - cx;
            let oy = here[1] - cy;
            let ol = ox.hypot(oy);
            if ol < 1e-6 {
                continue;
            }
            let out_unit = [ox / ol, oy / ol];
            let n1 = ring[(pos + len - 1) % len];
            let n2 = ring[(pos + 1) % len];
            let d1 = unit_to(n1);
            let d2 = unit_to(n2);
            let a1 = wrap_2pi(d1[1].atan2(d1[0]));
            let a2 = wrap_2pi(d2[1].atan2(d2[0]));
            let ccw_12 = wrap_2pi(a2 - a1);
            let a_in = wrap_2pi((-oy).atan2(-ox));
            let in_12 = wrap_2pi(a_in - a1) < ccw_12;
            let (start_ccw, span_ccw) = if in_12 {
                (a1, ccw_12)
            } else {
                (a2, wrap_2pi(a1 - a2))
            };
            ring_sectors.push(RingSector {
                start_ccw,
                span_ccw,
                out_unit,
            });
        }

        let is_inside_any_ring = |dir: [f64; 2]| -> bool {
            let ang = wrap_2pi(dir[1].atan2(dir[0]));
            ring_sectors.iter().any(|rs| {
                let off = wrap_2pi(ang - rs.start_ccw);
                off > 1e-4 && off + 1e-4 < rs.span_ccw
            })
        };

        let mut out_ring_sum = [0.0_f64; 2];
        for rs in &ring_sectors {
            out_ring_sum[0] += rs.out_unit[0];
            out_ring_sum[1] += rs.out_unit[1];
        }
        let out_ring_len = out_ring_sum[0].hypot(out_ring_sum[1]);
        let out_ring_dir = (out_ring_len > 1e-5).then(|| {
            [
                out_ring_sum[0] / out_ring_len,
                out_ring_sum[1] / out_ring_len,
            ]
        });

        let mut nbr_sum = [0.0_f64; 2];
        for &(j, _) in &nbrs {
            let d = unit_to(j);
            nbr_sum[0] += d[0];
            nbr_sum[1] += d[1];
        }
        let mol_centroid = self.scene.atom_centroid();
        let away_mol = [here[0] - mol_centroid[0], here[1] - mol_centroid[1]];
        let away_mol_len = away_mol[0].hypot(away_mol[1]);
        let away_mol_dir =
            (away_mol_len > 1e-5).then(|| [away_mol[0] / away_mol_len, away_mol[1] / away_mol_len]);

        if nbrs.len() == 2 {
            let d0 = unit_to(nbrs[0].0);
            let d1 = unit_to(nbrs[1].0);
            let sx = d0[0] + d1[0];
            let sy = d0[1] + d1[1];
            let sl = sx.hypot(sy);
            let (cand1, cand2) = if sl < 1e-4 {
                ([-d0[1], d0[0]], [d0[1], -d0[0]])
            } else {
                ([-sx / sl, -sy / sl], [sx / sl, sy / sl])
            };
            if !ring_sectors.is_empty() {
                let in1 = is_inside_any_ring(cand1);
                let in2 = is_inside_any_ring(cand2);
                if in1 && !in2 {
                    return cand2;
                }
                if !in1 && in2 {
                    return cand1;
                }
                if let Some(od) = out_ring_dir {
                    let dot1 = cand1[0] * od[0] + cand1[1] * od[1];
                    let dot2 = cand2[0] * od[0] + cand2[1] * od[1];
                    if dot2 > dot1 + 1e-5 {
                        return cand2;
                    }
                    if dot1 > dot2 + 1e-5 {
                        return cand1;
                    }
                    return od;
                }
            } else if sl < 1e-4 {
                if let Some(am) = away_mol_dir {
                    let dot1 = cand1[0] * am[0] + cand1[1] * am[1];
                    let dot2 = cand2[0] * am[0] + cand2[1] * am[1];
                    return if dot2 > dot1 { cand2 } else { cand1 };
                }
            }
            return cand1;
        }

        // >= 3 neighbors: pick widest angular sector gap outside all attached rings,
        // preferring outward alignment away from ring centroids and crowded atoms.
        let mut angs: Vec<f64> = nbrs
            .iter()
            .map(|&(j, _)| {
                let d = unit_to(j);
                d[1].atan2(d[0])
            })
            .collect();
        angs.sort_by(|a, b| a.total_cmp(b));

        let crowding_score = |dir: [f64; 2]| -> f64 {
            let probe = [here[0] + dir[0], here[1] + dir[1]];
            let mut pen = 0.0_f64;
            for (idx, a) in self.scene.atoms.iter().enumerate() {
                if idx == atom_idx || a.is_multi_center() {
                    continue;
                }
                let d2 = (a.x - probe[0]).powi(2) + (a.y - probe[1]).powi(2);
                if d2 < 4.0 {
                    pen += 1.0 / d2.max(0.05);
                }
            }
            pen
        };

        struct SectorCand {
            dir: [f64; 2],
            outside_rings: bool,
            outward_dot: f64,
            gap: f64,
            neg_crowding: f64,
        }

        let mut cands: Vec<SectorCand> = Vec::with_capacity(angs.len());
        for k in 0..angs.len() {
            let a = angs[k];
            let b = if k + 1 < angs.len() {
                angs[k + 1]
            } else {
                angs[0] + 2.0 * PI
            };
            let gap = b - a;
            if gap < 1e-4 {
                continue;
            }
            let mid = a + 0.5 * gap;
            let dir = [mid.cos(), mid.sin()];
            let outside_rings = !is_inside_any_ring(dir);
            let outward_dot = if let Some(od) = out_ring_dir {
                dir[0] * od[0] + dir[1] * od[1]
            } else if let Some(am) = away_mol_dir {
                let n_len = nbr_sum[0].hypot(nbr_sum[1]);
                if n_len > 1e-4 {
                    -(dir[0] * nbr_sum[0] + dir[1] * nbr_sum[1]) / n_len
                } else {
                    dir[0] * am[0] + dir[1] * am[1]
                }
            } else {
                0.0
            };
            cands.push(SectorCand {
                dir,
                outside_rings,
                outward_dot,
                gap,
                neg_crowding: -crowding_score(dir),
            });
        }

        if let Some(best) = cands.into_iter().max_by(|x, y| {
            x.outside_rings
                .cmp(&y.outside_rings)
                .then_with(|| {
                    if !ring_sectors.is_empty() {
                        (x.outward_dot > 0.0).cmp(&(y.outward_dot > 0.0))
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| {
                    if (x.gap - y.gap).abs() > 1e-2 {
                        x.gap.total_cmp(&y.gap)
                    } else {
                        x.outward_dot
                            .total_cmp(&y.outward_dot)
                            .then_with(|| x.neg_crowding.total_cmp(&y.neg_crowding))
                    }
                })
        }) {
            best.dir
        } else {
            out_ring_dir.unwrap_or([1.0, 0.0])
        }
    }

    /// Snap a dragged bond endpoint `raw_mol` from `start_mol` to nearby atoms or 30° fixed angles.
    fn snap_bond_endpoint(
        &self,
        start_mol: [f64; 2],
        raw_mol: [f64; 2],
        ignore_atom: Option<usize>,
    ) -> ([f64; 2], Option<usize>) {
        // 1. Magnetic snap onto existing atom within 0.32 bond lengths
        for (i, a) in self.scene.atoms.iter().enumerate() {
            if Some(i) == ignore_atom || a.is_multi_center() {
                continue;
            }
            if (a.x - raw_mol[0]).hypot(a.y - raw_mol[1]) < 0.32 {
                return ([a.x, a.y], Some(i));
            }
        }
        let dx = raw_mol[0] - start_mol[0];
        let dy = raw_mol[1] - start_mol[1];
        let dist = dx.hypot(dy);
        if !self.snap_angles || dist < 0.12 {
            return (raw_mol, None);
        }
        let step_rad = 30.0_f64.to_radians();
        let snapped_ang = (dy.atan2(dx) / step_rad).round() * step_rad;
        let snapped_len = if (dist - 1.0).abs() < 0.45 {
            1.0
        } else {
            (dist * 2.0).round() * 0.5
        }
        .max(1.0);
        let q = [
            start_mol[0] + snapped_len * snapped_ang.cos(),
            start_mol[1] + snapped_len * snapped_ang.sin(),
        ];
        // Re-check atom coincidence at snapped position
        for (i, a) in self.scene.atoms.iter().enumerate() {
            if Some(i) != ignore_atom
                && !a.is_multi_center()
                && (a.x - q[0]).hypot(a.y - q[1]) < 0.22
            {
                return ([a.x, a.y], Some(i));
            }
        }
        (q, None)
    }

    /// Compute 120° zig-zag alkane chain points from `start_mol` toward `cur_mol`.
    fn compute_chain_points(&self, start_mol: [f64; 2], cur_mol: [f64; 2]) -> Vec<[f64; 2]> {
        let dx = cur_mol[0] - start_mol[0];
        let dy = cur_mol[1] - start_mol[1];
        let along = dx.hypot(dy);
        let tilt = 30.0_f64.to_radians();
        let step = tilt.cos(); // 0.8660254
        let rise = tilt.sin(); // 0.5
        let count = ((along / step).round() as usize).clamp(1, 32);
        let (ux, uy) = if along > 1e-5 {
            (dx / along, dy / along)
        } else {
            (1.0, 0.0)
        };
        let nx = -uy;
        let ny = ux;
        (0..count)
            .map(|k| {
                let s = (k + 1) as f64 * step;
                let h = if k % 2 == 0 { rise } else { 0.0 };
                [
                    start_mol[0] + s * ux + h * nx,
                    start_mol[1] + s * uy + h * ny,
                ]
            })
            .collect()
    }

    /// Clean 2D coordinates: regularize bond lengths toward `1.0` and relax acyclic angles toward 120°.
    pub fn clean_2d_structure(&mut self) {
        if self.scene.atoms.is_empty() {
            return;
        }
        self.push_undo();
        if let Some(ad) = &self.backend {
            if let Some(cleaned) = ad.clean_2d(&self.scene) {
                self.scene = cleaned;
                self.recompute_live_analytics();
                self.status_msg = "Cleaned 2D coordinates (octet_mol)".to_string();
                return;
            }
        }

        // Built-in ring-preserving Clean 2D relaxation
        let rings = perceive_small_rings(self.scene.atoms.len(), &self.scene.bonds);
        let mut ring_atoms = HashSet::new();
        for r in &rings {
            for &i in r {
                ring_atoms.insert(i);
            }
        }

        for _iter in 0..48 {
            let n = self.scene.atoms.len();
            let mut forces = vec![[0.0_f64; 2]; n];

            // 1. Bond length spring toward 1.0
            for b in &self.scene.bonds {
                if b.a >= n || b.b >= n || b.a == b.b || b.order == BondOrder::HydrogenBond {
                    continue;
                }
                let dx = self.scene.atoms[b.b].x - self.scene.atoms[b.a].x;
                let dy = self.scene.atoms[b.b].y - self.scene.atoms[b.a].y;
                let d = dx.hypot(dy).max(1e-4);
                let err = d - 1.0;
                let k = if ring_atoms.contains(&b.a) && ring_atoms.contains(&b.b) {
                    0.35
                } else {
                    0.45
                };
                let fx = k * err * (dx / d);
                let fy = k * err * (dy / d);
                forces[b.a][0] += fx;
                forces[b.a][1] += fy;
                forces[b.b][0] -= fx;
                forces[b.b][1] -= fy;
            }

            // 2. Geminal 1,3-distance spring toward `sqrt(3) = 1.732` (120° angle!) for acyclic centers
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in &self.scene.bonds {
                if b.order != BondOrder::HydrogenBond && b.a < n && b.b < n && b.a != b.b {
                    adj[b.a].push(b.b);
                    adj[b.b].push(b.a);
                }
            }
            for (center, center_adj) in adj.iter().enumerate().take(n) {
                if ring_atoms.contains(&center) || center_adj.len() > 4 {
                    continue;
                }
                let target_13 =
                    if center_adj.len() == 2
                        && self.scene.bonds.iter().any(|b| {
                            b.order == BondOrder::Triple && (b.a == center || b.b == center)
                        })
                    {
                        2.0 // sp linear 180°
                    } else {
                        3.0_f64.sqrt() // 120°
                    };
                for p in 0..center_adj.len() {
                    for q in (p + 1)..center_adj.len() {
                        let u = center_adj[p];
                        let v = center_adj[q];
                        let dx = self.scene.atoms[v].x - self.scene.atoms[u].x;
                        let dy = self.scene.atoms[v].y - self.scene.atoms[u].y;
                        let d = dx.hypot(dy).max(1e-4);
                        let err = d - target_13;
                        let fx = 0.14 * err * (dx / d);
                        let fy = 0.14 * err * (dy / d);
                        forces[u][0] += fx;
                        forces[u][1] += fy;
                        forces[v][0] -= fx;
                        forces[v][1] -= fy;
                    }
                }
            }

            // 3. Soft non-bonded steric repulsion for overlapping atoms
            for i in 0..n {
                for j in (i + 1)..n {
                    if adj[i].contains(&j) {
                        continue;
                    }
                    let dx = self.scene.atoms[j].x - self.scene.atoms[i].x;
                    let dy = self.scene.atoms[j].y - self.scene.atoms[i].y;
                    let d = dx.hypot(dy).max(0.08);
                    if d < 0.82 {
                        let push = 0.08 * (0.82 - d) / d;
                        forces[i][0] -= push * dx;
                        forces[i][1] -= push * dy;
                        forces[j][0] += push * dx;
                        forces[j][1] += push * dy;
                    }
                }
            }

            for (atom, force) in self.scene.atoms.iter_mut().zip(forces.iter()).take(n) {
                if !atom.is_multi_center() {
                    atom.x += force[0].clamp(-0.18, 0.18);
                    atom.y += force[1].clamp(-0.18, 0.18);
                }
            }
        }

        self.recompute_live_analytics();
        self.status_msg = "Cleaned 2D bond lengths and angles".to_string();
    }

    /// Build a 2D L-polypeptide from `self.peptide_seq_input`.
    pub fn build_peptide_from_input(&mut self) {
        let codes = parse_peptide_sequence(&self.peptide_seq_input);
        if codes.is_empty() {
            self.status_msg =
                "Enter 1-letter (e.g. MQIFVK) or 3-letter (e.g. Ala-Pro-Tyr) peptide sequence"
                    .to_string();
            return;
        }
        let pep = build_peptide_scene(&codes);
        let n_res = codes.len();
        self.set_scene(pep);
        self.status_msg = format!("Built all-trans L-peptide ({n_res} residues)");
    }

    /// 1-click import of residues directly from the loaded protein in the NMR assignment workbench!
    pub fn import_from_loaded_protein(&mut self) {
        if self.loaded_protein_sequence.is_empty() {
            // Fallback to N-terminal Ubiquitin β-hairpin (`MQIFVKTL`) if no protein loaded yet
            let default_ubq = ["MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR", "LEU"];
            let pep = build_peptide_scene(&default_ubq);
            self.set_scene(pep);
            self.status_msg =
                "Imported Ubiquitin N-terminal 1–8 (MQIFVKTL) L-polypeptide structure".to_string();
            return;
        }
        let take_n = self
            .protein_import_max_res
            .clamp(1, self.loaded_protein_sequence.len());
        let refs: Vec<&str> = self.loaded_protein_sequence[..take_n]
            .iter()
            .map(String::as_str)
            .collect();
        let joined = refs.join("-");
        let pep = build_peptide_scene(&refs);
        self.set_scene(pep);
        self.status_msg = format!(
            "Imported first {} residues ({}) from loaded protein sequence",
            take_n, joined
        );
    }

    /// Resolve a chemical name, template name, or SMILES string into a 2D structure!
    pub fn convert_name_or_smiles_to_structure(&mut self) {
        let q = self.name_or_smiles_input.trim().to_string();
        if q.is_empty() {
            return;
        }
        if let Some(ad) = &self.backend {
            if let Some(res) = ad.name_or_smiles_to_scene(&q) {
                match res {
                    Ok(sc) => {
                        self.set_scene(sc);
                        self.status_msg = format!("Built structure from `{q}`");
                    }
                    Err(e) => self.status_msg = format!("Name/SMILES error: {e}"),
                }
                return;
            }
        }

        match builtin_name_or_smiles_to_scene(&q, &self.library) {
            Ok(sc) => {
                self.set_scene(sc);
                self.status_msg = format!("Converted `{q}` -> 2D chemical structure");
            }
            Err(e) => {
                self.status_msg = e;
            }
        }
    }

    /// Generate SMILES / systematic identifier from the current canvas structure into the bar!
    pub fn convert_structure_to_name_or_smiles(&mut self) {
        if let Some(ad) = &self.backend {
            if let Some((name, smi)) = ad.scene_to_name_and_smiles(&self.scene) {
                self.name_or_smiles_input = if name.is_empty() {
                    smi.clone()
                } else {
                    format!("{name} ({smi})")
                };
                self.status_msg = format!("Generated identifier: {}", self.name_or_smiles_input);
                return;
            }
        }
        let smi = builtin_scene_to_smiles(&self.scene);
        self.name_or_smiles_input = smi.clone();
        self.status_msg = format!("Generated SMILES: {smi}");
    }

    /// Construct a [`SceneSpectrum1D`] snapshot of the active live predicted spectrum (`1H` or `13C`).
    pub fn build_active_scene_spectrum_1d(&self) -> SceneSpectrum1D {
        let min_y = self.scene.atoms.iter().map(|a| a.y).fold(0.0_f64, f64::min);
        let cx = self.scene.atom_centroid()[0];
        let formula = if self.cached_props.formula_hill.is_empty() {
            String::new()
        } else {
            format!(" ({})", self.cached_props.formula_hill)
        };

        let solv_suffix = self
            .prediction_solvent_opt()
            .map(|s| format!(", {s}"))
            .unwrap_or_default();

        match self.nmr_tab {
            NmrViewTab::Proton1H => SceneSpectrum1D {
                origin: [cx - 5.0, min_y - 4.8],
                width_mol: 10.0,
                height_mol: 3.4,
                nucleus: "1H".to_string(),
                spectrometer_mhz: self.spectrometer_mhz,
                ppm_min: -0.5,
                ppm_max: 11.5,
                linewidth_hz: 1.4,
                show_integrals: true,
                show_peak_labels: true,
                title: Some(format!(
                    "Predicted 1H NMR{formula} ({:.0} MHz{solv_suffix})",
                    self.spectrometer_mhz
                )),
                signals: self.cached_1h.clone(),
                custom_trace: Vec::new(),
            },
            NmrViewTab::Carbon13C => SceneSpectrum1D {
                origin: [cx - 5.0, min_y - 4.8],
                width_mol: 10.0,
                height_mol: 3.4,
                nucleus: "13C".to_string(),
                spectrometer_mhz: self.spectrometer_mhz * 0.251_45,
                ppm_min: 0.0,
                ppm_max: 220.0,
                linewidth_hz: 2.0,
                show_integrals: false,
                show_peak_labels: true,
                title: Some(format!(
                    "Predicted 13C{{1H}} NMR{formula} ({:.0} MHz{solv_suffix})",
                    self.spectrometer_mhz * 0.251_45
                )),
                signals: self.cached_13c.clone(),
                custom_trace: Vec::new(),
            },
        }
    }

    /// Embed the live predicted 1D NMR spectrum (`1H` or `13C`) directly onto the drawing canvas
    /// so SVG, PDF 1.4, and PNG exports include the publication 1D NMR plot underneath the structure!
    pub fn embed_1d_spectrum_on_canvas(&mut self) {
        self.recompute_live_analytics();
        self.push_undo();
        let spec_plot = self.build_active_scene_spectrum_1d();
        self.scene
            .spectra_1d
            .retain(|s| s.nucleus != spec_plot.nucleus);
        self.scene.spectra_1d.push(spec_plot);
        self.fit_camera_to_scene();
        self.status_msg = "Embedded 1D NMR spectrum plot onto publication canvas".to_string();
    }

    /// Queue the active predicted 1D NMR spectrum for the main 1D Processing Suite (`main.rs` consumes `pending_send_to_1d`).
    pub fn send_active_1d_to_suite(&mut self) {
        self.recompute_live_analytics();
        let spec = self.build_active_scene_spectrum_1d();
        let nuc = spec.nucleus.clone();
        self.pending_send_to_1d = Some(spec);
        self.status_msg = format!("Queued predicted {nuc} spectrum for 1D Suite");
    }

    /// Predict a `1H` or `13C` 1D NMR spectrum from an explicit SMILES string strictly fail-closed
    /// (`Err` on empty/invalid SMILES) WITHOUT mutating or replacing `self.scene`.
    pub fn predict_1d_from_smiles_standalone(
        smiles: &str,
        is_13c: bool,
        proton_mhz: f64,
    ) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
        predict_1d_from_smiles_standalone_with_solvent(smiles, is_13c, proton_mhz, None)
    }

    /// Solvent-conditioned variant of [`Self::predict_1d_from_smiles_standalone`].
    pub fn predict_1d_from_smiles_standalone_with_solvent(
        smiles: &str,
        is_13c: bool,
        proton_mhz: f64,
        solvent: Option<&str>,
    ) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
        predict_1d_from_smiles_standalone_with_solvent(smiles, is_13c, proton_mhz, solvent)
    }

    /// Run optimal Kuhn-Munkres (Hungarian) 1D experimental-to-structure auto-assignment
    /// between the currently selected experimental spectrum and the active molecule's predicted signals.
    pub fn run_auto_assign_1d(&mut self) {
        let Some(exp_idx) = self.selected_experimental_idx else {
            self.status_msg = "Select an experimental 1D spectrum first".to_string();
            return;
        };
        let Some(exp_spec) = self.experimental_spectra.get(exp_idx).cloned() else {
            self.selected_experimental_idx = None;
            self.status_msg =
                "Selected experimental 1D spectrum is no longer available".to_string();
            return;
        };

        let exp_is_c13 = is_carbon_nucleus(&exp_spec.nucleus);
        self.nmr_tab = if exp_is_c13 {
            NmrViewTab::Carbon13C
        } else {
            NmrViewTab::Proton1H
        };
        if self.scene_dirty {
            self.recompute_live_analytics();
        }

        let (nucleus, pred_signals, pred_metas) = match self.nmr_tab {
            NmrViewTab::Proton1H => ("1H", &self.cached_1h, &self.cached_1h_meta),
            NmrViewTab::Carbon13C => ("13C", &self.cached_13c, &self.cached_13c_meta),
        };
        let min_sd = if exp_is_c13 { 0.50 } else { 0.06 };
        let mut pred_groups = predicted_groups_from_signals(pred_signals, nucleus);
        for grp in &mut pred_groups {
            if let Some(meta) = pred_metas.get(grp.group_idx) {
                if meta.sd_ppm.is_finite() && meta.sd_ppm > 0.0 {
                    grp.sd_ppm = meta.sd_ppm.max(min_sd);
                }
            }
        }
        let exp_peaks = extract_experimental_peaks_from_spectrum(&exp_spec);

        let locks: Vec<(usize, usize)> = self
            .auto_assign_result
            .as_ref()
            .filter(|prev| {
                prev.nucleus == nucleus
                    && prev.predicted_groups.len() == pred_groups.len()
                    && prev.experimental_peaks.len() == exp_peaks.len()
            })
            .map(|prev| prev.locked_pairs())
            .unwrap_or_default();

        // Preserve measured experimental spectrometer frequency (never fall back to predicted
        // slider or fabricate 600 MHz / CDCl3). If a proton frequency (> 350 MHz) was attached to
        // a 13C trace, convert via the exact 13C/1H gyromagnetic ratio (0.25145).
        let exp_mhz = if exp_spec.spectrometer_mhz.is_finite() && exp_spec.spectrometer_mhz > 0.0 {
            if exp_is_c13 && exp_spec.spectrometer_mhz > 350.0 {
                c13_frequency_mhz(exp_spec.spectrometer_mhz)
            } else {
                exp_spec.spectrometer_mhz
            }
        } else {
            0.0
        };
        let exp_solvent = self.experimental_solvent.as_deref().unwrap_or("");

        let res = auto_assign_1d_to_structure_with_locks(
            &pred_groups,
            &exp_peaks,
            nucleus,
            exp_mhz,
            exp_solvent,
            &locks,
        );
        self.status_msg = format!(
            "Auto-assigned {}/{} {} groups (RMSD {:.2} ppm, Conf {:.0}%)",
            res.matched_count,
            res.assignments.len(),
            res.nucleus,
            res.rmsd_ppm,
            res.mean_confidence * 100.0
        );
        self.swap_source_group = None;
        self.auto_assign_result = Some(res);
    }

    /// Manually swap, assign, or lock/unlock an experimental peak on `self.auto_assign_result`.
    pub fn swap_or_lock_nmr_assignment(
        &mut self,
        group_idx: usize,
        target_peak_idx: Option<usize>,
        lock: bool,
    ) {
        let Some(res) = self.auto_assign_result.as_mut() else {
            return;
        };
        match swap_or_lock_assignment(res, group_idx, target_peak_idx, lock) {
            Ok(()) => {
                self.status_msg = format!(
                    "Updated assignment (matched {}/{}, RMSD {:.2} ppm)",
                    res.matched_count,
                    res.assignments.len(),
                    res.rmsd_ppm
                );
            }
            Err(e) => {
                self.status_msg = format!("Assignment override error: {e}");
            }
        }
    }

    // ========================================================================
    // Live Properties, Stoichiometry & 1H / 13C NMR Predictor (Per-Molecule)
    // ========================================================================

    /// Return the active single-molecule subgraph (`OctetGraph`) selected by `selected_atoms`
    /// or `active_molecule_index` (`0` = leftmost reactant by default).
    pub fn active_molecule_subgraph(&self) -> OctetGraph {
        let sel_u32: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (sub, _, _) =
            extract_active_molecule_subgraph(&self.scene, &sel_u32, self.active_molecule_index);
        sub
    }

    /// Recompute live molecular properties, stoichiometry, and predicted 1D 1H/13C NMR
    /// for the active single-molecule subgraph (never summing Reactant + Product).
    pub fn recompute_properties_and_nmr(&mut self) {
        self.recompute_live_analytics();
    }

    pub fn recompute_live_analytics(&mut self) {
        let sel_u32: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (sub, resolved_idx, total_mols, parent_map) = extract_active_molecule_subgraph_with_map(
            &self.scene,
            &sel_u32,
            self.active_molecule_index,
        );
        self.active_molecule_index = resolved_idx;
        self.total_molecules = total_mols;

        let pred_solv_opt = self.prediction_solvent_opt().map(str::to_string);
        if let Some(ad) = &self.backend {
            if let Some(props) = ad.compute_properties(&sub) {
                self.cached_props = props;
            } else {
                self.cached_props = compute_builtin_properties(&sub);
            }
            if let Some((mut h1_pairs, mut c13_pairs)) = ad.predict_nmr_1h_13c_with_meta(
                &sub,
                self.spectrometer_mhz,
                pred_solv_opt.as_deref(),
            ) {
                sanitize_predicted_signals_with_meta(&mut h1_pairs, &sub, false);
                sanitize_predicted_signals_with_meta(&mut c13_pairs, &sub, true);
                let (mut h1, h1_meta): (Vec<_>, Vec<_>) = h1_pairs.into_iter().unzip();
                let (mut c13, c13_meta): (Vec<_>, Vec<_>) = c13_pairs.into_iter().unzip();
                remap_signal_atoms_to_parent(&mut h1, &parent_map);
                remap_signal_atoms_to_parent(&mut c13, &parent_map);
                self.cached_1h = h1;
                self.cached_13c = c13;
                self.cached_1h_meta = h1_meta;
                self.cached_13c_meta = c13_meta;
            } else {
                let (mut h1, mut c13) = predict_builtin_nmr_1h_13c(&sub);
                remap_signal_atoms_to_parent(&mut h1, &parent_map);
                remap_signal_atoms_to_parent(&mut c13, &parent_map);
                self.cached_1h_meta = vec![
                    SignalPredictionMeta {
                        sd_ppm: 0.35,
                        source: "additivity".to_string(),
                        sphere_level: 0,
                        quality: "rough".to_string(),
                    };
                    h1.len()
                ];
                self.cached_13c_meta = vec![
                    SignalPredictionMeta {
                        sd_ppm: 3.5,
                        source: "additivity".to_string(),
                        sphere_level: 0,
                        quality: "rough".to_string(),
                    };
                    c13.len()
                ];
                self.cached_1h = h1;
                self.cached_13c = c13;
            }
        } else {
            self.cached_props = compute_builtin_properties(&sub);
            let (mut h1, mut c13) = predict_builtin_nmr_1h_13c(&sub);
            remap_signal_atoms_to_parent(&mut h1, &parent_map);
            remap_signal_atoms_to_parent(&mut c13, &parent_map);
            self.cached_1h_meta = vec![
                SignalPredictionMeta {
                    sd_ppm: 0.35,
                    source: "additivity".to_string(),
                    sphere_level: 0,
                    quality: "rough".to_string(),
                };
                h1.len()
            ];
            self.cached_13c_meta = vec![
                SignalPredictionMeta {
                    sd_ppm: 3.5,
                    source: "additivity".to_string(),
                    sphere_level: 0,
                    quality: "rough".to_string(),
                };
                c13.len()
            ];
            self.cached_1h = h1;
            self.cached_13c = c13;
        }
        self.cached_stoich = compute_builtin_stoichiometry(&self.scene, self.ref_scale_mmol);
        self.scene_dirty = false;
        self.pending_live_predict = false;
        self.prediction_revision = self.prediction_revision.saturating_add(1);
    }

    /// Recompute instantaneous molecular properties and stoichiometry without running NMR prediction.
    fn recompute_props_and_stoich_fast(&mut self) {
        let sel_u32: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (sub, resolved_idx, total_mols, _parent_map) =
            extract_active_molecule_subgraph_with_map(
                &self.scene,
                &sel_u32,
                self.active_molecule_index,
            );
        self.active_molecule_index = resolved_idx;
        self.total_molecules = total_mols;
        self.cached_props = if let Some(ad) = &self.backend {
            ad.compute_properties(&sub)
                .unwrap_or_else(|| compute_builtin_properties(&sub))
        } else {
            compute_builtin_properties(&sub)
        };
        self.cached_stoich = compute_builtin_stoichiometry(&self.scene, self.ref_scale_mmol);
    }

    /// Record an interactive structure or solvent edit for debounced `nmr_predict` evaluation
    /// using `egui` monotonic time (`ctx.input(|i| i.time)`, zero `std::time::Instant`).
    pub fn mark_structure_or_solvent_edited(&mut self, now_s: f64) {
        self.clear_stale_assignment_and_hover_state();
        self.scene_dirty = true;
        self.pending_live_predict = true;
        self.last_edit_time_s = Some(now_s);
        self.recompute_props_and_stoich_fast();
    }

    /// True while a live structure/solvent edit is waiting on the monotonic debounce window.
    pub fn is_prediction_debounce_pending(&self) -> bool {
        self.pending_live_predict
    }

    /// Update prediction solvent and schedule debounced live prediction using monotonic `now_s`.
    pub fn set_prediction_solvent_debounced(&mut self, solvent: impl AsRef<str>, now_s: f64) {
        let next = normalize_prediction_solvent_string(solvent.as_ref());
        if next != self.prediction_solvent {
            self.prediction_solvent = next;
            if self.live_auto_predict_1d && now_s > 0.0 {
                self.mark_structure_or_solvent_edited(now_s);
            } else {
                self.auto_assign_result = None;
                self.swap_source_group = None;
                self.scene_dirty = true;
                self.recompute_live_analytics();
            }
        }
    }

    /// Advance the debounced prediction timer using `egui` monotonic time (`now_s`).
    /// Returns `true` when `recompute_live_analytics()` ran on this tick.
    pub fn tick_debounced_prediction(&mut self, now_s: f64) -> bool {
        self.current_frame_time_s = now_s;
        if !self.pending_live_predict {
            return false;
        }
        let elapsed = self
            .last_edit_time_s
            .map(|t| (now_s - t).max(0.0))
            .unwrap_or(self.prediction_debounce_secs);
        if elapsed >= self.prediction_debounce_secs {
            self.pending_live_predict = false;
            self.recompute_live_analytics();
            self.last_prediction_time_s = Some(now_s);
            true
        } else {
            false
        }
    }

    /// Schedule debounced prediction during live GUI interaction, or recompute synchronously
    /// when called headlessly without a monotonic frame clock.
    fn schedule_interactive_analytics(&mut self) {
        if self.live_auto_predict_1d && self.current_frame_time_s > 0.0 {
            self.mark_structure_or_solvent_edited(self.current_frame_time_s);
        } else {
            self.recompute_live_analytics();
        }
    }

    /// One-click stamp, sprout, or ring-fuse for quick rings
    /// (`"benzene"`, `"cyclohexane"`, `"cyclopentane"`, `"pyridine"`).
    pub fn stamp_quick_ring(&mut self, template_id: &str) {
        let hit = if let Some(ai) = self.target_atom_indices().first().copied() {
            Some(HoverTarget::Atom(ai))
        } else if let Some(HoverTarget::Bond(bi)) = self.hover_target {
            Some(HoverTarget::Bond(bi))
        } else {
            None
        };
        let center = if let Some(HoverTarget::Atom(ai)) = hit {
            [self.scene.atoms[ai].x, self.scene.atoms[ai].y]
        } else if self.scene.atoms.is_empty() {
            self.cam_center_mol
        } else {
            let [cx, cy] = self.scene.atom_centroid();
            [cx + 3.2, cy]
        };
        self.stamp_or_fuse_template(template_id, center, hit);
        if self.scene.atoms.len() <= 16 {
            self.fit_camera_to_scene();
        }
    }

    /// Compute implicit hydrogen count for `atom_idx` in `self.scene`
    /// (aromatic bonds = 1.5, standard valences C=4, N=3, O=2, S=2, P=3, halogens=1,
    /// accounting for formal charge, bond-order sum, and radicals).
    pub fn implicit_h_count(&self, atom_idx: usize) -> usize {
        let Some(a) = self.scene.atoms.get(atom_idx) else {
            return 0;
        };
        if a.is_multi_center() || a.text.is_some() {
            return 0;
        }
        if let Some(eh) = a.explicit_h {
            return eh as usize;
        }
        let n = self.scene.atoms.len();
        let bond_sum: f64 = self
            .scene
            .bonds
            .iter()
            .filter(|b| {
                b.a < n
                    && b.b < n
                    && b.a != b.b
                    && b.order != BondOrder::HydrogenBond
                    && !self.scene.atoms[b.a].is_multi_center()
                    && !self.scene.atoms[b.b].is_multi_center()
                    && (b.a == atom_idx || b.b == atom_idx)
            })
            .map(|b| b.order.valence_order())
            .sum();
        implicit_hydrogens(&a.label, a.charge, bond_sum, a.radical) as usize
    }

    fn describe_atom_for_refusal(&self, ai: usize) -> String {
        let Some(atom) = self.scene.atoms.get(ai) else {
            return format!("atom #{}", ai + 1);
        };
        let label = atom.label.trim();
        let mut has_arom_bond = false;
        let mut has_carbonyl_o = false;
        let mut nbr_double_c = false;
        let mut deg = 0usize;
        for b in &self.scene.bonds {
            if b.order == BondOrder::HydrogenBond || b.a == b.b {
                continue;
            }
            let other = if b.a == ai {
                b.b
            } else if b.b == ai {
                b.a
            } else {
                continue;
            };
            deg += 1;
            if b.order == BondOrder::Aromatic {
                has_arom_bond = true;
            } else if b.order == BondOrder::Double {
                if let Some(nbr) = self.scene.atoms.get(other) {
                    if nbr.label.eq_ignore_ascii_case("O") {
                        has_carbonyl_o = true;
                    } else if nbr.label.eq_ignore_ascii_case("C") {
                        nbr_double_c = true;
                    }
                }
            }
        }
        if label.eq_ignore_ascii_case("C") {
            let in_6_ring = |start: usize| -> bool {
                let adj = |u: usize| -> Vec<usize> {
                    self.scene
                        .bonds
                        .iter()
                        .filter(|b| b.order != BondOrder::HydrogenBond && b.a != b.b)
                        .filter_map(|b| {
                            if b.a == u {
                                Some(b.b)
                            } else if b.b == u {
                                Some(b.a)
                            } else {
                                None
                            }
                        })
                        .collect()
                };
                for n1 in adj(start) {
                    for n2 in adj(n1) {
                        if n2 == start {
                            continue;
                        }
                        for n3 in adj(n2) {
                            if n3 == n1 || n3 == start {
                                continue;
                            }
                            for n4 in adj(n3) {
                                if n4 == n2 || n4 == n1 || n4 == start {
                                    continue;
                                }
                                for n5 in adj(n4) {
                                    if n5 != n3
                                        && n5 != n2
                                        && n5 != n1
                                        && n5 != start
                                        && adj(n5).contains(&start)
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            };
            if has_carbonyl_o {
                return "selected carbonyl C (quaternary)".to_string();
            }
            if has_arom_bond || (nbr_double_c && in_6_ring(ai)) {
                return "selected aromatic C (quaternary)".to_string();
            }
            if deg >= 3 {
                return "selected quaternary C".to_string();
            }
        }
        if let Some(txt) = atom
            .text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return format!("selected {txt} atom");
        }
        format!("selected {label} atom (#{})", ai + 1)
    }

    /// Sprout an explicit connected functional group (`"OH"`, `"OMe"`, `"NH2"`, `"CO2H"`,
    /// `"CF3"`, `"CN"`) onto the hovered/selected atom with standard bond angles.
    pub fn sprout_functional_group(&mut self, group: &str) -> bool {
        let norm = group.trim();
        if !matches!(norm, "OH" | "OMe" | "NH2" | "CO2H" | "COOH" | "CF3" | "CN") {
            return false;
        }

        let explicit_target = self.target_atom_indices().first().copied();
        let anchor = if let Some(ai) = explicit_target {
            if self.implicit_h_count(ai) == 0 {
                let desc = self.describe_atom_for_refusal(ai);
                self.status_msg =
                    format!("Cannot attach +{norm} on {desc}: valence satisfied (0 implicit H).");
                self.sprout_toast = Some((
                    self.status_msg.clone(),
                    true,
                    self.current_frame_time_s + 4.5,
                ));
                return false;
            }
            Some(ai)
        } else if self.scene.atoms.is_empty() {
            None
        } else {
            let sel_u32 = BTreeSet::new();
            let (_sub, _resolved_idx, _total_mols, parent_map) =
                extract_active_molecule_subgraph_with_map(
                    &self.scene,
                    &sel_u32,
                    self.active_molecule_index,
                );
            let picked = parent_map
                .iter()
                .copied()
                .find(|&ai| self.scene.atoms[ai].label == "C" && self.implicit_h_count(ai) >= 1)
                .or_else(|| {
                    parent_map
                        .iter()
                        .copied()
                        .find(|&ai| self.implicit_h_count(ai) >= 1)
                });
            let Some(ai) = picked else {
                self.status_msg = format!(
                    "Cannot attach +{norm}: no atom in the active molecule has an available implicit H."
                );
                self.sprout_toast = Some((
                    self.status_msg.clone(),
                    true,
                    self.current_frame_time_s + 4.5,
                ));
                return false;
            };
            Some(ai)
        };

        self.push_undo();
        let ai = match anchor {
            Some(idx) if idx < self.scene.atoms.len() => idx,
            _ => {
                // Start cleanly with a methyl anchor if canvas is empty.
                let a = self.scene.add_atom(SceneAtom::carbon(
                    self.cam_center_mol[0],
                    self.cam_center_mol[1],
                ));
                self.selected_atoms.insert(a);
                a
            }
        };

        let d = self.next_sprout_direction(ai);
        let base_pos = [self.scene.atoms[ai].x, self.scene.atoms[ai].y];
        let rot = |v: [f64; 2], deg: f64| -> [f64; 2] {
            let r = deg.to_radians();
            [
                v[0] * r.cos() - v[1] * r.sin(),
                v[0] * r.sin() + v[1] * r.cos(),
            ]
        };

        let terminal_atom = match norm {
            "OH" => {
                let o = self.scene.add_atom(SceneAtom::new(
                    "O",
                    base_pos[0] + d[0],
                    base_pos[1] + d[1],
                ));
                self.scene.add_bond(SceneBond::single(ai, o));
                Some(o)
            }
            "OMe" => {
                let o_pos = [base_pos[0] + d[0], base_pos[1] + d[1]];
                let o = self.scene.add_atom(SceneAtom::new("O", o_pos[0], o_pos[1]));
                self.scene.add_bond(SceneBond::single(ai, o));
                let d_me = rot(d, 60.0);
                let c = self
                    .scene
                    .add_atom(SceneAtom::carbon(o_pos[0] + d_me[0], o_pos[1] + d_me[1]));
                self.scene.add_bond(SceneBond::single(o, c));
                Some(c)
            }
            "NH2" => {
                let n = self.scene.add_atom(SceneAtom::new(
                    "N",
                    base_pos[0] + d[0],
                    base_pos[1] + d[1],
                ));
                self.scene.add_bond(SceneBond::single(ai, n));
                Some(n)
            }
            "CO2H" | "COOH" => {
                let c_pos = [base_pos[0] + d[0], base_pos[1] + d[1]];
                let c = self.scene.add_atom(SceneAtom::carbon(c_pos[0], c_pos[1]));
                self.scene.add_bond(SceneBond::single(ai, c));
                let d1 = rot(d, 60.0);
                let d2 = rot(d, -60.0);
                let o1 =
                    self.scene
                        .add_atom(SceneAtom::new("O", c_pos[0] + d1[0], c_pos[1] + d1[1]));
                let o2 =
                    self.scene
                        .add_atom(SceneAtom::new("O", c_pos[0] + d2[0], c_pos[1] + d2[1]));
                self.scene
                    .add_bond(SceneBond::new(c, o1, BondOrder::Double));
                self.scene.add_bond(SceneBond::single(c, o2));
                Some(c)
            }
            "CF3" => {
                let c_pos = [base_pos[0] + d[0], base_pos[1] + d[1]];
                let c = self.scene.add_atom(SceneAtom::carbon(c_pos[0], c_pos[1]));
                self.scene.add_bond(SceneBond::single(ai, c));
                for ang in [-55.0, 0.0, 55.0] {
                    let df = rot(d, ang);
                    let f = self.scene.add_atom(SceneAtom::new(
                        "F",
                        c_pos[0] + df[0] * 0.85,
                        c_pos[1] + df[1] * 0.85,
                    ));
                    self.scene.add_bond(SceneBond::single(c, f));
                }
                Some(c)
            }
            "CN" => {
                let c_pos = [base_pos[0] + d[0], base_pos[1] + d[1]];
                let c = self.scene.add_atom(SceneAtom::carbon(c_pos[0], c_pos[1]));
                self.scene.add_bond(SceneBond::single(ai, c));
                let n = self
                    .scene
                    .add_atom(SceneAtom::new("N", c_pos[0] + d[0], c_pos[1] + d[1]));
                self.scene.add_bond(SceneBond::new(c, n, BondOrder::Triple));
                Some(c)
            }
            _ => None,
        };

        let Some(new_idx) = terminal_atom else {
            self.undo_stack.pop();
            return false;
        };
        self.selected_atoms.clear();
        self.selected_atoms.insert(new_idx);
        self.schedule_interactive_analytics();
        self.status_msg = format!("Sprouted -{norm} on atom #{ai}");
        self.sprout_toast = None;
        true
    }

    /// One-step auto-detecting import for SMILES, MOL V2000/V3000, SDF, CDXML, CDX hex,
    /// InChI, OCT JSON, or JCAMP-DX pasted text.
    pub fn paste_structure_auto(&mut self, raw: &str) -> Result<String, String> {
        let buf = raw.trim();
        if buf.is_empty() {
            return Err("Paste SMILES, MOL, CDXML, or InChI text first".to_string());
        }
        let upper = buf.to_ascii_uppercase();
        let fmt = if buf.contains("<CDXML") || buf.contains("<cdxml") {
            IoFormat::Cdxml
        } else if buf.contains("$$$$") && buf.contains("V2000") {
            IoFormat::Sdf
        } else if upper.contains("V2000") || upper.contains("V3000") || upper.contains("M  END") {
            IoFormat::MolV2000
        } else if buf.starts_with("VjCD0100") || buf.starts_with("56 6a 43 44") {
            IoFormat::CdxHex
        } else if buf.starts_with("InChI=") {
            IoFormat::InChI
        } else if buf.starts_with('{') {
            IoFormat::OctJson
        } else if upper.contains("##TITLE=") || upper.contains("##JCAMP-DX=") {
            IoFormat::JcampDx
        } else {
            IoFormat::Smiles
        };

        if let Some(ad) = &self.backend {
            if let Some(Ok(sc)) = ad.import_custom(fmt, buf) {
                self.set_scene(sc);
                self.status_msg =
                    format!("Pasted {} ({} atoms)", fmt.label(), self.scene.atoms.len());
                return Ok(fmt.label().to_string());
            }
        }

        let imported = match fmt {
            IoFormat::OctJson => serde_json::from_str::<RenderScene>(buf)
                .map_err(|e| format!("OCT JSON parse error: {e}")),
            IoFormat::Cdxml => read_cdxml(buf)
                .map(|doc| molecule_to_render_scene(&doc.merged_molecule()))
                .or_else(|_| import_builtin_cdxml(buf)),
            IoFormat::Sdf => read_sdf(buf)
                .and_then(|mut recs| {
                    recs.drain(..)
                        .next()
                        .map(|r| molecule_to_render_scene(&r.molecule))
                        .ok_or_else(|| nmr_core::octet_mol::ChemError::new("Empty SDF"))
                })
                .map_err(|e| e.message)
                .or_else(|_| import_builtin_mol_v2000(buf)),
            IoFormat::MolV2000 => read_mol(buf)
                .map(|m| molecule_to_render_scene(&m))
                .map_err(|e| e.message)
                .or_else(|_| import_builtin_mol_v2000(buf)),
            IoFormat::InChI => parse_inchi(buf)
                .map(|m| molecule_to_render_scene(&m))
                .map_err(|e| e.message),
            IoFormat::CdxHex => import_builtin_cdx_hex(buf),
            IoFormat::JcampDx => import_builtin_jcamp_dx(buf, &self.scene),
            IoFormat::Smiles => parse_smiles(buf)
                .map(|mut m| {
                    clean_2d(&mut m);
                    molecule_to_render_scene(&m)
                })
                .map_err(|e| e.message)
                .or_else(|_| builtin_name_or_smiles_to_scene(buf, &self.library)),
            _ => Err("Unsupported paste format".to_string()),
        };

        match imported {
            Ok(sc) => {
                if fmt == IoFormat::JcampDx {
                    if let Some(last_spec) = sc.spectra_1d.last().cloned() {
                        let jcamp_solv = parse_jcamp_solvent(buf);
                        self.experimental_spectra.push(last_spec);
                        self.experimental_spectra_solvents.push(jcamp_solv.clone());
                        self.selected_experimental_idx =
                            Some(self.experimental_spectra.len().saturating_sub(1));
                        self.experimental_solvent = jcamp_solv.clone();
                        if let Some(solv) = jcamp_solv {
                            self.set_prediction_solvent(solv);
                        }
                        self.show_bottom_nmr_panel = true;
                        self.auto_assign_result = None;
                    }
                }
                self.set_scene(sc);
                self.status_msg =
                    format!("Pasted {} ({} atoms)", fmt.label(), self.scene.atoms.len());
                Ok(fmt.label().to_string())
            }
            Err(e) => {
                self.status_msg = format!("Paste error ({}): {e}", fmt.label());
                Err(e)
            }
        }
    }

    /// Generate export payload into `self.io_text_buffer` for the selected [`IoFormat`].
    pub fn refresh_export_buffer(&mut self) {
        let pred_solv_opt = self.prediction_solvent_opt().map(str::to_string);
        if let Some(ad) = &self.backend {
            if let Some(res) = ad.export_custom_with_solvent(
                &self.scene,
                &self.style,
                self.selected_io_format,
                pred_solv_opt.as_deref(),
            ) {
                match res {
                    Ok(txt) => {
                        self.io_text_buffer = txt;
                        return;
                    }
                    Err(e) => {
                        self.status_msg = format!("Export error: {e}");
                        return;
                    }
                }
            }
        }

        match self.selected_io_format {
            IoFormat::OctJson => {
                self.io_text_buffer = serde_json::to_string_pretty(&self.scene)
                    .unwrap_or_else(|e| format!("JSON error: {e}"));
            }
            IoFormat::Svg => {
                self.io_text_buffer = render_scene_svg(&self.scene, &self.style);
            }
            IoFormat::Pdf => {
                let pdf = render_scene_pdf(&self.scene, &self.style);
                self.last_pdf_bytes_len = pdf.len();
                self.io_text_buffer = String::from_utf8_lossy(&pdf).into_owned();
            }
            IoFormat::Png => {
                let png = render_scene_png(&self.scene, &self.style, 144.0);
                self.last_png_bytes_len = png.len();
                let hex_preview: String = png
                    .iter()
                    .take(256)
                    .map(|b| format!("{b:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                self.io_text_buffer = format!(
                    "# Lossless PNG generated ({} bytes @ 144 DPI)\n# Header + first 256 bytes (hex):\n{}",
                    png.len(),
                    hex_preview
                );
            }
            IoFormat::MolV2000 => {
                self.io_text_buffer = export_builtin_mol_v2000(&self.scene, false);
            }
            IoFormat::Sdf => {
                self.io_text_buffer = export_builtin_mol_v2000(&self.scene, true);
            }
            IoFormat::Smiles => {
                self.io_text_buffer = builtin_scene_to_smiles(&self.scene);
            }
            IoFormat::InChI => {
                self.io_text_buffer = format!("InChI=1S/{}/h1H", self.cached_props.formula_hill);
            }
            IoFormat::Cdxml => {
                self.io_text_buffer = export_builtin_cdxml(&self.scene, &self.style);
            }
            IoFormat::CdxHex => {
                self.io_text_buffer = export_builtin_cdx_hex(&self.scene);
            }
            IoFormat::JcampDx => {
                self.io_text_buffer = export_builtin_jcamp_dx(
                    &self.cached_1h,
                    self.spectrometer_mhz,
                    &self.cached_props.formula_hill,
                    pred_solv_opt.as_deref(),
                );
            }
        }
    }

    /// Import `self.io_text_buffer` according to `self.selected_io_format`.
    pub fn import_from_buffer(&mut self) {
        let buf = self.io_text_buffer.trim().to_string();
        if buf.is_empty() {
            self.status_msg = "Paste file contents into the I/O buffer first".to_string();
            return;
        }
        if let Some(ad) = &self.backend {
            if let Some(res) = ad.import_custom(self.selected_io_format, &buf) {
                match res {
                    Ok(sc) => {
                        self.set_scene(sc);
                        self.status_msg = format!("Imported {}", self.selected_io_format.label());
                    }
                    Err(e) => self.status_msg = format!("Import error: {e}"),
                }
                return;
            }
        }

        let imported = match self.selected_io_format {
            IoFormat::OctJson => serde_json::from_str::<RenderScene>(&buf)
                .map_err(|e| format!("OCT JSON parse error: {e}")),
            IoFormat::MolV2000 | IoFormat::Sdf => import_builtin_mol_v2000(&buf),
            IoFormat::Cdxml => import_builtin_cdxml(&buf),
            IoFormat::Smiles | IoFormat::InChI => {
                builtin_name_or_smiles_to_scene(&buf, &self.library)
            }
            IoFormat::JcampDx => import_builtin_jcamp_dx(&buf, &self.scene),
            IoFormat::CdxHex => import_builtin_cdx_hex(&buf),
            _ => Err("Selected format is export-only (SVG/PDF/PNG)".to_string()),
        };

        match imported {
            Ok(sc) => {
                if self.selected_io_format == IoFormat::JcampDx {
                    if let Some(last_spec) = sc.spectra_1d.last().cloned() {
                        let jcamp_solv = parse_jcamp_solvent(&buf);
                        self.experimental_spectra.push(last_spec);
                        self.experimental_spectra_solvents.push(jcamp_solv.clone());
                        self.selected_experimental_idx =
                            Some(self.experimental_spectra.len().saturating_sub(1));
                        self.experimental_solvent = jcamp_solv.clone();
                        if let Some(solv) = jcamp_solv {
                            self.set_prediction_solvent(solv);
                        }
                        self.show_bottom_nmr_panel = true;
                        self.auto_assign_result = None;
                    }
                }
                self.set_scene(sc);
                self.status_msg = format!("Imported {}", self.selected_io_format.label());
            }
            Err(e) => {
                self.status_msg = e;
            }
        }
    }
}

// ============================================================================
// 4. Interactive `egui` UI, Toolbars, Keyboard Shortcuts & `Painter` Canvas
// ============================================================================

impl OctetDrawPanel {
    /// Alias for [`Self::ui`] so callers can invoke either `panel.show(ui)` or `panel.ui(ui)`.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        self.ui(ui);
    }

    /// Render the complete interactive Octet Chemical Draw & 1D NMR Studio inside `ui`.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let now_s = ui.input(|i| i.time);
        self.current_frame_time_s = now_s;
        if let Some((_, _, exp_t)) = self.sprout_toast {
            if exp_t.is_finite() && now_s > exp_t {
                self.sprout_toast = None;
            }
        }
        let toast_anchor = ui.max_rect();
        if self.live_auto_predict_1d {
            if self.pending_live_predict {
                if !self.tick_debounced_prediction(now_s) {
                    let elapsed = self
                        .last_edit_time_s
                        .map(|t| (now_s - t).max(0.0))
                        .unwrap_or(0.0);
                    let rem = (self.prediction_debounce_secs - elapsed).clamp(0.01, 0.25);
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_secs_f64(rem));
                }
            } else if self.scene_dirty {
                self.recompute_live_analytics();
                self.last_prediction_time_s = Some(now_s);
            }
        } else if self.scene_dirty {
            self.recompute_live_analytics();
        }

        let ctx = ui.ctx().clone();
        self.draw_template_gallery_window(&ctx);
        self.draw_io_modal_window(&ctx);
        self.draw_hotkey_legend_window(&ctx);

        egui::Panel::top("octet_top_workflow_bar").show(ui, |ui| {
            self.draw_top_workflow_bar(ui);
            egui::CollapsingHeader::new(
                egui::RichText::new("Advanced Tools & Templates").size(12.5),
            )
            .id_salt("octet_advanced_tools_collapse")
            .default_open(false)
            .show(ui, |ui| {
                self.draw_advanced_tools_panel(ui);
            });
        });

        if self.show_bottom_nmr_panel {
            egui::Panel::bottom("octet_bottom_nmr_inspector")
                .default_size(220.0)
                .min_size(180.0)
                .show(ui, |ui| {
                    self.draw_bottom_nmr_inspector(ui);
                });
        }

        if self.show_right_drawer {
            egui::Panel::right("octet_right_props_drawer")
                .default_size(225.0)
                .min_size(195.0)
                .max_size(260.0)
                .show(ui, |ui| {
                    self.draw_properties_and_stoichiometry_drawer(ui);
                });
        }

        let dark_mode = ui.visuals().dark_mode;
        let rail_bg = if dark_mode {
            egui::Color32::from_rgb(20, 27, 40)
        } else {
            egui::Color32::from_rgb(244, 247, 251)
        };
        let rail_border = if dark_mode {
            egui::Color32::from_rgb(51, 65, 85)
        } else {
            egui::Color32::from_rgb(203, 213, 225)
        };
        egui::Panel::left("octet_left_tool_rail")
            .default_size(40.0)
            .min_size(40.0)
            .max_size(42.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(rail_bg)
                    .stroke(egui::Stroke::new(1.0, rail_border))
                    .inner_margin(egui::Margin::ZERO),
            )
            .show(ui, |ui| {
                self.draw_left_vector_tool_rail(ui);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.draw_interactive_canvas(ui);
        });

        // U17: floating top-right toast overlay on sprout refusal / action feedback
        if let Some((toast_msg, is_err, _)) = self.sprout_toast.clone() {
            let mut dismiss = false;
            let (fill, txt_col, stroke_col) = if is_err {
                (
                    egui::Color32::from_rgb(127, 29, 29),
                    egui::Color32::from_rgb(254, 226, 226),
                    egui::Color32::from_rgb(239, 68, 68),
                )
            } else if dark_mode {
                (
                    egui::Color32::from_rgb(6, 78, 59),
                    egui::Color32::from_rgb(209, 250, 229),
                    egui::Color32::from_rgb(16, 185, 129),
                )
            } else {
                (
                    egui::Color32::from_rgb(209, 250, 229),
                    egui::Color32::from_rgb(6, 78, 59),
                    egui::Color32::from_rgb(16, 185, 129),
                )
            };
            let toast_w = (toast_anchor.width() - 24.0).clamp(240.0, 640.0);
            egui::Area::new(egui::Id::unique("octet_sketcher_toast_overlay"))
                .order(egui::Order::Foreground)
                .pivot(egui::Align2::RIGHT_TOP)
                .fixed_pos(egui::pos2(
                    toast_anchor.right() - 12.0,
                    toast_anchor.top() + 36.0,
                ))
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(fill)
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(10, 5))
                        .stroke(egui::Stroke::new(1.25, stroke_col))
                        .show(ui, |ui| {
                            ui.set_max_width(toast_w);
                            ui.horizontal(|ui| {
                                let label_max_w = (toast_w - 28.0).max(160.0);
                                ui.vertical(|ui| {
                                    ui.set_max_width(label_max_w);
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&toast_msg)
                                                .size(12.0)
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
                self.sprout_toast = None;
            }
        }
    }

    fn draw_top_workflow_bar(&mut self, ui: &mut egui::Ui) {
        // <= 5 primary toolbar controls (drawing tools live in the ChemDraw-style left vector icon rail;
        // Undo/Redo/Clear/Extras live in Advanced Tools & Templates and right-click context menu):
        // Clean 2D, Active Molecule, Inspector, 1D NMR, Import/Export
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(egui::RichText::new("Clean 2D").size(12.5))
                .on_hover_text("Regularize bond lengths and 120 deg angles")
                .clicked()
            {
                self.clean_2d_structure();
            }

            ui.separator();

            let n_mols = self.total_molecules.max(1);
            let cur_mol_idx = self.active_molecule_index.min(n_mols - 1);
            let mol_sel_text = if self.total_molecules == 0 {
                "No Molecule".to_string()
            } else {
                self.molecule_display_label(cur_mol_idx)
            };
            ui.label(egui::RichText::new("Active:").size(12.5));
            egui::ComboBox::from_id_salt("octet_active_molecule_combo")
                .selected_text(egui::RichText::new(mol_sel_text).size(12.5))
                .show_ui(ui, |ui| {
                    for idx in 0..n_mols {
                        let lbl = self.molecule_display_label(idx);
                        if ui
                            .selectable_label(
                                cur_mol_idx == idx,
                                egui::RichText::new(lbl).size(12.5),
                            )
                            .clicked()
                        {
                            self.active_molecule_index = idx;
                            self.selected_atoms.clear();
                            self.clear_stale_assignment_and_hover_state();
                            self.recompute_live_analytics();
                        }
                    }
                });

            ui.separator();

            egui::containers::menu::MenuButton::new(egui::RichText::new("Quick Sketch").size(12.5))
                .config(
                    egui::containers::menu::MenuConfig::new()
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
                )
                .ui(ui, |ui| {
                    self.draw_quick_sketch_menu_contents(ui);
                });
            if ui
                .button(egui::RichText::new("Import / Export").size(12.5))
                .on_hover_text(
                    "CDXML, CDX, OCT, MOL/SDF, SMILES, InChI, JCAMP-DX, SVG, PDF 1.4, PNG",
                )
                .clicked()
            {
                self.refresh_export_buffer();
                self.show_io_modal = !self.show_io_modal;
            }
        });
    }

    fn draw_quick_sketch_menu_contents(&mut self, ui: &mut egui::Ui) {
        ui.set_min_width(290.0);
        ui.label(egui::RichText::new("Quick Rings").size(11.5).strong());
        ui.horizontal_wrapped(|ui| {
            for (lbl, tid) in [
                ("Benzene", "benzene"),
                ("Cyclohexane", "cyclohexane"),
                ("Cyclopentane", "cyclopentane"),
                ("Pyridine", "pyridine"),
            ] {
                if ui.button(egui::RichText::new(lbl).size(11.5)).clicked() {
                    self.stamp_quick_ring(tid);
                    ui.close();
                }
            }
        });
        ui.separator();
        ui.label(
            egui::RichText::new("Sprout Functional Group")
                .size(11.5)
                .strong(),
        );
        ui.horizontal_wrapped(|ui| {
            for grp in ["OH", "OMe", "NH2", "CO2H", "CF3", "CN"] {
                if ui.button(egui::RichText::new(grp).size(11.5)).clicked() {
                    self.sprout_functional_group(grp);
                    ui.close();
                }
            }
        });
        ui.separator();
        let paste_lbl = ui.label(
            egui::RichText::new("Paste SMILES / MOL / CDXML")
                .size(11.5)
                .strong(),
        );
        ui.horizontal(|ui| {
            let te = ui
                .add(
                    egui::TextEdit::singleline(&mut self.quick_paste_buffer)
                        .hint_text("SMILES, V2000 MOL, or CDXML")
                        .desired_width(210.0),
                )
                .labelled_by(paste_lbl.id);
            if te.changed() {
                self.quick_paste_error = None;
            }
            let enter = (te.lost_focus() || te.has_focus())
                && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if ui.button(egui::RichText::new("Apply").size(11.5)).clicked() || enter {
                let raw = self.quick_paste_buffer.clone();
                match self.paste_structure_auto(&raw) {
                    Ok(_) => {
                        self.quick_paste_error = None;
                        ui.close();
                    }
                    Err(err) => {
                        self.quick_paste_error = Some(err);
                    }
                }
            }
        });
        if let Some(err) = &self.quick_paste_error {
            ui.colored_label(
                ui.visuals().error_fg_color,
                egui::RichText::new(err).size(11.0),
            );
        }
        ui.separator();
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.show_hotkey_legend,
                egui::RichText::new("Hotkey Legend (?)").size(11.5),
            );
            ui.checkbox(
                &mut self.live_auto_predict_1d,
                egui::RichText::new("Live 1D Predict").size(11.5),
            );
        });
    }

    /// Draw the compact toggleable floating sketch hotkey legend window anchored inside the canvas.
    pub fn draw_hotkey_legend_window(&mut self, ctx: &egui::Context) {
        let canvas_bounds = self.last_canvas_rect.unwrap_or_else(|| {
            egui::Rect::from_min_size(egui::pos2(16.0, 96.0), egui::vec2(1200.0, 720.0))
        });
        self.draw_hotkey_legend_window_in_rect(ctx, canvas_bounds);
    }

    /// Draw the compact toggleable hotkey legend anchored cleanly inside `bounds_rect` (`U12`).
    pub fn draw_hotkey_legend_window_in_rect(
        &mut self,
        ctx: &egui::Context,
        bounds_rect: egui::Rect,
    ) {
        if !self.show_hotkey_legend {
            return;
        }
        let mut open = self.show_hotkey_legend;
        let anchor_pos = egui::pos2(
            bounds_rect.left() + 14.0,
            bounds_rect.top().max(86.0) + 12.0,
        );
        let constrain = egui::Rect::from_min_max(
            egui::pos2(bounds_rect.left() + 4.0, bounds_rect.top().max(80.0)),
            egui::pos2(
                bounds_rect.right().max(bounds_rect.left() + 340.0),
                bounds_rect
                    .bottom()
                    .max(bounds_rect.top().max(80.0) + 260.0),
            ),
        );
        egui::Window::new("Sketch Hotkeys")
            .open(&mut open)
            .resizable(false)
            .default_width(310.0)
            .default_pos(anchor_pos)
            .constrain_to(constrain)
            .show(ctx, |ui| {
                egui::Grid::new("octet_hotkey_legend_grid")
                    .num_columns(2)
                    .striped(true)
                    .show(ui, |ui| {
                        for (keys, desc) in [
                            ("C N O S P F", "Assign hovered/selected atom"),
                            ("L / B / Shift+B / I", "Cl / Br / B / I atom"),
                            (
                                "1 / 2 / 3 / W / H",
                                "Single / Double / Triple / Wedge / Hash",
                            ),
                            (
                                "A / 6 / 5 / Y",
                                "Benzene / Cyclohexane / Cyclopentane / Pyridine",
                            ),
                            ("V / T / Esc", "Select box / Text / Clear selection"),
                            ("Ctrl+V / Del", "Paste SMILES/MOL/CDXML / Delete"),
                            ("? or F1", "Toggle this hotkey legend"),
                        ] {
                            ui.label(egui::RichText::new(keys).size(11.5).monospace().strong());
                            ui.label(egui::RichText::new(desc).size(11.5));
                            ui.end_row();
                        }
                    });
            });
        self.show_hotkey_legend = open;
    }

    /// ChemDraw-style left vertical vector icon rail (~40 px wide, 16 tools, pure `egui::Painter`
    /// geometric vector icons, zero emojis, single composite interactive widget).
    fn draw_left_vector_tool_rail(&mut self, ui: &mut egui::Ui) {
        let specs = rail_tool_specs();
        let avail = ui.available_size();
        let rail_w = avail.x.clamp(38.0, 42.0);
        let n_tools = specs.len() as f32;
        let n_dividers = 3.0_f32;
        let divider_gap = 7.0_f32;
        let pad_top = 4.0_f32;
        let pad_bot = 4.0_f32;
        let btn_h =
            ((avail.y - pad_top - pad_bot - n_dividers * divider_gap) / n_tools).clamp(22.0, 32.0);
        let total_h = (pad_top + pad_bot + n_tools * btn_h + n_dividers * divider_gap)
            .min(avail.y.max(200.0));

        let (rail_rect, response) =
            ui.allocate_exact_size(egui::vec2(rail_w, total_h), egui::Sense::click());
        self.last_tool_rail_rect = Some(rail_rect);
        self.last_tool_slot_rects.clear();

        let painter = ui.painter_at(rail_rect);
        let dark = ui.visuals().dark_mode;

        let active_bg = if dark {
            egui::Color32::from_rgb(30, 58, 138)
        } else {
            egui::Color32::from_rgb(219, 234, 254)
        };
        let active_border = if dark {
            egui::Color32::from_rgb(96, 165, 250)
        } else {
            egui::Color32::from_rgb(37, 99, 235)
        };
        let active_fg = if dark {
            egui::Color32::from_rgb(224, 242, 254)
        } else {
            egui::Color32::from_rgb(29, 78, 216)
        };
        let hover_bg = if dark {
            egui::Color32::from_rgb(41, 53, 72)
        } else {
            egui::Color32::from_rgb(226, 232, 240)
        };
        let hover_border = if dark {
            egui::Color32::from_rgb(100, 116, 139)
        } else {
            egui::Color32::from_rgb(148, 163, 184)
        };
        let idle_fg = if dark {
            egui::Color32::from_rgb(226, 232, 240)
        } else {
            egui::Color32::from_rgb(30, 41, 59)
        };
        let divider_col = if dark {
            egui::Color32::from_rgb(51, 65, 85)
        } else {
            egui::Color32::from_rgb(203, 213, 225)
        };

        let hover_pos = response.hover_pos();
        let click_pos = response
            .clicked()
            .then(|| response.interact_pointer_pos())
            .flatten();
        let mut hovered_spec: Option<usize> = None;

        let mut y = rail_rect.top() + pad_top;
        for (idx, spec) in specs.iter().enumerate() {
            // Insert subtle group dividers after Eraser (4), Chain (10), and Cyclopentane (13)
            if idx == 4 || idx == 10 || idx == 13 {
                let div_y = y + 0.5 * divider_gap;
                painter.line_segment(
                    [
                        egui::pos2(rail_rect.left() + 6.0, div_y),
                        egui::pos2(rail_rect.right() - 6.0, div_y),
                    ],
                    egui::Stroke::new(1.0, divider_col),
                );
                y += divider_gap;
            }

            let slot_rect = egui::Rect::from_min_size(
                egui::pos2(rail_rect.left() + 4.0, y + 1.0),
                egui::vec2((rail_rect.width() - 8.0).max(24.0), (btn_h - 2.0).max(18.0)),
            );
            y += btn_h;

            self.last_tool_slot_rects
                .push((spec.tool.clone(), slot_rect));

            let is_active = self.active_tool == spec.tool;
            let is_hovered = hover_pos.is_some_and(|hp| slot_rect.contains(hp));
            if is_hovered {
                hovered_spec = Some(idx);
            }
            if let Some(cp) = click_pos {
                if slot_rect.contains(cp) {
                    self.active_tool = spec.tool.clone();
                    self.status_msg = format!("Tool: {} [{}]", spec.name, spec.shortcut);
                }
            }

            if is_active {
                painter.rect_filled(slot_rect, 4.0, active_bg);
                painter.rect_stroke(
                    slot_rect,
                    4.0,
                    egui::Stroke::new(1.5, active_border),
                    egui::StrokeKind::Inside,
                );
            } else if is_hovered {
                painter.rect_filled(slot_rect, 4.0, hover_bg);
                painter.rect_stroke(
                    slot_rect,
                    4.0,
                    egui::Stroke::new(1.0, hover_border),
                    egui::StrokeKind::Inside,
                );
            }

            let icon_fg = if is_active { active_fg } else { idle_fg };
            let icon_side = slot_rect.width().min(slot_rect.height()) * 0.72;
            let icon_rect =
                egui::Rect::from_center_size(slot_rect.center(), egui::vec2(icon_side, icon_side));
            paint_rail_tool_icon(&painter, icon_rect, spec.icon, icon_fg);
        }

        if let Some(h_idx) = hovered_spec {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            let spec = &specs[h_idx];
            response.on_hover_ui_at_pointer(|ui| {
                ui.label(
                    egui::RichText::new(format!("{} ({})", spec.name, spec.shortcut))
                        .size(12.0)
                        .strong(),
                );
                ui.label(egui::RichText::new(spec.hint).size(11.0).weak());
            });
        }
    }

    fn molecule_display_label(&self, idx: usize) -> String {
        if let Some(row) = self.cached_stoich.get(idx) {
            format!(
                "Mol {}/{} ({}: {})",
                idx + 1,
                self.total_molecules.max(1),
                row.role,
                row.formula
            )
        } else {
            format!("Mol {}/{}", idx + 1, self.total_molecules.max(1))
        }
    }

    fn draw_advanced_tools_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !self.undo_stack.is_empty(),
                    egui::Button::new(egui::RichText::new("Undo").size(12.5)),
                )
                .on_hover_text("Undo (Cmd/Ctrl+Z)")
                .clicked()
            {
                self.undo();
            }
            if ui
                .add_enabled(
                    !self.redo_stack.is_empty(),
                    egui::Button::new(egui::RichText::new("Redo").size(12.5)),
                )
                .on_hover_text("Redo (Cmd/Ctrl+Shift+Z)")
                .clicked()
            {
                self.redo();
            }
            if ui
                .button(egui::RichText::new("Clear").size(12.5))
                .on_hover_text("Clear canvas")
                .clicked()
            {
                self.set_scene(RenderScene::new());
                self.status_msg = "Cleared canvas".to_string();
            }
            ui.separator();

            ui.label(egui::RichText::new("Style:").size(12.5));
            let cur_preset = self.style.preset;
            egui::ComboBox::from_id_salt("octet_journal_style_combo")
                .selected_text(egui::RichText::new(cur_preset.name()).size(12.5))
                .show_ui(ui, |ui| {
                    for &preset in JournalStyle::ALL {
                        if ui
                            .selectable_label(
                                cur_preset == preset,
                                egui::RichText::new(preset.name()).size(12.5),
                            )
                            .clicked()
                        {
                            let cpk = self.style.color_by_element;
                            self.style = preset.to_style();
                            self.style.color_by_element = cpk;
                            self.status_msg = format!(
                                "Applied {} style ({:.1} pt bond, {:.2} pt line)",
                                preset.name(),
                                self.style.bond_length_pt,
                                self.style.line_width_pt
                            );
                        }
                    }
                });

            ui.checkbox(
                &mut self.style.color_by_element,
                egui::RichText::new("CPK").size(12.5),
            )
            .on_hover_text("Color heteroatoms by IUPAC CPK palette");
            ui.checkbox(
                &mut self.snap_angles,
                egui::RichText::new("Snap 30 deg").size(12.5),
            );
            ui.checkbox(&mut self.show_grid, egui::RichText::new("Grid").size(12.5));

            ui.separator();

            ui.label(egui::RichText::new("Name/SMILES:").size(12.5));
            let name_resp = ui.add(
                egui::TextEdit::singleline(&mut self.name_or_smiles_input).desired_width(120.0),
            );
            if name_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                self.convert_name_or_smiles_to_structure();
            }
            if ui
                .button(egui::RichText::new("To Struct").size(11.5))
                .on_hover_text("Name or SMILES to 2D Structure")
                .clicked()
            {
                self.convert_name_or_smiles_to_structure();
            }
            if ui
                .button(egui::RichText::new("To SMILES").size(11.5))
                .on_hover_text("Current Structure to SMILES")
                .clicked()
            {
                self.convert_structure_to_name_or_smiles();
            }

            ui.separator();

            ui.label(egui::RichText::new("Peptide:").size(12.5));
            ui.add(egui::TextEdit::singleline(&mut self.peptide_seq_input).desired_width(96.0));
            if ui.button(egui::RichText::new("Build").size(11.5)).clicked() {
                self.build_peptide_from_input();
            }
            let prot_label = if self.loaded_protein_sequence.is_empty() {
                "Import Protein Seq".to_string()
            } else {
                format!(
                    "Import Protein (1-{})",
                    self.protein_import_max_res
                        .min(self.loaded_protein_sequence.len())
                )
            };
            if ui
                .button(egui::RichText::new(prot_label).size(11.5))
                .on_hover_text("1-click import polypeptide from the loaded NMR protein sequence")
                .clicked()
            {
                self.import_from_loaded_protein();
            }

            if ui
                .button(egui::RichText::new("Templates").size(11.5))
                .clicked()
            {
                self.show_template_gallery = !self.show_template_gallery;
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(egui::RichText::new("Atoms & Groups:").size(11.0).weak());
            for sym in [
                "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Mg", "Pd", "K", "H",
            ] {
                if ui
                    .button(egui::RichText::new(sym).size(11.5))
                    .on_hover_text(format!("Set hovered/selected atom to {sym}"))
                    .clicked()
                {
                    self.apply_atom_element_or_group(sym, None);
                }
            }
            ui.separator();
            for grp in ["Boc", "Fmoc", "Ph", "Ac", "tBu", "COOH", "NO2", "CF3"] {
                if ui
                    .button(egui::RichText::new(grp).size(11.5))
                    .on_hover_text(format!(
                        "Apply condensed {grp} group to hovered/selected atom"
                    ))
                    .clicked()
                {
                    let anchor = if grp == "NO2" { "N" } else { "C" };
                    self.apply_atom_element_or_group(anchor, Some(grp));
                }
            }
            ui.separator();
            if ui
                .button(egui::RichText::new("Charge +").size(11.5))
                .on_hover_text("Increment formal charge (+)")
                .clicked()
            {
                self.adjust_atom_charge(1);
            }
            if ui
                .button(egui::RichText::new("Charge -").size(11.5))
                .on_hover_text("Decrement formal charge (-)")
                .clicked()
            {
                self.adjust_atom_charge(-1);
            }
            if ui
                .button(egui::RichText::new("(R)/(S)").size(11.5))
                .on_hover_text("Toggle CIP (R)/(S) stereocenter badge on hovered/selected atom")
                .clicked()
            {
                self.toggle_cip_badge();
            }
            if ui
                .button(egui::RichText::new("Highlight").size(11.5))
                .on_hover_text("Toggle soft ring/atom highlight")
                .clicked()
            {
                self.toggle_selection_highlight();
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(egui::RichText::new("Sprouts & Rings:").size(11.0).weak());
            for (lbl, tid) in [
                ("Benzene", "benzene"),
                ("CyHex", "cyclohexane"),
                ("CyPent", "cyclopentane"),
                ("Pyridine", "pyridine"),
            ] {
                if ui.button(egui::RichText::new(lbl).size(11.5)).clicked() {
                    self.stamp_quick_ring(tid);
                }
            }
            ui.separator();
            for grp in ["OH", "OMe", "NH2", "CO2H", "CF3", "CN"] {
                if ui.button(egui::RichText::new(grp).size(11.5)).clicked() {
                    self.sprout_functional_group(grp);
                }
            }
            ui.separator();
            ui.add(
                egui::TextEdit::singleline(&mut self.quick_paste_buffer)
                    .hint_text("SMILES / MOL / CDXML")
                    .desired_width(145.0),
            );
            if ui
                .button(egui::RichText::new("Paste Apply").size(11.5))
                .clicked()
            {
                let raw = self.quick_paste_buffer.clone();
                let _ = self.paste_structure_auto(&raw);
            }
            if ui
                .selectable_label(
                    self.show_hotkey_legend,
                    egui::RichText::new("Hotkeys (?)").size(11.5),
                )
                .clicked()
            {
                self.show_hotkey_legend = !self.show_hotkey_legend;
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(egui::RichText::new("Extra Stamps:").size(11.0).weak());
            for (lbl, tid) in [
                ("3-Ring", "cyclopropane"),
                ("4-Ring", "cyclobutane"),
                ("7-Ring", "cycloheptane"),
                ("8-Ring", "cyclooctane"),
                ("Chair 4C1", "chair_cyclohexane_1"),
                ("Chair 1C4", "chair_cyclohexane_2"),
                ("Norbornane", "norbornane"),
                ("Adamantane", "adamantane"),
                ("Steroid", "steroid_core"),
            ] {
                let target = DrawTool::RingStamp {
                    template_id: tid.to_string(),
                };
                if ui
                    .selectable_label(
                        self.active_tool == target,
                        egui::RichText::new(lbl).size(11.5),
                    )
                    .clicked()
                {
                    self.active_tool = target;
                }
            }
            for (lbl, target) in [
                (
                    "Wavy",
                    DrawTool::Bond {
                        order: BondOrder::Single,
                        stereo: BondStereo::Wavy,
                    },
                ),
                (
                    "Dative",
                    DrawTool::Bond {
                        order: BondOrder::Single,
                        stereo: BondStereo::Dative,
                    },
                ),
                (
                    "Aromatic",
                    DrawTool::Bond {
                        order: BondOrder::Aromatic,
                        stereo: BondStereo::None,
                    },
                ),
                (
                    "Equilibrium",
                    DrawTool::ReactionArrow {
                        kind: ArrowKind::Equilibrium,
                    },
                ),
                (
                    "Retrosynth",
                    DrawTool::ReactionArrow {
                        kind: ArrowKind::Retrosynthetic,
                    },
                ),
                (
                    "Resonance",
                    DrawTool::ReactionArrow {
                        kind: ArrowKind::Resonance,
                    },
                ),
                (
                    "No-Go",
                    DrawTool::ReactionArrow {
                        kind: ArrowKind::NoGo,
                    },
                ),
                (
                    "Fishhook 1e-",
                    DrawTool::CurvedArrow {
                        kind: PushingArrowKind::FishhookOneElectron,
                    },
                ),
                (
                    "[ ]n Polymer",
                    DrawTool::Bracket {
                        style: BracketStyle::Square,
                    },
                ),
                (
                    "s Orbital",
                    DrawTool::Orbital {
                        orbital_type: OrbitalType::S,
                    },
                ),
                (
                    "p Orbital",
                    DrawTool::Orbital {
                        orbital_type: OrbitalType::P,
                    },
                ),
                (
                    "d Orbital",
                    DrawTool::Orbital {
                        orbital_type: OrbitalType::DClover,
                    },
                ),
                (
                    "dz2 Orbital",
                    DrawTool::Orbital {
                        orbital_type: OrbitalType::Dz2,
                    },
                ),
                ("TLC Plate", DrawTool::TlcPlate),
            ] {
                if ui
                    .selectable_label(
                        self.active_tool == target,
                        egui::RichText::new(lbl).size(11.5),
                    )
                    .clicked()
                {
                    self.active_tool = target;
                }
            }
        });
    }

    // ========================================================================
    // Atom / Bond Mutation Helpers & ChemDraw Keyboard Shortcuts
    // ========================================================================

    fn target_atom_indices(&self) -> Vec<usize> {
        if !self.selected_atoms.is_empty() {
            let mut v: Vec<usize> = self
                .selected_atoms
                .iter()
                .copied()
                .filter(|&i| i < self.scene.atoms.len())
                .collect();
            v.sort_unstable();
            return v;
        }
        if let Some(HoverTarget::Atom(i)) = self.hover_target {
            if i < self.scene.atoms.len() {
                return vec![i];
            }
        }
        Vec::new()
    }

    fn apply_atom_element_or_group(&mut self, element: &str, group_text: Option<&str>) {
        let targets = self.target_atom_indices();
        if targets.is_empty() {
            self.status_msg = format!(
                "Hover or select an atom first to label as {}",
                group_text.unwrap_or(element)
            );
            return;
        }
        self.push_undo();
        for i in targets {
            self.scene.atoms[i].label = element.to_string();
            self.scene.atoms[i].text = group_text.map(str::to_string);
            self.scene.atoms[i].show_carbon = element == "C" && group_text.is_none();
        }
        self.schedule_interactive_analytics();
    }

    fn adjust_atom_charge(&mut self, delta: i8) {
        let targets = self.target_atom_indices();
        if targets.is_empty() {
            return;
        }
        self.push_undo();
        for i in targets {
            self.scene.atoms[i].charge = (self.scene.atoms[i].charge + delta).clamp(-4, 4);
        }
        self.schedule_interactive_analytics();
    }

    fn toggle_cip_badge(&mut self) {
        let targets = self.target_atom_indices();
        if targets.is_empty() {
            return;
        }
        self.push_undo();
        for i in targets {
            self.scene.atoms[i].cip_label = match self.scene.atoms[i].cip_label.as_deref() {
                None => Some("(R)".to_string()),
                Some("(R)") => Some("(S)".to_string()),
                _ => None,
            };
        }
        self.schedule_interactive_analytics();
    }

    fn toggle_selection_highlight(&mut self) {
        let targets = self.target_atom_indices();
        if targets.is_empty() {
            return;
        }
        self.push_undo();
        let hl_col = HIGHLIGHT_PALETTE[5].1; // Soft Cyan
        for i in targets {
            self.scene.atoms[i].highlight = if self.scene.atoms[i].highlight.is_some() {
                None
            } else {
                Some(hl_col)
            };
        }
    }

    fn delete_hovered_or_selected(&mut self) {
        if !self.selected_atoms.is_empty() {
            let gone = self.selected_atoms.clone();
            self.push_undo();
            self.remove_atoms_set(&gone);
            self.selected_atoms.clear();
            self.recompute_live_analytics();
            return;
        }
        let Some(ht) = self.hover_target else {
            return;
        };
        self.push_undo();
        match ht {
            HoverTarget::Atom(i) => {
                let mut gone = HashSet::new();
                gone.insert(i);
                self.remove_atoms_set(&gone);
            }
            HoverTarget::Bond(bi) => {
                if bi < self.scene.bonds.len() {
                    // ChemDraw rule: Delete on multiple bond lowers order first, single bond deletes!
                    match self.scene.bonds[bi].order {
                        BondOrder::Triple => self.scene.bonds[bi].order = BondOrder::Double,
                        BondOrder::Double | BondOrder::Aromatic => {
                            self.scene.bonds[bi].order = BondOrder::Single;
                        }
                        _ => {
                            self.scene.bonds.remove(bi);
                        }
                    }
                }
            }
            HoverTarget::ReactionArrow(i) if i < self.scene.reaction_arrows.len() => {
                self.scene.reaction_arrows.remove(i);
            }
            HoverTarget::CurvedArrow(i) if i < self.scene.curved_arrows.len() => {
                self.scene.curved_arrows.remove(i);
            }
            HoverTarget::Bracket(i) if i < self.scene.brackets.len() => {
                self.scene.brackets.remove(i);
            }
            HoverTarget::Orbital(i) if i < self.scene.orbitals.len() => {
                self.scene.orbitals.remove(i);
            }
            HoverTarget::TlcPlate(i) if i < self.scene.tlc_plates.len() => {
                self.scene.tlc_plates.remove(i);
            }
            HoverTarget::Spectrum1D(i) if i < self.scene.spectra_1d.len() => {
                self.scene.spectra_1d.remove(i);
            }
            HoverTarget::Text(i) if i < self.scene.texts.len() => {
                self.scene.texts.remove(i);
            }
            _ => {}
        }
        self.hover_target = None;
        self.recompute_live_analytics();
    }

    fn remove_atoms_set(&mut self, gone: &HashSet<usize>) {
        let mut remap = Vec::with_capacity(self.scene.atoms.len());
        let mut new_atoms = Vec::with_capacity(self.scene.atoms.len());
        for (i, a) in self.scene.atoms.iter().enumerate() {
            if gone.contains(&i) {
                remap.push(None);
            } else {
                remap.push(Some(new_atoms.len()));
                new_atoms.push(a.clone());
            }
        }
        for a in &mut new_atoms {
            a.multi_center_atoms = a
                .multi_center_atoms
                .iter()
                .filter_map(|&old| remap.get(old).copied().flatten())
                .collect();
        }
        self.scene.atoms = new_atoms;
        self.scene.bonds = self
            .scene
            .bonds
            .iter()
            .filter_map(|b| {
                let na = remap.get(b.a).copied().flatten()?;
                let nb = remap.get(b.b).copied().flatten()?;
                let mut nbond = b.clone();
                nbond.a = na;
                nbond.b = nb;
                Some(nbond)
            })
            .collect();
        self.scene.aromatic_circles = self
            .scene
            .aromatic_circles
            .iter()
            .filter_map(|r| {
                let nr: Vec<usize> = r
                    .iter()
                    .filter_map(|&i| remap.get(i).copied().flatten())
                    .collect();
                (nr.len() == r.len()).then_some(nr)
            })
            .collect();
    }

    fn handle_canvas_keyboard_shortcuts(&mut self, ui: &egui::Ui, canvas_hovered: bool) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }

        // Global Cmd/Ctrl+Z and Cmd/Ctrl+Shift+Z / Cmd+Y Undo/Redo
        let (do_undo, do_redo, do_select_all, do_delete) = ui.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let z = i.key_pressed(egui::Key::Z);
            let y = i.key_pressed(egui::Key::Y);
            let a = i.key_pressed(egui::Key::A);
            let del = i.key_pressed(egui::Key::Backspace) || i.key_pressed(egui::Key::Delete);
            (
                cmd && !i.modifiers.shift && z,
                (cmd && i.modifiers.shift && z) || (cmd && y),
                cmd && a && canvas_hovered,
                del && canvas_hovered,
            )
        });
        if do_undo {
            self.undo();
            return;
        }
        if do_redo {
            self.redo();
            return;
        }
        if do_select_all {
            self.selected_atoms = (0..self.scene.atoms.len()).collect();
            return;
        }
        if do_delete {
            self.delete_hovered_or_selected();
            return;
        }

        let pasted = ui.input(|i| {
            i.events.iter().find_map(|ev| {
                if let egui::Event::Paste(text) = ev {
                    Some(text.clone())
                } else {
                    None
                }
            })
        });
        if let Some(raw) = pasted {
            if !raw.trim().is_empty() {
                let _ = self.paste_structure_auto(&raw);
                return;
            }
        }

        if !canvas_hovered {
            return;
        }

        let atom_targeted = matches!(self.hover_target, Some(HoverTarget::Atom(_)))
            || !self.selected_atoms.is_empty();

        ui.input(|i| {
            if i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt {
                return;
            }
            if i.key_pressed(egui::Key::F1)
                || (i.key_pressed(egui::Key::Slash) && i.modifiers.shift)
                || i.key_pressed(egui::Key::Questionmark)
            {
                self.show_hotkey_legend = !self.show_hotkey_legend;
                return;
            }
            // Tool shortcuts when no atom is hovered, or universal tool keys `V`, `1`, `2`, `3`
            if i.key_pressed(egui::Key::V) {
                self.active_tool = DrawTool::SelectBox;
            } else if i.key_pressed(egui::Key::Num1) {
                if let Some(HoverTarget::Bond(bi)) = self.hover_target {
                    self.push_undo();
                    self.scene.bonds[bi].order = BondOrder::Single;
                    self.scene.bonds[bi].stereo = BondStereo::None;
                    self.schedule_interactive_analytics();
                } else {
                    self.active_tool = DrawTool::Bond {
                        order: BondOrder::Single,
                        stereo: BondStereo::None,
                    };
                }
            } else if i.key_pressed(egui::Key::Num2) {
                if let Some(HoverTarget::Bond(bi)) = self.hover_target {
                    self.push_undo();
                    self.scene.bonds[bi].order = BondOrder::Double;
                    self.scene.bonds[bi].stereo = BondStereo::None;
                    self.schedule_interactive_analytics();
                } else {
                    self.active_tool = DrawTool::Bond {
                        order: BondOrder::Double,
                        stereo: BondStereo::None,
                    };
                }
            } else if i.key_pressed(egui::Key::Num3) {
                if let Some(HoverTarget::Bond(bi)) = self.hover_target {
                    self.push_undo();
                    self.scene.bonds[bi].order = BondOrder::Triple;
                    self.scene.bonds[bi].stereo = BondStereo::None;
                    self.schedule_interactive_analytics();
                } else {
                    self.active_tool = DrawTool::Bond {
                        order: BondOrder::Triple,
                        stereo: BondStereo::None,
                    };
                }
            } else if i.key_pressed(egui::Key::W) {
                if let Some(HoverTarget::Bond(bi)) = self.hover_target {
                    self.push_undo();
                    if self.scene.bonds[bi].stereo == BondStereo::UpWedge {
                        self.scene.bonds[bi].swap_ends();
                    } else {
                        self.scene.bonds[bi].order = BondOrder::Single;
                        self.scene.bonds[bi].stereo = BondStereo::UpWedge;
                    }
                    self.schedule_interactive_analytics();
                } else {
                    self.active_tool = DrawTool::Bond {
                        order: BondOrder::Single,
                        stereo: BondStereo::UpWedge,
                    };
                }
            } else if i.key_pressed(egui::Key::H) && !atom_targeted {
                if let Some(HoverTarget::Bond(bi)) = self.hover_target {
                    self.push_undo();
                    if self.scene.bonds[bi].stereo == BondStereo::DownHash {
                        self.scene.bonds[bi].swap_ends();
                    } else {
                        self.scene.bonds[bi].order = BondOrder::Single;
                        self.scene.bonds[bi].stereo = BondStereo::DownHash;
                    }
                    self.schedule_interactive_analytics();
                } else {
                    self.active_tool = DrawTool::Bond {
                        order: BondOrder::Single,
                        stereo: BondStereo::DownHash,
                    };
                }
            } else if i.key_pressed(egui::Key::Escape) {
                self.swap_source_group = None;
            } else if !atom_targeted && i.key_pressed(egui::Key::L) {
                self.active_tool = DrawTool::Lasso;
            } else if !atom_targeted && i.key_pressed(egui::Key::T) {
                self.active_tool = DrawTool::TextLabel;
            } else if !atom_targeted && i.key_pressed(egui::Key::Num4) {
                self.active_tool = DrawTool::RingStamp {
                    template_id: "cyclobutane".to_string(),
                };
            } else if !atom_targeted && i.key_pressed(egui::Key::Num5) {
                self.active_tool = DrawTool::RingStamp {
                    template_id: "cyclopentane".to_string(),
                };
            } else if !atom_targeted && i.key_pressed(egui::Key::Num6) {
                self.active_tool = DrawTool::RingStamp {
                    template_id: "cyclohexane".to_string(),
                };
            } else if !atom_targeted && i.key_pressed(egui::Key::A) {
                self.active_tool = DrawTool::RingStamp {
                    template_id: "benzene".to_string(),
                };
            } else if !atom_targeted && i.key_pressed(egui::Key::Y) {
                self.active_tool = DrawTool::RingStamp {
                    template_id: "pyridine".to_string(),
                };
            } else if atom_targeted {
                // Single-keystroke heteroatom assignment on hovered / selected atom:
                // `C, N, O, S, P, F, L(Cl), B(Br; Shift+B=B), I, K, H`.
                let shift = i.modifiers.shift
                    || i.events.iter().any(|ev| {
                        matches!(
                            ev,
                            egui::Event::Key {
                                key: egui::Key::B,
                                pressed: true,
                                modifiers,
                                ..
                            } if modifiers.shift
                        )
                    });
                if i.key_pressed(egui::Key::L) {
                    self.apply_atom_element_or_group("Cl", None);
                } else if i.key_pressed(egui::Key::B) {
                    let sym = if shift { "B" } else { "Br" };
                    self.apply_atom_element_or_group(sym, None);
                } else {
                    for (key, sym) in [
                        (egui::Key::C, "C"),
                        (egui::Key::N, "N"),
                        (egui::Key::O, "O"),
                        (egui::Key::S, "S"),
                        (egui::Key::P, "P"),
                        (egui::Key::F, "F"),
                        (egui::Key::I, "I"),
                        (egui::Key::K, "K"),
                        (egui::Key::H, "H"),
                    ] {
                        if i.key_pressed(key) {
                            self.apply_atom_element_or_group(sym, None);
                            break;
                        }
                    }
                }
                if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                    self.adjust_atom_charge(1);
                } else if i.key_pressed(egui::Key::Minus) {
                    self.adjust_atom_charge(-1);
                } else if i.key_pressed(egui::Key::R) {
                    self.toggle_cip_badge();
                }
            }
        });
    }

    // ========================================================================
    // Interactive `egui::Painter` Chemical Canvas + Hit-Testing
    // ========================================================================

    fn draw_interactive_canvas(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let canvas_size = egui::vec2(avail.x.max(220.0), avail.y.max(200.0));
        let (rect, response) = ui.allocate_exact_size(canvas_size, egui::Sense::click_and_drag());
        self.last_canvas_rect = Some(rect);

        let center_scr = rect.center();

        let mol_to_screen = |xm: f64, ym: f64, cam_c: [f64; 2], scale: f32| -> egui::Pos2 {
            egui::pos2(
                center_scr.x + ((xm - cam_c[0]) as f32) * scale,
                center_scr.y - ((ym - cam_c[1]) as f32) * scale,
            )
        };
        let screen_to_mol = |pos: egui::Pos2, cam_c: [f64; 2], scale: f32| -> [f64; 2] {
            [
                cam_c[0] + ((pos.x - center_scr.x) / scale) as f64,
                cam_c[1] - ((pos.y - center_scr.y) / scale) as f64,
            ]
        };

        // Cursor-centered scroll-wheel zoom
        if let Some(hp) = response.hover_pos() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let before_mol = screen_to_mol(hp, self.cam_center_mol, self.pixels_per_bond);
                let factor = (1.0 + scroll * 0.0022).clamp(0.75, 1.35);
                self.pixels_per_bond = (self.pixels_per_bond * factor).clamp(12.0, 110.0);
                let after_mol = screen_to_mol(hp, self.cam_center_mol, self.pixels_per_bond);
                self.cam_center_mol[0] += before_mol[0] - after_mol[0];
                self.cam_center_mol[1] += before_mol[1] - after_mol[1];
            }
        }
        if response.double_clicked() {
            self.fit_camera_to_scene();
        }

        // Hit-test under pointer
        if let Some(hp) = response.hover_pos() {
            let pm = screen_to_mol(hp, self.cam_center_mol, self.pixels_per_bond);
            self.hover_target = self.hit_test_scene(pm);
            if let Some(HoverTarget::Atom(ai)) = self.hover_target {
                self.hovered_atom_idx = Some(ai);
                if let Some(res) = &self.auto_assign_result {
                    if let Some(asgn) = res.assignment_for_atom(ai) {
                        self.hovered_peak_idx = asgn.peak_idx;
                    }
                }
            } else if !self.show_bottom_nmr_panel {
                self.hovered_atom_idx = None;
            }
        } else {
            self.hover_target = None;
            if !self.show_bottom_nmr_panel {
                self.hovered_atom_idx = None;
            }
        }

        // Keyboard shortcuts & atom hotkeys
        self.handle_canvas_keyboard_shortcuts(ui, response.hovered());

        // Track secondary-button drag distance so right-drag pan does not pop open the context menu
        if response.drag_started_by(egui::PointerButton::Secondary) {
            self.secondary_drag_accum = 0.0;
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            self.secondary_drag_accum += response.drag_delta().length();
        }

        // Mouse Pan (Middle-drag, Right-drag, Space + drag, or Pan tool)
        let space_held =
            !ui.ctx().egui_wants_keyboard_input() && ui.input(|i| i.key_down(egui::Key::Space));
        let sec_drag = response.dragged_by(egui::PointerButton::Middle)
            || response.dragged_by(egui::PointerButton::Secondary)
            || ((space_held || self.active_tool == DrawTool::Pan)
                && response.dragged_by(egui::PointerButton::Primary));

        if sec_drag {
            let delta = response.drag_delta();
            self.cam_center_mol[0] -= (delta.x / self.pixels_per_bond) as f64;
            self.cam_center_mol[1] += (delta.y / self.pixels_per_bond) as f64;
        } else {
            self.handle_primary_pointer(&response, &screen_to_mol);
        }

        // Right-click canvas context menu (`UI-C9`)
        response.context_menu(|ui| {
            if self.secondary_drag_accum >= 5.0 {
                ui.close();
                return;
            }
            if ui
                .button(egui::RichText::new("Select Tool (V)").size(12.5))
                .clicked()
            {
                self.active_tool = DrawTool::SelectBox;
                ui.close();
            }
            if ui
                .button(egui::RichText::new("Clean 2D Coordinates").size(12.5))
                .clicked()
            {
                self.clean_2d_structure();
                ui.close();
            }
            if ui
                .button(egui::RichText::new("Fit to Screen").size(12.5))
                .clicked()
            {
                self.fit_camera_to_scene();
                ui.close();
            }
            if self.total_molecules > 1
                && ui
                    .button(egui::RichText::new("Switch Active Molecule").size(12.5))
                    .clicked()
            {
                self.active_molecule_index =
                    (self.active_molecule_index + 1) % self.total_molecules;
                self.selected_atoms.clear();
                self.recompute_live_analytics();
                ui.close();
            }
            ui.separator();
            if ui
                .button(egui::RichText::new("Delete Selected").size(12.5))
                .clicked()
            {
                self.delete_hovered_or_selected();
                ui.close();
            }
            if ui
                .button(egui::RichText::new("Clear Canvas").size(12.5))
                .clicked()
            {
                self.set_scene(RenderScene::new());
                self.status_msg = "Cleared canvas".to_string();
                ui.close();
            }
        });

        // --- Render Publication Scene onto `egui::Painter` ---
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(252, 253, 255));

        // Optional crisp 1-bond coordinate grid
        if self.show_grid && self.pixels_per_bond >= 18.0 {
            let top_left_m = screen_to_mol(rect.min, self.cam_center_mol, self.pixels_per_bond);
            let bot_right_m = screen_to_mol(rect.max, self.cam_center_mol, self.pixels_per_bond);
            let gx0 = top_left_m[0].floor() as i32;
            let gx1 = bot_right_m[0].ceil() as i32;
            let gy0 = bot_right_m[1].floor() as i32;
            let gy1 = top_left_m[1].ceil() as i32;
            let grid_stroke = egui::Stroke::new(0.6, egui::Color32::from_rgb(236, 240, 246));
            for gx in gx0..=gx1 {
                let p_top = mol_to_screen(
                    gx as f64,
                    gy1 as f64,
                    self.cam_center_mol,
                    self.pixels_per_bond,
                );
                let p_bot = mol_to_screen(
                    gx as f64,
                    gy0 as f64,
                    self.cam_center_mol,
                    self.pixels_per_bond,
                );
                painter.line_segment(
                    [
                        egui::pos2(p_top.x, rect.top()),
                        egui::pos2(p_bot.x, rect.bottom()),
                    ],
                    grid_stroke,
                );
            }
            for gy in gy0..=gy1 {
                let p_l = mol_to_screen(
                    gx0 as f64,
                    gy as f64,
                    self.cam_center_mol,
                    self.pixels_per_bond,
                );
                painter.line_segment(
                    [
                        egui::pos2(rect.left(), p_l.y),
                        egui::pos2(rect.right(), p_l.y),
                    ],
                    grid_stroke,
                );
            }
        }

        // Highlight NMR-cross-referenced atoms & selected/hovered targets
        let cur_cam = self.cam_center_mol;
        let cur_ppb = self.pixels_per_bond;
        for &ai in &self.highlighted_nmr_atoms {
            if let Some(a) = self.scene.atoms.get(ai) {
                let sp = mol_to_screen(a.x, a.y, cur_cam, cur_ppb);
                painter.circle_filled(
                    sp,
                    0.38 * cur_ppb,
                    egui::Color32::from_rgba_unmultiplied(250, 204, 21, 130),
                );
                painter.circle_stroke(
                    sp,
                    0.38 * cur_ppb,
                    egui::Stroke::new(1.5, egui::Color32::from_rgb(217, 119, 6)),
                );
            }
        }
        if let Some(hai) = self.hovered_atom_idx {
            if !self.highlighted_nmr_atoms.contains(&hai) {
                if let Some(a) = self.scene.atoms.get(hai) {
                    let sp = mol_to_screen(a.x, a.y, cur_cam, cur_ppb);
                    painter.circle_filled(
                        sp,
                        0.36 * cur_ppb,
                        egui::Color32::from_rgba_unmultiplied(251, 146, 60, 80),
                    );
                }
            }
        }
        for &ai in &self.selected_atoms {
            if let Some(a) = self.scene.atoms.get(ai) {
                let sp = mol_to_screen(a.x, a.y, cur_cam, cur_ppb);
                painter.circle_filled(
                    sp,
                    0.34 * cur_ppb,
                    egui::Color32::from_rgba_unmultiplied(59, 130, 246, 75),
                );
                painter.circle_stroke(
                    sp,
                    0.34 * cur_ppb,
                    egui::Stroke::new(1.5, egui::Color32::from_rgb(37, 99, 235)),
                );
            }
        }
        if let Some(ht) = self.hover_target {
            match ht {
                HoverTarget::Atom(ai) if ai < self.scene.atoms.len() => {
                    let a = &self.scene.atoms[ai];
                    let sp = mol_to_screen(a.x, a.y, cur_cam, cur_ppb);
                    painter.circle_stroke(
                        sp,
                        0.32 * cur_ppb,
                        egui::Stroke::new(1.8, egui::Color32::from_rgb(16, 185, 129)),
                    );
                }
                HoverTarget::Bond(bi) if bi < self.scene.bonds.len() => {
                    let b = &self.scene.bonds[bi];
                    if b.a < self.scene.atoms.len() && b.b < self.scene.atoms.len() {
                        let p1 = mol_to_screen(
                            self.scene.atoms[b.a].x,
                            self.scene.atoms[b.a].y,
                            cur_cam,
                            cur_ppb,
                        );
                        let p2 = mol_to_screen(
                            self.scene.atoms[b.b].x,
                            self.scene.atoms[b.b].y,
                            cur_cam,
                            cur_ppb,
                        );
                        painter.line_segment(
                            [p1, p2],
                            egui::Stroke::new(
                                0.28 * cur_ppb,
                                egui::Color32::from_rgba_unmultiplied(16, 185, 129, 65),
                            ),
                        );
                    }
                }
                _ => {}
            }
        }

        // Paint exact `compile_scene_primitives` vector geometry!
        let compiled = compile_scene_primitives(&self.scene, &self.style);
        let pt_to_scr = |pt: [f64; 2]| -> egui::Pos2 {
            let raw_x_pt = pt[0] - compiled.shift_x_pt;
            let raw_y_pt = pt[1] - compiled.shift_y_pt;
            let xm = raw_x_pt / self.style.bond_length_pt;
            let ym = -raw_y_pt / self.style.bond_length_pt;
            mol_to_screen(xm, ym, cur_cam, cur_ppb)
        };
        let pt_scale = cur_ppb / (self.style.bond_length_pt as f32);

        for pr in &compiled.primitives {
            paint_vector_primitive(&painter, pr, &pt_to_scr, pt_scale);
        }

        // Paint live interactive rubber-band drag preview
        self.paint_drag_preview(&painter, &mol_to_screen);

        // Subtle HUD status pill in bottom-left of canvas
        painter.rect_stroke(
            rect,
            3.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(203, 213, 225)),
            egui::StrokeKind::Inside,
        );
        let hud_line = if let Some(hai) = self.hovered_atom_idx {
            if let Some(asgn) = self
                .auto_assign_result
                .as_ref()
                .and_then(|r| r.assignment_for_atom(hai))
            {
                if let Some(exp_ppm) = asgn.experimental_ppm {
                    format!(
                        "{} | {} -> Exp {:.2} ppm (Pred {:.2}, Conf {:.0}%)",
                        self.status_msg,
                        asgn.label,
                        exp_ppm,
                        asgn.predicted_ppm,
                        asgn.confidence * 100.0
                    )
                } else {
                    self.status_msg.clone()
                }
            } else {
                self.status_msg.clone()
            }
        } else {
            self.status_msg.clone()
        };
        painter.text(
            egui::pos2(rect.left() + 8.0, rect.bottom() - 6.0),
            egui::Align2::LEFT_BOTTOM,
            &hud_line,
            egui::FontId::proportional(11.5),
            egui::Color32::from_rgb(51, 65, 85),
        );
    }

    fn hit_test_scene(&self, pm: [f64; 2]) -> Option<HoverTarget> {
        // 1. Atoms (within 0.30 bond lengths)
        let mut best_atom: Option<(usize, f64)> = None;
        for (i, a) in self.scene.atoms.iter().enumerate() {
            if a.is_multi_center() {
                continue;
            }
            let d = (a.x - pm[0]).hypot(a.y - pm[1]);
            if d < 0.30 && best_atom.is_none_or(|(_, bd)| d < bd) {
                best_atom = Some((i, d));
            }
        }
        if let Some((i, _)) = best_atom {
            return Some(HoverTarget::Atom(i));
        }

        // 2. Bonds (distance to segment < 0.20 bond lengths)
        let mut best_bond: Option<(usize, f64)> = None;
        for (bi, b) in self.scene.bonds.iter().enumerate() {
            if b.a >= self.scene.atoms.len() || b.b >= self.scene.atoms.len() {
                continue;
            }
            let ax = self.scene.atoms[b.a].x;
            let ay = self.scene.atoms[b.a].y;
            let abx = self.scene.atoms[b.b].x - ax;
            let aby = self.scene.atoms[b.b].y - ay;
            let ab2 = (abx * abx + aby * aby).max(1e-9);
            let t = (((pm[0] - ax) * abx + (pm[1] - ay) * aby) / ab2).clamp(0.0, 1.0);
            let d = (pm[0] - (ax + t * abx)).hypot(pm[1] - (ay + t * aby));
            if d < 0.20 && best_bond.is_none_or(|(_, bd)| d < bd) {
                best_bond = Some((bi, d));
            }
        }
        if let Some((bi, _)) = best_bond {
            return Some(HoverTarget::Bond(bi));
        }

        // 3. Reaction arrows, curved arrows, orbitals, brackets, TLC, embedded 1D spectra, texts
        for (i, arr) in self.scene.reaction_arrows.iter().enumerate() {
            let abx = arr.to[0] - arr.from[0];
            let aby = arr.to[1] - arr.from[1];
            let ab2 = (abx * abx + aby * aby).max(1e-9);
            let t =
                (((pm[0] - arr.from[0]) * abx + (pm[1] - arr.from[1]) * aby) / ab2).clamp(0.0, 1.0);
            if (pm[0] - (arr.from[0] + t * abx)).hypot(pm[1] - (arr.from[1] + t * aby)) < 0.25 {
                return Some(HoverTarget::ReactionArrow(i));
            }
        }
        for (i, ca) in self.scene.curved_arrows.iter().enumerate() {
            let mid = [
                0.5 * (ca.ctrl1[0] + ca.ctrl2[0]),
                0.5 * (ca.ctrl1[1] + ca.ctrl2[1]),
            ];
            if (pm[0] - mid[0]).hypot(pm[1] - mid[1]) < 0.45 {
                return Some(HoverTarget::CurvedArrow(i));
            }
        }
        for (i, orb) in self.scene.orbitals.iter().enumerate() {
            if (pm[0] - orb.center[0]).hypot(pm[1] - orb.center[1]) < orb.size_mol * 0.85 {
                return Some(HoverTarget::Orbital(i));
            }
        }
        for (i, tlc) in self.scene.tlc_plates.iter().enumerate() {
            if pm[0] >= tlc.origin[0]
                && pm[0] <= tlc.origin[0] + tlc.width_mol
                && pm[1] >= tlc.origin[1]
                && pm[1] <= tlc.origin[1] + tlc.height_mol
            {
                return Some(HoverTarget::TlcPlate(i));
            }
        }
        for (i, sp) in self.scene.spectra_1d.iter().enumerate() {
            if pm[0] >= sp.origin[0]
                && pm[0] <= sp.origin[0] + sp.width_mol
                && pm[1] >= sp.origin[1]
                && pm[1] <= sp.origin[1] + sp.height_mol
            {
                return Some(HoverTarget::Spectrum1D(i));
            }
        }
        for (i, txt) in self.scene.texts.iter().enumerate() {
            if (pm[0] - txt.pos[0]).abs() < 1.2 && (pm[1] - txt.pos[1]).abs() < 0.45 {
                return Some(HoverTarget::Text(i));
            }
        }
        None
    }

    fn handle_primary_pointer(
        &mut self,
        response: &egui::Response,
        screen_to_mol: &dyn Fn(egui::Pos2, [f64; 2], f32) -> [f64; 2],
    ) {
        let cur_cam = self.cam_center_mol;
        let cur_ppb = self.pixels_per_bond;

        // 1. Single Click actions (sprouting, bond order cycling, ring stamping/fusion, erasing)
        if response.clicked() {
            let Some(pos) = response.interact_pointer_pos() else {
                return;
            };
            let pm = screen_to_mol(pos, cur_cam, cur_ppb);
            let hit = self.hit_test_scene(pm);

            match self.active_tool.clone() {
                DrawTool::SelectBox | DrawTool::Lasso => {
                    if let Some(HoverTarget::Atom(ai)) = hit {
                        self.selected_atoms.clear();
                        self.selected_atoms.insert(ai);
                    } else if let Some(HoverTarget::Bond(bi)) = hit {
                        self.selected_atoms.clear();
                        self.selected_atoms.insert(self.scene.bonds[bi].a);
                        self.selected_atoms.insert(self.scene.bonds[bi].b);
                    } else {
                        self.selected_atoms.clear();
                    }
                    self.recompute_live_analytics();
                }
                DrawTool::Eraser => {
                    self.hover_target = hit;
                    self.delete_hovered_or_selected();
                }
                DrawTool::Bond { order, stereo } => {
                    self.push_undo();
                    match hit {
                        Some(HoverTarget::Atom(ai)) => {
                            // Sprout new bond along `next_sprout_direction` (chair axial/equatorial aware!)
                            let dir = self.next_sprout_direction(ai);
                            let q = [
                                self.scene.atoms[ai].x + dir[0],
                                self.scene.atoms[ai].y + dir[1],
                            ];
                            let new_b = self.find_or_add_carbon(q);
                            let mut sb = SceneBond::new(ai, new_b, order);
                            sb.stereo = stereo;
                            self.scene.add_bond(sb);
                        }
                        Some(HoverTarget::Bond(bi)) => {
                            // Click existing bond: cycle single->double->triple or flip/set wedge/hash
                            let b = &mut self.scene.bonds[bi];
                            if stereo != BondStereo::None {
                                if b.stereo == stereo {
                                    b.swap_ends();
                                } else {
                                    b.order = BondOrder::Single;
                                    b.stereo = stereo;
                                }
                            } else if order == BondOrder::Single && b.stereo == BondStereo::None {
                                b.order = match b.order {
                                    BondOrder::Single => BondOrder::Double,
                                    BondOrder::Double => BondOrder::Triple,
                                    _ => BondOrder::Single,
                                };
                            } else {
                                b.order = order;
                                b.stereo = stereo;
                            }
                        }
                        _ => {
                            let a0 = self.scene.add_atom(SceneAtom::carbon(pm[0], pm[1]));
                            let ang = 30.0_f64.to_radians();
                            let a1 = self
                                .scene
                                .add_atom(SceneAtom::carbon(pm[0] + ang.cos(), pm[1] + ang.sin()));
                            let mut sb = SceneBond::new(a0, a1, order);
                            sb.stereo = stereo;
                            self.scene.add_bond(sb);
                        }
                    }
                    self.schedule_interactive_analytics();
                }
                DrawTool::Chain => {
                    self.push_undo();
                    let start = if let Some(HoverTarget::Atom(ai)) = hit {
                        [self.scene.atoms[ai].x, self.scene.atoms[ai].y]
                    } else {
                        pm
                    };
                    let pts = self.compute_chain_points(start, [start[0] + 3.5, start[1]]);
                    let mut prev = self.find_or_add_carbon(start);
                    for p in pts {
                        let nxt = self.find_or_add_carbon(p);
                        self.add_bond_if_missing(prev, nxt, BondOrder::Single, BondStereo::None);
                        prev = nxt;
                    }
                    self.recompute_live_analytics();
                }
                DrawTool::RingStamp { template_id } => {
                    self.stamp_or_fuse_template(&template_id, pm, hit);
                }
                DrawTool::Orbital { orbital_type } => {
                    self.push_undo();
                    let c = if let Some(HoverTarget::Atom(ai)) = hit {
                        [self.scene.atoms[ai].x, self.scene.atoms[ai].y]
                    } else {
                        pm
                    };
                    self.scene.orbitals.push(SceneOrbital {
                        center: c,
                        size_mol: 1.05,
                        angle_deg: 90.0,
                        orbital_type,
                        shading: OrbitalShading::ShadedAndOpen,
                        color: None,
                    });
                }
                DrawTool::TlcPlate => {
                    if let Some(tpl) = self.library.get("tlc_plate").cloned() {
                        self.push_undo();
                        self.scene.merge_at(&tpl.scene, pm[0], pm[1]);
                    }
                }
                DrawTool::TextLabel => {
                    self.push_undo();
                    if let Some(HoverTarget::Atom(ai)) = hit {
                        self.scene.atoms[ai].text = Some(self.active_text_caption.clone());
                    } else {
                        self.scene.texts.push(SceneText {
                            pos: pm,
                            text: self.active_text_caption.clone(),
                            font_size_pt: None,
                            bold: false,
                            italic: false,
                            centered: false,
                            color: None,
                        });
                    }
                    self.recompute_live_analytics();
                }
                _ => {}
            }
            return;
        }

        // 2. Drag Start / Drag Update / Drag Release
        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                let start_pos = response
                    .ctx
                    .input(|i| i.pointer.press_origin())
                    .unwrap_or(pos);
                let pm = screen_to_mol(start_pos, cur_cam, cur_ppb);
                let cur_pm = screen_to_mol(pos, cur_cam, cur_ppb);
                let hit = self.hit_test_scene(pm);
                self.active_drag = match &self.active_tool {
                    DrawTool::SelectBox => {
                        if let Some(HoverTarget::Atom(ai)) = hit {
                            if !self.selected_atoms.contains(&ai) {
                                self.selected_atoms.clear();
                                self.selected_atoms.insert(ai);
                            }
                            Some(ActiveDrag::MoveSelection {
                                last_mol: cur_pm,
                                pushed_undo: false,
                            })
                        } else {
                            Some(ActiveDrag::BoxSelect {
                                start_mol: pm,
                                cur_mol: cur_pm,
                            })
                        }
                    }
                    DrawTool::Lasso => Some(ActiveDrag::LassoSelect {
                        points_mol: vec![pm],
                    }),
                    DrawTool::Bond { order, stereo } => {
                        let (from_atom, start_mol) = if let Some(HoverTarget::Atom(ai)) = hit {
                            (Some(ai), [self.scene.atoms[ai].x, self.scene.atoms[ai].y])
                        } else {
                            (None, pm)
                        };
                        Some(ActiveDrag::DrawBond {
                            from_atom,
                            start_mol,
                            cur_mol: cur_pm,
                            order: *order,
                            stereo: *stereo,
                        })
                    }
                    DrawTool::Chain => {
                        let (from_atom, start_mol) = if let Some(HoverTarget::Atom(ai)) = hit {
                            (Some(ai), [self.scene.atoms[ai].x, self.scene.atoms[ai].y])
                        } else {
                            (None, pm)
                        };
                        Some(ActiveDrag::DrawChain {
                            from_atom,
                            start_mol,
                            cur_mol: pm,
                        })
                    }
                    DrawTool::ReactionArrow { kind } => Some(ActiveDrag::DrawReactionArrow {
                        start_mol: pm,
                        cur_mol: pm,
                        kind: *kind,
                    }),
                    DrawTool::CurvedArrow { kind } => Some(ActiveDrag::DrawCurvedArrow {
                        start_mol: pm,
                        cur_mol: pm,
                        kind: *kind,
                        bow_sgn: 1.0,
                    }),
                    DrawTool::Bracket { style } => Some(ActiveDrag::DrawBracket {
                        start_mol: pm,
                        cur_mol: pm,
                        style: *style,
                    }),
                    _ => None,
                };
            }
        }

        if response.dragged_by(egui::PointerButton::Primary) {
            if let Some(pos) = response.interact_pointer_pos() {
                let pm = screen_to_mol(pos, cur_cam, cur_ppb);
                if let Some(drag) = &mut self.active_drag {
                    match drag {
                        ActiveDrag::BoxSelect { cur_mol, .. }
                        | ActiveDrag::DrawBond { cur_mol, .. }
                        | ActiveDrag::DrawChain { cur_mol, .. }
                        | ActiveDrag::DrawReactionArrow { cur_mol, .. }
                        | ActiveDrag::DrawCurvedArrow { cur_mol, .. }
                        | ActiveDrag::DrawBracket { cur_mol, .. } => {
                            *cur_mol = pm;
                        }
                        ActiveDrag::LassoSelect { points_mol } => {
                            if points_mol
                                .last()
                                .is_none_or(|l| (l[0] - pm[0]).hypot(l[1] - pm[1]) > 0.08)
                            {
                                points_mol.push(pm);
                            }
                        }
                        ActiveDrag::MoveSelection {
                            last_mol,
                            pushed_undo,
                        } => {
                            let dx = pm[0] - last_mol[0];
                            let dy = pm[1] - last_mol[1];
                            *last_mol = pm;
                            let need_undo = !*pushed_undo;
                            *pushed_undo = true;
                            if need_undo {
                                // Push snapshot before first move delta
                                if self.undo_stack.len() >= 128 {
                                    self.undo_stack.remove(0);
                                }
                                self.undo_stack.push(self.scene.clone());
                                self.redo_stack.clear();
                            }
                            for &ai in &self.selected_atoms {
                                if let Some(a) = self.scene.atoms.get_mut(ai) {
                                    a.x += dx;
                                    a.y += dy;
                                }
                            }
                        }
                    }
                }
            }
        }

        if response.drag_stopped() {
            if let Some(drag) = self.active_drag.take() {
                self.finish_drag_gesture(drag);
            }
        }
    }

    fn finish_drag_gesture(&mut self, drag: ActiveDrag) {
        match drag {
            ActiveDrag::BoxSelect { start_mol, cur_mol } => {
                let x0 = start_mol[0].min(cur_mol[0]);
                let x1 = start_mol[0].max(cur_mol[0]);
                let y0 = start_mol[1].min(cur_mol[1]);
                let y1 = start_mol[1].max(cur_mol[1]);
                self.selected_atoms = self
                    .scene
                    .atoms
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| {
                        !a.is_multi_center() && a.x >= x0 && a.x <= x1 && a.y >= y0 && a.y <= y1
                    })
                    .map(|(i, _)| i)
                    .collect();
                self.recompute_live_analytics();
            }
            ActiveDrag::LassoSelect { points_mol } => {
                if points_mol.len() >= 3 {
                    self.selected_atoms = self
                        .scene
                        .atoms
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| {
                            !a.is_multi_center() && point_in_polygon([a.x, a.y], &points_mol)
                        })
                        .map(|(i, _)| i)
                        .collect();
                    self.recompute_live_analytics();
                }
            }
            ActiveDrag::MoveSelection { pushed_undo, .. } => {
                if pushed_undo {
                    self.recompute_live_analytics();
                }
            }
            ActiveDrag::DrawBond {
                from_atom,
                start_mol,
                cur_mol,
                order,
                stereo,
            } => {
                if (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]) > 0.18 {
                    self.push_undo();
                    let (snapped_end, target_atom) =
                        self.snap_bond_endpoint(start_mol, cur_mol, from_atom);
                    let u = from_atom.unwrap_or_else(|| self.find_or_add_carbon(start_mol));
                    let v = target_atom.unwrap_or_else(|| self.find_or_add_carbon(snapped_end));
                    if u != v {
                        self.add_bond_if_missing(u, v, order, stereo);
                    }
                    self.schedule_interactive_analytics();
                }
            }
            ActiveDrag::DrawChain {
                from_atom,
                start_mol,
                cur_mol,
            } => {
                if (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]) > 0.25 {
                    self.push_undo();
                    let pts = self.compute_chain_points(start_mol, cur_mol);
                    let mut prev = from_atom.unwrap_or_else(|| self.find_or_add_carbon(start_mol));
                    for p in pts {
                        let nxt = self.find_or_add_carbon(p);
                        self.add_bond_if_missing(prev, nxt, BondOrder::Single, BondStereo::None);
                        prev = nxt;
                    }
                    self.recompute_live_analytics();
                }
            }
            ActiveDrag::DrawReactionArrow {
                start_mol,
                cur_mol,
                kind,
            } => {
                if (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]) > 0.35 {
                    self.push_undo();
                    let end = if self.snap_angles {
                        let dx = cur_mol[0] - start_mol[0];
                        let dy = cur_mol[1] - start_mol[1];
                        let len = dx.hypot(dy);
                        let step = 15.0_f64.to_radians();
                        let ang = (dy.atan2(dx) / step).round() * step;
                        [
                            start_mol[0] + len * ang.cos(),
                            start_mol[1] + len * ang.sin(),
                        ]
                    } else {
                        cur_mol
                    };
                    self.scene.reaction_arrows.push(SceneReactionArrow {
                        from: start_mol,
                        to: end,
                        kind,
                        above_text: (!self.arrow_above_input.trim().is_empty())
                            .then(|| self.arrow_above_input.trim().to_string()),
                        below_text: (!self.arrow_below_input.trim().is_empty())
                            .then(|| self.arrow_below_input.trim().to_string()),
                        color: None,
                    });
                    self.recompute_live_analytics();
                }
            }
            ActiveDrag::DrawCurvedArrow {
                start_mol,
                cur_mol,
                kind,
                bow_sgn,
            } => {
                let d = (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]);
                if d > 0.25 {
                    self.push_undo();
                    self.scene.curved_arrows.push(SceneCurvedArrow::from_chord(
                        start_mol,
                        cur_mol,
                        bow_sgn * (0.42 * d).clamp(0.35, 1.4),
                        kind,
                    ));
                }
            }
            ActiveDrag::DrawBracket {
                start_mol,
                cur_mol,
                style,
            } => {
                if (cur_mol[0] - start_mol[0]).abs() > 0.3
                    && (cur_mol[1] - start_mol[1]).abs() > 0.3
                {
                    self.push_undo();
                    self.scene.brackets.push(SceneBracket {
                        min: [start_mol[0].min(cur_mol[0]), start_mol[1].min(cur_mol[1])],
                        max: [start_mol[0].max(cur_mol[0]), start_mol[1].max(cur_mol[1])],
                        style,
                        subscript: (!self.bracket_sub_input.trim().is_empty())
                            .then(|| self.bracket_sub_input.trim().to_string()),
                        superscript: None,
                        color: None,
                    });
                }
            }
        }
    }

    fn paint_drag_preview(
        &self,
        painter: &egui::Painter,
        mol_to_screen: &dyn Fn(f64, f64, [f64; 2], f32) -> egui::Pos2,
    ) {
        let Some(drag) = &self.active_drag else {
            return;
        };
        let cam = self.cam_center_mol;
        let ppb = self.pixels_per_bond;
        let preview_stroke = egui::Stroke::new(1.6, egui::Color32::from_rgb(37, 99, 235));

        match drag {
            ActiveDrag::BoxSelect { start_mol, cur_mol }
            | ActiveDrag::DrawBracket {
                start_mol, cur_mol, ..
            } => {
                let p1 = mol_to_screen(start_mol[0], start_mol[1], cam, ppb);
                let p2 = mol_to_screen(cur_mol[0], cur_mol[1], cam, ppb);
                let r = egui::Rect::from_two_pos(p1, p2);
                painter.rect_filled(
                    r,
                    2.0,
                    egui::Color32::from_rgba_unmultiplied(59, 130, 246, 28),
                );
                painter.rect_stroke(r, 2.0, preview_stroke, egui::StrokeKind::Inside);
            }
            ActiveDrag::LassoSelect { points_mol } => {
                let pts: Vec<egui::Pos2> = points_mol
                    .iter()
                    .map(|p| mol_to_screen(p[0], p[1], cam, ppb))
                    .collect();
                if pts.len() >= 2 {
                    painter.add(egui::Shape::line(pts, preview_stroke));
                }
            }
            ActiveDrag::DrawBond {
                from_atom,
                start_mol,
                cur_mol,
                order,
                stereo,
            } => {
                let (snapped_end, target_atom) =
                    self.snap_bond_endpoint(*start_mol, *cur_mol, *from_atom);
                let p1 = mol_to_screen(start_mol[0], start_mol[1], cam, ppb);
                let p2 = mol_to_screen(snapped_end[0], snapped_end[1], cam, ppb);
                let d = p2 - p1;
                let len = d.length().max(1.0);
                let perp = egui::vec2(-d.y / len, d.x / len);
                match stereo {
                    BondStereo::UpWedge => {
                        let hw = 4.2;
                        painter.add(egui::Shape::convex_polygon(
                            vec![p1, p2 + perp * hw, p2 - perp * hw],
                            egui::Color32::from_rgba_unmultiplied(37, 99, 235, 160),
                            preview_stroke,
                        ));
                    }
                    BondStereo::DownHash => {
                        for k in 1..=6 {
                            let t = k as f32 / 6.0;
                            let c = p1 + d * t;
                            let w = 4.5 * t;
                            painter.line_segment([c - perp * w, c + perp * w], preview_stroke);
                        }
                    }
                    _ => match order {
                        BondOrder::Double => {
                            let off = perp * 2.6;
                            painter.line_segment([p1 + off, p2 + off], preview_stroke);
                            painter.line_segment([p1 - off, p2 - off], preview_stroke);
                        }
                        BondOrder::Triple => {
                            let off = perp * 3.4;
                            painter.line_segment([p1, p2], preview_stroke);
                            painter.line_segment([p1 + off, p2 + off], preview_stroke);
                            painter.line_segment([p1 - off, p2 - off], preview_stroke);
                        }
                        _ => {
                            painter.line_segment([p1, p2], preview_stroke);
                        }
                    },
                }
                if target_atom.is_some() {
                    painter.circle_stroke(
                        p2,
                        8.0,
                        egui::Stroke::new(1.5, egui::Color32::from_rgb(16, 185, 129)),
                    );
                }
            }
            ActiveDrag::DrawChain {
                start_mol, cur_mol, ..
            } => {
                let pts = self.compute_chain_points(*start_mol, *cur_mol);
                let mut scr_pts = Vec::with_capacity(pts.len() + 1);
                scr_pts.push(mol_to_screen(start_mol[0], start_mol[1], cam, ppb));
                for p in &pts {
                    scr_pts.push(mol_to_screen(p[0], p[1], cam, ppb));
                }
                painter.add(egui::Shape::line(scr_pts.clone(), preview_stroke));
                if let Some(&last_pos) = scr_pts.last() {
                    painter.text(
                        egui::pos2(last_pos.x + 8.0, last_pos.y - 8.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!("C{}", pts.len() + 1),
                        egui::FontId::monospace(11.5),
                        egui::Color32::from_rgb(37, 99, 235),
                    );
                }
            }
            ActiveDrag::DrawReactionArrow {
                start_mol, cur_mol, ..
            }
            | ActiveDrag::DrawCurvedArrow {
                start_mol, cur_mol, ..
            } => {
                let p1 = mol_to_screen(start_mol[0], start_mol[1], cam, ppb);
                let p2 = mol_to_screen(cur_mol[0], cur_mol[1], cam, ppb);
                painter.line_segment([p1, p2], preview_stroke);
            }
            _ => {}
        }
    }

    fn find_or_add_carbon(&mut self, pos_mol: [f64; 2]) -> usize {
        if let Some(i) = (0..self.scene.atoms.len()).find(|&i| {
            !self.scene.atoms[i].is_multi_center()
                && (self.scene.atoms[i].x - pos_mol[0]).hypot(self.scene.atoms[i].y - pos_mol[1])
                    < 0.20
        }) {
            return i;
        }
        self.scene
            .add_atom(SceneAtom::carbon(pos_mol[0], pos_mol[1]))
    }

    fn add_bond_if_missing(&mut self, a: usize, b: usize, order: BondOrder, stereo: BondStereo) {
        if let Some(existing) = self
            .scene
            .bonds
            .iter_mut()
            .find(|eb| (eb.a == a && eb.b == b) || (eb.a == b && eb.b == a))
        {
            existing.order = match existing.order {
                BondOrder::Single if order == BondOrder::Single && stereo == BondStereo::None => {
                    BondOrder::Double
                }
                BondOrder::Double if order == BondOrder::Single && stereo == BondStereo::None => {
                    BondOrder::Triple
                }
                BondOrder::Triple if order == BondOrder::Single && stereo == BondStereo::None => {
                    BondOrder::Single
                }
                _ => order,
            };
            existing.stereo = stereo;
            return;
        }
        let mut sb = SceneBond::new(a, b, order);
        sb.stereo = stereo;
        self.scene.add_bond(sb);
    }

    fn stamp_or_fuse_template(
        &mut self,
        template_id: &str,
        pm: [f64; 2],
        hit: Option<HoverTarget>,
    ) {
        // Check if it's a pure polygon ring (`3..=8` or `benzene`) clicked on an existing bond -> RING FUSION!
        let ring_fusion_spec: Option<(usize, bool)> = match template_id {
            "benzene" => Some((6, true)),
            "cyclopropane" => Some((3, false)),
            "cyclobutane" => Some((4, false)),
            "cyclopentane" => Some((5, false)),
            "cyclohexane" => Some((6, false)),
            "cycloheptane" => Some((7, false)),
            "cyclooctane" => Some((8, false)),
            _ => None,
        };

        if let (Some((m, arom)), Some(HoverTarget::Bond(bi))) = (ring_fusion_spec, hit) {
            self.push_undo();
            fuse_polygon_on_bond(&mut self.scene, bi, m, arom);
            self.schedule_interactive_analytics();
            self.status_msg = format!("Fused {m}-membered ring onto bond #{bi}");
            return;
        }

        let Some(tpl) = self.library.get(template_id).cloned() else {
            self.status_msg = format!("Template `{template_id}` not found");
            return;
        };

        self.push_undo();
        if let Some(HoverTarget::Atom(ai)) = hit {
            if !tpl.scene.atoms.is_empty() {
                // Sprout bond from `ai` and attach vertex 0 of template!
                let dir = self.next_sprout_direction(ai);
                let attach_pos = [
                    self.scene.atoms[ai].x + dir[0],
                    self.scene.atoms[ai].y + dir[1],
                ];
                let shift_x = attach_pos[0] - tpl.scene.atoms[0].x;
                let shift_y = attach_pos[1] - tpl.scene.atoms[0].y;
                let base = self.scene.merge_at(&tpl.scene, shift_x, shift_y);
                self.scene.add_bond(SceneBond::single(ai, base));
                self.schedule_interactive_analytics();
                self.status_msg = format!("Sprouted {} from atom #{}", tpl.name, ai);
                return;
            }
        }

        let [cx, cy] = tpl.scene.atom_centroid();
        self.scene.merge_at(&tpl.scene, pm[0] - cx, pm[1] - cy);
        self.schedule_interactive_analytics();
        self.status_msg = format!("Stamped {}", tpl.name);
    }

    // ========================================================================
    // Right Drawer: Live Properties & Reaction Stoichiometry
    // ========================================================================

    fn draw_properties_and_stoichiometry_drawer(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("octet_right_props_scroll")
            .show(ui, |ui| {
                ui.heading(
                    egui::RichText::new("Chemical Properties")
                        .size(15.0)
                        .strong(),
                );
                let active_hdr = if self.total_molecules == 0 {
                    "No active molecule".to_string()
                } else {
                    format!(
                        "Active: {}",
                        self.molecule_display_label(
                            self.active_molecule_index
                                .min(self.total_molecules.saturating_sub(1))
                        )
                    )
                };
                ui.label(egui::RichText::new(active_hdr).size(11.5).strong());
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    egui::Grid::new("octet_mol_props_grid")
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("Formula:").size(12.0));
                            ui.label(
                                egui::RichText::new(&self.cached_props.formula_hill)
                                    .size(12.0)
                                    .monospace(),
                            );
                            ui.end_row();

                            ui.label(egui::RichText::new("Mol. Weight:").size(12.0));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.2} g/mol",
                                    self.cached_props.molecular_weight
                                ))
                                .size(12.0)
                                .monospace(),
                            );
                            ui.end_row();

                            ui.label(egui::RichText::new("Exact Mass:").size(12.0));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.4} Da",
                                    self.cached_props.exact_mass
                                ))
                                .size(12.0)
                                .monospace(),
                            );
                            ui.end_row();

                            ui.label(egui::RichText::new("Heavy / Rings:").size(12.0));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} / {}",
                                    self.cached_props.heavy_atoms, self.cached_props.rings
                                ))
                                .size(12.0)
                                .monospace(),
                            );
                            ui.end_row();

                            ui.label(egui::RichText::new("HBD / HBA:").size(12.0));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} / {}",
                                    self.cached_props.h_bond_donors,
                                    self.cached_props.h_bond_acceptors
                                ))
                                .size(12.0)
                                .monospace(),
                            );
                            ui.end_row();
                        });
                    if !self.cached_props.elemental_analysis.is_empty() {
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "Elem. Anal.: {}",
                                self.cached_props.elemental_analysis
                            ))
                            .size(11.0)
                            .monospace(),
                        );
                    }
                });

                ui.add_space(6.0);
                egui::CollapsingHeader::new(
                    egui::RichText::new("Stoichiometry & Arrow Labels").size(12.5),
                )
                .id_salt("octet_stoich_and_labels_collapse")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Scale (mmol):").size(12.0));
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.ref_scale_mmol)
                                    .speed(0.1)
                                    .range(0.01..=1000.0),
                            )
                            .changed()
                        {
                            self.cached_stoich =
                                compute_builtin_stoichiometry(&self.scene, self.ref_scale_mmol);
                        }
                    });

                    egui::Grid::new("octet_stoich_grid")
                        .striped(true)
                        .min_col_width(36.0)
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("Role").size(11.5).strong());
                            ui.label(egui::RichText::new("Formula").size(11.5).strong());
                            ui.label(egui::RichText::new("MW").size(11.5).strong());
                            ui.label(egui::RichText::new("mg").size(11.5).strong());
                            ui.end_row();
                            for row in &self.cached_stoich {
                                ui.label(egui::RichText::new(&row.role).size(11.5));
                                ui.label(egui::RichText::new(&row.formula).size(11.5).monospace());
                                ui.label(
                                    egui::RichText::new(format!("{:.1}", row.mw))
                                        .size(11.5)
                                        .monospace(),
                                );
                                ui.label(
                                    egui::RichText::new(format!("{:.1}", row.mass_mg))
                                        .size(11.5)
                                        .monospace(),
                                );
                                ui.end_row();
                            }
                        });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(
                        egui::RichText::new("Arrow / Bracket Labels")
                            .size(11.5)
                            .strong(),
                    );
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Above ->:").size(11.5));
                        ui.text_edit_singleline(&mut self.arrow_above_input);
                    });
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Below ->:").size(11.5));
                        ui.text_edit_singleline(&mut self.arrow_below_input);
                    });
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Caption:").size(11.5));
                        ui.text_edit_singleline(&mut self.active_text_caption);
                    });
                });
            });
    }

    // ========================================================================
    // Bottom Panel: Live Predicted 1H & 13C NMR Inspector + Interactive 1D Plot
    // ========================================================================

    fn draw_bottom_nmr_inspector(&mut self, ui: &mut egui::Ui) {
        self.highlighted_nmr_atoms.clear();
        let hovered_canvas_atom = match self.hover_target {
            Some(HoverTarget::Atom(ai)) => Some(ai),
            _ => None,
        };
        let mut next_hovered_atom = hovered_canvas_atom;
        let mut next_hovered_peak: Option<usize> = None;

        // If hovering an atom on the 2D canvas, pre-resolve its assigned experimental peak
        if let Some(hai) = hovered_canvas_atom {
            if let Some(asgn) = self
                .auto_assign_result
                .as_ref()
                .and_then(|r| r.assignment_for_atom(hai))
            {
                next_hovered_peak = asgn.peak_idx;
            }
        }

        let dark = ui.visuals().dark_mode;
        let body_bg = if dark {
            egui::Color32::from_rgb(20, 28, 44)
        } else {
            egui::Color32::from_rgb(248, 250, 252)
        };
        let inactive_tab_bg = if dark {
            egui::Color32::from_rgb(30, 41, 59)
        } else {
            egui::Color32::from_rgb(226, 232, 240)
        };
        let inactive_tab_hover = if dark {
            egui::Color32::from_rgb(41, 55, 78)
        } else {
            egui::Color32::from_rgb(212, 222, 236)
        };
        let border_col = if dark {
            egui::Color32::from_rgb(71, 85, 105)
        } else {
            egui::Color32::from_rgb(148, 163, 184)
        };
        let accent_col = if dark {
            egui::Color32::from_rgb(56, 189, 248)
        } else {
            egui::Color32::from_rgb(37, 99, 235)
        };
        let active_text_col = if dark {
            egui::Color32::from_rgb(241, 245, 249)
        } else {
            egui::Color32::from_rgb(15, 23, 42)
        };
        let inactive_text_col = if dark {
            egui::Color32::from_rgb(148, 163, 184)
        } else {
            egui::Color32::from_rgb(51, 65, 85)
        };

        let mut active_tab_rect: Option<egui::Rect> = None;
        let mut do_embed = false;
        let mut do_send_1d = false;
        let mut do_run_auto_assign = false;
        let mut do_copy_acs = false;
        let mut pending_swap: Option<(usize, Option<usize>, bool)> = None;

        // Top row: Real connected folder-style tabs (`1H NMR` | `13C{1H} NMR`) + compact controls
        let prev_spacing_y = ui.spacing().item_spacing.y;
        ui.spacing_mut().item_spacing.y = 0.0;

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(
                egui::RichText::new("Live Predicted 1D NMR")
                    .size(12.0)
                    .strong(),
            );
            ui.add_space(4.0);

            let (r_1h, clicked_1h) = draw_folder_tab(
                ui,
                "1H NMR",
                78.0,
                25.0,
                self.nmr_tab == NmrViewTab::Proton1H,
                body_bg,
                inactive_tab_bg,
                inactive_tab_hover,
                border_col,
                accent_col,
                active_text_col,
                inactive_text_col,
            );
            self.last_nmr_tab_rects[0] = Some(r_1h);
            if clicked_1h {
                self.nmr_tab = NmrViewTab::Proton1H;
                self.swap_source_group = None;
            }
            if self.nmr_tab == NmrViewTab::Proton1H {
                active_tab_rect = Some(r_1h);
            }

            let (r_13c, clicked_13c) = draw_folder_tab(
                ui,
                "13C{1H} NMR",
                110.0,
                25.0,
                self.nmr_tab == NmrViewTab::Carbon13C,
                body_bg,
                inactive_tab_bg,
                inactive_tab_hover,
                border_col,
                accent_col,
                active_text_col,
                inactive_text_col,
            );
            self.last_nmr_tab_rects[1] = Some(r_13c);
            if clicked_13c {
                self.nmr_tab = NmrViewTab::Carbon13C;
                self.swap_source_group = None;
            }
            if self.nmr_tab == NmrViewTab::Carbon13C {
                active_tab_rect = Some(r_13c);
            }

            ui.add_space(8.0);
            if ui
                .add(
                    egui::DragValue::new(&mut self.spectrometer_mhz)
                        .speed(10.0)
                        .range(60.0..=900.0)
                        .suffix(" MHz")
                        .fixed_decimals(0),
                )
                .on_hover_text("1H spectrometer frequency (MHz)")
                .changed()
            {
                self.recompute_live_analytics();
            }

            let cur_solv_display = self.prediction_solvent_opt().unwrap_or("Unreported");
            let mut next_solvent: Option<String> = None;
            egui::ComboBox::from_id_salt("octet_prediction_solvent_combo")
                .selected_text(egui::RichText::new(cur_solv_display).size(11.5))
                .width(96.0)
                .show_ui(ui, |ui| {
                    for (val, label) in [
                        ("", "Unreported"),
                        ("CDCl3", "CDCl3"),
                        ("DMSO-d6", "DMSO-d6"),
                        ("D2O", "D2O"),
                        ("CD3OD", "CD3OD"),
                        ("Acetone-d6", "Acetone-d6"),
                        ("CD3CN", "CD3CN"),
                        ("C6D6", "C6D6"),
                    ] {
                        let is_selected = self.prediction_solvent_opt().unwrap_or("") == val;
                        if ui
                            .selectable_label(is_selected, egui::RichText::new(label).size(11.5))
                            .clicked()
                        {
                            next_solvent = Some(val.to_string());
                        }
                    }
                });
            if let Some(solv) = next_solvent {
                let t = self.current_frame_time_s;
                self.set_prediction_solvent_debounced(solv, t);
            }

            if ui
                .button(egui::RichText::new("Embed on Canvas").size(11.5))
                .on_hover_text(
                    "Insert publication 1D NMR spectrum onto the drawing canvas for SVG/PDF/PNG export",
                )
                .clicked()
            {
                do_embed = true;
            }
            if ui
                .button(egui::RichText::new("Send to 1D Suite").size(11.5))
                .on_hover_text(
                    "Send predicted 1D NMR spectrum to the main 1D Processing & Analysis Suite",
                )
                .clicked()
            {
                do_send_1d = true;
            }
        });

        ui.spacing_mut().item_spacing.y = prev_spacing_y;

        // Connected Spectrum Body Container (seamlessly joined to the active folder tab above!)
        let body_resp = egui::Frame::new()
            .fill(body_bg)
            .stroke(egui::Stroke::new(1.0, border_col))
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                // Experimental Overlay / Mirror & Fit & Auto-Assign Bar
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(egui::RichText::new("Experimental:").size(11.5).strong());

                    let exp_combo_label = match self
                        .selected_experimental_idx
                        .and_then(|i| self.experimental_spectra.get(i))
                    {
                        Some(sp) => format_experimental_spectrum_label(
                            self.selected_experimental_idx.unwrap_or(0),
                            sp,
                        ),
                        None => "None".to_string(),
                    };
                    egui::ComboBox::from_id_salt("octet_exp_1d_selector")
                        .selected_text(egui::RichText::new(exp_combo_label).size(11.5))
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(
                                    self.selected_experimental_idx.is_none(),
                                    egui::RichText::new("None").size(11.5),
                                )
                                .clicked()
                            {
                                self.selected_experimental_idx = None;
                                self.experimental_solvent = None;
                                self.auto_assign_result = None;
                                self.swap_source_group = None;
                            }
                            let exp_labels: Vec<(usize, String, bool)> = self
                                .experimental_spectra
                                .iter()
                                .enumerate()
                                .map(|(idx, sp)| {
                                    (
                                        idx,
                                        format_experimental_spectrum_label(idx, sp),
                                        is_carbon_nucleus(&sp.nucleus),
                                    )
                                })
                                .collect();
                            for (idx, lbl, sp_is_c13) in exp_labels {
                                if ui
                                    .selectable_label(
                                        self.selected_experimental_idx == Some(idx),
                                        egui::RichText::new(lbl).size(11.5),
                                    )
                                    .clicked()
                                {
                                    self.selected_experimental_idx = Some(idx);
                                    self.nmr_tab = if sp_is_c13 {
                                        NmrViewTab::Carbon13C
                                    } else {
                                        NmrViewTab::Proton1H
                                    };
                                    let sp_solv = self
                                        .experimental_spectra_solvents
                                        .get(idx)
                                        .and_then(|s| s.as_deref())
                                        .and_then(normalize_prediction_solvent_opt)
                                        .map(str::to_string);
                                    self.experimental_solvent = sp_solv.clone();
                                    if let Some(solv) = sp_solv {
                                        self.set_prediction_solvent(solv);
                                    }
                                    self.auto_assign_result = None;
                                    self.swap_source_group = None;
                                }
                            }
                        });

                    ui.label(egui::RichText::new("Exp. Solvent:").size(11.5));
                    let cur_exp_solv_display = self
                        .experimental_solvent
                        .as_deref()
                        .and_then(normalize_prediction_solvent_opt)
                        .unwrap_or("Unreported");
                    let mut next_exp_solvent: Option<Option<String>> = None;
                    egui::ComboBox::from_id_salt("octet_exp_solvent_combo")
                        .selected_text(egui::RichText::new(cur_exp_solv_display).size(11.5))
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for (val, label) in [
                                ("", "Unreported"),
                                ("CDCl3", "CDCl3"),
                                ("DMSO-d6", "DMSO-d6"),
                                ("D2O", "D2O"),
                                ("CD3OD", "CD3OD"),
                                ("Acetone-d6", "Acetone-d6"),
                                ("CD3CN", "CD3CN"),
                                ("C6D6", "C6D6"),
                            ] {
                                let is_selected = self
                                    .experimental_solvent
                                    .as_deref()
                                    .and_then(normalize_prediction_solvent_opt)
                                    .unwrap_or("")
                                    == val;
                                if ui
                                    .selectable_label(
                                        is_selected,
                                        egui::RichText::new(label).size(11.5),
                                    )
                                    .clicked()
                                {
                                    next_exp_solvent =
                                        Some((!val.is_empty()).then(|| val.to_string()));
                                }
                            }
                        });
                    if let Some(next_solv) = next_exp_solvent {
                        self.set_experimental_solvent(next_solv);
                    }

                    let has_exp = self
                        .selected_experimental_idx
                        .and_then(|i| self.experimental_spectra.get(i))
                        .is_some();

                    if ui
                        .add_enabled(
                            has_exp,
                            egui::Button::new(egui::RichText::new("Overlay").size(11.5))
                                .selected(!self.mirror_experimental),
                        )
                        .on_hover_text("Overlay experimental trace on predicted ppm axis")
                        .clicked()
                    {
                        self.mirror_experimental = false;
                    }
                    if ui
                        .add_enabled(
                            has_exp,
                            egui::Button::new(egui::RichText::new("Mirror").size(11.5))
                                .selected(self.mirror_experimental),
                        )
                        .on_hover_text(
                            "Mirror experimental trace inverted below midline on same ppm scale",
                        )
                        .clicked()
                    {
                        self.mirror_experimental = true;
                    }

                    if ui
                        .add_enabled(
                            has_exp,
                            egui::Button::new(
                                egui::RichText::new("Fit & Auto-Assign").size(11.5).strong(),
                            ),
                        )
                        .on_hover_text(
                            "Run Hungarian optimal assignment matching collected 1D peaks to 2D structure atoms",
                        )
                        .clicked()
                    {
                        do_run_auto_assign = true;
                    }

                    if let Some(res) = &self.auto_assign_result {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "Matched {}/{} | RMSD {:.2} ppm | Conf {:.0}%",
                                res.matched_count,
                                res.assignments.len(),
                                res.rmsd_ppm,
                                res.mean_confidence * 100.0
                            ))
                            .size(11.5)
                            .monospace(),
                        );
                        if ui
                            .button(egui::RichText::new("Copy ACS").size(11.5))
                            .on_hover_text("Copy ACS NMR report string with structure atom labels")
                            .clicked()
                        {
                            do_copy_acs = true;
                        }
                    }

                    if let Some(src_g) = self.swap_source_group {
                        ui.label(
                            egui::RichText::new(format!(
                                "Swap #{} -> click target peak/row",
                                src_g + 1
                            ))
                            .size(11.5)
                            .strong()
                            .color(egui::Color32::from_rgb(217, 119, 6)),
                        );
                        if ui.button(egui::RichText::new("Cancel").size(11.5)).clicked() {
                            self.swap_source_group = None;
                        }
                    }

                    let metas_summary = match self.nmr_tab {
                        NmrViewTab::Proton1H => &self.cached_1h_meta,
                        NmrViewTab::Carbon13C => &self.cached_13c_meta,
                    };
                    if !metas_summary.is_empty() {
                        let summary_src = summarize_prediction_sources(metas_summary);
                        let solv_lbl = self.prediction_solvent_opt().unwrap_or("unreported");
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "Predictor: {} ({})",
                                summary_src, solv_lbl
                            ))
                            .size(11.0)
                            .color(egui::Color32::from_rgb(100, 116, 139)),
                        )
                        .on_hover_text(
                            "Clean-room GINE Deep Ensemble + Empirical-Bayes HOSE + Additivity predictor with calibrated ±σ (ppm)",
                        );
                    }
                });

                ui.add_space(4.0);

                let (signals, signal_metas) = match self.nmr_tab {
                    NmrViewTab::Proton1H => (self.cached_1h.clone(), self.cached_1h_meta.clone()),
                    NmrViewTab::Carbon13C => (self.cached_13c.clone(), self.cached_13c_meta.clone()),
                };
                let active_exp = self
                    .selected_experimental_idx
                    .and_then(|i| self.experimental_spectra.get(i))
                    .cloned();
                let active_assign = self
                    .auto_assign_result
                    .as_ref()
                    .filter(|r| {
                        let tab_c13 = self.nmr_tab == NmrViewTab::Carbon13C;
                        is_carbon_nucleus(&r.nucleus) == tab_c13
                    })
                    .cloned();
                let selected_single_atom = (self.selected_atoms.len() == 1)
                    .then(|| self.selected_atoms.iter().next().copied())
                    .flatten();

                ui.columns(2, |cols| {
                    // Left column: Interactive 1D Spectrum Plot (Predicted + Optional Overlay/Mirror Experimental)
                    let avail = cols[0].available_size();
                    let plot_size = egui::vec2(avail.x.max(180.0), avail.y.max(112.0));
                    let (rect, resp) =
                        cols[0].allocate_exact_size(plot_size, egui::Sense::click());
                    let painter = cols[0].painter_at(rect);
                    painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(15, 23, 42));

                    let (ppm_lo, ppm_hi) = match self.nmr_tab {
                        NmrViewTab::Proton1H => (-0.5_f64, 11.5_f64),
                        NmrViewTab::Carbon13C => (0.0_f64, 220.0_f64),
                    };
                    let span = (ppm_hi - ppm_lo).max(1e-6);
                    let axis_y = rect.bottom() - 18.0;
                    let top_y = rect.top() + 14.0;
                    let mirror_active = active_exp.is_some() && self.mirror_experimental;
                    let base_y = if mirror_active {
                        0.5 * (top_y + axis_y)
                    } else {
                        axis_y - 3.0
                    };
                    let h_amp = if mirror_active {
                        (0.5 * (axis_y - top_y) - 5.0).max(16.0)
                    } else {
                        (axis_y - top_y - 6.0).max(20.0)
                    };

                    let ppm_to_x = |ppm: f64| -> f32 {
                        let u = ((ppm_hi - ppm) / span).clamp(0.0, 1.0) as f32;
                        rect.left() + 8.0 + u * (rect.width() - 16.0)
                    };

                    // Synthesize live predicted Lorentzian trace
                    let n_pts = 380_usize;
                    let freq = match self.nmr_tab {
                        NmrViewTab::Proton1H => self.spectrometer_mhz.max(60.0),
                        NmrViewTab::Carbon13C => (self.spectrometer_mhz * 0.251_45).max(25.0),
                    };
                    let gamma = (0.7 / freq).max(span * 0.0012);
                    let mut sublines = Vec::new();
                    for sig in &signals {
                        for (dhz, amp) in
                            expand_multiplet_lines_hz(&sig.multiplicity, &sig.couplings_hz)
                        {
                            sublines.push((sig.ppm + dhz / freq, amp * sig.integral.max(0.5)));
                        }
                    }
                    let mut ys = vec![0.0_f64; n_pts];
                    let mut ymax = 1e-9_f64;
                    for (k, y_slot) in ys.iter_mut().enumerate() {
                        let ppm = ppm_hi - (k as f64 / (n_pts - 1) as f64) * span;
                        let mut v = 0.0;
                        for &(lp, la) in &sublines {
                            let d = (ppm - lp) / gamma;
                            if d.abs() < 35.0 {
                                v += la / (1.0 + d * d);
                            }
                        }
                        *y_slot = v;
                        ymax = ymax.max(v);
                    }
                    let pred_pts: Vec<egui::Pos2> = (0..n_pts)
                        .map(|k| {
                            let ppm = ppm_hi - (k as f64 / (n_pts - 1) as f64) * span;
                            let norm = (ys[k] / ymax) as f32;
                            egui::pos2(ppm_to_x(ppm), base_y - norm * h_amp)
                        })
                        .collect();

                    // Baseline(s)
                    painter.line_segment(
                        [
                            egui::pos2(rect.left() + 6.0, axis_y),
                            egui::pos2(rect.right() - 6.0, axis_y),
                        ],
                        egui::Stroke::new(1.0, egui::Color32::from_rgb(100, 116, 139)),
                    );
                    if mirror_active {
                        painter.line_segment(
                            [
                                egui::pos2(rect.left() + 6.0, base_y),
                                egui::pos2(rect.right() - 6.0, base_y),
                            ],
                            egui::Stroke::new(1.0, egui::Color32::from_rgb(71, 85, 105)),
                        );
                    }

                    // Draw predicted trace (cyan)
                    painter.add(egui::Shape::line(
                        pred_pts,
                        egui::Stroke::new(1.4, egui::Color32::from_rgb(56, 189, 248)),
                    ));

                    // Draw experimental overlay or mirrored trace on the exact same ppm scale
                    let exp_peaks = active_exp
                        .as_ref()
                        .map(extract_experimental_peaks_from_spectrum)
                        .unwrap_or_default();

                    if let Some(exp_sp) = &active_exp {
                        let exp_pts = build_experimental_trace_screen_pts(
                            exp_sp,
                            ppm_lo,
                            ppm_hi,
                            n_pts,
                            freq,
                            &ppm_to_x,
                            base_y,
                            h_amp,
                            mirror_active,
                        );
                        if exp_pts.len() >= 2 {
                            painter.add(egui::Shape::line(
                                exp_pts,
                                egui::Stroke::new(1.4, egui::Color32::from_rgb(251, 146, 60)),
                            ));
                        }

                        // Compact legend in top-left corner (>= 11.0 px)
                        painter.text(
                            egui::pos2(rect.left() + 8.0, rect.top() + 3.0),
                            egui::Align2::LEFT_TOP,
                            if mirror_active {
                                "Pred (up) / Exp (down)"
                            } else {
                                "Pred (cyan) / Exp (amber)"
                            },
                            egui::FontId::proportional(11.0),
                            egui::Color32::from_rgb(203, 213, 225),
                        );

                        // Peak tick markers for experimental peaks
                        for pk in &exp_peaks {
                            let px = ppm_to_x(pk.ppm);
                            let is_assigned_hl = next_hovered_peak == Some(pk.peak_idx)
                                || self.hovered_peak_idx == Some(pk.peak_idx);
                            let marker_y = if mirror_active {
                                base_y + 4.0
                            } else {
                                top_y + 2.0
                            };
                            let marker_col = if is_assigned_hl {
                                egui::Color32::from_rgb(250, 204, 21)
                            } else {
                                egui::Color32::from_rgb(251, 146, 60)
                            };
                            painter.circle_filled(
                                egui::pos2(px, marker_y),
                                if is_assigned_hl { 4.0 } else { 2.5 },
                                marker_col,
                            );
                        }
                    }

                    // Axis ticks (>= 11.0 px)
                    let step = if span > 50.0 { 20.0 } else { 1.0 };
                    let mut tk = (ppm_lo / step).ceil() * step;
                    while tk <= ppm_hi {
                        let tx = ppm_to_x(tk);
                        painter.text(
                            egui::pos2(tx, rect.bottom() - 2.0),
                            egui::Align2::CENTER_BOTTOM,
                            format!("{tk:.0}"),
                            egui::FontId::monospace(11.0),
                            egui::Color32::from_rgb(148, 163, 184),
                        );
                        tk += step;
                    }

                    // Pointer hover & click interaction on 1D spectrum plot
                    if let Some(hp) = resp.hover_pos() {
                        let u = ((hp.x - (rect.left() + 8.0)) / (rect.width() - 16.0).max(1.0))
                            .clamp(0.0, 1.0);
                        let cur_ppm = ppm_hi - (u as f64) * span;
                        painter.text(
                            egui::pos2(rect.right() - 8.0, rect.top() + 3.0),
                            egui::Align2::RIGHT_TOP,
                            format!("{cur_ppm:.2} ppm"),
                            egui::FontId::monospace(11.0),
                            egui::Color32::from_rgb(226, 232, 240),
                        );

                        // Nearest experimental peak within tolerance
                        let peak_tol = span * 0.025;
                        let nearest_exp_pk = exp_peaks
                            .iter()
                            .filter(|pk| (pk.ppm - cur_ppm).abs() < peak_tol)
                            .min_by(|a, b| {
                                (a.ppm - cur_ppm)
                                    .abs()
                                    .total_cmp(&(b.ppm - cur_ppm).abs())
                            });

                        if let Some(pk) = nearest_exp_pk {
                            next_hovered_peak = Some(pk.peak_idx);
                            if let Some(res) = &active_assign {
                                for asgn in res.assignments_for_peak(pk.peak_idx) {
                                    for &ai in &asgn.atom_indices {
                                        self.highlighted_nmr_atoms.insert(ai);
                                    }
                                    if next_hovered_atom.is_none() {
                                        next_hovered_atom = asgn.atom_indices.first().copied();
                                    }
                                }
                            }
                            if resp.clicked() {
                                if let Some(res) = &active_assign {
                                    if let Some(src_g) = self.swap_source_group {
                                        pending_swap = Some((src_g, Some(pk.peak_idx), true));
                                        self.swap_source_group = None;
                                    } else if let Some(sel_ai) = selected_single_atom {
                                        if let Some(asgn) = res.assignment_for_atom(sel_ai) {
                                            pending_swap =
                                                Some((asgn.group_idx, Some(pk.peak_idx), true));
                                        }
                                    } else if let Some(asgn) = res.assignment_for_peak(pk.peak_idx)
                                    {
                                        self.swap_source_group = Some(asgn.group_idx);
                                    }
                                }
                            }
                        }

                        // Predicted signal hover highlight on 2D structure
                        let mut nearest_pred: Option<(usize, &SpectrumSignal1D, f64)> = None;
                        for (g_idx, sig) in signals.iter().enumerate() {
                            let d = (sig.ppm - cur_ppm).abs();
                            if d < peak_tol {
                                for &ai in &sig.atom_indices {
                                    self.highlighted_nmr_atoms.insert(ai);
                                }
                                if next_hovered_atom.is_none() {
                                    next_hovered_atom = sig.atom_indices.first().copied();
                                }
                                if nearest_pred.is_none_or(|(_, _, best_d)| d < best_d) {
                                    nearest_pred = Some((g_idx, sig, d));
                                }
                            }
                        }
                        if let Some((g_idx, sig, _)) = nearest_pred {
                            if let Some(meta) = signal_metas.get(g_idx) {
                                painter.text(
                                    egui::pos2(rect.right() - 8.0, top_y + 2.0),
                                    egui::Align2::RIGHT_TOP,
                                    format!(
                                        "δ {:.2} ± {:.2} ppm [{}]",
                                        sig.ppm, meta.sd_ppm, meta.source
                                    ),
                                    egui::FontId::monospace(11.0),
                                    egui::Color32::from_rgb(56, 189, 248),
                                );
                            }
                        }
                    }

                    // Highlight vertical cursor for hovered structure atom + its assigned experimental peak
                    if let Some(hai) = hovered_canvas_atom {
                        for sig in &signals {
                            if sig.atom_indices.contains(&hai) {
                                let sx = ppm_to_x(sig.ppm);
                                painter.line_segment(
                                    [egui::pos2(sx, top_y), egui::pos2(sx, axis_y)],
                                    egui::Stroke::new(
                                        1.5,
                                        egui::Color32::from_rgb(250, 204, 21),
                                    ),
                                );
                            }
                        }
                        if let Some(res) = &active_assign {
                            if let Some(asgn) = res.assignment_for_atom(hai) {
                                if let Some(exp_ppm) = asgn.experimental_ppm {
                                    let ex = ppm_to_x(exp_ppm);
                                    let px = ppm_to_x(asgn.predicted_ppm);
                                    painter.line_segment(
                                        [egui::pos2(ex, top_y), egui::pos2(ex, axis_y)],
                                        egui::Stroke::new(
                                            1.8,
                                            egui::Color32::from_rgb(16, 185, 129),
                                        ),
                                    );
                                    // Horizontal tie line connecting predicted and experimental shift
                                    painter.line_segment(
                                        [
                                            egui::pos2(px, top_y + 6.0),
                                            egui::pos2(ex, top_y + 6.0),
                                        ],
                                        egui::Stroke::new(
                                            1.5,
                                            egui::Color32::from_rgb(250, 204, 21),
                                        ),
                                    );
                                }
                            }
                        }
                    }

                    // Right column: Multiplet & Auto-Assignment Table with click-to-swap / lock
                    egui::ScrollArea::vertical()
                        .id_salt("octet_nmr_table_scroll")
                        .show(&mut cols[1], |ui| {
                            egui::Grid::new("octet_nmr_peaks_grid")
                                .striped(true)
                                .min_col_width(38.0)
                                .show(ui, |ui| {
                                    ui.label(egui::RichText::new("Pred").size(11.5).strong());
                                    ui.label(egui::RichText::new("±σ").size(11.5).strong());
                                    if active_assign.is_some() {
                                        ui.label(egui::RichText::new("Exp").size(11.5).strong());
                                    }
                                    ui.label(egui::RichText::new("Mult.").size(11.5).strong());
                                    ui.label(egui::RichText::new("J (Hz)").size(11.5).strong());
                                    ui.label(egui::RichText::new("Int.").size(11.5).strong());
                                    ui.label(egui::RichText::new("Group").size(11.5).strong());
                                    ui.label(egui::RichText::new("Src").size(11.5).strong());
                                    if active_assign.is_some() {
                                        ui.label(
                                            egui::RichText::new("Conf / Edit").size(11.5).strong(),
                                        );
                                    }
                                    ui.end_row();

                                    for (g_idx, sig) in signals.iter().enumerate() {
                                        let meta = signal_metas
                                            .get(g_idx)
                                            .cloned()
                                            .unwrap_or_default();
                                        let asgn_opt = active_assign.as_ref().and_then(|r| {
                                            r.assignments.iter().find(|a| a.group_idx == g_idx)
                                        });
                                        let is_hl = hovered_canvas_atom
                                            .is_some_and(|a| sig.atom_indices.contains(&a))
                                            || asgn_opt.is_some_and(|a| {
                                                a.peak_idx.is_some()
                                                    && a.peak_idx == next_hovered_peak
                                            });
                                        let col = if is_hl {
                                            egui::Color32::from_rgb(217, 119, 6)
                                        } else {
                                            ui.visuals().text_color()
                                        };
                                        let pred_tip = format!(
                                            "δ {:.2} ± {:.2} ppm | Source: {} (L{}) | Quality: {}",
                                            sig.ppm,
                                            meta.sd_ppm,
                                            meta.source,
                                            meta.sphere_level,
                                            meta.quality
                                        );
                                        let r_shift = ui
                                            .label(
                                                egui::RichText::new(format!("{:.2}", sig.ppm))
                                                    .size(11.5)
                                                    .monospace()
                                                    .color(col),
                                            )
                                            .on_hover_text(pred_tip.clone());
                                        let sd_txt = if meta.sd_ppm > 0.0 {
                                            format!("±{:.2}", meta.sd_ppm)
                                        } else {
                                            "-".to_string()
                                        };
                                        ui.label(
                                            egui::RichText::new(sd_txt)
                                                .size(11.0)
                                                .monospace()
                                                .color(egui::Color32::from_rgb(100, 116, 139)),
                                        )
                                        .on_hover_text(pred_tip.clone());
                                        if let Some(asgn) = asgn_opt {
                                            let exp_txt = asgn
                                                .experimental_ppm
                                                .map(|p| format!("{p:.2}"))
                                                .unwrap_or_else(|| "-".to_string());
                                            let r_exp = ui.label(
                                                egui::RichText::new(exp_txt)
                                                    .size(11.5)
                                                    .monospace()
                                                    .color(if asgn.locked {
                                                        egui::Color32::from_rgb(16, 185, 129)
                                                    } else {
                                                        col
                                                    }),
                                            );
                                            if r_exp.hovered() {
                                                for &ai in &sig.atom_indices {
                                                    self.highlighted_nmr_atoms.insert(ai);
                                                }
                                                next_hovered_atom =
                                                    sig.atom_indices.first().copied();
                                                next_hovered_peak = asgn.peak_idx;
                                            }
                                        } else if active_assign.is_some() {
                                            ui.label(egui::RichText::new("-").size(11.5));
                                        }

                                        ui.label(
                                            egui::RichText::new(&sig.multiplicity)
                                                .size(11.5)
                                                .monospace(),
                                        );
                                        let j_txt = if sig.couplings_hz.is_empty() {
                                            "-".to_string()
                                        } else {
                                            sig.couplings_hz
                                                .iter()
                                                .map(|j| format!("{j:.1}"))
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        };
                                        ui.label(egui::RichText::new(j_txt).size(11.5).monospace());
                                        ui.label(
                                            egui::RichText::new(format!("{:.0}", sig.integral))
                                                .size(11.5)
                                                .monospace(),
                                        );
                                        ui.label(
                                            egui::RichText::new(
                                                sig.assignment_label.as_deref().unwrap_or("-"),
                                            )
                                            .size(11.5),
                                        );
                                        ui.label(
                                            egui::RichText::new(&meta.source)
                                                .size(11.0)
                                                .monospace()
                                                .color(egui::Color32::from_rgb(100, 116, 139)),
                                        )
                                        .on_hover_text(pred_tip);

                                        if let Some(asgn) = asgn_opt {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 3.0;
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{:.0}%",
                                                        asgn.confidence * 100.0
                                                    ))
                                                    .size(11.0)
                                                    .monospace(),
                                                );
                                                let swap_lbl = match self.swap_source_group {
                                                    Some(src) if src == g_idx => "Cancel",
                                                    Some(_) => "Swap Here",
                                                    None => "Swap",
                                                };
                                                if ui
                                                    .button(
                                                        egui::RichText::new(swap_lbl).size(11.0),
                                                    )
                                                    .clicked()
                                                {
                                                    match self.swap_source_group {
                                                        Some(src) if src == g_idx => {
                                                            self.swap_source_group = None;
                                                        }
                                                        Some(src) => {
                                                            pending_swap =
                                                                Some((src, asgn.peak_idx, true));
                                                            self.swap_source_group = None;
                                                        }
                                                        None => {
                                                            self.swap_source_group = Some(g_idx);
                                                        }
                                                    }
                                                }
                                                let lock_lbl = if asgn.locked { "Unlock" } else { "Lock" };
                                                if ui
                                                    .add_enabled(
                                                        asgn.peak_idx.is_some(),
                                                        egui::Button::new(
                                                            egui::RichText::new(lock_lbl)
                                                                .size(11.0),
                                                        ),
                                                    )
                                                    .clicked()
                                                {
                                                    pending_swap = Some((
                                                        g_idx,
                                                        asgn.peak_idx,
                                                        !asgn.locked,
                                                    ));
                                                }
                                            });
                                        } else if active_assign.is_some() {
                                            ui.label(egui::RichText::new("-").size(11.0));
                                        }

                                        if r_shift.hovered() {
                                            for &ai in &sig.atom_indices {
                                                self.highlighted_nmr_atoms.insert(ai);
                                            }
                                            next_hovered_atom = sig.atom_indices.first().copied();
                                            if let Some(asgn) = asgn_opt {
                                                next_hovered_peak = asgn.peak_idx;
                                            }
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                });
            });

        // Seamlessly erase the bottom seam directly beneath the active folder tab
        if let Some(tab_r) = active_tab_rect {
            let seam_y = body_resp.response.rect.top();
            let bridge = egui::Rect::from_min_max(
                egui::pos2(tab_r.left() + 1.0, seam_y - 1.5),
                egui::pos2(tab_r.right() - 1.0, seam_y + 2.0),
            );
            ui.painter().rect_filled(bridge, 0.0, body_bg);
        }

        self.hovered_atom_idx = next_hovered_atom;
        self.hovered_peak_idx = next_hovered_peak;

        if do_embed {
            self.embed_1d_spectrum_on_canvas();
        }
        if do_send_1d {
            self.send_active_1d_to_suite();
        }
        if do_run_auto_assign {
            self.run_auto_assign_1d();
        }
        if do_copy_acs {
            if let Some(res) = &self.auto_assign_result {
                let acs = format_acs_with_atom_labels(res);
                ui.ctx().copy_text(acs.clone());
                self.status_msg = format!("Copied ACS report: {acs}");
            }
        }
        if let Some((gid, pk, lock)) = pending_swap {
            self.swap_or_lock_nmr_assignment(gid, pk, lock);
        }
    }

    // ========================================================================
    // Template Gallery Window & Multi-Format Import/Export Window
    // ========================================================================

    fn draw_template_gallery_window(&mut self, ctx: &egui::Context) {
        if !self.show_template_gallery {
            return;
        }
        let mut open = self.show_template_gallery;
        let mut chosen_id: Option<String> = None;

        egui::Window::new("Octet Structure & Clipware Template Gallery")
            .open(&mut open)
            .default_width(540.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Search:").size(12.5));
                    ui.text_edit_singleline(&mut self.template_search_query);
                    if ui.button(egui::RichText::new("Clear").size(11.5)).clicked() {
                        self.template_search_query.clear();
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    for &cat in TemplateCategory::ALL {
                        ui.selectable_value(
                            &mut self.template_category_filter,
                            cat,
                            egui::RichText::new(cat.name()).size(12.0),
                        );
                    }
                });
                ui.separator();

                let matches: Vec<(String, String, usize)> =
                    if self.template_search_query.trim().is_empty() {
                        self.library
                            .by_category(self.template_category_filter)
                            .into_iter()
                            .map(|t| (t.id.clone(), t.name.clone(), t.scene.atoms.len()))
                            .collect()
                    } else {
                        self.library
                            .search(&self.template_search_query)
                            .into_iter()
                            .map(|t| (t.id.clone(), t.name.clone(), t.scene.atoms.len()))
                            .collect()
                    };

                egui::ScrollArea::vertical()
                    .id_salt("octet_tpl_gallery_scroll")
                    .max_height(280.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            for (tid, tname, natoms) in matches {
                                let lbl = if natoms > 0 {
                                    format!("{tname} ({natoms}a)")
                                } else {
                                    tname
                                };
                                if ui.button(egui::RichText::new(lbl).size(12.0)).clicked() {
                                    chosen_id = Some(tid);
                                }
                            }
                        });
                    });
            });

        if let Some(tid) = chosen_id {
            self.active_tool = DrawTool::RingStamp {
                template_id: tid.clone(),
            };
            let cam = self.cam_center_mol;
            self.stamp_or_fuse_template(&tid, cam, None);
        }
        self.show_template_gallery = open;
    }

    fn draw_io_modal_window(&mut self, ctx: &egui::Context) {
        if !self.show_io_modal {
            return;
        }
        let mut open = self.show_io_modal;
        let mut trigger_export = false;
        let mut trigger_import = false;

        egui::Window::new("Multi-Format Chemical & Publication Import / Export")
            .open(&mut open)
            .default_width(640.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Format:").size(12.5));
                    let prev_fmt = self.selected_io_format;
                    egui::ComboBox::from_id_salt("octet_io_format_combo")
                        .selected_text(
                            egui::RichText::new(self.selected_io_format.label()).size(12.5),
                        )
                        .show_ui(ui, |ui| {
                            for &fmt in IoFormat::ALL {
                                ui.selectable_value(
                                    &mut self.selected_io_format,
                                    fmt,
                                    egui::RichText::new(fmt.label()).size(12.5),
                                );
                            }
                        });
                    if self.selected_io_format != prev_fmt {
                        trigger_export = true;
                    }

                    if ui
                        .button(egui::RichText::new("Generate Export").size(12.0))
                        .clicked()
                    {
                        trigger_export = true;
                    }
                    if ui
                        .button(egui::RichText::new("Copy to Clipboard").size(12.0))
                        .clicked()
                    {
                        ui.ctx().copy_text(self.io_text_buffer.clone());
                        self.status_msg = format!(
                            "Copied {} ({} chars) to clipboard",
                            self.selected_io_format.label(),
                            self.io_text_buffer.len()
                        );
                    }
                    if self.selected_io_format.can_import()
                        && ui
                            .button(egui::RichText::new("Import from Buffer").size(12.0))
                            .clicked()
                    {
                        trigger_import = true;
                    }
                });

                ui.label(
                    egui::RichText::new(format!(
                        "Buffer length: {} bytes  |  PDF bytes: {}  |  PNG bytes: {}",
                        self.io_text_buffer.len(),
                        self.last_pdf_bytes_len,
                        self.last_png_bytes_len
                    ))
                    .size(11.0)
                    .weak(),
                );

                egui::ScrollArea::vertical()
                    .id_salt("octet_io_buffer_scroll")
                    .max_height(310.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut self.io_text_buffer)
                                .font(egui::TextStyle::Monospace)
                                .desired_rows(14)
                                .desired_width(f32::INFINITY),
                        );
                    });
            });

        if trigger_export {
            self.refresh_export_buffer();
        }
        if trigger_import {
            self.import_from_buffer();
        }
        self.show_io_modal = open;
    }
}

trait SwapBondEnds {
    fn swap_ends(&mut self);
}

impl SwapBondEnds for SceneBond {
    fn swap_ends(&mut self) {
        std::mem::swap(&mut self.a, &mut self.b);
    }
}

fn to_egui_color(c: RgbaColor) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r, c.g, c.b, c.a)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RailToolIconKind {
    Select,
    Lasso,
    Pan,
    Eraser,
    SingleBond,
    DoubleBond,
    TripleBond,
    WedgeBond,
    DashBond,
    Chain,
    Benzene,
    Cyclohexane,
    Cyclopentane,
    ReactionArrow,
    CurvedArrow,
    TextLabel,
}

struct RailToolSpec {
    tool: DrawTool,
    icon: RailToolIconKind,
    name: &'static str,
    shortcut: &'static str,
    hint: &'static str,
}

fn rail_tool_specs() -> Vec<RailToolSpec> {
    vec![
        RailToolSpec {
            tool: DrawTool::SelectBox,
            icon: RailToolIconKind::Select,
            name: "Select / Move",
            shortcut: "V",
            hint: "Click atom or drag marquee to select and move",
        },
        RailToolSpec {
            tool: DrawTool::Lasso,
            icon: RailToolIconKind::Lasso,
            name: "Lasso Select",
            shortcut: "L",
            hint: "Drag freehand polygon to select atoms",
        },
        RailToolSpec {
            tool: DrawTool::Pan,
            icon: RailToolIconKind::Pan,
            name: "Pan Canvas",
            shortcut: "Space+Drag",
            hint: "Drag to pan the chemical drawing canvas",
        },
        RailToolSpec {
            tool: DrawTool::Eraser,
            icon: RailToolIconKind::Eraser,
            name: "Eraser",
            shortcut: "Del",
            hint: "Click atom, bond, or object to delete",
        },
        RailToolSpec {
            tool: DrawTool::Bond {
                order: BondOrder::Single,
                stereo: BondStereo::None,
            },
            icon: RailToolIconKind::SingleBond,
            name: "Single Bond",
            shortcut: "1",
            hint: "Click atom to sprout or drag to draw single bond",
        },
        RailToolSpec {
            tool: DrawTool::Bond {
                order: BondOrder::Double,
                stereo: BondStereo::None,
            },
            icon: RailToolIconKind::DoubleBond,
            name: "Double Bond",
            shortcut: "2",
            hint: "Click bond to toggle or drag to draw double bond",
        },
        RailToolSpec {
            tool: DrawTool::Bond {
                order: BondOrder::Triple,
                stereo: BondStereo::None,
            },
            icon: RailToolIconKind::TripleBond,
            name: "Triple Bond",
            shortcut: "3",
            hint: "Click bond or drag to draw triple bond",
        },
        RailToolSpec {
            tool: DrawTool::Bond {
                order: BondOrder::Single,
                stereo: BondStereo::UpWedge,
            },
            icon: RailToolIconKind::WedgeBond,
            name: "Solid Wedge",
            shortcut: "W",
            hint: "Draw or flip wedged stereobond (above plane)",
        },
        RailToolSpec {
            tool: DrawTool::Bond {
                order: BondOrder::Single,
                stereo: BondStereo::DownHash,
            },
            icon: RailToolIconKind::DashBond,
            name: "Hashed Dash",
            shortcut: "H",
            hint: "Draw or flip hashed stereobond (below plane)",
        },
        RailToolSpec {
            tool: DrawTool::Chain,
            icon: RailToolIconKind::Chain,
            name: "Alkane Chain",
            shortcut: "Drag",
            hint: "Drag to draw 120 deg zig-zag carbon chain",
        },
        RailToolSpec {
            tool: DrawTool::RingStamp {
                template_id: "benzene".to_string(),
            },
            icon: RailToolIconKind::Benzene,
            name: "Benzene Ring",
            shortcut: "Click/Fuse",
            hint: "Click canvas to stamp or click bond to fuse benzene",
        },
        RailToolSpec {
            tool: DrawTool::RingStamp {
                template_id: "cyclohexane".to_string(),
            },
            icon: RailToolIconKind::Cyclohexane,
            name: "Cyclohexane 6-Ring",
            shortcut: "6",
            hint: "Stamp 6-membered ring or click bond to fuse",
        },
        RailToolSpec {
            tool: DrawTool::RingStamp {
                template_id: "cyclopentane".to_string(),
            },
            icon: RailToolIconKind::Cyclopentane,
            name: "Cyclopentane 5-Ring",
            shortcut: "5",
            hint: "Stamp 5-membered ring or click bond to fuse",
        },
        RailToolSpec {
            tool: DrawTool::ReactionArrow {
                kind: ArrowKind::Solid,
            },
            icon: RailToolIconKind::ReactionArrow,
            name: "Reaction Arrow",
            shortcut: "Drag",
            hint: "Drag to place straight reaction arrow",
        },
        RailToolSpec {
            tool: DrawTool::CurvedArrow {
                kind: PushingArrowKind::FullTwoElectron,
            },
            icon: RailToolIconKind::CurvedArrow,
            name: "Curved Arrow (2e-)",
            shortcut: "Drag",
            hint: "Drag to draw curved electron-pushing arrow",
        },
        RailToolSpec {
            tool: DrawTool::TextLabel,
            icon: RailToolIconKind::TextLabel,
            name: "Text / Label",
            shortcut: "T",
            hint: "Click canvas for caption or atom for group label",
        },
    ]
}

/// Draw crisp geometric vector icons for the ChemDraw-style left tool rail using pure
/// `egui::Painter` geometry (zero emojis, zero glyph text).
fn paint_rail_tool_icon(
    painter: &egui::Painter,
    rect: egui::Rect,
    kind: RailToolIconKind,
    color: egui::Color32,
) {
    let pt = |nx: f32, ny: f32| -> egui::Pos2 {
        egui::pos2(
            rect.left() + nx * rect.width(),
            rect.top() + ny * rect.height(),
        )
    };
    let s1 = egui::Stroke::new(1.5, color);
    let s_thin = egui::Stroke::new(1.15, color);
    let s_bold = egui::Stroke::new(1.85, color);

    match kind {
        RailToolIconKind::Select => {
            // Crisp pointer arrow + subtle selection marquee corner
            let arrow = vec![
                pt(0.22, 0.14),
                pt(0.22, 0.80),
                pt(0.42, 0.62),
                pt(0.68, 0.62),
            ];
            painter.add(egui::Shape::convex_polygon(
                arrow,
                color,
                egui::Stroke::NONE,
            ));
            painter.line_segment([pt(0.45, 0.62), pt(0.58, 0.86)], s_bold);
            // Tiny dashed bracket accent in top-right
            painter.line_segment([pt(0.66, 0.16), pt(0.86, 0.16)], s_thin);
            painter.line_segment([pt(0.86, 0.16), pt(0.86, 0.36)], s_thin);
        }
        RailToolIconKind::Lasso => {
            // Tilted freehand ellipse loop + bottom-right knot tail
            let mut loop_pts = Vec::with_capacity(21);
            for k in 0..=20 {
                let th = (k as f32 / 20.0) * std::f32::consts::TAU;
                let ex = 0.36 * th.cos();
                let ey = 0.24 * th.sin();
                let rot = -0.35_f32;
                let rx = ex * rot.cos() - ey * rot.sin();
                let ry = ex * rot.sin() + ey * rot.cos();
                loop_pts.push(pt(0.48 + rx, 0.44 + ry));
            }
            painter.add(egui::Shape::line(loop_pts, s1));
            painter.circle_filled(pt(0.66, 0.66), 2.1, color);
            painter.line_segment([pt(0.66, 0.66), pt(0.80, 0.86)], s1);
        }
        RailToolIconKind::Pan => {
            // 4-way directional cross with crisp arrowheads
            let c = pt(0.50, 0.50);
            painter.line_segment([pt(0.16, 0.50), pt(0.84, 0.50)], s1);
            painter.line_segment([pt(0.50, 0.16), pt(0.50, 0.84)], s1);
            let heads = [
                vec![pt(0.50, 0.08), pt(0.38, 0.24), pt(0.62, 0.24)],
                vec![pt(0.50, 0.92), pt(0.38, 0.76), pt(0.62, 0.76)],
                vec![pt(0.08, 0.50), pt(0.24, 0.38), pt(0.24, 0.62)],
                vec![pt(0.92, 0.50), pt(0.76, 0.38), pt(0.76, 0.62)],
            ];
            for h in heads {
                painter.add(egui::Shape::convex_polygon(h, color, egui::Stroke::NONE));
            }
            painter.circle_filled(c, 1.5, color);
        }
        RailToolIconKind::Eraser => {
            // Angled beveled eraser block + baseline
            let body = vec![
                pt(0.16, 0.62),
                pt(0.52, 0.20),
                pt(0.86, 0.44),
                pt(0.50, 0.84),
            ];
            painter.add(egui::Shape::closed_line(body, s1));
            let tip = vec![
                pt(0.16, 0.62),
                pt(0.34, 0.41),
                pt(0.68, 0.65),
                pt(0.50, 0.84),
            ];
            painter.add(egui::Shape::convex_polygon(
                tip,
                egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 90),
                egui::Stroke::NONE,
            ));
            painter.line_segment([pt(0.34, 0.41), pt(0.68, 0.65)], s1);
            painter.line_segment([pt(0.14, 0.86), pt(0.86, 0.86)], s1);
        }
        RailToolIconKind::SingleBond => {
            painter.line_segment([pt(0.16, 0.80), pt(0.84, 0.20)], s_bold);
        }
        RailToolIconKind::DoubleBond => {
            painter.line_segment([pt(0.12, 0.72), pt(0.76, 0.14)], s1);
            painter.line_segment([pt(0.24, 0.86), pt(0.88, 0.28)], s1);
        }
        RailToolIconKind::TripleBond => {
            painter.line_segment([pt(0.10, 0.64), pt(0.66, 0.12)], s_thin);
            painter.line_segment([pt(0.20, 0.78), pt(0.80, 0.22)], s_thin);
            painter.line_segment([pt(0.32, 0.88), pt(0.90, 0.34)], s_thin);
        }
        RailToolIconKind::WedgeBond => {
            let tri = vec![pt(0.14, 0.82), pt(0.74, 0.14), pt(0.90, 0.34)];
            painter.add(egui::Shape::convex_polygon(tri, color, egui::Stroke::NONE));
        }
        RailToolIconKind::DashBond => {
            let p0 = pt(0.14, 0.82);
            let p1 = pt(0.84, 0.22);
            let dir = p1 - p0;
            let len = dir.length().max(1.0);
            let perp = egui::vec2(-dir.y / len, dir.x / len);
            let max_hw = rect.width() * 0.16;
            for k in 0..5 {
                let t = (k as f32 + 0.6) / 5.0;
                let center = p0 + dir * t;
                let hw = max_hw * t;
                painter.line_segment([center - perp * hw, center + perp * hw], s1);
            }
        }
        RailToolIconKind::Chain => {
            let pts = vec![
                pt(0.10, 0.66),
                pt(0.32, 0.34),
                pt(0.54, 0.66),
                pt(0.76, 0.34),
                pt(0.92, 0.56),
            ];
            painter.add(egui::Shape::line(pts, s1));
        }
        RailToolIconKind::Benzene => {
            let r = rect.width().min(rect.height()) * 0.43;
            let c = rect.center();
            let mut verts = Vec::with_capacity(6);
            for k in 0..6 {
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::TAU / 6.0;
                verts.push(egui::pos2(c.x + r * ang.cos(), c.y + r * ang.sin()));
            }
            painter.add(egui::Shape::closed_line(verts.clone(), s1));
            // Three alternating inner double-bond strokes (unmistakable Kekule benzene)
            let ri = r * 0.72;
            for &k in &[0usize, 2, 4] {
                let a0 = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::TAU / 6.0;
                let a1 =
                    -std::f32::consts::FRAC_PI_2 + ((k + 1) as f32) * std::f32::consts::TAU / 6.0;
                let p0 = egui::pos2(c.x + ri * a0.cos(), c.y + ri * a0.sin());
                let p1 = egui::pos2(c.x + ri * a1.cos(), c.y + ri * a1.sin());
                painter.line_segment([p0, p1], s_thin);
            }
        }
        RailToolIconKind::Cyclohexane => {
            let r = rect.width().min(rect.height()) * 0.43;
            let c = rect.center();
            let mut verts = Vec::with_capacity(6);
            for k in 0..6 {
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::TAU / 6.0;
                verts.push(egui::pos2(c.x + r * ang.cos(), c.y + r * ang.sin()));
            }
            painter.add(egui::Shape::closed_line(verts, s1));
        }
        RailToolIconKind::Cyclopentane => {
            let r = rect.width().min(rect.height()) * 0.43;
            let c = egui::pos2(rect.center().x, rect.center().y + rect.height() * 0.04);
            let mut verts = Vec::with_capacity(5);
            for k in 0..5 {
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::TAU / 5.0;
                verts.push(egui::pos2(c.x + r * ang.cos(), c.y + r * ang.sin()));
            }
            painter.add(egui::Shape::closed_line(verts, s1));
        }
        RailToolIconKind::ReactionArrow => {
            painter.line_segment([pt(0.10, 0.50), pt(0.76, 0.50)], s_bold);
            let head = vec![pt(0.92, 0.50), pt(0.66, 0.30), pt(0.66, 0.70)];
            painter.add(egui::Shape::convex_polygon(head, color, egui::Stroke::NONE));
        }
        RailToolIconKind::CurvedArrow => {
            // Smooth quadratic Bezier arc curving upward and right + arrowhead
            let p0 = pt(0.14, 0.76);
            let pc = pt(0.36, 0.10);
            let p2 = pt(0.82, 0.46);
            let mut pts = Vec::with_capacity(13);
            for k in 0..=12 {
                let t = k as f32 / 12.0;
                let mt = 1.0 - t;
                let x = mt * mt * p0.x + 2.0 * mt * t * pc.x + t * t * p2.x;
                let y = mt * mt * p0.y + 2.0 * mt * t * pc.y + t * t * p2.y;
                pts.push(egui::pos2(x, y));
            }
            painter.add(egui::Shape::line(pts, s1));
            // Arrowhead aligned with end tangent `(p2 - pc)`
            let tan = (p2 - pc).normalized();
            let perp = egui::vec2(-tan.y, tan.x);
            let sz = rect.width() * 0.28;
            let tip = p2 + tan * (sz * 0.25);
            let head = vec![
                tip,
                tip - tan * sz + perp * (sz * 0.55),
                tip - tan * sz - perp * (sz * 0.55),
            ];
            painter.add(egui::Shape::convex_polygon(head, color, egui::Stroke::NONE));
        }
        RailToolIconKind::TextLabel => {
            // Pure geometric serif capital 'T' drawn with line primitives (zero glyph text)
            painter.line_segment([pt(0.16, 0.20), pt(0.84, 0.20)], s_bold);
            painter.line_segment([pt(0.16, 0.20), pt(0.16, 0.32)], s1);
            painter.line_segment([pt(0.84, 0.20), pt(0.84, 0.32)], s1);
            painter.line_segment([pt(0.50, 0.20), pt(0.50, 0.84)], s_bold);
            painter.line_segment([pt(0.34, 0.84), pt(0.66, 0.84)], s1);
        }
    }
}

/// Draw a real connected folder-style tab (`active` joins seamlessly into the panel below with
/// no bottom seam; `inactive` has a subtle background fill and full 1px outline).
#[allow(clippy::too_many_arguments)]
fn draw_folder_tab(
    ui: &mut egui::Ui,
    label: &str,
    width: f32,
    height: f32,
    active: bool,
    body_bg: egui::Color32,
    inactive_bg: egui::Color32,
    inactive_hover: egui::Color32,
    border_col: egui::Color32,
    accent_col: egui::Color32,
    active_text: egui::Color32,
    inactive_text: egui::Color32,
) -> (egui::Rect, bool) {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::click());
    let hovered = resp.hovered();
    if hovered && !active {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let painter = ui.painter();
    let cr = egui::CornerRadius {
        nw: 5,
        ne: 5,
        sw: 0,
        se: 0,
    };

    if active {
        painter.rect_filled(rect, cr, body_bg);
        // Top accent bar inside the active folder tab
        let accent_bar = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 1.0, rect.top() + 0.5),
            egui::pos2(rect.right() - 1.0, rect.top() + 3.0),
        );
        painter.rect_filled(accent_bar, 2.0, accent_col);
        // Draw left, top, and right borders ONLY (NO bottom seam!)
        let stroke = egui::Stroke::new(1.0, border_col);
        painter.line_segment([rect.left_bottom(), rect.left_top()], stroke);
        painter.line_segment([rect.left_top(), rect.right_top()], stroke);
        painter.line_segment([rect.right_top(), rect.right_bottom()], stroke);
    } else {
        let fill = if hovered { inactive_hover } else { inactive_bg };
        painter.rect_filled(rect, cr, fill);
        painter.rect_stroke(
            rect,
            cr,
            egui::Stroke::new(1.0, border_col),
            egui::StrokeKind::Inside,
        );
    }

    painter.text(
        rect.center() + egui::vec2(0.0, if active { 1.0 } else { 0.0 }),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(12.0),
        if active { active_text } else { inactive_text },
    );

    (rect, resp.clicked())
}

/// Pure, fail-closed, non-clobbering 1D NMR (`1H` / `13C`) spectrum predictor from a SMILES string.
///
/// Parses `smiles` strictly fail-closed (`Err` on empty or malformed SMILES), computes chemical
/// shifts and couplings using `nmr_core::octet_analyt::nmr_predict::predict_nmr` with the exact
/// nucleus Larmor frequency (`proton_mhz` for `1H`, `0.25145 * proton_mhz` for `13C`), and
/// synthesizes a high-resolution [`nmr_core::nmr1d::Spectrum1D`] WITHOUT touching any Octet scene.
pub fn predict_1d_from_smiles_standalone(
    smiles: &str,
    is_13c: bool,
    proton_mhz: f64,
) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
    predict_1d_from_smiles_standalone_with_solvent(smiles, is_13c, proton_mhz, None)
}

/// Solvent-conditioned pure, fail-closed 1D NMR (`1H` / `13C`) spectrum predictor from SMILES.
pub fn predict_1d_from_smiles_standalone_with_solvent(
    smiles: &str,
    is_13c: bool,
    proton_mhz: f64,
    solvent: Option<&str>,
) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
    let trimmed = smiles.trim();
    if trimmed.is_empty() {
        return Err("SMILES string is empty".to_string());
    }
    if !proton_mhz.is_finite() || proton_mhz <= 0.0 {
        return Err("Spectrometer proton frequency (MHz) must be finite and positive".to_string());
    }

    let mut mol = parse_smiles(trimmed).map_err(|e| format!("Invalid SMILES '{trimmed}': {e}"))?;
    if mol.atoms.is_empty() {
        return Err(format!("SMILES '{trimmed}' produced an empty molecule"));
    }
    let _ = expand_abbreviations(&mut mol);
    let amol = AnalytMol::from(&mol);

    let (nucleus_enum, nuc_str, obs_mhz, ppm_lo, ppm_hi, kind) = if is_13c {
        (
            NmrNucleus::C13,
            "13C",
            c13_frequency_mhz(proton_mhz),
            0.0_f64,
            220.0_f64,
            nmr_core::nmr1d::Experiment1DKind::Carbon13Decoupled,
        )
    } else {
        (
            NmrNucleus::H1,
            "1H",
            proton_mhz,
            -0.5_f64,
            11.5_f64,
            nmr_core::nmr1d::Experiment1DKind::Proton1D,
        )
    };

    let solv_opt = solvent.map(str::trim).filter(|s| !s.is_empty());
    let pred = predict_nmr(&amol, nucleus_enum, solv_opt, None);
    let n_pts = 8192_usize;
    let span = (ppm_hi - ppm_lo).max(1.0);
    let lw_hz = if is_13c { 2.5 } else { 1.4 };
    let gamma = (0.5 * lw_hz / obs_mhz.max(10.0)).max(span / (n_pts as f64) * 2.5);

    let mut sublines: Vec<(f64, f64)> = Vec::new();
    for sig in &pred.signals {
        if !sig.shift_ppm.is_finite() {
            continue;
        }
        let area = (sig.nuclei as f64).max(1.0);
        if is_13c {
            sublines.push((sig.shift_ppm, area));
        } else {
            let mult = sig.multiplicity();
            let raw_js: Vec<f64> = sig.couplings.iter().map(|c| c.j_hz).collect();
            let unique_js = deduplicate_couplings_hz(&raw_js);
            for (dhz, amp) in expand_multiplet_lines_hz(&mult, &unique_js) {
                sublines.push((sig.shift_ppm + dhz / obs_mhz, amp * area));
            }
        }
    }

    let mut data = vec![0.0_f64; n_pts];
    for (i, slot) in data.iter_mut().enumerate() {
        let x = ppm_hi - (i as f64 / (n_pts - 1) as f64) * span;
        let mut y = 0.0_f64;
        for &(center, amp) in &sublines {
            let d = (x - center) / gamma;
            if d.abs() < 40.0 {
                y += amp / (1.0 + d * d);
            }
        }
        *slot = y;
    }

    let label = if let Some(sv) = solv_opt {
        format!("Predicted {nuc_str} ({trimmed}, {:.0} MHz, {sv})", obs_mhz)
    } else {
        format!("Predicted {nuc_str} ({trimmed}, {:.0} MHz)", obs_mhz)
    };
    let axis = nmr_core::spectrum::AxisPpm::from_bounds(nuc_str, n_pts, ppm_hi, ppm_lo, obs_mhz);
    let mut spec = nmr_core::nmr1d::Spectrum1D::new(label.clone(), kind, axis, data, None);
    spec.solvent = solv_opt.map(str::to_string);
    Ok((spec, label))
}

fn normalize_prediction_solvent_opt(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("unreported")
        || trimmed.eq_ignore_ascii_case("none")
    {
        None
    } else {
        Some(trimmed)
    }
}

fn normalize_prediction_solvent_string(raw: &str) -> String {
    normalize_prediction_solvent_opt(raw)
        .map(str::to_string)
        .unwrap_or_default()
}

impl OctetDrawPanel {
    /// Synthesize a high-resolution predicted `1H` or `13C` [`nmr_core::nmr1d::Spectrum1D`]
    /// directly from the currently drawn Octet canvas molecule without mutating `self.scene` or
    /// `self.nmr_tab`, using `self.prediction_solvent_opt()`.
    pub fn predict_1d_from_current_scene(
        &self,
        is_13c: bool,
        proton_mhz: f64,
    ) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
        self.predict_1d_from_current_scene_with_solvent(
            is_13c,
            proton_mhz,
            self.prediction_solvent_opt(),
        )
    }

    /// Solvent-conditioned variant of [`Self::predict_1d_from_current_scene`]. Used by the 1D
    /// Suite `"Use Octet (1H/13C)"` and blank-SMILES overlay bridge so the spectrum's solvent is
    /// propagated cleanly instead of falling back to a hardcoded solvent.
    pub fn predict_1d_from_current_scene_with_solvent(
        &self,
        is_13c: bool,
        proton_mhz: f64,
        solvent: Option<&str>,
    ) -> Result<(nmr_core::nmr1d::Spectrum1D, String), String> {
        if !proton_mhz.is_finite() || proton_mhz <= 0.0 {
            return Err(
                "Spectrometer proton frequency (MHz) must be finite and positive".to_string(),
            );
        }
        let solv_opt = solvent.and_then(normalize_prediction_solvent_opt);
        let matches_cached = solv_opt == self.prediction_solvent_opt();
        let cached_signals = if is_13c {
            &self.cached_13c
        } else {
            &self.cached_1h
        };
        let owned_signals: Vec<SpectrumSignal1D>;
        let signals: &[SpectrumSignal1D] = if matches_cached && !cached_signals.is_empty() {
            cached_signals
        } else {
            let sub = self.active_molecule_subgraph();
            if sub.atoms.is_empty() {
                return Err(format!(
                    "No {} NMR signals predicted for the current Octet canvas structure",
                    if is_13c { "13C" } else { "1H" }
                ));
            }
            if let Some(ad) = &self.backend {
                if let Some((mut h1_pairs, mut c13_pairs)) =
                    ad.predict_nmr_1h_13c_with_meta(&sub, proton_mhz, solv_opt)
                {
                    if is_13c {
                        sanitize_predicted_signals_with_meta(&mut c13_pairs, &sub, true);
                        owned_signals = c13_pairs.into_iter().map(|(s, _)| s).collect();
                    } else {
                        sanitize_predicted_signals_with_meta(&mut h1_pairs, &sub, false);
                        owned_signals = h1_pairs.into_iter().map(|(s, _)| s).collect();
                    }
                } else {
                    let (h1, c13) = predict_builtin_nmr_1h_13c(&sub);
                    owned_signals = if is_13c { c13 } else { h1 };
                }
            } else {
                let (h1, c13) = predict_builtin_nmr_1h_13c(&sub);
                owned_signals = if is_13c { c13 } else { h1 };
            }
            &owned_signals
        };
        if signals.is_empty() {
            return Err(format!(
                "No {} NMR signals predicted for the current Octet canvas structure",
                if is_13c { "13C" } else { "1H" }
            ));
        }

        let (nuc_str, obs_mhz, ppm_lo, ppm_hi, kind) = if is_13c {
            (
                "13C",
                c13_frequency_mhz(proton_mhz),
                0.0_f64,
                220.0_f64,
                nmr_core::nmr1d::Experiment1DKind::Carbon13Decoupled,
            )
        } else {
            (
                "1H",
                proton_mhz,
                -0.5_f64,
                11.5_f64,
                nmr_core::nmr1d::Experiment1DKind::Proton1D,
            )
        };

        let n_pts = 8192_usize;
        let span = (ppm_hi - ppm_lo).max(1.0);
        let lw_hz = if is_13c { 2.5 } else { 1.4 };
        let gamma = (0.5 * lw_hz / obs_mhz.max(10.0)).max(span / (n_pts as f64) * 2.5);

        let mut sublines: Vec<(f64, f64)> = Vec::new();
        for sig in signals {
            if !sig.ppm.is_finite() {
                continue;
            }
            let area = sig.integral.max(1.0);
            if is_13c {
                sublines.push((sig.ppm, area));
            } else {
                let unique_js = deduplicate_couplings_hz(&sig.couplings_hz);
                for (dhz, amp) in expand_multiplet_lines_hz(&sig.multiplicity, &unique_js) {
                    sublines.push((sig.ppm + dhz / obs_mhz, amp * area));
                }
            }
        }
        if sublines.is_empty() {
            return Err("Current Octet structure has no finite predicted signals".to_string());
        }

        let mut data = vec![0.0_f64; n_pts];
        for (i, slot) in data.iter_mut().enumerate() {
            let x = ppm_hi - (i as f64 / (n_pts - 1) as f64) * span;
            let mut y = 0.0_f64;
            for &(center, amp) in &sublines {
                let d = (x - center) / gamma;
                if d.abs() < 40.0 {
                    y += amp / (1.0 + d * d);
                }
            }
            *slot = y;
        }

        let label = if let Some(sv) = solv_opt {
            format!("Predicted {nuc_str} (Octet, {:.0} MHz, {sv})", obs_mhz)
        } else {
            format!("Predicted {nuc_str} (Octet, {:.0} MHz)", obs_mhz)
        };
        let axis =
            nmr_core::spectrum::AxisPpm::from_bounds(nuc_str, n_pts, ppm_hi, ppm_lo, obs_mhz);
        let mut spec = nmr_core::nmr1d::Spectrum1D::new(label.clone(), kind, axis, data, None);
        spec.solvent = solv_opt.map(str::to_string);
        Ok((spec, label))
    }
}

fn summarize_prediction_sources(metas: &[SignalPredictionMeta]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for m in metas {
        *counts.entry(m.source.as_str()).or_insert(0) += 1;
    }
    let mut items: Vec<(&str, usize)> = counts.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    items
        .into_iter()
        .map(|(src, _)| src)
        .collect::<Vec<_>>()
        .join("+")
}

/// Sanitize predicted `(SpectrumSignal1D, SignalPredictionMeta)` pairs returned by a backend adapter.
fn sanitize_predicted_signals_with_meta(
    pairs: &mut Vec<(SpectrumSignal1D, SignalPredictionMeta)>,
    sub: &RenderScene,
    is_c13: bool,
) {
    pairs.retain(|(s, _)| s.ppm.is_finite());
    for (idx, (sig, _)) in pairs.iter_mut().enumerate() {
        sanitize_single_predicted_signal(sig, idx, sub, is_c13);
    }
}

fn sanitize_single_predicted_signal(
    sig: &mut SpectrumSignal1D,
    idx: usize,
    sub: &RenderScene,
    is_c13: bool,
) {
    sig.couplings_hz = deduplicate_couplings_hz(&sig.couplings_hz);
    let is_bare_count = sig.assignment_label.as_deref().is_none_or(|raw| {
        let t = raw.trim();
        if t.is_empty() {
            return true;
        }
        let suf = if is_c13 { 'C' } else { 'H' };
        let mut ch = t.chars();
        ch.next_back().is_some_and(|c| c.eq_ignore_ascii_case(&suf))
            && !ch.as_str().is_empty()
            && ch.as_str().chars().all(|c| c.is_ascii_digit())
    });
    if is_bare_count {
        let prefix = if is_c13 { "C" } else { "H" };
        let lbl = if let Some(&first_ai) = sig.atom_indices.first() {
            if sig.atom_indices.len() == 1 {
                let elem = sub
                    .atoms
                    .get(first_ai)
                    .map(|a| a.label.as_str())
                    .unwrap_or(prefix);
                if !is_c13 && elem != "C" && !elem.is_empty() {
                    format!("{elem}H-{}", first_ai + 1)
                } else {
                    format!("{prefix}-{}", first_ai + 1)
                }
            } else {
                let mut sorted = sig.atom_indices.clone();
                sorted.sort_unstable();
                sorted.dedup();
                let nums: Vec<String> = sorted.iter().map(|i| (i + 1).to_string()).collect();
                format!("{prefix}-{}", nums.join("/"))
            }
        } else {
            format!("{prefix}-{}", idx + 1)
        };
        sig.assignment_label = Some(lbl);
    }
}

fn format_experimental_spectrum_label(idx: usize, sp: &SceneSpectrum1D) -> String {
    let is_c13 = is_carbon_nucleus(&sp.nucleus);
    let nuc = if is_c13 { "13C" } else { "1H" };
    let freq_part = if sp.spectrometer_mhz.is_finite() && sp.spectrometer_mhz > 0.0 {
        let mhz = if is_c13 && sp.spectrometer_mhz > 350.0 {
            c13_frequency_mhz(sp.spectrometer_mhz)
        } else {
            sp.spectrometer_mhz
        };
        Some(format!("{} MHz", mhz.round().max(1.0) as usize))
    } else {
        None
    };
    let meta = match freq_part {
        Some(f) => format!("{nuc}, {f}"),
        None => nuc.to_string(),
    };
    if let Some(t) = sp.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        format!("{t} ({meta})")
    } else {
        format!("Exp #{} ({meta})", idx + 1)
    }
}

/// Build screen-space polyline points for an experimental `SceneSpectrum1D` on the exact same
/// `[ppm_lo, ppm_hi]` axis as the predicted spectrum (either upward for Overlay or downward for Mirror).
#[allow(clippy::too_many_arguments)]
fn build_experimental_trace_screen_pts(
    spec: &SceneSpectrum1D,
    ppm_lo: f64,
    ppm_hi: f64,
    n_pts: usize,
    fallback_freq_mhz: f64,
    ppm_to_x: &dyn Fn(f64) -> f32,
    base_y: f32,
    h_amp: f32,
    mirror_down: bool,
) -> Vec<egui::Pos2> {
    let dir: f32 = if mirror_down { 1.0 } else { -1.0 };

    if spec.custom_trace.len() >= 2 {
        let mut pts: Vec<[f64; 2]> = spec
            .custom_trace
            .iter()
            .copied()
            .filter(|p| p[0].is_finite() && p[1].is_finite() && p[0] >= ppm_lo && p[0] <= ppm_hi)
            .collect();
        if pts.len() >= 2 {
            pts.sort_by(|a, b| b[0].total_cmp(&a[0]));
            let ymax = pts
                .iter()
                .map(|p| p[1].abs())
                .fold(1e-9_f64, f64::max)
                .max(1e-9);
            let ppms: Vec<f64> = pts.iter().map(|p| p[0]).collect();
            let ys: Vec<f64> = pts.iter().map(|p| p[1]).collect();
            let decimated = decimate_trace_peak_preserving(&ppms, &ys, 512);
            return decimated
                .into_iter()
                .map(|[ppm, y]| {
                    let norm = (y.max(0.0) / ymax).clamp(0.0, 1.0) as f32;
                    egui::pos2(ppm_to_x(ppm), base_y + dir * norm * h_amp)
                })
                .collect();
        }
    }

    if spec.signals.is_empty() || n_pts < 2 {
        return Vec::new();
    }

    let span = (ppm_hi - ppm_lo).max(1e-6);
    let freq = if spec.spectrometer_mhz.is_finite() && spec.spectrometer_mhz > 10.0 {
        spec.spectrometer_mhz
    } else {
        fallback_freq_mhz.max(25.0)
    };
    let lw_hz = if spec.linewidth_hz.is_finite() && spec.linewidth_hz > 0.05 {
        spec.linewidth_hz
    } else {
        1.4
    };
    let gamma = (0.5 * lw_hz / freq).max(span * 0.0012);
    let mut sublines = Vec::new();
    for sig in &spec.signals {
        let mult = if sig.multiplicity.trim().is_empty() {
            "s"
        } else {
            sig.multiplicity.as_str()
        };
        for (dhz, amp) in expand_multiplet_lines_hz(mult, &sig.couplings_hz) {
            sublines.push((sig.ppm + dhz / freq, amp * sig.integral.max(0.5)));
        }
    }
    let mut ys = vec![0.0_f64; n_pts];
    let mut ymax = 1e-9_f64;
    for (k, y_slot) in ys.iter_mut().enumerate() {
        let ppm = ppm_hi - (k as f64 / (n_pts - 1) as f64) * span;
        let mut v = 0.0;
        for &(lp, la) in &sublines {
            let d = (ppm - lp) / gamma;
            if d.abs() < 35.0 {
                v += la / (1.0 + d * d);
            }
        }
        *y_slot = v;
        ymax = ymax.max(v);
    }
    (0..n_pts)
        .map(|k| {
            let ppm = ppm_hi - (k as f64 / (n_pts - 1) as f64) * span;
            let norm = (ys[k] / ymax) as f32;
            egui::pos2(ppm_to_x(ppm), base_y + dir * norm * h_amp)
        })
        .collect()
}

fn paint_vector_primitive(
    painter: &egui::Painter,
    pr: &VectorPrimitive,
    pt_to_scr: &dyn Fn([f64; 2]) -> egui::Pos2,
    pt_scale: f32,
) {
    match pr {
        VectorPrimitive::Line {
            p1,
            p2,
            width_pt,
            color,
            dash_pt,
        } => {
            let s1 = pt_to_scr(*p1);
            let s2 = pt_to_scr(*p2);
            let stroke = egui::Stroke::new(
                (*width_pt as f32 * pt_scale).max(1.0),
                to_egui_color(*color),
            );
            if let Some([d1, d2]) = dash_pt {
                let d_on = (*d1 as f32 * pt_scale).max(2.0);
                let d_off = (*d2 as f32 * pt_scale).max(2.0);
                let total = s1.distance(s2);
                if total > 0.5 {
                    let dir = (s2 - s1) / total;
                    let mut t = 0.0;
                    while t < total {
                        let e = (t + d_on).min(total);
                        painter.line_segment([s1 + dir * t, s1 + dir * e], stroke);
                        t += d_on + d_off;
                    }
                }
            } else {
                painter.line_segment([s1, s2], stroke);
            }
        }
        VectorPrimitive::Polygon {
            points,
            fill,
            stroke,
        } => {
            let pts: Vec<egui::Pos2> = points.iter().map(|&p| pt_to_scr(p)).collect();
            if pts.len() >= 3 {
                let fc = fill
                    .map(to_egui_color)
                    .unwrap_or(egui::Color32::TRANSPARENT);
                let st = stroke
                    .map(|(w, c)| {
                        egui::Stroke::new((w as f32 * pt_scale).max(1.0), to_egui_color(c))
                    })
                    .unwrap_or(egui::Stroke::NONE);
                painter.add(egui::Shape::convex_polygon(pts, fc, st));
            }
        }
        VectorPrimitive::Path {
            cmds, fill, stroke, ..
        } => {
            let subpaths = flatten_path_commands(cmds, 14);
            let st = stroke
                .map(|(w, c)| egui::Stroke::new((w as f32 * pt_scale).max(1.0), to_egui_color(c)))
                .unwrap_or(egui::Stroke::NONE);
            for (pts, closed) in subpaths {
                let spts: Vec<egui::Pos2> = pts.iter().map(|&p| pt_to_scr(p)).collect();
                if spts.len() >= 3 && (closed || fill.is_some()) {
                    if let Some(fc) = fill {
                        painter.add(egui::Shape::convex_polygon(
                            spts.clone(),
                            to_egui_color(*fc),
                            egui::Stroke::NONE,
                        ));
                    }
                }
                if st != egui::Stroke::NONE && spts.len() >= 2 {
                    painter.add(egui::Shape::line(spts, st));
                }
            }
        }
        VectorPrimitive::Circle {
            center,
            radius_pt,
            fill,
            stroke,
            ..
        } => {
            let c = pt_to_scr(*center);
            let r = (*radius_pt as f32 * pt_scale).max(1.0);
            if let Some(fc) = fill {
                painter.circle_filled(c, r, to_egui_color(*fc));
            }
            if let Some((sw, sc)) = *stroke {
                painter.circle_stroke(
                    c,
                    r,
                    egui::Stroke::new((sw as f32 * pt_scale).max(1.0), to_egui_color(sc)),
                );
            }
        }
        VectorPrimitive::Text {
            pos,
            text,
            font_size_pt,
            color,
            ..
        } => {
            let sp = pt_to_scr(*pos);
            let fsz = (*font_size_pt as f32 * pt_scale).clamp(11.0, 42.0);
            painter.text(
                sp,
                egui::Align2::LEFT_BOTTOM,
                text,
                egui::FontId::proportional(fsz),
                to_egui_color(*color),
            );
        }
    }
}

fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if ((a[1] > pt[1]) != (b[1] > pt[1]))
            && (pt[0] < (b[0] - a[0]) * (pt[1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
        {
            inside = !inside;
        }
    }
    inside
}

// ============================================================================
// 5. Built-In Chemistry, Stoichiometry, 1D NMR Predictor & Multi-Format I/O
// ============================================================================

fn build_default_showcase_scene(lib: &TemplateLibrary) -> RenderScene {
    // Showcase: Aspirin (acetylsalicylic acid) -> Salicylic acid hydrolysis scheme
    // Well-separated coordinates so Aspirin, curved nucleophilic arrow, reaction arrow labels
    // ("NaOH, H2O" / "25 C, 95%"), and Salicylic acid have zero AABB overlap.
    let mut scene = RenderScene::new();
    if let Some(bz) = lib.get("benzene") {
        // Reactant: Aspirin centered at (-5.0, 0.3) (all Aspirin atoms have x <= -1.536 < 0.0)
        let r_base = scene.merge_at(&bz.scene, -5.0, 0.3);
        // Ortho COOH on top vertex (r_base + 0)
        let c_cooh = scene.add_atom(SceneAtom::carbon(
            scene.atoms[r_base].x,
            scene.atoms[r_base].y + 1.0,
        ));
        let o_c1 = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_cooh].x - 0.866,
            scene.atoms[c_cooh].y + 0.5,
        ));
        let oh_c1 = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_cooh].x + 0.866,
            scene.atoms[c_cooh].y + 0.5,
        ));
        scene.add_bond(SceneBond::single(r_base, c_cooh));
        scene.add_bond(SceneBond::double(c_cooh, o_c1));
        scene.add_bond(SceneBond::single(c_cooh, oh_c1));

        // Ortho OAc on top-right vertex (r_base + 1)
        let o_est = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[r_base + 1].x + 0.866,
            scene.atoms[r_base + 1].y + 0.5,
        ));
        let c_ac = scene.add_atom(SceneAtom::carbon(
            scene.atoms[o_est].x + 0.866,
            scene.atoms[o_est].y - 0.5,
        ));
        let o_ac = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_ac].x,
            scene.atoms[c_ac].y - 1.0,
        ));
        let me_ac = scene.add_atom(SceneAtom::carbon(
            scene.atoms[c_ac].x + 0.866,
            scene.atoms[c_ac].y + 0.5,
        ));
        scene.add_bond(SceneBond::single(r_base + 1, o_est));
        scene.add_bond(SceneBond::single(o_est, c_ac));
        scene.add_bond(SceneBond::double(c_ac, o_ac));
        scene.add_bond(SceneBond::single(c_ac, me_ac));

        // Curved carbonyl pi-bond electron-pushing arrow positioned clear of both C=O and O glyph
        scene.curved_arrows.push(SceneCurvedArrow::from_chord(
            [scene.atoms[c_ac].x + 0.14, scene.atoms[c_ac].y - 0.42],
            [scene.atoms[o_ac].x + 0.36, scene.atoms[o_ac].y + 0.20],
            0.28,
            PushingArrowKind::FullTwoElectron,
        ));

        // Reaction arrow well clear of Aspirin (x <= -1.536) and Salicylic acid (x >= 4.134)
        scene.reaction_arrows.push(SceneReactionArrow {
            from: [0.0, 0.3],
            to: [2.6, 0.3],
            kind: ArrowKind::Solid,
            above_text: Some("NaOH, H₂O".to_string()),
            below_text: Some("25 °C, 95%".to_string()),
            color: None,
        });

        // Product: Salicylic acid centered at (5.0, 0.3)
        let p_base = scene.merge_at(&bz.scene, 5.0, 0.3);
        let pc = scene.add_atom(SceneAtom::with_group(
            "C",
            "COOH",
            scene.atoms[p_base].x,
            scene.atoms[p_base].y + 1.0,
        ));
        let poh = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[p_base + 1].x + 0.866,
            scene.atoms[p_base + 1].y + 0.5,
        ));
        scene.add_bond(SceneBond::single(p_base, pc));
        scene.add_bond(SceneBond::single(p_base + 1, poh));
    }
    scene
}

/// Construct a clean, single-species 2D scene for **Ethyl 2-acetoxybenzoate**
/// (`CCOC(=O)c1ccccc1OC(=O)C`, `C11H12O4`, `12 H`) matching the default 600 MHz ¹H workbench trace.
pub fn build_ethyl_2_acetoxybenzoate_scene(lib: &TemplateLibrary) -> RenderScene {
    let mut scene = RenderScene::new();
    if let Some(bz) = lib.get("benzene") {
        let base = scene.merge_at(&bz.scene, 0.0, 0.0);
        // Carboethoxy (-CO2Et) on top vertex (base + 0)
        let c_est1 = scene.add_atom(SceneAtom::carbon(
            scene.atoms[base].x,
            scene.atoms[base].y + 1.0,
        ));
        let o_dbl1 = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_est1].x - 0.866,
            scene.atoms[c_est1].y + 0.5,
        ));
        let o_eth = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_est1].x + 0.866,
            scene.atoms[c_est1].y + 0.5,
        ));
        let c_ch2 = scene.add_atom(SceneAtom::carbon(
            scene.atoms[o_eth].x,
            scene.atoms[o_eth].y + 1.0,
        ));
        let c_ch3 = scene.add_atom(SceneAtom::carbon(
            scene.atoms[c_ch2].x + 0.866,
            scene.atoms[c_ch2].y + 0.5,
        ));
        scene.add_bond(SceneBond::single(base, c_est1));
        scene.add_bond(SceneBond::double(c_est1, o_dbl1));
        scene.add_bond(SceneBond::single(c_est1, o_eth));
        scene.add_bond(SceneBond::single(o_eth, c_ch2));
        scene.add_bond(SceneBond::single(c_ch2, c_ch3));

        // Ortho OAc (-OC(=O)CH3) on top-right vertex (base + 1)
        let o_est = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[base + 1].x + 0.866,
            scene.atoms[base + 1].y + 0.5,
        ));
        let c_ac = scene.add_atom(SceneAtom::carbon(
            scene.atoms[o_est].x + 0.866,
            scene.atoms[o_est].y - 0.5,
        ));
        let o_ac = scene.add_atom(SceneAtom::new(
            "O",
            scene.atoms[c_ac].x,
            scene.atoms[c_ac].y - 1.0,
        ));
        let me_ac = scene.add_atom(SceneAtom::carbon(
            scene.atoms[c_ac].x + 0.866,
            scene.atoms[c_ac].y + 0.5,
        ));
        scene.add_bond(SceneBond::single(base + 1, o_est));
        scene.add_bond(SceneBond::single(o_est, c_ac));
        scene.add_bond(SceneBond::double(c_ac, o_ac));
        scene.add_bond(SceneBond::single(c_ac, me_ac));
    }
    scene
}

fn element_masses(sym: &str) -> (f64, f64) {
    // Returns (standard atomic weight, monoisotopic exact mass)
    match sym {
        "H" => (1.00794, 1.007825032),
        "D" => (2.01410, 2.014101778),
        "B" => (10.811, 11.0093054),
        "C" => (12.0107, 12.0000000),
        "N" => (14.0067, 14.003074004),
        "O" => (15.9994, 15.994914620),
        "F" => (18.9984, 18.99840322),
        "Na" => (22.9898, 22.98976928),
        "Mg" => (24.3050, 23.98504170),
        "Si" => (28.0855, 27.97692653),
        "P" => (30.9738, 30.97376163),
        "S" => (32.065, 31.97207100),
        "Cl" => (35.453, 34.96885268),
        "K" => (39.0983, 38.96370668),
        "Fe" => (55.845, 55.9349375),
        "Br" => (79.904, 78.9183371),
        "Ru" => (101.07, 101.904349),
        "Pd" => (106.42, 105.903486),
        "I" => (126.904, 126.904473),
        "Pt" => (195.084, 194.964791),
        _ => (12.0107, 12.0),
    }
}

fn add_condensed_group_counts(grp: &str, counts: &mut BTreeMap<String, usize>) {
    let g = grp.trim();
    let add = |counts: &mut BTreeMap<String, usize>, el: &str, n: usize| {
        if n > 0 {
            *counts.entry(el.to_string()).or_insert(0) += n;
        }
    };
    match g {
        "COOH" | "HOOC" | "CO2H" => {
            add(counts, "C", 1);
            add(counts, "O", 2);
            add(counts, "H", 1);
        }
        "Boc" | "NHBoc" => {
            if g.starts_with("NH") {
                add(counts, "N", 1);
                add(counts, "H", 1);
            }
            add(counts, "C", 5);
            add(counts, "H", 9);
            add(counts, "O", 2);
        }
        "Fmoc" => {
            add(counts, "C", 15);
            add(counts, "H", 11);
            add(counts, "O", 2);
        }
        "Ph" => {
            add(counts, "C", 6);
            add(counts, "H", 5);
        }
        "Ac" => {
            add(counts, "C", 2);
            add(counts, "H", 3);
            add(counts, "O", 1);
        }
        "OAc" | "AcO" => {
            add(counts, "C", 2);
            add(counts, "H", 3);
            add(counts, "O", 2);
        }
        "tBu" => {
            add(counts, "C", 4);
            add(counts, "H", 9);
        }
        "NO2" | "O2N" => {
            add(counts, "N", 1);
            add(counts, "O", 2);
        }
        "CF3" | "F3C" => {
            add(counts, "C", 1);
            add(counts, "F", 3);
        }
        "OMe" | "MeO" | "OCH3" => {
            add(counts, "C", 1);
            add(counts, "H", 3);
            add(counts, "O", 1);
        }
        "PPh3" => {
            add(counts, "P", 1);
            add(counts, "C", 18);
            add(counts, "H", 15);
        }
        _ => {
            add(counts, "C", 1);
        }
    }
}

fn compute_subset_formula_and_mass(
    scene: &RenderScene,
    subset: &[usize],
) -> (BTreeMap<String, usize>, String, f64, f64, usize, usize) {
    let n = scene.atoms.len();
    let mut bond_sums = vec![0.0_f64; n];
    for b in &scene.bonds {
        if b.a < n
            && b.b < n
            && b.a != b.b
            && !scene.atoms[b.a].is_multi_center()
            && !scene.atoms[b.b].is_multi_center()
        {
            let ord = b.order.valence_order();
            bond_sums[b.a] += ord;
            bond_sums[b.b] += ord;
        }
    }

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut hbd = 0_usize;
    let mut hba = 0_usize;

    for &i in subset {
        let a = &scene.atoms[i];
        if a.is_multi_center() {
            continue;
        }
        if let Some(grp) = &a.text {
            add_condensed_group_counts(grp, &mut counts);
            if grp.contains("OH") || grp.contains("NH") {
                hbd += 1;
            }
            if grp.contains('O') || grp.contains('N') {
                hba += 1;
            }
            continue;
        }
        let h = a
            .explicit_h
            .unwrap_or_else(|| implicit_hydrogens(&a.label, a.charge, bond_sums[i], a.radical))
            as usize;
        *counts.entry(a.label.clone()).or_insert(0) += 1;
        if h > 0 {
            *counts.entry("H".to_string()).or_insert(0) += h;
        }
        if matches!(a.label.as_str(), "N" | "O") {
            hba += 1;
            if h > 0 {
                hbd += 1;
            }
        }
    }

    // Hill system ordering: C first, then H, then remaining elements alphabetically
    let mut hill = String::new();
    let fmt_el = |el: &str, cnt: usize| -> String {
        if cnt == 1 {
            el.to_string()
        } else {
            format!("{el}{cnt}")
        }
    };
    if let Some(&c_cnt) = counts.get("C") {
        hill.push_str(&fmt_el("C", c_cnt));
        if let Some(&h_cnt) = counts.get("H") {
            hill.push_str(&fmt_el("H", h_cnt));
        }
        for (el, &cnt) in &counts {
            if el != "C" && el != "H" && cnt > 0 {
                hill.push_str(&fmt_el(el, cnt));
            }
        }
    } else {
        for (el, &cnt) in &counts {
            if cnt > 0 {
                hill.push_str(&fmt_el(el, cnt));
            }
        }
    }
    if hill.is_empty() {
        hill = "—".to_string();
    }

    let mut mw = 0.0;
    let mut exact = 0.0;
    for (el, &cnt) in &counts {
        let (w_avg, w_iso) = element_masses(el);
        mw += w_avg * cnt as f64;
        exact += w_iso * cnt as f64;
    }

    (counts, hill, mw, exact, hbd, hba)
}

fn connected_components(scene: &RenderScene) -> Vec<Vec<usize>> {
    let n = scene.atoms.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &scene.bonds {
        if b.a < n && b.b < n && b.a != b.b {
            adj[b.a].push(b.b);
            adj[b.b].push(b.a);
        }
    }
    for (i, a) in scene.atoms.iter().enumerate() {
        for &mc in &a.multi_center_atoms {
            if mc < n {
                adj[i].push(mc);
                adj[mc].push(i);
            }
        }
    }
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for start in 0..n {
        if seen[start] || scene.atoms[start].is_multi_center() {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            if !scene.atoms[u].is_multi_center() {
                comp.push(u);
            }
            for &v in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        if !comp.is_empty() {
            comp.sort_unstable();
            comps.push(comp);
        }
    }
    // Order connected components left-to-right by x-centroid so index 0 is always the leftmost molecule
    comps.sort_by(|ca, cb| {
        let xa = ca.iter().map(|&i| scene.atoms[i].x).sum::<f64>() / (ca.len() as f64);
        let xb = cb.iter().map(|&i| scene.atoms[i].x).sum::<f64>() / (cb.len() as f64);
        xa.total_cmp(&xb)
    });
    comps
}

/// Extract a single connected-component molecule subgraph (`OctetGraph`) from a multi-molecule
/// reaction scheme (`UI-B10` / `UI-C14`), returning `(subgraph, resolved_component_idx, total_components)`.
pub fn extract_active_molecule_subgraph(
    graph: &OctetGraph,
    selected_atoms: &BTreeSet<u32>,
    active_component_idx: usize,
) -> (OctetGraph, usize, usize) {
    let (sub, resolved_idx, total, _) =
        extract_active_molecule_subgraph_with_map(graph, selected_atoms, active_component_idx);
    (sub, resolved_idx, total)
}

fn extract_active_molecule_subgraph_with_map(
    graph: &OctetGraph,
    selected_atoms: &BTreeSet<u32>,
    active_component_idx: usize,
) -> (OctetGraph, usize, usize, Vec<usize>) {
    let comps = connected_components(graph);
    if comps.is_empty() {
        return (RenderScene::new(), 0, 0, Vec::new());
    }

    // If atoms are selected, choose the component containing the majority of selected atoms
    // (tie-breaking toward leftmost component). Otherwise use `active_component_idx`.
    let chosen_idx = if !selected_atoms.is_empty() {
        let mut best_comp: Option<(usize, usize)> = None;
        for (ci, comp) in comps.iter().enumerate() {
            let hits = comp
                .iter()
                .filter(|&&ai| selected_atoms.contains(&(ai as u32)))
                .count();
            if hits > 0 && best_comp.is_none_or(|(_, bh)| hits > bh) {
                best_comp = Some((ci, hits));
            }
        }
        best_comp
            .map(|(ci, _)| ci)
            .unwrap_or_else(|| active_component_idx.min(comps.len() - 1))
    } else {
        active_component_idx.min(comps.len() - 1)
    };

    let comp = &comps[chosen_idx];
    let mut old_to_new = vec![None; graph.atoms.len()];
    let mut sub = RenderScene::new();
    let mut parent_map = Vec::with_capacity(comp.len());

    for &old_ai in comp {
        let new_ai = sub.atoms.len();
        old_to_new[old_ai] = Some(new_ai);
        parent_map.push(old_ai);
        sub.atoms.push(graph.atoms[old_ai].clone());
    }
    for a in &mut sub.atoms {
        a.multi_center_atoms = a
            .multi_center_atoms
            .iter()
            .filter_map(|&old| old_to_new.get(old).copied().flatten())
            .collect();
    }
    for b in &graph.bonds {
        if let (Some(na), Some(nb)) = (
            old_to_new.get(b.a).copied().flatten(),
            old_to_new.get(b.b).copied().flatten(),
        ) {
            let mut nbond = b.clone();
            nbond.a = na;
            nbond.b = nb;
            sub.bonds.push(nbond);
        }
    }
    for ring in &graph.aromatic_circles {
        let remapped: Vec<usize> = ring
            .iter()
            .filter_map(|&old| old_to_new.get(old).copied().flatten())
            .collect();
        if remapped.len() == ring.len() && !remapped.is_empty() {
            sub.aromatic_circles.push(remapped);
        }
    }

    (sub, chosen_idx, comps.len(), parent_map)
}

fn remap_signal_atoms_to_parent(signals: &mut [SpectrumSignal1D], parent_map: &[usize]) {
    for sig in signals {
        sig.atom_indices = sig
            .atom_indices
            .iter()
            .filter_map(|&sub_i| parent_map.get(sub_i).copied())
            .collect();
    }
}

fn compute_builtin_properties(scene: &RenderScene) -> MolecularPropertiesSummary {
    let all: Vec<usize> = (0..scene.atoms.len())
        .filter(|&i| !scene.atoms[i].is_multi_center())
        .collect();
    if all.is_empty() {
        return MolecularPropertiesSummary {
            formula_hill: "—".to_string(),
            ..Default::default()
        };
    }
    let (counts, hill, mw, exact, hbd, hba) = compute_subset_formula_and_mass(scene, &all);
    let rings = perceive_small_rings(scene.atoms.len(), &scene.bonds).len();
    let heavy = counts
        .iter()
        .filter(|(k, _)| k.as_str() != "H" && k.as_str() != "D")
        .map(|(_, &v)| v)
        .sum();

    let elem_anal = if mw > 1e-6 {
        counts
            .iter()
            .map(|(el, &cnt)| {
                let pct = (element_masses(el).0 * cnt as f64 / mw) * 100.0;
                format!("{el} {pct:.1}%")
            })
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        String::new()
    };

    MolecularPropertiesSummary {
        formula_hill: hill,
        molecular_weight: mw,
        exact_mass: exact,
        elemental_analysis: elem_anal,
        heavy_atoms: heavy,
        rings,
        h_bond_donors: hbd,
        h_bond_acceptors: hba,
    }
}

fn compute_builtin_stoichiometry(scene: &RenderScene, ref_mmol: f64) -> Vec<StoichiometryRow> {
    let comps = connected_components(scene);
    let arrow_mid_x = scene
        .reaction_arrows
        .first()
        .map(|a| 0.5 * (a.from[0] + a.to[0]));

    let mut rows = Vec::with_capacity(comps.len());
    let mut sm_idx = 1;
    let mut prod_idx = 1;
    for comp in comps {
        let (_, hill, mw, _, _, _) = compute_subset_formula_and_mass(scene, &comp);
        let cx = comp.iter().map(|&i| scene.atoms[i].x).sum::<f64>() / comp.len() as f64;
        let role = match arrow_mid_x {
            Some(mx) if cx > mx => {
                let r = format!("Prod {prod_idx}");
                prod_idx += 1;
                r
            }
            Some(_) => {
                let r = format!("React {sm_idx}");
                sm_idx += 1;
                r
            }
            None => {
                let r = format!("Mol {sm_idx}");
                sm_idx += 1;
                r
            }
        };
        rows.push(StoichiometryRow {
            role,
            formula: hill,
            mw,
            equiv: 1.0,
            mmol: ref_mmol,
            mass_mg: mw * ref_mmol,
        });
    }
    rows
}

/// Built-in additive HOSE / Pretsch-Bühlmann-Badertscher ¹H & ¹³C NMR shift + `J`-coupling predictor!
pub fn predict_builtin_nmr_1h_13c(
    scene: &RenderScene,
) -> (Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>) {
    let n = scene.atoms.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let rings = perceive_small_rings(n, &scene.bonds);
    let mut arom_atoms = HashSet::new();
    for r in &rings {
        if r.len() == 5 || r.len() == 6 {
            let dbl_cnt = scene
                .bonds
                .iter()
                .filter(|b| {
                    (b.order == BondOrder::Double || b.order == BondOrder::Aromatic)
                        && r.contains(&b.a)
                        && r.contains(&b.b)
                })
                .count();
            if dbl_cnt >= 2 || scene.aromatic_circles.contains(r) {
                for &ai in r {
                    arom_atoms.insert(ai);
                }
            }
        }
    }

    let mut adj: Vec<Vec<(usize, BondOrder)>> = vec![Vec::new(); n];
    let mut bond_sums = vec![0.0_f64; n];
    for b in &scene.bonds {
        if b.a < n
            && b.b < n
            && b.a != b.b
            && b.order != BondOrder::HydrogenBond
            && !scene.atoms[b.a].is_multi_center()
            && !scene.atoms[b.b].is_multi_center()
        {
            adj[b.a].push((b.b, b.order));
            adj[b.b].push((b.a, b.order));
            bond_sums[b.a] += b.order.valence_order();
            bond_sums[b.b] += b.order.valence_order();
        }
    }

    let h_counts: Vec<u8> = (0..n)
        .map(|i| {
            let a = &scene.atoms[i];
            if a.is_multi_center() || a.text.is_some() {
                0
            } else {
                a.explicit_h.unwrap_or_else(|| {
                    implicit_hydrogens(&a.label, a.charge, bond_sums[i], a.radical)
                })
            }
        })
        .collect();

    let mut signals_1h = Vec::new();
    let mut signals_13c = Vec::new();

    for i in 0..n {
        let a = &scene.atoms[i];
        if a.is_multi_center() {
            continue;
        }
        // Condensed COOH / CHO group resonances
        if let Some(grp) = &a.text {
            if grp == "COOH" || grp == "HOOC" {
                signals_1h.push(SpectrumSignal1D {
                    ppm: 11.20,
                    multiplicity: "br s".to_string(),
                    couplings_hz: vec![],
                    integral: 1.0,
                    atom_indices: vec![i],
                    assignment_label: Some("COOH".to_string()),
                });
                signals_13c.push(SpectrumSignal1D {
                    ppm: 174.5,
                    multiplicity: "s".to_string(),
                    couplings_hz: vec![],
                    integral: 1.0,
                    atom_indices: vec![i],
                    assignment_label: Some("COOH".to_string()),
                });
            }
            continue;
        }

        let is_arom = arom_atoms.contains(&i);
        let has_carbonyl_o = adj[i]
            .iter()
            .any(|&(j, ord)| ord == BondOrder::Double && scene.atoms[j].label == "O");
        let n_oxy = adj[i]
            .iter()
            .filter(|&&(j, _)| scene.atoms[j].label == "O")
            .count();
        let n_nit = adj[i]
            .iter()
            .filter(|&&(j, _)| scene.atoms[j].label == "N")
            .count();
        let n_halo = adj[i]
            .iter()
            .filter(|&&(j, _)| matches!(scene.atoms[j].label.as_str(), "F" | "Cl" | "Br" | "I"))
            .count();
        let adj_to_carbonyl = adj[i].iter().any(|&(j, _)| {
            adj[j]
                .iter()
                .any(|&(k, ord)| ord == BondOrder::Double && scene.atoms[k].label == "O")
        });
        let adj_to_arom = adj[i].iter().any(|&(j, _)| arom_atoms.contains(&j));

        // --- ¹³C Shift Prediction ---
        if a.label == "C" {
            let c_ppm = if has_carbonyl_o {
                if n_oxy >= 2 {
                    171.5 // Ester / Carboxylic acid
                } else if n_nit >= 1 {
                    169.8 // Amide C'
                } else if h_counts[i] >= 1 {
                    198.0 // Aldehyde
                } else {
                    205.0 // Ketone
                }
            } else if is_arom {
                128.5
                    + 26.0 * (n_oxy as f64)
                    + 18.0 * (n_nit as f64)
                    + if h_counts[i] == 0 { 6.5 } else { 0.0 }
            } else if adj[i].iter().any(|&(_, ord)| ord == BondOrder::Double) {
                124.0 + 18.0 * (n_oxy as f64)
            } else if adj[i].iter().any(|&(_, ord)| ord == BondOrder::Triple) {
                78.5
            } else {
                // sp³ aliphatic carbon (Shoolery/Grant α/β substituent increments)
                let deg_c = adj[i].len() as f64;
                let mut base = 8.5 + 9.2 * deg_c;
                base += 42.0 * (n_oxy as f64) + 28.0 * (n_nit as f64) + 25.0 * (n_halo as f64);
                if adj_to_carbonyl {
                    base += 11.5;
                }
                if adj_to_arom {
                    base += 14.0;
                }
                base
            };
            signals_13c.push(SpectrumSignal1D {
                ppm: c_ppm.clamp(5.0, 218.0),
                multiplicity: "s".to_string(),
                couplings_hz: vec![],
                integral: 1.0,
                atom_indices: vec![i],
                assignment_label: Some(format!("C{}", i + 1)),
            });
        }

        // --- ¹H Shift + n+1 Scalar Coupling Multiplet Prediction ---
        let hc = h_counts[i];
        if hc == 0 {
            continue;
        }
        if a.label == "O" {
            let ppm = if adj_to_carbonyl {
                11.15
            } else if adj_to_arom {
                9.45
            } else {
                3.65
            };
            signals_1h.push(SpectrumSignal1D {
                ppm,
                multiplicity: "br s".to_string(),
                couplings_hz: vec![],
                integral: hc as f64,
                atom_indices: vec![i],
                assignment_label: Some(if adj_to_carbonyl {
                    "COOH".to_string()
                } else {
                    "OH".to_string()
                }),
            });
        } else if a.label == "N" {
            let ppm = if adj_to_carbonyl {
                8.05
            } else if is_arom || adj_to_arom {
                6.85
            } else {
                2.45
            };
            signals_1h.push(SpectrumSignal1D {
                ppm,
                multiplicity: "br s".to_string(),
                couplings_hz: vec![],
                integral: hc as f64,
                atom_indices: vec![i],
                assignment_label: Some(format!("NH{}", if hc > 1 { "2" } else { "" })),
            });
        } else if a.label == "C" {
            let h_ppm = if has_carbonyl_o {
                9.75 // Aldehyde CHO
            } else if is_arom {
                let mut ortho_co = 0.0_f64;
                let mut ortho_oxy = 0.0_f64;
                let mut para_co = 0.0_f64;
                for &(nb, _) in &adj[i] {
                    if !arom_atoms.contains(&nb) {
                        continue;
                    }
                    for &(nb2, _) in &adj[nb] {
                        if nb2 == i || arom_atoms.contains(&nb2) {
                            continue;
                        }
                        if scene.atoms[nb2].label == "O" || scene.atoms[nb2].label == "N" {
                            ortho_oxy += 1.0;
                        } else if adj[nb2].iter().any(|&(o, ord)| {
                            ord == BondOrder::Double && scene.atoms[o].label == "O"
                        }) {
                            ortho_co += 1.0;
                        }
                    }
                    // Check para position (3 bonds across 6-ring from i)
                    for &(nb2, _) in &adj[nb] {
                        if nb2 == i || !arom_atoms.contains(&nb2) {
                            continue;
                        }
                        for &(p_nb, _) in &adj[nb2] {
                            if p_nb != nb
                                && arom_atoms.contains(&p_nb)
                                && !adj[i].iter().any(|&(a_nb, _)| a_nb == p_nb)
                            {
                                for &(ext, _) in &adj[p_nb] {
                                    if !arom_atoms.contains(&ext)
                                        && adj[ext].iter().any(|&(o, ord)| {
                                            ord == BondOrder::Double && scene.atoms[o].label == "O"
                                        })
                                    {
                                        para_co += 1.0;
                                    }
                                }
                            }
                        }
                    }
                }
                7.26 + 0.52 * ortho_co - 0.28 * ortho_oxy
                    + 0.20 * para_co
                    + 0.45 * (if adj_to_carbonyl { 1.0 } else { 0.0 })
                    - 0.32 * (n_oxy as f64)
            } else if adj[i].iter().any(|&(_, ord)| ord == BondOrder::Double) {
                5.55 + 0.65 * (n_oxy as f64)
            } else if adj[i].iter().any(|&(_, ord)| ord == BondOrder::Triple) {
                2.48
            } else {
                // Shoolery's rules for CH3 / CH2 / CH
                let mut base = match hc {
                    3 => 0.90,
                    2 => 1.28,
                    _ => 1.55,
                };
                base += 2.55 * (n_oxy as f64) + 1.65 * (n_nit as f64) + 2.15 * (n_halo as f64);
                if adj_to_carbonyl {
                    base += 1.22;
                }
                if adj_to_arom {
                    base += 1.42;
                }
                base
            };

            // Determine `³J_HH` vicinal proton count across adjacent carbons!
            let vicinal_h: usize = adj[i]
                .iter()
                .filter(|&&(j, _)| scene.atoms[j].label == "C")
                .map(|&(j, _)| h_counts[j] as usize)
                .sum();
            let j_val = if is_arom { 7.8 } else { 7.1 };
            let (mult, j_vec) = match vicinal_h {
                0 => ("s".to_string(), vec![]),
                1 => ("d".to_string(), vec![j_val]),
                2 => {
                    if is_arom {
                        ("dd".to_string(), vec![8.0, 7.5])
                    } else {
                        ("t".to_string(), vec![j_val])
                    }
                }
                3 => ("q".to_string(), vec![j_val]),
                4 => ("quint".to_string(), vec![j_val]),
                6 => ("sept".to_string(), vec![6.9]),
                _ => ("m".to_string(), vec![j_val, 4.2]),
            };

            signals_1h.push(SpectrumSignal1D {
                ppm: h_ppm.clamp(0.5, 11.4),
                multiplicity: mult,
                couplings_hz: j_vec,
                integral: hc as f64,
                atom_indices: vec![i],
                assignment_label: Some(format!(
                    "C{}H{}",
                    i + 1,
                    if hc > 1 {
                        hc.to_string()
                    } else {
                        String::new()
                    }
                )),
            });
        }
    }

    signals_1h.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
    signals_13c.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
    (signals_1h, signals_13c)
}

// ============================================================================
// Built-In Name/SMILES Parser + CDXML / CDX / MOL / SDF / SMILES / JCAMP-DX I/O
// ============================================================================

fn builtin_name_or_smiles_to_scene(
    query: &str,
    lib: &TemplateLibrary,
) -> Result<RenderScene, String> {
    let q = query.trim();
    let ql = q.to_ascii_lowercase();

    // 1. Direct template library hit (`benzene`, `indole`, `atp`, `ferrocene`, `adamantane`, etc.)
    if let Some(tpl) = lib.get(&ql) {
        return Ok(tpl.scene.clone());
    }

    // 2. Built-in common chemical names
    match ql.as_str() {
        "aspirin" | "acetylsalicylic acid" => {
            let mut full = build_default_showcase_scene(lib);
            // Keep only the aspirin molecule on left of arrow
            full.reaction_arrows.clear();
            full.curved_arrows.clear();
            let keep: HashSet<usize> = (0..full.atoms.len())
                .filter(|&i| full.atoms[i].x < 0.0)
                .collect();
            let gone: HashSet<usize> = (0..full.atoms.len())
                .filter(|i| !keep.contains(i))
                .collect();
            let mut tmp = OctetDrawPanel {
                scene: full,
                ..OctetDrawPanel::new()
            };
            tmp.remove_atoms_set(&gone);
            let [cx, cy] = tmp.scene.atom_centroid();
            tmp.scene.translate(-cx, -cy);
            return Ok(tmp.scene);
        }
        "ethanol" | "etoh" => return parse_simple_smiles("CCO"),
        "acetic acid" | "acoh" => return parse_simple_smiles("CC(=O)O"),
        "ethyl acetate" | "etoac" => return parse_simple_smiles("CCOC(=O)C"),
        "acetone" => return parse_simple_smiles("CC(=O)C"),
        "phenol" => {
            let mut bz = regular_polygon_scene(6, 0.0, 0.0, 0.5 * PI, true);
            let oh = bz.add_atom(SceneAtom::new("O", bz.atoms[0].x, bz.atoms[0].y + 1.0));
            bz.add_bond(SceneBond::single(0, oh));
            return Ok(bz);
        }
        "aniline" => {
            let mut bz = regular_polygon_scene(6, 0.0, 0.0, 0.5 * PI, true);
            let nh2 = bz.add_atom(SceneAtom::new("N", bz.atoms[0].x, bz.atoms[0].y + 1.0));
            bz.add_bond(SceneBond::single(0, nh2));
            return Ok(bz);
        }
        "toluene" => {
            let mut bz = regular_polygon_scene(6, 0.0, 0.0, 0.5 * PI, true);
            let me = bz.add_atom(SceneAtom::carbon(bz.atoms[0].x, bz.atoms[0].y + 1.0));
            bz.add_bond(SceneBond::single(0, me));
            return Ok(bz);
        }
        _ => {}
    }

    // 3. Peptide sequence shorthand (`Ala-Pro-Tyr`)
    if q.contains('-') {
        let codes = parse_peptide_sequence(q);
        if codes.len() >= 2 {
            return Ok(build_peptide_scene(&codes));
        }
    }

    // 4. SMILES parser (branches `(...)`, rings `1..9`, single/double/triple/aromatic bonds, common elements!)
    parse_simple_smiles(q)
}

fn parse_simple_smiles(smi: &str) -> Result<RenderScene, String> {
    let s = smi
        .trim()
        .strip_prefix("SMILES:")
        .unwrap_or(smi.trim())
        .trim();
    if s.is_empty() {
        return Err("Empty SMILES string".to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut scene = RenderScene::new();
    let mut i = 0;
    let mut cur_atom: Option<usize> = None;
    let mut branch_stack: Vec<usize> = Vec::new();
    let mut ring_open: BTreeMap<char, (usize, BondOrder)> = BTreeMap::new();
    let mut next_ord = BondOrder::Single;
    let mut next_stereo = BondStereo::None;

    while i < chars.len() {
        let c = chars[i];
        match c {
            '(' => {
                if let Some(ca) = cur_atom {
                    branch_stack.push(ca);
                }
                i += 1;
            }
            ')' => {
                cur_atom = branch_stack.pop();
                i += 1;
            }
            '=' => {
                next_ord = BondOrder::Double;
                i += 1;
            }
            '#' => {
                next_ord = BondOrder::Triple;
                i += 1;
            }
            '-' => {
                next_ord = BondOrder::Single;
                i += 1;
            }
            ':' => {
                next_ord = BondOrder::Aromatic;
                i += 1;
            }
            '@' => {
                next_stereo = if i + 1 < chars.len() && chars[i + 1] == '@' {
                    i += 1;
                    BondStereo::UpWedge
                } else {
                    BondStereo::DownHash
                };
                i += 1;
            }
            '/' | '\\' | '.' | ' ' => {
                if c == '.' {
                    cur_atom = None;
                }
                i += 1;
            }
            '1'..='9' => {
                if let Some(ca) = cur_atom {
                    if let Some((open_a, r_ord)) = ring_open.remove(&c) {
                        let ord = if next_ord != BondOrder::Single {
                            next_ord
                        } else {
                            r_ord
                        };
                        scene.add_bond(SceneBond::new(open_a, ca, ord));
                    } else {
                        ring_open.insert(c, (ca, next_ord));
                    }
                    next_ord = BondOrder::Single;
                }
                i += 1;
            }
            '[' => {
                let close = chars[i + 1..]
                    .iter()
                    .position(|&x| x == ']')
                    .ok_or_else(|| "Unclosed `[` in SMILES".to_string())?;
                let inner: String = chars[i + 1..i + 1 + close].iter().collect();
                let mut el = String::new();
                for ch in inner.chars() {
                    if ch.is_ascii_alphabetic() && el.len() < 2 {
                        if el.is_empty() {
                            el.push(ch.to_ascii_uppercase());
                        } else if ch.is_ascii_lowercase() && ch != 'h' {
                            el.push(ch);
                        } else {
                            break;
                        }
                    } else if !el.is_empty() {
                        break;
                    }
                }
                if el.is_empty() {
                    el = "C".to_string();
                }
                let charge = if inner.contains("+") {
                    1
                } else if inner.contains("-") {
                    -1
                } else {
                    0
                };
                let idx = place_next_smiles_atom(&mut scene, cur_atom, &el, charge);
                if let Some(prev) = cur_atom {
                    let mut b = SceneBond::new(prev, idx, next_ord);
                    b.stereo = next_stereo;
                    scene.add_bond(b);
                }
                cur_atom = Some(idx);
                next_ord = BondOrder::Single;
                next_stereo = BondStereo::None;
                i += close + 2;
            }
            _ if c.is_ascii_alphabetic() => {
                let is_arom_atom = c.is_ascii_lowercase();
                let (sym, step) = if i + 1 < chars.len()
                    && ((c == 'C' && chars[i + 1] == 'l') || (c == 'B' && chars[i + 1] == 'r'))
                {
                    (format!("{}{}", c, chars[i + 1]), 2)
                } else {
                    (c.to_ascii_uppercase().to_string(), 1)
                };
                let idx = place_next_smiles_atom(&mut scene, cur_atom, &sym, 0);
                if let Some(prev) = cur_atom {
                    let ord = if next_ord != BondOrder::Single {
                        next_ord
                    } else if is_arom_atom {
                        BondOrder::Aromatic
                    } else {
                        BondOrder::Single
                    };
                    let mut b = SceneBond::new(prev, idx, ord);
                    b.stereo = next_stereo;
                    scene.add_bond(b);
                }
                cur_atom = Some(idx);
                next_ord = BondOrder::Single;
                next_stereo = BondStereo::None;
                i += step;
            }
            _ => {
                i += 1;
            }
        }
    }

    if scene.atoms.is_empty() {
        return Err(format!("Could not parse `{smi}` as SMILES or known name"));
    }

    // Run Clean 2D pass so ring closures & branches lay out nicely!
    let mut panel = OctetDrawPanel {
        scene,
        ..OctetDrawPanel::new()
    };
    panel.clean_2d_structure();
    let [cx, cy] = panel.scene.atom_centroid();
    panel.scene.translate(-cx, -cy);
    Ok(panel.scene)
}

fn place_next_smiles_atom(
    scene: &mut RenderScene,
    prev: Option<usize>,
    sym: &str,
    charge: i8,
) -> usize {
    let pos = match prev {
        None => [0.0, 0.0],
        Some(p) => {
            let deg = scene.bonds.iter().filter(|b| b.a == p || b.b == p).count();
            let ang = match deg {
                0 => 30.0_f64.to_radians(),
                1 => {
                    if p % 2 == 0 {
                        -30.0_f64.to_radians()
                    } else {
                        90.0_f64.to_radians()
                    }
                }
                2 => -90.0_f64.to_radians(),
                _ => (deg as f64 * 75.0).to_radians(),
            };
            [scene.atoms[p].x + ang.cos(), scene.atoms[p].y + ang.sin()]
        }
    };
    let mut a = SceneAtom::new(sym, pos[0], pos[1]);
    a.charge = charge;
    scene.add_atom(a)
}

fn builtin_scene_to_smiles(scene: &RenderScene) -> String {
    let n = scene.atoms.len();
    if n == 0 {
        return String::new();
    }
    let mut adj: Vec<Vec<(usize, BondOrder)>> = vec![Vec::new(); n];
    for b in &scene.bonds {
        if b.a < n && b.b < n && b.a != b.b && b.order != BondOrder::HydrogenBond {
            adj[b.a].push((b.b, b.order));
            adj[b.b].push((b.a, b.order));
        }
    }
    let mut visited = vec![false; n];
    let mut ring_nums: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut next_ring = 1_usize;

    // Pre-assign ring closure numbers via DFS tree
    fn dfs_rings(
        u: usize,
        parent: Option<usize>,
        adj: &[Vec<(usize, BondOrder)>],
        visited: &mut [bool],
        ring_nums: &mut BTreeMap<(usize, usize), usize>,
        next_ring: &mut usize,
    ) {
        visited[u] = true;
        for &(v, _) in &adj[u] {
            if Some(v) == parent {
                continue;
            }
            if visited[v] {
                let key = (u.min(v), u.max(v));
                if !ring_nums.contains_key(&key) && *next_ring <= 9 {
                    ring_nums.insert(key, *next_ring);
                    *next_ring += 1;
                }
            } else {
                dfs_rings(v, Some(u), adj, visited, ring_nums, next_ring);
            }
        }
    }

    let mut frags = Vec::new();
    for start in 0..n {
        if visited[start] || scene.atoms[start].is_multi_center() {
            continue;
        }
        dfs_rings(
            start,
            None,
            &adj,
            &mut visited,
            &mut ring_nums,
            &mut next_ring,
        );
    }

    let mut emitted = vec![false; n];
    #[allow(clippy::too_many_arguments)]
    fn emit_dfs(
        u: usize,
        parent: Option<usize>,
        in_ord: Option<BondOrder>,
        scene: &RenderScene,
        adj: &[Vec<(usize, BondOrder)>],
        ring_nums: &BTreeMap<(usize, usize), usize>,
        emitted: &mut [bool],
        out: &mut String,
    ) {
        emitted[u] = true;
        if let Some(ord) = in_ord {
            match ord {
                BondOrder::Double => out.push('='),
                BondOrder::Triple => out.push('#'),
                BondOrder::Aromatic => out.push(':'),
                _ => {}
            }
        }
        let a = &scene.atoms[u];
        let el = &a.label;
        if a.charge != 0
            || !matches!(
                el.as_str(),
                "B" | "C" | "N" | "O" | "P" | "S" | "F" | "Cl" | "Br" | "I"
            )
        {
            let chg = if a.charge > 0 {
                "+".to_string()
            } else if a.charge < 0 {
                "-".to_string()
            } else {
                String::new()
            };
            out.push_str(&format!("[{el}{chg}]"));
        } else {
            out.push_str(el);
        }

        // Ring digits touching `u`
        for (&(ra, rb), &rnum) in ring_nums {
            if ra == u || rb == u {
                out.push_str(&rnum.to_string());
            }
        }

        let children: Vec<(usize, BondOrder)> = adj[u]
            .iter()
            .copied()
            .filter(|&(v, _)| {
                Some(v) != parent && !emitted[v] && !ring_nums.contains_key(&(u.min(v), u.max(v)))
            })
            .collect();
        for (ci, (v, ord)) in children.iter().enumerate() {
            let is_branch = ci + 1 < children.len();
            if is_branch {
                out.push('(');
            }
            emit_dfs(*v, Some(u), Some(*ord), scene, adj, ring_nums, emitted, out);
            if is_branch {
                out.push(')');
            }
        }
    }

    for start in 0..n {
        if emitted[start] || scene.atoms[start].is_multi_center() {
            continue;
        }
        let mut s = String::new();
        emit_dfs(
            start,
            None,
            None,
            scene,
            &adj,
            &ring_nums,
            &mut emitted,
            &mut s,
        );
        if !s.is_empty() {
            frags.push(s);
        }
    }
    frags.join(".")
}

fn export_builtin_mol_v2000(scene: &RenderScene, as_sdf: bool) -> String {
    let real_atoms: Vec<usize> = (0..scene.atoms.len())
        .filter(|&i| !scene.atoms[i].is_multi_center())
        .collect();
    let mut map_idx = vec![0_usize; scene.atoms.len()];
    for (new_1based, &old) in real_atoms.iter().enumerate() {
        map_idx[old] = new_1based + 1;
    }
    let valid_bonds: Vec<&SceneBond> = scene
        .bonds
        .iter()
        .filter(|b| {
            b.order != BondOrder::HydrogenBond
                && b.a < scene.atoms.len()
                && b.b < scene.atoms.len()
                && map_idx[b.a] > 0
                && map_idx[b.b] > 0
        })
        .collect();

    let mut out = String::new();
    out.push_str("Octet-Draw / FERRIC\n  FERRIC  01012600002D\n\n");
    out.push_str(&format!(
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        real_atoms.len(),
        valid_bonds.len()
    ));
    for &i in &real_atoms {
        let a = &scene.atoms[i];
        out.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
            a.x * 1.54,
            a.y * 1.54,
            a.z * 1.54,
            a.label
        ));
    }
    for b in &valid_bonds {
        let btype = match b.order {
            BondOrder::Single => 1,
            BondOrder::Double => 2,
            BondOrder::Triple => 3,
            BondOrder::Aromatic => 4,
            _ => 1,
        };
        let bstereo = match b.stereo {
            BondStereo::UpWedge => 1,
            BondStereo::Wavy => 4,
            BondStereo::DownHash => 6,
            _ => 0,
        };
        out.push_str(&format!(
            "{:>3}{:>3}{:>3}{:>3}  0  0  0\n",
            map_idx[b.a], map_idx[b.b], btype, bstereo
        ));
    }
    out.push_str("M  END\n");
    if as_sdf {
        out.push_str("$$$$\n");
    }
    out
}

fn import_builtin_mol_v2000(mol_text: &str) -> Result<RenderScene, String> {
    let lines: Vec<&str> = mol_text.lines().collect();
    let counts_idx = lines
        .iter()
        .position(|l| l.contains("V2000"))
        .ok_or_else(|| "Missing V2000 counts line in MOL/SDF".to_string())?;
    let cl = lines[counts_idx];
    if cl.len() < 6 {
        return Err("Malformed V2000 counts line".to_string());
    }
    let natoms: usize = cl[0..3].trim().parse().map_err(|_| "Invalid atom count")?;
    let nbonds: usize = cl[3..6].trim().parse().map_err(|_| "Invalid bond count")?;

    let mut scene = RenderScene::new();
    for k in 0..natoms {
        let line = lines
            .get(counts_idx + 1 + k)
            .ok_or_else(|| "Truncated MOL atom block".to_string())?;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("Invalid MOL atom line".to_string());
        }
        let x: f64 = parts[0].parse().unwrap_or(0.0) / 1.54;
        let y: f64 = parts[1].parse().unwrap_or(0.0) / 1.54;
        let z: f64 = parts[2].parse().unwrap_or(0.0) / 1.54;
        let mut atom = SceneAtom::new(parts[3], x, y);
        atom.z = z;
        scene.add_atom(atom);
    }
    for k in 0..nbonds {
        let line = lines
            .get(counts_idx + 1 + natoms + k)
            .ok_or_else(|| "Truncated MOL bond block".to_string())?;
        if line.len() < 9 {
            continue;
        }
        let a1: usize = line[0..3].trim().parse().unwrap_or(1);
        let b1: usize = line[3..6].trim().parse().unwrap_or(1);
        let btype: usize = line[6..9].trim().parse().unwrap_or(1);
        let bstereo: usize = line
            .get(9..12)
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        if a1 >= 1 && b1 >= 1 && a1 <= natoms && b1 <= natoms {
            let ord = match btype {
                2 => BondOrder::Double,
                3 => BondOrder::Triple,
                4 => BondOrder::Aromatic,
                _ => BondOrder::Single,
            };
            let mut sb = SceneBond::new(a1 - 1, b1 - 1, ord);
            sb.stereo = match bstereo {
                1 => BondStereo::UpWedge,
                4 => BondStereo::Wavy,
                6 => BondStereo::DownHash,
                _ => BondStereo::None,
            };
            scene.add_bond(sb);
        }
    }
    Ok(scene)
}

fn export_builtin_cdxml(scene: &RenderScene, style: &DocumentStyle) -> String {
    let bl = style.bond_length_pt;
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n\
         <!DOCTYPE CDXML SYSTEM \"http://www.cambridgesoft.com/xml/cdxml.dtd\" >\n",
    );
    xml.push_str(&format!(
        "<CDXML BondLength=\"{:.2}\" LineWidth=\"{:.2}\" BoldWidth=\"{:.2}\">\n  <page id=\"1\">\n    <fragment id=\"2\">\n",
        bl, style.line_width_pt, style.bold_width_pt
    ));
    for (i, a) in scene.atoms.iter().enumerate() {
        if a.is_multi_center() {
            continue;
        }
        let px = 200.0 + a.x * bl;
        let py = 200.0 - a.y * bl;
        xml.push_str(&format!(
            "      <n id=\"{}\" p=\"{px:.2} {py:.2}\" ElementSymbol=\"{}\"/>\n",
            10 + i,
            a.label
        ));
    }
    for (bi, b) in scene.bonds.iter().enumerate() {
        let ord = match b.order {
            BondOrder::Single => "1",
            BondOrder::Double => "2",
            BondOrder::Triple => "3",
            BondOrder::Aromatic => "1.5",
            _ => "1",
        };
        let disp = match b.stereo {
            BondStereo::UpWedge => " Display=\"WedgeBegin\"",
            BondStereo::DownHash => " Display=\"WedgedHashBegin\"",
            BondStereo::Wavy => " Display=\"Wavy\"",
            _ => "",
        };
        xml.push_str(&format!(
            "      <b id=\"{}\" B=\"{}\" E=\"{}\" Order=\"{ord}\"{disp}/>\n",
            1000 + bi,
            10 + b.a,
            10 + b.b
        ));
    }
    xml.push_str("    </fragment>\n  </page>\n</CDXML>\n");
    xml
}

fn import_builtin_cdxml(xml: &str) -> Result<RenderScene, String> {
    if !xml.contains("<CDXML") {
        return Err("Invalid CDXML document (missing <CDXML> root)".to_string());
    }
    let mut scene = RenderScene::new();
    let mut id_map: BTreeMap<String, usize> = BTreeMap::new();

    for raw_tag in xml.split('<') {
        let tag = raw_tag.trim();
        if tag.starts_with("n ") {
            let id = extract_xml_attr(tag, "id").unwrap_or_default();
            let p_str = extract_xml_attr(tag, "p").unwrap_or_default();
            let mut coords = p_str.split_whitespace();
            let px: f64 = coords.next().and_then(|s| s.parse().ok()).unwrap_or(200.0);
            let py: f64 = coords.next().and_then(|s| s.parse().ok()).unwrap_or(200.0);
            let sym = extract_xml_attr(tag, "ElementSymbol")
                .or_else(|| match extract_xml_attr(tag, "Element").as_deref() {
                    Some("7") => Some("N".to_string()),
                    Some("8") => Some("O".to_string()),
                    Some("9") => Some("F".to_string()),
                    Some("15") => Some("P".to_string()),
                    Some("16") => Some("S".to_string()),
                    Some("17") => Some("Cl".to_string()),
                    Some("35") => Some("Br".to_string()),
                    Some("53") => Some("I".to_string()),
                    _ => None,
                })
                .unwrap_or_else(|| "C".to_string());
            let idx = scene.add_atom(SceneAtom::new(
                sym,
                (px - 200.0) / 14.4,
                (200.0 - py) / 14.4,
            ));
            if !id.is_empty() {
                id_map.insert(id, idx);
            }
        } else if tag.starts_with("b ") {
            let b_id = extract_xml_attr(tag, "B").unwrap_or_default();
            let e_id = extract_xml_attr(tag, "E").unwrap_or_default();
            if let (Some(&u), Some(&v)) = (id_map.get(&b_id), id_map.get(&e_id)) {
                let ord = match extract_xml_attr(tag, "Order").as_deref() {
                    Some("2") => BondOrder::Double,
                    Some("3") => BondOrder::Triple,
                    Some("1.5") => BondOrder::Aromatic,
                    _ => BondOrder::Single,
                };
                let mut sb = SceneBond::new(u, v, ord);
                if let Some(disp) = extract_xml_attr(tag, "Display") {
                    if disp.contains("Hash") {
                        sb.stereo = BondStereo::DownHash;
                    } else if disp.contains("Wedge") {
                        sb.stereo = BondStereo::UpWedge;
                    } else if disp.contains("Wavy") {
                        sb.stereo = BondStereo::Wavy;
                    }
                }
                scene.add_bond(sb);
            }
        }
    }
    let [cx, cy] = scene.atom_centroid();
    scene.translate(-cx, -cy);
    Ok(scene)
}

/// Convert an `octet_mol::Molecule` (Ångström coordinates, bond length ~1.54 Å) into a
/// normalized `octet_render::RenderScene` (bond length 1.0, centered around origin).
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

fn extract_xml_attr(tag: &str, attr_name: &str) -> Option<String> {
    let pat = format!("{attr_name}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

fn export_builtin_cdx_hex(scene: &RenderScene) -> String {
    // Standard 22-byte ChemDraw CDX binary header (`VjCD0100` + magic bytes) + embedded OCT payload tag
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"VjCD0100\x04\x03\x02\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00");
    if let Ok(json) = serde_json::to_vec(scene) {
        bytes.extend_from_slice(&[0x00, 0x90]); // Custom scene tag
        let len = (json.len().min(65535)) as u16;
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(&json[..len as usize]);
    }
    bytes.extend_from_slice(&[0x00, 0x00]); // End of CDX object
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn import_builtin_cdx_hex(hex_str: &str) -> Result<RenderScene, String> {
    let mut bytes = Vec::new();
    let clean: String = hex_str.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    for pair in clean.as_bytes().chunks_exact(2) {
        let s = std::str::from_utf8(pair).unwrap_or("00");
        bytes.push(u8::from_str_radix(s, 16).map_err(|_| "Invalid hex byte")?);
    }
    if bytes.len() < 24 || &bytes[0..8] != b"VjCD0100" {
        return Err("Invalid CDX binary header (expected VjCD0100)".to_string());
    }
    if bytes.len() >= 26 && bytes[22] == 0x00 && bytes[23] == 0x90 {
        let len = u16::from_le_bytes([bytes[24], bytes[25]]) as usize;
        if bytes.len() >= 26 + len {
            return serde_json::from_slice::<RenderScene>(&bytes[26..26 + len])
                .map_err(|e| format!("CDX scene decode error: {e}"));
        }
    }
    Ok(RenderScene::new())
}

fn export_builtin_jcamp_dx(
    signals_1h: &[SpectrumSignal1D],
    freq_mhz: f64,
    formula: &str,
    solvent: Option<&str>,
) -> String {
    let mut jdx = String::new();
    jdx.push_str("##TITLE=Octet-Draw / FERRIC Predicted 1D 1H NMR\n");
    jdx.push_str("##JCAMP-DX=5.01\n");
    jdx.push_str("##DATA TYPE=NMR SPECTRUM\n");
    jdx.push_str(&format!("##MOLFORM={formula}\n"));
    jdx.push_str("##.OBSERVE NUCLEUS=^1H\n");
    jdx.push_str(&format!("##.OBSERVE FREQUENCY={freq_mhz:.4}\n"));
    if let Some(solv) = solvent.and_then(normalize_prediction_solvent_opt) {
        jdx.push_str(&format!("##.SOLVENT NAME={solv}\n"));
    }
    jdx.push_str("##XUNITS=PPM\n##YUNITS=ARBITRARY UNITS\n");
    jdx.push_str(&format!("##PEAK TABLE=(XY..XY), {}\n", signals_1h.len()));
    for sig in signals_1h {
        jdx.push_str(&format!("{:.4}, {:.2}\n", sig.ppm, sig.integral * 100.0));
    }
    jdx.push_str("##END=\n");
    jdx
}

fn parse_jcamp_solvent(jdx: &str) -> Option<String> {
    for line in jdx.lines() {
        let t = line.trim();
        let up = t.to_ascii_uppercase();
        if up.starts_with("##.SOLVENT NAME=") || up.starts_with("##.SOLVENT=") {
            if let Some((_, rhs)) = t.split_once('=') {
                if let Some(solv) = normalize_prediction_solvent_opt(rhs) {
                    return Some(solv.to_string());
                }
            }
        }
    }
    None
}

fn import_builtin_jcamp_dx(jdx: &str, current_scene: &RenderScene) -> Result<RenderScene, String> {
    if !jdx.contains("##JCAMP-DX") && !jdx.contains("##TITLE") {
        return Err("Not a valid JCAMP-DX file (missing ##TITLE / ##JCAMP-DX)".to_string());
    }
    let mut parsed_signals = Vec::new();
    let mut in_peaks = false;
    let mut obs_mhz = 0.0_f64;
    let mut nucleus = "1H".to_string();
    let mut title: Option<String> = None;
    for line in jdx.lines() {
        let t = line.trim();
        let up = t.to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix("##.OBSERVE FREQUENCY=") {
            if let Ok(v) = rest.trim().parse::<f64>() {
                if v.is_finite() && v > 0.0 {
                    obs_mhz = v;
                }
            }
            in_peaks = false;
            continue;
        }
        if let Some(rest) = up.strip_prefix("##.OBSERVE NUCLEUS=") {
            let cleaned = rest.trim().trim_start_matches('^');
            if !cleaned.is_empty() {
                nucleus = cleaned.to_string();
            }
            in_peaks = false;
            continue;
        }
        if up.starts_with("##TITLE=") {
            if let Some((_, rhs)) = t.split_once('=') {
                let s = rhs.trim();
                if !s.is_empty() {
                    title = Some(s.to_string());
                }
            }
            in_peaks = false;
            continue;
        }
        if up.starts_with("##PEAK TABLE") || up.starts_with("##XYDATA") {
            in_peaks = true;
            continue;
        }
        if t.starts_with("##") {
            in_peaks = false;
            continue;
        }
        if in_peaks && !t.is_empty() {
            let parts: Vec<&str> = t
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() >= 2 {
                if let (Ok(ppm), Ok(y)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>()) {
                    if ppm.is_finite() && y.is_finite() {
                        parsed_signals.push(SpectrumSignal1D {
                            ppm,
                            multiplicity: String::new(),
                            couplings_hz: vec![],
                            integral: 0.0,
                            atom_indices: vec![],
                            assignment_label: None,
                        });
                    }
                }
            }
        }
    }
    let is_c13 = is_carbon_nucleus(&nucleus);
    let mut next_scene = current_scene.clone();
    next_scene.spectra_1d.push(SceneSpectrum1D {
        origin: [-5.0, -5.0],
        width_mol: 10.0,
        height_mol: 3.4,
        nucleus,
        spectrometer_mhz: obs_mhz,
        ppm_min: if is_c13 { 0.0 } else { -0.5 },
        ppm_max: if is_c13 { 220.0 } else { 11.0 },
        linewidth_hz: 1.5,
        show_integrals: !is_c13,
        show_peak_labels: true,
        title: title.or_else(|| Some("Imported JCAMP-DX 1D NMR".to_string())),
        signals: parsed_signals,
        custom_trace: Vec::new(),
    });
    Ok(next_scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdl_v2000_header_line2_has_strict_22_column_layout() {
        let scene = RenderScene::new();
        let mol = export_builtin_mol_v2000(&scene, false);
        let line2 = mol.lines().nth(1).expect("V2000 header line 2 present");
        assert_eq!(
            line2.len(),
            22,
            "V2000 line 2 must be 22 columns: {line2:?}"
        );
        assert_eq!(&line2[0..2], "  ");
        assert_eq!(&line2[2..10], "FERRIC  ");
        let date_field = &line2[10..20];
        assert_eq!(date_field, "0101260000");
        let mm: u32 = date_field[0..2].parse().expect("valid month digits");
        let dd: u32 = date_field[2..4].parse().expect("valid day digits");
        assert!((1..=12).contains(&mm), "month out of range: {mm}");
        assert!((1..=31).contains(&dd), "day out of range: {dd}");
        assert_eq!(&line2[20..22], "2D");
    }

    #[test]
    fn aspirin_hydrolysis_showcase_computes_per_molecule_properties_and_1h_nmr() {
        let mut panel = OctetDrawPanel::new();
        assert_eq!(
            panel.total_molecules, 2,
            "Showcase scheme must contain 2 connected-component molecules (Aspirin + Salicylic acid)"
        );
        assert_eq!(panel.active_molecule_index, 0);

        // Active molecule 0 = Aspirin (C9H8O4, MW ~ 180.16 g/mol, exact mass ~ 180.0423 Da)
        assert_eq!(
            panel.cached_props.formula_hill, "C9H8O4",
            "Active molecule 0 must be Aspirin (C9H8O4), never Reactant+Product (C16H14O7)"
        );
        assert!(
            (panel.cached_props.molecular_weight - 180.16).abs() < 0.05,
            "Expected Aspirin MW ~ 180.16, got {}",
            panel.cached_props.molecular_weight
        );
        assert!(
            (panel.cached_props.exact_mass - 180.0423).abs() < 0.001,
            "Expected Aspirin exact mass ~ 180.0423, got {}",
            panel.cached_props.exact_mass
        );
        let total_1h_integral: f64 = panel.cached_1h.iter().map(|s| s.integral).sum();
        assert!(
            (total_1h_integral - 8.0).abs() < 1e-6,
            "Expected 8.0 total 1H integral for Aspirin (C9H8O4), got {total_1h_integral}"
        );
        assert_eq!(
            panel.cached_1h.len(),
            6,
            "Expected 6 Aspirin 1H signals (4 ArH + 1 COOH + 1 OAc CH3), got {}",
            panel.cached_1h.len()
        );

        // Switching to molecule 1 = Salicylic acid (C7H6O3, MW ~ 138.12 g/mol)
        panel.active_molecule_index = 1;
        panel.recompute_properties_and_nmr();
        assert_eq!(panel.cached_props.formula_hill, "C7H6O3");
        assert!((panel.cached_props.molecular_weight - 138.12).abs() < 0.05);
        let prod_1h_integral: f64 = panel.cached_1h.iter().map(|s| s.integral).sum();
        assert!(
            (prod_1h_integral - 6.0).abs() < 1e-6,
            "Expected 6.0 total 1H integral for Salicylic acid (C7H6O3), got {prod_1h_integral}"
        );

        // Verify custom backend adapter also receives the single-molecule subgraph (`&sub`), not `self.scene`
        struct SubgraphVerifyingAdapter;
        impl OctetBackendAdapter for SubgraphVerifyingAdapter {
            fn compute_properties(
                &self,
                scene: &RenderScene,
            ) -> Option<MolecularPropertiesSummary> {
                assert_eq!(
                    connected_components(scene).len(),
                    1,
                    "OctetBackendAdapter::compute_properties must receive single-molecule subgraph"
                );
                Some(compute_builtin_properties(scene))
            }
            fn predict_nmr_1h_13c(
                &self,
                scene: &RenderScene,
                _freq_mhz: f64,
            ) -> Option<(Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>)> {
                assert_eq!(
                    connected_components(scene).len(),
                    1,
                    "OctetBackendAdapter::predict_nmr_1h_13c must receive single-molecule subgraph"
                );
                Some(predict_builtin_nmr_1h_13c(scene))
            }
        }

        panel.active_molecule_index = 0;
        panel.set_backend_adapter(Box::new(SubgraphVerifyingAdapter));
        assert_eq!(panel.cached_props.formula_hill, "C9H8O4");
    }

    #[test]
    fn showcase_labels_coherent_and_curved_arrow_has_zero_aabb_overlap() {
        let panel = OctetDrawPanel::new();
        assert_eq!(panel.arrow_above_input, "NaOH, H₂O");
        assert_eq!(panel.arrow_below_input, "25 °C, 95%");
        assert_eq!(panel.active_text_caption, "NaOH, H₂O");
        assert!(!panel.active_text_caption.contains("Pd"));

        let arr = panel
            .scene
            .reaction_arrows
            .first()
            .expect("showcase reaction arrow");
        assert_eq!(arr.above_text.as_deref(), Some("NaOH, H₂O"));
        assert_eq!(arr.below_text.as_deref(), Some("25 °C, 95%"));

        // Compile curved-arrow-only vs ester-bonds-and-text scenes in raw mol->pt space to verify zero AABB overlap
        let bl = panel.style.bond_length_pt;
        let ca = panel
            .scene
            .curved_arrows
            .first()
            .expect("showcase curved arrow");
        let mut ca_min_x = f64::INFINITY;
        let mut ca_max_x = f64::NEG_INFINITY;
        let mut ca_min_y = f64::INFINITY;
        let mut ca_max_y = f64::NEG_INFINITY;
        for step in 0..=32 {
            let t = step as f64 / 32.0;
            let mt = 1.0 - t;
            let x = mt * mt * mt * ca.start[0]
                + 3.0 * mt * mt * t * ca.ctrl1[0]
                + 3.0 * mt * t * t * ca.ctrl2[0]
                + t * t * t * ca.end[0];
            let y = mt * mt * mt * ca.start[1]
                + 3.0 * mt * mt * t * ca.ctrl1[1]
                + 3.0 * mt * t * t * ca.ctrl2[1]
                + t * t * t * ca.end[1];
            ca_min_x = ca_min_x.min(x);
            ca_max_x = ca_max_x.max(x);
            ca_min_y = ca_min_y.min(y);
            ca_max_y = ca_max_y.max(y);
        }
        // Reaction arrow text span centered at x = 1.3 with width <= 3.8 bond lengths -> x >= -0.6
        let rxn_mid_x = 0.5 * (arr.from[0] + arr.to[0]);
        let rxn_text_left_x = rxn_mid_x - (0.5 * 9.0 * panel.style.caption_size_pt * 0.6 / bl);
        assert!(
            ca_max_x + 0.15 < rxn_text_left_x,
            "Curved arrow max_x ({ca_max_x:.2}) must not overlap reaction arrow text left_x ({rxn_text_left_x:.2})"
        );
    }

    #[test]
    fn octet_canvas_occupies_at_least_68_percent_of_1440x900_viewport() {
        let ctx = egui::Context::default();
        let mut panel = OctetDrawPanel::new();
        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let mut raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw.clone(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                panel.ui(ui);
            });
        });
        out.textures_delta.clear();
        raw.events.clear();
        let mut out2 = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                panel.ui(ui);
            });
        });
        out2.textures_delta.clear();

        let canvas_rect = panel
            .last_canvas_rect
            .expect("OctetDrawPanel must record last_canvas_rect");
        let share = (canvas_rect.width() * canvas_rect.height()) / (1440.0 * 900.0);
        assert!(
            share >= 0.68,
            "Expected Octet canvas share >= 0.68 at 1440x900, got {share:.3} ({canvas_rect:?})"
        );
    }

    #[test]
    fn left_vector_icon_rail_has_16_tools_switches_on_click_and_removes_top_tool_dropdown() {
        let ctx = egui::Context::default();
        let mut panel = OctetDrawPanel::new();
        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
        let raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };

        let run_pass = |input: egui::RawInput, p: &mut OctetDrawPanel| {
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    p.ui(ui);
                });
            });
            out.textures_delta.clear();
            out
        };

        let _ = run_pass(raw.clone(), &mut panel);
        let out2 = run_pass(raw.clone(), &mut panel);

        let rail_rect = panel
            .last_tool_rail_rect
            .expect("left vector icon rail rect recorded");
        assert!(
            (38.0..=44.0).contains(&rail_rect.width()),
            "Expected ~40 px left icon rail, got {:.1} px",
            rail_rect.width()
        );
        assert_eq!(
            panel.last_tool_slot_rects.len(),
            16,
            "Left vector icon rail must expose all 16 ChemDraw tools"
        );

        // Verify clicking Benzene tool slot (index 10) activates Benzene RingStamp
        let (benzene_tool, benzene_rect) = panel.last_tool_slot_rects[10].clone();
        assert_eq!(
            benzene_tool,
            DrawTool::RingStamp {
                template_id: "benzene".to_string()
            }
        );
        let click_pt = benzene_rect.center();
        let mut click_down = raw.clone();
        click_down.events.push(egui::Event::PointerMoved(click_pt));
        click_down.events.push(egui::Event::PointerButton {
            pos: click_pt,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = run_pass(click_down, &mut panel);

        let mut click_up = raw;
        click_up.events.push(egui::Event::PointerMoved(click_pt));
        click_up.events.push(egui::Event::PointerButton {
            pos: click_pt,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = run_pass(click_up, &mut panel);

        assert_eq!(
            panel.active_tool,
            DrawTool::RingStamp {
                template_id: "benzene".to_string()
            }
        );

        // Verify redundant "Tool:" dropdown label is gone from top bar
        let audit = crate::workbench_mode::audit_text_layout(&out2.shapes, vp);
        assert!(
            !audit.texts.iter().any(|t| t.text.trim() == "Tool:"),
            "Redundant 'Tool:' ComboBox label must be removed from top bar"
        );
        assert!(
            audit.min_font_px >= crate::workbench_mode::MIN_FONT_PX - 1e-3,
            "Font floor violated: min_font_px = {}",
            audit.min_font_px
        );
    }

    #[test]
    fn connected_folder_tabs_embed_send_to_1d_and_experimental_auto_assign_workflow() {
        let ctx = egui::Context::default();
        let mut panel = OctetDrawPanel::new();
        panel.show_bottom_nmr_panel = true;

        // Build realistic collected experimental 1H spectrum shifted slightly from predicted Aspirin
        let exp_signals: Vec<SpectrumSignal1D> = panel
            .cached_1h
            .iter()
            .map(|s| {
                let mut e = s.clone();
                e.ppm += 0.04;
                e.atom_indices.clear();
                e.assignment_label = None;
                e
            })
            .collect();
        panel.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.4,
            nucleus: "1H".to_string(),
            spectrometer_mhz: 500.0,
            ppm_min: -0.5,
            ppm_max: 11.5,
            linewidth_hz: 1.4,
            show_integrals: true,
            show_peak_labels: true,
            title: Some("Collected Aspirin 1H".to_string()),
            signals: exp_signals,
            custom_trace: Vec::new(),
        });
        panel.selected_experimental_idx = Some(0);

        // Run auto-assign and verify optimal matching
        panel.run_auto_assign_1d();
        let res = panel
            .auto_assign_result
            .as_ref()
            .expect("auto_assign_result populated");
        assert_eq!(res.matched_count, panel.cached_1h.len());
        assert!(res.rmsd_ppm < 0.08);
        assert!(res.mean_confidence > 0.65);

        // Manual swap + lock override on groups 0 and 1
        let orig_pk0 = res.assignments[0].peak_idx;
        let orig_pk1 = res.assignments[1].peak_idx;
        panel.swap_or_lock_nmr_assignment(0, orig_pk1, true);
        let res_after = panel.auto_assign_result.as_ref().expect("result present");
        assert_eq!(res_after.assignments[0].peak_idx, orig_pk1);
        assert!(res_after.assignments[0].locked);
        assert_eq!(res_after.assignments[1].peak_idx, orig_pk0);

        // Send to 1D Suite populates pending_send_to_1d
        assert!(panel.pending_send_to_1d.is_none());
        panel.send_active_1d_to_suite();
        let queued = panel
            .pending_send_to_1d
            .as_ref()
            .expect("pending_send_to_1d must be set");
        assert_eq!(queued.nucleus, "1H");
        assert_eq!(queued.signals.len(), panel.cached_1h.len());

        // Render both Overlay and Mirror modes at 1280x800 and verify folder tabs + no clipped text + font floor
        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
        let raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };
        for mirror in [false, true] {
            panel.mirror_experimental = mirror;
            let mut out1 = ctx.run_ui(raw.clone(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    panel.ui(ui);
                });
            });
            out1.textures_delta.clear();
            let mut out2 = ctx.run_ui(raw.clone(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    panel.ui(ui);
                });
            });
            out2.textures_delta.clear();

            assert!(panel.last_nmr_tab_rects[0].is_some());
            assert!(panel.last_nmr_tab_rects[1].is_some());

            let audit = crate::workbench_mode::audit_text_layout(&out2.shapes, vp);
            assert!(
                audit
                    .texts
                    .iter()
                    .any(|t| t.text.contains("Embed on Canvas")),
                "Shortened 'Embed on Canvas' button must be rendered"
            );
            assert!(
                audit
                    .texts
                    .iter()
                    .any(|t| t.text.contains("Send to 1D Suite")),
                "'Send to 1D Suite' button must be rendered"
            );
            assert!(
                audit
                    .texts
                    .iter()
                    .any(|t| t.text.contains("Fit & Auto-Assign")),
                "'Fit & Auto-Assign' button must be rendered"
            );
            assert!(
                audit.min_font_px >= crate::workbench_mode::MIN_FONT_PX - 1e-3,
                "Font floor violated (mirror={mirror}): min_font_px = {}",
                audit.min_font_px
            );
        }

        // Click 13C{1H} NMR connected folder tab -> switches nmr_tab to Carbon13C
        let tab_13c = panel.last_nmr_tab_rects[1].expect("13C tab rect");
        let pt = tab_13c.center();
        let mut down = raw.clone();
        down.events.push(egui::Event::PointerMoved(pt));
        down.events.push(egui::Event::PointerButton {
            pos: pt,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        let mut down_out = ctx.run_ui(down, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                panel.ui(ui);
            });
        });
        down_out.textures_delta.clear();
        let mut up = raw;
        up.events.push(egui::Event::PointerMoved(pt));
        up.events.push(egui::Event::PointerButton {
            pos: pt,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut up_out = ctx.run_ui(up, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                panel.ui(ui);
            });
        });
        up_out.textures_delta.clear();
        assert_eq!(panel.nmr_tab, NmrViewTab::Carbon13C);
    }

    #[test]
    fn p1_3_set_scene_clears_stale_auto_assign_and_hover_state() {
        let mut panel = OctetDrawPanel::new();
        let exp_signals: Vec<SpectrumSignal1D> = panel
            .cached_1h
            .iter()
            .map(|s| {
                let mut e = s.clone();
                e.ppm += 0.02;
                e.atom_indices.clear();
                e.assignment_label = None;
                e
            })
            .collect();
        panel.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.4,
            nucleus: "1H".to_string(),
            spectrometer_mhz: 400.0,
            ppm_min: -0.5,
            ppm_max: 11.5,
            linewidth_hz: 1.4,
            show_integrals: true,
            show_peak_labels: true,
            title: Some("Exp 400 MHz".to_string()),
            signals: exp_signals,
            custom_trace: Vec::new(),
        });
        panel.selected_experimental_idx = Some(0);
        panel.run_auto_assign_1d();
        assert!(panel.auto_assign_result.is_some());

        // Populate hover, highlight, and swap state
        panel.hovered_atom_idx = Some(0);
        panel.hovered_peak_idx = Some(0);
        panel.highlighted_nmr_atoms.insert(0);
        panel.swap_source_group = Some(0);

        // Replacing the scene must clear ALL stale auto-assign / hover / swap state
        panel.set_scene(RenderScene::new());
        assert!(panel.auto_assign_result.is_none());
        assert!(panel.hovered_atom_idx.is_none());
        assert!(panel.hovered_peak_idx.is_none());
        assert!(panel.hover_target.is_none());
        assert!(panel.highlighted_nmr_atoms.is_empty());
        assert!(panel.swap_source_group.is_none());
    }

    #[test]
    fn p1_3_predict_1d_from_smiles_standalone_fails_closed_and_preserves_scene() {
        let panel = OctetDrawPanel::new();
        let scene_snapshot = panel.scene.clone();

        // Invalid / empty SMILES must return Err fail-closed
        assert!(predict_1d_from_smiles_standalone("", false, 400.0).is_err());
        assert!(predict_1d_from_smiles_standalone("C((invalid!!!", false, 400.0).is_err());
        assert!(predict_1d_from_smiles_standalone("CCOC(=O)C", false, 0.0).is_err());
        assert!(predict_1d_from_smiles_standalone("CCOC(=O)C", false, f64::NAN).is_err());

        // Valid ethyl acetate SMILES produces 1H at 400 MHz and 13C at 100.58 MHz without mutating panel.scene
        let (spec_1h, lbl_1h) =
            OctetDrawPanel::predict_1d_from_smiles_standalone("CCOC(=O)C", false, 400.0)
                .expect("valid 1H prediction");
        assert!((spec_1h.axis.obs_mhz - 400.0).abs() < 1e-6);
        assert!(lbl_1h.contains("1H") && lbl_1h.contains("400 MHz"));
        assert!(spec_1h.real.iter().copied().fold(0.0_f64, f64::max) > 0.0);

        let (spec_13c, lbl_13c) =
            OctetDrawPanel::predict_1d_from_smiles_standalone("CCOC(=O)C", true, 400.0)
                .expect("valid 13C prediction");
        assert!((spec_13c.axis.obs_mhz - 400.0 * 0.251_45).abs() < 1e-6);
        assert!(lbl_13c.contains("13C") && lbl_13c.contains("101 MHz"));
        assert!(spec_13c.real.iter().copied().fold(0.0_f64, f64::max) > 0.0);

        // User's Octet scene is untouched
        assert_eq!(panel.scene, scene_snapshot);
    }

    #[test]
    fn p0_1_octet_auto_assign_omits_unknown_solvent_and_uses_c13_larmor_frequency() {
        let mut panel = OctetDrawPanel::new();
        assert_eq!(panel.experimental_solvent, None);

        // 13C spectrum accidentally tagged with 600 MHz proton frequency -> converted to 150.87 MHz 13C!
        let exp_13c_sigs: Vec<SpectrumSignal1D> = panel
            .cached_13c
            .iter()
            .map(|s| SpectrumSignal1D {
                ppm: s.ppm + 0.1,
                multiplicity: String::new(),
                couplings_hz: vec![],
                integral: 0.0,
                atom_indices: vec![],
                assignment_label: None,
            })
            .collect();
        panel.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.4,
            nucleus: "13C".to_string(),
            spectrometer_mhz: 600.0,
            ppm_min: 0.0,
            ppm_max: 220.0,
            linewidth_hz: 2.0,
            show_integrals: false,
            show_peak_labels: true,
            title: Some("Collected 13C".to_string()),
            signals: exp_13c_sigs,
            custom_trace: Vec::new(),
        });
        panel.selected_experimental_idx = Some(0);
        panel.run_auto_assign_1d();
        let res = panel.auto_assign_result.as_ref().expect("13C result");
        assert!((res.spectrometer_mhz - 600.0 * 0.251_45).abs() < 1e-4);
        assert_eq!(res.experimental_solvent, None);
        let acs = format_acs_with_atom_labels(res);
        assert!(acs.starts_with("¹³C NMR (151 MHz) δ "), "Got: {acs}");
        assert!(!acs.contains("600 MHz"));
        assert!(!acs.contains("CDCl3"));
    }

    #[test]
    fn p2_octet_predict_1d_with_solvent_and_uncertainty_meta_surfaces_in_ui() {
        let (spec_dmso, lbl_dmso) = predict_1d_from_smiles_standalone_with_solvent(
            "CC(=O)Oc1ccccc1C(=O)O",
            false,
            500.0,
            Some("DMSO-d6"),
        )
        .expect("DMSO-d6 1H prediction");
        assert!(lbl_dmso.contains("DMSO-d6") && lbl_dmso.contains("500 MHz"));
        assert!(spec_dmso.real.iter().copied().fold(0.0_f64, f64::max) > 0.0);

        struct MockEnsembleAdapter;
        impl OctetBackendAdapter for MockEnsembleAdapter {
            fn predict_nmr_1h_13c_with_meta(
                &self,
                _scene: &RenderScene,
                _freq_mhz: f64,
                _solvent: Option<&str>,
            ) -> Option<PredictedSignals1h13cWithMeta> {
                Some((
                    vec![(
                        SpectrumSignal1D {
                            ppm: 7.26,
                            multiplicity: "s".to_string(),
                            couplings_hz: vec![],
                            integral: 1.0,
                            atom_indices: vec![0],
                            assignment_label: Some("H-1".to_string()),
                        },
                        SignalPredictionMeta {
                            sd_ppm: 0.14,
                            source: "ensemble".to_string(),
                            sphere_level: 5,
                            quality: "good".to_string(),
                        },
                    )],
                    vec![(
                        SpectrumSignal1D {
                            ppm: 77.2,
                            multiplicity: "s".to_string(),
                            couplings_hz: vec![],
                            integral: 1.0,
                            atom_indices: vec![0],
                            assignment_label: Some("C-1".to_string()),
                        },
                        SignalPredictionMeta {
                            sd_ppm: 0.85,
                            source: "gnn".to_string(),
                            sphere_level: 0,
                            quality: "medium".to_string(),
                        },
                    )],
                ))
            }
        }

        let ctx = egui::Context::default();
        let mut panel = OctetDrawPanel::new();
        panel.set_backend_adapter(Box::new(MockEnsembleAdapter));
        panel.show_bottom_nmr_panel = true;
        assert_eq!(panel.cached_1h_meta.len(), 1);
        assert!((panel.cached_1h_meta[0].sd_ppm - 0.14).abs() < 1e-6);
        assert_eq!(panel.cached_1h_meta[0].source, "ensemble");

        let vp = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 800.0));
        let raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };
        let mut out0 = ctx.run_ui(raw.clone(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| panel.ui(ui));
        });
        out0.textures_delta.clear();
        let mut out = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| panel.ui(ui));
        });
        out.textures_delta.clear();
        let audit = crate::workbench_mode::audit_text_layout(&out.shapes, vp);
        assert!(audit.texts.iter().any(|t| t.text.contains("±0.14")));
        assert!(audit.texts.iter().any(|t| t.text.contains("ensemble")));
        assert!(audit.min_font_px >= crate::workbench_mode::MIN_FONT_PX - 1e-3);
    }

    #[test]
    fn p1_7_and_p1_9_sd_ppm_and_solvent_propagation_with_stale_assign_clear() {
        use std::sync::{Arc, Mutex};

        let seen_solvents: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        struct SolventTrackingAdapter {
            seen: Arc<Mutex<Vec<Option<String>>>>,
        }
        impl OctetBackendAdapter for SolventTrackingAdapter {
            fn predict_nmr_1h_13c_with_meta(
                &self,
                _scene: &RenderScene,
                _freq_mhz: f64,
                solvent: Option<&str>,
            ) -> Option<PredictedSignals1h13cWithMeta> {
                self.seen.lock().unwrap().push(solvent.map(str::to_string));
                let oh_shift = match solvent {
                    Some("DMSO-d6") => 9.85,
                    Some("CDCl3") => 5.20,
                    _ => 6.50,
                };
                let mut h1 = vec![(
                    SpectrumSignal1D {
                        ppm: 7.20,
                        multiplicity: "s".to_string(),
                        couplings_hz: vec![],
                        integral: 1.0,
                        atom_indices: vec![0],
                        assignment_label: Some("H-1".to_string()),
                    },
                    SignalPredictionMeta {
                        sd_ppm: 0.13,
                        source: "ensemble".to_string(),
                        sphere_level: 5,
                        quality: "good".to_string(),
                    },
                )];
                if solvent != Some("D2O") {
                    h1.push((
                        SpectrumSignal1D {
                            ppm: oh_shift,
                            multiplicity: "br s".to_string(),
                            couplings_hz: vec![],
                            integral: 1.0,
                            atom_indices: vec![1],
                            assignment_label: Some("OH".to_string()),
                        },
                        SignalPredictionMeta {
                            sd_ppm: 0.92,
                            source: "gnn".to_string(),
                            sphere_level: 0,
                            quality: "medium".to_string(),
                        },
                    ));
                }
                Some((h1, Vec::new()))
            }

            fn export_custom_with_solvent(
                &self,
                _scene: &RenderScene,
                _style: &DocumentStyle,
                format: IoFormat,
                solvent: Option<&str>,
            ) -> Option<Result<String, String>> {
                if format == IoFormat::JcampDx {
                    let solv_line = solvent
                        .map(|s| format!("##.SOLVENT NAME= {s}\n"))
                        .unwrap_or_default();
                    return Some(Ok(format!(
                        "##TITLE= Mock\n##JCAMP-DX= 5.01\n{solv_line}##END=\n"
                    )));
                }
                None
            }
        }

        let mut panel = OctetDrawPanel::new();
        panel.set_backend_adapter(Box::new(SolventTrackingAdapter {
            seen: Arc::clone(&seen_solvents),
        }));
        panel.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.4,
            nucleus: "1H".to_string(),
            spectrometer_mhz: 500.0,
            ppm_min: -0.5,
            ppm_max: 11.5,
            linewidth_hz: 1.4,
            show_integrals: true,
            show_peak_labels: true,
            title: Some("Exp".to_string()),
            signals: vec![
                SpectrumSignal1D {
                    ppm: 7.21,
                    multiplicity: "s".to_string(),
                    couplings_hz: vec![],
                    integral: 1.0,
                    atom_indices: Vec::new(),
                    assignment_label: None,
                },
                SpectrumSignal1D {
                    ppm: 5.22,
                    multiplicity: "br s".to_string(),
                    couplings_hz: vec![],
                    integral: 1.0,
                    atom_indices: Vec::new(),
                    assignment_label: None,
                },
            ],
            custom_trace: Vec::new(),
        });
        panel.selected_experimental_idx = Some(0);
        panel.run_auto_assign_1d();
        let res = panel
            .auto_assign_result
            .as_ref()
            .expect("auto_assign_result populated");
        assert!((res.predicted_groups[0].sd_ppm - 0.13).abs() < 1e-6);
        assert!((res.predicted_groups[1].sd_ppm - 0.92).abs() < 1e-6);

        // Changing prediction_solvent clears stale auto_assign_result and refreshes predictions.
        panel.set_prediction_solvent("DMSO-d6");
        assert!(panel.auto_assign_result.is_none());
        assert_eq!(panel.prediction_solvent_opt(), Some("DMSO-d6"));
        assert!((panel.cached_1h[1].ppm - 9.85).abs() < 1e-6);

        // JCAMP export propagates prediction_solvent.
        panel.selected_io_format = IoFormat::JcampDx;
        panel.refresh_export_buffer();
        assert!(panel.io_text_buffer.contains("##.SOLVENT NAME= DMSO-d6"));

        // predict_1d_from_current_scene_with_solvent forwards D2O even when panel is DMSO-d6.
        let (spec_d2o, lbl_d2o) = panel
            .predict_1d_from_current_scene_with_solvent(false, 500.0, Some("D2O"))
            .expect("D2O current scene prediction");
        assert!(lbl_d2o.contains("D2O"));
        assert_eq!(spec_d2o.solvent.as_deref(), Some("D2O"));

        // Unreported clears to None without fabricating CDCl3.
        panel.set_prediction_solvent("Unreported");
        assert_eq!(panel.prediction_solvent_opt(), None);
        panel.refresh_export_buffer();
        assert!(!panel.io_text_buffer.contains("CDCl3"));

        let history = seen_solvents.lock().unwrap().clone();
        assert!(history.contains(&Some("CDCl3".to_string())));
        assert!(history.contains(&Some("DMSO-d6".to_string())));
        assert!(history.contains(&Some("D2O".to_string())));
        assert!(history.contains(&None));
    }

    #[test]
    fn p2_10_push_undo_clears_auto_assign_result_and_locks() {
        let mut panel = OctetDrawPanel::new();
        let sc = builtin_name_or_smiles_to_scene("CCO", &panel.library).expect("ethanol");
        panel.set_scene(sc);

        let exp_13c_sigs: Vec<SpectrumSignal1D> = panel
            .cached_13c
            .iter()
            .map(|s| SpectrumSignal1D {
                ppm: s.ppm + 0.05,
                multiplicity: String::new(),
                couplings_hz: vec![],
                integral: 0.0,
                atom_indices: vec![],
                assignment_label: None,
            })
            .collect();
        panel.experimental_spectra.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.4,
            nucleus: "13C".to_string(),
            spectrometer_mhz: 150.0,
            ppm_min: 0.0,
            ppm_max: 220.0,
            linewidth_hz: 2.0,
            show_integrals: false,
            show_peak_labels: true,
            title: Some("Ethanol 13C".to_string()),
            signals: exp_13c_sigs,
            custom_trace: Vec::new(),
        });
        panel.selected_experimental_idx = Some(0);
        panel.run_auto_assign_1d();
        assert!(panel.auto_assign_result.is_some());

        // Lock assignment (0 -> peak 0)
        panel.swap_or_lock_nmr_assignment(0, Some(0), true);
        assert!(
            !panel
                .auto_assign_result
                .as_ref()
                .unwrap()
                .locked_pairs()
                .is_empty(),
            "lock must be recorded before edit"
        );

        // Atom-count-preserving edit via push_undo (e.g. O -> N) must clear stale auto_assign_result
        panel.push_undo();
        if let Some(o_atom) = panel.scene.atoms.iter_mut().find(|a| a.label == "O") {
            *o_atom = SceneAtom::new("N", o_atom.x, o_atom.y);
        }
        assert!(
            panel.auto_assign_result.is_none(),
            "push_undo must clear stale auto_assign_result so old locks cannot survive edits"
        );

        panel.run_auto_assign_1d();
        let res_after = panel.auto_assign_result.as_ref().unwrap();
        assert!(
            res_after.locked_pairs().is_empty(),
            "old locks must not re-attach after push_undo edit"
        );
    }

    #[test]
    fn p2_9_octet_sync_experimental_solvent_and_jcamp_import() {
        let mut panel = OctetDrawPanel::new();
        let sc = builtin_name_or_smiles_to_scene("CCO", &panel.library).expect("ethanol");
        panel.set_scene(sc);

        let dummy_spec = SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 10.0,
            height_mol: 3.0,
            nucleus: "1H".to_string(),
            spectrometer_mhz: 500.0,
            ppm_min: -0.5,
            ppm_max: 11.0,
            linewidth_hz: 1.2,
            show_integrals: false,
            show_peak_labels: false,
            title: Some("Exp D2O".to_string()),
            signals: Vec::new(),
            custom_trace: Vec::new(),
        };

        // Syncing a D2O spectrum updates both experimental_solvent and prediction_solvent.
        panel.sync_experimental_spectra_with_solvents(
            vec![dummy_spec.clone()],
            vec![Some("D2O".to_string())],
            0,
        );
        assert_eq!(panel.experimental_solvent.as_deref(), Some("D2O"));
        assert_eq!(panel.prediction_solvent_opt(), Some("D2O"));

        // Syncing a spectrum with unreported solvent clears experimental_solvent to None.
        panel.sync_experimental_spectra_with_solvents(vec![dummy_spec], vec![None], 0);
        assert_eq!(panel.experimental_solvent, None);

        // JCAMP-DX import parses ##.SOLVENT NAME= and propagates to experimental_solvent + prediction_solvent.
        panel.selected_io_format = IoFormat::JcampDx;
        panel.io_text_buffer = "\
##TITLE= Ethanol
##JCAMP-DX= 5.01
##.OBSERVE NUCLEUS=^1H
##.OBSERVE FREQUENCY=500.0
##.SOLVENT NAME= DMSO-d6
##PEAK TABLE=(XY..XY), 1
1.18, 100.0
##END=
"
        .to_string();
        panel.import_from_buffer();
        assert_eq!(panel.experimental_solvent.as_deref(), Some("DMSO-d6"));
        assert_eq!(panel.prediction_solvent_opt(), Some("DMSO-d6"));
    }

    #[test]
    fn f7_sprout_without_selection_on_ethyl_2_acetoxybenzoate_picks_valid_ch_outward() {
        let mut panel = OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        assert_eq!(panel.cached_props.formula_hill, "C11H12O4");
        assert_eq!(panel.implicit_h_count(0), 0);
        assert_eq!(panel.implicit_h_count(1), 0);
        assert_eq!(panel.implicit_h_count(2), 1);
        assert_eq!(panel.undo_len(), 0);
        assert_eq!(panel.redo_len(), 0);

        // Benzene ring centroid (atoms 0..6)
        let ring_cx = (0..6).map(|i| panel.scene.atoms[i].x).sum::<f64>() / 6.0;
        let ring_cy = (0..6).map(|i| panel.scene.atoms[i].y).sum::<f64>() / 6.0;

        // No selection/hover -> must pick valid CH (never quaternary atom #0) and yield C12H11NO4
        assert!(panel.sprout_functional_group("CN"));
        assert_eq!(panel.cached_props.formula_hill, "C12H11NO4");
        assert_eq!(panel.undo_len(), 1);
        assert_eq!(panel.redo_len(), 0);

        // Verify no carbon has valence > 4 (bond_order_sum <= 4.0)
        for ai in 0..panel.scene.atoms.len() {
            if panel.scene.atoms[ai].label == "C" {
                let bond_sum: f64 = panel
                    .scene
                    .bonds
                    .iter()
                    .filter(|b| b.a == ai || b.b == ai)
                    .map(|b| b.order.valence_order())
                    .sum();
                assert!(
                    bond_sum <= 4.0 + 1e-6,
                    "Carbon #{ai} has invalid bond-order sum {bond_sum}"
                );
            }
        }

        // Verify newly sprouted C and N lie strictly outward away from ring centroid (dot > 0)
        let c_idx = panel.scene.atoms.len() - 2;
        let n_idx = panel.scene.atoms.len() - 1;
        assert_eq!(panel.scene.atoms[c_idx].label, "C");
        assert_eq!(panel.scene.atoms[n_idx].label, "N");
        // Find anchor atom attached to c_idx (other than n_idx)
        let anchor_idx = panel
            .scene
            .bonds
            .iter()
            .find_map(|b| {
                if b.a == c_idx && b.b != n_idx {
                    Some(b.b)
                } else if b.b == c_idx && b.a != n_idx {
                    Some(b.a)
                } else {
                    None
                }
            })
            .expect("CN carbon bonded to ring anchor");
        let anchor = &panel.scene.atoms[anchor_idx];
        let out_vec = [anchor.x - ring_cx, anchor.y - ring_cy];
        for new_idx in [c_idx, n_idx] {
            let na = &panel.scene.atoms[new_idx];
            let disp = [na.x - anchor.x, na.y - anchor.y];
            let dot = disp[0] * out_vec[0] + disp[1] * out_vec[1];
            assert!(
                dot > 0.0,
                "Expected outward placement (dot > 0) for atom #{new_idx}, got dot={dot}"
            );
            let r_anchor = (anchor.x - ring_cx).hypot(anchor.y - ring_cy);
            let r_new = (na.x - ring_cx).hypot(na.y - ring_cy);
            assert!(
                r_new > r_anchor,
                "New atom #{new_idx} must lie outside ring radius ({r_new} > {r_anchor})"
            );
        }
    }

    #[test]
    fn f7_explicit_quaternary_atom_selection_and_hover_refuse_cleanly() {
        let mut panel = OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        let atoms_before = panel.scene.atoms.len();
        let bonds_before = panel.scene.bonds.len();

        // Explicit selection on quaternary atom #0 (C1 ester ipso, 0 implicit H)
        panel.selected_atoms.clear();
        panel.selected_atoms.insert(0);
        assert!(!panel.sprout_functional_group("CN"));
        assert_eq!(panel.scene.atoms.len(), atoms_before);
        assert_eq!(panel.scene.bonds.len(), bonds_before);
        assert_eq!(panel.undo_len(), 0);
        assert_eq!(panel.cached_props.formula_hill, "C11H12O4");
        assert_eq!(
            panel.status_msg,
            "Cannot attach +CN on selected aromatic C (quaternary): valence satisfied (0 implicit H)."
        );

        // Hover on quaternary atom #0 without selection also refuses cleanly
        panel.selected_atoms.clear();
        panel.hover_target = Some(HoverTarget::Atom(0));
        assert!(!panel.sprout_functional_group("OH"));
        assert_eq!(panel.scene.atoms.len(), atoms_before);
        assert_eq!(panel.scene.bonds.len(), bonds_before);
        assert_eq!(panel.undo_len(), 0);
        assert_eq!(
            panel.status_msg,
            "Cannot attach +OH on selected aromatic C (quaternary): valence satisfied (0 implicit H)."
        );
    }

    #[test]
    fn f7_all_six_functional_groups_sprout_outward_and_multi_neighbor_ring_points_outward() {
        for grp in ["OH", "OMe", "NH2", "CO2H", "CF3", "CN"] {
            let mut panel = OctetDrawPanel::new();
            panel.set_scene(RenderScene::new());
            panel.stamp_quick_ring("benzene");
            let n_before = panel.scene.atoms.len();
            let ring_cx = (0..6).map(|i| panel.scene.atoms[i].x).sum::<f64>() / 6.0;
            let ring_cy = (0..6).map(|i| panel.scene.atoms[i].y).sum::<f64>() / 6.0;
            panel.selected_atoms.clear();
            panel.selected_atoms.insert(2);
            let anchor_pos = [panel.scene.atoms[2].x, panel.scene.atoms[2].y];
            let out_vec = [anchor_pos[0] - ring_cx, anchor_pos[1] - ring_cy];
            assert!(panel.sprout_functional_group(grp), "failed to sprout {grp}");
            for new_idx in n_before..panel.scene.atoms.len() {
                let na = &panel.scene.atoms[new_idx];
                let disp = [na.x - anchor_pos[0], na.y - anchor_pos[1]];
                let dot = disp[0] * out_vec[0] + disp[1] * out_vec[1];
                assert!(
                    dot > 0.0,
                    "Group {grp} atom #{new_idx} pointed inward (dot={dot})"
                );
            }
        }

        // Verify next_sprout_direction on a 3-neighbor ring atom (atom #0 of ethyl 2-acetoxybenzoate
        // and substituted cyclooctane where interior angle 135° > exterior 112.5°) points outward.
        let panel = OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        let ring_cx = (0..6).map(|i| panel.scene.atoms[i].x).sum::<f64>() / 6.0;
        let ring_cy = (0..6).map(|i| panel.scene.atoms[i].y).sum::<f64>() / 6.0;
        let d0 = panel.next_sprout_direction(0);
        let out0 = [
            panel.scene.atoms[0].x - ring_cx,
            panel.scene.atoms[0].y - ring_cy,
        ];
        let dot0 = d0[0] * out0[0] + d0[1] * out0[1];
        assert!(
            dot0 > 0.0,
            "3-neighbor benzene atom #0 sprout direction must point outward, got dot={dot0} ({d0:?})"
        );

        let mut oct_panel = OctetDrawPanel::new();
        let mut oct = regular_polygon_scene(8, 0.0, 0.0, 0.5 * PI, false);
        let sub = oct.add_atom(SceneAtom::carbon(oct.atoms[0].x, oct.atoms[0].y + 1.0));
        oct.add_bond(SceneBond::single(0, sub));
        oct_panel.set_scene(oct);
        let d_oct = oct_panel.next_sprout_direction(0);
        let out_oct = [oct_panel.scene.atoms[0].x, oct_panel.scene.atoms[0].y];
        let dot_oct = d_oct[0] * out_oct[0] + d_oct[1] * out_oct[1];
        assert!(
            dot_oct > 0.0,
            "3-neighbor cyclooctane atom #0 must point outward, got dot={dot_oct} ({d_oct:?})"
        );
    }

    #[test]
    fn f7_implicit_h_count_aromatic_heteroatoms_charges_and_preference() {
        let mut panel = OctetDrawPanel::new();
        // Aromatic benzene ring with BondOrder::Aromatic (1.5 each) + one methyl substituent on atom 0
        let mut bz = regular_polygon_scene(6, 0.0, 0.0, 0.5 * PI, false);
        for b in &mut bz.bonds {
            b.order = BondOrder::Aromatic;
        }
        let me = bz.add_atom(SceneAtom::carbon(bz.atoms[0].x, bz.atoms[0].y + 1.0));
        bz.add_bond(SceneBond::single(0, me));
        // Add heteroatom N with +1 charge (NH4+ style: 1 bond to atom 3 -> 3 implicit H)
        let n_plus = bz.add_atom(SceneAtom {
            charge: 1,
            ..SceneAtom::new("N", bz.atoms[3].x, bz.atoms[3].y - 1.0)
        });
        bz.add_bond(SceneBond::single(3, n_plus));
        panel.set_scene(bz);

        assert_eq!(panel.implicit_h_count(0), 0); // 1.5 + 1.5 + 1.0 = 4.0
        assert_eq!(panel.implicit_h_count(1), 1); // 1.5 + 1.5 = 3.0
        assert_eq!(panel.implicit_h_count(me), 3); // 1.0 -> 3 H
        assert_eq!(panel.implicit_h_count(n_plus), 3); // N+ with 1 bond -> 3 H

        // No-selection preference: OCC (O at index 0, C at indices 1 & 2) prefers C over O!
        let sc_occ = parse_simple_smiles("OCC").expect("OCC");
        assert_eq!(sc_occ.atoms[0].label, "O");
        assert_eq!(sc_occ.atoms[1].label, "C");
        panel.set_scene(sc_occ);
        assert!(panel.sprout_functional_group("CN"));
        // If sprouted onto C (not O), O still has 1 H and no O-C bond to nitrile was made
        assert_eq!(panel.implicit_h_count(0), 1);

        // Fully saturated molecule with 0 implicit H (CCl4) refuses cleanly
        let sc_ccl4 = builtin_name_or_smiles_to_scene("C(Cl)(Cl)(Cl)Cl", &panel.library)
            .or_else(|_| {
                let mut s = RenderScene::new();
                let c = s.add_atom(SceneAtom::carbon(0.0, 0.0));
                for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let cl = s.add_atom(SceneAtom::new("Cl", dx, dy));
                    s.add_bond(SceneBond::single(c, cl));
                }
                Ok::<_, String>(s)
            })
            .expect("CCl4");
        panel.set_scene(sc_ccl4);
        let undo_before = panel.undo_len();
        assert!(!panel.sprout_functional_group("OH"));
        assert_eq!(panel.undo_len(), undo_before);
    }

    #[test]
    fn u15_undo_len_and_redo_len_track_sketcher_history() {
        let mut panel = OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        assert_eq!(panel.undo_len(), 0);
        assert_eq!(panel.redo_len(), 0);

        assert!(panel.sprout_functional_group("CN"));
        assert_eq!(panel.undo_len(), 1);
        assert_eq!(panel.redo_len(), 0);

        assert!(panel.paste_structure_auto("CCO").is_ok());
        assert_eq!(panel.undo_len(), 2);
        assert_eq!(panel.redo_len(), 0);

        panel.undo();
        assert_eq!(panel.undo_len(), 1);
        assert_eq!(panel.redo_len(), 1);
        assert_eq!(panel.cached_props.formula_hill, "C12H11NO4");

        panel.redo();
        assert_eq!(panel.undo_len(), 2);
        assert_eq!(panel.redo_len(), 0);
        assert_eq!(panel.cached_props.formula_hill, "C2H6O");
    }

    #[test]
    fn b7_quick_sketch_popup_stays_open_on_text_click_and_applies_on_enter() {
        use egui_kittest::kittest::Queryable;

        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(1280.0, 800.0))
            .allow_missing_glyphs()
            .with_accessibility_check(false)
            .build_ui_state(
                |ui, panel: &mut OctetDrawPanel| {
                    panel.ui(ui);
                },
                OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo(),
            );

        let atoms_initial = harness.state().scene.atoms.len();
        assert_eq!(harness.state().cached_props.formula_hill, "C11H12O4");

        // 1. Open Quick Sketch popup
        harness.get_by_label("Quick Sketch").click();
        harness.run();

        // 2. Click inside SMILES input: popup must stay open and canvas must not gain stray atoms
        {
            let input = harness.get_by_label("Paste SMILES / MOL / CDXML");
            input.click();
        }
        harness.run();
        assert_eq!(
            harness.state().scene.atoms.len(),
            atoms_initial,
            "Clicking inside Quick Sketch TextEdit must not leak clicks onto canvas"
        );
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_some(),
            "Popup must remain open after clicking inside TextEdit"
        );

        // 3. Invalid input via Apply keeps popup open and shows an error
        {
            let input = harness.get_by_label("Paste SMILES / MOL / CDXML");
            input.type_text("   ");
        }
        harness.get_by_label("Apply").click();
        harness.run();
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_some(),
            "Popup must remain open on paste error"
        );
        assert!(
            harness.state().quick_paste_error.is_some(),
            "Paste error must be captured and displayed"
        );

        // 4. Invalid input via Enter also keeps popup open and displays the error
        {
            let input = harness.get_by_label("Paste SMILES / MOL / CDXML");
            input.click();
            input.type_text("???");
        }
        harness.run();
        harness.key_press(egui::Key::Enter);
        harness.run();
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_some(),
            "Popup must remain open when Enter fails"
        );
        assert!(harness.state().quick_paste_error.is_some());

        // 5. Valid SMILES + Enter applies structure and closes popup
        harness.state_mut().quick_paste_buffer.clear();
        {
            let input = harness.get_by_label("Paste SMILES / MOL / CDXML");
            input.click();
            input.type_text("CCOC(=O)c1ccccc1");
        }
        harness.run();
        harness.key_press(egui::Key::Enter);
        harness.run();

        assert_eq!(harness.state().cached_props.formula_hill, "C9H10O2");
        assert_eq!(harness.state().undo_len(), 1);
        assert!(harness.state().quick_paste_error.is_none());
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_none(),
            "Popup must close after successful Enter apply"
        );

        // 6. Quick Rings and Sprout Functional Group buttons close popup on click
        harness.get_by_label("Quick Sketch").click();
        harness.run();
        harness.get_by_label("Benzene").click();
        harness.run();
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_none(),
            "Quick Rings button must close Quick Sketch popup"
        );

        harness.get_by_label("Quick Sketch").click();
        harness.run();
        harness.get_by_label("CN").click();
        harness.run();
        assert!(
            harness
                .query_by_label("Paste SMILES / MOL / CDXML")
                .is_none(),
            "Sprout Functional Group button must close Quick Sketch popup"
        );
    }

    #[test]
    fn u17_quaternary_sprout_refusal_sets_and_renders_floating_toast() {
        use egui_kittest::kittest::Queryable;

        let mut panel = OctetDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        panel.selected_atoms.clear();
        panel.selected_atoms.insert(0);

        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(1280.0, 800.0))
            .allow_missing_glyphs()
            .with_accessibility_check(false)
            .build_ui_state(
                |ui, p: &mut OctetDrawPanel| {
                    p.ui(ui);
                },
                panel,
            );

        harness.get_by_label("Quick Sketch").click();
        harness.run();
        harness.get_by_label("CN").click();
        harness.run();

        let (msg, is_err, _) = harness
            .state()
            .sprout_toast
            .as_ref()
            .expect("refusal must populate sprout_toast")
            .clone();
        assert!(is_err);
        assert!(
            msg.contains("Cannot attach +CN on selected aromatic C (quaternary)"),
            "unexpected N5 refusal text: {msg}"
        );
        assert!(
            harness
                .query_by_label_contains("Cannot attach +CN on selected aromatic C (quaternary)")
                .is_some(),
            "floating toast must visibly render the refusal message"
        );
        assert!(
            harness
                .query_by_label_contains("valence satisfied (0 implicit H).")
                .is_some(),
            "N5: floating toast must wrap cleanly without truncating with ellipsis"
        );

        harness.get_by_label("×").click();
        harness.run();
        assert!(harness.state().sprout_toast.is_none());
    }
}
