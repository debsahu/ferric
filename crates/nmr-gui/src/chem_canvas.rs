//! Clean-room interactive 2D chemical structure, reaction scheme, and 1D NMR canvas (`chem_canvas`).
//!
//! Provenance: Original clean-room Rust implementation built on `egui` and
//! `nmr_core::{chem_mol, chem_render, chem_analyt, chem_assign}` conforming strictly to Spec 26 §3.4
//! (`docs/specs/26-clean-room-2d-chem-engine.md`) and standard 2D chemical-editor UX conventions.
//! Zero `std::fs` and zero `std::time::Instant` usage (`wasm32`-clean).

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::f64::consts::PI;

use eframe::egui;
use nmr_core::chem_analyt;
use nmr_core::chem_analyt::conformer_gen::{
    conformer_to_sdf_block, conformer_to_xyz, generate_conformers, ConformerGenConfig,
    MAX_CONFORMER_GEN_COUNT,
};
use nmr_core::chem_analyt::conformer_shifts::DEFAULT_TEMPERATURE_K;
use nmr_core::chem_analyt::familiarity::SignalFamiliarity;
use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    assess_hetero_calibration_with_warning, predict_all_heteronucleus_shifts_in_solvent,
    HeteroShiftPrediction,
};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::chem_assign::AutoAssign1DResult;
use nmr_core::chem_mol;
use nmr_core::chem_render::{
    self, expand_multiplet_lines_hz, fuse_polygon_on_bond, layout_atom_label,
    regular_polygon_scene, ArrowKind, BondOrder, BondStereo, BracketStyle, DocumentStyle,
    JournalStyle, OrbitalShading, OrbitalType, PushingArrowKind, RenderScene, RgbaColor, SceneAtom,
    SceneBond, SceneBracket, SceneCurvedArrow, SceneOrbital, SceneReactionArrow, SceneSpectrum1D,
    SceneText, SceneTlcPlate, SpectrumSignal1D, TemplateCategory, TemplateLibrary,
};
use nmr_core::nmr1d;
use nmr_core::spectrum::AxisPpm;

pub type ChemDrawApp = ChemDrawPanel;
pub type ChemCanvasPanel = ChemDrawPanel;
pub type ChemGraph = RenderScene;

const MAX_UNDO_STEPS: usize = 128;
const TOAST_DURATION_SECS: f64 = 4.5;
const BOND_SNAP_DEG: f64 = 30.0;
const ARROW_SNAP_DEG: f64 = 15.0;
const DEFAULT_PIXELS_PER_BOND: f32 = 38.0;

/// Provenance note rendered for single-env calibrated heteronuclear GNN predictions.
pub use nmr_core::chem_analyt::heteronuclei_nmrexp::NMREXP_CALIBRATED_UNCERTAINTY_LABEL as HETERO_GNN_NOTE;

/// Provenance note rendered for rule-based / fallback heteronuclear shift predictions.
pub const HETERO_RULE_NOTE: &str = "literature-estimate ±σ (uncalibrated)";

/// Exotic NMR nuclei exposed in the 1-click `"Nuc"` tool rail.
pub const EXOTIC_NUCLEUS_STAMPS: &[&str] = &["F", "P", "B", "Si"];

/// Quick NMR functional-group expansions exposed alongside `"CF3"`.
pub const NMR_FUNCTIONAL_GROUPS: &[&str] = &["CF3", "B(OH)2", "SiMe3", "PO(OEt)2"];

const KNOWN_SOLVENTS: &[&str] = &[
    "CDCl3",
    "DMSO-d6",
    "CD3OD",
    "D2O",
    "Acetone-d6",
    "C6D6",
    "CD2Cl2",
    "CD3CN",
    "THF-d8",
    "Toluene-d8",
];

// Standard IUPAC atomic weights (g/mol) indexed by atomic number `0..=54`,
// with `DEFAULT_MASS_NUMBERS` fallback for heavier elements.
const STANDARD_ATOMIC_WEIGHTS: [f64; 55] = [
    0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
    24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942,
    51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904,
    83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87,
    112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29,
];

// Monoisotopic masses (Da) of the most abundant stable isotope indexed by atomic number `0..=54`.
const MONOISOTOPIC_MASSES: [f64; 55] = [
    0.0,
    1.007_825_032,
    4.002_603_254,
    7.016_003_437,
    9.012_183_065,
    11.009_305_36,
    12.0,
    14.003_074_004,
    15.994_914_620,
    18.998_403_163,
    19.992_440_176,
    22.989_769_282,
    23.985_041_697,
    26.981_538_53,
    27.976_926_535,
    30.973_761_998,
    31.972_071_174,
    34.968_852_682,
    39.962_383_124,
    38.963_706_486,
    39.962_590_863,
    44.955_908_28,
    47.947_941_98,
    50.943_957_04,
    51.940_506_23,
    54.938_043_91,
    55.934_936_33,
    58.933_194_29,
    57.935_342_41,
    62.929_597_72,
    63.929_142_01,
    68.925_573_5,
    73.921_177_76,
    74.921_594_57,
    79.916_521_8,
    78.918_337_6,
    83.911_497_73,
    84.911_789_74,
    87.905_612_5,
    88.905_840_3,
    89.904_697_7,
    92.906_373,
    97.905_404_82,
    97.907_212_4,
    101.904_344_1,
    102.905_498,
    105.903_480_4,
    106.905_091_6,
    113.903_365_09,
    114.903_878_77,
    119.902_201_63,
    120.903_812,
    129.906_222_75,
    126.904_471_9,
    131.904_155_09,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoFormat {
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
            IoFormat::MolV2000 => "MDL Molfile V2000 (.mol)",
            IoFormat::Sdf => "Structure-Data File (.sdf)",
            IoFormat::Smiles => "SMILES (.smi)",
            IoFormat::InChI => "InChI (import) / Structure ID (FERRIC-STRUCT export)",
            IoFormat::JcampDx => "JCAMP-DX 1D (.jdx)",
            IoFormat::Svg => "Vector SVG (.svg)",
            IoFormat::Pdf => "Vector PDF (.pdf)",
            IoFormat::Png => "Raster PNG (.png)",
        }
    }

    pub fn can_import(self) -> bool {
        matches!(
            self,
            IoFormat::MolV2000
                | IoFormat::Sdf
                | IoFormat::Smiles
                | IoFormat::InChI
                | IoFormat::JcampDx
        )
    }
}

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

#[derive(Debug, Clone)]
pub struct StoichiometryRow {
    pub role: String,
    pub formula: String,
    pub mw: f64,
    pub equiv: f64,
    pub mmol: f64,
    pub mass_mg: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SignalPredictionMeta {
    pub sd_ppm: f64,
    pub source: String,
    pub sphere_level: usize,
    pub quality: String,
    pub familiarity: Option<SignalFamiliarity>,
}

impl Default for SignalPredictionMeta {
    fn default() -> Self {
        Self {
            sd_ppm: 0.0,
            source: "additivity".to_string(),
            sphere_level: 0,
            quality: "medium".to_string(),
            familiarity: None,
        }
    }
}

/// Output format for the 3D conformer generator modal (`SDF` or `XYZ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConformerExportFormat {
    #[default]
    Sdf,
    Xyz,
}

impl ConformerExportFormat {
    pub const ALL: [Self; 2] = [Self::Sdf, Self::Xyz];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Sdf => "SDF",
            Self::Xyz => "XYZ",
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Sdf => "sdf",
            Self::Xyz => "xyz",
        }
    }

    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Sdf => "chemical/x-mdl-sdfile;charset=utf-8",
            Self::Xyz => "chemical/x-xyz;charset=utf-8",
        }
    }
}

/// Summary and serialized exports produced by the pure-Rust 3D conformer generator.
#[derive(Debug, Clone, PartialEq)]
pub struct ConformerGenSummary {
    pub conformer_count: usize,
    pub converged_count: usize,
    pub pruned_duplicates: usize,
    pub lowest_energy_kcal_mol: f64,
    pub boltzmann_n_eff: f64,
    pub temperature_k: f64,
    pub sdf_text: String,
    pub xyz_text: String,
    pub warnings: Vec<String>,
}

impl ConformerGenSummary {
    pub fn text_for(&self, fmt: ConformerExportFormat) -> &str {
        match fmt {
            ConformerExportFormat::Sdf => &self.sdf_text,
            ConformerExportFormat::Xyz => &self.xyz_text,
        }
    }
}

/// Pending file save request emitted by the 3D conformers modal so the host handles native
/// filesystem writes or `wasm32` Blob downloads without pulling `std::fs` into `chem_canvas`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingConformerSave {
    pub filename: String,
    pub mime: &'static str,
    pub content: String,
}

pub type PredictedSignalWithMeta = (SpectrumSignal1D, SignalPredictionMeta);
pub type PredictedSignals1h13cWithMeta =
    (Vec<PredictedSignalWithMeta>, Vec<PredictedSignalWithMeta>);

pub trait ChemBackendAdapter: Send {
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrawTool {
    SelectBox,
    Lasso,
    Pan,
    Bond {
        order: BondOrder,
        stereo: BondStereo,
    },
    Chain,
    AtomStamp {
        symbol: String,
    },
    RingStamp {
        template_id: String,
    },
    ReactionArrow {
        kind: ArrowKind,
    },
    CurvedArrow {
        kind: PushingArrowKind,
    },
    Bracket {
        style: BracketStyle,
    },
    Orbital {
        orbital_type: OrbitalType,
    },
    TlcPlate,
    TextLabel,
    Eraser,
}

impl DrawTool {
    pub fn short_label(&self) -> String {
        match self {
            DrawTool::SelectBox => "Select".to_string(),
            DrawTool::Lasso => "Lasso".to_string(),
            DrawTool::Pan => "Pan".to_string(),
            DrawTool::Bond { order, stereo } => match (order, stereo) {
                (BondOrder::Double, BondStereo::CrossedDouble) => "E/Z Bond".to_string(),
                (BondOrder::Double, _) => "Double".to_string(),
                (BondOrder::Triple, _) => "Triple".to_string(),
                (BondOrder::Aromatic, _) => "Aromatic".to_string(),
                (BondOrder::Quadruple, _) => "Quad".to_string(),
                (BondOrder::HydrogenBond, _) => "H-Bond".to_string(),
                (_, BondStereo::UpWedge) => "Wedge".to_string(),
                (_, BondStereo::DownHash) => "Hash".to_string(),
                (_, BondStereo::UpHollow) => "Hollow".to_string(),
                (_, BondStereo::Wavy) => "Wavy".to_string(),
                (_, BondStereo::Dative) => "Dative".to_string(),
                (_, BondStereo::Bold) => "Bold".to_string(),
                (_, BondStereo::Dashed) => "Dashed".to_string(),
                _ => "Single".to_string(),
            },
            DrawTool::Chain => "Chain".to_string(),
            DrawTool::AtomStamp { symbol } => symbol.clone(),
            DrawTool::RingStamp { template_id } => format!("Ring:{template_id}"),
            DrawTool::ReactionArrow { .. } => "Arrow".to_string(),
            DrawTool::CurvedArrow { kind } => match kind {
                PushingArrowKind::FullTwoElectron => "2e- Arrow".to_string(),
                PushingArrowKind::FishhookOneElectron => "1e- Hook".to_string(),
            },
            DrawTool::Bracket { .. } => "Bracket".to_string(),
            DrawTool::Orbital { .. } => "Orbital".to_string(),
            DrawTool::TlcPlate => "TLC".to_string(),
            DrawTool::TextLabel => "Text".to_string(),
            DrawTool::Eraser => "Eraser".to_string(),
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NmrViewTab {
    Proton1H,
    Carbon13C,
}

#[derive(Debug, Clone)]
enum DragState {
    None,
    Pan {
        last_screen: egui::Pos2,
    },
    BoxSelect {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
    },
    Lasso {
        points_mol: Vec<[f64; 2]>,
    },
    Bond {
        start_atom: usize,
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
    },
    AtomStampBond {
        start_atom: usize,
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        symbol: String,
    },
    ReactionArrow {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        kind: ArrowKind,
    },
    CurvedArrow {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        kind: PushingArrowKind,
    },
    Bracket {
        start_mol: [f64; 2],
        cur_mol: [f64; 2],
        style: BracketStyle,
    },
}

pub struct ChemDrawPanel {
    pub scene: RenderScene,
    pub style: DocumentStyle,
    pub library: TemplateLibrary,
    pub active_tool: DrawTool,
    pub snap_angles: bool,
    pub show_grid: bool,
    pub cam_center_mol: [f64; 2],
    pub pixels_per_bond: f32,
    pub selected_atoms: HashSet<usize>,
    pub hover_target: Option<HoverTarget>,
    pub highlighted_nmr_atoms: HashSet<usize>,
    pub peptide_seq_input: String,
    pub loaded_protein_sequence: Vec<String>,
    pub protein_import_max_res: usize,
    pub name_or_smiles_input: String,
    pub active_text_caption: String,
    pub arrow_above_input: String,
    pub arrow_below_input: String,
    pub bracket_sub_input: String,
    pub show_template_gallery: bool,
    pub template_category_filter: TemplateCategory,
    pub template_search_query: String,
    pub show_io_modal: bool,
    pub selected_io_format: IoFormat,
    pub io_text_buffer: String,
    pub last_png_bytes_len: usize,
    pub last_pdf_bytes_len: usize,
    pub show_right_drawer: bool,
    pub show_bottom_nmr_panel: bool,
    pub nmr_tab: NmrViewTab,
    pub spectrometer_mhz: f64,
    pub ref_scale_mmol: f64,
    pub active_molecule_index: usize,
    pub total_molecules: usize,
    pub last_canvas_rect: Option<egui::Rect>,
    pub last_tool_rail_rect: Option<egui::Rect>,
    pub last_tool_slot_rects: Vec<(DrawTool, egui::Rect)>,
    pub last_nmr_tab_rects: [Option<egui::Rect>; 2],
    pub last_hetero_readout_rect: Option<egui::Rect>,
    pub cached_props: MolecularPropertiesSummary,
    pub cached_stoich: Vec<StoichiometryRow>,
    pub cached_1h: Vec<SpectrumSignal1D>,
    pub cached_13c: Vec<SpectrumSignal1D>,
    pub cached_1h_meta: Vec<SignalPredictionMeta>,
    pub cached_13c_meta: Vec<SignalPredictionMeta>,
    pub cached_hetero_shifts: Vec<HeteroShiftPrediction>,
    pub cached_hetero_cal_note: String,
    pub cached_hetero_is_calibrated: bool,
    pub show_conformers_modal: bool,
    pub conformer_count_target: usize,
    pub conformer_seed: u64,
    pub conformer_export_format: ConformerExportFormat,
    pub conformer_summary: Option<ConformerGenSummary>,
    pub conformer_error: Option<String>,
    pub pending_conformer_save: Option<PendingConformerSave>,
    pub prediction_solvent: String,
    pub pending_send_to_1d: Option<SceneSpectrum1D>,
    pub experimental_spectra: Vec<SceneSpectrum1D>,
    pub experimental_spectra_solvents: Vec<Option<String>>,
    pub experimental_solvent: Option<String>,
    pub selected_experimental_idx: Option<usize>,
    pub mirror_experimental: bool,
    pub auto_assign_result: Option<AutoAssign1DResult>,
    pub hovered_atom_idx: Option<usize>,
    pub hovered_peak_idx: Option<usize>,
    pub show_hotkey_legend: bool,
    pub quick_paste_buffer: String,
    pub show_unified_workbench: bool,
    pub live_auto_predict_1d: bool,
    pub prediction_debounce_secs: f64,
    pub last_prediction_time_s: Option<f64>,
    pub prediction_revision: u64,
    pub status_msg: String,
    pub sprout_toast: Option<(String, bool, f64)>,
    _backend: Option<Box<dyn ChemBackendAdapter>>,
    undo_stack: Vec<RenderScene>,
    redo_stack: Vec<RenderScene>,
    scene_dirty: bool,
    pending_live_predict: bool,
    pending_predict_since_s: Option<f64>,
    last_ui_time_s: f64,
    pending_swap_source: Option<usize>,
    drag_state: DragState,
    canvas_hovered_last_frame: bool,
    space_pan_active: bool,
}

impl Default for ChemDrawPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl ChemDrawPanel {
    pub fn new() -> Self {
        let library = TemplateLibrary::default();
        let scene = build_aspirin_hydrolysis_scene(&library);
        let mut panel = Self {
            scene,
            style: DocumentStyle::from_preset(JournalStyle::Acs1996),
            library,
            active_tool: DrawTool::Bond {
                order: BondOrder::Single,
                stereo: BondStereo::None,
            },
            snap_angles: true,
            show_grid: true,
            cam_center_mol: [0.0, 0.0],
            pixels_per_bond: DEFAULT_PIXELS_PER_BOND,
            selected_atoms: HashSet::new(),
            hover_target: None,
            highlighted_nmr_atoms: HashSet::new(),
            peptide_seq_input: "H-Ala-Gly-Phe-OH".to_string(),
            loaded_protein_sequence: Vec::new(),
            protein_import_max_res: 24,
            name_or_smiles_input: "aspirin".to_string(),
            active_text_caption: "Label".to_string(),
            arrow_above_input: "NaOH, H₂O".to_string(),
            arrow_below_input: "25 °C, 95%".to_string(),
            bracket_sub_input: "n".to_string(),
            show_template_gallery: false,
            template_category_filter: TemplateCategory::Rings,
            template_search_query: String::new(),
            show_io_modal: false,
            selected_io_format: IoFormat::MolV2000,
            io_text_buffer: String::new(),
            last_png_bytes_len: 0,
            last_pdf_bytes_len: 0,
            show_right_drawer: true,
            show_bottom_nmr_panel: false,
            nmr_tab: NmrViewTab::Proton1H,
            spectrometer_mhz: 500.0,
            ref_scale_mmol: 1.0,
            active_molecule_index: 0,
            total_molecules: 2,
            last_canvas_rect: None,
            last_tool_rail_rect: None,
            last_tool_slot_rects: Vec::new(),
            last_nmr_tab_rects: [None, None],
            last_hetero_readout_rect: None,
            cached_props: MolecularPropertiesSummary::default(),
            cached_stoich: Vec::new(),
            cached_1h: Vec::new(),
            cached_13c: Vec::new(),
            cached_1h_meta: Vec::new(),
            cached_13c_meta: Vec::new(),
            cached_hetero_shifts: Vec::new(),
            cached_hetero_cal_note: HETERO_RULE_NOTE.to_string(),
            cached_hetero_is_calibrated: false,
            show_conformers_modal: false,
            conformer_count_target: 8,
            conformer_seed: 42,
            conformer_export_format: ConformerExportFormat::Sdf,
            conformer_summary: None,
            conformer_error: None,
            pending_conformer_save: None,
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
            show_hotkey_legend: false,
            quick_paste_buffer: String::new(),
            show_unified_workbench: false,
            live_auto_predict_1d: true,
            prediction_debounce_secs: 0.08,
            last_prediction_time_s: None,
            prediction_revision: 0,
            status_msg: "Ready — aspirin hydrolysis demo loaded.".to_string(),
            sprout_toast: None,
            _backend: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            scene_dirty: false,
            pending_live_predict: false,
            pending_predict_since_s: None,
            last_ui_time_s: 0.0,
            pending_swap_source: None,
            drag_state: DragState::None,
            canvas_hovered_last_frame: false,
            space_pan_active: false,
        };
        panel.fit_camera_to_scene();
        panel.recompute_live_analytics();
        panel
    }

    pub fn new_ethyl_2_acetoxybenzoate_demo() -> Self {
        let mut panel = Self::new();
        panel.load_ethyl_2_acetoxybenzoate_demo();
        panel
    }

    pub fn load_ethyl_2_acetoxybenzoate_demo(&mut self) {
        self.scene = build_ethyl_2_acetoxybenzoate_scene(&self.library);
        self.spectrometer_mhz = 600.13;
        self.prediction_solvent = "CDCl3".to_string();
        self.name_or_smiles_input = "ethyl 2-acetoxybenzoate".to_string();
        self.active_molecule_index = 0;
        self.clear_transient_state();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.scene_dirty = false;
        self.pending_live_predict = false;
        self.pending_predict_since_s = None;
        self.fit_camera_to_scene();
        self.recompute_live_analytics();
        self.status_msg = "Loaded ethyl 2-acetoxybenzoate demo (600.13 MHz, CDCl3).".to_string();
    }

    pub fn set_backend_adapter(&mut self, adapter: Box<dyn ChemBackendAdapter>) {
        self._backend = Some(adapter);
        self.recompute_live_analytics();
    }

    pub fn set_loaded_protein_sequence(&mut self, residues: Vec<String>) {
        self.loaded_protein_sequence = residues;
    }

    pub fn scene(&self) -> &RenderScene {
        &self.scene
    }

    /// Returns `true` when the canvas holds a non-empty molecule that was loaded, drawn, or edited
    /// by the user (i.e. differs from both built-in untouched showcase scenes: the initial aspirin
    /// hydrolysis demo and the ethyl 2-acetoxybenzoate small-molecule showcase demo).
    pub fn has_user_molecule_work(&self) -> bool {
        if self.scene.is_empty() {
            return false;
        }
        if self.scene_dirty || !self.undo_stack.is_empty() {
            return true;
        }
        let same_topology = |a: &RenderScene, b: &RenderScene| -> bool {
            if a.atoms.len() != b.atoms.len() || a.bonds.len() != b.bonds.len() {
                return false;
            }
            a.atoms.iter().zip(b.atoms.iter()).all(|(x, y)| {
                x.label == y.label
                    && x.charge == y.charge
                    && x.radical == y.radical
                    && x.isotope == y.isotope
                    && x.explicit_h == y.explicit_h
            }) && a.bonds.iter().zip(b.bonds.iter()).all(|(x, y)| {
                x.a == y.a && x.b == y.b && x.order == y.order && x.stereo == y.stereo
            })
        };
        let aspirin_demo = build_aspirin_hydrolysis_scene(&self.library);
        if same_topology(&self.scene, &aspirin_demo) {
            return false;
        }
        let ethyl_demo = build_ethyl_2_acetoxybenzoate_scene(&self.library);
        !same_topology(&self.scene, &ethyl_demo)
    }

    pub fn prediction_solvent_opt(&self) -> Option<&str> {
        let trimmed = self.prediction_solvent.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(trimmed)
        }
    }

    pub fn set_prediction_solvent(&mut self, solvent: impl AsRef<str>) {
        let next = solvent.as_ref().trim().to_string();
        if self.prediction_solvent != next {
            self.prediction_solvent = next;
            self.auto_assign_result = None;
            self.recompute_live_analytics();
        }
    }

    pub fn set_experimental_solvent(&mut self, solvent: Option<String>) {
        self.experimental_solvent = solvent.and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() {
                None
            } else {
                Some(t)
            }
        });
    }

    pub fn sync_experimental_spectra_with_solvents(
        &mut self,
        spectra: Vec<SceneSpectrum1D>,
        solvents: Vec<Option<String>>,
        active_trace_idx: usize,
    ) {
        let len = spectra.len();
        self.experimental_spectra = spectra;
        self.experimental_spectra_solvents = (0..len)
            .map(|i| solvents.get(i).cloned().flatten())
            .collect();
        if len == 0 {
            self.selected_experimental_idx = None;
            self.experimental_solvent = None;
        } else {
            let idx = active_trace_idx.min(len - 1);
            self.selected_experimental_idx = Some(idx);
            self.experimental_solvent = self.experimental_spectra_solvents[idx].clone();
            if let Some(ref solv) = self.experimental_solvent {
                let s = solv.clone();
                self.set_prediction_solvent(s);
            }
        }
        self.auto_assign_result = None;
    }

    pub fn set_scene(&mut self, new_scene: RenderScene) {
        self.scene = new_scene;
        self.clear_transient_state();
        self.active_molecule_index = if self.scene.reaction_arrows.is_empty() {
            largest_component_index(&self.scene)
        } else {
            0
        };
        self.scene_dirty = true;
        self.fit_camera_to_scene();
        self.recompute_live_analytics();
    }

    pub fn push_undo(&mut self) {
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.scene.clone());
        self.redo_stack.clear();
        self.auto_assign_result = None;
        self.pending_swap_source = None;
        self.clear_conformer_state();
        self.scene_dirty = true;
    }

    pub fn undo(&mut self) {
        let Some(prev) = self.undo_stack.pop() else {
            self.status_msg = "Nothing to undo.".to_string();
            return;
        };
        if self.redo_stack.len() >= MAX_UNDO_STEPS {
            self.redo_stack.remove(0);
        }
        self.redo_stack.push(self.scene.clone());
        self.scene = prev;
        self.clear_transient_state();
        self.scene_dirty = true;
        self.recompute_live_analytics();
        self.status_msg = format!("Undo ({} steps remaining)", self.undo_stack.len());
    }

    pub fn redo(&mut self) {
        let Some(next) = self.redo_stack.pop() else {
            self.status_msg = "Nothing to redo.".to_string();
            return;
        };
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.scene.clone());
        self.scene = next;
        self.clear_transient_state();
        self.scene_dirty = true;
        self.recompute_live_analytics();
        self.status_msg = format!("Redo ({} steps remaining)", self.redo_stack.len());
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn fit_camera_to_scene(&mut self) {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for a in &self.scene.atoms {
            if a.x.is_finite() && a.y.is_finite() {
                min_x = min_x.min(a.x);
                max_x = max_x.max(a.x);
                min_y = min_y.min(a.y);
                max_y = max_y.max(a.y);
            }
        }
        if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
            self.cam_center_mol = [0.0, 0.0];
            self.pixels_per_bond = DEFAULT_PIXELS_PER_BOND;
            return;
        }
        self.cam_center_mol = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)];
        let span_x = (max_x - min_x).max(2.0) + 2.4;
        let span_y = (max_y - min_y).max(2.0) + 2.4;
        if let Some(rect) = self.last_canvas_rect {
            let sx = rect.width() as f64 / span_x;
            let sy = rect.height() as f64 / span_y;
            self.pixels_per_bond = sx.min(sy).clamp(12.0, 96.0) as f32;
        } else {
            let sx = 720.0 / span_x;
            let sy = 440.0 / span_y;
            self.pixels_per_bond = sx.min(sy).clamp(16.0, 72.0) as f32;
        }
    }

    pub fn next_sprout_direction(&self, atom_idx: usize) -> [f64; 2] {
        let default_angle = BOND_SNAP_DEG.to_radians();
        let default_dir = [default_angle.cos(), default_angle.sin()];
        let Some(atom) = self.scene.atoms.get(atom_idx) else {
            return default_dir;
        };
        let mut incident: Vec<[f64; 2]> = Vec::new();
        for b in &self.scene.bonds {
            let other_idx = if b.a == atom_idx {
                b.b
            } else if b.b == atom_idx {
                b.a
            } else {
                continue;
            };
            if let Some(nb) = self.scene.atoms.get(other_idx) {
                let dx = nb.x - atom.x;
                let dy = nb.y - atom.y;
                let len = dx.hypot(dy);
                if len > 1e-9 && len.is_finite() {
                    incident.push([dx / len, dy / len]);
                }
            }
        }
        if incident.is_empty() {
            return default_dir;
        }
        if incident.len() == 1 {
            let a0 = incident[0][1].atan2(incident[0][0]);
            let cand_a = a0 + 2.0 * PI / 3.0;
            let cand_b = a0 - 2.0 * PI / 3.0;
            let score = |ang: f64| -> f64 {
                let (s, c) = ang.sin_cos();
                // Slight preference for standard 30-degree lattice and rightward/upward orientation.
                let snapped_diff = (ang / default_angle - (ang / default_angle).round()).abs();
                c * 0.15 + s * 0.05 - snapped_diff * 0.10
            };
            let best = if score(cand_a) >= score(cand_b) {
                cand_a
            } else {
                cand_b
            };
            return [best.cos(), best.sin()];
        }
        let mut best_dir = default_dir;
        let mut best_score = f64::NEG_INFINITY;
        for step in 0..12 {
            let ang = (step as f64) * BOND_SNAP_DEG.to_radians();
            let dir = [ang.cos(), ang.sin()];
            let min_sep = incident
                .iter()
                .map(|u| {
                    let dot = (dir[0] * u[0] + dir[1] * u[1]).clamp(-1.0, 1.0);
                    dot.acos()
                })
                .fold(f64::INFINITY, f64::min);
            // Tie-break gently toward 30 deg / upward-right.
            let tie = 1e-4 * (dir[0] * default_dir[0] + dir[1] * default_dir[1]);
            let score = min_sep + tie;
            if score > best_score {
                best_score = score;
                best_dir = dir;
            }
        }
        best_dir
    }

    pub fn clean_2d_structure(&mut self) {
        self.push_undo();
        if let Some(cleaned) = self._backend.as_ref().and_then(|b| b.clean_2d(&self.scene)) {
            self.scene = cleaned;
        } else if !self.scene.atoms.is_empty() {
            let mut mol = scene_to_chem_mol(&self.scene);
            chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
            let mut cleaned = chem_mol_to_scene(&mol);
            // Preserve non-molecular scheme annotations.
            cleaned.reaction_arrows = self.scene.reaction_arrows.clone();
            cleaned.curved_arrows = self.scene.curved_arrows.clone();
            cleaned.brackets = self.scene.brackets.clone();
            cleaned.orbitals = self.scene.orbitals.clone();
            cleaned.tlc_plates = self.scene.tlc_plates.clone();
            cleaned.spectra_1d = self.scene.spectra_1d.clone();
            cleaned.texts = self.scene.texts.clone();
            cleaned.ring_fills = self.scene.ring_fills.clone();
            self.scene = cleaned;
        }
        self.fit_camera_to_scene();
        self.recompute_live_analytics();
        self.status_msg = "Cleaned 2D coordinates.".to_string();
    }

    pub fn build_peptide_from_input(&mut self) {
        let seq = self.peptide_seq_input.trim().to_string();
        if seq.is_empty() {
            self.status_msg = "Peptide sequence is empty.".to_string();
            return;
        }
        let scene_res = match chem_mol::sequences::build_peptide_2d(&seq) {
            Ok(mut mol) => {
                if mol.needs_2d_coords() {
                    chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
                }
                Ok(chem_mol_to_scene(&mol))
            }
            Err(err) => {
                let codes = chem_render::parse_peptide_sequence(&seq);
                if codes.is_empty() {
                    Err(err.message)
                } else {
                    Ok(chem_render::build_peptide_scene(&codes))
                }
            }
        };
        match scene_res {
            Ok(new_scene) => {
                self.push_undo();
                self.set_scene(new_scene);
                self.status_msg = format!("Built peptide: {seq}");
            }
            Err(e) => {
                self.status_msg = format!("Peptide error: {e}");
            }
        }
    }

    pub fn import_from_loaded_protein(&mut self) {
        if self.loaded_protein_sequence.is_empty() {
            self.status_msg = "No protein sequence loaded.".to_string();
            return;
        }
        let limit = self.protein_import_max_res.max(1);
        let slice = &self.loaded_protein_sequence[..self.loaded_protein_sequence.len().min(limit)];
        let joined = slice.join("-");
        self.peptide_seq_input = joined;
        self.build_peptide_from_input();
    }

    pub fn convert_name_or_smiles_to_structure(&mut self) {
        let query = self.name_or_smiles_input.trim().to_string();
        if query.is_empty() {
            self.status_msg = "Enter a name or SMILES.".to_string();
            return;
        }
        if let Some(res) = self
            ._backend
            .as_ref()
            .and_then(|b| b.name_or_smiles_to_scene(&query))
        {
            match res {
                Ok(s) => {
                    self.push_undo();
                    self.set_scene(s);
                    self.status_msg = format!("Converted \"{query}\".");
                }
                Err(e) => self.status_msg = format!("Conversion error: {e}"),
            }
            return;
        }
        let parsed = if query.starts_with("FERRIC-STRUCT:") || query.starts_with("FERRIC-HASH-") {
            Err(chem_mol::graph::ChemError::new(
                "FERRIC-STRUCT / FERRIC-HASH identifiers are one-way structural hashes and cannot be imported; enter InChI=1S/..., SMILES, or a name".to_string(),
            ))
        } else if query.starts_with("InChI=") {
            chem_mol::smiles_inchi::parse_inchi(&query)
        } else if let Ok(mol) = chem_mol::smiles_inchi::parse_smiles(&query) {
            Ok(mol)
        } else if let Ok(am) = chem_analyt::iupac_naming::iupac_name_to_mol(&query) {
            Ok(analyt_mol_to_chem_mol(&am))
        } else if let Some(smi) = chem_analyt::iupac_naming::lookup_common_or_drug_smiles(&query) {
            chem_mol::smiles_inchi::parse_smiles(smi)
        } else {
            Err(chem_mol::graph::ChemError::new(format!(
                "Could not parse \"{query}\" as SMILES or known IUPAC name"
            )))
        };
        match parsed {
            Ok(mut mol) => {
                if mol.needs_2d_coords() {
                    chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
                }
                self.push_undo();
                self.set_scene(chem_mol_to_scene(&mol));
                self.status_msg = format!("Converted \"{query}\".");
            }
            Err(e) => {
                self.status_msg = format!("Conversion failed: {}", e.message);
            }
        }
    }

    pub fn convert_structure_to_name_or_smiles(&mut self) {
        if let Some((name, smiles)) = self
            ._backend
            .as_ref()
            .and_then(|b| b.scene_to_name_and_smiles(&self.scene))
        {
            self.name_or_smiles_input = if !name.is_empty() {
                name.clone()
            } else {
                smiles.clone()
            };
            self.status_msg = if !name.is_empty() && !smiles.is_empty() {
                format!("{name}  |  {smiles}")
            } else {
                self.name_or_smiles_input.clone()
            };
            return;
        }
        let active = self.active_molecule_subgraph();
        let active_note = if self.total_molecules > 1 {
            " (active molecule only)"
        } else {
            ""
        };
        let mol = scene_to_chem_mol(&active);
        let smiles = chem_mol::smiles_inchi::write_canonical_smiles(&mol);
        let am = scene_to_analyt_mol(&active);
        let iupac = chem_analyt::iupac_naming::mol_to_iupac_name(&am).ok();
        if let Some(name) = iupac {
            self.name_or_smiles_input = name.clone();
            self.status_msg = format!("{name}  |  {smiles}{active_note}");
        } else {
            self.name_or_smiles_input = smiles.clone();
            self.status_msg = format!("SMILES: {smiles}{active_note}");
        }
    }

    pub fn build_active_scene_spectrum_1d(&self) -> SceneSpectrum1D {
        let (is_13c, signals, ppm_min, ppm_max, lw_hz, obs_mhz) = match self.nmr_tab {
            NmrViewTab::Proton1H => (
                false,
                self.cached_1h.clone(),
                0.0,
                12.0,
                1.2,
                self.spectrometer_mhz.max(1.0),
            ),
            NmrViewTab::Carbon13C => (
                true,
                self.cached_13c.clone(),
                0.0,
                220.0,
                2.0,
                self.spectrometer_mhz.max(1.0) * 0.251_450_20,
            ),
        };
        let title = if is_13c {
            format!("Predicted 13C NMR ({:.1} MHz)", obs_mhz)
        } else {
            format!("Predicted 1H NMR ({:.1} MHz)", obs_mhz)
        };
        SceneSpectrum1D {
            origin: [self.cam_center_mol[0] - 4.0, self.cam_center_mol[1] - 4.5],
            width_mol: 8.0,
            height_mol: 3.0,
            nucleus: if is_13c {
                "13C".to_string()
            } else {
                "1H".to_string()
            },
            spectrometer_mhz: obs_mhz,
            ppm_min,
            ppm_max,
            linewidth_hz: lw_hz,
            show_integrals: !is_13c,
            show_peak_labels: true,
            title: Some(title),
            signals,
            custom_trace: Vec::new(),
        }
    }

    pub fn embed_1d_spectrum_on_canvas(&mut self) {
        self.push_undo();
        let spec = self.build_active_scene_spectrum_1d();
        self.scene.spectra_1d.push(spec);
        self.status_msg = "Embedded predicted 1D NMR spectrum on canvas.".to_string();
    }

    pub fn send_active_1d_to_suite(&mut self) {
        let spec = self.build_active_scene_spectrum_1d();
        self.pending_send_to_1d = Some(spec);
        self.status_msg = "Queued active 1D NMR spectrum for suite viewer.".to_string();
    }

    pub fn predict_1d_from_smiles_standalone(
        smiles: &str,
        is_13c: bool,
        proton_mhz: f64,
    ) -> Result<(nmr1d::Spectrum1D, String), String> {
        predict_1d_from_smiles_standalone(smiles, is_13c, proton_mhz)
    }

    pub fn predict_1d_from_smiles_standalone_with_solvent(
        smiles: &str,
        is_13c: bool,
        proton_mhz: f64,
        solvent: Option<&str>,
    ) -> Result<(nmr1d::Spectrum1D, String), String> {
        predict_1d_from_smiles_standalone_with_solvent(smiles, is_13c, proton_mhz, solvent)
    }

    pub fn run_auto_assign_1d(&mut self) {
        if self.experimental_spectra.is_empty() {
            self.status_msg = "No experimental 1D spectrum loaded for auto-assignment.".to_string();
            return;
        }
        let exp_idx = self
            .selected_experimental_idx
            .unwrap_or(0)
            .min(self.experimental_spectra.len() - 1);
        let pred_sigs = match self.nmr_tab {
            NmrViewTab::Proton1H => &self.cached_1h,
            NmrViewTab::Carbon13C => &self.cached_13c,
        };
        if pred_sigs.is_empty() {
            self.status_msg = "No predicted signals available for auto-assignment.".to_string();
            return;
        }
        self.auto_assign_result = None;
        self.status_msg = format!(
            "Auto-assign queued against trace {} ({} predicted signals).",
            exp_idx,
            pred_sigs.len()
        );
    }

    pub fn swap_or_lock_nmr_assignment(
        &mut self,
        group_idx: usize,
        target_peak_idx: Option<usize>,
        lock: bool,
    ) {
        if self.auto_assign_result.is_none() {
            self.status_msg = "No auto-assignment result to update.".to_string();
            return;
        }
        if let Some(target) = target_peak_idx {
            self.pending_swap_source = None;
            self.status_msg = format!(
                "Assignment update requested: group {group_idx} -> peak {target} (lock={lock})."
            );
        } else {
            self.pending_swap_source = Some(group_idx);
            self.status_msg = format!("Selected group {group_idx} for assignment swap.");
        }
    }

    pub fn active_molecule_subgraph(&self) -> ChemGraph {
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (sub, _, _) =
            extract_active_molecule_subgraph(&self.scene, &sel, self.active_molecule_index);
        sub
    }

    /// Map from active-molecule local atom indices (`0..sub.atoms.len()`) to whole-canvas
    /// atom indices (`0..self.scene.atoms.len()`).
    pub fn active_molecule_local_to_canvas_map(&self) -> Vec<usize> {
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (_, _, _, l2c) = extract_active_molecule_subgraph_with_map(
            &self.scene,
            &sel,
            self.active_molecule_index,
        );
        l2c
    }

    /// Convert active-molecule local atom indices into whole-canvas atom indices, dropping any
    /// out-of-range indices rather than letting them collide with another fragment.
    pub fn active_local_atoms_to_canvas(&self, local_indices: &[usize]) -> Vec<usize> {
        let l2c = self.active_molecule_local_to_canvas_map();
        local_indices
            .iter()
            .filter_map(|&li| l2c.get(li).copied())
            .collect()
    }

    /// Convert a whole-canvas atom index into an active-molecule local index, or `None` if the
    /// atom belongs to a different fragment on the canvas.
    pub fn canvas_atom_to_active_local(&self, canvas_idx: usize) -> Option<usize> {
        self.active_molecule_local_to_canvas_map()
            .iter()
            .position(|&ci| ci == canvas_idx)
    }

    pub fn recompute_properties_and_nmr(&mut self) {
        self.recompute_live_analytics();
    }

    pub(crate) fn fresh_readonly_snapshot(&self) -> Self {
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (active_scene, active_idx, total_mols) =
            extract_active_molecule_subgraph(&self.scene, &sel, self.active_molecule_index);
        let props_target = properties_target_scene(&self.scene, &active_scene, active_idx);
        let props = self
            ._backend
            .as_ref()
            .and_then(|b| b.compute_properties(props_target.as_ref()))
            .unwrap_or_else(|| compute_properties_from_scene(props_target.as_ref()));
        let stoich = compute_stoich_rows(&self.scene, self.ref_scale_mmol);
        let solvent = self.prediction_solvent_opt();
        let (h1_pairs, c13_pairs) = predict_1h_13c_with_meta_for_scene(
            self._backend.as_deref(),
            &active_scene,
            self.spectrometer_mhz,
            solvent,
        );
        let (h1, h1_meta): (Vec<_>, Vec<_>) = h1_pairs.into_iter().unzip();
        let (c13, c13_meta): (Vec<_>, Vec<_>) = c13_pairs.into_iter().unzip();
        let (hetero_shifts, hetero_is_cal, hetero_cal_note) =
            predict_hetero_shifts_for_scene(&active_scene, &self.prediction_solvent);
        Self {
            scene: self.scene.clone(),
            style: self.style.clone(),
            library: self.library.clone(),
            active_tool: self.active_tool.clone(),
            snap_angles: self.snap_angles,
            show_grid: self.show_grid,
            cam_center_mol: self.cam_center_mol,
            pixels_per_bond: self.pixels_per_bond,
            selected_atoms: self.selected_atoms.clone(),
            hover_target: None,
            highlighted_nmr_atoms: HashSet::new(),
            peptide_seq_input: self.peptide_seq_input.clone(),
            loaded_protein_sequence: self.loaded_protein_sequence.clone(),
            protein_import_max_res: self.protein_import_max_res,
            name_or_smiles_input: self.name_or_smiles_input.clone(),
            active_text_caption: self.active_text_caption.clone(),
            arrow_above_input: self.arrow_above_input.clone(),
            arrow_below_input: self.arrow_below_input.clone(),
            bracket_sub_input: self.bracket_sub_input.clone(),
            show_template_gallery: self.show_template_gallery,
            template_category_filter: self.template_category_filter,
            template_search_query: self.template_search_query.clone(),
            show_io_modal: self.show_io_modal,
            selected_io_format: self.selected_io_format,
            io_text_buffer: self.io_text_buffer.clone(),
            last_png_bytes_len: self.last_png_bytes_len,
            last_pdf_bytes_len: self.last_pdf_bytes_len,
            show_right_drawer: self.show_right_drawer,
            show_bottom_nmr_panel: self.show_bottom_nmr_panel,
            nmr_tab: self.nmr_tab,
            spectrometer_mhz: self.spectrometer_mhz,
            ref_scale_mmol: self.ref_scale_mmol,
            active_molecule_index: active_idx,
            total_molecules: total_mols,
            last_canvas_rect: self.last_canvas_rect,
            last_tool_rail_rect: self.last_tool_rail_rect,
            last_tool_slot_rects: self.last_tool_slot_rects.clone(),
            last_nmr_tab_rects: self.last_nmr_tab_rects,
            last_hetero_readout_rect: self.last_hetero_readout_rect,
            cached_props: props,
            cached_stoich: stoich,
            cached_1h: h1,
            cached_13c: c13,
            cached_1h_meta: h1_meta,
            cached_13c_meta: c13_meta,
            cached_hetero_shifts: hetero_shifts,
            cached_hetero_cal_note: hetero_cal_note,
            cached_hetero_is_calibrated: hetero_is_cal,
            show_conformers_modal: self.show_conformers_modal,
            conformer_count_target: self.conformer_count_target,
            conformer_seed: self.conformer_seed,
            conformer_export_format: self.conformer_export_format,
            conformer_summary: self.conformer_summary.clone(),
            conformer_error: self.conformer_error.clone(),
            pending_conformer_save: None,
            prediction_solvent: self.prediction_solvent.clone(),
            pending_send_to_1d: self.pending_send_to_1d.clone(),
            experimental_spectra: self.experimental_spectra.clone(),
            experimental_spectra_solvents: self.experimental_spectra_solvents.clone(),
            experimental_solvent: self.experimental_solvent.clone(),
            selected_experimental_idx: self.selected_experimental_idx,
            mirror_experimental: self.mirror_experimental,
            auto_assign_result: None,
            hovered_atom_idx: None,
            hovered_peak_idx: None,
            show_hotkey_legend: self.show_hotkey_legend,
            quick_paste_buffer: self.quick_paste_buffer.clone(),
            show_unified_workbench: self.show_unified_workbench,
            live_auto_predict_1d: self.live_auto_predict_1d,
            prediction_debounce_secs: self.prediction_debounce_secs,
            last_prediction_time_s: self.last_prediction_time_s,
            prediction_revision: self.prediction_revision.saturating_add(1),
            status_msg: self.status_msg.clone(),
            sprout_toast: self.sprout_toast.clone(),
            _backend: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            scene_dirty: false,
            pending_live_predict: false,
            pending_predict_since_s: None,
            last_ui_time_s: self.last_ui_time_s,
            pending_swap_source: None,
            drag_state: DragState::None,
            canvas_hovered_last_frame: false,
            space_pan_active: false,
        }
    }

    pub fn recompute_live_analytics(&mut self) {
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (active_scene, active_idx, total_mols) =
            extract_active_molecule_subgraph(&self.scene, &sel, self.active_molecule_index);
        if active_idx != self.active_molecule_index {
            self.clear_conformer_state();
        }
        self.active_molecule_index = active_idx;
        self.total_molecules = total_mols;
        let props_target = properties_target_scene(&self.scene, &active_scene, active_idx);
        self.cached_props = self
            ._backend
            .as_ref()
            .and_then(|b| b.compute_properties(props_target.as_ref()))
            .unwrap_or_else(|| compute_properties_from_scene(props_target.as_ref()));
        self.cached_stoich = compute_stoich_rows(&self.scene, self.ref_scale_mmol);
        let solvent = self.prediction_solvent_opt().map(|s| s.to_string());
        let (h1_pairs, c13_pairs) = predict_1h_13c_with_meta_for_scene(
            self._backend.as_deref(),
            &active_scene,
            self.spectrometer_mhz,
            solvent.as_deref(),
        );
        let (h1, h1_meta): (Vec<_>, Vec<_>) = h1_pairs.into_iter().unzip();
        let (c13, c13_meta): (Vec<_>, Vec<_>) = c13_pairs.into_iter().unzip();
        self.cached_1h = h1;
        self.cached_1h_meta = h1_meta;
        self.cached_13c = c13;
        self.cached_13c_meta = c13_meta;
        let (hetero_shifts, hetero_is_cal, hetero_cal_note) =
            predict_hetero_shifts_for_scene(&active_scene, &self.prediction_solvent);
        self.cached_hetero_shifts = hetero_shifts;
        self.cached_hetero_cal_note = hetero_cal_note;
        self.cached_hetero_is_calibrated = hetero_is_cal;
        self.scene_dirty = false;
        self.pending_live_predict = false;
        self.pending_predict_since_s = None;
        self.prediction_revision = self.prediction_revision.saturating_add(1);
    }

    pub fn mark_structure_or_solvent_edited(&mut self, now_s: f64) {
        self.scene_dirty = true;
        self.pending_live_predict = true;
        self.pending_predict_since_s = Some(now_s);
        self.auto_assign_result = None;
    }

    pub fn is_prediction_debounce_pending(&self) -> bool {
        self.pending_live_predict
    }

    pub fn is_prediction_stale(&self) -> bool {
        self.scene_dirty || self.pending_live_predict
    }

    pub fn set_prediction_solvent_debounced(&mut self, solvent: impl AsRef<str>, now_s: f64) {
        let next = solvent.as_ref().trim().to_string();
        if self.prediction_solvent != next {
            self.prediction_solvent = next;
            self.mark_structure_or_solvent_edited(now_s);
        }
    }

    pub fn tick_debounced_prediction(&mut self, now_s: f64) -> bool {
        if !self.live_auto_predict_1d || !self.pending_live_predict {
            return false;
        }
        let since = self.pending_predict_since_s.unwrap_or(now_s);
        let debounce = self.prediction_debounce_secs.max(0.0);
        if now_s - since + 1e-12 >= debounce {
            self.recompute_live_analytics();
            self.last_prediction_time_s = Some(now_s);
            true
        } else {
            false
        }
    }

    pub fn stamp_quick_ring(&mut self, template_id: &str) {
        struct RingFuseSpec {
            size: usize,
            aromatic: bool,
            hetero: Option<(usize, &'static str)>,
        }
        let lower = template_id.trim().to_ascii_lowercase();
        let fuse_spec: Option<RingFuseSpec> = match lower.as_str() {
            "cyclobutane" => Some(RingFuseSpec {
                size: 4,
                aromatic: false,
                hetero: None,
            }),
            "cyclopentane" => Some(RingFuseSpec {
                size: 5,
                aromatic: false,
                hetero: None,
            }),
            "cyclohexane" => Some(RingFuseSpec {
                size: 6,
                aromatic: false,
                hetero: None,
            }),
            "benzene" => Some(RingFuseSpec {
                size: 6,
                aromatic: true,
                hetero: None,
            }),
            "pyridine" => Some(RingFuseSpec {
                size: 6,
                aromatic: true,
                hetero: Some((2, "N")),
            }),
            _ => None,
        };

        let tpl_scene = self
            .library
            .get(template_id)
            .map(|t| t.scene.clone())
            .or_else(|| {
                fuse_spec.as_ref().map(|spec| {
                    let mut s = regular_polygon_scene(spec.size, 0.0, 0.0, PI * 0.5, spec.aromatic);
                    if let Some((idx, sym)) = spec.hetero {
                        if let Some(a) = s.atoms.get_mut(idx) {
                            a.label = sym.to_string();
                        }
                    }
                    s
                })
            });

        let Some(tpl) = tpl_scene else {
            self.status_msg = format!("Unknown ring template: \"{template_id}\"");
            return;
        };

        self.push_undo();
        if self.selected_atoms.len() == 1 {
            let Some(&anchor) = self.selected_atoms.iter().next() else {
                return;
            };
            if anchor < self.scene.atoms.len() && !tpl.atoms.is_empty() {
                let dir = self.next_sprout_direction(anchor);
                let anchor_pos = [self.scene.atoms[anchor].x, self.scene.atoms[anchor].y];
                let tpl_c = tpl.atom_centroid();
                let max_r = tpl
                    .atoms
                    .iter()
                    .map(|a| (a.x - tpl_c[0]).hypot(a.y - tpl_c[1]))
                    .fold(0.5_f64, f64::max);
                let offset = [
                    anchor_pos[0] + dir[0] * (max_r + 1.0) - tpl_c[0],
                    anchor_pos[1] + dir[1] * (max_r + 1.0) - tpl_c[1],
                ];
                let base = self.scene.merge_at(&tpl, offset[0], offset[1]);
                let mut nearest = base;
                let mut best_d = f64::INFINITY;
                for i in base..self.scene.atoms.len() {
                    let d = (self.scene.atoms[i].x - anchor_pos[0])
                        .hypot(self.scene.atoms[i].y - anchor_pos[1]);
                    if d < best_d {
                        best_d = d;
                        nearest = i;
                    }
                }
                self.scene.add_bond(SceneBond::single(anchor, nearest));
            }
        } else if let (Some(HoverTarget::Bond(bi)), Some(spec)) = (self.hover_target, fuse_spec) {
            if bi < self.scene.bonds.len() {
                let ring_atoms =
                    fuse_polygon_on_bond(&mut self.scene, bi, spec.size, spec.aromatic);
                if let Some((slot, sym)) = spec.hetero {
                    if let Some(&ai) = ring_atoms.get(slot) {
                        if let Some(a) = self.scene.atoms.get_mut(ai) {
                            a.label = sym.to_string();
                        }
                    }
                }
            } else {
                let c = self.scene.atom_centroid();
                self.scene.merge_at(&tpl, c[0] + 3.2, c[1]);
            }
        } else if !self.scene.atoms.is_empty() {
            let c = self.scene.atom_centroid();
            let tc = tpl.atom_centroid();
            self.scene.merge_at(&tpl, c[0] + 3.2 - tc[0], c[1] - tc[1]);
        } else {
            let tc = tpl.atom_centroid();
            self.scene.merge_at(
                &tpl,
                self.cam_center_mol[0] - tc[0],
                self.cam_center_mol[1] - tc[1],
            );
        }

        if self.scene.atoms.len() <= 16 {
            self.fit_camera_to_scene();
        }
        self.recompute_live_analytics();
        self.status_msg = format!("Stamped {template_id}.");
    }

    pub fn implicit_h_count(&self, atom_idx: usize) -> usize {
        if atom_idx >= self.scene.atoms.len() {
            return 0;
        }
        let mol = scene_to_chem_mol(&self.scene);
        mol.implicit_hydrogens(atom_idx) as usize
    }

    /// Export the active molecule subgraph as a canonical SMILES string, if non-empty.
    pub fn active_molecule_smiles(&self) -> Option<String> {
        if self.scene.atoms.is_empty() {
            return None;
        }
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (active_scene, _, _) =
            extract_active_molecule_subgraph(&self.scene, &sel, self.active_molecule_index);
        if active_scene.atoms.is_empty() {
            return None;
        }
        if let Some((_, smi)) = self
            ._backend
            .as_ref()
            .and_then(|b| b.scene_to_name_and_smiles(&active_scene))
        {
            let trimmed = smi.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let mut mol = scene_to_chem_mol(&active_scene);
        let _ = chem_mol::abbreviations::expand_abbreviations(&mut mol);
        let smi = chem_mol::smiles_inchi::write_canonical_smiles(&mol);
        if smi.trim().is_empty() {
            None
        } else {
            Some(smi)
        }
    }

    /// Expand an atom label or NMR functional-group abbreviation (`CF3`, `B(OH)2`, `SiMe3`,
    /// `PO(OEt)2`) at `atom_idx` into explicit covalent atoms while preserving existing bonds.
    pub fn expand_atom_abbreviation(&mut self, atom_idx: usize, label: &str) -> bool {
        if atom_idx >= self.scene.atoms.len() {
            return false;
        }
        let Some(norm) = normalize_nmr_group_label(label) else {
            return false;
        };
        self.push_undo();
        let anchor_label = match norm {
            "CF3" => "C",
            "B(OH)2" => "B",
            "SiMe3" => "Si",
            "PO(OEt)2" => "P",
            _ => return false,
        };
        self.scene.atoms[atom_idx].label = anchor_label.to_string();
        self.scene.atoms[atom_idx].text = None;
        let terminal = self.attach_functional_group_substituents(atom_idx, norm);
        self.selected_atoms.clear();
        self.selected_atoms.insert(terminal);
        self.sprout_toast = None;
        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
        self.recompute_live_analytics();
        self.status_msg = format!("Expanded {norm} at atom #{atom_idx}.");
        true
    }

    pub fn sprout_functional_group(&mut self, group: &str) -> bool {
        let key = group.trim();
        let norm = match key.to_ascii_lowercase().as_str() {
            "oh" => "OH",
            "ome" | "och3" => "OMe",
            "nh2" => "NH2",
            "co2h" | "cooh" => "CO2H",
            "cf3" => "CF3",
            "cn" => "CN",
            "b(oh)2" | "boh2" | "boronic" => "B(OH)2",
            "sime3" | "tms" => "SiMe3",
            "po(oet)2" | "phosphonate" => "PO(OEt)2",
            _ => {
                let msg = format!("Unsupported functional group: \"{key}\"");
                self.status_msg = msg.clone();
                self.sprout_toast = Some((msg, true, self.last_ui_time_s + TOAST_DURATION_SECS));
                return false;
            }
        };

        if self.scene.atoms.is_empty() {
            self.push_undo();
            let anchor = self.scene.add_atom(SceneAtom::carbon(
                self.cam_center_mol[0],
                self.cam_center_mol[1],
            ));
            let terminal = self.attach_functional_group(anchor, norm);
            self.selected_atoms.clear();
            self.selected_atoms.insert(terminal);
            self.sprout_toast = None;
            self.mark_structure_or_solvent_edited(self.last_ui_time_s);
            self.status_msg = format!("Sprouted -{norm} on new carbon anchor.");
            return true;
        }

        let target = if !self.selected_atoms.is_empty() {
            let Some(&sel_idx) = self
                .selected_atoms
                .iter()
                .filter(|&&i| i < self.scene.atoms.len())
                .min()
            else {
                let msg = format!("Cannot sprout -{norm}: no valid atom selected.");
                self.status_msg = msg.clone();
                self.sprout_toast = Some((msg, true, self.last_ui_time_s + TOAST_DURATION_SECS));
                return false;
            };
            if self.implicit_h_count(sel_idx) == 0 {
                let msg = format!(
                    "Cannot attach +{norm}: atom #{sel_idx} has 0 implicit H (quaternary/saturated)."
                );
                self.status_msg = msg.clone();
                self.sprout_toast = Some((msg, true, self.last_ui_time_s + TOAST_DURATION_SECS));
                return false;
            }
            sel_idx
        } else {
            let comps = scene_connected_components(&self.scene);
            let comp = comps
                .get(
                    self.active_molecule_index
                        .min(comps.len().saturating_sub(1)),
                )
                .cloned()
                .unwrap_or_default();
            match comp.into_iter().find(|&i| self.implicit_h_count(i) > 0) {
                Some(idx) => idx,
                None => {
                    self.sprout_toast = Some((
                        format!(
                            "Cannot sprout -{norm}: no atom with implicit H in active molecule."
                        ),
                        true,
                        self.last_ui_time_s + TOAST_DURATION_SECS,
                    ));
                    return false;
                }
            }
        };

        self.push_undo();
        let terminal = self.attach_functional_group(target, norm);
        self.selected_atoms.clear();
        self.selected_atoms.insert(terminal);
        self.sprout_toast = None;
        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
        self.recompute_live_analytics();
        self.status_msg = format!("Sprouted -{norm} at atom #{target}.");
        true
    }

    fn attach_functional_group(&mut self, anchor: usize, norm: &str) -> usize {
        let dir = self.next_sprout_direction(anchor);
        let base_angle = dir[1].atan2(dir[0]);
        let ax = self.scene.atoms[anchor].x;
        let ay = self.scene.atoms[anchor].y;
        let step = |x: f64, y: f64, ang: f64| -> [f64; 2] { [x + ang.cos(), y + ang.sin()] };

        match norm {
            "OH" => {
                let p = step(ax, ay, base_angle);
                let o = self.scene.add_atom(SceneAtom::new("O", p[0], p[1]));
                self.scene.add_bond(SceneBond::single(anchor, o));
                o
            }
            "OMe" => {
                let p1 = step(ax, ay, base_angle);
                let o = self.scene.add_atom(SceneAtom::new("O", p1[0], p1[1]));
                self.scene.add_bond(SceneBond::single(anchor, o));
                let p2 = step(p1[0], p1[1], base_angle + PI / 3.0);
                let c = self.scene.add_atom(SceneAtom::carbon(p2[0], p2[1]));
                self.scene.add_bond(SceneBond::single(o, c));
                c
            }
            "NH2" => {
                let p = step(ax, ay, base_angle);
                let n = self.scene.add_atom(SceneAtom::new("N", p[0], p[1]));
                self.scene.add_bond(SceneBond::single(anchor, n));
                n
            }
            "CO2H" => {
                let pc = step(ax, ay, base_angle);
                let c = self.scene.add_atom(SceneAtom::carbon(pc[0], pc[1]));
                self.scene.add_bond(SceneBond::single(anchor, c));
                let p_o1 = step(pc[0], pc[1], base_angle + PI / 3.0);
                let o1 = self.scene.add_atom(SceneAtom::new("O", p_o1[0], p_o1[1]));
                self.scene.add_bond(SceneBond::double(c, o1));
                let p_o2 = step(pc[0], pc[1], base_angle - PI / 3.0);
                let o2 = self.scene.add_atom(SceneAtom::new("O", p_o2[0], p_o2[1]));
                self.scene.add_bond(SceneBond::single(c, o2));
                o2
            }
            "CF3" => {
                let pc = step(ax, ay, base_angle);
                let c = self.scene.add_atom(SceneAtom::carbon(pc[0], pc[1]));
                self.scene.add_bond(SceneBond::single(anchor, c));
                let mut last = c;
                for offset in [-PI / 3.0, 0.0, PI / 3.0] {
                    let pf = step(pc[0], pc[1], base_angle + offset);
                    let f = self.scene.add_atom(SceneAtom::new("F", pf[0], pf[1]));
                    self.scene.add_bond(SceneBond::single(c, f));
                    last = f;
                }
                last
            }
            "CN" => {
                let pc = step(ax, ay, base_angle);
                let c = self.scene.add_atom(SceneAtom::carbon(pc[0], pc[1]));
                self.scene.add_bond(SceneBond::single(anchor, c));
                let pn = step(pc[0], pc[1], base_angle);
                let n = self.scene.add_atom(SceneAtom::new("N", pn[0], pn[1]));
                self.scene.add_bond(SceneBond::triple(c, n));
                n
            }
            "B(OH)2" => {
                let pb = step(ax, ay, base_angle);
                let b = self.scene.add_atom(SceneAtom::new("B", pb[0], pb[1]));
                self.scene.add_bond(SceneBond::single(anchor, b));
                self.attach_functional_group_substituents(b, "B(OH)2")
            }
            "SiMe3" => {
                let psi = step(ax, ay, base_angle);
                let si = self.scene.add_atom(SceneAtom::new("Si", psi[0], psi[1]));
                self.scene.add_bond(SceneBond::single(anchor, si));
                self.attach_functional_group_substituents(si, "SiMe3")
            }
            "PO(OEt)2" => {
                let pp = step(ax, ay, base_angle);
                let p = self.scene.add_atom(SceneAtom::new("P", pp[0], pp[1]));
                self.scene.add_bond(SceneBond::single(anchor, p));
                self.attach_functional_group_substituents(p, "PO(OEt)2")
            }
            _ => anchor,
        }
    }

    fn attach_functional_group_substituents(&mut self, center: usize, norm: &str) -> usize {
        let dir = self.next_sprout_direction(center);
        let base_angle = dir[1].atan2(dir[0]);
        let cx = self.scene.atoms[center].x;
        let cy = self.scene.atoms[center].y;
        let step = |x: f64, y: f64, ang: f64| -> [f64; 2] { [x + ang.cos(), y + ang.sin()] };
        match norm {
            "CF3" => {
                let mut last = center;
                for offset in [-PI / 3.0, 0.0, PI / 3.0] {
                    let pf = step(cx, cy, base_angle + offset);
                    let f = self.scene.add_atom(SceneAtom::new("F", pf[0], pf[1]));
                    self.scene.add_bond(SceneBond::single(center, f));
                    last = f;
                }
                last
            }
            "B(OH)2" => {
                let mut last = center;
                for offset in [-PI / 3.0, PI / 3.0] {
                    let po = step(cx, cy, base_angle + offset);
                    let o = self.scene.add_atom(SceneAtom::new("O", po[0], po[1]));
                    self.scene.add_bond(SceneBond::single(center, o));
                    last = o;
                }
                last
            }
            "SiMe3" => {
                let mut last = center;
                for offset in [-PI / 3.0, 0.0, PI / 3.0] {
                    let pc = step(cx, cy, base_angle + offset);
                    let c = self.scene.add_atom(SceneAtom::carbon(pc[0], pc[1]));
                    self.scene.add_bond(SceneBond::single(center, c));
                    last = c;
                }
                last
            }
            "PO(OEt)2" => {
                let po0 = step(cx, cy, base_angle + PI / 2.0);
                let o0 = self.scene.add_atom(SceneAtom::new("O", po0[0], po0[1]));
                self.scene.add_bond(SceneBond::double(center, o0));
                let mut last = o0;
                for (arm_off, bend) in [(-PI / 4.0, -PI / 3.0), (PI / 4.0, PI / 3.0)] {
                    let ang = base_angle + arm_off;
                    let po = step(cx, cy, ang);
                    let o = self.scene.add_atom(SceneAtom::new("O", po[0], po[1]));
                    self.scene.add_bond(SceneBond::single(center, o));
                    let pc1 = step(po[0], po[1], ang);
                    let c1 = self.scene.add_atom(SceneAtom::carbon(pc1[0], pc1[1]));
                    self.scene.add_bond(SceneBond::single(o, c1));
                    let pc2 = step(pc1[0], pc1[1], ang + bend);
                    let c2 = self.scene.add_atom(SceneAtom::carbon(pc2[0], pc2[1]));
                    self.scene.add_bond(SceneBond::single(c1, c2));
                    last = c2;
                }
                last
            }
            _ => center,
        }
    }

    pub fn paste_structure_auto(&mut self, raw: &str) -> Result<String, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Paste buffer is empty.".to_string());
        }
        let format = detect_paste_format(trimmed);
        if let Some(res) = self
            ._backend
            .as_ref()
            .and_then(|b| b.import_custom(format, trimmed))
        {
            let scene = res?;
            if format == IoFormat::JcampDx && !scene.spectra_1d.is_empty() {
                for sp in scene.spectra_1d {
                    self.experimental_spectra.push(sp);
                    self.experimental_spectra_solvents.push(None);
                }
                self.selected_experimental_idx =
                    Some(self.experimental_spectra.len().saturating_sub(1));
                self.show_bottom_nmr_panel = true;
                self.auto_assign_result = None;
            } else {
                self.push_undo();
                self.set_scene(scene);
            }
            let prefix = match format {
                IoFormat::MolV2000 => "MOL V2000",
                IoFormat::Sdf => "SDF",
                IoFormat::Smiles => "SMILES",
                IoFormat::InChI => "InChI",
                _ => format.label(),
            };
            let msg = format!("{prefix} pasted ({} atoms).", self.scene.atoms.len());
            self.status_msg = msg.clone();
            return Ok(msg);
        }

        if format == IoFormat::JcampDx {
            let specs = chem_analyt::jcamp_spec1d::read_jcamp(trimmed)?;
            if specs.is_empty() {
                return Err("JCAMP-DX payload contained no spectra.".to_string());
            }
            for sp in specs {
                let solvent = sp.solvent.clone();
                self.experimental_spectra.push(analyt_spectrum_to_scene(sp));
                self.experimental_spectra_solvents.push(solvent);
            }
            let idx = self.experimental_spectra.len().saturating_sub(1);
            self.selected_experimental_idx = Some(idx);
            self.experimental_solvent = self.experimental_spectra_solvents[idx].clone();
            self.show_bottom_nmr_panel = true;
            self.auto_assign_result = None;
            let msg = format!("Imported {}", format.label());
            self.status_msg = msg.clone();
            return Ok(msg);
        }

        let mut mol = parse_mol_with_format(format, trimmed)?;
        if mol.needs_2d_coords() {
            chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
        }
        self.push_undo();
        self.set_scene(chem_mol_to_scene(&mol));
        let prefix = match format {
            IoFormat::MolV2000 => "MOL V2000",
            IoFormat::Sdf => "SDF",
            IoFormat::Smiles => "SMILES",
            IoFormat::InChI => "InChI",
            _ => format.label(),
        };
        let msg = format!("{prefix} pasted ({} atoms).", self.scene.atoms.len());
        self.status_msg = msg.clone();
        Ok(msg)
    }

    pub fn refresh_export_buffer(&mut self) {
        if let Some(res) = self._backend.as_ref().and_then(|b| {
            b.export_custom_with_solvent(
                &self.scene,
                &self.style,
                self.selected_io_format,
                self.prediction_solvent_opt(),
            )
        }) {
            match res {
                Ok(text) => {
                    self.io_text_buffer = text;
                    self.status_msg = format!("Exported {}.", self.selected_io_format.label());
                }
                Err(e) => {
                    self.status_msg = format!("Export failed: {e}");
                }
            }
            return;
        }

        let mol = scene_to_chem_mol(&self.scene);
        match self.selected_io_format {
            IoFormat::MolV2000 => match chem_mol::mol_sdf::write_mol_v2000(&mol) {
                Ok(txt) => {
                    self.io_text_buffer = txt;
                    self.status_msg = "Exported MDL Molfile V2000.".to_string();
                }
                Err(e) => self.status_msg = format!("MOL export failed: {}", e.message),
            },
            IoFormat::Sdf => {
                let rec = chem_mol::mol_sdf::SdfRecord::new(mol, BTreeMap::new());
                self.io_text_buffer = chem_mol::mol_sdf::write_sdf(&[rec]);
                self.status_msg = "Exported SDF.".to_string();
            }
            IoFormat::Smiles => {
                self.io_text_buffer = chem_mol::smiles_inchi::write_canonical_smiles(&mol);
                self.status_msg = "Exported SMILES.".to_string();
            }
            IoFormat::InChI => {
                self.io_text_buffer = chem_mol::smiles_inchi::write_inchi(&mol);
                self.status_msg = "Exported Structure ID (FERRIC-STRUCT, not InChI).".to_string();
            }
            IoFormat::JcampDx => {
                let sp = self.build_active_scene_spectrum_1d();
                let s1d = scene_spectrum_to_analyt(&sp);
                let text = chem_analyt::jcamp_spec1d::write_jcamp_nmr(
                    &s1d,
                    chem_analyt::jcamp_spec1d::JcampCompression::Affn,
                );
                self.io_text_buffer = text;
                self.status_msg = "Exported JCAMP-DX.".to_string();
            }
            IoFormat::Svg => {
                self.io_text_buffer = chem_render::render_scene_svg(&self.scene, &self.style);
                self.status_msg = "Exported SVG.".to_string();
            }
            IoFormat::Pdf => {
                let bytes = chem_render::render_scene_pdf(&self.scene, &self.style);
                self.last_pdf_bytes_len = bytes.len();
                self.io_text_buffer = format!("%PDF-1.4 ({} bytes)", bytes.len());
                self.status_msg = format!("Exported PDF ({} bytes).", bytes.len());
            }
            IoFormat::Png => {
                let bytes = chem_render::render_scene_png_default(&self.scene, &self.style);
                self.last_png_bytes_len = bytes.len();
                self.io_text_buffer = format!("PNG ({} bytes)", bytes.len());
                self.status_msg = format!("Exported PNG ({} bytes).", bytes.len());
            }
        }
    }

    pub fn import_from_buffer(&mut self) {
        if !self.selected_io_format.can_import() {
            self.status_msg = format!("{} is export-only.", self.selected_io_format.label());
            return;
        }
        let raw = self.io_text_buffer.clone();
        if let Some(res) = self
            ._backend
            .as_ref()
            .and_then(|b| b.import_custom(self.selected_io_format, &raw))
        {
            match res {
                Ok(scene) => {
                    self.push_undo();
                    self.set_scene(scene);
                    self.status_msg = format!("Imported {}.", self.selected_io_format.label());
                }
                Err(e) => self.status_msg = format!("Import failed: {e}"),
            }
            return;
        }
        if self.selected_io_format == IoFormat::JcampDx {
            match self.paste_structure_auto(&raw) {
                Ok(msg) => self.status_msg = msg,
                Err(e) => self.status_msg = format!("Import failed: {e}"),
            }
            return;
        }
        match parse_mol_with_format(self.selected_io_format, &raw) {
            Ok(mut mol) => {
                if mol.needs_2d_coords() {
                    chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
                }
                self.push_undo();
                self.set_scene(chem_mol_to_scene(&mol));
                self.status_msg = format!("Imported {}.", self.selected_io_format.label());
            }
            Err(e) => self.status_msg = format!("Import failed: {e}"),
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui) {
        self.ui(ui);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let now_s = ctx.input(|i| i.time);
        self.last_ui_time_s = now_s;
        if let Some((_, _, expiry)) = &self.sprout_toast {
            if now_s >= *expiry {
                self.sprout_toast = None;
            }
        }
        if self.tick_debounced_prediction(now_s) {
            // Live predictions updated cleanly.
        } else if self.is_prediction_debounce_pending() {
            let since = self.pending_predict_since_s.unwrap_or(now_s);
            let rem = (self.prediction_debounce_secs - (now_s - since)).max(0.01);
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(rem));
        }

        self.handle_keyboard_shortcuts(&ctx);

        let full_rect = ui.available_rect_before_wrap();
        ui.vertical(|ui| {
            self.draw_top_toolbar(ui);
            ui.separator();

            let bottom_h = if self.show_bottom_nmr_panel {
                175.0_f32.min((ui.available_height() * 0.35).max(110.0))
            } else {
                0.0
            };
            let main_h = (ui.available_height() - bottom_h - 32.0).max(120.0);

            ui.allocate_ui_with_layout(
                egui::vec2(ui.available_width(), main_h),
                egui::Layout::left_to_right(egui::Align::Min),
                |ui| {
                    self.draw_left_tool_rail(ui);
                    ui.separator();
                    let sep_pad = ui.spacing().item_spacing.x * 2.0 + 12.0;
                    let right_w = if self.show_right_drawer {
                        220.0_f32.min((ui.available_width() * 0.32).max(140.0))
                    } else {
                        0.0
                    };
                    let canvas_w = (ui.available_width() - right_w - sep_pad).max(120.0);
                    let canvas_size = egui::vec2(canvas_w, main_h);
                    self.draw_canvas_area(ui, canvas_size);
                    if self.show_right_drawer {
                        ui.separator();
                        let actual_right_w = ui.available_width().min(right_w).max(120.0);
                        self.draw_right_drawer(ui, actual_right_w, main_h);
                    }
                },
            );

            if self.show_bottom_nmr_panel {
                ui.separator();
                self.draw_bottom_nmr_panel(ui, bottom_h);
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&self.status_msg).size(11.0));
                if self.is_prediction_stale() {
                    ui.label(
                        egui::RichText::new("• predicting...")
                            .size(11.0)
                            .color(egui::Color32::from_rgb(180, 110, 0)),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(18.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Tool: {} | Atoms: {} | Bonds: {} | Mol {}/{}",
                            self.active_tool.short_label(),
                            self.scene.atoms.len(),
                            self.scene.bonds.len(),
                            self.active_molecule_index + 1,
                            self.total_molecules.max(1)
                        ))
                        .size(11.0),
                    );
                });
            });
        });

        self.draw_template_gallery_modal(&ctx);
        self.draw_io_modal(&ctx);
        self.draw_conformers_modal(&ctx);
        if self.show_hotkey_legend {
            self.draw_hotkey_legend_window_in_rect(&ctx, full_rect);
        }
    }

    pub fn draw_hotkey_legend_window(&mut self, ctx: &egui::Context) {
        if !self.show_hotkey_legend {
            return;
        }
        let mut open = self.show_hotkey_legend;
        egui::Window::new("Keyboard Shortcuts")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                render_hotkey_legend_contents(ui);
            });
        self.show_hotkey_legend = open;
    }

    pub fn draw_hotkey_legend_window_in_rect(
        &mut self,
        ctx: &egui::Context,
        bounds_rect: egui::Rect,
    ) {
        if !self.show_hotkey_legend {
            return;
        }
        let mut open = self.show_hotkey_legend;
        egui::Window::new("Keyboard Shortcuts")
            .open(&mut open)
            .constrain_to(bounds_rect)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                render_hotkey_legend_contents(ui);
            });
        self.show_hotkey_legend = open;
    }

    pub fn predict_1d_from_current_scene(
        &mut self,
        is_13c: bool,
        proton_mhz: f64,
    ) -> Result<(nmr1d::Spectrum1D, String), String> {
        let solvent = self.prediction_solvent_opt().map(str::to_string);
        self.predict_1d_from_current_scene_with_solvent(is_13c, proton_mhz, solvent.as_deref())
    }

    pub fn predict_1d_from_current_scene_with_solvent(
        &mut self,
        is_13c: bool,
        proton_mhz: f64,
        solvent: Option<&str>,
    ) -> Result<(nmr1d::Spectrum1D, String), String> {
        if self.is_prediction_stale() {
            self.recompute_live_analytics();
        }
        let active = self.active_molecule_subgraph();
        let active_note = if self.total_molecules > 1 {
            " (active molecule only)"
        } else {
            ""
        };
        if let Some((h1, c13)) = self
            ._backend
            .as_ref()
            .and_then(|b| b.predict_nmr_1h_13c_in_solvent(&active, proton_mhz, solvent))
        {
            let sigs = if is_13c { &c13 } else { &h1 };
            let spec = synthesize_nmr1d_from_signals(sigs, is_13c, proton_mhz, solvent);
            let label = format!(
                "Predicted {} ({:.1} MHz{}){active_note}",
                if is_13c { "13C" } else { "1H" },
                if is_13c {
                    proton_mhz * 0.251_450_20
                } else {
                    proton_mhz
                },
                solvent.map(|s| format!(", {s}")).unwrap_or_default()
            );
            return Ok((spec, label));
        }
        let mol = scene_to_chem_mol(&active);
        let smiles = chem_mol::smiles_inchi::write_canonical_smiles(&mol);
        if smiles.trim().is_empty() {
            return Err("Active molecule is empty.".to_string());
        }
        let (spec, report) =
            predict_1d_from_smiles_standalone_with_solvent(&smiles, is_13c, proton_mhz, solvent)?;
        Ok((spec, format!("{report}{active_note}")))
    }

    fn clear_conformer_state(&mut self) {
        self.conformer_summary = None;
        self.conformer_error = None;
    }

    fn clear_transient_state(&mut self) {
        self.selected_atoms.clear();
        self.highlighted_nmr_atoms.clear();
        self.hover_target = None;
        self.hovered_atom_idx = None;
        self.hovered_peak_idx = None;
        self.auto_assign_result = None;
        self.pending_swap_source = None;
        self.clear_conformer_state();
    }

    fn hit_test(&self, mol_pos: [f64; 2]) -> Option<HoverTarget> {
        let [px, py] = mol_pos;
        if !px.is_finite() || !py.is_finite() {
            return None;
        }

        // 1. Non-multi-center atoms within 0.30 bond lengths.
        let mut best_atom: Option<(usize, f64)> = None;
        for (i, a) in self.scene.atoms.iter().enumerate() {
            if a.is_multi_center() {
                continue;
            }
            let d = (a.x - px).hypot(a.y - py);
            if d < 0.30 && best_atom.is_none_or(|(_, bd)| d < bd) {
                best_atom = Some((i, d));
            }
        }
        if let Some((i, _)) = best_atom {
            return Some(HoverTarget::Atom(i));
        }

        // 2. Bonds within 0.20 bond lengths.
        let mut best_bond: Option<(usize, f64)> = None;
        for (i, b) in self.scene.bonds.iter().enumerate() {
            let (Some(a), Some(c)) = (self.scene.atoms.get(b.a), self.scene.atoms.get(b.b)) else {
                continue;
            };
            let d = point_to_segment_dist([px, py], [a.x, a.y], [c.x, c.y]);
            if d < 0.20 && best_bond.is_none_or(|(_, bd)| d < bd) {
                best_bond = Some((i, d));
            }
        }
        if let Some((i, _)) = best_bond {
            return Some(HoverTarget::Bond(i));
        }

        // 3. Reaction arrows within 0.25 bond lengths.
        for (i, r) in self.scene.reaction_arrows.iter().enumerate() {
            if point_to_segment_dist([px, py], r.from, r.to) < 0.25 {
                return Some(HoverTarget::ReactionArrow(i));
            }
        }

        // 4. Curved arrows within 0.45 of midpoint.
        for (i, c) in self.scene.curved_arrows.iter().enumerate() {
            let mid = [
                0.125 * c.start[0] + 0.375 * c.ctrl1[0] + 0.375 * c.ctrl2[0] + 0.125 * c.end[0],
                0.125 * c.start[1] + 0.375 * c.ctrl1[1] + 0.375 * c.ctrl2[1] + 0.125 * c.end[1],
            ];
            if (mid[0] - px).hypot(mid[1] - py) < 0.45 {
                return Some(HoverTarget::CurvedArrow(i));
            }
        }

        // 5. Orbitals within 0.85 * size_mol.
        for (i, o) in self.scene.orbitals.iter().enumerate() {
            if (o.center[0] - px).hypot(o.center[1] - py) < 0.85 * o.size_mol.abs().max(0.4) {
                return Some(HoverTarget::Orbital(i));
            }
        }

        // 6. TLC plates (axis-aligned bounding box).
        for (i, p) in self.scene.tlc_plates.iter().enumerate() {
            if px >= p.origin[0]
                && px <= p.origin[0] + p.width_mol
                && py >= p.origin[1]
                && py <= p.origin[1] + p.height_mol
            {
                return Some(HoverTarget::TlcPlate(i));
            }
        }

        // 7. Embedded 1D spectra (axis-aligned bounding box).
        for (i, s) in self.scene.spectra_1d.iter().enumerate() {
            if px >= s.origin[0]
                && px <= s.origin[0] + s.width_mol
                && py >= s.origin[1]
                && py <= s.origin[1] + s.height_mol
            {
                return Some(HoverTarget::Spectrum1D(i));
            }
        }

        // 8. Text boxes.
        for (i, t) in self.scene.texts.iter().enumerate() {
            if (t.pos[0] - px).abs() < 1.2 && (t.pos[1] - py).abs() < 0.45 {
                return Some(HoverTarget::Text(i));
            }
        }

        None
    }

    fn mol_to_screen(&self, rect: egui::Rect, mol: [f64; 2]) -> egui::Pos2 {
        let scale = self.pixels_per_bond as f64;
        let sx = rect.center().x as f64 + (mol[0] - self.cam_center_mol[0]) * scale;
        let sy = rect.center().y as f64 - (mol[1] - self.cam_center_mol[1]) * scale;
        egui::pos2(sx as f32, sy as f32)
    }

    fn screen_to_mol(&self, rect: egui::Rect, pos: egui::Pos2) -> [f64; 2] {
        let scale = (self.pixels_per_bond as f64).max(1e-6);
        let mx = self.cam_center_mol[0] + (pos.x as f64 - rect.center().x as f64) / scale;
        let my = self.cam_center_mol[1] - (pos.y as f64 - rect.center().y as f64) / scale;
        [mx, my]
    }

    fn handle_keyboard_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            self.space_pan_active = false;
            return;
        }

        let (
            undo_pressed,
            redo_pressed,
            select_all_pressed,
            delete_pressed,
            escape_pressed,
            f1_pressed,
            space_down,
            paste_texts,
            key_events,
        ) = ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            let shift = i.modifiers.shift;
            let mut undo = cmd && !shift && i.key_pressed(egui::Key::Z);
            let mut redo = (cmd && shift && i.key_pressed(egui::Key::Z))
                || (cmd && i.key_pressed(egui::Key::Y));
            let mut select_all = cmd && i.key_pressed(egui::Key::A);
            let mut del = i.key_pressed(egui::Key::Backspace) || i.key_pressed(egui::Key::Delete);
            let mut esc = i.key_pressed(egui::Key::Escape);
            let mut f1 = i.key_pressed(egui::Key::F1);
            let space = i.key_down(egui::Key::Space);
            let mut pastes = Vec::new();
            let mut keys = Vec::new();
            for ev in &i.events {
                match ev {
                    egui::Event::Paste(text) if !text.trim().is_empty() => {
                        pastes.push(text.clone());
                    }
                    egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } => {
                        let ev_cmd = modifiers.command || modifiers.ctrl || cmd;
                        let ev_shift = modifiers.shift || shift;
                        if *key == egui::Key::Z && ev_cmd && !ev_shift {
                            undo = true;
                        }
                        if (*key == egui::Key::Z && ev_cmd && ev_shift)
                            || (*key == egui::Key::Y && ev_cmd)
                        {
                            redo = true;
                        }
                        if *key == egui::Key::A && ev_cmd {
                            select_all = true;
                        }
                        if *key == egui::Key::Backspace || *key == egui::Key::Delete {
                            del = true;
                        }
                        if *key == egui::Key::Escape {
                            esc = true;
                        }
                        if *key == egui::Key::F1 {
                            f1 = true;
                        }
                        if !ev_cmd {
                            let ch_opt = match key {
                                egui::Key::C => Some('c'),
                                egui::Key::N => Some('n'),
                                egui::Key::O => Some('o'),
                                egui::Key::S => Some('s'),
                                egui::Key::P => Some('p'),
                                egui::Key::F => Some('f'),
                                egui::Key::L => Some('l'),
                                egui::Key::B => Some('b'),
                                egui::Key::I => Some('i'),
                                _ => None,
                            };
                            if let Some(ch) = ch_opt {
                                keys.push((
                                    if ev_shift {
                                        ch.to_ascii_uppercase()
                                    } else {
                                        ch
                                    },
                                    ev_shift,
                                    false,
                                ));
                            }
                        }
                    }
                    egui::Event::Text(t) => {
                        for ch in t.chars() {
                            if !matches!(
                                ch.to_ascii_lowercase(),
                                'c' | 'n' | 'o' | 's' | 'p' | 'f' | 'l' | 'b' | 'i'
                            ) || !keys.iter().any(|&(k, _, _)| k.eq_ignore_ascii_case(&ch))
                            {
                                keys.push((ch, shift, cmd));
                            }
                        }
                    }
                    _ => {}
                }
            }
            (undo, redo, select_all, del, esc, f1, space, pastes, keys)
        });

        self.space_pan_active = space_down;

        if undo_pressed {
            self.undo();
            return;
        }
        if redo_pressed {
            self.redo();
            return;
        }
        for p in paste_texts {
            let _ = self.paste_structure_auto(&p);
        }

        if escape_pressed {
            self.pending_swap_source = None;
            return;
        }

        let target_atom = match self.hover_target {
            Some(HoverTarget::Atom(i)) if i < self.scene.atoms.len() => Some(i),
            _ if self.selected_atoms.len() == 1 => self
                .selected_atoms
                .iter()
                .copied()
                .find(|&i| i < self.scene.atoms.len()),
            _ => None,
        };
        let hovered_bond = match self.hover_target {
            Some(HoverTarget::Bond(i)) if i < self.scene.bonds.len() => Some(i),
            _ => None,
        };

        if self.canvas_hovered_last_frame {
            if select_all_pressed {
                self.selected_atoms = (0..self.scene.atoms.len()).collect();
                self.status_msg = format!("Selected all {} atoms.", self.selected_atoms.len());
            }
            if delete_pressed {
                self.delete_hovered_or_selected();
            }
            if f1_pressed {
                self.show_hotkey_legend = !self.show_hotkey_legend;
            }
        }

        for (ch, shift, cmd) in key_events {
            if cmd {
                continue;
            }
            if ch == '?' && self.canvas_hovered_last_frame {
                self.show_hotkey_legend = !self.show_hotkey_legend;
                continue;
            }
            match ch {
                'v' | 'V' => {
                    self.active_tool = DrawTool::SelectBox;
                    continue;
                }
                '1' => {
                    if let Some(bi) = hovered_bond {
                        self.push_undo();
                        self.scene.bonds[bi].order = BondOrder::Single;
                        self.scene.bonds[bi].stereo = BondStereo::None;
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    } else {
                        self.active_tool = DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::None,
                        };
                    }
                    continue;
                }
                '2' => {
                    if let Some(bi) = hovered_bond {
                        self.push_undo();
                        self.scene.bonds[bi].order = BondOrder::Double;
                        self.scene.bonds[bi].stereo = BondStereo::None;
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    } else {
                        self.active_tool = DrawTool::Bond {
                            order: BondOrder::Double,
                            stereo: BondStereo::None,
                        };
                    }
                    continue;
                }
                '3' => {
                    if let Some(bi) = hovered_bond {
                        self.push_undo();
                        self.scene.bonds[bi].order = BondOrder::Triple;
                        self.scene.bonds[bi].stereo = BondStereo::None;
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    } else {
                        self.active_tool = DrawTool::Bond {
                            order: BondOrder::Triple,
                            stereo: BondStereo::None,
                        };
                    }
                    continue;
                }
                'w' | 'W' => {
                    if let Some(bi) = hovered_bond {
                        self.push_undo();
                        let b = &mut self.scene.bonds[bi];
                        if b.stereo == BondStereo::UpWedge {
                            std::mem::swap(&mut b.a, &mut b.b);
                        } else {
                            b.order = BondOrder::Single;
                            b.stereo = BondStereo::UpWedge;
                        }
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    } else {
                        self.active_tool = DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::UpWedge,
                        };
                    }
                    continue;
                }
                _ => {}
            }

            if let Some(ai) = target_atom {
                match ch {
                    'c' | 'C' => self.set_atom_element(ai, "C"),
                    'n' | 'N' => self.set_atom_element(ai, "N"),
                    'o' | 'O' => self.set_atom_element(ai, "O"),
                    's' | 'S' => self.set_atom_element(ai, "S"),
                    'p' | 'P' => self.set_atom_element(ai, "P"),
                    'f' | 'F' => self.set_atom_element(ai, "F"),
                    'i' | 'I' => self.set_atom_element(ai, "I"),
                    'k' | 'K' => self.set_atom_element(ai, "K"),
                    'h' | 'H' => self.set_atom_element(ai, "H"),
                    'l' | 'L' => self.set_atom_element(ai, "Cl"),
                    'b' if !shift => self.set_atom_element(ai, "Br"),
                    'B' => self.set_atom_element(ai, "B"),
                    '+' | '=' => {
                        self.push_undo();
                        self.scene.atoms[ai].formal_charge_bump(1);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    }
                    '-' => {
                        self.push_undo();
                        self.scene.atoms[ai].formal_charge_bump(-1);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    }
                    'r' | 'R' => {
                        self.toggle_cip_badge(ai);
                    }
                    _ => {}
                }
            } else {
                match ch {
                    'h' | 'H' => {
                        if let Some(bi) = hovered_bond {
                            self.push_undo();
                            let b = &mut self.scene.bonds[bi];
                            if b.stereo == BondStereo::DownHash {
                                std::mem::swap(&mut b.a, &mut b.b);
                            } else {
                                b.order = BondOrder::Single;
                                b.stereo = BondStereo::DownHash;
                            }
                            self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        } else {
                            self.active_tool = DrawTool::Bond {
                                order: BondOrder::Single,
                                stereo: BondStereo::DownHash,
                            };
                        }
                    }
                    'l' | 'L' => self.active_tool = DrawTool::Lasso,
                    't' | 'T' => self.active_tool = DrawTool::TextLabel,
                    '4' => self.stamp_quick_ring("cyclobutane"),
                    '5' => self.stamp_quick_ring("cyclopentane"),
                    '6' => self.stamp_quick_ring("cyclohexane"),
                    'a' | 'A' => self.stamp_quick_ring("benzene"),
                    'y' | 'Y' => self.stamp_quick_ring("pyridine"),
                    _ => {}
                }
            }
        }
    }

    fn set_atom_element(&mut self, ai: usize, symbol: &str) {
        if let Some(a) = self.scene.atoms.get(ai) {
            if a.label == symbol && a.text.is_none() {
                return;
            }
        } else {
            return;
        }
        self.push_undo();
        self.scene.atoms[ai].label = symbol.to_string();
        self.scene.atoms[ai].text = None;
        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
        self.status_msg = format!("Set atom #{ai} to {symbol}.");
    }

    fn toggle_cip_badge(&mut self, ai: usize) {
        if ai >= self.scene.atoms.len() {
            return;
        }
        self.push_undo();
        if self.scene.atoms[ai].cip_label.is_some() {
            self.scene.atoms[ai].cip_label = None;
        } else {
            let mol = scene_to_chem_mol(&self.scene);
            let cip = chem_mol::stereo::perceive_cip(&mol);
            let desc = cip
                .atoms
                .get(&ai)
                .map(|d| d.as_str().to_string())
                .unwrap_or_else(|| "R".to_string());
            self.scene.atoms[ai].cip_label = Some(desc);
        }
    }

    fn delete_hovered_or_selected(&mut self) {
        if !self.selected_atoms.is_empty() {
            self.push_undo();
            let remove_set = self.selected_atoms.clone();
            self.remove_atoms(&remove_set);
            self.selected_atoms.clear();
            self.recompute_live_analytics();
            self.status_msg = format!("Deleted {} atoms.", remove_set.len());
            return;
        }
        match self.hover_target {
            Some(HoverTarget::Atom(i)) if i < self.scene.atoms.len() => {
                self.push_undo();
                let mut set = HashSet::new();
                set.insert(i);
                self.remove_atoms(&set);
                self.hover_target = None;
                self.recompute_live_analytics();
            }
            Some(HoverTarget::Bond(i)) if i < self.scene.bonds.len() => {
                self.push_undo();
                self.scene.bonds.remove(i);
                self.hover_target = None;
                self.recompute_live_analytics();
            }
            Some(HoverTarget::ReactionArrow(i)) if i < self.scene.reaction_arrows.len() => {
                self.push_undo();
                self.scene.reaction_arrows.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::CurvedArrow(i)) if i < self.scene.curved_arrows.len() => {
                self.push_undo();
                self.scene.curved_arrows.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::Bracket(i)) if i < self.scene.brackets.len() => {
                self.push_undo();
                self.scene.brackets.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::Orbital(i)) if i < self.scene.orbitals.len() => {
                self.push_undo();
                self.scene.orbitals.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::TlcPlate(i)) if i < self.scene.tlc_plates.len() => {
                self.push_undo();
                self.scene.tlc_plates.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::Spectrum1D(i)) if i < self.scene.spectra_1d.len() => {
                self.push_undo();
                self.scene.spectra_1d.remove(i);
                self.hover_target = None;
            }
            Some(HoverTarget::Text(i)) if i < self.scene.texts.len() => {
                self.push_undo();
                self.scene.texts.remove(i);
                self.hover_target = None;
            }
            _ => {}
        }
    }

    fn remove_atoms(&mut self, remove_set: &HashSet<usize>) {
        let mut remap = vec![None; self.scene.atoms.len()];
        let mut new_atoms = Vec::new();
        for (i, a) in self.scene.atoms.drain(..).enumerate() {
            if !remove_set.contains(&i) {
                remap[i] = Some(new_atoms.len());
                new_atoms.push(a);
            }
        }
        for a in &mut new_atoms {
            a.multi_center_atoms = a
                .multi_center_atoms
                .iter()
                .filter_map(|&idx| remap.get(idx).copied().flatten())
                .collect();
        }
        self.scene.atoms = new_atoms;
        self.scene.bonds.retain_mut(|b| {
            let (Some(Some(na)), Some(Some(nb))) = (remap.get(b.a), remap.get(b.b)) else {
                return false;
            };
            b.a = *na;
            b.b = *nb;
            true
        });
        self.scene.ring_fills.retain_mut(|rf| {
            rf.atoms = rf
                .atoms
                .iter()
                .filter_map(|&i| remap.get(i).copied().flatten())
                .collect();
            rf.atoms.len() >= 3
        });
        self.scene.aromatic_circles.retain_mut(|ac| {
            *ac = ac
                .iter()
                .filter_map(|&i| remap.get(i).copied().flatten())
                .collect();
            ac.len() >= 3
        });
    }

    fn draw_top_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let quick_btn = ui.button("Quick Sketch");
            egui::Popup::menu(&quick_btn)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(260.0);
                    let lbl = ui.label("Paste SMILES / MOL / SDF");
                    let edit = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.quick_paste_buffer)
                                .desired_width(240.0)
                                .hint_text("e.g. CCO or CCOC(=O)c1ccccc1"),
                        )
                        .labelled_by(lbl.id);
                    if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        let txt = self.quick_paste_buffer.clone();
                        if !txt.trim().is_empty() {
                            if self.paste_structure_auto(&txt).is_ok() {
                                self.quick_paste_buffer.clear();
                            }
                            ui.close();
                        }
                    }
                    if ui.button("Apply").clicked() {
                        let txt = self.quick_paste_buffer.clone();
                        if !txt.trim().is_empty() && self.paste_structure_auto(&txt).is_ok() {
                            self.quick_paste_buffer.clear();
                        }
                        ui.close();
                    }
                });
            ui.menu_button("Edit", |ui| {
                if ui
                    .add_enabled(self.undo_len() > 0, egui::Button::new("Undo"))
                    .clicked()
                {
                    self.undo();
                    ui.close();
                }
                if ui
                    .add_enabled(self.redo_len() > 0, egui::Button::new("Redo"))
                    .clicked()
                {
                    self.redo();
                    ui.close();
                }
                ui.separator();
                if ui.button("Clean 2D").clicked() {
                    self.clean_2d_structure();
                    ui.close();
                }
                if ui.button("Fit").clicked() {
                    self.fit_camera_to_scene();
                    ui.close();
                }
                ui.checkbox(&mut self.snap_angles, "Snap");
                ui.checkbox(&mut self.show_grid, "Grid");
                if ui.button("Demo").clicked() {
                    self.load_ethyl_2_acetoxybenzoate_demo();
                    ui.close();
                }
            });
            ui.menu_button("File", |ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.name_or_smiles_input)
                        .desired_width(180.0)
                        .hint_text("Name / SMILES"),
                );
                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    self.convert_name_or_smiles_to_structure();
                }
                if ui.button("Load").clicked() {
                    self.convert_name_or_smiles_to_structure();
                    ui.close();
                }
                if ui.button("-> Name").clicked() {
                    self.convert_structure_to_name_or_smiles();
                    ui.close();
                }
                ui.separator();
                ui.toggle_value(&mut self.show_template_gallery, "Templates");
                if ui.button("I/O").clicked() {
                    self.show_io_modal = !self.show_io_modal;
                    if self.show_io_modal {
                        self.refresh_export_buffer();
                    }
                    ui.close();
                }
                if ui.button("Generate 3D Conformers (SDF/XYZ)").clicked() {
                    self.generate_3d_conformers();
                    ui.close();
                }
            });
            ui.menu_button("View", |ui| {
                ui.toggle_value(&mut self.show_right_drawer, "Inspector");
                ui.toggle_value(&mut self.show_bottom_nmr_panel, "1D NMR");
                ui.toggle_value(&mut self.show_hotkey_legend, "Shortcuts (?)");
            });
        });
    }

    fn draw_left_tool_rail(&mut self, ui: &mut egui::Ui) {
        self.last_tool_slot_rects.clear();
        let groups: Vec<(&str, Vec<(&str, DrawTool)>)> = vec![
            (
                "Sel",
                vec![
                    ("Select", DrawTool::SelectBox),
                    ("Lasso", DrawTool::Lasso),
                    ("Pan", DrawTool::Pan),
                    ("Eraser", DrawTool::Eraser),
                ],
            ),
            (
                "Bnd",
                vec![
                    (
                        "Single",
                        DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::None,
                        },
                    ),
                    (
                        "Double",
                        DrawTool::Bond {
                            order: BondOrder::Double,
                            stereo: BondStereo::None,
                        },
                    ),
                    (
                        "Triple",
                        DrawTool::Bond {
                            order: BondOrder::Triple,
                            stereo: BondStereo::None,
                        },
                    ),
                    (
                        "Wedge",
                        DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::UpWedge,
                        },
                    ),
                    (
                        "Hash",
                        DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::DownHash,
                        },
                    ),
                    (
                        "Wavy",
                        DrawTool::Bond {
                            order: BondOrder::Single,
                            stereo: BondStereo::Wavy,
                        },
                    ),
                    ("Chain", DrawTool::Chain),
                ],
            ),
            (
                "More",
                vec![
                    (
                        "Benzene",
                        DrawTool::RingStamp {
                            template_id: "benzene".to_string(),
                        },
                    ),
                    (
                        "Cyclohexane",
                        DrawTool::RingStamp {
                            template_id: "cyclohexane".to_string(),
                        },
                    ),
                    (
                        "Cyclopentane",
                        DrawTool::RingStamp {
                            template_id: "cyclopentane".to_string(),
                        },
                    ),
                    (
                        "Pyridine",
                        DrawTool::RingStamp {
                            template_id: "pyridine".to_string(),
                        },
                    ),
                    (
                        "Reaction Arrow",
                        DrawTool::ReactionArrow {
                            kind: ArrowKind::Solid,
                        },
                    ),
                    (
                        "Curved Arrow",
                        DrawTool::CurvedArrow {
                            kind: PushingArrowKind::FullTwoElectron,
                        },
                    ),
                    (
                        "Bracket [ ]",
                        DrawTool::Bracket {
                            style: BracketStyle::Square,
                        },
                    ),
                    (
                        "Orbital",
                        DrawTool::Orbital {
                            orbital_type: OrbitalType::P,
                        },
                    ),
                    ("TLC Plate", DrawTool::TlcPlate),
                    ("Text Label", DrawTool::TextLabel),
                ],
            ),
        ];

        let rail_resp = ui.vertical(|ui| {
            ui.set_width(48.0);
            for (glabel, items) in groups {
                let is_more = glabel == "More";
                let default_tool = items.first().map(|(_, t)| t.clone());
                let mresp = ui.menu_button(glabel, |ui| {
                    for (label, tool) in items {
                        let selected = self.active_tool == tool;
                        let r = ui.selectable_label(selected, label);
                        if r.clicked() {
                            self.active_tool = tool;
                            ui.close();
                        }
                    }
                    if is_more {
                        ui.separator();
                        ui.label(egui::RichText::new("Exotic Nuclei").strong().size(11.0));
                        for &sym in EXOTIC_NUCLEUS_STAMPS {
                            let tool = DrawTool::AtomStamp {
                                symbol: sym.to_string(),
                            };
                            let selected = self.active_tool == tool;
                            let r =
                                ui.selectable_label(selected, egui::RichText::new(sym).size(11.0));
                            if r.clicked() {
                                self.active_tool = tool.clone();
                                self.status_msg = format!(
                                    "Nucleus stamp: {sym} (click atom/canvas or drag to bond)."
                                );
                                ui.close();
                            }
                        }
                        ui.separator();
                        ui.label(egui::RichText::new("NMR Groups").strong().size(11.0));
                        for &fg in NMR_FUNCTIONAL_GROUPS {
                            let r = ui.button(egui::RichText::new(fg).size(11.0));
                            if r.on_hover_text(format!("Sprout -{fg}")).clicked() {
                                self.sprout_functional_group(fg);
                                ui.close();
                            }
                        }
                    }
                });
                if let Some(dt) = default_tool {
                    self.last_tool_slot_rects.push((dt, mresp.response.rect));
                }
                if is_more {
                    for &sym in EXOTIC_NUCLEUS_STAMPS {
                        self.last_tool_slot_rects.push((
                            DrawTool::AtomStamp {
                                symbol: sym.to_string(),
                            },
                            mresp.response.rect,
                        ));
                    }
                }
            }
        });
        self.last_tool_rail_rect = Some(rail_resp.response.rect);
    }

    fn draw_canvas_area(&mut self, ui: &mut egui::Ui, size: egui::Vec2) {
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        self.last_canvas_rect = Some(rect);
        self.canvas_hovered_last_frame = response.hovered();

        let painter = ui.painter_at(rect);
        let bg = self
            .style
            .background
            .map(rgba_to_color32)
            .unwrap_or(egui::Color32::WHITE);
        painter.rect_filled(rect, egui::CornerRadius::same(4), bg);
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(4),
            egui::Stroke::new(1.0, egui::Color32::from_gray(210)),
            egui::StrokeKind::Inside,
        );

        if self.show_grid {
            let step = self.pixels_per_bond.max(12.0);
            let origin_mol = self.screen_to_mol(rect, rect.min);
            let max_mol = self.screen_to_mol(rect, rect.max);
            let gx0 = origin_mol[0].floor() as i64;
            let gx1 = max_mol[0].ceil() as i64;
            let gy0 = max_mol[1].floor() as i64;
            let gy1 = origin_mol[1].ceil() as i64;
            if (gx1 - gx0) < 80 && (gy1 - gy0) < 80 && step >= 12.0 {
                let dot_col = egui::Color32::from_gray(228);
                for gx in gx0..=gx1 {
                    for gy in gy0..=gy1 {
                        let p = self.mol_to_screen(rect, [gx as f64, gy as f64]);
                        if rect.contains(p) {
                            painter.circle_filled(p, 1.0, dot_col);
                        }
                    }
                }
            }
        }

        // Cursor-anchored scroll / pinch zoom when hovered.
        if response.hovered() {
            let (scroll_y, zoom_delta, pointer) = ui.input(|i| {
                (
                    i.smooth_scroll_delta.y,
                    i.zoom_delta(),
                    i.pointer.hover_pos(),
                )
            });
            let scroll_factor = if scroll_y.abs() > 0.1 {
                (1.0 + scroll_y * 0.002).clamp(0.8, 1.25)
            } else {
                1.0
            };
            let factor = (scroll_factor * zoom_delta).clamp(0.5, 2.0);
            if (factor - 1.0).abs() > 1e-4 {
                let anchor_screen = pointer.unwrap_or(rect.center());
                let anchor_mol = self.screen_to_mol(rect, anchor_screen);
                self.pixels_per_bond = (self.pixels_per_bond * factor).clamp(10.0, 120.0);
                let scale_new = (self.pixels_per_bond as f64).max(1e-6);
                let dx_px = (anchor_screen.x - rect.center().x) as f64;
                let dy_px = (anchor_screen.y - rect.center().y) as f64;
                self.cam_center_mol = [
                    anchor_mol[0] - dx_px / scale_new,
                    anchor_mol[1] + dy_px / scale_new,
                ];
            }
        }

        // Hover hit-testing.
        if let Some(pointer) = response.hover_pos() {
            let mol_pos = self.screen_to_mol(rect, pointer);
            self.hover_target = self.hit_test(mol_pos);
            self.hovered_atom_idx = match self.hover_target {
                Some(HoverTarget::Atom(i)) => Some(i),
                _ => None,
            };
        } else if !response.is_pointer_button_down_on() {
            self.hover_target = None;
            self.hovered_atom_idx = None;
        }

        self.handle_canvas_pointer(rect, &response, ui.ctx());
        self.paint_scene(&painter, rect);
        self.paint_drag_preview(&painter, rect);
        self.paint_hetero_shift_readout(&painter, rect);

        // Floating toast notification (auto-expiring).
        if let Some((msg, is_err, _)) = &self.sprout_toast {
            let bg_col = if *is_err {
                egui::Color32::from_rgba_unmultiplied(185, 28, 28, 230)
            } else {
                egui::Color32::from_rgba_unmultiplied(15, 118, 110, 230)
            };
            let toast_pos = egui::pos2(rect.center().x, rect.top() + 24.0);
            let galley = painter.layout_no_wrap(
                msg.clone(),
                egui::FontId::proportional(13.0),
                egui::Color32::WHITE,
            );
            let pill =
                egui::Rect::from_center_size(toast_pos, galley.size() + egui::vec2(20.0, 10.0));
            painter.rect_filled(pill, egui::CornerRadius::same(6), bg_col);
            painter.galley(
                pill.min + egui::vec2(10.0, 5.0),
                galley,
                egui::Color32::WHITE,
            );
        }
    }

    fn handle_canvas_pointer(
        &mut self,
        rect: egui::Rect,
        response: &egui::Response,
        ctx: &egui::Context,
    ) {
        if response.drag_started() {
            // Use press_origin so dragging from near an atom's 0.30 hit-radius edge
            // attaches cleanly instead of snapping to the post-threshold pointer position.
            let Some(pos) = ctx
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos())
            else {
                return;
            };
            let mol_pos = self.screen_to_mol(rect, pos);
            if self.space_pan_active || self.active_tool == DrawTool::Pan {
                self.drag_state = DragState::Pan { last_screen: pos };
                return;
            }
            match &self.active_tool {
                DrawTool::SelectBox => {
                    self.drag_state = DragState::BoxSelect {
                        start_mol: mol_pos,
                        cur_mol: mol_pos,
                    };
                }
                DrawTool::Lasso => {
                    self.drag_state = DragState::Lasso {
                        points_mol: vec![mol_pos],
                    };
                }
                DrawTool::Bond { .. } | DrawTool::Chain => {
                    let (start_atom, start_mol) = match self.hit_test(mol_pos) {
                        Some(HoverTarget::Atom(ai)) => {
                            (ai, [self.scene.atoms[ai].x, self.scene.atoms[ai].y])
                        }
                        _ => {
                            self.push_undo();
                            let ai = self
                                .scene
                                .add_atom(SceneAtom::carbon(mol_pos[0], mol_pos[1]));
                            (ai, mol_pos)
                        }
                    };
                    self.drag_state = DragState::Bond {
                        start_atom,
                        start_mol,
                        cur_mol: start_mol,
                    };
                }
                DrawTool::AtomStamp { symbol } => {
                    let sym = symbol.clone();
                    let (start_atom, start_mol) = match self.hit_test(mol_pos) {
                        Some(HoverTarget::Atom(ai)) => {
                            (ai, [self.scene.atoms[ai].x, self.scene.atoms[ai].y])
                        }
                        _ => {
                            self.push_undo();
                            let ai = self
                                .scene
                                .add_atom(SceneAtom::carbon(mol_pos[0], mol_pos[1]));
                            (ai, mol_pos)
                        }
                    };
                    self.drag_state = DragState::AtomStampBond {
                        start_atom,
                        start_mol,
                        cur_mol: start_mol,
                        symbol: sym,
                    };
                }
                DrawTool::ReactionArrow { kind } => {
                    self.drag_state = DragState::ReactionArrow {
                        start_mol: mol_pos,
                        cur_mol: mol_pos,
                        kind: *kind,
                    };
                }
                DrawTool::CurvedArrow { kind } => {
                    self.drag_state = DragState::CurvedArrow {
                        start_mol: mol_pos,
                        cur_mol: mol_pos,
                        kind: *kind,
                    };
                }
                DrawTool::Bracket { style } => {
                    self.drag_state = DragState::Bracket {
                        start_mol: mol_pos,
                        cur_mol: mol_pos,
                        style: *style,
                    };
                }
                _ => {}
            }
        }

        if response.dragged() {
            let Some(pos) = response.interact_pointer_pos() else {
                return;
            };
            let mol_pos = self.screen_to_mol(rect, pos);
            match &mut self.drag_state {
                DragState::Pan { last_screen } => {
                    let delta = pos - *last_screen;
                    let scale = (self.pixels_per_bond as f64).max(1e-6);
                    self.cam_center_mol[0] -= delta.x as f64 / scale;
                    self.cam_center_mol[1] += delta.y as f64 / scale;
                    *last_screen = pos;
                }
                DragState::BoxSelect { cur_mol, .. } => {
                    *cur_mol = mol_pos;
                }
                DragState::Lasso { points_mol } => {
                    points_mol.push(mol_pos);
                }
                DragState::Bond {
                    start_mol, cur_mol, ..
                }
                | DragState::AtomStampBond {
                    start_mol, cur_mol, ..
                } => {
                    *cur_mol =
                        snap_mol_vector(*start_mol, mol_pos, BOND_SNAP_DEG, self.snap_angles);
                }
                DragState::ReactionArrow {
                    start_mol, cur_mol, ..
                } => {
                    *cur_mol =
                        snap_mol_vector(*start_mol, mol_pos, ARROW_SNAP_DEG, self.snap_angles);
                }
                DragState::CurvedArrow { cur_mol, .. } => {
                    *cur_mol = mol_pos;
                }
                DragState::Bracket { cur_mol, .. } => {
                    *cur_mol = mol_pos;
                }
                DragState::None => {}
            }
        }

        if response.drag_stopped() {
            let finished = std::mem::replace(&mut self.drag_state, DragState::None);
            match finished {
                DragState::BoxSelect { start_mol, cur_mol } => {
                    let min_x = start_mol[0].min(cur_mol[0]);
                    let max_x = start_mol[0].max(cur_mol[0]);
                    let min_y = start_mol[1].min(cur_mol[1]);
                    let max_y = start_mol[1].max(cur_mol[1]);
                    self.selected_atoms.clear();
                    for (i, a) in self.scene.atoms.iter().enumerate() {
                        if a.x >= min_x && a.x <= max_x && a.y >= min_y && a.y <= max_y {
                            self.selected_atoms.insert(i);
                        }
                    }
                }
                DragState::Lasso { points_mol } => {
                    if points_mol.len() >= 3 {
                        self.selected_atoms.clear();
                        for (i, a) in self.scene.atoms.iter().enumerate() {
                            if point_in_polygon([a.x, a.y], &points_mol) {
                                self.selected_atoms.insert(i);
                            }
                        }
                    }
                }
                DragState::Bond {
                    start_atom,
                    start_mol,
                    cur_mol,
                } => {
                    let dist = (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]);
                    if dist >= 0.15 {
                        let (order, stereo) = match self.active_tool {
                            DrawTool::Bond { order, stereo } => (order, stereo),
                            _ => (BondOrder::Single, BondStereo::None),
                        };
                        let end_atom = match self.hit_test(cur_mol) {
                            Some(HoverTarget::Atom(ai)) if ai != start_atom => ai,
                            _ => {
                                self.push_undo();
                                self.scene
                                    .add_atom(SceneAtom::carbon(cur_mol[0], cur_mol[1]))
                            }
                        };
                        if let Some(bi) = self.scene.bonds.iter().position(|b| {
                            (b.a == start_atom && b.b == end_atom)
                                || (b.a == end_atom && b.b == start_atom)
                        }) {
                            self.push_undo();
                            self.scene.bonds[bi].order = match self.scene.bonds[bi].order {
                                BondOrder::Single => BondOrder::Double,
                                BondOrder::Double => BondOrder::Triple,
                                _ => BondOrder::Single,
                            };
                            self.scene.bonds[bi].stereo = BondStereo::None;
                            self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        } else {
                            let mut b = SceneBond::new(start_atom, end_atom, order);
                            b.stereo = stereo;
                            self.scene.add_bond(b);
                            self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        }
                    }
                }
                DragState::AtomStampBond {
                    start_atom,
                    start_mol,
                    cur_mol,
                    symbol,
                } => {
                    let dist = (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]);
                    if dist >= 0.15 {
                        let end_atom = match self.hit_test(cur_mol) {
                            Some(HoverTarget::Atom(ai)) if ai != start_atom => ai,
                            _ => {
                                self.push_undo();
                                self.scene.add_atom(SceneAtom::new(
                                    symbol.clone(),
                                    cur_mol[0],
                                    cur_mol[1],
                                ))
                            }
                        };
                        let exists = self.scene.bonds.iter().any(|b| {
                            (b.a == start_atom && b.b == end_atom)
                                || (b.a == end_atom && b.b == start_atom)
                        });
                        if !exists {
                            self.scene.add_bond(SceneBond::single(start_atom, end_atom));
                        }
                        self.selected_atoms.clear();
                        self.selected_atoms.insert(end_atom);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        self.recompute_live_analytics();
                        self.status_msg = format!("Bonded new {symbol} atom #{end_atom}.");
                    }
                }
                DragState::ReactionArrow {
                    start_mol,
                    cur_mol,
                    kind,
                } => {
                    if (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]) >= 0.2 {
                        self.push_undo();
                        self.scene.reaction_arrows.push(SceneReactionArrow {
                            from: start_mol,
                            to: cur_mol,
                            kind,
                            above_text: if self.arrow_above_input.trim().is_empty() {
                                None
                            } else {
                                Some(self.arrow_above_input.trim().to_string())
                            },
                            below_text: if self.arrow_below_input.trim().is_empty() {
                                None
                            } else {
                                Some(self.arrow_below_input.trim().to_string())
                            },
                            color: None,
                        });
                        self.recompute_live_analytics();
                    }
                }
                DragState::CurvedArrow {
                    start_mol,
                    cur_mol,
                    kind,
                } => {
                    if (cur_mol[0] - start_mol[0]).hypot(cur_mol[1] - start_mol[1]) >= 0.2 {
                        self.push_undo();
                        self.scene
                            .curved_arrows
                            .push(SceneCurvedArrow::from_chord(start_mol, cur_mol, 0.45, kind));
                    }
                }
                DragState::Bracket {
                    start_mol,
                    cur_mol,
                    style,
                } => {
                    self.push_undo();
                    self.scene.brackets.push(SceneBracket {
                        min: [start_mol[0].min(cur_mol[0]), start_mol[1].min(cur_mol[1])],
                        max: [start_mol[0].max(cur_mol[0]), start_mol[1].max(cur_mol[1])],
                        style,
                        subscript: if self.bracket_sub_input.trim().is_empty() {
                            None
                        } else {
                            Some(self.bracket_sub_input.trim().to_string())
                        },
                        superscript: None,
                        color: None,
                    });
                }
                DragState::Pan { .. } | DragState::None => {}
            }
        }

        if response.clicked() {
            let Some(pos) = response.interact_pointer_pos() else {
                return;
            };
            let mol_pos = self.screen_to_mol(rect, pos);
            let hit = self.hit_test(mol_pos);
            match self.active_tool.clone() {
                DrawTool::SelectBox | DrawTool::Lasso => {
                    self.selected_atoms.clear();
                    if let Some(HoverTarget::Atom(ai)) = hit {
                        self.selected_atoms.insert(ai);
                    }
                }
                DrawTool::Bond { order, stereo } => match hit {
                    Some(HoverTarget::Bond(bi)) => {
                        self.push_undo();
                        if stereo != BondStereo::None {
                            self.scene.bonds[bi].order = BondOrder::Single;
                            self.scene.bonds[bi].stereo = stereo;
                        } else if self.scene.bonds[bi].order == order {
                            self.scene.bonds[bi].order = match order {
                                BondOrder::Single => BondOrder::Double,
                                BondOrder::Double => BondOrder::Triple,
                                _ => BondOrder::Single,
                            };
                        } else {
                            self.scene.bonds[bi].order = order;
                            self.scene.bonds[bi].stereo = BondStereo::None;
                        }
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    }
                    Some(HoverTarget::Atom(ai)) => {
                        self.push_undo();
                        let dir = self.next_sprout_direction(ai);
                        let p = [
                            self.scene.atoms[ai].x + dir[0],
                            self.scene.atoms[ai].y + dir[1],
                        ];
                        let nb = self.scene.add_atom(SceneAtom::carbon(p[0], p[1]));
                        let mut b = SceneBond::new(ai, nb, order);
                        b.stereo = stereo;
                        self.scene.add_bond(b);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    }
                    _ => {
                        self.push_undo();
                        let a = self
                            .scene
                            .add_atom(SceneAtom::carbon(mol_pos[0], mol_pos[1]));
                        let ang = BOND_SNAP_DEG.to_radians();
                        let b_idx = self.scene.add_atom(SceneAtom::carbon(
                            mol_pos[0] + ang.cos(),
                            mol_pos[1] + ang.sin(),
                        ));
                        let mut b = SceneBond::new(a, b_idx, order);
                        b.stereo = stereo;
                        self.scene.add_bond(b);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                    }
                },
                DrawTool::AtomStamp { symbol } => match hit {
                    Some(HoverTarget::Atom(ai)) => {
                        self.push_undo();
                        self.scene.atoms[ai].label = symbol.clone();
                        self.scene.atoms[ai].text = None;
                        self.selected_atoms.clear();
                        self.selected_atoms.insert(ai);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        self.recompute_live_analytics();
                        self.status_msg = format!("Changed atom #{ai} to {symbol}.");
                    }
                    _ => {
                        self.push_undo();
                        let ai = self.scene.add_atom(SceneAtom::new(
                            symbol.clone(),
                            mol_pos[0],
                            mol_pos[1],
                        ));
                        self.selected_atoms.clear();
                        self.selected_atoms.insert(ai);
                        self.mark_structure_or_solvent_edited(self.last_ui_time_s);
                        self.recompute_live_analytics();
                        self.status_msg = format!("Placed {symbol} atom #{ai}.");
                    }
                },
                DrawTool::RingStamp { template_id } => {
                    self.hover_target = hit;
                    self.stamp_quick_ring(&template_id);
                }
                DrawTool::Orbital { orbital_type } => {
                    self.push_undo();
                    self.scene.orbitals.push(SceneOrbital {
                        center: mol_pos,
                        size_mol: 1.0,
                        angle_deg: 0.0,
                        orbital_type,
                        shading: OrbitalShading::ShadedAndOpen,
                        color: None,
                    });
                }
                DrawTool::TlcPlate => {
                    self.push_undo();
                    self.scene.tlc_plates.push(SceneTlcPlate {
                        origin: mol_pos,
                        width_mol: 2.6,
                        height_mol: 3.4,
                        lane_labels: vec!["SM".to_string(), "Rxn".to_string()],
                        baseline_frac: 0.15,
                        solvent_front_frac: 0.88,
                        show_rf_scale: true,
                        spots: Vec::new(),
                    });
                }
                DrawTool::TextLabel => {
                    if !self.active_text_caption.trim().is_empty() {
                        self.push_undo();
                        self.scene.texts.push(SceneText {
                            pos: mol_pos,
                            text: self.active_text_caption.trim().to_string(),
                            font_size_pt: None,
                            bold: false,
                            italic: false,
                            centered: true,
                            color: None,
                        });
                    }
                }
                DrawTool::Eraser => {
                    self.hover_target = hit;
                    self.delete_hovered_or_selected();
                }
                _ => {}
            }
        }
    }

    fn paint_scene(&self, painter: &egui::Painter, rect: egui::Rect) {
        let fg = rgba_to_color32(self.style.foreground);
        let ppb = self.pixels_per_bond;

        // Ring fills.
        for rf in &self.scene.ring_fills {
            let pts: Vec<egui::Pos2> = rf
                .atoms
                .iter()
                .filter_map(|&i| self.scene.atoms.get(i))
                .map(|a| self.mol_to_screen(rect, [a.x, a.y]))
                .collect();
            if pts.len() >= 3 {
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    rgba_to_color32(rf.color),
                    egui::Stroke::NONE,
                ));
            }
        }

        // Reaction arrows.
        for (i, arr) in self.scene.reaction_arrows.iter().enumerate() {
            let p1 = self.mol_to_screen(rect, arr.from);
            let p2 = self.mol_to_screen(rect, arr.to);
            let col = if self.hover_target == Some(HoverTarget::ReactionArrow(i)) {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                arr.color.map(rgba_to_color32).unwrap_or(fg)
            };
            painter.line_segment([p1, p2], egui::Stroke::new(1.8, col));
            draw_arrowhead(painter, p1, p2, 8.0, col);
            let mid = egui::pos2(0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y));
            if let Some(txt) = &arr.above_text {
                painter.text(
                    egui::pos2(mid.x, mid.y - 12.0),
                    egui::Align2::CENTER_BOTTOM,
                    txt,
                    egui::FontId::proportional(11.5),
                    col,
                );
            }
            if let Some(txt) = &arr.below_text {
                painter.text(
                    egui::pos2(mid.x, mid.y + 10.0),
                    egui::Align2::CENTER_TOP,
                    txt,
                    egui::FontId::proportional(11.5),
                    col,
                );
            }
        }

        // Curved electron-pushing arrows.
        for (i, c) in self.scene.curved_arrows.iter().enumerate() {
            let col = if self.hover_target == Some(HoverTarget::CurvedArrow(i)) {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                c.color
                    .map(rgba_to_color32)
                    .unwrap_or(egui::Color32::from_rgb(185, 28, 28))
            };
            let steps = 16;
            let mut pts = Vec::with_capacity(steps + 1);
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let u = 1.0 - t;
                let mx = u * u * u * c.start[0]
                    + 3.0 * u * u * t * c.ctrl1[0]
                    + 3.0 * u * t * t * c.ctrl2[0]
                    + t * t * t * c.end[0];
                let my = u * u * u * c.start[1]
                    + 3.0 * u * u * t * c.ctrl1[1]
                    + 3.0 * u * t * t * c.ctrl2[1]
                    + t * t * t * c.end[1];
                pts.push(self.mol_to_screen(rect, [mx, my]));
            }
            if pts.len() >= 2 {
                let prev = pts[pts.len() - 2];
                let end = pts[pts.len() - 1];
                painter.add(egui::Shape::line(pts, egui::Stroke::new(1.3, col)));
                draw_arrowhead(painter, prev, end, 6.0, col);
            }
        }

        // Brackets.
        for (i, br) in self.scene.brackets.iter().enumerate() {
            let p1 = self.mol_to_screen(rect, [br.min[0], br.max[1]]);
            let p2 = self.mol_to_screen(rect, [br.max[0], br.min[1]]);
            let brect = egui::Rect::from_two_pos(p1, p2);
            let col = if self.hover_target == Some(HoverTarget::Bracket(i)) {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                br.color.map(rgba_to_color32).unwrap_or(fg)
            };
            let lip = 8.0_f32;
            painter.line_segment(
                [brect.left_top(), brect.left_bottom()],
                egui::Stroke::new(1.4, col),
            );
            painter.line_segment(
                [brect.left_top(), brect.left_top() + egui::vec2(lip, 0.0)],
                egui::Stroke::new(1.4, col),
            );
            painter.line_segment(
                [
                    brect.left_bottom(),
                    brect.left_bottom() + egui::vec2(lip, 0.0),
                ],
                egui::Stroke::new(1.4, col),
            );
            painter.line_segment(
                [brect.right_top(), brect.right_bottom()],
                egui::Stroke::new(1.4, col),
            );
            painter.line_segment(
                [brect.right_top(), brect.right_top() - egui::vec2(lip, 0.0)],
                egui::Stroke::new(1.4, col),
            );
            painter.line_segment(
                [
                    brect.right_bottom(),
                    brect.right_bottom() - egui::vec2(lip, 0.0),
                ],
                egui::Stroke::new(1.4, col),
            );
            if let Some(sub) = &br.subscript {
                painter.text(
                    brect.right_bottom() + egui::vec2(4.0, 2.0),
                    egui::Align2::LEFT_TOP,
                    sub,
                    egui::FontId::proportional(11.0),
                    col,
                );
            }
        }

        // Orbitals.
        for (i, o) in self.scene.orbitals.iter().enumerate() {
            let c = self.mol_to_screen(rect, o.center);
            let r = (o.size_mol * 0.45) as f32 * ppb;
            let col = if self.hover_target == Some(HoverTarget::Orbital(i)) {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                o.color.map(rgba_to_color32).unwrap_or(fg)
            };
            painter.circle_stroke(c, r.max(4.0), egui::Stroke::new(1.2, col));
        }

        // TLC plates.
        for p in &self.scene.tlc_plates {
            let p1 = self.mol_to_screen(rect, [p.origin[0], p.origin[1] + p.height_mol]);
            let p2 = self.mol_to_screen(rect, [p.origin[0] + p.width_mol, p.origin[1]]);
            let trect = egui::Rect::from_two_pos(p1, p2);
            painter.rect_stroke(
                trect,
                egui::CornerRadius::same(2),
                egui::Stroke::new(1.2, fg),
                egui::StrokeKind::Inside,
            );
            let base_y = trect.bottom() - trect.height() * p.baseline_frac as f32;
            painter.line_segment(
                [
                    egui::pos2(trect.left(), base_y),
                    egui::pos2(trect.right(), base_y),
                ],
                egui::Stroke::new(0.8, egui::Color32::from_gray(140)),
            );
        }

        // Embedded 1D spectra.
        for sp in &self.scene.spectra_1d {
            let p1 = self.mol_to_screen(rect, [sp.origin[0], sp.origin[1] + sp.height_mol]);
            let p2 = self.mol_to_screen(rect, [sp.origin[0] + sp.width_mol, sp.origin[1]]);
            let srect = egui::Rect::from_two_pos(p1, p2);
            painter.rect_filled(
                srect,
                egui::CornerRadius::same(2),
                egui::Color32::from_rgba_unmultiplied(248, 250, 252, 235),
            );
            painter.rect_stroke(
                srect,
                egui::CornerRadius::same(2),
                egui::Stroke::new(1.0, egui::Color32::from_gray(140)),
                egui::StrokeKind::Inside,
            );
            draw_mini_spectrum_sticks(painter, srect, &sp.signals, sp.ppm_min, sp.ppm_max);
        }

        // Aromatic circles.
        for ac in &self.scene.aromatic_circles {
            let pts: Vec<[f64; 2]> = ac
                .iter()
                .filter_map(|&i| self.scene.atoms.get(i))
                .map(|a| [a.x, a.y])
                .collect();
            if pts.len() >= 3 {
                let cx = pts.iter().map(|p| p[0]).sum::<f64>() / pts.len() as f64;
                let cy = pts.iter().map(|p| p[1]).sum::<f64>() / pts.len() as f64;
                let r_mol = pts
                    .iter()
                    .map(|p| (p[0] - cx).hypot(p[1] - cy))
                    .sum::<f64>()
                    / pts.len() as f64
                    * 0.62;
                let center = self.mol_to_screen(rect, [cx, cy]);
                painter.circle_stroke(center, (r_mol as f32) * ppb, egui::Stroke::new(1.2, fg));
            }
        }

        // Bonds.
        for (i, b) in self.scene.bonds.iter().enumerate() {
            let (Some(a), Some(c)) = (self.scene.atoms.get(b.a), self.scene.atoms.get(b.b)) else {
                continue;
            };
            let p1 = self.mol_to_screen(rect, [a.x, a.y]);
            let p2 = self.mol_to_screen(rect, [c.x, c.y]);
            let is_hover = self.hover_target == Some(HoverTarget::Bond(i));
            let col = if is_hover {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                b.color.map(rgba_to_color32).unwrap_or(fg)
            };
            let stroke_w = if is_hover { 2.4 } else { 1.5 };
            let dir = p2 - p1;
            let len = dir.length().max(1e-3);
            let n = egui::vec2(-dir.y / len, dir.x / len);

            match (b.order, b.stereo) {
                (BondOrder::Double, _) => {
                    let off = n * (ppb * 0.085).clamp(2.2, 5.0);
                    painter.line_segment([p1 + off, p2 + off], egui::Stroke::new(stroke_w, col));
                    painter.line_segment([p1 - off, p2 - off], egui::Stroke::new(stroke_w, col));
                }
                (BondOrder::Triple, _) => {
                    let off = n * (ppb * 0.11).clamp(3.0, 6.0);
                    painter.line_segment([p1, p2], egui::Stroke::new(stroke_w, col));
                    painter.line_segment([p1 + off, p2 + off], egui::Stroke::new(stroke_w, col));
                    painter.line_segment([p1 - off, p2 - off], egui::Stroke::new(stroke_w, col));
                }
                (_, BondStereo::UpWedge) => {
                    let w = n * (ppb * 0.12).clamp(3.0, 6.5);
                    painter.add(egui::Shape::convex_polygon(
                        vec![p1, p2 + w, p2 - w],
                        col,
                        egui::Stroke::NONE,
                    ));
                }
                (_, BondStereo::DownHash) => {
                    let w = n * (ppb * 0.12).clamp(3.0, 6.5);
                    let bars = 6;
                    for k in 1..=bars {
                        let t = k as f32 / bars as f32;
                        let mid = p1 + dir * t;
                        painter
                            .line_segment([mid + w * t, mid - w * t], egui::Stroke::new(1.2, col));
                    }
                }
                _ => {
                    painter.line_segment([p1, p2], egui::Stroke::new(stroke_w, col));
                }
            }
        }

        // Precompute bond order sums and neighbor directions for direction-aware atom labels.
        let mut bo_sums = vec![0.0_f64; self.scene.atoms.len()];
        let mut dirs: Vec<Vec<[f64; 2]>> = vec![Vec::new(); self.scene.atoms.len()];
        for b in &self.scene.bonds {
            if let (Some(a), Some(c)) = (self.scene.atoms.get(b.a), self.scene.atoms.get(b.b)) {
                let w = b.order.valence_order();
                bo_sums[b.a] += w;
                bo_sums[b.b] += w;
                let dx = c.x - a.x;
                let dy = c.y - a.y;
                let l = dx.hypot(dy);
                if l > 1e-6 {
                    dirs[b.a].push([dx / l, dy / l]);
                    dirs[b.b].push([-dx / l, -dy / l]);
                }
            }
        }

        // Atoms & highlights.
        for (i, a) in self.scene.atoms.iter().enumerate() {
            let p = self.mol_to_screen(rect, [a.x, a.y]);
            if self.highlighted_nmr_atoms.contains(&i) {
                painter.circle_filled(
                    p,
                    (ppb * 0.34).clamp(8.0, 18.0),
                    egui::Color32::from_rgba_unmultiplied(250, 204, 21, 130),
                );
            }
            if self.selected_atoms.contains(&i) {
                painter.circle_stroke(
                    p,
                    (ppb * 0.28).clamp(7.0, 15.0),
                    egui::Stroke::new(2.0, egui::Color32::from_rgb(37, 99, 235)),
                );
            } else if self.hover_target == Some(HoverTarget::Atom(i)) {
                painter.circle_filled(
                    p,
                    (ppb * 0.24).clamp(6.0, 13.0),
                    egui::Color32::from_rgba_unmultiplied(59, 130, 246, 70),
                );
            }

            if let Some(lbl) = layout_atom_label(
                &a.label,
                a.text.as_deref(),
                a.charge,
                a.radical,
                a.isotope,
                a.explicit_h,
                a.show_carbon,
                bo_sums[i],
                &dirs[i],
                &self.style,
            ) {
                let col = rgba_to_color32(self.style.color_for_element(&a.label, a.color));
                let font_sz =
                    (self.style.atom_label_size_pt as f32 * (ppb / 32.0)).clamp(9.0, 18.0);
                let galley = painter.layout_no_wrap(
                    lbl.plain.clone(),
                    egui::FontId::proportional(font_sz),
                    col,
                );
                let box_rect =
                    egui::Rect::from_center_size(p, galley.size() + egui::vec2(4.0, 1.0));
                let bg = self
                    .style
                    .background
                    .map(rgba_to_color32)
                    .unwrap_or(egui::Color32::WHITE);
                painter.rect_filled(box_rect, egui::CornerRadius::same(2), bg);
                painter.galley(p - galley.size() * 0.5, galley, col);
            }

            if let Some(cip) = &a.cip_label {
                painter.text(
                    p + egui::vec2(8.0, -9.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("({cip})"),
                    egui::FontId::proportional(11.0),
                    egui::Color32::from_rgb(109, 40, 217),
                );
            }
        }

        // Free text labels.
        for (i, t) in self.scene.texts.iter().enumerate() {
            let p = self.mol_to_screen(rect, t.pos);
            let col = if self.hover_target == Some(HoverTarget::Text(i)) {
                egui::Color32::from_rgb(37, 99, 235)
            } else {
                t.color.map(rgba_to_color32).unwrap_or(fg)
            };
            let align = if t.centered {
                egui::Align2::CENTER_CENTER
            } else {
                egui::Align2::LEFT_CENTER
            };
            painter.text(
                p,
                align,
                &t.text,
                egui::FontId::proportional(t.font_size_pt.unwrap_or(12.0) as f32),
                col,
            );
        }
    }

    fn paint_hetero_shift_readout(&mut self, painter: &egui::Painter, rect: egui::Rect) {
        if self.cached_hetero_shifts.is_empty() {
            self.last_hetero_readout_rect = None;
            return;
        }
        let max_lines = 4usize;
        let mut lines = Vec::with_capacity(max_lines + 2);
        let note = self.cached_hetero_cal_note.as_str();
        let any_unfam = self
            .cached_hetero_shifts
            .iter()
            .any(|p| p.familiarity.as_ref().is_some_and(|f| !f.is_familiar));
        lines.push(format!(
            "Heteronuclear Shifts ({}) — {note}",
            self.cached_hetero_shifts.len()
        ));
        for pred in self.cached_hetero_shifts.iter().take(max_lines) {
            let j_str = if pred.couplings.is_empty() {
                "no J listed".to_string()
            } else {
                pred.couplings
                    .iter()
                    .take(2)
                    .map(|c| format!("{} {:.1} Hz", c.label, c.j_hz))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let fam_tag = match pred.familiarity.as_ref() {
                Some(f) if !f.is_familiar => {
                    format!("  [UNFAMILIAR ×{:.1} σ]", f.sigma_multiplier)
                }
                Some(f) if f.insufficient_data => "  [LOW DEV DATA]".to_string(),
                _ => String::new(),
            };
            lines.push(format!(
                "{}: {:.1} ± {:.1} ppm  [{}]  ({}){fam_tag}",
                pred.nucleus.as_str(),
                pred.shift_ppm,
                pred.sigma_ppm,
                pred.environment_label,
                j_str
            ));
        }
        if self.cached_hetero_shifts.len() > max_lines {
            lines.push(format!(
                "+{} more heteronuclear site(s) — open Elucidation Studio",
                self.cached_hetero_shifts.len() - max_lines
            ));
        }
        let font = egui::FontId::proportional(11.0);
        let text_col = egui::Color32::from_rgb(15, 23, 42);
        let header_col = if self.cached_hetero_is_calibrated && !any_unfam {
            egui::Color32::from_rgb(15, 118, 110)
        } else {
            egui::Color32::from_rgb(180, 83, 9)
        };
        let galleys: Vec<_> = lines
            .into_iter()
            .enumerate()
            .map(|(i, s)| {
                let col = if i == 0 { header_col } else { text_col };
                painter.layout_no_wrap(s, font.clone(), col)
            })
            .collect();
        let pad = 8.0_f32;
        let line_gap = 2.0_f32;
        let max_w = galleys
            .iter()
            .map(|g| g.size().x)
            .fold(0.0_f32, f32::max)
            .min((rect.width() - 24.0).max(160.0));
        let total_h: f32 =
            galleys.iter().map(|g| g.size().y).sum::<f32>() + line_gap * (galleys.len() as f32);
        let strip_w = (max_w + 2.0 * pad).min((rect.width() - 16.0).max(160.0));
        let strip_h = total_h + 2.0 * pad;
        let strip_rect = egui::Rect::from_min_size(
            egui::pos2(
                rect.left() + 8.0,
                (rect.bottom() - strip_h - 8.0).max(rect.top() + 8.0),
            ),
            egui::vec2(strip_w, strip_h),
        );
        self.last_hetero_readout_rect = Some(strip_rect);
        let clipped = painter.with_clip_rect(strip_rect);
        clipped.rect_filled(
            strip_rect,
            egui::CornerRadius::same(5),
            egui::Color32::from_rgba_unmultiplied(248, 250, 252, 238),
        );
        clipped.rect_stroke(
            strip_rect,
            egui::CornerRadius::same(5),
            egui::Stroke::new(1.0, header_col),
            egui::StrokeKind::Inside,
        );
        let mut y = strip_rect.top() + pad;
        for g in galleys {
            let h = g.size().y;
            let col = if (y - (strip_rect.top() + pad)).abs() < 0.5 {
                header_col
            } else {
                text_col
            };
            clipped.galley(egui::pos2(strip_rect.left() + pad, y), g, col);
            y += h + line_gap;
        }
    }

    fn paint_drag_preview(&self, painter: &egui::Painter, rect: egui::Rect) {
        let preview_col = egui::Color32::from_rgb(37, 99, 235);
        match &self.drag_state {
            DragState::BoxSelect { start_mol, cur_mol } => {
                let r = egui::Rect::from_two_pos(
                    self.mol_to_screen(rect, *start_mol),
                    self.mol_to_screen(rect, *cur_mol),
                );
                painter.rect_filled(
                    r,
                    egui::CornerRadius::ZERO,
                    egui::Color32::from_rgba_unmultiplied(59, 130, 246, 35),
                );
                painter.rect_stroke(
                    r,
                    egui::CornerRadius::ZERO,
                    egui::Stroke::new(1.0, preview_col),
                    egui::StrokeKind::Inside,
                );
            }
            DragState::Lasso { points_mol } => {
                let pts: Vec<egui::Pos2> = points_mol
                    .iter()
                    .map(|p| self.mol_to_screen(rect, *p))
                    .collect();
                if pts.len() >= 2 {
                    painter.add(egui::Shape::line(pts, egui::Stroke::new(1.2, preview_col)));
                }
            }
            DragState::Bond {
                start_mol, cur_mol, ..
            }
            | DragState::ReactionArrow {
                start_mol, cur_mol, ..
            }
            | DragState::CurvedArrow {
                start_mol, cur_mol, ..
            } => {
                painter.line_segment(
                    [
                        self.mol_to_screen(rect, *start_mol),
                        self.mol_to_screen(rect, *cur_mol),
                    ],
                    egui::Stroke::new(1.6, preview_col),
                );
            }
            DragState::AtomStampBond {
                start_mol,
                cur_mol,
                symbol,
                ..
            } => {
                let p_end = self.mol_to_screen(rect, *cur_mol);
                painter.line_segment(
                    [self.mol_to_screen(rect, *start_mol), p_end],
                    egui::Stroke::new(1.6, preview_col),
                );
                painter.text(
                    p_end + egui::vec2(6.0, -6.0),
                    egui::Align2::LEFT_BOTTOM,
                    symbol,
                    egui::FontId::proportional(11.5),
                    preview_col,
                );
            }
            DragState::Bracket {
                start_mol, cur_mol, ..
            } => {
                let r = egui::Rect::from_two_pos(
                    self.mol_to_screen(rect, *start_mol),
                    self.mol_to_screen(rect, *cur_mol),
                );
                painter.rect_stroke(
                    r,
                    egui::CornerRadius::ZERO,
                    egui::Stroke::new(1.2, preview_col),
                    egui::StrokeKind::Inside,
                );
            }
            DragState::Pan { .. } | DragState::None => {}
        }
    }

    fn draw_right_drawer(&mut self, ui: &mut egui::Ui, width: f32, height: f32) {
        let content_w = (width - 16.0).max(80.0);
        ui.allocate_ui_with_layout(
            egui::vec2(width, height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("chem_canvas_right_drawer")
                    .show(ui, |ui| {
                        ui.set_max_width(content_w);
                        ui.heading(egui::RichText::new("Inspector").size(14.0));
                        ui.separator();

                        ui.label(egui::RichText::new("Journal Style").strong().size(11.0));
                        egui::ComboBox::from_id_salt("chem_canvas_style_combo")
                            .selected_text(self.style.preset.name())
                            .show_ui(ui, |ui| {
                                for &preset in JournalStyle::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut self.style.preset,
                                            preset,
                                            preset.name(),
                                        )
                                        .clicked()
                                    {
                                        let color_by_el = self.style.color_by_element;
                                        self.style = DocumentStyle::from_preset(preset);
                                        self.style.color_by_element = color_by_el;
                                    }
                                }
                            });
                        ui.checkbox(&mut self.style.color_by_element, "Color by element");
                        ui.separator();

                        let props_heading = if self.total_molecules <= 1 {
                            "Properties"
                        } else if !self.scene.reaction_arrows.is_empty() {
                            "Properties (active side)"
                        } else {
                            "Properties (all components)"
                        };
                        ui.label(egui::RichText::new(props_heading).strong().size(11.0));
                        let p = &self.cached_props;
                        ui.label(format!("Formula: {}", p.formula_hill));
                        ui.label(format!("MW: {:.2} g/mol", p.molecular_weight));
                        ui.label(format!("Exact: {:.4} Da", p.exact_mass));
                        ui.label(format!(
                            "Heavy: {} | Rings: {} | HBD: {} | HBA: {}",
                            p.heavy_atoms, p.rings, p.h_bond_donors, p.h_bond_acceptors
                        ));
                        if !p.elemental_analysis.is_empty() {
                            ui.label(egui::RichText::new(&p.elemental_analysis).size(11.0));
                        }
                        ui.separator();

                        ui.label(egui::RichText::new("Sprout Group").strong().size(11.0));
                        ui.horizontal_wrapped(|ui| {
                            for fg in [
                                "OH", "OMe", "NH2", "CO2H", "CF3", "CN", "B(OH)2", "SiMe3",
                                "PO(OEt)2",
                            ] {
                                if ui.small_button(fg).clicked() {
                                    self.sprout_functional_group(fg);
                                }
                            }
                        });
                        ui.label(egui::RichText::new("Quick Rings").strong().size(11.0));
                        ui.horizontal_wrapped(|ui| {
                            for (lbl, id) in [
                                ("4", "cyclobutane"),
                                ("5", "cyclopentane"),
                                ("6", "cyclohexane"),
                                ("Ph", "benzene"),
                                ("Py", "pyridine"),
                            ] {
                                if ui.small_button(lbl).clicked() {
                                    self.stamp_quick_ring(id);
                                }
                            }
                        });
                        ui.separator();

                        ui.label(egui::RichText::new("Peptide Builder").strong().size(11.0));
                        ui.text_edit_singleline(&mut self.peptide_seq_input);
                        ui.horizontal(|ui| {
                            if ui.small_button("Build").clicked() {
                                self.build_peptide_from_input();
                            }
                            if ui
                                .add_enabled(
                                    !self.loaded_protein_sequence.is_empty(),
                                    egui::Button::new(
                                        egui::RichText::new("From Protein").size(11.0),
                                    ),
                                )
                                .clicked()
                            {
                                self.import_from_loaded_protein();
                            }
                        });
                        ui.separator();

                        if !self.cached_stoich.is_empty() {
                            ui.label(egui::RichText::new("Stoichiometry").strong().size(11.0));
                            for row in &self.cached_stoich {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(format!(
                                            "{}: {} ({:.1} g/mol, {:.1} mg)",
                                            row.role, row.formula, row.mw, row.mass_mg
                                        ))
                                        .size(11.0),
                                    )
                                    .wrap(),
                                );
                            }
                            ui.separator();
                        }

                        ui.label(egui::RichText::new("3D Conformers").strong().size(11.0));
                        let btn_w = content_w.min(ui.available_width()).max(80.0);
                        if ui
                            .add_sized(
                                [btn_w, 28.0],
                                egui::Button::new(
                                    egui::RichText::new("Generate 3D Conformers (SDF/XYZ)")
                                        .size(11.0),
                                )
                                .wrap(),
                            )
                            .clicked()
                        {
                            self.generate_3d_conformers();
                        }
                        if let Some(ref summary) = self.conformer_summary {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} conf | E₀ {:.2} kcal/mol | N_eff {:.2}",
                                    summary.conformer_count,
                                    summary.lowest_energy_kcal_mol,
                                    summary.boltzmann_n_eff
                                ))
                                .size(11.0),
                            );
                        }
                    });
            },
        );
    }

    fn draw_bottom_nmr_panel(&mut self, ui: &mut egui::Ui, height: f32) {
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.horizontal(|ui| {
                    let r1 = ui.selectable_label(self.nmr_tab == NmrViewTab::Proton1H, "1H NMR");
                    let r2 = ui.selectable_label(self.nmr_tab == NmrViewTab::Carbon13C, "13C NMR");
                    self.last_nmr_tab_rects = [Some(r1.rect), Some(r2.rect)];
                    if r1.clicked() {
                        self.nmr_tab = NmrViewTab::Proton1H;
                    }
                    if r2.clicked() {
                        self.nmr_tab = NmrViewTab::Carbon13C;
                    }
                    ui.separator();
                    let cur_solv = self.prediction_solvent.clone();
                    egui::ComboBox::from_id_salt("chem_canvas_solvent_combo")
                        .selected_text(if cur_solv.is_empty() {
                            "None"
                        } else {
                            cur_solv.as_str()
                        })
                        .show_ui(ui, |ui| {
                            for &s in KNOWN_SOLVENTS {
                                if ui.selectable_label(cur_solv == s, s).clicked() {
                                    self.set_prediction_solvent_debounced(s, self.last_ui_time_s);
                                }
                            }
                        });
                    ui.menu_button("Actions", |ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.spectrometer_mhz)
                                .speed(1.0)
                                .range(60.0..=1200.0)
                                .suffix(" MHz"),
                        );
                        ui.checkbox(&mut self.mirror_experimental, "Mirror");
                        if ui.button("Embed").clicked() {
                            self.embed_1d_spectrum_on_canvas();
                            ui.close();
                        }
                        if ui.button("Send 1D").clicked() {
                            self.send_active_1d_to_suite();
                            ui.close();
                        }
                        if ui.button("Auto-Assign").clicked() {
                            self.run_auto_assign_1d();
                            ui.close();
                        }
                    });
                });

                let (sigs, metas, ppm_min, ppm_max, nuc_lbl) = match self.nmr_tab {
                    NmrViewTab::Proton1H => {
                        (&self.cached_1h, &self.cached_1h_meta, 0.0, 12.0, "1H")
                    }
                    NmrViewTab::Carbon13C => {
                        (&self.cached_13c, &self.cached_13c_meta, 0.0, 220.0, "13C")
                    }
                };
                let mut unfam_alerts: Vec<String> = Vec::new();
                let mut has_insuff_data = false;
                for (sig, meta) in sigs.iter().zip(metas.iter()) {
                    if let Some(ref f) = meta.familiarity {
                        if !f.is_familiar {
                            let reason = f.reason.as_deref().unwrap_or("unfamiliar environment");
                            unfam_alerts.push(format!(
                                "{nuc_lbl} {:.2} ppm (±{:.2}, ×{:.1} σ): {reason}",
                                sig.ppm, meta.sd_ppm, f.sigma_multiplier
                            ));
                        } else if f.insufficient_data {
                            has_insuff_data = true;
                        }
                    }
                }
                let mut extra_h = 0.0_f32;
                if !unfam_alerts.is_empty() {
                    let msg = format!(
                        "Unfamiliar chemistry warning — uncertainty widened (not calibrated): {}",
                        unfam_alerts.join("; ")
                    );
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(254, 243, 199))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(180, 83, 9)))
                        .corner_radius(egui::CornerRadius::same(3))
                        .inner_margin(egui::Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(msg)
                                    .size(10.5)
                                    .color(egui::Color32::from_rgb(120, 53, 15)),
                            );
                        });
                    extra_h += 24.0;
                } else if has_insuff_data {
                    ui.label(
                        egui::RichText::new(format!(
                            "{nuc_lbl}: insufficient dev data — uncertainty not calibrated"
                        ))
                        .size(10.5)
                        .color(egui::Color32::from_rgb(180, 83, 9)),
                    );
                    extra_h += 16.0;
                }
                let plot_h = (height - 46.0 - extra_h).max(48.0);
                let (plot_rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), plot_h),
                    egui::Sense::hover(),
                );
                let painter = ui.painter_at(plot_rect);
                painter.rect_filled(
                    plot_rect,
                    egui::CornerRadius::same(3),
                    egui::Color32::from_gray(250),
                );
                painter.rect_stroke(
                    plot_rect,
                    egui::CornerRadius::same(3),
                    egui::Stroke::new(1.0, egui::Color32::from_gray(210)),
                    egui::StrokeKind::Inside,
                );
                draw_mini_spectrum_sticks(&painter, plot_rect, sigs, ppm_min, ppm_max);
                if !unfam_alerts.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        for (sig, meta) in sigs.iter().zip(metas.iter()) {
                            if let Some(ref f) = meta.familiarity {
                                if !f.is_familiar {
                                    let reason =
                                        f.reason.as_deref().unwrap_or("unfamiliar environment");
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.2} ppm ±{:.2} Unfamiliar (×{:.1} σ)",
                                            sig.ppm, meta.sd_ppm, f.sigma_multiplier
                                        ))
                                        .size(10.0)
                                        .strong()
                                        .color(egui::Color32::from_rgb(180, 83, 9)),
                                    )
                                    .on_hover_text(reason);
                                }
                            }
                        }
                    });
                }
            },
        );
    }

    fn draw_template_gallery_modal(&mut self, ctx: &egui::Context) {
        if !self.show_template_gallery {
            return;
        }
        let mut open = self.show_template_gallery;
        let mut chosen_id: Option<String> = None;
        egui::Window::new("Template Gallery")
            .open(&mut open)
            .default_size([460.0, 320.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Search:");
                    ui.text_edit_singleline(&mut self.template_search_query);
                });
                ui.horizontal_wrapped(|ui| {
                    for &cat in TemplateCategory::ALL {
                        ui.selectable_value(&mut self.template_category_filter, cat, cat.name());
                    }
                });
                ui.separator();
                let list = if self.template_search_query.trim().is_empty() {
                    self.library.by_category(self.template_category_filter)
                } else {
                    self.library.search(&self.template_search_query)
                };
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for tpl in list {
                            if ui.button(&tpl.name).clicked() {
                                chosen_id = Some(tpl.id.clone());
                            }
                        }
                    });
                });
            });
        self.show_template_gallery = open;
        if let Some(id) = chosen_id {
            self.stamp_quick_ring(&id);
        }
    }

    fn draw_io_modal(&mut self, ctx: &egui::Context) {
        if !self.show_io_modal {
            return;
        }
        let mut open = self.show_io_modal;
        let mut do_export = false;
        let mut do_import = false;
        egui::Window::new("Import / Export")
            .open(&mut open)
            .default_size([520.0, 360.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("chem_canvas_io_fmt_combo")
                        .selected_text(self.selected_io_format.label())
                        .show_ui(ui, |ui| {
                            for &fmt in IoFormat::ALL {
                                ui.selectable_value(&mut self.selected_io_format, fmt, fmt.label());
                            }
                        });
                    if ui.button("Refresh Export").clicked() {
                        do_export = true;
                    }
                    if ui
                        .add_enabled(
                            self.selected_io_format.can_import(),
                            egui::Button::new("Import"),
                        )
                        .clicked()
                    {
                        do_import = true;
                    }
                });
                ui.separator();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(&mut self.io_text_buffer)
                            .font(egui::TextStyle::Monospace)
                            .desired_rows(14)
                            .desired_width(f32::INFINITY),
                    );
                });
            });
        self.show_io_modal = open;
        if do_export {
            self.refresh_export_buffer();
        }
        if do_import {
            self.import_from_buffer();
        }
    }

    /// Generate a deterministic 3D conformer ensemble for the active molecule subgraph using
    /// the pure-Rust distance-geometry + UFF-inspired force-field engine and open the modal.
    pub fn generate_3d_conformers(&mut self) {
        self.show_conformers_modal = true;
        self.conformer_error = None;
        let sel: BTreeSet<u32> = self.selected_atoms.iter().map(|&i| i as u32).collect();
        let (active_scene, _, _) =
            extract_active_molecule_subgraph(&self.scene, &sel, self.active_molecule_index);
        if active_scene.atoms.is_empty() {
            self.conformer_summary = None;
            self.conformer_error =
                Some("Active molecule is empty; draw or load a structure first.".to_string());
            self.status_msg = "3D conformer generation failed: empty molecule.".to_string();
            return;
        }
        let cm = scene_to_chem_mol(&active_scene);
        let amol = AnalytMol::from(&cm);
        let n_conf = self
            .conformer_count_target
            .clamp(1, MAX_CONFORMER_GEN_COUNT);
        let cfg = ConformerGenConfig {
            n_conformers: n_conf,
            max_attempts: (n_conf * 3).max(24),
            seed: self.conformer_seed,
            temperature_k: DEFAULT_TEMPERATURE_K,
            ..ConformerGenConfig::default()
        };
        match generate_conformers(&amol, &cfg) {
            Ok(gen) => {
                let conformers = &gen.ensemble.conformers;
                if conformers.is_empty() {
                    self.conformer_summary = None;
                    self.conformer_error = Some("No valid 3D conformers converged.".to_string());
                    self.status_msg = "3D conformer generation produced 0 conformers.".to_string();
                    return;
                }
                let lowest_e = conformers
                    .iter()
                    .map(|c| c.energy_kcal_mol)
                    .fold(f64::INFINITY, f64::min);
                let weights = gen
                    .ensemble
                    .boltzmann_weights(DEFAULT_TEMPERATURE_K)
                    .unwrap_or_else(|_| vec![1.0 / (conformers.len() as f64); conformers.len()]);
                let sum_w2: f64 = weights.iter().map(|w| w * w).sum();
                let n_eff = if sum_w2 > 0.0 && sum_w2.is_finite() {
                    1.0 / sum_w2
                } else {
                    1.0
                };
                let title_base = chem_analyt::iupac_naming::mol_to_iupac_name(&amol)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        let mut expanded = cm.clone();
                        if expanded.atoms.iter().any(|a| a.superatom_label.is_some()) {
                            let _ = chem_mol::abbreviations::expand_abbreviations(&mut expanded);
                        }
                        let formula = expanded.hill_formula();
                        let trimmed = formula.trim();
                        (!trimmed.is_empty()).then(|| trimmed.to_string())
                    })
                    .unwrap_or_else(|| "ferric_mol".to_string());
                let mut sdf_text = String::new();
                let mut xyz_text = String::new();
                for (idx, conf) in conformers.iter().enumerate() {
                    let title = format!("{title_base}_conf{}", idx + 1);
                    sdf_text.push_str(&conformer_to_sdf_block(&title, conf));
                    xyz_text.push_str(&conformer_to_xyz(conf));
                }
                self.status_msg = format!(
                    "Generated {} 3D conformer(s) (lowest E = {:.2} kcal/mol, Boltzmann N_eff = {:.2}).",
                    conformers.len(),
                    lowest_e,
                    n_eff
                );
                self.conformer_summary = Some(ConformerGenSummary {
                    conformer_count: conformers.len(),
                    converged_count: gen.converged_count,
                    pruned_duplicates: gen.pruned_duplicates,
                    lowest_energy_kcal_mol: lowest_e,
                    boltzmann_n_eff: n_eff,
                    temperature_k: DEFAULT_TEMPERATURE_K,
                    sdf_text,
                    xyz_text,
                    warnings: gen.warnings,
                });
            }
            Err(e) => {
                self.conformer_summary = None;
                self.conformer_error = Some(format!("3D conformer generation failed: {e}"));
                self.status_msg = format!("3D conformer generation failed: {e}");
            }
        }
    }

    pub fn draw_conformers_modal(&mut self, ctx: &egui::Context) {
        if !self.show_conformers_modal {
            return;
        }
        let mut open = self.show_conformers_modal;
        let mut regenerate = false;
        let mut copy_payload: Option<(&'static str, String)> = None;
        let mut save_payload: Option<PendingConformerSave> = None;

        egui::Window::new("3D Conformers (SDF/XYZ)")
            .open(&mut open)
            .default_size([560.0, 420.0])
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Target:");
                    ui.add(
                        egui::DragValue::new(&mut self.conformer_count_target)
                            .range(1..=MAX_CONFORMER_GEN_COUNT)
                            .speed(1),
                    );
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut self.conformer_seed).speed(1));
                    if ui.button("Regenerate").clicked() {
                        regenerate = true;
                    }
                });
                ui.separator();

                if let Some(ref err) = self.conformer_error {
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(254, 243, 199))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(180, 83, 9)))
                        .corner_radius(egui::CornerRadius::same(4))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(err)
                                    .color(egui::Color32::from_rgb(120, 53, 15)),
                            );
                        });
                    return;
                }

                let Some(ref summary) = self.conformer_summary else {
                    ui.label("No 3D conformers generated yet.");
                    return;
                };

                egui::Grid::new("conformer_summary_grid")
                    .num_columns(2)
                    .spacing([16.0, 4.0])
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Conformers:").strong());
                        ui.label(format!(
                            "{} (converged: {}, pruned: {})",
                            summary.conformer_count,
                            summary.converged_count,
                            summary.pruned_duplicates
                        ));
                        ui.end_row();
                        ui.label(egui::RichText::new("Lowest Energy:").strong());
                        ui.label(format!("{:.2} kcal/mol", summary.lowest_energy_kcal_mol));
                        ui.end_row();
                        ui.label(egui::RichText::new("Boltzmann N_eff:").strong());
                        ui.label(format!(
                            "{:.2} (at {:.2} K)",
                            summary.boltzmann_n_eff, summary.temperature_k
                        ));
                        ui.end_row();
                    });
                if !summary.warnings.is_empty() {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(254, 243, 199))
                        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(180, 83, 9)))
                        .corner_radius(egui::CornerRadius::same(4))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            for w in &summary.warnings {
                                ui.label(
                                    egui::RichText::new(format!("Warning: {w}"))
                                        .color(egui::Color32::from_rgb(120, 53, 15)),
                                );
                            }
                        });
                }
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    for fmt in ConformerExportFormat::ALL {
                        ui.selectable_value(&mut self.conformer_export_format, fmt, fmt.label());
                    }
                    ui.separator();
                    let fmt = self.conformer_export_format;
                    let fmt_lbl = fmt.label();
                    if ui.button(format!("Copy {fmt_lbl}")).clicked() {
                        copy_payload = Some((fmt_lbl, summary.text_for(fmt).to_string()));
                    }
                    if ui.button(format!("Save {fmt_lbl}")).clicked() {
                        let filename = format!("ferric_conformers.{}", fmt.extension());
                        save_payload = Some(PendingConformerSave {
                            filename,
                            mime: fmt.mime_type(),
                            content: summary.text_for(fmt).to_string(),
                        });
                    }
                });
                ui.separator();

                let mut preview = summary.text_for(self.conformer_export_format).to_string();
                egui::ScrollArea::vertical()
                    .id_salt("conformer_export_preview")
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut preview)
                                .font(egui::TextStyle::Monospace)
                                .desired_rows(12)
                                .desired_width(f32::INFINITY)
                                .interactive(false),
                        );
                    });
            });

        self.show_conformers_modal = open;
        if regenerate {
            self.generate_3d_conformers();
        }
        if let Some((fmt_lbl, text)) = copy_payload {
            ctx.copy_text(text);
            self.status_msg = format!("Copied {fmt_lbl} conformers to clipboard.");
        }
        if let Some(req) = save_payload {
            self.status_msg = format!("Queued {} for saving.", req.filename);
            self.pending_conformer_save = Some(req);
        }
    }
}

pub fn predict_1d_from_smiles_standalone(
    smiles: &str,
    is_13c: bool,
    proton_mhz: f64,
) -> Result<(nmr1d::Spectrum1D, String), String> {
    predict_1d_from_smiles_standalone_with_solvent(smiles, is_13c, proton_mhz, None)
}

pub fn predict_1d_from_smiles_standalone_with_solvent(
    smiles: &str,
    is_13c: bool,
    proton_mhz: f64,
    solvent: Option<&str>,
) -> Result<(nmr1d::Spectrum1D, String), String> {
    let trimmed = smiles.trim();
    if trimmed.is_empty() {
        return Err("SMILES is empty.".to_string());
    }
    let mol = chem_mol::smiles_inchi::parse_smiles(trimmed).map_err(|e| e.message)?;
    let am = chem_mol_to_analyt_mol(&mol);
    let nucleus = if is_13c {
        chem_analyt::nmr_predict::NmrNucleus::C13
    } else {
        chem_analyt::nmr_predict::NmrNucleus::H1
    };
    let pred = chem_analyt::nmr_predict::try_predict_nmr(&am, nucleus, solvent, None)?;
    let opts = chem_analyt::jcamp_spec1d::Synthesize1dOptions {
        mhz_1h: proton_mhz.max(1.0),
        n_points: 4096,
        fwhm_hz: if is_13c { 2.0 } else { 1.2 },
        broad_fwhm_hz: 6.0,
        gaussian_fraction: 0.0,
        ppm_window: None,
        include_solvent_peaks: solvent.is_some(),
        title: format!(
            "Predicted {} ({})",
            if is_13c { "13C" } else { "1H" },
            trimmed
        ),
    };
    let ok = chem_analyt::jcamp_spec1d::synthesize_1d_nmr(&pred, &opts);
    let report = chem_analyt::nmr_predict::acs_report_text(
        &pred,
        proton_mhz.max(1.0),
        solvent.unwrap_or("CDCl3"),
    );
    let obs_mhz = if is_13c {
        proton_mhz.max(1.0) * nmr_core::chem_assign::C13_TO_H1_LARMOR_RATIO
    } else {
        proton_mhz.max(1.0)
    };
    Ok((analyt_spec1d_to_nmr1d(&ok, Some(obs_mhz)), report))
}

pub fn build_ethyl_2_acetoxybenzoate_scene(_lib: &TemplateLibrary) -> RenderScene {
    if let Ok(mut mol) = chem_mol::smiles_inchi::parse_smiles("CC(=O)Oc1ccccc1C(=O)OCC") {
        chem_mol::layout::clean_2d_with_bond_length(&mut mol, 1.0);
        return chem_mol_to_scene(&mol);
    }
    // Geometric fallback matching C11H12O4 exactly.
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    let c0 = [s.atoms[0].x, s.atoms[0].y];
    let c1 = [s.atoms[1].x, s.atoms[1].y];
    // -C(=O)OCH2CH3 on C0
    let co = s.add_atom(SceneAtom::carbon(c0[0], c0[1] + 1.0));
    s.add_bond(SceneBond::single(0, co));
    let o_dbl = s.add_atom(SceneAtom::new("O", c0[0] - 0.866, c0[1] + 1.5));
    s.add_bond(SceneBond::double(co, o_dbl));
    let o_et = s.add_atom(SceneAtom::new("O", c0[0] + 0.866, c0[1] + 1.5));
    s.add_bond(SceneBond::single(co, o_et));
    let ch2 = s.add_atom(SceneAtom::carbon(c0[0] + 1.732, c0[1] + 1.0));
    s.add_bond(SceneBond::single(o_et, ch2));
    let ch3 = s.add_atom(SceneAtom::carbon(c0[0] + 2.598, c0[1] + 1.5));
    s.add_bond(SceneBond::single(ch2, ch3));
    // -OC(=O)CH3 on C1
    let o_ac = s.add_atom(SceneAtom::new("O", c1[0] + 0.866, c1[1] + 0.5));
    s.add_bond(SceneBond::single(1, o_ac));
    let c_ac = s.add_atom(SceneAtom::carbon(c1[0] + 1.732, c1[1]));
    s.add_bond(SceneBond::single(o_ac, c_ac));
    let o_ac2 = s.add_atom(SceneAtom::new("O", c1[0] + 1.732, c1[1] - 1.0));
    s.add_bond(SceneBond::double(c_ac, o_ac2));
    let c_me = s.add_atom(SceneAtom::carbon(c1[0] + 2.598, c1[1] + 0.5));
    s.add_bond(SceneBond::single(c_ac, c_me));
    s
}

fn build_aspirin_hydrolysis_scene(_lib: &TemplateLibrary) -> RenderScene {
    let mut scene = RenderScene::new();

    // Reactant: Aspirin (C9H8O4) on the left.
    let mut aspirin = match chem_mol::smiles_inchi::parse_smiles("CC(=O)Oc1ccccc1C(=O)O") {
        Ok(mut m) => {
            chem_mol::layout::clean_2d_with_bond_length(&mut m, 1.0);
            chem_mol_to_scene(&m)
        }
        Err(_) => {
            let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
            let o1 = s.add_atom(SceneAtom::new("O", 0.0, 2.0));
            s.add_bond(SceneBond::single(0, o1));
            s
        }
    };
    let ac = aspirin.atom_centroid();
    aspirin.translate(-4.2 - ac[0], -ac[1]);
    scene.merge_at(&aspirin, 0.0, 0.0);

    // Product: Salicylic acid (C7H6O3) on the right.
    let mut sal = match chem_mol::smiles_inchi::parse_smiles("Oc1ccccc1C(=O)O") {
        Ok(mut m) => {
            chem_mol::layout::clean_2d_with_bond_length(&mut m, 1.0);
            chem_mol_to_scene(&m)
        }
        Err(_) => regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true),
    };
    let sc = sal.atom_centroid();
    sal.translate(4.2 - sc[0], -sc[1]);
    scene.merge_at(&sal, 0.0, 0.0);

    // Reaction arrow + conditions.
    scene.reaction_arrows.push(SceneReactionArrow {
        from: [-1.4, 0.0],
        to: [1.4, 0.0],
        kind: ArrowKind::Solid,
        above_text: Some("NaOH, H₂O".to_string()),
        below_text: Some("25 °C, 95%".to_string()),
        color: None,
    });

    // Nucleophilic attack curved arrow on reactant ester side.
    scene.curved_arrows.push(SceneCurvedArrow::from_chord(
        [-2.8, 1.7],
        [-3.4, 0.9],
        0.35,
        PushingArrowKind::FullTwoElectron,
    ));

    scene
}

/// Return the connected-component index with the largest atom count (tie-breaking by lowest
/// component index) so salts and solvates default to the main analyte rather than water or ions.
pub fn largest_component_index(graph: &ChemGraph) -> usize {
    if graph.atoms.is_empty() {
        return 0;
    }
    let comps = scene_connected_components(graph);
    comps
        .iter()
        .enumerate()
        .max_by_key(|(idx, c)| (c.len(), std::cmp::Reverse(*idx)))
        .map_or(0, |(idx, _)| idx)
}

pub fn extract_active_molecule_subgraph(
    graph: &ChemGraph,
    selected_atoms: &BTreeSet<u32>,
    active_component_idx: usize,
) -> (ChemGraph, usize, usize) {
    let (sub, chosen_idx, total, _) =
        extract_active_molecule_subgraph_with_map(graph, selected_atoms, active_component_idx);
    (sub, chosen_idx, total)
}

pub fn extract_active_molecule_subgraph_with_map(
    graph: &ChemGraph,
    selected_atoms: &BTreeSet<u32>,
    active_component_idx: usize,
) -> (ChemGraph, usize, usize, Vec<usize>) {
    if graph.atoms.is_empty() {
        return (RenderScene::new(), 0, 0, Vec::new());
    }
    let comps = scene_connected_components(graph);
    let total = comps.len();
    let chosen_idx = if let Some(&first_sel) = selected_atoms.iter().next() {
        let target = first_sel as usize;
        comps
            .iter()
            .position(|c| c.contains(&target))
            .unwrap_or_else(|| active_component_idx.min(total.saturating_sub(1)))
    } else {
        active_component_idx.min(total.saturating_sub(1))
    };
    let Some(comp) = comps.get(chosen_idx) else {
        return (RenderScene::new(), 0, 0, Vec::new());
    };
    let mut sub = RenderScene::new();
    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    let mut local_to_canvas: Vec<usize> = Vec::with_capacity(comp.len());
    for &old_i in comp {
        if let Some(a) = graph.atoms.get(old_i) {
            remap.insert(old_i, sub.atoms.len());
            local_to_canvas.push(old_i);
            sub.atoms.push(a.clone());
        }
    }
    for a in &mut sub.atoms {
        a.multi_center_atoms = a
            .multi_center_atoms
            .iter()
            .filter_map(|&idx| remap.get(&idx).copied())
            .collect();
    }
    for b in &graph.bonds {
        if let (Some(&na), Some(&nb)) = (remap.get(&b.a), remap.get(&b.b)) {
            let mut nbnd = b.clone();
            nbnd.a = na;
            nbnd.b = nb;
            sub.bonds.push(nbnd);
        }
    }
    (sub, chosen_idx, total, local_to_canvas)
}

pub fn predict_builtin_nmr_1h_13c(
    scene: &RenderScene,
) -> (Vec<SpectrumSignal1D>, Vec<SpectrumSignal1D>) {
    let am = scene_to_analyt_mol(scene);
    let opts = chem_analyt::nmr_predict::NmrPredictOptions::default();
    let (c13_pred, h1_pred) = chem_analyt::nmr_predict::predict_nmr_both_with_options_and_scaffolds(
        &am,
        Some("CDCl3"),
        &opts,
        None,
    );
    (
        analyt_pred_to_signals(&h1_pred),
        analyt_pred_to_signals(&c13_pred),
    )
}

fn predict_1h_13c_with_meta_for_scene(
    backend: Option<&dyn ChemBackendAdapter>,
    scene: &RenderScene,
    freq_mhz: f64,
    solvent: Option<&str>,
) -> PredictedSignals1h13cWithMeta {
    if let Some(res) =
        backend.and_then(|b| b.predict_nmr_1h_13c_with_meta(scene, freq_mhz, solvent))
    {
        return res;
    }
    let am = scene_to_analyt_mol(scene);
    let opts = chem_analyt::nmr_predict::NmrPredictOptions::default();
    let (c13_pred, h1_pred) = chem_analyt::nmr_predict::predict_nmr_both_with_options_and_scaffolds(
        &am, solvent, &opts, None,
    );
    (
        analyt_pred_to_signals_with_meta(&h1_pred),
        analyt_pred_to_signals_with_meta(&c13_pred),
    )
}

fn analyt_pred_to_signals(pred: &chem_analyt::nmr_predict::NmrPrediction) -> Vec<SpectrumSignal1D> {
    pred.signals
        .iter()
        .map(|s| SpectrumSignal1D {
            ppm: s.shift_ppm,
            multiplicity: chem_analyt::nmr_predict::multiplicity_string(s),
            couplings_hz: s.couplings.iter().map(|c| c.j_hz).collect(),
            integral: s.nuclei as f64,
            atom_indices: s.atoms.clone(),
            assignment_label: Some(s.group_label.clone()),
        })
        .collect()
}

fn analyt_pred_to_signals_with_meta(
    pred: &chem_analyt::nmr_predict::NmrPrediction,
) -> Vec<PredictedSignalWithMeta> {
    pred.signals
        .iter()
        .map(|s| {
            let sig = SpectrumSignal1D {
                ppm: s.shift_ppm,
                multiplicity: chem_analyt::nmr_predict::multiplicity_string(s),
                couplings_hz: s.couplings.iter().map(|c| c.j_hz).collect(),
                integral: s.nuclei as f64,
                atom_indices: s.atoms.clone(),
                assignment_label: Some(s.group_label.clone()),
            };
            let meta = SignalPredictionMeta {
                sd_ppm: s.sd_ppm,
                source: s.source.as_str().to_string(),
                sphere_level: s.sphere_level,
                quality: chem_analyt::nmr_predict::signal_quality(s, pred.nucleus)
                    .as_str()
                    .to_string(),
                familiarity: s.familiarity.clone(),
            };
            (sig, meta)
        })
        .collect()
}

trait AtomChargeExt {
    fn formal_charge_bump(&mut self, delta: i8);
}

impl AtomChargeExt for SceneAtom {
    fn formal_charge_bump(&mut self, delta: i8) {
        self.charge = self.charge.saturating_add(delta).clamp(-8, 8);
    }
}

fn scene_connected_components(scene: &RenderScene) -> Vec<Vec<usize>> {
    let n = scene.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for b in &scene.bonds {
        if b.a < n && b.b < n {
            adj[b.a].push(b.b);
            adj[b.b].push(b.a);
        }
    }
    let mut visited = vec![false; n];
    let mut comps = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut q = VecDeque::new();
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

fn normalize_nmr_group_label(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cf3" => Some("CF3"),
        "b(oh)2" | "boh2" | "boronic" => Some("B(OH)2"),
        "sime3" | "tms" => Some("SiMe3"),
        "po(oet)2" | "phosphonate" => Some("PO(OEt)2"),
        _ => None,
    }
}

fn active_scene_to_analyt_mol(scene: &RenderScene) -> AnalytMol {
    let cm = scene_to_chem_mol(scene);
    AnalytMol::from(&cm)
}

fn predict_hetero_shifts_for_scene(
    scene: &RenderScene,
    solvent: &str,
) -> (Vec<HeteroShiftPrediction>, bool, String) {
    let has_exotic = scene
        .atoms
        .iter()
        .any(|a| matches!(a.label.as_str(), "F" | "P" | "B" | "Si"));
    if !has_exotic {
        return (Vec::new(), false, HETERO_RULE_NOTE.to_string());
    }
    let amol = active_scene_to_analyt_mol(scene);
    if amol.atoms.is_empty() {
        return (Vec::new(), false, HETERO_RULE_NOTE.to_string());
    }
    let preds =
        predict_all_heteronucleus_shifts_in_solvent(&amol, Some(solvent)).unwrap_or_default();
    let (is_cal, note) = assess_hetero_calibration_with_warning(&amol, &preds, true);
    (preds, is_cal, note)
}

fn scene_to_chem_mol(scene: &RenderScene) -> chem_mol::graph::Molecule {
    let mut mol = chem_mol::graph::Molecule::new();
    let any_3d = scene.atoms.iter().any(|a| a.z != 0.0 && a.z.is_finite());
    for a in &scene.atoms {
        let mut atom = if let Some(txt) = &a.text {
            if let Some(canon) = chem_mol::abbreviations::canonical_abbreviation_name(txt) {
                chem_mol::graph::Atom::new_superatom(canon)
            } else {
                chem_mol::graph::Atom::new(&a.label)
            }
        } else {
            chem_mol::graph::Atom::new(&a.label)
        };
        atom.x = a.x;
        atom.y = a.y;
        atom.z_coord = if any_3d { Some(a.z) } else { None };
        atom.formal_charge = a.charge;
        if a.isotope.is_some() {
            atom.isotope = a.isotope;
        }
        atom.explicit_hydrogens = a.explicit_h;
        atom.radical = match a.radical {
            1 => chem_mol::graph::Radical::Doublet,
            2 => chem_mol::graph::Radical::Singlet,
            3 => chem_mol::graph::Radical::Triplet,
            _ => chem_mol::graph::Radical::None,
        };
        atom.multi_center_atoms = a.multi_center_atoms.clone();
        mol.atoms.push(atom);
    }
    for b in &scene.bonds {
        if b.a >= mol.atoms.len() || b.b >= mol.atoms.len() || b.a == b.b {
            continue;
        }
        let kind = match (b.order, b.stereo) {
            (BondOrder::Double, _) => chem_mol::graph::BondKind::Double,
            (BondOrder::Triple, _) => chem_mol::graph::BondKind::Triple,
            (BondOrder::Aromatic, _) => chem_mol::graph::BondKind::Aromatic,
            (BondOrder::HydrogenBond, _) => chem_mol::graph::BondKind::Hydrogen,
            (_, BondStereo::UpWedge) => chem_mol::graph::BondKind::WedgeUp,
            (_, BondStereo::DownHash) => chem_mol::graph::BondKind::HashDown,
            (_, BondStereo::UpHollow) => chem_mol::graph::BondKind::HollowWedge,
            (_, BondStereo::Wavy) => chem_mol::graph::BondKind::Wavy,
            (_, BondStereo::Bold) => chem_mol::graph::BondKind::Bold,
            (_, BondStereo::Dashed) => chem_mol::graph::BondKind::Dashed,
            (_, BondStereo::Dative) => chem_mol::graph::BondKind::Dative,
            _ => chem_mol::graph::BondKind::Single,
        };
        let mut bond = chem_mol::graph::Bond::new(b.a, b.b, kind);
        if b.order == BondOrder::Double && b.stereo == BondStereo::CrossedDouble {
            bond.double_geometry = chem_mol::graph::DoubleBondGeometry::Either;
        }
        if kind == chem_mol::graph::BondKind::Aromatic {
            mol.atoms[b.a].aromatic = true;
            mol.atoms[b.b].aromatic = true;
        }
        mol.bonds.push(bond);
    }
    mol
}

fn chem_mol_to_scene(mol: &chem_mol::graph::Molecule) -> RenderScene {
    let mut scene = RenderScene::new();
    for a in &mol.atoms {
        let label = if a.superatom_label.is_some() {
            "*".to_string()
        } else if a.z == 1 && a.isotope == Some(2) {
            "D".to_string()
        } else if a.z == 1 && a.isotope == Some(3) {
            "T".to_string()
        } else {
            a.symbol.clone()
        };
        let mut sa = SceneAtom::new(label, a.x, a.y);
        sa.text = a.superatom_label.clone();
        sa.z = a.z_coord.unwrap_or(0.0);
        sa.charge = a.formal_charge;
        sa.isotope = a.isotope;
        sa.explicit_h = a.explicit_hydrogens;
        sa.radical = match a.radical {
            chem_mol::graph::Radical::None => 0,
            chem_mol::graph::Radical::Doublet => 1,
            chem_mol::graph::Radical::Singlet => 2,
            chem_mol::graph::Radical::Triplet => 3,
        };
        sa.multi_center_atoms = a.multi_center_atoms.clone();
        scene.atoms.push(sa);
    }
    for b in &mol.bonds {
        if b.a >= scene.atoms.len() || b.b >= scene.atoms.len() || b.a == b.b {
            continue;
        }
        let (order, stereo) = match b.kind {
            chem_mol::graph::BondKind::Single => (BondOrder::Single, BondStereo::None),
            chem_mol::graph::BondKind::Double => {
                let st = if b.double_geometry == chem_mol::graph::DoubleBondGeometry::Either {
                    BondStereo::CrossedDouble
                } else {
                    BondStereo::None
                };
                (BondOrder::Double, st)
            }
            chem_mol::graph::BondKind::Triple => (BondOrder::Triple, BondStereo::None),
            chem_mol::graph::BondKind::Aromatic => (BondOrder::Aromatic, BondStereo::None),
            chem_mol::graph::BondKind::WedgeUp => (BondOrder::Single, BondStereo::UpWedge),
            chem_mol::graph::BondKind::HashDown => (BondOrder::Single, BondStereo::DownHash),
            chem_mol::graph::BondKind::HollowWedge => (BondOrder::Single, BondStereo::UpHollow),
            chem_mol::graph::BondKind::Wavy => (BondOrder::Single, BondStereo::Wavy),
            chem_mol::graph::BondKind::Bold => (BondOrder::Single, BondStereo::Bold),
            chem_mol::graph::BondKind::Dashed => (BondOrder::Single, BondStereo::Dashed),
            chem_mol::graph::BondKind::Dative => (BondOrder::Single, BondStereo::Dative),
            chem_mol::graph::BondKind::Hydrogen | chem_mol::graph::BondKind::Ionic => {
                (BondOrder::HydrogenBond, BondStereo::None)
            }
        };
        let mut sb = SceneBond::new(b.a, b.b, order);
        sb.stereo = stereo;
        scene.bonds.push(sb);
    }
    scene
}

fn scene_to_analyt_mol(scene: &RenderScene) -> chem_analyt::AnalytMol {
    let mol = chem_mol::Molecule::from(scene);
    chem_analyt::AnalytMol::from(&mol)
}

fn chem_mol_to_analyt_mol(mol: &chem_mol::graph::Molecule) -> chem_analyt::AnalytMol {
    chem_analyt::AnalytMol::from(mol)
}

fn analyt_mol_to_chem_mol(am: &chem_analyt::AnalytMol) -> chem_mol::graph::Molecule {
    let mut mol = chem_mol::graph::Molecule::new();
    for a in &am.atoms {
        let mut atom = chem_mol::graph::Atom::new(&a.element);
        atom.isotope = a.isotope;
        atom.formal_charge = a.formal_charge;
        atom.explicit_hydrogens = a.implicit_h;
        atom.x = a.x;
        atom.y = a.y;
        mol.atoms.push(atom);
    }
    for b in &am.bonds {
        if b.a >= mol.atoms.len() || b.b >= mol.atoms.len() || b.a == b.b {
            continue;
        }
        let kind = if b.aromatic {
            chem_mol::graph::BondKind::Aromatic
        } else {
            match b.order {
                2 => chem_mol::graph::BondKind::Double,
                3 => chem_mol::graph::BondKind::Triple,
                0 => chem_mol::graph::BondKind::Hydrogen,
                _ => match b.stereo {
                    chem_analyt::BondStereoTag::Up => chem_mol::graph::BondKind::WedgeUp,
                    chem_analyt::BondStereoTag::Down => chem_mol::graph::BondKind::HashDown,
                    chem_analyt::BondStereoTag::Either => chem_mol::graph::BondKind::Wavy,
                    _ => chem_mol::graph::BondKind::Single,
                },
            }
        };
        mol.bonds.push(chem_mol::graph::Bond::new(b.a, b.b, kind));
    }
    mol
}

fn atom_avg_weight(z: u8) -> f64 {
    STANDARD_ATOMIC_WEIGHTS
        .get(z as usize)
        .copied()
        .unwrap_or_else(|| {
            chem_mol::graph::DEFAULT_MASS_NUMBERS
                .get(z as usize)
                .copied()
                .unwrap_or(0) as f64
        })
}

fn atom_mono_mass(z: u8, isotope: Option<u16>) -> f64 {
    if let Some(iso) = isotope {
        if z == 1 && iso == 2 {
            return 2.014_101_778;
        }
        if z == 1 && iso == 3 {
            return 3.016_049_282;
        }
        if z == 6 && iso == 13 {
            return 13.003_354_835;
        }
        if z == 7 && iso == 15 {
            return 15.000_108_899;
        }
        return iso as f64;
    }
    MONOISOTOPIC_MASSES
        .get(z as usize)
        .copied()
        .unwrap_or_else(|| {
            chem_mol::graph::DEFAULT_MASS_NUMBERS
                .get(z as usize)
                .copied()
                .unwrap_or(0) as f64
        })
}

fn compute_properties_from_scene(scene: &RenderScene) -> MolecularPropertiesSummary {
    if scene.atoms.is_empty() {
        return MolecularPropertiesSummary::default();
    }
    let mut mol = scene_to_chem_mol(scene);
    let _ = chem_mol::abbreviations::expand_abbreviations(&mut mol);
    let formula_hill = mol.hill_formula();
    let mut mw = 0.0;
    let mut exact = 0.0;
    let mut heavy_atoms = 0usize;
    let mut hbd = 0usize;
    let mut hba = 0usize;
    let mut mass_by_el: BTreeMap<&'static str, f64> = BTreeMap::new();
    let h_avg = atom_avg_weight(1);
    let h_mono = atom_mono_mass(1, None);

    for (i, a) in mol.atoms.iter().enumerate() {
        if a.z == 0 {
            continue;
        }
        let sym = chem_mol::graph::symbol_from_atomic_number(a.z);
        let aw = atom_avg_weight(a.z);
        mw += aw;
        exact += atom_mono_mass(a.z, a.isotope);
        *mass_by_el.entry(sym).or_insert(0.0) += aw;
        if a.z > 1 {
            heavy_atoms += 1;
        }
        let ih = mol.implicit_hydrogens(i) as usize;
        if ih > 0 {
            mw += ih as f64 * h_avg;
            exact += ih as f64 * h_mono;
            *mass_by_el.entry("H").or_insert(0.0) += ih as f64 * h_avg;
        }
        if matches!(a.z, 7 | 8) {
            hba += 1;
            if mol.total_hydrogens(i) > 0 {
                hbd += 1;
            }
        }
    }

    let elemental_analysis = if mw > 1e-9 {
        let mut parts = Vec::new();
        let mut ordered = mass_by_el;
        if let Some(m) = ordered.remove("C") {
            parts.push(format!("C, {:.2}", 100.0 * m / mw));
            if let Some(mh) = ordered.remove("H") {
                parts.push(format!("H, {:.2}", 100.0 * mh / mw));
            }
        }
        for (el, m) in ordered {
            parts.push(format!("{el}, {:.2}", 100.0 * m / mw));
        }
        parts.join("; ")
    } else {
        String::new()
    };

    let rings = chem_mol::stereo::perceive_sssr(&mol).len();
    MolecularPropertiesSummary {
        formula_hill,
        molecular_weight: mw,
        exact_mass: exact,
        elemental_analysis,
        heavy_atoms,
        rings,
        h_bond_donors: hbd,
        h_bond_acceptors: hba,
    }
}

fn is_on_tail_side_of_arrow(pos: [f64; 2], arrow: &SceneReactionArrow) -> bool {
    let mid_x = 0.5 * (arrow.from[0] + arrow.to[0]);
    let mid_y = 0.5 * (arrow.from[1] + arrow.to[1]);
    let dir_x = arrow.to[0] - arrow.from[0];
    let dir_y = arrow.to[1] - arrow.from[1];
    let len2 = dir_x * dir_x + dir_y * dir_y;
    if len2 > 1e-12 {
        (pos[0] - mid_x) * dir_x + (pos[1] - mid_y) * dir_y < 0.0
    } else {
        pos[0] < mid_x
    }
}

fn properties_target_scene<'a>(
    scene: &'a RenderScene,
    active_scene: &'a RenderScene,
    active_idx: usize,
) -> std::borrow::Cow<'a, RenderScene> {
    if scene.reaction_arrows.is_empty() {
        return std::borrow::Cow::Borrowed(scene);
    }
    let comps = scene_connected_components(scene);
    if comps.len() <= 1 {
        return std::borrow::Cow::Borrowed(active_scene);
    }
    let side_sig = |pos: [f64; 2]| -> Vec<bool> {
        scene
            .reaction_arrows
            .iter()
            .map(|a| is_on_tail_side_of_arrow(pos, a))
            .collect()
    };
    let active_sig = side_sig(active_scene.atom_centroid());
    let mut keep_atoms = BTreeSet::new();
    for (ci, comp) in comps.iter().enumerate() {
        if ci == active_idx {
            keep_atoms.extend(comp.iter().copied());
        } else if comp.len() == 1 {
            let ai = comp[0];
            if let Some(atom) = scene.atoms.get(ai) {
                if side_sig([atom.x, atom.y]) == active_sig {
                    keep_atoms.insert(ai);
                }
            }
        }
    }
    if keep_atoms.len() == active_scene.atoms.len() {
        return std::borrow::Cow::Borrowed(active_scene);
    }
    let mut sub = RenderScene::new();
    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    for &old_i in &keep_atoms {
        if let Some(a) = scene.atoms.get(old_i) {
            remap.insert(old_i, sub.atoms.len());
            sub.atoms.push(a.clone());
        }
    }
    for b in &scene.bonds {
        if let (Some(&na), Some(&nb)) = (remap.get(&b.a), remap.get(&b.b)) {
            let mut nbnd = b.clone();
            nbnd.a = na;
            nbnd.b = nb;
            sub.bonds.push(nbnd);
        }
    }
    std::borrow::Cow::Owned(sub)
}

fn compute_stoich_rows(scene: &RenderScene, ref_scale_mmol: f64) -> Vec<StoichiometryRow> {
    let comps = scene_connected_components(scene);
    if comps.is_empty() {
        return Vec::new();
    }
    let first_arrow = scene.reaction_arrows.first();
    let mmol = if ref_scale_mmol.is_finite() && ref_scale_mmol > 0.0 {
        ref_scale_mmol
    } else {
        1.0
    };
    comps
        .into_iter()
        .enumerate()
        .map(|(idx, _)| {
            let (sub, _, _) = extract_active_molecule_subgraph(scene, &BTreeSet::new(), idx);
            let props = compute_properties_from_scene(&sub);
            let c = sub.atom_centroid();
            let role = match first_arrow {
                Some(a) if is_on_tail_side_of_arrow(c, a) => "Reactant".to_string(),
                Some(_) => "Product".to_string(),
                None => format!("Component {}", idx + 1),
            };
            StoichiometryRow {
                role,
                formula: props.formula_hill,
                mw: props.molecular_weight,
                equiv: 1.0,
                mmol,
                mass_mg: props.molecular_weight * mmol,
            }
        })
        .collect()
}

fn detect_paste_format(trimmed: &str) -> IoFormat {
    if trimmed.contains("$$$$") && trimmed.contains("V2000") {
        IoFormat::Sdf
    } else if trimmed.contains("V2000") || trimmed.contains("V3000") || trimmed.contains("M  END") {
        IoFormat::MolV2000
    } else if trimmed.starts_with("InChI=") || trimmed.starts_with("FERRIC-STRUCT:") {
        IoFormat::InChI
    } else if trimmed.contains("##TITLE=") || trimmed.contains("##JCAMP-DX=") {
        IoFormat::JcampDx
    } else {
        IoFormat::Smiles
    }
}

fn parse_mol_with_format(
    format: IoFormat,
    input: &str,
) -> Result<chem_mol::graph::Molecule, String> {
    match format {
        IoFormat::MolV2000 => chem_mol::mol_sdf::read_mol(input).map_err(|e| e.message),
        IoFormat::Sdf => {
            let recs = chem_mol::mol_sdf::read_sdf(input).map_err(|e| e.message)?;
            recs.into_iter()
                .next()
                .map(|r| r.molecule)
                .ok_or_else(|| "SDF contained no records.".to_string())
        }
        IoFormat::Smiles => chem_mol::smiles_inchi::parse_smiles(input).map_err(|e| e.message),
        IoFormat::InChI => {
            let trimmed = input.trim();
            if trimmed.starts_with("FERRIC-STRUCT:") || trimmed.starts_with("FERRIC-HASH-") {
                Err(
                    "FERRIC-STRUCT / FERRIC-HASH identifiers are one-way structural hashes and cannot be imported; paste InChI=1S/..., SMILES, MOL, or SDF."
                        .to_string(),
                )
            } else {
                chem_mol::smiles_inchi::parse_inchi(trimmed).map_err(|e| e.message)
            }
        }
        _ => Err(format!(
            "Unsupported molecular import format: {}",
            format.label()
        )),
    }
}

fn analyt_spectrum_to_scene(sp: chem_analyt::jcamp_spec1d::Spectrum1d) -> SceneSpectrum1D {
    let custom_trace: Vec<[f64; 2]> =
        sp.y.iter()
            .enumerate()
            .map(|(i, &y)| {
                [
                    sp.first_x
                        + (sp.last_x - sp.first_x)
                            * (i as f64 / sp.y.len().max(2).saturating_sub(1) as f64),
                    y,
                ]
            })
            .collect();
    SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 8.0,
        height_mol: 3.0,
        nucleus: sp.nucleus.unwrap_or_else(|| "1H".to_string()),
        spectrometer_mhz: sp.mhz.unwrap_or(500.0),
        ppm_min: sp.first_x.min(sp.last_x),
        ppm_max: sp.first_x.max(sp.last_x),
        linewidth_hz: 1.2,
        show_integrals: false,
        show_peak_labels: true,
        title: if sp.title.is_empty() {
            None
        } else {
            Some(sp.title)
        },
        signals: Vec::new(),
        custom_trace,
    }
}

fn scene_spectrum_to_analyt(sp: &SceneSpectrum1D) -> chem_analyt::jcamp_spec1d::Spectrum1d {
    let n = 1024usize;
    let synth = synthesize_nmr1d_from_signals(
        &sp.signals,
        sp.nucleus.contains("13"),
        sp.spectrometer_mhz.max(1.0),
        None,
    );
    let y = if synth.real.len() >= n {
        synth.real[..n].to_vec()
    } else {
        synth.real
    };
    chem_analyt::jcamp_spec1d::Spectrum1d {
        title: sp
            .title
            .clone()
            .unwrap_or_else(|| "FERRIC Spectrum".to_string()),
        kind: chem_analyt::jcamp_spec1d::SpectrumKind::Nmr,
        nucleus: Some(sp.nucleus.clone()),
        mhz: Some(sp.spectrometer_mhz),
        solvent: None,
        x_unit: "PPM".to_string(),
        y_unit: "ARBITRARY UNITS".to_string(),
        first_x: sp.ppm_max,
        last_x: sp.ppm_min,
        y,
        xs: None,
        sticks: false,
        peaks: None,
        integral: None,
    }
}

fn analyt_spec1d_to_nmr1d(
    sp: &chem_analyt::jcamp_spec1d::Spectrum1d,
    obs_mhz_override: Option<f64>,
) -> nmr1d::Spectrum1D {
    let n = sp.y.len().max(2);
    let is_13c = sp.nucleus.as_deref().is_some_and(|s| s.contains("13"));
    let exp = if is_13c {
        nmr1d::Experiment1DKind::Carbon13Decoupled
    } else {
        nmr1d::Experiment1DKind::Proton1D
    };
    let obs_mhz = obs_mhz_override.unwrap_or_else(|| sp.mhz.unwrap_or(500.0));
    let axis = AxisPpm::from_bounds(
        sp.nucleus.as_deref().unwrap_or("1H"),
        n,
        sp.first_x.max(sp.last_x),
        sp.first_x.min(sp.last_x),
        obs_mhz,
    );
    let mut real = sp.y.clone();
    if real.len() < n {
        real.resize(n, 0.0);
    }
    let mut out = nmr1d::Spectrum1D::new(sp.title.clone(), exp, axis, real, None);
    out.solvent = sp.solvent.as_deref().and_then(|s| {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("unreported") || t.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(t.to_string())
        }
    });
    out
}

fn synthesize_nmr1d_from_signals(
    signals: &[SpectrumSignal1D],
    is_13c: bool,
    proton_mhz: f64,
    solvent: Option<&str>,
) -> nmr1d::Spectrum1D {
    let n = 2048usize;
    let (low_ppm, high_ppm, obs_mhz, fwhm_hz, exp, label) = if is_13c {
        (
            0.0,
            220.0,
            proton_mhz.max(1.0) * 0.251_450_20,
            2.0,
            nmr1d::Experiment1DKind::Carbon13Decoupled,
            "13C",
        )
    } else {
        (
            0.0,
            12.0,
            proton_mhz.max(1.0),
            1.2,
            nmr1d::Experiment1DKind::Proton1D,
            "1H",
        )
    };
    let axis = AxisPpm::from_bounds(label, n, high_ppm, low_ppm, obs_mhz);
    let gamma_ppm = (fwhm_hz * 0.5 / obs_mhz).max(1e-4);
    let mut real = vec![0.0_f64; n];
    for sig in signals {
        let lines = expand_multiplet_lines_hz(&sig.multiplicity, &sig.couplings_hz);
        let total_w: f64 = lines.iter().map(|(_, w)| *w).sum::<f64>().max(1e-9);
        for (i, y) in real.iter_mut().enumerate() {
            let ppm = axis.index_to_ppm(i as f64);
            for &(off_hz, w) in &lines {
                let c = sig.ppm + off_hz / obs_mhz;
                let d = ppm - c;
                *y += sig.integral * (w / total_w) * (gamma_ppm / (d * d + gamma_ppm * gamma_ppm));
            }
        }
    }
    let mut out = nmr1d::Spectrum1D::new(
        format!("Predicted {label} ({obs_mhz:.1} MHz)"),
        exp,
        axis,
        real,
        None,
    );
    out.solvent = solvent.map(|s| s.to_string());
    out
}

fn snap_mol_vector(origin: [f64; 2], target: [f64; 2], step_deg: f64, enabled: bool) -> [f64; 2] {
    if !enabled {
        return target;
    }
    let dx = target[0] - origin[0];
    let dy = target[1] - origin[1];
    let dist = dx.hypot(dy);
    if dist < 0.12 || !dist.is_finite() {
        return target;
    }
    let step_rad = step_deg.to_radians();
    let snapped = (dy.atan2(dx) / step_rad).round() * step_rad;
    [
        origin[0] + dist * snapped.cos(),
        origin[1] + dist * snapped.sin(),
    ]
}

fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 < 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let qx = a[0] + t * abx;
    let qy = a[1] + t * aby;
    (p[0] - qx).hypot(p[1] - qy)
}

fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let mut j = poly.len().saturating_sub(1);
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let crosses = (yi > pt[1]) != (yj > pt[1])
            && pt[0]
                < (xj - xi) * (pt[1] - yi) / ((yj - yi).abs().max(1e-12) * (yj - yi).signum()) + xi;
        if crosses {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn draw_arrowhead(
    painter: &egui::Painter,
    from: egui::Pos2,
    to: egui::Pos2,
    size: f32,
    color: egui::Color32,
) {
    let d = to - from;
    let len = d.length();
    if len < 1e-3 {
        return;
    }
    let u = d / len;
    let n = egui::vec2(-u.y, u.x);
    let left = to - u * size + n * (size * 0.45);
    let right = to - u * size - n * (size * 0.45);
    painter.add(egui::Shape::convex_polygon(
        vec![to, left, right],
        color,
        egui::Stroke::NONE,
    ));
}

fn draw_mini_spectrum_sticks(
    painter: &egui::Painter,
    rect: egui::Rect,
    signals: &[SpectrumSignal1D],
    ppm_min: f64,
    ppm_max: f64,
) {
    let pad_x = 12.0_f32;
    let base_y = rect.bottom() - 16.0;
    let max_h = (rect.height() - 28.0).max(16.0);
    let x0 = rect.left() + pad_x;
    let x1 = rect.right() - pad_x;
    painter.line_segment(
        [egui::pos2(x0, base_y), egui::pos2(x1, base_y)],
        egui::Stroke::new(1.0, egui::Color32::from_gray(120)),
    );
    let span = (ppm_max - ppm_min).abs().max(1e-6);
    let max_int = signals
        .iter()
        .map(|s| s.integral.abs())
        .fold(1.0_f64, f64::max);
    let line_col = egui::Color32::from_rgb(30, 64, 175);
    for sig in signals {
        // Descending ppm axis (high ppm on left, low ppm on right).
        let frac = ((ppm_max - sig.ppm) / span).clamp(0.0, 1.0) as f32;
        let x = x0 + frac * (x1 - x0);
        let h = ((sig.integral.abs() / max_int).clamp(0.1, 1.0) as f32) * max_h;
        painter.line_segment(
            [egui::pos2(x, base_y), egui::pos2(x, base_y - h)],
            egui::Stroke::new(1.5, line_col),
        );
    }
    painter.text(
        egui::pos2(x0, base_y + 3.0),
        egui::Align2::LEFT_TOP,
        format!("{ppm_max:.0}"),
        egui::FontId::proportional(11.0),
        egui::Color32::from_gray(100),
    );
    painter.text(
        egui::pos2(x1, base_y + 3.0),
        egui::Align2::RIGHT_TOP,
        format!("{ppm_min:.0} ppm"),
        egui::FontId::proportional(11.0),
        egui::Color32::from_gray(100),
    );
}

fn rgba_to_color32(c: RgbaColor) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.r, c.g, c.b, c.a)
}

fn render_hotkey_legend_contents(ui: &mut egui::Ui) {
    egui::Grid::new("chem_canvas_hotkey_grid")
        .num_columns(2)
        .spacing([16.0, 4.0])
        .show(ui, |ui| {
            for (key, desc) in [
                ("Cmd/Ctrl+Z / Y", "Undo / Redo (128 steps)"),
                ("Cmd/Ctrl+A", "Select all atoms"),
                ("Backspace / Del", "Delete hovered or selected"),
                ("Space (hold)", "Temporary pan"),
                ("V / L / T", "Select / Lasso / Text"),
                ("1 / 2 / 3", "Single / Double / Triple bond"),
                ("W / H", "Wedge / Hash bond (no atom target)"),
                ("4 / 5 / 6 / A / Y", "C4 / C5 / C6 / Benzene / Pyridine"),
                ("C N O S P F I K H", "Assign atom element"),
                ("L / B / Shift+B", "Cl / Br / B on targeted atom"),
                ("+ / -", "Increment / Decrement formal charge"),
                ("R", "Toggle CIP (R/S) badge"),
                ("Esc", "Cancel pending assignment swap"),
                ("F1 / ?", "Toggle this shortcut legend"),
            ] {
                ui.label(egui::RichText::new(key).monospace().strong());
                ui.label(desc);
                ui.end_row();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_readonly_snapshot_preserves_self_and_updates_revision() {
        let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        panel.hovered_atom_idx = Some(0);
        panel.scene_dirty = true;
        panel.pending_live_predict = true;
        let rev_before = panel.prediction_revision;

        let snap = panel.fresh_readonly_snapshot();
        assert_eq!(snap.prediction_revision, rev_before + 1);
        assert!(snap.hovered_atom_idx.is_none());
        assert!(snap.auto_assign_result.is_none());
        assert!(!snap.scene_dirty);
        assert!(!snap.pending_live_predict);
        assert_eq!(snap.cached_props.formula_hill, "C11H12O4");
        // Verify original panel was untouched.
        assert_eq!(panel.prediction_revision, rev_before);
        assert_eq!(panel.hovered_atom_idx, Some(0));
        assert!(panel.scene_dirty);
    }

    #[test]
    fn snap_mol_vector_30_deg_and_threshold() {
        // Below 0.12 threshold -> unchanged.
        let near = snap_mol_vector([0.0, 0.0], [0.05, 0.05], 30.0, true);
        assert!((near[0] - 0.05).abs() < 1e-9);
        assert!((near[1] - 0.05).abs() < 1e-9);

        // Above threshold -> snaps 33 deg to 30 deg.
        let ang = 33.0_f64.to_radians();
        let snapped = snap_mol_vector([0.0, 0.0], [ang.cos(), ang.sin()], 30.0, true);
        let out_deg = snapped[1].atan2(snapped[0]).to_degrees();
        assert!((out_deg - 30.0).abs() < 1e-6);

        // Disabled -> unchanged.
        let raw = snap_mol_vector([0.0, 0.0], [ang.cos(), ang.sin()], 30.0, false);
        assert!((raw[0] - ang.cos()).abs() < 1e-9);
    }

    fn collect_rendered_text(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
        fn walk(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
            match shape {
                egui::epaint::Shape::Text(t) => out.push(t.galley.job.text.clone()),
                egui::epaint::Shape::Vec(v) => {
                    for s in v {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            walk(&cs.shape, &mut out);
        }
        out
    }

    #[test]
    fn conformer_generation_modal_renders_summary_and_exports() {
        let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        panel.conformer_count_target = 4;
        panel.conformer_seed = 42;
        panel.generate_3d_conformers();

        assert!(panel.show_conformers_modal);
        assert!(panel.conformer_error.is_none());
        let summary = panel
            .conformer_summary
            .as_ref()
            .expect("conformer summary should be populated");
        assert!(summary.conformer_count >= 1);
        assert!(summary.lowest_energy_kcal_mol.is_finite());
        assert!(summary.boltzmann_n_eff.is_finite() && summary.boltzmann_n_eff >= 1.0);
        assert!(summary.sdf_text.contains("$$$$"));
        assert!(summary.xyz_text.contains("energy_kcal_mol="));

        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        let mut out = egui::FullOutput::default();
        for _ in 0..2 {
            out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    panel.draw_conformers_modal(ui.ctx());
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(
            texts.contains("3D Conformers (SDF/XYZ)"),
            "modal title missing: {texts}"
        );
        assert!(
            texts.contains("Lowest Energy:"),
            "lowest energy label missing: {texts}"
        );
        assert!(
            texts.contains("Boltzmann N_eff:"),
            "Boltzmann N_eff label missing: {texts}"
        );
        assert!(
            texts.contains("Copy SDF"),
            "Copy SDF button missing: {texts}"
        );
        assert!(
            texts.contains("Save SDF"),
            "Save SDF button missing: {texts}"
        );
    }

    #[test]
    fn unfamiliar_chemistry_warning_surfaces_in_1d_nmr_panel() {
        let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        panel.show_bottom_nmr_panel = true;
        panel.nmr_tab = NmrViewTab::Proton1H;
        // Ensure at least one signal carries an explicit unfamiliar familiarity flag.
        if panel.cached_1h.is_empty() {
            panel.cached_1h.push(SpectrumSignal1D {
                ppm: 5.50,
                multiplicity: "s".to_string(),
                couplings_hz: Vec::new(),
                integral: 1.0,
                atom_indices: vec![0],
                assignment_label: Some("1H".to_string()),
            });
            panel.cached_1h_meta.push(SignalPredictionMeta::default());
        }
        panel.cached_1h_meta[0].sd_ppm = 1.25;
        panel.cached_1h_meta[0].familiarity = Some(SignalFamiliarity {
            is_familiar: false,
            score: 0.0,
            support_r1: 0,
            support_r2: 0,
            sigma_multiplier: 2.5,
            reason: Some("unseen F-N bond environment".to_string()),
            insufficient_data: false,
        });

        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        let mut out = egui::FullOutput::default();
        for _ in 0..2 {
            out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    panel.draw_bottom_nmr_panel(ui, 180.0);
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(
            texts.contains("Unfamiliar chemistry warning"),
            "missing unfamiliar warning banner: {texts}"
        );
        assert!(
            texts.contains("unseen F-N bond environment"),
            "missing plain-English reason: {texts}"
        );
        assert!(
            texts.contains("Unfamiliar (×2.5 σ)"),
            "missing widened multiplier badge: {texts}"
        );
        assert!(
            !texts.contains("(calibrated)") && texts.contains("not calibrated"),
            "unfamiliar signal must never be labeled calibrated: {texts}"
        );
    }

    #[test]
    fn active_scene_to_analyt_mol_preserves_cip_stereo_from_smiles_and_mol() {
        let cases = [
            ("L-serine", "N[C@@H](CO)C(=O)O", 1usize),
            (
                "D-glucose",
                "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
                4usize,
            ),
            ("(S)-2-butylbenzene", "CC[C@H](C)c1ccccc1", 1usize),
            ("(S)-ibuprofen", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", 1usize),
        ];

        for (label, smi, min_centers) in cases {
            // 1. Load from SMILES via ChemDrawPanel.
            let mut ref_mol = chem_mol::smiles_inchi::parse_smiles(smi)
                .unwrap_or_else(|e| panic!("{label} SMILES parse failed: {}", e.message));
            if ref_mol.needs_2d_coords() {
                chem_mol::layout::clean_2d_with_bond_length(&mut ref_mol, 1.0);
            }
            let expected_cip = AnalytMol::from(&ref_mol).perceive_cip_stereo();
            assert!(
                expected_cip.atom_rs.len() >= min_centers,
                "{label} expected >= {min_centers} CIP stereocenters, got {:?}",
                expected_cip.atom_rs
            );

            let mut panel = ChemDrawPanel::new();
            panel.name_or_smiles_input = smi.to_string();
            panel.convert_name_or_smiles_to_structure();
            let from_smiles = active_scene_to_analyt_mol(&panel.scene).perceive_cip_stereo();
            assert_eq!(
                from_smiles.atom_rs, expected_cip.atom_rs,
                "{label} (SMILES): active_scene_to_analyt_mol dropped/changed CIP centers"
            );
            assert_eq!(
                from_smiles.bond_ez, expected_cip.bond_ez,
                "{label} (SMILES): active_scene_to_analyt_mol dropped/changed E/Z stereo"
            );

            // 2. Round-trip through V2000 .mol and load via import_from_buffer.
            let molfile = chem_mol::mol_sdf::write_mol_v2000(&ref_mol)
                .unwrap_or_else(|e| panic!("{label} .mol write failed: {}", e.message));
            let parsed_mol = chem_mol::read_mol(&molfile)
                .unwrap_or_else(|e| panic!("{label} .mol parse failed: {}", e.message));
            let expected_mol_cip = AnalytMol::from(&parsed_mol).perceive_cip_stereo();
            assert_eq!(
                expected_mol_cip.atom_rs, expected_cip.atom_rs,
                "{label} (.mol fixture): round-trip lost CIP centers"
            );

            let mut mol_panel = ChemDrawPanel::new();
            mol_panel.selected_io_format = IoFormat::MolV2000;
            mol_panel.io_text_buffer = molfile;
            mol_panel.import_from_buffer();
            let from_mol = active_scene_to_analyt_mol(&mol_panel.scene).perceive_cip_stereo();
            assert_eq!(
                from_mol.atom_rs, expected_mol_cip.atom_rs,
                "{label} (.mol): active_scene_to_analyt_mol dropped/changed CIP centers"
            );
            assert_eq!(
                from_mol.bond_ez, expected_mol_cip.bond_ez,
                "{label} (.mol): active_scene_to_analyt_mol dropped/changed E/Z stereo"
            );
        }
    }

    #[test]
    fn conformer_state_clears_on_edits_and_sdf_title_matches_active_molecule() {
        let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        assert_eq!(panel.conformer_seed, 42, "GUI default seed must be 42");
        panel.conformer_count_target = 2;
        panel.generate_3d_conformers();
        assert!(panel.conformer_summary.is_some());

        // Load ethanol after the ethyl 2-acetoxybenzoate demo: stale conformers must clear.
        panel.name_or_smiles_input = "CCO".to_string();
        panel.convert_name_or_smiles_to_structure();
        assert!(
            panel.conformer_summary.is_none(),
            "loading ethanol must clear stale conformer_summary"
        );
        assert!(
            panel.conformer_error.is_none(),
            "loading ethanol must clear stale conformer_error"
        );

        // Generate conformers for ethanol and verify SDF title reflects ethanol, not the demo.
        panel.generate_3d_conformers();
        let summary = panel
            .conformer_summary
            .as_ref()
            .expect("ethanol conformer summary");
        let title_line = summary.sdf_text.lines().next().unwrap_or("");
        assert!(
            !title_line.to_ascii_lowercase().contains("acetoxybenzoate")
                && !title_line.to_ascii_lowercase().contains("aspirin"),
            "SDF title leaked stale demo name: {title_line:?}"
        );
        assert!(
            title_line.to_ascii_lowercase().contains("ethanol") || title_line.contains("C2H6O"),
            "SDF title should reflect ethanol or C2H6O, got: {title_line:?}"
        );

        // Render modal headlessly and always clear textures_delta.
        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(viewport),
                ..Default::default()
            },
            |ui| {
                panel.draw_conformers_modal(ui.ctx());
            },
        );
        out.textures_delta.clear();

        // Load another molecule -> conformer_summary must clear again.
        panel.name_or_smiles_input = "CCC".to_string();
        panel.convert_name_or_smiles_to_structure();
        assert!(panel.conformer_summary.is_none());

        // Structural edit (push_undo), undo, redo, and clear canvas all clear conformers.
        panel.generate_3d_conformers();
        assert!(panel.conformer_summary.is_some());
        panel.undo();
        assert!(panel.conformer_summary.is_none());
        panel.redo();
        assert!(panel.conformer_summary.is_none());
        panel.generate_3d_conformers();
        assert!(panel.conformer_summary.is_some());
        panel.set_scene(RenderScene::new());
        assert!(panel.conformer_summary.is_none());
    }

    #[test]
    fn inspector_generate_conformers_button_does_not_clip_at_1440x900() {
        let mut panel = ChemDrawPanel::new_ethyl_2_acetoxybenzoate_demo();
        panel.show_right_drawer = true;

        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1440.0, 900.0));
        let mut out = egui::FullOutput::default();
        for _ in 0..2 {
            out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        panel.ui(ui);
                    });
                },
            );
            out.textures_delta.clear();
        }

        let mut btn_hits: Vec<(egui::Rect, egui::Rect)> = Vec::new();
        let mut stoich_hits: Vec<(egui::Rect, egui::Rect)> = Vec::new();
        fn walk(
            shape: &egui::epaint::Shape,
            clip: egui::Rect,
            hits: &mut Vec<(egui::Rect, egui::Rect)>,
            stoich_hits: &mut Vec<(egui::Rect, egui::Rect)>,
        ) {
            match shape {
                egui::epaint::Shape::Text(t) => {
                    if t.galley
                        .job
                        .text
                        .contains("Generate 3D Conformers (SDF/XYZ)")
                    {
                        let r = t.galley.rect.translate(t.pos.to_vec2());
                        hits.push((r, clip));
                    } else if t.galley.job.text.contains("g/mol")
                        && t.galley.job.text.contains("mg)")
                    {
                        let r = t.galley.rect.translate(t.pos.to_vec2());
                        stoich_hits.push((r, clip));
                    }
                }
                egui::epaint::Shape::Vec(v) => {
                    for s in v {
                        walk(s, clip, hits, stoich_hits);
                    }
                }
                _ => {}
            }
        }
        for cs in &out.shapes {
            walk(&cs.shape, cs.clip_rect, &mut btn_hits, &mut stoich_hits);
        }
        assert!(
            !btn_hits.is_empty(),
            "expected 'Generate 3D Conformers (SDF/XYZ)' button text to be painted at 1440x900"
        );
        for (text_rect, clip_rect) in btn_hits {
            assert!(
                text_rect.right() <= clip_rect.right() + 0.5,
                "conformer button text clipped on right: text_rect={text_rect:?}, clip_rect={clip_rect:?}"
            );
            assert!(
                text_rect.right() <= viewport.right() + 0.5,
                "conformer button text overflowed viewport: text_rect={text_rect:?}, viewport={viewport:?}"
            );
        }
        for (text_rect, clip_rect) in stoich_hits {
            assert!(
                text_rect.right() <= clip_rect.right() + 0.5,
                "stoichiometry text clipped on right: text_rect={text_rect:?}, clip_rect={clip_rect:?}"
            );
            assert!(
                text_rect.right() <= viewport.right() + 0.5,
                "stoichiometry text overflowed viewport: text_rect={text_rect:?}, viewport={viewport:?}"
            );
        }
    }
}
