//! Interactive 4-tab **`Elucidation`** Workbench Studio (`elucidation_panel`, Phase 35 Wave 2 + Phase 39).
//!
//! Integrates closed-loop Computer-Assisted Structure Elucidation (`CASE`), exotic heteronucleus
//! (`19F`/`31P`/`11B`/`29Si`) rule-based prediction + lazy `NMREXP-V1` status card, and 3D
//! conformer Boltzmann `DP4`/`DP4+` stereoisomer ranking with NOE `<r^-6>` contact tables.
//!
//! # Clean-Room Provenance & Literature Citations
//! Original clean-room Rust `egui` UI built strictly on `nmr_core::chem_analyt` and
//! `nmr_core::evidence_graph`:
//! - Elyashberg, M. E., Williams, A. J. & Blinov, K. A. (*Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**).
//! - Kuhn, H. W. (*Naval Res. Logist. Q.* **1955**, 2, 83–97); Munkres, J. (*J. Soc. Ind. Appl.
//!   Math.* **1957**, 5, 32–38) — optimal peak assignment residuals.
//! - Shannon, C. E. (*Bell Syst. Tech. J.* **1948**, 27, 379–423) — mutual-information 2D
//!   experiment suggestion cards.
//! - Smith, S. G. & Goodman, J. M. (*J. Am. Chem. Soc.* **2010**, 132, 12946–12959) — `DP4`.
//! - Grimblat, N., Zanardi, M. M. & Sarotti, A. M. (*J. Org. Chem.* **2015**, 80, 12526–12534)
//!   — `DP4+`.
//! - Haigh, C. W. & Mallion, R. B. (*Prog. Nucl. Magn. Reson. Spectrosc.* **1979**, 13, 303–344);
//!   Grant, D. M. & Cheney, B. V. (*J. Am. Chem. Soc.* **1967**, 89, 5315–5318) — 3D conformer
//!   shift physics.
//! - `19F`/`31P`/`11B`/`29Si` predictions use embedded 4-member int8 `NMRexp` GNN v1 ensembles
//!   (`4.10 MB` bundled, `CC-BY-4.0`, DOI `10.5281/zenodo.17296666`), keeping exact-identity
//!   inorganic species (`PF6-`, `BH4-`, `CFCl3`, `PH3`) on `literature-rule-v1`.
//!
//! Zero `std::fs` and zero `std::time::Instant` usage (`wasm32-unknown-unknown` clean).

use eframe::egui;
use nmr_core::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, compute_dp4_probabilities, compute_ensemble_noe_contacts, Atom3D,
    Bond3D, Conformer3D, ConformerEnsemble, Dp4Candidate, Dp4Config, Dp4Result, NoeContact,
    NoeStrength, DEFAULT_NOE_CUTOFF_ANGSTROM, DEFAULT_TEMPERATURE_K,
};
use nmr_core::chem_analyt::elucidation::{
    parse_h1_multiplicity, run_elucidation_loop, CarbonType, ElucidationLoopSession,
    ElucidationSessionResult, ForwardSimulationConfig, ObservedC13Peak, ObservedH1Peak,
    ObservedSpectra, ScoringConfig, SuggestionConfig,
};
use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    assess_hetero_calibration_with_warning, embedded_hetero_gnn_total_bytes,
    predict_all_heteronucleus_shifts_in_solvent, HeteroNucleus, HeteroShiftPrediction,
    NMREXP_CANONICAL_LICENSE, NMREXP_GNN_SOURCE_TAG, NMREXP_RULE_SOURCE_TAG, NMREXP_SOURCE_DOI,
};
use nmr_core::chem_analyt::isomer_search::{
    diagnose_elucidation_residuals, expand_and_rank_regioisomers, IsomerExpansionConfig,
    IsomerExpansionResult, IsomerMoveKind, ResidualCritique,
};
use nmr_core::chem_analyt::structure_gen::{
    generate_structures, parse_molecular_formula, SearchStatus, StructureGenConfig,
    StructureGenConstraints, StructureGenResult, DEFAULT_INTERACTIVE_MAX_CANDIDATES,
    DEFAULT_INTERACTIVE_MAX_NODES,
};
use nmr_core::chem_analyt::structure_gen_guided::{GuidedSearchConfig, GuidedSearchSession};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::evidence_graph::EvidenceGraph;
use nmr_core::lazy_model_loader::LazyModelState;

use crate::chem_canvas::HETERO_RULE_NOTE;
use crate::workbench_mode::{TYPE_BODY_PX, TYPE_CAPTION_PX, TYPE_HEADER_PX};

/// Active tab inside the `Elucidation` Workbench Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElucidationTab {
    #[default]
    Loop,
    Heteronuclei,
    ConformerDp4,
    DeNovoGenerator,
}

impl ElucidationTab {
    pub const ALL: [Self; 4] = [
        Self::Loop,
        Self::Heteronuclei,
        Self::ConformerDp4,
        Self::DeNovoGenerator,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Loop => "1. Structure Elucidation Loop",
            Self::Heteronuclei => "2. Heteronuclei (19F/31P/11B/29Si)",
            Self::ConformerDp4 => "3. 3D Conformer DP4 / DP4+",
            Self::DeNovoGenerator => "4. De Novo Generator",
        }
    }
}

/// Built-in synthetic presets for Tab 1 (Structure Elucidation Loop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElucidationPreset {
    ConstitutionalIsomers,
    PentavalentNitroRejection,
}

impl ElucidationPreset {
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstitutionalIsomers => "Constitutional Isomers (Synthetic Demo)",
            Self::PentavalentNitroRejection => "Pentavalent Nitro Rejection (Synthetic Demo)",
        }
    }
}

/// Built-in 1-click heteronucleus presets for Tab 2.
pub const HETERO_PRESETS: &[(&str, &str)] = &[
    ("Ar-CF3", "FC(F)(F)c1ccccc1"),
    ("PPh3", "c1ccc(P(c2ccccc2)c2ccccc2)cc1"),
    ("PO(OEt)3", "CCOP(=O)(OCC)OCC"),
    ("PhB(OH)2", "OB(O)c1ccccc1"),
    ("TMS", "C[Si](C)(C)C"),
    ("Silyl-alkyne", "C#C[Si](C)(C)C"),
];

/// Which synthetic experimental dataset is active in Tab 3 (`cis` vs `trans`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StereoisomerDemoTarget {
    #[default]
    Trans4MeCyclohexanol,
    Cis4MeCyclohexanol,
}

/// Actions emitted by [`render_elucidation_panel`] to the host workbench shell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElucidationAction {
    PullSmilesFromCanvas,
    LoadedPreset(String),
    RanElucidationLoop { ranked: usize, rejected: usize },
    PredictedHeteronuclei { count: usize },
    RecomputedDp4 { winner: String },
}

/// Computed conformer + `DP4`/`DP4+` snapshot for Tab 3.
#[derive(Debug, Clone)]
pub struct ConformerDp4Snapshot {
    pub cis_weights: Vec<f64>,
    pub cis_energies_kcal: Vec<(String, f64)>,
    pub trans_weights: Vec<f64>,
    pub trans_energies_kcal: Vec<(String, f64)>,
    pub cis_noe_contacts: Vec<NoeContact>,
    pub trans_noe_contacts: Vec<NoeContact>,
    pub dp4_result: Dp4Result,
    pub dp4_plus_result: Dp4Result,
    pub exp_h1_ppm: Vec<f64>,
    pub exp_c13_ppm: Vec<f64>,
}

/// Stateful controller for the 4-tab `Elucidation` Workbench Studio.
#[derive(Debug, Clone)]
pub struct ElucidationPanelState {
    pub active_tab: ElucidationTab,
    // --- Tab 1: CASE Loop ---
    pub candidates_text: String,
    pub h1_shifts_text: String,
    pub c13_shifts_text: String,
    pub expand_isomers: bool,
    pub expand_max_candidates: usize,
    pub expansion_result: Option<IsomerExpansionResult>,
    pub residual_critique: Option<ResidualCritique>,
    pub active_preset_label: String,
    preset_snapshot: Option<(String, String, String)>,
    pub session_result: Option<ElucidationSessionResult>,
    pub evidence_json: String,
    pub loop_error: Option<String>,
    // --- Tab 2: Heteronuclei ---
    pub hetero_smiles: String,
    pub hetero_solvent: String,
    pub hetero_predictions: Vec<HeteroShiftPrediction>,
    pub hetero_uncertainty_calibrated: bool,
    pub hetero_calibration_note: String,
    pub hetero_error: Option<String>,
    pub nmrexp_state: LazyModelState,
    // --- Tab 3: 3D Conformer DP4/DP4+ ---
    pub dp4_temp_k: f64,
    pub dp4_target: StereoisomerDemoTarget,
    pub dp4_inspect_cis: bool,
    pub dp4_snapshot: Option<ConformerDp4Snapshot>,
    pub dp4_error: Option<String>,
    // --- Tab 4: De Novo Structure Generator (Phase 39) ---
    pub gen_formula: String,
    pub gen_mode: String,
    pub gen_seed: u64,
    pub gen_max_candidates: usize,
    pub gen_max_nodes: u64,
    pub gen_max_hmbc_violations: usize,
    pub gen_max_cosy_violations: usize,
    pub gen_exclude_strained_cages: bool,
    pub gen_constraints_json: String,
    pub gen_used_guided: bool,
    pub gen_result: Option<StructureGenResult>,
    pub gen_error: Option<String>,
    pub gen_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub gen_snapshot: Option<String>,
    pub gen_session: Option<std::sync::Arc<std::sync::Mutex<GuidedSearchSession>>>,
    /// Incremental frame-sliced ranking session for Tab 1 (U2).
    pub loop_session: Option<ElucidationLoopSession>,
    /// Launch-time snapshot captured when `loop_session` started (Y1).
    pub loop_launch_snapshot: Option<String>,
    /// Snapshot of all Tab 1 ranking inputs from the last completed ranking (W3/X1/Y1 stale marker).
    pub loop_input_snapshot: Option<String>,
    pub status_message: String,
}

impl Default for ElucidationPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ElucidationPanelState {
    pub fn new() -> Self {
        let mut st = Self {
            active_tab: ElucidationTab::Loop,
            candidates_text: String::new(),
            h1_shifts_text: String::new(),
            c13_shifts_text: String::new(),
            expand_isomers: false,
            expand_max_candidates: 32,
            expansion_result: None,
            residual_critique: None,
            active_preset_label: String::new(),
            preset_snapshot: None,
            session_result: None,
            evidence_json: String::new(),
            loop_error: None,
            hetero_smiles: "FC(F)(F)c1ccccc1".to_string(),
            hetero_solvent: "CDCl3".to_string(),
            hetero_predictions: Vec::new(),
            hetero_uncertainty_calibrated: false,
            hetero_calibration_note: HETERO_RULE_NOTE.to_string(),
            hetero_error: None,
            nmrexp_state: LazyModelState::NotLoaded,
            dp4_temp_k: DEFAULT_TEMPERATURE_K,
            dp4_target: StereoisomerDemoTarget::Trans4MeCyclohexanol,
            dp4_inspect_cis: false,
            dp4_snapshot: None,
            dp4_error: None,
            gen_formula: "C4H8O".to_string(),
            gen_mode: "auto".to_string(),
            gen_seed: 42,
            gen_max_candidates: DEFAULT_INTERACTIVE_MAX_CANDIDATES,
            gen_max_nodes: DEFAULT_INTERACTIVE_MAX_NODES,
            gen_max_hmbc_violations: 1,
            gen_max_cosy_violations: 0,
            gen_exclude_strained_cages: false,
            gen_constraints_json: String::new(),
            gen_used_guided: false,
            gen_result: None,
            gen_error: None,
            gen_cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            gen_snapshot: None,
            gen_session: None,
            loop_session: None,
            loop_launch_snapshot: None,
            loop_input_snapshot: None,
            status_message: "Elucidation Studio ready (synthetic demos loaded).".to_string(),
        };
        st.load_elucidation_preset(ElucidationPreset::ConstitutionalIsomers);
        st.run_hetero_prediction();
        st.recompute_dp4_demo();
        st
    }

    /// Load a built-in synthetic demo preset for Tab 1 and immediately run the CASE loop.
    pub fn load_elucidation_preset(&mut self, preset: ElucidationPreset) {
        // Z2/N6: cancel any in-flight frame-sliced run so it cannot overwrite the preset later.
        let cancelled_inflight = self.loop_session.take().is_some();
        self.loop_launch_snapshot = None;
        self.active_preset_label = preset.label().to_string();
        match preset {
            ElucidationPreset::ConstitutionalIsomers => {
                self.candidates_text = "CCO\nCOC".to_string();
                self.h1_shifts_text = "1.25, 3.65, 2.60".to_string();
                self.c13_shifts_text = "18.4, 58.3".to_string();
            }
            ElucidationPreset::PentavalentNitroRejection => {
                self.candidates_text = "CC(=O)O\nCOC=O\nCN(=O)(=O)=O".to_string();
                self.h1_shifts_text = "2.10, 11.40".to_string();
                self.c13_shifts_text = "20.8, 177.2".to_string();
            }
        }
        self.preset_snapshot = Some((
            self.candidates_text.clone(),
            self.h1_shifts_text.clone(),
            self.c13_shifts_text.clone(),
        ));
        self.run_loop();
        if cancelled_inflight {
            self.status_message
                .push_str(" (cancelled previous in-flight run)");
        }
    }

    /// Starts an incremental frame-sliced Tab 1 ranking session (U2) so scoring 200–500
    /// candidates never freezes the desktop or WASM UI and Cancel returns partial results.
    pub fn start_loop_session(&mut self) -> Result<(), String> {
        self.loop_error = None;
        self.loop_session = None;
        // Y1: capture all ranking inputs at launch so any mid-run edit flags the result stale.
        let launch_snapshot = current_loop_snapshot(self);
        self.loop_launch_snapshot = None;
        let matches_preset = self.preset_snapshot.as_ref().is_some_and(|(c, h, c13)| {
            c == &self.candidates_text && h == &self.h1_shifts_text && c13 == &self.c13_shifts_text
        });
        if !matches_preset {
            self.active_preset_label = "Custom".to_string();
            self.preset_snapshot = None;
        }
        let candidates: Vec<String> = self
            .candidates_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if candidates.is_empty() {
            self.session_result = None;
            self.evidence_json.clear();
            let msg = "Enter at least one candidate SMILES per line.".to_string();
            self.loop_error = Some(msg.clone());
            return Err(msg);
        }
        let (h1_ppm, h1_peaks) = match parse_h1_input(&self.h1_shifts_text) {
            Ok(v) => v,
            Err(e) => {
                self.session_result = None;
                self.evidence_json.clear();
                self.loop_error = Some(e.clone());
                return Err(e);
            }
        };
        let (c13_ppm, c13_peaks) = match parse_c13_input(&self.c13_shifts_text) {
            Ok(v) => v,
            Err(e) => {
                self.session_result = None;
                self.evidence_json.clear();
                self.loop_error = Some(e.clone());
                return Err(e);
            }
        };
        let observed = ObservedSpectra {
            h1_ppm,
            c13_ppm,
            h1_peaks,
            c13_peaks,
            ..Default::default()
        };
        let sess = ElucidationLoopSession::new(
            &candidates,
            &observed,
            None,
            &ForwardSimulationConfig::default(),
            &ScoringConfig::default(),
            &SuggestionConfig::default(),
            None,
        )
        .map_err(|e| {
            let msg = format!("{} ({}): {e}", e.code(), "elucidation aborted");
            self.loop_error = Some(msg.clone());
            msg
        })?;
        self.loop_session = Some(sess);
        self.loop_launch_snapshot = Some(launch_snapshot);
        self.status_message = format!("Scoring {} candidate(s)...", candidates.len());
        Ok(())
    }

    /// Commits a completed or partial-cancelled [`ElucidationSessionResult`] to panel state
    /// using the snapshot captured at *launch* time (`launch_snapshot`) so edits made mid-run
    /// properly mark the finished/cancelled result stale (Y1).
    pub fn apply_loop_result(
        &mut self,
        exp_opt: Option<IsomerExpansionResult>,
        res: ElucidationSessionResult,
        launch_snapshot: Option<String>,
    ) {
        let critique = diagnose_elucidation_residuals(&res);
        let top_smi = res
            .ranked_candidates
            .first()
            .map(|c| c.canonical_smiles.clone());
        let mut graph = EvidenceGraph::new(
            Some(format!("CASE Session ({})", self.active_preset_label)),
            top_smi,
        );
        let json = match graph.attach_elucidation_summary("elucidation-loop-v1", &res) {
            Ok(()) => graph
                .to_json_pretty()
                .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}")),
            Err(errs) => format!("{{\"attach_errors\":{}}}", errs.len()),
        };
        self.status_message = format!(
            "Elucidation complete: {} ranked, {} rejected, {} suggestion(s).",
            res.ranked_candidates.len(),
            res.rejected_candidates.len(),
            res.suggestions.len()
        );
        self.expansion_result = exp_opt;
        self.residual_critique = Some(critique);
        self.session_result = Some(res);
        self.evidence_json = json;
        // Z3: store launch_snapshot directly (None is treated as stale, never fresh).
        self.loop_input_snapshot = launch_snapshot;
    }

    /// Returns `true` when a Tab 1 ranking is displayed and either its launch snapshot is
    /// missing (`None`, safe-by-construction fallback for Z3) or any input it consumes
    /// (candidates, observed 1H shifts, observed 13C shifts, `expand_isomers`, or
    /// `expand_max_candidates`) has changed since that ranking was computed (X1/Y1).
    pub fn is_loop_ranking_stale(&self) -> bool {
        self.session_result.is_some()
            && self
                .loop_input_snapshot
                .as_deref()
                .is_none_or(|snap| snap != current_loop_snapshot(self).as_str())
    }

    /// Run `run_elucidation_loop` synchronously (used by presets and unit tests).
    /// Clears stale results and `EvidenceGraph` JSON on any error.
    pub fn run_loop(&mut self) {
        // Z2: cancel any in-flight frame-sliced run so it cannot overwrite this synchronous result.
        self.loop_session = None;
        self.loop_launch_snapshot = None;
        self.loop_error = None;
        let launch_snapshot = current_loop_snapshot(self);
        let matches_preset = self.preset_snapshot.as_ref().is_some_and(|(c, h, c13)| {
            c == &self.candidates_text && h == &self.h1_shifts_text && c13 == &self.c13_shifts_text
        });
        if !matches_preset {
            self.active_preset_label = "Custom".to_string();
            self.preset_snapshot = None;
        }
        let candidates: Vec<String> = self
            .candidates_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if candidates.is_empty() {
            self.session_result = None;
            self.evidence_json.clear();
            self.loop_error = Some("Enter at least one candidate SMILES per line.".to_string());
            return;
        }

        let (h1_ppm, h1_peaks) = match parse_h1_input(&self.h1_shifts_text) {
            Ok(v) => v,
            Err(e) => {
                self.session_result = None;
                self.evidence_json.clear();
                self.loop_error = Some(e);
                return;
            }
        };
        let (c13_ppm, c13_peaks) = match parse_c13_input(&self.c13_shifts_text) {
            Ok(v) => v,
            Err(e) => {
                self.session_result = None;
                self.evidence_json.clear();
                self.loop_error = Some(e);
                return;
            }
        };

        let observed = ObservedSpectra {
            h1_ppm,
            c13_ppm,
            h1_peaks,
            c13_peaks,
            ..Default::default()
        };
        let sim_cfg = ForwardSimulationConfig::default();
        let score_cfg = ScoringConfig::default();
        let sugg_cfg = SuggestionConfig::default();

        let loop_out = if self.expand_isomers {
            let exp_cfg = IsomerExpansionConfig {
                max_candidates: self.expand_max_candidates.clamp(4, 128),
                max_depth: 1,
                ..Default::default()
            };
            expand_and_rank_regioisomers(
                &candidates,
                &observed,
                None,
                &exp_cfg,
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            )
            .map(|(exp, res)| (Some(exp), res))
        } else {
            run_elucidation_loop(
                &candidates,
                &observed,
                None,
                &sim_cfg,
                &score_cfg,
                &sugg_cfg,
                None,
            )
            .map(|res| (None, res))
        };

        match loop_out {
            Ok((exp_opt, res)) => {
                let critique = diagnose_elucidation_residuals(&res);
                let top_smi = res
                    .ranked_candidates
                    .first()
                    .map(|c| c.canonical_smiles.clone());
                let mut graph = EvidenceGraph::new(
                    Some(format!("CASE Session ({})", self.active_preset_label)),
                    top_smi,
                );
                let json = match graph.attach_elucidation_summary("elucidation-loop-v1", &res) {
                    Ok(()) => graph
                        .to_json_pretty()
                        .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}")),
                    Err(errs) => format!("{{\"attach_errors\":{}}}", errs.len()),
                };
                self.status_message = format!(
                    "Elucidation complete: {} ranked, {} rejected, {} suggestion(s).",
                    res.ranked_candidates.len(),
                    res.rejected_candidates.len(),
                    res.suggestions.len()
                );
                self.expansion_result = exp_opt;
                self.residual_critique = Some(critique);
                self.session_result = Some(res);
                self.evidence_json = json;
                self.loop_input_snapshot = Some(launch_snapshot);
            }
            Err(e) => {
                self.session_result = None;
                self.expansion_result = None;
                self.residual_critique = None;
                self.evidence_json.clear();
                self.loop_error = Some(format!("{} ({}): {e}", e.code(), "elucidation aborted"));
                self.status_message = "Elucidation failed; stale results cleared.".to_string();
            }
        }
    }

    /// Update Tab 2 SMILES (e.g. pulled from the active 2D canvas) and recompute predictions.
    pub fn set_hetero_smiles(&mut self, smiles: String) {
        self.hetero_smiles = smiles;
        self.run_hetero_prediction();
    }

    /// Predict `19F`, `31P`, `11B`, and `29Si` shifts for `self.hetero_smiles`.
    /// Clears stale predictions on any parse/validation error.
    pub fn run_hetero_prediction(&mut self) {
        self.hetero_error = None;
        let trimmed = self.hetero_smiles.trim();
        if trimmed.is_empty() {
            self.hetero_predictions.clear();
            self.hetero_uncertainty_calibrated = false;
            self.hetero_calibration_note = HETERO_RULE_NOTE.to_string();
            self.hetero_error = Some("SMILES input is empty.".to_string());
            return;
        }
        let mol = match AnalytMol::from_smiles(trimmed) {
            Ok(m) => m,
            Err(e) => {
                self.hetero_predictions.clear();
                self.hetero_uncertainty_calibrated = false;
                self.hetero_calibration_note = HETERO_RULE_NOTE.to_string();
                self.hetero_error = Some(format!("Invalid SMILES '{trimmed}': {e}"));
                return;
            }
        };
        match predict_all_heteronucleus_shifts_in_solvent(&mol, Some(&self.hetero_solvent)) {
            Ok(preds) => {
                let count = preds.len();
                let (is_cal, note) = assess_hetero_calibration_with_warning(&mol, &preds, true);
                self.hetero_predictions = preds;
                self.hetero_uncertainty_calibrated = is_cal;
                self.hetero_calibration_note = note;
                self.status_message = if count == 0 {
                    "No F, P, B, or Si atoms found in SMILES.".to_string()
                } else {
                    let src = if self
                        .hetero_predictions
                        .iter()
                        .all(|p| p.source == NMREXP_GNN_SOURCE_TAG)
                    {
                        NMREXP_GNN_SOURCE_TAG
                    } else {
                        NMREXP_RULE_SOURCE_TAG
                    };
                    format!("Predicted {count} heteronuclear site(s) ({src}).")
                };
            }
            Err(e) => {
                self.hetero_predictions.clear();
                self.hetero_uncertainty_calibrated = false;
                self.hetero_calibration_note = HETERO_RULE_NOTE.to_string();
                self.hetero_error = Some(format!("Heteronuclear prediction failed: {e}"));
            }
        }
    }

    /// Recompute the built-in *cis*- vs *trans*-4-methylcyclohexanol conformer Boltzmann weights,
    /// NOE `<r^-6>` contacts, and `DP4` vs `DP4+` posteriors.
    pub fn recompute_dp4_demo(&mut self) {
        self.dp4_error = None;
        if !self.dp4_temp_k.is_finite() || self.dp4_temp_k <= 0.0 {
            self.dp4_snapshot = None;
            self.dp4_error = Some("Temperature must be finite and > 0 K.".to_string());
            return;
        }

        let (cis_ens, trans_ens) = build_4_methylcyclohexanol_ensembles();
        let cis_weights = match compute_boltzmann_weights(
            &cis_ens
                .conformers
                .iter()
                .map(|c| c.energy_kcal_mol)
                .collect::<Vec<_>>(),
            self.dp4_temp_k,
        ) {
            Ok(w) => w,
            Err(e) => {
                self.dp4_snapshot = None;
                self.dp4_error = Some(format!("cis Boltzmann error: {e}"));
                return;
            }
        };
        let trans_weights = match compute_boltzmann_weights(
            &trans_ens
                .conformers
                .iter()
                .map(|c| c.energy_kcal_mol)
                .collect::<Vec<_>>(),
            self.dp4_temp_k,
        ) {
            Ok(w) => w,
            Err(e) => {
                self.dp4_snapshot = None;
                self.dp4_error = Some(format!("trans Boltzmann error: {e}"));
                return;
            }
        };
        let cis_noe_contacts =
            compute_ensemble_noe_contacts(&cis_ens, self.dp4_temp_k, DEFAULT_NOE_CUTOFF_ANGSTROM)
                .unwrap_or_default();
        let trans_noe_contacts =
            compute_ensemble_noe_contacts(&trans_ens, self.dp4_temp_k, DEFAULT_NOE_CUTOFF_ANGSTROM)
                .unwrap_or_default();

        // Literature-style synthetic Boltzmann-averaged 1H/13C shifts for cis vs trans
        // 4-methylcyclohexanol (C1-OH, C2/C6, C3/C5, C4-Me, and Me carbon).
        let candidates = vec![
            Dp4Candidate::new(
                "cis-4-methylcyclohexanol",
                vec![3.92, 1.56, 1.44, 1.49, 0.93],
                vec![66.4, 31.8, 29.1, 31.0, 21.3],
            ),
            Dp4Candidate::new(
                "trans-4-methylcyclohexanol",
                vec![3.50, 1.92, 1.02, 1.35, 0.89],
                vec![71.2, 35.8, 33.1, 31.7, 22.1],
            ),
        ];
        let (exp_h1_ppm, exp_c13_ppm) = match self.dp4_target {
            StereoisomerDemoTarget::Trans4MeCyclohexanol => (
                vec![3.52, 1.90, 1.05, 1.36, 0.90],
                vec![71.0, 35.6, 33.0, 31.6, 22.0],
            ),
            StereoisomerDemoTarget::Cis4MeCyclohexanol => (
                vec![3.90, 1.58, 1.43, 1.48, 0.92],
                vec![66.6, 32.0, 29.2, 30.9, 21.4],
            ),
        };

        let dp4_result = match compute_dp4_probabilities(
            &candidates,
            &exp_h1_ppm,
            &exp_c13_ppm,
            &Dp4Config::dp4(),
        ) {
            Ok(r) => r,
            Err(e) => {
                self.dp4_snapshot = None;
                self.dp4_error = Some(format!("DP4 error: {e}"));
                return;
            }
        };
        let dp4_plus_result = match compute_dp4_probabilities(
            &candidates,
            &exp_h1_ppm,
            &exp_c13_ppm,
            &Dp4Config::dp4_plus(),
        ) {
            Ok(r) => r,
            Err(e) => {
                self.dp4_snapshot = None;
                self.dp4_error = Some(format!("DP4+ error: {e}"));
                return;
            }
        };

        let cis_energies_kcal = cis_ens
            .conformers
            .iter()
            .map(|c| (c.id.clone(), c.energy_kcal_mol))
            .collect();
        let trans_energies_kcal = trans_ens
            .conformers
            .iter()
            .map(|c| (c.id.clone(), c.energy_kcal_mol))
            .collect();

        self.dp4_snapshot = Some(ConformerDp4Snapshot {
            cis_weights,
            cis_energies_kcal,
            trans_weights,
            trans_energies_kcal,
            cis_noe_contacts,
            trans_noe_contacts,
            dp4_result,
            dp4_plus_result,
            exp_h1_ppm,
            exp_c13_ppm,
        });
    }
}

/// Render the full 4-tab `Elucidation` Workbench Studio.
pub fn render_elucidation_panel(
    ui: &mut egui::Ui,
    state: &mut ElucidationPanelState,
) -> Vec<ElucidationAction> {
    let mut actions = Vec::new();

    ui.vertical(|ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("Elucidation Studio")
                    .size(TYPE_HEADER_PX)
                    .strong(),
            );
            ui.separator();
            for tab in ElucidationTab::ALL {
                let selected = state.active_tab == tab;
                if ui
                    .selectable_label(
                        selected,
                        egui::RichText::new(tab.label()).size(TYPE_BODY_PX),
                    )
                    .clicked()
                {
                    state.active_tab = tab;
                }
            }
        });
        ui.label(
            egui::RichText::new(&state.status_message)
                .size(TYPE_CAPTION_PX)
                .color(egui::Color32::from_gray(95)),
        );
        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("elucidation_studio_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| match state.active_tab {
                ElucidationTab::Loop => render_loop_tab(ui, state, &mut actions),
                ElucidationTab::Heteronuclei => render_hetero_tab(ui, state, &mut actions),
                ElucidationTab::ConformerDp4 => render_dp4_tab(ui, state, &mut actions),
                ElucidationTab::DeNovoGenerator => render_de_novo_tab(ui, state),
            });
    });

    actions
}

fn current_loop_snapshot(state: &ElucidationPanelState) -> String {
    format!(
        "{}\x1f{}\x1f{}\x1f{}\x1f{}",
        state.candidates_text,
        state.h1_shifts_text,
        state.c13_shifts_text,
        state.expand_isomers,
        state.expand_max_candidates
    )
}

fn current_gen_snapshot(state: &ElucidationPanelState) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}",
        state.gen_formula.trim(),
        state.gen_mode,
        state.gen_seed,
        state.gen_max_candidates,
        state.gen_max_nodes,
        state.gen_max_hmbc_violations,
        state.gen_max_cosy_violations,
        state.gen_exclude_strained_cages,
        state.gen_constraints_json.trim()
    )
}

const EXAMPLE_CONSTRAINTS_JSON: &str = r#"{
  "atom_constraints": [
    { "id": 0, "element": "C", "carbon_multiplicity": "CH3", "exact_h_count": null, "h_count_range": null, "exchangeable": false, "label": "Me1" },
    { "id": 1, "element": "C", "carbon_multiplicity": "C",   "exact_h_count": null, "h_count_range": null, "exchangeable": false, "label": "C=O" },
    { "id": 2, "element": "O", "carbon_multiplicity": null,  "exact_h_count": null, "h_count_range": null, "exchangeable": false, "label": "O" },
    { "id": 3, "element": "C", "carbon_multiplicity": "CH2", "exact_h_count": null, "h_count_range": null, "exchangeable": false, "label": "CH2" },
    { "id": 4, "element": "C", "carbon_multiplicity": "CH3", "exact_h_count": null, "h_count_range": null, "exchangeable": false, "label": "Me2" }
  ],
  "correlations": [
    { "kind": "Hmbc", "from_nodes": [0], "to_nodes": [1], "allow_long_range": false, "label": "2J Me1->CO" },
    { "kind": "Cosy", "from_nodes": [3], "to_nodes": [4], "allow_long_range": false, "label": "3J CH2-Me2" }
  ],
  "required_fragments": [],
  "forbidden_fragments": []
}"#;

fn draw_mol_thumbnail(ui: &mut egui::Ui, smiles: &str) {
    let size = egui::vec2(104.0, 56.0);
    let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(248, 250, 252));
    painter.rect_stroke(
        rect,
        4.0,
        egui::Stroke::new(0.75, egui::Color32::from_gray(215)),
        egui::StrokeKind::Inside,
    );
    let Ok(mut mol) = AnalytMol::from_smiles(smiles) else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "?",
            egui::FontId::monospace(11.0),
            egui::Color32::from_gray(130),
        );
        return;
    };
    if mol.atoms.is_empty() {
        return;
    }
    mol.generate_2d_coords_if_missing();
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for a in &mol.atoms {
        min_x = min_x.min(a.x);
        max_x = max_x.max(a.x);
        min_y = min_y.min(a.y);
        max_y = max_y.max(a.y);
    }
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_y - min_y).max(1.0);
    let pad = 9.0f32;
    let draw_w = (rect.width() - 2.0 * pad).max(10.0);
    let draw_h = (rect.height() - 2.0 * pad).max(10.0);
    let scale = (draw_w as f64 / span_x).min(draw_h as f64 / span_y);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let to_pt = |x: f64, y: f64| -> egui::Pos2 {
        egui::pos2(
            rect.center().x + ((x - cx) * scale) as f32,
            rect.center().y - ((y - cy) * scale) as f32,
        )
    };
    let bond_col = egui::Color32::from_gray(45);
    for b in &mol.bonds {
        let p1 = to_pt(mol.atoms[b.a].x, mol.atoms[b.a].y);
        let p2 = to_pt(mol.atoms[b.b].x, mol.atoms[b.b].y);
        let d = p2 - p1;
        let len = d.length().max(1e-3);
        let perp = egui::vec2(-d.y / len, d.x / len) * 2.1;
        if b.order == 2 {
            painter.line_segment([p1 + perp, p2 + perp], egui::Stroke::new(1.1, bond_col));
            painter.line_segment([p1 - perp, p2 - perp], egui::Stroke::new(1.1, bond_col));
        } else if b.order == 3 {
            painter.line_segment([p1, p2], egui::Stroke::new(1.1, bond_col));
            painter.line_segment(
                [p1 + perp * 1.4, p2 + perp * 1.4],
                egui::Stroke::new(1.0, bond_col),
            );
            painter.line_segment(
                [p1 - perp * 1.4, p2 - perp * 1.4],
                egui::Stroke::new(1.0, bond_col),
            );
        } else {
            painter.line_segment([p1, p2], egui::Stroke::new(1.2, bond_col));
        }
    }
    for a in &mol.atoms {
        if a.element == "C" {
            continue;
        }
        let pt = to_pt(a.x, a.y);
        let col = match a.element.as_str() {
            "O" => egui::Color32::from_rgb(185, 28, 28),
            "N" => egui::Color32::from_rgb(29, 78, 216),
            "S" => egui::Color32::from_rgb(161, 98, 7),
            "F" | "Cl" => egui::Color32::from_rgb(21, 128, 61),
            "Br" | "I" => egui::Color32::from_rgb(126, 34, 206),
            _ => egui::Color32::from_gray(55),
        };
        painter.circle_filled(pt, 5.2, egui::Color32::from_rgb(248, 250, 252));
        painter.text(
            pt,
            egui::Align2::CENTER_CENTER,
            &a.element,
            egui::FontId::proportional(9.5),
            col,
        );
    }
}

fn render_de_novo_tab(ui: &mut egui::Ui, state: &mut ElucidationPanelState) {
    // Advance any active frame-sliced Stage 3 guided search (keeps UI 60 fps & Cancel instant
    // on both native desktop and wasm32-unknown-unknown!).
    let mut active_progress: Option<(usize, usize, usize, u64)> = None;
    if let Some(sess_arc) = state.gen_session.clone() {
        let mut finished = false;
        let mut snapshot: Option<StructureGenResult> = None;
        if let Ok(mut sess) = sess_arc.lock() {
            // U2: adaptive intra-restart step budget (Instant-free, wasm32-clean) keeps
            // every frame well under ~100 ms even for C20H30O2 and C60H90O6.
            let ha = parse_molecular_formula(&state.gen_formula)
                .map(|f| f.heavy_atom_count())
                .unwrap_or(10);
            let slice_steps = if ha > 40 {
                4
            } else if ha > 20 {
                16
            } else {
                100
            };
            finished = sess.step_steps(slice_steps);
            active_progress = Some(sess.progress());
            snapshot = Some(sess.finish());
        }
        if let Some(res) = snapshot {
            state.gen_result = Some(res);
        }
        if finished {
            state.gen_session = None;
            if let Some(ref res) = state.gen_result {
                state.status_message = format!(
                    "Generated {} structure(s) for {} ({:?}).",
                    res.structures.len(),
                    res.formula,
                    res.status
                );
            }
        } else {
            ui.ctx().request_repaint();
        }
    }

    ui.heading(
        egui::RichText::new("De Novo Constitutional Structure Generator").size(TYPE_HEADER_PX),
    );
    ui.label(
        egui::RichText::new(
            "Clean-room Stage 1 exhaustive, Stage 2 constraint-propagating, and Stage 3 Faulon (1996) frame-sliced guided search. Always enforces honest completeness reporting and node caps for responsive desktop & WASM execution.",
        )
        .size(TYPE_CAPTION_PX)
        .color(egui::Color32::from_gray(95)),
    );
    ui.add_space(6.0);

    ui.horizontal_wrapped(|ui| {
        ui.label("Formula:");
        ui.add(egui::TextEdit::singleline(&mut state.gen_formula).desired_width(110.0));
        ui.label("Mode:");
        egui::ComboBox::from_id_salt("p39_gen_mode")
            .selected_text(&state.gen_mode)
            .show_ui(ui, |ui| {
                for m in ["auto", "exhaustive", "guided"] {
                    ui.selectable_value(&mut state.gen_mode, m.to_string(), m);
                }
            });
        ui.label("Seed:");
        ui.add(egui::DragValue::new(&mut state.gen_seed).range(0..=u64::MAX));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Max candidates:");
        ui.add(egui::DragValue::new(&mut state.gen_max_candidates).range(1..=5_000));
        ui.label("Max nodes:");
        ui.add(egui::DragValue::new(&mut state.gen_max_nodes).range(100..=1_000_000));
        ui.label("HMBC viol <=:");
        ui.add(egui::DragValue::new(&mut state.gen_max_hmbc_violations).range(0..=10));
        ui.label("COSY viol <=:");
        ui.add(egui::DragValue::new(&mut state.gen_max_cosy_violations).range(0..=10));
        ui.checkbox(
            &mut state.gen_exclude_strained_cages,
            "Exclude strained 3-ring cages",
        );
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Optional Constraints JSON (DEPT/HSQC/COSY/HMBC/fragments):")
                .size(TYPE_CAPTION_PX),
        );
        if ui.small_button("Insert Example (2-butanone)").clicked() {
            state.gen_formula = "C4H8O".to_string();
            state.gen_constraints_json = EXAMPLE_CONSTRAINTS_JSON.to_string();
        }
        if ui.small_button("Clear").clicked() {
            state.gen_constraints_json.clear();
        }
    });
    ui.label(
        egui::RichText::new(
            "Schema: {\"atom_constraints\":[{\"id\":0,\"element\":\"C\",\"carbon_multiplicity\":\"CH3\"}], \"correlations\":[{\"kind\":\"Hmbc\",\"from_nodes\":[0],\"to_nodes\":[1],\"allow_long_range\":false}], \"required_fragments\":[], \"forbidden_fragments\":[]}",
        )
        .size(TYPE_CAPTION_PX - 1.0)
        .color(egui::Color32::from_gray(115)),
    );
    ui.add(
        egui::TextEdit::multiline(&mut state.gen_constraints_json)
            .desired_rows(3)
            .desired_width(f32::INFINITY)
            .font(egui::TextStyle::Monospace),
    );

    ui.add_space(6.0);
    let is_running = state.gen_session.is_some();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(!is_running, egui::Button::new("Generate Structures"))
            .clicked()
        {
            state
                .gen_cancel
                .store(false, std::sync::atomic::Ordering::Relaxed);
            state.gen_error = None;
            state.gen_session = None;
            match parse_molecular_formula(&state.gen_formula) {
                Err(e) => state.gen_error = Some(e.to_string()),
                Ok(formula) => {
                    let parsed_constraints = if state.gen_constraints_json.trim().is_empty() {
                        Ok(StructureGenConstraints::default())
                    } else {
                        serde_json::from_str::<StructureGenConstraints>(&state.gen_constraints_json)
                            .map_err(|e| format!("Invalid constraints JSON: {e}"))
                    };
                    match parsed_constraints {
                        Err(e) => state.gen_error = Some(e),
                        Ok(constraints) => {
                            state.gen_snapshot = Some(current_gen_snapshot(state));
                            let cfg = StructureGenConfig {
                                seed: state.gen_seed,
                                max_candidates: state.gen_max_candidates,
                                max_nodes: Some(state.gen_max_nodes),
                                max_time_ms: None,
                                max_hmbc_violations: state.gen_max_hmbc_violations,
                                max_cosy_violations: state.gen_max_cosy_violations,
                                exclude_strained_cages: state.gen_exclude_strained_cages,
                                cancel: Some(std::sync::Arc::clone(&state.gen_cancel)),
                                ..Default::default()
                            };
                            let over_cap = cfg
                                .max_exhaustive_heavy_atoms
                                .is_some_and(|cap| formula.heavy_atom_count() > cap);
                            let use_guided = state.gen_mode == "guided"
                                || (state.gen_mode == "auto" && over_cap);
                            if use_guided {
                                match GuidedSearchSession::new(
                                    &formula,
                                    &constraints,
                                    &cfg,
                                    &GuidedSearchConfig::default(),
                                ) {
                                    Ok(sess) => {
                                        state.gen_used_guided = true;
                                        state.gen_session =
                                            Some(std::sync::Arc::new(std::sync::Mutex::new(sess)));
                                        state.status_message =
                                            "Running frame-sliced Stage 3 guided search..."
                                                .to_string();
                                        ui.ctx().request_repaint();
                                    }
                                    Err(e) => state.gen_error = Some(e.to_string()),
                                }
                            } else {
                                match generate_structures(&formula, &constraints, &cfg) {
                                    Ok(res) => {
                                        state.gen_used_guided = false;
                                        state.status_message = format!(
                                            "Generated {} structure(s) for {} ({:?}).",
                                            res.structures.len(),
                                            res.formula,
                                            res.status
                                        );
                                        state.gen_result = Some(res);
                                    }
                                    Err(e) => state.gen_error = Some(e.to_string()),
                                }
                            }
                        }
                    }
                }
            }
        }
        if ui
            .add_enabled(is_running, egui::Button::new("Cancel"))
            .clicked()
        {
            state
                .gen_cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(sess_arc) = &state.gen_session {
                if let Ok(mut sess) = sess_arc.lock() {
                    sess.request_cancel();
                    state.gen_result = Some(sess.finish());
                }
            }
            state.gen_session = None;
            state.status_message = "Search cancelled.".to_string();
        }
        if let Some(ref res) = state.gen_result {
            if !res.structures.is_empty()
                && ui
                    .button("Send All Candidates (up to 500) to Elucidation Loop")
                    .clicked()
            {
                // Z2/N6: cancel any in-flight Tab 1 frame-sliced run before loading new candidates.
                let cancelled_inflight = state.loop_session.take().is_some();
                state.loop_launch_snapshot = None;
                // V3/V7: send the full pool (up to 500) so Phase 38 ranks by data before cutting.
                let smiles: Vec<String> = res
                    .structures
                    .iter()
                    .take(500)
                    .map(|s| s.smiles.clone())
                    .collect();
                state.candidates_text = smiles.join("\n");
                state.active_tab = ElucidationTab::Loop;
                state.status_message = format!(
                    "Loaded {} generated candidate(s) into Tab 1 for evidence ranking.{}",
                    smiles.len(),
                    if cancelled_inflight {
                        " (cancelled previous in-flight run)"
                    } else {
                        ""
                    }
                );
            }
        }
    });

    if let Some((done, total, found, nodes)) = active_progress {
        let frac = if total > 0 {
            (done as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ui.add_space(4.0);
        ui.add(egui::ProgressBar::new(frac).show_percentage().text(format!(
            "Restart {done}/{total} | {found} unique | {nodes} steps"
        )));
    }

    if let Some(ref snap) = state.gen_snapshot {
        if state.gen_result.is_some() && *snap != current_gen_snapshot(state) {
            ui.add_space(4.0);
            render_amber_banner(
                ui,
                "Results Out of Date",
                "Inputs changed since the last run. Click 'Generate Structures' to refresh.",
            );
        }
    }

    if let Some(ref err) = state.gen_error {
        ui.add_space(4.0);
        render_amber_banner(ui, "Generation Error", err);
    }

    if let Some(ref res) = state.gen_result {
        ui.add_space(6.0);
        let status_color = if res.status == SearchStatus::Exhaustive {
            egui::Color32::from_rgb(22, 101, 52)
        } else {
            egui::Color32::from_rgb(180, 83, 9)
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(format!("Status: {:?}", res.status))
                    .strong()
                    .color(status_color),
            );
            ui.label(format!(
                "| {} unique | {} nodes | guided={} | dups={}",
                res.structures.len(),
                res.nodes_explored,
                state.gen_used_guided,
                res.duplicates_rejected
            ));
        });
        if res.violations_are_upper_bounds {
            render_amber_banner(
                ui,
                "Non-Exhaustive Upper Bounds",
                "Search stopped before completion; reported HMBC/COSY violation counts are upper bounds.",
            );
        }
        for w in &res.warnings {
            ui.label(
                egui::RichText::new(format!("Warning: {w}"))
                    .size(TYPE_CAPTION_PX)
                    .color(egui::Color32::from_rgb(146, 64, 14)),
            );
        }
        ui.add_space(4.0);
        egui::Grid::new("p39_gen_results_grid")
            .striped(true)
            .num_columns(5)
            .show(ui, |ui| {
                ui.strong("#");
                ui.strong("Structure");
                ui.strong("SMILES");
                ui.strong("HMBC v");
                ui.strong("COSY v");
                ui.end_row();
                for (idx, s) in res.structures.iter().take(100).enumerate() {
                    ui.label(format!("{}", idx + 1));
                    draw_mol_thumbnail(ui, &s.smiles);
                    ui.label(egui::RichText::new(&s.smiles).monospace());
                    ui.label(format!("{}", s.hmbc_violations));
                    ui.label(format!("{}", s.cosy_violations));
                    ui.end_row();
                }
            });
    }
}

fn render_amber_banner(ui: &mut egui::Ui, title: &str, body: &str) {
    let bg = egui::Color32::from_rgb(254, 243, 199);
    let border = egui::Color32::from_rgb(217, 119, 6);
    let text = egui::Color32::from_rgb(120, 53, 15);
    egui::Frame::NONE
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, border))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(title)
                    .size(TYPE_BODY_PX)
                    .strong()
                    .color(text),
            );
            if !body.is_empty() {
                ui.label(egui::RichText::new(body).size(TYPE_CAPTION_PX).color(text));
            }
        });
}

fn render_loop_tab(
    ui: &mut egui::Ui,
    state: &mut ElucidationPanelState,
    actions: &mut Vec<ElucidationAction>,
) {
    // U2: Advance any active frame-sliced Tab 1 ranking session (keeps UI responsive & Cancel instant).
    let mut loop_progress: Option<(usize, usize, usize)> = None;
    if let Some(mut sess) = state.loop_session.take() {
        match sess.step(1) {
            Ok(true) => match sess.finish() {
                Ok(res) => {
                    let launch_snap = state.loop_launch_snapshot.take();
                    state.apply_loop_result(None, res, launch_snap);
                    if let Some(r) = &state.session_result {
                        actions.push(ElucidationAction::RanElucidationLoop {
                            ranked: r.ranked_candidates.len(),
                            rejected: r.rejected_candidates.len(),
                        });
                    }
                }
                Err(e) => {
                    state.loop_launch_snapshot = None;
                    state.loop_error = Some(format!("{} (elucidation aborted): {e}", e.code()));
                }
            },
            Ok(false) => {
                loop_progress = Some(sess.progress());
                state.loop_session = Some(sess);
                ui.ctx().request_repaint();
            }
            Err(e) => {
                state.loop_launch_snapshot = None;
                state.loop_error = Some(format!("{} (elucidation aborted): {e}", e.code()));
            }
        }
    }

    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Presets:").strong().size(TYPE_BODY_PX));
        for preset in [
            ElucidationPreset::ConstitutionalIsomers,
            ElucidationPreset::PentavalentNitroRejection,
        ] {
            if ui
                .button(egui::RichText::new(preset.label()).size(TYPE_CAPTION_PX))
                .clicked()
            {
                state.load_elucidation_preset(preset);
                actions.push(ElucidationAction::LoadedPreset(preset.label().to_string()));
            }
        }
    });
    ui.label(
        egui::RichText::new(
            "Built-in presets are synthetic demonstrations for interactive CASE workflow inspection.",
        )
        .size(TYPE_CAPTION_PX)
        .color(egui::Color32::from_gray(100)),
    );
    ui.add_space(6.0);

    // Small item #3 + U2: keep candidate count + Run/Cancel + progress prominently at top
    // so users never have to scroll past 200+ SMILES after handing off from Tab 4.
    let cand_count = state
        .candidates_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();
    let loop_running = state.loop_session.is_some();
    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new(format!("Candidates loaded: {cand_count}"))
                .strong()
                .size(TYPE_BODY_PX),
        );
        if ui
            .add_enabled(
                !loop_running,
                egui::Button::new(
                    egui::RichText::new("Run Elucidation Loop")
                        .strong()
                        .size(TYPE_BODY_PX),
                ),
            )
            .clicked()
        {
            if state.expand_isomers {
                state.run_loop();
                if let Some(res) = &state.session_result {
                    actions.push(ElucidationAction::RanElucidationLoop {
                        ranked: res.ranked_candidates.len(),
                        rejected: res.rejected_candidates.len(),
                    });
                }
            } else if state.start_loop_session().is_ok() {
                ui.ctx().request_repaint();
            }
        }
        if ui
            .add_enabled(loop_running, egui::Button::new("Cancel"))
            .clicked()
        {
            if let Some(sess) = state.loop_session.take() {
                let launch_snap = state.loop_launch_snapshot.take();
                if let Ok(partial) = sess.finalize_snapshot() {
                    let n = partial.ranked_candidates.len();
                    state.apply_loop_result(None, partial, launch_snap);
                    state.status_message =
                        format!("Elucidation cancelled; showing {n} partial ranked candidate(s).");
                }
            }
        }
    });
    if let Some((done, total, valid)) = loop_progress {
        let frac = if total > 0 {
            (done as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ui.add(
            egui::ProgressBar::new(frac)
                .show_percentage()
                .text(format!("Scored {done}/{total} ({valid} valid)")),
        );
    }
    ui.add_space(4.0);

    ui.columns(2, |cols| {
        cols[0].label(
            egui::RichText::new("Candidate SMILES (one per line)")
                .strong()
                .size(TYPE_BODY_PX),
        );
        egui::ScrollArea::vertical()
            .id_salt("p39_cand_smiles_scroll")
            .max_height(88.0)
            .show(&mut cols[0], |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut state.candidates_text)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .font(egui::FontId::monospace(TYPE_CAPTION_PX)),
                );
            });

        cols[1].label(
            egui::RichText::new(
                "Observed 1H shifts (comma/space ppm, or one per line: ppm integral [mult] [J1,J2]; space required for integral)",
            )
            .strong()
            .size(TYPE_CAPTION_PX),
        );
        cols[1].add(
            egui::TextEdit::multiline(&mut state.h1_shifts_text)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .font(egui::FontId::monospace(TYPE_CAPTION_PX)),
        );
        cols[1].add_space(4.0);
        cols[1].label(
            egui::RichText::new(
                "Observed 13C shifts (comma/space ppm, or one per line: ppm [C|CH|CH2|CH3])",
            )
            .strong()
            .size(TYPE_CAPTION_PX),
        );
        cols[1].add(
            egui::TextEdit::multiline(&mut state.c13_shifts_text)
                .desired_rows(2)
                .desired_width(f32::INFINITY)
                .font(egui::FontId::monospace(TYPE_CAPTION_PX)),
        );
        cols[1].add_space(4.0);
        cols[1].horizontal(|ui| {
            ui.checkbox(
                &mut state.expand_isomers,
                egui::RichText::new("Expand Regioisomers").size(TYPE_CAPTION_PX),
            );
            if state.expand_isomers {
                ui.label(egui::RichText::new("max:").size(TYPE_CAPTION_PX));
                ui.add(
                    egui::DragValue::new(&mut state.expand_max_candidates)
                        .range(4..=128)
                        .speed(1),
                );
            }
        });
    });

    ui.add_space(8.0);
    // U3: surface generation cap truncation right next to the ranking table too.
    if let Some(ref gen) = state.gen_result {
        let cap_msg = match gen.status {
            SearchStatus::StoppedAtNodeLimit => Some(format!(
                "Generation stopped at max_nodes ({} explored); results may be incomplete.",
                gen.nodes_explored
            )),
            SearchStatus::StoppedAtTimeLimit => Some(format!(
                "Generation stopped at max_time_ms ({:.0} ms); results may be incomplete.",
                gen.elapsed_ms
            )),
            SearchStatus::StoppedAtCandidateLimit => Some(format!(
                "Generation stopped at max_candidates ({} returned); additional valid isomers may exist.",
                gen.structures.len()
            )),
            _ => None,
        };
        if let Some(msg) = cap_msg {
            render_amber_banner(ui, "Generation Cap Reached", &msg);
            ui.add_space(4.0);
        }
    }
    if let Some(err) = &state.loop_error {
        render_amber_banner(ui, "Elucidation error (stale output cleared)", err);
        return;
    }

    let Some(res) = &state.session_result else {
        return;
    };

    // W3/X1: warn prominently if ANY Tab 1 ranking input (candidates, observed 1H/13C
    // shifts, Expand Regioisomers toggle, or max regioisomers) changed since the
    // displayed ranking was computed.
    if state.is_loop_ranking_stale() {
        render_amber_banner(
            ui,
            "Ranking Out of Date",
            "Inputs changed since this ranking was computed. Click 'Run Elucidation Loop' to update.",
        );
        ui.add_space(6.0);
    }

    if !res.rejected_candidates.is_empty() {
        let details = res
            .rejected_candidates
            .iter()
            .map(|r| format!("- {} [{}]: {}", r.smiles, r.error_code, r.reason))
            .collect::<Vec<_>>()
            .join("\n");
        render_amber_banner(
            ui,
            &format!(
                "Rejected candidate(s) ({}) — excluded before scoring",
                res.rejected_candidates.len()
            ),
            &details,
        );
        ui.add_space(6.0);
    }

    if let Some(ref exp) = state.expansion_result {
        if exp.truncated {
            render_amber_banner(
                ui,
                "Regioisomer expansion truncated",
                &format!(
                    "Candidate cap ({}) reached; all valid supplied seeds were kept and scored, \
                     but additional generated isomers were omitted.",
                    state.expand_max_candidates
                ),
            );
            ui.add_space(6.0);
        }
    }

    if res.none_of_these_fit {
        let mut body = res.none_of_these_fit_reason.clone().unwrap_or_else(|| {
            "Best candidate does not adequately explain the observed spectra; consider restarting with a broader scaffold set.".to_string()
        });
        if let Some(ref crit) = state.residual_critique {
            if let Some(ref scaf) = crit.banned_scaffold_signature {
                body.push_str(&format!(
                    "\nSuggested excluded Murcko scaffold (expand regioisomers first): {scaf}"
                ));
            }
            if !crit.unexplained_shift_regions.is_empty() {
                body.push_str(&format!(
                    "\nUnexplained regions: {}",
                    crit.unexplained_shift_regions.join("; ")
                ));
            }
            body.push_str(&format!("\n{}", crit.summary));
        }
        render_amber_banner(
            ui,
            &format!(
                "None of these fit — Scaffold restart recommended (p_none={:.2})",
                res.none_of_these_fit_prob
            ),
            &body,
        );
        ui.add_space(6.0);
    }

    ui.label(
        egui::RichText::new(format!(
            "Ranked Hypotheses — verdict: {} | entropy {:.3} bits{}",
            res.verdict,
            res.posterior_entropy_bits,
            if res.is_degenerate {
                " (degenerate pool)"
            } else {
                ""
            }
        ))
        .strong()
        .size(TYPE_BODY_PX),
    );
    ui.label(
        egui::RichText::new(&res.probability_scope_note)
            .size(TYPE_CAPTION_PX)
            .color(egui::Color32::from_gray(95)),
    );
    let show_moves = state.expansion_result.is_some();
    egui::Grid::new("elucidation_ranked_grid")
        .striped(true)
        .min_col_width(58.0)
        .show(ui, |ui| {
            for hdr in [
                "Rank",
                "SMILES",
                "Formula",
                "RDBE",
                "Posterior %",
                "1H MAE",
                "13C MAE",
                "M / Miss / Spur",
            ] {
                ui.label(egui::RichText::new(hdr).strong().size(TYPE_CAPTION_PX));
            }
            if show_moves {
                ui.label(egui::RichText::new("Move").strong().size(TYPE_CAPTION_PX));
            }
            ui.end_row();
            for cand in &res.ranked_candidates {
                ui.label(egui::RichText::new(cand.rank.to_string()).size(TYPE_CAPTION_PX));
                ui.label(
                    egui::RichText::new(&cand.canonical_smiles)
                        .monospace()
                        .size(TYPE_CAPTION_PX),
                );
                ui.label(egui::RichText::new(&cand.formula).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(format!("{:.1}", cand.rdbe)).size(TYPE_CAPTION_PX));
                ui.label(
                    egui::RichText::new(format!("{:.1}%", cand.posterior_prob * 100.0))
                        .strong()
                        .size(TYPE_CAPTION_PX),
                );
                let h1_mae = cand
                    .h1_mae_ppm
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "-".to_string());
                let c13_mae = cand
                    .c13_mae_ppm
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "-".to_string());
                ui.label(egui::RichText::new(h1_mae).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(c13_mae).size(TYPE_CAPTION_PX));
                ui.label(
                    egui::RichText::new(format!(
                        "{} / {} / {}",
                        cand.matched_peaks, cand.missing_peaks, cand.spurious_peaks
                    ))
                    .size(TYPE_CAPTION_PX),
                );
                if show_moves {
                    let badge = state
                        .expansion_result
                        .as_ref()
                        .and_then(|e| {
                            e.candidates
                                .iter()
                                .find(|gc| gc.canonical_smiles == cand.canonical_smiles)
                        })
                        .map(|gc| match gc.move_kind {
                            IsomerMoveKind::Seed => "Seed",
                            IsomerMoveKind::RingPositionShift => "Ring Shift",
                            IsomerMoveKind::CrossRingSwap => "Cross-Ring",
                            IsomerMoveKind::LinkerReversal => "Linker Rev",
                            IsomerMoveKind::FunctionalGroupSwap => "FG Swap",
                        })
                        .unwrap_or("-");
                    ui.label(egui::RichText::new(badge).size(TYPE_CAPTION_PX));
                }
                ui.end_row();
            }
        });

    if let Some(top) = res.ranked_candidates.first() {
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(format!(
                "Top Candidate Residuals ({})",
                top.canonical_smiles
            ))
            .strong()
            .size(TYPE_BODY_PX),
        );
        for es in &top.experiment_scores {
            ui.label(
                egui::RichText::new(format!(
                    "{}: matched={}, missing={}, spurious={}, MAE={:.3} ppm, RMSD={:.3} ppm, logL={:.2}",
                    es.experiment.as_str(),
                    es.matched_count,
                    es.missing_count,
                    es.spurious_count,
                    es.mae_ppm,
                    es.rmsd_ppm,
                    es.log_likelihood
                ))
                .size(TYPE_CAPTION_PX),
            );
        }
        if !top.evidence_breakdown.is_empty() {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Per-Evidence Breakdown")
                    .strong()
                    .size(TYPE_CAPTION_PX),
            );
            for ev in &top.evidence_breakdown {
                let note = ev
                    .note
                    .as_deref()
                    .map(|n| format!(" ({n})"))
                    .unwrap_or_default();
                ui.label(
                    egui::RichText::new(format!(
                        "  {}: raw={:.3}, w={:.2}, weighted={:.3}, dLL={:+.3}, n={}{note}",
                        ev.evidence_type,
                        ev.raw_cost,
                        ev.weight,
                        ev.weighted_cost,
                        ev.log_likelihood_delta,
                        ev.evaluated_count
                    ))
                    .size(TYPE_CAPTION_PX),
                );
            }
        }
    }

    ui.add_space(8.0);
    ui.label(
        egui::RichText::new(
            "Shannon MI 2D Experiment Suggestions (HSQC / HMBC / COSY / NOESY / ROESY)",
        )
        .strong()
        .size(TYPE_BODY_PX),
    );
    let n_sugg = res.suggestions.len();
    if n_sugg > 0 {
        let best_unacquired_idx = res
            .suggestions
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.already_acquired && s.information_gain_bits > 5e-4)
            .max_by(|(_, a), (_, b)| a.information_gain_bits.total_cmp(&b.information_gain_bits))
            .map(|(idx, _)| idx);
        let dark = ui.visuals().dark_mode;
        let card_bg = ui.visuals().faint_bg_color;
        let text_primary = ui.visuals().text_color();
        let text_muted = ui.visuals().weak_text_color();
        let rec_accent = if dark {
            egui::Color32::from_rgb(45, 212, 191)
        } else {
            egui::Color32::from_rgb(15, 118, 110)
        };
        let unacq_accent = if dark {
            egui::Color32::from_rgb(148, 163, 184)
        } else {
            egui::Color32::from_rgb(51, 65, 85)
        };
        let idle_accent = if dark {
            egui::Color32::from_gray(115)
        } else {
            egui::Color32::from_gray(135)
        };
        let render_card = |ui: &mut egui::Ui,
                           idx: usize,
                           sugg: &nmr_core::chem_analyt::elucidation::ExperimentSuggestion,
                           min_h: f32| {
            let (status, accent) = if sugg.already_acquired {
                ("acquired", idle_accent)
            } else if Some(idx) == best_unacquired_idx {
                ("recommended", rec_accent)
            } else if sugg.information_gain_bits > 5e-4 {
                ("unacquired", unacq_accent)
            } else {
                ("no gain", idle_accent)
            };
            let w = ui.available_width().max(120.0);
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, accent))
                .corner_radius(egui::CornerRadius::same(4))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_size(egui::vec2((w - 18.0).max(96.0), min_h));
                    ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{} ({status})", sugg.experiment.as_str()))
                                .strong()
                                .size(TYPE_BODY_PX)
                                .color(accent),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "MI: {:.3} bits | dissim: {:.2}",
                                sugg.information_gain_bits, sugg.pairwise_dissimilarity
                            ))
                            .size(TYPE_CAPTION_PX)
                            .color(text_primary),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&sugg.rationale)
                                    .size(TYPE_CAPTION_PX)
                                    .color(text_muted),
                            )
                            .wrap(),
                        );
                    });
                });
        };
        let min_card_h = 92.0_f32;
        if ui.available_width() >= 760.0 {
            ui.columns(n_sugg, |cols| {
                for (idx, sugg) in res.suggestions.iter().enumerate() {
                    cols[idx].with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                        render_card(ui, idx, sugg, min_card_h);
                    });
                }
            });
        } else {
            let mut idx = 0usize;
            while idx < n_sugg {
                let row_n = (n_sugg - idx).min(2);
                ui.columns(row_n, |cols| {
                    for (k, col) in cols.iter_mut().enumerate().take(row_n) {
                        let s_idx = idx + k;
                        col.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                            render_card(ui, s_idx, &res.suggestions[s_idx], min_card_h);
                        });
                    }
                });
                ui.add_space(4.0);
                idx += row_n;
            }
        }
    }

    ui.add_space(8.0);
    egui::CollapsingHeader::new(
        egui::RichText::new("EvidenceGraph JSON Preview")
            .strong()
            .size(TYPE_BODY_PX),
    )
    .default_open(true)
    .show(ui, |ui| {
        let mut preview = state.evidence_json.clone();
        ui.add(
            egui::TextEdit::multiline(&mut preview)
                .interactive(false)
                .desired_rows(10)
                .desired_width(f32::INFINITY)
                .font(egui::FontId::monospace(TYPE_CAPTION_PX)),
        );
    });
}

fn render_hetero_tab(
    ui: &mut egui::Ui,
    state: &mut ElucidationPanelState,
    actions: &mut Vec<ElucidationAction>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Presets:").strong().size(TYPE_BODY_PX));
        for &(label, smi) in HETERO_PRESETS {
            if ui
                .button(egui::RichText::new(label).size(TYPE_CAPTION_PX))
                .clicked()
            {
                state.set_hetero_smiles(smi.to_string());
                actions.push(ElucidationAction::LoadedPreset(label.to_string()));
            }
        }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("SMILES:").strong().size(TYPE_BODY_PX));
        ui.add(
            egui::TextEdit::singleline(&mut state.hetero_smiles)
                .desired_width(300.0)
                .font(egui::FontId::monospace(TYPE_CAPTION_PX)),
        );
        if ui
            .button(egui::RichText::new("Predict").size(TYPE_BODY_PX))
            .clicked()
        {
            state.run_hetero_prediction();
            actions.push(ElucidationAction::PredictedHeteronuclei {
                count: state.hetero_predictions.len(),
            });
        }
        if ui
            .button(egui::RichText::new("Pull from 2D Canvas").size(TYPE_BODY_PX))
            .clicked()
        {
            actions.push(ElucidationAction::PullSmilesFromCanvas);
        }
        let prev_solv = state.hetero_solvent.clone();
        egui::ComboBox::from_id_salt("eluc_hetero_solvent")
            .selected_text(&state.hetero_solvent)
            .width(96.0)
            .show_ui(ui, |ui| {
                for s in [
                    "CDCl3",
                    "DMSO-d6",
                    "CD3OD",
                    "D2O",
                    "Acetone-d6",
                    "C6D6",
                    "Other",
                ] {
                    ui.selectable_value(&mut state.hetero_solvent, s.to_string(), s);
                }
            });
        if state.hetero_solvent != prev_solv {
            state.run_hetero_prediction();
        }
    });

    ui.add_space(4.0);
    let total_bytes = embedded_hetero_gnn_total_bytes();
    let header_line = if total_bytes > 0 {
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
        format!(
            "Embedded NMRexp GNN v1 (4-member int8 ensembles) — {total_mb:.2} MB bundled, SHA-256 verified | solvent: {}",
            state.hetero_solvent
        )
    } else {
        format!(
            "Lazy-load NMRexp GNN v1 (4-member int8 ensembles, fetched on demand when F/P/B/Si present) | solvent: {}",
            state.hetero_solvent
        )
    };
    let (is_cal, cal_note) = (
        state.hetero_uncertainty_calibrated,
        state.hetero_calibration_note.as_str(),
    );
    let border_col = if is_cal {
        egui::Color32::from_rgb(15, 118, 110)
    } else {
        egui::Color32::from_rgb(180, 83, 9)
    };
    egui::Frame::NONE
        .fill(egui::Color32::from_rgb(241, 245, 249))
        .stroke(egui::Stroke::new(1.0, border_col))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(header_line)
                    .strong()
                    .size(TYPE_BODY_PX)
                    .color(egui::Color32::from_rgb(15, 23, 42)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "{cal_note} | License: {NMREXP_CANONICAL_LICENSE} | DOI: {NMREXP_SOURCE_DOI} | Fallback: {NMREXP_RULE_SOURCE_TAG}"
                ))
                .size(TYPE_CAPTION_PX)
                .color(egui::Color32::from_gray(70)),
            );
        });
    ui.add_space(6.0);

    if let Some(err) = &state.hetero_error {
        render_amber_banner(
            ui,
            "Heteronuclear prediction error (stale output cleared)",
            err,
        );
        return;
    }

    if state.hetero_predictions.is_empty() {
        ui.label(
            egui::RichText::new("No F, P, B, or Si sites detected in the current SMILES.")
                .size(TYPE_BODY_PX),
        );
        return;
    }

    let unfamiliar_reasons: Vec<String> = state
        .hetero_predictions
        .iter()
        .filter_map(|p| {
            let f = p.familiarity.as_ref()?;
            if !f.is_familiar {
                let atom_s = p
                    .atom_indices
                    .first()
                    .map_or_else(|| "?".to_string(), |i| i.to_string());
                let r = f.reason.as_deref().unwrap_or("unfamiliar environment");
                Some(format!(
                    "{} atom {atom_s}: {r} (σ ×{:.1}, uncalibrated)",
                    p.nucleus.as_str(),
                    f.sigma_multiplier
                ))
            } else {
                None
            }
        })
        .collect();
    if !unfamiliar_reasons.is_empty() {
        render_amber_banner(
            ui,
            "Unfamiliar chemistry warning — uncertainty widened (not calibrated)",
            &unfamiliar_reasons.join("\n"),
        );
        ui.add_space(6.0);
    }

    // Stick plot rendered with egui::Painter.
    ui.label(
        egui::RichText::new("Predicted Heteronuclear Shift Stick Plot (±σ whiskers)")
            .strong()
            .size(TYPE_BODY_PX),
    );
    draw_hetero_stick_plot(ui, &state.hetero_predictions);
    ui.add_space(8.0);

    // J-coupling table.
    ui.label(
        egui::RichText::new("Predicted Shifts & J-Couplings")
            .strong()
            .size(TYPE_BODY_PX),
    );
    egui::Grid::new("hetero_predictions_grid")
        .striped(true)
        .min_col_width(64.0)
        .show(ui, |ui| {
            for hdr in [
                "Nucleus",
                "Shift (ppm)",
                "±σ (ppm)",
                "Environment",
                "Mult.",
                "J-Couplings (Hz)",
                "Status",
                "Reference",
            ] {
                ui.label(egui::RichText::new(hdr).strong().size(TYPE_CAPTION_PX));
            }
            ui.end_row();
            for pred in &state.hetero_predictions {
                let is_unfam = pred.familiarity.as_ref().is_some_and(|f| !f.is_familiar);
                ui.label(
                    egui::RichText::new(pred.nucleus.as_str())
                        .strong()
                        .size(TYPE_CAPTION_PX)
                        .color(nucleus_color(pred.nucleus)),
                );
                ui.label(
                    egui::RichText::new(format!("{:.2}", pred.shift_ppm)).size(TYPE_CAPTION_PX),
                );
                let sigma_txt = if let Some(ref f) = pred.familiarity {
                    if !f.is_familiar && f.sigma_multiplier > 1.0 {
                        format!("±{:.2} (×{:.1})", pred.sigma_ppm, f.sigma_multiplier)
                    } else {
                        format!("±{:.2}", pred.sigma_ppm)
                    }
                } else {
                    format!("±{:.2}", pred.sigma_ppm)
                };
                ui.label(
                    egui::RichText::new(sigma_txt)
                        .size(TYPE_CAPTION_PX)
                        .color(if is_unfam {
                            egui::Color32::from_rgb(180, 83, 9)
                        } else {
                            ui.visuals().text_color()
                        }),
                );
                ui.label(egui::RichText::new(&pred.environment_label).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(&pred.multiplicity).size(TYPE_CAPTION_PX));
                let j_text = if pred.couplings.is_empty() {
                    "-".to_string()
                } else {
                    pred.couplings
                        .iter()
                        .map(|c| format!("{} {:.1} Hz", c.label, c.j_hz))
                        .collect::<Vec<_>>()
                        .join("; ")
                };
                ui.label(egui::RichText::new(j_text).size(TYPE_CAPTION_PX));
                match pred.familiarity.as_ref() {
                    Some(f) if !f.is_familiar => {
                        let reason = f.reason.as_deref().unwrap_or("unfamiliar environment");
                        let resp = ui.label(
                            egui::RichText::new(format!(
                                "Unfamiliar (×{:.1} σ)",
                                f.sigma_multiplier
                            ))
                            .strong()
                            .size(TYPE_CAPTION_PX)
                            .color(egui::Color32::from_rgb(180, 83, 9)),
                        );
                        resp.on_hover_text(reason);
                    }
                    Some(f) if f.insufficient_data => {
                        ui.label(
                            egui::RichText::new("Low dev data (uncal.)")
                                .size(TYPE_CAPTION_PX)
                                .color(egui::Color32::from_rgb(180, 83, 9)),
                        );
                    }
                    Some(_) => {
                        ui.label(
                            egui::RichText::new("Familiar")
                                .size(TYPE_CAPTION_PX)
                                .color(egui::Color32::from_rgb(15, 118, 110)),
                        );
                    }
                    None => {
                        if pred.source == NMREXP_GNN_SOURCE_TAG
                            && matches!(
                                pred.nucleus,
                                HeteroNucleus::F19 | HeteroNucleus::P31 | HeteroNucleus::Si29
                            )
                        {
                            ui.label(
                                egui::RichText::new("Check unavailable")
                                    .size(TYPE_CAPTION_PX)
                                    .color(egui::Color32::from_rgb(180, 83, 9)),
                            );
                        } else {
                            ui.label(egui::RichText::new("-").size(TYPE_CAPTION_PX));
                        }
                    }
                }
                ui.label(egui::RichText::new(&pred.reference).size(TYPE_CAPTION_PX));
                ui.end_row();
            }
        });
}

fn nucleus_color(nuc: HeteroNucleus) -> egui::Color32 {
    match nuc {
        HeteroNucleus::F19 => egui::Color32::from_rgb(15, 118, 110),
        HeteroNucleus::P31 => egui::Color32::from_rgb(180, 83, 9),
        HeteroNucleus::B11 => egui::Color32::from_rgb(190, 24, 93),
        HeteroNucleus::Si29 => egui::Color32::from_rgb(29, 78, 216),
    }
}

fn draw_hetero_stick_plot(ui: &mut egui::Ui, preds: &[HeteroShiftPrediction]) {
    let desired = egui::vec2(ui.available_width().max(320.0), 150.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(
        rect,
        egui::CornerRadius::same(4),
        egui::Color32::from_rgb(252, 252, 253),
    );
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(4),
        egui::Stroke::new(1.0, egui::Color32::from_gray(205)),
        egui::StrokeKind::Inside,
    );

    let pad_l = 44.0_f32;
    let pad_r = 24.0_f32;
    let pad_t = 20.0_f32;
    let pad_b = 30.0_f32;
    let plot_l = rect.left() + pad_l;
    let plot_r = (rect.right() - pad_r).max(plot_l + 40.0);
    let base_y = rect.bottom() - pad_b;
    let top_y = rect.top() + pad_t;

    let min_x = preds
        .iter()
        .map(|p| p.shift_ppm - p.sigma_ppm.max(2.0) * 1.5)
        .fold(f64::INFINITY, f64::min);
    let max_x = preds
        .iter()
        .map(|p| p.shift_ppm + p.sigma_ppm.max(2.0) * 1.5)
        .fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if (max_x - min_x).abs() < 1e-6 {
        (min_x - 10.0, max_x + 10.0)
    } else {
        (min_x, max_x)
    };
    let to_x = |ppm: f64| -> f32 {
        // NMR convention: higher ppm on left, lower ppm on right.
        let t = ((hi - ppm) / (hi - lo)).clamp(0.0, 1.0) as f32;
        plot_l + t * (plot_r - plot_l)
    };

    painter.line_segment(
        [egui::pos2(plot_l, base_y), egui::pos2(plot_r, base_y)],
        egui::Stroke::new(1.2, egui::Color32::from_gray(100)),
    );
    for k in 0..=4 {
        let ppm = lo + (hi - lo) * (k as f64 / 4.0);
        let x = to_x(ppm);
        painter.line_segment(
            [egui::pos2(x, base_y), egui::pos2(x, base_y + 4.0)],
            egui::Stroke::new(1.0, egui::Color32::from_gray(110)),
        );
        let tick_lbl = if (hi - lo).abs() < 20.0 {
            format!("{ppm:.1}")
        } else {
            format!("{ppm:.0}")
        };
        painter.text(
            egui::pos2(x, base_y + 6.0),
            egui::Align2::CENTER_TOP,
            tick_lbl,
            egui::FontId::proportional(TYPE_CAPTION_PX),
            egui::Color32::from_gray(75),
        );
    }
    painter.text(
        egui::pos2(rect.left() + 8.0, top_y - 14.0),
        egui::Align2::LEFT_TOP,
        "ppm (inverted NMR axis)",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        egui::Color32::from_gray(85),
    );

    let peak_top = top_y + 18.0;
    for p in preds {
        let col = nucleus_color(p.nucleus);
        let x = to_x(p.shift_ppm);
        let x_lo = to_x(p.shift_ppm - p.sigma_ppm);
        let x_hi = to_x(p.shift_ppm + p.sigma_ppm);
        painter.line_segment(
            [egui::pos2(x, base_y), egui::pos2(x, peak_top)],
            egui::Stroke::new(2.2, col),
        );
        painter.line_segment(
            [
                egui::pos2(x_lo, peak_top + 10.0),
                egui::pos2(x_hi, peak_top + 10.0),
            ],
            egui::Stroke::new(1.4, col),
        );
        painter.text(
            egui::pos2(x, peak_top - 2.0),
            egui::Align2::CENTER_BOTTOM,
            format!("{} {:.1}", p.nucleus.as_str(), p.shift_ppm),
            egui::FontId::proportional(TYPE_CAPTION_PX),
            col,
        );
    }
}

fn render_dp4_tab(
    ui: &mut egui::Ui,
    state: &mut ElucidationPanelState,
    actions: &mut Vec<ElucidationAction>,
) {
    ui.label(
        egui::RichText::new(
            "Synthetic Demo: cis- vs trans-4-methylcyclohexanol (chair conformer ensembles at 298.15 K)",
        )
        .strong()
        .size(TYPE_BODY_PX),
    );
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Experimental target:").size(TYPE_BODY_PX));
        if ui
            .selectable_label(
                state.dp4_target == StereoisomerDemoTarget::Trans4MeCyclohexanol,
                egui::RichText::new("trans-like shifts").size(TYPE_CAPTION_PX),
            )
            .clicked()
        {
            state.dp4_target = StereoisomerDemoTarget::Trans4MeCyclohexanol;
            state.recompute_dp4_demo();
            if let Some(snap) = &state.dp4_snapshot {
                let winner = if snap.dp4_plus_result.best_candidate_index == 0 {
                    "cis-4-methylcyclohexanol"
                } else {
                    "trans-4-methylcyclohexanol"
                };
                actions.push(ElucidationAction::RecomputedDp4 {
                    winner: winner.to_string(),
                });
            }
        }
        if ui
            .selectable_label(
                state.dp4_target == StereoisomerDemoTarget::Cis4MeCyclohexanol,
                egui::RichText::new("cis-like shifts").size(TYPE_CAPTION_PX),
            )
            .clicked()
        {
            state.dp4_target = StereoisomerDemoTarget::Cis4MeCyclohexanol;
            state.recompute_dp4_demo();
            if let Some(snap) = &state.dp4_snapshot {
                let winner = if snap.dp4_plus_result.best_candidate_index == 0 {
                    "cis-4-methylcyclohexanol"
                } else {
                    "trans-4-methylcyclohexanol"
                };
                actions.push(ElucidationAction::RecomputedDp4 {
                    winner: winner.to_string(),
                });
            }
        }
        ui.separator();
        ui.label(egui::RichText::new("T (K):").size(TYPE_BODY_PX));
        if ui
            .add(
                egui::DragValue::new(&mut state.dp4_temp_k)
                    .range(100.0..=500.0)
                    .speed(1.0)
                    .suffix(" K"),
            )
            .changed()
        {
            state.recompute_dp4_demo();
        }
    });
    ui.add_space(6.0);

    if let Some(err) = &state.dp4_error {
        render_amber_banner(ui, "DP4 / Conformer error", err);
        return;
    }
    let Some(snap) = &state.dp4_snapshot else {
        return;
    };

    // DP4 vs DP4+ Posterior table.
    ui.label(
        egui::RichText::new("DP4 vs DP4+ Posterior Comparison")
            .strong()
            .size(TYPE_BODY_PX),
    );
    egui::Grid::new("dp4_comparison_grid")
        .striped(true)
        .min_col_width(88.0)
        .show(ui, |ui| {
            for hdr in [
                "Stereoisomer",
                "DP4 Posterior",
                "DP4+ Posterior",
                "1H Scaled RMSE",
                "13C Scaled RMSE",
            ] {
                ui.label(egui::RichText::new(hdr).strong().size(TYPE_CAPTION_PX));
            }
            ui.end_row();
            for (idx, diag) in snap
                .dp4_plus_result
                .candidate_diagnostics
                .iter()
                .enumerate()
            {
                let p4 = snap
                    .dp4_result
                    .probabilities
                    .get(idx)
                    .copied()
                    .unwrap_or(0.0);
                let p4p = snap
                    .dp4_plus_result
                    .probabilities
                    .get(idx)
                    .copied()
                    .unwrap_or(0.0);
                let h1_rmse = diag
                    .h1_stats
                    .as_ref()
                    .map(|s| format!("{:.3} ppm", s.scaled_rmse_ppm))
                    .unwrap_or_else(|| "-".to_string());
                let c13_rmse = diag
                    .c13_stats
                    .as_ref()
                    .map(|s| format!("{:.2} ppm", s.scaled_rmse_ppm))
                    .unwrap_or_else(|| "-".to_string());
                let is_best = idx == snap.dp4_plus_result.best_candidate_index;
                let name_rt = egui::RichText::new(&diag.id).size(TYPE_CAPTION_PX);
                ui.label(if is_best { name_rt.strong() } else { name_rt });
                ui.label(egui::RichText::new(format!("{:.2}%", p4 * 100.0)).size(TYPE_CAPTION_PX));
                ui.label(
                    egui::RichText::new(format!("{:.2}%", p4p * 100.0))
                        .strong()
                        .size(TYPE_CAPTION_PX),
                );
                ui.label(egui::RichText::new(h1_rmse).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(c13_rmse).size(TYPE_CAPTION_PX));
                ui.end_row();
            }
        });
    ui.add_space(8.0);

    // Boltzmann weights table.
    ui.label(
        egui::RichText::new(format!(
            "Boltzmann Conformer Weights at {:.2} K",
            state.dp4_temp_k
        ))
        .strong()
        .size(TYPE_BODY_PX),
    );
    egui::Grid::new("dp4_boltzmann_grid")
        .striped(true)
        .min_col_width(90.0)
        .show(ui, |ui| {
            for hdr in ["Isomer", "Conformer", "Rel. E (kcal/mol)", "Weight (%)"] {
                ui.label(egui::RichText::new(hdr).strong().size(TYPE_CAPTION_PX));
            }
            ui.end_row();
            for ((cid, e), w) in snap.cis_energies_kcal.iter().zip(snap.cis_weights.iter()) {
                ui.label(egui::RichText::new("cis").size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(cid).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(format!("{e:.2}")).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(format!("{:.2}%", w * 100.0)).size(TYPE_CAPTION_PX));
                ui.end_row();
            }
            for ((cid, e), w) in snap
                .trans_energies_kcal
                .iter()
                .zip(snap.trans_weights.iter())
            {
                ui.label(egui::RichText::new("trans").size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(cid).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(format!("{e:.2}")).size(TYPE_CAPTION_PX));
                ui.label(egui::RichText::new(format!("{:.2}%", w * 100.0)).size(TYPE_CAPTION_PX));
                ui.end_row();
            }
        });
    ui.add_space(8.0);

    // NOE <r^-6> contacts table.
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("NOE <r^-6> Through-Space Contacts:")
                .strong()
                .size(TYPE_BODY_PX),
        );
        ui.selectable_value(
            &mut state.dp4_inspect_cis,
            false,
            egui::RichText::new("trans isomer").size(TYPE_CAPTION_PX),
        );
        ui.selectable_value(
            &mut state.dp4_inspect_cis,
            true,
            egui::RichText::new("cis isomer").size(TYPE_CAPTION_PX),
        );
    });
    let contacts = if state.dp4_inspect_cis {
        &snap.cis_noe_contacts
    } else {
        &snap.trans_noe_contacts
    };
    egui::Grid::new("dp4_noe_grid")
        .striped(true)
        .min_col_width(72.0)
        .show(ui, |ui| {
            for hdr in [
                "Proton Pair",
                "r_eff (A)",
                "<r> (A)",
                "<r^-6> (A^-6)",
                "Strength",
            ] {
                ui.label(egui::RichText::new(hdr).strong().size(TYPE_CAPTION_PX));
            }
            ui.end_row();
            for c in contacts.iter().take(12) {
                let strength_label = match c.strength {
                    NoeStrength::Strong => "Strong",
                    NoeStrength::Medium => "Medium",
                    NoeStrength::Weak => "Weak",
                    NoeStrength::VeryWeak => "VeryWeak",
                };
                ui.label(
                    egui::RichText::new(format!("H{} - H{}", c.atom_i, c.atom_j))
                        .size(TYPE_CAPTION_PX),
                );
                ui.label(
                    egui::RichText::new(format!("{:.2}", c.r_eff_angstrom)).size(TYPE_CAPTION_PX),
                );
                ui.label(
                    egui::RichText::new(format!("{:.2}", c.linear_mean_distance_angstrom))
                        .size(TYPE_CAPTION_PX),
                );
                ui.label(
                    egui::RichText::new(format!("{:.3e}", c.mean_inv_r6)).size(TYPE_CAPTION_PX),
                );
                ui.label(egui::RichText::new(strength_label).size(TYPE_CAPTION_PX));
                ui.end_row();
            }
        });
}

fn parse_optional_ppm_list(raw: &str, label: &str) -> Result<Option<Vec<f64>>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut vals = Vec::new();
    for tok in trimmed
        .split([',', ';', ' ', '\t', '\r', '\n'])
        .filter(|t| !t.is_empty())
    {
        let v = tok
            .parse::<f64>()
            .map_err(|e| format!("Invalid {label} shift '{tok}': {e}"))?;
        if !v.is_finite() {
            return Err(format!("Non-finite {label} shift '{tok}'."));
        }
        vals.push(v);
    }
    if vals.is_empty() {
        Ok(None)
    } else {
        Ok(Some(vals))
    }
}

/// Backward-compatible `1H` peak input parser:
/// - Plain comma/space-separated shift list (single- or multi-line, no letters) -> bare `h1_ppm`
/// - Rich entries (`"ppm [integral] [mult] [J1,J2]"`) -> `h1_peaks`
#[allow(clippy::type_complexity)]
fn parse_h1_input(raw: &str) -> Result<(Option<Vec<f64>>, Option<Vec<ObservedH1Peak>>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((None, None));
    }
    let lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let has_alpha = trimmed.chars().any(|c| c.is_ascii_alphabetic());
    let looks_like_plain_shift_list = !has_alpha
        && (trimmed.contains(',')
            || trimmed.contains(';')
            || lines.len() == 1
            || lines.iter().all(|l| l.split_whitespace().count() == 1)
            || lines.iter().any(|l| l.split_whitespace().count() >= 3));
    if looks_like_plain_shift_list {
        return Ok((parse_optional_ppm_list(trimmed, "1H")?, None));
    }
    let mut peaks = Vec::with_capacity(lines.len());
    for (li, line) in lines.iter().enumerate() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let shift_ppm = toks[0]
            .trim_end_matches(',')
            .parse::<f64>()
            .map_err(|e| format!("Invalid 1H shift on line {}: '{line}': {e}", li + 1))?;
        if !shift_ppm.is_finite() {
            return Err(format!("Non-finite 1H shift on line {}.", li + 1));
        }
        let mut integral = None;
        let mut multiplicity = None;
        let mut j_hz = None;
        let mut pos = 1usize;
        if pos < toks.len() {
            if let Ok(iv) = toks[pos].trim_end_matches(',').parse::<f64>() {
                if !iv.is_finite() || iv <= 0.0 {
                    return Err(format!(
                        "Invalid 1H integral '{iv}' on line {} (must be > 0).",
                        li + 1
                    ));
                }
                integral = Some(iv);
                pos += 1;
            }
        }
        if pos < toks.len() {
            let tok_clean = toks[pos].trim_end_matches(',');
            let tok_lower = tok_clean.to_ascii_lowercase();
            let is_mult_prefix = matches!(
                tok_lower.as_str(),
                "br" | "br." | "broad" | "app" | "app." | "ap" | "ap."
            );
            let is_alpha_dot_tok = |s: &str| {
                let c = s.trim_end_matches(',');
                c.chars().any(|ch| ch.is_ascii_alphabetic())
                    && c.chars().all(|ch| ch.is_ascii_alphabetic() || ch == '.')
            };
            let candidate =
                if is_mult_prefix && pos + 1 < toks.len() && is_alpha_dot_tok(toks[pos + 1]) {
                    let next_clean = toks[pos + 1].trim_end_matches(',');
                    pos += 2;
                    format!("{tok_clean} {next_clean}")
                } else if is_alpha_dot_tok(tok_clean) {
                    pos += 1;
                    tok_clean.to_string()
                } else {
                    String::new()
                };
            if !candidate.is_empty() {
                parse_h1_multiplicity(&candidate).map_err(|e| format!("Line {}: {e}", li + 1))?;
                multiplicity = Some(candidate);
            }
        }
        if pos < toks.len() {
            let j_str = toks[pos..].join(",");
            let mut js = Vec::new();
            for jt in j_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let jv = jt
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid 1H J coupling '{jt}' on line {}: {e}", li + 1))?;
                if !jv.is_finite() || jv < 0.0 {
                    return Err(format!(
                        "Invalid 1H J coupling '{jv}' on line {} (must be >= 0).",
                        li + 1
                    ));
                }
                js.push(jv);
            }
            if !js.is_empty() {
                j_hz = Some(js);
            }
        }
        peaks.push(ObservedH1Peak {
            shift_ppm,
            integral,
            multiplicity,
            j_hz,
        });
    }
    Ok((None, (!peaks.is_empty()).then_some(peaks)))
}

/// Backward-compatible `13C` peak input parser:
/// - Plain comma/space-separated shift list (single- or multi-line, no letters) -> bare `c13_ppm`
/// - Multiline rich entries (`"ppm [C|CH|CH2|CH3]"`) -> `c13_peaks`
#[allow(clippy::type_complexity)]
fn parse_c13_input(raw: &str) -> Result<(Option<Vec<f64>>, Option<Vec<ObservedC13Peak>>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((None, None));
    }
    let lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let has_alpha = trimmed.chars().any(|c| c.is_ascii_alphabetic());
    if !has_alpha {
        return Ok((parse_optional_ppm_list(trimmed, "13C")?, None));
    }
    let mut peaks = Vec::with_capacity(lines.len());
    for (li, line) in lines.iter().enumerate() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let shift_ppm = toks[0]
            .trim_end_matches(',')
            .parse::<f64>()
            .map_err(|e| format!("Invalid 13C shift on line {}: '{line}': {e}", li + 1))?;
        if !shift_ppm.is_finite() {
            return Err(format!("Non-finite 13C shift on line {}.", li + 1));
        }
        let carbon_type = if toks.len() >= 2 {
            if toks.len() > 2 {
                return Err(format!(
                    "Too many tokens on 13C line {}: expected 'ppm [C|CH|CH2|CH3]'.",
                    li + 1
                ));
            }
            Some(CarbonType::parse(toks[1]).map_err(|e| format!("Line {}: {e}", li + 1))?)
        } else {
            None
        };
        peaks.push(ObservedC13Peak {
            shift_ppm,
            carbon_type,
        });
    }
    Ok((None, (!peaks.is_empty()).then_some(peaks)))
}

/// Construct synthetic 3D chair conformer ensembles for *cis*- and *trans*-4-methylcyclohexanol.
/// Atoms: `0..6` ring carbons `C1..C6`, `6` hydroxyl `O`, `7` methyl `C`, `8` `H1`, `9` `H4`,
/// `10` `H2_ax`, `11` `H6_ax`, `12` `H3_ax`, `13` `H5_ax` (key stereodiagnostic protons).
fn build_4_methylcyclohexanol_ensembles() -> (ConformerEnsemble, ConformerEnsemble) {
    let make_chair = |id: &str, energy: f64, oh_eq: bool, me_eq: bool| -> Conformer3D {
        // Idealized chair ring in Angstroms (alternating z = +/- 0.25 A).
        let r = 1.48_f64;
        let z_off = 0.25_f64;
        let mut atoms = Vec::with_capacity(14);
        let mut bonds = Vec::with_capacity(14);
        for k in 0..6usize {
            let ang = (k as f64) * std::f64::consts::FRAC_PI_3;
            let z = if k.is_multiple_of(2) { z_off } else { -z_off };
            atoms.push(Atom3D::new("C", [r * ang.cos(), r * ang.sin(), z], k));
            bonds.push(Bond3D::new(k, (k + 1) % 6, 1));
        }
        // Substituent helper: axial points along +/-z, equatorial points radially outward.
        let subst_pos = |ring_idx: usize, axial: bool, dist: f64| -> [f64; 3] {
            let ang = (ring_idx as f64) * std::f64::consts::FRAC_PI_3;
            let sign = if ring_idx.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            if axial {
                [r * ang.cos(), r * ang.sin(), sign * (z_off + dist)]
            } else {
                [
                    (r + dist * 0.94) * ang.cos(),
                    (r + dist * 0.94) * ang.sin(),
                    sign * (z_off - dist * 0.33),
                ]
            }
        };
        let o_pos = subst_pos(0, !oh_eq, 1.43);
        let me_pos = subst_pos(3, !me_eq, 1.53);
        let h1_pos = subst_pos(0, oh_eq, 1.09);
        let h4_pos = subst_pos(3, me_eq, 1.09);
        let h2_ax_pos = subst_pos(1, true, 1.09);
        let h6_ax_pos = subst_pos(5, true, 1.09);
        let h3_ax_pos = subst_pos(2, true, 1.09);
        let h5_ax_pos = subst_pos(4, true, 1.09);

        atoms.push(Atom3D::new("O", o_pos, 6));
        atoms.push(Atom3D::new("C", me_pos, 7));
        atoms.push(Atom3D::new("H", h1_pos, 8));
        atoms.push(Atom3D::new("H", h4_pos, 9));
        atoms.push(Atom3D::new("H", h2_ax_pos, 10));
        atoms.push(Atom3D::new("H", h6_ax_pos, 11));
        atoms.push(Atom3D::new("H", h3_ax_pos, 12));
        atoms.push(Atom3D::new("H", h5_ax_pos, 13));

        bonds.push(Bond3D::new(0, 6, 1));
        bonds.push(Bond3D::new(3, 7, 1));
        bonds.push(Bond3D::new(0, 8, 1));
        bonds.push(Bond3D::new(3, 9, 1));
        bonds.push(Bond3D::new(1, 10, 1));
        bonds.push(Bond3D::new(5, 11, 1));
        bonds.push(Bond3D::new(2, 12, 1));
        bonds.push(Bond3D::new(4, 13, 1));

        Conformer3D {
            id: id.to_string(),
            energy_kcal_mol: energy,
            atoms,
            bonds,
            aromatic_rings: Vec::new(),
            anisotropic_groups: Vec::new(),
        }
    };

    // cis: one axial, one equatorial (OH axial + Me equatorial favored by ~0.9 kcal/mol).
    let cis = ConformerEnsemble::new(vec![
        make_chair("cis_axOH_eqMe", 0.0, false, true),
        make_chair("cis_eqOH_axMe", 0.90, true, false),
    ]);
    // trans: diequatorial favored over diaxial by ~2.6 kcal/mol.
    let trans = ConformerEnsemble::new(vec![
        make_chair("trans_eqOH_eqMe", 0.0, true, true),
        make_chair("trans_axOH_axMe", 2.60, false, false),
    ]);
    (cis, trans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::chem_analyt::familiarity::SignalFamiliarity;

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
    fn hetero_table_surfaces_unfamiliar_warning_and_never_claims_calibrated() {
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Heteronuclei;
        state.set_hetero_smiles("CF".to_string());
        // Force an unfamiliar site flag explicitly so test works both with and without embedded-models.
        assert!(!state.hetero_predictions.is_empty());
        state.hetero_uncertainty_calibrated = false;
        state.hetero_calibration_note =
            "unfamiliar chemistry warning (uncertainty widened, not calibrated): 19F atom 1: unseen C-F environment"
                .to_string();
        state.hetero_predictions[0].familiarity = Some(SignalFamiliarity {
            is_familiar: false,
            score: 0.0,
            support_r1: 0,
            support_r2: 0,
            sigma_multiplier: 3.0,
            reason: Some("unseen C-F environment".to_string()),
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
                    let _ = render_elucidation_panel(ui, &mut state);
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
            texts.contains("Unfamiliar (×3.0 σ)"),
            "missing Status column unfamiliar badge: {texts}"
        );
        assert!(
            texts.contains("unseen C-F environment"),
            "missing plain-English reason: {texts}"
        );
        assert!(
            !texts.contains("Student-t5 calibrated") && texts.contains("not calibrated"),
            "unfamiliar chemistry must never display calibrated label: {texts}"
        );
    }

    #[test]
    fn hetero_table_renders_check_unavailable_when_familiarity_missing_for_p31() {
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Heteronuclei;
        state.set_hetero_smiles("COP(=O)(OC)OC".to_string());
        assert!(!state.hetero_predictions.is_empty());
        state.hetero_predictions[0].source = NMREXP_GNN_SOURCE_TAG.to_string();
        state.hetero_predictions[0].familiarity = None;
        let mol = AnalytMol::from_smiles("COP(=O)(OC)OC").expect("parse trimethyl phosphate");
        let (is_cal, note) =
            assess_hetero_calibration_with_warning(&mol, &state.hetero_predictions, true);
        assert!(!is_cal);
        assert!(
            note.contains("familiarity check unavailable"),
            "unexpected calibration note: {note}"
        );
        state.hetero_uncertainty_calibrated = is_cal;
        state.hetero_calibration_note = note;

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
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(
            texts.contains("Check unavailable"),
            "missing 'Check unavailable' status badge: {texts}"
        );
        assert!(
            texts.contains("familiarity check unavailable"),
            "missing 'familiarity check unavailable' banner: {texts}"
        );
        assert!(
            !texts.contains("Student-t5 calibrated"),
            "missing familiarity table must never display calibrated label: {texts}"
        );
    }

    #[test]
    fn phase38_s2_rich_1h_and_c13_peak_parsers_and_breakdown_render() {
        // Legacy comma-separated single-line inputs stay bare h1_ppm / c13_ppm.
        let (h1_p, h1_r) = parse_h1_input("1.25, 3.65, 2.60").unwrap();
        assert!(h1_p.is_some() && h1_r.is_none());
        let (c13_p, c13_r) = parse_c13_input("18.4, 58.3").unwrap();
        assert!(c13_p.is_some() && c13_r.is_none());

        // Rich multiline inputs populate h1_peaks / c13_peaks and render breakdown.
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Loop;
        state.candidates_text = "CCOC(=O)C\nCCC(=O)OC".to_string();
        state.h1_shifts_text = "4.12 2 q 7.0\n2.04 3 s\n1.26 3 t 7.0".to_string();
        state.c13_shifts_text = "171.1 C\n60.4 CH2\n21.0 CH3\n14.2 CH3".to_string();
        state.run_loop();
        assert!(state.loop_error.is_none(), "{:?}", state.loop_error);
        let res = state.session_result.as_ref().unwrap();
        assert_eq!(res.ranked_candidates[0].canonical_smiles, "CCOC(C)=O");
        assert!(res.ranked_candidates[0]
            .evidence_breakdown
            .iter()
            .any(|e| e.evidence_type == "carbon_type"));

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
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(texts.contains("Per-Evidence Breakdown"), "{texts}");
        assert!(texts.contains("h1_integration"), "{texts}");
        assert!(texts.contains("carbon_type"), "{texts}");

        // Validation errors clear cleanly
        assert!(parse_h1_input("4.12 -1 q 7.0").is_err());
        assert!(parse_c13_input("171.1 CH4").is_err());
        assert!(
            texts.contains("relative to the supplied candidate pool"),
            "{texts}"
        );
        assert!(texts.contains("verdict:"), "{texts}");

        // Phase 38 §3: mismatched pool renders amber Scaffold restart banner
        state.candidates_text = "CCCC\nCC(C)C".to_string();
        state.h1_shifts_text = "7.85, 7.62, 7.48, 7.41, 10.02".to_string();
        state.c13_shifts_text = "192.4, 136.2, 134.5, 129.8, 129.1".to_string();
        state.run_loop();
        assert!(state.session_result.as_ref().unwrap().none_of_these_fit);
        let mut out_nof = egui::FullOutput::default();
        for _ in 0..2 {
            out_nof = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out_nof.textures_delta.clear();
        }
        let nof_texts = collect_rendered_text(&out_nof.shapes).join("\n");
        assert!(
            nof_texts.contains("None of these fit — Scaffold restart recommended"),
            "{nof_texts}"
        );
    }

    #[test]
    fn phase38_r2_a1_a2_a6_gui_expansion_and_parsers() {
        // A6: multi-line comma-separated plain shift lists stay bare h1_ppm / c13_ppm.
        let (h1_p, h1_r) = parse_h1_input("7.26, 7.17\n1.25").unwrap();
        assert_eq!(h1_p.unwrap(), vec![7.26, 7.17, 1.25]);
        assert!(h1_r.is_none());

        let (h1_p2, h1_r2) = parse_h1_input("7.26, 7.17, 4.10\n1.25").unwrap();
        assert_eq!(h1_p2.unwrap(), vec![7.26, 7.17, 4.10, 1.25]);
        assert!(h1_r2.is_none());

        let (c13_p, c13_r) = parse_c13_input("171.1, 60.4\n21.0, 14.2").unwrap();
        assert_eq!(c13_p.unwrap(), vec![171.1, 60.4, 21.0, 14.2]);
        assert!(c13_r.is_none());

        // A6: br. s, br.s, and app t multiplicity labels accepted.
        let (_, r_brs1) = parse_h1_input("4.12 br. s").unwrap();
        assert_eq!(r_brs1.unwrap()[0].multiplicity.as_deref(), Some("br. s"));
        let (_, r_brs2) = parse_h1_input("4.12 br.s").unwrap();
        assert_eq!(r_brs2.unwrap()[0].multiplicity.as_deref(), Some("br.s"));
        let (_, r_appt) = parse_h1_input("4.12 2 app t 7.0").unwrap();
        let p = &r_appt.unwrap()[0];
        assert_eq!(p.integral, Some(2.0));
        assert_eq!(p.multiplicity.as_deref(), Some("app t"));
        assert_eq!(p.j_hz.as_deref(), Some(&[7.0][..]));

        // A1: invalid seed rejected and surfaced during expand_isomers=true.
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Loop;
        state.expand_isomers = true;
        state.expand_max_candidates = 8;
        state.candidates_text = "Cc1ccc(O)cc1\nNOT_VALID!!!".to_string();
        state.h1_shifts_text = "7.01, 6.72, 2.26".to_string();
        state.c13_shifts_text = "153.4, 130.1, 130.0, 115.2, 20.5".to_string();
        state.run_loop();
        assert!(state.loop_error.is_none(), "{:?}", state.loop_error);
        let res = state.session_result.as_ref().unwrap();
        assert_eq!(res.rejected_candidates.len(), 1);
        assert_eq!(
            state.expansion_result.as_ref().unwrap().rejected_seed_count,
            1
        );

        // A2: 5 valid seeds with expand_max_candidates=4 keeps all 5 and renders truncation banner.
        state.expand_max_candidates = 4;
        state.candidates_text =
            "CCC(=O)OC\nCCCC(=O)O\nCC(C)C(=O)O\nC1COCCO1\nCCOC(=O)C".to_string();
        state.h1_shifts_text = "4.12, 2.04, 1.26".to_string();
        state.c13_shifts_text = "171.1, 60.4, 21.0, 14.2".to_string();
        state.run_loop();
        assert!(state.loop_error.is_none(), "{:?}", state.loop_error);
        assert!(state.expansion_result.as_ref().unwrap().truncated);
        assert_eq!(
            state
                .session_result
                .as_ref()
                .unwrap()
                .ranked_candidates
                .len(),
            5
        );
        assert_eq!(
            state.session_result.as_ref().unwrap().ranked_candidates[0].canonical_smiles,
            "CCOC(C)=O"
        );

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
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(texts.contains("Regioisomer expansion truncated"), "{texts}");
    }

    #[test]
    fn x1_tab1_staleness_tracks_all_ranking_inputs() {
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Loop;
        state.run_loop();
        assert!(
            !state.is_loop_ranking_stale(),
            "fresh ranking must not be stale"
        );

        // 1. Observed 1H shifts changed -> stale banner appears.
        state.h1_shifts_text.push_str(", 7.1");
        assert!(
            state.is_loop_ranking_stale(),
            "editing 1H shifts must mark stale"
        );
        state.run_loop();
        assert!(
            !state.is_loop_ranking_stale(),
            "re-run must clear stale banner"
        );

        // 2. Observed 13C shifts changed -> stale banner appears.
        state.c13_shifts_text.push_str(", 130.2");
        assert!(
            state.is_loop_ranking_stale(),
            "editing 13C shifts must mark stale"
        );
        state.run_loop();
        assert!(
            !state.is_loop_ranking_stale(),
            "re-run must clear stale banner"
        );

        // 3. Expand Regioisomers toggled -> stale banner appears.
        state.expand_isomers = !state.expand_isomers;
        assert!(
            state.is_loop_ranking_stale(),
            "toggling expand_isomers must mark stale"
        );
        state.run_loop();
        assert!(
            !state.is_loop_ranking_stale(),
            "re-run must clear stale banner"
        );

        // 4. Max regioisomers changed -> stale banner appears.
        state.expand_max_candidates = 16;
        assert!(
            state.is_loop_ranking_stale(),
            "changing expand_max_candidates must mark stale"
        );

        // Verify the rendered banner text explicitly mentions inputs changed.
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
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out.textures_delta.clear();
        }
        let texts = collect_rendered_text(&out.shapes).join("\n");
        assert!(texts.contains("Ranking Out of Date"), "{texts}");
        assert!(
            texts.contains("Inputs changed since this ranking was computed"),
            "{texts}"
        );

        // 5. Candidates changed -> stale banner appears.
        state.run_loop();
        assert!(!state.is_loop_ranking_stale());
        state.candidates_text.push_str("\nCC(=O)C");
        assert!(
            state.is_loop_ranking_stale(),
            "editing candidates must mark stale"
        );
    }

    #[test]
    fn y1_mid_run_edit_marks_finished_and_cancelled_results_stale() {
        // Case A: frame-sliced run finishes after mid-run edit to 1H shifts -> must be stale.
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Loop;
        state.candidates_text = "CCO\nCOC\nCCC".to_string();
        state.start_loop_session().unwrap();
        let mut sess = state.loop_session.take().unwrap();
        assert!(!sess.step(1).unwrap());
        // Mutate observed 1H shifts mid-run.
        state.h1_shifts_text.push_str(", 9.8");
        while !sess.step(1).unwrap() {}
        let res = sess.finish().unwrap();
        let launch_snap = state.loop_launch_snapshot.take();
        state.apply_loop_result(None, res, launch_snap);
        assert!(
            state.is_loop_ranking_stale(),
            "Y1: completed frame-sliced run must be flagged stale after mid-run edit"
        );

        // Case B: frame-sliced run cancelled after mid-run edit -> partial result must be stale.
        state.start_loop_session().unwrap();
        let mut sess2 = state.loop_session.take().unwrap();
        assert!(!sess2.step(1).unwrap());
        state.c13_shifts_text.push_str(", 200.5");
        let partial = sess2.finalize_snapshot().unwrap();
        let launch_snap2 = state.loop_launch_snapshot.take();
        state.apply_loop_result(None, partial, launch_snap2);
        assert!(
            state.is_loop_ranking_stale(),
            "Y1: cancelled partial result must be flagged stale after mid-run edit"
        );
    }

    #[test]
    fn z2_preset_clears_inflight_session_and_z3_none_snapshot_is_stale() {
        // Z2: loading a preset mid-run cancels the orphaned session so it cannot overwrite later.
        let mut state = ElucidationPanelState::new();
        state.active_tab = ElucidationTab::Loop;
        state.candidates_text = "CCO\nCOC\nCCC\nCCCC".to_string();
        state.start_loop_session().unwrap();
        assert!(state.loop_session.is_some());
        state.load_elucidation_preset(ElucidationPreset::PentavalentNitroRejection);
        assert!(
            state.loop_session.is_none(),
            "Z2: load_elucidation_preset must clear in-flight loop_session"
        );
        assert!(state.loop_launch_snapshot.is_none());
        assert!(
            state
                .status_message
                .contains("(cancelled previous in-flight run)"),
            "N6: expected cancellation notice in status_message, got: {}",
            state.status_message
        );
        assert!(!state.is_loop_ranking_stale());
        let expected_top = state.session_result.as_ref().unwrap().ranked_candidates[0]
            .canonical_smiles
            .clone();
        // Tick frames after preset load and confirm preset ranking is preserved untouched.
        let ctx = egui::Context::default();
        let viewport = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 800.0));
        for _ in 0..3 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(viewport),
                    ..Default::default()
                },
                |ui| {
                    let _ = render_elucidation_panel(ui, &mut state);
                },
            );
            out.textures_delta.clear();
        }
        assert_eq!(
            state.session_result.as_ref().unwrap().ranked_candidates[0].canonical_smiles,
            expected_top
        );

        // Z3: launch_snapshot = None must fail closed as stale (never silently fresh).
        let res = state.session_result.clone().unwrap();
        state.apply_loop_result(None, res, None);
        assert!(
            state.loop_input_snapshot.is_none(),
            "Z3: None launch_snapshot must be stored verbatim"
        );
        assert!(
            state.is_loop_ranking_stale(),
            "Z3: missing launch_snapshot must mark ranking stale"
        );
    }
}
