//! Interactive $^{15}\text{N}$ ZZ-Exchange / $z$-Exchange / EXSY Studio (`Spec 32` / `REQUEST_06`).
//!
//! Native desktop & `wasm32-unknown-unknown` clean panel built strictly on `eframe::egui` and
//! `nmr_core::zz_exchange`.
//!
//! Enforces:
//! - `X2`: Always calls `parse_zz_intensity_table_with_warnings` and displays parser warnings in a
//!   visible banner (never dropped).
//! - `X3`: Renders `eta_assumption` directly next to every fitted rate estimate.
//! - `Z10`–`Z14`: Residue selector, global fitted rates alongside homogeneity statistics, honest
//!   linked-peak state (no invented coordinates), clear-on-parse-error + stale-results banner,
//!   labeled build-up/residual plots with legend, dedicated upper-limit readout, full TROSY and
//!   Miloushev diagnostics/warnings, file loader, and realistic noisy synthetic demo.

use eframe::egui;
use nmr_core::zz_exchange::{
    fit_four_curve, fit_global_shared_rates, fit_miloushev_composite_ratio,
    fit_trosy_four_operator, miloushev_x_from_product_and_d,
    parse_zz_intensity_table_with_warnings, predict_peak_intensity, predict_trosy_four_op,
    EtaParameterization, GlobalZzFitResult, MiloushevFitResult, PeakObservationStatus,
    TrosyFourOpFitResult, ZzFitConfig, ZzParamEstimate, ZzPeakKind, ZzPeakLink, ZzPulseSequence,
    ZzResidueDataset, ZzResidueFitResult, ZzUpperBoundResult,
};

/// Selected fitting model in the ZZ-exchange GUI panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZzGuiModel {
    #[default]
    TwoState,
    TrosyFourOp,
    Miloushev,
}

/// Selected `eta` parameterization mode in the ZZ-exchange GUI panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZzGuiEtaMode {
    #[default]
    Ratio,
    FixedRatio,
    RatioSharedR1,
    Unit,
}

/// Snapshot of inputs/options used to detect stale fit results (`Z13`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct ZzFitSignature {
    table_text: String,
    pulse_sequence: ZzPulseSequence,
    model: ZzGuiModel,
    eta_mode: ZzGuiEtaMode,
    eta_ratio_bits: u64,
    eta_ratio_sd_bits: u64,
    per_state_trosy: bool,
    selected_idx: Option<usize>,
}

/// Persistent UI state for the interactive ZZ-exchange panel.
#[derive(Clone, Debug)]
pub struct ZzExchangePanelState {
    pub table_text: String,
    pub table_path: String,
    pub default_residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub model: ZzGuiModel,
    pub eta_mode: ZzGuiEtaMode,
    pub eta_ratio: f64,
    pub eta_ratio_sd: f64,
    pub per_state_trosy: bool,
    /// Miloushev `X(T)` y-axis scale override (`None` = auto log10 when positive points span >1 decade).
    pub miloushev_log_y: Option<bool>,
    pub datasets: Vec<ZzResidueDataset>,
    pub selected_idx: usize,
    pub links: Vec<ZzPeakLink>,
    pub planes_loaded: bool,
    pub loaded_plane_labels: Vec<String>,
    pub parser_warnings: Vec<String>,
    pub last_error: Option<String>,
    pub last_two_state: Option<ZzResidueFitResult>,
    /// Exact dataset used to produce `last_two_state`, so switching the residue dropdown never
    /// plots another residue's points against this residue's curve (`Y2`).
    pub last_two_state_dataset: Option<ZzResidueDataset>,
    pub last_trosy: Option<TrosyFourOpFitResult>,
    /// Exact dataset used to produce `last_trosy` (`W3` / `Y2`).
    pub last_trosy_dataset: Option<ZzResidueDataset>,
    pub last_miloushev: Option<MiloushevFitResult>,
    /// Exact dataset used to produce `last_miloushev` (`W3` / `Y2`).
    pub last_miloushev_dataset: Option<ZzResidueDataset>,
    pub last_global: Option<GlobalZzFitResult>,
    last_single_sig: Option<ZzFitSignature>,
    last_global_sig: Option<ZzFitSignature>,
}

impl Default for ZzExchangePanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ZzExchangePanelState {
    pub fn new() -> Self {
        Self {
            table_text: String::new(),
            table_path: String::new(),
            default_residue: "G1".to_string(),
            pulse_sequence: ZzPulseSequence::Conventional15N,
            model: ZzGuiModel::TwoState,
            eta_mode: ZzGuiEtaMode::Ratio,
            eta_ratio: 1.0,
            eta_ratio_sd: 0.0,
            per_state_trosy: false,
            miloushev_log_y: None,
            datasets: Vec::new(),
            selected_idx: 0,
            links: Vec::new(),
            planes_loaded: false,
            loaded_plane_labels: Vec::new(),
            parser_warnings: Vec::new(),
            last_error: None,
            last_two_state: None,
            last_two_state_dataset: None,
            last_trosy: None,
            last_trosy_dataset: None,
            last_miloushev: None,
            last_miloushev_dataset: None,
            last_global: None,
            last_single_sig: None,
            last_global_sig: None,
        }
    }

    fn current_signature(&self, include_selected: bool) -> ZzFitSignature {
        ZzFitSignature {
            table_text: self.table_text.clone(),
            pulse_sequence: self.pulse_sequence,
            model: self.model,
            eta_mode: self.eta_mode,
            eta_ratio_bits: self.eta_ratio.to_bits(),
            eta_ratio_sd_bits: self.eta_ratio_sd.to_bits(),
            per_state_trosy: self.per_state_trosy,
            selected_idx: include_selected.then_some(self.selected_idx),
        }
    }

    fn clear_results(&mut self) {
        self.last_two_state = None;
        self.last_two_state_dataset = None;
        self.last_trosy = None;
        self.last_trosy_dataset = None;
        self.last_miloushev = None;
        self.last_miloushev_dataset = None;
        self.last_global = None;
        self.last_single_sig = None;
        self.last_global_sig = None;
    }

    /// True when a displayed single-residue result no longer matches current table/settings (`Z13`).
    pub fn single_results_stale(&self) -> bool {
        let has_single = self.last_two_state.is_some()
            || self.last_trosy.is_some()
            || self.last_miloushev.is_some();
        has_single
            && self
                .last_single_sig
                .as_ref()
                .is_some_and(|sig| sig != &self.current_signature(true))
    }

    /// True when a displayed global result no longer matches current table/settings (`Z13`).
    pub fn global_results_stale(&self) -> bool {
        self.last_global.is_some()
            && self
                .last_global_sig
                .as_ref()
                .is_some_and(|sig| sig != &self.current_signature(false))
    }

    pub fn config(&self) -> ZzFitConfig {
        let eta_mode = match self.eta_mode {
            ZzGuiEtaMode::Ratio => EtaParameterization::Ratio,
            ZzGuiEtaMode::FixedRatio => EtaParameterization::FixedRatio {
                eta_ratio: self.eta_ratio.max(1.0e-6),
                eta_ratio_sd: self.eta_ratio_sd.max(0.0),
            },
            ZzGuiEtaMode::RatioSharedR1 => EtaParameterization::RatioSharedR1,
            ZzGuiEtaMode::Unit => EtaParameterization::Unit,
        };
        ZzFitConfig {
            eta_mode,
            mc_replicates: 120,
            ..Default::default()
        }
    }

    /// Load an intensity table from disk (native desktop builds only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_table_file(&mut self, path: &str) {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            self.last_error = Some("Enter a path to a CSV/TSV intensity table.".to_string());
            return;
        }
        match std::fs::read_to_string(trimmed) {
            Ok(text) => {
                self.table_path = trimmed.to_string();
                self.table_text = text;
                self.planes_loaded = false;
                self.loaded_plane_labels.clear();
                self.parse_table();
            }
            Err(e) => {
                self.datasets.clear();
                self.links.clear();
                self.parser_warnings.clear();
                self.selected_idx = 0;
                self.clear_results();
                self.last_error = Some(format!("Failed to read '{trimmed}': {e}"));
            }
        }
    }

    /// Parse `table_text`, preserving all parser warnings (`X2`).
    /// On error, clears previous datasets, links, and fit results (`Z13`).
    pub fn parse_table(&mut self) {
        self.last_error = None;
        self.parser_warnings.clear();
        self.clear_results();
        match parse_zz_intensity_table_with_warnings(
            &self.table_text,
            &self.default_residue,
            self.pulse_sequence,
        ) {
            Ok((ds, warns)) => {
                // Z12: Never invent fake 8.20 / 118.00 chemical shift placeholders for table-only inputs.
                self.links.clear();
                self.datasets = ds;
                self.parser_warnings = warns;
                self.selected_idx = 0;
            }
            Err(e) => {
                self.datasets.clear();
                self.links.clear();
                self.selected_idx = 0;
                self.last_error = Some(e);
            }
        }
    }

    /// Load a built-in synthetic 2-residue demo dataset with realistic deterministic Gaussian noise
    /// so `chi2/dof` is realistic instead of `0.00` (`Z14`).
    pub fn load_synthetic_demo(&mut self) {
        let mut rows = vec!["residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma".to_string()];
        let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
        let sigma = 0.003_f64;
        let mut rng_state: u64 = 0x5A5A_154E_2026_0001;
        let mut next_gauss = || -> f64 {
            let mut next_u = || -> f64 {
                rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1.0e-12, 1.0 - 1.0e-12)
            };
            let u1 = next_u();
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        for (res, r1a, r1b) in [("G12", 1.1, 1.7), ("L24", 1.3, 1.9)] {
            let p = nmr_core::zz_exchange::TwoStateZzParams {
                k_ab: 0.75,
                k_ba: 2.1,
                r1_a: r1a,
                r1_b: r1b,
                m_a0: 0.74,
                m_b0: 0.26,
                eta_a: 1.0,
                eta_b: 0.85,
            };
            for &t in &delays {
                let v = nmr_core::zz_exchange::predict_four_curve(&p, t);
                let aa = v[0] + sigma * next_gauss();
                let bb = v[1] + sigma * next_gauss();
                let ab = v[2] + sigma * next_gauss();
                let ba = v[3] + sigma * next_gauss();
                rows.push(format!(
                    "{res},{t:.3},{aa:.5},{bb:.5},{ab:.5},{ba:.5},{sigma:.4}"
                ));
            }
        }
        self.planes_loaded = false;
        self.loaded_plane_labels.clear();
        self.table_text = rows.join("\n");
        self.parse_table();
    }

    pub fn fit_selected(&mut self) {
        self.last_error = None;
        let Some(ds) = self.datasets.get(self.selected_idx).cloned() else {
            self.last_error =
                Some("No residue loaded; parse an intensity table first.".to_string());
            return;
        };
        let cfg = self.config();
        let sig = self.current_signature(true);
        self.last_two_state = None;
        self.last_two_state_dataset = None;
        self.last_trosy = None;
        self.last_trosy_dataset = None;
        self.last_miloushev = None;
        self.last_miloushev_dataset = None;
        match self.model {
            ZzGuiModel::TwoState => match fit_four_curve(&ds, &cfg) {
                Ok(r) => {
                    self.last_two_state_dataset = Some(ds);
                    self.last_two_state = Some(r);
                    self.last_single_sig = Some(sig);
                }
                Err(e) => self.last_error = Some(e),
            },
            ZzGuiModel::TrosyFourOp => {
                match fit_trosy_four_operator(&ds, &cfg, self.per_state_trosy) {
                    Ok(r) => {
                        self.last_trosy_dataset = Some(ds);
                        self.last_trosy = Some(r);
                        self.last_single_sig = Some(sig);
                    }
                    Err(e) => self.last_error = Some(e),
                }
            }
            ZzGuiModel::Miloushev => {
                match fit_miloushev_composite_ratio(
                    &ds,
                    cfg.known_population_ratio_pb_over_pa,
                    cfg.max_iters,
                ) {
                    Ok(r) => {
                        self.last_miloushev_dataset = Some(ds);
                        self.last_miloushev = Some(r);
                        self.last_single_sig = Some(sig);
                    }
                    Err(e) => self.last_error = Some(e),
                }
            }
        }
    }

    pub fn fit_global(&mut self) {
        self.last_error = None;
        if self.model != ZzGuiModel::TwoState {
            self.last_error = Some(
                "2-State Global Fit is only available when the 2-state model is selected."
                    .to_string(),
            );
            return;
        }
        if self.datasets.len() < 2 {
            self.last_error = Some("Global fit requires at least 2 residues.".to_string());
            return;
        }
        let sig = self.current_signature(false);
        match fit_global_shared_rates(&self.datasets, &self.config()) {
            Ok(g) => {
                self.last_global = Some(g);
                self.last_global_sig = Some(sig);
            }
            Err(e) => self.last_error = Some(e),
        }
    }
}

fn fmt_sig(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let a = v.abs();
    if a != 0.0 && !(1.0e-2..1.0e4).contains(&a) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

fn fmt_est_with_assumption(
    name: &str,
    est: &Option<ZzParamEstimate>,
    unit: &str,
    assumption: &str,
) -> String {
    match est {
        Some(e) => format!(
            "{name} = {} ± {} {unit} [{}, {}] | assumption: {assumption}",
            fmt_sig(e.value),
            fmt_sig(e.std_err),
            fmt_sig(e.ci95_lo),
            fmt_sig(e.ci95_hi)
        ),
        None => format!("{name} = None (unidentifiable/censored) | assumption: {assumption}"),
    }
}

fn render_upper_limits(ui: &mut egui::Ui, censoring: &Option<ZzUpperBoundResult>) {
    if let Some(c) = censoring {
        let ab = c
            .k_ab_upper_s_inv
            .map(|v| format!("<= {} s^-1", fmt_sig(v)))
            .unwrap_or_else(|| "undetermined".to_string());
        let ba = c
            .k_ba_upper_s_inv
            .map(|v| format!("<= {} s^-1", fmt_sig(v)))
            .unwrap_or_else(|| "undetermined".to_string());
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(55, 42, 24))
            .show(ui, |ui| {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 220, 140),
                    format!(
                        "Upper-limit censored rates: k_AB {ab} | k_BA {ba} (threshold = {} sigma)",
                        fmt_sig(c.sigma_threshold)
                    ),
                );
            });
    }
}

/// Render the interactive ZZ-exchange panel.
pub fn render_zz_exchange_panel(ui: &mut egui::Ui, state: &mut ZzExchangePanelState) {
    ui.heading("15N ZZ-Exchange / z-Exchange / EXSY");
    ui.small(
        "Real-data validation (HoxD9 homeodomain-DNA, Sahu et al. 2007) awaits dataset provision; built-in demo is synthetic with Gaussian noise.",
    );
    ui.separator();

    ui.horizontal_wrapped(|ui| {
        if ui.button("Load Synthetic Demo").clicked() {
            state.load_synthetic_demo();
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            ui.add(
                egui::TextEdit::singleline(&mut state.table_path)
                    .hint_text("path/to/intensities.csv")
                    .desired_width(180.0),
            );
            if ui.button("Open File").clicked() {
                let p = state.table_path.clone();
                state.load_table_file(&p);
            }
        }
        if ui.button("Parse Table").clicked() {
            state.parse_table();
        }
        if ui.button("Fit Selected").clicked() {
            state.fit_selected();
        }
        let global_enabled = state.model == ZzGuiModel::TwoState;
        if ui
            .add_enabled(global_enabled, egui::Button::new("2-State Global Fit"))
            .on_disabled_hover_text(
                "Global fit currently supports only the 2-state model; switch Model to '2-state'.",
            )
            .clicked()
        {
            state.fit_global();
        }
    });
    if state.model != ZzGuiModel::TwoState {
        ui.small(
            "Note: Global fit uses the 2-state model only (disabled for TROSY 4-op / Miloushev).",
        );
    }

    // Z10: Residue selector covering every parsed residue.
    if !state.datasets.is_empty() {
        let prev_idx = state.selected_idx.min(state.datasets.len() - 1);
        state.selected_idx = prev_idx;
        let current_label = state.datasets[prev_idx].residue.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label("Residue:");
            egui::ComboBox::from_id_salt("zz_exchange_residue_selector")
                .selected_text(format!(
                    "{current_label} ({}/{})",
                    prev_idx + 1,
                    state.datasets.len()
                ))
                .show_ui(ui, |ui| {
                    for (idx, ds) in state.datasets.iter().enumerate() {
                        ui.selectable_value(
                            &mut state.selected_idx,
                            idx,
                            format!("{} ({} obs)", ds.residue, ds.observations.len()),
                        );
                    }
                });
        });
    }

    ui.horizontal_wrapped(|ui| {
        ui.label("Sequence:");
        ui.selectable_value(
            &mut state.pulse_sequence,
            ZzPulseSequence::Conventional15N,
            "Conventional 15N",
        );
        ui.selectable_value(
            &mut state.pulse_sequence,
            ZzPulseSequence::Trosy15N,
            "TROSY 15N",
        );
        ui.separator();
        ui.label("Model:");
        ui.selectable_value(&mut state.model, ZzGuiModel::TwoState, "2-state");
        ui.selectable_value(&mut state.model, ZzGuiModel::TrosyFourOp, "TROSY 4-op");
        ui.selectable_value(&mut state.model, ZzGuiModel::Miloushev, "Miloushev X(T)");
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Efficiency assumption:");
        ui.selectable_value(
            &mut state.eta_mode,
            ZzGuiEtaMode::Ratio,
            "Ratio (prod only)",
        );
        ui.selectable_value(&mut state.eta_mode, ZzGuiEtaMode::FixedRatio, "FixedRatio");
        ui.selectable_value(&mut state.eta_mode, ZzGuiEtaMode::RatioSharedR1, "SharedR1");
        ui.selectable_value(&mut state.eta_mode, ZzGuiEtaMode::Unit, "Unit");
        if state.eta_mode == ZzGuiEtaMode::FixedRatio {
            ui.add(
                egui::DragValue::new(&mut state.eta_ratio)
                    .speed(0.01)
                    .range(1.0e-6..=100.0)
                    .prefix("eta="),
            );
            ui.add(
                egui::DragValue::new(&mut state.eta_ratio_sd)
                    .speed(0.01)
                    .range(0.0..=100.0)
                    .prefix("sd="),
            );
        }
        if state.model == ZzGuiModel::TrosyFourOp {
            ui.checkbox(
                &mut state.per_state_trosy,
                "Per-state eta_z/rho_HH (often underdetermined)",
            );
        }
    });

    // X2: Parser warnings banner (always visible, never dropped).
    if !state.parser_warnings.is_empty() {
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(75, 58, 18))
            .show(ui, |ui| {
                for w in &state.parser_warnings {
                    ui.colored_label(
                        egui::Color32::from_rgb(255, 215, 110),
                        format!("Parser Warning: {w}"),
                    );
                }
            });
    }
    if let Some(err) = &state.last_error {
        ui.colored_label(egui::Color32::LIGHT_RED, format!("Error: {err}"));
    }

    // Smaller #1: Clearly distinguish which result is stale (never confuse global vs single-residue).
    let single_stale = state.single_results_stale();
    let global_stale = state.global_results_stale();
    if single_stale || global_stale {
        let msg = match (single_stale, global_stale) {
            (true, true) => {
                "Single-residue fit and 2-state global fit are out of date — re-fit after changing table, residue, sequence, model, or efficiency assumption."
            }
            (true, false) => {
                "Single-residue fit is out of date — re-fit after changing table, residue, sequence, model, or efficiency assumption."
            }
            (false, true) => {
                "2-state global fit is out of date — re-fit after changing table, sequence, model, or efficiency assumption."
            }
            (false, false) => "",
        };
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(88, 52, 16))
            .show(ui, |ui| {
                ui.colored_label(egui::Color32::from_rgb(255, 200, 110), msg);
            });
    }

    ui.collapsing("Intensity Table (CSV/TSV)", |ui| {
        ui.add(
            egui::TextEdit::multiline(&mut state.table_text)
                .desired_rows(6)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );
    });

    // Z12: Honest linked-peaks UI (no invented 8.20 / 118.00 placeholders).
    let active_res_name = state
        .datasets
        .get(state.selected_idx)
        .map(|d| d.residue.clone())
        .unwrap_or_else(|| state.default_residue.clone());
    ui.collapsing(format!("Linked Peaks ({active_res_name})"), |ui| {
        if !state.planes_loaded && state.links.is_empty() {
            ui.small(
                "Linked Peaks unavailable: no 2D plane series loaded (intensity tables contain pre-extracted amplitudes only). Load 2D planes via CLI `ferric zz-exchange fit-planes` or bridge a 2D series.",
            );
        } else {
            if !state.loaded_plane_labels.is_empty() {
                ui.small(format!(
                    "Loaded 2D planes ({}): {}",
                    state.loaded_plane_labels.len(),
                    state.loaded_plane_labels.join(", ")
                ));
            }
            if let Some(link) = state
                .links
                .iter_mut()
                .find(|l| l.residue == active_res_name)
            {
                ui.horizontal(|ui| {
                    ui.label("AA (H,N):");
                    ui.add(egui::DragValue::new(&mut link.aa_ppm.0).speed(0.01));
                    ui.add(egui::DragValue::new(&mut link.aa_ppm.1).speed(0.05));
                    ui.label("BB (H,N):");
                    ui.add(egui::DragValue::new(&mut link.bb_ppm.0).speed(0.01));
                    ui.add(egui::DragValue::new(&mut link.bb_ppm.1).speed(0.05));
                });
                let mut ab_override = link.override_ab_ppm.is_some();
                if ui
                    .checkbox(&mut ab_override, "Override AB cross-peak (H,N)")
                    .changed()
                {
                    link.override_ab_ppm = ab_override.then(|| link.suggested_ab_ppm());
                }
                if let Some(ref mut ab) = link.override_ab_ppm {
                    ui.horizontal(|ui| {
                        ui.label("AB override:");
                        ui.add(egui::DragValue::new(&mut ab.0).speed(0.01));
                        ui.add(egui::DragValue::new(&mut ab.1).speed(0.05));
                    });
                }
                let mut ba_override = link.override_ba_ppm.is_some();
                if ui
                    .checkbox(&mut ba_override, "Override BA cross-peak (H,N)")
                    .changed()
                {
                    link.override_ba_ppm = ba_override.then(|| link.suggested_ba_ppm());
                }
                if let Some(ref mut ba) = link.override_ba_ppm {
                    ui.horizontal(|ui| {
                        ui.label("BA override:");
                        ui.add(egui::DragValue::new(&mut ba.0).speed(0.01));
                        ui.add(egui::DragValue::new(&mut ba.1).speed(0.05));
                    });
                }
                let sug_ab = link.suggested_ab_ppm();
                let sug_ba = link.suggested_ba_ppm();
                ui.small(format!(
                    "Suggested AB=({:.3}, {:.2}), BA=({:.3}, {:.2}) | Effective AB=({:.3}, {:.2}), BA=({:.3}, {:.2})",
                    sug_ab.0,
                    sug_ab.1,
                    sug_ba.0,
                    sug_ba.1,
                    link.effective_ab_ppm().0,
                    link.effective_ab_ppm().1,
                    link.effective_ba_ppm().0,
                    link.effective_ba_ppm().1
                ));
            } else {
                ui.small(format!("No peak link defined for {active_res_name}."));
            }
        }
    });

    // X3: Display eta_assumption directly next to fitted rates.
    if let Some(r) = &state.last_two_state {
        ui.separator();
        ui.label(format!(
            "2-State Fit ({}) — assumption: [{}]",
            r.residue, r.eta_assumption
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_AB",
            &r.k_ab,
            "s^-1",
            &r.eta_assumption,
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_BA",
            &r.k_ba,
            "s^-1",
            &r.eta_assumption,
        ));
        if let Some(p) = r.product_rate_s2 {
            ui.monospace(format!(
                "k_AB*k_BA = {} ± {} s^-2 [{}, {}]",
                fmt_sig(p.value),
                fmt_sig(p.std_err),
                fmt_sig(p.ci95_lo),
                fmt_sig(p.ci95_hi)
            ));
        }
        render_upper_limits(ui, &r.censoring);
        ui.small(format!(
            "chi2 = {} | dof = {} | chi2/dof = {:.2} | converged={} | ci_reliable={}",
            fmt_sig(r.chi2),
            r.dof,
            r.chi2_red,
            r.converged,
            r.ci_reliable
        ));
        // Y2: Plot strictly the dataset that produced this fit (never another selected residue).
        if let (Some(ds), Some(params)) = (state.last_two_state_dataset.as_ref(), r.params) {
            draw_buildup_and_residuals(ui, ds, &params);
        }
        for w in &r.warnings {
            ui.colored_label(
                egui::Color32::from_rgb(255, 200, 120),
                format!("Warning: {w}"),
            );
        }
    }

    if let Some(t) = &state.last_trosy {
        ui.separator();
        ui.label(format!(
            "TROSY 4-op Fit ({}) — assumption: [{}]",
            t.residue, t.eta_assumption
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_AB",
            &t.k_ab,
            "s^-1",
            &t.eta_assumption,
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_BA",
            &t.k_ba,
            "s^-1",
            &t.eta_assumption,
        ));
        if let Some(p) = t.product_rate_s2 {
            ui.monospace(format!(
                "k_AB*k_BA = {} ± {} s^-2 [{}, {}]",
                fmt_sig(p.value),
                fmt_sig(p.std_err),
                fmt_sig(p.ci95_lo),
                fmt_sig(p.ci95_hi)
            ));
        }
        render_upper_limits(ui, &t.censoring);
        ui.small(format!(
            "chi2 = {} | dof = {} | chi2/dof = {:.2} | converged={} | ci_reliable={}",
            fmt_sig(t.chi2),
            t.dof,
            t.chi2_red,
            t.converged,
            t.ci_reliable
        ));
        // W3: Render TROSY 4-op build-up curves and residuals locked to the fitted dataset.
        if let (Some(ds), Some(params)) = (state.last_trosy_dataset.as_ref(), t.params) {
            draw_trosy_buildup_and_residuals(ui, ds, &params);
        }
        for w in &t.warnings {
            ui.colored_label(
                egui::Color32::from_rgb(255, 200, 120),
                format!("Warning: {w}"),
            );
        }
    }

    if let Some(m) = &state.last_miloushev {
        ui.separator();
        let assumption = "composite_ratio(eta cancels identically)";
        ui.label(format!(
            "Miloushev X(T) ({}) — assumption: [{assumption}]",
            m.residue
        ));
        let d_text = if m.d_at_lower_bound {
            format!(
                "D >= {} s^-1 (lower bound 2*sqrt(P_lo95); unconstrained above by X(T))",
                fmt_sig(m.effective_d_s_inv.ci95_lo)
            )
        } else if let (Some(se), Some(hi)) =
            (m.effective_d_s_inv.std_err, m.effective_d_s_inv.ci95_hi)
        {
            format!(
                "D = {} ± {} s^-1 [{}, {}]",
                fmt_sig(m.effective_d_s_inv.value),
                fmt_sig(se),
                fmt_sig(m.effective_d_s_inv.ci95_lo),
                fmt_sig(hi)
            )
        } else {
            format!(
                "D >= {} s^-1 (lower bound 2*sqrt(P_lo95); unconstrained above)",
                fmt_sig(m.effective_d_s_inv.ci95_lo)
            )
        };
        ui.monospace(format!(
            "k_AB*k_BA = {} ± {} s^-2 [{}, {}] | {d_text} | accepted={}/{}",
            fmt_sig(m.product_rate_s2.value),
            fmt_sig(m.product_rate_s2.std_err),
            fmt_sig(m.product_rate_s2.ci95_lo),
            fmt_sig(m.product_rate_s2.ci95_hi),
            m.accepted_count,
            m.accepted_count + m.rejected_count
        ));
        if let (Some(kab), Some(kba)) = (m.k_ab_from_pop, m.k_ba_from_pop) {
            ui.monospace(format!(
                "From known p_B/p_A: k_AB = {} s^-1 | k_BA = {} s^-1",
                fmt_sig(kab),
                fmt_sig(kba)
            ));
        }
        ui.small(format!(
            "chi2 = {} | dof = {} | converged={}",
            fmt_sig(m.chi2),
            m.dof,
            m.converged
        ));
        // W3 / V4: Render Miloushev X(T) vs T plot with Auto/Log10/Linear y-axis toggle.
        ui.horizontal_wrapped(|ui| {
            ui.small("X(T) y-axis:");
            ui.selectable_value(&mut state.miloushev_log_y, None, "Auto");
            ui.selectable_value(&mut state.miloushev_log_y, Some(true), "Log10");
            ui.selectable_value(&mut state.miloushev_log_y, Some(false), "Linear");
        });
        draw_miloushev_plot(ui, m, state.miloushev_log_y);
        for w in &m.warnings {
            ui.colored_label(
                egui::Color32::from_rgb(255, 200, 120),
                format!("Warning: {w}"),
            );
        }
    }

    // Z11: Show global fitted rates with intervals alongside F, p, dAICc, dBIC.
    if let Some(g) = &state.last_global {
        ui.separator();
        ui.label(format!(
            "Global Fit ({} residues) — assumption: [{}]",
            g.residue_names.len(),
            g.eta_assumption
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_AB_global",
            &g.k_ab_global,
            "s^-1",
            &g.eta_assumption,
        ));
        ui.monospace(fmt_est_with_assumption(
            "k_BA_global",
            &g.k_ba_global,
            "s^-1",
            &g.eta_assumption,
        ));
        if let Some(p) = g.product_rate_global {
            ui.monospace(format!(
                "k_AB*k_BA_global = {} ± {} s^-2 [{}, {}] | assumption: {}",
                fmt_sig(p.value),
                fmt_sig(p.std_err),
                fmt_sig(p.ci95_lo),
                fmt_sig(p.ci95_hi),
                g.eta_assumption
            ));
        }
        ui.monospace(format!(
            "F={:.2} df=({},{}) p={:.3e} | dAICc={:+.2} | dBIC={:+.2} | distinguishes_same_product={}",
            g.homogeneity.f_stat,
            g.homogeneity.df_diff,
            g.homogeneity.df_indep,
            g.homogeneity.f_p_value,
            g.homogeneity.delta_aicc,
            g.homogeneity.delta_bic,
            g.homogeneity.distinguishes_same_product_rates
        ));
        for w in &g.warnings {
            ui.colored_label(
                egui::Color32::from_rgb(255, 200, 120),
                format!("Warning: {w}"),
            );
        }
    }
}

fn draw_buildup_and_residuals(
    ui: &mut egui::Ui,
    ds: &ZzResidueDataset,
    params: &nmr_core::zz_exchange::TwoStateZzParams,
) {
    let t_max = ds.t_range().map(|(_, hi)| hi.max(0.05)).unwrap_or(1.0);
    let max_i = ds
        .observations
        .iter()
        .map(|o| o.intensity.abs())
        .fold(0.1_f64, f64::max)
        * 1.1;

    let colors = [
        egui::Color32::from_rgb(90, 185, 255),
        egui::Color32::from_rgb(120, 230, 150),
        egui::Color32::from_rgb(255, 165, 80),
        egui::Color32::from_rgb(235, 110, 160),
    ];
    let labels = ["AA", "BB", "AB", "BA"];

    // Z14: Legend with peak names.
    ui.horizontal_wrapped(|ui| {
        ui.small("Build-up curves:");
        for (i, lbl) in labels.iter().enumerate() {
            ui.colored_label(colors[i], format!("● {lbl}"));
        }
    });

    let left_pad = 58.0_f32;
    let right_pad = 14.0_f32;
    let top_pad = 24.0_f32;
    let bot_pad = 30.0_f32;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 192.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let plot_w = (rect.width() - left_pad - right_pad).max(10.0);
    let plot_h = (rect.height() - top_pad - bot_pad).max(10.0);
    let x0 = rect.left() + left_pad;
    let y0 = rect.bottom() - bot_pad;

    let map = |t: f64, y: f64| -> egui::Pos2 {
        let nx = (t / t_max).clamp(0.0, 1.0) as f32;
        let ny = (y / max_i).clamp(0.0, 1.0) as f32;
        egui::pos2(x0 + nx * plot_w, y0 - ny * plot_h)
    };

    // Axes & ticks.
    let axis_stroke = egui::Stroke::new(1.0, egui::Color32::from_gray(110));
    let tick_color = egui::Color32::from_gray(180);
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0 + plot_w, y0)],
        axis_stroke,
    );
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0, y0 - plot_h)],
        axis_stroke,
    );
    let font = egui::FontId::monospace(10.0);
    for frac in [0.0_f32, 0.5, 1.0] {
        let tx = x0 + frac * plot_w;
        painter.line_segment([egui::pos2(tx, y0), egui::pos2(tx, y0 + 3.0)], axis_stroke);
        painter.text(
            egui::pos2(tx, y0 + 4.0),
            egui::Align2::CENTER_TOP,
            format!("{:.2}", t_max * frac as f64),
            font.clone(),
            tick_color,
        );
        let ty = y0 - frac * plot_h;
        painter.line_segment([egui::pos2(x0 - 3.0, ty), egui::pos2(x0, ty)], axis_stroke);
        painter.text(
            egui::pos2(x0 - 5.0, ty),
            egui::Align2::RIGHT_CENTER,
            fmt_sig(max_i * frac as f64),
            font.clone(),
            tick_color,
        );
    }
    painter.text(
        egui::pos2(x0 + plot_w * 0.5, rect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "T_mix (s)",
        font.clone(),
        tick_color,
    );
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "Intensity (a.u.)",
        font.clone(),
        tick_color,
    );

    for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
        let pts: Vec<egui::Pos2> = (0..=48)
            .map(|s| {
                let t = t_max * s as f64 / 48.0;
                map(t, predict_peak_intensity(params, kind, t))
            })
            .collect();
        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.5, colors[ki])));
        for o in &ds.observations {
            if o.kind == kind && o.status == PeakObservationStatus::Observed {
                painter.circle_filled(map(o.t_mix_s, o.intensity), 2.5, colors[ki]);
            }
        }
    }

    // Residuals strip with axis label and ±4 sigma ticks.
    let (rrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 66.0),
        egui::Sense::hover(),
    );
    let rp = ui.painter_at(rrect);
    rp.rect_filled(rrect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let r_plot_w = (rrect.width() - left_pad - right_pad).max(10.0);
    let mid_y = rrect.top() + (rrect.height() - 18.0) * 0.5;
    let half_h = ((rrect.height() - 26.0) * 0.45).max(8.0);
    rp.line_segment(
        [egui::pos2(x0, mid_y), egui::pos2(x0 + r_plot_w, mid_y)],
        egui::Stroke::new(1.0, egui::Color32::DARK_GRAY),
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y - half_h),
        egui::Align2::RIGHT_CENTER,
        "+4σ",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y),
        egui::Align2::RIGHT_CENTER,
        "0",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y + half_h),
        egui::Align2::RIGHT_CENTER,
        "-4σ",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 + r_plot_w * 0.5, rrect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "Residual (z = (I - I_fit) / sigma) vs T_mix (s)",
        font,
        tick_color,
    );
    for o in &ds.observations {
        if o.status != PeakObservationStatus::Observed {
            continue;
        }
        let raw_z = (o.intensity - predict_peak_intensity(params, o.kind, o.t_mix_s)) / o.sigma;
        let clipped_hi = raw_z > 4.0;
        let clipped_lo = raw_z < -4.0;
        let z = raw_z.clamp(-4.0, 4.0);
        let nx = (o.t_mix_s / t_max).clamp(0.0, 1.0) as f32;
        let x = x0 + nx * r_plot_w;
        let y = mid_y - (z as f32 / 4.0) * half_h;
        let c = colors[o.kind as usize];
        // Smaller #2: Explicit outward-pointing triangle for residuals clipped at ±4σ.
        if clipped_hi {
            rp.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(x, y - 4.0),
                    egui::pos2(x - 3.5, y + 2.5),
                    egui::pos2(x + 3.5, y + 2.5),
                ],
                c,
                egui::Stroke::NONE,
            ));
        } else if clipped_lo {
            rp.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(x, y + 4.0),
                    egui::pos2(x - 3.5, y - 2.5),
                    egui::pos2(x + 3.5, y - 2.5),
                ],
                c,
                egui::Stroke::NONE,
            ));
        } else {
            rp.circle_filled(egui::pos2(x, y), 2.2, c);
        }
    }
}

/// Draw TROSY 4-op build-up curves (`AA/BB/AB/BA`) and normalized residuals (`W3`).
fn draw_trosy_buildup_and_residuals(
    ui: &mut egui::Ui,
    ds: &ZzResidueDataset,
    params: &nmr_core::zz_exchange::TrosyFourOpParams,
) {
    let t_max = ds.t_range().map(|(_, hi)| hi.max(0.05)).unwrap_or(1.0);
    let max_i = ds
        .observations
        .iter()
        .map(|o| o.intensity.abs())
        .fold(0.1_f64, f64::max)
        * 1.1;
    let colors = [
        egui::Color32::from_rgb(90, 185, 255),
        egui::Color32::from_rgb(120, 230, 150),
        egui::Color32::from_rgb(255, 165, 80),
        egui::Color32::from_rgb(235, 110, 160),
    ];
    let labels = ["AA", "BB", "AB", "BA"];
    ui.horizontal_wrapped(|ui| {
        ui.small("TROSY 4-op build-up curves:");
        for (i, lbl) in labels.iter().enumerate() {
            ui.colored_label(colors[i], format!("● {lbl}"));
        }
    });
    let left_pad = 58.0_f32;
    let right_pad = 14.0_f32;
    let top_pad = 24.0_f32;
    let bot_pad = 30.0_f32;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 192.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let plot_w = (rect.width() - left_pad - right_pad).max(10.0);
    let plot_h = (rect.height() - top_pad - bot_pad).max(10.0);
    let x0 = rect.left() + left_pad;
    let y0 = rect.bottom() - bot_pad;
    let map = |t: f64, y: f64| -> egui::Pos2 {
        let nx = (t / t_max).clamp(0.0, 1.0) as f32;
        let ny = (y / max_i).clamp(0.0, 1.0) as f32;
        egui::pos2(x0 + nx * plot_w, y0 - ny * plot_h)
    };
    let axis_stroke = egui::Stroke::new(1.0, egui::Color32::from_gray(110));
    let tick_color = egui::Color32::from_gray(180);
    let font = egui::FontId::monospace(10.0);
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0 + plot_w, y0)],
        axis_stroke,
    );
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0, y0 - plot_h)],
        axis_stroke,
    );
    for frac in [0.0_f32, 0.5, 1.0] {
        let tx = x0 + frac * plot_w;
        painter.text(
            egui::pos2(tx, y0 + 4.0),
            egui::Align2::CENTER_TOP,
            format!("{:.2}", t_max * frac as f64),
            font.clone(),
            tick_color,
        );
        let ty = y0 - frac * plot_h;
        painter.text(
            egui::pos2(x0 - 5.0, ty),
            egui::Align2::RIGHT_CENTER,
            fmt_sig(max_i * frac as f64),
            font.clone(),
            tick_color,
        );
    }
    painter.text(
        egui::pos2(x0 + plot_w * 0.5, rect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "T_mix (s)",
        font.clone(),
        tick_color,
    );
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "Intensity (a.u.)",
        font.clone(),
        tick_color,
    );
    for (ki, kind) in ZzPeakKind::ALL.into_iter().enumerate() {
        let pts: Vec<egui::Pos2> = (0..=48)
            .filter_map(|s| {
                let t = t_max * s as f64 / 48.0;
                predict_trosy_four_op(params, t, &ds.timings)
                    .ok()
                    .map(|v| map(t, v[ki]))
            })
            .collect();
        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.5, colors[ki])));
        }
        for o in &ds.observations {
            if o.kind == kind && o.status == PeakObservationStatus::Observed {
                painter.circle_filled(map(o.t_mix_s, o.intensity), 2.5, colors[ki]);
            }
        }
    }
    // Residuals strip.
    let (rrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 66.0),
        egui::Sense::hover(),
    );
    let rp = ui.painter_at(rrect);
    rp.rect_filled(rrect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let r_plot_w = (rrect.width() - left_pad - right_pad).max(10.0);
    let mid_y = rrect.top() + (rrect.height() - 18.0) * 0.5;
    let half_h = ((rrect.height() - 26.0) * 0.45).max(8.0);
    rp.line_segment(
        [egui::pos2(x0, mid_y), egui::pos2(x0 + r_plot_w, mid_y)],
        egui::Stroke::new(1.0, egui::Color32::DARK_GRAY),
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y - half_h),
        egui::Align2::RIGHT_CENTER,
        "+4σ",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y),
        egui::Align2::RIGHT_CENTER,
        "0",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 - 5.0, mid_y + half_h),
        egui::Align2::RIGHT_CENTER,
        "-4σ",
        font.clone(),
        tick_color,
    );
    rp.text(
        egui::pos2(x0 + r_plot_w * 0.5, rrect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "Residual (z = (I - I_fit) / sigma) vs T_mix (s)",
        font,
        tick_color,
    );
    for o in &ds.observations {
        if o.status != PeakObservationStatus::Observed {
            continue;
        }
        let Ok(v) = predict_trosy_four_op(params, o.t_mix_s, &ds.timings) else {
            continue;
        };
        let raw_z = (o.intensity - v[o.kind as usize]) / o.sigma;
        let z = raw_z.clamp(-4.0, 4.0);
        let nx = (o.t_mix_s / t_max).clamp(0.0, 1.0) as f32;
        let x = x0 + nx * r_plot_w;
        let y = mid_y - (z as f32 / 4.0) * half_h;
        let c = colors[o.kind as usize];
        if raw_z > 4.0 {
            rp.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(x, y - 4.0),
                    egui::pos2(x - 3.5, y + 2.5),
                    egui::pos2(x + 3.5, y + 2.5),
                ],
                c,
                egui::Stroke::NONE,
            ));
        } else if raw_z < -4.0 {
            rp.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(x, y + 4.0),
                    egui::pos2(x - 3.5, y - 2.5),
                    egui::pos2(x + 3.5, y - 2.5),
                ],
                c,
                egui::Stroke::NONE,
            ));
        } else {
            rp.circle_filled(egui::pos2(x, y), 2.2, c);
        }
    }
}

/// Draw Miloushev (2008) composite ratio `X(T)` vs `T` with error bars, fitted curve, and
/// normalized residuals (`W3`).
fn draw_miloushev_plot(ui: &mut egui::Ui, m: &MiloushevFitResult, log_y_pref: Option<bool>) {
    let accepted: Vec<(f64, f64, f64)> = m
        .points
        .iter()
        .filter(|p| p.accepted)
        .filter_map(|p| Some((p.t_mix_s, p.x_obs?, p.x_err?)))
        .collect();
    if accepted.is_empty() {
        return;
    }
    let t_max = accepted.iter().map(|&(t, _, _)| t).fold(0.05_f64, f64::max);
    let prod = m.product_rate_s2.value;
    let d = m.effective_d_s_inv.value;
    let has_non_pos = accepted.iter().any(|&(_, x, _)| !x.is_finite() || x <= 0.0);
    let pos_min = accepted
        .iter()
        .filter_map(|&(_, x, _)| (x.is_finite() && x > 0.0).then_some(x))
        .fold(f64::INFINITY, f64::min);
    let pos_max = accepted
        .iter()
        .filter_map(|&(_, x, _)| (x.is_finite() && x > 0.0).then_some(x))
        .fold(0.0_f64, f64::max);
    let spans_decade = pos_min.is_finite() && pos_max > 10.0 * pos_min;
    let use_log = !has_non_pos && log_y_pref.unwrap_or(spans_decade);
    if log_y_pref == Some(true) && has_non_pos {
        ui.small("Non-positive X(T) point(s) present — falling back to linear scale.");
    }
    let y_max = accepted
        .iter()
        .map(|&(t, x, e)| {
            (x + e)
                .max(miloushev_x_from_product_and_d(prod, d, t))
                .abs()
        })
        .fold(0.05_f64, f64::max)
        * 1.15;
    let log_lo = if pos_min.is_finite() && pos_min > 0.0 {
        pos_min.max(1.0e-12).log10().floor()
    } else {
        -4.0
    };
    let log_hi = (y_max.max(1.0e-10)).log10().ceil().max(log_lo + 1.0);
    let curve_col = egui::Color32::from_rgb(100, 210, 255);
    let left_pad = 58.0_f32;
    let right_pad = 14.0_f32;
    let top_pad = 24.0_f32;
    let bot_pad = 30.0_f32;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 176.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let plot_w = (rect.width() - left_pad - right_pad).max(10.0);
    let plot_h = (rect.height() - top_pad - bot_pad).max(10.0);
    let x0 = rect.left() + left_pad;
    let y0 = rect.bottom() - bot_pad;
    let map = |t: f64, y: f64| -> egui::Pos2 {
        let nx = (t / t_max).clamp(0.0, 1.0) as f32;
        let ny = if use_log {
            let ly = y.max(10.0_f64.powf(log_lo)).log10();
            ((ly - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0) as f32
        } else {
            (y / y_max).clamp(0.0, 1.0) as f32
        };
        egui::pos2(x0 + nx * plot_w, y0 - ny * plot_h)
    };
    let axis_stroke = egui::Stroke::new(1.0, egui::Color32::from_gray(110));
    let tick_color = egui::Color32::from_gray(180);
    let font = egui::FontId::monospace(10.0);
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0 + plot_w, y0)],
        axis_stroke,
    );
    painter.line_segment(
        [egui::pos2(x0, y0), egui::pos2(x0, y0 - plot_h)],
        axis_stroke,
    );
    for frac in [0.0_f32, 0.5, 1.0] {
        let tx = x0 + frac * plot_w;
        painter.text(
            egui::pos2(tx, y0 + 4.0),
            egui::Align2::CENTER_TOP,
            format!("{:.2}", t_max * frac as f64),
            font.clone(),
            tick_color,
        );
    }
    if use_log {
        let lo_i = log_lo as i32;
        let hi_i = log_hi as i32;
        let step = ((hi_i - lo_i) / 4).max(1);
        let mut exp = lo_i;
        while exp <= hi_i {
            let v = 10.0_f64.powi(exp);
            let py = map(0.0, v).y;
            painter.text(
                egui::pos2(x0 - 5.0, py),
                egui::Align2::RIGHT_CENTER,
                format!("1e{exp}"),
                font.clone(),
                tick_color,
            );
            exp += step;
        }
    } else {
        for frac in [0.0_f32, 0.5, 1.0] {
            let ty = y0 - frac * plot_h;
            painter.text(
                egui::pos2(x0 - 5.0, ty),
                egui::Align2::RIGHT_CENTER,
                fmt_sig(y_max * frac as f64),
                font.clone(),
                tick_color,
            );
        }
    }
    painter.text(
        egui::pos2(x0 + plot_w * 0.5, rect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "T_mix (s)",
        font.clone(),
        tick_color,
    );
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        if use_log {
            "log10 X(T)"
        } else {
            "Miloushev X(T)"
        },
        font.clone(),
        tick_color,
    );
    let pts: Vec<egui::Pos2> = (0..=48)
        .filter_map(|s| {
            let t = t_max * s as f64 / 48.0;
            let val = miloushev_x_from_product_and_d(prod, d, t);
            if use_log && val < 10.0_f64.powf(log_lo) {
                None
            } else {
                Some(map(t, val))
            }
        })
        .collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6, curve_col)));
    }
    for &(t, x_obs, x_err) in &accepted {
        let lo_val = if use_log {
            (x_obs - x_err).max(10.0_f64.powf(log_lo))
        } else {
            (x_obs - x_err).max(0.0)
        };
        let p_lo = map(t, lo_val);
        let p_hi = map(t, x_obs + x_err);
        painter.line_segment([p_lo, p_hi], egui::Stroke::new(1.1, egui::Color32::WHITE));
        painter.circle_filled(map(t, x_obs), 3.0, curve_col);
    }
    // Residuals strip.
    let (rrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(300.0), 62.0),
        egui::Sense::hover(),
    );
    let rp = ui.painter_at(rrect);
    rp.rect_filled(rrect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let r_plot_w = (rrect.width() - left_pad - right_pad).max(10.0);
    let mid_y = rrect.top() + (rrect.height() - 18.0) * 0.5;
    let half_h = ((rrect.height() - 24.0) * 0.45).max(8.0);
    rp.line_segment(
        [egui::pos2(x0, mid_y), egui::pos2(x0 + r_plot_w, mid_y)],
        egui::Stroke::new(1.0, egui::Color32::DARK_GRAY),
    );
    rp.text(
        egui::pos2(x0 + r_plot_w * 0.5, rrect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "Residual (z = (X - X_fit) / sigma_X) vs T_mix (s)",
        font,
        tick_color,
    );
    for &(t, x_obs, x_err) in &accepted {
        let raw_z = (x_obs - miloushev_x_from_product_and_d(prod, d, t)) / x_err.max(1.0e-12);
        let z = raw_z.clamp(-4.0, 4.0);
        let nx = (t / t_max).clamp(0.0, 1.0) as f32;
        let x = x0 + nx * r_plot_w;
        let y = mid_y - (z as f32 / 4.0) * half_h;
        rp.circle_filled(egui::pos2(x, y), 2.5, curve_col);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_zz_exchange_preserves_warnings_and_eta_assumption() {
        let mut st = ZzExchangePanelState::new();
        st.table_text = "\
residue,t_mix,I_AA,I_BB,I_AB,I_BA,sigma
G1,0.02,0.72,0.24,0.015,0.015,0.002
G1,0.08,0.61,0.20,0.050,0.048,0.002
G1,0.20,0.45,0.15,0.090,0.088,0.002
G1,0.45,0.26,0.09,0.105,0.102,0.002
G1,0.90,0.10,0.04,0.068,0.065,0.002
G1,100,0.001,0.001,0.001,0.001,0.002
"
        .to_string();
        st.eta_mode = ZzGuiEtaMode::RatioSharedR1;
        st.parse_table();
        assert!(st
            .parser_warnings
            .iter()
            .any(|w| w.contains("unitless mixing-time")));
        assert!(
            st.links.is_empty(),
            "Z12: must not invent fake peak coordinates"
        );
        st.fit_selected();
        let fit = st.last_two_state.clone().expect("fit should succeed");
        assert!(fit.eta_assumption.contains("shared_r1"));
        assert!(!st.single_results_stale());

        // Z13: changing eta_mode marks results stale.
        st.eta_mode = ZzGuiEtaMode::Unit;
        assert!(st.single_results_stale());

        // Z13: failed parse clears previous data and results.
        st.table_text = "bad_header,x\n1,2\n".to_string();
        st.parse_table();
        assert!(st.last_error.is_some());
        assert!(st.datasets.is_empty());
        assert!(st.last_two_state.is_none());
    }

    #[test]
    fn gui_zz_exchange_demo_is_noisy_and_global_fits() {
        let mut st = ZzExchangePanelState::new();
        st.load_synthetic_demo();
        assert_eq!(st.datasets.len(), 2);
        assert!(st.links.is_empty(), "Z12: demo table has no 2D planes");
        st.fit_selected();
        let r = st.last_two_state.as_ref().expect("demo fit should succeed");
        assert!(
            r.chi2_red > 0.1,
            "Z14: synthetic demo should include realistic noise (got chi2/dof={})",
            r.chi2_red
        );
        // Z10: selecting second residue works and marks single result stale until re-fit.
        st.selected_idx = 1;
        assert!(st.single_results_stale());
        st.fit_selected();
        assert_eq!(st.last_two_state.as_ref().unwrap().residue, "L24");
        // Z11: global fit produces global product rate estimate.
        st.fit_global();
        let g = st.last_global.as_ref().expect("global fit should succeed");
        assert!(g.product_rate_global.is_some());
    }

    #[test]
    fn gui_zz_exchange_y2_plot_dataset_locked_and_y3_global_disabled_non_two_state() {
        let mut st = ZzExchangePanelState::new();
        st.load_synthetic_demo();
        st.selected_idx = 0;
        st.fit_selected();
        assert_eq!(st.last_two_state.as_ref().unwrap().residue, "G12");
        assert_eq!(
            st.last_two_state_dataset.as_ref().unwrap().residue,
            "G12",
            "Y2: fitted dataset must match G12"
        );
        // Switching dropdown to L24 without re-fitting must keep plotted dataset locked to G12.
        st.selected_idx = 1;
        assert!(st.single_results_stale());
        assert_eq!(
            st.last_two_state_dataset.as_ref().unwrap().residue,
            "G12",
            "Y2: must never mix L24 observations with G12 curve"
        );
        // Y3: Global fit refuses non-2-state models cleanly.
        st.model = ZzGuiModel::TrosyFourOp;
        st.fit_global();
        assert!(st.last_error.as_deref().unwrap_or("").contains("2-state"));
        assert!(st.last_global.is_none());
    }
}
