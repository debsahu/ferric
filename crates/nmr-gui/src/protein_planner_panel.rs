//! Interactive Day-1 Unknown-Protein Starting-Point Planner & `POTENCI`/Hybrid Studio
//! (`T34.5`, native desktop & `wasm32-unknown-unknown`).
//!
//! # Clean-Room Provenance
//! Original clean-room human-computer interaction and plotting layer built strictly on
//! `eframe::egui`, `nmr_core::starting_point_planner`, and `nmr_core::potenci`:
//! - Wishart, D. S., Bigam, C. G., Holm, A., Hodges, R. S. & Sykes, B. D. (*J. Biomol. NMR*
//!   **1995**, 5, 67–81) — baseline random-coil chemical shifts.
//! - Tamiola, K., Acar, B. & Mulder, F. A. A. (*J. Am. Chem. Soc.* **2010**, 132, 18000–18003) —
//!   `ncIDP` backbone random-coil table.
//! - Nielsen, J. T. & Mulder, F. A. A. (*J. Biomol. NMR* **2018**, 70, 141–165) & Kjaergaard, M.,
//!   Brander, S. & Poulsen, F. M. (*J. Biomol. NMR* **2011**, 49, 139–149) — `POTENCI` pH,
//!   temperature, ionic-strength, and neighbor corrections.
//! - Platzer, G., Okon, M. & McIntosh, L. P. (*J. Biomol. NMR* **2014**, 60, 109–129) — ionizable
//!   sidechain `pKa` values.
//! - Bermel, W., Bertini, I., Felli, I. C., Lee, Y.-M., Luchinat, C. & Pierattelli, R.
//!   (*J. Am. Chem. Soc.* **2006**, 128, 3918–3919) — proline-inclusive `13C`-detected `CON`.
//! - Tugarinov, V., Hwang, P. M., Ollerenshaw, J. E. & Kay, L. E. (*J. Am. Chem. Soc.* **2003**,
//!   125, 10420–10428) — `ILVMAT` `13C`-methyl TROSY at high molecular weight.
//! - Kyte, J. & Doolittle, R. F. (*J. Mol. Biol.* **1982**, 157, 105–132) & Uversky, V. N.,
//!   Gillespie, J. R. & Fink, A. L. (*Proteins* **2000**, 41, 415–427) — sequence-only
//!   charge-hydropathy disorder boundary.

use std::f32::consts::TAU;

use eframe::egui;
use nmr_core::potenci::{predict_potenci_coil_shifts, PotenciConditions, PotenciResidueShifts};
use nmr_core::starting_point_planner::{
    build_starting_point_plan, export_plan_ferric_json, PlannerInput, PlannerLabeling,
    PlannerRegime, StartingPointPlan, VirtualPeakEllipse,
};

use crate::workbench_mode::{TYPE_BODY_PX, TYPE_CAPTION_PX, TYPE_HEADER_PX};

/// Public UniProt / synthetic reference sequences for 1-click planner presets.
pub const PRESET_UBIQUITIN_SEQ: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
pub const PRESET_BETA_SYNUCLEIN_SEQ: &str = "\
MDVFMKGLSMAKEGVVAAAEKTKQGVTEAAEKTKEGVLYVGSKTREGVVQGVASVAEKTK\
EQASHLGGAVFSGAGNIAAATGLVKREEFPTDLKPEEVAQEAAEEPLIEPLMEPEGESYE\
DPPQEEYQEYEPEA";
pub const PRESET_ALPHA_SYNUCLEIN_SEQ: &str = "\
MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK\
EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDP\
DNEAYEMPSEEGYQDYEPEA";
pub const PRESET_PROLINE_RICH_IDP_SEQ: &str =
    "MGPAPPGPPSGAPAPQTPGPAGPPTSPGPAQPPGPSGPAPQTPPGPGSAPGP";

/// Built-in 1-click protein presets covering all four `PlannerRegime` outcomes plus the
/// canonical α-synuclein Uversky borderline case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlannerPreset {
    Ubiquitin76,
    BetaSynuclein,
    AlphaSynuclein140,
    ProlineRichIdp,
    MethylTrosy45kDa,
}

impl PlannerPreset {
    pub const ALL: [Self; 5] = [
        Self::Ubiquitin76,
        Self::BetaSynuclein,
        Self::AlphaSynuclein140,
        Self::ProlineRichIdp,
        Self::MethylTrosy45kDa,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Ubiquitin76 => "Ubiquitin (76 aa)",
            Self::BetaSynuclein => "beta-Synuclein (134 aa)",
            Self::AlphaSynuclein140 => "alpha-Synuclein (1-140)",
            Self::ProlineRichIdp => "Proline-Rich IDP",
            Self::MethylTrosy45kDa => "Methyl-TROSY (76 aa, 45 kDa override)",
        }
    }
}

/// Selectable 2D virtual cross-peak plane rendered in the scatter plot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VirtualPlaneKind {
    #[default]
    Hsqc15N,
    Con13C,
    MethylHmqc13C,
}

impl VirtualPlaneKind {
    pub const ALL: [Self; 3] = [Self::Hsqc15N, Self::Con13C, Self::MethylHmqc13C];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hsqc15N => "15N-HSQC",
            Self::Con13C => "13C-CON",
            Self::MethylHmqc13C => "13C-Methyl HMQC",
        }
    }
}

/// Actions emitted by [`render_protein_planner_panel`] to the host shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProteinPlannerAction {
    /// Emitted when the user requests exporting the current `.ferric` plan JSON in memory.
    ExportedPlanJson { filename: String, content: String },
    /// Emitted when a preset is loaded.
    LoadedPreset(&'static str),
}

/// Interactive state for the Day-1 Unknown-Protein Starting-Point Planner Studio.
#[derive(Clone, Debug)]
pub struct ProteinPlannerPanelState {
    pub protein_name: String,
    pub sequence_text: String,
    pub ph: f64,
    pub temperature_k: f64,
    pub ionic_strength_m: f64,
    pub field_mhz: f64,
    pub labeling: PlannerLabeling,
    pub use_mw_override: bool,
    pub molecular_weight_kda: f64,
    pub use_uniform_plddt: bool,
    pub uniform_plddt: f64,
    pub active_plane: VirtualPlaneKind,
    pub show_json_preview: bool,
    pub show_potenci_preview: bool,
    pub plan: Option<StartingPointPlan>,
    pub potenci_preview: Vec<PotenciResidueShifts>,
    pub exported_json: Option<String>,
    pub last_error: Option<String>,
    pub status_message: String,
}

impl Default for ProteinPlannerPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ProteinPlannerPanelState {
    /// Create a new planner panel initialized to the Ubiquitin 76 aa preset.
    pub fn new() -> Self {
        let mut st = Self {
            protein_name: "Ubiquitin_76".to_string(),
            sequence_text: PRESET_UBIQUITIN_SEQ.to_string(),
            ph: 6.5,
            temperature_k: 298.15,
            ionic_strength_m: 0.10,
            field_mhz: 600.0,
            labeling: PlannerLabeling::Uniform15N13C,
            use_mw_override: false,
            molecular_weight_kda: 8.6,
            use_uniform_plddt: false,
            uniform_plddt: 88.0,
            active_plane: VirtualPlaneKind::Hsqc15N,
            show_json_preview: false,
            show_potenci_preview: false,
            plan: None,
            potenci_preview: Vec::new(),
            exported_json: None,
            last_error: None,
            status_message: "Ready".to_string(),
        };
        let _ = st.recompute();
        st
    }

    /// Apply one of the built-in presets and recompute the starting-point plan.
    pub fn load_preset(&mut self, preset: PlannerPreset) -> Result<(), String> {
        self.use_mw_override = false;
        self.use_uniform_plddt = false;
        self.labeling = PlannerLabeling::Uniform15N13C;
        self.ph = 6.5;
        self.temperature_k = 298.15;
        self.ionic_strength_m = 0.10;
        self.field_mhz = 600.0;

        match preset {
            PlannerPreset::Ubiquitin76 => {
                self.protein_name = "Ubiquitin_76".to_string();
                self.sequence_text = format!(">Ubiquitin_76\n{PRESET_UBIQUITIN_SEQ}");
                self.molecular_weight_kda = 8.6;
                self.uniform_plddt = 92.0;
                self.active_plane = VirtualPlaneKind::Hsqc15N;
            }
            PlannerPreset::BetaSynuclein => {
                self.protein_name = "BetaSynuclein_Q16143".to_string();
                self.sequence_text =
                    format!(">sp|Q16143|SYUB_HUMAN beta-synuclein\n{PRESET_BETA_SYNUCLEIN_SEQ}");
                self.uniform_plddt = 42.0;
                self.active_plane = VirtualPlaneKind::Hsqc15N;
            }
            PlannerPreset::AlphaSynuclein140 => {
                self.protein_name = "AlphaSynuclein_P37840".to_string();
                self.sequence_text =
                    format!(">sp|P37840|SYUA_HUMAN alpha-synuclein\n{PRESET_ALPHA_SYNUCLEIN_SEQ}");
                self.uniform_plddt = 45.0;
                self.active_plane = VirtualPlaneKind::Hsqc15N;
            }
            PlannerPreset::ProlineRichIdp => {
                self.protein_name = "ProlineRichIDP".to_string();
                self.sequence_text = format!(">ProlineRichIDP\n{PRESET_PROLINE_RICH_IDP_SEQ}");
                self.labeling = PlannerLabeling::C13DetectedIdp;
                self.uniform_plddt = 40.0;
                self.active_plane = VirtualPlaneKind::Con13C;
            }
            PlannerPreset::MethylTrosy45kDa => {
                self.protein_name = "Synthetic_45kDa_MW_Override_Ubq76".to_string();
                self.sequence_text =
                    format!(">Synthetic_45kDa_MW_Override_Ubq76\n{PRESET_UBIQUITIN_SEQ}");
                self.labeling = PlannerLabeling::MethylIlvmat13C;
                self.use_mw_override = true;
                self.molecular_weight_kda = 45.0;
                self.field_mhz = 800.0;
                self.uniform_plddt = 90.0;
                self.active_plane = VirtualPlaneKind::MethylHmqc13C;
            }
        }
        self.recompute()
    }

    /// Strip FASTA header lines (`>...`) while preserving all sequence characters verbatim so
    /// invalid letters (`X`, `U`, `*`, digits) trigger clean fail-closed errors in `nmr_core`.
    pub fn extract_sequence_body(&self) -> String {
        let mut out = String::with_capacity(self.sequence_text.len());
        for line in self.sequence_text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('>') || trimmed.starts_with(';') {
                continue;
            }
            out.push_str(trimmed);
        }
        out
    }

    /// Build the [`PlannerInput`] corresponding to the current UI controls.
    pub fn build_input(&self) -> Result<PlannerInput, String> {
        let seq = self.extract_sequence_body();
        let cleaned_len = seq.chars().filter(|c| !c.is_ascii_whitespace()).count();
        let plddt = if self.use_uniform_plddt && cleaned_len > 0 {
            Some(vec![self.uniform_plddt; cleaned_len])
        } else {
            None
        };
        Ok(PlannerInput {
            protein_name: self.protein_name.clone(),
            sequence: seq,
            ph: self.ph,
            temperature_k: self.temperature_k,
            ionic_strength_m: self.ionic_strength_m,
            field_mhz: self.field_mhz,
            labeling: self.labeling,
            molecular_weight_kda: self.use_mw_override.then_some(self.molecular_weight_kda),
            plddt,
        })
    }

    /// Validate input and recompute the starting-point plan, `POTENCI` preview, and `.ferric` JSON.
    pub fn recompute(&mut self) -> Result<(), String> {
        let input = match self.build_input() {
            Ok(i) => i,
            Err(e) => {
                self.plan = None;
                self.potenci_preview.clear();
                self.exported_json = None;
                self.last_error = Some(e.clone());
                self.status_message = "Input error".to_string();
                return Err(e);
            }
        };

        let plan = match build_starting_point_plan(&input) {
            Ok(p) => p,
            Err(e) => {
                self.plan = None;
                self.potenci_preview.clear();
                self.exported_json = None;
                self.last_error = Some(e.clone());
                self.status_message = "Invalid planner input".to_string();
                return Err(e);
            }
        };

        let json = match export_plan_ferric_json(&plan) {
            Ok(j) => j,
            Err(e) => {
                self.plan = None;
                self.potenci_preview.clear();
                self.exported_json = None;
                self.last_error = Some(e.clone());
                self.status_message = "JSON export error".to_string();
                return Err(e);
            }
        };

        let cond = PotenciConditions {
            ph: input.ph,
            temperature_k: input.temperature_k,
            ionic_strength_m: input.ionic_strength_m,
        };
        let potenci_rows = predict_potenci_coil_shifts(&input.sequence, &cond).unwrap_or_default();

        self.status_message = format!(
            "Planned {} ({} aa, ~{:.1} kDa): {} | crowding {:.2} | {} anchors",
            plan.protein_name,
            plan.residue_count,
            plan.estimated_mw_kda,
            regime_label(plan.regime),
            plan.crowding_index,
            plan.anchor_seed_indices.len()
        );
        self.plan = Some(plan);
        self.potenci_preview = potenci_rows;
        self.exported_json = Some(json);
        self.last_error = None;
        Ok(())
    }

    /// Return the active virtual cross-peak plane slice from the computed plan.
    pub fn active_peaks(&self) -> &[VirtualPeakEllipse] {
        let Some(plan) = self.plan.as_ref() else {
            return &[];
        };
        match self.active_plane {
            VirtualPlaneKind::Hsqc15N => &plan.virtual_hsqc,
            VirtualPlaneKind::Con13C => &plan.virtual_con,
            VirtualPlaneKind::MethylHmqc13C => &plan.virtual_methyl,
        }
    }
}

/// Human-readable label for [`PlannerRegime`].
pub const fn regime_label(regime: PlannerRegime) -> &'static str {
    match regime {
        PlannerRegime::GlobularTripleRes => "Globular Triple-Resonance",
        PlannerRegime::HighProlineIdp13C => "High-Proline IDP (13C-Detected)",
        PlannerRegime::IntrinsicallyDisorderedHn => "IDP (HN-Detected)",
        PlannerRegime::LargeSupramolecularMethyl => "Large Complex (Methyl-TROSY)",
    }
}

/// Human-readable label for [`PlannerLabeling`].
pub const fn labeling_label(labeling: PlannerLabeling) -> &'static str {
    match labeling {
        PlannerLabeling::Uniform15N13C => "Uniform 15N/13C",
        PlannerLabeling::Perdeuterated2H15N13C => "Perdeuterated 2H/15N/13C",
        PlannerLabeling::MethylIlvmat13C => "ILVMAT 13C-Methyl",
        PlannerLabeling::C13DetectedIdp => "13C-Detected IDP",
    }
}

fn regime_colors(regime: PlannerRegime) -> (egui::Color32, egui::Color32) {
    match regime {
        PlannerRegime::GlobularTripleRes => (
            egui::Color32::from_rgb(16, 56, 40),
            egui::Color32::from_rgb(110, 231, 183),
        ),
        PlannerRegime::HighProlineIdp13C => (
            egui::Color32::from_rgb(76, 40, 14),
            egui::Color32::from_rgb(253, 186, 116),
        ),
        PlannerRegime::IntrinsicallyDisorderedHn => (
            egui::Color32::from_rgb(20, 48, 78),
            egui::Color32::from_rgb(125, 211, 252),
        ),
        PlannerRegime::LargeSupramolecularMethyl => (
            egui::Color32::from_rgb(56, 28, 78),
            egui::Color32::from_rgb(216, 180, 254),
        ),
    }
}

fn safe_export_filename(name: &str) -> String {
    let base: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = base.trim_matches('_');
    if trimmed.is_empty() {
        "starting_point_plan.ferric.json".to_string()
    } else {
        format!("{trimmed}.ferric.json")
    }
}

/// Render the Day-1 Unknown-Protein Starting-Point Planner & `POTENCI` Studio.
pub fn render_protein_planner_panel(
    ui: &mut egui::Ui,
    state: &mut ProteinPlannerPanelState,
) -> Vec<ProteinPlannerAction> {
    let mut actions = Vec::new();
    let card_bg = egui::Color32::from_rgb(20, 28, 42);
    let plot_bg = egui::Color32::from_rgb(12, 18, 28);
    let border = egui::Color32::from_rgb(64, 82, 108);
    let text_primary = egui::Color32::from_rgb(241, 245, 249);
    let text_muted = egui::Color32::from_rgb(148, 163, 184);
    let accent = egui::Color32::from_rgb(56, 189, 248);

    egui::ScrollArea::vertical()
        .id_salt("protein_planner_studio_scroll")
        .show(ui, |ui| {
            // Header & presets
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("Protein Starting-Point Planner & POTENCI Studio")
                        .size(TYPE_HEADER_PX)
                        .strong()
                        .color(text_primary),
                );
                if let Some(plan) = state.plan.as_ref() {
                    let (bg, fg) = regime_colors(plan.regime);
                    badge(ui, regime_label(plan.regime), bg, fg);
                }
            });
            ui.label(
                egui::RichText::new(
                    "Predict assignment regime, Uversky (2000) charge-hydropathy boundary, virtual 2D peak crowding (+/-1 sigma ellipses), anchor seeds, and recommended experiment suite.",
                )
                .size(TYPE_CAPTION_PX)
                .color(text_muted),
            );
            ui.add_space(6.0);

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("Presets:")
                        .size(TYPE_CAPTION_PX)
                        .strong()
                        .color(text_muted),
                );
                for preset in PlannerPreset::ALL {
                    if ui
                        .button(egui::RichText::new(preset.label()).size(TYPE_CAPTION_PX))
                        .clicked()
                    {
                        let _ = state.load_preset(preset);
                        actions.push(ProteinPlannerAction::LoadedPreset(preset.label()));
                    }
                }
            });

            ui.add_space(6.0);

            // Input controls card
            let mut dirty = false;
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new("Name:").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut state.protein_name)
                                    .desired_width(180.0)
                                    .font(egui::FontId::proportional(TYPE_BODY_PX)),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        ui.label(egui::RichText::new("Labeling:").size(TYPE_CAPTION_PX));
                        egui::ComboBox::from_id_salt("planner_labeling_combo")
                            .selected_text(
                                egui::RichText::new(labeling_label(state.labeling))
                                    .size(TYPE_CAPTION_PX),
                            )
                            .show_ui(ui, |ui| {
                                for lbl in [
                                    PlannerLabeling::Uniform15N13C,
                                    PlannerLabeling::Perdeuterated2H15N13C,
                                    PlannerLabeling::MethylIlvmat13C,
                                    PlannerLabeling::C13DetectedIdp,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut state.labeling,
                                            lbl,
                                            egui::RichText::new(labeling_label(lbl))
                                                .size(TYPE_CAPTION_PX),
                                        )
                                        .changed()
                                    {
                                        dirty = true;
                                    }
                                }
                            });
                    });

                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("FASTA / Amino-Acid Sequence (standard 20 aa; '>' header lines stripped):")
                            .size(TYPE_CAPTION_PX)
                            .color(text_muted),
                    );
                    if ui
                        .add(
                            egui::TextEdit::multiline(&mut state.sequence_text)
                                .font(egui::FontId::monospace(TYPE_CAPTION_PX))
                                .desired_width(f32::INFINITY)
                                .desired_rows(3),
                        )
                        .changed()
                    {
                        dirty = true;
                    }

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new("pH:").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::Slider::new(&mut state.ph, 2.0..=11.0)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        ui.label(egui::RichText::new("Temp (K):").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::Slider::new(&mut state.temperature_k, 273.15..=333.15)
                                    .fixed_decimals(1),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        ui.label(egui::RichText::new("Ionic I (M):").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::Slider::new(&mut state.ionic_strength_m, 0.0..=1.0)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        ui.label(egui::RichText::new("Field (MHz):").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::DragValue::new(&mut state.field_mhz)
                                    .range(300.0..=1200.0)
                                    .speed(10.0)
                                    .suffix(" MHz"),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                    });

                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(
                                &mut state.use_uniform_plddt,
                                egui::RichText::new("Supply uniform pLDDT").size(TYPE_CAPTION_PX),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        if state.use_uniform_plddt
                            && ui
                                .add(
                                    egui::Slider::new(&mut state.uniform_plddt, 0.0..=100.0)
                                        .fixed_decimals(1)
                                        .text("pLDDT"),
                                )
                                .changed()
                        {
                            dirty = true;
                        }
                        ui.separator();
                        if ui
                            .checkbox(
                                &mut state.use_mw_override,
                                egui::RichText::new("Override MW (kDa)").size(TYPE_CAPTION_PX),
                            )
                            .changed()
                        {
                            dirty = true;
                        }
                        if state.use_mw_override
                            && ui
                                .add(
                                    egui::DragValue::new(&mut state.molecular_weight_kda)
                                        .range(1.0..=500.0)
                                        .speed(1.0)
                                        .suffix(" kDa"),
                                )
                                .changed()
                        {
                            dirty = true;
                        }
                        if ui
                            .button(
                                egui::RichText::new("Recompute Plan")
                                    .size(TYPE_CAPTION_PX)
                                    .strong(),
                            )
                            .clicked()
                        {
                            dirty = true;
                        }
                    });
                });

            if dirty {
                let _ = state.recompute();
            }

            ui.add_space(6.0);

            if let Some(err) = state.last_error.as_deref() {
                error_banner(ui, &format!("PLANNER VALIDATION ERROR: {err}"));
                return;
            }

            let Some(plan) = state.plan.clone() else {
                return;
            };

            // Summary metrics strip
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        metric_pill(ui, "Residues", &plan.residue_count.to_string(), border, text_muted, text_primary);
                        metric_pill(ui, "Est. MW", &format!("{:.1} kDa", plan.estimated_mw_kda), border, text_muted, text_primary);
                        metric_pill(ui, "Proline", &format!("{:.1}%", 100.0 * plan.proline_fraction), border, text_muted, text_primary);
                        metric_pill(ui, "Glycine", &format!("{:.1}%", 100.0 * plan.glycine_fraction), border, text_muted, text_primary);
                        metric_pill(ui, "Crowding", &format!("{:.3}", plan.crowding_index), border, text_muted, accent);
                        metric_pill(ui, "Anchors", &plan.anchor_seed_indices.len().to_string(), border, text_muted, text_primary);
                        metric_pill(ui, "HSQC / CON / Methyl", &format!("{} / {} / {}", plan.virtual_hsqc.len(), plan.virtual_con.len(), plan.virtual_methyl.len()), border, text_muted, text_primary);
                    });
                });

            ui.add_space(6.0);

            // Uversky / scientific diagnostics card
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Uversky Charge-Hydropathy & Scientific Diagnostics")
                            .size(TYPE_BODY_PX)
                            .strong()
                            .color(text_primary),
                    );
                    ui.add_space(2.0);
                    for note in &plan.diagnostics {
                        let lower = note.to_ascii_lowercase();
                        let col = if lower.contains("borderline") || lower.contains("alert") {
                            egui::Color32::from_rgb(252, 211, 77)
                        } else {
                            text_primary
                        };
                        ui.label(egui::RichText::new(format!("- {note}")).size(TYPE_CAPTION_PX).color(col));
                    }
                });

            ui.add_space(6.0);

            // Virtual 2D scatter plot with +-1 sigma ellipses
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new("Virtual 2D Spectrum & +/-1 sigma Uncertainty Ellipses")
                                .size(TYPE_BODY_PX)
                                .strong()
                                .color(text_primary),
                        );
                        ui.separator();
                        for plane in VirtualPlaneKind::ALL {
                            ui.selectable_value(
                                &mut state.active_plane,
                                plane,
                                egui::RichText::new(plane.label()).size(TYPE_CAPTION_PX),
                            );
                        }
                    });
                    ui.add_space(4.0);
                    let peaks = match state.active_plane {
                        VirtualPlaneKind::Hsqc15N => &plan.virtual_hsqc,
                        VirtualPlaneKind::Con13C => &plan.virtual_con,
                        VirtualPlaneKind::MethylHmqc13C => &plan.virtual_methyl,
                    };
                    paint_virtual_plane_scatter(ui, state.active_plane, peaks, plot_bg, border, text_muted);
                });

            ui.add_space(6.0);

            // Anchor seeds table + recommended experiments side-by-side
            ui.columns(2, |cols| {
                egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(&mut cols[0], |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "Top Anchor Seeds ({})",
                                plan.anchor_seed_indices.len()
                            ))
                            .size(TYPE_BODY_PX)
                            .strong()
                            .color(text_primary),
                        );
                        ui.add_space(3.0);
                        egui::Grid::new("planner_anchor_seeds_grid")
                            .striped(true)
                            .spacing([10.0, 3.0])
                            .show(ui, |ui| {
                                ui.label(egui::RichText::new("Res").size(TYPE_CAPTION_PX).strong());
                                ui.label(egui::RichText::new("AA").size(TYPE_CAPTION_PX).strong());
                                ui.label(egui::RichText::new("F2 (ppm)").size(TYPE_CAPTION_PX).strong());
                                ui.label(egui::RichText::new("F1 (ppm)").size(TYPE_CAPTION_PX).strong());
                                ui.label(egui::RichText::new("Crowding").size(TYPE_CAPTION_PX).strong());
                                ui.end_row();

                                let primary = match plan.regime {
                                    PlannerRegime::HighProlineIdp13C if !plan.virtual_con.is_empty() => &plan.virtual_con,
                                    PlannerRegime::LargeSupramolecularMethyl if !plan.virtual_methyl.is_empty() => &plan.virtual_methyl,
                                    _ => &plan.virtual_hsqc,
                                };
                                for &idx in &plan.anchor_seed_indices {
                                    if let Some(p) = primary.iter().find(|pk| pk.res_index == idx) {
                                        ui.label(egui::RichText::new(format!("{}", idx + 1)).size(TYPE_CAPTION_PX).monospace());
                                        ui.label(egui::RichText::new(p.aa.to_string()).size(TYPE_CAPTION_PX).strong());
                                        ui.label(egui::RichText::new(format!("{:.2}", p.f2_ppm)).size(TYPE_CAPTION_PX).monospace());
                                        ui.label(egui::RichText::new(format!("{:.2}", p.f1_ppm)).size(TYPE_CAPTION_PX).monospace());
                                        ui.label(egui::RichText::new(format!("{:.3}", p.crowding_score)).size(TYPE_CAPTION_PX).monospace());
                                        ui.end_row();
                                    }
                                }
                            });
                    });

                egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(&mut cols[1], |ui| {
                        ui.label(
                            egui::RichText::new("Recommended Experiment Suite")
                                .size(TYPE_BODY_PX)
                                .strong()
                                .color(text_primary),
                        );
                        ui.add_space(3.0);
                        for exp in &plan.recommended_experiments {
                            ui.horizontal_wrapped(|ui| {
                                badge(
                                    ui,
                                    &format!("P{}", exp.priority),
                                    egui::Color32::from_rgb(18, 44, 68),
                                    accent,
                                );
                                ui.label(
                                    egui::RichText::new(&exp.name)
                                        .size(TYPE_CAPTION_PX)
                                        .strong()
                                        .color(text_primary),
                                );
                            });
                            ui.label(
                                egui::RichText::new(&exp.rationale)
                                    .size(TYPE_CAPTION_PX)
                                    .color(text_muted),
                            );
                            ui.add_space(2.0);
                        }
                    });
            });

            ui.add_space(6.0);

            // POTENCI coil shifts & .ferric JSON preview/copy/export
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(
                            &mut state.show_potenci_preview,
                            egui::RichText::new("Show POTENCI Coil Shifts (first 16 res)").size(TYPE_CAPTION_PX),
                        );
                        ui.checkbox(
                            &mut state.show_json_preview,
                            egui::RichText::new("Show .ferric JSON Preview").size(TYPE_CAPTION_PX),
                        );
                        if let Some(json) = state.exported_json.as_ref() {
                            if ui
                                .button(egui::RichText::new("Copy .ferric JSON").size(TYPE_CAPTION_PX))
                                .clicked()
                            {
                                ui.ctx().copy_text(json.clone());
                                state.status_message = "Copied .ferric plan JSON to clipboard.".to_string();
                            }
                            if ui
                                .button(egui::RichText::new("Export .ferric JSON").size(TYPE_CAPTION_PX))
                                .clicked()
                            {
                                let filename = safe_export_filename(&plan.protein_name);
                                actions.push(ProteinPlannerAction::ExportedPlanJson {
                                    filename: filename.clone(),
                                    content: json.clone(),
                                });
                                state.status_message = format!("Prepared {filename} in memory.");
                            }
                        }
                    });

                    if state.show_potenci_preview && !state.potenci_preview.is_empty() {
                        ui.add_space(4.0);
                        egui::Grid::new("planner_potenci_grid")
                            .striped(true)
                            .spacing([10.0, 2.0])
                            .show(ui, |ui| {
                                for h in ["Res", "AA", "HN", "15N", "CA", "CB", "C'", "HA"] {
                                    ui.label(egui::RichText::new(h).size(TYPE_CAPTION_PX).strong());
                                }
                                ui.end_row();
                                for row in state.potenci_preview.iter().take(16) {
                                    ui.label(egui::RichText::new(format!("{}", row.res_index + 1)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(row.aa.to_string()).size(TYPE_CAPTION_PX));
                                    ui.label(egui::RichText::new(fmt_opt(row.hn, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(fmt_opt(row.n15, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(fmt_opt(row.ca, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(fmt_opt(row.cb, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(fmt_opt(row.c_prime, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.label(egui::RichText::new(fmt_opt(row.ha, 2)).size(TYPE_CAPTION_PX).monospace());
                                    ui.end_row();
                                }
                            });
                    }

                    if state.show_json_preview {
                        if let Some(json) = state.exported_json.as_ref() {
                            ui.add_space(4.0);
                            let mut preview = json.clone();
                            egui::ScrollArea::vertical()
                                .id_salt("planner_json_preview_scroll")
                                .max_height(180.0)
                                .show(ui, |ui| {
                                    ui.add_enabled(
                                        false,
                                        egui::TextEdit::multiline(&mut preview)
                                            .font(egui::FontId::monospace(TYPE_CAPTION_PX))
                                            .desired_width(f32::INFINITY)
                                            .desired_rows(8),
                                    );
                                });
                        }
                    }
                });
        });

    actions
}

fn fmt_opt(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.decimals$}"),
        _ => "--".to_string(),
    }
}

fn paint_virtual_plane_scatter(
    ui: &mut egui::Ui,
    plane: VirtualPlaneKind,
    peaks: &[VirtualPeakEllipse],
    bg: egui::Color32,
    border: egui::Color32,
    text_muted: egui::Color32,
) {
    let desired = egui::vec2(ui.available_width().max(260.0), 250.0);
    let (rect, _resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, bg);
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    if peaks.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No virtual cross-peaks predicted for this plane.",
            egui::FontId::proportional(TYPE_BODY_PX),
            text_muted,
        );
        return;
    }

    let (x_label, y_label, x_desc) = match plane {
        VirtualPlaneKind::Hsqc15N => ("1H^N (ppm)", "15N (ppm)", true),
        VirtualPlaneKind::Con13C => ("13C'(i-1) (ppm)", "15N(i) (ppm)", true),
        VirtualPlaneKind::MethylHmqc13C => ("1H methyl (ppm)", "13C methyl (ppm)", true),
    };

    let mut f2_min = f64::INFINITY;
    let mut f2_max = f64::NEG_INFINITY;
    let mut f1_min = f64::INFINITY;
    let mut f1_max = f64::NEG_INFINITY;
    for p in peaks {
        f2_min = f2_min.min(p.f2_ppm - 2.0 * p.f2_sigma_ppm);
        f2_max = f2_max.max(p.f2_ppm + 2.0 * p.f2_sigma_ppm);
        f1_min = f1_min.min(p.f1_ppm - 2.0 * p.f1_sigma_ppm);
        f1_max = f1_max.max(p.f1_ppm + 2.0 * p.f1_sigma_ppm);
    }
    let f2_pad = ((f2_max - f2_min) * 0.08).max(0.1);
    let f1_pad = ((f1_max - f1_min) * 0.08).max(0.5);
    f2_min -= f2_pad;
    f2_max += f2_pad;
    f1_min -= f1_pad;
    f1_max += f1_pad;

    let plot = rect.shrink2(egui::vec2(52.0, 26.0));
    let x_span = (f2_max - f2_min).max(1e-6);
    let y_span = (f1_max - f1_min).max(1e-6);

    let to_screen = |f2: f64, f1: f64| -> egui::Pos2 {
        let tx = if x_desc {
            (f2_max - f2) / x_span
        } else {
            (f2 - f2_min) / x_span
        };
        let ty = (f1 - f1_min) / y_span;
        egui::pos2(
            plot.left() + (tx as f32) * plot.width(),
            plot.top() + (ty as f32) * plot.height(),
        )
    };

    // Subtle 4x4 grid
    let grid_col = egui::Color32::from_rgba_unmultiplied(100, 116, 139, 55);
    for i in 0..=4 {
        let t = i as f32 / 4.0;
        let gx = plot.left() + t * plot.width();
        let gy = plot.top() + t * plot.height();
        painter.line_segment(
            [egui::pos2(gx, plot.top()), egui::pos2(gx, plot.bottom())],
            egui::Stroke::new(1.0, grid_col),
        );
        painter.line_segment(
            [egui::pos2(plot.left(), gy), egui::pos2(plot.right(), gy)],
            egui::Stroke::new(1.0, grid_col),
        );

        let xv = if x_desc {
            f2_max - (t as f64) * x_span
        } else {
            f2_min + (t as f64) * x_span
        };
        let yv = f1_min + (t as f64) * y_span;
        painter.text(
            egui::pos2(gx, plot.bottom() + 4.0),
            egui::Align2::CENTER_TOP,
            format!("{xv:.2}"),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            text_muted,
        );
        painter.text(
            egui::pos2(plot.left() - 6.0, gy),
            egui::Align2::RIGHT_CENTER,
            format!("{yv:.1}"),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            text_muted,
        );
    }

    // Draw +/-1 sigma ellipses & center dots
    let normal_stroke = egui::Color32::from_rgb(56, 189, 248);
    let anchor_stroke = egui::Color32::from_rgb(250, 204, 21);
    for p in peaks {
        let center = to_screen(p.f2_ppm, p.f1_ppm);
        let rx = ((p.f2_sigma_ppm / x_span) as f32 * plot.width()).max(2.0);
        let ry = ((p.f1_sigma_ppm / y_span) as f32 * plot.height()).max(2.0);
        let col = if p.is_anchor_seed {
            anchor_stroke
        } else {
            let crowd = p.crowding_score.clamp(0.0, 1.0) as f32;
            egui::Color32::from_rgb(
                (56.0 + 190.0 * crowd) as u8,
                (189.0 - 95.0 * crowd) as u8,
                (248.0 - 170.0 * crowd) as u8,
            )
        };
        let n_seg = 16usize;
        let pts: Vec<egui::Pos2> = (0..n_seg)
            .map(|k| {
                let ang = (k as f32 / n_seg as f32) * TAU;
                egui::pos2(center.x + rx * ang.cos(), center.y + ry * ang.sin())
            })
            .collect();
        painter.add(egui::Shape::closed_line(
            pts,
            egui::Stroke::new(if p.is_anchor_seed { 1.6 } else { 1.0 }, col),
        ));
        painter.circle_filled(center, if p.is_anchor_seed { 2.8 } else { 1.8 }, col);
    }

    // Legend & axis titles
    painter.text(
        egui::pos2(plot.center().x, rect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        x_label,
        egui::FontId::proportional(TYPE_CAPTION_PX),
        text_muted,
    );
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.top() + 6.0),
        egui::Align2::LEFT_TOP,
        y_label,
        egui::FontId::proportional(TYPE_CAPTION_PX),
        text_muted,
    );
    painter.text(
        egui::pos2(rect.right() - 8.0, rect.top() + 6.0),
        egui::Align2::RIGHT_TOP,
        "Gold: Anchor seed | Cyan->Red: Low->High crowding",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        normal_stroke,
    );
}

fn badge(ui: &mut egui::Ui, text: &str, bg: egui::Color32, fg: egui::Color32) {
    egui::Frame::NONE
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, fg))
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(TYPE_CAPTION_PX)
                    .strong()
                    .color(fg),
            );
        });
}

fn metric_pill(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    border: egui::Color32,
    text_muted: egui::Color32,
    text_primary: egui::Color32,
) {
    egui::Frame::NONE
        .stroke(egui::Stroke::new(1.0, border))
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{label}:"))
                        .size(TYPE_CAPTION_PX)
                        .color(text_muted),
                );
                ui.label(
                    egui::RichText::new(value)
                        .size(TYPE_CAPTION_PX)
                        .strong()
                        .monospace()
                        .color(text_primary),
                );
            });
        });
}

fn error_banner(ui: &mut egui::Ui, message: &str) {
    egui::Frame::NONE
        .fill(egui::Color32::from_rgb(76, 18, 26))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(252, 165, 165),
        ))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(message)
                    .size(TYPE_CAPTION_PX)
                    .strong()
                    .color(egui::Color32::from_rgb(252, 165, 165)),
            );
        });
}
