//! Interactive $^{15}\text{N}$ ZZ-Exchange / $z$-Exchange / EXSY Studio (`Spec 32` / `REQUEST_06`).
//!
//! Native desktop & `wasm32-unknown-unknown` clean panel built strictly on `eframe::egui` and
//! `nmr_core::zz_exchange`.
//!
//! Enforces:
//! - `X2`: Always calls `parse_zz_intensity_table_with_warnings` and displays parser warnings in a
//!   visible banner (never dropped).
//! - `X3`: Renders `eta_assumption` directly next to every fitted rate estimate.

use eframe::egui;
use nmr_core::zz_exchange::{
    fit_four_curve, fit_global_shared_rates, fit_miloushev_composite_ratio,
    fit_trosy_four_operator, parse_zz_intensity_table_with_warnings, predict_peak_intensity,
    EtaParameterization, GlobalZzFitResult, MiloushevFitResult, PeakObservationStatus,
    TrosyFourOpFitResult, ZzFitConfig, ZzPeakKind, ZzPeakLink, ZzPulseSequence, ZzResidueDataset,
    ZzResidueFitResult,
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

/// Persistent UI state for the interactive ZZ-exchange panel.
#[derive(Clone, Debug)]
pub struct ZzExchangePanelState {
    pub table_text: String,
    pub default_residue: String,
    pub pulse_sequence: ZzPulseSequence,
    pub model: ZzGuiModel,
    pub eta_mode: ZzGuiEtaMode,
    pub eta_ratio: f64,
    pub eta_ratio_sd: f64,
    pub per_state_trosy: bool,
    pub datasets: Vec<ZzResidueDataset>,
    pub selected_idx: usize,
    pub links: Vec<ZzPeakLink>,
    pub parser_warnings: Vec<String>,
    pub last_error: Option<String>,
    pub last_two_state: Option<ZzResidueFitResult>,
    pub last_trosy: Option<TrosyFourOpFitResult>,
    pub last_miloushev: Option<MiloushevFitResult>,
    pub last_global: Option<GlobalZzFitResult>,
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
            default_residue: "G1".to_string(),
            pulse_sequence: ZzPulseSequence::Conventional15N,
            model: ZzGuiModel::TwoState,
            eta_mode: ZzGuiEtaMode::Ratio,
            eta_ratio: 1.0,
            eta_ratio_sd: 0.0,
            per_state_trosy: false,
            datasets: Vec::new(),
            selected_idx: 0,
            links: Vec::new(),
            parser_warnings: Vec::new(),
            last_error: None,
            last_two_state: None,
            last_trosy: None,
            last_miloushev: None,
            last_global: None,
        }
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

    /// Parse `table_text`, preserving all parser warnings (`X2`).
    pub fn parse_table(&mut self) {
        self.last_error = None;
        self.parser_warnings.clear();
        match parse_zz_intensity_table_with_warnings(
            &self.table_text,
            &self.default_residue,
            self.pulse_sequence,
        ) {
            Ok((ds, warns)) => {
                self.links = ds
                    .iter()
                    .enumerate()
                    .map(|(i, d)| {
                        let h_a = 8.2 + 0.05 * i as f64;
                        let n_a = 118.0 + 0.3 * i as f64;
                        ZzPeakLink::new(d.residue.clone(), (h_a, n_a), (h_a + 0.35, n_a + 2.1))
                    })
                    .collect();
                self.datasets = ds;
                self.parser_warnings = warns;
                self.selected_idx = 0;
                self.last_two_state = None;
                self.last_trosy = None;
                self.last_miloushev = None;
                self.last_global = None;
            }
            Err(e) => {
                self.last_error = Some(e);
            }
        }
    }

    /// Load a built-in synthetic 2-residue demo dataset (clearly labeled synthetic).
    pub fn load_synthetic_demo(&mut self) {
        let mut rows = vec!["residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma".to_string()];
        let delays = [0.02, 0.06, 0.12, 0.22, 0.35, 0.55, 0.85, 1.25];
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
                rows.push(format!(
                    "{res},{t:.3},{:.5},{:.5},{:.5},{:.5},0.003",
                    v[0], v[1], v[2], v[3]
                ));
            }
        }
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
        match self.model {
            ZzGuiModel::TwoState => match fit_four_curve(&ds, &cfg) {
                Ok(r) => self.last_two_state = Some(r),
                Err(e) => self.last_error = Some(e),
            },
            ZzGuiModel::TrosyFourOp => {
                match fit_trosy_four_operator(&ds, &cfg, self.per_state_trosy) {
                    Ok(r) => self.last_trosy = Some(r),
                    Err(e) => self.last_error = Some(e),
                }
            }
            ZzGuiModel::Miloushev => {
                match fit_miloushev_composite_ratio(
                    &ds,
                    cfg.known_population_ratio_pb_over_pa,
                    cfg.max_iters,
                ) {
                    Ok(r) => self.last_miloushev = Some(r),
                    Err(e) => self.last_error = Some(e),
                }
            }
        }
    }

    pub fn fit_global(&mut self) {
        self.last_error = None;
        if self.datasets.len() < 2 {
            self.last_error = Some("Global fit requires at least 2 residues.".to_string());
            return;
        }
        match fit_global_shared_rates(&self.datasets, &self.config()) {
            Ok(g) => self.last_global = Some(g),
            Err(e) => self.last_error = Some(e),
        }
    }
}

/// Render the interactive ZZ-exchange panel.
pub fn render_zz_exchange_panel(ui: &mut egui::Ui, state: &mut ZzExchangePanelState) {
    ui.heading("15N ZZ-Exchange / z-Exchange / EXSY");
    ui.small(
        "Real-data validation (HoxD9 homeodomain-DNA, Sahu et al. 2007) awaits dataset provision; built-in demo is synthetic.",
    );
    ui.separator();

    ui.horizontal_wrapped(|ui| {
        if ui.button("Load Synthetic Demo").clicked() {
            state.load_synthetic_demo();
        }
        if ui.button("Parse Table").clicked() {
            state.parse_table();
        }
        if ui.button("Fit Selected").clicked() {
            state.fit_selected();
        }
        if ui.button("Global Fit").clicked() {
            state.fit_global();
        }
    });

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
                    .prefix("eta="),
            );
            ui.add(
                egui::DragValue::new(&mut state.eta_ratio_sd)
                    .speed(0.01)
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

    ui.collapsing("Intensity Table (CSV/TSV)", |ui| {
        ui.add(
            egui::TextEdit::multiline(&mut state.table_text)
                .desired_rows(6)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );
    });

    // Linked peaks editor (AA/BB -> suggested AB/BA + user overrides).
    if let Some(link) = state.links.get_mut(state.selected_idx) {
        ui.collapsing(format!("Linked Peaks ({})", link.residue), |ui| {
            ui.horizontal(|ui| {
                ui.label("AA (H,N):");
                ui.add(egui::DragValue::new(&mut link.aa_ppm.0).speed(0.01));
                ui.add(egui::DragValue::new(&mut link.aa_ppm.1).speed(0.05));
                ui.label("BB (H,N):");
                ui.add(egui::DragValue::new(&mut link.bb_ppm.0).speed(0.01));
                ui.add(egui::DragValue::new(&mut link.bb_ppm.1).speed(0.05));
            });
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
        });
    }

    // X3: Display eta_assumption directly next to fitted rates.
    if let Some(r) = &state.last_two_state {
        ui.separator();
        ui.label(format!(
            "2-State Fit ({}) — assumption: [{}]",
            r.residue, r.eta_assumption
        ));
        let fmt_r = |name: &str, opt: &Option<nmr_core::zz_exchange::ZzParamEstimate>| match opt {
            Some(e) => format!(
                "{name} = {:.4} ± {:.4} s^-1 [{:.4}, {:.4}] | assumption: {}",
                e.value, e.std_err, e.ci95_lo, e.ci95_hi, r.eta_assumption
            ),
            None => format!(
                "{name} = None (unidentifiable/censored) | assumption: {}",
                r.eta_assumption
            ),
        };
        ui.monospace(fmt_r("k_AB", &r.k_ab));
        ui.monospace(fmt_r("k_BA", &r.k_ba));
        if let Some(p) = r.product_rate_s2 {
            ui.monospace(format!(
                "k_AB*k_BA = {:.4} ± {:.4} s^-2 [{:.4}, {:.4}]",
                p.value, p.std_err, p.ci95_lo, p.ci95_hi
            ));
        }
        ui.small(format!(
            "chi2/dof = {:.2} (dof={}) | ci_reliable={}",
            r.chi2_red, r.dof, r.ci_reliable
        ));
        if let (Some(ds), Some(params)) = (state.datasets.get(state.selected_idx), r.params) {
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
        if let Some(e) = t.k_ab {
            ui.monospace(format!(
                "k_AB = {:.4} ± {:.4} s^-1 | assumption: {}",
                e.value, e.std_err, t.eta_assumption
            ));
        } else {
            ui.monospace(format!("k_AB = None | assumption: {}", t.eta_assumption));
        }
        if let Some(p) = t.product_rate_s2 {
            ui.monospace(format!(
                "k_AB*k_BA = {:.4} ± {:.4} s^-2",
                p.value, p.std_err
            ));
        }
        ui.small(format!(
            "chi2/dof = {:.2} | ci_reliable={}",
            t.chi2_red, t.ci_reliable
        ));
    }

    if let Some(m) = &state.last_miloushev {
        ui.separator();
        ui.monospace(format!(
            "Miloushev X(T) ({}): k_AB*k_BA = {:.4} ± {:.4} s^-2, D = {:.4} ± {:.4} s^-1",
            m.residue,
            m.product_rate_s2.value,
            m.product_rate_s2.std_err,
            m.effective_d_s_inv.value,
            m.effective_d_s_inv.std_err
        ));
    }

    if let Some(g) = &state.last_global {
        ui.separator();
        ui.label(format!(
            "Global Fit ({} residues) — assumption: [{}]",
            g.residue_names.len(),
            g.eta_assumption
        ));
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
        .fold(0.1_f64, f64::max);

    let colors = [
        egui::Color32::from_rgb(90, 185, 255),
        egui::Color32::from_rgb(120, 230, 150),
        egui::Color32::from_rgb(255, 165, 80),
        egui::Color32::from_rgb(235, 110, 160),
    ];

    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(260.0), 150.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let map = |t: f64, y: f64| -> egui::Pos2 {
        let nx = (t / t_max).clamp(0.0, 1.0) as f32;
        let ny = (y / (max_i * 1.1)).clamp(0.0, 1.0) as f32;
        egui::pos2(
            rect.left() + 8.0 + nx * (rect.width() - 16.0),
            rect.bottom() - 8.0 - ny * (rect.height() - 16.0),
        )
    };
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

    // Residuals strip.
    let (rrect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().max(260.0), 48.0),
        egui::Sense::hover(),
    );
    let rp = ui.painter_at(rrect);
    rp.rect_filled(rrect, 4.0, egui::Color32::from_rgb(20, 22, 28));
    let mid_y = rrect.center().y;
    rp.line_segment(
        [
            egui::pos2(rrect.left() + 8.0, mid_y),
            egui::pos2(rrect.right() - 8.0, mid_y),
        ],
        egui::Stroke::new(1.0, egui::Color32::DARK_GRAY),
    );
    for o in &ds.observations {
        if o.status != PeakObservationStatus::Observed {
            continue;
        }
        let z = ((o.intensity - predict_peak_intensity(params, o.kind, o.t_mix_s)) / o.sigma)
            .clamp(-4.0, 4.0);
        let nx = (o.t_mix_s / t_max).clamp(0.0, 1.0) as f32;
        let x = rrect.left() + 8.0 + nx * (rrect.width() - 16.0);
        let y = mid_y - (z as f32 / 4.0) * (rrect.height() * 0.4);
        rp.circle_filled(egui::pos2(x, y), 2.0, colors[o.kind as usize]);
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
        st.fit_selected();
        let fit = st.last_two_state.expect("fit should succeed");
        assert!(fit.eta_assumption.contains("shared_r1"));
    }
}
