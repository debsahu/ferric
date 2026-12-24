//! Interactive `BME`/MaxEnt IDP Ensemble Reweighting Studio
//! (`T34.4`, native desktop & `wasm32-unknown-unknown`).
//!
//! # Clean-Room Provenance
//! Original clean-room human-computer interaction and plotting layer built strictly on
//! `eframe::egui` and `nmr_core::ensemble_bme`:
//! - Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K. (*Methods Mol. Biol.* **2020**, 2112,
//!   219–240) — Bayesian/Maximum-Entropy (`BME`) ensemble reweighting.
//! - Hummer, G. & Köfinger, J. (*J. Chem. Phys.* **2015**, 143, 243150) — MaxEnt dual formulation.
//! - Kish, L. (*Survey Sampling*, Wiley **1965**) — effective sample size `phi_eff`.
//! - Hansen, P. C. (*SIAM Rev.* **1992**, 34, 561–580) — L-curve elbow selection.

use eframe::egui;
use nmr_core::ensemble_bme::{
    cross_validate_bme, run_bme_reweighting, select_bme_theta_lcurve, BmeConfig, BmeCvResult,
    BmeLCurveResult, BmeObservable, BmeObservableKind, BmeResult,
};
use serde_json::Value;

use crate::workbench_mode::{TYPE_BODY_PX, TYPE_CAPTION_PX, TYPE_HEADER_PX};

/// Default logarithmic `theta` sweep spanning 5 decades for automated L-curve elbow selection.
pub const DEFAULT_LCURVE_THETA_GRID: &[f64] =
    &[1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0];

/// Actions emitted by [`render_ensemble_bme_panel`] to the host shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnsembleBmeAction {
    LoadedDemo,
    AppliedLCurveElbow { theta_label: String },
}

fn fmt_theta(theta: f64) -> String {
    if !theta.is_finite() {
        return format!("{theta}");
    }
    let abs = theta.abs();
    if abs == 0.0 {
        "0".to_string()
    } else if (0.01..1000.0).contains(&abs) {
        format!("{theta:.3}")
    } else {
        format!("{theta:.2e}")
    }
}

type ParsedBmeJson = (Vec<BmeObservable>, Option<Vec<f64>>, Option<f64>);

fn parse_bme_json_object(trimmed: &str) -> Result<ParsedBmeJson, String> {
    let val: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid BME JSON object: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "expected a JSON object with an 'observables' array".to_string())?;
    let obs_val = obj
        .get("observables")
        .ok_or_else(|| "BME JSON object missing required 'observables' field".to_string())?;
    let obs: Vec<BmeObservable> = serde_json::from_value(obs_val.clone())
        .map_err(|e| format!("invalid 'observables' array: {e}"))?;
    let prior: Option<Vec<f64>> = match obj.get("prior_weights") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            serde_json::from_value(v.clone())
                .map_err(|e| format!("invalid 'prior_weights' array: {e}"))?,
        ),
    };
    let theta: Option<f64> = match obj.get("theta") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .ok_or_else(|| "field 'theta' must be a finite number".to_string())?,
        ),
    };
    Ok((obs, prior, theta))
}

/// Build the built-in 2-state synthetic IDP demo containing `<CS>`, `<PRE>`, `<RDC>`, `<3J>`,
/// and `<Rh>` observables (true underlying population `w = [0.75, 0.25]`).
pub fn build_demo_two_state_idp_observables() -> Vec<BmeObservable> {
    let w_true = [0.75_f64, 0.25_f64];
    let specs: [(&str, BmeObservableKind, [f64; 2], f64); 12] = [
        (
            "CS_CA_12",
            BmeObservableKind::ChemicalShift,
            [57.2, 52.4],
            0.35,
        ),
        (
            "CS_CB_12",
            BmeObservableKind::ChemicalShift,
            [28.1, 32.5],
            0.35,
        ),
        (
            "CS_HN_18",
            BmeObservableKind::ChemicalShift,
            [8.45, 7.65],
            0.12,
        ),
        (
            "CS_N_18",
            BmeObservableKind::ChemicalShift,
            [121.4, 117.0],
            0.60,
        ),
        ("PRE_25", BmeObservableKind::Pre, [0.92, 0.28], 0.05),
        ("PRE_31", BmeObservableKind::Pre, [0.40, 0.88], 0.05),
        ("RDC_14", BmeObservableKind::Rdc, [12.0, -8.0], 1.2),
        ("RDC_22", BmeObservableKind::Rdc, [-6.5, 9.5], 1.1),
        ("J3_12", BmeObservableKind::JCoupling3, [3.8, 9.2], 0.45),
        ("J3_19", BmeObservableKind::JCoupling3, [4.2, 8.6], 0.45),
        (
            "RH_glob",
            BmeObservableKind::HydrodynamicRadius,
            [18.0, 26.0],
            0.5,
        ),
        (
            "RH_sec",
            BmeObservableKind::HydrodynamicRadius,
            [17.5, 25.5],
            0.5,
        ),
    ];
    specs
        .into_iter()
        .map(|(id, kind, preds, sigma)| {
            let exact = w_true[0] * preds[0] + w_true[1] * preds[1];
            let exp_value = (exact * 10_000.0).round() / 10_000.0;
            BmeObservable {
                id: id.to_string(),
                kind,
                exp_value,
                exp_sigma: sigma,
                conformer_preds: preds.to_vec(),
            }
        })
        .collect()
}

/// Interactive state for the `BME`/MaxEnt IDP Ensemble Reweighting Studio.
#[derive(Clone, Debug)]
pub struct EnsembleBmePanelState {
    pub observables: Vec<BmeObservable>,
    pub prior_weights: Option<Vec<f64>>,
    pub log10_theta: f64,
    pub cv_folds: usize,
    pub json_text: String,
    pub show_json_editor: bool,
    pub result: Option<BmeResult>,
    pub lcurve: Option<BmeLCurveResult>,
    pub cv_result: Option<BmeCvResult>,
    pub last_error: Option<String>,
    pub status_message: String,
}

impl Default for EnsembleBmePanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl EnsembleBmePanelState {
    /// Construct a new BME studio initialized with the 2-state synthetic IDP demo.
    pub fn new() -> Self {
        let obs = build_demo_two_state_idp_observables();
        let json_text = serde_json::to_string_pretty(&obs).unwrap_or_default();
        let mut st = Self {
            observables: obs,
            prior_weights: None,
            log10_theta: 0.0,
            cv_folds: 4,
            json_text,
            show_json_editor: false,
            result: None,
            lcurve: None,
            cv_result: None,
            last_error: None,
            status_message: "Ready".to_string(),
        };
        let _ = st.recompute_all();
        st
    }

    /// Current regularization hyperparameter `theta = 10^(log10_theta)`.
    pub fn theta(&self) -> f64 {
        10.0_f64.powf(self.log10_theta)
    }

    /// Reset to the built-in 2-state synthetic IDP demo dataset.
    pub fn load_demo(&mut self) -> Result<(), String> {
        let obs = build_demo_two_state_idp_observables();
        self.json_text = serde_json::to_string_pretty(&obs)
            .map_err(|e| format!("failed to format demo JSON: {e}"))?;
        self.observables = obs;
        self.prior_weights = None;
        self.log10_theta = 0.0;
        self.cv_folds = 4;
        self.recompute_all()
    }

    /// Parse pasted JSON (either `[BmeObservable, ...]` or `{ observables, prior_weights?, theta? }`),
    /// failing closed cleanly on invalid syntax, `NaN`, or non-positive `exp_sigma`.
    pub fn load_from_json_text(&mut self) -> Result<(), String> {
        let trimmed = self.json_text.trim();
        if trimmed.is_empty() {
            let msg =
                "JSON input is empty; paste an array of observables or load the demo.".to_string();
            self.last_error = Some(msg.clone());
            self.result = None;
            self.lcurve = None;
            self.cv_result = None;
            return Err(msg);
        }

        let (obs, prior, maybe_theta) = if trimmed.starts_with('[') {
            let parsed: Vec<BmeObservable> = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid observables JSON array: {e}"))
                .inspect_err(|e| {
                    self.last_error = Some(e.clone());
                    self.result = None;
                    self.lcurve = None;
                    self.cv_result = None;
                })?;
            (parsed, None, None)
        } else {
            parse_bme_json_object(trimmed).inspect_err(|e| {
                self.last_error = Some(e.clone());
                self.result = None;
                self.lcurve = None;
                self.cv_result = None;
            })?
        };

        let test_theta = maybe_theta.unwrap_or_else(|| self.theta());
        if !test_theta.is_finite() || test_theta <= 0.0 {
            let msg = format!("invalid theta {test_theta}: must be finite and > 0");
            self.last_error = Some(msg.clone());
            self.result = None;
            self.lcurve = None;
            self.cv_result = None;
            return Err(msg);
        }

        // Validate observables via core solver before mutating active state.
        let cfg = BmeConfig {
            theta: test_theta,
            ..BmeConfig::default()
        };
        if let Err(e) = run_bme_reweighting(&obs, prior.as_deref(), &cfg) {
            self.last_error = Some(e.clone());
            self.result = None;
            self.lcurve = None;
            self.cv_result = None;
            return Err(e);
        }

        self.observables = obs;
        self.prior_weights = prior;
        if let Some(t) = maybe_theta {
            self.log10_theta = t.log10().clamp(-3.0, 3.0);
        }
        self.recompute_all()
    }

    /// Recompute single-`theta` BME solve, K-fold CV, and automated L-curve sweep.
    pub fn recompute_all(&mut self) -> Result<(), String> {
        let cfg = BmeConfig {
            theta: self.theta(),
            ..BmeConfig::default()
        };
        let res = match run_bme_reweighting(&self.observables, self.prior_weights.as_deref(), &cfg)
        {
            Ok(r) => r,
            Err(e) => {
                self.result = None;
                self.lcurve = None;
                self.cv_result = None;
                self.last_error = Some(e.clone());
                self.status_message = "BME solve failed".to_string();
                return Err(e);
            }
        };

        let lcurve = select_bme_theta_lcurve(
            &self.observables,
            self.prior_weights.as_deref(),
            DEFAULT_LCURVE_THETA_GRID,
            &cfg,
        )
        .ok();

        let cv = if self.observables.len() >= 2 {
            let max_k = self.observables.len().min(10);
            let k = self.cv_folds.clamp(2, max_k);
            cross_validate_bme(&self.observables, self.prior_weights.as_deref(), k, &cfg).ok()
        } else {
            None
        };

        self.status_message = format!(
            "theta={} | chi2: {:.2} -> {:.2} | phi_eff={:.3} | KL={:.4} | {}",
            fmt_theta(res.theta),
            res.chi2_prior,
            res.chi2_reweighted,
            res.phi_eff,
            res.kl_divergence,
            if res.converged {
                "CONVERGED"
            } else {
                "NOT CONVERGED"
            }
        );
        self.result = Some(res);
        self.lcurve = lcurve;
        self.cv_result = cv;
        self.last_error = None;
        Ok(())
    }

    /// Recompute only the active `theta` solve and CV (fast live update while dragging slider).
    pub fn recompute_theta(&mut self) -> Result<(), String> {
        let cfg = BmeConfig {
            theta: self.theta(),
            ..BmeConfig::default()
        };
        let res = match run_bme_reweighting(&self.observables, self.prior_weights.as_deref(), &cfg)
        {
            Ok(r) => r,
            Err(e) => {
                self.result = None;
                self.cv_result = None;
                self.last_error = Some(e.clone());
                return Err(e);
            }
        };
        let cv = if self.observables.len() >= 2 {
            let k = self.cv_folds.clamp(2, self.observables.len().min(10));
            cross_validate_bme(&self.observables, self.prior_weights.as_deref(), k, &cfg).ok()
        } else {
            None
        };
        self.status_message = format!(
            "theta={} | chi2: {:.2} -> {:.2} | phi_eff={:.3} | KL={:.4} | {}",
            fmt_theta(res.theta),
            res.chi2_prior,
            res.chi2_reweighted,
            res.phi_eff,
            res.kl_divergence,
            if res.converged {
                "CONVERGED"
            } else {
                "NOT CONVERGED"
            }
        );
        self.result = Some(res);
        self.cv_result = cv;
        self.last_error = None;
        Ok(())
    }

    /// Snap `log10_theta` to the automated L-curve elbow selection.
    pub fn apply_lcurve_elbow(&mut self) -> Option<f64> {
        let elbow = self.lcurve.as_ref()?.selected_theta;
        self.log10_theta = elbow.log10().clamp(-3.0, 3.0);
        let _ = self.recompute_theta();
        Some(elbow)
    }
}

/// Human-readable label for [`BmeObservableKind`].
pub const fn observable_kind_label(kind: BmeObservableKind) -> &'static str {
    match kind {
        BmeObservableKind::ChemicalShift => "<CS>",
        BmeObservableKind::Pre => "<PRE>",
        BmeObservableKind::Rdc => "<RDC>",
        BmeObservableKind::JCoupling3 => "<3J>",
        BmeObservableKind::HydrodynamicRadius => "<Rh>",
    }
}

/// Render the `BME`/MaxEnt IDP Ensemble Reweighting Studio.
pub fn render_ensemble_bme_panel(
    ui: &mut egui::Ui,
    state: &mut EnsembleBmePanelState,
) -> Vec<EnsembleBmeAction> {
    let mut actions = Vec::new();
    let card_bg = egui::Color32::from_rgb(20, 28, 42);
    let plot_bg = egui::Color32::from_rgb(12, 18, 28);
    let border = egui::Color32::from_rgb(64, 82, 108);
    let text_primary = egui::Color32::from_rgb(241, 245, 249);
    let text_muted = egui::Color32::from_rgb(148, 163, 184);
    let accent = egui::Color32::from_rgb(56, 189, 248);

    egui::ScrollArea::vertical()
        .id_salt("ensemble_bme_studio_scroll")
        .show(ui, |ui| {
            // Header & convergence status badge
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("BME / MaxEnt IDP Ensemble Reweighting Studio")
                        .size(TYPE_HEADER_PX)
                        .strong()
                        .color(text_primary),
                );
                if let Some(res) = state.result.as_ref() {
                    let (bg, fg, lbl) = if res.converged {
                        (
                            egui::Color32::from_rgb(16, 56, 40),
                            egui::Color32::from_rgb(110, 231, 183),
                            "CONVERGED",
                        )
                    } else {
                        (
                            egui::Color32::from_rgb(76, 44, 14),
                            egui::Color32::from_rgb(252, 211, 77),
                            "NOT CONVERGED",
                        )
                    };
                    badge(ui, lbl, bg, fg);
                }
            });
            ui.label(
                egui::RichText::new(
                    "Minimize KL(w || w0) + (1 / (2 * theta)) * chi2 across <CS>, <PRE>, <RDC>, <3J>, and <Rh> ensemble restraints with automated L-curve elbow and K-fold CV.",
                )
                .size(TYPE_CAPTION_PX)
                .color(text_muted),
            );
            ui.label(
                egui::RichText::new(
                    "Note: The built-in 2-state IDP demo uses noise-free synthetic observables (consistency check: reduced chi2 -> 0.000 is expected; real NMR restraints carry nonzero noise).",
                )
                .size(TYPE_CAPTION_PX)
                .color(text_muted),
            );
            ui.add_space(6.0);

            // Top controls card
            let mut slider_changed = false;
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(egui::RichText::new("Load 2-State IDP Demo").size(TYPE_CAPTION_PX))
                            .clicked()
                        {
                            let _ = state.load_demo();
                            actions.push(EnsembleBmeAction::LoadedDemo);
                        }
                        ui.toggle_value(
                            &mut state.show_json_editor,
                            egui::RichText::new("Paste / Load JSON").size(TYPE_CAPTION_PX),
                        );
                        if let Some(lc) = state.lcurve.as_ref() {
                            if ui
                                .button(
                                    egui::RichText::new(format!(
                                        "Apply L-Curve Elbow (theta={})",
                                        fmt_theta(lc.selected_theta)
                                    ))
                                    .size(TYPE_CAPTION_PX)
                                    .strong(),
                                )
                                .clicked()
                            {
                                if let Some(t) = state.apply_lcurve_elbow() {
                                    actions.push(EnsembleBmeAction::AppliedLCurveElbow {
                                        theta_label: fmt_theta(t),
                                    });
                                }
                            }
                        }
                        ui.separator();
                        ui.label(egui::RichText::new("log10(theta):").size(TYPE_CAPTION_PX));
                        if ui
                            .add(
                                egui::Slider::new(&mut state.log10_theta, -2.5..=2.5)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            slider_changed = true;
                        }
                        ui.label(
                            egui::RichText::new(format!("theta = {}", fmt_theta(state.theta())))
                                .size(TYPE_CAPTION_PX)
                                .monospace()
                                .color(accent),
                        );
                        ui.separator();
                        ui.label(egui::RichText::new("CV folds:").size(TYPE_CAPTION_PX));
                        let max_k = state.observables.len().clamp(2, 10);
                        if ui
                            .add(egui::DragValue::new(&mut state.cv_folds).range(2..=max_k))
                            .changed()
                        {
                            slider_changed = true;
                        }
                    });

                    if state.show_json_editor {
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new("Observables JSON array (or { observables, prior_weights?, theta? }):")
                                .size(TYPE_CAPTION_PX)
                                .color(text_muted),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut state.json_text)
                                .font(egui::FontId::monospace(TYPE_CAPTION_PX))
                                .desired_width(f32::INFINITY)
                                .desired_rows(5),
                        );
                        if ui
                            .button(egui::RichText::new("Parse & Run BME JSON").size(TYPE_CAPTION_PX).strong())
                            .clicked()
                        {
                            let _ = state.load_from_json_text();
                        }
                    }
                });

            if slider_changed {
                let _ = state.recompute_theta();
            }

            ui.add_space(6.0);

            if let Some(err) = state.last_error.as_deref() {
                error_banner(ui, &format!("BME INPUT ERROR: {err}"));
                return;
            }

            let Some(res) = state.result.as_ref() else {
                return;
            };

            // Key summary metrics strip
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        metric_pill(ui, "chi2 prior", &format!("{:.3}", res.chi2_prior), border, text_muted, text_primary);
                        metric_pill(ui, "chi2 reweighted", &format!("{:.3}", res.chi2_reweighted), border, text_muted, accent);
                        metric_pill(ui, "rchi2 reweighted", &format!("{:.3}", res.reduced_chi2_reweighted), border, text_muted, text_primary);
                        metric_pill(ui, "KL(w||w0)", &format!("{:.4}", res.kl_divergence), border, text_muted, text_primary);
                        metric_pill(ui, "phi_eff", &format!("{:.3}", res.phi_eff), border, text_muted, text_primary);
                        metric_pill(ui, "Iters", &res.iterations.to_string(), border, text_muted, text_primary);
                        if let Some(cv) = state.cv_result.as_ref() {
                            metric_pill(
                                ui,
                                &format!("{}-fold CV held-out rchi2", cv.folds),
                                &format!("{:.3} -> {:.3}", cv.heldout_chi2_reduced_prior, cv.heldout_chi2_reduced_reweighted),
                                border,
                                text_muted,
                                egui::Color32::from_rgb(110, 231, 183),
                            );
                        }
                    });
                });

            ui.add_space(6.0);

            // L-curve and conformer weights bar chart side by side
            ui.columns(2, |cols| {
                egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(&mut cols[0], |ui| {
                        ui.label(
                            egui::RichText::new("Automated L-Curve (phi_eff vs chi2)")
                                .size(TYPE_BODY_PX)
                                .strong()
                                .color(text_primary),
                        );
                        ui.add_space(3.0);
                        paint_lcurve_plot(ui, state.lcurve.as_ref(), res, plot_bg, border, text_muted);
                    });

                egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(10, 8))
                    .show(&mut cols[1], |ui| {
                        ui.label(
                            egui::RichText::new("Conformer Weights (Prior w0 vs Reweighted w)")
                                .size(TYPE_BODY_PX)
                                .strong()
                                .color(text_primary),
                        );
                        ui.add_space(3.0);
                        paint_weights_bar_chart(ui, &res.prior_weights, &res.weights, plot_bg, border, text_muted);
                    });
            });

            ui.add_space(6.0);

            // Observable fit & residual table
            egui::Frame::NONE
                .fill(card_bg)
                .stroke(egui::Stroke::new(1.0, border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Observable Fit & Standardized Residuals")
                            .size(TYPE_BODY_PX)
                            .strong()
                            .color(text_primary),
                    );
                    ui.add_space(3.0);
                    egui::Grid::new("bme_observable_fit_grid")
                        .striped(true)
                        .spacing([12.0, 3.0])
                        .show(ui, |ui| {
                            for h in ["ID", "Kind", "Exp", "Sigma", "Prior", "Reweighted", "z-prior", "z-rew"] {
                                ui.label(egui::RichText::new(h).size(TYPE_CAPTION_PX).strong());
                            }
                            ui.end_row();
                            for (j, obs) in state.observables.iter().enumerate() {
                                let bp = res.backcalc_prior.get(j).copied().unwrap_or(0.0);
                                let br = res.backcalc_reweighted.get(j).copied().unwrap_or(0.0);
                                let zp = (bp - obs.exp_value) / obs.exp_sigma.max(1e-12);
                                let zr = (br - obs.exp_value) / obs.exp_sigma.max(1e-12);
                                let z_col = if zr.abs() <= 1.0 {
                                    egui::Color32::from_rgb(110, 231, 183)
                                } else if zr.abs() <= 2.0 {
                                    egui::Color32::from_rgb(252, 211, 77)
                                } else {
                                    egui::Color32::from_rgb(252, 165, 165)
                                };
                                ui.label(egui::RichText::new(&obs.id).size(TYPE_CAPTION_PX).monospace());
                                ui.label(egui::RichText::new(observable_kind_label(obs.kind)).size(TYPE_CAPTION_PX));
                                ui.label(egui::RichText::new(format!("{:.3}", obs.exp_value)).size(TYPE_CAPTION_PX).monospace());
                                ui.label(egui::RichText::new(format!("{:.3}", obs.exp_sigma)).size(TYPE_CAPTION_PX).monospace());
                                ui.label(egui::RichText::new(format!("{bp:.3}")).size(TYPE_CAPTION_PX).monospace());
                                ui.label(egui::RichText::new(format!("{br:.3}")).size(TYPE_CAPTION_PX).monospace());
                                ui.label(egui::RichText::new(format!("{zp:+.2}")).size(TYPE_CAPTION_PX).monospace().color(text_muted));
                                ui.label(egui::RichText::new(format!("{zr:+.2}")).size(TYPE_CAPTION_PX).monospace().color(z_col));
                                ui.end_row();
                            }
                        });
                });

            if let Some(cv) = state.cv_result.as_ref() {
                ui.add_space(6.0);
                egui::Frame::NONE
                    .fill(card_bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(4.0)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{}-Fold Held-Out Cross-Validation Summary",
                                cv.folds
                            ))
                            .size(TYPE_BODY_PX)
                            .strong()
                            .color(text_primary),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "Train reduced chi2: {:.3} | Held-out prior reduced chi2: {:.3} | Held-out reweighted reduced chi2: {:.3} | Mean phi_eff: {:.3}",
                                cv.train_chi2_reduced,
                                cv.heldout_chi2_reduced_prior,
                                cv.heldout_chi2_reduced_reweighted,
                                cv.mean_phi_eff
                            ))
                            .size(TYPE_CAPTION_PX)
                            .monospace()
                            .color(text_primary),
                        );
                    });
            }
        });

    actions
}

fn paint_lcurve_plot(
    ui: &mut egui::Ui,
    lcurve: Option<&BmeLCurveResult>,
    active: &BmeResult,
    bg: egui::Color32,
    border: egui::Color32,
    text_muted: egui::Color32,
) {
    let desired = egui::vec2(ui.available_width().max(220.0), 210.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, bg);
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    let Some(lc) = lcurve else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "L-curve unavailable",
            egui::FontId::proportional(TYPE_BODY_PX),
            text_muted,
        );
        return;
    };
    if lc.points.is_empty() {
        return;
    }

    let mut c2_max = active.chi2_reweighted;
    for p in &lc.points {
        c2_max = c2_max.max(p.chi2_reweighted);
    }
    c2_max = (c2_max * 1.08).max(1.0);

    let plot = rect.shrink2(egui::vec2(44.0, 26.0));
    let to_pt = |phi: f64, c2: f64| -> egui::Pos2 {
        let tx = phi.clamp(0.0, 1.0) as f32;
        let ty = (1.0 - (c2 / c2_max).clamp(0.0, 1.0)) as f32;
        egui::pos2(
            plot.left() + tx * plot.width(),
            plot.top() + ty * plot.height(),
        )
    };

    // Axes ticks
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
        painter.text(
            egui::pos2(gx, plot.bottom() + 3.0),
            egui::Align2::CENTER_TOP,
            format!("{t:.2}"),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            text_muted,
        );
        let yv = c2_max * (1.0 - t as f64);
        painter.text(
            egui::pos2(plot.left() - 5.0, gy),
            egui::Align2::RIGHT_CENTER,
            format!("{yv:.1}"),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            text_muted,
        );
    }

    let line_pts: Vec<egui::Pos2> = lc
        .points
        .iter()
        .map(|p| to_pt(p.phi_eff, p.chi2_reweighted))
        .collect();
    painter.add(egui::Shape::line(
        line_pts,
        egui::Stroke::new(2.0, egui::Color32::from_rgb(56, 189, 248)),
    ));

    for p in &lc.points {
        let pos = to_pt(p.phi_eff, p.chi2_reweighted);
        let is_elbow = (p.theta - lc.selected_theta).abs() < 1e-12;
        if is_elbow {
            painter.circle_filled(pos, 5.5, egui::Color32::from_rgb(250, 204, 21));
            painter.text(
                pos + egui::vec2(6.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                format!("elbow {}", fmt_theta(p.theta)),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                egui::Color32::from_rgb(250, 204, 21),
            );
        } else {
            painter.circle_filled(pos, 3.0, egui::Color32::from_rgb(56, 189, 248));
        }
    }

    // Active slider marker
    let active_pos = to_pt(active.phi_eff, active.chi2_reweighted);
    painter.circle_stroke(
        active_pos,
        6.5,
        egui::Stroke::new(1.8, egui::Color32::from_rgb(110, 231, 183)),
    );

    painter.text(
        egui::pos2(plot.center().x, rect.bottom() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "phi_eff (Kish effective fraction)",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        text_muted,
    );
    painter.text(
        egui::pos2(rect.left() + 6.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "chi2",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        text_muted,
    );
}

fn paint_weights_bar_chart(
    ui: &mut egui::Ui,
    prior: &[f64],
    reweighted: &[f64],
    bg: egui::Color32,
    border: egui::Color32,
    text_muted: egui::Color32,
) {
    let desired = egui::vec2(ui.available_width().max(220.0), 210.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, bg);
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );

    let n = reweighted.len().max(1);
    let plot = rect.shrink2(egui::vec2(38.0, 26.0));
    let group_w = plot.width() / n as f32;
    let bar_w = (group_w * 0.34).clamp(4.0, 42.0);
    let prior_col = egui::Color32::from_rgb(100, 116, 139);
    let rew_col = egui::Color32::from_rgb(56, 189, 248);

    // Baseline & 0.5/1.0 ticks
    for frac in [0.0_f32, 0.5, 1.0] {
        let y = plot.bottom() - frac * plot.height();
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(100, 116, 139, 55),
            ),
        );
        painter.text(
            egui::pos2(plot.left() - 5.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{frac:.1}"),
            egui::FontId::monospace(TYPE_CAPTION_PX),
            text_muted,
        );
    }

    for i in 0..n {
        let cx = plot.left() + (i as f32 + 0.5) * group_w;
        let w0 = prior.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
        let w1 = reweighted.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32;

        let r0 = egui::Rect::from_min_max(
            egui::pos2(cx - bar_w - 1.5, plot.bottom() - w0 * plot.height()),
            egui::pos2(cx - 1.5, plot.bottom()),
        );
        let r1 = egui::Rect::from_min_max(
            egui::pos2(cx + 1.5, plot.bottom() - w1 * plot.height()),
            egui::pos2(cx + bar_w + 1.5, plot.bottom()),
        );
        painter.rect_filled(r0, 1.0, prior_col);
        painter.rect_filled(r1, 1.0, rew_col);

        if n <= 16 {
            painter.text(
                egui::pos2(cx, plot.bottom() + 3.0),
                egui::Align2::CENTER_TOP,
                format!("C{}", i + 1),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                text_muted,
            );
            painter.text(
                egui::pos2(
                    cx + 1.5 + 0.5 * bar_w,
                    (r1.top() - 2.0).max(plot.top() + 8.0),
                ),
                egui::Align2::CENTER_BOTTOM,
                format!("{w1:.2}"),
                egui::FontId::monospace(TYPE_CAPTION_PX),
                rew_col,
            );
        }
    }

    painter.text(
        egui::pos2(rect.right() - 8.0, rect.top() + 4.0),
        egui::Align2::RIGHT_TOP,
        "Gray: w0 (prior) | Cyan: w (reweighted)",
        egui::FontId::proportional(TYPE_CAPTION_PX),
        text_muted,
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
