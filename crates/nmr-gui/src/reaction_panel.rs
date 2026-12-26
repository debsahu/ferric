//! Interactive Reaction Monitoring, Cross-Acquisition Drift Detection, `MCR-ALS` Curve
//! Resolution & Kinetic Modeling Studio (`T33.4`, native desktop & `wasm32-unknown-unknown`).
//!
//! # Clean-Room Provenance
//! Original clean-room human-computer interaction and plotting implementation of
//! `docs/specs/27-reaction-monitoring-and-kinetics.md` built strictly on `eframe::egui` and
//! `nmr_core::reaction_monitor`:
//! - Mann, H. B. (*Econometrica* **1945**, 13, 245–259), Kendall, M. G. (*Biometrika* **1938**,
//!   30, 81–93), Sen, P. K. (*J. Am. Stat. Assoc.* **1968**, 63, 1379–1389), and Benjamini, Y. &
//!   Hochberg, Y. (*J. R. Stat. Soc. B* **1995**, 57, 289–300) — FDR-controlled drift alerts.
//! - Malinowski, E. R. (*Anal. Chem.* **1977**, 49, 606–612) & Tauler, R. (*Chemom. Intell. Lab.
//!   Syst.* **1995**, 30, 133–146) — SVD rank estimation and constrained `MCR-ALS`.
//! - Burnham, K. P. & Anderson, D. R. (*Model Selection and Multimodel Inference*, 2nd ed.,
//!   Springer **2002**) — `AICc` / `BIC` kinetic model comparison and Akaike weights.
//! - Burés, J. (*Angew. Chem. Int. Ed.* **2016**, 55, 2028–2031 & 16084–16087) — `VTNA`.
//! - Eyring, H. (*J. Chem. Phys.* **1935**, 3, 107–115) & Arrhenius, S. (*Z. Phys. Chem.* **1889**,
//!   4, 226–248) — activation thermodynamics.

use std::fmt::Write as _;

use eframe::egui;
use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::reaction_monitor::{
    detect_reacting_mixture_drift, extract_roi_trajectories, fit_kinetic_model,
    ingest_spectra_series, ingest_stacked_csv_str, ingest_stacked_jcamp_str,
    normalize_and_align_series, run_mcr_als, select_best_kinetic_model,
    synthesize_five_component_reaction, synthesize_stationary_control, DriftDetectionConfig,
    DriftReport, IngestConfig, IngestNormalization, KineticFitConfig, KineticFitResult,
    KineticModelKind, McrAlsConfig, McrAlsResult, ModelComparisonRow, PeakTrendKind,
    ReactionSeries, RoiSpec, SpeciesRole, SyntheticReactionConfig, TrajectoryTable,
};
use nmr_core::spectrum::AxisPpm;
use serde_json::{json, Value};

use crate::stack1d_panel::{Stack1dState, Trace1d};

/// Snapshot format discriminator stored inside optional `"reaction_monitor"` project keys.
pub const REACTION_SNAPSHOT_FORMAT: &str = "ferric_reaction_monitor_snapshot";
/// Current schema version for serialized reaction-monitor GUI snapshots.
pub const REACTION_SNAPSHOT_VERSION: u32 = 1;

/// All candidate kinetic models ranked during automatic `AICc` / `BIC` model selection.
pub const ALL_KINETIC_MODELS: [KineticModelKind; 8] = [
    KineticModelKind::NoReaction,
    KineticModelKind::ZeroOrder,
    KineticModelKind::FirstOrder,
    KineticModelKind::ReversibleFirstOrder,
    KineticModelKind::ConsecutiveFirstOrder,
    KineticModelKind::SecondOrderHomodimer,
    KineticModelKind::SecondOrderHetero,
    KineticModelKind::SecondOrderConsecutiveAbip,
];

/// All selectable species roles for ROI tagging.
pub const ALL_SPECIES_ROLES: [SpeciesRole; 6] = [
    SpeciesRole::Reactant,
    SpeciesRole::Intermediate,
    SpeciesRole::Product,
    SpeciesRole::InternalStandard,
    SpeciesRole::Solvent,
    SpeciesRole::Unknown,
];

/// Navigation tabs inside the Reaction Monitoring Studio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReactionPanelTab {
    #[default]
    Overview,
    Spectra,
    Rois,
    Kinetics,
    McrAls,
    MassBalance,
    DriftAlerts,
}

impl ReactionPanelTab {
    pub const ALL: [Self; 7] = [
        Self::Overview,
        Self::Spectra,
        Self::Rois,
        Self::Kinetics,
        Self::McrAls,
        Self::MassBalance,
        Self::DriftAlerts,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Spectra => "Spectra",
            Self::Rois => "ROIs",
            Self::Kinetics => "Kinetics",
            Self::McrAls => "MCR-ALS",
            Self::MassBalance => "Mass Balance",
            Self::DriftAlerts => "Drift Alerts",
        }
    }
}

/// Visualization mode for the stacked time-resolved 1D spectrum canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpectrumDisplayMode {
    #[default]
    Waterfall,
    Heatmap,
}

impl SpectrumDisplayMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Waterfall => "Waterfall",
            Self::Heatmap => "2D Heatmap",
        }
    }
}

/// Events emitted by [`ReactionPanelState::show`] for the host workbench.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReactionPanelAction {
    /// User clicked "Import 1D Stack" requesting traces from `stack1d_panel`.
    RequestImportFromStack1d,
    /// User loaded a built-in synthetic demo dataset.
    LoadedDemo(&'static str),
    /// User exported an SVG or standalone HTML dossier in-memory.
    ExportedDossier {
        filename: String,
        content: String,
        mime: &'static str,
    },
}

/// Summary tuple returned by [`quick_detect_stack1d_drift`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stack1dDriftAlert {
    pub is_reacting: bool,
    pub flagged_count: usize,
    pub summary: String,
}

/// Human-readable label for [`SpeciesRole`].
pub const fn species_role_label(role: SpeciesRole) -> &'static str {
    match role {
        SpeciesRole::Reactant => "Reactant",
        SpeciesRole::Intermediate => "Intermediate",
        SpeciesRole::Product => "Product",
        SpeciesRole::InternalStandard => "InternalStandard",
        SpeciesRole::Solvent => "Solvent",
        SpeciesRole::Unknown => "Unknown",
    }
}

/// Distinct UI color for each [`SpeciesRole`].
pub const fn species_role_color(role: SpeciesRole) -> egui::Color32 {
    match role {
        SpeciesRole::Reactant => egui::Color32::from_rgb(56, 189, 248),
        SpeciesRole::Intermediate => egui::Color32::from_rgb(250, 204, 21),
        SpeciesRole::Product => egui::Color32::from_rgb(74, 222, 128),
        SpeciesRole::InternalStandard => egui::Color32::from_rgb(192, 132, 252),
        SpeciesRole::Solvent => egui::Color32::from_rgb(148, 163, 184),
        SpeciesRole::Unknown => egui::Color32::from_rgb(244, 114, 182),
    }
}

fn species_role_hex(role: SpeciesRole) -> &'static str {
    let c = species_role_color(role);
    match (c.r(), c.g(), c.b()) {
        (56, 189, 248) => "#38bdf8",
        (250, 204, 21) => "#facc15",
        (74, 222, 128) => "#4ade80",
        (192, 132, 252) => "#c084fc",
        (148, 163, 184) => "#94a3b8",
        _ => "#f472b6",
    }
}

/// Human-readable label for [`PeakTrendKind`].
pub const fn trend_kind_label(trend: PeakTrendKind) -> &'static str {
    match trend {
        PeakTrendKind::Stationary => "Stationary",
        PeakTrendKind::Growing => "Growing",
        PeakTrendKind::Decaying => "Decaying",
        PeakTrendKind::RiseThenDecay => "RiseThenDecay",
        PeakTrendKind::DecayThenRise => "DecayThenRise",
        PeakTrendKind::ShiftDrift => "ShiftDrift",
    }
}

fn trend_kind_color(trend: PeakTrendKind) -> egui::Color32 {
    match trend {
        PeakTrendKind::Stationary => egui::Color32::from_rgb(148, 163, 184),
        PeakTrendKind::Growing => egui::Color32::from_rgb(74, 222, 128),
        PeakTrendKind::Decaying => egui::Color32::from_rgb(56, 189, 248),
        PeakTrendKind::RiseThenDecay => egui::Color32::from_rgb(250, 204, 21),
        PeakTrendKind::DecayThenRise => egui::Color32::from_rgb(251, 146, 60),
        PeakTrendKind::ShiftDrift => egui::Color32::from_rgb(248, 113, 113),
    }
}

/// Human-readable label for [`KineticModelKind`].
pub const fn kinetic_model_label(model: KineticModelKind) -> &'static str {
    match model {
        KineticModelKind::NoReaction => "No Reaction / Constant ([X](t) = X0)",
        KineticModelKind::ZeroOrder => "Zero-Order (A -> P)",
        KineticModelKind::FirstOrder => "First-Order (A -> P)",
        KineticModelKind::ReversibleFirstOrder => "Reversible 1st (A <=> P)",
        KineticModelKind::ConsecutiveFirstOrder => "Consecutive (A -> B -> C)",
        KineticModelKind::SecondOrderHomodimer => "2nd-Order Homodimer (2A -> P)",
        KineticModelKind::SecondOrderHetero => "2nd-Order Hetero (A + B -> P)",
        KineticModelKind::SecondOrderConsecutiveAbip => "2nd-Order Consecutive (A + B -> I -> P)",
    }
}

fn series_color(idx: usize) -> egui::Color32 {
    SERIES_PALETTE[idx % SERIES_PALETTE.len()]
}

fn is_non_negative_conc_param(name: &str, unit: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let unit_lower = unit.to_ascii_lowercase();
    let is_rate_unit = unit_lower.contains("s^-1") || unit_lower.contains("/s");
    !is_rate_unit
        && (name.starts_with("A0")
            || name.starts_with("B0")
            || name.starts_with("I0")
            || name.starts_with("P0")
            || name.starts_with("X0")
            || lower.ends_with("_mean"))
}

fn format_display_ci95_lo(name: &str, unit: &str, ci95_lo: f64) -> f64 {
    if is_non_negative_conc_param(name, unit) {
        ci95_lo.max(0.0)
    } else {
        ci95_lo
    }
}

/// Compute "nice" rounded numeric axis ticks using `1, 2, 5 × 10^k` step sizing.
pub fn compute_nice_ticks(lo: f64, hi: f64, target_ticks: usize) -> Vec<f64> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return vec![0.0];
    }
    let span = hi - lo;
    let rough = span / target_ticks.max(2) as f64;
    let pow = 10.0_f64.powf(rough.log10().floor());
    let frac = rough / pow;
    let nice_frac = if frac <= 1.0 {
        1.0
    } else if frac <= 2.0 {
        2.0
    } else if frac <= 5.0 {
        5.0
    } else {
        10.0
    };
    let step = (nice_frac * pow).max(1e-12);
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    let mut ticks = Vec::new();
    for k in first..=last {
        let mut v = (k as f64) * step;
        if v.abs() <= step * 1e-9 {
            v = 0.0;
        }
        ticks.push(v);
    }
    if ticks.is_empty() {
        ticks.push(lo);
        ticks.push(hi);
    }
    ticks
}

fn tick_decimals_from_step(step: f64) -> usize {
    if !step.is_finite() || step <= 0.0 || step >= 1.0 - 1e-9 {
        0
    } else {
        ((-step.log10()).ceil() as usize).clamp(1, 4)
    }
}

fn format_axis_tick(val: f64) -> String {
    let av = val.abs();
    if av == 0.0 {
        "0".to_string()
    } else if !(1e-2..1e4).contains(&av) {
        format!("{val:.1e}")
    } else if (val - val.round()).abs() <= 1e-6 * av.max(1.0) {
        format!("{:.0}", val.round())
    } else if av < 1.0 {
        format!("{val:.2}")
    } else {
        format!("{val:.1}")
    }
}

/// Format all ticks on one axis using a single consistent notation (`M5`).
/// Avoids mixing scientific notation with fixed decimals on the same axis (e.g.
/// `0, 5.0e-4, 0.0010, 0.0015` -> `0, 0.0005, 0.0010, 0.0015`).
pub fn format_axis_ticks_consistent(ticks: &[f64], step: f64) -> Vec<String> {
    let max_abs = ticks
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    let use_sci = (step.is_finite() && step > 0.0 && step < 1e-4) || max_abs >= 1e5;
    if use_sci {
        ticks
            .iter()
            .map(|&val| {
                if val.abs() <= step * 1e-9 || val == 0.0 {
                    "0".to_string()
                } else {
                    format!("{val:.1e}")
                }
            })
            .collect()
    } else {
        let decimals = tick_decimals_from_step(step);
        ticks
            .iter()
            .map(|&val| {
                if val.abs() <= step * 1e-9 || val == 0.0 {
                    "0".to_string()
                } else {
                    let s = format!("{val:.decimals$}");
                    if s == "-0" || s == "-0.0" {
                        "0".to_string()
                    } else {
                        s
                    }
                }
            })
            .collect()
    }
}

/// Format an axis tick value using decimal precision derived from the tick step (`M2`).
pub fn format_axis_tick_for_step(val: f64, step: f64) -> String {
    format_axis_ticks_consistent(&[val], step)
        .into_iter()
        .next()
        .unwrap_or_else(|| "0".to_string())
}

fn draw_dashed_hline(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    dash: f32,
    gap: f32,
    stroke: egui::Stroke,
) {
    let mut x = x0;
    while x < x1 {
        let seg_end = (x + dash).min(x1);
        painter.line_segment([egui::pos2(x, y), egui::pos2(seg_end, y)], stroke);
        x += dash + gap;
    }
}

fn is_turnaround_trend(trend: PeakTrendKind) -> bool {
    matches!(
        trend,
        PeakTrendKind::RiseThenDecay | PeakTrendKind::DecayThenRise
    )
}

fn param_flag_tooltip(fit: &KineticFitResult, param_name: &str, bound_hit: bool) -> String {
    let needle = format!("'{param_name}'");
    let matched: Vec<&str> = fit
        .warnings
        .iter()
        .map(String::as_str)
        .filter(|w| w.contains(&needle))
        .collect();
    if !matched.is_empty() {
        return matched.join("\n");
    }
    if bound_hit {
        format!("Parameter '{param_name}' hit its optimization bound and may be unidentifiable.")
    } else {
        format!("Parameter '{param_name}' is statistically or resolution-unidentifiable.")
    }
}

const SERIES_PALETTE: [egui::Color32; 6] = [
    egui::Color32::from_rgb(56, 189, 248),
    egui::Color32::from_rgb(250, 204, 21),
    egui::Color32::from_rgb(74, 222, 128),
    egui::Color32::from_rgb(248, 113, 113),
    egui::Color32::from_rgb(192, 132, 252),
    egui::Color32::from_rgb(251, 146, 60),
];

const SERIES_HEX: [&str; 6] = [
    "#38bdf8", "#facc15", "#4ade80", "#f87171", "#c084fc", "#fb923c",
];

fn plasma_color(t: f32) -> egui::Color32 {
    let u = t.clamp(0.0, 1.0);
    let stops: [(f32, [f32; 3]); 5] = [
        (0.00, [13.0, 17.0, 42.0]),
        (0.25, [59.0, 44.0, 140.0]),
        (0.50, [160.0, 52.0, 145.0]),
        (0.75, [238.0, 125.0, 52.0]),
        (1.00, [250.0, 242.0, 120.0]),
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if u <= t1 {
            let f = if t1 > t0 { (u - t0) / (t1 - t0) } else { 0.0 };
            let r = (c0[0] + f * (c1[0] - c0[0])).round().clamp(0.0, 255.0) as u8;
            let g = (c0[1] + f * (c1[1] - c0[1])).round().clamp(0.0, 255.0) as u8;
            let b = (c0[2] + f * (c1[2] - c0[2])).round().clamp(0.0, 255.0) as u8;
            return egui::Color32::from_rgb(r, g, b);
        }
    }
    egui::Color32::from_rgb(250, 242, 120)
}

fn escape_xml(s: &str) -> String {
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

fn sample_trace_linear(ppm: &[f64], y: &[f64], target_ppm: f64) -> f64 {
    if ppm.is_empty() || y.is_empty() {
        return 0.0;
    }
    let n = ppm.len().min(y.len());
    if n == 1 {
        return y[0];
    }
    let desc = ppm[0] > ppm[n - 1];
    if desc {
        if target_ppm >= ppm[0] {
            return y[0];
        }
        if target_ppm <= ppm[n - 1] {
            return y[n - 1];
        }
        for i in 0..(n - 1) {
            if ppm[i] >= target_ppm && target_ppm >= ppm[i + 1] {
                let span = ppm[i] - ppm[i + 1];
                let t = if span.abs() > 1e-18 {
                    (ppm[i] - target_ppm) / span
                } else {
                    0.0
                };
                return y[i] + t * (y[i + 1] - y[i]);
            }
        }
    } else {
        if target_ppm <= ppm[0] {
            return y[0];
        }
        if target_ppm >= ppm[n - 1] {
            return y[n - 1];
        }
        for i in 0..(n - 1) {
            if ppm[i] <= target_ppm && target_ppm <= ppm[i + 1] {
                let span = ppm[i + 1] - ppm[i];
                let t = if span.abs() > 1e-18 {
                    (target_ppm - ppm[i]) / span
                } else {
                    0.0
                };
                return y[i] + t * (y[i + 1] - y[i]);
            }
        }
    }
    y[n - 1]
}

/// Convert a slice of `stack1d_panel::Trace1d` spectra into a common descending-ppm
/// [`ReactionSeries`] suitable for drift detection and reaction monitoring.
pub fn reaction_series_from_traces(
    label: impl Into<String>,
    traces: &[Trace1d],
    ingest_cfg: &IngestConfig,
) -> Result<ReactionSeries, String> {
    let valid: Vec<&Trace1d> = traces.iter().filter(|t| t.len() >= 2).collect();
    if valid.len() < 2 {
        return Err(
            "Need at least 2 1D spectra (each with >= 2 points) to build a reaction series"
                .to_string(),
        );
    }

    let ref_tr = valid[0];
    let ref_ppm_slice = ref_tr.raw_ppm();
    let ref_max = ref_ppm_slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let ref_min = ref_ppm_slice
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    if !ref_max.is_finite() || !ref_min.is_finite() || ref_max <= ref_min {
        return Err("Reference 1D trace has invalid or degenerate ppm bounds".to_string());
    }
    let n_pts = ref_tr.len().clamp(16, 8192);
    let obs_mhz = ref_tr
        .raw_spec
        .as_ref()
        .map(|s| s.0.axis.obs_mhz)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(400.0);
    let target_axis = AxisPpm::from_bounds("1H", n_pts, ref_max, ref_min, obs_mhz);

    let mut spectra = Vec::with_capacity(valid.len());
    let mut explicit_times: Vec<f64> = Vec::with_capacity(valid.len());
    let mut all_valid_cov = true;

    for (idx, tr) in valid.iter().enumerate() {
        let ppm = tr.raw_ppm();
        let y = tr.intensities();
        if ppm.len() != y.len() || ppm.len() < 2 {
            return Err(format!("Trace '{idx}' has mismatched or empty data arrays"));
        }
        if ppm.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "Trace '{}' contains non-finite values (NaN/Inf)",
                tr.label
            ));
        }

        let resampled: Vec<f64> = if tr.len() == n_pts
            && (ppm[0] - ref_max).abs() < 1e-6
            && (ppm[ppm.len() - 1] - ref_min).abs() < 1e-6
            && ppm[0] > ppm[ppm.len() - 1]
        {
            y.to_vec()
        } else {
            (0..n_pts)
                .map(|i| {
                    let x = target_axis.index_to_ppm(i as f64);
                    sample_trace_linear(ppm, y, x)
                })
                .collect()
        };

        let spec = Spectrum1D::new(
            tr.label.clone(),
            Experiment1DKind::Proton1D,
            target_axis.clone(),
            resampled,
            None,
        );
        spectra.push(spec);

        if tr.covariate.is_finite() && tr.covariate >= 0.0 {
            explicit_times.push(tr.covariate);
        } else {
            all_valid_cov = false;
        }
    }

    // Use covariate timestamps only when strictly increasing (or all distinct non-negative);
    // otherwise fall back to uniform acquisition step.
    let use_explicit = all_valid_cov && {
        let mut sorted = explicit_times.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.windows(2).any(|w| (w[1] - w[0]).abs() > 1e-9)
    };
    let time_slice = if use_explicit {
        Some(explicit_times.as_slice())
    } else {
        None
    };

    ingest_spectra_series(label, spectra, time_slice, ingest_cfg)
}

/// Lightweight drift check run on `stack1d_panel` traces (`>= 3` spectra) for the non-intrusive
/// alert banner. Never panics and ignores invalid/non-finite inputs cleanly.
pub fn quick_detect_stack1d_drift(traces: &[Trace1d]) -> Option<Stack1dDriftAlert> {
    if traces.len() < 3 {
        return None;
    }
    let ingest_cfg = IngestConfig {
        normalization: IngestNormalization::None,
        fallback_step_s: 60.0,
        ..IngestConfig::default()
    };
    let series = reaction_series_from_traces("stack1d_series", traces, &ingest_cfg).ok()?;
    let report = detect_reacting_mixture_drift(&series, &DriftDetectionConfig::default()).ok()?;
    let flagged = report.growing_count
        + report.decaying_count
        + report.intermediate_count
        + report.shift_drift_count;
    let summary = if report.is_reacting {
        format!(
            "Reacting mixture drift detected ({flagged} flagged peak{})",
            if flagged == 1 { "" } else { "s" }
        )
    } else {
        "Stationary across loaded 1D series".to_string()
    };
    Some(Stack1dDriftAlert {
        is_reacting: report.is_reacting,
        flagged_count: flagged,
        summary,
    })
}

/// Self-contained state for the interactive Reaction Monitoring Studio (`T33.4`).
#[derive(Clone, Debug)]
pub struct ReactionPanelState {
    pub series: Option<ReactionSeries>,
    pub ingest_config: IngestConfig,
    pub drift_config: DriftDetectionConfig,
    pub drift_report: Option<DriftReport>,
    pub rois: Vec<RoiSpec>,
    pub ref_roi_name: Option<String>,
    pub ref_concentration: f64,
    pub concentration_unit: String,
    pub trajectories: Option<TrajectoryTable>,
    pub kinetic_config: KineticFitConfig,
    pub selected_model: Option<KineticModelKind>,
    pub model_comparison: Vec<ModelComparisonRow>,
    pub kinetic_fit: Option<KineticFitResult>,
    pub mcr_config: McrAlsConfig,
    pub mcr_result: Option<McrAlsResult>,
    pub active_tab: ReactionPanelTab,
    pub display_mode: SpectrumDisplayMode,
    pub waterfall_tilt_px: f32,
    pub waterfall_step_px: f32,
    pub waterfall_max_traces: usize,
    pub paste_open: bool,
    pub paste_format_jcamp: bool,
    pub paste_label: String,
    pub paste_buffer: String,
    pub new_roi_name: String,
    pub new_roi_lo: f64,
    pub new_roi_hi: f64,
    pub new_roi_protons: f64,
    pub new_roi_role: SpeciesRole,
    pub last_error: Option<String>,
    pub last_status: String,
    pub source_note: String,
    pub drift_alert_dismissed: bool,
    pub last_canvas_rect: Option<egui::Rect>,
    pub last_exported_svg: Option<String>,
    pub last_exported_html: Option<String>,
}

impl Default for ReactionPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReactionPanelState {
    /// Construct an empty Reaction Monitoring Studio panel.
    pub fn new() -> Self {
        Self {
            series: None,
            ingest_config: IngestConfig::default(),
            drift_config: DriftDetectionConfig::default(),
            drift_report: None,
            rois: Vec::new(),
            ref_roi_name: None,
            ref_concentration: 1.0,
            concentration_unit: "a.u.".to_string(),
            trajectories: None,
            kinetic_config: KineticFitConfig::default(),
            selected_model: None,
            model_comparison: Vec::new(),
            kinetic_fit: None,
            mcr_config: McrAlsConfig::default(),
            mcr_result: None,
            active_tab: ReactionPanelTab::Overview,
            display_mode: SpectrumDisplayMode::Waterfall,
            waterfall_tilt_px: 10.0,
            waterfall_step_px: 12.0,
            waterfall_max_traces: 16,
            paste_open: false,
            paste_format_jcamp: false,
            paste_label: "imported_reaction".to_string(),
            paste_buffer: String::new(),
            new_roi_name: String::new(),
            new_roi_lo: 2.8,
            new_roi_hi: 3.0,
            new_roi_protons: 1.0,
            new_roi_role: SpeciesRole::Product,
            last_error: None,
            last_status: "No reaction series loaded. Load a built-in demo, import 1D stack, or paste CSV/JCAMP.".to_string(),
            source_note: String::new(),
            drift_alert_dismissed: false,
            last_canvas_rect: None,
            last_exported_svg: None,
            last_exported_html: None,
        }
    }

    /// Load the deterministic synthetic 5-component reacting mixture (`A + B -> I -> P` + IS)
    /// and execute drift detection, ROI trajectories, kinetic model selection, and `MCR-ALS`.
    pub fn load_demo_five_component(&mut self) -> Result<(), String> {
        let cfg = SyntheticReactionConfig {
            n_timepoints: 20,
            duration_s: 1200.0,
            n_points_ppm: 1024,
            noise_sigma: 0.002,
            seed: 42,
            vary_receiver_gain: false,
            ref_jitter_ppm: 0.004,
            ..SyntheticReactionConfig::default()
        };
        let (mut series, truth) = synthesize_five_component_reaction(&cfg, 0.0030, 0.0025);
        let align_cfg = IngestConfig {
            ref_target_ppm: Some(truth.internal_std_ppm),
            normalization: IngestNormalization::ReceiverGain,
            ..IngestConfig::default()
        };
        normalize_and_align_series(&mut series, &align_cfg)?;

        let mut rois = Vec::with_capacity(truth.species_names.len() + 1);
        for ((name, &role), &ppm) in truth
            .species_names
            .iter()
            .zip(truth.species_roles.iter())
            .zip(truth.species_ppm.iter())
        {
            rois.push(RoiSpec {
                name: name.clone(),
                role,
                lo_ppm: ppm - 0.15,
                hi_ppm: ppm + 0.15,
                proton_count: 1.0,
            });
        }
        rois.push(RoiSpec {
            name: "IS".to_string(),
            role: SpeciesRole::InternalStandard,
            lo_ppm: truth.internal_std_ppm - 0.15,
            hi_ppm: truth.internal_std_ppm + 0.15,
            proton_count: 1.0,
        });

        self.ingest_config = align_cfg;
        self.drift_config = DriftDetectionConfig {
            excluded_windows_ppm: vec![(
                truth.internal_std_ppm - 0.12,
                truth.internal_std_ppm + 0.12,
            )],
            ..DriftDetectionConfig::default()
        };
        self.series = Some(series);
        self.rois = rois;
        self.ref_roi_name = Some("IS".to_string());
        self.ref_concentration = truth.internal_std_conc;
        self.concentration_unit = "mM".to_string();
        self.mcr_config = McrAlsConfig {
            rank: 4,
            max_iter: 120,
            tol_lof_pct: 1e-3,
            non_negative_conc: true,
            non_negative_spec: true,
            unimodal_conc: true,
            closure_total: None,
        };
        self.drift_alert_dismissed = false;
        self.source_note =
            "Built-in synthetic 5-component reacting mixture (A + B -> I -> P + IS, seed 42)."
                .to_string();
        self.run_full_pipeline();
        self.last_status =
            "Loaded 5-component reacting mixture demo (A + B -> I -> P + IS).".to_string();
        Ok(())
    }

    /// Load the deterministic synthetic stationary (non-reacting) control series.
    pub fn load_demo_stationary_control(&mut self) -> Result<(), String> {
        let cfg = SyntheticReactionConfig {
            n_timepoints: 16,
            duration_s: 900.0,
            n_points_ppm: 1024,
            noise_sigma: 0.002,
            seed: 7,
            vary_receiver_gain: true,
            ref_jitter_ppm: 0.003,
            ..SyntheticReactionConfig::default()
        };
        let mut series = synthesize_stationary_control(&cfg);
        let is_ppm = series.ref_target_ppm.unwrap_or(0.5);
        let align_cfg = IngestConfig {
            ref_target_ppm: Some(is_ppm),
            normalization: IngestNormalization::ReceiverGain,
            ..IngestConfig::default()
        };
        normalize_and_align_series(&mut series, &align_cfg)?;

        self.ingest_config = align_cfg;
        self.drift_config = DriftDetectionConfig {
            excluded_windows_ppm: vec![(is_ppm - 0.12, is_ppm + 0.12)],
            ..DriftDetectionConfig::default()
        };
        self.series = Some(series);
        self.rois = vec![
            RoiSpec {
                name: "S1".to_string(),
                role: SpeciesRole::Unknown,
                lo_ppm: 7.05,
                hi_ppm: 7.35,
                proton_count: 1.0,
            },
            RoiSpec {
                name: "S2".to_string(),
                role: SpeciesRole::Unknown,
                lo_ppm: 5.65,
                hi_ppm: 5.95,
                proton_count: 1.0,
            },
            RoiSpec {
                name: "S3".to_string(),
                role: SpeciesRole::Unknown,
                lo_ppm: 4.45,
                hi_ppm: 4.75,
                proton_count: 1.0,
            },
            RoiSpec {
                name: "S4".to_string(),
                role: SpeciesRole::Unknown,
                lo_ppm: 2.75,
                hi_ppm: 3.05,
                proton_count: 1.0,
            },
            RoiSpec {
                name: "IS".to_string(),
                role: SpeciesRole::InternalStandard,
                lo_ppm: is_ppm - 0.15,
                hi_ppm: is_ppm + 0.15,
                proton_count: 1.0,
            },
        ];
        self.ref_roi_name = Some("IS".to_string());
        self.ref_concentration = 1.0;
        self.concentration_unit = "mM".to_string();
        self.kinetic_fit = None;
        self.model_comparison.clear();
        self.selected_model = None;
        self.mcr_result = None;
        self.drift_alert_dismissed = false;
        self.source_note =
            "Built-in synthetic stationary control series (no reaction, seed 7).".to_string();
        let _ = self.recompute_drift();
        let _ = self.recompute_trajectories();
        self.last_status = "Loaded stationary control demo (expect 0 drift alerts).".to_string();
        Ok(())
    }

    /// Import 2+ 1D spectra currently open in `stack1d_panel`.
    pub fn import_from_stack1d(&mut self, stack: &Stack1dState) -> Result<usize, String> {
        let series =
            reaction_series_from_traces("stack1d_series", &stack.traces, &self.ingest_config)?;
        let n = series.points.len();
        self.series = Some(series);
        self.rois.clear();
        self.ref_roi_name = None;
        self.concentration_unit = "a.u.".to_string();
        self.trajectories = None;
        self.kinetic_fit = None;
        self.model_comparison.clear();
        self.mcr_result = None;
        self.selected_model = None;
        self.drift_alert_dismissed = false;
        self.source_note = format!("Imported {n} 1D spectra from Stack1D.");
        if n >= 3 {
            let _ = self.recompute_drift();
            self.auto_populate_rois_from_drift();
            let _ = self.recompute_trajectories();
        }
        self.last_error = None;
        self.last_status = format!("Imported {n} spectra from 1D Stack.");
        Ok(n)
    }

    /// Import a stacked CSV/TSV reaction series from raw text.
    pub fn import_csv_str(&mut self, label: &str, raw: &str) -> Result<usize, String> {
        let obs_mhz = self
            .series
            .as_ref()
            .and_then(|s| s.points.first())
            .map(|p| p.spectrum.axis.obs_mhz)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(400.0);
        let series = ingest_stacked_csv_str(label, raw, obs_mhz, &self.ingest_config)?;
        let n = series.points.len();
        self.install_imported_series(
            series,
            format!("Imported {n} timepoints from CSV '{label}'."),
        )
    }

    /// Import a multi-block stacked JCAMP-DX `.jdx` reaction series from raw text.
    pub fn import_jcamp_str(&mut self, label: &str, raw: &str) -> Result<usize, String> {
        let series = ingest_stacked_jcamp_str(label, raw, &self.ingest_config)?;
        let n = series.points.len();
        self.install_imported_series(
            series,
            format!("Imported {n} timepoints from stacked JCAMP '{label}'."),
        )
    }

    fn install_imported_series(
        &mut self,
        series: ReactionSeries,
        note: String,
    ) -> Result<usize, String> {
        let n = series.points.len();
        self.series = Some(series);
        self.rois.clear();
        self.ref_roi_name = None;
        self.concentration_unit = "a.u.".to_string();
        self.trajectories = None;
        self.kinetic_fit = None;
        self.model_comparison.clear();
        self.mcr_result = None;
        self.selected_model = None;
        self.drift_alert_dismissed = false;
        self.source_note = note.clone();
        if n >= 3 {
            let _ = self.recompute_drift();
            self.auto_populate_rois_from_drift();
            let _ = self.recompute_trajectories();
        }
        self.last_error = None;
        self.last_status = note;
        Ok(n)
    }

    /// Run drift detection, trajectory extraction, kinetic selection, and `MCR-ALS`.
    pub fn run_full_pipeline(&mut self) {
        self.last_error = None;
        if let Err(e) = self.recompute_drift() {
            self.last_error = Some(e);
        }
        if self.rois.is_empty() {
            self.auto_populate_rois_from_drift();
        }
        if !self.rois.is_empty() {
            if let Err(e) = self.recompute_trajectories() {
                self.last_error = Some(e);
            } else if let Err(e) = self.recompute_kinetics() {
                self.last_error = Some(e);
            }
        }
        if let Some(ref s) = self.series {
            let n_tp = s.points.len();
            if n_tp >= self.mcr_config.rank && self.mcr_config.rank >= 1 {
                if let Err(e) = self.recompute_mcr_als() {
                    self.last_error = Some(e);
                }
            }
        }
    }

    /// Recompute [`DriftReport`] from the loaded series.
    pub fn recompute_drift(&mut self) -> Result<(), String> {
        let Some(ref series) = self.series else {
            return Err("No reaction series loaded".to_string());
        };
        let report = detect_reacting_mixture_drift(series, &self.drift_config)?;
        self.drift_report = Some(report);
        self.last_error = None;
        Ok(())
    }

    /// Auto-create editable ROIs from the consensus peaks in the latest drift report.
    pub fn auto_populate_rois_from_drift(&mut self) {
        let Some(ref report) = self.drift_report else {
            return;
        };
        self.rois = report
            .observations
            .iter()
            .enumerate()
            .map(|(i, obs)| {
                let prefix = match obs.suggested_role {
                    SpeciesRole::Reactant => "R",
                    SpeciesRole::Intermediate => "I",
                    SpeciesRole::Product => "P",
                    SpeciesRole::InternalStandard => "IS",
                    SpeciesRole::Solvent => "Solv",
                    SpeciesRole::Unknown => "Pk",
                };
                RoiSpec {
                    name: format!("{prefix}{}", i + 1),
                    role: obs.suggested_role,
                    lo_ppm: obs.lo_ppm,
                    hi_ppm: obs.hi_ppm,
                    proton_count: 1.0,
                }
            })
            .collect();
    }

    /// Add a new ROI with bounds validation.
    pub fn add_roi(&mut self, mut roi: RoiSpec) -> Result<(), String> {
        let name = roi.name.trim().to_string();
        if name.is_empty() {
            return Err("ROI name cannot be empty".to_string());
        }
        if !roi.lo_ppm.is_finite()
            || !roi.hi_ppm.is_finite()
            || (roi.hi_ppm - roi.lo_ppm).abs() < 1e-6
        {
            return Err("ROI ppm bounds must be finite and distinct".to_string());
        }
        if !roi.proton_count.is_finite() || roi.proton_count <= 0.0 {
            return Err("ROI proton_count must be finite and > 0".to_string());
        }
        if roi.lo_ppm > roi.hi_ppm {
            std::mem::swap(&mut roi.lo_ppm, &mut roi.hi_ppm);
        }
        roi.name = name;
        self.rois.push(roi);
        self.last_error = None;
        Ok(())
    }

    /// Remove an ROI by index.
    pub fn remove_roi(&mut self, idx: usize) {
        if idx < self.rois.len() {
            let removed = self.rois.remove(idx);
            if self.ref_roi_name.as_deref() == Some(removed.name.as_str()) {
                self.ref_roi_name = None;
            }
        }
    }

    /// Collect deduplicated pipeline warnings preserving insertion order across
    /// series ingest/alignment, drift detection, trajectory extraction, kinetic fit, and `MCR-ALS`.
    pub fn collected_warnings(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut push_unique = |items: &[String]| {
            for w in items {
                if !w.is_empty() && !out.iter().any(|existing| existing == w) {
                    out.push(w.clone());
                }
            }
        };
        if let Some(ref s) = self.series {
            push_unique(&s.warnings);
        }
        if let Some(ref d) = self.drift_report {
            push_unique(&d.warnings);
        }
        if let Some(ref t) = self.trajectories {
            push_unique(&t.warnings);
        }
        if let Some(ref f) = self.kinetic_fit {
            push_unique(&f.warnings);
        }
        if let Some(ref m) = self.mcr_result {
            push_unique(&m.warnings);
        }
        out
    }

    /// True when drift detection finds no reacting species or the selected fit is `NoReaction`.
    pub fn is_stationary_or_no_reaction(&self) -> bool {
        self.kinetic_fit
            .as_ref()
            .is_some_and(|f| f.model == KineticModelKind::NoReaction)
            || self.drift_report.as_ref().is_some_and(|d| !d.is_reacting)
    }

    fn roi_color_for_name(&self, name: &str, fallback_idx: usize) -> egui::Color32 {
        if let Some(idx) = self.rois.iter().position(|r| r.name == name) {
            series_color(idx)
        } else {
            series_color(fallback_idx)
        }
    }

    /// Recompute qNMR-normalized ROI concentration trajectories and mass balance.
    pub fn recompute_trajectories(&mut self) -> Result<(), String> {
        let Some(ref series) = self.series else {
            return Err("No reaction series loaded".to_string());
        };
        if self.rois.is_empty() {
            return Err("Define at least one ROI before extracting trajectories".to_string());
        }
        let ref_conc = if self.ref_roi_name.is_some()
            && self.ref_concentration.is_finite()
            && self.ref_concentration > 0.0
        {
            Some(self.ref_concentration)
        } else {
            None
        };
        let effective_unit = if ref_conc.is_some() {
            if self.concentration_unit.trim().is_empty() || self.concentration_unit == "a.u." {
                "mM".to_string()
            } else {
                self.concentration_unit.clone()
            }
        } else if self.concentration_unit.trim().is_empty() || self.concentration_unit == "mM" {
            "a.u.".to_string()
        } else {
            self.concentration_unit.clone()
        };
        let table = extract_roi_trajectories(
            series,
            &self.rois,
            self.ref_roi_name.as_deref(),
            ref_conc,
            &effective_unit,
        )?;
        self.trajectories = Some(table);
        self.last_error = None;
        Ok(())
    }

    /// Run `AICc` / `BIC` kinetic model comparison across all supported models.
    pub fn recompute_kinetics(&mut self) -> Result<(), String> {
        if self.trajectories.is_none() {
            self.recompute_trajectories()?;
        }
        let Some(ref table) = self.trajectories else {
            return Err("No trajectories available for kinetic fitting".to_string());
        };
        let (best_fit, rows) =
            select_best_kinetic_model(table, &ALL_KINETIC_MODELS, &self.kinetic_config)?;
        self.selected_model = Some(best_fit.model);
        self.kinetic_fit = Some(best_fit);
        self.model_comparison = rows;
        self.last_error = None;
        Ok(())
    }

    /// Fit a specific [`KineticModelKind`] and display its curves and residuals.
    pub fn fit_selected_model(&mut self, model: KineticModelKind) -> Result<(), String> {
        if self.trajectories.is_none() {
            self.recompute_trajectories()?;
        }
        let Some(ref table) = self.trajectories else {
            return Err("No trajectories available for kinetic fitting".to_string());
        };
        let fit = fit_kinetic_model(table, model, &self.kinetic_config)?;
        self.selected_model = Some(model);
        self.kinetic_fit = Some(fit);
        self.last_error = None;
        Ok(())
    }

    /// Execute clean-room `MCR-ALS` curve resolution on the loaded series.
    pub fn recompute_mcr_als(&mut self) -> Result<(), String> {
        let Some(ref series) = self.series else {
            return Err("No reaction series loaded".to_string());
        };
        let res = run_mcr_als(series, None, &self.mcr_config)?;
        self.mcr_result = Some(res);
        self.last_error = None;
        Ok(())
    }

    /// Compute `(species_name, role, c0, c_end, conversion_pct)` rows from current trajectories.
    pub fn conversion_rows(&self) -> Vec<(String, SpeciesRole, f64, f64, Option<f64>)> {
        let Some(ref table) = self.trajectories else {
            return Vec::new();
        };
        table
            .species
            .iter()
            .map(|sp| {
                let c0 = sp.concentrations.first().copied().unwrap_or(0.0);
                let c_end = sp.concentrations.last().copied().unwrap_or(0.0);
                let conv = if c0.abs() > 1e-9 {
                    match sp.role {
                        SpeciesRole::Reactant => Some(((c0 - c_end) / c0) * 100.0),
                        SpeciesRole::Product => {
                            let ref_c0 = table
                                .species
                                .iter()
                                .find(|s| s.role == SpeciesRole::Reactant)
                                .and_then(|s| s.concentrations.first().copied())
                                .unwrap_or(c0)
                                .max(1e-9);
                            Some(((c_end - c0) / ref_c0) * 100.0)
                        }
                        _ => Some(((c_end - c0) / c0) * 100.0),
                    }
                } else {
                    None
                };
                (sp.name.clone(), sp.role, c0, c_end, conv)
            })
            .collect()
    }

    /// Serialize the reaction-monitor studio state into a compact backward-compatible JSON value.
    pub fn to_snapshot_json(&self) -> Result<Value, String> {
        let series_val = match &self.series {
            Some(s) => serde_json::to_value(s).map_err(|e| format!("serialize series: {e}"))?,
            None => Value::Null,
        };
        let rois_val =
            serde_json::to_value(&self.rois).map_err(|e| format!("serialize rois: {e}"))?;
        let drift_cfg_val = serde_json::to_value(&self.drift_config)
            .map_err(|e| format!("serialize drift_config: {e}"))?;
        let ingest_cfg_val = serde_json::to_value(&self.ingest_config)
            .map_err(|e| format!("serialize ingest_config: {e}"))?;
        let mcr_cfg_val = serde_json::to_value(&self.mcr_config)
            .map_err(|e| format!("serialize mcr_config: {e}"))?;
        let kin_cfg_val = serde_json::to_value(&self.kinetic_config)
            .map_err(|e| format!("serialize kinetic_config: {e}"))?;
        let sel_model_val = match self.selected_model {
            Some(m) => serde_json::to_value(m).map_err(|e| format!("serialize model: {e}"))?,
            None => Value::Null,
        };
        let tab_str = match self.active_tab {
            ReactionPanelTab::Overview => "Overview",
            ReactionPanelTab::Spectra => "Spectra",
            ReactionPanelTab::Rois => "Rois",
            ReactionPanelTab::Kinetics => "Kinetics",
            ReactionPanelTab::McrAls => "McrAls",
            ReactionPanelTab::MassBalance => "MassBalance",
            ReactionPanelTab::DriftAlerts => "DriftAlerts",
        };
        let mode_str = match self.display_mode {
            SpectrumDisplayMode::Waterfall => "Waterfall",
            SpectrumDisplayMode::Heatmap => "Heatmap",
        };
        Ok(json!({
            "format": REACTION_SNAPSHOT_FORMAT,
            "snapshot_version": REACTION_SNAPSHOT_VERSION,
            "series": series_val,
            "ingest_config": ingest_cfg_val,
            "drift_config": drift_cfg_val,
            "rois": rois_val,
            "ref_roi_name": self.ref_roi_name,
            "ref_concentration": self.ref_concentration,
            "concentration_unit": self.concentration_unit,
            "kinetic_config": kin_cfg_val,
            "selected_model": sel_model_val,
            "mcr_config": mcr_cfg_val,
            "active_tab": tab_str,
            "display_mode": mode_str,
            "source_note": self.source_note,
        }))
    }

    /// Restore a [`ReactionPanelState`] from a snapshot JSON value produced by
    /// [`Self::to_snapshot_json`]. Recomputes derived drift/trajectories/kinetics deterministically.
    pub fn from_snapshot_json(val: &Value) -> Result<Self, String> {
        let obj = val
            .as_object()
            .ok_or_else(|| "reaction_monitor snapshot must be a JSON object".to_string())?;
        let fmt = obj.get("format").and_then(Value::as_str).unwrap_or("");
        if fmt != REACTION_SNAPSHOT_FORMAT {
            return Err(format!(
                "invalid reaction_monitor format tag '{fmt}' (expected '{REACTION_SNAPSHOT_FORMAT}')"
            ));
        }
        let ver = obj
            .get("snapshot_version")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        if ver != REACTION_SNAPSHOT_VERSION {
            return Err(format!(
                "unsupported reaction_monitor snapshot_version {ver} (expected {REACTION_SNAPSHOT_VERSION})"
            ));
        }

        let mut st = Self::new();
        if let Some(sv) = obj.get("series").filter(|v| !v.is_null()) {
            st.series = Some(
                serde_json::from_value(sv.clone())
                    .map_err(|e| format!("failed to parse reaction_monitor.series: {e}"))?,
            );
        }
        if let Some(v) = obj.get("ingest_config").filter(|v| !v.is_null()) {
            st.ingest_config = serde_json::from_value(v.clone())
                .map_err(|e| format!("failed to parse ingest_config: {e}"))?;
        }
        if let Some(v) = obj.get("drift_config").filter(|v| !v.is_null()) {
            st.drift_config = serde_json::from_value(v.clone())
                .map_err(|e| format!("failed to parse drift_config: {e}"))?;
        }
        if let Some(v) = obj.get("rois").filter(|v| !v.is_null()) {
            st.rois = serde_json::from_value(v.clone())
                .map_err(|e| format!("failed to parse rois: {e}"))?;
        }
        st.ref_roi_name = obj
            .get("ref_roi_name")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(rc) = obj.get("ref_concentration").and_then(Value::as_f64) {
            if rc.is_finite() && rc > 0.0 {
                st.ref_concentration = rc;
            }
        }
        if let Some(unit) = obj.get("concentration_unit").and_then(Value::as_str) {
            st.concentration_unit = unit.to_string();
        }
        if let Some(v) = obj.get("kinetic_config").filter(|v| !v.is_null()) {
            st.kinetic_config = serde_json::from_value(v.clone())
                .map_err(|e| format!("failed to parse kinetic_config: {e}"))?;
        }
        if let Some(v) = obj.get("selected_model").filter(|v| !v.is_null()) {
            st.selected_model = serde_json::from_value(v.clone()).ok();
        }
        if let Some(v) = obj.get("mcr_config").filter(|v| !v.is_null()) {
            st.mcr_config = serde_json::from_value(v.clone())
                .map_err(|e| format!("failed to parse mcr_config: {e}"))?;
        }
        if let Some(tab) = obj.get("active_tab").and_then(Value::as_str) {
            st.active_tab = match tab {
                "Spectra" => ReactionPanelTab::Spectra,
                "Rois" => ReactionPanelTab::Rois,
                "Kinetics" => ReactionPanelTab::Kinetics,
                "McrAls" => ReactionPanelTab::McrAls,
                "MassBalance" => ReactionPanelTab::MassBalance,
                "DriftAlerts" => ReactionPanelTab::DriftAlerts,
                _ => ReactionPanelTab::Overview,
            };
        }
        if let Some(dm) = obj.get("display_mode").and_then(Value::as_str) {
            st.display_mode = if dm == "Heatmap" {
                SpectrumDisplayMode::Heatmap
            } else {
                SpectrumDisplayMode::Waterfall
            };
        }
        if let Some(note) = obj.get("source_note").and_then(Value::as_str) {
            st.source_note = note.to_string();
        }

        if st.series.is_some() {
            if st.series.as_ref().is_some_and(|s| s.points.len() >= 3) {
                let _ = st.recompute_drift();
            }
            if !st.rois.is_empty() {
                let _ = st.recompute_trajectories();
                if let Some(model) = st.selected_model {
                    let _ = st.fit_selected_model(model);
                }
            }
        }
        Ok(st)
    }

    /// Render a pure-Rust SVG summary figure (trajectories, fit curves, residuals, and header).
    pub fn render_svg_report(&self) -> String {
        let w = 860.0_f64;
        let h = 420.0_f64;
        let title = self
            .series
            .as_ref()
            .map(|s| s.label.as_str())
            .unwrap_or("No reaction series");
        let mut svg = String::with_capacity(4096);
        let _ = write!(
            svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="ui-sans-serif, system-ui, sans-serif">"#
        );
        svg.push_str(r##"<rect width="100%" height="100%" fill="#0f172a"/>"##);
        let _ = write!(
            svg,
            r##"<text x="24" y="30" fill="#e2e8f0" font-size="16" font-weight="600">FERRIC Reaction Monitoring — {}</text>"##,
            escape_xml(title)
        );

        let drift_badge = match &self.drift_report {
            Some(r) if r.is_reacting => format!(
                "REACTING DRIFT ({} grow, {} decay, {} intermed, {} shift)",
                r.growing_count, r.decaying_count, r.intermediate_count, r.shift_drift_count
            ),
            Some(_) => "STATIONARY CONTROL (0 drift alerts)".to_string(),
            None => "Drift analysis pending".to_string(),
        };
        let _ = write!(
            svg,
            r##"<text x="24" y="50" fill="#94a3b8" font-size="11">{}</text>"##,
            escape_xml(&drift_badge)
        );

        // Panel A: Concentration trajectories & kinetic fits (left)
        let px0 = 56.0_f64;
        let py0 = 76.0_f64;
        let pw = 500.0_f64;
        let ph = 200.0_f64;
        let _ = write!(
            svg,
            r##"<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#111c2d" stroke="#334155" stroke-width="1"/>"##
        );

        if let Some(ref table) = self.trajectories {
            let t_min = table.times_s.first().copied().unwrap_or(0.0);
            let t_max = table
                .times_s
                .last()
                .copied()
                .unwrap_or(1.0)
                .max(t_min + 1e-9);
            let mut y_max = 0.0_f64;
            for sp in &table.species {
                for &v in &sp.concentrations {
                    if v.is_finite() && v > y_max {
                        y_max = v;
                    }
                }
            }
            if y_max <= 0.0 {
                y_max = 1.0;
            }
            y_max *= 1.1;

            let map_x = |t: f64| px0 + ((t - t_min) / (t_max - t_min)) * pw;
            let map_y = |c: f64| py0 + ph - (c / y_max).clamp(0.0, 1.0) * ph;

            for (si, sp) in table.species.iter().enumerate() {
                let col = species_role_hex(sp.role);
                let mut pts = String::new();
                for (&t, &c) in table.times_s.iter().zip(sp.concentrations.iter()) {
                    if c.is_finite() {
                        let _ = write!(pts, "{:.1},{:.1} ", map_x(t), map_y(c));
                    }
                }
                let _ = write!(
                    svg,
                    r#"<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}"/>"#
                );
                // Legend item
                let lx = 580.0_f64;
                let ly = 96.0 + (si as f64) * 20.0;
                let _ = write!(
                    svg,
                    r#"<rect x="{lx}" y="{:.1}" width="12" height="3" fill="{col}"/>"#,
                    ly - 4.0
                );
                let _ = write!(
                    svg,
                    r##"<text x="{:.1}" y="{ly}" fill="#e2e8f0" font-size="11">{} ({})</text>"##,
                    lx + 18.0,
                    escape_xml(&sp.name),
                    species_role_label(sp.role)
                );
            }

            // Overlay kinetic fit dashed lines when available
            if let Some(ref fit) = self.kinetic_fit {
                for (si, fit_row) in fit.fitted.iter().enumerate() {
                    let col = SERIES_HEX[si % SERIES_HEX.len()];
                    let mut pts = String::new();
                    for (&t, &c) in fit.times_s.iter().zip(fit_row.iter()) {
                        if c.is_finite() {
                            let _ = write!(pts, "{:.1},{:.1} ", map_x(t), map_y(c));
                        }
                    }
                    let _ = write!(
                        svg,
                        r#"<polyline fill="none" stroke="{col}" stroke-width="1.4" stroke-dasharray="4 3" points="{pts}"/>"#
                    );
                }
                let _ = write!(
                    svg,
                    r##"<text x="580" y="250" fill="#cbd5e1" font-size="11" font-weight="600">Model: {}</text>"##,
                    escape_xml(kinetic_model_label(fit.model))
                );
                let _ = write!(
                    svg,
                    r##"<text x="580" y="268" fill="#94a3b8" font-size="11">R2 = {:.4} | AICc = {:.1} | BIC = {:.1}</text>"##,
                    fit.r_squared, fit.aicc, fit.bic
                );
            }

            let _ = write!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" fill="#94a3b8" font-size="11" text-anchor="middle">Time (s)</text>"##,
                px0 + pw * 0.5,
                py0 + ph + 18.0
            );
        } else {
            let _ = write!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" fill="#64748b" font-size="12" text-anchor="middle">No ROI trajectories extracted</text>"##,
                px0 + pw * 0.5,
                py0 + ph * 0.5
            );
        }

        // Panel B: Residuals strip (bottom-left)
        let ry0 = 308.0_f64;
        let rh = 76.0_f64;
        let _ = write!(
            svg,
            r##"<rect x="{px0}" y="{ry0}" width="{pw}" height="{rh}" fill="#111c2d" stroke="#334155" stroke-width="1"/>"##
        );
        let mid_y = ry0 + rh * 0.5;
        let _ = write!(
            svg,
            r##"<line x1="{px0}" y1="{mid_y}" x2="{:.1}" y2="{mid_y}" stroke="#475569" stroke-dasharray="3 3"/>"##,
            px0 + pw
        );
        if let Some(ref fit) = self.kinetic_fit {
            let t_min = fit.times_s.first().copied().unwrap_or(0.0);
            let t_max = fit.times_s.last().copied().unwrap_or(1.0).max(t_min + 1e-9);
            let max_abs = fit
                .residuals
                .iter()
                .flat_map(|r| r.iter())
                .fold(
                    0.0_f64,
                    |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc },
                )
                .max(1e-6);
            for (si, row) in fit.residuals.iter().enumerate() {
                let col = SERIES_HEX[si % SERIES_HEX.len()];
                for (&t, &r) in fit.times_s.iter().zip(row.iter()) {
                    if r.is_finite() {
                        let x = px0 + ((t - t_min) / (t_max - t_min)) * pw;
                        let y = mid_y - (r / max_abs) * (rh * 0.42);
                        let _ = write!(
                            svg,
                            r#"<circle cx="{x:.1}" cy="{y:.1}" r="2.2" fill="{col}"/>"#
                        );
                    }
                }
            }
            let _ = write!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" fill="#94a3b8" font-size="10">Residuals (max |e| = {:.3e})</text>"##,
                px0 + 6.0,
                ry0 + 13.0,
                max_abs
            );
        }

        if let Some(ref mcr) = self.mcr_result {
            let _ = write!(
                svg,
                r##"<text x="580" y="330" fill="#cbd5e1" font-size="11" font-weight="600">MCR-ALS (rank {})</text>"##,
                mcr.rank
            );
            let _ = write!(
                svg,
                r##"<text x="580" y="348" fill="#94a3b8" font-size="11">LOF = {:.2}% | R2 = {:.4} | it = {}</text>"##,
                mcr.lof_pct, mcr.r_squared, mcr.iterations
            );
        }

        svg.push_str("</svg>");
        svg
    }

    /// Render a standalone HTML5 dossier embedding the SVG figure and all quantitative tables.
    pub fn render_html_dossier(&self) -> String {
        let title = self
            .series
            .as_ref()
            .map(|s| s.label.as_str())
            .unwrap_or("Reaction Monitoring Report");
        let svg = self.render_svg_report();
        let mut html = String::with_capacity(8192);
        let _ = write!(
            html,
            r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FERRIC Reaction Monitoring — {}</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:ui-sans-serif,system-ui,sans-serif; margin:24px; }}
  h1,h2 {{ color:#f8fafc; }}
  table {{ border-collapse:collapse; width:100%; margin:12px 0 24px 0; font-size:13px; }}
  th,td {{ border:1px solid #334155; padding:6px 10px; text-align:left; }}
  th {{ background:#1e293b; color:#cbd5e1; }}
  .svg-wrap {{ margin:16px 0; }}
</style>
</head>
<body>
<h1>FERRIC Reaction Monitoring Dossier</h1>
<p>Series: <strong>{}</strong> | Source: {}</p>
<div class="svg-wrap">{svg}</div>
"#,
            escape_xml(title),
            escape_xml(title),
            escape_xml(&self.source_note)
        );

        let warnings = self.collected_warnings();
        if !warnings.is_empty() {
            html.push_str("<h2>Warnings</h2><ul>");
            for w in &warnings {
                let _ = write!(html, "<li>{}</li>", escape_xml(w));
            }
            html.push_str("</ul>");
        }

        if let Some(ref dr) = self.drift_report {
            let _ = write!(
                html,
                "<h2>Drift Detection (Benjamini-Hochberg FDR alpha = {:.3})</h2>\
<p>is_reacting = <strong>{}</strong> | timepoints = {} | duration = {:.1} s | growing = {} | decaying = {} | intermediate = {} | shift_drift = {}</p>",
                dr.fdr_alpha,
                dr.is_reacting,
                dr.n_timepoints,
                dr.duration_s,
                dr.growing_count,
                dr.decaying_count,
                dr.intermediate_count,
                dr.shift_drift_count
            );
            html.push_str("<table><tr><th>ID</th><th>ppm</th><th>Trend</th><th>Role</th><th>tau</th><th>q / q_turn</th><th>Slope/min</th><th>S/N</th><th>Max d-shift</th></tr>");
            for obs in &dr.observations {
                let q_cell = if is_turnaround_trend(obs.trend) {
                    format!("q_turn={:.3e}", obs.turn_q_value.unwrap_or(obs.q_value))
                } else {
                    format!("{:.3e}", obs.q_value)
                };
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{:.3}</td><td>{}</td><td>{}</td><td>{:.3}</td><td>{}</td><td>{:.3e}</td><td>{:.2}</td><td>{:.4}</td></tr>",
                    escape_xml(&obs.id),
                    obs.center_ppm,
                    trend_kind_label(obs.trend),
                    species_role_label(obs.suggested_role),
                    obs.mann_kendall.tau,
                    q_cell,
                    obs.slope_per_min,
                    obs.slope_to_noise,
                    obs.max_shift_drift_ppm
                );
            }
            html.push_str("</table>");
        }

        if !self.model_comparison.is_empty() {
            html.push_str("<h2>Kinetic Model Comparison (AICc / BIC)</h2>");
            html.push_str("<table><tr><th>Model</th><th>k</th><th>RMSE</th><th>R2</th><th>AICc</th><th>BIC</th><th>Akaike Weight</th></tr>");
            for row in &self.model_comparison {
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{}</td><td>{:.4e}</td><td>{:.5}</td><td>{:.2}</td><td>{:.2}</td><td>{:.3}</td></tr>",
                    escape_xml(kinetic_model_label(row.model)),
                    row.num_params,
                    row.rmse,
                    row.r_squared,
                    row.aicc,
                    row.bic,
                    row.akaike_weight
                );
            }
            html.push_str("</table>");
        }

        if let Some(ref fit) = self.kinetic_fit {
            let _ = write!(
                html,
                "<h2>Selected Fit: {}</h2>\
<p>RMSE = {:.4e} | R2 = {:.5} | max mass-balance error = {:.2}%</p>\
<table><tr><th>Parameter</th><th>Value</th><th>SE</th><th>Wald 95% CI</th><th>Unit</th></tr>",
                escape_xml(kinetic_model_label(fit.model)),
                fit.rmse,
                fit.r_squared,
                fit.mass_balance_max_err_pct
            );
            for p in &fit.parameters {
                let ci_lo = format_display_ci95_lo(&p.name, &p.unit, p.ci95_lo);
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{:.5e}</td><td>{:.3e}</td><td>[{:.4e}, {:.4e}]</td><td>{}</td></tr>",
                    escape_xml(&p.name),
                    p.value,
                    p.std_err,
                    ci_lo,
                    p.ci95_hi,
                    escape_xml(&p.unit)
                );
            }
            html.push_str("</table>");
        }

        let conv = self.conversion_rows();
        if !conv.is_empty() {
            html.push_str("<h2>Conversion &amp; Mass Balance</h2>");
            html.push_str("<table><tr><th>Species</th><th>Role</th><th>c(0)</th><th>c(end)</th><th>Change (%)</th></tr>");
            for (name, role, c0, c_end, pct) in conv {
                let pct_str = pct
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "n/a".to_string());
                let _ = write!(
                    html,
                    "<tr><td>{}</td><td>{}</td><td>{:.4}</td><td>{:.4}</td><td>{}</td></tr>",
                    escape_xml(&name),
                    species_role_label(role),
                    c0,
                    c_end,
                    pct_str
                );
            }
            html.push_str("</table>");
        }

        if let Some(ref mcr) = self.mcr_result {
            let _ = write!(
                html,
                "<h2>MCR-ALS Curve Resolution</h2>\
<p>Rank = {} | LOF = {:.3}% | R2 = {:.5} | iterations = {} | converged = {}</p>",
                mcr.rank, mcr.lof_pct, mcr.r_squared, mcr.iterations, mcr.converged
            );
        }

        html.push_str("</body></html>");
        html
    }

    /// Render the full interactive Reaction Monitoring Studio inside `ui`.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        stack1d_trace_count: usize,
    ) -> Vec<ReactionPanelAction> {
        let mut actions = Vec::new();
        let avail = ui.available_rect_before_wrap();
        self.last_canvas_rect = Some(avail);

        // Header bar with demo loaders, import, drift chip, and export
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(
                egui::RichText::new("Reaction Monitoring Studio")
                    .size(15.0)
                    .strong(),
            );

            self.draw_drift_chip(ui);

            if ui
                .button(egui::RichText::new("5-Comp Demo").size(12.0))
                .on_hover_text("Load synthetic A + B -> I -> P + IS reacting mixture")
                .clicked()
            {
                match self.load_demo_five_component() {
                    Ok(()) => actions.push(ReactionPanelAction::LoadedDemo("5-component")),
                    Err(e) => self.last_error = Some(e),
                }
            }
            if ui
                .button(egui::RichText::new("Stationary Control").size(12.0))
                .on_hover_text("Load synthetic non-reacting control series")
                .clicked()
            {
                match self.load_demo_stationary_control() {
                    Ok(()) => actions.push(ReactionPanelAction::LoadedDemo("stationary_control")),
                    Err(e) => self.last_error = Some(e),
                }
            }
            let can_import_stack = stack1d_trace_count >= 2;
            if ui
                .add_enabled(
                    can_import_stack,
                    egui::Button::new(
                        egui::RichText::new(format!("Import 1D Stack ({stack1d_trace_count})"))
                            .size(12.0),
                    ),
                )
                .on_hover_text("Import 2+ spectra from the open 1D Stack panel")
                .clicked()
            {
                actions.push(ReactionPanelAction::RequestImportFromStack1d);
            }
            if ui
                .button(egui::RichText::new("Paste CSV/JCAMP").size(12.0))
                .clicked()
            {
                self.paste_open = !self.paste_open;
            }
            if ui
                .button(egui::RichText::new("Export SVG").size(12.0))
                .clicked()
            {
                let svg = self.render_svg_report();
                self.last_exported_svg = Some(svg.clone());
                self.last_status = format!("Rendered SVG report ({} bytes).", svg.len());
                actions.push(ReactionPanelAction::ExportedDossier {
                    filename: "reaction_monitoring.svg".to_string(),
                    content: svg,
                    mime: "image/svg+xml",
                });
            }
            if ui
                .button(egui::RichText::new("Export HTML").size(12.0))
                .clicked()
            {
                let html = self.render_html_dossier();
                self.last_exported_html = Some(html.clone());
                self.last_status =
                    format!("Rendered standalone HTML dossier ({} bytes).", html.len());
                actions.push(ReactionPanelAction::ExportedDossier {
                    filename: "reaction_dossier.html".to_string(),
                    content: html,
                    mime: "text/html",
                });
            }
        });

        if self.paste_open {
            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgb(18, 25, 38))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Label:").size(11.5));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.paste_label)
                                .desired_width(150.0),
                        );
                        ui.radio_value(&mut self.paste_format_jcamp, false, "Stacked CSV/TSV");
                        ui.radio_value(&mut self.paste_format_jcamp, true, "Stacked JCAMP (.jdx)");
                        if ui.button("Import").clicked() {
                            let res = if self.paste_format_jcamp {
                                self.import_jcamp_str(&self.paste_label.clone(), &self.paste_buffer.clone())
                            } else {
                                self.import_csv_str(&self.paste_label.clone(), &self.paste_buffer.clone())
                            };
                            match res {
                                Ok(_) => self.paste_open = false,
                                Err(e) => self.last_error = Some(e),
                            }
                        }
                        if ui.button("Close").clicked() {
                            self.paste_open = false;
                        }
                    });
                    ui.add(
                        egui::TextEdit::multiline(&mut self.paste_buffer)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY)
                            .hint_text("Paste stacked CSV (ppm, t0, t60, ...) or multi-block JCAMP-DX v5.0 text"),
                    );
                });
        }

        if let Some(ref err) = self.last_error {
            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgb(68, 24, 30))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!("Error: {err}"))
                            .size(11.5)
                            .color(egui::Color32::from_rgb(254, 202, 202)),
                    );
                });
        }

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for tab in ReactionPanelTab::ALL {
                let selected = self.active_tab == tab;
                let text = egui::RichText::new(tab.label()).size(12.0);
                let text = if selected { text.strong() } else { text };
                if ui.add(egui::Button::selectable(selected, text)).clicked() {
                    self.active_tab = tab;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(&self.last_status)
                        .size(11.0)
                        .color(egui::Color32::from_rgb(148, 163, 184)),
                );
            });
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("reaction_monitor_body_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| match self.active_tab {
                ReactionPanelTab::Overview => self.draw_overview_tab(ui),
                ReactionPanelTab::Spectra => self.draw_spectra_tab(ui, 360.0),
                ReactionPanelTab::Rois => self.draw_rois_tab(ui),
                ReactionPanelTab::Kinetics => self.draw_kinetics_tab(ui),
                ReactionPanelTab::McrAls => self.draw_mcr_tab(ui),
                ReactionPanelTab::MassBalance => self.draw_mass_balance_tab(ui),
                ReactionPanelTab::DriftAlerts => self.draw_drift_tab(ui),
            });

        actions
    }

    fn draw_drift_chip(&mut self, ui: &mut egui::Ui) {
        let (label, fill, fg) = match &self.drift_report {
            Some(r) if r.is_reacting => {
                let n =
                    r.growing_count + r.decaying_count + r.intermediate_count + r.shift_drift_count;
                (
                    format!("Drift Alert: {n} flagged"),
                    egui::Color32::from_rgb(92, 48, 16),
                    egui::Color32::from_rgb(253, 224, 71),
                )
            }
            Some(_) => (
                "Stationary Control".to_string(),
                egui::Color32::from_rgb(20, 62, 42),
                egui::Color32::from_rgb(134, 239, 172),
            ),
            None => (
                "No Drift Report".to_string(),
                egui::Color32::from_rgb(30, 41, 59),
                egui::Color32::from_rgb(148, 163, 184),
            ),
        };
        let resp = ui.add(
            egui::Button::new(egui::RichText::new(label).size(11.0).strong().color(fg))
                .fill(fill)
                .corner_radius(4.0),
        );
        if resp.clicked() {
            self.active_tab = ReactionPanelTab::DriftAlerts;
        }
    }

    fn draw_warnings_banner(&self, ui: &mut egui::Ui) {
        let warnings = self.collected_warnings();
        if warnings.is_empty() {
            return;
        }
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(66, 42, 12))
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgb(180, 120, 32),
            ))
            .corner_radius(4.0)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!("Warnings ({})", warnings.len()))
                        .size(12.0)
                        .strong()
                        .color(egui::Color32::from_rgb(253, 224, 71)),
                );
                for w in &warnings {
                    ui.label(
                        egui::RichText::new(format!("- {w}"))
                            .size(11.0)
                            .color(egui::Color32::from_rgb(254, 240, 138)),
                    );
                }
            });
        ui.add_space(4.0);
    }

    fn draw_stationary_banner(&self, ui: &mut egui::Ui) {
        let fit_no_rxn = self
            .kinetic_fit
            .as_ref()
            .is_some_and(|f| f.model == KineticModelKind::NoReaction);
        let drift_stationary = self.drift_report.as_ref().is_some_and(|d| !d.is_reacting);
        if !fit_no_rxn && !drift_stationary {
            return;
        }
        let body = if fit_no_rxn && drift_stationary {
            "Drift detection found no reacting species and the selected model is No Reaction / Constant ([X](t) = X0). No kinetic mechanism is claimed."
        } else if fit_no_rxn {
            "Selected kinetic model is No Reaction / Constant ([X](t) = X0). No kinetic mechanism is claimed."
        } else {
            "Drift detection found no statistically significant reacting species (stationary control). Treat kinetic parameters cautiously and prefer No Reaction."
        };
        egui::Frame::group(ui.style())
            .fill(egui::Color32::from_rgb(18, 52, 46))
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgb(52, 211, 153),
            ))
            .corner_radius(4.0)
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new("No Reaction / Stationary")
                        .size(13.0)
                        .strong()
                        .color(egui::Color32::from_rgb(134, 239, 172)),
                );
                ui.label(
                    egui::RichText::new(body)
                        .size(11.5)
                        .color(egui::Color32::from_rgb(209, 250, 229)),
                );
            });
        ui.add_space(4.0);
    }

    fn draw_overview_tab(&mut self, ui: &mut egui::Ui) {
        if self.series.is_none() {
            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgb(18, 25, 38))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(
                            "Load the 5-component reacting mixture demo, stationary control, open 1D stack, or stacked CSV/JCAMP to begin.",
                        )
                        .size(12.5),
                    );
                });
            return;
        }
        self.draw_stationary_banner(ui);
        self.draw_warnings_banner(ui);
        self.draw_spectra_tab(ui, 240.0);
        ui.add_space(6.0);
        self.draw_kinetics_plot_and_summary(ui, 210.0, 115.0);
    }

    fn draw_spectra_tab(&mut self, ui: &mut egui::Ui, plot_height: f32) {
        let Some(ref series) = self.series else {
            ui.label("No reaction series loaded.");
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.display_mode,
                SpectrumDisplayMode::Waterfall,
                SpectrumDisplayMode::Waterfall.label(),
            );
            ui.selectable_value(
                &mut self.display_mode,
                SpectrumDisplayMode::Heatmap,
                SpectrumDisplayMode::Heatmap.label(),
            );
            ui.label(
                egui::RichText::new(format!(
                    "{} | {} timepoints | {:.0} s",
                    series.label,
                    series.points.len(),
                    series.points.last().map(|p| p.time_s).unwrap_or(0.0)
                ))
                .size(11.0)
                .monospace()
                .weak(),
            );
            if self.display_mode == SpectrumDisplayMode::Waterfall {
                ui.add(egui::Slider::new(&mut self.waterfall_step_px, 2.0..=28.0).text("Step"));
                ui.add(egui::Slider::new(&mut self.waterfall_tilt_px, 0.0..=24.0).text("Tilt"));
            }
        });

        let width = ui.available_width().max(260.0);
        let (rect, _) =
            ui.allocate_exact_size(egui::vec2(width, plot_height), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(45, 58, 78)),
            egui::StrokeKind::Inside,
        );

        let plot = egui::Rect::from_min_max(
            egui::pos2(rect.left() + 44.0, rect.top() + 20.0),
            egui::pos2(rect.right() - 16.0, rect.bottom() - 36.0),
        );
        if plot.width() < 20.0 || plot.height() < 20.0 || series.points.is_empty() {
            return;
        }
        let axis = &series.points[0].spectrum.axis;
        let ppm_max = axis.max_ppm();
        let ppm_min = axis.min_ppm();
        let span = (ppm_max - ppm_min).max(1e-6);

        let n = series.points.len();
        let show_n = n.min(self.waterfall_max_traces.max(2));
        let eff_tilt_x = self.waterfall_tilt_px * 0.4;
        let max_offset_x = eff_tilt_x * ((show_n.saturating_sub(1)) as f32);
        let usable_w = (plot.width() - max_offset_x).max(40.0);
        let raw_max_dy = ((show_n.saturating_sub(1)) as f32 * self.waterfall_step_px).max(0.0);
        let max_allowed_dy = plot.height() * 0.65;
        let eff_step_y = if raw_max_dy > max_allowed_dy && show_n > 1 {
            max_allowed_dy / (show_n - 1) as f32
        } else {
            self.waterfall_step_px
        };
        let back_shift_x = ((show_n.saturating_sub(1)) as f32) * eff_tilt_x;
        let back_shift_y = ((show_n.saturating_sub(1)) as f32) * eff_step_y;

        // Draw ROI bands behind spectra (tilt-skewed parallelograms in Waterfall mode)
        for (ri, roi) in self.rois.iter().enumerate() {
            let base_col = series_color(ri);
            let fill_col = base_col.gamma_multiply(0.15);
            let edge_stroke = egui::Stroke::new(0.8, base_col.gamma_multiply(0.42));
            match self.display_mode {
                SpectrumDisplayMode::Waterfall => {
                    let x0_f = plot.left() + ((ppm_max - roi.hi_ppm) / span) as f32 * usable_w;
                    let x1_f = plot.left() + ((ppm_max - roi.lo_ppm) / span) as f32 * usable_w;
                    let xf_lo = x0_f.min(x1_f).clamp(plot.left(), plot.left() + usable_w);
                    let xf_hi = x0_f.max(x1_f).clamp(plot.left(), plot.left() + usable_w);
                    let front_y = plot.bottom();
                    let back_y = front_y - back_shift_y;
                    let quad = vec![
                        egui::pos2(xf_lo, front_y),
                        egui::pos2(xf_hi, front_y),
                        egui::pos2(xf_hi + back_shift_x, back_y),
                        egui::pos2(xf_lo + back_shift_x, back_y),
                    ];
                    painter.add(egui::Shape::convex_polygon(quad, fill_col, edge_stroke));
                    // ROI label cleanly on the front axis strip (above ppm ticks)
                    painter.text(
                        egui::pos2(0.5 * (xf_lo + xf_hi), plot.bottom() + 2.0),
                        egui::Align2::CENTER_TOP,
                        &roi.name,
                        egui::FontId::proportional(11.0),
                        base_col,
                    );
                }
                SpectrumDisplayMode::Heatmap => {
                    let x0 = plot.left() + ((ppm_max - roi.hi_ppm) / span) as f32 * plot.width();
                    let x1 = plot.left() + ((ppm_max - roi.lo_ppm) / span) as f32 * plot.width();
                    let band = egui::Rect::from_min_max(
                        egui::pos2(x0.min(x1).clamp(plot.left(), plot.right()), plot.top()),
                        egui::pos2(x0.max(x1).clamp(plot.left(), plot.right()), plot.bottom()),
                    );
                    painter.rect_filled(band, 0.0, fill_col);
                    painter.text(
                        egui::pos2(band.center().x, rect.top() + 3.0),
                        egui::Align2::CENTER_TOP,
                        &roi.name,
                        egui::FontId::proportional(11.0),
                        base_col,
                    );
                }
            }
        }

        let mut g_max = 0.0_f64;
        for pt in &series.points {
            for &v in &pt.spectrum.real {
                if v.is_finite() && v > g_max {
                    g_max = v;
                }
            }
        }
        if g_max <= 0.0 {
            g_max = 1.0;
        }

        match self.display_mode {
            SpectrumDisplayMode::Waterfall => {
                let step_idx = if show_n > 1 {
                    ((n - 1) as f64) / ((show_n - 1) as f64)
                } else {
                    1.0
                };
                let amp_h = (plot.height() * 0.42).max(20.0);
                for s in (0..show_n).rev() {
                    let ti = ((s as f64 * step_idx).round() as usize).min(n - 1);
                    let pt = &series.points[ti];
                    let frac = if show_n > 1 {
                        s as f32 / (show_n - 1) as f32
                    } else {
                        0.0
                    };
                    let base_y = plot.bottom() - s as f32 * eff_step_y;
                    let dx = s as f32 * eff_tilt_x;
                    let col = plasma_color(0.2 + 0.75 * frac);
                    let n_bins = pt.spectrum.real.len();
                    let stride = (n_bins / 320).max(1);
                    let mut line = Vec::with_capacity(n_bins / stride + 1);
                    for i in (0..n_bins).step_by(stride) {
                        let ppm = pt.spectrum.axis.index_to_ppm(i as f64);
                        let x = plot.left() + dx + ((ppm_max - ppm) / span) as f32 * usable_w;
                        let y =
                            base_y - (pt.spectrum.real[i] / g_max).clamp(-0.2, 1.0) as f32 * amp_h;
                        line.push(egui::pos2(x, y));
                    }
                    painter.add(egui::Shape::line(line, egui::Stroke::new(1.2, col)));
                }
            }
            SpectrumDisplayMode::Heatmap => {
                let n_rows = series.points.len();
                let n_cols = series.points[0].spectrum.real.len().clamp(2, 180);
                let cell_w = plot.width() / n_cols as f32;
                let cell_h = plot.height() / n_rows as f32;
                for (r, pt) in series.points.iter().enumerate() {
                    let src_n = pt.spectrum.real.len();
                    let y0 = plot.bottom() - (r + 1) as f32 * cell_h;
                    for c in 0..n_cols {
                        let i0 = c * src_n / n_cols;
                        let i1 = ((c + 1) * src_n / n_cols).max(i0 + 1).min(src_n);
                        let mut mx = 0.0_f64;
                        for &v in &pt.spectrum.real[i0..i1] {
                            if v > mx {
                                mx = v;
                            }
                        }
                        let norm = (mx / g_max).clamp(0.0, 1.0).sqrt() as f32;
                        let cell = egui::Rect::from_min_size(
                            egui::pos2(plot.left() + c as f32 * cell_w, y0),
                            egui::vec2(cell_w + 0.5, cell_h + 0.5),
                        );
                        painter.rect_filled(cell, 0.0, plasma_color(norm));
                    }
                }
            }
        }

        // X-axis ppm ticks (aligned to front trace in Waterfall mode)
        let tick_w = match self.display_mode {
            SpectrumDisplayMode::Waterfall => usable_w,
            SpectrumDisplayMode::Heatmap => plot.width(),
        };
        for k in 0..=4 {
            let f = k as f64 / 4.0;
            let ppm = ppm_max - f * (ppm_max - ppm_min);
            let x = plot.left() + f as f32 * tick_w;
            painter.text(
                egui::pos2(x, rect.bottom() - 3.0),
                egui::Align2::CENTER_BOTTOM,
                format!("{ppm:.1} ppm"),
                egui::FontId::monospace(11.0),
                egui::Color32::from_rgb(148, 163, 184),
            );
        }
    }

    fn draw_rois_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Auto-Tag from Drift").clicked() {
                self.auto_populate_rois_from_drift();
            }
            if ui.button("Recompute Trajectories & Fits").clicked() {
                match self.recompute_trajectories() {
                    Ok(()) => {
                        let _ = self.recompute_kinetics();
                    }
                    Err(e) => self.last_error = Some(e),
                }
            }
            ui.label(egui::RichText::new("Ref Conc:").size(11.5));
            ui.add(
                egui::DragValue::new(&mut self.ref_concentration)
                    .speed(0.05)
                    .range(0.001..=10000.0),
            );
            ui.add(egui::TextEdit::singleline(&mut self.concentration_unit).desired_width(48.0));
        });
        ui.separator();

        let mut remove_idx = None;
        egui::Grid::new("reaction_roi_grid")
            .striped(true)
            .num_columns(7)
            .show(ui, |ui| {
                ui.strong("Name");
                ui.strong("Role");
                ui.strong("Lo (ppm)");
                ui.strong("Hi (ppm)");
                ui.strong("Protons");
                ui.strong("IS Ref");
                ui.strong("Action");
                ui.end_row();

                for (idx, roi) in self.rois.iter_mut().enumerate() {
                    let swatch = series_color(idx);
                    ui.horizontal(|ui| {
                        let (sr, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        ui.painter().rect_filled(sr, 2.0, swatch);
                        ui.add(egui::TextEdit::singleline(&mut roi.name).desired_width(68.0));
                    });
                    egui::ComboBox::from_id_salt(("roi_role_cb", idx))
                        .selected_text(species_role_label(roi.role))
                        .width(120.0)
                        .show_ui(ui, |ui| {
                            for role in ALL_SPECIES_ROLES {
                                ui.selectable_value(&mut roi.role, role, species_role_label(role));
                            }
                        });
                    ui.add(egui::DragValue::new(&mut roi.lo_ppm).speed(0.01));
                    ui.add(egui::DragValue::new(&mut roi.hi_ppm).speed(0.01));
                    ui.add(
                        egui::DragValue::new(&mut roi.proton_count)
                            .speed(0.5)
                            .range(0.1..=100.0),
                    );
                    let is_ref = self.ref_roi_name.as_deref() == Some(roi.name.as_str());
                    if ui
                        .selectable_label(is_ref, if is_ref { "Ref" } else { "Set" })
                        .clicked()
                    {
                        self.ref_roi_name = if is_ref { None } else { Some(roi.name.clone()) };
                    }
                    if ui.small_button("Delete").clicked() {
                        remove_idx = Some(idx);
                    }
                    ui.end_row();
                }
            });
        if let Some(i) = remove_idx {
            self.remove_roi(i);
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label("Add ROI:");
            ui.add(
                egui::TextEdit::singleline(&mut self.new_roi_name)
                    .hint_text("Name")
                    .desired_width(80.0),
            );
            egui::ComboBox::from_id_salt("new_roi_role_cb")
                .selected_text(species_role_label(self.new_roi_role))
                .width(115.0)
                .show_ui(ui, |ui| {
                    for role in ALL_SPECIES_ROLES {
                        ui.selectable_value(&mut self.new_roi_role, role, species_role_label(role));
                    }
                });
            ui.add(
                egui::DragValue::new(&mut self.new_roi_lo)
                    .speed(0.01)
                    .prefix("lo:"),
            );
            ui.add(
                egui::DragValue::new(&mut self.new_roi_hi)
                    .speed(0.01)
                    .prefix("hi:"),
            );
            ui.add(
                egui::DragValue::new(&mut self.new_roi_protons)
                    .speed(0.5)
                    .range(0.1..=100.0)
                    .prefix("nH:"),
            );
            if ui.button("Add").clicked() {
                let roi = RoiSpec {
                    name: self.new_roi_name.clone(),
                    role: self.new_roi_role,
                    lo_ppm: self.new_roi_lo,
                    hi_ppm: self.new_roi_hi,
                    proton_count: self.new_roi_protons,
                };
                if let Err(e) = self.add_roi(roi) {
                    self.last_error = Some(e);
                } else {
                    self.new_roi_name.clear();
                }
            }
        });
    }

    fn draw_kinetics_tab(&mut self, ui: &mut egui::Ui) {
        self.draw_stationary_banner(ui);
        self.draw_warnings_banner(ui);
        ui.horizontal_wrapped(|ui| {
            if ui.button("Fit & Rank All Models (AICc/BIC)").clicked() {
                if let Err(e) = self.recompute_kinetics() {
                    self.last_error = Some(e);
                }
            }
        });
        ui.add_space(4.0);
        self.draw_kinetics_plot_and_summary(ui, 240.0, 125.0);

        if !self.model_comparison.is_empty() {
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("Model Comparison (AICc / BIC)")
                    .size(13.0)
                    .strong(),
            );
            let mut clicked_model = None;
            egui::Grid::new("reaction_model_cmp_grid")
                .striped(true)
                .num_columns(7)
                .show(ui, |ui| {
                    ui.strong("Model");
                    ui.strong("Params");
                    ui.strong("RMSE");
                    ui.strong("R2");
                    ui.strong("AICc");
                    ui.strong("BIC");
                    ui.strong("Weight");
                    ui.end_row();
                    for row in &self.model_comparison {
                        let is_sel = self.selected_model == Some(row.model);
                        if ui
                            .selectable_label(is_sel, kinetic_model_label(row.model))
                            .clicked()
                        {
                            clicked_model = Some(row.model);
                        }
                        ui.label(format!("{}", row.num_params));
                        ui.label(egui::RichText::new(format!("{:.3e}", row.rmse)).monospace());
                        ui.label(egui::RichText::new(format!("{:.4}", row.r_squared)).monospace());
                        ui.label(egui::RichText::new(format!("{:.2}", row.aicc)).monospace());
                        ui.label(egui::RichText::new(format!("{:.2}", row.bic)).monospace());
                        ui.label(
                            egui::RichText::new(format!("{:.3}", row.akaike_weight)).monospace(),
                        );
                        ui.end_row();
                    }
                });
            if let Some(m) = clicked_model {
                if let Err(e) = self.fit_selected_model(m) {
                    self.last_error = Some(e);
                }
            }
        }
    }

    fn draw_kinetics_plot_and_summary(&self, ui: &mut egui::Ui, conc_h: f32, res_h: f32) {
        let Some(ref table) = self.trajectories else {
            ui.label(
                "Extract ROI trajectories first to view concentration profiles and kinetic fits.",
            );
            return;
        };

        // Color-matched species legend matching the ROI table (SERIES_PALETTE)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            ui.label(
                egui::RichText::new("Legend:")
                    .size(11.0)
                    .strong()
                    .color(egui::Color32::from_rgb(148, 163, 184)),
            );
            for (si, sp) in table.species.iter().enumerate() {
                let col = self.roi_color_for_name(&sp.name, si);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let (sw, _) =
                        ui.allocate_exact_size(egui::vec2(12.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(sw.center(), 4.0, col);
                    ui.label(
                        egui::RichText::new(format!(
                            "{} ({})",
                            sp.name,
                            species_role_label(sp.role)
                        ))
                        .size(11.0)
                        .color(egui::Color32::from_rgb(226, 232, 240)),
                    );
                });
            }
            if self.kinetic_fit.is_some() {
                ui.label(
                    egui::RichText::new("(dots = obs, line = fit)")
                        .size(11.0)
                        .color(egui::Color32::from_rgb(148, 163, 184)),
                );
            }
        });
        ui.add_space(2.0);

        let width = ui.available_width().max(260.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, conc_h), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
        painter.rect_stroke(
            rect,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(45, 58, 78)),
            egui::StrokeKind::Inside,
        );

        let left_m = 62.0_f32;
        let right_m = 16.0_f32;
        let top_m = 26.0_f32;
        let bottom_m = 32.0_f32;
        let plot = egui::Rect::from_min_max(
            egui::pos2(rect.left() + left_m, rect.top() + top_m),
            egui::pos2(rect.right() - right_m, rect.bottom() - bottom_m),
        );

        let t_min = table.times_s.first().copied().unwrap_or(0.0);
        let t_max = table
            .times_s
            .last()
            .copied()
            .unwrap_or(1.0)
            .max(t_min + 1e-9);
        let duration_s = t_max - t_min;
        let use_minutes = duration_s > 300.0;
        let t_scale = if use_minutes { 1.0 / 60.0 } else { 1.0 };
        let x_axis_title = if use_minutes {
            "Time (min)"
        } else {
            "Time (s)"
        };

        let mut y_max = 0.0_f64;
        for sp in &table.species {
            for &c in &sp.concentrations {
                if c.is_finite() && c > y_max {
                    y_max = c;
                }
            }
        }
        if let Some(ref fit) = self.kinetic_fit {
            for row in &fit.fitted {
                for &c in row {
                    if c.is_finite() && c > y_max {
                        y_max = c;
                    }
                }
            }
        }
        if y_max <= 0.0 {
            y_max = 1.0;
        }
        y_max *= 1.1;

        let tick_color = egui::Color32::from_rgb(148, 163, 184);
        let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(30, 41, 59));
        let border_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(51, 65, 85));

        // Top-left Y-axis label and unit (inside reserved top margin)
        painter.text(
            egui::pos2(rect.left() + 8.0, rect.top() + 6.0),
            egui::Align2::LEFT_TOP,
            format!("Conc ({})", table.concentration_unit),
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(203, 213, 225),
        );

        let y_ticks = compute_nice_ticks(0.0, y_max, 5);
        let y_step = y_ticks
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .find(|&d| d > 0.0)
            .unwrap_or(1.0);
        let t_disp_min = t_min * t_scale;
        let t_disp_max = t_max * t_scale;
        let x_ticks = compute_nice_ticks(t_disp_min, t_disp_max, 5);
        let x_step = x_ticks
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .find(|&d| d > 0.0)
            .unwrap_or(1.0);

        let y_labels = format_axis_ticks_consistent(&y_ticks, y_step);
        let x_labels = format_axis_ticks_consistent(&x_ticks, x_step);

        // Plot gridlines and "nice" rounded numeric ticks (1, 2, 5 × 10^k)
        for (&y_val, y_lbl) in y_ticks.iter().zip(y_labels.iter()) {
            let frac = (y_val / y_max).clamp(0.0, 1.0) as f32;
            let y = plot.bottom() - frac * plot.height();
            painter.line_segment(
                [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
                grid_stroke,
            );
            painter.text(
                egui::pos2(plot.left() - 6.0, y),
                egui::Align2::RIGHT_CENTER,
                y_lbl,
                egui::FontId::monospace(11.0),
                tick_color,
            );
        }
        for (&t_val, x_lbl) in x_ticks.iter().zip(x_labels.iter()) {
            let frac = ((t_val - t_disp_min) / (t_disp_max - t_disp_min).max(1e-12)).clamp(0.0, 1.0)
                as f32;
            let x = plot.left() + frac * plot.width();
            painter.line_segment(
                [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
                grid_stroke,
            );
            painter.text(
                egui::pos2(x, plot.bottom() + 2.0),
                egui::Align2::CENTER_TOP,
                x_lbl,
                egui::FontId::monospace(11.0),
                tick_color,
            );
        }
        painter.rect_stroke(plot, 0.0, border_stroke, egui::StrokeKind::Inside);
        painter.text(
            egui::pos2(plot.center().x, rect.bottom() - 3.0),
            egui::Align2::CENTER_BOTTOM,
            x_axis_title,
            egui::FontId::proportional(11.0),
            tick_color,
        );

        let px_of = |t: f64| plot.left() + ((t - t_min) / (t_max - t_min)) as f32 * plot.width();
        let py_of = |c: f64| plot.bottom() - (c / y_max).clamp(0.0, 1.0) as f32 * plot.height();

        for (si, sp) in table.species.iter().enumerate() {
            let col = self.roi_color_for_name(&sp.name, si);
            for (&t, &c) in table.times_s.iter().zip(sp.concentrations.iter()) {
                if c.is_finite() {
                    painter.circle_filled(egui::pos2(px_of(t), py_of(c)), 3.0, col);
                }
            }
        }

        if let Some(ref fit) = self.kinetic_fit {
            for (si, row) in fit.fitted.iter().enumerate() {
                let col = fit
                    .species_names
                    .get(si)
                    .map(|nm| self.roi_color_for_name(nm, si))
                    .unwrap_or_else(|| series_color(si));
                let pts: Vec<egui::Pos2> = fit
                    .times_s
                    .iter()
                    .zip(row.iter())
                    .filter(|(_, c)| c.is_finite())
                    .map(|(&t, &c)| egui::pos2(px_of(t), py_of(c)))
                    .collect();
                painter.add(egui::Shape::line(pts, egui::Stroke::new(1.8, col)));
            }
        }

        // Synchronized residual plot directly beneath with reserved header margin
        ui.add_space(4.0);
        let (r_rect, _) = ui.allocate_exact_size(egui::vec2(width, res_h), egui::Sense::hover());
        let rp = ui.painter_at(r_rect);
        rp.rect_filled(r_rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
        rp.rect_stroke(
            r_rect,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(45, 58, 78)),
            egui::StrokeKind::Inside,
        );
        let rplot = egui::Rect::from_min_max(
            egui::pos2(r_rect.left() + left_m, r_rect.top() + 26.0),
            egui::pos2(r_rect.right() - right_m, r_rect.bottom() - 32.0),
        );
        let mid_y = rplot.center().y;
        rp.rect_stroke(rplot, 0.0, border_stroke, egui::StrokeKind::Inside);
        draw_dashed_hline(
            &rp,
            rplot.left(),
            rplot.right(),
            mid_y,
            6.0,
            4.0,
            egui::Stroke::new(1.0, egui::Color32::from_rgb(100, 116, 139)),
        );

        // X-axis ticks and label on residual plot (matching "nice" rounded time ticks)
        for (&t_val, x_lbl) in x_ticks.iter().zip(x_labels.iter()) {
            let frac = ((t_val - t_disp_min) / (t_disp_max - t_disp_min).max(1e-12)).clamp(0.0, 1.0)
                as f32;
            let x = rplot.left() + frac * rplot.width();
            rp.line_segment(
                [egui::pos2(x, rplot.top()), egui::pos2(x, rplot.bottom())],
                grid_stroke,
            );
            rp.text(
                egui::pos2(x, rplot.bottom() + 2.0),
                egui::Align2::CENTER_TOP,
                x_lbl,
                egui::FontId::monospace(11.0),
                tick_color,
            );
        }
        rp.text(
            egui::pos2(rplot.center().x, r_rect.bottom() - 3.0),
            egui::Align2::CENTER_BOTTOM,
            x_axis_title,
            egui::FontId::proportional(11.0),
            tick_color,
        );

        if let Some(ref fit) = self.kinetic_fit {
            let max_r = fit
                .residuals
                .iter()
                .flat_map(|r| r.iter())
                .fold(
                    0.0_f64,
                    |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc },
                )
                .max(1e-6);
            // Y-axis ticks (+max_r, 0, -max_r)
            for (y, val) in [
                (rplot.top() + 4.0, max_r),
                (mid_y, 0.0),
                (rplot.bottom() - 4.0, -max_r),
            ] {
                rp.text(
                    egui::pos2(rplot.left() - 6.0, y),
                    egui::Align2::RIGHT_CENTER,
                    format_axis_tick(val),
                    egui::FontId::monospace(11.0),
                    tick_color,
                );
            }
            for (si, row) in fit.residuals.iter().enumerate() {
                let col = fit
                    .species_names
                    .get(si)
                    .map(|nm| self.roi_color_for_name(nm, si))
                    .unwrap_or_else(|| series_color(si));
                for (&t, &res) in fit.times_s.iter().zip(row.iter()) {
                    if res.is_finite() {
                        let x =
                            rplot.left() + ((t - t_min) / (t_max - t_min)) as f32 * rplot.width();
                        let y = mid_y - (res / max_r) as f32 * (rplot.height() * 0.42);
                        rp.circle_filled(egui::pos2(x, y), 2.4, col);
                    }
                }
            }
            // Title strictly in reserved top header strip above rplot.top()
            rp.text(
                egui::pos2(r_rect.left() + 8.0, r_rect.top() + 6.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "Residuals ({}) — {} (R2={:.4}, max |e|={:.2e})",
                    table.concentration_unit,
                    kinetic_model_label(fit.model),
                    fit.r_squared,
                    max_r
                ),
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(203, 213, 225),
            );
            let has_flagged = fit
                .parameters
                .iter()
                .any(|p| p.unidentifiable || p.bound_hit);
            if has_flagged {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(
                        "Model contains unidentifiable or bound-hit parameter(s); prefer a simpler model or No Reaction.",
                    )
                    .size(11.0)
                    .strong()
                    .color(egui::Color32::from_rgb(253, 224, 71)),
                );
            }
            ui.add_space(4.0);
            egui::Grid::new("reaction_fit_params_grid")
                .striped(true)
                .num_columns(5)
                .show(ui, |ui| {
                    ui.strong("Parameter");
                    ui.strong("Value");
                    ui.strong("Wald 95% CI").on_hover_text(
                        "Asymptotic Wald 95% confidence interval; lower bound clamped at 0 for non-negative concentrations.",
                    );
                    ui.strong("Unit");
                    ui.strong("Flag");
                    ui.end_row();
                    for p in &fit.parameters {
                        let ci_lo = format_display_ci95_lo(&p.name, &p.unit, p.ci95_lo);
                        ui.label(&p.name);
                        ui.label(egui::RichText::new(format!("{:.4e}", p.value)).monospace());
                        ui.label(
                            egui::RichText::new(format!("[{ci_lo:.3e}, {:.3e}]", p.ci95_hi))
                                .monospace(),
                        );
                        ui.label(&p.unit);
                        if p.bound_hit {
                            let tip = param_flag_tooltip(fit, &p.name, true);
                            ui.label(
                                egui::RichText::new("bound-hit")
                                    .color(egui::Color32::from_rgb(248, 113, 113)),
                            )
                            .on_hover_text(tip);
                        } else if p.unidentifiable {
                            let tip = param_flag_tooltip(fit, &p.name, false);
                            ui.label(
                                egui::RichText::new("unidentifiable")
                                    .color(egui::Color32::from_rgb(250, 204, 21)),
                            )
                            .on_hover_text(tip);
                        } else {
                            ui.label("ok");
                        }
                        ui.end_row();
                    }
                });
        } else {
            rp.text(
                egui::pos2(r_rect.left() + 8.0, r_rect.top() + 6.0),
                egui::Align2::LEFT_TOP,
                format!("Residuals ({})", table.concentration_unit),
                egui::FontId::proportional(11.0),
                tick_color,
            );
            rp.text(
                rplot.center(),
                egui::Align2::CENTER_CENTER,
                "Residuals appear after fitting a kinetic model",
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(100, 116, 139),
            );
        }
    }

    fn draw_mcr_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Rank:");
            ui.add(egui::DragValue::new(&mut self.mcr_config.rank).range(1..=10));
            ui.checkbox(&mut self.mcr_config.non_negative_conc, "NNLS C");
            ui.checkbox(&mut self.mcr_config.non_negative_spec, "NNLS S");
            ui.checkbox(&mut self.mcr_config.unimodal_conc, "Unimodal C");
            if ui.button("Run MCR-ALS").clicked() {
                if let Err(e) = self.recompute_mcr_als() {
                    self.last_error = Some(e);
                }
            }
        });
        ui.separator();

        let Some(ref mcr) = self.mcr_result else {
            ui.label("Click 'Run MCR-ALS' to resolve pure-component concentration and spectral profiles.");
            return;
        };

        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Rank: {} | LOF: {:.2}% | R2: {:.4} | Iterations: {} | Converged: {}",
                    mcr.rank, mcr.lof_pct, mcr.r_squared, mcr.iterations, mcr.converged
                ))
                .size(12.0)
                .monospace()
                .strong(),
            );
        });
        ui.add_space(6.0);

        // Concentration profiles plot
        let width = ui.available_width().max(260.0);
        let (c_rect, _) = ui.allocate_exact_size(egui::vec2(width, 190.0), egui::Sense::hover());
        let cp = ui.painter_at(c_rect);
        cp.rect_filled(c_rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
        let plot = c_rect.shrink2(egui::vec2(42.0, 18.0));
        let n_t = mcr.concentration_profiles.len();
        if n_t >= 2 {
            let max_c = mcr
                .concentration_profiles
                .iter()
                .flat_map(|r| r.iter())
                .fold(0.0_f64, |a, &v| a.max(v))
                .max(1e-9);
            for k in 0..mcr.rank {
                let col = SERIES_PALETTE[k % SERIES_PALETTE.len()];
                let pts: Vec<egui::Pos2> = (0..n_t)
                    .map(|ti| {
                        let x = plot.left() + (ti as f32 / (n_t - 1) as f32) * plot.width();
                        let v = mcr.concentration_profiles[ti]
                            .get(k)
                            .copied()
                            .unwrap_or(0.0);
                        let y = plot.bottom() - (v / max_c).clamp(0.0, 1.0) as f32 * plot.height();
                        egui::pos2(x, y)
                    })
                    .collect();
                cp.add(egui::Shape::line(pts, egui::Stroke::new(1.8, col)));
            }
        }
        cp.text(
            egui::pos2(plot.left() + 4.0, plot.top() + 2.0),
            egui::Align2::LEFT_TOP,
            "MCR-ALS Concentration Profiles",
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(148, 163, 184),
        );

        ui.add_space(6.0);
        // Pure-component spectra plot
        let (s_rect, _) = ui.allocate_exact_size(egui::vec2(width, 160.0), egui::Sense::hover());
        let sp = ui.painter_at(s_rect);
        sp.rect_filled(s_rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
        let splot = s_rect.shrink2(egui::vec2(42.0, 18.0));
        if let Some(first) = mcr.spectral_profiles.first() {
            let n_p = first.len();
            let max_s = mcr
                .spectral_profiles
                .iter()
                .flat_map(|r| r.iter())
                .fold(0.0_f64, |a, &v| a.max(v))
                .max(1e-9);
            let stride = (n_p / 300).max(1);
            for (k, row) in mcr.spectral_profiles.iter().enumerate() {
                let col = SERIES_PALETTE[k % SERIES_PALETTE.len()];
                let pts: Vec<egui::Pos2> = (0..n_p)
                    .step_by(stride)
                    .map(|i| {
                        let x = splot.left() + (i as f32 / (n_p - 1).max(1) as f32) * splot.width();
                        let y = splot.bottom()
                            - (row[i] / max_s).clamp(0.0, 1.0) as f32 * splot.height();
                        egui::pos2(x, y)
                    })
                    .collect();
                sp.add(egui::Shape::line(pts, egui::Stroke::new(1.4, col)));
            }
        }
        sp.text(
            egui::pos2(splot.left() + 4.0, splot.top() + 2.0),
            egui::Align2::LEFT_TOP,
            "Resolved Pure-Component Spectra",
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(148, 163, 184),
        );
    }

    fn draw_mass_balance_tab(&self, ui: &mut egui::Ui) {
        let Some(ref table) = self.trajectories else {
            ui.label("No trajectories extracted yet.");
            return;
        };
        let conv = self.conversion_rows();
        egui::Grid::new("reaction_mass_balance_grid")
            .striped(true)
            .num_columns(5)
            .show(ui, |ui| {
                ui.strong("Species");
                ui.strong("Role");
                ui.strong(format!("c(0) ({})", table.concentration_unit));
                ui.strong(format!("c(end) ({})", table.concentration_unit));
                ui.strong("Conversion / Change");
                ui.end_row();
                for (name, role, c0, c_end, pct) in conv {
                    ui.label(name);
                    ui.colored_label(species_role_color(role), species_role_label(role));
                    ui.label(egui::RichText::new(format!("{c0:.4}")).monospace());
                    ui.label(egui::RichText::new(format!("{c_end:.4}")).monospace());
                    let s = pct
                        .map(|v| format!("{v:.2}%"))
                        .unwrap_or_else(|| "n/a".to_string());
                    ui.label(egui::RichText::new(s).monospace());
                    ui.end_row();
                }
            });

        if !table.mass_balance_pct.is_empty() {
            ui.add_space(10.0);
            ui.label(
                egui::RichText::new("Reacting Mass Balance Closure (% of t = 0)")
                    .size(13.0)
                    .strong(),
            );
            let width = ui.available_width().max(260.0);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 140.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 18, 28));
            let plot = rect.shrink2(egui::vec2(42.0, 16.0));
            let y100 = plot.bottom() - ((100.0 - 80.0) / 40.0) as f32 * plot.height();
            painter.line_segment(
                [
                    egui::pos2(plot.left(), y100),
                    egui::pos2(plot.right(), y100),
                ],
                egui::Stroke::new(1.0, egui::Color32::from_rgb(74, 222, 128)),
            );
            let n = table.mass_balance_pct.len();
            if n >= 2 {
                let pts: Vec<egui::Pos2> = table
                    .mass_balance_pct
                    .iter()
                    .enumerate()
                    .map(|(i, &mb)| {
                        let x = plot.left() + (i as f32 / (n - 1) as f32) * plot.width();
                        let y = plot.bottom()
                            - ((mb - 80.0) / 40.0).clamp(0.0, 1.0) as f32 * plot.height();
                        egui::pos2(x, y)
                    })
                    .collect();
                painter.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(2.0, egui::Color32::from_rgb(56, 189, 248)),
                ));
            }
        }
    }

    fn draw_drift_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("FDR alpha:");
            ui.add(
                egui::DragValue::new(&mut self.drift_config.fdr_alpha)
                    .speed(0.005)
                    .range(0.001..=0.5),
            );
            ui.label("Min SNR:");
            ui.add(
                egui::DragValue::new(&mut self.drift_config.min_snr)
                    .speed(0.5)
                    .range(1.0..=100.0),
            );
            if ui.button("Re-run Drift Detection").clicked() {
                if let Err(e) = self.recompute_drift() {
                    self.last_error = Some(e);
                }
            }
        });
        ui.separator();

        let Some(ref dr) = self.drift_report else {
            ui.label(
                "Load a series with >= 3 timepoints to run Mann-Kendall / BH-FDR drift detection.",
            );
            return;
        };

        ui.label(
            egui::RichText::new(format!(
                "is_reacting={} | tested={} | growing={} | decaying={} | intermediate={} | shift_drift={} | noise_sigma={:.3e}",
                dr.is_reacting,
                dr.total_peaks_tested,
                dr.growing_count,
                dr.decaying_count,
                dr.intermediate_count,
                dr.shift_drift_count,
                dr.noise_sigma
            ))
            .size(11.5)
            .monospace(),
        );
        ui.add_space(6.0);

        let mut tag_roi: Option<RoiSpec> = None;
        egui::Grid::new("reaction_drift_obs_grid")
            .striped(true)
            .num_columns(9)
            .show(ui, |ui| {
                ui.strong("ID");
                ui.strong("ppm");
                ui.strong("Trend");
                ui.strong("Role");
                ui.strong("tau");
                ui.strong("q / q_turn").on_hover_text(
                    "Benjamini-Hochberg FDR q-value: q_turn (turnaround test) for RiseThenDecay / DecayThenRise, monotonic Mann-Kendall q_MK otherwise.",
                );
                ui.strong("Slope/min");
                ui.strong("Max d-shift");
                ui.strong("Tag");
                ui.end_row();
                for obs in &dr.observations {
                    ui.label(&obs.id);
                    ui.label(egui::RichText::new(format!("{:.3}", obs.center_ppm)).monospace());
                    ui.colored_label(trend_kind_color(obs.trend), trend_kind_label(obs.trend));
                    ui.label(species_role_label(obs.suggested_role));
                    ui.label(
                        egui::RichText::new(format!("{:.3}", obs.mann_kendall.tau)).monospace(),
                    );
                    if is_turnaround_trend(obs.trend) {
                        let qt = obs.turn_q_value.unwrap_or(obs.q_value);
                        ui.label(egui::RichText::new(format!("q_turn={qt:.2e}")).monospace())
                            .on_hover_text(format!(
                                "Turnaround FDR q_turn = {qt:.3e} (monotonic Mann-Kendall q_MK = {:.3e})",
                                obs.q_value
                            ));
                    } else {
                        ui.label(egui::RichText::new(format!("{:.2e}", obs.q_value)).monospace())
                            .on_hover_text(format!(
                                "Monotonic Mann-Kendall BH-FDR q_MK = {:.3e}",
                                obs.q_value
                            ));
                    }
                    ui.label(egui::RichText::new(format!("{:.2e}", obs.slope_per_min)).monospace());
                    ui.label(
                        egui::RichText::new(format!("{:.4}", obs.max_shift_drift_ppm)).monospace(),
                    );
                    if ui.small_button("Tag ROI").clicked() {
                        tag_roi = Some(RoiSpec {
                            name: obs.id.clone(),
                            role: obs.suggested_role,
                            lo_ppm: obs.lo_ppm,
                            hi_ppm: obs.hi_ppm,
                            proton_count: 1.0,
                        });
                    }
                    ui.end_row();
                }
            });
        if let Some(roi) = tag_roi {
            let _ = self.add_roi(roi);
            self.active_tab = ReactionPanelTab::Rois;
        }
    }
}

/// Convenience renderer matching `dosy_panel::render_dosy_panel` conventions.
pub fn render_reaction_panel(
    ui: &mut egui::Ui,
    state: &mut ReactionPanelState,
    stack1d_trace_count: usize,
) -> Vec<ReactionPanelAction> {
    state.show(ui, stack1d_trace_count)
}
