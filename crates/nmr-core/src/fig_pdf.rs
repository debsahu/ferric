//! Pure-Rust vector `%PDF-1.4` publication figure exporter and PyMOL `.pml` script formatter
//! for 2D NMR contour overlays, titration zoom-strip grids, per-residue CSP / attenuation bars,
//! `1:1` tight-binding $K_d$ isotherms (`T28.6`), and small-molecule assignment dossiers (`T30.7`).
//!
//! # Provenance & Clean-Room Rules
//! Original clean-room implementation matching FERRIC's zero-dependency `%PDF-1.4` writer
//! conventions (`crate::octet_render::svg_pdf`), grounded in peer-reviewed literature:
//! - Lorensen, W. E. & Cline, H. E. (*Computer Graphics* **1987**, 21(4), 163–169 — Marching
//!   Cubes / 2D marching-squares isoline extraction with 16-case linear edge interpolation and
//!   topological segment chaining).
//! - Williamson, M. P. (*Prog. Nucl. Magn. Reson. Spectrosc.* **2013**, 73, 1–16 — combined amide
//!   chemical shift perturbation `CSP`, iterative `2-sigma` interface cutoffs, and exact `1:1`
//!   quadratic tight-binding isotherm).

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::csp::quadratic_bound_fraction;
use crate::dossier_export::{
    decimate_samples_peak_preserving, experiment_short_name, format_fixed_background_couplings,
    reconcile_multiplet_coupling_signs, resolve_dossier_context, AssignmentDossierInput,
    DossierAssignmentBadge, NormalizedSpectrum1D, ReconciledSignInfo, ResolvedDossierContext,
    ResolvedMultiplet, ResolvedObs2D,
};
use crate::evidence_graph::ExperimentKind;
use crate::octet_render::{
    compile_scene_primitives, text_advance_pt, DocumentStyle, JournalStyle, PageSetup, PathCmd,
    RenderScene, RgbaColor, VectorPrimitive,
};
use crate::qm_multiplet::{format_se_display_hz, format_se_display_ppm, CouplingSignStatus};
use crate::spectrum::Spectrum2D;

/// Default landscape US-Letter page geometry (`11 x 8.5 in`, `38 pt` margin) for multi-panel figures.
pub const LANDSCAPE_LETTER: PageSetup = PageSetup {
    width_pt: 792.0,
    height_pt: 612.0,
    margin_pt: 38.0,
};

/// High-contrast publication ink palettes `(positive_rgba, negative_rgba)` for white-paper PDFs.
pub const PUBLICATION_OVERLAY_PALETTES: [(RgbaColor, RgbaColor); 6] = [
    (
        RgbaColor::rgb(0x02, 0x84, 0xC7),
        RgbaColor::rgb(0xE1, 0x1D, 0x48),
    ), // Cobalt / Crimson
    (
        RgbaColor::rgb(0x05, 0x96, 0x69),
        RgbaColor::rgb(0xD9, 0x77, 0x06),
    ), // Emerald / Amber
    (
        RgbaColor::rgb(0x7C, 0x3A, 0xED),
        RgbaColor::rgb(0xEA, 0x58, 0x0C),
    ), // Violet / Orange
    (
        RgbaColor::rgb(0x0F, 0x76, 0x6E),
        RgbaColor::rgb(0xBE, 0x18, 0x5D),
    ), // Teal / Magenta
    (
        RgbaColor::rgb(0x43, 0x38, 0xCA),
        RgbaColor::rgb(0xB9, 0x1C, 0x1C),
    ), // Indigo / Brick
    (
        RgbaColor::rgb(0x33, 0x41, 0x55),
        RgbaColor::rgb(0x9A, 0x34, 0x12),
    ), // Slate / Sienna
];

/// Return publication `(positive, negative)` contour ink pair cycling cleanly by `layer_idx`.
#[inline]
pub fn default_publication_palette(layer_idx: usize) -> (RgbaColor, RgbaColor) {
    PUBLICATION_OVERLAY_PALETTES[layer_idx % PUBLICATION_OVERLAY_PALETTES.len()]
}

/// Five-stop linear Gray–Yellow–Orange–Red (`LinearGrayYlOrRd`) colormap matching `T28.5` / `T28.6`:
/// `#e2e8f0 -> #fef08a -> #f59e0b -> #ea580c -> #b91c1c`.
pub const CSP_LINEAR_COLORMAP_STOPS: [RgbaColor; 5] = [
    RgbaColor::rgb(0xE2, 0xE8, 0xF0), // #e2e8f0
    RgbaColor::rgb(0xFE, 0xF0, 0x8A), // #fef08a
    RgbaColor::rgb(0xF5, 0x9E, 0x0B), // #f59e0b
    RgbaColor::rgb(0xEA, 0x58, 0x0C), // #ea580c
    RgbaColor::rgb(0xB9, 0x1C, 0x1C), // #b91c1c
];

/// Sample the 5-stop linear `#e2e8f0 -> #fef08a -> #f59e0b -> #ea580c -> #b91c1c` CSP ramp
/// at normalized `t in [0.0, 1.0]` (`NaN`-safe).
#[inline]
pub fn sample_csp_linear_gray_yl_or_rd(t: f64) -> RgbaColor {
    if !t.is_finite() {
        return CSP_LINEAR_COLORMAP_STOPS[0];
    }
    let u = t.clamp(0.0, 1.0) * 4.0;
    let idx = (u.floor() as usize).min(3);
    let frac = u - (idx as f64);
    let a = CSP_LINEAR_COLORMAP_STOPS[idx];
    let b = CSP_LINEAR_COLORMAP_STOPS[idx + 1];
    let lerp = |ca: u8, cb: u8| -> u8 {
        ((ca as f64) + ((cb as f64) - (ca as f64)) * frac)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    RgbaColor::rgb(lerp(a.r, b.r), lerp(a.g, b.g), lerp(a.b, b.b))
}

// ============================================================================
// 1. 2D Contour Viewport, Level Generation & Marching Squares Extraction
// ============================================================================

/// 2D chemical-shift viewport window `[x_left_ppm, x_right_ppm] x [y_top_ppm, y_bottom_ppm]`.
///
/// Supports both standard descending NMR `1H` axes (`x_left_ppm > x_right_ppm`) and configurable
/// `15N`/`13C` indirect orientations (`y_top_ppm > y_bottom_ppm` descending OR `y_top_ppm < y_bottom_ppm`
/// ascending top→bottom).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContourViewBox {
    pub x_left_ppm: f64,
    pub x_right_ppm: f64,
    pub y_top_ppm: f64,
    pub y_bottom_ppm: f64,
}

impl ContourViewBox {
    /// Construct an explicit 2D viewport box.
    pub fn new(x_left_ppm: f64, x_right_ppm: f64, y_top_ppm: f64, y_bottom_ppm: f64) -> Self {
        Self {
            x_left_ppm,
            x_right_ppm,
            y_top_ppm,
            y_bottom_ppm,
        }
    }

    /// Build a viewport covering `spec` with both axes descending (`1H` high→low left→right,
    /// `15N`/`13C` high→low top→bottom).
    pub fn from_spectrum(spec: &Spectrum2D) -> Self {
        Self {
            x_left_ppm: spec.axis_x.max_ppm(),
            x_right_ppm: spec.axis_x.min_ppm(),
            y_top_ppm: spec.axis_y.max_ppm(),
            y_bottom_ppm: spec.axis_y.min_ppm(),
        }
    }

    /// Build a viewport covering `spec` with `1H` descending left→right and indirect axis
    /// ascending top→bottom (matching `nmr-gui::contour_painter` default HSQC orientation).
    pub fn from_spectrum_y_ascending(spec: &Spectrum2D) -> Self {
        Self {
            x_left_ppm: spec.axis_x.max_ppm(),
            x_right_ppm: spec.axis_x.min_ppm(),
            y_top_ppm: spec.axis_y.min_ppm(),
            y_bottom_ppm: spec.axis_y.max_ppm(),
        }
    }

    /// Build a zoomed local box centered on `(h_ppm, n_ppm)` with half-widths `(half_h, half_n)`.
    pub fn around_point(
        h_ppm: f64,
        n_ppm: f64,
        half_h_ppm: f64,
        half_n_ppm: f64,
        y_descending: bool,
    ) -> Self {
        let hh = half_h_ppm.abs().max(1e-4);
        let hn = half_n_ppm.abs().max(1e-4);
        let (y_top, y_bot) = if y_descending {
            (n_ppm + hn, n_ppm - hn)
        } else {
            (n_ppm - hn, n_ppm + hn)
        };
        Self {
            x_left_ppm: h_ppm + hh,
            x_right_ppm: h_ppm - hh,
            y_top_ppm: y_top,
            y_bottom_ppm: y_bot,
        }
    }

    #[inline]
    pub fn x_min(self) -> f64 {
        self.x_left_ppm.min(self.x_right_ppm)
    }

    #[inline]
    pub fn x_max(self) -> f64 {
        self.x_left_ppm.max(self.x_right_ppm)
    }

    #[inline]
    pub fn y_min(self) -> f64 {
        self.y_top_ppm.min(self.y_bottom_ppm)
    }

    #[inline]
    pub fn y_max(self) -> f64 {
        self.y_top_ppm.max(self.y_bottom_ppm)
    }
}

/// Positive and negative geometric contour threshold levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourLevelSet {
    pub positive_levels: Vec<f64>,
    pub negative_levels: Vec<f64>,
}

impl ContourLevelSet {
    /// Generate geometric contour tiers starting at `base_level * factor^i` for `i in 0..num_levels`.
    pub fn geometric(
        base_level: f64,
        level_factor: f64,
        num_levels: usize,
        show_negative: bool,
    ) -> Self {
        if !base_level.is_finite() || base_level <= 0.0 || num_levels == 0 {
            return Self {
                positive_levels: Vec::new(),
                negative_levels: Vec::new(),
            };
        }
        let factor = if level_factor.is_finite() && level_factor > 1.001 {
            level_factor
        } else {
            1.42
        };
        let count = num_levels.min(32);
        let mut positive_levels = Vec::with_capacity(count);
        let mut negative_levels = if show_negative {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        let mut cur = base_level;
        for _ in 0..count {
            if !cur.is_finite() {
                break;
            }
            positive_levels.push(cur);
            if show_negative {
                negative_levels.push(-cur);
            }
            cur *= factor;
        }
        Self {
            positive_levels,
            negative_levels,
        }
    }
}

/// Topological grid-edge identifier ensuring exact, scale-free endpoint chaining across adjacent
/// marching-squares cells regardless of chemical-shift zoom level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EdgeKey {
    /// Horizontal edge between `(ix, iy)` and `(ix + 1, iy)`.
    Horiz(usize, usize),
    /// Vertical edge between `(ix, iy)` and `(ix, iy + 1)`.
    Vert(usize, usize),
}

type ContourSegment = ((EdgeKey, [f64; 2]), (EdgeKey, [f64; 2]));

/// Extract continuous isoline polylines in `(x_ppm, y_ppm)` coordinates on `spec` within `view`
/// at contour threshold `level` using Lorensen & Cline (1987) 16-case marching squares with saddle
/// disambiguation and bidirectional topological segment chaining.
///
/// - Positive `level >= 0.0` extracts isolines enclosing `value >= level`.
/// - Negative `level < 0.0` extracts isolines enclosing `value <= level`.
/// - Cells containing `NaN` or non-finite samples are safely skipped.
/// - `ppm_nudge` shifts returned coordinates by `(raw_x + ppm_nudge[0], raw_y + ppm_nudge[1])`.
pub fn extract_contour_polylines(
    spec: &Spectrum2D,
    view: ContourViewBox,
    level: f64,
    ppm_nudge: [f64; 2],
) -> Vec<Vec<[f64; 2]>> {
    let nx = spec.nx();
    let ny = spec.ny();
    if nx < 2
        || ny < 2
        || spec.data.len() < nx * ny
        || !level.is_finite()
        || !view.x_left_ppm.is_finite()
        || !view.x_right_ppm.is_finite()
        || !view.y_top_ppm.is_finite()
        || !view.y_bottom_ppm.is_finite()
        || !ppm_nudge[0].is_finite()
        || !ppm_nudge[1].is_finite()
        || spec.axis_x.step_ppm.abs() < 1e-15
        || spec.axis_y.step_ppm.abs() < 1e-15
    {
        return Vec::new();
    }

    let raw_x_min = view.x_min() - ppm_nudge[0];
    let raw_x_max = view.x_max() - ppm_nudge[0];
    let raw_y_min = view.y_min() - ppm_nudge[1];
    let raw_y_max = view.y_max() - ppm_nudge[1];

    let fx0 = spec.axis_x.ppm_to_index(raw_x_min);
    let fx1 = spec.axis_x.ppm_to_index(raw_x_max);
    let fy0 = spec.axis_y.ppm_to_index(raw_y_min);
    let fy1 = spec.axis_y.ppm_to_index(raw_y_max);

    let fx_lo = fx0.min(fx1);
    let fx_hi = fx0.max(fx1);
    let fy_lo = fy0.min(fy1);
    let fy_hi = fy0.max(fy1);

    // Bail early if viewport does not intersect the spectrum domain at all.
    if fx_hi < 0.0 || fx_lo > ((nx - 1) as f64) || fy_hi < 0.0 || fy_lo > ((ny - 1) as f64) {
        return Vec::new();
    }

    let max_cx = (nx - 2) as isize;
    let max_cy = (ny - 2) as isize;
    let ix_lo = (fx_lo.floor() as isize - 1).clamp(0, max_cx) as usize;
    let ix_hi = (fx_hi.ceil() as isize + 1).clamp(0, max_cx) as usize;
    let iy_lo = (fy_lo.floor() as isize - 1).clamp(0, max_cy) as usize;
    let iy_hi = (fy_hi.ceil() as isize + 1).clamp(0, max_cy) as usize;

    let neg_mode = level < 0.0;
    let lvl = if neg_mode { -level } else { level };

    #[inline]
    fn interp(va: f64, vb: f64, lvl: f64) -> f64 {
        let denom = vb - va;
        if denom.abs() < 1e-15 {
            0.5
        } else {
            ((lvl - va) / denom).clamp(0.0, 1.0)
        }
    }

    let mut segments: Vec<ContourSegment> = Vec::new();

    for iy in iy_lo..=iy_hi {
        let y0 = spec.axis_y.index_to_ppm(iy as f64) + ppm_nudge[1];
        let y1 = spec.axis_y.index_to_ppm((iy + 1) as f64) + ppm_nudge[1];
        let dy = y1 - y0;
        let r0 = iy * nx;
        let r1 = (iy + 1) * nx;

        for ix in ix_lo..=ix_hi {
            let v00 = spec.data[r0 + ix] as f64;
            let v10 = spec.data[r0 + ix + 1] as f64;
            let v11 = spec.data[r1 + ix + 1] as f64;
            let v01 = spec.data[r1 + ix] as f64;

            if !v00.is_finite() || !v10.is_finite() || !v11.is_finite() || !v01.is_finite() {
                continue;
            }

            let (s00, s10, s11, s01) = if neg_mode {
                (-v00, -v10, -v11, -v01)
            } else {
                (v00, v10, v11, v01)
            };

            let mut mask = 0_u8;
            if s00 >= lvl {
                mask |= 1;
            }
            if s10 >= lvl {
                mask |= 2;
            }
            if s11 >= lvl {
                mask |= 4;
            }
            if s01 >= lvl {
                mask |= 8;
            }
            if mask == 0 || mask == 15 {
                continue;
            }

            let x0 = spec.axis_x.index_to_ppm(ix as f64) + ppm_nudge[0];
            let x1 = spec.axis_x.index_to_ppm((ix + 1) as f64) + ppm_nudge[0];
            let dx = x1 - x0;

            let edge = |e: u8| -> (EdgeKey, [f64; 2]) {
                match e {
                    0 => (
                        EdgeKey::Horiz(ix, iy),
                        [x0 + interp(s00, s10, lvl) * dx, y0],
                    ),
                    1 => (
                        EdgeKey::Vert(ix + 1, iy),
                        [x1, y0 + interp(s10, s11, lvl) * dy],
                    ),
                    2 => (
                        EdgeKey::Horiz(ix, iy + 1),
                        [x0 + interp(s01, s11, lvl) * dx, y1],
                    ),
                    _ => (EdgeKey::Vert(ix, iy), [x0, y0 + interp(s00, s01, lvl) * dy]),
                }
            };

            let center = 0.25 * (s00 + s10 + s11 + s01);
            match mask {
                1 | 14 => segments.push((edge(3), edge(0))),
                2 | 13 => segments.push((edge(0), edge(1))),
                3 | 12 => segments.push((edge(3), edge(1))),
                4 | 11 => segments.push((edge(1), edge(2))),
                6 | 9 => segments.push((edge(0), edge(2))),
                7 | 8 => segments.push((edge(3), edge(2))),
                5 => {
                    if center >= lvl {
                        segments.push((edge(3), edge(2)));
                        segments.push((edge(0), edge(1)));
                    } else {
                        segments.push((edge(3), edge(0)));
                        segments.push((edge(1), edge(2)));
                    }
                }
                10 => {
                    if center >= lvl {
                        segments.push((edge(3), edge(0)));
                        segments.push((edge(1), edge(2)));
                    } else {
                        segments.push((edge(3), edge(2)));
                        segments.push((edge(0), edge(1)));
                    }
                }
                _ => {}
            }
        }
    }

    chain_contour_segments(&segments)
}

fn chain_contour_segments(segments: &[ContourSegment]) -> Vec<Vec<[f64; 2]>> {
    if segments.is_empty() {
        return Vec::new();
    }

    let mut adj: BTreeMap<EdgeKey, Vec<(usize, bool)>> = BTreeMap::new();
    for (idx, ((ka, _), (kb, _))) in segments.iter().enumerate() {
        adj.entry(*ka).or_default().push((idx, true));
        adj.entry(*kb).or_default().push((idx, false));
    }

    let mut used = vec![false; segments.len()];
    let mut polylines: Vec<Vec<[f64; 2]>> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let ((ka0, pa0), (kb0, pb0)) = segments[start_idx];
        let mut front_key = ka0;
        let mut back_key = kb0;
        let mut chain: VecDeque<[f64; 2]> = VecDeque::with_capacity(16);
        chain.push_back(pa0);
        chain.push_back(pb0);

        // Extend forward from `back_key`.
        while let Some(cands) = adj.get(&back_key) {
            let mut stepped = false;
            for &(sidx, at_a) in cands {
                if !used[sidx] {
                    used[sidx] = true;
                    let (next_key, next_pt) = if at_a {
                        segments[sidx].1
                    } else {
                        segments[sidx].0
                    };
                    chain.push_back(next_pt);
                    back_key = next_key;
                    stepped = true;
                    break;
                }
            }
            if !stepped || back_key == front_key {
                break;
            }
        }

        // Extend backward from `front_key` unless already closed.
        if back_key != front_key {
            while let Some(cands) = adj.get(&front_key) {
                let mut stepped = false;
                for &(sidx, at_a) in cands {
                    if !used[sidx] {
                        used[sidx] = true;
                        let (prev_key, prev_pt) = if at_a {
                            segments[sidx].1
                        } else {
                            segments[sidx].0
                        };
                        chain.push_front(prev_pt);
                        front_key = prev_key;
                        stepped = true;
                        break;
                    }
                }
                if !stepped || front_key == back_key {
                    break;
                }
            }
        }

        // Deduplicate near-identical consecutive points while preserving loop closure.
        let closed = front_key == back_key && chain.len() >= 3;
        let mut clean: Vec<[f64; 2]> = Vec::with_capacity(chain.len());
        for pt in chain {
            if let Some(&prev) = clean.last() {
                let dx = pt[0] - prev[0];
                let dy = pt[1] - prev[1];
                if dx * dx + dy * dy < 1e-24 {
                    continue;
                }
            }
            clean.push(pt);
        }
        if closed && clean.len() >= 3 {
            let first = clean[0];
            let last = clean[clean.len() - 1];
            let dx = first[0] - last[0];
            let dy = first[1] - last[1];
            if dx * dx + dy * dy > 1e-24 {
                clean.push(first);
            }
        }
        if clean.len() >= 2 {
            polylines.push(clean);
        }
    }

    polylines
}

// ============================================================================
// 2. Public Figure Specification Structs
// ============================================================================

/// One 2D spectrum layer inside [`OverlayPdfSpec`].
#[derive(Debug, Clone)]
pub struct OverlayLayerPdf<'a> {
    pub spectrum: &'a Spectrum2D,
    /// Display legend label (typically Bruker `pdata/1/title` or `spectrum.name`).
    pub title: String,
    pub base_level: f64,
    pub level_factor: f64,
    pub num_levels: usize,
    pub show_negative: bool,
    pub pos_color: RgbaColor,
    pub neg_color: RgbaColor,
    /// Display chemical-shift offset `(dh_ppm, dn_ppm)`.
    pub ppm_nudge: [f64; 2],
    pub line_width_pt: f64,
    pub visible: bool,
}

impl<'a> OverlayLayerPdf<'a> {
    /// Construct a layer with publication light-paper palette defaults.
    pub fn new(
        spectrum: &'a Spectrum2D,
        title: impl Into<String>,
        base_level: f64,
        palette_idx: usize,
    ) -> Self {
        let (pos_color, neg_color) = default_publication_palette(palette_idx);
        let raw_title = title.into();
        let clean_title = if raw_title.trim().is_empty() {
            spectrum.name.clone()
        } else {
            normalize_single_line(&raw_title)
        };
        Self {
            spectrum,
            title: clean_title,
            base_level: base_level.max(1e-6),
            level_factor: 1.42,
            num_levels: 8,
            show_negative: true,
            pos_color,
            neg_color,
            ppm_nudge: [0.0, 0.0],
            line_width_pt: 0.65,
            visible: true,
        }
    }
}

/// Peak marker and optional offset callout label on a 2D spectrum overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeakAnnotation2D {
    pub label: String,
    pub h_ppm: f64,
    pub n_ppm: f64,
    pub color: Option<RgbaColor>,
    pub show_crosshair: bool,
    /// Optional explicit label anchor offset `(dx_pt, dy_pt)` in page points (`+x` right, `+y` down);
    /// when `None`, an automatic non-overlapping placement around `(h_ppm, n_ppm)` is chosen.
    pub label_offset_pt: Option<[f64; 2]>,
    pub draw_leader: bool,
}

impl PeakAnnotation2D {
    pub fn new(label: impl Into<String>, h_ppm: f64, n_ppm: f64) -> Self {
        Self {
            label: label.into(),
            h_ppm,
            n_ppm,
            color: None,
            show_crosshair: true,
            label_offset_pt: None,
            draw_leader: true,
        }
    }
}

/// Reference crosshair marker (either local `+` or dashed full-plot span) on a 2D overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Crosshair2D {
    pub h_ppm: f64,
    pub n_ppm: f64,
    pub label: Option<String>,
    pub color: RgbaColor,
    pub full_span: bool,
}

/// Full specification for [`render_overlay_2d_pdf`].
#[derive(Debug, Clone)]
pub struct OverlayPdfSpec<'a> {
    pub title: String,
    pub subtitle: Option<String>,
    pub view: ContourViewBox,
    pub x_label: String,
    pub y_label: String,
    pub layers: Vec<OverlayLayerPdf<'a>>,
    pub peaks: Vec<PeakAnnotation2D>,
    pub crosshairs: Vec<Crosshair2D>,
    pub show_legend: bool,
    pub show_grid: bool,
    pub page_setup: PageSetup,
    pub background: RgbaColor,
}

impl<'a> OverlayPdfSpec<'a> {
    pub fn new(
        title: impl Into<String>,
        view: ContourViewBox,
        layers: Vec<OverlayLayerPdf<'a>>,
    ) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            view,
            x_label: "1H (ppm)".to_string(),
            y_label: "15N (ppm)".to_string(),
            layers,
            peaks: Vec::new(),
            crosshairs: Vec::new(),
            show_legend: true,
            show_grid: true,
            page_setup: LANDSCAPE_LETTER,
            background: RgbaColor::WHITE,
        }
    }
}

/// Shared condition spectrum layer rendered inside every panel of [`ZoomGridPdfSpec`].
#[derive(Debug, Clone)]
pub struct ZoomConditionLayer<'a> {
    pub spectrum: &'a Spectrum2D,
    pub title: String,
    pub base_level: f64,
    pub level_factor: f64,
    pub num_levels: usize,
    pub show_negative: bool,
    pub pos_color: RgbaColor,
    pub neg_color: RgbaColor,
    pub ppm_nudge: [f64; 2],
    pub line_width_pt: f64,
}

impl<'a> ZoomConditionLayer<'a> {
    pub fn new(
        spectrum: &'a Spectrum2D,
        title: impl Into<String>,
        base_level: f64,
        palette_idx: usize,
    ) -> Self {
        let (pos_color, neg_color) = default_publication_palette(palette_idx);
        let raw_title = title.into();
        let clean_title = if raw_title.trim().is_empty() {
            spectrum.name.clone()
        } else {
            normalize_single_line(&raw_title)
        };
        Self {
            spectrum,
            title: clean_title,
            base_level: base_level.max(1e-6),
            level_factor: 1.42,
            num_levels: 7,
            show_negative: true,
            pos_color,
            neg_color,
            ppm_nudge: [0.0, 0.0],
            line_width_pt: 0.55,
        }
    }
}

/// One local zoom panel in [`ZoomGridPdfSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoomPanelSpec {
    pub title: String,
    pub subtitle: Option<String>,
    pub view: ContourViewBox,
    pub apo_h_ppm: f64,
    pub apo_n_ppm: f64,
    /// Optional emerging/shifted bound peak `(h_ppm, n_ppm)` marker.
    pub bound_peak_ppm: Option<[f64; 2]>,
    /// Apo intensity retention percentage (`I_k / I_0 * 100`) if measured.
    pub retention_pct: Option<f64>,
    /// Combined chemical shift perturbation (`ppm`).
    pub csp_ppm: Option<f64>,
    pub low_snr: bool,
}

/// Multi-panel local zoom strip grid (`cols x rows`, auto-paginated) across titration spectra.
#[derive(Debug, Clone)]
pub struct ZoomGridPdfSpec<'a> {
    pub title: String,
    pub subtitle: Option<String>,
    pub layers: Vec<ZoomConditionLayer<'a>>,
    pub panels: Vec<ZoomPanelSpec>,
    pub cols: usize,
    pub rows: usize,
    pub show_legend: bool,
    pub x_label: String,
    pub y_label: String,
    pub page_setup: PageSetup,
    pub background: RgbaColor,
}

impl<'a> ZoomGridPdfSpec<'a> {
    pub fn new(
        title: impl Into<String>,
        layers: Vec<ZoomConditionLayer<'a>>,
        panels: Vec<ZoomPanelSpec>,
        cols: usize,
        rows: usize,
    ) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            layers,
            panels,
            cols: cols.max(1),
            rows: rows.max(1),
            show_legend: true,
            x_label: "1H (ppm)".to_string(),
            y_label: "15N (ppm)".to_string(),
            page_setup: LANDSCAPE_LETTER,
            background: RgbaColor::WHITE,
        }
    }
}

/// Per-residue bar datum for [`SummaryFigurePdfSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidueBarDatum {
    pub seq_id: i32,
    pub label: String,
    pub csp_ppm: f64,
    /// Optional apo intensity retention `%` (`100 * I / I_0`).
    pub retention_pct: Option<f64>,
    pub low_snr: bool,
    pub highlighted: bool,
}

/// Horizontal threshold rule drawn across the per-residue bar chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdLineSpec {
    pub value: f64,
    pub label: String,
    pub color: RgbaColor,
    pub dashed: bool,
}

/// One `1:1` binding isotherm scatter + fitted curve panel inside [`SummaryFigurePdfSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsothermCurveSeries {
    pub label: String,
    pub color: RgbaColor,
    /// Experimental `(ligand_conc_um, response_value)` pairs.
    pub points: Vec<[f64; 2]>,
    /// Total protein concentration `[P]_t` (`uM`) for evaluating the exact `1:1` quadratic model.
    pub protein_conc_um: f64,
    pub kd_um: f64,
    pub kd_err_um: Option<f64>,
    /// Saturation amplitude (`ddelta_max_ppm` or `1.0` for bound fraction).
    pub amplitude: f64,
    pub r_squared: f64,
    /// Optional explicit fitted curve `[(ligand_um, response)]`; when empty, evaluated from
    /// `amplitude * quadratic_bound_fraction(protein_conc_um, l_um, kd_um)`.
    pub fitted_curve: Vec<[f64; 2]>,
    pub x_axis_label: Option<String>,
    pub y_axis_label: Option<String>,
}

/// Combined CSP/attenuation bar chart + `1:1` tight-binding $K_d$ summary figure specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryFigurePdfSpec {
    pub title: String,
    pub subtitle: Option<String>,
    pub residues: Vec<ResidueBarDatum>,
    /// Upper cap for the continuous `[0.00, csp_cap_ppm]` colorbar legend (`#e2e8f0 -> #b91c1c`).
    pub csp_cap_ppm: f64,
    pub bar_y_label: String,
    pub show_retention_panel: bool,
    pub thresholds: Vec<ThresholdLineSpec>,
    pub kd_plots: Vec<IsothermCurveSeries>,
    pub kd_global_summary: Option<String>,
    /// Maximum $K_d$ scatter/curve panels drawn per page (extra plots overflow onto follow-up pages).
    pub max_kd_panels_per_page: usize,
    pub page_setup: PageSetup,
    pub background: RgbaColor,
}

impl Default for SummaryFigurePdfSpec {
    fn default() -> Self {
        Self {
            title: "Ligand-Binding CSP & 1:1 Kd Summary".to_string(),
            subtitle: None,
            residues: Vec::new(),
            csp_cap_ppm: 0.25,
            bar_y_label: "CSP (ppm)".to_string(),
            show_retention_panel: true,
            thresholds: Vec::new(),
            kd_plots: Vec::new(),
            kd_global_summary: None,
            max_kd_panels_per_page: 6,
            page_setup: LANDSCAPE_LETTER,
            background: RgbaColor::WHITE,
        }
    }
}

/// Rendered single PDF page content stream ready for multi-page assembly.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfPageContent {
    pub width_pt: f64,
    pub height_pt: f64,
    pub stream: Vec<u8>,
}

/// Tagged figure page variant for [`render_multi_page_pdf`].
#[derive(Debug, Clone)]
pub enum PdfFigurePage<'a> {
    Overlay2D(OverlayPdfSpec<'a>),
    ZoomStripGrid(ZoomGridPdfSpec<'a>),
    Summary(SummaryFigurePdfSpec),
    RawPage(PdfPageContent),
}

// ============================================================================
// 3. PyMOL `.pml` CSP Mapping Script Types & Formatter
// ============================================================================

/// Residue CSP entry mapped onto a PDB/mmCIF structure inside [`PyMolCspSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PyMolResidueCsp {
    /// Chain identifier (empty string applies across any chain).
    pub chain: String,
    pub seq_id: i32,
    pub res_name: String,
    pub csp_ppm: f64,
}

/// Highlighted hotspot residue to label (and optionally show sticks) in PyMOL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PyMolHotspotResidue {
    pub chain: String,
    pub seq_id: i32,
    pub label: String,
}

/// Standalone data-driven specification for [`format_pymol_csp_script`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PyMolCspSpec {
    /// Path to PDB or mmCIF coordinate file.
    pub structure_path: String,
    /// PyMOL object name (defaults to `"target"` if empty).
    pub object_name: String,
    /// Upper cap for `spectrum b, ..., minimum=0, maximum=csp_cap_ppm`.
    pub csp_cap_ppm: f64,
    pub residues: Vec<PyMolResidueCsp>,
    pub hotspots: Vec<PyMolHotspotResidue>,
    pub show_hotspot_sticks: bool,
    pub show_surface: bool,
    pub surface_transparency: f64,
    pub bg_color: String,
    pub ray_png_out: Option<String>,
}

impl Default for PyMolCspSpec {
    fn default() -> Self {
        Self {
            structure_path: "structure.pdb".to_string(),
            object_name: "target".to_string(),
            csp_cap_ppm: 0.25,
            residues: Vec::new(),
            hotspots: Vec::new(),
            show_hotspot_sticks: true,
            show_surface: false,
            surface_transparency: 0.55,
            bg_color: "white".to_string(),
            ray_png_out: None,
        }
    }
}

/// Format a standalone PyMOL `.pml` script loading `spec.structure_path`, storing residue CSP
/// values in B-factor (`b`), coloring via `spectrum b` along the linear 5-stop ramp
/// `#e2e8f0 -> #fef08a -> #f59e0b -> #ea580c -> #b91c1c` (`minimum=0`, `maximum=csp_cap_ppm`),
/// enforcing flat uniform cartoon ribbon width (`cartoon_putty_transform = 0`), and labeling
/// highlighted hotspot residues from `spec.hotspots`.
pub fn format_pymol_csp_script(spec: &PyMolCspSpec) -> String {
    let obj_raw = spec.object_name.trim();
    let obj: String = if obj_raw.is_empty() {
        "target".to_string()
    } else {
        obj_raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };

    let max_obs = spec
        .residues
        .iter()
        .map(|r| r.csp_ppm)
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);
    let csp_cap = if spec.csp_cap_ppm.is_finite() && spec.csp_cap_ppm > 1e-6 {
        spec.csp_cap_ppm
    } else if max_obs > 1e-6 {
        max_obs
    } else {
        0.25
    };

    let bg = if spec.bg_color.trim().is_empty() {
        "white"
    } else {
        spec.bg_color.trim()
    };

    let mut out = String::with_capacity(2048 + spec.residues.len() * 48);
    let _ = writeln!(
        out,
        "# FERRIC v{} — Clean-room 3D NMR CSP visualization script (PyMOL .pml)",
        crate::VERSION
    );
    let _ = writeln!(
        out,
        "# Linear CSP ramp: #e2e8f0 -> #fef08a -> #f59e0b -> #ea580c -> #b91c1c (0.00 to {csp_cap:.4} ppm)"
    );
    let _ = writeln!(out, "bg_color {bg}");

    let path = spec.structure_path.trim();
    if path.chars().any(char::is_whitespace) {
        let escaped_path = path.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(out, "cmd.load(r\"{escaped_path}\", \"{obj}\")");
    } else {
        let _ = writeln!(out, "load {path}, {obj}");
    }

    let _ = writeln!(out, "hide everything, {obj}");
    let _ = writeln!(out, "show cartoon, {obj}");
    let _ = writeln!(out, "cartoon automatic, {obj}");
    // Enforce flat uniform cartoon width (no B-factor putty radius modulation).
    let _ = writeln!(out, "set cartoon_putty_transform, 0, {obj}");
    let _ = writeln!(out, "set cartoon_flat_sheets, 1");
    let _ = writeln!(out, "set cartoon_tube_radius, 0.45");
    let _ = writeln!(out, "show sticks, ({obj} and organic)");
    let _ = writeln!(out, "util.cbaw ({obj} and organic)");
    let _ = writeln!(out, "set stick_radius, 0.22");
    let _ = writeln!(out);

    // Clear B-factors to sentinel -1.0 so unassigned residues remain neutral slate.
    let _ = writeln!(out, "alter {obj}, b=-1.0");
    for r in &spec.residues {
        if !r.csp_ppm.is_finite() {
            continue;
        }
        let val = r.csp_ppm.max(0.0);
        let sel = pymol_residue_selector(&obj, &r.chain, r.seq_id);
        let _ = writeln!(out, "alter {sel}, b={val:.6}");
    }

    let _ = writeln!(out, "color 0x94a3b8, ({obj} and polymer)");
    let _ = writeln!(
        out,
        "spectrum b, 0xe2e8f0 0xfef08a 0xf59e0b 0xea580c 0xb91c1c, ({obj} and polymer and b > -0.5), minimum=0.0000, maximum={csp_cap:.4}"
    );
    let _ = writeln!(out, "rebuild {obj}");

    if spec.show_surface {
        let transp = spec.surface_transparency.clamp(0.0, 0.95);
        let _ = writeln!(out, "show surface, ({obj} and polymer)");
        let _ = writeln!(out, "set transparency, {transp:.2}, ({obj} and polymer)");
    }

    if !spec.hotspots.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "set label_color, black");
        let _ = writeln!(out, "set label_size, 14");
        let _ = writeln!(out, "set label_outline_color, white");
        let _ = writeln!(out, "set label_position, [1.2, 1.2, 1.2]");
        for hs in &spec.hotspots {
            let sel = pymol_residue_selector(&obj, &hs.chain, hs.seq_id);
            let ca_sel = format!("({} and name CA)", sel.trim_matches(&['(', ')'][..]));
            let esc_label = hs.label.replace('\\', "\\\\").replace('"', "\\\"");
            if spec.show_hotspot_sticks {
                let st_sel = format!(
                    "({} and (sidechain or name CA))",
                    sel.trim_matches(&['(', ')'][..])
                );
                let _ = writeln!(out, "show sticks, {st_sel}");
            }
            let _ = writeln!(out, "label {ca_sel}, \"{esc_label}\"");
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "orient {obj}");
    if let Some(png_path) = spec
        .ray_png_out
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if png_path.chars().any(char::is_whitespace) {
            let esc = png_path.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = writeln!(
                out,
                "cmd.png(r\"{esc}\", width=2400, height=1800, dpi=300, ray=1)"
            );
        } else {
            let _ = writeln!(
                out,
                "png {png_path}, width=2400, height=1800, dpi=300, ray=1"
            );
        }
    }

    out
}

fn pymol_residue_selector(obj: &str, chain: &str, seq_id: i32) -> String {
    let ch = chain.trim();
    if ch.is_empty() {
        format!("({obj} and resi {seq_id})")
    } else {
        let clean_ch: String = ch
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if clean_ch.is_empty() {
            format!("({obj} and resi {seq_id})")
        } else {
            format!("({obj} and chain {clean_ch} and resi {seq_id})")
        }
    }
}

// ============================================================================
// 4. Pure-Rust Vector `%PDF-1.4` Canvas & Multi-Page Assembler
// ============================================================================

/// Encode UTF-8 string into PDF WinAnsi literal `(...)`, escaping `\`, `(`, `)`.
fn pdf_encode_literal(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 4);
    out.push(b'(');
    for ch in s.chars() {
        match ch {
            '\\' => out.extend_from_slice(b"\\\\"),
            '(' => out.extend_from_slice(b"\\("),
            ')' => out.extend_from_slice(b"\\)"),
            '−' | '–' => out.push(0x96),
            '—' => out.push(0x97),
            '•' => out.push(0x95),
            '‡' => out.push(0x87),
            '†' => out.push(0x86),
            '°' => out.push(0xB0),
            '±' => out.push(0xB1),
            '²' => out.push(0xB2),
            '³' => out.push(0xB3),
            'µ' | 'μ' => out.push(0xB5),
            '·' => out.push(0xB7),
            '¹' => out.push(0xB9),
            '×' => out.push(0xD7),
            '÷' => out.push(0xF7),
            'Δ' => out.push(b'D'),
            'δ' => out.push(b'd'),
            'α' => out.push(b'a'),
            'β' => out.push(b'b'),
            'γ' => out.push(b'g'),
            'σ' => out.push(b's'),
            'ω' => out.push(b'w'),
            '⁰' => out.push(b'0'),
            '⁴' => out.push(b'4'),
            '⁵' => out.push(b'5'),
            '⁶' => out.push(b'6'),
            '⁷' => out.push(b'7'),
            '⁸' => out.push(b'8'),
            '⁹' => out.push(b'9'),
            '\n' | '\r' | '\t' => out.push(b' '),
            c if (0x20..=0x7E).contains(&(c as u32)) => out.push(c as u8),
            _ => out.push(b'?'),
        }
    }
    out.push(b')');
    out
}

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Top-down (`+x` right, `+y` down) page vector canvas emitting PDF 1.4 content stream bytes.
struct PdfCanvas {
    width_pt: f64,
    height_pt: f64,
    stream: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
impl PdfCanvas {
    fn new(width_pt: f64, height_pt: f64, background: RgbaColor) -> Self {
        let w = width_pt.max(72.0);
        let h = height_pt.max(72.0);
        let mut stream = Vec::with_capacity(8192);
        stream.extend_from_slice(b"q\n1 J 1 j\n");
        if background.a > 0 {
            let [r, g, b] = background.to_pdf_rgb();
            let _ = writeln!(
                stream_fmt(&mut stream),
                "{r:.4} {g:.4} {b:.4} rg\n0 0 {w:.2} {h:.2} re f"
            );
        }
        Self {
            width_pt: w,
            height_pt: h,
            stream,
        }
    }

    #[inline]
    fn py(&self, y_top_down: f64) -> f64 {
        sanitize_f64(self.height_pt - y_top_down)
    }

    fn push_clip_rect(&mut self, x: f64, y_top: f64, w: f64, h: f64) {
        let cx = sanitize_f64(x);
        let cy = self.py(y_top + h);
        let cw = sanitize_f64(w.max(0.0));
        let ch = sanitize_f64(h.max(0.0));
        let _ = writeln!(self.stream, "q\n{cx:.2} {cy:.2} {cw:.2} {ch:.2} re W n");
    }

    fn pop_state(&mut self) {
        self.stream.extend_from_slice(b"Q\n");
    }

    fn write_dash(&mut self, dash: Option<[f64; 2]>) {
        match dash {
            Some([d1, d2]) => {
                let _ = writeln!(self.stream, "[{:.2} {:.2}] 0 d", d1.max(0.2), d2.max(0.2));
            }
            None => self.stream.extend_from_slice(b"[] 0 d\n"),
        }
    }

    fn fill_rect(&mut self, x: f64, y_top: f64, w: f64, h: f64, color: RgbaColor) {
        let [r, g, b] = color.to_pdf_rgb();
        let rx = sanitize_f64(x);
        let ry = self.py(y_top + h);
        let rw = sanitize_f64(w.max(0.0));
        let rh = sanitize_f64(h.max(0.0));
        let _ = writeln!(
            self.stream,
            "{r:.4} {g:.4} {b:.4} rg\n{rx:.2} {ry:.2} {rw:.2} {rh:.2} re f"
        );
    }

    fn stroke_rect(
        &mut self,
        x: f64,
        y_top: f64,
        w: f64,
        h: f64,
        line_w: f64,
        color: RgbaColor,
        dash: Option<[f64; 2]>,
    ) {
        self.write_dash(dash);
        let [r, g, b] = color.to_pdf_rgb();
        let rx = sanitize_f64(x);
        let ry = self.py(y_top + h);
        let rw = sanitize_f64(w.max(0.0));
        let rh = sanitize_f64(h.max(0.0));
        let _ = writeln!(
            self.stream,
            "{r:.4} {g:.4} {b:.4} RG\n{:.3} w\n{rx:.2} {ry:.2} {rw:.2} {rh:.2} re S",
            line_w.max(0.1)
        );
    }

    fn fill_and_stroke_rect(
        &mut self,
        x: f64,
        y_top: f64,
        w: f64,
        h: f64,
        line_w: f64,
        fill: RgbaColor,
        stroke: RgbaColor,
    ) {
        self.stream.extend_from_slice(b"[] 0 d\n");
        let [fr, fg, fb] = fill.to_pdf_rgb();
        let [sr, sg, sb] = stroke.to_pdf_rgb();
        let rx = sanitize_f64(x);
        let ry = self.py(y_top + h);
        let rw = sanitize_f64(w.max(0.0));
        let rh = sanitize_f64(h.max(0.0));
        let _ = writeln!(
            self.stream,
            "{fr:.4} {fg:.4} {fb:.4} rg\n{sr:.4} {sg:.4} {sb:.4} RG\n{:.3} w\n{rx:.2} {ry:.2} {rw:.2} {rh:.2} re B",
            line_w.max(0.1)
        );
    }

    fn draw_line(
        &mut self,
        p1: [f64; 2],
        p2: [f64; 2],
        line_w: f64,
        color: RgbaColor,
        dash: Option<[f64; 2]>,
    ) {
        if !p1[0].is_finite() || !p1[1].is_finite() || !p2[0].is_finite() || !p2[1].is_finite() {
            return;
        }
        self.write_dash(dash);
        let [r, g, b] = color.to_pdf_rgb();
        let _ = writeln!(
            self.stream,
            "{r:.4} {g:.4} {b:.4} RG\n{:.3} w\n{:.2} {:.2} m {:.2} {:.2} l S",
            line_w.max(0.1),
            p1[0],
            self.py(p1[1]),
            p2[0],
            self.py(p2[1])
        );
    }

    fn draw_polyline(
        &mut self,
        pts: &[[f64; 2]],
        closed: bool,
        line_w: f64,
        color: RgbaColor,
        dash: Option<[f64; 2]>,
    ) {
        if pts.len() < 2 {
            return;
        }
        if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
            return;
        }
        self.write_dash(dash);
        let [r, g, b] = color.to_pdf_rgb();
        let _ = writeln!(
            self.stream,
            "{r:.4} {g:.4} {b:.4} RG\n{:.3} w\n{:.2} {:.2} m",
            line_w.max(0.1),
            pts[0][0],
            self.py(pts[0][1])
        );
        let mut prev = pts[0];
        for &pt in &pts[1..] {
            let dx = pt[0] - prev[0];
            let dy = pt[1] - prev[1];
            if dx * dx + dy * dy < 1e-6 {
                continue;
            }
            let _ = writeln!(self.stream, "{:.2} {:.2} l", pt[0], self.py(pt[1]));
            prev = pt;
        }
        if closed {
            self.stream.extend_from_slice(b"h S\n");
        } else {
            self.stream.extend_from_slice(b"S\n");
        }
    }

    fn draw_circle(
        &mut self,
        center: [f64; 2],
        radius_pt: f64,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
    ) {
        if !center[0].is_finite() || !center[1].is_finite() || !radius_pt.is_finite() {
            return;
        }
        let r = radius_pt.max(0.2);
        let k = 0.55228475 * r;
        let cx = center[0];
        let cy = self.py(center[1]);
        self.stream.extend_from_slice(b"[] 0 d\n");
        if let Some(fc) = fill {
            let [cr, cg, cb] = fc.to_pdf_rgb();
            let _ = writeln!(self.stream, "{cr:.4} {cg:.4} {cb:.4} rg");
        }
        if let Some((sw, sc)) = stroke {
            let [cr, cg, cb] = sc.to_pdf_rgb();
            let _ = writeln!(
                self.stream,
                "{cr:.4} {cg:.4} {cb:.4} RG\n{:.3} w",
                sw.max(0.1)
            );
        }
        let _ = writeln!(
            self.stream,
            "{:.2} {:.2} m\n\
             {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c\n\
             {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c\n\
             {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c\n\
             {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c\nh",
            cx + r,
            cy,
            cx + r,
            cy + k,
            cx + k,
            cy + r,
            cx,
            cy + r,
            cx - k,
            cy + r,
            cx - r,
            cy + k,
            cx - r,
            cy,
            cx - r,
            cy - k,
            cx - k,
            cy - r,
            cx,
            cy - r,
            cx + k,
            cy - r,
            cx + r,
            cy - k,
            cx + r,
            cy
        );
        match (fill.is_some(), stroke.is_some()) {
            (true, true) => self.stream.extend_from_slice(b"B\n"),
            (true, false) => self.stream.extend_from_slice(b"f\n"),
            (false, true) => self.stream.extend_from_slice(b"S\n"),
            (false, false) => self.stream.extend_from_slice(b"n\n"),
        }
    }

    fn draw_diamond(
        &mut self,
        center: [f64; 2],
        half_pt: f64,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
    ) {
        if !center[0].is_finite() || !center[1].is_finite() {
            return;
        }
        let r = half_pt.max(0.5);
        let cx = center[0];
        let cy = self.py(center[1]);
        self.stream.extend_from_slice(b"[] 0 d\n");
        if let Some(fc) = fill {
            let [cr, cg, cb] = fc.to_pdf_rgb();
            let _ = writeln!(self.stream, "{cr:.4} {cg:.4} {cb:.4} rg");
        }
        if let Some((sw, sc)) = stroke {
            let [cr, cg, cb] = sc.to_pdf_rgb();
            let _ = writeln!(
                self.stream,
                "{cr:.4} {cg:.4} {cb:.4} RG\n{:.3} w",
                sw.max(0.1)
            );
        }
        let _ = writeln!(
            self.stream,
            "{:.2} {:.2} m\n{:.2} {:.2} l\n{:.2} {:.2} l\n{:.2} {:.2} l\nh",
            cx,
            cy + r,
            cx + r,
            cy,
            cx,
            cy - r,
            cx - r,
            cy
        );
        match (fill.is_some(), stroke.is_some()) {
            (true, true) => self.stream.extend_from_slice(b"B\n"),
            (true, false) => self.stream.extend_from_slice(b"f\n"),
            (false, true) => self.stream.extend_from_slice(b"S\n"),
            (false, false) => self.stream.extend_from_slice(b"n\n"),
        }
    }

    fn draw_crosshair_marker(
        &mut self,
        center: [f64; 2],
        arm_pt: f64,
        line_w: f64,
        color: RgbaColor,
    ) {
        self.draw_line(
            [center[0] - arm_pt, center[1]],
            [center[0] + arm_pt, center[1]],
            line_w,
            color,
            None,
        );
        self.draw_line(
            [center[0], center[1] - arm_pt],
            [center[0], center[1] + arm_pt],
            line_w,
            color,
            None,
        );
    }

    fn draw_polygon(
        &mut self,
        pts: &[[f64; 2]],
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
    ) {
        if pts.len() < 3 || pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
            return;
        }
        self.stream.extend_from_slice(b"[] 0 d\n");
        if let Some(fc) = fill {
            let [r, g, b] = fc.to_pdf_rgb();
            let _ = writeln!(self.stream, "{r:.4} {g:.4} {b:.4} rg");
        }
        if let Some((sw, sc)) = stroke {
            let [r, g, b] = sc.to_pdf_rgb();
            let _ = writeln!(self.stream, "{r:.4} {g:.4} {b:.4} RG\n{:.3} w", sw.max(0.1));
        }
        let _ = writeln!(self.stream, "{:.2} {:.2} m", pts[0][0], self.py(pts[0][1]));
        for &pt in &pts[1..] {
            let _ = writeln!(self.stream, "{:.2} {:.2} l", pt[0], self.py(pt[1]));
        }
        match (fill.is_some(), stroke.is_some()) {
            (true, true) => self.stream.extend_from_slice(b"h B\n"),
            (true, false) => self.stream.extend_from_slice(b"h f\n"),
            (false, true) => self.stream.extend_from_slice(b"h S\n"),
            (false, false) => self.stream.extend_from_slice(b"n\n"),
        }
    }

    fn draw_path_cmds(
        &mut self,
        cmds: &[PathCmd],
        ox: f64,
        oy: f64,
        scale: f64,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
        dash: Option<[f64; 2]>,
    ) {
        if cmds.is_empty() {
            return;
        }
        self.write_dash(dash);
        if let Some(fc) = fill {
            let [r, g, b] = fc.to_pdf_rgb();
            let _ = writeln!(self.stream, "{r:.4} {g:.4} {b:.4} rg");
        }
        if let Some((sw, sc)) = stroke {
            let [r, g, b] = sc.to_pdf_rgb();
            let _ = writeln!(
                self.stream,
                "{r:.4} {g:.4} {b:.4} RG\n{:.3} w",
                (sw * scale).max(0.15)
            );
        }
        let mut closed = false;
        for cmd in cmds {
            match *cmd {
                PathCmd::MoveTo(x, y) => {
                    let _ = writeln!(
                        self.stream,
                        "{:.2} {:.2} m",
                        ox + x * scale,
                        self.py(oy + y * scale)
                    );
                }
                PathCmd::LineTo(x, y) => {
                    let _ = writeln!(
                        self.stream,
                        "{:.2} {:.2} l",
                        ox + x * scale,
                        self.py(oy + y * scale)
                    );
                }
                PathCmd::CubicTo(x1, y1, x2, y2, x, y) => {
                    let _ = writeln!(
                        self.stream,
                        "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} c",
                        ox + x1 * scale,
                        self.py(oy + y1 * scale),
                        ox + x2 * scale,
                        self.py(oy + y2 * scale),
                        ox + x * scale,
                        self.py(oy + y * scale)
                    );
                }
                PathCmd::Close => {
                    self.stream.extend_from_slice(b"h\n");
                    closed = true;
                }
            }
        }
        let op = match (fill.is_some(), stroke.is_some(), closed) {
            (true, true, _) => b"B\n".as_slice(),
            (true, false, _) => b"f\n".as_slice(),
            (false, true, _) => b"S\n".as_slice(),
            (false, false, _) => b"n\n".as_slice(),
        };
        self.stream.extend_from_slice(op);
    }

    fn draw_circle_styled(
        &mut self,
        center: [f64; 2],
        radius_pt: f64,
        fill: Option<RgbaColor>,
        stroke: Option<(f64, RgbaColor)>,
        dash: Option<[f64; 2]>,
    ) {
        self.write_dash(dash);
        self.draw_circle(center, radius_pt, fill, stroke);
    }

    fn draw_text(
        &mut self,
        x: f64,
        baseline_y: f64,
        text: &str,
        font_size_pt: f64,
        bold: bool,
        italic: bool,
        color: RgbaColor,
    ) {
        if text.is_empty() || !x.is_finite() || !baseline_y.is_finite() {
            return;
        }
        let font_tag = match (bold, italic) {
            (false, false) => "/F1",
            (true, false) => "/F2",
            (false, true) => "/F3",
            (true, true) => "/F4",
        };
        let [r, g, b] = color.to_pdf_rgb();
        let _ = write!(
            self.stream,
            "BT\n{r:.4} {g:.4} {b:.4} rg\n{font_tag} {font_size_pt:.2} Tf\n{:.2} {:.2} Td\n",
            x,
            self.py(baseline_y)
        );
        self.stream.extend_from_slice(&pdf_encode_literal(text));
        self.stream.extend_from_slice(b" Tj\nET\n");
    }

    fn draw_text_centered(
        &mut self,
        cx: f64,
        baseline_y: f64,
        text: &str,
        font_size_pt: f64,
        bold: bool,
        italic: bool,
        color: RgbaColor,
    ) {
        let w = text_advance_pt(text, font_size_pt);
        self.draw_text(
            cx - 0.5 * w,
            baseline_y,
            text,
            font_size_pt,
            bold,
            italic,
            color,
        );
    }

    fn draw_text_right(
        &mut self,
        rx: f64,
        baseline_y: f64,
        text: &str,
        font_size_pt: f64,
        bold: bool,
        italic: bool,
        color: RgbaColor,
    ) {
        let w = text_advance_pt(text, font_size_pt);
        self.draw_text(rx - w, baseline_y, text, font_size_pt, bold, italic, color);
    }

    fn draw_text_rotated_90_ccw(
        &mut self,
        baseline_x: f64,
        center_y: f64,
        text: &str,
        font_size_pt: f64,
        bold: bool,
        color: RgbaColor,
    ) {
        if text.is_empty() || !baseline_x.is_finite() || !center_y.is_finite() {
            return;
        }
        let font_tag = if bold { "/F2" } else { "/F1" };
        let w = text_advance_pt(text, font_size_pt);
        let x_pdf = sanitize_f64(baseline_x);
        let y_pdf = sanitize_f64(self.py(center_y) - 0.5 * w);
        let [r, g, b] = color.to_pdf_rgb();
        let _ = write!(
            self.stream,
            "BT\n{r:.4} {g:.4} {b:.4} rg\n{font_tag} {font_size_pt:.2} Tf\n0 1 -1 0 {x_pdf:.2} {y_pdf:.2} Tm\n"
        );
        self.stream.extend_from_slice(&pdf_encode_literal(text));
        self.stream.extend_from_slice(b" Tj\nET\n");
    }

    fn finish(mut self) -> PdfPageContent {
        self.stream.extend_from_slice(b"Q\n");
        PdfPageContent {
            width_pt: self.width_pt,
            height_pt: self.height_pt,
            stream: self.stream,
        }
    }
}

/// Thin adapter allowing `writeln!(stream_fmt(&mut vec), ...)` onto `Vec<u8>`.
fn stream_fmt(buf: &mut Vec<u8>) -> &mut Vec<u8> {
    buf
}

trait ByteWrite {
    fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) -> std::fmt::Result;
}

impl ByteWrite for Vec<u8> {
    fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) -> std::fmt::Result {
        std::io::Write::write_fmt(self, args).map_err(|_| std::fmt::Error)
    }
}

/// Assemble one or more [`PdfPageContent`] pages into a valid standalone `%PDF-1.4` byte buffer
/// with shared Type1 Helvetica WinAnsi font objects and exact 20-byte `xref` offsets.
pub fn assemble_multi_page_pdf(pages: &[PdfPageContent]) -> Vec<u8> {
    let fallback;
    let page_slice: &[PdfPageContent] = if pages.is_empty() {
        fallback = [PdfCanvas::new(
            PageSetup::US_LETTER.width_pt,
            PageSetup::US_LETTER.height_pt,
            RgbaColor::WHITE,
        )
        .finish()];
        &fallback
    } else {
        pages
    };

    let n_pages = page_slice.len();
    let total_stream_bytes: usize = page_slice.iter().map(|p| p.stream.len()).sum();
    let mut pdf: Vec<u8> = Vec::with_capacity(2048 + total_stream_bytes + n_pages * 220);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets: Vec<usize> = Vec::with_capacity(6 + 2 * n_pages);
    let push_obj = |pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &[u8]| {
        offsets.push(pdf.len());
        let _ = writeln!(pdf, "{id} 0 obj");
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };

    // Object 1: Catalog
    push_obj(
        &mut pdf,
        &mut offsets,
        1,
        b"<< /Type /Catalog /Pages 2 0 R >>",
    );

    // Object 2: Pages dictionary referencing page object IDs 7, 9, 11, ...
    let mut kids = String::with_capacity(n_pages * 8);
    for idx in 0..n_pages {
        if idx > 0 {
            kids.push(' ');
        }
        let page_obj_id = 7 + 2 * idx;
        let _ = write!(kids, "{page_obj_id} 0 R");
    }
    let pages_dict = format!("<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>");
    push_obj(&mut pdf, &mut offsets, 2, pages_dict.as_bytes());

    // Objects 3..=6: Shared standard Type1 PDF fonts (WinAnsiEncoding)
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        4,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        6,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-BoldOblique /Encoding /WinAnsiEncoding >>",
    );

    // Objects 7..(6 + 2*n_pages): Page + Content Stream pairs
    for (idx, pg) in page_slice.iter().enumerate() {
        let page_id = 7 + 2 * idx;
        let stream_id = page_id + 1;
        let w = sanitize_f64(pg.width_pt.max(72.0));
        let h = sanitize_f64(pg.height_pt.max(72.0));
        let page_dict = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2} {h:.2}] \
             /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R >> >> \
             /Contents {stream_id} 0 R >>"
        );
        push_obj(&mut pdf, &mut offsets, page_id, page_dict.as_bytes());

        offsets.push(pdf.len());
        let _ = write!(
            pdf,
            "{stream_id} 0 obj\n<< /Length {} >>\nstream\n",
            pg.stream.len()
        );
        pdf.extend_from_slice(&pg.stream);
        if !pg.stream.ends_with(b"\n") {
            pdf.push(b'\n');
        }
        pdf.extend_from_slice(b"endstream\nendobj\n");
    }

    let xref_pos = pdf.len();
    let total_objs = offsets.len() + 1;
    let _ = write!(pdf, "xref\n0 {total_objs}\n0000000000 65535 f \n");
    for off in &offsets {
        let _ = writeln!(pdf, "{off:010} 00000 n ");
    }
    let _ = write!(
        pdf,
        "trailer\n<< /Size {total_objs} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    );

    pdf
}

/// Render a sequence of [`PdfFigurePage`] specifications into a multi-page `%PDF-1.4` document.
pub fn render_multi_page_pdf(pages: &[PdfFigurePage<'_>]) -> Vec<u8> {
    let mut rendered: Vec<PdfPageContent> = Vec::with_capacity(pages.len());
    for page in pages {
        match page {
            PdfFigurePage::Overlay2D(spec) => rendered.push(render_overlay_2d_page(spec)),
            PdfFigurePage::ZoomStripGrid(spec) => {
                rendered.extend(render_zoom_strip_grid_pages(spec))
            }
            PdfFigurePage::Summary(spec) => rendered.extend(render_csp_kd_summary_pages(spec)),
            PdfFigurePage::RawPage(raw) => rendered.push(raw.clone()),
        }
    }
    assemble_multi_page_pdf(&rendered)
}

// ============================================================================
// 5. Shared Plot Geometry, Tick Formatting & Typography Helpers
// ============================================================================

const INK_PRIMARY: RgbaColor = RgbaColor::rgb(0x0F, 0x17, 0x2A);
const INK_MUTED: RgbaColor = RgbaColor::rgb(0x47, 0x55, 0x69);
const INK_SUBTLE: RgbaColor = RgbaColor::rgb(0x94, 0xA3, 0xB8);
const GRID_LINE: RgbaColor = RgbaColor::rgb(0xE2, 0xE8, 0xF0);
const PLOT_BG: RgbaColor = RgbaColor::rgb(0xF8, 0xFA, 0xFC);
const BORDER_INK: RgbaColor = RgbaColor::rgb(0x33, 0x41, 0x55);

fn normalize_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_to_width(s: &str, max_width_pt: f64, font_size_pt: f64) -> String {
    if text_advance_pt(s, font_size_pt) <= max_width_pt {
        return s.to_string();
    }
    let ell = "...";
    let ell_w = text_advance_pt(ell, font_size_pt);
    let mut out = String::new();
    let mut cur_w = 0.0;
    for ch in s.chars() {
        let cw = crate::octet_render::char_advance_em(ch) * font_size_pt;
        if cur_w + cw + ell_w > max_width_pt {
            break;
        }
        out.push(ch);
        cur_w += cw;
    }
    if out.is_empty() {
        ell.to_string()
    } else {
        out.push_str(ell);
        out
    }
}

fn wrap_two_lines(s: &str, max_width_pt: f64, font_size_pt: f64) -> Vec<String> {
    let clean = normalize_single_line(s);
    if clean.is_empty() {
        return Vec::new();
    }
    if text_advance_pt(&clean, font_size_pt) <= max_width_pt {
        return vec![clean];
    }
    let mut line1 = String::new();
    let mut rest_idx = 0_usize;
    let mut found_break = false;
    for (idx, word) in clean.split_whitespace().enumerate() {
        let cand = if line1.is_empty() {
            word.to_string()
        } else {
            format!("{line1} {word}")
        };
        if text_advance_pt(&cand, font_size_pt) <= max_width_pt || idx == 0 {
            line1 = cand;
            rest_idx = idx + 1;
        } else {
            found_break = true;
            break;
        }
    }
    if !found_break {
        return vec![truncate_to_width(&line1, max_width_pt, font_size_pt)];
    }
    let line2_raw: String = clean
        .split_whitespace()
        .skip(rest_idx)
        .collect::<Vec<_>>()
        .join(" ");
    if line2_raw.is_empty() {
        vec![truncate_to_width(&line1, max_width_pt, font_size_pt)]
    } else {
        vec![
            truncate_to_width(&line1, max_width_pt, font_size_pt),
            truncate_to_width(&line2_raw, max_width_pt, font_size_pt),
        ]
    }
}

fn wrap_all_lines(s: &str, max_width_pt: f64, font_size_pt: f64) -> Vec<String> {
    let mut lines = Vec::new();
    for para in s.lines() {
        let clean = normalize_single_line(para);
        if clean.is_empty() {
            continue;
        }
        if text_advance_pt(&clean, font_size_pt) <= max_width_pt {
            lines.push(clean);
            continue;
        }
        let mut cur = String::new();
        for word in clean.split_whitespace() {
            let cand = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if text_advance_pt(&cand, font_size_pt) <= max_width_pt {
                cur = cand;
            } else {
                if !cur.is_empty() {
                    lines.push(cur);
                }
                if text_advance_pt(word, font_size_pt) <= max_width_pt {
                    cur = word.to_string();
                } else {
                    lines.push(truncate_to_width(word, max_width_pt, font_size_pt));
                    cur = String::new();
                }
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn nice_ticks(start: f64, end: f64, target_count: usize) -> (Vec<f64>, usize) {
    if !start.is_finite() || !end.is_finite() {
        return (Vec::new(), 1);
    }
    let lo = start.min(end);
    let hi = start.max(end);
    let span = hi - lo;
    if span <= 1e-12 {
        return (vec![lo], 2);
    }
    let raw_step = span / (target_count.max(2) as f64);
    let mag = 10.0_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let mult = if norm <= 1.2 {
        1.0
    } else if norm <= 2.4 {
        2.0
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    let step = mult * mag;
    let k0 = (lo / step - 1e-9).ceil() as i64;
    let k1 = (hi / step + 1e-9).floor() as i64;
    let mut ticks = Vec::new();
    if k1 >= k0 && (k1 - k0) <= 64 {
        for k in k0..=k1 {
            let mut v = (k as f64) * step;
            if v.abs() < 1e-12 {
                v = 0.0;
            }
            if v >= lo - 1e-9 * span && v <= hi + 1e-9 * span {
                ticks.push(v);
            }
        }
    }
    let decimals = if step >= 1.0 - 1e-9 {
        0
    } else if step >= 0.1 - 1e-9 {
        1
    } else if step >= 0.01 - 1e-9 {
        2
    } else {
        3
    };
    (ticks, decimals)
}

fn format_tick(val: f64, decimals: usize) -> String {
    let v = if val.abs() < 1e-12 { 0.0 } else { val };
    format!("{v:.prec$}", prec = decimals)
}

#[derive(Debug, Clone, Copy)]
struct PlotRect2D {
    x0: f64,
    y0: f64,
    w: f64,
    h: f64,
    view: ContourViewBox,
}

impl PlotRect2D {
    #[inline]
    fn map_x(self, x_ppm: f64) -> f64 {
        let span = self.view.x_right_ppm - self.view.x_left_ppm;
        let t = if span.abs() < 1e-12 {
            0.5
        } else {
            (x_ppm - self.view.x_left_ppm) / span
        };
        self.x0 + t * self.w
    }

    #[inline]
    fn map_y(self, y_ppm: f64) -> f64 {
        let span = self.view.y_bottom_ppm - self.view.y_top_ppm;
        let t = if span.abs() < 1e-12 {
            0.5
        } else {
            (y_ppm - self.view.y_top_ppm) / span
        };
        self.y0 + t * self.h
    }

    #[inline]
    fn contains_ppm(self, x_ppm: f64, y_ppm: f64) -> bool {
        x_ppm >= self.view.x_min() - 1e-9
            && x_ppm <= self.view.x_max() + 1e-9
            && y_ppm >= self.view.y_min() - 1e-9
            && y_ppm <= self.view.y_max() + 1e-9
    }
}

struct ContourLayerDraw<'a> {
    spec: &'a Spectrum2D,
    levels: ContourLevelSet,
    pos_color: RgbaColor,
    neg_color: RgbaColor,
    nudge: [f64; 2],
    line_width_pt: f64,
}

fn draw_clipped_contour_layers(
    canvas: &mut PdfCanvas,
    rect: PlotRect2D,
    layers: &[ContourLayerDraw<'_>],
) {
    canvas.push_clip_rect(rect.x0, rect.y0, rect.w, rect.h);
    for layer in layers {
        for &lvl in &layer.levels.positive_levels {
            let polylines = extract_contour_polylines(layer.spec, rect.view, lvl, layer.nudge);
            for poly in polylines {
                let pts: Vec<[f64; 2]> = poly
                    .into_iter()
                    .map(|p| [rect.map_x(p[0]), rect.map_y(p[1])])
                    .collect();
                let closed = pts.len() >= 3 && pts.first() == pts.last();
                canvas.draw_polyline(&pts, closed, layer.line_width_pt, layer.pos_color, None);
            }
        }
        for &lvl in &layer.levels.negative_levels {
            let polylines = extract_contour_polylines(layer.spec, rect.view, lvl, layer.nudge);
            for poly in polylines {
                let pts: Vec<[f64; 2]> = poly
                    .into_iter()
                    .map(|p| [rect.map_x(p[0]), rect.map_y(p[1])])
                    .collect();
                let closed = pts.len() >= 3 && pts.first() == pts.last();
                canvas.draw_polyline(
                    &pts,
                    closed,
                    layer.line_width_pt,
                    layer.neg_color,
                    Some([2.6, 1.7]),
                );
            }
        }
    }
    canvas.pop_state();
}

// ============================================================================
// 6. 2D Contour Overlay PDF Renderer (`render_overlay_2d_pdf`)
// ============================================================================

/// Render a publication-quality vector 2D contour overlay (`%PDF-1.4`) from [`OverlayPdfSpec`].
pub fn render_overlay_2d_pdf(spec: &OverlayPdfSpec<'_>) -> Vec<u8> {
    let page = render_overlay_2d_page(spec);
    assemble_multi_page_pdf(&[page])
}

fn render_overlay_2d_page(spec: &OverlayPdfSpec<'_>) -> PdfPageContent {
    let w = spec.page_setup.width_pt.max(240.0);
    let h = spec.page_setup.height_pt.max(200.0);
    let margin = spec.page_setup.margin_pt.clamp(18.0, 72.0);
    let mut canvas = PdfCanvas::new(w, h, spec.background);

    // Header
    let mut top_y = margin;
    canvas.draw_text(
        margin,
        top_y + 11.0,
        &spec.title,
        13.0,
        true,
        false,
        INK_PRIMARY,
    );
    top_y += 17.0;
    if let Some(sub) = spec
        .subtitle
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let sub_clean = truncate_to_width(&normalize_single_line(sub), w - 2.0 * margin, 8.5);
        canvas.draw_text(
            margin,
            top_y + 7.5,
            &sub_clean,
            8.5,
            false,
            false,
            INK_MUTED,
        );
        top_y += 14.0;
    }
    top_y += 6.0;

    let visible_layers: Vec<&OverlayLayerPdf<'_>> =
        spec.layers.iter().filter(|l| l.visible).collect();
    let legend_w = if spec.show_legend && !visible_layers.is_empty() {
        164.0_f64.min((w - 2.0 * margin) * 0.30)
    } else {
        0.0
    };
    let legend_gap = if legend_w > 0.0 { 14.0 } else { 0.0 };

    // Y ticks determine left margin needed to keep rotated y_label crisp and non-overlapping.
    let (x_ticks, x_dec) = nice_ticks(spec.view.x_left_ppm, spec.view.x_right_ppm, 7);
    let (y_ticks, y_dec) = nice_ticks(spec.view.y_top_ppm, spec.view.y_bottom_ppm, 6);
    let max_y_tick_w = y_ticks
        .iter()
        .map(|&t| text_advance_pt(&format_tick(t, y_dec), 8.5))
        .fold(24.0_f64, f64::max);

    let left_pad = max_y_tick_w + 26.0;
    let bottom_pad = 36.0;
    let plot_x0 = margin + left_pad;
    let plot_x1 = (w - margin - legend_w - legend_gap).max(plot_x0 + 80.0);
    let plot_y0 = top_y;
    let plot_y1 = (h - margin - bottom_pad).max(plot_y0 + 80.0);
    let rect = PlotRect2D {
        x0: plot_x0,
        y0: plot_y0,
        w: plot_x1 - plot_x0,
        h: plot_y1 - plot_y0,
        view: spec.view,
    };

    // Plot interior backdrop & grid
    canvas.fill_rect(rect.x0, rect.y0, rect.w, rect.h, PLOT_BG);
    if spec.show_grid {
        for &xt in &x_ticks {
            let px = rect.map_x(xt);
            if px >= rect.x0 - 0.5 && px <= rect.x0 + rect.w + 0.5 {
                canvas.draw_line([px, rect.y0], [px, plot_y1], 0.45, GRID_LINE, None);
            }
        }
        for &yt in &y_ticks {
            let py = rect.map_y(yt);
            if py >= rect.y0 - 0.5 && py <= plot_y1 + 0.5 {
                canvas.draw_line([rect.x0, py], [plot_x1, py], 0.45, GRID_LINE, None);
            }
        }
    }

    // Contour layers (clipped strictly inside plot rect via PDF `W n`)
    let contour_inputs: Vec<ContourLayerDraw<'_>> = visible_layers
        .iter()
        .map(|l| ContourLayerDraw {
            spec: l.spectrum,
            levels: ContourLevelSet::geometric(
                l.base_level,
                l.level_factor,
                l.num_levels,
                l.show_negative,
            ),
            pos_color: l.pos_color,
            neg_color: l.neg_color,
            nudge: l.ppm_nudge,
            line_width_pt: l.line_width_pt,
        })
        .collect();
    draw_clipped_contour_layers(&mut canvas, rect, &contour_inputs);

    // Crosshairs & peak annotations (clipped inside plot box)
    canvas.push_clip_rect(rect.x0, rect.y0, rect.w, rect.h);
    for ch in &spec.crosshairs {
        if !rect.contains_ppm(ch.h_ppm, ch.n_ppm) {
            continue;
        }
        let cx = rect.map_x(ch.h_ppm);
        let cy = rect.map_y(ch.n_ppm);
        if ch.full_span {
            canvas.draw_line(
                [rect.x0, cy],
                [plot_x1, cy],
                0.65,
                ch.color,
                Some([3.0, 2.2]),
            );
            canvas.draw_line(
                [cx, rect.y0],
                [cx, plot_y1],
                0.65,
                ch.color,
                Some([3.0, 2.2]),
            );
        } else {
            canvas.draw_crosshair_marker([cx, cy], 5.0, 0.85, ch.color);
        }
        if let Some(lbl) = ch.label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let lx = (cx + 5.0).min(plot_x1 - text_advance_pt(lbl, 7.5) - 4.0);
            let ly = (cy - 5.0).max(rect.y0 + 10.0);
            canvas.draw_text(lx, ly, lbl, 7.5, true, false, ch.color);
        }
    }

    let mut placed_boxes: Vec<[f64; 4]> = Vec::with_capacity(spec.peaks.len());
    for pk in &spec.peaks {
        if !rect.contains_ppm(pk.h_ppm, pk.n_ppm) {
            continue;
        }
        let px = rect.map_x(pk.h_ppm);
        let py = rect.map_y(pk.n_ppm);
        let col = pk.color.unwrap_or(INK_PRIMARY);
        if pk.show_crosshair {
            canvas.draw_crosshair_marker([px, py], 3.2, 0.85, col);
        } else {
            canvas.draw_circle([px, py], 1.8, Some(col), Some((0.5, RgbaColor::WHITE)));
        }

        let label = pk.label.trim();
        if label.is_empty() {
            continue;
        }
        let font_sz = 7.5;
        let lw = text_advance_pt(label, font_sz) + 4.0;
        let lh = 9.5;
        let box_rect = if let Some([dx, dy]) = pk.label_offset_pt {
            [
                px + dx,
                py + dy - lh * 0.75,
                px + dx + lw,
                py + dy + lh * 0.25,
            ]
        } else {
            choose_non_overlapping_box(
                px,
                py,
                lw,
                lh,
                rect.x0,
                rect.y0,
                plot_x1,
                plot_y1,
                &placed_boxes,
            )
        };
        let cx_box = 0.5 * (box_rect[0] + box_rect[2]);
        let cy_box = 0.5 * (box_rect[1] + box_rect[3]);
        let dist = ((cx_box - px).powi(2) + (cy_box - py).powi(2)).sqrt();
        if pk.draw_leader && (pk.label_offset_pt.is_some() || dist > 11.5) && dist > 6.0 {
            let anchor_x = px.clamp(box_rect[0], box_rect[2]);
            let anchor_y = py.clamp(box_rect[1], box_rect[3]);
            canvas.draw_line([px, py], [anchor_x, anchor_y], 0.55, INK_MUTED, None);
        }
        canvas.fill_rect(
            box_rect[0],
            box_rect[1],
            box_rect[2] - box_rect[0],
            box_rect[3] - box_rect[1],
            RgbaColor::WHITE,
        );
        canvas.draw_text(
            box_rect[0] + 2.0,
            box_rect[3] - 2.0,
            label,
            font_sz,
            false,
            false,
            col,
        );
        placed_boxes.push(box_rect);
    }
    canvas.pop_state();

    // Border & ticks
    canvas.stroke_rect(rect.x0, rect.y0, rect.w, rect.h, 0.95, BORDER_INK, None);

    for &xt in &x_ticks {
        let px = rect.map_x(xt);
        if px >= rect.x0 - 0.5 && px <= plot_x1 + 0.5 {
            canvas.draw_line([px, plot_y1], [px, plot_y1 + 4.5], 0.75, BORDER_INK, None);
            let txt = format_tick(xt, x_dec);
            canvas.draw_text_centered(px, plot_y1 + 14.5, &txt, 8.5, false, false, INK_MUTED);
        }
    }
    for &yt in &y_ticks {
        let py = rect.map_y(yt);
        if py >= rect.y0 - 0.5 && py <= plot_y1 + 0.5 {
            canvas.draw_line([rect.x0 - 4.5, py], [rect.x0, py], 0.75, BORDER_INK, None);
            let txt = format_tick(yt, y_dec);
            canvas.draw_text_right(rect.x0 - 7.5, py + 2.8, &txt, 8.5, false, false, INK_MUTED);
        }
    }

    // Axis labels
    canvas.draw_text_centered(
        rect.x0 + 0.5 * rect.w,
        plot_y1 + 29.0,
        &spec.x_label,
        9.5,
        true,
        false,
        INK_PRIMARY,
    );
    canvas.draw_text_rotated_90_ccw(
        rect.x0 - max_y_tick_w - 15.0,
        rect.y0 + 0.5 * rect.h,
        &spec.y_label,
        9.5,
        true,
        INK_PRIMARY,
    );

    // Legend box on right
    if legend_w > 0.0 {
        let lx = plot_x1 + legend_gap;
        let ly = rect.y0;
        let mut cursor_y = ly + 18.0;
        let max_text_w = legend_w - 28.0;

        // Pre-compute required legend height
        let mut rows_meta: Vec<(Vec<String>, &OverlayLayerPdf<'_>)> =
            Vec::with_capacity(visible_layers.len());
        let mut content_h = 24.0;
        for layer in &visible_layers {
            let wrapped = wrap_two_lines(&layer.title, max_text_w, 7.8);
            let lines_n = wrapped.len().max(1);
            content_h += (lines_n as f64) * 10.0 + 14.0;
            rows_meta.push((wrapped, layer));
        }
        let box_h = content_h.min(rect.h);
        canvas.fill_and_stroke_rect(
            lx,
            ly,
            legend_w,
            box_h,
            0.75,
            PLOT_BG,
            RgbaColor::rgb(0xCB, 0xD5, 0xE1),
        );
        canvas.draw_text(
            lx + 8.0,
            ly + 13.0,
            "Spectra Legend",
            8.5,
            true,
            false,
            INK_PRIMARY,
        );
        cursor_y += 6.0;

        for (wrapped, layer) in rows_meta {
            if cursor_y + 18.0 > ly + box_h {
                break;
            }
            // Positive solid swatch + optional negative dashed swatch
            canvas.fill_rect(lx + 8.0, cursor_y - 6.5, 10.0, 6.5, layer.pos_color);
            if layer.show_negative {
                canvas.draw_line(
                    [lx + 8.0, cursor_y + 3.0],
                    [lx + 18.0, cursor_y + 3.0],
                    1.1,
                    layer.neg_color,
                    Some([2.4, 1.4]),
                );
            }
            for (li, line) in wrapped.iter().enumerate() {
                canvas.draw_text(
                    lx + 22.0,
                    cursor_y + (li as f64) * 9.5,
                    line,
                    7.8,
                    li == 0,
                    false,
                    INK_PRIMARY,
                );
            }
            let meta_y = cursor_y + ((wrapped.len().max(1) as f64) - 0.1) * 9.5;
            let meta = if layer.ppm_nudge[0].abs() > 1e-4 || layer.ppm_nudge[1].abs() > 1e-4 {
                format!(
                    "lvl {:.1e} · Δ({:+.3},{:+.2})",
                    layer.base_level, layer.ppm_nudge[0], layer.ppm_nudge[1]
                )
            } else {
                format!("base {:.2e} · {} lvls", layer.base_level, layer.num_levels)
            };
            let meta_fit = truncate_to_width(&meta, max_text_w, 6.8);
            canvas.draw_text(lx + 22.0, meta_y, &meta_fit, 6.8, false, false, INK_MUTED);
            cursor_y = meta_y + 12.5;
        }
    }

    canvas.finish()
}

#[allow(clippy::too_many_arguments)]
fn choose_non_overlapping_box(
    px: f64,
    py: f64,
    w: f64,
    h: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    placed: &[[f64; 4]],
) -> [f64; 4] {
    let candidates = [
        (5.0, -4.0 - h),
        (-w - 5.0, -4.0 - h),
        (5.0, 4.0),
        (-w - 5.0, 4.0),
        (13.0, -11.0 - h),
        (-w - 13.0, -11.0 - h),
        (13.0, 11.0),
        (-w - 13.0, 11.0),
    ];
    for (dx, dy) in candidates {
        let bx0 = px + dx;
        let by0 = py + dy;
        let bx1 = bx0 + w;
        let by1 = by0 + h;
        if bx0 < x0 + 2.0 || bx1 > x1 - 2.0 || by0 < y0 + 2.0 || by1 > y1 - 2.0 {
            continue;
        }
        let overlaps = placed
            .iter()
            .any(|p| bx0 < p[2] + 1.5 && bx1 > p[0] - 1.5 && by0 < p[3] + 1.5 && by1 > p[1] - 1.5);
        if !overlaps {
            return [bx0, by0, bx1, by1];
        }
    }
    let bx0 = (px + 5.0).clamp(x0 + 2.0, (x1 - w - 2.0).max(x0 + 2.0));
    let by0 = (py - 4.0 - h).clamp(y0 + 2.0, (y1 - h - 2.0).max(y0 + 2.0));
    [bx0, by0, bx0 + w, by0 + h]
}

// ============================================================================
// 7. Multi-Panel Zoom Strip Grid PDF Renderer (`render_zoom_strip_grid_pdf`)
// ============================================================================

/// Render a multi-panel local zoom strip grid (`cols x rows` per page, auto-paginated) across
/// titration/condition spectra into standalone vector `%PDF-1.4`.
pub fn render_zoom_strip_grid_pdf(spec: &ZoomGridPdfSpec<'_>) -> Vec<u8> {
    let pages = render_zoom_strip_grid_pages(spec);
    assemble_multi_page_pdf(&pages)
}

fn render_zoom_strip_grid_pages(spec: &ZoomGridPdfSpec<'_>) -> Vec<PdfPageContent> {
    let cols = spec.cols.max(1);
    let rows = spec.rows.max(1);
    let per_page = cols * rows;
    let total_pages = if spec.panels.is_empty() {
        1
    } else {
        spec.panels.len().div_ceil(per_page)
    };

    let w = spec.page_setup.width_pt.max(240.0);
    let h = spec.page_setup.height_pt.max(200.0);
    let margin = spec.page_setup.margin_pt.clamp(16.0, 64.0);

    let mut pages = Vec::with_capacity(total_pages);
    for page_idx in 0..total_pages {
        let mut canvas = PdfCanvas::new(w, h, spec.background);
        let mut top_y = margin;

        let page_title = if total_pages > 1 {
            format!("{} (Page {}/{})", spec.title, page_idx + 1, total_pages)
        } else {
            spec.title.clone()
        };
        canvas.draw_text(
            margin,
            top_y + 11.0,
            &page_title,
            12.5,
            true,
            false,
            INK_PRIMARY,
        );
        top_y += 16.0;
        if let Some(sub) = spec
            .subtitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let sub_clean = truncate_to_width(&normalize_single_line(sub), w - 2.0 * margin, 8.2);
            canvas.draw_text(
                margin,
                top_y + 7.5,
                &sub_clean,
                8.2,
                false,
                false,
                INK_MUTED,
            );
            top_y += 13.0;
        }

        // Compact condition legend bar
        if spec.show_legend && !spec.layers.is_empty() {
            let mut lx = margin;
            let mut ly = top_y + 8.0;
            for layer in &spec.layers {
                let lbl = truncate_to_width(&layer.title, 150.0, 7.6);
                let item_w = 16.0 + text_advance_pt(&lbl, 7.6) + 12.0;
                if lx + item_w > w - margin && lx > margin {
                    lx = margin;
                    ly += 12.0;
                }
                canvas.fill_rect(lx, ly - 6.0, 9.0, 6.0, layer.pos_color);
                canvas.draw_text(lx + 12.0, ly, &lbl, 7.6, false, false, INK_PRIMARY);
                lx += item_w;
            }
            top_y = ly + 10.0;
        } else {
            top_y += 6.0;
        }

        if spec.panels.is_empty() {
            canvas.draw_text(
                margin,
                top_y + 24.0,
                "No zoom strip panels supplied.",
                9.5,
                false,
                true,
                INK_MUTED,
            );
            pages.push(canvas.finish());
            continue;
        }

        let start = page_idx * per_page;
        let end = (start + per_page).min(spec.panels.len());
        let slice = &spec.panels[start..end];

        let gap_x = 12.0;
        let gap_y = 12.0;
        let avail_w = (w - 2.0 * margin - gap_x * ((cols - 1) as f64)).max(80.0);
        let avail_h = (h - margin - top_y - 16.0 - gap_y * ((rows - 1) as f64)).max(80.0);
        let card_w = avail_w / (cols as f64);
        let card_h = avail_h / (rows as f64);

        for (local_i, panel) in slice.iter().enumerate() {
            let r_idx = local_i / cols;
            let c_idx = local_i % cols;
            let cx0 = margin + (c_idx as f64) * (card_w + gap_x);
            let cy0 = top_y + (r_idx as f64) * (card_h + gap_y);

            canvas.fill_and_stroke_rect(
                cx0,
                cy0,
                card_w,
                card_h,
                0.65,
                RgbaColor::WHITE,
                RgbaColor::rgb(0xCB, 0xD5, 0xE1),
            );

            // Panel header
            let p_title = truncate_to_width(&panel.title, card_w - 58.0, 8.6);
            canvas.draw_text(
                cx0 + 6.0,
                cy0 + 11.0,
                &p_title,
                8.6,
                true,
                false,
                INK_PRIMARY,
            );
            if panel.low_snr {
                canvas.draw_text_right(
                    cx0 + card_w - 6.0,
                    cy0 + 11.0,
                    "low SNR",
                    7.0,
                    true,
                    false,
                    RgbaColor::rgb(0xB4, 0x53, 0x09),
                );
            } else if let Some(sub) = panel.subtitle.as_deref().filter(|s| !s.trim().is_empty()) {
                let s_fit = truncate_to_width(sub.trim(), 60.0, 7.0);
                canvas.draw_text_right(
                    cx0 + card_w - 6.0,
                    cy0 + 11.0,
                    &s_fit,
                    7.0,
                    false,
                    false,
                    INK_MUTED,
                );
            }

            // Inner contour sub-plot
            let sub_x0 = cx0 + 28.0;
            let sub_x1 = (cx0 + card_w - 8.0).max(sub_x0 + 20.0);
            let sub_y0 = cy0 + 16.0;
            let sub_y1 = (cy0 + card_h - 24.0).max(sub_y0 + 20.0);
            let rect = PlotRect2D {
                x0: sub_x0,
                y0: sub_y0,
                w: sub_x1 - sub_x0,
                h: sub_y1 - sub_y0,
                view: panel.view,
            };
            canvas.fill_rect(rect.x0, rect.y0, rect.w, rect.h, PLOT_BG);

            let contour_inputs: Vec<ContourLayerDraw<'_>> = spec
                .layers
                .iter()
                .map(|l| ContourLayerDraw {
                    spec: l.spectrum,
                    levels: ContourLevelSet::geometric(
                        l.base_level,
                        l.level_factor,
                        l.num_levels,
                        l.show_negative,
                    ),
                    pos_color: l.pos_color,
                    neg_color: l.neg_color,
                    nudge: l.ppm_nudge,
                    line_width_pt: l.line_width_pt,
                })
                .collect();
            draw_clipped_contour_layers(&mut canvas, rect, &contour_inputs);

            // Apo crosshair + optional bound peak marker (clipped)
            canvas.push_clip_rect(rect.x0, rect.y0, rect.w, rect.h);
            let ax = rect.map_x(panel.apo_h_ppm);
            let ay = rect.map_y(panel.apo_n_ppm);
            let apo_col = RgbaColor::rgb(0x47, 0x55, 0x69);
            canvas.draw_line([rect.x0, ay], [sub_x1, ay], 0.55, apo_col, Some([2.4, 2.0]));
            canvas.draw_line([ax, rect.y0], [ax, sub_y1], 0.55, apo_col, Some([2.4, 2.0]));
            canvas.draw_circle(
                [ax, ay],
                2.1,
                Some(RgbaColor::WHITE),
                Some((0.8, RgbaColor::rgb(0x0F, 0x17, 0x2A))),
            );

            if let Some([bh, bn]) = panel.bound_peak_ppm {
                let bx = rect.map_x(bh);
                let by = rect.map_y(bn);
                canvas.draw_line(
                    [ax, ay],
                    [bx, by],
                    0.70,
                    RgbaColor::rgb(0xDC, 0x26, 0x26),
                    Some([1.8, 1.5]),
                );
                canvas.draw_diamond(
                    [bx, by],
                    2.8,
                    Some(RgbaColor::rgb(0xDC, 0x26, 0x26)),
                    Some((0.55, RgbaColor::WHITE)),
                );
            }
            canvas.pop_state();

            canvas.stroke_rect(rect.x0, rect.y0, rect.w, rect.h, 0.75, BORDER_INK, None);

            // Compact range ticks at edges of sub-plot
            let x_l_lbl = format!("{:.2}", panel.view.x_left_ppm);
            let x_r_lbl = format!("{:.2}", panel.view.x_right_ppm);
            canvas.draw_text(
                rect.x0,
                sub_y1 + 8.5,
                &x_l_lbl,
                6.4,
                false,
                false,
                INK_MUTED,
            );
            canvas.draw_text_right(sub_x1, sub_y1 + 8.5, &x_r_lbl, 6.4, false, false, INK_MUTED);

            let y_t_lbl = format!("{:.1}", panel.view.y_top_ppm);
            let y_b_lbl = format!("{:.1}", panel.view.y_bottom_ppm);
            canvas.draw_text_right(
                rect.x0 - 2.5,
                rect.y0 + 6.5,
                &y_t_lbl,
                6.2,
                false,
                false,
                INK_MUTED,
            );
            canvas.draw_text_right(
                rect.x0 - 2.5,
                sub_y1,
                &y_b_lbl,
                6.2,
                false,
                false,
                INK_MUTED,
            );

            // Footer metrics: retention % and CSP
            let mut parts: Vec<String> = Vec::with_capacity(2);
            if let Some(ret) = panel.retention_pct {
                if ret.is_finite() {
                    parts.push(format!("Ret {ret:.1}%"));
                }
            }
            if let Some(csp) = panel.csp_ppm {
                if csp.is_finite() {
                    parts.push(format!("CSP {csp:.3} ppm"));
                }
            }
            if !parts.is_empty() {
                let metrics = truncate_to_width(&parts.join(" · "), card_w - 12.0, 7.2);
                canvas.draw_text_centered(
                    cx0 + 0.5 * card_w,
                    cy0 + card_h - 5.5,
                    &metrics,
                    7.2,
                    true,
                    false,
                    INK_PRIMARY,
                );
            }
        }

        // Bottom shared axis caption
        let foot = format!(
            "{} (horizontal) · {} (vertical) · Circle: Apo · Diamond: Bound",
            spec.x_label, spec.y_label
        );
        canvas.draw_text_centered(
            0.5 * w,
            h - margin + 2.0,
            &foot,
            7.5,
            false,
            false,
            INK_MUTED,
        );

        pages.push(canvas.finish());
    }

    pages
}

// ============================================================================
// 8. Per-Residue CSP/Attenuation + Kd Isotherm Summary PDF (`render_csp_kd_summary_pdf`)
// ============================================================================

/// Render a publication-quality vector summary figure (`%PDF-1.4`) combining per-residue
/// CSP/attenuation bar charts (continuous linear `#e2e8f0 -> #b91c1c` ramp + colorbar) and
/// `1:1` tight-binding $K_d$ scatter + curve plots (auto-paginating overflow $K_d$ plots onto
/// follow-up pages).
pub fn render_csp_kd_summary_pdf(spec: &SummaryFigurePdfSpec) -> Vec<u8> {
    let pages = render_csp_kd_summary_pages(spec);
    assemble_multi_page_pdf(&pages)
}

fn render_csp_kd_summary_pages(spec: &SummaryFigurePdfSpec) -> Vec<PdfPageContent> {
    let w = spec.page_setup.width_pt.max(240.0);
    let h = spec.page_setup.height_pt.max(220.0);
    let margin = spec.page_setup.margin_pt.clamp(18.0, 64.0);
    let max_kd_per_page = spec.max_kd_panels_per_page.max(1);

    // First page hosts Panel A (if residues present) + up to `max_kd_per_page` Panel B plots.
    let n_first_kd = spec.kd_plots.len().min(max_kd_per_page);
    let rem_kd = spec.kd_plots.len().saturating_sub(n_first_kd);
    let extra_pages = if rem_kd == 0 {
        0
    } else {
        rem_kd.div_ceil(max_kd_per_page)
    };
    let total_pages = 1 + extra_pages;

    let mut pages = Vec::with_capacity(total_pages);

    // --- Page 1 ---
    {
        let mut canvas = PdfCanvas::new(w, h, spec.background);
        let mut top_y = margin;

        let title_str = if total_pages > 1 {
            format!("{} (Page 1/{})", spec.title, total_pages)
        } else {
            spec.title.clone()
        };
        canvas.draw_text(
            margin,
            top_y + 11.0,
            &title_str,
            13.0,
            true,
            false,
            INK_PRIMARY,
        );
        if let Some(kd_sum) = spec
            .kd_global_summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            canvas.draw_text_right(
                w - margin,
                top_y + 10.5,
                kd_sum,
                8.8,
                true,
                false,
                RgbaColor::rgb(0x05, 0x96, 0x69),
            );
        }
        top_y += 17.0;
        if let Some(sub) = spec
            .subtitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let sub_clean = truncate_to_width(&normalize_single_line(sub), w - 2.0 * margin, 8.4);
            canvas.draw_text(
                margin,
                top_y + 7.5,
                &sub_clean,
                8.4,
                false,
                false,
                INK_MUTED,
            );
            top_y += 13.0;
        }
        top_y += 6.0;

        let content_h = (h - margin - top_y).max(120.0);
        let has_res = !spec.residues.is_empty();
        let has_kd = n_first_kd > 0;

        if !has_res && !has_kd {
            canvas.draw_text(
                margin,
                top_y + 24.0,
                "No residue CSP or Kd isotherm data supplied.",
                9.5,
                false,
                true,
                INK_MUTED,
            );
            pages.push(canvas.finish());
            return pages;
        }

        if has_res {
            let panel_a_h = if has_kd { content_h * 0.46 } else { content_h };
            draw_residue_csp_panel(
                &mut canvas,
                spec,
                margin,
                top_y,
                w - 2.0 * margin,
                panel_a_h,
            );
            if has_kd {
                let panel_b_y = top_y + panel_a_h + 12.0;
                let panel_b_h = (h - margin - panel_b_y).max(80.0);
                draw_kd_grid_panel(
                    &mut canvas,
                    "B. 1:1 Tight-Binding Isotherms",
                    &spec.kd_plots[..n_first_kd],
                    margin,
                    panel_b_y,
                    w - 2.0 * margin,
                    panel_b_h,
                );
            }
        } else if has_kd {
            draw_kd_grid_panel(
                &mut canvas,
                "1:1 Tight-Binding Isotherms",
                &spec.kd_plots[..n_first_kd],
                margin,
                top_y,
                w - 2.0 * margin,
                content_h,
            );
        }

        pages.push(canvas.finish());
    }

    // --- Follow-up pages for remaining Kd plots ---
    for extra_i in 0..extra_pages {
        let start = n_first_kd + extra_i * max_kd_per_page;
        let end = (start + max_kd_per_page).min(spec.kd_plots.len());
        let mut canvas = PdfCanvas::new(w, h, spec.background);
        let mut top_y = margin;
        let hdr = format!(
            "{} — Binding Isotherms (Page {}/{})",
            spec.title,
            extra_i + 2,
            total_pages
        );
        canvas.draw_text(margin, top_y + 11.0, &hdr, 12.5, true, false, INK_PRIMARY);
        top_y += 22.0;
        let avail_h = (h - margin - top_y).max(100.0);
        draw_kd_grid_panel(
            &mut canvas,
            "1:1 Tight-Binding Isotherms (cont.)",
            &spec.kd_plots[start..end],
            margin,
            top_y,
            w - 2.0 * margin,
            avail_h,
        );
        pages.push(canvas.finish());
    }

    pages
}

fn draw_residue_csp_panel(
    canvas: &mut PdfCanvas,
    spec: &SummaryFigurePdfSpec,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    // Card frame
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );

    let has_ret = spec.show_retention_panel
        && spec
            .residues
            .iter()
            .any(|r| r.retention_pct.is_some_and(f64::is_finite));
    let sec_title = if has_ret {
        "A. Per-Residue CSP & Intensity Retention Profile"
    } else {
        "A. Per-Residue Chemical Shift Perturbation (CSP)"
    };
    canvas.draw_text(x + 10.0, y + 14.0, sec_title, 9.5, true, false, INK_PRIMARY);

    let mut sorted: Vec<&ResidueBarDatum> = spec.residues.iter().collect();
    sorted.sort_by_key(|r| r.seq_id);

    let max_bar_csp = sorted
        .iter()
        .map(|r| {
            if r.csp_ppm.is_finite() {
                r.csp_ppm.max(0.0)
            } else {
                0.0
            }
        })
        .fold(0.0_f64, f64::max);
    let max_thr = spec
        .thresholds
        .iter()
        .map(|t| {
            if t.value.is_finite() {
                t.value.max(0.0)
            } else {
                0.0
            }
        })
        .fold(0.0_f64, f64::max);

    let csp_cap = if spec.csp_cap_ppm.is_finite() && spec.csp_cap_ppm > 1e-6 {
        spec.csp_cap_ppm
    } else if max_bar_csp > 1e-6 {
        max_bar_csp
    } else {
        0.25
    };
    let y_max = (max_bar_csp * 1.15)
        .max(max_thr * 1.12)
        .max(csp_cap * 1.02)
        .max(0.05);

    // Horizontal colorbar legend in top-right of Panel A
    let cb_w = 132.0_f64.min(w * 0.25);
    let cb_h = 8.0;
    let cb_x = x + w - cb_w - 14.0;
    let cb_y = y + 8.0;
    let cb_lbl_w = text_advance_pt("Scale:", 7.2);
    canvas.draw_text(
        cb_x - cb_lbl_w - 5.0,
        cb_y + 7.0,
        "Scale:",
        7.2,
        true,
        false,
        INK_MUTED,
    );
    let n_strips = 64usize;
    let strip_w = cb_w / (n_strips as f64);
    for i in 0..n_strips {
        let t = (i as f64 + 0.5) / (n_strips as f64);
        let col = sample_csp_linear_gray_yl_or_rd(t);
        canvas.fill_rect(cb_x + (i as f64) * strip_w, cb_y, strip_w + 0.25, cb_h, col);
    }
    canvas.stroke_rect(cb_x, cb_y, cb_w, cb_h, 0.55, BORDER_INK, None);
    canvas.draw_text(
        cb_x,
        cb_y + cb_h + 7.5,
        "0.00",
        6.5,
        false,
        false,
        INK_MUTED,
    );
    canvas.draw_text_centered(
        cb_x + 0.5 * cb_w,
        cb_y + cb_h + 7.5,
        &format!("{:.2}", 0.5 * csp_cap),
        6.5,
        false,
        false,
        INK_MUTED,
    );
    canvas.draw_text_right(
        cb_x + cb_w,
        cb_y + cb_h + 7.5,
        &format!("{csp_cap:.2} ppm"),
        6.5,
        false,
        false,
        INK_MUTED,
    );

    // Plot area inside Panel A
    let px0 = x + 46.0;
    let px1 = (x + w - 14.0).max(px0 + 60.0);
    let top_plot_y = y + 28.0;
    let bot_plot_y = (y + h - 26.0).max(top_plot_y + 40.0);
    let total_plot_h = bot_plot_y - top_plot_y;

    let (csp_y0, csp_y1, ret_opt) = if has_ret {
        let csp_h = (total_plot_h - 14.0) * 0.62;
        let ret_y0 = top_plot_y + csp_h + 14.0;
        (top_plot_y, top_plot_y + csp_h, Some((ret_y0, bot_plot_y)))
    } else {
        (top_plot_y, bot_plot_y, None)
    };

    let pw = px1 - px0;
    let csp_h = (csp_y1 - csp_y0).max(20.0);
    canvas.fill_rect(px0, csp_y0, pw, csp_h, PLOT_BG);

    let (y_ticks, y_dec) = nice_ticks(0.0, y_max, 4);
    let map_csp_y = |v: f64| -> f64 { csp_y1 - (v.clamp(0.0, y_max) / y_max) * csp_h };
    for &yt in &y_ticks {
        let yy = map_csp_y(yt);
        canvas.draw_line([px0, yy], [px1, yy], 0.45, GRID_LINE, None);
        canvas.draw_text_right(
            px0 - 4.0,
            yy + 2.5,
            &format_tick(yt, y_dec),
            7.2,
            false,
            false,
            INK_MUTED,
        );
    }

    // Bars
    let n = sorted.len().max(1);
    let slot_w = pw / (n as f64);
    let bar_w = (slot_w * 0.76).clamp(1.2, 18.0);
    let bar_pad = 0.5 * (slot_w - bar_w);

    for (i, r) in sorted.iter().enumerate() {
        let val = if r.csp_ppm.is_finite() {
            r.csp_ppm.max(0.0)
        } else {
            0.0
        };
        let bx = px0 + (i as f64) * slot_w + bar_pad;
        let by = map_csp_y(val);
        let bh = (csp_y1 - by).max(0.4);
        if r.low_snr {
            canvas.fill_rect(bx, by, bar_w, bh, RgbaColor::rgb(0xCB, 0xD5, 0xE1));
            canvas.stroke_rect(bx, by, bar_w, bh, 0.4, INK_SUBTLE, Some([1.5, 1.2]));
        } else {
            let t = (val / csp_cap).clamp(0.0, 1.0);
            let fill = sample_csp_linear_gray_yl_or_rd(t);
            canvas.fill_rect(bx, by, bar_w, bh, fill);
            if bar_w >= 3.0 {
                canvas.stroke_rect(
                    bx,
                    by,
                    bar_w,
                    bh,
                    0.35,
                    RgbaColor::rgb(0x64, 0x74, 0x8B),
                    None,
                );
            }
        }
        if r.highlighted && !r.label.is_empty() {
            let cx_bar = bx + 0.5 * bar_w;
            let ty = (by - 3.0).max(csp_y0 + 7.0);
            canvas.draw_text_centered(cx_bar, ty, &r.label, 6.6, true, false, INK_PRIMARY);
        }
    }

    // Threshold horizontal lines
    for thr in &spec.thresholds {
        if !thr.value.is_finite() || thr.value < 0.0 || thr.value > y_max {
            continue;
        }
        let ty = map_csp_y(thr.value);
        let dash = if thr.dashed { Some([3.2, 2.0]) } else { None };
        canvas.draw_line([px0, ty], [px1, ty], 0.85, thr.color, dash);
        if !thr.label.trim().is_empty() {
            canvas.draw_text_right(
                px1 - 4.0,
                (ty - 2.5).max(csp_y0 + 7.0),
                thr.label.trim(),
                6.8,
                true,
                false,
                thr.color,
            );
        }
    }

    canvas.stroke_rect(px0, csp_y0, pw, csp_h, 0.75, BORDER_INK, None);
    canvas.draw_text_rotated_90_ccw(
        x + 12.0,
        csp_y0 + 0.5 * csp_h,
        &spec.bar_y_label,
        7.8,
        true,
        INK_PRIMARY,
    );

    // Optional retention % companion bar track
    let x_tick_baseline = if let Some((ry0, ry1)) = ret_opt {
        let rh = (ry1 - ry0).max(16.0);
        canvas.fill_rect(px0, ry0, pw, rh, PLOT_BG);
        let ret_max = 115.0_f64;
        let map_ret_y = |pct: f64| -> f64 { ry1 - (pct.clamp(0.0, ret_max) / ret_max) * rh };
        for pct_tk in [0.0, 50.0, 100.0] {
            let yy = map_ret_y(pct_tk);
            let dash = if pct_tk > 1.0 { Some([2.5, 2.0]) } else { None };
            canvas.draw_line([px0, yy], [px1, yy], 0.45, GRID_LINE, dash);
            canvas.draw_text_right(
                px0 - 4.0,
                yy + 2.3,
                &format!("{pct_tk:.0}%"),
                6.6,
                false,
                false,
                INK_MUTED,
            );
        }
        for (i, r) in sorted.iter().enumerate() {
            let Some(ret) = r.retention_pct.filter(|v| v.is_finite()) else {
                continue;
            };
            let bx = px0 + (i as f64) * slot_w + bar_pad;
            let by = map_ret_y(ret.max(0.0));
            let bh = (ry1 - by).max(0.4);
            let col = if r.low_snr {
                RgbaColor::rgb(0xCB, 0xD5, 0xE1)
            } else if ret < 60.0 {
                RgbaColor::rgb(0xEA, 0x58, 0x0C)
            } else {
                RgbaColor::rgb(0x02, 0x84, 0xC7)
            };
            canvas.fill_rect(bx, by, bar_w, bh, col);
        }
        canvas.stroke_rect(px0, ry0, pw, rh, 0.75, BORDER_INK, None);
        canvas.draw_text_rotated_90_ccw(
            x + 12.0,
            ry0 + 0.5 * rh,
            "Ret (%)",
            7.4,
            true,
            INK_PRIMARY,
        );
        ry1 + 9.5
    } else {
        csp_y1 + 9.5
    };

    // Thinned residue number X ticks
    let max_ticks = ((pw / 28.0).floor() as usize).clamp(4, 24);
    let stride = n.div_ceil(max_ticks).max(1);
    for (i, r) in sorted.iter().enumerate() {
        if i % stride != 0 && i + 1 != n {
            continue;
        }
        let cx_bar = px0 + (i as f64 + 0.5) * slot_w;
        canvas.draw_line(
            [cx_bar, x_tick_baseline - 9.5],
            [cx_bar, x_tick_baseline - 6.8],
            0.6,
            BORDER_INK,
            None,
        );
        canvas.draw_text_centered(
            cx_bar,
            x_tick_baseline,
            &format!("{}", r.seq_id),
            6.8,
            false,
            false,
            INK_MUTED,
        );
    }
    canvas.draw_text_centered(
        px0 + 0.5 * pw,
        y + h - 4.0,
        "Residue Sequence Index",
        7.6,
        true,
        false,
        INK_PRIMARY,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_kd_grid_panel(
    canvas: &mut PdfCanvas,
    section_title: &str,
    plots: &[IsothermCurveSeries],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );
    canvas.draw_text(
        x + 10.0,
        y + 14.0,
        section_title,
        9.5,
        true,
        false,
        INK_PRIMARY,
    );

    if plots.is_empty() {
        return;
    }

    let n = plots.len();
    let cols = match n {
        1 => 1,
        2 | 4 => 2,
        _ => 3,
    };
    let rows = n.div_ceil(cols);

    let pad_x = 10.0;
    let top_pad = 22.0;
    let bot_pad = 8.0;
    let gap_x = 10.0;
    let gap_y = 8.0;
    let cell_w = ((w - 2.0 * pad_x - gap_x * ((cols - 1) as f64)) / (cols as f64)).max(60.0);
    let cell_h = ((h - top_pad - bot_pad - gap_y * ((rows - 1) as f64)) / (rows as f64)).max(55.0);

    for (idx, series) in plots.iter().enumerate() {
        let r_i = idx / cols;
        let c_i = idx % cols;
        let cx0 = x + pad_x + (c_i as f64) * (cell_w + gap_x);
        let cy0 = y + top_pad + (r_i as f64) * (cell_h + gap_y);
        draw_single_kd_panel(canvas, series, cx0, cy0, cell_w, cell_h);
    }
}

fn draw_single_kd_panel(
    canvas: &mut PdfCanvas,
    series: &IsothermCurveSeries,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(x, y, w, h, 0.5, PLOT_BG, RgbaColor::rgb(0xE2, 0xE8, 0xF0));

    let px0 = x + 36.0;
    let px1 = (x + w - 10.0).max(px0 + 28.0);
    let py0 = y + 24.0;
    let py1 = (y + h - 22.0).max(py0 + 24.0);
    let pw = px1 - px0;
    let ph = py1 - py0;

    // Header + Kd / R^2 legend line
    let kd_text = match series.kd_err_um {
        Some(err) if err.is_finite() && err > 0.0 => {
            format!(
                "Kd = {:.2} ± {:.2} µM · R² = {:.3}",
                series.kd_um, err, series.r_squared
            )
        }
        _ => format!("Kd = {:.2} µM · R² = {:.3}", series.kd_um, series.r_squared),
    };
    let lbl_fit = truncate_to_width(&series.label, w * 0.45, 7.8);
    canvas.draw_text(x + 8.0, y + 10.5, &lbl_fit, 7.8, true, false, series.color);
    canvas.draw_text_right(
        x + w - 8.0,
        y + 10.5,
        &kd_text,
        7.2,
        true,
        false,
        INK_PRIMARY,
    );

    let x_max_pts = series
        .points
        .iter()
        .chain(series.fitted_curve.iter())
        .map(|p| if p[0].is_finite() { p[0].max(0.0) } else { 0.0 })
        .fold(0.0_f64, f64::max);
    let x_max = x_max_pts
        .max(series.protein_conc_um * 3.0)
        .max(series.kd_um * 3.0)
        .max(1.0)
        * 1.05;

    let mut curve_pts: Vec<[f64; 2]> = if !series.fitted_curve.is_empty() {
        series.fitted_curve.clone()
    } else if series.kd_um.is_finite() && series.kd_um > 0.0 {
        let steps = 64usize;
        (0..=steps)
            .map(|s| {
                let l = x_max * (s as f64) / (steps as f64);
                let val = series.amplitude
                    * quadratic_bound_fraction(series.protein_conc_um, l, series.kd_um);
                [l, val]
            })
            .collect()
    } else {
        Vec::new()
    };
    curve_pts.retain(|p| p[0].is_finite() && p[1].is_finite());

    let y_max_pts = series
        .points
        .iter()
        .chain(curve_pts.iter())
        .map(|p| if p[1].is_finite() { p[1].max(0.0) } else { 0.0 })
        .fold(0.0_f64, f64::max);
    let y_max = y_max_pts
        .max(if series.amplitude.is_finite() {
            series.amplitude.max(0.0)
        } else {
            0.0
        })
        .max(0.05)
        * 1.12;

    canvas.fill_rect(px0, py0, pw, ph, RgbaColor::WHITE);

    let map_x = |lx: f64| -> f64 { px0 + (lx.clamp(0.0, x_max) / x_max) * pw };
    let map_y = |vy: f64| -> f64 { py1 - (vy.clamp(0.0, y_max) / y_max) * ph };

    let (x_ticks, x_dec) = nice_ticks(0.0, x_max, 4);
    let (y_ticks, y_dec) = nice_ticks(0.0, y_max, 4);
    for &xt in &x_ticks {
        let xx = map_x(xt);
        canvas.draw_line([xx, py0], [xx, py1], 0.4, GRID_LINE, None);
        canvas.draw_text_centered(
            xx,
            py1 + 8.5,
            &format_tick(xt, x_dec),
            6.5,
            false,
            false,
            INK_MUTED,
        );
    }
    for &yt in &y_ticks {
        let yy = map_y(yt);
        canvas.draw_line([px0, yy], [px1, yy], 0.4, GRID_LINE, None);
        canvas.draw_text_right(
            px0 - 3.5,
            yy + 2.2,
            &format_tick(yt, y_dec),
            6.5,
            false,
            false,
            INK_MUTED,
        );
    }

    canvas.push_clip_rect(px0, py0, pw, ph);
    if series.amplitude.is_finite() && series.amplitude > 0.0 && series.amplitude <= y_max {
        let sy = map_y(series.amplitude);
        canvas.draw_line([px0, sy], [px1, sy], 0.55, INK_SUBTLE, Some([2.4, 2.0]));
    }
    if curve_pts.len() >= 2 {
        let mapped: Vec<[f64; 2]> = curve_pts
            .iter()
            .map(|p| [map_x(p[0]), map_y(p[1])])
            .collect();
        canvas.draw_polyline(&mapped, false, 1.35, series.color, None);
    }
    for &[lx, vy] in &series.points {
        if !lx.is_finite() || !vy.is_finite() {
            continue;
        }
        canvas.draw_circle(
            [map_x(lx), map_y(vy)],
            2.3,
            Some(series.color),
            Some((0.5, RgbaColor::WHITE)),
        );
    }
    canvas.pop_state();

    canvas.stroke_rect(px0, py0, pw, ph, 0.7, BORDER_INK, None);

    let x_lbl = series.x_axis_label.as_deref().unwrap_or("[Ligand] (µM)");
    let y_lbl = series.y_axis_label.as_deref().unwrap_or("CSP (ppm)");
    canvas.draw_text_centered(
        px0 + 0.5 * pw,
        y + h - 4.0,
        x_lbl,
        6.8,
        true,
        false,
        INK_MUTED,
    );
    canvas.draw_text_rotated_90_ccw(x + 10.5, py0 + 0.5 * ph, y_lbl, 6.8, true, INK_MUTED);
}

// ============================================================================
// 8b. Assignment Dossier Vector PDF Exporter (`render_assignment_dossier_pdf`)
// ============================================================================

/// Configuration options for [`render_assignment_dossier_pdf_with_options`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssignmentDossierPdfOptions {
    pub page_setup: PageSetup,
    pub background: RgbaColor,
    pub show_atom_numbers: bool,
    pub max_multiplet_insets: usize,
}

impl Default for AssignmentDossierPdfOptions {
    fn default() -> Self {
        Self {
            page_setup: LANDSCAPE_LETTER,
            background: RgbaColor::WHITE,
            show_atom_numbers: true,
            max_multiplet_insets: 12,
        }
    }
}

/// Render a multi-section publication vector `%PDF-1.4` assignment dossier from
/// [`AssignmentDossierInput`] using default landscape US-Letter layout.
pub fn render_assignment_dossier_pdf(input: &AssignmentDossierInput) -> Vec<u8> {
    render_assignment_dossier_pdf_with_options(input, &AssignmentDossierPdfOptions::default())
}

/// Render a multi-section publication vector `%PDF-1.4` assignment dossier with custom page setup
/// and layout options.
pub fn render_assignment_dossier_pdf_with_options(
    input: &AssignmentDossierInput,
    options: &AssignmentDossierPdfOptions,
) -> Vec<u8> {
    let ctx = resolve_dossier_context(input);
    let pages = render_assignment_dossier_pages(input, &ctx, options);
    assemble_multi_page_pdf(&pages)
}

fn render_assignment_dossier_pages(
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
    options: &AssignmentDossierPdfOptions,
) -> Vec<PdfPageContent> {
    let w = options.page_setup.width_pt.max(320.0);
    let h = options.page_setup.height_pt.max(240.0);
    let margin = options.page_setup.margin_pt.clamp(18.0, 64.0);
    let content_w = w - 2.0 * margin;

    let mut pages = Vec::with_capacity(4);

    // --- Page 1: Title, Referencing Metadata, Vector Structure & Primary 1D Spectrum/Residual ---
    {
        let mut canvas = PdfCanvas::new(w, h, options.background);
        let mut top_y = draw_dossier_page1_header(&mut canvas, input, ctx, margin, content_w);

        let body_h = (h - margin - top_y - 12.0).max(160.0);
        let gap = 12.0;
        let struct_w = (content_w * 0.36).max(160.0);
        let spec_w = (content_w - struct_w - gap).max(200.0);

        draw_dossier_structure_card(
            &mut canvas,
            input,
            ctx,
            margin,
            top_y,
            struct_w,
            body_h,
            options.show_atom_numbers,
        );
        draw_dossier_spectrum1d_card(
            &mut canvas,
            input,
            ctx.spectra_1d.first(),
            &ctx.multiplets,
            margin + struct_w + gap,
            top_y,
            spec_w,
            body_h,
        );

        top_y += body_h + 10.0;
        let _ = top_y;
        canvas.draw_text(
            margin,
            h - margin + 10.0,
            &format!(
                "FERRIC v{} · Assignment Dossier ({}) · Page 1",
                crate::VERSION,
                input.schema_version
            ),
            7.0,
            false,
            false,
            INK_MUTED,
        );
        pages.push(canvas.finish());
    }

    // --- Optional extra 1D spectra pages (e.g. 13C) ---
    for extra_spec in ctx.spectra_1d.iter().skip(1) {
        let mut canvas = PdfCanvas::new(w, h, options.background);
        canvas.draw_text(
            margin,
            margin + 11.0,
            &format!(
                "{} — Additional 1D Spectrum ({})",
                input.title, extra_spec.label
            ),
            12.0,
            true,
            false,
            INK_PRIMARY,
        );
        let plot_y = margin + 22.0;
        let plot_h = (h - margin - plot_y - 14.0).max(180.0);
        draw_dossier_spectrum1d_card(
            &mut canvas,
            input,
            Some(extra_spec),
            &ctx.multiplets,
            margin,
            plot_y,
            content_w,
            plot_h,
        );
        pages.push(canvas.finish());
    }

    // --- Page 2 (when 2D correlations or zoomed multiplet fit insets exist) ---
    let all_reconciled = reconcile_multiplet_coupling_signs(&ctx.multiplets);
    let all_with_grids: Vec<(&ResolvedMultiplet, &[Option<ReconciledSignInfo>])> = ctx
        .multiplets
        .iter()
        .enumerate()
        .filter(|(_, m)| {
            !m.data.ppm_grid.is_empty() && m.data.ppm_grid.len() == m.data.fit.fitted_trace.len()
        })
        .map(|(idx, m)| (m, all_reconciled.get(idx).map(Vec::as_slice).unwrap_or(&[])))
        .collect();
    let inset_mults: Vec<(&ResolvedMultiplet, &[Option<ReconciledSignInfo>])> = all_with_grids
        .iter()
        .copied()
        .take(options.max_multiplet_insets)
        .collect();
    let extra_unshown = all_with_grids.len().saturating_sub(inset_mults.len());
    if !ctx.obs_2d.is_empty() || !inset_mults.is_empty() {
        let mut canvas = PdfCanvas::new(w, h, options.background);
        let mut top_y = margin;
        canvas.draw_text(
            margin,
            top_y + 11.0,
            &format!(
                "{} — 2D Correlations & Zoomed QM Multiplet Fits",
                input.title
            ),
            12.0,
            true,
            false,
            INK_PRIMARY,
        );
        top_y += 20.0;
        let avail_h = (h - margin - top_y - 10.0).max(160.0);

        let mut remaining_insets: &[(&ResolvedMultiplet, &[Option<ReconciledSignInfo>])] = &[];
        match (!ctx.obs_2d.is_empty(), !inset_mults.is_empty()) {
            (true, true) => {
                let top_h = avail_h * 0.48;
                draw_dossier_corr2d_section(
                    &mut canvas,
                    &ctx.obs_2d,
                    margin,
                    top_y,
                    content_w,
                    top_h,
                );
                let bot_y = top_y + top_h + 10.0;
                let bot_h = (avail_h - top_h - 10.0).max(80.0);
                let page2_cap = 9usize.min(inset_mults.len());
                let (page2_slice, rest) = inset_mults.split_at(page2_cap);
                remaining_insets = rest;
                let tail_extra = if remaining_insets.is_empty() {
                    extra_unshown
                } else {
                    0
                };
                draw_dossier_multiplet_insets_grid(
                    &mut canvas,
                    page2_slice,
                    tail_extra,
                    margin,
                    bot_y,
                    content_w,
                    bot_h,
                );
            }
            (true, false) => {
                draw_dossier_corr2d_section(
                    &mut canvas,
                    &ctx.obs_2d,
                    margin,
                    top_y,
                    content_w,
                    avail_h,
                );
            }
            (false, true) => {
                let page2_cap = 12usize.min(inset_mults.len());
                let (page2_slice, rest) = inset_mults.split_at(page2_cap);
                remaining_insets = rest;
                let tail_extra = if remaining_insets.is_empty() {
                    extra_unshown
                } else {
                    0
                };
                draw_dossier_multiplet_insets_grid(
                    &mut canvas,
                    page2_slice,
                    tail_extra,
                    margin,
                    top_y,
                    content_w,
                    avail_h,
                );
            }
            (false, false) => {}
        }
        pages.push(canvas.finish());

        while !remaining_insets.is_empty() {
            let chunk_len = 12usize.min(remaining_insets.len());
            let (chunk, rest) = remaining_insets.split_at(chunk_len);
            remaining_insets = rest;
            let tail_extra = if remaining_insets.is_empty() {
                extra_unshown
            } else {
                0
            };
            let mut cont_canvas = PdfCanvas::new(w, h, options.background);
            let cont_top = margin;
            cont_canvas.draw_text(
                margin,
                cont_top + 11.0,
                &format!("{} — Zoomed QM Multiplet Fits (Continued)", input.title),
                12.0,
                true,
                false,
                INK_PRIMARY,
            );
            let grid_y = cont_top + 20.0;
            let grid_h = (h - margin - grid_y - 10.0).max(160.0);
            draw_dossier_multiplet_insets_grid(
                &mut cont_canvas,
                chunk,
                tail_extra,
                margin,
                grid_y,
                content_w,
                grid_h,
            );
            pages.push(cont_canvas.finish());
        }
    }

    // --- Paginated Vector Tables & Audit Warnings (Signed-J, Evidence Links, Swap Sets, Referencing, Residuals) ---
    let mut tb = DossierTableFlow::new(w, h, margin, options.background, &input.title);
    draw_dossier_tables_and_warnings(&mut tb, input, ctx);
    pages.extend(tb.finish());

    pages
}

fn draw_dossier_page1_header(
    canvas: &mut PdfCanvas,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
    margin: f64,
    content_w: f64,
) -> f64 {
    let mut y = margin;
    let title_fit = truncate_to_width(&input.title, content_w - 220.0, 13.5);
    canvas.draw_text(margin, y + 11.5, &title_fit, 13.5, true, false, INK_PRIMARY);

    // Status pills on top-right
    let mut pill_x = margin + content_w;
    let draw_pill =
        |canvas: &mut PdfCanvas, right_x: &mut f64, txt: &str, bg: RgbaColor, fg: RgbaColor| {
            let pw = text_advance_pt(txt, 7.2) + 12.0;
            let px = *right_x - pw;
            canvas.fill_and_stroke_rect(px, y, pw, 14.0, 0.5, bg, fg);
            canvas.draw_text_centered(px + 0.5 * pw, y + 10.0, txt, 7.2, true, false, fg);
            *right_x = px - 6.0;
        };

    if !input.unassigned_residuals.is_empty() {
        draw_pill(
            canvas,
            &mut pill_x,
            &format!("RESIDUAL WARN: {}", input.unassigned_residuals.len()),
            RgbaColor::rgb(0xFE, 0xF3, 0xC7),
            RgbaColor::rgb(0x92, 0x40, 0x0E),
        );
    }
    if !input.evidence.alternative_sets.is_empty() {
        draw_pill(
            canvas,
            &mut pill_x,
            &format!("SWAP SETS: {}", input.evidence.alternative_sets.len()),
            RgbaColor::rgb(0xED, 0xE9, 0xFE),
            RgbaColor::rgb(0x5B, 0x21, 0xB6),
        );
    }
    if ctx.validation_errors.is_empty() {
        let has_assignments =
            !input.evidence.observations.is_empty() || !input.evidence.links.is_empty();
        let n_provisional = ctx
            .multiplets
            .iter()
            .filter(|m| m.badge == DossierAssignmentBadge::Provisional)
            .count();
        if has_assignments {
            draw_pill(
                canvas,
                &mut pill_x,
                "GRAPH VALIDATED",
                RgbaColor::rgb(0xD1, 0xFA, 0xE5),
                RgbaColor::rgb(0x06, 0x5F, 0x46),
            );
        } else if n_provisional > 0 {
            let link_noun = if n_provisional == 1 { "link" } else { "links" };
            draw_pill(
                canvas,
                &mut pill_x,
                &format!("Graph valid - {n_provisional} provisional {link_noun} (unconfirmed)"),
                RgbaColor::rgb(0xE0, 0xF2, 0xFE),
                RgbaColor::rgb(0x03, 0x69, 0xA1),
            );
        } else {
            draw_pill(
                canvas,
                &mut pill_x,
                "Graph valid - 0 assignments",
                RgbaColor::rgb(0xE2, 0xE8, 0xF0),
                RgbaColor::rgb(0x33, 0x41, 0x55),
            );
        }
    } else {
        draw_pill(
            canvas,
            &mut pill_x,
            &format!("GRAPH ERRORS: {}", ctx.validation_errors.len()),
            RgbaColor::rgb(0xFE, 0xE2, 0xE2),
            RgbaColor::rgb(0x99, 0x1B, 0x1B),
        );
    }

    y += 18.0;

    // Metadata line
    let mut meta_parts = Vec::new();
    if let Some(ref s) = input.sample_name {
        if !s.trim().is_empty() {
            meta_parts.push(format!("Sample: {}", s.trim()));
        }
    }
    if let Some(f) = input.formula.as_ref().or(ctx.computed_formula.as_ref()) {
        meta_parts.push(format!("Formula: {f}"));
    }
    if let Some(mw) = ctx.computed_mw {
        meta_parts.push(format!("MW: {mw:.2}"));
    }
    if let Some(ref solv) = input.solvent {
        if !solv.trim().is_empty() {
            meta_parts.push(format!("Solvent: {}", solv.trim()));
        }
    }
    if let Some(mhz) = input.spectrometer_mhz {
        meta_parts.push(format!("Field: {mhz:.1} MHz"));
    }
    if let Some(ref smi) = ctx.canonical_smiles {
        if !smi.trim().is_empty() {
            meta_parts.push(format!("SMILES: {}", smi.trim()));
        }
    }
    if !meta_parts.is_empty() {
        let meta_line = truncate_to_width(&meta_parts.join("  ·  "), content_w, 8.2);
        canvas.draw_text(margin, y + 7.5, &meta_line, 8.2, false, false, INK_MUTED);
        y += 12.0;
    }

    // Referencing summary line
    let ref_line = if let Some(first_ref) = ctx.referencing.first() {
        format!(
            "Referencing: {} ({}) · Ref={} · ΔF2={:+.4} ppm{}",
            first_ref.spectrum_label,
            first_ref.nucleus,
            first_ref.reference_compound,
            first_ref.f2_offset_ppm,
            if ctx.referencing.len() > 1 {
                format!(" (+{} more)", ctx.referencing.len() - 1)
            } else {
                String::new()
            }
        )
    } else {
        "Referencing: No explicit chemical-shift referencing audit record provided".to_string()
    };
    let ref_col = if ctx.referencing.is_empty() {
        RgbaColor::rgb(0xB4, 0x53, 0x09)
    } else {
        INK_MUTED
    };
    canvas.draw_text(
        margin,
        y + 7.5,
        &truncate_to_width(&ref_line, content_w, 7.8),
        7.8,
        false,
        false,
        ref_col,
    );
    y += 13.0;

    // Alert bar if swap sets or unassigned residuals present
    if !input.evidence.alternative_sets.is_empty() || !input.unassigned_residuals.is_empty() {
        let mut warns = Vec::new();
        if !input.evidence.alternative_sets.is_empty() {
            warns.push(format!(
                "{} mutually exclusive swap-set alternative(s) active (non-overclaimed stereochemistry/regiochemistry)",
                input.evidence.alternative_sets.len()
            ));
        }
        if !input.unassigned_residuals.is_empty() {
            warns.push(format!(
                "{} unassigned residual window(s) flagged",
                input.unassigned_residuals.len()
            ));
        }
        canvas.fill_and_stroke_rect(
            margin,
            y,
            content_w,
            16.0,
            0.6,
            RgbaColor::rgb(0xFF, 0xFB, 0xEB),
            RgbaColor::rgb(0xD9, 0x77, 0x06),
        );
        let wtxt = truncate_to_width(&warns.join("  |  "), content_w - 14.0, 7.6);
        canvas.draw_text(
            margin + 7.0,
            y + 10.5,
            &wtxt,
            7.6,
            true,
            false,
            RgbaColor::rgb(0x92, 0x40, 0x0E),
        );
        y += 20.0;
    }

    y + 4.0
}

#[allow(clippy::too_many_arguments)]
fn draw_dossier_structure_card(
    canvas: &mut PdfCanvas,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    show_atom_numbers: bool,
) {
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );
    canvas.draw_text(
        x + 10.0,
        y + 14.0,
        "2D Structure & Assignment Status",
        9.4,
        true,
        false,
        INK_PRIMARY,
    );

    let inner_x = x + 8.0;
    let inner_y = y + 20.0;
    let inner_w = (w - 16.0).max(40.0);
    let inner_h = (h - 46.0).max(40.0);

    if let Some(ref scene) = ctx.scene {
        draw_compiled_structure_in_box(
            canvas,
            scene,
            ctx,
            inner_x,
            inner_y,
            inner_w,
            inner_h,
            show_atom_numbers,
        );
    } else if input.structure_svg.is_some() {
        canvas.draw_text_centered(
            x + 0.5 * w,
            y + 0.5 * h,
            "Custom SVG provided (vector RenderScene unavailable for PDF)",
            8.0,
            false,
            true,
            INK_MUTED,
        );
    } else {
        canvas.draw_text_centered(
            x + 0.5 * w,
            y + 0.5 * h,
            "No 2D molecular structure supplied",
            8.5,
            false,
            true,
            INK_MUTED,
        );
    }

    // Bottom status legend
    let legend_items = [
        (DossierAssignmentBadge::ExactLocked, "Exact/Lock"),
        (DossierAssignmentBadge::Exact, "Exact"),
        (DossierAssignmentBadge::Collective, "Collect."),
        (DossierAssignmentBadge::Ambiguous, "Ambig."),
        (DossierAssignmentBadge::SwapSet, "Swap"),
        (DossierAssignmentBadge::Provisional, "Prov."),
    ];
    let mut lx = x + 10.0;
    let ly = y + h - 10.0;
    for (badge, lbl) in legend_items {
        let col = badge.color_rgb();
        canvas.draw_circle([lx + 3.5, ly - 2.5], 3.0, Some(col), None);
        canvas.draw_text(lx + 9.0, ly, lbl, 6.6, false, false, INK_MUTED);
        lx += 9.0 + text_advance_pt(lbl, 6.6) + 7.0;
        if lx > x + w - 20.0 {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_compiled_structure_in_box(
    canvas: &mut PdfCanvas,
    scene: &RenderScene,
    ctx: &ResolvedDossierContext,
    box_x: f64,
    box_y: f64,
    box_w: f64,
    box_h: f64,
    show_atom_numbers: bool,
) {
    let mut style = DocumentStyle::from_preset(JournalStyle::Acs1996);
    style.color_by_element = true;
    style.background = None;
    style.export_padding_pt = 16.0;
    let compiled = compile_scene_primitives(scene, &style);
    let pad = 8.0;
    let avail_w = (box_w - 2.0 * pad).max(16.0);
    let avail_h = (box_h - 2.0 * pad).max(16.0);
    let scale = (avail_w / compiled.width_pt.max(1.0))
        .min(avail_h / compiled.height_pt.max(1.0))
        .min(1.6);
    let ox = box_x + 0.5 * (box_w - compiled.width_pt * scale);
    let oy = box_y + 0.5 * (box_h - compiled.height_pt * scale);
    let bl = style.bond_length_pt.max(2.0);

    canvas.push_clip_rect(box_x, box_y, box_w, box_h);

    // 1. Atom status rings behind structure primitives
    for (ai, atom) in scene.atoms.iter().enumerate() {
        if atom.is_multi_center() {
            continue;
        }
        if let Some(meta) = ctx.atom_meta.get(&ai) {
            if meta.badge != DossierAssignmentBadge::Unassigned {
                let ax = ox + (atom.x * bl + compiled.shift_x_pt) * scale;
                let ay = oy + (-atom.y * bl + compiled.shift_y_pt) * scale;
                let col = meta.badge.color_rgb();
                let dash = matches!(
                    meta.badge,
                    DossierAssignmentBadge::Ambiguous | DossierAssignmentBadge::SwapSet
                )
                .then_some([2.0, 1.5]);
                let fill = RgbaColor::rgb(
                    ((col.r as u16 + 255 * 4) / 5) as u8,
                    ((col.g as u16 + 255 * 4) / 5) as u8,
                    ((col.b as u16 + 255 * 4) / 5) as u8,
                );
                canvas.draw_circle_styled(
                    [ax, ay],
                    (6.5 * scale).clamp(4.0, 9.5),
                    Some(fill),
                    Some(((1.0 * scale).max(0.6), col)),
                    dash,
                );
            }
        }
    }

    // 2. Vector chemical primitives
    for pr in &compiled.primitives {
        match pr {
            VectorPrimitive::Line {
                p1,
                p2,
                width_pt,
                color,
                dash_pt,
            } => {
                canvas.draw_line(
                    [ox + p1[0] * scale, oy + p1[1] * scale],
                    [ox + p2[0] * scale, oy + p2[1] * scale],
                    (width_pt * scale).max(0.25),
                    *color,
                    *dash_pt,
                );
            }
            VectorPrimitive::Polygon {
                points,
                fill,
                stroke,
            } => {
                let mapped: Vec<[f64; 2]> = points
                    .iter()
                    .map(|p| [ox + p[0] * scale, oy + p[1] * scale])
                    .collect();
                let st = stroke.map(|(w, c)| ((w * scale).max(0.25), c));
                canvas.draw_polygon(&mapped, *fill, st);
            }
            VectorPrimitive::Path {
                cmds,
                fill,
                stroke,
                dash_pt,
            } => {
                canvas.draw_path_cmds(cmds, ox, oy, scale, *fill, *stroke, *dash_pt);
            }
            VectorPrimitive::Circle {
                center,
                radius_pt,
                fill,
                stroke,
                dash_pt,
            } => {
                let st = stroke.map(|(w, c)| ((w * scale).max(0.25), c));
                canvas.draw_circle_styled(
                    [ox + center[0] * scale, oy + center[1] * scale],
                    (radius_pt * scale).max(0.3),
                    *fill,
                    st,
                    *dash_pt,
                );
            }
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                bold,
                italic,
                color,
            } => {
                canvas.draw_text(
                    ox + pos[0] * scale,
                    oy + pos[1] * scale,
                    text,
                    (font_size_pt * scale).max(4.5),
                    *bold,
                    *italic,
                    *color,
                );
            }
        }
    }

    // 3. Optional atom numbers
    if show_atom_numbers {
        let num_sz = (5.8 * scale).clamp(4.8, 7.2);
        for (ai, atom) in scene.atoms.iter().enumerate() {
            if atom.is_multi_center() {
                continue;
            }
            let ax = ox + (atom.x * bl + compiled.shift_x_pt) * scale;
            let ay = oy + (-atom.y * bl + compiled.shift_y_pt) * scale;
            canvas.draw_text_centered(
                ax + (6.0 * scale).clamp(4.0, 8.0),
                ay - (4.5 * scale).clamp(3.0, 6.5),
                &format!("{}", ai + 1),
                num_sz,
                true,
                false,
                INK_MUTED,
            );
        }
    }

    canvas.pop_state();
}

#[allow(clippy::too_many_arguments)]
fn draw_dossier_spectrum1d_card(
    canvas: &mut PdfCanvas,
    input: &AssignmentDossierInput,
    spec_opt: Option<&NormalizedSpectrum1D>,
    multiplets: &[ResolvedMultiplet],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );

    let title = match spec_opt {
        Some(sp) => format!(
            "1D {} Spectrum ({}) — Observed / Fitted / Residual",
            sp.nucleus, sp.label
        ),
        None => "1D NMR Spectrum & Residual".to_string(),
    };
    canvas.draw_text(
        x + 10.0,
        y + 14.0,
        &truncate_to_width(&title, w - 180.0, 9.2),
        9.2,
        true,
        false,
        INK_PRIMARY,
    );

    // Legend top-right
    let leg = [
        ("Obs", INK_PRIMARY),
        ("Fit", RgbaColor::rgb(0x02, 0x84, 0xC7)),
        ("Res", RgbaColor::rgb(0xDC, 0x26, 0x26)),
    ];
    let mut lx = x + w - 12.0;
    for &(lbl, col) in leg.iter().rev() {
        let tw = text_advance_pt(lbl, 7.0);
        lx -= tw;
        canvas.draw_text(lx, y + 13.5, lbl, 7.0, true, false, col);
        lx -= 12.0;
        canvas.draw_line([lx, y + 11.0], [lx + 9.0, y + 11.0], 1.3, col, None);
        lx -= 8.0;
    }

    let Some(sp) = spec_opt else {
        canvas.draw_text_centered(
            x + 0.5 * w,
            y + 0.5 * h,
            "No 1D observed/fitted/residual spectrum arrays supplied",
            8.5,
            false,
            true,
            INK_MUTED,
        );
        return;
    };

    let dec = decimate_samples_peak_preserving(&sp.samples, 2200);
    let px0 = x + 44.0;
    let px1 = (x + w - 14.0).max(px0 + 60.0);
    let pw = px1 - px0;
    let total_top = y + 24.0;
    let total_bot = (y + h - 26.0).max(total_top + 60.0);
    let total_h = total_bot - total_top;
    let main_y0 = total_top;
    let main_y1 = total_top + total_h * 0.68;
    let res_y0 = main_y1 + 10.0;
    let res_y1 = total_bot;

    let hi = sp.ppm_hi;
    let lo = sp.ppm_lo;
    let span = (hi - lo).max(1e-6);
    let map_x = |ppm: f64| -> f64 { px0 + ((hi - ppm) / span).clamp(0.0, 1.0) * pw };

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut res_max = 1e-9_f64;
    for s in &dec {
        y_min = y_min.min(s.obs);
        y_max = y_max.max(s.obs);
        if let Some(f) = s.fit {
            y_min = y_min.min(f);
            y_max = y_max.max(f);
        }
        if let Some(r) = s.res {
            res_max = res_max.max(r.abs());
        }
    }
    if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -0.1;
        y_max = 1.0;
    }
    let y_pad = 0.08 * (y_max - y_min).max(1e-6);
    let y_lo = y_min - 0.5 * y_pad;
    let y_hi = y_max + y_pad;
    let map_main_y = |v: f64| -> f64 {
        let t = ((v - y_lo) / (y_hi - y_lo).max(1e-12)).clamp(0.0, 1.0);
        main_y1 - t * (main_y1 - main_y0)
    };
    let res_lim = (res_max * 1.15).max(1e-6);
    let map_res_y = |v: f64| -> f64 {
        let mid = 0.5 * (res_y0 + res_y1);
        let half = 0.5 * (res_y1 - res_y0);
        mid - (v / res_lim).clamp(-1.0, 1.0) * half
    };

    canvas.fill_rect(px0, main_y0, pw, main_y1 - main_y0, PLOT_BG);
    canvas.fill_rect(
        px0,
        res_y0,
        pw,
        res_y1 - res_y0,
        RgbaColor::rgb(0xFF, 0xFA, 0xFA),
    );

    let (x_ticks, x_dec) = nice_ticks(lo, hi, 8);
    for &xt in &x_ticks {
        let xx = map_x(xt);
        canvas.draw_line([xx, main_y0], [xx, main_y1], 0.4, GRID_LINE, None);
        canvas.draw_line([xx, res_y0], [xx, res_y1], 0.4, GRID_LINE, None);
        canvas.draw_line([xx, res_y1], [xx, res_y1 + 3.5], 0.7, BORDER_INK, None);
        canvas.draw_text_centered(
            xx,
            res_y1 + 11.5,
            &format_tick(xt, x_dec),
            7.2,
            false,
            false,
            INK_MUTED,
        );
    }

    canvas.push_clip_rect(px0, main_y0, pw, res_y1 - main_y0);
    // Unassigned residual bands
    for win in &input.unassigned_residuals {
        if win.hi_ppm < lo || win.lo_ppm > hi {
            continue;
        }
        let x0 = map_x(win.hi_ppm.min(hi));
        let x1 = map_x(win.lo_ppm.max(lo));
        let bw = (x1 - x0).max(4.0);
        canvas.fill_rect(
            x0,
            main_y0,
            bw,
            res_y1 - main_y0,
            RgbaColor::rgb(0xFE, 0xF3, 0xC7),
        );
        canvas.stroke_rect(
            x0,
            main_y0,
            bw,
            res_y1 - main_y0,
            0.55,
            RgbaColor::rgb(0xD9, 0x77, 0x06),
            Some([2.4, 1.8]),
        );
    }
    // Multiplet bands
    for m in multiplets {
        if m.data.hi_ppm < lo || m.data.lo_ppm > hi {
            continue;
        }
        let x0 = map_x(m.data.hi_ppm.min(hi));
        let x1 = map_x(m.data.lo_ppm.max(lo));
        let bw = (x1 - x0).max(4.0);
        canvas.stroke_rect(
            x0,
            main_y0 + 1.0,
            bw,
            main_y1 - main_y0 - 2.0,
            0.6,
            m.badge.color_rgb(),
            Some([1.8, 1.5]),
        );
    }

    let obs_pts: Vec<[f64; 2]> = dec
        .iter()
        .map(|s| [map_x(s.ppm), map_main_y(s.obs)])
        .collect();
    canvas.draw_polyline(&obs_pts, false, 0.85, INK_PRIMARY, None);

    if sp.has_fit {
        let fit_pts: Vec<[f64; 2]> = dec
            .iter()
            .filter_map(|s| s.fit.map(|f| [map_x(s.ppm), map_main_y(f)]))
            .collect();
        canvas.draw_polyline(
            &fit_pts,
            false,
            0.85,
            RgbaColor::rgb(0x02, 0x84, 0xC7),
            None,
        );
    }

    let res_zero = 0.5 * (res_y0 + res_y1);
    canvas.draw_line(
        [px0, res_zero],
        [px1, res_zero],
        0.5,
        INK_SUBTLE,
        Some([2.4, 1.8]),
    );
    if sp.has_res {
        let res_pts: Vec<[f64; 2]> = dec
            .iter()
            .filter_map(|s| s.res.map(|r| [map_x(s.ppm), map_res_y(r)]))
            .collect();
        canvas.draw_polyline(
            &res_pts,
            false,
            0.75,
            RgbaColor::rgb(0xDC, 0x26, 0x26),
            None,
        );
    }
    canvas.pop_state();

    canvas.stroke_rect(px0, main_y0, pw, main_y1 - main_y0, 0.75, BORDER_INK, None);
    canvas.stroke_rect(px0, res_y0, pw, res_y1 - res_y0, 0.75, BORDER_INK, None);

    canvas.draw_text_rotated_90_ccw(
        x + 12.0,
        0.5 * (main_y0 + main_y1),
        "Intensity",
        7.5,
        true,
        INK_PRIMARY,
    );
    canvas.draw_text_rotated_90_ccw(
        x + 12.0,
        0.5 * (res_y0 + res_y1),
        "Residual",
        7.2,
        true,
        RgbaColor::rgb(0xB9, 0x1C, 0x1C),
    );
    canvas.draw_text_centered(
        px0 + 0.5 * pw,
        y + h - 5.0,
        &format!("{} δ (ppm)", sp.nucleus),
        8.0,
        true,
        false,
        INK_PRIMARY,
    );
}

fn draw_dossier_corr2d_section(
    canvas: &mut PdfCanvas,
    obs_2d: &[ResolvedObs2D],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    let hetero: Vec<&ResolvedObs2D> = obs_2d.iter().filter(|o| !o.is_homonuclear).collect();
    let homo: Vec<&ResolvedObs2D> = obs_2d.iter().filter(|o| o.is_homonuclear).collect();
    match (!hetero.is_empty(), !homo.is_empty()) {
        (true, true) => {
            let sub_w = 0.5 * (w - 12.0);
            draw_dossier_corr2d_card(
                canvas,
                "Heteronuclear 2D (HSQC / HMBC)",
                "F2 1H (ppm)",
                "F1 X (ppm)",
                &hetero,
                false,
                x,
                y,
                sub_w,
                h,
            );
            draw_dossier_corr2d_card(
                canvas,
                "Homonuclear 2D (COSY / NOESY / TOCSY)",
                "F2 1H (ppm)",
                "F1 1H (ppm)",
                &homo,
                true,
                x + sub_w + 12.0,
                y,
                sub_w,
                h,
            );
        }
        (true, false) => {
            draw_dossier_corr2d_card(
                canvas,
                "Cross-Spectrum 2D Correlations (HSQC / HMBC)",
                "F2 1H (ppm)",
                "F1 X (ppm)",
                &hetero,
                false,
                x,
                y,
                w,
                h,
            );
        }
        (false, true) => {
            draw_dossier_corr2d_card(
                canvas,
                "Cross-Spectrum 2D Correlations (COSY / NOESY / TOCSY)",
                "F2 1H (ppm)",
                "F1 1H (ppm)",
                &homo,
                true,
                x,
                y,
                w,
                h,
            );
        }
        (false, false) => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_dossier_corr2d_card(
    canvas: &mut PdfCanvas,
    title: &str,
    x_lbl: &str,
    y_lbl: &str,
    peaks: &[&ResolvedObs2D],
    diagonal: bool,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );
    canvas.draw_text(x + 10.0, y + 13.0, title, 8.8, true, false, INK_PRIMARY);

    let px0 = x + 44.0;
    let px1 = (x + w - 14.0).max(px0 + 40.0);
    let py0 = y + 22.0;
    let py1 = (y + h - 24.0).max(py0 + 40.0);
    let pw = px1 - px0;
    let ph = py1 - py0;

    let mut f2_min = f64::INFINITY;
    let mut f2_max = f64::NEG_INFINITY;
    let mut f1_min = f64::INFINITY;
    let mut f1_max = f64::NEG_INFINITY;
    for p in peaks {
        f2_min = f2_min.min(p.f2_ppm - p.f2_tol_ppm);
        f2_max = f2_max.max(p.f2_ppm + p.f2_tol_ppm);
        f1_min = f1_min.min(p.f1_ppm - p.f1_tol_ppm);
        f1_max = f1_max.max(p.f1_ppm + p.f1_tol_ppm);
    }
    if diagonal {
        let lo = f2_min.min(f1_min);
        let hi = f2_max.max(f1_max);
        f2_min = lo;
        f1_min = lo;
        f2_max = hi;
        f1_max = hi;
    }
    let f2_pad = ((f2_max - f2_min) * 0.14).max(0.4);
    let f1_pad = ((f1_max - f1_min) * 0.14).max(if diagonal { 0.4 } else { 5.0 });
    let x_lo = f2_min - f2_pad;
    let x_hi = f2_max + f2_pad;
    let y_lo = f1_min - f1_pad;
    let y_hi = f1_max + f1_pad;

    let map_x = |f2: f64| -> f64 { px0 + ((x_hi - f2) / (x_hi - x_lo).max(1e-6)) * pw };
    let map_y = |f1: f64| -> f64 { py0 + ((y_hi - f1) / (y_hi - y_lo).max(1e-6)) * ph };

    canvas.fill_rect(px0, py0, pw, ph, PLOT_BG);
    let (xt, xdec) = nice_ticks(x_lo, x_hi, 6);
    for v in xt {
        let px = map_x(v);
        canvas.draw_line([px, py0], [px, py1], 0.4, GRID_LINE, None);
        canvas.draw_text_centered(
            px,
            py1 + 9.5,
            &format_tick(v, xdec),
            6.8,
            false,
            false,
            INK_MUTED,
        );
    }
    let (yt, ydec) = nice_ticks(y_lo, y_hi, 5);
    for v in yt {
        let py = map_y(v);
        canvas.draw_line([px0, py], [px1, py], 0.4, GRID_LINE, None);
        canvas.draw_text_right(
            px0 - 4.0,
            py + 2.2,
            &format_tick(v, ydec),
            6.8,
            false,
            false,
            INK_MUTED,
        );
    }

    canvas.push_clip_rect(px0, py0, pw, ph);
    if diagonal {
        canvas.draw_line(
            [map_x(x_hi), map_y(y_hi)],
            [map_x(x_lo), map_y(y_lo)],
            0.6,
            INK_SUBTLE,
            Some([2.4, 2.0]),
        );
    }
    for p in peaks {
        let cx = map_x(p.f2_ppm);
        let cy = map_y(p.f1_ppm);
        let col = match p.experiment {
            ExperimentKind::Hsqc => RgbaColor::rgb(0x02, 0x84, 0xC7),
            ExperimentKind::Hmbc => RgbaColor::rgb(0x7C, 0x3A, 0xED),
            ExperimentKind::Cosy => RgbaColor::rgb(0x05, 0x96, 0x69),
            ExperimentKind::Noesy => RgbaColor::rgb(0xDC, 0x26, 0x26),
            ExperimentKind::Tocsy => RgbaColor::rgb(0xD9, 0x77, 0x06),
            _ => BORDER_INK,
        };
        canvas.draw_circle([cx, cy], 2.8, Some(col), Some((0.5, RgbaColor::WHITE)));
        let lbl = if p.atom_indices.is_empty() {
            experiment_short_name(&p.experiment)
        } else {
            format!(
                "{} #{}",
                experiment_short_name(&p.experiment),
                p.atom_indices
                    .iter()
                    .map(|a| (a + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        canvas.draw_text(cx + 4.0, cy - 2.5, &lbl, 6.4, true, false, col);
    }
    canvas.pop_state();

    canvas.stroke_rect(px0, py0, pw, ph, 0.75, BORDER_INK, None);
    canvas.draw_text_centered(
        px0 + 0.5 * pw,
        y + h - 4.0,
        x_lbl,
        7.2,
        true,
        false,
        INK_PRIMARY,
    );
    canvas.draw_text_rotated_90_ccw(x + 11.0, py0 + 0.5 * ph, y_lbl, 7.2, true, INK_PRIMARY);
}

fn draw_dossier_multiplet_insets_grid(
    canvas: &mut PdfCanvas,
    multiplets: &[(&ResolvedMultiplet, &[Option<ReconciledSignInfo>])],
    extra_unshown: usize,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(
        x,
        y,
        w,
        h,
        0.65,
        RgbaColor::WHITE,
        RgbaColor::rgb(0xCB, 0xD5, 0xE1),
    );
    let hdr_txt = if extra_unshown > 0 {
        format!(
            "Zoomed Signed-J QM Multiplet Fit Insets (Observed vs Fitted + Residual; +{extra_unshown} more)"
        )
    } else {
        "Zoomed Signed-J QM Multiplet Fit Insets (Observed vs Fitted + Residual)".to_string()
    };
    canvas.draw_text(x + 10.0, y + 13.0, &hdr_txt, 8.8, true, false, INK_PRIMARY);

    let n = multiplets.len();
    if n == 0 {
        return;
    }
    let cols = match n {
        1 => 1,
        2 | 4 => 2,
        _ => 3,
    };
    let rows = n.div_ceil(cols);
    let pad = 10.0;
    let gap_x = 10.0;
    let gap_y = 8.0;
    let cell_w = ((w - 2.0 * pad - gap_x * ((cols - 1) as f64)) / (cols as f64)).max(70.0);
    let cell_h = ((h - 24.0 - pad - gap_y * ((rows - 1) as f64)) / (rows as f64)).max(46.0);

    for (idx, &(m, rec_row)) in multiplets.iter().enumerate() {
        let r_i = idx / cols;
        let c_i = idx % cols;
        let cx0 = x + pad + (c_i as f64) * (cell_w + gap_x);
        let cy0 = y + 20.0 + (r_i as f64) * (cell_h + gap_y);
        draw_single_multiplet_inset(canvas, m, rec_row, cx0, cy0, cell_w, cell_h);
    }
}

fn draw_single_multiplet_inset(
    canvas: &mut PdfCanvas,
    m: &ResolvedMultiplet,
    reconciled_row: &[Option<ReconciledSignInfo>],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    canvas.fill_and_stroke_rect(x, y, w, h, 0.5, PLOT_BG, RgbaColor::rgb(0xE2, 0xE8, 0xF0));
    let hdr = truncate_to_width(&m.data.label, w * 0.55, 7.2);
    canvas.draw_text(x + 6.0, y + 10.0, &hdr, 7.2, true, false, INK_PRIMARY);
    canvas.draw_text_right(
        x + w - 6.0,
        y + 10.0,
        &format!("R²={:.4}", m.data.fit.r_squared),
        6.8,
        true,
        false,
        m.badge.color_rgb(),
    );

    let px0 = x + 6.0;
    let px1 = x + w - 6.0;
    let main_y0 = y + 14.0;
    let main_y1 = (y + h - 22.0).max(main_y0 + 18.0);
    let res_y0 = main_y1 + 3.0;
    let res_y1 = (y + h - 10.0).max(res_y0 + 8.0);

    let mut pts = Vec::with_capacity(m.data.ppm_grid.len());
    let has_obs = m.data.observed_trace.len() == m.data.ppm_grid.len();
    let has_res = m.data.fit.residual_trace.len() == m.data.ppm_grid.len();
    for i in 0..m.data.ppm_grid.len() {
        let p = m.data.ppm_grid[i];
        let f = m.data.fit.fitted_trace[i];
        let o = if has_obs { m.data.observed_trace[i] } else { f };
        let r = if has_res {
            m.data.fit.residual_trace[i]
        } else {
            f - o
        };
        if p.is_finite() && f.is_finite() && o.is_finite() && r.is_finite() {
            pts.push((p, o, f, r));
        }
    }
    if pts.len() < 2 {
        return;
    }
    pts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let hi = pts[0].0;
    let lo = pts[pts.len() - 1].0;
    let span = (hi - lo).max(1e-6);
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut rmax = 1e-9_f64;
    for &(_, o, f, r) in &pts {
        ymin = ymin.min(o).min(f);
        ymax = ymax.max(o).max(f);
        rmax = rmax.max(r.abs());
    }
    let ypad = 0.08 * (ymax - ymin).max(1e-6);
    let ylo = ymin - 0.5 * ypad;
    let yhi = ymax + ypad;
    let pw = px1 - px0;
    let map_x = |p: f64| px0 + ((hi - p) / span) * pw;
    let map_y = |v: f64| main_y1 - ((v - ylo) / (yhi - ylo).max(1e-12)) * (main_y1 - main_y0);
    let map_r = |v: f64| {
        0.5 * (res_y0 + res_y1)
            - (v / (rmax * 1.15).max(1e-6)).clamp(-1.0, 1.0) * 0.5 * (res_y1 - res_y0)
    };

    canvas.fill_rect(px0, main_y0, pw, main_y1 - main_y0, RgbaColor::WHITE);
    canvas.fill_rect(
        px0,
        res_y0,
        pw,
        res_y1 - res_y0,
        RgbaColor::rgb(0xFF, 0xFA, 0xFA),
    );
    canvas.push_clip_rect(px0, main_y0, pw, res_y1 - main_y0);
    let obs_p: Vec<[f64; 2]> = pts
        .iter()
        .map(|&(p, o, _, _)| [map_x(p), map_y(o)])
        .collect();
    let fit_p: Vec<[f64; 2]> = pts
        .iter()
        .map(|&(p, _, f, _)| [map_x(p), map_y(f)])
        .collect();
    let res_p: Vec<[f64; 2]> = pts
        .iter()
        .map(|&(p, _, _, r)| [map_x(p), map_r(r)])
        .collect();
    canvas.draw_polyline(&obs_p, false, 0.75, INK_PRIMARY, None);
    canvas.draw_polyline(&fit_p, false, 0.75, RgbaColor::rgb(0x02, 0x84, 0xC7), None);
    canvas.draw_polyline(&res_p, false, 0.65, RgbaColor::rgb(0xDC, 0x26, 0x26), None);
    canvas.pop_state();

    canvas.stroke_rect(px0, main_y0, pw, main_y1 - main_y0, 0.5, BORDER_INK, None);
    canvas.stroke_rect(px0, res_y0, pw, res_y1 - res_y0, 0.5, BORDER_INK, None);
    let mut any_reconciled = false;
    let j_summary: Vec<String> = m
        .data
        .fit
        .grouped_couplings()
        .into_iter()
        .enumerate()
        .map(|(gc_idx, gc)| {
            let eq = if gc.n_equivalent > 1 {
                format!("(x{})", gc.n_equivalent)
            } else {
                String::new()
            };
            if gc.is_provisional {
                format!("|J|={:.2}{eq}", gc.j_hz.abs())
            } else if gc.is_first_order {
                format!("|J|={:.2}{eq}[1st]", gc.j_hz.abs())
            } else {
                let rec_opt = reconciled_row.get(gc_idx).and_then(|x| x.as_ref());
                let (eff_st, eff_j) = if let Some(rec) = rec_opt {
                    any_reconciled = true;
                    (rec.status, gc.j_hz.abs().copysign(rec.effective_j_hz))
                } else {
                    (gc.sign_status, gc.j_hz)
                };
                if eff_st == CouplingSignStatus::Undetermined {
                    format!("|J|={:.2}{eq}[{}]", eff_j.abs(), eff_st.short_label())
                } else {
                    format!("{:+.2}{eq}[{}]", eff_j, eff_st.short_label())
                }
            }
        })
        .collect();
    let conv_note = if any_reconciled
        && m.data
            .fit
            .sign_convention_note
            .to_ascii_lowercase()
            .contains("undetermined")
    {
        "sign reconciled from reciprocal fit"
    } else {
        m.data.fit.sign_convention_note.as_str()
    };
    let foot = if j_summary.is_empty() {
        format!("{:.3}..{:.3} ppm", lo, hi)
    } else if conv_note.trim().is_empty() {
        format!("{:.3}..{:.3} ppm · J=[{}] Hz", lo, hi, j_summary.join(", "))
    } else {
        format!(
            "{:.3}..{:.3} ppm · J=[{}] Hz ({})",
            lo,
            hi,
            j_summary.join(", "),
            conv_note
        )
    };
    canvas.draw_text(
        px0,
        y + h - 2.5,
        &truncate_to_width(&foot, pw, 6.2),
        6.2,
        false,
        false,
        INK_MUTED,
    );
}

struct DossierTableFlow {
    w: f64,
    h: f64,
    margin: f64,
    bg: RgbaColor,
    title: String,
    pages: Vec<PdfPageContent>,
    canvas: PdfCanvas,
    cursor_y: f64,
    page_num: usize,
}

impl DossierTableFlow {
    fn new(w: f64, h: f64, margin: f64, bg: RgbaColor, title: &str) -> Self {
        let mut canvas = PdfCanvas::new(w, h, bg);
        let cursor_y = Self::draw_page_header(&mut canvas, w, margin, title, 1);
        Self {
            w,
            h,
            margin,
            bg,
            title: title.to_string(),
            pages: Vec::new(),
            canvas,
            cursor_y,
            page_num: 1,
        }
    }

    fn draw_page_header(
        canvas: &mut PdfCanvas,
        w: f64,
        margin: f64,
        title: &str,
        subpage: usize,
    ) -> f64 {
        let hdr = format!("{title} — Evidence, Signed-J & Audit Tables (Section {subpage})");
        canvas.draw_text(
            margin,
            margin + 11.0,
            &truncate_to_width(&hdr, w - 2.0 * margin, 11.5),
            11.5,
            true,
            false,
            INK_PRIMARY,
        );
        margin + 22.0
    }

    fn content_w(&self) -> f64 {
        self.w - 2.0 * self.margin
    }

    fn ensure_space(&mut self, needed_h: f64) {
        if self.cursor_y + needed_h > self.h - self.margin - 12.0 {
            let old = std::mem::replace(&mut self.canvas, PdfCanvas::new(self.w, self.h, self.bg));
            self.pages.push(old.finish());
            self.page_num += 1;
            self.cursor_y = Self::draw_page_header(
                &mut self.canvas,
                self.w,
                self.margin,
                &self.title,
                self.page_num,
            );
        }
    }

    fn section_title(&mut self, heading: &str, accent: RgbaColor) {
        self.ensure_space(28.0);
        self.canvas
            .fill_rect(self.margin, self.cursor_y, 3.5, 13.0, accent);
        self.canvas.draw_text(
            self.margin + 8.0,
            self.cursor_y + 10.5,
            heading,
            9.5,
            true,
            false,
            INK_PRIMARY,
        );
        self.cursor_y += 17.0;
    }

    fn draw_table_header(&mut self, cols: &[(&str, f64)]) {
        self.ensure_space(16.0);
        let cw = self.content_w();
        self.canvas.fill_rect(
            self.margin,
            self.cursor_y,
            cw,
            14.0,
            RgbaColor::rgb(0xF1, 0xF5, 0xF9),
        );
        self.canvas.draw_line(
            [self.margin, self.cursor_y + 14.0],
            [self.margin + cw, self.cursor_y + 14.0],
            0.65,
            BORDER_INK,
            None,
        );
        let mut cx = self.margin + 4.0;
        for &(hdr, col_w) in cols {
            self.canvas.draw_text(
                cx,
                self.cursor_y + 10.0,
                &truncate_to_width(hdr, col_w - 6.0, 7.0),
                7.0,
                true,
                false,
                INK_MUTED,
            );
            cx += col_w;
        }
        self.cursor_y += 15.0;
    }

    fn draw_table_row(
        &mut self,
        cols: &[(&str, f64)],
        cells: &[(&str, RgbaColor, bool)],
        repeat_hdr: Option<&[(&str, f64)]>,
    ) {
        if self.cursor_y + 14.0 > self.h - self.margin - 12.0 {
            self.ensure_space(28.0);
            if let Some(hdr) = repeat_hdr {
                self.draw_table_header(hdr);
            }
        }
        let cw = self.content_w();
        let mut cx = self.margin + 4.0;
        for (idx, &(_, col_w)) in cols.iter().enumerate() {
            if let Some(&(txt, col, bold)) = cells.get(idx) {
                let fit = truncate_to_width(txt, col_w - 6.0, 7.1);
                self.canvas
                    .draw_text(cx, self.cursor_y + 10.0, &fit, 7.1, bold, false, col);
            }
            cx += col_w;
        }
        self.canvas.draw_line(
            [self.margin, self.cursor_y + 13.0],
            [self.margin + cw, self.cursor_y + 13.0],
            0.35,
            GRID_LINE,
            None,
        );
        self.cursor_y += 13.5;
    }

    fn draw_multiline_table_row(
        &mut self,
        cols: &[(&str, f64)],
        cells: &[(&str, RgbaColor, bool)],
        repeat_hdr: Option<&[(&str, f64)]>,
    ) {
        let font_sz = 6.9;
        let line_h = 9.5;
        let wrapped_cells: Vec<Vec<String>> = cols
            .iter()
            .enumerate()
            .map(|(idx, &(_, col_w))| {
                if let Some(&(txt, _, _)) = cells.get(idx) {
                    wrap_all_lines(txt, (col_w - 6.0).max(16.0), font_sz)
                } else {
                    vec![String::new()]
                }
            })
            .collect();
        let max_lines = wrapped_cells
            .iter()
            .map(|v| v.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let row_h = (max_lines as f64) * line_h + 4.5;
        if self.cursor_y + row_h > self.h - self.margin - 12.0 {
            self.ensure_space((row_h + 16.0).min(self.h - 2.0 * self.margin - 32.0));
            if let Some(hdr) = repeat_hdr {
                self.draw_table_header(hdr);
            }
        }
        let cw = self.content_w();
        let mut cx = self.margin + 4.0;
        for (idx, &(_, col_w)) in cols.iter().enumerate() {
            if let Some(&(_, col, bold)) = cells.get(idx) {
                if let Some(lines) = wrapped_cells.get(idx) {
                    for (li, line) in lines.iter().enumerate() {
                        if !line.is_empty() {
                            self.canvas.draw_text(
                                cx,
                                self.cursor_y + 9.5 + (li as f64) * line_h,
                                line,
                                font_sz,
                                bold,
                                false,
                                col,
                            );
                        }
                    }
                }
            }
            cx += col_w;
        }
        let rule_y = self.cursor_y + row_h - 0.8;
        self.canvas.draw_line(
            [self.margin, rule_y],
            [self.margin + cw, rule_y],
            0.35,
            GRID_LINE,
            None,
        );
        self.cursor_y += row_h;
    }

    fn finish(mut self) -> Vec<PdfPageContent> {
        self.pages.push(self.canvas.finish());
        self.pages
    }
}

fn draw_dossier_tables_and_warnings(
    tb: &mut DossierTableFlow,
    input: &AssignmentDossierInput,
    ctx: &ResolvedDossierContext,
) {
    let cw = tb.content_w();

    // 1. Multiplet Fits (QM & First-Order)
    tb.section_title(
        "1. Multiplet Fits (QM & First-Order)",
        RgbaColor::rgb(0x02, 0x84, 0xC7),
    );
    tb.ensure_space(12.0);
    tb.canvas.draw_text(
        tb.margin + 8.0,
        tb.cursor_y + 8.0,
        "Note: Reported SEs and delta-chi2 values are conditional on held-fixed partner shifts and fixed background J values.",
        7.0,
        false,
        true,
        INK_MUTED,
    );
    tb.cursor_y += 12.0;
    if ctx.multiplets.is_empty() {
        tb.ensure_space(16.0);
        tb.canvas.draw_text(
            tb.margin + 8.0,
            tb.cursor_y + 10.0,
            "No multiplet fits supplied.",
            7.8,
            false,
            true,
            INK_MUTED,
        );
        tb.cursor_y += 18.0;
    } else {
        let cols = [
            ("Multiplet", cw * 0.14),
            ("Window (ppm)", cw * 0.10),
            ("Spins (ppm)", cw * 0.20),
            ("J Couplings (Hz)", cw * 0.26),
            ("R² / RMS", cw * 0.14),
            ("Atoms", cw * 0.07),
            ("Status", cw * 0.09),
        ];
        tb.draw_table_header(&cols);
        let reconciled = reconcile_multiplet_coupling_signs(&ctx.multiplets);
        for (m_idx, m) in ctx.multiplets.iter().enumerate() {
            let fit = &m.data.fit;
            let win_s = format!("{:.3}-{:.3}", m.data.lo_ppm, m.data.hi_ppm);
            let mut seen_sg: Vec<usize> = Vec::new();
            let mut spin_parts: Vec<String> = Vec::new();
            for (i, s) in fit.fitted_system.spins.iter().enumerate() {
                if s.active && !s.fixed_shift {
                    if let Some(sg) = s.shift_group {
                        if seen_sg.contains(&sg) {
                            continue;
                        }
                        seen_sg.push(sg);
                        let sg_cnt = fit
                            .fitted_system
                            .spins
                            .iter()
                            .filter(|sp| sp.active && !sp.fixed_shift && sp.shift_group == Some(sg))
                            .count();
                        let base = s
                            .label
                            .rfind('#')
                            .filter(|&p| {
                                p > 0 && s.label[p + 1..].chars().all(|c| c.is_ascii_digit())
                            })
                            .map(|p| &s.label[..p])
                            .unwrap_or(&s.label);
                        let tag = if sg_cnt > 1 {
                            format!("{base}(x{sg_cnt})")
                        } else {
                            base.to_string()
                        };
                        let se_part = if let Some(se) = fit.param_std_errors.shift_se(i) {
                            let se_fmt = format_se_display_ppm(se);
                            if se_fmt.starts_with("< ") {
                                format!("(SE {se_fmt})")
                            } else if se_fmt == "n.i." {
                                "(n.i.)".to_string()
                            } else {
                                format!("+/-{se_fmt}")
                            }
                        } else {
                            "(n.i.)".to_string()
                        };
                        spin_parts.push(format!("{tag}:{:.3}{se_part}", s.shift_ppm));
                        continue;
                    }
                }
                let entry = if !s.active || s.fixed_shift {
                    format!("{}:{:.3}(fix)", s.label, s.shift_ppm)
                } else if let Some(se) = fit.param_std_errors.shift_se(i) {
                    let se_fmt = format_se_display_ppm(se);
                    if se_fmt.starts_with("< ") {
                        format!("{}:{:.3}(SE {se_fmt})", s.label, s.shift_ppm)
                    } else if se_fmt == "n.i." {
                        format!("{}:{:.3}(n.i.)", s.label, s.shift_ppm)
                    } else {
                        format!("{}:{:.3}+/-{se_fmt}", s.label, s.shift_ppm)
                    }
                } else {
                    format!("{}:{:.3}(n.i.)", s.label, s.shift_ppm)
                };
                spin_parts.push(entry);
            }
            let spins_s = spin_parts.join("\n");
            let grouped_c = fit.grouped_couplings();
            let rec_row = reconciled.get(m_idx);
            let mut any_reconciled = false;
            let mut has_neg_j = false;
            let j_list = if grouped_c.is_empty() {
                "-".to_string()
            } else {
                grouped_c
                    .iter()
                    .enumerate()
                    .map(|(idx, gc)| {
                        if gc.is_provisional {
                            format!("|J{}| = {:.2} (prov.)", idx + 1, gc.j_hz.abs())
                        } else {
                            let se_str = gc
                                .se_hz
                                .map(format_se_display_hz)
                                .unwrap_or_else(|| "n.i.".to_string());
                            let fmt_j = |core: String| -> String {
                                if se_str.starts_with("< ") {
                                    format!("{core} Hz (SE {se_str})")
                                } else {
                                    format!("{core}+/-{se_str}")
                                }
                            };
                            if gc.is_first_order {
                                format!(
                                    "{} [1st]",
                                    fmt_j(format!("|J{}|=|J| = {:.2}", idx + 1, gc.j_hz.abs()))
                                )
                            } else {
                                let rec_opt =
                                    rec_row.and_then(|r| r.get(idx)).and_then(|x| x.as_ref());
                                let (eff_st, eff_j, st_suffix) = if let Some(rec) = rec_opt {
                                    any_reconciled = true;
                                    (
                                        rec.status,
                                        gc.j_hz.abs().copysign(rec.effective_j_hz),
                                        format!(
                                            "\n[{} from {} delta-chi2={:.1}]",
                                            rec.status.short_label(),
                                            rec.source_label,
                                            rec.source_delta_chi2
                                        ),
                                    )
                                } else {
                                    (
                                        gc.sign_status,
                                        gc.j_hz,
                                        format!(" ({})", gc.sign_status.short_label()),
                                    )
                                };
                                if eff_st == CouplingSignStatus::Undetermined {
                                    format!(
                                        "{}: {}{st_suffix}",
                                        gc.label,
                                        fmt_j(format!("|J| = {:.2}", eff_j.abs())),
                                    )
                                } else {
                                    if eff_j < 0.0 {
                                        has_neg_j = true;
                                    }
                                    format!(
                                        "{}: {}{st_suffix}",
                                        gc.label,
                                        fmt_j(format!("{:+.2}", eff_j)),
                                    )
                                }
                            }
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            let conv_note = if any_reconciled
                && fit
                    .sign_convention_note
                    .to_ascii_lowercase()
                    .contains("undetermined")
            {
                "Local fit |J| only; sign reconciled from reciprocal multiplet fit"
            } else {
                fit.sign_convention_note.as_str()
            };
            let mut j_s = if conv_note.trim().is_empty() {
                j_list
            } else {
                format!("{j_list}\n{conv_note}")
            };
            if let Some(fixed_line) = format_fixed_background_couplings(&fit.fitted_system) {
                j_s.push('\n');
                if let Some(rest) = fixed_line.strip_prefix("Fixed background J (not fitted): ") {
                    j_s.push_str("Fixed background J (not fitted):\n");
                    j_s.push_str(rest);
                } else {
                    j_s.push_str(&fixed_line);
                }
            }
            if !m.data.reciprocity_warnings.is_empty() {
                j_s.push_str(&format!(
                    "\nReciprocity mismatch: {}",
                    m.data.reciprocity_warnings.join("; ")
                ));
            }
            let qual_s = if let Some(r) = m.data.rms_over_sigma {
                format!("{:.3} {:.1e} ({r:.2}x)", fit.r_squared, fit.rms_residual)
            } else {
                format!("{:.4} / {:.1e}", fit.r_squared, fit.rms_residual)
            };
            let atom_s = if m.atom_indices.is_empty() {
                "-".to_string()
            } else {
                m.atom_indices
                    .iter()
                    .map(|a| format!("#{}", a + 1))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let j_col = if has_neg_j {
                RgbaColor::rgb(0xB9, 0x1C, 0x1C)
            } else {
                INK_PRIMARY
            };
            tb.draw_multiline_table_row(
                &cols,
                &[
                    (&m.data.label, INK_PRIMARY, true),
                    (&win_s, INK_MUTED, false),
                    (&spins_s, INK_PRIMARY, false),
                    (&j_s, j_col, has_neg_j),
                    (&qual_s, INK_MUTED, false),
                    (&atom_s, INK_PRIMARY, false),
                    (m.badge.label(), m.badge.color_rgb(), true),
                ],
                Some(&cols),
            );
        }
        tb.cursor_y += 6.0;
    }

    // 2. Evidence Links Table
    tb.section_title(
        "2. Cross-Spectrum Evidence Links",
        RgbaColor::rgb(0x05, 0x96, 0x69),
    );
    if ctx.link_meta.is_empty() {
        tb.ensure_space(16.0);
        tb.canvas.draw_text(
            tb.margin + 8.0,
            tb.cursor_y + 10.0,
            "No direct EvidenceGraph assignment links present.",
            7.8,
            false,
            true,
            INK_MUTED,
        );
        tb.cursor_y += 18.0;
    } else {
        let cols = [
            ("Link ID", cw * 0.14),
            ("Resonance", cw * 0.19),
            ("Shift", cw * 0.08),
            ("Target (Atoms)", cw * 0.21),
            ("Status", cw * 0.12),
            ("Conf", cw * 0.06),
            ("Rationale", cw * 0.20),
        ];
        tb.draw_table_header(&cols);
        for l in &ctx.link_meta {
            let sh = l
                .shift_ppm
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "-".to_string());
            let tgt = if l.atom_indices.is_empty() {
                l.target_label.clone()
            } else {
                format!(
                    "{} ({})",
                    l.target_label,
                    l.atom_indices
                        .iter()
                        .map(|a| format!("#{}", a + 1))
                        .collect::<Vec<_>>()
                        .join(",")
                )
            };
            let conf = format!("{:.0}%", l.confidence * 100.0);
            tb.draw_table_row(
                &cols,
                &[
                    (&l.id, INK_MUTED, false),
                    (&l.resonance_label, INK_PRIMARY, false),
                    (&sh, INK_PRIMARY, false),
                    (&tgt, INK_PRIMARY, true),
                    (l.badge.label(), l.badge.color_rgb(), true),
                    (&conf, INK_MUTED, false),
                    (&l.rationale, INK_MUTED, false),
                ],
                Some(&cols),
            );
        }
        tb.cursor_y += 6.0;
    }

    // 3. Swap-Set Alternatives Warning Section
    tb.section_title(
        "3. Ambiguous & Mutually Exclusive Swap-Set Alternatives",
        RgbaColor::rgb(0x7C, 0x3A, 0xED),
    );
    if input.evidence.alternative_sets.is_empty() {
        tb.ensure_space(16.0);
        tb.canvas.draw_text(
            tb.margin + 8.0,
            tb.cursor_y + 10.0,
            "No mutually exclusive swap-set alternatives active.",
            7.8,
            false,
            true,
            INK_MUTED,
        );
        tb.cursor_y += 18.0;
    } else {
        for alt in &input.evidence.alternative_sets {
            let card_h = 18.0 + (alt.candidates.len() as f64) * 13.0 + 4.0;
            tb.ensure_space(card_h + 6.0);
            tb.canvas.fill_and_stroke_rect(
                tb.margin,
                tb.cursor_y,
                cw,
                card_h,
                0.6,
                RgbaColor::rgb(0xFA, 0xF5, 0xFF),
                RgbaColor::rgb(0x7C, 0x3A, 0xED),
            );
            tb.canvas.draw_text(
                tb.margin + 8.0,
                tb.cursor_y + 11.5,
                &truncate_to_width(
                    &format!("[SWAP SET] {} ({})", alt.label, alt.id),
                    cw - 16.0,
                    8.0,
                ),
                8.0,
                true,
                false,
                RgbaColor::rgb(0x5B, 0x21, 0xB6),
            );
            let mut cy = tb.cursor_y + 23.0;
            for cand in &alt.candidates {
                let ptxt: Vec<String> = cand
                    .pairings
                    .iter()
                    .map(|p| format!("{}<->{}", p.resonance_id, p.target_id))
                    .collect();
                let prob = cand
                    .posterior_prob
                    .map(|p| format!(" p={:.1}%", p * 100.0))
                    .unwrap_or_default();
                let line = format!(
                    "  * {}{}: {}  ({})",
                    cand.candidate_id,
                    prob,
                    ptxt.join(", "),
                    cand.note
                );
                tb.canvas.draw_text(
                    tb.margin + 8.0,
                    cy,
                    &truncate_to_width(&line, cw - 16.0, 7.2),
                    7.2,
                    false,
                    false,
                    INK_PRIMARY,
                );
                cy += 13.0;
            }
            tb.cursor_y += card_h + 6.0;
        }
    }

    // 4. Referencing Audit
    tb.section_title(
        "4. Chemical-Shift Referencing Audit",
        RgbaColor::rgb(0x33, 0x41, 0x55),
    );
    if ctx.referencing.is_empty() {
        tb.ensure_space(16.0);
        tb.canvas.draw_text(
            tb.margin + 8.0,
            tb.cursor_y + 10.0,
            "No chemical-shift referencing audit records provided.",
            7.8,
            false,
            true,
            RgbaColor::rgb(0xB4, 0x53, 0x09),
        );
        tb.cursor_y += 18.0;
    } else {
        let cols = [
            ("Spectrum / Obs", cw * 0.24),
            ("Nucleus", cw * 0.10),
            ("Reference Compound", cw * 0.22),
            ("F2 Offset", cw * 0.10),
            ("F1 Offset", cw * 0.10),
            ("Status", cw * 0.10),
            ("Notes", cw * 0.14),
        ];
        tb.draw_table_header(&cols);
        for rf in &ctx.referencing {
            let f2 = format!("{:+.4}", rf.f2_offset_ppm);
            let f1 = rf
                .f1_offset_ppm
                .map(|v| format!("{v:+.4}"))
                .unwrap_or_else(|| "-".to_string());
            let (st, st_col) = if rf.verified {
                ("VERIFIED", RgbaColor::rgb(0x05, 0x96, 0x69))
            } else {
                ("UNVERIFIED", RgbaColor::rgb(0xD9, 0x77, 0x06))
            };
            tb.draw_table_row(
                &cols,
                &[
                    (&rf.spectrum_label, INK_PRIMARY, true),
                    (&rf.nucleus, INK_MUTED, false),
                    (&rf.reference_compound, INK_PRIMARY, false),
                    (&f2, INK_PRIMARY, false),
                    (&f1, INK_MUTED, false),
                    (st, st_col, true),
                    (&rf.notes, INK_MUTED, false),
                ],
                Some(&cols),
            );
        }
        tb.cursor_y += 6.0;
    }

    // 5. Unassigned Residual Warnings & Unassigned Observations
    tb.section_title(
        "5. Unassigned Residual Windows & Unassigned Observations",
        RgbaColor::rgb(0xDC, 0x26, 0x26),
    );
    if input.unassigned_residuals.is_empty() && ctx.unassigned_obs_ids.is_empty() {
        tb.ensure_space(16.0);
        tb.canvas.draw_text(
            tb.margin + 8.0,
            tb.cursor_y + 10.0,
            "Zero unassigned residual windows or unassigned EvidenceGraph observations.",
            7.8,
            false,
            true,
            RgbaColor::rgb(0x05, 0x96, 0x69),
        );
        tb.cursor_y += 16.0;
    } else {
        if !input.unassigned_residuals.is_empty() {
            let cols = [
                ("Window ID", cw * 0.14),
                ("Experiment", cw * 0.16),
                ("Range (ppm)", cw * 0.14),
                ("RMS", cw * 0.10),
                ("Max |Res|", cw * 0.10),
                ("Class", cw * 0.14),
                ("Notes", cw * 0.22),
            ];
            tb.draw_table_header(&cols);
            for win in &input.unassigned_residuals {
                let rng_s = format!("{:.3}-{:.3}", win.lo_ppm, win.hi_ppm);
                let rms_s = format!("{:.2e}", win.rms_residual);
                let max_s = format!("{:.2e}", win.max_abs_residual);
                let cls_s = win.classification.as_deref().unwrap_or("unassigned");
                tb.draw_table_row(
                    &cols,
                    &[
                        (&win.id, RgbaColor::rgb(0xB4, 0x53, 0x09), true),
                        (&win.experiment_label, INK_PRIMARY, false),
                        (&rng_s, INK_PRIMARY, false),
                        (&rms_s, INK_MUTED, false),
                        (&max_s, RgbaColor::rgb(0xDC, 0x26, 0x26), true),
                        (cls_s, RgbaColor::rgb(0xD9, 0x77, 0x06), true),
                        (&win.notes, INK_MUTED, false),
                    ],
                    Some(&cols),
                );
            }
        }
        if !ctx.unassigned_obs_ids.is_empty() {
            tb.ensure_space(18.0);
            let msg = format!(
                "Unassigned EvidenceGraph Observations: {}",
                ctx.unassigned_obs_ids.join(", ")
            );
            tb.canvas.draw_text(
                tb.margin + 4.0,
                tb.cursor_y + 11.0,
                &truncate_to_width(&msg, cw - 8.0, 7.5),
                7.5,
                true,
                false,
                RgbaColor::rgb(0xB4, 0x53, 0x09),
            );
            tb.cursor_y += 15.0;
        }
    }

    let has_both_6 =
        !input.fit_residual_windows.is_empty() && !input.solvent_reference_windows.is_empty();
    if !input.fit_residual_windows.is_empty() {
        let title_6a = if has_both_6 {
            "6a. Fit-Residual Windows (Fit-Quality Diagnostics)"
        } else {
            "6. Fit-Residual Windows (Fit-Quality Diagnostics)"
        };
        tb.cursor_y += 6.0;
        tb.section_title(title_6a, RgbaColor::rgb(0x02, 0x84, 0xC7));
        let cols = [
            ("Window ID", cw * 0.14),
            ("Experiment", cw * 0.16),
            ("Range (ppm)", cw * 0.14),
            ("RMS", cw * 0.10),
            ("Max |Res|", cw * 0.10),
            ("Class", cw * 0.14),
            ("Notes", cw * 0.22),
        ];
        tb.draw_table_header(&cols);
        for win in &input.fit_residual_windows {
            let rng_s = format!("{:.3}-{:.3}", win.lo_ppm, win.hi_ppm);
            let rms_s = format!("{:.2e}", win.rms_residual);
            let max_s = format!("{:.2e}", win.max_abs_residual);
            let cls_s = win.classification.as_deref().unwrap_or("fit_residual");
            tb.draw_table_row(
                &cols,
                &[
                    (&win.id, RgbaColor::rgb(0x02, 0x84, 0xC7), true),
                    (&win.experiment_label, INK_PRIMARY, false),
                    (&rng_s, INK_PRIMARY, false),
                    (&rms_s, INK_MUTED, false),
                    (&max_s, INK_PRIMARY, false),
                    (cls_s, RgbaColor::rgb(0x02, 0x84, 0xC7), true),
                    (&win.notes, INK_MUTED, false),
                ],
                Some(&cols),
            );
        }
    }
    if !input.solvent_reference_windows.is_empty() {
        let title_6b = if has_both_6 {
            "6b. Solvent & Reference Peaks"
        } else {
            "6. Solvent & Reference Peaks"
        };
        tb.cursor_y += 6.0;
        tb.section_title(title_6b, RgbaColor::rgb(0x47, 0x55, 0x69));
        let cols = [
            ("Window ID", cw * 0.14),
            ("Experiment", cw * 0.16),
            ("Range (ppm)", cw * 0.14),
            ("RMS", cw * 0.10),
            ("Max |Res|", cw * 0.10),
            ("Class", cw * 0.14),
            ("Notes", cw * 0.22),
        ];
        tb.draw_table_header(&cols);
        for win in &input.solvent_reference_windows {
            let rng_s = format!("{:.3}-{:.3}", win.lo_ppm, win.hi_ppm);
            let rms_s = format!("{:.2e}", win.rms_residual);
            let max_s = format!("{:.2e}", win.max_abs_residual);
            let cls_s = win.classification.as_deref().unwrap_or("solvent_reference");
            tb.draw_table_row(
                &cols,
                &[
                    (&win.id, INK_PRIMARY, true),
                    (&win.experiment_label, INK_PRIMARY, false),
                    (&rng_s, INK_PRIMARY, false),
                    (&rms_s, INK_MUTED, false),
                    (&max_s, INK_PRIMARY, false),
                    (cls_s, INK_MUTED, true),
                    (&win.notes, INK_MUTED, false),
                ],
                Some(&cols),
            );
        }
    }
}

// ============================================================================
// 9. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csp::quadratic_tight_binding_csp;
    use crate::spectrum::AxisPpm;

    fn make_synthetic_2d_gaussian_spectrum() -> Spectrum2D {
        let nx = 64usize;
        let ny = 64usize;
        let axis_x = AxisPpm::from_bounds("1H", nx, 9.5, 7.0, 600.0);
        let axis_y = AxisPpm::from_bounds("15N", ny, 130.0, 110.0, 60.81);
        let mut data = vec![0.0_f32; nx * ny];
        for iy in 0..ny {
            let n_ppm = axis_y.index_to_ppm(iy as f64);
            for ix in 0..nx {
                let h_ppm = axis_x.index_to_ppm(ix as f64);
                // Positive backbone peak at (8.40, 120.0)
                let dh1 = (h_ppm - 8.40) / 0.06;
                let dn1 = (n_ppm - 120.0) / 0.55;
                let g_pos = 1000.0 * (-0.5 * (dh1 * dh1 + dn1 * dn1)).exp();
                // Negative aliased peak at (7.65, 115.0)
                let dh2 = (h_ppm - 7.65) / 0.06;
                let dn2 = (n_ppm - 115.0) / 0.55;
                let g_neg = -650.0 * (-0.5 * (dh2 * dh2 + dn2 * dn2)).exp();
                data[iy * nx + ix] = (g_pos + g_neg) as f32;
            }
        }
        Spectrum2D {
            name: "synthetic_hsqc".to_string(),
            axis_x,
            axis_y,
            data,
        }
    }

    fn verify_pdf_14_structure(pdf: &[u8], expected_pages: usize) {
        assert!(pdf.starts_with(b"%PDF-1.4\n"), "missing %PDF-1.4 header");
        let text = String::from_utf8_lossy(pdf);
        assert!(text.ends_with("%%EOF\n"), "missing trailing %%EOF");
        let pages_tag = format!("/Count {expected_pages} >>");
        assert!(
            text.contains(&pages_tag),
            "expected `{pages_tag}` in PDF catalog"
        );

        let startxref_pos = text.rfind("startxref\n").expect("startxref marker");
        let after = &text[startxref_pos + "startxref\n".len()..];
        let xref_off: usize = after
            .lines()
            .next()
            .expect("xref offset line")
            .trim()
            .parse()
            .expect("numeric xref offset");
        assert!(
            pdf[xref_off..].starts_with(b"xref\n"),
            "startxref offset {xref_off} does not point to `xref\\n`"
        );

        let xref_section = std::str::from_utf8(&pdf[xref_off..])
            .expect("PDF xref/trailer tail must be valid ASCII");
        let mut lines = xref_section.lines();
        assert_eq!(lines.next(), Some("xref"));
        let header = lines.next().expect("xref range header");
        let parts: Vec<&str> = header.split_whitespace().collect();
        assert_eq!(parts[0], "0");
        let total_objs: usize = parts[1].parse().expect("object count");
        assert_eq!(total_objs, 1 + 6 + 2 * expected_pages);

        let free_line = lines.next().expect("obj 0 free entry");
        assert_eq!(free_line, "0000000000 65535 f ");
        for obj_id in 1..total_objs {
            let entry = lines.next().expect("xref object entry");
            assert_eq!(entry.len(), 19, "xref entry + LF must equal 20 bytes");
            let off_str = entry.split_whitespace().next().expect("offset field");
            assert_eq!(off_str.len(), 10, "xref offset must be 10 digits");
            let off: usize = off_str.parse().expect("valid byte offset");
            let expected_prefix = format!("{obj_id} 0 obj\n");
            assert!(
                pdf[off..].starts_with(expected_prefix.as_bytes()),
                "xref entry {obj_id} at {off} does not start with `{expected_prefix}`"
            );
        }
        assert_eq!(lines.next(), Some("trailer"));
    }

    #[test]
    fn test_marching_squares_chained_contours_and_nan_safety() {
        let mut spec = make_synthetic_2d_gaussian_spectrum();
        // Inject a NaN sample far from the peak and verify NaN-safety.
        let nx = spec.nx();
        spec.data[2 * nx + 2] = f32::NAN;

        let view_desc = ContourViewBox::new(9.5, 7.0, 130.0, 110.0);
        let pos_polys = extract_contour_polylines(&spec, view_desc, 300.0, [0.0, 0.0]);
        assert!(
            !pos_polys.is_empty(),
            "expected positive contour polylines around (8.40, 120.0)"
        );
        // Chained closed contour around peak center should contain > 8 vertices and close cleanly.
        let main_loop = pos_polys
            .iter()
            .max_by_key(|p| p.len())
            .expect("longest contour loop");
        assert!(
            main_loop.len() >= 10,
            "expected chained continuous polyline with >= 10 vertices, got {}",
            main_loop.len()
        );
        assert_eq!(
            main_loop.first(),
            main_loop.last(),
            "expected closed isoline loop around interior Gaussian peak"
        );
        let mean_h = main_loop.iter().map(|p| p[0]).sum::<f64>() / (main_loop.len() as f64);
        let mean_n = main_loop.iter().map(|p| p[1]).sum::<f64>() / (main_loop.len() as f64);
        assert!(
            (mean_h - 8.40).abs() < 0.08,
            "unexpected contour center H: {mean_h}"
        );
        assert!(
            (mean_n - 120.0).abs() < 0.6,
            "unexpected contour center N: {mean_n}"
        );

        // Negative contours around (7.65, 115.0)
        let neg_polys = extract_contour_polylines(&spec, view_desc, -200.0, [0.02, -0.3]);
        assert!(!neg_polys.is_empty(), "expected negative contour polylines");
        let nudged_loop = &neg_polys[0];
        let nh = nudged_loop.iter().map(|p| p[0]).sum::<f64>() / (nudged_loop.len() as f64);
        let nn = nudged_loop.iter().map(|p| p[1]).sum::<f64>() / (nudged_loop.len() as f64);
        assert!((nh - 7.67).abs() < 0.1, "expected nudged H ~7.67, got {nh}");
        assert!(
            (nn - 114.7).abs() < 0.8,
            "expected nudged N ~114.7, got {nn}"
        );
    }

    #[test]
    fn test_overlay_2d_pdf_clip_legend_and_callouts() {
        let apo = make_synthetic_2d_gaussian_spectrum();
        let mut bound = make_synthetic_2d_gaussian_spectrum();
        for v in &mut bound.data {
            *v *= 0.75;
        }
        let mut layer0 = OverlayLayerPdf::new(&apo, "Apo 15N-HSQC\n[P]=100 uM", 180.0, 0);
        layer0.num_levels = 5;
        let mut layer1 = OverlayLayerPdf::new(&bound, "Bound 15N-HSQC [L]=200 uM", 180.0, 1);
        layer1.ppm_nudge = [0.04, -0.4];
        layer1.num_levels = 4;

        let mut ov_spec = OverlayPdfSpec::new(
            "2D 1H-15N Overlay",
            ContourViewBox::from_spectrum(&apo),
            vec![layer0, layer1],
        );
        ov_spec.subtitle = Some("Synthetic Gaussian test spectrum".to_string());
        ov_spec
            .peaks
            .push(PeakAnnotation2D::new("A29", 8.40, 120.0));
        let mut offset_pk = PeakAnnotation2D::new("G44", 7.65, 115.0);
        offset_pk.label_offset_pt = Some([22.0, -18.0]);
        ov_spec.peaks.push(offset_pk);
        ov_spec.crosshairs.push(Crosshair2D {
            h_ppm: 8.40,
            n_ppm: 120.0,
            label: Some("Ref".to_string()),
            color: RgbaColor::rgb(0x47, 0x55, 0x69),
            full_span: true,
        });

        let pdf = render_overlay_2d_pdf(&ov_spec);
        verify_pdf_14_structure(&pdf, 1);

        let pdf_text = String::from_utf8_lossy(&pdf);
        assert!(
            pdf_text.contains("re W n"),
            "expected PDF clipping rect `W n`"
        );
        assert!(
            pdf_text.contains("[2.60 1.70] 0 d"),
            "expected dashed negative contour style"
        );
        assert!(pdf_text.contains(r"1H \(ppm\)"), "expected 1H axis label");
        assert!(pdf_text.contains(r"15N \(ppm\)"), "expected 15N axis label");
        assert!(
            pdf_text.contains("Apo 15N-HSQC"),
            "expected Bruker-style legend title"
        );
        assert!(pdf_text.contains("A29"), "expected peak label A29");
        assert!(pdf_text.contains("G44"), "expected callout peak label G44");
    }

    #[test]
    fn test_zoom_strip_grid_pdf_and_pagination() {
        let apo = make_synthetic_2d_gaussian_spectrum();
        let bound = make_synthetic_2d_gaussian_spectrum();
        let l0 = ZoomConditionLayer::new(&apo, "Apo", 180.0, 0);
        let l1 = ZoomConditionLayer::new(&bound, "+Ligand", 180.0, 1);

        let panels: Vec<ZoomPanelSpec> = (1..=5)
            .map(|idx| ZoomPanelSpec {
                title: format!("Res{idx}"),
                subtitle: Some("HSQC".to_string()),
                view: ContourViewBox::around_point(8.40, 120.0, 0.25, 2.0, true),
                apo_h_ppm: 8.40,
                apo_n_ppm: 120.0,
                bound_peak_ppm: Some([8.34, 119.4]),
                retention_pct: Some(45.2),
                csp_ppm: Some(0.084),
                low_snr: idx == 5,
            })
            .collect();

        // 2x2 grid -> 5 panels must spill cleanly onto 2 PDF pages!
        let grid_spec = ZoomGridPdfSpec::new("Titration Zoom Grid", vec![l0, l1], panels, 2, 2);
        let pdf = render_zoom_strip_grid_pdf(&grid_spec);
        verify_pdf_14_structure(&pdf, 2);

        let pdf_text = String::from_utf8_lossy(&pdf);
        assert!(pdf_text.contains("Ret 45.2%"));
        assert!(pdf_text.contains("CSP 0.084 ppm"));
        assert!(pdf_text.contains("low SNR"));
    }

    #[test]
    fn test_summary_figure_multipage_pdf_and_colormap() {
        assert_eq!(
            sample_csp_linear_gray_yl_or_rd(0.0),
            RgbaColor::rgb(0xE2, 0xE8, 0xF0)
        );
        assert_eq!(
            sample_csp_linear_gray_yl_or_rd(0.5),
            RgbaColor::rgb(0xF5, 0x9E, 0x0B)
        );
        assert_eq!(
            sample_csp_linear_gray_yl_or_rd(1.0),
            RgbaColor::rgb(0xB9, 0x1C, 0x1C)
        );

        let residues: Vec<ResidueBarDatum> = (1..=20)
            .map(|seq| ResidueBarDatum {
                seq_id: seq,
                label: format!("R{seq}"),
                csp_ppm: if seq == 8 || seq == 14 {
                    0.21
                } else {
                    0.02 + (seq as f64) * 0.003
                },
                retention_pct: Some(if seq == 8 { 32.0 } else { 95.0 }),
                low_snr: seq == 3,
                highlighted: seq == 8 || seq == 14,
            })
            .collect();

        let l_vals = [0.0, 20.0, 45.0, 80.0, 140.0, 220.0];
        let kd_plots: Vec<IsothermCurveSeries> = (1..=5)
            .map(|k| {
                let dmax = 0.15 + (k as f64) * 0.03;
                let pts = l_vals
                    .iter()
                    .map(|&l| [l, quadratic_tight_binding_csp(dmax, 50.0, l, 6.5)])
                    .collect();
                IsothermCurveSeries {
                    label: format!("Res{}", k * 4),
                    color: PUBLICATION_OVERLAY_PALETTES[k % PUBLICATION_OVERLAY_PALETTES.len()].0,
                    points: pts,
                    protein_conc_um: 50.0,
                    kd_um: 6.5,
                    kd_err_um: Some(0.8),
                    amplitude: dmax,
                    r_squared: 0.996,
                    fitted_curve: Vec::new(),
                    x_axis_label: None,
                    y_axis_label: None,
                }
            })
            .collect();

        let summary = SummaryFigurePdfSpec {
            title: "Synthetic Ligand Titration Summary".to_string(),
            subtitle: Some("2D HSQC CSP + Quadratic 1:1 Kd".to_string()),
            residues,
            csp_cap_ppm: 0.25,
            bar_y_label: "CSP (ppm)".to_string(),
            show_retention_panel: true,
            thresholds: vec![ThresholdLineSpec {
                value: 0.08,
                label: "2-sigma".to_string(),
                color: RgbaColor::rgb(0xDC, 0x26, 0x26),
                dashed: true,
            }],
            kd_plots,
            kd_global_summary: Some("Global Kd = 6.5 ± 0.8 µM".to_string()),
            max_kd_panels_per_page: 3, // Forces 5 Kd curves onto 2 summary pages!
            ..SummaryFigurePdfSpec::default()
        };

        let pdf = render_csp_kd_summary_pdf(&summary);
        verify_pdf_14_structure(&pdf, 2);

        let pdf_text = String::from_utf8_lossy(&pdf);
        assert!(pdf_text.contains("0.25 ppm"), "expected colorbar cap label");
        assert!(pdf_text.contains("2-sigma"), "expected threshold label");
        assert!(pdf_text.contains("Kd = 6.50"), "expected Kd legend");

        // Also test combined `render_multi_page_pdf` across Overlay + ZoomGrid + Summary
        let spec2d = make_synthetic_2d_gaussian_spectrum();
        let ov = OverlayPdfSpec::new(
            "Overlay Page",
            ContourViewBox::from_spectrum(&spec2d),
            vec![OverlayLayerPdf::new(&spec2d, "Apo", 180.0, 0)],
        );
        let zg = ZoomGridPdfSpec::new(
            "Zoom Page",
            vec![ZoomConditionLayer::new(&spec2d, "Apo", 180.0, 0)],
            vec![ZoomPanelSpec {
                title: "P1".to_string(),
                subtitle: None,
                view: ContourViewBox::around_point(8.40, 120.0, 0.25, 2.0, true),
                apo_h_ppm: 8.40,
                apo_n_ppm: 120.0,
                bound_peak_ppm: None,
                retention_pct: Some(100.0),
                csp_ppm: Some(0.0),
                low_snr: false,
            }],
            1,
            1,
        );
        let multi = render_multi_page_pdf(&[
            PdfFigurePage::Overlay2D(ov),
            PdfFigurePage::ZoomStripGrid(zg),
            PdfFigurePage::Summary(summary),
        ]);
        verify_pdf_14_structure(&multi, 4);
    }

    #[test]
    fn test_format_pymol_csp_script() {
        let pml_spec = PyMolCspSpec {
            structure_path: "models/synthetic_complex.cif".to_string(),
            object_name: "target_domain".to_string(),
            csp_cap_ppm: 0.30,
            residues: vec![
                PyMolResidueCsp {
                    chain: "A".to_string(),
                    seq_id: 12,
                    res_name: "ALA".to_string(),
                    csp_ppm: 0.045,
                },
                PyMolResidueCsp {
                    chain: "A".to_string(),
                    seq_id: 44,
                    res_name: "ILE".to_string(),
                    csp_ppm: 0.275,
                },
            ],
            hotspots: vec![PyMolHotspotResidue {
                chain: "A".to_string(),
                seq_id: 44,
                label: "I44".to_string(),
            }],
            show_hotspot_sticks: true,
            show_surface: false,
            surface_transparency: 0.5,
            bg_color: "white".to_string(),
            ray_png_out: Some("fig_3d.png".to_string()),
        };

        let pml = format_pymol_csp_script(&pml_spec);
        assert!(pml.contains("load models/synthetic_complex.cif, target_domain"));
        assert!(pml.contains("set cartoon_putty_transform, 0, target_domain"));
        assert!(pml.contains("alter (target_domain and chain A and resi 44), b=0.275000"));
        assert!(pml.contains("spectrum b, 0xe2e8f0 0xfef08a 0xf59e0b 0xea580c 0xb91c1c"));
        assert!(pml.contains("minimum=0.0000, maximum=0.3000"));
        assert!(pml.contains("label (target_domain and chain A and resi 44 and name CA), \"I44\""));
        assert!(pml.contains("png fig_3d.png, width=2400, height=1800, dpi=300, ray=1"));
    }

    #[test]
    fn test_axis_orientations_and_empty_inputs() {
        let spec = make_synthetic_2d_gaussian_spectrum();
        let view_asc = ContourViewBox::from_spectrum_y_ascending(&spec);
        let view_desc = ContourViewBox::from_spectrum(&spec);
        assert!(view_asc.y_top_ppm < view_asc.y_bottom_ppm);
        assert!(view_desc.y_top_ppm > view_desc.y_bottom_ppm);
        let p_asc = extract_contour_polylines(&spec, view_asc, 300.0, [0.0, 0.0]);
        let p_desc = extract_contour_polylines(&spec, view_desc, 300.0, [0.0, 0.0]);
        assert_eq!(p_asc.len(), p_desc.len());

        // Empty-view / disjoint-view safety
        let disjoint = ContourViewBox::new(3.0, 1.0, 90.0, 80.0);
        assert!(extract_contour_polylines(&spec, disjoint, 100.0, [0.0, 0.0]).is_empty());

        verify_pdf_14_structure(&assemble_multi_page_pdf(&[]), 1);
        verify_pdf_14_structure(
            &render_overlay_2d_pdf(&OverlayPdfSpec::new("Empty", view_asc, vec![])),
            1,
        );
        verify_pdf_14_structure(
            &render_zoom_strip_grid_pdf(&ZoomGridPdfSpec::new("Empty", vec![], vec![], 2, 2)),
            1,
        );
        verify_pdf_14_structure(
            &render_csp_kd_summary_pdf(&SummaryFigurePdfSpec::default()),
            1,
        );
    }
}
