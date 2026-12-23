//! Clean-room 1D spectroscopy & JCAMP-DX reader/writer, Bruker 1D reader,
//! residual solvent references, synthetic 1D NMR spectrum generator, and
//! peak/multiplet picking.
//!
//! Provenance (open standards and peer-reviewed literature):
//! - JCAMP-DX v4.24/v5.0 specification (McDonald & Wilks, *Appl. Spectrosc.* 1988,
//!   42, 151–162; Davies & Lampen, *Appl. Spectrosc.* 1993, 47, 1093–1099;
//!   Lampen et al., *Pure Appl. Chem.* 1999, 71, 1549–1556).
//! - Residual NMR solvent chemical shifts: Fulmer et al., *Organometallics* 2010,
//!   29(9), 2176–2179.
//! - Peak picking, multiplet clustering, pseudo-Voigt synthesis, and Bruker 1D
//!   `procs`/`1r` decoding: original clean-room implementation.

use crate::chem_analyt::nmr_predict::{NmrNucleus, NmrPrediction};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const MAX_JCAMP_POINTS: usize = 1 << 21;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpectrumKind {
    Nmr,
    Ir,
    Uv,
    Ms,
    Other,
}

impl SpectrumKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SpectrumKind::Nmr => "NMR",
            SpectrumKind::Ir => "IR",
            SpectrumKind::Uv => "UV",
            SpectrumKind::Ms => "MS",
            SpectrumKind::Other => "OTHER",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spectrum1d {
    pub title: String,
    pub kind: SpectrumKind,
    pub nucleus: Option<String>,
    pub mhz: Option<f64>,
    pub solvent: Option<String>,
    pub x_unit: String,
    pub y_unit: String,
    pub first_x: f64,
    pub last_x: f64,
    pub y: Vec<f64>,
    pub xs: Option<Vec<f64>>,
    pub sticks: bool,
    pub peaks: Option<Vec<(f64, f64)>>,
    pub integral: Option<Vec<f64>>,
}

impl Spectrum1d {
    pub fn x_at(&self, idx: usize) -> f64 {
        if let Some(xs) = &self.xs {
            if let Some(&x) = xs.get(idx) {
                return x;
            }
        }
        let n = self.y.len();
        if n <= 1 {
            return self.first_x;
        }
        let t = idx as f64 / (n - 1) as f64;
        self.first_x + t * (self.last_x - self.first_x)
    }

    pub fn x_axis(&self) -> Vec<f64> {
        if let Some(xs) = &self.xs {
            return xs.clone();
        }
        (0..self.y.len()).map(|i| self.x_at(i)).collect()
    }

    pub fn integrate_region(&self, x_a: f64, x_b: f64) -> f64 {
        if self.y.is_empty() {
            return 0.0;
        }
        let lo = x_a.min(x_b);
        let hi = x_a.max(x_b);
        if self.sticks {
            let mut sum = 0.0;
            for i in 0..self.y.len() {
                let x = self.x_at(i);
                if x >= lo && x <= hi {
                    sum += self.y[i];
                }
            }
            return sum;
        }
        let n = self.y.len();
        if n < 2 {
            return 0.0;
        }
        let mut area = 0.0;
        for i in 0..(n - 1) {
            let x0 = self.x_at(i);
            let x1 = self.x_at(i + 1);
            let seg_lo = x0.min(x1);
            let seg_hi = x0.max(x1);
            if seg_hi < lo || seg_lo > hi {
                continue;
            }
            let a = seg_lo.max(lo);
            let b = seg_hi.min(hi);
            let span = (seg_hi - seg_lo).abs();
            if span < 1e-15 {
                continue;
            }
            let (y_lo, y_hi) = if x0 <= x1 {
                (self.y[i], self.y[i + 1])
            } else {
                (self.y[i + 1], self.y[i])
            };
            let ta = (a - seg_lo) / span;
            let tb = (b - seg_lo) / span;
            let ya = y_lo + ta * (y_hi - y_lo);
            let yb = y_lo + tb * (y_hi - y_lo);
            area += 0.5 * (ya + yb) * (b - a);
        }
        area
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Synthesize1dOptions {
    pub mhz_1h: f64,
    pub n_points: usize,
    pub fwhm_hz: f64,
    pub broad_fwhm_hz: f64,
    pub gaussian_fraction: f64,
    pub ppm_window: Option<(f64, f64)>,
    pub include_solvent_peaks: bool,
    pub title: String,
}

impl Default for Synthesize1dOptions {
    fn default() -> Self {
        Self {
            mhz_1h: 500.0,
            n_points: 16384,
            fwhm_hz: 1.5,
            broad_fwhm_hz: 18.0,
            gaussian_fraction: 0.25,
            ppm_window: None,
            include_solvent_peaks: true,
            title: "Simulated 1D NMR".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualSolventPeak {
    pub name: String,
    pub center_ppm: f64,
    pub lines: Vec<(f64, f64)>,
    pub broad: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Picked1dPeak {
    pub x_ppm: f64,
    pub intensity: f64,
    pub index: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Picked1dMultiplet {
    pub center_ppm: f64,
    pub span_ppm: (f64, f64),
    pub peaks: Vec<Picked1dPeak>,
    pub area: f64,
    pub normalized_integral: f64,
    pub estimated_multiplicity: String,
    pub estimated_j_hz: Option<f64>,
}

fn normalize_unicode_subscripts(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '₀' | '⁰' => '0',
            '₁' | '¹' => '1',
            '₂' | '²' => '2',
            '₃' | '³' => '3',
            '₄' | '⁴' => '4',
            '₅' | '⁵' => '5',
            '₆' | '⁶' => '6',
            '₇' | '⁷' => '7',
            '₈' | '⁸' => '8',
            '₉' | '⁹' => '9',
            _ => c,
        })
        .collect()
}

pub fn canonical_solvent_name(raw: &str) -> Option<String> {
    let norm = normalize_unicode_subscripts(raw);
    let key: String = norm
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let canon = match key.as_str() {
        "cdcl3" | "chloroform" | "chloroformd" | "chloroformd1" | "chcl3" => "CDCl3",
        "dmso" | "dmsod6" | "dimethylsulfoxide" | "dimethylsulfoxided6" => "DMSO-d6",
        "cd3od" | "cd4o" | "meod" | "meodd4" | "methanold4" | "methanold" => "CD3OD",
        "d2o" | "deuteriumoxide" | "heavywater" | "deuteratedwater" | "2h2o" | "waterd2" => "D2O",
        "acetone" | "acetoned6" | "cd3cocd3" | "propanoned6" => "Acetone-d6",
        "c6d6" | "benzene" | "benzened6" => "C6D6",
        "cd2cl2" | "dcm" | "dcmd2" | "methylenechlorided2" => "CD2Cl2",
        "cd3cn" | "mecn" | "acetonitriled3" | "mecnd3" => "CD3CN",
        "thfd8" | "tetrahydrofurand8" => "THF-d8",
        "toluened8" | "c7d8" => "Toluene-d8",
        "pyridined5" | "c5d5n" => "Pyridine-d5",
        _ => return None,
    };
    Some(canon.to_string())
}

pub fn residual_solvent_peaks(
    solvent: &str,
    nucleus: NmrNucleus,
    mhz_1h: f64,
) -> Vec<ResidualSolventPeak> {
    let Some(canon) = canonical_solvent_name(solvent) else {
        return Vec::new();
    };
    let mhz = mhz_1h.max(1.0);
    let mhz_13c = mhz * 0.251_449_53;
    match (canon.as_str(), nucleus) {
        ("CDCl3", NmrNucleus::H1) => vec![ResidualSolventPeak {
            name: "CDCl3".to_string(),
            center_ppm: 7.26,
            lines: vec![(7.26, 0.25)],
            broad: false,
        }],
        ("CDCl3", NmrNucleus::C13) => {
            let j_ppm = 32.0 / mhz_13c;
            vec![ResidualSolventPeak {
                name: "CDCl3".to_string(),
                center_ppm: 77.16,
                lines: vec![(77.16 - j_ppm, 0.3), (77.16, 0.3), (77.16 + j_ppm, 0.3)],
                broad: false,
            }]
        }
        ("DMSO-d6", NmrNucleus::H1) => {
            let j_ppm = 1.9 / mhz;
            vec![
                ResidualSolventPeak {
                    name: "DMSO-d6".to_string(),
                    center_ppm: 2.50,
                    lines: vec![
                        (2.50 - 2.0 * j_ppm, 0.03),
                        (2.50 - j_ppm, 0.06),
                        (2.50, 0.09),
                        (2.50 + j_ppm, 0.06),
                        (2.50 + 2.0 * j_ppm, 0.03),
                    ],
                    broad: false,
                },
                ResidualSolventPeak {
                    name: "H2O".to_string(),
                    center_ppm: 3.33,
                    lines: vec![(3.33, 0.12)],
                    broad: true,
                },
            ]
        }
        ("DMSO-d6", NmrNucleus::C13) => {
            let j_ppm = 21.0 / mhz_13c;
            vec![ResidualSolventPeak {
                name: "DMSO-d6".to_string(),
                center_ppm: 39.52,
                lines: vec![
                    (39.52 - 3.0 * j_ppm, 0.04),
                    (39.52 - 2.0 * j_ppm, 0.12),
                    (39.52 - j_ppm, 0.24),
                    (39.52, 0.28),
                    (39.52 + j_ppm, 0.24),
                    (39.52 + 2.0 * j_ppm, 0.12),
                    (39.52 + 3.0 * j_ppm, 0.04),
                ],
                broad: false,
            }]
        }
        ("CD3OD", NmrNucleus::H1) => {
            let j_ppm = 1.7 / mhz;
            vec![
                ResidualSolventPeak {
                    name: "CD3OD".to_string(),
                    center_ppm: 3.31,
                    lines: vec![
                        (3.31 - 2.0 * j_ppm, 0.03),
                        (3.31 - j_ppm, 0.06),
                        (3.31, 0.09),
                        (3.31 + j_ppm, 0.06),
                        (3.31 + 2.0 * j_ppm, 0.03),
                    ],
                    broad: false,
                },
                ResidualSolventPeak {
                    name: "HOD".to_string(),
                    center_ppm: 4.87,
                    lines: vec![(4.87, 0.15)],
                    broad: true,
                },
            ]
        }
        ("CD3OD", NmrNucleus::C13) => {
            let j_ppm = 21.4 / mhz_13c;
            vec![ResidualSolventPeak {
                name: "CD3OD".to_string(),
                center_ppm: 49.00,
                lines: vec![
                    (49.00 - 3.0 * j_ppm, 0.04),
                    (49.00 - 2.0 * j_ppm, 0.12),
                    (49.00 - j_ppm, 0.24),
                    (49.00, 0.28),
                    (49.00 + j_ppm, 0.24),
                    (49.00 + 2.0 * j_ppm, 0.12),
                    (49.00 + 3.0 * j_ppm, 0.04),
                ],
                broad: false,
            }]
        }
        ("D2O", NmrNucleus::H1) => vec![ResidualSolventPeak {
            name: "HOD".to_string(),
            center_ppm: 4.79,
            lines: vec![(4.79, 0.20)],
            broad: true,
        }],
        ("Acetone-d6", NmrNucleus::H1) => {
            let j_ppm = 2.2 / mhz;
            vec![ResidualSolventPeak {
                name: "Acetone-d6".to_string(),
                center_ppm: 2.05,
                lines: vec![
                    (2.05 - 2.0 * j_ppm, 0.03),
                    (2.05 - j_ppm, 0.06),
                    (2.05, 0.09),
                    (2.05 + j_ppm, 0.06),
                    (2.05 + 2.0 * j_ppm, 0.03),
                ],
                broad: false,
            }]
        }
        ("Acetone-d6", NmrNucleus::C13) => {
            let j_ppm = 19.4 / mhz_13c;
            vec![
                ResidualSolventPeak {
                    name: "Acetone-d6 (CO)".to_string(),
                    center_ppm: 206.26,
                    lines: vec![(206.26, 0.08)],
                    broad: false,
                },
                ResidualSolventPeak {
                    name: "Acetone-d6 (CD3)".to_string(),
                    center_ppm: 29.84,
                    lines: vec![
                        (29.84 - 3.0 * j_ppm, 0.04),
                        (29.84 - 2.0 * j_ppm, 0.12),
                        (29.84 - j_ppm, 0.24),
                        (29.84, 0.28),
                        (29.84 + j_ppm, 0.24),
                        (29.84 + 2.0 * j_ppm, 0.12),
                        (29.84 + 3.0 * j_ppm, 0.04),
                    ],
                    broad: false,
                },
            ]
        }
        ("C6D6", NmrNucleus::H1) => vec![ResidualSolventPeak {
            name: "C6D6".to_string(),
            center_ppm: 7.16,
            lines: vec![(7.16, 0.22)],
            broad: false,
        }],
        ("C6D6", NmrNucleus::C13) => {
            let j_ppm = 24.0 / mhz_13c;
            vec![ResidualSolventPeak {
                name: "C6D6".to_string(),
                center_ppm: 128.06,
                lines: vec![
                    (128.06 - j_ppm, 0.25),
                    (128.06, 0.25),
                    (128.06 + j_ppm, 0.25),
                ],
                broad: false,
            }]
        }
        ("CD2Cl2", NmrNucleus::H1) => {
            let j_ppm = 1.1 / mhz;
            vec![ResidualSolventPeak {
                name: "CD2Cl2".to_string(),
                center_ppm: 5.32,
                lines: vec![(5.32 - j_ppm, 0.08), (5.32, 0.08), (5.32 + j_ppm, 0.08)],
                broad: false,
            }]
        }
        ("CD2Cl2", NmrNucleus::C13) => {
            let j_ppm = 27.0 / mhz_13c;
            vec![ResidualSolventPeak {
                name: "CD2Cl2".to_string(),
                center_ppm: 53.84,
                lines: vec![
                    (53.84 - 2.0 * j_ppm, 0.06),
                    (53.84 - j_ppm, 0.12),
                    (53.84, 0.18),
                    (53.84 + j_ppm, 0.12),
                    (53.84 + 2.0 * j_ppm, 0.06),
                ],
                broad: false,
            }]
        }
        ("CD3CN", NmrNucleus::H1) => {
            let j_ppm = 2.5 / mhz;
            vec![ResidualSolventPeak {
                name: "CD3CN".to_string(),
                center_ppm: 1.94,
                lines: vec![
                    (1.94 - 2.0 * j_ppm, 0.03),
                    (1.94 - j_ppm, 0.06),
                    (1.94, 0.09),
                    (1.94 + j_ppm, 0.06),
                    (1.94 + 2.0 * j_ppm, 0.03),
                ],
                broad: false,
            }]
        }
        ("CD3CN", NmrNucleus::C13) => vec![
            ResidualSolventPeak {
                name: "CD3CN (CN)".to_string(),
                center_ppm: 118.26,
                lines: vec![(118.26, 0.10)],
                broad: false,
            },
            ResidualSolventPeak {
                name: "CD3CN (CD3)".to_string(),
                center_ppm: 1.32,
                lines: vec![(1.32, 0.25)],
                broad: false,
            },
        ],
        _ => Vec::new(),
    }
}

pub fn default_ppm_window(pred: &NmrPrediction) -> (f64, f64) {
    let (def_hi, def_lo) = match pred.nucleus {
        NmrNucleus::H1 => (10.5, -0.5),
        NmrNucleus::C13 => (220.0, -5.0),
    };
    if pred.signals.is_empty() {
        return (def_hi, def_lo);
    }
    let mut hi = def_hi;
    let mut lo = def_lo;
    for s in &pred.signals {
        let pad = match pred.nucleus {
            NmrNucleus::H1 => 0.8,
            NmrNucleus::C13 => 10.0,
        };
        hi = hi.max(s.shift_ppm + pad);
        lo = lo.min(s.shift_ppm - pad);
    }
    (hi, lo)
}

pub fn synthesize_1d_nmr(pred: &NmrPrediction, opts: &Synthesize1dOptions) -> Spectrum1d {
    let n = opts.n_points.clamp(64, MAX_JCAMP_POINTS);
    let (raw_hi, raw_lo) = opts.ppm_window.unwrap_or_else(|| default_ppm_window(pred));
    let first_x = raw_hi.max(raw_lo);
    let last_x = raw_hi.min(raw_lo);
    let span = (first_x - last_x).max(1e-6);
    let dx = span / (n - 1) as f64;
    let mhz = opts.mhz_1h.max(1.0);
    let nuc_mhz = match pred.nucleus {
        NmrNucleus::H1 => mhz,
        NmrNucleus::C13 => mhz * 0.251_449_53,
    };
    let fg = opts.gaussian_fraction.clamp(0.0, 1.0);
    let fl = 1.0 - fg;
    let mut y = vec![0.0_f64; n];

    let add_line = |buf: &mut [f64], center: f64, amp: f64, fwhm_hz: f64| {
        if !center.is_finite() || !amp.is_finite() || amp <= 0.0 {
            return;
        }
        let fwhm_ppm = (fwhm_hz.max(0.05)) / nuc_mhz;
        let hwhm = 0.5 * fwhm_ppm;
        let sigma = fwhm_ppm / (2.0 * (2.0_f64.ln() * 2.0).sqrt());
        let cutoff = 40.0 * hwhm;
        let i_min = (((first_x - (center + cutoff)) / dx).floor() as isize).max(0) as usize;
        let i_max =
            (((first_x - (center - cutoff)) / dx).ceil() as isize).min((n - 1) as isize) as usize;
        if i_min > i_max {
            return;
        }
        let inv_l_norm = 1.0 / (std::f64::consts::PI * hwhm);
        let inv_g_norm = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
        let hwhm2 = hwhm * hwhm;
        let two_s2 = 2.0 * sigma * sigma;
        let mut kernel = Vec::with_capacity(i_max - i_min + 1);
        for i in i_min..=i_max {
            let x = first_x - i as f64 * dx;
            let d = x - center;
            let d2 = d * d;
            let lor = inv_l_norm * (hwhm2 / (d2 + hwhm2));
            let gau = inv_g_norm * (-d2 / two_s2).exp();
            kernel.push(fl * lor + fg * gau);
        }
        // Trapezoidal discrete area normalization so integral over ppm equals exact proton count.
        let mut area = 0.0;
        for w in kernel.windows(2) {
            area += 0.5 * (w[0] + w[1]) * dx;
        }
        let scale = if area > 1e-15 { amp / area } else { amp };
        for (k, slot) in buf.iter_mut().take(i_max + 1).skip(i_min).enumerate() {
            *slot += kernel[k] * scale;
        }
    };

    for sig in &pred.signals {
        let fwhm = if sig.broad {
            opts.broad_fwhm_hz
        } else {
            opts.fwhm_hz
        };
        if sig.multiplet_lines.is_empty() {
            add_line(&mut y, sig.shift_ppm, sig.nuclei.max(1) as f64, fwhm);
        } else {
            let total_w: f64 = sig.multiplet_lines.iter().map(|l| l.intensity).sum();
            let scale = if total_w > 1e-12 {
                sig.nuclei.max(1) as f64 / total_w
            } else {
                1.0
            };
            for line in &sig.multiplet_lines {
                let pos = sig.shift_ppm + line.offset_hz / nuc_mhz;
                add_line(&mut y, pos, line.intensity * scale, fwhm);
            }
        }
    }

    // Build running integral curve from the analyte spectrum BEFORE adding solvent peaks
    // so cumulative integral matches total analyte protons identically.
    let mut integral = Vec::with_capacity(n);
    let mut acc = 0.0;
    for (i, &val) in y.iter().enumerate() {
        if i > 0 {
            acc += 0.5 * (y[i - 1] + val) * dx;
        }
        integral.push(acc);
    }

    if opts.include_solvent_peaks && !pred.solvent.is_empty() {
        // Keep residual solvent peaks clearly visible without distorting analyte integrals.
        for sp in residual_solvent_peaks(&pred.solvent, pred.nucleus, mhz) {
            let fwhm = if sp.broad {
                opts.broad_fwhm_hz
            } else {
                opts.fwhm_hz * 1.1
            };
            for (pos, rel) in sp.lines {
                add_line(&mut y, pos, rel * 0.04, fwhm);
            }
        }
    }

    Spectrum1d {
        title: opts.title.clone(),
        kind: SpectrumKind::Nmr,
        nucleus: Some(pred.nucleus.as_str().to_string()),
        mhz: Some(nuc_mhz),
        solvent: if pred.solvent.is_empty() {
            None
        } else {
            Some(pred.solvent.clone())
        },
        x_unit: "PPM".to_string(),
        y_unit: "ARBITRARY UNITS".to_string(),
        first_x,
        last_x,
        y,
        xs: None,
        sticks: false,
        peaks: None,
        integral: Some(integral),
    }
}

pub fn pick_1d_peaks(spec: &Spectrum1d, rel_threshold: f64) -> Vec<Picked1dPeak> {
    let n = spec.y.len();
    if n == 0 {
        return Vec::new();
    }
    let ymax = spec.y.iter().copied().fold(0.0_f64, f64::max);
    if ymax <= 0.0 {
        return Vec::new();
    }
    let thresh = ymax * rel_threshold.clamp(0.0, 1.0);
    let mut peaks = Vec::new();

    if spec.sticks {
        for i in 0..n {
            if spec.y[i] >= thresh {
                peaks.push(Picked1dPeak {
                    x_ppm: spec.x_at(i),
                    intensity: spec.y[i],
                    index: i,
                });
            }
        }
        peaks.sort_by(|a, b| b.x_ppm.total_cmp(&a.x_ppm));
        return peaks;
    }

    if n < 3 {
        return peaks;
    }
    for i in 1..(n - 1) {
        let y0 = spec.y[i - 1];
        let y1 = spec.y[i];
        let y2 = spec.y[i + 1];
        if y1 >= thresh && y1 >= y0 && y1 > y2 {
            // Parabolic sub-bin refinement.
            let denom = y0 - 2.0 * y1 + y2;
            let shift = if denom.abs() > 1e-12 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let x_center = spec.x_at(i);
            let step = if i + 1 < n {
                spec.x_at(i + 1) - x_center
            } else {
                0.0
            };
            peaks.push(Picked1dPeak {
                x_ppm: x_center + shift * step,
                intensity: y1,
                index: i,
            });
        }
    }
    peaks.sort_by(|a, b| b.x_ppm.total_cmp(&a.x_ppm));
    peaks
}

pub fn pick_1d_multiplets(
    spec: &Spectrum1d,
    rel_threshold: f64,
    max_gap_hz: f64,
    total_protons: Option<f64>,
) -> Vec<Picked1dMultiplet> {
    let peaks = pick_1d_peaks(spec, rel_threshold);
    if peaks.is_empty() {
        return Vec::new();
    }
    let mhz = spec.mhz.unwrap_or(500.0).max(1.0);
    let max_gap_ppm = max_gap_hz.max(0.5) / mhz;

    // Peaks are sorted descending in ppm.
    let mut clusters: Vec<Vec<Picked1dPeak>> = Vec::new();
    for p in peaks {
        if let Some(last) = clusters.last_mut() {
            let prev_x = last.last().unwrap().x_ppm;
            if (prev_x - p.x_ppm).abs() <= max_gap_ppm {
                last.push(p);
                continue;
            }
        }
        clusters.push(vec![p]);
    }

    let pad_ppm = (10.0 / mhz).max(0.02);
    let mut multiplets: Vec<Picked1dMultiplet> = clusters
        .into_iter()
        .map(|cluster| {
            let hi = cluster[0].x_ppm;
            let lo = cluster.last().unwrap().x_ppm;
            let w_sum: f64 = cluster.iter().map(|p| p.intensity.max(0.0)).sum();
            let center = if w_sum > 1e-12 {
                cluster
                    .iter()
                    .map(|p| p.x_ppm * p.intensity.max(0.0))
                    .sum::<f64>()
                    / w_sum
            } else {
                0.5 * (hi + lo)
            };
            let area = spec.integrate_region(lo - pad_ppm, hi + pad_ppm).max(0.0);
            let (mult, j_hz) = classify_multiplet(&cluster, mhz);
            Picked1dMultiplet {
                center_ppm: center,
                span_ppm: (lo, hi),
                peaks: cluster,
                area,
                normalized_integral: 0.0,
                estimated_multiplicity: mult,
                estimated_j_hz: j_hz,
            }
        })
        .collect();

    let total_area: f64 = multiplets.iter().map(|m| m.area).sum();
    if let Some(h_tot) = total_protons {
        if total_area > 1e-12 {
            for m in &mut multiplets {
                m.normalized_integral = m.area / total_area * h_tot;
            }
        }
    } else if let Some(min_area) = multiplets
        .iter()
        .map(|m| m.area)
        .filter(|&a| a > 1e-12)
        .min_by(f64::total_cmp)
    {
        for m in &mut multiplets {
            m.normalized_integral = m.area / min_area;
        }
    }
    multiplets
}

fn classify_multiplet(peaks: &[Picked1dPeak], mhz: f64) -> (String, Option<f64>) {
    let k = peaks.len();
    if k <= 1 {
        return ("s".to_string(), None);
    }
    let mut spacings_hz = Vec::with_capacity(k - 1);
    for w in peaks.windows(2) {
        spacings_hz.push((w[0].x_ppm - w[1].x_ppm).abs() * mhz);
    }
    let avg_j = spacings_hz.iter().sum::<f64>() / spacings_hz.len() as f64;
    let regular = spacings_hz
        .iter()
        .all(|&s| (s - avg_j).abs() <= (avg_j * 0.25).max(0.8));
    if !regular {
        return ("m".to_string(), None);
    }
    let mult = match k {
        2 => "d",
        3 => "t",
        4 => "q",
        5 => "quin",
        6 => "sext",
        7 => "sept",
        _ => "m",
    };
    (mult.to_string(), Some(avg_j))
}

pub fn layout_peak_labels(xs: &[f64], widths: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    let n = xs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut pos: Vec<f64> = order.iter().map(|&i| xs[i]).collect();
    let w: Vec<f64> = order
        .iter()
        .map(|&i| widths.get(i).copied().unwrap_or(0.0).max(0.0))
        .collect();

    // Iterative forward/backward sweep pushing overlapping labels apart.
    for _ in 0..32 {
        let mut changed = false;
        for i in 1..n {
            let min_gap = 0.5 * (w[i - 1] + w[i]);
            let gap = pos[i] - pos[i - 1];
            if gap < min_gap {
                let push = 0.5 * (min_gap - gap);
                pos[i - 1] -= push;
                pos[i] += push;
                changed = true;
            }
        }
        // Clamp to [lo, hi].
        if n > 0 {
            let left_lim = lo + 0.5 * w[0];
            if pos[0] < left_lim {
                pos[0] = left_lim;
            }
            for i in 1..n {
                let min_pos = pos[i - 1] + 0.5 * (w[i - 1] + w[i]);
                if pos[i] < min_pos {
                    pos[i] = min_pos;
                }
            }
            let right_lim = hi - 0.5 * w[n - 1];
            if pos[n - 1] > right_lim {
                pos[n - 1] = right_lim;
                for i in (0..(n - 1)).rev() {
                    let max_pos = pos[i + 1] - 0.5 * (w[i] + w[i + 1]);
                    if pos[i] > max_pos {
                        pos[i] = max_pos;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = vec![0.0; n];
    for (slot, &orig_idx) in order.iter().enumerate() {
        out[orig_idx] = pos[slot].clamp(lo, hi);
    }
    out
}

pub fn is_jcamp(text: &str) -> bool {
    let mut seen_any = false;
    for line in text.lines().take(20) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let u = t.to_ascii_uppercase();
        if u.starts_with("##TITLE=")
            || u.starts_with("##JCAMP-DX=")
            || u.starts_with("##JCAMPDX=")
            || u.starts_with("##DATA TYPE=")
            || u.starts_with("##DATATYPE=")
        {
            return true;
        }
        if t.starts_with("##") {
            seen_any = true;
        } else if !t.starts_with("$$") {
            return false;
        }
    }
    seen_any
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JcampCompression {
    Affn,
    DifDup,
}

pub fn read_jcamp(text: &str) -> Result<Vec<Spectrum1d>, String> {
    if text.trim().is_empty() {
        return Err("empty JCAMP-DX input".to_string());
    }
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut cur_block: Vec<&str> = Vec::new();
    let mut depth = 0usize;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("$$") {
            continue;
        }
        let upper = trimmed.to_ascii_uppercase();
        if upper.starts_with("##TITLE=") {
            // If we are inside a LINK wrapper, start a new child block only if cur_block has data.
            if !cur_block.is_empty() && !is_link_container(&cur_block) {
                blocks.push(std::mem::take(&mut cur_block));
            } else if is_link_container(&cur_block) {
                cur_block.clear();
                depth += 1;
            }
            cur_block.push(raw_line);
            continue;
        }
        if upper.starts_with("##END=") {
            if !cur_block.is_empty() {
                blocks.push(std::mem::take(&mut cur_block));
            } else {
                depth = depth.saturating_sub(1);
            }
            continue;
        }
        cur_block.push(raw_line);
    }
    if !cur_block.is_empty() && !is_link_container(&cur_block) {
        blocks.push(cur_block);
    }

    let mut spectra = Vec::new();
    for block in blocks {
        if let Some(spec) = parse_jcamp_block(&block)? {
            spectra.push(spec);
        }
    }
    if spectra.is_empty() {
        return Err("no JCAMP-DX spectrum blocks found".to_string());
    }
    Ok(spectra)
}

fn is_link_container(lines: &[&str]) -> bool {
    for l in lines {
        let u = l.trim().to_ascii_uppercase();
        if u.starts_with("##DATA TYPE=") || u.starts_with("##DATATYPE=") {
            let val = l.split_once('=').map(|x| x.1.trim()).unwrap_or("");
            if val.to_ascii_uppercase().contains("LINK") {
                return true;
            }
        }
    }
    false
}

fn strip_jcamp_comment(line: &str) -> &str {
    if let Some(idx) = line.find("$$") {
        &line[..idx]
    } else {
        line
    }
}

fn parse_jcamp_block(lines: &[&str]) -> Result<Option<Spectrum1d>, String> {
    let mut headers: HashMap<String, String> = HashMap::new();
    let mut xydata_lines: Vec<String> = Vec::new();
    let mut peak_lines: Vec<String> = Vec::new();
    let mut xypoints_lines: Vec<String> = Vec::new();
    let mut mode: u8 = 0; // 0=header, 1=xydata, 2=peaktable, 3=xypoints

    for &raw in lines {
        let line = strip_jcamp_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("##") {
            let Some((k, v)) = rest.split_once('=') else {
                continue;
            };
            let key = normalize_jcamp_key(k);
            let val = v.trim().to_string();
            match key.as_str() {
                "XYDATA" => {
                    mode = 1;
                    headers.insert(key, val);
                }
                "PEAKTABLE" => {
                    mode = 2;
                    headers.insert(key, val);
                }
                "XYPOINTS" => {
                    mode = 3;
                    headers.insert(key, val);
                }
                _ => {
                    mode = 0;
                    headers.insert(key, val);
                }
            }
        } else {
            match mode {
                1 => xydata_lines.push(line.to_string()),
                2 => peak_lines.push(line.to_string()),
                3 => xypoints_lines.push(line.to_string()),
                _ => {}
            }
        }
    }

    let data_type = headers
        .get("DATATYPE")
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_default();
    if data_type.contains("LINK") {
        return Ok(None);
    }

    let title = headers
        .get("TITLE")
        .cloned()
        .unwrap_or_else(|| "Untitled".to_string());
    let kind = if data_type.contains("NMR") {
        SpectrumKind::Nmr
    } else if data_type.contains("INFRARED") || data_type.contains("IR") {
        SpectrumKind::Ir
    } else if data_type.contains("UV") || data_type.contains("ULTRAVIOLET") {
        SpectrumKind::Uv
    } else if data_type.contains("MASS") || data_type == "MS" {
        SpectrumKind::Ms
    } else {
        SpectrumKind::Other
    };
    let x_unit = headers
        .get("XUNITS")
        .cloned()
        .unwrap_or_else(|| "ARBITRARY".to_string());
    let y_unit = headers
        .get("YUNITS")
        .cloned()
        .unwrap_or_else(|| "ARBITRARY".to_string());
    let nucleus = headers
        .get(".OBSERVENUCLEUS")
        .or_else(|| headers.get(".NUCLEUS"))
        .map(|s| s.replace('^', "").trim().to_string())
        .filter(|s| !s.is_empty());
    let mhz = headers
        .get(".OBSERVEFREQUENCY")
        .or_else(|| headers.get("SF"))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let solvent = headers
        .get(".SOLVENTNAME")
        .or_else(|| headers.get("SOLVENT"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let xfactor = match headers.get("XFACTOR") {
        Some(s) => {
            let v = s
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid JCAMP XFACTOR '{s}'"))?;
            if !v.is_finite() || v == 0.0 {
                return Err(format!("invalid JCAMP XFACTOR '{s}'"));
            }
            v
        }
        None => 1.0,
    };
    let yfactor = match headers.get("YFACTOR") {
        Some(s) => {
            let v = s
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("invalid JCAMP YFACTOR '{s}'"))?;
            if !v.is_finite() || v == 0.0 {
                return Err(format!("invalid JCAMP YFACTOR '{s}'"));
            }
            v
        }
        None => 1.0,
    };

    if let Some(np_str) = headers.get("NPOINTS") {
        let np = np_str
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid JCAMP NPOINTS '{np_str}'"))?;
        if np > MAX_JCAMP_POINTS {
            return Err(format!(
                "JCAMP NPOINTS ({np}) exceeds MAX_JCAMP_POINTS ({MAX_JCAMP_POINTS})"
            ));
        }
    }

    if !peak_lines.is_empty() || !xypoints_lines.is_empty() {
        let is_stick = !peak_lines.is_empty();
        let src = if is_stick {
            &peak_lines
        } else {
            &xypoints_lines
        };
        let pairs = parse_xy_pairs(src)?;
        if pairs.len() > MAX_JCAMP_POINTS {
            return Err(format!(
                "JCAMP point count ({}) exceeds MAX_JCAMP_POINTS ({MAX_JCAMP_POINTS})",
                pairs.len()
            ));
        }
        let mut xs = Vec::with_capacity(pairs.len());
        let mut ys = Vec::with_capacity(pairs.len());
        let mut scaled_pairs = Vec::with_capacity(pairs.len());
        for (rx, ry) in pairs {
            let x = rx * xfactor;
            let y = ry * yfactor;
            xs.push(x);
            ys.push(y);
            scaled_pairs.push((x, y));
        }
        let first_x = xs.first().copied().unwrap_or(0.0);
        let last_x = xs.last().copied().unwrap_or(0.0);
        return Ok(Some(Spectrum1d {
            title,
            kind,
            nucleus,
            mhz,
            solvent,
            x_unit,
            y_unit,
            first_x,
            last_x,
            y: ys,
            xs: Some(xs),
            sticks: is_stick,
            peaks: if is_stick { Some(scaled_pairs) } else { None },
            integral: None,
        }));
    }

    if xydata_lines.is_empty() {
        return Ok(None);
    }

    let first_x = headers
        .get("FIRSTX")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let last_x = headers
        .get("LASTX")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(first_x);
    let y = decode_jcamp_xydata(&xydata_lines, yfactor)?;
    if y.is_empty() {
        return Err("JCAMP XYDATA block decoded to zero points".to_string());
    }

    Ok(Some(Spectrum1d {
        title,
        kind,
        nucleus,
        mhz,
        solvent,
        x_unit,
        y_unit,
        first_x,
        last_x,
        y,
        xs: None,
        sticks: false,
        peaks: None,
        integral: None,
    }))
}

fn normalize_jcamp_key(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

fn parse_xy_pairs(lines: &[String]) -> Result<Vec<(f64, f64)>, String> {
    let mut pairs = Vec::new();
    for line in lines {
        for chunk in line.split(';') {
            let t = chunk.trim();
            if t.is_empty() {
                continue;
            }
            let nums: Vec<f64> = t
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            for pair in nums.chunks(2) {
                if pair.len() == 2 {
                    pairs.push((pair[0], pair[1]));
                    if pairs.len() > MAX_JCAMP_POINTS {
                        return Err(format!(
                            "JCAMP point count exceeds MAX_JCAMP_POINTS ({MAX_JCAMP_POINTS})"
                        ));
                    }
                }
            }
        }
    }
    Ok(pairs)
}

/// Decodes JCAMP-DX AFFN, SQZ, DIF, and DUP encoded `(X++(Y..Y))` data lines.
fn decode_jcamp_xydata(lines: &[String], yfactor: f64) -> Result<Vec<f64>, String> {
    let mut out: Vec<f64> = Vec::new();
    let mut last_y_raw = 0.0_f64;
    let mut last_dif = 0.0_f64;
    let mut in_dif_mode = false;

    for (line_idx, line) in lines.iter().enumerate() {
        let tokens = tokenize_jcamp_yline(line)?;
        if tokens.is_empty() {
            continue;
        }
        // First token is the X coordinate (ignore its value, used as checkpoint anchor).
        let mut iter = tokens.into_iter();
        let _x_tok = iter.next();
        let mut is_first_y = true;

        for tok in iter {
            match tok {
                JToken::Num(v) => {
                    // Check DIF checkpoint: on continuation line after DIF mode, the first Y
                    // repeats the previous line's last Y value.
                    if is_first_y && in_dif_mode && line_idx > 0 && !out.is_empty() {
                        last_y_raw = v;
                        is_first_y = false;
                        continue;
                    }
                    in_dif_mode = false;
                    last_y_raw = v;
                    last_dif = 0.0;
                    push_checked(&mut out, v * yfactor)?;
                }
                JToken::Sqz(v) => {
                    if is_first_y && in_dif_mode && line_idx > 0 && !out.is_empty() {
                        last_y_raw = v;
                        is_first_y = false;
                        continue;
                    }
                    in_dif_mode = false;
                    last_y_raw = v;
                    last_dif = 0.0;
                    push_checked(&mut out, v * yfactor)?;
                }
                JToken::Dif(d) => {
                    in_dif_mode = true;
                    last_dif = d;
                    last_y_raw += d;
                    push_checked(&mut out, last_y_raw * yfactor)?;
                }
                JToken::Dup(count) => {
                    // DUP count includes the value already emitted; repeat (count - 1) times.
                    let repeats = count.saturating_sub(1);
                    if repeats > MAX_JCAMP_POINTS {
                        return Err(format!(
                            "JCAMP DUP count ({count}) exceeds MAX_JCAMP_POINTS ({MAX_JCAMP_POINTS})"
                        ));
                    }
                    for _ in 0..repeats {
                        if in_dif_mode {
                            last_y_raw += last_dif;
                        }
                        push_checked(&mut out, last_y_raw * yfactor)?;
                    }
                }
            }
            is_first_y = false;
        }
    }
    Ok(out)
}

fn push_checked(out: &mut Vec<f64>, val: f64) -> Result<(), String> {
    if out.len() >= MAX_JCAMP_POINTS {
        return Err(format!(
            "JCAMP point count exceeds MAX_JCAMP_POINTS ({MAX_JCAMP_POINTS})"
        ));
    }
    if !val.is_finite() {
        return Err("non-finite value in JCAMP data".to_string());
    }
    out.push(val);
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum JToken {
    Num(f64),
    Sqz(f64),
    Dif(f64),
    Dup(usize),
}

fn sqz_digit(c: char) -> Option<i32> {
    match c {
        '@' => Some(0),
        'A'..='I' => Some((c as u8 - b'A' + 1) as i32),
        'a'..='i' => Some(-((c as u8 - b'a' + 1) as i32)),
        _ => None,
    }
}

fn dif_digit(c: char) -> Option<i32> {
    match c {
        '%' => Some(0),
        'J'..='R' => Some((c as u8 - b'J' + 1) as i32),
        'j'..='r' => Some(-((c as u8 - b'j' + 1) as i32)),
        _ => None,
    }
}

fn dup_digit(c: char) -> Option<usize> {
    match c {
        'S'..='Z' => Some((c as u8 - b'S' + 1) as usize),
        's' => Some(9),
        _ => None,
    }
}

fn tokenize_jcamp_yline(line: &str) -> Result<Vec<JToken>, String> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut toks = Vec::new();

    while i < n {
        let c = chars[i];
        if c.is_whitespace() || c == ',' || c == ';' {
            i += 1;
            continue;
        }
        if let Some(d0) = sqz_digit(c) {
            i += 1;
            let (val, next_i) = read_signed_code_tail(&chars, i, d0)?;
            toks.push(JToken::Sqz(val));
            i = next_i;
            continue;
        }
        if let Some(d0) = dif_digit(c) {
            i += 1;
            let (val, next_i) = read_signed_code_tail(&chars, i, d0)?;
            toks.push(JToken::Dif(val));
            i = next_i;
            continue;
        }
        if let Some(d0) = dup_digit(c) {
            i += 1;
            let mut count = d0;
            while i < n && chars[i].is_ascii_digit() {
                count = count
                    .saturating_mul(10)
                    .saturating_add((chars[i] as u8 - b'0') as usize);
                i += 1;
            }
            toks.push(JToken::Dup(count));
            continue;
        }
        // Standard AFFN numeric token (optional sign, digits, dot, optional exponent).
        let start = i;
        if c == '+' || c == '-' {
            i += 1;
        }
        while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
            i += 1;
        }
        if i < n && (chars[i] == 'E' || chars[i] == 'e') {
            i += 1;
            if i < n && (chars[i] == '+' || chars[i] == '-') {
                i += 1;
            }
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i == start {
            return Err(format!("unexpected JCAMP character '{c}'"));
        }
        let s: String = chars[start..i].iter().collect();
        let v = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JCAMP number '{s}'"))?;
        toks.push(JToken::Num(v));
    }
    Ok(toks)
}

fn read_signed_code_tail(chars: &[char], mut i: usize, d0: i32) -> Result<(f64, usize), String> {
    let sign = if d0 < 0 { -1.0 } else { 1.0 };
    let mut digits = String::new();
    digits.push((b'0' + d0.unsigned_abs() as u8) as char);
    while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
        digits.push(chars[i]);
        i += 1;
    }
    let mag = digits
        .parse::<f64>()
        .map_err(|_| format!("invalid JCAMP compressed digits '{digits}'"))?;
    Ok((sign * mag, i))
}

pub fn read_bruker_1d(
    procs: &str,
    data_1r: &[u8],
    acqus: &str,
    name: &str,
) -> Result<Spectrum1d, String> {
    let pmap = parse_bruker_jcamp_params(procs);
    let amap = parse_bruker_jcamp_params(acqus);

    let si = pmap
        .get("SI")
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| "missing ##$SI in Bruker procs".to_string())?;
    if si == 0 || si > MAX_JCAMP_POINTS {
        return Err(format!(
            "Bruker SI ({si}) out of range 1..={MAX_JCAMP_POINTS}"
        ));
    }
    let sf = pmap
        .get("SF")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "missing or invalid ##$SF in Bruker procs".to_string())?;
    let sw_p = pmap
        .get("SW_P")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "missing or invalid ##$SW_p in Bruker procs".to_string())?;
    let offset = pmap
        .get("OFFSET")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(sw_p / sf * 0.5);
    let bytordp = pmap
        .get("BYTORDP")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    let nc_proc = pmap
        .get("NC_PROC")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    let dtypp = pmap
        .get("DTYPP")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    let scale = 2.0_f64.powi(nc_proc);
    let big_endian = bytordp != 0;

    let y = match dtypp {
        0 => {
            let need = si
                .checked_mul(4)
                .ok_or_else(|| "integer overflow for Bruker 1r size".to_string())?;
            if data_1r.len() < need {
                return Err(format!(
                    "Bruker 1r truncated: got {} bytes, need {need}",
                    data_1r.len()
                ));
            }
            let mut out = Vec::with_capacity(si);
            for chunk in data_1r[..need].chunks_exact(4) {
                let arr: [u8; 4] = chunk.try_into().unwrap();
                let v = if big_endian {
                    i32::from_be_bytes(arr)
                } else {
                    i32::from_le_bytes(arr)
                };
                out.push(f64::from(v) * scale);
            }
            out
        }
        2 => {
            let need = si
                .checked_mul(8)
                .ok_or_else(|| "integer overflow for Bruker 1r size".to_string())?;
            if data_1r.len() < need {
                return Err(format!(
                    "Bruker 1r truncated: got {} bytes, need {need}",
                    data_1r.len()
                ));
            }
            let mut out = Vec::with_capacity(si);
            for chunk in data_1r[..need].chunks_exact(8) {
                let arr: [u8; 8] = chunk.try_into().unwrap();
                let v = if big_endian {
                    f64::from_be_bytes(arr)
                } else {
                    f64::from_le_bytes(arr)
                };
                out.push(v * scale);
            }
            out
        }
        _ => return Err(format!("unsupported Bruker DTYPP={dtypp}")),
    };

    let sw_ppm = sw_p / sf;
    let first_x = offset;
    let last_x = offset - sw_ppm * ((si - 1) as f64 / si as f64);
    let nucleus = amap
        .get("NUC1")
        .map(|s| s.trim_matches(|c| c == '<' || c == '>').to_string())
        .filter(|s| !s.is_empty());
    let solvent = amap
        .get("SOLVENT")
        .map(|s| s.trim_matches(|c| c == '<' || c == '>').to_string())
        .filter(|s| !s.is_empty());

    Ok(Spectrum1d {
        title: name.to_string(),
        kind: SpectrumKind::Nmr,
        nucleus,
        mhz: Some(sf),
        solvent,
        x_unit: "PPM".to_string(),
        y_unit: "ARBITRARY UNITS".to_string(),
        first_x,
        last_x,
        y,
        xs: None,
        sticks: false,
        peaks: None,
        integral: None,
    })
}

fn parse_bruker_jcamp_params(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("##$") {
            if let Some((k, v)) = rest.split_once('=') {
                map.insert(k.trim().to_ascii_uppercase(), v.trim().to_string());
            }
        }
    }
    map
}

pub fn write_jcamp_nmr(spec: &Spectrum1d, compression: JcampCompression) -> String {
    let n = spec.y.len();
    let max_abs = spec.y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let yfactor = match compression {
        JcampCompression::Affn => 1.0,
        JcampCompression::DifDup => {
            if max_abs > 1e-12 {
                max_abs / 1_000_000.0
            } else {
                1.0
            }
        }
    };
    let mut out = String::new();
    out.push_str(&format!("##TITLE= {}\n", spec.title.replace('\n', " ")));
    out.push_str("##JCAMP-DX= 5.01\n");
    out.push_str("##DATA TYPE= NMR SPECTRUM\n");
    out.push_str("##DATA CLASS= XYDATA\n");
    out.push_str("##ORIGIN= FERRIC\n");
    out.push_str("##OWNER= Public Domain\n");
    if let Some(mhz) = spec.mhz {
        out.push_str(&format!("##.OBSERVE FREQUENCY= {mhz:.6}\n"));
    }
    if let Some(nuc) = &spec.nucleus {
        out.push_str(&format!("##.OBSERVE NUCLEUS= ^{nuc}\n"));
    }
    if let Some(sol) = &spec.solvent {
        out.push_str(&format!("##.SOLVENT NAME= {sol}\n"));
    }
    out.push_str(&format!("##XUNITS= {}\n", spec.x_unit));
    out.push_str(&format!("##YUNITS= {}\n", spec.y_unit));
    out.push_str(&format!("##FIRSTX= {:.6}\n", spec.first_x));
    out.push_str(&format!("##LASTX= {:.6}\n", spec.last_x));
    out.push_str(&format!(
        "##FIRSTY= {:.6}\n",
        spec.y.first().copied().unwrap_or(0.0)
    ));
    out.push_str("##XFACTOR= 1.0\n");
    out.push_str(&format!("##YFACTOR= {yfactor:.12e}\n"));
    out.push_str(&format!("##NPOINTS= {n}\n"));
    out.push_str("##XYDATA= (X++(Y..Y))\n");

    match compression {
        JcampCompression::Affn => {
            let mut i = 0;
            while i < n {
                let mut line = format!("{:.5}", spec.x_at(i));
                for _ in 0..8 {
                    if i >= n {
                        break;
                    }
                    let tok = format!(" {:.6}", spec.y[i]);
                    if line.len() + tok.len() > 79 {
                        break;
                    }
                    line.push_str(&tok);
                    i += 1;
                }
                out.push_str(&line);
                out.push('\n');
            }
        }
        JcampCompression::DifDup => {
            let quantized: Vec<i64> = spec
                .y
                .iter()
                .map(|&v| (v / yfactor).round() as i64)
                .collect();
            let mut i = 0;
            while i < n {
                let mut line = format!("{:.5}{}", spec.x_at(i), encode_sqz(quantized[i]));
                i += 1;
                while i < n {
                    let dif = quantized[i] - quantized[i - 1];
                    let mut run = 1usize;
                    while i + run < n && quantized[i + run] - quantized[i + run - 1] == dif {
                        run += 1;
                    }
                    let tok = if run >= 2 {
                        format!("{}{}", encode_dif(dif), encode_dup(run))
                    } else {
                        encode_dif(dif)
                    };
                    if line.len() + tok.len() > 78 {
                        break;
                    }
                    line.push_str(&tok);
                    i += run;
                }
                out.push_str(&line);
                out.push('\n');
                // DIF checkpoint on next line: step back by 1 so continuation line repeats last Y.
                if i < n {
                    i -= 1;
                }
            }
        }
    }
    out.push_str("##END=\n");
    out
}

fn encode_sqz(val: i64) -> String {
    let neg = val < 0;
    let abs_s = val.unsigned_abs().to_string();
    let mut chars = abs_s.chars();
    let first = chars.next().unwrap_or('0');
    let d = first as u8 - b'0';
    let lead = if d == 0 {
        '@'
    } else if neg {
        (b'a' + d - 1) as char
    } else {
        (b'A' + d - 1) as char
    };
    let mut out = String::with_capacity(abs_s.len());
    out.push(lead);
    out.push_str(chars.as_str());
    out
}

fn encode_dif(val: i64) -> String {
    let neg = val < 0;
    let abs_s = val.unsigned_abs().to_string();
    let mut chars = abs_s.chars();
    let first = chars.next().unwrap_or('0');
    let d = first as u8 - b'0';
    let lead = if d == 0 {
        '%'
    } else if neg {
        (b'j' + d - 1) as char
    } else {
        (b'J' + d - 1) as char
    };
    let mut out = String::with_capacity(abs_s.len());
    out.push(lead);
    out.push_str(chars.as_str());
    out
}

fn encode_dup(count: usize) -> String {
    let s = count.to_string();
    let mut chars = s.chars();
    let first = chars.next().unwrap_or('1');
    let d = (first as u8 - b'0').clamp(1, 9);
    let lead = if d == 9 { 's' } else { (b'S' + d - 1) as char };
    let mut out = String::with_capacity(s.len());
    out.push(lead);
    out.push_str(chars.as_str());
    out
}

pub fn write_jcamp_ms(title: &str, peaks_mz_rel: &[(f64, f64)]) -> String {
    let mut out = String::new();
    out.push_str(&format!("##TITLE= {}\n", title.replace('\n', " ")));
    out.push_str("##JCAMP-DX= 5.01\n");
    out.push_str("##DATA TYPE= MASS SPECTRUM\n");
    out.push_str("##DATA CLASS= PEAK TABLE\n");
    out.push_str("##ORIGIN= FERRIC\n");
    out.push_str("##OWNER= Public Domain\n");
    out.push_str("##XUNITS= M/Z\n");
    out.push_str("##YUNITS= RELATIVE ABUNDANCE\n");
    out.push_str("##XFACTOR= 1.0\n");
    out.push_str("##YFACTOR= 1.0\n");
    out.push_str(&format!("##NPOINTS= {}\n", peaks_mz_rel.len()));
    out.push_str("##PEAK TABLE= (XY..XY)\n");
    let mut line = String::new();
    for &(mz, rel) in peaks_mz_rel {
        let tok = format!("{mz:.4},{rel:.2}");
        if line.is_empty() {
            line.push_str(&tok);
        } else if line.len() + tok.len() + 2 > 79 {
            out.push_str(&line);
            out.push('\n');
            line = tok;
        } else {
            line.push_str("; ");
            line.push_str(&tok);
        }
    }
    if !line.is_empty() {
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str("##END=\n");
    out
}
