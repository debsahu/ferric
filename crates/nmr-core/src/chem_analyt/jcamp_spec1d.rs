//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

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
        todo!("Spec 26 clean-room implementation")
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
        todo!("Spec 26 clean-room implementation")
    }

    pub fn x_axis(&self) -> Vec<f64> {
        todo!("Spec 26 clean-room implementation")
    }

    pub fn integrate_region(&self, x_a: f64, x_b: f64) -> f64 {
        todo!("Spec 26 clean-room implementation")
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
        todo!("Spec 26 clean-room implementation")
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

pub fn canonical_solvent_name(raw: &str) -> Option<String> {
    todo!("Spec 26 clean-room implementation")
}

pub fn residual_solvent_peaks(
    solvent: &str,
    nucleus: NmrNucleus,
    mhz_1h: f64,
) -> Vec<ResidualSolventPeak> {
    todo!("Spec 26 clean-room implementation")
}

pub fn default_ppm_window(pred: &NmrPrediction) -> (f64, f64) {
    todo!("Spec 26 clean-room implementation")
}

pub fn synthesize_1d_nmr(pred: &NmrPrediction, opts: &Synthesize1dOptions) -> Spectrum1d {
    todo!("Spec 26 clean-room implementation")
}

pub fn pick_1d_peaks(spec: &Spectrum1d, rel_threshold: f64) -> Vec<Picked1dPeak> {
    todo!("Spec 26 clean-room implementation")
}

pub fn pick_1d_multiplets(
    spec: &Spectrum1d,
    rel_threshold: f64,
    max_gap_hz: f64,
    total_protons: Option<f64>,
) -> Vec<Picked1dMultiplet> {
    todo!("Spec 26 clean-room implementation")
}

pub fn layout_peak_labels(xs: &[f64], widths: &[f64], lo: f64, hi: f64) -> Vec<f64> {
    todo!("Spec 26 clean-room implementation")
}

pub fn is_jcamp(text: &str) -> bool {
    todo!("Spec 26 clean-room implementation")
}

pub fn read_jcamp(text: &str) -> Result<Vec<Spectrum1d>, String> {
    todo!("Spec 26 clean-room implementation")
}

pub fn read_bruker_1d(
    procs: &str,
    data_1r: &[u8],
    acqus: &str,
    name: &str,
) -> Result<Spectrum1d, String> {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JcampCompression {
    Affn,

    DifDup,
}

pub fn write_jcamp_nmr(spec: &Spectrum1d, compression: JcampCompression) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_jcamp_ms(title: &str, peaks_mz_rel: &[(f64, f64)]) -> String {
    todo!("Spec 26 clean-room implementation")
}
