//! Sequential 1D / pseudo-2D reaction-monitoring ingest, vendor timestamp parsing,
//! receiver-gain normalization, and internal-reference chemical-shift alignment (`T33.1`).
//!
//! # Clean-Room Provenance
//! Open Bruker `acqus`/`procs`/`vdlist`, Varian/Agilent `procpar`, and JCAMP-DX v5.0
//! text specifications (McDonald & Wilks, *Appl. Spectrosc.* **1988**, 42, 151–162).

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::nmr1d::Spectrum1D;

use super::{BrukerAcqusMeta, IngestConfig, ReactionSeries};

/// Parse a Bruker `vdlist` text file (seconds, with optional `s`/`ms`/`us`/`m`/`h` suffixes).
pub fn parse_bruker_vdlist_str(_raw: &str) -> Result<Vec<f64>, String> {
    todo!("T33.1: implement parse_bruker_vdlist_str")
}

/// Parse timestamp (`DATE_START`/`DATE`), receiver gain (`RG`), `NC_proc`, `TE`, and `NS` from Bruker `acqus`/`procs` text.
pub fn parse_bruker_acqus_time_and_gain(_acqus: &str, _procs: Option<&str>) -> BrukerAcqusMeta {
    todo!("T33.1: implement parse_bruker_acqus_time_and_gain")
}

/// Parse a Varian/Agilent `procpar` `pad` pre-acquisition delay array (seconds).
pub fn parse_varian_procpar_pad(_procpar: &str) -> Result<Vec<f64>, String> {
    todo!("T33.1: implement parse_varian_procpar_pad")
}

/// Ingest a sequence of 1D spectra with optional explicit timestamps (seconds) and apply alignment/normalization.
pub fn ingest_spectra_series(
    _label: impl Into<String>,
    _spectra: Vec<Spectrum1D>,
    _explicit_times_s: Option<&[f64]>,
    _config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    todo!("T33.1: implement ingest_spectra_series")
}

/// Ingest a stacked CSV/TSV reaction series (`ppm` column + time-labeled intensity columns).
pub fn ingest_stacked_csv_str(
    _label: impl Into<String>,
    _raw: &str,
    _obs_mhz: f64,
    _config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    todo!("T33.1: implement ingest_stacked_csv_str")
}

/// Ingest a multi-block stacked JCAMP-DX `.jdx` reaction series.
pub fn ingest_stacked_jcamp_str(
    _label: impl Into<String>,
    _raw: &str,
    _config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    todo!("T33.1: implement ingest_stacked_jcamp_str")
}

/// Apply receiver-gain scaling, sub-bin internal-reference alignment, and optional area normalization in place.
pub fn normalize_and_align_series(
    _series: &mut ReactionSeries,
    _config: &IngestConfig,
) -> Result<(), String> {
    todo!("T33.1: implement normalize_and_align_series")
}

/// Ingest a directory containing sequential Bruker 1D experiment folders (`1/`, `2/`, ...) or stacked `.jdx`/`.csv` files.
#[cfg(not(target_arch = "wasm32"))]
pub fn ingest_directory_series(
    _dir: impl AsRef<Path>,
    _config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    todo!("T33.1: implement ingest_directory_series")
}

/// Ingest a Bruker pseudo-2D reaction monitoring directory (`ser`/`acqus`/`vdlist` or processed `2rr`).
#[cfg(not(target_arch = "wasm32"))]
pub fn ingest_bruker_pseudo2d_dir(
    _dir: impl AsRef<Path>,
    _config: &IngestConfig,
) -> Result<ReactionSeries, String> {
    todo!("T33.1: implement ingest_bruker_pseudo2d_dir")
}
