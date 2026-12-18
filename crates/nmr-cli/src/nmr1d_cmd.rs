//! CLI subcommands (`ferric nmr1d process`, `ferric nmr1d multiplet`, `ferric nmr1d qnmr`,
//! `ferric nmr1d qm-fit`, `ferric nmr1d dossier`) for analytical 1D small-molecule & biomolecular
//! NMR digital signal processing, recursive multiplet `J`-coupling tree analysis, general N-spin
//! signed-J quantum-mechanical multiplet fitting, clickable HTML5/SVG and vector `%PDF-1.4`
//! assignment dossier export, publication journal characterization formatting, `Octet` 2D
//! chemical-structure atom-assignment linking, and internal-standard quantitative NMR (`qNMR`)
//! purity metrology.
//!
//! # Clean-Room Provenance
//! Original CLI driver implementing `docs/specs/17-nmr1d-and-dosy.md` §§1–2 from peer-reviewed
//! algorithms in `nmr_core::nmr1d` and `nmr_core::multiplet`:
//! - Bartholdi, E. & Ernst, R. R., *J. Magn. Reson.* **1973**, 11, 9–19 (causality, zero-filling & Hilbert transform).
//! - Ferrige, A. G. & Lindon, J. C., *J. Magn. Reson.* **1978**, 31, 337–340;
//!   Doddrell, D. M., Pegg, D. T. & Bendall, M. R., *J. Magn. Reson.* **1982**, 48, 323–327 (`DEPT-90`/`DEPT-135`).
//! - Chen, L., Weng, Z., Goh, L. & Garland, M., *J. Magn. Reson.* **2002**, 158, 164–168 (minimum-entropy autophasing).
//! - Eilers, P. H. C., *Anal. Chem.* **2003**, 75, 3631–3636;
//!   Cobas, J. C. et al., *J. Magn. Reson.* **2006**, 183, 145–151 (Whittaker & Bernstein baseline flattening).
//! - Barkhuijsen, H., de Beer, R. & van Ormondt, D., *J. Magn. Reson.* **1987**, 73, 553–557 (`HSVD` solvent subtraction).
//! - Fulmer, G. R. et al., *Organometallics* **2010**, 29, 2176–2179 (residual solvent & trace impurity shifts).
//! - Thompson, P., Cox, D. E. & Hastings, J. B., *J. Appl. Crystallogr.* **1987**, 20, 79–83 (pseudo-Voigt deconvolution).
//! - Hoye, T. R., Hanson, P. R. & Vyvyan, J. R., *J. Org. Chem.* **1994**, 59, 4096–4103;
//!   Hoye, T. R. & Zhao, H., *J. Org. Chem.* **2002**, 67, 4014–4016 (recursive multiplet `J`-coupling trees & AB roofing).
//! - Pauli, G. F. et al., *J. Med. Chem.* **2014**, 57, 9220–9231;
//!   Malz, F. & Jancke, H., *J. Pharm. Biomed. Anal.* **2005**, 38, 813–823 (internal-standard `qNMR` purity & GUM uncertainty).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use nmr_core::dossier_export::{
    detect_residual_windows_partitioned, render_assignment_dossier_html, AssignmentDossierInput,
    DossierSpectrum1D, QmMultipletFitResult,
};
use nmr_core::evidence_graph::EvidenceGraph;
use nmr_core::fig_pdf::render_assignment_dossier_pdf;
use nmr_core::multiplet::{
    analyze_multiplet_region, auto_assign_1h_multiplets, calculate_qnmr_purity,
    calculate_qnmr_replicates, format_journal_nmr_report, integrate_regions,
    qnmr_certified_standards, BaselineMode, IntegralRegionSpec, IntegratedRegion, JournalNmrReport,
    MultipletAnalysis, MultipletAssignmentTable, MultipletConfig, NormalizationMode,
    PublicationStyle, QnmrAcquisitionParams, QnmrAnalyteSignal, QnmrAnalyteSpec, QnmrPurityReport,
    QnmrStandardSpec, ReportNucleus, ReportedSignal, TextEncoding,
};
use nmr_core::nmr1d::{
    ch_reference_ppm_from_dept90, deconvolve_region_1d, deconvolve_spectrum_1d,
    eval_pseudo_voigt_sum_1d, load_1d_input, load_processed_spectrum_1d, match_trace_impurities,
    pick_peaks_1d, process_loaded_1d, Apodization1D, AutoPhase1DConfig, BaselineConfig1D,
    BaselineMethod1D, DeconvolutionResult1D, DeconvolveConfig1D, Experiment1DKind, HsvdConfig,
    HsvdPole, Loaded1DData, Nucleus1D, Peak1DPicked, PeakPickConfig1D, PhaseMode1D, PhaseResult1D,
    Pivot1D, Polarity1D, Process1DOptions, ReferenceStandard, SolventCalibration1D, Spectrum1D,
    VoigtPeak1D, ZeroFill1D,
};
use nmr_core::octet_mol::{clean_2d, parse_smiles, read_mol, read_sdf, Molecule};
use nmr_core::qm_multiplet::{
    fit_qm_multiplet, format_se_sigfigs, CouplingSignStatus, QmCoupling, QmFitConfig, QmFitResult,
    QmLineshapeConfig, QmSpin, QmSpinSystem, QmStopReason,
};

/// Usage text for `ferric nmr1d`.
pub fn nmr1d_usage() -> &'static str {
    "Usage:\n\
     \x20 ferric nmr1d process   --in <fid_dir|pdata_dir|spec.jdf|spec.jdx|spec.tsv|spec.json> --out <spec.tsv|spec.json>\n\
     \x20                           [--experiment 1h|13c|dept90|dept135|19f|31p] [--mhz <f64>] [--solvent <SOLV>]\n\
     \x20                           [--hsvd [<lo:hi,...>]] [--hsvd-rank 24] [--apod em|gm|lg|cos|cos2|ssb|none]\n\
     \x20                           [--lb <hz>] [--gb <hz>] [--lg-center 0.0] [--first-point 0.5] [--zf 2 | --zf-points <N>]\n\
     \x20                           [--auto-phase | --phase <PHC0:PHC1>] [--pivot <frac|ppm:val|idx:k|max>]\n\
     \x20                           [--exclude-ppm <lo:hi,...>] [--biphasic-pos <lo:hi>] [--dept90 <spec>] [--notch <lo:hi,...>]\n\
     \x20                           [--baseline whittaker|asymmetric-whittaker|bernstein|none] [--lambda 1e6] [--bernstein-degree 6]\n\
     \x20                           [--calibrate-solvent <SOLV> | --no-auto-calibrate] [--cal-window 0.25] [--ref-offset <ppm>]\n\
     \x20                           [--c13-ref dss|tms] [--c13-source-ref dss|tms]\n\
     \x20                           [--min-snr 6.0] [--shoulders] [--match-impurities] [--deconvolve] [--deconv-region <lo:hi>]\n\
     \x20                           [--peaks-out <peaks.tsv>] [--json-out <summary.json>]\n\
     \x20 ferric nmr1d multiplet --in <spec.tsv|spec.jdf|spec.jdx|spec.json|pdata_dir> [--out <multiplets.tsv>]\n\
     \x20                           [--mhz <f64>] [--solvent CDCl3] [--nucleus 1H|13C|19F|31P|15N] [--proton-decoupled]\n\
     \x20                           [--region <hi:lo[:label]> ...] [--regions <hi1:lo1[:lbl],...>]\n\
     \x20                           [--norm-ref <idx:protons> | --total-protons <H> | --norm-scale <factor>]\n\
     \x20                           [--region-baseline auto|none|<bias:slope>] [--style acs|joc|rsc|nature]\n\
     \x20                           [--encoding unicode|ascii|latex] [--mol <file.mol|file.sdf> | --smiles <SMILES>]\n\
     \x20                           [--links-out <links.tsv|links.json>] [--report-out <report.txt>] [--json-out <out.json>]\n\
     \x20 ferric nmr1d qnmr      [--in <spec.tsv|spec.jdx|spec.json|pdata_dir> --std-region <hi:lo> --analyte-region <hi:lo:H[:lbl][:t1]> ...]\n\
     \x20                           [--std-crm DMSO2|MA|TMB|DMT|BA|DNBA | --std-name <name> --std-mw <g_mol> --std-protons <N>]\n\
     \x20                           [--std-mass-mg <mg>] [--std-mass-sigma-mg 0.0] [--std-purity <0..1> | --std-purity-pct <0..100>]\n\
     \x20                           [--std-purity-sigma <0..1> | --std-purity-sigma-pct <0..100>] [--std-mw-sigma 0.0] [--std-t1 <s>]\n\
     \x20                           [--std-integral <I> [--std-integral-sigma <u_I>]]\n\
     \x20                           [--analyte-name <name>] [--analyte-mw <g_mol>] [--analyte-mw-sigma 0.0]\n\
     \x20                           [--analyte-mass-mg <mg>] [--analyte-mass-sigma-mg 0.0] [--volume-ml <mL>] [--volume-sigma-ml <mL>]\n\
     \x20                           [--signal <H:integral[:sigma][:label][:t1]> ...] [--d1-s <s>] [--aq-s <s>] [--flip-deg 90.0]\n\
     \x20                           [--replicates-json <tubes.json>] [--out <qnmr.tsv>] [--json-out <qnmr.json>]\n\
     \x20 ferric nmr1d qm-fit    --in <spec.tsv|spec.json|spec.jdf|spec.jdx|pdata_dir> [--spin-system <spin.json>]\n\
     \x20                           [--region <hi:lo>] [--mhz <f64>] [--fwhm <hz>] [--gaussian-fraction <0..1>]\n\
     \x20                           [--fit-gaussian] [--try-sign-flips | --no-sign-flips] [--max-iters <N>]\n\
     \x20                           [--j-bound <hz>] [--no-baseline] [--fix-shifts] [--fix-couplings]\n\
     \x20                           [--strict] [--out <fitted.tsv>] [--json-out <fit.json>]\n\
     \x20 ferric nmr1d dossier   (--in <dossier_input.json> | --evidence <graph.json>) [--spec <spec.tsv|spec.jdx|spec.json|pdata>]\n\
     \x20                           [--mol <file.mol|file.sdf> | --smiles <SMILES>] [--multiplets <fit.json>]\n\
     \x20                           [--title <str>] [--solvent <str>] [--mhz <f64>]\n\
     \x20                           [--html <out.html>] [--pdf <out.pdf>] [--json-out <dossier.json>]\n"
}

/// Top-level dispatcher for `ferric nmr1d <subcommand>`.
pub fn run_nmr1d_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print!("{}", nmr1d_usage());
        return Ok(());
    }
    match args[0].as_str() {
        "process" => run_nmr1d_process(&args[1..]),
        "multiplet" | "multiplets" => run_nmr1d_multiplet(&args[1..]),
        "qnmr" => run_nmr1d_qnmr(&args[1..]),
        "qm-fit" | "qmfit" => run_nmr1d_qm_fit(&args[1..]),
        "dossier" => run_nmr1d_dossier(&args[1..]),
        other => Err(format!(
            "unknown `nmr1d` subcommand {other:?}\n\n{}",
            nmr1d_usage()
        )),
    }
}

// ============================================================================
// 1D Input / Output Helpers (Bruker FID, Bruker pdata, JCAMP-DX, JSON, TSV)
// ============================================================================

fn parse_experiment_kind(label: &str) -> Result<Experiment1DKind, String> {
    let norm = label
        .trim()
        .to_ascii_lowercase()
        .replace(['-', '_', '{', '}', ' '], "");
    match norm.as_str() {
        "1h" | "h1" | "proton" | "proton1d" => Ok(Experiment1DKind::Proton1D),
        "13c" | "c13" | "13c1h" | "carbon" | "carbon13" | "carbon13decoupled" => {
            Ok(Experiment1DKind::Carbon13Decoupled)
        }
        "dept90" => Ok(Experiment1DKind::Dept90),
        "dept135" | "deptq135" => Ok(Experiment1DKind::Dept135),
        "19f" | "f19" | "fluorine19" => Ok(Experiment1DKind::Fluorine19),
        "31p" | "p31" | "phosphorus31" => Ok(Experiment1DKind::Phosphorus31),
        _ => Ok(Experiment1DKind::Custom(Nucleus1D::parse(label))),
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn write_spectrum_1d_tsv(
    path: &Path,
    spec: &Spectrum1D,
    fitted: Option<&[f64]>,
    residual: Option<&[f64]>,
) -> Result<(), String> {
    let mut out = String::with_capacity(spec.len() * 48 + 256);
    let ref_shift_str = spec
        .applied_reference_shift_ppm
        .map(|d| format!("; applied_reference_shift_ppm={d:+.6}"))
        .unwrap_or_default();
    out.push_str(&format!(
        "# name={}; nucleus={}; obs_mhz={:.6}; solvent={}; phc0_deg={:.4}; phc1_deg={:.4}; pivot_frac={:.4}{ref_shift_str}\n",
        spec.name,
        spec.experiment.nucleus().as_str(),
        spec.axis.obs_mhz,
        spec.solvent.as_deref().unwrap_or("none"),
        spec.phase_applied.0,
        spec.phase_applied.1,
        spec.phase_applied.2
    ));
    let has_im = spec.imag.is_some();
    let has_fit = fitted.is_some_and(|f| f.len() == spec.len())
        && residual.is_some_and(|r| r.len() == spec.len());

    match (has_im, has_fit) {
        (true, true) => out.push_str("ppm\treal\timag\tfitted\tresidual\n"),
        (true, false) => out.push_str("ppm\treal\timag\n"),
        (false, true) => out.push_str("ppm\treal\tfitted\tresidual\n"),
        (false, false) => out.push_str("ppm\treal\n"),
    }

    for i in 0..spec.len() {
        let ppm = spec.ppm_at(i);
        let re = spec.real[i];
        match (spec.imag.as_ref(), fitted, residual) {
            (Some(im), Some(fit), Some(res)) if has_fit => {
                out.push_str(&format!(
                    "{ppm:.6}\t{re:.8e}\t{:.8e}\t{:.8e}\t{:.8e}\n",
                    im[i], fit[i], res[i]
                ));
            }
            (Some(im), _, _) => {
                out.push_str(&format!("{ppm:.6}\t{re:.8e}\t{:.8e}\n", im[i]));
            }
            (None, Some(fit), Some(res)) if has_fit => {
                out.push_str(&format!(
                    "{ppm:.6}\t{re:.8e}\t{:.8e}\t{:.8e}\n",
                    fit[i], res[i]
                ));
            }
            (None, _, _) => {
                out.push_str(&format!("{ppm:.6}\t{re:.8e}\n"));
            }
        }
    }
    fs::write(path, out).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn parse_ppm_pair(spec: &str, flag: &str) -> Result<(f64, f64), String> {
    let (a, b) = spec
        .split_once(':')
        .ok_or_else(|| format!("{flag} expects `<ppm_a>:<ppm_b>`, got {spec:?}"))?;
    let va = a
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid first ppm in {flag} {spec:?}"))?;
    let vb = b
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid second ppm in {flag} {spec:?}"))?;
    if !va.is_finite() || !vb.is_finite() {
        return Err(format!("{flag} bounds must be finite numbers"));
    }
    Ok((va.min(vb), va.max(vb)))
}

fn parse_ppm_pair_list(csv: &str, flag: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut out = Vec::new();
    for item in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        out.push(parse_ppm_pair(item, flag)?);
    }
    if out.is_empty() {
        return Err(format!("{flag} requires at least one `<lo>:<hi>` window"));
    }
    Ok(out)
}

fn parse_pivot(spec: &str) -> Result<Pivot1D, String> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("max") || s.eq_ignore_ascii_case("maxpeak") {
        return Ok(Pivot1D::MaxPeak);
    }
    if let Some(rest) = s.strip_prefix("ppm:") {
        let v = rest
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid `--pivot ppm:<val>`: {s:?}"))?;
        return Ok(Pivot1D::Ppm(v));
    }
    if let Some(rest) = s.strip_prefix("idx:") {
        let k = rest
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid `--pivot idx:<k>`: {s:?}"))?;
        return Ok(Pivot1D::Index(k));
    }
    let frac = s.parse::<f64>().map_err(|_| {
        format!("invalid `--pivot` {s:?} (expected fraction 0..1, `ppm:<v>`, `idx:<k>`, or `max`)")
    })?;
    Ok(Pivot1D::Fraction(frac))
}

// ============================================================================
// Subcommand 1: `ferric nmr1d process`
// ============================================================================

/// Owned JSON-serializable laboratory trace-impurity match (Fulmer et al. 2010).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliImpurityMatch {
    pub observed_ppm: f64,
    pub compound: String,
    pub site: String,
    pub solvent: String,
    pub nucleus: String,
    pub reference_ppm: f64,
    pub multiplicity: String,
    pub delta_ppm: f64,
}

/// Structured JSON summary emitted by `ferric nmr1d process --json-out`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Process1dCliReport {
    pub name: String,
    pub nucleus: String,
    pub obs_mhz: f64,
    pub num_points: usize,
    pub first_ppm: f64,
    pub last_ppm: f64,
    pub solvent: Option<String>,
    pub hsvd_poles_subtracted: usize,
    pub hsvd_subtracted: Vec<HsvdPole>,
    pub phase_applied_deg: (f64, f64, f64),
    pub auto_phase: Option<PhaseResult1D>,
    pub baseline_noise_sigma: f64,
    #[serde(default)]
    pub applied_reference_shift_ppm: Option<f64>,
    pub solvent_calibration_delta_ppm: Option<f64>,
    #[serde(default)]
    pub c13_reference_standard: Option<String>,
    #[serde(default)]
    pub c13_reference_delta_ppm: Option<f64>,
    #[serde(default)]
    pub warnings: Vec<String>,
    pub picked_peaks: Vec<Peak1DPicked>,
    pub impurity_matches: Vec<CliImpurityMatch>,
    pub deconvolved_peaks: Vec<VoigtPeak1D>,
    pub deconvolve_residual_rmsd: Option<f64>,
}

fn run_nmr1d_process(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", nmr1d_usage());
        return Ok(());
    }

    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut peaks_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut exp_override: Option<Experiment1DKind> = None;
    let mut mhz_override: Option<f64> = None;
    let mut solvent_override: Option<String> = None;

    let mut hsvd_windows: Option<Vec<(f64, f64)>> = None;
    let mut hsvd_rank: usize = 24;
    let mut hsvd_pts: usize = 1024;

    let mut apod_kind = String::from("em");
    let mut lb_hz: Option<f64> = None;
    let mut gb_hz: f64 = 1.0;
    let mut lg_center: f64 = 0.0;
    let mut ssb_offset: f64 = 0.5;
    let mut first_point_scale: f64 = 0.5;
    let mut zf_factor: usize = 2;
    let mut zf_points: Option<usize> = None;

    let mut auto_phase = false;
    let mut manual_phase: Option<(f64, f64)> = None;
    let mut pivot = Pivot1D::Fraction(0.5);
    let mut exclude_ppm: Vec<(f64, f64)> = Vec::new();
    let mut biphasic_pos: Option<(f64, f64)> = None;
    let mut dept90_path: Option<PathBuf> = None;
    let mut notch_windows: Vec<(f64, f64)> = Vec::new();

    let mut baseline_mode = String::from("none");
    let mut whittaker_lambda: f64 = 1.0e6;
    let mut bernstein_degree: usize = 6;

    let mut calibrate_solvent: Option<String> = None;
    let mut no_auto_calibrate = false;
    let mut cal_window_ppm: f64 = 0.25;
    let mut ref_offset_ppm: Option<f64> = None;
    let mut c13_target_ref: Option<ReferenceStandard> = None;
    let mut c13_source_ref: Option<ReferenceStandard> = None;

    let mut min_snr: f64 = 6.0;
    let mut detect_shoulders = false;
    let mut match_impurities_flag = false;
    let mut deconvolve_flag = false;
    let mut deconv_region: Option<(f64, f64)> = None;
    let mut max_lm_iters: usize = 120;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--in`")?;
                in_path = Some(PathBuf::from(v));
            }
            "--out" | "-o" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--out`")?;
                out_path = Some(PathBuf::from(v));
            }
            "--peaks-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--peaks-out`")?;
                peaks_out = Some(PathBuf::from(v));
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--json-out`")?;
                json_out = Some(PathBuf::from(v));
            }
            "--experiment" | "--exp" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--experiment`")?;
                exp_override = Some(parse_experiment_kind(v)?);
            }
            "--mhz" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mhz`")?;
                mhz_override = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--mhz` {v:?}"))?,
                );
            }
            "--solvent" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--solvent`")?;
                solvent_override = Some(v.clone());
            }
            "--hsvd" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') && next.contains(':') {
                        i += 1;
                        hsvd_windows = Some(parse_ppm_pair_list(next, "--hsvd")?);
                    } else {
                        hsvd_windows = Some(vec![(4.55, 5.05)]);
                    }
                } else {
                    hsvd_windows = Some(vec![(4.55, 5.05)]);
                }
            }
            "--hsvd-rank" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--hsvd-rank`")?;
                hsvd_rank = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--hsvd-rank` {v:?}"))?;
            }
            "--hsvd-pts" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--hsvd-pts`")?;
                hsvd_pts = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--hsvd-pts` {v:?}"))?;
            }
            "--apod" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--apod`")?;
                apod_kind = v.to_ascii_lowercase();
            }
            "--lb" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--lb`")?;
                lb_hz = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--lb` {v:?}"))?,
                );
            }
            "--gb" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--gb`")?;
                gb_hz = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--gb` {v:?}"))?;
            }
            "--lg-center" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--lg-center`")?;
                lg_center = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--lg-center` {v:?}"))?;
            }
            "--ssb-offset" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--ssb-offset`")?;
                ssb_offset = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--ssb-offset` {v:?}"))?;
            }
            "--first-point" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--first-point`")?;
                first_point_scale = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--first-point` {v:?}"))?;
            }
            "--zf" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--zf`")?;
                zf_factor = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--zf` {v:?}"))?;
            }
            "--zf-points" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--zf-points`")?;
                zf_points = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid `--zf-points` {v:?}"))?,
                );
            }
            "--auto-phase" => {
                auto_phase = true;
            }
            "--phase" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--phase`")?;
                let (p0_s, p1_s) = v
                    .split_once(':')
                    .ok_or_else(|| format!("`--phase` expects `<PHC0>:<PHC1>`, got {v:?}"))?;
                let p0 = p0_s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid PHC0 in `--phase` {v:?}"))?;
                let p1 = p1_s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid PHC1 in `--phase` {v:?}"))?;
                manual_phase = Some((p0, p1));
            }
            "--pivot" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--pivot`")?;
                pivot = parse_pivot(v)?;
            }
            "--exclude-ppm" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--exclude-ppm`")?;
                exclude_ppm.extend(parse_ppm_pair_list(v, "--exclude-ppm")?);
            }
            "--biphasic-pos" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--biphasic-pos`")?;
                biphasic_pos = Some(parse_ppm_pair(v, "--biphasic-pos")?);
            }
            "--dept90" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--dept90`")?;
                dept90_path = Some(PathBuf::from(v));
            }
            "--notch" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--notch`")?;
                notch_windows.extend(parse_ppm_pair_list(v, "--notch")?);
            }
            "--baseline" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--baseline`")?;
                baseline_mode = v.to_ascii_lowercase();
            }
            "--lambda" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--lambda`")?;
                whittaker_lambda = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--lambda` {v:?}"))?;
            }
            "--bernstein-degree" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--bernstein-degree`")?;
                bernstein_degree = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--bernstein-degree` {v:?}"))?;
            }
            "--calibrate-solvent" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--calibrate-solvent`")?;
                calibrate_solvent = Some(v.clone());
            }
            "--no-auto-calibrate" => {
                no_auto_calibrate = true;
            }
            "--cal-window" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--cal-window`")?;
                cal_window_ppm = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--cal-window` {v:?}"))?;
            }
            "--ref-offset" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--ref-offset`")?;
                ref_offset_ppm = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--ref-offset` {v:?}"))?,
                );
            }
            "--c13-ref" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--c13-ref`")?;
                c13_target_ref = Some(ReferenceStandard::parse(v)?);
            }
            "--c13-source-ref" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--c13-source-ref`")?;
                c13_source_ref = Some(ReferenceStandard::parse(v)?);
            }
            "--min-snr" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--min-snr`")?;
                min_snr = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--min-snr` {v:?}"))?;
            }
            "--shoulders" => {
                detect_shoulders = true;
            }
            "--match-impurities" => {
                match_impurities_flag = true;
            }
            "--deconvolve" => {
                deconvolve_flag = true;
            }
            "--deconv-region" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--deconv-region`")?;
                deconv_region = Some(parse_ppm_pair(v, "--deconv-region")?);
                deconvolve_flag = true;
            }
            "--max-lm-iters" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--max-lm-iters`")?;
                max_lm_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--max-lm-iters` {v:?}"))?;
            }
            other => {
                return Err(format!(
                    "unknown `nmr1d process` option {other:?}\n\n{}",
                    nmr1d_usage()
                ));
            }
        }
        i += 1;
    }

    let in_path = in_path.ok_or("`nmr1d process` requires `--in <path>`")?;
    let out_path = out_path.ok_or("`nmr1d process` requires `--out <path>`")?;

    let loaded = load_1d_input(&in_path, mhz_override, true)?;
    let eff_exp = exp_override.clone().unwrap_or_else(|| match &loaded {
        Loaded1DData::TimeDomain(td) => td.experiment.clone(),
        Loaded1DData::FrequencyDomain(sp) => sp.experiment.clone(),
    });

    let apod_opt: Option<Apodization1D> = match apod_kind.as_str() {
        "none" | "rect" => Some(Apodization1D::None),
        "em" | "exp" | "exponential" => lb_hz.map(|lb| Apodization1D::Exponential { lb_hz: lb }),
        "gm" | "gauss" | "gaussian" => Some(Apodization1D::Gaussian { gb_hz }),
        "lg" | "lorentz-gauss" => Some(Apodization1D::LorentzToGauss {
            narrow_lb_hz: lb_hz
                .unwrap_or_else(|| eff_exp.default_line_broadening_hz())
                .abs()
                .max(0.1),
            gb_hz,
            center_frac: lg_center,
        }),
        "cos" | "cosine" => Some(Apodization1D::CosineBell { power: 1.0 }),
        "cos2" | "cosine2" => Some(Apodization1D::CosineBell { power: 2.0 }),
        "ssb" | "sine" => Some(Apodization1D::ShiftedSineBell {
            offset_pi_frac: ssb_offset,
            power: 2.0,
        }),
        other => {
            return Err(format!(
                "unsupported `--apod` window {other:?} (expected em|gm|lg|cos|cos2|ssb|none)"
            ));
        }
    };

    let zero_fill = if let Some(target_n) = zf_points {
        ZeroFill1D::Points(target_n)
    } else if zf_factor > 0 {
        ZeroFill1D::Pow2 {
            factor: zf_factor,
            max_points: None,
        }
    } else {
        ZeroFill1D::Off
    };

    let known_ch_ppm = if let Some(ref d90_p) = dept90_path {
        let d90_spec = load_processed_spectrum_1d(d90_p, mhz_override)?;
        let ch = ch_reference_ppm_from_dept90(&d90_spec)?;
        if ch.is_empty() {
            return Err(format!(
                "`--dept90` spectrum {} contained zero positive CH peaks above SNR {min_snr:.1}",
                d90_p.display()
            ));
        }
        ch
    } else {
        Vec::new()
    };

    let phase_mode = if let Some((p0, p1)) = manual_phase {
        PhaseMode1D::Manual {
            phc0_deg: p0,
            phc1_deg: p1,
            pivot,
        }
    } else if auto_phase || !known_ch_ppm.is_empty() {
        let mut ap_cfg = AutoPhase1DConfig {
            pivot,
            excluded_ppm_regions: exclude_ppm,
            biphasic_positive_ppm: biphasic_pos,
            known_ch_ppm,
            ..AutoPhase1DConfig::default()
        };
        if eff_exp == Experiment1DKind::Dept135 && ap_cfg.biphasic_positive_ppm.is_none() {
            ap_cfg.polarity = Some(Polarity1D::Biphasic);
        }
        PhaseMode1D::Auto(ap_cfg)
    } else {
        PhaseMode1D::Off
    };

    let baseline_cfg: Option<BaselineConfig1D> = match baseline_mode.as_str() {
        "none" | "off" => None,
        "whittaker" | "als" | "pls" => Some(BaselineConfig1D {
            method: BaselineMethod1D::Whittaker {
                lambda: whittaker_lambda,
            },
            ..BaselineConfig1D::default()
        }),
        "asymmetric-whittaker" | "asym-whittaker" => Some(BaselineConfig1D {
            method: BaselineMethod1D::AsymmetricWhittaker {
                lambda: whittaker_lambda,
                asymmetry_p: 0.005,
            },
            ..BaselineConfig1D::default()
        }),
        "bernstein" | "poly" => Some(BaselineConfig1D {
            method: BaselineMethod1D::Bernstein {
                degree: bernstein_degree,
            },
            ..BaselineConfig1D::default()
        }),
        other => {
            return Err(format!(
                "unknown `--baseline` method {other:?} (expected whittaker|asymmetric-whittaker|bernstein|none)"
            ));
        }
    };

    let calibrate_cfg = if let Some(ref solv_name) = calibrate_solvent {
        Some(SolventCalibration1D {
            solvent: Some(solv_name.clone()),
            window_ppm: cal_window_ppm,
            required: true,
        })
    } else if no_auto_calibrate {
        None
    } else {
        Some(SolventCalibration1D {
            solvent: None,
            window_ppm: cal_window_ppm,
            required: false,
        })
    };

    let c13_conv = c13_target_ref.map(|target_ref| {
        let source_ref = c13_source_ref.unwrap_or(match target_ref {
            ReferenceStandard::Dss => ReferenceStandard::Tms,
            ReferenceStandard::Tms => ReferenceStandard::Dss,
        });
        (source_ref, target_ref)
    });

    let post_process_frequency_domain = !matches!(phase_mode, PhaseMode1D::Off)
        || !notch_windows.is_empty()
        || baseline_cfg.is_some()
        || calibrate_solvent.is_some()
        || ref_offset_ppm.is_some()
        || c13_conv.is_some();

    let proc_opts = Process1DOptions {
        experiment_override: exp_override,
        solvent_override,
        hsvd: hsvd_windows.map(|wins| HsvdConfig {
            subspace_rank: hsvd_rank,
            max_hankel_points: hsvd_pts,
            solvent_ppm_windows: wins,
        }),
        apodization: apod_opt,
        first_point_scale,
        zero_fill,
        phase: phase_mode,
        notch_windows,
        baseline: baseline_cfg,
        calibrate: calibrate_cfg,
        reference_offset_ppm: ref_offset_ppm,
        c13_reference_conversion: c13_conv,
        post_process_frequency_domain,
        strict: true,
    };

    let processed = process_loaded_1d(loaded, &proc_opts)?;
    for w in &processed.warnings {
        eprintln!("warning: {w}");
    }
    let spec = processed.spectrum;
    let hsvd_subtracted = processed.hsvd_subtracted;
    let auto_phase_res = processed.phase;
    let baseline_noise_sigma = processed.baseline_noise_sigma;
    let mut solvent_cal_delta = processed.solvent_calibration_delta_ppm;
    if let Some(off) = ref_offset_ppm {
        solvent_cal_delta = Some(solvent_cal_delta.unwrap_or(0.0) + off);
    }
    let c13_ref_delta_ppm = processed.c13_reference_delta_ppm;
    let proc_warnings = processed.warnings;

    let pick_cfg = PeakPickConfig1D {
        min_snr,
        detect_shoulders,
        ..PeakPickConfig1D::default()
    };
    let picked_peaks = pick_peaks_1d(&spec, &pick_cfg);

    let impurity_matches = if match_impurities_flag {
        if let Some(ref solv) = spec.solvent {
            let nuc = spec.experiment.nucleus();
            let mut found = Vec::new();
            for pk in &picked_peaks {
                for m in match_trace_impurities(solv, &nuc, pk.ppm, 0.04) {
                    found.push(CliImpurityMatch {
                        observed_ppm: pk.ppm,
                        compound: m.entry.compound.to_string(),
                        site: m.entry.site.to_string(),
                        solvent: m.entry.solvent.to_string(),
                        nucleus: m.entry.nucleus.to_string(),
                        reference_ppm: m.entry.ppm,
                        multiplicity: m.entry.multiplicity.to_string(),
                        delta_ppm: m.delta_ppm,
                    });
                }
            }
            found
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let deconv_res = if deconvolve_flag {
        let dcfg = DeconvolveConfig1D {
            pick_config: pick_cfg,
            max_lm_iters,
            ..DeconvolveConfig1D::default()
        };
        if let Some((lo, hi)) = deconv_region {
            let cluster = deconvolve_region_1d(&spec, lo, hi, None, &dcfg);
            let fitted_spectrum: Vec<f64> = (0..spec.len())
                .map(|j| eval_pseudo_voigt_sum_1d(spec.ppm_at(j), &cluster.peaks))
                .collect();
            let residual_spectrum: Vec<f64> = spec
                .real
                .iter()
                .zip(fitted_spectrum.iter())
                .map(|(&y, &f)| y - f)
                .collect();
            Some(DeconvolutionResult1D {
                peaks: cluster.peaks.clone(),
                fitted_spectrum,
                residual_spectrum,
                residual_rmsd: cluster.residual_rmsd,
                clusters: vec![cluster],
            })
        } else {
            Some(deconvolve_spectrum_1d(&spec, &dcfg))
        }
    } else {
        None
    };

    ensure_parent_dir(&out_path)?;

    let out_ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if out_ext == "json" {
        let js = serde_json::to_string_pretty(&spec)
            .map_err(|e| format!("failed to serialize Spectrum1D JSON: {e}"))?;
        fs::write(&out_path, js)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    } else {
        write_spectrum_1d_tsv(
            &out_path,
            &spec,
            deconv_res.as_ref().map(|d| d.fitted_spectrum.as_slice()),
            deconv_res.as_ref().map(|d| d.residual_spectrum.as_slice()),
        )?;
    }

    if let Some(ref pk_path) = peaks_out {
        ensure_parent_dir(pk_path)?;
        let mut pk_tsv = String::new();
        if let Some(ref d) = deconv_res {
            pk_tsv.push_str(
                "index\tcenter_ppm\tfwhm_ppm\tfwhm_hz\tlorentz_fraction\tarea_ppm\tarea_hz\theight\n",
            );
            for (idx, vp) in d.peaks.iter().enumerate() {
                pk_tsv.push_str(&format!(
                    "{idx}\t{:.6}\t{:.6}\t{:.4}\t{:.4}\t{:.8e}\t{:.8e}\t{:.8e}\n",
                    vp.center_ppm,
                    vp.fwhm_ppm,
                    vp.fwhm_hz,
                    vp.lorentz_fraction,
                    vp.area_ppm,
                    vp.area_hz,
                    vp.height
                ));
            }
        } else {
            pk_tsv.push_str("index\tppm\theight\tsnr\test_fwhm_ppm\test_fwhm_hz\tis_shoulder\n");
            for (idx, pk) in picked_peaks.iter().enumerate() {
                pk_tsv.push_str(&format!(
                    "{idx}\t{:.6}\t{:.8e}\t{:.2}\t{:.6}\t{:.4}\t{}\n",
                    pk.ppm, pk.height, pk.snr, pk.est_fwhm_ppm, pk.est_fwhm_hz, pk.is_shoulder
                ));
            }
        }
        fs::write(pk_path, pk_tsv)
            .map_err(|e| format!("failed to write {}: {e}", pk_path.display()))?;
    }

    let summary = Process1dCliReport {
        name: spec.name.clone(),
        nucleus: spec.experiment.nucleus().as_str().to_string(),
        obs_mhz: spec.axis.obs_mhz,
        num_points: spec.len(),
        first_ppm: spec.axis.first_ppm,
        last_ppm: spec.axis.last_ppm(),
        solvent: spec.solvent.clone(),
        hsvd_poles_subtracted: hsvd_subtracted.len(),
        hsvd_subtracted,
        phase_applied_deg: spec.phase_applied,
        auto_phase: auto_phase_res,
        baseline_noise_sigma,
        applied_reference_shift_ppm: spec.applied_reference_shift_ppm,
        solvent_calibration_delta_ppm: solvent_cal_delta,
        c13_reference_standard: c13_target_ref.map(|r| r.as_str().to_string()),
        c13_reference_delta_ppm: c13_ref_delta_ppm,
        warnings: proc_warnings,
        picked_peaks,
        impurity_matches,
        deconvolved_peaks: deconv_res
            .as_ref()
            .map(|d| d.peaks.clone())
            .unwrap_or_default(),
        deconvolve_residual_rmsd: deconv_res.as_ref().map(|d| d.residual_rmsd),
    };

    if let Some(ref js_path) = json_out {
        ensure_parent_dir(js_path)?;
        let js = serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("failed to serialize process summary JSON: {e}"))?;
        fs::write(js_path, js)
            .map_err(|e| format!("failed to write {}: {e}", js_path.display()))?;
    }

    let ref_note = summary
        .applied_reference_shift_ppm
        .map(|d| format!(", ref_shift={d:+.4} ppm"))
        .unwrap_or_default();
    println!(
        "nmr1d process: {} ({}, {:.2} MHz, {} pts, {:.3}..{:.3} ppm{ref_note}) -> {} (picked={}, deconvolved={})",
        summary.name,
        summary.nucleus,
        summary.obs_mhz,
        summary.num_points,
        summary.first_ppm,
        summary.last_ppm,
        out_path.display(),
        summary.picked_peaks.len(),
        summary.deconvolved_peaks.len()
    );
    Ok(())
}

// ============================================================================
// Subcommand 2: `ferric nmr1d multiplet`
// ============================================================================

/// Structured JSON output of `ferric nmr1d multiplet --json-out`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultipletCliReport {
    pub spectrum_name: String,
    pub nucleus: ReportNucleus,
    pub mhz: f64,
    pub solvent: String,
    pub noise_rms: f64,
    pub scale_factor: f64,
    pub integrated_regions: Vec<IntegratedRegion>,
    pub multiplets: Vec<MultipletAnalysis>,
    pub journal_report: JournalNmrReport,
    pub formatted_primary: String,
    pub formatted_styles: BTreeMap<String, String>,
    pub assignment_table: Option<MultipletAssignmentTable>,
}

fn parse_region_arg(spec: &str, baseline: BaselineMode) -> Result<IntegralRegionSpec, String> {
    let parts: Vec<&str> = spec.split(':').map(str::trim).collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err(format!(
            "region specification expects `<ppm_a>:<ppm_b>[:<label>]`, got {spec:?}"
        ));
    }
    let a = parts[0]
        .parse::<f64>()
        .map_err(|_| format!("invalid first ppm in region {spec:?}"))?;
    let b = parts[1]
        .parse::<f64>()
        .map_err(|_| format!("invalid second ppm in region {spec:?}"))?;
    let mut r = IntegralRegionSpec::new(a, b).with_baseline(baseline);
    if let Some(lbl) = parts.get(2) {
        if !lbl.is_empty() {
            r = r.with_label(*lbl);
        }
    }
    Ok(r)
}

fn auto_discover_multiplet_regions(
    spec: &Spectrum1D,
    baseline: BaselineMode,
) -> Vec<IntegralRegionSpec> {
    let pks = pick_peaks_1d(spec, &PeakPickConfig1D::default());
    if pks.is_empty() {
        return Vec::new();
    }
    let mhz = spec.axis.obs_mhz.max(1e-6);
    let merge_ppm = (45.0 / mhz).max(0.06);
    let pad_ppm = (18.0 / mhz).max(0.035);

    // `pks` are sorted high-to-low ppm.
    let mut clusters: Vec<(f64, f64)> = Vec::new();
    for pk in &pks {
        let lo = pk.ppm - pad_ppm;
        let hi = pk.ppm + pad_ppm;
        if let Some(last) = clusters.last_mut() {
            if last.0 - pk.ppm <= merge_ppm {
                last.0 = last.0.min(lo);
                last.1 = last.1.max(hi);
                continue;
            }
        }
        clusters.push((lo, hi));
    }

    let min_ax = spec.axis.min_ppm();
    let max_ax = spec.axis.max_ppm();
    clusters
        .into_iter()
        .filter_map(|(lo, hi)| {
            let clo = lo.max(min_ax);
            let chi = hi.min(max_ax);
            (chi - clo > 1e-5).then(|| IntegralRegionSpec::new(chi, clo).with_baseline(baseline))
        })
        .collect()
}

fn parse_publication_style(s: &str) -> Result<PublicationStyle, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "acs" => Ok(PublicationStyle::Acs),
        "joc" => Ok(PublicationStyle::Joc),
        "rsc" => Ok(PublicationStyle::Rsc),
        "nature" | "nat" => Ok(PublicationStyle::Nature),
        other => Err(format!(
            "unknown `--style` {other:?} (expected acs|joc|rsc|nature)"
        )),
    }
}

fn parse_text_encoding(s: &str) -> Result<TextEncoding, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "unicode" | "utf8" | "utf-8" => Ok(TextEncoding::Unicode),
        "ascii" | "plain" => Ok(TextEncoding::Ascii),
        "latex" | "tex" => Ok(TextEncoding::Latex),
        other => Err(format!(
            "unknown `--encoding` {other:?} (expected unicode|ascii|latex)"
        )),
    }
}

fn load_octet_molecule_arg(
    mol_path: Option<&Path>,
    smiles: Option<&str>,
) -> Result<Option<Molecule>, String> {
    if let Some(smi) = smiles {
        let mol =
            parse_smiles(smi).map_err(|e| format!("failed to parse `--smiles` {smi:?}: {e}"))?;
        return Ok(Some(mol));
    }
    if let Some(path) = mol_path {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read structure {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "sdf" || text.contains("$$$$") {
            let recs = read_sdf(&text)
                .map_err(|e| format!("failed to parse SDF {}: {e}", path.display()))?;
            let first = recs
                .into_iter()
                .next()
                .ok_or_else(|| format!("SDF {} contained zero records", path.display()))?;
            return Ok(Some(first.molecule));
        }
        let mol =
            read_mol(&text).map_err(|e| format!("failed to parse MOL {}: {e}", path.display()))?;
        return Ok(Some(mol));
    }
    Ok(None)
}

fn run_nmr1d_multiplet(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", nmr1d_usage());
        return Ok(());
    }

    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut links_out: Option<PathBuf> = None;
    let mut report_out: Option<PathBuf> = None;

    let mut mhz_override: Option<f64> = None;
    let mut solvent_override: Option<String> = None;
    let mut nucleus_override: Option<ReportNucleus> = None;
    let mut proton_decoupled = false;

    let mut raw_regions: Vec<String> = Vec::new();
    let mut region_baseline = BaselineMode::default();
    let mut norm_mode: Option<NormalizationMode> = None;

    let mut style = PublicationStyle::Acs;
    let mut encoding = TextEncoding::Unicode;
    let mut mol_path: Option<PathBuf> = None;
    let mut smiles_arg: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--in`")?;
                in_path = Some(PathBuf::from(v));
            }
            "--out" | "-o" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--out`")?;
                out_path = Some(PathBuf::from(v));
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--json-out`")?;
                json_out = Some(PathBuf::from(v));
            }
            "--links-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--links-out`")?;
                links_out = Some(PathBuf::from(v));
            }
            "--report-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--report-out`")?;
                report_out = Some(PathBuf::from(v));
            }
            "--mhz" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mhz`")?;
                mhz_override = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--mhz` {v:?}"))?,
                );
            }
            "--solvent" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--solvent`")?;
                solvent_override = Some(v.clone());
            }
            "--nucleus" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--nucleus`")?;
                nucleus_override = Some(
                    ReportNucleus::from_ascii_token(v)
                        .ok_or_else(|| format!("unsupported `--nucleus` {v:?}"))?,
                );
            }
            "--proton-decoupled" => {
                proton_decoupled = true;
            }
            "--region" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--region`")?;
                raw_regions.push(v.clone());
            }
            "--regions" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--regions`")?;
                for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    raw_regions.push(item.to_string());
                }
            }
            "--region-baseline" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--region-baseline`")?;
                if v.eq_ignore_ascii_case("auto") {
                    region_baseline = BaselineMode::default();
                } else if v.eq_ignore_ascii_case("none") {
                    region_baseline = BaselineMode::None;
                } else if let Some((b_s, sl_s)) = v.split_once(':') {
                    let bias = b_s
                        .parse::<f64>()
                        .map_err(|_| format!("invalid bias in `--region-baseline` {v:?}"))?;
                    let slope = sl_s
                        .parse::<f64>()
                        .map_err(|_| format!("invalid slope in `--region-baseline` {v:?}"))?;
                    region_baseline = BaselineMode::Explicit { bias, slope };
                } else {
                    return Err(format!(
                        "invalid `--region-baseline` {v:?} (expected auto|none|<bias:slope>)"
                    ));
                }
            }
            "--norm-ref" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--norm-ref`")?;
                let (idx_s, h_s) = v.split_once(':').ok_or_else(|| {
                    format!("`--norm-ref` expects `<region_idx>:<protons>`, got {v:?}")
                })?;
                let region_index = idx_s
                    .parse::<usize>()
                    .map_err(|_| format!("invalid region_idx in `--norm-ref` {v:?}"))?;
                let target_protons = h_s
                    .parse::<f64>()
                    .map_err(|_| format!("invalid protons in `--norm-ref` {v:?}"))?;
                norm_mode = Some(NormalizationMode::ReferenceRegion {
                    region_index,
                    target_protons,
                });
            }
            "--total-protons" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--total-protons`")?;
                let total_protons = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--total-protons` {v:?}"))?;
                norm_mode = Some(NormalizationMode::TotalProtons { total_protons });
            }
            "--norm-scale" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--norm-scale`")?;
                let factor = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--norm-scale` {v:?}"))?;
                norm_mode = Some(NormalizationMode::ExplicitScale { factor });
            }
            "--style" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--style`")?;
                style = parse_publication_style(v)?;
            }
            "--encoding" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--encoding`")?;
                encoding = parse_text_encoding(v)?;
            }
            "--mol" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mol`")?;
                mol_path = Some(PathBuf::from(v));
            }
            "--smiles" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--smiles`")?;
                smiles_arg = Some(v.clone());
            }
            other => {
                return Err(format!(
                    "unknown `nmr1d multiplet` option {other:?}\n\n{}",
                    nmr1d_usage()
                ));
            }
        }
        i += 1;
    }

    let in_path = in_path.ok_or("`nmr1d multiplet` requires `--in <path>`")?;
    let spec = load_processed_spectrum_1d(&in_path, mhz_override)?;
    let mhz = mhz_override.unwrap_or(spec.axis.obs_mhz).max(1e-6);
    let solvent = solvent_override
        .or_else(|| spec.solvent.clone())
        .unwrap_or_else(|| "CDCl3".to_string());
    let rep_nucleus = nucleus_override
        .or_else(|| ReportNucleus::from_ascii_token(spec.experiment.nucleus().as_str()))
        .unwrap_or(ReportNucleus::H1);
    if matches!(spec.experiment, Experiment1DKind::Carbon13Decoupled) {
        proton_decoupled = true;
    }

    let mol_opt = load_octet_molecule_arg(mol_path.as_deref(), smiles_arg.as_deref())?;

    let region_specs: Vec<IntegralRegionSpec> = if raw_regions.is_empty() {
        auto_discover_multiplet_regions(&spec, region_baseline)
    } else {
        raw_regions
            .iter()
            .map(|s| parse_region_arg(s, region_baseline))
            .collect::<Result<Vec<_>, _>>()?
    };

    if region_specs.is_empty() {
        return Err("no signal regions detected or specified for `nmr1d multiplet`".to_string());
    }

    // Default normalization: if a molecule was supplied and no explicit normalization flag was passed,
    // normalize to the molecule's total non-exchangeable/implicit+explicit 1H count on 1H spectra.
    let active_norm = if let Some(nm) = norm_mode {
        nm
    } else if rep_nucleus == ReportNucleus::H1 {
        if let Some(ref mol) = mol_opt {
            let total_h: usize = (0..mol.atoms.len())
                .map(|idx| {
                    if mol.atoms[idx].z == 1 {
                        1usize
                    } else {
                        mol.implicit_hydrogens(idx) as usize
                    }
                })
                .sum();
            if total_h > 0 {
                NormalizationMode::TotalProtons {
                    total_protons: total_h as f64,
                }
            } else {
                NormalizationMode::None
            }
        } else {
            NormalizationMode::None
        }
    } else {
        NormalizationMode::None
    };

    let ppm_vec: Vec<f64> = (0..spec.len()).map(|idx| spec.ppm_at(idx)).collect();
    let int_report =
        integrate_regions(&ppm_vec, &spec.real, &region_specs, active_norm, None, None)
            .map_err(|e| format!("integration failed: {e}"))?;

    let mcfg = MultipletConfig::default();
    let is_normalized = !matches!(active_norm, NormalizationMode::None);

    let mut analyses: Vec<MultipletAnalysis> = Vec::with_capacity(int_report.regions.len());
    let mut reported_signals: Vec<ReportedSignal> = Vec::with_capacity(int_report.regions.len());

    for reg in &int_report.regions {
        let mut ma =
            analyze_multiplet_region(&ppm_vec, &spec.real, reg.ppm_low, reg.ppm_high, mhz, &mcfg)
                .map_err(|e| {
                format!(
                    "multiplet analysis failed in [{:.3}, {:.3}] ppm: {e}",
                    reg.ppm_low, reg.ppm_high
                )
            })?;
        let h_count = if is_normalized && reg.nearest_integer_h > 0 {
            Some(reg.nearest_integer_h)
        } else {
            None
        };
        ma.proton_count = h_count;
        let sig = if rep_nucleus == ReportNucleus::C13 && proton_decoupled {
            let mut ds = ReportedSignal::new_decoupled(ma.center_ppm);
            ds.assignment = reg.label.clone();
            ds
        } else {
            ReportedSignal::from_analysis(&ma, h_count, reg.label.clone())
        };
        reported_signals.push(sig);
        analyses.push(ma);
    }

    let assignment_table = mol_opt.as_ref().map(|mol| {
        let tbl = auto_assign_1h_multiplets(mol, &analyses, Some(&solvent));
        // Backfill assignment labels onto `reported_signals` when unlabeled.
        for link in &tbl.links {
            if let Some(sig) = reported_signals.get_mut(link.multiplet_id) {
                if sig.assignment.is_none() {
                    sig.assignment = link.annotation.clone();
                }
            }
        }
        tbl
    });

    let journal_report = JournalNmrReport {
        nucleus: rep_nucleus,
        proton_decoupled,
        mhz,
        solvent: solvent.clone(),
        signals: reported_signals,
    };

    let formatted_primary = format_journal_nmr_report(&journal_report, style, encoding);
    let mut formatted_styles = BTreeMap::new();
    for (lbl, st) in [
        ("acs", PublicationStyle::Acs),
        ("joc", PublicationStyle::Joc),
        ("rsc", PublicationStyle::Rsc),
        ("nature", PublicationStyle::Nature),
    ] {
        formatted_styles.insert(
            lbl.to_string(),
            format_journal_nmr_report(&journal_report, st, encoding),
        );
    }

    if let Some(ref tsv_path) = out_path {
        ensure_parent_dir(tsv_path)?;
        let mut tsv = String::from(
            "index\tppm_high\tppm_low\tcenter_ppm\tclass\tj_hz\tabs_integral\tnorm_integral\tnorm_sigma\tnearest_h\tis_roofed\tinner_outer_ratio\tlabel\n",
        );
        for (reg, ma) in int_report.regions.iter().zip(analyses.iter()) {
            let j_csv: Vec<String> = ma
                .j_values_hz()
                .into_iter()
                .map(|j| format!("{j:.2}"))
                .collect();
            tsv.push_str(&format!(
                "{}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{:.6e}\t{:.4}\t{:.4}\t{}\t{}\t{:.3}\t{}\n",
                reg.index,
                reg.ppm_high,
                reg.ppm_low,
                ma.center_ppm,
                ma.label,
                j_csv.join(","),
                reg.abs_integral,
                reg.norm_integral,
                reg.norm_sigma,
                reg.nearest_integer_h,
                ma.leaning.is_roofed,
                ma.leaning.inner_to_outer_ratio,
                reg.label.as_deref().unwrap_or("")
            ));
        }
        fs::write(tsv_path, tsv)
            .map_err(|e| format!("failed to write {}: {e}", tsv_path.display()))?;
    }

    if let Some(ref lpath) = links_out {
        let tbl = assignment_table
            .as_ref()
            .ok_or("`--links-out` requires `--mol <file>` or `--smiles <SMILES>`")?;
        ensure_parent_dir(lpath)?;
        let lext = lpath
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lext == "json" {
            let js = serde_json::to_string_pretty(tbl)
                .map_err(|e| format!("failed to serialize assignment table JSON: {e}"))?;
            fs::write(lpath, js)
                .map_err(|e| format!("failed to write {}: {e}", lpath.display()))?;
        } else {
            fs::write(lpath, format!("{}\n", tbl.to_tsv()))
                .map_err(|e| format!("failed to write {}: {e}", lpath.display()))?;
        }
    }

    if let Some(ref rpath) = report_out {
        ensure_parent_dir(rpath)?;
        fs::write(rpath, format!("{formatted_primary}\n"))
            .map_err(|e| format!("failed to write {}: {e}", rpath.display()))?;
    }

    let full_report = MultipletCliReport {
        spectrum_name: spec.name,
        nucleus: rep_nucleus,
        mhz,
        solvent,
        noise_rms: int_report.noise_rms,
        scale_factor: int_report.scale_factor,
        integrated_regions: int_report.regions,
        multiplets: analyses,
        journal_report,
        formatted_primary: formatted_primary.clone(),
        formatted_styles,
        assignment_table,
    };

    if let Some(ref js_path) = json_out {
        ensure_parent_dir(js_path)?;
        let js = serde_json::to_string_pretty(&full_report)
            .map_err(|e| format!("failed to serialize multiplet JSON: {e}"))?;
        fs::write(js_path, js)
            .map_err(|e| format!("failed to write {}: {e}", js_path.display()))?;
    }

    println!("{formatted_primary}");
    Ok(())
}

// ============================================================================
// Subcommand 3: `ferric nmr1d qnmr`
// ============================================================================

/// Multi-tube replicate schema accepted by `ferric nmr1d qnmr --replicates-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QnmrReplicateTubeInput {
    pub analyte: QnmrAnalyteSpec,
    pub standard: QnmrStandardSpec,
}

#[derive(Debug, Clone)]
struct AnalyteRegionCliSpec {
    ppm_a: f64,
    ppm_b: f64,
    protons_n: usize,
    label: Option<String>,
    t1_s: Option<f64>,
}

fn parse_analyte_region_arg(s: &str) -> Result<AnalyteRegionCliSpec, String> {
    // `<ppm_a>:<ppm_b>:<protons>[:<label>][:<t1_s>]`
    let parts: Vec<&str> = s.split(':').map(str::trim).collect();
    if parts.len() < 3 || parts.len() > 5 {
        return Err(format!(
            "`--analyte-region` expects `<ppm_a>:<ppm_b>:<protons>[:<label>][:<t1_s>]`, got {s:?}"
        ));
    }
    let ppm_a = parts[0]
        .parse::<f64>()
        .map_err(|_| format!("invalid ppm_a in `--analyte-region` {s:?}"))?;
    let ppm_b = parts[1]
        .parse::<f64>()
        .map_err(|_| format!("invalid ppm_b in `--analyte-region` {s:?}"))?;
    let protons_n = parts[2]
        .parse::<usize>()
        .map_err(|_| format!("invalid protons in `--analyte-region` {s:?}"))?;
    let label = parts
        .get(3)
        .filter(|v| !v.is_empty())
        .map(|v| (*v).to_string());
    let t1_s = match parts.get(4).filter(|v| !v.is_empty()) {
        Some(v) => Some(
            v.parse::<f64>()
                .map_err(|_| format!("invalid t1_s in `--analyte-region` {s:?}"))?,
        ),
        None => None,
    };
    Ok(AnalyteRegionCliSpec {
        ppm_a,
        ppm_b,
        protons_n,
        label,
        t1_s,
    })
}

fn parse_direct_signal_arg(s: &str) -> Result<QnmrAnalyteSignal, String> {
    // `<protons>:<integral>[:<sigma>][:<label>][:<t1_s>]`
    let parts: Vec<&str> = s.split(':').map(str::trim).collect();
    if parts.len() < 2 || parts.len() > 5 {
        return Err(format!(
            "`--signal` expects `<protons>:<integral>[:<sigma>][:<label>][:<t1_s>]`, got {s:?}"
        ));
    }
    let protons_n = parts[0]
        .parse::<usize>()
        .map_err(|_| format!("invalid protons in `--signal` {s:?}"))?;
    let integral = parts[1]
        .parse::<f64>()
        .map_err(|_| format!("invalid integral in `--signal` {s:?}"))?;
    let sigma = match parts.get(2).filter(|v| !v.is_empty()) {
        Some(v) => v
            .parse::<f64>()
            .map_err(|_| format!("invalid sigma in `--signal` {s:?}"))?,
        None => 0.0,
    };
    let mut sig = QnmrAnalyteSignal::new(protons_n, integral, sigma);
    sig.label = parts
        .get(3)
        .filter(|v| !v.is_empty())
        .map(|v| (*v).to_string());
    if let Some(t1_str) = parts.get(4).filter(|v| !v.is_empty()) {
        let t1 = t1_str
            .parse::<f64>()
            .map_err(|_| format!("invalid t1_s in `--signal` {s:?}"))?;
        sig.t1_s = Some(t1);
    }
    Ok(sig)
}

fn run_nmr1d_qnmr(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", nmr1d_usage());
        return Ok(());
    }

    let mut in_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut replicates_json: Option<PathBuf> = None;

    let mut std_crm: Option<String> = None;
    let mut std_name: Option<String> = None;
    let mut std_mw: Option<f64> = None;
    let mut std_mw_sigma: f64 = 0.0;
    let mut std_mass_mg: Option<f64> = None;
    let mut std_mass_sigma_mg: f64 = 0.0;
    let mut std_purity_frac: Option<f64> = None;
    let mut std_purity_sigma_frac: f64 = 0.0;
    let mut std_protons: Option<usize> = None;
    let mut std_integral: Option<f64> = None;
    let mut std_integral_sigma: f64 = 0.0;
    let mut std_t1_s: Option<f64> = None;
    let mut std_region: Option<(f64, f64)> = None;

    let mut analyte_name = String::from("Analyte");
    let mut analyte_mw: Option<f64> = None;
    let mut analyte_mw_sigma: f64 = 0.0;
    let mut analyte_mass_mg: Option<f64> = None;
    let mut analyte_mass_sigma_mg: f64 = 0.0;
    let mut volume_ml: Option<f64> = None;
    let mut volume_sigma_ml: Option<f64> = None;

    let mut direct_signals: Vec<QnmrAnalyteSignal> = Vec::new();
    let mut analyte_regions: Vec<AnalyteRegionCliSpec> = Vec::new();

    let mut d1_s: Option<f64> = None;
    let mut aq_s: f64 = 3.0;
    let mut flip_deg: f64 = 90.0;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--in`")?;
                in_path = Some(PathBuf::from(v));
            }
            "--out" | "-o" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--out`")?;
                out_path = Some(PathBuf::from(v));
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--json-out`")?;
                json_out = Some(PathBuf::from(v));
            }
            "--replicates-json" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--replicates-json`")?;
                replicates_json = Some(PathBuf::from(v));
            }
            "--std-crm" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-crm`")?;
                std_crm = Some(v.clone());
            }
            "--std-name" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-name`")?;
                std_name = Some(v.clone());
            }
            "--std-mw" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-mw`")?;
                std_mw = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--std-mw` {v:?}"))?,
                );
            }
            "--std-mw-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-mw-sigma`")?;
                std_mw_sigma = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-mw-sigma` {v:?}"))?;
            }
            "--std-mass-mg" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-mass-mg`")?;
                std_mass_mg = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--std-mass-mg` {v:?}"))?,
                );
            }
            "--std-mass-sigma-mg" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--std-mass-sigma-mg`")?;
                std_mass_sigma_mg = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-mass-sigma-mg` {v:?}"))?;
            }
            "--std-purity" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-purity`")?;
                let p = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-purity` {v:?}"))?;
                std_purity_frac = Some(if p > 1.000_001 { p / 100.0 } else { p });
            }
            "--std-purity-pct" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-purity-pct`")?;
                let p = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-purity-pct` {v:?}"))?;
                std_purity_frac = Some(p / 100.0);
            }
            "--std-purity-sigma" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--std-purity-sigma`")?;
                std_purity_sigma_frac = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-purity-sigma` {v:?}"))?;
            }
            "--std-purity-sigma-pct" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--std-purity-sigma-pct`")?;
                let p = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-purity-sigma-pct` {v:?}"))?;
                std_purity_sigma_frac = p / 100.0;
            }
            "--std-protons" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-protons`")?;
                std_protons = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid `--std-protons` {v:?}"))?,
                );
            }
            "--std-integral" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-integral`")?;
                std_integral = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--std-integral` {v:?}"))?,
                );
            }
            "--std-integral-sigma" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--std-integral-sigma`")?;
                std_integral_sigma = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--std-integral-sigma` {v:?}"))?;
            }
            "--std-t1" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-t1`")?;
                std_t1_s = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--std-t1` {v:?}"))?,
                );
            }
            "--std-region" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--std-region`")?;
                std_region = Some(parse_ppm_pair(v, "--std-region")?);
            }
            "--analyte-name" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--analyte-name`")?;
                analyte_name = v.clone();
            }
            "--analyte-mw" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--analyte-mw`")?;
                analyte_mw = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--analyte-mw` {v:?}"))?,
                );
            }
            "--analyte-mw-sigma" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--analyte-mw-sigma`")?;
                analyte_mw_sigma = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--analyte-mw-sigma` {v:?}"))?;
            }
            "--analyte-mass-mg" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--analyte-mass-mg`")?;
                analyte_mass_mg = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--analyte-mass-mg` {v:?}"))?,
                );
            }
            "--analyte-mass-sigma-mg" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--analyte-mass-sigma-mg`")?;
                analyte_mass_sigma_mg = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--analyte-mass-sigma-mg` {v:?}"))?;
            }
            "--volume-ml" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--volume-ml`")?;
                volume_ml = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--volume-ml` {v:?}"))?,
                );
            }
            "--volume-sigma-ml" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--volume-sigma-ml`")?;
                volume_sigma_ml = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--volume-sigma-ml` {v:?}"))?,
                );
            }
            "--signal" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--signal`")?;
                direct_signals.push(parse_direct_signal_arg(v)?);
            }
            "--analyte-region" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--analyte-region`")?;
                analyte_regions.push(parse_analyte_region_arg(v)?);
            }
            "--d1-s" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--d1-s`")?;
                d1_s = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid `--d1-s` {v:?}"))?,
                );
            }
            "--aq-s" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--aq-s`")?;
                aq_s = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--aq-s` {v:?}"))?;
            }
            "--flip-deg" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--flip-deg`")?;
                flip_deg = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--flip-deg` {v:?}"))?;
            }
            other => {
                return Err(format!(
                    "unknown `nmr1d qnmr` option {other:?}\n\n{}",
                    nmr1d_usage()
                ));
            }
        }
        i += 1;
    }

    let acq_opt = d1_s.map(|d1| QnmrAcquisitionParams {
        recycle_delay_d1_s: d1,
        acquisition_time_aq_s: aq_s,
        pulse_flip_angle_deg: flip_deg,
    });

    let report: QnmrPurityReport = if let Some(ref rep_path) = replicates_json {
        let txt = fs::read_to_string(rep_path)
            .map_err(|e| format!("failed to read {}: {e}", rep_path.display()))?;
        let tubes_vec: Vec<QnmrReplicateTubeInput> = serde_json::from_str(&txt)
            .map_err(|e| format!("invalid replicates JSON in {}: {e}", rep_path.display()))?;
        let pairs: Vec<(QnmrAnalyteSpec, QnmrStandardSpec)> = tubes_vec
            .into_iter()
            .map(|t| (t.analyte, t.standard))
            .collect();
        calculate_qnmr_replicates(&pairs, acq_opt.as_ref())
            .map_err(|e| format!("qNMR replicate calculation failed: {e}"))?
    } else {
        if let Some(ref crm_key) = std_crm {
            let crm = qnmr_certified_standards()
                .iter()
                .find(|c| {
                    c.abbreviation.eq_ignore_ascii_case(crm_key)
                        || c.name.eq_ignore_ascii_case(crm_key)
                })
                .ok_or_else(|| {
                    format!(
                        "unknown `--std-crm` {crm_key:?} (supported: DMSO2, MA, TMB, DMT, BA, DNBA)"
                    )
                })?;
            if std_name.is_none() {
                std_name = Some(crm.name.to_string());
            }
            if std_mw.is_none() {
                std_mw = Some(crm.mw_g_mol);
            }
            if std_protons.is_none() {
                std_protons = Some(crm.protons_n);
            }
            if std_t1_s.is_none() {
                std_t1_s = Some(crm.typical_t1_s);
            }
        }

        // Integrate directly from 1D spectrum if `--in` is provided.
        if let Some(ref sp_path) = in_path {
            let spec = load_processed_spectrum_1d(sp_path, None)?;
            let ppm_vec: Vec<f64> = (0..spec.len()).map(|idx| spec.ppm_at(idx)).collect();
            let mut reg_specs = Vec::new();
            let has_std_reg = if let Some((lo, hi)) = std_region {
                reg_specs.push(IntegralRegionSpec::new(hi, lo).with_label("InternalStd"));
                true
            } else {
                false
            };
            for ar in &analyte_regions {
                let mut rs = IntegralRegionSpec::new(ar.ppm_a, ar.ppm_b);
                if let Some(ref lbl) = ar.label {
                    rs = rs.with_label(lbl.clone());
                }
                reg_specs.push(rs);
            }
            if !reg_specs.is_empty() {
                let irep = integrate_regions(
                    &ppm_vec,
                    &spec.real,
                    &reg_specs,
                    NormalizationMode::None,
                    None,
                    None,
                )
                .map_err(|e| format!("qNMR spectral integration failed: {e}"))?;
                let mut offset = 0usize;
                if has_std_reg {
                    let sreg = &irep.regions[0];
                    std_integral = Some(sreg.abs_integral);
                    std_integral_sigma = sreg.abs_sigma;
                    offset = 1;
                }
                for (ar, reg) in analyte_regions.iter().zip(irep.regions.iter().skip(offset)) {
                    let mut sig =
                        QnmrAnalyteSignal::new(ar.protons_n, reg.abs_integral, reg.abs_sigma);
                    sig.label = ar.label.clone();
                    sig.shift_ppm = Some(0.5 * (reg.ppm_low + reg.ppm_high));
                    sig.t1_s = ar.t1_s;
                    direct_signals.push(sig);
                }
            }
        }

        let s_name = std_name.unwrap_or_else(|| "Internal Standard".to_string());
        let s_mw = std_mw.ok_or("`nmr1d qnmr` requires `--std-mw <g_mol>` or `--std-crm <CRM>`")?;
        let s_mass = std_mass_mg.ok_or("`nmr1d qnmr` requires `--std-mass-mg <mg>`")?;
        let s_pur = std_purity_frac.unwrap_or(1.0);
        let s_prot =
            std_protons.ok_or("`nmr1d qnmr` requires `--std-protons <N>` or `--std-crm <CRM>`")?;
        let s_int = std_integral
            .ok_or("`nmr1d qnmr` requires `--std-integral <I>` or (`--in <spec>` + `--std-region <lo:hi>`)")?;

        let a_mw = analyte_mw.ok_or("`nmr1d qnmr` requires `--analyte-mw <g_mol>`")?;
        let a_mass = analyte_mass_mg.ok_or("`nmr1d qnmr` requires `--analyte-mass-mg <mg>`")?;
        if direct_signals.is_empty() {
            return Err(
                "`nmr1d qnmr` requires at least one `--signal <H:integral...>` or `--analyte-region <lo:hi:H...>`"
                    .to_string(),
            );
        }

        let standard = QnmrStandardSpec {
            name: s_name,
            mw_g_mol: s_mw,
            mw_sigma_g_mol: std_mw_sigma,
            mass_mg: s_mass,
            mass_sigma_mg: std_mass_sigma_mg,
            purity_fraction: s_pur,
            purity_sigma_fraction: std_purity_sigma_frac,
            protons_n: s_prot,
            integral: s_int,
            integral_sigma: std_integral_sigma,
            t1_s: std_t1_s,
        };
        let analyte = QnmrAnalyteSpec {
            name: analyte_name.clone(),
            mw_g_mol: a_mw,
            mw_sigma_g_mol: analyte_mw_sigma,
            mass_mg: a_mass,
            mass_sigma_mg: analyte_mass_sigma_mg,
            signals: direct_signals,
            solution_volume_ml: volume_ml,
            solution_volume_sigma_ml: volume_sigma_ml,
        };

        calculate_qnmr_purity(&analyte, &standard, acq_opt.as_ref())
            .map_err(|e| format!("qNMR calculation failed: {e}"))?
    };

    if let Some(ref tsv_path) = out_path {
        ensure_parent_dir(tsv_path)?;
        let mut tsv = String::from(
            "analyte\tpurity_percent\tcombined_uncertainty_percent\texpanded_uncertainty_k2_percent\tmolar_concentration_mm\treplicate_count\treplicate_rsd_percent\tt1_recycle_warning\n",
        );
        tsv.push_str(&format!(
            "{}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}\n",
            analyte_name,
            report.purity_percent,
            report.combined_uncertainty_percent,
            report.expanded_uncertainty_k2_percent,
            report
                .molar_concentration_mm
                .map(|c| format!("{c:.4}"))
                .unwrap_or_default(),
            report.replicate_count,
            report
                .replicate_rsd_percent
                .map(|r| format!("{r:.4}"))
                .unwrap_or_default(),
            report.t1_recycle_warning
        ));
        fs::write(tsv_path, tsv)
            .map_err(|e| format!("failed to write {}: {e}", tsv_path.display()))?;
    }

    if let Some(ref js_path) = json_out {
        ensure_parent_dir(js_path)?;
        let js = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize qNMR report JSON: {e}"))?;
        fs::write(js_path, js)
            .map_err(|e| format!("failed to write {}: {e}", js_path.display()))?;
    }

    println!(
        "nmr1d qnmr: {} purity = {:.3}% +/- {:.3}% (k=2, 95% CI; u_c = {:.3}%){}{}",
        analyte_name,
        report.purity_percent,
        report.expanded_uncertainty_k2_percent,
        report.combined_uncertainty_percent,
        report
            .molar_concentration_mm
            .map(|c| format!(", [C] = {c:.3} mM"))
            .unwrap_or_default(),
        if report.t1_recycle_warning {
            " [WARNING: T_rep < 5*T1]"
        } else {
            ""
        }
    );
    Ok(())
}

// ============================================================================
// Subcommand 4: `ferric nmr1d qm-fit`
// ============================================================================

const MAX_QM_FIT_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_QM_FIT_POINTS: usize = 2_097_152;

fn default_spin_active() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct QmSpinInputJson {
    label: String,
    shift_ppm: f64,
    #[serde(default = "default_spin_active")]
    active: bool,
    #[serde(default)]
    fixed_shift: bool,
    #[serde(default)]
    shift_group: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct QmCouplingInputJson {
    spin_i: usize,
    spin_j: usize,
    j_hz: f64,
    #[serde(default)]
    fixed: bool,
    #[serde(default)]
    coupling_group: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct QmSpinSystemInputJson {
    spins: Vec<QmSpinInputJson>,
    #[serde(default)]
    couplings: Vec<QmCouplingInputJson>,
    #[serde(default, alias = "obs_mhz", alias = "mhz")]
    field_mhz: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct QmLineshapeInputJson {
    #[serde(default = "default_fwhm_hz")]
    fwhm_hz: f64,
    #[serde(default)]
    gaussian_fraction: f64,
    #[serde(default = "default_scale")]
    scale: f64,
    #[serde(default)]
    baseline_offset: f64,
    #[serde(default)]
    baseline_slope: f64,
}

fn default_fwhm_hz() -> f64 {
    1.0
}

fn default_scale() -> f64 {
    1.0
}

impl From<QmLineshapeInputJson> for QmLineshapeConfig {
    fn from(v: QmLineshapeInputJson) -> Self {
        Self {
            fwhm_hz: v.fwhm_hz,
            gaussian_fraction: v.gaussian_fraction,
            scale: v.scale,
            baseline_offset: v.baseline_offset,
            baseline_slope: v.baseline_slope,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct QmFitConfigInputJson {
    max_iters: usize,
    lambda_init: f64,
    tol_cost: f64,
    tol_step: f64,
    fit_shifts: bool,
    fit_couplings: bool,
    fit_fwhm: bool,
    fit_gaussian_fraction: bool,
    fit_baseline: bool,
    try_sign_flips: bool,
    assess_sign_identifiability: bool,
    shift_bounds_ppm: Option<(f64, f64)>,
    j_bound_hz: f64,
}

impl Default for QmFitConfigInputJson {
    fn default() -> Self {
        let d = QmFitConfig::default();
        Self {
            max_iters: d.max_iters,
            lambda_init: d.lambda_init,
            tol_cost: d.tol_cost,
            tol_step: d.tol_step,
            fit_shifts: d.fit_shifts,
            fit_couplings: d.fit_couplings,
            fit_fwhm: d.fit_fwhm,
            fit_gaussian_fraction: d.fit_gaussian_fraction,
            fit_baseline: d.fit_baseline,
            try_sign_flips: d.try_sign_flips,
            assess_sign_identifiability: d.assess_sign_identifiability,
            shift_bounds_ppm: d.shift_bounds_ppm,
            j_bound_hz: d.j_bound_hz,
        }
    }
}

impl From<QmFitConfigInputJson> for QmFitConfig {
    fn from(v: QmFitConfigInputJson) -> Self {
        Self {
            max_iters: v.max_iters,
            lambda_init: v.lambda_init,
            tol_cost: v.tol_cost,
            tol_step: v.tol_step,
            fit_shifts: v.fit_shifts,
            fit_couplings: v.fit_couplings,
            fit_fwhm: v.fit_fwhm,
            fit_gaussian_fraction: v.fit_gaussian_fraction,
            fit_baseline: v.fit_baseline,
            try_sign_flips: v.try_sign_flips,
            assess_sign_identifiability: v.assess_sign_identifiability,
            shift_bounds_ppm: v.shift_bounds_ppm,
            j_bound_hz: v.j_bound_hz,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct QmSpinBundleJson {
    #[serde(alias = "initial", alias = "system", alias = "initial_system")]
    spin_system: Option<QmSpinSystemInputJson>,
    #[serde(default)]
    spins: Option<Vec<QmSpinInputJson>>,
    #[serde(default)]
    couplings: Vec<QmCouplingInputJson>,
    #[serde(default, alias = "obs_mhz", alias = "mhz")]
    field_mhz: Option<f64>,
    #[serde(default, alias = "initial_lineshape")]
    lineshape: Option<QmLineshapeInputJson>,
    #[serde(default, alias = "config")]
    fit_config: Option<QmFitConfigInputJson>,
    #[serde(default)]
    region: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Deserialize)]
struct QmSpectrumJson {
    #[serde(default)]
    name: Option<String>,
    #[serde(alias = "ppm")]
    ppm_grid: Vec<f64>,
    #[serde(alias = "real", alias = "intensity", alias = "intensities")]
    observed: Vec<f64>,
    #[serde(default, alias = "obs_mhz", alias = "mhz")]
    field_mhz: Option<f64>,
    #[serde(default, alias = "initial", alias = "system", alias = "initial_system")]
    spin_system: Option<QmSpinSystemInputJson>,
    #[serde(default)]
    spins: Option<Vec<QmSpinInputJson>>,
    #[serde(default)]
    couplings: Vec<QmCouplingInputJson>,
    #[serde(default, alias = "initial_lineshape")]
    lineshape: Option<QmLineshapeInputJson>,
    #[serde(default, alias = "config")]
    fit_config: Option<QmFitConfigInputJson>,
    #[serde(default)]
    region: Option<(f64, f64)>,
}

fn default_true_cli() -> bool {
    true
}

/// Structured JSON report emitted by `ferric nmr1d qm-fit --json-out`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QmFitCliReport {
    pub spectrum_name: String,
    pub field_mhz: f64,
    pub num_points: usize,
    pub ppm_min: f64,
    pub ppm_max: f64,
    pub initial_system: QmSpinSystem,
    pub fit_config: QmFitConfig,
    pub fit_result: QmFitResult,
    #[serde(default)]
    pub stop_reason: QmStopReason,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default = "default_true_cli")]
    pub sign_statuses_reliable: bool,
    pub ppm_grid: Vec<f64>,
    pub observed_trace: Vec<f64>,
}

struct LoadedQmSpectrumInput {
    name: String,
    ppm_grid: Vec<f64>,
    observed: Vec<f64>,
    explicit_mhz: Option<f64>,
    embedded_bundle: Option<QmSpinBundleJson>,
}

fn read_bounded_text(path: &Path, label: &str) -> Result<String, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("failed to stat {label} {}: {e}", path.display()))?;
    if meta.len() > MAX_QM_FIT_FILE_BYTES {
        return Err(format!(
            "{label} {} ({} bytes) exceeds {} bytes limit",
            path.display(),
            meta.len(),
            MAX_QM_FIT_FILE_BYTES
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("failed to read {label} {}: {e}", path.display()))
}

struct ParsedFreqTsv {
    name: String,
    nucleus: Option<String>,
    solvent: Option<String>,
    explicit_mhz: Option<f64>,
    ppm: Vec<f64>,
    observed: Vec<f64>,
    fitted: Vec<f64>,
    residual: Vec<f64>,
}

fn try_parse_freq_tsv_columns(
    text: &str,
    fallback_name: &str,
) -> Result<Option<ParsedFreqTsv>, String> {
    let mut meta: BTreeMap<String, String> = BTreeMap::new();
    let mut header_cols: Vec<String> = Vec::new();
    let mut header_seen = false;
    let mut ppm_col = 0usize;
    let mut obs_col = 1usize;
    let mut fit_col: Option<usize> = None;
    let mut res_col: Option<usize> = None;
    let mut ppm_grid = Vec::new();
    let mut observed = Vec::new();
    let mut fitted = Vec::new();
    let mut residual = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            for part in comment.split([';', ',']) {
                if let Some((k, v)) = part.split_once('=') {
                    meta.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                }
            }
            continue;
        }
        let fields: Vec<&str> = line
            .split(['\t', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if fields.len() < 2 {
            return Err(format!(
                "malformed 1D TSV row at line {} (expected >= 2 columns): {line:?}",
                line_idx + 1
            ));
        }
        if ppm_grid.is_empty() && !header_seen && fields[0].parse::<f64>().is_err() {
            header_cols = fields.iter().map(|s| s.to_ascii_lowercase()).collect();
            header_seen = true;
            ppm_col = header_cols
                .iter()
                .position(|c| matches!(c.as_str(), "ppm" | "shift" | "shift_ppm"))
                .unwrap_or(0);
            obs_col = header_cols
                .iter()
                .position(|c| matches!(c.as_str(), "real" | "observed" | "obs" | "intensity"))
                .unwrap_or(1);
            fit_col = header_cols
                .iter()
                .position(|c| matches!(c.as_str(), "fitted" | "fit"));
            res_col = header_cols
                .iter()
                .position(|c| matches!(c.as_str(), "residual" | "res"));
            continue;
        }
        if ppm_grid.len() >= MAX_QM_FIT_POINTS {
            return Err(format!(
                "1D TSV input exceeds {MAX_QM_FIT_POINTS} points limit"
            ));
        }
        let required_cols = [Some(ppm_col), Some(obs_col), fit_col, res_col]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or(1)
            + 1;
        if fields.len() < required_cols {
            return Err(format!(
                "malformed 1D TSV row at line {} (expected >= {required_cols} columns): {line:?}",
                line_idx + 1
            ));
        }
        let parse_finite_col = |col: usize, col_name: &str| -> Result<f64, String> {
            let val = fields[col].parse::<f64>().map_err(|e| {
                format!(
                    "invalid {col_name} value {:?} at line {}: {e}",
                    fields[col],
                    line_idx + 1
                )
            })?;
            if !val.is_finite() {
                return Err(format!(
                    "non-finite {col_name} value at TSV line {}",
                    line_idx + 1
                ));
            }
            Ok(val)
        };
        let ppm = parse_finite_col(ppm_col, "ppm")?;
        let obs = parse_finite_col(obs_col, "intensity")?;
        if let Some(fc) = fit_col {
            fitted.push(parse_finite_col(fc, "fitted")?);
        }
        if let Some(rc) = res_col {
            residual.push(parse_finite_col(rc, "residual")?);
        }
        ppm_grid.push(ppm);
        observed.push(obs);
    }

    let first_col = header_cols.first().map(String::as_str).unwrap_or("");
    let is_fid = meta
        .get("domain")
        .is_some_and(|d| d.eq_ignore_ascii_case("time") || d.eq_ignore_ascii_case("fid"))
        || matches!(first_col, "t" | "t_s" | "time" | "time_s" | "sample");
    if is_fid {
        return Ok(None);
    }
    if ppm_grid.len() < 5 {
        return Err("1D TSV spectrum requires at least 5 numeric points".to_string());
    }

    let explicit_mhz = meta
        .get("obs_mhz")
        .or_else(|| meta.get("field_mhz"))
        .or_else(|| meta.get("mhz"))
        .map(|s| {
            s.parse::<f64>()
                .map_err(|_| format!("invalid obs_mhz metadata {s:?} in TSV header"))
        })
        .transpose()?;
    if let Some(m) = explicit_mhz {
        if !m.is_finite() || m <= 0.0 {
            return Err(format!("TSV metadata obs_mhz={m} must be finite and > 0"));
        }
    }
    let name = meta
        .get("name")
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| fallback_name.to_string());
    let nucleus = meta.get("nucleus").filter(|s| !s.is_empty()).cloned();
    let solvent = meta
        .get("solvent")
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        .cloned();

    Ok(Some(ParsedFreqTsv {
        name,
        nucleus,
        solvent,
        explicit_mhz,
        ppm: ppm_grid,
        observed,
        fitted,
        residual,
    }))
}

fn try_parse_freq_tsv(
    text: &str,
    fallback_name: &str,
) -> Result<Option<LoadedQmSpectrumInput>, String> {
    Ok(
        try_parse_freq_tsv_columns(text, fallback_name)?.map(|parsed| LoadedQmSpectrumInput {
            name: parsed.name,
            ppm_grid: parsed.ppm,
            observed: parsed.observed,
            explicit_mhz: parsed.explicit_mhz,
            embedded_bundle: None,
        }),
    )
}

fn load_qm_spectrum_input(
    path: &Path,
    mhz_override: Option<f64>,
) -> Result<LoadedQmSpectrumInput, String> {
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("qm_spectrum")
        .to_string();

    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "json" {
            let txt = read_bounded_text(path, "spectrum JSON")?;
            let val: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
            let obj = val
                .as_object()
                .ok_or_else(|| format!("{} must contain a JSON object", path.display()))?;
            if obj.contains_key("ppm_grid") || obj.contains_key("ppm") {
                let parsed: QmSpectrumJson = serde_json::from_value(val)
                    .map_err(|e| format!("invalid QM spectrum JSON {}: {e}", path.display()))?;
                if parsed.ppm_grid.len() != parsed.observed.len() || parsed.ppm_grid.len() < 5 {
                    return Err(format!(
                        "{}: ppm_grid ({}) and observed ({}) must have identical length >= 5",
                        path.display(),
                        parsed.ppm_grid.len(),
                        parsed.observed.len()
                    ));
                }
                if parsed.ppm_grid.len() > MAX_QM_FIT_POINTS {
                    return Err(format!(
                        "{} exceeds {MAX_QM_FIT_POINTS} points limit",
                        path.display()
                    ));
                }
                let has_embedded = parsed.spin_system.is_some() || parsed.spins.is_some();
                let embedded_bundle = has_embedded.then_some(QmSpinBundleJson {
                    spin_system: parsed.spin_system,
                    spins: parsed.spins,
                    couplings: parsed.couplings,
                    field_mhz: parsed.field_mhz,
                    lineshape: parsed.lineshape,
                    fit_config: parsed.fit_config,
                    region: parsed.region,
                });
                return Ok(LoadedQmSpectrumInput {
                    name: parsed.name.unwrap_or(fallback_name),
                    ppm_grid: parsed.ppm_grid,
                    observed: parsed.observed,
                    explicit_mhz: parsed.field_mhz,
                    embedded_bundle,
                });
            }
        } else if matches!(ext.as_str(), "tsv" | "csv" | "txt") {
            let txt = read_bounded_text(path, "spectrum TSV")?;
            if let Some(loaded) = try_parse_freq_tsv(&txt, &fallback_name)? {
                return Ok(loaded);
            }
        }
    }

    let spec = load_processed_spectrum_1d(path, mhz_override)?;
    let ppm_grid: Vec<f64> = (0..spec.len()).map(|idx| spec.ppm_at(idx)).collect();
    Ok(LoadedQmSpectrumInput {
        name: spec.name,
        ppm_grid,
        observed: spec.real,
        explicit_mhz: Some(spec.axis.obs_mhz),
        embedded_bundle: None,
    })
}

fn load_qm_spin_bundle(path: &Path) -> Result<QmSpinBundleJson, String> {
    let txt = read_bounded_text(path, "spin-system JSON")?;
    serde_json::from_str::<QmSpinBundleJson>(&txt)
        .map_err(|e| format!("invalid spin-system JSON {}: {e}", path.display()))
}

fn build_qm_spin_system(
    bundle: &QmSpinBundleJson,
    mhz_override: Option<f64>,
    spec_mhz: Option<f64>,
) -> Result<QmSpinSystem, String> {
    let (spins_in, couplings_in, bundle_mhz) = if let Some(ref sys) = bundle.spin_system {
        (
            sys.spins.as_slice(),
            sys.couplings.as_slice(),
            sys.field_mhz.or(bundle.field_mhz),
        )
    } else if let Some(ref spins) = bundle.spins {
        (
            spins.as_slice(),
            bundle.couplings.as_slice(),
            bundle.field_mhz,
        )
    } else {
        return Err(
            "spin-system JSON must contain `spins` or a nested `spin_system` object".to_string(),
        );
    };

    let field_mhz = mhz_override.or(bundle_mhz).or(spec_mhz).ok_or(
        "`nmr1d qm-fit` requires `field_mhz` in JSON, spectrum metadata, or `--mhz <f64>`",
    )?;
    if !field_mhz.is_finite() || field_mhz <= 0.0 {
        return Err(format!("field_mhz must be finite and > 0, got {field_mhz}"));
    }
    if mhz_override.is_none() {
        if let (Some(bm), Some(sm)) = (bundle_mhz, spec_mhz) {
            if (bm - sm).abs() > 0.05 {
                eprintln!(
                    "warning: spin-system field_mhz={bm:.3} MHz differs from spectrum obs_mhz={sm:.3} MHz; using {bm:.3} MHz (pass --mhz to override)"
                );
            }
        }
    }

    let spins = spins_in
        .iter()
        .map(|s| QmSpin {
            label: s.label.clone(),
            shift_ppm: s.shift_ppm,
            active: s.active,
            fixed_shift: s.fixed_shift,
            shift_group: s.shift_group,
        })
        .collect();
    let couplings = couplings_in
        .iter()
        .map(|c| {
            let mut q = QmCoupling::new(c.spin_i, c.spin_j, c.j_hz);
            q.coupling_group = c.coupling_group;
            q.fixed = c.fixed;
            q
        })
        .collect();

    let system = QmSpinSystem {
        spins,
        couplings,
        field_mhz,
    };
    system
        .validate()
        .map_err(|e| format!("invalid QM spin system: {e}"))?;
    Ok(system)
}

fn stop_reason_label(r: QmStopReason) -> &'static str {
    match r {
        QmStopReason::Converged => "converged",
        QmStopReason::Stalled => "stalled",
        QmStopReason::MaxIterations => "max_iterations",
    }
}

fn write_qm_fit_tsv(path: &Path, report: &QmFitCliReport) -> Result<(), String> {
    let res = &report.fit_result;
    let ls = &res.lineshape;
    let mut out = String::with_capacity(report.num_points * 56 + 512);
    out.push_str(&format!(
        "# name={}; obs_mhz={:.6}; r_squared={:.6}; rms_residual={:.8e}; normalized_rms={:.6e}; fwhm_hz={:.4}; gaussian_fraction={:.4}; scale={:.8e}; baseline_offset={:.8e}; baseline_slope={:.8e}; iterations={}; total_iterations_all_hypotheses={}; converged={}; stop_reason={}; sign_flips_tested={}\n",
        report.spectrum_name,
        report.field_mhz,
        res.r_squared,
        res.rms_residual,
        res.normalized_rms,
        ls.fwhm_hz,
        ls.gaussian_fraction,
        ls.scale,
        ls.baseline_offset,
        ls.baseline_slope,
        res.iterations,
        res.total_iterations_all_hypotheses,
        res.converged,
        stop_reason_label(res.stop_reason),
        res.sign_flips_tested
    ));
    for (idx, spin) in res.fitted_system.spins.iter().enumerate() {
        let se_str = if !spin.active || spin.fixed_shift || !report.fit_config.fit_shifts {
            "fixed".to_string()
        } else {
            match res.param_std_errors.shift_se(idx) {
                Some(v) => format_se_sigfigs(v),
                None => "n.i.".to_string(),
            }
        };
        out.push_str(&format!(
            "# spin[{idx}] label={}; shift_ppm={:.6}; shift_se_ppm={se_str}; active={}\n",
            spin.label, spin.shift_ppm, spin.active
        ));
    }
    for (idx, c) in res.fitted_system.couplings.iter().enumerate() {
        let se_str = if !report.fit_config.fit_couplings || c.fixed {
            "fixed".to_string()
        } else {
            match res.param_std_errors.coupling_se(idx) {
                Some(v) => format_se_sigfigs(v),
                None => "n.i.".to_string(),
            }
        };
        let li = res
            .fitted_system
            .spins
            .get(c.spin_i)
            .map(|s| s.label.as_str())
            .unwrap_or("?");
        let lj = res
            .fitted_system
            .spins
            .get(c.spin_j)
            .map(|s| s.label.as_str())
            .unwrap_or("?");
        let sign_enum = res
            .coupling_sign_status
            .get(idx)
            .copied()
            .unwrap_or(CouplingSignStatus::Undetermined);
        if c.fixed {
            out.push_str(&format!(
                "# coupling[{idx}] pair={}-{} ({}-{}); j_hz={:+.4}; j_se_hz=fixed; sign_status=fixed\n",
                c.spin_i, c.spin_j, li, lj, c.j_hz
            ));
            continue;
        }
        let sign_status = res
            .coupling_sign_status
            .get(idx)
            .map(|s| s.short_label())
            .unwrap_or("untested");
        let j_tsv = if matches!(
            sign_enum,
            CouplingSignStatus::GaugeRelative | CouplingSignStatus::Determined
        ) {
            format!("{:+.4}", c.j_hz)
        } else {
            format!("{:.4}", c.j_hz.abs())
        };
        let dchi2 = res
            .coupling_sign_delta_chi2
            .get(idx)
            .copied()
            .unwrap_or(0.0);
        out.push_str(&format!(
            "# coupling[{idx}] pair={}-{} ({}-{}); j_hz={j_tsv}; j_se_hz={se_str}; sign_status={sign_status}; delta_chi2={dchi2:.3}\n",
            c.spin_i, c.spin_j, li, lj
        ));
    }
    if !res.sign_convention_note.trim().is_empty() {
        out.push_str(&format!("# sign_convention={}\n", res.sign_convention_note));
    }
    out.push_str("ppm\tobserved\tfitted\tresidual\n");
    for i in 0..report.num_points {
        out.push_str(&format!(
            "{:.6}\t{:.8e}\t{:.8e}\t{:.8e}\n",
            report.ppm_grid[i],
            report.observed_trace[i],
            res.fitted_trace[i],
            res.residual_trace[i]
        ));
    }
    fs::write(path, out).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn nmr1d_qm_fit_usage() -> &'static str {
    "Usage:\n\
     \x20 ferric nmr1d qm-fit --in <spec.tsv|spec.json|spec.jdf|spec.jdx|pdata_dir> [OPTIONS]\n\n\
     Full quantum-mechanical Liouville/eigenstate multiplet lineshape fitter.\n\n\
     Options:\n\
     \x20 --in, -i <path>            Spectrum TSV, JSON, JEOL (.jdf), JCAMP-DX (.jdx), or Bruker pdata dir\n\
     \x20 --spin-system <spin.json>  Spin system JSON (or embedded spin_system inside --in JSON)\n\
     \x20 --region <hi:lo>           Chemical shift window in ppm to extract and fit\n\
     \x20 --mhz <f64>                Spectrometer proton frequency in MHz (overrides metadata)\n\
     \x20 --fwhm <hz>                Initial pseudo-Voigt FWHM linewidth in Hz\n\
     \x20 --gaussian-fraction <0..1> Initial Gaussian mixing fraction eta in [0, 1]\n\
     \x20 --fit-gaussian             Allow optimizer to adjust eta alongside FWHM\n\
     \x20 --try-sign-flips           Probe opposite relative J-coupling sign hypotheses (default)\n\
     \x20 --no-sign-flips            Keep initial coupling signs fixed\n\
     \x20 --max-iters <N>            Maximum Levenberg-Marquardt iterations per hypothesis (<= 10000)\n\
     \x20 --j-bound <hz>             Symmetric bound [-j_bound, +j_bound] Hz for couplings (default 30)\n\
     \x20 --no-baseline              Disable linear baseline offset/slope terms\n\
     \x20 --fix-shifts               Hold spin chemical shifts fixed at starting values\n\
     \x20 --fix-couplings            Hold scalar J couplings fixed at starting values\n\
     \x20 --strict                   Exit non-zero if fit fails to converge, R^2 < 0.9, or hits j-bound\n\
     \x20 --out, -o <fitted.tsv>     Write fitted/residual 1D trace and header summary to TSV\n\
     \x20 --json-out <fit.json>      Write structured JSON report (includes warnings & SE identifiability)\n\n\
     Exit-code policy:\n\
     \x20 Default prints WARNING lines to stderr (and JSON `warnings`) on clamped inputs,\n\
     \x20 non-convergence, R^2 < 0.9, or j_bound hits and exits 0; pass --strict to fail closed.\n"
}

fn run_nmr1d_qm_fit(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", nmr1d_qm_fit_usage());
        return Ok(());
    }

    let mut in_path: Option<PathBuf> = None;
    let mut spin_system_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut region: Option<(f64, f64)> = None;
    let mut mhz_override: Option<f64> = None;
    let mut fwhm_override: Option<f64> = None;
    let mut gauss_override: Option<f64> = None;
    let mut fit_gaussian_override: Option<bool> = None;
    let mut sign_flips_override: Option<bool> = None;
    let mut max_iters_override: Option<usize> = None;
    let mut j_bound_override: Option<f64> = None;
    let mut no_baseline = false;
    let mut fix_shifts = false;
    let mut fix_couplings = false;
    let mut strict = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--in`")?;
                in_path = Some(PathBuf::from(v));
            }
            "--spin-system" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--spin-system`")?;
                spin_system_path = Some(PathBuf::from(v));
            }
            "--out" | "-o" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--out`")?;
                out_path = Some(PathBuf::from(v));
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--json-out`")?;
                json_out = Some(PathBuf::from(v));
            }
            "--region" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--region`")?;
                region = Some(parse_ppm_pair(v, "--region")?);
            }
            "--mhz" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mhz`")?;
                mhz_override = Some(parse_positive_mhz(v)?);
            }
            "--fwhm" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--fwhm`")?;
                let w = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--fwhm` {v:?}"))?;
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!("`--fwhm` must be finite and > 0, got {w}"));
                }
                fwhm_override = Some(w);
            }
            "--gaussian-fraction" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value for `--gaussian-fraction`")?;
                let g = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--gaussian-fraction` {v:?}"))?;
                if !g.is_finite() || !(0.0..=1.0).contains(&g) {
                    return Err(format!("`--gaussian-fraction` must be in [0, 1], got {g}"));
                }
                gauss_override = Some(g);
            }
            "--fit-gaussian" => {
                fit_gaussian_override = Some(true);
            }
            "--try-sign-flips" => {
                sign_flips_override = Some(true);
            }
            "--no-sign-flips" => {
                sign_flips_override = Some(false);
            }
            "--max-iters" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--max-iters`")?;
                let iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid `--max-iters` {v:?}"))?;
                if iters > 10_000 {
                    return Err(format!("`--max-iters` {iters} exceeds 10000"));
                }
                max_iters_override = Some(iters);
            }
            "--j-bound" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--j-bound`")?;
                let jb = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid `--j-bound` {v:?}"))?;
                if !jb.is_finite() || jb <= 0.0 {
                    return Err(format!("`--j-bound` must be finite and > 0, got {jb}"));
                }
                j_bound_override = Some(jb);
            }
            "--no-baseline" => {
                no_baseline = true;
            }
            "--fix-shifts" => {
                fix_shifts = true;
            }
            "--fix-couplings" => {
                fix_couplings = true;
            }
            "--strict" => {
                strict = true;
            }
            other => {
                return Err(format!(
                    "unknown `nmr1d qm-fit` option {other:?}\n\n{}",
                    nmr1d_qm_fit_usage()
                ));
            }
        }
        i += 1;
    }

    let in_path = in_path.ok_or("`nmr1d qm-fit` requires `--in <path>`")?;
    let loaded_spec = load_qm_spectrum_input(&in_path, mhz_override)?;

    let bundle = if let Some(ref sp_path) = spin_system_path {
        load_qm_spin_bundle(sp_path)?
    } else if let Some(emb) = loaded_spec.embedded_bundle {
        emb
    } else {
        return Err(
            "`nmr1d qm-fit` requires `--spin-system <spin.json>` (or embedded `spin_system` in `--in` JSON)"
                .to_string(),
        );
    };

    let initial_system = build_qm_spin_system(&bundle, mhz_override, loaded_spec.explicit_mhz)?;

    let mut lineshape = bundle
        .lineshape
        .map(QmLineshapeConfig::from)
        .unwrap_or_default();
    if let Some(w) = fwhm_override {
        lineshape.fwhm_hz = w;
    }
    if let Some(g) = gauss_override {
        lineshape.gaussian_fraction = g;
    }

    let mut fit_config = bundle.fit_config.map(QmFitConfig::from).unwrap_or_default();
    if let Some(fg) = fit_gaussian_override {
        fit_config.fit_gaussian_fraction = fg;
    }
    if let Some(sf) = sign_flips_override {
        fit_config.try_sign_flips = sf;
    }
    if let Some(mi) = max_iters_override {
        fit_config.max_iters = mi;
    }
    if let Some(jb) = j_bound_override {
        fit_config.j_bound_hz = jb;
    }
    if no_baseline {
        fit_config.fit_baseline = false;
    }
    if fix_shifts {
        fit_config.fit_shifts = false;
    }
    if fix_couplings {
        fit_config.fit_couplings = false;
    }

    let active_region = region.or(bundle.region).map(|(a, b)| (a.min(b), a.max(b)));
    let (ppm_grid, observed_trace) = if let Some((lo, hi)) = active_region {
        let mut p_sub = Vec::new();
        let mut y_sub = Vec::new();
        for (&p, &y) in loaded_spec.ppm_grid.iter().zip(loaded_spec.observed.iter()) {
            if p >= lo && p <= hi {
                p_sub.push(p);
                y_sub.push(y);
            }
        }
        if p_sub.len() < 5 {
            return Err(format!(
                "selected region [{lo:.4}, {hi:.4}] ppm contains only {} points (need >= 5)",
                p_sub.len()
            ));
        }
        (p_sub, y_sub)
    } else {
        (loaded_spec.ppm_grid, loaded_spec.observed)
    };

    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if fit_config.shift_bounds_ppm.is_none() {
        let spin_min = initial_system
            .spins
            .iter()
            .map(|s| s.shift_ppm)
            .fold(f64::INFINITY, f64::min);
        let spin_max = initial_system
            .spins
            .iter()
            .map(|s| s.shift_ppm)
            .fold(f64::NEG_INFINITY, f64::max);
        if spin_min < ppm_min - 0.5 || spin_max > ppm_max + 0.5 {
            fit_config.shift_bounds_ppm =
                Some((ppm_min.min(spin_min) - 0.5, ppm_max.max(spin_max) + 0.5));
        }
    }

    let mut warnings: Vec<String> = Vec::new();
    let j_bound = fit_config.j_bound_hz.abs();
    for (idx, c) in initial_system.couplings.iter().enumerate() {
        if c.j_hz.abs() > j_bound {
            let li = initial_system
                .spins
                .get(c.spin_i)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            let lj = initial_system
                .spins
                .get(c.spin_j)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            warnings.push(format!(
                "WARNING: initial coupling J[{idx}] ({li}-{lj}) = {:.3e} Hz exceeded j_bound +/-{:.3} Hz and was clamped to {:+.3} Hz",
                c.j_hz,
                j_bound,
                c.j_hz.clamp(-j_bound, j_bound)
            ));
        }
    }
    let (shift_lo, shift_hi) = fit_config
        .shift_bounds_ppm
        .unwrap_or((ppm_min - 0.5, ppm_max + 0.5));
    for (idx, s) in initial_system.spins.iter().enumerate() {
        if fit_config.fit_shifts
            && s.active
            && !s.fixed_shift
            && (s.shift_ppm < shift_lo || s.shift_ppm > shift_hi)
        {
            warnings.push(format!(
                "WARNING: initial spin[{idx}] {} shift {:.4} ppm exceeded bounds [{:.4}, {:.4}] ppm and was clamped",
                s.label, s.shift_ppm, shift_lo, shift_hi
            ));
        }
    }
    if fit_config.fit_fwhm && (lineshape.fwhm_hz < 0.05 || lineshape.fwhm_hz > 50.0) {
        warnings.push(format!(
            "WARNING: initial FWHM {:.3} Hz exceeded optimizer bounds [0.05, 50.0] Hz and was clamped to {:.3} Hz",
            lineshape.fwhm_hz,
            lineshape.fwhm_hz.clamp(0.05, 50.0)
        ));
    }

    let fit_result = fit_qm_multiplet(
        &ppm_grid,
        &observed_trace,
        &initial_system,
        &lineshape,
        &fit_config,
    )
    .map_err(|e| format!("QM multiplet fitting failed: {e}"))?;

    let sign_statuses_reliable = fit_result.converged;
    if !fit_result.converged {
        let warn_msg = match fit_result.stop_reason {
            QmStopReason::Stalled => format!(
                "WARNING: QM fit stalled after {} iterations (max_iters={}) (R^2={:.6}, RMS={:.4e}); reported coupling sign statuses are unreliable",
                fit_result.iterations, fit_config.max_iters, fit_result.r_squared, fit_result.rms_residual
            ),
            QmStopReason::MaxIterations => format!(
                "WARNING: QM fit did not converge within max_iters={} (iterations={}, R^2={:.6}, RMS={:.4e}); reported coupling sign statuses are unreliable",
                fit_config.max_iters, fit_result.iterations, fit_result.r_squared, fit_result.rms_residual
            ),
            QmStopReason::Converged => format!(
                "WARNING: QM fit did not converge (iterations={}, max_iters={}, R^2={:.6}, RMS={:.4e}); reported coupling sign statuses are unreliable",
                fit_result.iterations, fit_config.max_iters, fit_result.r_squared, fit_result.rms_residual
            ),
        };
        warnings.push(warn_msg);
    }
    if fit_result.r_squared < 0.9 {
        warnings.push(format!(
            "WARNING: low fit quality R^2={:.6} < 0.900 (RMS={:.4e}); check spin system, shifts, or region bounds",
            fit_result.r_squared, fit_result.rms_residual
        ));
    }
    let mut hit_j_bound = false;
    for (idx, c) in fit_result.fitted_system.couplings.iter().enumerate() {
        if fit_config.fit_couplings && c.j_hz.abs() >= j_bound - 1e-3 {
            hit_j_bound = true;
            let li = fit_result
                .fitted_system
                .spins
                .get(c.spin_i)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            let lj = fit_result
                .fitted_system
                .spins
                .get(c.spin_j)
                .map(|s| s.label.as_str())
                .unwrap_or("?");
            warnings.push(format!(
                "WARNING: fitted coupling J[{idx}] ({li}-{lj}) = {:+.3} Hz reached j_bound +/-{:.3} Hz",
                c.j_hz, j_bound
            ));
        }
    }
    for w in &warnings {
        eprintln!("{w}");
    }

    let stop_reason = fit_result.stop_reason;
    let report = QmFitCliReport {
        spectrum_name: loaded_spec.name,
        field_mhz: initial_system.field_mhz,
        num_points: ppm_grid.len(),
        ppm_min,
        ppm_max,
        initial_system,
        fit_config,
        fit_result,
        stop_reason,
        warnings: warnings.clone(),
        sign_statuses_reliable,
        ppm_grid,
        observed_trace,
    };

    if let Some(ref tsv_path) = out_path {
        ensure_parent_dir(tsv_path)?;
        write_qm_fit_tsv(tsv_path, &report)?;
    }

    if let Some(ref js_path) = json_out {
        ensure_parent_dir(js_path)?;
        let js = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize QM fit report JSON: {e}"))?;
        fs::write(js_path, js)
            .map_err(|e| format!("failed to write {}: {e}", js_path.display()))?;
    }

    let res = &report.fit_result;
    let fwhm_se_str = if !report.fit_config.fit_fwhm {
        "fixed".to_string()
    } else {
        match res.param_std_errors.fwhm_se() {
            Some(v) => format_se_sigfigs(v),
            None => "n.i.".to_string(),
        }
    };
    println!(
        "nmr1d qm-fit: {} ({} spins, {} couplings, {:.2} MHz, {} pts, {:.4}..{:.4} ppm) R^2={:.6}, RMS={:.4e}, FWHM={:.3} +/- {fwhm_se_str} Hz, eta={:.3}, iters={} (budget={}/hyp, total={}), flips_tested={}, converged={}, stop_reason={}",
        report.spectrum_name,
        res.fitted_system.spins.len(),
        res.fitted_system.couplings.len(),
        report.field_mhz,
        report.num_points,
        report.ppm_min,
        report.ppm_max,
        res.r_squared,
        res.rms_residual,
        res.lineshape.fwhm_hz,
        res.lineshape.gaussian_fraction,
        res.iterations,
        report.fit_config.max_iters,
        res.total_iterations_all_hypotheses,
        res.sign_flips_tested,
        res.converged,
        stop_reason_label(res.stop_reason),
    );
    for (idx, sp) in res.fitted_system.spins.iter().enumerate() {
        if !sp.active || sp.fixed_shift || !report.fit_config.fit_shifts {
            println!(
                "  spin[{idx}] {:<6} = {:>9.5} ppm (fixed)",
                sp.label, sp.shift_ppm
            );
        } else {
            let se_str = match res.param_std_errors.shift_se(idx) {
                Some(v) => format_se_sigfigs(v),
                None => "n.i.".to_string(),
            };
            println!(
                "  spin[{idx}] {:<6} = {:>9.5} +/- {se_str} ppm",
                sp.label, sp.shift_ppm
            );
        }
    }
    for (idx, c) in res.fitted_system.couplings.iter().enumerate() {
        let se_str = if !report.fit_config.fit_couplings || c.fixed {
            "fixed".to_string()
        } else {
            match res.param_std_errors.coupling_se(idx) {
                Some(v) => format_se_sigfigs(v),
                None => "n.i.".to_string(),
            }
        };
        let li = res
            .fitted_system
            .spins
            .get(c.spin_i)
            .map(|s| s.label.as_str())
            .unwrap_or("?");
        let lj = res
            .fitted_system
            .spins
            .get(c.spin_j)
            .map(|s| s.label.as_str())
            .unwrap_or("?");
        if c.fixed {
            println!(
                "  J({li}, {lj}) [{}-{}] = {:>+8.2} Hz (fixed)",
                c.spin_i, c.spin_j, c.j_hz
            );
            continue;
        }
        let sign_enum = res
            .coupling_sign_status
            .get(idx)
            .copied()
            .unwrap_or(CouplingSignStatus::Undetermined);
        let sign_status = res
            .coupling_sign_status
            .get(idx)
            .map(|s| s.short_label())
            .unwrap_or("untested");
        let reliability = if report.sign_statuses_reliable {
            ""
        } else {
            ", unreliable: non-converged"
        };
        let dchi2 = res
            .coupling_sign_delta_chi2
            .get(idx)
            .copied()
            .unwrap_or(0.0);
        let j_disp = if matches!(
            sign_enum,
            CouplingSignStatus::GaugeRelative | CouplingSignStatus::Determined
        ) {
            format!("= {:>+8.2}", c.j_hz)
        } else {
            format!("|J| = {:.2}", c.j_hz.abs())
        };
        println!(
            "  J({li}, {lj}) [{}-{}] {j_disp} +/- {se_str} Hz [{sign_status}{reliability}, dchi2={dchi2:.2}]",
            c.spin_i, c.spin_j
        );
    }
    if !res.sign_convention_note.trim().is_empty() {
        println!("  sign_convention: {}", res.sign_convention_note);
    }

    if strict && (!res.converged || res.r_squared < 0.9 || hit_j_bound) {
        return Err(format!(
            "`nmr1d qm-fit --strict` failed: {}",
            warnings.join(" | ")
        ));
    }

    Ok(())
}

// ============================================================================
// Subcommand 5: `ferric nmr1d dossier`
// ============================================================================

fn parse_positive_mhz(v: &str) -> Result<f64, String> {
    let m = v
        .parse::<f64>()
        .map_err(|_| format!("invalid `--mhz` {v:?}"))?;
    if !m.is_finite() || m <= 0.0 {
        return Err(format!("`--mhz` must be finite and > 0, got {m}"));
    }
    Ok(m)
}

fn ensure_unique_id(base: &str, used: &[String], fallback_prefix: &str, index: usize) -> String {
    let trimmed = base.trim();
    let candidate = if trimmed.is_empty() {
        format!("{fallback_prefix}_{index}")
    } else {
        trimmed.to_string()
    };
    if !used.contains(&candidate) {
        return candidate;
    }
    let mut suffix = 2usize;
    loop {
        let next = format!("{candidate}_{suffix}");
        if !used.contains(&next) {
            return next;
        }
        suffix += 1;
    }
}

fn load_dossier_spectrum_arg(
    path: &Path,
    mhz_override: Option<f64>,
    solvent_override: Option<&str>,
    existing_ids: &[String],
) -> Result<DossierSpectrum1D, String> {
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spec_1d")
        .to_string();
    let next_idx = existing_ids.len() + 1;

    if path.is_file() {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "json" {
            let txt = read_bounded_text(path, "dossier spectrum JSON")?;
            let val: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
            let obj = val
                .as_object()
                .ok_or_else(|| format!("{} must contain a JSON object", path.display()))?;

            if obj.contains_key("ppm")
                && obj.contains_key("observed")
                && obj.contains_key("id")
                && obj.contains_key("label")
                && obj.contains_key("nucleus")
            {
                let mut spec: DossierSpectrum1D = serde_json::from_value(val).map_err(|e| {
                    format!("invalid DossierSpectrum1D JSON {}: {e}", path.display())
                })?;
                if spec.ppm.is_empty() || spec.ppm.len() > MAX_QM_FIT_POINTS {
                    return Err(format!(
                        "{}: spectrum point count {} must be in 1..={MAX_QM_FIT_POINTS}",
                        path.display(),
                        spec.ppm.len()
                    ));
                }
                spec.id = ensure_unique_id(&spec.id, existing_ids, "spec", next_idx);
                if let Some(m) = mhz_override {
                    spec.spectrometer_mhz = Some(m);
                }
                if let Some(s) = solvent_override {
                    spec.solvent = Some(s.to_string());
                }
                return Ok(spec);
            }

            if obj.contains_key("fit_result")
                && obj.contains_key("ppm_grid")
                && obj.contains_key("observed_trace")
            {
                let rep: QmFitCliReport = serde_json::from_value(val)
                    .map_err(|e| format!("invalid QmFitCliReport JSON {}: {e}", path.display()))?;
                if rep.ppm_grid.len() != rep.observed_trace.len() || rep.ppm_grid.len() < 5 {
                    return Err(format!(
                        "{}: ppm_grid and observed_trace must have identical length >= 5",
                        path.display()
                    ));
                }
                let id = ensure_unique_id(&fallback_name, existing_ids, "spec", next_idx);
                let mut spec = DossierSpectrum1D::new(
                    id,
                    rep.spectrum_name,
                    "1H",
                    rep.ppm_grid,
                    rep.observed_trace,
                )
                .with_fitted_and_residual(
                    rep.fit_result.fitted_trace,
                    rep.fit_result.residual_trace,
                );
                spec.spectrometer_mhz = mhz_override.or(Some(rep.field_mhz));
                spec.solvent = solvent_override.map(str::to_string);
                return Ok(spec);
            }

            if obj.contains_key("ppm_grid") || obj.contains_key("ppm") {
                let parsed: QmSpectrumJson = serde_json::from_value(val)
                    .map_err(|e| format!("invalid spectrum JSON {}: {e}", path.display()))?;
                if parsed.ppm_grid.len() != parsed.observed.len() || parsed.ppm_grid.len() < 5 {
                    return Err(format!(
                        "{}: ppm_grid ({}) and observed ({}) must have identical length >= 5",
                        path.display(),
                        parsed.ppm_grid.len(),
                        parsed.observed.len()
                    ));
                }
                if parsed.ppm_grid.len() > MAX_QM_FIT_POINTS {
                    return Err(format!(
                        "{} exceeds {MAX_QM_FIT_POINTS} points limit",
                        path.display()
                    ));
                }
                let label = parsed.name.unwrap_or_else(|| fallback_name.clone());
                let id = ensure_unique_id(&fallback_name, existing_ids, "spec", next_idx);
                let mut spec =
                    DossierSpectrum1D::new(id, label, "1H", parsed.ppm_grid, parsed.observed);
                spec.spectrometer_mhz = mhz_override.or(parsed.field_mhz);
                spec.solvent = solvent_override.map(str::to_string);
                return Ok(spec);
            }
        } else if matches!(ext.as_str(), "tsv" | "csv" | "txt") {
            let txt = read_bounded_text(path, "dossier spectrum TSV")?;
            if let Some(parsed) = try_parse_freq_tsv_columns(&txt, &fallback_name)? {
                let id = ensure_unique_id(&fallback_name, existing_ids, "spec", next_idx);
                let mut spec = DossierSpectrum1D::new(
                    id,
                    parsed.name,
                    parsed.nucleus.unwrap_or_else(|| "1H".to_string()),
                    parsed.ppm,
                    parsed.observed,
                );
                if !parsed.fitted.is_empty() || !parsed.residual.is_empty() {
                    spec = spec.with_fitted_and_residual(parsed.fitted, parsed.residual);
                }
                spec.spectrometer_mhz = mhz_override.or(parsed.explicit_mhz);
                spec.solvent = solvent_override.map(str::to_string).or(parsed.solvent);
                return Ok(spec);
            }
        }
    }

    let mut loaded = load_processed_spectrum_1d(path, mhz_override)?;
    if let Some(s) = solvent_override {
        loaded.solvent = Some(s.to_string());
    }
    let id = ensure_unique_id(&fallback_name, existing_ids, "spec", next_idx);
    Ok(DossierSpectrum1D::from_spectrum_1d(id, &loaded, None, None))
}

fn convert_multiplet_json_value(
    val: serde_json::Value,
    fallback_idx: usize,
    fallback_label: &str,
    path: &Path,
) -> Result<QmMultipletFitResult, String> {
    let obj = val.as_object().ok_or_else(|| {
        format!(
            "multiplet entry in {} must be a JSON object",
            path.display()
        )
    })?;
    if obj.contains_key("fit") && obj.contains_key("lo_ppm") && obj.contains_key("hi_ppm") {
        return serde_json::from_value::<QmMultipletFitResult>(val)
            .map_err(|e| format!("invalid QmMultipletFitResult in {}: {e}", path.display()));
    }
    if obj.contains_key("fit_result") && obj.contains_key("spectrum_name") {
        let rep: QmFitCliReport = serde_json::from_value(val)
            .map_err(|e| format!("invalid QmFitCliReport in {}: {e}", path.display()))?;
        let id = format!("qm_mult_{fallback_idx}");
        return Ok(QmMultipletFitResult::from_qm_fit(
            id,
            rep.spectrum_name,
            "1H",
            rep.ppm_grid,
            rep.observed_trace,
            rep.fit_result,
        ));
    }
    if obj.contains_key("fitted_system") && obj.contains_key("transitions") {
        let fit: QmFitResult = serde_json::from_value(val)
            .map_err(|e| format!("invalid QmFitResult in {}: {e}", path.display()))?;
        let id = format!("qm_mult_{fallback_idx}");
        return Ok(QmMultipletFitResult::from_qm_fit(
            id,
            fallback_label.to_string(),
            "1H",
            Vec::new(),
            Vec::new(),
            fit,
        ));
    }
    Err(format!(
        "unsupported multiplet JSON schema in {} (expected QmFitCliReport, QmMultipletFitResult, or QmFitResult)",
        path.display()
    ))
}

fn load_dossier_multiplets_arg(
    path: &Path,
    start_idx: usize,
) -> Result<Vec<QmMultipletFitResult>, String> {
    let txt = read_bounded_text(path, "multiplets JSON")?;
    let val: serde_json::Value = serde_json::from_str(&txt)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    let fallback_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("multiplet");

    let items = match val {
        serde_json::Value::Array(arr) => arr,
        serde_json::Value::Object(mut map) => {
            if let Some(arr_val) = map.remove("multiplets") {
                match arr_val {
                    serde_json::Value::Array(arr) => arr,
                    _ => {
                        return Err(format!(
                            "`multiplets` field in {} must be a JSON array",
                            path.display()
                        ));
                    }
                }
            } else {
                vec![serde_json::Value::Object(map)]
            }
        }
        _ => {
            return Err(format!(
                "{} must contain a JSON object or array",
                path.display()
            ));
        }
    };

    let mut out = Vec::with_capacity(items.len());
    for (offset, item) in items.into_iter().enumerate() {
        let idx = start_idx + offset + 1;
        let label = format!("{fallback_stem}_{idx}");
        out.push(convert_multiplet_json_value(item, idx, &label, path)?);
    }
    Ok(out)
}

fn molecule_needs_2d_layout(mol: &Molecule) -> bool {
    if mol.atoms.len() <= 1 {
        return false;
    }
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for a in &mol.atoms {
        if a.x.is_finite() && a.y.is_finite() {
            min_x = min_x.min(a.x);
            max_x = max_x.max(a.x);
            min_y = min_y.min(a.y);
            max_y = max_y.max(a.y);
        }
    }
    let span = (max_x - min_x).abs().max((max_y - min_y).abs());
    !span.is_finite() || span < 1e-6
}

fn run_nmr1d_dossier(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", nmr1d_usage());
        return Ok(());
    }

    let mut in_path: Option<PathBuf> = None;
    let mut evidence_path: Option<PathBuf> = None;
    let mut spec_paths: Vec<PathBuf> = Vec::new();
    let mut mol_path: Option<PathBuf> = None;
    let mut smiles_arg: Option<String> = None;
    let mut multiplet_paths: Vec<PathBuf> = Vec::new();
    let mut title_override: Option<String> = None;
    let mut solvent_override: Option<String> = None;
    let mut mhz_override: Option<f64> = None;
    let mut html_out: Option<PathBuf> = None;
    let mut pdf_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--in`")?;
                in_path = Some(PathBuf::from(v));
            }
            "--evidence" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--evidence`")?;
                evidence_path = Some(PathBuf::from(v));
            }
            "--spec" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--spec`")?;
                spec_paths.push(PathBuf::from(v));
            }
            "--mol" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mol`")?;
                mol_path = Some(PathBuf::from(v));
            }
            "--smiles" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--smiles`")?;
                smiles_arg = Some(v.clone());
            }
            "--multiplets" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--multiplets`")?;
                multiplet_paths.push(PathBuf::from(v));
            }
            "--title" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--title`")?;
                if v.trim().is_empty() {
                    return Err("`--title` must not be empty".to_string());
                }
                title_override = Some(v.clone());
            }
            "--solvent" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--solvent`")?;
                if v.trim().is_empty() {
                    return Err("`--solvent` must not be empty".to_string());
                }
                solvent_override = Some(v.clone());
            }
            "--mhz" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--mhz`")?;
                mhz_override = Some(parse_positive_mhz(v)?);
            }
            "--html" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--html`")?;
                html_out = Some(PathBuf::from(v));
            }
            "--pdf" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--pdf`")?;
                pdf_out = Some(PathBuf::from(v));
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for `--json-out`")?;
                json_out = Some(PathBuf::from(v));
            }
            other => {
                return Err(format!(
                    "unknown `nmr1d dossier` option {other:?}\n\n{}",
                    nmr1d_usage()
                ));
            }
        }
        i += 1;
    }

    if in_path.is_some() && evidence_path.is_some() {
        return Err(
            "`nmr1d dossier` accepts either `--in <dossier_input.json>` or `--evidence <graph.json>`, not both"
                .to_string(),
        );
    }
    if in_path.is_none() && evidence_path.is_none() {
        return Err(
            "`nmr1d dossier` requires `--in <dossier_input.json>` or `--evidence <graph.json>`"
                .to_string(),
        );
    }
    if mol_path.is_some() && smiles_arg.is_some() {
        return Err(
            "`nmr1d dossier` accepts either `--mol <file>` or `--smiles <SMILES>`, not both"
                .to_string(),
        );
    }
    if html_out.is_none() && pdf_out.is_none() && json_out.is_none() {
        return Err(
            "`nmr1d dossier` requires at least one output: `--html <out.html>`, `--pdf <out.pdf>`, or `--json-out <dossier.json>`"
                .to_string(),
        );
    }

    let from_evidence = evidence_path.is_some();
    let mut dossier = if let Some(ref inp) = in_path {
        let raw = read_bounded_text(inp, "dossier input JSON")?;
        AssignmentDossierInput::from_json_str(&raw)
            .map_err(|e| format!("invalid dossier input JSON {}: {e}", inp.display()))?
    } else if let Some(ref evp) = evidence_path {
        let raw = read_bounded_text(evp, "evidence graph JSON")?;
        let evidence = EvidenceGraph::from_json_str(&raw)
            .map_err(|e| format!("invalid evidence graph JSON {}: {e}", evp.display()))?;
        let default_title = evidence
            .structure_label
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("Assignment Dossier: {s}"))
            .unwrap_or_else(|| "NMR Assignment Dossier".to_string());
        AssignmentDossierInput::new(default_title, evidence)
    } else {
        unreachable!();
    };

    if let Some(title) = title_override {
        dossier.title = title;
    }
    if let Some(ref solv) = solvent_override {
        dossier.solvent = Some(solv.clone());
    }
    if let Some(mhz) = mhz_override {
        dossier.spectrometer_mhz = Some(mhz);
    }
    if let Some(mut mol) = load_octet_molecule_arg(mol_path.as_deref(), smiles_arg.as_deref())? {
        if molecule_needs_2d_layout(&mol) {
            clean_2d(&mut mol);
        }
        dossier.molecule = Some(mol);
    }

    for mp_path in &multiplet_paths {
        let mut loaded_mults = load_dossier_multiplets_arg(mp_path, dossier.multiplets.len())?;
        let mut used_ids: Vec<String> = dossier.multiplets.iter().map(|m| m.id.clone()).collect();
        for (offset, mult) in loaded_mults.iter_mut().enumerate() {
            let unique_id =
                ensure_unique_id(&mult.id, &used_ids, "qm_mult", used_ids.len() + offset + 1);
            mult.id = unique_id.clone();
            used_ids.push(unique_id);
            if dossier.spectrometer_mhz.is_none()
                && mult.fit.fitted_system.field_mhz.is_finite()
                && mult.fit.fitted_system.field_mhz > 0.0
            {
                dossier.spectrometer_mhz = Some(mult.fit.fitted_system.field_mhz);
            }
        }
        dossier.multiplets.extend(loaded_mults);
    }

    let fitted_ranges: Vec<(f64, f64)> = dossier
        .multiplets
        .iter()
        .map(|m| (m.lo_ppm, m.hi_ppm))
        .collect();

    for sp_path in &spec_paths {
        let used_ids: Vec<String> = dossier.spectra_1d.iter().map(|s| s.id.clone()).collect();
        let spec_1d = load_dossier_spectrum_arg(
            sp_path,
            mhz_override,
            solvent_override.as_deref(),
            &used_ids,
        )?;
        if dossier.spectrometer_mhz.is_none() {
            dossier.spectrometer_mhz = spec_1d.spectrometer_mhz;
        }
        if dossier.solvent.is_none() {
            dossier.solvent = spec_1d.solvent.clone();
        }
        if from_evidence {
            let derived_res;
            let res_opt: Option<&[f64]> =
                if spec_1d.residual.len() == spec_1d.ppm.len() && !spec_1d.residual.is_empty() {
                    Some(&spec_1d.residual)
                } else if spec_1d.fitted.len() == spec_1d.ppm.len() && !spec_1d.fitted.is_empty() {
                    derived_res = spec_1d
                        .fitted
                        .iter()
                        .zip(spec_1d.observed.iter())
                        .map(|(&f, &o)| f - o)
                        .collect::<Vec<f64>>();
                    Some(&derived_res)
                } else {
                    None
                };
            if let Some(res_slice) = res_opt {
                let (mut unasg_wins, mut fit_wins) = detect_residual_windows_partitioned(
                    &spec_1d.ppm,
                    res_slice,
                    &spec_1d.observed,
                    &fitted_ranges,
                    &spec_1d.label,
                    &spec_1d.nucleus,
                    5.0,
                );
                for win in &mut unasg_wins {
                    win.id = format!("res_win_{}", dossier.unassigned_residuals.len() + 1);
                    dossier.unassigned_residuals.push(win.clone());
                }
                for win in &mut fit_wins {
                    win.id = format!("fit_res_win_{}", dossier.fit_residual_windows.len() + 1);
                    dossier.fit_residual_windows.push(win.clone());
                }
            }
        }
        dossier.spectra_1d.push(spec_1d);
    }

    if let Err(errs) = dossier.validate() {
        return Err(format!(
            "invalid assignment dossier input: {}",
            errs.join("; ")
        ));
    }

    let mut emitted: Vec<String> = Vec::new();
    if let Some(ref hp) = html_out {
        ensure_parent_dir(hp)?;
        let html = render_assignment_dossier_html(&dossier);
        fs::write(hp, &html).map_err(|e| format!("failed to write {}: {e}", hp.display()))?;
        emitted.push(format!("html={} ({} B)", hp.display(), html.len()));
    }
    if let Some(ref pp) = pdf_out {
        ensure_parent_dir(pp)?;
        let pdf = render_assignment_dossier_pdf(&dossier);
        fs::write(pp, &pdf).map_err(|e| format!("failed to write {}: {e}", pp.display()))?;
        emitted.push(format!("pdf={} ({} B)", pp.display(), pdf.len()));
    }
    if let Some(ref jp) = json_out {
        ensure_parent_dir(jp)?;
        let js = dossier
            .to_json_pretty()
            .map_err(|e| format!("failed to serialize AssignmentDossierInput JSON: {e}"))?;
        fs::write(jp, &js).map_err(|e| format!("failed to write {}: {e}", jp.display()))?;
        emitted.push(format!("json={} ({} B)", jp.display(), js.len()));
    }

    println!(
        "nmr1d dossier: {:?} (obs={}, res={}, targets={}, links={}, swap_sets={}, spectra_1d={}, multiplets={}, residuals={}) -> {}",
        dossier.title,
        dossier.evidence.observations.len(),
        dossier.evidence.resonances.len(),
        dossier.evidence.targets.len(),
        dossier.evidence.links.len(),
        dossier.evidence.alternative_sets.len(),
        dossier.spectra_1d.len(),
        dossier.multiplets.len(),
        dossier.unassigned_residuals.len(),
        emitted.join(", ")
    );
    Ok(())
}
