//! CLI subcommand `ferric bme` (`T34.4`, `docs/specs/28-protein-cs-ensemble-and-planner.md`):
//! Bayesian / Maximum-Entropy (`BME`) multi-conformer ensemble reweighting with optional
//! L-curve `theta` selection and K-fold held-out cross-validation.
//!
//! # Clean-Room Provenance
//! Original clean-room CLI wrapper over `nmr_core::ensemble_bme` grounded in peer-reviewed
//! literature:
//! - Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K. (*Methods Mol. Biol.* **2020**, 2112, 219–240).
//! - Hummer, G. & Köfinger, J. (*J. Chem. Phys.* **2015**, 143, 243150).
//! - Kish, L. (*Survey Sampling*, Wiley **1965**) — effective sample fraction `phi_eff`.
//! - Hansen, P. C. (*SIAM Rev.* **1992**, 34, 561–580) — L-curve elbow selection criterion.
//! - Kirkwood, J. G. & Riseman, J. (*J. Chem. Phys.* **1948**, 16, 565–573) — harmonic `<Rh>`.
//! - Vuister, G. W. & Bax, A. (*J. Am. Chem. Soc.* **1993**, 115, 7772–7777) — Karplus `3J(HN, HA)`.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use nmr_core::ensemble_bme::{
    cross_validate_bme, run_bme_reweighting, select_bme_theta_lcurve, BmeConfig, BmeCvResult,
    BmeLCurveResult, BmeObservable, BmeObservableKind, BmeResult,
};

/// Maximum JSON input size accepted by `ferric bme --input` (`32 MiB`).
const MAX_BME_INPUT_BYTES: u64 = 32 * 1024 * 1024;

/// Default logarithmic `theta` sweep grid for `--lcurve`.
const DEFAULT_THETA_GRID: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0,
];

#[derive(Clone, Debug, Deserialize)]
struct BmeJsonInput {
    observables: Vec<BmeObservable>,
    #[serde(default)]
    prior_weights: Option<Vec<f64>>,
    #[serde(default)]
    theta_grid: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Serialize)]
struct BmeCliOutput {
    source: String,
    observable_count: usize,
    conformer_count: usize,
    fit: BmeResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    lcurve: Option<BmeLCurveResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cross_validation: Option<BmeCvResult>,
}

pub fn bme_usage() -> &'static str {
    "ferric bme -- Bayesian / Maximum-Entropy (BME) multi-conformer ensemble reweighting\n\
     Usage:\n\
       ferric bme (--input <bme.json> | --demo) [--theta 1.0] [--lcurve] [--cv-folds <K>] \\\n\
                  [--json] [-o <out.txt|out.json>]\n\n\
     Options:\n\
       --input <path>        Input JSON file: { observables: [{ id, kind, exp_value, exp_sigma, conformer_preds }], prior_weights?, theta_grid? }\n\
                             Valid kind values: ChemicalShift, Pre, Rdc, JCoupling3, HydrodynamicRadius\n\
       --demo                Run built-in 2-state noise-free synthetic IDP consistency-check demo\n\
       --theta <f64>         Prior regularization scale theta > 0 [default: 1.0]\n\
       --lcurve              Sweep logarithmic theta grid and select the L-curve elbow\n\
       --cv-folds <K>        Run K-fold held-out restraint cross-validation (K >= 2)\n\
       --json                Emit full BME report as pretty JSON\n\
       -o | --out <path>     Write output summary (or JSON) to file\n\
       -h | --help           Show this help message"
}

fn read_bounded_utf8(path: &Path, max_bytes: u64, label: &str) -> Result<String, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to stat {label} '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "{label} '{}' must be a regular file",
            path.display()
        ));
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "{label} '{}' ({} bytes) exceeds maximum allowed size ({max_bytes} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let file = File::open(path)
        .map_err(|e| format!("failed to open {label} '{}': {e}", path.display()))?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {label} '{}': {e}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| format!("{label} '{}' is not valid UTF-8: {e}", path.display()))
}

/// Built-in 2-state synthetic IDP ensemble (`state 0`: compact/helical, `state 1`: extended coil)
/// with experimental observables synthesized at target weights `[0.72, 0.28]`.
fn demo_two_state_idp() -> BmeJsonInput {
    let w_true = [0.72_f64, 0.28_f64];
    let mk = |id: &str, kind: BmeObservableKind, p0: f64, p1: f64, sigma: f64| BmeObservable {
        id: id.to_string(),
        kind,
        exp_value: w_true[0] * p0 + w_true[1] * p1,
        exp_sigma: sigma,
        conformer_preds: vec![p0, p1],
    };
    BmeJsonInput {
        observables: vec![
            mk("CA_12", BmeObservableKind::ChemicalShift, 54.6, 52.1, 0.35),
            mk("C_12", BmeObservableKind::ChemicalShift, 178.4, 176.2, 0.40),
            mk("CA_25", BmeObservableKind::ChemicalShift, 58.9, 56.4, 0.35),
            mk("CB_25", BmeObservableKind::ChemicalShift, 28.4, 30.1, 0.35),
            mk("PRE_40", BmeObservableKind::Pre, 0.32, 0.86, 0.08),
            mk("RDC_18", BmeObservableKind::Rdc, 6.2, -1.8, 0.90),
            mk("3J_HNHA_15", BmeObservableKind::JCoupling3, 4.4, 7.2, 0.45),
            mk(
                "Rh",
                BmeObservableKind::HydrodynamicRadius,
                18.2,
                26.8,
                1.20,
            ),
        ],
        prior_weights: Some(vec![0.5, 0.5]),
        theta_grid: None,
    }
}

fn format_bme_text(out_obj: &BmeCliOutput) -> String {
    let mut out = String::new();
    let fit = &out_obj.fit;
    let _ = writeln!(out, "FERRIC BME Ensemble Reweighting");
    let _ = writeln!(out, "  Source:           {}", out_obj.source);
    let _ = writeln!(
        out,
        "  Dimensions:       {} observables x {} conformers",
        out_obj.observable_count, out_obj.conformer_count
    );
    let _ = writeln!(out, "  Theta:            {:.4}", fit.theta);
    let _ = writeln!(
        out,
        "  Converged:        {} ({} iter)",
        fit.converged, fit.iterations
    );
    let _ = writeln!(
        out,
        "  chi2 (prior->rew): {:.4} -> {:.4} (reduced: {:.4} -> {:.4})",
        fit.chi2_prior, fit.chi2_reweighted, fit.reduced_chi2_prior, fit.reduced_chi2_reweighted
    );
    let _ = writeln!(out, "  KL divergence:    {:.5}", fit.kl_divergence);
    let _ = writeln!(out, "  Kish phi_eff:     {:.4}", fit.phi_eff);
    let preview: Vec<String> = fit
        .weights
        .iter()
        .take(12)
        .map(|w| format!("{w:.4}"))
        .collect();
    let suffix = if fit.weights.len() > 12 { ", ..." } else { "" };
    let _ = writeln!(out, "  Weights:          [{}{suffix}]", preview.join(", "));

    if let Some(ref lc) = out_obj.lcurve {
        let _ = writeln!(
            out,
            "\nL-curve sweep ({} points): selected theta = {:.4} (chi2={:.4}, KL={:.5}, phi_eff={:.4})",
            lc.points.len(),
            lc.selected_theta,
            lc.selected_result.chi2_reweighted,
            lc.selected_result.kl_divergence,
            lc.selected_result.phi_eff
        );
    }

    if let Some(ref cv) = out_obj.cross_validation {
        let _ = writeln!(
            out,
            "\n{}-fold cross-validation (theta={:.4}): train_rchi2={:.4}, heldout_rchi2={:.4} -> {:.4}, mean_phi_eff={:.4}",
            cv.folds,
            cv.theta,
            cv.train_chi2_reduced,
            cv.heldout_chi2_reduced_prior,
            cv.heldout_chi2_reduced_reweighted,
            cv.mean_phi_eff
        );
    }

    out
}

fn write_text_file(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create output directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    fs::write(path, contents).map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

pub fn run_bme_cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", bme_usage());
        return Ok(());
    }

    let mut input_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut theta: f64 = 1.0;
    let mut run_lcurve = false;
    let mut cv_folds: Option<usize> = None;
    let mut json_mode = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value after {name}"))
        };
        match flag {
            "--input" => input_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--demo" => demo = true,
            "--theta" => {
                let v = next_val(&mut i, flag)?;
                theta = v
                    .parse()
                    .map_err(|e| format!("invalid --theta {v:?}: {e}"))?;
                if !theta.is_finite() || theta <= 0.0 {
                    return Err(format!("invalid --theta {theta}: must be finite and > 0"));
                }
            }
            "--lcurve" => run_lcurve = true,
            "--cv-folds" => {
                let v = next_val(&mut i, flag)?;
                let k: usize = v
                    .parse()
                    .map_err(|e| format!("invalid --cv-folds {v:?}: {e}"))?;
                if k < 2 {
                    return Err(format!("invalid --cv-folds {k}: must be >= 2"));
                }
                cv_folds = Some(k);
            }
            "--json" => json_mode = true,
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric bme`\n\n{}",
                    bme_usage()
                ));
            }
        }
        i += 1;
    }

    if demo && input_path.is_some() {
        return Err("pass only one of --demo or --input, not both".to_string());
    }

    let (source, payload) = if demo {
        (
            "demo:two-state-idp-synthetic-noise-free".to_string(),
            demo_two_state_idp(),
        )
    } else if let Some(ref ip) = input_path {
        let raw = read_bounded_utf8(ip, MAX_BME_INPUT_BYTES, "BME JSON input")?;
        let parsed: BmeJsonInput = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid BME JSON input '{}': {e}", ip.display()))?;
        let label = ip
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("input.json")
            .to_string();
        (label, parsed)
    } else {
        return Err(format!(
            "missing input: supply --input <bme.json> or --demo\n\n{}",
            bme_usage()
        ));
    };

    let base_cfg = BmeConfig {
        theta,
        ..BmeConfig::default()
    };

    let lcurve = if run_lcurve {
        let grid = payload.theta_grid.as_deref().unwrap_or(DEFAULT_THETA_GRID);
        Some(select_bme_theta_lcurve(
            &payload.observables,
            payload.prior_weights.as_deref(),
            grid,
            &base_cfg,
        )?)
    } else {
        None
    };

    let fit = if let Some(ref lc) = lcurve {
        lc.selected_result.clone()
    } else {
        run_bme_reweighting(
            &payload.observables,
            payload.prior_weights.as_deref(),
            &base_cfg,
        )?
    };

    let cross_validation = if let Some(k) = cv_folds {
        let cv_cfg = BmeConfig {
            theta: fit.theta,
            ..base_cfg
        };
        Some(cross_validate_bme(
            &payload.observables,
            payload.prior_weights.as_deref(),
            k,
            &cv_cfg,
        )?)
    } else {
        None
    };

    let observable_count = payload.observables.len();
    let conformer_count = payload
        .observables
        .first()
        .map_or(0, |o| o.conformer_preds.len());

    let output = BmeCliOutput {
        source,
        observable_count,
        conformer_count,
        fit,
        lcurve,
        cross_validation,
    };

    let emit_json = json_mode
        || out_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let rendered = if emit_json {
        serde_json::to_string_pretty(&output)
            .map_err(|e| format!("failed to serialize BME output JSON: {e}"))?
    } else {
        format_bme_text(&output)
    };

    if let Some(ref op) = out_path {
        write_text_file(op, &rendered)?;
        eprintln!(
            "BME reweighting complete (chi2 {:.4} -> {:.4}, phi_eff={:.4}) -> {}",
            output.fit.chi2_prior,
            output.fit.chi2_reweighted,
            output.fit.phi_eff,
            op.display()
        );
    } else if emit_json {
        println!("{rendered}");
    } else {
        print!("{rendered}");
    }

    Ok(())
}
