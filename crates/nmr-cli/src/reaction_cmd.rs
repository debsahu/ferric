//! CLI subcommands for Phase 33 reaction monitoring, drift detection, quantitative
//! kinetics fitting, `MCR-ALS` curve resolution, Burés `VTNA`, and Eyring/Arrhenius
//! activation thermodynamics (`ferric reaction drift|fit|mcr|vtna|eyring`).
//!
//! # Clean-Room Provenance
//! Original CLI driver delegating to `nmr_core::reaction_monitor`, grounded in
//! peer-reviewed literature (`docs/specs/27-reaction-monitoring-and-kinetics.md`):
//! - Mann (1945), Kendall (1938), Sen (1968), Benjamini & Hochberg (1995).
//! - Malinowski (1977), Tauler (1995), Lawson & Hanson (1974).
//! - Burés (2016) `VTNA`.
//! - Eyring (1935), Arrhenius (1889), Burnham & Anderson (2002) `AICc`/`BIC`.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use nmr_core::reaction_monitor::{
    analyze_vtna, detect_reacting_mixture_drift, estimate_svd_rank, extract_roi_trajectories,
    fit_eyring_arrhenius, fit_kinetic_model, ingest_directory_series, ingest_stacked_csv_str,
    ingest_stacked_jcamp_str, normalize_and_align_series, run_mcr_als, select_best_kinetic_model,
    synthesize_five_component_reaction, synthesize_temperature_series, synthesize_vtna_pair,
    ArrheniusResult, DriftDetectionConfig, EyringResult, IngestConfig, IngestNormalization,
    KineticFitConfig, KineticFitResult, KineticModelKind, McrAlsConfig, ModelComparisonRow,
    ReactionSeries, RoiSpec, SpeciesRole, SyntheticReactionConfig, SyntheticReactionGroundTruth,
    TempRatePoint, TrajectoryTable, VtnaRun,
};

const ALL_KINETIC_MODELS: [KineticModelKind; 8] = [
    KineticModelKind::NoReaction,
    KineticModelKind::ZeroOrder,
    KineticModelKind::FirstOrder,
    KineticModelKind::ReversibleFirstOrder,
    KineticModelKind::ConsecutiveFirstOrder,
    KineticModelKind::SecondOrderHomodimer,
    KineticModelKind::SecondOrderHetero,
    KineticModelKind::SecondOrderConsecutiveAbip,
];

#[derive(Clone, Debug, Serialize)]
struct ReactionFitCliOutput {
    series_label: String,
    model_requested: String,
    verdict: String,
    trajectories: TrajectoryTable,
    best_fit: KineticFitResult,
    model_comparison: Vec<ModelComparisonRow>,
    warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
struct EyringCliOutput {
    points: Vec<TempRatePoint>,
    eyring: EyringResult,
    arrhenius: ArrheniusResult,
}

/// Print CLI usage documentation for `ferric reaction`.
pub fn reaction_usage() -> &'static str {
    "ferric reaction — NMR reaction monitoring, drift detection, MCR-ALS & kinetics (Phase 33)\n\
     Usage:\n\
       ferric reaction drift  (--in <file.csv|jdx|dir> | --demo) [--ref-ppm <f64>] [--fdr <f64>] [-o <out.json>]\n\
       ferric reaction fit    (--in <file.csv|jdx|dir> | --demo) [--model auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip] [--ref-ppm <f64>] [--ref-conc <f64>] [-o <out.json>]\n\
       ferric reaction mcr    (--in <file.csv|jdx|dir> | --demo) [--rank <n>] [--ppm-lo <f64>] [--ppm-hi <f64>] [-o <out.json>]\n\
       ferric reaction vtna   (--in <runs.json> | --demo) [-o <out.json>]\n\
       ferric reaction eyring (--in <rates.csv|json> | --demo) [-o <out.json>]\n\n\
     Options:\n\
       --in <path>        Input stacked CSV/TSV, JCAMP-DX (.jdx), reaction directory, JSON runs, or rates file\n\
       --demo             Run on built-in deterministic synthetic reaction dataset\n\
       --ref-ppm <f64>    Internal reference peak position (ppm) for alignment & exclusion\n\
       --ref-conc <f64>   Known internal reference concentration for qNMR scaling\n\
       --fdr <f64>        Benjamini-Hochberg FDR threshold in (0, 1] (default: 0.05)\n\
       --model <name>     Kinetic model: auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip\n\
       --rank <n>         MCR-ALS chemical rank >= 1 (default: SVD Malinowski IND estimate)\n\
       --ppm-lo <f64>     Lower ppm bound for MCR-ALS sub-window (requires --ppm-hi)\n\
       --ppm-hi <f64>     Upper ppm bound for MCR-ALS sub-window (requires --ppm-lo)\n\
       -o, --out <path>   Write JSON output to file instead of stdout"
}

/// Dispatch entry point for `ferric reaction <subcommand> [flags]`.
pub fn cmd_reaction(args: &[String]) -> Result<(), String> {
    let Some(first) = args.first().map(String::as_str) else {
        return Err(format!(
            "missing reaction subcommand\n\n{}",
            reaction_usage()
        ));
    };
    match first {
        "--help" | "-h" | "help" => {
            println!("{}", reaction_usage());
            Ok(())
        }
        "drift" => cmd_drift(&args[1..]),
        "fit" => cmd_fit(&args[1..]),
        "mcr" => cmd_mcr(&args[1..]),
        "vtna" => cmd_vtna(&args[1..]),
        "eyring" => cmd_eyring(&args[1..]),
        other => Err(format!(
            "unknown reaction subcommand {other:?}\n\n{}",
            reaction_usage()
        )),
    }
}

fn next_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value after {flag}"));
    }
    *i += 1;
    Ok(args[*i].as_str())
}

fn parse_finite_f64(raw: &str, flag: &str) -> Result<f64, String> {
    let val: f64 = raw
        .trim()
        .parse()
        .map_err(|e| format!("invalid floating-point value for {flag} ({raw:?}): {e}"))?;
    if !val.is_finite() {
        return Err(format!("non-finite value for {flag}: {raw:?}"));
    }
    Ok(val)
}

fn parse_positive_usize(raw: &str, flag: &str) -> Result<usize, String> {
    let val: usize = raw
        .trim()
        .parse()
        .map_err(|e| format!("invalid integer value for {flag} ({raw:?}): {e}"))?;
    if val == 0 {
        return Err(format!("{flag} must be >= 1"));
    }
    Ok(val)
}

fn parse_model_flag(raw: &str) -> Result<Option<KineticModelKind>, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "none" => Ok(Some(KineticModelKind::NoReaction)),
        "zero" => Ok(Some(KineticModelKind::ZeroOrder)),
        "first" => Ok(Some(KineticModelKind::FirstOrder)),
        "reversible" => Ok(Some(KineticModelKind::ReversibleFirstOrder)),
        "consecutive" => Ok(Some(KineticModelKind::ConsecutiveFirstOrder)),
        "second-homo" => Ok(Some(KineticModelKind::SecondOrderHomodimer)),
        "second-hetero" => Ok(Some(KineticModelKind::SecondOrderHetero)),
        "abip" => Ok(Some(KineticModelKind::SecondOrderConsecutiveAbip)),
        other => Err(format!(
            "invalid --model {other:?}; expected auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip"
        )),
    }
}

fn write_json_output(out_path: Option<&Path>, json: &str) -> Result<(), String> {
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed to create output directory {}: {e}",
                        parent.display()
                    )
                })?;
            }
        }
        fs::write(path, format!("{json}\n"))
            .map_err(|e| format!("failed to write output {}: {e}", path.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn load_reaction_series(
    in_path: Option<&Path>,
    demo: bool,
    ref_ppm: Option<f64>,
) -> Result<(ReactionSeries, Option<SyntheticReactionGroundTruth>), String> {
    if in_path.is_some() && demo {
        return Err("cannot specify both --in and --demo".to_string());
    }
    if in_path.is_none() && !demo {
        return Err("must specify either --in <file.csv|jdx|dir> or --demo".to_string());
    }

    if demo {
        let cfg = SyntheticReactionConfig::default();
        let (mut series, truth) = synthesize_five_component_reaction(&cfg, 2.5e-3, 1.2e-3);
        let align_cfg = IngestConfig {
            ref_target_ppm: ref_ppm,
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        };
        if ref_ppm.is_some() {
            normalize_and_align_series(&mut series, &align_cfg)?;
        }
        return Ok((series, Some(truth)));
    }

    let path = in_path.expect("checked above");
    let cfg = IngestConfig {
        ref_target_ppm: ref_ppm,
        normalization: IngestNormalization::None,
        ..IngestConfig::default()
    };
    if path.is_dir() {
        let series = ingest_directory_series(path, &cfg)?;
        return Ok((series, None));
    }
    if !path.is_file() {
        return Err(format!("input path does not exist: {}", path.display()));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read input {}: {e}", path.display()))?;
    let label = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reaction_series")
        .to_string();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let looks_jcamp = matches!(ext.as_str(), "jdx" | "dx" | "jcamp")
        || raw.lines().take(5).any(|l| {
            l.trim_start().starts_with("##TITLE") || l.trim_start().starts_with("##JCAMP")
        });
    let series = if looks_jcamp {
        ingest_stacked_jcamp_str(label, &raw, &cfg)?
    } else {
        ingest_stacked_csv_str(label, &raw, 400.0, &cfg)?
    };
    Ok((series, None))
}

fn cmd_drift(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut ref_ppm: Option<f64> = None;
    let mut fdr: Option<f64> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", reaction_usage());
                return Ok(());
            }
            "--in" => {
                in_path = Some(PathBuf::from(next_value(args, &mut i, "--in")?));
            }
            "--demo" => demo = true,
            "--ref-ppm" => {
                ref_ppm = Some(parse_finite_f64(
                    next_value(args, &mut i, "--ref-ppm")?,
                    "--ref-ppm",
                )?);
            }
            "--fdr" => {
                let alpha = parse_finite_f64(next_value(args, &mut i, "--fdr")?, "--fdr")?;
                if !(alpha > 0.0 && alpha <= 1.0) {
                    return Err(format!("--fdr must be in (0, 1], got {alpha}"));
                }
                fdr = Some(alpha);
            }
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "-o")?));
            }
            other => return Err(format!("unknown flag for `reaction drift`: {other:?}")),
        }
        i += 1;
    }

    let (series, truth) = load_reaction_series(in_path.as_deref(), demo, ref_ppm)?;
    let excluded_ref = ref_ppm
        .or_else(|| truth.as_ref().map(|t| t.internal_std_ppm))
        .or(series.ref_target_ppm);
    let mut drift_cfg = DriftDetectionConfig {
        fdr_alpha: fdr.unwrap_or(0.05),
        ..DriftDetectionConfig::default()
    };
    if let Some(rp) = excluded_ref {
        drift_cfg.excluded_windows_ppm.push((rp - 0.15, rp + 0.15));
    }
    let report = detect_reacting_mixture_drift(&series, &drift_cfg)?;
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize drift report: {e}"))?;
    write_json_output(out_path.as_deref(), &json)
}

fn cmd_fit(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut model_raw = "auto".to_string();
    let mut model_opt: Option<KineticModelKind> = None;
    let mut ref_ppm: Option<f64> = None;
    let mut ref_conc: Option<f64> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", reaction_usage());
                return Ok(());
            }
            "--in" => {
                in_path = Some(PathBuf::from(next_value(args, &mut i, "--in")?));
            }
            "--demo" => demo = true,
            "--model" => {
                let raw = next_value(args, &mut i, "--model")?;
                model_opt = parse_model_flag(raw)?;
                model_raw = raw.trim().to_ascii_lowercase();
            }
            "--ref-ppm" => {
                ref_ppm = Some(parse_finite_f64(
                    next_value(args, &mut i, "--ref-ppm")?,
                    "--ref-ppm",
                )?);
            }
            "--ref-conc" => {
                let c = parse_finite_f64(next_value(args, &mut i, "--ref-conc")?, "--ref-conc")?;
                if c <= 0.0 {
                    return Err(format!("--ref-conc must be > 0, got {c}"));
                }
                ref_conc = Some(c);
            }
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "-o")?));
            }
            other => return Err(format!("unknown flag for `reaction fit`: {other:?}")),
        }
        i += 1;
    }

    let (series, truth) = load_reaction_series(in_path.as_deref(), demo, ref_ppm)?;
    let FitRoiPlan {
        rois,
        ref_name,
        effective_ref_conc,
        is_reacting,
        mut warnings,
    } = build_fit_rois(&series, truth.as_ref(), ref_ppm, ref_conc)?;
    let concentration_unit = if ref_conc.is_some() { "mM" } else { "a.u." };
    let trajectories = extract_roi_trajectories(
        &series,
        &rois,
        ref_name.as_deref(),
        effective_ref_conc,
        concentration_unit,
    )?;

    let fit_cfg = KineticFitConfig::default();
    let (best_fit, model_comparison) = if let Some(model) = model_opt {
        let fit = fit_kinetic_model(&trajectories, model, &fit_cfg)?;
        let comp = vec![ModelComparisonRow {
            model: fit.model,
            num_params: fit.parameters.len(),
            rss: fit.rss,
            rmse: fit.rmse,
            r_squared: fit.r_squared,
            aicc: fit.aicc,
            bic: fit.bic,
            akaike_weight: 1.0,
        }];
        (fit, comp)
    } else {
        select_best_kinetic_model(&trajectories, &ALL_KINETIC_MODELS, &fit_cfg)?
    };
    warnings.extend(best_fit.warnings.iter().cloned());

    let verdict = if best_fit.model == KineticModelKind::NoReaction {
        if is_reacting {
            warnings.push(
                "NoReaction (constant) model returned despite FDR-significant drift in input series."
                    .to_string(),
            );
        } else {
            warnings.push(
                "NoReaction (constant) model selected; series appears stationary with no kinetic change."
                    .to_string(),
            );
        }
        "no_reaction_stationary".to_string()
    } else if !is_reacting {
        warnings.push(
            "No FDR-significant kinetic drift detected; interpret fitted kinetic parameters cautiously."
                .to_string(),
        );
        "no_reaction_stationary".to_string()
    } else {
        "reacting".to_string()
    };

    let out = ReactionFitCliOutput {
        series_label: series.label,
        model_requested: model_raw,
        verdict,
        trajectories,
        best_fit,
        model_comparison,
        warnings,
    };
    let json = serde_json::to_string_pretty(&out)
        .map_err(|e| format!("failed to serialize kinetic fit output: {e}"))?;
    write_json_output(out_path.as_deref(), &json)
}

struct FitRoiPlan {
    rois: Vec<RoiSpec>,
    ref_name: Option<String>,
    effective_ref_conc: Option<f64>,
    is_reacting: bool,
    warnings: Vec<String>,
}

fn build_fit_rois(
    series: &ReactionSeries,
    truth: Option<&SyntheticReactionGroundTruth>,
    ref_ppm: Option<f64>,
    ref_conc: Option<f64>,
) -> Result<FitRoiPlan, String> {
    let mut rois = Vec::new();
    let mut warnings = Vec::new();

    if let Some(gt) = truth {
        for i in 0..gt.species_names.len() {
            let ppm = gt.species_ppm[i];
            rois.push(RoiSpec {
                name: gt.species_names[i].clone(),
                role: gt.species_roles[i],
                lo_ppm: ppm - 0.25,
                hi_ppm: ppm + 0.25,
                proton_count: 1.0,
            });
        }
        let is_ppm = ref_ppm.unwrap_or(gt.internal_std_ppm);
        rois.push(RoiSpec {
            name: "IS".to_string(),
            role: SpeciesRole::InternalStandard,
            lo_ppm: is_ppm - 0.20,
            hi_ppm: is_ppm + 0.20,
            proton_count: 1.0,
        });
        return Ok(FitRoiPlan {
            rois,
            ref_name: Some("IS".to_string()),
            effective_ref_conc: Some(ref_conc.unwrap_or(gt.internal_std_conc)),
            is_reacting: true,
            warnings,
        });
    }

    let mut drift_cfg = DriftDetectionConfig::default();
    if let Some(rp) = ref_ppm {
        drift_cfg.excluded_windows_ppm.push((rp - 0.15, rp + 0.15));
    }
    let drift = detect_reacting_mixture_drift(series, &drift_cfg)?;
    let is_reacting = drift.is_reacting;
    let sig_obs: Vec<_> = drift
        .observations
        .iter()
        .filter(|o| o.is_significant)
        .collect();
    let chosen: Vec<_> = if !sig_obs.is_empty() {
        sig_obs
    } else {
        warnings.push("no FDR-significant peaks detected; using all detected peaks".to_string());
        drift.observations.iter().collect()
    };
    if chosen.is_empty() {
        return Err("no peaks detected in input series for kinetic fitting".to_string());
    }
    for (idx, obs) in chosen.iter().enumerate() {
        let role = match obs.suggested_role {
            SpeciesRole::Unknown => SpeciesRole::Reactant,
            other => other,
        };
        rois.push(RoiSpec {
            name: format!("P{idx}_{:.2}ppm", obs.center_ppm),
            role,
            lo_ppm: obs.lo_ppm,
            hi_ppm: obs.hi_ppm,
            proton_count: 1.0,
        });
    }

    if let Some(rp) = ref_ppm {
        rois.push(RoiSpec {
            name: "IS".to_string(),
            role: SpeciesRole::InternalStandard,
            lo_ppm: rp - 0.15,
            hi_ppm: rp + 0.15,
            proton_count: 1.0,
        });
        Ok(FitRoiPlan {
            rois,
            ref_name: Some("IS".to_string()),
            effective_ref_conc: ref_conc.or(Some(1.0)),
            is_reacting,
            warnings,
        })
    } else {
        Ok(FitRoiPlan {
            rois,
            ref_name: None,
            effective_ref_conc: ref_conc,
            is_reacting,
            warnings,
        })
    }
}

fn cmd_mcr(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut rank_opt: Option<usize> = None;
    let mut ppm_lo: Option<f64> = None;
    let mut ppm_hi: Option<f64> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", reaction_usage());
                return Ok(());
            }
            "--in" => {
                in_path = Some(PathBuf::from(next_value(args, &mut i, "--in")?));
            }
            "--demo" => demo = true,
            "--rank" => {
                rank_opt = Some(parse_positive_usize(
                    next_value(args, &mut i, "--rank")?,
                    "--rank",
                )?);
            }
            "--ppm-lo" => {
                ppm_lo = Some(parse_finite_f64(
                    next_value(args, &mut i, "--ppm-lo")?,
                    "--ppm-lo",
                )?);
            }
            "--ppm-hi" => {
                ppm_hi = Some(parse_finite_f64(
                    next_value(args, &mut i, "--ppm-hi")?,
                    "--ppm-hi",
                )?);
            }
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "-o")?));
            }
            other => return Err(format!("unknown flag for `reaction mcr`: {other:?}")),
        }
        i += 1;
    }

    let window_ppm = match (ppm_lo, ppm_hi) {
        (Some(lo), Some(hi)) => {
            if lo >= hi {
                return Err(format!(
                    "--ppm-lo ({lo}) must be strictly less than --ppm-hi ({hi})"
                ));
            }
            Some((lo, hi))
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err("--ppm-lo and --ppm-hi must both be provided together".to_string());
        }
        (None, None) => None,
    };

    let (series, _) = load_reaction_series(in_path.as_deref(), demo, None)?;
    let rank = match rank_opt {
        Some(r) => r,
        None => {
            let matrix = extract_window_matrix(&series, window_ppm)?;
            let est = estimate_svd_rank(&matrix)?;
            let max_r = matrix.len().min(matrix.first().map_or(0, Vec::len)).max(1);
            est.suggested_rank.clamp(1, max_r)
        }
    };
    let mcr_cfg = McrAlsConfig {
        rank,
        ..McrAlsConfig::default()
    };
    let result = run_mcr_als(&series, window_ppm, &mcr_cfg)?;
    let json = serde_json::to_string_pretty(&result)
        .map_err(|e| format!("failed to serialize MCR-ALS output: {e}"))?;
    write_json_output(out_path.as_deref(), &json)
}

fn extract_window_matrix(
    series: &ReactionSeries,
    window_ppm: Option<(f64, f64)>,
) -> Result<Vec<Vec<f64>>, String> {
    let first = series
        .points
        .first()
        .ok_or_else(|| "reaction series is empty".to_string())?;
    let cols: Vec<usize> = match window_ppm {
        Some((lo, hi)) => (0..first.spectrum.real.len())
            .filter(|&idx| {
                let p = first.spectrum.ppm_at(idx);
                p >= lo && p <= hi
            })
            .collect(),
        None => (0..first.spectrum.real.len()).collect(),
    };
    if cols.is_empty() {
        return Err("requested ppm window contains zero spectral bins".to_string());
    }
    Ok(series
        .points
        .iter()
        .map(|pt| cols.iter().map(|&c| pt.spectrum.real[c]).collect())
        .collect())
}

fn cmd_vtna(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", reaction_usage());
                return Ok(());
            }
            "--in" => {
                in_path = Some(PathBuf::from(next_value(args, &mut i, "--in")?));
            }
            "--demo" => demo = true,
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "-o")?));
            }
            other => return Err(format!("unknown flag for `reaction vtna`: {other:?}")),
        }
        i += 1;
    }

    if in_path.is_some() && demo {
        return Err("cannot specify both --in and --demo".to_string());
    }
    if in_path.is_none() && !demo {
        return Err("must specify either --in <runs.json> or --demo".to_string());
    }

    let runs: Vec<VtnaRun> = if demo {
        synthesize_vtna_pair(1.0, 0.05, 42)
    } else {
        let path = in_path.expect("checked above");
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read VTNA runs {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse VTNA runs JSON {}: {e}", path.display()))?
    };

    let order_grid: Vec<f64> = (0..=60).map(|k| (k as f64) * 0.05).collect();
    let result = analyze_vtna(&runs, &order_grid)?;
    let json = serde_json::to_string_pretty(&result)
        .map_err(|e| format!("failed to serialize VTNA result: {e}"))?;
    write_json_output(out_path.as_deref(), &json)
}

fn cmd_eyring(args: &[String]) -> Result<(), String> {
    let mut in_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", reaction_usage());
                return Ok(());
            }
            "--in" => {
                in_path = Some(PathBuf::from(next_value(args, &mut i, "--in")?));
            }
            "--demo" => demo = true,
            "-o" | "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "-o")?));
            }
            other => return Err(format!("unknown flag for `reaction eyring`: {other:?}")),
        }
        i += 1;
    }

    if in_path.is_some() && demo {
        return Err("cannot specify both --in and --demo".to_string());
    }
    if in_path.is_none() && !demo {
        return Err("must specify either --in <rates.csv|json> or --demo".to_string());
    }

    let points: Vec<TempRatePoint> = if demo {
        synthesize_temperature_series(
            65.0,
            -35.0,
            &[283.15, 293.15, 303.15, 313.15, 323.15],
            0.01,
            42,
        )
    } else {
        parse_eyring_points_file(in_path.as_deref().expect("checked above"))?
    };

    let (eyring, arrhenius) = fit_eyring_arrhenius(&points)?;
    let out = EyringCliOutput {
        points,
        eyring,
        arrhenius,
    };
    let json = serde_json::to_string_pretty(&out)
        .map_err(|e| format!("failed to serialize Eyring/Arrhenius output: {e}"))?;
    write_json_output(out_path.as_deref(), &json)
}

fn parse_eyring_points_file(path: &Path) -> Result<Vec<TempRatePoint>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read rates file {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "json" || raw.trim_start().starts_with('[') {
        return serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse rates JSON {}: {e}", path.display()));
    }

    let mut points = Vec::new();
    for (line_no, raw_line) in raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let delim = if line.contains('\t') { '\t' } else { ',' };
        let cols: Vec<&str> = line.split(delim).map(str::trim).collect();
        if cols.len() < 2 {
            return Err(format!(
                "rates CSV line {} has {} column(s); expected temperature_k,rate_constant",
                line_no + 1,
                cols.len()
            ));
        }
        let Ok(t_k) = cols[0].parse::<f64>() else {
            // Permit a single header row at the first non-comment line.
            if points.is_empty() {
                continue;
            }
            return Err(format!(
                "rates CSV line {}: invalid temperature_k {:?}",
                line_no + 1,
                cols[0]
            ));
        };
        let k: f64 = cols[1].parse().map_err(|_| {
            format!(
                "rates CSV line {}: invalid rate_constant {:?}",
                line_no + 1,
                cols[1]
            )
        })?;
        if !t_k.is_finite() || !k.is_finite() {
            return Err(format!(
                "rates CSV line {}: non-finite value (T={t_k}, k={k})",
                line_no + 1
            ));
        }
        points.push(TempRatePoint {
            temperature_k: t_k,
            rate_constant: k,
        });
    }
    if points.is_empty() {
        return Err(format!(
            "rates CSV {} contained zero data rows",
            path.display()
        ));
    }
    Ok(points)
}
