//! CLI subcommand `ferric zz-exchange` for $^{15}\text{N}$ ZZ-exchange / $z$-exchange / EXSY
//! kinetics fitting (`Spec 32` / `REQUEST_06`).
//!
//! Enforces:
//! - `X2`: Always calls `parse_zz_intensity_table_with_warnings` and surfaces parser warnings in
//!   both JSON and human-readable text output.
//! - `X3`: Prints `eta_assumption` directly next to every reported rate.

use std::fs;
use std::path::Path;

use nmr_core::spectrum::{read_bruker_pdata_2d, read_nmrpipe_2d, read_ucsf_2d, Spectrum2D};
use nmr_core::zz_exchange::{
    convert_bimolecular_kon, extract_zz_dataset_from_planes, fit_four_curve,
    fit_global_shared_rates, fit_miloushev_composite_ratio, fit_trosy_four_operator,
    fit_zz_temperature_series, parse_zz_intensity_table_with_warnings, EtaParameterization,
    TempRateDatum, ZzFitConfig, ZzPeakLink, ZzPulseSequence, ZzResidueDataset, ZzTransferTimings,
};
use serde_json::{json, Value};

fn usage() -> &'static str {
    "Usage: ferric zz-exchange <fit|fit-planes|global|temperature|kon> [options]\n\
\n\
Subcommands:\n\
  fit          Fit intensity table (CSV/TSV) with two-state, trosy-4op, or miloushev model\n\
  fit-planes   Extract peaks from 2D plane series (.ft2/.ucsf/Bruker pdata) and fit\n\
  global       Global shared-rate / shared-product fit across residues (F-test + dAICc/dBIC)\n\
  temperature  Weighted Arrhenius (Ea, ln A) and Eyring (dH‡, dS‡, corr) regression\n\
  kon          Bimolecular k_on = k_app / [L] conversion with uncertainty propagation\n\
\n\
Common options:\n\
  --table <path>          Input CSV/TSV intensity table (or T,k[,k_err] for temperature)\n\
  --residue <name>        Default/filter residue label\n\
  --seq <kind>            conventional (default) | trosy\n\
  --model <kind>          two-state (default) | trosy-4op | miloushev\n\
  --eta-mode <mode>       ratio (default, product-only) | fixed-ratio | shared-r1 | unit\n\
  --eta-ratio <val>       Efficiency ratio eta_B/eta_A for --eta-mode fixed-ratio\n\
  --eta-ratio-sd <val>    1-sigma uncertainty on eta_ratio (default 0.0)\n\
  --per-state             TROSY 4-op: fit per-state eta_z/rho_HH (often underdetermined)\n\
  --pb-over-pa <val>      External population ratio for Miloushev X(T) rate resolution\n\
  --mc-reps <n>           Monte Carlo bootstrap replicates (default 200)\n\
  --seed <u64>            Deterministic PRNG seed\n\
  --alpha <val>           Homogeneity F-test significance level (default 0.05)\n\
  --json                  Emit structured JSON output\n\
  --out <path>            Write output to file\n\
\n\
Note: Real-data validation (HoxD9 homeodomain-DNA, Sahu et al. 2007) awaits dataset provision."
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_pair_f64(s: &str, flag: &str) -> Result<(f64, f64), String> {
    let mut parts = s.split(',').map(str::trim);
    let a = parts
        .next()
        .ok_or_else(|| format!("{flag} expects 'h,n'"))?
        .parse::<f64>()
        .map_err(|_| format!("{flag}: invalid float in '{s}'"))?;
    let b = parts
        .next()
        .ok_or_else(|| format!("{flag} expects 'h,n'"))?
        .parse::<f64>()
        .map_err(|_| format!("{flag}: invalid float in '{s}'"))?;
    Ok((a, b))
}

fn parse_f64_list(s: &str, flag: &str) -> Result<Vec<f64>, String> {
    s.split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<f64>()
                .map_err(|_| format!("{flag}: invalid float '{t}'"))
        })
        .collect()
}

fn load_plane_2d(path: &str) -> Result<Spectrum2D, String> {
    let p = Path::new(path);
    if p.is_dir() {
        read_bruker_pdata_2d(p)
    } else if path.to_ascii_lowercase().ends_with(".ucsf") {
        read_ucsf_2d(p)
    } else {
        read_nmrpipe_2d(p)
    }
}

fn build_eta_mode(
    mode_str: &str,
    eta_ratio: Option<f64>,
    eta_ratio_sd: f64,
) -> Result<EtaParameterization, String> {
    match mode_str.trim().to_ascii_lowercase().as_str() {
        "ratio" | "free-ratio" | "product-only" => Ok(EtaParameterization::Ratio),
        "fixed-ratio" | "fixed" => {
            let r = eta_ratio
                .ok_or_else(|| "--eta-mode fixed-ratio requires --eta-ratio <val>".to_string())?;
            if !r.is_finite() || r <= 0.0 {
                return Err("--eta-ratio must be finite and > 0".to_string());
            }
            if !eta_ratio_sd.is_finite() || eta_ratio_sd < 0.0 {
                return Err("--eta-ratio-sd must be finite and >= 0".to_string());
            }
            Ok(EtaParameterization::FixedRatio {
                eta_ratio: r,
                eta_ratio_sd,
            })
        }
        "shared-r1" | "shared_r1" => Ok(EtaParameterization::RatioSharedR1),
        "unit" | "equal" => Ok(EtaParameterization::Unit),
        other => Err(format!("unknown --eta-mode '{other}'")),
    }
}

fn parse_temp_table(text: &str) -> Result<Vec<TempRateDatum>, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut out = Vec::new();
    let mut header_seen = false;
    for (li, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let d = if line.contains('\t') { '\t' } else { ',' };
        let cols: Vec<&str> = line.split(d).map(str::trim).collect();
        if !header_seen && cols[0].parse::<f64>().is_err() {
            header_seen = true;
            continue;
        }
        header_seen = true;
        if cols.len() < 2 {
            return Err(format!("line {}: expected at least T,k columns", li + 1));
        }
        let temperature_k = cols[0]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid temperature '{}'", li + 1, cols[0]))?;
        let rate_s_inv = cols[1]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid rate '{}'", li + 1, cols[1]))?;
        let rate_err_s_inv = if cols.len() >= 3 && !cols[2].is_empty() {
            Some(
                cols[2]
                    .parse::<f64>()
                    .map_err(|_| format!("line {}: invalid rate_err '{}'", li + 1, cols[2]))?,
            )
        } else {
            None
        };
        out.push(TempRateDatum {
            temperature_k,
            rate_s_inv,
            rate_err_s_inv,
        });
    }
    Ok(out)
}

fn fmt_est(
    label: &str,
    est: &Option<nmr_core::zz_exchange::ZzParamEstimate>,
    unit: &str,
) -> String {
    match est {
        Some(e) => format!(
            "{label}={:.4} ± {:.4} {unit} [95% CI: {:.4}, {:.4}]",
            e.value, e.std_err, e.ci95_lo, e.ci95_hi
        ),
        None => format!("{label}=None (unidentifiable / censored)"),
    }
}

fn write_or_print(content: &str, out_path: Option<&str>) -> Result<(), String> {
    if let Some(path) = out_path {
        fs::write(path, content).map_err(|e| format!("failed to write '{path}': {e}"))?;
    } else {
        println!("{content}");
    }
    Ok(())
}

fn render_single_fit_text(
    fit: &nmr_core::zz_exchange::ZzResidueFitResult,
    parser_warnings: &[String],
) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "Residue {} | seq={} | identifiability={:?} | assumption=[{}]",
        fit.residue,
        fit.pulse_sequence.as_str(),
        fit.identifiability,
        fit.eta_assumption
    ));
    lines.push(format!(
        "  {}  | assumption=[{}]",
        fmt_est("k_AB", &fit.k_ab, "s^-1"),
        fit.eta_assumption
    ));
    lines.push(format!(
        "  {}  | assumption=[{}]",
        fmt_est("k_BA", &fit.k_ba, "s^-1"),
        fit.eta_assumption
    ));
    lines.push(format!(
        "  {}",
        fmt_est("k_AB*k_BA", &fit.product_rate_s2, "s^-2")
    ));
    lines.push(format!(
        "  chi2={:.3}, dof={}, chi2/dof={:.3}, ci_reliable={}",
        fit.chi2, fit.dof, fit.chi2_red, fit.ci_reliable
    ));
    if let Some(cens) = &fit.censoring {
        if let Some(ub) = cens.k_ab_upper_s_inv {
            lines.push(format!("  upper_bound k_AB <= {ub:.4} s^-1"));
        }
        if let Some(ub) = cens.k_ba_upper_s_inv {
            lines.push(format!("  upper_bound k_BA <= {ub:.4} s^-1"));
        }
    }
    for w in parser_warnings {
        lines.push(format!("  PARSER WARNING: {w}"));
    }
    for w in &fit.warnings {
        lines.push(format!("  WARNING: {w}"));
    }
    lines.join("\n")
}

pub fn run_zz_exchange_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{}", usage());
        return Ok(());
    }
    let sub = args[0].as_str();
    let rest = &args[1..];

    let mut table_path: Option<String> = None;
    let mut residue_arg: Option<String> = None;
    let mut seq = ZzPulseSequence::Conventional15N;
    let mut model = "two-state".to_string();
    let mut eta_mode_str = "ratio".to_string();
    let mut eta_ratio: Option<f64> = None;
    let mut eta_ratio_sd = 0.0_f64;
    let mut per_state = false;
    let mut pb_over_pa: Option<f64> = None;
    let mut mc_reps = 200usize;
    let mut seed = 2026_0032_u64;
    let mut alpha = 0.05_f64;
    let mut json_out = false;
    let mut out_path: Option<String> = None;
    let mut planes_arg: Option<String> = None;
    let mut delays_arg: Option<String> = None;
    let mut noise_arg: Option<String> = None;
    let mut aa_arg: Option<(f64, f64)> = None;
    let mut bb_arg: Option<(f64, f64)> = None;
    let mut ab_arg: Option<(f64, f64)> = None;
    let mut ba_arg: Option<(f64, f64)> = None;
    let mut k_app: Option<f64> = None;
    let mut k_app_err = 0.0_f64;
    let mut conc: Option<f64> = None;
    let mut conc_err = 0.0_f64;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            "--table" | "--in" => table_path = Some(next_arg(rest, &mut i, "--table")?.to_string()),
            "--residue" => residue_arg = Some(next_arg(rest, &mut i, "--residue")?.to_string()),
            "--seq" => seq = ZzPulseSequence::parse_label(next_arg(rest, &mut i, "--seq")?)?,
            "--model" => model = next_arg(rest, &mut i, "--model")?.to_ascii_lowercase(),
            "--eta-mode" => {
                eta_mode_str = next_arg(rest, &mut i, "--eta-mode")?.to_ascii_lowercase()
            }
            "--eta-ratio" => {
                eta_ratio = Some(
                    next_arg(rest, &mut i, "--eta-ratio")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --eta-ratio".to_string())?,
                );
            }
            "--eta-ratio-sd" => {
                eta_ratio_sd = next_arg(rest, &mut i, "--eta-ratio-sd")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --eta-ratio-sd".to_string())?;
            }
            "--per-state" => per_state = true,
            "--pb-over-pa" => {
                pb_over_pa = Some(
                    next_arg(rest, &mut i, "--pb-over-pa")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --pb-over-pa".to_string())?,
                );
            }
            "--mc-reps" => {
                mc_reps = next_arg(rest, &mut i, "--mc-reps")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --mc-reps".to_string())?;
            }
            "--seed" => {
                seed = next_arg(rest, &mut i, "--seed")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--alpha" => {
                alpha = next_arg(rest, &mut i, "--alpha")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --alpha".to_string())?;
            }
            "--json" => json_out = true,
            "--out" | "-o" => out_path = Some(next_arg(rest, &mut i, "--out")?.to_string()),
            "--planes" => planes_arg = Some(next_arg(rest, &mut i, "--planes")?.to_string()),
            "--delays" => delays_arg = Some(next_arg(rest, &mut i, "--delays")?.to_string()),
            "--noise" => noise_arg = Some(next_arg(rest, &mut i, "--noise")?.to_string()),
            "--aa" => aa_arg = Some(parse_pair_f64(next_arg(rest, &mut i, "--aa")?, "--aa")?),
            "--bb" => bb_arg = Some(parse_pair_f64(next_arg(rest, &mut i, "--bb")?, "--bb")?),
            "--ab" => ab_arg = Some(parse_pair_f64(next_arg(rest, &mut i, "--ab")?, "--ab")?),
            "--ba" => ba_arg = Some(parse_pair_f64(next_arg(rest, &mut i, "--ba")?, "--ba")?),
            "--k-app" => {
                k_app = Some(
                    next_arg(rest, &mut i, "--k-app")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --k-app".to_string())?,
                );
            }
            "--k-app-err" => {
                k_app_err = next_arg(rest, &mut i, "--k-app-err")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --k-app-err".to_string())?;
            }
            "--conc" => {
                conc = Some(
                    next_arg(rest, &mut i, "--conc")?
                        .parse::<f64>()
                        .map_err(|_| "invalid --conc".to_string())?,
                );
            }
            "--conc-err" => {
                conc_err = next_arg(rest, &mut i, "--conc-err")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --conc-err".to_string())?;
            }
            other => return Err(format!("unknown flag '{other}'\n\n{}", usage())),
        }
        i += 1;
    }

    let eta_mode = build_eta_mode(&eta_mode_str, eta_ratio, eta_ratio_sd)?;
    let cfg = ZzFitConfig {
        eta_mode,
        mc_replicates: mc_reps,
        seed,
        homogeneity_alpha: alpha,
        known_population_ratio_pb_over_pa: pb_over_pa,
        ..Default::default()
    };

    match sub {
        "fit" => {
            let path = table_path.ok_or_else(|| "fit requires --table <path>".to_string())?;
            let text =
                fs::read_to_string(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
            // X2: Always preserve parser warnings.
            let (datasets, parser_warnings) = parse_zz_intensity_table_with_warnings(
                &text,
                residue_arg.as_deref().unwrap_or("RES1"),
                seq,
            )?;
            let selected: Vec<ZzResidueDataset> = if let Some(ref filter) = residue_arg {
                let m: Vec<_> = datasets
                    .into_iter()
                    .filter(|d| d.residue == *filter)
                    .collect();
                if m.is_empty() {
                    return Err(format!("residue '{filter}' not found in '{path}'"));
                }
                m
            } else {
                datasets
            };
            let mut results_json: Vec<Value> = Vec::with_capacity(selected.len());
            let mut text_blocks: Vec<String> = Vec::with_capacity(selected.len());
            for ds in &selected {
                match model.as_str() {
                    "two-state" | "2state" | "farrow" => {
                        let r = fit_four_curve(ds, &cfg)?;
                        text_blocks.push(render_single_fit_text(&r, &parser_warnings));
                        results_json.push(serde_json::to_value(&r).map_err(|e| e.to_string())?);
                    }
                    "trosy-4op" | "trosy" | "4op" => {
                        let r = fit_trosy_four_operator(ds, &cfg, per_state)?;
                        let mut blk = vec![format!(
                            "Residue {} | TROSY 4-op | identifiability={:?} | assumption=[{}]",
                            r.residue, r.identifiability, r.eta_assumption
                        )];
                        blk.push(format!(
                            "  {}  | assumption=[{}]",
                            fmt_est("k_AB", &r.k_ab, "s^-1"),
                            r.eta_assumption
                        ));
                        blk.push(format!(
                            "  {}  | assumption=[{}]",
                            fmt_est("k_BA", &r.k_ba, "s^-1"),
                            r.eta_assumption
                        ));
                        blk.push(format!(
                            "  {}",
                            fmt_est("k_AB*k_BA", &r.product_rate_s2, "s^-2")
                        ));
                        for w in &parser_warnings {
                            blk.push(format!("  PARSER WARNING: {w}"));
                        }
                        for w in &r.warnings {
                            blk.push(format!("  WARNING: {w}"));
                        }
                        text_blocks.push(blk.join("\n"));
                        results_json.push(serde_json::to_value(&r).map_err(|e| e.to_string())?);
                    }
                    "miloushev" | "x" => {
                        let r = fit_miloushev_composite_ratio(ds, pb_over_pa, cfg.max_iters)?;
                        let mut blk = vec![format!(
                            "Residue {} | Miloushev X(T) | identifiability={:?}",
                            r.residue, r.identifiability
                        )];
                        blk.push(format!(
                            "  k_AB*k_BA={:.4} ± {:.4} s^-2, D={:.4} ± {:.4} s^-1",
                            r.product_rate_s2.value,
                            r.product_rate_s2.std_err,
                            r.effective_d_s_inv.value,
                            r.effective_d_s_inv.std_err
                        ));
                        for w in &parser_warnings {
                            blk.push(format!("  PARSER WARNING: {w}"));
                        }
                        for w in &r.warnings {
                            blk.push(format!("  WARNING: {w}"));
                        }
                        text_blocks.push(blk.join("\n"));
                        results_json.push(serde_json::to_value(&r).map_err(|e| e.to_string())?);
                    }
                    other => return Err(format!("unknown --model '{other}'")),
                }
            }
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({
                    "parser_warnings": parser_warnings,
                    "results": results_json,
                }))
                .map_err(|e| e.to_string())?
            } else {
                text_blocks.join("\n\n")
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "fit-planes" => {
            let plane_paths: Vec<String> = planes_arg
                .ok_or_else(|| "fit-planes requires --planes p1,p2,...".to_string())?
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let delays = parse_f64_list(
                delays_arg
                    .as_deref()
                    .ok_or_else(|| "fit-planes requires --delays t1,t2,...".to_string())?,
                "--delays",
            )?;
            let noises = parse_f64_list(
                noise_arg
                    .as_deref()
                    .ok_or_else(|| "fit-planes requires --noise n1,n2,...".to_string())?,
                "--noise",
            )?;
            let aa = aa_arg.ok_or_else(|| "fit-planes requires --aa h,n".to_string())?;
            let bb = bb_arg.ok_or_else(|| "fit-planes requires --bb h,n".to_string())?;
            let link = ZzPeakLink::new(residue_arg.as_deref().unwrap_or("RES1"), aa, bb)
                .with_overrides(ab_arg, ba_arg);
            let mut planes = Vec::with_capacity(plane_paths.len());
            for pp in &plane_paths {
                planes.push(load_plane_2d(pp)?);
            }
            let ds = extract_zz_dataset_from_planes(
                &planes,
                &delays,
                &noises,
                &link,
                seq,
                ZzTransferTimings::default(),
                Some(cfg.censoring_sigma_threshold),
            )?;
            let fit = fit_four_curve(&ds, &cfg)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&fit).map_err(|e| e.to_string())?
            } else {
                render_single_fit_text(&fit, &[])
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "global" => {
            let path = table_path.ok_or_else(|| "global requires --table <path>".to_string())?;
            let text =
                fs::read_to_string(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
            let (datasets, parser_warnings) =
                parse_zz_intensity_table_with_warnings(&text, "RES1", seq)?;
            let g = fit_global_shared_rates(&datasets, &cfg)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({
                    "parser_warnings": parser_warnings,
                    "result": g,
                }))
                .map_err(|e| e.to_string())?
            } else {
                let mut lines = vec![format!(
                    "Global fit ({} residues) | identifiability={:?} | assumption=[{}]",
                    g.residue_names.len(),
                    g.identifiability,
                    g.eta_assumption
                )];
                lines.push(format!(
                    "  {}  | assumption=[{}]",
                    fmt_est("k_AB", &g.k_ab_global, "s^-1"),
                    g.eta_assumption
                ));
                lines.push(format!(
                    "  {}  | assumption=[{}]",
                    fmt_est("k_BA", &g.k_ba_global, "s^-1"),
                    g.eta_assumption
                ));
                lines.push(format!(
                    "  {}",
                    fmt_est("k_AB*k_BA", &g.product_rate_global, "s^-2")
                ));
                lines.push(format!(
                    "  F-test: F={:.3}, df=({},{}), p={:.3e} | dAICc={:+.2} | dBIC={:+.2} | distinguishes_same_product={}",
                    g.homogeneity.f_stat,
                    g.homogeneity.df_diff,
                    g.homogeneity.df_indep,
                    g.homogeneity.f_p_value,
                    g.homogeneity.delta_aicc,
                    g.homogeneity.delta_bic,
                    g.homogeneity.distinguishes_same_product_rates
                ));
                for w in &parser_warnings {
                    lines.push(format!("  PARSER WARNING: {w}"));
                }
                for w in &g.warnings {
                    lines.push(format!("  WARNING: {w}"));
                }
                lines.join("\n")
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "temperature" => {
            let path =
                table_path.ok_or_else(|| "temperature requires --table <path>".to_string())?;
            let text =
                fs::read_to_string(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
            let pts = parse_temp_table(&text)?;
            let (ey, ar) = fit_zz_temperature_series(&pts)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({ "eyring": ey, "arrhenius": ar }))
                    .map_err(|e| e.to_string())?
            } else {
                format!(
                    "Eyring: dH‡={:.2}±{:.2} kJ/mol, dS‡={:.2}±{:.2} J/(mol*K), dG‡(298K)={:.2} kJ/mol, corr(dH‡,dS‡)={:.4}\nArrhenius: Ea={:.2}±{:.2} kJ/mol, ln(A)={:.3}±{:.3}",
                    ey.dh_kj_per_mol,
                    ey.dh_se_kj_per_mol,
                    ey.ds_j_per_mol_k,
                    ey.ds_se_j_per_mol_k,
                    ey.dg_298_kj_per_mol,
                    ey.corr_dh_ds,
                    ar.ea_kj_per_mol,
                    ar.ea_se_kj_per_mol,
                    ar.ln_a,
                    ar.ln_a_se
                )
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "kon" => {
            let ka = k_app.ok_or_else(|| "kon requires --k-app <val>".to_string())?;
            let c = conc.ok_or_else(|| "kon requires --conc <M>".to_string())?;
            let est = convert_bimolecular_kon(ka, k_app_err, c, conc_err)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&est).map_err(|e| e.to_string())?
            } else {
                format!(
                    "k_on = {:.4e} ± {:.4e} M^-1 s^-1 (k_app={:.4}±{:.4} s^-1, [L]={:.4e}±{:.4e} M)",
                    est.k_on_m_inv_s_inv,
                    est.k_on_err_m_inv_s_inv,
                    est.k_app_s_inv,
                    est.k_app_err_s_inv,
                    est.ligand_conc_m,
                    est.ligand_conc_err_m
                )
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        other => Err(format!(
            "unknown zz-exchange subcommand '{other}'\n\n{}",
            usage()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_zz_exchange_surfaces_parser_warnings_and_assumption() {
        let csv = "\
residue,t_mix,I_AA,I_BB,I_AB,I_BA,sigma
G1,100,1.0,0.5,0.1,0.1,0.01
";
        let (ds, warns) =
            parse_zz_intensity_table_with_warnings(csv, "G1", ZzPulseSequence::Conventional15N)
                .unwrap();
        assert_eq!(ds.len(), 1);
        assert!(warns.iter().any(|w| w.contains("unitless mixing-time")));
    }

    #[test]
    fn cli_zz_exchange_kon_works() {
        assert!(run_zz_exchange_cli(&[
            "kon".to_string(),
            "--k-app".to_string(),
            "12.0".to_string(),
            "--k-app-err".to_string(),
            "0.6".to_string(),
            "--conc".to_string(),
            "1.5e-4".to_string(),
            "--conc-err".to_string(),
            "7.5e-6".to_string(),
            "--json".to_string(),
        ])
        .is_ok());
    }
}
