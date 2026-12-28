//! CLI subcommand `ferric zz-exchange` for $^{15}\text{N}$ ZZ-exchange / $z$-exchange / EXSY
//! kinetics fitting (`Spec 32` / `REQUEST_06`).
//!
//! Enforces:
//! - `X2`: Always calls `parse_zz_intensity_table_with_warnings` and surfaces parser warnings in
//!   both JSON and human-readable text output.
//! - `X3`: Prints `eta_assumption` directly next to every reported rate.
//! - `Z2`–`Z7`: Strict temperature header unit handling (`T_C` -> K, `chi2/dof`), strict option
//!   validation (no silent ignores), per-residue error collection, `fit-planes` delay unit warning,
//!   Miloushev `--pb-over-pa` text output, TROSY `chi2/dof`/`ci_reliable`/`converged`, and
//!   significant-figure formatting.

use std::fs;
use std::path::Path;

use nmr_core::spectrum::{read_bruker_pdata_2d, read_nmrpipe_2d, read_ucsf_2d, Spectrum2D};
use nmr_core::zz_exchange::{
    convert_bimolecular_kon, extract_zz_dataset_from_planes, fit_four_curve,
    fit_global_shared_rates, fit_miloushev_composite_ratio, fit_trosy_four_operator,
    fit_zz_temperature_series, parse_zz_intensity_table_with_warnings, EtaParameterization,
    TempRateDatum, ZzFitConfig, ZzParamEstimate, ZzPeakLink, ZzPulseSequence, ZzResidueDataset,
    ZzTransferTimings,
};
use serde_json::{json, Value};

fn usage() -> &'static str {
    "Usage: ferric zz-exchange <fit|fit-planes|global|temperature|kon> [options]\n\
\n\
Subcommands:\n\
  fit          Fit intensity table (CSV/TSV) with two-state, trosy-4op, or miloushev model\n\
  fit-planes   Extract peaks from 2D plane series (.ft2/.ucsf/Bruker pdata) and fit\n\
  global       Global shared-rate / shared-product fit across residues (F-test + dAICc/dBIC)\n\
  temperature  Weighted Arrhenius (Ea, ln A) and Eyring (dH‡, dS‡, corr, chi2/dof) regression\n\
  kon          Bimolecular k_on = k_app / [L] conversion with uncertainty propagation\n\
\n\
Common options:\n\
  --table <path>          Input CSV/TSV intensity table (header T_K or T_C for temperature)\n\
  --residue <name>        Default/filter residue label\n\
  --seq <kind>            conventional (default) | trosy\n\
  --model <kind>          two-state (default) | trosy-4op | miloushev\n\
  --eta-mode <mode>       ratio (default, product-only) | fixed-ratio | shared-r1 | unit\n\
  --eta-ratio <val>       Efficiency ratio eta_B/eta_A (requires --eta-mode fixed-ratio)\n\
  --eta-ratio-sd <val>    1-sigma uncertainty on eta_ratio (default 0.0)\n\
  --per-state             TROSY 4-op: fit per-state eta_z/rho_HH (often underdetermined)\n\
  --pb-over-pa <val>      External population ratio (> 0) for Miloushev X(T) rate resolution\n\
  --mc-reps <n>           Monte Carlo bootstrap replicates (default 200)\n\
  --seed <u64>            Deterministic PRNG seed\n\
  --alpha <val>           Homogeneity F-test significance level in (0, 1) (default 0.05)\n\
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
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 2 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!(
            "{flag} expects exactly 2 comma-separated finite floats 'h,n', got '{s}'"
        ));
    }
    let a = parts[0]
        .parse::<f64>()
        .map_err(|_| format!("{flag}: invalid float in '{s}'"))?;
    let b = parts[1]
        .parse::<f64>()
        .map_err(|_| format!("{flag}: invalid float in '{s}'"))?;
    if !a.is_finite() || !b.is_finite() {
        return Err(format!("{flag}: values must be finite in '{s}'"));
    }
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
    eta_ratio_sd_given: bool,
) -> Result<EtaParameterization, String> {
    match mode_str.trim().to_ascii_lowercase().as_str() {
        "ratio" | "free-ratio" | "product-only" => {
            if eta_ratio.is_some() || eta_ratio_sd_given {
                return Err(
                    "--eta-ratio / --eta-ratio-sd require --eta-mode fixed-ratio".to_string(),
                );
            }
            Ok(EtaParameterization::Ratio)
        }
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
        "shared-r1" | "shared_r1" => {
            if eta_ratio.is_some() || eta_ratio_sd_given {
                return Err(
                    "--eta-ratio / --eta-ratio-sd require --eta-mode fixed-ratio".to_string(),
                );
            }
            Ok(EtaParameterization::RatioSharedR1)
        }
        "unit" | "equal" => {
            if eta_ratio.is_some() || eta_ratio_sd_given {
                return Err(
                    "--eta-ratio / --eta-ratio-sd require --eta-mode fixed-ratio".to_string(),
                );
            }
            Ok(EtaParameterization::Unit)
        }
        other => Err(format!("unknown --eta-mode '{other}'")),
    }
}

/// Z2: Parse temperature table strictly reading the header unit (`T_K` vs `T_C`/`C`/`Celsius`).
fn parse_temp_table(text: &str) -> Result<(Vec<TempRateDatum>, Vec<String>), String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    let mut header_seen = false;
    let mut is_celsius = false;

    for (li, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let d = if line.contains('\t') { '\t' } else { ',' };
        let cols: Vec<&str> = line.split(d).map(str::trim).collect();
        if !header_seen {
            header_seen = true;
            if cols[0].parse::<f64>().is_err() {
                let h0 = cols[0].to_ascii_lowercase();
                if matches!(
                    h0.as_str(),
                    "t_c" | "temp_c" | "c" | "celsius" | "temperature_c" | "degc"
                ) {
                    is_celsius = true;
                    warnings.push(format!(
                        "temperature header '{}' detected as Celsius; converted to Kelvin (+273.15)",
                        cols[0]
                    ));
                } else if matches!(
                    h0.as_str(),
                    "t_k"
                        | "temp_k"
                        | "k"
                        | "kelvin"
                        | "temperature_k"
                        | "t"
                        | "temp"
                        | "temperature"
                ) {
                    if matches!(h0.as_str(), "t" | "temp" | "temperature") {
                        warnings.push(format!(
                            "unitless temperature header '{}' interpreted as Kelvin; use 'T_K' or 'T_C' explicitly",
                            cols[0]
                        ));
                    }
                } else {
                    return Err(format!(
                        "unrecognized temperature column header '{}' (accepted: T_K, temp_k, K, kelvin, temperature_k, T_C, temp_c, C, celsius, temperature_c, degC; unitless: T, temp, temperature)",
                        cols[0]
                    ));
                }
                continue;
            } else {
                warnings.push(
                    "headerless temperature table detected; assuming temperatures are in Kelvin (add explicit 'T_K' or 'T_C' header)"
                        .to_string(),
                );
            }
        }
        if cols.len() < 2 {
            return Err(format!("line {}: expected at least T,k columns", li + 1));
        }
        let raw_t = cols[0]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid temperature '{}'", li + 1, cols[0]))?;
        let temperature_k = if is_celsius { raw_t + 273.15 } else { raw_t };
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
    Ok((out, warnings))
}

fn fmt_sig(v: f64) -> String {
    if !v.is_finite() {
        "N/A".to_string()
    } else if v != 0.0 && (v.abs() < 1.0e-2 || v.abs() >= 1.0e4) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

fn fmt_est(label: &str, est: &Option<ZzParamEstimate>, unit: &str) -> String {
    match est {
        Some(e) => format!(
            "{label}={} ± {} {unit} [95% CI: {}, {}]",
            fmt_sig(e.value),
            fmt_sig(e.std_err),
            fmt_sig(e.ci95_lo),
            fmt_sig(e.ci95_hi)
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
        "  chi2={:.3}, dof={}, chi2/dof={:.3}, converged={}, ci_reliable={}",
        fit.chi2, fit.dof, fit.chi2_red, fit.converged, fit.ci_reliable
    ));
    if let Some(cens) = &fit.censoring {
        if let Some(ub) = cens.k_ab_upper_s_inv {
            lines.push(format!("  upper_bound k_AB <= {} s^-1", fmt_sig(ub)));
        }
        if let Some(ub) = cens.k_ba_upper_s_inv {
            lines.push(format!("  upper_bound k_BA <= {} s^-1", fmt_sig(ub)));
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

fn render_trosy_text(
    r: &nmr_core::zz_exchange::TrosyFourOpFitResult,
    parser_warnings: &[String],
) -> String {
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
    blk.push(format!(
        "  chi2={:.3}, dof={}, chi2/dof={:.3}, converged={}, ci_reliable={}",
        r.chi2, r.dof, r.chi2_red, r.converged, r.ci_reliable
    ));
    if let Some(cens) = &r.censoring {
        if let Some(ub) = cens.k_ab_upper_s_inv {
            blk.push(format!("  upper_bound k_AB <= {} s^-1", fmt_sig(ub)));
        }
        if let Some(ub) = cens.k_ba_upper_s_inv {
            blk.push(format!("  upper_bound k_BA <= {} s^-1", fmt_sig(ub)));
        }
    }
    for w in parser_warnings {
        blk.push(format!("  PARSER WARNING: {w}"));
    }
    for w in &r.warnings {
        blk.push(format!("  WARNING: {w}"));
    }
    blk.join("\n")
}

fn render_miloushev_text(
    r: &nmr_core::zz_exchange::MiloushevFitResult,
    parser_warnings: &[String],
) -> String {
    let mut blk = vec![format!(
        "Residue {} | Miloushev X(T) | identifiability={:?} | assumption=[composite_ratio(eta cancels identically)]",
        r.residue, r.identifiability
    )];
    let d_str = if r.d_at_lower_bound {
        format!(
            "D >= {} s^-1 (lower bound 2*sqrt(P_lo95); unconstrained above by X(T) when R1_A != R1_B)",
            fmt_sig(r.effective_d_s_inv.ci95_lo)
        )
    } else if let (Some(se), Some(hi)) = (r.effective_d_s_inv.std_err, r.effective_d_s_inv.ci95_hi)
    {
        format!(
            "D={} ± {} s^-1 [95% CI: {}, {}]",
            fmt_sig(r.effective_d_s_inv.value),
            fmt_sig(se),
            fmt_sig(r.effective_d_s_inv.ci95_lo),
            fmt_sig(hi)
        )
    } else {
        format!(
            "D >= {} s^-1 (lower bound 2*sqrt(P_lo95); upper value unconstrained)",
            fmt_sig(r.effective_d_s_inv.ci95_lo)
        )
    };
    blk.push(format!(
        "  k_AB*k_BA={} ± {} s^-2 [95% CI: {}, {}], {d_str}",
        fmt_sig(r.product_rate_s2.value),
        fmt_sig(r.product_rate_s2.std_err),
        fmt_sig(r.product_rate_s2.ci95_lo),
        fmt_sig(r.product_rate_s2.ci95_hi),
    ));
    if let (Some(kab), Some(kba)) = (r.k_ab_from_pop, r.k_ba_from_pop) {
        blk.push(format!(
            "  from supplied p_B/p_A: k_AB={} s^-1, k_BA={} s^-1",
            fmt_sig(kab),
            fmt_sig(kba)
        ));
    }
    for w in parser_warnings {
        blk.push(format!("  PARSER WARNING: {w}"));
    }
    for w in &r.warnings {
        blk.push(format!("  WARNING: {w}"));
    }
    blk.join("\n")
}

fn fit_one_dataset(
    ds: &ZzResidueDataset,
    model: &str,
    cfg: &ZzFitConfig,
    per_state: bool,
    pb_over_pa: Option<f64>,
    parser_warnings: &[String],
) -> Result<(String, Value), String> {
    match model {
        "two-state" | "2state" | "farrow" => {
            let r = fit_four_curve(ds, cfg)?;
            Ok((
                render_single_fit_text(&r, parser_warnings),
                serde_json::to_value(&r).map_err(|e| e.to_string())?,
            ))
        }
        "trosy-4op" | "trosy" | "4op" => {
            let r = fit_trosy_four_operator(ds, cfg, per_state)?;
            Ok((
                render_trosy_text(&r, parser_warnings),
                serde_json::to_value(&r).map_err(|e| e.to_string())?,
            ))
        }
        "miloushev" | "x" => {
            let r = fit_miloushev_composite_ratio(ds, pb_over_pa, cfg.max_iters)?;
            Ok((
                render_miloushev_text(&r, parser_warnings),
                serde_json::to_value(&r).map_err(|e| e.to_string())?,
            ))
        }
        other => Err(format!(
            "unknown --model '{other}' (expected two-state|trosy-4op|miloushev)"
        )),
    }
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
    let mut eta_ratio_sd_given = false;
    let mut per_state = false;
    let mut pb_over_pa: Option<f64> = None;
    let mut mc_reps = 200usize;
    let mut seed = 2026_0032_u64;
    let mut alpha = 0.05_f64;
    let mut alpha_given = false;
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
                eta_ratio_sd_given = true;
                eta_ratio_sd = next_arg(rest, &mut i, "--eta-ratio-sd")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --eta-ratio-sd".to_string())?;
            }
            "--per-state" => per_state = true,
            "--pb-over-pa" => {
                let v = next_arg(rest, &mut i, "--pb-over-pa")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --pb-over-pa".to_string())?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--pb-over-pa must be finite and > 0".to_string());
                }
                pb_over_pa = Some(v);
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
                let v = next_arg(rest, &mut i, "--alpha")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --alpha".to_string())?;
                if !v.is_finite() || v <= 0.0 || v >= 1.0 {
                    return Err(format!("--alpha must be finite and in (0, 1), got {v}"));
                }
                alpha = v;
                alpha_given = true;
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

    let eta_mode = build_eta_mode(&eta_mode_str, eta_ratio, eta_ratio_sd, eta_ratio_sd_given)?;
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
            let is_miloushev = matches!(model.as_str(), "miloushev" | "x");
            let is_trosy = matches!(model.as_str(), "trosy-4op" | "trosy" | "4op");
            if !is_miloushev && pb_over_pa.is_some() {
                return Err("--pb-over-pa is only valid with --model miloushev".to_string());
            }
            if !is_trosy && per_state {
                return Err("--per-state is only valid with --model trosy-4op".to_string());
            }
            if alpha_given {
                return Err("--alpha is only valid with 'global'".to_string());
            }
            let path = table_path.ok_or_else(|| "fit requires --table <path>".to_string())?;
            let text =
                fs::read_to_string(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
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
            // Z5: Return all good residue results plus per-residue error entries.
            let mut results_json: Vec<Value> = Vec::new();
            let mut errors_json: Vec<Value> = Vec::new();
            let mut text_blocks: Vec<String> = Vec::new();
            for ds in &selected {
                match fit_one_dataset(ds, &model, &cfg, per_state, pb_over_pa, &parser_warnings) {
                    Ok((txt, val)) => {
                        text_blocks.push(txt);
                        results_json.push(val);
                    }
                    Err(e) => {
                        text_blocks.push(format!("Residue {} | ERROR: {e}", ds.residue));
                        errors_json.push(json!({ "residue": ds.residue, "error": e }));
                    }
                }
            }
            if results_json.is_empty() && !errors_json.is_empty() {
                return Err(format!("all residues failed: {errors_json:?}"));
            }
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({
                    "parser_warnings": parser_warnings,
                    "results": results_json,
                    "errors": errors_json,
                }))
                .map_err(|e| e.to_string())?
            } else {
                text_blocks.join("\n\n")
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "fit-planes" => {
            if !matches!(
                model.as_str(),
                "two-state"
                    | "2state"
                    | "farrow"
                    | "trosy-4op"
                    | "trosy"
                    | "4op"
                    | "miloushev"
                    | "x"
            ) {
                return Err(format!(
                    "unknown --model '{model}' (expected two-state|trosy-4op|miloushev)"
                ));
            }
            let is_miloushev = matches!(model.as_str(), "miloushev" | "x");
            let is_trosy = matches!(model.as_str(), "trosy-4op" | "trosy" | "4op");
            if !is_miloushev && pb_over_pa.is_some() {
                return Err("--pb-over-pa is only valid with --model miloushev".to_string());
            }
            if !is_trosy && per_state {
                return Err("--per-state is only valid with --model trosy-4op".to_string());
            }
            if alpha_given {
                return Err("--alpha is only valid with 'global'".to_string());
            }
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
            let mut delay_warnings = Vec::new();
            if delays.iter().any(|&t| t > 10.0) {
                delay_warnings.push(
                    "delay value > 10.0 interpreted as seconds; confirm delays are in seconds (not milliseconds)"
                        .to_string(),
                );
            }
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
            let (txt, val) =
                fit_one_dataset(&ds, &model, &cfg, per_state, pb_over_pa, &delay_warnings)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({
                    "parser_warnings": delay_warnings,
                    "result": val,
                }))
                .map_err(|e| e.to_string())?
            } else {
                txt
            };
            write_or_print(&rendered, out_path.as_deref())
        }
        "global" => {
            if !matches!(model.as_str(), "two-state" | "2state" | "farrow") {
                return Err(format!(
                    "global fit currently supports only --model two-state (got '{model}')"
                ));
            }
            if per_state {
                return Err("--per-state is not supported by 'global' (2-state only)".to_string());
            }
            if pb_over_pa.is_some() {
                return Err(
                    "--pb-over-pa is not supported by 'global' (Miloushev only)".to_string()
                );
            }
            let path = table_path.ok_or_else(|| "global requires --table <path>".to_string())?;
            let text =
                fs::read_to_string(&path).map_err(|e| format!("failed to read '{path}': {e}"))?;
            let (all_ds, parser_warnings) =
                parse_zz_intensity_table_with_warnings(&text, "RES1", seq)?;
            let datasets: Vec<ZzResidueDataset> = if let Some(ref res_filter) = residue_arg {
                let want: Vec<&str> = res_filter
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                let missing: Vec<&str> = want
                    .iter()
                    .copied()
                    .filter(|w| !all_ds.iter().any(|d| d.residue == *w))
                    .collect();
                if !missing.is_empty() {
                    return Err(format!(
                        "residue(s) not found in '{path}': {}",
                        missing.join(", ")
                    ));
                }
                let filt: Vec<_> = all_ds
                    .into_iter()
                    .filter(|d| want.contains(&d.residue.as_str()))
                    .collect();
                if filt.len() < 2 {
                    return Err(
                        "global --residue filter must match at least 2 residues".to_string()
                    );
                }
                filt
            } else {
                all_ds
            };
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
            let (pts, parser_warnings) = parse_temp_table(&text)?;
            let (ey, ar) = fit_zz_temperature_series(&pts)?;
            let rendered = if json_out {
                serde_json::to_string_pretty(&json!({
                    "parser_warnings": parser_warnings,
                    "eyring": ey,
                    "arrhenius": ar,
                }))
                .map_err(|e| e.to_string())?
            } else {
                let mut lines = vec![
                    format!(
                        "Eyring: dH‡={:.2}±{:.2} kJ/mol, dS‡={:.2}±{:.2} J/(mol*K), dG‡(298K)={:.2} kJ/mol, corr(dH‡,dS‡)={:.4}, chi2/dof={:.3}",
                        ey.dh_kj_per_mol,
                        ey.dh_se_kj_per_mol,
                        ey.ds_j_per_mol_k,
                        ey.ds_se_j_per_mol_k,
                        ey.dg_298_kj_per_mol,
                        ey.corr_dh_ds,
                        ey.chi2_red
                    ),
                    format!(
                        "Arrhenius: Ea={:.2}±{:.2} kJ/mol, ln(A)={:.3}±{:.3}, chi2/dof={:.3}",
                        ar.ea_kj_per_mol, ar.ea_se_kj_per_mol, ar.ln_a, ar.ln_a_se, ar.chi2_red
                    ),
                ];
                for w in parser_warnings.iter().chain(ey.warnings.iter()) {
                    lines.push(format!("  WARNING: {w}"));
                }
                lines.join("\n")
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
                    "k_on = {:.4e} ± {:.4e} M^-1 s^-1 (k_app={}±{} s^-1, [L]={:.4e}±{:.4e} M)",
                    est.k_on_m_inv_s_inv,
                    est.k_on_err_m_inv_s_inv,
                    fmt_sig(est.k_app_s_inv),
                    fmt_sig(est.k_app_err_s_inv),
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
    fn cli_zz_exchange_z2_celsius_conversion_matches_kelvin() {
        let tc = "T_C,k\n10,0.50\n20,1.25\n30,2.90\n40,6.40\n";
        let tk = "T_K,k\n283.15,0.50\n293.15,1.25\n303.15,2.90\n313.15,6.40\n";
        let (pc, wc) = parse_temp_table(tc).unwrap();
        let (pk, _) = parse_temp_table(tk).unwrap();
        assert!(wc.iter().any(|w| w.contains("Celsius")));
        let (ec, _) = fit_zz_temperature_series(&pc).unwrap();
        let (ek, _) = fit_zz_temperature_series(&pk).unwrap();
        assert!((ec.dh_kj_per_mol - ek.dh_kj_per_mol).abs() < 1.0e-9);
        assert!(ec.dh_kj_per_mol > 50.0);
        assert!(parse_temp_table("T_F,k\n50,0.5\n").is_err());
    }

    #[test]
    fn cli_zz_exchange_z3_rejects_invalid_and_ignored_options() {
        assert!(build_eta_mode("ratio", Some(0.8), 0.0, false).is_err());
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            "missing.csv".into(),
            "--alpha".into(),
            "7".into()
        ])
        .is_err());
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            "missing.csv".into(),
            "--alpha".into(),
            "nan".into()
        ])
        .is_err());
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            "missing.csv".into(),
            "--pb-over-pa".into(),
            "-2".into()
        ])
        .is_err());
        assert!(
            run_zz_exchange_cli(&["fit-planes".into(), "--model".into(), "nonsense".into()])
                .is_err()
        );
        assert!(run_zz_exchange_cli(&[
            "global".into(),
            "--model".into(),
            "trosy-4op".into(),
            "--table".into(),
            "missing.csv".into()
        ])
        .is_err());
    }

    #[test]
    fn cli_zz_exchange_surfaces_parser_warnings_and_sig_figs() {
        assert_eq!(fmt_sig(0.0001234), "1.234e-4");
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
    fn cli_zz_exchange_z5_partial_bad_residue_keeps_good() {
        let dir = std::env::temp_dir().join(format!("ferric_zz_z5_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("mixed.csv");
        let csv = "\
residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma
BAD,0.1,1.0,0.5,0.1,0.1,0.01
GOOD,0.02,0.72,0.24,0.015,0.015,0.002
GOOD,0.08,0.61,0.20,0.050,0.048,0.002
GOOD,0.20,0.45,0.15,0.090,0.088,0.002
GOOD,0.45,0.26,0.09,0.105,0.102,0.002
GOOD,0.90,0.10,0.04,0.068,0.065,0.002
";
        fs::write(&p, csv).unwrap();
        let out_p = dir.join("out.json");
        run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            p.to_string_lossy().into(),
            "--mc-reps".into(),
            "0".into(),
            "--json".into(),
            "--out".into(),
            out_p.to_string_lossy().into(),
        ])
        .unwrap();
        let v: Value = serde_json::from_str(&fs::read_to_string(&out_p).unwrap()).unwrap();
        assert_eq!(v["results"].as_array().unwrap().len(), 1);
        assert_eq!(v["errors"].as_array().unwrap().len(), 1);
        assert_eq!(v["errors"][0]["residue"], "BAD");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_zz_exchange_y6_rejects_ignored_flags_and_missing_global_residue() {
        let dir = std::env::temp_dir().join(format!("ferric_zz_y6_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("two_res.csv");
        let csv = "\
residue,t_mix_s,I_AA,I_BB,I_AB,I_BA,sigma
G9,0.02,0.72,0.24,0.015,0.015,0.002
G9,0.08,0.61,0.20,0.050,0.048,0.002
G9,0.20,0.45,0.15,0.090,0.088,0.002
G9,0.45,0.26,0.09,0.105,0.102,0.002
G9,0.90,0.10,0.04,0.068,0.065,0.002
L10,0.02,0.72,0.24,0.015,0.015,0.002
L10,0.08,0.61,0.20,0.050,0.048,0.002
L10,0.20,0.45,0.15,0.090,0.088,0.002
L10,0.45,0.26,0.09,0.105,0.102,0.002
L10,0.90,0.10,0.04,0.068,0.065,0.002
";
        fs::write(&p, csv).unwrap();
        let ps = p.to_string_lossy().to_string();

        // fit rejects --pb-over-pa on non-miloushev, --per-state on non-trosy, --alpha on fit.
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            ps.clone(),
            "--model".into(),
            "two-state".into(),
            "--pb-over-pa".into(),
            "0.5".into(),
        ])
        .is_err());
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            ps.clone(),
            "--model".into(),
            "two-state".into(),
            "--per-state".into(),
        ])
        .is_err());
        assert!(run_zz_exchange_cli(&[
            "fit".into(),
            "--table".into(),
            ps.clone(),
            "--alpha".into(),
            "0.05".into(),
        ])
        .is_err());
        // global rejects --per-state, --pb-over-pa, and any nonexistent residue in list.
        assert!(run_zz_exchange_cli(&[
            "global".into(),
            "--table".into(),
            ps.clone(),
            "--per-state".into(),
        ])
        .is_err());
        assert!(run_zz_exchange_cli(&[
            "global".into(),
            "--table".into(),
            ps.clone(),
            "--pb-over-pa".into(),
            "0.5".into(),
        ])
        .is_err());
        let miss_err = run_zz_exchange_cli(&[
            "global".into(),
            "--table".into(),
            ps,
            "--residue".into(),
            "G9,Q1,L10".into(),
        ])
        .unwrap_err();
        assert!(miss_err.contains("Q1"), "got: {miss_err}");

        // Smaller #4 & #5: headerless temp table warns Kelvin; bad header lists accepted names.
        let (pts, warns) = parse_temp_table("283.15,1.0,0.1\n293.15,2.0,0.1\n303.15,4.0,0.1\n")
            .expect("headerless ok");
        assert_eq!(pts.len(), 3);
        assert!(warns.iter().any(|w| w.contains("headerless")));
        let bad_h = parse_temp_table("foo,rate\n1,2\n").unwrap_err();
        assert!(bad_h.contains("T_K") && bad_h.contains("T_C"));
        // W4: fit-planes coordinate pairs must have exactly 2 finite floats.
        assert!(parse_pair_f64("8.5,115.0", "--aa").is_ok());
        assert!(parse_pair_f64("8.5,115,7", "--aa").is_err());
        assert!(parse_pair_f64("8.5", "--aa").is_err());
        assert!(parse_pair_f64("8.5,nan", "--aa").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
