//! CLI subcommand `ferric conformers`: clean-room pure-Rust 3D conformer generation
//! with distance geometry, 4D metric-matrix embedding, UFF-inspired L-BFGS minimization,
//! Horn (1987) quaternion Kabsch alignment, Boltzmann weighting, and SDF/XYZ/JSON export.
//!
//! # Clean-Room Provenance
//! Original CLI wrapper over `nmr_core::chem_analyt::conformer_gen` and
//! `nmr_core::chem_analyt::conformer_shifts` derived from peer-reviewed methods:
//! - Crippen, G. M. & Havel, T. F., *Distance Geometry and Molecular Conformation*, 1988.
//! - Riniker, S. & Landrum, G. A., *J. Chem. Inf. Model.* **2015**, 55, 2562–2574.
//! - Rappé, A. K. et al., *J. Am. Chem. Soc.* **1992**, 114, 10024–10035.
//! - Horn, B. K. P., *J. Opt. Soc. Am. A* **1987**, 4, 629–642.

use std::fs;
use std::path::{Path, PathBuf};

use nmr_core::chem_analyt::conformer_gen::{
    conformer_to_sdf_block, conformer_to_xyz, generate_conformers, ConformerGenConfig,
    MAX_CONFORMER_GEN_COUNT,
};
use nmr_core::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, Atom3D, Bond3D, DEFAULT_TEMPERATURE_K,
};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::chem_mol::{parse_smiles, read_mol, read_sdf};
use serde::Serialize;

/// Maximum `--max-attempts` accepted by `ferric conformers` (`4 * MAX_CONFORMER_GEN_COUNT` = 256).
/// Neither MCP (`mcp.rs`) nor Python (`nmr-py/src/lib.rs`) accepts caller-supplied `max_attempts`
/// (both hardcode `24usize.max(n_conformers)` with `n_conformers <= 64`, while GUI uses
/// `(n_conf * 3).max(24)` <= 192); capping CLI at 256 covers all oversampling ranges safely.
const MAX_CLI_CONFORMER_ATTEMPTS: usize = MAX_CONFORMER_GEN_COUNT * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConformerOutputFormat {
    Sdf,
    Xyz,
    Json,
}

impl ConformerOutputFormat {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sdf" | "mol" => Ok(Self::Sdf),
            "xyz" => Ok(Self::Xyz),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "invalid --format {other:?} (expected 'sdf', 'xyz', or 'json')"
            )),
        }
    }
}

#[derive(Debug, Serialize)]
struct ConformerJsonEntry {
    id: String,
    energy_kcal_mol: f64,
    rel_energy_kcal_mol: f64,
    boltzmann_weight: f64,
    atoms: Vec<Atom3D>,
    bonds: Vec<Bond3D>,
}

#[derive(Debug, Serialize)]
struct ConformersJsonOutput {
    smiles: String,
    canonical_smiles: String,
    seed: u64,
    temperature_k: f64,
    n_conformers: usize,
    converged_count: usize,
    pruned_duplicates: usize,
    n_eff: f64,
    energies_kcal_mol: Vec<f64>,
    rel_energies_kcal_mol: Vec<f64>,
    boltzmann_weights: Vec<f64>,
    heavy_to_3d: Vec<usize>,
    heavy_attached_h: Vec<Vec<usize>>,
    warnings: Vec<String>,
    conformers: Vec<ConformerJsonEntry>,
}

pub fn conformers_usage() -> &'static str {
    "\
Usage:
  ferric conformers (--smiles <SMILES> | --input <file.{mol,sdf,sd,smi,smiles}>)
                    [--n-conformers <N>] [--seed <u64>] [--temp-k <K>]
                    [--max-attempts <N>] [--rmsd-threshold <A>] [--energy-window <kcal/mol>]
                    [--format sdf|xyz|json] [--out <path>]

Options:
  --smiles <SMILES>            Input molecule as SMILES string.
  --input, --in <path>         Input molecule file (.mol, .sdf, .sd, .smi, .smiles).
  --n-conformers <N>           Target number of deduplicated conformers (1..=64, default: 8).
  --seed <u64>                 Deterministic PRNG seed (default: 42).
  --temp-k <K>                 Temperature in Kelvin for Boltzmann weights (default: 298.15).
  --max-attempts <N>           Distance-geometry embedding attempts (1..=256, default: max(24, n_conformers)).
  --rmsd-threshold <A>         Heavy-atom Kabsch RMSD pruning threshold in Å (default: 0.35).
  --energy-window <kcal/mol>   Energy window above lowest conformer (default: 5.0).
  --format <sdf|xyz|json>      Output format (default: sdf).
  -o, --out <path>             Write output to file instead of stdout.
  -h, --help                   Show this help message.
"
}

fn load_input_mol(
    smiles_in: Option<&str>,
    input_path: Option<&Path>,
) -> Result<(String, String, AnalytMol), String> {
    match (smiles_in, input_path) {
        (Some(_), Some(_)) => Err("specify either --smiles or --input, not both".to_string()),
        (None, None) => Err(format!(
            "missing required input (--smiles <SMILES> or --input <file>)\n\n{}",
            conformers_usage()
        )),
        (Some(raw), None) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("invalid --smiles: must not be empty".to_string());
            }
            let mol = AnalytMol::from_smiles(trimmed)
                .map_err(|e| format!("invalid SMILES '{trimmed}': {e}"))?;
            let can = mol.to_smiles();
            Ok((trimmed.to_string(), can, mol))
        }
        (None, Some(path)) => {
            let txt = fs::read_to_string(path)
                .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let chem_mol = match ext.as_str() {
                "mol" => read_mol(&txt).map_err(|e| format!("MOL parse error: {e}"))?,
                "sdf" | "sd" => {
                    let recs = read_sdf(&txt).map_err(|e| format!("SDF parse error: {e}"))?;
                    recs.into_iter()
                        .next()
                        .ok_or_else(|| "SDF file contains no records".to_string())?
                        .molecule
                }
                "smi" | "smiles" => {
                    let tok = txt
                        .split_whitespace()
                        .next()
                        .ok_or_else(|| "SMILES file is empty".to_string())?;
                    parse_smiles(tok).map_err(|e| format!("SMILES parse error: {e}"))?
                }
                other => {
                    return Err(format!(
                        "unsupported input format '.{other}' (expected .mol, .sdf, .sd, .smi, .smiles)"
                    ));
                }
            };
            let amol = AnalytMol::from(&chem_mol);
            let can = amol.to_smiles();
            Ok((can.clone(), can, amol))
        }
    }
}

fn format_sdf_with_weights(
    conf_id: &str,
    conf: &nmr_core::chem_analyt::conformer_shifts::Conformer3D,
    rel_e: f64,
    weight: f64,
    temp_k: f64,
    n_eff: f64,
) -> String {
    let base = conformer_to_sdf_block(conf_id, conf);
    let body = base.strip_suffix("$$$$\n").unwrap_or(&base);
    format!(
        "{body}> <REL_ENERGY_KCAL_MOL>\n{rel_e:.4}\n\n> <BOLTZMANN_WEIGHT>\n{weight:.6}\n\n> <TEMPERATURE_K>\n{temp_k:.2}\n\n> <N_EFF>\n{n_eff:.4}\n\n$$$$\n"
    )
}

fn compute_n_eff(weights: &[f64]) -> f64 {
    let sum_sq: f64 = weights.iter().map(|w| w * w).sum();
    if sum_sq > 0.0 && sum_sq.is_finite() {
        1.0 / sum_sq
    } else {
        0.0
    }
}

fn write_output(path: &Path, contents: &str) -> Result<(), String> {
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

pub fn run_conformers_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", conformers_usage());
        return Ok(());
    }

    let mut smiles_in: Option<String> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut n_conformers: usize = 8;
    let mut seed: u64 = 42;
    let mut temp_k: f64 = DEFAULT_TEMPERATURE_K;
    let mut max_attempts_override: Option<usize> = None;
    let mut rmsd_threshold_a: f64 = 0.35;
    let mut energy_window_kcal_mol: f64 = 5.0;
    let mut format = ConformerOutputFormat::Sdf;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--smiles" => smiles_in = Some(next_val(&mut i, flag)?.to_string()),
            "--input" | "--in" => input_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--n-conformers" => {
                let raw = next_val(&mut i, flag)?;
                let v: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --n-conformers {raw:?}: {e}"))?;
                if v == 0 || v > MAX_CONFORMER_GEN_COUNT {
                    return Err(format!(
                        "--n-conformers must be in 1..={MAX_CONFORMER_GEN_COUNT}, got {v}"
                    ));
                }
                n_conformers = v;
            }
            "--seed" => {
                let raw = next_val(&mut i, flag)?;
                seed = raw
                    .parse()
                    .map_err(|e| format!("invalid --seed {raw:?}: {e}"))?;
            }
            "--temp-k" => {
                let raw = next_val(&mut i, flag)?;
                let v: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --temp-k {raw:?}: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "invalid --temp-k {raw:?}: must be finite and > 0 K"
                    ));
                }
                temp_k = v;
            }
            "--max-attempts" => {
                let raw = next_val(&mut i, flag)?;
                let v: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --max-attempts {raw:?}: {e}"))?;
                if v == 0 || v > MAX_CLI_CONFORMER_ATTEMPTS {
                    return Err(format!(
                        "--max-attempts must be in 1..={MAX_CLI_CONFORMER_ATTEMPTS}, got {v}"
                    ));
                }
                max_attempts_override = Some(v);
            }
            "--rmsd-threshold" => {
                let raw = next_val(&mut i, flag)?;
                let v: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --rmsd-threshold {raw:?}: {e}"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "invalid --rmsd-threshold {raw:?}: must be finite and >= 0"
                    ));
                }
                rmsd_threshold_a = v;
            }
            "--energy-window" => {
                let raw = next_val(&mut i, flag)?;
                let v: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --energy-window {raw:?}: {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!(
                        "invalid --energy-window {raw:?}: must be finite and > 0"
                    ));
                }
                energy_window_kcal_mol = v;
            }
            "--format" => format = ConformerOutputFormat::parse(next_val(&mut i, flag)?)?,
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric conformers`\n\n{}",
                    conformers_usage()
                ));
            }
        }
        i += 1;
    }

    let (input_smiles, canonical_smiles, mol) =
        load_input_mol(smiles_in.as_deref(), input_path.as_deref())?;

    let cfg = ConformerGenConfig {
        n_conformers,
        max_attempts: max_attempts_override.unwrap_or_else(|| 24usize.max(n_conformers)),
        seed,
        rmsd_threshold_a,
        energy_window_kcal_mol,
        temperature_k: temp_k,
        ..ConformerGenConfig::default()
    };

    let gen = generate_conformers(&mol, &cfg).map_err(|e| e.to_string())?;
    let energies: Vec<f64> = gen
        .ensemble
        .conformers
        .iter()
        .map(|c| c.energy_kcal_mol)
        .collect();
    let e_min = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let rel_energies: Vec<f64> = energies.iter().map(|&e| (e - e_min).max(0.0)).collect();
    let weights = compute_boltzmann_weights(&energies, temp_k).map_err(|e| e.to_string())?;
    let n_eff = compute_n_eff(&weights);

    let rendered = match format {
        ConformerOutputFormat::Sdf => {
            let mut out = String::new();
            for ((conf, &rel_e), &w) in gen
                .ensemble
                .conformers
                .iter()
                .zip(rel_energies.iter())
                .zip(weights.iter())
            {
                out.push_str(&format_sdf_with_weights(
                    &conf.id, conf, rel_e, w, temp_k, n_eff,
                ));
            }
            out
        }
        ConformerOutputFormat::Xyz => {
            let mut out = String::new();
            for conf in &gen.ensemble.conformers {
                out.push_str(&conformer_to_xyz(conf));
            }
            out
        }
        ConformerOutputFormat::Json => {
            let conformers: Vec<ConformerJsonEntry> = gen
                .ensemble
                .conformers
                .iter()
                .zip(rel_energies.iter())
                .zip(weights.iter())
                .map(|((c, &rel_e), &w)| ConformerJsonEntry {
                    id: c.id.clone(),
                    energy_kcal_mol: c.energy_kcal_mol,
                    rel_energy_kcal_mol: rel_e,
                    boltzmann_weight: w,
                    atoms: c.atoms.clone(),
                    bonds: c.bonds.clone(),
                })
                .collect();
            let payload = ConformersJsonOutput {
                smiles: input_smiles,
                canonical_smiles,
                seed,
                temperature_k: temp_k,
                n_conformers: conformers.len(),
                converged_count: gen.converged_count,
                pruned_duplicates: gen.pruned_duplicates,
                n_eff,
                energies_kcal_mol: energies.clone(),
                rel_energies_kcal_mol: rel_energies.clone(),
                boltzmann_weights: weights.clone(),
                heavy_to_3d: gen.heavy_to_3d,
                heavy_attached_h: gen.heavy_attached_h,
                warnings: gen.warnings.clone(),
                conformers,
            };
            let mut s = serde_json::to_string_pretty(&payload)
                .map_err(|e| format!("failed to serialize conformers JSON: {e}"))?;
            s.push('\n');
            s
        }
    };

    if let Some(ref dest) = out_path {
        write_output(dest, &rendered)?;
    } else {
        print!("{rendered}");
    }

    eprintln!(
        "Generated {} conformer(s) (converged={}, pruned={}, seed={}, T={:.2} K, N_eff={:.3})",
        gen.ensemble.conformers.len(),
        gen.converged_count,
        gen.pruned_duplicates,
        seed,
        temp_k,
        n_eff
    );
    for ((conf, &rel_e), &w) in gen
        .ensemble
        .conformers
        .iter()
        .zip(rel_energies.iter())
        .zip(weights.iter())
    {
        eprintln!(
            "  {}: E={:.4} kcal/mol (dE={:.4}), w={:.4}",
            conf.id, conf.energy_kcal_mol, rel_e, w
        );
    }
    for w in &gen.warnings {
        eprintln!("warning: {w}");
    }

    Ok(())
}
