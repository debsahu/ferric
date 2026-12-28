//! CLI subcommand `ferric generate` (`docs/specs/31-de-novo-structure-generator.md`,
//! Phase 39 `REQUEST_04`): clean-room de novo constitutional structure generation
//! (Stage 1 exhaustive, Stage 2 constraint-propagating, Stage 3 Faulon 1996 guided SA).
//!
//! # Clean-Room Provenance
//! Thin CLI wrapper over `nmr_core::chem_analyt::{structure_gen, structure_gen_guided}`:
//! - Faulon, J.-L. (1996) *J. Chem. Inf. Comput. Sci.* 36(4), 731–740.
//! - McKay, B. D. (1981); McKay, B. D. & Piperno, A. (2014).
//! - Nuzillard, J.-M. & Massiot, G. (1991) *Anal. Chim. Acta* 242, 37–41.
//! - Elyashberg, M. E., Williams, A. J. & Blinov, K. A. (2012) RSC.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::PathBuf;

use serde::Serialize;

use nmr_core::chem_analyt::structure_gen::{
    generate_structures, parse_molecular_formula, SearchStatus, StructureGenConfig,
    StructureGenConstraints, StructureGenResult, DEFAULT_INTERACTIVE_MAX_CANDIDATES,
};
use nmr_core::chem_analyt::structure_gen_guided::{
    generate_structures_auto, generate_structures_guided, GuidedSearchConfig,
};

const MAX_CONSTRAINTS_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GenerateMode {
    Auto,
    Exhaustive,
    Guided,
}

impl GenerateMode {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "exhaustive" => Ok(Self::Exhaustive),
            "guided" => Ok(Self::Guided),
            other => Err(format!(
                "invalid --mode {other:?} (expected auto|exhaustive|guided)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Exhaustive => "exhaustive",
            Self::Guided => "guided",
        }
    }
}

#[derive(Debug, Serialize)]
struct GenerateCliOutput<'a> {
    mode: &'static str,
    used_guided_search: bool,
    truncation_warning: Option<String>,
    #[serde(flatten)]
    result: &'a StructureGenResult,
}

pub fn run_generate_cli(args: &[String]) -> Result<(), String> {
    let mut formula_raw: Option<String> = None;
    let mut constraints_path: Option<PathBuf> = None;
    let mut mode = GenerateMode::Auto;
    let mut cfg = StructureGenConfig {
        max_candidates: DEFAULT_INTERACTIVE_MAX_CANDIDATES,
        ..Default::default()
    };
    let mut guided_cfg = GuidedSearchConfig::default();
    let mut json_out = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--formula" | "-f" => {
                i += 1;
                formula_raw = Some(
                    args.get(i)
                        .ok_or_else(|| "missing value for --formula".to_string())?
                        .clone(),
                );
            }
            "--constraints" | "-c" => {
                i += 1;
                constraints_path =
                    Some(PathBuf::from(args.get(i).ok_or_else(|| {
                        "missing value for --constraints".to_string()
                    })?));
            }
            "--mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --mode".to_string())?;
                mode = GenerateMode::parse(v)?;
            }
            "--seed" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --seed".to_string())?;
                cfg.seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value {v:?}"))?;
            }
            "--max-candidates" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-candidates".to_string())?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-candidates value {v:?}"))?;
                if parsed == 0 || parsed > 5_000 {
                    return Err(format!(
                        "invalid --max-candidates value {parsed}: must be in 1..=5000"
                    ));
                }
                cfg.max_candidates = parsed;
            }
            "--max-nodes" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-nodes".to_string())?;
                cfg.max_nodes = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid --max-nodes value {v:?}"))?,
                );
            }
            "--max-time-ms" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-time-ms".to_string())?;
                cfg.max_time_ms = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid --max-time-ms value {v:?}"))?,
                );
            }
            "--max-hmbc-violations" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-hmbc-violations".to_string())?;
                cfg.max_hmbc_violations = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-hmbc-violations value {v:?}"))?;
            }
            "--max-cosy-violations" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --max-cosy-violations".to_string())?;
                cfg.max_cosy_violations = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-cosy-violations value {v:?}"))?;
            }
            "--restarts" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --restarts".to_string())?;
                guided_cfg.num_restarts = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --restarts value {v:?}"))?;
            }
            "--steps" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --steps".to_string())?;
                guided_cfg.steps_per_restart = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --steps value {v:?}"))?;
            }
            "--exclude-strained-cages" => {
                cfg.exclude_strained_cages = true;
            }
            "--json" => {
                json_out = true;
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| "missing value for --out".to_string())?,
                ));
            }
            "--help" | "-h" => {
                println!(
                    "ferric generate -- Clean-room de novo constitutional structure generator\n\
                     Usage:\n\
                       ferric generate --formula <FORMULA> [--constraints <file.json>] [--mode auto|exhaustive|guided] \\\n\
                                       [--seed <u64>] [--max-candidates <N>] [--max-nodes <N>] [--max-time-ms <N>] \\\n\
                                       [--max-hmbc-violations <N>] [--max-cosy-violations <N>] [--restarts <N>] \\\n\
                                       [--steps <N>] [--exclude-strained-cages] [--json] [-o <out>]\n\n\
                     Options:\n\
                       --formula, -f <FORMULA>     Molecular formula (Hill or general, <= 200 heavy atoms)\n\
                       --constraints, -c <file>    Optional DEPT/HSQC/COSY/HMBC/fragment constraints JSON\n\
                       --mode <auto|exhaustive|guided> Search mode [default: auto]\n\
                       --seed <u64>                Deterministic seed [default: 42]\n\
                       --max-candidates <N>        Maximum unique isomers returned (1..=5000) [default: 500]\n\
                       --max-nodes <N>             Optional search node limit\n\
                       --max-time-ms <N>           Optional wall-clock limit in ms\n\
                       --max-hmbc-violations <N>   Allowed HMBC violations [default: 1]\n\
                       --max-cosy-violations <N>   Allowed COSY violations [default: 0]\n\
                       --restarts <N>              Stage 3 guided SA restarts [default: 64]\n\
                       --steps <N>                 Stage 3 SA steps per restart [default: 6000]\n\
                       --exclude-strained-cages    Exclude unsaturated / edge-sharing fused 3-rings\n\
                       --json                      Emit full JSON output (including truncation_warning)\n\
                       --out, -o <path>            Write output to file\n\
                       --help, -h                  Show this help message"
                );
                return Ok(());
            }
            other => {
                return Err(format!("unknown flag for `ferric generate`: {other:?}"));
            }
        }
        i += 1;
    }

    let formula_str = formula_raw.ok_or_else(|| {
        "missing required --formula <FORMULA> (e.g. `ferric generate --formula C4H8O`)".to_string()
    })?;
    let formula = parse_molecular_formula(&formula_str).map_err(|e| e.to_string())?;

    let constraints = if let Some(path) = constraints_path {
        let f = File::open(&path)
            .map_err(|e| format!("failed to open constraints file {}: {e}", path.display()))?;
        let mut buf = String::new();
        f.take(MAX_CONSTRAINTS_BYTES + 1)
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read constraints file {}: {e}", path.display()))?;
        if buf.len() as u64 > MAX_CONSTRAINTS_BYTES {
            return Err("constraints JSON exceeds 16 MiB limit".to_string());
        }
        serde_json::from_str::<StructureGenConstraints>(&buf)
            .map_err(|e| format!("invalid constraints JSON in {}: {e}", path.display()))?
    } else {
        StructureGenConstraints::default()
    };

    let (result, used_guided_search) = match mode {
        GenerateMode::Exhaustive => {
            let r = generate_structures(&formula, &constraints, &cfg).map_err(|e| e.to_string())?;
            (r, false)
        }
        GenerateMode::Guided => {
            let r = generate_structures_guided(&formula, &constraints, &cfg, &guided_cfg)
                .map_err(|e| e.to_string())?;
            (r, true)
        }
        GenerateMode::Auto => generate_structures_auto(&formula, &constraints, &cfg, &guided_cfg)
            .map_err(|e| e.to_string())?,
    };

    let truncation_warning: Option<String> = match result.status {
        SearchStatus::StoppedAtCandidateLimit => Some(format!(
            "generation stopped at max_candidates ({} returned); additional valid isomers may exist",
            result.structures.len()
        )),
        SearchStatus::StoppedAtNodeLimit => Some(format!(
            "generation stopped at max_nodes ({} explored); results may be incomplete",
            result.nodes_explored
        )),
        SearchStatus::StoppedAtTimeLimit => Some(format!(
            "generation stopped at max_time_ms ({:.0} ms); results may be incomplete",
            result.elapsed_ms
        )),
        _ => None,
    };

    let rendered = if json_out {
        let payload = GenerateCliOutput {
            mode: mode.as_str(),
            used_guided_search,
            truncation_warning,
            result: &result,
        };
        serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("JSON serialization failed: {e}"))?
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "formula={} status={:?} mode={} guided={} count={} upper_bounds={} nodes={} pruned={} dups={} elapsed_ms={:.2}",
            result.formula,
            result.status,
            mode.as_str(),
            used_guided_search,
            result.structures.len(),
            result.violations_are_upper_bounds,
            result.nodes_explored,
            result.nodes_pruned,
            result.duplicates_rejected,
            result.elapsed_ms
        );
        if let Some(ref tw) = truncation_warning {
            let _ = writeln!(out, "WARNING (cap): {tw}");
        }
        for w in &result.warnings {
            let _ = writeln!(out, "warning: {w}");
        }
        for (idx, s) in result.structures.iter().enumerate() {
            let _ = writeln!(
                out,
                "{:>5}\t{}\thmbc_v={}\tcosy_v={}",
                idx + 1,
                s.smiles,
                s.hmbc_violations,
                s.cosy_violations
            );
        }
        out
    };

    if let Some(path) = out_path {
        fs::write(&path, rendered)
            .map_err(|e| format!("failed to write output {}: {e}", path.display()))?;
    } else {
        print!("{rendered}");
    }
    Ok(())
}
