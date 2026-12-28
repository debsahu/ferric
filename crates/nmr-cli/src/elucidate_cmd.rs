//! CLI subcommand `ferric elucidate` (`T35.2`, `docs/specs/29-agentic-structure-elucidation.md`):
//! closed-loop small-molecule CASE engine (`validate -> simulate -> score -> rank -> suggest-2D-experiment`)
//! with pentavalent nitro normalization, rejected-candidate visibility, and Shannon mutual-information
//! 2D experiment selection.
//!
//! # Clean-Room Provenance
//! Original clean-room CLI wrapper over `nmr_core::chem_analyt::elucidation` grounded in
//! peer-reviewed literature:
//! - Elyashberg, M. E., Williams, A. J. & Blinov, K. A., *Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**.
//! - Kuhn, H. W., *Nav. Res. Logist. Q.* **1955**, 2, 83–97; Munkres, J., *J. Soc. Ind.
//!   Appl. Math.* **1957**, 5, 32–38 (exact optimal peak matching).
//! - Shannon, C. E., *Bell Syst. Tech. J.* **1948**, 27, 379–423; Lindley, D. V.,
//!   *Ann. Math. Stat.* **1956**, 27, 986–1005 (expected mutual information gain in bits).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use nmr_core::chem_analyt::elucidation::{
    run_elucidation_loop, simulate_candidate_spectra, validate_candidate_smiles,
    CandidateValidationSpec, ElucidationSessionResult, ForwardSimulationConfig, ObservedC13Peak,
    ObservedCrossPeak2D, ObservedH1Peak, ObservedSpectra, ScoringConfig, SuggestionConfig,
    ThroughSpaceContact,
};
use nmr_core::chem_analyt::isomer_search::{
    diagnose_elucidation_residuals, expand_and_rank_regioisomers, IsomerExpansionConfig,
    ResidualCritique,
};
use nmr_core::chem_analyt::structure_gen::{
    parse_molecular_formula, SearchStatus, StructureGenConfig, StructureGenConstraints,
    DEFAULT_INTERACTIVE_MAX_CANDIDATES, DEFAULT_INTERACTIVE_MAX_NODES,
};
use nmr_core::chem_analyt::structure_gen_guided::{
    generate_structures_auto, select_top_candidates_by_nmr, GuidedSearchConfig,
};

/// Maximum JSON input size accepted by `ferric elucidate --input` (`16 MiB`).
const MAX_ELUCIDATE_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum candidate SMILES accepted in a single CLI session (raised for `--generate`).
const MAX_ELUCIDATE_CANDIDATES: usize = 512;

/// Maximum observed peaks accepted per spectrum (mirrors MCP cap).
const MAX_ELUCIDATE_PEAKS_PER_SPECTRUM: usize = 1_024;

/// Default spectrometer frequency recorded in metadata (`MHz`).
const DEFAULT_SPECTROMETER_MHZ: f64 = 400.0;

#[derive(Clone, Debug, Default, Deserialize)]
struct ObservedJson {
    #[serde(default)]
    h1_ppm: Option<Vec<f64>>,
    #[serde(default)]
    c13_ppm: Option<Vec<f64>>,
    #[serde(default)]
    h1_peaks: Option<Vec<ObservedH1Peak>>,
    #[serde(default)]
    c13_peaks: Option<Vec<ObservedC13Peak>>,
    #[serde(default)]
    hsqc: Option<Vec<ObservedCrossPeak2D>>,
    #[serde(default)]
    hmbc: Option<Vec<ObservedCrossPeak2D>>,
    #[serde(default)]
    cosy: Option<Vec<ObservedCrossPeak2D>>,
    #[serde(default)]
    noesy: Option<Vec<ObservedCrossPeak2D>>,
    #[serde(default)]
    roesy: Option<Vec<ObservedCrossPeak2D>>,
}

impl ObservedJson {
    fn validate_peak_counts(&self) -> Result<(), String> {
        let check = |name: &str, count: usize| -> Result<(), String> {
            if count > MAX_ELUCIDATE_PEAKS_PER_SPECTRUM {
                return Err(format!(
                    "observed.{name} peak count ({count}) exceeds maximum allowed limit ({MAX_ELUCIDATE_PEAKS_PER_SPECTRUM})"
                ));
            }
            Ok(())
        };
        if let Some(ref v) = self.h1_ppm {
            check("h1_ppm", v.len())?;
        }
        if let Some(ref v) = self.c13_ppm {
            check("c13_ppm", v.len())?;
        }
        if let Some(ref v) = self.h1_peaks {
            check("h1_peaks", v.len())?;
        }
        if let Some(ref v) = self.c13_peaks {
            check("c13_peaks", v.len())?;
        }
        if let Some(ref v) = self.hsqc {
            check("hsqc", v.len())?;
        }
        if let Some(ref v) = self.hmbc {
            check("hmbc", v.len())?;
        }
        if let Some(ref v) = self.cosy {
            check("cosy", v.len())?;
        }
        if let Some(ref v) = self.noesy {
            check("noesy", v.len())?;
        }
        if let Some(ref v) = self.roesy {
            check("roesy", v.len())?;
        }
        Ok(())
    }

    fn into_observed_spectra(self) -> ObservedSpectra {
        ObservedSpectra {
            h1_ppm: self.h1_ppm,
            c13_ppm: self.c13_ppm,
            h1_peaks: self.h1_peaks,
            c13_peaks: self.c13_peaks,
            hsqc: self.hsqc,
            hmbc: self.hmbc,
            cosy: self.cosy,
            noesy: self.noesy,
            roesy: self.roesy,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ElucidateJsonInput {
    #[serde(default)]
    candidates: Vec<String>,
    #[serde(default)]
    constraints: Option<StructureGenConstraints>,
    #[serde(default)]
    observed: ObservedJson,
    #[serde(default)]
    formula: Option<String>,
    #[serde(default)]
    solvent: Option<String>,
    #[serde(default)]
    mhz: Option<f64>,
    #[serde(default)]
    exact_mass_da: Option<f64>,
    #[serde(default)]
    exact_mass_tol_da: Option<f64>,
    #[serde(default)]
    require_neutral: bool,
    #[serde(default)]
    beta: Option<f64>,
    #[serde(default)]
    through_space_contacts: Option<BTreeMap<String, Vec<ThroughSpaceContact>>>,
}

#[derive(Clone, Debug, Serialize)]
struct ExpansionProvenanceEntry {
    move_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_smiles: Option<String>,
    step: usize,
}

#[derive(Clone, Debug, Serialize)]
struct ElucidateExpansionSummary {
    generated_count: usize,
    rejected_seed_count: usize,
    truncated: bool,
    provenance: BTreeMap<String, ExpansionProvenanceEntry>,
}

#[derive(Clone, Debug, Serialize)]
struct ElucidateGenerationSummary {
    formula: String,
    status: SearchStatus,
    used_guided_search: bool,
    generated_count: usize,
    /// Total raw user-supplied candidates in input JSON before dedup/capping (AA1/N5).
    supplied_count: usize,
    /// User-supplied candidates dropped because supplied inputs alone exceeded 512 (AA1/N5).
    supplied_dropped: usize,
    passed_to_ranking: usize,
    /// Generated candidates placed into the ranking pool (excludes duplicates of supplied; AA1).
    #[serde(skip)]
    generated_kept: usize,
    /// Generated candidates already matched by a user-supplied candidate (AA1).
    #[serde(skip)]
    generated_matched_supplied: usize,
    /// Unique user-supplied candidates kept in the ranking pool (AA1).
    #[serde(skip)]
    supplied_kept: usize,
    /// Duplicate user-supplied candidates deduplicated against earlier supplied entries (AA1).
    #[serde(skip)]
    supplied_dups: usize,
    violations_are_upper_bounds: bool,
    nodes_explored: u64,
    elapsed_ms: f64,
    warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
struct ElucidateCliOutput {
    source: String,
    synthetic_demo: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    formula_constraint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    solvent: Option<String>,
    mhz: f64,
    field_note: &'static str,
    #[serde(default)]
    warnings: Vec<String>,
    critique: ResidualCritique,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation: Option<ElucidateGenerationSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    expansion: Option<ElucidateExpansionSummary>,
    session: ElucidationSessionResult,
}

pub fn elucidate_usage() -> &'static str {
    "ferric elucidate -- Closed-loop small-molecule structure elucidation (CASE) loop\n\
     Usage:\n\
       ferric elucidate (--input <case.json> | --demo) [--formula <FORMULA>] \\\n\
                        [--solvent <SOLVENT>] [--mhz <f64>] [--expand-isomers] \\\n\
                        [--max-expanded <N>] [--max-steps <1|2>] [--no-ring-shifts] \\\n\
                        [--no-linker-reversals] [--no-fg-swaps] [--json] [-o <out.txt|out.json>]\n\n\
     Options:\n\
       --demo                 Run built-in SYNTHETIC DEMONSTRATION (C4H8O2 constitutional isomers)\n\
       --input <path>         Input JSON file (bounded regular file, <= 16 MiB); see schema below\n\
       --formula <FORMULA>    Override molecular formula constraint (e.g. C4H8O2)\n\
       --solvent <SOLVENT>    Override simulation solvent (e.g. CDCl3, DMSO-d6, D2O) [default: CDCl3]\n\
       --mhz <f64>            Spectrometer 1H frequency in MHz > 0 [default: 400.0]\n\
                              (recorded in metadata; forward ppm shift prediction is field-independent)\n\
       --expand-isomers       Expand seeds via clean-room regioisomer moves (off by default)\n\
       --generate             Generate candidate structures from --formula (and optional JSON constraints) before ranking\n\
       --gen-max-candidates <N> Max generated isomers (1..=5000) [default: 500]\n\
       --gen-max-nodes <N>    Search node cap during generation [default: 500000]\n\
       --gen-max-time-ms <N>  Optional wall-clock limit (ms) during generation\n\
       --gen-seed <u64>       Deterministic seed for generation [default: 42]\n\
       --exclude-strained-cages Exclude unsaturated / edge-sharing fused 3-rings during generation\n\
       --max-expanded <N>     Maximum expanded canonical candidates (1..=256) [default: 64]\n\
       --max-steps <N>        Maximum BFS expansion depth (1..=2) [default: 1]\n\
       --no-ring-shifts       Disable ring-position substituent shifts during expansion\n\
       --no-linker-reversals  Disable amide/ester/CH2O/CH2NH/SO2NH linker reversals\n\
       --no-fg-swaps          Disable isomeric functional-group swaps during expansion\n\
       --json                 Emit full elucidation result as pretty JSON\n\
       -o | --out <path>      Write output summary (or JSON for .json extension) to file\n\
       -h | --help            Show this help message\n\n\
     --input JSON schema:\n\
       {\n\
         \"candidates\": [\"CCOC(=O)C\", \"CCC(=O)OC\"],          // required, 1..=256 SMILES strings\n\
         \"observed\": {                                       // omit or null = not acquired; [] = acquired empty; <= 1024 peaks per spectrum\n\
           \"h1_ppm\":    [4.12, 2.04, 1.26],                                                 // optional 1H peaks (mutually exclusive with h1_peaks)\n\
           \"c13_ppm\":   [171.1, 60.4, 21.0, 14.2],                                          // optional 13C peaks (mutually exclusive with c13_peaks)\n\
           \"h1_peaks\":  [{\"shift_ppm\": 4.12, \"integral\": 2, \"multiplicity\": \"q\", \"j_hz\": [7.1]}], // optional rich 1H peaks\n\
           \"c13_peaks\": [{\"shift_ppm\": 171.1, \"carbon_type\": \"C\"}],                      // optional rich 13C DEPT peaks (C|CH|CH2|CH3)\n\
           \"hsqc\":      [{\"f2_ppm\": 4.12, \"f1_ppm\": 60.4, \"carbon_type\": \"CH2\"}],        // optional 2D (f2=1H, f1=13C; optional CH|CH2|CH3)\n\
           \"hmbc\":    [{\"f2_ppm\": 4.12, \"f1_ppm\": 171.1}],   // optional 2D (f2=1H, f1=13C)\n\
           \"cosy\":    [{\"f2_ppm\": 4.12, \"f1_ppm\": 1.26}],    // optional 2D (f2=1H, f1=1H)\n\
           \"noesy\":   [{\"f2_ppm\": 4.12, \"f1_ppm\": 1.26}],    // optional 2D (f2=1H, f1=1H)\n\
           \"roesy\":   [{\"f2_ppm\": 4.12, \"f1_ppm\": 1.26}]     // optional 2D (f2=1H, f1=1H)\n\
         },\n\
         \"formula\": \"C4H8O2\",                                // optional molecular formula filter\n\
         \"solvent\": \"CDCl3\",                                 // optional solvent (default: CDCl3)\n\
         \"mhz\": 400.0,                                       // optional spectrometer frequency (MHz)\n\
         \"exact_mass_da\": 88.05243,                          // optional monoisotopic mass filter (Da)\n\
         \"exact_mass_tol_da\": 0.005,                         // optional mass tolerance (Da, default: 0.005)\n\
         \"require_neutral\": false,                           // optional neutrality gate (default: false)\n\
         \"beta\": 0.47,                                       // optional softmax inverse temperature (> 0; dev-calibrated default: 0.47)\n\
         \"through_space_contacts\": {                         // optional per-SMILES 3D H-H contacts (Angstrom)\n\
           \"CCOC(=O)C\": [{\"atom_a\": 0, \"atom_b\": 1, \"distance_angstrom\": 2.4}]\n\
         }\n\
       }\n\n\
     Notes:\n\
       - Standard pentavalent nitro groups R-N(=O)=O (R in {C,N,O,S}) are normalized internally\n\
         to R-[N+](=O)[O-] before valence, formula, RDBE, and shift checks.\n\
       - Invalid candidates are never silently dropped: they appear in rejected_candidates and\n\
         the rejection count is surfaced in summary_note."
}

fn read_bounded_utf8(path: &Path, max_bytes: u64, label: &str) -> Result<String, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to stat {label} '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "{label} '{}' must be a regular file (symlinks and special files are rejected)",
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

/// Built-in synthetic demonstration using `C4H8O2` constitutional isomers.
/// Observed 1D `1H` and `13C` peaks are synthesized deterministically from ethyl acetate
/// so users can inspect posterior ranking and Shannon MI 2D experiment recommendations.
fn demo_synthetic_input(solvent: Option<&str>) -> Result<(ElucidateJsonInput, String), String> {
    let candidates = vec![
        "CCOC(=O)C".to_string(),
        "CCC(=O)OC".to_string(),
        "CCCC(=O)O".to_string(),
        "CC(C)C(=O)O".to_string(),
    ];
    let sim_cfg = ForwardSimulationConfig {
        solvent: Some(solvent.unwrap_or("CDCl3").to_string()),
        ..ForwardSimulationConfig::default()
    };
    let truth = validate_candidate_smiles(&candidates[0], None)
        .map_err(|e| format!("demo truth validation failed: {e}"))?;
    let sim = simulate_candidate_spectra(&truth, &sim_cfg, None)
        .map_err(|e| format!("demo synthetic simulation failed: {e}"))?;
    let observed = ObservedJson {
        h1_ppm: Some(sim.h1_peaks.iter().map(|p| p.shift_ppm).collect()),
        c13_ppm: Some(sim.c13_peaks.iter().map(|p| p.shift_ppm).collect()),
        ..ObservedJson::default()
    };
    let input = ElucidateJsonInput {
        candidates,
        constraints: None,
        observed,
        formula: Some("C4H8O2".to_string()),
        solvent: sim_cfg.solvent,
        mhz: Some(DEFAULT_SPECTROMETER_MHZ),
        exact_mass_da: None,
        exact_mass_tol_da: None,
        require_neutral: true,
        beta: None,
        through_space_contacts: None,
    };
    Ok((
        input,
        "demo:synthetic-demonstration-c4h8o2-constitutional-isomers".to_string(),
    ))
}

fn format_elucidate_text(out_obj: &ElucidateCliOutput) -> String {
    let mut out = String::new();
    let s = &out_obj.session;
    let _ = writeln!(out, "FERRIC Structure Elucidation (CASE) Loop");
    if out_obj.synthetic_demo {
        let _ = writeln!(
            out,
            "  Mode:             SYNTHETIC DEMONSTRATION (built-in forward-simulated C4H8O2 peaks)"
        );
    }
    let _ = writeln!(out, "  Source:           {}", out_obj.source);
    if let Some(ref f) = out_obj.formula_constraint {
        let _ = writeln!(out, "  Formula filter:   {f}");
    }
    let _ = writeln!(
        out,
        "  Conditions:       solvent={}, field={:.1} MHz ({})",
        out_obj.solvent.as_deref().unwrap_or("unspecified"),
        out_obj.mhz,
        out_obj.field_note
    );
    let acq: Vec<&str> = s.acquired_experiments.iter().map(|e| e.as_str()).collect();
    let _ = writeln!(
        out,
        "  Acquired spectra: {}",
        if acq.is_empty() {
            "none".to_string()
        } else {
            acq.join(", ")
        }
    );
    let _ = writeln!(
        out,
        "  Entropy / top P:  H={:.3} bits, P_top={:.3}, degenerate={}",
        s.posterior_entropy_bits, s.top_candidate_posterior, s.is_degenerate
    );
    let _ = writeln!(
        out,
        "  Verdict:          {}  (none_of_these_fit={}, p_none={:.3})",
        s.verdict, s.none_of_these_fit, s.none_of_these_fit_prob
    );
    if s.none_of_these_fit {
        if let Some(ref r) = s.none_of_these_fit_reason {
            let _ = writeln!(out, "  WARNING:          {r}");
        }
    }
    let _ = writeln!(out, "  Scope note:       {}", s.probability_scope_note);
    if out_obj.critique.verdict
        == nmr_core::chem_analyt::elucidation::ElucidationVerdict::ScaffoldRestartRequired
    {
        let _ = writeln!(out, "  Critique:         {}", out_obj.critique.summary);
        if let Some(ref scaf) = out_obj.critique.banned_scaffold_signature {
            let _ = writeln!(out, "  Excluded scaffold: {scaf} (suggestion only)");
        }
    }
    if let Some(ref exp) = out_obj.expansion {
        let trunc_note = if exp.truncated {
            " [truncated=true: candidate cap reached]"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "  Isomer expansion: {} unique candidates generated ({} seed(s) rejected){trunc_note}",
            exp.generated_count, exp.rejected_seed_count
        );
    }
    for w in &out_obj.warnings {
        let _ = writeln!(out, "  Warning:          {w}");
    }
    let _ = writeln!(out, "  Summary:          {}", s.summary_note);

    // U3: surface truncation explicitly right next to the ranking table (not only in status).
    if let Some(ref gen) = out_obj.generation {
        let trunc_msg = match gen.status {
            SearchStatus::StoppedAtNodeLimit => Some(format!(
                "generation stopped at max_nodes ({} explored); results may be incomplete",
                gen.nodes_explored
            )),
            SearchStatus::StoppedAtTimeLimit => Some(format!(
                "generation stopped at max_time_ms ({:.0} ms); results may be incomplete",
                gen.elapsed_ms
            )),
            SearchStatus::StoppedAtCandidateLimit => Some(format!(
                "generation stopped at max_candidates ({} returned); additional valid isomers may exist",
                gen.generated_count
            )),
            _ => None,
        };
        if let Some(msg) = trunc_msg {
            let _ = writeln!(out, "  WARNING (cap):    {msg}");
        }
        if gen.supplied_dropped > 0 {
            let _ = writeln!(
                out,
                "  WARNING (cap):    {} user-supplied candidate(s) exceeded the {MAX_ELUCIDATE_CANDIDATES}-candidate ranking pool and were dropped",
                gen.supplied_dropped
            );
        }
        // AA1/Z1/N5: track user-supplied and generated candidates separately and always
        // emit NOTE whenever supplied candidates, set-aside generated candidates, dropped
        // supplied candidates, or filtered candidates are present.
        let ranked_len = s.ranked_candidates.len();
        let set_aside = gen
            .generated_count
            .saturating_sub(gen.generated_kept + gen.generated_matched_supplied);
        let filtered = gen.passed_to_ranking.saturating_sub(ranked_len);
        if gen.supplied_count > 0 || set_aside > 0 || filtered > 0 || gen.supplied_dropped > 0 {
            let dup_note = if gen.generated_matched_supplied > 0 {
                format!(", {} already supplied", gen.generated_matched_supplied)
            } else {
                String::new()
            };
            if gen.supplied_count > 0 {
                let mut sup_parts = vec![format!("{} kept", gen.supplied_kept)];
                if gen.supplied_dups > 0 {
                    sup_parts.push(format!("{} dup", gen.supplied_dups));
                }
                if gen.supplied_dropped > 0 {
                    sup_parts.push(format!("{} dropped", gen.supplied_dropped));
                }
                let _ = writeln!(
                    out,
                    "  NOTE:             {} generated ({} kept, {set_aside} set aside{dup_note}) + {} supplied ({}) = {} scored, {ranked_len} ranked ({filtered} filtered).",
                    gen.generated_count,
                    gen.generated_kept,
                    gen.supplied_count,
                    sup_parts.join(", "),
                    gen.passed_to_ranking
                );
            } else {
                let _ = writeln!(
                    out,
                    "  NOTE:             {} generated ({} kept, {set_aside} set aside{dup_note}), {ranked_len} ranked ({filtered} filtered).",
                    gen.generated_count, gen.generated_kept
                );
            }
        }
    }
    if s.acquired_experiments.is_empty() {
        let _ = writeln!(
            out,
            "  NOTE:             no observed NMR spectra supplied; ranking is uninformative without spectral evidence"
        );
    }

    let _ = writeln!(out, "\nRanked candidates ({}):", s.ranked_candidates.len());
    for c in &s.ranked_candidates {
        let h1_mae = c
            .h1_mae_ppm
            .map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
        let c13_mae = c
            .c13_mae_ppm
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let move_tag = out_obj
            .expansion
            .as_ref()
            .and_then(|e| e.provenance.get(&c.canonical_smiles))
            .map(|p| format!("  [{} step={}]", p.move_kind, p.step))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  #{} {} ({}, RDBE={:.1})  P={:.4}  cost={:.3}  1H_MAE={}  13C_MAE={}  matched={} miss={} spur={}{move_tag}",
            c.rank,
            c.canonical_smiles,
            c.formula,
            c.rdbe,
            c.posterior_prob,
            c.total_cost,
            h1_mae,
            c13_mae,
            c.matched_peaks,
            c.missing_peaks,
            c.spurious_peaks
        );
        if !c.evidence_breakdown.is_empty() {
            for ev in &c.evidence_breakdown {
                let note_suffix = ev
                    .note
                    .as_deref()
                    .map_or_else(String::new, |n| format!("  ({n})"));
                let _ = writeln!(
                    out,
                    "      evidence {:<16} raw={:.3}  w={:.2}  wcost={:.3}  dLL={:+.3}  n={}{}",
                    ev.evidence_type,
                    ev.raw_cost,
                    ev.weight,
                    ev.weighted_cost,
                    ev.log_likelihood_delta,
                    ev.evaluated_count,
                    note_suffix
                );
            }
        }
    }

    if !s.rejected_candidates.is_empty() {
        let _ = writeln!(
            out,
            "\nRejected candidates ({}):",
            s.rejected_candidates.len()
        );
        for r in &s.rejected_candidates {
            let _ = writeln!(out, "  [{}] {}: {}", r.error_code, r.smiles, r.reason);
        }
    }

    let _ = writeln!(out, "\nNext 2D experiment suggestions (Shannon MI):");
    for sg in &s.suggestions {
        let status = if sg.already_acquired {
            "acquired"
        } else {
            "unacquired"
        };
        let _ = writeln!(
            out,
            "  {:<5} {:>6.3} bits  [{}]  {}",
            sg.experiment.as_str(),
            sg.information_gain_bits,
            status,
            sg.rationale
        );
    }

    out
}

fn collect_unknown_elucidate_fields(raw: &serde_json::Value) -> Vec<String> {
    let mut warnings = Vec::new();
    let Some(root) = raw.as_object() else {
        return warnings;
    };
    for k in root.keys() {
        if !matches!(
            k.as_str(),
            "candidates"
                | "constraints"
                | "observed"
                | "formula"
                | "solvent"
                | "mhz"
                | "exact_mass_da"
                | "exact_mass_tol_da"
                | "require_neutral"
                | "beta"
                | "through_space_contacts"
        ) {
            warnings.push(format!("unknown top-level field '{k}' ignored"));
        }
    }
    if let Some(obs) = root.get("observed").and_then(serde_json::Value::as_object) {
        for k in obs.keys() {
            if !matches!(
                k.as_str(),
                "h1_ppm"
                    | "c13_ppm"
                    | "h1_peaks"
                    | "c13_peaks"
                    | "hsqc"
                    | "hmbc"
                    | "cosy"
                    | "noesy"
                    | "roesy"
            ) {
                warnings.push(format!("unknown field 'observed.{k}' ignored"));
            }
        }
        for spec in ["hsqc", "hmbc", "cosy", "noesy", "roesy"] {
            if let Some(arr) = obs.get(spec).and_then(serde_json::Value::as_array) {
                for (idx, item) in arr.iter().enumerate() {
                    if let Some(pk) = item.as_object() {
                        for k in pk.keys() {
                            if !matches!(k.as_str(), "f2_ppm" | "f1_ppm" | "carbon_type") {
                                warnings.push(format!(
                                    "unknown field 'observed.{spec}[{idx}].{k}' ignored"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    warnings
}

pub fn run_elucidate_cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", elucidate_usage());
        return Ok(());
    }

    let mut input_path: Option<PathBuf> = None;
    let mut demo = false;
    let mut formula_override: Option<String> = None;
    let mut solvent_override: Option<String> = None;
    let mut mhz_override: Option<f64> = None;
    let mut json_mode = false;
    let mut out_path: Option<PathBuf> = None;
    let mut expand_isomers = false;
    let mut max_expanded: usize = 64;
    let mut max_steps: usize = 1;
    let mut no_ring_shifts = false;
    let mut no_linker_reversals = false;
    let mut no_fg_swaps = false;
    let mut do_generate = false;
    let mut gen_cfg = StructureGenConfig {
        max_candidates: DEFAULT_INTERACTIVE_MAX_CANDIDATES,
        max_nodes: Some(DEFAULT_INTERACTIVE_MAX_NODES),
        ..Default::default()
    };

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
            "--demo" => demo = true,
            "--input" => input_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--formula" => formula_override = Some(next_val(&mut i, flag)?.trim().to_string()),
            "--solvent" => solvent_override = Some(next_val(&mut i, flag)?.trim().to_string()),
            "--mhz" => {
                let raw = next_val(&mut i, flag)?;
                let val: f64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --mhz {raw:?}: {e}"))?;
                if !val.is_finite() || val <= 0.0 || val > 2_000.0 {
                    return Err(format!(
                        "invalid --mhz {val}: must be a finite number in (0, 2000]"
                    ));
                }
                mhz_override = Some(val);
            }
            "--expand-isomers" => expand_isomers = true,
            "--max-expanded" => {
                let raw = next_val(&mut i, flag)?;
                let val: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --max-expanded {raw:?}: {e}"))?;
                if val == 0 || val > MAX_ELUCIDATE_CANDIDATES {
                    return Err(format!(
                        "invalid --max-expanded {val}: must be in 1..={MAX_ELUCIDATE_CANDIDATES}"
                    ));
                }
                max_expanded = val;
            }
            "--max-steps" => {
                let raw = next_val(&mut i, flag)?;
                let val: usize = raw
                    .parse()
                    .map_err(|e| format!("invalid --max-steps {raw:?}: {e}"))?;
                if !(1..=2).contains(&val) {
                    return Err(format!("invalid --max-steps {val}: must be in 1..=2"));
                }
                max_steps = val;
            }
            "--no-ring-shifts" => no_ring_shifts = true,
            "--no-linker-reversals" => no_linker_reversals = true,
            "--no-fg-swaps" => no_fg_swaps = true,
            "--generate" => do_generate = true,
            "--gen-max-candidates" => {
                let raw = next_val(&mut i, flag)?;
                let parsed = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --gen-max-candidates {raw:?}: {e}"))?;
                if parsed == 0 || parsed > 5_000 {
                    return Err(format!(
                        "invalid --gen-max-candidates {parsed}: must be in 1..=5000"
                    ));
                }
                gen_cfg.max_candidates = parsed;
            }
            "--gen-max-nodes" => {
                let raw = next_val(&mut i, flag)?;
                gen_cfg.max_nodes = Some(
                    raw.parse::<u64>()
                        .map_err(|e| format!("invalid --gen-max-nodes {raw:?}: {e}"))?,
                );
            }
            "--gen-max-time-ms" => {
                let raw = next_val(&mut i, flag)?;
                gen_cfg.max_time_ms = Some(
                    raw.parse::<u64>()
                        .map_err(|e| format!("invalid --gen-max-time-ms {raw:?}: {e}"))?,
                );
            }
            "--gen-seed" => {
                let raw = next_val(&mut i, flag)?;
                gen_cfg.seed = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --gen-seed {raw:?}: {e}"))?;
            }
            "--exclude-strained-cages" => gen_cfg.exclude_strained_cages = true,
            "--json" => json_mode = true,
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric elucidate`\n\n{}",
                    elucidate_usage()
                ));
            }
        }
        i += 1;
    }

    if demo && input_path.is_some() {
        return Err("pass only one of --demo or --input, not both".to_string());
    }

    let (mut payload, source, synthetic_demo, warnings) = if demo {
        let (p, src) = demo_synthetic_input(solvent_override.as_deref())?;
        (p, src, true, Vec::new())
    } else if let Some(ref ip) = input_path {
        let raw = read_bounded_utf8(ip, MAX_ELUCIDATE_INPUT_BYTES, "elucidate JSON input")?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid elucidate JSON input '{}': {e}", ip.display()))?;
        let warnings = collect_unknown_elucidate_fields(&val);
        let parsed: ElucidateJsonInput = serde_json::from_value(val)
            .map_err(|e| format!("invalid elucidate JSON input '{}': {e}", ip.display()))?;
        let label = ip
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("input.json")
            .to_string();
        (parsed, label, false, warnings)
    } else if do_generate && formula_override.is_some() {
        (
            ElucidateJsonInput {
                candidates: Vec::new(),
                constraints: None,
                observed: ObservedJson::default(),
                formula: formula_override.clone(),
                solvent: solvent_override.clone(),
                mhz: mhz_override,
                exact_mass_da: None,
                exact_mass_tol_da: None,
                require_neutral: true,
                beta: None,
                through_space_contacts: None,
            },
            "de-novo-generate".to_string(),
            false,
            Vec::new(),
        )
    } else {
        return Err(format!(
            "missing input: supply --input <case.json> or --demo\n\n{}",
            elucidate_usage()
        ));
    };

    let formula_constraint = formula_override.or(payload.formula);
    let mhz = mhz_override
        .or(payload.mhz)
        .unwrap_or(DEFAULT_SPECTROMETER_MHZ);
    if !mhz.is_finite() || mhz <= 0.0 || mhz > 2_000.0 {
        return Err(format!(
            "invalid mhz value {mhz}: must be a finite number in (0, 2000]"
        ));
    }

    let solvent = solvent_override
        .or(payload.solvent)
        .or_else(|| Some("CDCl3".to_string()));
    let validation_spec = if formula_constraint.is_some()
        || payload.exact_mass_da.is_some()
        || payload.exact_mass_tol_da.is_some()
        || payload.require_neutral
    {
        Some(CandidateValidationSpec {
            expected_formula: formula_constraint.clone(),
            expected_exact_mass_da: payload.exact_mass_da,
            exact_mass_tol_da: payload.exact_mass_tol_da,
            require_neutral: payload.require_neutral,
        })
    } else {
        None
    };

    let sim_cfg = ForwardSimulationConfig {
        solvent: solvent.clone(),
        ..ForwardSimulationConfig::default()
    };
    let mut score_cfg = ScoringConfig::default();
    if let Some(beta) = payload.beta {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(format!("invalid beta {beta}: must be finite and > 0"));
        }
        score_cfg.beta = beta;
    }
    let sugg_cfg = SuggestionConfig::default();
    payload.observed.validate_peak_counts()?;
    let observed = payload.observed.into_observed_spectra();

    let mut generation: Option<ElucidateGenerationSummary> = None;
    if do_generate {
        let f_str = formula_constraint.as_deref().ok_or_else(|| {
            "--generate requires --formula <FORMULA> or JSON \"formula\"".to_string()
        })?;
        let formula = parse_molecular_formula(f_str).map_err(|e| e.to_string())?;
        let constraints = payload.constraints.clone().unwrap_or_default();
        let (gen_res, used_guided) = generate_structures_auto(
            &formula,
            &constraints,
            &gen_cfg,
            &GuidedSearchConfig::default(),
        )
        .map_err(|e| format!("de novo generation failed: {e}"))?;
        let generated_count = gen_res.structures.len();
        let mut gen_warnings = gen_res.warnings;
        // AA1/N5: prioritize user-supplied candidates FIRST into the 512-candidate ranking
        // pool (deduplicating by canonical SMILES when valid), then fill remaining slots
        // from NMR-evidence-selected generated candidates (skipping duplicates of supplied).
        let dedup_key = |raw: &str| -> String {
            validate_candidate_smiles(raw, None)
                .map(|v| v.canonical_smiles)
                .unwrap_or_else(|_| raw.trim().to_string())
        };
        let supplied_count = payload.candidates.len();
        let mut merged: Vec<String> = Vec::with_capacity(MAX_ELUCIDATE_CANDIDATES);
        let mut seen_keys: BTreeSet<String> = BTreeSet::new();
        let mut supplied_kept = 0usize;
        let mut supplied_dups = 0usize;
        let mut supplied_dropped = 0usize;
        for c in payload.candidates {
            let key = dedup_key(&c);
            if !seen_keys.insert(key) {
                supplied_dups += 1;
                continue;
            }
            if merged.len() >= MAX_ELUCIDATE_CANDIDATES {
                supplied_dropped += 1;
                continue;
            }
            merged.push(c);
            supplied_kept += 1;
        }
        if supplied_dropped > 0 {
            gen_warnings.push(format!(
                "{supplied_dropped} user-supplied candidate(s) exceeded the {MAX_ELUCIDATE_CANDIDATES}-candidate ranking pool and were dropped"
            ));
        }

        // U1: score ALL generated candidates by actual Phase 38 NMR evidence before
        // filling remaining slots so raising `--gen-max-candidates` (e.g. 500 -> 5000)
        // never drops a better-fitting candidate behind an earlier canonical-key label.
        let rank_cap = MAX_ELUCIDATE_CANDIDATES.min(DEFAULT_INTERACTIVE_MAX_CANDIDATES);
        let selected_gen = select_top_candidates_by_nmr(
            &gen_res.structures,
            rank_cap,
            &observed,
            validation_spec.as_ref(),
            &sim_cfg,
            &score_cfg,
        );
        let mut generated_kept = 0usize;
        let mut generated_matched_supplied = 0usize;
        for g in selected_gen {
            let key = dedup_key(&g);
            if seen_keys.contains(&key) {
                generated_matched_supplied += 1;
                continue;
            }
            if merged.len() >= MAX_ELUCIDATE_CANDIDATES {
                break;
            }
            seen_keys.insert(key);
            merged.push(g);
            generated_kept += 1;
        }
        let passed_to_ranking = merged.len();
        payload.candidates = merged;
        generation = Some(ElucidateGenerationSummary {
            formula: gen_res.formula,
            status: gen_res.status,
            used_guided_search: used_guided,
            generated_count,
            supplied_count,
            supplied_dropped,
            passed_to_ranking,
            generated_kept,
            generated_matched_supplied,
            supplied_kept,
            supplied_dups,
            violations_are_upper_bounds: gen_res.violations_are_upper_bounds,
            nodes_explored: gen_res.nodes_explored,
            elapsed_ms: gen_res.elapsed_ms,
            warnings: gen_warnings,
        });
    }

    if payload.candidates.is_empty() || payload.candidates.len() > MAX_ELUCIDATE_CANDIDATES {
        return Err(format!(
            "candidates count ({}) must be in 1..={MAX_ELUCIDATE_CANDIDATES}",
            payload.candidates.len()
        ));
    }

    let (session, expansion) = if expand_isomers {
        let exp_cfg = IsomerExpansionConfig {
            max_candidates: max_expanded,
            max_depth: max_steps,
            enable_ring_position_shift: !no_ring_shifts,
            enable_cross_ring_swap: true,
            enable_linker_reversal: !no_linker_reversals,
            enable_functional_group_swap: !no_fg_swaps,
            require_neutral: payload.require_neutral,
        };
        let (exp_res, sess) = expand_and_rank_regioisomers(
            &payload.candidates,
            &observed,
            validation_spec.as_ref(),
            &exp_cfg,
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            payload.through_space_contacts.as_ref(),
        )
        .map_err(|e| format!("elucidation expansion failed: {e}"))?;
        let mut provenance = BTreeMap::new();
        for c in &exp_res.candidates {
            provenance.insert(
                c.canonical_smiles.clone(),
                ExpansionProvenanceEntry {
                    move_kind: c.move_kind.as_str().to_string(),
                    parent_smiles: c.parent_smiles.clone(),
                    step: c.depth,
                },
            );
        }
        (
            sess,
            Some(ElucidateExpansionSummary {
                generated_count: exp_res.candidates.len(),
                rejected_seed_count: exp_res.rejected_seed_count,
                truncated: exp_res.truncated,
                provenance,
            }),
        )
    } else {
        let sess = run_elucidation_loop(
            &payload.candidates,
            &observed,
            validation_spec.as_ref(),
            &sim_cfg,
            &score_cfg,
            &sugg_cfg,
            payload.through_space_contacts.as_ref(),
        )
        .map_err(|e| format!("elucidation failed: {e}"))?;
        (sess, None)
    };
    let critique = diagnose_elucidation_residuals(&session);

    let output = ElucidateCliOutput {
        source,
        synthetic_demo,
        formula_constraint,
        solvent,
        mhz,
        field_note: "forward shift simulation in ppm is field-independent",
        warnings,
        critique,
        generation,
        expansion,
        session,
    };

    let emit_json = json_mode
        || out_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let rendered = if emit_json {
        serde_json::to_string_pretty(&output)
            .map_err(|e| format!("failed to serialize elucidation output JSON: {e}"))?
    } else {
        format_elucidate_text(&output)
    };

    if let Some(ref op) = out_path {
        write_text_file(op, &rendered)?;
        eprintln!(
            "Elucidation complete ({} ranked, {} rejected) -> {}",
            output.session.ranked_candidates.len(),
            output.session.rejected_candidates.len(),
            op.display()
        );
    } else if emit_json {
        println!("{rendered}");
    } else {
        print!("{rendered}");
    }

    if output.session.ranked_candidates.is_empty() {
        return Err(
            "no valid candidates remained after validation (see rejected_candidates)".to_string(),
        );
    }

    Ok(())
}
