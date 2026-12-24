//! CLI subcommand `ferric plan` (`T34.5`, `docs/specs/28-protein-cs-ensemble-and-planner.md`):
//! unknown-protein NMR assignment starting-point predictor and Day-1 experiment planner.
//!
//! # Clean-Room Provenance
//! Original clean-room CLI wrapper over `nmr_core::starting_point_planner` grounded in
//! peer-reviewed biomolecular NMR literature:
//! - Wishart, D. S., Bigam, C. G., Holm, A., Hodges, R. S. & Sykes, B. D. (*J. Biomol. NMR* 1995,
//!   5, 67–81) baseline random-coil chemical shifts.
//! - Nielsen, J. T. & Mulder, F. A. A. (*J. Biomol. NMR* 2018, 70, 141–165) (`POTENCI`) and
//!   Kjaergaard, M., Brander, S. & Poulsen, F. M. (*J. Biomol. NMR* 2011, 49, 139–149).
//! - Platzer, G., Okon, M. & McIntosh, L. P. (*J. Biomol. NMR* 2014, 60, 109–129).
//! - Uversky, V. N., Gillespie, J. R. & Fink, A. L. (*Proteins* 2000, 41, 415–427) and
//!   Kyte, J. & Doolittle, R. F. (*J. Mol. Biol.* 1982, 157, 105–132).
//! - Bermel, W. et al. (*J. Am. Chem. Soc.* 2006, 128, 3918–3919) (`13C`-detected `CON` IDP strategy).
//! - Tugarinov, V., Hwang, P. M., Ollerenshaw, J. E. & Kay, L. E. (*J. Am. Chem. Soc.* 2003,
//!   125, 10420–10428) (`ILVMAT` methyl-TROSY strategy).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use nmr_core::priors::three_to_one;
use nmr_core::starting_point_planner::{
    build_starting_point_plan, export_plan_ferric_json, PlannerInput, PlannerLabeling,
    StartingPointPlan,
};
use nmr_core::struct_shifts::StructureModel;

/// Maximum FASTA file size accepted by `ferric plan` (`4 MiB`).
const MAX_FASTA_BYTES: u64 = 4 * 1024 * 1024;

pub fn plan_usage() -> &'static str {
    "ferric plan -- Unknown-protein NMR assignment starting-point predictor & Day-1 planner\n\
     Usage:\n\
       ferric plan (--fasta <seq.fasta> | --sequence <SEQ> | --structure <model.cif|pdb>) \\\n\
                   [--structure <model.cif|pdb>] [--ph 6.5] [--temp-k 298.15] \\\n\
                   [--ionic-strength 0.15] [--field-mhz 600] \\\n\
                   [--labeling uniform|perdeuterated|methyl-ilvmat|c13-idp] \\\n\
                   [--json] [--out-ferric <plan.ferric>] [-o <out.txt|out.json>]\n\n\
     Options:\n\
       --fasta <path>                  Input single-chain FASTA file (<= 4 MiB)\n\
       --sequence <SEQ>                Inline single-letter amino-acid sequence\n\
       --structure <path>              Optional 3D structure (.pdb/.cif) for pLDDT & MW/sequence\n\
       --ph <f64>                      Sample pH in [0.0, 14.0] [default: 6.5]\n\
       --temp-k <f64>                  Sample temperature in Kelvin (> 0) [default: 298.15]\n\
       --ionic-strength <f64>          Ionic strength in Molar (>= 0) [default: 0.15]\n\
       --field-mhz <f64>               1H Larmor frequency in MHz (> 0) [default: 600.0]\n\
       --labeling <scheme>             uniform | perdeuterated | methyl-ilvmat | c13-idp\n\
                                       [default: uniform]\n\
       --json                          Emit full StartingPointPlan as pretty JSON\n\
       --out-ferric <path>             Write portable .ferric JSON plan wrapper\n\
       -o | --out <path>               Write output summary (or JSON) to file\n\
       -h | --help                     Show this help message"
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

fn parse_fasta_single(raw: &str, fallback_name: &str) -> Result<(String, String), String> {
    let mut name: Option<String> = None;
    let mut seq = String::new();
    let mut header_count = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('>') {
            header_count += 1;
            if header_count > 1 {
                return Err(
                    "multi-entry FASTA is not supported by `ferric plan`; supply a single sequence"
                        .to_string(),
                );
            }
            let token = hdr.split_whitespace().next().unwrap_or("").trim();
            if !token.is_empty() {
                name = Some(token.to_string());
            }
        } else {
            seq.push_str(trimmed);
        }
    }

    if seq.is_empty() {
        return Err("FASTA input contains no amino-acid sequence".to_string());
    }
    Ok((name.unwrap_or_else(|| fallback_name.to_string()), seq))
}

fn parse_labeling(raw: &str) -> Result<PlannerLabeling, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "uniform" | "uniform15n13c" | "15n13c" | "15n-13c" | "nc" => {
            Ok(PlannerLabeling::Uniform15N13C)
        }
        "perdeuterated" | "perdeuterated2h15n13c" | "2h15n13c" | "2h-15n-13c" | "dnc" => {
            Ok(PlannerLabeling::Perdeuterated2H15N13C)
        }
        "methyl-ilvmat" | "methyl_ilvmat" | "methylilvmat13c" | "ilvmat" | "methyl" => {
            Ok(PlannerLabeling::MethylIlvmat13C)
        }
        "c13-idp" | "c13_idp" | "c13detectedidp" | "c13" | "idp-13c" | "con" => {
            Ok(PlannerLabeling::C13DetectedIdp)
        }
        other => Err(format!(
            "unknown --labeling {other:?}; expected uniform, perdeuterated, methyl-ilvmat, or c13-idp"
        )),
    }
}

fn format_plan_text(plan: &StartingPointPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "FERRIC Starting-Point Assignment Plan");
    let _ = writeln!(out, "  Protein:          {}", plan.protein_name);
    let _ = writeln!(out, "  Residues:         {}", plan.residue_count);
    let _ = writeln!(out, "  Estimated MW:     {:.2} kDa", plan.estimated_mw_kda);
    let _ = writeln!(out, "  Regime:           {:?}", plan.regime);
    let _ = writeln!(
        out,
        "  Composition:      Pro {:.1}%, Gly {:.1}%",
        100.0 * plan.proline_fraction,
        100.0 * plan.glycine_fraction
    );
    let _ = writeln!(out, "  Crowding index:   {:.3}", plan.crowding_index);
    let _ = writeln!(
        out,
        "  Virtual peaks:    HSQC={}, CON={}, Methyl={}",
        plan.virtual_hsqc.len(),
        plan.virtual_con.len(),
        plan.virtual_methyl.len()
    );
    let anchor_display: Vec<String> = plan
        .anchor_seed_indices
        .iter()
        .map(|i| (i + 1).to_string())
        .collect();
    let _ = writeln!(
        out,
        "  Anchor seeds (1-based): [{}]",
        anchor_display.join(", ")
    );

    let _ = writeln!(out, "\nRecommended Experiments:");
    for exp in &plan.recommended_experiments {
        let _ = writeln!(out, "  {}. {} — {}", exp.priority, exp.name, exp.rationale);
    }

    if !plan.diagnostics.is_empty() {
        let _ = writeln!(out, "\nDiagnostics:");
        for note in &plan.diagnostics {
            let _ = writeln!(out, "  - {note}");
        }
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

pub fn run_plan_cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", plan_usage());
        return Ok(());
    }

    let mut fasta_path: Option<PathBuf> = None;
    let mut inline_sequence: Option<String> = None;
    let mut structure_path: Option<PathBuf> = None;
    let mut ph: f64 = 6.5;
    let mut temperature_k: f64 = 298.15;
    let mut ionic_strength_m: f64 = 0.15;
    let mut field_mhz: f64 = 600.0;
    let mut labeling = PlannerLabeling::Uniform15N13C;
    let mut json_mode = false;
    let mut out_ferric: Option<PathBuf> = None;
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
            "--fasta" => fasta_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--sequence" => inline_sequence = Some(next_val(&mut i, flag)?.to_string()),
            "--structure" => structure_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--ph" => {
                let v = next_val(&mut i, flag)?;
                ph = v.parse().map_err(|e| format!("invalid --ph {v:?}: {e}"))?;
            }
            "--temp-k" => {
                let v = next_val(&mut i, flag)?;
                temperature_k = v
                    .parse()
                    .map_err(|e| format!("invalid --temp-k {v:?}: {e}"))?;
            }
            "--ionic-strength" => {
                let v = next_val(&mut i, flag)?;
                ionic_strength_m = v
                    .parse()
                    .map_err(|e| format!("invalid --ionic-strength {v:?}: {e}"))?;
            }
            "--field-mhz" => {
                let v = next_val(&mut i, flag)?;
                field_mhz = v
                    .parse()
                    .map_err(|e| format!("invalid --field-mhz {v:?}: {e}"))?;
            }
            "--labeling" => {
                let v = next_val(&mut i, flag)?;
                labeling = parse_labeling(v)?;
            }
            "--json" => json_mode = true,
            "--out-ferric" => out_ferric = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric plan`\n\n{}",
                    plan_usage()
                ));
            }
        }
        i += 1;
    }

    if fasta_path.is_some() && inline_sequence.is_some() {
        return Err("pass only one of --fasta or --sequence, not both".to_string());
    }

    let model = match structure_path.as_deref() {
        Some(p) => Some(StructureModel::parse_file(p, false)?),
        None => None,
    };

    let (protein_name, sequence) = if let Some(fp) = fasta_path.as_deref() {
        let fallback = fp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("query_protein");
        let raw = read_bounded_utf8(fp, MAX_FASTA_BYTES, "FASTA file")?;
        parse_fasta_single(&raw, fallback)?
    } else if let Some(seq) = inline_sequence {
        ("query_protein".to_string(), seq)
    } else if let Some(ref m) = model {
        let derived_name = structure_path
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("structure_query")
            .to_string();
        let mut derived_seq = String::with_capacity(m.residues.len());
        for r in &m.residues {
            let aa = three_to_one(&r.res_name);
            if aa == 'X' {
                return Err(format!(
                    "unsupported residue '{}' in structure '{}'",
                    r.res_name,
                    structure_path.as_deref().unwrap_or(Path::new("")).display()
                ));
            }
            derived_seq.push(aa);
        }
        if derived_seq.is_empty() {
            return Err("structure contains no amino-acid residues".to_string());
        }
        (derived_name, derived_seq)
    } else {
        return Err(format!(
            "missing input: supply --fasta <seq.fasta>, --sequence <SEQ>, or --structure <model.cif|pdb>\n\n{}",
            plan_usage()
        ));
    };

    let plddt = if let Some(ref m) = model {
        let all_have_plddt = !m.residues.is_empty() && m.residues.iter().all(|r| r.plddt.is_some());
        if all_have_plddt {
            let vals: Vec<f64> = m.residues.iter().filter_map(|r| r.plddt).collect();
            let clean_len = sequence
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .count();
            if vals.len() != clean_len {
                return Err(format!(
                    "structure pLDDT length ({}) does not match sequence length ({clean_len})",
                    vals.len()
                ));
            }
            Some(vals)
        } else {
            eprintln!(
                "Note: structure model lacks per-residue pLDDT on all residues; continuing with sequence-only Uversky diagnostics."
            );
            None
        }
    } else {
        None
    };

    let input = PlannerInput {
        protein_name,
        sequence,
        ph,
        temperature_k,
        ionic_strength_m,
        field_mhz,
        labeling,
        molecular_weight_kda: None,
        plddt,
    };

    let plan = build_starting_point_plan(&input)?;

    if let Some(ref ferric_path) = out_ferric {
        let ferric_json = export_plan_ferric_json(&plan)?;
        write_text_file(ferric_path, &ferric_json)?;
        eprintln!(
            "Wrote portable starting-point plan -> {}",
            ferric_path.display()
        );
    }

    let emit_json = json_mode
        || out_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let rendered = if emit_json {
        serde_json::to_string_pretty(&plan)
            .map_err(|e| format!("failed to serialize StartingPointPlan JSON: {e}"))?
    } else {
        format_plan_text(&plan)
    };

    if let Some(ref op) = out_path {
        write_text_file(op, &rendered)?;
        eprintln!(
            "Planned {:?} starting point ({} aa, ~{:.1} kDa) -> {}",
            plan.regime,
            plan.residue_count,
            plan.estimated_mw_kda,
            op.display()
        );
    } else if emit_json {
        println!("{rendered}");
    } else {
        print!("{rendered}");
    }

    Ok(())
}
