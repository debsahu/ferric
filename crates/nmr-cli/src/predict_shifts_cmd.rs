//! CLI subcommand `ferric predict-shifts` (`T21.2`, `docs/specs/21-alphafold-integrative-nmr.md` section 2.1(7)):
//! clean-room 3D protein structure (`.pdb` / `.cif`) to backbone (`H^N`, `15N`, `13CA`, `13CB`,
//! `13C'`, `1HA`) and `ILVMAT` sidechain methyl (`1H^m`, `13C^m`) chemical-shift forward predictor.
//!
//! # Literature & Clean-Room Provenance
//! - Shen, Y. & Bax, A. (*J. Biomol. NMR* **2010**, 48, 13-22).
//! - Haigh, C. W. & Mallion, R. B. (*Mol. Phys.* **1972**, 24, 955-970) & Case, D. A. (*J. Biomol. NMR* **1995**, 6, 341-346).
//! - Empirical inverse-cube H-bond shift term inspired by Wagner, G., Pardi, A. & Bax, A. (*J. Am. Chem. Soc.* **1983**, 105, 5948-5949).
//! - McConnell, H. M. (*J. Chem. Phys.* **1957**, 27, 226-229); Buckingham, A. D. (*Can. J. Chem.* **1960**, 38, 300-307);
//!   MacKerell, A. D. Jr. et al. (*J. Phys. Chem. B* **1998**, 102, 3586-3616, CHARMM22 partial charges);
//!   Sitkoff, D. & Case, D. A. (*Prog. Nucl. Magn. Reson. Spectrosc.* **1998**, 32, 165-190).
//! - Sahakyan, A. B., Vranken, W. F., Cavalli, A. & Vendruscolo, M. (*Angew. Chem. Int. Ed.* **2011**, 50, 9620-9623).
//! - Nielsen, J. T. & Mulder, F. A. A. (*J. Biomol. NMR* **2018**, 70, 141-165) (`POTENCI` coil shifts).
//! - Darrows, M. Y. et al. (*J. Chem. Theory Comput.* **2025**, 21, 4266-4275) (`LEGOLAS` lazy-loaded neural shifts).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use nmr_core::lazy_model_loader::{validate_bundle_filename, LazyModelKind, LazyModelRegistry};
use nmr_core::legolas_shifts::{
    legolas_lazy_bundle_spec, load_legolas_bundle_lazy_from_cache_dir, AtomShiftPrediction,
};
use nmr_core::potenci::PotenciConditions;
use nmr_core::struct_shifts::{
    blend_3d_and_potenci_shifts, predict_structure_shifts_with_firewall, HybridResidueShifts,
    StructShiftConfig, StructShiftPredictionReport, StructureModel,
};
use nmr_core::torsion_db::HomologFirewallQuery;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Star,
    Nef,
    Tsv,
    Json,
}

impl OutputFormat {
    fn from_token(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "str" | "star" | "nmrstar" | "nmr-star" => Ok(Self::Star),
            "nef" => Ok(Self::Nef),
            "tsv" | "tab" => Ok(Self::Tsv),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "unsupported output format {other:?}; expected str, nef, tsv, or json"
            )),
        }
    }

    fn from_path(path: &Path) -> Result<Self, String> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "str" | "star" => Ok(Self::Star),
            "nef" => Ok(Self::Nef),
            "tsv" | "txt" => Ok(Self::Tsv),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "unsupported output extension '.{other}' on '{}'; expected .str, .nef, .tsv, or .json",
                path.display()
            )),
        }
    }
}

pub fn predict_shifts_usage() -> &'static str {
    "ferric predict-shifts -- Clean-room 3D coordinate (.cif/.pdb) to NMR chemical-shift forward predictor\n\
     Usage:\n\
       ferric predict-shifts --structure <model.cif|model.pdb> [--ph 6.5] [--temp-k 298.15] \\\n\
                             [--ionic-strength 0.15] [--potenci-hybrid] \\\n\
                             [--legolas-weights <bundle> --legolas-sha256 <hex64>] \\\n\
                             [--methyl-ilvmat] [--exclude-pdb <ids>] [--exclude-bmrb <ids>] \\\n\
                             [--exclude-topology <id>] [-o <out.str|out.nef|out.tsv|out.json>]\n\n\
     Options:\n\
       --structure | --pdb | --cif <path>  Input 3D protein model (.cif/.mmcif or .pdb)\n\
       --ph <f64>                          Sample pH for Henderson-Hasselbalch coil titration [default: 6.5]\n\
       --temp-k <f64>                      Sample temperature in Kelvin [default: 298.15]\n\
       --ionic-strength <f64>              Ionic strength in Molar (>= 0) for POTENCI coil shifts [default: 0.15]\n\
       --potenci-hybrid                    Blend 3D physics shifts with POTENCI coil shifts via smoothstep(pLDDT)\n\
       --legolas-weights <path>            Optional trained LEGOLAS-V1 bundle (fails closed if untrained/invalid)\n\
       --legolas-sha256 <hex64>            Expected lowercase SHA-256 hex digest for --legolas-weights\n\
       --methyl-ilvmat                     Also predict ILVMAT sidechain methyl (13C, 1H) shifts\n\
       --exclude-pdb <ids>                 Comma-separated PDB IDs excluded by Layer 1 HomologFirewall\n\
       --exclude-bmrb <ids>                Comma-separated BMRB IDs excluded by Layer 1 HomologFirewall\n\
       --exclude-uniprot <id>              UniProt accession excluded by Layer 1 HomologFirewall\n\
       --exclude-family <id>               CATH/superfamily ID excluded by Layer 1 HomologFirewall\n\
       --exclude-topology <id>             CATH C.A.T / ECOD fold group excluded by Layer 2 HomologFirewall\n\
       --max-seq-identity <f64>            Layer 3 sequence-identity cutoff in (0, 1] [default: 0.25]\n\
       --treat-as-model | --force-bfactor-plddt  Explicitly treat B-factor / B_iso_or_equiv as pLDDT\n\
       --plddt <f64>                       Override uniform per-residue pLDDT in [0, 100]\n\
       --no-ring-current                   Disable Haigh-Mallion aromatic ring-current term (ablation)\n\
       --format <str|nef|tsv|json>         Explicit output format (auto-detected from -o extension)\n\
       -o | --out <path>                   Output shift path (.str, .nef, .tsv, or .json; stdout if omitted)"
}

fn push_csv_items(dst: &mut Vec<String>, raw: &str) {
    for part in raw.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            dst.push(trimmed.to_string());
        }
    }
}

fn validate_sha256_hex(raw: &str, flag: &str) -> Result<String, String> {
    let hex = raw.trim().to_ascii_lowercase();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid {flag} value: expected 64 hexadecimal SHA-256 characters"
        ));
    }
    Ok(hex)
}

fn load_verified_legolas_predictions(
    weights_path: &Path,
    sha256_hex: &str,
    model: &StructureModel,
) -> Result<Vec<AtomShiftPrediction>, String> {
    let filename = weights_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid --legolas-weights filename".to_string())?;
    validate_bundle_filename(filename)
        .map_err(|e| format!("invalid --legolas-weights filename: {e}"))?;
    let cache_dir = match weights_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let model_id = "legolas-backbone-cli";
    let mut registry = LazyModelRegistry::new();
    registry.register(legolas_lazy_bundle_spec(
        model_id,
        LazyModelKind::LegolasBackbone,
        filename,
        sha256_hex,
        "MIT",
        "local-user-bundle",
    ));
    let legolas = load_legolas_bundle_lazy_from_cache_dir(&mut registry, model_id, cache_dir, true)
        .map_err(|e| format!("LEGOLAS lazy loader refused bundle: {e}"))?;
    legolas
        .predict_structure_model(model)
        .map_err(|e| format!("LEGOLAS prediction refused: {e}"))
}

fn render_hybrid_tsv(rows: &[HybridResidueShifts]) -> String {
    let fmt_opt = |v: Option<f64>| match v {
        Some(x) => format!("{x:.4}"),
        None => ".".to_string(),
    };
    let mut out =
        String::from("chain\tseq_id\tres_name\tplddt\tweight_3d\tsource\tH\tN\tCA\tCB\tC\tHA\n");
    for r in rows {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{:.2}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.chain_id,
            r.seq_id,
            r.res_name,
            r.plddt,
            r.weight_3d,
            r.source.as_str(),
            fmt_opt(r.hn),
            fmt_opt(r.n15),
            fmt_opt(r.ca),
            fmt_opt(r.cb),
            fmt_opt(r.c_prime),
            fmt_opt(r.ha)
        );
    }
    out
}

fn render_report(
    report: &StructShiftPredictionReport,
    fmt: OutputFormat,
    entry_name: &str,
    ionic_strength_m: f64,
    hybrid: Option<&[HybridResidueShifts]>,
    legolas_preds: Option<&[AtomShiftPrediction]>,
) -> Result<String, String> {
    if let Some(h_rows) = hybrid {
        match fmt {
            OutputFormat::Tsv => return Ok(render_hybrid_tsv(h_rows)),
            OutputFormat::Json => {
                let base_json = report.to_json_str()?;
                let mut value: serde_json::Value = serde_json::from_str(&base_json)
                    .map_err(|e| format!("failed to parse base report JSON: {e}"))?;
                let obj = value
                    .as_object_mut()
                    .ok_or_else(|| "base report JSON is not an object".to_string())?;
                obj.insert(
                    "ionic_strength_m".to_string(),
                    serde_json::json!(ionic_strength_m),
                );
                obj.insert(
                    "potenci_hybrid".to_string(),
                    serde_json::to_value(h_rows)
                        .map_err(|e| format!("failed to serialize potenci_hybrid: {e}"))?,
                );
                if let Some(lp) = legolas_preds {
                    obj.insert(
                        "legolas_status".to_string(),
                        serde_json::json!("loaded_verified_trained"),
                    );
                    obj.insert(
                        "legolas_predictions".to_string(),
                        serde_json::to_value(lp)
                            .map_err(|e| format!("failed to serialize legolas_predictions: {e}"))?,
                    );
                } else {
                    obj.insert(
                        "legolas_status".to_string(),
                        serde_json::json!("not_loaded"),
                    );
                }
                return serde_json::to_string_pretty(&value)
                    .map_err(|e| format!("failed to serialize hybrid report JSON: {e}"));
            }
            OutputFormat::Star | OutputFormat::Nef => {
                return Err("--potenci-hybrid supports --format json or --format tsv".to_string());
            }
        }
    }

    match fmt {
        OutputFormat::Star => Ok(report.to_nmrstar_str()),
        OutputFormat::Nef => Ok(report.to_nef_str(entry_name)),
        OutputFormat::Tsv => Ok(report.to_tsv_str()),
        OutputFormat::Json => {
            if let Some(lp) = legolas_preds {
                let base_json = report.to_json_str()?;
                let mut value: serde_json::Value = serde_json::from_str(&base_json)
                    .map_err(|e| format!("failed to parse base report JSON: {e}"))?;
                if let Some(obj) = value.as_object_mut() {
                    obj.insert(
                        "legolas_status".to_string(),
                        serde_json::json!("loaded_verified_trained"),
                    );
                    obj.insert(
                        "legolas_predictions".to_string(),
                        serde_json::to_value(lp)
                            .map_err(|e| format!("failed to serialize legolas_predictions: {e}"))?,
                    );
                }
                serde_json::to_string_pretty(&value)
                    .map_err(|e| format!("failed to serialize LEGOLAS report JSON: {e}"))
            } else {
                report.to_json_str()
            }
        }
    }
}

pub fn run_predict_shifts_cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", predict_shifts_usage());
        return Ok(());
    }

    let mut structure_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut explicit_format: Option<OutputFormat> = None;
    let mut cfg = StructShiftConfig::default();
    let mut fw_query = HomologFirewallQuery::default();
    let mut potenci_hybrid = false;
    let mut ionic_strength_m: f64 = 0.15;
    let mut legolas_weights: Option<PathBuf> = None;
    let mut legolas_sha256: Option<String> = None;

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
            "--structure" | "--pdb" | "--cif" | "--in" => {
                let v = next_val(&mut i, flag)?;
                structure_path = Some(PathBuf::from(v));
            }
            "-o" | "--out" => {
                let v = next_val(&mut i, flag)?;
                out_path = Some(PathBuf::from(v));
            }
            "--format" => {
                let v = next_val(&mut i, flag)?;
                explicit_format = Some(OutputFormat::from_token(v)?);
            }
            "--ph" => {
                let v = next_val(&mut i, flag)?;
                let ph: f64 = v.parse().map_err(|e| format!("invalid --ph {v:?}: {e}"))?;
                if !ph.is_finite() || !(0.5..=13.5).contains(&ph) {
                    return Err(format!("--ph {ph} out of physical bounds [0.5, 13.5]"));
                }
                cfg.sample_ph = ph;
            }
            "--temp-k" | "--temp" => {
                let v = next_val(&mut i, flag)?;
                let tk: f64 = v
                    .parse()
                    .map_err(|e| format!("invalid --temp-k {v:?}: {e}"))?;
                if !tk.is_finite() || !(250.0..=373.15).contains(&tk) {
                    return Err(format!(
                        "--temp-k {tk} out of physical bounds [250.0, 373.15] K"
                    ));
                }
                cfg.temperature_kelvin = tk;
            }
            "--ionic-strength" => {
                let v = next_val(&mut i, flag)?;
                let ism: f64 = v
                    .parse()
                    .map_err(|e| format!("invalid --ionic-strength {v:?}: {e}"))?;
                if !ism.is_finite() || ism < 0.0 {
                    return Err(format!(
                        "--ionic-strength {ism} must be finite and >= 0.0 M"
                    ));
                }
                ionic_strength_m = ism;
            }
            "--potenci-hybrid" => {
                potenci_hybrid = true;
            }
            "--legolas-weights" => {
                let v = next_val(&mut i, flag)?;
                legolas_weights = Some(PathBuf::from(v));
            }
            "--legolas-sha256" => {
                let v = next_val(&mut i, flag)?;
                legolas_sha256 = Some(validate_sha256_hex(v, "--legolas-sha256")?);
            }
            "--methyl-ilvmat" => {
                cfg.include_methyl_ilvmat = true;
            }
            "--exclude-pdb" => {
                let v = next_val(&mut i, flag)?;
                push_csv_items(&mut fw_query.query_pdb_ids, v);
            }
            "--exclude-bmrb" => {
                let v = next_val(&mut i, flag)?;
                push_csv_items(&mut fw_query.query_bmrb_ids, v);
            }
            "--exclude-uniprot" => {
                let v = next_val(&mut i, flag)?;
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    fw_query.query_uniprot_id = Some(trimmed.to_string());
                }
            }
            "--exclude-family" => {
                let v = next_val(&mut i, flag)?;
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    fw_query.query_family_id = Some(trimmed.to_string());
                }
            }
            "--exclude-topology" => {
                let v = next_val(&mut i, flag)?;
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    fw_query.query_topology_id = Some(trimmed.to_string());
                }
            }
            "--max-seq-identity" => {
                let v = next_val(&mut i, flag)?;
                let sid: f64 = v
                    .parse()
                    .map_err(|e| format!("invalid --max-seq-identity {v:?}: {e}"))?;
                if !sid.is_finite() || !(0.0..=1.0).contains(&sid) {
                    return Err(format!(
                        "--max-seq-identity {sid} must be a finite fraction in [0.0, 1.0]"
                    ));
                }
                cfg.max_seq_identity = sid;
            }
            "--force-bfactor-plddt" | "--treat-as-model" => {
                cfg.force_bfactor_plddt = true;
            }
            "--plddt" => {
                let v = next_val(&mut i, flag)?;
                let p: f64 = v
                    .parse()
                    .map_err(|e| format!("invalid --plddt {v:?}: {e}"))?;
                if !p.is_finite() || !(0.0..=100.0).contains(&p) {
                    return Err(format!("--plddt {p} must be finite in [0.0, 100.0]"));
                }
                cfg.override_uniform_plddt = Some(p);
            }
            "--no-ring-current" => {
                cfg.enable_ring_current = false;
            }
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric predict-shifts`\n\n{}",
                    predict_shifts_usage()
                ));
            }
        }
        i += 1;
    }

    let Some(struct_path) = structure_path else {
        return Err(format!(
            "missing required --structure <model.cif|model.pdb>\n\n{}",
            predict_shifts_usage()
        ));
    };

    let fmt = match (explicit_format, out_path.as_deref()) {
        (Some(f), _) => f,
        (None, Some(p)) => OutputFormat::from_path(p)?,
        (None, None) => OutputFormat::Tsv,
    };

    if legolas_sha256.is_some() && legolas_weights.is_none() {
        return Err("--legolas-sha256 requires --legolas-weights <bundle>".to_string());
    }
    if legolas_weights.is_some() && legolas_sha256.is_none() {
        return Err(
            "refusing --legolas-weights without --legolas-sha256 <64-hex> (fail-closed SHA-256 verification required)"
                .to_string(),
        );
    }

    let model = StructureModel::parse_file(&struct_path, cfg.force_bfactor_plddt)?;
    let legolas_preds = match (legolas_weights.as_deref(), legolas_sha256.as_deref()) {
        (Some(wp), Some(sha)) => Some(load_verified_legolas_predictions(wp, sha, &model)?),
        _ => None,
    };
    let report = predict_structure_shifts_with_firewall(&model, &fw_query, &cfg)?;
    let hybrid = if potenci_hybrid {
        let cond = PotenciConditions {
            ph: cfg.sample_ph,
            temperature_k: cfg.temperature_kelvin,
            ionic_strength_m,
        };
        Some(blend_3d_and_potenci_shifts(&report, &cond)?)
    } else {
        None
    };

    let entry_name = struct_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("predicted_shifts");
    let rendered = render_report(
        &report,
        fmt,
        entry_name,
        ionic_strength_m,
        hybrid.as_deref(),
        legolas_preds.as_deref(),
    )?;

    if let Some(ref out_p) = out_path {
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed to create output directory '{}': {e}",
                        parent.display()
                    )
                })?;
            }
        }
        fs::write(out_p, rendered)
            .map_err(|e| format!("failed to write '{}': {e}", out_p.display()))?;
        eprintln!(
            "Predicted shifts for {} residues (retained_templates={}, max_seq_id={:.3}, excl_sha256={}) -> {}",
            report.residues.len(),
            report.retained_template_count,
            report.max_retained_seq_identity,
            &report.exclusion_list_sha256[..12.min(report.exclusion_list_sha256.len())],
            out_p.display()
        );
    } else {
        print!("{rendered}");
    }

    Ok(())
}
