//! CLI subcommand `ferric heteronuclei` (`T35.5`, `docs/specs/29-agentic-structure-elucidation.md`):
//! multi-nucleus (`19F`, `31P`, `11B`, `29Si`) chemical-shift and *J*-coupling prediction with
//! honest uncertainty calibration-scope labeling and fail-closed lazy
//! SHA-256-verified `NMREXP-V1` neural head loading.
//!
//! # Clean-Room Provenance
//! Original clean-room CLI wrapper over `nmr_core::chem_analyt::heteronuclei_nmrexp` grounded in
//! peer-reviewed literature:
//! - Wang, X. & Zhu, H., *Scientific Data* **2025**, Zenodo `10.5281/zenodo.17296666` (`CC-BY-4.0`).
//! - `19F`: Dolbier, W. R., *Guide to Fluorine NMR for Organic Chemists*, Wiley, 2009.
//! - `31P`: Kühl, O., *Phosphorus-31 NMR Spectroscopy*, Springer, 2008.
//! - `11B`: Nöth, H. & Wrackmeyer, B., *Nuclear Magnetic Resonance Spectroscopy of Boron Compounds*, Springer, 1978.
//! - `29Si`: Marsmann, H., *29Si-NMR Spectroscopic Results*, Springer, 1981.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    assess_hetero_calibration, assess_hetero_calibration_with_warning,
    load_nmrexp_bundle_lazy_from_cache_dir, nmrexp_lazy_bundle_spec,
    predict_all_heteronucleus_shifts_with_mode, predict_heteronucleus_shifts_rule_based,
    predict_heteronucleus_shifts_with_gnn_bundle, predict_heteronucleus_shifts_with_mode,
    resolve_hetero_solvent, HeteroNucleus, HeteroPredictorMode, HeteroShiftPrediction,
    NmrExpHeadBundle, NMREXP_CANONICAL_LICENSE, NMREXP_RULE_UNCERTAINTY_LABEL,
};
use nmr_core::chem_analyt::nmr_gnn::{NmrGnnBundle, FERRIC_NMRGNN_MAGIC};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::lazy_model_loader::{validate_bundle_filename, LazyModelKind, LazyModelRegistry};

/// Honest uncertainty label emitted for rule-based fallback heteronucleus shift predictions.
pub const HETERONUCLEI_UNCERTAINTY_LABEL: &str = "literature-estimate ±σ (uncalibrated)";

#[derive(Clone, Debug, Serialize)]
struct BundleMetadataOutput {
    model_id: String,
    format_version: String,
    nucleus: String,
    license: String,
    source_doi: String,
    weights_provenance: String,
    weights_trained: bool,
    corpus_entry_count: u64,
    holdout_firewall_verified: bool,
    shift_offset_ppm: f64,
    shift_scale: f64,
    application_mode: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct UnfamiliarAtomSummary {
    nucleus: String,
    atom_indices: Vec<usize>,
    shift_ppm: f64,
    sigma_ppm: f64,
    score: f64,
    support_r1: u32,
    support_r2: u32,
    sigma_multiplier: f64,
    reason: String,
}

#[derive(Clone, Debug, Serialize)]
struct HeteronucleiCliOutput {
    smiles: String,
    canonical_smiles: String,
    nucleus: String,
    predictor: &'static str,
    solvent_requested: String,
    solvent_bucket: &'static str,
    uncertainty_label: &'static str,
    uncertainty_calibrated: bool,
    has_unfamiliar_atoms: bool,
    insufficient_data: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    uncertainty_warning: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unfamiliar_atoms: Vec<UnfamiliarAtomSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nmrexp_bundle: Option<BundleMetadataOutput>,
    prediction_count: usize,
    predictions: Vec<HeteroShiftPrediction>,
}

pub fn heteronuclei_usage() -> &'static str {
    "ferric heteronuclei -- Multi-nucleus (19F, 31P, 11B, 29Si) NMR shift and J-coupling predictor\n\
     Usage:\n\
       ferric heteronuclei --smiles <SMILES> [--nucleus 19F|31P|11B|29Si|all] \\\n\
                           [--predictor gnn|rule] [--solvent <SOLVENT>] \\\n\
                           [--nmrexp-weights <bundle.json|bundle.bin> --nmrexp-sha256 <hex64>] \\\n\
                           [--json] [-o <out.txt|out.json>]\n\n\
     Options:\n\
       --smiles <SMILES>          Input small-molecule SMILES string (required)\n\
       --nucleus <TAG>            Target nucleus: 19F, 31P, 11B, 29Si, or all [default: all]\n\
       --predictor <MODE>         Prediction engine: gnn or rule [default: gnn]\n\
       --solvent <SOLVENT>        NMR solvent conditioning (CDCl3, DMSO-d6, CD3OD, D2O,\n\
                                  Acetone-d6, C6D6, CD2Cl2, CD3CN, MeCN, THF-d8, Toluene-d8,\n\
                                  Pyridine-d5, Other) [default: CDCl3]; unknown names fail closed\n\
       --nmrexp-weights <path>    Optional external NMREXP-V1 JSON linear-calibration bundle or\n\
                                  FNMRGN01 V2 binary GNN bundle (fails closed if missing, tampered,\n\
                                  untrained, wrong-license, missing/wrong-nucleus; requires a\n\
                                  single --nucleus rather than all)\n\
       --nmrexp-sha256 <hex64>    Expected 64-char SHA-256 hex digest for --nmrexp-weights\n\
       --json                     Emit full prediction report as pretty JSON\n\
       -o | --out <path>          Write output summary (or JSON for .json extension) to file\n\
       -h | --help                Show this help message\n\n\
     Notes:\n\
       - Default mode (gnn) uses embedded 4-member int8 NMRexp GNN ensembles (nmrexp-gnn-v1),\n\
         keeping exact-identity inorganic ions/standards (PF6-, BH4-, CFCl3, PH3) on\n\
         literature-rule-v1. External FNMRGN01 V2 bundles share the same guard.\n\
       - uncertainty_calibrated is true ONLY for single-environment GNN outputs (OOD chemistries\n\
         such as CH3F, N-F, S-F are not auto-detected); multi-environment, rule-based, fallback,\n\
         and empty-site outputs report false.\n\
       - External FNMRGN01 V2 binary bundles must declare matching target_nucleus and CC-BY-4.0\n\
         license metadata; legacy NMREXP-V1 JSON bundles apply linear calibration on top of\n\
         literature-rule-v1 (layer_weights integrity-verified only)."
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

fn load_verified_nmrexp_bundle(
    weights_path: &Path,
    sha256_hex: &str,
    expected_nucleus: HeteroNucleus,
) -> Result<NmrExpHeadBundle, String> {
    let filename = weights_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid --nmrexp-weights filename".to_string())?;
    validate_bundle_filename(filename)
        .map_err(|e| format!("invalid --nmrexp-weights filename: {e}"))?;
    let cache_dir = match weights_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let model_id = format!(
        "nmrexp-{}-cli",
        expected_nucleus.as_str().to_ascii_lowercase()
    );
    let mut registry = LazyModelRegistry::new();
    registry.register(nmrexp_lazy_bundle_spec(
        &model_id,
        LazyModelKind::LegolasBackbone,
        filename,
        sha256_hex,
        NMREXP_CANONICAL_LICENSE,
        "local-user-bundle",
    ));
    load_nmrexp_bundle_lazy_from_cache_dir(
        &mut registry,
        &model_id,
        cache_dir,
        expected_nucleus,
        true,
    )
    .map_err(|e| format!("NMREXP-V1 lazy loader refused bundle: {e}"))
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

fn format_heteronuclei_text(out_obj: &HeteronucleiCliOutput) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "FERRIC Heteronucleus NMR Shift Prediction");
    let _ = writeln!(out, "  SMILES:           {}", out_obj.smiles);
    let _ = writeln!(out, "  Canonical:        {}", out_obj.canonical_smiles);
    let _ = writeln!(out, "  Nucleus filter:   {}", out_obj.nucleus);
    let _ = writeln!(out, "  Predictor:        {}", out_obj.predictor);
    let _ = writeln!(
        out,
        "  Solvent:          {} (bucket={})",
        out_obj.solvent_requested, out_obj.solvent_bucket
    );
    let _ = writeln!(out, "  Uncertainty:      {}", out_obj.uncertainty_label);
    if let Some(ref w) = out_obj.uncertainty_warning {
        let _ = writeln!(out, "  WARNING:          {w}");
    }
    if let Some(ref b) = out_obj.nmrexp_bundle {
        let _ = writeln!(
            out,
            "  NMREXP-V1 bundle: {} ({}, scale={:.4}, offset={:+.4} ppm) — {}",
            b.model_id, b.nucleus, b.shift_scale, b.shift_offset_ppm, b.application_mode
        );
    }
    let _ = writeln!(out, "  Sites predicted:  {}", out_obj.prediction_count);
    for p in &out_obj.predictions {
        let site_label = match p.familiarity.as_ref() {
            Some(f) if !f.is_familiar => "unfamiliar chemistry (widened ±σ, not calibrated)",
            Some(f) if f.insufficient_data => "insufficient calibration data (not calibrated)",
            _ => out_obj.uncertainty_label,
        };
        let _ = writeln!(
            out,
            "  {}  atoms={:?}  {:+.2} ± {:.1} ppm  [{}]  {}  mult={}  ref={}  source={}",
            p.nucleus.as_str(),
            p.atom_indices,
            p.shift_ppm,
            p.sigma_ppm,
            site_label,
            p.environment_label,
            p.multiplicity,
            p.reference,
            p.source
        );
        if let Some(ref f) = p.familiarity {
            if !f.is_familiar || f.insufficient_data {
                if let Some(ref reason) = f.reason {
                    let _ = writeln!(out, "      WARNING: {reason}");
                }
            }
        }
        for c in &p.couplings {
            let _ = writeln!(
                out,
                "      {} = {:.1} Hz (n_bonds={}, partner={}, mult_count={})",
                c.label, c.j_hz, c.n_bonds, c.partner_element, c.multiplicity_count
            );
        }
    }
    out
}

pub fn run_heteronuclei_cli(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", heteronuclei_usage());
        return Ok(());
    }

    let mut smiles: Option<String> = None;
    let mut nucleus_raw: String = "all".to_string();
    let mut predictor_raw: String = "gnn".to_string();
    let mut solvent: String = "CDCl3".to_string();
    let mut weights_path: Option<PathBuf> = None;
    let mut weights_sha256: Option<String> = None;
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
            "--smiles" => smiles = Some(next_val(&mut i, flag)?.trim().to_string()),
            "--nucleus" => nucleus_raw = next_val(&mut i, flag)?.trim().to_string(),
            "--predictor" => predictor_raw = next_val(&mut i, flag)?.trim().to_string(),
            "--solvent" => solvent = next_val(&mut i, flag)?.trim().to_string(),
            "--nmrexp-weights" => weights_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            "--nmrexp-sha256" => {
                weights_sha256 = Some(validate_sha256_hex(next_val(&mut i, flag)?, flag)?)
            }
            "--json" => json_mode = true,
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(&mut i, flag)?)),
            other => {
                return Err(format!(
                    "unknown flag {other:?} for `ferric heteronuclei`\n\n{}",
                    heteronuclei_usage()
                ));
            }
        }
        i += 1;
    }

    let smiles_str = smiles.ok_or_else(|| {
        format!(
            "missing required flag --smiles <SMILES>\n\n{}",
            heteronuclei_usage()
        )
    })?;
    if smiles_str.is_empty() {
        return Err("invalid --smiles: must not be empty".to_string());
    }

    let predictor_mode = HeteroPredictorMode::parse(&predictor_raw).map_err(|e| e.to_string())?;
    let solvent_bucket = resolve_hetero_solvent(&solvent).map_err(|e| e.to_string())?;

    let nucleus_filter: Option<HeteroNucleus> = if nucleus_raw.eq_ignore_ascii_case("all") {
        None
    } else {
        Some(HeteroNucleus::parse(&nucleus_raw).map_err(|e| e.to_string())?)
    };

    if weights_path.is_some() != weights_sha256.is_some() {
        return Err("--nmrexp-weights and --nmrexp-sha256 must be supplied together".to_string());
    }

    enum ExternalBundle {
        JsonLinear(NmrExpHeadBundle),
        FnrmgnV2(Box<NmrGnnBundle>),
    }

    let loaded_bundle = match (weights_path.as_deref(), weights_sha256.as_deref()) {
        (Some(wp), Some(sha)) => {
            let expected_nuc = nucleus_filter.ok_or_else(|| {
                "--nmrexp-weights requires a single --nucleus (19F|31P|11B|29Si), not 'all'"
                    .to_string()
            })?;
            let filename = wp
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| "invalid --nmrexp-weights filename".to_string())?;
            validate_bundle_filename(filename)
                .map_err(|e| format!("invalid --nmrexp-weights filename: {e}"))?;
            let cache_dir = match wp.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let model_id = format!("nmrexp-{}-cli", expected_nuc.as_str().to_ascii_lowercase());
            let mut reg = LazyModelRegistry::new();
            reg.register(nmrexp_lazy_bundle_spec(
                &model_id,
                LazyModelKind::LegolasBackbone,
                filename,
                sha,
                NMREXP_CANONICAL_LICENSE,
                "local-user-bundle",
            ));
            let verified = reg
                .load_from_cache_dir(&model_id, cache_dir)
                .map_err(|e| format!("NMREXP lazy loader refused bundle: {e}"))?;
            if verified.bytes.starts_with(FERRIC_NMRGNN_MAGIC) {
                if predictor_mode == HeteroPredictorMode::Rule {
                    return Err(
                        "cannot combine --predictor rule with an external FNMRGN01 GNN bundle"
                            .to_string(),
                    );
                }
                let gnn = NmrGnnBundle::from_bytes(&verified.bytes)
                    .map_err(|e| format!("invalid FNMRGN01 bundle: {e}"))?;
                let declared_nuc_raw = gnn.metadata.target_nucleus.as_deref().ok_or_else(|| {
                    "FNMRGN01 bundle refused fail-closed: missing metadata.target_nucleus"
                        .to_string()
                })?;
                let declared_nuc = HeteroNucleus::parse(declared_nuc_raw).map_err(|_| {
                    format!(
                        "FNMRGN01 bundle refused fail-closed: invalid target_nucleus '{declared_nuc_raw}'"
                    )
                })?;
                if declared_nuc != expected_nuc {
                    return Err(format!(
                        "FNMRGN01 nucleus mismatch: expected {expected_nuc}, found {declared_nuc}"
                    ));
                }
                let declared_lic = gnn.metadata.license.as_deref().ok_or_else(|| {
                    "FNMRGN01 bundle refused fail-closed: missing metadata.license".to_string()
                })?;
                if declared_lic != NMREXP_CANONICAL_LICENSE {
                    return Err(format!(
                        "FNMRGN01 license mismatch: expected '{NMREXP_CANONICAL_LICENSE}', found '{declared_lic}'"
                    ));
                }
                Some(ExternalBundle::FnrmgnV2(Box::new(gnn)))
            } else {
                Some(ExternalBundle::JsonLinear(load_verified_nmrexp_bundle(
                    wp,
                    sha,
                    expected_nuc,
                )?))
            }
        }
        _ => None,
    };

    let mol = AnalytMol::from_smiles(&smiles_str)
        .map_err(|e| format!("invalid SMILES '{smiles_str}': {e}"))?;
    let canonical_smiles = mol.to_smiles();

    let (predictions, nmrexp_bundle, bundle_calibrated) = match (loaded_bundle, nucleus_filter) {
        (Some(ExternalBundle::FnrmgnV2(ref gnn)), Some(nuc)) => {
            let preds = predict_heteronucleus_shifts_with_gnn_bundle(
                &mol,
                nuc,
                Some(solvent_bucket),
                gnn,
                "external-fnmrgn01-v2",
            )
            .map_err(|e| e.to_string())?;
            let meta = BundleMetadataOutput {
                model_id: format!("fnmrgn01-{}-cli", nuc.as_str().to_ascii_lowercase()),
                format_version: gnn.metadata.format.clone(),
                nucleus: gnn
                    .metadata
                    .target_nucleus
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string()),
                license: gnn
                    .metadata
                    .license
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string()),
                source_doi: "local-user-bundle".to_string(),
                weights_provenance: gnn.metadata.provenance.clone(),
                weights_trained: gnn.weights_trained,
                corpus_entry_count: gnn.metadata.train_records,
                holdout_firewall_verified: gnn.metadata.holdout_firewall_verified.unwrap_or(false),
                shift_offset_ppm: 0.0,
                shift_scale: 1.0,
                application_mode: "fnmrgn01-v2-gnn-forward-pass",
            };
            (preds, Some(meta), gnn.metadata.calibrated.unwrap_or(false))
        }
        (Some(ExternalBundle::JsonLinear(ref bundle)), Some(nuc)) => {
            // S3: legacy NMREXP-V1 linear scale/offset applies strictly to the rule baseline.
            let mut preds =
                predict_heteronucleus_shifts_rule_based(&mol, nuc).map_err(|e| e.to_string())?;
            for p in &mut preds {
                let calibrated = p.shift_ppm * bundle.shift_scale + bundle.shift_offset_ppm;
                if !calibrated.is_finite() {
                    return Err(format!(
                        "NMREXP-V1 linear calibration produced non-finite shift for atom {:?}",
                        p.atom_indices
                    ));
                }
                p.shift_ppm = calibrated;
                p.source = format!("{}+nmrexp-linear:{}", p.source, bundle.model_id);
            }
            let meta = BundleMetadataOutput {
                model_id: bundle.model_id.clone(),
                format_version: bundle.format_version.clone(),
                nucleus: bundle.nucleus.as_str().to_string(),
                license: bundle.license.clone(),
                source_doi: bundle.source_doi.clone(),
                weights_provenance: bundle.weights_provenance.clone(),
                weights_trained: bundle.weights_trained,
                corpus_entry_count: bundle.corpus_entry_count,
                holdout_firewall_verified: bundle.holdout_firewall_verified,
                shift_offset_ppm: bundle.shift_offset_ppm,
                shift_scale: bundle.shift_scale,
                application_mode: "linear-calibration-applied-on-rule-baseline (shift * shift_scale + shift_offset_ppm; layer_weights integrity-verified only, not executed)",
            };
            (preds, Some(meta), false)
        }
        (_, Some(nuc)) => (
            predict_heteronucleus_shifts_with_mode(&mol, nuc, Some(solvent_bucket), predictor_mode)
                .map_err(|e| e.to_string())?,
            None,
            predictor_mode == HeteroPredictorMode::Gnn,
        ),
        (_, None) => (
            predict_all_heteronucleus_shifts_with_mode(&mol, Some(solvent_bucket), predictor_mode)
                .map_err(|e| e.to_string())?,
            None,
            predictor_mode == HeteroPredictorMode::Gnn,
        ),
    };

    let (uncertainty_calibrated, uncertainty_label) = if predictions.is_empty() {
        (false, NMREXP_RULE_UNCERTAINTY_LABEL)
    } else {
        assess_hetero_calibration(&mol, &predictions, bundle_calibrated)
    };
    let unfamiliar_atoms: Vec<UnfamiliarAtomSummary> = predictions
        .iter()
        .filter_map(|p| {
            let f = p.familiarity.as_ref()?;
            if f.is_familiar {
                return None;
            }
            Some(UnfamiliarAtomSummary {
                nucleus: p.nucleus.as_str().to_string(),
                atom_indices: p.atom_indices.clone(),
                shift_ppm: p.shift_ppm,
                sigma_ppm: p.sigma_ppm,
                score: f.score,
                support_r1: f.support_r1,
                support_r2: f.support_r2,
                sigma_multiplier: f.sigma_multiplier,
                reason: f
                    .reason
                    .clone()
                    .unwrap_or_else(|| "unfamiliar environment".to_string()),
            })
        })
        .collect();
    let has_unfamiliar_atoms = !unfamiliar_atoms.is_empty();
    let insufficient_data = predictions
        .iter()
        .any(|p| p.familiarity.as_ref().is_some_and(|f| f.insufficient_data));
    let uncertainty_warning =
        if !predictions.is_empty() && (has_unfamiliar_atoms || insufficient_data) {
            let (_, rich_warning) =
                assess_hetero_calibration_with_warning(&mol, &predictions, bundle_calibrated);
            Some(rich_warning)
        } else {
            None
        };

    let output = HeteronucleiCliOutput {
        smiles: smiles_str,
        canonical_smiles,
        nucleus: nucleus_filter.map_or_else(|| "all".to_string(), |n| n.as_str().to_string()),
        predictor: predictor_mode.as_str(),
        solvent_requested: solvent,
        solvent_bucket,
        uncertainty_label,
        uncertainty_calibrated,
        has_unfamiliar_atoms,
        insufficient_data,
        uncertainty_warning,
        unfamiliar_atoms,
        nmrexp_bundle,
        prediction_count: predictions.len(),
        predictions,
    };

    let emit_json = json_mode
        || out_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    let rendered = if emit_json {
        serde_json::to_string_pretty(&output)
            .map_err(|e| format!("failed to serialize heteronuclei output JSON: {e}"))?
    } else {
        format_heteronuclei_text(&output)
    };

    if let Some(ref op) = out_path {
        write_text_file(op, &rendered)?;
        eprintln!(
            "Heteronucleus prediction complete ({} sites) -> {}",
            output.prediction_count,
            op.display()
        );
    } else if emit_json {
        println!("{rendered}");
    } else {
        print!("{rendered}");
    }

    Ok(())
}
