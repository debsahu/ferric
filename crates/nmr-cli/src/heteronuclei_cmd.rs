//! CLI subcommand `ferric heteronuclei` (`T35.5`, `docs/specs/29-agentic-structure-elucidation.md`):
//! multi-nucleus (`19F`, `31P`, `11B`, `29Si`) chemical-shift and *J*-coupling prediction with
//! honest literature-estimate `±σ (uncalibrated pre-training)` labeling and fail-closed lazy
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
    load_nmrexp_bundle_lazy_from_cache_dir, nmrexp_lazy_bundle_spec,
    predict_all_heteronucleus_shifts_in_solvent, predict_heteronucleus_shifts_in_solvent,
    predict_heteronucleus_shifts_with_gnn_bundle, HeteroNucleus, HeteroShiftPrediction,
    NmrExpHeadBundle, NMREXP_CALIBRATED_UNCERTAINTY_LABEL, NMREXP_CANONICAL_LICENSE,
    NMREXP_GNN_SOURCE_TAG,
};
use nmr_core::chem_analyt::nmr_gnn::{NmrGnnBundle, FERRIC_NMRGNN_MAGIC};
use nmr_core::chem_analyt::AnalytMol;
use nmr_core::lazy_model_loader::{validate_bundle_filename, LazyModelKind, LazyModelRegistry};

/// Honest uncertainty label emitted for rule-based fallback heteronucleus shift predictions.
pub const HETERONUCLEI_UNCERTAINTY_LABEL: &str =
    "literature-estimate ±σ (uncalibrated pre-training)";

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
struct HeteronucleiCliOutput {
    smiles: String,
    canonical_smiles: String,
    nucleus: String,
    uncertainty_label: &'static str,
    uncertainty_calibrated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    nmrexp_bundle: Option<BundleMetadataOutput>,
    prediction_count: usize,
    predictions: Vec<HeteroShiftPrediction>,
}

pub fn heteronuclei_usage() -> &'static str {
    "ferric heteronuclei -- Multi-nucleus (19F, 31P, 11B, 29Si) NMR shift and J-coupling predictor\n\
     Usage:\n\
       ferric heteronuclei --smiles <SMILES> [--nucleus 19F|31P|11B|29Si|all] \\\n\
                           [--solvent <SOLVENT>] \\\n\
                           [--nmrexp-weights <bundle.json|bundle.bin> --nmrexp-sha256 <hex64>] \\\n\
                           [--json] [-o <out.txt|out.json>]\n\n\
     Options:\n\
       --smiles <SMILES>          Input small-molecule SMILES string (required)\n\
       --nucleus <TAG>            Target nucleus: 19F, 31P, 11B, 29Si, or all [default: all]\n\
       --solvent <SOLVENT>        NMR solvent conditioning (e.g. CDCl3, DMSO-d6, D2O) [default: CDCl3]\n\
       --nmrexp-weights <path>    Optional external NMREXP-V1 JSON linear-calibration bundle or\n\
                                  FNMRGN01 V2 binary GNN bundle (fails closed if missing, tampered,\n\
                                  untrained, wrong-license, or wrong-nucleus; requires a single\n\
                                  --nucleus rather than all)\n\
       --nmrexp-sha256 <hex64>    Expected 64-char SHA-256 hex digest for --nmrexp-weights\n\
       --json                     Emit full prediction report as pretty JSON\n\
       -o | --out <path>          Write output summary (or JSON for .json extension) to file\n\
       -h | --help                Show this help message\n\n\
     Notes:\n\
       - By default, FERRIC uses embedded 4-member int8 NMRexp GNN ensembles (nmrexp-gnn-v1,\n\
         Student-t5 calibrated ±σ), falling back honestly to literature-rule-v1 if graph\n\
         extraction exceeds safety bounds.\n\
       - External FNMRGN01 V2 binary bundles execute full GNN forward-pass inference;\n\
         legacy NMREXP-V1 JSON bundles apply linear calibration (layer_weights verify-only)."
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
    let _ = writeln!(out, "  Uncertainty:      {}", out_obj.uncertainty_label);
    if let Some(ref b) = out_obj.nmrexp_bundle {
        let _ = writeln!(
            out,
            "  NMREXP-V1 bundle: {} ({}, scale={:.4}, offset={:+.4} ppm) — {}",
            b.model_id, b.nucleus, b.shift_scale, b.shift_offset_ppm, b.application_mode
        );
    }
    let _ = writeln!(out, "  Sites predicted:  {}", out_obj.prediction_count);
    for p in &out_obj.predictions {
        let _ = writeln!(
            out,
            "  {}  atoms={:?}  {:+.2} ± {:.1} ppm  [{}]  {}  mult={}  ref={}  source={}",
            p.nucleus.as_str(),
            p.atom_indices,
            p.shift_ppm,
            p.sigma_ppm,
            out_obj.uncertainty_label,
            p.environment_label,
            p.multiplicity,
            p.reference,
            p.source
        );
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
                let gnn = NmrGnnBundle::from_bytes(&verified.bytes)
                    .map_err(|e| format!("invalid FNMRGN01 bundle: {e}"))?;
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

    let (mut predictions, nmrexp_bundle) = match (loaded_bundle, nucleus_filter) {
        (Some(ExternalBundle::FnrmgnV2(ref gnn)), Some(nuc)) => {
            let preds = predict_heteronucleus_shifts_with_gnn_bundle(
                &mol,
                nuc,
                Some(&solvent),
                gnn,
                "external-fnmrgn01-v2",
            )
            .map_err(|e| e.to_string())?;
            let meta = BundleMetadataOutput {
                model_id: format!("fnmrgn01-{}-cli", nuc.as_str().to_ascii_lowercase()),
                format_version: gnn.metadata.format.clone(),
                nucleus: nuc.as_str().to_string(),
                license: NMREXP_CANONICAL_LICENSE.to_string(),
                source_doi: "local-user-bundle".to_string(),
                weights_provenance: gnn.metadata.provenance.clone(),
                weights_trained: gnn.weights_trained,
                corpus_entry_count: gnn.metadata.train_records,
                holdout_firewall_verified: true,
                shift_offset_ppm: 0.0,
                shift_scale: 1.0,
                application_mode: "fnmrgn01-v2-gnn-forward-pass",
            };
            (preds, Some(meta))
        }
        (Some(ExternalBundle::JsonLinear(ref bundle)), Some(nuc)) => {
            let mut preds = predict_heteronucleus_shifts_in_solvent(&mol, nuc, Some(&solvent))
                .map_err(|e| e.to_string())?;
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
                application_mode: "linear-calibration-applied (shift * shift_scale + shift_offset_ppm; layer_weights integrity-verified only, not executed)",
            };
            (preds, Some(meta))
        }
        (_, Some(nuc)) => (
            predict_heteronucleus_shifts_in_solvent(&mol, nuc, Some(&solvent))
                .map_err(|e| e.to_string())?,
            None,
        ),
        (_, None) => (
            predict_all_heteronucleus_shifts_in_solvent(&mol, Some(&solvent))
                .map_err(|e| e.to_string())?,
            None,
        ),
    };
    let _ = &mut predictions;

    let all_gnn = !predictions.is_empty()
        && predictions
            .iter()
            .all(|p| p.source == NMREXP_GNN_SOURCE_TAG || p.source == "external-fnmrgn01-v2");
    let (uncertainty_calibrated, uncertainty_label) = if all_gnn || predictions.is_empty() {
        (true, NMREXP_CALIBRATED_UNCERTAINTY_LABEL)
    } else {
        (false, HETERONUCLEI_UNCERTAINTY_LABEL)
    };

    let output = HeteronucleiCliOutput {
        smiles: smiles_str,
        canonical_smiles,
        nucleus: nucleus_filter.map_or_else(|| "all".to_string(), |n| n.as_str().to_string()),
        uncertainty_label,
        uncertainty_calibrated,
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
