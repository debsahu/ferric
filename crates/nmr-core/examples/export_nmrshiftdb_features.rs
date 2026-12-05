//! Clean-room NMRShiftDB2 SDF feature, 6-sphere HOSE hash, ONMR v2 table builder,
//! and `FERRIC_NMRGNN_V1` batch inference parity tool.
//!
//! Provenance & References:
//! - Steinbeck, C.; Krause, S.; Kuhn, S. *J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739
//!   (NMRShiftDB open NMR database).
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355–365 (HOSE 6-sphere topological codes).
//! - Bemis, G. W.; Murcko, M. A. *J. Med. Chem.* **1996**, 39, 2887–2893 (2D molecular frameworks).
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 & Hu, W. et al. *ICLR* **2020** (GINE).

use nmr_core::octet_analyt::nmr_gnn::{
    augment_v1_to_t25_1_features, augment_v1_to_v2_features, compute_murcko_scaffold_key,
    count_p1_6_ring_feature_diffs, solvent_name_from_index, solvent_to_index_for_model,
    solvent_to_physics, try_extract_nmr_graph_features, NmrGnnBundle, NmrGraphFeatures,
    TrainScaffoldTable, EDGE_FEAT_DIM, EDGE_FEAT_DIM_V2, FERRIC_NMRGNN_VERSION_V2, MAX_ATOMS,
    NODE_FEAT_DIM, NODE_FEAT_DIM_V2, NODE_FEAT_DIM_V2_HBOND, SOLVENT_DIM, SOLVENT_NAMES,
    SOLVENT_PHYS_DIM, SOLVENT_PHYS_NAMES,
};
use nmr_core::octet_analyt::nmr_predict::{
    all_hose_codes, fnv1a_code_hash, perceive_topological_env, NmrNucleus, OnmrShiftTable,
    OnmrTables,
};
use nmr_core::octet_analyt::{is_metal_element, AnalytMol};
use nmr_core::octet_mol::{
    atomic_number_from_symbol, read_sdf, write_inchikey, Radical, SdfRecord,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

const MIN_HEAVY_ATOMS: usize = 2;
const DEFAULT_MAX_HEAVY_ATOMS: usize = 128;

const CALC_PROP_KEYS: [&str; 6] = [
    "program",
    "nmrprogram",
    "nmrmethod",
    "nmrbasisset",
    "geommethod",
    "geombasisset",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetAgg {
    Mean,
    Median,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SolventPolicy {
    LegacyV0192,
    V0193,
}

impl SolventPolicy {
    fn as_str(self) -> &'static str {
        match self {
            Self::LegacyV0192 => "legacy_v0192",
            Self::V0193 => "v0193",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "legacy_v0192" => Ok(Self::LegacyV0192),
            "v0193" => Ok(Self::V0193),
            other => Err(format!(
                "Invalid --solvent-policy '{other}': expected 'legacy_v0192' or 'v0193'"
            )),
        }
    }

    fn uses_v0193_h2o_idx(self) -> bool {
        matches!(self, Self::V0193)
    }
}

impl TargetAgg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Median => "median",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            other => Err(format!(
                "Invalid --target-agg '{other}': expected 'mean' or 'median'"
            )),
        }
    }

    fn aggregate(self, vals: &[f64]) -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        match self {
            Self::Mean => vals.iter().sum::<f64>() / vals.len() as f64,
            Self::Median => {
                let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
                if sorted.is_empty() {
                    return 0.0;
                }
                sorted.sort_by(|a, b| a.total_cmp(b));
                let mid = sorted.len() / 2;
                if sorted.len() % 2 == 1 {
                    sorted[mid]
                } else {
                    0.5 * (sorted[mid - 1] + sorted[mid])
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct FilterAuditStats {
    total_sdf_records: usize,
    parse_errors: usize,
    skipped_superatoms: usize,
    skipped_radicals: usize,
    skipped_unsupported_element: usize,
    skipped_disconnected: usize,
    skipped_size_out_of_range: usize,
    spectra_total_seen: usize,
    spectra_accepted: usize,
    spectra_rejected_calculated: usize,
    spectra_rejected_invalid_solvent: usize,
    spectra_rejected_no_assigned_shifts: usize,
    exported_records: usize,
    exported_unique_inchikey14: usize,
    exported_c13_atoms: usize,
    exported_h1_atoms: usize,
    total_nodes: usize,
    total_edges: usize,
    ring_features_changed_p1_6: usize,
    ring_atoms_changed_p1_6: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExportMeta {
    node_feat_dim: usize,
    edge_feat_dim: usize,
    solvent_dim: usize,
    solvent_names: Vec<String>,
    #[serde(default)]
    solvent_phys_dim: usize,
    #[serde(default)]
    solvent_phys_names: Vec<String>,
    #[serde(default)]
    unmodelled_factors_note: String,
    x_node_dtype: String,
    edge_index_dtype: String,
    edge_attr_dtype: String,
    target_agg: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_heavy_atoms: Option<usize>,
    #[serde(default)]
    solvent_policy: String,
    stats: FilterAuditStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RawH1Reading {
    heavy_idx: usize,
    element: String,
    total_h: u8,
    shift_ppm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RawSpectrumDumpEntry {
    mol_id: String,
    spectrum_id: String,
    raw_spec_idx: usize,
    inchikey14: String,
    scaffold_key: String,
    solvent_idx: usize,
    solvent_name: String,
    raw_solvent: Option<String>,
    c13_readings: Vec<(usize, f64)>,
    h1_readings: Vec<RawH1Reading>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AtomHoseEntry {
    heavy_idx: usize,
    base_hashes: [u32; 7],
    solvent_hashes: [u32; 7],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExportedRecord {
    mol_id: String,
    spectrum_id: String,
    inchikey14: String,
    scaffold_key: String,
    solvent_idx: usize,
    solvent_name: String,
    #[serde(default)]
    solvent_missing: bool,
    #[serde(default)]
    solvent_key: String,
    #[serde(default)]
    solvent_physics: [f32; SOLVENT_PHYS_DIM],
    #[serde(default)]
    is_peptide: bool,
    n_heavy: usize,
    n_edges: usize,
    node_offset: usize,
    edge_offset: usize,
    c13_targets: Vec<(usize, f64)>,
    h1_targets: Vec<(usize, f64)>,
    c13_hose_hashes: Vec<AtomHoseEntry>,
    h1_hose_hashes: Vec<AtomHoseEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParityPredEntry {
    spectrum_id: String,
    mol_id: String,
    inchikey14: String,
    solvent_idx: usize,
    c13_preds: Vec<(usize, f64, f64)>,
    h1_preds: Vec<(usize, f64, f64)>,
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         1) Export features from NMRShiftDB2 SDF:\n\
            export_nmrshiftdb_features --sdf <path.sd> --out-dir <dir> [--limit <N>] \\\n\
              [--max-heavy-atoms <N>] [--target-agg mean|median] [--solvent-policy legacy_v0192|v0193] \\\n\
              [--dump-raw-spectra <path.jsonl|.tsv>] [--compare-ring-fix]\n\
         2) Build strictly train-only ONMR v2 HOSE tables:\n\
            export_nmrshiftdb_features --build-hose (--features-dir <dir> | --sdf <path.sd>) \\\n\
              [--max-heavy-atoms <N>] [--solvent-policy legacy_v0192|v0193] --split-json <train_keys.json> --out-onmr <full.onmr> --out-pruned-onmr <pruned.onmr>\n\
         3) Run Rust FERRIC_NMRGNN_V1 inference on exported features (PyTorch parity / eval):\n\
            export_nmrshiftdb_features --predict-bundle <nmr_gnn_v1.bin> --features-dir <dir> \\\n\
              [--split-json <keys.json>] --out-preds <preds.json>\n\
         4) Build sorted u64 train-only Murcko scaffold table (FERRSCAF v1):\n\
            export_nmrshiftdb_features --build-scaffolds --features-dir <dir> \\\n\
              --split-json <train_keys.json> --out-scaffolds <nmr_train_scaffolds_v2.bin>\n\n\
         Options:\n\
           --max-heavy-atoms <N>                 Maximum heavy atoms per exported SDF molecule (default: {DEFAULT_MAX_HEAVY_ATOMS}, valid: {MIN_HEAVY_ATOMS}..={MAX_ATOMS})\n\
           --solvent-policy legacy_v0192|v0193   H2O/D2O routing during export (default: v0193; use legacy_v0192 for Arm 0 baseline)"
    );
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let mut sdf_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut features_dir: Option<PathBuf> = None;
    let mut split_json: Option<PathBuf> = None;
    let mut out_onmr: Option<PathBuf> = None;
    let mut out_pruned_onmr: Option<PathBuf> = None;
    let mut predict_bundle: Option<PathBuf> = None;
    let mut out_preds: Option<PathBuf> = None;
    let mut out_scaffolds: Option<PathBuf> = None;
    let mut limit: Option<usize> = None;
    let mut build_hose = false;
    let mut build_scaffolds = false;
    let mut target_agg = TargetAgg::Mean;
    let mut dump_raw_spectra: Option<PathBuf> = None;
    let mut compare_ring_fix = false;
    let mut feature_version: u32 = 1;
    let mut max_heavy_atoms: usize = DEFAULT_MAX_HEAVY_ATOMS;
    let mut max_heavy_atoms_explicit = false;
    let mut solvent_policy = SolventPolicy::V0193;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--sdf" => {
                i += 1;
                sdf_path = Some(PathBuf::from(args.get(i).ok_or("--sdf requires a path")?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--out-dir requires a path")?,
                ));
            }
            "--features-dir" => {
                i += 1;
                features_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--features-dir requires a path")?,
                ));
            }
            "--split-json" => {
                i += 1;
                split_json = Some(PathBuf::from(
                    args.get(i).ok_or("--split-json requires a path")?,
                ));
            }
            "--out-onmr" => {
                i += 1;
                out_onmr = Some(PathBuf::from(
                    args.get(i).ok_or("--out-onmr requires a path")?,
                ));
            }
            "--out-pruned-onmr" => {
                i += 1;
                out_pruned_onmr = Some(PathBuf::from(
                    args.get(i).ok_or("--out-pruned-onmr requires a path")?,
                ));
            }
            "--predict-bundle" => {
                i += 1;
                predict_bundle = Some(PathBuf::from(
                    args.get(i).ok_or("--predict-bundle requires a path")?,
                ));
            }
            "--out-preds" => {
                i += 1;
                out_preds = Some(PathBuf::from(
                    args.get(i).ok_or("--out-preds requires a path")?,
                ));
            }
            "--out-scaffolds" => {
                i += 1;
                out_scaffolds = Some(PathBuf::from(
                    args.get(i).ok_or("--out-scaffolds requires a path")?,
                ));
            }
            "--limit" => {
                i += 1;
                limit = Some(
                    args.get(i)
                        .ok_or("--limit requires a count")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --limit integer")?,
                );
            }
            "--build-hose" => {
                build_hose = true;
            }
            "--build-scaffolds" => {
                build_scaffolds = true;
            }
            "--target-agg" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--target-agg requires 'mean' or 'median'")?;
                target_agg = TargetAgg::parse(raw)?;
            }
            "--dump-raw-spectra" => {
                i += 1;
                dump_raw_spectra = Some(PathBuf::from(
                    args.get(i).ok_or("--dump-raw-spectra requires a path")?,
                ));
            }
            "--compare-ring-fix" => {
                compare_ring_fix = true;
            }
            "--feature-version" => {
                i += 1;
                feature_version = args
                    .get(i)
                    .ok_or("--feature-version requires 1, 2, or 3")?
                    .parse::<u32>()
                    .map_err(|_| "invalid --feature-version")?;
                if !matches!(feature_version, 1..=3) {
                    return Err("--feature-version must be 1, 2, or 3".to_string());
                }
            }
            "--max-heavy-atoms" => {
                i += 1;
                let raw = args.get(i).ok_or("--max-heavy-atoms requires an integer")?;
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-heavy-atoms '{raw}'"))?;
                if !(MIN_HEAVY_ATOMS..=MAX_ATOMS).contains(&val) {
                    return Err(format!(
                        "--max-heavy-atoms {val} out of range {MIN_HEAVY_ATOMS}..={MAX_ATOMS}"
                    ));
                }
                max_heavy_atoms = val;
                max_heavy_atoms_explicit = true;
            }
            "--solvent-policy" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("--solvent-policy requires 'legacy_v0192' or 'v0193'")?;
                solvent_policy = SolventPolicy::parse(raw)?;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
        i += 1;
    }

    if let Some(bundle_path) = predict_bundle {
        if max_heavy_atoms_explicit {
            return Err("--max-heavy-atoms only applies when reading --sdf".to_string());
        }
        let fdir = features_dir.ok_or("--predict-bundle requires --features-dir")?;
        let out_p = out_preds.ok_or("--predict-bundle requires --out-preds")?;
        return run_predict_bundle(&bundle_path, &fdir, split_json.as_deref(), &out_p);
    }

    if build_scaffolds {
        if max_heavy_atoms_explicit {
            return Err("--max-heavy-atoms only applies when reading --sdf".to_string());
        }
        let fdir = features_dir.ok_or("--build-scaffolds requires --features-dir")?;
        let split_p = split_json.ok_or("--build-scaffolds requires --split-json")?;
        let out_p = out_scaffolds.ok_or("--build-scaffolds requires --out-scaffolds")?;
        return run_build_scaffolds(&fdir, &split_p, &out_p);
    }

    if build_hose {
        if max_heavy_atoms_explicit && sdf_path.is_none() {
            return Err("--max-heavy-atoms only applies when reading --sdf".to_string());
        }
        let split_p = split_json.ok_or("--build-hose requires --split-json")?;
        let full_p = out_onmr.ok_or("--build-hose requires --out-onmr")?;
        let pruned_p = out_pruned_onmr.ok_or("--build-hose requires --out-pruned-onmr")?;
        return run_build_hose(
            features_dir.as_deref(),
            sdf_path.as_deref(),
            &split_p,
            &full_p,
            &pruned_p,
            limit,
            max_heavy_atoms,
            solvent_policy,
        );
    }

    let sdf = sdf_path.ok_or("Missing --sdf <path>")?;
    let out = out_dir.ok_or("Missing --out-dir <dir>")?;
    run_export_sdf(
        &sdf,
        &out,
        limit,
        target_agg,
        dump_raw_spectra.as_deref(),
        compare_ring_fix,
        feature_version,
        max_heavy_atoms,
        solvent_policy,
    )
}

// ============================================================================
// Mode 1: Export SDF -> Binary Graph Tensors + JSONL Metadata + HOSE Hashes
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_export_sdf(
    sdf_path: &Path,
    out_dir: &Path,
    limit: Option<usize>,
    target_agg: TargetAgg,
    dump_raw_spectra: Option<&Path>,
    compare_ring_fix: bool,
    feature_version: u32,
    max_heavy_atoms: usize,
    solvent_policy: SolventPolicy,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all failed: {e}"))?;

    let mut x_node_w = BufWriter::new(
        File::create(out_dir.join("x_node.bin"))
            .map_err(|e| format!("create x_node.bin failed: {e}"))?,
    );
    let mut edge_index_w = BufWriter::new(
        File::create(out_dir.join("edge_index.bin"))
            .map_err(|e| format!("create edge_index.bin failed: {e}"))?,
    );
    let mut edge_attr_w = BufWriter::new(
        File::create(out_dir.join("edge_attr.bin"))
            .map_err(|e| format!("create edge_attr.bin failed: {e}"))?,
    );
    let mut records_w = BufWriter::new(
        File::create(out_dir.join("records.jsonl"))
            .map_err(|e| format!("create records.jsonl failed: {e}"))?,
    );

    let is_tsv_raw = dump_raw_spectra
        .and_then(|p| p.extension().and_then(|s| s.to_str()))
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tsv"));
    let mut raw_w: Option<BufWriter<File>> = match dump_raw_spectra {
        Some(raw_path) => {
            if let Some(parent) = raw_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let mut w = BufWriter::new(
                File::create(raw_path)
                    .map_err(|e| format!("create {} failed: {e}", raw_path.display()))?,
            );
            if is_tsv_raw {
                writeln!(
                    w,
                    "mol_id\tspectrum_id\traw_spec_idx\tinchikey14\tsolvent_idx\tsolvent_name\traw_solvent\tnucleus\theavy_idx\telement\ttotal_h\tshift_ppm"
                )
                .map_err(|e| format!("write raw spectra TSV header failed: {e}"))?;
            }
            Some(w)
        }
        None => None,
    };

    let mut stats = FilterAuditStats::default();
    let mut unique_ik14: HashSet<String> = HashSet::new();

    process_sdf_stream(
        sdf_path,
        limit,
        target_agg,
        compare_ring_fix,
        feature_version,
        max_heavy_atoms,
        solvent_policy,
        &mut stats,
        |rec, raw_specs, st| {
            if let Some(ref mut rw) = raw_w {
                for raw in raw_specs {
                    if is_tsv_raw {
                        let raw_solv_cell = raw
                            .raw_solvent
                            .as_deref()
                            .unwrap_or("")
                            .replace(['\t', '\n', '\r'], " ");
                        for &(hi, sh) in &raw.c13_readings {
                            writeln!(
                                rw,
                                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t13C\t{}\tC\t0\t{:.4}",
                                raw.mol_id,
                                raw.spectrum_id,
                                raw.raw_spec_idx,
                                raw.inchikey14,
                                raw.solvent_idx,
                                raw.solvent_name,
                                raw_solv_cell,
                                hi,
                                sh
                            )
                            .map_err(|e| format!("write raw spectra TSV failed: {e}"))?;
                        }
                        for hr in &raw.h1_readings {
                            writeln!(
                                rw,
                                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t1H\t{}\t{}\t{}\t{:.4}",
                                raw.mol_id,
                                raw.spectrum_id,
                                raw.raw_spec_idx,
                                raw.inchikey14,
                                raw.solvent_idx,
                                raw.solvent_name,
                                raw_solv_cell,
                                hr.heavy_idx,
                                hr.element,
                                hr.total_h,
                                hr.shift_ppm
                            )
                            .map_err(|e| format!("write raw spectra TSV failed: {e}"))?;
                        }
                    } else {
                        serde_json::to_writer(&mut *rw, &raw)
                            .map_err(|e| format!("write raw spectra JSONL failed: {e}"))?;
                        rw.write_all(b"\n")
                            .map_err(|e| format!("write raw spectra newline failed: {e}"))?;
                    }
                }
            }

            unique_ik14.insert(rec.inchikey14.clone());
            let mut out_rec = rec.exported;
            out_rec.node_offset = st.total_nodes;
            out_rec.edge_offset = st.total_edges;

            let feat_out = match feature_version {
                3 => augment_v1_to_t25_1_features(&rec.features).map_err(|e| e.to_string())?,
                2 => augment_v1_to_v2_features(&rec.features).map_err(|e| e.to_string())?,
                _ => rec.features,
            };

            for &v in &feat_out.x_node {
                x_node_w
                    .write_all(&v.to_le_bytes())
                    .map_err(|e| format!("write x_node.bin failed: {e}"))?;
            }
            for &[s, d] in &feat_out.edge_index {
                edge_index_w
                    .write_all(&(s as i32).to_le_bytes())
                    .map_err(|e| format!("write edge_index.bin failed: {e}"))?;
                edge_index_w
                    .write_all(&(d as i32).to_le_bytes())
                    .map_err(|e| format!("write edge_index.bin failed: {e}"))?;
            }
            for &v in &feat_out.edge_attr {
                edge_attr_w
                    .write_all(&v.to_le_bytes())
                    .map_err(|e| format!("write edge_attr.bin failed: {e}"))?;
            }

            serde_json::to_writer(&mut records_w, &out_rec)
                .map_err(|e| format!("write records.jsonl failed: {e}"))?;
            records_w
                .write_all(b"\n")
                .map_err(|e| format!("write records.jsonl newline failed: {e}"))?;

            st.total_nodes += out_rec.n_heavy;
            st.total_edges += out_rec.n_edges;
            st.exported_c13_atoms += out_rec.c13_targets.len();
            st.exported_h1_atoms += out_rec.h1_targets.len();
            st.exported_records += 1;
            Ok(())
        },
    )?;

    stats.exported_unique_inchikey14 = unique_ik14.len();
    x_node_w.flush().map_err(|e| e.to_string())?;
    edge_index_w.flush().map_err(|e| e.to_string())?;
    edge_attr_w.flush().map_err(|e| e.to_string())?;
    records_w.flush().map_err(|e| e.to_string())?;
    if let Some(ref mut rw) = raw_w {
        rw.flush().map_err(|e| e.to_string())?;
    }

    let (out_nf, out_ef) = match feature_version {
        3 => (NODE_FEAT_DIM_V2_HBOND, EDGE_FEAT_DIM_V2),
        2 => (NODE_FEAT_DIM_V2, EDGE_FEAT_DIM_V2),
        _ => (NODE_FEAT_DIM, EDGE_FEAT_DIM),
    };
    let meta = ExportMeta {
        node_feat_dim: out_nf,
        edge_feat_dim: out_ef,
        solvent_dim: SOLVENT_DIM,
        solvent_names: SOLVENT_NAMES.iter().map(|s| (*s).to_string()).collect(),
        solvent_phys_dim: SOLVENT_PHYS_DIM,
        solvent_phys_names: SOLVENT_PHYS_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        unmodelled_factors_note:
            "Sample concentration, temperature, and trace water/acid are unmodelled.".to_string(),
        x_node_dtype: "float32".to_string(),
        edge_index_dtype: "int32".to_string(),
        edge_attr_dtype: "float32".to_string(),
        target_agg: target_agg.as_str().to_string(),
        max_heavy_atoms: Some(max_heavy_atoms),
        solvent_policy: solvent_policy.as_str().to_string(),
        stats: stats.clone(),
    };
    let meta_json =
        serde_json::to_string_pretty(&meta).map_err(|e| format!("meta json error: {e}"))?;
    fs::write(out_dir.join("meta.json"), meta_json)
        .map_err(|e| format!("write meta.json failed: {e}"))?;

    println!(
        "Exported {} solvent-grouped records (from {} accepted spectra, {} unique InChIKey-14, {} 13C atoms, {} 1H atoms, agg={}, max_heavy_atoms={}, solvent_policy={}) to {}",
        stats.exported_records,
        stats.spectra_accepted,
        stats.exported_unique_inchikey14,
        stats.exported_c13_atoms,
        stats.exported_h1_atoms,
        target_agg.as_str(),
        max_heavy_atoms,
        solvent_policy.as_str(),
        out_dir.display()
    );
    println!(
        "Audit: sdf_records={}, parse_err={}, disconn={}, size={}, elem={}, calc_spec={}, bad_solv={}, no_shifts={}",
        stats.total_sdf_records,
        stats.parse_errors,
        stats.skipped_disconnected,
        stats.skipped_size_out_of_range,
        stats.skipped_unsupported_element,
        stats.spectra_rejected_calculated,
        stats.spectra_rejected_invalid_solvent,
        stats.spectra_rejected_no_assigned_shifts
    );
    if compare_ring_fix {
        println!(
            "P1-6 ring fix diff: {} solvent-grouped records ({} heavy atoms) changed vs legacy heavy_sssr_rings",
            stats.ring_features_changed_p1_6,
            stats.ring_atoms_changed_p1_6
        );
    }
    Ok(())
}

// ============================================================================
// Mode 2: Build Strictly Train-Only ONMR v2 Tables (Full & Pruned)
// ============================================================================

#[derive(Default)]
struct HoseAccum {
    count: u32,
    mean: f64,
    m2: f64,
}

impl HoseAccum {
    fn add(&mut self, shift: f64) {
        self.count = self.count.saturating_add(1);
        let delta = shift - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = shift - self.mean;
        self.m2 += delta * delta2;
    }

    fn into_entry(self, default_sd: f64) -> Option<(i16, u16, u16)> {
        if self.count == 0 {
            return None;
        }
        let mean = self.mean;
        let mean_centi = (mean * 100.0).round();
        if mean_centi < i16::MIN as f64 || mean_centi > i16::MAX as f64 {
            return None;
        }
        let sd = if self.count >= 2 {
            // Sample variance (Bessel correction n - 1) per P2-14.
            let var = (self.m2 / ((self.count - 1) as f64)).max(0.0);
            var.sqrt().max(0.05)
        } else {
            default_sd
        };
        let sd_centi = (sd * 100.0).round().clamp(1.0, u16::MAX as f64) as u16;
        let cnt = self.count.min(u16::MAX as u32) as u16;
        Some((mean_centi as i16, sd_centi, cnt))
    }
}

fn load_split_key_set(path: &Path) -> Result<HashSet<String>, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid JSON in split file: {e}"))?;
    let mut keys = HashSet::new();
    let extract_arr = |arr: &[serde_json::Value], out: &mut HashSet<String>| {
        for item in arr {
            if let Some(s) = item.as_str() {
                out.insert(s.trim().to_string());
            } else if let Some(n) = item.as_i64() {
                out.insert(n.to_string());
            }
        }
    };

    if let Some(arr) = val.as_array() {
        extract_arr(arr, &mut keys);
    } else if let Some(obj) = val.as_object() {
        for k in [
            "train_inchikey14",
            "train_keys",
            "train_ids",
            "train_spectrum_ids",
            "train",
            "inchikey14",
            "keys",
            "ids",
            "spectrum_ids",
        ] {
            if let Some(arr) = obj.get(k).and_then(|v| v.as_array()) {
                extract_arr(arr, &mut keys);
            }
        }
    }
    if keys.is_empty() {
        return Err("split JSON yielded 0 keys/IDs".to_string());
    }
    Ok(keys)
}

fn record_matches_split(
    keys: &HashSet<String>,
    inchikey14: &str,
    mol_id: &str,
    spectrum_id: &str,
) -> bool {
    keys.contains(inchikey14) || keys.contains(mol_id) || keys.contains(spectrum_id)
}

fn finalize_onmr_table(
    map: HashMap<u32, HoseAccum>,
    min_count: u32,
    default_sd: f64,
) -> OnmrShiftTable {
    let mut rows: Vec<(u32, i16, u16, u16)> = Vec::new();
    for (hash, acc) in map {
        if acc.count >= min_count {
            if let Some((sh, sd, cnt)) = acc.into_entry(default_sd) {
                rows.push((hash, sh, sd, cnt));
            }
        }
    }
    rows.sort_by_key(|r| r.0);

    let mut table = OnmrShiftTable {
        hashes: Vec::with_capacity(rows.len()),
        shifts_centi_ppm: Vec::with_capacity(rows.len()),
        sds_centi_ppm: Vec::with_capacity(rows.len()),
        counts: Vec::with_capacity(rows.len()),
    };
    for (h, sh, sd, cnt) in rows {
        table.hashes.push(h);
        table.shifts_centi_ppm.push(sh);
        table.sds_centi_ppm.push(sd);
        table.counts.push(cnt);
    }
    table
}

#[allow(clippy::too_many_arguments)]
fn run_build_hose(
    features_dir: Option<&Path>,
    sdf_path: Option<&Path>,
    split_json: &Path,
    out_full: &Path,
    out_pruned: &Path,
    limit: Option<usize>,
    max_heavy_atoms: usize,
    solvent_policy: SolventPolicy,
) -> Result<(), String> {
    let train_keys = load_split_key_set(split_json)?;

    let mut full_c13: HashMap<u32, HoseAccum> = HashMap::new();
    let mut full_h1: HashMap<u32, HoseAccum> = HashMap::new();
    let mut full_solv_c13: HashMap<u32, HoseAccum> = HashMap::new();
    let mut full_solv_h1: HashMap<u32, HoseAccum> = HashMap::new();

    let mut pruned_c13: HashMap<u32, HoseAccum> = HashMap::new();
    let mut pruned_h1: HashMap<u32, HoseAccum> = HashMap::new();
    let mut pruned_solv_c13: HashMap<u32, HoseAccum> = HashMap::new();
    let mut pruned_solv_h1: HashMap<u32, HoseAccum> = HashMap::new();

    let mut matched_records = 0usize;
    let mut skipped_peptide_records = 0usize;

    let mut ingest_record = |rec: &ExportedRecord| {
        if !record_matches_split(&train_keys, &rec.inchikey14, &rec.mol_id, &rec.spectrum_id) {
            return;
        }
        if rec.is_peptide {
            skipped_peptide_records += 1;
            return;
        }
        matched_records += 1;

        let known_solvent = rec.solvent_idx < 6;
        let c13_map: HashMap<usize, &AtomHoseEntry> = rec
            .c13_hose_hashes
            .iter()
            .map(|e| (e.heavy_idx, e))
            .collect();
        for &(heavy_idx, shift) in &rec.c13_targets {
            if let Some(entry) = c13_map.get(&heavy_idx) {
                for level in 0..=6 {
                    full_c13
                        .entry(entry.base_hashes[level])
                        .or_default()
                        .add(shift);
                    if known_solvent {
                        full_solv_c13
                            .entry(entry.solvent_hashes[level])
                            .or_default()
                            .add(shift);
                    }
                    if level >= 4 {
                        pruned_c13
                            .entry(entry.base_hashes[level])
                            .or_default()
                            .add(shift);
                        if known_solvent {
                            pruned_solv_c13
                                .entry(entry.solvent_hashes[level])
                                .or_default()
                                .add(shift);
                        }
                    }
                }
            }
        }

        let h1_map: HashMap<usize, &AtomHoseEntry> = rec
            .h1_hose_hashes
            .iter()
            .map(|e| (e.heavy_idx, e))
            .collect();
        for &(heavy_idx, shift) in &rec.h1_targets {
            if let Some(entry) = h1_map.get(&heavy_idx) {
                for level in 0..=6 {
                    full_h1
                        .entry(entry.base_hashes[level])
                        .or_default()
                        .add(shift);
                    if known_solvent {
                        full_solv_h1
                            .entry(entry.solvent_hashes[level])
                            .or_default()
                            .add(shift);
                    }
                    if level >= 4 {
                        pruned_h1
                            .entry(entry.base_hashes[level])
                            .or_default()
                            .add(shift);
                        if known_solvent {
                            pruned_solv_h1
                                .entry(entry.solvent_hashes[level])
                                .or_default()
                                .add(shift);
                        }
                    }
                }
            }
        }
    };

    if let Some(fdir) = features_dir {
        let f = File::open(fdir.join("records.jsonl"))
            .map_err(|e| format!("open records.jsonl failed: {e}"))?;
        let reader = BufReader::new(f);
        for line in reader.lines() {
            let line = line.map_err(|e| format!("read records.jsonl failed: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: ExportedRecord = serde_json::from_str(&line)
                .map_err(|e| format!("parse records.jsonl line failed: {e}"))?;
            ingest_record(&rec);
        }
    } else if let Some(sdf) = sdf_path {
        let mut stats = FilterAuditStats::default();
        process_sdf_stream(
            sdf,
            limit,
            TargetAgg::Mean,
            false,
            2,
            max_heavy_atoms,
            solvent_policy,
            &mut stats,
            |rec, _, _| {
                ingest_record(&rec.exported);
                Ok(())
            },
        )?;
    } else {
        return Err("--build-hose requires either --features-dir or --sdf".to_string());
    }

    if matched_records == 0 {
        return Err("No training records matched --split-json".to_string());
    }

    let full_tables = OnmrTables {
        c13: finalize_onmr_table(full_c13, 1, 1.50),
        h1: finalize_onmr_table(full_h1, 1, 0.25),
        solvent_c13: Some(finalize_onmr_table(full_solv_c13, 1, 1.50)),
        solvent_h1: Some(finalize_onmr_table(full_solv_h1, 1, 0.25)),
    };
    let full_bytes = full_tables.to_bytes();
    OnmrTables::from_bytes(&full_bytes)
        .map_err(|e| format!("ONMR full table verification failed: {e}"))?;
    if let Some(p) = out_full.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::write(out_full, &full_bytes).map_err(|e| format!("write full ONMR failed: {e}"))?;

    let pruned_tables = OnmrTables {
        c13: finalize_onmr_table(pruned_c13, 2, 1.50),
        h1: finalize_onmr_table(pruned_h1, 2, 0.25),
        solvent_c13: Some(finalize_onmr_table(pruned_solv_c13, 2, 1.50)),
        solvent_h1: Some(finalize_onmr_table(pruned_solv_h1, 2, 0.25)),
    };
    let pruned_bytes = pruned_tables.to_bytes();
    OnmrTables::from_bytes(&pruned_bytes)
        .map_err(|e| format!("ONMR pruned table verification failed: {e}"))?;
    if let Some(p) = out_pruned.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::write(out_pruned, &pruned_bytes).map_err(|e| format!("write pruned ONMR failed: {e}"))?;

    println!(
        "Built train-only ONMR v2 tables from {} non-peptide train records (skipped_peptide_records={}):\n  Full: {} bytes (c13={}, h1={}, solv_c13={}, solv_h1={})\n  Pruned (spheres 4..=6, count>=2): {} bytes (c13={}, h1={}, solv_c13={}, solv_h1={})",
        matched_records,
        skipped_peptide_records,
        full_bytes.len(),
        full_tables.c13.hashes.len(),
        full_tables.h1.hashes.len(),
        full_tables.solvent_c13.as_ref().map_or(0, |t| t.hashes.len()),
        full_tables.solvent_h1.as_ref().map_or(0, |t| t.hashes.len()),
        pruned_bytes.len(),
        pruned_tables.c13.hashes.len(),
        pruned_tables.h1.hashes.len(),
        pruned_tables.solvent_c13.as_ref().map_or(0, |t| t.hashes.len()),
        pruned_tables.solvent_h1.as_ref().map_or(0, |t| t.hashes.len()),
    );
    Ok(())
}

fn parse_scaffold_hash(key: &str) -> Result<Option<u64>, String> {
    let k = key.trim();
    if k == "ACYCLIC" {
        return Ok(None);
    }
    let hex = k
        .strip_prefix("SCAFFOLD_")
        .ok_or_else(|| format!("Unexpected scaffold_key format: {k}"))?;
    let h =
        u64::from_str_radix(hex, 16).map_err(|e| format!("Invalid scaffold_key hex '{k}': {e}"))?;
    Ok(Some(h))
}

fn run_build_scaffolds(
    features_dir: &Path,
    split_json: &Path,
    out_scaffolds: &Path,
) -> Result<(), String> {
    let train_keys = load_split_key_set(split_json)?;
    let records_path = features_dir.join("records.jsonl");
    let file = File::open(&records_path)
        .map_err(|e| format!("open {} failed: {e}", records_path.display()))?;
    let reader = BufReader::new(file);

    let mut matched_records = 0usize;
    let mut acyclic_records = 0usize;
    let mut hashes = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: ExportedRecord = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if !record_matches_split(&train_keys, &rec.inchikey14, &rec.mol_id, &rec.spectrum_id) {
            continue;
        }
        matched_records += 1;
        match parse_scaffold_hash(&rec.scaffold_key)? {
            Some(h) => hashes.push(h),
            None => acyclic_records += 1,
        }
    }
    if matched_records == 0 {
        return Err("No training records matched --split-json".to_string());
    }
    let table = TrainScaffoldTable::from_hashes(hashes);
    let bytes = table.to_bytes()?;
    TrainScaffoldTable::from_bytes(&bytes)
        .map_err(|e| format!("Scaffold table verification failed: {e}"))?;
    if let Some(p) = out_scaffolds.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::write(out_scaffolds, &bytes)
        .map_err(|e| format!("write {} failed: {e}", out_scaffolds.display()))?;
    println!(
        "Built train-only Murcko scaffold table from {} train records ({} acyclic): {} unique cyclic scaffolds, {} bytes -> {}",
        matched_records,
        acyclic_records,
        table.len(),
        bytes.len(),
        out_scaffolds.display()
    );
    Ok(())
}

// ============================================================================
// Mode 3: Batch Inference with FERRIC_NMRGNN_V1 Bundle (Parity & Evaluation)
// ============================================================================

fn run_predict_bundle(
    bundle_path: &Path,
    features_dir: &Path,
    split_json: Option<&Path>,
    out_preds: &Path,
) -> Result<(), String> {
    let bundle_bytes = fs::read(bundle_path).map_err(|e| format!("read bundle failed: {e}"))?;
    let bundle = NmrGnnBundle::from_bytes(&bundle_bytes).map_err(|e| e.to_string())?;
    let filter_keys = match split_json {
        Some(p) => Some(load_split_key_set(p)?),
        None => None,
    };

    let meta_val: ExportMeta = serde_json::from_str(
        &fs::read_to_string(features_dir.join("meta.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let nf = meta_val.node_feat_dim;
    let ef = meta_val.edge_feat_dim;

    let x_bytes = fs::read(features_dir.join("x_node.bin")).map_err(|e| e.to_string())?;
    let ei_bytes = fs::read(features_dir.join("edge_index.bin")).map_err(|e| e.to_string())?;
    let ea_bytes = fs::read(features_dir.join("edge_attr.bin")).map_err(|e| e.to_string())?;

    let records_file = File::open(features_dir.join("records.jsonl")).map_err(|e| e.to_string())?;
    let reader = BufReader::new(records_file);
    let mut results = Vec::new();

    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: ExportedRecord = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(ref keys) = filter_keys {
            if !record_matches_split(keys, &rec.inchikey14, &rec.mol_id, &rec.spectrum_id) {
                continue;
            }
        }

        let n = rec.n_heavy;
        let e = rec.n_edges;
        let x_start = rec.node_offset * nf * 4;
        let x_end = x_start + n * nf * 4;
        let mut x_node = Vec::with_capacity(n * nf);
        for chunk in x_bytes[x_start..x_end].chunks_exact(4) {
            x_node.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let ei_start = rec.edge_offset * 2 * 4;
        let ei_end = ei_start + e * 2 * 4;
        let mut edge_index = Vec::with_capacity(e);
        for chunk in ei_bytes[ei_start..ei_end].chunks_exact(8) {
            let s = i32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let d = i32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
            edge_index.push([s, d]);
        }

        let ea_start = rec.edge_offset * ef * 4;
        let ea_end = ea_start + e * ef * 4;
        let mut edge_attr = Vec::with_capacity(e * ef);
        for chunk in ea_bytes[ea_start..ea_end].chunks_exact(4) {
            edge_attr.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }

        let mut solvent_onehot = [0.0f32; SOLVENT_DIM];
        solvent_onehot[rec.solvent_idx.min(SOLVENT_DIM - 1)] = 1.0;
        let (solvent_missing, solvent_physics) =
            if rec.solvent_physics != [0.0; SOLVENT_PHYS_DIM] || rec.solvent_missing {
                (rec.solvent_missing, rec.solvent_physics)
            } else {
                let phys =
                    solvent_to_physics((rec.solvent_idx < 6).then_some(rec.solvent_name.as_str()));
                (phys.solvent_missing, phys.to_feature_array())
            };
        let raw_features = NmrGraphFeatures {
            num_atoms: n,
            num_edges: e,
            x_node,
            edge_index,
            edge_attr,
            solvent_idx: rec.solvent_idx,
            solvent_onehot,
            solvent_missing,
            solvent_physics,
            from_mol: (0..n).collect(),
            to_heavy: (0..n).map(Some).collect(),
            heavy_elements: vec!["C".to_string(); n],
            heavy_total_h: vec![1; n],
        };
        let bundle_nf = bundle
            .v2
            .as_ref()
            .map(|v| v.c13.node_feat_dim)
            .unwrap_or(NODE_FEAT_DIM_V2);
        let features = if bundle.version == FERRIC_NMRGNN_VERSION_V2 && nf == NODE_FEAT_DIM {
            if bundle_nf == NODE_FEAT_DIM_V2_HBOND {
                augment_v1_to_t25_1_features(&raw_features).map_err(|err| err.to_string())?
            } else {
                augment_v1_to_v2_features(&raw_features).map_err(|err| err.to_string())?
            }
        } else if bundle.version == FERRIC_NMRGNN_VERSION_V2
            && nf == NODE_FEAT_DIM_V2_HBOND
            && bundle_nf == NODE_FEAT_DIM_V2
        {
            let mut sliced = raw_features;
            let mut x_sliced = Vec::with_capacity(n * NODE_FEAT_DIM_V2);
            for i in 0..n {
                x_sliced.extend_from_slice(
                    &sliced.x_node
                        [i * NODE_FEAT_DIM_V2_HBOND..i * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2],
                );
            }
            sliced.x_node = x_sliced;
            sliced
        } else {
            raw_features
        };

        let c13_all = bundle
            .forward_all_heavy_atoms(&features, true, false)
            .map_err(|err| err.to_string())?;
        let h1_all = bundle
            .forward_all_heavy_atoms(&features, false, false)
            .map_err(|err| err.to_string())?;

        let c13_preds = rec
            .c13_targets
            .iter()
            .map(|&(hi, _)| (hi, c13_all[hi].mu_ppm, c13_all[hi].sd_ppm))
            .collect();
        let h1_preds = rec
            .h1_targets
            .iter()
            .map(|&(hi, _)| (hi, h1_all[hi].mu_ppm, h1_all[hi].sd_ppm))
            .collect();

        results.push(ParityPredEntry {
            spectrum_id: rec.spectrum_id,
            mol_id: rec.mol_id,
            inchikey14: rec.inchikey14,
            solvent_idx: rec.solvent_idx,
            c13_preds,
            h1_preds,
        });
    }

    if let Some(p) = out_preds.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let out_json = serde_json::to_string(&results).map_err(|e| e.to_string())?;
    fs::write(out_preds, out_json).map_err(|e| e.to_string())?;
    println!(
        "Predicted {} records via Rust nmr_gnn -> {}",
        results.len(),
        out_preds.display()
    );
    Ok(())
}

// ============================================================================
// SDF Parsing, Normalization & Record Filtering Helpers
// ============================================================================

struct ProcessedRecord {
    inchikey14: String,
    features: NmrGraphFeatures,
    exported: ExportedRecord,
}

#[allow(clippy::too_many_arguments)]
fn process_sdf_stream<F>(
    sdf_path: &Path,
    limit: Option<usize>,
    target_agg: TargetAgg,
    compare_ring_fix: bool,
    feature_version: u32,
    max_heavy_atoms: usize,
    solvent_policy: SolventPolicy,
    stats: &mut FilterAuditStats,
    mut on_record: F,
) -> Result<(), String>
where
    F: FnMut(ProcessedRecord, &[RawSpectrumDumpEntry], &mut FilterAuditStats) -> Result<(), String>,
{
    let file =
        File::open(sdf_path).map_err(|e| format!("failed to open {}: {e}", sdf_path.display()))?;
    let mut reader = BufReader::new(file);
    let mut raw_block = String::new();
    let mut byte_line = Vec::new();

    loop {
        byte_line.clear();
        let n_read = reader
            .read_until(b'\n', &mut byte_line)
            .map_err(|e| format!("SDF read_until failed: {e}"))?;
        let at_eof = n_read == 0;
        let line = String::from_utf8_lossy(&byte_line);
        let is_delim = !at_eof && line.trim() == "$$$$";

        if is_delim || at_eof {
            if !raw_block.trim().is_empty() {
                stats.total_sdf_records += 1;
                let normalized = normalize_sdf_record_block(&raw_block);
                // `read_sdf` strips one leading '\n' per block (expecting `$$$$\n` before it),
                // so prepend a single '\n' to preserve empty line-0 molecule titles.
                let sdf_input = format!("\n{normalized}\n$$$$\n");
                match read_sdf(&sdf_input) {
                    Ok(mut parsed) if !parsed.is_empty() => {
                        let rec = parsed.remove(0);
                        let (processed, raw_specs) = process_single_sdf_record(
                            &rec,
                            target_agg,
                            compare_ring_fix,
                            feature_version,
                            max_heavy_atoms,
                            solvent_policy,
                            stats,
                        );
                        for (idx, item) in processed.into_iter().enumerate() {
                            let specs_slice: &[RawSpectrumDumpEntry] =
                                if idx == 0 { &raw_specs } else { &[] };
                            on_record(item, specs_slice, stats)?;
                        }
                    }
                    Ok(_) | Err(_) => {
                        stats.parse_errors += 1;
                    }
                }
                raw_block.clear();
                if let Some(lim) = limit {
                    if stats.total_sdf_records >= lim {
                        break;
                    }
                }
            }
            if at_eof {
                break;
            }
        } else {
            raw_block.push_str(&line);
        }
    }
    Ok(())
}

/// Normalize CDK-exported SDF blocks that may have 2 header lines instead of 3 before V2000/V3000.
fn normalize_sdf_record_block(raw_block: &str) -> String {
    let norm = raw_block.replace("\r\n", "\n").replace('\r', "\n");
    let stripped = norm.strip_prefix('\n').unwrap_or(&norm);
    let lines: Vec<&str> = stripped.lines().collect();

    let counts_idx = lines.iter().take(6).position(|l| {
        let t = l.trim_end();
        t.ends_with("V2000") || t.ends_with("V3000")
    });

    match counts_idx {
        Some(idx) if idx < 3 => {
            let pad = "\n".repeat(3 - idx);
            format!("{pad}{stripped}")
        }
        Some(idx) if idx > 3 && lines[..(idx - 3)].iter().all(|l| l.trim().is_empty()) => {
            lines[(idx - 3)..].join("\n")
        }
        _ => stripped.to_string(),
    }
}

/// Parse NMRShiftDB2 indexed property strings like `"0:Chloroform-D1 (CDCl3) 1:Unreported "`.
fn parse_indexed_property(raw: &str) -> (Option<String>, BTreeMap<usize, String>) {
    let bytes = raw.as_bytes();
    let mut markers: Vec<(usize, usize, usize)> = Vec::new(); // (start_of_prefix, end_of_colon, spec_idx)

    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if at_boundary && bytes[i].is_ascii_digit() {
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                if let Ok(idx) = raw[i..j].parse::<usize>() {
                    markers.push((i, j + 1, idx));
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    if markers.is_empty() {
        let trimmed = raw.trim();
        return (
            (!trimmed.is_empty()).then(|| trimmed.to_string()),
            BTreeMap::new(),
        );
    }

    let mut map = BTreeMap::new();
    for m in 0..markers.len() {
        let (_, val_start, idx) = markers[m];
        let val_end = if m + 1 < markers.len() {
            markers[m + 1].0
        } else {
            raw.len()
        };
        let val = raw[val_start..val_end].trim().to_string();
        map.insert(idx, val);
    }
    (None, map)
}

/// Classify any non-calculated spectrum's solvent string into `0..=6` under the chosen policy.
/// `"Unreported"`, `"Unknown"`, or omitted `<Solvent>` cleanly map to `6` (`"Other"`).
fn classify_nmr_solvent(raw: Option<&str>, solvent_policy: SolventPolicy) -> (usize, &'static str) {
    let idx = solvent_to_index_for_model(raw, solvent_policy.uses_v0193_h2o_idx());
    (idx, solvent_name_from_index(idx))
}

fn process_single_sdf_record(
    rec: &SdfRecord,
    target_agg: TargetAgg,
    compare_ring_fix: bool,
    feature_version: u32,
    max_heavy_atoms: usize,
    solvent_policy: SolventPolicy,
    stats: &mut FilterAuditStats,
) -> (Vec<ProcessedRecord>, Vec<RawSpectrumDumpEntry>) {
    let mol_raw = &rec.molecule;
    if mol_raw.atoms.iter().any(|a| a.superatom_label.is_some()) {
        stats.skipped_superatoms += 1;
        return (Vec::new(), Vec::new());
    }
    if mol_raw.atoms.iter().any(|a| a.radical != Radical::None) {
        stats.skipped_radicals += 1;
        return (Vec::new(), Vec::new());
    }

    // Check elements before building AnalytMol.
    for a in &mol_raw.atoms {
        let z = if a.z > 0 {
            a.z
        } else {
            atomic_number_from_symbol(&a.symbol).unwrap_or(0)
        };
        if z == 0 || is_metal_element(&a.symbol) {
            stats.skipped_unsupported_element += 1;
            return (Vec::new(), Vec::new());
        }
    }

    let analyt = AnalytMol::from(mol_raw);
    let features_base = match try_extract_nmr_graph_features(&analyt, None) {
        Ok(f) => f,
        Err(_) => {
            stats.skipped_size_out_of_range += 1;
            return (Vec::new(), Vec::new());
        }
    };

    if features_base.num_atoms < MIN_HEAVY_ATOMS || features_base.num_atoms > max_heavy_atoms {
        stats.skipped_size_out_of_range += 1;
        return (Vec::new(), Vec::new());
    }

    // Check elements on heavy graph and connectivity (reject salts / disconnected fragments).
    for el in &features_base.heavy_elements {
        if is_metal_element(el)
            || !matches!(
                el.as_str(),
                "C" | "N" | "O" | "F" | "P" | "S" | "Cl" | "Br" | "I" | "Si" | "B" | "Se" | "As"
            )
        {
            stats.skipped_unsupported_element += 1;
            return (Vec::new(), Vec::new());
        }
    }
    if !is_connected_heavy_graph(features_base.num_atoms, &features_base.edge_index)
        || !is_connected_full_mol(&analyt)
    {
        stats.skipped_disconnected += 1;
        return (Vec::new(), Vec::new());
    }

    // Check calculated spectrum indices across all forbidden calculated metadata fields.
    let mut all_calc = false;
    let mut calc_spec_indices: HashSet<usize> = HashSet::new();
    for (k, v) in &rec.properties {
        let kt = k.trim();
        let base_slice =
            kt.trim_end_matches(|c: char| c.is_ascii_digit() || c.is_ascii_whitespace());
        let base_key = base_slice.to_ascii_lowercase();
        if CALC_PROP_KEYS.contains(&base_key.as_str()) {
            let key_spec_idx = kt[base_slice.len()..].trim().parse::<usize>().ok();
            let (unindexed, indexed) = parse_indexed_property(v);
            if indexed.is_empty() {
                if unindexed.is_some() {
                    if let Some(si) = key_spec_idx {
                        calc_spec_indices.insert(si);
                    } else {
                        all_calc = true;
                    }
                }
            } else {
                for &spec_idx in indexed.keys() {
                    calc_spec_indices.insert(spec_idx);
                }
            }
        }
    }

    // Parse per-spectrum solvents.
    let mut unindexed_solvent: Option<String> = None;
    let mut indexed_solvents: BTreeMap<usize, String> = BTreeMap::new();
    for (k, v) in &rec.properties {
        let k_low = k.trim().to_ascii_lowercase();
        if k_low == "solvent" {
            let (unidx, idx_map) = parse_indexed_property(v);
            unindexed_solvent = unidx;
            for (si, sv) in idx_map {
                indexed_solvents.insert(si, sv);
            }
        } else if let Some(rest) = k_low.strip_prefix("solvent ") {
            if let Ok(si) = rest.trim().parse::<usize>() {
                indexed_solvents.insert(si, v.trim().to_string());
            }
        }
    }

    // Collect Spectrum 13C <k> and Spectrum 1H <k>.
    let mut c13_spectra: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut h1_spectra: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut seen_spec_indices: BTreeSet<usize> = BTreeSet::new();

    for (k, v) in &rec.properties {
        let kt = k.trim();
        if let Some(rest) = kt.strip_prefix("Spectrum 13C ") {
            if let Ok(si) = rest.trim().parse::<usize>() {
                seen_spec_indices.insert(si);
                let parsed = parse_spectrum_signals(v, &analyt, &features_base, true);
                if !parsed.is_empty() {
                    c13_spectra.insert(si, parsed);
                }
            }
        } else if let Some(rest) = kt.strip_prefix("Spectrum 1H ") {
            if let Ok(si) = rest.trim().parse::<usize>() {
                seen_spec_indices.insert(si);
                let parsed = parse_spectrum_signals(v, &analyt, &features_base, false);
                if !parsed.is_empty() {
                    h1_spectra.insert(si, parsed);
                }
            }
        }
    }

    stats.spectra_total_seen += seen_spec_indices.len();

    let mol_id = rec
        .properties
        .get("nmrshiftdb2 ID")
        .or_else(|| rec.properties.get("ID"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if mol_raw.name.trim().is_empty() {
                format!("rec_{}", stats.total_sdf_records)
            } else {
                mol_raw.name.trim().to_string()
            }
        });

    let inchikey14 = extract_inchikey14(rec);
    let scaffold_key = compute_murcko_scaffold_key(&features_base);
    let is_peptide = rec.properties.iter().any(|(k, v)| {
        k.trim().eq_ignore_ascii_case("ferric_is_peptide")
            && matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
    });

    // Group accepted experimental spectra by solvent key so 13C and 1H measured in the same
    // solvent share one graph entry while distinct solvents (including missing vs named Other)
    // remain separate conditioned records under T25.1 (`--feature-version 3`).
    struct SolvBucket {
        solv_idx: usize,
        solvent_missing: bool,
        solvent_key: String,
        solvent_physics: [f32; SOLVENT_PHYS_DIM],
        c13_accum: BTreeMap<usize, Vec<f64>>,
        h1_accum: BTreeMap<usize, Vec<f64>>,
    }
    let mut by_solvent: BTreeMap<(usize, String), SolvBucket> = BTreeMap::new();
    let mut raw_dumps: Vec<RawSpectrumDumpEntry> = Vec::new();

    for spec_idx in seen_spec_indices {
        if all_calc || calc_spec_indices.contains(&spec_idx) {
            stats.spectra_rejected_calculated += 1;
            continue;
        }
        let solv_str = indexed_solvents
            .get(&spec_idx)
            .map(|s| s.as_str())
            .or(if spec_idx == 0 {
                unindexed_solvent.as_deref()
            } else {
                None
            });
        let (solv_idx, solv_name) = classify_nmr_solvent(solv_str, solvent_policy);
        let mut solv_phys = solvent_to_physics(solv_str);
        if matches!(solvent_policy, SolventPolicy::LegacyV0192)
            && solv_idx == 3
            && solv_phys.canonical_key == "H2O/D2O"
        {
            solv_phys = solvent_to_physics(Some("D2O"));
        }
        let bucket_subkey = if feature_version >= 3 {
            solv_phys.canonical_key.to_string()
        } else {
            String::new()
        };

        let c13_list = c13_spectra.get(&spec_idx);
        let h1_list = h1_spectra.get(&spec_idx);
        if c13_list.is_none_or(|v| v.is_empty()) && h1_list.is_none_or(|v| v.is_empty()) {
            stats.spectra_rejected_no_assigned_shifts += 1;
            continue;
        }

        stats.spectra_accepted += 1;
        let c13_readings = c13_list.cloned().unwrap_or_default();
        let h1_readings: Vec<RawH1Reading> = h1_list
            .map(|list| {
                list.iter()
                    .map(|&(hi, sh)| RawH1Reading {
                        heavy_idx: hi,
                        element: features_base.heavy_elements[hi].clone(),
                        total_h: features_base.heavy_total_h[hi],
                        shift_ppm: sh,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let spec_id_str = if bucket_subkey.is_empty() || solv_idx < 6 || bucket_subkey == "missing"
        {
            format!("{mol_id}_s{solv_idx}")
        } else {
            format!("{mol_id}_s{solv_idx}_{bucket_subkey}")
        };
        raw_dumps.push(RawSpectrumDumpEntry {
            mol_id: mol_id.clone(),
            spectrum_id: spec_id_str,
            raw_spec_idx: spec_idx,
            inchikey14: inchikey14.clone(),
            scaffold_key: scaffold_key.clone(),
            solvent_idx: solv_idx,
            solvent_name: solv_name.to_string(),
            raw_solvent: solv_str.map(|s| s.to_string()),
            c13_readings,
            h1_readings,
        });

        let bucket = by_solvent
            .entry((solv_idx, bucket_subkey.clone()))
            .or_insert_with(|| SolvBucket {
                solv_idx,
                solvent_missing: solv_phys.solvent_missing,
                solvent_key: solv_phys.canonical_key.to_string(),
                solvent_physics: solv_phys.to_feature_array(),
                c13_accum: BTreeMap::new(),
                h1_accum: BTreeMap::new(),
            });
        if let Some(list) = c13_list {
            for &(hi, sh) in list {
                bucket.c13_accum.entry(hi).or_default().push(sh);
            }
        }
        if let Some(list) = h1_list {
            for &(hi, sh) in list {
                bucket.h1_accum.entry(hi).or_default().push(sh);
            }
        }
    }

    if by_solvent.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let ring_diff_atoms = if compare_ring_fix {
        count_p1_6_ring_feature_diffs(&analyt)
    } else {
        0
    };

    let env = perceive_topological_env(&analyt);

    // Precompute HOSE 6-sphere codes for each heavy atom once per molecule.
    let atom_hose_codes: Vec<Vec<String>> = (0..features_base.num_atoms)
        .map(|hi| all_hose_codes(&env, hi))
        .collect();

    let mut out = Vec::with_capacity(by_solvent.len());
    for ((solv_idx, bucket_subkey), bucket) in by_solvent {
        let solv_name = solvent_name_from_index(solv_idx);
        let mut features = features_base.clone();
        features.solvent_idx = solv_idx;
        features.solvent_onehot = [0.0f32; SOLVENT_DIM];
        features.solvent_onehot[solv_idx] = 1.0;
        features.solvent_missing = bucket.solvent_missing;
        features.solvent_physics = bucket.solvent_physics;

        let c13_targets: Vec<(usize, f64)> = bucket
            .c13_accum
            .into_iter()
            .map(|(hi, vals)| (hi, target_agg.aggregate(&vals)))
            .collect();
        let h1_targets: Vec<(usize, f64)> = bucket
            .h1_accum
            .into_iter()
            .map(|(hi, vals)| (hi, target_agg.aggregate(&vals)))
            .collect();

        if c13_targets.is_empty() && h1_targets.is_empty() {
            continue;
        }

        if ring_diff_atoms > 0 {
            stats.ring_features_changed_p1_6 += 1;
            stats.ring_atoms_changed_p1_6 += ring_diff_atoms;
        }

        let mut c13_hose_hashes = Vec::with_capacity(c13_targets.len());
        for &(hi, _) in &c13_targets {
            c13_hose_hashes.push(build_atom_hose_entry(
                hi,
                &atom_hose_codes[hi],
                NmrNucleus::C13,
                solv_name,
            ));
        }

        let mut h1_hose_hashes = Vec::with_capacity(h1_targets.len());
        for &(hi, _) in &h1_targets {
            h1_hose_hashes.push(build_atom_hose_entry(
                hi,
                &atom_hose_codes[hi],
                NmrNucleus::H1,
                solv_name,
            ));
        }

        let spectrum_id =
            if bucket_subkey.is_empty() || bucket.solv_idx < 6 || bucket_subkey == "missing" {
                format!("{mol_id}_s{}", bucket.solv_idx)
            } else {
                format!("{mol_id}_s{}_{bucket_subkey}", bucket.solv_idx)
            };

        out.push(ProcessedRecord {
            inchikey14: inchikey14.clone(),
            exported: ExportedRecord {
                mol_id: mol_id.clone(),
                spectrum_id,
                inchikey14: inchikey14.clone(),
                scaffold_key: scaffold_key.clone(),
                solvent_idx: solv_idx,
                solvent_name: solv_name.to_string(),
                solvent_missing: bucket.solvent_missing,
                solvent_key: bucket.solvent_key,
                solvent_physics: bucket.solvent_physics,
                is_peptide,
                n_heavy: features.num_atoms,
                n_edges: features.num_edges,
                node_offset: 0,
                edge_offset: 0,
                c13_targets,
                h1_targets,
                c13_hose_hashes,
                h1_hose_hashes,
            },
            features,
        });
    }

    (out, raw_dumps)
}

fn build_atom_hose_entry(
    heavy_idx: usize,
    codes: &[String],
    nucleus: NmrNucleus,
    solv_name: &str,
) -> AtomHoseEntry {
    let mut base_hashes = [0u32; 7];
    let mut solvent_hashes = [0u32; 7];
    for level in 0..7 {
        if let Some(code) = codes.get(level) {
            base_hashes[level] = fnv1a_code_hash(nucleus, code);
            let skey = format!("{solv_name}|{code}");
            solvent_hashes[level] = fnv1a_code_hash(nucleus, &skey);
        }
    }
    AtomHoseEntry {
        heavy_idx,
        base_hashes,
        solvent_hashes,
    }
}

fn parse_spectrum_signals(
    raw: &str,
    analyt: &AnalytMol,
    features: &NmrGraphFeatures,
    is_c13: bool,
) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    let n_orig = analyt.atoms.len();
    for token in raw.split('|') {
        let t = token.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split(';').collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(shift) = parts[0].trim().parse::<f64>() else {
            continue;
        };
        if !shift.is_finite() {
            continue;
        }
        if is_c13 && !(-50.0..=300.0).contains(&shift) {
            continue;
        }
        if !is_c13 && !(-15.0..=25.0).contains(&shift) {
            continue;
        }
        for atom_tok in parts[2].split(',') {
            let clean = atom_tok
                .trim()
                .split(['-', ' '])
                .next()
                .unwrap_or("")
                .trim();
            let Ok(orig_idx) = clean.parse::<usize>() else {
                continue;
            };
            if orig_idx >= n_orig {
                continue;
            }
            let heavy_idx = if let Some(hi) = features.to_heavy[orig_idx] {
                Some(hi)
            } else {
                // Explicit protium H: resolve to its bonded heavy atom.
                analyt
                    .bonds
                    .iter()
                    .filter_map(|b| b.other(orig_idx))
                    .find_map(|nb| features.to_heavy.get(nb).copied().flatten())
            };
            let Some(hi) = heavy_idx else {
                continue;
            };
            if is_c13 {
                if features.heavy_elements[hi] == "C" {
                    out.push((hi, shift));
                }
            } else if features.heavy_total_h[hi] > 0 {
                out.push((hi, shift));
            }
        }
    }
    out
}

fn extract_inchikey14(rec: &SdfRecord) -> String {
    for key in ["INChI key", "InChIKey", "INCHIKEY", "InChI key"] {
        if let Some(val) = rec.properties.get(key) {
            let trimmed = val.trim();
            if let Some(prefix_raw) = trimmed.get(..14) {
                let prefix = prefix_raw.to_ascii_uppercase();
                if prefix.bytes().all(|b| b.is_ascii_uppercase()) {
                    return prefix;
                }
            }
        }
    }
    let ik = write_inchikey(&rec.molecule);
    ik.chars().take(14).collect()
}

fn is_connected_heavy_graph(n: usize, edge_index: &[[usize; 2]]) -> bool {
    if n == 0 {
        return false;
    }
    let mut adj = vec![Vec::new(); n];
    for &[s, d] in edge_index {
        adj[s].push(d);
    }
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[0] = true;
    q.push_back(0);
    let mut count = 0usize;
    while let Some(u) = q.pop_front() {
        count += 1;
        for &v in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                q.push_back(v);
            }
        }
    }
    count == n
}

fn is_connected_full_mol(mol: &AnalytMol) -> bool {
    let n = mol.atoms.len();
    if n == 0 {
        return false;
    }
    let adj = mol.adjacency();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[0] = true;
    q.push_back(0);
    let mut count = 0usize;
    while let Some(u) = q.pop_front() {
        count += 1;
        for &(v, _) in &adj[u] {
            if !visited[v] {
                visited[v] = true;
                q.push_back(v);
            }
        }
    }
    count == n
}
