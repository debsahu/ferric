//! CLI handler for `ferric chem` — 2D chemical rendering, IUPAC/SMILES/InChI/MOL/SDF
//! interchange, 1D ¹H/¹³C NMR shift prediction (`GNN + HOSE + Additivity` ensemble),
//! local `ONMR v2` HOSE table construction (`--build-hose`), and experimental SDF evaluation (`--eval`).
//!
//! # Clean-Room Provenance
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355–365 (6-sphere HOSE codes).
//! - Steinbeck, C.; Krause, S.; Kuhn, S. *J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739
//!   (`NMRShiftDB2` open experimental spectral SDF records).
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 & Hu, W. et al. *ICLR* **2020** (`GINE`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::chem_analyt::iupac_naming::{iupac_name_to_mol, mol_to_iupac_name};
use nmr_core::chem_analyt::jcamp_spec1d::{
    synthesize_1d_nmr, write_jcamp_nmr, JcampCompression, Synthesize1dOptions,
};
use nmr_core::chem_analyt::mass_props::compute_phys_chem_props;
use nmr_core::chem_analyt::nmr_gnn::{
    solvent_name_from_index, solvent_to_index, solvent_to_physics, try_extract_nmr_graph_features,
    NmrGnnError, NmrGraphFeatures, TrainScaffoldTable, MAX_ATOMS,
};
use nmr_core::chem_analyt::nmr_predict::{
    all_hose_codes, fnv1a_code_hash, parse_predictor_mode, perceive_topological_env,
    try_predict_nmr_both_with_options_and_scaffolds, try_predict_nmr_with_options_and_scaffolds,
    NmrGnnEnsemble, NmrNucleus, NmrPredictOptions, NmrPrediction, NmrPredictorMode, OnmrShiftTable,
    OnmrTables, ShiftSource,
};
use nmr_core::chem_analyt::{is_metal_element, AnalytMol};
use nmr_core::chem_mol::{
    atomic_number_from_symbol, build_peptide_2d, clean_2d, expand_abbreviations, kekulize,
    parse_condensed_formula, parse_inchi, parse_smiles, perceive_cip, read_mol, read_sdf,
    write_canonical_smiles, write_inchi, write_inchikey, write_mol_v2000, write_sdf, ChemDocument,
    Molecule, Radical, SdfRecord,
};
use nmr_core::chem_render::{
    render_scene_pdf, render_scene_png, render_scene_svg, DocumentStyle, JournalStyle, RenderScene,
};
use serde::Serialize;

const CALC_PROP_KEYS: [&str; 6] = [
    "program",
    "nmrprogram",
    "nmrmethod",
    "nmrbasisset",
    "geommethod",
    "geombasisset",
];

fn chem_usage() -> &'static str {
    "Usage:\n\
       ferric chem [info|nmr] (--smiles <smi> | --name <name> | --inchi <inchi> | --peptide <seq> | --input <file>)\n\
         [--out <file.{mol,sdf,smi,inchi,svg,pdf,png,jdx,json}>] [--solvent CDCl3] [--mhz 400]\n\
         [--predictor ensemble|gnn|hose|additivity] [--hose-table <path.onmr>] [--gnn-weights <path.bin>] [--scaffolds-table <path.bin>] [--details] [--json]\n\
       ferric chem hetero --smiles <SMILES> [--nucleus 19F|31P|11B|29Si|all] [--predictor gnn|rule] [--solvent <SOLVENT>] [--json] [-o <out>]\n\
       ferric chem --build-hose | build-hose\n\
         --in <nmrshiftdb2.sd> --out <table.onmr> [--min-sphere 0..6] [--min-count <u16>] [--limit <n>]\n\
       ferric chem --eval | eval\n\
         --in <exp.sd> [--predictor ensemble|gnn|hose|additivity] [--hose-table <path.onmr>] [--gnn-weights <path.bin>] [--scaffolds-table <path.bin>] [--per-atom-out <path.tsv|path.jsonl>] [--limit <n>]\n"
}

pub fn run_chem_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        print!("{}", chem_usage());
        return Ok(());
    }
    if matches!(args.first().map(String::as_str), Some("hetero")) {
        return crate::heteronuclei_cmd::run_heteronuclei_cli(&args[1..]);
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", chem_usage());
        return Ok(());
    }

    let mut explicit_info = false;
    let mut build_hose = false;
    let mut eval_mode = false;
    let slice = match args.first().map(String::as_str) {
        Some("info") | Some("nmr") => {
            explicit_info = true;
            &args[1..]
        }
        Some("build-hose") => {
            build_hose = true;
            &args[1..]
        }
        Some("eval") => {
            eval_mode = true;
            &args[1..]
        }
        _ => args,
    };

    let mut smiles_in: Option<String> = None;
    let mut name_in: Option<String> = None;
    let mut inchi_in: Option<String> = None;
    let mut peptide_in: Option<String> = None;
    let mut input_file: Option<PathBuf> = None;
    let mut out_file: Option<PathBuf> = None;
    let mut per_atom_out: Option<PathBuf> = None;
    let mut solvent = "CDCl3".to_string();
    let mut solvent_explicit = false;
    let mut mhz = 400.0f64;
    let mut mhz_explicit = false;
    let mut predictor_mode = NmrPredictorMode::Ensemble;
    let mut predictor_explicit = false;
    let mut details = false;
    let mut json_mode = false;
    let mut hose_table_path: Option<PathBuf> = None;
    let mut gnn_weights_path: Option<PathBuf> = None;
    let mut scaffolds_table_path: Option<PathBuf> = None;
    let mut min_sphere = 0usize;
    let mut min_sphere_explicit = false;
    let mut min_count = 1u16;
    let mut min_count_explicit = false;
    let mut limit: Option<usize> = None;

    let mut i = 0;
    while i < slice.len() {
        match slice[i].as_str() {
            "--smiles" => {
                i += 1;
                smiles_in = Some(
                    slice
                        .get(i)
                        .ok_or_else(|| "missing value for --smiles".to_string())?
                        .clone(),
                );
            }
            "--name" => {
                i += 1;
                name_in = Some(
                    slice
                        .get(i)
                        .ok_or_else(|| "missing value for --name".to_string())?
                        .clone(),
                );
            }
            "--inchi" => {
                i += 1;
                inchi_in = Some(
                    slice
                        .get(i)
                        .ok_or_else(|| "missing value for --inchi".to_string())?
                        .clone(),
                );
            }
            "--peptide" => {
                i += 1;
                peptide_in = Some(
                    slice
                        .get(i)
                        .ok_or_else(|| "missing value for --peptide".to_string())?
                        .clone(),
                );
            }
            "--input" | "--in" => {
                i += 1;
                input_file =
                    Some(PathBuf::from(slice.get(i).ok_or_else(|| {
                        "missing path for --in/--input".to_string()
                    })?));
            }
            "--out" | "-o" => {
                i += 1;
                out_file = Some(PathBuf::from(
                    slice
                        .get(i)
                        .ok_or_else(|| "missing path for --out".to_string())?,
                ));
            }
            "--per-atom-out" => {
                i += 1;
                per_atom_out =
                    Some(PathBuf::from(slice.get(i).ok_or_else(|| {
                        "missing path for --per-atom-out".to_string()
                    })?));
            }
            "--solvent" => {
                i += 1;
                solvent = slice
                    .get(i)
                    .ok_or_else(|| "missing value for --solvent".to_string())?
                    .clone();
                solvent_explicit = true;
            }
            "--mhz" => {
                i += 1;
                let raw_mhz = slice
                    .get(i)
                    .ok_or_else(|| "missing value for --mhz".to_string())?;
                let parsed: f64 = raw_mhz
                    .parse()
                    .map_err(|e| format!("invalid --mhz {raw_mhz:?}: {e}"))?;
                if !parsed.is_finite() || !(10.0..=2000.0).contains(&parsed) {
                    return Err(format!(
                        "invalid --mhz {raw_mhz:?}: expected finite 1H frequency in 10.0..=2000.0 MHz"
                    ));
                }
                mhz = parsed;
                mhz_explicit = true;
            }
            "--predictor" => {
                i += 1;
                let raw = slice
                    .get(i)
                    .ok_or_else(|| "missing value for --predictor".to_string())?;
                predictor_mode = parse_predictor_mode(raw)?;
                predictor_explicit = true;
            }
            "--details" => {
                details = true;
            }
            "--json" => {
                json_mode = true;
            }
            "--hose-table" => {
                i += 1;
                hose_table_path =
                    Some(PathBuf::from(slice.get(i).ok_or_else(|| {
                        "missing path for --hose-table".to_string()
                    })?));
            }
            "--gnn-weights" => {
                i += 1;
                gnn_weights_path =
                    Some(PathBuf::from(slice.get(i).ok_or_else(|| {
                        "missing path for --gnn-weights".to_string()
                    })?));
            }
            "--scaffolds-table" => {
                i += 1;
                scaffolds_table_path =
                    Some(PathBuf::from(slice.get(i).ok_or_else(|| {
                        "missing path for --scaffolds-table".to_string()
                    })?));
            }
            "--build-hose" => {
                build_hose = true;
            }
            "--eval" => {
                eval_mode = true;
            }
            "--min-sphere" => {
                i += 1;
                let val: usize = slice
                    .get(i)
                    .ok_or_else(|| "missing integer for --min-sphere".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --min-sphere: {e}"))?;
                if val > 6 {
                    return Err(format!("--min-sphere {val} out of range 0..=6"));
                }
                min_sphere = val;
                min_sphere_explicit = true;
            }
            "--min-count" => {
                i += 1;
                let val: u16 = slice
                    .get(i)
                    .ok_or_else(|| "missing integer for --min-count".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --min-count: {e}"))?;
                if val == 0 {
                    return Err("--min-count must be >= 1".to_string());
                }
                min_count = val;
                min_count_explicit = true;
            }
            "--limit" => {
                i += 1;
                let val: usize = slice
                    .get(i)
                    .ok_or_else(|| "missing integer for --limit".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --limit: {e}"))?;
                if val == 0 {
                    return Err("--limit must be >= 1".to_string());
                }
                limit = Some(val);
            }
            other => return Err(format!("unknown chem flag {other:?}")),
        }
        i += 1;
    }

    if explicit_info && (build_hose || eval_mode) {
        return Err("'info' cannot be combined with --build-hose or --eval".to_string());
    }
    if build_hose && eval_mode {
        return Err("--build-hose and --eval cannot be combined in one invocation".to_string());
    }

    if build_hose {
        let mut rejected = Vec::new();
        if smiles_in.is_some() {
            rejected.push("--smiles");
        }
        if name_in.is_some() {
            rejected.push("--name");
        }
        if inchi_in.is_some() {
            rejected.push("--inchi");
        }
        if peptide_in.is_some() {
            rejected.push("--peptide");
        }
        if solvent_explicit {
            rejected.push("--solvent");
        }
        if mhz_explicit {
            rejected.push("--mhz");
        }
        if predictor_explicit {
            rejected.push("--predictor");
        }
        if details {
            rejected.push("--details");
        }
        if json_mode {
            rejected.push("--json");
        }
        if hose_table_path.is_some() {
            rejected.push("--hose-table");
        }
        if gnn_weights_path.is_some() {
            rejected.push("--gnn-weights");
        }
        if scaffolds_table_path.is_some() {
            rejected.push("--scaffolds-table");
        }
        if per_atom_out.is_some() {
            rejected.push("--per-atom-out");
        }
        if !rejected.is_empty() {
            return Err(format!(
                "--build-hose does not accept incompatible flag(s): {}",
                rejected.join(", ")
            ));
        }
        let sdf_path =
            input_file.ok_or_else(|| "--build-hose requires --in <nmrshiftdb2.sd>".to_string())?;
        let out_path =
            out_file.ok_or_else(|| "--build-hose requires --out <table.onmr>".to_string())?;
        return run_build_hose(&sdf_path, &out_path, min_sphere, min_count, limit);
    }

    if gnn_weights_path.is_some()
        && matches!(
            predictor_mode,
            NmrPredictorMode::HoseOnly | NmrPredictorMode::Additivity
        )
    {
        return Err(format!(
            "--gnn-weights cannot be used with --predictor {} (GNN is disabled in this mode)",
            predictor_mode.as_str()
        ));
    }
    if scaffolds_table_path.is_some()
        && matches!(
            predictor_mode,
            NmrPredictorMode::HoseOnly | NmrPredictorMode::Additivity
        )
    {
        return Err(format!(
            "--scaffolds-table cannot be used with --predictor {} (GNN is disabled in this mode)",
            predictor_mode.as_str()
        ));
    }
    if hose_table_path.is_some()
        && matches!(
            predictor_mode,
            NmrPredictorMode::GnnOnly | NmrPredictorMode::Additivity
        )
    {
        return Err(format!(
            "--hose-table cannot be used with --predictor {} (HOSE is disabled in this mode)",
            predictor_mode.as_str()
        ));
    }

    let custom_hose = match &hose_table_path {
        Some(p) => Some(load_hose_table(p)?),
        None => None,
    };
    let custom_gnn = match &gnn_weights_path {
        Some(p) => Some(load_gnn_weights(p)?),
        None => None,
    };
    let custom_scaffolds = match &scaffolds_table_path {
        Some(p) => Some(load_train_scaffolds(p)?),
        None => None,
    };

    if eval_mode {
        let mut rejected = Vec::new();
        if smiles_in.is_some() {
            rejected.push("--smiles");
        }
        if name_in.is_some() {
            rejected.push("--name");
        }
        if inchi_in.is_some() {
            rejected.push("--inchi");
        }
        if peptide_in.is_some() {
            rejected.push("--peptide");
        }
        if out_file.is_some() {
            rejected.push("--out");
        }
        if solvent_explicit {
            rejected.push("--solvent");
        }
        if mhz_explicit {
            rejected.push("--mhz");
        }
        if details {
            rejected.push("--details");
        }
        if json_mode {
            rejected.push("--json");
        }
        if min_sphere_explicit {
            rejected.push("--min-sphere");
        }
        if min_count_explicit {
            rejected.push("--min-count");
        }
        if !rejected.is_empty() {
            return Err(format!(
                "--eval does not accept incompatible flag(s): {}",
                rejected.join(", ")
            ));
        }
        let sdf_path =
            input_file.ok_or_else(|| "--eval requires --in <experimental.sd>".to_string())?;
        let opts = NmrPredictOptions {
            mode: predictor_mode,
            custom_hose: custom_hose.as_ref(),
            custom_gnn: custom_gnn.as_ref(),
        };
        return run_eval_sdf(
            &sdf_path,
            &opts,
            custom_scaffolds.as_ref(),
            limit,
            per_atom_out.as_deref(),
        );
    }

    {
        let mut rejected = Vec::new();
        if min_sphere_explicit {
            rejected.push("--min-sphere");
        }
        if min_count_explicit {
            rejected.push("--min-count");
        }
        if limit.is_some() {
            rejected.push("--limit");
        }
        if per_atom_out.is_some() {
            rejected.push("--per-atom-out");
        }
        if !rejected.is_empty() {
            return Err(format!(
                "incompatible flag(s) for structure/NMR report mode: {}",
                rejected.join(", ")
            ));
        }
    }

    let structure_inputs = usize::from(smiles_in.is_some())
        + usize::from(name_in.is_some())
        + usize::from(inchi_in.is_some())
        + usize::from(peptide_in.is_some())
        + usize::from(input_file.is_some());
    if structure_inputs > 1 {
        return Err(
            "specify only one structure input among --smiles, --name, --inchi, --peptide, or --input"
                .to_string(),
        );
    }

    let mut mol: Molecule = if let Some(smi) = smiles_in {
        let mut m = parse_smiles(&smi).map_err(|e| format!("SMILES error: {e}"))?;
        clean_2d(&mut m);
        m
    } else if let Some(nm) = name_in {
        if let Ok(amol) = iupac_name_to_mol(&nm) {
            let mut m = parse_smiles(&amol.to_smiles())
                .map_err(|e| format!("SMILES conversion error: {e}"))?;
            clean_2d(&mut m);
            m
        } else {
            let mut m = parse_condensed_formula(&nm)
                .map_err(|e| format!("unrecognized chemical name '{nm}': {e}"))?;
            clean_2d(&mut m);
            m
        }
    } else if let Some(inc) = inchi_in {
        let mut m = parse_inchi(&inc).map_err(|e| format!("InChI error: {e}"))?;
        clean_2d(&mut m);
        m
    } else if let Some(pep) = peptide_in {
        build_peptide_2d(&pep).map_err(|e| format!("peptide error: {e}"))?
    } else if let Some(inp) = &input_file {
        let ext = inp
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "mol" => {
                let txt =
                    fs::read_to_string(inp).map_err(|e| format!("read {}: {e}", inp.display()))?;
                read_mol(&txt).map_err(|e| format!("MOL error: {e}"))?
            }
            "sdf" | "sd" => {
                let txt =
                    fs::read_to_string(inp).map_err(|e| format!("read {}: {e}", inp.display()))?;
                let recs = read_sdf(&txt).map_err(|e| format!("SDF error: {e}"))?;
                recs.into_iter()
                    .next()
                    .ok_or("SDF file has no records")?
                    .molecule
            }
            "inchi" => {
                let txt =
                    fs::read_to_string(inp).map_err(|e| format!("read {}: {e}", inp.display()))?;
                let mut m = parse_inchi(txt.trim()).map_err(|e| format!("InChI error: {e}"))?;
                clean_2d(&mut m);
                m
            }
            "smi" | "smiles" => {
                let txt =
                    fs::read_to_string(inp).map_err(|e| format!("read {}: {e}", inp.display()))?;
                let tok = txt.split_whitespace().next().unwrap_or("");
                let mut m = parse_smiles(tok).map_err(|e| format!("SMILES error: {e}"))?;
                clean_2d(&mut m);
                m
            }
            other => {
                let shown = if other.is_empty() {
                    "<none>".to_string()
                } else {
                    format!(".{other}")
                };
                return Err(format!(
                    "unsupported structure file format '{shown}' (supported: .mol, .sdf, .sd, .inchi, .smi, .smiles)"
                ));
            }
        }
    } else {
        return Err(
            "chem requires --smiles <smi>, --name <name>, --inchi <inchi>, --peptide <seq>, or --input <file>"
                .to_string(),
        );
    };

    let _ = expand_abbreviations(&mut mol);
    let _ = kekulize(&mut mol);
    let amol = AnalytMol::from(&mol);
    let props = compute_phys_chem_props(&amol)?;
    let pin = mol_to_iupac_name(&amol).unwrap_or_else(|_| "(no systematic name)".to_string());
    let can_smi = write_canonical_smiles(&mol);
    let inchi = write_inchi(&mol);
    let inchikey = write_inchikey(&mol);
    let cip = perceive_cip(&mol);

    let pred_opts = NmrPredictOptions {
        mode: predictor_mode,
        custom_hose: custom_hose.as_ref(),
        custom_gnn: custom_gnn.as_ref(),
    };
    let (c13, h1) = try_predict_nmr_both_with_options_and_scaffolds(
        &amol,
        Some(&solvent),
        &pred_opts,
        custom_scaffolds.as_ref(),
    )?;

    let (h1_fb, h1_fb_labels) = collect_fallback_signals(&h1, predictor_mode);
    let (c13_fb, c13_fb_labels) = collect_fallback_signals(&c13, predictor_mode);

    let mut uncertainty_warnings: Vec<String> = Vec::new();
    if let Some(ref w) = h1.uncertainty_warning {
        uncertainty_warnings.push(w.clone());
    }
    if let Some(ref w) = c13.uncertainty_warning {
        uncertainty_warnings.push(w.clone());
    }
    let has_familiarity_data = h1.signals.iter().any(|s| s.familiarity.is_some())
        || c13.signals.iter().any(|s| s.familiarity.is_some());
    let has_unfamiliar_atoms = !uncertainty_warnings.is_empty();
    let (uncertainty_calibrated, uncertainty_label) = if has_unfamiliar_atoms {
        (
            false,
            "unfamiliar chemistry warning (uncertainty widened, not calibrated)",
        )
    } else if !has_familiarity_data {
        (false, "no familiarity check for 1H/13C (disabled)")
    } else {
        (true, "within training environment support")
    };

    #[derive(Serialize)]
    struct UnfamiliarSignalSummary {
        nucleus: &'static str,
        group_label: String,
        atoms: Vec<usize>,
        shift_ppm: f64,
        sd_ppm: f64,
        score: f64,
        support_r1: u32,
        support_r2: u32,
        sigma_multiplier: f64,
        reason: String,
    }
    let mut unfamiliar_signals: Vec<UnfamiliarSignalSummary> = Vec::new();
    for (nuc_str, pred) in [("1H", &h1), ("13C", &c13)] {
        for sig in &pred.signals {
            if let Some(ref f) = sig.familiarity {
                if !f.is_familiar {
                    unfamiliar_signals.push(UnfamiliarSignalSummary {
                        nucleus: nuc_str,
                        group_label: sig.group_label.clone(),
                        atoms: sig.atoms.clone(),
                        shift_ppm: sig.shift_ppm,
                        sd_ppm: sig.sd_ppm,
                        score: f.score,
                        support_r1: f.support_r1,
                        support_r2: f.support_r2,
                        sigma_multiplier: f.sigma_multiplier,
                        reason: f
                            .reason
                            .clone()
                            .unwrap_or_else(|| "unfamiliar environment".to_string()),
                    });
                }
            }
        }
    }

    let emit_json = json_mode
        || out_file
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));

    if emit_json {
        #[derive(Serialize)]
        struct ChemPhysPropsJson<'a> {
            formula: &'a str,
            molecular_weight: f64,
            monoisotopic_mass: f64,
            rdbe: f64,
            elemental_analysis_text: &'a str,
            clogp: f64,
            tpsa: f64,
            h_bond_donors: usize,
            h_bond_acceptors: usize,
            rotatable_bonds: usize,
            lipinski_ro5_pass: bool,
        }
        #[derive(Serialize)]
        struct ChemInfoJson<'a> {
            predictor: &'static str,
            iupac_name: &'a str,
            canonical_smiles: &'a str,
            inchi: &'a str,
            inchikey: &'a str,
            solvent: &'a str,
            mhz: f64,
            properties: ChemPhysPropsJson<'a>,
            uncertainty_calibrated: bool,
            uncertainty_label: &'static str,
            has_unfamiliar_atoms: bool,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            uncertainty_warnings: Vec<String>,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            unfamiliar_signals: Vec<UnfamiliarSignalSummary>,
            h1_acs: String,
            c13_acs: String,
            h1: &'a NmrPrediction,
            c13: &'a NmrPrediction,
        }
        let payload = ChemInfoJson {
            predictor: predictor_mode.as_str(),
            iupac_name: &pin,
            canonical_smiles: &can_smi,
            inchi: &inchi,
            inchikey: &inchikey,
            solvent: &solvent,
            mhz,
            properties: ChemPhysPropsJson {
                formula: &props.formula,
                molecular_weight: props.molecular_weight,
                monoisotopic_mass: props.monoisotopic_mass,
                rdbe: props.rdbe,
                elemental_analysis_text: &props.elemental_analysis_text,
                clogp: props.clogp,
                tpsa: props.tpsa,
                h_bond_donors: props.h_bond_donors,
                h_bond_acceptors: props.h_bond_acceptors,
                rotatable_bonds: props.rotatable_bonds,
                lipinski_ro5_pass: props.lipinski_ro5_pass,
            },
            uncertainty_calibrated,
            uncertainty_label,
            has_unfamiliar_atoms,
            uncertainty_warnings,
            unfamiliar_signals,
            h1_acs: h1.acs_text(mhz),
            c13_acs: c13.acs_text(mhz),
            h1: &h1,
            c13: &c13,
        };
        let rendered = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize chem JSON: {e}"))?;
        if let Some(ref out_p) = out_file {
            if out_p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                fs::write(out_p, format!("{rendered}\n")).map_err(|e| format!("{e}"))?;
                eprintln!("Exported -> {}", out_p.display());
                return Ok(());
            }
        }
        println!("{rendered}");
        if out_file.is_none() {
            return Ok(());
        }
    } else {
        println!("=== FERRIC Chemical Structure & 1D NMR Report ===");
        if h1_fb > 0 || c13_fb > 0 {
            println!(
                "Predictor:        {} [fallback: additivity on {}/{} 1H, {}/{} 13C signals]",
                predictor_mode.as_str(),
                h1_fb,
                h1.signals.len(),
                c13_fb,
                c13.signals.len()
            );
        } else {
            println!("Predictor:        {}", predictor_mode.as_str());
        }
        println!("IUPAC Name:       {pin}");
        println!("Canonical SMILES: {can_smi}");
        println!("Structure ID:     {inchi}");
        println!("Structure Hash:   {inchikey}");
        println!(
            "Formula:          {}  (MW: {:.2} g/mol, Exact Mass: {:.5} Da, RDBE: {:.1})",
            props.formula, props.molecular_weight, props.monoisotopic_mass, props.rdbe
        );
        println!("Composition:      {}", props.elemental_analysis_text);
        println!(
            "PhysChem:         cLogP={:.2}, TPSA={:.1} A^2, HBD={}, HBA={}, RotBonds={}, Lipinski Ro5={}",
            props.clogp,
            props.tpsa,
            props.h_bond_donors,
            props.h_bond_acceptors,
            props.rotatable_bonds,
            if props.lipinski_ro5_pass { "PASS" } else { "FAIL" }
        );
        if has_unfamiliar_atoms {
            println!("Uncertainty:      {uncertainty_label}");
        }
        if !cip.atoms.is_empty() || !cip.bonds.is_empty() {
            let mut tags = Vec::new();
            for (&idx, lbl) in &cip.atoms {
                tags.push(format!("atom {}={}", idx + 1, lbl.as_str()));
            }
            for (&idx, lbl) in &cip.bonds {
                tags.push(format!("bond {}={}", idx + 1, lbl.as_str()));
            }
            if !tags.is_empty() {
                println!("CIP Stereocenters: {}", tags.join(", "));
            }
        }
        println!("\n{}", h1.acs_text(mhz));
        if let Some(ref w) = h1.uncertainty_warning {
            println!("  WARNING: {w}");
        }
        if h1_fb > 0 {
            println!(
                "  [fallback: additivity] {}/{} 1H signal(s) not covered by {}: {}",
                h1_fb,
                h1.signals.len(),
                predictor_mode.as_str(),
                h1_fb_labels.join(", ")
            );
        }
        println!("{}", c13.acs_text(mhz));
        if let Some(ref w) = c13.uncertainty_warning {
            println!("  WARNING: {w}");
        }
        if c13_fb > 0 {
            println!(
                "  [fallback: additivity] {}/{} 13C signal(s) not covered by {}: {}",
                c13_fb,
                c13.signals.len(),
                predictor_mode.as_str(),
                c13_fb_labels.join(", ")
            );
        }

        if details {
            println!("\n--- 1H NMR Details (Source / Sphere / SD_ppm / Quality) ---");
            if h1_fb > 0 {
                println!(
                    "Note: {}/{} 1H signal(s) fell back to additivity ([fallback: additivity]).",
                    h1_fb,
                    h1.signals.len()
                );
            }
            println!("{}", h1.details_tsv());
            if let Some(ref w) = h1.uncertainty_warning {
                println!("WARNING: {w}");
            }
            println!("\n--- 13C NMR Details (Source / Sphere / SD_ppm / Quality) ---");
            if c13_fb > 0 {
                println!(
                    "Note: {}/{} 13C signal(s) fell back to additivity ([fallback: additivity]).",
                    c13_fb,
                    c13.signals.len()
                );
            }
            println!("{}", c13.details_tsv());
            if let Some(ref w) = c13.uncertainty_warning {
                println!("WARNING: {w}");
            }
        }
    }

    if let Some(out_p) = out_file {
        let ext = out_p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut doc = ChemDocument::new();
        doc.molecules.push(mol.clone());
        match ext.as_str() {
            "mol" => {
                let s = write_mol_v2000(&mol).map_err(|e| format!("{e}"))?;
                fs::write(&out_p, s).map_err(|e| format!("{e}"))?;
            }
            "sdf" => {
                let mut pmap = BTreeMap::new();
                pmap.insert("IUPAC_NAME".to_string(), pin);
                pmap.insert("FERRIC_STRUCT_HASH".to_string(), inchikey);
                let rec = SdfRecord {
                    molecule: mol,
                    properties: pmap,
                };
                fs::write(&out_p, write_sdf(&[rec])).map_err(|e| format!("{e}"))?;
            }
            "smi" => {
                fs::write(&out_p, format!("{can_smi}\n")).map_err(|e| format!("{e}"))?;
            }
            "inchi" => {
                fs::write(&out_p, format!("{inchi}\n")).map_err(|e| format!("{e}"))?;
            }
            "jdx" | "dx" => {
                let syn_opts = Synthesize1dOptions {
                    mhz_1h: mhz,
                    ..Synthesize1dOptions::default()
                };
                let spec = synthesize_1d_nmr(&h1, &syn_opts);
                fs::write(&out_p, write_jcamp_nmr(&spec, JcampCompression::Affn))
                    .map_err(|e| format!("{e}"))?;
            }
            "svg" => {
                let sc = RenderScene::from(&doc);
                let svg = render_scene_svg(&sc, &DocumentStyle::from_preset(JournalStyle::Acs1996));
                fs::write(&out_p, svg).map_err(|e| format!("{e}"))?;
            }
            "pdf" => {
                let sc = RenderScene::from(&doc);
                let pdf = render_scene_pdf(&sc, &DocumentStyle::from_preset(JournalStyle::Acs1996));
                fs::write(&out_p, pdf).map_err(|e| format!("{e}"))?;
            }
            "png" => {
                let sc = RenderScene::from(&doc);
                let png =
                    render_scene_png(&sc, &DocumentStyle::from_preset(JournalStyle::Acs1996), 2.0);
                fs::write(&out_p, png).map_err(|e| format!("{e}"))?;
            }
            other => {
                return Err(format!(
                    "unsupported --out extension .{other} (expected .mol, .sdf, .smi, .inchi, .jdx, .svg, .pdf, .png)"
                ))
            }
        }
        println!("\nExported -> {}", out_p.display());
    }
    Ok(())
}

fn load_hose_table(path: &Path) -> Result<OnmrTables, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read HOSE table {}: {e}", path.display()))?;
    OnmrTables::from_bytes(&bytes)
        .map_err(|e| format!("invalid ONMR table {}: {e}", path.display()))
}

fn load_gnn_weights(path: &Path) -> Result<NmrGnnEnsemble, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("failed to read GNN weights {}: {e}", path.display()))?;
    let bundle = NmrGnnEnsemble::from_bytes(&bytes)
        .map_err(|e| format!("invalid GNN weights {}: {e}", path.display()))?;
    if !bundle.weights_trained {
        return Err(format!(
            "refusing {}: {}",
            path.display(),
            NmrGnnError::UntrainedWeights
        ));
    }
    if let Some(ref v2) = bundle.v2 {
        v2.validate(true)
            .map_err(|e| format!("refusing {}: {e}", path.display()))?;
    } else {
        if bundle.c13.members.is_empty() {
            return Err(format!(
                "refusing {}: {}",
                path.display(),
                NmrGnnError::EmptyEnsemble("13C")
            ));
        }
        if bundle.h1.members.is_empty() {
            return Err(format!(
                "refusing {}: {}",
                path.display(),
                NmrGnnError::EmptyEnsemble("1H")
            ));
        }
    }
    Ok(bundle)
}

fn load_train_scaffolds(path: &Path) -> Result<TrainScaffoldTable, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("failed to read scaffold table {}: {e}", path.display()))?;
    TrainScaffoldTable::from_bytes(&bytes)
        .map_err(|e| format!("invalid scaffold table {}: {e}", path.display()))
}

// ============================================================================
// ONMR v2 HOSE Table Builder (--build-hose) & Experimental SDF Eval (--eval)
// ============================================================================

fn is_strict_engine_match(mode: NmrPredictorMode, source: ShiftSource) -> bool {
    match mode {
        NmrPredictorMode::HoseOnly => source == ShiftSource::Hose,
        NmrPredictorMode::GnnOnly => source == ShiftSource::Gnn,
        NmrPredictorMode::Additivity => source == ShiftSource::Additivity,
        NmrPredictorMode::Ensemble => !matches!(source, ShiftSource::Additivity),
    }
}

fn collect_fallback_signals(pred: &NmrPrediction, mode: NmrPredictorMode) -> (usize, Vec<String>) {
    let mut labels = Vec::new();
    for sig in &pred.signals {
        if !is_strict_engine_match(mode, sig.source) {
            let lbl = if pred.nucleus == NmrNucleus::C13 {
                format!(
                    "{} ({:.1} ppm, {})",
                    sig.group_label,
                    sig.shift_ppm,
                    sig.source.as_str()
                )
            } else {
                format!(
                    "{} ({:.2} ppm, {})",
                    sig.group_label,
                    sig.shift_ppm,
                    sig.source.as_str()
                )
            };
            labels.push(lbl);
        }
    }
    (labels.len(), labels)
}

#[derive(Default)]
struct SdfAuditStats {
    total_sdf_records: usize,
    parse_errors: usize,
    skipped_superatoms: usize,
    skipped_radicals: usize,
    skipped_unsupported_element: usize,
    skipped_disconnected: usize,
    skipped_size_out_of_range: usize,
    spectra_total_seen: usize,
    spectra_rejected_calculated: usize,
    spectra_rejected_no_assigned_shifts: usize,
    accepted_spectra: usize,
    accepted_records: usize,
}

#[derive(Default)]
struct HoseAccum {
    mean: f64,
    m2: f64,
    count: u32,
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
            // Sample variance with Bessel correction (n - 1).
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

struct ExperimentalSpectrumRecord {
    mol_id: String,
    inchikey: String,
    analyt: AnalytMol,
    features: NmrGraphFeatures,
    solvent_idx: usize,
    solvent_name: &'static str,
    raw_solvent: Option<String>,
    c13_targets: Vec<(usize, f64)>,
    h1_targets: Vec<(usize, f64)>,
}

fn run_build_hose(
    sdf_path: &Path,
    out_onmr: &Path,
    min_sphere: usize,
    min_count: u16,
    limit: Option<usize>,
) -> Result<(), String> {
    let mut c13_map: HashMap<u32, HoseAccum> = HashMap::new();
    let mut h1_map: HashMap<u32, HoseAccum> = HashMap::new();
    let mut solv_c13_map: HashMap<u32, HoseAccum> = HashMap::new();
    let mut solv_h1_map: HashMap<u32, HoseAccum> = HashMap::new();

    let mut stats = SdfAuditStats::default();
    process_sdf_stream(sdf_path, limit, &mut stats, |rec, st| {
        st.accepted_records += 1;
        let env = perceive_topological_env(&rec.analyt);
        let atom_hose_codes: Vec<Vec<String>> = (0..rec.features.num_atoms)
            .map(|hi| all_hose_codes(&env, hi))
            .collect();
        let known_solvent = rec.solvent_idx < 6;

        for &(hi, shift) in &rec.c13_targets {
            if let Some(codes) = atom_hose_codes.get(hi) {
                for code in codes.iter().take(7).skip(min_sphere) {
                    let h_base = fnv1a_code_hash(NmrNucleus::C13, code);
                    c13_map.entry(h_base).or_default().add(shift);
                    if known_solvent {
                        let skey = format!("{}|{code}", rec.solvent_name);
                        let h_solv = fnv1a_code_hash(NmrNucleus::C13, &skey);
                        solv_c13_map.entry(h_solv).or_default().add(shift);
                    }
                }
            }
        }

        for &(hi, shift) in &rec.h1_targets {
            if let Some(codes) = atom_hose_codes.get(hi) {
                for code in codes.iter().take(7).skip(min_sphere) {
                    let h_base = fnv1a_code_hash(NmrNucleus::H1, code);
                    h1_map.entry(h_base).or_default().add(shift);
                    if known_solvent {
                        let skey = format!("{}|{code}", rec.solvent_name);
                        let h_solv = fnv1a_code_hash(NmrNucleus::H1, &skey);
                        solv_h1_map.entry(h_solv).or_default().add(shift);
                    }
                }
            }
        }
        Ok(())
    })?;

    if stats.total_sdf_records == 0 {
        return Err(format!(
            "SDF file {} contains 0 records",
            sdf_path.display()
        ));
    }
    if stats.accepted_records == 0 {
        return Err(format!(
            "No valid experimental NMR spectra found in {} (sdf_records={}, parse_err={}, rejected_calc={}, no_shifts={})",
            sdf_path.display(),
            stats.total_sdf_records,
            stats.parse_errors,
            stats.spectra_rejected_calculated,
            stats.spectra_rejected_no_assigned_shifts,
        ));
    }

    let tables = OnmrTables {
        c13: finalize_onmr_table(c13_map, min_count as u32, 1.50),
        h1: finalize_onmr_table(h1_map, min_count as u32, 0.25),
        solvent_c13: Some(finalize_onmr_table(solv_c13_map, min_count as u32, 1.50)),
        solvent_h1: Some(finalize_onmr_table(solv_h1_map, min_count as u32, 0.25)),
    };

    if tables.c13.hashes.is_empty() && tables.h1.hashes.is_empty() {
        return Err(format!(
            "ONMR table build produced 0 entries after min_sphere={min_sphere}, min_count={min_count}"
        ));
    }

    let bytes = tables.to_bytes();
    let roundtrip = OnmrTables::from_bytes(&bytes)
        .map_err(|e| format!("ONMR v2 round-trip verification failed: {e}"))?;
    if roundtrip.c13.hashes.len() != tables.c13.hashes.len()
        || roundtrip.h1.hashes.len() != tables.h1.hashes.len()
        || roundtrip.solvent_c13.as_ref().map(|t| t.hashes.len())
            != tables.solvent_c13.as_ref().map(|t| t.hashes.len())
        || roundtrip.solvent_h1.as_ref().map(|t| t.hashes.len())
            != tables.solvent_h1.as_ref().map(|t| t.hashes.len())
    {
        return Err("ONMR v2 round-trip verification table count mismatch".to_string());
    }

    if let Some(parent) = out_onmr.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    fs::write(out_onmr, &bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_onmr.display()))?;

    println!(
        "Built ONMR v2 HOSE table ({} bytes, min_sphere={}, min_count={}) from {} experimental spectra ({} solvent groups, {} SDF records, {} calculated rejected) -> {}\n  Entries: c13={}, h1={}, solvent_c13={}, solvent_h1={}",
        bytes.len(),
        min_sphere,
        min_count,
        stats.accepted_spectra,
        stats.accepted_records,
        stats.total_sdf_records,
        stats.spectra_rejected_calculated,
        out_onmr.display(),
        tables.c13.hashes.len(),
        tables.h1.hashes.len(),
        tables.solvent_c13.as_ref().map_or(0, |t| t.hashes.len()),
        tables.solvent_h1.as_ref().map_or(0, |t| t.hashes.len()),
    );
    Ok(())
}

#[derive(Default)]
struct EvalBucket {
    n_total: usize,
    abs_errs: Vec<f64>,
    sq_errs: Vec<f64>,
    within_1s: usize,
    within_2s: usize,
}

impl EvalBucket {
    fn record_target(&mut self, y_true: f64, pred_opt: Option<(f64, f64)>) {
        self.n_total += 1;
        if let Some((y_pred, sd)) = pred_opt {
            if y_true.is_finite() && y_pred.is_finite() {
                let err = y_pred - y_true;
                let ae = err.abs();
                self.abs_errs.push(ae);
                self.sq_errs.push(err * err);
                let s = sd.max(1e-6);
                if ae <= s {
                    self.within_1s += 1;
                }
                if ae <= 2.0 * s {
                    self.within_2s += 1;
                }
            }
        }
    }

    fn format_row(&self, label: &str) -> String {
        let n_cov = self.abs_errs.len();
        if n_cov == 0 {
            return format!(
                "{label:<10} {:>7}/{:<7} {:>8} {:>8} {:>8} {:>7} {:>7}",
                0, self.n_total, "N/A", "N/A", "N/A", "N/A", "N/A"
            );
        }
        let nf = n_cov as f64;
        let mae = self.abs_errs.iter().sum::<f64>() / nf;
        let rmse = (self.sq_errs.iter().sum::<f64>() / nf).sqrt();
        let mut sorted = self.abs_errs.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let medae = if n_cov % 2 == 1 {
            sorted[n_cov / 2]
        } else {
            0.5 * (sorted[n_cov / 2 - 1] + sorted[n_cov / 2])
        };
        let cov1 = 100.0 * (self.within_1s as f64) / nf;
        let cov2 = 100.0 * (self.within_2s as f64) / nf;
        format!(
            "{label:<10} {:>7}/{:<7} {:>8.4} {:>8.4} {:>8.4} {:>6.2}% {:>6.2}%",
            n_cov, self.n_total, mae, rmse, medae, cov1, cov2
        )
    }
}

#[derive(Default)]
struct EvalSubsetStats {
    strict: EvalBucket,
    full: EvalBucket,
    n_ensemble: usize,
    n_gnn: usize,
    n_hose: usize,
    n_additivity: usize,
    n_missing: usize,
    n_fallback: usize,
}

impl EvalSubsetStats {
    fn record(
        &mut self,
        mode: NmrPredictorMode,
        y_true: f64,
        pred_opt: Option<(f64, f64, ShiftSource)>,
    ) -> bool {
        match pred_opt {
            Some((y_pred, sd, src)) if y_true.is_finite() && y_pred.is_finite() => {
                match src {
                    ShiftSource::Ensemble => self.n_ensemble += 1,
                    ShiftSource::Gnn => self.n_gnn += 1,
                    ShiftSource::Hose => self.n_hose += 1,
                    ShiftSource::Additivity => self.n_additivity += 1,
                }
                let is_strict = is_strict_engine_match(mode, src);
                if !is_strict {
                    self.n_fallback += 1;
                }
                self.full.record_target(y_true, Some((y_pred, sd)));
                self.strict
                    .record_target(y_true, is_strict.then_some((y_pred, sd)));
                is_strict
            }
            _ => {
                self.n_missing += 1;
                self.full.record_target(y_true, None);
                self.strict.record_target(y_true, None);
                false
            }
        }
    }

    fn format_sources_line(&self, label: &str) -> String {
        let tot = self.strict.n_total.max(1) as f64;
        format!(
            "Sources {:<8} total={}, ensemble={} ({:.2}%), gnn={} ({:.2}%), hose={} ({:.2}%), additivity={} ({:.2}%), missing={}, fallback={} ({:.2}%)",
            format!("{label}:"),
            self.strict.n_total,
            self.n_ensemble,
            100.0 * (self.n_ensemble as f64) / tot,
            self.n_gnn,
            100.0 * (self.n_gnn as f64) / tot,
            self.n_hose,
            100.0 * (self.n_hose as f64) / tot,
            self.n_additivity,
            100.0 * (self.n_additivity as f64) / tot,
            self.n_missing,
            self.n_fallback,
            100.0 * (self.n_fallback as f64) / tot,
        )
    }
}

#[derive(Serialize)]
struct PerAtomEvalRecord<'a> {
    mol_id: &'a str,
    inchikey: &'a str,
    atom_idx: usize,
    heavy_idx: usize,
    nucleus: &'a str,
    elem: &'a str,
    h_class: &'a str,
    true_ppm: f64,
    pred_ppm: Option<f64>,
    sd_ppm: Option<f64>,
    source: &'a str,
    covered: bool,
    solvent: &'a str,
}

enum PerAtomFormat {
    Tsv,
    Jsonl,
}

static PER_ATOM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn ensure_per_atom_out_distinct_from_input(out_path: &Path, in_path: &Path) -> Result<(), String> {
    let in_canon = fs::canonicalize(in_path)
        .map_err(|e| format!("failed to canonicalize --in {}: {e}", in_path.display()))?;
    if fs::metadata(out_path).is_ok_and(|m| m.is_dir()) {
        return Err(format!(
            "--per-atom-out {} is a directory, expected a file path",
            out_path.display()
        ));
    }
    if let Ok(out_canon) = fs::canonicalize(out_path) {
        if out_canon == in_canon {
            return Err(format!(
                "refusing --per-atom-out {}: resolves to the same file as --in {}",
                out_path.display(),
                in_path.display()
            ));
        }
    }
    #[cfg(unix)]
    if let (Ok(in_meta), Ok(out_meta)) = (fs::metadata(&in_canon), fs::metadata(out_path)) {
        if (in_meta.dev(), in_meta.ino()) == (out_meta.dev(), out_meta.ino()) {
            return Err(format!(
                "refusing --per-atom-out {}: shares device/inode with --in {}",
                out_path.display(),
                in_path.display()
            ));
        }
    }
    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if let (Ok(parent_canon), Some(fname)) = (fs::canonicalize(parent), out_path.file_name()) {
        let dest_canon = parent_canon.join(fname);
        if dest_canon == in_canon {
            return Err(format!(
                "refusing --per-atom-out {}: resolves to the same file as --in {}",
                out_path.display(),
                in_path.display()
            ));
        }
    }
    Ok(())
}

struct PerAtomWriter {
    writer: Option<BufWriter<File>>,
    tmp_path: PathBuf,
    dest_path: PathBuf,
    format: PerAtomFormat,
    rows_written: usize,
    committed: bool,
}

impl Drop for PerAtomWriter {
    fn drop(&mut self) {
        if !self.committed {
            self.writer.take();
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

impl PerAtomWriter {
    fn create(path: &Path, in_path: &Path) -> Result<Self, String> {
        ensure_per_atom_out_distinct_from_input(path, in_path)?;
        let parent_dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                fs::create_dir_all(p)
                    .map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
                p
            }
            _ => Path::new("."),
        };
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid --per-atom-out file name: {}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let format = if ext == "jsonl" || ext == "ndjson" {
            PerAtomFormat::Jsonl
        } else {
            PerAtomFormat::Tsv
        };
        let pid = std::process::id();
        let mut attempt = 0u64;
        let (file, tmp_path) = loop {
            let seq = PER_ATOM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = if attempt == 0 && seq == 0 {
                format!("{fname}.tmp.{pid}")
            } else {
                format!("{fname}.tmp.{pid}.{seq}")
            };
            let candidate = parent_dir.join(tmp_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(f) => break (f, candidate),
                Err(e) if e.kind() == ErrorKind::AlreadyExists && attempt < 64 => {
                    attempt += 1;
                    continue;
                }
                Err(e) => {
                    return Err(format!(
                        "failed to create temp file for --per-atom-out {}: {e}",
                        candidate.display()
                    ));
                }
            }
        };
        let mut paw = Self {
            writer: Some(BufWriter::new(file)),
            tmp_path,
            dest_path: path.to_path_buf(),
            format,
            rows_written: 0,
            committed: false,
        };
        if matches!(paw.format, PerAtomFormat::Tsv) {
            paw.writer
                .as_mut()
                .expect("writer present")
                .write_all(
                    b"mol_id\tinchikey\tatom_idx\theavy_idx\tnucleus\telem\th_class\ttrue_ppm\tpred_ppm\tsd_ppm\tsource\tcovered\tsolvent\n",
                )
                .map_err(|e| format!("write per-atom header failed: {e}"))?;
        }
        Ok(paw)
    }

    fn write_row(&mut self, rec: &PerAtomEvalRecord<'_>) -> Result<(), String> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| "per-atom writer already closed".to_string())?;
        match self.format {
            PerAtomFormat::Jsonl => {
                serde_json::to_writer(&mut *writer, rec)
                    .map_err(|e| format!("write per-atom JSONL failed: {e}"))?;
                writer
                    .write_all(b"\n")
                    .map_err(|e| format!("write per-atom JSONL newline failed: {e}"))?;
            }
            PerAtomFormat::Tsv => {
                let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
                let pred_str = rec.pred_ppm.map(|v| format!("{v:.6}")).unwrap_or_default();
                let sd_str = rec.sd_ppm.map(|v| format!("{v:.6}")).unwrap_or_default();
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}\t{}",
                    clean(rec.mol_id),
                    clean(rec.inchikey),
                    rec.atom_idx,
                    rec.heavy_idx,
                    rec.nucleus,
                    rec.elem,
                    rec.h_class,
                    rec.true_ppm,
                    pred_str,
                    sd_str,
                    rec.source,
                    rec.covered,
                    clean(rec.solvent)
                )
                .map_err(|e| format!("write per-atom TSV failed: {e}"))?;
            }
        }
        self.rows_written += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<usize, String> {
        if let Some(mut w) = self.writer.take() {
            w.flush()
                .map_err(|e| format!("flush --per-atom-out failed: {e}"))?;
        }
        fs::rename(&self.tmp_path, &self.dest_path).map_err(|e| {
            format!(
                "atomic rename {} -> {} failed: {e}",
                self.tmp_path.display(),
                self.dest_path.display()
            )
        })?;
        self.committed = true;
        Ok(self.rows_written)
    }
}

fn run_eval_sdf(
    sdf_path: &Path,
    opts: &NmrPredictOptions<'_>,
    custom_scaffolds: Option<&TrainScaffoldTable>,
    limit: Option<usize>,
    per_atom_out: Option<&Path>,
) -> Result<(), String> {
    let mut stats = SdfAuditStats::default();
    let mut s_c13 = EvalSubsetStats::default();
    let mut s_all_1h = EvalSubsetStats::default();
    let mut s_ch_1h = EvalSubsetStats::default();
    let mut s_xh_1h = EvalSubsetStats::default();
    let mut atom_writer = match per_atom_out {
        Some(p) => Some(PerAtomWriter::create(p, sdf_path)?),
        None => None,
    };

    process_sdf_stream(sdf_path, limit, &mut stats, |rec, st| {
        st.accepted_records += 1;
        let solv_opt = rec
            .raw_solvent
            .as_deref()
            .or_else(|| (rec.solvent_idx < 6).then_some(rec.solvent_name));
        let tsv_solvent = rec
            .raw_solvent
            .as_deref()
            .filter(|s| rec.solvent_idx == 6 && !solvent_to_physics(Some(s)).solvent_missing)
            .map(|s| solvent_to_physics(Some(s)).canonical_key)
            .unwrap_or(rec.solvent_name);

        let (pred_c_opt, pred_h_opt) = if !rec.c13_targets.is_empty() && !rec.h1_targets.is_empty()
        {
            let (pred_c, pred_h) = try_predict_nmr_both_with_options_and_scaffolds(
                &rec.analyt,
                solv_opt,
                opts,
                custom_scaffolds,
            )?;
            (Some(pred_c), Some(pred_h))
        } else if !rec.c13_targets.is_empty() {
            (
                Some(try_predict_nmr_with_options_and_scaffolds(
                    &rec.analyt,
                    NmrNucleus::C13,
                    solv_opt,
                    opts,
                    custom_scaffolds,
                )?),
                None,
            )
        } else if !rec.h1_targets.is_empty() {
            (
                None,
                Some(try_predict_nmr_with_options_and_scaffolds(
                    &rec.analyt,
                    NmrNucleus::H1,
                    solv_opt,
                    opts,
                    custom_scaffolds,
                )?),
            )
        } else {
            (None, None)
        };

        if let Some(pred_c) = pred_c_opt.as_ref() {
            let mut atom_map: HashMap<usize, (f64, f64, ShiftSource)> = HashMap::new();
            for sig in &pred_c.signals {
                for &ai in &sig.atoms {
                    atom_map.insert(ai, (sig.shift_ppm, sig.sd_ppm, sig.source));
                }
            }
            for &(hi, y_true) in &rec.c13_targets {
                let orig = rec.features.from_mol[hi];
                let pred = atom_map.get(&orig).copied();
                let covered = s_c13.record(opts.mode, y_true, pred);
                if let Some(w) = atom_writer.as_mut() {
                    let (pred_ppm, sd_ppm, source) = match pred {
                        Some((p, sd, src)) if p.is_finite() => (Some(p), Some(sd), src.as_str()),
                        _ => (None, None, "missing"),
                    };
                    w.write_row(&PerAtomEvalRecord {
                        mol_id: &rec.mol_id,
                        inchikey: &rec.inchikey,
                        atom_idx: orig,
                        heavy_idx: hi,
                        nucleus: "13C",
                        elem: &rec.features.heavy_elements[hi],
                        h_class: "C",
                        true_ppm: y_true,
                        pred_ppm,
                        sd_ppm,
                        source,
                        covered,
                        solvent: tsv_solvent,
                    })?;
                }
            }
        }

        if let Some(pred_h) = pred_h_opt.as_ref() {
            let mut atom_map: HashMap<usize, (f64, f64, ShiftSource)> = HashMap::new();
            for sig in &pred_h.signals {
                for &ai in &sig.atoms {
                    atom_map.insert(ai, (sig.shift_ppm, sig.sd_ppm, sig.source));
                }
            }
            for &(hi, y_true) in &rec.h1_targets {
                let orig = rec.features.from_mol[hi];
                let pred = atom_map.get(&orig).copied();
                let covered = s_all_1h.record(opts.mode, y_true, pred);
                let elem = rec.features.heavy_elements[hi].as_str();
                let h_class = if elem == "C" {
                    s_ch_1h.record(opts.mode, y_true, pred);
                    "C-H"
                } else {
                    s_xh_1h.record(opts.mode, y_true, pred);
                    "X-H"
                };
                if let Some(w) = atom_writer.as_mut() {
                    let (pred_ppm, sd_ppm, source) = match pred {
                        Some((p, sd, src)) if p.is_finite() => (Some(p), Some(sd), src.as_str()),
                        _ => (None, None, "missing"),
                    };
                    w.write_row(&PerAtomEvalRecord {
                        mol_id: &rec.mol_id,
                        inchikey: &rec.inchikey,
                        atom_idx: orig,
                        heavy_idx: hi,
                        nucleus: "1H",
                        elem,
                        h_class,
                        true_ppm: y_true,
                        pred_ppm,
                        sd_ppm,
                        source,
                        covered,
                        solvent: tsv_solvent,
                    })?;
                }
            }
        }
        Ok(())
    })?;

    if stats.total_sdf_records == 0 {
        return Err(format!(
            "SDF file {} contains 0 records",
            sdf_path.display()
        ));
    }
    if stats.accepted_records == 0 || (s_c13.strict.n_total == 0 && s_all_1h.strict.n_total == 0) {
        return Err(format!(
            "No valid experimental NMR targets evaluated in {} (sdf_records={}, parse_err={}, rejected_calc={}, no_shifts={})",
            sdf_path.display(),
            stats.total_sdf_records,
            stats.parse_errors,
            stats.spectra_rejected_calculated,
            stats.spectra_rejected_no_assigned_shifts,
        ));
    }

    let written_rows = match atom_writer {
        Some(w) => Some(w.finish()?),
        None => None,
    };

    println!(
        "=== FERRIC Experimental SDF Evaluation ({}) ===",
        opts.mode.as_str()
    );
    println!("Input SDF:        {}", sdf_path.display());
    println!(
        "Audit:            sdf_records={}, solvent_groups={}, accepted_spectra={}, parse_err={}, rejected_calculated={}, no_shifts={}",
        stats.total_sdf_records,
        stats.accepted_records,
        stats.accepted_spectra,
        stats.parse_errors,
        stats.spectra_rejected_calculated,
        stats.spectra_rejected_no_assigned_shifts
    );
    println!(
        "--- Strict Covered Metrics (requested predictor: {}) ---",
        opts.mode.as_str()
    );
    println!(
        "{:<10} {:>15} {:>8} {:>8} {:>8} {:>7} {:>7}",
        "Subset", "Covered/Total", "MAE", "RMSE", "MedAE", "1σ", "2σ"
    );
    println!("{}", s_c13.strict.format_row("13C"));
    println!("{}", s_all_1h.strict.format_row("ALL_1H"));
    println!("{}", s_ch_1h.strict.format_row("1H C-H"));
    println!("{}", s_xh_1h.strict.format_row("1H X-H"));

    println!("{}", s_c13.format_sources_line("13C"));
    println!("{}", s_all_1h.format_sources_line("ALL_1H"));

    let any_fallbacks = s_c13.n_fallback > 0 || s_all_1h.n_fallback > 0;
    if any_fallbacks {
        println!("--- Full-Set Metrics (including fallback predictions) ---");
        println!(
            "{:<10} {:>15} {:>8} {:>8} {:>8} {:>7} {:>7}",
            "Subset", "Covered/Total", "MAE", "RMSE", "MedAE", "1σ", "2σ"
        );
        println!("{}", s_c13.full.format_row("13C"));
        println!("{}", s_all_1h.full.format_row("ALL_1H"));
        println!("{}", s_ch_1h.full.format_row("1H C-H"));
        println!("{}", s_xh_1h.full.format_row("1H X-H"));
    }

    if let (Some(p), Some(n)) = (per_atom_out, written_rows) {
        println!("Per-atom export:  {} ({n} rows)", p.display());
    }
    Ok(())
}

fn process_sdf_stream<F>(
    sdf_path: &Path,
    limit: Option<usize>,
    stats: &mut SdfAuditStats,
    mut on_record: F,
) -> Result<(), String>
where
    F: FnMut(ExperimentalSpectrumRecord, &mut SdfAuditStats) -> Result<(), String>,
{
    let file =
        File::open(sdf_path).map_err(|e| format!("failed to open {}: {e}", sdf_path.display()))?;
    let mut reader = BufReader::new(file);
    let mut raw_block = String::new();
    let mut buf: Vec<u8> = Vec::new();

    loop {
        buf.clear();
        let n_read = reader
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("SDF read_until failed: {e}"))?;
        let at_eof = n_read == 0;
        let line = String::from_utf8_lossy(&buf);
        let is_delim = !at_eof && line.trim() == "$$$$";

        if is_delim || at_eof {
            if !raw_block.trim().is_empty() {
                stats.total_sdf_records += 1;
                let normalized = normalize_sdf_record_block(&raw_block);
                let sdf_input = format!("\n{normalized}\n$$$$\n");
                match read_sdf(&sdf_input) {
                    Ok(mut parsed) if !parsed.is_empty() => {
                        let rec = parsed.remove(0);
                        let processed = process_single_sdf_record(&rec, stats);
                        for item in processed {
                            on_record(item, stats)?;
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

fn parse_indexed_property(raw: &str) -> (Option<String>, BTreeMap<usize, String>) {
    let bytes = raw.as_bytes();
    let mut markers: Vec<(usize, usize, usize)> = Vec::new();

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

fn extract_sdf_inchikey(rec: &SdfRecord) -> String {
    for key in ["INChI key", "InChIKey", "INCHIKEY", "InChI key"] {
        if let Some(val) = rec.properties.get(key) {
            let trimmed = val.trim();
            if trimmed.is_char_boundary(14)
                && trimmed
                    .get(..14)
                    .is_some_and(|prefix| prefix.bytes().all(|b| b.is_ascii_uppercase()))
            {
                return trimmed.to_ascii_uppercase();
            }
        }
    }
    write_inchikey(&rec.molecule)
}

fn process_single_sdf_record(
    rec: &SdfRecord,
    stats: &mut SdfAuditStats,
) -> Vec<ExperimentalSpectrumRecord> {
    let mol_raw = &rec.molecule;
    if mol_raw.atoms.iter().any(|a| a.superatom_label.is_some()) {
        stats.skipped_superatoms += 1;
        return Vec::new();
    }
    if mol_raw.atoms.iter().any(|a| a.radical != Radical::None) {
        stats.skipped_radicals += 1;
        return Vec::new();
    }

    for a in &mol_raw.atoms {
        let z = if a.z > 0 {
            a.z
        } else {
            atomic_number_from_symbol(&a.symbol).unwrap_or(0)
        };
        if z == 0 || is_metal_element(&a.symbol) {
            stats.skipped_unsupported_element += 1;
            return Vec::new();
        }
    }

    let analyt = AnalytMol::from(mol_raw);
    let features_base = match try_extract_nmr_graph_features(&analyt, None) {
        Ok(f) => f,
        Err(_) => {
            stats.skipped_size_out_of_range += 1;
            return Vec::new();
        }
    };

    // `try_extract_nmr_graph_features` enforces `MAX_ATOMS` (512) and `MAX_BONDS` (2048);
    // do not apply a tighter heavy-atom ceiling in `ferric chem --eval` / `--build-hose`.
    if features_base.num_atoms == 0 || features_base.num_atoms > MAX_ATOMS {
        stats.skipped_size_out_of_range += 1;
        return Vec::new();
    }

    for el in &features_base.heavy_elements {
        if is_metal_element(el)
            || !matches!(
                el.as_str(),
                "C" | "N" | "O" | "F" | "P" | "S" | "Cl" | "Br" | "I" | "Si" | "B" | "Se" | "As"
            )
        {
            stats.skipped_unsupported_element += 1;
            return Vec::new();
        }
    }
    if !is_connected_heavy_graph(features_base.num_atoms, &features_base.edge_index)
        || !is_connected_full_mol(&analyt)
    {
        stats.skipped_disconnected += 1;
        return Vec::new();
    }

    let mut all_calc = false;
    let mut calc_spec_indices: HashSet<usize> = HashSet::new();
    for (k, v) in &rec.properties {
        let kt = k.trim();
        let prefix = kt.trim_end_matches(|c: char| c.is_ascii_digit() || c.is_ascii_whitespace());
        let base_key = prefix.to_ascii_lowercase();
        if CALC_PROP_KEYS.contains(&base_key.as_str()) {
            let suffix = kt[prefix.len()..].trim();
            let key_spec_idx = suffix.parse::<usize>().ok();
            let (unindexed, indexed) = parse_indexed_property(v);
            if !indexed.is_empty() {
                for &spec_idx in indexed.keys() {
                    calc_spec_indices.insert(spec_idx);
                }
            } else if unindexed.is_some() {
                if let Some(si) = key_spec_idx {
                    calc_spec_indices.insert(si);
                } else {
                    all_calc = true;
                }
            }
        }
    }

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

    let mut c13_spectra: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut h1_spectra: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut seen_spec_indices: BTreeSet<usize> = BTreeSet::new();

    for (k, v) in &rec.properties {
        let kt = k.trim();
        if kt == "Spectrum 13C" {
            seen_spec_indices.insert(0);
            let parsed = parse_spectrum_signals(v, &analyt, &features_base, true);
            if !parsed.is_empty() {
                c13_spectra.insert(0, parsed);
            }
        } else if let Some(rest) = kt.strip_prefix("Spectrum 13C ") {
            if let Ok(si) = rest.trim().parse::<usize>() {
                seen_spec_indices.insert(si);
                let parsed = parse_spectrum_signals(v, &analyt, &features_base, true);
                if !parsed.is_empty() {
                    c13_spectra.insert(si, parsed);
                }
            }
        } else if kt == "Spectrum 1H" {
            seen_spec_indices.insert(0);
            let parsed = parse_spectrum_signals(v, &analyt, &features_base, false);
            if !parsed.is_empty() {
                h1_spectra.insert(0, parsed);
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

    struct SolvBucket {
        raw_solvent: Option<String>,
        c13_accum: BTreeMap<usize, Vec<f64>>,
        h1_accum: BTreeMap<usize, Vec<f64>>,
    }
    let mut by_solvent: BTreeMap<(usize, String), SolvBucket> = BTreeMap::new();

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
        let solv_idx = solvent_to_index(solv_str);
        let raw_clean = solv_str
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let bucket_key = if solv_idx < 6 {
            (solv_idx, String::new())
        } else {
            let phys = solvent_to_physics(solv_str);
            if phys.solvent_missing {
                (6, String::new())
            } else {
                (6, phys.canonical_key.to_string())
            }
        };

        let c13_list = c13_spectra.get(&spec_idx);
        let h1_list = h1_spectra.get(&spec_idx);
        if c13_list.is_none_or(|v| v.is_empty()) && h1_list.is_none_or(|v| v.is_empty()) {
            stats.spectra_rejected_no_assigned_shifts += 1;
            continue;
        }
        stats.accepted_spectra += 1;

        let bucket = by_solvent.entry(bucket_key).or_insert_with(|| SolvBucket {
            raw_solvent: raw_clean.clone(),
            c13_accum: BTreeMap::new(),
            h1_accum: BTreeMap::new(),
        });
        if bucket.raw_solvent.is_none() {
            bucket.raw_solvent = raw_clean;
        }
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
        return Vec::new();
    }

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
    let inchikey = extract_sdf_inchikey(rec);

    let mut out = Vec::with_capacity(by_solvent.len());
    for ((solv_idx, _), bucket) in by_solvent {
        let solv_name = solvent_name_from_index(solv_idx);
        let c13_targets: Vec<(usize, f64)> = bucket
            .c13_accum
            .into_iter()
            .map(|(hi, vals)| (hi, vals.iter().sum::<f64>() / vals.len() as f64))
            .collect();
        let h1_targets: Vec<(usize, f64)> = bucket
            .h1_accum
            .into_iter()
            .map(|(hi, vals)| (hi, vals.iter().sum::<f64>() / vals.len() as f64))
            .collect();

        if c13_targets.is_empty() && h1_targets.is_empty() {
            continue;
        }

        out.push(ExperimentalSpectrumRecord {
            mol_id: mol_id.clone(),
            inchikey: inchikey.clone(),
            analyt: analyt.clone(),
            features: features_base.clone(),
            solvent_idx: solv_idx,
            solvent_name: solv_name,
            raw_solvent: bucket.raw_solvent,
            c13_targets,
            h1_targets,
        });
    }
    out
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
