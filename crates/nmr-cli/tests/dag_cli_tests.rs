//! End-to-end CLI integration tests for `ferric dag` (`preset`, `validate`, `compile`, `run`),
//! covering real `nmr-core` stage execution, content-addressed cache persistence, and fail-closed
//! manifest integrity rejection (`T22.11` / `22.11:P1-1` / `22.11:P1-3`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::workflow_dag::{
    compile_dag_manifest, dag_to_json, manifest_to_json, preset_backbone_assignment_dag, DagEdge,
    DagNode, NodeKind, WorkflowDag, SIMULATION_DEMO_PROVENANCE_TAG,
};
use serde_json::Value;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ferric_dag_cli_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

fn ubiquitin_star_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/fixtures/synthetic_ubiquitin.str")
}

fn gb1_star_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/fixtures/gb1_bmr7280_shifts.str")
}

#[test]
fn test_ferric_dag_cli_help_preset_validate_compile_and_real_backbone_run_with_cache() {
    let tmp = ScopedTempDir::new("backbone_e2e");

    // 1. Top-level usage & `ferric dag --help`
    let top = Command::new(ferric_bin())
        .arg("--help")
        .output()
        .expect("run ferric --help");
    assert!(top.status.success());
    assert!(String::from_utf8_lossy(&top.stdout).contains("ferric dag"));

    let help = Command::new(ferric_bin())
        .args(["dag", "--help"])
        .output()
        .expect("run ferric dag --help");
    assert!(help.status.success());

    // 2. `ferric dag preset backbone -o dag.json`
    let dag_path = tmp.path.join("backbone_dag.json");
    let preset_out = Command::new(ferric_bin())
        .args([
            "dag",
            "preset",
            "backbone",
            "-o",
            &dag_path.to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag preset");
    assert!(
        preset_out.status.success(),
        "preset failed: {}",
        String::from_utf8_lossy(&preset_out.stderr)
    );
    assert!(dag_path.is_file());

    // 3. `ferric dag validate --in dag.json --json`
    let val_out = Command::new(ferric_bin())
        .args([
            "dag",
            "validate",
            "--in",
            &dag_path.to_string_lossy(),
            "--json",
        ])
        .output()
        .expect("run ferric dag validate");
    assert!(
        val_out.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val_out.stderr)
    );
    let val_json: Value =
        serde_json::from_slice(&val_out.stdout).expect("parse validate JSON output");
    assert_eq!(val_json["valid"], Value::Bool(true));
    assert_eq!(val_json["node_count"], Value::from(5));

    // 4. `ferric dag compile --in dag.json -o manifest.json`
    let manifest_path = tmp.path.join("backbone_manifest.json");
    let comp_out = Command::new(ferric_bin())
        .args([
            "dag",
            "compile",
            "--in",
            &dag_path.to_string_lossy(),
            "-o",
            &manifest_path.to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag compile");
    assert!(
        comp_out.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&comp_out.stderr)
    );
    let manifest_json: Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).expect("read compiled manifest"))
            .expect("parse compiled manifest");
    assert_eq!(manifest_json["schema"], Value::from("ferric-dag-v1"));

    // 5a. Running with `--star` alone (no `--peaks`, no `--demo`) MUST fail closed
    let silent_sim = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--star",
            &ubiquitin_star_path().to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag run without --demo or --peaks");
    assert!(
        !silent_sim.status.success(),
        "ProcessFidNus must fail closed when given only --star without --demo"
    );
    assert!(
        String::from_utf8_lossy(&silent_sim.stderr).contains("allow_simulation_demo"),
        "expected allow_simulation_demo error in stderr, got: {}",
        String::from_utf8_lossy(&silent_sim.stderr)
    );

    // 5b. Real `ferric dag run` on synthetic_ubiquitin.str with explicit `--demo` + persistent cache
    let out_dir = tmp.path.join("out_real");
    let cache_path = tmp.path.join("dag_cache.json");
    let trace1_path = tmp.path.join("trace1.json");
    let run1 = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--star",
            &ubiquitin_star_path().to_string_lossy(),
            "--demo",
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
            "--runs",
            "4",
            "--steps",
            "250",
            "--json-out",
            &trace1_path.to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag run #1");
    assert!(
        run1.status.success(),
        "real dag run failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    let trace1: Value =
        serde_json::from_str(&fs::read_to_string(&trace1_path).expect("read trace1"))
            .expect("parse trace1 JSON");
    assert_eq!(trace1["executed_count"], Value::from(5));
    assert_eq!(trace1["cache_hit_count"], Value::from(0));
    assert_eq!(trace1["metrics"]["n_residues"], Value::from(76));
    assert!(
        trace1["metrics"]["n_assigned"].as_u64().unwrap_or(0) > 10,
        "expected real assigned residues > 10, got {}",
        trace1["metrics"]
    );
    let nef_file = out_dir.join("reports/backbone_assignments.nef");
    assert!(nef_file.is_file(), "missing real NEF output");
    let nef_text = fs::read_to_string(&nef_file).expect("read NEF output");
    assert!(nef_text.contains("data_nef_"));
    assert!(nef_text.contains(SIMULATION_DEMO_PROVENANCE_TAG));
    let html_file = out_dir.join("reports/backbone_assignments.nef.report.html");
    assert!(html_file.is_file());
    let html_text = fs::read_to_string(&html_file).expect("read HTML output");
    assert!(html_text.contains(SIMULATION_DEMO_PROVENANCE_TAG));
    assert!(out_dir.join("dag_trace.json").is_file());

    // 6. Second `ferric dag run` with identical inputs & same cache -> 0 executed, 5 cache hits
    //    AND still restores & emits byte-identical NEF + HTML to a fresh `--out-dir`!
    let out_dir2 = tmp.path.join("out_cached");
    let trace2_path = tmp.path.join("trace2.json");
    let run2 = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--star",
            &ubiquitin_star_path().to_string_lossy(),
            "--demo",
            "--out-dir",
            &out_dir2.to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
            "--runs",
            "4",
            "--steps",
            "250",
            "--json-out",
            &trace2_path.to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag run #2");
    assert!(
        run2.status.success(),
        "cached dag run failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let trace2: Value =
        serde_json::from_str(&fs::read_to_string(&trace2_path).expect("read trace2"))
            .expect("parse trace2 JSON");
    assert_eq!(trace2["executed_count"], Value::from(0));
    assert_eq!(trace2["cache_hit_count"], Value::from(5));
    assert_eq!(
        fs::read_to_string(out_dir2.join("reports/backbone_assignments.nef"))
            .expect("read cached NEF"),
        nef_text
    );
    assert_eq!(
        fs::read_to_string(out_dir2.join("reports/backbone_assignments.nef.report.html"))
            .expect("read cached HTML"),
        html_text
    );
}

#[test]
fn test_ferric_dag_cli_metabolomics_demo_and_fail_closed_integrity_rejection() {
    let tmp = ScopedTempDir::new("metab_and_security");

    // 1. Metabolomics preset real execution via `--demo`
    let metab_dag = tmp.path.join("metab_dag.json");
    let p = Command::new(ferric_bin())
        .args([
            "dag",
            "preset",
            "metabolomics",
            "-o",
            &metab_dag.to_string_lossy(),
        ])
        .output()
        .expect("preset metabolomics");
    assert!(p.status.success());

    let metab_out = tmp.path.join("metab_out");
    let metab_trace = tmp.path.join("metab_trace.json");
    let r = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &metab_dag.to_string_lossy(),
            "--demo",
            "--out-dir",
            &metab_out.to_string_lossy(),
            "--json-out",
            &metab_trace.to_string_lossy(),
        ])
        .output()
        .expect("run metabolomics dag");
    assert!(
        r.status.success(),
        "metabolomics dag run failed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let mt: Value =
        serde_json::from_str(&fs::read_to_string(&metab_trace).expect("read metab_trace"))
            .expect("parse metab_trace");
    assert_eq!(mt["executed_count"], Value::from(4));
    assert!(mt["metrics"]["n_samples"].as_u64().unwrap_or(0) >= 8);
    assert!(mt["metrics"]["n_buckets"].as_u64().unwrap_or(0) > 10);

    // 2. Fail-closed on missing data without --demo / --dry-run
    let missing_data = Command::new(ferric_bin())
        .args(["dag", "run", "--in", &metab_dag.to_string_lossy()])
        .output()
        .expect("run without data");
    assert!(
        !missing_data.status.success(),
        "must fail closed when no input data and neither --demo nor --dry-run is set"
    );

    // 3. Claude's exact forged manifest probe via CLI (`reversed nodes` + `node_sha256 = "forged"`)
    let mut forged = compile_dag_manifest(&preset_backbone_assignment_dag()).expect("compile");
    forged.nodes.reverse();
    for node in &mut forged.nodes {
        node.node_sha256 = "forged".to_string();
    }
    let forged_path = tmp.path.join("forged_manifest.json");
    fs::write(
        &forged_path,
        manifest_to_json(&forged).expect("serialize forged"),
    )
    .expect("write forged manifest");

    let forged_dry = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &forged_path.to_string_lossy(),
            "--dry-run",
        ])
        .output()
        .expect("run forged manifest dry-run");
    assert!(
        !forged_dry.status.success(),
        "CLI must reject forged manifest fail-closed"
    );
    let stderr = String::from_utf8_lossy(&forged_dry.stderr);
    assert!(
        stderr.contains("Manifest integrity mismatch"),
        "expected integrity mismatch error in stderr, got: {stderr}"
    );

    // 4. Invalid DAG (port type mismatch) rejected by `ferric dag validate`
    let bad_dag = WorkflowDag {
        name: "Bad".to_string(),
        description: String::new(),
        nodes: vec![
            DagNode::new("ingest", NodeKind::IngestBrukerVarian, "Ingest"),
            DagNode::new("chem", NodeKind::MetabolomicsChemometrics, "Chem"),
        ],
        edges: vec![DagEdge::new("ingest", "raw_fid", "chem", "spectrum_1d")],
    };
    let bad_path = tmp.path.join("bad_dag.json");
    fs::write(&bad_path, dag_to_json(&bad_dag).expect("serialize bad dag")).expect("write bad dag");
    let bad_val = Command::new(ferric_bin())
        .args(["dag", "validate", "--in", &bad_path.to_string_lossy()])
        .output()
        .expect("validate bad dag");
    assert!(!bad_val.status.success());
}

#[test]
fn test_cli_p1_4_cache_probes_non_executable_stage_and_p2_3_symlink_rejection() {
    let tmp = ScopedTempDir::new("p1_4_and_p2_3");
    let manifest = compile_dag_manifest(&preset_backbone_assignment_dag()).expect("compile");
    let manifest_path = tmp.path.join("manifest.json");
    fs::write(
        &manifest_path,
        manifest_to_json(&manifest).expect("serialize manifest"),
    )
    .expect("write manifest");
    let cache_path = tmp.path.join("shared_cache.json");

    // Probe (b): `--dry-run` followed by real `--demo` run on the SAME `--cache`
    let dry_run = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--dry-run",
            "--cache",
            &cache_path.to_string_lossy(),
        ])
        .output()
        .expect("dry run");
    assert!(dry_run.status.success());

    let out_ubq = tmp.path.join("out_ubq");
    let trace_ubq_path = tmp.path.join("trace_ubq.json");
    let real_ubq = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--demo",
            "--out-dir",
            &out_ubq.to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
            "--runs",
            "4",
            "--steps",
            "200",
            "--json-out",
            &trace_ubq_path.to_string_lossy(),
        ])
        .output()
        .expect("real ubq after dry run");
    assert!(
        real_ubq.status.success(),
        "real ubq failed: {}",
        String::from_utf8_lossy(&real_ubq.stderr)
    );
    let trace_ubq: Value =
        serde_json::from_str(&fs::read_to_string(&trace_ubq_path).expect("read ubq trace"))
            .expect("parse ubq trace");
    assert_eq!(trace_ubq["executed_count"], Value::from(5));
    assert_eq!(trace_ubq["cache_hit_count"], Value::from(0));
    assert_eq!(trace_ubq["metrics"]["n_residues"], Value::from(76));
    assert!(out_ubq.join("reports/backbone_assignments.nef").is_file());
    assert!(out_ubq
        .join("reports/backbone_assignments.nef.report.html")
        .is_file());

    // Probe (a): `--demo` (ubiquitin) cached -> `--star gb1_bmr7280_shifts.str --demo` on SAME
    // `--cache` -> cache miss, runs GB1, emits GB1 NEF & GB1 trace (56 residues, NOT 76).
    let out_gb1 = tmp.path.join("out_gb1");
    let trace_gb1_path = tmp.path.join("trace_gb1.json");
    let real_gb1 = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--star",
            &gb1_star_path().to_string_lossy(),
            "--demo",
            "--out-dir",
            &out_gb1.to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
            "--runs",
            "4",
            "--steps",
            "200",
            "--json-out",
            &trace_gb1_path.to_string_lossy(),
        ])
        .output()
        .expect("real gb1 on ubq cache");
    assert!(
        real_gb1.status.success(),
        "real gb1 failed: {}",
        String::from_utf8_lossy(&real_gb1.stderr)
    );
    let trace_gb1: Value =
        serde_json::from_str(&fs::read_to_string(&trace_gb1_path).expect("read gb1 trace"))
            .expect("parse gb1 trace");
    assert_eq!(trace_gb1["executed_count"], Value::from(5));
    assert_eq!(trace_gb1["cache_hit_count"], Value::from(0));
    assert_eq!(trace_gb1["metrics"]["n_residues"], Value::from(56));
    let gb1_nef =
        fs::read_to_string(out_gb1.join("reports/backbone_assignments.nef")).expect("gb1 nef");
    let ubq_nef =
        fs::read_to_string(out_ubq.join("reports/backbone_assignments.nef")).expect("ubq nef");
    assert_ne!(gb1_nef, ubq_nef);

    // Probe (a) fail-closed: `--star gb1_bmr7280_shifts.str` WITHOUT `--demo` on SAME `--cache`
    // MUST NOT hit ubiquitin cache — must miss and fail closed!
    let gb1_no_demo = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &manifest_path.to_string_lossy(),
            "--star",
            &gb1_star_path().to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
        ])
        .output()
        .expect("gb1 without demo");
    assert!(
        !gb1_no_demo.status.success(),
        "GB1 without --demo or --peaks must miss cache and fail closed"
    );

    // Probe (c): Warm cache + downstream-only export param change -> 4 cache hits + 1 executed
    let mut mod_dag = preset_backbone_assignment_dag();
    mod_dag.nodes[4].params.insert(
        "output_path".to_string(),
        serde_json::json!("reports/gb1_export_v2.nef"),
    );
    let mod_manifest = compile_dag_manifest(&mod_dag).expect("compile modified");
    let mod_manifest_path = tmp.path.join("manifest_v2.json");
    fs::write(
        &mod_manifest_path,
        manifest_to_json(&mod_manifest).expect("serialize mod manifest"),
    )
    .expect("write mod manifest");

    let out_v2 = tmp.path.join("out_v2");
    let trace_v2_path = tmp.path.join("trace_v2.json");
    let run_v2 = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &mod_manifest_path.to_string_lossy(),
            "--star",
            &gb1_star_path().to_string_lossy(),
            "--demo",
            "--out-dir",
            &out_v2.to_string_lossy(),
            "--cache",
            &cache_path.to_string_lossy(),
            "--runs",
            "4",
            "--steps",
            "200",
            "--json-out",
            &trace_v2_path.to_string_lossy(),
        ])
        .output()
        .expect("downstream-only export change");
    assert!(
        run_v2.status.success(),
        "downstream-only export change failed: {}",
        String::from_utf8_lossy(&run_v2.stderr)
    );
    let trace_v2: Value =
        serde_json::from_str(&fs::read_to_string(&trace_v2_path).expect("read v2 trace"))
            .expect("parse v2 trace");
    assert_eq!(trace_v2["executed_count"], Value::from(1));
    assert_eq!(trace_v2["cache_hit_count"], Value::from(4));
    assert_eq!(
        fs::read_to_string(out_v2.join("reports/gb1_export_v2.nef")).expect("read v2 nef"),
        gb1_nef
    );

    // Non-wired stage CLI rejection (`dynamics` preset)
    let dyn_dag_path = tmp.path.join("dynamics.json");
    let dyn_preset = Command::new(ferric_bin())
        .args([
            "dag",
            "preset",
            "dynamics",
            "-o",
            &dyn_dag_path.to_string_lossy(),
        ])
        .output()
        .expect("preset dynamics");
    assert!(dyn_preset.status.success());
    let dyn_run = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &dyn_dag_path.to_string_lossy(),
            "--demo",
        ])
        .output()
        .expect("run dynamics");
    assert!(
        !dyn_run.status.success(),
        "dynamics preset must fail closed in real run"
    );
    assert!(
        String::from_utf8_lossy(&dyn_run.stderr).contains("not executable"),
        "expected not executable error in stderr, got: {}",
        String::from_utf8_lossy(&dyn_run.stderr)
    );

    // P2-3: Symlink planted at final output file in `--out-dir` MUST be rejected
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let victim = tmp.path.join("outside_victim.txt");
        fs::write(&victim, "SAFE_ORIGINAL_CONTENT").expect("write victim");
        let sym_out = tmp.path.join("sym_out");
        fs::create_dir_all(sym_out.join("reports")).expect("create reports dir");
        symlink(&victim, sym_out.join("reports/backbone_assignments.nef")).expect("plant symlink");

        let sym_run = Command::new(ferric_bin())
            .args([
                "dag",
                "run",
                "--in",
                &manifest_path.to_string_lossy(),
                "--demo",
                "--out-dir",
                &sym_out.to_string_lossy(),
                "--runs",
                "4",
                "--steps",
                "200",
            ])
            .output()
            .expect("run with symlinked output");
        assert!(
            !sym_run.status.success(),
            "CLI must reject symlink at final output file"
        );
        assert!(
            String::from_utf8_lossy(&sym_run.stderr).contains("symlink"),
            "expected symlink error, got: {}",
            String::from_utf8_lossy(&sym_run.stderr)
        );
        assert_eq!(
            fs::read_to_string(&victim).expect("read victim"),
            "SAFE_ORIGINAL_CONTENT"
        );
    }
}

#[test]
fn test_ferric_dag_cli_cache_clean_and_run_inline_eviction() {
    let tmp = ScopedTempDir::new("cache_clean");
    let dag_path = tmp.path.join("metab_dag.json");
    let cache_path = tmp.path.join("dag_cache.json");

    assert!(Command::new(ferric_bin())
        .args([
            "dag",
            "preset",
            "metabolomics",
            "-o",
            &dag_path.to_string_lossy()
        ])
        .status()
        .expect("preset")
        .success());

    // Dry-run populates cache with 4 entries.
    assert!(Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &dag_path.to_string_lossy(),
            "--dry-run",
            "--cache",
            &cache_path.to_string_lossy(),
        ])
        .status()
        .expect("dry-run")
        .success());
    let loaded1: Value =
        serde_json::from_str(&fs::read_to_string(&cache_path).expect("read cache")).expect("parse");
    assert_eq!(loaded1["entries"].as_object().expect("entries").len(), 4);

    // `ferric dag clean --cache ... --max-entries 2` prunes down to 2 entries.
    let clean_cap = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &cache_path.to_string_lossy(),
            "--max-entries",
            "2",
        ])
        .output()
        .expect("dag clean --max-entries 2");
    assert!(
        clean_cap.status.success(),
        "clean failed: {}",
        String::from_utf8_lossy(&clean_cap.stderr)
    );
    let loaded2: Value =
        serde_json::from_str(&fs::read_to_string(&cache_path).expect("read cache2"))
            .expect("parse");
    assert_eq!(loaded2["entries"].as_object().expect("entries").len(), 2);

    // Inline `--cache-max-entries 1` during `ferric dag run --dry-run` caps cache to 1 entry.
    let run_cap = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &dag_path.to_string_lossy(),
            "--dry-run",
            "--cache",
            &cache_path.to_string_lossy(),
            "--cache-max-entries",
            "1",
        ])
        .output()
        .expect("dag run --cache-max-entries 1");
    assert!(run_cap.status.success());
    let loaded3: Value =
        serde_json::from_str(&fs::read_to_string(&cache_path).expect("read cache3"))
            .expect("parse");
    assert_eq!(loaded3["entries"].as_object().expect("entries").len(), 1);

    // `ferric dag clean --cache ... --all` removes the cache file.
    let clean_all = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &cache_path.to_string_lossy(),
            "--all",
        ])
        .output()
        .expect("dag clean --all");
    assert!(clean_all.status.success());
    assert!(!cache_path.exists());

    // B2: `ferric dag clean --cache notes.txt --all` MUST refuse non-cache files and NOT delete them.
    let notes_path = tmp.path.join("notes.txt");
    fs::write(&notes_path, "important user notes\n").expect("write notes.txt");
    let clean_notes = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &notes_path.to_string_lossy(),
            "--all",
        ])
        .output()
        .expect("dag clean notes.txt --all");
    assert!(
        !clean_notes.status.success(),
        "B2: clean --all must reject non-JSON notes.txt"
    );
    assert!(
        notes_path.is_file(),
        "B2: clean --all must NOT delete notes.txt"
    );

    let empty_json_path = tmp.path.join("empty.json");
    fs::write(&empty_json_path, "{}").expect("write empty.json");
    let clean_empty = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &empty_json_path.to_string_lossy(),
            "--all",
        ])
        .output()
        .expect("dag clean empty.json --all");
    assert!(
        !clean_empty.status.success(),
        "B2: clean --all must reject arbitrary JSON object missing \"entries\""
    );
    assert!(
        empty_json_path.is_file(),
        "B2: clean --all must NOT delete empty.json"
    );

    // S2: oversized single entry is dropped BEFORE evicting smaller valid entries via CLI.
    let mixed_cache_path = tmp.path.join("mixed_cache.json");
    let mut mixed = nmr_core::workflow_dag::DagArtifactCache::new();
    for i in 0..4usize {
        mixed.insert(nmr_core::workflow_dag::CachedArtifact {
            cache_key: format!("small_{i}"),
            node_sha256: format!("sha_{i}"),
            kind: NodeKind::IngestBrukerVarian,
            input_fingerprint: format!("fp_{i}"),
            dry_run: true,
            output_digest: format!("out_{i}"),
            summary: format!("sum_{i}"),
            payload_json: Some("s".repeat(32)),
            warnings: Vec::new(),
        });
    }
    mixed.insert(nmr_core::workflow_dag::CachedArtifact {
        cache_key: "huge_entry".to_string(),
        node_sha256: "sha_huge".to_string(),
        kind: NodeKind::MetabolomicsChemometrics,
        input_fingerprint: "fp_huge".to_string(),
        dry_run: false,
        output_digest: "out_huge".to_string(),
        summary: "huge".to_string(),
        payload_json: Some("H".repeat(20_000)),
        warnings: Vec::new(),
    });
    fs::write(
        &mixed_cache_path,
        serde_json::to_string_pretty(&mixed).expect("ser mixed"),
    )
    .expect("write mixed");
    let clean_mixed = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &mixed_cache_path.to_string_lossy(),
            "--max-bytes",
            "4000",
        ])
        .output()
        .expect("dag clean mixed --max-bytes 4000");
    assert!(clean_mixed.status.success());
    let loaded_mixed: Value =
        serde_json::from_str(&fs::read_to_string(&mixed_cache_path).expect("read mixed"))
            .expect("parse mixed");
    let entries = loaded_mixed["entries"].as_object().expect("entries obj");
    assert!(!entries.contains_key("huge_entry"));
    assert_eq!(
        entries.len(),
        4,
        "S2: dropping oversized entry must preserve all 4 small entries"
    );
}

#[test]
fn test_dag_clean_refuses_unknown_top_level_keys() {
    let tmp = ScopedTempDir::new("dag_clean_unknown_keys");
    let custom_json = tmp.path.join("lab_notes.json");
    let body = r#"{"entries":{},"my_lab_notes":"keep"}"#;
    fs::write(&custom_json, body).expect("write custom json");

    let output = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &custom_json.to_string_lossy(),
            "--all",
        ])
        .output()
        .expect("run ferric dag clean --all");
    assert!(
        !output.status.success(),
        "clean --all must refuse JSON with unknown top-level keys"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("my_lab_notes"),
        "expected unknown key name in stderr, got: {stderr}"
    );
    assert!(
        custom_json.is_file(),
        "clean --all must NOT delete file with unknown top-level keys"
    );
    assert_eq!(
        fs::read_to_string(&custom_json).expect("read intact file"),
        body
    );
}

#[test]
fn test_dag_run_warns_on_stderr_when_cache_bypassed() {
    let tmp = ScopedTempDir::new("dag_run_cache_bypass_warn");
    let data_root = tmp.path.join("data");
    let ds_dir = data_root.join("ds");
    fs::create_dir_all(&ds_dir).expect("mkdir ds");
    // Create a dangling symlink inside ds/ to trigger deterministic cache bypass.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            tmp.path.join("nonexistent_target"),
            ds_dir.join("dangling.txt"),
        )
        .expect("create dangling symlink");
    }
    #[cfg(not(unix))]
    {
        // Trigger depth > MAX_FINGERPRINT_DEPTH fallback on non-Unix platforms.
        let mut deep = ds_dir.clone();
        for i in 0..6 {
            deep = deep.join(format!("d{i}"));
        }
        fs::create_dir_all(&deep).expect("mkdir deep");
        fs::write(deep.join("leaf.txt"), "x").expect("write leaf");
    }

    let mut dag = nmr_core::workflow_dag::preset_backbone_assignment_dag();
    dag.nodes[0]
        .params
        .insert("dataset_path".to_string(), serde_json::json!("ds"));
    let dag_path = tmp.path.join("dag.json");
    let trace_path = tmp.path.join("trace.json");
    fs::write(
        &dag_path,
        nmr_core::workflow_dag::dag_to_json(&dag).expect("serialize dag"),
    )
    .expect("write dag");

    let run = Command::new(ferric_bin())
        .args([
            "dag",
            "run",
            "--in",
            &dag_path.to_string_lossy(),
            "--data-dir",
            &data_root.to_string_lossy(),
            "--demo",
            "--runs",
            "1",
            "--steps",
            "100",
            "--json-out",
            &trace_path.to_string_lossy(),
        ])
        .output()
        .expect("run ferric dag run with cache bypass");
    assert!(
        run.status.success(),
        "dag run should still succeed when cache is bypassed: stderr={}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("Warning: DAG cache bypassed"),
        "expected cache-bypass warning on stderr, got: {stderr}"
    );
    let trace: Value = serde_json::from_str(&fs::read_to_string(&trace_path).expect("read trace"))
        .expect("parse trace");
    let warnings = trace["warnings"]
        .as_array()
        .expect("trace JSON must include warnings array");
    assert!(
        !warnings.is_empty(),
        "trace JSON warnings must be non-empty when cache is bypassed"
    );
}

#[test]
fn test_dag_clean_refuses_unknown_nested_entry_keys() {
    let tmp = ScopedTempDir::new("dag_clean_nested_unknown");
    let cache_path = tmp.path.join("cache.json");
    let body = r#"{
  "entries": {
    "k1": {
      "cache_key": "k1",
      "node_sha256": "abc",
      "kind": "ingest_bruker_varian",
      "input_fingerprint": "fp",
      "dry_run": true,
      "output_digest": "dig",
      "summary": "sum",
      "my_notes": "keep me"
    }
  }
}"#;
    fs::write(&cache_path, body).expect("write cache json");

    let output = Command::new(ferric_bin())
        .args([
            "dag",
            "clean",
            "--cache",
            &cache_path.to_string_lossy(),
            "--all",
        ])
        .output()
        .expect("run ferric dag clean --all");
    assert!(
        !output.status.success(),
        "L1: clean --all must refuse CachedArtifact entries with unknown keys"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("my_notes"),
        "expected unknown entry key name in stderr, got: {stderr}"
    );
    assert!(
        cache_path.is_file(),
        "L1: clean --all must NOT delete file with unknown entry keys"
    );
}

fn build_synthetic_ubiquitin_nef(root_lists: &[(&str, usize)]) -> String {
    let mut s = String::from(
        "data_ubq_root_test\n\
save_nef_molecular_system\n\
   _nef_molecular_system.sf_category nef_molecular_system\n\
   _nef_molecular_system.sf_framecode nef_molecular_system\n\
   loop_\n\
      _nef_sequence.index\n\
      _nef_sequence.chain_code\n\
      _nef_sequence.sequence_code\n\
      _nef_sequence.residue_name\n\
      _nef_sequence.linking\n",
    );
    let seq = [
        "MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR", "LEU", "THR", "GLY", "LYS", "THR", "ILE",
        "THR", "LEU", "GLU", "VAL", "GLU", "PRO", "SER",
    ];
    for (i, r) in seq.iter().enumerate() {
        let link = if i == 0 {
            "start"
        } else if i + 1 == seq.len() {
            "end"
        } else {
            "middle"
        };
        s.push_str(&format!("      {} A {} {r} {link}\n", i + 1, i + 1));
    }
    s.push_str("   stop_\nsave_\n");

    for &(label, count) in root_lists {
        s.push_str(&format!(
            "\nsave_nef_nmr_spectrum_{label}\n\
   _nef_nmr_spectrum.sf_category nef_nmr_spectrum\n\
   _nef_nmr_spectrum.sf_framecode nef_nmr_spectrum_{label}\n\
   _nef_nmr_spectrum.experiment_type {label}\n\
   _nef_nmr_spectrum.experiment_classification H_N.HSQC\n\
   loop_\n\
      _nef_spectrum_dimension.dimension_id\n\
      _nef_spectrum_dimension.axis_unit\n\
      _nef_spectrum_dimension.axis_code\n\
      1 ppm 1H\n\
      2 ppm 15N\n\
   stop_\n\
   loop_\n\
      _nef_peak.index\n\
      _nef_peak.peak_id\n\
      _nef_peak.position_1\n\
      _nef_peak.position_2\n\
      _nef_peak.height\n"
        ));
        for k in 0..count {
            let h = 7.2 + (k as f64) * 0.02;
            let n = 110.0 + (k as f64) * 0.3;
            s.push_str(&format!("      {} {} {h:.3} {n:.3} 100.0\n", k + 1, k + 1));
        }
        s.push_str("   stop_\nsave_\n");
    }
    s
}

#[test]
fn test_dag_run_nef_root_selection_and_warnings_both_solvers() {
    let tmp = ScopedTempDir::new("dag_run_nef_roots");
    type RootCase<'a> = (&'a str, &'a [(&'a str, usize)], usize, Option<&'a str>);
    let cases: &[RootCase<'_>] = &[
        ("trosy_only", &[("TROSY", 18)], 18, None),
        (
            "trosy_dup",
            &[("15N-TROSY", 3), ("TROSY", 18)],
            18,
            Some("TROSY"),
        ),
        (
            "hsqc_cross",
            &[("HSQC", 3), ("15N-HSQC", 18)],
            18,
            Some("15NHSQC"),
        ),
    ];

    for solver in ["standard", "evo_graph"] {
        for &(tag, lists, expected_sys, expected_kept) in cases {
            let nef_path = tmp.path.join(format!("{tag}.nef"));
            fs::write(&nef_path, build_synthetic_ubiquitin_nef(lists)).expect("write nef");

            let mut dag = preset_backbone_assignment_dag();
            for n in &mut dag.nodes {
                if n.kind == NodeKind::BackboneAssign {
                    n.params
                        .insert("solver".to_string(), serde_json::json!(solver));
                }
            }
            let dag_path = tmp.path.join(format!("dag_{solver}_{tag}.json"));
            let trace_path = tmp.path.join(format!("trace_{solver}_{tag}.json"));
            fs::write(&dag_path, dag_to_json(&dag).expect("ser dag")).expect("write dag");

            let run = Command::new(ferric_bin())
                .args([
                    "dag",
                    "run",
                    "--in",
                    &dag_path.to_string_lossy(),
                    "--nef",
                    &nef_path.to_string_lossy(),
                    "--runs",
                    "1",
                    "--steps",
                    "100",
                    "--json-out",
                    &trace_path.to_string_lossy(),
                ])
                .output()
                .expect("run ferric dag run --nef");
            assert!(
                run.status.success(),
                "solver={solver} tag={tag} failed: stderr={}",
                String::from_utf8_lossy(&run.stderr)
            );
            let trace: Value =
                serde_json::from_str(&fs::read_to_string(&trace_path).expect("read trace"))
                    .expect("parse trace");
            let n_sys = trace["metrics"]["n_spin_systems"]
                .as_u64()
                .expect("metrics.n_spin_systems");
            assert_eq!(
                n_sys as usize, expected_sys,
                "solver={solver} tag={tag}: expected {expected_sys} spin systems, got {n_sys}"
            );
            if let Some(kept_label) = expected_kept {
                let stderr = String::from_utf8_lossy(&run.stderr);
                assert!(
                    stderr.contains("Warning:") && stderr.contains(kept_label),
                    "solver={solver} tag={tag}: expected warning naming {kept_label} on stderr, got: {stderr}"
                );
                let warns = trace["warnings"]
                    .as_array()
                    .expect("trace.warnings must exist");
                assert!(
                    warns.iter().any(|v| v.as_str().is_some_and(|s| s.contains(kept_label))),
                    "solver={solver} tag={tag}: expected warning naming {kept_label} in trace.warnings, got: {warns:?}"
                );
            }
        }
    }
}
