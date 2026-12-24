//! End-to-end CLI integration tests for Phase 34 Wave 2 subcommands:
//! `ferric plan`, `ferric bme`, `ferric predict-shifts` (`--potenci-hybrid`, `--ionic-strength`,
//! `--legolas-weights` / `--legolas-sha256` fail-closed guards), and `ferric process`
//! (`--nus-method fidnet` + `--fidnet-weights` / `--fidnet-sha256` fail-closed guards).
//!
//! # Clean-Room Provenance
//! Original black-box CLI verification suite exercising public `ferric` binary invocations.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::torsion_db::sha256_hex;
use serde_json::{json, Value};

static P34_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = P34_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("ferric_p34_cli_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const UBQ_SEQ: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

fn minimal_af_cif() -> &'static str {
    "data_AF_MINI\n\
     _ma_model_list.model_id 1\n\
     _ma_model_list.model_name 'AlphaFold model'\n\
     loop_\n\
     _ma_qa_metric_local.label_asym_id\n\
     _ma_qa_metric_local.label_seq_id\n\
     _ma_qa_metric_local.metric_id\n\
     _ma_qa_metric_local.metric_value\n\
     A 1 1 95.0\n\
     A 2 1 65.0\n\
     A 3 1 38.0\n\
     A 4 1 92.0\n\
     A 5 1 70.0\n\
     A 6 1 45.0\n\
     A 7 1 94.0\n\
     A 8 1 40.0\n\
     _ma_qa_metric.id 1\n\
     _ma_qa_metric.name pLDDT\n\
     _ma_qa_metric.mode local\n\
     loop_\n\
     _atom_site.group_PDB\n\
     _atom_site.id\n\
     _atom_site.type_symbol\n\
     _atom_site.label_atom_id\n\
     _atom_site.label_comp_id\n\
     _atom_site.label_asym_id\n\
     _atom_site.label_seq_id\n\
     _atom_site.Cartn_x\n\
     _atom_site.Cartn_y\n\
     _atom_site.Cartn_z\n\
     _atom_site.B_iso_or_equiv\n\
     ATOM 1 N N ALA A 1 0.000 0.000 0.000 95.00\n\
     ATOM 2 C CA ALA A 1 1.458 0.000 0.000 95.00\n\
     ATOM 3 C C ALA A 1 2.009 1.420 0.000 95.00\n\
     ATOM 4 O O ALA A 1 1.251 2.390 0.000 95.00\n\
     ATOM 5 C CB ALA A 1 1.988 -0.774 1.201 95.00\n\
     ATOM 6 N N GLY A 2 3.320 1.530 0.000 65.00\n\
     ATOM 7 C CA GLY A 2 3.960 2.830 0.000 65.00\n\
     ATOM 8 C C GLY A 2 5.470 2.680 0.000 65.00\n\
     ATOM 9 O O GLY A 2 6.020 1.580 0.000 65.00\n\
     ATOM 10 N N SER A 3 6.130 3.820 0.000 38.00\n\
     ATOM 11 C CA SER A 3 7.580 3.830 0.000 38.00\n\
     ATOM 12 C C SER A 3 8.110 5.250 0.000 38.00\n\
     ATOM 13 O O SER A 3 7.360 6.230 0.000 38.00\n\
     ATOM 14 C CB SER A 3 8.120 3.040 1.190 38.00\n\
     ATOM 15 N N VAL A 4 9.430 5.360 0.000 92.00\n\
     ATOM 16 C CA VAL A 4 10.070 6.660 0.000 92.00\n\
     ATOM 17 C C VAL A 4 11.580 6.510 0.000 92.00\n\
     ATOM 18 O O VAL A 4 12.130 5.410 0.000 92.00\n\
     ATOM 19 C CB VAL A 4 9.530 7.450 1.190 92.00\n\
     ATOM 20 N N LEU A 5 12.240 7.650 0.000 70.00\n\
     ATOM 21 C CA LEU A 5 13.690 7.660 0.000 70.00\n\
     ATOM 22 C C LEU A 5 14.220 9.080 0.000 70.00\n\
     ATOM 23 O O LEU A 5 13.470 10.060 0.000 70.00\n\
     ATOM 24 C CB LEU A 5 14.230 6.870 1.190 70.00\n\
     ATOM 25 N N ASP A 6 15.540 9.190 0.000 45.00\n\
     ATOM 26 C CA ASP A 6 16.180 10.490 0.000 45.00\n\
     ATOM 27 C C ASP A 6 17.690 10.340 0.000 45.00\n\
     ATOM 28 O O ASP A 6 18.240 9.240 0.000 45.00\n\
     ATOM 29 C CB ASP A 6 15.640 11.280 1.190 45.00\n\
     ATOM 30 N N GLU A 7 18.350 11.480 0.000 94.00\n\
     ATOM 31 C CA GLU A 7 19.800 11.490 0.000 94.00\n\
     ATOM 32 C C GLU A 7 20.330 12.910 0.000 94.00\n\
     ATOM 33 O O GLU A 7 19.580 13.890 0.000 94.00\n\
     ATOM 34 C CB GLU A 7 20.340 10.700 1.190 94.00\n\
     ATOM 35 N N LYS A 8 21.650 13.020 0.000 40.00\n\
     ATOM 36 C CA LYS A 8 22.290 14.320 0.000 40.00\n\
     ATOM 37 C C LYS A 8 23.800 14.170 0.000 40.00\n\
     ATOM 38 O O LYS A 8 24.350 13.070 0.000 40.00\n\
     ATOM 39 C CB LYS A 8 21.750 15.110 1.190 40.00\n"
}

#[test]
fn test_plan_cli_sequence_fasta_structure_and_ferric_export() {
    let dir = TempDir::new("plan");

    // 1. --help
    let help = Command::new(ferric_bin())
        .args(["plan", "--help"])
        .output()
        .expect("run ferric plan --help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--out-ferric"));

    // 2. Inline sequence -> JSON + .ferric export
    let ferric_out = dir.path.join("ubq_plan.ferric");
    let out = Command::new(ferric_bin())
        .args([
            "plan",
            "--sequence",
            UBQ_SEQ,
            "--ph",
            "6.5",
            "--temp-k",
            "298.15",
            "--ionic-strength",
            "0.15",
            "--field-mhz",
            "800",
            "--labeling",
            "uniform",
            "--json",
            "--out-ferric",
            ferric_out.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric plan --sequence");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let plan: Value = serde_json::from_slice(&out.stdout).expect("valid plan json");
    assert_eq!(plan["residue_count"], 76);
    assert!(!plan["virtual_hsqc"].as_array().unwrap().is_empty());
    assert!(!plan["recommended_experiments"]
        .as_array()
        .unwrap()
        .is_empty());

    let ferric_raw = fs::read_to_string(&ferric_out).expect("read .ferric");
    let ferric_val: Value = serde_json::from_str(&ferric_raw).expect("valid .ferric json");
    assert_eq!(ferric_val["schema_version"], "ferric-starting-point-v1");
    assert_eq!(ferric_val["plan"]["residue_count"], 76);

    // 3. FASTA input with high-proline IDP labeling
    let fasta_path = dir.path.join("idp.fasta");
    fs::write(&fasta_path, ">pro_idp\nGAPGSPGPAGPSPGPPGPAGPSPGP\n").expect("write fasta");
    let out_idp = Command::new(ferric_bin())
        .args([
            "plan",
            "--fasta",
            fasta_path.to_str().unwrap(),
            "--labeling",
            "c13-idp",
            "--json",
        ])
        .output()
        .expect("run ferric plan --fasta");
    assert!(
        out_idp.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_idp.stderr)
    );
    let idp_plan: Value = serde_json::from_slice(&out_idp.stdout).expect("valid idp json");
    assert_eq!(idp_plan["protein_name"], "pro_idp");
    assert_eq!(idp_plan["regime"], "HighProlineIdp13C");

    // 4. Optional --structure input
    let cif_path = dir.path.join("mini.cif");
    fs::write(&cif_path, minimal_af_cif()).expect("write mini.cif");
    let out_struct = Command::new(ferric_bin())
        .args(["plan", "--structure", cif_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run ferric plan --structure");
    assert!(
        out_struct.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_struct.stderr)
    );
    let struct_plan: Value = serde_json::from_slice(&out_struct.stdout).expect("valid struct json");
    assert_eq!(struct_plan["residue_count"], 8);

    // 5. Reject conflicting --fasta and --sequence
    let bad = Command::new(ferric_bin())
        .args([
            "plan",
            "--fasta",
            fasta_path.to_str().unwrap(),
            "--sequence",
            "ACDE",
        ])
        .output()
        .expect("run bad plan");
    assert!(!bad.status.success());
}

#[test]
fn test_bme_cli_demo_input_lcurve_cv_and_error_cases() {
    let dir = TempDir::new("bme");

    // 1. --help
    let help = Command::new(ferric_bin())
        .args(["bme", "--help"])
        .output()
        .expect("run ferric bme --help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--cv-folds"));

    // 2. --demo --lcurve --cv-folds 4 --json
    let demo_out = Command::new(ferric_bin())
        .args(["bme", "--demo", "--lcurve", "--cv-folds", "4", "--json"])
        .output()
        .expect("run ferric bme --demo");
    assert!(
        demo_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&demo_out.stderr)
    );
    let demo_val: Value = serde_json::from_slice(&demo_out.stdout).expect("valid bme json");
    assert_eq!(demo_val["fit"]["converged"], true);
    assert!(
        demo_val["fit"]["chi2_reweighted"].as_f64().unwrap()
            < demo_val["fit"]["chi2_prior"].as_f64().unwrap()
    );
    assert!(demo_val["lcurve"]["selected_theta"].as_f64().unwrap() > 0.0);
    assert_eq!(demo_val["cross_validation"]["folds"], 4);

    // 3. Valid --input file with -o out.json
    let in_path = dir.path.join("bme_in.json");
    let out_path = dir.path.join("bme_out.json");
    let payload = json!({
        "observables": [
            {
                "id": "CA_1",
                "kind": "ChemicalShift",
                "exp_value": 54.0,
                "exp_sigma": 0.3,
                "conformer_preds": [55.0, 52.0]
            },
            {
                "id": "Rh",
                "kind": "HydrodynamicRadius",
                "exp_value": 20.0,
                "exp_sigma": 1.0,
                "conformer_preds": [18.0, 26.0]
            }
        ],
        "prior_weights": [0.5, 0.5]
    });
    fs::write(&in_path, serde_json::to_string_pretty(&payload).unwrap()).expect("write bme_in");
    let run_in = Command::new(ferric_bin())
        .args([
            "bme",
            "--input",
            in_path.to_str().unwrap(),
            "--theta",
            "0.5",
            "-o",
            out_path.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric bme --input");
    assert!(
        run_in.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_in.stderr)
    );
    let parsed_out: Value =
        serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid out json");
    assert_eq!(parsed_out["conformer_count"], 2);
    assert_eq!(parsed_out["observable_count"], 2);

    // 4. Reject invalid sigma (<= 0) and non-JSON NaN
    let bad_sigma = dir.path.join("bad_sigma.json");
    fs::write(
        &bad_sigma,
        r#"{"observables":[{"id":"x","kind":"ChemicalShift","exp_value":54.0,"exp_sigma":0.0,"conformer_preds":[55.0,52.0]}]}"#,
    )
    .unwrap();
    let res_sigma = Command::new(ferric_bin())
        .args(["bme", "--input", bad_sigma.to_str().unwrap()])
        .output()
        .expect("run bad sigma");
    assert!(!res_sigma.status.success());

    let bad_nan = dir.path.join("bad_nan.json");
    fs::write(
        &bad_nan,
        r#"{"observables":[{"id":"x","kind":"ChemicalShift","exp_value":NaN,"exp_sigma":0.3,"conformer_preds":[55.0,52.0]}]}"#,
    )
    .unwrap();
    let res_nan = Command::new(ferric_bin())
        .args(["bme", "--input", bad_nan.to_str().unwrap()])
        .output()
        .expect("run bad nan");
    assert!(!res_nan.status.success());
}

#[test]
fn test_predict_shifts_potenci_hybrid_and_legolas_fail_closed() {
    let dir = TempDir::new("predict_shifts");
    let cif_path = dir.path.join("mini.cif");
    fs::write(&cif_path, minimal_af_cif()).expect("write mini.cif");

    // 1. --potenci-hybrid --ionic-strength 0.15 --format json
    let out = Command::new(ferric_bin())
        .args([
            "predict-shifts",
            "--structure",
            cif_path.to_str().unwrap(),
            "--ph",
            "6.8",
            "--temp-k",
            "298.15",
            "--ionic-strength",
            "0.15",
            "--potenci-hybrid",
            "--format",
            "json",
        ])
        .output()
        .expect("run predict-shifts --potenci-hybrid");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid hybrid json");
    let hybrid = val["potenci_hybrid"]
        .as_array()
        .expect("potenci_hybrid array");
    assert_eq!(hybrid.len(), 8);
    assert_eq!(hybrid[0]["source"], "Physics3D");
    assert_eq!(hybrid[1]["source"], "HybridPlddt");
    assert_eq!(hybrid[2]["source"], "PotenciCoil");
    assert_eq!(val["legolas_status"], "not_loaded");

    // 2. --legolas-weights without --legolas-sha256 fails closed
    let dummy_bundle = dir.path.join("legolas_untrained.json");
    let dummy_bytes = b"{}";
    fs::write(&dummy_bundle, dummy_bytes).expect("write dummy");
    let no_sha = Command::new(ferric_bin())
        .args([
            "predict-shifts",
            "--structure",
            cif_path.to_str().unwrap(),
            "--legolas-weights",
            dummy_bundle.to_str().unwrap(),
        ])
        .output()
        .expect("run legolas without sha256");
    assert!(!no_sha.status.success());
    assert!(String::from_utf8_lossy(&no_sha.stderr).contains("legolas-sha256"));

    // 3. Wrong SHA-256 fails closed
    let bad_sha = Command::new(ferric_bin())
        .args([
            "predict-shifts",
            "--structure",
            cif_path.to_str().unwrap(),
            "--legolas-weights",
            dummy_bundle.to_str().unwrap(),
            "--legolas-sha256",
            "0000000000000000000000000000000000000000000000000000000000000000",
        ])
        .output()
        .expect("run legolas bad sha256");
    assert!(!bad_sha.status.success());

    // 4. Matching SHA-256 on invalid/untrained bundle fails closed
    let real_sha = sha256_hex(dummy_bytes);
    let bad_bundle = Command::new(ferric_bin())
        .args([
            "predict-shifts",
            "--structure",
            cif_path.to_str().unwrap(),
            "--legolas-weights",
            dummy_bundle.to_str().unwrap(),
            "--legolas-sha256",
            &real_sha,
        ])
        .output()
        .expect("run legolas invalid bundle");
    assert!(!bad_bundle.status.success());
}

#[test]
fn test_process_nus_method_fidnet_fail_closed() {
    let dir = TempDir::new("fidnet_proc");
    let fake_in = dir.path.join("in_fid");
    let fake_out = dir.path.join("out.ucsf");
    fs::create_dir_all(&fake_in).expect("create fake in");

    // 1. --nus-method fidnet (case-insensitive) without weights fails closed
    let no_w = Command::new(ferric_bin())
        .args([
            "process",
            "--in",
            fake_in.to_str().unwrap(),
            "--out",
            fake_out.to_str().unwrap(),
            "--nus-method",
            "FiDnEt",
        ])
        .output()
        .expect("run process fidnet no weights");
    assert!(!no_w.status.success());
    let err_no_w = String::from_utf8_lossy(&no_w.stderr);
    assert!(err_no_w.contains("fidnet-weights"), "stderr: {err_no_w}");

    // 2. --fidnet-weights without --fidnet-sha256 fails closed
    let dummy_bundle = dir.path.join("fidnet_bundle.json");
    let dummy_bytes = b"{\"format\":\"FIDNET-V1\",\"weights_trained\":false}";
    fs::write(&dummy_bundle, dummy_bytes).expect("write dummy fidnet");
    let no_sha = Command::new(ferric_bin())
        .args([
            "process",
            "--in",
            fake_in.to_str().unwrap(),
            "--out",
            fake_out.to_str().unwrap(),
            "--nus-method",
            "fidnet",
            "--fidnet-weights",
            dummy_bundle.to_str().unwrap(),
        ])
        .output()
        .expect("run process fidnet no sha");
    assert!(!no_sha.status.success());
    assert!(String::from_utf8_lossy(&no_sha.stderr).contains("fidnet-sha256"));

    // 3. Matching SHA-256 on untrained bundle fails closed
    let real_sha = sha256_hex(dummy_bytes);
    let untrained = Command::new(ferric_bin())
        .args([
            "process",
            "--in",
            fake_in.to_str().unwrap(),
            "--out",
            fake_out.to_str().unwrap(),
            "--nus-method",
            "fidnet",
            "--fidnet-weights",
            dummy_bundle.to_str().unwrap(),
            "--fidnet-sha256",
            &real_sha,
        ])
        .output()
        .expect("run process fidnet untrained");
    assert!(!untrained.status.success());

    // 4. Verified trained FIDNET-V1 bundle loads cleanly, then fails closed honestly because
    //    runtime FID-Net NUS dispatch into `ferric process` is not yet wired.
    let cfg = nmr_core::fidnet::FidNetConfig::nus_default(4, 4);
    let weights = nmr_core::fidnet::FidNetWeights::init_xavier(&cfg, 7).expect("init weights");
    let meta = nmr_core::fidnet::FidNetBundleMetadata {
        description: "synthetic trained test bundle".to_string(),
        license: "MIT".to_string(),
        provenance: "synthetic-cli-regression-trained".to_string(),
    };
    let trained_bundle =
        nmr_core::fidnet::FidNetWeightBundle::new_with_trained_flag(cfg, &weights, meta, true)
            .expect("build trained bundle");
    let trained_bytes = trained_bundle.to_bytes().expect("encode trained bundle");
    let trained_path = dir.path.join("fidnet_trained.bin");
    fs::write(&trained_path, &trained_bytes).expect("write trained fidnet");
    let trained_sha = sha256_hex(&trained_bytes);
    let trained_out = Command::new(ferric_bin())
        .args([
            "process",
            "--in",
            fake_in.to_str().unwrap(),
            "--out",
            fake_out.to_str().unwrap(),
            "--nus-method",
            "fidnet",
            "--fidnet-weights",
            trained_path.to_str().unwrap(),
            "--fidnet-sha256",
            &trained_sha,
        ])
        .output()
        .expect("run process fidnet trained");
    assert!(!trained_out.status.success());
    let trained_err = String::from_utf8_lossy(&trained_out.stderr);
    assert!(
        trained_err.contains("not yet wired")
            && trained_err.contains("ist")
            && trained_err.contains("fista"),
        "expected honest not-yet-wired error for trained FIDNET-V1 bundle, got: {trained_err}"
    );

    // 5. --nus-method unknown still rejected cleanly
    let unknown = Command::new(ferric_bin())
        .args([
            "process",
            "--in",
            fake_in.to_str().unwrap(),
            "--out",
            fake_out.to_str().unwrap(),
            "--nus-method",
            "magic",
        ])
        .output()
        .expect("run process unknown nus method");
    assert!(!unknown.status.success());
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("fidnet"));
}
