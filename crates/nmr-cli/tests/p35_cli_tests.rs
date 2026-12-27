//! End-to-end black-box CLI integration tests for Phase 35 Wave 2 subcommands:
//! `ferric elucidate` and `ferric heteronuclei` (including fail-closed `NMREXP-V1` lazy loader
//! verification and honest uncertainty/synthetic-demo disclosures).
//!
//! # Clean-Room Provenance
//! Original black-box CLI verification suite exercising public `ferric` binary invocations.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::chem_analyt::heteronuclei_nmrexp::{
    HeteroNucleus, NmrExpHeadBundle, NMREXP_BUNDLE_FORMAT_V1, NMREXP_CANONICAL_LICENSE,
    NMREXP_SOURCE_DOI,
};
use nmr_core::torsion_db::sha256_hex;
use serde_json::{json, Value};

static P35_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = P35_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("ferric_p35_cli_{tag}_{}_{seq}", std::process::id()));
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

fn make_bundle(nucleus: HeteroNucleus, trained: bool, provenance: &str) -> NmrExpHeadBundle {
    let mut b = NmrExpHeadBundle {
        format_version: NMREXP_BUNDLE_FORMAT_V1.to_string(),
        model_id: format!("nmrexp-{}-p35cli", nucleus.as_str().to_ascii_lowercase()),
        nucleus,
        weights_trained: trained,
        weights_provenance: provenance.to_string(),
        license: NMREXP_CANONICAL_LICENSE.to_string(),
        source_doi: NMREXP_SOURCE_DOI.to_string(),
        sha256_payload: String::new(),
        shift_offset_ppm: 1.5,
        shift_scale: 1.0,
        layer_weights: vec![vec![0.1, -0.2, 0.3], vec![0.05]],
        corpus_entry_count: 512,
        holdout_firewall_verified: true,
    };
    b.sha256_payload = b.compute_payload_sha256().expect("compute payload sha256");
    b
}

#[test]
fn test_elucidate_help_demo_input_nitro_rejections_and_guards() {
    let tmp = TempDir::new("elucidate");

    // 1. --help documents full --input JSON schema
    let help = Command::new(ferric_bin())
        .args(["elucidate", "--help"])
        .output()
        .expect("run ferric elucidate --help");
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    for needle in [
        "--demo",
        "--input",
        "--formula",
        "--solvent",
        "--mhz",
        "--json",
        "\"candidates\"",
        "\"observed\"",
        "\"h1_ppm\"",
        "\"c13_ppm\"",
        "\"hsqc\"",
        "\"hmbc\"",
        "\"cosy\"",
        "\"noesy\"",
        "\"roesy\"",
        "SYNTHETIC DEMONSTRATION",
    ] {
        assert!(
            help_txt.contains(needle),
            "missing '{needle}' in elucidate --help:\n{help_txt}"
        );
    }

    // 2. --demo text mode labels synthetic demonstration explicitly
    let demo_txt = Command::new(ferric_bin())
        .args(["elucidate", "--demo"])
        .output()
        .expect("run ferric elucidate --demo");
    assert!(
        demo_txt.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&demo_txt.stderr)
    );
    let dt = String::from_utf8_lossy(&demo_txt.stdout);
    assert!(dt.contains("SYNTHETIC DEMONSTRATION"));
    assert!(dt.contains("Shannon MI"));

    // 3. --demo --json with --mhz override
    let demo_json_out = tmp.path.join("demo_out.json");
    let demo_json = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--demo",
            "--mhz",
            "600",
            "--solvent",
            "DMSO-d6",
            "-o",
            demo_json_out.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric elucidate --demo -o json");
    assert!(
        demo_json.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&demo_json.stderr)
    );
    let dj: Value =
        serde_json::from_str(&fs::read_to_string(&demo_json_out).unwrap()).expect("valid json");
    assert_eq!(dj["synthetic_demo"], true);
    assert_eq!(dj["mhz"], 600.0);
    assert_eq!(dj["solvent"], "DMSO-d6");
    let ranked = dj["session"]["ranked_candidates"].as_array().unwrap();
    assert_eq!(ranked.len(), 4);
    let p_sum: f64 = ranked
        .iter()
        .map(|c| c["posterior_prob"].as_f64().unwrap())
        .sum();
    assert!((p_sum - 1.0).abs() <= 1e-12, "p_sum={p_sum}");

    // 4. --input with pentavalent nitro + rejected invalid candidate + formula override
    let case_path = tmp.path.join("case.json");
    fs::write(
        &case_path,
        serde_json::to_string_pretty(&json!({
            "candidates": ["CN(=O)=O", "C(C)(C)(C)(C)C", "INVALID_SMILES"],
            "observed": {
                "h1_ppm": [4.33],
                "c13_ppm": [62.5],
                "hsqc": []
            },
            "solvent": "CDCl3",
            "mhz": 400.0
        }))
        .unwrap(),
    )
    .unwrap();
    let in_run = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            case_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run ferric elucidate --input");
    assert!(
        in_run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&in_run.stderr)
    );
    let ij: Value = serde_json::from_slice(&in_run.stdout).expect("valid json");
    assert_eq!(ij["synthetic_demo"], false);
    assert_eq!(
        ij["session"]["ranked_candidates"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        ij["session"]["rejected_candidates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(ij["session"]["summary_note"]
        .as_str()
        .unwrap()
        .contains("rejected"));

    // 5. Reject symlink input on Unix
    #[cfg(unix)]
    {
        let link_path = tmp.path.join("case_link.json");
        std::os::unix::fs::symlink(&case_path, &link_path).expect("create symlink");
        let sym_run = Command::new(ferric_bin())
            .args(["elucidate", "--input", link_path.to_str().unwrap()])
            .output()
            .expect("run symlink test");
        assert!(!sym_run.status.success(), "symlink input must fail closed");
    }

    // 6. Reject --demo + --input, missing input, invalid --mhz
    for bad in [
        vec![
            "elucidate",
            "--demo",
            "--input",
            case_path.to_str().unwrap(),
        ],
        vec!["elucidate"],
        vec!["elucidate", "--demo", "--mhz", "0"],
        vec!["elucidate", "--demo", "--mhz", "9999"],
    ] {
        let out = Command::new(ferric_bin())
            .args(&bad)
            .output()
            .expect("run bad elucidate");
        assert!(!out.status.success(), "expected failure for {bad:?}");
    }

    // 7. Reject > 1024 peaks per spectrum (S4 hardening)
    let too_many_peaks_path = tmp.path.join("too_many_peaks.json");
    let h1_1025: Vec<f64> = (0..1_025).map(|k| k as f64 * 0.01).collect();
    fs::write(
        &too_many_peaks_path,
        serde_json::to_string(&json!({
            "candidates": ["CCO", "COC"],
            "observed": { "h1_ppm": h1_1025 }
        }))
        .unwrap(),
    )
    .unwrap();
    let cap_run = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            too_many_peaks_path.to_str().unwrap(),
        ])
        .output()
        .expect("run peak cap test");
    assert!(
        !cap_run.status.success(),
        "expected failure for 1025 h1_ppm peaks"
    );
    let cap_stderr = String::from_utf8_lossy(&cap_run.stderr);
    assert!(
        cap_stderr.contains("1024"),
        "expected peak cap error mentioning 1024, got:\n{cap_stderr}"
    );

    // 8. All-invalid candidates exits non-zero while still emitting valid JSON with rejected_candidates
    let all_bad_path = tmp.path.join("all_invalid.json");
    fs::write(
        &all_bad_path,
        serde_json::to_string(&json!({
            "candidates": ["INVALID_ONE", "INVALID_TWO"],
            "observed": { "h1_ppm": [1.25] }
        }))
        .unwrap(),
    )
    .unwrap();
    let all_bad_run = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            all_bad_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run all-invalid candidates test");
    assert!(
        !all_bad_run.status.success(),
        "expected non-zero exit when no valid candidates remain"
    );
    let abj: Value =
        serde_json::from_slice(&all_bad_run.stdout).expect("valid JSON on all-invalid exit");
    assert_eq!(
        abj["session"]["ranked_candidates"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        abj["session"]["rejected_candidates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn test_phase38_s2_elucidate_cli_rich_evidence_and_rejections() {
    let tmp = TempDir::new("elucidate_p38_s2");
    let rich_path = tmp.path.join("rich.json");
    fs::write(
        &rich_path,
        serde_json::to_string(&json!({
            "candidates": ["CCOC(=O)C", "CCC(=O)OC"],
            "observed": {
                "h1_peaks": [
                    { "shift_ppm": 4.12, "integral": 20.0, "multiplicity": "q", "j_hz": [7.0] },
                    { "shift_ppm": 2.04, "integral": 30.0, "multiplicity": "s" },
                    { "shift_ppm": 1.26, "integral": 30.0, "multiplicity": "t", "j_hz": [7.0] }
                ],
                "c13_peaks": [
                    { "shift_ppm": 171.1, "carbon_type": "C" },
                    { "shift_ppm": 60.4, "carbon_type": "CH2" },
                    { "shift_ppm": 21.0, "carbon_type": "CH3" },
                    { "shift_ppm": 14.2, "carbon_type": "CH3" }
                ],
                "hsqc": [
                    { "f2_ppm": 4.12, "f1_ppm": 60.4, "carbon_type": "CH2" }
                ]
            },
            "formula": "C4H8O2"
        }))
        .unwrap(),
    )
    .unwrap();
    let ok = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            rich_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rich elucidate");
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let j: Value = serde_json::from_slice(&ok.stdout).expect("parse json");
    let top = &j["session"]["ranked_candidates"][0];
    assert_eq!(top["canonical_smiles"], "CCOC(C)=O");
    let bd = top["evidence_breakdown"].as_array().unwrap();
    let types: Vec<&str> = bd
        .iter()
        .filter_map(|e| e["evidence_type"].as_str())
        .collect();
    for t in [
        "h1_shift",
        "c13_shift",
        "hsqc",
        "h1_integration",
        "h1_multiplicity",
        "h1_j_coupling",
        "carbon_type",
    ] {
        assert!(types.contains(&t), "missing {t} in {types:?}");
    }
    let ctype_ev = bd
        .iter()
        .find(|e| e["evidence_type"] == "carbon_type")
        .unwrap();
    assert!(ctype_ev["note"]
        .as_str()
        .unwrap()
        .contains("double-counting"));

    // Reject quaternary C on HSQC
    let bad_path = tmp.path.join("bad_hsqc.json");
    fs::write(
        &bad_path,
        serde_json::to_string(&json!({
            "candidates": ["CCOC(=O)C"],
            "observed": { "hsqc": [{ "f2_ppm": 4.1, "f1_ppm": 171.1, "carbon_type": "C" }] }
        }))
        .unwrap(),
    )
    .unwrap();
    let bad = Command::new(ferric_bin())
        .args(["elucidate", "--input", bad_path.to_str().unwrap()])
        .output()
        .expect("run bad hsqc");
    assert!(!bad.status.success());

    // Phase 38 §3: mismatched pool triggers none_of_these_fit + scaffold_restart_required
    let nof_path = tmp.path.join("nof.json");
    fs::write(
        &nof_path,
        serde_json::to_string(&json!({
            "candidates": ["CCCC", "CC(C)C"],
            "observed": {
                "h1_ppm": [7.85, 7.62, 7.48, 7.41, 10.02],
                "c13_ppm": [192.4, 136.2, 134.5, 129.8, 129.1]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let nof_out = Command::new(ferric_bin())
        .args(["elucidate", "--input", nof_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run nof elucidate");
    assert!(nof_out.status.success());
    let nj: Value = serde_json::from_slice(&nof_out.stdout).expect("parse nof json");
    assert_eq!(nj["session"]["none_of_these_fit"], true);
    assert_eq!(nj["session"]["verdict"], "scaffold_restart_required");
    assert!(nj["session"]["probability_scope_note"]
        .as_str()
        .unwrap()
        .contains("relative to the supplied candidate pool"));
}

#[test]
fn test_heteronuclei_cli_predictions_honest_sigma_and_fail_closed_nmrexp_loader() {
    let tmp = TempDir::new("heteronuclei");

    // 1. Text mode carries honest uncertainty label
    let txt_out = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "FC(F)(F)c1ccccc1",
            "--nucleus",
            "19F",
        ])
        .output()
        .expect("run ferric heteronuclei 19F");
    assert!(
        txt_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&txt_out.stderr)
    );
    let txt = String::from_utf8_lossy(&txt_out.stdout);
    assert!(
        txt.contains(
            nmr_core::chem_analyt::heteronuclei_nmrexp::NMREXP_CALIBRATED_UNCERTAINTY_LABEL
        ),
        "missing calibrated GNN uncertainty label in:\n{txt}"
    );
    assert!(txt.contains("1J(C,F)"));
    assert!(txt.contains("source=nmrexp-gnn-v1"));

    // 2. JSON mode with --nucleus all and explicit --solvent
    let json_out = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "FP(=O)(O)O",
            "--solvent",
            "D2O",
            "--json",
        ])
        .output()
        .expect("run ferric heteronuclei all json");
    assert!(
        json_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let base_val: Value = serde_json::from_slice(&json_out.stdout).expect("valid json");
    // REQUEST_02: FP(=O)(O)O is outside training support (P-F r2=0, P(=O)(O)(O)F r1=0),
    // so it must be honestly flagged unfamiliar and NOT labeled calibrated.
    assert_eq!(base_val["uncertainty_calibrated"], false);
    assert_eq!(base_val["has_unfamiliar_atoms"], true);
    assert!(
        base_val["uncertainty_label"]
            .as_str()
            .unwrap_or("")
            .contains("unfamiliar chemistry warning"),
        "expected unfamiliar chemistry warning label, got: {}",
        base_val["uncertainty_label"]
    );
    assert!(base_val["uncertainty_warning"]
        .as_str()
        .unwrap_or("")
        .contains("unfamiliar"));
    assert_eq!(base_val["predictor"], "gnn");
    assert_eq!(base_val["solvent_requested"], "D2O");
    assert_eq!(base_val["solvent_bucket"], "D2O");
    assert_eq!(base_val["nucleus"], "all");
    assert_eq!(base_val["prediction_count"], 2);
    for pred in base_val["predictions"].as_array().unwrap() {
        assert_eq!(pred["source"], "nmrexp-gnn-v1");
    }

    // Capture rule baseline 19F shift (S3: legacy NMREXP-V1 JSON applies on rule baseline!)
    let f19_rule_out = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--predictor",
            "rule",
            "--json",
        ])
        .output()
        .expect("rule baseline 19F");
    assert!(f19_rule_out.status.success());
    let f19_rule: Value = serde_json::from_slice(&f19_rule_out.stdout).unwrap();
    assert_eq!(f19_rule["predictor"], "rule");
    assert_eq!(f19_rule["uncertainty_calibrated"], false);
    assert_eq!(f19_rule["predictions"][0]["source"], "literature-rule-v1");
    let rule_base_shift = f19_rule["predictions"][0]["shift_ppm"].as_f64().unwrap();

    // 3. Valid trained NMREXP-V1 bundle loads, verifies SHA-256, applies linear offset on rule baseline, and discloses mode
    let valid_bundle = make_bundle(HeteroNucleus::F19, true, "nmrexp-corpus-v1-trained-fold0");
    let valid_bytes = serde_json::to_vec(&valid_bundle).unwrap();
    let valid_sha = sha256_hex(&valid_bytes);
    let valid_path = tmp.path.join("nmrexp_f19_valid.json");
    fs::write(&valid_path, &valid_bytes).unwrap();

    let with_bundle = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            valid_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &valid_sha,
            "--json",
        ])
        .output()
        .expect("run with valid bundle");
    assert!(
        with_bundle.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&with_bundle.stderr)
    );
    let bv: Value = serde_json::from_slice(&with_bundle.stdout).unwrap();
    assert_eq!(bv["uncertainty_calibrated"], false);
    let cal_shift = bv["predictions"][0]["shift_ppm"].as_f64().unwrap();
    assert!(
        (cal_shift - (rule_base_shift + 1.5)).abs() <= 1e-9,
        "expected shift_offset_ppm=+1.5 applied on rule baseline: rule_base={rule_base_shift}, cal={cal_shift}"
    );
    assert!(bv["nmrexp_bundle"]["application_mode"]
        .as_str()
        .unwrap()
        .contains("linear-calibration-applied-on-rule-baseline"));

    // 4. Fail-closed checks: wrong nucleus, --nucleus all, missing file, tampered file, untrained bundle, missing paired flag
    let wrong_nuc = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "OP(=O)(O)O",
            "--nucleus",
            "31P",
            "--nmrexp-weights",
            valid_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &valid_sha,
        ])
        .output()
        .expect("wrong nucleus");
    assert!(
        !wrong_nuc.status.success(),
        "wrong nucleus must fail closed"
    );

    let all_with_bundle = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "all",
            "--nmrexp-weights",
            valid_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &valid_sha,
        ])
        .output()
        .expect("nucleus all with bundle");
    assert!(
        !all_with_bundle.status.success(),
        "--nucleus all with --nmrexp-weights must fail closed"
    );

    let missing_file = tmp.path.join("missing_bundle.json");
    let missing_run = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            missing_file.to_str().unwrap(),
            "--nmrexp-sha256",
            &valid_sha,
        ])
        .output()
        .expect("missing bundle");
    assert!(
        !missing_run.status.success(),
        "missing bundle must fail closed"
    );

    let tampered_path = tmp.path.join("nmrexp_f19_tampered.json");
    let mut tampered = valid_bytes.clone();
    tampered[0] ^= 0x01;
    fs::write(&tampered_path, &tampered).unwrap();
    let tampered_run = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            tampered_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &valid_sha,
        ])
        .output()
        .expect("tampered bundle");
    assert!(
        !tampered_run.status.success(),
        "tampered bundle must fail closed"
    );

    let untrained_bundle = make_bundle(HeteroNucleus::F19, false, "untrained-placeholder-init");
    let untrained_bytes = serde_json::to_vec(&untrained_bundle).unwrap();
    let untrained_sha = sha256_hex(&untrained_bytes);
    let untrained_path = tmp.path.join("nmrexp_f19_untrained.json");
    fs::write(&untrained_path, &untrained_bytes).unwrap();
    let untrained_run = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            untrained_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &untrained_sha,
        ])
        .output()
        .expect("untrained bundle");
    assert!(
        !untrained_run.status.success(),
        "untrained bundle must fail closed"
    );

    let pair_missing = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            valid_path.to_str().unwrap(),
        ])
        .output()
        .expect("missing sha256");
    assert!(
        !pair_missing.status.success(),
        "--nmrexp-weights without --nmrexp-sha256 must fail closed"
    );

    // 5. R2 B1: External FNMRGN01 V2 binary bundles enforce matching target_nucleus + CC-BY-4.0
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("nmr-core")
        .join("data");
    let hetero_bins = [
        ("19F", "nmr_gnn_19f_v1.bin"),
        ("31P", "nmr_gnn_31p_v1.bin"),
        ("11B", "nmr_gnn_11b_v1.bin"),
        ("29Si", "nmr_gnn_29si_v1.bin"),
    ];
    let smiles_for = |nuc: &str| match nuc {
        "19F" => "Fc1ccccc1",
        "31P" => "OP(=O)(O)O",
        "11B" => "OB(O)c1ccccc1",
        "29Si" => "C[Si](C)(C)C",
        _ => unreachable!(),
    };
    for &(bundle_nuc, fname) in &hetero_bins {
        let p = data_dir.join(fname);
        let sha = sha256_hex(&fs::read(&p).expect("read embedded hetero bin"));
        // Matching nucleus succeeds and reports real bundle metadata.
        let ok_run = Command::new(ferric_bin())
            .args([
                "heteronuclei",
                "--smiles",
                smiles_for(bundle_nuc),
                "--nucleus",
                bundle_nuc,
                "--nmrexp-weights",
                p.to_str().unwrap(),
                "--nmrexp-sha256",
                &sha,
                "--json",
            ])
            .output()
            .expect("matching external FNMRGN01");
        assert!(
            ok_run.status.success(),
            "matching {fname} for {bundle_nuc} failed: {}",
            String::from_utf8_lossy(&ok_run.stderr)
        );
        let ov: Value = serde_json::from_slice(&ok_run.stdout).unwrap();
        assert_eq!(ov["nmrexp_bundle"]["nucleus"], bundle_nuc);
        assert_eq!(ov["nmrexp_bundle"]["license"], "CC-BY-4.0");
        assert_eq!(ov["nmrexp_bundle"]["holdout_firewall_verified"], true);
        // Every cross-nucleus mismatch fails closed.
        for &(req_nuc, _) in &hetero_bins {
            if req_nuc == bundle_nuc {
                continue;
            }
            let bad_run = Command::new(ferric_bin())
                .args([
                    "heteronuclei",
                    "--smiles",
                    smiles_for(req_nuc),
                    "--nucleus",
                    req_nuc,
                    "--nmrexp-weights",
                    p.to_str().unwrap(),
                    "--nmrexp-sha256",
                    &sha,
                ])
                .output()
                .expect("mismatched external FNMRGN01");
            assert!(
                !bad_run.status.success(),
                "{fname} ({bundle_nuc}) must fail closed when queried as {req_nuc}"
            );
        }
    }
    // 13C/1H nmr_gnn_v2.bin has no heteronucleus target_nucleus -> must fail closed.
    let v2_path = data_dir.join("nmr_gnn_v2.bin");
    let v2_sha = sha256_hex(&fs::read(&v2_path).expect("read nmr_gnn_v2.bin"));
    let v2_bad = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "Fc1ccccc1",
            "--nucleus",
            "19F",
            "--nmrexp-weights",
            v2_path.to_str().unwrap(),
            "--nmrexp-sha256",
            &v2_sha,
        ])
        .output()
        .expect("nmr_gnn_v2.bin rejected for 19F");
    assert!(
        !v2_bad.status.success(),
        "13C/1H nmr_gnn_v2.bin must fail closed for --nucleus 19F"
    );

    // 6. R2 B2/B3/S1: PF6-, BH4-, multi-env, CCO, and invalid --solvent
    for (smi, nuc, expected_ppm) in [
        ("F[P-](F)(F)(F)(F)F", "31P", -144.0),
        ("[BH4-]", "11B", -40.0),
    ] {
        let out = Command::new(ferric_bin())
            .args(["heteronuclei", "--smiles", smi, "--nucleus", nuc, "--json"])
            .output()
            .expect("exact-identity inorganic");
        assert!(out.status.success());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["uncertainty_calibrated"], false);
        assert_eq!(v["predictions"][0]["source"], "literature-rule-v1");
        let got = v["predictions"][0]["shift_ppm"].as_f64().unwrap();
        assert!(
            (got - expected_ppm).abs() <= 2.0,
            "{smi} ({nuc}) got {got}, expected ~{expected_ppm}"
        );
    }
    for (smi, nuc) in [("FC(F)(F)c1ccc(F)cc1", "19F"), ("CCO", "19F")] {
        let out = Command::new(ferric_bin())
            .args(["heteronuclei", "--smiles", smi, "--nucleus", nuc, "--json"])
            .output()
            .expect("uncalibrated check");
        assert!(out.status.success());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(
            v["uncertainty_calibrated"], false,
            "{smi} ({nuc}) must report uncertainty_calibrated=false"
        );
    }
    for bad_solv in ["banana", "CDC13", ""] {
        let out = Command::new(ferric_bin())
            .args([
                "heteronuclei",
                "--smiles",
                "Fc1ccccc1",
                "--nucleus",
                "19F",
                "--solvent",
                bad_solv,
            ])
            .output()
            .expect("bad solvent");
        assert!(
            !out.status.success(),
            "--solvent '{bad_solv}' must fail closed"
        );
    }

    // R3 B6: External FNMRGN01 V2 path shares the exact-identity inorganic guard with embedded mode.
    for (fname, smi, nuc, expected_ppm) in [
        ("nmr_gnn_31p_v1.bin", "F[P-](F)(F)(F)(F)F", "31P", -144.0),
        ("nmr_gnn_11b_v1.bin", "[BH4-]", "11B", -40.0),
        ("nmr_gnn_19f_v1.bin", "FC(Cl)(Cl)Cl", "19F", 0.0),
    ] {
        let p = data_dir.join(fname);
        let sha = sha256_hex(&fs::read(&p).expect("read embedded hetero bin"));
        let ext_out = Command::new(ferric_bin())
            .args([
                "heteronuclei",
                "--smiles",
                smi,
                "--nucleus",
                nuc,
                "--nmrexp-weights",
                p.to_str().unwrap(),
                "--nmrexp-sha256",
                &sha,
                "--json",
            ])
            .output()
            .expect("external exact-identity inorganic");
        assert!(
            ext_out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&ext_out.stderr)
        );
        let ev: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
        assert_eq!(
            ev["uncertainty_calibrated"], false,
            "external {fname} on {smi} must report uncertainty_calibrated=false"
        );
        assert_eq!(
            ev["predictions"][0]["source"], "literature-rule-v1",
            "external {fname} on {smi} must preserve literature-rule-v1"
        );
        let got = ev["predictions"][0]["shift_ppm"].as_f64().unwrap();
        assert!(
            (got - expected_ppm).abs() <= 2.0,
            "external {fname} on {smi} got {got}, expected ~{expected_ppm}"
        );
    }

    // 7. Verify top-level `ferric --help` lists both new subcommands
    let top_help = Command::new(ferric_bin())
        .arg("--help")
        .output()
        .expect("ferric --help");
    let top_txt = String::from_utf8_lossy(&top_help.stdout);
    assert!(top_txt.contains("ferric elucidate"));
    assert!(top_txt.contains("ferric heteronuclei"));
}
