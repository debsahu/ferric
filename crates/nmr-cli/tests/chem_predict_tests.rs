//! End-to-end CLI integration tests for `ferric chem` small-molecule NMR prediction,
//! `--predictor`, `--details`, `--hose-table`, `--gnn-weights`, `--build-hose`, and `--eval`.
//!
//! # Clean-Room Provenance
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355–365 (HOSE codes).
//! - Steinbeck, C.; Krause, S.; Kuhn, S. *J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739.
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 & Hu, W. et al. *ICLR* **2020** (`GINE`).

#[path = "../src/chem_cmd.rs"]
mod chem_cmd;
#[allow(dead_code)]
#[path = "../src/heteronuclei_cmd.rs"]
mod heteronuclei_cmd;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{self, Command};

use nmr_core::chem_analyt::nmr_gnn::{GineEnsemble, GnnBundleMetadata, NmrGnnBundle};
use nmr_core::chem_analyt::nmr_predict::OnmrTables;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

fn parse_tsv_shifts(stdout: &str, section_marker: &str) -> Vec<(String, f64, f64, String)> {
    let mut in_section = false;
    let mut header_seen = false;
    let mut rows = Vec::new();
    for line in stdout.lines() {
        if line.contains(section_marker) {
            in_section = true;
            header_seen = false;
            continue;
        }
        if !in_section {
            continue;
        }
        if line.trim().is_empty() || line.starts_with("--- ") {
            if header_seen {
                break;
            }
            continue;
        }
        if !header_seen {
            header_seen = true;
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 8 {
            let group = cols[0].to_string();
            let shift = cols[1].parse::<f64>().unwrap_or(f64::NAN);
            let sd = cols[cols.len() - 3].parse::<f64>().unwrap_or(f64::NAN);
            let source = cols[cols.len() - 1].to_string();
            rows.push((group, shift, sd, source));
        }
    }
    rows
}

#[test]
fn test_chem_predictors_and_details_accuracy_sanity() {
    // 1. Caffeine across all 4 predictor modes with --details
    let caffeine = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C";
    for mode in ["ensemble", "gnn", "hose", "additivity"] {
        let out = Command::new(ferric_bin())
            .args([
                "chem",
                "--smiles",
                caffeine,
                "--solvent",
                "CDCl3",
                "--mhz",
                "600",
                "--predictor",
                mode,
                "--details",
            ])
            .output()
            .expect("run ferric chem");
        assert!(
            out.status.success(),
            "mode={mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(&format!("Predictor:        {mode}")));
        assert!(stdout.contains("Source"));
        assert!(stdout.contains("Spheres matched"));
        assert!(stdout.contains("Spread (ppm)"));
        assert!(stdout.contains("Quality"));

        let c13_rows = parse_tsv_shifts(&stdout, "--- 13C NMR Details");
        let h1_rows = parse_tsv_shifts(&stdout, "--- 1H NMR Details");
        assert!(
            c13_rows.len() >= 6,
            "mode={mode}: expected >=6 caffeine 13C signals, got {}",
            c13_rows.len()
        );
        assert!(
            h1_rows.len() >= 3,
            "mode={mode}: expected >=3 caffeine 1H signals, got {}",
            h1_rows.len()
        );

        let c_shifts: Vec<f64> = c13_rows.iter().map(|r| r.1).collect();
        let h_shifts: Vec<f64> = h1_rows.iter().map(|r| r.1).collect();
        // Carbonyls around 148-160 ppm, N-Me carbons around 25-37 ppm
        assert!(
            c_shifts.iter().any(|&d| (146.0..=162.0).contains(&d)),
            "mode={mode}: expected caffeine carbonyl 13C in 146..162, got {c_shifts:?}"
        );
        assert!(
            c_shifts.iter().any(|&d| (24.0..=38.0).contains(&d)),
            "mode={mode}: expected caffeine N-CH3 13C in 24..38, got {c_shifts:?}"
        );
        // Aromatic H8 around 7.2-8.2 ppm, N-Me around 3.1-4.3 ppm
        assert!(
            h_shifts.iter().any(|&d| (7.0..=8.4).contains(&d)),
            "mode={mode}: expected caffeine H8 in 7.0..8.4, got {h_shifts:?}"
        );
        assert!(
            h_shifts.iter().any(|&d| (3.0..=4.3).contains(&d)),
            "mode={mode}: expected caffeine N-CH3 1H in 3.0..4.3, got {h_shifts:?}"
        );
        for (_, _, sd, src) in c13_rows.iter().chain(h1_rows.iter()) {
            assert!(sd.is_finite() && *sd > 0.0, "mode={mode}: non-positive SD");
            if mode == "additivity" {
                assert_eq!(src, "additivity");
            } else if mode == "gnn" {
                assert_eq!(src, "gnn");
            }
        }
    }

    // 2. Alpha-D-glucose in D2O (ensemble)
    let glucose = "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O";
    let out_glc = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            glucose,
            "--solvent",
            "D2O",
            "--mhz",
            "500",
            "--predictor",
            "ensemble",
            "--details",
        ])
        .output()
        .expect("run ferric chem glucose");
    assert!(out_glc.status.success());
    let stdout_glc = String::from_utf8_lossy(&out_glc.stdout);
    let glc_c13 = parse_tsv_shifts(&stdout_glc, "--- 13C NMR Details");
    assert_eq!(glc_c13.len(), 6);
    assert!(
        glc_c13.iter().any(|r| (88.0..=98.0).contains(&r.1)),
        "expected anomeric C1 ~92-93 ppm, got {glc_c13:?}"
    );
    assert!(
        glc_c13.iter().any(|r| (58.0..=66.0).contains(&r.1)),
        "expected C6 CH2OH ~61 ppm, got {glc_c13:?}"
    );
    let glc_h1 = parse_tsv_shifts(&stdout_glc, "--- 1H NMR Details");
    assert!(
        glc_h1.iter().all(|r| !r.0.starts_with('O')),
        "OH protons should exchange in D2O, got {glc_h1:?}"
    );

    // 3. Chloroform in CDCl3
    let out_chcl3 = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "ClC(Cl)Cl",
            "--solvent",
            "CDCl3",
            "--predictor",
            "ensemble",
            "--details",
        ])
        .output()
        .expect("run ferric chem chcl3");
    assert!(out_chcl3.status.success());
    let stdout_chcl3 = String::from_utf8_lossy(&out_chcl3.stdout);
    let chcl3_c = parse_tsv_shifts(&stdout_chcl3, "--- 13C NMR Details");
    let chcl3_h = parse_tsv_shifts(&stdout_chcl3, "--- 1H NMR Details");
    assert_eq!(chcl3_c.len(), 1);
    assert_eq!(chcl3_h.len(), 1);
    assert!(
        (74.0..=82.0).contains(&chcl3_c[0].1),
        "CHCl3 13C expected ~77 ppm, got {}",
        chcl3_c[0].1
    );
    assert!(
        (6.8..=7.8).contains(&chcl3_h[0].1),
        "CHCl3 1H expected ~7.26 ppm, got {}",
        chcl3_h[0].1
    );
}

#[test]
fn test_chem_fail_closed_invalid_flags_and_corrupt_weights() {
    let dir = env::temp_dir().join(format!("ferric_chem_fail_closed_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Invalid --predictor
    let bad_pred = Command::new(ferric_bin())
        .args(["chem", "--smiles", "CCO", "--predictor", "magic-oracle"])
        .output()
        .unwrap();
    assert!(!bad_pred.status.success());

    // Corrupt --hose-table
    let bad_hose = dir.join("bad.onmr");
    fs::write(&bad_hose, b"NOT_ONMR_BYTES").unwrap();
    let res_bad_hose = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CCO",
            "--hose-table",
            bad_hose.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!res_bad_hose.status.success());

    // Valid --gnn-weights (FERRIC_NMRGNN_V2 shared-trunk bundle) must succeed
    let shipped_gnn = repo_root().join("crates/nmr-core/data/nmr_gnn_v2.bin");
    let res_valid_v2 = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "gnn",
            "--gnn-weights",
            shipped_gnn.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res_valid_v2.status.success(),
        "valid V2 --gnn-weights failed: {}",
        String::from_utf8_lossy(&res_valid_v2.stderr)
    );

    // Corrupt / SHA-256 tampered --gnn-weights
    let mut tampered = fs::read(&shipped_gnn).expect("read shipped nmr_gnn_v2.bin");
    let last = tampered.len() - 1;
    tampered[last] ^= 0x55;
    let tampered_path = dir.join("tampered_gnn.bin");
    fs::write(&tampered_path, &tampered).unwrap();
    let res_tampered = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CCO",
            "--gnn-weights",
            tampered_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!res_tampered.status.success());
    let stderr_t = String::from_utf8_lossy(&res_tampered.stderr);
    assert!(
        stderr_t.to_ascii_lowercase().contains("checksum")
            || stderr_t.to_ascii_lowercase().contains("sha-256"),
        "expected SHA-256 error, got: {stderr_t}"
    );

    // Valid SHA-256 but UntrainedWeights --gnn-weights must fail closed
    let untrained_bundle = NmrGnnBundle::new_untrained(
        GineEnsemble::empty(8, 2),
        GineEnsemble::empty(8, 2),
        GnnBundleMetadata::default(),
    );
    let untrained_path = dir.join("untrained_gnn.bin");
    fs::write(&untrained_path, untrained_bundle.to_bytes().unwrap()).unwrap();
    let res_untrained = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CCO",
            "--gnn-weights",
            untrained_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!res_untrained.status.success());
    let stderr_u = String::from_utf8_lossy(&res_untrained.stderr);
    assert!(
        stderr_u.to_ascii_lowercase().contains("untrained"),
        "expected UntrainedWeights refusal, got: {stderr_u}"
    );

    // Empty and invalid SDF for --build-hose and --eval
    let empty_sdf = dir.join("empty.sd");
    fs::write(&empty_sdf, "").unwrap();
    let out_onmr = dir.join("out.onmr");
    assert!(chem_cmd::run_chem_cli(&[
        "--build-hose".into(),
        "--in".into(),
        empty_sdf.to_string_lossy().into_owned(),
        "--out".into(),
        out_onmr.to_string_lossy().into_owned(),
    ])
    .is_err());
    assert!(chem_cmd::run_chem_cli(&[
        "--eval".into(),
        "--in".into(),
        empty_sdf.to_string_lossy().into_owned(),
    ])
    .is_err());

    let garbage_sdf = dir.join("garbage.sd");
    fs::write(&garbage_sdf, "this is not an SDF file\n$$$$\n").unwrap();
    assert!(chem_cmd::run_chem_cli(&[
        "--eval".into(),
        "--in".into(),
        garbage_sdf.to_string_lossy().into_owned(),
    ])
    .is_err());

    let _ = fs::remove_dir_all(&dir);
}

fn synthetic_v2000_sdf_fixture() -> String {
    // Record 1: Ethanol (3 heavy atoms: 0=C, 1=C, 2=O) with standard 3-line V2000 header
    let ethanol = "\
Ethanol
  FERRIC_TEST

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <nmrshiftdb2 ID>
10001

>  <Solvent>
0:Chloroform-D1 (CDCl3)

>  <Spectrum 13C 0>
18.4;0;0|58.2;0;1

>  <Spectrum 1H 0>
1.24;0;0|3.72;0;1|2.60;0;2

$$$$
";

    // Record 2: Acetone (4 heavy atoms: 0=C, 1=C, 2=O, 3=C) with CDK 2-line header,
    // one experimental spectrum (idx 0 in DMSO-d6) and one calculated spectrum (idx 1) to reject!
    let acetone_cdk2 = "\
Acetone
  CDK_2LINE
  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500   -1.2990    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  2  4  1  0  0  0  0
M  END
>  <nmrshiftdb2 ID>
10002

>  <Solvent>
0:DMSO-d6 1:CDCl3

>  <NMRMethod>
1:GIAO-B3LYP

>  <Spectrum 13C 0>
30.9;0;0|206.8;0;1|30.9;0;3

>  <Spectrum 1H 0>
2.09;0;0|2.09;0;3

>  <Spectrum 13C 1>
299.0;0;1

$$$$
";

    // Record 3: Purely calculated molecule (ethane) with <Program> tag -> must be strictly rejected
    let calc_only = "\
EthaneCalc
  FERRIC_TEST

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
>  <Program>
0:Gaussian

>  <Spectrum 13C 0>
250.0;0;0|250.0;0;1

$$$$
";

    format!("{ethanol}{acetone_cdk2}{calc_only}")
}

#[test]
fn test_chem_build_hose_and_eval_roundtrip_on_synthetic_sdf() {
    let dir = env::temp_dir().join(format!("ferric_chem_roundtrip_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let sdf_path = dir.join("synthetic_exp_and_calc.sd");
    fs::write(&sdf_path, synthetic_v2000_sdf_fixture()).unwrap();

    // 1. Build ONMR v2 table via `--build-hose`
    let onmr_path = dir.join("synthetic_full.onmr");
    let build_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--build-hose",
            "--in",
            sdf_path.to_str().unwrap(),
            "--out",
            onmr_path.to_str().unwrap(),
            "--min-sphere",
            "0",
            "--min-count",
            "1",
        ])
        .output()
        .expect("run --build-hose");
    assert!(
        build_out.status.success(),
        "--build-hose failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let build_stdout = String::from_utf8_lossy(&build_out.stdout);
    assert!(build_stdout.contains("2 calculated rejected"));

    let onmr_bytes = fs::read(&onmr_path).expect("read built .onmr");
    let tables = OnmrTables::from_bytes(&onmr_bytes).expect("parse ONMR v2");
    assert!(!tables.c13.hashes.is_empty());
    assert!(!tables.h1.hashes.is_empty());
    assert!(tables.solvent_c13.is_some());
    assert!(tables.solvent_h1.is_some());
    // Ensure calculated 250.0 ppm / 299.0 ppm shifts were strictly excluded!
    assert!(
        !tables.c13.shifts_centi_ppm.contains(&25000)
            && !tables.c13.shifts_centi_ppm.contains(&29900),
        "calculated shifts leaked into ONMR table"
    );

    // 2. Verify positional alias `ferric chem build-hose` with --min-sphere 4
    let onmr_pruned = dir.join("synthetic_s4.onmr");
    let build_alias = Command::new(ferric_bin())
        .args([
            "chem",
            "build-hose",
            "--in",
            sdf_path.to_str().unwrap(),
            "--out",
            onmr_pruned.to_str().unwrap(),
            "--min-sphere",
            "4",
            "--min-count",
            "1",
        ])
        .output()
        .expect("run chem build-hose");
    assert!(build_alias.status.success());
    let tables_s4 = OnmrTables::from_bytes(&fs::read(&onmr_pruned).unwrap()).unwrap();
    assert!(tables_s4.c13.hashes.len() <= tables.c13.hashes.len());

    // 3. Predict ethanol using custom --hose-table and --predictor hose
    let pred_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CCO",
            "--solvent",
            "CDCl3",
            "--predictor",
            "hose",
            "--hose-table",
            onmr_path.to_str().unwrap(),
            "--details",
        ])
        .output()
        .expect("run chem --hose-table");
    assert!(pred_out.status.success());
    let pred_stdout = String::from_utf8_lossy(&pred_out.stdout);
    let c_rows = parse_tsv_shifts(&pred_stdout, "--- 13C NMR Details");
    assert_eq!(c_rows.len(), 2);
    assert!((c_rows[0].1 - 58.2).abs() < 0.05 && c_rows[0].3 == "hose");
    assert!((c_rows[1].1 - 18.4).abs() < 0.05 && c_rows[1].3 == "hose");

    // 4. Evaluate via `--eval` (ensemble) and positional `eval` (hose + custom table)
    let eval_ens = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--predictor",
            "ensemble",
        ])
        .output()
        .expect("run --eval");
    assert!(
        eval_ens.status.success(),
        "--eval failed: {}",
        String::from_utf8_lossy(&eval_ens.stderr)
    );
    let eval_stdout = String::from_utf8_lossy(&eval_ens.stdout);
    assert!(eval_stdout.contains("rejected_calculated=2"));
    assert!(eval_stdout.contains("13C"));
    assert!(eval_stdout.contains("ALL_1H"));
    assert!(eval_stdout.contains("1H C-H"));
    assert!(eval_stdout.contains("1H X-H"));

    let eval_hose = Command::new(ferric_bin())
        .args([
            "chem",
            "eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--predictor",
            "hose",
            "--hose-table",
            onmr_path.to_str().unwrap(),
            "--limit",
            "3",
        ])
        .output()
        .expect("run chem eval");
    assert!(eval_hose.status.success());

    // 5. Purely calculated SDF must fail closed in both --build-hose and --eval
    let calc_only_sdf = dir.join("calc_only.sd");
    let calc_only_block = synthetic_v2000_sdf_fixture()
        .split("$$$$")
        .nth(2)
        .unwrap()
        .trim()
        .to_string()
        + "\n$$$$\n";
    fs::write(&calc_only_sdf, calc_only_block).unwrap();
    let calc_eval = Command::new(ferric_bin())
        .args(["chem", "--eval", "--in", calc_only_sdf.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!calc_eval.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_p1_8_strict_hose_coverage_fallback_markers_and_per_atom_out() {
    let dir = env::temp_dir().join(format!("ferric_chem_p1_8_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Build a minimal HOSE table containing ONLY ethanol (3 heavy atoms: C, C, O).
    let ethanol_only_sdf = "\
Ethanol
  FERRIC_TEST

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <nmrshiftdb2 ID>
20001

>  <Solvent>
0:CDCl3

>  <Spectrum 13C 0>
18.4;0;0|58.2;0;1

>  <Spectrum 1H 0>
1.24;0;0|3.72;0;1|2.60;0;2

$$$$
";
    let eth_sdf_path = dir.join("ethanol.sd");
    fs::write(&eth_sdf_path, ethanol_only_sdf).unwrap();
    let eth_onmr = dir.join("ethanol.onmr");
    let build_res = Command::new(ferric_bin())
        .args([
            "chem",
            "--build-hose",
            "--in",
            eth_sdf_path.to_str().unwrap(),
            "--out",
            eth_onmr.to_str().unwrap(),
            "--min-sphere",
            "0",
            "--min-count",
            "1",
        ])
        .output()
        .unwrap();
    assert!(build_res.status.success());

    // 1. Normal prediction on ibuprofen with --predictor hose and ethanol-only table
    //    must visibly mark additivity fallback even WITHOUT --details.
    let pred_no_details = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "--predictor",
            "hose",
            "--hose-table",
            eth_onmr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pred_no_details.status.success());
    let pred_stdout = String::from_utf8_lossy(&pred_no_details.stdout);
    assert!(
        pred_stdout.contains("[fallback: additivity"),
        "expected visible fallback marker without --details, got:\n{pred_stdout}"
    );

    // 2. --eval --predictor hose on ethanol + acetone SDF using ethanol-only HOSE table
    //    (min-sphere 4 so sphere-0/1/2/3 does not accidentally match acetone)
    let eth_s6_onmr = dir.join("ethanol_s6.onmr");
    let build_s6 = Command::new(ferric_bin())
        .args([
            "chem",
            "--build-hose",
            "--in",
            eth_sdf_path.to_str().unwrap(),
            "--out",
            eth_s6_onmr.to_str().unwrap(),
            "--min-sphere",
            "6",
            "--min-count",
            "1",
        ])
        .output()
        .unwrap();
    assert!(build_s6.status.success());

    let mixed_sdf = dir.join("mixed.sd");
    fs::write(&mixed_sdf, synthetic_v2000_sdf_fixture()).unwrap();

    let tsv_out = dir.join("per_atom.tsv");
    let eval_hose = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            mixed_sdf.to_str().unwrap(),
            "--predictor",
            "hose",
            "--hose-table",
            eth_s6_onmr.to_str().unwrap(),
            "--per-atom-out",
            tsv_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        eval_hose.status.success(),
        "--eval failed: {}",
        String::from_utf8_lossy(&eval_hose.stderr)
    );
    let eval_stdout = String::from_utf8_lossy(&eval_hose.stdout);
    // Ethanol has 2 13C atoms (covered by HOSE), Acetone has 3 13C atoms (fallback to additivity) => 2/5 strict!
    assert!(
        eval_stdout.contains("2/5"),
        "expected strict 13C HOSE coverage 2/5, got:\n{eval_stdout}"
    );
    assert!(
        eval_stdout.contains("Full-Set Metrics"),
        "expected separated Full-Set Metrics table when fallbacks occur, got:\n{eval_stdout}"
    );
    assert!(
        eval_stdout.contains("Sources 13C:") && eval_stdout.contains("fallback="),
        "expected explicit source/fallback breakdown, got:\n{eval_stdout}"
    );

    let tsv_txt = fs::read_to_string(&tsv_out).unwrap();
    let tsv_lines: Vec<&str> = tsv_txt.lines().collect();
    assert_eq!(tsv_lines[0].split('\t').count(), 13);
    // 5 13C atoms + 5 1H atoms = 10 data rows + 1 header = 11 lines
    assert_eq!(tsv_lines.len(), 11, "TSV lines:\n{tsv_txt}");
    assert!(tsv_txt.contains("\tC-H\t") && tsv_txt.contains("\tX-H\t"));
    assert!(tsv_txt.contains("\those\ttrue\t"));
    assert!(tsv_txt.contains("\tadditivity\tfalse\t"));

    // 3. JSONL per-atom export under --predictor ensemble
    let jsonl_out = dir.join("per_atom.jsonl");
    let eval_ens = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            mixed_sdf.to_str().unwrap(),
            "--predictor",
            "ensemble",
            "--per-atom-out",
            jsonl_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(eval_ens.status.success());
    let ens_stdout = String::from_utf8_lossy(&eval_ens.stdout);
    assert!(ens_stdout.contains("Sources 13C:") && ens_stdout.contains("Sources ALL_1H:"));
    let jsonl_txt = fs::read_to_string(&jsonl_out).unwrap();
    let jsonl_lines: Vec<&str> = jsonl_txt.lines().collect();
    assert_eq!(jsonl_lines.len(), 10);
    for line in &jsonl_lines {
        let v: serde_json::Value = serde_json::from_str(line).expect("valid JSONL row");
        assert!(v.get("mol_id").is_some());
        assert!(v.get("inchikey").is_some());
        assert!(v.get("atom_idx").is_some());
        assert!(v.get("h_class").is_some());
        assert!(v.get("true_ppm").is_some());
        assert!(v.get("pred_ppm").is_some());
        assert!(v.get("sd_ppm").is_some());
        assert!(v.get("source").is_some());
        assert!(v.get("solvent").is_some());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_p2_12_mhz_validation_and_incompatible_eval_flags() {
    let dir = env::temp_dir().join(format!("ferric_chem_p2_12_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let sdf_path = dir.join("syn.sd");
    fs::write(&sdf_path, synthetic_v2000_sdf_fixture()).unwrap();

    for bad_mhz in ["0", "-400", "NaN", "inf", "-inf", "5000", "5"] {
        let out = Command::new(ferric_bin())
            .args(["chem", "--smiles", "CCO", "--mhz", bad_mhz])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "--mhz {bad_mhz} must be rejected cleanly"
        );
    }

    let bad_eval_invocations: Vec<Vec<&str>> = vec![
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--solvent",
            "DMSO-d6",
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--details",
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--mhz",
            "600",
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--smiles",
            "CCO",
        ],
        vec!["chem", "eval", "--in", sdf_path.to_str().unwrap(), "CCO"],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--out",
            "out.sdf",
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--min-sphere",
            "2",
        ],
    ];
    for args in bad_eval_invocations {
        let out = Command::new(ferric_bin()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "incompatible flags {args:?} must be rejected"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_p2_13_and_p2_14_utf8_lossy_program0_and_bessel_sd() {
    let dir = env::temp_dir().join(format!("ferric_chem_p2_13_14_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. SDF containing a non-UTF-8 byte (0xE9) in a comment/property AND a molecule with
    //    `>  <Program 0>` having an unindexed value `"Gaussian"` alongside experimental spectrum 1.
    let sdf_template = "\
Ethanol
  FERRIC_COMMENT

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <nmrshiftdb2 ID>
30001

>  <Program 0>
Gaussian

>  <Solvent>
0:CDCl3 1:DMSO-d6

>  <Spectrum 13C 0>
250.0;0;0

>  <Spectrum 13C 1>
18.4;0;0|58.2;0;1

$$$$
";
    let marker = b"FERRIC_COMMENT";
    let mut raw_bytes = sdf_template.as_bytes().to_vec();
    let pos = raw_bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap();
    raw_bytes.splice(pos..pos + marker.len(), b"Caf\xe9_note".iter().copied());
    let non_utf8_sdf = dir.join("non_utf8_prog0.sd");
    fs::write(&non_utf8_sdf, &raw_bytes).unwrap();

    let eval_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            non_utf8_sdf.to_str().unwrap(),
            "--predictor",
            "ensemble",
        ])
        .output()
        .unwrap();
    assert!(
        eval_out.status.success(),
        "non-UTF-8 SDF with Program 0 must succeed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&eval_out.stdout);
    assert!(stdout.contains("solvent_groups=1"));
    assert!(stdout.contains("accepted_spectra=1"));
    assert!(stdout.contains("rejected_calculated=1"));

    // 2. P2-14: Bessel correction (n - 1) in --build-hose for n = 2 observations (10.0 and 12.0 ppm).
    //    Sample SD = sqrt((1 + 1) / 1) = sqrt(2) ~= 1.4142 ppm (141 centi-ppm), NOT 1.00 ppm (100).
    let two_obs_sdf = "\
EthanolA
  FERRIC_TEST

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <Spectrum 13C 0>
10.0;0;0|50.0;0;1

$$$$
EthanolB
  FERRIC_TEST

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <Spectrum 13C 0>
12.0;0;0|52.0;0;1

$$$$
";
    let two_sdf_path = dir.join("two_obs.sd");
    let two_onmr = dir.join("two_obs.onmr");
    fs::write(&two_sdf_path, two_obs_sdf).unwrap();
    let b_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--build-hose",
            "--in",
            two_sdf_path.to_str().unwrap(),
            "--out",
            two_onmr.to_str().unwrap(),
            "--min-sphere",
            "0",
            "--min-count",
            "2",
        ])
        .output()
        .unwrap();
    assert!(b_out.status.success());
    let tables = OnmrTables::from_bytes(&fs::read(&two_onmr).unwrap()).unwrap();
    assert!(!tables.c13.sds_centi_ppm.is_empty());
    assert!(
        tables.c13.sds_centi_ppm.iter().all(|&sd| sd == 141),
        "expected Bessel-corrected sample SD 141 centi-ppm, got {:?}",
        tables.c13.sds_centi_ppm
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_r3_p2_6_per_atom_out_never_overwrites_input_and_atomic_write() {
    let dir = env::temp_dir().join(format!("ferric_chem_r3_p2_6_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let in_sdf = dir.join("input.sd");
    fs::write(&in_sdf, synthetic_v2000_sdf_fixture()).unwrap();
    let orig_bytes = fs::read(&in_sdf).unwrap();

    let assert_no_temp_files = |d: &std::path::Path| {
        for entry in fs::read_dir(d).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(
                !name.contains(".tmp."),
                "leftover temporary file found in {}: {name}",
                d.display()
            );
        }
    };

    // 1. Direct --per-atom-out pointing to --in must fail without modifying input
    let direct_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            in_sdf.to_str().unwrap(),
            "--per-atom-out",
            in_sdf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !direct_out.status.success(),
        "--per-atom-out equal to --in must fail"
    );
    assert_eq!(
        fs::read(&in_sdf).unwrap(),
        orig_bytes,
        "input SDF bytes must remain 100% untouched on direct --per-atom-out collision"
    );
    assert_no_temp_files(&dir);

    // 2. Symlink and hardlink pointing to --in must fail without modifying input
    #[cfg(unix)]
    {
        let sym_path = dir.join("symlink_to_in.sd");
        std::os::unix::fs::symlink(&in_sdf, &sym_path).unwrap();
        let sym_out = Command::new(ferric_bin())
            .args([
                "chem",
                "--eval",
                "--in",
                in_sdf.to_str().unwrap(),
                "--per-atom-out",
                sym_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !sym_out.status.success(),
            "--per-atom-out symlink to --in must fail"
        );
        assert_eq!(
            fs::read(&in_sdf).unwrap(),
            orig_bytes,
            "input SDF bytes must remain 100% untouched on symlink collision"
        );
        assert_no_temp_files(&dir);

        let hard_path = dir.join("hardlink_to_in.sd");
        fs::hard_link(&in_sdf, &hard_path).unwrap();
        let hard_out = Command::new(ferric_bin())
            .args([
                "chem",
                "--eval",
                "--in",
                in_sdf.to_str().unwrap(),
                "--per-atom-out",
                hard_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !hard_out.status.success(),
            "--per-atom-out hardlink to --in must fail"
        );
        assert_eq!(
            fs::read(&in_sdf).unwrap(),
            orig_bytes,
            "input SDF bytes must remain 100% untouched on hardlink collision"
        );
        assert_no_temp_files(&dir);
    }

    // 3. Failed --eval must not create destination file or leave temp files behind
    let empty_sdf = dir.join("empty.sd");
    fs::write(&empty_sdf, "").unwrap();
    let aborted_out = dir.join("should_not_exist.tsv");
    let fail_eval = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            empty_sdf.to_str().unwrap(),
            "--per-atom-out",
            aborted_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!fail_eval.status.success());
    assert!(
        !aborted_out.exists(),
        "aborted --eval must not create --per-atom-out destination"
    );
    assert_no_temp_files(&dir);

    // 4. Valid --eval atomically writes destination and leaves no temp files
    let ok_out = dir.join("ok_per_atom.tsv");
    let ok_eval = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            in_sdf.to_str().unwrap(),
            "--per-atom-out",
            ok_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ok_eval.status.success(),
        "valid --eval failed: {}",
        String::from_utf8_lossy(&ok_eval.stderr)
    );
    assert!(ok_out.exists());
    let tsv = fs::read_to_string(&ok_out).unwrap();
    assert!(tsv.starts_with("mol_id\tinchikey\t"));
    assert_no_temp_files(&dir);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_r3_p2_7_non_ascii_inchikey_does_not_panic() {
    let dir = env::temp_dir().join(format!("ferric_chem_r3_p2_7_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Byte 14 falls inside the 2-byte UTF-8 character 'é' (13 ASCII bytes + 'é' + "XYZ")
    let sdf_non_ascii_ik = "\
EthanolUtf8Ik
  FERRIC_TEST

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2500    1.2990    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
>  <nmrshiftdb2 ID>
40001

>  <InChIKey>
ABCDEFGHIJKLM\u{00E9}XYZ

>  <Solvent>
0:CDCl3

>  <Spectrum 13C 0>
18.4;0;0|58.2;0;1

$$$$
";
    let sdf_path = dir.join("utf8_ik.sd");
    let tsv_path = dir.join("utf8_ik.tsv");
    fs::write(&sdf_path, sdf_non_ascii_ik).unwrap();

    let out = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--per-atom-out",
            tsv_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "non-ASCII InChIKey must not panic: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tsv = fs::read_to_string(&tsv_path).unwrap();
    assert!(tsv.contains("40001\t"));
    assert!(!tsv.contains("ABCDEFGHIJKLM"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_r3_p2_12_rejects_ignored_weights_and_hose_table() {
    let dir = env::temp_dir().join(format!("ferric_chem_r3_p2_12_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let sdf_path = dir.join("syn.sd");
    fs::write(&sdf_path, synthetic_v2000_sdf_fixture()).unwrap();
    let onmr_path = dir.join("syn.onmr");
    let build_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--build-hose",
            "--in",
            sdf_path.to_str().unwrap(),
            "--out",
            onmr_path.to_str().unwrap(),
            "--min-sphere",
            "0",
            "--min-count",
            "1",
        ])
        .output()
        .unwrap();
    assert!(build_out.status.success());

    let shipped_gnn = repo_root().join("crates/nmr-core/data/nmr_gnn_v2.bin");
    let gnn_str = shipped_gnn.to_str().unwrap();
    let onmr_str = onmr_path.to_str().unwrap();
    let sdf_str = sdf_path.to_str().unwrap();

    let rejected_cases: Vec<Vec<&str>> = vec![
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "hose",
            "--gnn-weights",
            gnn_str,
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "additivity",
            "--gnn-weights",
            gnn_str,
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "gnn",
            "--hose-table",
            onmr_str,
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "additivity",
            "--hose-table",
            onmr_str,
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_str,
            "--predictor",
            "hose",
            "--gnn-weights",
            gnn_str,
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_str,
            "--predictor",
            "gnn",
            "--hose-table",
            onmr_str,
        ],
    ];
    for args in rejected_cases {
        let out = Command::new(ferric_bin()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "ignored custom artifact flags must be rejected: {args:?}"
        );
    }

    let accepted_cases: Vec<Vec<&str>> = vec![
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "gnn",
            "--gnn-weights",
            gnn_str,
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "hose",
            "--hose-table",
            onmr_str,
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "ensemble",
            "--gnn-weights",
            gnn_str,
            "--hose-table",
            onmr_str,
        ],
    ];
    for args in accepted_cases {
        let out = Command::new(ferric_bin()).args(&args).output().unwrap();
        assert!(
            out.status.success(),
            "compatible custom artifact flags must succeed: {args:?}, stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_eval_accepts_over_128_heavy_atom_macrocycle_sdf() {
    use nmr_core::chem_analyt::AnalytMol;
    use nmr_core::chem_mol::{clean_2d, parse_smiles, write_mol_v2000};

    let dir = env::temp_dir().join(format!("ferric_chem_gt128_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 143-heavy-atom macrocycle (> 128, <= MAX_ATOMS=512)
    let smi = "O=C1NC(Cc2ccc(O)c(F)c2)C(=O)NC(Cc2ccc(OC)c(Br)c2)C(=O)OC(C)C(=O)NC(Cc2c[nH]c3ccccc23)C(=O)NC(CCCCNC(=O)c2ccncc2)C(=O)NC(CC(=O)O)C(=O)NC(c2ccc(S(=O)(=O)N3CCOCC3)cc2)C(=O)NCC(=O)NC(Cc2ccc(O)cc2)C(=O)NC(Cc2ccc(O)cc2)C(=O)NC(CC(C)C)C(=O)NC(C(=O)O)C(=O)OCCOCCOCC1";
    let mut mol = parse_smiles(smi).unwrap();
    clean_2d(&mut mol);
    assert!(mol.atoms.len() > 128 && mol.atoms.len() <= 512);
    let analyt = AnalytMol::from(&mol);
    let ch_atom_idx = (0..analyt.atoms.len())
        .find(|&i| analyt.atoms[i].element == "C" && analyt.total_h_count(i) > 0)
        .unwrap();
    let mol_block = write_mol_v2000(&mol).unwrap();
    let sdf_text = format!(
        "{mol_block}>  <nmrshiftdb2 ID>\n999143\n\n>  <Solvent>\n0:DMSO-d6\n\n>  <Spectrum 13C 0>\n129.0;0;{ch_atom_idx}\n\n>  <Spectrum 1H 0>\n7.10;0;{ch_atom_idx}\n\n$$$$\n"
    );
    let sdf_path = dir.join("macrocycle_gt128.sd");
    fs::write(&sdf_path, sdf_text).unwrap();

    let eval_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--predictor",
            "gnn",
        ])
        .output()
        .expect("run ferric chem --eval on >128 heavy atom macrocycle");
    assert!(
        eval_out.status.success(),
        "ferric chem --eval must accept >128 heavy-atom molecule up to MAX_ATOMS=512: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&eval_out.stdout);
    assert!(
        stdout.contains("solvent_groups=1")
            && stdout.contains("accepted_spectra=1")
            && stdout.contains("13C              1/1")
            && stdout.contains("ALL_1H           1/1"),
        "expected solvent_groups=1 and 1/1 13C + 1/1 1H evaluated in stdout:\n{stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_chem_scaffolds_table_cli_flag_load_scaling_and_rejection() {
    use nmr_core::chem_analyt::nmr_gnn::TrainScaffoldTable;
    use nmr_core::chem_mol::{clean_2d, parse_smiles, write_mol_v2000};

    let dir = env::temp_dir().join(format!("ferric_chem_scaf_cli_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let empty_scaf_path = dir.join("empty_scaffolds.bin");
    let empty_bytes = TrainScaffoldTable::from_hashes(Vec::new())
        .to_bytes()
        .expect("serialize empty scaffold table");
    fs::write(&empty_scaf_path, empty_bytes).unwrap();

    let corrupt_scaf_path = dir.join("corrupt_scaffolds.bin");
    fs::write(&corrupt_scaf_path, b"BAD_FERRSCAF_PAYLOAD").unwrap();

    let shipped_scaf = repo_root().join("crates/nmr-core/data/nmr_train_scaffolds_v2.bin");
    let shipped_gnn = repo_root().join("crates/nmr-core/data/nmr_gnn_v2.bin");

    // Benzene (cyclic Murcko scaffold present in shipped training scaffolds -> seen vs novel via empty table)
    let mut mol = parse_smiles("c1ccccc1").unwrap();
    clean_2d(&mut mol);
    let mol_block = write_mol_v2000(&mol).unwrap();
    let sdf_text = format!(
        "{mol_block}>  <nmrshiftdb2 ID>\n888001\n\n>  <Solvent>\n0:CDCl3\n\n>  <Spectrum 13C 0>\n128.4;0;0\n\n>  <Spectrum 1H 0>\n7.36;0;0\n\n$$$$\n"
    );
    let sdf_path = dir.join("benzene_eval.sd");
    fs::write(&sdf_path, sdf_text).unwrap();

    let seen_tsv = dir.join("seen_eval.tsv");
    let novel_tsv = dir.join("novel_eval.tsv");
    for (scaf_path, out_tsv) in [(&shipped_scaf, &seen_tsv), (&empty_scaf_path, &novel_tsv)] {
        let out = Command::new(ferric_bin())
            .args([
                "chem",
                "--eval",
                "--in",
                sdf_path.to_str().unwrap(),
                "--predictor",
                "gnn",
                "--gnn-weights",
                shipped_gnn.to_str().unwrap(),
                "--scaffolds-table",
                scaf_path.to_str().unwrap(),
                "--per-atom-out",
                out_tsv.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ferric chem --eval --scaffolds-table must succeed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let parse_tsv_map = |p: &PathBuf| -> std::collections::HashMap<String, (f64, f64)> {
        let txt = fs::read_to_string(p).unwrap();
        let mut map = std::collections::HashMap::new();
        for line in txt.lines().skip(1) {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() >= 10 {
                let nuc = cols[4].to_string();
                let pred: f64 = cols[8].parse().unwrap();
                let sd: f64 = cols[9].parse().unwrap();
                map.insert(nuc, (pred, sd));
            }
        }
        map
    };
    let seen_map = parse_tsv_map(&seen_tsv);
    let novel_map = parse_tsv_map(&novel_tsv);
    for nuc in ["13C", "1H"] {
        let (mu_s, sd_s) = seen_map[nuc];
        let (mu_n, sd_n) = novel_map[nuc];
        assert!(
            (mu_s - mu_n).abs() < 1e-6,
            "{nuc} mu must match across scaffold tables"
        );
        assert!(
            sd_n > sd_s,
            "novel scaffold table must inflate {nuc} sd_ppm: novel={sd_n} vs seen={sd_s}"
        );
    }

    // Info mode accepts --scaffolds-table cleanly
    let info_out = Command::new(ferric_bin())
        .args([
            "chem",
            "--smiles",
            "c1ccccc1",
            "--predictor",
            "ensemble",
            "--scaffolds-table",
            shipped_scaf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        info_out.status.success(),
        "info mode --scaffolds-table failed: {}",
        String::from_utf8_lossy(&info_out.stderr)
    );

    // Rejected combinations & fail-closed invalid/missing scaffold table checks
    let onmr_tmp = dir.join("dummy.onmr");
    let missing_scaf_path = dir.join("missing_scaffolds.bin");
    let rejected_cases: Vec<Vec<&str>> = vec![
        vec![
            "chem",
            "--build-hose",
            "--in",
            sdf_path.to_str().unwrap(),
            "--out",
            onmr_tmp.to_str().unwrap(),
            "--scaffolds-table",
            shipped_scaf.to_str().unwrap(),
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "hose",
            "--scaffolds-table",
            shipped_scaf.to_str().unwrap(),
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--predictor",
            "additivity",
            "--scaffolds-table",
            shipped_scaf.to_str().unwrap(),
        ],
        vec![
            "chem",
            "--eval",
            "--in",
            sdf_path.to_str().unwrap(),
            "--predictor",
            "hose",
            "--scaffolds-table",
            shipped_scaf.to_str().unwrap(),
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--scaffolds-table",
            corrupt_scaf_path.to_str().unwrap(),
        ],
        vec![
            "chem",
            "--smiles",
            "CCO",
            "--scaffolds-table",
            missing_scaf_path.to_str().unwrap(),
        ],
    ];
    for args in rejected_cases {
        let out = Command::new(ferric_bin()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit for invalid/incompatible --scaffolds-table case: {args:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_m4_chem_rejects_unsupported_structure_extensions() {
    let dir = env::temp_dir().join(format!("ferric_chem_m4_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    for name in ["foo.cdxml", "foo.cdx", "foo.oct", "foo.unknown"] {
        let path = dir.join(name);
        fs::write(&path, "CCO\n").unwrap();
        let out = Command::new(ferric_bin())
            .args(["chem", "--input", path.to_str().unwrap()])
            .output()
            .expect("run ferric chem --input");
        assert!(
            !out.status.success(),
            "expected non-zero exit for unsupported extension {name}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unsupported structure file format"),
            "expected unsupported format error for {name}, got stderr: {stderr}"
        );
    }

    let smi_path = dir.join("ethanol.smi");
    fs::write(&smi_path, "CCO\n").unwrap();
    let ok_out = Command::new(ferric_bin())
        .args(["chem", "--input", smi_path.to_str().unwrap()])
        .output()
        .expect("run ferric chem --input ethanol.smi");
    assert!(
        ok_out.status.success(),
        "expected .smi input to succeed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(
        stdout.contains("=== FERRIC Chemical Structure & 1D NMR Report ==="),
        "expected updated FERRIC report header, got:\n{stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_t32_5_chem_cli_inchi_import_and_honest_structure_id() {
    let ok_out = Command::new(ferric_bin())
        .args(["chem", "--inchi", "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"])
        .output()
        .expect("run ferric chem --inchi ethanol");
    assert!(
        ok_out.status.success(),
        "expected valid InChI to succeed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(stdout.contains("C2H6O"), "missing formula in:\n{stdout}");
    assert!(
        stdout.contains("CCO"),
        "missing canonical SMILES in:\n{stdout}"
    );
    assert!(
        stdout.contains("Structure ID:") && stdout.contains("FERRIC-STRUCT:"),
        "expected honest Structure ID label in:\n{stdout}"
    );
    assert!(
        stdout.contains("Structure Hash:") && stdout.contains("FERRIC-HASH-"),
        "expected honest Structure Hash label in:\n{stdout}"
    );

    let bad_out = Command::new(ferric_bin())
        .args(["chem", "--inchi", "FERRIC-STRUCT:C2H6O:deadbeef"])
        .output()
        .expect("run ferric chem --inchi FERRIC-STRUCT");
    assert!(
        !bad_out.status.success(),
        "expected one-way FERRIC-STRUCT ID to fail closed on --inchi"
    );
}

#[test]
fn test_phase38_terminal_alkene_cli_info_acs_and_json() {
    let out = Command::new(ferric_bin())
        .args([
            "chem",
            "info",
            "--smiles",
            "C=CC/N=C(\\C)c1ccccc1",
            "--solvent",
            "CDCl3",
            "--mhz",
            "500",
            "--json",
        ])
        .output()
        .expect("run ferric chem info --json");
    assert!(
        out.status.success(),
        "ferric chem info failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse chem info json");
    let acs = val["h1_acs"].as_str().expect("h1_acs string");
    assert!(acs.contains("ddt, J = 17.2, 10.4, 6.8 Hz, 1H"), "acs={acs}");
    assert!(acs.contains("dd, J = 17.2, 1.6 Hz, 1H"), "acs={acs}");
    assert!(acs.contains("dd, J = 10.4, 1.6 Hz, 1H"), "acs={acs}");

    let sigs = val["h1"]["signals"].as_array().expect("h1.signals array");
    let labels: Vec<&str> = sigs
        .iter()
        .filter_map(|s| s["group_label"].as_str())
        .collect();
    assert!(labels.contains(&"=CH2 (trans)"), "labels={labels:?}");
    assert!(labels.contains(&"=CH2 (cis)"), "labels={labels:?}");

    // Ethylene control stays a single 4H singlet.
    let eth_out = Command::new(ferric_bin())
        .args([
            "chem",
            "info",
            "--smiles",
            "C=C",
            "--solvent",
            "CDCl3",
            "--mhz",
            "500",
            "--json",
        ])
        .output()
        .expect("run ferric chem info C=C");
    assert!(eth_out.status.success());
    let eth: serde_json::Value = serde_json::from_slice(&eth_out.stdout).expect("parse C=C json");
    let eth_acs = eth["h1_acs"].as_str().expect("eth h1_acs");
    assert!(eth_acs.contains("(s, 4H)"), "eth_acs={eth_acs}");
}
