//! End-to-end CLI integration tests for `ferric chem` small-molecule NMR prediction,
//! `--predictor`, `--details`, `--hose-table`, `--gnn-weights`, `--build-hose`, and `--eval`.
//!
//! # Clean-Room Provenance
//! - Bremser, W. *Anal. Chim. Acta* **1978**, 103, 355–365 (HOSE codes).
//! - Steinbeck, C.; Krause, S.; Kuhn, S. *J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739.
//! - Jonas, E.; Kuhn, S. *J. Cheminform.* **2019**, 11, 50 & Hu, W. et al. *ICLR* **2020** (`GINE`).

#[path = "../src/chem_cmd.rs"]
mod chem_cmd;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{self, Command};

use nmr_core::octet_analyt::nmr_gnn::{GineEnsemble, GnnBundleMetadata, NmrGnnBundle};
use nmr_core::octet_analyt::nmr_predict::OnmrTables;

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

    // Corrupt / SHA-256 tampered --gnn-weights
    let shipped_gnn = repo_root().join("crates/nmr-core/data/nmr_gnn_v1.bin");
    let mut tampered = fs::read(&shipped_gnn).expect("read shipped nmr_gnn_v1.bin");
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
