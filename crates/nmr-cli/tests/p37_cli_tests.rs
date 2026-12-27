//! Phase 37 CLI integration tests:
//! - `ferric conformers` pure-Rust 3D conformer generation (`sdf`, `xyz`, `json`, `--out`, determinism, Boltzmann `N_eff`)
//! - `REQUEST_02` unfamiliar-chemistry warning surfacing in `ferric chem info`, `ferric chem nmr`,
//!   `ferric chem hetero`, and `ferric heteronuclei` (both human text and `--json`).

use std::env;
use std::fs;
use std::process::{self, Command};

use serde_json::Value;

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

#[test]
fn test_conformers_cli_json_sdf_xyz_and_determinism() {
    let dir = env::temp_dir().join(format!("ferric_conformers_cli_{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. JSON output from SMILES + determinism across identical seeds
    let j1 = Command::new(ferric_bin())
        .args([
            "conformers",
            "--smiles",
            "CCCC",
            "--n-conformers",
            "4",
            "--seed",
            "42",
            "--format",
            "json",
        ])
        .output()
        .expect("run ferric conformers json 1");
    assert!(
        j1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&j1.stderr)
    );
    let stderr1 = String::from_utf8_lossy(&j1.stderr);
    assert!(
        stderr1.contains("N_eff="),
        "stderr missing N_eff: {stderr1}"
    );
    assert!(
        stderr1.contains("298.15 K"),
        "stderr missing default temp: {stderr1}"
    );

    let v1: Value = serde_json::from_slice(&j1.stdout).expect("valid conformers JSON");
    assert_eq!(v1["seed"], 42);
    assert!((v1["temperature_k"].as_f64().unwrap() - 298.15).abs() < 1e-6);
    let n_conf = v1["n_conformers"].as_u64().unwrap() as usize;
    assert!((1..=4).contains(&n_conf));
    assert_eq!(v1["conformers"].as_array().unwrap().len(), n_conf);
    let weights: Vec<f64> = v1["boltzmann_weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_f64().unwrap())
        .collect();
    let wsum: f64 = weights.iter().sum();
    assert!((wsum - 1.0).abs() <= 1e-9, "weights sum={wsum}");
    let n_eff = v1["n_eff"].as_f64().unwrap();
    assert!(
        n_eff >= 1.0 - 1e-9 && n_eff <= n_conf as f64 + 1e-9,
        "invalid n_eff={n_eff}"
    );
    // Relative energy of first (lowest-energy) conformer is 0.
    assert!(v1["rel_energies_kcal_mol"][0].as_f64().unwrap().abs() <= 1e-9);

    let j2 = Command::new(ferric_bin())
        .args([
            "conformers",
            "--smiles",
            "CCCC",
            "--n-conformers",
            "4",
            "--seed",
            "42",
            "--format",
            "json",
        ])
        .output()
        .expect("run ferric conformers json 2");
    assert!(j2.status.success());
    let v2: Value = serde_json::from_slice(&j2.stdout).unwrap();
    assert_eq!(v1["energies_kcal_mol"], v2["energies_kcal_mol"]);
    assert_eq!(v1["boltzmann_weights"], v2["boltzmann_weights"]);

    // 2. Default SDF output written via --out, then round-tripped back via --input <file.sdf>
    let sdf_path = dir.join("butane_confs.sdf");
    let sdf_out = Command::new(ferric_bin())
        .args([
            "conformers",
            "--smiles",
            "CCCC",
            "--n-conformers",
            "2",
            "--seed",
            "42",
            "--out",
            sdf_path.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric conformers sdf");
    assert!(
        sdf_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&sdf_out.stderr)
    );
    let sdf_txt = fs::read_to_string(&sdf_path).unwrap();
    assert!(sdf_txt.contains("M  END"));
    assert!(sdf_txt.contains("> <ENERGY_KCAL_MOL>"));
    assert!(sdf_txt.contains("> <BOLTZMANN_WEIGHT>"));
    assert!(sdf_txt.contains("> <N_EFF>"));
    assert!(sdf_txt.contains("$$$$"));

    // 3. Read back from SDF file and emit XYZ
    let xyz_out = Command::new(ferric_bin())
        .args([
            "conformers",
            "--input",
            sdf_path.to_str().unwrap(),
            "--n-conformers",
            "2",
            "--format",
            "xyz",
        ])
        .output()
        .expect("run ferric conformers xyz from sdf");
    assert!(
        xyz_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&xyz_out.stderr)
    );
    let xyz_txt = String::from_utf8_lossy(&xyz_out.stdout);
    assert!(xyz_txt.contains("energy_kcal_mol="));
    assert!(
        xyz_txt
            .lines()
            .next()
            .unwrap()
            .trim()
            .parse::<usize>()
            .unwrap()
            == 14
    );

    // 4. Reject invalid --n-conformers, --max-attempts, and missing input
    let bad_n = Command::new(ferric_bin())
        .args(["conformers", "--smiles", "CC", "--n-conformers", "999"])
        .output()
        .unwrap();
    assert!(!bad_n.status.success());

    let bad_attempts_zero = Command::new(ferric_bin())
        .args(["conformers", "--smiles", "CC", "--max-attempts", "0"])
        .output()
        .unwrap();
    assert!(!bad_attempts_zero.status.success());
    assert!(
        String::from_utf8_lossy(&bad_attempts_zero.stderr).contains("1..=256"),
        "expected cap error message: {}",
        String::from_utf8_lossy(&bad_attempts_zero.stderr)
    );

    let bad_attempts_over = Command::new(ferric_bin())
        .args(["conformers", "--smiles", "CC", "--max-attempts", "257"])
        .output()
        .unwrap();
    assert!(!bad_attempts_over.status.success());
    assert!(
        String::from_utf8_lossy(&bad_attempts_over.stderr).contains("1..=256"),
        "expected cap error message: {}",
        String::from_utf8_lossy(&bad_attempts_over.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_request02_unfamiliar_warnings_in_chem_and_hetero_cli() {
    // 1. Unfamiliar 19F chemistry (Selectfluor, CH3F, DAST) via both `ferric heteronuclei` and `ferric chem hetero`
    for (name, smi, token) in [
        ("CH3F", "CF", "CH3"),
        ("Selectfluor", "F[N+]12CC[N+](CC1)(CC2)CCl", "[N+]"),
        ("DAST", "CCN(CC)S(F)(F)F", "S"),
    ] {
        // JSON mode via `ferric chem hetero`
        let j_out = Command::new(ferric_bin())
            .args([
                "chem",
                "hetero",
                "--smiles",
                smi,
                "--nucleus",
                "19F",
                "--json",
            ])
            .output()
            .expect("run ferric chem hetero json");
        assert!(
            j_out.status.success(),
            "{name} stderr: {}",
            String::from_utf8_lossy(&j_out.stderr)
        );
        let jv: Value = serde_json::from_slice(&j_out.stdout).expect("valid hetero json");
        assert_eq!(jv["uncertainty_calibrated"], false, "{name}");
        assert_eq!(jv["has_unfamiliar_atoms"], true, "{name}");
        let warn = jv["uncertainty_warning"]
            .as_str()
            .expect("uncertainty_warning");
        assert!(
            warn.to_ascii_lowercase().contains("unfamiliar"),
            "{name}: {warn}"
        );
        assert!(
            warn.contains(token),
            "{name}: expected '{token}' in '{warn}'"
        );
        assert!(
            !jv["unfamiliar_atoms"].as_array().unwrap().is_empty(),
            "{name}: empty unfamiliar_atoms"
        );
        let lbl = jv["uncertainty_label"].as_str().unwrap();
        assert!(
            lbl.to_ascii_lowercase().contains("unfamiliar"),
            "{name}: label='{lbl}'"
        );

        // Human text mode via `ferric heteronuclei`
        let t_out = Command::new(ferric_bin())
            .args(["heteronuclei", "--smiles", smi, "--nucleus", "19F"])
            .output()
            .expect("run ferric heteronuclei text");
        assert!(t_out.status.success());
        let txt = String::from_utf8_lossy(&t_out.stdout);
        assert!(
            txt.contains("WARNING:"),
            "{name}: text missing WARNING: {txt}"
        );
        assert!(
            txt.contains("unfamiliar chemistry"),
            "{name}: text missing unfamiliar label: {txt}"
        );
        assert!(
            txt.contains(token),
            "{name}: text missing token '{token}': {txt}"
        );
    }

    // 2. 29Si insufficient_data honestly labeled in `ferric heteronuclei`
    let si_out = Command::new(ferric_bin())
        .args([
            "heteronuclei",
            "--smiles",
            "C[Si](C)(C)C",
            "--nucleus",
            "29Si",
            "--json",
        ])
        .output()
        .expect("run 29Si json");
    assert!(si_out.status.success());
    let siv: Value = serde_json::from_slice(&si_out.stdout).unwrap();
    assert_eq!(siv["uncertainty_calibrated"], false);
    assert_eq!(siv["insufficient_data"], true);
    assert!(siv["uncertainty_warning"].as_str().is_some());

    // 3. `ferric chem info` and `ferric chem nmr` support `--json` and expose familiarity fields cleanly
    for sub in ["info", "nmr"] {
        let out = Command::new(ferric_bin())
            .args([
                "chem",
                sub,
                "--smiles",
                "F[N+]1(CC1)c1ccccc1",
                "--solvent",
                "CDCl3",
                "--json",
            ])
            .output()
            .expect("run ferric chem json");
        assert!(
            out.status.success(),
            "sub={sub} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: Value = serde_json::from_slice(&out.stdout).expect("valid chem json");
        assert!(v.get("has_unfamiliar_atoms").is_some());
        assert!(v.get("uncertainty_calibrated").is_some());
        assert!(v.get("uncertainty_label").is_some());
        assert!(v["h1"]["signals"].is_array());
        assert!(v["c13"]["signals"].is_array());
        // If any unfamiliar atom triggered on 1H/13C, calibrated MUST be false and warning present.
        if v["has_unfamiliar_atoms"] == true {
            assert_eq!(v["uncertainty_calibrated"], false);
            assert!(!v["uncertainty_warnings"].as_array().unwrap().is_empty());
        }
    }

    // 4. Ordinary toluene and ethanol are never falsely flagged on 1H/13C, and since
    //    the 1H/13C familiarity check is disabled (did not beat chance on dev_unseen_v2),
    //    `uncertainty_calibrated` honestly stays false rather than claiming calibration.
    for (name, smi) in [("toluene", "Cc1ccccc1"), ("ethanol", "CCO")] {
        let out = Command::new(ferric_bin())
            .args([
                "chem",
                "info",
                "--smiles",
                smi,
                "--solvent",
                "CDCl3",
                "--json",
            ])
            .output()
            .expect("run ordinary chem info json");
        assert!(out.status.success(), "{name}");
        let tv: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(tv["has_unfamiliar_atoms"], false, "{name}");
        assert_eq!(tv["uncertainty_calibrated"], false, "{name}");
        let lbl = tv["uncertainty_label"].as_str().unwrap_or("");
        assert!(
            lbl.contains("no familiarity check") && !lbl.contains("unavailable"),
            "{name}: unexpected uncertainty_label='{lbl}'"
        );
    }
}

#[test]
fn test_conformers_cli_n_conformers_cap_and_warnings() {
    for target in [1usize, 2, 3] {
        let out = Command::new(ferric_bin())
            .args([
                "conformers",
                "--smiles",
                "CCCCCCCC",
                "--n-conformers",
                &target.to_string(),
                "--seed",
                "42",
                "--format",
                "json",
            ])
            .output()
            .expect("run ferric conformers octane");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        let got = v["n_conformers"].as_u64().unwrap() as usize;
        assert!(
            (1..=target).contains(&got),
            "asked n_conformers={target}, got {got}"
        );
        assert_eq!(v["conformers"].as_array().unwrap().len(), got);
        assert!(v["warnings"].is_array(), "missing warnings field");
        if target == 1 {
            assert_eq!(got, 1);
            assert_eq!(v["boltzmann_weights"].as_array().unwrap().len(), 1);
        }
    }
}
