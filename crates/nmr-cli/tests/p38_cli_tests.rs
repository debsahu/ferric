//! End-to-end CLI integration tests for Phase 38 (`T38.3`):
//! `ferric elucidate --expand-isomers`, `--max-expanded`, `--max-steps`,
//! `--no-ring-shifts`, `--no-linker-reversals`, `--no-fg-swaps`, and `critique`.

use std::fs;
use std::path::PathBuf;
use std::process::{self, Command};

use serde_json::{json, Value};

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "ferric_p38_cli_{tag}_{}_{}",
            process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn test_t38_3_elucidate_expand_isomers_flags_critique_and_errors() {
    let tmp = TempDir::new("expand");

    // 1. --help exposes all new Phase 38 flags.
    let help = Command::new(ferric_bin())
        .args(["elucidate", "--help"])
        .output()
        .expect("run elucidate --help");
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    for flag in [
        "--expand-isomers",
        "--max-expanded",
        "--max-steps",
        "--no-ring-shifts",
        "--no-linker-reversals",
        "--no-fg-swaps",
    ] {
        assert!(help_txt.contains(flag), "missing {flag} in help");
    }

    // 2. --expand-isomers on p-cresol generates o/m/p regioisomers with provenance and critique.
    let cresol_path = tmp.path.join("cresol.json");
    fs::write(
        &cresol_path,
        serde_json::to_string(&json!({
            "candidates": ["Cc1ccc(O)cc1"],
            "observed": {
                "h1_ppm": [7.01, 6.72, 2.26],
                "c13_ppm": [153.4, 130.1, 130.0, 115.2, 20.5]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let exp_out = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            cresol_path.to_str().unwrap(),
            "--expand-isomers",
            "--max-expanded",
            "16",
            "--max-steps",
            "1",
            "--json",
        ])
        .output()
        .expect("run expand isomers");
    assert!(
        exp_out.status.success(),
        "{}",
        String::from_utf8_lossy(&exp_out.stderr)
    );
    let ej: Value = serde_json::from_slice(&exp_out.stdout).expect("parse expand json");
    let gen_cnt = ej["expansion"]["generated_count"].as_u64().unwrap();
    assert!(gen_cnt >= 3, "expected >=3 cresol isomers, got {gen_cnt}");
    assert!(ej["expansion"]["provenance"].is_object());
    assert!(ej["critique"]["verdict"].is_string());

    // 3. Disabling all ring shifts leaves only the seed on p-cresol.
    let no_rs_out = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            cresol_path.to_str().unwrap(),
            "--expand-isomers",
            "--no-ring-shifts",
            "--no-linker-reversals",
            "--no-fg-swaps",
            "--json",
        ])
        .output()
        .expect("run --no-ring-shifts");
    assert!(no_rs_out.status.success());
    let nrj: Value = serde_json::from_slice(&no_rs_out.stdout).expect("parse no-rs json");
    assert_eq!(nrj["expansion"]["generated_count"], 1);

    // 4. Mismatched spectrum triggers critique ScaffoldRestartRequired with banned scaffold.
    let bad_path = tmp.path.join("mismatch.json");
    fs::write(
        &bad_path,
        serde_json::to_string(&json!({
            "candidates": ["CCCC"],
            "observed": {
                "h1_ppm": [7.85, 7.62, 7.48, 10.02],
                "c13_ppm": [192.4, 136.2, 134.5, 129.8]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let bad_txt = Command::new(ferric_bin())
        .args(["elucidate", "--input", bad_path.to_str().unwrap()])
        .output()
        .expect("run mismatch text");
    assert!(bad_txt.status.success());
    let txt = String::from_utf8_lossy(&bad_txt.stdout);
    assert!(
        txt.contains("Excluded scaffold:"),
        "missing suggested excluded scaffold in:\n{txt}"
    );
    assert!(txt.contains("ACYCLIC"), "missing ACYCLIC in:\n{txt}");

    // 5. Out-of-range --max-expanded and --max-steps fail cleanly.
    for bad_args in [
        vec!["elucidate", "--demo", "--max-expanded", "0"],
        vec!["elucidate", "--demo", "--max-expanded", "999"],
        vec!["elucidate", "--demo", "--max-steps", "3"],
    ] {
        let out = Command::new(ferric_bin())
            .args(bad_args)
            .output()
            .expect("run bad flag");
        assert!(!out.status.success());
    }

    // 6. Phase 38 R2 A1: --expand-isomers enforces formula constraint and preserves rejected seeds.
    let a1_path = tmp.path.join("a1_formula.json");
    fs::write(
        &a1_path,
        serde_json::to_string(&json!({
            "candidates": ["CCOC(C)=O", "CCCCO", "NOT_VALID!!!"],
            "formula": "C4H8O2",
            "observed": {
                "h1_ppm": [4.12, 2.04, 1.26],
                "c13_ppm": [171.1, 60.4, 21.0, 14.2]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let a1_out = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            a1_path.to_str().unwrap(),
            "--expand-isomers",
            "--json",
        ])
        .output()
        .expect("run a1 expand");
    assert!(
        a1_out.status.success(),
        "{}",
        String::from_utf8_lossy(&a1_out.stderr)
    );
    let a1j: Value = serde_json::from_slice(&a1_out.stdout).expect("parse a1 json");
    assert_eq!(a1j["expansion"]["rejected_seed_count"], 2);
    assert_eq!(
        a1j["session"]["rejected_candidates"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    for rc in a1j["session"]["ranked_candidates"].as_array().unwrap() {
        assert_eq!(rc["formula"], "C4H8O2");
    }

    // 7. Phase 38 R2 A2: 5 valid seeds with --max-expanded 4 keeps all 5 and sets truncated=true.
    let a2_path = tmp.path.join("a2_cap.json");
    fs::write(
        &a2_path,
        serde_json::to_string(&json!({
            "candidates": ["CCC(=O)OC", "CCCC(=O)O", "CC(C)C(=O)O", "C1COCCO1", "CCOC(=O)C"],
            "formula": "C4H8O2",
            "observed": {
                "h1_ppm": [4.12, 2.04, 1.26],
                "c13_ppm": [171.1, 60.4, 21.0, 14.2]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let a2_out = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--input",
            a2_path.to_str().unwrap(),
            "--expand-isomers",
            "--max-expanded",
            "4",
            "--json",
        ])
        .output()
        .expect("run a2 cap");
    assert!(
        a2_out.status.success(),
        "{}",
        String::from_utf8_lossy(&a2_out.stderr)
    );
    let a2j: Value = serde_json::from_slice(&a2_out.stdout).expect("parse a2 json");
    assert_eq!(a2j["expansion"]["truncated"], true);
    assert_eq!(
        a2j["session"]["ranked_candidates"]
            .as_array()
            .unwrap()
            .len(),
        5
    );
    assert_eq!(
        a2j["session"]["ranked_candidates"][0]["canonical_smiles"],
        "CCOC(C)=O"
    );

    // 8. Phase 38 R2 B4: unknown peak field 'integration' fails cleanly.
    let b4_path = tmp.path.join("b4_typo.json");
    fs::write(
        &b4_path,
        serde_json::to_string(&json!({
            "candidates": ["CCOC(=O)C"],
            "observed": {
                "h1_peaks": [{"shift_ppm": 4.12, "integration": 2}]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let b4_out = Command::new(ferric_bin())
        .args(["elucidate", "--input", b4_path.to_str().unwrap()])
        .output()
        .expect("run b4 typo");
    assert!(
        !b4_out.status.success(),
        "expected unknown field 'integration' to fail"
    );

    // 9. Phase 38 R3 C2: legacy unknown top-level, observed, and 2D fields succeed with warnings.
    let c2_path = tmp.path.join("c2_legacy.json");
    fs::write(
        &c2_path,
        serde_json::to_string(&json!({
            "name": "sample 1",
            "comment": "legacy note",
            "$schema": "https://example.com/elucidate.json",
            "candidates": ["CCOC(=O)C", "CCC(=O)OC"],
            "observed": {
                "solvent": "CDCl3",
                "h1_ppm": [4.12, 2.04, 1.26],
                "c13_ppm": [171.1, 60.4, 21.0, 14.2],
                "hsqc": [{"f2_ppm": 4.12, "f1_ppm": 60.4, "intensity": 100.0}]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let c2_out = Command::new(ferric_bin())
        .args(["elucidate", "--input", c2_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run c2 legacy json");
    assert!(
        c2_out.status.success(),
        "legacy unknown fields must warn, not fail: {}",
        String::from_utf8_lossy(&c2_out.stderr)
    );
    let c2j: Value = serde_json::from_slice(&c2_out.stdout).expect("parse c2 json");
    let warns = c2j["warnings"].as_array().expect("warnings array");
    let warn_joined = warns
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(" | ");
    for name in ["name", "comment", "$schema", "solvent", "intensity"] {
        assert!(
            warn_joined.contains(name),
            "missing warning for '{name}' in: {warn_joined}"
        );
    }

    // 10. Phase 38 R3 D1: JSON example in docs/manual/14-structure-elucidation-and-heteronuclei.md runs cleanly with zero warnings.
    let man_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/manual/14-structure-elucidation-and-heteronuclei.md");
    let man_md = fs::read_to_string(&man_path).expect("read manual ch 14");
    let json_start = man_md
        .find("```json\n")
        .expect("json code fence in manual ch 14")
        + "```json\n".len();
    let json_end = json_start
        + man_md[json_start..]
            .find("\n```")
            .expect("closing fence in manual ch 14");
    let manual_json = &man_md[json_start..json_end];
    let d1_path = tmp.path.join("d1_manual.json");
    fs::write(&d1_path, manual_json).unwrap();
    let d1_out = Command::new(ferric_bin())
        .args(["elucidate", "--input", d1_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run manual ch 14 json example");
    assert!(
        d1_out.status.success(),
        "manual ch 14 JSON example failed: {}",
        String::from_utf8_lossy(&d1_out.stderr)
    );
    let d1j: Value = serde_json::from_slice(&d1_out.stdout).expect("parse d1 json");
    assert_eq!(
        d1j["warnings"].as_array().map(Vec::len),
        Some(0),
        "manual ch 14 JSON example emitted warnings: {:?}",
        d1j["warnings"]
    );
}
