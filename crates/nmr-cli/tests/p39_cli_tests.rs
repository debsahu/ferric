//! CLI & MCP integration tests for Phase 39 (`ferric generate`, `ferric elucidate --generate`,
//! and MCP `generate_structures`).

use std::process::Command;

use serde_json::{json, Value};

use nmr_core::mcp::{handle_mcp_json_request, McpSecurityPolicy, McpServer};

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

#[test]
fn cli_generate_exhaustive_and_truncated_json() {
    let out = Command::new(ferric_bin())
        .args([
            "generate",
            "--formula",
            "C4H8O",
            "--mode",
            "exhaustive",
            "--json",
        ])
        .output()
        .expect("run ferric generate");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid json");
    assert_eq!(val["formula"], "C4H8O");
    assert_eq!(val["status"], "Exhaustive");
    assert_eq!(val["violations_are_upper_bounds"], false);
    assert_eq!(val["structures"].as_array().unwrap().len(), 26);

    let out_cap = Command::new(ferric_bin())
        .args([
            "generate",
            "--formula",
            "C4H8O",
            "--mode",
            "exhaustive",
            "--max-candidates",
            "5",
            "--json",
        ])
        .output()
        .expect("run ferric generate truncated");
    assert!(out_cap.status.success());
    let v_cap: Value = serde_json::from_slice(&out_cap.stdout).expect("valid json");
    assert_eq!(v_cap["status"], "StoppedAtCandidateLimit");
    assert_eq!(v_cap["structures"].as_array().unwrap().len(), 5);
}

#[test]
fn cli_elucidate_with_generate_flag() {
    let out = Command::new(ferric_bin())
        .args([
            "elucidate",
            "--generate",
            "--formula",
            "C3H6O",
            "--gen-max-candidates",
            "9",
            "--json",
        ])
        .output()
        .expect("run ferric elucidate --generate");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).expect("valid json");
    assert_eq!(val["generation"]["formula"], "C3H6O");
    assert_eq!(val["generation"]["generated_count"], 9);
    assert!(!val["session"]["ranked_candidates"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn mcp_generate_structures_tool_works_read_only() {
    let ws = std::env::temp_dir().join(format!("ferric_p39_mcp_{}", std::process::id()));
    std::fs::create_dir_all(&ws).unwrap();
    let policy = McpSecurityPolicy::read_only([&ws]).unwrap();
    let mut server = McpServer::new(policy);

    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "generate_structures",
            "arguments": {
                "formula": "C3H8O",
                "mode": "exhaustive"
            }
        }
    });
    let resp_str = handle_mcp_json_request(&mut server, &req.to_string()).unwrap();
    let resp: Value = serde_json::from_str(&resp_str).unwrap();
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let payload: Value = serde_json::from_str(text).unwrap();
    assert_eq!(payload["formula"], "C3H8O");
    assert_eq!(payload["status"], "Exhaustive");
    assert_eq!(payload["structures"].as_array().unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn mcp_v2_v6_absurd_formula_c60h60_and_strict_validation() {
    let ws = std::env::temp_dir().join(format!("ferric_p39_mcp_v6_{}", std::process::id()));
    std::fs::create_dir_all(&ws).unwrap();
    let policy = McpSecurityPolicy::read_only([&ws]).unwrap();
    let mut server = McpServer::new(policy);

    let call = |srv: &mut McpServer, args: Value| -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": "generate_structures", "arguments": args }
        });
        let raw = handle_mcp_json_request(srv, &req.to_string()).unwrap();
        serde_json::from_str(&raw).unwrap()
    };

    // V2: absurd large formula returns error instead of aborting.
    let r_big = call(&mut server, json!({ "formula": "C99999999H4" }));
    assert_eq!(r_big["result"]["isError"], true);

    // V6: C60H60 returns promptly under default max_nodes/max_time_ms limits.
    let t0 = std::time::Instant::now();
    let r_c60 = call(&mut server, json!({ "formula": "C60H60" }));
    assert!(
        t0.elapsed().as_secs_f64() < 10.0,
        "C60H60 blocked too long: {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(r_c60["result"]["isError"], false);

    // V6: strict type, range, and unknown-key rejection.
    for bad in [
        json!({ "formula": "C4H8O", "max_candidates": "3" }),
        json!({ "formula": "C4H8O", "mode": 7 }),
        json!({ "formula": "C4H8O", "seed": -1 }),
        json!({ "formula": "C4H8O", "max_hmbc_violations": -1 }),
        json!({ "formula": "C4H8O", "unknown_field": true }),
    ] {
        let r_bad = call(&mut server, bad.clone());
        assert_eq!(
            r_bad["result"]["isError"], true,
            "expected invalid_arguments for {bad}"
        );
    }

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn u1_u3_cli_help_defaults_and_no_observed_note() {
    let bin = env!("CARGO_BIN_EXE_ferric");

    // U1/U3: `ferric elucidate --help` must match code defaults (500 / 500000).
    let help = std::process::Command::new(bin)
        .args(["elucidate", "--help"])
        .output()
        .expect("run ferric elucidate --help");
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(
        help_txt.contains("[default: 500]"),
        "help text must show --gen-max-candidates [default: 500]: {help_txt}"
    );
    assert!(
        help_txt.contains("[default: 500000]"),
        "help text must show --gen-max-nodes [default: 500000]: {help_txt}"
    );

    // Small item #4: elucidate --generate with no observed spectra prints explicit note.
    let no_obs = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--generate",
            "--formula",
            "C4H8O",
            "--gen-max-candidates",
            "5",
        ])
        .output()
        .expect("run ferric elucidate --generate C4H8O");
    assert!(no_obs.status.success());
    let out_txt = String::from_utf8_lossy(&no_obs.stdout);
    assert!(
        out_txt.contains("no observed NMR spectra supplied"),
        "expected explicit no-observed note, got:\n{out_txt}"
    );
    // U3: candidate cap truncation surfaced explicitly next to ranking.
    assert!(
        out_txt.contains("WARNING (cap):"),
        "expected truncation warning next to ranking, got:\n{out_txt}"
    );
}

#[test]
fn w1_generate_default_500_cap_warning_and_zero_rejection() {
    let bin = env!("CARGO_BIN_EXE_ferric");

    // W1: `ferric generate --help` documents flag defaults matching code.
    let help = std::process::Command::new(bin)
        .args(["generate", "--help"])
        .output()
        .expect("run ferric generate --help");
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(help_txt.contains("[default: 500]"), "help:\n{help_txt}");
    assert!(help_txt.contains("[default: auto]"), "help:\n{help_txt}");

    // W1: `--max-candidates 0` rejected with non-zero exit (matching MCP).
    let zero = std::process::Command::new(bin)
        .args(["generate", "--formula", "C4H8O", "--max-candidates", "0"])
        .output()
        .expect("run ferric generate --max-candidates 0");
    assert!(!zero.status.success(), "expected non-zero exit for 0 cap");

    // W1: default `max_candidates=500` stops cleanly on C8H10O with WARNING (cap).
    let gen_txt = std::process::Command::new(bin)
        .args(["generate", "--formula", "C8H10O"])
        .output()
        .expect("run ferric generate --formula C8H10O");
    assert!(gen_txt.status.success());
    let stdout = String::from_utf8_lossy(&gen_txt.stdout);
    assert!(
        stdout.contains("count=500"),
        "expected default count=500, got:\n{}",
        &stdout[..stdout.len().min(400)]
    );
    assert!(
        stdout.contains("WARNING (cap): generation stopped at max_candidates (500 returned)"),
        "expected WARNING (cap) line, got:\n{}",
        &stdout[..stdout.len().min(400)]
    );
}

#[test]
fn w2_elucidate_ranked_smiles_canonical_convergence() {
    let bin = env!("CARGO_BIN_EXE_ferric");
    let ws = std::env::temp_dir().join(format!("ferric_w2_canon_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    for (a, b) in [
        ("COc1cccc2c1CC=C2", "COc2cccc1C=CCc12"),
        ("Cc1ccccc1C1OCCC1Cl", "Cc2ccccc2C1OCCC1Cl"),
    ] {
        let run_one = |smi: &str, tag: &str| -> (String, String) {
            let p = ws.join(format!("{tag}.json"));
            std::fs::write(&p, serde_json::json!({ "candidates": [smi] }).to_string()).unwrap();
            let out = std::process::Command::new(bin)
                .args(["elucidate", "--input", p.to_str().unwrap(), "--json"])
                .output()
                .expect("run ferric elucidate");
            assert!(out.status.success());
            let d: Value = serde_json::from_slice(&out.stdout).unwrap();
            let c = &d["session"]["ranked_candidates"][0];
            (
                c["smiles"].as_str().unwrap().to_string(),
                c["canonical_smiles"].as_str().unwrap().to_string(),
            )
        };
        let (sa, ca) = run_one(a, "a");
        let (sb, cb) = run_one(b, "b");
        assert_eq!(sa, ca, "smiles must equal canonical_smiles for {a}");
        assert_eq!(sb, cb, "smiles must equal canonical_smiles for {b}");
        assert_eq!(sa, sb, "different spellings {a} vs {b} must converge");
    }

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn x2_elucidate_gen_max_candidates_bounds_check() {
    let bin = env!("CARGO_BIN_EXE_ferric");

    for bad in ["0", "6000", "50000"] {
        let out = std::process::Command::new(bin)
            .args([
                "elucidate",
                "--generate",
                "--formula",
                "C4H8O",
                "--gen-max-candidates",
                bad,
            ])
            .output()
            .expect("run ferric elucidate --gen-max-candidates");
        assert!(
            !out.status.success(),
            "expected non-zero exit for --gen-max-candidates {bad}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("1..=5000"),
            "expected clear range error for {bad}, got stderr: {stderr}"
        );
    }

    // N1/N2: verify unified truncation wording on C8H10O with --gen-max-candidates 550.
    let out = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--generate",
            "--formula",
            "C8H10O",
            "--gen-max-candidates",
            "550",
        ])
        .output()
        .expect("run ferric elucidate C8H10O 550");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(
            "WARNING (cap):    generation stopped at max_candidates (550 returned); additional valid isomers may exist"
        ),
        "expected unified truncation wording, got:\n{}",
        &stdout[..stdout.len().min(900)]
    );
    assert!(
        stdout.contains("550 generated (500 kept, 50 set aside), 500 ranked (0 filtered)."),
        "expected Z1 note, got:\n{}",
        &stdout[..stdout.len().min(900)]
    );
}

#[test]
fn z1_elucidate_note_separates_supplied_from_generated_counts() {
    let bin = env!("CARGO_BIN_EXE_ferric");
    let ws = std::env::temp_dir().join(format!("ferric_z1_note_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    // Case 1: 3 invalid user-supplied candidates + --gen-max-candidates 550 on C8H10O.
    // 550 generated (500 kept, 50 set aside) + 3 supplied = 503 scored, 500 ranked (3 filtered).
    let p1 = ws.join("case1.json");
    std::fs::write(
        &p1,
        serde_json::json!({
            "candidates": ["NOT_A_SMILES_1", "NOT_A_SMILES_2", "NOT_A_SMILES_3"],
            "formula": "C8H10O"
        })
        .to_string(),
    )
    .unwrap();
    let out1 = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--input",
            p1.to_str().unwrap(),
            "--generate",
            "--gen-max-candidates",
            "550",
        ])
        .output()
        .expect("run ferric elucidate Z1 case 1");
    assert!(out1.status.success());
    let txt1 = String::from_utf8_lossy(&out1.stdout);
    assert!(
        txt1.contains(
            "550 generated (500 kept, 50 set aside) + 3 supplied (3 kept) = 503 scored, 500 ranked (3 filtered)."
        ),
        "unexpected Z1 case 1 NOTE:\n{}",
        &txt1[..txt1.len().min(900)]
    );

    // Case 2: 1 invalid user-supplied candidate + --gen-max-candidates 500 on C8H10O.
    // Never prints self-contradictory "500 generated; 501 passed to scoring".
    let p2 = ws.join("case2.json");
    std::fs::write(
        &p2,
        serde_json::json!({
            "candidates": ["NOT_A_SMILES_1"],
            "formula": "C8H10O"
        })
        .to_string(),
    )
    .unwrap();
    let out2 = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--input",
            p2.to_str().unwrap(),
            "--generate",
            "--gen-max-candidates",
            "500",
        ])
        .output()
        .expect("run ferric elucidate Z1 case 2");
    assert!(out2.status.success());
    let txt2 = String::from_utf8_lossy(&out2.stdout);
    assert!(
        txt2.contains(
            "500 generated (500 kept, 0 set aside) + 1 supplied (1 kept) = 501 scored, 500 ranked (1 filtered)."
        ),
        "unexpected Z1 case 2 NOTE:\n{}",
        &txt2[..txt2.len().min(900)]
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn aa1_n5_supplied_priority_duplicate_and_over_512_drop() {
    let bin = env!("CARGO_BIN_EXE_ferric");
    let ws = std::env::temp_dir().join(format!("ferric_aa1_n5_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ws);
    std::fs::create_dir_all(&ws).unwrap();

    // 1. 15 genuine C8H10O supplied isomers + --generate default 500:
    // ALL 15 supplied kept (supplied_dropped == 0) and NOTE printed even with filtered == 0.
    let fifteen = [
        "CCOc1ccccc1",
        "COc1ccccc1C",
        "COc1cccc(C)c1",
        "COc1ccc(C)cc1",
        "Oc1ccccc1CC",
        "Oc1cccc(CC)c1",
        "Oc1ccc(CC)cc1",
        "CC(O)c1ccccc1",
        "OCCc1ccccc1",
        "Cc1ccc(O)cc1C",
        "Cc1cc(C)cc(O)c1",
        "Cc1ccc(CO)cc1",
        "Cc1ccc(C)c(O)c1",
        "Cc1ccccc1CO",
        "Cc1cccc(CO)c1",
    ];
    let p1 = ws.join("fifteen.json");
    std::fs::write(
        &p1,
        serde_json::json!({
            "candidates": fifteen,
            "formula": "C8H10O"
        })
        .to_string(),
    )
    .unwrap();
    let out1 = std::process::Command::new(bin)
        .args(["elucidate", "--input", p1.to_str().unwrap(), "--generate"])
        .output()
        .expect("run aa1 fifteen");
    assert!(out1.status.success());
    let txt1 = String::from_utf8_lossy(&out1.stdout);
    assert!(
        txt1.contains("NOTE:") && txt1.contains("15 supplied (15 kept)"),
        "expected NOTE with 15 supplied kept even when filtered == 0:\n{}",
        &txt1[..txt1.len().min(1000)]
    );

    // 2. Duplicate supplied structure (CCOc1ccccc1) acknowledged as supplied_count == 1.
    let p2 = ws.join("dup.json");
    std::fs::write(
        &p2,
        serde_json::json!({
            "candidates": ["CCOc1ccccc1"],
            "formula": "C8H10O"
        })
        .to_string(),
    )
    .unwrap();
    let out2 = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--input",
            p2.to_str().unwrap(),
            "--generate",
            "--json",
        ])
        .output()
        .expect("run aa1 dup");
    assert!(out2.status.success());
    let j2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(j2["generation"]["supplied_count"], 1);
    assert_eq!(j2["generation"]["supplied_dropped"], 0);

    // 3. > 512 supplied candidates (520 invalid distinct strings) -> supplied_dropped == 8,
    // explicit WARNING (cap): in text output and generation.warnings[].
    let many: Vec<String> = (0..520).map(|i| format!("BAD_SUPPLIED_{i}")).collect();
    let p3 = ws.join("over512.json");
    std::fs::write(
        &p3,
        serde_json::json!({
            "candidates": many,
            "formula": "C4H8O"
        })
        .to_string(),
    )
    .unwrap();
    let out3 = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--input",
            p3.to_str().unwrap(),
            "--generate",
            "--gen-max-candidates",
            "10",
            "--json",
        ])
        .output()
        .expect("run aa1 over512 json");
    // All 512 kept supplied candidates are invalid, so ranked_candidates is empty (rc=1),
    // yet JSON stdout still contains the full generation summary with supplied_dropped == 8!
    let j3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(j3["generation"]["supplied_count"], 520);
    assert_eq!(j3["generation"]["supplied_dropped"], 8);
    assert!(
        j3["generation"]["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w
                .as_str()
                .unwrap_or("")
                .contains("8 user-supplied candidate(s) exceeded")),
        "expected drop warning in generation.warnings: {:?}",
        j3["generation"]["warnings"]
    );
    let out3_txt = std::process::Command::new(bin)
        .args([
            "elucidate",
            "--input",
            p3.to_str().unwrap(),
            "--generate",
            "--gen-max-candidates",
            "10",
        ])
        .output()
        .expect("run aa1 over512 text");
    let txt3 = String::from_utf8_lossy(&out3_txt.stdout);
    assert!(
        txt3.contains("WARNING (cap):    8 user-supplied candidate(s) exceeded"),
        "expected WARNING (cap) in text output:\n{}",
        &txt3[..txt3.len().min(1000)]
    );

    let _ = std::fs::remove_dir_all(&ws);
}
