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
