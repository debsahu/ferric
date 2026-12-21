//! Integration tests for Phase 31 `project_*` MCP tools (`project_inspect`,
//! `project_list_starters`, `project_diff`, `project_export_share_link`,
//! `project_create`, `project_sanitize`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use nmr_core::mcp::{
    handle_mcp_json_request, McpSecurityPolicy, McpServer, ERR_READ_ONLY_DENIED,
    ERR_SECURITY_VIOLATION,
};
use nmr_core::project::{
    decode_share_fragment, load_builtin_starting_point, load_project_file, save_project_file,
    AssetStorage, ProvenanceEvent, SpectrumAsset, StorageMode, SHARE_FRAGMENT_MAX_BYTES,
    SHARE_FRAGMENT_PREFIX,
};

static SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempSandbox {
    root: PathBuf,
    workspace: PathBuf,
    outside: PathBuf,
}

impl TempSandbox {
    fn new(label: &str) -> Self {
        let seq = SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "ferric_mcp_project_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let workspace = root.join("workspace");
        let outside = root.join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        Self {
            root,
            workspace,
            outside,
        }
    }
}

impl Drop for TempSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn call_tool(server: &mut McpServer, id: u64, name: &str, args: Value) -> Value {
    let raw = handle_mcp_json_request(
        server,
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        }))
        .expect("serialize tool call"),
    )
    .expect("JSON-RPC response");
    serde_json::from_str(&raw).expect("parse JSON-RPC response")
}

#[test]
fn test_project_tool_annotations_and_read_only_visibility() {
    let sb = TempSandbox::new("annotations");
    let hidden = McpSecurityPolicy::read_only([&sb.workspace])
        .unwrap()
        .with_hide_write_tools_in_read_only(true);
    let mut srv = McpServer::new(hidden);

    let list_raw = handle_mcp_json_request(
        &mut srv,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    )
    .unwrap();
    let list_val: Value = serde_json::from_str(&list_raw).unwrap();
    let names: Vec<&str> = list_val["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"project_inspect"));
    assert!(names.contains(&"project_list_starters"));
    assert!(names.contains(&"project_diff"));
    assert!(names.contains(&"project_export_share_link"));
    assert!(!names.contains(&"project_create"));
    assert!(!names.contains(&"project_sanitize"));

    let full_policy = McpSecurityPolicy::read_only([&sb.workspace]).unwrap();
    let mut full_srv = McpServer::new(full_policy);
    let full_raw = handle_mcp_json_request(
        &mut full_srv,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
    )
    .unwrap();
    let full_val: Value = serde_json::from_str(&full_raw).unwrap();
    for t in full_val["result"]["tools"].as_array().unwrap() {
        let name = t["name"].as_str().unwrap();
        if matches!(name, "project_create" | "project_sanitize") {
            assert_eq!(t["annotations"]["readOnlyHint"], false);
            assert_eq!(t["annotations"]["destructiveHint"], true);
        } else if matches!(
            name,
            "project_inspect"
                | "project_list_starters"
                | "project_diff"
                | "project_export_share_link"
        ) {
            assert_eq!(t["annotations"]["readOnlyHint"], true);
            assert_eq!(t["annotations"]["destructiveHint"], false);
        }
    }
}

#[test]
fn test_project_read_only_blocks_mutating_tools_and_path_traversal() {
    let sb = TempSandbox::new("security");
    let proj = load_builtin_starting_point("small-mol-aspirin-1h-13c").unwrap();
    save_project_file(&sb.workspace.join("a.ferric"), &proj).unwrap();
    save_project_file(&sb.outside.join("secret.ferric"), &proj).unwrap();

    let ro_policy = McpSecurityPolicy::read_only([&sb.workspace]).unwrap();
    let mut ro = McpServer::new(ro_policy);

    let create_res = call_tool(
        &mut ro,
        1,
        "project_create",
        json!({ "output_path": "blocked.ferric", "starter_id": "blank-small-molecule" }),
    );
    assert_eq!(create_res["result"]["isError"], true);
    assert_eq!(
        create_res["result"]["structuredContent"]["error"]["code"],
        ERR_READ_ONLY_DENIED
    );
    assert!(!sb.workspace.join("blocked.ferric").exists());

    let sanitize_res = call_tool(
        &mut ro,
        2,
        "project_sanitize",
        json!({ "input_path": "a.ferric", "output_path": "san.ferric" }),
    );
    assert_eq!(sanitize_res["result"]["isError"], true);
    assert_eq!(
        sanitize_res["result"]["structuredContent"]["error"]["code"],
        ERR_READ_ONLY_DENIED
    );
    assert!(!sb.workspace.join("san.ferric").exists());

    // Traversal rejected on read-only inspect, diff, share-link
    let trav_inspect = call_tool(
        &mut ro,
        3,
        "project_inspect",
        json!({ "path": "../outside/secret.ferric" }),
    );
    assert_eq!(trav_inspect["result"]["isError"], true);
    assert_eq!(
        trav_inspect["result"]["structuredContent"]["error"]["code"],
        ERR_SECURITY_VIOLATION
    );

    let trav_diff = call_tool(
        &mut ro,
        4,
        "project_diff",
        json!({ "path_a": "a.ferric", "path_b": "../outside/secret.ferric" }),
    );
    assert_eq!(trav_diff["result"]["isError"], true);
    assert_eq!(
        trav_diff["result"]["structuredContent"]["error"]["code"],
        ERR_SECURITY_VIOLATION
    );

    let trav_share = call_tool(
        &mut ro,
        5,
        "project_export_share_link",
        json!({ "path": "../outside/secret.ferric" }),
    );
    assert_eq!(trav_share["result"]["isError"], true);
    assert_eq!(
        trav_share["result"]["structuredContent"]["error"]["code"],
        ERR_SECURITY_VIOLATION
    );

    // Traversal rejected in ReadWrite mode too
    let rw_policy = McpSecurityPolicy::read_write([&sb.workspace]).unwrap();
    let mut rw = McpServer::new(rw_policy);
    let trav_create = call_tool(
        &mut rw,
        6,
        "project_create",
        json!({ "output_path": "../outside/escape.ferric" }),
    );
    assert_eq!(trav_create["result"]["isError"], true);
    assert_eq!(
        trav_create["result"]["structuredContent"]["error"]["code"],
        ERR_SECURITY_VIOLATION
    );
    assert!(!sb.outside.join("escape.ferric").exists());

    let trav_san = call_tool(
        &mut rw,
        7,
        "project_sanitize",
        json!({ "input_path": "a.ferric", "output_path": "../outside/escape_san.ferric" }),
    );
    assert_eq!(trav_san["result"]["isError"], true);
    assert_eq!(
        trav_san["result"]["structuredContent"]["error"]["code"],
        ERR_SECURITY_VIOLATION
    );
    assert!(!sb.outside.join("escape_san.ferric").exists());
}

#[test]
fn test_project_mcp_end_to_end_and_create_only_overwrite() {
    let sb = TempSandbox::new("e2e");
    let rw_policy = McpSecurityPolicy::read_write([&sb.workspace]).unwrap();
    let mut rw = McpServer::new(rw_policy);

    // 1. List starters -> 8 built-ins
    let starters = call_tool(&mut rw, 1, "project_list_starters", json!({}));
    assert_eq!(starters["result"]["isError"], false);
    assert_eq!(starters["result"]["structuredContent"]["count"], 8);
    assert_eq!(
        starters["result"]["structuredContent"]["starters"]
            .as_array()
            .unwrap()
            .len(),
        8
    );

    // 2. Create project from starter
    let created = call_tool(
        &mut rw,
        2,
        "project_create",
        json!({
            "output_path": "study.ferric",
            "starter_id": "protein-ubiquitin-backbone",
            "title": "Ubq Initial",
            "mode": "compact"
        }),
    );
    assert_eq!(created["result"]["isError"], false);
    assert_eq!(created["result"]["structuredContent"]["overwritten"], false);
    assert_eq!(created["result"]["structuredContent"]["kind"], "project");

    // 3. Create-only refuses overwrite by default
    let refused = call_tool(
        &mut rw,
        3,
        "project_create",
        json!({
            "output_path": "study.ferric",
            "title": "Should Fail"
        }),
    );
    assert_eq!(refused["result"]["isError"], true);
    assert_eq!(
        refused["result"]["structuredContent"]["error"]["kind"],
        "already_exists"
    );

    // 4. Explicit overwrite: true succeeds
    let replaced = call_tool(
        &mut rw,
        4,
        "project_create",
        json!({
            "output_path": "study.ferric",
            "starter_id": "small-mol-aspirin-1h-13c",
            "title": "Aspirin Replaced",
            "mode": "compact",
            "overwrite": true
        }),
    );
    assert_eq!(replaced["result"]["isError"], false);
    assert_eq!(replaced["result"]["structuredContent"]["overwritten"], true);

    // 5. Inspect matches replaced project
    let inspected = call_tool(
        &mut rw,
        5,
        "project_inspect",
        json!({ "path": "study.ferric" }),
    );
    assert_eq!(inspected["result"]["isError"], false);
    assert_eq!(
        inspected["result"]["structuredContent"]["title"],
        "Aspirin Replaced"
    );
    assert_eq!(
        inspected["result"]["structuredContent"]["has_small_molecule"],
        true
    );

    // 6. Seed a project with author, timestamp, absolute path, and private note, then sanitize
    let mut dirty = load_project_file(&sb.workspace.join("study.ferric")).unwrap();
    dirty.authors = vec!["Dr. Jane Doe".into()];
    dirty.created_utc = "2026-12-01T10:00:00Z".into();
    dirty.updated_utc = "2026-12-02T11:00:00Z".into();
    dirty.private_notes = Some("Secret sample batch #42".into());
    dirty.description = "Loaded from /Users/alice/secret/data.ucsf".into();
    dirty.spectra.push(SpectrumAsset {
        id: "linked_1".into(),
        title: "Linked Cube".into(),
        experiment: "HSQC".into(),
        dims: vec![64, 64],
        sha256: "deadbeef".into(),
        storage: AssetStorage::Linked {
            relative_path: "/Users/alice/secret/cube.ucsf".into(),
            original_path_hint: Some("/Users/alice/secret/cube.ucsf".into()),
            expected_sha256: "deadbeef".into(),
        },
        storage_override: Some(StorageMode::Linked),
        codec_override: None,
        notes: Some("Private spectrum note".into()),
        inline_data: None,
    });
    dirty.provenance.push(ProvenanceEvent {
        timestamp_utc: "2026-12-02T11:00:00Z".into(),
        actor: Some("Dr. Jane Doe".into()),
        action: "import /Users/alice/secret".into(),
        input_sha256: vec![],
        output_sha256: None,
        tool_version: nmr_core::VERSION.to_string(),
        note: Some("internal run".into()),
    });
    dirty.sync_manifest();
    save_project_file(&sb.workspace.join("dirty.ferric"), &dirty).unwrap();

    // Public-deposit sanitize keeps authors/timestamps, strips paths & private notes
    let san_pub = call_tool(
        &mut rw,
        6,
        "project_sanitize",
        json!({
            "input_path": "dirty.ferric",
            "output_path": "public.ferric"
        }),
    );
    assert_eq!(san_pub["result"]["isError"], false);
    let pub_proj = load_project_file(&sb.workspace.join("public.ferric")).unwrap();
    assert_eq!(pub_proj.authors, vec!["Dr. Jane Doe"]);
    assert_eq!(pub_proj.private_notes, None);
    assert!(!pub_proj.description.contains("/Users/alice"));

    // Create-only refuses overwriting public.ferric
    let san_refused = call_tool(
        &mut rw,
        7,
        "project_sanitize",
        json!({
            "input_path": "dirty.ferric",
            "output_path": "public.ferric",
            "blind_review": true
        }),
    );
    assert_eq!(san_refused["result"]["isError"], true);
    assert_eq!(
        san_refused["result"]["structuredContent"]["error"]["kind"],
        "already_exists"
    );

    // Blind-review sanitize with overwrite: true strips authors & timestamps too
    let san_blind = call_tool(
        &mut rw,
        8,
        "project_sanitize",
        json!({
            "input_path": "dirty.ferric",
            "output_path": "public.ferric",
            "blind_review": true,
            "overwrite": true
        }),
    );
    assert_eq!(san_blind["result"]["isError"], false);
    let blind_proj = load_project_file(&sb.workspace.join("public.ferric")).unwrap();
    assert!(blind_proj.authors.is_empty());
    assert!(blind_proj.created_utc.is_empty());
    assert!(blind_proj.updated_utc.is_empty());
    assert_eq!(blind_proj.private_notes, None);

    // 7. Diff dirty vs public detects metadata changes
    let diff = call_tool(
        &mut rw,
        9,
        "project_diff",
        json!({
            "path_a": "dirty.ferric",
            "path_b": "public.ferric"
        }),
    );
    assert_eq!(diff["result"]["isError"], false);
    assert_eq!(diff["result"]["structuredContent"]["is_empty"], false);
    assert!(!diff["result"]["structuredContent"]["metadata_changes"]
        .as_array()
        .unwrap()
        .is_empty());

    // 8. Export share link round-trips cleanly
    let share = call_tool(
        &mut rw,
        10,
        "project_export_share_link",
        json!({
            "path": "study.ferric",
            "base_url": "https://example.org/ferric/demo/#old"
        }),
    );
    assert_eq!(share["result"]["isError"], false);
    let frag = share["result"]["structuredContent"]["fragment"]
        .as_str()
        .unwrap();
    let url = share["result"]["structuredContent"]["url"]
        .as_str()
        .unwrap();
    assert!(frag.starts_with(SHARE_FRAGMENT_PREFIX));
    assert!(frag.len() <= SHARE_FRAGMENT_MAX_BYTES);
    assert!(url.starts_with("https://example.org/ferric/demo/#p=v1:"));
    let decoded = decode_share_fragment(frag).unwrap();
    assert_eq!(decoded.title, "[redacted-title]");
    assert!(decoded.authors.is_empty());

    let bad_scheme = call_tool(
        &mut rw,
        11,
        "project_export_share_link",
        json!({
            "path": "study.ferric",
            "base_url": "javascript:alert(1)"
        }),
    );
    assert_eq!(bad_scheme["result"]["isError"], true);
}

#[test]
fn test_project_export_share_link_sanitizes_private_data_in_read_only() {
    use flate2::read::DeflateDecoder;
    use nmr_core::archive_io::base64url_decode;
    use std::io::Read;

    let sb = TempSandbox::new("share_sanitize");
    let mut dirty = load_builtin_starting_point("small-mol-aspirin-1h-13c").unwrap();
    dirty.title = "Confidential Project Alpha".into();
    dirty.authors = vec!["Dr. Jane Doe".into()];
    dirty.private_notes = Some("SECRET_MCP_NOTE_99".into());
    dirty.description =
        "line1 /Users/Jane Doe/foo\nline2 ~/secret and \\\\host\\share and /data/exp".into();
    dirty.small_molecule = Some(json!({
        "/Users/Jane Doe/secret_key": "val",
        "private_notes": "SECRET_MOL_KEY_VAL",
        "note": "/data/exp/raw.fid",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O"
    }));
    dirty.sync_manifest();
    save_project_file(&sb.workspace.join("dirty.ferric"), &dirty).unwrap();

    // ReadOnly mode still allows `project_export_share_link` and emits a strictly sanitized link.
    let ro_policy = McpSecurityPolicy::read_only([&sb.workspace]).unwrap();
    let mut ro = McpServer::new(ro_policy);
    let share = call_tool(
        &mut ro,
        1,
        "project_export_share_link",
        json!({ "path": "dirty.ferric" }),
    );
    assert_eq!(share["result"]["isError"], false);
    let frag = share["result"]["structuredContent"]["fragment"]
        .as_str()
        .unwrap();
    let comp = base64url_decode(frag.strip_prefix(SHARE_FRAGMENT_PREFIX).unwrap()).unwrap();
    let mut dec = DeflateDecoder::new(&comp[..]);
    let mut raw_json = String::new();
    dec.read_to_string(&mut raw_json).unwrap();
    let parsed: Value = serde_json::from_str(&raw_json).unwrap();
    assert!(parsed.get("manifest").is_none());
    for forbidden in [
        "Confidential Project Alpha",
        "Dr. Jane Doe",
        "SECRET_MCP_NOTE_99",
        "SECRET_MOL_KEY_VAL",
        "/Users/Jane Doe",
        "~/secret",
        "\\\\host\\share",
        "/data/exp",
        "secret_key",
    ] {
        assert!(
            !raw_json.contains(forbidden),
            "MCP share link leaked {forbidden:?}: {raw_json}"
        );
    }
    let decoded = decode_share_fragment(frag).unwrap();
    assert_eq!(decoded.title, "[redacted-title]");
    assert!(decoded.description.contains('\n'));
}
