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

type RawZipEntry<'a> = (&'a str, u16, &'a [u8], Option<u32>, Option<u32>);

fn build_raw_zip_mcp(entries: &[RawZipEntry<'_>]) -> Vec<u8> {
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use nmr_core::archive_io::crc32;
    use std::io::Write;

    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, method, raw_data, override_crc, override_uncomp) in entries {
        let offset = out.len() as u32;
        let payload = if method == 8 {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
            enc.write_all(raw_data).expect("deflate write");
            enc.finish().expect("deflate finish")
        } else {
            raw_data.to_vec()
        };
        let checksum = override_crc.unwrap_or_else(|| crc32(raw_data));
        let uncomp = override_uncomp.unwrap_or(raw_data.len() as u32);
        let name_b = name.as_bytes();
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&uncomp.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(&payload);

        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&checksum.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&uncomp.to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn test_project_export_share_link_n1_json_guards_and_n4_secret_keys() {
    use flate2::read::DeflateDecoder;
    use nmr_core::archive_io::{
        base64url_decode, DEFAULT_MAX_JSON_ENTRY_BYTES, FERRIC_PROJECT_MIME,
    };
    use nmr_core::project::FerricProject;
    use nmr_core::session::WorkbenchSessionState;
    use std::io::Read;

    let sb = TempSandbox::new("n1_n4");
    let ro_policy = McpSecurityPolicy::read_only([&sb.workspace]).unwrap();
    let mut ro = McpServer::new(ro_policy);

    let proj = FerricProject::new("n1", "N1", WorkbenchSessionState::default());
    let manifest_json = serde_json::to_vec(&proj.manifest).unwrap();
    let session_json = serde_json::to_vec(&proj.session).unwrap();

    // (a) molecule.json > 8 MiB of small objects (Deflate ratio < 100x).
    let mut big_mol = Vec::with_capacity(DEFAULT_MAX_JSON_ENTRY_BYTES + 128 * 1024);
    big_mol.push(b'[');
    let mut rng: u64 = 0x1234_abcd_5678_ef01;
    let mut idx = 0u64;
    while big_mol.len() < DEFAULT_MAX_JSON_ENTRY_BYTES + 64 * 1024 {
        if idx > 0 {
            big_mol.push(b',');
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        big_mol.extend_from_slice(format!(r#"{{"k":{:x}}}"#, rng & 0xffff_ffff).as_bytes());
        idx += 1;
    }
    big_mol.push(b']');
    let big_zip = build_raw_zip_mcp(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 8, &big_mol, None, None),
    ]);
    fs::write(sb.workspace.join("big_mol.ferric"), &big_zip).unwrap();
    let res_big = call_tool(
        &mut ro,
        1,
        "project_export_share_link",
        json!({ "path": "big_mol.ferric" }),
    );
    assert_eq!(res_big["result"]["isError"], true);

    // (b) < 8 MiB JSON node bomb (> 250,000 tiny objects).
    let mut node_bomb = String::with_capacity(260_000 * 3 + 2);
    node_bomb.push('[');
    for i in 0..255_000 {
        if i > 0 {
            node_bomb.push(',');
        }
        node_bomb.push_str("{}");
    }
    node_bomb.push(']');
    let node_zip = build_raw_zip_mcp(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 0, node_bomb.as_bytes(), None, None),
    ]);
    fs::write(sb.workspace.join("node_bomb.ferric"), &node_zip).unwrap();
    let res_node = call_tool(
        &mut ro,
        2,
        "project_export_share_link",
        json!({ "path": "node_bomb.ferric" }),
    );
    assert_eq!(res_node["result"]["isError"], true);

    // (c) Nesting depth bomb (> 64).
    let depth_bad = format!("{}{}", "[".repeat(65), "]".repeat(65));
    let depth_zip = build_raw_zip_mcp(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 8, depth_bad.as_bytes(), None, None),
    ]);
    fs::write(sb.workspace.join("depth_bomb.ferric"), &depth_zip).unwrap();
    let res_depth = call_tool(
        &mut ro,
        3,
        "project_export_share_link",
        json!({ "path": "depth_bomb.ferric" }),
    );
    assert_eq!(res_depth["result"]["isError"], true);

    // (d) N4 secret-key deny-list scrubs credentials while preserving inchi_key & smiles.
    let mut secret_proj = load_builtin_starting_point("small-mol-aspirin-1h-13c").unwrap();
    secret_proj.private_notes = Some("MCP_N4_PRIV_NOTE".into());
    secret_proj.small_molecule = Some(json!({
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "api_key": "LEAK_API_KEY",
        "token": "LEAK_TOKEN",
        "password": "LEAK_PASSWORD",
        "access_key": "LEAK_ACCESS_KEY",
        "auth_header": "LEAK_AUTH_HEADER",
        "credential_id": "LEAK_CRED_ID",
        "Authorization": "LEAK_AUTHORIZATION",
        "private_notes": "LEAK_MOL_PRIVATE"
    }));
    secret_proj.sync_manifest();
    save_project_file(&sb.workspace.join("n4.ferric"), &secret_proj).unwrap();
    let res_n4 = call_tool(
        &mut ro,
        4,
        "project_export_share_link",
        json!({ "path": "n4.ferric" }),
    );
    assert_eq!(res_n4["result"]["isError"], false);
    let frag = res_n4["result"]["structuredContent"]["fragment"]
        .as_str()
        .unwrap();
    let comp = base64url_decode(frag.strip_prefix(SHARE_FRAGMENT_PREFIX).unwrap()).unwrap();
    let mut raw_json = String::new();
    DeflateDecoder::new(&comp[..])
        .read_to_string(&mut raw_json)
        .unwrap();
    for forbidden in [
        "api_key",
        "token",
        "password",
        "access_key",
        "auth_header",
        "credential_id",
        "Authorization",
        "private_notes",
        "LEAK_API_KEY",
        "LEAK_TOKEN",
        "LEAK_PASSWORD",
        "LEAK_ACCESS_KEY",
        "LEAK_AUTH_HEADER",
        "LEAK_CRED_ID",
        "LEAK_AUTHORIZATION",
        "LEAK_MOL_PRIVATE",
        "MCP_N4_PRIV_NOTE",
    ] {
        assert!(
            !raw_json.contains(forbidden),
            "MCP share link leaked {forbidden:?}: {raw_json}"
        );
    }
    let decoded = decode_share_fragment(frag).unwrap();
    let mol = decoded.small_molecule.unwrap();
    assert_eq!(mol["inchi_key"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N");
    assert_eq!(mol["smiles"], "CC(=O)Oc1ccccc1C(=O)O");
}

#[test]
fn test_n1b_mcp_read_only_rejects_manifest_recipe_params_node_bomb() {
    use nmr_core::archive_io::{ZipWriter, FERRIC_PROJECT_MIME};
    use nmr_core::project::{load_builtin_starting_point, AssetStorage};

    let sb = TempSandbox::new("n1b_mcp");
    let ro_policy = McpSecurityPolicy::read_only([&sb.workspace]).unwrap();
    let mut ro = McpServer::new(ro_policy);

    let mut base = load_builtin_starting_point("dynamics-t1-t2-hetnoe").unwrap();
    let r0 = base
        .spectra
        .iter()
        .find(|s| matches!(s.storage, AssetStorage::RegenerateFromRecipe { .. }))
        .unwrap()
        .clone();
    // Use deterministic pseudo-random keys/digits so deflate ratio stays well below the 100x bomb cap.
    let mut rng: u64 = 0xd1b5_4a32_d192_ed03;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    base.spectra = (0..12)
        .map(|i| {
            let mut s = r0.clone();
            s.id = format!("x{i}");
            let mut one_key_arr = String::with_capacity(82_000 * 8 + 2);
            one_key_arr.push('[');
            for j in 0..82_000usize {
                if j > 0 {
                    one_key_arr.push(',');
                }
                let r = next_u64();
                let k = (b'a' + (r % 26) as u8) as char;
                let d = (r >> 8) % 10;
                one_key_arr.push_str(&format!(r#"{{"{k}":{d}}}"#));
            }
            one_key_arr.push(']');
            let arr_val: serde_json::Value = serde_json::from_str(&one_key_arr).unwrap();
            if let AssetStorage::RegenerateFromRecipe { ref mut recipe } = s.storage {
                recipe.params = json!({ "a": arr_val });
            }
            s
        })
        .collect();
    base.sync_manifest();

    let manifest_bytes = serde_json::to_vec(&base.manifest).unwrap();
    let session_bytes = serde_json::to_vec(&base.session).unwrap();
    let mut zw = ZipWriter::new();
    zw.add_stored("mimetype", FERRIC_PROJECT_MIME.as_bytes())
        .unwrap();
    zw.add_deflated("manifest.json", &manifest_bytes, 6)
        .unwrap();
    zw.add_deflated("session.json", &session_bytes, 6).unwrap();
    fs::write(sb.workspace.join("manobjs.ferric"), zw.finish().unwrap()).unwrap();

    for tool in ["project_inspect", "project_export_share_link"] {
        let res = call_tool(&mut ro, 10, tool, json!({ "path": "manobjs.ferric" }));
        assert_eq!(
            res["result"]["isError"], true,
            "{tool} must reject manobjs.ferric"
        );
        let msg = res["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            msg.contains("JSON node count exceeds limit"),
            "{tool} error should mention JSON node count limit, got: {msg}"
        );
    }
}
