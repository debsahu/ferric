//! Integration tests for `ferric project` CLI subcommands (`inspect`, `init`, `starters`,
//! `pack`, `sanitize`, `diff`, `relink`, `share-link`), overwrite guards, subcommand-scoped
//! `--help`, and `#p=v1:` warning/size-cap exit behavior.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::archive_io::ArrayCodec;
use nmr_core::project::{
    decode_share_fragment, inspect_project_file, load_builtin_starting_point, load_project_file,
    save_project_file, ArrayData, AssetStorage, FerricProject, ProjectKind, ProvenanceEvent,
    SpectrumAsset, StorageMode, SHARE_FRAGMENT_MAX_BYTES, SHARE_FRAGMENT_PREFIX,
    SHARE_FRAGMENT_WARN_BYTES,
};
use nmr_core::session::WorkbenchSessionState;
use nmr_core::torsion_db::sha256_hex;
use serde_json::Value;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn ferric_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ferric")
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ferric_project_cli_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_ferric(args: &[&str]) -> std::process::Output {
    Command::new(ferric_bin())
        .args(args)
        .output()
        .expect("spawn ferric")
}

fn pseudo_random_ascii(len: usize) -> String {
    // Deterministic xorshift64 producing high-entropy alphanumeric text so Deflate cannot shrink it below thresholds.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let idx = (state as usize) % alphabet.len();
        out.push(alphabet[idx] as char);
    }
    out
}

fn create_embedded_f32_project(path: &Path, len: usize) -> FerricProject {
    let vals: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 100.0).collect();
    let data = ArrayData::F32(vals);
    let sha = data.sha256_hex();
    let mut proj = FerricProject::new(
        "embed-test",
        "Embedded Test",
        WorkbenchSessionState::default(),
    );
    proj.storage_mode = StorageMode::Embedded;
    proj.spectra.push(SpectrumAsset {
        id: "trace_1d".into(),
        title: "Synthetic 1D".into(),
        experiment: "1H_1D".into(),
        dims: vec![len],
        sha256: sha,
        storage: AssetStorage::Linked {
            relative_path: "trace_1d.bin".into(),
            original_path_hint: None,
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: Some(data),
    });
    proj.sync_manifest();
    save_project_file(path, &proj).unwrap();
    proj
}

#[test]
fn test_subcommand_scoped_help() {
    let subs = [
        ("inspect", "ferric project inspect"),
        ("init", "ferric project init"),
        ("starters", "ferric project starters"),
        ("pack", "ferric project pack"),
        ("sanitize", "ferric project sanitize"),
        ("diff", "ferric project diff"),
        ("relink", "ferric project relink"),
        ("share-link", "ferric project share-link"),
    ];
    for (sub, expected_usage) in subs {
        let out = run_ferric(&["project", sub, "--help"]);
        assert!(
            out.status.success(),
            "{sub} --help failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected_usage),
            "{sub} --help missing {expected_usage:?}: {stdout}"
        );
        // Must NOT dump the entire top-level `ferric project` menu listing all 8 subcommands.
        assert!(
            !stdout.contains("Run `ferric project <subcommand> --help`"),
            "{sub} --help should be scoped, not top-level help: {stdout}"
        );
    }
}

#[test]
fn test_starters_init_inspect_template_and_overwrite_guard() {
    let tmp = TempDir::new("init_inspect");

    // 1. starters (human + JSON)
    let st_json = run_ferric(&["project", "starters", "--json"]);
    assert!(st_json.status.success());
    let arr: Vec<Value> = serde_json::from_slice(&st_json.stdout).unwrap();
    assert_eq!(arr.len(), 8);

    let st_txt = run_ferric(&["project", "starters"]);
    assert!(st_txt.status.success());
    assert!(String::from_utf8_lossy(&st_txt.stdout).contains("protein-ubiquitin-backbone"));

    // 2. init from starter as project
    let out_file = tmp.join("ubq.ferric");
    let init_res = run_ferric(&[
        "project",
        "init",
        out_file.to_str().unwrap(),
        "--from-starter",
        "protein-ubiquitin-backbone",
        "--title",
        "Ubiquitin Lab Copy",
        "--mode",
        "compact",
    ]);
    assert!(
        init_res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init_res.stderr)
    );

    // 3. Refuse overwrite without --overwrite
    let refuse = run_ferric(&[
        "project",
        "init",
        out_file.to_str().unwrap(),
        "--title",
        "Overwrite Attempt",
    ]);
    assert!(!refuse.status.success());
    assert!(String::from_utf8_lossy(&refuse.stderr).contains("--overwrite"));

    // 4. Allow overwrite with --overwrite and --template
    let tmpl_res = run_ferric(&[
        "project",
        "init",
        out_file.to_str().unwrap(),
        "--from-starter",
        "blank-small-molecule",
        "--title",
        "Lab Template",
        "--mode",
        "auto-hybrid",
        "--template",
        "--overwrite",
    ]);
    assert!(
        tmpl_res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&tmpl_res.stderr)
    );

    // 5. inspect (JSON + text)
    let insp_json = run_ferric(&["project", "inspect", out_file.to_str().unwrap(), "--json"]);
    assert!(insp_json.status.success());
    let manifest: Value = serde_json::from_slice(&insp_json.stdout).unwrap();
    assert_eq!(manifest["title"], "Lab Template");
    assert_eq!(manifest["kind"], "template");
    let loaded = load_project_file(&out_file).unwrap();
    assert_eq!(loaded.kind, ProjectKind::Template);

    let insp_txt = run_ferric(&["project", "inspect", out_file.to_str().unwrap()]);
    assert!(insp_txt.status.success());
    assert!(String::from_utf8_lossy(&insp_txt.stdout).contains("Lab Template"));
}

#[test]
fn test_pack_with_mode_and_bit_groom_and_overwrite_guard() {
    let tmp = TempDir::new("pack");
    let src = tmp.join("src.ferric");
    let groomed = tmp.join("groomed.ferric");
    let compact = tmp.join("compact.ferric");
    create_embedded_f32_project(&src, 512);

    let pack_groom = run_ferric(&[
        "project",
        "pack",
        src.to_str().unwrap(),
        groomed.to_str().unwrap(),
        "--mode",
        "embedded",
        "--bit-groom",
        "12",
    ]);
    assert!(
        pack_groom.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pack_groom.stderr)
    );
    let m = inspect_project_file(&groomed).unwrap();
    assert!(matches!(
        m.spectra[0].storage,
        AssetStorage::Embedded {
            codec: ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
                keep_mantissa_bits: 12
            },
            ..
        }
    ));

    // Overwrite refused
    let refuse = run_ferric(&[
        "project",
        "pack",
        src.to_str().unwrap(),
        groomed.to_str().unwrap(),
        "--mode",
        "compact",
    ]);
    assert!(!refuse.status.success());

    // Repack compact (N6: explicit stderr Warning naming dropped non-recipe spectra + clean metadata marker)
    let pack_compact = run_ferric(&[
        "project",
        "pack",
        src.to_str().unwrap(),
        compact.to_str().unwrap(),
        "--mode",
        "compact",
    ]);
    assert!(
        pack_compact.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pack_compact.stderr)
    );
    let compact_stderr = String::from_utf8_lossy(&pack_compact.stderr);
    assert!(
        compact_stderr.contains("Warning:") && compact_stderr.contains("trace_1d"),
        "expected explicit compact-mode drop warning naming trace_1d on stderr, got: {compact_stderr}"
    );
    let mc = inspect_project_file(&compact).unwrap();
    assert_eq!(mc.total_embedded_bytes, 0);
    assert!(matches!(mc.spectra[0].storage, AssetStorage::Linked { .. }));
    assert!(mc.spectra[0]
        .notes
        .as_deref()
        .is_some_and(|n| n.contains("stripped in compact mode")));
    let insp_compact = run_ferric(&["project", "inspect", compact.to_str().unwrap()]);
    assert!(insp_compact.status.success());
    assert!(String::from_utf8_lossy(&insp_compact.stdout).contains("array stripped"));

    // Invalid bit-groom value rejected
    let bad = run_ferric(&[
        "project",
        "pack",
        src.to_str().unwrap(),
        tmp.join("bad.ferric").to_str().unwrap(),
        "--bit-groom",
        "24",
    ]);
    assert!(!bad.status.success());
}

#[test]
fn test_sanitize_and_diff_and_overwrite_guard() {
    let tmp = TempDir::new("sanitize_diff");
    let src = tmp.join("dirty.ferric");
    let pub_out = tmp.join("pub.ferric");
    let blind_out = tmp.join("blind.ferric");

    let mut proj = load_builtin_starting_point("small-mol-aspirin-1h-13c").unwrap();
    proj.authors = vec!["Dr. Alice".into()];
    proj.created_utc = "2026-12-01T00:00:00Z".into();
    proj.updated_utc = "2026-12-02T00:00:00Z".into();
    proj.description = "Acquired from /Users/alice/nmr/aspirin".into();
    proj.private_notes = Some("Confidential batch ID".into());
    proj.provenance.push(ProvenanceEvent {
        timestamp_utc: "2026-12-02T00:00:00Z".into(),
        actor: Some("Dr. Alice".into()),
        action: "loaded /Users/alice/nmr/aspirin".into(),
        input_sha256: vec![],
        output_sha256: None,
        tool_version: nmr_core::VERSION.to_string(),
        note: Some("private note".into()),
    });
    proj.sync_manifest();
    save_project_file(&src, &proj).unwrap();

    // Public sanitize
    let r_pub = run_ferric(&[
        "project",
        "sanitize",
        src.to_str().unwrap(),
        pub_out.to_str().unwrap(),
    ]);
    assert!(r_pub.status.success());
    let loaded_pub = load_project_file(&pub_out).unwrap();
    assert_eq!(loaded_pub.authors, vec!["Dr. Alice"]);
    assert_eq!(loaded_pub.private_notes, None);
    assert!(!loaded_pub.description.contains("/Users/alice"));

    // Overwrite refused
    let refuse = run_ferric(&[
        "project",
        "sanitize",
        src.to_str().unwrap(),
        pub_out.to_str().unwrap(),
        "--blind-review",
    ]);
    assert!(!refuse.status.success());

    // Blind review sanitize
    let r_blind = run_ferric(&[
        "project",
        "sanitize",
        src.to_str().unwrap(),
        blind_out.to_str().unwrap(),
        "--blind-review",
    ]);
    assert!(r_blind.status.success());
    let loaded_blind = load_project_file(&blind_out).unwrap();
    assert!(loaded_blind.authors.is_empty());
    assert!(loaded_blind.created_utc.is_empty());
    assert!(loaded_blind.updated_utc.is_empty());
    assert_eq!(loaded_blind.private_notes, None);

    // diff JSON + human
    let d_json = run_ferric(&[
        "project",
        "diff",
        src.to_str().unwrap(),
        blind_out.to_str().unwrap(),
        "--json",
    ]);
    assert!(d_json.status.success());
    let diff_val: Value = serde_json::from_slice(&d_json.stdout).unwrap();
    assert!(!diff_val["metadata_changes"].as_array().unwrap().is_empty());

    let d_same = run_ferric(&[
        "project",
        "diff",
        src.to_str().unwrap(),
        src.to_str().unwrap(),
    ]);
    assert!(d_same.status.success());
    assert!(String::from_utf8_lossy(&d_same.stdout).contains("identical"));
}

#[test]
fn test_relink_verifies_sha256_and_rejects_mismatches() {
    let tmp = TempDir::new("relink");
    let good_dir = tmp.join("good_root");
    let bad_dir = tmp.join("bad_root");
    fs::create_dir_all(&good_dir).unwrap();
    fs::create_dir_all(&bad_dir).unwrap();

    let good_bytes = b"authentic-spectrum-payload-bytes";
    let bad_bytes = b"wrong-acquisition-payload-bytes!";
    let expected_sha = sha256_hex(good_bytes);
    fs::write(good_dir.join("hsqc.bin"), good_bytes).unwrap();
    fs::write(bad_dir.join("hsqc.bin"), bad_bytes).unwrap();

    let in_path = tmp.join("in.ferric");
    let out_path = tmp.join("out.ferric");
    let mut proj = FerricProject::new(
        "relink-test",
        "Relink Test",
        WorkbenchSessionState::default(),
    );
    proj.storage_mode = StorageMode::Linked;
    proj.spectra.push(SpectrumAsset {
        id: "hsqc".into(),
        title: "HSQC".into(),
        experiment: "HSQC".into(),
        dims: vec![8],
        sha256: expected_sha.clone(),
        storage: AssetStorage::Linked {
            relative_path: "moved/hsqc.bin".into(),
            original_path_hint: Some("/old/location/hsqc.bin".into()),
            expected_sha256: expected_sha,
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    });
    proj.sync_manifest();
    save_project_file(&in_path, &proj).unwrap();

    let res = run_ferric(&[
        "project",
        "relink",
        in_path.to_str().unwrap(),
        out_path.to_str().unwrap(),
        "--search-dir",
        bad_dir.to_str().unwrap(),
        "--search-dir",
        good_dir.to_str().unwrap(),
    ]);
    assert!(
        res.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stdout = String::from_utf8_lossy(&res.stdout);
    assert!(stdout.contains("1 relinked"), "stdout: {stdout}");
    assert!(stdout.contains("1 hash mismatch"), "stdout: {stdout}");

    let relinked = load_project_file(&out_path).unwrap();
    match &relinked.spectra[0].storage {
        AssetStorage::Linked {
            relative_path,
            original_path_hint,
            ..
        } => {
            assert_eq!(relative_path, "hsqc.bin");
            assert_eq!(original_path_hint.as_deref(), Some("hsqc.bin"));
            assert!(!original_path_hint.as_deref().unwrap().contains("good_root"));
        }
        other => panic!("expected Linked storage, got {other:?}"),
    }
}

#[test]
fn test_share_link_ok_warn_and_hard_cap() {
    let tmp = TempDir::new("share_link");

    // 1. Small project: no warning, valid #p=v1: fragment
    let small = tmp.join("small.ferric");
    let small_proj = load_builtin_starting_point("blank-small-molecule").unwrap();
    save_project_file(&small, &small_proj).unwrap();

    let r_small = run_ferric(&[
        "project",
        "share-link",
        small.to_str().unwrap(),
        "--base-url",
        "https://debsahu.github.io/ferric/demo/",
        "--json",
    ]);
    assert!(r_small.status.success());
    assert!(String::from_utf8_lossy(&r_small.stderr).is_empty());
    let val: Value = serde_json::from_slice(&r_small.stdout).unwrap();
    let frag = val["fragment"].as_str().unwrap();
    assert!(frag.starts_with(SHARE_FRAGMENT_PREFIX));
    assert_eq!(val["exceeds_warn_threshold"], false);
    let decoded = decode_share_fragment(frag).unwrap();
    assert_eq!(decoded.title, "[redacted-title]");

    // 2. Medium high-entropy project: > 8 KiB warning on stderr, still exits 0
    let medium = tmp.join("medium.ferric");
    let mut med_proj = load_builtin_starting_point("blank-small-molecule").unwrap();
    med_proj.description = pseudo_random_ascii(12_000);
    med_proj.sync_manifest();
    save_project_file(&medium, &med_proj).unwrap();

    let r_med = run_ferric(&["project", "share-link", medium.to_str().unwrap()]);
    assert!(
        r_med.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r_med.stderr)
    );
    let med_frag = String::from_utf8_lossy(&r_med.stdout).trim().to_string();
    assert!(
        med_frag.len() > SHARE_FRAGMENT_WARN_BYTES && med_frag.len() <= SHARE_FRAGMENT_MAX_BYTES,
        "expected fragment between 8 KiB and 64 KiB, got {} bytes",
        med_frag.len()
    );
    assert!(
        String::from_utf8_lossy(&r_med.stderr).contains("warning:"),
        "expected warning on stderr"
    );

    // 3. Oversized high-entropy project: > 64 KiB exits non-zero
    let huge = tmp.join("huge.ferric");
    let mut huge_proj = load_builtin_starting_point("blank-small-molecule").unwrap();
    huge_proj.description = pseudo_random_ascii(90_000);
    huge_proj.sync_manifest();
    save_project_file(&huge, &huge_proj).unwrap();

    let r_huge = run_ferric(&["project", "share-link", huge.to_str().unwrap()]);
    assert!(!r_huge.status.success());
    assert!(
        String::from_utf8_lossy(&r_huge.stderr).contains("65536"),
        "stderr: {}",
        String::from_utf8_lossy(&r_huge.stderr)
    );
}

#[test]
fn test_pack_linked_preserves_dynamics_recipes_and_rejects_embedded() {
    let tmp = TempDir::new("b4_linked");
    let init_path = tmp.join("a.ferric");
    let linked_path = tmp.join("linked.ferric");

    let init_out = run_ferric(&[
        "project",
        "init",
        init_path.to_str().unwrap(),
        "--from-starter",
        "dynamics-t1-t2-hetnoe",
    ]);
    assert!(
        init_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );

    // Inspect must NOT append " (a)" filename stem to starter title.
    let insp = run_ferric(&["project", "inspect", init_path.to_str().unwrap()]);
    assert!(insp.status.success());
    let insp_stdout = String::from_utf8_lossy(&insp.stdout);
    assert!(
        insp_stdout.contains("Title: Dynamics T1 / T2 / hetNOE\n"),
        "unexpected inspect output: {insp_stdout}"
    );
    assert!(!insp_stdout.contains(" (a)"));
    let init_proj = load_project_file(&init_path).unwrap();
    assert_eq!(init_proj.project_id, "dynamics-t1-t2-hetnoe");

    // Pack --mode linked preserves all 5 recipes intact and round-trips.
    let pack_out = run_ferric(&[
        "project",
        "pack",
        init_path.to_str().unwrap(),
        linked_path.to_str().unwrap(),
        "--mode",
        "linked",
    ]);
    assert!(
        pack_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pack_out.stderr)
    );
    let packed = load_project_file(&linked_path).unwrap();
    assert_eq!(packed.spectra.len(), 5);
    for spec in &packed.spectra {
        assert!(
            matches!(spec.storage, AssetStorage::RegenerateFromRecipe { .. }),
            "expected recipe preserved for {}, got {:?}",
            spec.id,
            spec.storage
        );
    }

    // Packing an embedded spectrum without a backing file path into --mode linked must fail clearly.
    let emb_path = tmp.join("emb.ferric");
    let bad_linked = tmp.join("bad_linked.ferric");
    create_embedded_f32_project(&emb_path, 64);
    let bad_out = run_ferric(&[
        "project",
        "pack",
        emb_path.to_str().unwrap(),
        bad_linked.to_str().unwrap(),
        "--mode",
        "linked",
    ]);
    assert!(!bad_out.status.success());
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        stderr.contains("--mode embedded") && stderr.contains("--mode auto-hybrid"),
        "unexpected stderr: {stderr}"
    );
    assert!(!bad_linked.exists());
}

#[test]
fn test_share_link_sanitizes_private_data_and_cli_strips_ansi() {
    use serde_json::json;

    let tmp = TempDir::new("b5_ansi");
    let dirty_path = tmp.join("dirty.ferric");
    let clean_path = tmp.join("clean.ferric");

    let mut dirty = load_builtin_starting_point("blank-small-molecule").unwrap();
    dirty.title = "Secret\x1b[31mRed\x1b]0;Evil\x07\u{202e}Project".into();
    dirty.authors = vec!["Dr. Jane Doe\u{009b}31m".into()];
    dirty.tags = vec!["tag\x1b[1m".into()];
    dirty.private_notes = Some("CLI_PRIVATE_NOTE_TOKEN".into());
    dirty.description =
        "line1 /Users/Jane Doe/foo\nline2 ~/secret and \\\\host\\share and /data/exp".into();
    dirty.small_molecule = Some(json!({
        "/Users/Jane Doe/secret_key": "val",
        "private_notes": "CLI_MOL_PRIVATE",
        "smiles": "CCO"
    }));
    dirty.sync_manifest();
    save_project_file(&dirty_path, &dirty).unwrap();

    // CLI share-link emits strictly sanitized fragment (no private data leakage).
    let share_out = run_ferric(&["project", "share-link", dirty_path.to_str().unwrap()]);
    assert!(
        share_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&share_out.stderr)
    );
    let frag = String::from_utf8_lossy(&share_out.stdout)
        .trim()
        .to_string();
    let decoded = decode_share_fragment(&frag).expect("decode CLI share link");
    assert_eq!(decoded.title, "[redacted-title]");
    assert!(decoded.description.contains('\n'));
    let raw_json = serde_json::to_string(&decoded).expect("serialize decoded");
    for forbidden in [
        "Dr. Jane Doe",
        "CLI_PRIVATE_NOTE_TOKEN",
        "CLI_MOL_PRIVATE",
        "/Users/Jane Doe",
        "~/secret",
        "\\\\host\\share",
        "/data/exp",
        "secret_key",
    ] {
        assert!(
            !raw_json.contains(forbidden),
            "CLI share-link leaked {forbidden:?}: {raw_json}"
        );
    }

    // CLI inspect & diff strip ANSI CSI/OSC, C1, and bidi characters.
    let insp = run_ferric(&["project", "inspect", dirty_path.to_str().unwrap()]);
    assert!(insp.status.success());
    let insp_txt = String::from_utf8_lossy(&insp.stdout);
    for bad in ["\x1b", "\x07", "\u{009b}", "\u{202e}"] {
        assert!(
            !insp_txt.contains(bad),
            "inspect leaked control char {bad:?}"
        );
    }

    let clean = load_builtin_starting_point("blank-small-molecule").unwrap();
    save_project_file(&clean_path, &clean).unwrap();
    let diff = run_ferric(&[
        "project",
        "diff",
        dirty_path.to_str().unwrap(),
        clean_path.to_str().unwrap(),
    ]);
    assert!(diff.status.success());
    let diff_txt = String::from_utf8_lossy(&diff.stdout);
    for bad in ["\x1b", "\x07", "\u{009b}", "\u{202e}"] {
        assert!(!diff_txt.contains(bad), "diff leaked control char {bad:?}");
    }
}

type RawZipEntry<'a> = (&'a str, u16, &'a [u8], Option<u32>, Option<u32>);

fn build_raw_zip_cli_stored(entries: &[RawZipEntry<'_>]) -> Vec<u8> {
    use nmr_core::archive_io::crc32;

    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, method, raw_data, override_crc, override_uncomp) in entries {
        assert_eq!(method, 0, "CLI test helper writes stored ZIP entries only");
        let offset = out.len() as u32;
        let payload = raw_data;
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
        out.extend_from_slice(payload);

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
fn test_share_link_n1_json_guards_and_n4_secret_keys() {
    use nmr_core::archive_io::{DEFAULT_MAX_JSON_ENTRY_BYTES, FERRIC_PROJECT_MIME};
    use serde_json::json;

    let tmp = TempDir::new("n1_n4");
    let proj = FerricProject::new("n1", "N1", WorkbenchSessionState::default());
    let manifest_json = serde_json::to_vec(&proj.manifest).unwrap();
    let session_json = serde_json::to_vec(&proj.session).unwrap();

    // (a) > 8 MiB molecule.json rejected fast by `ferric project share-link`.
    let mut big_mol = Vec::with_capacity(DEFAULT_MAX_JSON_ENTRY_BYTES + 128 * 1024);
    big_mol.push(b'[');
    let mut rng: u64 = 0xabcd_ef01_2345_6789;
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
    let big_path = tmp.join("big_mol.ferric");
    fs::write(
        &big_path,
        build_raw_zip_cli_stored(&[
            ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
            ("manifest.json", 0, &manifest_json, None, None),
            ("session.json", 0, &session_json, None, None),
            ("molecule.json", 0, &big_mol, None, None),
        ]),
    )
    .unwrap();
    let out_big = run_ferric(&["project", "share-link", big_path.to_str().unwrap()]);
    assert!(!out_big.status.success());
    assert!(
        String::from_utf8_lossy(&out_big.stderr).contains("8388608"),
        "stderr: {}",
        String::from_utf8_lossy(&out_big.stderr)
    );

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
    let node_path = tmp.join("node_bomb.ferric");
    fs::write(
        &node_path,
        build_raw_zip_cli_stored(&[
            ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
            ("manifest.json", 0, &manifest_json, None, None),
            ("session.json", 0, &session_json, None, None),
            ("molecule.json", 0, node_bomb.as_bytes(), None, None),
        ]),
    )
    .unwrap();
    let out_node = run_ferric(&["project", "share-link", node_path.to_str().unwrap()]);
    assert!(!out_node.status.success());
    assert!(String::from_utf8_lossy(&out_node.stderr).contains("node count"));

    // (c) Nesting depth bomb (> 64).
    let depth_bad = format!("{}{}", "[".repeat(65), "]".repeat(65));
    let depth_path = tmp.join("depth_bomb.ferric");
    fs::write(
        &depth_path,
        build_raw_zip_cli_stored(&[
            ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
            ("manifest.json", 0, &manifest_json, None, None),
            ("session.json", 0, &session_json, None, None),
            ("molecule.json", 0, depth_bad.as_bytes(), None, None),
        ]),
    )
    .unwrap();
    let out_depth = run_ferric(&["project", "share-link", depth_path.to_str().unwrap()]);
    assert!(!out_depth.status.success());
    assert!(String::from_utf8_lossy(&out_depth.stderr).contains("nesting depth"));

    // (d) N4 secret-key deny-list scrubs credentials while keeping inchi_key & smiles.
    let mut secret_proj = load_builtin_starting_point("small-mol-aspirin-1h-13c").unwrap();
    secret_proj.private_notes = Some("CLI_N4_PRIV_NOTE".into());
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
    let n4_path = tmp.join("n4.ferric");
    save_project_file(&n4_path, &secret_proj).unwrap();
    let out_n4 = run_ferric(&["project", "share-link", n4_path.to_str().unwrap()]);
    assert!(
        out_n4.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_n4.stderr)
    );
    let frag = String::from_utf8_lossy(&out_n4.stdout).trim().to_string();
    let decoded = decode_share_fragment(&frag).unwrap();
    let raw_json = serde_json::to_string(&decoded).unwrap();
    for forbidden in [
        "api_key",
        "token",
        "password",
        "access_key",
        "auth_header",
        "credential_id",
        "Authorization",
        "LEAK_API_KEY",
        "LEAK_TOKEN",
        "LEAK_PASSWORD",
        "LEAK_ACCESS_KEY",
        "LEAK_AUTH_HEADER",
        "LEAK_CRED_ID",
        "LEAK_AUTHORIZATION",
        "LEAK_MOL_PRIVATE",
        "CLI_N4_PRIV_NOTE",
    ] {
        assert!(
            !raw_json.contains(forbidden),
            "CLI share-link leaked {forbidden:?}: {raw_json}"
        );
    }
    let mol = decoded.small_molecule.unwrap();
    assert!(mol.get("private_notes").is_none());
    assert_eq!(mol["inchi_key"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N");
    assert_eq!(mol["smiles"], "CC(=O)Oc1ccccc1C(=O)O");
}
