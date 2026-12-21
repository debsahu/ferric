//! CLI subcommand `ferric project` for portable `.ferric` / `.ferric-template` projects,
//! built-in starting points, storage/codec repacking, blind-review sanitization, semantic diffs,
//! SHA-256-verified spectrum relinking, and zero-server `#p=v1:` URL fragment sharing.
//!
//! Provenance: Clean-room original implementation of
//! `docs/specs/25-projects-save-files-and-shareable-starting-points.md` wrapping
//! `nmr_core::project`.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::archive_io::ArrayCodec;
use nmr_core::project::{
    builtin_starting_points, diff_projects, encode_share_fragment, inspect_project_bytes,
    load_builtin_starting_point, load_project_file, relink_missing_spectra, save_project_bytes,
    ArrayData, AssetStorage, FerricProject, ProjectError, ProjectKind, ProvenanceEvent,
    SanitizeOptions, StorageMode, DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, SHARE_FRAGMENT_MAX_BYTES,
    SHARE_FRAGMENT_WARN_BYTES,
};
use nmr_core::session::WorkbenchSessionState;
use serde_json::json;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Top-level usage text for `ferric project`.
pub fn project_usage() -> &'static str {
    "ferric project -- portable .ferric / .ferric-template project container tools\n\
     Usage:\n\
       ferric project inspect    <path> [--json]\n\
       ferric project init       <out.ferric> [--from-starter <id>] [--title <t>] [--mode auto-hybrid|embedded|linked|compact] [--template] [--overwrite]\n\
       ferric project starters   [--json]\n\
       ferric project pack       <in.ferric> <out.ferric> [--mode embedded|linked|compact|auto-hybrid] [--bit-groom <bits>] [--overwrite]\n\
       ferric project sanitize   <in.ferric> <out.ferric> [--blind-review] [--overwrite]\n\
       ferric project diff       <a.ferric> <b.ferric> [--json]\n\
       ferric project relink     <in.ferric> <out.ferric> --search-dir <dir>... [--overwrite]\n\
       ferric project share-link <in.ferric> [--base-url <url>] [--json]\n\n\
     Run `ferric project <subcommand> --help` for subcommand-specific options."
}

fn inspect_usage() -> &'static str {
    "Usage: ferric project inspect <path> [--json]\n\n\
     Inspect manifest metadata, storage policy, spectrum inventory, and provenance\n\
     without decompressing bulk spectrum arrays."
}

fn init_usage() -> &'static str {
    "Usage: ferric project init <out.ferric> [--from-starter <id>] [--title <t>] [--mode auto-hybrid|embedded|linked|compact] [--template] [--overwrite]\n\n\
     Create a new .ferric project (or .ferric-template with --template), optionally\n\
     seeded from one of the 8 built-in starting points (`ferric project starters`).\n\
     Refuses to overwrite an existing output file unless --overwrite is passed."
}

fn starters_usage() -> &'static str {
    "Usage: ferric project starters [--json]\n\n\
     List all 8 built-in synthetic/open starting points with IDs, categories, and tags."
}

fn pack_usage() -> &'static str {
    "Usage: ferric project pack <in.ferric> <out.ferric> [--mode embedded|linked|compact|auto-hybrid] [--bit-groom <bits>] [--overwrite]\n\n\
     Repack an existing .ferric archive with an updated storage policy and optional\n\
     opt-in Zender (2016) f32 bit-grooming (1..=23 retained mantissa bits; lossless by default).\n\
     Refuses to overwrite an existing output file unless --overwrite is passed."
}

fn sanitize_usage() -> &'static str {
    "Usage: ferric project sanitize <in.ferric> <out.ferric> [--blind-review] [--overwrite]\n\n\
     Write a sanitized copy suitable for public deposit or double-blind peer review.\n\
     Default strips absolute host paths and private notes while preserving authors and timestamps;\n\
     --blind-review also strips author names and UTC timestamps.\n\
     Refuses to overwrite an existing output file unless --overwrite is passed."
}

fn diff_usage() -> &'static str {
    "Usage: ferric project diff <a.ferric> <b.ferric> [--json]\n\n\
     Compute a semantic diff (metadata, spectrum SHA-256 digests, session, molecule, provenance)\n\
     between two .ferric / .ferric-template archives."
}

fn relink_usage() -> &'static str {
    "Usage: ferric project relink <in.ferric> <out.ferric> --search-dir <dir>... [--overwrite]\n\n\
     Locate missing linked spectrum files under one or more --search-dir roots.\n\
     Relinks strictly by filename + SHA-256 digest match and reports hash mismatches.\n\
     Refuses to overwrite an existing output file unless --overwrite is passed."
}

fn share_link_usage() -> &'static str {
    "Usage: ferric project share-link <in.ferric> [--base-url <url>] [--json]\n\n\
     Encode a compact project snapshot as a zero-server `#p=v1:` URL fragment.\n\
     Warns on stderr above 8 KiB (8192 bytes) and exits non-zero above 64 KiB (65536 bytes)."
}

/// Entrypoint for `ferric project ...`.
pub fn run_project_cli(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!("{}", project_usage());
        return Ok(());
    }
    match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "init" => cmd_init(&args[1..]),
        "starters" => cmd_starters(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "sanitize" => cmd_sanitize(&args[1..]),
        "diff" => cmd_diff(&args[1..]),
        "relink" => cmd_relink(&args[1..]),
        "share-link" => cmd_share_link(&args[1..]),
        other => Err(format!(
            "unknown `ferric project` subcommand {other:?}\n\n{}",
            project_usage()
        )),
    }
}

fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "-h" || a == "--help")
}

fn parse_storage_mode(raw: &str) -> Result<StorageMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto-hybrid" | "auto_hybrid" | "hybrid" => Ok(StorageMode::AutoHybrid {
            max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
        }),
        "embedded" | "embed" => Ok(StorageMode::Embedded),
        "linked" | "link" => Ok(StorageMode::Linked),
        "compact" => Ok(StorageMode::Compact),
        other => Err(format!(
            "unknown --mode {other:?}; expected auto-hybrid, embedded, linked, or compact"
        )),
    }
}

fn storage_mode_label(mode: StorageMode) -> String {
    match mode {
        StorageMode::AutoHybrid { max_embed_bytes } => {
            format!("auto-hybrid (max_embed_bytes={max_embed_bytes})")
        }
        StorageMode::Embedded => "embedded".to_string(),
        StorageMode::Linked => "linked".to_string(),
        StorageMode::Compact => "compact".to_string(),
    }
}

fn sanitize_project_id(raw: &str) -> String {
    let mut id = String::with_capacity(raw.len().max(1));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            id.push(ch.to_ascii_lowercase());
        } else {
            id.push('-');
        }
    }
    let trimmed = id.trim_matches('-');
    if trimmed.is_empty() {
        "project".to_string()
    } else {
        trimmed.to_string()
    }
}

fn sanitize_terminal_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = raw[i..].chars().next().unwrap_or('\0');
        if ch == '\x1b' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                // CSI: ESC [ params intermediates final
                b'[' => {
                    i += 1;
                    while i < bytes.len() && (0x30..=0x3F).contains(&bytes[i]) {
                        i += 1;
                    }
                    while i < bytes.len() && (0x20..=0x2F).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() && (0x40..=0x7E).contains(&bytes[i]) {
                        i += 1;
                    }
                }
                // OSC: ESC ] ... (BEL or ESC \)
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                _ => {
                    let next_len = raw[i..].chars().next().map(char::len_utf8).unwrap_or(1);
                    i += next_len;
                }
            }
            continue;
        }
        let is_bidi_or_fmt = matches!(
            ch,
            '\u{00AD}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{206F}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        );
        if !ch.is_control() && !is_bidi_or_fmt {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    out
}

fn short_sha(hex: &str) -> &str {
    if hex.len() > 12 {
        &hex[..12]
    } else {
        hex
    }
}

fn write_project_atomic(
    path: &Path,
    project: &FerricProject,
    overwrite: bool,
) -> Result<(), String> {
    let bytes = save_project_bytes(project).map_err(|e| e.to_string())?;
    if !overwrite && fs::symlink_metadata(path).is_ok() {
        return Err(format!(
            "refusing to overwrite existing file '{}'; pass --overwrite to replace it",
            path.display()
        ));
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project.ferric");
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        if overwrite {
            fs::rename(&tmp_path, path)?;
        } else {
            match fs::hard_link(&tmp_path, path) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_path);
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::Unsupported
                            | std::io::ErrorKind::PermissionDenied
                            | std::io::ErrorKind::InvalidInput
                    ) =>
                {
                    let _ = fs::remove_file(&tmp_path);
                    let mut dst = OpenOptions::new().write(true).create_new(true).open(path)?;
                    if let Err(werr) = dst.write_all(&bytes).and_then(|()| dst.sync_all()) {
                        drop(dst);
                        let _ = fs::remove_file(path);
                        return Err(werr);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        if !overwrite && err.kind() == std::io::ErrorKind::AlreadyExists {
            return Err(format!(
                "refusing to overwrite existing file '{}'; pass --overwrite to replace it",
                path.display()
            ));
        }
        return Err(format!("failed to write '{}': {err}", path.display()));
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", inspect_usage());
        return Ok(());
    }
    let mut target: Option<PathBuf> = None;
    let mut json_out = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project inspect`\n\n{}",
                    inspect_usage()
                ));
            }
            pos => {
                if target.is_some() {
                    return Err(format!(
                        "unexpected extra argument {pos:?}\n\n{}",
                        inspect_usage()
                    ));
                }
                target = Some(PathBuf::from(pos));
            }
        }
    }
    let path = target.ok_or_else(|| format!("missing <path>\n\n{}", inspect_usage()))?;
    let bytes = fs::read(&path).map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let manifest = inspect_project_bytes(&bytes).map_err(|e| e.to_string())?;

    if json_out {
        let s = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("failed to serialize manifest JSON: {e}"))?;
        println!("{s}");
    } else {
        println!("Title: {}", sanitize_terminal_text(&manifest.title));
        println!("ID: {}", sanitize_terminal_text(&manifest.project_id));
        println!(
            "Kind: {:?}  |  Schema: v{}  |  FERRIC: {}",
            manifest.kind,
            manifest.schema_version,
            sanitize_terminal_text(&manifest.ferric_version)
        );
        println!("Storage: {}", storage_mode_label(manifest.storage_mode));
        if !manifest.authors.is_empty() {
            let safe_authors: Vec<String> = manifest
                .authors
                .iter()
                .map(|a| sanitize_terminal_text(a))
                .collect();
            println!("Authors: {}", safe_authors.join(", "));
        }
        if !manifest.tags.is_empty() {
            let safe_tags: Vec<String> = manifest
                .tags
                .iter()
                .map(|t| sanitize_terminal_text(t))
                .collect();
            println!("Tags: {}", safe_tags.join(", "));
        }
        println!(
            "Summary: {} spectra ({} embedded bytes), seq_len={}, peaks={}, assignments={}, small_molecule={}, provenance={}",
            manifest.spectra_count,
            manifest.total_embedded_bytes,
            manifest.sequence_len,
            manifest.peak_count,
            manifest.assignment_count,
            manifest.has_small_molecule,
            manifest.provenance.len()
        );
        for spec in &manifest.spectra {
            let backing = match &spec.storage {
                AssetStorage::Embedded {
                    codec, byte_len, ..
                } => format!("embedded ({codec:?}, {byte_len} B)"),
                AssetStorage::Linked { relative_path, .. } => {
                    let stripped = spec
                        .notes
                        .as_deref()
                        .is_some_and(|n| n.contains("stripped in compact mode"));
                    if stripped {
                        format!(
                            "linked ({}, array stripped — relink required)",
                            sanitize_terminal_text(relative_path)
                        )
                    } else {
                        format!("linked ({})", sanitize_terminal_text(relative_path))
                    }
                }
                AssetStorage::RegenerateFromRecipe { recipe } => {
                    format!("recipe ({})", sanitize_terminal_text(&recipe.kind))
                }
            };
            println!(
                "  - {} [{}] dims={:?} {} sha256={}",
                sanitize_terminal_text(&spec.id),
                sanitize_terminal_text(&spec.experiment),
                spec.dims,
                backing,
                sanitize_terminal_text(short_sha(&spec.sha256))
            );
        }
    }
    Ok(())
}

fn cmd_init(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", init_usage());
        return Ok(());
    }
    let mut out_path: Option<PathBuf> = None;
    let mut from_starter: Option<String> = None;
    let mut title: Option<String> = None;
    let mut mode: Option<StorageMode> = None;
    let mut is_template = false;
    let mut overwrite = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--from-starter" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --from-starter".to_string())?;
                from_starter = Some(v.clone());
            }
            "--title" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --title".to_string())?;
                title = Some(v.clone());
            }
            "--mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --mode".to_string())?;
                mode = Some(parse_storage_mode(v)?);
            }
            "--template" => is_template = true,
            "--overwrite" => overwrite = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project init`\n\n{}",
                    init_usage()
                ));
            }
            pos => {
                if out_path.is_some() {
                    return Err(format!(
                        "unexpected extra argument {pos:?}\n\n{}",
                        init_usage()
                    ));
                }
                out_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let out = out_path.ok_or_else(|| format!("missing <out.ferric>\n\n{}", init_usage()))?;
    let stem = out
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("project");

    let mut project = if let Some(starter_id) = from_starter.as_deref() {
        let mut p = load_builtin_starting_point(starter_id).map_err(|e| e.to_string())?;
        p.kind = if is_template {
            ProjectKind::Template
        } else {
            ProjectKind::Project
        };
        p.provenance.push(ProvenanceEvent {
            timestamp_utc: String::new(),
            actor: None,
            action: "project_init_from_starter".to_string(),
            input_sha256: Vec::new(),
            output_sha256: None,
            tool_version: nmr_core::VERSION.to_string(),
            note: Some(format!("initialized from starter '{starter_id}'")),
        });
        p
    } else {
        let default_title = title.as_deref().unwrap_or(stem);
        let mut p = FerricProject::new(
            sanitize_project_id(stem),
            default_title,
            WorkbenchSessionState::default(),
        );
        p.kind = if is_template {
            ProjectKind::Template
        } else {
            ProjectKind::Project
        };
        p.provenance.push(ProvenanceEvent {
            timestamp_utc: String::new(),
            actor: None,
            action: "project_init".to_string(),
            input_sha256: Vec::new(),
            output_sha256: None,
            tool_version: nmr_core::VERSION.to_string(),
            note: Some("created empty project".to_string()),
        });
        p
    };

    if let Some(t) = title {
        project.title = t;
    }
    if let Some(m) = mode {
        project.storage_mode = m;
    }

    // In linked mode, preserve recipes verbatim and reject embedded spectra lacking a backing file path on disk.
    for spec in &project.spectra {
        let eff_mode = spec.storage_override.unwrap_or(project.storage_mode);
        if matches!(eff_mode, StorageMode::Linked)
            && matches!(spec.storage, AssetStorage::Embedded { .. })
        {
            return Err(format!(
                "spectrum '{}' is embedded without a backing file path on disk and cannot be packed with --mode linked; use --mode embedded or --mode auto-hybrid instead",
                sanitize_terminal_text(&spec.id)
            ));
        }
    }
    project.sync_manifest();

    write_project_atomic(&out, &project, overwrite)?;
    println!(
        "Initialized {:?} '{}' ({}) at {}",
        project.kind,
        project.title,
        storage_mode_label(project.storage_mode),
        out.display()
    );
    Ok(())
}

fn cmd_starters(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", starters_usage());
        return Ok(());
    }
    let mut json_out = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            other => {
                return Err(format!(
                    "unknown argument {other:?} for `ferric project starters`\n\n{}",
                    starters_usage()
                ));
            }
        }
    }
    let starters = builtin_starting_points();
    if json_out {
        let s = serde_json::to_string_pretty(&starters)
            .map_err(|e| format!("failed to serialize starters JSON: {e}"))?;
        println!("{s}");
    } else {
        for info in &starters {
            println!("{:<35}  {:<18}  {}", info.id, info.category, info.title);
            println!("  {} [tags: {}]", info.description, info.tags.join(", "));
        }
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", pack_usage());
        return Ok(());
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut mode: Option<StorageMode> = None;
    let mut bit_groom_bits: Option<u8> = None;
    let mut overwrite = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --mode".to_string())?;
                mode = Some(parse_storage_mode(v)?);
            }
            "--bit-groom" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --bit-groom".to_string())?;
                let bits: u8 = v.parse().map_err(|e| {
                    format!("invalid --bit-groom value {v:?}: {e} (expected integer 1..=23)")
                })?;
                if bits == 0 || bits > 23 {
                    return Err(format!(
                        "--bit-groom must be in 1..=23 retained mantissa bits, got {bits}"
                    ));
                }
                bit_groom_bits = Some(bits);
            }
            "--overwrite" => overwrite = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project pack`\n\n{}",
                    pack_usage()
                ));
            }
            pos => positional.push(PathBuf::from(pos)),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected <in.ferric> <out.ferric>\n\n{}",
            pack_usage()
        ));
    }
    let (in_path, out_path) = (&positional[0], &positional[1]);
    let mut project = load_project_file(in_path).map_err(|e| e.to_string())?;

    if let Some(m) = mode {
        project.storage_mode = m;
    }

    // In linked mode, preserve recipes verbatim and reject embedded spectra lacking a backing file path on disk.
    for spec in &project.spectra {
        let eff_mode = spec.storage_override.unwrap_or(project.storage_mode);
        if matches!(eff_mode, StorageMode::Linked)
            && matches!(spec.storage, AssetStorage::Embedded { .. })
        {
            return Err(format!(
                "spectrum '{}' is embedded without a backing file path on disk and cannot be packed with --mode linked; use --mode embedded or --mode auto-hybrid instead",
                sanitize_terminal_text(&spec.id)
            ));
        }
    }

    let mut groomed_count = 0usize;
    let mut skipped_f64_count = 0usize;
    if let Some(bits) = bit_groom_bits {
        for spec in &mut project.spectra {
            match spec.inline_data {
                Some(ArrayData::F32(_)) => {
                    spec.codec_override = Some(ArrayCodec::BitGroomedShuffleDeltaDeflateF32 {
                        keep_mantissa_bits: bits,
                    });
                    groomed_count += 1;
                }
                Some(ArrayData::F64(_)) => {
                    skipped_f64_count += 1;
                }
                None => {}
            }
        }
        if skipped_f64_count > 0 {
            eprintln!(
                "note: {skipped_f64_count} f64 spectrum asset(s) kept lossless (--bit-groom applies to f32 arrays only)"
            );
        }
    }

    let mut dropped_compact_ids: Vec<String> = Vec::new();
    for spec in &project.spectra {
        let eff_mode = spec.storage_override.unwrap_or(project.storage_mode);
        if matches!(eff_mode, StorageMode::Compact)
            && !matches!(spec.storage, AssetStorage::RegenerateFromRecipe { .. })
            && (spec.inline_data.is_some() || matches!(spec.storage, AssetStorage::Embedded { .. }))
        {
            dropped_compact_ids.push(sanitize_terminal_text(&spec.id));
        }
    }

    let mut note = match bit_groom_bits {
        Some(bits) => format!(
            "repacked with mode={}, bit_groom_keep_mantissa_bits={bits} ({groomed_count} f32 spectrum asset(s))",
            storage_mode_label(project.storage_mode)
        ),
        None => format!("repacked with mode={}", storage_mode_label(project.storage_mode)),
    };
    if !dropped_compact_ids.is_empty() {
        note.push_str(&format!(
            "; dropped raw binary arrays for {} spectrum asset(s)",
            dropped_compact_ids.len()
        ));
    }
    project.provenance.push(ProvenanceEvent {
        timestamp_utc: String::new(),
        actor: None,
        action: "project_pack".to_string(),
        input_sha256: Vec::new(),
        output_sha256: None,
        tool_version: nmr_core::VERSION.to_string(),
        note: Some(note),
    });
    project.sync_manifest();

    write_project_atomic(out_path, &project, overwrite)?;
    if !dropped_compact_ids.is_empty() {
        eprintln!(
            "Warning: compact mode dropped raw binary arrays for {} spectrum asset(s) ({}); non-recipe spectra now require relinking to restore spectral data (RegenerateFromRecipe assets were preserved untouched)",
            dropped_compact_ids.len(),
            dropped_compact_ids.join(", ")
        );
    }
    println!(
        "Packed {} -> {} ({})",
        in_path.display(),
        out_path.display(),
        storage_mode_label(project.storage_mode)
    );
    Ok(())
}

fn cmd_sanitize(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", sanitize_usage());
        return Ok(());
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut blind_review = false;
    let mut overwrite = false;

    for arg in args {
        match arg.as_str() {
            "--blind-review" => blind_review = true,
            "--overwrite" => overwrite = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project sanitize`\n\n{}",
                    sanitize_usage()
                ));
            }
            pos => positional.push(PathBuf::from(pos)),
        }
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected <in.ferric> <out.ferric>\n\n{}",
            sanitize_usage()
        ));
    }
    let (in_path, out_path) = (&positional[0], &positional[1]);
    let project = load_project_file(in_path).map_err(|e| e.to_string())?;
    let opts = if blind_review {
        SanitizeOptions::default()
    } else {
        SanitizeOptions {
            strip_absolute_paths: true,
            strip_authors: false,
            strip_timestamps: false,
            strip_private_notes: true,
            strip_title: false,
        }
    };
    let sanitized = project.sanitize_for_sharing(opts);
    write_project_atomic(out_path, &sanitized, overwrite)?;
    let profile = if blind_review {
        "blind-review (paths, private notes, authors, timestamps stripped)"
    } else {
        "public-deposit (paths and private notes stripped)"
    };
    println!(
        "Sanitized {} -> {} [{}]",
        in_path.display(),
        out_path.display(),
        profile
    );
    Ok(())
}

fn cmd_diff(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", diff_usage());
        return Ok(());
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut json_out = false;

    for arg in args {
        match arg.as_str() {
            "--json" => json_out = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project diff`\n\n{}",
                    diff_usage()
                ));
            }
            pos => positional.push(PathBuf::from(pos)),
        }
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected <a.ferric> <b.ferric>\n\n{}",
            diff_usage()
        ));
    }
    let a = load_project_file(&positional[0]).map_err(|e| e.to_string())?;
    let b = load_project_file(&positional[1]).map_err(|e| e.to_string())?;
    let diff = diff_projects(&a, &b);

    if json_out {
        let s = serde_json::to_string_pretty(&diff)
            .map_err(|e| format!("failed to serialize diff JSON: {e}"))?;
        println!("{s}");
    } else if diff.is_empty() {
        println!("Projects are semantically identical.");
    } else {
        if !diff.metadata_changes.is_empty() {
            println!("Metadata changes:");
            for ch in &diff.metadata_changes {
                println!(
                    "  * {}: {} -> {}",
                    sanitize_terminal_text(&ch.field),
                    sanitize_terminal_text(&ch.before),
                    sanitize_terminal_text(&ch.after)
                );
            }
        }
        if !diff.spectra_added.is_empty() {
            let safe: Vec<String> = diff
                .spectra_added
                .iter()
                .map(|s| sanitize_terminal_text(s))
                .collect();
            println!("Spectra added: {}", safe.join(", "));
        }
        if !diff.spectra_removed.is_empty() {
            let safe: Vec<String> = diff
                .spectra_removed
                .iter()
                .map(|s| sanitize_terminal_text(s))
                .collect();
            println!("Spectra removed: {}", safe.join(", "));
        }
        if !diff.spectra_modified.is_empty() {
            println!("Spectra modified:");
            for sm in &diff.spectra_modified {
                let safe_changes: Vec<String> = sm
                    .changes
                    .iter()
                    .map(|c| sanitize_terminal_text(c))
                    .collect();
                println!(
                    "  * {}: {}",
                    sanitize_terminal_text(&sm.id),
                    safe_changes.join("; ")
                );
            }
        }
        if diff.session_changed {
            let safe_summary: Vec<String> = diff
                .session_summary
                .iter()
                .map(|s| sanitize_terminal_text(s))
                .collect();
            println!("Session changes: {}", safe_summary.join("; "));
        }
        if diff.molecule_changed {
            println!("Small-molecule payload changed.");
        }
        if diff.provenance_added > 0 || diff.provenance_removed > 0 {
            println!(
                "Provenance events: +{} / -{}",
                diff.provenance_added, diff.provenance_removed
            );
        }
    }
    Ok(())
}

fn cmd_relink(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", relink_usage());
        return Ok(());
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let mut overwrite = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--search-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --search-dir".to_string())?;
                search_dirs.push(PathBuf::from(v));
            }
            "--overwrite" => overwrite = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project relink`\n\n{}",
                    relink_usage()
                ));
            }
            pos => positional.push(PathBuf::from(pos)),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected <in.ferric> <out.ferric>\n\n{}",
            relink_usage()
        ));
    }
    if search_dirs.is_empty() {
        return Err(format!(
            "at least one --search-dir <dir> is required\n\n{}",
            relink_usage()
        ));
    }

    let (in_path, out_path) = (&positional[0], &positional[1]);
    let mut project = load_project_file(in_path).map_err(|e| e.to_string())?;
    let report = relink_missing_spectra(&mut project, &search_dirs);

    project.provenance.push(ProvenanceEvent {
        timestamp_utc: String::new(),
        actor: None,
        action: "project_relink".to_string(),
        input_sha256: Vec::new(),
        output_sha256: None,
        tool_version: nmr_core::VERSION.to_string(),
        note: Some(format!(
            "relinked={}, hash_mismatches={}, missing={}",
            report.relinked.len(),
            report.hash_mismatches.len(),
            report.missing.len()
        )),
    });
    project.sync_manifest();

    write_project_atomic(out_path, &project, overwrite)?;
    println!(
        "Relink complete: {} relinked, {} hash mismatch(es) rejected, {} missing -> {}",
        report.relinked.len(),
        report.hash_mismatches.len(),
        report.missing.len(),
        out_path.display()
    );
    for item in &report.relinked {
        println!(
            "  [ok] {} -> {} ({})",
            sanitize_terminal_text(&item.spectrum_id),
            sanitize_terminal_text(&item.new_relative_path),
            sanitize_terminal_text(&item.matched_path.display().to_string())
        );
    }
    for mm in &report.hash_mismatches {
        println!(
            "  [rejected hash mismatch] {} at {} (expected {}, got {})",
            sanitize_terminal_text(&mm.spectrum_id),
            sanitize_terminal_text(&mm.candidate_path.display().to_string()),
            sanitize_terminal_text(short_sha(&mm.expected_sha256)),
            sanitize_terminal_text(short_sha(&mm.actual_sha256))
        );
    }
    for miss in &report.missing {
        println!("  [missing] {}", sanitize_terminal_text(miss));
    }
    Ok(())
}

fn cmd_share_link(args: &[String]) -> Result<(), String> {
    if has_help_flag(args) {
        println!("{}", share_link_usage());
        return Ok(());
    }
    let mut in_path: Option<PathBuf> = None;
    let mut base_url: Option<String> = None;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--base-url" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --base-url".to_string())?;
                base_url = Some(v.clone());
            }
            "--json" => json_out = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown option {other:?} for `ferric project share-link`\n\n{}",
                    share_link_usage()
                ));
            }
            pos => {
                if in_path.is_some() {
                    return Err(format!(
                        "unexpected extra argument {pos:?}\n\n{}",
                        share_link_usage()
                    ));
                }
                in_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let path = in_path.ok_or_else(|| format!("missing <in.ferric>\n\n{}", share_link_usage()))?;
    let project = load_project_file(&path).map_err(|e| e.to_string())?;
    let encoded = encode_share_fragment(&project).map_err(|e| match e {
        ProjectError::ShareFragmentTooLarge { len, max } => {
            format!(
                "share fragment is {len} bytes, exceeding the {max}-byte hard limit; \
                 export a compact project or host the .ferric file over HTTPS instead"
            )
        }
        other => other.to_string(),
    })?;

    if encoded.exceeds_warn_threshold {
        eprintln!(
            "warning: share fragment is {} bytes (>{SHARE_FRAGMENT_WARN_BYTES} bytes); \
             chat clients or mail gateways may truncate long URLs",
            encoded.byte_len
        );
    }

    let url = match base_url.as_deref() {
        Some(base) => {
            let trimmed = base.split('#').next().unwrap_or(base).trim();
            format!("{trimmed}{}", encoded.fragment)
        }
        None => encoded.fragment.clone(),
    };

    if json_out {
        let val = json!({
            "fragment": encoded.fragment,
            "url": url,
            "byte_len": encoded.byte_len,
            "exceeds_warn_threshold": encoded.exceeds_warn_threshold,
            "warn_threshold_bytes": SHARE_FRAGMENT_WARN_BYTES,
            "max_bytes": SHARE_FRAGMENT_MAX_BYTES,
        });
        let s = serde_json::to_string_pretty(&val)
            .map_err(|e| format!("failed to serialize share-link JSON: {e}"))?;
        println!("{s}");
    } else {
        println!("{url}");
    }
    Ok(())
}
