//! Cross-platform persistence, crash recovery, desktop launch argument parsing, and browser
//! sharing helpers for `.ferric` project and `.ferric-template` files.
//!
//! Provenance: Clean-room original GUI persistence layer implementing the client-side storage,
//! recovery, and URL-sharing contract in
//! `docs/specs/25-projects-save-files-and-shareable-starting-points.md`.
//! Intentionally decoupled from `nmr_core::project` so archive/manifest serialization can be
//! wired directly onto these byte/string/metadata primitives.

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

/// Standard file extension for FERRIC project archives (without leading dot).
pub const PROJECT_EXTENSION: &str = "ferric";
/// Standard file extension for FERRIC lab template archives (without leading dot).
pub const TEMPLATE_EXTENSION: &str = "ferric-template";
/// MIME type for `.ferric` project archives.
pub const PROJECT_MIME_TYPE: &str = "application/vnd.ferric.project+zip";
/// MIME type for `.ferric-template` template archives.
pub const TEMPLATE_MIME_TYPE: &str = "application/vnd.ferric.template+zip";

/// Maximum entries retained in [`RecentProjectsStore`].
pub const MAX_RECENT_PROJECTS: usize = 20;
/// Number of rotating crash-recovery snapshot slots.
pub const MAX_RECOVERY_SNAPSHOTS: usize = 3;
/// Default autosave debounce window in seconds.
pub const DEFAULT_AUTOSAVE_DEBOUNCE_SECS: u64 = 30;

/// Prefix for client-side shareable URL hash fragments (`#p=v1:<base64url>`).
pub const URL_FRAGMENT_PREFIX: &str = "#p=v1:";
/// Soft warning threshold for URL hash fragment size (8 KiB).
pub const URL_FRAGMENT_WARN_BYTES: usize = 8 * 1024;
/// Hard cap for URL hash fragment size (64 KiB).
pub const URL_FRAGMENT_MAX_BYTES: usize = 64 * 1024;
/// Hard response size cap for explicit-confirm remote HTTPS fetches (25 MiB).
pub const MAX_REMOTE_FETCH_BYTES: usize = 25 * 1024 * 1024;

/// Browser `localStorage` key for [`RecentProjectsStore`].
pub const RECENT_PROJECTS_STORAGE_KEY: &str = "ferric.recent_projects.v1";
/// Browser `localStorage` key for [`CrashRecoveryStore`] metadata.
pub const RECOVERY_META_STORAGE_KEY: &str = "ferric.recovery_meta.v1";
/// Browser `localStorage` key for the unclean-exit sentinel marker.
pub const RECOVERY_SENTINEL_STORAGE_KEY: &str = "ferric.recovery_active.v1";
/// Browser `localStorage` key prefix for rotating snapshot slot payloads.
pub const RECOVERY_SLOT_STORAGE_PREFIX: &str = "ferric.recovery_slot.v1.";

/// Default kind string for standard project archives.
pub const KIND_PROJECT: &str = "project";
/// Default kind string for lab template archives.
pub const KIND_TEMPLATE: &str = "template";
/// Default kind string for built-in starting points.
pub const KIND_STARTING_POINT: &str = "starting-point";
/// Default kind string for projects imported from an HTTPS URL.
pub const KIND_URL_IMPORT: &str = "url-import";

const RECOVERY_SCHEMA_VERSION: u32 = 1;
const RECENT_SCHEMA_VERSION: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const RECOVERY_META_FILENAME: &str = "recovery_meta.json";
#[cfg(not(target_arch = "wasm32"))]
const RECOVERY_SENTINEL_FILENAME: &str = "session_active.sentinel";

#[cfg(not(target_arch = "wasm32"))]
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Extensions, filenames, and startup arguments
// ---------------------------------------------------------------------------

/// Return `true` if `path_or_name` ends with `.ferric` (case-insensitive).
pub fn is_project_filename(path_or_name: &str) -> bool {
    let base = file_basename(unquote_arg(path_or_name));
    base.to_ascii_lowercase()
        .ends_with(&format!(".{PROJECT_EXTENSION}"))
}

/// Return `true` if `path_or_name` ends with `.ferric-template` (case-insensitive).
pub fn is_template_filename(path_or_name: &str) -> bool {
    let base = file_basename(unquote_arg(path_or_name));
    base.to_ascii_lowercase()
        .ends_with(&format!(".{TEMPLATE_EXTENSION}"))
}

/// Ensure `path` ends with `.ferric` (when `is_template == false`) or `.ferric-template`
/// (when `is_template == true`), swapping between the two extensions if needed.
///
/// Only the final path component is inspected so directory names containing `.ferric` are never
/// misinterpreted as file extensions.
pub fn normalize_project_extension(path: &str, is_template: bool) -> String {
    let trimmed = path.trim();
    let target_ext = if is_template {
        TEMPLATE_EXTENSION
    } else {
        PROJECT_EXTENSION
    };
    if trimmed.is_empty() {
        return format!("untitled.{target_ext}");
    }

    let (dir_prefix, base) = split_dir_and_basename(trimmed);
    let lower = base.to_ascii_lowercase();
    let dot_template = format!(".{TEMPLATE_EXTENSION}");
    let dot_project = format!(".{PROJECT_EXTENSION}");

    let stem = if let Some(s) = strip_suffix_len(&lower, base, &dot_template) {
        s
    } else if let Some(s) = strip_suffix_len(&lower, base, &dot_project) {
        s
    } else {
        base
    };

    if stem.is_empty() {
        format!("{dir_prefix}untitled.{target_ext}")
    } else {
        format!("{dir_prefix}{stem}.{target_ext}")
    }
}

/// Build a safe single-component filename for browser downloads with normalized extension.
pub fn sanitize_download_filename(title: &str, is_template: bool) -> String {
    let cleaned: String = title
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '_' || c == '.');
    let fallback = if is_template {
        "ferric_template"
    } else {
        "ferric_project"
    };
    let candidate = if trimmed.is_empty() {
        fallback
    } else {
        trimmed
    };
    normalize_project_extension(candidate, is_template)
}

/// Parse desktop launch arguments (excluding `argv[0]`, e.g. `std::env::args().skip(1)`) and
/// return the first `.ferric` or `.ferric-template` path.
///
/// Flags beginning with `-` are skipped until a `--` end-of-options separator is seen, after
/// which all remaining arguments are treated as positional paths (even if starting with `-`).
/// Matching outer quotes (`"..."` or `'...'`) are stripped cleanly.
pub fn extract_startup_project_arg<I, S>(args: I) -> Option<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut after_double_dash = false;
    for raw in args {
        let token = raw.as_ref().trim();
        if token.is_empty() {
            continue;
        }
        if !after_double_dash {
            if token == "--" {
                after_double_dash = true;
                continue;
            }
            if token.starts_with('-') {
                continue;
            }
        }
        let unquoted = unquote_arg(token);
        if is_project_filename(unquoted) || is_template_filename(unquoted) {
            return Some(unquoted.to_string());
        }
    }
    None
}

fn split_dir_and_basename(path: &str) -> (&str, &str) {
    match path.rfind(['/', '\\']) {
        Some(idx) => (&path[..=idx], &path[idx + 1..]),
        None => ("", path),
    }
}

fn file_basename(path: &str) -> &str {
    split_dir_and_basename(path).1
}

fn strip_suffix_len<'a>(lower: &str, original: &'a str, suffix: &str) -> Option<&'a str> {
    if lower.ends_with(suffix) {
        Some(&original[..original.len() - suffix.len()])
    } else {
        None
    }
}

fn unquote_arg(raw: &str) -> &str {
    let mut s = raw.trim();
    loop {
        if s.len() >= 2
            && ((s.starts_with('"') && s.ends_with('"'))
                || (s.starts_with('\'') && s.ends_with('\'')))
        {
            s = s[1..s.len() - 1].trim();
        } else {
            break;
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Native atomic file writes & default config directories
// ---------------------------------------------------------------------------

/// Atomically write `bytes` to `path` via a sibling temp file, `sync_all`, and `rename`.
///
/// Requires the parent directory to already exist. On any write, sync, or rename failure, the
/// temporary sibling file is deleted before returning the error.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_atomic_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> Result<(), String> {
    let dest = path.as_ref();
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| format!("destination path has no file name: {}", dest.display()))?;
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(format!(
            "parent directory does not exist or is not a directory: {}",
            parent.display()
        ));
    }

    let pid = std::process::id();
    let (tmp_path, mut tmp_file) = loop {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "failed to create temp file {}: {e}",
                    candidate.display()
                ));
            }
        }
    };

    let write_res = (|| -> Result<(), String> {
        tmp_file
            .write_all(bytes)
            .map_err(|e| format!("failed to write temp file {}: {e}", tmp_path.display()))?;
        tmp_file
            .sync_all()
            .map_err(|e| format!("failed to sync temp file {}: {e}", tmp_path.display()))?;
        drop(tmp_file);
        fs::rename(&tmp_path, dest).map_err(|e| {
            format!(
                "failed to atomically rename {} -> {}: {e}",
                tmp_path.display(),
                dest.display()
            )
        })?;
        // Best-effort directory sync so rename durability is flushed on POSIX filesystems.
        #[cfg(unix)]
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Resolve the OS-standard per-user configuration directory for FERRIC without extra crates.
#[cfg(not(target_arch = "wasm32"))]
pub fn default_config_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("ferric")
            })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()))
            .map(|base| PathBuf::from(base).join("ferric"))
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("ferric"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| PathBuf::from(home).join(".config").join("ferric"))
    }
}

// ---------------------------------------------------------------------------
// RecentProjectsStore
// ---------------------------------------------------------------------------

/// Metadata record stored inside [`RecentProjectsStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecentProjectEntry {
    /// Filesystem path on desktop or logical ID / URL on web.
    pub path_or_id: String,
    /// User-visible project or template title.
    pub title: String,
    /// Kind tag (e.g. `project`, `template`, `starting-point`, `url-import`).
    pub kind: String,
    /// ISO-8601 UTC timestamp string of last open/save.
    pub updated_utc: String,
    /// Number of spectra referenced by the project.
    pub spectra_count: usize,
    /// Pinned entries remain at the top and are protected from eviction.
    pub pinned: bool,
}

impl RecentProjectEntry {
    fn to_json_value(&self) -> Value {
        json!({
            "path_or_id": self.path_or_id,
            "title": self.title,
            "kind": self.kind,
            "updated_utc": self.updated_utc,
            "spectra_count": self.spectra_count,
            "pinned": self.pinned,
        })
    }

    fn from_json_value(v: &Value) -> Result<Self, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| "recent project entry must be a JSON object".to_string())?;
        let path_or_id = require_non_empty_string(obj, "path_or_id")?;
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or(&path_or_id)
            .to_string();
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or(KIND_PROJECT)
            .to_string();
        let updated_utc = obj
            .get("updated_utc")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let spectra_count = obj
            .get("spectra_count")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let pinned = obj.get("pinned").and_then(Value::as_bool).unwrap_or(false);
        Ok(Self {
            path_or_id,
            title,
            kind,
            updated_utc,
            spectra_count,
            pinned,
        })
    }
}

/// Persistent list of up to [`MAX_RECENT_PROJECTS`] (`20`) recently opened projects/templates.
///
/// Pinned entries always precede unpinned entries. Touching an entry moves it to the top of its
/// pinned/unpinned group while preserving an existing pin flag.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecentProjectsStore {
    entries: Vec<RecentProjectEntry>,
}

impl RecentProjectsStore {
    /// Create an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow all entries in display order (pinned first, most recently touched first).
    pub fn entries(&self) -> &[RecentProjectEntry] {
        &self.entries
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no recent projects are recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert or refresh an entry, moving it to the top of its group (pinned or unpinned).
    ///
    /// If `entries.len() > MAX_RECENT_PROJECTS`, the oldest unpinned entries are evicted.
    pub fn add_or_touch(&mut self, mut entry: RecentProjectEntry) {
        if entry.path_or_id.trim().is_empty() {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.path_or_id == entry.path_or_id)
        {
            let existing = self.entries.remove(pos);
            // Re-opening a pinned project must not silently unpin it.
            entry.pinned = existing.pinned || entry.pinned;
        }

        if entry.pinned {
            self.entries.insert(0, entry);
        } else {
            let insert_at = self
                .entries
                .iter()
                .position(|e| !e.pinned)
                .unwrap_or(self.entries.len());
            self.entries.insert(insert_at, entry);
        }

        self.evict_excess_unpinned();
    }

    /// Remove the entry with matching `path_or_id`, returning `true` if found.
    pub fn remove(&mut self, path_or_id: &str) -> bool {
        if let Some(pos) = self.entries.iter().position(|e| e.path_or_id == path_or_id) {
            self.entries.remove(pos);
            true
        } else {
            false
        }
    }

    /// Toggle the `pinned` flag for `path_or_id`, re-ordering groups accordingly.
    ///
    /// Returns the new pin state, or `None` if `path_or_id` is not present.
    pub fn toggle_pin(&mut self, path_or_id: &str) -> Option<bool> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.path_or_id == path_or_id)?;
        let mut entry = self.entries.remove(pos);
        entry.pinned = !entry.pinned;
        let new_state = entry.pinned;
        if new_state {
            self.entries.insert(0, entry);
        } else {
            let insert_at = self
                .entries
                .iter()
                .position(|e| !e.pinned)
                .unwrap_or(self.entries.len());
            self.entries.insert(insert_at, entry);
        }
        self.evict_excess_unpinned();
        Some(new_state)
    }

    /// Serialize the store to pretty-printed JSON.
    pub fn to_json_string(&self) -> Result<String, String> {
        let payload = json!({
            "schema_version": RECENT_SCHEMA_VERSION,
            "entries": self.entries.iter().map(RecentProjectEntry::to_json_value).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize recent projects JSON: {e}"))
    }

    /// Deserialize the store from JSON, normalizing group order and enforcing eviction.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let val: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse recent projects JSON: {e}"))?;
        let raw_entries = val
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| "recent projects JSON missing 'entries' array".to_string())?;

        let mut pinned = Vec::new();
        let mut unpinned = Vec::new();
        let mut seen = Vec::<String>::new();
        for item in raw_entries {
            let entry = RecentProjectEntry::from_json_value(item)?;
            if seen.iter().any(|s| s == &entry.path_or_id) {
                continue;
            }
            seen.push(entry.path_or_id.clone());
            if entry.pinned {
                pinned.push(entry);
            } else {
                unpinned.push(entry);
            }
        }
        pinned.extend(unpinned);
        let mut store = Self { entries: pinned };
        store.evict_excess_unpinned();
        Ok(store)
    }

    /// Default native JSON path for recent projects under the user's config directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn default_storage_path() -> Option<PathBuf> {
        default_config_dir().map(|d| d.join("recent_projects.json"))
    }

    /// Load recent projects from `path`, returning an empty store if the file does not exist.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        match fs::read_to_string(p) {
            Ok(text) => Self::from_json_str(&text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!(
                "failed to read recent projects file {}: {e}",
                p.display()
            )),
        }
    }

    /// Atomically persist recent projects to `path`, creating parent directories if needed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create recent projects directory {}: {e}",
                    parent.display()
                )
            })?;
        }
        let json = self.to_json_string()?;
        write_atomic_bytes(p, json.as_bytes())
    }

    /// Load recent projects from the OS default config location.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_default() -> Result<Self, String> {
        match Self::default_storage_path() {
            Some(p) => Self::load_from_path(p),
            None => Ok(Self::default()),
        }
    }

    /// Save recent projects to the OS default config location.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_default(&self) -> Result<(), String> {
        let path = Self::default_storage_path().ok_or_else(|| {
            "unable to resolve OS config directory for recent projects".to_string()
        })?;
        self.save_to_path(path)
    }

    /// Load recent projects from browser `localStorage` (`wasm32`).
    #[cfg(target_arch = "wasm32")]
    pub fn load_from_local_storage() -> Result<Self, String> {
        match wasm_project_bridge::local_storage_get(RECENT_PROJECTS_STORAGE_KEY) {
            Some(text) => Self::from_json_str(&text),
            None => Ok(Self::default()),
        }
    }

    /// Save recent projects to browser `localStorage` with graceful quota degradation (`wasm32`).
    #[cfg(target_arch = "wasm32")]
    pub fn save_to_local_storage(&self) -> Result<StorageWriteStatus, String> {
        let json = self.to_json_string()?;
        Ok(wasm_project_bridge::local_storage_set(
            RECENT_PROJECTS_STORAGE_KEY,
            &json,
        ))
    }

    fn evict_excess_unpinned(&mut self) {
        while self.entries.len() > MAX_RECENT_PROJECTS {
            if let Some(idx) = self.entries.iter().rposition(|e| !e.pinned) {
                self.entries.remove(idx);
            } else {
                // Enforce the hard MAX_RECENT_PROJECTS cap even when all entries are pinned.
                self.entries.pop();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CrashRecoveryStore
// ---------------------------------------------------------------------------

/// Outcome of a persistence write that may debounce or degrade gracefully under browser quotas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageWriteStatus {
    /// Data was durably written.
    Saved,
    /// Skipped because the autosave debounce interval had not elapsed yet.
    SkippedDebounced,
    /// Browser or memory storage quota was exceeded; existing valid state was preserved.
    QuotaExceeded { warning: String },
    /// Storage backend is unavailable (e.g. private browsing restrictions).
    Unavailable { warning: String },
}

/// Metadata describing one rotating crash-recovery snapshot slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoverySnapshotMeta {
    /// Slot index in `0..MAX_RECOVERY_SNAPSHOTS`.
    pub slot: usize,
    /// Monotonically increasing snapshot sequence number (higher is newer).
    pub seq: u64,
    /// Filename or logical slot name (e.g. `recovery_0.ferric`).
    pub filename: String,
    /// Project title captured at autosave time.
    pub title: String,
    /// Original project path or ID if known.
    pub source_path: Option<String>,
    /// ISO-8601 UTC timestamp string when this snapshot was written.
    pub saved_utc: String,
    /// Payload size in bytes.
    pub byte_len: usize,
}

impl RecoverySnapshotMeta {
    fn to_json_value(&self) -> Value {
        json!({
            "slot": self.slot,
            "seq": self.seq,
            "filename": self.filename,
            "title": self.title,
            "source_path": self.source_path,
            "saved_utc": self.saved_utc,
            "byte_len": self.byte_len,
        })
    }

    fn from_json_value(v: &Value) -> Result<Self, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| "recovery snapshot metadata must be a JSON object".to_string())?;
        let slot = obj
            .get("slot")
            .and_then(Value::as_u64)
            .ok_or_else(|| "recovery snapshot missing integer 'slot'".to_string())?
            as usize;
        let seq = obj
            .get("seq")
            .and_then(Value::as_u64)
            .ok_or_else(|| "recovery snapshot missing integer 'seq'".to_string())?;
        let filename = require_non_empty_string(obj, "filename")?;
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("Untitled")
            .to_string();
        let source_path = obj
            .get("source_path")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let saved_utc = obj
            .get("saved_utc")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let byte_len = obj.get("byte_len").and_then(Value::as_u64).unwrap_or(0) as usize;
        Ok(Self {
            slot,
            seq,
            filename,
            title,
            source_path,
            saved_utc,
            byte_len,
        })
    }
}

/// Persisted metadata and clean-exit state for [`CrashRecoveryStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryStateMetadata {
    pub schema_version: u32,
    pub session_active: bool,
    pub active_since_utc: Option<String>,
    pub clean_exit_utc: Option<String>,
    pub next_seq: u64,
    pub last_autosave_ms: Option<u64>,
    pub debounce_secs: u64,
    pub snapshots: Vec<RecoverySnapshotMeta>,
}

impl Default for RecoveryStateMetadata {
    fn default() -> Self {
        Self {
            schema_version: RECOVERY_SCHEMA_VERSION,
            session_active: false,
            active_since_utc: None,
            clean_exit_utc: None,
            next_seq: 0,
            last_autosave_ms: None,
            debounce_secs: DEFAULT_AUTOSAVE_DEBOUNCE_SECS,
            snapshots: Vec::new(),
        }
    }
}

impl RecoveryStateMetadata {
    pub fn to_json_string(&self) -> Result<String, String> {
        let payload = json!({
            "schema_version": self.schema_version,
            "session_active": self.session_active,
            "active_since_utc": self.active_since_utc,
            "clean_exit_utc": self.clean_exit_utc,
            "next_seq": self.next_seq,
            "last_autosave_ms": self.last_autosave_ms,
            "debounce_secs": self.debounce_secs,
            "snapshots": self.snapshots.iter().map(RecoverySnapshotMeta::to_json_value).collect::<Vec<_>>(),
        });
        serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize recovery metadata JSON: {e}"))
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let val: Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse recovery metadata JSON: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| "recovery metadata root must be a JSON object".to_string())?;
        let mut snapshots = Vec::new();
        if let Some(arr) = obj.get("snapshots").and_then(Value::as_array) {
            for item in arr {
                snapshots.push(RecoverySnapshotMeta::from_json_value(item)?);
            }
        }
        snapshots.sort_by_key(|b| std::cmp::Reverse(b.seq));
        snapshots.truncate(MAX_RECOVERY_SNAPSHOTS);
        Ok(Self {
            schema_version: obj
                .get("schema_version")
                .and_then(Value::as_u64)
                .unwrap_or(RECOVERY_SCHEMA_VERSION as u64) as u32,
            session_active: obj
                .get("session_active")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            active_since_utc: obj
                .get("active_since_utc")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            clean_exit_utc: obj
                .get("clean_exit_utc")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            next_seq: obj.get("next_seq").and_then(Value::as_u64).unwrap_or(0),
            last_autosave_ms: obj.get("last_autosave_ms").and_then(Value::as_u64),
            debounce_secs: obj
                .get("debounce_secs")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_AUTOSAVE_DEBOUNCE_SECS),
            snapshots,
        })
    }
}

#[derive(Clone, Debug)]
enum RecoveryBackend {
    #[cfg(not(target_arch = "wasm32"))]
    NativeDir(PathBuf),
    #[cfg(target_arch = "wasm32")]
    BrowserLocalStorage,
    InMemory {
        sentinel: Option<String>,
        slots: [Option<Vec<u8>>; MAX_RECOVERY_SNAPSHOTS],
        quota_limit_bytes: Option<usize>,
    },
}

/// Return the current wall-clock timestamp formatted as RFC-3339 / ISO-8601 UTC
/// (`YYYY-MM-DDTHH:MM:SSZ` on native, `new Date().toISOString()` on `wasm32`).
pub fn current_utc_iso8601() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format_unix_secs_iso8601(secs)
    }
    #[cfg(target_arch = "wasm32")]
    {
        wasm_project_bridge::now_iso8601()
    }
}

/// Format Unix epoch seconds as `YYYY-MM-DDTHH:MM:SSZ` using Howard Hinnant's civil-from-days algorithm.
#[cfg(any(not(target_arch = "wasm32"), test))]
pub fn format_unix_secs_iso8601(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Mark persisted recovery metadata JSON as cleanly exited (used by browser `beforeunload`/`pagehide`
/// handlers and unit tests simulating web unload).
pub fn apply_clean_exit_to_meta_json(meta_json: &str, exited_utc: &str) -> Option<String> {
    let mut meta = RecoveryStateMetadata::from_json_str(meta_json).ok()?;
    meta.session_active = false;
    meta.clean_exit_utc = Some(if exited_utc.trim().is_empty() {
        current_utc_iso8601()
    } else {
        exited_utc.to_string()
    });
    meta.to_json_string().ok()
}

/// Register idempotent `beforeunload` / `pagehide` handlers on `wasm32` so normal page reloads
/// clear the unclean-exit sentinel instead of falsely prompting crash recovery.
pub fn register_browser_clean_exit_handlers() {
    #[cfg(target_arch = "wasm32")]
    {
        wasm_project_bridge::register_clean_exit_handlers(
            RECOVERY_SENTINEL_STORAGE_KEY,
            RECOVERY_META_STORAGE_KEY,
        );
    }
}

/// Return `true` if `s` is a valid non-empty RFC-3339 / ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS...Z`).
pub fn is_valid_iso8601_utc(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20 || !s.ends_with('Z') {
        return false;
    }
    let digits = |idxs: &[usize]| idxs.iter().all(|&i| b[i].is_ascii_digit());
    digits(&[0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18])
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
}

/// Manages debounced autosave metadata, up to [`MAX_RECOVERY_SNAPSHOTS`] (`3`) rotating
/// `.ferric` snapshots, and a clean-exit sentinel marker.
#[derive(Clone, Debug)]
pub struct CrashRecoveryStore {
    meta: RecoveryStateMetadata,
    backend: RecoveryBackend,
}

impl CrashRecoveryStore {
    /// Default native recovery directory under the user's config directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn default_recovery_dir() -> Option<PathBuf> {
        default_config_dir().map(|d| d.join("recovery"))
    }

    /// Open (or initialize) a recovery store backed by a native directory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_dir(dir: impl Into<PathBuf>) -> Result<Self, String> {
        let dir = dir.into();
        let meta_path = dir.join(RECOVERY_META_FILENAME);
        let meta = match fs::read_to_string(&meta_path) {
            Ok(text) => RecoveryStateMetadata::from_json_str(&text)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => RecoveryStateMetadata::default(),
            Err(e) => {
                return Err(format!(
                    "failed to read recovery metadata {}: {e}",
                    meta_path.display()
                ));
            }
        };
        Ok(Self {
            meta,
            backend: RecoveryBackend::NativeDir(dir),
        })
    }

    /// Open a recovery store backed by browser `localStorage` (`wasm32`).
    #[cfg(target_arch = "wasm32")]
    pub fn open_browser() -> Self {
        register_browser_clean_exit_handlers();
        let meta = wasm_project_bridge::local_storage_get(RECOVERY_META_STORAGE_KEY)
            .and_then(|s| RecoveryStateMetadata::from_json_str(&s).ok())
            .unwrap_or_default();
        Self {
            meta,
            backend: RecoveryBackend::BrowserLocalStorage,
        }
    }

    /// Create an in-memory recovery store (useful for unit tests and quota-limit simulation).
    pub fn new_in_memory(quota_limit_bytes: Option<usize>) -> Self {
        Self {
            meta: RecoveryStateMetadata::default(),
            backend: RecoveryBackend::InMemory {
                sentinel: None,
                slots: [None, None, None],
                quota_limit_bytes,
            },
        }
    }

    /// Current metadata snapshot.
    pub fn metadata(&self) -> &RecoveryStateMetadata {
        &self.meta
    }

    /// Configure the minimum interval between non-forced autosave snapshots.
    pub fn set_debounce_secs(&mut self, secs: u64) {
        self.meta.debounce_secs = secs;
    }

    /// Return `true` when enough time has elapsed since the previous autosave.
    pub fn should_autosave(&self, now_ms: u64) -> bool {
        match self.meta.last_autosave_ms {
            None => true,
            Some(prev) => {
                let min_delta = self.meta.debounce_secs.saturating_mul(1000);
                now_ms.saturating_sub(prev) >= min_delta
            }
        }
    }

    /// Record that a workbench session has started by writing the active sentinel marker.
    pub fn mark_session_active(&mut self, started_utc: &str) -> Result<StorageWriteStatus, String> {
        self.meta.session_active = true;
        self.meta.active_since_utc = Some(started_utc.to_string());
        let sentinel_status = self.write_sentinel(started_utc)?;
        if !matches!(sentinel_status, StorageWriteStatus::Saved) {
            return Ok(sentinel_status);
        }
        self.persist_meta()
    }

    /// Record a clean application exit and remove the active sentinel marker.
    pub fn mark_clean_exit(&mut self, exited_utc: &str) -> Result<StorageWriteStatus, String> {
        self.meta.session_active = false;
        self.meta.clean_exit_utc = Some(exited_utc.to_string());
        self.remove_sentinel()?;
        self.persist_meta()
    }

    /// Return `true` if the previous session did not record a clean exit.
    pub fn has_unclean_exit(&self) -> bool {
        self.sentinel_exists() || self.meta.session_active
    }

    /// List available rotating recovery snapshots, ordered newest-first.
    pub fn list_recovery_snapshots(&self) -> Vec<RecoverySnapshotMeta> {
        let mut out = self.meta.snapshots.clone();
        out.sort_by_key(|b| std::cmp::Reverse(b.seq));
        out
    }

    /// Write a `.ferric` recovery snapshot into the next rotating slot (`0..3`).
    ///
    /// When `force == false` and the debounce window has not elapsed, returns
    /// `Ok(StorageWriteStatus::SkippedDebounced)`. Under browser/memory quota exhaustion,
    /// preserves existing valid metadata and returns `Ok(StorageWriteStatus::QuotaExceeded { .. })`.
    pub fn save_recovery_snapshot(
        &mut self,
        title: &str,
        source_path: Option<&str>,
        saved_utc: &str,
        now_ms: u64,
        force: bool,
        bytes: &[u8],
    ) -> Result<StorageWriteStatus, String> {
        if !force && !self.should_autosave(now_ms) {
            return Ok(StorageWriteStatus::SkippedDebounced);
        }

        let seq = self.meta.next_seq;
        let slot = (seq as usize) % MAX_RECOVERY_SNAPSHOTS;
        let filename = format!("recovery_{slot}.{PROJECT_EXTENSION}");

        let write_status = self.write_slot_bytes(slot, bytes)?;
        if !matches!(write_status, StorageWriteStatus::Saved) {
            return Ok(write_status);
        }

        let prev_meta = self.meta.clone();
        let effective_utc = if saved_utc.trim().is_empty() {
            current_utc_iso8601()
        } else {
            saved_utc.to_string()
        };
        self.meta.next_seq = seq.saturating_add(1);
        self.meta.last_autosave_ms = Some(now_ms);
        self.meta.snapshots.retain(|s| s.slot != slot);
        self.meta.snapshots.push(RecoverySnapshotMeta {
            slot,
            seq,
            filename,
            title: title.to_string(),
            source_path: source_path.map(ToOwned::to_owned),
            saved_utc: effective_utc,
            byte_len: bytes.len(),
        });
        self.meta
            .snapshots
            .sort_by_key(|b| std::cmp::Reverse(b.seq));
        self.meta.snapshots.truncate(MAX_RECOVERY_SNAPSHOTS);

        match self.persist_meta() {
            Ok(StorageWriteStatus::Saved) => Ok(StorageWriteStatus::Saved),
            Ok(other) => {
                // Roll back metadata so the caller sees a consistent warning state.
                self.meta = prev_meta;
                Ok(other)
            }
            Err(e) => {
                self.meta = prev_meta;
                Err(e)
            }
        }
    }

    /// Read the stored `.ferric` bytes for a specific recovery slot, if present.
    pub fn load_recovery_snapshot(&self, slot: usize) -> Result<Option<Vec<u8>>, String> {
        if slot >= MAX_RECOVERY_SNAPSHOTS {
            return Err(format!(
                "recovery slot index {slot} out of range (max {})",
                MAX_RECOVERY_SNAPSHOTS - 1
            ));
        }
        match &self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                let p = dir.join(format!("recovery_{slot}.{PROJECT_EXTENSION}"));
                match fs::read(&p) {
                    Ok(bytes) => Ok(Some(bytes)),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(format!(
                        "failed to read recovery snapshot {}: {e}",
                        p.display()
                    )),
                }
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                let key = format!("{RECOVERY_SLOT_STORAGE_PREFIX}{slot}");
                match wasm_project_bridge::local_storage_get(&key) {
                    Some(b64) => decode_base64_standard(&b64).map(Some),
                    None => Ok(None),
                }
            }
            RecoveryBackend::InMemory { slots, .. } => Ok(slots[slot].clone()),
        }
    }

    /// Remove all recovery snapshots, the unclean-exit sentinel marker, and persisted metadata.
    pub fn clear_recovery(&mut self) -> Result<(), String> {
        self.remove_sentinel()?;
        for slot in 0..MAX_RECOVERY_SNAPSHOTS {
            self.remove_slot(slot)?;
        }
        let debounce_secs = self.meta.debounce_secs;
        self.meta = RecoveryStateMetadata {
            debounce_secs,
            ..RecoveryStateMetadata::default()
        };
        self.remove_meta()
    }

    fn sentinel_exists(&self) -> bool {
        match &self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => dir.join(RECOVERY_SENTINEL_FILENAME).exists(),
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                wasm_project_bridge::local_storage_get(RECOVERY_SENTINEL_STORAGE_KEY).is_some()
            }
            RecoveryBackend::InMemory { sentinel, .. } => sentinel.is_some(),
        }
    }

    fn write_sentinel(&mut self, value: &str) -> Result<StorageWriteStatus, String> {
        match &mut self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                fs::create_dir_all(&*dir)
                    .map_err(|e| format!("failed to create recovery dir {}: {e}", dir.display()))?;
                write_atomic_bytes(dir.join(RECOVERY_SENTINEL_FILENAME), value.as_bytes())?;
                Ok(StorageWriteStatus::Saved)
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => Ok(wasm_project_bridge::local_storage_set(
                RECOVERY_SENTINEL_STORAGE_KEY,
                value,
            )),
            RecoveryBackend::InMemory {
                sentinel,
                quota_limit_bytes,
                ..
            } => {
                if let Some(limit) = *quota_limit_bytes {
                    if value.len() > limit {
                        return Ok(quota_warning(value.len(), limit));
                    }
                }
                *sentinel = Some(value.to_string());
                Ok(StorageWriteStatus::Saved)
            }
        }
    }

    fn remove_sentinel(&mut self) -> Result<(), String> {
        match &mut self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                remove_file_if_exists(&dir.join(RECOVERY_SENTINEL_FILENAME))
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                wasm_project_bridge::local_storage_remove(RECOVERY_SENTINEL_STORAGE_KEY);
                Ok(())
            }
            RecoveryBackend::InMemory { sentinel, .. } => {
                *sentinel = None;
                Ok(())
            }
        }
    }

    fn write_slot_bytes(
        &mut self,
        slot: usize,
        bytes: &[u8],
    ) -> Result<StorageWriteStatus, String> {
        match &mut self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                fs::create_dir_all(&*dir)
                    .map_err(|e| format!("failed to create recovery dir {}: {e}", dir.display()))?;
                let p = dir.join(format!("recovery_{slot}.{PROJECT_EXTENSION}"));
                write_atomic_bytes(p, bytes)?;
                Ok(StorageWriteStatus::Saved)
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                let encoded = encode_base64_standard(bytes);
                let key = format!("{RECOVERY_SLOT_STORAGE_PREFIX}{slot}");
                Ok(wasm_project_bridge::local_storage_set(&key, &encoded))
            }
            RecoveryBackend::InMemory {
                slots,
                quota_limit_bytes,
                ..
            } => {
                if let Some(limit) = *quota_limit_bytes {
                    let other_used: usize = slots
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| *idx != slot)
                        .filter_map(|(_, b)| b.as_ref().map(Vec::len))
                        .sum();
                    if other_used.saturating_add(bytes.len()) > limit {
                        return Ok(quota_warning(other_used.saturating_add(bytes.len()), limit));
                    }
                }
                slots[slot] = Some(bytes.to_vec());
                Ok(StorageWriteStatus::Saved)
            }
        }
    }

    fn remove_slot(&mut self, slot: usize) -> Result<(), String> {
        match &mut self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                let p = dir.join(format!("recovery_{slot}.{PROJECT_EXTENSION}"));
                remove_file_if_exists(&p)
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                let key = format!("{RECOVERY_SLOT_STORAGE_PREFIX}{slot}");
                wasm_project_bridge::local_storage_remove(&key);
                Ok(())
            }
            RecoveryBackend::InMemory { slots, .. } => {
                slots[slot] = None;
                Ok(())
            }
        }
    }

    fn persist_meta(&self) -> Result<StorageWriteStatus, String> {
        let json = self.meta.to_json_string()?;
        match &self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                fs::create_dir_all(dir)
                    .map_err(|e| format!("failed to create recovery dir {}: {e}", dir.display()))?;
                write_atomic_bytes(dir.join(RECOVERY_META_FILENAME), json.as_bytes())?;
                Ok(StorageWriteStatus::Saved)
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => Ok(wasm_project_bridge::local_storage_set(
                RECOVERY_META_STORAGE_KEY,
                &json,
            )),
            RecoveryBackend::InMemory { .. } => Ok(StorageWriteStatus::Saved),
        }
    }

    fn remove_meta(&self) -> Result<(), String> {
        match &self.backend {
            #[cfg(not(target_arch = "wasm32"))]
            RecoveryBackend::NativeDir(dir) => {
                remove_file_if_exists(&dir.join(RECOVERY_META_FILENAME))
            }
            #[cfg(target_arch = "wasm32")]
            RecoveryBackend::BrowserLocalStorage => {
                wasm_project_bridge::local_storage_remove(RECOVERY_META_STORAGE_KEY);
                Ok(())
            }
            RecoveryBackend::InMemory { .. } => Ok(()),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn remove_file_if_exists(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to remove {}: {e}", path.display())),
    }
}

fn quota_warning(needed: usize, limit: usize) -> StorageWriteStatus {
    StorageWriteStatus::QuotaExceeded {
        warning: format!(
            "Recovery storage quota exceeded ({needed} B > {limit} B); autosave skipped. Download a .ferric file to keep your changes."
        ),
    }
}

// ---------------------------------------------------------------------------
// URL hash fragment (#p=v1:...) and query parameter (?from=...) helpers
// ---------------------------------------------------------------------------

/// Formatted `#p=v1:...` location hash fragment plus optional soft-size warning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormattedHashFragment {
    /// Complete hash string beginning with `#p=v1:`.
    pub fragment: String,
    /// Encoded payload length in bytes (excluding `#p=v1:`).
    pub payload_bytes: usize,
    /// Non-fatal warning when the fragment exceeds [`URL_FRAGMENT_WARN_BYTES`] (8 KiB).
    pub warning: Option<String>,
}

/// Format an already-compressed base64url payload as `#p=v1:<payload>`.
///
/// Enforces the 8 KiB warning threshold and 64 KiB hard cap.
pub fn format_project_hash_fragment(
    encoded_payload: &str,
) -> Result<FormattedHashFragment, String> {
    let payload = encoded_payload.trim();
    if payload.is_empty() {
        return Err("cannot format empty #p=v1: project payload".to_string());
    }
    if !payload
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
    {
        return Err(
            "project hash payload contains invalid characters (expected base64url)".to_string(),
        );
    }
    let fragment = format!("{URL_FRAGMENT_PREFIX}{payload}");
    if fragment.len() > URL_FRAGMENT_MAX_BYTES {
        return Err(format!(
            "project hash fragment ({} B) exceeds {} B maximum; download a .ferric file instead",
            fragment.len(),
            URL_FRAGMENT_MAX_BYTES
        ));
    }
    let warning = if fragment.len() > URL_FRAGMENT_WARN_BYTES {
        Some(format!(
            "Share link is {} B (over {} B soft limit); some browsers or messaging apps may truncate it.",
            fragment.len(),
            URL_FRAGMENT_WARN_BYTES
        ))
    } else {
        None
    };
    Ok(FormattedHashFragment {
        fragment,
        payload_bytes: payload.len(),
        warning,
    })
}

/// Parse a URL location hash fragment and extract the base64url payload when it uses `#p=v1:`.
///
/// Returns `Ok(None)` when the hash is empty or belongs to an unrelated fragment.
pub fn parse_project_hash_fragment(hash: &str) -> Result<Option<String>, String> {
    let trimmed = hash.trim();
    if trimmed.is_empty() || trimmed == "#" {
        return Ok(None);
    }
    let without_hash = trimmed.strip_prefix('#').unwrap_or(trimmed);
    let Some(payload) = without_hash.strip_prefix("p=v1:") else {
        return Ok(None);
    };
    if payload.is_empty() {
        return Err("empty #p=v1: project payload".to_string());
    }
    if without_hash.len() + 1 > URL_FRAGMENT_MAX_BYTES {
        return Err(format!(
            "project hash fragment ({} B) exceeds {} B maximum",
            without_hash.len() + 1,
            URL_FRAGMENT_MAX_BYTES
        ));
    }
    if !payload
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
    {
        return Err(
            "project hash payload contains invalid characters (expected base64url)".to_string(),
        );
    }
    Ok(Some(payload.to_string()))
}

/// Parse and percent-decode the `?from=...` query parameter from a URL search string.
///
/// Returns `Ok(None)` when no `from` parameter is present.
pub fn parse_from_query_param(search: &str) -> Result<Option<String>, String> {
    let stripped = search.trim().strip_prefix('?').unwrap_or(search.trim());
    if stripped.is_empty() {
        return Ok(None);
    }
    for pair in stripped.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, raw_val) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        if key == "from" {
            let decoded = percent_decode_query_value(raw_val)?;
            if decoded.trim().is_empty() {
                return Err("empty ?from= query parameter".to_string());
            }
            return Ok(Some(decoded));
        }
    }
    Ok(None)
}

/// Parse `?from=...` and validate that its target is an allowed remote HTTPS URL.
pub fn parse_and_validate_from_query_param(
    search: &str,
) -> Result<Option<String>, RemoteFetchError> {
    let Some(raw_url) = parse_from_query_param(search).map_err(RemoteFetchError::InvalidUrl)?
    else {
        return Ok(None);
    };
    validate_remote_project_url(&raw_url).map(Some)
}

fn percent_decode_query_value(raw: &str) -> Result<String, String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(format!("truncated percent-escape in ?from= value: '{raw}'"));
                }
                let hi = hex_nibble(bytes[i + 1])
                    .ok_or_else(|| format!("invalid percent-escape in ?from= value: '{raw}'"))?;
                let lo = hex_nibble(bytes[i + 2])
                    .ok_or_else(|| format!("invalid percent-escape in ?from= value: '{raw}'"))?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|e| format!("?from= value is not valid UTF-8: {e}"))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + b - b'a'),
        b'A'..=b'F' => Some(10 + b - b'A'),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Explicit-confirm remote HTTPS fetch guard & async helper
// ---------------------------------------------------------------------------

/// Typed error surface for remote `?from=https://...` validation and fetching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteFetchError {
    /// Caller attempted a fetch without explicit user confirmation.
    ConfirmationRequired,
    /// Confirmation token was approved for a different URL than the requested fetch target.
    ConfirmationUrlMismatch,
    /// Scheme is not `https://` (rejects `http://`, `file://`, `data:`, `javascript:`, etc.).
    DisallowedScheme(String),
    /// Embedded credentials (`user:pass@host`) are forbidden in remote URLs.
    CredentialsNotAllowed,
    /// Host is loopback, private, link-local, or local mDNS/localhost.
    DisallowedHost(String),
    /// URL could not be parsed cleanly.
    InvalidUrl(String),
    /// Server response exceeded [`MAX_REMOTE_FETCH_BYTES`] (25 MiB).
    ResponseTooLarge {
        limit_bytes: usize,
        actual_bytes: Option<usize>,
    },
    /// Server returned a non-2xx HTTP status code.
    HttpStatus { status: u16, status_text: String },
    /// Browser CORS rejection, TLS failure, or network transport error.
    CorsOrNetwork(String),
    /// Platform has no browser `fetch` runtime (native desktop uses its own download path).
    UnsupportedPlatform,
}

impl fmt::Display for RemoteFetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfirmationRequired => {
                write!(
                    f,
                    "Explicit user confirmation is required before fetching a remote HTTPS project."
                )
            }
            Self::ConfirmationUrlMismatch => {
                write!(
                    f,
                    "Remote fetch confirmation token does not match the requested URL."
                )
            }
            Self::DisallowedScheme(scheme) => {
                write!(
                    f,
                    "Only https:// URLs are permitted for remote projects (rejected scheme '{scheme}')."
                )
            }
            Self::CredentialsNotAllowed => {
                write!(f, "Embedded credentials are not permitted in remote URLs.")
            }
            Self::DisallowedHost(host) => {
                write!(
                    f,
                    "Host '{host}' is blocked (localhost, loopback, private, and link-local addresses are disallowed)."
                )
            }
            Self::InvalidUrl(msg) => write!(f, "Invalid remote URL: {msg}"),
            Self::ResponseTooLarge {
                limit_bytes,
                actual_bytes: Some(actual),
            } => write!(
                f,
                "Remote project response ({actual} B) exceeds {limit_bytes} B (25 MiB) safety limit."
            ),
            Self::ResponseTooLarge {
                limit_bytes,
                actual_bytes: None,
            } => write!(
                f,
                "Remote project response exceeded {limit_bytes} B (25 MiB) safety limit."
            ),
            Self::HttpStatus {
                status,
                status_text,
            } => {
                if status_text.is_empty() {
                    write!(f, "Remote server returned HTTP {status}.")
                } else {
                    write!(f, "Remote server returned HTTP {status} ({status_text}).")
                }
            }
            Self::CorsOrNetwork(msg) => write!(
                f,
                "Remote fetch failed (CORS policy or network error; host must send Access-Control-Allow-Origin): {msg}"
            ),
            Self::UnsupportedPlatform => {
                write!(
                    f,
                    "Browser async HTTPS fetch is only available on wasm32 targets."
                )
            }
        }
    }
}

/// Capability token proving the user explicitly confirmed fetching a validated HTTPS URL.
///
/// Unconfirmed fetches are impossible through the fetch contract because callers must supply
/// a token minted by [`UserFetchConfirmation::confirm`] with `user_confirmed == true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserFetchConfirmation {
    approved_url: String,
}

impl UserFetchConfirmation {
    /// Mint a confirmation token for `url` only when `user_confirmed` is `true` and the URL
    /// passes HTTPS + host safety checks.
    pub fn confirm(url: &str, user_confirmed: bool) -> Result<Self, RemoteFetchError> {
        if !user_confirmed {
            return Err(RemoteFetchError::ConfirmationRequired);
        }
        let approved_url = validate_remote_project_url(url)?;
        Ok(Self { approved_url })
    }

    /// Return the validated HTTPS URL authorized by this token.
    pub fn approved_url(&self) -> &str {
        &self.approved_url
    }
}

/// Validate a remote project URL against HTTPS-only and SSRF/local-address restrictions.
pub fn validate_remote_project_url(raw_url: &str) -> Result<String, RemoteFetchError> {
    let url = raw_url.trim();
    if url.is_empty() {
        return Err(RemoteFetchError::InvalidUrl("URL is empty".to_string()));
    }
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(RemoteFetchError::InvalidUrl(
            "URL must not contain whitespace or control characters".to_string(),
        ));
    }
    let Some((scheme, after_scheme)) = url.split_once("://") else {
        let scheme = url
            .split_once(':')
            .map(|(s, _)| s.to_ascii_lowercase())
            .unwrap_or_else(|| "missing".to_string());
        return Err(RemoteFetchError::DisallowedScheme(scheme));
    };
    let lower_scheme = scheme.to_ascii_lowercase();
    if lower_scheme != "https" {
        return Err(RemoteFetchError::DisallowedScheme(lower_scheme));
    }

    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    if authority.is_empty() {
        return Err(RemoteFetchError::InvalidUrl(
            "URL host is empty".to_string(),
        ));
    }
    if authority.contains('@') {
        return Err(RemoteFetchError::CredentialsNotAllowed);
    }

    let host = extract_authority_host(authority)?;
    if host.is_empty() {
        return Err(RemoteFetchError::InvalidUrl(
            "URL host is empty".to_string(),
        ));
    }
    if is_disallowed_host(host) {
        return Err(RemoteFetchError::DisallowedHost(host.to_string()));
    }

    Ok(url.to_string())
}

/// Verify that `url` is both valid and authorized by `confirmation`.
pub fn verify_fetch_request(
    url: &str,
    confirmation: Option<&UserFetchConfirmation>,
) -> Result<String, RemoteFetchError> {
    let Some(token) = confirmation else {
        return Err(RemoteFetchError::ConfirmationRequired);
    };
    let validated = validate_remote_project_url(url)?;
    if validated != token.approved_url() {
        return Err(RemoteFetchError::ConfirmationUrlMismatch);
    }
    Ok(validated)
}

/// Explicit-confirm async HTTPS fetch helper capped at [`MAX_REMOTE_FETCH_BYTES`] (25 MiB).
///
/// Refuses unconfirmed requests, non-HTTPS URLs, local/private hosts, HTTPS downgrade redirects,
/// and responses exceeding 25 MiB.
#[cfg(target_arch = "wasm32")]
pub async fn fetch_remote_project_bytes(
    url: &str,
    confirmation: Option<&UserFetchConfirmation>,
) -> Result<Vec<u8>, RemoteFetchError> {
    let validated = verify_fetch_request(url, confirmation)?;
    let status =
        wasm_project_bridge::js_fetch_https_bytes(&validated, MAX_REMOTE_FETCH_BYTES as u32)
            .await
            .map_err(|e| RemoteFetchError::CorsOrNetwork(format!("{e:?}")))?;
    let code = status
        .as_string()
        .unwrap_or_else(|| "err:network:unexpected JS fetch return".to_string());
    if code == "ok" {
        Ok(wasm_project_bridge::js_take_fetched_bytes())
    } else {
        Err(parse_js_fetch_error(&code))
    }
}

/// Non-wasm stub that still enforces confirmation and URL validation before returning
/// [`RemoteFetchError::UnsupportedPlatform`].
#[cfg(not(target_arch = "wasm32"))]
pub async fn fetch_remote_project_bytes(
    url: &str,
    confirmation: Option<&UserFetchConfirmation>,
) -> Result<Vec<u8>, RemoteFetchError> {
    let _ = verify_fetch_request(url, confirmation)?;
    Err(RemoteFetchError::UnsupportedPlatform)
}

#[cfg(any(target_arch = "wasm32", test))]
fn parse_js_fetch_error(tag: &str) -> RemoteFetchError {
    if let Some(rest) = tag.strip_prefix("err:http:") {
        let (code_s, text) = rest.split_once(':').unwrap_or((rest, ""));
        let status = code_s.parse::<u16>().unwrap_or(0);
        return RemoteFetchError::HttpStatus {
            status,
            status_text: text.to_string(),
        };
    }
    if let Some(rest) = tag.strip_prefix("err:size:") {
        let actual_bytes = rest.parse::<usize>().ok();
        return RemoteFetchError::ResponseTooLarge {
            limit_bytes: MAX_REMOTE_FETCH_BYTES,
            actual_bytes,
        };
    }
    if let Some(rest) = tag.strip_prefix("err:scheme:") {
        return RemoteFetchError::DisallowedScheme(rest.to_string());
    }
    if let Some(rest) = tag.strip_prefix("err:host:") {
        return RemoteFetchError::DisallowedHost(rest.to_string());
    }
    if let Some(rest) = tag.strip_prefix("err:redirect:") {
        let detail = if rest.trim().is_empty() {
            "redirect blocked before following".to_string()
        } else {
            format!("redirect blocked before following ({rest})")
        };
        return RemoteFetchError::CorsOrNetwork(detail);
    }
    let msg = tag.strip_prefix("err:network:").unwrap_or(tag);
    RemoteFetchError::CorsOrNetwork(msg.to_string())
}

fn extract_authority_host(authority: &str) -> Result<&str, RemoteFetchError> {
    if let Some(after_bracket) = authority.strip_prefix('[') {
        let close = after_bracket
            .find(']')
            .ok_or_else(|| RemoteFetchError::InvalidUrl("unclosed IPv6 host bracket".into()))?;
        let host = &after_bracket[..close];
        let rest = &after_bracket[close + 1..];
        if !rest.is_empty() && !rest.starts_with(':') {
            return Err(RemoteFetchError::InvalidUrl(
                "unexpected characters after IPv6 host".into(),
            ));
        }
        return Ok(host);
    }
    match authority.rsplit_once(':') {
        Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => Ok(h),
        Some(_) => Err(RemoteFetchError::InvalidUrl(
            "invalid port in authority".into(),
        )),
        None => Ok(authority),
    }
}

fn is_disallowed_host(host: &str) -> bool {
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    if lower.is_empty()
        || lower.contains('%')
        || lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower == "internal"
        || lower.ends_with(".internal")
        || lower == "metadata.google.internal"
    {
        return true;
    }
    if lower.starts_with("::ffff:") || lower.contains("::ffff:") {
        return true;
    }
    if is_ambiguous_numeric_ipv4(&lower) {
        return true;
    }
    if let Ok(ip) = lower.parse::<IpAddr>() {
        return is_disallowed_ip(ip);
    }
    false
}

/// Reject WHATWG 1-to-4-part numeric IPv4 shorthands (`0x`, `127.0x.0x.1`, `10.0x.0x.1`,
/// `192.168.0x.1`, `0x7f000001`, `2130706433`, `0177.0.0.1`, all-digit labels).
fn is_ambiguous_numeric_ipv4(host_lower: &str) -> bool {
    let parts: Vec<&str> = host_lower.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    let all_numeric = parts.iter().all(|part| {
        if part.is_empty() {
            return false;
        }
        if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            return hex.bytes().all(|b| b.is_ascii_hexdigit());
        }
        if part.len() > 1 && part.starts_with('0') && part.bytes().all(|b| matches!(b, b'0'..=b'7'))
        {
            return true;
        }
        part.bytes().all(|b| b.is_ascii_digit())
    });
    if all_numeric {
        return true;
    }
    // Also reject any single label shaped like `^0[xX][0-9a-fA-F]*$` or all-digit label anywhere
    // that could trigger legacy resolver ambiguities in the final position.
    if let Some(last) = parts.last() {
        if last.starts_with("0x") || last.starts_with("0X") {
            let hex = &last[2..];
            if hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return true;
            }
        }
    }
    false
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_disallowed_ipv4(v4),
        IpAddr::V6(v6) => is_disallowed_ipv6(v6),
    }
}

fn is_disallowed_ipv4(v4: Ipv4Addr) -> bool {
    let [a, b, c, _] = v4.octets();
    let is_cgnat = a == 100 && (64..=127).contains(&b);
    let is_this_net = a == 0;
    let is_doc = (a == 192 && b == 0 && c == 2)
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113);
    let is_benchmark = a == 198 && (b == 18 || b == 19);
    let is_reserved = a >= 240;
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || is_cgnat
        || is_this_net
        || is_doc
        || is_benchmark
        || is_reserved
}

fn is_disallowed_ipv6(v6: Ipv6Addr) -> bool {
    if v6.to_ipv4_mapped().is_some() {
        return true;
    }
    let segs = v6.segments();
    let is_ipv4_translated = segs[0..6] == [0, 0, 0, 0, 0xffff, 0];
    let is_ipv4_compat = segs[0..6] == [0, 0, 0, 0, 0, 0];
    let is_nat64_well_known = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0, 0, 0, 0];
    let is_nat64_local_use = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2] == 0x0001;
    let is_discard = segs[0] == 0x0100 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0;
    let is_doc = segs[0] == 0x2001 && segs[1] == 0x0db8;
    let is_6to4 = segs[0] == 0x2002;
    let is_ula = (segs[0] & 0xfe00) == 0xfc00;
    let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
    let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || is_ipv4_translated
        || is_ipv4_compat
        || is_nat64_well_known
        || is_nat64_local_use
        || is_discard
        || is_doc
        || is_6to4
        || is_ula
        || is_link_local
        || is_site_local
}

// ---------------------------------------------------------------------------
// Browser DOM/Storage/Download/Hash/Fetch bridges (wasm32 only)
// ---------------------------------------------------------------------------

/// Trigger a browser Blob download of `.ferric` / `.ferric-template` bytes with sanitized filename.
#[cfg(target_arch = "wasm32")]
pub fn trigger_browser_project_download(
    filename: &str,
    bytes: &[u8],
    is_template: bool,
) -> Result<(), String> {
    let safe_name = sanitize_download_filename(filename, is_template);
    let mime = if is_template {
        TEMPLATE_MIME_TYPE
    } else {
        PROJECT_MIME_TYPE
    };
    wasm_project_bridge::js_download_blob(&safe_name, mime, bytes)
        .map_err(|e| format!("failed to trigger browser download: {e:?}"))
}

/// Read `#p=v1:...` payload from `window.location.hash` on `wasm32`.
pub fn read_browser_hash_fragment() -> Result<Option<String>, String> {
    #[cfg(target_arch = "wasm32")]
    {
        let hash = wasm_project_bridge::js_get_location_hash();
        parse_project_hash_fragment(&hash)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(None)
    }
}

/// Validate and write `#p=v1:<encoded_payload>` into `window.location.hash` via `replaceState`.
pub fn write_browser_hash_fragment(encoded_payload: &str) -> Result<FormattedHashFragment, String> {
    let formatted = format_project_hash_fragment(encoded_payload)?;
    #[cfg(target_arch = "wasm32")]
    wasm_project_bridge::js_set_location_hash(&formatted.fragment)
        .map_err(|e| format!("failed to update browser location hash: {e:?}"))?;
    Ok(formatted)
}

/// Clear the browser location hash fragment without pushing a new history entry.
pub fn clear_browser_hash_fragment() -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    wasm_project_bridge::js_set_location_hash("")
        .map_err(|e| format!("failed to clear browser location hash: {e:?}"))?;
    Ok(())
}

/// Read and decode `?from=...` from `window.location.search` on `wasm32`.
pub fn read_browser_from_query_param() -> Result<Option<String>, String> {
    #[cfg(target_arch = "wasm32")]
    {
        let search = wasm_project_bridge::js_get_location_search();
        parse_from_query_param(&search)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(None)
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_project_bridge {
    use super::StorageWriteStatus;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(inline_js = r#"
let LAST_FETCH_BYTES = new Uint8Array(0);

export function js_local_storage_get(key) {
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    return window.localStorage.getItem(key);
  } catch (_) {
    return null;
  }
}

export function js_local_storage_set(key, value) {
  try {
    if (typeof window === "undefined" || !window.localStorage) {
      return "unavailable:localStorage is not available in this browser context";
    }
    window.localStorage.setItem(key, value);
    return "ok";
  } catch (err) {
    const name = err && err.name ? String(err.name) : "";
    const msg = err && err.message ? String(err.message) : String(err);
    if (name === "QuotaExceededError" || name === "NS_ERROR_DOM_QUOTA_REACHED" || /quota/i.test(msg)) {
      return `quota:${msg}`;
    }
    return `unavailable:${msg}`;
  }
}

export function js_local_storage_remove(key) {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.removeItem(key);
  } catch (_) {}
}

export function js_download_blob(filename, mime, bytes) {
  if (typeof document === "undefined" || typeof Blob === "undefined" || typeof URL === "undefined") {
    throw new Error("Browser Blob/URL download APIs are unavailable");
  }
  const blob = new Blob([bytes], { type: mime });
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => {
    try {
      URL.revokeObjectURL(objectUrl);
    } catch (_) {}
  }, 1000);
}

export function js_get_location_hash() {
  if (typeof window === "undefined" || !window.location) return "";
  return window.location.hash || "";
}

export function js_get_location_search() {
  if (typeof window === "undefined" || !window.location) return "";
  return window.location.search || "";
}

export function js_set_location_hash(fragment) {
  if (typeof window === "undefined" || !window.location) {
    throw new Error("Browser location API is unavailable");
  }
  const base = window.location.pathname + window.location.search;
  if (window.history && typeof window.history.replaceState === "function") {
    window.history.replaceState(null, "", fragment ? `${base}${fragment}` : base);
  } else {
    window.location.hash = fragment;
  }
}

export function js_take_fetched_bytes() {
  const out = LAST_FETCH_BYTES;
  LAST_FETCH_BYTES = new Uint8Array(0);
  return out;
}

export function js_now_iso8601() {
  try {
    return new Date().toISOString();
  } catch (_) {
    return "";
  }
}

export function js_register_clean_exit_handlers(sentinelKey, metaKey) {
  try {
    if (typeof window === "undefined") return;
    if (window.__ferric_clean_exit_registered) return;
    window.__ferric_clean_exit_registered = true;
    const markClean = () => {
      try {
        if (window.sessionStorage) {
          window.sessionStorage.setItem("ferric.tab_clean_exit.v1", "1");
        }
      } catch (_) {}
      try {
        if (!window.localStorage) return;
        window.localStorage.removeItem(sentinelKey);
        const raw = window.localStorage.getItem(metaKey);
        if (raw) {
          const meta = JSON.parse(raw);
          if (meta && typeof meta === "object") {
            meta.session_active = false;
            meta.clean_exit_utc = new Date().toISOString();
            window.localStorage.setItem(metaKey, JSON.stringify(meta));
          }
        }
      } catch (_) {}
    };
    window.addEventListener("beforeunload", markClean);
    window.addEventListener("pagehide", markClean);
  } catch (_) {}
}

function isDisallowedIpv4Octets(a, b, c) {
  if (a === 0 || a === 10 || a === 127 || a >= 224) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 192 && b === 0 && c === 2) return true;
  if (a === 198 && (b === 18 || b === 19)) return true;
  if (a === 198 && b === 51 && c === 100) return true;
  if (a === 203 && b === 0 && c === 113) return true;
  return false;
}

function parseIpv6SegmentsJs(rawV6) {
  let s = String(rawV6 || "").toLowerCase();
  const halves = s.split("::");
  if (halves.length > 2) return null;
  const parsePart = (part) => {
    if (!part) return [];
    const tokens = part.split(":");
    const out = [];
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok.includes(".")) {
        if (i !== tokens.length - 1) return null;
        const octs = tok.split(".");
        if (octs.length !== 4 || !octs.every((o) => /^(0|[1-9][0-9]*)$/.test(o))) return null;
        const nums = octs.map((o) => Number(o));
        if (!nums.every((n) => n >= 0 && n <= 255)) return null;
        out.push((nums[0] << 8) | nums[1]);
        out.push((nums[2] << 8) | nums[3]);
      } else {
        if (!/^[0-9a-f]{1,4}$/.test(tok)) return null;
        out.push(parseInt(tok, 16));
      }
    }
    return out;
  };
  if (halves.length === 1) {
    const segs = parsePart(halves[0]);
    return segs && segs.length === 8 ? segs : null;
  }
  const left = parsePart(halves[0]);
  const right = parsePart(halves[1]);
  if (!left || !right || left.length + right.length >= 8) return null;
  const zeros = new Array(8 - left.length - right.length).fill(0);
  return left.concat(zeros, right);
}

function isDisallowedIpv6Js(v6) {
  const segs = parseIpv6SegmentsJs(v6);
  if (!segs) return true;
  const allZero = segs.every((x) => x === 0);
  const isLoopback = segs.slice(0, 7).every((x) => x === 0) && segs[7] === 1;
  const isIpv4Mapped = segs.slice(0, 5).every((x) => x === 0) && segs[5] === 0xffff;
  const isIpv4Translated = segs.slice(0, 4).every((x) => x === 0) && segs[4] === 0xffff && segs[5] === 0;
  const isIpv4Compat = segs.slice(0, 6).every((x) => x === 0);
  const isNat64WellKnown = segs[0] === 0x0064 && segs[1] === 0xff9b && segs[2] === 0 && segs[3] === 0 && segs[4] === 0 && segs[5] === 0;
  const isNat64LocalUse = segs[0] === 0x0064 && segs[1] === 0xff9b && segs[2] === 0x0001;
  const isDiscard = segs[0] === 0x0100 && segs[1] === 0 && segs[2] === 0 && segs[3] === 0;
  const isDoc = segs[0] === 0x2001 && segs[1] === 0x0db8;
  const is6to4 = segs[0] === 0x2002;
  const isUla = (segs[0] & 0xfe00) === 0xfc00;
  const isLinkLocal = (segs[0] & 0xffc0) === 0xfe80;
  const isSiteLocal = (segs[0] & 0xffc0) === 0xfec0;
  const isMulticast = (segs[0] & 0xff00) === 0xff00;
  return (
    allZero ||
    isLoopback ||
    isIpv4Mapped ||
    isIpv4Translated ||
    isIpv4Compat ||
    isNat64WellKnown ||
    isNat64LocalUse ||
    isDiscard ||
    isDoc ||
    is6to4 ||
    isUla ||
    isLinkLocal ||
    isSiteLocal ||
    isMulticast
  );
}

function validateSafeRemoteUrlJs(rawUrl) {
  let u;
  try {
    u = new URL(String(rawUrl));
  } catch (_) {
    return "err:network:invalid URL";
  }
  if (u.protocol !== "https:") {
    return "err:scheme:redirect-downgrade";
  }
  if (u.username || u.password) {
    return "err:network:credentials not allowed in remote URL";
  }
  const rawHost = String(u.hostname || "").toLowerCase().replace(/\.+$/, "");
  if (!rawHost || rawHost.includes("%")) {
    return "err:host:invalid";
  }
  if (rawHost.startsWith("[") && rawHost.endsWith("]")) {
    const v6 = rawHost.slice(1, -1);
    if (isDisallowedIpv6Js(v6)) {
      return `err:host:${rawHost}`;
    }
    return null;
  }
  if (
    rawHost === "localhost" ||
    rawHost.endsWith(".localhost") ||
    rawHost.endsWith(".local") ||
    rawHost === "internal" ||
    rawHost.endsWith(".internal")
  ) {
    return `err:host:${rawHost}`;
  }
  const parts = rawHost.split(".");
  if (parts.length >= 1 && parts.length <= 4) {
    const allNum = parts.every(
      (p) => p.length > 0 && (/^0[xX][0-9a-fA-F]*$/.test(p) || /^0[0-7]+$/.test(p) || /^[0-9]+$/.test(p))
    );
    if (allNum) {
      if (parts.length === 4 && parts.every((p) => /^(0|[1-9][0-9]*)$/.test(p))) {
        const oct = parts.map((p) => Number(p));
        if (oct.every((n) => n >= 0 && n <= 255) && isDisallowedIpv4Octets(oct[0], oct[1], oct[2])) {
          return `err:host:${rawHost}`;
        }
        return null;
      }
      return `err:host:${rawHost}`;
    }
  }
  const last = parts[parts.length - 1] || "";
  if (/^0[xX][0-9a-fA-F]*$/.test(last)) {
    return `err:host:${rawHost}`;
  }
  // Note: DNS-resolved private hosts rely on browser CORS / Private Network Access (PNA).
  return null;
}

export async function js_fetch_https_bytes(url, maxBytes) {
  LAST_FETCH_BYTES = new Uint8Array(0);
  const initialCheck = validateSafeRemoteUrlJs(url);
  if (initialCheck !== null) {
    return initialCheck === "err:scheme:redirect-downgrade"
      ? "err:scheme:non-https"
      : initialCheck;
  }
  let response;
  try {
    response = await fetch(url, {
      method: "GET",
      mode: "cors",
      credentials: "omit",
      redirect: "error",
    });
  } catch (err) {
    const msg = err && err.message ? String(err.message) : String(err);
    if (msg.toLowerCase().includes("redirect")) {
      return "err:redirect:blocked";
    }
    return `err:network:${msg}`;
  }
  if (response.type === "opaqueredirect" || response.redirected) {
    return "err:redirect:blocked";
  }
  if (response.url) {
    const redirectCheck = validateSafeRemoteUrlJs(response.url);
    if (redirectCheck !== null) {
      return redirectCheck;
    }
  }
  if (!response.ok) {
    return `err:http:${response.status}:${response.statusText || ""}`;
  }
  const cl = response.headers ? response.headers.get("content-length") : null;
  if (cl !== null && cl !== "") {
    const parsed = Number(cl);
    if (Number.isFinite(parsed) && parsed > maxBytes) {
      return `err:size:${Math.trunc(parsed)}`;
    }
  }
  try {
    if (response.body && typeof response.body.getReader === "function") {
      const reader = response.body.getReader();
      const chunks = [];
      let total = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          total += value.byteLength;
          if (total > maxBytes) {
            try { await reader.cancel(); } catch (_) {}
            return `err:size:${total}`;
          }
          chunks.push(value);
        }
      }
      const merged = new Uint8Array(total);
      let offset = 0;
      for (let i = 0; i < chunks.length; i++) {
        merged.set(chunks[i], offset);
        offset += chunks[i].byteLength;
      }
      LAST_FETCH_BYTES = merged;
      return "ok";
    }
    const buf = await response.arrayBuffer();
    if (buf.byteLength > maxBytes) {
      return `err:size:${buf.byteLength}`;
    }
    LAST_FETCH_BYTES = new Uint8Array(buf);
    return "ok";
  } catch (err) {
    return `err:network:${err && err.message ? err.message : String(err)}`;
  }
}
"#)]
    extern "C" {
        fn js_local_storage_get(key: &str) -> Option<String>;
        fn js_local_storage_set(key: &str, value: &str) -> String;
        fn js_local_storage_remove(key: &str);
        fn js_now_iso8601() -> String;
        fn js_register_clean_exit_handlers(sentinel_key: &str, meta_key: &str);
        #[wasm_bindgen(catch)]
        pub fn js_download_blob(filename: &str, mime: &str, bytes: &[u8]) -> Result<(), JsValue>;
        pub fn js_get_location_hash() -> String;
        pub fn js_get_location_search() -> String;
        #[wasm_bindgen(catch)]
        pub fn js_set_location_hash(fragment: &str) -> Result<(), JsValue>;
        pub fn js_take_fetched_bytes() -> Vec<u8>;
        #[wasm_bindgen(catch)]
        pub async fn js_fetch_https_bytes(url: &str, max_bytes: u32) -> Result<JsValue, JsValue>;
    }

    pub fn local_storage_get(key: &str) -> Option<String> {
        js_local_storage_get(key)
    }

    pub fn local_storage_set(key: &str, value: &str) -> StorageWriteStatus {
        let res = js_local_storage_set(key, value);
        if res == "ok" {
            StorageWriteStatus::Saved
        } else if let Some(msg) = res.strip_prefix("quota:") {
            StorageWriteStatus::QuotaExceeded {
                warning: format!(
                    "Browser localStorage quota exceeded ({msg}); download a .ferric file to keep your changes."
                ),
            }
        } else {
            let msg = res.strip_prefix("unavailable:").unwrap_or(&res);
            StorageWriteStatus::Unavailable {
                warning: format!("Browser localStorage unavailable: {msg}"),
            }
        }
    }

    pub fn local_storage_remove(key: &str) {
        js_local_storage_remove(key);
    }

    pub fn now_iso8601() -> String {
        js_now_iso8601()
    }

    pub fn register_clean_exit_handlers(sentinel_key: &str, meta_key: &str) {
        js_register_clean_exit_handlers(sentinel_key, meta_key);
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn require_non_empty_string(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<String, String> {
    let val = obj
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("JSON object missing string field '{key}'"))?;
    if val.trim().is_empty() {
        return Err(format!("JSON string field '{key}' must not be empty"));
    }
    Ok(val.to_string())
}

#[cfg(any(target_arch = "wasm32", test))]
fn encode_base64_standard(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(any(target_arch = "wasm32", test))]
fn decode_base64_standard(input: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(26 + b - b'a'),
            b'0'..=b'9' => Some(52 + b - b'0'),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let c0 = val(chunk[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let c1 = val(chunk[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        out.push((c0 << 2) | (c1 >> 4));
        if chunk[2] != b'=' {
            let c2 = val(chunk[2]).ok_or_else(|| "invalid base64 character".to_string())?;
            out.push((c1 << 4) | (c2 >> 2));
            if chunk[3] != b'=' {
                let c3 = val(chunk[3]).ok_or_else(|| "invalid base64 character".to_string())?;
                out.push((c2 << 6) | c3);
            }
        } else if chunk[3] != b'=' {
            return Err("invalid base64 padding".to_string());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn block_on_ready<F: std::future::Future>(fut: F) -> F::Output {
        fn noop(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut pinned = std::pin::pin!(fut);
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("expected immediate future completion in unit test"),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ferric_project_io_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_entry(id: &str, title: &str, updated_utc: &str, pinned: bool) -> RecentProjectEntry {
        RecentProjectEntry {
            path_or_id: id.to_string(),
            title: title.to_string(),
            kind: KIND_PROJECT.to_string(),
            updated_utc: updated_utc.to_string(),
            spectra_count: 3,
            pinned,
        }
    }

    #[test]
    fn test_normalize_project_extension_and_sanitization() {
        assert_eq!(
            normalize_project_extension("/tmp/study", false),
            "/tmp/study.ferric"
        );
        assert_eq!(
            normalize_project_extension("/tmp/study.v2.1", false),
            "/tmp/study.v2.1.ferric"
        );
        assert_eq!(
            normalize_project_extension("/tmp/study.FERRIC", false),
            "/tmp/study.ferric"
        );
        assert_eq!(
            normalize_project_extension("/tmp/lab.ferric-template", false),
            "/tmp/lab.ferric"
        );
        assert_eq!(
            normalize_project_extension("/tmp/lab.ferric", true),
            "/tmp/lab.ferric-template"
        );
        assert_eq!(
            normalize_project_extension("/tmp/dir.ferric/item", false),
            "/tmp/dir.ferric/item.ferric"
        );
        assert_eq!(
            normalize_project_extension("   ", true),
            "untitled.ferric-template"
        );

        assert_eq!(
            sanitize_download_filename("Ubiquitin Study / v1*", false),
            "Ubiquitin_Study___v1.ferric"
        );
        assert_eq!(
            sanitize_download_filename("Lab SOP", true),
            "Lab_SOP.ferric-template"
        );
        assert_eq!(
            sanitize_download_filename("///", false),
            "ferric_project.ferric"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_write_atomic_bytes_create_overwrite_and_missing_parent() {
        let dir = unique_temp_dir("atomic");
        let target = dir.join("project.ferric");

        write_atomic_bytes(&target, b"first-payload").expect("initial atomic write");
        assert_eq!(fs::read(&target).unwrap(), b"first-payload");

        write_atomic_bytes(&target, b"second-longer-payload").expect("overwrite atomic write");
        assert_eq!(fs::read(&target).unwrap(), b"second-longer-payload");

        // No stray temp files should remain.
        let names: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["project.ferric".to_string()]);

        // Non-existent parent directory must return an error without panicking.
        let missing = dir.join("does_not_exist").join("out.ferric");
        let err = write_atomic_bytes(&missing, b"nope").expect_err("missing parent must fail");
        assert!(err.contains("parent directory"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_recent_projects_store_roundtrip_pin_and_eviction_at_20() {
        let mut store = RecentProjectsStore::new();
        assert!(store.is_empty());

        store.add_or_touch(make_entry(
            "/p/00.ferric",
            "Zero",
            "2026-12-01T00:00:00Z",
            true,
        ));
        for i in 1..=25 {
            store.add_or_touch(make_entry(
                &format!("/p/{i:02}.ferric"),
                &format!("Proj {i}"),
                &format!("2026-12-01T00:{i:02}:00Z"),
                false,
            ));
        }

        assert_eq!(store.len(), MAX_RECENT_PROJECTS);
        // Pinned entry stays first and survives eviction.
        assert_eq!(store.entries()[0].path_or_id, "/p/00.ferric");
        assert!(store.entries()[0].pinned);
        // Newest unpinned is immediately after pinned.
        assert_eq!(store.entries()[1].path_or_id, "/p/25.ferric");
        // Oldest unpinned entries (01..=06) were evicted.
        assert!(!store
            .entries()
            .iter()
            .any(|e| e.path_or_id == "/p/01.ferric"));
        assert!(!store
            .entries()
            .iter()
            .any(|e| e.path_or_id == "/p/06.ferric"));
        assert!(store
            .entries()
            .iter()
            .any(|e| e.path_or_id == "/p/07.ferric"));

        // Touching an existing pinned entry moves/keeps it pinned at top.
        store.add_or_touch(make_entry(
            "/p/00.ferric",
            "Zero Renamed",
            "2026-12-02T00:00:00Z",
            false,
        ));
        assert!(store.entries()[0].pinned);
        assert_eq!(store.entries()[0].title, "Zero Renamed");

        // Toggle pin on an unpinned entry moves it to front of pinned group.
        assert_eq!(store.toggle_pin("/p/20.ferric"), Some(true));
        assert_eq!(store.entries()[0].path_or_id, "/p/20.ferric");
        assert_eq!(store.entries()[1].path_or_id, "/p/00.ferric");

        // Unpin moves it to front of unpinned group.
        assert_eq!(store.toggle_pin("/p/20.ferric"), Some(false));
        assert_eq!(store.entries()[0].path_or_id, "/p/00.ferric");
        assert_eq!(store.entries()[1].path_or_id, "/p/20.ferric");

        // JSON round-trip preserves exact state and ordering.
        let json = store.to_json_string().expect("serialize recent projects");
        let reloaded = RecentProjectsStore::from_json_str(&json).expect("parse recent projects");
        assert_eq!(reloaded, store);

        // Remove works.
        assert!(store.remove("/p/20.ferric"));
        assert!(!store.remove("/p/missing.ferric"));
        assert_eq!(store.len(), MAX_RECENT_PROJECTS - 1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_crash_recovery_sentinel_three_slot_rotation_and_clean_exit() {
        let dir = unique_temp_dir("recovery");
        let mut store = CrashRecoveryStore::open_dir(&dir).expect("open recovery dir");
        assert!(!store.has_unclean_exit());

        // Mark session active -> sentinel exists and unclean exit is detected on reload.
        assert_eq!(
            store
                .mark_session_active("2026-12-19T21:00:00Z")
                .expect("mark active"),
            StorageWriteStatus::Saved
        );
        assert!(store.has_unclean_exit());
        let reopened = CrashRecoveryStore::open_dir(&dir).expect("reopen");
        assert!(reopened.has_unclean_exit());

        // First snapshot writes slot 0.
        assert_eq!(
            store
                .save_recovery_snapshot("S0", Some("/a.ferric"), "t0", 1_000, false, b"zip-0")
                .expect("save 0"),
            StorageWriteStatus::Saved
        );
        // Immediate non-forced save is debounced.
        assert_eq!(
            store
                .save_recovery_snapshot("S1", Some("/a.ferric"), "t1", 5_000, false, b"zip-1")
                .expect("save debounced"),
            StorageWriteStatus::SkippedDebounced
        );
        // After debounce window, writes slot 1, 2, then rotates over slot 0.
        assert_eq!(
            store
                .save_recovery_snapshot("S1", Some("/a.ferric"), "t1", 31_000, false, b"zip-1")
                .expect("save 1"),
            StorageWriteStatus::Saved
        );
        assert_eq!(
            store
                .save_recovery_snapshot("S2", None, "t2", 62_000, false, b"zip-2")
                .expect("save 2"),
            StorageWriteStatus::Saved
        );
        assert_eq!(
            store
                .save_recovery_snapshot("S3", None, "t3", 63_000, true, b"zip-3")
                .expect("force save 3"),
            StorageWriteStatus::Saved
        );

        let snaps = store.list_recovery_snapshots();
        assert_eq!(snaps.len(), MAX_RECOVERY_SNAPSHOTS);
        assert_eq!(snaps[0].title, "S3");
        assert_eq!(snaps[0].slot, 0);
        assert_eq!(snaps[1].title, "S2");
        assert_eq!(snaps[2].title, "S1");
        assert_eq!(
            store.load_recovery_snapshot(0).unwrap(),
            Some(b"zip-3".to_vec())
        );
        assert_eq!(
            store.load_recovery_snapshot(1).unwrap(),
            Some(b"zip-1".to_vec())
        );
        assert_eq!(
            store.load_recovery_snapshot(2).unwrap(),
            Some(b"zip-2".to_vec())
        );

        // Clean exit clears sentinel.
        assert_eq!(
            store
                .mark_clean_exit("2026-12-19T21:10:00Z")
                .expect("clean exit"),
            StorageWriteStatus::Saved
        );
        assert!(!store.has_unclean_exit());

        // Clear recovery wipes all snapshots and metadata.
        store.clear_recovery().expect("clear recovery");
        assert!(store.list_recovery_snapshots().is_empty());
        assert_eq!(store.load_recovery_snapshot(0).unwrap(), None);
        assert!(!store.has_unclean_exit());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_crash_recovery_quota_degradation_and_base64_roundtrip() {
        let mut mem = CrashRecoveryStore::new_in_memory(Some(10));
        assert_eq!(
            mem.save_recovery_snapshot("ok", None, "t0", 0, true, b"123456")
                .expect("within quota"),
            StorageWriteStatus::Saved
        );
        let overflow = mem
            .save_recovery_snapshot("big", None, "t1", 1, true, b"999999")
            .expect("quota returns warning instead of error");
        assert!(matches!(overflow, StorageWriteStatus::QuotaExceeded { .. }));
        // Prior valid snapshot stays intact.
        assert_eq!(mem.list_recovery_snapshots().len(), 1);
        assert_eq!(
            mem.load_recovery_snapshot(0).unwrap(),
            Some(b"123456".to_vec())
        );

        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
        ] {
            let enc = encode_base64_standard(sample);
            let dec = decode_base64_standard(&enc).expect("base64 decode");
            assert_eq!(dec, sample);
        }
    }

    #[test]
    fn test_extract_startup_project_arg() {
        assert_eq!(
            extract_startup_project_arg(["--demo", "--engine=gpu", "study.ferric"]),
            Some("study.ferric".to_string())
        );
        assert_eq!(
            extract_startup_project_arg(["-v", "\"/Users/a/my study.ferric-template\""]),
            Some("/Users/a/my study.ferric-template".to_string())
        );
        assert_eq!(
            extract_startup_project_arg(["--", "-dash-name.ferric", "second.ferric"]),
            Some("-dash-name.ferric".to_string())
        );
        assert_eq!(
            extract_startup_project_arg(["-ignored.ferric", "--demo"]),
            None
        );
        assert_eq!(
            extract_startup_project_arg(["'--single-quoted.FERRIC'"]),
            Some("'--single-quoted.FERRIC'".trim_matches('\'').to_string())
        );
    }

    #[test]
    fn test_hash_fragment_helpers() {
        assert_eq!(parse_project_hash_fragment("").unwrap(), None);
        assert_eq!(parse_project_hash_fragment("#section-2").unwrap(), None);
        assert_eq!(
            parse_project_hash_fragment("#p=v1:abc_DEF-123=").unwrap(),
            Some("abc_DEF-123=".to_string())
        );
        assert!(parse_project_hash_fragment("#p=v1:").is_err());
        assert!(parse_project_hash_fragment("#p=v1:bad space").is_err());

        let ok = format_project_hash_fragment("aBcD_01-23").expect("small fragment");
        assert_eq!(ok.fragment, "#p=v1:aBcD_01-23");
        assert_eq!(ok.warning, None);

        let warn_payload = "A".repeat(URL_FRAGMENT_WARN_BYTES + 16);
        let warned = format_project_hash_fragment(&warn_payload).expect("warn fragment");
        assert!(warned.warning.is_some());

        let huge_payload = "A".repeat(URL_FRAGMENT_MAX_BYTES);
        assert!(format_project_hash_fragment(&huge_payload).is_err());
    }

    #[test]
    fn test_from_query_param_parser() {
        assert_eq!(parse_from_query_param("").unwrap(), None);
        assert_eq!(parse_from_query_param("?mode=demo&tab=1").unwrap(), None);
        assert_eq!(
            parse_from_query_param(
                "?mode=demo&from=https%3A%2F%2Fexample.org%2Fprojects%2Fubq.ferric"
            )
            .unwrap(),
            Some("https://example.org/projects/ubq.ferric".to_string())
        );
        assert!(parse_from_query_param("?from=").is_err());
        assert!(parse_from_query_param("?from=bad%ZZ").is_err());
        assert!(
            parse_and_validate_from_query_param("?from=http%3A%2F%2Fexample.org%2Fubq.ferric")
                .is_err()
        );
        assert_eq!(
            parse_and_validate_from_query_param("?from=https%3A%2F%2Fexample.org%2Fubq.ferric")
                .unwrap(),
            Some("https://example.org/ubq.ferric".to_string())
        );
    }

    #[test]
    fn test_remote_fetch_confirmation_and_url_security() {
        let valid_url = "https://example.org/data/demo.ferric";

        // Unconfirmed fetches are impossible by contract.
        assert_eq!(
            UserFetchConfirmation::confirm(valid_url, false),
            Err(RemoteFetchError::ConfirmationRequired)
        );
        assert_eq!(
            block_on_ready(fetch_remote_project_bytes(valid_url, None)),
            Err(RemoteFetchError::ConfirmationRequired)
        );

        // Confirmation token is bound to its approved URL.
        let token = UserFetchConfirmation::confirm(valid_url, true).expect("valid token");
        assert_eq!(
            block_on_ready(fetch_remote_project_bytes(
                "https://other.example/evil.ferric",
                Some(&token),
            )),
            Err(RemoteFetchError::ConfirmationUrlMismatch)
        );

        // Disallowed schemes, credentials, localhost, and private/loopback/link-local IPs.
        for bad in [
            "http://example.org/a.ferric",
            "file:///etc/passwd",
            "data:application/octet-stream;base64,AA==",
            "javascript:alert(1)",
            "https://user:pass@example.org/a.ferric",
            "https://localhost/a.ferric",
            "https://sub.localhost:8443/a.ferric",
            "https://printer.local/a.ferric",
            "https://127.0.0.1/a.ferric",
            "https://10.0.0.5/a.ferric",
            "https://172.16.1.2/a.ferric",
            "https://192.168.1.10/a.ferric",
            "https://169.254.169.254/latest/meta-data",
            "https://100.64.0.1/a.ferric",
            "https://127.0x.0x.1/a.ferric",
            "https://0x/a.ferric",
            "https://0X/a.ferric",
            "https://10.0x.0x.1/a.ferric",
            "https://192.168.0x.1/a.ferric",
            "https://0x7f000001/a.ferric",
            "https://2130706433/a.ferric",
            "https://0177.0.0.1/a.ferric",
            "https://metadata.internal/latest",
            "https://[::1]/a.ferric",
            "https://[::ffff:127.0.0.1]/a.ferric",
            "https://[::ffff:7f00:1]/a.ferric",
            "https://[64:ff9b::127.0.0.1]/a.ferric",
            "https://[64:ff9b::8.8.8.8]/a.ferric",
            "https://[64:ff9b:1::1]/a.ferric",
            "https://[64:ff9b:1:abcd::1]/a.ferric",
            "https://[::127.0.0.1]/a.ferric",
            "https://[2001:db8::1]/a.ferric",
            "https://[2002:7f00:1::]/a.ferric",
            "https://[fe80::1]/a.ferric",
            "https://[fd00::1]/a.ferric",
        ] {
            assert!(
                validate_remote_project_url(bad).is_err(),
                "expected URL rejection for {bad}"
            );
        }

        // JS error tag mapping sanity check.
        assert_eq!(
            parse_js_fetch_error("err:http:404:Not Found"),
            RemoteFetchError::HttpStatus {
                status: 404,
                status_text: "Not Found".to_string()
            }
        );
        assert_eq!(
            parse_js_fetch_error("err:size:30000000"),
            RemoteFetchError::ResponseTooLarge {
                limit_bytes: MAX_REMOTE_FETCH_BYTES,
                actual_bytes: Some(30_000_000)
            }
        );
        assert!(matches!(
            parse_js_fetch_error("err:network:Failed to fetch"),
            RemoteFetchError::CorsOrNetwork(_)
        ));
        assert!(matches!(
            parse_js_fetch_error("err:redirect:blocked"),
            RemoteFetchError::CorsOrNetwork(ref msg) if msg.contains("redirect")
        ));
        assert_eq!(
            parse_js_fetch_error("err:host:127.0x.0x.1"),
            RemoteFetchError::DisallowedHost("127.0x.0x.1".to_string())
        );
    }

    #[test]
    fn test_recent_projects_caps_pinned_entries_at_20() {
        let mut store = RecentProjectsStore::new();
        for i in 0..25 {
            store.add_or_touch(make_entry(
                &format!("/pin/{i:02}.ferric"),
                &format!("Pinned {i}"),
                "2026-12-20T00:00:00Z",
                true,
            ));
        }
        assert_eq!(store.len(), MAX_RECENT_PROJECTS);
        assert!(store.entries().iter().all(|e| e.pinned));
        assert_eq!(store.entries()[0].path_or_id, "/pin/24.ferric");
        assert_eq!(
            store.entries()[MAX_RECENT_PROJECTS - 1].path_or_id,
            "/pin/05.ferric"
        );
    }

    #[test]
    fn test_recovery_timestamps_and_simulated_pagehide_clean_exit() {
        let now = current_utc_iso8601();
        assert!(
            is_valid_iso8601_utc(&now),
            "expected valid RFC-3339 UTC timestamp, got {now:?}"
        );
        assert_eq!(format_unix_secs_iso8601(0), "1970-01-01T00:00:00Z");

        // Passing an empty saved_utc auto-populates a real ISO-8601 UTC timestamp.
        let mut mem = CrashRecoveryStore::new_in_memory(None);
        mem.mark_session_active(&now).expect("mark active");
        assert!(mem.has_unclean_exit());
        mem.save_recovery_snapshot("Untitled", None, "", 1_000, true, b"payload")
            .expect("save snapshot");
        let saved_utc = &mem.list_recovery_snapshots()[0].saved_utc;
        assert!(
            is_valid_iso8601_utc(saved_utc),
            "empty saved_utc must be filled with valid ISO-8601 UTC, got {saved_utc:?}"
        );

        // Simulate web beforeunload/pagehide clean-exit metadata transition.
        let active_meta_json = mem.metadata().to_json_string().expect("serialize meta");
        let cleaned_json = apply_clean_exit_to_meta_json(&active_meta_json, "2026-12-20T12:34:56Z")
            .expect("apply clean exit");
        let cleaned = RecoveryStateMetadata::from_json_str(&cleaned_json).expect("parse meta");
        assert!(!cleaned.session_active);
        assert_eq!(
            cleaned.clean_exit_utc.as_deref(),
            Some("2026-12-20T12:34:56Z")
        );

        // Mark clean exit also removes the sentinel so reload shows no false recovery prompt.
        mem.mark_clean_exit("2026-12-20T12:34:56Z")
            .expect("mark clean exit");
        assert!(!mem.has_unclean_exit());
    }
}
