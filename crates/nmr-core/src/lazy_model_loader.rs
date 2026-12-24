//! Unified lazy on-demand, SHA-256-verified neural model weight loader shared by
//! `LEGOLAS` (`T34.2`) and `FID-Net` (`T34.7`) (`docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! Original pure-Rust caching and cryptographic integrity module reusing
//! [`crate::torsion_db::sha256_hex`]. Ensures zero startup RAM overhead and zero default
//! binary/`wasm32` bloat by loading verified weight bundles strictly on demand.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::torsion_db::sha256_hex;

/// Maximum permitted size for a lazily loaded model weight bundle (`128 MiB`).
pub const MAX_LAZY_MODEL_BYTES: usize = 128 * 1024 * 1024;

/// Supported on-demand neural weight bundle families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LazyModelKind {
    LegolasBackbone,
    LegolasMethyl,
    FidNetNus2d,
    FidNetNus3d,
    FidNetDecouple,
    FidNetDenoise,
}

/// Metadata descriptor for a lazily fetched/cached neural model bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LazyModelSpec {
    pub kind: LazyModelKind,
    pub model_id: String,
    pub format_version: String,
    pub expected_sha256: String,
    pub filename: String,
    pub max_bytes: usize,
    pub license: String,
    pub source_url: String,
}

/// Cache/verification state of a model bundle in the lazy registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LazyModelState {
    NotLoaded,
    LoadedVerified,
    Unavailable,
}

/// Structured error returned by lazy model loading and integrity verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LazyModelError {
    NotRegistered(String),
    NotFound(String),
    SymlinkRejected(String),
    PathTraversal(String),
    TooLarge { actual: usize, limit: usize },
    Sha256Mismatch { expected: String, actual: String },
    Io(String),
    UntrainedWeights(String),
}

impl std::fmt::Display for LazyModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LazyModelError {}

/// Verified raw bundle bytes paired with metadata and computed SHA-256 digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedModelBundle {
    pub spec: LazyModelSpec,
    pub sha256_hex: String,
    pub bytes: Vec<u8>,
}

/// Process-local lazy model registry backed by explicit specs and verified byte cache.
#[derive(Default)]
pub struct LazyModelRegistry {
    specs: BTreeMap<String, LazyModelSpec>,
    cache: BTreeMap<String, VerifiedModelBundle>,
    unavailable: BTreeSet<String>,
}

impl LazyModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or update a model specification.
    ///
    /// Clears any prior `Unavailable` marker for `spec.model_id` and evicts a cached bundle if its
    /// specification changed so stale bytes are never served after re-registration.
    pub fn register(&mut self, spec: LazyModelSpec) {
        let model_id = spec.model_id.clone();
        self.unavailable.remove(&model_id);
        if self.cache.get(&model_id).is_some_and(|b| b.spec != spec) {
            self.cache.remove(&model_id);
        }
        self.specs.insert(model_id, spec);
    }

    /// Look up the registered specification for `model_id`, if any.
    pub fn spec(&self, model_id: &str) -> Option<&LazyModelSpec> {
        self.specs.get(model_id)
    }

    /// Return the already-cached verified bundle for `model_id`, if loaded.
    pub fn get_cached(&self, model_id: &str) -> Option<&VerifiedModelBundle> {
        self.cache.get(model_id)
    }

    /// Query the current cache/verification state of `model_id`.
    pub fn state(&self, model_id: &str) -> LazyModelState {
        if self.cache.contains_key(model_id) {
            LazyModelState::LoadedVerified
        } else if !self.specs.contains_key(model_id) || self.unavailable.contains(model_id) {
            LazyModelState::Unavailable
        } else {
            LazyModelState::NotLoaded
        }
    }

    /// Verify raw bundle bytes against the registered spec and cache them once.
    ///
    /// If `model_id` is already cached and verified, returns the cached entry without re-hashing
    /// or replacing it.
    pub fn load_from_bytes(
        &mut self,
        model_id: &str,
        bytes: Vec<u8>,
    ) -> Result<&VerifiedModelBundle, LazyModelError> {
        let spec = self
            .specs
            .get(model_id)
            .cloned()
            .ok_or_else(|| LazyModelError::NotRegistered(model_id.to_string()))?;
        if !self.cache.contains_key(model_id) {
            let digest = verify_model_bytes(&spec, &bytes)?;
            self.unavailable.remove(model_id);
            self.cache.insert(
                model_id.to_string(),
                VerifiedModelBundle {
                    spec,
                    sha256_hex: digest,
                    bytes,
                },
            );
        }
        self.cache
            .get(model_id)
            .ok_or_else(|| LazyModelError::Io("cache insert failed".to_string()))
    }

    /// Safely load and SHA-256-verify a registered model bundle from `cache_dir`.
    ///
    /// Security invariants:
    /// - Validates `spec.filename` as a single non-dotfile path segment before touching the FS.
    /// - Inspects `symlink_metadata` first on both `cache_dir` and target file, rejecting
    ///   symlinks, FIFOs, sockets, device nodes, and directories.
    /// - On macOS and Linux, opens the target with `O_NONBLOCK` before checking
    ///   `file.metadata()` so a regular-file-to-FIFO swap race cannot block in `open(2)`.
    /// - Enforces the size ceiling before reading and caps the reader to `limit + 1` bytes.
    /// - On Unix, confirms `(dev, ino)` equality between `symlink_metadata` and opened handle
    ///   metadata to close symlink-swap TOCTOU races without extra dependencies.
    /// - Never embeds host filesystem paths in returned error strings.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_cache_dir(
        &mut self,
        model_id: &str,
        cache_dir: &std::path::Path,
    ) -> Result<&VerifiedModelBundle, LazyModelError> {
        use std::io::Read;

        let spec = self
            .specs
            .get(model_id)
            .cloned()
            .ok_or_else(|| LazyModelError::NotRegistered(model_id.to_string()))?;
        validate_bundle_filename(&spec.filename)?;

        if self.cache.contains_key(model_id) {
            return self
                .cache
                .get(model_id)
                .ok_or_else(|| LazyModelError::Io("cache lookup failed".to_string()));
        }

        let dir_meta = std::fs::symlink_metadata(cache_dir).map_err(|e| {
            self.unavailable.insert(model_id.to_string());
            if e.kind() == std::io::ErrorKind::NotFound {
                LazyModelError::NotFound(model_id.to_string())
            } else {
                LazyModelError::Io(format!("cache directory stat failed: {:?}", e.kind()))
            }
        })?;
        if dir_meta.file_type().is_symlink() {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::SymlinkRejected(model_id.to_string()));
        }
        if !dir_meta.file_type().is_dir() {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::Io(
                "cache directory is not a directory".to_string(),
            ));
        }

        let target = cache_dir.join(&spec.filename);
        let file_meta = std::fs::symlink_metadata(&target).map_err(|e| {
            self.unavailable.insert(model_id.to_string());
            if e.kind() == std::io::ErrorKind::NotFound {
                LazyModelError::NotFound(spec.filename.clone())
            } else {
                LazyModelError::Io(format!(
                    "bundle stat failed for {}: {:?}",
                    spec.filename,
                    e.kind()
                ))
            }
        })?;
        if file_meta.file_type().is_symlink() || !file_meta.file_type().is_file() {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::SymlinkRejected(spec.filename.clone()));
        }

        let limit = effective_max_bytes(&spec);
        let declared_len = usize::try_from(file_meta.len()).map_err(|_| {
            self.unavailable.insert(model_id.to_string());
            LazyModelError::TooLarge {
                actual: usize::MAX,
                limit,
            }
        })?;
        if declared_len > limit {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::TooLarge {
                actual: declared_len,
                limit,
            });
        }

        let file = open_bundle_file(&target).map_err(|e| {
            self.unavailable.insert(model_id.to_string());
            if e.kind() == std::io::ErrorKind::NotFound {
                LazyModelError::NotFound(spec.filename.clone())
            } else {
                LazyModelError::Io(format!(
                    "bundle open failed for {}: {:?}",
                    spec.filename,
                    e.kind()
                ))
            }
        })?;
        let opened_meta = file.metadata().map_err(|e| {
            self.unavailable.insert(model_id.to_string());
            LazyModelError::Io(format!(
                "opened bundle stat failed for {}: {:?}",
                spec.filename,
                e.kind()
            ))
        })?;
        if !opened_meta.file_type().is_file() {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::SymlinkRejected(spec.filename.clone()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if file_meta.dev() != opened_meta.dev() || file_meta.ino() != opened_meta.ino() {
                self.unavailable.insert(model_id.to_string());
                return Err(LazyModelError::SymlinkRejected(spec.filename.clone()));
            }
        }
        let opened_len = usize::try_from(opened_meta.len()).map_err(|_| {
            self.unavailable.insert(model_id.to_string());
            LazyModelError::TooLarge {
                actual: usize::MAX,
                limit,
            }
        })?;
        if opened_len > limit {
            self.unavailable.insert(model_id.to_string());
            return Err(LazyModelError::TooLarge {
                actual: opened_len,
                limit,
            });
        }

        let mut bytes = Vec::with_capacity(opened_len);
        let cap = (limit as u64).saturating_add(1);
        file.take(cap).read_to_end(&mut bytes).map_err(|e| {
            self.unavailable.insert(model_id.to_string());
            LazyModelError::Io(format!(
                "bundle read failed for {}: {:?}",
                spec.filename,
                e.kind()
            ))
        })?;

        let digest = verify_model_bytes(&spec, &bytes).inspect_err(|_| {
            self.unavailable.insert(model_id.to_string());
        })?;
        self.unavailable.remove(model_id);
        self.cache.insert(
            model_id.to_string(),
            VerifiedModelBundle {
                spec,
                sha256_hex: digest,
                bytes,
            },
        );
        self.cache
            .get(model_id)
            .ok_or_else(|| LazyModelError::Io("cache insert failed".to_string()))
    }

    pub fn is_loaded(&self, model_id: &str) -> bool {
        self.cache.contains_key(model_id)
    }

    pub fn loaded_bytes_total(&self) -> usize {
        self.cache.values().map(|b| b.bytes.len()).sum()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.unavailable.clear();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn open_bundle_file(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_os = "macos")]
        const O_NONBLOCK: i32 = 0x0004;
        #[cfg(target_os = "linux")]
        const O_NONBLOCK: i32 = 0o4000;
        opts.custom_flags(O_NONBLOCK);
    }
    opts.open(path)
}

#[inline]
fn effective_max_bytes(spec: &LazyModelSpec) -> usize {
    spec.max_bytes.min(MAX_LAZY_MODEL_BYTES)
}

/// Verify raw bundle bytes against size ceiling and expected lowercase hex SHA-256 digest.
pub fn verify_model_bytes(spec: &LazyModelSpec, bytes: &[u8]) -> Result<String, LazyModelError> {
    let limit = effective_max_bytes(spec);
    if bytes.len() > limit {
        return Err(LazyModelError::TooLarge {
            actual: bytes.len(),
            limit,
        });
    }
    let actual = sha256_hex(bytes);
    if actual != spec.expected_sha256 {
        return Err(LazyModelError::Sha256Mismatch {
            expected: spec.expected_sha256.clone(),
            actual,
        });
    }
    Ok(actual)
}

/// Validate that a relative bundle filename contains no path traversal, separators, drive
/// prefixes, NUL/control bytes, or leading dotfile markers.
pub fn validate_bundle_filename(filename: &str) -> Result<(), LazyModelError> {
    if filename.is_empty() {
        return Err(LazyModelError::PathTraversal(
            "bundle filename must not be empty".to_string(),
        ));
    }
    if filename.len() > 255 {
        return Err(LazyModelError::PathTraversal(
            "bundle filename exceeds 255 bytes".to_string(),
        ));
    }
    if filename.starts_with('.') {
        return Err(LazyModelError::PathTraversal(
            "bundle filename must not start with '.'".to_string(),
        ));
    }
    if filename.ends_with('.') || filename.ends_with(' ') {
        return Err(LazyModelError::PathTraversal(
            "bundle filename must not end with '.' or space".to_string(),
        ));
    }
    if filename.contains("..") {
        return Err(LazyModelError::PathTraversal(
            "bundle filename must not contain '..'".to_string(),
        ));
    }
    if filename.contains(':') {
        return Err(LazyModelError::PathTraversal(
            "bundle filename must not contain ':' drive or stream prefix".to_string(),
        ));
    }
    for ch in filename.chars() {
        if ch == '/' || ch == '\\' || ch == '\0' || ch.is_control() {
            return Err(LazyModelError::PathTraversal(
                "bundle filename contains forbidden path separator or control character"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::open_bundle_file;
    use std::sync::mpsc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn open_bundle_file_does_not_block_on_fifo_swap() {
        let dir = std::env::temp_dir().join(format!(
            "ferric_p34_fifo_open_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        let fifo_path = dir.join("swapped.bin");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success());

        let path_for_thread = fifo_path.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = open_bundle_file(&path_for_thread)
                .and_then(|f| f.metadata())
                .map(|m| m.file_type().is_file());
            let _ = tx.send(res);
        });

        let is_file = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("open_bundle_file must not block on FIFO")
            .expect("open and stat FIFO with O_NONBLOCK");
        assert!(!is_file, "opened FIFO must not report is_file()");
        handle.join().expect("join fifo test thread");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
