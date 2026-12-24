//! Unified lazy on-demand, SHA-256-verified neural model weight loader shared by
//! `LEGOLAS` (`T34.2`) and `FID-Net` (`T34.7`) (`docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! Original pure-Rust caching and cryptographic integrity module reusing
//! [`crate::torsion_db::sha256_hex`]. Ensures zero startup RAM overhead and zero default
//! binary/`wasm32` bloat by loading verified weight bundles strictly on demand.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
    #[allow(dead_code)]
    specs: BTreeMap<String, LazyModelSpec>,
    cache: BTreeMap<String, VerifiedModelBundle>,
}

impl LazyModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(unused_variables)]
    pub fn register(&mut self, spec: LazyModelSpec) {
        todo!("T34.2/T34.7: register lazy model spec")
    }

    #[allow(unused_variables)]
    pub fn state(&self, model_id: &str) -> LazyModelState {
        todo!("T34.2/T34.7: query lazy model state")
    }

    #[allow(unused_variables)]
    pub fn load_from_bytes(
        &mut self,
        model_id: &str,
        bytes: Vec<u8>,
    ) -> Result<&VerifiedModelBundle, LazyModelError> {
        todo!("T34.2/T34.7: verify SHA-256 and cache model bytes")
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(unused_variables)]
    pub fn load_from_cache_dir(
        &mut self,
        model_id: &str,
        cache_dir: &std::path::Path,
    ) -> Result<&VerifiedModelBundle, LazyModelError> {
        todo!("T34.2/T34.7: safely load and verify cached model file")
    }

    #[allow(unused_variables)]
    pub fn is_loaded(&self, model_id: &str) -> bool {
        self.cache.contains_key(model_id)
    }

    pub fn loaded_bytes_total(&self) -> usize {
        self.cache.values().map(|b| b.bytes.len()).sum()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

/// Verify raw bundle bytes against size ceiling and expected lowercase hex SHA-256 digest.
#[allow(unused_variables)]
pub fn verify_model_bytes(spec: &LazyModelSpec, bytes: &[u8]) -> Result<String, LazyModelError> {
    todo!("T34.2/T34.7: verify size limit and SHA-256 digest")
}

/// Validate that a relative bundle filename contains no path traversal or separators.
#[allow(unused_variables)]
pub fn validate_bundle_filename(filename: &str) -> Result<(), LazyModelError> {
    todo!("T34.2/T34.7: validate safe single-segment bundle filename")
}
