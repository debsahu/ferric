//! `.ferric` and `.ferric-template` project container format (`FerricProject` v1),
//! built-in starting points, blind-review sanitization, semantic diff, spectrum relinking,
//! `#p=v1:` URL fragment sharing, and `?from=` HTTPS URL validation.
//!
//! Provenance: Clean-room original implementation of `docs/specs/25-projects-save-files-and-shareable-starting-points.md`
//! (`FerricProject` schema version `1`), built on:
//! - Hardened PKWARE ZIP container and RFC 1951 Deflate / IEEE-754 array codecs in [`crate::archive_io`].
//! - FIPS 180-4 SHA-256 content-addressing via [`crate::torsion_db::sha256_hex`].
//! - Interactive workbench session state and invariants in [`crate::session::WorkbenchSessionState`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

#[cfg(not(target_arch = "wasm32"))]
use crate::archive_io::DEFAULT_MAX_ENTRY_BYTES;
pub use crate::archive_io::DEFAULT_MAX_JSON_ENTRY_BYTES;
use crate::archive_io::{
    base64url_decode, base64url_encode, check_bomb_ratio, decode_f32_array,
    decode_f32_array_with_limits, decode_f64_array_with_limits, deflate_bytes, encode_f32_array,
    encode_f64_array, fold_archive_entry_key, inflate_bytes_bounded, validate_zip_entry_path,
    ArchiveError, ArrayCodec, ZipArchive, ZipLimits, ZipWriter, FERRIC_PROJECT_MIME,
    FERRIC_TEMPLATE_MIME,
};
use crate::peaks::Peak;
use crate::session::{ResidueAssignmentState, SessionContourParams, WorkbenchSessionState};
use crate::torsion_db::sha256_hex;

/// Canonical `FerricProject` schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Default auto-embed threshold for [`StorageMode::AutoHybrid`] (25 MB decimal = `25_000_000` bytes).
pub const DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES: u64 = 25_000_000;

/// URL fragment prefix for zero-server shareable project snapshots.
pub const SHARE_FRAGMENT_PREFIX: &str = "#p=v1:";

/// Soft warning threshold for encoded `#p=v1:` URL fragments (8 KiB).
pub const SHARE_FRAGMENT_WARN_BYTES: usize = 8_192;

/// Hard maximum byte length for encoded `#p=v1:` URL fragments (64 KiB).
pub const SHARE_FRAGMENT_MAX_BYTES: usize = 65_536;

/// Hard maximum decompressed JSON size allowed when decoding a `#p=v1:` fragment (2 MiB).
pub const SHARE_FRAGMENT_MAX_JSON_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum total JSON nodes accepted by [`BoundedJsonValue`] (250,000 nodes).
pub const DEFAULT_MAX_JSON_NODES: usize = 250_000;

/// Default maximum nesting depth accepted by [`BoundedJsonValue`] (64 levels).
pub const DEFAULT_MAX_JSON_DEPTH: usize = 64;

/// Default maximum single JSON string byte length accepted by [`BoundedJsonValue`] (2 MiB).
pub const DEFAULT_MAX_JSON_STRING_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum decoded size for typed `session.json` in a `.ferric` archive (16 MiB).
///
/// Untyped JSON entries (`manifest.json`, `molecule.json`, `provenance.json`) remain capped at
/// [`DEFAULT_MAX_JSON_ENTRY_BYTES`] (8 MiB).
pub const DEFAULT_MAX_SESSION_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Maximum decompressed-to-compressed ratio allowed when decoding a `#p=v1:` fragment >= 64 KiB.
pub const SHARE_FRAGMENT_MAX_RATIO: f64 = 100.0;

/// Minimum decompressed JSON size before enforcing [`SHARE_FRAGMENT_MAX_RATIO`].
const SHARE_FRAGMENT_MIN_BOMB_CHECK_BYTES: usize = 64 * 1024;

const COMPACT_STRIPPED_NOTE: &str =
    "raw binary array stripped in compact mode; relink required to restore spectral data";

/// Structural bounds enforced during streaming JSON deserialization by [`BoundedJsonValue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JsonParseLimits {
    pub max_nodes: usize,
    pub max_depth: usize,
    pub max_string_bytes: usize,
}

impl Default for JsonParseLimits {
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_MAX_JSON_NODES,
            max_depth: DEFAULT_MAX_JSON_DEPTH,
            max_string_bytes: DEFAULT_MAX_JSON_STRING_BYTES,
        }
    }
}

struct JsonParseState {
    limits: JsonParseLimits,
    nodes: usize,
    depth: usize,
}

impl JsonParseState {
    fn new(limits: JsonParseLimits) -> Self {
        Self {
            limits,
            nodes: 0,
            depth: 0,
        }
    }

    fn charge_node<E: de::Error>(&mut self) -> Result<(), E> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > self.limits.max_nodes {
            return Err(E::custom(format!(
                "JSON node count exceeds limit ({})",
                self.limits.max_nodes
            )));
        }
        Ok(())
    }

    fn check_string_len<E: de::Error>(&self, len: usize) -> Result<(), E> {
        if len > self.limits.max_string_bytes {
            return Err(E::custom(format!(
                "JSON string length exceeds limit ({} bytes)",
                self.limits.max_string_bytes
            )));
        }
        Ok(())
    }

    fn enter_depth<E: de::Error>(&mut self) -> Result<(), E> {
        self.depth = self.depth.saturating_add(1);
        if self.depth > self.limits.max_depth {
            return Err(E::custom(format!(
                "JSON nesting depth exceeds limit ({})",
                self.limits.max_depth
            )));
        }
        Ok(())
    }

    fn exit_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
}

/// Streaming bounded `DeserializeSeed` constructing a `serde_json::Value` while enforcing
/// node-count, nesting-depth, and single-string-byte limits during deserialization.
pub struct BoundedJsonValue<'a> {
    state: &'a mut JsonParseState,
}

struct BoundedJsonKey<'a> {
    state: &'a mut JsonParseState,
}

impl<'de> DeserializeSeed<'de> for BoundedJsonKey<'_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct KeyVisitor<'a>(&'a mut JsonParseState);

        impl Visitor<'_> for KeyVisitor<'_> {
            type Value = String;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key string")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                self.0.charge_node()?;
                self.0.check_string_len(v.len())?;
                Ok(v.to_owned())
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                self.0.charge_node()?;
                self.0.check_string_len(v.len())?;
                Ok(v)
            }
        }

        deserializer.deserialize_string(KeyVisitor(self.state))
    }
}

impl<'de> DeserializeSeed<'de> for BoundedJsonValue<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BoundedJsonValue<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid bounded JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        self.state.check_string_len(v.len())?;
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        self.state.check_string_len(v.len())?;
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge_node()?;
        Ok(Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge_node()?;
        self.state.enter_depth()?;
        let mut out = Vec::new();
        while let Some(elem) = seq.next_element_seed(BoundedJsonValue {
            state: &mut *self.state,
        })? {
            out.push(elem);
        }
        self.state.exit_depth();
        Ok(Value::Array(out))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge_node()?;
        self.state.enter_depth()?;
        let mut out = serde_json::Map::new();
        while let Some(key) = map.next_key_seed(BoundedJsonKey {
            state: &mut *self.state,
        })? {
            let val = map.next_value_seed(BoundedJsonValue {
                state: &mut *self.state,
            })?;
            out.insert(key, val);
        }
        self.state.exit_depth();
        Ok(Value::Object(out))
    }
}

/// Parse a JSON byte slice into a `serde_json::Value` using streaming [`BoundedJsonValue`] guards
/// bound to an existing shared [`JsonParseState`] budget.
fn parse_bounded_json_value_with_state(
    bytes: &[u8],
    state: &mut JsonParseState,
) -> Result<Value, ProjectError> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = BoundedJsonValue { state }
        .deserialize(&mut deserializer)
        .map_err(|e| ProjectError::Json(e.to_string()))?;
    deserializer
        .end()
        .map_err(|e| ProjectError::Json(e.to_string()))?;
    Ok(value)
}

/// Parse a JSON byte slice into a `serde_json::Value` using streaming [`BoundedJsonValue`] guards.
pub fn parse_bounded_json_value(
    bytes: &[u8],
    limits: JsonParseLimits,
) -> Result<Value, ProjectError> {
    let mut state = JsonParseState::new(limits);
    parse_bounded_json_value_with_state(bytes, &mut state)
}

/// Canonical 8 built-in starting-point identifiers in curated gallery order.
pub const BUILTIN_STARTING_POINT_IDS: [&str; 8] = [
    "small-mol-ethyl-2-acetoxybenzoate",
    "small-mol-aspirin-1h-13c",
    "small-mol-ibuprofen-chiral",
    "protein-ubiquitin-backbone",
    "protein-gb1-idp-hn",
    "dynamics-t1-t2-hetnoe",
    "dosy-mixture-2comp",
    "blank-small-molecule",
];

const MANIFEST_ENTRY_PATH: &str = "manifest.json";
const SESSION_ENTRY_PATH: &str = "session.json";
const MOLECULE_ENTRY_PATH: &str = "molecule.json";
const PROVENANCE_ENTRY_PATH: &str = "provenance.json";

/// Error returned by project serialization, inspection, sharing, and validation operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectError {
    Archive(ArchiveError),
    Json(String),
    UnsupportedSchemaVersion(u32),
    InvalidSession(String),
    IntegrityMismatch {
        spectrum_id: String,
        expected: String,
        actual: String,
    },
    MissingInlineData(String),
    InvalidDimensions {
        spectrum_id: String,
        dims: Vec<usize>,
        actual_len: usize,
    },
    StartingPointNotFound(String),
    ShareFragmentInvalid(String),
    ShareFragmentTooLarge {
        len: usize,
        max: usize,
    },
    ShareFragmentBomb {
        compressed: usize,
        uncompressed: usize,
    },
    InvalidRemoteUrl(String),
    Io(String),
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Archive(e) => write!(f, "{e}"),
            Self::Json(msg) => write!(f, "project JSON error: {msg}"),
            Self::UnsupportedSchemaVersion(v) => {
                write!(
                    f,
                    "unsupported project schema_version {v} (expected {PROJECT_SCHEMA_VERSION})"
                )
            }
            Self::InvalidSession(msg) => write!(f, "invalid workbench session: {msg}"),
            Self::IntegrityMismatch {
                spectrum_id,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 mismatch for spectrum {spectrum_id:?}: expected {expected}, got {actual}"
            ),
            Self::MissingInlineData(id) => {
                write!(
                    f,
                    "spectrum {id:?} requires embedded data, but no inline array is attached"
                )
            }
            Self::InvalidDimensions {
                spectrum_id,
                dims,
                actual_len,
            } => write!(
                f,
                "spectrum {spectrum_id:?} dimensions {dims:?} do not match array length {actual_len}"
            ),
            Self::StartingPointNotFound(id) => write!(f, "unknown built-in starting point: {id:?}"),
            Self::ShareFragmentInvalid(msg) => write!(f, "invalid share fragment: {msg}"),
            Self::ShareFragmentTooLarge { len, max } => write!(
                f,
                "share fragment length {len} bytes exceeds hard limit {max} bytes"
            ),
            Self::ShareFragmentBomb {
                compressed,
                uncompressed,
            } => write!(
                f,
                "share fragment rejected as decompression bomb ({compressed} -> {uncompressed} bytes)"
            ),
            Self::InvalidRemoteUrl(msg) => write!(f, "rejected remote project URL: {msg}"),
            Self::Io(msg) => write!(f, "project file I/O error: {msg}"),
        }
    }
}

impl std::error::Error for ProjectError {}

impl From<ArchiveError> for ProjectError {
    fn from(err: ArchiveError) -> Self {
        Self::Archive(err)
    }
}

/// Classification of a `.ferric` / `.ferric-template` document.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectKind {
    #[default]
    Project,
    Template,
    StartingPoint,
}

/// Project-level or per-spectrum storage policy when packing a `.ferric` archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StorageMode {
    /// Embed arrays up to `max_embed_bytes` (default `25_000_000`); link larger arrays.
    AutoHybrid { max_embed_bytes: u64 },
    /// Embed all spectrum arrays inside the archive.
    Embedded,
    /// Never embed bulk arrays; store relative links and SHA-256 verification digests.
    Linked,
    /// Compact shareable mode: keep recipes (`RegenerateFromRecipe`) and strip bulk arrays.
    Compact,
}

impl Default for StorageMode {
    fn default() -> Self {
        Self::AutoHybrid {
            max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
        }
    }
}

/// In-memory numeric payload attached to a [`SpectrumAsset`] during packing/loading.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl ArrayData {
    /// Number of scalar elements.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Return `true` when the array contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Raw uncompressed byte length in little-endian IEEE-754 layout.
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::F32(v) => (v.len() as u64) * 4,
            Self::F64(v) => (v.len() as u64) * 8,
        }
    }

    /// Compute canonical FIPS 180-4 SHA-256 hex digest of the raw little-endian bytes.
    pub fn sha256_hex(&self) -> String {
        let mut hasher = StreamingSha256::new();
        let mut buf = [0u8; 1024];
        match self {
            Self::F32(v) => {
                for chunk in v.chunks(buf.len() / 4) {
                    let mut off = 0;
                    for &x in chunk {
                        buf[off..off + 4].copy_from_slice(&x.to_le_bytes());
                        off += 4;
                    }
                    hasher.update(&buf[..off]);
                }
            }
            Self::F64(v) => {
                for chunk in v.chunks(buf.len() / 8) {
                    let mut off = 0;
                    for &x in chunk {
                        buf[off..off + 8].copy_from_slice(&x.to_le_bytes());
                        off += 8;
                    }
                    hasher.update(&buf[..off]);
                }
            }
        }
        hasher.finalize_hex()
    }

    fn default_codec(&self) -> ArrayCodec {
        match self {
            Self::F32(_) => ArrayCodec::ShuffleDeltaDeflateF32,
            Self::F64(_) => ArrayCodec::ShuffleDeltaDeflateF64,
        }
    }
}

/// Deterministic recipe describing how to regenerate a synthetic or simulated spectrum.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegenerateRecipe {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    pub params: Value,
}

/// Persistence backing descriptor for a [`SpectrumAsset`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetStorage {
    Embedded {
        archive_path: String,
        codec: ArrayCodec,
        dims: Vec<usize>,
        byte_len: u64,
    },
    Linked {
        relative_path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        original_path_hint: Option<String>,
        expected_sha256: String,
    },
    RegenerateFromRecipe {
        recipe: RegenerateRecipe,
    },
}

/// Metadata (and optional in-memory array data) for one spectrum referenced by a project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpectrumAsset {
    pub id: String,
    pub title: String,
    pub experiment: String,
    pub dims: Vec<usize>,
    pub sha256: String,
    pub storage: AssetStorage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_override: Option<StorageMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec_override: Option<ArrayCodec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(skip)]
    pub inline_data: Option<ArrayData>,
}

/// Serializable audit-trail entry recording project creation, edits, imports, or processing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceEvent {
    pub timestamp_utc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    pub action: String,
    #[serde(default)]
    pub input_sha256: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    pub tool_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Lightweight manifest entry (`manifest.json`) readable without decoding bulk spectra.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub schema_version: u32,
    pub project_id: String,
    pub title: String,
    pub description: String,
    pub authors: Vec<String>,
    pub tags: Vec<String>,
    pub created_utc: String,
    pub updated_utc: String,
    pub ferric_version: String,
    pub kind: ProjectKind,
    pub storage_mode: StorageMode,
    pub spectra_count: usize,
    pub total_embedded_bytes: u64,
    pub has_small_molecule: bool,
    pub sequence_len: usize,
    pub peak_count: usize,
    pub assignment_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub private_notes: Option<String>,
    pub spectra: Vec<SpectrumAsset>,
    pub provenance: Vec<ProvenanceEvent>,
}

/// Complete portable FERRIC project model (`schema_version = 1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FerricProject {
    pub schema_version: u32,
    pub project_id: String,
    pub title: String,
    pub description: String,
    pub authors: Vec<String>,
    pub tags: Vec<String>,
    pub created_utc: String,
    pub updated_utc: String,
    pub ferric_version: String,
    pub kind: ProjectKind,
    pub storage_mode: StorageMode,
    pub manifest: ProjectManifest,
    pub session: WorkbenchSessionState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub small_molecule: Option<Value>,
    pub spectra: Vec<SpectrumAsset>,
    pub provenance: Vec<ProvenanceEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub private_notes: Option<String>,
}

impl FerricProject {
    /// Construct a new empty project initialized with `schema_version = 1` and current `VERSION`.
    pub fn new(
        project_id: impl Into<String>,
        title: impl Into<String>,
        session: WorkbenchSessionState,
    ) -> Self {
        let mut proj = Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            project_id: project_id.into(),
            title: title.into(),
            description: String::new(),
            authors: Vec::new(),
            tags: Vec::new(),
            created_utc: String::new(),
            updated_utc: String::new(),
            ferric_version: crate::VERSION.to_string(),
            kind: ProjectKind::Project,
            storage_mode: StorageMode::default(),
            manifest: ProjectManifest {
                schema_version: PROJECT_SCHEMA_VERSION,
                project_id: String::new(),
                title: String::new(),
                description: String::new(),
                authors: Vec::new(),
                tags: Vec::new(),
                created_utc: String::new(),
                updated_utc: String::new(),
                ferric_version: crate::VERSION.to_string(),
                kind: ProjectKind::Project,
                storage_mode: StorageMode::default(),
                spectra_count: 0,
                total_embedded_bytes: 0,
                has_small_molecule: false,
                sequence_len: 0,
                peak_count: 0,
                assignment_count: 0,
                private_notes: None,
                spectra: Vec::new(),
                provenance: Vec::new(),
            },
            session,
            small_molecule: None,
            spectra: Vec::new(),
            provenance: Vec::new(),
            private_notes: None,
        };
        proj.sync_manifest();
        proj
    }

    /// Recompute `self.manifest` from the current project metadata, session summary, and spectra.
    pub fn sync_manifest(&mut self) {
        let total_embedded_bytes: u64 = self
            .spectra
            .iter()
            .filter_map(|s| match &s.storage {
                AssetStorage::Embedded { byte_len, .. } => Some(*byte_len),
                _ => None,
            })
            .sum();
        let spectra_meta: Vec<SpectrumAsset> = self
            .spectra
            .iter()
            .map(|s| {
                let mut cloned = s.clone();
                cloned.inline_data = None;
                cloned
            })
            .collect();
        self.manifest = ProjectManifest {
            schema_version: self.schema_version,
            project_id: self.project_id.clone(),
            title: self.title.clone(),
            description: self.description.clone(),
            authors: self.authors.clone(),
            tags: self.tags.clone(),
            created_utc: self.created_utc.clone(),
            updated_utc: self.updated_utc.clone(),
            ferric_version: self.ferric_version.clone(),
            kind: self.kind,
            storage_mode: self.storage_mode,
            spectra_count: self.spectra.len(),
            total_embedded_bytes,
            has_small_molecule: self.small_molecule.is_some(),
            sequence_len: self.session.sequence.len(),
            peak_count: self.session.peaks.len(),
            assignment_count: self.session.assignments.len(),
            private_notes: self.private_notes.clone(),
            spectra: spectra_meta,
            provenance: self.provenance.clone(),
        };
    }

    /// Return a sanitized copy suitable for blind peer review or public link sharing.
    pub fn sanitize_for_sharing(&self, opts: SanitizeOptions) -> Self {
        let mut out = self.clone();
        if opts.strip_absolute_paths {
            out.project_id = scrub_path_tokens(&out.project_id);
            out.title = scrub_path_tokens(&out.title);
            out.description = scrub_path_tokens(&out.description);
            out.authors = out.authors.iter().map(|a| scrub_path_tokens(a)).collect();
            out.tags = out.tags.iter().map(|t| scrub_path_tokens(t)).collect();
            out.session.protein_name = scrub_path_tokens(&out.session.protein_name);
            out.session.chain_code = scrub_path_tokens(&out.session.chain_code);
            out.session.load_warnings = out
                .session
                .load_warnings
                .iter()
                .map(|w| scrub_path_tokens(w))
                .collect();
            let old_recipes = std::mem::take(&mut out.session.processing_recipes);
            for (k, mut recipe) in old_recipes {
                let mut clean_k = scrub_path_tokens(&k);
                if clean_k != k {
                    let base = clean_k.clone();
                    let mut n = 2usize;
                    while out.session.processing_recipes.contains_key(&clean_k) {
                        clean_k = format!("{base}#{n}");
                        n += 1;
                    }
                }
                if let Some(ref mut audit) = recipe.axis_rescue_audit {
                    audit.experiment = scrub_path_tokens(&audit.experiment);
                }
                if let Some(ref mut warn) = recipe.truncated_fid_warning {
                    *warn = scrub_path_tokens(warn);
                }
                out.session.processing_recipes.insert(clean_k, recipe);
            }
            if let Some(ref mut mol) = out.small_molecule {
                scrub_json_paths(mol, opts.strip_private_notes);
            }
            if let Some(ref mut pnotes) = out.private_notes {
                *pnotes = scrub_path_tokens(pnotes);
            }
            for (idx, spec) in out.spectra.iter_mut().enumerate() {
                if contains_path_or_private_tag(&spec.id) {
                    spec.id = format!("spectrum_{idx}");
                }
                let scrubbed_title = scrub_path_tokens(&spec.title);
                spec.title = if has_private_marker(&scrubbed_title) {
                    "[redacted-title]".to_string()
                } else {
                    scrubbed_title
                };
                spec.experiment = scrub_path_tokens(&spec.experiment);
                match spec.storage {
                    AssetStorage::Linked {
                        ref mut relative_path,
                        ref mut original_path_hint,
                        ..
                    } => {
                        *original_path_hint = None;
                        *relative_path = sanitize_relative_path(relative_path);
                    }
                    AssetStorage::RegenerateFromRecipe { ref mut recipe } => {
                        if let Some(ref mut src) = recipe.source_ref {
                            *src = scrub_path_tokens(src);
                        }
                        scrub_json_paths(&mut recipe.params, opts.strip_private_notes);
                    }
                    AssetStorage::Embedded { .. } => {}
                }
                if let Some(ref mut notes) = spec.notes {
                    *notes = scrub_path_tokens(notes);
                }
            }
            for ev in &mut out.provenance {
                if let Some(ref mut actor) = ev.actor {
                    *actor = scrub_path_tokens(actor);
                }
                ev.action = scrub_path_tokens(&ev.action);
                ev.tool_version = scrub_path_tokens(&ev.tool_version);
                if let Some(ref mut note) = ev.note {
                    *note = scrub_path_tokens(note);
                }
            }
        }
        if opts.strip_authors {
            out.authors.clear();
            out.title = scrub_host_user_tokens(&out.title);
            out.session.protein_name = scrub_host_user_tokens(&out.session.protein_name);
            for spec in &mut out.spectra {
                spec.title = scrub_host_user_tokens(&spec.title);
            }
            for ev in &mut out.provenance {
                ev.actor = None;
                ev.action = scrub_host_user_tokens(&ev.action);
                if let Some(ref mut note) = ev.note {
                    *note = scrub_host_user_tokens(note);
                }
            }
        }
        if opts.strip_timestamps {
            out.created_utc.clear();
            out.updated_utc.clear();
            for ev in &mut out.provenance {
                ev.timestamp_utc.clear();
            }
        }
        if opts.strip_private_notes {
            out.private_notes = None;
            out.session.load_warnings.clear();
            out.tags.retain(|t| !has_private_marker(t));
            for recipe in out.session.processing_recipes.values_mut() {
                recipe.truncated_fid_warning = None;
            }
            if !opts.strip_absolute_paths {
                if let Some(ref mut mol) = out.small_molecule {
                    scrub_json_paths(mol, true);
                }
            }
            for spec in &mut out.spectra {
                spec.notes = None;
                if let AssetStorage::RegenerateFromRecipe { ref mut recipe } = spec.storage {
                    if !opts.strip_absolute_paths {
                        scrub_json_paths(&mut recipe.params, true);
                    }
                    if let Some(ref src) = recipe.source_ref {
                        if has_private_marker(src) {
                            recipe.source_ref = None;
                        }
                    }
                }
            }
            for ev in &mut out.provenance {
                ev.note = None;
            }
        }
        if opts.strip_title {
            out.project_id = "sanitized-project".to_string();
            out.title = "[redacted-title]".to_string();
            out.session.protein_name = "[redacted]".to_string();
            for (idx, spec) in out.spectra.iter_mut().enumerate() {
                if contains_path_or_private_tag(&spec.id) {
                    spec.id = format!("spectrum_{idx}");
                }
                spec.title = "[redacted-title]".to_string();
                if let AssetStorage::RegenerateFromRecipe { ref mut recipe } = spec.storage {
                    if let Some(ref src) = recipe.source_ref {
                        if !src.starts_with("synthetic://") {
                            recipe.source_ref = None;
                        }
                    }
                }
            }
        }
        out.sync_manifest();
        out
    }
}

/// Options controlling [`FerricProject::sanitize_for_sharing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SanitizeOptions {
    pub strip_absolute_paths: bool,
    pub strip_authors: bool,
    pub strip_timestamps: bool,
    pub strip_private_notes: bool,
    pub strip_title: bool,
}

impl Default for SanitizeOptions {
    fn default() -> Self {
        Self {
            strip_absolute_paths: true,
            strip_authors: true,
            strip_timestamps: true,
            strip_private_notes: true,
            strip_title: true,
        }
    }
}

// ============================================================================
// Pack / Unpack / Inspect (in-memory & native filesystem helpers)
// ============================================================================

/// Pack a [`FerricProject`] into a hardened `.ferric` / `.ferric-template` ZIP byte buffer.
pub fn save_project_bytes(project: &FerricProject) -> Result<Vec<u8>, ProjectError> {
    if project.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            project.schema_version,
        ));
    }
    project
        .session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;

    let zip_limits = ZipLimits::default();
    let json_limit = zip_limits
        .max_entry_bytes
        .min(DEFAULT_MAX_JSON_ENTRY_BYTES as u64);
    let session_json_limit = zip_limits
        .max_entry_bytes
        .min(DEFAULT_MAX_SESSION_JSON_BYTES as u64);
    let mut entry_count: usize = 1; // mimetype
    let mut total_uncompressed: u64 = match project.kind {
        ProjectKind::Template => FERRIC_TEMPLATE_MIME.len() as u64,
        ProjectKind::Project | ProjectKind::StartingPoint => FERRIC_PROJECT_MIME.len() as u64,
    };
    let charge_save_budget =
        |entries: &mut usize, total: &mut u64, amount: u64| -> Result<(), ProjectError> {
            *entries = entries.saturating_add(1);
            if *entries > zip_limits.max_entries {
                return Err(ProjectError::Archive(ArchiveError::TooManyEntries {
                    count: *entries,
                    max: zip_limits.max_entries,
                }));
            }
            let next = total.checked_add(amount).ok_or(ProjectError::Archive(
                ArchiveError::TotalTooLarge {
                    size: u64::MAX,
                    limit: zip_limits.max_total_bytes,
                },
            ))?;
            if next > zip_limits.max_total_bytes {
                return Err(ProjectError::Archive(ArchiveError::TotalTooLarge {
                    size: next,
                    limit: zip_limits.max_total_bytes,
                }));
            }
            *total = next;
            Ok(())
        };

    let mut writer = match project.kind {
        ProjectKind::Template => ZipWriter::new_ferric_template()?,
        ProjectKind::Project | ProjectKind::StartingPoint => ZipWriter::new_ferric_project()?,
    };
    let mut packed = project.clone();
    packed.spectra.clear();

    for (idx, orig_spec) in project.spectra.iter().enumerate() {
        let mut spec = orig_spec.clone();
        let eff_mode = spec.storage_override.unwrap_or(project.storage_mode);
        let safe_id = sanitize_archive_slug(&spec.id);

        match (eff_mode, spec.inline_data.take()) {
            (StorageMode::Compact, maybe_data) => {
                let was_embedded = matches!(spec.storage, AssetStorage::Embedded { .. });
                if let Some(data) = maybe_data {
                    let digest = data.sha256_hex();
                    spec.sha256 = digest.clone();
                    if spec.dims.is_empty() {
                        spec.dims = vec![data.len()];
                    }
                    if !matches!(spec.storage, AssetStorage::RegenerateFromRecipe { .. }) {
                        let (rel, hint) = existing_link_fields(&spec.storage, &safe_id);
                        spec.storage = AssetStorage::Linked {
                            relative_path: rel,
                            original_path_hint: hint,
                            expected_sha256: digest,
                        };
                        if was_embedded {
                            mark_compact_stripped_note(&mut spec.notes);
                        }
                    }
                } else if was_embedded {
                    let (rel, hint) = existing_link_fields(&spec.storage, &safe_id);
                    spec.storage = AssetStorage::Linked {
                        relative_path: rel,
                        original_path_hint: hint,
                        expected_sha256: spec.sha256.clone(),
                    };
                    mark_compact_stripped_note(&mut spec.notes);
                }
            }
            (StorageMode::Linked, maybe_data) => match &spec.storage {
                AssetStorage::RegenerateFromRecipe { .. } => {
                    if let Some(data) = maybe_data {
                        spec.sha256 = data.sha256_hex();
                        if spec.dims.is_empty() {
                            spec.dims = vec![data.len()];
                        }
                    }
                    // Preserve recipe spectra verbatim in Linked mode (same as Compact).
                }
                AssetStorage::Linked {
                    relative_path,
                    original_path_hint,
                    ..
                } => {
                    let rel = relative_path.clone();
                    let hint = original_path_hint.clone();
                    let digest = if let Some(data) = maybe_data {
                        if spec.dims.is_empty() {
                            spec.dims = vec![data.len()];
                        }
                        data.sha256_hex()
                    } else {
                        spec.sha256.clone()
                    };
                    spec.sha256 = digest.clone();
                    spec.storage = AssetStorage::Linked {
                        relative_path: rel,
                        original_path_hint: hint,
                        expected_sha256: digest,
                    };
                }
                AssetStorage::Embedded { .. } => {
                    return Err(ProjectError::Io(format!(
                        "spectrum {:?} is embedded without a backing file path on disk and cannot be packed in linked mode; use --mode embedded or --mode auto-hybrid",
                        spec.id
                    )));
                }
            },
            (StorageMode::Embedded, Some(data)) => {
                let entry_path = format!("spectra/{idx:03}_{safe_id}.bin");
                embed_spectrum_data(&mut writer, &mut spec, &entry_path, &data, &zip_limits)?;
                charge_save_budget(&mut entry_count, &mut total_uncompressed, data.byte_len())?;
            }
            (StorageMode::Embedded, None) => {
                if matches!(spec.storage, AssetStorage::RegenerateFromRecipe { .. }) {
                    // Pure recipe spectrum stays compact when no raw array is attached.
                } else {
                    return Err(ProjectError::MissingInlineData(spec.id.clone()));
                }
            }
            (StorageMode::AutoHybrid { max_embed_bytes }, Some(data)) => {
                let raw_len = data.byte_len();
                if raw_len <= max_embed_bytes {
                    let entry_path = format!("spectra/{idx:03}_{safe_id}.bin");
                    embed_spectrum_data(&mut writer, &mut spec, &entry_path, &data, &zip_limits)?;
                    charge_save_budget(&mut entry_count, &mut total_uncompressed, raw_len)?;
                } else {
                    let digest = data.sha256_hex();
                    spec.sha256 = digest.clone();
                    if spec.dims.is_empty() {
                        spec.dims = vec![data.len()];
                    }
                    let (rel, hint) = existing_link_fields(&spec.storage, &safe_id);
                    spec.storage = AssetStorage::Linked {
                        relative_path: rel,
                        original_path_hint: hint,
                        expected_sha256: digest,
                    };
                }
            }
            (StorageMode::AutoHybrid { .. }, None) => {
                if matches!(spec.storage, AssetStorage::Embedded { .. }) {
                    return Err(ProjectError::MissingInlineData(spec.id.clone()));
                }
            }
        }

        packed.spectra.push(spec);
    }

    packed.sync_manifest();
    let manifest_json =
        serde_json::to_vec(&packed.manifest).map_err(|e| ProjectError::Json(e.to_string()))?;
    if manifest_json.len() as u64 > json_limit {
        return Err(ProjectError::Archive(ArchiveError::EntryTooLarge {
            name: MANIFEST_ENTRY_PATH.to_string(),
            size: manifest_json.len() as u64,
            limit: json_limit,
        }));
    }
    charge_save_budget(
        &mut entry_count,
        &mut total_uncompressed,
        manifest_json.len() as u64,
    )?;

    let session_json =
        serde_json::to_vec(&packed.session).map_err(|e| ProjectError::Json(e.to_string()))?;
    if session_json.len() as u64 > session_json_limit {
        return Err(ProjectError::Archive(ArchiveError::EntryTooLarge {
            name: SESSION_ENTRY_PATH.to_string(),
            size: session_json.len() as u64,
            limit: session_json_limit,
        }));
    }
    charge_save_budget(
        &mut entry_count,
        &mut total_uncompressed,
        session_json.len() as u64,
    )?;

    let mol_json = if let Some(ref mol) = packed.small_molecule {
        let bytes = serde_json::to_vec(mol).map_err(|e| ProjectError::Json(e.to_string()))?;
        if bytes.len() as u64 > json_limit {
            return Err(ProjectError::Archive(ArchiveError::EntryTooLarge {
                name: MOLECULE_ENTRY_PATH.to_string(),
                size: bytes.len() as u64,
                limit: json_limit,
            }));
        }
        charge_save_budget(
            &mut entry_count,
            &mut total_uncompressed,
            bytes.len() as u64,
        )?;
        Some(bytes)
    } else {
        None
    };

    // Enforce the exact same shared untyped JSON node/depth/string budget as load_project_bytes.
    let mut json_state = JsonParseState::new(JsonParseLimits::default());
    let _ = parse_bounded_json_value_with_state(&manifest_json, &mut json_state)?;
    if let Some(ref bytes) = mol_json {
        let _ = parse_bounded_json_value_with_state(bytes, &mut json_state)?;
    }

    add_deflated_safe(
        &mut writer,
        MANIFEST_ENTRY_PATH,
        &manifest_json,
        6,
        &zip_limits,
    )?;
    add_deflated_safe(
        &mut writer,
        SESSION_ENTRY_PATH,
        &session_json,
        6,
        &zip_limits,
    )?;
    if let Some(ref bytes) = mol_json {
        add_deflated_safe(&mut writer, MOLECULE_ENTRY_PATH, bytes, 6, &zip_limits)?;
    }

    let bytes = writer.finish()?;

    // Structural parity guard: ensure saved bytes always pass the exact archive, bomb-ratio,
    // and JSON cap checks enforced by `load_project_bytes`.
    let verify_archive = ZipArchive::open_with_limits(&bytes, zip_limits)?;
    verify_archive.verify_mimetype_first_any(&[FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME])?;
    check_json_entries_declared_cap(&verify_archive, json_limit, session_json_limit)?;
    for entry in verify_archive.entries() {
        if entry.method == 8 {
            check_bomb_ratio(
                &entry.name,
                entry.compressed_size,
                entry.uncompressed_size,
                &zip_limits,
            )?;
        }
    }
    for spec in &packed.spectra {
        if let AssetStorage::Embedded {
            ref archive_path,
            codec,
            byte_len,
            ..
        } = spec.storage
        {
            if matches!(
                codec,
                ArrayCodec::ShuffleDeltaDeflateF32
                    | ArrayCodec::ShuffleDeltaDeflateF64
                    | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. }
            ) {
                let meta = verify_archive
                    .entry_meta(archive_path)
                    .ok_or_else(|| ArchiveError::EntryNotFound(archive_path.clone()))?;
                check_bomb_ratio(archive_path, meta.uncompressed_size, byte_len, &zip_limits)?;
            }
        }
    }

    Ok(bytes)
}

/// Read only `manifest.json` from a `.ferric` archive without decoding session or bulk spectra.
pub fn inspect_project_bytes(bytes: &[u8]) -> Result<ProjectManifest, ProjectError> {
    inspect_project_bytes_with_limits(bytes, ZipLimits::default())
}

fn is_json_archive_entry(name: &str) -> bool {
    fold_archive_entry_key(name).ends_with(".json")
}

fn check_json_entries_declared_cap(
    archive: &ZipArchive<'_>,
    json_limit: u64,
    session_json_limit: u64,
) -> Result<(), ProjectError> {
    for entry in archive.entries() {
        if is_json_archive_entry(&entry.name) {
            let cap = if entry.name == SESSION_ENTRY_PATH {
                session_json_limit
            } else {
                json_limit
            };
            if entry.uncompressed_size > cap {
                return Err(ProjectError::Archive(ArchiveError::EntryTooLarge {
                    name: entry.name.clone(),
                    size: entry.uncompressed_size,
                    limit: cap,
                }));
            }
        }
    }
    Ok(())
}

/// Read only `manifest.json` using explicit [`ZipLimits`].
pub fn inspect_project_bytes_with_limits(
    bytes: &[u8],
    limits: ZipLimits,
) -> Result<ProjectManifest, ProjectError> {
    let archive = ZipArchive::open_with_limits(bytes, limits)?;
    archive.verify_mimetype_first_any(&[FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME])?;
    let json_limit = limits
        .max_entry_bytes
        .min(DEFAULT_MAX_JSON_ENTRY_BYTES as u64);
    let session_json_limit = limits
        .max_entry_bytes
        .min(DEFAULT_MAX_SESSION_JSON_BYTES as u64);
    check_json_entries_declared_cap(&archive, json_limit, session_json_limit)?;
    let mut json_state = JsonParseState::new(JsonParseLimits::default());
    let manifest_bytes = archive.read_entry_with_limit(MANIFEST_ENTRY_PATH, json_limit)?;
    let manifest_val = parse_bounded_json_value_with_state(&manifest_bytes, &mut json_state)?;
    drop(manifest_bytes);
    let manifest: ProjectManifest =
        serde_json::from_value(manifest_val).map_err(|e| ProjectError::Json(e.to_string()))?;
    if manifest.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            manifest.schema_version,
        ));
    }
    Ok(manifest)
}

/// Load and integrity-verify a full [`FerricProject`] (including embedded arrays) from bytes.
pub fn load_project_bytes(bytes: &[u8]) -> Result<FerricProject, ProjectError> {
    load_project_bytes_with_limits(bytes, ZipLimits::default())
}

/// Load and integrity-verify a full [`FerricProject`] using explicit [`ZipLimits`].
pub fn load_project_bytes_with_limits(
    bytes: &[u8],
    limits: ZipLimits,
) -> Result<FerricProject, ProjectError> {
    let archive = ZipArchive::open_with_limits(bytes, limits)?;
    archive.verify_mimetype_first_any(&[FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME])?;
    let json_limit = limits
        .max_entry_bytes
        .min(DEFAULT_MAX_JSON_ENTRY_BYTES as u64);
    let session_json_limit = limits
        .max_entry_bytes
        .min(DEFAULT_MAX_SESSION_JSON_BYTES as u64);
    check_json_entries_declared_cap(&archive, json_limit, session_json_limit)?;

    // Shared total decoded-byte budget across ALL ZIP entries + decoded spectrum arrays combined.
    let mut decoded_total: u64 = 0;
    let charge_budget = |total: &mut u64, amount: u64| -> Result<(), ProjectError> {
        let next = total.checked_add(amount).ok_or(ProjectError::Archive(
            ArchiveError::TotalTooLarge {
                size: u64::MAX,
                limit: limits.max_total_bytes,
            },
        ))?;
        if next > limits.max_total_bytes {
            return Err(ProjectError::Archive(ArchiveError::TotalTooLarge {
                size: next,
                limit: limits.max_total_bytes,
            }));
        }
        *total = next;
        Ok(())
    };

    // One shared JSON node/depth/string budget across ALL untyped JSON archive entries combined.
    let mut json_state = JsonParseState::new(JsonParseLimits::default());

    let manifest_bytes = archive.read_entry_with_limit(MANIFEST_ENTRY_PATH, json_limit)?;
    charge_budget(&mut decoded_total, manifest_bytes.len() as u64)?;
    let manifest_val = parse_bounded_json_value_with_state(&manifest_bytes, &mut json_state)?;
    drop(manifest_bytes);
    let manifest: ProjectManifest =
        serde_json::from_value(manifest_val).map_err(|e| ProjectError::Json(e.to_string()))?;
    if manifest.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            manifest.schema_version,
        ));
    }

    // Deserialize `session.json` directly into typed `WorkbenchSessionState` so large typed
    // peak lists do not consume the untyped JSON node budget; enforce structural caps afterwards.
    let session_bytes = archive.read_entry_with_limit(SESSION_ENTRY_PATH, session_json_limit)?;
    charge_budget(&mut decoded_total, session_bytes.len() as u64)?;
    let session: WorkbenchSessionState =
        serde_json::from_slice(&session_bytes).map_err(|e| ProjectError::Json(e.to_string()))?;
    drop(session_bytes);
    session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;

    let small_molecule = if archive.contains(MOLECULE_ENTRY_PATH) {
        let mol_bytes = archive.read_entry_with_limit(MOLECULE_ENTRY_PATH, json_limit)?;
        charge_budget(&mut decoded_total, mol_bytes.len() as u64)?;
        let mol = parse_bounded_json_value_with_state(&mol_bytes, &mut json_state)?;
        drop(mol_bytes);
        Some(mol)
    } else {
        None
    };

    if archive.contains(PROVENANCE_ENTRY_PATH) {
        let prov_bytes = archive.read_entry_with_limit(PROVENANCE_ENTRY_PATH, json_limit)?;
        charge_budget(&mut decoded_total, prov_bytes.len() as u64)?;
        let _prov = parse_bounded_json_value_with_state(&prov_bytes, &mut json_state)?;
        drop(prov_bytes);
    }

    let mut spectra = manifest.spectra.clone();

    // Reject duplicate archive_path entries (folded) and validate dimensions before decoding any array.
    let mut seen_archive_paths: BTreeSet<String> = BTreeSet::new();
    let mut embedded_exact_names: BTreeSet<String> = BTreeSet::new();
    let mut planned_bytes: Vec<Option<(usize, u64)>> = Vec::with_capacity(spectra.len());
    for spec in &spectra {
        if let AssetStorage::Embedded {
            ref archive_path,
            codec,
            ref dims,
            byte_len,
        } = spec.storage
        {
            validate_zip_entry_path(archive_path)?;
            let folded = fold_archive_entry_key(archive_path);
            if !seen_archive_paths.insert(folded) {
                return Err(ProjectError::Archive(ArchiveError::DuplicateEntry(
                    archive_path.clone(),
                )));
            }
            embedded_exact_names.insert(archive_path.clone());
            let expected_elems =
                checked_dims_product(dims).ok_or_else(|| ProjectError::InvalidDimensions {
                    spectrum_id: spec.id.clone(),
                    dims: dims.clone(),
                    actual_len: 0,
                })?;
            let expected_bytes = (expected_elems as u64)
                .checked_mul(codec.element_bytes() as u64)
                .ok_or_else(|| ProjectError::InvalidDimensions {
                    spectrum_id: spec.id.clone(),
                    dims: dims.clone(),
                    actual_len: expected_elems,
                })?;
            if expected_bytes > limits.max_entry_bytes {
                return Err(ProjectError::Archive(ArchiveError::EntryTooLarge {
                    name: archive_path.clone(),
                    size: expected_bytes,
                    limit: limits.max_entry_bytes,
                }));
            }
            if expected_bytes != byte_len {
                return Err(ProjectError::Archive(ArchiveError::SizeMismatch {
                    name: archive_path.clone(),
                    expected: byte_len,
                    actual: expected_bytes,
                }));
            }
            planned_bytes.push(Some((expected_elems, expected_bytes)));
        } else {
            planned_bytes.push(None);
        }
    }

    for entry in archive.entries() {
        if entry.name == MANIFEST_ENTRY_PATH
            || entry.name == SESSION_ENTRY_PATH
            || entry.name == MOLECULE_ENTRY_PATH
            || entry.name == PROVENANCE_ENTRY_PATH
            || embedded_exact_names.contains(&entry.name)
        {
            continue;
        }
        charge_budget(&mut decoded_total, entry.uncompressed_size)?;
    }

    for (spec, plan) in spectra.iter_mut().zip(planned_bytes) {
        if let (
            AssetStorage::Embedded {
                ref archive_path,
                codec,
                ..
            },
            Some((expected_elems, expected_bytes)),
        ) = (&spec.storage, plan)
        {
            let meta = archive
                .entry_meta(archive_path)
                .ok_or_else(|| ArchiveError::EntryNotFound(archive_path.clone()))?;
            let remaining_budget = limits.max_total_bytes.saturating_sub(decoded_total);
            let spec_charge = meta.uncompressed_size.max(expected_bytes);
            if spec_charge > remaining_budget {
                return Err(ProjectError::Archive(ArchiveError::TotalTooLarge {
                    size: decoded_total.saturating_add(spec_charge),
                    limit: limits.max_total_bytes,
                }));
            }
            let decode_limits = ZipLimits {
                max_entry_bytes: limits.max_entry_bytes.min(remaining_budget),
                ..limits
            };
            let data = {
                let encoded = archive.read_entry_with_limit(archive_path, remaining_budget)?;
                match codec {
                    ArrayCodec::RawF32Le
                    | ArrayCodec::ShuffleDeltaDeflateF32
                    | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
                        ArrayData::F32(decode_f32_array_with_limits(
                            &encoded,
                            *codec,
                            expected_elems,
                            &decode_limits,
                        )?)
                    }
                    ArrayCodec::RawF64Le | ArrayCodec::ShuffleDeltaDeflateF64 => {
                        ArrayData::F64(decode_f64_array_with_limits(
                            &encoded,
                            *codec,
                            expected_elems,
                            &decode_limits,
                        )?)
                    }
                }
            };
            charge_budget(&mut decoded_total, spec_charge)?;
            let actual_sha = data.sha256_hex();
            if !spec.sha256.eq_ignore_ascii_case(&actual_sha) {
                return Err(ProjectError::IntegrityMismatch {
                    spectrum_id: spec.id.clone(),
                    expected: spec.sha256.clone(),
                    actual: actual_sha,
                });
            }
            spec.inline_data = Some(data);
        }
    }

    let mut project = FerricProject {
        schema_version: manifest.schema_version,
        project_id: manifest.project_id.clone(),
        title: manifest.title.clone(),
        description: manifest.description.clone(),
        authors: manifest.authors.clone(),
        tags: manifest.tags.clone(),
        created_utc: manifest.created_utc.clone(),
        updated_utc: manifest.updated_utc.clone(),
        ferric_version: manifest.ferric_version.clone(),
        kind: manifest.kind,
        storage_mode: manifest.storage_mode,
        manifest: manifest.clone(),
        session,
        small_molecule,
        spectra,
        provenance: manifest.provenance,
        private_notes: manifest.private_notes,
    };
    project.sync_manifest();
    Ok(project)
}

/// Atomically write a [`FerricProject`] to disk via sibling temp file + `sync_all` + `rename`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_project_file(path: &Path, project: &FerricProject) -> Result<(), ProjectError> {
    use std::io::Write;
    let bytes = save_project_bytes(project)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project.ferric");
    let tmp_path = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let write_res = (|| -> Result<(), std::io::Error> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProjectError::Io(err.to_string()));
    }
    Ok(())
}

/// Load and integrity-verify a [`FerricProject`] from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_project_file(path: &Path) -> Result<FerricProject, ProjectError> {
    let bytes = fs::read(path).map_err(|e| ProjectError::Io(e.to_string()))?;
    load_project_bytes(&bytes)
}

/// Inspect only `manifest.json` from a `.ferric` file on disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn inspect_project_file(path: &Path) -> Result<ProjectManifest, ProjectError> {
    let bytes = fs::read(path).map_err(|e| ProjectError::Io(e.to_string()))?;
    inspect_project_bytes(&bytes)
}

fn add_deflated_safe(
    writer: &mut ZipWriter,
    name: &str,
    data: &[u8],
    level: u32,
    limits: &ZipLimits,
) -> Result<(), ArchiveError> {
    let compressed = deflate_bytes(data, level)?;
    if check_bomb_ratio(name, compressed.len() as u64, data.len() as u64, limits).is_ok() {
        writer.add_predeflated(name, data, compressed)
    } else {
        writer.add_stored(name, data)
    }
}

fn embed_spectrum_data(
    writer: &mut ZipWriter,
    spec: &mut SpectrumAsset,
    entry_path: &str,
    data: &ArrayData,
    zip_limits: &ZipLimits,
) -> Result<(), ProjectError> {
    if spec.dims.is_empty() {
        spec.dims = vec![data.len()];
    } else {
        let prod =
            checked_dims_product(&spec.dims).ok_or_else(|| ProjectError::InvalidDimensions {
                spectrum_id: spec.id.clone(),
                dims: spec.dims.clone(),
                actual_len: data.len(),
            })?;
        if prod != data.len() {
            return Err(ProjectError::InvalidDimensions {
                spectrum_id: spec.id.clone(),
                dims: spec.dims.clone(),
                actual_len: data.len(),
            });
        }
    }
    let mut codec = spec.codec_override.unwrap_or_else(|| data.default_codec());
    let mut encoded = match data {
        ArrayData::F32(vals) => encode_f32_array(vals, codec)?,
        ArrayData::F64(vals) => encode_f64_array(vals, codec)?,
    };
    let is_compressed = matches!(
        codec,
        ArrayCodec::ShuffleDeltaDeflateF32
            | ArrayCodec::ShuffleDeltaDeflateF64
            | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. }
    );
    if is_compressed
        && check_bomb_ratio(
            entry_path,
            encoded.len() as u64,
            data.byte_len(),
            zip_limits,
        )
        .is_err()
    {
        // Highly compressible valid traces (e.g. all-zero, constant, zero-filled, or noise-free
        // synthetic Gaussians) fall back to raw uncompressed LE samples stored at 1.0x ratio so
        // `load_project_bytes` never rejects a legitimately saved archive as a compression bomb.
        codec = match data {
            ArrayData::F32(_) => ArrayCodec::RawF32Le,
            ArrayData::F64(_) => ArrayCodec::RawF64Le,
        };
        encoded = match data {
            ArrayData::F32(vals) => encode_f32_array(vals, codec)?,
            ArrayData::F64(vals) => encode_f64_array(vals, codec)?,
        };
    }
    let digest = match codec {
        ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
            // Digest matches the decoded payload stored in the archive so round-trip verification succeeds.
            let groomed = decode_f32_array(&encoded, codec, data.len())?;
            ArrayData::F32(groomed).sha256_hex()
        }
        _ => data.sha256_hex(),
    };
    // Already deflated or raw-fallback arrays are stored uncompressed inside the ZIP (1.0x ratio).
    writer.add_stored(entry_path, &encoded)?;
    spec.sha256 = digest;
    spec.storage = AssetStorage::Embedded {
        archive_path: entry_path.to_string(),
        codec,
        dims: spec.dims.clone(),
        byte_len: data.byte_len(),
    };
    Ok(())
}

fn checked_dims_product(dims: &[usize]) -> Option<usize> {
    if dims.is_empty() {
        return None;
    }
    let mut acc = 1usize;
    for &d in dims {
        acc = acc.checked_mul(d)?;
    }
    Some(acc)
}

fn mark_compact_stripped_note(notes: &mut Option<String>) {
    match notes {
        Some(existing) if existing.contains(COMPACT_STRIPPED_NOTE) => {}
        Some(existing) if !existing.trim().is_empty() => {
            existing.push_str("; ");
            existing.push_str(COMPACT_STRIPPED_NOTE);
        }
        _ => {
            *notes = Some(COMPACT_STRIPPED_NOTE.to_string());
        }
    }
}

fn existing_link_fields(storage: &AssetStorage, safe_id: &str) -> (String, Option<String>) {
    match storage {
        AssetStorage::Linked {
            relative_path,
            original_path_hint,
            ..
        } => (relative_path.clone(), original_path_hint.clone()),
        _ => (format!("{safe_id}.bin"), None),
    }
}

fn sanitize_archive_slug(id: &str) -> String {
    let mut slug = String::with_capacity(id.len().max(1));
    for ch in id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            slug.push(ch.to_ascii_lowercase());
        } else {
            slug.push('_');
        }
    }
    if slug.is_empty() {
        "spectrum".to_string()
    } else {
        slug
    }
}

fn sanitize_relative_path(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return "spectrum.bin".to_string();
    }
    let is_abs = trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.starts_with("~/")
        || trimmed.starts_with("~\\")
        || (trimmed.len() >= 2
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':');
    if is_abs || trimmed.contains("..") || trimmed.contains('\\') {
        let base = trimmed
            .rsplit(['/', '\\'])
            .find(|seg| !seg.is_empty() && *seg != "." && *seg != ".." && *seg != "~")
            .unwrap_or("spectrum.bin");
        return scrub_path_tokens(base);
    }
    let scrubbed = scrub_path_tokens(trimmed);
    if scrubbed == "[redacted-path]" {
        let base = trimmed
            .rsplit(['/', '\\'])
            .find(|seg| !seg.is_empty() && *seg != "." && *seg != ".." && *seg != "~")
            .unwrap_or("spectrum.bin");
        base.to_string()
    } else {
        scrubbed
    }
}

fn has_private_marker(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "private",
        "secret",
        "confidential",
        "unpublished",
        "embargo",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn tokenize_json_key(key: &str) -> Vec<String> {
    let chars: Vec<char> = key.trim().chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    let push_cur = |tokens: &mut Vec<String>, cur: &mut String| {
        if !cur.is_empty() {
            tokens.push(std::mem::take(cur));
        }
    };
    for i in 0..chars.len() {
        let c = chars[i];
        if !c.is_ascii_alphanumeric() {
            push_cur(&mut tokens, &mut cur);
            continue;
        }
        if c.is_ascii_uppercase() && !cur.is_empty() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_is_lower)
            {
                push_cur(&mut tokens, &mut cur);
            }
        }
        cur.push(c.to_ascii_lowercase());
    }
    push_cur(&mut tokens, &mut cur);
    tokens
}

fn strip_trailing_version_suffix(s: &str) -> &str {
    let no_digits = s.trim_end_matches(|c: char| c.is_ascii_digit());
    if no_digits.len() < s.len() && no_digits.ends_with('v') {
        let before_v = &no_digits[..no_digits.len() - 1];
        if before_v
            .bytes()
            .last()
            .is_some_and(|b| b.is_ascii_alphabetic())
        {
            return before_v;
        }
    }
    no_digits
}

fn is_private_json_key(key: &str) -> bool {
    const SAFE_COMPACT_ALLOWLIST: &[&str] = &[
        "inchikey",
        "keywords",
        "keyword",
        "monkey",
        "hotkey",
        "hotkeys",
        "layoutkey",
        "cachekey",
        "sortkey",
        "colorkey",
        "primarykey",
        "foreignkey",
        "peakkey",
        "integralkey",
        "turnkey",
        "bandpass",
        "bandpasshz",
        "highpass",
        "highpasshz",
        "lowpass",
        "lowpassfilter",
        "npasses",
        "compass",
        "bypass",
        "smiles",
        "authornote",
        "tokenizer",
    ];
    const SECRET_TOKENS: &[&str] = &[
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "pwd",
        "passphrase",
        "passphrases",
        "passcode",
        "passcodes",
        "pass",
        "token",
        "tokens",
        "credential",
        "credentials",
        "bearer",
        "cookie",
        "cookies",
        "jwt",
        "oauth",
        "private",
        "confidential",
        "auth",
        "authorization",
        "apikey",
        "apikeys",
        "accesskey",
        "accesskeys",
        "authkey",
        "authkeys",
        "masterkey",
        "masterkeys",
        "passkey",
        "passkeys",
        "signingkey",
        "signingkeys",
        "sessionid",
        "sessionids",
        "privatekey",
        "privatekeys",
        "secretkey",
        "secretkeys",
        "encryptionkey",
        "encryptionkeys",
        "sshkey",
        "sshkeys",
    ];
    const SECRET_COMPACT_SUFFIXES: &[&str] = &[
        "token",
        "tokens",
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "passphrase",
        "passphrases",
        "passcode",
        "passcodes",
        "apikey",
        "apikeys",
        "accesskey",
        "accesskeys",
        "authkey",
        "authkeys",
        "masterkey",
        "masterkeys",
        "passkey",
        "passkeys",
        "signingkey",
        "signingkeys",
        "privatekey",
        "privatekeys",
        "secretkey",
        "secretkeys",
        "encryptionkey",
        "encryptionkeys",
        "sshkey",
        "sshkeys",
        "credential",
        "credentials",
        "sessionid",
        "sessionids",
        "userpass",
        "dbpass",
        "authpass",
    ];
    const SAFE_KEY_PREFIXES: &[&str] = &[
        "inchi", "layout", "cache", "sort", "color", "hot", "primary", "foreign", "peak",
        "integral", "turn",
    ];
    const SAFE_PASS_PREFIXES: &[&str] = &["high", "low", "band", "all", "multi", "first", "second"];

    let compact: String = key
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    if compact.is_empty() {
        return false;
    }
    let compact_base = strip_trailing_version_suffix(&compact);
    if SAFE_COMPACT_ALLOWLIST.contains(&compact.as_str())
        || (!compact_base.is_empty() && SAFE_COMPACT_ALLOWLIST.contains(&compact_base))
    {
        return false;
    }

    let raw_tokens = tokenize_json_key(key);
    let tokens: Vec<&str> = raw_tokens
        .iter()
        .map(|t| {
            let stripped = strip_trailing_version_suffix(t);
            if stripped.is_empty() {
                t.as_str()
            } else {
                stripped
            }
        })
        .collect();
    for (i, &tok) in tokens.iter().enumerate() {
        if tok == "pass" && i > 0 && SAFE_PASS_PREFIXES.contains(&tokens[i - 1]) {
            continue;
        }
        if SECRET_TOKENS.contains(&tok) {
            return true;
        }
    }
    for pair in tokens.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if (matches!(
            a,
            "api"
                | "access"
                | "auth"
                | "master"
                | "pass"
                | "signing"
                | "private"
                | "secret"
                | "encryption"
                | "ssh"
        ) && matches!(b, "key" | "keys"))
            || (a == "session" && matches!(b, "id" | "ids"))
            || (a == "client" && matches!(b, "secret" | "secrets"))
        {
            return true;
        }
    }
    for (i, &tok) in tokens.iter().enumerate() {
        if matches!(tok, "key" | "keys") {
            let is_safe = i > 0 && SAFE_KEY_PREFIXES.contains(&tokens[i - 1]);
            if !is_safe {
                return true;
            }
        }
    }
    if matches!(compact_base, "pass" | "pwd")
        || (!compact_base.is_empty()
            && SECRET_COMPACT_SUFFIXES.iter().any(|suffix| {
                if !compact_base.ends_with(suffix) {
                    return false;
                }
                // Avoid matching `bypass_code` / `bypass_codes` against `passcode(s)`.
                if matches!(*suffix, "passcode" | "passcodes")
                    && compact_base[..compact_base.len() - suffix.len()].ends_with("by")
                {
                    return false;
                }
                true
            }))
    {
        return true;
    }
    false
}

fn contains_path_or_private_tag(text: &str) -> bool {
    text.contains('/')
        || text.contains('\\')
        || text.contains('~')
        || has_private_marker(text)
        || scrub_path_tokens(text) != text
}

fn scrub_json_paths(value: &mut Value, strip_private_keys: bool) {
    match value {
        Value::String(s) => {
            *s = scrub_path_tokens(s);
        }
        Value::Array(arr) => {
            for item in arr {
                scrub_json_paths(item, strip_private_keys);
            }
        }
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                if strip_private_keys && is_private_json_key(&k) {
                    continue;
                }
                scrub_json_paths(&mut v, strip_private_keys);
                let mut clean_k = scrub_path_tokens(&k);
                if clean_k != k {
                    let base = clean_k.clone();
                    let mut n = 2usize;
                    while map.contains_key(&clean_k) {
                        clean_k = format!("{base}#{n}");
                        n += 1;
                    }
                }
                map.insert(clean_k, v);
            }
        }
        _ => {}
    }
}

fn scrub_host_user_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(['\r', '\n']) {
        let line = &rest[..pos];
        out.push_str(&scrub_host_user_line(line));
        if rest[pos..].starts_with("\r\n") {
            out.push_str("\r\n");
            rest = &rest[pos + 2..];
        } else {
            let ch_len = rest[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
            out.push_str(&rest[pos..pos + ch_len]);
            rest = &rest[pos + ch_len..];
        }
    }
    out.push_str(&scrub_host_user_line(rest));
    out
}

fn scrub_host_user_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let bytes = line.as_bytes();
    while i < bytes.len() {
        let rem = &line[i..];
        let lower_rem = rem.to_ascii_lowercase();
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if prev_ok {
            if let Some(kw_len) = ["hostname=", "host=", "username=", "user="]
                .iter()
                .find(|kw| lower_rem.starts_with(*kw))
                .map(|kw| kw.len())
            {
                let val_start = i + kw_len;
                let val_end = line[val_start..]
                    .find(|c: char| {
                        c.is_whitespace() || matches!(c, ')' | ']' | '}' | '"' | '\'' | ',' | ';')
                    })
                    .map(|off| val_start + off)
                    .unwrap_or(line.len());
                out.push_str(&line[i..val_start]);
                out.push_str("[redacted]");
                i = val_end;
                continue;
            }
        }
        // Redact bare `user@host` tokens (never touch email-free prose or spaces).
        if bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'_' | b'-') {
            let tok_end = line[i..]
                .find(|c: char| {
                    c.is_whitespace()
                        || matches!(
                            c,
                            '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | ',' | ';'
                        )
                })
                .map(|off| i + off)
                .unwrap_or(line.len());
            let tok = &line[i..tok_end];
            if let Some((u, h)) = tok.split_once('@') {
                if !u.is_empty() && !h.is_empty() && !h.contains('@') && !tok.contains("://") {
                    out.push_str("[redacted-user]");
                    i = tok_end;
                    continue;
                }
            }
            out.push_str(tok);
            i = tok_end;
            continue;
        }
        let ch_len = rem.chars().next().map(char::len_utf8).unwrap_or(1);
        out.push_str(&line[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn scrub_path_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(['\r', '\n']) {
        let line = &rest[..pos];
        out.push_str(&scrub_path_line(line));
        if rest[pos..].starts_with("\r\n") {
            out.push_str("\r\n");
            rest = &rest[pos + 2..];
        } else {
            let ch_len = rest[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
            out.push_str(&rest[pos..pos + ch_len]);
            rest = &rest[pos + ch_len..];
        }
    }
    out.push_str(&scrub_path_line(rest));
    out
}

#[inline]
fn starts_with_ascii_ignore_case(s: &str, prefix: &[u8]) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn scrub_path_line(line: &str) -> String {
    const UNIX_PREFIXES: &[&str] = &[
        "/Users/",
        "/Volumes/",
        "/home/",
        "/data/",
        "/scratch/",
        "/work/",
        "/tmp/",
        "/var/",
        "/private/",
        "/opt/",
        "/root/",
        "/mnt/",
        "/etc/",
        "/media/",
        "/srv/",
    ];
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let rem = &line[i..];
        let prev = if i == 0 {
            None
        } else {
            line[..i].chars().next_back()
        };
        let prev_is_alnum = prev.is_some_and(|c| c.is_ascii_alphanumeric());
        let prev_quote = prev.filter(|c| matches!(c, '"' | '\''));

        // Skip `http://` and `https://` URLs so `/data/` inside remote links is not corrupted.
        if !prev_is_alnum
            && (starts_with_ascii_ignore_case(rem, b"https://")
                || starts_with_ascii_ignore_case(rem, b"http://"))
        {
            let url_end = rem
                .find(|c: char| {
                    c.is_whitespace()
                        || matches!(c, ')' | ']' | '}' | '"' | '\'' | ',' | ';' | '>' | '<')
                })
                .map(|off| i + off)
                .unwrap_or(line.len());
            out.push_str(&line[i..url_end]);
            i = url_end;
            continue;
        }

        let is_file_url = !prev_is_alnum && starts_with_ascii_ignore_case(rem, b"file://");
        let is_win_drive = !prev_is_alnum
            && rem.len() >= 3
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/');
        let is_unc = prev != Some('\\')
            && rem.starts_with("\\\\")
            && rem.len() >= 4
            && !matches!(bytes[i + 2], b'\\' | b' ' | b'\t')
            && rem[2..].contains('\\');
        let is_tilde = !prev_is_alnum
            && (rem.starts_with("~/") || rem.starts_with("~\\"))
            && prev != Some('/')
            && prev != Some('\\');
        let is_unix_root =
            !prev_is_alnum && prev != Some('.') && UNIX_PREFIXES.iter().any(|p| rem.starts_with(p));

        if is_file_url || is_win_drive || is_unc || is_tilde || is_unix_root {
            let sep = if is_win_drive && bytes[i + 2] == b'\\' || is_unc || rem.starts_with("~\\") {
                '\\'
            } else {
                '/'
            };
            let end = scan_path_end(line, i, sep, prev_quote);
            out.push_str("[redacted-path]");
            i = end;
            continue;
        }

        let ch_len = rem.chars().next().map(char::len_utf8).unwrap_or(1);
        out.push_str(&line[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn scan_path_end(
    line: &str,
    start: usize,
    primary_sep: char,
    opening_quote: Option<char>,
) -> usize {
    const PROSE_CONNECTORS: &[&str] = &[
        " and ", " or ", " with ", " to ", " from ", " for ", " at ", " in ", " on ", " is ",
        " was ", " as ", " by ", " -> ", " | ",
    ];
    let mut i = start;
    let bytes = line.as_bytes();
    while i < bytes.len() {
        let ch = line[i..].chars().next().unwrap_or(' ');
        if let Some(q) = opening_quote {
            if ch == q {
                return i;
            }
            if matches!(ch, '\r' | '\n') {
                return i;
            }
            i += ch.len_utf8();
            continue;
        }
        if matches!(
            ch,
            ')' | ']' | '}' | '"' | '\'' | ',' | ';' | '>' | '<' | '\r' | '\n'
        ) {
            return i;
        }
        if ch == ' ' || ch == '\t' {
            let tail = &line[i..];
            let lower_tail = tail.to_ascii_lowercase();
            if PROSE_CONNECTORS
                .iter()
                .any(|conn| lower_tail.starts_with(conn))
            {
                return i;
            }
            // Look ahead before the next hard delimiter/connector: continue only if another
            // path separator appears (handles spaces inside folder/user names like `/Users/Jane Doe/foo`).
            let next_stop = tail
                .find(|c: char| {
                    matches!(
                        c,
                        ')' | ']' | '}' | '"' | '\'' | ',' | ';' | '>' | '<' | '\r' | '\n'
                    )
                })
                .unwrap_or(tail.len());
            let mut seg = &tail[..next_stop];
            let lower_seg = seg.to_ascii_lowercase();
            for conn in PROSE_CONNECTORS {
                if let Some(pos) = lower_seg.find(conn) {
                    seg = &seg[..pos.min(seg.len())];
                }
            }
            let after_ws = seg.trim_start();
            // Do not swallow a separate path starting right after whitespace (e.g. `~/a ~/b`).
            if after_ws.starts_with("~/")
                || after_ws.starts_with("~\\")
                || after_ws.starts_with("\\\\")
                || after_ws.starts_with('/')
                || (after_ws.len() >= 3
                    && after_ws.as_bytes()[0].is_ascii_alphabetic()
                    && after_ws.as_bytes()[1] == b':'
                    && (after_ws.as_bytes()[2] == b'\\' || after_ws.as_bytes()[2] == b'/'))
                || starts_with_ascii_ignore_case(after_ws, b"file://")
            {
                return i;
            }
            if seg.contains(primary_sep) || seg.contains('/') || seg.contains('\\') {
                i += ch.len_utf8();
                continue;
            }
            return i;
        }
        i += ch.len_utf8();
    }
    i
}

// ============================================================================
// Semantic Diff (`diff_projects`)
// ============================================================================

/// Change record for a top-level project metadata field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataFieldChange {
    pub field: String,
    pub before: String,
    pub after: String,
}

/// Semantic change summary for a single spectrum asset present in both projects.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpectrumDiff {
    pub id: String,
    pub changes: Vec<String>,
}

/// Structured semantic diff between two [`FerricProject`] snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectDiff {
    pub metadata_changes: Vec<MetadataFieldChange>,
    pub spectra_added: Vec<String>,
    pub spectra_removed: Vec<String>,
    pub spectra_modified: Vec<SpectrumDiff>,
    pub session_changed: bool,
    pub session_summary: Vec<String>,
    pub molecule_changed: bool,
    pub provenance_added: usize,
    pub provenance_removed: usize,
}

impl ProjectDiff {
    /// Return `true` when both projects are semantically identical.
    pub fn is_empty(&self) -> bool {
        self.metadata_changes.is_empty()
            && self.spectra_added.is_empty()
            && self.spectra_removed.is_empty()
            && self.spectra_modified.is_empty()
            && !self.session_changed
            && !self.molecule_changed
            && self.provenance_added == 0
            && self.provenance_removed == 0
    }
}

/// Compute a semantic diff covering metadata, spectra hashes, session, molecule, and provenance.
pub fn diff_projects(a: &FerricProject, b: &FerricProject) -> ProjectDiff {
    let mut metadata_changes = Vec::new();
    let push_meta = |changes: &mut Vec<MetadataFieldChange>, field: &str, l: String, r: String| {
        if l != r {
            changes.push(MetadataFieldChange {
                field: field.to_string(),
                before: l,
                after: r,
            });
        }
    };
    push_meta(
        &mut metadata_changes,
        "project_id",
        a.project_id.clone(),
        b.project_id.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "title",
        a.title.clone(),
        b.title.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "description",
        a.description.clone(),
        b.description.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "authors",
        format!("{:?}", a.authors),
        format!("{:?}", b.authors),
    );
    push_meta(
        &mut metadata_changes,
        "tags",
        format!("{:?}", a.tags),
        format!("{:?}", b.tags),
    );
    push_meta(
        &mut metadata_changes,
        "created_utc",
        a.created_utc.clone(),
        b.created_utc.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "updated_utc",
        a.updated_utc.clone(),
        b.updated_utc.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "ferric_version",
        a.ferric_version.clone(),
        b.ferric_version.clone(),
    );
    push_meta(
        &mut metadata_changes,
        "kind",
        format!("{:?}", a.kind),
        format!("{:?}", b.kind),
    );
    push_meta(
        &mut metadata_changes,
        "storage_mode",
        format!("{:?}", a.storage_mode),
        format!("{:?}", b.storage_mode),
    );
    push_meta(
        &mut metadata_changes,
        "private_notes",
        format!("{:?}", a.private_notes),
        format!("{:?}", b.private_notes),
    );

    let map_a: BTreeMap<&str, &SpectrumAsset> =
        a.spectra.iter().map(|s| (s.id.as_str(), s)).collect();
    let map_b: BTreeMap<&str, &SpectrumAsset> =
        b.spectra.iter().map(|s| (s.id.as_str(), s)).collect();
    let mut spectra_added = Vec::new();
    let mut spectra_removed = Vec::new();
    let mut spectra_modified = Vec::new();

    for id in map_b.keys() {
        if !map_a.contains_key(id) {
            spectra_added.push((*id).to_string());
        }
    }
    for (id, sa) in &map_a {
        match map_b.get(id) {
            None => spectra_removed.push((*id).to_string()),
            Some(sb) => {
                let mut changes = Vec::new();
                if sa.title != sb.title {
                    changes.push(format!("title: {:?} -> {:?}", sa.title, sb.title));
                }
                if sa.experiment != sb.experiment {
                    changes.push(format!(
                        "experiment: {:?} -> {:?}",
                        sa.experiment, sb.experiment
                    ));
                }
                if sa.dims != sb.dims {
                    changes.push(format!("dims: {:?} -> {:?}", sa.dims, sb.dims));
                }
                if !sa.sha256.eq_ignore_ascii_case(&sb.sha256) {
                    changes.push(format!("sha256: {} -> {}", sa.sha256, sb.sha256));
                }
                if sa.storage != sb.storage {
                    changes.push("storage descriptor changed".to_string());
                }
                if sa.storage_override != sb.storage_override {
                    changes.push("storage_override changed".to_string());
                }
                if sa.codec_override != sb.codec_override {
                    changes.push("codec_override changed".to_string());
                }
                if sa.notes != sb.notes {
                    changes.push("notes changed".to_string());
                }
                if !changes.is_empty() {
                    spectra_modified.push(SpectrumDiff {
                        id: (*id).to_string(),
                        changes,
                    });
                }
            }
        }
    }

    let mut session_summary = Vec::new();
    if a.session.protein_name != b.session.protein_name {
        session_summary.push(format!(
            "protein_name: {:?} -> {:?}",
            a.session.protein_name, b.session.protein_name
        ));
    }
    if a.session.sequence != b.session.sequence {
        session_summary.push(format!(
            "sequence length: {} -> {}",
            a.session.sequence.len(),
            b.session.sequence.len()
        ));
    }
    if a.session.peaks != b.session.peaks {
        session_summary.push(format!(
            "peaks: {} -> {}",
            a.session.peaks.len(),
            b.session.peaks.len()
        ));
    }
    if a.session.assignments != b.session.assignments {
        session_summary.push(format!(
            "assignments: {} -> {}",
            a.session.assignments.len(),
            b.session.assignments.len()
        ));
    }
    if a.session.locked_residues != b.session.locked_residues {
        session_summary.push(format!(
            "locked_residues: {} -> {}",
            a.session.locked_residues.len(),
            b.session.locked_residues.len()
        ));
    }
    if a.session.confirmed_links != b.session.confirmed_links {
        session_summary.push(format!(
            "confirmed_links: {} -> {}",
            a.session.confirmed_links.len(),
            b.session.confirmed_links.len()
        ));
    }
    if a.session.contour_layers != b.session.contour_layers {
        session_summary.push("contour_layers changed".to_string());
    }
    if a.session.view_bounds_ppm != b.session.view_bounds_ppm {
        session_summary.push("view_bounds_ppm changed".to_string());
    }
    if a.session.reference_offsets != b.session.reference_offsets {
        session_summary.push("reference_offsets changed".to_string());
    }
    if a.session.processing_recipes != b.session.processing_recipes {
        session_summary.push("processing_recipes changed".to_string());
    }
    if a.session.qc_verdict != b.session.qc_verdict {
        session_summary.push("qc_verdict changed".to_string());
    }
    if a.session.load_warnings != b.session.load_warnings {
        session_summary.push("load_warnings changed".to_string());
    }
    let session_changed = !session_summary.is_empty() || !a.session.bitwise_eq(&b.session);
    if session_changed && session_summary.is_empty() {
        session_summary.push("bitwise float representation changed".to_string());
    }

    let molecule_changed = a.small_molecule != b.small_molecule;

    let mut counts_a: BTreeMap<String, usize> = BTreeMap::new();
    let mut counts_b: BTreeMap<String, usize> = BTreeMap::new();
    for ev in &a.provenance {
        if let Ok(key) = serde_json::to_string(ev) {
            *counts_a.entry(key).or_insert(0) += 1;
        }
    }
    for ev in &b.provenance {
        if let Ok(key) = serde_json::to_string(ev) {
            *counts_b.entry(key).or_insert(0) += 1;
        }
    }
    let keys: BTreeSet<&String> = counts_a.keys().chain(counts_b.keys()).collect();
    let mut provenance_added = 0usize;
    let mut provenance_removed = 0usize;
    for k in keys {
        let ca = counts_a.get(k).copied().unwrap_or(0);
        let cb = counts_b.get(k).copied().unwrap_or(0);
        if cb > ca {
            provenance_added += cb - ca;
        } else if ca > cb {
            provenance_removed += ca - cb;
        }
    }

    ProjectDiff {
        metadata_changes,
        spectra_added,
        spectra_removed,
        spectra_modified,
        session_changed,
        session_summary,
        molecule_changed,
        provenance_added,
        provenance_removed,
    }
}

// ============================================================================
// Missing-Spectrum Relinking with Filename + SHA-256 Verification
// ============================================================================

/// Outcome for a single linked spectrum that was located and verified by SHA-256.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelinkedSpectrum {
    pub spectrum_id: String,
    pub matched_path: PathBuf,
    pub new_relative_path: String,
}

/// Outcome for a candidate filename match whose SHA-256 digest did not match.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelinkHashMismatch {
    pub spectrum_id: String,
    pub candidate_path: PathBuf,
    pub expected_sha256: String,
    pub actual_sha256: String,
}

/// Summary produced by [`relink_missing_spectra`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RelinkReport {
    pub relinked: Vec<RelinkedSpectrum>,
    pub hash_mismatches: Vec<RelinkHashMismatch>,
    pub missing: Vec<String>,
}

/// Pure-Rust streaming FIPS 180-4 SHA-256 hasher for bounded hashing without buffering whole payloads.
struct StreamingSha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl StreamingSha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for (&ki, &wi) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("64-byte slice");
            Self::compress_block(&mut self.h, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            Self::compress_block(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.h, &self.buf);

        let mut hex = String::with_capacity(64);
        for word in self.h {
            hex.push_str(&format!("{word:08x}"));
        }
        hex
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_sha256_file(path: &Path, max_bytes: u64) -> Option<String> {
    use std::io::Read;
    let file = fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.file_type().is_file() || meta.len() > max_bytes {
        return None;
    }
    let mut reader = file.take(max_bytes.saturating_add(1));
    let mut hasher = StreamingSha256::new();
    let mut chunk = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = reader.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        total = total.checked_add(n as u64)?;
        if total > max_bytes {
            return None;
        }
        hasher.update(&chunk[..n]);
    }
    Some(hasher.finalize_hex())
}

/// Attempt to locate missing linked spectra under `search_dirs` by filename + SHA-256 match.
#[cfg(not(target_arch = "wasm32"))]
pub fn relink_missing_spectra(
    project: &mut FerricProject,
    search_dirs: &[PathBuf],
) -> RelinkReport {
    let mut report = RelinkReport::default();
    let canon_dirs: Vec<PathBuf> = search_dirs
        .iter()
        .filter_map(|d| fs::canonicalize(d).ok().filter(|p| p.is_dir()))
        .collect();

    for spec in &mut project.spectra {
        let AssetStorage::Linked {
            ref mut relative_path,
            ref mut original_path_hint,
            ref expected_sha256,
        } = spec.storage
        else {
            continue;
        };

        // Strictly reject unsafe relative paths (`..`, absolute, drive prefixes, backslashes).
        if Path::new(relative_path.as_str()).is_absolute()
            || validate_zip_entry_path(relative_path.as_str()).is_err()
        {
            report.missing.push(spec.id.clone());
            continue;
        }

        let target_name = Path::new(relative_path.as_str())
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();

        if target_name.is_empty() || target_name == "." || target_name == ".." {
            report.missing.push(spec.id.clone());
            continue;
        }

        let mut candidates: Vec<(PathBuf, PathBuf)> = Vec::new();
        for dir_canon in &canon_dirs {
            let direct = dir_canon.join(relative_path.as_str());
            if let Ok(cand_canon) = fs::canonicalize(&direct) {
                if cand_canon.starts_with(dir_canon) && cand_canon.is_file() {
                    candidates.push((dir_canon.clone(), cand_canon));
                }
            }
            collect_matching_files(dir_canon, &target_name, 0, 3, &mut candidates);
        }

        // Deduplicate canonical candidate paths preserving search-dir order.
        let mut seen = BTreeSet::new();
        candidates.retain(|(_, p)| seen.insert(p.clone()));

        let mut matched = false;
        for (dir_canon, cand_canon) in candidates {
            if !cand_canon.starts_with(&dir_canon) {
                continue;
            }
            let Some(actual_sha) = stream_sha256_file(&cand_canon, DEFAULT_MAX_ENTRY_BYTES) else {
                continue;
            };
            if actual_sha.eq_ignore_ascii_case(expected_sha256) {
                let rel = cand_canon
                    .strip_prefix(&dir_canon)
                    .ok()
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| target_name.clone());
                let safe_rel = sanitize_relative_path(&rel);
                *relative_path = safe_rel.clone();
                *original_path_hint = Some(safe_rel.clone());
                report.relinked.push(RelinkedSpectrum {
                    spectrum_id: spec.id.clone(),
                    matched_path: cand_canon,
                    new_relative_path: safe_rel,
                });
                matched = true;
                break;
            } else {
                report.hash_mismatches.push(RelinkHashMismatch {
                    spectrum_id: spec.id.clone(),
                    candidate_path: cand_canon,
                    expected_sha256: expected_sha256.clone(),
                    actual_sha256: actual_sha,
                });
            }
        }

        if !matched {
            report.missing.push(spec.id.clone());
        }
    }

    project.sync_manifest();
    report
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_matching_files(
    dir_canon: &Path,
    file_name: &str,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<(PathBuf, PathBuf)>,
) {
    let mut stack = vec![(dir_canon.to_path_buf(), depth)];
    while let Some((cur, d)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_file() {
                if path.file_name().and_then(|n| n.to_str()) == Some(file_name) {
                    if let Ok(cand_canon) = fs::canonicalize(&path) {
                        if cand_canon.starts_with(dir_canon) && cand_canon.is_file() {
                            out.push((dir_canon.to_path_buf(), cand_canon));
                        }
                    }
                }
            } else if ft.is_dir() && d < max_depth {
                if let Ok(sub_canon) = fs::canonicalize(&path) {
                    if sub_canon.starts_with(dir_canon) {
                        stack.push((sub_canon, d + 1));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 8 Curated Built-In Starting Points
// ============================================================================

/// Gallery summary descriptor for a built-in starting point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartingPointInfo {
    pub id: String,
    pub title: String,
    pub category: String,
    pub description: String,
    pub tags: Vec<String>,
}

/// Return metadata for all 8 curated built-in starting points.
pub fn builtin_starting_points() -> Vec<StartingPointInfo> {
    vec![
        StartingPointInfo {
            id: "small-mol-ethyl-2-acetoxybenzoate".into(),
            title: "Ethyl 2-acetoxybenzoate (1H/13C)".into(),
            category: "Small Molecule".into(),
            description: "Synthetic ethyl ester derivative of aspirin with aromatic ABCD spin system, ethyl quartet/triplet, and acetyl methyl."
                .into(),
            tags: vec!["small-molecule".into(), "1h".into(), "13c".into(), "ester".into()],
        },
        StartingPointInfo {
            id: "small-mol-aspirin-1h-13c".into(),
            title: "Aspirin (1H/13C)".into(),
            category: "Small Molecule".into(),
            description: "Acetylsalicylic acid starting point with pre-linked 1H/13C recipe parameters and aromatic assignment workspace."
                .into(),
            tags: vec!["small-molecule".into(), "1h".into(), "13c".into(), "aspirin".into()],
        },
        StartingPointInfo {
            id: "small-mol-ibuprofen-chiral".into(),
            title: "(S)-Ibuprofen (chiral 1H/13C)".into(),
            category: "Small Molecule".into(),
            description: "Chiral para-substituted propanoic acid with CIP (S) stereocenter, isobutyl doublet, and benzylic methine quartet."
                .into(),
            tags: vec!["small-molecule".into(), "chiral".into(), "1h".into(), "13c".into()],
        },
        StartingPointInfo {
            id: "protein-ubiquitin-backbone".into(),
            title: "Ubiquitin Backbone (76 aa)".into(),
            category: "Protein Backbone".into(),
            description: "Canonical 76-residue ubiquitin starter with HSQC/HNCA/HNCACB/HNCO contour layers and seed triple-resonance peaks."
                .into(),
            tags: vec!["protein".into(), "backbone".into(), "hsqc".into(), "ubiquitin".into()],
        },
        StartingPointInfo {
            id: "protein-gb1-idp-hn".into(),
            title: "GB1 Backbone (56 aa)".into(),
            category: "Protein Backbone".into(),
            description: "56-residue GB1 domain starter oriented around amide HN/N dispersion, contour presets, and backbone walk inspection."
                .into(),
            tags: vec!["protein".into(), "gb1".into(), "hn".into()],
        },
        StartingPointInfo {
            id: "dynamics-t1-t2-hetnoe".into(),
            title: "Dynamics T1 / T2 / hetNOE".into(),
            category: "Dynamics".into(),
            description: "Backbone relaxation starter configured with synthetic T1, T2, and {1H}-15N hetNOE pseudo-3D series recipes."
                .into(),
            tags: vec!["dynamics".into(), "t1".into(), "t2".into(), "hetnoe".into()],
        },
        StartingPointInfo {
            id: "dosy-mixture-2comp".into(),
            title: "DOSY 2-Component Mixture".into(),
            category: "DOSY & Mixtures".into(),
            description: "Aqueous D2O diffusion-ordered spectroscopy starter pairing ethanol and DSS reference peaks across PFG-LED gradient steps."
                .into(),
            tags: vec!["dosy".into(), "mixture".into(), "d2o".into(), "diffusion".into()],
        },
        StartingPointInfo {
            id: "blank-small-molecule".into(),
            title: "Blank Small-Molecule Workspace".into(),
            category: "Blank".into(),
            description: "Clean empty small-molecule canvas ready for drawing structures or dropping vendor FID/JCAMP-DX/processed spectra."
                .into(),
            tags: vec!["blank".into(), "small-molecule".into(), "template".into()],
        },
    ]
}

/// Construct a full [`FerricProject`] for one of the 8 curated built-in starting points.
pub fn load_builtin_starting_point(id: &str) -> Result<FerricProject, ProjectError> {
    match id {
        "small-mol-ethyl-2-acetoxybenzoate" => Ok(build_small_mol_starter(
            id,
            "Ethyl 2-acetoxybenzoate (1H/13C)",
            "Synthetic ethyl ester derivative of aspirin with aromatic ABCD spin system, ethyl quartet/triplet, and acetyl methyl.",
            "CCOC(=O)c1ccccc1OC(C)=O",
            "CDCl3",
            600.13,
            vec!["small-molecule", "1h", "13c", "ester"],
            vec![
                (8.02, 1.0),
                (7.55, 1.0),
                (7.30, 1.0),
                (7.10, 1.0),
                (4.36, 2.0),
                (2.35, 3.0),
                (1.37, 3.0),
            ],
        )),
        "small-mol-aspirin-1h-13c" => Ok(build_small_mol_starter(
            id,
            "Aspirin (1H/13C)",
            "Acetylsalicylic acid starting point with pre-linked 1H/13C recipe parameters and aromatic assignment workspace.",
            "CC(=O)Oc1ccccc1C(=O)O",
            "CDCl3",
            400.0,
            vec!["small-molecule", "1h", "13c", "aspirin"],
            vec![(8.12, 1.0), (7.62, 1.0), (7.35, 1.0), (7.14, 1.0), (2.35, 3.0)],
        )),
        "small-mol-ibuprofen-chiral" => Ok(build_small_mol_starter(
            id,
            "(S)-Ibuprofen (chiral 1H/13C)",
            "Chiral para-substituted propanoic acid with CIP (S) stereocenter, isobutyl doublet, and benzylic methine quartet.",
            "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
            "CDCl3",
            400.0,
            vec!["small-molecule", "chiral", "1h", "13c"],
            vec![
                (7.22, 2.0),
                (7.10, 2.0),
                (3.72, 1.0),
                (2.45, 2.0),
                (1.85, 1.0),
                (1.50, 3.0),
                (0.90, 6.0),
            ],
        )),
        "protein-ubiquitin-backbone" => Ok(build_protein_starter(
            id,
            "Ubiquitin Backbone (76 aa)",
            "Canonical 76-residue ubiquitin starter with HSQC/HNCA/HNCACB/HNCO contour layers and seed triple-resonance peaks.",
            "Ubiquitin",
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            "data/fixtures/synthetic_ubiquitin.str",
            vec!["protein", "backbone", "hsqc", "ubiquitin"],
        )),
        "protein-gb1-idp-hn" => Ok(build_protein_starter(
            id,
            "GB1 Backbone (56 aa)",
            "56-residue GB1 domain starter oriented around amide HN/N dispersion, contour presets, and backbone walk inspection.",
            "GB1",
            "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
            "data/fixtures/gb1_bmr7280_shifts.str",
            vec!["protein", "gb1", "hn"],
        )),
        "dynamics-t1-t2-hetnoe" => {
            let mut proj = build_protein_starter(
                id,
                "Dynamics T1 / T2 / hetNOE",
                "Backbone relaxation starter configured with synthetic T1, T2, and {1H}-15N hetNOE pseudo-3D series recipes.",
                "Ubiquitin_Dynamics",
                "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
                "synthetic://relaxation/t1_t2_hetnoe",
                vec!["dynamics", "t1", "t2", "hetnoe"],
            );
            proj.spectra.push(recipe_spectrum(
                "r1_series",
                "15N R1 (T1) Relaxation Series",
                "T1_15N",
                vec![256, 128, 7],
                RegenerateRecipe {
                    kind: "relaxation_series".into(),
                    source_ref: Some("synthetic://relaxation/t1".into()),
                    params: json!({
                        "delays_ms": [10, 50, 100, 200, 400, 700, 1200],
                        "field_mhz": 600.0
                    }),
                },
            ));
            proj.spectra.push(recipe_spectrum(
                "r2_series",
                "15N R2 (T2) Relaxation Series",
                "T2_15N",
                vec![256, 128, 7],
                RegenerateRecipe {
                    kind: "relaxation_series".into(),
                    source_ref: Some("synthetic://relaxation/t2".into()),
                    params: json!({
                        "delays_ms": [16.96, 33.92, 67.84, 101.76, 135.68, 169.60, 203.52],
                        "field_mhz": 600.0
                    }),
                },
            ));
            proj.spectra.push(recipe_spectrum(
                "hetnoe_pair",
                "{1H}-15N hetNOE Saturated/Reference",
                "HETNOE_15N",
                vec![256, 128, 2],
                RegenerateRecipe {
                    kind: "hetnoe_pair".into(),
                    source_ref: Some("synthetic://relaxation/hetnoe".into()),
                    params: json!({ "sat_time_s": 5.0, "field_mhz": 600.0 }),
                },
            ));
            proj.sync_manifest();
            Ok(proj)
        }
        "dosy-mixture-2comp" => {
            let session = WorkbenchSessionState {
                protein_name: "DOSY Ethanol + DSS".into(),
                contour_layers: vec![SessionContourParams::new("DOSY")],
                view_bounds_ppm: Some([5.0, -0.5, 11.5, 8.5]),
                ..WorkbenchSessionState::default()
            };
            let mut proj = FerricProject::new(id, "DOSY 2-Component Mixture", session);
            proj.description = "Aqueous D2O diffusion-ordered spectroscopy starter pairing ethanol and DSS reference peaks across PFG-LED gradient steps.".into();
            proj.tags = vec!["dosy", "mixture", "d2o", "diffusion"]
                .into_iter()
                .map(str::to_string)
                .collect();
            proj.kind = ProjectKind::StartingPoint;
            proj.storage_mode = StorageMode::Compact;
            proj.small_molecule = Some(json!({
                "kind": "mixture",
                "solvent": "D2O",
                "temperature_k": 298.0,
                "components": [
                    { "name": "ethanol", "smiles": "CCO", "d_m2_s": 1.24e-9 },
                    { "name": "DSS", "role": "internal_reference", "d_m2_s": 7.45e-10 }
                ]
            }));
            proj.spectra.push(recipe_spectrum(
                "dosy_2comp",
                "2D DOSY Ethanol + DSS (D2O)",
                "DOSY",
                vec![1024, 16],
                RegenerateRecipe {
                    kind: "dosy_synthetic_mixture".into(),
                    source_ref: Some("synthetic://dosy/ethanol_dss".into()),
                    params: json!({
                        "gradient_steps": 16,
                        "g_min_g_cm": 2.0,
                        "g_max_g_cm": 48.0,
                        "big_delta_ms": 100.0,
                        "little_delta_ms": 2.0
                    }),
                },
            ));
            proj.provenance.push(ProvenanceEvent {
                timestamp_utc: String::new(),
                actor: None,
                action: "created built-in starting point".into(),
                input_sha256: Vec::new(),
                output_sha256: None,
                tool_version: crate::VERSION.to_string(),
                note: None,
            });
            proj.sync_manifest();
            Ok(proj)
        }
        "blank-small-molecule" => {
            let session = WorkbenchSessionState {
                protein_name: "Untitled Small Molecule".into(),
                ..WorkbenchSessionState::default()
            };
            let mut proj = FerricProject::new(id, "Blank Small-Molecule Workspace", session);
            proj.description = "Clean empty small-molecule canvas ready for drawing structures or dropping vendor FID/JCAMP-DX/processed spectra.".into();
            proj.tags = vec!["blank", "small-molecule", "template"]
                .into_iter()
                .map(str::to_string)
                .collect();
            proj.kind = ProjectKind::StartingPoint;
            proj.storage_mode = StorageMode::Compact;
            proj.small_molecule = Some(json!({
                "name": "Untitled",
                "smiles": "",
                "solvent": "CDCl3",
                "field_mhz": 500.0
            }));
            proj.provenance.push(ProvenanceEvent {
                timestamp_utc: String::new(),
                actor: None,
                action: "created blank small-molecule starting point".into(),
                input_sha256: Vec::new(),
                output_sha256: None,
                tool_version: crate::VERSION.to_string(),
                note: None,
            });
            proj.sync_manifest();
            Ok(proj)
        }
        other => Err(ProjectError::StartingPointNotFound(other.to_string())),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_small_mol_starter(
    id: &str,
    title: &str,
    description: &str,
    smiles: &str,
    solvent: &str,
    field_mhz: f64,
    tags: Vec<&str>,
    peaks_1h: Vec<(f64, f64)>,
) -> FerricProject {
    let mut session = WorkbenchSessionState {
        protein_name: title.to_string(),
        contour_layers: vec![SessionContourParams::new("1H")],
        view_bounds_ppm: Some([12.5, 0.0, 1.0, 0.0]),
        ..WorkbenchSessionState::default()
    };
    for (ppm, rel_area) in &peaks_1h {
        session
            .peaks
            .push(Peak::hsqc(*ppm, 0.0).with_intensity(*rel_area, Some(*rel_area)));
    }
    let mut proj = FerricProject::new(id, title, session);
    proj.description = description.to_string();
    proj.tags = tags.into_iter().map(str::to_string).collect();
    proj.kind = ProjectKind::StartingPoint;
    proj.storage_mode = StorageMode::Compact;
    proj.small_molecule = Some(json!({
        "name": title,
        "smiles": smiles,
        "solvent": solvent,
        "field_mhz": field_mhz,
        "seed_1h_peaks": peaks_1h
    }));
    proj.spectra.push(recipe_spectrum(
        "spec_1h",
        &format!("{title} 1H"),
        "1H_1D",
        vec![8192],
        RegenerateRecipe {
            kind: "small_mol_1h_analytical".into(),
            source_ref: None,
            params: json!({
                "smiles": smiles,
                "solvent": solvent,
                "field_mhz": field_mhz,
                "n_points": 8192
            }),
        },
    ));
    proj.spectra.push(recipe_spectrum(
        "spec_13c",
        &format!("{title} 13C"),
        "13C_1D",
        vec![16384],
        RegenerateRecipe {
            kind: "small_mol_13c_analytical".into(),
            source_ref: None,
            params: json!({
                "nucleus": "13C",
                "h1_field_mhz": field_mhz,
                "smiles": smiles,
                "solvent": solvent,
                "field_mhz": crate::octet_assign::c13_frequency_mhz(field_mhz),
                "n_points": 16384
            }),
        },
    ));
    proj.provenance.push(ProvenanceEvent {
        timestamp_utc: String::new(),
        actor: None,
        action: "created built-in starting point".into(),
        input_sha256: Vec::new(),
        output_sha256: None,
        tool_version: crate::VERSION.to_string(),
        note: None,
    });
    proj.sync_manifest();
    proj
}

fn build_protein_starter(
    id: &str,
    title: &str,
    description: &str,
    protein_name: &str,
    fasta_seq: &str,
    source_ref: &str,
    tags: Vec<&str>,
) -> FerricProject {
    let mut session = WorkbenchSessionState::from_fasta_sequence(protein_name, fasta_seq);
    session
        .contour_layers
        .push(SessionContourParams::new("HSQC"));
    session
        .contour_layers
        .push(SessionContourParams::new("HNCA"));
    session
        .contour_layers
        .push(SessionContourParams::new("HNCACB"));
    session.view_bounds_ppm = Some([10.5, 6.5, 134.0, 102.0]);
    // Seed 3 representative spin-system peaks so sequential strip UI initializes cleanly.
    session.peaks.push(Peak::hsqc(8.35, 121.4));
    session
        .peaks
        .push(Peak::triple("HNCA", 8.35, 121.4, 54.8, 1));
    session
        .peaks
        .push(Peak::triple("HNCACB", 8.35, 121.4, 30.2, -1));
    session.peaks.push(Peak::hsqc(7.92, 118.9));
    session
        .peaks
        .push(Peak::triple("HNCA", 7.92, 118.9, 58.1, 1));
    session.assignments.insert(
        1,
        ResidueAssignmentState::with_shifts(
            Some(0),
            BTreeMap::from([("H".into(), 8.35), ("N".into(), 121.4), ("CA".into(), 54.8)]),
            0.92,
        ),
    );
    let mut proj = FerricProject::new(id, title, session);
    proj.description = description.to_string();
    proj.tags = tags.into_iter().map(str::to_string).collect();
    proj.kind = ProjectKind::StartingPoint;
    proj.storage_mode = StorageMode::Compact;
    proj.spectra.push(recipe_spectrum(
        "hsqc_2d",
        &format!("{protein_name} 1H-15N HSQC"),
        "HSQC",
        vec![256, 128],
        RegenerateRecipe {
            kind: "protein_backbone_synthetic".into(),
            source_ref: Some(source_ref.to_string()),
            params: json!({ "experiment": "HSQC", "realistic": true }),
        },
    ));
    proj.spectra.push(recipe_spectrum(
        "hncacb_3d",
        &format!("{protein_name} HNCACB"),
        "HNCACB",
        vec![128, 64, 64],
        RegenerateRecipe {
            kind: "protein_backbone_synthetic".into(),
            source_ref: Some(source_ref.to_string()),
            params: json!({ "experiment": "HNCACB", "realistic": true }),
        },
    ));
    proj.provenance.push(ProvenanceEvent {
        timestamp_utc: String::new(),
        actor: None,
        action: "created built-in starting point".into(),
        input_sha256: Vec::new(),
        output_sha256: None,
        tool_version: crate::VERSION.to_string(),
        note: None,
    });
    proj.sync_manifest();
    proj
}

fn recipe_spectrum(
    id: &str,
    title: &str,
    experiment: &str,
    dims: Vec<usize>,
    recipe: RegenerateRecipe,
) -> SpectrumAsset {
    let recipe_bytes = serde_json::to_vec(&recipe).unwrap_or_default();
    SpectrumAsset {
        id: id.to_string(),
        title: title.to_string(),
        experiment: experiment.to_string(),
        dims,
        sha256: sha256_hex(&recipe_bytes),
        storage: AssetStorage::RegenerateFromRecipe { recipe },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    }
}

// ============================================================================
// Zero-Server `#p=v1:` URL Fragment Codec
// ============================================================================

/// Encoded `#p=v1:<base64url(deflate9(compact_json))>` URL fragment result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareFragmentEncoded {
    pub fragment: String,
    pub byte_len: usize,
    pub exceeds_warn_threshold: bool,
}

#[derive(Serialize)]
struct CompactShareProject<'a> {
    schema_version: u32,
    project_id: &'a str,
    title: &'a str,
    description: &'a str,
    authors: &'a [String],
    tags: &'a [String],
    created_utc: &'a str,
    updated_utc: &'a str,
    ferric_version: &'a str,
    kind: ProjectKind,
    storage_mode: StorageMode,
    session: &'a WorkbenchSessionState,
    #[serde(skip_serializing_if = "Option::is_none")]
    small_molecule: &'a Option<Value>,
    spectra: &'a [SpectrumAsset],
    provenance: &'a [ProvenanceEvent],
    #[serde(skip_serializing_if = "Option::is_none")]
    private_notes: &'a Option<String>,
}

#[derive(Deserialize)]
struct CompactShareProjectOwned {
    schema_version: u32,
    project_id: String,
    title: String,
    description: String,
    #[serde(default)]
    authors: Vec<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    created_utc: String,
    #[serde(default)]
    updated_utc: String,
    ferric_version: String,
    kind: ProjectKind,
    storage_mode: StorageMode,
    // Accept legacy `#p=v1:` fragments carrying a redundant `manifest` object or null; rebuilt deterministically.
    #[serde(default)]
    #[allow(dead_code)]
    manifest: Option<Value>,
    session: WorkbenchSessionState,
    #[serde(default)]
    small_molecule: Option<Value>,
    #[serde(default)]
    spectra: Vec<SpectrumAsset>,
    #[serde(default)]
    provenance: Vec<ProvenanceEvent>,
    #[serde(default)]
    private_notes: Option<String>,
}

/// Encode a sanitized blind-review project snapshot (omitting redundant `manifest`) as a `#p=v1:` URL fragment.
pub fn encode_share_fragment(
    project: &FerricProject,
) -> Result<ShareFragmentEncoded, ProjectError> {
    encode_share_fragment_with_title_mode(project, true)
}

/// Encode a sanitized project snapshot (omitting redundant `manifest`) as a `#p=v1:` URL fragment.
///
/// Both modes unconditionally scrub absolute paths, authors, timestamps, private notes, and
/// secret-matching JSON keys; `strip_title` toggles blind-review title/ID/protein-name redaction.
pub fn encode_share_fragment_with_title_mode(
    project: &FerricProject,
    strip_title: bool,
) -> Result<ShareFragmentEncoded, ProjectError> {
    if project.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            project.schema_version,
        ));
    }
    project
        .session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;
    let opts = SanitizeOptions {
        strip_absolute_paths: true,
        strip_authors: true,
        strip_timestamps: true,
        strip_private_notes: true,
        strip_title,
    };
    let mut compact = project.sanitize_for_sharing(opts);
    for spec in &mut compact.spectra {
        spec.inline_data = None;
    }
    let wire = CompactShareProject {
        schema_version: compact.schema_version,
        project_id: &compact.project_id,
        title: &compact.title,
        description: &compact.description,
        authors: &compact.authors,
        tags: &compact.tags,
        created_utc: &compact.created_utc,
        updated_utc: &compact.updated_utc,
        ferric_version: &compact.ferric_version,
        kind: compact.kind,
        storage_mode: compact.storage_mode,
        session: &compact.session,
        small_molecule: &compact.small_molecule,
        spectra: &compact.spectra,
        provenance: &compact.provenance,
        private_notes: &compact.private_notes,
    };

    let json_bytes = serde_json::to_vec(&wire).map_err(|e| ProjectError::Json(e.to_string()))?;
    let compressed = deflate_bytes(&json_bytes, 9)?;
    let fragment = format!("{SHARE_FRAGMENT_PREFIX}{}", base64url_encode(&compressed));
    let byte_len = fragment.len();
    if byte_len > SHARE_FRAGMENT_MAX_BYTES {
        return Err(ProjectError::ShareFragmentTooLarge {
            len: byte_len,
            max: SHARE_FRAGMENT_MAX_BYTES,
        });
    }
    Ok(ShareFragmentEncoded {
        fragment,
        byte_len,
        exceeds_warn_threshold: byte_len > SHARE_FRAGMENT_WARN_BYTES,
    })
}

/// Decode and bomb-guard-verify a `#p=v1:` URL fragment back into a [`FerricProject`].
pub fn decode_share_fragment(fragment: &str) -> Result<FerricProject, ProjectError> {
    let trimmed = fragment.trim();
    if trimmed.len() > SHARE_FRAGMENT_MAX_BYTES {
        return Err(ProjectError::ShareFragmentTooLarge {
            len: trimmed.len(),
            max: SHARE_FRAGMENT_MAX_BYTES,
        });
    }
    let payload_b64 = if let Some(rest) = trimmed.strip_prefix(SHARE_FRAGMENT_PREFIX) {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("p=v1:") {
        rest
    } else {
        return Err(ProjectError::ShareFragmentInvalid(format!(
            "fragment must start with {SHARE_FRAGMENT_PREFIX:?}"
        )));
    };
    if payload_b64.is_empty() {
        return Err(ProjectError::ShareFragmentInvalid("empty payload".into()));
    }
    let compressed = base64url_decode(payload_b64)
        .map_err(|e| ProjectError::ShareFragmentInvalid(e.to_string()))?;
    let (json_bytes, exceeded) = inflate_bytes_bounded(&compressed, SHARE_FRAGMENT_MAX_JSON_BYTES)
        .map_err(|e| match e {
            ArchiveError::CompressionBomb {
                compressed,
                uncompressed,
                ..
            } => ProjectError::ShareFragmentBomb {
                compressed: compressed as usize,
                uncompressed: uncompressed as usize,
            },
            other => ProjectError::Archive(other),
        })?;
    if exceeded {
        return Err(ProjectError::ShareFragmentBomb {
            compressed: compressed.len(),
            uncompressed: json_bytes.len(),
        });
    }
    if json_bytes.len() >= SHARE_FRAGMENT_MIN_BOMB_CHECK_BYTES {
        let ratio = (json_bytes.len() as f64) / (compressed.len().max(1) as f64);
        if ratio > SHARE_FRAGMENT_MAX_RATIO {
            return Err(ProjectError::ShareFragmentBomb {
                compressed: compressed.len(),
                uncompressed: json_bytes.len(),
            });
        }
    }
    let root_val = parse_bounded_json_value(&json_bytes, JsonParseLimits::default())?;
    drop(json_bytes);
    let wire: CompactShareProjectOwned =
        serde_json::from_value(root_val).map_err(|e| ProjectError::Json(e.to_string()))?;
    if wire.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(wire.schema_version));
    }
    wire.session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;
    let mut project = FerricProject::new(wire.project_id, wire.title, wire.session);
    project.schema_version = wire.schema_version;
    project.description = wire.description;
    project.authors = wire.authors;
    project.tags = wire.tags;
    project.created_utc = wire.created_utc;
    project.updated_utc = wire.updated_utc;
    project.ferric_version = wire.ferric_version;
    project.kind = wire.kind;
    project.storage_mode = wire.storage_mode;
    project.small_molecule = wire.small_molecule;
    project.spectra = wire.spectra;
    project.provenance = wire.provenance;
    project.private_notes = wire.private_notes;
    project.sync_manifest();
    Ok(project)
}

// ============================================================================
// Remote `?from=` HTTPS URL Validator (SSRF & Scheme Hardening)
// ============================================================================

/// Validated HTTPS remote project URL summary for explicit user confirmation modals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedRemoteUrl {
    pub normalized_url: String,
    pub host: String,
    pub port: Option<u16>,
    pub path: String,
}

/// Validate a remote `?from=` project URL as strict public HTTPS (rejects SSRF / non-HTTPS schemes).
pub fn validate_remote_project_url(raw: &str) -> Result<ValidatedRemoteUrl, ProjectError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ProjectError::InvalidRemoteUrl("URL is empty".into()));
    }
    if trimmed
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
    {
        return Err(ProjectError::InvalidRemoteUrl(
            "URL contains whitespace, control characters, or backslashes".into(),
        ));
    }
    if !starts_with_ascii_ignore_case(trimmed, b"https://") {
        return Err(ProjectError::InvalidRemoteUrl(
            "only https:// URLs are permitted".into(),
        ));
    }
    let rest = &trimmed[8..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let after_authority = &rest[authority_end..];
    if authority.is_empty() {
        return Err(ProjectError::InvalidRemoteUrl("missing host".into()));
    }
    if authority.contains('@') {
        return Err(ProjectError::InvalidRemoteUrl(
            "embedded URL credentials are forbidden".into(),
        ));
    }

    let (host, port) = parse_authority(authority)?;
    let host_check = host.trim_end_matches('.').to_ascii_lowercase();
    if host_check.is_empty() {
        return Err(ProjectError::InvalidRemoteUrl("empty host".into()));
    }
    if host_check == "localhost"
        || host_check.ends_with(".localhost")
        || host_check.ends_with(".local")
        || host_check.ends_with(".internal")
    {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "local/internal host {host_check:?} is forbidden"
        )));
    }

    if let Some(ip6_str) = host_check
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
    {
        let ip6: Ipv6Addr = ip6_str.parse().map_err(|_| {
            ProjectError::InvalidRemoteUrl(format!("invalid IPv6 literal {host:?}"))
        })?;
        reject_non_public_ipv6(ip6)?;
    } else if let Ok(ip4) = host_check.parse::<Ipv4Addr>() {
        reject_non_public_ipv4(ip4)?;
    } else {
        // Reject integer, hex, octal, or short-form numeric IPv4 literals (SSRF bypasses).
        if is_ambiguous_numeric_ipv4(&host_check) {
            return Err(ProjectError::InvalidRemoteUrl(format!(
                "ambiguous numeric IP literal {host_check:?} is forbidden"
            )));
        }
        validate_hostname(&host_check)?;
    }

    let path = if after_authority.is_empty() {
        "/".to_string()
    } else {
        let path_end = after_authority
            .find(['?', '#'])
            .unwrap_or(after_authority.len());
        let p = &after_authority[..path_end];
        if p.is_empty() {
            "/".to_string()
        } else {
            p.to_string()
        }
    };

    // Strip any URL fragment before surfacing the fetch URL.
    let without_fragment = after_authority.split('#').next().unwrap_or(after_authority);
    let normalized_url = match port {
        Some(p) => format!("https://{host_check}:{p}{without_fragment}"),
        None => format!("https://{host_check}{without_fragment}"),
    };

    Ok(ValidatedRemoteUrl {
        normalized_url,
        host: host_check,
        port,
        path,
    })
}

fn parse_authority(authority: &str) -> Result<(String, Option<u16>), ProjectError> {
    if authority.starts_with('[') {
        let close = authority
            .find(']')
            .ok_or_else(|| ProjectError::InvalidRemoteUrl("unclosed IPv6 bracket".into()))?;
        let host = authority[..=close].to_string();
        let tail = &authority[close + 1..];
        let port = if tail.is_empty() {
            None
        } else if let Some(port_str) = tail.strip_prefix(':') {
            Some(parse_port(port_str)?)
        } else {
            return Err(ProjectError::InvalidRemoteUrl(
                "invalid characters after IPv6 literal".into(),
            ));
        };
        Ok((host, port))
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        if h.contains(':') {
            return Err(ProjectError::InvalidRemoteUrl(
                "unbracketed IPv6 literal".into(),
            ));
        }
        Ok((h.to_string(), Some(parse_port(port_str)?)))
    } else {
        Ok((authority.to_string(), None))
    }
}

fn parse_port(port_str: &str) -> Result<u16, ProjectError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "invalid port {port_str:?}"
        )));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| ProjectError::InvalidRemoteUrl(format!("invalid port {port_str:?}")))?;
    if port == 0 {
        return Err(ProjectError::InvalidRemoteUrl("port 0 is forbidden".into()));
    }
    Ok(port)
}

fn is_numeric_ipv4_label(p: &str) -> bool {
    if p.is_empty() {
        return false;
    }
    if p.starts_with("0x") || p.starts_with("0X") {
        // Reject bare `0x` as well as `0x` followed by hex digits (`^0[xX][0-9a-fA-F]*$`).
        return p[2..].bytes().all(|b| b.is_ascii_hexdigit());
    }
    if p.len() > 1 && p.starts_with('0') && p[1..].bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        return true;
    }
    p.bytes().all(|b| b.is_ascii_digit())
}

fn is_ambiguous_numeric_ipv4(host: &str) -> bool {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    parts.iter().all(|p| is_numeric_ipv4_label(p))
}

fn validate_hostname(host: &str) -> Result<(), ProjectError> {
    if host.len() > 253 || host.starts_with('.') {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "invalid hostname {host:?}"
        )));
    }
    for label in host.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(ProjectError::InvalidRemoteUrl(format!(
                "invalid hostname label {label:?}"
            )));
        }
    }
    Ok(())
}

fn reject_non_public_ipv4(ip: Ipv4Addr) -> Result<(), ProjectError> {
    let o = ip.octets();
    let is_cgnat = o[0] == 100 && (64..=127).contains(&o[1]);
    let is_benchmark = o[0] == 198 && (o[1] == 18 || o[1] == 19);
    let is_doc = (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113);
    if ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || o[0] == 0
        || o[0] >= 240
        || is_cgnat
        || is_benchmark
        || is_doc
    {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "non-public IPv4 address {ip} is forbidden"
        )));
    }
    Ok(())
}

fn reject_non_public_ipv6(ip: Ipv6Addr) -> Result<(), ProjectError> {
    if ip.to_ipv4_mapped().is_some() {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "IPv4-mapped IPv6 address [{ip}] is forbidden"
        )));
    }
    let segs = ip.segments();
    let is_ipv4_translated = segs[0..6] == [0, 0, 0, 0, 0xffff, 0];
    // RFC 6052 well-known NAT64 prefix (64:ff9b::/96) and RFC 8215 local-use prefix (64:ff9b:1::/48).
    let is_nat64_well_known = segs[0..6] == [0x0064, 0xff9b, 0, 0, 0, 0];
    let is_nat64_local_use = segs[0..3] == [0x0064, 0xff9b, 0x0001];
    let is_unique_local = (segs[0] & 0xfe00) == 0xfc00;
    let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
    let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
    let is_6to4 = segs[0] == 0x2002;
    let is_doc = segs[0] == 0x2001 && segs[1] == 0x0db8;
    let is_ipv4_compat =
        segs[0..6] == [0, 0, 0, 0, 0, 0] && !ip.is_loopback() && !ip.is_unspecified();
    if ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || is_ipv4_translated
        || is_nat64_well_known
        || is_nat64_local_use
        || is_unique_local
        || is_link_local
        || is_site_local
        || is_6to4
        || is_doc
        || is_ipv4_compat
    {
        return Err(ProjectError::InvalidRemoteUrl(format!(
            "non-public IPv6 address [{ip}] is forbidden"
        )));
    }
    Ok(())
}
