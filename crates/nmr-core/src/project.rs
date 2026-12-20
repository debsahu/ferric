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

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::archive_io::{
    base64url_decode, base64url_encode, decode_f32_array, decode_f64_array, deflate_bytes,
    encode_f32_array, encode_f64_array, inflate_bytes_bounded, ArchiveError, ArrayCodec,
    ZipArchive, ZipCompression, ZipLimits, ZipWriter, FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME,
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

/// Maximum decompressed-to-compressed ratio allowed when decoding a `#p=v1:` fragment >= 64 KiB.
pub const SHARE_FRAGMENT_MAX_RATIO: f64 = 100.0;

/// Minimum decompressed JSON size before enforcing [`SHARE_FRAGMENT_MAX_RATIO`].
const SHARE_FRAGMENT_MIN_BOMB_CHECK_BYTES: usize = 64 * 1024;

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
        match self {
            Self::F32(v) => {
                let mut bytes = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                sha256_hex(&bytes)
            }
            Self::F64(v) => {
                let mut bytes = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                sha256_hex(&bytes)
            }
        }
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
            out.description = scrub_path_tokens(&out.description);
            out.session.load_warnings = out
                .session
                .load_warnings
                .iter()
                .map(|w| scrub_path_tokens(w))
                .collect();
            if let Some(ref mut mol) = out.small_molecule {
                scrub_json_paths(mol);
            }
            for spec in &mut out.spectra {
                if let AssetStorage::Linked {
                    ref mut relative_path,
                    ref mut original_path_hint,
                    ..
                } = spec.storage
                {
                    *original_path_hint = None;
                    *relative_path = sanitize_relative_path(relative_path);
                }
                if let Some(ref mut notes) = spec.notes {
                    *notes = scrub_path_tokens(notes);
                }
            }
            for ev in &mut out.provenance {
                ev.action = scrub_path_tokens(&ev.action);
                if let Some(ref mut note) = ev.note {
                    *note = scrub_path_tokens(note);
                }
            }
        }
        if opts.strip_authors {
            out.authors.clear();
            for ev in &mut out.provenance {
                ev.actor = None;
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
            for spec in &mut out.spectra {
                spec.notes = None;
            }
            for ev in &mut out.provenance {
                ev.note = None;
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
}

impl Default for SanitizeOptions {
    fn default() -> Self {
        Self {
            strip_absolute_paths: true,
            strip_authors: true,
            strip_timestamps: true,
            strip_private_notes: true,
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
                    }
                } else if let AssetStorage::Embedded { .. } = spec.storage {
                    let (rel, hint) = existing_link_fields(&spec.storage, &safe_id);
                    spec.storage = AssetStorage::Linked {
                        relative_path: rel,
                        original_path_hint: hint,
                        expected_sha256: spec.sha256.clone(),
                    };
                }
            }
            (StorageMode::Linked, maybe_data) => {
                let digest = if let Some(data) = maybe_data {
                    if spec.dims.is_empty() {
                        spec.dims = vec![data.len()];
                    }
                    data.sha256_hex()
                } else {
                    spec.sha256.clone()
                };
                spec.sha256 = digest.clone();
                let (rel, hint) = existing_link_fields(&spec.storage, &safe_id);
                spec.storage = AssetStorage::Linked {
                    relative_path: rel,
                    original_path_hint: hint,
                    expected_sha256: digest,
                };
            }
            (StorageMode::Embedded, Some(data)) => {
                let entry_path = format!("spectra/{idx:03}_{safe_id}.bin");
                embed_spectrum_data(&mut writer, &mut spec, &entry_path, &data)?;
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
                    embed_spectrum_data(&mut writer, &mut spec, &entry_path, &data)?;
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
    let session_json =
        serde_json::to_vec(&packed.session).map_err(|e| ProjectError::Json(e.to_string()))?;

    writer.add_deflated(MANIFEST_ENTRY_PATH, &manifest_json, 6)?;
    writer.add_deflated(SESSION_ENTRY_PATH, &session_json, 6)?;
    if let Some(ref mol) = packed.small_molecule {
        let mol_json = serde_json::to_vec(mol).map_err(|e| ProjectError::Json(e.to_string()))?;
        writer.add_deflated(MOLECULE_ENTRY_PATH, &mol_json, 6)?;
    }

    Ok(writer.finish()?)
}

/// Read only `manifest.json` from a `.ferric` archive without decoding session or bulk spectra.
pub fn inspect_project_bytes(bytes: &[u8]) -> Result<ProjectManifest, ProjectError> {
    inspect_project_bytes_with_limits(bytes, ZipLimits::default())
}

/// Read only `manifest.json` using explicit [`ZipLimits`].
pub fn inspect_project_bytes_with_limits(
    bytes: &[u8],
    limits: ZipLimits,
) -> Result<ProjectManifest, ProjectError> {
    let archive = ZipArchive::open_with_limits(bytes, limits)?;
    archive.verify_mimetype_first_any(&[FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME])?;
    let manifest_bytes = archive.read_entry(MANIFEST_ENTRY_PATH)?;
    let manifest: ProjectManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| ProjectError::Json(e.to_string()))?;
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
    let manifest_bytes = archive.read_entry(MANIFEST_ENTRY_PATH)?;
    let manifest: ProjectManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| ProjectError::Json(e.to_string()))?;
    if manifest.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            manifest.schema_version,
        ));
    }

    let session_bytes = archive.read_entry(SESSION_ENTRY_PATH)?;
    let session: WorkbenchSessionState =
        serde_json::from_slice(&session_bytes).map_err(|e| ProjectError::Json(e.to_string()))?;
    session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;

    let small_molecule = if archive.contains(MOLECULE_ENTRY_PATH) {
        let mol_bytes = archive.read_entry(MOLECULE_ENTRY_PATH)?;
        Some(serde_json::from_slice(&mol_bytes).map_err(|e| ProjectError::Json(e.to_string()))?)
    } else {
        None
    };

    let mut spectra = manifest.spectra.clone();
    for spec in &mut spectra {
        if let AssetStorage::Embedded {
            ref archive_path,
            codec,
            ref dims,
            byte_len,
        } = spec.storage
        {
            let expected_elems =
                checked_dims_product(dims).ok_or_else(|| ProjectError::InvalidDimensions {
                    spectrum_id: spec.id.clone(),
                    dims: dims.clone(),
                    actual_len: 0,
                })?;
            let encoded = archive.read_entry(archive_path)?;
            let data = match codec {
                ArrayCodec::RawF32Le
                | ArrayCodec::ShuffleDeltaDeflateF32
                | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
                    ArrayData::F32(decode_f32_array(&encoded, codec, expected_elems)?)
                }
                ArrayCodec::RawF64Le | ArrayCodec::ShuffleDeltaDeflateF64 => {
                    ArrayData::F64(decode_f64_array(&encoded, codec, expected_elems)?)
                }
            };
            if data.byte_len() != byte_len {
                return Err(ProjectError::Archive(ArchiveError::SizeMismatch {
                    name: archive_path.clone(),
                    expected: byte_len,
                    actual: data.byte_len(),
                }));
            }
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

fn embed_spectrum_data(
    writer: &mut ZipWriter,
    spec: &mut SpectrumAsset,
    entry_path: &str,
    data: &ArrayData,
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
    let codec = spec.codec_override.unwrap_or_else(|| data.default_codec());
    let encoded = match data {
        ArrayData::F32(vals) => encode_f32_array(vals, codec)?,
        ArrayData::F64(vals) => encode_f64_array(vals, codec)?,
    };
    let digest = match codec {
        ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
            // Digest matches the decoded payload stored in the archive so round-trip verification succeeds.
            let groomed = decode_f32_array(&encoded, codec, data.len())?;
            ArrayData::F32(groomed).sha256_hex()
        }
        _ => data.sha256_hex(),
    };
    // Already deflated codecs are stored uncompressed inside the ZIP to avoid wasted double-deflation.
    writer.add_entry(entry_path, &encoded, ZipCompression::Stored)?;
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
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':');
    if is_abs || trimmed.contains("..") || trimmed.contains('\\') {
        let base = trimmed
            .rsplit(['/', '\\'])
            .find(|seg| !seg.is_empty() && *seg != "." && *seg != "..")
            .unwrap_or("spectrum.bin");
        return base.to_string();
    }
    trimmed.to_string()
}

fn scrub_json_paths(value: &mut Value) {
    match value {
        Value::String(s) => {
            *s = scrub_path_tokens(s);
        }
        Value::Array(arr) => {
            for item in arr {
                scrub_json_paths(item);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                scrub_json_paths(v);
            }
        }
        _ => {}
    }
}

fn scrub_path_tokens(text: &str) -> String {
    const UNIX_PREFIXES: &[&str] = &[
        "/Users/",
        "/home/",
        "/tmp/",
        "/var/",
        "/private/",
        "/opt/",
        "/root/",
        "/mnt/",
        "/Volumes/",
        "/etc/",
    ];
    let mut out_parts = Vec::new();
    for token in text.split_whitespace() {
        let leading_len = token
            .find(|c: char| !matches!(c, '(' | '[' | '"' | '\''))
            .unwrap_or(token.len());
        let trailing_start = token
            .rfind(|c: char| !matches!(c, ')' | ']' | '"' | '\'' | ',' | ';'))
            .map(|i| i + token[i..].chars().next().map(char::len_utf8).unwrap_or(0))
            .unwrap_or(leading_len);
        let (lead, core, trail) = if leading_len <= trailing_start {
            (
                &token[..leading_len],
                &token[leading_len..trailing_start],
                &token[trailing_start..],
            )
        } else {
            ("", token, "")
        };
        let lower = core.to_ascii_lowercase();
        let is_unix_path = UNIX_PREFIXES.iter().any(|p| core.starts_with(p));
        let is_win_path = core.len() >= 3
            && core.as_bytes()[0].is_ascii_alphabetic()
            && core.as_bytes()[1] == b':'
            && (core.as_bytes()[2] == b'\\' || core.as_bytes()[2] == b'/');
        let is_file_url = lower.starts_with("file://");
        if is_unix_path || is_win_path || is_file_url {
            out_parts.push(format!("{lead}[redacted-path]{trail}"));
        } else {
            out_parts.push(token.to_string());
        }
    }
    if text.contains(char::is_whitespace) {
        out_parts.join(" ")
    } else if out_parts.len() == 1 {
        out_parts.into_iter().next().unwrap_or_default()
    } else {
        text.to_string()
    }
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

/// Attempt to locate missing linked spectra under `search_dirs` by filename + SHA-256 match.
#[cfg(not(target_arch = "wasm32"))]
pub fn relink_missing_spectra(
    project: &mut FerricProject,
    search_dirs: &[PathBuf],
) -> RelinkReport {
    let mut report = RelinkReport::default();

    for spec in &mut project.spectra {
        let AssetStorage::Linked {
            ref mut relative_path,
            ref mut original_path_hint,
            ref expected_sha256,
        } = spec.storage
        else {
            continue;
        };

        let target_name = Path::new(relative_path.as_str())
            .file_name()
            .or_else(|| {
                original_path_hint
                    .as_deref()
                    .and_then(|h| Path::new(h).file_name())
            })
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();

        if target_name.is_empty() {
            report.missing.push(spec.id.clone());
            continue;
        }

        let mut candidates = Vec::new();
        for dir in search_dirs {
            let direct = dir.join(relative_path.as_str());
            if direct.is_file() {
                candidates.push((dir.as_path(), direct));
            }
            collect_matching_files(dir, &target_name, 0, 3, &mut candidates);
        }

        // Deduplicate candidate paths preserving search-dir order.
        let mut seen = BTreeSet::new();
        candidates.retain(|(_, p)| seen.insert(p.clone()));

        let mut matched = false;
        for (root_dir, cand) in candidates {
            let Ok(bytes) = fs::read(&cand) else {
                continue;
            };
            let actual_sha = sha256_hex(&bytes);
            if actual_sha.eq_ignore_ascii_case(expected_sha256) {
                let rel = cand
                    .strip_prefix(root_dir)
                    .ok()
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|| target_name.clone());
                *relative_path = rel.clone();
                *original_path_hint = Some(cand.to_string_lossy().to_string());
                report.relinked.push(RelinkedSpectrum {
                    spectrum_id: spec.id.clone(),
                    matched_path: cand,
                    new_relative_path: rel,
                });
                matched = true;
                break;
            } else {
                report.hash_mismatches.push(RelinkHashMismatch {
                    spectrum_id: spec.id.clone(),
                    candidate_path: cand,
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
fn collect_matching_files<'a>(
    dir: &'a Path,
    file_name: &str,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<(&'a Path, PathBuf)>,
) {
    let mut stack = vec![(dir.to_path_buf(), depth)];
    while let Some((cur, d)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_file() {
                if path.file_name().and_then(|n| n.to_str()) == Some(file_name) {
                    out.push((dir, path));
                }
            } else if ft.is_dir() && d < max_depth {
                stack.push((path, d + 1));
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
            title: "GB1 / IDP HN Backbone (56 aa)".into(),
            category: "Protein Backbone".into(),
            description: "56-residue GB1 domain starter oriented around amide HN/N dispersion, contour presets, and backbone walk inspection."
                .into(),
            tags: vec!["protein".into(), "gb1".into(), "idp".into(), "hn".into()],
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
            500.0,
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
            "GB1 / IDP HN Backbone (56 aa)",
            "56-residue GB1 domain starter oriented around amide HN/N dispersion, contour presets, and backbone walk inspection.",
            "GB1",
            "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
            "data/fixtures/gb1_bmr7280_shifts.str",
            vec!["protein", "gb1", "idp", "hn"],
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
                "smiles": smiles,
                "solvent": solvent,
                "field_mhz": field_mhz / 4.0,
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

/// Encode a project snapshot (metadata, session, molecule, recipes) as a `#p=v1:` URL fragment.
pub fn encode_share_fragment(
    project: &FerricProject,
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
    let mut compact = project.clone();
    for spec in &mut compact.spectra {
        spec.inline_data = None;
    }
    compact.sync_manifest();

    let json_bytes = serde_json::to_vec(&compact).map_err(|e| ProjectError::Json(e.to_string()))?;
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
    let (json_bytes, exceeded) = inflate_bytes_bounded(&compressed, SHARE_FRAGMENT_MAX_JSON_BYTES)?;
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
    let mut project: FerricProject =
        serde_json::from_slice(&json_bytes).map_err(|e| ProjectError::Json(e.to_string()))?;
    if project.schema_version != PROJECT_SCHEMA_VERSION {
        return Err(ProjectError::UnsupportedSchemaVersion(
            project.schema_version,
        ));
    }
    project
        .session
        .validate_invariants()
        .map_err(ProjectError::InvalidSession)?;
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
    if trimmed.len() < 8 || !trimmed[..8].eq_ignore_ascii_case("https://") {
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

fn is_ambiguous_numeric_ipv4(host: &str) -> bool {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    parts.iter().all(|p| {
        !p.is_empty()
            && (p.bytes().all(|b| b.is_ascii_digit())
                || (p.starts_with("0x")
                    && p.len() > 2
                    && p[2..].bytes().all(|b| b.is_ascii_hexdigit())))
    })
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
    if let Some(mapped_v4) = ip.to_ipv4_mapped() {
        return reject_non_public_ipv4(mapped_v4);
    }
    let segs = ip.segments();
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
