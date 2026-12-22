//! Hardened pure-Rust ZIP archive I/O, scientific floating-point array codecs,
//! and unpadded RFC 4648 base64url encoding for `.ferric` project containers.
//!
//! Provenance: Clean-room implementation from public specifications and peer-reviewed literature:
//! - PKWARE `.ZIP` File Format Specification (`APPNOTE.TXT` 6.3.x) — local file headers,
//!   central directory, end-of-central-directory record, Stored (method 0), Deflate (method 8),
//!   and uncompressed entry #0 `mimetype` convention (offset 38 magic payload).
//! - Deutsch, P. (1996), RFC 1951 — DEFLATE Compressed Data Format (via `flate2` with
//!   `rust_backend` / `miniz_oxide`, MIT/Apache-2.0/Zlib, `wasm32`-compatible).
//! - IEEE-754 bit-plane XOR delta + byte-plane shuffling preconditioning for lossless
//!   floating-point compression.
//! - Zender, C. S. (2016), "Bit Grooming: statistically accurate precision-preserving
//!   quantization with compression, evaluated in the netCDF Operators (NCO, v4.4.8+)",
//!   *Geosci. Model Dev.* 9, 3199–3211 — alternating mantissa bit-shaving and bit-setting.
//! - Josefsson, S. (2006), RFC 4648 Section 5 — URL- and filename-safe unpadded base64url.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::io::{Read, Write};

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use serde::{Deserialize, Serialize};

/// Canonical MIME type stored uncompressed as entry #0 (`mimetype`) in `.ferric` archives.
pub const FERRIC_PROJECT_MIME: &str = "application/vnd.ferric.project+zip";

/// Canonical MIME type stored uncompressed as entry #0 (`mimetype`) in `.ferric-template` archives.
pub const FERRIC_TEMPLATE_MIME: &str = "application/vnd.ferric.template+zip";

/// Default maximum number of entries accepted when writing or reading a ZIP archive.
pub const DEFAULT_MAX_ENTRY_COUNT: usize = 1024;

/// Default maximum uncompressed size for any single ZIP entry (256 MiB).
pub const DEFAULT_MAX_ENTRY_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum decoded size for any JSON metadata entry in a `.ferric` archive (8 MiB).
pub const DEFAULT_MAX_JSON_ENTRY_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum total uncompressed size across all ZIP entries (256 MiB).
pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum allowed uncompressed-to-compressed ratio for bomb protection.
pub const DEFAULT_MAX_COMPRESSION_RATIO: f64 = 100.0;

/// Minimum uncompressed entry size before enforcing the compression-ratio bomb guard (64 KiB).
pub const DEFAULT_MIN_BOMB_CHECK_BYTES: u64 = 64 * 1024;

/// Default number of retained IEEE-754 `f32` mantissa bits for Zender (2016) bit-grooming.
pub const DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS: u8 = 12;

const ZIP_SIG_LOCAL_FILE_HEADER: u32 = 0x0403_4b50;
const ZIP_SIG_CENTRAL_DIR_HEADER: u32 = 0x0201_4b50;
const ZIP_SIG_EOCD: u32 = 0x0605_4b50;

const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;
const ZIP_VERSION_20: u16 = 20;
const ZIP_FLAG_ENCRYPTED: u16 = 0x0001;
const ZIP_FLAG_DATA_DESCRIPTOR: u16 = 0x0008;
const ZIP_FLAG_UTF8: u16 = 0x0800;

/// Error returned by hardened ZIP, array-codec, and base64url operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchiveError {
    InvalidZip(String),
    InvalidPath(String),
    DuplicateEntry(String),
    TooManyEntries {
        count: usize,
        max: usize,
    },
    EntryTooLarge {
        name: String,
        size: u64,
        limit: u64,
    },
    TotalTooLarge {
        size: u64,
        limit: u64,
    },
    CompressionBomb {
        name: String,
        compressed: u64,
        uncompressed: u64,
        max_ratio_x100: u64,
    },
    UnsupportedMethod {
        name: String,
        method: u16,
    },
    CrcMismatch {
        name: String,
        expected: u32,
        actual: u32,
    },
    SizeMismatch {
        name: String,
        expected: u64,
        actual: u64,
    },
    EntryNotFound(String),
    Io(String),
    Codec(String),
    NonFiniteFloat {
        index: usize,
        value_bits: String,
    },
    InvalidBase64(String),
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidZip(msg) => write!(f, "invalid ZIP archive: {msg}"),
            Self::InvalidPath(path) => write!(f, "unsafe or invalid archive entry path: {path:?}"),
            Self::DuplicateEntry(name) => write!(f, "duplicate archive entry: {name:?}"),
            Self::TooManyEntries { count, max } => {
                write!(f, "archive entry count {count} exceeds limit {max}")
            }
            Self::EntryTooLarge { name, size, limit } => {
                write!(f, "entry {name:?} size {size} bytes exceeds limit {limit}")
            }
            Self::TotalTooLarge { size, limit } => {
                write!(
                    f,
                    "archive total uncompressed size {size} bytes exceeds limit {limit}"
                )
            }
            Self::CompressionBomb {
                name,
                compressed,
                uncompressed,
                max_ratio_x100,
            } => write!(
                f,
                "entry {name:?} rejected as potential compression bomb ({compressed} -> {uncompressed} bytes, max ratio {:.2}x)",
                (*max_ratio_x100 as f64) / 100.0
            ),
            Self::UnsupportedMethod { name, method } => {
                write!(f, "entry {name:?} uses unsupported ZIP method {method}")
            }
            Self::CrcMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "CRC-32 mismatch for entry {name:?}: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::SizeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "size mismatch for entry {name:?}: expected {expected} bytes, got {actual}"
            ),
            Self::EntryNotFound(name) => write!(f, "archive entry not found: {name:?}"),
            Self::Io(msg) => write!(f, "archive I/O error: {msg}"),
            Self::Codec(msg) => write!(f, "array codec error: {msg}"),
            Self::NonFiniteFloat { index, value_bits } => {
                write!(
                    f,
                    "non-finite floating-point value at index {index} ({value_bits})"
                )
            }
            Self::InvalidBase64(msg) => write!(f, "invalid base64url input: {msg}"),
        }
    }
}

impl std::error::Error for ArchiveError {}

/// Configurable security bounds enforced by [`ZipArchive`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZipLimits {
    pub max_entries: usize,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
    pub max_compression_ratio: f64,
    pub min_bomb_check_bytes: u64,
}

impl Default for ZipLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ENTRY_COUNT,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_compression_ratio: DEFAULT_MAX_COMPRESSION_RATIO,
            min_bomb_check_bytes: DEFAULT_MIN_BOMB_CHECK_BYTES,
        }
    }
}

/// Compression method for entries written via [`ZipWriter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipCompression {
    /// Uncompressed ZIP method `0` (required for entry #0 `mimetype`).
    Stored,
    /// Raw RFC 1951 Deflate (ZIP method `8`) at level `0..=9`.
    Deflate(u32),
}

/// Compute standard IEEE 802.3 CRC-32 via `flate2::Crc`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(data);
    crc.sum()
}

/// Fold Unicode normalization (Latin-1 NFC->NFD and fullwidth ASCII), case, control, and
/// bidi/format characters so equivalent archive entry names collide in duplicate checks.
pub(crate) fn fold_archive_entry_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if is_archive_ignorable_char(ch) {
            continue;
        }
        // Fold fullwidth ASCII forms (U+FF01..=U+FF5E) to their ASCII equivalents.
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            if let Some(ascii) = char::from_u32(ch as u32 - 0xFEE0) {
                for lc in ascii.to_lowercase() {
                    out.push(lc);
                }
                continue;
            }
        }
        // Decompose common Latin-1 precomposed characters (e.g. NFC 'é' -> NFD "e\u{0301}").
        if let Some(decomp) = decompose_latin1_nfd(ch) {
            for d in decomp.chars() {
                for lc in d.to_lowercase() {
                    out.push(lc);
                }
            }
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn is_archive_ignorable_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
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
        )
}

fn decompose_latin1_nfd(ch: char) -> Option<&'static str> {
    match ch {
        '\u{00C0}' => Some("A\u{0300}"),
        '\u{00C1}' => Some("A\u{0301}"),
        '\u{00C2}' => Some("A\u{0302}"),
        '\u{00C3}' => Some("A\u{0303}"),
        '\u{00C4}' => Some("A\u{0308}"),
        '\u{00C5}' => Some("A\u{030A}"),
        '\u{00C7}' => Some("C\u{0327}"),
        '\u{00C8}' => Some("E\u{0300}"),
        '\u{00C9}' => Some("E\u{0301}"),
        '\u{00CA}' => Some("E\u{0302}"),
        '\u{00CB}' => Some("E\u{0308}"),
        '\u{00CC}' => Some("I\u{0300}"),
        '\u{00CD}' => Some("I\u{0301}"),
        '\u{00CE}' => Some("I\u{0302}"),
        '\u{00CF}' => Some("I\u{0308}"),
        '\u{00D1}' => Some("N\u{0303}"),
        '\u{00D2}' => Some("O\u{0300}"),
        '\u{00D3}' => Some("O\u{0301}"),
        '\u{00D4}' => Some("O\u{0302}"),
        '\u{00D5}' => Some("O\u{0303}"),
        '\u{00D6}' => Some("O\u{0308}"),
        '\u{00D9}' => Some("U\u{0300}"),
        '\u{00DA}' => Some("U\u{0301}"),
        '\u{00DB}' => Some("U\u{0302}"),
        '\u{00DC}' => Some("U\u{0308}"),
        '\u{00DD}' => Some("Y\u{0301}"),
        '\u{00E0}' => Some("a\u{0300}"),
        '\u{00E1}' => Some("a\u{0301}"),
        '\u{00E2}' => Some("a\u{0302}"),
        '\u{00E3}' => Some("a\u{0303}"),
        '\u{00E4}' => Some("a\u{0308}"),
        '\u{00E5}' => Some("a\u{030A}"),
        '\u{00E7}' => Some("c\u{0327}"),
        '\u{00E8}' => Some("e\u{0300}"),
        '\u{00E9}' => Some("e\u{0301}"),
        '\u{00EA}' => Some("e\u{0302}"),
        '\u{00EB}' => Some("e\u{0308}"),
        '\u{00EC}' => Some("i\u{0300}"),
        '\u{00ED}' => Some("i\u{0301}"),
        '\u{00EE}' => Some("i\u{0302}"),
        '\u{00EF}' => Some("i\u{0308}"),
        '\u{00F1}' => Some("n\u{0303}"),
        '\u{00F2}' => Some("o\u{0300}"),
        '\u{00F3}' => Some("o\u{0301}"),
        '\u{00F4}' => Some("o\u{0302}"),
        '\u{00F5}' => Some("o\u{0303}"),
        '\u{00F6}' => Some("o\u{0308}"),
        '\u{00F9}' => Some("u\u{0300}"),
        '\u{00FA}' => Some("u\u{0301}"),
        '\u{00FB}' => Some("u\u{0302}"),
        '\u{00FC}' => Some("u\u{0308}"),
        '\u{00FD}' => Some("y\u{0301}"),
        '\u{00FF}' => Some("y\u{0308}"),
        _ => None,
    }
}

/// Validate a ZIP entry path against zip-slip, Windows drive prefixes, backslashes, and NULs.
pub fn validate_zip_entry_path(path: &str) -> Result<(), ArchiveError> {
    if path.is_empty() {
        return Err(ArchiveError::InvalidPath(path.to_string()));
    }
    if path.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(ArchiveError::InvalidPath(path.to_string()));
    }
    if path.contains('\\') || path.starts_with('/') || path.ends_with('/') {
        return Err(ArchiveError::InvalidPath(path.to_string()));
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(ArchiveError::InvalidPath(path.to_string()));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(ArchiveError::InvalidPath(path.to_string()));
        }
        // Reject Windows drive prefix inside any segment (defensive against mixed parsers).
        let sb = segment.as_bytes();
        if sb.len() >= 2 && sb[0].is_ascii_alphabetic() && sb[1] == b':' {
            return Err(ArchiveError::InvalidPath(path.to_string()));
        }
    }
    Ok(())
}

struct PendingZipEntry {
    name: String,
    method: u16,
    flags: u16,
    crc32: u32,
    uncompressed_size: u32,
    payload: Vec<u8>,
}

/// Minimal hardened pure-Rust ZIP writer supporting Stored (0) and Deflate (8).
pub struct ZipWriter {
    entries: Vec<PendingZipEntry>,
    seen_lower: BTreeSet<String>,
    max_entries: usize,
    total_uncompressed: u64,
    max_total_bytes: u64,
}

impl Default for ZipWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl ZipWriter {
    /// Create an empty writer using [`ZipLimits::default`] bounds.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            seen_lower: BTreeSet::new(),
            max_entries: DEFAULT_MAX_ENTRY_COUNT,
            total_uncompressed: 0,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
        }
    }

    /// Create a writer with entry #0 `mimetype` stored uncompressed (`application/vnd.ferric.project+zip`).
    pub fn new_ferric_project() -> Result<Self, ArchiveError> {
        Self::with_mimetype(FERRIC_PROJECT_MIME)
    }

    /// Create a writer with entry #0 `mimetype` stored uncompressed (`application/vnd.ferric.template+zip`).
    pub fn new_ferric_template() -> Result<Self, ArchiveError> {
        Self::with_mimetype(FERRIC_TEMPLATE_MIME)
    }

    /// Create a writer with entry #0 `mimetype` stored uncompressed with `mime`.
    pub fn with_mimetype(mime: &str) -> Result<Self, ArchiveError> {
        let mut writer = Self::new();
        writer.add_stored("mimetype", mime.as_bytes())?;
        Ok(writer)
    }

    /// Override entry-count and total-byte caps on the writer.
    pub fn with_limits(mut self, max_entries: usize, max_total_bytes: u64) -> Self {
        self.max_entries = max_entries;
        self.max_total_bytes = max_total_bytes;
        self
    }

    /// Add an uncompressed (Stored, method 0) entry.
    pub fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<(), ArchiveError> {
        self.add_entry(name, data, ZipCompression::Stored)
    }

    /// Add a raw Deflate-compressed (method 8) entry at level `0..=9`.
    pub fn add_deflated(
        &mut self,
        name: &str,
        data: &[u8],
        level: u32,
    ) -> Result<(), ArchiveError> {
        self.add_entry(name, data, ZipCompression::Deflate(level.min(9)))
    }

    /// Add an entry using already-deflated RFC 1951 payload bytes (avoids double-deflation when
    /// callers pre-check compression ratio).
    pub(crate) fn add_predeflated(
        &mut self,
        name: &str,
        uncompressed: &[u8],
        compressed: Vec<u8>,
    ) -> Result<(), ArchiveError> {
        validate_zip_entry_path(name)?;
        if self.entries.len() >= self.max_entries {
            return Err(ArchiveError::TooManyEntries {
                count: self.entries.len() + 1,
                max: self.max_entries,
            });
        }
        let lower = fold_archive_entry_key(name);
        if !self.seen_lower.insert(lower) {
            return Err(ArchiveError::DuplicateEntry(name.to_string()));
        }
        if name.len() > u16::MAX as usize {
            return Err(ArchiveError::InvalidPath(format!(
                "path too long ({} bytes)",
                name.len()
            )));
        }
        let raw_len = uncompressed.len() as u64;
        if raw_len > u32::MAX as u64 {
            return Err(ArchiveError::EntryTooLarge {
                name: name.to_string(),
                size: raw_len,
                limit: u32::MAX as u64,
            });
        }
        let new_total =
            self.total_uncompressed
                .checked_add(raw_len)
                .ok_or(ArchiveError::TotalTooLarge {
                    size: u64::MAX,
                    limit: self.max_total_bytes,
                })?;
        if new_total > self.max_total_bytes {
            return Err(ArchiveError::TotalTooLarge {
                size: new_total,
                limit: self.max_total_bytes,
            });
        }
        if compressed.len() > u32::MAX as usize {
            return Err(ArchiveError::EntryTooLarge {
                name: name.to_string(),
                size: compressed.len() as u64,
                limit: u32::MAX as u64,
            });
        }
        let checksum = crc32(uncompressed);
        let flags = if name.is_ascii() { 0 } else { ZIP_FLAG_UTF8 };
        self.total_uncompressed = new_total;
        self.entries.push(PendingZipEntry {
            name: name.to_string(),
            method: ZIP_METHOD_DEFLATE,
            flags,
            crc32: checksum,
            uncompressed_size: raw_len as u32,
            payload: compressed,
        });
        Ok(())
    }

    /// Add an entry with explicit compression method after enforcing path, cap, and duplicate checks.
    pub fn add_entry(
        &mut self,
        name: &str,
        data: &[u8],
        compression: ZipCompression,
    ) -> Result<(), ArchiveError> {
        validate_zip_entry_path(name)?;
        if self.entries.len() >= self.max_entries {
            return Err(ArchiveError::TooManyEntries {
                count: self.entries.len() + 1,
                max: self.max_entries,
            });
        }
        let lower = fold_archive_entry_key(name);
        if !self.seen_lower.insert(lower) {
            return Err(ArchiveError::DuplicateEntry(name.to_string()));
        }
        if name.len() > u16::MAX as usize {
            return Err(ArchiveError::InvalidPath(format!(
                "path too long ({} bytes)",
                name.len()
            )));
        }
        let raw_len = data.len() as u64;
        if raw_len > u32::MAX as u64 {
            return Err(ArchiveError::EntryTooLarge {
                name: name.to_string(),
                size: raw_len,
                limit: u32::MAX as u64,
            });
        }
        let new_total =
            self.total_uncompressed
                .checked_add(raw_len)
                .ok_or(ArchiveError::TotalTooLarge {
                    size: u64::MAX,
                    limit: self.max_total_bytes,
                })?;
        if new_total > self.max_total_bytes {
            return Err(ArchiveError::TotalTooLarge {
                size: new_total,
                limit: self.max_total_bytes,
            });
        }

        let checksum = crc32(data);
        let (method, payload) = match compression {
            ZipCompression::Stored => (ZIP_METHOD_STORED, data.to_vec()),
            ZipCompression::Deflate(level) => {
                let mut encoder = DeflateEncoder::new(Vec::new(), Compression::new(level.min(9)));
                encoder
                    .write_all(data)
                    .map_err(|e| ArchiveError::Io(e.to_string()))?;
                let compressed = encoder
                    .finish()
                    .map_err(|e| ArchiveError::Io(e.to_string()))?;
                (ZIP_METHOD_DEFLATE, compressed)
            }
        };
        if payload.len() > u32::MAX as usize {
            return Err(ArchiveError::EntryTooLarge {
                name: name.to_string(),
                size: payload.len() as u64,
                limit: u32::MAX as u64,
            });
        }

        let flags = if name.is_ascii() { 0 } else { ZIP_FLAG_UTF8 };
        self.total_uncompressed = new_total;
        self.entries.push(PendingZipEntry {
            name: name.to_string(),
            method,
            flags,
            crc32: checksum,
            uncompressed_size: raw_len as u32,
            payload,
        });
        Ok(())
    }

    /// Finalize and emit the complete ZIP container bytes.
    pub fn finish(self) -> Result<Vec<u8>, ArchiveError> {
        let entry_count = self.entries.len();
        if entry_count > u16::MAX as usize {
            return Err(ArchiveError::TooManyEntries {
                count: entry_count,
                max: u16::MAX as usize,
            });
        }

        let mut out = Vec::new();
        let mut cd_records: Vec<(u32, &PendingZipEntry)> = Vec::with_capacity(entry_count);

        for entry in &self.entries {
            let offset = u32::try_from(out.len()).map_err(|_| {
                ArchiveError::InvalidZip("archive exceeds 32-bit ZIP offset limit".to_string())
            })?;
            let name_bytes = entry.name.as_bytes();
            let name_len = name_bytes.len() as u16;
            let comp_len = entry.payload.len() as u32;

            // Local file header (30 bytes + filename, zero extra field so entry #0 payload starts at byte 38).
            out.extend_from_slice(&ZIP_SIG_LOCAL_FILE_HEADER.to_le_bytes());
            out.extend_from_slice(&ZIP_VERSION_20.to_le_bytes());
            out.extend_from_slice(&entry.flags.to_le_bytes());
            out.extend_from_slice(&entry.method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time (deterministic 0)
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date (deterministic 0)
            out.extend_from_slice(&entry.crc32.to_le_bytes());
            out.extend_from_slice(&comp_len.to_le_bytes());
            out.extend_from_slice(&entry.uncompressed_size.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len = 0
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&entry.payload);

            cd_records.push((offset, entry));
        }

        let cd_offset = u32::try_from(out.len()).map_err(|_| {
            ArchiveError::InvalidZip("central directory exceeds 32-bit ZIP limit".to_string())
        })?;

        for (local_offset, entry) in cd_records {
            let name_bytes = entry.name.as_bytes();
            let name_len = name_bytes.len() as u16;
            let comp_len = entry.payload.len() as u32;

            out.extend_from_slice(&ZIP_SIG_CENTRAL_DIR_HEADER.to_le_bytes());
            out.extend_from_slice(&ZIP_VERSION_20.to_le_bytes()); // version made by
            out.extend_from_slice(&ZIP_VERSION_20.to_le_bytes()); // version needed
            out.extend_from_slice(&entry.flags.to_le_bytes());
            out.extend_from_slice(&entry.method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // mod time
            out.extend_from_slice(&0u16.to_le_bytes()); // mod date
            out.extend_from_slice(&entry.crc32.to_le_bytes());
            out.extend_from_slice(&comp_len.to_le_bytes());
            out.extend_from_slice(&entry.uncompressed_size.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(&0u16.to_le_bytes()); // comment len
            out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
            out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            out.extend_from_slice(&local_offset.to_le_bytes());
            out.extend_from_slice(name_bytes);
        }

        let cd_size =
            u32::try_from(out.len().saturating_sub(cd_offset as usize)).map_err(|_| {
                ArchiveError::InvalidZip(
                    "central directory size exceeds 32-bit ZIP limit".to_string(),
                )
            })?;
        let count_u16 = entry_count as u16;

        out.extend_from_slice(&ZIP_SIG_EOCD.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number
        out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
        out.extend_from_slice(&count_u16.to_le_bytes());
        out.extend_from_slice(&count_u16.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len

        Ok(out)
    }
}

/// Central-directory metadata for a single validated ZIP entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipEntryMeta {
    pub name: String,
    pub method: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
    data_offset: u64,
}

/// Hardened zero-copy reader over an in-memory ZIP archive buffer.
pub struct ZipArchive<'a> {
    data: &'a [u8],
    limits: ZipLimits,
    entries: Vec<ZipEntryMeta>,
    by_name: HashMap<String, usize>,
}

impl<'a> ZipArchive<'a> {
    /// Parse and validate central directory metadata using [`ZipLimits::default`].
    pub fn open(data: &'a [u8]) -> Result<Self, ArchiveError> {
        Self::open_with_limits(data, ZipLimits::default())
    }

    /// Parse and validate central directory metadata using caller-supplied [`ZipLimits`].
    pub fn open_with_limits(data: &'a [u8], limits: ZipLimits) -> Result<Self, ArchiveError> {
        if data.len() < 22 {
            return Err(ArchiveError::InvalidZip("buffer shorter than EOCD".into()));
        }
        let eocd_offset = find_eocd_offset(data)?;
        let eocd = &data[eocd_offset..];
        let disk_no = read_u16_le(eocd, 4)?;
        let cd_disk = read_u16_le(eocd, 6)?;
        let entries_on_disk = read_u16_le(eocd, 8)?;
        let total_entries = read_u16_le(eocd, 10)?;
        let cd_size = read_u32_le(eocd, 12)?;
        let cd_offset = read_u32_le(eocd, 16)?;

        if disk_no != 0 || cd_disk != 0 || entries_on_disk != total_entries {
            return Err(ArchiveError::InvalidZip(
                "multi-disk ZIP archives are not supported".into(),
            ));
        }
        if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
            return Err(ArchiveError::InvalidZip(
                "ZIP64 archives are not supported".into(),
            ));
        }
        let count = total_entries as usize;
        if count > limits.max_entries {
            return Err(ArchiveError::TooManyEntries {
                count,
                max: limits.max_entries,
            });
        }
        let cd_start = cd_offset as usize;
        let cd_end = cd_start
            .checked_add(cd_size as usize)
            .ok_or_else(|| ArchiveError::InvalidZip("central directory overflow".into()))?;
        if cd_end > eocd_offset {
            return Err(ArchiveError::InvalidZip(
                "central directory extends past EOCD".into(),
            ));
        }

        let mut cursor = cd_start;
        let mut total_uncompressed: u64 = 0;
        let mut entries = Vec::with_capacity(count);
        let mut by_name = HashMap::with_capacity(count);
        let mut seen_lower = BTreeSet::new();

        for _ in 0..count {
            if cursor + 46 > cd_end {
                return Err(ArchiveError::InvalidZip(
                    "truncated central directory entry".into(),
                ));
            }
            let sig = read_u32_le(data, cursor)?;
            if sig != ZIP_SIG_CENTRAL_DIR_HEADER {
                return Err(ArchiveError::InvalidZip(
                    "bad central directory signature".into(),
                ));
            }
            let flags = read_u16_le(data, cursor + 8)?;
            if flags & ZIP_FLAG_ENCRYPTED != 0 {
                return Err(ArchiveError::InvalidZip(
                    "encrypted ZIP entries are not supported".into(),
                ));
            }
            if flags & ZIP_FLAG_DATA_DESCRIPTOR != 0 {
                return Err(ArchiveError::InvalidZip(
                    "streaming data-descriptor entries are not supported".into(),
                ));
            }
            let method = read_u16_le(data, cursor + 10)?;
            let expected_crc = read_u32_le(data, cursor + 16)?;
            let comp_size = read_u32_le(data, cursor + 20)? as u64;
            let uncomp_size = read_u32_le(data, cursor + 24)? as u64;
            let name_len = read_u16_le(data, cursor + 28)? as usize;
            let extra_len = read_u16_le(data, cursor + 30)? as usize;
            let comment_len = read_u16_le(data, cursor + 32)? as usize;
            let local_offset = read_u32_le(data, cursor + 42)? as usize;

            let name_start = cursor + 46;
            let name_end = name_start
                .checked_add(name_len)
                .ok_or_else(|| ArchiveError::InvalidZip("entry name overflow".into()))?;
            let entry_end = name_end
                .checked_add(extra_len)
                .and_then(|v| v.checked_add(comment_len))
                .ok_or_else(|| {
                    ArchiveError::InvalidZip("central directory length overflow".into())
                })?;
            if entry_end > cd_end {
                return Err(ArchiveError::InvalidZip(
                    "central directory variable fields out of bounds".into(),
                ));
            }
            let name = std::str::from_utf8(&data[name_start..name_end])
                .map_err(|_| ArchiveError::InvalidZip("non-UTF-8 entry name".into()))?
                .to_string();
            validate_zip_entry_path(&name)?;

            if method != ZIP_METHOD_STORED && method != ZIP_METHOD_DEFLATE {
                return Err(ArchiveError::UnsupportedMethod { name, method });
            }
            let lower = fold_archive_entry_key(&name);
            if !seen_lower.insert(lower) {
                return Err(ArchiveError::DuplicateEntry(name));
            }
            if uncomp_size > limits.max_entry_bytes {
                return Err(ArchiveError::EntryTooLarge {
                    name,
                    size: uncomp_size,
                    limit: limits.max_entry_bytes,
                });
            }
            total_uncompressed =
                total_uncompressed
                    .checked_add(uncomp_size)
                    .ok_or(ArchiveError::TotalTooLarge {
                        size: u64::MAX,
                        limit: limits.max_total_bytes,
                    })?;
            if total_uncompressed > limits.max_total_bytes {
                return Err(ArchiveError::TotalTooLarge {
                    size: total_uncompressed,
                    limit: limits.max_total_bytes,
                });
            }
            check_bomb_ratio(&name, comp_size, uncomp_size, &limits)?;

            // Validate matching local file header before trusting payload offsets.
            let lh_end = local_offset
                .checked_add(30)
                .ok_or_else(|| ArchiveError::InvalidZip("local header overflow".into()))?;
            if lh_end > cd_start {
                return Err(ArchiveError::InvalidZip(
                    "local file header out of bounds".into(),
                ));
            }
            if read_u32_le(data, local_offset)? != ZIP_SIG_LOCAL_FILE_HEADER {
                return Err(ArchiveError::InvalidZip(
                    "bad local file header signature".into(),
                ));
            }
            let lh_flags = read_u16_le(data, local_offset + 6)?;
            let lh_method = read_u16_le(data, local_offset + 8)?;
            if lh_flags & ZIP_FLAG_ENCRYPTED != 0 || lh_flags & ZIP_FLAG_DATA_DESCRIPTOR != 0 {
                return Err(ArchiveError::InvalidZip(
                    "unsupported local file header flags".into(),
                ));
            }
            if lh_method != method {
                return Err(ArchiveError::InvalidZip(format!(
                    "local/central method mismatch for {name:?}"
                )));
            }
            let lh_crc = read_u32_le(data, local_offset + 14)?;
            let lh_comp_size = read_u32_le(data, local_offset + 18)? as u64;
            let lh_uncomp_size = read_u32_le(data, local_offset + 22)? as u64;
            if lh_crc != expected_crc {
                return Err(ArchiveError::InvalidZip(format!(
                    "local/central CRC-32 mismatch for {name:?}"
                )));
            }
            if lh_comp_size != comp_size {
                return Err(ArchiveError::InvalidZip(format!(
                    "local/central compressed size mismatch for {name:?}"
                )));
            }
            if lh_uncomp_size != uncomp_size {
                return Err(ArchiveError::InvalidZip(format!(
                    "local/central uncompressed size mismatch for {name:?}"
                )));
            }
            let lh_name_len = read_u16_le(data, local_offset + 26)? as usize;
            let lh_extra_len = read_u16_le(data, local_offset + 28)? as usize;
            let lh_name_start = lh_end;
            let lh_name_end = lh_name_start
                .checked_add(lh_name_len)
                .ok_or_else(|| ArchiveError::InvalidZip("local name overflow".into()))?;
            let data_start = lh_name_end
                .checked_add(lh_extra_len)
                .ok_or_else(|| ArchiveError::InvalidZip("local extra overflow".into()))?;
            let data_end = data_start
                .checked_add(comp_size as usize)
                .ok_or_else(|| ArchiveError::InvalidZip("entry payload overflow".into()))?;
            if data_end > cd_start {
                return Err(ArchiveError::InvalidZip(format!(
                    "payload for {name:?} extends past central directory"
                )));
            }
            let lh_name = std::str::from_utf8(&data[lh_name_start..lh_name_end])
                .map_err(|_| ArchiveError::InvalidZip("non-UTF-8 local entry name".into()))?;
            if lh_name != name {
                return Err(ArchiveError::InvalidZip(format!(
                    "local/central name mismatch: {lh_name:?} != {name:?}"
                )));
            }

            let idx = entries.len();
            by_name.insert(name.clone(), idx);
            entries.push(ZipEntryMeta {
                name,
                method,
                crc32: expected_crc,
                compressed_size: comp_size,
                uncompressed_size: uncomp_size,
                local_header_offset: local_offset as u64,
                data_offset: data_start as u64,
            });
            cursor = entry_end;
        }
        if cursor != cd_end {
            return Err(ArchiveError::InvalidZip(
                "trailing bytes inside central directory".into(),
            ));
        }

        Ok(Self {
            data,
            limits,
            entries,
            by_name,
        })
    }

    /// Return metadata for all entries in archive order.
    pub fn entries(&self) -> &[ZipEntryMeta] {
        &self.entries
    }

    /// Return `true` if `name` is present in the central directory.
    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// Look up entry metadata by exact path.
    pub fn entry_meta(&self, name: &str) -> Option<&ZipEntryMeta> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    /// Verify entry #0 is stored uncompressed `mimetype` matching `expected_mime`.
    pub fn verify_mimetype_first(&self, expected_mime: &str) -> Result<(), ArchiveError> {
        self.verify_mimetype_first_any(&[expected_mime])?;
        Ok(())
    }

    /// Verify entry #0 is stored uncompressed `mimetype` matching one of `allowed_mimes`.
    pub fn verify_mimetype_first_any(
        &self,
        allowed_mimes: &[&str],
    ) -> Result<String, ArchiveError> {
        let first = self
            .entries
            .first()
            .ok_or_else(|| ArchiveError::InvalidZip("archive is empty".into()))?;
        if first.name != "mimetype" {
            return Err(ArchiveError::InvalidZip(format!(
                "entry #0 must be \"mimetype\", found {:?}",
                first.name
            )));
        }
        if first.method != ZIP_METHOD_STORED {
            return Err(ArchiveError::InvalidZip(
                "entry #0 \"mimetype\" must be stored uncompressed (method 0)".into(),
            ));
        }
        let mime_bytes = self.read_entry("mimetype")?;
        let mime = std::str::from_utf8(&mime_bytes)
            .map_err(|_| ArchiveError::InvalidZip("mimetype entry is not valid UTF-8".into()))?;
        if !allowed_mimes.contains(&mime) {
            return Err(ArchiveError::InvalidZip(format!(
                "unexpected mimetype payload: {mime:?}"
            )));
        }
        Ok(mime.to_string())
    }

    /// Read, decompress (if Deflate), bound-check, and CRC-32 verify an entry by exact path.
    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>, ArchiveError> {
        self.read_entry_with_limit(name, self.limits.max_entry_bytes)
    }

    /// Read, decompress (if Deflate), bound-check against `min(self.limits.max_entry_bytes, max_entry_bytes)`,
    /// and CRC-32 verify an entry by exact path before allocating or inflating.
    pub fn read_entry_with_limit(
        &self,
        name: &str,
        max_entry_bytes: u64,
    ) -> Result<Vec<u8>, ArchiveError> {
        let &idx = self
            .by_name
            .get(name)
            .ok_or_else(|| ArchiveError::EntryNotFound(name.to_string()))?;
        let meta = &self.entries[idx];
        let effective_limit = self.limits.max_entry_bytes.min(max_entry_bytes);
        if meta.uncompressed_size > effective_limit {
            return Err(ArchiveError::EntryTooLarge {
                name: meta.name.clone(),
                size: meta.uncompressed_size,
                limit: effective_limit,
            });
        }
        let start = meta.data_offset as usize;
        let end = start + meta.compressed_size as usize;
        let raw = &self.data[start..end];

        let out = match meta.method {
            ZIP_METHOD_STORED => {
                if meta.compressed_size != meta.uncompressed_size {
                    return Err(ArchiveError::SizeMismatch {
                        name: meta.name.clone(),
                        expected: meta.uncompressed_size,
                        actual: meta.compressed_size,
                    });
                }
                raw.to_vec()
            }
            ZIP_METHOD_DEFLATE => {
                let cap = meta.uncompressed_size.min(effective_limit);
                let mut decoder = DeflateDecoder::new(raw).take(cap.saturating_add(1));
                let mut buf = Vec::with_capacity(cap.min(1024 * 1024) as usize);
                decoder.read_to_end(&mut buf).map_err(|e| {
                    ArchiveError::InvalidZip(format!("deflate error in {name:?}: {e}"))
                })?;
                let actual = buf.len() as u64;
                if actual > effective_limit {
                    return Err(ArchiveError::EntryTooLarge {
                        name: meta.name.clone(),
                        size: actual,
                        limit: effective_limit,
                    });
                }
                check_bomb_ratio(&meta.name, meta.compressed_size, actual, &self.limits)?;
                if actual != meta.uncompressed_size {
                    return Err(ArchiveError::SizeMismatch {
                        name: meta.name.clone(),
                        expected: meta.uncompressed_size,
                        actual,
                    });
                }
                buf
            }
            other => {
                return Err(ArchiveError::UnsupportedMethod {
                    name: meta.name.clone(),
                    method: other,
                });
            }
        };

        let actual_crc = crc32(&out);
        if actual_crc != meta.crc32 {
            return Err(ArchiveError::CrcMismatch {
                name: meta.name.clone(),
                expected: meta.crc32,
                actual: actual_crc,
            });
        }
        Ok(out)
    }
}

fn find_eocd_offset(data: &[u8]) -> Result<usize, ArchiveError> {
    let min_pos = data.len().saturating_sub(22 + u16::MAX as usize);
    let mut pos = data.len() - 22;
    loop {
        if read_u32_le(data, pos)? == ZIP_SIG_EOCD {
            let comment_len = read_u16_le(data, pos + 20)? as usize;
            if pos + 22 + comment_len == data.len() {
                return Ok(pos);
            }
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    Err(ArchiveError::InvalidZip("EOCD record not found".into()))
}

pub(crate) fn check_bomb_ratio(
    name: &str,
    compressed: u64,
    uncompressed: u64,
    limits: &ZipLimits,
) -> Result<(), ArchiveError> {
    if uncompressed < limits.min_bomb_check_bytes {
        return Ok(());
    }
    let ratio = if compressed == 0 {
        f64::INFINITY
    } else {
        (uncompressed as f64) / (compressed as f64)
    };
    if !limits.max_compression_ratio.is_finite()
        || limits.max_compression_ratio <= 0.0
        || ratio > limits.max_compression_ratio
    {
        return Err(ArchiveError::CompressionBomb {
            name: name.to_string(),
            compressed,
            uncompressed,
            max_ratio_x100: (limits.max_compression_ratio.max(0.0) * 100.0).round() as u64,
        });
    }
    Ok(())
}

#[inline]
fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, ArchiveError> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or_else(|| ArchiveError::InvalidZip("unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, ArchiveError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| ArchiveError::InvalidZip("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

// ============================================================================
// Scientific Floating-Point Array Codecs & Hygiene
// ============================================================================

/// Encoding codec for bulk spectral `f32`/`f64` arrays stored inside `.ferric` archives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArrayCodec {
    /// Uncompressed little-endian IEEE-754 `f32`.
    RawF32Le,
    /// Uncompressed little-endian IEEE-754 `f64`.
    RawF64Le,
    /// Lossless bit-exact `f32`: IEEE-754 bit XOR + byte-plane shuffle + Deflate-6.
    #[default]
    ShuffleDeltaDeflateF32,
    /// Lossless bit-exact `f64`: IEEE-754 bit XOR + byte-plane shuffle + Deflate-6.
    ShuffleDeltaDeflateF64,
    /// Opt-in lossy Zender (2016) alternating bit-groomed `f32` + XOR + byte-plane shuffle + Deflate-9.
    BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits: u8 },
}

impl ArrayCodec {
    /// Default opt-in bit-grooming codec retaining `12` IEEE-754 `f32` mantissa bits.
    pub const fn bit_groomed_f32_default() -> Self {
        Self::BitGroomedShuffleDeltaDeflateF32 {
            keep_mantissa_bits: DEFAULT_BIT_GROOM_KEEP_MANTISSA_BITS,
        }
    }

    /// Element byte width (`4` for `f32`, `8` for `f64`).
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::RawF32Le
            | Self::ShuffleDeltaDeflateF32
            | Self::BitGroomedShuffleDeltaDeflateF32 { .. } => 4,
            Self::RawF64Le | Self::ShuffleDeltaDeflateF64 => 8,
        }
    }
}

/// Reject any `NaN` or `±Inf` value in an `f32` slice.
pub fn validate_finite_f32(values: &[f32]) -> Result<(), ArchiveError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArchiveError::NonFiniteFloat {
                index,
                value_bits: format!("f32:{v} ({:#010x})", v.to_bits()),
            });
        }
    }
    Ok(())
}

/// Reject any `NaN` or `±Inf` value in an `f64` slice.
pub fn validate_finite_f64(values: &[f64]) -> Result<(), ArchiveError> {
    for (index, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArchiveError::NonFiniteFloat {
                index,
                value_bits: format!("f64:{v} ({:#018x})", v.to_bits()),
            });
        }
    }
    Ok(())
}

/// Apply Zender (2016) alternating bit-grooming (even: shave/zero LSBs, odd: set LSBs to 1)
/// while leaving exact zeros (`±0.0`), subnormals, and non-finite values untouched.
fn bit_groom_f32_bits(value: f32, index: usize, keep_mantissa_bits: u8) -> u32 {
    let bits = value.to_bits();
    if !value.is_finite() || (bits & 0x7fff_ffff) == 0 || (bits & 0x7f80_0000) == 0 {
        return bits;
    }
    let drop_bits = 23u32.saturating_sub(keep_mantissa_bits as u32);
    if drop_bits == 0 {
        return bits;
    }
    let keep_mask = !0u32 << drop_bits;
    if index.is_multiple_of(2) {
        bits & keep_mask
    } else {
        bits | !keep_mask
    }
}

fn shuffle_bytes(input: &[u8], elem_size: usize) -> Vec<u8> {
    let count = input.len() / elem_size;
    let mut out = vec![0u8; input.len()];
    for i in 0..count {
        let base = i * elem_size;
        for b in 0..elem_size {
            out[b * count + i] = input[base + b];
        }
    }
    out
}

/// Encode a finite `f32` array with the selected [`ArrayCodec`].
pub fn encode_f32_array(values: &[f32], codec: ArrayCodec) -> Result<Vec<u8>, ArchiveError> {
    validate_finite_f32(values)?;
    match codec {
        ArrayCodec::RawF32Le => {
            let mut raw = Vec::with_capacity(values.len() * 4);
            for &v in values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        ArrayCodec::ShuffleDeltaDeflateF32 => {
            let mut xor_bytes = Vec::with_capacity(values.len() * 4);
            let mut prev = 0u32;
            for &v in values {
                let cur = v.to_bits();
                xor_bytes.extend_from_slice(&(cur ^ prev).to_le_bytes());
                prev = cur;
            }
            let shuffled = shuffle_bytes(&xor_bytes, 4);
            deflate_bytes(&shuffled, 6)
        }
        ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits } => {
            if keep_mantissa_bits == 0 || keep_mantissa_bits > 23 {
                return Err(ArchiveError::Codec(format!(
                    "keep_mantissa_bits must be in 1..=23, got {keep_mantissa_bits}"
                )));
            }
            let mut xor_bytes = Vec::with_capacity(values.len() * 4);
            let mut prev = 0u32;
            for (idx, &v) in values.iter().enumerate() {
                let cur = bit_groom_f32_bits(v, idx, keep_mantissa_bits);
                xor_bytes.extend_from_slice(&(cur ^ prev).to_le_bytes());
                prev = cur;
            }
            let shuffled = shuffle_bytes(&xor_bytes, 4);
            deflate_bytes(&shuffled, 9)
        }
        ArrayCodec::RawF64Le | ArrayCodec::ShuffleDeltaDeflateF64 => Err(ArchiveError::Codec(
            format!("codec {codec:?} expects f64 data, not f32"),
        )),
    }
}

/// Decode an `f32` array encoded with [`encode_f32_array`], enforcing exact length and finiteness.
pub fn decode_f32_array(
    encoded: &[u8],
    codec: ArrayCodec,
    expected_len: usize,
) -> Result<Vec<f32>, ArchiveError> {
    decode_f32_array_with_limits(encoded, codec, expected_len, &ZipLimits::default())
}

pub(crate) fn decode_f32_array_with_limits(
    encoded: &[u8],
    codec: ArrayCodec,
    expected_len: usize,
    limits: &ZipLimits,
) -> Result<Vec<f32>, ArchiveError> {
    let expected_bytes = expected_len
        .checked_mul(4)
        .ok_or_else(|| ArchiveError::Codec("f32 byte length overflow".into()))?;
    if expected_bytes as u64 > limits.max_entry_bytes {
        return Err(ArchiveError::EntryTooLarge {
            name: "<array:f32>".into(),
            size: expected_bytes as u64,
            limit: limits.max_entry_bytes,
        });
    }
    let out = match codec {
        ArrayCodec::RawF32Le => {
            if encoded.len() != expected_bytes {
                return Err(ArchiveError::SizeMismatch {
                    name: "<array:f32>".into(),
                    expected: expected_bytes as u64,
                    actual: encoded.len() as u64,
                });
            }
            let mut vals = Vec::with_capacity(expected_len);
            for chunk in encoded.chunks_exact(4) {
                vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            vals
        }
        ArrayCodec::ShuffleDeltaDeflateF32
        | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
            if let ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits } = codec {
                if keep_mantissa_bits == 0 || keep_mantissa_bits > 23 {
                    return Err(ArchiveError::Codec(format!(
                        "keep_mantissa_bits must be in 1..=23, got {keep_mantissa_bits}"
                    )));
                }
            }
            let shuffled =
                inflate_bytes_exact_with_limits(encoded, expected_bytes, "<array:f32>", limits)?;
            let mut vals = Vec::with_capacity(expected_len);
            let mut prev = 0u32;
            for i in 0..expected_len {
                let delta = u32::from_le_bytes([
                    shuffled[i],
                    shuffled[expected_len + i],
                    shuffled[2 * expected_len + i],
                    shuffled[3 * expected_len + i],
                ]);
                let cur = delta ^ prev;
                prev = cur;
                vals.push(f32::from_bits(cur));
            }
            drop(shuffled);
            vals
        }
        ArrayCodec::RawF64Le | ArrayCodec::ShuffleDeltaDeflateF64 => {
            return Err(ArchiveError::Codec(format!(
                "codec {codec:?} expects f64 data, not f32"
            )));
        }
    };
    validate_finite_f32(&out)?;
    Ok(out)
}

/// Encode a finite `f64` array with the selected [`ArrayCodec`].
pub fn encode_f64_array(values: &[f64], codec: ArrayCodec) -> Result<Vec<u8>, ArchiveError> {
    validate_finite_f64(values)?;
    match codec {
        ArrayCodec::RawF64Le => {
            let mut raw = Vec::with_capacity(values.len() * 8);
            for &v in values {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        ArrayCodec::ShuffleDeltaDeflateF64 => {
            let mut xor_bytes = Vec::with_capacity(values.len() * 8);
            let mut prev = 0u64;
            for &v in values {
                let cur = v.to_bits();
                xor_bytes.extend_from_slice(&(cur ^ prev).to_le_bytes());
                prev = cur;
            }
            let shuffled = shuffle_bytes(&xor_bytes, 8);
            deflate_bytes(&shuffled, 6)
        }
        ArrayCodec::RawF32Le
        | ArrayCodec::ShuffleDeltaDeflateF32
        | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => Err(ArchiveError::Codec(format!(
            "codec {codec:?} expects f32 data, not f64"
        ))),
    }
}

/// Decode an `f64` array encoded with [`encode_f64_array`], enforcing exact length and finiteness.
pub fn decode_f64_array(
    encoded: &[u8],
    codec: ArrayCodec,
    expected_len: usize,
) -> Result<Vec<f64>, ArchiveError> {
    decode_f64_array_with_limits(encoded, codec, expected_len, &ZipLimits::default())
}

pub(crate) fn decode_f64_array_with_limits(
    encoded: &[u8],
    codec: ArrayCodec,
    expected_len: usize,
    limits: &ZipLimits,
) -> Result<Vec<f64>, ArchiveError> {
    let expected_bytes = expected_len
        .checked_mul(8)
        .ok_or_else(|| ArchiveError::Codec("f64 byte length overflow".into()))?;
    if expected_bytes as u64 > limits.max_entry_bytes {
        return Err(ArchiveError::EntryTooLarge {
            name: "<array:f64>".into(),
            size: expected_bytes as u64,
            limit: limits.max_entry_bytes,
        });
    }
    let out = match codec {
        ArrayCodec::RawF64Le => {
            if encoded.len() != expected_bytes {
                return Err(ArchiveError::SizeMismatch {
                    name: "<array:f64>".into(),
                    expected: expected_bytes as u64,
                    actual: encoded.len() as u64,
                });
            }
            let mut vals = Vec::with_capacity(expected_len);
            for chunk in encoded.chunks_exact(8) {
                vals.push(f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
            vals
        }
        ArrayCodec::ShuffleDeltaDeflateF64 => {
            let shuffled =
                inflate_bytes_exact_with_limits(encoded, expected_bytes, "<array:f64>", limits)?;
            let mut vals = Vec::with_capacity(expected_len);
            let mut prev = 0u64;
            for i in 0..expected_len {
                let delta = u64::from_le_bytes([
                    shuffled[i],
                    shuffled[expected_len + i],
                    shuffled[2 * expected_len + i],
                    shuffled[3 * expected_len + i],
                    shuffled[4 * expected_len + i],
                    shuffled[5 * expected_len + i],
                    shuffled[6 * expected_len + i],
                    shuffled[7 * expected_len + i],
                ]);
                let cur = delta ^ prev;
                prev = cur;
                vals.push(f64::from_bits(cur));
            }
            drop(shuffled);
            vals
        }
        ArrayCodec::RawF32Le
        | ArrayCodec::ShuffleDeltaDeflateF32
        | ArrayCodec::BitGroomedShuffleDeltaDeflateF32 { .. } => {
            return Err(ArchiveError::Codec(format!(
                "codec {codec:?} expects f32 data, not f64"
            )));
        }
    };
    validate_finite_f64(&out)?;
    Ok(out)
}

/// Raw RFC 1951 Deflate helper shared with `#p=v1:` URL fragment encoding.
pub(crate) fn deflate_bytes(data: &[u8], level: u32) -> Result<Vec<u8>, ArchiveError> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::new(level.min(9)));
    encoder
        .write_all(data)
        .map_err(|e| ArchiveError::Io(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| ArchiveError::Io(e.to_string()))
}

/// Raw RFC 1951 Inflate helper enforcing a strict upper bound `max_bytes` and compression ratio.
pub(crate) fn inflate_bytes_bounded(
    compressed: &[u8],
    max_bytes: usize,
) -> Result<(Vec<u8>, bool), ArchiveError> {
    inflate_bytes_bounded_with_limits(compressed, max_bytes, &ZipLimits::default())
}

pub(crate) fn inflate_bytes_bounded_with_limits(
    compressed: &[u8],
    max_bytes: usize,
    limits: &ZipLimits,
) -> Result<(Vec<u8>, bool), ArchiveError> {
    let limit = (max_bytes as u64).saturating_add(1);
    let mut decoder = DeflateDecoder::new(compressed).take(limit);
    let mut buf = Vec::with_capacity(max_bytes.min(64 * 1024));
    decoder
        .read_to_end(&mut buf)
        .map_err(|e| ArchiveError::Codec(format!("deflate decode failed: {e}")))?;
    check_bomb_ratio(
        "<deflate>",
        compressed.len() as u64,
        buf.len() as u64,
        limits,
    )?;
    let exceeded = buf.len() > max_bytes;
    Ok((buf, exceeded))
}

fn inflate_bytes_exact_with_limits(
    compressed: &[u8],
    expected_bytes: usize,
    label: &str,
    limits: &ZipLimits,
) -> Result<Vec<u8>, ArchiveError> {
    check_bomb_ratio(
        label,
        compressed.len() as u64,
        expected_bytes as u64,
        limits,
    )?;
    let (buf, exceeded) = inflate_bytes_bounded_with_limits(compressed, expected_bytes, limits)?;
    if exceeded || buf.len() != expected_bytes {
        return Err(ArchiveError::SizeMismatch {
            name: label.to_string(),
            expected: expected_bytes as u64,
            actual: buf.len() as u64,
        });
    }
    check_bomb_ratio(label, compressed.len() as u64, buf.len() as u64, limits)?;
    Ok(buf)
}

// ============================================================================
// Pure-Rust RFC 4648 base64url (unpadded)
// ============================================================================

const BASE64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Encode arbitrary bytes using unpadded RFC 4648 base64url (`A-Z`, `a-z`, `0-9`, `-`, `_`).
pub fn base64url_encode(input: &[u8]) -> String {
    let out_len = input.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(out_len);
    let mut chunks = input.chunks_exact(3);
    for c in &mut chunks {
        let triple = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(BASE64URL_ALPHABET[((triple >> 18) & 0x3f) as usize] as char);
        out.push(BASE64URL_ALPHABET[((triple >> 12) & 0x3f) as usize] as char);
        out.push(BASE64URL_ALPHABET[((triple >> 6) & 0x3f) as usize] as char);
        out.push(BASE64URL_ALPHABET[(triple & 0x3f) as usize] as char);
    }
    match chunks.remainder() {
        [] => {}
        [b0] => {
            let n = (*b0 as u32) << 16;
            out.push(BASE64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(BASE64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        }
        [b0, b1] => {
            let n = ((*b0 as u32) << 16) | ((*b1 as u32) << 8);
            out.push(BASE64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(BASE64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
            out.push(BASE64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        }
        _ => unreachable!(),
    }
    out
}

#[inline]
fn base64url_value(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

/// Decode unpadded RFC 4648 base64url, rejecting padding (`=`), whitespace, and non-canonical tails.
pub fn base64url_decode(input: &str) -> Result<Vec<u8>, ArchiveError> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(ArchiveError::InvalidBase64(format!(
            "invalid unpadded base64url length {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut chunks = bytes.chunks_exact(4);
    for c in &mut chunks {
        let v0 = base64url_value(c[0]).ok_or_else(|| {
            ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c[0]))
        })? as u32;
        let v1 = base64url_value(c[1]).ok_or_else(|| {
            ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c[1]))
        })? as u32;
        let v2 = base64url_value(c[2]).ok_or_else(|| {
            ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c[2]))
        })? as u32;
        let v3 = base64url_value(c[3]).ok_or_else(|| {
            ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c[3]))
        })? as u32;
        let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((triple >> 16) & 0xff) as u8);
        out.push(((triple >> 8) & 0xff) as u8);
        out.push((triple & 0xff) as u8);
    }
    match chunks.remainder() {
        [] => {}
        [c0, c1] => {
            let v0 = base64url_value(*c0).ok_or_else(|| {
                ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c0))
            })? as u32;
            let v1 = base64url_value(*c1).ok_or_else(|| {
                ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c1))
            })? as u32;
            if v1 & 0x0f != 0 {
                return Err(ArchiveError::InvalidBase64(
                    "non-zero trailing padding bits".into(),
                ));
            }
            out.push((((v0 << 18) | (v1 << 12)) >> 16) as u8);
        }
        [c0, c1, c2] => {
            let v0 = base64url_value(*c0).ok_or_else(|| {
                ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c0))
            })? as u32;
            let v1 = base64url_value(*c1).ok_or_else(|| {
                ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c1))
            })? as u32;
            let v2 = base64url_value(*c2).ok_or_else(|| {
                ArchiveError::InvalidBase64(format!("invalid character byte {:#04x}", c2))
            })? as u32;
            if v2 & 0x03 != 0 {
                return Err(ArchiveError::InvalidBase64(
                    "non-zero trailing padding bits".into(),
                ));
            }
            let n = (v0 << 18) | (v1 << 12) | (v2 << 6);
            out.push(((n >> 16) & 0xff) as u8);
            out.push(((n >> 8) & 0xff) as u8);
        }
        _ => unreachable!(),
    }
    Ok(out)
}
