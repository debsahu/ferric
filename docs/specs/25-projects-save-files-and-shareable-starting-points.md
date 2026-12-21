# 25. Portable Projects, Save Files, Lab Templates & Shareable Starting Points (`v0.20.2`, Phase 31)

## 1. Provenance, Clean-Room Compliance & Scope

Original clean-room architectural specification grounded in open file-container standards, peer-reviewed scientific data-compression literature, and web security best practices:
- **ZIP Container Format**: PKWARE *ZIP File Format Specification (APPNOTE)* 6.3.x (Stored method `0`, Deflate method `8`, CRC-32 integrity, local file headers, and central directory).
- **Deflate Compression**: Deutsch, P. (*DEFLATE Compressed Data Format Specification version 1.3*, RFC 1951, **1996**), implemented purely in Rust via `flate2` `1.1.11` (`default-features = false`, `features = ["rust_backend"]`), backed by `miniz_oxide` `0.9.1` and `crc32fast` `1.5.5` (MIT / Apache-2.0, already present in `Cargo.lock`; zero C/C++ dependencies; `wasm32-unknown-unknown`-native).
- **URL-Safe Base64 Transport**: Josefsson, S. (*The Base16, Base32, and Base64 Data Encodings*, RFC 4648, **2006**, Section 5 unpadded `base64url`).
- **Cryptographic Digests**: National Institute of Standards and Technology, *Secure Hash Standard (SHS)*, FIPS PUB 180-4 (**2015**, SHA-256), reusing `crate::torsion_db::sha256_hex`.
- **Lossless Floating-Point Preconditioning**: Standard IEEE-754 bit-level delta/XOR differencing followed by byte-plane shuffling (grouping matching exponent and sign bytes) prior to entropy coding.
- **Precision-Preserving Lossy Quantization (Opt-In)**: Zender, C. S. (*Geosci. Model Dev.* **2016**, 9, 3199-3211: "Bit Grooming: statistically accurate precision-preserving quantization with compression, evaluated in the netCDF Operators (NCO, v4.4.8+)", alternating bit-zeroing and bit-setting of trailing IEEE-754 mantissa bits to cancel rounding bias).
- **Magic-Byte Container Identification**: Standard ZIP container convention placing an uncompressed, zero-extra-field `mimetype` file at entry #0 so OS tools and file sniffers recognize the document type at a fixed byte offset.
- **NMR Exchange Interoperability**: Gutmanas, A. et al. (*Nat. Struct. Mol. Biol.* **2015**, 22, 433-434: NEF v1.1 extensibility conventions used by `crate::session::WorkbenchSessionState`).

**Goals**:
1. Define a portable, hardened, single-file project container (`.ferric`) and reusable lab workflow template format (`.ferric-template`) spanning desktop (`macOS`, `Linux`, `Windows`) and browser WebGPU (`wasm32-unknown-unknown`).
2. Preserve complete analytical reproducibility across protein NMR, dynamics, DOSY, small-molecule 1D/2D QM fitting, evidence graphs, and `Octet` chemical sketches using deterministic JSON manifests, SHA-256 provenance events, and lossless default compression.
3. Provide flexible storage policies (`AutoHybrid`, `Embedded`, `Linked`, `Compact`, and per-spectrum overrides) plus safe `RelinkReport` recovery for linked bulk cubes/FIDs.
4. Enable blind-review / public-deposit sanitization, semantic project diffs, 8 curated synthetic/open built-in starting points, zero-server `#p=v1:` URL fragment sharing, and SSRF-hardened `?from=https://...` remote starting points with explicit user confirmation.
5. Specify atomic writes, recent-project pinning/eviction, crash recovery with `wasm32` quota degradation, OS file associations, and `ferric project` CLI / `project_*` MCP surfaces.

**Non-Goals**:
- Modifying backbone assignment scoring semantics in `docs/specs/03-assignment.md`.
- Replacing open interchange formats (`NMR-STAR v3.2`, `NEF v1.1`, `JCAMP-DX`, `PDB`/`mmCIF`); `.ferric` complements them as a self-contained workbench state and dataset archive.
- Introducing any remote telemetry, automatic cloud sync, or server-side URL shortening.
- Adding any GPL, AGPL, non-commercial, or unapproved dependency.

---

## 2. Container Format (`.ferric` & `.ferric-template`)

### 2.1 File Extensions, MIME Types & Entry #0 Convention

Both project files and templates use the same hardened ZIP container structure, distinguished by extension, `ProjectKind`, and entry #0 `mimetype`:

| Extension | `ProjectKind` | Entry #0 `mimetype` (exact ASCII, uncompressed) | Purpose |
| :--- | :--- | :--- | :--- |
| `.ferric` | `Project` | `application/vnd.ferric.project+zip` | Active or archived analytical project with session state, provenance, and embedded/linked/recipe spectra |
| `.ferric-template` | `Template` | `application/vnd.ferric.template+zip` | Reusable lab protocol, processing recipe, contour style, and layout template (typically `Compact` or stripped of sample data) |

Entry #0 rules (mandatory on write, verified on read):
- File name MUST be exactly `mimetype`.
- Compression method MUST be `0` (`Stored`, uncompressed).
- Extra-field length in the local file header MUST be `0` so the MIME payload begins at fixed byte offset `38` (`30`-byte local header + `8`-byte `"mimetype"` filename).
- Payload MUST contain no trailing newline or BOM.

### 2.2 Archive Layout

| Archive Path | Compression | Required | Contents |
| :--- | :--- | :--- | :--- |
| `mimetype` | Stored (`0`) | Yes (entry #0) | Exact MIME string from Section 2.1 |
| `manifest.json` | Deflate (`8`) | Yes | `ProjectManifest` (`schema_version: 1`, identifiers, metadata, `kind`, `storage_mode`, spectrum inventory, SHA-256 digests) |
| `session.json` | Deflate (`8`) | Yes | Serialized `crate::session::WorkbenchSessionState` (sequence, peaks, assignments, locks, confirmed links, contour layers, viewport, offsets, `ProcessingRecipe` map, QC verdict) |
| `molecule.json` | Deflate (`8`) | Optional | `Option<serde_json::Value>` carrying `Octet` structure state, solvent, shift predictions, QM multiplet fits, and `EvidenceGraph` (parsed via streaming `BoundedJsonValue`) |
| `provenance.json` | Deflate (`8`) | Yes | Ordered `Vec<ProvenanceEvent>` audit trail with SHA-256 content digests |
| `spectra/<asset_id>/meta.json` | Deflate (`8`) | Per `Embedded` asset | Axis metadata, nuclei, field strength, referencing, and encoding descriptor |
| `spectra/<asset_id>/data.bin` | Stored (`0`) or Deflate (`8`) | Per `Embedded` asset | Binary array encoded via `ArrayCodec` (default: `ShuffleDeltaDeflateF32` or `ShuffleDeltaDeflateF64`, stored uncompressed in the ZIP envelope when the codec already applies internal Deflate to avoid double-deflating) |
| `recipes/<asset_id>.json` | Deflate (`8`) | Per `RegenerateFromRecipe` asset | Deterministic `ProcessingRecipe` JSON enabling reconstruction from source acquisitions |
| `thumbnails/preview.svg` | Deflate (`8`) | Optional | Offline self-contained SVG preview (zero external URLs or scripts) |

### 2.3 Fast Inspection (`inspect_project_bytes`)

`inspect_project_bytes` validates container security constraints, verifies entry #0 `mimetype`, reads `manifest.json` (and metadata headers as needed), and returns a lightweight summary **without** decompressing bulk `spectra/*/data.bin` payloads. This powers instant file-browser previews, CLI inspection, and drag-and-drop confirmation prompts even on multi-hundred-megabyte hybrid archives.

### 2.4 Schema Versioning

`manifest.json` records `schema_version: 1` (integer). Readers MUST fail closed with an explicit version-mismatch diagnostic when encountering `schema_version > 1`, rather than silently ignoring unknown structural fields. Future v2 migrations will be explicit, lossless, and recorded as a `ProvenanceEvent`.

---

## 3. Archive Hardening & Numerical Hygiene

Every `.ferric` and `.ferric-template` archive, local or remote, passes through the same hardened `ZipArchive` reader (`crates/nmr-core/src/archive_io.rs`):

| Security / Integrity Guard | Rule & Default Limit | Failure Behavior |
| :--- | :--- | :--- |
| **Zip-slip / path traversal** | Reject `..` path components, leading `/`, any backslash, Windows drive-letter prefixes (e.g., `C:`), control characters, NUL bytes (`\0`), and empty names | Hard error before extracting or indexing entry |
| **Duplicate entries** | Reject duplicate normalized entry names inside the central directory | Hard error (prevents shadowing `manifest.json` or `mimetype`) |
| **Entry count cap** | Maximum `1024` entries per archive | Hard error |
| **Uncompressed byte limits** | Configurable per-entry and total uncompressed limits; default total limit `256 MiB` (`268_435_456` bytes) across all ZIP entries and decoded spectrum arrays combined (remaining budget verified before allocating spectrum `Vec<f32>`/`Vec<f64>`, compressed buffer dropped immediately after decode) | Hard error enforced via bounded streaming decompression (not trusting central-directory sizes alone) |
| **JSON entry byte cap** | Strict `8 MiB` (`8_388_608` bytes, `DEFAULT_MAX_JSON_ENTRY_BYTES`) per-entry decoded cap on `manifest.json`, `session.json`, `molecule.json`, `provenance.json`, and any `*.json` entry before invoking `serde_json` (both declared ZIP size and bounded inflate with `64 KiB` bomb-ratio floor) | Hard error before JSON allocation or parsing |
| **Streaming bounded JSON guard** | `BoundedJsonValue` (`serde::de::DeserializeSeed`) enforces at most `250_000` total JSON nodes, nesting depth `64`, and `2 MiB` (`2_097_152` bytes) single string length *during* deserialization on `molecule.json`, `#p=v1:` decoded JSON, and `RegenerateRecipe.params` | Aborts immediately during streaming parse to prevent JSON AST amplification |
| **Zip-bomb ratio guard** | Reject Deflate entries and decoded spectrum arrays whose `uncompressed_len / max(compressed_len, 1)` exceeds `100.0x` (with a `64 KiB` small-buffer floor so benign small/repetitive JSON and spectra never false-positive) | Hard error during streaming decode |
| **Duplicate `archive_path` guard** | Reject duplicate `archive_path` references across `project.spectra` before decoding | Hard error |
| **Header cross-check** | Cross-check ZIP local-header CRC-32 and compressed/uncompressed sizes against central directory entries | Hard error on mismatch |
| **CRC-32 verification** | Recompute CRC-32 via `flate2::Crc` (`crc32fast`) over decoded bytes and compare against header metadata | Hard error on any bit mismatch |
| **Method allowlist** | Accept only `Stored` (`0`) and `Deflate` (`8`) | Hard error on encrypted or unsupported compression methods |
| **Entry #0 check** | `mimetype` must be entry #0, Stored (`0`), matching an allowed FERRIC MIME type | Hard error |
| **Non-finite float hygiene** | Validate floating-point arrays for `NaN`, `+Inf`, and `-Inf` prior to encoding and after decoding | Explicit error or diagnostic report; never silently serialize non-finite floats into JSON or spectral buffers |

---

## 4. Pure-Rust Scientific Array Compression (`ArrayCodec`)

`crates/nmr-core/src/archive_io.rs` defines a pure-Rust, `wasm32`-native array codec suite using `flate2` (`rust_backend` / `miniz_oxide`, MIT/Apache-2.0):

| Codec Variant | Precision Guarantee | Algorithm | Intended Use |
| :--- | :--- | :--- | :--- |
| `RawF32Le` | Lossless, bit-exact | Contiguous IEEE-754 little-endian `f32` bytes | Debugging, tiny traces, zero-CPU reads |
| `RawF64Le` | Lossless, bit-exact | Contiguous IEEE-754 little-endian `f64` bytes | Reference `f64` fixtures without compression |
| `ShuffleDeltaDeflateF32` *(default for `f32`)* | Lossless, bit-exact (`to_bits()` identical) | IEEE-754 bit XOR/delta preconditioning across neighbors + 4-plane byte shuffle + Deflate level `6` | General 1D/2D/3D NMR spectra (`f32`) |
| `ShuffleDeltaDeflateF64` *(default for `f64`)* | Lossless, bit-exact (`to_bits()` identical) | IEEE-754 bit XOR/delta preconditioning across neighbors + 8-plane byte shuffle + Deflate level `6` | High-precision `f64` traces, relaxation curves, covariance arrays |
| `BitGroomedShuffleDeltaDeflateF32 { keep_mantissa_bits }` *(opt-in)* | Lossy, up to `2^-12` (`≈ 2.44e-4`) maximum relative error at default `keep_mantissa_bits = 12` (mean bias `~1e-8`) | Zender (2016) alternating bit-grooming (truncating `11` trailing IEEE-754 `f32` mantissa bits alternately to `0` and `1` to cancel mean/integral bias) + bit XOR/delta + 4-plane byte shuffle + Deflate level `9` | Large archival/teaching spectral archives where user explicitly opts in |

Key scientific invariants:
1. **Bit-exact lossless default**: Saving a project without explicitly selecting bit-grooming MUST preserve every IEEE-754 bit pattern identically across save and reload.
2. **Zender (2016) alternating rounding**: Bit-grooming operates on the 23-bit IEEE-754 `f32` mantissa, retaining `keep_mantissa_bits` most-significant mantissa bits (default `12`, truncating `11` trailing mantissa bits) for **up to `2^-12` (`≈ 2.44e-4`) maximum relative error** (mean bias `~1e-8`), and alternating bit-shaving (`& mask`) on even elements with bit-setting (`| ~mask`) on odd elements for non-zero finite values so additive noise does not introduce systematic DC bias into peak integrals.
3. **Explicit provenance**: When `BitGroomedShuffleDeltaDeflateF32` is selected, `AssetStorage::Embedded` persists the exact `codec` and `keep_mantissa_bits` value, and a `ProvenanceEvent` notes that precision-preserving quantization was applied. Readers reject out-of-range `keep_mantissa_bits` values cleanly.
4. **Finite-value validation**: Both encoding and decoding validate IEEE-754 finiteness via the dedicated non-finite validation helper so corrupted payloads or upstream solver `NaN`/`Inf` values are caught immediately.

---

## 5. Project Data Model & Storage Modes (`FerricProject` v1)

Implemented in `crates/nmr-core/src/project.rs`:

| Field | Type | Role |
| :--- | :--- | :--- |
| `schema_version` | `u32` | Fixed at `1` for v1 container format |
| `project_id` | `String` | Stable project identifier (preserved across saves, regenerated when instantiating a template) |
| `title` | `String` | Human-readable project title |
| `description` | `String` | Optional abstract, sample description, or experimental summary |
| `authors` | `Vec<String>` | Contributor names (scrubbed when requested by `SanitizeOptions`) |
| `tags` | `Vec<String>` | Searchable keywords (nucleus, fold, regime, compound class) |
| `created_utc` | `String` | Creation timestamp (UTC ISO-8601; scrubbed on blind-review export) |
| `updated_utc` | `String` | Last-modified timestamp (UTC ISO-8601; scrubbed on blind-review export) |
| `ferric_version` | `String` | Single-source workspace version (`nmr_core::VERSION`) |
| `kind` | `ProjectKind` | `Project`, `Template`, or `StartingPoint` |
| `storage_mode` | `StorageMode` | Project-wide default policy governing spectrum payloads |
| `manifest` | `ProjectManifest` | Lightweight archive index and content digests |
| `session` | `WorkbenchSessionState` | Complete workbench state from `crate::session` |
| `small_molecule` | `Option<serde_json::Value>` | Optional `Octet` sketch, predictions, QM multiplet fits, and `EvidenceGraph` |
| `spectra` | `Vec<SpectrumAsset>` | Spectral descriptors, SHA-256 hashes, storage mode, and optional per-spectrum override |
| `provenance` | `Vec<ProvenanceEvent>` | Append-only SHA-256 provenance log |

### 5.1 Storage Modes

| `StorageMode` | Default Rule | Typical Size & Use Case |
| :--- | :--- | :--- |
| `AutoHybrid { max_embed_bytes }` *(default)* | Embed spectra `<= max_embed_bytes` (`25_000_000` bytes = `25 MB` decimal default); link larger cubes/FIDs by relative path + SHA-256 | Everyday work: embeds 1D traces, 2D HSQC/CON maps, and peak tables while keeping multi-hundred-MB 3D/4D cubes fast and external |
| `Embedded` | Embed every spectrum asset inside the archive | Self-contained archival snapshots, collaborator handoff, offline reproducibility |
| `Linked` *(desktop-only)* | Store only `relative_path`, `original_path_hint`, and `expected_sha256` for linked binary spectra while preserving `RegenerateFromRecipe` spectra verbatim; disabled on web (`wasm32`) | Git-tracked or shared-NAS desktop lab directories with large raw acquisitions |
| `Compact` | Omit bulk spectral arrays; keep metadata, peaks, assignments, fits, evidence graph, small molecule, and `RegenerateFromRecipe` recipes | Lab templates (`.ferric-template`), fast diffs, email attachments, `#p=v1:` URL sharing |

Per-spectrum override: each `SpectrumAsset` carries an optional per-spectrum storage override that supersedes the project-level `StorageMode`. For example, a researcher can set project-wide `Linked` mode while pinning a 2 MB `1H-15N HSQC` plane as `Embedded` or storing a synthetic/derived spectrum as `RegenerateFromRecipe`.

### 5.2 `AssetStorage` Representations

- `Embedded { archive_path, codec, dims, byte_len }`: points to an entry inside `spectra/<asset_id>/data.bin` with explicit codec, array shape, and byte length.
- `Linked { relative_path, original_path_hint, expected_sha256 }`: references an external file alongside the SHA-256 digest (`crate::torsion_db::sha256_hex`) verified whenever opened or relinked.
- `RegenerateFromRecipe { recipe }`: stores the deterministic `ProcessingRecipe` needed to recreate a processed spectrum from raw acquisition data or synthetic parameters.

---

## 6. Provenance, Sanitization, Semantic Diff & Relinking

### 6.1 SHA-256 Provenance Trail (`ProvenanceEvent`)

Every material project mutation (creation, import, processing, saving, sanitization, relinking, template instantiation, or sharing) appends a `ProvenanceEvent` recording:
- Event identifier and UTC timestamp (scrubbed during blind-review sanitization when configured).
- Event action/category and short human-readable summary.
- `ferric_version` that executed the operation.
- Optional input and output SHA-256 hex digests computed via `crate::torsion_db::sha256_hex`.

### 6.2 Blind-Review & Public-Sharing Sanitization (`SanitizeOptions`)

`sanitize_for_sharing(&self, opts: SanitizeOptions) -> FerricProject` creates a sanitized copy without mutating the source project. Configurable options remove:
- Host absolute paths (stripping directory prefixes from `original_path_hint` and path-bearing provenance notes, keeping only safe basenames or placeholders).
- Author names (`authors` cleared).
- Local creation/update and event timestamps (cleared or normalized to prevent timezone/date deanonymization).
- Private notes, free-text descriptions/comments flagged as private, and secret-bearing JSON keys inside `small_molecule` and `recipe.params`. Case-insensitive deny-list (`is_private_json_key`) redacts `*key*` (except explicit safe allowlist: `inchikey`, `inchi_key`, `hotkey`, `layout_key`, `cache_key`, `sort_key`, `color_key`), `*token*`, `*pass*`, `auth*`, `*credential*`, `bearer*`, `cookie*`, `private_*` / `private`, `secret*`, `confidential*`, `jwt`, `oauth`, `session_id`, and `sessionid`.

Scientific reproducibility metadata (`schema_version`, `ferric_version`, spectrum SHA-256 digests, `ProcessingRecipe` parameters, peak lists, chemical shifts, assignments, locks, `small_molecule` structures/fits, and `EvidenceGraph` links) remain intact.

### 6.3 Semantic Diff (`ProjectDiff`)

`diff_projects(a: &FerricProject, b: &FerricProject) -> ProjectDiff` compares two projects at the domain level rather than by raw ZIP bytes (which vary with timestamps and compression ratios):
- Metadata changes (`title`, `description`, `authors`, `tags`, `kind`, `storage_mode`).
- Spectrum asset changes: added assets, removed assets, SHA-256 content modifications, and storage-mode transitions (`Embedded` vs `Linked` vs `RegenerateFromRecipe`).
- Session changes: sequence edits, peak-list additions/removals/changes, assignment/confidence edits, locked-residue changes, confirmed sequential links, and reference-offset updates.
- `small_molecule` change flag / structural summary delta.
- Provenance event additions/removals.

### 6.4 Missing-Spectrum Relinking (`RelinkReport`)

`relink_missing_spectra(&mut self, search_dirs: &[PathBuf]) -> RelinkReport` restores broken `Linked` references after moving a project folder across machines or drives:
- Scans `search_dirs` for candidate files matching the missing asset's filename.
- **Directory confinement & safe hints**: `relink` confines all lookups strictly inside `--search-dir` (rejecting `relative_path` values containing `..`, absolute paths, Windows drive prefixes, backslashes, or symlinks whose canonical path escapes `--search-dir`), enforces a `256 MiB` size cap using streamed SHA-256 hashing, and **never records absolute host paths** back into `original_path_hint` (retaining only a sanitized relative path or filename).
- Computes each candidate's SHA-256 digest via `crate::torsion_db::sha256_hex` and compares against `expected_sha256`.
- **Strict verification policy**: a candidate is relinked ONLY when its SHA-256 matches `expected_sha256`. Same-name files with mismatched hashes are reported explicitly as hash-mismatch rejections so a wrong acquisition is never silently attached. Ambiguous multi-match hits and still-missing assets are enumerated separately in `RelinkReport`.

---

## 7. Curated Built-In Starting Points

`builtin_starting_points()` enumerates 8 deterministic, zero-filesystem-I/O, synthetic/open starting points loaded via `load_builtin_starting_point(id)`. Every preset sets `kind: ProjectKind::StartingPoint` and carries clear provenance marking it as a starting point rather than an unpublished experimental deposit:

| Starting Point ID | Domain | Included State | Typical Use |
| :--- | :--- | :--- | :--- |
| `small-mol-ethyl-2-acetoxybenzoate` | Small molecule (1D/2D) | Ethyl 2-acetoxybenzoate structure, reference metadata, 1D/QM starter workbench | Exploring live 2D sketch-to-predict, multiplets, and dossier export |
| `small-mol-aspirin-1h-13c` | Small molecule (`1H`/`13C`) | Aspirin (2-acetoxybenzoic acid) scaffold with dual `1H`/`13C` chemical-shift starter state | Comparing predicted vs experimental `1H` and `13C` shift assignments |
| `small-mol-ibuprofen-chiral` | Small molecule (chiral) | Chiral ibuprofen scaffold highlighting stereocenter and diastereotopic proton handling | Practicing swap-set ambiguity and stereochemical non-overclaiming |
| `protein-ubiquitin-backbone` | Protein backbone | Synthetic Ubiquitin sequence, HSQC/triple-resonance peak starter, session defaults | Testing sequential strip walk, `evo-graph` assignment, and undo/redo |
| `protein-gb1-idp-hn` | GB1 Backbone (56 aa) | Folded 56-residue GB1 `1H`-`15N` 2D HSQC backbone starter workspace (ID `protein-gb1-idp-hn` retained for backwards compatibility) | Exploring compact folded backbone visualization, sequential strip walks, and offset handling |
| `dynamics-t1-t2-hetnoe` | Protein dynamics | Pseudo-3D `T1`/`T2`/`hetNOE` relaxation study starter metadata and session layout | Prototyping relaxation integration and Model-Free workflows |
| `dosy-mixture-2comp` | Mixture (`DOSY`) | Two-component diffusion-ordered mixture starter state | Exploring Stejskal-Tanner fitting and hydrodynamic radius sizing |
| `blank-small-molecule` | Blank template | Clean empty small-molecule workbench ready for sketching or drag-and-drop | Starting a new compound assignment from scratch |

---

## 8. Zero-Server Shareable Links (`#p=v1:` & `?from=https://...`)

### 8.1 Client-Side URL Fragments (`#p=v1:`)

Compact projects and starting points can be encoded directly inside a URL fragment so browsers never transmit project contents to any server:

```text
https://debsahu.github.io/ferric/demo/#p=v1:<base64url(deflate9(compact_json))>
```

Encoding and decoding contract (`encode_share_fragment` / `decode_share_fragment`):
- **Sanitized by default (blind-review safe)**: `share-link`, `encode_share_fragment`, and `project_export_share_link` sanitize projects by default using strict blind-review settings (stripping authors, timestamps, private notes, host paths, and the broadened secret-key deny-list while keeping allowlisted structural keys like `inchi_key`/`inchikey`) and omit redundant duplicate `manifest` fields in the encoded JSON (reconstructed deterministically on decode). `encode_share_fragment_with_title_mode(project, strip_title)` unconditionally scrubs all paths, authors, timestamps, private notes, and secret keys in both modes while allowing the GUI share modal to toggle blind-review title/ID/protein-name redaction.
- Serializes a compact JSON payload, compresses with Deflate level `9` (`flate2` `rust_backend`), and encodes with unpadded RFC 4648 `base64url` (`-` and `_`, no `=`).
- **Soft warning threshold**: fragment byte length `> 8_192` bytes (`8 KiB`) returns a warning flag alerting the user that chat clients or mail gateways may truncate long URLs.
- **Hard cap**: fragment byte length `> 65_536` bytes (`64 KiB`) fails closed with an error on both encode and decode.
- **Bomb & streaming JSON guard**: `decode_share_fragment` bounds the decompressed JSON byte buffer (`2 MiB`, `100.0x` ratio cap with `64 KiB` floor) and parses through streaming `BoundedJsonValue` (`250_000` nodes, nesting depth `64`, `2 MiB` single string cap).
- **Privacy property**: RFC 3986 URL fragments (`#...`) stay strictly local to the browser client and are omitted from HTTP requests and server access logs.

### 8.2 Remote Starting Points (`?from=https://...`)

For datasets or lab templates larger than `64 KiB`, a link may point to a public HTTPS-hosted `.ferric` or `.ferric-template` file (for example, a Zenodo/OSF/GitHub Release supplementary deposit):

```text
https://debsahu.github.io/ferric/demo/?from=https://example.org/studies/ubq_starter.ferric
```

Security and SSRF contract (`validate_remote_project_url` + `nmr-gui::project_io` fetch helper):
1. **Explicit user confirmation modal**: opening a `?from=` URL NEVER initiates a network fetch automatically. The validator returns a structured `(host, path)` summary shown inside a confirmation dialog, and the async fetch API requires an explicit caller confirmation token/flag so unconfirmed fetches are rejected by contract.
2. **Scheme allowlist**: `https://` ONLY. Rejects `http://`, `file://`, `data:`, `javascript:`, `ftp:`, and any unknown scheme.
3. **Credential rejection**: rejects any URL embedding `userinfo` (`user:pass@host` or `user@host`).
4. **SSRF / local-network blocking & redirect rejection**: rejects `localhost` (case-insensitive, including trailing dot), loopback IPv4 (`127.0.0.0/8`) and IPv6 (`::1`), RFC 1918 private IPv4 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), link-local IPv4 (`169.254.0.0/16`) and IPv6 (`fe80::/10`), unique local IPv6 (`fc00::/7`), unspecified addresses (`0.0.0.0`, `::`), **IPv4-mapped IPv6 (`::ffff:...`, hex or dotted)**, **NAT64 IPv6 prefixes (`64:ff9b::/96` RFC 6052 and `64:ff9b:1::/48` RFC 8215)**, and **`0x`/octal/numeric IPv4 shorthands** (any host label matching `0x[0-9a-fA-F]*` including bare `0x`, octal `0[0-7]+`, all-digit labels, and 1-to-4-part WHATWG numeric IPv4 forms such as `127.0x.0x.1`, `10.0x.0x.1`, `192.168.0x.1`, `0x7f000001`, and `2130706433`). On `wasm32`, the fetch helper sets `redirect: "error"` to refuse HTTP redirects and also re-validates the final **`response.url`** against these same rules before reading response bytes. **Limitation (DNS rebinding)**: DNS-resolved private hosts and DNS-rebinding attacks (for example, a hostname or wildcard DNS domain resolving to RFC 1918 or loopback addresses) cannot be resolved or prevented by client-side browser code; they can only be stopped by browser CORS / Private Network Access (PNA) policies.
5. **Size cap & error clarity**: enforces a `25 MiB` (`26_214_400` bytes) response body limit with distinct diagnostics for CORS refusal, non-2xx HTTP status, oversized payload, and network failure.
6. **Untrusted-input validation**: fetched bytes pass through the exact same hardened `ZipArchive` validator (Section 3) before loading.

---

## 9. Persistence, Crash Recovery & OS File Associations

Desktop and browser persistence live in `crates/nmr-gui/src/project_io.rs` (kept decoupled from `nmr_core::project` in Wave A so both modules compile in parallel before Wave B integration):

### 9.1 Recent Projects (`RecentProjectsStore`)
- Tracks up to `20` entries containing `path_or_id`, `title`, `kind`, `updated_utc`, `spectra_count`, and `pinned`.
- Adding or touching an entry promotes it to the top while preserving pinned ordering; inserting a 21st entry evicts the oldest unpinned item (pinned entries remain protected).
- Supports JSON serialization to the OS user-config directory on desktop and `localStorage` on `wasm32`.

### 9.2 Atomic File Writes (`write_atomic_bytes`)
- Desktop saves write to a sibling temporary file in the destination directory, invoke `sync_all()` to flush data to storage, and atomically `rename()` over the target path.
- Any I/O error removes the temporary file before returning, ensuring an interrupted write, full disk, or crash never corrupts a previously saved `.ferric` archive.
- `normalize_project_extension(path, is_template)` enforces `.ferric` or `.ferric-template`.

### 9.3 Crash Recovery (`CrashRecoveryStore`)
- Maintains debounced autosave metadata, up to `3` rotating `.ferric` recovery snapshots, and a clean-exit sentinel (`mark_session_active`, `mark_clean_exit`, `has_unclean_exit`, `list_recovery_snapshots`, `save_recovery_snapshot`, `clear_recovery`).
- On `wasm32`, storage writes handle browser `QuotaExceededError` gracefully by returning a structured warning/status instead of panicking, allowing the user to download a local `.ferric` backup.

### 9.4 OS File Associations & Launch Handling
- **macOS (`scripts/package_release.py`)**: exports `CFBundleDocumentTypes` and `UTExportedTypeDeclarations` in `Info.plist` for `.ferric` (`application/vnd.ferric.project+zip`) and `.ferric-template` (`application/vnd.ferric.template+zip`).
- **Linux (`scripts/package_release.py`)**: registers both MIME types in `ferric.desktop` (`MimeType=`) and installs shared-mime-info XML definitions across the Linux sysroot, `.deb`, `.rpm`, and `install-desktop.sh`.
- **Windows**: currently launches via `Launch-NMR-Workbench.bat`; a dedicated WiX/MSI installer with Explorer file associations is deferred to a future packaging task.
- **Startup argument parsing (`extract_startup_project_arg`)**: extracts the first `.ferric` or `.ferric-template` path from desktop launch arguments while handling quoted paths, leading option flags, and `--` option terminators.
- **Browser downloads**: `wasm32` helper triggers a Blob download with sanitized filename and exact MIME type.

---

## 10. CLI & MCP Surfaces (`v0.20.2`)

Implemented in `crates/nmr-cli/src/project_cmd.rs` and `crates/nmr-core/src/mcp.rs` (validated automatically by `scripts/check_docs_cli_flags.py --check`).

### 10.1 `ferric project` Subcommands

All writing subcommands refuse to overwrite an existing file unless `--overwrite` is passed (atomic create-only write by default).

| Subcommand | Purpose | Options |
| :--- | :--- | :--- |
| `ferric project inspect <path>` | Print manifest, storage summary, digests, and provenance without decompressing bulk arrays | `--json` |
| `ferric project init <out.ferric>` | Create a new `.ferric` project (or `.ferric-template`), optionally seeded from one of the 8 built-in starting points | `--from-starter <id>`, `--title <t>`, `--mode auto-hybrid\|embedded\|linked\|compact`, `--template`, `--overwrite` |
| `ferric project starters` | List all 8 curated built-in starting points with IDs, categories, and tags | `--json` |
| `ferric project pack <in.ferric> <out.ferric>` | Repack an existing `.ferric` archive with an updated storage mode and optional opt-in Zender (2016) `f32` bit-grooming (`1..=23` kept mantissa bits; lossless by default; `linked` preserves `RegenerateFromRecipe` spectra and is desktop-only; `compact` prints an explicit `Warning:` on stderr naming non-recipe spectra whose raw binary arrays were dropped and marks them as requiring relink) | `--mode embedded\|linked\|compact\|auto-hybrid`, `--bit-groom <bits>`, `--overwrite` |
| `ferric project sanitize <in.ferric> <out.ferric>` | Produce a copy suitable for public deposit or double-blind peer review (default strips host paths and private notes; `--blind-review` also strips authors and timestamps) | `--blind-review`, `--overwrite` |
| `ferric project diff <a.ferric> <b.ferric>` | Emit a semantic diff (`ProjectDiff`) between two projects | `--json` |
| `ferric project relink <in.ferric> <out.ferric>` | Relink missing `Linked` assets by filename + SHA-256 verification; confines lookups strictly inside `--search-dir` and never records absolute host paths | `--search-dir <dir>...`, `--overwrite` |
| `ferric project share-link <in.ferric>` | Encode a sanitized (blind-review safe by default) compact snapshot as a zero-server `#p=v1:` URL fragment (`> 8 KiB` warn, `> 64 KiB` error) | `--base-url <url>`, `--json` |

### 10.2 `ferric-workbench` MCP Tools

All 6 shipped `project_*` tools honor the existing `ReadOnly` vs `ReadWrite` authorization policy and workspace root sandbox in `crates/nmr-core/src/mcp.rs`:

| MCP Tool | Access Mode | Role |
| :--- | :--- | :--- |
| `project_inspect` | Read-only | Return manifest, storage mode, spectrum asset digests, and provenance count without decompressing bulk arrays |
| `project_list_starters` | Read-only | Enumerate the 8 curated built-in starting points with IDs, categories, descriptions, and tags |
| `project_diff` | Read-only | Compare two sandboxed `.ferric` files semantically and report metadata/hash/assignment deltas |
| `project_export_share_link` | Read-only | Encode a sandboxed project as a **sanitized (blind-review safe by default)** zero-server `#p=v1:` URL fragment (never fetches `base_url`; rejects `> 64 KiB`) |
| `project_create` | Read-write | Create a new sandboxed `.ferric` or `.ferric-template` archive (optionally from `starter_id`; create-only unless `overwrite: true`) |
| `project_sanitize` | Read-write | Write a sanitized copy of a sandboxed archive for public deposit or double-blind peer review (create-only unless `overwrite: true`) |

MCP safety invariant: remote `?from=` URL fetching is **never** performed implicitly by an MCP tool call; users must explicitly fetch or confirm external URLs inside the GUI or supply a local verified file inside the sandboxed workspace root.

---

## 11. Quantitative Done Gates & Wave Plan (`T31.1`-`T31.8`)

| Task | Wave | Scope & Primary Files | Quantitative Done Gate |
| :--- | :--- | :--- | :--- |
| `T31.1` | Wave A | Hardened `ZipWriter`/`ZipArchive`, `ArrayCodec` (lossless shuffle-delta + opt-in Zender 2016 bit-grooming: `11` truncated mantissa bits, up to `2^-12` `≈ 2.44e-4` max relative error / `~1e-8` mean bias), RFC 4648 `base64url` (`crates/nmr-core/src/archive_io.rs`, `THIRD_PARTY.md`) | Rejects zip-slip, duplicates, `> 1024` entries, `> 256 MiB`, zip bombs, bad CRC, and `NaN`/`Inf`; bit-exact lossless `f32`/`f64` round-trip; Zender bit-grooming compresses synthetic NMR traces tighter with bounded error; `wasm32` clean |
| `T31.2` | Wave A | `FerricProject` v1 model, 4 storage modes (`Linked` preserves recipes, desktop-only) + per-spectrum override, provenance, sanitize, diff, confined `relink` (strictly inside `--search-dir`, no host paths), 8 starting points (`protein-gb1-idp-hn` displayed as `GB1 Backbone (56 aa)`), blind-review-safe `#p=v1:`, `?from=` validator (`0x`/octal/numeric IPv4, IPv4-mapped IPv6) (`crates/nmr-core/src/project.rs`, `tests/project_tests.rs`) | All 4 storage modes + `25 MB` `AutoHybrid` boundary; `8/8` starting points round-trip; `#p=v1:` `8 KiB` warn / `64 KiB` cap / bomb guard; full HTTPS/SSRF rejection matrix; `clippy -D warnings` + `wasm32` clean |
| `T31.3` | Wave A | `RecentProjectsStore`, `write_atomic_bytes`, `CrashRecoveryStore`, `wasm32` sharing/fetch helpers (with post-redirect `response.url` validation), OS file associations (`crates/nmr-gui/src/project_io.rs`, `scripts/package_release.py`) | 20-entry pin/eviction, 3-slot crash recovery + clean-exit sentinel + `QuotaExceededError` handling, unconfirmed fetch refusal, validated `Info.plist`/`.desktop`/shared-mime-info entries; native + `wasm32` `clippy` clean |
| `T31.4` | Wave A | Spec 25, Phase 31 roadmap/`TODO`, and Manual Chapter 11 (`docs/specs/25-*.md`, `TODO.md`, `docs/roadmap/MASTER_ROADMAP.md`, `docs/manual/`) | `build_docs_manual.py --check`, `check_docs_cli_flags.py --check`, zero forbidden vendor tokens, zero `Cargo.toml` version bump |
| `T31.5` | Wave B | Wire `nmr_core::project` and `nmr_gui::project_io` into desktop/browser workbench UI (File menu, Start screen with 8 starting points, Recent Projects, Storage/Codec picker with `Linked` disabled on web, Relink dialog, Crash-Recovery banner, `?from=` confirmation modal) | End-to-end GUI save/open/recover/relink tests + `egui_kittest` checks for `?from=` confirmation modal and starting-point launcher; native + `wasm32` clean |
| `T31.6` | Wave B | CLI `ferric project` subcommands (`crates/nmr-cli/src/project_cmd.rs`) + integration tests + CLI docs update | All 8 shipped subcommands (`inspect`, `init`, `starters`, `pack`, `sanitize`, `diff`, `relink`, `share-link`) pass JSON/exit-code round-trip tests; `check_docs_cli_flags.py --check` green |
| `T31.7` | Wave C | MCP `project_*` tools & live workbench bridge wiring (`crates/nmr-core/src/mcp.rs`, `crates/nmr-gui/src/mcp_bridge.rs`) | All 6 shipped tools (`project_inspect`, `project_list_starters`, `project_diff`, `project_export_share_link`, `project_create`, `project_sanitize`) enforce read-only vs read-write authorization, path sandbox rejection, zero implicit remote fetches, and full JSON-RPC tests |
| `T31.8` | Wave C | Cross-platform round-trip verification, benchmark/size audit, `v0.20.2` release prep & final docs sync *(open)* | All CI checks green, `AGENTS.md` protein benchmark gates unregressed (`0`-byte diff on `docs/specs/03-assignment.md`), release notes & manual updated |
