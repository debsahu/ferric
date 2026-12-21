# Chapter 11: Projects, Save Files, Templates & Sharing

FERRIC separates **open interchange formats** (`NMR-STAR v3.2`, `NEF v1.1`, `JCAMP-DX`, `PDB`/`mmCIF`) from **portable workbench project files** (`.ferric`) and **reusable lab templates** (`.ferric-template`). Use open formats whenever exporting shifts, peaks, or restraints to external archives; use `.ferric` whenever you want to save an entire working session, provenance log, contour styling, molecule sketch, evidence graph, and (optionally) compressed spectra in one validated file.

---

## Saving & Opening `.ferric` Projects

A `.ferric` project is a standard, hardened ZIP container whose very first uncompressed entry (`mimetype`) identifies it as `application/vnd.ferric.project+zip`. Inside, it keeps:

- **`manifest.json`** (`schema_version: 1`) with project ID, title, description, authors, tags, UTC timestamps, FERRIC version, `ProjectKind`, storage policy, and SHA-256 spectrum inventory.
- **`session.json`** capturing your sequence, peak lists, assignments, user locks, confirmed sequential links, contour overlay settings, viewport bounds, reference offsets, `ProcessingRecipe` entries, and QC verdict.
- **`molecule.json`** (optional) storing your 2D chemical sketch, solvent, chemical-shift predictions, QM multiplet fits, and `EvidenceGraph`.
- **`provenance.json`** maintaining an append-only list of `ProvenanceEvent` records with SHA-256 content digests (`FIPS 180-4`).
- **`spectra/<asset_id>/`** holding embedded binary arrays (when embedded by your storage policy) or **`recipes/<asset_id>.json`** for recipe-regenerable assets.

### Atomic Saves, Recent Projects & Crash Recovery

- **Atomic write safety**: On desktop operating systems, saving writes to a sibling temporary file, flushes to disk (`sync_all`), and atomically renames over the destination. A power loss or full disk never truncates an existing `.ferric` archive.
- **Recent Projects list**: Tracks up to **20** projects (`path_or_id`, `title`, `kind`, timestamp, spectrum count, and `pinned` flag). Pinning keeps key studies anchored at the top while opening a 21st project automatically evicts only the oldest unpinned entry.
- **Crash recovery**: Maintains debounced autosave metadata, up to **3 rotating recovery snapshots**, and a clean-exit sentinel so an unexpected crash offers recovery on next launch. In browser (`wasm32`) sessions, storage limits (`QuotaExceededError`) degrade gracefully with a clear warning banner instead of crashing, letting you download a local `.ferric` backup immediately.
- **OS file associations**: Release packages generated for macOS (`Info.plist` `CFBundleDocumentTypes` + `UTExportedTypeDeclarations`) and Linux (`ferric.desktop` `MimeType=` + shared-mime-info XML) register both `.ferric` (`application/vnd.ferric.project+zip`) and `.ferric-template` (`application/vnd.ferric.template+zip`) so double-clicking opens the file directly. Windows currently uses `Launch-NMR-Workbench.bat` (a dedicated MSI installer is planned separately).

### Archive Security Checks

Every local or remote `.ferric` / `.ferric-template` archive is verified strictly before loading:

| Guard | Policy | Why It Protects You |
| :--- | :--- | :--- |
| **Entry #0 `mimetype`** | Must be stored uncompressed (`method 0`) with exact FERRIC MIME type | Rejects disguised or truncated files immediately |
| **Path traversal (zip-slip)** | Rejects `..`, leading `/`, backslashes, drive prefixes (`C:`), and NUL bytes | Prevents archive entries from escaping memory or directories |
| **Duplicates & entry cap** | Rejects duplicate entry names and archives exceeding `1024` entries | Prevents manifest shadowing and index exhaustion |
| **Byte limit & bomb guard** | Default `256 MiB` uncompressed total cap (remaining budget checked before allocating spectrum arrays, compressed buffers dropped right after decode) + `100.0x` Deflate compression-ratio guard (`64 KiB` floor) | Prevents tiny malicious archives from exhausting RAM |
| **JSON entry & streaming AST guard** | Strict `8 MiB` (`DEFAULT_MAX_JSON_ENTRY_BYTES`) cap per JSON entry (`manifest.json`, `session.json`, `molecule.json`, `provenance.json`, any `*.json`) before parsing + streaming `BoundedJsonValue` guard (`250,000` nodes, nesting depth `64`, `2 MiB` single string cap) on `molecule.json`, `#p=v1:` decoded JSON, and `RegenerateRecipe.params` | Stops JSON decompression and node/depth amplification immediately |
| **CRC-32 & finiteness** | Checks CRC-32 on every entry and checks scientific float arrays for `NaN`/`Inf` | Catches silent bit flips, truncation, and corrupted intensities |

---

## Choosing Storage & Compression Modes

### Storage Modes

Select a project-wide default policy (and override individual spectra whenever a study mixes small 2D planes with huge 3D/4D cubes):

| Storage Mode | What Gets Stored in `.ferric` | Best For |
| :--- | :--- | :--- |
| **`AutoHybrid`** *(default, `25 MB` threshold)* | Embeds spectra up to `25 MB` decimal; links larger files via relative path + SHA-256 | Daily work combining portable 1D/2D data with large 3D/4D cubes |
| **`Embedded`** | Embeds every spectrum payload inside the archive | Self-contained handoffs, long-term archival, moving between labs |
| **`Linked`** *(desktop-only)* | Stores relative path, original path hint, and expected SHA-256 digest while preserving `RegenerateFromRecipe` spectra verbatim; disabled on web (`wasm32`) | Shared desktop lab storage or version-controlled project directories |
| **`Compact`** | Drops bulk spectral arrays; keeps metadata, peaks, shifts, assignments, fits, and `RegenerateFromRecipe` recipes | Lab templates, lightweight diffs, email, and `#p=v1:` URL links |

If a `Linked` spectrum moves to a new drive or folder, use **Relink Missing Spectra** (`RelinkReport` / `ferric project relink`). FERRIC confines lookups strictly inside your chosen `--search-dir` (rejecting absolute paths, `..`, backslashes, and escaping symlinks), never records absolute host paths, and **refuses** any candidate whose SHA-256 digest does not match `expected_sha256`, preventing an accidental swap with a different acquisition.

### Pure-Rust Array Compression

All scientific compression runs purely in Rust via `flate2` (`rust_backend` / `miniz_oxide`, MIT/Apache-2.0), identically on desktop and browser `wasm32`:

| Codec | Precision | Typical Behavior |
| :--- | :--- | :--- |
| **`ShuffleDeltaDeflateF32` / `ShuffleDeltaDeflateF64`** *(default)* | **Lossless, bit-exact** | Applies IEEE-754 bit XOR/delta differencing and byte-plane shuffling before Deflate level 6; every single bit pattern round-trips identically |
| **`BitGroomedShuffleDeltaDeflateF32`** *(opt-in)* | **Lossy, up to `2^-12` (`≈ 2.44e-4`) max relative error** (mean bias `~1e-8`, default `keep_mantissa_bits: 12`) | Implements Zender (2016) alternating bit-grooming (truncating `11` trailing mantissa bits alternately to `0` and `1` to cancel mean/integral bias) plus shuffle/delta and Deflate level 9 |
| **`RawF32Le` / `RawF64Le`** | **Lossless, uncompressed** | Little-endian IEEE-754 arrays for minimal CPU overhead or debugging |

> [!TIP] When to Opt Into Bit-Grooming
> Leave the default lossless codec enabled for active quantification (`qNMR`, relaxation decay fitting, weak-peak rescue). Opt into `BitGroomedShuffleDeltaDeflateF32` (`keep_mantissa_bits: 12`, truncating `11` mantissa bits via alternating Zender 2016 bit-grooming for up to `2^-12` `≈ 2.44e-4` maximum relative error and `~1e-8` mean bias) only when shrinking large archival or teaching spectral bundles where smaller file size outweighs bit-exactness. FERRIC always records the exact codec and mantissa bit count inside the archive manifest and provenance log.

---

## Lab Templates (`.ferric-template`) & Built-In Starting Points

### Creating Reusable Lab `.ferric-template` Files

Save a standardized workspace setup (preferred contour palettes, reference conventions, processing recipes, solvent defaults, sequence/regime layout, or QC checklists) as a `.ferric-template` (`application/vnd.ferric.template+zip`). When a colleague opens a `.ferric-template`:
- FERRIC creates a fresh `project_id` so lab studies never collide.
- Opening a template leaves the original `.ferric-template` file untouched.
- A `TemplateInstantiated` event is appended to the new project's provenance log.

### 8 Curated Built-In Starting Points

FERRIC bundles 8 zero-I/O, synthetic/reference starting points (`ProjectKind::StartingPoint`) so new users, workshops, and reviewers can explore workflows immediately without downloading external data:

| Starting Point ID | Domain | What It Helps You Explore |
| :--- | :--- | :--- |
| `small-mol-ethyl-2-acetoxybenzoate` | Small molecule (1D/2D) | Live 2D sketching, shift prediction, multiplet inspection, and dossier export |
| `small-mol-aspirin-1h-13c` | Small molecule (`1H`/`13C`) | Combined proton and carbon assignment verification |
| `small-mol-ibuprofen-chiral` | Small molecule (chiral) | Stereocenter awareness and ambiguous swap-set assignments |
| `protein-ubiquitin-backbone` | Protein backbone | Folded globular sequential strip walks and `evo-graph` assignment |
| `protein-gb1-idp-hn` | GB1 Backbone (56 aa) | Folded 56-residue GB1 `1H`-`15N` backbone starter workspace (ID `protein-gb1-idp-hn` retained for backwards compatibility) |
| `dynamics-t1-t2-hetnoe` | Protein dynamics | Pseudo-3D `T1`/`T2`/`hetNOE` relaxation layout and reporting |
| `dosy-mixture-2comp` | Mixture (`DOSY`) | Two-component Stejskal-Tanner diffusion separation |
| `blank-small-molecule` | Blank template | Clean empty small-molecule canvas ready for sketching or drop-in data |

---

## Blind-Review Sanitization & Semantic Diffs

### Sanitizing Before Peer Review or Public Deposit (`SanitizeOptions`)

Before uploading a `.ferric` archive as supporting information or sending it for double-blind review, run **Sanitize for Sharing** to generate a scrubbed copy without modifying your original file. Configurable options strip:
- Host absolute directory paths (retaining only safe filenames or placeholders in link hints and provenance notes).
- Author names.
- Local creation, modification, and provenance timestamps.
- Private descriptions and free-text notes.

All scientific reproducibility fields (`schema_version`, `ferric_version`, spectrum SHA-256 digests, processing recipes, peaks, shifts, assignments, locks, `EvidenceGraph` links, and molecular sketches) remain intact.

### Comparing Two Versions (`ProjectDiff`)

Because raw ZIP files change whenever timestamps or compression levels change, FERRIC computes a **semantic diff** (`ProjectDiff`) comparing metadata fields, added/removed/changed spectrum SHA-256 digests, storage-mode transitions, sequence and peak-list edits, assignment/confidence updates, locks, reference offsets, `small_molecule` edits, and new provenance entries.

---

## Zero-Server Shareable Links

### Option 1: Self-Contained URL Fragments (`#p=v1:`)

Compact projects and teaching examples can be shared as a pure client-side link:

```text
https://debsahu.github.io/ferric/demo/#p=v1:<base64url(deflate9(compact_json))>
```

- **Zero server upload**: everything after `#` stays inside the browser and is never sent in HTTP requests.
- **Sanitized by default (blind-review safe)**: `share-link` and `project_export_share_link` sanitize projects by default using strict blind-review settings (stripping authors, timestamps, private notes, host paths, and secret-matching JSON keys case-insensitively: `*key*` except explicit safe allowlist `inchikey`, `inchi_key`, `hotkey`, `layout_key`, `cache_key`, `sort_key`, `color_key`; `*token*`, `*pass*`, `auth*`, `*credential*`, `bearer*`, `cookie*`, `private_*`, `secret*`, `confidential*`, `jwt`, `oauth`, `session_id`, and `sessionid`).
- **Size guardrails**: links larger than **8 KiB** (`8,192` bytes) show a truncation warning (some messaging apps trim long URLs). Links larger than **64 KiB** (`65,536` bytes) are rejected outright.
- **Decompression & streaming JSON protection**: incoming fragments enforce a strict `2 MiB` / `100.0x` decompression bomb guard (`64 KiB` floor) and streaming `BoundedJsonValue` limits (`250,000` nodes, nesting depth `64`, `2 MiB` single string length) during JSON deserialization.

### Option 2: Remote HTTPS Starting Points (`?from=https://...`)

When a starting point or public supporting-information file exceeds `64 KiB` (up to `25 MiB`), link directly to an HTTPS-hosted `.ferric` or `.ferric-template` file:

```text
https://debsahu.github.io/ferric/demo/?from=https://example.org/studies/ubq_starter.ferric
```

> [!WARNING] Built-In HTTPS Confirmation & SSRF Protections
> Opening a `?from=` link **never** downloads data automatically. FERRIC always displays a confirmation modal showing the exact destination host and path before sending any request. It accepts **`https://` only**, rejects `http://`, `file://`, `data:`, `javascript:`, embedded credentials (`user:pass@host`), `localhost`, loopback, private (`10/8`, `172.16/12`, `192.168/16`), link-local (`169.254/16`, `fe80::/10`), unique-local IPv6, **IPv4-mapped IPv6 (`::ffff:...`)**, **NAT64 IPv6 prefixes (`64:ff9b::/96` and `64:ff9b:1::/48`)**, and **`0x`/octal/numeric IPv4 shorthands** (`127.0x.0x.1`, bare `0x`, `10.0x.0x.1`, `192.168.0x.1`, `0x7f000001`, `2130706433`). On the web (`wasm32`), fetches set **`redirect: "error"`** to refuse HTTP redirects and also re-validate the final **`response.url`** before reading bytes, cap responses at **`25 MiB`**, report CORS/HTTP errors clearly, and run the full hardened ZIP validator on the downloaded bytes. **Inherent browser limitation (DNS rebinding)**: DNS-resolved private hosts and DNS-rebinding attacks (e.g., wildcard DNS resolving to RFC 1918 or loopback addresses) cannot be inspected in browser client-side code and can only be stopped by browser CORS / Private Network Access (PNA) policies.

---

## CLI & MCP Workflows (`v0.20.2`)

Headless automation and AI assistants use the shipped `ferric project` CLI (`crates/nmr-cli/src/project_cmd.rs`) and sandboxed `project_*` MCP tools (`crates/nmr-core/src/mcp.rs`):

- **`ferric project` subcommands (8)**: `inspect`, `init`, `starters`, `pack`, `sanitize`, `diff`, `relink`, and `share-link`.
  - Writing subcommands are create-only unless `--overwrite` is passed.
  - `pack --mode linked` preserves `RegenerateFromRecipe` spectra verbatim and is desktop-only (disabled on web).
  - `pack --mode compact` preserves `RegenerateFromRecipe` assets untouched, prints an explicit `Warning:` line on stderr listing dropped non-recipe spectrum IDs, and notes in manifest metadata that those stripped assets require relinking.
  - `relink` confines lookups strictly inside `--search-dir` and never records absolute host paths.
  - `share-link` sanitizes by default (blind-review safe).
- **Read-only MCP tools (4)**: `project_inspect`, `project_list_starters`, `project_diff`, and `project_export_share_link` (sanitizes by default; never fetches `base_url`).
- **Read-write MCP tools (2)**: `project_create` and `project_sanitize` (require `ReadWrite` mode, enforce workspace sandboxing, default to create-only unless `overwrite: true`, and never implicitly fetch remote `?from=` URLs).

---

## Further Reading

- Technical specification & security contract: `docs/specs/25-projects-save-files-and-shareable-starting-points.md`
- Existing workbench shortcuts & MCP authorization policy: [Chapter 6: MCP Integration, CLI & Keyboard Reference](06-mcp-and-cli-reference.md)
- Clean-room engineering & compression literature citations: [Chapter 7: Clean-Room Provenance & Bibliography](07-clean-room-provenance.md)
