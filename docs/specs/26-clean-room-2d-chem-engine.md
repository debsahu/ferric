# Spec 26: Clean-Room 2D Chemical Engine, Analytical Helpers & Canvas (`v0.20.3`, Phase 32)

**Status:** Draft (Pre-Implementation Contract)
**Target Release:** `v0.20.3`
**Tasks:** `T32.1`–`T32.5`
**Owned Crates:** `crates/nmr-core`, `crates/nmr-gui`, `crates/nmr-cli`, `THIRD_PARTY.md`, `docs/`

---

## 1. Objective & Clean-Room Firewall

Phase 32 replaces every remaining third-party-adapted 2D chemical editor, cheminformatics helper, vector renderer, and `egui` drawing canvas module with **100% original clean-room Rust** implemented strictly from open specifications and peer-reviewed literature, allowing complete detachment of the adapted upstream entry from `THIRD_PARTY.md` while keeping all original FERRIC scientific engines untouched.

### 1.1 Non-Negotiable Firewall Rules
1. **Zero consultation of adapted source files:** Implementers of `T32.1`–`T32.4` MUST work strictly from this specification, open format standards, peer-reviewed papers, and external caller signatures (`crates/nmr-core/src/{lib,dossier_export,multiplet,nmr1d,octet_assign}.rs`, `crates/nmr-cli/src/{chem_cmd,export_fig_cmd,export_tour_chem,metabolomics_cmd}.rs`, and `crates/nmr-gui/src/{main,stack1d_panel,project_bridge,mol3d_viewer}.rs`). Reading adapted `octet_mol` (except original `symmetry.rs`), `octet_render`, non-GNN `octet_analyt`, or `octet_canvas.rs` implementation bodies is strictly forbidden.
2. **Original FERRIC modules preserved verbatim:**
   - `crates/nmr-core/src/octet_mol/symmetry.rs` (moved into `chem_mol/symmetry.rs` during `T32.1` / `T32.5`).
   - `crates/nmr-core/src/octet_analyt/nmr_gnn.rs` + embedded `v0.19.4` trained weights (`nmr_gnn_v2.bin`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`).
   - `crates/nmr-core/src/octet_assign.rs` (renamed neutrally to `chem_assign.rs` during `T32.5`).
   - All QM multiplet engines (`qm_multiplet.rs`, `qm_whole_mol.rs`, `qm_irrep.rs`), `evidence_graph.rs`, `dossier_export.rs`, `project.rs`, and `archive_io.rs`.
3. **Zero commercial/proprietary vendor trademarks** in module names, file paths, identifiers, UI labels, exported headers, or docs.
4. **Pure Rust, zero new copyleft/network dependencies, `wasm32`-clean:** Every module in `chem_mol`, `chem_render`, `chem_analyt`, and `chem_canvas` MUST compile cleanly on native (`x86_64`, `aarch64`, `x86_64-pc-windows-gnu`) and `wasm32-unknown-unknown` with zero new crates outside the `AGENTS.md` allowlist (`MIT`, `BSD-2/3`, `Apache-2.0`, `ISC`, `Zlib`).
5. **Module provenance headers:** Every new `.rs` file starts with a docstring citing the exact open specifications and peer-reviewed papers it implements (or stating it is original clean-room design).

---

## 2. Authoritative Open Standards & Literature Citations

| Domain | Permitted Authoritative Sources |
|---|---|
| **SMILES** | OpenSMILES Specification v1.0 (Craig A. James et al.) |
| **InChI / InChIKey** | IUPAC InChI Technical Manual v1.06 (Heller et al., *J. Cheminform.* 2015, 7:23) |
| **CTfile (`MOL` V2000/V3000, `SDF`)** | Public CTfile Formats Specification (Dalby et al., *J. Chem. Inf. Comput. Sci.* 1992, 32, 244–255) |
| **Read-only `.cdxml` XML Import** | Publicly documented CDXML XML schema specification (read-only XML subset only; zero binary `.cdx`, zero export, zero vendor trademarks) |
| **Rings & Aromaticity** | Horton (1987) / Hanser, Jauffret & Kaufmann (1996) SSSR cycle perception; Hückel `4n + 2` aromaticity rules |
| **Stereochemistry (CIP)** | IUPAC Recommendations 2013 P-92 Cahn–Ingold–Prelog `(R)/(S)` and `(E)/(Z)` priority rules; Hanson et al. (*J. Chem. Inf. Model.* 2018, 58, 1755–1765) |
| **2D Layout** | Standard trigonometric polygon placement for rings, breadth-first chain/tree growth, overlap relaxation (Kamada & Kawai 1989 / spring-repulsion heuristic) |
| **Vector / Raster Rendering** | W3C SVG 1.1; ISO 32000-1 / `%PDF-1.4` vector graphics; ISO/IEC 15948 PNG (DEFLATE via existing `flate2` / `png`); ACS/RSC/JOC/Nature style tables |
| **NMR Additivity & Solvents** | Grant & Paul (1964); Lindeman & Adams (1971); Dorman, Jautelat & Roberts (1971); Pascual, Meier & Simon (1966); Pretsch, Bühlmann & Badertscher (2009); Fulmer et al. (*Organometallics* 2010, 29, 2176–2179) |
| **IUPAC Naming & Properties** | IUPAC 2013 Blue Book (*Nomenclature of Organic Chemistry*); IUPAC atomic weights & NIST monoisotopic exact-mass tables; Wildman & Crippen (1999) LogP; Ertl, Rohde & Selzer (2000) TPSA |
| **JCAMP-DX 1D** | McDonald & Wilks (*Appl. Spectrosc.* 1988, 42, 151–162); Davies & Lampen (*Appl. Spectrosc.* 1993, 47, 1093–1099); Lampen et al. (*Pure Appl. Chem.* 1999, 71, 1549–1556) |

---

## 3. Wave 1 Parallel Architecture & Public Contracts (`T32.1`–`T32.3`)

Wave 1 splits into **three completely disjoint module trees** with zero shared file edits, reviewed independently over `scripts/review_bus.py`:

### 3.1 `T32.1`: `crates/nmr-core/src/chem_mol/`
**Review Bus Slice:** `t32_1_chem_mol`
**Owned Files:** `crates/nmr-core/src/chem_mol/{mod,graph,layout,stereo,abbreviations,sequences,mol_sdf,smiles_inchi,cdxml_import}.rs`, `crates/nmr-core/tests/chem_mol_tests.rs` (plus read-only move/re-export of original `symmetry.rs` during integration).

#### Required Modules & Public Contract
- **`graph.rs`**:
  - Core structs: `Molecule`, `Atom` (`symbol`, `x`, `y`, `charge`, `isotope`, `implicit_h`, `explicit_h`, `radical`, `abbrev`, `label`, `selected`, `atom_map`, `chiral_tag`), `Bond` (`a`, `b`, `kind`, `double_geometry`, `stereo_flag`), `BondKind` (`Single`, `Double`, `Triple`, `Aromatic`, `WedgeUp`, `HashDown`, `HollowWedge`, `Wavy`, `Coordinate`), `DoubleBondGeometry` (`Unspecified`, `E`, `Z`, `Either`), `ChemError`.
  - Topology: valence tables, implicit hydrogen counting, connected components, shortest-path BFS, ring perception (SSSR via Hanser–Jauffret–Kaufmann), Hückel `4n + 2` aromaticity perception, Kekulization with backtracking across fused polycycles & heterocycles (must pass zero multi-Kekulé failures across aromatic/heteroaromatic suites).
- **`stereo.rs`**:
  - `CipAtomDescriptor` (`R`, `S`, `PseudoR`, `PseudoS`), `CipBondDescriptor` (`E`, `Z`).
  - `perceive_cip(&Molecule)` implementing IUPAC 2013 P-92 digraph expansion with duplicate atoms for multiple bonds, ring-closure termination, `R`/`S` tetrahedral parity from 2D wedge/hash geometry, and `E`/`Z` double-bond geometry.
- **`layout.rs`**:
  - `clean_2d(&mut Molecule)`: deterministic 2D coordinate generation with uniform bond length (`1.0`–`1.44` Å world units), regular polygons for isolated rings, fused/spiro/bridged ring placement, BFS substituent growth avoiding collisions, and gentle overlap repulsion.
- **`abbreviations.rs` & `sequences.rs`**:
  - Common organic protecting/functional group abbreviations (`Ph`, `Me`, `Et`, `iPr`, `tBu`, `Boc`, `Fmoc`, `Cbz`, `Ac`, `Ts`, `Tf`, `Ms`, `Bn`, `OMe`, `OEt`, `CF3`, `CN`, `NO2`, `CO2H`, `CO2Me`, `CO2Et`, `CONH2`, `TMS`, `TBS`, etc.) with `expand_abbreviations(&mut Molecule)`.
  - `build_peptide_2d(seq: &str) -> Result<Molecule, ChemError>` supporting standard 20 L-amino acids (`A`, `C`, `D`, ..., `Y`) in extended backbone geometry.
- **`smiles_inchi.rs`**:
  - `parse_smiles(&str) -> Result<Molecule, ChemError>` and `write_canonical_smiles(&Molecule) -> Result<String, ChemError>` implementing full OpenSMILES (organic subset, bracket atoms with isotope/chirality/H-count/charge/atom-map, ring closures including `%nn`, branches, dot-disconnected fragments, aromatic lowercase atoms, `/` & `\` cis/trans markers, `@` / `@@` tetrahedral chirality).
  - Deterministic structural identifier (`InChI` / `InChIKey` 14-char connectivity block + 27-char key via FIPS 180-4 SHA-256) suitable for molecule deduplication and scaffold matching.
- **`mol_sdf.rs`**:
  - `SdfRecord`, `read_mol`, `write_mol_v2000`, `write_mol_v3000`, `read_sdf`, `write_sdf` adhering strictly to public CTfile V2000/V3000 specs (`M  CHG`, `M  ISO`, `M  RAD`, `M  END`, bond stereo codes `0/1/4/6`, multi-record `$$$$` SDF with data properties).
- **`cdxml_import.rs` (opt-in read-only XML subset)**:
  - `read_cdxml_xml(xml: &str) -> Result<Molecule, ChemError>` strictly from publicly documented XML schema elements (`<CDXML>`, `<page>`, `<fragment>`, `<n>` atom nodes with `p`, `Element`, `NumHydrogens`, `Charge`, `Isotope`, `<b>` bond edges with `B`, `E`, `Order`, `Display`).
  - **Hard XML security bounds:** reject DTD/ENTITY declarations (`<!DOCTYPE`, `<!ENTITY` — zero XXE), cap input size (`8 MiB`), cap nesting depth (`64`), cap total elements/nodes/bonds (`100_000`), reject non-finite coordinates, ignore styling/opaque binary tags safely. **Zero binary `.cdx` support; zero `.cdxml` export.**

#### Quantitative Done Gate (`T32.1`)
- Unit & property tests pass cleanly on native and `wasm32-unknown-unknown`:
  - OpenSMILES parse/canonical round-trip across >= 50 diverse molecules (aromatics, fused polycycles, heterocycles, charged/zwitterions, salts, isotopes, chiral centers, `E/Z` alkenes).
  - CIP `(R)/(S)` & `(E)/(Z)` matches known reference assignments (e.g., `(S)`-Ibuprofen, `(R)`-alanine, `L`-amino acids, `(E)`/`(Z)`-2-butene, fumaric/maleic acid).
  - CTfile V2000/V3000 `MOL`/`SDF` round-trip preserves counts, charges, isotopes, stereochemistry, and SDF properties.
  - `.cdxml` adversarial XML tests verify XXE/DTD rejection, nesting/size/node caps, valid parsing of synthetic XML fragments, and explicit refusal of binary magic headers.

---

### 3.2 `T32.2`: `crates/nmr-core/src/chem_render/`
**Review Bus Slice:** `t32_2_chem_render`
**Owned Files:** `crates/nmr-core/src/chem_render/{mod,styles,svg_pdf,templates}.rs`, `crates/nmr-core/tests/chem_render_tests.rs`

#### Required Modules & Public Contract
- **`styles.rs`**:
  - `RgbaColor`, `JournalStyle` (`Acs1996`, `Rsc`, `Joc`, `Nature`, `Minimal`), `DocumentStyle` (bond length, line width, hash spacing, wedge width, double-bond separation, font size, margin, background/foreground colors, atom numbering visibility).
- **`svg_pdf.rs`**:
  - Neutral `RenderScene`, `SceneAtom`, `SceneBond`, `BondOrder` (`Single`, `Double`, `Triple`, `Aromatic`, `WedgeUp`, `HashDown`, `HollowWedge`, `Wavy`), `SceneSpectrum1D`, `SpectrumSignal1D`, `expand_multiplet_lines_hz(...)`.
  - Pure-Rust **SVG 1.1** exporter (proper XML attribute/text escaping, direction-aware implicit-H label placement e.g. `HO` left vs `OH` right, crisp bond-end trimming around atom labels, atom-highlight rings for bidirectional NMR linking, zero external fonts/URLs).
  - Pure-Rust **`%PDF-1.4`** vector exporter (valid header, `xref`, `%%EOF`, vector lines/wedges/hashes/labels using standard PDF Type 1 Helvetica metrics).
  - Pure-Rust anti-aliased rasterizer + `encode_rgba_png(width, height, rgba) -> Vec<u8>` (reusing existing `flate2` / `png` crate, deterministic CRC/IDAT).
- **`templates.rs`**:
  - Curated built-in 2D structure templates (benzene, cyclohexane/chair, cyclopentane, cyclopropane, cyclobutane, naphthalene, anthracene, pyridine, pyrimidine, pyrrole, furan, thiophene, indole, quinoline, morpholine, piperazine, proline, phenylalanine, tyrosine, tryptophan, common protecting groups).

#### Quantitative Done Gate (`T32.2`)
- SVG well-formedness (balanced tags, escaped text, zero external URLs), `%PDF-1.4` header/`xref`/`%%EOF` validity, PNG signature + CRC/DEFLATE decode check, `expand_multiplet_lines_hz` exact binomial splitting check, and template validity tests pass on native and `wasm32`.

---

### 3.3 `T32.3`: `crates/nmr-core/src/chem_analyt/`
**Review Bus Slice:** `t32_3_chem_analyt`
**Owned Files:** `crates/nmr-core/src/chem_analyt/{mod,nmr_predict,iupac_naming,jcamp_spec1d,mass_props,stoichiometry}.rs`, `crates/nmr-core/tests/chem_analyt_tests.rs`

#### Required Modules & Public Contract
- **`mod.rs`**:
  - `AnalytMol`, `AnalytAtom`, `AnalytBond`, `AtomStereoTag` (`None`, `R`, `S`), `BondStereoTag` (`None`, `Up`, `Down`, `Either`), `normalize_element_symbol`, `is_metal_element`.
  - Clean interface feeding FERRIC's untouched `nmr_gnn.rs` + embedded `v0.19.4` weights (`nmr_gnn_v2.bin`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`).
- **`nmr_predict.rs`**:
  - `NmrNucleus` (`H1`, `C13`), `NmrPrediction`, `NmrSignal`, `predict_nmr(...)` combining empirical additivity rules (Grant–Paul alkanes, Lindeman–Adams branched alkanes, Dorman alkenes, Pascual–Meier–Simon vinyl protons, aromatic substituent increments, solvent reference adjustments per Fulmer 2010) with FERRIC's original `GNN + HOSE` ensemble hook.
- **`iupac_naming.rs`**:
  - `mol_to_iupac_name(&AnalytMol) -> String` and `iupac_name_to_mol(&str) -> Result<AnalytMol, String>` covering core IUPAC 2013 Blue Book alkanes, alkenes, alkynes, cycloalkanes, monocyclic/fused aromatics, common functional suffixes/prefixes (alcohol, ketone, aldehyde, carboxylic acid, ester, amide, amine, nitrile, ether, halide, nitro, thiol), locants, and multiplicative prefixes (`di`, `tri`, `tetra`).
- **`mass_props.rs` & `stoichiometry.rs`**:
  - `compute_phys_chem_props(&AnalytMol)` returning Hill-ordered formula, average MW, monoisotopic exact mass, isotopic envelope distribution, degree of unsaturation (RDB/IHD), Wildman–Crippen cLogP, Ertl TPSA, HBD/HBA counts, rotatable bonds, and formal charge.
  - Reaction stoichiometry / limiting-reagent / theoretical-yield helper tables.
- **`jcamp_spec1d.rs`**:
  - `Spectrum1d`, `SpectrumKind`, `Synthesize1dOptions`, `canonical_solvent_name`, `residual_solvent_peaks`, `read_jcamp(&str)`, `write_jcamp(&Spectrum1d)`, Lorentzian/pseudo-Voigt 1D spectrum synthesis from `NmrPrediction`, and peak-picking helpers.
  - Supports `XYDATA` (AFFN, SQZ, DIF, DUP decompression with `FIRSTX`/`LASTX`/`YFACTOR`/`DELTAX` validation), `XYPOINTS`, `PEAK TABLE` (preserving `sticks = true` so callers distinguish discrete tables from continuous traces), multi-block `LINK` files, hard DoS caps (`MAX_JCAMP_POINTS`, `MAX_BLOCKS`, `MAX_DEPTH`), and clean `FERRIC` `##ORIGIN=` header (zero legacy editor names).

#### Quantitative Done Gate (`T32.3`)
- `JCAMP-DX` round-trip & AFFN/SQZ/DIF/DUP decompression tests (including multi-block `LINK`, `PEAK TABLE` `sticks=true`, and DoS caps).
- Exact-mass/formula/TPSA/LogP verification against reference constants (aspirin, ibuprofen, caffeine, glucose, ethanol, ethyl 2-acetoxybenzoate).
- IUPAC 2013 naming round-trip across common organic classes.
- NMR prediction parity against `v0.19.4` benchmark expectations (`GNN + HOSE` untouched, zero regression on shipped accuracy bounds).

---

## 4. Wave 2 & Wave 3 (`T32.4`–`T32.5`)

- **`T32.4` (`crates/nmr-gui/src/chem_canvas.rs`, `t32_4_chem_canvas`):** Clean-room native/`wasm32` `egui` 2D structure drawing canvas replacing `octet_canvas.rs`: bond/ring/atom tools, single-key heteroatom assignment, valence-safe outward functional-group sprouting, Quick Sketch paste popup (`SMILES`/`MOL`/read-only `.cdxml`), hit-testing, angle snapping, undo/redo history, live debounced prediction hook, bidirectional NMR atom <-> peak highlight, and lossless `.ferric` snapshot migration (accepting legacy snapshot JSON keys seamlessly while emitting neutral keys).
- **`T32.5` (Integration & Detachment):**
  1. Migrate all external callers (`nmr-core`, `nmr-cli`, `nmr-gui`) from `octet_*` to `chem_*` (keeping `nmr_gnn.rs`, weights, and original `symmetry.rs`).
  2. Delete `crates/nmr-core/src/octet_{mol,render,analyt}/` and `crates/nmr-gui/src/octet_canvas.rs`.
  3. Remove the `Octet-Draw` entry from `THIRD_PARTY.md` and update both About dialogs, `README.md`, `CONTRIBUTING.md`, `docs/manual/07-clean-room-provenance.md`, and `docs/manual/10-references-and-acknowledgments.md` to reflect 100% original/clean-room ownership.
  4. Verify zero remaining `Octet` / `SamChemMan` / `Sam Ellis` references in active source/docs (historical `CHANGELOG.md` entries may remain).
  5. Run full `AGENTS.md` gates: `fmt`, workspace + `wasm32` + `x86_64-pc-windows-gnu` checks, debug + release test suites, `build_web_demo.sh`, `check_docs_cli_flags.py`, `build_docs_manual.py`, `build_interactive_tours.py`, `package_release.py`, and 5-seed Ubiquitin & `CISD3` benchmarks with `0`-byte diff on `docs/specs/03-assignment.md`.

---

## 5. Compatibility & Safety Notes
- Existing `.ferric` files saved by `v0.20.2` MUST continue to open cleanly in `v0.20.3` (snapshot deserializers accept legacy JSON field names when present).
- All `.cdxml` imports are strictly read-only, opt-in, and sandboxed against XXE, entity expansion, oversized payloads, and deeply nested XML trees.
- No binary `.cdx` decoder is permitted anywhere in FERRIC.
