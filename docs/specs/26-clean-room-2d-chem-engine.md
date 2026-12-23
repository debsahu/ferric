# Spec 26: Clean-Room 2D Chemical Engine, Analytical Helpers & Canvas (`v0.20.3`, Phase 32)

**Status:** Compiler-Proven Contract (Declaration Stubs Committed on `main`)
**Compile Proof:** Verified inside an isolated throwaway worktree with `pub mod octet_{mol,render,analyt};` disabled, frozen original files (`symmetry.rs`, `nmr_gnn.rs`, `octet_assign.rs`) retargeted by path/import only, and `octet_canvas.rs` stubbed: `cargo check --workspace --all-targets` (`4.00 s`) and `cargo check -p nmr-gui --target wasm32-unknown-unknown` (`3.05 s`) both exit **`0`** (log: `data/private/spec26_compile_proof.log`).
**Target Release:** `v0.20.3`
**Tasks:** `T32.1`–`T32.5`
**Owned Crates:** `crates/nmr-core`, `crates/nmr-gui`, `crates/nmr-cli`, `THIRD_PARTY.md`, `docs/`

---

## 1. Objective & Clean-Room Firewall

Phase 32 replaces every remaining third-party-adapted 2D chemical editor, cheminformatics helper, vector renderer, and `egui` drawing canvas module with **100% original clean-room Rust** implemented strictly from open specifications, peer-reviewed literature, and the exact public API contract in §3 below, allowing complete detachment of the adapted upstream entry from `THIRD_PARTY.md` while keeping all original FERRIC scientific engines untouched.

### 1.1 Non-Negotiable Firewall Rules
1. **Fresh-context clean-room implementers:** Every Wave 1 (`T32.1`–`T32.3`) and Wave 2 (`T32.4`) implementer MUST run in a fresh context that has never opened any adapted `octet_*` file. Implementers MUST work strictly from this specification, open standards, peer-reviewed papers, and the empty `pub mod chem_*` stubs committed on `main` prior to branching. Every handoff on `scripts/review_bus.py` MUST include `--files-read-file` listing every file the implementer opened.
2. **Frozen original FERRIC modules (path/import edits ONLY during `T32.5` integration):**
   - `crates/nmr-core/src/octet_mol/symmetry.rs` (moved verbatim to `chem_mol/symmetry.rs`; only `use` / module-path lines may change).
   - `crates/nmr-core/src/octet_analyt/nmr_gnn.rs` + embedded `v0.19.4` trained weights (`nmr_gnn_v2.bin`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`) — only `use` / module-path lines may change.
   - `crates/nmr-core/src/octet_assign.rs` (renamed neutrally to `chem_assign.rs`; only `use` / module-path lines may change).
   - All QM multiplet engines (`qm_multiplet.rs`, `qm_whole_mol.rs`, `qm_irrep.rs`), `evidence_graph.rs`, `dossier_export.rs`, `project.rs`, and `archive_io.rs`.
3. **Mandatory GNN Invariance Gate:** On a fixed reference set of `>= 20` diverse molecules (aliphatics, fused aromatics, heterocycles, chiral drugs, charged species, polycycles), `try_extract_nmr_graph_features` and `predict_nmr` (`1H` + `13C`) executed via `chem_mol` + `chem_analyt` MUST match the pre-Phase-32 `v0.20.2` baseline with **`0` feature mismatches** and **`< 1e-6 ppm` prediction delta**.
4. **Zero commercial/proprietary vendor trademarks** in module names, file paths, identifiers, UI labels, exported headers, or docs.
5. **Pure Rust, zero new copyleft/network dependencies, `wasm32`-clean:** Every module in `chem_mol`, `chem_render`, `chem_analyt`, and `chem_canvas` MUST compile cleanly on native (`x86_64`, `aarch64`, `x86_64-pc-windows-gnu`) and `wasm32-unknown-unknown` with zero new crates outside the `AGENTS.md` allowlist (`MIT`, `BSD-2/3`, `Apache-2.0`, `ISC`, `Zlib`).
6. **Module provenance headers:** Every new `.rs` file starts with a docstring citing the exact open specifications and peer-reviewed papers it implements (or stating it is original clean-room design).
7. **Pre-committed empty module stubs:** `pub mod chem_analyt;`, `pub mod chem_mol;`, and `pub mod chem_render;` are committed as empty stubs on `main` BEFORE Wave 1 branches fork, so Wave 1 slices make **zero shared edits** to `crates/nmr-core/src/lib.rs`.

---

## 2. Authoritative Open Standards & Literature Citations

| Domain | Permitted Authoritative Sources |
|---|---|
| **SMILES & Reactions** | OpenSMILES Specification v1.0 (Craig A. James et al.) |
| **InChI / InChIKey** | IUPAC InChI Technical Manual v1.06 (Heller et al., *J. Cheminform.* 2015, 7:23) |
| **CTfile (`MOL` V2000/V3000, `SDF`)** | Public CTfile Formats Specification (Dalby et al., *J. Chem. Inf. Comput. Sci.* 1992, 32, 244–255) |
| **Read-only `.cdxml` XML Import** | Publicly documented CDXML XML schema specification (read-only XML subset only; zero binary `.cdx`, zero export, zero vendor trademarks) |
| **Rings, Bridges & Aromaticity** | Tarjan (1972) bridges / biconnected components; Horton (1987) / Hanser, Jauffret & Kaufmann (1996) SSSR; Hückel `4n + 2` aromaticity rules |
| **Stereochemistry (CIP)** | IUPAC Recommendations 2013 P-92 Cahn–Ingold–Prelog `(R)/(S)` and `(E)/(Z)` priority rules; Hanson et al. (*J. Chem. Inf. Model.* 2018, 58, 1755–1765) |
| **2D Layout** | Trigonometric regular polygons for rings, BFS substituent growth, Kamada–Kawai / spring-repulsion overlap relaxation |
| **Vector / Raster Rendering** | W3C SVG 1.1; ISO 32000-1 / `%PDF-1.4` vector graphics; ISO/IEC 15948 PNG (`flate2` / `png`); ACS/RSC/JOC/Nature style tables |
| **NMR Additivity & Solvents** | Grant & Paul (1964); Lindeman & Adams (1971); Dorman, Jautelat & Roberts (1971); Pascual, Meier & Simon (1966); Pretsch, Bühlmann & Badertscher (2009); Fulmer et al. (*Organometallics* 2010, 29, 2176–2179) |
| **IUPAC Naming & Properties** | IUPAC 2013 Blue Book (*Nomenclature of Organic Chemistry*); IUPAC atomic weights & NIST monoisotopic masses; Wildman & Crippen (1999) LogP; Ertl, Rohde & Selzer (2000) TPSA |
| **JCAMP-DX 1D** | McDonald & Wilks (*Appl. Spectrosc.* 1988, 42, 151–162); Davies & Lampen (*Appl. Spectrosc.* 1993, 47, 1093–1099); Lampen et al. (*Pure Appl. Chem.* 1999, 71, 1549–1556) |

---

## 3. Compiler-Proven Public Rust API Contracts (Wave 1 Parallel Slices)

The authoritative, compiler-verified Rust declarations (structs, enums, field names, types, trait impls, and function signatures — with `todo!()` bodies and zero copied comments or implementations) live directly in the stub modules on `main`:
- `crates/nmr-core/src/chem_mol/{mod,graph,layout,stereo,abbreviations,sequences,mol_sdf,smiles_inchi,cdxml_import,symmetry}.rs`
- `crates/nmr-core/src/chem_render/{mod,styles,svg_pdf,templates}.rs`
- `crates/nmr-core/src/chem_analyt/{mod,nmr_predict,iupac_naming,jcamp_spec1d,mass_props,stoichiometry,nmr_gnn}.rs`

*(During `T32.5`, the declaration-only stubs for `chem_mol/symmetry.rs` and `chem_analyt/nmr_gnn.rs` are replaced verbatim by the frozen original files from `octet_*` with path/import edits only.)*

Wave 1 clean-room implementers MUST implement the `todo!()` bodies strictly from open standards and peer-reviewed literature without modifying public signatures, and remove `#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]` from each file they complete.

### 3.1 Key Alignment Notes (`chem_mol`, `chem_render`, `chem_analyt`)
- **`chem_mol::graph::ChemError`**: named-field struct `{ pub message: String }` (not a tuple struct).
- **`chem_mol::graph::BondKind`**: `{ Single, Double, Triple, Aromatic, WedgeUp, HashDown, HollowWedge, Wavy, Bold, Dashed, Dative, Hydrogen, Ionic }` (no `Coordinate`). `order_u8()` returns `1` for `Single`/`WedgeUp`/`HashDown`/`HollowWedge`/`Wavy`/`Bold`/`Dashed`/`Aromatic`, `2` for `Double`, `3` for `Triple`, and `0` for `Dative`/`Hydrogen`/`Ionic`.
- **`chem_mol::graph::Radical`**: 4-state `{ None, Singlet, Doublet, Triplet }`.
- **`chem_mol::graph::DoubleBondGeometry`**: `{ Auto, Cis { ref_a: usize, ref_b: usize }, Trans { ref_a: usize, ref_b: usize }, Either }`.
- **`chem_mol::graph::Atom`**: includes `z`, `symbol`, `isotope`, `formal_charge`, `radical`, `explicit_valence`, `explicit_hydrogens`, `aromatic`, `x`, `y`, `z_coord`, `superatom_label`, `inner_fragment`, `atom_number`, `atom_map`, `attachment_point`, `multi_center_atoms`, `parity: Option<TetrahedralParity>`.
- **`chem_mol::graph::Molecule`**: includes `name`, `comment`, `atoms`, `bonds`, `properties: BTreeMap<String, String>`.
- **`chem_mol::graph::ChemDocument`**: includes `title`, `molecules`, `reaction_arrows`, `curved_arrows`, `brackets`, `orbitals`, `tlc_plates`, `text_boxes`, `shapes` (plus supporting structs in `graph.rs`).
- **`chem_mol::stereo`**: includes `perceive_sssr`, `perceive_aromaticity`, `kekulize`, `perceive_cip`, `perceive_huckel_graph_aromaticity`, and `find_kekule_variable_bonds` matching the frozen `symmetry.rs` and `nmr_gnn.rs` call signatures verbatim.
- **`chem_mol::abbreviations` / `sequences` / `mol_sdf` / `smiles_inchi` / `cdxml_import`**: `expand_abbreviations(&mut Molecule) -> Result<usize, ChemError>`, `parse_condensed_formula`, `build_peptide_2d`, `parse_biopolymer_sequence`, `read_mol`, `write_mol_v2000 -> Result<String, ChemError>`, `write_mol_v3000 -> String`, `read_sdf`, `write_sdf -> String`, `parse_smiles`, `write_canonical_smiles -> String`, `parse_reaction_smiles`, `write_reaction_smiles -> String`, `parse_inchi`, `write_inchi`, `write_inchikey`, and read-only `cdxml_import::read_cdxml_xml` (rejecting DTD/XXE, `8 MiB` cap, depth `64`, `100_000` elements, zero binary `.cdx`, zero export).
- **`chem_render::svg_pdf::BondOrder`**: `{ Single, Double, Triple, Aromatic, Quadruple, HydrogenBond }`.
- **`chem_render::svg_pdf::BondStereo`**: `{ None, UpWedge, DownHash, UpHollow, Wavy, Dative, Bold, Dashed, CrossedDouble }`.
- **`chem_analyt::BondStereoTag`**: `{ None, Up, Down, Either, Cis, Trans, Slash, Backslash }`.
- **`chem_analyt`**: exact caller/frozen-file structs and signatures live in `crates/nmr-core/src/chem_analyt/{mod,nmr_predict,iupac_naming,jcamp_spec1d,mass_props,stoichiometry}.rs` (with opaque placeholder structs `HeavyAtom`/`EnvEdge` for private fields inside `TopologicalEnv` so internal layouts stay uncopied).

### 3.2 Honest Standard InChI & InChIKey Contract (Critical)
- **NEVER emit a string prefixed with `InChI=1S/` or formatted like a 27-character `InChIKey` (`14-10-1`) unless it strictly matches published IUPAC standard InChI / InChIKey output.**
- Mandatory published reference test set (`write_inchi` / `write_inchikey`):

| Molecule | SMILES | Standard InChI | Standard InChIKey |
|---|---|---|---|
| Methane | `C` | `InChI=1S/CH4/h1H4` | `VNWKTOKETHGBQD-UHFFFAOYSA-N` |
| Water | `O` | `InChI=1S/H2O/h1H2` | `XLYOFNOQVPJJNP-UHFFFAOYSA-N` |
| Ethanol | `CCO` | `InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3` | `LFQSCWFLJHTTHZ-UHFFFAOYSA-N` |
| Acetic acid | `CC(=O)O` | `InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)` | `QTBSBXVTEAMEQO-UHFFFAOYSA-N` |
| Acetone | `CC(=O)C` | `InChI=1S/C3H6O/c1-3(2)4/h1-2H3` | `CSCPPACGZOOCGX-UHFFFAOYSA-N` |
| Benzene | `c1ccccc1` | `InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H` | `UHOVQNZJYSORNB-UHFFFAOYSA-N` |
| Ethyl acetate | `CCOC(C)=O` | `InChI=1S/C4H8O2/c1-3-6-4(2)5/h3H2,1-2H3` | `XEKOWRVHYACXOJ-UHFFFAOYSA-N` |
| Glycine | `NCC(=O)O` | `InChI=1S/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)` | `DHMQDGOQFOQNFH-UHFFFAOYSA-N` |
| L-Alanine | `C[C@H](N)C(=O)O` | `InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1` | `QNAYBMKLOCPYGJ-REOHCLBHSA-N` |
| Aspirin | `CC(=O)Oc1ccccc1C(=O)O` | `InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)` | `BSYNRYMUTXBXSQ-UHFFFAOYSA-N` |
| (S)-Ibuprofen | `CC(C)Cc1ccc([C@H](C)C(=O)O)cc1` | `InChI=1S/C13H18O2/c1-9(2)8-11-4-6-12(7-5-11)10(3)13(14)15/h4-7,9-10H,8H2,1-3H3,(H,14,15)/t10-/m0/s1` | `HEFNNWSXXWATRW-JTQLQIEISA-N` |

- If full IUPAC InChI/InChIKey canonicalization cannot be verified across the full reference set (or for unsupported stereochemical/tautomeric/inorganic layers), `T32.1` MUST instead expose a neutral structural identifier (`write_structural_id(&Molecule) -> String`, `write_structural_hash(&Molecule) -> String`) with **no `InChI=1S/` prefix and no `14-10-1` InChIKey format**, and explicitly note the scope in `HANDOFF_R1.md`.

### 3.3 Quantitative Done Gates (`T32.1`–`T32.3`)
- **`T32.1` (`t32_1_chem_mol`):** OpenSMILES parse + `write_canonical_smiles` idempotency across `>= 50` diverse molecules; `perceive_cip` matches reference `(R)/(S)` & `(E)/(Z)`; `find_kekule_variable_bonds` & `perceive_huckel_graph_aromaticity` Kekulé-placement invariance; CTfile V2000/V3000 `MOL`/`SDF` round-trip; `.cdxml` XXE/DTD/size/depth/node caps & binary header refusal; honest InChI/InChIKey check against the 11-molecule table above; native + `wasm32` clean.
- **`T32.2` (`t32_2_chem_render`):** SVG 1.1 well-formedness (zero external URLs/fonts, XML escaping, direction-aware H labels), valid `%PDF-1.4` header/`xref`/`%%EOF`, PNG signature/CRC/DEFLATE decode check, exact binomial `expand_multiplet_lines_hz`, template validity; native + `wasm32` clean.
- **`T32.3` (`t32_3_chem_analyt`):** `JCAMP-DX` AFFN/SQZ/DIF/DUP round-trip, multi-block `LINK`, `PEAK TABLE` `sticks=true`, DoS caps, clean `##ORIGIN= FERRIC` header; exact-mass/formula/TPSA/LogP verification against reference constants; IUPAC 2013 naming round-trip; NMR additivity & prediction parity on native + `wasm32`.

---

## 4. Wave 2 & Wave 3 (`T32.4`–`T32.5`)

- **`T32.4` (`crates/nmr-gui/src/chem_canvas.rs`, `t32_4_chem_canvas`):** Clean-room native/`wasm32` `egui` 2D structure drawing canvas replacing `octet_canvas.rs`, accepting legacy `.ferric` snapshot JSON keys seamlessly while emitting neutral keys.
- **`T32.5` (Integration & Detachment):**
  1. Move frozen original `symmetry.rs`, `nmr_gnn.rs`, and `octet_assign.rs` (`-> chem_assign.rs`) changing **only** module paths / `use` imports.
  2. Run the mandatory **GNN invariance check** (`0` feature diffs, `< 1e-6 ppm` prediction diffs vs `v0.20.2` baseline on `>= 20` diverse molecules).
  3. Migrate external callers (`nmr-core`, `nmr-cli`, `nmr-gui`) from `octet_*` to `chem_*`.
  4. Delete `crates/nmr-core/src/octet_{mol,render,analyt}/` and `crates/nmr-gui/src/octet_canvas.rs`.
  5. Remove the `Octet-Draw` entry from `THIRD_PARTY.md` and update both About dialogs, `README.md`, `CONTRIBUTING.md`, `docs/manual/07-clean-room-provenance.md`, and `docs/manual/10-references-and-acknowledgments.md`.
  6. Verify zero remaining `Octet` / `SamChemMan` / `Sam Ellis` references in active source/docs (historical `CHANGELOG.md` entries may remain).
  7. Pass full `AGENTS.md` gates: `fmt`, workspace + `wasm32` + `x86_64-pc-windows-gnu`, debug + release test suites, `build_web_demo.sh`, docs/tours/packaging checks, and 5-seed Ubiquitin & `CISD3` benchmarks with `0`-byte diff on `docs/specs/03-assignment.md`.

---

## 5. Compatibility & Safety Notes
- Existing `.ferric` files saved by `v0.20.2` MUST continue to open cleanly in `v0.20.3`.
- All `.cdxml` imports are strictly read-only, opt-in, and sandboxed against XXE, entity expansion, oversized payloads, and deeply nested XML trees.
- No binary `.cdx` decoder is permitted anywhere in FERRIC.
