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
2. **Frozen original FERRIC modules (path/import edits ONLY during `T32.5` integration — NO Wave 1 slice may implement or replace them; their `todo!()` stubs stay untouched through Wave 1):**
   - `crates/nmr-core/src/octet_mol/symmetry.rs` (moved verbatim to `chem_mol/symmetry.rs`; only `use` / module-path lines may change).
   - `crates/nmr-core/src/octet_analyt/nmr_gnn.rs` + embedded `v0.19.4` trained weights (`nmr_gnn_v2.bin`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`) — only `use` / module-path lines may change.
   - `crates/nmr-core/src/octet_assign.rs` (renamed neutrally to `chem_assign.rs`; only `use` / module-path lines may change).
   - All QM multiplet engines (`qm_multiplet.rs`, `qm_whole_mol.rs`, `qm_irrep.rs`), `evidence_graph.rs`, `dossier_export.rs`, `project.rs`, and `archive_io.rs`.
3. **Mandatory Invariance & Accuracy Gates:**
   - **GNN, HOSE, and fused (`Ensemble`) predictions (executed in `T32.5`, because `chem_analyt/nmr_gnn.rs` stays a `todo!()` stub during Wave 1):** On a fixed reference set of `>= 20` diverse molecules (aliphatics, fused aromatics, heterocycles, chiral drugs, charged species, polycycles), `try_extract_nmr_graph_features` and `predict_nmr` (`1H` + `13C`) executed via `chem_mol` + `chem_analyt` MUST match the pre-Phase-32 `v0.20.2` baseline with **`0` feature mismatches** and **`< 1e-6 ppm` prediction delta**.
   - **Additivity-only atoms (`NmrPredictorMode::Additivity` or fallback when GNN & HOSE both miss):** Because `v0.20.2` uses empirical increments tuned on FERRIC's internal data that are not published in the literature, `< 1e-6 ppm` parity does not apply to additivity-only predictions. Instead, compare both `v0.20.2` and the clean-room additivity engine against experimental shifts, require no meaningful loss of accuracy, and report both MAEs.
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

*(No Wave 1 slice may implement or modify `chem_mol/symmetry.rs` or `chem_analyt/nmr_gnn.rs`; during `T32.5`, both declaration-only stubs are replaced verbatim by the frozen original files from `octet_*` with path/import edits only.)*

Wave 1 clean-room implementers MUST implement the `todo!()` bodies strictly from open standards and peer-reviewed literature without modifying public signatures, and remove `#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]` from each file they complete.

### 3.1 Key Alignment Notes (`chem_mol`, `chem_render`, `chem_analyt`)
- **`chem_mol::graph::ChemError`**: named-field struct `{ pub message: String }` (not a tuple struct).
- **`chem_mol::graph::BondKind`**: `{ Single, Double, Triple, Aromatic, WedgeUp, HashDown, HollowWedge, Wavy, Bold, Dashed, Dative, Hydrogen, Ionic }` (no `Coordinate`). `order_u8()` returns `1` for `Single`/`WedgeUp`/`HashDown`/`HollowWedge`/`Wavy`/`Bold`/`Dashed`/`Aromatic`, `2` for `Double`, `3` for `Triple`, and `0` for `Dative`/`Hydrogen`/`Ionic`.
- **`chem_mol::graph::Radical`**: 4-state `{ None, Singlet, Doublet, Triplet }`.
- **`chem_mol::graph::DoubleBondGeometry`**: `{ Auto, Cis { ref_a: usize, ref_b: usize }, Trans { ref_a: usize, ref_b: usize }, Either }`.
- **`chem_mol::graph::Atom`**: includes `z`, `symbol`, `isotope`, `formal_charge`, `radical`, `explicit_valence`, `explicit_hydrogens`, `aromatic`, `x`, `y`, `z_coord`, `superatom_label`, `inner_fragment`, `atom_number`, `atom_map`, `attachment_point`, `multi_center_atoms`, `parity: Option<TetrahedralParity>`.
- **`chem_mol::graph::Molecule`**: includes `name`, `comment`, `atoms`, `bonds`, `properties: BTreeMap<String, String>`.
- **`chem_mol::graph::ChemDocument`**: includes `title`, `molecules`, `reaction_arrows`, `curved_arrows`, `brackets`, `orbitals`, `tlc_plates`, `text_boxes`, `shapes` (plus supporting structs in `graph.rs`).
- **`chem_mol` caller-visible contracts (added from `T32.1` R1 review):**
  - `neighbors` and `covalent_neighbors` return **`(neighbor_atom, bond)`** (NOT `(bond, atom)`). `covalent_neighbors` excludes `Dative`, `Hydrogen`, and `Ionic`; `neighbors` excludes `Hydrogen` and `Ionic` only.
  - `perceive_center_pyramid` returns `[a0, a1, a2, a3]` with `a0 -> a1 -> a2` **clockwise** when viewed with `a3` pointing away, derived from 3D coordinates, then wedges, then stored `TetrahedralParity` (honoring `clockwise` handedness); returns `None` for a wavy bond. Only the narrow end (`a`) of a wedge carries stereo (`CDXML` `WedgeEnd`/`WedgedHashEnd`/`HollowWedgeEnd` must swap `a` and `b`).
  - `Atom::new("D")` / `Atom::new("T")` produce hydrogen with isotope `2` / `3`; `Atom::new("Boc")` (and known abbreviations) sets `superatom_label`.
  - **CTfile / SDF:** Kekulize before writing V3000 (do NOT emit aromatic bond type `4`). `read_sdf` MUST accept a leading blank line before the header and a 2-line header (CDK style), and fails fast (`Err`) on malformed records. `$$$$` terminates a record **only when alone on a line**; escape or reject property values containing `$$$$`, blank lines, or lines starting with `>` (preventing field injection). V2000/V3000 preserve radicals/low-H via standard `M  RAD` / `VAL=` / `RAD=`. V3000 superatoms round-trip as `SUP` S-groups (`BEGIN SGROUP`) and multi-centre bonds as `ENDPTS=(...)`.
  - **Double-bond geometry, 3D & Hill contracts (added from `T32.1` R2/R3 review):** for coordinates from a file or drawing (MOL/CDXML), a double bond with stereo flag `0` derives E/Z from geometry (unspecified only if crossed/either, wavy neighbor, linear, or small ring); only SMILES-parser-generated coords must not invent stereo. Only stereogenic double bonds with unspecified geometry may be `Either` (carbonyls, terminal alkenes, and small-ring alkenes stay `Auto`). `has_3d_coords` is `true` when every atom has a `z` coordinate (even if all `0.0`). `perceive_endo_exo` keys results by the **ring atom** carrying the substituent and uses `z` when 3D coords exist. `perceive_chair_axial_equatorial` keys results by the **substituent atom** for both 2D and 3D chairs. Hill formula without carbon sorts all elements alphabetically including `H` (`[NH4+].[Cl-]` -> `ClH4N`).
  - **Strict validation (never silently coerce bad input):** reject MOL `NaN` coords, self-bonds, duplicate bonds, unknown elements (`Zz`), unsupported bond types; reject CDXML `Element="999"`, out-of-range `Charge`, bonds to missing IDs; reject SMILES `C==C`, `C=`, `=C`, `C()C`, `C(.)C`, `C12CC12`, unkekulizable `c1cccc1`/`n1cccc1`/`cc`, and saturating/overflowing charges (`[C` + 200 `+` + `]`).
  - **Abbreviations & sequences:** `SUPERATOM_TEMPLATES` MUST include `N3` plus `Boc Fmoc Cbz Ac Bz Ts Ms Tf TBS TBDPS TMS TIPS THP MOM Bn PMB Ph Mes tBu iPr nBu Et Me CF3 NO2 CN N3 COOH COOMe COOEt SO3H PO3H2`, each surviving expand → collapse → expand. `build_peptide_2d` accepts 3-letter sequences and caps (`H-Ala-Gly-Pro-Phe-OH`, `Ac-Ala-Cys-NH2`); `build_oligonucleotide_2d` accepts `5'-pATGC-3'` (with correct DNA/RNA C2'/C3' sugar stereo).
  - **Size & stack safety:** cap atom and repeat counts cleanly (e.g., reject `CH3(CH2)999999999CH3` promptly), keep a 1,000-atom chain fast, and guard against recursion overflow in SMILES writing.
  - **Honest InChI rule reinforcement:** lookup tables of test answers are strictly forbidden. Either implement genuine general InChI canonicalization verified outside the 11-row table, OR delete the table and expose neutral `write_structural_id` / `write_structural_hash` (with zero `InChI=1S/` prefix or `14-10-1` format); `inchi_to_inchikey` may be implemented generally from the published IUPAC InChIKey hash specification.
- **`chem_mol::stereo`**: includes `perceive_sssr`, `perceive_aromaticity`, `kekulize`, `perceive_cip`, `perceive_huckel_graph_aromaticity`, and `find_kekule_variable_bonds` matching the frozen `symmetry.rs` and `nmr_gnn.rs` call signatures verbatim.
- **`chem_mol::abbreviations` / `sequences` / `mol_sdf` / `smiles_inchi` / `cdxml_import`**: `expand_abbreviations(&mut Molecule) -> Result<usize, ChemError>`, `parse_condensed_formula`, `build_peptide_2d`, `parse_biopolymer_sequence`, `read_mol`, `write_mol_v2000 -> Result<String, ChemError>`, `write_mol_v3000 -> String`, `read_sdf`, `write_sdf -> String`, `parse_smiles`, `write_canonical_smiles -> String`, `parse_reaction_smiles`, `write_reaction_smiles -> String`, `parse_inchi`, `write_inchi`, `write_inchikey`, and read-only `cdxml_import::read_cdxml_xml` (rejecting DTD/XXE, `8 MiB` cap, depth `64`, `100_000` elements, zero binary `.cdx`, zero export).
- **`chem_render::svg_pdf::BondOrder`**: `{ Single, Double, Triple, Aromatic, Quadruple, HydrogenBond }`.
- **`chem_render::svg_pdf::BondStereo`**: `{ None, UpWedge, DownHash, UpHollow, Wavy, Dative, Bold, Dashed, CrossedDouble }`.
- **`chem_render` caller-visible contracts (added from `T32.2` R1 review):**
  - `regular_polygon_scene`: vertices run **clockwise** from the start angle (with y pointing up). Odd `n` with `aromatic = true` must never assign two double bonds to the same atom.
  - `fuse_polygon_on_bond`: returns **all `m` ring atoms** as `[a, b, new...]`, walking around the far side (never landing back on `a` or leaving a stretched closing bond). With `aromatic = true`, new bonds use alternating single/double orders forming a valid Kekulé structure, not `BondOrder::Aromatic`.
  - `chair_sprout_vectors`: `next_recommended` is axial for an unsubstituted ring atom and equatorial once a substituent is present.
  - For a stacked label (`StackedAbove`), the H token comes first, then the element.
  - `label_clearance_pt() > margin_width_pt` for every `JournalStyle` preset.
  - Presets: Wiley / Angewandte `17.0 pt` bond, `12 pt` label, `2.6 pt` bold, `2.0 pt` margin, `2.6 pt` hash, line `0.75 / 0.8 pt`; RSC `12.2 pt` bond, `7 pt` label, `1.6 pt` bold; Nature `10.8 pt` bond, `6 pt` label. `JACS` and `Nature` render black by default, not colored by element.
  - Template IDs use underscores (`_`), with **at least 50 templates**, including `cyclopentadiene`, `purine`, `chair_cyclohexane_1`, `chair_cyclohexane_2`, `boat_cyclohexane`, `norbornane`, `adamantane`, `trans_decalin`, `cis_decalin`, `steroid_core`, `alpha_d_glucopyranose_haworth`, `beta_d_glucopyranose_haworth`, `beta_d_glucopyranose_chair`, `beta_d_ribofuranose`, `adenosine`, `atp`, `peptide_beta_turn`, `ferrocene`, `square_planar_complex`, `octahedral_complex`, `tlc_plate`, `orbital_s`, `orbital_p`, `orbital_d`, `orbital_dz2`, `orbital_sp3`, and all 20 amino acids as `l_<name>` (including `l_aspartate`, `l_glutamate`, and `l_glycine`). Every molecular template MUST match its named compound in formula, connectivity, and stereochemistry (all peptide residues L: `S` except Cys `R`, Gly achiral).
  - Security/robustness: SVG output MUST start directly with `<svg xmlns="http://www.w3.org/2000/svg">` (no `<?xml ...?>` prolog); skip non-finite (`NaN`/`inf`) coordinates or J values in every backend; strip XML 1.0 illegal control characters in SVG, PDF, and PNG; handle multi-byte UTF-8 safely in `from_hex`; bound spectrum tick count & validate/swap `ppm_min > ppm_max`; saturate/bound raster coords and downscale scenes over `4096 px` instead of cropping.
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

### 3.3 HOSE Key and ONMR v2 Format

This section specifies the exact wire format and string-encoding rules for FERRIC's embedded `ONMR v2` shift tables (`crates/nmr-core/data/nmr_hose_v2.onmr`) so Wave 1 `T32.3` implements bit-exact compatibility strictly from this specification and test vectors without inspecting any `octet_*` file.

- **T32.1 dependency (non-negotiable):** HOSE key perception and aromaticity depend on `chem_mol::stereo::find_kekule_variable_bonds` and `chem_mol::stereo::perceive_huckel_graph_aromaticity`. In a standalone `T32.3` branch both functions remain `todo!()` stubs until `T32.1` lands, so the HOSE vector tests will panic there. `T32.3` **MUST NOT** write its own copies inside `chem_analyt` or modify `chem_mol`; it should call `crate::chem_mol::stereo::{find_kekule_variable_bonds, perceive_huckel_graph_aromaticity}` directly, and **MUST hold its handoff until `t32_1_chem_mol` reaches `commit=GO` and is merged into the `T32.3` branch**.
- **Heavy-atom graph normalization:** Drop protium atoms (element `"H"` with isotope absent or equal to `1`); retain deuterium (`D` / `2H`), tritium (`T` / `3H`), and all other atoms, preserving each atom's element symbol, formal charge, and total attached hydrogen count (explicit + implicit). Retain only bonds whose endpoints both survive normalization, remapped to dense heavy-atom indices.
- **Pi-electron contribution rules (`AnalytMol::perceive_aromaticity_flags`):** Aromaticity perception delegates ring-block enumeration and Hückel `4n + 2` checking to `chem_mol::stereo::perceive_huckel_graph_aromaticity` on covalent ring edges, supplying each atom's pi-electron contribution inside a candidate **2-edge-connected** block as follows:
  - **Callback contract:** `pi_contrib_in_block(atom, block_bonds)` receives the global atom index and the `BTreeSet<usize>` of **original bond indices** (`orig_bond_idx` from `cov_edges`) in the 2-edge-connected block — **NOT atom indices**. Both are `BTreeSet<usize>`, so passing atom indices compiles silently and breaks aromaticity.
  - **Eligible elements:** Only `C`, `N`, `O`, `S`, `Se`, `Te`, `B`, `P`, and `As` may contribute; all other elements are disqualified (`None`).
  - **Bond counting and disqualifiers:** Ignore zero-order bonds and bonds to protium (`H` with isotope absent or `1`) when counting heavy-atom degree (`total_heavy_deg`). A bond of order `>= 3` anywhere on the atom (inside or outside the block) disqualifies the atom. Inside the block, count double bonds (`endo_block_double`) and aromatic-flagged bonds (`endo_block_arom`). Outside the block, a double bond to `O`, `S`, `Se`, `Te`, or `N` sets `exo_double_hetero = true`; a double bond to any other element (e.g., exocyclic `C=C` as in fulvene) disqualifies the atom.
  - **Total degree and double-bond limits:** Let `total_deg = total_heavy_deg + total_h_count`. Disqualify the atom if `endo_block_double > 1`, or if `total_deg >= 4` **unless** the atom is neutral 4-connected phosphorus (`P`, formal charge `0`, `total_deg == 4`).
  - **Unkekulized aromatic blocks:** A block is unkekulized when at least one bond in the block carries the aromatic flag and zero bonds in the block have bond order `2`. Define `has_unkek_arom = block_unkekulized && endo_block_arom > 0`.

  | Element | Charge | Contribution | Required Condition |
  |---|---|---:|---|
  | `C` | `0` | `0` | `exo_double_hetero`, `endo_block_double == 0`, `total_deg == 3` (e.g., carbonyl in 2-pyridone or tropone) |
  | `C` | `0` | `1` | not `exo_double_hetero`, `(endo_block_double == 1 \|\| has_unkek_arom)`, `total_deg == 3` |
  | `C` | `-1` | `2` | `endo_block_double == 0`, not `exo_double_hetero`, `total_deg <= 3` |
  | `C` | `+1` | `0` | `endo_block_double == 0`, not `exo_double_hetero`, `total_deg <= 3` |
  | `N`, `P`, `As` | `0` | `1` | not `exo_double_hetero`, `(endo_block_double == 1 \|\| (has_unkek_arom && endo_block_double == 0))`, and (`total_deg == 2`, or `P` with `total_deg == 4`) |
  | `N`, `P`, `As` | `0` | `2` | not `exo_double_hetero`, `endo_block_double == 0`, `total_deg == 3` |
  | `N` | `+1` | `1` | not `exo_double_hetero`, `(endo_block_double == 1 \|\| has_unkek_arom)`, `total_deg == 3` |
  | `N` | `-1` | `2` | not `exo_double_hetero`, `endo_block_double == 0`, `total_deg == 2` |
  | `O`, `S`, `Se`, `Te` | `0` | `2` | not `exo_double_hetero`, `endo_block_double == 0`, `total_deg == 2` |
  | `O`, `S`, `Se`, `Te` | `+1` | `1` | not `exo_double_hetero`, `(endo_block_double == 1 \|\| has_unkek_arom)`, `total_deg == 2` |
  | `B` | `0` | `0` | not `exo_double_hetero`, `endo_block_double == 0`, `total_deg == 3` |
  | `B` | `-1` | `1` | not `exo_double_hetero`, `(endo_block_double == 1 \|\| has_unkek_arom)`, `total_deg == 3` |
  | any other `(el, charge)` | — | disqualified | `None` |

- **Ring selection for `perceive_huckel_graph_aromaticity`:**
  - **2-edge-connected blocks (not biconnected):** Remove Tarjan bridges across `cov_edges` and take connected components of the remaining edges. Two rings sharing only a spiro atom (e.g., `9,9'-spirobifluorene`) belong to the **same** block; evaluate `pi_contrib_in_block(atom, &block_orig_bonds)` once per atom against the entire block's original bond-index set.
  - **Candidate cycles (not SSSR):** Restrict the block to edges where **both** endpoints returned `Some(_)`, remove Tarjan bridges from that pi-eligible subgraph `P`, and for each edge `e = (u, v)` in `P`, find **every tied shortest path** between `u` and `v` in `P \ {e}` of cycle length `3..=26` (capped at `2048` shortest paths emitted per edge). Deduplicate cycles by their vertex set.
  - **Fused ring systems (`1..=4` cycles):** Define two candidate cycles as adjacent iff they share at least one bond. For blocks with `> 24` cycles, rank neighbors canonically by `(shared_bond_count descending, (vset_len, eset_len, sorted_2_round_WL_colors) ascending)`, keep the top `16` plus ties at the 16th cutoff (capped at `64`), and symmetrize the adjacency list so enumeration stays atom- and bond-order invariant. Test every connected subset of `1` to `4` candidate cycles: compute the symmetric difference (XOR) of their bond sets and require it to form a **single simple cycle** of `3` to `26` bonds (every incident vertex has degree `2` and the edge set is connected).
  - **Hückel test & marking:** Sum the `pi_contrib_in_block` values over the **perimeter vertices only**. If the sum satisfies `sum >= 2 && (sum - 2) % 4 == 0` (`2, 6, 10, 14, ...`), mark **every atom and every bond of every cycle in the subset** (including shared interior bonds, not just the perimeter) as aromatic.
- **`find_kekule_variable_bonds` rules:**
  - Start with candidate atoms that have **exactly one** double bond, **no** triple bond, and **no** double bond that is a Tarjan bridge of the full covalent graph.
  - Iteratively restrict to single/double covalent edges between candidate atoms, remove Tarjan bridges of that subgraph, and drop any atom that no longer has degree `>= 2` or no longer retains exactly one double bond inside the surviving subgraph, repeating until convergence.
  - Partition the surviving subgraph into connected components (minimum `4` atoms). A bond is Kekulé-variable iff it lies on a cycle that **alternates strictly between single and double bonds** (starting from a double bond and stepping single, double, single, double back to the start; because odd rings can also appear inside alternating-path blossoms, a bipartite-only BFS is insufficient — use general alternating-cycle reachability / blossom-safe matching). Return one `bool` per bond indexed by `orig_bond_idx`.
- **Metal and η-hapto perception:** Treat element `"*"` or any metallic element (`is_metal_element`) as metal-like. For every heavy atom bonded to one or more metal-like atoms, record its adjacent metals. On any non-metal–non-metal bond where both endpoints share at least one adjacent metal, pick the shared metal minimizing the tuple `(metal_element_symbol, metal_heavy_degree, metal_heavy_index)` and mark both endpoints as η-coordinated to that metal. On every η-coordinated atom, set formal charge to `0` for HOSE purposes; if the atom is carbon, recompute its hydrogen count as `max(0, 4 - used)`, where `used` starts at `1` and adds `1` for each non-metal neighbor that is η-coordinated to the same metal, or the bond order for any other non-metal neighbor (bonds to metals are ignored in `used`). Aromaticity is projected from the original molecule's aromatic-atom perception and cleared (`false`) on every η-coordinated atom.
- **Atom labels and center head:** Format each heavy atom label as its element symbol followed by `"+"` for any strictly positive formal charge, `"-"` for any strictly negative formal charge, or `""` for neutral (a single sign character regardless of magnitude). Format the center atom head string as `{label}H{h}`, where `h` is the normalized hydrogen count. In `all_hose_codes`, the level-0 code equals `{label}H{h}` with `"^"` appended when the center is η-coordinated to a metal; spheres `1..=6` always use `{label}H{h}` **without** the trailing `"^"` on the head.
- **Bond marks and precedence:** Run non-recursive Tarjan bridge detection on the heavy graph, perceive Kekulé-variable covalent bonds (via `chem_mol::stereo::find_kekule_variable_bonds`, excluding bonds incident to η-coordinated atoms and clearing the flag on non-bridge aromatic-aromatic bonds). Assign each edge's bond mark by the first matching rule:
  1. `"~"` when both endpoints are η-coordinated to the same metal;
  2. `"^"` when the bond directly connects an η-coordinated atom to its assigned metal;
  3. `"*"` when the bond is a non-bridge bond between two aromatic atoms, **or** when it is flagged as Kekulé-variable;
  4. `"="` when bond order is `2`;
  5. `"%"` when bond order is `3`;
  6. `""` (empty string) otherwise.
- **Sphere traversal, delimiters, tie-breaking, and rolling hex compression:** Initialize `dist[center] = 0` and frontier `desc = {center: head}`. For each `level` from `1` through `6`:
  1. Iterate over every `(parent, parent_desc)` in the previous frontier and every incident edge `(parent -> v)`. If `v` has no assigned distance yet, assign `dist[v] = level`; if `dist[v] == level`, append `"{bond_mark}{parent_desc}"` to `reached[v]`; if `dist[v] < level`, skip the edge.
  2. For each atom `v` in `reached`, sort its incoming parent strings in ascending UTF-8/ASCII lexicographic order and join them with `","`.
  3. Collect same-sphere ring closures for `v`: for every edge of `v` whose other endpoint `u` also has `dist[u] == level`, emit `"{bond_mark}&"`. Sort those closure tokens lexicographically and concatenate them with `""` (no separator).
  4. Build the raw descriptor `"{label_v}({incoming_joined}){ring_closures_joined}"` and compress it to an 8-character lowercase hexadecimal string by computing `fnv1a_code_hash(NmrNucleus::H1, &raw)` — **always** using the `"1H:"` nucleus prefix during node compression, even when generating codes for `13C` lookups.
  5. Collect all 8-hex descriptors produced at sphere `level`, sort them lexicographically, join with `","`, append that sphere string to `spheres`, and emit the cumulative code for level `level` as `"{head}({spheres[0..level] joined by '/'})"`.
  6. `all_hose_codes` returns the 7-element vector `[level_0, level_1, ..., level_6]`.
- **`fnv1a_code_hash`:** Standard 32-bit FNV-1a (offset basis `0x811c_9dc5`, prime `0x0100_0193`, wrapping 32-bit unsigned multiplication) applied sequentially to the UTF-8 bytes of `"{nucleus}:{code}"`, where `nucleus` is `"13C"` for `NmrNucleus::C13` or `"1H"` for `NmrNucleus::H1`. Solvent-specific table lookups pass `code = "{canon_solvent}|{hose_code}"`.
- **`ONMR` v1/v2 binary layout:** Little-endian byte order. Begins with 4-byte ASCII magic `ONMR`, followed by `version: u32` (`1` means 2 sub-tables: `c13`, `h1`; `2` means 4 sub-tables: `c13`, `h1`, `solvent_c13`, `solvent_h1`), followed by one `u32` entry count `N_k` per sub-table (`16`-byte header for v1, `24`-byte header for v2). Immediately following the header are the sub-tables in order, each occupying exactly `10 * N_k` bytes in Structure-of-Arrays layout: `N_k` strictly ascending unique `u32` hashes, then `N_k` signed `i16` shifts in centi-ppm (divide by `100.0` for ppm), then `N_k` unsigned `u16` standard deviations in centi-ppm (divide by `100.0`), then `N_k` unsigned `u16` observation counts. Readers MUST reject bad magic, unsupported versions, truncated headers/bodies, integer overflows, duplicate or unsorted hashes, and any trailing unparsed bytes.
- **Solvent and level lookup order (`lookup_hose_table`):** Canonicalize the solvent to one of the 6 known solvent keys (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6` — note legacy `v0.19.2` index mapping for `ONMR v2`; unknown/missing maps to `None`). For pooled lookup, scan levels `6` down to `0` and keep the first hit with `count >= 1`. When a canonical solvent and solvent sub-table are both present, scan levels `6` down to `0` using key `"{canon_solvent}|{codes[level]}"` and keep the first hit with `count >= 1`.
  - **Fusion mode (`for_fusion == true`, used by `Ensemble`):** Accept the solvent hit if `level >= 4` and (`count >= 3` for `13C`, or `count >= 2 || pool_hit.count < 2` for `1H`); otherwise fall back to the pooled hit. `Ensemble` further gates any fusion hit on `level >= 4 && count >= 2`, and for `1H` heteroatom-bound protons (`X-H`) requires both a canonical solvent and a solvent-table hit.
  - **Standalone mode (`for_fusion == false`, used by `HoseOnly`):** Prefer the solvent hit if there is no pooled hit, or if (`count >= 3` for `13C`, or `count >= 2 || pool_hit.count < 2` for `1H`) **and** (`level >= 4 || level >= pool_hit.level`); otherwise return the pooled hit.
- **Empirical-Bayes variance smoothing & uncalibrated fusion scales:** With prior degrees of freedom `nu0 = 2.0`, sanitize non-finite or out-of-range (`< 0` or `> 100`) raw SDs to `sigma_prior`. For `13C`, `sigma_prior` by level is `1.3` (`>= 6`), `2.0` (`5`), `3.2` (`4`), `3.5` (`3`), `4.5` (`2`), `5.5` (`0..=1`), with `sigma_floor = 0.70` ppm. For `1H`, `sigma_prior` is `0.12` (`>= 6`), `0.18` (`5`), `0.28` (`4`), `0.35` (`3`), `0.42` (`2`), `0.50` (`0..=1`), with `sigma_floor = 0.05` ppm. With `n = max(count, 1)`, posterior variance is `((n - 1) * sd_clean^2 + nu0 * sigma_prior^2) / (n - 1 + nu0)`, and effective predictive variance is `post_var * (1 + 1 / n) + sigma_floor^2`. When no GNN calibration block is loaded, fusion uses `gnn_sd_scale = 0.85` for `13C` and `1.0` for `1H`, with `disagree_scale = 1.0`, `s_hose_hit = 1.0`, and `s_novel_mult = 1.0`.
- **Committed `v0.20.2` reference test vectors (schema v3):** `crates/nmr-core/tests/fixtures/spec26_hose_vectors.json` contains **63 molecules** (`512` heavy atoms, `16` η-coordinated atoms across `ferrocene_eta5` and `benzene_cr_co3_eta6`, plus `cisplatin` and `lithium_methoxide`, aliphatics, aromatics, fused aromatics/heterocycles, charged/zwitterions, halogenated, `E`/`Z`/chiral stereo, 13 aromaticity/Kekulé-variable edge cases: `cyclooctatetraene`, `pentalene`, `2_pyridone`, `benzoquinone`, `tropone`, `azulene`, `fulvene`, `biphenyl`, `thiophene_s_oxide`, `cyclopentadienyl_anion`, `tropylium`, `pyridine_n_oxide`, and `selenophene`, and 10 Hückel block/perimeter/antiaromatic edge cases: `porphine`, `18_annulene`, `pyrene`, `coronene`, `acenaphthylene`, `biphenylene`, `9_9_spirobifluorene`, `cyclopentadienone`, `cyclobutadiene`, and `cyclopropenylium` — giving `20` non-aromatic Kekulé-variable bonds across `cyclooctatetraene`, `pentalene`, and `cyclobutadiene`). Each molecule records `raw_aromatic_atoms` and `raw_aromatic_bonds` (the exact output of `perceive_aromaticity_flags` **before** η-coordination clearing), per-bond `aromatic` and `kekule_variable` flags (`bonds` and `kekule_variable_bonds`), and each heavy atom records `symmetry_class`, `aromatic`, `eta_metal`, all 7 HOSE code strings (`level 0..=6`), `13C` and `1H` FNV-1a hashes, and real `nmr_hose_v2.onmr` pooled and `CDCl3` lookup results (`258` pooled `13C`, `170` pooled `1H`, `119` `CDCl3` `13C`, `73` `CDCl3` `1H` hits). **Both `T32.1` and `T32.3` MUST match this fixture verbatim.**

### 3.4 Quantitative Done Gates (`T32.1`–`T32.3`)
- **`T32.1` (`t32_1_chem_mol`):** OpenSMILES parse + `write_canonical_smiles` idempotency across `>= 50` diverse molecules; `perceive_cip` matches reference `(R)/(S)` & `(E)/(Z)`; **100% exact match** on `raw_aromatic_atoms`, `raw_aromatic_bonds`, and `kekule_variable_bonds` across all 63 molecules in `crates/nmr-core/tests/fixtures/spec26_hose_vectors.json` (calling `perceive_huckel_graph_aromaticity` with the §3.3 pi-electron table and `find_kekule_variable_bonds` directly, plus Kekulé-placement invariance); CTfile V2000/V3000 `MOL`/`SDF` round-trip; `.cdxml` XXE/DTD/size/depth/node caps & binary header refusal; honest InChI/InChIKey check against the 11-molecule table above; native + `wasm32` clean.
- **`T32.2` (`t32_2_chem_render`):** SVG 1.1 well-formedness (zero external URLs/fonts, XML escaping, direction-aware H labels), valid `%PDF-1.4` header/`xref`/`%%EOF`, PNG signature/CRC/DEFLATE decode check, exact binomial `expand_multiplet_lines_hz`, template validity; native + `wasm32` clean.
- **`T32.3` (`t32_3_chem_analyt`):** **100% exact match** on all 63 molecules (`512` heavy atoms, `raw_aromatic_atoms`/`raw_aromatic_bonds`, per-bond `kekule_variable` flags, all 7 HOSE strings `0..=6`, all `13C`/`1H` FNV-1a hashes, and all pooled/`CDCl3` `ONMR v2` lookup hits) in `crates/nmr-core/tests/fixtures/spec26_hose_vectors.json` against `crates/nmr-core/data/nmr_hose_v2.onmr` (calling `chem_mol::stereo` after `T32.1` reaches `commit=GO` and is merged into `T32.3`'s branch); `JCAMP-DX` AFFN/SQZ/DIF/DUP round-trip, multi-block `LINK`, `PEAK TABLE` `sticks=true`, DoS caps, clean `##ORIGIN= FERRIC` header; exact-mass/formula/TPSA/LogP verification against reference constants; IUPAC 2013 naming round-trip; additivity & Student-t5 intervals; native + `wasm32` clean. *(GNN parity is explicitly deferred to `T32.5` while `chem_analyt/nmr_gnn.rs` remains a frozen stub.)*

---

## 4. Wave 2 & Wave 3 (`T32.4`–`T32.5`)

- **`T32.4` (`crates/nmr-gui/src/chem_canvas.rs`, `t32_4_chem_canvas`):** Clean-room native/`wasm32` `egui` 2D structure drawing canvas replacing `octet_canvas.rs`, accepting legacy `.ferric` snapshot JSON keys seamlessly while emitting neutral keys.
- **`T32.5` (Integration & Detachment):**
  1. Move frozen original `symmetry.rs`, `nmr_gnn.rs`, and `octet_assign.rs` (`-> chem_assign.rs`) changing **only** module paths / `use` imports.
  2. Run the mandatory **GNN, HOSE, and fused-prediction invariance gate** (`0` feature diffs, `< 1e-6 ppm` prediction delta vs `v0.20.2` baseline on `>= 20` diverse molecules) plus the **additivity-only MAE comparison** against experimental shifts (reporting both `v0.20.2` and clean-room MAEs).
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
