# Spec 26: Clean-Room 2D Chemical Engine, Analytical Helpers & Canvas (`v0.20.3`, Phase 32)

**Status:** Pre-Implementation Contract (Aligned with Frozen Original Modules)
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

## 3. Exact Public Rust API Contracts (Wave 1 Parallel Slices)

Every signature below matches the frozen original files (`symmetry.rs`, `nmr_gnn.rs`, `octet_assign.rs`) and current external callers verbatim, so implementers never need to inspect any adapted `octet_*` file.

### 3.1 `T32.1`: `crates/nmr-core/src/chem_mol/`
**Review Bus Slice:** `t32_1_chem_mol`
**Owned Files:** `crates/nmr-core/src/chem_mol/{mod,graph,layout,stereo,abbreviations,sequences,mol_sdf,smiles_inchi,cdxml_import}.rs`, `crates/nmr-core/tests/chem_mol_tests.rs`.

#### `chem_mol::graph`
```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChemError(pub String);
impl ChemError {
    pub fn new(msg: impl Into<String>) -> Self;
}
impl std::fmt::Display for ChemError { ... }
impl std::error::Error for ChemError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Radical {
    #[default]
    None,
    Singlet,
    Doublet,
    Triplet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TetrahedralParity {
    /// Four neighbor indices; `usize::MAX` encodes implicit H, `usize::MAX - 1` encodes a lone pair.
    pub neighbors: [usize; 4],
    pub clockwise: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DoubleBondGeometry {
    #[default]
    Auto,
    Cis { ref_a: usize, ref_b: usize },
    Trans { ref_a: usize, ref_b: usize },
    Either,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BondKind {
    Single,
    Double,
    Triple,
    Aromatic,
    WedgeUp,
    HashDown,
    HollowWedge,
    Wavy,
    Coordinate,
}
impl BondKind {
    /// Covalent bond order (`1`, `2`, `3`; `0` for `Coordinate`). Aromatic returns `1` or `2` per Kekulé convention (callers consult `aromatic` flags for delocalization).
    pub fn order_u8(&self) -> u8;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom {
    pub symbol: String,
    pub z: u8,
    pub x: f64,
    pub y: f64,
    pub z_coord: Option<f64>,
    pub formal_charge: i8,
    pub isotope: Option<u16>,
    pub radical: Radical,
    pub explicit_hydrogens: Option<u8>,
    pub aromatic: bool,
    pub parity: Option<TetrahedralParity>,
    pub superatom_label: Option<String>,
    pub multi_center_atoms: Vec<usize>,
}
impl Atom {
    pub fn new(symbol: &str) -> Self;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bond {
    pub a: usize,
    pub b: usize,
    pub kind: BondKind,
    pub double_geometry: DoubleBondGeometry,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Molecule {
    pub name: String,
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
}
impl Molecule {
    pub fn new() -> Self;
    pub fn add_atom(&mut self, atom: Atom) -> usize;
    pub fn add_bond(&mut self, a: usize, b: usize, kind: BondKind) -> usize;
    pub fn connected_components(&self) -> Vec<Vec<usize>>;
    pub fn covalent_neighbors(&self, atom_idx: usize) -> Vec<(usize, usize)>; // (neighbor_atom_idx, bond_idx)
    pub fn implicit_hydrogens(&self, atom_idx: usize) -> u8;
    pub fn total_hydrogens(&self, atom_idx: usize) -> u8;
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChemDocument {
    pub molecules: Vec<Molecule>,
}
impl ChemDocument {
    pub fn merged_molecule(&self) -> Molecule;
}

pub fn atomic_number_from_symbol(symbol: &str) -> u8;
```

#### `chem_mol::stereo`
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CipAtomDescriptor { R, S, PseudoR, PseudoS }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CipBondDescriptor { E, Z }

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CipResult {
    pub atoms: BTreeMap<usize, CipAtomDescriptor>,
    pub bonds: BTreeMap<usize, CipBondDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AromaticityResult {
    pub aromatic_atoms: Vec<bool>,
    pub aromatic_bonds: Vec<bool>,
}

pub fn perceive_sssr(mol: &Molecule) -> Vec<Vec<usize>>;
pub fn perceive_aromaticity(mol: &Molecule) -> AromaticityResult;
pub fn kekulize(mol: &mut Molecule) -> Result<(), ChemError>;
pub fn perceive_cip(mol: &Molecule) -> CipResult;

/// Called directly by frozen `nmr_gnn.rs` (exact signature required).
/// Partitions covalent edges `(u, v, orig_bond_idx)` into biconnected blocks, queries
/// `pi_contrib_in_block(atom_idx, &block_bond_indices)` for each atom's pi-electron contribution
/// (`None` if non-planar/disqualified), and returns `(aromatic_atoms, aromatic_bonds)` sized
/// `(n_atoms, n_orig_bonds)` via Hückel `4n + 2` rules.
pub fn perceive_huckel_graph_aromaticity<F>(
    n_atoms: usize,
    cov_edges: &[(usize, usize, usize)],
    n_orig_bonds: usize,
    pi_contrib_in_block: F,
) -> (Vec<bool>, Vec<bool>)
where
    F: Fn(usize, &BTreeSet<usize>) -> Option<usize>;

/// Called directly by frozen `symmetry.rs` and `nmr_gnn.rs` (exact signature required).
/// Identifies ring bonds whose single/double assignment alternates across valid Kekulé matchings
/// (returning a `Vec<bool>` of length `bond_orders.len()`), so downstream invariants are
/// independent of arbitrary Kekulé placement.
pub fn find_kekule_variable_bonds(
    n: usize,
    cov_edges: &[(usize, usize, usize)],
    bond_orders: &[u8],
) -> Vec<bool>;
```

#### `chem_mol::{layout, abbreviations, sequences, mol_sdf, smiles_inchi, cdxml_import}`
```rust
// layout.rs
pub fn clean_2d(mol: &mut Molecule);
pub fn clean_2d_with_bond_length(mol: &mut Molecule, bond_length: f64);

// abbreviations.rs
pub fn expand_abbreviations(mol: &mut Molecule) -> Result<usize, ChemError>;
pub fn parse_condensed_formula(formula: &str) -> Result<Molecule, ChemError>;

// sequences.rs
pub fn build_peptide_2d(seq: &str) -> Result<Molecule, ChemError>;
pub fn parse_biopolymer_sequence(text: &str) -> Result<Molecule, ChemError>;

// mol_sdf.rs
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SdfRecord {
    pub molecule: Molecule,
    pub properties: Vec<(String, String)>,
}
pub fn read_mol(mol_text: &str) -> Result<Molecule, ChemError>;
pub fn write_mol_v2000(mol: &Molecule) -> Result<String, ChemError>;
pub fn write_mol_v3000(mol: &Molecule) -> String;
pub fn read_sdf(sdf_text: &str) -> Result<Vec<SdfRecord>, ChemError>;
pub fn write_sdf(records: &[SdfRecord]) -> String;

// smiles_inchi.rs
pub fn parse_smiles(smiles: &str) -> Result<Molecule, ChemError>;
pub fn write_canonical_smiles(mol: &Molecule) -> String;
pub fn parse_reaction_smiles(rxn_smiles: &str) -> Result<ChemDocument, ChemError>;
pub fn write_reaction_smiles(doc: &ChemDocument) -> String;
pub fn parse_inchi(inchi: &str) -> Result<Molecule, ChemError>;

// cdxml_import.rs (read-only public XML subset; NO binary .cdx, NO export)
pub fn read_cdxml_xml(xml: &str) -> Result<Molecule, ChemError>;
```

#### Honest Standard InChI & InChIKey Contract (Critical)
- **NEVER emit a string prefixed with `InChI=1S/` or formatted like a 27-character `InChIKey` (`14-10-1`) unless it strictly matches published IUPAC standard InChI / InChIKey output.**
- Mandatory published reference test set (`write_inchi` / `write_inchikey` — or `Result` if unsupported layers are declined):

| Molecule | Standard InChI | Standard InChIKey |
|---|---|---|
| Methane (`C`) | `InChI=1S/CH4/h1H4` | `VNWKTOKETHGBQD-UHFFFAOYSA-N` |
| Water (`O`) | `InChI=1S/H2O/h1H2` | `XLYOFNOQVPJJNP-UHFFFAOYSA-N` |
| Ethanol (`CCO`) | `InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3` | `LFQSCWFLJHTTHZ-UHFFFAOYSA-N` |
| Acetic acid (`CC(=O)O`) | `InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)` | `QTBSBXVTEAMEQO-UHFFFAOYSA-N` |
| Acetone (`CC(=O)C`) | `InChI=1S/C3H6O/c1-3(2)4/h1-2H3` | `CSCPPACGZOOCGX-UHFFFAOYSA-N` |
| Benzene (`c1ccccc1`) | `InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H` | `UHOVQNZJYSORNB-UHFFFAOYSA-N` |
| Ethyl acetate (`CCOC(C)=O`) | `InChI=1S/C4H8O2/c1-3-6-4(2)5/h3H2,1-2H3` | `XEKOWRVHYACXOJ-UHFFFAOYSA-N` |
| Glycine (`NCC(=O)O`) | `InChI=1S/C2H5NO2/c3-1-2(4)5/h1,3H2,(H,4,5)` | `DHMQDGOQFOQNFH-UHFFFAOYSA-N` |
| L-Alanine (`C[C@H](N)C(=O)O`) | `InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1` | `QNAYBMKLOCPYGJ-REOHCLBHSA-N` |
| Aspirin (`CC(=O)Oc1ccccc1C(=O)O`) | `InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)` | `BSYNRYMUTXBXSQ-UHFFFAOYSA-N` |
| (S)-Ibuprofen (`CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1`) | `InChI=1S/C13H18O2/c1-9(2)8-11-4-6-12(7-5-11)10(3)13(14)15/h4-7,9-10H,8H2,1-3H3,(H,14,15)/t10-/m0/s1` | `HEFNNWSXXWATRW-JTQLQIEISA-N` |

- If full IUPAC InChI/InChIKey canonicalization cannot be verified across the full reference set (or for unsupported stereochemical/tautomeric/inorganic layers), `T32.1` MUST instead expose a neutral structural identifier (`write_structural_id(&Molecule) -> String`, `write_structural_hash(&Molecule) -> String`) with **no `InChI=1S/` prefix and no `14-10-1` InChIKey format**, and explicitly note the scope in the `HANDOFF_R1.md`.

#### Quantitative Done Gate (`T32.1`)
- OpenSMILES parse + `write_canonical_smiles` idempotency across `>= 50` diverse molecules.
- `perceive_cip` matches reference `(R)/(S)` and `(E)/(Z)` assignments.
- `find_kekule_variable_bonds` and `perceive_huckel_graph_aromaticity` verified against benzene, naphthalene, azulene, anthracene, pyridine, pyrrole, furan, thiophene, and phenanthrene (identical output regardless of Kekulé bond placement).
- CTfile V2000/V3000 `MOL`/`SDF` round-trip preserves counts, charges, isotopes, stereo, and SDF properties.
- `.cdxml` adversarial XML tests verify XXE/DTD rejection, `8 MiB` size cap, depth `64` cap, `100_000` element cap, valid parsing of synthetic XML, and binary magic header refusal.
- Honest InChI/InChIKey check against the 11-molecule IUPAC reference table above.
- Compiles cleanly on native and `wasm32-unknown-unknown`.

---

### 3.2 `T32.2`: `crates/nmr-core/src/chem_render/`
**Review Bus Slice:** `t32_2_chem_render`
**Owned Files:** `crates/nmr-core/src/chem_render/{mod,styles,svg_pdf,templates}.rs`, `crates/nmr-core/tests/chem_render_tests.rs`.

Required public exports matching callers:
- `styles`: `RgbaColor`, `JournalStyle` (`Acs1996`, `Rsc`, `Joc`, `Nature`, `Minimal`), `DocumentStyle`.
- `svg_pdf`: `RenderScene`, `SceneAtom`, `SceneBond`, `BondOrder` (`Single`, `Double`, `Triple`, `Aromatic`, `WedgeUp`, `HashDown`, `HollowWedge`, `Wavy`), `BondStereo`, `SceneSpectrum1D`, `SpectrumSignal1D`, `VectorPrimitive`, `PathCmd`, `CompiledScene`, `compile_scene_primitives`, `flatten_path_commands`, `render_scene_svg`, `render_scene_pdf`, `render_scene_png`, `encode_rgba_png(width: usize, height: usize, rgba: &[u8]) -> Vec<u8>`, `expand_multiplet_lines_hz(...)`.
- `templates`: curated built-in 2D ring, heterocycle, chair, amino-acid, and functional-group templates.

#### Quantitative Done Gate (`T32.2`)
- SVG 1.1 well-formedness (balanced tags, XML escaping, zero external URLs/fonts), direction-aware H labels (`HO` left vs `OH` right), valid `%PDF-1.4` header/`xref`/`%%EOF`, PNG signature/CRC/DEFLATE check, exact binomial `expand_multiplet_lines_hz`, and template validity tests pass on native and `wasm32`.

---

### 3.3 `T32.3`: `crates/nmr-core/src/chem_analyt/`
**Review Bus Slice:** `t32_3_chem_analyt`
**Owned Files:** `crates/nmr-core/src/chem_analyt/{mod,nmr_predict,iupac_naming,jcamp_spec1d,mass_props,stoichiometry}.rs`, `crates/nmr-core/tests/chem_analyt_tests.rs`.

Required public exports matching frozen `nmr_gnn.rs`, `octet_assign.rs`, and callers:
- `mod`: `AnalytMol { pub atoms: Vec<AnalytAtom>, pub bonds: Vec<AnalytBond>, pub name: Option<String> }`, `AnalytAtom { pub element: String, pub isotope: Option<u16>, pub formal_charge: i8, pub implicit_h: Option<u8>, pub x: f64, pub y: f64, pub stereo_tag: AtomStereoTag, pub smiles_neighbor_order: Vec<usize> }`, `AnalytBond { pub a: usize, pub b: usize, pub order: u8, pub aromatic: bool, pub stereo: BondStereoTag }`, `AtomStereoTag::{None, R, S}`, `BondStereoTag::{None, Up, Down, Cis, Trans, Either}`, `normalize_element_symbol(&str) -> String`, `is_metal_element(&str) -> bool`.
- `nmr_predict`: `NmrNucleus::{H1, C13}`, `NmrPrediction`, `NmrSignal`, `NmrPredictOptions`, `NmrPredictorMode`, `ShiftSource`, `OnmrShiftTable`, `OnmrTables`, `NmrGnnEnsemble`, `all_hose_codes`, `fnv1a_code_hash`, `parse_predictor_mode`, `perceive_topological_env`, `predict_nmr`, `try_predict_nmr_with_options_and_scaffolds`, `try_predict_nmr_both_with_options_and_scaffolds`.
- `jcamp_spec1d`: `Spectrum1d`, `SpectrumKind`, `JcampCompression`, `Synthesize1dOptions`, `canonical_solvent_name`, `residual_solvent_peaks`, `read_jcamp(&str) -> Result<Vec<Spectrum1d>, String>`, `write_jcamp_nmr`, `synthesize_1d_nmr`, `pick_1d_multiplets`. Emits clean `##ORIGIN= FERRIC` header (zero legacy editor names), preserves `sticks = true` on `PEAK TABLE`, enforces hard DoS caps (`MAX_JCAMP_POINTS`, `MAX_BLOCKS`, `MAX_DEPTH`).
- `iupac_naming`: `mol_to_iupac_name`, `iupac_name_to_mol`.
- `mass_props`: `compute_phys_chem_props` (Hill formula, average MW, monoisotopic exact mass, isotope envelope, RDB/IHD, Wildman–Crippen LogP, Ertl TPSA, HBD/HBA, rotatable bonds, formal charge).
- `stoichiometry`: reaction stoichiometry, limiting-reagent, and theoretical-yield helpers.

#### Quantitative Done Gate (`T32.3`)
- `JCAMP-DX` AFFN/SQZ/DIF/DUP round-trip, multi-block `LINK`, `PEAK TABLE` `sticks=true`, and DoS caps.
- Exact-mass/formula/TPSA/LogP verification against reference constants (aspirin, ibuprofen, caffeine, glucose, ethanol, ethyl 2-acetoxybenzoate).
- IUPAC 2013 naming round-trip across common organic classes.
- NMR additivity & prediction parity tests on native and `wasm32`.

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
