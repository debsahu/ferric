# Spec 29 — 3D Conformer-Aware Small-Molecule Shift Prediction, Agentic Inverse Structure Elucidation & `NMRexp` Multi-Nucleus Foundations (`v0.22.0`, Phase 35)

> **Status:** Wave 1 core merged on `main` (`5d6a09a`, R2 verified); Wave 2 CLI, MCP, GUI, and documentation contracts active (`T35.3`, `T35.4`, Manual Chapter 14).
> **Scope:** `T35.1` (`conformer_shifts.rs`), `T35.2` (`elucidation.rs`, `evidence_graph.rs`), `T35.5` (`heteronuclei_nmrexp.rs`, `scripts/curate_nmrexp_corpus.py`), plus Wave 2 GUI (`chem_canvas.rs`), CLI (`ferric elucidate`, `ferric heteronuclei`), MCP (3 read-only tools), and docs (`docs/manual/14-structure-elucidation-and-heteronuclei.md`).
> **Protected spec:** `docs/specs/03-assignment.md` remains `0`-byte unchanged.

## 1. Clean-Room Literature Provenance & Licences

Every algorithm and dataset utility in Phase 35 is grounded strictly in peer-reviewed publications and open/permissive datasets:

1. **3D Conformer-Aware Chemical Shifts & Stereoisomer Probabilities (`T35.1`):**
   - Haigh, C. W. & Mallion, R. B., *Mol. Phys.* **1972**, 24, 955–970 (aromatic ring currents).
   - McConnell, H. M., *J. Chem. Phys.* **1957**, 27, 226–229 (carbonyl / alkyne magnetic anisotropy).
   - Karplus, M., *J. Chem. Phys.* **1959**, 30, 11–15; Haasnoot, C. A. G., de Leeuw, F. A. A. M. & Altona, C., *Tetrahedron* **1980**, 36, 2783–2792 (`3J(H,H)` dihedral couplings).
   - Grant, D. M. & Cheney, B. V., *J. Am. Chem. Soc.* **1967**, 89, 5315–5318 (steric γ-gauche `13C` shielding).
   - Smith, S. G. & Goodman, J. M., *J. Am. Chem. Soc.* **2010**, 132, 12946–12959 (`DP4` stereoisomer probabilities); Grimblat, N., Zanardi, M. M. & Sarotti, A. M., *J. Org. Chem.* **2015**, 80, 12526–12534 (`DP4+`).
2. **Closed-Loop CASE Inverse Elucidation & Optimal Experiment Design (`T35.2`):**
   - Elyashberg, M. E., Williams, A. J. & Blinov, K. A., *Contemporary Computer-Assisted Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**.
   - Kuhn, H. W., *Nav. Res. Logist. Q.* **1955**, 2, 83–97; Munkres, J., *J. Soc. Ind. Appl. Math.* **1957**, 5, 32–38 (exact optimal assignment).
   - Shannon, C. E., *Bell Syst. Tech. J.* **1948**, 27, 379–423 (expected mutual information for 2D experiment selection).
3. **`NMRexp` Open Multi-Nucleus Corpus & Optimal-Transport Matching (`T35.5`):**
   - Wang, X. & Zhu, H., *Scientific Data* **2025**, Zenodo `10.5281/zenodo.17296666` (`CC-BY-4.0`; 3.37M experimental NMR records across `1H`, `13C`, `19F`, `31P`, `11B`, `29Si`).
   - Strict `InChIKey-14` deduplication firewall against sealed Holdout C and external test sets before training.

## 2. Module Layout & Wave 1 Disjoint Ownership

| File | Task | Responsibility |
|---|---|---|
| `crates/nmr-core/src/chem_analyt/conformer_shifts.rs` | `T35.1` | 3D conformer ensemble Boltzmann averaging, Haigh–Mallion ring currents, McConnell anisotropy, Karplus/Altona `3J(H,H)`, γ-gauche `13C` steric terms, NOE `r^-6` contacts, `DP4`/`DP4+` stereoisomer probabilities, and fail-closed `ConformerShiftPlugin` trait via `LazyModelRegistry`. |
| `crates/nmr-core/src/chem_analyt/elucidation.rs` | `T35.2` | Closed-loop `hypothesize -> simulate -> score -> suggest-2D-experiment` CASE engine: formula/RDBE/valence validation (neutral `C<=4, N<=3, O<=2`), 1D+2D forward simulation, Hungarian peak matching & residual scoring, ranked posterior candidates, and Shannon mutual-information 2D experiment suggester (`HSQC`, `HMBC`, `COSY`, `NOESY`/`ROESY`). |
| `crates/nmr-core/src/evidence_graph.rs` | `T35.2` | Additive, backward-compatible `attach_elucidation_summary` and `B11`/`Si29` support in `EvidenceNucleus`. |
| `crates/nmr-core/src/chem_analyt/heteronuclei_nmrexp.rs` | `T35.5` | Clean-room `19F`, `31P`, `11B`, `29Si` shift & *J*-coupling predictors (`±σ`), lazy SHA-256-verified `NMREXP-V1` neural head loader (`LazyModelRegistry`, fail-closed `weights_trained` gate, zero bundled weights), and Hungarian optimal-transport unassigned-peak matcher (`shift + H-count + multiplicity`). |
| `scripts/curate_nmrexp_corpus.py` | `T35.5` | Pure-stdlib `CC-BY-4.0` `NMRexp` manifest builder with fail-closed `InChIKey-14` leakage firewall against sealed Holdout C and offline `--self-test`. |

## 3. Core Contracts & Fail-Closed Guarantees

1. **Zero Bundled Weights / Lazy Loading:** Optional 3D conformer plugins (`ConformerShiftPlugin`) and `NMREXP-V1` heteronucleus GNN heads load strictly via `LazyModelRegistry` (SHA-256 verified, `MAX_LAZY_MODEL_BYTES = 128 MiB`, fail-closed `weights_trained` gate, zero startup/WASM bloat).
2. **Valence & Physical Conservation:**
   - Boltzmann weights satisfy `w_i >= 0`, `sum(w_i) == 1.0 ± 1e-12` across arbitrary energy scales via log-sum-exp stabilization.
   - Standard neutral-valence sanity check rejects hypervalent neutral `C > 4`, `N > 3`, `O > 2` in elucidation candidate validation.
   - `DP4`/`DP4+` posteriors sum to `1.0 ± 1e-12` and reject `NaN`/non-finite inputs cleanly.
3. **Auditable Provenance:** Every elucidation candidate ranking and suggested 2D experiment carries quantitative residuals, matched/missing/spurious counts, and Shannon information gain in bits, attachable idempotently to `EvidenceGraph`.
4. **Leakage Firewall (`NMRexp`):** `scripts/curate_nmrexp_corpus.py` rejects any non-`CC-BY-4.0` source or any molecule whose `InChIKey-14` overlaps a sealed holdout set.

## 4. Quantitative Acceptance Gates (Wave 1)

1. **`conformer_shifts` (`T35.1`):** Exact Boltzmann weighting at `298.15 K` (`ΔG = 1.364 kcal/mol -> 10:1` ratio), monotonic ring-current & `r^-6` distance scaling, Karplus `0° / 90° / 180°` ordering, γ-gauche upfield shielding, `DP4` stereoisomer separation (`>= 0.90` posterior on synthetic axial/equatorial diastereomer pair), and fail-closed plugin errors.
2. **`elucidation` (`T35.2`):** Valence rejection of `CC(C)(C)(C)C`, `CN(C)(C)C`, and `C(O)(O)(O)(O)` neutral errors; exact Hungarian assignment recovery; Top-1 ranking across constitutional isomer & stereoisomer decoy panels; positive Shannon mutual-information gain recommending the discriminating 2D experiment (`HMBC` vs `NOESY`/`COSY`) on degenerate top candidates; idempotent `EvidenceGraph` attachment.
3. **`heteronuclei_nmrexp` (`T35.5`):** Plausible chemical-shift ranges & *J*-couplings across `19F`, `31P`, `11B`, `29Si`; fail-closed untrained/tampered `NMREXP-V1` rejection; exact deterministic Hungarian unassigned-peak matching respecting shift, H-count, and multiplicity constraints; `curate_nmrexp_corpus.py --self-test` blocking Holdout C `InChIKey-14` overlap and non-`CC-BY-4.0` entries.
4. **Portability & Hygiene:** `wasm32-unknown-unknown` clean, `cargo clippy -p nmr-core --tests -- -D warnings`, `0`-byte diff on `docs/specs/03-assignment.md`, zero `unwrap()`/`expect()` on untrusted input paths.

## 5. Wave 1 R1/R2 Hardening Notes (Merged on `main` @ `5d6a09a`)

1. **Bit-Exact JSON Provenance (`a03862d`):** Enabled `serde_json` `float_roundtrip` in workspace `Cargo.toml` so `f64` shifts, posteriors, and residuals serialize and deserialize bit-exactly for reproducible SHA-256 digests.
2. **Smooth $C^1$ Grant–Cheney Taper & Self-Bonded Aromatic H Exclusion (`d1b968a`):**
   - `grant_cheney_hh_steric_delta_ppm` applies a smooth $C^1$ Hermite switching taper across `2.80–3.20 Å` (`GRANT_CHENEY_SWITCH_START_ANGSTROM` to `GRANT_CHENEY_CUTOFF_ANGSTROM`) with zero endpoint derivative.
   - `total_ring_current_ppm_with_bonds` excludes hydrogens directly covalently bonded to a ring atom in `ring.atom_indices` from self-ring-current shifts while preserving external and inter-ring Haigh–Mallion terms.
3. **Pentavalent Nitro Normalization & Rejected-Candidate Visibility (`75f5ebf`):**
   - `validate_candidate_smiles` normalizes neutral pentavalent nitro representations (`CN(=O)=O`, `TNT`) internally to zwitterionic `R-[N+](=O)[O-]` (`R ∈ {C, N, O, S}`) prior to valence, RDBE, formula, and shift evaluation.
   - `ElucidationSessionResult` retains all rejected candidates in `rejected_candidates` (`smiles`, `error_code`, `reason`) and surfaces rejection counts in `summary_note`.
   - `suggest_next_2d_experiments` clamps floating-point dust (`< 1e-12`) and `-0.0` strictly to `0.0` bits.
4. **Honest `literature-estimate ±σ`, `29Si` Buckets & Curator Guards (`7b9b15e`, `5d6a09a`):**
   - Added `29Si` silyl-alkyne (`R3Si-alkyne`, `-18.0 ppm`), disilane (`Si-Si`, `-20.0 ppm`), and 4/5/6-membered silacycle (`silacycle`, `-14.0 ppm`) environment buckets.
   - Widened uncalibrated pre-training `literature-estimate ±σ` uncertainties across `19F`, `31P`, `11B`, and `29Si` without claiming trained GNN calibration.
   - `scripts/curate_nmrexp_corpus.py` supports `UTF-8`/`GB18030` decoding with `\xa8C` (and `\u2013`) en-dash normalization, requires an `inchikey14` or `inchikey` column on CSV inputs (raw Zenodo `NMRexp` CSVs supply `SMILES`/`smiles_actual` only and require external key derivation), and requires either `python3 scripts/curate_nmrexp_corpus.py --holdout-inchikeys` or `python3 scripts/curate_nmrexp_corpus.py --no-holdout` (with optional `python3 scripts/curate_nmrexp_corpus.py --source-license`).

## 6. Verified R2 `NMRexp` `*_50_checked.csv` Heteronucleus Baseline

Honest uncalibrated pre-training `literature-estimate ±σ` evaluation against experimental `NMRexp` checked subsets (`CC-BY-4.0`, Wang & Zhu 2025; from p35_core_elucidation/VERDICT_R2.md):

| Nucleus | n | MAE (ppm) | RMSE (ppm) | Bias (ppm) | Median Err (ppm) | <= 1σ (R1 -> R2) | <= 3σ (R1 -> R2) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 19F | 58 | 14.54 | 34.36 | -3.74 | +0.27 | 48% -> 81% | 91% -> 98% |
| 31P | 49 | 16.41 | 32.81 | -3.30 | +6.83 | 45% -> 84% | 88% -> 100% |
| 11B | 51 | 5.95 | 13.85 | +2.92 | +0.19 | 71% -> 90% | 92% -> 96% |
| 29Si | 61 | 11.55 | 18.77 | +5.75 | +1.74 | 34% -> 77% | 61% -> 98% |

- **`29Si` accuracy improved genuinely** (MAE `16.26 -> 11.55 ppm`, bias `+14.51 -> +5.75 ppm`) via the new silyl-alkyne, disilane, and silacycle buckets.
- **`19F`, `31P`, and `11B` MAE/RMSE remain unchanged** pending `NMRexp` GNN training; R2 `<= 1σ` and `<= 3σ` increases reflect honest widened `literature-estimate ±σ` bands. Heavy tails persist (e.g., `19F` `-229.4 ppm`, `31P` `-143.6 ppm`).

## 7. Wave 2 CLI, MCP, GUI & Documentation Contract

1. **CLI Subcommands (`nmr-cli`):**
   - `ferric elucidate`: `--demo` (explicitly synthetic), `--input` (JSON matching `ObservedSpectra` + optional `validation_spec`/`sim_config`/`score_config`/`suggestion_config`/`through_space_by_smiles`), `--formula`, `--solvent`, `--mhz`, `--expand-isomers`, `--max-expanded`, `--max-steps`, `--no-ring-shifts`, `--no-linker-reversals`, `--no-fg-swaps`, `--json`, `-o`, `--out`, `-h`, `--help`.
   - `ferric heteronuclei`: `--smiles`, `--nucleus` (`19F`, `31P`, `11B`, `29Si`, `all`), `--nmrexp-weights`, `--nmrexp-sha256`, `--json`, `-o`, `--out`, `-h`, `--help`.
2. **Read-Only Sandboxed MCP Tools (`nmr-core::mcp` — total tools: 34, read-only: 28):**
   - `elucidate_structure_loop`: closed-loop CASE validation, forward simulation, scoring, rejected-candidate surfacing, optional `expand_isomers`/`max_expanded`/`max_steps`/`allow_*`, `critique` (`ResidualCritique` + advisory excluded carbonyl-preserving Murcko scaffold), and Shannon MI 2D recommendations. All valid supplied seeds are kept (setting `expansion.truncated = true` when `max_expanded` is reached), `formula` / exact-mass / neutrality constraints apply during expansion, and unknown observed peak fields are rejected.
   - `predict_heteronucleus_shifts`: `19F`/`31P`/`11B`/`29Si` shifts, uncalibrated `literature-estimate ±σ`, and *J*-couplings with optional fail-closed SHA-256-verified `NMREXP-V1` weights.
   - `conformer_dp4_score`: Boltzmann-averaged 3D conformer shifts and `DP4`/`DP4+` stereoisomer posterior probabilities.
3. **2D Sketcher GUI (`crates/nmr-gui/src/chem_canvas.rs`):**
   - Exotic-nucleus `"More"` → `"Exotic Nuclei"` rail drawer placing `F`, `P`, `B`, and `Si` atoms (preserving the `<= 12` primary control budget).
   - One-click functional-group expansions: `-CF3`, `-B(OH)2`, `-SiMe3`, and `-PO(OEt)2`.
   - Live heteronuclear readout strip showing predicted `19F`, `31P`, `11B`, and `29Si` shifts, uncalibrated `literature-estimate ±σ`, and *J*-couplings.
4. **Documentation:** Manual Chapter 14 (`docs/manual/14-structure-elucidation-and-heteronuclei.md`), `docs/manual/index.md` chapter row (keeping pinned `v0.21.0` strings untouched), `docs/manual/06-mcp-and-cli-reference.md` Phase 35 section, and `scripts/build_docs_manual.py` chapter registration.
