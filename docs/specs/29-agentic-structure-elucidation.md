# Spec 29 — 3D Conformer-Aware Small-Molecule Shift Prediction, Agentic Inverse Structure Elucidation & `NMRexp` Multi-Nucleus Foundations (`v0.22.0`, Phase 35)

> **Status:** Stage 0 architecture & API contract (clean-room pure Rust, `wasm32`-ready).
> **Scope:** `T35.1` (`conformer_shifts.rs`), `T35.2` (`elucidation.rs`, `evidence_graph.rs`), `T35.5` (`heteronuclei_nmrexp.rs`, `scripts/curate_nmrexp_corpus.py`), plus later Wave 2 GUI/CLI/MCP/docs wiring (`T35.3`, `T35.4`).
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
