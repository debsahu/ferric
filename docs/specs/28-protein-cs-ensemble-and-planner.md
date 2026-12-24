# Spec 28 — Protein Neural Chemical-Shift Prediction, IDP Ensemble Reweighting & Assignment Starting-Point Planner (`v0.21.0`, Phase 34)

> **Status:** Stage 0 architecture & API contract (clean-room pure Rust, `wasm32`-ready).
> **Scope:** `T34.1`–`T34.7` under `crates/nmr-core/src/{lazy_model_loader.rs, potenci.rs, struct_shifts.rs, legolas_shifts.rs, fidnet.rs, ensemble_bme.rs, starting_point_planner.rs}`, `scripts/{convert_legolas_weights.py, convert_fidnet_weights.py, build_p34_bmrb_corpus.py}`, and later Wave 2 GUI/CLI/MCP/docs wiring.
> **Protected spec:** `docs/specs/03-assignment.md` remains `0`-byte unchanged.

## 1. Clean-Room Literature Provenance & Licences

Every algorithm and converter in Phase 34 is grounded strictly in peer-reviewed publications and MIT-licensed / open public-domain resources:

1. **`POTENCI` Random-Coil Chemical Shifts (pH, Temperature, Ionic Strength, `i ± 2` Neighbors):**
   - Nielsen, J. T. & Mulder, F. A. A. "POTENCI: prediction of temperature, neighbor and pH-corrected chemical shifts for intrinsically disordered proteins", *J. Biomol. NMR* **2018**, 70, 141–165.
   - Tamiola, K., Acar, B. & Mulder, F. A. A. (`ncIDP`), *J. Am. Chem. Soc.* **2010**, 132, 18000–18003.
   - Kjaergaard, M., Brander, S. & Poulsen, F. M., *J. Biomol. NMR* **2011**, 49, 139–149.
   - Platzer, G., Okon, M. & McIntosh, L. P., *J. Biomol. NMR* **2014**, 60, 109–129.
2. **Bayesian / Maximum-Entropy (`BME`) Multi-Conformer Ensemble Reweighting:**
   - Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K. "Integrating Molecular Simulation and Experimental Data: A Bayesian/Maximum Entropy Reweighting Approach", *Methods Mol. Biol.* **2020**, 2112, 219–240.
   - Hummer, G. & Köfinger, J., *J. Chem. Phys.* **2015**, 143, 243150.
   - Kish, L. *Survey Sampling*, Wiley **1965** (effective sample size `N_eff = 1 / sum(w_i^2)`, `phi_eff = N_eff / N`).
3. **`LEGOLAS` Neural Protein Chemical-Shift Architecture (MIT License):**
   - Darrows, M. Y. et al., *J. Chem. Theory Comput.* **2025**, 21(8), 4266–4275; <https://github.com/roitberg-group/legolas> (MIT License).
4. **`FID-Net` Time-Domain Deep Learning Architecture (MIT License):**
   - Karunanithy, G. & Hansen, D. F., *J. Biomol. NMR* **2021**, 75, 179–191; <https://github.com/gogulan-k/FID-Net> (MIT License).
5. **Open Corpora:**
   - `BMRB` (Public Domain, `free access; citation requested`), `wwPDB` (`CC0 1.0`), `AlphaFold DB` (`CC-BY-4.0`), filtered strictly through `HomologFirewall` (`<= 25%` seq-id, `TM < 0.50`).

## 2. Module Layout & Wave 1 Disjoint Ownership

| File | Task | Responsibility |
|---|---|---|
| `crates/nmr-core/src/lazy_model_loader.rs` | `T34.2` / `T34.7` | Shared lazy on-demand SHA-256-verified weight bundle cache (`OnceLock` + bounded disk cache on desktop, on-demand loader hook on `wasm32`, zero startup RAM/WASM bloat). |
| `crates/nmr-core/src/legolas_shifts.rs` | `T34.2` | Lazy loader binding & fail-closed `weights_trained` status metadata (never emits predictions from random weights unless explicitly allowed in test mode). |
| `crates/nmr-core/src/fidnet.rs` | `T34.7` | Shared lazy loader binding & hardened `weights_trained` fail-closed gate (Phase 22 Follow-Up #3). |
| `scripts/convert_legolas_weights.py` | `T34.2` | Deterministic converter from upstream MIT `LEGOLAS` checkpoints -> SHA-256-verified `LEGOLAS-V1` binary bundle (`--dry-run` / `--self-test` supported offline). |
| `scripts/convert_fidnet_weights.py` | `T34.7` | Deterministic converter from upstream MIT `FID-Net` checkpoints -> SHA-256-verified `FIDNET-V1` binary bundle (`--dry-run` / `--self-test` supported offline). |
| `scripts/build_p34_bmrb_corpus.py` | `T34.1` | License-audited BMRB + wwPDB manifest builder with `HomologFirewall` (`<= 25%` seq-id) cluster splitting & frozen cold-holdout manifest generation (`--self-test` offline). |
| `crates/nmr-core/src/potenci.rs` | `T34.3` | `POTENCI`-grade `i ± 2` neighbor, pH, temperature, and ionic-strength random-coil shift predictor (`H^N`, `15N`, `13CA`, `13CB`, `13C'`, `1HA`). |
| `crates/nmr-core/src/struct_shifts.rs` | `T34.3` | Smooth `pLDDT`-blended hybrid 3D/coil predictor (`w_3d = smoothstep(pLDDT)`) plus strictly opt-in, provenance-tagged BMRB homology shift transfer (never mixed into ab initio benchmarks). |
| `crates/nmr-core/src/ensemble_bme.rs` | `T34.4` | Multi-conformer ensemble forward calculators (`<CS>`, `<PRE>`, `<RDC>`, `<3J>`, `<Rh>`), MaxEnt / `BME` optimizer (`KL(w||w0) + (1/2θ) χ²`), automated `θ` L-curve, Kish `phi_eff`, and held-out restraint CV. |
| `crates/nmr-core/src/starting_point_planner.rs` | `T34.5` | Day-1 unknown-protein planner: FASTA (+ optional `.cif`/`.pdb`, pH, T, ionic strength, MHz, labeling) -> virtual reference spectra (`15N-HSQC`, `13C-CON`, `13C-Methyl HMQC`) with `±1σ` ellipses, crowding/Proline/motif diagnostics, optimal experiment suite recommendation, top 5–15 anchor-seed residues, and `.ferric` project JSON bundle. |

## 3. Core Contracts & Fail-Closed Guarantees

1. **Lazy On-Demand Weight Loading (`lazy_model_loader.rs`):**
   - Zero model weights embedded in default binary or `wasm32` bundle.
   - SHA-256 verification mandatory before parsing/exposing any bundle bytes; path traversal / symlink / oversize caps enforced (`MAX_LAZY_MODEL_BYTES = 128 MiB`).
   - `weights_trained` gate (`fidnet.rs` and `legolas_shifts.rs`): production inference refuses untrained/random weights with an explicit structured error unless `allow_untrained` is explicitly enabled in synthetic test harnesses.
2. **Ab Initio vs Homology Separation (`struct_shifts.rs`):**
   - `ShiftSourceKind` explicitly tags every prediction (`Physics3D`, `PotenciCoil`, `HybridPlddt`, `LegolasNeural`, `HomologyTransferOptIn`).
   - Homology shift transfer is strictly opt-in (`enable_homology_transfer: false` by default) and requires explicit donor provenance metadata.
3. **`BME` / MaxEnt Conservation & Regularization (`ensemble_bme.rs`):**
   - Weights always satisfy `w_i >= 0`, `sum(w_i) == 1.0` (within `1e-12`).
   - Returns exact `chi2_prior`, `chi2_reweighted`, `kl_divergence`, `phi_eff` (`∈ (0, 1]`), and `theta_curve` for L-curve inspection.
   - Cross-validation holds out each restraint subset strictly outside the optimization loop.
4. **Day-1 Planner (`starting_point_planner.rs`):**
   - Works from FASTA alone (coil baseline) or FASTA + `.pdb`/`.cif` (`pLDDT`-blended hybrid).
   - Recommends tailored experiment suites (`HN`/`HNCACB` globular vs `13C-CON`/`CANCO` high-Proline IDP vs `ILVMAT` Methyl-TROSY for large `MW >= 35 kDa`) with clear rationales and crowding indices.
   - Exports a valid `FerricProject` starting-point JSON/manifest payload with zero host paths.

## 4. Quantitative Acceptance Gates (Wave 1 & Wave 2)

1. **`lazy_model_loader`:** Exact SHA-256 verification, tamper rejection, symlink/path-traversal rejection, oversize rejection, zero startup allocation, and `OnceLock` single-load caching; `fidnet` & `legolas` fail closed on untrained bundles.
2. **`potenci` & hybrid `struct_shifts`:** Exact physical directions (acidic/basic pH titration of `His`/`Asp`/`Glu`, negative `dδ(H^N)/dT` coefficients, `i-1`/`i+1` Proline shifts, ionic-strength Debye–Hückel screening), smooth monotonic `pLDDT` blending (`pLDDT=0 -> pure coil`, `pLDDT=100 -> pure 3D`), and opt-in-only homology transfer with provenance tags.
3. **`ensemble_bme`:** Exact synthetic recovery of a bimodal 2-state mixture (`KL` minimal, `chi2_reweighted << chi2_prior`, held-out restraint CV error reduced `>= 50%`), `theta -> ∞` recovers prior `w0` (`phi_eff = 1.0`), `sum(w) == 1.0 ± 1e-12`, strictly non-negative weights, and clean error returns on `NaN`/empty/mismatched inputs.
4. **`starting_point_planner`:** Accurate detection of globular vs high-Proline IDP vs high-MW Methyl-TROSY regimes, virtual peak ellipses matching exact `(pH, T, I, MHz)` inputs, deterministic top 5–15 anchor-seed selection avoiding crowded/Gly/Pro ambiguities, and valid `.ferric` starting-point export.
5. **Portability & Hygiene:** `wasm32-unknown-unknown` clean across all 4 new modules, `cargo clippy --workspace --all-targets -- -D warnings`, `0`-byte diff on `docs/specs/03-assignment.md`, zero `unwrap()`/`expect()` on untrusted input paths.
