# Spec 27 — Reaction Monitoring, Kinetic Modeling & Cross-Acquisition Drift Detection (`v0.20.4`, Phase 33)

> **Status:** Stage 0 architecture & API contract (clean-room pure Rust, `wasm32`-ready).
> **Scope:** `T33.1`–`T33.6` under `crates/nmr-core/src/reaction_monitor/`, `crates/nmr-gui/src/reaction_panel.rs`, `crates/nmr-cli/src/reaction_cmd.rs`, `crates/nmr-core/src/{evidence_graph.rs,mcp.rs}`, and `docs/manual/`.

## 1. Clean-Room Literature Provenance

Every algorithm in `reaction_monitor` is derived strictly from peer-reviewed publications and open vendor/interchange format specifications:

1. **Sequential 1D / Pseudo-2D Ingest & Referencing:**
   - Open Bruker TopSpin `acqus`/`procs`/`vdlist` text parameter specification (UNIX epoch `DATE` / `DATE_START`, receiver gain `RG`, scaling factor `NC_proc`, sample temperature `TE`, variable-delay list `vdlist`).
   - Open Varian/Agilent `procpar` text parameter format (`pad` pre-acquisition delay array, `gain`, `temp`).
   - McDonald, R. S. & Wilks, P. A. Jr. "JCAMP-DX: A Standard Form for Exchange of Infrared Spectra in Computer Readable Form", *Appl. Spectrosc.* **1988**, 42, 151–162 (multi-block stacked `.jdx` v5.0).
2. **Nonparametric Cross-Acquisition Drift Detection:**
   - Mann, H. B. "Nonparametric tests against trend", *Econometrica* **1945**, 13, 245–259.
   - Kendall, M. G. "A new measure of rank correlation", *Biometrika* **1938**, 30, 81–93.
   - Sen, P. K. "Estimates of the regression coefficient based on Kendall's tau", *J. Am. Stat. Assoc.* **1968**, 63, 1379–1389 (Theil–Sen robust slope estimator).
   - Benjamini, Y. & Hochberg, Y. "Controlling the false discovery rate: a practical and powerful approach to multiple testing", *J. R. Stat. Soc. B* **1995**, 57, 289–300.
3. **Curve Resolution (`MCR-ALS`) & Rank Estimation:**
   - Malinowski, E. R. "Theory of error in factor analysis", *Anal. Chem.* **1977**, 49, 606–612 (Factor Indicator Function `IND`).
   - Tauler, R. "Multivariate curve resolution applied to second order data", *Chemom. Intell. Lab. Syst.* **1995**, 30, 133–146 (`MCR-ALS` with non-negativity, unimodality, and closure constraints).
   - Lawson, C. L. & Hanson, R. J. *Solving Least Squares Problems*, Prentice-Hall **1974** (reuses `nmr_core::dosy::solve_nnls_lawson_hanson`).
4. **Kinetic Modeling, `VTNA` & Activation Thermodynamics:**
   - Burnham, K. P. & Anderson, D. R. *Model Selection and Multimodel Inference*, 2nd ed., Springer **2002** (`AICc` / `BIC` model weights).
   - Burés, J. "A simple graphical method to determine the order in catalyst", *Angew. Chem. Int. Ed.* **2016**, 55, 2028–2031; "Variable time normalization analysis: general graphical elucidation of reaction orders", *Angew. Chem. Int. Ed.* **2016**, 55, 16084–16087 (`VTNA`).
   - Eyring, H. "The activated complex in chemical reactions", *J. Chem. Phys.* **1935**, 3, 107–115.
   - Arrhenius, S. "Über die Reaktionsgeschwindigkeit bei der Inversion von Rohrzucker durch Säuren", *Z. Phys. Chem.* **1889**, 4, 226–248.
   - Ulrich, E. L. et al. "NMR-STAR v3.2", *J. Biomol. NMR* **2019**, 73, 5–9 (auditable `EvidenceGraph` observation links).

No proprietary software, binaries, macro libraries, or GPL/AGPL code are consulted.

## 2. Module Layout & Disjoint Ownership

| File | Task | Responsibility |
|---|---|---|
| `crates/nmr-core/src/reaction_monitor/mod.rs` | Stage 0 | Shared public types, enums, serde schemas, re-exports. |
| `crates/nmr-core/src/reaction_monitor/ingest.rs` | `T33.1` | Sequential 1D / pseudo-2D ingest, `vdlist` / `acqus` / `procpar` parsing, stacked `.jdx`/`.csv`/`.tsv`, `RG`/`NC_proc` normalization, sub-bin internal-reference alignment. |
| `crates/nmr-core/src/reaction_monitor/synth.rs` | `T33.1` | Deterministic synthetic 5-component reacting mixture (`A + B -> I -> P` + internal standard), stationary control, `VTNA` catalyst-loading pair, and multi-temperature Arrhenius/Eyring series. |
| `crates/nmr-core/src/reaction_monitor/drift.rs` | `T33.2` | Consensus peak discovery across timepoints, Benjamini–Hochberg FDR-controlled Mann–Kendall tests, Theil–Sen slope-to-noise, unimodal intermediate turn detector, chemical-shift drift tracker, `EvidenceGraph` observation emitter. |
| `crates/nmr-core/src/reaction_monitor/kinetics.rs` | `T33.3` | `qNMR`-normalized ROI integration, shared-shape pseudo-Voigt deconvolution, analytical & RK4 ODE kinetic models (`NoReaction` null model, `0th`, `1st`, `reversible 1st`, `consecutive A->B->C`, `2nd homodimer`, `2nd hetero`, `2nd consecutive A+B->I->P`), `AICc`/`BIC` selection, Jacobian 95% CIs, mass balance, Burés `VTNA`, Eyring & Arrhenius fits. |
| `crates/nmr-core/src/reaction_monitor/mcr.rs` | `T33.3` | Pure-Rust SVD rank estimation (Malinowski `IND`, cumulative variance, singular-value ratio) and clean-room `MCR-ALS` with NNLS, unimodality, and closure constraints. |

Wave 2 adds `crates/nmr-gui/src/reaction_panel.rs` (`T33.4`), `crates/nmr-cli/src/reaction_cmd.rs` + MCP `reaction_*` + multi-modality slot wiring (`T33.5`), and end-to-end benchmarks & manual chapter (`T33.6`).

## 3. Core Data Contracts

- **`ReactionSeries`**: ordered `Vec<TimePointSpectrum>` on a shared descending-ppm grid (`Spectrum1D`), recording `time_s`, `time_source: TimeAxisSource`, `temperature_k`, `receiver_gain`, `nc_proc`, `applied_shift_ppm`, `normalization_scale`, and `processing_warnings`.
- **`IngestConfig`**: optional internal-reference target ppm & search window, `IngestNormalization` (`None`, `ReceiverGain`, `InternalRefArea`, `ReceiverGainAndRefArea`), optional `max_ref_drift_ppm`, and reference-area integral bounds.
- **`DriftReport`**: `is_reacting: bool`, `fdr_alpha`, `total_peaks_tested`, `observations: Vec<PeakDriftObservation>` (including `turn_q_value: Option<f64>`, classified into `Stationary`, `Growing`, `Decaying`, `RiseThenDecay`, `DecayThenRise`, `ShiftDrift`), `shift_drift_summary: ShiftDriftSummary`, and `warnings`.
- **`TrajectoryTable`**: `times_s`, `species: Vec<SpeciesTrajectory>` (`name`, `role`, `concentrations`, `std_errs`, `raw_integrals`, `proton_count`), `mass_balance_pct`, and `warnings`.
- **`McrAlsResult`**: `rank`, `singular_values`, `ind_values`, `concentration_profiles` (`n_timepoints x rank`), `spectral_profiles` (`rank x n_ppm`), `lof_pct`, `r_squared`, `iterations`, `converged`.
- **`KineticFitResult`**: `model` (`NoReaction`, `ZeroOrder`, `FirstOrder`, `ReversibleFirstOrder`, `ConsecutiveFirstOrder`, `SecondOrderHomodimer`, `SecondOrderHetero`, `SecondOrderConsecutiveAbip`), `parameters: Vec<KineticParameterEstimate>` (`name`, `value`, `std_err`, `ci95_lo`, `ci95_hi`, `unit`, `bound_hit`, `unidentifiable`), `times_s`, `observed`, `fitted`, `residuals`, `rss`, `rmse`, `r_squared`, `aicc`, `bic`, `mass_balance_max_err_pct`, `converged`, `iterations`, `warnings`. `select_best_kinetic_model` always includes `NoReaction` (deduplicated) whenever `candidates.len() >= 2` and warns when the top `AICc` model contains any unidentifiable or bound-hit parameter.
- **`VtnaResult`**: `candidates: Vec<VtnaOrderCandidate>`, `best_order`, `best_rmse`, `best_r2`, `normalized_times`, `order_uncertainty`.
- **`EyringResult` / `ArrheniusResult`**: enthalpy `dH‡` (kJ/mol), entropy `dS‡` (J/(mol·K)), `ΔG‡(298.15 K)` (kJ/mol), activation energy `Ea` (kJ/mol), `ln A`, `R²`, and 95% CIs.
- **`MultiModalitySlot`**: clean-room extensible slots for optional `MsHrms`, `IrBand`, and `LcUvPeak` evidence records linked to species hypotheses without requiring external libraries.

## 4. Quantitative Acceptance Gates (`T33.6`)

1. **5-component reacting mixture benchmark:** `< 1%` relative rate-constant bias on synthetic noise-free/low-noise kinetic fits (`k1`, `k2`) for both consecutive first-order `A -> I -> P` and bimolecular consecutive `A + B -> I -> P` (`SecondOrderConsecutiveAbip`), `100%` recall of the transient intermediate (`RiseThenDecay`), mass-balance closure error `< 1%`, exact recovery under dead-time offsets (`t_dead = 300 s`) with lack-of-fit warnings, and unified observation-set `AICc` model selection with `bound_hit`/`unidentifiable` flags.
2. **Stationary-control specificity:** `0` false-positive drift flags (`is_reacting == false`) across repeated stationary control series with realistic Gaussian noise, minor receiver-gain/referencing perturbations, worsening shim (linewidth ramp `1.0 -> 3.0 Hz`), and correlated noise (3/5/9-tap smoothing).
3. **Shift-drift isolation:** After internal-reference alignment, a pure global referencing offset produces `0` false shift-drift flags, while a real site-specific pH/complexation drift is flagged with accurate `ppm/min` slope.
4. **MCR-ALS:** Recovers true rank and species profiles (`R² >= 0.98`, `LOF <= 5%`) on the synthetic 3-species reacting mixture (`A -> I -> P`).
5. **VTNA & Eyring/Arrhenius:** Recovers integer/half-integer catalyst order accurately (including strongly unequal loadings via Fritsch–Carlson `PCHIP` interpolation and sampled-point overlays with order uncertainty) and recovers `ΔH‡` / `Ea` within `< 2%` of synthetic ground truth.
6. **Portability & Hygiene:** `wasm32-unknown-unknown` clean, `cargo clippy --workspace --all-targets -- -D warnings`, `0`-byte diff on `docs/specs/03-assignment.md`, zero `unwrap()`/`expect()` on untrusted input paths, explicit error returns for `NaN`/`Inf`/empty/non-monotonic inputs.
7. **Acquisition Midpoint Provenance:** `parse_bruker_acqus_time_and_gain` records `used_date_start` and `acquisition_duration_s` (`NS * (AQ + D1)`); `ingest_directory_series` shifts `DATE_START` epochs by `+0.5 * acquisition_duration_s` and warns on mixed `DATE_START`/`DATE` directories.
8. **MCP Directory Security Caps:** Sandboxed MCP directory ingest enforces `max depth 4`, `max 512 files`, `16 MiB/file`, `64 MiB/dir`, and rejects symlinks.
