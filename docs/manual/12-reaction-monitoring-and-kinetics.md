# Chapter 12: Reaction Monitoring, Kinetic Modeling & Drift Detection

FERRIC provides a clean-room, pure-Rust reaction-monitoring and chemical-kinetics engine (`nmr-core::reaction_monitor`, `ferric reaction`, MCP tools `reaction_detect_drift` / `reaction_fit_kinetics` / `reaction_mcr_als`, and the interactive **Reaction Monitoring** panel in `ferric-gui`). Every stage—from time-resolved 1D / pseudo-2D ingest and referencing through FDR-controlled nonparametric drift detection, `qNMR`-normalized trajectory extraction, `MCR-ALS` curve resolution, analytical/ODE kinetic fitting with `AICc`/`BIC` selection, Burés `VTNA`, and Eyring/Arrhenius activation thermodynamics—runs deterministically in `f64` on both native workstations and `wasm32-unknown-unknown`.

> [!IMPORTANT] Validation Scope (Synthetic Forward-Model Benchmarks)
> Quantitative acceptance gates in this chapter (`crates/nmr-core/tests/reaction_benchmark_tests.rs`) are evaluated against deterministic synthetic forward-model series (RK4 concentration trajectories rendered as area-normalized Lorentzian 1D spectra with Gaussian noise, receiver-gain variation, and chemical-shift jitter) defined in `docs/specs/27-reaction-monitoring-and-kinetics.md`. No proprietary software, binaries, macro libraries, or GPL/AGPL code were consulted.

---

## Clean-Room Literature Provenance

Every algorithm in `nmr_core::reaction_monitor` is implemented strictly from peer-reviewed literature and open interchange specifications:

| Domain | Reference |
| :--- | :--- |
| **Sequential 1D / Pseudo-2D Ingest** | Open Bruker TopSpin `acqus`/`procs`/`vdlist` text parameter specification (`DATE`, `DATE_START`, `RG`, `NC_proc`, `TE`, `vdlist`); open Varian/Agilent `procpar` format (`pad`, `gain`, `temp`); McDonald & Wilks, *Appl. Spectrosc.* **1988**, 42, 151–162 (multi-block stacked `JCAMP-DX` v5.0). |
| **Nonparametric Drift Detection** | Mann, *Econometrica* **1945**, 13, 245–259; Kendall, *Biometrika* **1938**, 30, 81–93; Sen, *J. Am. Stat. Assoc.* **1968**, 63, 1379–1389 (Theil–Sen slope); Benjamini & Hochberg, *J. R. Stat. Soc. B* **1995**, 57, 289–300 (`BH-FDR`). |
| **Curve Resolution & Rank Estimation** | Malinowski, *Anal. Chem.* **1977**, 49, 606–612 (Factor Indicator Function `IND`); Windig & Guilment, *Anal. Chem.* **1991**, 63, 1425–1432 (purest-variable initialization); Tauler, *Chemom. Intell. Lab. Syst.* **1995**, 30, 133–146 (`MCR-ALS`); Lawson & Hanson, *Solving Least Squares Problems* **1974** (NNLS via `nmr_core::dosy::solve_nnls_lawson_hanson`). |
| **Kinetics, `VTNA` & Thermodynamics** | Burnham & Anderson, *Model Selection and Multimodel Inference*, 2nd ed., Springer **2002** (`AICc`/`BIC` weights); Burés, *Angew. Chem. Int. Ed.* **2016**, 55, 2028–2031 & 16084–16087 (`VTNA`); Eyring, *J. Chem. Phys.* **1935**, 3, 107–115; Arrhenius, *Z. Phys. Chem.* **1889**, 4, 226–248. |
| **Auditable Evidence Linking** | Ulrich et al., *J. Biomol. NMR* **2019**, 73, 5–9 (`NMR-STAR v3.2` conventions for `EvidenceGraph` observation links). |

---

## Time-Resolved 1D / Pseudo-2D Ingest & Normalization

Time-resolved acquisitions are represented by `ReactionSeries`, an ordered vector of `TimePointSpectrum` records sharing a descending-ppm frequency grid (`Spectrum1D`). Each time point preserves its elapsed time (`time_s`), timestamp provenance (`TimeAxisSource`), optional sample temperature (`temperature_k`), receiver gain (`RG`), scaling exponent (`NC_proc`), applied referencing shift (`applied_shift_ppm`), and multiplicative normalization scale (`normalization_scale`).

### Supported Input Sources

| Source | Timestamp & Metadata Extraction | Entry Points |
| :--- | :--- | :--- |
| **Bruker pseudo-2D / sequential dirs** | Parses `vdlist` variable-delay tables (`parse_bruker_vdlist_str`), `acqus` UNIX epochs (`DATE_START` shifted to acquisition midpoint `DATE_START + 0.5 * NS * (AQ + D1)` when known, with `used_date_start` provenance and mixed-`DATE_START`/`DATE` warnings), `RG`, `TE`, `NS`, and `procs` `NC_proc` (`parse_bruker_acqus_time_and_gain`). | `ingest_bruker_pseudo2d_dir`, `ingest_directory_series` |
| **Varian/Agilent `procpar`** | Parses the `pad` pre-acquisition delay array (`parse_varian_procpar_pad`), gain, and temperature metadata. | `parse_varian_procpar_pad` |
| **Stacked CSV / TSV** | Accepts descending or ascending ppm columns with header timestamps (`0`, `60s`, `t=2.0min`, `0.5h`), automatically reversing ascending grids to descending ppm. | `ingest_stacked_csv_str` |
| **Stacked `JCAMP-DX` (`.jdx`)** | Parses multi-block `JCAMP-DX` v5.0 reaction stacks into synchronized time-series grids. | `ingest_stacked_jcamp_str` |

### Receiver-Gain Scaling & Internal-Reference Alignment

`normalize_and_align_series` applies four selectable `IngestNormalization` modes:

- **`None`**: Preserves raw intensities.
- **`ReceiverGain`** *(default)*: Scales each spectrum by $1 / (\mathrm{RG} \cdot 2^{\mathrm{NC\_proc}})$ when acquisition metadata are present.
- **`InternalRefArea`**: Normalizes each spectrum so an internal-standard integral window integrates to `ref_target_area`.
- **`ReceiverGainAndRefArea`**: Applies receiver-gain scaling followed by internal-reference area normalization.

When `ref_target_ppm` is supplied, FERRIC tracks the internal reference peak inside `±ref_search_half_width_ppm` and applies sub-bin alignment so pure global magnet/referencing drift does not trigger false site-specific chemical-shift alarms. Non-finite intensities, empty grids, mismatched axis bounds, and negative or non-finite timestamps return explicit errors rather than panicking.

---

## Cross-Acquisition Drift & Intermediate Detection

`detect_reacting_mixture_drift` tests whether a time series represents a stationary control or an evolving reacting mixture, returning a `DriftReport`:

1. **Consensus Peak Discovery & Local Baseline Subtraction**: Estimates marginal baseline noise via coarse block-median detrending (`1.4826 * MAD`) with signal-masked refinement—robust against DC offsets, linear baseline ramps, zero-filling, apodization, and smoothing kernels. Discovers peaks clearing both `(y - local_flank_baseline) >= min_snr * sigma` and `local_peak_prominence >= min_snr * sigma` across timepoints, preventing worsening-shim Lorentzian tails from triggering false `"Growing"` peaks. Integrates each adaptive window after subtracting a local linear baseline anchored by edge medians, and estimates per-window integral noise directly from matching-width signal-free windows (falling back to Bartlett autocorrelation-corrected variance when fewer than 8 empty windows exist).
2. **Mann–Kendall Monotonic Trend Test** (`mann_kendall_test`): Computes Kendall's $\tau$, raw $S$, tie-corrected variance $\mathrm{Var}(S)$, continuity-corrected normal $Z$, and two-sided asymptotic $p$-value using Abramowitz & Stegun `erfc` approximations (`< 1e-13` accuracy).
3. **Benjamini–Hochberg FDR Control** (`benjamini_hochberg_fdr`): Adjusts raw $p$-values across all tested consensus peaks to $q$-values controlled at `fdr_alpha` (default `0.05`).
4. **Theil–Sen Robust Slope** (`theil_sen_slope`): Computes the median pairwise slope in intensity units per minute, screening out tiny statistically significant fluctuations using both `min_slope_to_noise` and `min_rel_change`.
5. **Unimodal Intermediate Turn Detection** (`detect_intermediate_turn`): Splits each peak trajectory at interior candidate apex indices to classify transient intermediates as `RiseThenDecay` or `DecayThenRise`, recording `apex_index` and `apex_time_s`.
6. **Chemical-Shift Drift Tracking**: After internal-reference alignment, tracks per-peak position excursions (`max_shift_drift_ppm`) and robust drift slopes (`shift_drift_ppm_per_min`), flagging localized pH or complexation shifts as `ShiftDrift` when exceeding `min_shift_drift_ppm`.
7. **`EvidenceGraph` Emission** (`emit_drift_to_evidence_graph`): Emits each detected peak trend as an auditable `SpectralObservation` anchored to its ppm window and validated with `EvidenceGraph::validate()`.

---

## Trajectory Extraction & Shared-Shape Voigt Deconvolution

Once species windows are identified, two pure-Rust extractors build a synchronized `TrajectoryTable` with `qNMR`-normalized concentrations, propagated uncertainties, and mass-balance closure percentages relative to $t = 0$:

- **ROI Integration (`extract_roi_trajectories`)**: Performs trapezoidal integration inside each `RoiSpec` window (`[lo_ppm, hi_ppm]`, divided by `proton_count` and referenced to an optional `InternalStandard` ROI). Best for well-resolved resonances with wide integration margins.
- **Shared-Shape Pseudo-Voigt Deconvolution (`deconvolve_shared_voigt_series`)**: Fits overlapping peaks sharing known centers, linewidths (`fwhm_ppm`), and Lorentzian mixing ratios (`eta` $\in [0, 1]$) across all timepoints via non-negative least squares (`solve_nnls_lawson_hanson`), resolving heavily overlapped reactant/intermediate/product clusters and avoiding finite Lorentzian wing truncation.

> [!NOTE] Default Concentration Units (GUI vs. CLI/MCP)
> - **Desktop GUI (`ferric-gui`)**: Defaults to **`"mM"`** using a **1 mM** internal standard (`IS`) reference concentration when fitting the built-in demo or user data with an internal standard.
> - **CLI (`ferric reaction fit`) & MCP (`reaction_fit_kinetics`)**: Default to **`"a.u."`** (arbitrary units) unless an explicit reference concentration (`--ref-conc <f64>` on CLI or `ref_conc` in MCP) is supplied, in which case concentrations are reported in **`"mM"`**.

---

## Multivariate Curve Resolution (`MCR-ALS`)

For overlapping or unknown reaction mixtures without pre-assigned peak ROIs, `nmr_core::reaction_monitor::mcr` factors the spectral matrix $D \in \mathbb{R}^{n_t \times n_\nu}$ into pure concentration and spectral profiles $D \approx C S$:

1. **SVD Rank Estimation (`estimate_svd_rank`)**: Computes singular values, cumulative explained variance, and Malinowski's Factor Indicator Function:
   $$\mathrm{IND}(k) = \frac{\mathrm{RE}(k)}{(c - k)^2}$$
   where the minimum of $\mathrm{IND}(k)$ suggests the chemical rank (number of independently evolving species).
2. **Constrained Alternating Least Squares (`run_mcr_als`)**: Initializes $C$ deterministically via purest-variable successive projection (Windig & Guilment 1991), then alternates NNLS solves for $S$ and $C$ with configurable constraints:
   - `non_negative_conc` / `non_negative_spec`: Enforces physically meaningful non-negative spectra and concentrations.
   - `unimodal_conc`: Enforces single-apex reaction profiles appropriate for reactants, intermediates, and products.
   - `closure_total`: Optional mass-balance closure target across resolved species at each timepoint.
   Reports lack-of-fit (`lof_pct = 100 * ||D - CS||_F / ||D||_F`), explained variance (`r_squared`), convergence flag, and iteration count.

---

## Kinetic Rate Models, `AICc`/`BIC` Selection, `VTNA` & Activation Thermodynamics

### Eight Analytical, ODE & Null Kinetic Models

`fit_kinetic_model` optimizes rate constants in log-parameter space and initial concentrations (`A0`, `B0`, `I0`, `P0`) in linear space (`>= 0`) at $t_0 = t_{\text{first}}$ using multi-start Levenberg–Marquardt, handling arbitrary mixing dead times exactly without assuming $[I](t_0) = [P](t_0) = 0$. It also provides a closed-form `NoReaction` null/constant model (`[X](t) = X0` per tracked reacting species with 0 rate constants and finite Student-$t$ 95% confidence intervals). It reports asymptotic parameter standard errors, 95% confidence intervals, `bound_hit` / `unidentifiable` flags (catching log-clamp hits, $k_{\text{eff}}\Delta t_{\min} > 3$, weak curvature, or $\mathrm{SE}/|p| > 1$), and lack-of-fit warnings ($R^2 < 0.95$ or residual lag-1 autocorrelation $\rho_1 > 0.55$):

| Model (`KineticModelKind`) | CLI `--model` Value | Stoichiometry & Rate Law |
| :--- | :--- | :--- |
| `NoReaction` | `none` | Null/constant control, $[X](t) = X_0$ per tracked reacting species (0 rate constants) |
| `ZeroOrder` | `zero` | $A \to P$, $\mathrm{d}[A]/\mathrm{d}t = -k$ |
| `FirstOrder` | `first` | $A \to P$, $\mathrm{d}[A]/\mathrm{d}t = -k[A]$ |
| `ReversibleFirstOrder` | `reversible` | $A \rightleftharpoons P$, forward $k_f$, reverse $k_r$ |
| `ConsecutiveFirstOrder` | `consecutive` | $A \to B \to C$, rate constants $k_1, k_2$ |
| `SecondOrderHomodimer` | `second-homo` | $2A \to P$, $\mathrm{d}[A]/\mathrm{d}t = -2k[A]^2$ |
| `SecondOrderHetero` | `second-hetero` | $A + B \to P$, $\mathrm{d}[A]/\mathrm{d}t = -k[A][B]$ |
| `SecondOrderConsecutiveAbip` | `abip` | $A + B \to I \to P$, bimolecular $k_1$, unimolecular $k_2$ (RK4 / stiff exponential ODE) |

Passing `--model auto` (calling `select_best_kinetic_model`) always includes `NoReaction` (deduplicated) whenever `candidates.len() >= 2`, scores all applicable candidate models on the **identical common observation matrix** across all tracked reacting species (predicting $[I](t) = 0$ for models without an intermediate and constant $B_0$ for models without a second reactant), warns if the top `AICc` winner contains any unidentifiable or bound-hit rate parameter, and ranks them using finite-sample corrected Akaike Information Criterion (`AICc`), Bayesian Information Criterion (`BIC`), and normalized Akaike weights (Burnham & Anderson 2002):

$$\mathrm{AICc} = n \ln\!\left(\frac{\mathrm{RSS}}{n}\right) + 2K + \frac{2K(K+1)}{n - K - 1}, \qquad K = p + 1$$

### Burés Variable Time Normalization Analysis (`VTNA`)

`analyze_vtna` implements Burés (2016) catalytic `VTNA` across two or more runs at different catalyst loadings. For each candidate order $\alpha$, each run's time axis is replaced by the cumulative normalized time integral:

$$t_{\mathrm{norm}}(\alpha) = \sum_{j} \left(\frac{[\mathrm{cat}]_{j-1} + [\mathrm{cat}]_j}{2}\right)^{\alpha} \Delta t_j$$

and evaluates overlay RMSE and $R^2$ using Fritsch–Carlson (1980) monotone cubic Hermite interpolation (`PCHIP`) across the union of all runs' sampled normalized timepoints inside the shared overlap window, reporting `order_uncertainty` from the $\sqrt{2}\,\mathrm{RMSE}_{\min}$ band.

### Eyring & Arrhenius Activation Thermodynamics

`fit_eyring_arrhenius` regresses multi-temperature rate constants `(temperature_k, rate_constant)` via both transition-state theory (Eyring 1935) and empirical Arrhenius scaling (Arrhenius 1889):

$$\ln\!\left(\frac{k}{T}\right) = -\frac{\Delta H^\ddagger}{R}\frac{1}{T} + \ln\!\left(\frac{k_B}{h}\right) + \frac{\Delta S^\ddagger}{R}, \qquad \ln k = -\frac{E_a}{R}\frac{1}{T} + \ln A$$

Outputs include $\Delta H^\ddagger$ (`kJ/mol`), $\Delta S^\ddagger$ (`J/(mol·K)`), $\Delta G^\ddagger(298.15\text{ K})$ (`kJ/mol`), $E_a$ (`kJ/mol`), $\ln A$, $R^2$, residuals, and 95% confidence intervals.

---

## Optional Multi-Modality Evidence Slots

`MultiModalitySlot` allows orthogonal analytical records to be attached to any reaction species hypothesis without introducing external libraries:

| Variant (`MultiModalityKind`) | Recorded Fields |
| :--- | :--- |
| **`MsHrms`** | `mz`, `adduct`, optional `mass_error_ppm`, optional `isotope_pattern_score` |
| **`IrBand`** | `wavenumber_cm1`, `assignment`, optional `relative_intensity` |
| **`LcUvPeak`** | `retention_time_min`, optional `wavelength_nm`, optional `area_pct` |

Each slot carries a stable `id`, `species_label`, and `source_note`, serializing cleanly inside `ReactionAnalysisSummary`.

---

## Desktop GUI Workflow (`ferric-gui`)

Open the **Reaction Monitoring** panel (`crates/nmr-gui/src/reaction_panel.rs`) from the **Small molecule** workbench mode to inspect time-resolved series interactively:

1. **Load or Demo**: Drop a stacked `.csv`/`.jdx` file or Bruker pseudo-2D folder, or load the built-in synthetic 5-component reacting mixture demo.
2. **Drift Triage**: Review color-coded peak observations (`Growing`, `Decaying`, `RiseThenDecay`, `DecayThenRise`, `ShiftDrift`, `Stationary`) alongside BH-FDR $q$-values, Theil–Sen slopes, and site-specific shift-drift alerts.
3. **Curve Resolution & Kinetics**: Inspect Malinowski `IND` rank curves, overlaid `MCR-ALS` concentration/spectral profiles, kinetic fit curves with residuals and `AICc` model rankings, `VTNA` overlay plots, and Eyring/Arrhenius linear regressions.

---

## CLI Usage (`ferric reaction`)

All five subcommands support `--demo` for immediate reproducible runs without external files and emit structured JSON when `-o <out.json>` is provided:

```bash
# Nonparametric drift detection (Mann-Kendall, BH-FDR, Theil-Sen, shift-drift isolation)
ferric reaction drift (--in <file.csv|jdx|dir> | --demo) [--ref-ppm <f64>] [--fdr <f64>] [-o <out.json>]

# Quantitative trajectory extraction & kinetic model fitting (auto AICc/BIC or explicit model; uses "a.u." unless --ref-conc is passed)
ferric reaction fit (--in <file.csv|jdx|dir> | --demo) [--model auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip] [--ref-ppm <f64>] [--ref-conc <f64>] [-o <out.json>]

# SVD rank estimation & constrained MCR-ALS curve resolution
ferric reaction mcr (--in <file.csv|jdx|dir> | --demo) [--rank <n>] [--ppm-lo <f64>] [--ppm-hi <f64>] [-o <out.json>]

# Bures Variable Time Normalization Analysis (VTNA) across catalyst-loading runs
ferric reaction vtna (--in <runs.json> | --demo) [-o <out.json>]

# Eyring & Arrhenius activation-parameter regression from multi-temperature rates
ferric reaction eyring (--in <rates.csv|json> | --demo) [-o <out.json>]
```

---

## MCP Tools for AI-Assisted Reaction Analysis

Three read-only Model Context Protocol (`MCP`) tools expose the reaction-monitoring pipeline to `stdio` and desktop-bridge agents under standard `McpSecurityPolicy` path sandboxing and directory ingest caps (`max depth 4`, `max 512 files`, `16 MiB/file`, `64 MiB/dir`, no symlinks; see [Chapter 6: MCP Integration, CLI & Keyboard Reference](06-mcp-and-cli-reference.md)):

| Tool Name | Access Mode | Responsibility |
| :--- | :---: | :--- |
| **`reaction_detect_drift`** | `ReadOnly` | Run internal-reference alignment, Mann–Kendall + BH-FDR drift detection, intermediate turn recall, and shift-drift isolation on a time-resolved series. |
| **`reaction_fit_kinetics`** | `ReadOnly` | Extract `qNMR`-normalized concentration trajectories, fit selected or `AICc`-ranked kinetic models, and return rate constants, 95% CIs, and mass-balance closure error. |
| **`reaction_mcr_als`** | `ReadOnly` | Run SVD rank estimation (Malinowski `IND`) and constrained `MCR-ALS` curve resolution over the full spectrum or a selected ppm window. |
