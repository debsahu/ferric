# Spec 32 — $^{15}\text{N}$ ZZ-Exchange / $z$-Exchange / EXSY Spectroscopy Core Engine

> **Status:** Approved (product-only default signed off by maintainer; real HoxD9 dataset validation deferred to a follow-up release — synthetic-only caveat retained).
> **Scope:** `crates/nmr-core/src/zz_exchange.rs` (exported in `crates/nmr-core/src/lib.rs`) and independent numerical Bloch–McConnell validation in `crates/nmr-core/tests/zz_exchange_tests.rs`.
> **Scoring rule integrity:** Zero changes to `docs/specs/03-assignment.md`.

---

## 1. Clean-Room Literature Provenance

Every physical model, statistical estimator, and diagnostic in `zz_exchange` is implemented strictly from peer-reviewed literature, with zero third-party source code consulted:

1. **Farrow, N. A., Zhang, O., Forman-Kay, J. D. & Kay, L. E. (1994).** "A heteronuclear correlation experiment for simultaneous determination of $^{15}\text{N}$ longitudinal decay and chemical exchange rates of systems in slow equilibrium." *J. Biomol. NMR* **4**(5), 727–734. `doi:10.1007/BF00404280` — 2-state 4-curve longitudinal exchange matrix exponential model for $(I_{AA}, I_{BB}, I_{AB}, I_{BA})$.
2. **Sahu, D., Clore, G. M. & Iwahara, J. (2007).** "TROSY-based *z*-exchange spectroscopy: Application to the determination of the activation energy for intermolecular protein translocation between specific sites on different DNA molecules." *J. Am. Chem. Soc.* **129**(43), 13232–13237. `doi:10.1021/ja074604f` — TROSY-based $z$-exchange pulse sequence, differential linewidth / transfer efficiency scaling ($\eta_A, \eta_B$), bimolecular association analysis, and Eyring/Arrhenius activation-energy extraction across temperature series.
3. **Miloushev, V. Z., Bahna, F., Ciatto, C., Ahlsen, G., Honig, B., Shapiro, L. & Palmer, A. G. III (2008).** "Dynamic properties of a type II cadherin adhesive domain: implications for the mechanism of strand-swapping of classical cadherins." *Structure* **16**(8), 1195–1205 — composite intensity ratio $X(T)$ eliminating initial magnetization amplitudes and differential transverse line-broadening factors.
4. **Li, Y. & Palmer, A. G. III (2009).** "TROSY-selected ZZ-exchange experiment for characterizing slow chemical exchange in large proteins." *J. Biomol. NMR* **45**, 357–360. `doi:10.1007/s10858-009-9385-0` — 4-operator longitudinal relaxation/exchange matrix $(N_z^A, 2N_z H_z^A, N_z^B, 2N_z H_z^B)$ incorporating longitudinal DD/CSA cross-correlated relaxation $\eta_z$ and amide proton spin-flip relaxation $\rho_{HH}$.
5. **Kloiber, K., Spitzer, R., Grutsch, S., Kreutz, C. & Tollinger, M. (2011).** "Longitudinal exchange: an alternative strategy towards quantification of dynamics parameters in ZZ exchange spectroscopy." *J. Biomol. NMR* **51**, 123–129. `PMC3180593` — awareness of differential transverse broadening biases between direct and cross-peaks during chemical shift labeling and transfer elements.

> **Validation Status Note:** Real-data validation against the HoxD9 homeodomain–DNA intermolecular translocation dataset (Sahu, Clore & Iwahara, 2007, `doi:10.1021/ja074604f`) **awaits provision of the experimental dataset by the maintainer**. This specification and its core engine make **no real-data accuracy claims** until that dataset is evaluated. Current verification is strictly against an independent numerical Bloch–McConnell integrator (RK4) covering `INEPT`, $t_1$, $T_{\text{mix}}$, $t_2$, and back-transfer periods.

---

## 2. Physical Models & Identifiability Guarantees

### 2.1 Pulse-Sequence Provenance & Transfer Timing Constants

Every dataset and fit result records `ZzPulseSequence`:
- `Conventional15N`: Farrow et al. (1994) HSQC-based ZZ-exchange experiment.
- `Trosy15N`: TROSY-based $z$-exchange experiment (Sahu et al., 2007; Li & Palmer, 2009).

Optional sequence timing constants (`ZzTransferTimings`) record `tau_inept_s`, `tau_trosy_s`, `t1_max_s`, and optional `r2_a_s_inv` / `r2_b_s_inv`.
- In `Trosy15N` (`predict_trosy_four_op`), each spin experiences half the total transfer/evolution attenuation on its origin state (`t_prep`) and half on its destination state (`t_det`), giving `att_a` on `AA`, `att_b` on `BB`, and `sqrt(att_a * att_b)` on cross-peaks `AB` and `BA`.
- In the standard 2-state fitter (`fit_four_curve`), supplying `Trosy15N`-tagged data or non-zero `timings` with transverse rates emits explicit warnings (model mismatch / ignored `timings`), and poor goodness-of-fit ($\chi^2/\text{dof} > 2.5$) marks `ci_reliable = false` and inflates reported standard errors by $\sqrt{\chi^2/\text{dof}}$.

### 2.2 Standard Two-State Four-Curve Model (Farrow 1994)

For $A \underset{k_{BA}}{\overset{k_{AB}}{\rightleftharpoons}} B$ during longitudinal mixing time $T \ge 0$:

$$\mathbf{L}_2 = \begin{pmatrix} -(R_{1A} + k_{AB}) & k_{BA} \\ k_{AB} & -(R_{1B} + k_{BA}) \end{pmatrix}, \qquad \mathbf{E}(T) = e^{\mathbf{L}_2 T}$$

with cancellation-free closed-form evaluation handling both $D \to 0$ and large $D T$.

**Exact algebraic gauge symmetry & strict numeric identifiability:**
With state-specific efficiency factors $(\eta_A, \eta_B)$:
$$I_{AA} = \eta_A M_{A0} E_{AA},\quad I_{BB} = \eta_B M_{B0} E_{BB},\quad I_{AB} = \eta_B M_{A0} E_{BA},\quad I_{BA} = \eta_A M_{B0} E_{AB}$$
When **both** $R_{1A} \neq R_{1B}$ and $\eta_{\text{ratio}} = \eta_B / \eta_A$ are unconstrained (`EtaParameterization::Ratio` or `Free { m0_ref: None, .. }`), the 4-curve equations possess an exact 1D continuous gauge symmetry:
$$(k_{AB}, k_{BA}, R_{1A}, R_{1B}, M_{B0}, \eta_{\text{ratio}}) \mapsto (c\,k_{AB},\; k_{BA}/c,\; R_{1A}+(1-c)k_{AB},\; R_{1B}+(1-1/c)k_{BA},\; c\,M_{B0},\; \eta_{\text{ratio}}/c)$$
leaving $k_{AB} k_{BA}$, $R_{1A} + k_{AB}$, and $R_{1B} + k_{BA}$ identically invariant.

Therefore, **in the numeric result structs (not merely in warnings)**:
- **`EtaParameterization::Ratio` (default)** and **`Free { m0_ref: None, .. }`**:
  - Label `identifiability = RateIdentifiabilitySource::TwoStateProductOnly` (or `TrosyFourOperatorProductOnly` for 4-op TROSY).
  - Return `product_rate_s2 = Some(...)` (with calibrated Monte Carlo 95% CI).
  - Return `k_ab = None`, `k_ba = None`, `k_ex = None`, `p_b = None`, `r1_a = None`, `r1_b = None`, `eta_ratio = None` — **never** bogus tight CIs on unidentifiable separate rates.
- **Full-rank identifiable modes** (requiring an explicit user assumption recorded in `eta_assumption`; each emits a warning that reported CIs are conditional on the assumption and that $\chi^2$ cannot detect violation):
  - `EtaParameterization::FixedRatio { eta_ratio, eta_ratio_sd }`: fixes $\eta_B / \eta_A = \eta_{\text{ratio}}$ with optional uncertainty `eta_ratio_sd >= 0` propagated into `k_AB`, `k_BA`, `k_ex`, `p_B`, `R1_A`, `R1_B`, and `M_B0` errors/CIs. When `eta_ratio_sd == 0`, an explicit warning states that CIs are conditional on an exact ratio.
  - `EtaParameterization::Unit`: standard Farrow (1994) equal efficiency ($\eta_A = \eta_B = 1.0$, e.g., integrated peak volumes), allowing $R_{1A} \neq R_{1B}$. A true efficiency ratio $\eta_B / \eta_A \neq 1$ biases $k_{AB}$ and $k_{BA}$ proportionally while leaving $\chi^2/\text{dof}$ normal (e.g., $\eta_{\text{true}} = 0.8$ shifts $k_{AB} = 0.8$ to $\approx 0.66$ with normal $\chi^2/\text{dof} \approx 1.09$).
  - `EtaParameterization::RatioSharedR1`: free unknown $\eta_{\text{ratio}}$ under $R_{1A} = R_{1B}$. An unmodeled relaxation difference $\Delta R_1 = R_{1A} - R_{1B}$ shifts the fitted rate difference $k_{AB} - k_{BA}$ by the exact same amount ($\approx \Delta R_1$) while leaving $\chi^2/\text{dof}$ normal (e.g., $R_{1A} = 1.0, R_{1B} = 1.5$ shifts true $k_{AB} = 0.3$ to $\approx 0.21$).
  - `EtaParameterization::Free { eta_a_init, eta_b_init, m0_ref: Some((M_A0, M_B0)) }`: free $(\eta_A, \eta_B)$ anchored by supplied reference amplitudes.

Representative `params` returned in product-only mode are constructed strictly inside the positive-rate open interval $(P/b, a)$ via $k_{AB} = \sqrt{(P/b)a}$, $k_{BA} = P/k_{AB}$, $R_{1A} = a - k_{AB} > 0$, $R_{1B} = b - k_{BA} > 0$, guaranteeing that curves recomputed from `params` match the fitted curves and $\chi^2$ exactly even for strongly skewed populations. No `NaN` or `Inf` values are ever serialized in JSON (`params` is `None` for upper-bound censored results).

### 2.3 Opt-In Four-Operator TROSY Longitudinal Model (`Trosy15N`)

Four-operator basis $\mathbf{v} = (N_z^A,\; 2N_z H_z^A,\; N_z^B,\; 2N_z H_z^B)^\top$ propagated in pure `f64` via Higham scaling-and-squaring `[6/6]` Padé (`nmr_core::cest::expm_pade66`), incorporating $\eta_{zs}$ and $\rho_{HH,s}$ (Li & Palmer, 2009).
- Uses the exact same missing cross-peak upper-bound path as the 2-state fitter (never returns `k = 0.0000` labeled `TrosyFourOperatorFit`, and sets `params = None` so JSON round-trips with zero `NaN`).
- In free-`Ratio` mode returns `TrosyFourOperatorProductOnly` with `k_ab = None`, `k_ba = None`, and `product_rate_s2 = Some(...)`.
- Applies the same $\chi^2/\text{dof} > 2.5$ poor-goodness-of-fit guard as the 2-state fit (`ci_reliable = false`, SE/CI inflation by $\sqrt{\chi^2/\text{dof}}$).
- **Per-state cross-relaxation caveat (`per_state_cross_relax = true`):** Allowing independent $(\eta_{zA}, \rho_{HH,A})$ and $(\eta_{zB}, \rho_{HH,B})$ is frequently underdetermined on single-field/standard delay grids (in simulation, ~22–24/60 runs lack finite error bars and 6–12/60 fail to converge). The shared-relaxation form (`per_state_cross_relax = false`) is recommended as default.
- Marks `ci_reliable = false` and warns if non-converged or if covariance diagonals are non-positive/non-finite.

### 2.4 Miloushev (2008) Composite Ratio $X(T)$

$$X(T) = \frac{I_{AB} I_{BA}}{I_{AA} I_{BB} - I_{AB} I_{BA}} = \frac{4 k_{AB} k_{BA}}{D^2} \sinh^2\!\left(\frac{D T}{2}\right)$$

Enforces $\text{denom}(T) > 3\,\sigma_{\text{denom}}(T)$ and reports `product_rate_s2` and `effective_d_s_inv` only (`CompositeRatioProductOnly`) unless external populations are supplied (`CompositeRatioWithKnownPopulations`).

**Boundary behavior at $D = 2\sqrt{k_{AB} k_{BA}}$ (`1A`):** When the optimizer lands on the physical lower bound `d_at_lower_bound = true` (or the 2×2 covariance fails), `X(T)` does **not** constrain $D$ from above when $R_{1A} \neq R_{1B}$. Therefore:
- `d_upper_95_s_inv = None`, `effective_d_s_inv.std_err = None`, and `effective_d_s_inv.ci95_hi = None` (never `± 0` or a spurious finite upper bound, and zero `NaN` in JSON).
- All interfaces report $D \ge 2\sqrt{P_{\text{lo95}}}$ (the genuine one-sided 95% lower bound from the profile CI on $P$) with an explicit warning.
- On the interior path, `effective_d_s_inv.ci95_lo` is clamped to `>= 2 * sqrt(P_lo95)` so the reported lower confidence bound never drops below the physical bound (or hits `0.0` for positive $P$).
- `product_rate_s2` retains its 2D profile-likelihood 95% confidence interval ($\Delta\chi^2 = 3.8415$).

---

## 3. Data Model, Strict Table Parsing & Out-of-Bounds Safety

- `parse_zz_intensity_table` / `parse_zz_intensity_table_with_warnings` (TSV/CSV):
  - Strips a leading UTF-8 BOM (`\u{feff}`) exported by spreadsheet tools.
  - Maps columns **strictly by header name** (case-insensitive); wide headers in arbitrary order (e.g., `I_AA,I_AB,I_BA,I_BB`) map correctly by name.
  - Rejects unknown column headers, conflicting mixing-time unit columns (`t_mix_s` + `t_mix_ms`), and duplicate intensity/time/sigma/status columns as `Err(...)`.
  - When both shared `status` and per-peak `status_XX` are present, per-peak `status_XX` strictly wins when non-empty (emitting a warning).
  - Accepts an empty intensity cell (`""`) when that peak's status is marked missing (`MissingBelowNoise`).
  - Converts `t_mix_ms` / `delay_ms` to seconds (`* 1e-3`), and warns when a unitless `t_mix` column contains implausibly large values (`> 10.0` interpreted as seconds).
  - Preserves duplicate mixing times and non-zero $T_{\min}$.
  - Sorts returned residues **numerically** by extracted integer sequence index (`G9` / `9` before `G10` / `10`).
- `sample_spectrum_2d_bilinear`:
  - Returns `Err(...)` whenever `(delta_h_ppm, delta_n_ppm)` lies outside the spectrum axis bounds (never clamps to the edge).
- `ZzPeakLink`: auto-suggests `AB = (δH_B, δN_A)` and `BA = (δH_A, δN_B)` with optional explicit user overrides.

---

## 4. Global Fitting, Statistical Testing & Derived Kinetics

- **Global multi-residue fit (`fit_global_shared_rates`):**
  - In free-`Ratio` mode (or `Free { m0_ref: None, .. }`): fits the exact full-rank 6-parameter-per-residue invariant family `(a, b, ln_prod, ln_alpha, C_AA, C_BB)` with shared `ln_prod = ln(k_AB * k_BA)` ONLY (`df_diff = R - 1`, `distinguishes_same_product_rates = false`). Explicitly reports `k_ab_global = None`, `k_ba_global = None`, and warns that distinct `(k_AB, k_BA)` pairs with the same product cannot be distinguished.
  - In identifiable modes (`FixedRatio`, `Unit`, `RatioSharedR1`): tests shared `(k_AB, k_BA)` with `df_diff = 2(R - 1)` and `distinguishes_same_product_rates = true`. Propagates `eta_ratio_sd` when provided.
  - Always reports **both** extra-sum-of-squares $F$-test (`f_stat`, `f_p_value`) **and** `ΔAICc` / `ΔBIC` side-by-side.
- **Temperature series (`fit_zz_temperature_series`):** weighted Arrhenius (`Ea`, `ln A`) and Eyring (`dH‡`, `dS‡`, `dG‡(298.15 K)`) regressions with full `2x2` covariance matrices and `corr(dH‡, dS‡)`.
- **Bimolecular conversion (`convert_bimolecular_kon`):** $k_{\text{on}} = k_{\text{app}} / [L]$ with quadrature error propagation.
- **Missing / below-noise cross-peaks:**
  - When an entire cross-peak (`AB` or `BA`) is `MissingBelowNoise`, both 2-state and 4-op TROSY fitters return `UpperBoundCensoredOnly` with strictly positive finite upper bounds (never `k = 0`).
  - When *some* cross-peak delays are `MissingBelowNoise` (informative left-censoring), censored points enter as one-sided upper-limit residuals $\max(0, I_{\text{pred}} - z_{\text{thresh}}\sigma)/\sigma$, the fit is labeled `PartiallyCensoredFourCurve` (not `FullFourCurveFit`) with `ci_reliable = false`, and an explicit upward-bias warning is emitted.

---

## 5. Validation Notes

- All 9 cells of the independent RK4 validation grid ($k_{\text{ex}} \in \{0.5, 2.0, 10.0\}\text{ s}^{-1}$, $p_B \in \{0.10, 0.25, 0.50\}$, unequal $R_{1A} \neq R_{1B}$, unequal $R_{2A} \neq R_{2B}$) achieve low bias and ~94% mean 95% CI coverage **conditional on supplying the exact known `eta_ratio`**. When `eta_ratio` carries uncertainty `eta_ratio_sd > 0`, that uncertainty must be supplied so it is propagated into the CIs.
- Real-data validation on HoxD9 homeodomain–DNA (Sahu et al., 2007) remains pending provision of the experimental dataset.
