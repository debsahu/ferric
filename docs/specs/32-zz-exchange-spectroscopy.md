# Spec 32 — $^{15}\text{N}$ ZZ-Exchange / $z$-Exchange / EXSY Spectroscopy Core Engine

> **Status:** Approved core-engine specification (`REQUEST_06`, pure `f64` Rust, `wasm32-unknown-unknown` clean).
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

## 2. Physical Models

### 2.1 Pulse-Sequence Provenance & Transfer Timing Constants

Every dataset and fit result records `ZzPulseSequence`:
- `Conventional15N`: Farrow et al. (1994) HSQC-based ZZ-exchange experiment.
- `Trosy15N`: TROSY-based $z$-exchange experiment (Sahu et al., 2007; Li & Palmer, 2009).

Optional sequence timing constants (`ZzTransferTimings`) allow modeling differential attenuation and exchange leakage during coherence transfer and evolution periods:
- `tau_inept_s`: total forward/reverse INEPT transfer period $\tau_{\text{INEPT}}$ (s).
- `tau_trosy_s`: TROSY selection/ST2-PT transfer period $\tau_{\text{TROSY}}$ (s).
- `t1_max_s`: maximum indirect ($^{15}\text{N}$) evolution time $t_{1,\max}$ (s) (effective average $t_1/2$ attenuation).
- Optional site-specific transverse rates `r2_a_s_inv`, `r2_b_s_inv` (and TROSY component rates `r2_trosy_a_s_inv`, `r2_trosy_b_s_inv`) for sequence-propagation simulation and artifact correction.

### 2.2 Standard Two-State Four-Curve Model (Farrow 1994)

For a two-site equilibrium $A \underset{k_{BA}}{\overset{k_{AB}}{\rightleftharpoons}} B$ during longitudinal mixing time $T \ge 0$:

$$\frac{d}{dT}\begin{pmatrix} M_A \\ M_B \end{pmatrix} = \mathbf{L}_2 \begin{pmatrix} M_A \\ M_B \end{pmatrix}, \qquad \mathbf{L}_2 = \begin{pmatrix} -(R_{1A} + k_{AB}) & k_{BA} \\ k_{AB} & -(R_{1B} + k_{BA}) \end{pmatrix}$$

Let $\lambda_1, \lambda_2$ be the real eigenvalues of $\mathbf{L}_2$:
- $\Sigma = \frac{1}{2}\left[(R_{1A} + k_{AB}) + (R_{1B} + k_{BA})\right]$
- $\Delta = (R_{1A} + k_{AB}) - (R_{1B} + k_{BA})$
- $D = \sqrt{\Delta^2 + 4 k_{AB} k_{BA}} \ge 0$
- $\lambda_{\pm} = -\Sigma \pm \frac{D}{2}$

Using the numerically stable $\mathrm{sinh}(x)/x$ form (avoiding $0/0$ cancellation as $D \to 0$ and overflow for large $D T$ by factoring $e^{-\Sigma T}$ and evaluating $\frac{1 \pm e^{-D T}}{2}$):

$$\mathbf{E}(T) = e^{\mathbf{L}_2 T} = \begin{pmatrix} E_{AA}(T) & E_{AB}(T) \\ E_{BA}(T) & E_{BB}(T) \end{pmatrix}$$

where:
- $E_{AA}(T) = e^{\lambda_+ T}\left[\frac{1 + e^{-D T}}{2} - \frac{\Delta}{2} \cdot s(T)\right]$
- $E_{BB}(T) = e^{\lambda_+ T}\left[\frac{1 + e^{-D T}}{2} + \frac{\Delta}{2} \cdot s(T)\right]$
- $E_{BA}(T) = e^{\lambda_+ T}\, k_{AB}\, s(T)$ (flux $A \to B$, i.e. peak `AB` detected at $B$'s $\delta_H$)
- $E_{AB}(T) = e^{\lambda_+ T}\, k_{BA}\, s(T)$ (flux $B \to A$, i.e. peak `BA` detected at $A$'s $\delta_H$)
- $s(T) = \frac{1 - e^{-D T}}{D}$ for $D T > 10^{-8}$, else $T \left(1 - \frac{D T}{2} + \frac{(D T)^2}{6} - \frac{(D T)^3}{24}\right) \cdot e^{D T / 2}$ evaluated consistently relative to $e^{\lambda_+ T}$: specifically $e^{\lambda_+ T} \frac{1 - e^{-D T}}{D} = e^{-\Sigma T} \cdot T \cdot \frac{\sinh(D T/2)}{D T/2}$.

Note on state-specific detection & transfer scaling ($\eta_A, \eta_B$):
During $t_1$ labeling the spin is in state $s_1 \in \{A, B\}$, and during $t_2$ detection/back-transfer it is in state $s_2 \in \{A, B\}$. Therefore:
- $I_{AA}(T) = \eta_A M_{A0}\, E_{AA}(T)$
- $I_{BB}(T) = \eta_B M_{B0}\, E_{BB}(T)$
- $I_{AB}(T) = \eta_B M_{A0}\, E_{BA}(T)$ (originated at $A$, detected at $B$)
- $I_{BA}(T) = \eta_A M_{B0}\, E_{AB}(T)$ (originated at $B$, detected at $A$)

**Parameterization & exact algebraic gauge symmetry:** Because $\eta_A$ is collinear with $(M_{A0}, M_{B0})$, the default mode (`EtaParameterization::Ratio`) fixes $\eta_A \equiv 1$ and fits the relative detection ratio $\eta_{\text{ratio}} = \eta_B / \eta_A > 0$. Importantly, when **both** $R_{1A} \neq R_{1B}$ and $\eta_{\text{ratio}}$ are simultaneously unconstrained, the 4-curve model possesses an exact 1D continuous gauge symmetry:
$$(k_{AB}, k_{BA}, R_{1A}, R_{1B}, M_{B0}, \eta_{\text{ratio}}) \mapsto (c\,k_{AB},\; k_{BA}/c,\; R_{1A}+(1-c)k_{AB},\; R_{1B}+(1-1/c)k_{BA},\; c\,M_{B0},\; \eta_{\text{ratio}}/c)$$
leaving $k_{AB} k_{BA}$, $R_{1A} + k_{AB}$, and $R_{1B} + k_{BA}$ identically invariant. `fit_four_curve` explicitly warns on this collinearity in `Ratio` mode. Full-rank recovery of separate $(k_{AB}, k_{BA})$ is provided by:
- `EtaParameterization::FixedRatio { eta_ratio }` (known linewidth/transfer ratio, allows $R_{1A} \neq R_{1B}$),
- `EtaParameterization::Unit` (Farrow 1994 equal efficiency / integrated peak volumes, allows $R_{1A} \neq R_{1B}$),
- `EtaParameterization::RatioSharedR1` (free unknown $\eta_{\text{ratio}}$ under $R_{1A} = R_{1B}$), or
- `EtaParameterization::Free { eta_a_init, eta_b_init, m0_ref }` (free $(\eta_A, \eta_B)$ anchored by optional reference amplitudes).

Neither $R_{1A} = R_{1B}$ nor equal linewidths ($\eta_A = \eta_B$) is assumed unless explicitly selected.

### 2.3 Opt-In Four-Operator TROSY Longitudinal Model (`Trosy15N`)

For large macromolecules using `Trosy15N` (Li & Palmer, 2009; Sahu et al., 2007), the longitudinal subspace during $T_{\text{mix}}$ spans four operators ordered $\mathbf{v} = (N_z^A,\; 2N_z H_z^A,\; N_z^B,\; 2N_z H_z^B)^\top$:

$$\mathbf{L}_4 = \begin{pmatrix}
-(R_{1A} + k_{AB}) & -\eta_{zA} & k_{BA} & 0 \\
-\eta_{zA} & -(R_{1A} + \rho_{HH,A} + k_{AB}) & 0 & k_{BA} \\
k_{AB} & 0 & -(R_{1B} + k_{BA}) & -\eta_{zB} \\
0 & k_{AB} & -\eta_{zB} & -(R_{1B} + \rho_{HH,B} + k_{BA})
\end{pmatrix}$$

where:
- $R_{1s}$ is the $^{15}\text{N}$ longitudinal auto-relaxation rate in state $s \in \{A, B\}$,
- $\eta_{zs}$ is the longitudinal $^{15}\text{N}$ DD/CSA cross-correlated relaxation rate in state $s$,
- $\rho_{HH,s}$ is the amide proton spin-flip (selective longitudinal) relaxation rate in state $s$ (so the two-spin order auto-relaxation rate is $R_{1s}^{2N_zH_z} = R_{1s} + \rho_{HH,s}$).

The propagator $e^{\mathbf{L}_4 T}$ is computed in pure `f64` using Higham scaling-and-squaring `[6/6]` Padé (`nmr_core::cest::expm_pade66`). Observable TROSY component projections combine in-phase ($N_z$) and antiphase ($2N_z H_z$) operators:
- State preparation weights $(w_{N_z,s}^{\text{in}}, w_{2N_zH_z,s}^{\text{in}})$ (default $(0.5, +0.5)$ for TROSY-selected coherence, configurable for imperfect transfer or incomplete decoupling),
- State detection weights $(w_{N_z,s}^{\text{out}}, w_{2N_zH_z,s}^{\text{out}})$,
- Optional transfer-period attenuation factors from `ZzTransferTimings` (`tau_inept_s`, `tau_trosy_s`, `t1_max_s`).

### 2.4 Miloushev (2008) Composite Ratio $X(T)$

Because $\eta_A, \eta_B, M_{A0}, M_{B0}$ cancel identically in the product ratio:

$$X(T) \equiv \frac{I_{AB}(T)\, I_{BA}(T)}{I_{AA}(T)\, I_{BB}(T) - I_{AB}(T)\, I_{BA}(T)} = \frac{4 k_{AB} k_{BA}}{D^2} \sinh^2\!\left(\frac{D T}{2}\right)$$

where $D^2 = (R_{1A} - R_{1B} + k_{AB} - k_{BA})^2 + 4 k_{AB} k_{BA}$.

- **Stability / SNR cutoff:** Each mixing-time point is accepted into the $X(T)$ curve only when the denominator satisfies
  $$\text{denom}(T) = I_{AA}(T) I_{BB}(T) - I_{AB}(T) I_{BA}(T) > 3\, \sigma_{\text{denom}}(T)$$
  where $\sigma_{\text{denom}}$ is propagated analytically from $(\sigma_{AA}, \sigma_{BB}, \sigma_{AB}, \sigma_{BA})$ assuming independent peak errors:
  $$\sigma_{\text{denom}}^2 = (I_{BB}\sigma_{AA})^2 + (I_{AA}\sigma_{BB})^2 + (I_{BA}\sigma_{AB})^2 + (I_{AB}\sigma_{BA})^2$$
  and $\sigma_X$ is propagated identically via the first-order Jacobian of $X = \text{num}/\text{denom}$.
- **Identifiability discipline:** $X(T)$ alone depends strictly on the product $P = k_{AB} k_{BA}$ and the effective decay separation $D$. Therefore, the $X(T)$ fitter reports `product_rate_s2 = k_AB * k_BA` and `effective_d_s_inv = D`, and **never claims separate $k_{AB}$ and $k_{BA}$ values** from $X(T)$ alone unless external populations (`p_A, p_B`) or a full 4-curve fit provide them. Every result carries an explicit `RateIdentifiabilitySource` enum:
  - `FullFourCurveFit`
  - `CompositeRatioProductOnly`
  - `CompositeRatioWithKnownPopulations`
  - `TrosyFourOperatorFit`
  - `UpperBoundCensoredOnly`

---

## 3. Data Model, Parsing & Peak Linking

- **`ZzPeakKind`**: `AA`, `BB`, `AB`, `BA`.
- **`PeakObservationStatus`**: `Observed`, `Overlapped`, `MissingBelowNoise`.
- **`ZzPeakLink`**: stores `(δH_A, δN_A)` and `(δH_B, δN_B)`, auto-suggested cross-peak positions `AB = (δH_B, δN_A)` and `BA = (δH_A, δN_B)` (following standard $t_1$ labeling at origin state and $t_2$ detection at destination state), and optional explicit user overrides (`override_ab`, `override_ba`).
- **Intensity Table Parser (TSV/CSV)**:
  - Supports duplicate mixing times (used to estimate or verify replicate noise).
  - Supports non-zero minimum mixing times ($T_{\min} > 0$).
  - Supports explicit `status` column (`observed`, `overlapped`, `missing` / `below_noise`) and optional per-row `sigma` and `residue` / `seq_id`.
- **2D Plane Series Extractor**: helper extracting $(I_{AA}, I_{BB}, I_{AB}, I_{BA})$ directly from `&[Spectrum2D]` plus mixing-time slice `&[f64]` using bilinear interpolation (or local box integration) and reusing `nmr_core::spectrum::Spectrum2D`.

---

## 4. Global Fitting, Statistical Testing & Derived Kinetics

### 4.1 Global Multi-Residue Fit & Homogeneity Testing

Fits shared $(k_{AB}, k_{BA})$ across $R \ge 2$ residues with per-residue nuisance parameters $(R_{1A,r}, R_{1B,r}, M_{A0,r}, M_{B0,r}, \eta_{\text{ratio},r})$ and compares against the sum of independent per-residue fits:

- Degrees of freedom:
  - Independent model: $p_{\text{indep}} = 7R$ (or $8R$ in `Free` mode).
  - Global shared-rate model: $p_{\text{global}} = 2 + 5R$ (or $2 + 6R$).
  - $\Delta p = p_{\text{indep}} - p_{\text{global}} = 2(R - 1)$, $\text{df}_{\text{indep}} = N - p_{\text{indep}}$.
- **Extra-sum-of-squares $F$-test** (side-by-side):
  $$F = \frac{(\chi^2_{\text{global}} - \chi^2_{\text{indep}}) / \Delta p}{\chi^2_{\text{indep}} / \text{df}_{\text{indep}}}, \qquad p = 1 - F_{\text{CDF}}(F; \Delta p, \text{df}_{\text{indep}})$$
  computed via `regularized_incomplete_beta`.
- **Information criteria** (side-by-side):
  $$\mathrm{AIC}_c = \chi^2 + 2p + \frac{2p(p+1)}{N - p - 1}, \qquad \mathrm{BIC} = \chi^2 + p \ln N$$
  reporting $\Delta\mathrm{AIC}_c = \mathrm{AIC}_{c,\text{global}} - \mathrm{AIC}_{c,\text{indep}}$ and $\Delta\mathrm{BIC} = \mathrm{BIC}_{\text{global}} - \mathrm{BIC}_{\text{indep}}$ (negative values favor the shared-rate global model).
- **Homogeneity verdict:** rejects global shared-rate homogeneity when $p < \alpha$ (default `0.05`) OR when $\Delta\mathrm{AIC}_c$ / $\Delta\mathrm{BIC}$ strongly favor independent rates (reported transparently for both criteria).

### 4.2 Temperature Series: Arrhenius & Eyring Fits

Weighted linear least squares in $x = 1/T$:
- **Arrhenius:** $\ln k = \ln A - \frac{E_a}{R T}$, yielding $(E_a, \ln A)$ with full $2\times 2$ covariance matrix and standard errors.
- **Eyring:** $\ln\!\left(\frac{k}{T}\right) = \left[\ln\!\left(\frac{k_B}{h}\right) + \frac{\Delta S^\ddagger}{R}\right] - \frac{\Delta H^\ddagger}{R T}$, yielding $(\Delta H^\ddagger, \Delta S^\ddagger, \Delta G^\ddagger(298.15\text{ K}))$, full $2\times 2$ covariance matrix, SEs, and exact parameter correlation $\mathrm{corr}(\Delta H^\ddagger, \Delta S^\ddagger)$.

Supports optional inverse-variance weighting from per-temperature rate standard errors $\sigma_k$ ($\sigma_{\ln k} = \sigma_k / k$).

### 4.3 Bimolecular Rate Conversion

Converts apparent pseudo-first-order rate $k_{\text{app}}$ at free ligand/partner concentration $[L]$ (with optional uncertainty $\sigma_{[L]}$) to second-order association rate:
$$k_{\text{on}} = \frac{k_{\text{app}}}{[L]}, \qquad \sigma_{k_{\text{on}}} = k_{\text{on}} \sqrt{\left(\frac{\sigma_{k_{\text{app}}}}{k_{\text{app}}}\right)^2 + \left(\frac{\sigma_{[L]}}{[L]}\right)^2}$$

### 4.4 Uncertainties, Measurability Warnings & Censoring

- **Deterministic seeded parametric Monte Carlo** (`nmr_core::rng::Rng`) for 95% confidence intervals (2.5th / 97.5th percentiles) on fitted rates, $R_1$, populations $p_B = k_{AB}/(k_{AB}+k_{BA})$, $k_{\text{ex}} = k_{AB}+k_{BA}$, and $\eta_{\text{ratio}}$.
- **Measurability window diagnostics** (emitted as explicit warnings, never silently suppressed):
  - `SlowLimit`: $k_{\text{ex}} T_{\max} < 0.1$ (insufficient cross-peak buildup).
  - `FastLimit`: $k_{\text{ex}} T_{\min} > 3.0$ (exchange largely equilibrated before earliest delay).
- **Missing / below-noise cross-peak censoring:**
  When `AB` or `BA` (or both) are marked `MissingBelowNoise` (with noise floor $\sigma$), the fitter computes an **upper-bound rate limit** $k_{AB,\max}$ and/or $k_{BA,\max}$ at confidence level $1 - \alpha$ (e.g., $3\sigma$ detection threshold against the observed diagonal decay envelope) and sets `identifiability = RateIdentifiabilitySource::UpperBoundCensoredOnly`. It **never silently returns `k = 0`**.

---

## 5. Independent Numerical Bloch–McConnell Validation Plan

`crates/nmr-core/tests/zz_exchange_tests.rs` implements a completely independent step-integrated RK4 2-state and 4-operator Bloch–McConnell pulse-sequence simulator covering `INEPT`, $t_1$, $T_{\text{mix}}$, $t_2$, and back-transfer periods (not reusing the fitter's closed-form propagator):

1. Miloushev (2008) analytical identity verified numerically to `< 1e-10`.
2. Recovery grid across $k_{\text{ex}} \in \{0.5, 2.0, 10.0\}\text{ s}^{-1}$, unequal populations $p_B \in \{0.10, 0.25, 0.50\}$, unequal $R_{1A} \neq R_{1B}$, and realistic Gaussian noise — verifying low bias and calibrated 95% CI coverage.
3. Missing cross-peak upper-bound censoring test (verifies positive finite upper bound and never returns `k = 0`).
4. Global multi-residue homogeneity test ($F$-test $p$-value AND $\Delta\mathrm{AIC}_c$/$\Delta\mathrm{BIC}$): passes homogeneous shared-rate dataset, rejects heterogeneous two-process dataset.
5. Eyring $\Delta H^\ddagger$, $\Delta S^\ddagger$, and $\mathrm{corr}(\Delta H^\ddagger, \Delta S^\ddagger)$ recovery test.
6. Bimolecular $k_{\text{on}}$ error propagation test.
7. `Trosy15N` 4-operator artifact / imbalance test ($\eta_z \neq 0$, $\rho_{HH} \neq 0$, differential transfer attenuation).
