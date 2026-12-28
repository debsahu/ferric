# 16 · $^{15}\text{N}$ ZZ-Exchange, $z$-Exchange & EXSY Spectroscopy

FERRIC provides a clean-room, pure-`f64` Rust engine (`nmr_core::zz_exchange`, `Spec 32`) for quantifying slow chemical exchange ($k_{\text{ex}} \sim 0.1\text{–}30\text{ s}^{-1}$) from two-state $^{15}\text{N}$ longitudinal exchange spectra, accessible from the CLI (`ferric zz-exchange`), Python (`ferric_nmr`), MCP (`zz_exchange_fit`, `zz_exchange_global`), and the GUI (`Dynamics → ZZ-Exchange` tab or Command Palette `Analyze 15N ZZ-Exchange`).

> **Validation Status:** Spec 32 product-only default is approved by the maintainer. All current verification uses an independent numerical Bloch–McConnell (RK4) pulse-sequence simulator covering `INEPT`, $t_1$, $T_{\text{mix}}$, back-transfer, and $t_2$ periods. **Real-data validation against the HoxD9 homeodomain–DNA intermolecular translocation dataset (Sahu, Clore & Iwahara, 2007, `doi:10.1021/ja074604f`) is deferred to a follow-up release awaiting maintainer dataset provision.** FERRIC makes **no real-data accuracy claims** for ZZ-exchange until that dataset is evaluated.

---

## 16.1 Clean-Room Literature Provenance

- **Farrow et al. (1994)**, *J. Biomol. NMR* **4**(5), 727–734 (`doi:10.1007/BF00404280`) — two-state 4-curve longitudinal exchange model.
- **Sahu, Clore & Iwahara (2007)**, *J. Am. Chem. Soc.* **129**(43), 13232–13237 (`doi:10.1021/ja074604f`) — TROSY-based $z$-exchange, differential linewidth/transfer efficiency factors, and Eyring/Arrhenius analysis.
- **Miloushev et al. (2008)**, *Structure* **16**(8), 1195–1205 — composite intensity ratio $X(T)$ eliminating amplitudes and efficiency factors.
- **Li & Palmer (2009)**, *J. Biomol. NMR* **45**, 357–360 (`doi:10.1007/s10858-009-9385-0`) — 4-operator TROSY longitudinal relaxation/exchange matrix $(N_z^A, 2N_z H_z^A, N_z^B, 2N_z H_z^B)$.
- **Kloiber et al. (2011)**, *J. Biomol. NMR* **51**, 123–129 (`PMC3180593`) — differential transverse line-broadening bias awareness.

---

## 16.2 Identifiability & Efficiency Assumptions (`eta_assumption`)

When both $R_{1A} \neq R_{1B}$ and the state-efficiency ratio $\eta_{\text{ratio}} = \eta_B / \eta_A$ are free simultaneously, the 4-curve equations possess an exact 1D continuous gauge symmetry leaving only $k_{AB} k_{BA}$, $R_{1A} + k_{AB}$, and $R_{1B} + k_{BA}$ invariant. Therefore, **every interface displays `eta_assumption` directly next to reported rates**:

| Mode (`--eta-mode`) | Identifiable Output | Assumption & Bias Note |
| :--- | :--- | :--- |
| `ratio` *(default)* | `product_rate_s2` ($k_{AB} k_{BA}$) **only** (`k_AB`, `k_BA` are `None`) | Full-rank invariant basis (both 2-state and 4-operator TROSY). Never reports arbitrary separate rates. |
| `fixed-ratio` | `k_AB`, `k_BA`, `R1_A`, `R1_B`, `k_ex`, `p_B` | Requires `--eta-ratio` and optional `--eta-ratio-sd` (propagated into errors/CIs). When `sd = 0`, CIs are conditional on an exact ratio. |
| `shared-r1` | `k_AB`, `k_BA`, `R1`, `eta_ratio` | Assumes $R_{1A} = R_{1B}$; an unmodeled $\Delta R_1$ shifts $k_{AB} - k_{BA}$ by $\approx \Delta R_1$ with normal $\chi^2/\text{dof}$. |
| `unit` | `k_AB`, `k_BA`, `R1_A`, `R1_B` | Assumes $\eta_A = \eta_B = 1.0$ (integrated peak volumes); an unmodeled efficiency ratio $\neq 1$ biases rates with normal $\chi^2/\text{dof}$. |

---

## 16.3 Strict Intensity Table Parsing (`X2`)

All interfaces call `parse_zz_intensity_table_with_warnings` and surface parser warnings:
- Leading UTF-8 BOM (`\u{feff}`) is stripped automatically.
- Columns are mapped strictly by header name (permuted wide columns such as `I_AA,I_AB,I_BA,I_BB` are safe).
- Unknown headers, duplicate column roles, and conflicting `t_mix_s` + `t_mix_ms` columns are rejected as errors.
- `t_mix_ms` / `delay_ms` are converted to seconds; unitless `t_mix > 10.0` triggers a visible parser warning.
- Empty intensity cells are allowed when that peak's status is `missing_below_noise`.
- When both `status` and per-peak `status_XX` are present, non-empty per-peak status takes precedence (with a warning).
- Residues are sorted numerically (`9` before `10`).

---

## 16.4 CLI Usage (`ferric zz-exchange`)

```bash
# Default product-only 2-state fit (JSON or human-readable text)
ferric zz-exchange fit --table intensities.csv --eta-mode ratio --json

# Fixed ratio with propagated uncertainty
ferric zz-exchange fit --table intensities.csv --eta-mode fixed-ratio --eta-ratio 0.82 --eta-ratio-sd 0.08

# TROSY 4-operator model (shared cross-relaxation recommended; --per-state is often underdetermined)
ferric zz-exchange fit --table trosy.csv --seq trosy --model trosy-4op --eta-mode fixed-ratio --eta-ratio 1.0

# Miloushev (2008) composite ratio X(T) (denom > 3 * sigma_denom cutoff)
ferric zz-exchange fit --table intensities.csv --model miloushev

# Global multi-residue homogeneity test (F-test + dAICc + dBIC side-by-side)
ferric zz-exchange global --table multi_res.csv --eta-mode ratio

# Temperature series (Arrhenius + Eyring with 2x2 covariance, chi2/dof, and corr(dH‡, dS‡))
# Accepts T_K / K / Kelvin or T_C / C / Celsius headers (auto-converts °C -> K)
ferric zz-exchange temperature --table rates_vs_T.csv

# Bimolecular k_on = k_app / [L] with uncertainty propagation
ferric zz-exchange kon --k-app 12.0 --k-app-err 0.6 --conc 1.5e-4 --conc-err 7.5e-6
```

Use `ferric zz-exchange fit-planes` to extract intensities directly from 2D plane series (`.ft2`, `.ucsf`, or Bruker `pdata`) with auto-suggested `AB`/`BA` links, `--model` (`two-state`, `trosy-4op`, `miloushev`), and optional `--ab` / `--ba` overrides. Coordinates outside spectrum bounds fail explicitly rather than clamping to the edge; mixing delays `> 10.0` trigger a unit warning.

---

## 16.5 Python, MCP & GUI Interfaces

- **Python (`ferric_nmr`):** `parse_zz_exchange_table`, `fit_zz_exchange`, `fit_zz_exchange_global`, `fit_zz_exchange_temperature` (with `temp_unit="K"`/`"C"` and `chi2_red`), and `convert_zz_exchange_kon` emit Python `UserWarning`s, return per-residue `errors` for partial failures, and surface `parser_warnings` plus `eta_assumption`.
- **MCP (`ferric mcp`):** `zz_exchange_fit` and `zz_exchange_global` accept inline `table_text` or sandboxed `path` (strictly rejecting unknown keys, wrong types, and conflicting inputs), returning per-residue `errors`, `parser_warnings`, and `eta_assumption` directly beside every fitted rate.
- **GUI (`ferric-gui`):** Open the `Dynamics → ZZ-Exchange` tab (or run *Analyze 15N ZZ-Exchange / z-Exchange / EXSY* from the Command Palette) for file-based or pasted intensity tables, residue selection, parser warning and stale-results banners, labeled build-up curves with residuals, dedicated upper-limit readouts, global fit rates alongside homogeneity metrics, and inline `eta_assumption` labels. When viewing intensity tables without loaded 2D planes, Linked Peaks is explicitly marked unavailable rather than showing placeholder chemical shifts; use `ferric zz-exchange fit-planes` for direct 2D plane extraction with editable `AB`/`BA` overrides.

---

## 16.6 Hard Cases & Diagnostics

- **Completely missing cross-peaks:** Both 2-state and TROSY 4-op fits route to upper-bound rate censoring (`UpperBoundCensoredOnly`, `params = None`, never `k = 0`).
- **Partially missing weak cross-peaks:** Marked `PartiallyCensoredFourCurve` with `ci_reliable = false`, one-sided upper-limit residuals, and an explicit left-censoring upward-bias warning.
- **Model mismatch & poor GOF:** Running `trosy`-tagged data through the 2-state model warns and sets `ci_reliable = false`. Both 2-state and TROSY 4-op fits flag `chi2/dof > 2.5` and inflate SEs by $\sqrt{\chi^2/\text{dof}}$.
- **Miloushev $X(T)$ lower bound on $D$ (`1A`, `V1`, `V2`):** When $D$ reaches its physical lower bound $2\sqrt{k_{AB} k_{BA}}$, `X(T)` does not constrain $D$ from above when $R_{1A} \neq R_{1B}$. FERRIC reports `D >= 2*sqrt(P_lo95)` (from the lower 95% profile bound on $P$) with `std_err = None`, `ci95_hi = None`, and `d_upper_95_s_inv = None` (never `± 0` or a misleading numeric upper limit). On interior fits, `ci95_lo` is clamped to `>= 2*sqrt(P_lo95)` while retaining the 2D profile-likelihood 95% interval ($\Delta\chi^2 = 3.8415$) for `product_rate_s2`.
- **Measurability window:** Flags `SlowLimit` ($k_{\text{ex}} T_{\max} < 0.1$) and `FastLimit` ($k_{\text{ex}} T_{\min} > 3.0$), using the AM–GM lower bound $2\sqrt{k_{AB} k_{BA}}$ in product-only mode.
