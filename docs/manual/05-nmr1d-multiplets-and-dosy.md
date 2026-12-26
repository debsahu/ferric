# Chapter 5: Analytical 1D Multiplets, Hoye J-Trees, qNMR & Pseudo-2D DOSY

Beyond macromolecular multidimensional assignment, FERRIC includes a complete clean-room analytical 1D NMR and diffusion studio (`nmr-core::nmr1d`, `multiplet`, `dosy`, `nmr-gpu::dosy_gpu`, `nmr-gui::stack1d_panel`, `dosy_panel`) tightly integrated with the **2D Chemical Structure Studio**.

> [!IMPORTANT] Validation Scope (Synthetic Forward-Model Self-Consistency)
> Quantitative accuracy numbers in this chapter (Voigt coalesced-shoulder deconvolution, roofed `AB`/`ABX` Hoye `J`-tree recovery, second-order signed-$J$ QM multiplet lineshape fitting via `nmr-core::qm_multiplet`, ISO GUM `qNMR` molar purity, and discrete `BIC` / Tikhonov `ILT` `DOSY` diffusivity recovery across `T14.1`–`T14.4` and `T30.1`–`T30.7`) are **synthetic forward-model self-consistency evaluations** (plus exact $2^N$ quantum spin-$1/2$ Hamiltonian cross-checks). **`0` real deposited raw small-molecule 1D `fid`s, wet-lab certified `qNMR` reference mixtures (`NIST`/`USP` CRMs), or experimental pseudo-2D `DOSY` `ser` datasets have been evaluated end-to-end yet**; external experimental repository validation is tracked openly under follow-ups **`F14`** and **`F16`**.

> [!TIP] Interactive Tours & HD Video (SYNTHETIC SHOWCASE · `F14`/`F16` Open)
> Explore **[Module 06: 1D Multiplets, qNMR & 2D Structures](tours/06_nmr1d_multiplet_qnmr_octet.html)** and **[Module 07: DOSY Diffusion & Rh Sizing](tours/07_dosy_diffusion.html)** (`60 fps` live parameter sliders + `1280×720` HD video; synthetic forward-model demonstrations), or browse **[All 8 Module Tours](tours/index.html)**.

---

## Multi-Nuclear 1D Referencing & Global Voigt Deconvolution

### Built-In Solvent Residual & Trace Impurity Lookup (`Fulmer 2010`)

`nmr-core::nmr1d` embeds the complete peer-reviewed ${}^{1}\text{H}$ and ${}^{13}\text{C}$ residual solvent multiplet ($2J_{\text{HD}}$ / $1J_{\text{CD}}$) and trace laboratory impurity table (Gottlieb et al. 1997; Fulmer et al. *Organometallics* 2010) across **10 deuterated solvents**:
- `CDCl3` (`7.26 ppm` ${}^{1}\text{H}$, `77.16 ppm` ${}^{13}\text{C}$ triplet), `DMSO-d6` (`2.50` / `39.52 ppm` septet), `D2O` (`4.79 ppm`), `CD3OD` (`3.31` / `49.00 ppm`), `CD3CN` (`1.94` / `1.32, 118.26 ppm`), `acetone-d6` (`2.05` / `29.84, 206.26 ppm`), `THF-d8`, `C6D6`, `CD2Cl2`, and `toluene-d8`.
- Automatically flags common residual trace solvents and laboratory contaminants (`H2O`/`HDO`, `TMS`, `DSS`, hydrocarbon grease, silicone grease, `EtOAc`, `Et2O`, `CH2Cl2`, acetone, `MeOH`, `EtOH`, `THF`, toluene, 1,4-dioxane, `DMF`) via `match_solvent_or_impurity_peaks_1d` so impurity singlets are never mistaken for analyte protons.

### Global Coupled-Cluster Pseudo-Voigt Deconvolution (`deconvolve_1d`)

Simple local-extremum peak picking fails when scalar-coupled multiplets overlap within `< 1.0 FWHM` or exhibit Lorentzian-Gaussian (`Voigt`) shimming tails. After 1D autophasing and Whittaker baseline flattening ([Chapter 2](02-custom-pulprog-and-dsp.md#analytical-1d-autophasing-whittaker-baseline-and-hsvd)), `deconvolve_1d` combines Morse topological prominence (`pick_peaks_1d`) and Ricker second-derivative shoulder seeding with analytical-Jacobian projected Levenberg–Marquardt optimization over coupled pseudo-Voigt lineshapes (Thompson, Cox & Hastings 1987):

$$V(\nu; \nu_0, A, \gamma, \eta) = A \left[\eta \frac{\gamma / \pi}{(\nu - \nu_0)^2 + \gamma^2} + (1 - \eta) \sqrt{\frac{\ln 2}{\pi}}\frac{1}{\gamma}\exp\!\left(-\ln 2 \frac{(\nu - \nu_0)^2}{\gamma^2}\right)\right], \qquad \eta \in [0, 1]$$

- Supports **`1H`**, **`13C{1H}`**, **`DEPT-90`**, signed **`DEPT-135`** ($\text{CH}/\text{CH}_3 > 0$, $\text{CH}_2 < 0$), **`19F`**, and **`31P`** spectra.
- Separates coalesced shoulders down to `0.65–0.72 × FWHM` with `< 2%` component area error and `< 0.15 Hz` centroid error.

---

## Region Integration & Recursive Hoye Multiplet `J`-Trees

### Quantitative Region Integration (`integrate_spectrum1d_regions`)

Each integral region supports three baseline modes (`None`, `Explicit { bias, slope }`, and automatic edge ordinary-least-squares `AutoLinearEdges`), optional deconvolved Voigt component area summation, interactive renormalization (`ReferenceRegion` to `1.00 H` / `2.00 H` / `3.00 H`, `TotalProtons`, or `ExplicitScale`), and exact quadrature + edge-OLS baseline noise variance propagation ($\sigma_I$) from spectral noise RMS.

### Recursive Multiplet Decomposition & Second-Order Roofing (`Hoye 1994, 2002`)

`nmr-core::multiplet` decomposes picked or Voigt-deconvolved multiplet clusters into scalar coupling constants $J_1 \ge J_2 \ge \dots$ (`Hz`, computed field-independently via $|\Delta\delta| \times \nu_0$) using recursive sub-multiplet stripping (Hoye, Hanson & Vyvyan *J. Org. Chem.* 1994; Hoye & Zhao *J. Org. Chem.* 2002):

1. **16 Canonical Multiplet Classes**: Classifies `s`, `br s`, `d`, `t`, `q`, `quint`, `sext`, `sept`, `dd`, `ddd`, `dt`, `td`, `dq`, `qd`, `tt`, and `m` (complex/higher-order fallback).
2. **Second-Order Roofing ("Leaning") Correction**: When coupled nuclei share nearby chemical shifts ($\Delta\nu / J \sim 2.5\text{–}8.0$), inner lines intensify by $1 + \sin 2\theta$ while outer lines weaken by $1 - \sin 2\theta$ ($\tan 2\theta = J / \Delta\nu$; Pople, Schneider & Bernstein 1959). `analyze_multiplet_peaks` optimizes roofing angle $\theta$, Rayleigh linewidth coalescence, and multi-Lorentzian cross-talk simultaneously, recovering $|J|$ within **`< 0.20 Hz`** even on strongly roofed `AB`, `ABX`, `A2X`, and `A3X` spin systems ($\Delta\nu / J = 2.5..3.2$).
3. **Closed-Form `AB` Quartet Solver & Exact $2^N$ Quantum Hamiltonian Validator**: Includes `solve_ab_quartet` ($\Delta\nu_{AB} = \sqrt{(\nu_1 - \nu_4)(\nu_2 - \nu_3)}$, $|J_{AB}| = |\nu_1 - \nu_2|$) and an exact $2^N \times 2^N$ secular spin-$1/2$ density-matrix / Hamiltonian eigensolver (`simulate_exact_spin_half_multiplet` for `1..=8` spins) to verify second-order line positions and intensities.

### General $N$-Spin Signed-$J$ Quantum-Mechanical Multiplet Fitter (`nmr-core::qm_multiplet`, `ferric nmr1d qm-fit`)

When strong second-order coupling ($\Delta\nu / |J| \lesssim 4$) splits lines asymmetrically or bends multiplet roofs beyond first-order Hoye trees, `nmr-core::qm_multiplet` (`simulate_qm_transitions`, `evaluate_qm_spectrum`, `fit_qm_multiplet`) fits exact $2^N$ quantum-mechanical lineshapes directly against observed 1D regions for `1..=10` coupled spin-$1/2$ nuclei (`MAX_QM_SPINS = 10`):

1. **$M_z$-Blocked Hamiltonian & Pure-Rust Householder + QL Eigensolver**: Computational basis states partition into spin-up blocks $k = 0 \dots N$ (largest block $\binom{10}{5} = 252$ at $N = 10$), diagonalized deterministically via `symmetric_eigen_householder_ql` (Pople, Schneider & Bernstein 1959; Wilkinson 1965). Transition intensities satisfy $\sum I = N_{\text{active}}$. Marking a different-isotope heteronucleus `"active": false` models it purely secularly ($\pm J/4$ $I_z S_z$ splittings only, zero flip-flop mixing, excluded from observe-nucleus shift fitting); homonuclear spins inside or near the window must remain `"active": true`.
2. **Golub-Pereyra VarPro + Levenberg-Marquardt & Relative Sign Identifiability ($\Delta\chi^2$)**: `fit_qm_multiplet` evaluates area-coherent pseudo-Voigt profiles (`fwhm_hz`, Gaussian mixing fraction `gaussian_fraction` $\in [0, 1]$), projects linear `scale`, `baseline_offset`, and `baseline_slope` analytically via $3\times 3$ normal equations, and refines active shifts $\delta_i$ and signed couplings $J_{ij}$ via damped Levenberg-Marquardt (Castellano & Bothner-By 1964; Golub & Pereyra 1973). Because an isolated spin-1/2 NMR lineshape is invariant under simultaneous inversion of all $J_{ij} \to -J_{ij}$, 1D fitting determines **relative** coupling signs (`GaugeRelative`) up to a global sign convention (e.g., positive vicinal ${}^3J > 0$), rather than absolute signs, and reports each coupling's identifiability via sign-flipped constrained refit $\Delta\chi^2$ (`coupling_sign_status`: `Determined`, `GaugeRelative`, or `Undetermined` for $|J|$-only terms such as `J_AB` in passive-`X` `ABX` or two-spin `AB` doublets) alongside an explicit `sign_convention_note`. Enabling `--try-sign-flips` (default on $N \ge 3$ systems) automatically probes single- and pairwise-coupling sign reversals so relative signs of negative geminal ${}^2J$ (`-7.76`, `-12.4`, `-16.2 Hz`) and negative long-range ${}^4J$ (`-0.30 Hz`) are recovered cleanly even when initialized with wrong signs.
3. **JSON/TSV Inputs & Outputs (`ferric nmr1d qm-fit`)**:
   - **Spectrum input (`--in`)**: Accepts frequency-domain 1D TSV/CSV (`ppm\treal`, optional `# obs_mhz=<MHz>` header), `Spectrum1D` / `TimeDomain1D` JSON, simplified `{"ppm_grid": [...], "observed": [...], "field_mhz": ...}` JSON (optionally embedding `spin_system`), `JCAMP-DX`, `.jdf`, or Bruker `pdata` (`--region <hi:lo>` crops a multiplet window from a full spectrum).
   - **Spin-system input (`--spin-system`)**: Accepts a `QmSpinSystem` JSON (`spins`: `[{"label", "shift_ppm", "active"}]`, `couplings`: `[{"spin_i", "spin_j", "j_hz"}]`, optional `field_mhz`) or a bundled JSON object with optional `lineshape`, `fit_config`, and `region`. For out-of-window passive heteronuclei (`"active": false`), pass `--fix-shifts` so LM optimizes signed couplings without perturbing the unobserved heteronuclear shift.
   - **Outputs & Warning / Exit-Code Policy**: `--out <fitted.tsv>` writes a 4-column TSV (`ppm`, `observed`, `fitted`, `residual`, where `residual = fitted - observed`) with `#` metadata headers (`r_squared`, `rms_residual`, per-spin shifts + 2-significant-figure SEs, `(fixed)` for passive spins, or `n.i.` when rank-deficient, and unsigned `|J|` or signed `j_hz` depending on sign identifiability); `--json-out <fit.json>` writes the complete `QmFitCliReport` JSON (`fitted_system`, `lineshape`, `transitions`, `param_std_errors`, `r_squared`, `rms_residual`, `normalized_rms`, `iterations`, `converged`, `stop_reason`, `sign_flips_tested`, `warnings`, `sign_statuses_reliable`). Parameter standard errors use accepted-point Householder-QL eigendecomposition so unidentifiable eigenvalues display `n.i.` rather than zero. Whenever initial parameters are clamped (e.g., `|J| > j_bound`), iterations stall (`stalled`) or exhaust `max_iters` without convergence (marking `sign_statuses_reliable: false`), `R^2 < 0.9`, or any coupling hits `j_bound`, prominent `WARNING:` messages are emitted to `stderr` and `warnings`; default runs exit `0` unless `--strict` is passed (which fails closed with a non-zero exit code). `ferric nmr1d qm-fit --help` prints only `qm-fit` options.

```json
{
  "spins": [
    { "label": "Ha", "shift_ppm": 4.185, "active": true },
    { "label": "Hb", "shift_ppm": 4.107, "active": true },
    { "label": "Hc", "shift_ppm": 4.040, "active": true }
  ],
  "couplings": [
    { "spin_i": 0, "spin_j": 1, "j_hz": 11.20 },
    { "spin_i": 0, "spin_j": 2, "j_hz": 7.30 },
    { "spin_i": 1, "spin_j": 2, "j_hz": 9.60 }
  ],
  "field_mhz": 400.0
}
```

---

## Publication Journal Export & 2D Structure Linking

### Lossless `ACS`, `JOC`, `RSC` & `Nature` Formatter & Parser

`format_journal_nmr_report` and `parse_journal_nmr_report` generate (and losslessly round-trip parse) ready-to-publish experimental paragraphs across **4 journal house styles** (`ACS`, `JOC`, `RSC`, `Nature`) and **3 text encodings** (`Unicode`, `Ascii`, `Latex`), including decoupled `{1H}` headers and negative `19F`/`31P` shifts:

```text
¹H NMR (600 MHz, CDCl₃) δ 7.98 (dd, J = 7.9, 1.7 Hz, 1H), 7.56 (ddd, J = 8.1, 7.4, 1.7 Hz, 1H), 7.31 (td, J = 7.6, 1.2 Hz, 1H), 7.12 (dd, J = 8.1, 1.2 Hz, 1H), 2.35 (s, 3H).
```

### Bidirectional 2D Structure ↔ Multiplet Assignment

Multiplet regions link directly to 0-based internal atom indices, 1-based `MOL`/`SDF` V2000 atom numbers, and `SMILES` `[atom:map]` tags (`MultipletAssignmentTable`, `auto_assign_1h_multiplets`, `chem_assign`):
- Hovering a multiplet in `ferric-gui` illuminates matching symmetry-equivalent atoms with color-coded `RenderScene` halos on the 2D chemical drawing (and vice versa).
- Both the 2D Chemical Structure Studio (`chem_canvas_solvent_combo`) and the 1D Stack (`stack1d_predict_solvent_combo`) expose explicit solvent selectors (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`, `Unreported`); changing the solvent clears stale assignments, refreshes live predictions, and propagates into `JCAMP-DX` export.
- `chem_assign` passes calibrated per-signal `sd_ppm` into a heteroscedastic Student-$t$ ($\nu = 5$) matching cost with `2 * ln(sigma / sigma_floor)` normalization so uncertain peaks never undercut tightly predicted resonances.
- Round-trips cleanly via `SDF` `<NMR_ASSIGNMENT>` property tags and structured `TSV`.

### Small-Molecule ${}^{1}\text{H}$/${}^{13}\text{C}$ Shift Prediction (`FERRIC_NMRGNN_V2 + HOSE + Additivity`, Atom-/Bond-Line Order-Invariant Round 3)

For 2D structure 1D spectrum synthesis and atom-assignment (`nmr-core::chem_analyt::nmr_predict`, `nmr_gnn`, `docs/specs/22-small-molecule-nmr-prediction.md`), FERRIC combines three clean-room `MIT` shift engines (`NmrPredictorMode::Ensemble`, selectable via `ferric chem --predictor ensemble|gnn|hose|additivity`) — the pure-Rust GNN (`nmr_gnn`), pruned NMRShiftDB2 HOSE lookup table, and Ridge-fitted empirical additivity model in `chem_analyt` — and records exact provenance on every `NmrSignal` via `ShiftSource`:

1. **Atom-/Bond-Line Order-Invariant Quantized Edge-Gated `FERRIC_NMRGNN_V2` Ensemble (`nmr_gnn_v2.bin`, `5,429,070 B`, SHA-256 `a7907981e6b31c1ee4391217b4162311d43a65b50bf4f8ea9437c7f9f18c4d80`)**: Heterogeneous `K = 8` ensemble (`4x Arm2 + 4x CompactVN_r32`) with `L = 7` residual edge-gated layers (`hidden_dim D = 136`, `edge_dim E = 48`), `108`-dim node features (canonical aromaticity, CIP `(E)/(Z)` geometry, all-shortest-cycles ring flags, `X-H`/`C-H` sub-classes, BFS intramolecular H-bond chelate motifs, and topological distances), `18`-dim directed edge features, `7`-dim canonical solvent one-hot + 5-dim solvent physics conditioning (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`, `Other`), multi-scale Jumping Knowledge, shared dual heads, and a dedicated `X-H` residual head. Warm-started from `v0.19.4` base trunks (Stage 1 DFT-pretrained on `QM9-NMR`, `CC-BY-4.0`, NOMAD `10.17172/NOMAD/2021.10.16-1`, `126,902` `mPW1PW91/6-311+G(2d,p)` records over `C/H/O/N/F`, `<= 9` heavy atoms) on gold `NMRShiftDB2` (`CC0`, `33,687` records) + firewalled `NMRexp` (`CC-BY-4.0`, DOI `10.5281/zenodo.17296666`) teacher-generated Hungarian pseudo-labels (`197,553` `13C` / `1.26M` atom labels; `162,767` `1H` / `465k` non-labile `C-H` labels). Selected FP32 checkpoints came from epochs 7–9 and are post-training-quantized (PTQ) to int8 (**not** QAT), with clean 17-key `M6_alea_epi_hose_scaf_ens` Student-$t(\nu = 5)$ calibration fitted on `3,482` `inner_val_non_pep` records (`96` `InChIKey-14` / `112` records overlapping `NMRexp` excluded). Combined embedded footprint with `nmr_hose_v2.onmr` (`2,003,464 B`) and gold-only `nmr_train_scaffolds_v2.bin` (`59,872 B`) is `7,492,406 B` (`7.15 MiB` / `7.49 MB` ≤ `8.0 MB`).
   - **`v0.22.2` + `S2` HOSE disagreement guard vs `v0.19.4` on `Holdout C` (`250` mols, `0` `InChIKey-14` overlap with either training set; 4,000-resample paired bootstrap 95% CIs):** `gnn` `13C` `1.8465 → 1.8294 ppm` (`[-0.0253, -0.0086]`, sig.), `gnn` `1H` `0.1696 → 0.1657 ppm` (`[-0.0050, -0.0027]`, sig.). In default `ensemble` mode with the `S2` guard enabled on the embedded HOSE table: `13C` `1.8622 → 1.8340 ppm` vs unguarded `v0.22.2` (`Δ = -0.0282`, 95% CI `[-0.0687, -0.0012]`; RMSE `3.5982 → 3.3128 ppm`; `1.8717 → 1.8340` vs `v0.19.4`) and `1H` `0.1671 → 0.1670 ppm` (`Δ = -0.00005`, `[-0.00036, +0.00026]`, not sig.; `0.1706 → 0.1670` vs `v0.19.4`). On the `87` molecules whose generic Bemis–Murcko scaffold is absent from **both** gold and `NMRexp` training: `gnn` `13C` `2.1741 → 2.1599` (`[-0.0277, -0.0001]`), `gnn` `1H` `0.2144 → 0.2121` (`[-0.0043, -0.0004]`), `ensemble` `13C` `2.1646 → 2.1631` vs unguarded `v0.22.2` (`[-0.0049, +0.0010]`, not sig.; `2.1741` in `v0.19.4`), `ensemble` `1H` `0.2131 → 0.2130` (`[-0.0008, +0.0005]`, not sig.; `0.2152` in `v0.19.4`). Note: `Holdout C` was previously evaluated once under `v0.19.4` pre-registration; `nmr_train_scaffolds_v2.bin` covers gold training scaffolds only.
   - **`S2` HOSE-vs-GNN disagreement guard (embedded table only; user `--hose-table` exempt):** Tuned strictly on `inner_val_clean` (`3,482` non-peptide `NMRShiftDB2` records excluding the `96` `NMRexp`-overlap keys; reproducible via `scripts/tune_s2_hose_guard.py`) using redescending Student-$t$ / Cauchy M-estimation (Huber 1964; Lange, Little & Taylor 1989) on $z = |\mu_{\text{gnn}} - \mu_{\text{hose}}| / \sqrt{\sigma_g^2 + \sigma_{h,\text{eff}}^2}$: exact Spec 26 §3.1 fusion for $z \le 1.0$, $C^1$-smooth precision downweighting $w_{\text{rob}} = 1 / (1 + (z - 1)^2)$ on HOSE for $1.0 < z \le 4.0$, and a discrete fallback to `ShiftSource::Gnn` for $z > 4.0$ or non-finite $z$ (0.75 ppm median step, up to 1.77 ppm on the 4 rejected ${}^{13}\text{C}$ dev atoms; fixes `C=CC/N=C(\C)c1ccccc1` imine `CH3` from `41.7 ppm` / `25.0 SD` / `ensemble` to `16.2 ppm` / `1.4 SD` / `gnn`). **User-supplied `--hose-table` libraries are explicitly exempt** and preserve exact unguarded Spec 26 §3.1 fusion (including disagreement-inflated SD) so measured in-house shifts are never silently discarded. **Limitations:** (a) only `4` ${}^{13}\text{C}$ and `1` ${}^{1}\text{H}$ fused atoms on `inner_val_clean` exceed $z = 4.0$, so the rejection cutoff is lightly constrained by data; (b) `87.8%` of the `Holdout C` ${}^{13}\text{C}$ MAE gain comes from two atoms (`PMC12565720_2f` atom 18: `−82.40 ppm`; `PMC13567447_1` atom 23: `−50.55 ppm`), and without them the gain is `−0.0034 ppm`; (c) rejected atoms revert to GNN SD and can be overconfident on rare hard outliers (e.g., `Holdout C` `PMC13608081_4` atom 1: true `82.7`, GNN `71.3 ± 1.38`; `PMC13567447_2` atom 28 ${}^{1}\text{H}$: true `5.80`, GNN `6.89 ± 0.145` vs previous `6.59 ± 0.55`); (d) the three ${}^{1}\text{H}$ `inner_val_clean` atoms with $z \in [3.0, 3.5)$ degrade under downweighting (`MAE 0.334 → 0.512 ppm`, HOSE closer at `0.193` vs GNN `0.620`; too few atoms to retune on).
   - *Note:* The historical `v0.19.0` benchmark table below (`V0190-SYNC`) is preserved for longitudinal comparison against earlier releases.
2. **Embedded Pruned `ONMR v2` HOSE Table (`nmr_hose_v2.onmr`, `2,003,464 B`, SHA-256 `8fffbf01f3e7f9980604dbfacf7c96c2677f7651780104e1c04a6e2a6a09c5b8`) vs Local Full Tables**: Embedded default covers gold train-only high-specificity spheres `4..=6` with `count >= 2` (`122,171` ${}^{13}\text{C}$, `41,408` ${}^{1}\text{H}$, `26,854` solvent ${}^{13}\text{C}$, `9,911` solvent ${}^{1}\text{H}$ entries; `200,344` total), canonicalizing input solvents before lookup. Combined with `nmr_gnn_v2.bin` (`5,429,070 B`) and gold-only `nmr_train_scaffolds_v2.bin` (`59,872 B`, SHA-256 `c7b3fe1b52ca78c4...`, `7,482` cyclic scaffold hashes), the total embedded ${}^{1}\text{H}$/${}^{13}\text{C}$ footprint is **`7,492,406 B`** (`7.15 MiB` / `7.49 MB` ≤ `8.0 MB` cap). Users with a local experimental SDF can build an optional full `spheres 0..=6` `ONMR v2` table via `ferric chem --build-hose` and supply it with `--hose-table`.
3. **OOF-Tuned Empirical-Bayes Fusion & Additivity Fallback**: Fusion hyperparameters were tuned via 3-fold `R2_DEV` OOF CV (strictly excluding all `7,870` Round-1 test `InChIKey-14`s) and frozen prior to Step C (`min_level = 4`, `min_count = 2`, `nu0 = 2.0`, `sigma_floor = 0.70 ppm` ${}^{13}\text{C}$ / `0.05 ppm` ${}^{1}\text{H}$, `prefer_solv_ge3` ${}^{13}\text{C}$, `prefer_solv_ge2` ${}^{1}\text{H}$, `solv_matched_only` X-H gate, and disagreement variance inflation `+ w_g * w_h * (mu_gnn - mu_hose)^2`). Metal-containing or out-of-domain components bypass the GNN cleanly to `HOSE` (`ShiftSource::Hose`) or literature-initialized empirical additivity tuned on `R2_DEV` (`ShiftSource::Additivity`, marked `[fallback: additivity]` in CLI output). Shipped clean 17-key `M6_alea_epi_hose_scaf_ens` Student-$t(\nu = 5)$ calibration parameters (fitted on `3,482` clean `inner_val_non_pep` records): ${}^{13}\text{C}$ `s_al = 0.9487`, `s_ep = 1.2103`, `s_hose_hit = 0.9641`, `s_novel = 1.1362`, `disagree_scale = 1.9220`; ${}^{1}\text{H}$ `C-H` `s_al = 0.9479`, `s_ep = 1.5157`, `s_hose_hit = 1.1445`, `s_novel = 1.2221`, `disagree_scale = 0.8498`; ${}^{1}\text{H}$ `X-H` `s_al = 2.5186`, `s_ep = 3.0080`, `s_novel = 0.8876`.

<!-- V0190-SYNC:BEGIN manual05_small_mol_table -->
| Benchmark Cohort & Provenance Label (Unused in R3 Tuning) | Unique `ik14` (`13C` / `1H`) | ${}^{13}\text{C}$ MAE [95% CI] / RMSE [95% CI] | `All-1H` MAE [95% CI] / RMSE [95% CI] | `1H C-H` / `X-H` MAE & `Additivity` `13C` | Gate Verdicts & `1σ`/`2σ` Coverage |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`InChIKey-14` full (`4,427` recs, previously viewed)** | `4,131` (`3,224` / `1,569`) | `1.0781` `[1.0429, 1.1132]` / `2.1536` `[1.9265, 2.4886]` | `0.1853` `[0.1768, 0.1943]` / `0.4223` `[0.3912, 0.4524]` | `C-H 0.1464` / `X-H 0.8801`; `Add 3.7827` `[3.7076, 3.8635]` | `13C` **PASS**, `All-1H` **MISS**, `Add 13C` **PASS** *(CI crosses 3.80)*; `13C 63.0%/86.1%`, `1H 63.0%/85.1%` |
| **Murcko `Scaffold` (`4,393` recs, previously viewed, unshipped V2)** | `4,134` (`2,957` / `1,614`) | `1.3902` `[1.3531, 1.4268]` / `2.4308` `[2.3275, 2.5457]` | `0.2312` `[0.2198, 0.2433]` / `0.5103` `[0.4505, 0.5830]` | `C-H 0.1928` / `X-H 1.1280`; `Add 3.9840` `[3.9066, 4.0601]` | `Add 13C` **MISS** vs `3.80`; `13C 62.8%/86.7%`, `1H 62.2%/84.8%` |
| **`ZERO_LEAKAGE_SHARED_TEST` (`pre3D` / `regen3D`, previously viewed)** | `1,528` (`1,169` / `572`) | `1.2873` / `2.3177` *(vs `NMRNet` `pre3D` `1.2670/2.2939`, `regen3D` `1.2802/2.3253`)* | `0.2069` / `0.4363` *(vs `NMRNet` `pre3D` `0.2036/0.4139`, `regen3D` `0.2052/0.4180`)* | `C-H 0.1752` / `X-H 0.9640`; `pre3D` `boot_win_frac = 0.136` (`13C`), `0.219` (`1H`) | `13C 61.3%/85.2%`, `1H 60.8%/83.1%`; mixes shipped `ik14` + unshipped `scaffold` V2 |
| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`Organic`, `0` metals, `41` mols, previously viewed; NMRNet not overlap-free)** | `40` (`24` / `27`) | `1.4255` `[1.1529, 1.7891]` / `3.0995` `[2.0924, 4.5886]` *(vs `NMRNet` `1.2923`, `13C` unchanged)* | `0.2831` `[0.2312, 0.3456]` / `0.5091` `[0.3672, 0.6547]` *(vs `NMRNet` `0.1669`)* | `C-H 0.2437` / `X-H 1.7629`; `Add 4.0444` `[3.6738, 4.4934]` | `13C` **MISS** (RMSE), `All-1H` **MISS**, `Add 13C` **MISS**; `13C 56.1%/81.6%`, `1H 47.1%/75.1%`; `5` `ik14` in NMRNet train |
| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`Full incl. OM`, `101` mols, previously viewed; NMRNet not overlap-free)** | `99` (`45` / `67`) | `2.3555` `[1.8289, 3.1342]` / `5.9081` `[3.8414, 8.5514]` *(vs `NMRNet` `1.6127`, `13C` unchanged)* | `0.3161` `[0.2690, 0.3804]` / `0.5431` `[0.4404, 0.6703]` *(vs `NMRNet` `0.1837`)* | `C-H 0.2846` / `X-H 1.6959`; `Add 4.5356` `[4.0512, 5.1450]` | `13C` **MISS**, `All-1H` **MISS**, `Add 13C` **MISS**; `13C 53.4%/77.4%`, `1H 47.1%/73.9%`; `8` `ik14` in NMRNet train |
| **`NEW_2024_EXTERNAL_NMRNET_TEST` (post-hoc NMRNet overlap-removed sensitivity)** | `22` org (`719` `1H`) / `59` full+OM (`882` `1H`) | `13C` unchanged (`0` overlapping scored `13C`) | Org `0.2993 / 0.5345` *(vs `NMRNet` `0.1770 / 0.3153`)*; Full+OM `0.3317 / 0.5665` *(vs `0.1945 / 0.3439`)* | `0` FERRIC overlap; `0` full InChIKeys overlap; saved predictions (no CIs) | `All-1H` still **MISS**; overlap does not explain gap to NMRNet |
| **`new_2024_external.sdf` (`1,467` recs; first scored in Round 3; not pre-specified; now viewed; FERRIC only; `1,139/1,423` in NMRNet train)** | `183` org / `453` full (`93`/`136` org; `233`/`300` full) | `1.2755 / 2.3465` org; `2.7012 / 6.3211` full | `0.2498 / 0.4140` org (`3,993` paired; CLI parent `0.2519/0.4165`); `0.2874 / 0.4914` full | `Add 13C`: `3.8089` org (**MISS**); `4.6738` full (**MISS**) | Org `13C` **PASS**, Org `All-1H` **MISS**; Full `13C` **MISS**, Full `All-1H` **MISS**; `1H 49.5%/75.9%` org |
<!-- V0190-SYNC:END manual05_small_mol_table -->

> [!NOTE] Cohort Provenance, Pre-Registered Gates, NMRNet Caveats & Step C History
> - **Cohort Provenance**: `InChIKey-14`, `Scaffold` (`0 train/test, 0 train/val, 0 val/test` on R1 keys; `0 train/test, 2 train/val, 0 val/test` on R3 canonical keys), `ZERO_LEAKAGE_SHARED_TEST`, and `NEW_2024_EXTERNAL_NMRNET_TEST` (`99` `ik14`; `0` FERRIC overlap, **not overlap-free** for NMRNet: `13/297` candidates, `8/99` scored, `5/40` organic in NMRNet train by `InChIKey-14`, `0` full InChIKey) are **previously viewed** (Round 1 / Round 2) and were NOT used for Round-3 hyperparameter tuning, sigma scaling, or model selection. The larger `1,467`-record `new_2024_external.sdf` sweep is **`first scored in Round 3; not pre-specified; now viewed; FERRIC only`** (`0` FERRIC overlap; `1,139 / 1,423` unique `ik14` appear in NMRNet training data; keep the `99`-`ik14` cohort for the 2024 comparison alongside its overlap-removed post-hoc 1H sensitivity). Step C chronology (model commit `3db8a88` and binary preceded all runs; Attempt 0 scored Cohort 1 + scaffold `v0.18.0` then failed at scaffold additivity; manifest rewritten `e43ee95d...` -> `1a6f7ccc...` -> `d57fb7b9...`; Attempt 0 & Run 1 overwritten; `81,333`-byte evaluator used for Run 2 only; `20:01:54` `cisd3` cargo-test ignored-test flag edit) is documented in Spec 22 Section 6 and `R3_FREEZE_MANIFEST_CORRECTION_20261130_R5.json` (`64899d67...`, superseding `a1c12868...`).
> - **Gate Status**: On `InChIKey-14`, ${}^{13}\text{C}$ (`1.0781 / 2.1536 ppm`) passes `<= 1.45 / 2.80 ppm`, while `All-1H` (`0.1853 / 0.4223 ppm`) misses `<= 0.18 / 0.30 ppm` (`T24.3` remains open `[ ]`) due to labile `X-H` scatter (`0.8801 / 1.4422 ppm`; `1H C-H` is `0.1464 / 0.2684`). `Additivity` ${}^{13}\text{C}$ point estimate is `3.7827 ppm` on `InChIKey-14` (95% CI `[3.7076, 3.8635]`, upper CI overlaps `3.80 ppm`), misses on `Scaffold` (`3.9840 ppm`) and `NEW_2024_EXTERNAL_NMRNET_TEST` (`4.0444` organic / `4.5356` all), so `T24.1` remains open `[ ]`.
> - **2024 External Zero-Metal Reality Check (`NEW_2024_EXTERNAL_NMRNET_TEST`)**: On the `40` `ik14` (`41` molecules) `organic_chem_eval_subset` with **0 metals**, FERRIC still misses the `All-1H` gate (`0.2831 / 0.5091 ppm` vs `<= 0.18 / 0.30`, `1H C-H` `0.2437 / 0.3551 ppm`, `1H 1σ/2σ = 47.1% / 75.1%`) and the `13C RMSE` gate (`3.0995` vs `<= 2.80 ppm`), and in post-hoc overlap-removed sensitivity (`22` structures / `719` atoms, `13C` unchanged) FERRIC `0.2993 / 0.5345` vs `NMRNet` `0.1770 / 0.3153` (`59` / `882` full+OM: `0.3317 / 0.5665` vs `0.1945 / 0.3439`); organometallics only explain the additional `13C` additivity-fallback drop (`2.3555 / 5.9081 ppm` on the full `99`-`ik14` cohort), not the organic `1H` gap, and NMRNet overlap does not explain the gap to NMRNet.
> - **NMRNet Comparison Caveats**: (a) Both `pre3D` (bundled 3D conformers) and `regen3D` (RDKit MMFF94 regenerated 3D from SMILES, matching end-to-end SMILES-to-shift inference) are reported at identical `ms/mol` setups (`4.73 ms/mol` FERRIC vs `17.00 ms/mol` NMRNet `pre3D` / `23.22 ms/mol` NMRNet `regen3D` incl. 3D conformer gen). (b) On `InChIKey-14` / `Scaffold` subsets, FERRIC's shipped model is `InChIKey-14`, whereas the `Scaffold`-split V2 model (`weights` not bundled in default binary) is an unshipped diagnostic comparison. (c) Upstream NMRNet `checkpoint_best.pt` (`weights_19142375`) uses `split_mode=cross_valid`, `nfolds=5`, `fold=0`, `cv_seed=42`, `best_checkpoint_metric=valid_rmse` on `train.lmdb` (per-epoch upstream training logs are not bundled in the Zenodo release). Bootstrap comparisons report `boot_win_frac` (paired bootstrap win fraction, not a classical null p-value). (d) The original `overlap_audit.json` name `'unseen by both'` for the `297` candidates is wrong because it excluded only FERRIC's training data; `ZERO_LEAKAGE_SHARED_TEST` excludes both and is unaffected, and future holdouts/NMRNet comparisons will use the corrected dual-exclusion filter.
> - **2D Graph, Uncertainty Scale & Per-Atom Familiarity Check**: `NmrGraphFeatures` encodes 2D topology and CIP `(E)/(Z)` geometry without 3D conformers, so diastereotopic $\text{CH}_2$ protons share one node. Labile `OH`/`NH`/`SH` shifts vary with concentration, pH, and trace water. Reported `±σ` (`sd_ppm`) is a Student-$t(\nu = 5)$ scale parameter whose empirical `2σ` coverage (`~85%–87%`) is narrower than a Gaussian `95%` interval. For unseen or low-support local bond environments, the per-atom familiarity check (`nmr-core::chem_analyt::familiarity`, lazy-loaded on `wasm32`) widens `sd_ppm` without altering `shift_ppm`, emits a plain-English warning, and never labels flagged atoms as calibrated — see [Chapter 14 §8](14-structure-elucidation-and-heteronuclei.md).

---

## NIST-Traceable Internal-Standard `qNMR` Purity

Quantitative ${}^{1}\text{H}$ NMR (`qNMR`) determines absolute analyte mass-fraction purity $P_x$ without analyte-specific calibration curves because integrated ${}^{1}\text{H}$ peak area is strictly proportional to molar spin count under full longitudinal relaxation (Malz & Jancke 2005; Pauli et al. *J. Med. Chem.* 2014):

$$P_x = \frac{I_x}{I_{\text{std}}} \cdot \frac{N_{\text{std}}}{N_x} \cdot \frac{\text{MW}_x}{\text{MW}_{\text{std}}} \cdot \frac{m_{\text{std}}}{m_x} \cdot P_{\text{std}}$$

`nmr-core::multiplet` (`calculate_qnmr_purity`, `calculate_qnmr_replicates`) provides:
- **Built-in NIST/USP Certified Reference Standards (`qnmr_certified_standards`)**: Dimethyl sulfone (`DMSO2`), Maleic acid (`MA`), `1,3,5`-Trimethoxybenzene (`TMB`), Dimethyl terephthalate (`DMT`), Benzoic acid (`BA`), and `3,5`-Dinitrobenzoic acid (`DNBA`).
- **ISO GUM Uncertainty Propagation**: Propagates integral noise ($\sigma_{I_x}, \sigma_{I_{\text{std}}}$), microbalance weighing uncertainties ($\sigma_{m_x}, \sigma_{m_{\text{std}}}$), molecular-weight uncertainties, and certified reference purity uncertainty ($\sigma_{P_{\text{std}}}$) into combined standard uncertainty $u_c(P_x)$, expanded uncertainty $U_{k=2} = 2 u_c(P_x)$ (`95%` coverage), molar concentration (`mol/L` & `mM`), and multi-tube replicate `%RSD`.
- **$5 T_1$ Longitudinal Relaxation Guard**: Audits acquisition recycle delay $d_1 + t_{\text{aq}}$ against $5 \max(T_{1,x}, T_{1,\text{std}})$ and computes the analytical Ernst steady-state saturation bias (Ernst & Anderson 1966), emitting an explicit quantitative warning whenever incomplete relaxation could bias $I_x / I_{\text{std}}$.

---

## 4-Mode Multi-Spectrum 1D Comparison & Kinetics Studio

The interactive **`📚 1D Stack & Kinetics`** panel (`nmr-gui::stack1d_panel`, native desktop & `wasm32`) compares $N$ 1D spectra (`1H`/`13C`/`DEPT-90`/`DEPT-135` editing suites, reaction-kinetics time courses, pH/temperature arrays, ligand `STD`/`WaterLOGSY` screens, batch QC, or experimental vs structure-predicted 1D) at `>= 60 fps` (`32 × 64k` points via min/max level-of-detail decimation):

1. **Superimposed Overlay**: Direct pixel-aligned comparison with per-trace color, vertical scale, and opacity controls.
2. **Tilted / Vertical Stack**: Publication staggered stacks with continuous vertical offset and horizontal oblique shear angle.
3. **Scaled Difference / Residual Trace**: Live subtraction $D_i(\delta) = S_i(\delta) - \alpha S_{\text{ref}}(\delta)$ highlighting subtle impurity appearance, `STD` saturation differences, or reaction intermediates.
4. **Pseudo-2D Waterfall / Heatmap**: Color-mapped $(\delta \times \text{trace index / time})$ intensity matrix for large kinetic or titration arrays.

Includes **interval FFT cross-correlation peak alignment** (`align_traces_interval_fft`; Savorani, Tomasi & Engelsen 2010) to remove small pH/temperature peak drift prior to difference or arrayed integral kinetics export (`TSV`, `SVG`, `PNG`).

### Unified 3-Zone Small-Molecule Workbench, Evidence Graph & Clickable Dossier (`v0.20.0`)

For small-molecule structure elucidation in `ferric-gui` (`chem_canvas`, `stack1d_panel`), FERRIC links interactive 2D chemical sketching, live shift prediction, QM multiplet refinement, cross-spectrum evidence auditing, and self-contained reporting into one local workflow (`docs/specs/24-small-molecule-qm-fitting-and-workbench.md`):

1. **Effortless 2D Sketch-to-Predict (`chem_canvas`)**: Assign heteroatoms with single keystrokes (`C`, `N`, `O`, `S`, `P`, `F`, `L` Cl, `B` Br, `I`), drop template rings (benzene, cyclohexane, cyclopentane, pyridine) or valence-checked outward functional-group sprouts (`OH`, `OMe`, `NH2`, `CO2H`, `CF3`, `CN`), toggle bonds via pointer dragging, paste `SMILES`/`MOL`/`SDF` in the `CloseOnClickOutside` `Quick Sketch` popup (`Enter` to apply), and trigger `< 10 ms` debounced `GNN + HOSE` ${}^{1}\text{H}$/${}^{13}\text{C}$ predictions (`wasm32`-safe monotonic clock).
2. **Unified 3-Zone Studio (`stack1d_panel`)**: Opens directly in `Workbench` (`Workbench | 2D Sketcher | DOSY`) with a clickable high-contrast 4-step strip (`1. Draw -> 2. Predict -> 3. Fit -> 4. Export`), grouped `View | Select | Export | More` toolbar, and unified sketcher+spectral undo readout:
   - **Zone 1 (Main 1D Canvas)**: Overlay distinct `Measured` (solid), `Fitted` (thin coral-rose), `Residual`, and `Predicted` (dashed teal) traces with an inline corner legend, zero-collision labels avoiding integral curves and lasso captions, inline toolbar region-lasso chip, and auto-dismissing overlay export toast.
   - **Zone 2 (Right Inspector)**: Fit-to-view 2D structure with bidirectional atom <-> 1D peak <-> 2D `HSQC` highlight rings (`1/2/5` nice-number ¹H/¹³C ticks and auto-fitted range), provisional diagnostics (RMS residual, proton-count check, unassigned lines), and zoomed **Signal Detail** card showing provisional unsigned `|J|` before refinement (and unsigned `|J|` whenever status is `|J| only`), structure-based active-spin **Refine (QM)** (equivalent groups tied; non-equivalent `ddd` couplings selected by BIC; zero passive placeholders; live J-tree rebuild), explicit **`First-order`** (`fit_first_order_multiplet`) fitting when no structure is active, and 2-sig-fig SEs / covariance `n.i.` indicators with one-line hover tooltips.
   - **Zone 3 (Resizable Collapsible Drawer)**: Height-adaptive paging across **Signals / Peaks / Integrals / Assignments / Residuals / Simulation** tabs with remembered drawer height/collapse state and inline residual sparklines.
3. **Auditable 3-Layer Cross-Spectrum Evidence Graph (`nmr-core::evidence_graph`)**: Separates anchored **Observations** (`SpectralObservation`: `Point1D`, `Region1D`, `CrossPeak2D`, `ReferencingAudit`, `MultipletFitSummary`), shared **Resonance Entities** (`ResonanceEntity`), and **Molecular Targets** (`MolecularTarget`) connected by explicit `Exact`, `Collective`, or `Ambiguous` `AssignmentLink` edges plus mutually exclusive `AssignmentAlternativeSet` swap sets (for unresolved diastereotopic $\text{CH}_2$ protons, geminal methyls, or competing regioisomers) validated by `EvidenceGraph::validate()`.
4. **Region-Lasso -> MCP Agent Loop & Zero-CDN Dossiers (`ferric nmr1d dossier`)**: Dragging a 1D or 2D region lasso populates `UiRegionSelection` / `ActiveRegionSelection` (ppm bounds, RMS/max residual, nearby peaks, fitted signed-$J$ multiplets, linked evidence IDs) for 1-click **"Copy Selection Context"** or live MCP collaboration (`get_active_selection`, `annotate_evidence_region`, `propose_assignment_alternatives`; [Chapter 6](06-mcp-and-cli-reference.md)). Complete sessions export via GUI or `ferric nmr1d dossier` (`--in <dossier_input.json>` or `--evidence <graph.json>` plus optional `--spec`, `--mol` / `--smiles`, `--multiplets <fit.json>` from `qm-fit --json-out`, `--title`, `--solvent`, `--mhz`) as single-file zero-CDN interactive HTML5+SVG dossiers (`--html <out.html>`, `dossier_export::render_assignment_dossier_html`), matching `%PDF-1.4` vector reports (`--pdf <out.pdf>`, `fig_pdf::render_assignment_dossier_pdf`), and validated `AssignmentDossierInput` JSON (`--json-out <dossier.json>`) with bidirectional atom <-> multiplet <-> 2D highlighting, swap-set badges, referencing audits, and partitioned `Fit-Residual Windows` vs unassigned signal audits.

![Analytical 1D multiplet J-tree, kinetics stack and qNMR](../assets/04_nmr1d_multiplet_stack.svg)
*Figure 5.1: Deterministic `ferric export-fig --panel nmr1d-stack` showcase of recursive Hoye `ddd` `J`-coupling splitting trees, a 5-timepoint arrayed reaction stack, and ISO GUM internal-standard `qNMR` purity metrology (synthetic forward-model showcase).*

---

## Pseudo-2D `DOSY`: Stejskal–Tanner vs Tikhonov `ILT` Caveats

Diffusion-Ordered Spectroscopy (`DOSY`) separates mixture components non-destructively by translational self-diffusion coefficient $D$ ($\text{m}^2\,\text{s}^{-1}$). `nmr-core::dosy`, `nmr-gpu::dosy_gpu`, and `nmr-gui::dosy_panel` support raw Bruker (`difflist` + `acqus` `D20`, `P30`, `D16`, `GPNAM`) and Varian (`procpar` `gzlvl1`, `gt1`, `del`, `tau`, `gcal`) diffusion datasets.

### Exact Gradient-Shape & Sequence Attenuation Physics (`b`-Factor)

Signal intensity decays across gradient strengths $g$ ($\text{T m}^{-1}$) as $I(b) = \sum_{k=1}^K I_{0,k} \exp(-b D_k)$ with exact SI diffusion weighting $b$ ($\text{s m}^{-2}$; Stejskal & Tanner 1965; Wu, Chen & Johnson 1995; Pelta et al. 2002):

$$b(g) = \bigl(\gamma\, \sigma_{\text{shape}}\, g\, \delta\bigr)^2 \, \Delta_{\text{eff}}$$

- **Gradient envelope factors ($\sigma_{\text{shape}}$)**: `Rectangular` (`1.0`), half-sine `SineBell` (`SINE.100`, $\sigma_{\text{sine}} = 2/\pi$), and `SmoothedSquare`.
- **Sequence effective diffusion delays ($\Delta_{\text{eff}}$)**:
  - Monopolar stimulated echo (`STE`): $\Delta_{\text{eff}} = \Delta - \frac{\delta}{3}$.
  - Bipolar gradient pulse pair LED (`BPP-LED`, e.g., Bruker `dstebpgp3s` / `ledbpgp2s`, where total bipolar encoding width $\delta = 2 P_{30}$): $\Delta_{\text{eff}} = \Delta - \frac{\delta}{3} - \frac{\tau}{2}$.

### Default Quantitative Fit: Discrete `BIC` VarPro + LM (`K = 1, 2, 3`)

By default (`ferric dosy fit --criterion bic`), FERRIC fits discrete $K \in \{1, 2, 3\}$ multi-exponential decays via **Variable Projection + Kaufman projected Gauss–Newton + Levenberg–Marquardt** on CPU (`f64`) and massively parallel WebGPU compute shaders (`dosy.wgsl`, `< 0.5%` relative $D$ difference and exact `BIC` model-order parity vs CPU, chunked at `16,384` columns):

$$\operatorname{BIC}(K) = M \ln\!\left(\frac{\text{RSS}_K}{M}\right) + 2K \ln M$$

augmented by a Davies rate-grid look-elsewhere penalty, a $4\sigma$ component $\ell_2$-SNR resolution guard, and residual/parametric bootstrap `95%` confidence intervals $[D_{k,2.5\%}, D_{k,97.5\%}]$ (resolving overlapped `K = 2` components down to $D_1 / D_2 = 1.30$ at per-component `SNR 56.3–68.8` mixed [`SNR = 40` pure], and recovering noiseless 32-point `K = 3` tri-exponential components to `9.73e-10%`).

### Opt-In Continuous Tikhonov `ILT` (`CONTIN`-Style) & Conditioning Caveats

For polydisperse polymers or continuous size distributions, `solve_tikhonov_ilt` (`ferric dosy ilt --strategy gcv|lcurve|discrepancy|fixed`, Provencher 1982; Lawson & Hanson 1974 `NNLS`) solves the second-derivative Tikhonov-regularized non-negative inverse Laplace problem over a log-spaced diffusivity grid $\{D_q\}_{q=1}^Q$:

$$\min_{\mathbf{f} \ge 0} \; \|\mathbf{K}\mathbf{f} - \mathbf{y}\|_2^2 + \lambda \|\mathbf{L}_2 \mathbf{f}\|_2^2$$

selecting $\lambda > 0$ over a 25-point logarithmic $\lambda$ sweep via Generalized Cross-Validation (`gcv`, default), Menger-curvature `lcurve` corner detection (which frequently selects the same optimal $\lambda$ grid index as `gcv` on smooth bimodal decays), baseline-$\sigma$ Morozov `discrepancy`, or an explicit `--strategy fixed --lambda <val>` setting.

> [!CAUTION] Inverse Laplace Transform (`ILT`) Conditioning Caveat
> Real-valued continuous Laplace inversion is **exponentially ill-conditioned** (singular values of $K_{m,q} = e^{-b_m D_q}$ decay super-exponentially):
> 1. **Compromise peaks under overlap**: Two unresolved overlapping multiplets with diffusivities $D_1$ and $D_2$ ($D_1 / D_2 \lesssim 2.0$) at moderate SNR can coalesce into a single false `ILT` peak at the geometric mean $\sqrt{D_1 D_2}$.
> 2. **Regularization-dependent peak splitting**: Under-regularized $\lambda$ (or identity-matrix $\|\mathbf{f}\|_2^2$ penalties instead of second-difference $\|\mathbf{L}_2\mathbf{f}\|_2^2$) splits broad distributions into artificial narrow spikes, whereas over-regularized $\lambda$ merges distinct species.
>
> **Always use the default `BIC`-selected discrete Stejskal–Tanner fit (`K = 1..3`) with bootstrap 95% CIs for quantitative small-molecule mixture assignment**, and treat opt-in Tikhonov `ILT` contours (`ILT_ARTIFACT_CAVEAT` banner in `dosy_panel`) as qualitative polydispersity visualizations verified across a $\lambda$ sensitivity sweep.

### Stokes–Einstein Hydrodynamic Radius $R_h$ & Molecular Weight

From fitted $D$, `nmr-core::dosy` computes temperature-compensated Stokes–Einstein hydrodynamic radii and empirical power-law molecular weights (Einstein 1905; Evans et al. *Angew. Chem. Int. Ed.* 2013) using built-in dynamic viscosities $\eta(T)$ across `D2O`, `H2O`, `CDCl3`, `DMSO-d6`, `CD3OD`, and `CD3CN`:

$$R_h = \frac{k_B T}{6\pi \eta(T) D}, \qquad \widehat{\text{MW}} = \left(\frac{\alpha_{\text{solv}}}{D}\right)^{1/\beta_{\text{solv}}}$$

![Pseudo-2D BPP-LED DOSY diffusion map](../assets/05_dosy_2d_diffusion_map.svg)
*Figure 5.2: Deterministic `ferric export-fig --panel dosy` pseudo-2D `BPP-LED` `DOSY` diffusivity map separating a three-component mixture (`Maleate`, `Raffinose`, `Lysozyme`) via `BIC`-selected Stejskal–Tanner fitting alongside Stokes–Einstein hydrodynamic `MW` calibration (synthetic forward-model showcase).*

### Headless CLI Quick Reference (`nmr1d` & `dosy`)

```bash
# 1. Process raw 1D FID (or .jdx / Bruker 1r), autophase, Whittaker baseline, HSVD & Voigt pick
ferric nmr1d process --in ./data/compound_1h/1 --solvent CDCl3 --hsvd --deconvolve --out ./out/spec1d.tsv

# 2. Extract Hoye J-coupling multiplet trees & ACS/JOC/RSC/Nature experimental paragraph
ferric nmr1d multiplet --in ./out/spec1d.tsv --solvent CDCl3 --style acs \
  --out ./out/multiplets.tsv --report-out ./out/multiplets.txt

# 3. Compute ISO GUM internal-standard qNMR purity (% w/w, U_k=2, and 5*T1 saturation audit)
ferric nmr1d qnmr --in ./out/spec1d.tsv \
  --std-crm DMSO2 --std-mass-mg 5.12 --std-purity 0.9994 --std-region 3.05:2.95 \
  --analyte-mass-mg 12.40 --analyte-mw 180.16 --analyte-region 2.42:2.28:3:Ac \
  --out ./out/qnmr.tsv --json-out ./out/qnmr_report.json

# 4. Fit second-order N-spin QM multiplet with automatic signed-J sign recovery, pseudo-Voigt mixing, and --strict gate
ferric nmr1d qm-fit --in ./out/spec1d.tsv --spin-system ./data/abc_init.json \
  --region 4.30:3.90 --fwhm 1.4 --gaussian-fraction 0.15 --fit-gaussian \
  --try-sign-flips --max-iters 100 --strict --out ./out/qm_fitted.tsv --json-out ./out/qm_fit.json

# 5. Export self-contained zero-CDN HTML5/SVG and vector %PDF-1.4 assignment dossier
ferric nmr1d dossier --evidence ./data/evidence_graph.json --spec ./out/qm_fitted.tsv \
  --smiles "CC(CCl)C(=O)O" --multiplets ./out/qm_fit.json \
  --title "Assignment Dossier" --solvent CDCl3 --mhz 400 \
  --html ./out/dossier.html --pdf ./out/dossier.pdf --json-out ./out/dossier.json

# 6. Discrete BIC Stejskal-Tanner / BPP-LED DOSY fit, opt-in Tikhonov ILT & Stokes-Einstein MW
ferric dosy fit --in ./data/mixture_decay.tsv --exp-dir ./data/mixture_dosy/10 \
  --criterion bic --solvent CDCl3 --temp-k 298.15 --engine auto --out ./out/dosy_bic.tsv
ferric dosy ilt --in ./data/mixture_decay.tsv --exp-dir ./data/mixture_dosy/10 \
  --strategy gcv --out ./out/dosy_ilt.tsv
ferric dosy mw --d 7.8e-10 --solvent CDCl3 --temp-k 298.15

# 7. Predict small-molecule 1H/13C shifts with GNN+HOSE+Additivity ensemble & optional local ONMR v2 table
ferric chem --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" --solvent CDCl3 --mhz 600 --predictor ensemble --details --per-atom-out ./out/caffeine_shifts.tsv
ferric chem --build-hose --in ./nmrshiftdb2withsignals.sd --out ./out/local_full.onmr
ferric chem --eval --in ./heldout_exp.sd --predictor ensemble
```
