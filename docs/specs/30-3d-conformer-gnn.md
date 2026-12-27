# Spec 30: Pure-Rust 3D Conformer Generator, Unfamiliar-Chemistry Uncertainty Guard & Experimental `FNMR3D01` 3D Spatial GNN Codec

- **Status:** Phase 37 **Option 1** (ship `conformer_gen`, `REQUEST_02` unfamiliar-chemistry check, and zero-weight experimental `FNMR3D01` codec; **2D remains the default and no 3D GNN weights are bundled or promoted**).
- **Target Release:** `v0.25.0` (approved `commit=GO release=GO` in `VERDICT_R8.md` @ `52a31bb`).
- **Scope Rule:** `docs/specs/03-assignment.md` is unmodified (`0`-byte diff).

## 1. Pure-Rust 3D Conformer Generator (`crates/nmr-core/src/chem_analyt/conformer_gen.rs`)

### 1.1 Literature Provenance (Clean-Room)
Implemented exclusively from peer-reviewed methods and public chemical constants (zero RDKit, OpenBabel, or proprietary source consulted):
- Crippen, G. M. & Havel, T. F., *Distance Geometry and Molecular Conformation*, Research Studies Press, **1988** (distance bounds matrix & Floyd–Warshall triangle smoothing).
- Havel, T. F., *Prog. Biophys. Mol. Biol.* **1998**, 56, 43–78 (metric matrix eigendecomposition, 4D→3D embedding).
- Riniker, S. & Landrum, G. A., *J. Chem. Inf. Model.* **2015**, 55, 2562–2574 (experimental-torsion distance geometry concepts).
- Rappé, A. K. et al., *J. Am. Chem. Soc.* **1992**, 114, 10024–10035 (UFF stretch/angle/torsion/non-bonded terms).
- Horn, B. K. P., *J. Opt. Soc. Am. A* **1987**, 4, 629–642 (closed-form quaternion Kabsch RMSD alignment and pruning).
- Nocedal, J., *Math. Comp.* **1980**, 35, 773–782 (L-BFGS minimization).
- Conjugated torsion geometry preferences (papers establish preferred planar vs orthogonal geometries; numerical barrier heights `v_tot` in `build_expanded_mol` are empirically fitted to balance this UFF-inspired force field's non-bonded terms):
  - Larsen, N. W., *J. Mol. Struct.* **1979**, 51, 175–190 (phenol); Seip, H. M. & Seip, R., *Acta Chem. Scand.* **1973**, 27, 4024–4027 and Vincent, M. A. & Hillier, I. H., *Chem. Phys.* **1990**, 140, 35–40 (anisole); Schweig, A. & Thon, N., *Chem. Phys. Lett.* **1976**, 38, 482–485 (thioanisole); Lister, D. G. et al., *J. Mol. Struct.* **1974**, 23, 253–264 (aniline / *N,N*-dimethylaniline).
  - Domenicano, A., Schultz, G., Hargittai, I. et al., *Struct. Chem.* **1990**, 1, 107–122 (nitrobenzene); Grindley, T. B., Katritzky, A. R. & Topsom, R. D., *J. Chem. Soc., Perkin Trans. 2* **1974**, 289–293 (aryl carbonyls & monosubstituted benzene rotational barriers); Wiberg, K. B. & Laidig, K. E., *J. Am. Chem. Soc.* **1987**, 109, 5935–5943 (esters & thioesters).
  - Owen, N. L. & Sheppard, N., *Trans. Faraday Soc.* **1964**, 60, 634–645 (methyl vinyl ether); Hollas, J. M. & Ridley, T., *J. Mol. Spectrosc.* **1981**, 89, 232–253 (styrene); Almenningen, A. et al., *J. Mol. Struct.* **1985**, 128, 59–76 (biphenyl); Göller, A. & Grummt, U.-W., *Chem. Phys. Lett.* **2000**, 321, 399–405 (2,2'-bipyridine).
  - Schweizer, W. B. & Dunitz, J. D., *Helv. Chim. Acta* **1982**, 65, 1547–1554 and Brameld, K. A., Kuhn, B., Reuter, D. C. & Stahl, M., *J. Chem. Inf. Model.* **2008**, 48, 1–24 (aryl esters, di-*ortho*-substituted aryl ethers, and CSD torsion preferences).

### 1.2 Capabilities & Interfaces
- Deterministic seeded (`seed = 42` default across library, CLI, MCP, Python, and GUI) distance-geometry embedding, real CIP ligand ranking (`rank_cip_ligands_full`) for tetrahedral `R`/`S`, 3-coordinate pyramidal `S`/`P` (e.g. sulfoxides, preserving `@`/`@@` in `to_smiles()`), and `E`/`Z` double bonds (incl. oximes and tetrasubstituted alkenes), mandatory post-generation 3D stereo verification (`verify_output_stereo_3d`, dropping mismatches and failing closed if 0 survive), RMS-gradient-converged L-BFGS (`rms_grad <= 0.05 kcal/(mol·Å)`, counting only truly converged attempts), class-specific 2-fold conjugated planar torsion barriers (with steric relief on *ortho*-substituted systems), symmetry-aware proper-rotation (`SO(3)`, `det(R)=+1`) quaternion Kabsch RMSD deduplication via 1-WL + bounded backtracking heavy-atom graph automorphisms (`MAX_SYMMETRY_AUTOMORPHISMS = 128`, preserving `gauche+`/`gauche-` conformational enantiomers), Boltzmann weighting (`298.15 K`, Kish `N_eff`), V2000 `"3D"` header (`cols 20..22`, RDKit `Is3D() == True`), `M  ISO` isotope preservation (`[2H]`/`[3H]`/`[13C]`), automatic `AromaticRing3D` / `AnisotropicGroup3D` detection, and SDF/XYZ export.
- `wasm32-unknown-unknown` clean; exposed via:
  - CLI: `ferric conformers` (`--smiles` / `--input`, `--n-conformers`, `--max-attempts` capped `1..=256`, `--seed 42`, `--temp-k`, `--format sdf|xyz|json`, `--out`)
  - Python (`nmr-py`): `generate_conformers(smiles, n_conformers=8, seed=42, temperature_k=298.15, ...)`
  - MCP (`nmr-core::mcp`): `generate_3d_conformers` (read-only, zero host paths)
  - GUI (`nmr-gui`): `"Generate 3D Conformers (SDF/XYZ)"` action in `File` menu and `Inspector` drawer (clearing stale results on molecule change and titling SDF from the active molecule's IUPAC name or Hill formula).

### 1.3 External RDKit Referee Benchmark & Physical Energy Verification (`scripts/bench_conformers_3d.py`)
- **Geometry & stereo benchmark:** `53/53` (`100.0%`) geometry success vs ETKDGv3+MMFF94 (`0.00994 Å` bond MAE, `2.24°` angle MAE, `0.01037 Å` ring planarity, `2.073 Å` min non-bonded); R2 `27`-molecule stereo suite (`chiral`, `E`/`Z`, tetrasubstituted alkenes, oximes, sulfoxides, pyramidal phosphines) passes across seeds `[1, 42, 99]`, plus 2D/3D `.mol` inputs, `[2H]`/`[13C]` isotopes, and `Is3D() == True`. Note: RDKit's legacy CIP disagrees with IUPAC 2013 on `C[S@@](=O)c1ccccc1` (`legacy=S`, `IUPAC2013=R`); FERRIC's 3D signed volume and RDKit `useLegacyImplementation=False` agree (`C[S@@](=O)c1ccccc1` → `R`, `C[S@](=O)c1ccccc1` → `S`).
- **6/6 physical energy cases (`VERDICT_R1` H3, `rms_grad <= 0.05 kcal/(mol·Å)`):**

| Molecule | Metric | Target Range | FERRIC `ΔE` (kcal/mol) | RDKit MMFF94 on FERRIC geoms |
|---|---|---|---:|---:|
| N-methylacetamide | cis − trans | `+2.0 .. +3.5` | **`+2.739`** | `+1.954` |
| Methyl acetate | E − Z | `+5.0 .. +9.0` | **`+7.319`** | `+7.821` |
| Butane | gauche − anti | `+0.6 .. +1.2` | **`+0.734`** | `+0.827` |
| Cyclohexane | chair spread | `< 0.02` | **`0.00023`** | — (`24/24` conv) |
| Methylcyclohexane | axial − equatorial | `+1.4 .. +2.0` | **`+1.414`** | `+1.416` |
| t-Butylcyclohexane | axial − equatorial | `+4.0 .. +6.0` | **`+5.817`** | `+6.694` |

- **Flexible ensemble diversity (`n_conformers=8, max_attempts=24, seed=42`):** `24/24` converged on all 8 targets (`icosane 8/8`, `dodecane 8/8`, `ibuprofen 8/8` [`42.49 ms` release], `lidocaine 8/8`, `atropine 8/8`, `quinine 6/8`, `penicillin_g 8/8`, `cholesterol 3/8`).
- **Conjugated planarity & *ortho*-steric controls (`VERDICT_R2` N1, 15 conjugated + 3 controls, all PASS):**

| Molecule | Twist (deg) | Target | Extra / Notes |
|---|---:|---|---|
| Phenol / Anisole / Vanillin | `0.03` / `0.02` / `0.05–0.11` | `0–10°` | `kept=1` (`phenol`, `anisole`), `4` (`vanillin`) |
| Thioanisole / Nitrobenzene / Acetophenone | `0.09` / `0.00` / `0.01` | `0–10°` | `kept=1` each |
| Methyl benzoate / Benzoic acid | `0.04` / `0.00` | `0–10°` | `kept=1` each |
| *N,N*-Dimethylaniline / Acetanilide | `10.96` / `11.87` | `0–20°` | `kept=1` / `3` |
| Methyl vinyl ether / *S*-Methyl thioacetate | `0.04` / `0.28` | `0–15°` / `0–10°` | `s-cis` `0.04°` / `Z` `0.23°` |
| Styrene / 2,2'-Bipyridine / Biphenyl | `0.43` / `0.04` / `43.99` | `0–25°` / `0–10°` / `35–55°` | `2,2'-bipy` `N-C-C-N` trans `-179.98°` |
| 2,6-Dimethylanisole / 2,2'-Dimethylbiphenyl / Lidocaine | `89.93` / `85.59` / `60.55` | `55–90°` / `65–90°` / `50–90°` | *ortho*-crowded controls stay twisted |

- **Symmetry-aware `SO(3)` RMSD deduplication (`VERDICT_R2` N2 / `VERDICT_R3` T1, `n_conformers=8, max_attempts=24, seed=42`):** Equivalent terminal sibling leaf groups (`-tBu`, `-SiMe3`, `-CF3`, `-iPr`, `-NMe2`, `-NO2`, `-SO2-`) are factored out of core automorphism enumeration (`MAX_SYMMETRY_AUTOMORPHISMS = 128` on the core) and matched locally during proper-rotation `SO(3)` Horn–Kabsch RMSD scoring. `neopentylbenzene` `1/1`, `t-butylcyclohexane` (`5 kcal`) `1/1` (`8 kcal`: `3` `SO(3)` / `2` achiral eq+ax), `anisole` `1/1`, `tri_t_butylbenzene` `<= 2`, `Si(SiMe3)4` `<= 2`, `triethylamine` `8` `SO(3)` / `5` achiral (min `GetBestRMS` `0.433 Å`), `pentane` `6` `SO(3)` / `4` achiral (`N_eff=2.676`), `diisopropyl ether` `6` `SO(3)` / `4` achiral. True `gauche+`/`gauche-` conformational enantiomers stay distinct (`butane`: `3`, `pentane` `16/48`: `6`).
- **Known conformational limits (non-blocking, `VERDICT_R3` P1 / `VERDICT_R6` U2–U3):**
  - `t-butyl phenyl ether`, `aryl-OCF3`, `phenylboronic acid`, and `acetylacetone enol` do not currently have dedicated torsion classes.
  - **Fused 3-ring cages (U2 / V1):** Four-coordinate `sp3` centers belonging to two or more distinct 3-membered rings that **share a bond** (`bicyclo[1.1.0]butane`, chiral bicyclobutane esters, bicyclobutane sulfones, `azabicyclobutane`, `benzvalene`, `tetrahedrane`, `[1.1.1]propellane`) legitimately sit outside the tetrahedron of their four neighbors (`barycentric -0.20 .. -1.0`), so center-to-neighbor triple-product and barycentric containment checks are waived specifically for those fused centers. Spiro[2.2] centers (`spiropentane`, `dispiro[2.0.2.1]heptane`, whose two triangles share only the spiro atom) keep the strict checks and use `137°` inter-ring target angles to preserve perpendicular rings. *Known limit (V3):* geometrically impossible *trans*-bridgehead `bicyclo[1.1.0]butane` input stereoisomers (e.g. `CNC(=O)[C@@]12C[C@H]1[C@@H]2C`) are not rejected and currently return the realizable *cis* isomer.
  - **Congested polycyclic natural products (U3 / V2):** On a small fraction (~2%, e.g. `ryanodine`, `delphinine`, `α-copaene`, and rare `hopane` seeds), stereochemistry is preserved while a non-cage `sp3` carbon can converge to a severely distorted bond angle (`165–178°`). `generate_conformers` emits an explicit geometry warning in `warnings` (using 1-based SDF atom numbering, advising relaxation with another force field or QM before use; surfaced in CLI stderr/JSON, Python `UserWarning` + `"warnings"`, MCP `generate_3d_conformers`, and the GUI conformers modal amber banner) whenever any non-3-ring `sp3` bond angle exceeds `150°`.
- **Data-hygiene note (`test_300`):** While `v2` 3D train/val sets have `0` overlap with `test_300_checked`, **3 of the 300 `test_300` molecules appear in the shipped `v0.24.1` 2D/HOSE key list**; note this caveat whenever `2D` `test_300` accuracy is quoted.

## 2. Per-Atom Unfamiliar-Chemistry Check (`crates/nmr-core/src/chem_analyt/familiarity.rs`, `REQUEST_02`)

### 2.1 Method & Packaging
- Compact binary table `crates/nmr-core/data/nmr_familiarity_v1.bin` (`FAMV0001`, `6,718` bytes / `6.56 KiB`, SHA-256 `7801a3b908e86fb709b625ebe4fe97effd37dbadd86c94aa37de52af41fa0dad`). Following `VERDICT_R1` (`H5`/`H6`), `1H`/`13C` were evaluated strictly on zero-leakage `dev_unseen_v2.jsonl` (`521` mols) with no forced `1.5×` floor and **zero widening where raw `2σ` coverage is already `>= 95%`**. Because neither support nor ensemble disagreement beat chance for `1H`/`13C` (`1H` support AUROC `0.4763`, `13C` support AUROC `0.4459`, `ep_ratio` CI `[0.501, 0.579]`), `1H`/`13C` familiarity warnings and widening are **disabled**, eliminating false flags on everyday molecules (ethanol, methanol, alanine, etc.). `11B` (raw `2σ` `99.15%`, AUROC `0.4673`) is likewise not widened. Active checks run strictly where evidence supports them: **`19F`** (local support `min=(1,5,1)`, held-out single-site `val_19F.jsonl` `n=4,880`: `0.90%` flagged, MAE `3.33` vs `18.46 ppm`, `5.55×` error inflation, raw `2σ` on flagged atoms `63.6% → 95.5%` at `2.5×`, catching extreme outliers `CH3F`/`Selectfluor`/`DAST`, though **missing most large errors: `10/97` of the worst 2%**), **`31P`** (ensemble disagreement `ep_abs > 2.4893 ppm`, held-out single-site `val_31P.jsonl` `n=2,713`: `8.22%` flagged, MAE `1.25` vs `14.32 ppm`, `11.43×` inflation, raw `2σ` on flagged atoms `78.5% → 92.4%` at `2.0×`, catching **`47/54`** of the worst 2%), and **`29Si`** (`insufficient_data` notice only, `n=210 < 500`, raw `2σ` `97.85%`, zero `"0 training examples"` confusion on `TMS`). Note that `val_*.jsonl` was used for early stopping, so those held-out figures remain slightly optimistic.
- **Strict invariant:** never alters predicted `shift_ppm`. When an atom falls outside training support, it widens `sd_ppm` by the calibrated nucleus multiplier and replaces any `"calibrated"` label with a plain unfamiliar-chemistry warning.
- Wired into `nmr_predict.rs`, `heteronuclei_nmrexp.rs`, and `elucidation.rs` (normalized Gaussian NLL including `+ ln(sigma / min_sigma)` so high-uncertainty unfamiliar decoys cannot outrank accurate familiar candidates).
- **WASM lazy-loading:** `nmr_familiarity_v1.bin` is staged in `models/manifest.json` (`build_web_demo.sh`) and loaded lazily via `WebModelKey::Familiarity` (`web_models.rs`). It is **not** embedded in `ferric_gui_bg.wasm`.
- **CLI / Python / MCP / GUI:** surfaced honestly in `ferric chem info|nmr|hetero` (text + `--json`), Python `predict_small_molecule_shifts` / `predict_heteronucleus_shifts`, MCP `predict_heteronucleus_shifts`, and amber warning badges/banners in `chem_canvas.rs` and `elucidation_panel.rs`.

### 2.2 Held-Out Single-Site Evaluation Summary (`val_*.jsonl` & `dev_unseen_v2`)

| Nucleus | Eval Split (Atoms / Sites) | Support `AUROC(\|e\|>2σ)` | `ep_abs` `AUROC(\|e\|>2σ)` | Flagged (%) | MAE (Fam / Unfam, ppm) | Raw `2σ` (Flagged) | Widened `2σ` | Worst 2% Caught | Mult | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `¹H` | `dev_unseen_v2` (`3,940`) | `0.4763` | `0.4691` | `1.09%` | `2.81×` infl. | `93.0%` | — | — | `1.0×` | disabled (≤ chance) |
| `¹³C` | `dev_unseen_v2` (`5,692`) | `0.4459` | `0.5094` | `0.83%` | `3.04×` infl. | `91.5%` | — | — | `1.0×` | disabled (≤ chance) |
| `¹⁹F` | `val_19F.jsonl` single-site (`4,880`)* | `0.4906` (`raw>2med: 0.668`) | `0.4666` | `0.90%` (`44`) | `3.33 / 18.46` (`5.55×`) | `63.6%` | **`95.5%`** | `10/97` (`10.3%`) | **`2.5×`** | active (`support_r0_r1_r2`) |
| `³¹P` | `val_31P.jsonl` single-site (`2,713`)* | `0.4514` | **`0.5836`** | `8.22%` (`223`) | `1.25 / 14.32` (`11.43×`) | `78.5%` | **`92.4%`** | **`47/54` (`87.0%`)** | **`2.0×`** | active (`epistemic_abs_q98`) |
| `¹¹B` | `nmrexp` train-fit (`1,541`); `val_11B.jsonl` (`1,113`)* | `0.4673` | `0.4893` | `0.00%` | `1.04` overall | `86.5%` (val) | — | — | `1.0×` | disabled (raw train `2σ`: `99.15%`) |
| `²⁹Si` | `nmrexp` train-fit (`210`); `val_29Si.jsonl` (`181`)* | `0.4539` | `0.7614` | `100%` notice | `2.08` overall | `86.2%` (val) | — | — | `1.0×` | `insufficient_data` notice |

\* Evaluated directly via `ferric_nmr.predict_heteronucleus_shifts` on full, unsubsampled single-site (`len(preds) == 1`) held-out `val_*.jsonl` rows (`0` errors). **`val_*.jsonl` was used for early stopping**, so these metrics remain slightly optimistic. **Important `19F` caveat:** despite catching extreme outliers (`CH3F`, `Selectfluor`, `DAST`) and achieving `95.5%` widened `2σ` on its `44` flagged atoms, `19F` **misses most large errors (`10/97` = `10.3%` of the worst 2%)**. `1H`/`13C` keep their zero-leakage `dev_unseen_v2` numbers (disabled). The `AUROC` columns reflect development-set ranking metrics from `request02_familiarity_dev_report.json`.

## 3. Experimental `FNMR3D01` Codec (`crates/nmr-core/src/chem_analyt/conformer_gnn_3d.rs`) & Honest Promotion Decision

### 3.1 Architecture & Codec (Zero Bundled Weights)
- Clean-room SE(3)-invariant spatial-edge GINE architecture (`Hu et al., ICLR 2020`; `Schütt et al., NeurIPS 2017` Gaussian RBF distances with smooth cosine cutoff `<= 5.5 Å`; `Ba et al., 2016` LayerNorm; `Ramachandran et al., 2017` SiLU; `Lakshminarayanan et al., NeurIPS 2017` heteroscedastic Deep Ensemble with law-of-total-variance pooling).
- `124`-dim heavy node vector (`108` 2D + `16` 3D), `36`-dim edge vector (`18` covalent + `1` non-bonded + `4` topo + `12` RBF + `1` `1/r³`), `16`-dim per-explicit-proton 3D vector, and `12`-dim solvent conditioning.
- Supports both `residual` and `direct` modes and runtime `zero_3d_inputs` masking for controlled ablation.
- **No `FNMR3D01` weights are bundled in `crates/nmr-core/data/`.** The codec remains experimental and zero-weight.

### 3.2 v1 Single-Shot Result (Residual Target, `EVALUATION_PLAN_v2.md`)
- `Holdout C` (`242/250`, `8` skipped): `¹³C` per-mol MAE `1.7743 → 1.7738 ppm` (`Δ = -0.00048`, 95% CI `[-0.00204, +0.00108]`); `¹H` `0.16462 → 0.16459 ppm` (`Δ = -0.000035`, 95% CI `[-0.000517, +0.000464]`); `0` diastereotopic `CH₂` pairs.
- `Set A v1` (`95/100`, `5` skipped): **primary** offset-corrected `DP4+` `¹³C+¹H` = `54.7%` (95% CI `[45.3%, 64.2%]`, FAIL); secondary raw = `64.2%` (`[54.7%, 73.7%]`).
- Verdict: `KEEP_EXPERIMENTAL_DO_NOT_PROMOTE`.

### 3.3 `REQUEST_05` Option 2 Controlled Retry (`EVALUATION_PLAN_v3.md`, `sha256: 0ef0c40cee7fcccf...`)
Both `no-3D` ablation (`zero_3d_inputs: true`) and full `3D` model (`K=4, L=5, H=128`, `1.07 MB` each) were trained on identical `slabs_v2` (`55,430` train / `14,912` val, `ik27`-deduped preserving `1,062` `NMRShiftDB2` diastereomer groups, `seed=20261228`, `0` overlap vs `2,154` forbidden keys). PyTorch↔Rust 100-molecule parity passed on both (`no-3D`: `2.861e-5 ppm`, `3D`: `2.914e-5 ppm`). Blend weights and `sigma_scale` were calibrated **strictly on `Dev Unseen`** (`521` mols unseen by both `v0.24.1` 2D and `slabs_v2`), which selected **`alpha_c13 = 0.0`, `alpha_h1 = 0.0`**. `Set B` (`150` CASE mols, `sha256: b0b0e6d6...`) remained untouched for Phase 38.

| Arm | `Holdout D` `¹³C` per-mol MAE (`n=447`) | `Holdout D` `¹H` per-mol MAE (`n=447`) | `CH₂` Split MAE (`n=277`, true `0.4076`) | `Set A2-350` Primary (`n=340` / `350` failed=`50%`) |
|---|---:|---:|---:|---:|
| Shipped `v0.24.1` 2D | **`0.9826`** | **`0.1518`** | `0.4076` (0 pred) | `51.32%` (`[50.15, 52.65]`)* |
| New `no-3D` ablation | `1.3806` (`+0.398`) | `0.2110` (`+0.059`) | `0.4076` (0 pred) | `50.29%` (`[48.68, 51.91]`) |
| New `3D` full model | `3.5420` (`+2.559`) | `0.3067` (`+0.155`) | **`0.3299` (`Δ=-0.078`)** | `48.38%` (`[43.09, 53.39]`) / `48.43%` |
| Frozen blend (`α=0.0, 0.0`)* | `0.9826` (`+0.000`) | `0.1518` (`+0.000`) | `0.4076` (0 pred) | `51.32%` (`[50.15, 52.65]`)* |

\* `Dev Unseen` set `alpha_c13 = 0.0, alpha_h1 = 0.0`, so the frozen blend arm is **100% pure shipped `v0.24.1` 2D** with zero 3D contribution (`14` wins, `321` ties, `5` losses — likely tiny 2D stereo/SMILES-order sensitivity; `no-3D` had `16` wins, `310` ties, `14` losses). `Set A2-350` failures: `8` `[2H]`/`[3H]` `heavy_to_3d` mismatches + `2` non-converged bulky TBS polyenes. `Holdout D` failures: `6/453` non-converged conformers.

- **Key scientific takeaway:** Adding un-gated dense `5.5 Å` non-bonded spatial edges into a direct-shift GINE severely degraded global shift optimization (`+2.16 ppm` `¹³C`, `+0.096 ppm` `¹H` vs the identical `no-3D` ablation), even though the 3D proton head genuinely learned local diastereotopic `CH₂` splitting (`0.092 ppm` mean predicted vs `0.408 ppm` true, `Δ MAE = -0.0777 ppm`, 95% CI `[-0.0890, -0.0672]`).
- **Frozen Stop Rule Decision:** **STOP retraining; ship Phase 37 Option 1.** Keep `v0.24.1` 2D GNN as default, do **not** bundle or ship 3D GNN weights, and proceed to Phase 38 (`REQUEST_03` scoring upgrades and `T38.1`–`T38.3`).
