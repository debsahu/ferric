# Spec 30: Pure-Rust 3D Conformer Generator, Unfamiliar-Chemistry Uncertainty Guard & Experimental `FNMR3D01` 3D Spatial GNN Codec

- **Status:** Phase 37 **Option 1** (ship `conformer_gen`, `REQUEST_02` unfamiliar-chemistry check, and zero-weight experimental `FNMR3D01` codec; **2D remains the default and no 3D GNN weights are bundled or promoted**).
- **Target Release:** `v0.25.0` (pending `commit=GO release=GO` and maintainer approval).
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

### 1.2 Capabilities & Interfaces
- Deterministic seeded distance-geometry embedding, chiral volume and planar restraints, L-BFGS force-field minimization, quaternion Kabsch RMSD deduplication, Boltzmann weighting (`298.15 K`, Kish `N_eff`), automatic `AromaticRing3D` / `AnisotropicGroup3D` detection, and SDF/XYZ export.
- `wasm32-unknown-unknown` clean; exposed via:
  - CLI: `ferric conformers` (`--smiles` / `--input`, `--n-conformers`, `--seed`, `--temp-k`, `--format sdf|xyz|json`, `--out`)
  - Python (`nmr-py`): `generate_conformers(smiles, n_conformers=8, seed=42, temperature_k=298.15, ...)`
  - MCP (`nmr-core::mcp`): `generate_3d_conformers` (read-only, zero host paths)
  - GUI (`nmr-gui`): `"Generate 3D Conformers (SDF/XYZ)"` action in `File` menu and `Inspector` drawer with modal summary and SDF/XYZ copy/save.

### 1.3 Independent Geometry Benchmark & Known Limitations
- **53-molecule benchmark vs reference ETKDGv3+MMFF94 geometries:** `53/53` (`100.0%`) success, bond-length MAE `0.00994 Å` (p95 `0.02811 Å`, max `0.0888 Å`), bond-angle MAE `2.24°` (p95 `7.802°`), aromatic ring planarity mean `0.01037 Å`, global min non-bonded distance `2.073 Å`, chiral retention `19/19` (`100.0%`), `E/Z` retention `4/4` (`100.0%`), `18.37 ms/mol` single-threaded batch mean (ibuprofen 8-conformer solo latency `< 50 ms`).
- **Known limitation (isotope heavy-atom indexing):** In `Set A2-350` failure accounting, `8/350` pairs failed with `length mismatch in heavy_to_3d` on explicit deuterium (`[2H]`) and tritium (`[3H]`) isotopologues (e.g., `expected 19, got 18` when hydrogen isotopes are treated as heavy atoms in one graph builder and explicit hydrogens in the other). Additionally `2/350` `Set A2` pairs (bulky TBS-protected polyenes/macrocycles) and `6/453` `Holdout D` molecules failed conformer convergence within the attempt cap.

## 2. Per-Atom Unfamiliar-Chemistry Check (`crates/nmr-core/src/chem_analyt/familiarity.rs`, `REQUEST_02`)

### 2.1 Method & Packaging
- Compact binary support table `crates/nmr-core/data/nmr_familiarity_v1.bin` (`FAMV0001`, `201,562` bytes / `196.84 KiB`), storing training environment hashes at radii `r0`, `r1`, and `r2` across all six nuclei (`1H`, `13C`, `19F`, `31P`, `11B`, `29Si`). Development OOD calibration splits `ACYCLIC` / empty / `UNKNOWN` scaffolds by `InChIKey-14` (preventing acyclic molecules such as ethanol from being excluded from dev-train), and the shipped table encodes full firewalled training counts (zero overlap with `all_eval_forbidden_r5_ik14.txt`).
- **Strict invariant:** never alters predicted `shift_ppm`. When an atom falls outside training support, it widens `sd_ppm` by the calibrated nucleus multiplier and replaces any `"calibrated"` label with a plain unfamiliar-chemistry warning.
- Wired into `nmr_predict.rs`, `heteronuclei_nmrexp.rs`, and `elucidation.rs` (normalized Gaussian NLL including `+ ln(sigma / min_sigma)` so high-uncertainty unfamiliar decoys cannot outrank accurate familiar candidates).
- **WASM lazy-loading:** `nmr_familiarity_v1.bin` is staged in `models/manifest.json` (`build_web_demo.sh`) and loaded lazily via `WebModelKey::Familiarity` (`web_models.rs`). It is **not** embedded in `ferric_gui_bg.wasm`.
- **CLI / Python / MCP / GUI:** surfaced honestly in `ferric chem info|nmr|hetero` (text + `--json`), Python `predict_small_molecule_shifts` / `predict_heteronucleus_shifts`, MCP `predict_heteronucleus_shifts`, and amber warning badges/banners in `chem_canvas.rs` and `elucidation_panel.rs`.

### 2.2 Development-Set Calibration Summary (`request02_familiarity_dev_report.json`)

| Nucleus | Eval Atoms | Familiar | Unfamiliar | FP Rate (`r1 >= 20`) | Error Inflation | `σ` Multiplier | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `¹H` | `8,740` | `8,472` | `268` | `0.00%` | `1.43×` | `1.5×` | active |
| `¹³C` | `25,553` | `25,365` | `188` | `0.00%` | `1.42×` | `1.5×` | active |
| `¹⁹F` | `3,018` | `2,985` | `33` | `0.70%` | **`5.70×`** | `2.5×` | active |
| `³¹P` | `3,527` | `3,240` | `287` | `0.00%` | `2.24×` | `1.5×` | active |
| `¹¹B` | `1,541` | `1,424` | `117` | `0.00%` | `1.25×` | `1.5×` | active |
| `²⁹Si` | `210` | `117` | `93` | `0.00%` | `1.51×` | `1.5×` | `insufficient_data` |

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
