# 22. Small-Molecule ¹H and ¹³C NMR Chemical Shift Prediction (`GINE + HOSE + Additivity` Ensemble)

> **Validation Scope (Held-Out NMRShiftDB2 Experimental Benchmark)**: Quantitative accuracy, calibration, and ablation figures in this specification are measured on strictly experimental `NMRShiftDB2` records (`44,277` exported records; `8,302` calculated spectra strictly excluded) under strict zero-leakage `InChIKey-14` (`(0, 0, 0)` overlap across train/val/test) and Bemis–Murcko `scaffold_key` (`(0, 0, 0)` scaffold overlap) 80/10/10 splits, with PyTorch-vs-Rust quantized `int8` forward parity verified to `5.34e-5 ppm` max diff across `100` held-out molecules (`827` `13C` and `290` `1H` targets).

---

## 1. Clean-Room Provenance & Literature Citations

Original clean-room specification for FERRIC v0.19.0 small-molecule 1D ${}^{1}\text{H}$ and ${}^{13}\text{C}$ NMR chemical shift prediction (`crates/nmr-core/src/octet_analyt/nmr_gnn.rs`, `crates/nmr-core/src/octet_analyt/nmr_predict.rs`, `crates/nmr-core/examples/export_nmrshiftdb_features.rs`, `scripts/build_nmr_shift_models.py`). Zero source code, binaries, or pre-trained weight files from any proprietary, academic-restricted, or copyleft (`GPL`/`AGPL`) prediction suite were inspected or incorporated. All algorithms derive directly from peer-reviewed publications, permissive `Apache-2.0` (`Octet-Draw`) components, and `NMRShiftDB2` Open Content Data:

1. **Deep Graph Neural Network NMR Shift & Uncertainty Prediction**:
   - Jonas, E. & Kuhn, S. (*J. Cheminform.* **2019**, 11, 50) — rapid molecular-graph prediction of ${}^{1}\text{H}$/${}^{13}\text{C}$ NMR shifts with calibrated predictive uncertainty.
2. **Edge-Conditioned Graph Isomorphism Message Passing (`GINE`) & Jumping Knowledge**:
   - Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V. & Leskovec, J. (*ICLR* **2020**) — Strategies for Pre-training Graph Neural Networks (`GINE` edge-conditioned message passing with learnable $\varepsilon$).
   - Xu, K., Hu, W., Leskovec, J. & Jegelka, S. (*ICLR* **2019**) — How Powerful are Graph Neural Networks? (`GIN` / Jumping-Knowledge multi-depth layer aggregation).
3. **Heteroscedastic Deep Ensembles, Normalization & Activations**:
   - Nix, D. A. & Weigend, A. S. (*IEEE ICNN* **1994**); Lakshminarayanan, B., Pritzel, A. & Blundell, C. (*NeurIPS* **2017**) — dual-head $(\mu, \sigma)$ Deep Ensembles decomposing aleatoric variance and epistemic disagreement.
   - Ba, J. L., Kiros, J. R. & Hinton, G. E. (*arXiv:1607.06450* **2016**) — Layer Normalization.
   - Ramachandran, P., Zoph, B. & Le, Q. V. (*arXiv:1710.05941* **2017**) — SiLU / Swish nonlinearity.
4. **Topological HOSE Substructure Codes & Additivity Fallbacks**:
   - Bremser, W. (*Anal. Chim. Acta* **1978**, 103(4), 355–365) — Hierarchically Ordered Spherical Environment (`HOSE`) 6-sphere topological codes.
   - Morgan, H. L. (*J. Chem. Doc.* **1965**, 5, 107–113) — extended-connectivity topological symmetry classes.
   - Grant, D. M. & Paul, E. G. (*J. Am. Chem. Soc.* **1964**, 86, 2984–2990); Pascual, C., Meier, J. & Simon, W. (*Helv. Chim. Acta* **1966**, 49, 164–168); Pretsch, E., Bühlmann, P. & Badertscher, M. (*Structure Determination of Organic Compounds*, 4th ed., Springer **2009**) — empirical substituent additivity rules for out-of-domain and organometallic fallback (`ShiftSource::Additivity`).
5. **Open Experimental Spectral Dataset & Scaffold Splitting**:
   - Steinbeck, C., Krause, S. & Kuhn, S. (*J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739); Kuhn, S. & Schlörer, N. E. (*Magn. Reson. Chem.* **2015**, 53(8), 582–589) — `NMRShiftDB2` Open Content Data experimental spectra (`nmrshiftdb2withsignals.sd`).
   - Bemis, G. W. & Murcko, M. A. (*J. Med. Chem.* **1996**, 39, 2887–2893) — 2D ring-and-linker molecular framework keys (`scaffold_key`) for scaffold-disjoint generalization testing.

---

## 2. Three-Tier Architecture & Graph Featurization

Small-molecule ${}^{1}\text{H}$ and ${}^{13}\text{C}$ shift prediction (`nmr_core::octet_analyt::nmr_predict` + `nmr_gnn`) integrates three complementary estimators behind a unified `NmrPredictorMode` (`Ensemble`, `GnnOnly`, `HoseOnly`, `Additivity`), recording exact per-signal provenance via `ShiftSource`:

| `ShiftSource` | Trigger Condition | `sphere_level` | Uncertainty Model |
| :--- | :--- | :---: | :--- |
| `Ensemble` (`"ensemble"`) | Organic heavy-atom component + `ONMR v2` HOSE hit with `level >= 4` and `count >= 2` | `4..=6` | Precision-weighted GNN + Empirical-Bayes HOSE fusion with mixture disagreement variance inflation |
| `Gnn` (`"gnn"`) | Organic heavy-atom component (`NmrGnnBundle`) without qualifying `>= L4, n >= 2` HOSE hit (or `--predictor gnn`) | `0` | Calibrated `K = 4` GINE Deep Ensemble `sqrt(sigma_scale^2 * mean(sigma_k^2) + var(mu_k))` |
| `Hose` (`"hose"`) | `--predictor hose`, or HOSE table hit on a metal/out-of-domain component bypassed by the GNN | `0..=6` | Empirical-Bayes shrunk predictive SD with `(1 + 1/n)` and `sigma_floor` |
| `Additivity` (`"additivity"`) | `--predictor additivity`, or fallback when neither GNN nor HOSE covers the atom | `0` | Class-calibrated honest fallback `sd_ppm` (`2.5–5.0 ppm` ${}^{13}\text{C}$, `0.25–0.45 ppm` ${}^{1}\text{H}`) |

### 2.1 Heavy-Atom Graph Extraction (`NODE_FEAT_DIM = 44`, `EDGE_FEAT_DIM = 14`, `SOLVENT_DIM = 7`)

`try_extract_nmr_graph_features` strips protium (`1H`) vertices into node hydrogens (`total_h`), retains all heavy atoms (and non-protium isotopes), enforces DoS bounds (`MAX_ATOMS = 512`, `MAX_BONDS = 2048` at inference; `2 <= n_heavy <= 64` during dataset export), and normalizes $\eta$-hapto organometallic carbons identically to `TopologicalEnv`:

- **44-Dimensional Node Features (`x_node`, `f32`)**:
  - `[0..12]` Element one-hot: `C`, `N`, `O`, `F`, `P`, `S`, `Cl`, `Br`, `I`, `Si`, `B`, `Other`.
  - `[12..17]` Total attached `1H` count one-hot: `0`, `1`, `2`, `3`, `>= 4`.
  - `[17..22]` Heavy-atom degree one-hot: `0`, `1`, `2`, `3`, `>= 4`.
  - `[22..25]` Formal charge one-hot: `< 0`, `0`, `> 0`.
  - `[25..29]` Hybridization one-hot: `sp`, `sp2`, `sp3`, `other`.
  - `[29]` Aromatic flag (`0` on $\eta$-hapto carbons).
  - `[30..36]` SSSR ring membership: `in_ring`, `ring_3`, `ring_4`, `ring_5`, `ring_6`, `ring_7+`.
  - `[36]` Ring fusion (`>= 2` rings of size `<= 7`).
  - `[37]` $\pi$-conjugated atom flag.
  - `[38..44]` Local chemical motifs: `is_carbonyl_c` (non-aromatic `C=O`), `is_acid_ester_amide_c`, `adj_carbonyl`, `adj_aromatic`, `adj_o_n_f`, `hapto_or_metal`.
- **14-Dimensional Directed Edge Features (`edge_attr`, `f32`, two directed edges per heavy bond)**:
  - `[0..4]` Bond order one-hot: `1`, `2`, `3`, `aromatic`.
  - `[4]` `in_ring` flag; `[5..10]` smallest bond cycle size: `3`, `4`, `5`, `6`, `7+`.
  - `[10]` `conjugated_bond` flag.
  - `[11..14]` CIP double-bond geometry one-hot: `none`, `E/trans`, `Z/cis`.
- **7-Dimensional Canonical Solvent Conditioning (`solvent_onehot`, `f32`)**:
  - `0 = CDCl3`, `1 = DMSO-d6`, `2 = CD3OD`, `3 = D2O`, `4 = Acetone-d6`, `5 = C6D6`, `6 = Other`.
  - `solvent_to_index` normalizes Unicode subscripts (`CDCl₃`, `CD₃OD`, `D₂O`) and common synonyms (`chloroform`, `dimethyl sulfoxide`, `meod`, `deuterium oxide`, `h2o/d2o`, `(cd3)2co`, `benzene`), mapping mixed solvent systems (other than `H2O/D2O`), `"Unreported"`, `"Unknown"`, or omitted strings to index `6` (`Other`).

### 2.2 Residual GINE Architecture & Jumping-Knowledge Dual Readout

Each ensemble member (`GineMember` in `nmr_gnn.rs`, matched identically by `GineMemberModel` in `scripts/build_nmr_shift_models.py`) runs `L = 6` residual GINE layers at hidden width `D` (`D = 96, K = 4` for ${}^{13}\text{C}$; `D = 80, K = 4` for ${}^{1}\text{H}$):

1. **Node Input Projection**:
   $$\mathbf{h}^{(0)}_i = \operatorname{SiLU}\!\left(\operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{enc}} \mathbf{x}_i + \mathbf{b}_{\text{enc}}\right)\right) \in \mathbb{R}^D, \qquad \varepsilon_{\text{LN}} = 10^{-5}.$$
2. **Residual GINE Layers ($\ell = 1, \dots, 6$)**:
   $$\mathbf{m}^{(\ell)}_{u \to v} = \operatorname{ReLU}\!\left(\mathbf{h}^{(\ell-1)}_u + \mathbf{W}^{(\ell)}_{\text{edge}} \mathbf{e}_{uv} + \mathbf{b}^{(\ell)}_{\text{edge}}\right), \qquad \mathbf{a}^{(\ell)}_v = \sum_{u \in \mathcal{N}(v)} \mathbf{m}^{(\ell)}_{u \to v},$$
   $$\mathbf{c}^{(\ell)}_v = \bigl(1 + \varepsilon^{(\ell)}\bigr)\mathbf{h}^{(\ell-1)}_v + \mathbf{a}^{(\ell)}_v,$$
   $$\mathbf{h}^{(\ell)}_v = \mathbf{h}^{(\ell-1)}_v + \operatorname{LayerNorm}_2^{(\ell)}\!\left(\mathbf{W}_{2}^{(\ell)}\,\operatorname{SiLU}\!\left(\operatorname{LayerNorm}_1^{(\ell)}\!\left(\mathbf{W}_{1}^{(\ell)}\mathbf{c}^{(\ell)}_v + \mathbf{b}_{1}^{(\ell)}\right)\right) + \mathbf{b}_{2}^{(\ell)}\right).$$
3. **Jumping Knowledge & Heteroscedastic Dual Head**:
   The implemented Jumping Knowledge readout taps the shallow 2-hop representation $\mathbf{h}^{(2)}_v$ (after layer index `1`) alongside the final 6-hop representation $\mathbf{h}^{(6)}_v$ and the 7-dim solvent conditioning vector $\mathbf{s}$:
   $$\mathbf{z}_v = \bigl[\mathbf{h}^{(6)}_v \;\|\; \mathbf{h}^{(2)}_v \;\|\; \mathbf{s}\bigr] \in \mathbb{R}^{2D + 7},$$
   $$\begin{bmatrix} \mu_{k,v} \\ r_{k,v} \end{bmatrix} = \mathbf{W}_{\text{head},2}\,\operatorname{SiLU}\!\left(\operatorname{LayerNorm}_{\text{head}}\!\left(\mathbf{W}_{\text{head},1}\mathbf{z}_v + \mathbf{b}_{\text{head},1}\right)\right) + \mathbf{b}_{\text{head},2},$$
   $$\sigma_{k,v} = \ln\bigl(1 + \exp(r_{k,v})\bigr) + \sigma_{\min}, \qquad \sigma_{\min} = 10^{-3}\text{ ppm}.$$
4. **Ensemble Aggregation & Validation-Split Aleatoric Calibration**:
   Over $K = 4$ independently initialized members with validation-calibrated aleatoric scale $s$ (`c13_sigma_scale = 0.880`, `h1_sigma_scale = 0.970` via Student-$t$ $\nu = 5$ NLL):
   $$\mu_{\text{GNN},v} = \frac{1}{K}\sum_{k=1}^K \mu_{k,v}, \qquad \sigma^2_{\text{GNN},v} = \underbrace{\frac{s^2}{K}\sum_{k=1}^K \sigma_{k,v}^2}_{\text{calibrated aleatoric}} + \underbrace{\frac{1}{K}\sum_{k=1}^K (\mu_{k,v} - \mu_{\text{GNN},v})^2}_{\text{epistemic}}.$$

### 2.3 Training Objective, QAT & `FERRIC_NMRGNN_V1` Codec

- **Loss & Schedule**: Each member trains for `65` epochs (`AdamW`, `OneCycleLR` `max_lr = 3.5e-3`, `weight_decay = 1e-4`, `batch_size = 128`) minimizing outlier-robust Huber loss on $\mu$ (`F.smooth_l1_loss` with $\beta = 1.0\text{ ppm}$ for ${}^{13}\text{C}$, $\beta = 0.10\text{ ppm}$ for ${}^{1}\text{H}$) plus $0.10 \times \text{Student-}t(\nu = 5.0)$ NLL on detached residuals $(y - \operatorname{stopgrad}(\mu))^2 / (\nu \sigma^2)$. Straight-through symmetric per-row `int8` Quantization-Aware Training (`QAT`) activates for the final `25%` of epochs (`qat_start = 48`), and the best QAT checkpoint on validation MAE is retained.
- **Symmetric Per-Row `int8` Quantization (`QuantLinear`)**: Every linear weight matrix row $W_{r,:}$ is quantized to signed `i8` with scale $s_r = \max_c |W_{r,c}| / 127$ (or $1.0$ if zero) and $q_{r,c} = \operatorname{clamp}(\operatorname{round}(W_{r,c}/s_r), -127, 127)$, storing `weights_i8` (`[out * in]`), `scales` (`f32[out]`), and `bias` (`f32[out]`).
- **`FERRIC_NMRGNN_V1` Binary Wire Format (`crates/nmr-core/data/nmr_gnn_v1.bin`)**:
  - 52-byte little-endian header: magic `b"FNMRGN01"` (`8 B`), `version = 1u32` (`4 B`), `flags: u32` (`4 B`, bit 0 `FLAG_WEIGHTS_TRAINED`), `payload_len: u32` (`4 B`), raw `SHA-256(payload)` (`32 B`).
  - Payload (`1,164,024 B`): `GnnBundleMetadata` JSON (`train_records = 35422`, `val_mae_c13 = 1.1802`, `val_mae_h1 = 0.2017`), followed by `c13` ensemble (`K=4, D=96, L=6, sigma_scale=0.880`) and `h1` ensemble (`K=4, D=80, L=6, sigma_scale=0.970`).
  - Fail-closed guards: refuses `UntrainedWeights` unless explicit test opt-in is passed, verifies exact `SHA-256` checksum before reading tensors, rejects non-finite floats, and bounds bundle allocation (`MAX_BUNDLE_BYTES = 16 MiB`, `MAX_METADATA_BYTES = 1 MiB`, `MAX_LAYERS = 16`, `MAX_HIDDEN_DIM = 512`, `MAX_ENSEMBLE_MEMBERS = 16`).
  - **Artifact size & digest**: `1,164,076 B` (`1.110 MiB`), SHA-256 `629c4762d7a53a972b5a63e0aa73c520633093b55c24147f58da55f773f105a0`.

### 2.4 Embedded Pruned `ONMR v2` HOSE Table & Local Full Tables

- **Embedded Pruned `ONMR v2` (`crates/nmr-core/data/nmr_hose_v2.onmr`)**: Built exclusively from the `InChIKey-14` training split (`35,422` experimental records), retaining only high-specificity spheres `4..=6` with observation count `count >= 2`:
  - Entry counts: `126,731` general ${}^{13}\text{C}$, `41,632` general ${}^{1}\text{H}$, `19,840` solvent-specific ${}^{13}\text{C}$, `7,029` solvent-specific ${}^{1}\text{H}$ (`10 B/entry`: `u32` FNV-1a hash + `i16` centi-ppm shift + `u16` centi-ppm SD + `u16` count, plus `24 B` header).
  - General tables ingest all training spectra (`solvent_idx 0..=6`); solvent sub-tables ingest strictly known deuterated solvents (`solvent_idx < 6`: `CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`).
  - **Artifact size & digest**: `1,952,344 B` (`1.862 MiB`), SHA-256 `7164396291159ef2c78071f46c06b9d91a40d7bac00910488ece0a841f5f4b3d`.
  - **Total embedded static data (`nmr_gnn_v1.bin` + `nmr_hose_v2.onmr`)**: `3,116,420 B` (`2.972 MiB`, `<= 5.0 MB` budget).
- **Optional Local Full `ONMR v2` Tables**: Users with a local experimental SDF can generate a full `spheres 0..=6, count >= 1` table (`10,058,744 B` on the 80% train split) via `ferric chem --build-hose` and supply it via `--hose-table <path.onmr>` (or use `export_nmrshiftdb_features` for split-controlled benchmarks).

---

## 3. Exact Empirical-Bayes HOSE + GNN Inverse-Variance Ensemble

When predicting shifts in `NmrPredictorMode::Ensemble` (`nmr_predict.rs` and `inverse_variance_combine` in `scripts/build_nmr_shift_models.py`):

1. **Organic Domain Guard**: A connected component routes to the GNN only if all heavy atoms belong to `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` (no transition/alkali/lanthanide metals) and the graph fits `MAX_ATOMS` / `MAX_BONDS`. Metal-containing or out-of-domain components cleanly bypass the GNN to `HOSE` (`ShiftSource::Hose`) or empirical `Additivity` (`ShiftSource::Additivity`).
2. **Solvent-Canonical HOSE Query**: Before querying `solvent_c13` / `solvent_h1`, the input solvent string is canonicalized via `solvent_name_from_index(solvent_to_index(solvent))` when `solvent_idx < 6`, ensuring `"CDCl₃"` or `"chloroform"` matches `"CDCl3|..."` and `"DMSO"` matches `"DMSO-d6|..."`. Solvent-specific entries are preferred whenever `s_cnt >= 2 || base_cnt < 2`.
3. **Qualification Gate & Empirical-Bayes HOSE Predictive Variance**:
   A HOSE match $(\mu_{\text{HOSE}}, \sigma_{\text{raw}}, n, \ell)$ is fused with $(\mu_{\text{GNN}}, \sigma_{\text{GNN}})$ **only** when $\ell \ge \text{min\_level} = 4$ and $n \ge \text{min\_count} = 2$ (preventing noisy low-sphere `L0..L3` or singleton `n = 1` hits from corrupting GNN predictions):
   $$\sigma_{\text{prior}}(\text{13C}, \ell) = \begin{cases} 1.0 & \ell = 6 \\ 1.5 & \ell = 5 \\ 2.5 & \ell = 4 \end{cases}, \qquad \sigma_{\text{prior}}(\text{1H}, \ell) = \begin{cases} 0.12 & \ell = 6 \\ 0.18 & \ell = 5 \\ 0.28 & \ell = 4 \end{cases},$$
   $$\nu_0 = 2.0, \qquad \sigma_{\text{floor}}(\text{13C}) = 0.50\text{ ppm}, \qquad \sigma_{\text{floor}}(\text{1H}) = 0.06\text{ ppm},$$
   $$\sigma^2_{\text{HOSE,eff}} = \left(\frac{(n - 1)\,\sigma_{\text{raw}}^2 + \nu_0\,\sigma_{\text{prior}}^2}{(n - 1) + \nu_0}\right)\left(1 + \frac{1}{n}\right) + \sigma_{\text{floor}}^2.$$
   Notice that $(1 + 1/n)$ supplies Student-$t$/normal posterior-predictive inflation at small $n$, while $\nu_0 \sigma_{\text{prior}}^2$ prevents $n = 2$ near-duplicate entries from collapsing to zero variance and overwhelming the GNN.
4. **Precision-Weighted Fusion & Mixture Disagreement Variance Inflation**:
   $$\tau_g = \frac{1}{\max(\sigma_{\text{GNN}}, 10^{-3})^2}, \qquad \tau_h = \frac{1}{\sigma^2_{\text{HOSE,eff}}}, \qquad w_g = \frac{\tau_g}{\tau_g + \tau_h}, \qquad w_h = \frac{\tau_h}{\tau_g + \tau_h},$$
   $$\mu_{\text{ens}} = w_g\,\mu_{\text{GNN}} + w_h\,\mu_{\text{HOSE}}, \qquad \sigma_{\text{ens}} = \sqrt{\frac{1}{\tau_g + \tau_h} + w_g\,w_h\,(\mu_{\text{GNN}} - \mu_{\text{HOSE}})^2}.$$
   The mixture disagreement term $+ w_g w_h (\mu_{\text{GNN}} - \mu_{\text{HOSE}})^2$ automatically widens the reported predictive $\pm\sigma_{\text{ens}}$ whenever the graph neural network and the empirical HOSE database disagree.
5. **Symmetry Equivalence Aggregation**: Across symmetry-equivalent atoms (`env.symmetry_class`), both $\mu$ and $\sigma$ are **averaged** directly (never divided by $\sqrt{k}$, because symmetry-equivalent shifts share the same systematic model/solvent error).
6. **Labile Exchangeable Protons**: For ${}^{1}\text{H}$ in exchanging solvents (`D2O`, `CD3OD`, `MeOD`, `Methanol-d4`, `Deuterium oxide`), labile `OH`/`NH`/`SH` protons are omitted as deuterium-exchanged; in non-exchanging solvents they are marked `broad = true` (`br s`).

---

## 4. Dataset Audit & Zero-Leakage Protocol

Source file: `NMRShiftDB2` `nmrshiftdb2withsignals.sd` processed strictly by `crates/nmr-core/examples/export_nmrshiftdb_features.rs` (zero calculated spectra allowed in training, validation, test, or HOSE tables):

| Audit Metric | Count | Rule / Notes |
| :--- | ---: | :--- |
| Total SDF records scanned | `58,187` | `parse_errors = 0` |
| Skipped: superatoms / radicals | `0` / `0` | Rejected prior to graph featurization |
| Skipped: unsupported elements | `1,051` | Heavy atoms outside supported organic/organosilicon/boron/halogen set |
| Skipped: disconnected (salts / mixtures) | `1,164` | Multi-component SDF records excluded |
| Skipped: heavy-atom size out of range | `335` | Requires `2 <= n_heavy <= 64` |
| Total spectra encountered | `60,537` | Multi-spectrum SDF records unpacked individually |
| **Rejected: calculated spectra** | **`8,302`** | Any spectrum with `Program`, `NMRProgram`, `NMRMethod`, `NMRBasisSet`, `GeomMethod`, or `GeomBasisSet` tags strictly excluded |
| Rejected: invalid solvent / no assigned shifts | `0` / `7` | `"Unreported"` / `"Unknown"` / omitted solvent mapped to `Other` (`6`) |
| **Exported experimental records** | **`44,277`** | `351,512` ${}^{13}\text{C}$ shifts; `121,656` ${}^{1}\text{H}$ shifts; `743,968` nodes; `1,569,570` directed edges |
| Unique `InChIKey-14` structures | `41,136` | `42,713` unique `(InChIKey-14, solvent_idx)` pairs (`1,564` replicate-key/solvent, `1,577` multi-solvent) |

### Deterministic 80/10/10 Split Disjointness (`seed = 20260419`)

| Split Protocol | Grouping Key | Train | Val | Test | Grouping-Key Overlap `(train∩test, train∩val, val∩test)` | `InChIKey-14` Overlap `(train∩test, train∩val, val∩test)` |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **InChIKey-14 Split** *(shipped weights & HOSE)* | `inchikey14` | `35,422` | `4,428` | `4,427` | `(0, 0, 0)` | `(0, 0, 0)` |
| **Murcko Scaffold Split** *(structural generalization)* | `scaffold_key` | `35,448` | `4,437` | `4,392` | `(0, 0, 0)` | `(3, 6, 0)` |

---

## 5. Held-Out Per-Atom Ablation Benchmarks & Parity

All metrics below are reproduced verbatim from `benchmark_report.json` (`scripts/build_nmr_shift_models.py`).

### 5.1 PyTorch-vs-Rust `int8` Forward Parity (`100` Random Test Molecules)

| Split | Molecules | ${}^{13}\text{C}$ Atoms | ${}^{1}\text{H}$ Atoms | Max ${}^{13}\text{C}$ $\|\Delta\mu\|$ (ppm) | Max ${}^{13}\text{C}$ $\|\Delta\sigma\|$ (ppm) | Max ${}^{1}\text{H}$ $\|\Delta\mu\|$ (ppm) | Max ${}^{1}\text{H}$ $\|\Delta\sigma\|$ (ppm) | Gate (`< 1e-3 ppm`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **InChIKey-14** | `100` | `827` | `290` | `5.341e-5` | `4.163e-5` | `2.742e-6` | `1.598e-6` | **PASS** (`5.341e-5`) |
| **Scaffold** | `100` | `814` | `379` | `5.086e-5` | `2.921e-5` | `4.450e-6` | `1.642e-6` | **PASS** (`5.086e-5`) |

### 5.2 Held-Out `InChIKey-14`-Disjoint Ablation (`K = 4`, `65` Epochs, Shipped Artifacts)

#### ${}^{13}\text{C}$ Held-Out Test Set (`n_total = 35,402`)

| Predictor | Coverage | MAE (ppm) | RMSE (ppm) | MedAE (ppm) | P95 AE (ppm) | Max AE (ppm) | `1σ` Cov | `2σ` Cov | Mean `σ` (ppm) | Gaussian NLL |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOSE full` (train-only) | `100.0%` | `2.3736` | `4.9634` | `0.9700` | `8.8600` | `153.590` | `54.21%` | `75.83%` | `2.1325` | `74.666` |
| `HOSE pruned` (`L4..6, n>=2`) | `41.24%` (`14,599`) | `0.9445` | `1.7803` | `0.4300` | `3.6500` | `46.050` | `45.91%` | `69.01%` | `0.7347` | `69.341` |
| `GNN only (int8)` | `100.0%` | `1.1928` | `2.2574` | `0.6287` | `4.1565` | `149.731` | `64.94%` | `87.53%` | `1.1191` | `2.338` |
| `GNN + HOSE_full` | `100.0%` | `1.1819` | `2.2488` | `0.6197` | `4.1430` | `149.731` | `65.24%` | `87.61%` | `1.1036` | `2.317` |
| **`GNN + HOSE_pruned` (shipped)** | **`100.0%`** | **`1.1787`** | **`2.2443`** | **`0.6160`** | **`4.1379`** | `149.731` | **`65.27%`** | **`87.68%`** | `1.1016` | **`2.312`** |

#### ${}^{1}\text{H}$ Held-Out Test Set (`ALL_1H n_total = 11,468`, `1H C-H n = 10,861`, `1H X-H labile n = 607`)

| Subset / Predictor | `n` | Coverage | MAE (ppm) | RMSE (ppm) | MedAE (ppm) | P95 AE (ppm) | Max AE (ppm) | `1σ` Cov | `2σ` Cov | Mean `σ` (ppm) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALL_1H` · `HOSE full` | `11,468` | `100.0%` | `0.2720` | `0.5518` | `0.1100` | `1.1420` | `7.000` | `64.66%` | `85.36%` | `0.2744` |
| `ALL_1H` · `HOSE pruned` | `11,468` | `45.40%` (`5,207`) | `0.1382` | `0.3192` | `0.0600` | `0.4900` | `5.050` | `62.95%` | `85.79%` | `0.1298` |
| `ALL_1H` · `GNN only (int8)` | `11,468` | `100.0%` | `0.2073` | `0.4489` | `0.0920` | `0.7593` | `8.769` | `64.68%` | `86.44%` | `0.1805` |
| `ALL_1H` · `GNN + HOSE_full` | `11,468` | `100.0%` | `0.2035` | `0.4459` | `0.0886` | `0.7445` | `8.769` | `64.52%` | `86.27%` | `0.1726` |
| **`ALL_1H` · `GNN + HOSE_pruned`** | `11,468` | **`100.0%`** | **`0.2034`** | **`0.4462`** | **`0.0883`** | **`0.7464`** | `8.769` | **`64.39%`** | **`86.19%`** | `0.1708` |
| `1H C-H (non-labile)` · `GNN only` | `10,861` | `100.0%` | `0.1672` | `0.2945` | `0.0857` | `0.6045` | `4.992` | `65.02%` | `86.89%` | `0.1547` |
| **`1H C-H (non-labile)` · `GNN + HOSE_pruned`** | `10,861` | **`100.0%`** | **`0.1629`** | **`0.2901`** | **`0.0824`** | **`0.5906`** | `4.992` | **`64.83%`** | **`86.71%`** | `0.1472` |
| `1H X-H (labile OH/NH/SH)` · `GNN only` | `607` | `100.0%` | `0.9255` | `1.5019` | `0.4595` | `3.3135` | `8.769` | `58.48%` | `78.42%` | `0.6435` |
| `1H X-H (labile OH/NH/SH)` · `GNN + HOSE_pruned` | `607` | `100.0%` | `0.9280` | `1.5021` | `0.4374` | `3.3135` | `8.769` | `56.51%` | `76.77%` | `0.5927` |

#### Solvent & Chemical-Class Breakdown (`InChIKey-14`, `GNN + HOSE_pruned`)

| Stratum | ${}^{13}\text{C}$ `n` | ${}^{13}\text{C}$ MAE | ${}^{13}\text{C}$ RMSE | ${}^{13}\text{C}$ `1σ`/`2σ` | ${}^{1}\text{H}$ `n` | ${}^{1}\text{H}$ MAE | ${}^{1}\text{H}$ RMSE | ${}^{1}\text{H}$ `1σ`/`2σ` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **`KNOWN_SOLVENTS_ALL (<6)`** | `5,784` | `1.3954` | `2.5274` | `64.8% / 86.5%` | `1,518` | `0.1667` | `0.3829` | `63.5% / 84.5%` |
| `CDCl3` | `4,002` | `1.3384` | `2.4639` | `66.0% / 87.3%` | `1,021` | `0.1423` | `0.3014` | `63.4% / 83.7%` |
| `DMSO-d6` | `605` | `1.4873` | `2.6279` | `60.2% / 83.8%` | `119` | `0.2882` | `0.7015` | `70.6% / 86.6%` |
| `CD3OD` | `625` | `1.6950` | `3.0235` | `61.3% / 84.2%` | `118` | `0.1571` | `0.2346` | `59.3% / 87.3%` |
| `D2O` | `141` | `1.7702` | `2.6501` | `53.9% / 78.0%` | `171` | `0.1854` | `0.4798` | `66.1% / 86.0%` |
| `Acetone-d6` | `322` | `1.1935` | `2.0185` | `70.2% / 90.1%` | `81` | `0.2633` | `0.5469` | `58.0% / 84.0%` |
| `C6D6` | `89` | `1.3657` | `2.2697` | `64.0% / 82.0%` | `8` | `0.2431` | `0.3821` | `37.5% / 75.0%` |
| `Other` (Unreported / Mixed) | `29,618` | `1.1364` | `2.1847` | `65.4% / 87.9%` | `9,950` | `0.2089` | `0.4551` | `64.5% / 86.5%` |
| Class: `aromatic` | `15,508` | `1.0234` | `1.8178` | `66.3% / 88.6%` | `3,119` | `0.1506` | `0.3086` | `67.2% / 88.1%` |
| Class: `sp3_aliphatic_C` | `9,838` | `1.1789` | `2.1237` | `66.3% / 87.3%` | `4,214` | `0.1471` | `0.2566` | `63.6% / 86.0%` |
| Class: `sp3_alpha_ONF` | `4,850` | `1.2556` | `3.0019` | `62.8% / 86.8%` | `2,766` | `0.2009` | `0.3595` | `64.5% / 86.7%` |
| Class: `carbonyl` | `2,112` | `1.2471` | `2.0023` | `62.7% / 86.6%` | `51` | `0.2798` | `0.5536` | `74.5% / 88.2%` |
| Class: `sp2_alkene_other` | `2,564` | `1.8872` | `3.1680` | `61.7% / 86.0%` | `805` | `0.2477` | `0.4571` | `62.5% / 84.2%` |
| Class: `sp` | `530` | `1.3127` | `3.0077` | `67.0% / 89.1%` | `14` | `0.2450` | `0.3636` | `42.9% / 85.7%` |
| Class: `heteroatom_attached` | `—` | `—` | `—` | `—` | `499` | `0.9409` | `1.5285` | `55.3% / 76.6%` |

### 5.3 Held-Out Murcko `scaffold`-Disjoint Ablation (`K = 3`, `45` Epochs)

| Nucleus / Subset | Model | `n` | Coverage | MAE (ppm) | RMSE (ppm) | MedAE (ppm) | `1σ` Cov | `2σ` Cov |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| ${}^{13}\text{C}$ | `HOSE full` | `37,259` | `100.0%` | `3.0141` | `5.7574` | `1.4000` | `53.17%` | `75.46%` |
| ${}^{13}\text{C}$ | `HOSE pruned` | `37,259` | `32.09%` (`11,958`) | `0.9780` | `1.6800` | `0.5000` | `46.76%` | `68.56%` |
| ${}^{13}\text{C}$ | `GNN only (int8)` | `37,259` | `100.0%` | `1.5216` | `2.6203` | `0.8565` | `65.74%` | `88.63%` |
| ${}^{13}\text{C}$ | `GNN + HOSE_full` | `37,259` | `100.0%` | `1.5154` | `2.6172` | `0.8525` | `65.13%` | `88.44%` |
| **${}^{13}\text{C}$** | **`GNN + HOSE_pruned`** | `37,259` | **`100.0%`** | **`1.5142`** | **`2.6160`** | **`0.8513`** | **`65.11%`** | **`88.44%`** |
| ${}^{13}\text{C}$ (`KNOWN_SOLVENTS_ALL`) | `GNN + HOSE_pruned` | `6,953` | `100.0%` | `1.5017` | `2.5958` | `0.8125` | `67.91%` | `90.03%` |
| ${}^{1}\text{H}$ (`ALL_1H`) | `HOSE full` | `13,656` | `100.0%` | `0.3404` | `0.6670` | `0.1600` | `59.39%` | `81.61%` |
| ${}^{1}\text{H}$ (`ALL_1H`) | `HOSE pruned` | `13,656` | `35.44%` (`4,840`) | `0.1510` | `0.3699` | `0.0700` | `57.64%` | `80.95%` |
| ${}^{1}\text{H}$ (`ALL_1H`) | `GNN only (int8)` | `13,656` | `100.0%` | `0.2526` | `0.5217` | `0.1295` | `65.36%` | `88.58%` |
| ${}^{1}\text{H}$ (`ALL_1H`) | `GNN + HOSE_pruned` | `13,656` | `100.0%` | `0.2480` | `0.5198` | `0.1245` | `64.46%` | `87.93%` |
| ${}^{1}\text{H}$ (`1H C-H non-labile`) | `GNN + HOSE_pruned` | `13,094` | `100.0%` | `0.2114` | `0.3793` | `0.1180` | `64.90%` | `88.19%` |
| ${}^{1}\text{H}$ (`1H X-H labile`) | `GNN + HOSE_pruned` | `562` | `100.0%` | `1.1009` | `1.7925` | `0.6269` | `54.09%` | `82.03%` |
| ${}^{1}\text{H}$ (`KNOWN_SOLVENTS_ALL`) | `GNN + HOSE_pruned` | `1,361` | `100.0%` | `0.1875` | `0.4796` | `0.0981` | `67.01%` | `90.15%` |
| ${}^{1}\text{H}$ (`CDCl3`) | `GNN + HOSE_pruned` | `799` | `100.0%` | `0.1366` | `0.2288` | `0.0791` | `69.84%` | `91.61%` |

Notice the uncertainty calibration improvement over standalone HOSE: uncalibrated `HOSE full` covers only `54.21%` (`1σ`) / `75.83%` (`2σ`) on ${}^{13}\text{C}$ `InChIKey-14` (`53.17% / 75.46%` scaffold), whereas `GNN + HOSE_pruned` achieves **`65.27%` (`1σ`) / `87.68%` (`2σ`)** on ${}^{13}\text{C}$ (`65.11% / 88.44%` scaffold) and **`64.83%` (`1σ`) / `86.71%` (`2σ`)** on ${}^{1}\text{H}$ C–H (`64.90% / 88.19%` scaffold), close to the ideal Gaussian/Student-$t$ `68% / 95%` intervals.

---

## 6. CLI Contract & Reproducibility Commands

### User CLI (`ferric chem`)

```bash
# Default Ensemble (GNN + embedded pruned ONMR v2 HOSE + Additivity fallback) with per-signal Source and +/- sigma
ferric chem --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" --solvent CDCl3 --mhz 600 --predictor ensemble --details

# Ablate individual prediction engines or load external full ONMR v2 / GNN bundles
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --solvent DMSO-d6 --predictor gnn --details
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --hose-table ./local_full.onmr --gnn-weights ./custom_gnn.bin --predictor hose --details
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --predictor additivity --details

# Build optional local full ONMR v2 HOSE table from a local SDF, or evaluate against an experimental SDF
ferric chem --build-hose --in ./nmrshiftdb2withsignals.sd --out ./local_full.onmr
ferric chem --eval --in ./heldout_exp.sd --predictor ensemble
```

### Reproducible Training & Feature Export Pipeline

```bash
# 1. Export bit-exact 44/14/7 graph tensors and 6-sphere HOSE hashes from NMRShiftDB2 experimental SDF
cargo +1.100.0 run --release -p nmr-core --example export_nmrshiftdb_features -- \
  --sdf ./scratch/nmrshiftdb2/nmrshiftdb2withsignals.sd \
  --out-dir ./scratch/nmrshiftdb2/features_full

# 2. Train 13C/1H GINE ensembles, build train-only ONMR v2 tables, verify Rust parity, and write benchmark_report.json
uv run --with torch --with numpy scripts/build_nmr_shift_models.py \
  --features-dir ./scratch/nmrshiftdb2/features_full \
  --gnn-engine-manifest ./Cargo.toml \
  --target-dir ./target \
  --scratch-dir ./scratch/nmrshiftdb2/run_full \
  --out-bundle crates/nmr-core/data/nmr_gnn_v1.bin \
  --out-hose crates/nmr-core/data/nmr_hose_v2.onmr
```

---

## 7. Honest Scope & Known Limitations

1. **2D Topological Graph Stereochemistry & Diastereotopic Protons**: `NmrGraphFeatures` encodes 2D bonding topology and CIP `(E)/(Z)` double-bond geometry (`edge_attr[11..14]`), without 3D coordinates, conformer ensembles, or chiral-center `(R)/(S)` splitting. Consequently, diastereotopic methylene protons (e.g., $\text{CH}_2$ adjacent to a stereocenter) share a single heavy-atom node and receive a single averaged ${}^{1}\text{H}$ shift rather than resolved $\delta_{H_a}$ vs $\delta_{H_b}$.
2. **Conformer, Concentration, pH & Labile `X-H` Scatter**: On held-out ${}^{1}\text{H}$ spectra, labile heteroatom-bound protons (`OH`, `NH`, `SH`; `5.3%` of targets) exhibit `MAE = 0.9280 ppm` and `RMSE = 1.5021 ppm` (`InChIKey-14` split) because exchangeable shifts depend strongly on concentration, trace water/acid, temperature, and intermolecular hydrogen bonding absent from 2D molecular graphs.
3. **Database Label Outliers**: Rare extreme residuals (`max_ae = 149.7 ppm` ${}^{13}\text{C}$, `8.77 ppm` ${}^{1}\text{H}$) reflect residual mis-assigned or mistyped entries in community-contributed `NMRShiftDB2` depositions; Huber + Student-$t(\nu = 5)$ training prevents those typos from biasing median/MAE accuracy (`MedAE = 0.6160 ppm` ${}^{13}\text{C}$, `0.0824 ppm` ${}^{1}\text{H}$ C–H).
4. **Organometallic & Exotic Elements**: Complexes containing transition metals, lanthanides, or elements outside `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` intentionally bypass `NmrGnnBundle` and fall back to HOSE lookup or empirical additivity rules (`ShiftSource::Hose` / `ShiftSource::Additivity`).
