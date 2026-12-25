# 22. Small-Molecule ¹H and ¹³C NMR Chemical Shift Prediction (`FERRIC_NMRGNN_V2 + HOSE + Additivity`)

> **Validation Scope & Previously Viewed Test Split Disclosure**: Quantitative training and evaluation figures in this specification derive from strictly experimental `NMRShiftDB2` records (`44,279` exported records across `41,136` unique `InChIKey-14` structures; `8,302` spectra flagged as calculated by SDF metadata strictly excluded). All Round-2 architecture, loss, feature, HOSE fusion, and uncertainty-calibration choices were selected using 3-fold molecule-grouped cross-validation on `R2_DEV` (`33,266` `InChIKey-14` / `35,875` records, strictly disjoint from all `7,870` Round-1 test `InChIKey-14`s). Model commit `3db8a88` and the evaluated release binary preceded all Step C evaluations; `R3_FREEZE_MANIFEST.json` was initially written (`e43ee95d...`) before Attempt 0, then rewritten after Attempt 0 (`1a6f7ccc...`) and after Run 1 (`d57fb7b9...`), with full chronology recorded in `R3_FREEZE_MANIFEST_CORRECTION_20261130_R5.json` (`64899d67...`, superseding `a1c12868...`). All four evaluation cohorts (full `InChIKey-14` with `4,427` records from Round 1; Murcko `scaffold_key` with `4,393` records from Round 1; `ZERO_LEAKAGE_SHARED_TEST` with `1,528` `InChIKey-14` / `1,538` records from Round 2; and `NEW_2024_EXTERNAL_NMRNET_TEST` with `297` `InChIKey-14` / `299` records from Round 2, labeled **not overlap-free** for NMRNet) are **previously viewed** cohorts that were NOT used for hyperparameter tuning, sigma scaling, or model selection in Round 3.

---

## 1. Clean-Room Provenance & Literature Citations

Original clean-room specification for FERRIC small-molecule 1D ${}^{1}\text{H}$ and ${}^{13}\text{C}$ NMR chemical shift prediction (`crates/nmr-core/src/chem_analyt/nmr_gnn.rs`, `crates/nmr-core/src/chem_analyt/nmr_predict.rs`, `crates/nmr-core/src/chem_assign.rs`, `crates/nmr-core/examples/export_nmrshiftdb_features.rs`, `scripts/build_nmr_shift_models.py`). Zero source code, binaries, or pre-trained weight files from any proprietary, academic-restricted, or copyleft (`GPL`/`AGPL`) prediction suite were inspected or incorporated. All algorithms derive directly from peer-reviewed publications and `NMRShiftDB2` Open Content Data:

1. **Deep Graph Neural Network NMR Shift & Uncertainty Prediction**:
   - Jonas, E. & Kuhn, S. (*J. Cheminform.* **2019**, 11, 50) - rapid molecular-graph prediction of ${}^{1}\text{H}$/${}^{13}\text{C}$ NMR shifts with calibrated predictive uncertainty.
   - Han, J., Kang, H., Kang, S., Kwon, Y., Lee, D. & Choi, Y.-S. (*Phys. Chem. Chem. Phys.* **2022**, 24(43), 26870-26878, `doi:10.1039/d2cp04542g`) - scalable edge-aware graph neural network for NMR chemical shift prediction.
2. **Graph Message Passing (`GINE`) & Jumping Knowledge**:
   - Xu, K., Li, C., Tian, Y., Sonobe, T., Kawarabayashi, K. & Jegelka, S. (*ICML* **2018**) - Representation Learning on Graphs with Jumping Knowledge Networks.
   - Xu, K., Hu, W., Leskovec, J. & Jegelka, S. (*ICLR* **2019**) - How Powerful are Graph Neural Networks? (`GIN`).
   - Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V. & Leskovec, J. (*ICLR* **2020**) - Strategies for Pre-training Graph Neural Networks (`GINE` edge-conditioned message passing).
3. **Heteroscedastic Deep Ensembles, Normalization & Activations**:
   - Nix, D. A. & Weigend, A. S. (*IEEE ICNN* **1994**); Lakshminarayanan, B., Pritzel, A. & Blundell, C. (*NeurIPS* **2017**) - dual-head $(\mu, \sigma)$ Deep Ensembles decomposing aleatoric variance and epistemic disagreement.
   - Ba, J. L., Kiros, J. R. & Hinton, G. E. (*arXiv:1607.06450* **2016**) - Layer Normalization.
   - Ramachandran, P., Zoph, B. & Le, Q. V. (*arXiv:1710.05941* **2017**) - SiLU / Swish nonlinearity.
4. **Topological HOSE Substructure Codes & Additivity Fallbacks**:
   - Bremser, W. (*Anal. Chim. Acta* **1978**, 103(4), 355-365) - Hierarchically Ordered Spherical Environment (`HOSE`) 6-sphere topological codes.
   - Morgan, H. L. (*J. Chem. Doc.* **1965**, 5, 107-113) - extended-connectivity topological symmetry classes.
   - Grant, D. M. & Paul, E. G. (*J. Am. Chem. Soc.* **1964**, 86, 2984-2990); Pascual, C., Meier, J. & Simon, W. (*Helv. Chim. Acta* **1966**, 49, 164-168); Lindeman, L. P. & Adams, J. Q. (*Anal. Chem.* **1971**, 43, 1245-1252); Dorman, D. E., Jautelat, M. & Roberts, J. D. (*J. Org. Chem.* **1971**, 36, 2757-2766); Kalinowski, H.-O., Berger, S. & Braun, S. (*Carbon-13 NMR Spectroscopy*, Wiley **1988**); Silverstein, R. M., Webster, F. X. & Kiemle, D. J. (*Spectrometric Identification of Organic Compounds*, 7th ed., Wiley **2005**); Pretsch, E., Bühlmann, P. & Badertscher, M. (*Structure Determination of Organic Compounds*, 4th ed., Springer **2009**) - empirical substituent additivity rules (`ShiftSource::Additivity`), literature-initialized and tuned on `R2_DEV` with Round-3 `R2-P1-2` canonical ring symmetry.
5. **Open Experimental Spectral Dataset, Scaffold Splitting & External Benchmark**:
   - Steinbeck, C., Krause, S. & Kuhn, S. (*J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733-1739); Kuhn, S. & Schlörer, N. E. (*Magn. Reson. Chem.* **2015**, 53(8), 582-589) - `NMRShiftDB2` Open Content Data experimental spectra (`nmrshiftdb2withsignals.sd`).
   - Bemis, G. W. & Murcko, M. A. (*J. Med. Chem.* **1996**, 39, 2887-2893) - 2D ring-and-linker molecular framework keys (`scaffold_key`) for scaffold-disjoint generalization testing.
   - Zhou, G., Gao, Z., Ding, Q., Zheng, H., Xu, H., Wei, Z., Zhang, L. & Ke, G. (*ICLR* **2023**) - Uni-Mol 3D representation framework (backbone of external `NMRNet` baseline).
   - Xu, F., Guo, W., Wang, F., Yao, L., Wang, H., Tang, F., Gao, Z., Zhang, L., E, W., Tian, Z.-Q. & Cheng, J. (*Nat. Comput. Sci.* **2025**, 5(4), 292-300, `doi:10.1038/s43588-025-00783-z`, `arXiv:2408.15681`) - *"Toward a unified benchmark and framework for deep learning-based prediction of nuclear magnetic resonance chemical shifts"* (`NMRNet`, MIT code / CC-BY-4.0 Zenodo `13317524` & `19142375`), evaluated **strictly externally** as a head-to-head comparison baseline. Neither `NMRNet` source code nor `NMRNet` weights are embedded, adapted, or linked in FERRIC.

---

## 2. Three-Tier Architecture & `FERRIC_NMRGNN_V2`

Small-molecule ${}^{1}\text{H}$ and ${}^{13}\text{C}$ shift prediction (`nmr_core::octet_analyt::nmr_predict` + `nmr_gnn`) integrates three complementary estimators behind `NmrPredictorMode` (`Ensemble`, `GnnOnly`, `HoseOnly`, `Additivity`), recording exact per-signal provenance via `ShiftSource`:

| `ShiftSource` | Trigger Condition | `sphere_level` | Uncertainty Model |
| :--- | :--- | :---: | :--- |
| `Ensemble` (`"ensemble"`) | Organic heavy-atom component + `ONMR v2` HOSE hit with `level >= 4` and `count >= 2` (`X-H` also requires matching known solvent) | `4..=6` | Precision-weighted GNN + Empirical-Bayes HOSE fusion with mixture disagreement variance inflation |
| `Gnn` (`"gnn"`) | Organic heavy-atom component (`NmrGnnBundle`) without qualifying `>= L4, n >= 2` HOSE hit (or `--predictor gnn`) | `0` | Calibrated `K = 4` `FERRIC_NMRGNN_V2` Deep Ensemble `xh_sd_scale * sqrt(sigma_scale^2 * mean(sigma_k^2) + var(mu_k))` |
| `Hose` (`"hose"`) | `--predictor hose` (when covered), or HOSE table hit on a metal/out-of-domain component bypassed by the GNN | `0..=6` | Empirical-Bayes shrunk predictive SD with `(1 + 1/n)` and `sigma_floor` |
| `Additivity` (`"additivity"`) | `--predictor additivity`, or fallback when the active engine(s) cannot cover the atom (marked `[fallback: additivity]` in CLI output) | `0` | Class-calibrated fallback `sd_ppm` (`2.5-5.0 ppm` ${}^{13}\text{C}$, `0.25-0.45 ppm` ${}^{1}\text{H}$) |

### 2.1 Order-Invariant V2 Graph Extraction (`NODE_FEAT_DIM_V2 = 92`, `EDGE_FEAT_DIM_V2 = 18`, `SOLVENT_DIM = 7`)

`try_extract_nmr_graph_features_v2` builds on the base `44`-dim node / `14`-dim edge representation (`try_extract_nmr_graph_features`, DoS bounds `MAX_ATOMS = 512`, `MAX_BONDS = 2048` at inference and `ferric chem --eval` / `--build-hose`; `2 <= n_heavy <= 128` default during `export_nmrshiftdb_features` via `--max-heavy-atoms <N>` in `2..=512`, previously `64` in `v0.19.0`-`v0.19.2`) with two Round-1 correctness fixes and rich V2 chemical descriptors:

1. **Stereo & Atom/Bond-Order Invariance Fixes (`P1-5`, `P1-6`, `R2-P1-1`, `R2-P1-2`)**:
   - **CIP `(E)/(Z)` Double-Bond Geometry (`P1-5`)**: `crates/nmr-core/src/lib.rs` and `nmr_gnn.rs` derive `edge_attr[11..14]` directly from `cip.bonds` whenever double-bond stereochemistry is specified, eliminating SMILES-spelling differences across trisubstituted alkenes (e.g., methyl angelate spellings).
   - **Order-Independent Ring Features & Canonical Aromaticity (`P1-6`, `R2-P1-1`, `R2-P1-2`, `R4-P1-3`)**: `heavy_sssr_rings` collects **all** shortest cycles per bond rather than keeping a single arbitrary cycle when ring paths tie (`P1-6`, changing ring features on `406` bridged/cage records / `1,417` atoms). Atom-order and bond-line order invariance across arbitrary atom/bond-shuffled V2000 Molfiles (`4,278` `InChIKey-14` molecules x `8` orders + `4,319` `Scaffold` molecules x `3` orders) was completed in Round 3 via canonical aromaticity (`R2-P1-1`, updating `587` of `44,279` exported records) and canonical ring additivity symmetry (`R2-P1-2`); on the `25`-molecule targeted suite (`part1_targeted_report.json`), **all 25 passed the 24-order line-order tests, and 23 of 25 passed the SMILES and Kekule comparisons** (the two SMILES and Kekule failures across all four modes are `N-phenylsydnone` in its alternate formal-charge form and conjugated macrocycle `2296`). **Scope caveat (`R3-P1-1`)**: the `4,278`-molecule sweep kept each Molfile's original Kekule bond orders; an independent 3-variant RDKit Kekule check (`V0190_R3_CLAUDE_VERDICT.md`) showed predictions still change with Kekule form on `6 / 4,278` `InChIKey-14` (`4` additivity) and `16 / 4,319` `Scaffold` (`15` additivity) molecules (`20` unique `GNN+HOSE` molecules: `17` conjugated macrocycles such as porphyrins/`2296` up to `19.6 ppm` ${}^{13}\text{C}$, and `3` selenopyryliums up to `1.52 ppm` ${}^{1}\text{H}$; e.g., `CC1=CC=CC=[Se+]1` vs `CC1=[Se+]C=CC=C1` gives `169.8 vs 196.0 ppm` = `26.2 ppm` ${}^{13}\text{C}$; `Te+` analogues route through additivity and also differ; `N-phenylsydnone` alternate zwitterionic formal-charge Lewis SMILES `[O-]C1=C[N+](Ph)=NO1` vs `O=C1C=[N+](Ph)[N-]O1` also differ). Per maintainer decision (`2026-11-30`), the Kekule code fix for conjugated macrocycles and `Se+`/`Te+` rings is deferred to `v0.19.1` (`T25.0`). Note (`P2-14`): FERRIC's internal 14-char structural key `compute_inchikey_stub` remains atom-order-sensitive for uncanonicalized caller inputs and is never used as a canonical InChIKey; ring detection covers cycles up to `5..=24` heavy atoms, and predictions depend on the supplied SMILES tautomer/protonation state.
<!-- V0190-SYNC:BEGIN spec22_invariance_summary -->
- **Post-Retrain 4,278-Molecule Atom- and Bond-Line Order Invariance Audit (`HEAD` `3db8a88`, same Kekule form)**: Across `4,278` `InChIKey-14` test molecules (`46,870` target atom rows per ordering) with atom and bond lines shuffled `8` times BEFORE parsing while keeping each record's supplied Kekule form fixed, `eps > 1e-6` changing molecules = **`0`** and formatted `2f/4f` changing molecules = **`0`** across all 4 modes (`ensemble`, `gnn`, `hose`, `additivity`), with `0` `ShiftSource` mismatches, `max_13c_delta = 0.0`, `max_1h_delta = 0.0` (`1` molecule `mol_id=10929` shows `max_sd_delta = 3.364e-07` in raw `f64` < `1e-6` under `ensemble`/`gnn`, `0.0` in `hose`/`additivity`). Separately, an independent 3-variant RDKit Kekule check (`V0190_R3_CLAUDE_VERDICT.md`) found `6 / 4,278` `InChIKey-14` (`4` additivity) and `16 / 4,319` `Scaffold` (`15` additivity) molecules (`20` unique `GNN+HOSE` molecules: `17` conjugated macrocycles such as porphyrins/`2296` up to `19.6 ppm` `13C`, plus `3` selenopyryliums up to `1.52 ppm` `1H`; `CC1=CC=CC=[Se+]1` vs `CC1=[Se+]C=CC=C1` gives `169.8 vs 196.0 ppm` = `26.2 ppm` `13C`; `Te+` rings use additivity fallback; `N-phenylsydnone` alternate formal-charge Lewis SMILES differ). Code fix is deferred to `v0.19.1` (`T25.0`).
<!-- V0190-SYNC:END spec22_invariance_summary -->
2. **92-Dimensional Node Features (`x_node`, `f32`)**:
   - `[0..44]`: Base V1 features (12 elements `C, N, O, F, P, S, Cl, Br, I, Si, B, Other`, 5 attached-H bins, 5 heavy-degree bins, 3 formal-charge bins, 4 hybridization flags, aromaticity, 6 SSSR ring/size flags, ring fusion, $\pi$-conjugation, 6 local motifs).
   - `[44..55]`: 11 mutually exclusive `X-H`/`C-H` sub-classes for proton-bearing heavy atoms (carboxylic/amide/phenolic/enolic/alcohol `OH`, amide/aromatic/sulfonamide/aniline/aliphatic `NH`, `SH`, and `CH`).
   - `[55..63]`: Exact BFS intramolecular H-bond chelate motifs (`2`, `3`, `4`-bond donor-acceptor paths, conjugated 3/4-bond chelate paths, O/N acceptor flags, and acceptor participation).
   - `[63..80]`: Clamped shortest topological distances (`0..=4`) to nearest aromatic atom, carbonyl carbon, and heteroatom, plus normalized 2-hop and 3-hop aromatic neighbor counts.
   - `[80..92]`: Normalized neighbor counts (`C, N, O, S, halogen, pi-on-N/O`), adjacent strong EWG (`NO2`, `SO/SO2`, `sp` triple), 2-hop heteroaromatic flag, bridgehead/fused-ring flag, aromatic 5/6-ring flags, and $\alpha$-$sp$ flag.
3. **18-Dimensional Directed Edge Features (`edge_attr`, `f32`)**:
   - `[0..14]`: Base V1 features (4 bond orders, `in_ring`, 5 smallest cycle sizes, conjugation, 3 CIP `(E)/(Z)` geometry flags).
   - `[14..18]`: V2 flags for amide `C-N` single bond, ester/carboxyl `C-O` single bond, exocyclic double bond, and aromatic-aromatic bond.
4. **7-Dimensional Canonical Solvent Conditioning (`SOLVENT_DIM = 7`, `P2-10` fix)**:
   - `0 = CDCl3`, `1 = DMSO-d6`, `2 = CD3OD`, `3 = D2O`, `4 = Acetone-d6`, `5 = C6D6`, `6 = Other`.
   - `solvent_to_index` normalizes Unicode subscripts (`CDCl₃`, `CD₃OD`, `D₂O`), rejects non-canonical solvents such as chlorobenzene/toluene/CD3CN/pyridine/CD2Cl2/THF (mapping them and multi-solvent mixtures other than `H2O/D2O` to `6 = Other`), and treats `Methanol-d4` (`CD3OD`) consistently as an exchanging solvent.

### 2.2 Edge-Gated `FERRIC_NMRGNN_V2` Architecture (`e3c_shared_dual`) & Calibration

`e3c_shared_dual` (`NmrGnnV2Bundle`, `shared_dual_head = true`, `has_xh_head = true`) runs `K = 4` independently seeded members with `L = 7` edge-gated message-passing layers (`hidden_dim D = 136`, `edge_dim E = 48`):

1. **Input Projections**:
   $$\mathbf{h}^{(0)}_i = \operatorname{SiLU}\!\left(\operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{enc}} [\mathbf{x}_i \,\|\, \mathbf{s}] + \mathbf{b}_{\text{enc}}\right)\right) \in \mathbb{R}^{136}, \qquad \mathbf{e}^{(0)}_{uv} = \operatorname{SiLU}\!\left(\operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{e,init}} \mathbf{e}_{uv} + \mathbf{b}_{\text{e,init}}\right)\right) \in \mathbb{R}^{48}.$$
2. **Residual Edge-Gated Layers ($\ell = 1, \dots, 7$)**:
   Each layer updates the directed edge state $\mathbf{e}^{(\ell)}_{uv}$ from source/target node embeddings and previous edge state, computes sigmoid edge gates $\sigma(\mathbf{W}_{\text{gate}} \mathbf{e}^{(\ell)}_{uv})$ and edge messages $\mathbf{m}_{\text{e}}$, aggregates via both sum and degree-scaled mean (`alpha_mean` learned per channel), and applies a residual two-layer `LayerNorm + SiLU` MLP.
3. **Multi-Scale Jumping Knowledge, Shared Dual Head & `X-H` Residual Head**:
   - The shared backbone taps $\mathbf{h}^{(0)}_v$, $\mathbf{h}^{(2)}_v$, and $\mathbf{h}^{(7)}_v$ alongside solvent vector $\mathbf{s}$ (`jk_dim = 3D + 7 = 415`):
     $$\mathbf{z}_v = \bigl[\mathbf{h}^{(0)}_v \;\|\; \mathbf{h}^{(2)}_v \;\|\; \mathbf{h}^{(7)}_v \;\|\; \mathbf{s}\bigr] \in \mathbb{R}^{415}.$$
   - Separate ${}^{13}\text{C}$ and ${}^{1}\text{H}$ dual-output heads (`head_fc1 -> LayerNorm -> SiLU -> head_fc2`) read out $(\mu_{k,v}, r_{k,v})$ from $\mathbf{z}_v$.
   - For non-carbon atoms under the ${}^{1}\text{H}$ head (`x_node[0] < 0.5`), a dedicated residual `X-H` MLP (`xh_fc1 -> LayerNorm -> SiLU -> xh_fc2`, hidden width `D/2 = 68`) takes `[head_h || x_node[44..63] || solvent]` (`136 + 19 + 7 = 162` dims) and adds $(\Delta\mu_{k,v}, \Delta r_{k,v})$ before softplus $\sigma_{k,v} = \ln(1 + \exp(r_{k,v})) + 10^{-3}$.
4. **Training Objective, QAT & Validation-Only Calibration**:
   - Trained for `75` epochs (`AdamW`, `lr = 0.0025`, `weight_decay = 0.00025`, cosine schedule with `8%` warmup, `batch_size = 128`, `EMA decay = 0.995`, straight-through symmetric per-row `int8` `QAT` for the final `22%` of epochs, `target_agg = median`) with Huber + Student-$t(\nu = 5)$ NLL loss.
   - Validation-only Student-$t(\nu = 5)$ NLL sigma calibration on `InChIKey-14` yields `c13_sigma_scale = 0.97`, `h1_ch_sigma_scale = 1.13`, `sigma_scale_h1_xh = 1.69` (unshipped separate `K = 4, 75`-epoch `Scaffold` bundle: `1.24`, `1.49`, `1.81`).

### 2.3 Shipped Binary Assets & Size Budget

#### Current Shipped `v0.22.2` Assets (`K = 8`, `4x Arm2 + 4x CompactVN_r32`, Clean `M6`)

| Artifact | Path | Exact Size | SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| **`FERRIC_NMRGNN_V2` bundle** | `crates/nmr-core/data/nmr_gnn_v2.bin` | `5,429,070` B (`5.178 MiB`) | `a7907981e6b31c1ee4391217b4162311d43a65b50bf4f8ea9437c7f9f18c4d80` |
| **Pruned `ONMR v2` HOSE table** | `crates/nmr-core/data/nmr_hose_v2.onmr` | `2,003,464` B (`1.911 MiB`) | `8fffbf01f3e7f9980604dbfacf7c96c2677f7651780104e1c04a6e2a6a09c5b8` (`200,344` entries: `122,171` `13C`, `41,408` `1H`, `26,854` solv `13C`, `9,911` solv `1H`) |
| **Gold-only scaffold table** | `crates/nmr-core/data/nmr_train_scaffolds_v2.bin` | `59,872` B (`0.057 MiB`) | `c7b3fe1b52ca78c4174f1927975dc6c5e2d81137e72efd8f14b0cba9528cd1f1` (`7,482` cyclic hashes) |
| **Combined Embedded Total** | `nmr_gnn_v2.bin + nmr_hose_v2.onmr + nmr_train_scaffolds_v2.bin` | **`7,492,406` B** (`7.15 MiB` / `7.49 MB`, `<= 8.0 MB`) | `PASS` |

*Historical `v0.19.0` baseline (synced via `V0190-SYNC`, retained for longitudinal reference):*

<!-- V0190-SYNC:BEGIN spec22_assets_table -->
| Artifact | Path | Exact Size | SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| **`FERRIC_NMRGNN_V2` bundle** | `crates/nmr-core/data/nmr_gnn_v2.bin` | `2,663,532` B (`2.540 MiB`) | `e511c2c529c6d16a29ef069ba44a4efafb2dee503005db4b5be648b4b06978c0` |
| **Pruned `ONMR v2` HOSE table** | `crates/nmr-core/data/nmr_hose_v2.onmr` | `1,952,954` B (`1.862 MiB`) | `b7ae0fcf4b1ab017f773c2a170a6044815351d5fafa85c0c362307d481247456` |
| **Combined Embedded Total** | `nmr_gnn_v2.bin + nmr_hose_v2.onmr` | **`4,616,486` B** (`4.40 MiB` / `4.62 MB`, `< 5 MB`) | `PASS` |

- `nmr_hose_v2.onmr` retains train-only `spheres 4..=6, count >= 2`: `126,780` general ${}^{13}\text{C}$, `41,653` general ${}^{1}\text{H}$, `19,835` solvent-specific ${}^{13}\text{C}$, and `7,025` solvent-specific ${}^{1}\text{H}$ entries (`195,293` total, `0` duplicate hashes).
- Separate unshipped `Scaffold` `K = 4` V2 bundle (`2,663,516 B`, SHA-256 `23d69a5d9c2ef067...`) + pruned HOSE (`1,952,974 B`) uses val-only Student-$t(\nu=5)$ sigma scales `13C=1.24, 1H_CH=1.49, 1H_XH=1.81`; shipped `InChIKey-14` uses val-only scales `13C=0.97, 1H_CH=1.13, 1H_XH=1.69`.
- Pure-Rust CPU runtime footprint & speed (`ZERO_LEAKAGE_SHARED_TEST`, `1,538` molecules): **`4.73 ms/mol`** (`7.28 s` wall time, `27.89 MB` peak RSS).
<!-- V0190-SYNC:END spec22_assets_table -->

- Fail-closed guards (`P2-5`, `P2-8`): `NmrGnnBundle::from_bytes` verifies magic `b"FNMRGN01"`, `version == 1 || 2`, `FLAG_WEIGHTS_TRAINED`, exact `SHA-256(payload)`, and finite bounded scales/biases; `OnmrTables::from_bytes` rejects unsorted tables and trailing bytes and propagates loader errors instead of discarding them silently.

---

## 3. OOF-Tuned Empirical-Bayes HOSE + GNN Fusion & Additivity Rules

All Round-2 fusion constants were selected strictly via **3-fold `R2_DEV` out-of-fold (`OOF`) nested CV** (building fold-local HOSE tables inside each fold, strictly disjoint from all `7,870` Round-1 test `InChIKey-14`s) and carried unchanged into Round 3 (`R3_FREEZE_MANIFEST.json` `d57fb7b9...`, with evaluation chronology corrected in `R3_FREEZE_MANIFEST_CORRECTION_20261130.json` `a1c12868...`: model commit `3db8a88` and binary preceded all Step C runs; see Section 6):

1. **Organic Domain Guard**: Connected components route to `NmrGnnBundle` only when all heavy atoms belong to `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` and satisfy `MAX_ATOMS`/`MAX_BONDS`. Metal-containing or out-of-domain components bypass the GNN cleanly to `HOSE` (`ShiftSource::Hose`) or `Additivity` (`ShiftSource::Additivity`).
2. **OOF-Tuned Solvent Gating (`prefer_solv`) & `X-H` Gate (`nmr_predict.rs`)**:
   - Canonicalized solvent lookups (`solvent_idx < 6`) are preferred in fusion whenever `level >= 4` and `count >= 3` for ${}^{13}\text{C}$ (`prefer_solv_ge3`), or `level >= 4` and `(count >= 2 || pool_count < 2)` for ${}^{1}\text{H}$ (`prefer_solv_ge2`).
   - Labile `X-H` (`OH`/`NH`/`SH`) HOSE fusion is gated by `solv_matched_only`: an `X-H` atom fuses with HOSE **only** when a known canonical solvent (`solvent_idx < 6`) is supplied and matches a solvent-specific HOSE entry (`s.level >= 4, s.count >= 2`).
3. **Empirical-Bayes HOSE Predictive Variance**:
   For qualifying hits (`level >= 4`, `count >= 2`):
   $$\sigma_{\text{prior}}(\text{13C}, \ell) = \begin{cases} 1.3 & \ell = 6 \\ 2.0 & \ell = 5 \\ 3.2 & \ell = 4 \end{cases}, \qquad \sigma_{\text{prior}}(\text{1H}, \ell) = \begin{cases} 0.12 & \ell = 6 \\ 0.18 & \ell = 5 \\ 0.28 & \ell = 4 \end{cases},$$
   $$\nu_0 = 2.0, \qquad \sigma_{\text{floor}}(\text{13C}) = 0.70\text{ ppm}, \qquad \sigma_{\text{floor}}(\text{1H}) = 0.05\text{ ppm},$$
   $$\sigma^2_{\text{HOSE,eff}} = \left(\frac{(n - 1)\,\sigma_{\text{raw}}^2 + \nu_0\,\sigma_{\text{prior}}^2}{(n - 1) + \nu_0}\right)\left(1 + \frac{1}{n}\right) + \sigma_{\text{floor}}^2.$$
4. **Precision-Weighted Fusion & Disagreement Inflation**:
   With `gnn_sd_scale` (`0.85` for ${}^{13}\text{C}$, `1.0` for ${}^{1}\text{H}$):
   $$\sigma_g = s_{\text{gnn}} \sigma_{\text{GNN}}, \qquad \tau_g = \sigma_g^{-2}, \qquad \tau_h = \sigma_{\text{HOSE,eff}}^{-2}, \qquad w_g = \frac{\tau_g}{\tau_g + \tau_h}, \qquad w_h = 1 - w_g,$$
   $$\mu_{\text{ens}} = w_g\,\mu_{\text{GNN}} + w_h\,\mu_{\text{HOSE}}, \qquad \sigma_{\text{ens}} = \sqrt{\frac{1}{\tau_g + \tau_h} + w_g\,w_h\,(\mu_{\text{GNN}} - \mu_{\text{HOSE}})^2}.$$
   *(Exploratory `R2_DEV` 3-fold OOF nested CV in `E6_E8_oof_fusion_and_calibration` evaluated post-fusion multipliers `[1.31, 1.30, 2.20]`; shipped `nmr_predict.rs` does NOT apply those CV multipliers and instead feeds the val-calibrated GNN sigmas `[0.97, 1.13, 1.69]` directly into inverse-variance fusion with Empirical-Bayes HOSE variance. Empirical `1sigma/2sigma/3sigma` coverage and conformal multipliers are reported in Section 5.4.)*
5. **Symmetry Equivalence & Labile Protons**: Symmetry-equivalent atoms average $\mu$ and $\sigma$ directly without $1/\sqrt{k}$ narrowing; exchanging solvents (`D2O`, `CD3OD`, `MeOD`, `Methanol-d4`, `Deuterium oxide`) omit labile `OH`/`NH`/`SH` signals; isolated halide acids (`HF`, `HCl`, `HBr`, `HI`) do not emit spurious `1H` signals (`P2-11`).
6. **Empirical Additivity Calibration (`P2-5`: literature-initialized, tuned on `R2_DEV`, + `R2-P1-2` canonical ring symmetry)**: Rules in `crates/nmr-core/src/octet_analyt/nmr_predict.rs` were literature-initialized from Grant & Paul (1964), Pascual, Meier & Simon (1966), Lindeman & Adams (1971), Dorman, Jautelat & Roberts (1971), Kalinowski, Berger & Braun (1988), Silverstein, Webster & Kiemle (2005), and Pretsch et al. (2009), then tuned against `R2_DEV` (`n = 282,489` targets) and stabilized for atom/bond-order invariance in Round 3 (`R2-P1-2`). Every tuned increment family is explicitly disclosed: `sp3` (`quat_C4`, poly-heteroatom `O/N/S/F` damping, `alpha_S/Si/F`, `CH_ring` size-aware cyclic $\beta/\gamma$), `sp2` alkenes (`123.3 ppm` base, `+10.6` `alpha-C`, `-7.9` `beta-C` literature anchors with `R2_DEV`-tuned geminal/ring/heteroatom slopes), `sp` alkynes/nitriles, imines/oximes/hydrazones, carbonyls (enones, amides, lactams, thioesters, thiocarbonyls, cyclic ureas `152.0 ppm`, xanthine `C6=O` `156.0 ppm`), 6-ring and 5-ring azoles & fused heteroaromatics, and `1H` `sp3`/alkene increments, cutting `InChIKey-14` `13C` additivity MAE from `6.8036` (`v0.18.0`) and `4.997` (R1) to **`3.7827 ppm`** (`RMSE 6.1919 ppm`; `R2_DEV`: `3.7697 ppm` in R2).

---

## 4. Dataset Audit, Split Isolation & `E1` Label-Noise Study

Source file `NMRShiftDB2` (`nmrshiftdb2withsignals.sd`), exported by `crates/nmr-core/examples/export_nmrshiftdb_features.rs` with `target_agg = median` (`E1` raw spectra dumped with `dump_raw_spectra`):

| Audit Metric | Count | Rule / Notes |
| :--- | ---: | :--- |
| Total SDF records scanned | `58,187` | `parse_errors = 0` (`lossy_utf8_lines = 0`) |
| Skipped: superatoms / radicals | `0` / `0` | Rejected prior to graph featurization |
| Skipped: unsupported elements | `1,051` | Heavy atoms outside `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` |
| Skipped: disconnected (salts / mixtures) | `1,164` | Multi-component SDF records excluded |
| Skipped: heavy-atom size out of range | `335` | Historical `v0.19.0`–`v0.19.2` cap `2 <= n_heavy <= 64` *(lifted to default `128` with `--max-heavy-atoms` up to `512` in `v0.19.3`+)* |
| Total spectra encountered | `60,537` | Multi-spectrum SDF records unpacked individually |
| **Rejected: flagged as calculated** | **`8,302`** | Any spectrum with `Program`, `NMRProgram`, `NMRMethod`, `NMRBasisSet`, `GeomMethod`, or `GeomBasisSet` tags strictly excluded (`0` flagged as calculated exported) |
| Rejected: invalid solvent / no assigned shifts | `0` / `7` | `"Unreported"` / `"Unknown"` / omitted solvent mapped to `Other` (`6`) |
| **Exported experimental records** | **`44,279`** | `351,505` ${}^{13}\text{C}$ shifts; `121,656` ${}^{1}\text{H}$ shifts; `743,992` nodes; `1,569,620` directed edges |
| Unique `InChIKey-14` structures | `41,136` | `P1-6` ring fix changed `406` records / `1,417` atoms; Round-3 canonical aromaticity (`R2-P1-1`) updated `587` records (`2,114` node rows, `4,466` edge rows, `0` targets changed) and pruned `1,701` ONMR entries |

### Split Partitions & Leakage Isolation

| Dataset / Split | Grouping Key | Train | Val | Test | Grouping-Key Overlap `(tr∩te, tr∩va, va∩te)` | `InChIKey-14` Overlap `(tr∩te, tr∩va, va∩te)` | Status |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **`InChIKey-14` Split** *(shipped V2)* | `inchikey14` | `35,424` | `4,428` | `4,427` | `(0, 0, 0)` | `(0, 0, 0)` | **Previously viewed** (Round 1) |
| **Murcko `Scaffold` Split** *(unshipped separate V2)* | `scaffold_key` | `35,449` | `4,437` | `4,393` | R1 keys `0 train/test, 0 train/val, 0 val/test` *(R3 canonical keys: `0 train/test, 2 train/val, 0 val/test`; `575` recs updated)* | `(3, 6, 0)` | **Previously viewed** (Round 1) |
| **`R2_DEV` 3-Fold CV Pool** | `inchikey14` | `~23,917`/fold | `~11,958`/fold | `0` | `(0, 0, 0)` vs all `7,870` R1 test `ik14` | `(0, 0, 0)` vs R1 test | Strictly isolated dev set (`33,266` `ik14`, `35,875` recs) |
| **`ZERO_LEAKAGE_SHARED_TEST`** | `inchikey14` | `--` | `--` | `1,538` | `0` overlap with FERRIC train/val & NMRNet train | `0` (`1,528` `ik14`) | **Previously viewed** (Round 2; unused in R3 tuning) |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** | `inchikey14` | `--` | `--` | `299` | `0` FERRIC overlap; `13/297` candidates (`8/99` scored, `5/40` org) in NMRNet train (`0` full InChIKey) | `0` vs FERRIC (`297` `ik14`, `99` `ik14` / `101` mols w/ shifts; **not overlap-free** for NMRNet) | **Previously viewed** (Round 2; NMRNet comparison not overlap-free) |
| **`new_2024_external.sdf` Full 1,467-Rec Sweep** | `inchikey14` | `--` | `--` | `1,467` | `0` overlap with FERRIC (`1,139 / 1,423` `ik14` in NMRNet train) | `0` vs FERRIC (`453` `ik14` w/ shifts) | **First scored in Round 3; not pre-specified; now viewed; FERRIC only** |

### `E1` Inter-Spectrum Label Noise on `R2_DEV` (`n = 42,628` Raw Spectra)

Measured strictly on `R2_DEV` individual spectra prior to aggregation (`exp_gnn/e1_label_noise.json`), separating identical duplicate entries from non-identical independent replicates (`> 1` distinct reported shift for the same atom and solvent):

- **${}^{13}\text{C}$ non-identical replicates (`6,207` atoms / `14,329` readings)**: range median `0.40 ppm`, P90 `2.87 ppm`, P95 `4.30 ppm`, mean `1.15 ppm`, with `232` atoms (`3.74%`) differing by `> 5.0 ppm`. In known reported solvents (`1,511` non-identical atoms): range median `0.80 ppm`, P95 `6.25 ppm`.
- **${}^{1}\text{H}$ C-H non-identical replicates (`4,753` atoms / `13,578` readings)**: range median `0.25 ppm`, P90 `0.79 ppm`, P95 `0.92 ppm`, mean `0.36 ppm`, with `202` atoms (`4.25%`) differing by `> 1.0 ppm`.
- **${}^{1}\text{H}$ X-H non-identical replicates (`103` atoms / `238` readings)**: range median `0.42 ppm`, P95 `1.29 ppm`, mean `0.57 ppm`, `8.74%` `> 1.0 ppm`.

---

## 5. Pre-Registered Gates, Fold-0 Ablations, Full 5-Way Tables & External `NMRNet` Benchmarks

All Round-3 metrics below are generated deterministically from `docs/benchmarks/v0190_r3_small_molecule_report.json` (`stepc_r3_master_report.json`) via `scripts/sync_v0190_docs_tables.py` (`1,000`-resample molecule-clustered 95% CIs grouped by `inchikey14`, `seed = 20260419`).

### 5.1 Pre-Registered Gate Scorecard (Full `InChIKey-14` Test Split, Previously Viewed)

<!-- V0190-SYNC:BEGIN spec22_gate_scorecard -->
| Gate ID & Task | Original Limit | `InChIKey-14` (`y_median` / `y_mean`, **previously viewed**, `3,224` `13C` / `1,569` `1H` `ik14`) | 95% Molecule CI (`MAE` / `RMSE`) | Verdict | Secondary Post-Hoc Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`T24.3` ${}^{13}\text{C}$ Shipped Ensemble** | `MAE <= 1.45 / RMSE <= 2.80 ppm` | `1.0781 / 2.1536` (`1.0781 / 2.1535` mean) | `[1.0429, 1.1132]` / `[1.9265, 2.4886]` | **PASS** | `--` |
| **`T24.3` All-${}^{1}\text{H}$ Shipped Ensemble** | `MAE <= 0.18 / RMSE <= 0.30 ppm` *(all 1H, no C-H filter)* | `0.1853 / 0.4223` (`0.1855 / 0.4225` mean) | `[0.1768, 0.1943]` / `[0.3912, 0.4524]` | **MISS** | `1H C-H` (`n = 10,861`): `0.1464 / 0.2684 ppm`; `1H X-H` (`n = 607`): `0.8801 / 1.4422 ppm` |
| **`T24.1` Additivity Fallback ${}^{13}\text{C}$** | `MAE <= 3.80 ppm` | `3.7827 / 6.1919` (`3.7826 / 6.1919` mean) | `[3.7076, 3.8635]` / `[5.9558, 6.4418]` | **PASS** *(CI crosses 3.80)* | Still **MISS** on `Scaffold` (`3.9840`) & `NEW_2024` (`4.0444` org / `4.5356` full); down from `6.8036` (`v0.18.0`) & `3.8064` (R2) |
<!-- V0190-SYNC:END spec22_gate_scorecard -->

Both `T24.1` and `T24.3` remain **open `[ ]`** in `TODO.md` and `docs/roadmap/MASTER_ROADMAP.md` pending maintainer review of the `All-1H` (`InChIKey-14` & `2024` external) and cross-cohort `Additivity` (`Scaffold` & `2024` external) limits.

### 5.2 Rust-vs-Python Parity & `float32`-vs-`int8` Quantization Delta

<!-- V0190-SYNC:BEGIN spec22_parity_table -->
| Split (`ALL` test records) | Records | ${}^{13}\text{C}$ / ${}^{1}\text{H}$ Atoms | Unrounded Rust-vs-Py Max $\|\Delta\mu\|$ | Quantization (`float32 -> int8` `13C` MAE / `All-1H` MAE) |
| :--- | ---: | :---: | :---: | :---: |
| **`InChIKey-14` (`nmr_gnn_v2.bin`)** | `4,427` | `35,402` / `11,468` | **`8.392e-05 ppm`** (`13C`) / `3.815e-06 ppm` (`1H`) | `1.0793 -> 1.0791` (`13C`) / `0.1862 -> 0.1862` (`All-1H`) |
| **`Scaffold` (`K = 4, 75` ep, separate)** | `4,393` | `37,259` / `13,656` | **`7.629e-05 ppm`** (`13C`) / `4.292e-06 ppm` (`1H`) | `1.3902 -> 1.3898` (`13C`) / `0.2318 -> 0.2318` (`All-1H`) |
<!-- V0190-SYNC:END spec22_parity_table -->

### 5.2b Same-Fold Fold-0 Architecture & Loss Ablations (`P2-1`)

<!-- V0190-SYNC:BEGIN spec22_fold0_ablation -->
> **Same-Fold Disclosure & No Pre-Committed Selection Rule (`P2-1`)**: All 11 runs below are evaluated on the **identical Fold-0 validation split** (`11,961` records in `R2_DEV`, `mean` targets as primary comparison column alongside `median` targets). **No formal pre-committed selection rule existed in Round 2.** In particular, `e2_median_baseline_huber_st5` (`1.2857` `13C` / `0.2210` `All-1H`) does not beat `e0_baseline_mean` (`1.2825` / `0.2210`) on Fold-0 MAE, and both `e2_median_huber_gauss` (`1.2839`) and `e2_median_joint_st5` (`1.2791`) score lower on `13C` MAE than `e2_median_baseline_huber_st5`. On Fold-0, the chosen `e3c_shared_dual` (`1.1817` `13C` / `0.1940` `1H` / `0.8733` `X-H`) trades `+0.0127 ppm` `13C` MAE against `e3c_sep_scaled` (`1.1691` `13C` / `0.2027` `1H` / `0.8936` `X-H`; 95% CI `[+0.0069, +0.0185]`) for `-0.0086 ppm` `All-1H` MAE.

| Run ID | Eval Split | Loss / Features | `13C` MAE (mean) | `13C` RMSE (mean) | `All-1H` MAE (mean) | `1H` RMSE (mean) | `1H C-H` MAE | `1H X-H` MAE | `13C` / `1H` MAE (median) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `e0_baseline_mean` | Fold 0 | `huber_st5` / `V1 (44/14)` | `1.2825` | `2.4578` | `0.2210` | `0.4933` | `0.1785` | `0.9535` | `1.2823` / `0.2209` |
| `e2_median_baseline_huber_st5` | Fold 0 | `huber_st5` / `V1 (44/14)` | `1.2857` | `2.4610` | `0.2210` | `0.4924` | `0.1783` | `0.9559` | `1.2854` / `0.2209` |
| `e2_median_huber_gauss` | Fold 0 | `huber_gauss` / `V1 (44/14)` | `1.2839` | `2.4560` | `0.2230` | `0.4878` | `0.1807` | `0.9512` | `1.2837` / `0.2229` |
| `e2_median_joint_st5` | Fold 0 | `joint_st5` / `V1 (44/14)` | `1.2791` | `2.4729` | `0.2322` | `0.5665` | `0.1813` | `1.1092` | `1.2788` / `0.2322` |
| `e4a_v2feat_gine` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.2800` | `2.4668` | `0.2197` | `0.4896` | `0.1775` | `0.9461` | `1.2797` / `0.2197` |
| `e4b_v2feat_gine_xh` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.2847` | `2.4851` | `0.2171` | `0.4790` | `0.1780` | `0.8898` | `1.2844` / `0.2170` |
| `e3a_edgegated` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.2179` | `2.3853` | `0.2079` | `0.4675` | `0.1688` | `0.8811` | `1.2175` / `0.2079` |
| `e3b_edgegated_spd` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.2301` | `2.3937` | `0.2137` | `0.4781` | `0.1773` | `0.8404` | `1.2297` / `0.2137` |
| `e3c_sep_opt` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.1851` | `2.3558` | `0.2038` | `0.4638` | `0.1645` | `0.8819` | `1.1847` / `0.2038` |
| `e3c_sep_scaled` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.1691` | `2.3463` | `0.2027` | `0.4604` | `0.1625` | `0.8936` | `1.1687` / `0.2026` |
| `e3c_shared_dual` | Fold 0 | `huber_st5` / `V2 (92/18)` | `1.1817` | `2.3474` | `0.1940` | `0.4501` | `0.1546` | `0.8733` | `1.1814` / `0.1940` |
| `e0_baseline_mean` *(3-fold OOF)* | `R2_DEV` 3-fold | `huber_st5` / `V1 (44/14)` | `1.2935` | `2.4783` | `0.2226` | `0.4995` | `0.1779` | `1.0076` | `--` |
| `e3c_shared_dual` *(3-fold OOF)* | `R2_DEV` 3-fold | `huber_st5` / `V2 (92/18)` | `1.1946` | `2.3668` | `0.1984` | `0.4652` | `0.1565` | `0.9356` | `--` |
<!-- V0190-SYNC:END spec22_fold0_ablation -->

### 5.3 Full 5-Way & HOSE-Covered Ablations (`InChIKey-14` & `Scaffold`, Previously Viewed)

> Note on `v0.18.0`: The `v0.18.0` binary was built from tag `v0.18.0` and evaluated on the identical test atoms; because `v0.18.0` embedded a legacy unsplit HOSE table containing training/test overlap, its `6.8036 ppm` (`13C`) / `0.5352 ppm` (`All-1H`) score is a non-held-out legacy baseline. `HOSE strict` scores only atoms matched by `nmr_hose_v2.onmr` (`level >= 4, count >= 2` or table match), whereas `HOSE` full-with-fallback scores `100%` of atoms using additivity fallback on HOSE misses.

#### A. Full `InChIKey-14` Test Split (`4,427` records, `4,278` unique `mol_id`s, `4,131` unique `InChIKey-14`, `y_median` targets)

<!-- V0190-SYNC:BEGIN spec22_ik14_5way_full -->
| Nucleus / Subset | Predictor | Coverage | MAE [95% CI] | RMSE [95% CI] | MedAE | P95 AE | Max AE | `1σ` / `2σ` Cov |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **${}^{13}\text{C}$** (`n = 35,402`) | `v0.18.0` (legacy tag) | `100.00%` (`35,402`) | `6.8036` `[6.6430, 6.9622]` | `11.8411` `[11.4403, 12.2113]` | `3.600` | `23.200` | `149.350` | `22.7% / 37.1%` |
| **${}^{13}\text{C}$** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`35,402`) | `3.7827` `[3.7076, 3.8635]` | `6.1919` `[5.9558, 6.4418]` | `2.300` | `12.100` | `162.250` | `58.5% / 81.1%` |
| **${}^{13}\text{C}$** | `HOSE strict` (train-only) | `41.28%` (`14,613`) | `0.9492` `[0.9139, 0.9873]` | `1.7860` `[1.6754, 1.9194]` | `0.430` | `3.670` | `46.050` | `89.7% / 97.6%` |
| **${}^{13}\text{C}$** | `HOSE` full-with-fallback | `100.00%` (`35,402`) | `3.1524` `[3.0705, 3.2299]` | `5.7430` `[5.4850, 6.0022]` | `1.500` | `11.419` | `162.250` | `66.0% / 84.3%` |
| **${}^{13}\text{C}$** | `GNN only (int8)` | `100.00%` (`35,402`) | `1.0791` `[1.0440, 1.1141]` | `2.1548` `[1.9273, 2.4893]` | `0.540` | `3.899` | `148.370` | `65.3% / 87.1%` |
| **${}^{13}\text{C}$** | **`GNN + HOSE` (shipped)** | `100.00%` (`35,402`) | `1.0781` `[1.0429, 1.1132]` | `2.1536` `[1.9265, 2.4886]` | `0.540` | `3.890` | `148.370` | `63.0% / 86.1%` |
| **All ${}^{1}\text{H}$** (`n = 11,468`) | `v0.18.0` (legacy tag) | `100.00%` (`11,468`) | `0.5352` `[0.5110, 0.5589]` | `1.0411` `[0.9802, 1.1052]` | `0.260` | `1.860` | `13.330` | `21.5% / 37.9%` |
| **All ${}^{1}\text{H}$** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`11,468`) | `0.4912` `[0.4686, 0.5143]` | `1.0151` `[0.9523, 1.0808]` | `0.220` | `1.680` | `13.330` | `57.8% / 77.7%` |
| **All ${}^{1}\text{H}$** | `HOSE strict` (train-only) | `45.43%` (`5,210`) | `0.1368` `[0.1269, 0.1473]` | `0.3153` `[0.2801, 0.3516]` | `0.060` | `0.476` | `5.050` | `84.6% / 95.7%` |
| **All ${}^{1}\text{H}$** | `HOSE` full-with-fallback | `100.00%` (`11,468`) | `0.3770` `[0.3584, 0.3961]` | `0.8327` `[0.7755, 0.8908]` | `0.140` | `1.390` | `13.330` | `64.8% / 82.6%` |
| **All ${}^{1}\text{H}$** | `GNN only (int8)` | `100.00%` (`11,468`) | `0.1862` `[0.1774, 0.1953]` | `0.4229` `[0.3918, 0.4529]` | `0.080` | `0.690` | `6.860` | `64.1% / 85.6%` |
| **All ${}^{1}\text{H}$** | **`GNN + HOSE` (shipped)** | `100.00%` (`11,468`) | `0.1853` `[0.1768, 0.1943]` | `0.4223` `[0.3912, 0.4524]` | `0.076` | `0.690` | `6.860` | `63.0% / 85.1%` |
| **${}^{1}\text{H}$ C-H** (`n = 10,861`) | `v0.18.0` (legacy tag) | `100.00%` (`10,861`) | `0.4122` `[0.3972, 0.4282]` | `0.6295` `[0.6050, 0.6546]` | `0.240` | `1.370` | `5.140` | `22.1% / 38.9%` |
| **${}^{1}\text{H}$ C-H** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`10,861`) | `0.3657` `[0.3508, 0.3827]` | `0.5830` `[0.5507, 0.6220]` | `0.200` | `1.251` | `5.811` | `60.1% / 80.7%` |
| **${}^{1}\text{H}$ C-H** | `HOSE strict` (train-only) | `45.89%` (`4,984`) | `0.1097` `[0.1027, 0.1181]` | `0.2037` `[0.1851, 0.2239]` | `0.053` | `0.390` | `2.400` | `85.4% / 96.1%` |
| **${}^{1}\text{H}$ C-H** | `HOSE` full-with-fallback | `100.00%` (`10,861`) | `0.2874` `[0.2750, 0.2997]` | `0.4948` `[0.4709, 0.5208]` | `0.130` | `1.130` | `5.811` | `66.6% / 84.7%` |
| **${}^{1}\text{H}$ C-H** | `GNN only (int8)` | `100.00%` (`10,861`) | `0.1474` `[0.1402, 0.1546]` | `0.2693` `[0.2543, 0.2865]` | `0.070` | `0.550` | `4.411` | `63.8% / 85.6%` |
| **${}^{1}\text{H}$ C-H** | **`GNN + HOSE` (shipped)** | `100.00%` (`10,861`) | `0.1464` `[0.1394, 0.1536]` | `0.2684` `[0.2532, 0.2860]` | `0.070` | `0.540` | `4.411` | `62.6% / 85.1%` |
| **${}^{1}\text{H}$ X-H** (`n = 607`) | `v0.18.0` (legacy tag) | `100.00%` (`607`) | `2.7367` `[2.5150, 2.9388]` | `3.6588` `[3.3825, 3.9196]` | `2.190` | `7.476` | `13.330` | `10.4% / 20.3%` |
| **${}^{1}\text{H}$ X-H** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`607`) | `2.7367` `[2.5150, 2.9388]` | `3.6588` `[3.3825, 3.9196]` | `2.190` | `7.476` | `13.330` | `16.0% / 24.7%` |
| **${}^{1}\text{H}$ X-H** | `HOSE strict` (train-only) | `37.23%` (`226`) | `0.7359` `[0.6099, 0.8740]` | `1.1733` `[0.9793, 1.3718]` | `0.375` | `2.678` | `5.050` | `67.3% / 86.3%` |
| **${}^{1}\text{H}$ X-H** | `HOSE` full-with-fallback | `100.00%` (`607`) | `1.9801` `[1.7945, 2.1707]` | `2.9529` `[2.6920, 3.2008]` | `1.230` | `6.707` | `13.330` | `33.4% / 45.8%` |
| **${}^{1}\text{H}$ X-H** | `GNN only (int8)` | `100.00%` (`607`) | `0.8813` `[0.7800, 0.9779]` | `1.4424` `[1.2836, 1.5878]` | `0.390` | `3.427` | `6.860` | `69.5% / 86.0%` |
| **${}^{1}\text{H}$ X-H** | **`GNN + HOSE` (shipped)** | `100.00%` (`607`) | `0.8801` `[0.7794, 0.9756]` | `1.4422` `[1.2836, 1.5876]` | `0.380` | `3.427` | `6.860` | `69.7% / 86.0%` |
<!-- V0190-SYNC:END spec22_ik14_5way_full -->

*(Replacing the pruned table with `train_full.onmr` gives `1.0785 ppm` `13C` and `0.1852 ppm` `All-1H` MAE on `InChIKey-14`.)*

#### B. 5-Way Comparison on Identical HOSE-Covered Atoms (`P1-4`, `P2-3`)

<!-- V0190-SYNC:BEGIN spec22_5way_hose_covered -->
| Split & Nucleus (`y_median` / `y_mean` on identical HOSE-covered atoms) | Predictor | `n` Atoms (`ik14` Clusters) | MAE [95% CI] (`y_median`) | RMSE [95% CI] (`y_median`) | MedAE | MAE (`y_mean`) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| `InChIKey-14` ${}^{13}\text{C}$ | `v0.18.0` (legacy tag) | `14,613` (`2,550`) | `4.6045` `[4.4150, 4.8069]` | `8.8706` `[8.3054, 9.4904]` | `2.3000` | `4.6044` |
| `InChIKey-14` ${}^{13}\text{C}$ | `Additivity` | `14,613` (`2,550`) | `2.4762` `[2.4021, 2.5601]` | `4.0213` `[3.8635, 4.2097]` | `1.4000` | `2.4760` |
| `InChIKey-14` ${}^{13}\text{C}$ | `HOSE strict` | `14,613` (`2,550`) | `0.9492` `[0.9139, 0.9873]` | `1.7860` `[1.6754, 1.9194]` | `0.4300` | `0.9491` |
| `InChIKey-14` ${}^{13}\text{C}$ | `GNN only (int8)` | `14,613` (`2,550`) | `0.6265` `[0.5978, 0.6547]` | `1.1669` `[1.0882, 1.2517]` | `0.3400` | `0.6265` |
| `InChIKey-14` ${}^{13}\text{C}$ | **`GNN + HOSE`** | `14,613` (`2,550`) | `0.6241` `[0.5960, 0.6514]` | `1.1612` `[1.0817, 1.2454]` | `0.3400` | `0.6241` |
| `InChIKey-14` ${}^{1}\text{H}$ | `v0.18.0` (legacy tag) | `5,210` (`1,134`) | `0.4282` `[0.3972, 0.4618]` | `0.9324` `[0.8327, 1.0311]` | `0.1800` | `0.4288` |
| `InChIKey-14` ${}^{1}\text{H}$ | `Additivity` | `5,210` (`1,134`) | `0.3883` `[0.3590, 0.4224]` | `0.9173` `[0.8082, 1.0204]` | `0.1500` | `0.3888` |
| `InChIKey-14` ${}^{1}\text{H}$ | `HOSE strict` | `5,210` (`1,134`) | `0.1368` `[0.1269, 0.1473]` | `0.3153` `[0.2801, 0.3516]` | `0.0600` | `0.1374` |
| `InChIKey-14` ${}^{1}\text{H}$ | `GNN only (int8)` | `5,210` (`1,134`) | `0.1143` `[0.1052, 0.1237]` | `0.2837` `[0.2498, 0.3163]` | `0.0500` | `0.1149` |
| `InChIKey-14` ${}^{1}\text{H}$ | **`GNN + HOSE`** | `5,210` (`1,134`) | `0.1123` `[0.1031, 0.1216]` | `0.2816` `[0.2472, 0.3143]` | `0.0450` | `0.1128` |
| `Scaffold` ${}^{13}\text{C}$ | `v0.18.0` (legacy tag) | `11,956` (`2,216`) | `4.0159` `[3.8324, 4.2009]` | `7.1622` `[6.6861, 7.7244]` | `2.1000` | `4.0161` |
| `Scaffold` ${}^{13}\text{C}$ | `Additivity` | `11,956` (`2,216`) | `2.1535` `[2.0790, 2.2294]` | `3.3977` `[3.2737, 3.5218]` | `1.2000` | `2.1535` |
| `Scaffold` ${}^{13}\text{C}$ | `HOSE strict` | `11,956` (`2,216`) | `0.9809` `[0.9433, 1.0204]` | `1.6888` `[1.6078, 1.7892]` | `0.5000` | `0.9812` |
| `Scaffold` ${}^{13}\text{C}$ | `GNN only (int8)` | `11,956` (`2,216`) | `0.6784` `[0.6513, 0.7093]` | `1.2014` `[1.1182, 1.3030]` | `0.3800` | `0.6783` |
| `Scaffold` ${}^{13}\text{C}$ | **`GNN + HOSE`** | `11,956` (`2,216`) | `0.6795` `[0.6528, 0.7108]` | `1.2018` `[1.1208, 1.3040]` | `0.3800` | `0.6795` |
| `Scaffold` ${}^{1}\text{H}$ | `v0.18.0` (legacy tag) | `4,847` (`1,159`) | `0.4094` `[0.3786, 0.4441]` | `0.9219` `[0.8045, 1.0334]` | `0.1800` | `0.4094` |
| `Scaffold` ${}^{1}\text{H}$ | `Additivity` | `4,847` (`1,159`) | `0.3439` `[0.3156, 0.3758]` | `0.8782` `[0.7549, 0.9898]` | `0.1500` | `0.3439` |
| `Scaffold` ${}^{1}\text{H}$ | `HOSE strict` | `4,847` (`1,159`) | `0.1509` `[0.1402, 0.1631]` | `0.3722` `[0.3095, 0.4410]` | `0.0700` | `0.1508` |
| `Scaffold` ${}^{1}\text{H}$ | `GNN only (int8)` | `4,847` (`1,159`) | `0.1332` `[0.1226, 0.1444]` | `0.3635` `[0.2896, 0.4363]` | `0.0600` | `0.1332` |
| `Scaffold` ${}^{1}\text{H}$ | **`GNN + HOSE`** | `4,847` (`1,159`) | `0.1314` `[0.1212, 0.1429]` | `0.3633` `[0.2887, 0.4371]` | `0.0600` | `0.1314` |
<!-- V0190-SYNC:END spec22_5way_hose_covered -->

#### C. Full Murcko `Scaffold` Test Split (`4,393` records, `4,319` unique `mol_id`s, `4,134` unique `InChIKey-14`, Unshipped Separate `K = 4, 75`-Epoch V2 Bundle, `y_median` targets)

<!-- V0190-SYNC:BEGIN spec22_scaffold_5way_full -->
| Nucleus / Subset | Predictor | Coverage | MAE [95% CI] | RMSE [95% CI] | MedAE | P95 AE | Max AE | `1σ` / `2σ` Cov |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **${}^{13}\text{C}$** (`n = 37,259`) | `v0.18.0` (legacy tag) | `100.00%` (`37,259`) | `7.1180` `[6.9714, 7.2572]` | `11.5883` `[11.2837, 11.9127]` | `4.000` | `24.100` | `215.800` | `21.7% / 34.9%` |
| **${}^{13}\text{C}$** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`37,259`) | `3.9840` `[3.9066, 4.0601]` | `6.4189` `[6.1688, 6.7015]` | `2.400` | `12.900` | `222.100` | `57.2% / 79.6%` |
| **${}^{13}\text{C}$** | `HOSE strict` (train-only) | `32.09%` (`11,956`) | `0.9809` `[0.9433, 1.0204]` | `1.6888` `[1.6078, 1.7892]` | `0.500` | `3.693` | `25.150` | `88.8% / 97.9%` |
| **${}^{13}\text{C}$** | `HOSE` full-with-fallback | `100.00%` (`37,259`) | `3.6078` `[3.5291, 3.6868]` | `6.1978` `[5.9364, 6.4894]` | `1.900` | `12.700` | `222.100` | `61.7% / 81.7%` |
| **${}^{13}\text{C}$** | `GNN only (int8)` | `100.00%` (`37,259`) | `1.3898` `[1.3535, 1.4273]` | `2.4307` `[2.3269, 2.5462]` | `0.750` | `4.820` | `79.210` | `64.7% / 87.7%` |
| **${}^{13}\text{C}$** | **`GNN + HOSE` (unshipped scaffold)** | `100.00%` (`37,259`) | `1.3902` `[1.3531, 1.4268]` | `2.4308` `[2.3275, 2.5457]` | `0.750` | `4.820` | `79.210` | `62.8% / 86.7%` |
| **All ${}^{1}\text{H}$** (`n = 13,656`) | `v0.18.0` (legacy tag) | `99.99%` (`13,654`) | `0.5574` `[0.5358, 0.5782]` | `1.0554` `[1.0001, 1.1081]` | `0.300` | `1.770` | `12.250` | `19.7% / 34.2%` |
| **All ${}^{1}\text{H}$** | `Additivity` (E7 + R2-P1-2) | `99.99%` (`13,654`) | `0.5080` `[0.4875, 0.5299]` | `1.0186` `[0.9577, 1.0740]` | `0.257` | `1.620` | `12.250` | `53.9% / 76.4%` |
| **All ${}^{1}\text{H}$** | `HOSE strict` (train-only) | `35.49%` (`4,847`) | `0.1509` `[0.1402, 0.1631]` | `0.3722` `[0.3095, 0.4410]` | `0.070` | `0.480` | `8.780` | `81.6% / 94.1%` |
| **All ${}^{1}\text{H}$** | `HOSE` full-with-fallback | `99.99%` (`13,654`) | `0.4395` `[0.4213, 0.4593]` | `0.9016` `[0.8464, 0.9549]` | `0.200` | `1.500` | `11.140` | `57.6% / 78.3%` |
| **All ${}^{1}\text{H}$** | `GNN only (int8)` | `99.99%` (`13,654`) | `0.2318` `[0.2204, 0.2436]` | `0.5104` `[0.4505, 0.5832]` | `0.110` | `0.810` | `12.420` | `63.8% / 85.6%` |
| **All ${}^{1}\text{H}$** | **`GNN + HOSE` (unshipped scaffold)** | `99.99%` (`13,654`) | `0.2312` `[0.2198, 0.2433]` | `0.5103` `[0.4505, 0.5830]` | `0.110` | `0.810` | `12.420` | `62.2% / 84.8%` |
| **${}^{1}\text{H}$ C-H** (`n = 13,094`) | `v0.18.0` (legacy tag) | `100.00%` (`13,094`) | `0.4524` `[0.4375, 0.4676]` | `0.6828` `[0.6585, 0.7093]` | `0.280` | `1.463` | `7.800` | `20.1% / 34.8%` |
| **${}^{1}\text{H}$ C-H** | `Additivity` (E7 + R2-P1-2) | `100.00%` (`13,094`) | `0.4009` `[0.3874, 0.4155]` | `0.6216` `[0.5961, 0.6510]` | `0.240` | `1.330` | `6.690` | `55.6% / 78.6%` |
| **${}^{1}\text{H}$ C-H** | `HOSE strict` (train-only) | `35.70%` (`4,675`) | `0.1201` `[0.1134, 0.1269]` | `0.1988` `[0.1850, 0.2126]` | `0.070` | `0.416` | `2.080` | `82.4% / 94.7%` |
| **${}^{1}\text{H}$ C-H** | `HOSE` full-with-fallback | `100.00%` (`13,094`) | `0.3580` `[0.3450, 0.3718]` | `0.5898` `[0.5645, 0.6182]` | `0.188` | `1.280` | `6.690` | `58.9% / 79.8%` |
| **${}^{1}\text{H}$ C-H** | `GNN only (int8)` | `100.00%` (`13,094`) | `0.1934` `[0.1858, 0.2011]` | `0.3400` `[0.3163, 0.3661]` | `0.100` | `0.670` | `6.960` | `63.6% / 85.5%` |
| **${}^{1}\text{H}$ C-H** | **`GNN + HOSE` (unshipped scaffold)** | `100.00%` (`13,094`) | `0.1928` `[0.1853, 0.2006]` | `0.3394` `[0.3156, 0.3652]` | `0.100` | `0.660` | `6.960` | `61.9% / 84.6%` |
| **${}^{1}\text{H}$ X-H** (`n = 562`) | `v0.18.0` (legacy tag) | `99.64%` (`560`) | `3.0126` `[2.7516, 3.2809]` | `4.0325` `[3.7417, 4.3338]` | `2.385` | `8.012` | `12.250` | `9.3% / 18.8%` |
| **${}^{1}\text{H}$ X-H** | `Additivity` (E7 + R2-P1-2) | `99.64%` (`560`) | `3.0126` `[2.7516, 3.2809]` | `4.0325` `[3.7417, 4.3338]` | `2.385` | `8.012` | `12.250` | `14.5% / 26.4%` |
| **${}^{1}\text{H}$ X-H** | `HOSE strict` (train-only) | `30.60%` (`172`) | `0.9874` `[0.7742, 1.2252]` | `1.6820` `[1.2613, 2.0819]` | `0.505` | `3.472` | `8.780` | `58.7% / 79.7%` |
| **${}^{1}\text{H}$ X-H** | `HOSE` full-with-fallback | `99.64%` (`560`) | `2.3443` `[2.1097, 2.5796]` | `3.4184` `[3.1360, 3.7062]` | `1.325` | `7.650` | `11.140` | `27.9% / 42.5%` |
| **${}^{1}\text{H}$ X-H** | `GNN only (int8)` | `99.64%` (`560`) | `1.1296` `[0.9830, 1.3053]` | `1.9098` `[1.5321, 2.3297]` | `0.645` | `3.525` | `12.420` | `69.3% / 89.3%` |
| **${}^{1}\text{H}$ X-H** | **`GNN + HOSE` (unshipped scaffold)** | `99.64%` (`560`) | `1.1280` `[0.9805, 1.3029]` | `1.9121` `[1.5372, 2.3316]` | `0.645` | `3.525` | `12.420` | `69.3% / 89.1%` |
<!-- V0190-SYNC:END spec22_scaffold_5way_full -->

*(Note: 2 exchanging `X-H` protons in `D2O`/`CD3OD` are intentionally omitted by `predict_nmr_with_options`, giving `13,654 / 13,656` total `1H` coverage on `Scaffold`.)*

### 5.4 Honest Uncertainty Calibration (`P2-1`, `P2-4`), Known-Solvent Strata (`P2-3`) & Outliers

<!-- V0190-SYNC:BEGIN spec22_calibration_strata -->
1. **Empirical `1σ / 2σ / 3σ` Coverage & Frozen Scale Distinction (`P2-1`, `P2-4`)**: Reported `sd_ppm` (`±σ`) is a heteroscedastic Student-$t(\nu = 5)$ scale parameter, **not** a Gaussian `68% / 95%` confidence interval. Shipped `InChIKey-14` calibrates GNN sigma scales strictly on `val_spectrum_ids` via Student-$t(\nu=5)$ NLL (`0.97 / 1.13 / 1.69`; unshipped `Scaffold` `1.24 / 1.49 / 1.81`), and `nmr_predict.rs` feeds these directly into inverse-variance fusion **without** applying the exploratory `R2_DEV` 3-fold OOF CV post-fusion multipliers (`1.31 / 1.30 / 2.20` from `E6_E8_oof_fusion_and_calibration`, which gave `~67%–69%` OOF `1σ` coverage):
   - **`InChIKey-14` (`GNN+HOSE`, previously viewed)**: `13C` `1σ = 63.0%`, `2σ = 86.1%`, `3σ = 93.6%` (conformal `q68 = 1.15x`, `q95 = 3.49x`); `All-1H` `63.0% / 85.1% / 92.3%` (`q68 = 1.15x`, `q95 = 3.97x`); `1H C-H` `62.6% / 85.1% / 92.2%`; `1H X-H` `69.7% / 86.0% / 93.4%` (`q68 = 0.96x`, `q95 = 3.57x`).
   - **`Scaffold` (`GNN+HOSE`, previously viewed, unshipped)**: `13C` `62.8% / 86.7% / 94.3%` (`q68 = 1.15x`, `q95 = 3.27x`); `All-1H` `62.2% / 84.8% / 92.4%` (`q68 = 1.18x`, `q95 = 3.80x`); `1H C-H` `61.9% / 84.6% / 92.4%`; `1H X-H` `69.3% / 89.1% / 92.9%`.
   - **`NEW_2024_EXTERNAL_NMRNET_TEST` (previously viewed)**: Uncertainties are substantially **narrower** on the new 2024 cohort (`Organic`: `13C` `56.1% / 81.6%`, `All-1H` **`47.1% / 75.1%`**; `Full incl. OM`: `13C` `53.4% / 77.4%`, `All-1H` `47.1% / 73.9%`).
2. **Solvent Coverage & Class Strata (`P2-3`, `InChIKey-14` `GNN+HOSE`)**: `83.7%` of ${}^{13}\text{C}$ targets (`29,638 / 35,402`) and `86.9%` of ${}^{1}\text{H}$ targets (`9,962 / 11,468`) belong to `Other`:

| Stratum (`InChIKey-14`, `GNN+HOSE`) | ${}^{13}\text{C}$ `n` | ${}^{13}\text{C}$ MAE | ${}^{13}\text{C}$ RMSE | ${}^{1}\text{H}$ `n` | `All-1H` MAE | `All-1H` RMSE | `1H C-H` MAE / RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`KNOWN_SOLVENTS_ALL (<6)`** | `5,764` | `1.2957` | `2.4625` | `1,506` | `0.1476` | `0.3581` | `0.1252 / 0.2547` |
| `CDCl3` | `4,002` | `1.2380` | `2.3950` | `1,009` | `0.1296` | `0.2883` | `0.1153 / 0.2138` |
| `DMSO-d6` | `605` | `1.3919` | `2.4981` | `119` | `0.2200` | `0.6112` | `0.1358 / 0.2439` |
| `CD3OD` | `605` | `1.5528` | `2.9070` | `118` | `0.1333` | `0.2021` | `0.1333 / 0.2021` |
| `D2O` | `141` | `1.7627` | `3.2866` | `171` | `0.1668` | `0.4467` | `0.1668 / 0.4467` |
| `Acetone-d6` | `322` | `1.1483` | `1.9296` | `81` | `0.2373` | `0.5505` | `0.1213 / 0.2122` |
| `C6D6` | `89` | `1.2854` | `2.0844` | `8` | `0.2391` | `0.4042` | `0.2391 / 0.4042` |
| `Other` (unreported / non-canonical) | `29,638` | `1.0358` | `2.0882` | `9,962` | `0.1909` | `0.4311` | `0.1497 / 0.2705` |
| Class: `aromatic` / `sp3_aliphatic_C` | `15,509` / `9,838` | `0.9047` / `1.0977` | `1.6744` / `2.0428` | `3,108` / `4,214` | `0.1338` / `0.1338` | `0.2891` / `0.2399` | `0.1152` / `0.1338` MAE |
| Class: `sp3_alpha_ONF` / `carbonyl` | `4,850` / `2,112` | `1.1810` / `1.1463` | `2.9549` / `1.9620` | `2,766` / `51` | `0.1830` / `0.2770` | `0.3342` / `0.5325` | `0.1757` / `0.2770` MAE |
| Class: `sp2_alkene_other` / `sp` | `2,563` / `530` | `1.7760` / `1.2035` | `3.2162` / `2.2431` | `816` / `14` | `0.2208` / `0.1932` | `0.4072` / `0.2915` | `0.2215` / `0.1932` MAE |
| Class: `heteroatom_attached` | `--` | `--` | `--` | `499` | `0.8851` | `1.4731` | `--` |
<!-- V0190-SYNC:END spec22_calibration_strata -->

3. **Extreme Residuals (`P2-4`)**: Rare extreme test residuals (`max_ae = 148.37 ppm` ${}^{13}\text{C}$, `6.86 ppm` ${}^{1}\text{H}$ on `InChIKey-14`; `79.21 ppm` / `12.42 ppm` on `Scaffold`) are retained without filtering or model-based label removal; individual extreme test targets have not been audited against primary literature and are not attributed to database errors without independent verification.

### 5.5 Clean-Room Head-to-Head Comparison vs `NMRNet` (Xu et al., *Nat. Comput. Sci.* 2025)

To measure generalization against a 3D pre-trained baseline without test-set leakage, FERRIC (`FERRIC_NMRGNN_V2` + `nmr_hose_v2.onmr`) was benchmarked externally against `NMRNet` (fold 0 single-element 3D Uni-Mol checkpoints; `arXiv:2408.15681`, MIT code / CC-BY-4.0 Zenodo `13317524` & `19142375`).

- **Training-Set Overlap Disclosure**: `79.4%` (`6,249 of 7,870`) of FERRIC's Round-1 test `InChIKey-14` molecules appear in `NMRNet`'s public `nmrshiftdb2-2024` training split, so `NMRNet`'s published aggregate scores cannot be compared directly on FERRIC's full Round-1 test sets.
- **Previously Viewed Shared Cohorts (`boot_win_frac` = Paired Bootstrap Win Fraction, `R4-P1-2`)**: Pairing atoms strictly by `(mol_id, atom_idx, nucleus)` on `ZERO_LEAKAGE_SHARED_TEST` (`0` overlap with both FERRIC and NMRNet training sets) vs `NEW_2024_EXTERNAL_NMRNET_TEST` (`0` FERRIC overlap, **not overlap-free** for NMRNet: `13` of `297` candidates overlap NMRNet's training portion by `InChIKey-14`, including `8` of `99` scored structures and `5` of `40` organic ones, with `0` full InChIKey overlap). Both cohorts are **previously viewed** (evaluated in Round 2) and were NOT used for Round-3 tuning or selection; the original `overlap_audit.json` name `'unseen by both'` for the `297` candidates is wrong, and future holdouts/NMRNet comparisons must use the corrected filter excluding both tools' training sets:

<!-- V0190-SYNC:BEGIN spec22_nmrnet_comparison -->
| Cohort (**Previously Viewed** in R2; Unused in R3 Tuning) | `ik14` (`13C`/`1H`) / `mols` | Atoms | Nucleus / Subset | FERRIC `GNN+HOSE` MAE [95% CI] / RMSE [95% CI] | `NMRNet` (fold 0) MAE [95% CI] / RMSE [95% CI] | Paired $\Delta\text{MAE}$ / `boot_win_frac` |
| :--- | :---: | ---: | :--- | :---: | :---: | :---: |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `ik14` shipped V2) | `815` (`649`/`301`) / `819` | `7,118` | ${}^{13}\text{C}$ | `1.1390` `[1.0493, 1.2322]` / `2.1602` `[1.9198, 2.4132]` | `1.2231` `[1.1347, 1.3152]` / `2.2347` `[1.9801, 2.5031]` | `-0.0841` / `1.000` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `ik14` shipped V2) | `815` (`649`/`301`) / `819` | `2,409` | All-${}^{1}\text{H}$ | `0.1785` `[0.1587, 0.2015]` / `0.3760` `[0.3172, 0.4392]` | `0.1930` `[0.1729, 0.2161]` / `0.3833` `[0.3223, 0.4579]` | `-0.0144` / `0.997` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `ik14` shipped V2) | `815` (`649`/`301`) / `819` | `2,290` | `1H C-H` | `0.1458` `[0.1311, 0.1622]` / `0.2545` `[0.2242, 0.2884]` | `0.1640` `[0.1487, 0.1815]` / `0.2811` `[0.2512, 0.3153]` | `-0.0181` / `1.000` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `Scaffold` unshipped V2) | `790` (`576`/`298`) / `798` | `6,923` | ${}^{13}\text{C}$ | `1.4584` `[1.3795, 1.5369]` / `2.4695` `[2.2977, 2.6559]` | `1.3102` `[1.2337, 1.3930]` / `2.3300` `[2.1329, 2.5599]` | `+0.1483` / `0.000` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `Scaffold` unshipped V2) | `790` (`576`/`298`) / `798` | `2,583` | All-${}^{1}\text{H}$ | `0.2376` `[0.2136, 0.2673]` / `0.4915` `[0.3976, 0.5974]` | `0.2153` `[0.1936, 0.2402]` / `0.4367` `[0.3654, 0.5160]` | `+0.0223` / `0.001` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `Scaffold` unshipped V2) | `790` (`576`/`298`) / `798` | `2,501` | `1H C-H` | `0.2044` `[0.1857, 0.2283]` / `0.3486` `[0.3014, 0.4142]` | `0.1876` `[0.1698, 0.2096]` / `0.3208` `[0.2741, 0.3799]` | `+0.0168` / `0.001` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, **Combined**) | `1,528` (`1,169`/`572`) / `1,538` | `13,353` | **${}^{13}\text{C}$** | `1.2873` `[1.2297, 1.3488]` / `2.3177` `[2.1626, 2.4678]` | `1.2670` `[1.2107, 1.3295]` / `2.2939` `[2.1277, 2.4664]` | `+0.0202` / `0.136` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, **Combined**) | `1,528` (`1,169`/`572`) / `1,538` | `4,785` | **All-${}^{1}\text{H}$** | `0.2069` `[0.1915, 0.2250]` / `0.4363` `[0.3800, 0.4946]` | `0.2036` `[0.1889, 0.2204]` / `0.4139` `[0.3655, 0.4644]` | `+0.0033` / `0.219` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, **Combined**) | `1,528` (`1,169`/`572`) / `1,538` | `4,593` | `1H C-H` | `0.1752` `[0.1622, 0.1907]` / `0.3073` `[0.2747, 0.3482]` | `0.1754` `[0.1622, 0.1895]` / `0.3030` `[0.2721, 0.3410]` | `-0.0002` / `0.493` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`regen3D`, **Combined**, `3` RDKit fails) | `1,525` (`1,166`/`572`) / `1,535` | `13,321` | **${}^{13}\text{C}$** | `1.2831` `[1.2253, 1.3545]` / `2.3096` `[2.1644, 2.4731]` | `1.2802` `[1.2212, 1.3494]` / `2.3253` `[2.1645, 2.5135]` | `+0.0028` / `0.423` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`regen3D`, **Combined**, `3` RDKit fails) | `1,525` (`1,166`/`572`) / `1,535` | `4,785` | **All-${}^{1}\text{H}$** | `0.2069` `[0.1915, 0.2250]` / `0.4363` `[0.3800, 0.4946]` | `0.2052` `[0.1903, 0.2225]` / `0.4180` `[0.3704, 0.4672]` | `+0.0017` / `0.343` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`regen3D`, **Combined**, `3` RDKit fails) | `1,525` (`1,166`/`572`) / `1,535` | `4,593` | `1H C-H` | `0.1752` `[0.1622, 0.1907]` / `0.3073` `[0.2747, 0.3482]` | `0.1769` `[0.1635, 0.1913]` / `0.3063` `[0.2753, 0.3457]` | `-0.0016` / `0.643` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, `0` metals, **not overlap-free** for NMRNet) | `40` (`24`/`27`) / `41` | `969` | **${}^{13}\text{C}$** (**MISS** RMSE) | `1.4255` `[1.1529, 1.7891]` / `3.0995` `[2.0924, 4.5886]` | `1.2923` `[1.0575, 1.6029]` / `2.8732` `[1.7193, 4.5726]` | `+0.1332` / `0.013` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, `0` metals, **not overlap-free** for NMRNet) | `40` (`24`/`27`) / `41` | `811` | **All-${}^{1}\text{H}$** (**MISS**) | `0.2831` `[0.2312, 0.3456]` / `0.5091` `[0.3672, 0.6547]` | `0.1669` `[0.1259, 0.2084]` / `0.2997` `[0.2018, 0.3999]` | `+0.1161` / `0.000` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, `0` metals, **not overlap-free** for NMRNet) | `40` (`24`/`27`) / `41` | `790` | `1H C-H` | `0.2437` `[0.1933, 0.2903]` / `0.3551` `[0.2887, 0.4094]` | `0.1544` `[0.1153, 0.1947]` / `0.2405` `[0.1749, 0.2952]` | `+0.0893` / `0.000` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, **post-hoc sensitivity, overlap removed**, `0` metals) | `22` (`22` `1H`) | `719` | **All-${}^{1}\text{H}$** (**MISS**, `13C` unchanged) | `0.2993` / `0.5345` | `0.1770` / `0.3153` | Overlap removed (`5` org `ik14` excluded; saved predictions; no CIs) |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. 60 organometallics`, **not overlap-free** for NMRNet) | `99` (`45`/`67`) / `101` | `1,160` | **${}^{13}\text{C}$** (**MISS**) | `2.3555` `[1.8289, 3.1342]` / `5.9081` `[3.8414, 8.5514]` | `1.6127` `[1.3100, 2.0480]` / `3.9890` `[2.5651, 5.5701]` | `+0.7428` / `0.000` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. 60 organometallics`, **not overlap-free** for NMRNet) | `99` (`45`/`67`) / `101` | `986` | **All-${}^{1}\text{H}$** (**MISS**) | `0.3161` `[0.2690, 0.3804]` / `0.5431` `[0.4404, 0.6703]` | `0.1837` `[0.1485, 0.2264]` / `0.3281` `[0.2603, 0.4133]` | `+0.1324` / `0.000` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. 60 organometallics`, **not overlap-free** for NMRNet) | `99` (`45`/`67`) / `101` | `964` | `1H C-H` | `0.2846` `[0.2447, 0.3354]` / `0.4324` `[0.3764, 0.4972]` | `0.1732` `[0.1383, 0.2131]` / `0.2850` `[0.2361, 0.3358]` | `+0.1115` / `0.000` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. OM`, **post-hoc sensitivity, overlap removed**) | `59` (`59` `1H`) | `882` | **All-${}^{1}\text{H}$** (**MISS**, `13C` unchanged) | `0.3317` / `0.5665` | `0.1945` / `0.3439` | Overlap removed (`8` `ik14` excluded; saved predictions; no CIs) |

- **Matched Speed & Resource Caveat (`pre3D` vs `regen3D`)**: On `ZERO_LEAKAGE_SHARED_TEST` (`1,538` molecules), FERRIC runs in pure Rust CPU at **`4.73 ms/mol`** (`27.89 MB` peak RSS) from **`4.62 MB`** (`4.40 MiB`) of embedded assets. `NMRNet` uses `181.6 MiB` weights-only / `544.7 MiB` checkpoint per nucleus (`~1.09 GB` for `13C + 1H`): with `pre3D` (dataset-supplied 3D coordinates), MPS forward latency is `3.40 ms/mol` (`13C`) and `4.08 ms/mol` (`1H`, `1120.8 MB` RSS); with `regen3D` (RDKit 3D conformer generation `12.14 ms/mol`, `3/1,538` conformers failed) + MPS forward `4.18/4.47 ms/mol`, peak RSS is `1287.0 MB`.
- **Checkpoint Selection & Unshipped Model Caveats**: (1) Combined `ZERO_LEAKAGE_SHARED_TEST` uses FERRIC's shipped `InChIKey-14` V2 bundle for the `815` `ik14` subset and the separate **unshipped** `Scaffold` V2 bundle for the `790` `Scaffold` subset (`713` scaffold-only). (2) `NMRNet`'s Zenodo `19142375` `checkpoint_best.pt` weights use `split_mode=cross_valid`, `nfolds=5`, `fold=0`, `cv_seed=42`, `best_checkpoint_metric=valid_rmse` on `train.lmdb`, and upstream per-epoch training logs are not bundled in the Zenodo release.
- **`new_2024_external.sdf` Full Context, NMRNet Overlap Disclosure & Gate Verdicts (`first scored in Round 3; not pre-specified; now viewed; FERRIC only`)**: Full `new_2024_external.sdf` contains `1,467` records (`1,423` unique `ik14`), with **`0` FERRIC overlap** across all `1,423` structures. However, the original `overlap_audit.json` (`fab1c8d5...`) / `audit_overlap.py` (`d5d86399...`) name `'unseen by both'` for the `299`-record (`297` `ik14`) candidate subset is **wrong**: it removed FERRIC training data only, and by `InChIKey-14`, `13` of the `297` candidates (`8` of the `99` scored structures, including `5` of the `40` organic ones; `0` full InChIKeys) appear in `NMRNet`'s training portion (`1,139 / 1,423` in full file). Therefore the `99`-`ik14` `NEW_2024_EXTERNAL_NMRNET_TEST` comparison is labeled **not overlap-free** for NMRNet (`ZERO_LEAKAGE_SHARED_TEST` does exclude NMRNet train and is unaffected; future holdouts and NMRNet comparisons must use the corrected filter excluding both tools' training data). All `8` overlapping scored structures have `1H` shifts only (`13C` is unchanged). In the post-hoc sensitivity analysis computed from saved predictions, excluding those structures yields `1H` MAE/RMSE: organic (`22` structures / `719` atoms) FERRIC `0.2993 / 0.5345` vs NMRNet `0.1770 / 0.3153`; with organometallics (`59` / `882`) FERRIC `0.3317 / 0.5665` vs NMRNet `0.1945 / 0.3439` -- FERRIC still misses the `1H` gate and overlap does not explain its gap to NMRNet. Subsets of all `1,467` records (first scored in Round 3; not pre-specified; now viewed; FERRIC only): `full_1467_sdf_organic_ferric_unseen` (`93` `13C` / `136` `1H` `ik14`) gets `13C 1.2755 / 2.3465` (**PASS**), `All-1H 0.2498 / 0.4140` (`3,993` paired; CLI parent-atom `3,700` rows `0.2519 / 0.4165`, both **MISS**), `Additivity 3.8089` (**MISS**); `full_1467_sdf_with_om_ferric_unseen` (`233` `13C` / `300` `1H` `ik14`) gets `13C 2.7012 / 6.3211` (**MISS**), `All-1H 0.2874 / 0.4914` (**MISS**), `Additivity 4.6738` (**MISS**). Crucially, on the `0`-metal `organic_chem_eval_subset` (`99`-`ik14` cohort), FERRIC still misses `All-1H` (`0.2831 / 0.5091`, `1H C-H 0.2437` vs `NMRNet` `0.1544`) and `13C` RMSE (`3.0995` vs `2.80`), so the organic `1H` gap is intrinsic and **not** caused by organometallics.
<!-- V0190-SYNC:END spec22_nmrnet_comparison -->

---

## 6. CLI Contract, GUI Integration & Reproducibility

### User CLI (`ferric chem`) & Dataset Exporter

```bash
# Default Ensemble (FERRIC_NMRGNN_V2 + ONMR v2 HOSE + Additivity fallback) with provenance & +/- sigma
ferric chem --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" --solvent CDCl3 --mhz 600 --predictor ensemble --details

# Ablate individual prediction engines or load custom ONMR v2 / GNN bundles (V1 or V2)
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --solvent DMSO-d6 --predictor gnn --details
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --hose-table ./local_full.onmr --gnn-weights ./custom_gnn.bin --predictor hose --details
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --predictor additivity --details

# Build optional local full ONMR v2 HOSE table or evaluate an SDF with per-atom TSV/JSONL export
ferric chem --build-hose --in ./nmrshiftdb2withsignals.sd --out ./local_full.onmr
ferric chem --eval --in ./heldout_exp.sd --predictor ensemble --per-atom-out ./eval_atoms.tsv
```

- **Strict Single-Engine Evaluation & Fallback Reporting (`P1-8`)**: In `--eval`, atoms where `--predictor hose` or `--predictor gnn` falls back to `Additivity` are excluded from `covered` single-engine metrics and reported separately in the full-set fallback summary. In normal CLI output, fallbacks are marked explicitly via `[fallback: additivity]` even without `--details`. `--mhz` rejects non-finite or out-of-range (`10.0..=2000.0`) values (`P2-12`).
- **GUI Solvent Propagation & Heteroscedastic Auto-Assign (`P1-7` & `P1-9`)**: Both the `Octet` Chemical Studio (`octet_prediction_solvent_combo`) and the 1D Stack (`stack1d_predict_solvent_combo`) expose explicit solvent `ComboBox` controls (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`, `Unreported`); changing the solvent clears stale `auto_assign_result`, refreshes predictions, and propagates into `JCAMP-DX` export. `octet_assign.rs` consumes calibrated `sd_ppm` directly in a heteroscedastic Student-$t(\nu = 5)$ + `2 * ln(sigma / sigma_floor)` normalized matching cost.

### Reproducible Training, Feature Export & Step C Evaluation History (`R3-P1-2`, `P2-1`, `P2-3`)

- **Scaffold-Key Re-Export Audit (`P2-3`, `P2-2`)**: Canonical aromaticity changed `scaffold_key` on `575` records in `records.jsonl`; the frozen `Scaffold` partition retains `0 train/test, 0 train/val, 0 val/test` overlap on the original Round-1 `scaffold_key`s and `0 train/test, 2 train/val, 0 val/test` under Round-3 canonical `scaffold_key`s.
- **Step C Freeze & Multi-Run Chronology (`R4-P1-1`, `R3-P1-2`, `P2-1`)**: Model commit `3db8a88` (`19:36:35` EST, `nmr_gnn_v2.bin` built `16:28`) and release binary `target/release/ferric` (`19:37:58` EST) preceded all Step C evaluations. Initial `R3_FREEZE_MANIFEST.json` (`e43ee95d...`, `19:44:44` EST) preceded Attempt 0 (`19:44:48..19:46:09`), which **scored all 7 Cohort 1 evaluations (`v0.18.0`, `additivity`, `hose`, `gnn`, `gnn+hose`, and the two full-HOSE runs) plus Cohort 2 scaffold `v0.18.0` (`19:46:08`), then failed at scaffold additivity (`19:46:09`, transcript `L155`)**. After Cohort 2 flag wiring was fixed, `R3_FREEZE_MANIFEST.json` was rewritten after Attempt 0 scoring (`1a6f7ccc...`, `19:46:38..19:46:49`). Run 1 (`19:46:38..19:52:28`) scored Cohorts 1-3 and original 99-`ik14` Cohort 4 before crashing on leading newlines in `new_2024_external.sdf`. The `81,333`-byte `run_stepc_r3.py` (`e01a4471...`) was saved at `19:52:43` after Run 1, `R3_FREEZE_MANIFEST.json` was rewritten a second time after scoring (`d57fb7b9...`, `19:52:44`), and Run 2 (`19:52:49..20:00:14`) used that `81,333`-byte evaluator **for Run 2 only**, overwriting Attempt 0 and Run 1 outputs (so Attempt 0 and Run 1 files/manifests cannot be independently diffed, though `3db8a88` reproduces the four `InChIKey-14` CLI files Claude checked -- `GNN+HOSE`, `GNN`, `HOSE`, and `additivity` -- byte-for-byte). After Run 2, the cargo-test ignored-test flag was removed from the `cisd3` `pdata` cargo test invocation (`20:01:54`, changing `run_stepc_r3.py` from `81,333 B` `e01a4471...` to `81,320 B` `cf717896...` with identical small-molecule scoring code) and `stepc_r3_master_report.json` was rewritten (`20:01:55`). All details are preserved alongside `R3_FREEZE_MANIFEST_CORRECTION_20261130_R5.json` (`sha256=64899d671a0866ff51c23064d1c64324d4513a8158973baea563a9edf77b96a0`), which supersedes `R3_FREEZE_MANIFEST_CORRECTION_20261130.json` (`a1c12868...`, preserved unmodified) for Attempt 0 and adds the `R4-P1-2` overlap sensitivity record.

```bash
# 1. Export order-invariant 92/18/7 V2 graph tensors, median targets, and raw-spectra audit
cargo +1.100.0 run --release -p nmr-core --example export_nmrshiftdb_features -- \
  --sdf ./scratch/nmrshiftdb2/nmrshiftdb2withsignals.sd \
  --target-agg median --compare-ring-fix \
  --dump-raw-spectra ./scratch/v0190_r2/raw_spectra.jsonl \
  --out-dir ./scratch/v0190_r2/features_v2

# 2. Train FERRIC_NMRGNN_V2 (e3c_shared_dual), build train-only ONMR v2 tables & verify Rust parity
uv run --with torch --with numpy scripts/build_nmr_shift_models.py \
  --features-dir ./scratch/v0190_r2/features_v2 \
  --gnn-engine-manifest ./Cargo.toml \
  --target-dir ./target \
  --scratch-dir ./scratch/v0190_r2/run_v2 \
  --out-bundle crates/nmr-core/data/nmr_gnn_v2.bin \
  --out-hose crates/nmr-core/data/nmr_hose_v2.onmr
```

---

## 7. Honest Scope & Known Limitations

1. **2D Topological Graph Stereochemistry & Diastereotopic Protons**: `NmrGraphFeatures` encodes 2D bonding topology and CIP `(E)/(Z)` double-bond geometry (`edge_attr[11..14]`), without 3D coordinates, conformer ensembles, or chiral-center `(R)/(S)` splitting. Consequently, diastereotopic $\text{CH}_2$ protons adjacent to a stereocenter share one heavy-atom node and receive a single averaged ${}^{1}\text{H}$ shift.
2. **All-${}^{1}\text{H}$ Gate Miss, Organic `1H` Gap & Labile `X-H` Scatter**: On `InChIKey-14`, `All-1H` (`0.1853 / 0.4223 ppm`) misses the pre-registered `0.18 / 0.30 ppm` gate because labile `X-H` protons (`OH`/`NH`/`SH`; `5.3%` of targets, `0.8801 / 1.4422 ppm`) depend strongly on concentration, pH, trace water, and temperature absent from 2D graphs, whereas non-labile `1H C-H` (`94.7%` of targets) achieves `0.1464 / 0.2684 ppm`. Crucially, on the `0`-metal `organic_chem_eval_subset` of `NEW_2024_EXTERNAL_NMRNET_TEST` (`40` `ik14` / `41` mols), FERRIC still misses both `All-1H` (`0.2831 / 0.5091 ppm`, `1H C-H` `0.2437 / 0.3551 ppm`) and `13C RMSE` (`3.0995` vs `2.80 ppm`), so the organic `1H` gap is intrinsic to 2D generalization and not explained by organometallics.
3. **Additivity Fallback Gate Status (`T24.1`)**: Literature-initialized empirical additivity tuned on `R2_DEV` cuts `13C` additivity MAE from `6.8036` (`v0.18.0`) to `3.7827 ppm` on `InChIKey-14` (`95% CI [3.7076, 3.8635]`, crossing `3.80 ppm`), while missing `<= 3.80 ppm` on `Scaffold` (`3.9840 ppm`) and `NEW_2024_EXTERNAL_NMRNET_TEST` (`4.0444 ppm` organic / `4.5356 ppm` full).
4. **Heavy-Tailed Uncertainty Intervals**: Reported `sd_ppm` is a Student-$t(\nu = 5)$ scale parameter whose empirical `2σ` coverage (`~85%–87%` on `InChIKey-14`/`Scaffold`, dropping to `47.1%` `1σ` / `75.1%` `2σ` for `All-1H` on the `2024` organic external cohort) is narrower than a Gaussian `95%` interval (`3.50x–3.90x` conformal multiplier required for `95%` coverage).
5. **Organometallic Complexes, Internal Keys, Macrocycles & Tautomers (`P2-14`)**: Complexes containing transition metals, lanthanides, or elements outside `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` intentionally bypass `NmrGnnBundle` and fall back to HOSE lookup or empirical additivity (`2.3555 / 5.9081 ppm` ${}^{13}\text{C}$ on `NEW_2024_EXTERNAL_NMRNET_TEST` when including `60` organometallics vs `1.4255 / 3.0995 ppm` on `41` organic molecules). In addition (`P2-14`), FERRIC's internal 14-char structural key `compute_inchikey_stub` depends on caller atom order (unlike canonical InChIKey), ring detection is bounded to cycles of `5..=24` heavy atoms (larger macrocycles fall back cleanly), predictions reflect the explicit tautomer/protonation state supplied in SMILES/Molfile, and the standalone `Scaffold`-split V2 model remains an unshipped diagnostic bundle (`--predictor` selects shipped `InChIKey-14` models only).
6. **Conjugated Macrocycles, `Se+`/`Te+` Rings, & Mesoionic Formal-Charge Kekule Deferral (`R3-P1-1`, `v0.19.1` `T25.0`)**: Atom-order and bond-line order invariance (`4,278` `ik14` + `4,319` `scaffold`) holds when Kekule bond orders are fixed, whereas an independent 3-variant RDKit Kekule test (`V0190_R3_CLAUDE_VERDICT.md`) showed `6 / 4,278` `InChIKey-14` (`4` additivity) and `16 / 4,319` `Scaffold` (`15` additivity) molecules (`20` unique `GNN+HOSE` molecules: `17` conjugated macrocycles such as porphyrins/`2296` up to `19.6 ppm` ${}^{13}\text{C}$, and `3` selenopyryliums up to `1.52 ppm` ${}^{1}\text{H}$; `CC1=CC=CC=[Se+]1` vs `CC1=[Se+]C=CC=C1` gives `169.8 vs 196.0 ppm` = `26.2 ppm` ${}^{13}\text{C}$; `Te+` rings fall back to additivity and also differ; mesoionic `N-phenylsydnone` alternate zwitterionic formal-charge Lewis SMILES `[O-]C1=C[N+](Ph)=NO1` vs `O=C1C=[N+](Ph)[N-]O1` differ while `O=c1c[n+](-c2ccccc2)[n-]o1` is invariant). Per maintainer decision (`2026-11-30`), the code fix is deferred to `v0.19.1` (`T25.0`).
7. **`v0.19.0`-Only Maintainer Release Exception (`2026-11-30`)**: Original pre-registered gate limits (`All-1H <= 0.18 / 0.30 ppm`, `13C <= 1.45 / 2.80 ppm`, `Additivity 13C <= 3.80 ppm`), every `MISS` verdict reported in Section 5, and open `[ ]` status on `T24.1` and `T24.3` remain unchanged. Per maintainer `(M)` decision (`2026-11-30`), `v0.19.0` may ship under a **`v0.19.0`-only release exception** for the missed accuracy gates (`190.gate:P1-1` `All-1H`, `190.core:P1-2` additivity), which is neither a gate change nor a `PASS`.

---

## 8. `v0.19.1` Foundation (`T25.0` Kekule Fix & Retrain + `T25.2a` Sealed Holdouts & `M6` Calibration)

Manifests and baseline summaries for `v0.19.1` are recorded in [`docs/benchmarks/v0191_t25_0_baseline.json`](../benchmarks/v0191_t25_0_baseline.json), [`docs/benchmarks/v0191_sealed_holdouts_manifest.json`](../benchmarks/v0191_sealed_holdouts_manifest.json), [`docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt`](../benchmarks/v0191_excluded_holdout_standard_ik14.txt), and [`docs/benchmarks/v0191_t25_2a_dev_benchmark.json`](../benchmarks/v0191_t25_2a_dev_benchmark.json). All `v0.19.0` historical records in Sections 1-7, `V0190-SYNC` tables, original accuracy gate limits, and open `[ ]` status on `T24.1`/`T24.3` remain unchanged. Neither Holdout A nor Holdout B has been scored (`no_model_scored_on_holdouts: true`).

### 8.1 `T25.0` Conjugated Macrocycle, `Se+`/`Te+`, & Kekule-Variable Bond Fix

1. **Root Perception Fixes (`crates/nmr-core/src/octet_mol/stereo.rs`, `graph.rs`, `smiles_inchi.rs`, `octet_analyt/{mod,nmr_gnn,nmr_predict}.rs`, commit `cc09cff` cherry-picked from `528e7cf8`)**:
   - **`Se+` / `Te+` / `[B-]` / Cyclic `P(V)` Valence & Huckel Aromaticity**: Added `(34, 1)`, `(52, 1)`, `(5, -1)`, and degree-4 cyclic `(15, 0)` `=P(X)2-` pi contributions and kekulization rules, lowercase `"te"` SMILES parsing, and `"Te"` exo-double heteroatom support.
   - **Conjugated Macrocycles & Bridged Annulenes (`R3 P2-2`)**: Extended `MAX_AROM_CYCLE_LEN = 26`, restricted cycle BFS to the 2-edge-connected pi-eligible subgraph `P` (preventing `sp3` bridges such as chlorins and methano[10]annulene from shortcutting perimeter aromatic cycles), and replaced index-order `.take(12)` when `m_rings > 24` with canonical 2-round Weisfeiler-Lehman coloring + `CycleSig` tie-group selection.
   - **Non-Huckel Kekule-Variable Bonds (`find_kekule_variable_bonds`)**: Exact Lovasz-Plummer / Edmonds (1965) blossom alternating-cycle detection marks edges in `G_match` whose `1/2` bond order varies across valid Kekule matchings without altering Huckel `4n+2` aromaticity. GNN node/edge features normalize variable edges (`0.5/0.5` bond-order split, `ez = None`, `hyb = sp2`, invariant biphenylene 4-ring links), HOSE encodes `*`, and Additivity averages across variable bond partners.
2. **Corpus-Wide Kekule & Atom-Order Audit (`0` Failing Molecules)**:
   - Evaluated under the formal-charge-preserving, same-atom-connectivity Kekule policy (retaining formal-charge-preserving Kekule bond isomers including `Se+`/`Te+` rings, conjugated macrocycles, and phenyl rings on mesoionic molecules, while excluding zwitterionic formal-charge shifts such as mesoionic sydnone resonance forms):
   - **`InChIKey-14`** (`4,278` records / `2,450` multi-Kekule): `0` failing (`0` `4f_or_source`, `0` `1e6_or_source`, `0` `exact_f64`, `max_13c_delta = 0.0`, `max_1h_delta = 0.0`, `max_sd_delta = 0.0`) across `ensemble`, `gnn`, `hose`, and `additivity`.
   - **`Scaffold`** (`4,319` records / `2,738` multi-Kekule): `0` failing (`0` `exact_f64`, `0.0` `13C`/`1H`/`sd` delta) across all 4 modes.
   - **`nmrshiftdb2withsignals.sd`** (`58,187` records / `43,021` unique eval / `24,787` multi-Kekule): `0` failing (`0` `exact_f64`, `0.0` `13C`/`1H`/`sd` delta) across all 4 modes, plus `0/21` diffs in `te_and_probe_details_audit` (`Se+`, `Te+`, `12`-/`16`-atom rings, bridged annulenes, macrocycles).
3. **`T25.0` Retrained Baseline, Embedded Assets, Parity & Historical Deltas (`4493852`)**:
   - Feature re-export changed `162 / 44,279` records (`158` unique `ik14`, `1,793` atom rows, `3,298` edge rows, `290` `13C` & `1,142` `1H` HOSE atoms) relative to Round-3; `0` overlap across all `42,409` verified `mol_id`s with the `449` sealed holdout keys (`docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt`).
   - Retrained `InChIKey-14`, `Scaffold`, and 3-fold `r2_dev_oof` using identical frozen `v0.19.0` hyperparameters (`D=136, E=48, L=7, K=4, epochs=75, qat_frac=0.78, target_agg=median`).
   - **Shipped Embedded Assets (`4,686,320` B total = `4.686320 MB` <= `5.0 MB`)**:
     - `crates/nmr-core/data/nmr_gnn_v2.bin` (`M6`-calibrated): `2,664,098` B, SHA-256 `c48c174e4000ceec9675247515c15058fe1ea8054e07c702519a58b77f38e62b`.
     - `crates/nmr-core/data/nmr_hose_v2.onmr`: `1,953,814` B, SHA-256 `6b6c90437b1c674d84700b19de960193d5b9044b11471e7a1d70141e59638ecf` (`195,379` entries: `126,821` `c13`, `41,663` `h1`, `19,870` `solv_c13`, `7,025` `solv_h1`; `0` duplicate hashes).
     - `crates/nmr-core/data/nmr_train_scaffolds_v2.bin` (`FERRSCAF` v1): `68,408` B, SHA-256 `74394cac8d3f3b4d7921a9392f0d1ed6b9f0dcbb13b46eb70cf8fef301fc5b51` (`8,549` sorted unique `u64` hashes via Rust `compute_murcko_scaffold_hash` strictly from `35,424` `InChIKey-14` train records / `32,867` unique `ik14`s, `4,624` acyclic, `0` overlap with val/test/holdout blocklist).
   - **Rust-vs-Python Parity & Runtime**: GNN pre-fusion (`InChIKey-14`, `4,427` mols): `max_c13_mu_diff = 8.0109e-05 ppm`, `max_c13_sd_diff = 8.052e-05 ppm`, `max_h1_mu_diff = 5.484e-06 ppm`, `max_h1_sd_diff = 1.306e-05 ppm` (`max_overall = 8.052e-05 < 1e-4 ppm`); full `M6` Ensemble CLI (`ferric chem --eval` vs Python on non-symmetry-averaged atoms): `13C` `35,376/35,402` `max_sd_diff = 8.370e-05 ppm`, `1H` `11,467/11,468` `max_sd_diff = 1.344e-05 ppm`. Pure-Rust V2 CPU inference latency (`test_v2_latency_under_5ms_per_mol`): **`3.620 ms/mol`** (`< 5.0 ms/mol`).
   - **Historical `y_median` Comparison vs Round-3 (Previously Viewed, Uncalibrated MAE/RMSE)**: `InChIKey-14` (`4,427` recs): `ensemble` `13C = 1.0703 / 2.1194 ppm` (R3 `1.0781 / 2.1536`, delta `-0.0078 / -0.0342`), `All-1H = 0.1840 / 0.4229 ppm` (R3 `0.1853 / 0.4223`, delta `-0.0012 / +0.0006`), `Additivity 13C = 3.7872 / 6.2057 ppm` (R3 `3.7827 / 6.1919`, delta `+0.0045 / +0.0138`). Separate unshipped `Scaffold` (`4,393` recs, `scaffold_gnn_v2.bin` `2663514 B` sha256 `4b416e02...` + `scaffold_train_pruned.onmr` `1,953,744 B` sha256 `ba8069cf...`): `ensemble` `13C = 1.3924 / 2.4399 ppm` (R3 `1.3902 / 2.4308`), `All-1H = 0.2251 / 0.4676 ppm` (R3 `0.2312 / 0.5103`).

### 8.2 `T25.2a` Sealed Holdouts A & B (`v0.19.1` Pre-Registered Unseen Evaluation Cohorts)

1. **Strict Sealing, Zero Scoring & License Audit (`docs/benchmarks/v0191_sealed_holdouts_manifest.json`)**:
   - Both holdouts were curated exclusively from post-2024 **strictly experimental** open-access spectra (`calculated_or_predicted_excluded: true`) with permissive licenses only (`CC-BY-4.0`, `Public Domain`, `Open Content Data`; documented in `THIRD_PARTY.md`): `Edmond CBCNQG` (`CC-BY-4.0`, `doi:10.17617/3.CBCNQG`), `BMRB 2025-2026` (`Public Domain`, free access, `© UConn Health`, citation requested, 13 entries), `Zenodo 19458261` (`CC-BY-4.0`), 32 `CC-BY-4.0` 2025-2026 literature articles, and 2 live post-`2026-03-15` `NMRShiftDB2` entries (`Open Content Data`).
   - Actual SDF/JSONL holdout spectra remain sealed outside the repository (`no_model_scored_on_holdouts: true`); manifest records SHA-256 digests (`holdout_a_v0192.sdf`: `a43afad6958adf493f51a00cde4d5381497ad3478c8924cf84d83a50477838d8`, `1,537,509 B`; `holdout_a_v0192.jsonl`: `610cba93fa32da732670b5f420fd3c4bccc4b8c5d690a3d0956fd9497fb5045b`, `1,502,545 B`; `holdout_b_v0200.sdf`: `fba828a5e24cd79d1bc6d1e197642ab91985c8090c52c3dac677395bc99881f5`, `1,504,446 B`; `holdout_b_v0200.jsonl`: `dada17c9c9b9917e2479c62a18e8444d555ef435257b6ed3daeac1732281d37b`, `1,473,814 B`; `v0191_excluded_holdout_standard_ik14.txt`: `6312d2d56a3745b02676228ebb80268e16dc43ac73823e7af2b722c1a1d27656`, `6,735 B`, `449` standard IUPAC `InChIKey-14` keys).
   - **Stratum Counts & Leakage Isolation**:
     - **Holdout A (`v0.19.2`)**: `259` records, **`225` unique standard `InChIKey-14`** (`225` `13C`, `225` `1H`; `>= 200` gate PASS), `4,408` `13C` / `6,197` `1H` signals, `67` unique scaffolds incl. acyclic (`66` cyclic, `92` acyclic `ik14`).
     - **Holdout B (`v0.20.0`)**: `262` records, **`224` unique standard `InChIKey-14`** (`224` `13C`, `224` `1H`; `>= 200` gate PASS), `4,197` `13C` / `6,151` `1H` signals, `64` unique scaffolds incl. acyclic (`63` cyclic, `87` acyclic `ik14`).
     - **Organometallic Stratum**: `0` permissive post-2024 organometallic structures passed quality gates (`organic_primary`: `521` records / `449` unique `ik14`; `organometallic`: `0`).
     - **Standard `InChIKey-14` Overlap**: `0` between Holdout A & B; `0` vs `nmrshiftdb2withsignals.sd` (`56,493`), FERRIC exclusion universe (`56,500`), `R2/R3` scanned cohorts (`42,769`), `NMRNet` train (`33,625`), and `NMRNet` valid (`8,657`).
     - **Bemis-Murcko Scaffold Overlap**: `0` cyclic scaffolds shared between Holdout A & B (`1` `ACYCLIC` shared); `12` cyclic scaffolds shared between Holdout A & `R2_DEV` (`12` vs all `NMRShiftDB`); `6` cyclic scaffolds shared between Holdout B & `R2_DEV` (`7` vs all `NMRShiftDB`); `18` union cyclic scaffolds shared with `R2_DEV` (`19` vs all `15,624` `NMRShiftDB` cyclic scaffolds).

### 8.3 `M6_alea_epi_hose_scaf_ens` Student-$t(\nu=5)$ Uncertainty Calibration & Dev Benchmark

1. **`M6` Formulation & Rust Integration (`nmr_gnn.rs`, `nmr_predict.rs`, `UncertaintyCalibrationV1`)**:
   - Separate dev calibration targets for Student-$t(\nu=5)$: `1 sigma` theoretical coverage `~63.68%` (gate `[60%, 68%]`), `2 sigma` theoretical coverage `~89.81%` (gate `[86%, 93%]`). Nominal quantile intervals are kept strictly separate from `sd_ppm` via `student_t5_interval_68` (`+-1.103668 * sd_ppm`) and `student_t5_interval_95` (`+-2.570582 * sd_ppm`) exposed on `NmrSignal::interval_68_ppm` / `interval_95_ppm`.
   - `M6` decomposes aleatoric (`s_al * mean(sigma_k^2)`) and epistemic (`s_ep * var(mu_k)`) GNN variance, applies a scaffold-novelty multiplier (`s_novel`, looked up via binary search in embedded `nmr_train_scaffolds_v2.bin` using Rust's exact `compute_murcko_scaffold_hash`), and fuses with Empirical-Bayes HOSE (`s_hose_hit * sigma_HOSE,eff` and `disagree_scale * w_g * w_h * (mu_GNN - mu_HOSE)^2`).
   - **Pooled `T25.0` `r2_dev_oof` Parameters (`0` overlap with `8,319` excluded test/holdout `ik14`s)**:
     - `${}^{13}\text{C}$`: `s_al = 1.0478928157294394`, `s_ep = 1.25295745998208`, `gnn_sd_scale = 1.0`, `disagree_scale = 2.1304331265411913`, `s_hose_hit = 0.7338473673825006`, `s_novel = 1.1963056802041874`.
     - `${}^{1}\text{H}$`: `s_al_ch = 1.1418774478427227`, `s_ep_ch = 1.4460970044394894`, `s_al_xh = 1.6392785170942272`, `s_ep_xh = 2.3331754033476733`, `gnn_sd_scale = 1.0`, `disagree_scale = 1.3744897660823152`, `s_hose_hit = 0.8394713819289032`, `s_novel_ch = 1.3216133623316753`, `s_novel_xh = 1.2538155631174421`.
2. **Nested 3-Fold `r2_dev_oof` Calibration Results (`282,512` `13C` / `97,691` `1H`, 1,000-rep `ik14`-clustered 95% CIs)**:
   - Uncalibrated `M1b_per_head_alea_ens` fails `13C ALL` (`NLL = 1.6709`, `1s = 59.26%`, `2s = 83.07%`), `13C NOVEL_SCAF` (`NLL = 2.0612`, `1s = 52.33%`, `2s = 77.91%`), and `1H NOVEL_SCAF` (`NLL = 0.1702`, `1s = 54.13%`, `2s = 79.35%`).
   - **`M6_alea_epi_hose_scaf_ens` passes all coverage and NLL gates across every stratum (`< 0.7%` seen/novel gap)**:

| Nucleus & Stratum (`r2_dev_oof` Nested 3-Fold) | `n` (`mols`) | Student-$t$ NLL [95% CI] | `1s` Cov `[60-68%]` | `2s` Cov `[86-93%]` | `68%` / `95%` Nom Cov | `w68` (mean/med) | `w95` (mean/med) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13C` `ALL`** | `282,512` (`25,772`) | `1.6245` `[1.6134, 1.6352]` | `66.53%` | `88.37%` | `70.28% / 92.97%` | `2.581 / 2.092` | `6.012 / 4.872` |
| **`13C` `SEEN_SCAF`** | `221,187` (`21,819`) | `1.5325` `[1.5209, 1.5442]` | `66.68%` | `88.32%` | `70.43% / 92.88%` | `2.290 / 1.932` | `5.333 / 4.500` |
| **`13C` `NOVEL_SCAF`** | `61,325` (`3,953`) | `1.9563` `[1.9324, 1.9804]` | `65.99%` | `88.54%` | `69.71% / 93.31%` | `3.633 / 3.040` | `8.462 / 7.081` |
| **`1H` `ALL`** | `97,691` (`13,250`) | `-0.3382` `[-0.3574, -0.3170]` | `67.28%` | `88.24%` | `70.90% / 92.55%` | `0.441 / 0.254` | `1.028 / 0.592` |
| **`1H` `SEEN_SCAF`** | `72,478` (`10,507`) | `-0.4887` `[-0.5117, -0.4633]` | `67.39%` | `88.21%` | `70.99% / 92.48%` | `0.380 / 0.215` | `0.886 / 0.501` |
| **`1H` `NOVEL_SCAF`** | `25,213` (`2,744`) | `0.0944` `[0.0631, 0.1246]` | `66.96%` | `88.32%` | `70.64% / 92.77%` | `0.617 / 0.436` | `1.437 / 1.015` |
| **`1H_CH` `SEEN_SCAF`** | `68,234` (`10,503`) | `-0.6113` `[-0.6349, -0.5868]` | `67.27%` | `88.28%` | `70.88% / 92.57%` | `0.272 / 0.204` | `0.634 / 0.475` |
| **`1H_CH` `NOVEL_SCAF`** | `24,200` (`2,743`) | `0.0237` `[-0.0086, 0.0565]` | `66.91%` | `88.33%` | `70.62% / 92.84%` | `0.523 / 0.419` | `1.217 / 0.976` |
| **`1H_XH` `SEEN_SCAF`** | `4,244` (`3,170`) | `1.4817` `[1.4257, 1.5366]` | `69.23%` | `87.04%` | `72.71% / 91.00%` | `2.115 / 1.636` | `4.927 / 3.810` |
| **`1H_XH` `NOVEL_SCAF`** | `1,013` (`682`) | `1.7840` `[1.6773, 1.8995]` | `68.11%` | `88.15%` | `70.98% / 91.02%` | `2.870 / 2.354` | `6.684 / 5.482` |

3. **Dev-Only HOSE vs Larger Standalone GNN Benchmark (`docs/benchmarks/v0191_t25_2a_dev_benchmark.json`, `RETAIN_GNN_PLUS_HOSE`)**:
   - Two-stage pre-registered selection on `R2_DEV` (`35,875` records, `0` holdout overlap) with `<= 5,000,000` B embedded budget and `<= 5.0 ms/mol` single-pass Rust CPU latency gate:
   - **Stage 1 Latency Prescreen**: `run_1_gnn_hose_v0190_ref` (`4,616,344` B) = `3.8425 ms/mol` (**PASS**; actual `3.8119 ms/mol`, `dual = 7.6239`), whereas all 5 larger standalone GNN candidates (`run_2` `d160_e56_l7_k4` `3.603 MB` `5.1503 ms/mol`, `run_3` `d184_e64_l7_k4` `4.683 MB` `6.7497 ms/mol`, `run_4` `d160_e56_l10_k4` `4.807 MB` `7.1142 ms/mol`, `run_5` `d136_e48_l7_k7` `4.661 MB` `6.7315 ms/mol`, `run_6` `d176_e64_l8_k4` `4.861 MB` `7.1736 ms/mol`) exceed `5.0 ms/mol` and fail the latency gate.
   - **Stage 2 Fold-0 Diagnostic (`run_2` vs `run_1`, `11,089` molecules)**: `run_2` (`13C = 1.1563 / 2.3240`, `1H_all = 0.1919 / 0.4474`, `composite_mae = 2.3077`) vs `run_1` (`13C = 1.1633 / 2.3269`, `1H_all = 0.1917 / 0.4472`, `composite_mae = 2.3134`) yields `delta_composite_mae = -0.0057` (`95% CI [-0.0149, +0.0037]`, crosses `0`, `boot_win_frac = 0.892`) and degrades Student-$t$ NLL (`delta_13C_st5_nll = +0.0086 [+0.0039, +0.0131]`, `delta_1H_all_st5_nll = +0.0125 [+0.0040, +0.0213]`). Selection result: **`RETAIN_GNN_PLUS_HOSE`** (`0` qualifying standalone GNNs).
