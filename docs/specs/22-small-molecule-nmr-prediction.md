# 22. Small-Molecule ¹H and ¹³C NMR Chemical Shift Prediction (`FERRIC_NMRGNN_V2 + HOSE + Additivity`)

> **Validation Scope & Previously Viewed Test Split Disclosure**: Quantitative training and evaluation figures in this specification derive from strictly experimental `NMRShiftDB2` records (`44,279` exported records across `41,136` unique `InChIKey-14` structures; `8,302` spectra flagged as calculated by SDF metadata strictly excluded). All Round-2 architecture, loss, feature, HOSE fusion, and uncertainty-calibration choices were selected using 3-fold molecule-grouped cross-validation on `R2_DEV` (`33,266` `InChIKey-14` / `35,875` records, strictly disjoint from all `7,870` Round-1 test `InChIKey-14`s) and frozen in `FREEZE_MANIFEST.json` (`4b2cc6a` / `98bff736...`) prior to Step C evaluation. The full `InChIKey-14` (`4,427` records) and Murcko `scaffold_key` (`4,393` records) test splits are **previously viewed** Round-1 splits; genuine zero-leakage generalization is measured separately on `ZERO_LEAKAGE_SHARED_TEST` (`1,528` `InChIKey-14` / `1,538` records unseen by both FERRIC and `NMRNet`) and `NEW_2024_EXTERNAL_NMRNET_TEST` (`297` `InChIKey-14` / `299` records).

---

## 1. Clean-Room Provenance & Literature Citations

Original clean-room specification for FERRIC small-molecule 1D ${}^{1}\text{H}$ and ${}^{13}\text{C}$ NMR chemical shift prediction (`crates/nmr-core/src/octet_analyt/nmr_gnn.rs`, `crates/nmr-core/src/octet_analyt/nmr_predict.rs`, `crates/nmr-core/src/octet_assign.rs`, `crates/nmr-core/examples/export_nmrshiftdb_features.rs`, `scripts/build_nmr_shift_models.py`). Zero source code, binaries, or pre-trained weight files from any proprietary, academic-restricted, or copyleft (`GPL`/`AGPL`) prediction suite were inspected or incorporated. All algorithms derive directly from peer-reviewed publications, permissive `Apache-2.0` (`Octet-Draw`) components, and `NMRShiftDB2` Open Content Data:

1. **Deep Graph Neural Network NMR Shift & Uncertainty Prediction**:
   - Jonas, E. & Kuhn, S. (*J. Cheminform.* **2019**, 11, 50) - rapid molecular-graph prediction of ${}^{1}\text{H}$/${}^{13}\text{C}$ NMR shifts with calibrated predictive uncertainty.
   - Han, J., Kang, H., Kang, S., Kwon, Y., Lee, D. & Choi, Y.-S. (*Phys. Chem. Chem. Phys.* **2022**, 24(43), 26870-26878, `doi:10.1039/d2cp04542g`) - scalable edge-aware graph neural network for NMR chemical shift prediction.
2. **Graph Message Passing (`GINE`) & Jumping Knowledge**:
   - Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V. & Leskovec, J. (*ICLR* **2020**) - Strategies for Pre-training Graph Neural Networks (`GINE` edge-conditioned message passing).
   - Xu, K., Hu, W., Leskovec, J. & Jegelka, S. (*ICLR* **2019**) - How Powerful are Graph Neural Networks? (`GIN` / Jumping-Knowledge multi-depth layer aggregation).
3. **Heteroscedastic Deep Ensembles, Normalization & Activations**:
   - Nix, D. A. & Weigend, A. S. (*IEEE ICNN* **1994**); Lakshminarayanan, B., Pritzel, A. & Blundell, C. (*NeurIPS* **2017**) - dual-head $(\mu, \sigma)$ Deep Ensembles decomposing aleatoric variance and epistemic disagreement.
   - Ba, J. L., Kiros, J. R. & Hinton, G. E. (*arXiv:1607.06450* **2016**) - Layer Normalization.
   - Ramachandran, P., Zoph, B. & Le, Q. V. (*arXiv:1710.05941* **2017**) - SiLU / Swish nonlinearity.
4. **Topological HOSE Substructure Codes & Additivity Fallbacks**:
   - Bremser, W. (*Anal. Chim. Acta* **1978**, 103(4), 355-365) - Hierarchically Ordered Spherical Environment (`HOSE`) 6-sphere topological codes.
   - Morgan, H. L. (*J. Chem. Doc.* **1965**, 5, 107-113) - extended-connectivity topological symmetry classes.
   - Grant, D. M. & Paul, E. G. (*J. Am. Chem. Soc.* **1964**, 86, 2984-2990); Lindeman, L. P. & Adams, J. Q. (*Anal. Chem.* **1971**, 43, 1245-1252); Pascual, C., Meier, J. & Simon, W. (*Helv. Chim. Acta* **1966**, 49, 164-168); Pretsch, E., Bühlmann, P. & Badertscher, M. (*Structure Determination of Organic Compounds*, 4th ed., Springer **2009**) - empirical substituent additivity rules for out-of-domain and organometallic fallback (`ShiftSource::Additivity`), with Round-2 ${}^{13}\text{C}$ class refinements informed by `R2_DEV` diagnostics.
5. **Open Experimental Spectral Dataset, Scaffold Splitting & External Benchmark**:
   - Steinbeck, C., Krause, S. & Kuhn, S. (*J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733-1739); Kuhn, S. & Schlörer, N. E. (*Magn. Reson. Chem.* **2015**, 53(8), 582-589) - `NMRShiftDB2` Open Content Data experimental spectra (`nmrshiftdb2withsignals.sd`).
   - Bemis, G. W. & Murcko, M. A. (*J. Med. Chem.* **1996**, 39, 2887-2893) - 2D ring-and-linker molecular framework keys (`scaffold_key`) for scaffold-disjoint generalization testing.
   - Xu, F., Guo, W., Wang, F., Yao, L., Wang, H., Tang, F., Gao, Z., Zhang, L., E, W., Tian, Z.-Q. & Cheng, J. (*Nat. Comput. Sci.* **2025**, 5(4), 292-300, `doi:10.1038/s43588-025-00783-z`, `arXiv:2408.15681`) - `NMRNet` (MIT code / CC-BY-4.0 Zenodo `13317524` & `19142375`), evaluated **strictly externally** as a head-to-head comparison baseline. Neither `NMRNet` source code nor `NMRNet` weights are embedded, adapted, or linked in FERRIC.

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

`try_extract_nmr_graph_features_v2` builds on the base `44`-dim node / `14`-dim edge representation (`try_extract_nmr_graph_features`, DoS bounds `MAX_ATOMS = 512`, `MAX_BONDS = 2048` at inference; `2 <= n_heavy <= 64` during export) with two Round-1 correctness fixes and rich V2 chemical descriptors:

1. **Stereo & Atom-Order Invariance Fixes (`P1-5` & `P1-6`)**:
   - **CIP `(E)/(Z)` Double-Bond Geometry (`P1-5`)**: `crates/nmr-core/src/lib.rs` and `nmr_gnn.rs` derive `edge_attr[11..14]` directly from `cip.bonds` whenever double-bond stereochemistry is specified, eliminating SMILES-spelling differences across trisubstituted alkenes (e.g., methyl angelate spellings).
   - **Order-Independent Ring Features (`P1-6`)**: `heavy_sssr_rings` collects **all** shortest cycles per bond rather than keeping a single arbitrary cycle when ring paths tie. Across the `44,279`-record dataset, fixing this tie changed ring features on `406` bridged/cage records (`1,417` atoms) and guarantees exact atom-permutation invariance across random atom orderings.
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
   - Validation-only Student-$t(\nu = 5)$ NLL sigma calibration on `InChIKey-14` yields `c13_sigma_scale = 0.97`, `h1_ch_sigma_scale = 1.12`, `sigma_scale_h1_xh = 1.70` (separate `K = 4, 75`-epoch `Scaffold` bundle: `1.26`, `1.53`, `1.86`).

### 2.3 Shipped Binary Assets & Size Budget

| Artifact | Path | Exact Size | SHA-256 Digest |
| :--- | :--- | ---: | :--- |
| **`FERRIC_NMRGNN_V2` bundle** | `crates/nmr-core/data/nmr_gnn_v2.bin` | `2,663,514` B (`2.540 MiB`) | `f4d19fb97ce13a38ad68648704f556ab4948556311aa32c30572ef00be6c2a69` |
| **Pruned `ONMR v2` HOSE table** | `crates/nmr-core/data/nmr_hose_v2.onmr` | `1,952,004` B (`1.862 MiB`) | `a653d89fff197d2b59209837f912a5161dfdc4b14dce30be78a5e23c31fe8d11` |
| **Combined Embedded Total** | `nmr_gnn_v2.bin + nmr_hose_v2.onmr` | **`4,615,518` B** (`4.40 MiB` / `4.62 MB`, `< 5 MB`) | `PASS` |

- `nmr_hose_v2.onmr` retains train-only `spheres 4..=6, count >= 2`: `126,728` general ${}^{13}\text{C}$, `41,632` general ${}^{1}\text{H}$, `19,813` solvent-specific ${}^{13}\text{C}$, and `7,025` solvent-specific ${}^{1}\text{H}$ entries.
- Fail-closed guards (`P2-5`, `P2-8`): `NmrGnnBundle::from_bytes` verifies magic `b"FNMRGN01"`, `version == 1 || 2`, `FLAG_WEIGHTS_TRAINED`, exact `SHA-256(payload)`, and finite bounded scales/biases; `OnmrTables::from_bytes` rejects unsorted tables and trailing bytes and propagates loader errors instead of discarding them silently.
- CPU runtime footprint & speed (`ZERO_LEAKAGE_SHARED_TEST`, `1,538` molecules): **`4.79 ms/mol`** (`7.36 s` wall time, `28.55 MB` max RSS).

---

## 3. OOF-Tuned Empirical-Bayes HOSE + GNN Fusion & Additivity Rules

All Round-2 fusion constants were selected strictly via **3-fold `R2_DEV` out-of-fold (`OOF`) nested CV** (building fold-local HOSE tables inside each fold, strictly disjoint from all `7,870` Round-1 test `InChIKey-14`s) and frozen in `FREEZE_MANIFEST.json` (`4b2cc6a` / `98bff736...`):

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
   *(OOF nested CV also evaluated post-fusion conformal/Student-$t$ scale multipliers `[1.31, 1.30, 2.20]`; shipped `nmr_predict.rs` retains unscaled `sigma_ens` from the val-calibrated GNN sigmas `[0.97, 1.12, 1.70]` and `Empirical-Bayes` HOSE variance, with `1sigma/2sigma/3sigma` coverage and conformal multipliers reported explicitly in Section 5.4.)*
5. **Symmetry Equivalence & Labile Protons**: Symmetry-equivalent atoms average $\mu$ and $\sigma$ directly without $1/\sqrt{k}$ narrowing; exchanging solvents (`D2O`, `CD3OD`, `MeOD`, `Methanol-d4`, `Deuterium oxide`) omit labile `OH`/`NH`/`SH` signals; isolated halide acids (`HF`, `HCl`, `HBr`, `HI`) do not emit spurious `1H` signals (`P2-11`).
6. **Empirical Additivity Calibration (`E7`)**: Commit `3dfbf37` expanded ${}^{13}\text{C}$ additivity rules across `sp3` (`quat_C4`, poly-heteroatom `O/N/S/F`, `alpha_S/Si/F`, `CH_ring`), conjugated/heterosubstituted alkenes, imines/oximes/hydrazones, carbonyls (enones, amides, lactams, thioesters, thiocarbonyls), alkynes, and 5/6-membered heteroaromatics using Grant-Paul (1964), Lindeman-Adams (1971), Pretsch (2009), and `R2_DEV` error-class diagnostics, reducing `R2_DEV` full `13C` MAE from `4.9063 ppm` (`v0.18.0`: `6.8036 ppm`) to **`3.7697 ppm`** (`n = 282,489`; `diag3000`: `3.7692 ppm`).

---

## 4. Dataset Audit, Split Isolation & `E1` Label-Noise Study

Source file `NMRShiftDB2` (`nmrshiftdb2withsignals.sd`), exported by `crates/nmr-core/examples/export_nmrshiftdb_features.rs` with `target_agg = median` (`E1` raw spectra dumped with `dump_raw_spectra`):

| Audit Metric | Count | Rule / Notes |
| :--- | ---: | :--- |
| Total SDF records scanned | `58,187` | `parse_errors = 0` (`lossy_utf8_lines = 0`) |
| Skipped: superatoms / radicals | `0` / `0` | Rejected prior to graph featurization |
| Skipped: unsupported elements | `1,051` | Heavy atoms outside `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` |
| Skipped: disconnected (salts / mixtures) | `1,164` | Multi-component SDF records excluded |
| Skipped: heavy-atom size out of range | `335` | Requires `2 <= n_heavy <= 64` |
| Total spectra encountered | `60,537` | Multi-spectrum SDF records unpacked individually |
| **Rejected: flagged as calculated** | **`8,302`** | Any spectrum with `Program`, `NMRProgram`, `NMRMethod`, `NMRBasisSet`, `GeomMethod`, or `GeomBasisSet` tags strictly excluded (`0` flagged as calculated exported) |
| Rejected: invalid solvent / no assigned shifts | `0` / `7` | `"Unreported"` / `"Unknown"` / omitted solvent mapped to `Other` (`6`) |
| **Exported experimental records** | **`44,279`** | `351,505` ${}^{13}\text{C}$ shifts; `121,656` ${}^{1}\text{H}$ shifts; `743,992` nodes; `1,569,620` directed edges |
| Unique `InChIKey-14` structures | `41,136` | Re-export with `P1-6` ring fix changed `406` records / `1,417` atoms |

### Split Partitions & Leakage Isolation

| Dataset / Split | Grouping Key | Train | Val | Test | Grouping-Key Overlap `(tr∩te, tr∩va, va∩te)` | `InChIKey-14` Overlap `(tr∩te, tr∩va, va∩te)` | Status |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| **`InChIKey-14` Split** *(shipped V2)* | `inchikey14` | `35,424` | `4,428` | `4,427` | `(0, 0, 0)` | `(0, 0, 0)` | Previously viewed (Round 1) |
| **Murcko `Scaffold` Split** *(separate V2)* | `scaffold_key` | `35,449` | `4,437` | `4,393` | `(0, 0, 0)` (`mol_id`: `(0,0,0)`) | `(3, 6, 0)` | Previously viewed (Round 1) |
| **`R2_DEV` 3-Fold CV Pool** | `inchikey14` | `~23,917`/fold | `~11,958`/fold | `0` | `(0, 0, 0)` vs all `7,870` R1 test `ik14` | `(0, 0, 0)` vs R1 test | Strictly isolated dev set (`33,266` `ik14`, `35,875` recs) |
| **`ZERO_LEAKAGE_SHARED_TEST`** | `inchikey14` | `--` | `--` | `1,538` | `0` overlap with FERRIC train/val & NMRNet train | `0` (`1,528` `ik14`) | Unseen by both tools |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** | `inchikey14` | `--` | `--` | `299` | `0` overlap with FERRIC & NMRNet train | `0` (`297` `ik14`, `99` `ik14` / `101` mols w/ shifts) | External 2024 unseen cohort |

### `E1` Inter-Spectrum Label Noise on `R2_DEV` (`n = 42,628` Raw Spectra)

Measured strictly on `R2_DEV` individual spectra prior to aggregation (`exp_gnn/e1_label_noise.json`), separating identical duplicate entries from non-identical independent replicates (`> 1` distinct reported shift for the same atom and solvent):

- **${}^{13}\text{C}$ non-identical replicates (`6,207` atoms / `14,329` readings)**: range median `0.40 ppm`, P90 `2.87 ppm`, P95 `4.30 ppm`, mean `1.15 ppm`, with `232` atoms (`3.74%`) differing by `> 5.0 ppm`. In known reported solvents (`1,511` non-identical atoms): range median `0.80 ppm`, P95 `6.25 ppm`.
- **${}^{1}\text{H}$ C-H non-identical replicates (`4,753` atoms / `13,578` readings)**: range median `0.25 ppm`, P90 `0.79 ppm`, P95 `0.92 ppm`, mean `0.36 ppm`, with `202` atoms (`4.25%`) differing by `> 1.0 ppm`.
- **${}^{1}\text{H}$ X-H non-identical replicates (`103` atoms / `238` readings)**: range median `0.42 ppm`, P95 `1.29 ppm`, mean `0.57 ppm`, `8.74%` `> 1.0 ppm`.

---

## 5. Pre-Registered Gates, Full 5-Way Ablations & External `NMRNet` Benchmarks

All Round-2 metrics below are reported verbatim from `stepc_master_report.json` (`1,000`-resample molecule-clustered 95% CIs grouped by `inchikey14`, `seed = 20260419`).

### 5.1 Pre-Registered Gate Scorecard (Full `InChIKey-14` Test Split, Previously Viewed)

| Gate ID & Task | Original Pre-Registered Limit | Full `InChIKey-14` Result (`y_median` / `y_mean`) | 95% Molecule CI (`MAE`) | Verdict | Secondary Post-Hoc Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`T24.3` ${}^{13}\text{C}$ Shipped Ensemble** | `MAE <= 1.45 / RMSE <= 2.80 ppm` | `1.0783 / 2.1418` (`1.0782 / 2.1417` mean) | `[1.0438, 1.1123]` | **PASS** | `--` |
| **`T24.3` All-${}^{1}\text{H}$ Shipped Ensemble** | `MAE <= 0.18 / RMSE <= 0.30 ppm` *(all 1H, no C-H filter)* | `0.1842 / 0.4178` (`0.1844 / 0.4181` mean; `0.4180` unrounded Py) | `[0.1753, 0.1932]` | **MISS** | `1H C-H` (`n = 10,861`): `0.1464 / 0.2687 ppm`; `1H X-H` (`n = 607`): `0.8597 / 1.4164 ppm` |
| **`T24.1` Additivity Fallback ${}^{13}\text{C}$** | `MAE <= 3.80 ppm` | `3.8064 / 6.2236` (`3.8063 / 6.2235` mean) | `[3.7321, 3.8872]` | **MISS** (`+0.0064`) | `R2_DEV` full (`n = 282,489`): `3.7697 ppm`; down from `6.8036 ppm` (`v0.18.0`) & `4.997` (R1) |

Both `T24.1` and `T24.3` remain **reopened `[ ]`** in `TODO.md` and `docs/roadmap/MASTER_ROADMAP.md` pending maintainer review of the missed limits.

### 5.2 Rust-vs-Python Parity & `float32`-vs-`int8` Quantization Delta

| Split (`ALL` test records) | Records | ${}^{13}\text{C}$ / ${}^{1}\text{H}$ Atoms | Unrounded Rust-vs-Py Max $\|\Delta\mu\|$ | Quantization (`float32 -> int8` `13C` MAE / `All-1H` MAE) |
| :--- | ---: | :---: | :---: | :---: |
| **`InChIKey-14` (`nmr_gnn_v2.bin`)** | `4,427` | `35,402` / `11,468` | **`9.155e-5 ppm`** (`13C`) / `1.419e-5 ppm` (`1H`) | `1.0793 -> 1.0791 ppm` (`13C`) / `0.1852 -> 0.1851 ppm` (`All-1H`) |
| **`Scaffold` (`K = 4, 75` ep, separate)** | `4,393` | `37,259` / `13,656` | **`8.011e-5 ppm`** (`13C`) / `4.292e-6 ppm` (`1H`) | `1.3927 -> 1.3930 ppm` (`13C`) / `0.2315 -> 0.2314 ppm` (`All-1H`) |

### 5.3 Full 5-Way Ablation: `InChIKey-14` & `Scaffold` Test Splits (Previously Viewed)

> Note on `v0.18.0`: The `v0.18.0` binary was built from tag `v0.18.0` and evaluated on the identical test atoms; because `v0.18.0` embedded a legacy unsplit HOSE table containing training/test overlap, its `6.8036 ppm` (`13C`) / `0.5352 ppm` (`All-1H`) score is a non-held-out legacy baseline. `HOSE strict` scores only atoms matched by `nmr_hose_v2.onmr` (`level >= 4, count >= 2` or table match), whereas `HOSE full-with-fallback` scores `100%` of atoms using additivity fallback on HOSE misses.

#### A. Full `InChIKey-14` Test Split (`4,427` records, `4,278` unique `mol_id`s, `4,131` unique `InChIKey-14`, `y_median` targets)

| Nucleus / Subset | Predictor | Coverage | MAE [95% CI] | RMSE [95% CI] | MedAE | P95 AE | Max AE | `1σ` / `2σ` Cov |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **${}^{13}\text{C}$** (`n = 35,402`) | `v0.18.0` (legacy tag) | `100.0%` (`35,402`) | `6.8036` `[6.6430, 6.9622]` | `11.8411` `[11.4403, 12.2113]` | `3.600` | `23.200` | `149.350` | `22.7% / 37.1%` |
| **${}^{13}\text{C}$** | `Additivity` (E7) | `100.0%` (`35,402`) | `3.8064` `[3.7321, 3.8872]` | `6.2236` `[5.9838, 6.4684]` | `2.300` | `12.120` | `162.250` | `58.3% / 80.9%` |
| **${}^{13}\text{C}$** | `HOSE strict` (`nmr_hose_v2`) | `41.24%` (`14,599`) | `0.9494` `[0.9148, 0.9877]` | `1.7865` `[1.6767, 1.9144]` | `0.430` | `3.670` | `46.050` | `89.7% / 97.6%` |
| **${}^{13}\text{C}$** | `HOSE` full-with-fallback | `100.0%` (`35,402`) | `3.1730` `[3.0925, 3.2530]` | `5.7732` `[5.5109, 6.0279]` | `1.500` | `11.500` | `162.250` | `65.9% / 84.1%` |
| **${}^{13}\text{C}$** | `GNN only (int8)` | `100.0%` (`35,402`) | `1.0791` `[1.0451, 1.1128]` | `2.1422` `[1.9186, 2.4839]` | `0.540` | `3.860` | `148.910` | `65.7% / 87.2%` |
| **${}^{13}\text{C}$** | **`GNN + HOSE` (shipped)** | **`100.0%`** (`35,402`) | **`1.0783`** `[1.0438, 1.1123]` | **`2.1418`** `[1.9180, 2.4822]` | **`0.540`** | **`3.850`** | `148.910` | `63.6% / 86.1%` |
| **All ${}^{1}\text{H}$** (`n = 11,468`) | `v0.18.0` (legacy tag) | `100.0%` (`11,468`) | `0.5352` `[0.5110, 0.5589]` | `1.0411` `[0.9802, 1.1052]` | `0.260` | `1.860` | `13.330` | `21.5% / 37.9%` |
| **All ${}^{1}\text{H}$** | `Additivity` (E7) | `100.0%` (`11,468`) | `0.4892` `[0.4656, 0.5123]` | `1.0077` `[0.9452, 1.0734]` | `0.220` | `1.680` | `13.330` | `57.8% / 77.7%` |
| **All ${}^{1}\text{H}$** | `HOSE strict` (`nmr_hose_v2`) | `45.40%` (`5,207`) | `0.1375` `[0.1274, 0.1483]` | `0.3167` `[0.2816, 0.3530]` | `0.060` | `0.480` | `5.050` | `84.5% / 95.6%` |
| **All ${}^{1}\text{H}$** | `HOSE` full-with-fallback | `100.0%` (`11,468`) | `0.3766` `[0.3580, 0.3953]` | `0.8304` `[0.7730, 0.8893]` | `0.140` | `1.390` | `13.330` | `64.8% / 82.6%` |
| **All ${}^{1}\text{H}$** | `GNN only (int8)` | `100.0%` (`11,468`) | `0.1852` `[0.1762, 0.1939]` | `0.4184` `[0.3871, 0.4488]` | `0.075` | `0.690` | `7.090` | `63.5% / 85.7%` |
| **All ${}^{1}\text{H}$** | **`GNN + HOSE` (shipped)** | **`100.0%`** (`11,468`) | **`0.1842`** `[0.1753, 0.1932]` | **`0.4178`** `[0.3867, 0.4481]` | **`0.070`** | **`0.690`** | `7.090` | `62.8% / 85.2%` |
| **${}^{1}\text{H}$ C-H** (`n = 10,861`) | `v0.18.0` / `Additivity` | `100.0%` | `0.4122` / `0.3636` | `0.6295` / `0.5693` | `0.240` / `0.200` | `1.370` / `1.250` | `5.140` / `5.811` | `22.1%` / `60.1%` (`1σ`) |
| **${}^{1}\text{H}$ C-H** | `HOSE strict` / `HOSE full` | `45.86%` / `100%` | `0.1103` / `0.2870` | `0.2059` / `0.4907` | `0.053` / `0.130` | `0.400` / `1.130` | `2.400` / `5.811` | `85.3%` / `66.5%` (`1σ`) |
| **${}^{1}\text{H}$ C-H** | `GNN only` / **`GNN + HOSE`** | `100.0%` | `0.1474` / **`0.1464`** | `0.2696` / **`0.2687`** | `0.070` / **`0.070`** | `0.550` / **`0.540`** | `4.281` | `62.4% / 85.1%` (`ens`) |
| **${}^{1}\text{H}$ X-H** (`n = 607`) | `Additivity` / `HOSE strict` | `100%` / `37.23%` | `2.7367` / `0.7359` | `3.6588` / `1.1733` | `2.190` / `0.375` | `7.476` / `2.678` | `13.33` / `5.05` | `16.0%` / `67.3%` (`1σ`) |
| **${}^{1}\text{H}$ X-H** | `GNN only` / **`GNN + HOSE`** | `100.0%` | `0.8605` / **`0.8597`** | `1.4165` / **`1.4164`** | `0.430` / **`0.430`** | `3.324` | `7.090` | `69.0% / 86.7%` (`ens`) |

*(Replacing the pruned table with `train_full.onmr` gives `1.0781 ppm` `13C` and `0.1841 ppm` `All-1H` MAE on `InChIKey-14`.)*

#### B. Full Murcko `Scaffold` Test Split (`4,393` records, `4,319` unique `mol_id`s, `4,134` unique `InChIKey-14`, Separate `K = 4, 75`-Epoch V2 Bundle, `y_median` targets)

| Nucleus / Subset | Predictor | Coverage | MAE [95% CI] | RMSE [95% CI] | MedAE | P95 AE | Max AE | `1σ` / `2σ` Cov |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **${}^{13}\text{C}$** (`n = 37,259`) | `v0.18.0` (legacy tag) | `100.0%` (`37,259`) | `7.1180` `[6.9714, 7.2572]` | `11.5883` `[11.2837, 11.9127]` | `4.000` | `24.100` | `215.800` | `21.7% / 34.9%` |
| **${}^{13}\text{C}$** | `Additivity` (E7) | `100.0%` (`37,259`) | `4.0182` `[3.9419, 4.0958]` | `6.4641` `[6.2049, 6.7416]` | `2.400` | `12.991` | `222.100` | `56.9% / 79.2%` |
| **${}^{13}\text{C}$** | `HOSE strict` (train-only) | `32.09%` (`11,958`) | `0.9809` `[0.9424, 1.0220]` | `1.6885` `[1.6059, 1.7883]` | `0.500` | `3.692` | `25.150` | `88.8% / 97.9%` |
| **${}^{13}\text{C}$** | `HOSE` full-with-fallback | `100.0%` (`37,259`) | `3.6399` `[3.5619, 3.7192]` | `6.2440` `[5.9832, 6.5357]` | `1.900` | `12.800` | `222.100` | `61.4% / 81.4%` |
| **${}^{13}\text{C}$** | `GNN only (int8)` | `100.0%` (`37,259`) | `1.3930` `[1.3556, 1.4302]` | `2.4485` `[2.3469, 2.5587]` | `0.750` | `4.860` | `69.330` | `64.9% / 87.9%` |
| **${}^{13}\text{C}$** | **`GNN + HOSE` (scaffold)** | **`100.0%`** (`37,259`) | **`1.3935`** `[1.3558, 1.4304]` | **`2.4484`** `[2.3472, 2.5594]` | **`0.760`** | **`4.850`** | `69.330` | `63.1% / 86.8%` |
| **All ${}^{1}\text{H}$** (`n = 13,656`) | `v0.18.0` (legacy tag) | `99.99%` (`13,654`) | `0.5574` `[0.5358, 0.5782]` | `1.0554` `[1.0001, 1.1081]` | `0.300` | `1.770` | `12.250` | `19.7% / 34.2%` |
| **All ${}^{1}\text{H}$** | `Additivity` (E7) | `99.99%` (`13,654`) | `0.5043` `[0.4839, 0.5251]` | `1.0155` `[0.9554, 1.0704]` | `0.250` | `1.600` | `12.250` | `54.1% / 76.7%` |
| **All ${}^{1}\text{H}$** | `HOSE strict` (train-only) | `35.44%` (`4,840`) | `0.1507` `[0.1403, 0.1617]` | `0.3723` `[0.3061, 0.4415]` | `0.070` | `0.480` | `8.780` | `81.6% / 94.2%` |
| **All ${}^{1}\text{H}$** | `HOSE` full-with-fallback | `99.99%` (`13,654`) | `0.4355` `[0.4181, 0.4538]` | `0.8978` `[0.8441, 0.9495]` | `0.200` | `1.480` | `11.140` | `57.9% / 78.6%` |
| **All ${}^{1}\text{H}$** | `GNN only (int8)` | `99.99%` (`13,654`) | `0.2314` `[0.2206, 0.2420]` | `0.5107` `[0.4617, 0.5678]` | `0.110` | `0.780` | `12.450` | `64.9% / 86.2%` |
| **All ${}^{1}\text{H}$** | **`GNN + HOSE` (scaffold)** | **`99.99%`** (`13,654`) | **`0.2306`** `[0.2197, 0.2413]` | **`0.5106`** `[0.4614, 0.5677]` | **`0.110`** | **`0.780`** | `12.450` | `63.0% / 85.5%` |
| **${}^{1}\text{H}$ C-H** (`n = 13,094`) | `GNN only` / **`GNN + HOSE`** | `100.0%` | `0.1939` / **`0.1930`** | `0.3573` / **`0.3570`** | `0.100` | `0.660` / `0.650` | `7.540` | `62.6% / 85.3%` (`ens`) |
| **${}^{1}\text{H}$ X-H** (`n = 562`) | `GNN only` / **`GNN + HOSE`** | `99.64%` (`560`) | `1.1092` / **`1.1079`** | `1.8366` / **`1.8374`** | `0.605` | `3.933` / `3.981` | `12.450` | `72.5% / 89.5%` (`ens`) |

*(Note: 2 exchanging `X-H` protons in `D2O`/`CD3OD` are intentionally omitted by `predict_nmr_with_options`, giving `13,654 / 13,656` total `1H` coverage on `Scaffold`.)*

### 5.4 Honest Uncertainty Calibration (`P2-1`), Known-Solvent Strata (`P2-3`) & Outliers (`P2-4`)

1. **Empirical `1σ / 2σ / 3σ` Coverage (`P2-1`)**: Reported `sd_ppm` (`±σ`) is a heteroscedastic Student-$t(\nu = 5)$ scale parameter, **not** a Gaussian `68% / 95%` confidence interval. Because NMR errors are heavy-tailed and GNN/HOSE residuals are correlated, empirical `2σ` coverage sits around `85%–87%` rather than `95%`:
   - **`InChIKey-14` (`GNN+HOSE_pruned`)**: `13C` `1σ = 63.65%`, `2σ = 86.08%`, `3σ = 93.61%` (conformal `q68 = 1.13x`, `q95 = 3.50x`); `All-1H` `62.78% / 85.21% / 92.52%` (`q68 = 1.16x`, `q95 = 3.90x`); `1H C-H` `62.43% / 85.12% / 92.53%`; `1H X-H` `69.03% / 86.82% / 92.26%` (`q68 = 0.99x`, `q95 = 3.75x`).
   - **`Scaffold` (`GNN+HOSE_pruned`)**: `13C` `63.09% / 86.85% / 94.48%` (`q68 = 1.14x`, `q95 = 3.28x`); `All-1H` `63.15% / 85.41% / 93.23%` (`q68 = 1.14x`, `q95 = 3.60x`); `1H C-H` `62.73% / 85.24% / 93.16%`; `1H X-H` `72.95% / 89.50% / 94.84%`.
2. **Solvent Coverage & Class Strata (`P2-3`, `InChIKey-14` `GNN+HOSE_pruned`)**:
   `83.7%` of ${}^{13}\text{C}$ targets (`29,638 / 35,402`) and `86.9%` of ${}^{1}\text{H}$ targets (`9,962 / 11,468`) belong to `Other` (which includes unreported solvents in `NMRShiftDB2`). Known-solvent strata are reported separately below; because `KNOWN_SOLVENTS_ALL (<6)` and `Other` contain different sets of molecules, the numerical gap between them does not measure a causal solvent effect:

| Stratum (`InChIKey-14`, `GNN+HOSE_pruned`) | ${}^{13}\text{C}$ `n` | ${}^{13}\text{C}$ MAE | ${}^{13}\text{C}$ RMSE | ${}^{1}\text{H}$ `n` | `All-1H` MAE | `All-1H` RMSE | `1H C-H` MAE / RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`KNOWN_SOLVENTS_ALL (<6)`** | `5,764` | `1.2881` | `2.4289` | `1,506` | `0.1477` | `0.3557` | `0.1253 / 0.2584` |
| `CDCl3` | `4,002` | `1.2306` | `2.3715` | `1,009` | `0.1298` | `0.2856` | `0.1154 / 0.2178` |
| `DMSO-d6` | `605` | `1.3331` | `2.4260` | `119` | `0.2231` | `0.5817` | `0.1453 / 0.2609` |
| `CD3OD` | `605` | `1.5727` | `2.8865` | `118` | `0.1344` | `0.2060` | `0.1344 / 0.2060` |
| `D2O` | `141` | `1.6440` | `2.6190` | `171` | `0.1630` | `0.4451` | `0.1630 / 0.4451` |
| `Acetone-d6` | `322` | `1.2134` | `2.1510` | `81` | `0.2371` | `0.5850` | `0.1163 / 0.2188` |
| `C6D6` | `89` | `1.3419` | `2.2199` | `8` | `0.2379` | `0.4149` | `0.2379 / 0.4149` |
| `Other` (unreported / non-canonical) | `29,638` | `1.0375` | `2.0814` | `9,962` | `0.1897` | `0.4264` | `0.1497 / 0.2702` |
| Class: `aromatic` / `sp3_aliphatic_C` | `15,508` / `9,838` | `0.9133` / `1.0967` | `1.6854` / `2.0331` | `3,119` / `4,214` | `0.1334` / `0.1339` | `0.2941` / `0.2407` | `0.1150` / `0.1339` MAE |
| Class: `sp3_alpha_ONF` / `carbonyl` | `4,850` / `2,112` | `1.1562` / `1.1393` | `2.9380` / `1.9046` | `2,766` / `51` | `0.1851` / `0.2336` | `0.3366` / `0.5054` | `0.1779` / `0.2336` MAE |
| Class: `sp2_alkene_other` / `sp` | `2,564` / `530` | `1.7661` / `1.2792` | `3.0911` / `2.6282` | `805` / `14` | `0.2183` / `0.2139` | `0.4051` / `0.3128` | `0.2184` / `0.2139` MAE |
| Class: `heteroatom_attached` | `--` | `--` | `--` | `499` | `0.8606` | `1.4351` | `--` |

3. **Extreme Residuals (`P2-4`)**: Rare extreme test residuals (`max_ae = 148.91 ppm` ${}^{13}\text{C}$, `7.09 ppm` ${}^{1}\text{H}$ on `InChIKey-14`; `69.33 ppm` / `12.45 ppm` on `Scaffold`) are retained without filtering or model-based label removal; individual extreme test targets have not been audited against primary literature and are not attributed to database errors without independent verification.

### 5.5 Clean-Room Head-to-Head Comparison vs `NMRNet` (Xu et al., *Nat. Comput. Sci.* 2025)

To measure true unseen generalization without test-set leakage, FERRIC (`FERRIC_NMRGNN_V2` + `nmr_hose_v2.onmr`) was benchmarked externally against `NMRNet` (fold 0 single-element 3D Uni-Mol checkpoints; `arXiv:2408.15681`, MIT code / CC-BY-4.0 Zenodo `13317524` & `19142375`).

- **Training-Set Overlap Disclosure**: `79.4%` (`6,249 of 7,870`) of FERRIC's Round-1 test `InChIKey-14` molecules appear in `NMRNet`'s public `nmrshiftdb2-2024` training split, so `NMRNet`'s published aggregate scores cannot be compared directly on FERRIC's full Round-1 test sets.
- **Unseen Shared Cohorts**: Pairing atoms strictly by `(mol_id, atom_idx, nucleus)` on molecules absent from **both** tools' training splits yields two clean cohorts:

| Cohort (Unseen by Both Tools) | Molecules (`ik14` / `mols`) | Atoms (`13C` / `1H`) | Nucleus / Subset | FERRIC `GNN+HOSE` MAE [95% CI] | `NMRNet` (fold 0) MAE [95% CI] | Paired $\Delta\text{MAE}$ (`FERRIC - NMRNet`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`InChIKey-14` subset) | `815` / `819` | `7,118` / `2,409` | **${}^{13}\text{C}$** / **All-${}^{1}\text{H}$** / `C-H` | **`1.1349`** / **`0.1778`** / **`0.1465`** | `1.2231` / `0.1930` / `0.1640` | **`-0.0882`** / **`-0.0152`** / **`-0.0175`** |
| **`ZERO_LEAKAGE_SHARED_TEST`** (`Scaffold` subset) | `790` / `798` | `6,923` / `2,583` | **${}^{13}\text{C}$** / **All-${}^{1}\text{H}$** / `C-H` | `1.4550` / `0.2351` / `0.2024` | **`1.3102`** / **`0.2153`** / **`0.1876`** | `+0.1448` / `+0.0198` / `+0.0148` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (**Combined**) | `1,528` / `1,538` | `13,353` / `4,785` | **${}^{13}\text{C}$** | `1.2833` `[1.2277, 1.3473]` | `1.2670` `[1.2107, 1.3295]` | `+0.0162` `[-0.0174, +0.0484]` |
| **`ZERO_LEAKAGE_SHARED_TEST`** (**Combined**) | `1,528` / `1,538` | `13,353` / `4,785` | **All-${}^{1}\text{H}$** / `1H C-H` | `0.2051` / **`0.1747`** | `0.2036` / `0.1754` | `+0.0015` / **`-0.0007`** |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic` subset) | `40` / `41` | `969` / `811` | **${}^{13}\text{C}$** / **All-${}^{1}\text{H}$** / `C-H` | `1.4216` / `0.2827` / `0.2416` | **`1.2923`** / **`0.1669`** / **`0.1544`** | `+0.1293` / `+0.1158` / `+0.0872` |
| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. 60 organometallics`) | `99` / `101` | `1,160` / `986` | **${}^{13}\text{C}$** / **All-${}^{1}\text{H}$** / `C-H` | `2.3523` / `0.3158` / `0.2829` | **`1.6127`** / **`0.1837`** / **`0.1732`** | `+0.7396` / `+0.1321` / `+0.1097` |

- **Resource & Latency Footprint**: On `ZERO_LEAKAGE_SHARED_TEST` (`1,538` molecules), FERRIC runs in pure Rust CPU at **`4.79 ms/mol`** (`28.55 MB` peak RSS) from **`4.62 MB`** (`4.40 MiB`) of embedded assets with zero external runtime dependencies, versus `NMRNet`'s **`17.00 ms/mol`** (RDKit 3D conformer generation `12.14 ms/mol` + MPS `4.18`/`4.47 ms/mol` forward; `1,287 MB` peak RSS) from `181.6 MiB` weights-only / `544.7 MiB` checkpoint per nucleus (`~1.09 GB` for `13C` + `1H`). Note that on `NEW_2024_EXTERNAL_NMRNET_TEST` (`297` `ik14` / `299` records total, `99` `ik14` / `101` molecules with shifts: `41` organic + `60` organometallics), `NMRNet`'s 3D pre-training outperforms FERRIC's 2D GNN and additivity fallback, particularly on metal complexes bypassed by FERRIC's organic domain guard.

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

### Reproducible Training & Feature Export Pipeline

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
2. **All-${}^{1}\text{H}$ Gate Miss & Labile `X-H` Scatter**: On `InChIKey-14`, `All-1H` (`0.1842 / 0.4178 ppm`) misses the pre-registered `0.18 / 0.30 ppm` gate because labile `X-H` protons (`OH`/`NH`/`SH`; `5.3%` of targets, `0.8597 / 1.4164 ppm`) depend strongly on concentration, pH, trace water, and temperature absent from 2D graphs, whereas non-labile `1H C-H` (`94.7%` of targets) achieves `0.1464 / 0.2687 ppm`.
3. **Additivity Fallback Miss (`+0.0064 ppm`)**: Despite `E7` cutting `13C` additivity MAE from `6.8036` (`v0.18.0`) to `3.8064 ppm` on `InChIKey-14` (`3.7697 ppm` on `R2_DEV`), it misses the `<= 3.80 ppm` gate by `+0.0064 ppm`.
4. **Heavy-Tailed Uncertainty Intervals**: Reported `sd_ppm` is a Student-$t(\nu = 5)$ scale parameter whose empirical `2σ` coverage (`~85%–87%`) is narrower than a Gaussian `95%` interval (`3.50x–3.90x` conformal multiplier required for `95%` coverage).
5. **Organometallic & Exotic Elements**: Complexes containing transition metals, lanthanides, or elements outside `{C, N, O, F, P, S, Cl, Br, I, Si, B, Se, As}` intentionally bypass `NmrGnnBundle` and fall back to HOSE lookup or empirical additivity (`2.3523 ppm` ${}^{13}\text{C}$ MAE on `NEW_2024_EXTERNAL_NMRNET_TEST` when including `60` organometallics vs `1.4216 ppm` on the `41` organic molecules).
