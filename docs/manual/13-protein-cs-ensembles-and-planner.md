# Chapter 13: Protein Chemical-Shift Prediction, Ensembles & Starting-Point Planner

FERRIC provides a clean-room, pure-Rust suite (`wasm32`-ready) for protein random-coil chemical-shift prediction (`nmr-core::potenci`), smooth `pLDDT`-blended hybrid 3D/coil shifts with strictly opt-in homology transfer (`nmr-core::struct_shifts`), Bayesian / Maximum-Entropy (`BME`) multi-conformer ensemble reweighting (`nmr-core::ensemble_bme`), a Day-1 unknown-protein starting-point experiment planner (`nmr-core::starting_point_planner`), `HomologFirewall` corpus construction (`scripts/build_p34_bmrb_corpus.py`), and lazy SHA-256-verified weight loading for `LEGOLAS` and `FID-Net` (`nmr-core::lazy_model_loader`, `legolas_shifts.rs`, `fidnet.rs`).

> [!IMPORTANT] Validation Scope & Weight Status
> - **`POTENCI` random-coil shifts** are benchmarked against experimental α-synuclein (`BMRB 6968`, pH 6.5, 285.5 K) in the verified `p34_core_physics` R2 evaluation table below.
> - **`BME` reweighting**, **Day-1 planner**, **`HomologFirewall`**, and **lazy weight loader** acceptance gates are verified via deterministic unit and synthetic forward-model tests defined in `docs/specs/28-protein-cs-ensemble-and-planner.md`.
> - **`LEGOLAS` and `FID-Net` ship as untrained architectures with zero embedded weights** (zero startup RAM or `wasm32` bundle bloat). For `LEGOLAS`, production inference in `ferric predict-shifts` fails closed unless a user-supplied, SHA-256-verified bundle with `weights_trained = true` is loaded. For `FID-Net`, `ferric process --nus-method fidnet` verifies the user-supplied, SHA-256-verified trained bundle and then **fails closed** because end-to-end `FID-Net` NUS dispatch into `ferric process` is not yet wired (use `--nus-method ist` or `--nus-method fista` for NUS reconstruction today).

---

## Clean-Room Literature Provenance

Every module in this chapter is implemented strictly from peer-reviewed literature, MIT-licensed architecture descriptions, and license-audited public corpora:

| Component | Peer-Reviewed Reference / Open Resource |
| :--- | :--- |
| **`POTENCI` random-coil shifts** | Nielsen, J. T. & Mulder, F. A. A., *J. Biomol. NMR* **2018**, 70, 141–165; Tamiola, K., Acar, B. & Mulder, F. A. A. (`ncIDP`), *J. Am. Chem. Soc.* **2010**, 132, 18000–18003; Kjaergaard, M., Brander, S. & Poulsen, F. M., *J. Biomol. NMR* **2011**, 49, 139–149; Platzer, G., Okon, M. & McIntosh, L. P., *J. Biomol. NMR* **2014**, 60, 109–129; Wishart, D. S. et al., *J. Biomol. NMR* **1995**, 5, 67–81. |
| **`BME` / MaxEnt ensemble reweighting** | Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K., *Methods Mol. Biol.* **2020**, 2112, 219–240; Hummer, G. & Köfinger, J., *J. Chem. Phys.* **2015**, 143, 243150; Kish, L., *Survey Sampling*, Wiley **1965** (`phi_eff`); Hansen, P. C., *SIAM Rev.* **1992**, 34, 561–580 (L-curve); Kirkwood, J. G. & Riseman, J., *J. Chem. Phys.* **1948**, 16, 565–573 (`<Rh>`); Vuister, G. W. & Bax, A., *J. Am. Chem. Soc.* **1993**, 115, 7772–7777 (Karplus `3J(HN, HA)`). |
| **Day-1 planner & disorder check** | Uversky, V. N., Gillespie, J. R. & Fink, A. L., *Proteins* **2000**, 41, 415–427 (charge–hydropathy boundary); Kyte, J. & Doolittle, R. F., *J. Mol. Biol.* **1982**, 157, 105–132; Bermel, W. et al., *J. Am. Chem. Soc.* **2006**, 128, 3918–3919 (`13C`-detected `CON`); Tugarinov, V. et al., *J. Am. Chem. Soc.* **2003**, 125, 10420–10428 (`ILVMAT` Methyl-TROSY). |
| **`HomologFirewall` alignment** | Smith, T. F. & Waterman, M. S., *J. Mol. Biol.* **1981**, 147, 195–197; Gotoh, O., *J. Mol. Biol.* **1982**, 162, 705–708; Henikoff, S. & Henikoff, J. G., *PNAS* **1992**, 89, 10915–10919 (`BLOSUM62`). |
| **`LEGOLAS` neural shift architecture** | Darrows, M. Y. et al., *J. Chem. Theory Comput.* **2025**, 21(8), 4266–4275 (`MIT` reference architecture). |
| **`FID-Net` time-domain reconstruction** | Karunanithy, G. & Hansen, D. F., *J. Biomol. NMR* **2021**, 75, 179–191 (`MIT` reference architecture). |
| **Open corpora** | `BMRB` (`Public Domain`, free access; citation requested), `wwPDB` (`CC0 1.0`), `AlphaFold DB` (`CC-BY-4.0`). |

---

## 1. `POTENCI` Random-Coil Chemical Shifts (`nmr-core::potenci`)

`predict_potenci_coil_shifts` computes DSS-referenced backbone chemical shifts (`HN`, `15N`, `CA`, `CB`, `C'`, `HA`) from sequence and solution conditions (`PotenciConditions`: `ph`, `temperature_k`, `ionic_strength_m`), anchored at `pH 6.5`, `298.15 K`, and `I = 0.15 M`:

1. **Nearest & Next-Nearest Neighbor Corrections (`i ± 2`)**: Applies additive sequence-neighbor terms at `i - 2`, `i - 1`, `i + 1`, and `i + 2`, including strong pre-Proline shifts on `CA`, `C'`, `15N`, and `HA`.
2. **Henderson–Hasselbalch pH Titration with Debye–Hückel Ionic Screening**: Shifts sidechain `pKa` values (`Asp`, `Glu`, `His`, `Cys`, `Tyr`, `Lys`, `Arg`) and terminal groups using the extended Debye–Hückel electrostatic correction:
   $$\Delta\mathrm{p}K_a = -0.509 \cdot \Delta(z^2) \cdot \frac{\sqrt{I}}{1 + \sqrt{I}}$$
   where $\Delta(z^2) = z_{\text{base}}^2 - z_{\text{acid}}^2$ is `+1.0` for neutral acids (ionic screening stabilizes the anion, lowering `pKa`) and `-1.0` for cationic acids (ionic screening stabilizes the cation, raising `pKa`).
3. **Linear Temperature Coefficients**: Scales each nucleus by residue-specific `dδ/dT` relative to `298.15 K` (Kjaergaard et al. 2011; `dδ(HN)/dT ≈ -6.4 to -8.2 ppb/K`).
4. **Termini Handling**:
   - **N-terminus (`res_index == 0`)**: Titration is applied with `pKa0 = 7.70` (cationic acid), and both `HN` and `15N` are omitted (`None`) because the free α-amine is unobservable in `15N-HSQC`. Proline always omits `HN`; Glycine always omits `CB`.
   - **C-terminus (`res_index == len - 1`)**: Because baseline shifts represent an internal peptide bond rather than a free carboxylate, C-terminal α-carboxyl deprotonation (`pKa0 = 3.55`, neutral acid) applies the full deprotonation-fraction shift directly (`+4.50 ppm` on `15N`, `+4.00 ppm` on `C'`, `+1.20 ppm` on `CA`, and `-0.25 ppm` on `HN` and `HA`).
5. **`ncIDP` `15N` Reference-Frame Alignment**: Baseline `15N` coil values and preceding-residue `i - 1` `15N` deltas are aligned in the `ncIDP` reference frame matching `idp_solver::ncidp_base_shifts` and `idp_solver::ncidp_prev_neighbor_delta` (where `prev1_neighbor_corr('G').n15 = -0.95 ppm` maps onto Wishart 1995 `GGXGG` peptide shifts).

### Verified Benchmark: α-Synuclein (`BMRB 6968`, pH 6.5, 285.5 K)

From the verified `p34_core_physics` R2 evaluation against experimental α-synuclein assignments (`BMRB 6968`):

| Nucleus | n | POTENCI RMSD / bias (ppm) | Prior Wishart RMSD / bias (ppm) |
| :--- | ---: | :--- | :--- |
| HN | 133 | 0.115 / -0.001 | 0.185 / -0.133 |
| 15N | 139 | 0.941 / -0.167 | 2.816 / -2.176 |
| CA | 140 | 0.293 / -0.188 | 0.298 / -0.136 |
| CB | 122 | 0.289 / -0.110 | 0.320 / -0.063 |
| C' | 139 | 0.498 / +0.030 | 0.520 / +0.047 |
| HA | 122 | 0.073 / +0.039 | 0.089 / +0.017 |

Aligning the `15N` reference frame cut `15N` RMSD from `2.816 ppm` to `0.941 ppm` (bias from `-2.176 ppm` to `-0.167 ppm`) and improved RMSD across all six backbone nuclei relative to the prior Wishart baseline.

---

## 2. `pLDDT` Smoothstep Blending & Opt-In Homology Transfer (`nmr-core::struct_shifts`)

`blend_3d_and_potenci_shifts` combines unblended 3D physics shifts with `POTENCI` coil shifts smoothly per residue using `smoothstep_plddt_weight`:

$$w_{3\mathrm{D}}(\mathrm{pLDDT}) = \begin{cases} 0 & \mathrm{pLDDT} \le 50 \\ 3t^2 - 2t^3,\quad t = \dfrac{\mathrm{pLDDT} - 50}{40} & 50 < \mathrm{pLDDT} < 90 \\ 1 & \mathrm{pLDDT} \ge 90 \end{cases}$$

- Monotonically non-decreasing over `[0, 100]` with `w(0) = 0.0`, `w(70) = 0.5`, and `w(100) = 1.0`.
- Residues are partitioned by contiguous `chain_id` runs so `i ± 2` neighbor and terminus shifts never bleed across chain boundaries. Residues without explicit `pLDDT` default to `100.0` (pure 3D physics).
- **Provenance Separation (`ShiftSourceKind`)**: Every residue prediction is explicitly tagged as `Physics3D`, `PotenciCoil`, `HybridPlddt`, `LegolasNeural`, or `HomologyTransferOptIn`.
- **Strictly Opt-In Homology Transfer (`apply_opt_in_homology_transfer`)**: `HomologyTransferConfig::enable_homology_transfer` defaults to `false`, completely ignoring donor shifts so ab initio benchmarks remain uncontaminated. Enabling transfer requires explicit `HomologyDonorMetadata` (`bmrb_accession`, `sequence_identity` in `(0.0, 1.0]`) and `transfer_weight` in `(0.0, 1.0]`, and tags modified residues as `HomologyTransferOptIn`.

---

## 3. Bayesian / Maximum-Entropy (`BME`) Ensemble Reweighting (`nmr-core::ensemble_bme`)

Given an $N$-conformer structural ensemble with prior weights $w_0$ and experimental observables $y_j \pm \sigma_j$, `run_bme_reweighting` minimizes the MaxEnt/`BME` functional:

$$\mathcal{L}(w) = \mathrm{KL}(w \parallel w_0) + \frac{1}{2\theta}\chi^2(w), \qquad \mathrm{KL}(w \parallel w_0) = \sum_{i=1}^{N} w_i \ln\!\left(\frac{w_i}{w_{0,i}}\right), \qquad \chi^2(w) = \sum_{j=1}^{M} \left(\frac{\langle \hat{y}_j \rangle_w - y_j}{\sigma_j}\right)^2$$

subject to $w_i \ge 0$ and $\sum_{i=1}^N w_i = 1$.

- **Supported Observable Modalities (`BmeObservableKind`)**:
  - `<CS>`: Ensemble-averaged chemical shifts (`ChemicalShift`).
  - `<PRE>`: Paramagnetic relaxation enhancements (`Pre`).
  - `<RDC>`: Residual dipolar couplings (`Rdc`).
  - `<3J>`: Scalar couplings (`JCoupling3`), including `ensemble_karplus_3j_hnha` (Vuister & Bax 1993 Karplus relation).
  - `<Rh>`: Hydrodynamic radius (`HydrodynamicRadius`), via Kirkwood–Riseman (1948) harmonic mean (`ensemble_hydrodynamic_radius`).
- **Regularization & Diagnostics**:
  - **L-Curve Elbow Selection (`select_bme_theta_lcurve`)**: Sweeps `theta` logarithmically and selects the trade-off corner between $\mathrm{KL}(w \parallel w_0)$ and $\chi^2(w)$ (Hansen 1992).
  - **Kish Effective Fraction (`phi_eff`)**: Reports $\phi_{\text{eff}} = N_{\text{eff}} / N = \left(N \sum_i w_i^2\right)^{-1} \in (0, 1]$ to detect ensemble collapse onto too few conformers.
  - **K-Fold Held-Out Cross-Validation (`cross_validate_bme`)**: Holds out each restraint subset strictly outside the optimization loop and reports `train_chi2_reduced`, `heldout_chi2_reduced_prior`, `heldout_chi2_reduced_reweighted`, and `mean_phi_eff`.

---

## 4. Day-1 Unknown-Protein Starting-Point Planner (`nmr-core::starting_point_planner`)

`build_starting_point_plan` turns a sequence (plus optional `.cif`/`.pdb` coordinates and `pLDDT`, pH, temperature, ionic strength, spectrometer field `MHz`, and isotopic labeling) into an actionable Day-1 assignment strategy:

1. **Regime Classification (`PlannerRegime`)**:
   - **`LargeSupramolecularMethyl`**: Selected when estimated `MW >= 35.0 kDa` or `MethylIlvmat13C` labeling is requested.
   - **`HighProlineIdp13C` (`pLDDT < 70` Gating)**: When per-residue `pLDDT` is supplied, high-Proline fraction (`>= 0.12`) or `C13DetectedIdp` labeling triggers `HighProlineIdp13C` **only when mean `pLDDT < 70`**. Well-folded proline-rich globular domains (`pLDDT >= 70`) remain `GlobularTripleRes` instead of being misclassified as IDPs.
   - **`IntrinsicallyDisorderedHn`**: Selected when `pLDDT < 65` (with low Proline) or, in sequence-only mode (`plddt: None`), when Uversky charge–hydropathy falls on the disordered side.
   - **`GlobularTripleRes`**: Default for folded proteins below `35.0 kDa`.
2. **Uversky (2000) Charge–Hydropathy Check**: In sequence-only mode, computes mean absolute net charge per residue $\langle R \rangle = |Q(\mathrm{pH})|/N$ (Henderson–Hasselbalch) and mean normalized Kyte–Doolittle hydropathy $\langle H \rangle \in [0, 1]$, comparing against the disorder boundary $\langle H \rangle_b = (\langle R \rangle + 1.151) / 2.785$. When $|\langle H \rangle - \langle H \rangle_b| < 0.03$ (`UVERSKY_BORDERLINE_MARGIN`), the planner emits a borderline diagnostic note advising users to corroborate with structural or experimental evidence.
3. **Virtual Reference Planes & `±1σ` Ellipses**: Predicts virtual `15N-HSQC`, `13C-CON`, and `13C-Methyl HMQC` peak ellipses directly from `potenci::predict_potenci_coil_shifts` (backbone) and BMRB methyl priors (`ILVMAT`), applying disorder broadening from `pLDDT` and computing pairwise Gaussian overlap `crowding_score` values.
4. **Anchor-Seed Selection & `.ferric` Export**: Selects 5–15 isolated, unambiguous anchor-seed residues (`anchor_seed_indices`), recommends a prioritized NMR experiment suite with rationales, and exports a portable, path-free `.ferric` JSON bundle via `export_plan_ferric_json`.

---

## 5. `HomologFirewall` & Corpus Builder (`scripts/build_p34_bmrb_corpus.py`)

Before any training or validation split is created, `build_p34_bmrb_corpus.py` enforces two fail-closed gates:

1. **Open-Data License Audit**: Accepts only `BMRB` (`Public Domain`), `wwPDB` (`CC0 1.0`), and `AlphaFold DB` (`CC-BY-4.0`).
2. **`HomologFirewall` Clustering**:
   - Uses standard `BLOSUM62` substitution scoring with Gotoh 3-state affine-gap Smith–Waterman local alignment (`gap_open = -11`, `gap_extend = -1`).
   - Links two chains in the union-find cluster graph when **both** `identity >= 0.25` **and** `shorter_cov >= 0.50` (MMseqs2/CD-HIT convention; terminal overhangs are excluded from aligned columns).
   - **Short-Peptide Filter**: `python3 scripts/build_p34_bmrb_corpus.py --min-length` (default `25`) filters ultra-short peptides prior to clustering so spurious short local alignments do not distort cluster boundaries.
   - **Production-Scale Escape Hatch**: The built-in pure-Python pairwise firewall is exact for small-to-medium validation corpora. For production-scale BMRB/wwPDB corpora (thousands of chains), pre-cluster with an external k-mer-prefiltered tool (`mmseqs easy-cluster` or `cd-hit`) and supply `python3 scripts/build_p34_bmrb_corpus.py --external-clusters <tsv>` (with optional `python3 scripts/build_p34_bmrb_corpus.py --external-cluster-tool` and `python3 scripts/build_p34_bmrb_corpus.py --external-cluster-version` provenance metadata):
     ```bash
     python3 scripts/build_p34_bmrb_corpus.py --help
     python3 scripts/build_p34_bmrb_corpus.py --self-test
     ```

---

## 6. Lazy SHA-256-Verified Weight Loading (`nmr-core::lazy_model_loader`)

Both `LEGOLAS` (`legolas_shifts.rs`) and `FID-Net` (`fidnet.rs`) share `LazyModelRegistry` to avoid embedding multi-megabyte neural weights in the desktop binary or `wasm32` bundle:

- **Zero Startup / WASM Bloat**: Bundles are fetched/read strictly on demand and capped at `MAX_LAZY_MODEL_BYTES` (`128 MiB`).
- **Hardened Filesystem Guards (Desktop)**:
  - Rejects path traversal, dotfiles, symlinks, FIFOs, sockets, device nodes, and directories before reading.
  - On macOS and Linux, opens the target file with `O_NONBLOCK` prior to inspecting `file.metadata()` so a regular-file-to-FIFO swap race cannot block in `open(2)`.
  - On Unix, verifies `(dev, ino)` equality between `symlink_metadata` and the opened file descriptor metadata to close symlink-swap TOCTOU races without external crates.
  - Never embeds host filesystem paths in error strings.
- **Mandatory SHA-256 Verification**: Digests are computed and checked against the registered expected SHA-256 before parsing or caching any bytes.
- **Fail-Closed `weights_trained` Gate**: Both `LEGOLAS` and `FID-Net` reject untrained/random-initialized weight bundles with explicit structured errors (`UntrainedWeights`) during production inference. Only explicit test harnesses opting into `allow_untrained_for_testing` can bypass this check for SE(3) or numerical parity verification.
- **`ferric process --nus-method fidnet` Status**: Bundle loading and SHA-256 / `weights_trained` verification are live in `ferric process`, but end-to-end `FID-Net` NUS dispatch into `ferric process` is **not yet wired** — even with a verified trained `FIDNET-V1` bundle, `ferric process` currently exits cleanly with an error telling you to use `--nus-method ist` or `--nus-method fista`.
- **Offline Converters**: Convert upstream MIT checkpoints into SHA-256-verified binary bundles using `scripts/convert_legolas_weights.py` and `scripts/convert_fidnet_weights.py` (both support `--dry-run` and `--self-test`).

---

## 7. CLI & MCP Quick Reference

See [Chapter 6: MCP Integration, CLI & Keyboard Reference](06-mcp-and-cli-reference.md) for full flag documentation, sandboxing rules, and client setup JSON.

### New & Extended CLI Commands

```bash
# Day-1 unknown-protein starting-point planner (.ferric JSON export & diagnostics)
ferric plan --fasta ./data/protein.fasta --ph 6.5 --temp-k 298.15 --ionic-strength 0.15 --field-mhz 600 --labeling uniform --out-ferric ./out/plan.ferric --json -o ./out/plan.json
ferric plan --sequence "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTPVAEETRARLSKELQAAQARLGADMEDVCGRLVQYRGEVQAMLGQSTEELRVRLASHLRKLRKRLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH" --structure ./data/model.cif --ph 7.0 --temp-k 298.15 -o ./out/plan.json

# BME / MaxEnt multi-conformer ensemble reweighting (L-curve & held-out K-fold CV)
# Note: --demo uses noise-free synthetic observables (reduced chi2 -> 0.000 consistency check).
ferric bme --demo --lcurve --cv-folds 5 --json -o ./out/bme_demo.json
ferric bme --input ./data/ensemble_observables.json --theta 2.0 --lcurve --cv-folds 5 -o ./out/bme_fit.json

# Extended 3D-to-shift predictor: POTENCI hybrid blending + optional verified LEGOLAS bundle
ferric predict-shifts --structure ./data/model.cif --potenci-hybrid --ionic-strength 0.15 -o ./out/hybrid_shifts.str
ferric predict-shifts --structure ./data/model.cif --legolas-weights ./weights/legolas_v1.bin --legolas-sha256 <64-hex-sha256> -o ./out/legolas_shifts.str

# Extended NUS flag (bundle verification only; runtime dispatch into ferric process is not yet wired — use ist or fista)
ferric process --in ./data/study_dir/3 --out ./out/hncacb.ft3 --nus-method fidnet --fidnet-weights ./weights/fidnet_v1.bin --fidnet-sha256 <64-hex-sha256>
```

#### `ferric bme --input` JSON Schema

```json
{
  "observables": [
    {
      "id": "CS_CA_12",
      "kind": "ChemicalShift",
      "exp_value": 56.0,
      "exp_sigma": 0.35,
      "conformer_preds": [57.2, 52.4]
    }
  ],
  "prior_weights": [0.5, 0.5],
  "theta_grid": [0.01, 0.1, 1.0, 10.0, 100.0]
}
```

- Required per observable: `id` (string), `kind` (`ChemicalShift`, `Pre`, `Rdc`, `JCoupling3`, or `HydrodynamicRadius`), `exp_value` (finite number), `exp_sigma` (finite number `> 0`), and `conformer_preds` (array of finite numbers, same length across all observables).
- Optional top-level fields: `prior_weights` (non-negative array matching conformer count; uniform default) and `theta_grid` (positive numbers for `--lcurve`).

### New Read-Only Sandboxed MCP Tools

Phase 34 adds **3 new read-only sandboxed MCP tools** in `nmr-core::mcp` (bringing the `nmr-core::mcp` server to **31 total tools, 25 read-only**):

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `protein_plan_starting_point` | `stdio` | `ReadOnly` | Run the Day-1 planner from sequence/FASTA (and optional sandboxed `.cif`/`.pdb`) returning regime, Uversky charge–hydropathy note, virtual ellipses, anchor seeds, and experiment plan |
| `ensemble_bme_reweight` | `stdio` | `ReadOnly` | Run `BME` / MaxEnt ensemble reweighting with L-curve `theta` selection, Kish `phi_eff`, and held-out K-fold CV on sandboxed observable inputs or synthetic demo |
| `predict_protein_coil_shifts` | `stdio` | `ReadOnly` | Compute `POTENCI` random-coil shifts (`HN`, `15N`, `CA`, `CB`, `C'`, `HA`) for a sequence at specified `pH`, temperature (K), and ionic strength (M) |
