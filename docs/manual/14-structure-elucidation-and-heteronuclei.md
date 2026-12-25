# Chapter 14: Structure Elucidation, Conformer Shifts & Heteronuclei

FERRIC provides a clean-room, pure-Rust suite (`wasm32`-ready) for 3D conformer-aware small-molecule chemical-shift prediction and `DP4`/`DP4+` stereoisomer probabilities (`nmr-core::chem_analyt::conformer_shifts`), closed-loop computer-assisted structure elucidation (`CASE`, `nmr-core::chem_analyt::elucidation`, `nmr-core::evidence_graph`), exotic heteronucleus shift and *J*-coupling prediction (`19F`, `31P`, `11B`, `29Si`, `nmr-core::chem_analyt::heteronuclei_nmrexp`), and license-audited `NMRexp` corpus curation (`scripts/curate_nmrexp_corpus.py`).

> [!IMPORTANT] Validation Scope & Pre-Training Weight Status
> - **Heteronucleus baselines (`19F`, `31P`, `11B`, `29Si`)** are evaluated honestly against experimental `NMRexp` `*_50_checked.csv` subsets (`CC-BY-4.0`, Wang & Zhu 2025) in the verified R2 table below. Current uncertainties are **uncalibrated pre-training `literature-estimate ±σ` ranges**, not calibrated GNN posteriors.
> - **`NMREXP-V1` neural heads and optional 3D conformer plugins (`CONFORMER-PLUGIN-V1`) ship with zero embedded weights** (zero startup RAM or `wasm32` bundle bloat). Loading fails closed unless a user-supplied, SHA-256-verified bundle marked as trained is provided via `nmr-core::lazy_model_loader`.
> - **`ferric elucidate --demo`** runs a **synthetic** closed-loop demonstration on an illustrative candidate set and is labeled as synthetic wherever shown; real elucidation runs pass experimental peaks via `ferric elucidate --input <elucidation.json>`.
> - **No bundled external binaries or network calls:** All 3D physics calculators, Hungarian optimal-assignment solvers, Shannon mutual-information selectors, and heteronucleus predictors execute offline inside `nmr-core` with deterministic `f64` math (`serde_json` `float_roundtrip` enabled workspace-wide for bit-exact JSON provenance).

---

## Clean-Room Literature Provenance

Every algorithm and open-data utility in this chapter is implemented strictly from peer-reviewed literature and license-audited public datasets:

| Component | Peer-Reviewed Reference / Open Resource |
| :--- | :--- |
| **Aromatic ring currents** | Haigh, C. W. & Mallion, R. B., *Mol. Phys.* **1972**, 24, 955–970; Case, D. A., *J. Biomol. NMR* **1995**, 6, 341–346. |
| **Magnetic anisotropy (`C=O`, `C≡C`, `C=C`)** | McConnell, H. M., *J. Chem. Phys.* **1957**, 27, 226–229. |
| **Vicinal `3J(H,H)` dihedral couplings** | Karplus, M., *J. Chem. Phys.* **1959**, 30, 11–15; Haasnoot, C. A. G., de Leeuw, F. A. A. M. & Altona, C., *Tetrahedron* **1980**, 36, 2783–2792. |
| **Steric γ-gauche `13C` shielding** | Grant, D. M. & Cheney, B. V., *J. Am. Chem. Soc.* **1967**, 89, 5315–5318. |
| **Stereoisomer probabilities (`DP4`, `DP4+`)** | Smith, S. G. & Goodman, J. M., *J. Am. Chem. Soc.* **2010**, 132, 12946–12959 (`DP4`); Grimblat, N., Zanardi, M. M. & Sarotti, A. M., *J. Org. Chem.* **2015**, 80, 12526–12534 (`DP4+`). |
| **Closed-loop `CASE` elucidation** | Elyashberg, M. E., Williams, A. J. & Blinov, K. A., *Contemporary Computer-Assisted Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**. |
| **Exact bipartite assignment** | Kuhn, H. W., *Nav. Res. Logist. Q.* **1955**, 2, 83–97; Munkres, J., *J. Soc. Ind. Appl. Math.* **1957**, 5, 32–38. |
| **Optimal 2D experiment selection** | Shannon, C. E., *Bell Syst. Tech. J.* **1948**, 27, 379–423; Lindley, D. V., *Ann. Math. Stat.* **1956**, 27, 986–1005. |
| **Heteronuclear shift & *J* ranges** | `19F`: Dolbier, W. R., *Guide to Fluorine NMR for Organic Chemists*, Wiley, **2009**; `31P`: Kühl, O., *Phosphorus-31 NMR Spectroscopy*, Springer, **2008**; `11B`: Nöth, H. & Wrackmeyer, B., *NMR Spectroscopy of Boron Compounds*, Springer, **1978**; `29Si`: Marsmann, H., *29Si-NMR Spectroscopic Results*, Springer, **1981**. |
| **`NMRexp` open corpus** | Wang, X. & Zhu, H., *Scientific Data* **2025**, Zenodo `10.5281/zenodo.17296666` (`CC-BY-4.0`). |

---

## 1. 3D Conformer-Aware Shifts & `DP4` / `DP4+` (`nmr-core::chem_analyt::conformer_shifts`)

`predict_conformer_ensemble_shifts` computes Boltzmann-averaged 3D chemical-shift corrections, NOE contacts, and vicinal couplings across an arbitrary conformer ensemble using log-sum-exp stabilization (`w_i >= 0`, $\sum_i w_i = 1 \pm 10^{-12}$ at any finite temperature, defaulting to `298.15 K`):

1. **Haigh–Mallion / Case Aromatic Ring Currents (`total_ring_current_ppm_with_bonds`)**:
   - Evaluates the planar loop sum with constant `HAIGH_MALLION_CONSTANT_PPM_A3 = 5.455` (`ppm·Å³`) and a `1.80 Å` vertex-clash floor (`RING_CURRENT_CLASH_FLOOR_ANGSTROM`).
   - **Self-bonded aromatic H ring-current exclusion**: When a `Conformer3D` carries covalent `bonds`, hydrogens directly bonded to an atom in `ring.atom_indices` (such as a benzene ring's own attached aromatic protons at `~2.47 Å` in-plane) receive `0.0 ppm` self-ring-current shift from their own ring, while external and inter-ring protons continue to receive the full Haigh–Mallion shielding/deshielding term.
2. **McConnell Magnetic Anisotropy (`total_anisotropy_ppm`)**: Applies the dipolar $(1 - 3\cos^2\theta)/r^3$ term for planar carbonyl (`8.5 ppm·Å³`), linear alkyne (`16.0 ppm·Å³`), and planar alkene (`6.0 ppm·Å³`) groups within a `10.0 Å` cutoff.
3. **Smooth $C^1$ Grant–Cheney Steric γ-Gauche `13C` Shielding (`grant_cheney_hh_steric_delta_ppm`)**:
   - Evaluates non-bonded H···H steric shielding with `GRANT_CHENEY_PREFACTOR_PPM = 1680.0`, `GRANT_CHENEY_DECAY_PER_A = 2.671`, and distance floor `GRANT_CHENEY_MIN_DIST_ANGSTROM = 1.80`.
   - Applies a smooth **$C^1$ Hermite switching taper** beginning at `GRANT_CHENEY_SWITCH_START_ANGSTROM = 2.80 Å` and decaying smoothly with zero endpoint derivative to `0.0 ppm` at `GRANT_CHENEY_CUTOFF_ANGSTROM = 3.20 Å`, eliminating step discontinuities in conformer ensembles.
   - Falls back cleanly to the dihedral `C–X–X–Y` γ-gauche term (`gamma_gauche_dihedral_delta_ppm`, amplitude `-4.05 ppm` at `±60°`) when explicit H···H steric pairs are absent.
4. **Karplus / Haasnoot–Altona `3J(H,H)` & `<r^-6>` NOE Contacts**: Computes dihedral-resolved vicinal couplings (`karplus_3j_hh_hz`, `haasnoot_altona_3j_hh_hz` with Huggins electronegativity terms) and Boltzmann-averaged interproton distances (`compute_ensemble_noe_contacts`, cutoff `5.50 Å`).
5. **`DP4` & `DP4+` Stereoisomer Probabilities**: Computes scaled Student-*t* `DP4` (Smith & Goodman 2010) or combined scaled + unscaled Student-*t* `DP4+` (Grimblat et al. 2015) posterior probabilities summing to `1.0 ± 1e-12`, rejecting non-finite or malformed inputs cleanly.
6. **Fail-Closed Plugin Hook (`CONFORMER-PLUGIN-V1`)**: External 3D residual plugins load strictly on demand through `LazyModelRegistry` (`MAX_CONFORMER_PLUGIN_BYTES` bounded by `MAX_LAZY_MODEL_BYTES = 128 MiB`, SHA-256 verification, `weights_trained` gate).

---

## 2. Closed-Loop `CASE` Structure Elucidation (`nmr-core::chem_analyt::elucidation`)

`run_elucidation_loop` executes one deterministic **`validate -> simulate -> score -> rank -> suggest-next-2D-experiment`** iteration:

1. **Candidate Validation & Pentavalent Nitro Normalization (`validate_candidate_smiles`)**:
   - Reuses `AnalytMol::from_smiles` and `mass_props` for canonical formula, exact monoisotopic mass, and RDBE computation.
   - **Pentavalent nitro normalization**: Standard neutral pentavalent nitro representations such as `CN(=O)=O` (nitromethane) or trinitrotoluene (`TNT`) are normalized internally to charge-separated zwitterionic `R-[N+](=O)[O-]` (`R ∈ {C, N, O, S}`) prior to valence checking, formula/RDBE derivation, canonicalization, and forward spectral simulation.
   - **Standard neutral-valence gate & rejected-candidate visibility**: Other hypervalent neutral atoms (`C > 4`, `N > 3`, `O > 2`), empty/malformed SMILES, invalid RDBE, or formula/mass mismatches fail closed with structured error codes (`EMPTY_SMILES`, `SMILES_PARSE_ERROR`, `VALENCE_VIOLATION`, `INVALID_RDBE`, `FORMULA_ERROR`, `FORMULA_MISMATCH`, `EXACT_MASS_MISMATCH`). Rather than silently dropping invalid candidates, `ElucidationSessionResult` records every failure in `rejected_candidates` (`smiles`, `error_code`, `reason`) and surfaces the count in `summary_note`.
2. **Forward 1D + 2D Simulation & Exact Hungarian Peak Matching**: Simulates `1H`, `13C`, `HSQC`, `HMBC` (`2-` and `3-bond`), `COSY`, `NOESY`, and `ROESY` (using caller-supplied 3D `ThroughSpaceContact` pairs when available, or topological bond cutoffs otherwise), emitting homonuclear 2D cross-peaks canonically in the upper triangle (`f2_ppm >= f1_ppm`). Matches simulated and observed peaks optimally using the Kuhn–Munkres Hungarian algorithm with explicit dummy slots for missing and spurious peaks.
3. **Shannon Mutual-Information 2D Experiment Selection (`suggest_next_2d_experiments`)**: Evaluates unacquired 2D experiments (`HSQC`, `HMBC`, `COSY`, `NOESY`, `ROESY`) over the top competing hypotheses (`top_k = 6`), returning expected mutual information gain `I(H; Y)` in bits together with concrete distinguishing peak pairs. Already-acquired or indistinguishable experiments clamp floating-point dust (`< 1e-12`) strictly to `0.0` bits.
4. **Idempotent `EvidenceGraph` Integration & Bit-Exact JSON Provenance**: `EvidenceGraph::attach_elucidation_summary` persists hypotheses, residuals, rejected counts, and suggested experiments idempotently under `ELUCIDATION_SUMMARY_SCHEMA_VERSION` (with `B11` and `Si29` supported in `EvidenceNucleus`). Workspace-wide `serde_json` `float_roundtrip` ensures `f64` shift, posterior, and residual values round-trip bit-exactly across JSON serialization and SHA-256 digests.

### `ferric elucidate --input` JSON Schema

Run the closed-loop solver from the CLI using either a **synthetic** built-in demo (`--demo`) or an experimental peak/candidate JSON payload (`--input`):

```bash
# Synthetic demo run (explicitly synthetic illustrative candidate set)
ferric elucidate --demo --json

# Real elucidation run from JSON input with optional formula/solvent/field constraints
ferric elucidate --input ./elucidation_input.json \
  --formula C6H12O2 --solvent CDCl3 --mhz 600 \
  --json --out ./out/elucidation_result.json
```

Supported CLI flags for `ferric elucidate`: `--demo`, `--input`, `--formula`, `--solvent`, `--mhz`, `--json`, `-o`, `--out`, `-h`, `--help`.

The input JSON schema mirrors the `nmr-core::chem_analyt::elucidation` data structures (`ObservedSpectra`, `ObservedCrossPeak2D`, `CandidateValidationSpec`, `ForwardSimulationConfig`, `ScoringConfig`, `SuggestionConfig`, `ThroughSpaceContact`):

```json
{
  "candidate_smiles": [
    "CCCC(=O)OCC",
    "CCC(=O)OCCC",
    "CC(C)C(=O)OCC"
  ],
  "observed": {
    "h1_ppm": [4.12, 2.28, 1.65, 1.25, 0.95],
    "c13_ppm": [173.8, 60.2, 36.2, 18.5, 14.3, 13.7],
    "hsqc": [
      { "f2_ppm": 4.12, "f1_ppm": 60.2 },
      { "f2_ppm": 2.28, "f1_ppm": 36.2 }
    ],
    "hmbc": [
      { "f2_ppm": 4.12, "f1_ppm": 173.8 }
    ],
    "cosy": [
      { "f2_ppm": 4.12, "f1_ppm": 1.25 }
    ],
    "noesy": null,
    "roesy": null
  },
  "validation_spec": {
    "expected_formula": "C6H12O2",
    "expected_exact_mass_da": null,
    "exact_mass_tol_da": null,
    "require_neutral": true
  },
  "sim_config": {
    "solvent": "CDCl3",
    "predictor_mode": "Ensemble",
    "include_hmbc_2bond": true,
    "include_hmbc_3bond": true,
    "include_cosy_geminal": false,
    "noesy_cutoff_angstrom": 5.0,
    "noesy_topological_max_bonds": 4
  },
  "score_config": {
    "min_sigma_h1_ppm": 0.25,
    "min_sigma_c13_ppm": 2.5,
    "missing_penalty_1d": 4.0,
    "spurious_penalty_1d": 4.0,
    "missing_penalty_2d": 4.5,
    "spurious_penalty_2d": 4.5,
    "weight_h1": 1.0,
    "weight_c13": 1.0,
    "weight_hsqc": 1.0,
    "weight_hmbc": 1.25,
    "weight_cosy": 1.25,
    "weight_noesy": 1.0,
    "weight_roesy": 1.0,
    "beta": 1.0
  },
  "suggestion_config": {
    "tol_h1_ppm": 0.15,
    "tol_c13_ppm": 2.0,
    "channel_gamma": 6.0,
    "top_k": 6,
    "max_distinguishing_pairs": 8
  },
  "through_space_by_smiles": null
}
```

- `observed.h1_ppm`, `observed.c13_ppm`, and each 2D list (`hsqc`, `hmbc`, `cosy`, `noesy`, `roesy`) are optional (`null` = not acquired); 2D cross-peaks use `{ "f2_ppm": <f64>, "f1_ppm": <f64> }`.
- `validation_spec`, `sim_config`, `score_config`, `suggestion_config`, and `through_space_by_smiles` are optional and fall back to the defaults shown above when omitted. CLI `--formula`, `--solvent`, and `--mhz` apply directly to the validation and simulation context.
- Output JSON emits `ElucidationSessionResult`: `ranked_candidates`, `rejected_candidates`, `acquired_experiments`, `suggestions`, `top_candidate_posterior`, `posterior_entropy_bits`, `is_degenerate`, and `summary_note`.

---

## 3. Exotic Heteronuclei (`19F`, `31P`, `11B`, `29Si`) & `NMRexp` Baseline

`nmr-core::chem_analyt::heteronuclei_nmrexp` predicts chemical shifts, **uncalibrated pre-training `literature-estimate ±σ`** uncertainties, and characteristic *J*-couplings (`1J(C,F)`, `2J(H,F)`, `1J(P,F)`, `1J(Si,F)`, `1J(Si,C)`, `2J(Si,H)`) across four heteronuclei referenced to standard IUPAC zero points:

- **`19F`**: `CFCl3 (0.0 ppm)` — Dolbier (2009)
- **`31P`**: `85% H3PO4 (0.0 ppm)` — Kühl (2008)
- **`11B`**: `BF3·OEt2 (0.0 ppm)` — Nöth & Wrackmeyer (1978)
- **`29Si`**: `TMS (0.0 ppm)` — Marsmann (1981), updated with **silyl-alkyne (`R3Si-alkyne`, `-18.0 ppm`)**, **disilane (`Si-Si`, `-20.0 ppm`)**, and **4/5/6-membered silacycle (`silacycle`, `-14.0 ppm`)** buckets.

### Verified R2 `NMRexp` `*_50_checked.csv` Baseline Table

Evaluated against experimental `NMRexp` checked subsets (Wang & Zhu 2025, `CC-BY-4.0`; honest uncalibrated pre-training `literature-estimate ±σ`, **before** any `NMREXP-V1` GNN training):

| Nucleus | n | MAE (ppm) | RMSE (ppm) | Bias (ppm) | Median Err (ppm) | <= 1σ (R1 -> R2) | <= 3σ (R1 -> R2) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 19F | 58 | 14.54 | 34.36 | -3.74 | +0.27 | 48% -> 81% | 91% -> 98% |
| 31P | 49 | 16.41 | 32.81 | -3.30 | +6.83 | 45% -> 84% | 88% -> 100% |
| 11B | 51 | 5.95 | 13.85 | +2.92 | +0.19 | 71% -> 90% | 92% -> 96% |
| 29Si | 61 | 11.55 | 18.77 | +5.75 | +1.74 | 34% -> 77% | 61% -> 98% |

> [!WARNING] Honest Pre-Training Accuracy Caveats
> - **`29Si` accuracy improved genuinely** between R1 and R2 (MAE `16.26 -> 11.55 ppm`, bias `+14.51 -> +5.75 ppm`) due to the added silyl-alkyne, disilane, and silacycle chemical-environment buckets.
> - **`19F`, `31P`, and `11B` MAE/RMSE are unchanged** pending `NMRexp` GNN training; R2 coverage improvements (`<= 1σ` and `<= 3σ`) reflect widened, honest `literature-estimate ±σ` uncertainties rather than lower prediction error.
> - **Heavy tails persist** on rare bonding motifs and extreme oxidation/coordination states (for example `19F` `-229.4 ppm` and `31P` `-143.6 ppm` outliers in the checked subsets). Always treat rule-based shifts as starting estimates until trained `NMREXP-V1` weights are loaded.

### CLI Usage (`ferric heteronuclei`)

```bash
# Predict 19F shifts, literature-estimate ±σ, and J-couplings for a fluorinated aromatic
ferric heteronuclei --smiles "FC(F)(F)c1ccc(F)cc1" --nucleus 19F --json

# Predict all supported heteronuclei (19F, 31P, 11B, 29Si) and write JSON output
ferric heteronuclei --smiles "C[Si](C)(C)C#Cc1ccc(B(O)O)cc1" --nucleus all -o ./out/hetero.json

# Optional fail-closed SHA-256-verified NMREXP-V1 neural head bundle
ferric heteronuclei \
  --smiles "CCOP(=O)(OCC)C" --nucleus 31P \
  --nmrexp-weights ./weights/nmrexp_p31_v1.json \
  --nmrexp-sha256 <64-hex-sha256> \
  --json
```

Supported CLI flags for `ferric heteronuclei`: `--smiles`, `--nucleus` (`19F`, `31P`, `11B`, `29Si`, `all`), `--nmrexp-weights`, `--nmrexp-sha256`, `--json`, `-o`, `--out`, `-h`, `--help`.

Unverified or untrained `NMREXP-V1` bundles (`MAX_NMREXP_BUNDLE_BYTES = 32 MiB`, `MAX_NMREXP_LAYERS = 16`, `MAX_NMREXP_LAYER_PARAMS = 131,072`, `NMREXP_CANONICAL_LICENSE = "CC-BY-4.0"`) are rejected fail-closed by `nmr-core::lazy_model_loader`.

### Optimal-Transport Unassigned-Peak Matching

`heteronuclei_nmrexp` also provides deterministic Kuhn–Munkres Hungarian matching of predicted heteronucleus sites against unassigned experimental peaks using shift distance (`|δ_pred - δ_exp| / shift_tolerance_ppm`) plus discrete H-count and multiplicity mismatch penalties (`sigma_ppm` is retained strictly as uncalibrated literature-estimate metadata).

---

## 4. `NMRexp` Corpus Curator (`scripts/curate_nmrexp_corpus.py`)

`scripts/curate_nmrexp_corpus.py` is a pure-stdlib Python manifest builder enforcing `CC-BY-4.0` license auditing (`NMREXP_SOURCE_DOI = "10.5281/zenodo.17296666"`) and a strict `InChIKey-14` connectivity-layer leakage firewall against sealed Holdout C sets:

- **CSV schema requirement**: Input CSV files **must** supply an `inchikey14` or `inchikey` column in addition to structure and shift fields. Note that raw Zenodo `NMRexp` CSVs supply `SMILES` / `smiles_actual` only and therefore require external InChI/InChIKey derivation before running the firewall.
- **Encoding & mojibake normalization**: Input files decode strictly as `UTF-8` with fallback to `GB18030` (rejecting embedded NUL bytes and invalid byte sequences fail-closed), and normalize GBK/mojibake en-dashes (`\xa8C`, `\u2013`) inside experimental shift text to ASCII `-`.
- **Fail-closed holdout firewall**: Building a manifest requires passing either `python3 scripts/curate_nmrexp_corpus.py --holdout-inchikeys <path>` or explicitly acknowledging no holdout set with `python3 scripts/curate_nmrexp_corpus.py --no-holdout`. Both flags are mutually exclusive. Rows lacking a `license` column may supply `python3 scripts/curate_nmrexp_corpus.py --source-license CC-BY-4.0`.

```bash
# Run offline validation self-tests (blocks Holdout C overlap and non-CC-BY-4.0 licenses)
python3 scripts/curate_nmrexp_corpus.py --self-test

# Build a firewalled corpus manifest from pre-keyed CSV/JSON/JSONL
python3 scripts/curate_nmrexp_corpus.py \
  --input ./nmrexp_with_inchikey.csv \
  --holdout-inchikeys ./holdout_c_inchikey14.txt \
  --source-license CC-BY-4.0 \
  --output ./out/nmrexp_manifest.json
```

---

## 5. Exotic-Nucleus 2D Drawing Tools (`chem_canvas.rs`)

In `ferric-gui` (**Small molecule → Sketcher**), `crates/nmr-gui/src/chem_canvas.rs` extends the 2D chemical structure studio for heteronuclear workflows:

- **`"More"` → `"Exotic Nuclei"` tool menu**: One-click placement tools for **`F`**, **`P`**, **`B`**, and **`Si`** (preserving the 2D Sketcher `<= 12` primary control budget).
- **Functional-group expansions**: Pre-built single-click templates for **`-CF3`**, **`-B(OH)2`**, **`-SiMe3`**, and **`-PO(OEt)2`** groups with clean 2D layout geometry.
- **Live heteronuclear readout strip**: Displays predicted `19F`, `31P`, `11B`, and `29Si` chemical shifts, uncalibrated `literature-estimate ±σ` uncertainties, and characteristic *J*-couplings interactively as the molecule is sketched or edited.

---

## 6. Read-Only Sandboxed MCP Tools

Phase 35 adds **3 new read-only sandboxed MCP tools** to `nmr-core::mcp`, bringing the total to **34 tools (28 read-only)**:

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `elucidate_structure_loop` | `stdio` | `ReadOnly` | Run closed-loop `validate -> simulate -> score -> suggest-2D-experiment` CASE elucidation with pentavalent nitro normalization, rejected-candidate reporting, and Shannon mutual-information 2D recommendations |
| `predict_heteronucleus_shifts` | `stdio` | `ReadOnly` | Predict `19F`, `31P`, `11B`, or `29Si` chemical shifts, characteristic *J*-couplings, and Student-t5 calibrated `±σ` uncertainties via embedded `NMRexp` GNN v1 ensembles (with optional `solvent` and honest `literature-rule-v1` fallback; external bundle loading is CLI-only via `ferric heteronuclei`) |
| `conformer_dp4_score` | `stdio` | `ReadOnly` | Compute Boltzmann-averaged 3D conformer shifts (ring currents with self-bonded H exclusion, McConnell anisotropy, smooth $C^1$ Grant–Cheney taper) and `DP4` / `DP4+` stereoisomer posterior probabilities |

See [Chapter 6: MCP Integration, CLI & Keyboard Reference](06-mcp-and-cli-reference.md) for full `stdio` and loopback HTTP bridge configuration.
