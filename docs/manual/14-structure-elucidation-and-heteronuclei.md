# Chapter 14: Structure Elucidation, Conformer Shifts & Heteronuclei

FERRIC provides a clean-room, pure-Rust suite (`wasm32`-ready) for 3D conformer-aware small-molecule chemical-shift prediction and `DP4`/`DP4+` stereoisomer probabilities (`nmr-core::chem_analyt::conformer_shifts`), closed-loop computer-assisted structure elucidation (`CASE`, `nmr-core::chem_analyt::elucidation`, `nmr-core::evidence_graph`), exotic heteronucleus shift and *J*-coupling prediction (`19F`, `31P`, `11B`, `29Si`, `nmr-core::chem_analyt::heteronuclei_nmrexp`), and license-audited `NMRexp` corpus curation (`scripts/curate_nmrexp_corpus.py`).

> [!IMPORTANT] Validation Scope & Embedded Heteronucleus GNN Status
> - **Heteronucleus GNNs (`19F`, `31P`, `11B`, `29Si`)** ship as four embedded int8 **`FNMRGN01` V2** 4-member ensembles (`4.10 MB` total, `CC-BY-4.0`, trained on `NMRexp`, Wang & Zhu 2025, DOI `10.5281/zenodo.17296666`).
> - **`uncertainty_calibrated` applies strictly to single-environment, familiar GNN outputs:** training, early stopping, and Student-t5 `sigma_scale` calibration used single-environment (`Atom_number_diff_env == 1`) scaffold-split data. The per-atom unfamiliar-chemistry check (`nmr-core::chem_analyt::familiarity`, `nmr_familiarity_v1.bin`) flags unseen or low-support local bond environments (and nuclei with insufficient development data), widens `±σ`, emits plain-English warnings, and reports `uncertainty_calibrated: false` — never altering predicted `shift_ppm`. Multi-environment molecules, exact-identity inorganic ions/standards (`PF6-`, `BH4-`, `CFCl3`, `PH3`), rule fallbacks, and empty-target molecules (`CCO`) also report `uncertainty_calibrated: false`.
> - **Optional 3D conformer plugins (`CONFORMER-PLUGIN-V1`) and legacy `NMREXP-V1` JSON bundles** ship with zero embedded weights and fail closed unless a SHA-256-verified, trained file is supplied.
> - **`ferric elucidate --demo`** runs a **synthetic** closed-loop demonstration on an illustrative candidate set and is labeled as synthetic wherever shown; real elucidation runs pass experimental peaks via `ferric elucidate --input <elucidation.json>`.
> - **No bundled external binaries or network calls:** All 3D physics calculators, GNN forward passes, Hungarian optimal-assignment solvers, Shannon mutual-information selectors, and heteronucleus predictors execute offline inside `nmr-core` with deterministic `f64` math (`serde_json` `float_roundtrip` enabled workspace-wide for bit-exact JSON provenance).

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
| **3D conformer generation** | Crippen, G. M. & Havel, T. F., *Distance Geometry and Molecular Conformation* (Wiley, **1988**); Blaney, J. M. & Dixon, J. S., *Rev. Comput. Chem.* **1994**, 5, 299–335; Riniker, S. & Landrum, G. A., *J. Chem. Inf. Model.* **2015**, 55, 2562–2574; Rappé, A. K. et al., *J. Am. Chem. Soc.* **1992**, 114, 10024–10035; Horn, B. K. P., *J. Opt. Soc. Am. A* **1987**, 4, 629–642. |
| **Per-atom unfamiliar-chemistry check** | Bremser, W., *Anal. Chim. Acta* **1978**, 103, 355–365; Rogers, D. & Hahn, M., *J. Chem. Inf. Model.* **2010**, 50, 742–754; Lakshminarayanan, B., Pritzel, A. & Blundell, C., *NeurIPS* **2017**, 30; Lee, K. et al., *NeurIPS* **2018**, 31. |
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

Supported CLI flags for `ferric elucidate`: `--demo`, `--input`, `--formula`, `--solvent`, `--mhz`, `--expand-isomers`, `--max-expanded`, `--max-steps`, `--no-ring-shifts`, `--no-linker-reversals`, `--no-fg-swaps`, `--json`, `-o`, `--out`, `-h`, `--help`.

### Regioisomer Expansion (`T38.1`), Murcko Scaffold Critique (`T38.2`) & Single-Shot `Set B` Benchmark (`REQUEST_03`)

- **Clean-room regioisomer expansion (`nmr-core::chem_analyt::isomer_search`, Faulon 1996; Bemis & Murcko 1996; Elyashberg et al. 2012):** Opt-in via `--expand-isomers` (CLI), `expand_isomers: true` (MCP/Python), or the **Expand Regioisomers** toggle (GUI). Supports ring-position substituent shifts (`--no-ring-shifts`), cross-ring swaps, acyclic linker reversals (`-CONH-`, `-COO-`, `-CH2O-`, `-CH2NH-`, `-SO2NH-`; `--no-linker-reversals`), and bidirectional functional-group swaps (`CONH2+OR <-> NH2+CO2R`, `OH+CO2R <-> CO2H+OR`; `--no-fg-swaps`), bounded by `--max-expanded` (`1..=256`, default `64`) and `--max-steps` (`1..=2`, default `1`). All valid supplied seeds are always kept and scored (setting `truncated: true` when `max_expanded` is hit), `formula` / exact-mass / neutrality constraints are enforced across both seeds and generated isomers, and rejected seeds are preserved in `rejected_candidates`. **Caveat:** generated regioisomers often drop input stereochemistry (`E`/`Z`, `R`/`S`).
- **Residual critique & scaffold suggestion:** Every `ferric elucidate`, MCP `elucidate_structure_loop`, Python `elucidate_structure`, and GUI run emits `critique` (`ResidualCritique`), reporting `banned_scaffold_signature` (carbonyl-preserving Bemis–Murcko canonical SMILES, retaining exocyclic `=O`/`=S`/`=NH` double-bonded directly to ring or linker atoms; `"ACYCLIC"` when ringless), `unexplained_shift_regions`, `outlier_atoms`, `max_1d_z_score`, and `summary`. Critique wording advises expanding regioisomers first and, if none fit, *considering* exclusion of that scaffold rather than banning it unconditionally.
- **Single-shot firewall evaluation of earlier scorer `d63acec` on `Set B` (`n = 108` evaluable / `150` total, `0/150` train/HOSE overlap):**
  - *Important disclosure:* `Set B` was scored **once** on the earlier pre-`0.5 * z^2` scorer (`d63acec`) **before** both the 1D `0.5 * z^2` fix (`66af300`) and the R2 2D `0.5 * z^2` fix. Per the single-shot firewall rule, `Set B` was **not** re-scored after those fixes, so the figures below belong strictly to `d63acec`.
  - Top-1 accuracy (`d63acec`): **95/108 (88.0%) -> 97/108 (89.8%)**; terminal-alkene subset (`n = 11`): **9/11 (81.8%) -> 11/11 (100.0%)**.
  - Calibration (`d63acec`): Mean NLL **0.611 -> 0.374** (`-39%`), Brier **0.079 -> 0.066**, ECE **0.071 -> 0.033** (`-54%`).
  - Live `"none of these fit"` gate (`d63acec`, `31` omitted / `77` present): **83.9% recall (`26/31`)**, **54.2% precision (`26/48`)**, **75.0% accuracy (`81/108`)**, with **`22/77` (28.6%) false restarts** on complex experimental spectra (`C15`–`C30`).
  - Follow-up fixes (`66af300` for 1D, R2 for 2D) aligned Hungarian matching cost with Gaussian `0.5 * z^2` NLL (preventing single-outlier `z > 4.0` NLL explosions), added standard ACS multiplicity aliases (`brs`/`br.s`/`br. s`, `brd`/`brt`/`brq`/`brm`, `app`/`ap`, `hex`/`hext`, `hept`), switched canonical deduplication to `chem_mol::smiles_inchi::write_canonical_smiles`, prevented `converged` without usable peaks or competing candidates, and enabled strict `deny_unknown_fields` on observed peak inputs.
  - **Scope exclusions (not run in this slice):** Google-20 was intentionally excluded from tuning/calibration per `REQUEST_03` anti-bench-maxing rules, and a multi-round `T38.3` autonomous agentic benchmark is deferred to a dedicated follow-up with the Phase 39 structure generator.

The input JSON schema accepted by `ferric elucidate --input` matches `ferric elucidate --help`:

```json
{
  "candidates": [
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
  "formula": "C6H12O2",
  "solvent": "CDCl3",
  "mhz": 400.0,
  "exact_mass_da": null,
  "exact_mass_tol_da": null,
  "require_neutral": true,
  "beta": 0.47,
  "through_space_contacts": null
}
```

- `observed.h1_ppm`, `observed.c13_ppm`, and each 2D list (`hsqc`, `hmbc`, `cosy`, `noesy`, `roesy`) are optional (`null` = not acquired); 2D cross-peaks use `{ "f2_ppm": <f64>, "f1_ppm": <f64> }` (with optional `"carbon_type": "CH" | "CH2" | "CH3"` on `hsqc`; quaternary `"C"` is rejected on HSQC).
- **Backward-compatible unknown fields:** unknown fields inside the new `h1_peaks` and `c13_peaks` entries (such as `"integration"` instead of `"integral"`) are rejected strictly (`deny_unknown_fields`). Legacy top-level, `observed`, and 2D peak unknown fields (e.g., `"name"`, `"comment"`, `"$schema"`, `"intensity"`) are accepted and reported in `warnings` (both text output and JSON) so existing v0.25.0 input files continue to run while misspelt keys remain visible.
- Optional rich 1D peak lists (`observed.h1_peaks` and `observed.c13_peaks`) are mutually exclusive with `h1_ppm` and `c13_ppm` respectively:
  - `h1_peaks`: `{ "shift_ppm": <f64>, "integral": <f64 > 0>, "multiplicity": "s|d|t|q|p|pent|pentet|quin|quint|quintet|sext|sept|oct|non|dd|dt|ddt|br s|m", "j_hz": [<f64 >= 0>] }` (all fields except `shift_ppm` optional). Scored with soft, bounded penalties so overlap, `"m"`, exchangeable broad `OH`/`NH`, unnormalized integral ratios (robust median scaling), and single noisy peaks cannot eliminate the true structure.
  - **Diastereotopic `CH2` splitting & overlap-aware `1D` matching:** Using graph symmetry perception (`chem_mol::symmetry::build_symmetry_constraint_map`), symmetry-nonequivalent `CH2` groups (chiral neighbors, stereogenic ring faces, rigid cages) gain an optional zero-missing-penalty partner slot (`σ_diast = hypot(σ, 0.35 ppm)`, `0.50` nat split prior) so both unresolved `2H` and resolved `1H+1H` doublets score naturally, propagating `1H` integration, `+d` multiplicity, and `2J_gem ≈ 12.5 Hz`. Coincident `13C`/`1H` lines receive smooth bounded overlap penalties (assigned order-independently across `(obs, pred)` pairs) instead of flat `4.0` missing/spurious costs, while isolated missing carbonyls and achiral / `1C` spurious peaks retain full `4.0` penalties. Note that truly equivalent carbons cannot physically split into two `13C` lines; the multi-carbon extra-peak tolerance absorbs minor prediction, conformational, or impurity discrepancies.
  - `c13_peaks`: `{ "shift_ppm": <f64>, "carbon_type": "C|CH|CH2|CH3" }`. Uses DEPT-135 phase-aware penalties (`0.0` exact, `0.8` `CH`↔`CH3`, `1.6` `CH2` vs `CH`/`CH3`, `1.8` `C` vs protonated).
  - **Anti-double-counting:** if any `c13_peaks` entry supplies `carbon_type`, carbon multiplicity is scored from `c13_peaks` **only** and `hsqc[*].carbon_type` is skipped (recorded explicitly in `evidence_breakdown[*].note`).
- `formula`, `solvent`, `mhz`, `exact_mass_da`, `exact_mass_tol_da`, `require_neutral`, `beta` (dev-calibrated default `0.47`; weights `0.5/0.6/0.6/0.7` fitted strictly on 60% scaffold-split `dev_unseen_v2.jsonl`), and `through_space_contacts` are optional and fall back to defaults when omitted. CLI `--formula`, `--solvent`, and `--mhz` apply directly to the validation and simulation context.
- **Relative probability caveat & `"none of these fit"` gate:** Candidate posteriors are normalized strictly over the supplied pool (`sum == 1.0` across supplied candidates). To detect missing true structures independently of decoy pool size, `ElucidationSessionResult` evaluates a monotone logistic `"none of these fit"` detector on the rank-1 candidate's per-peak 1D residual cost, unexplained peak fraction, and worst-peak z-score (`none_of_these_fit`, `none_of_these_fit_prob`, `none_of_these_fit_reason`). When triggered, `verdict` is set to `scaffold_restart_required` (`ScaffoldRestartRequired`). Empty observed peak lists or single uncompared candidates never emit `converged` (they report `refine_connectivity`).
  - *Dev-Val circularity & current `p38_1d_nmr_physics` numbers:* In `scripts/calibrate_elucidation_dev.py` (`dev_unseen_v2.jsonl`, `n = 112` pools, `37` omitted), only `1H` and `13C` chemical shifts were experimental; multiplicities, `J`, integrals, and carbon types used for the `+2`/`+3` steps were FERRIC's own forward predictions for the true structure plus synthetic noise (partly circular, not purely experimental). With diastereotopic `CH2` splitting, overlap-aware `1D` matching, and retained constants (`beta = 0.47`, weights `0.5/0.6/0.6/0.7`, **not** refit), Dev-Val reports `plus1` (shifts-only) Top-1 **`72/75 (96.0%)`**, Top-5 **`75/75 (100.0%)`**, NLL **`0.1029`**, `plus3` (synthetic rich annotations) Top-1 **`74/75 (98.7%)`**, NLL **`0.0684`**, and `"none of these fit"` **93.8% precision (`15/16`) / 40.5% recall (`15/37`) / 79.5% accuracy (`89/112`)** (`1/75` false alarm; compare earlier `73f3235` `90.0% / 48.6% / 81.2%` and pre-`66af300` `86.2% / 67.6% / 85.7%`). Because the unchanged threshold shifts conservatively as physical overlap/split tolerance lowers raw costs, false alarms drop sharply while **detection of omitted true structures decreases** (from **31% to 17%** on independent close-isomer pools, though equal-false-alarm AUC improves from `0.801` to `0.826`). Treat `"none of these fit"` as a low-false-alarm check for gross scaffold mismatch, not a sensitive detector of missing close positional isomers.
- Output JSON emits `ElucidationSessionResult`: `ranked_candidates` (each with `evidence_breakdown` showing `evidence_type`, `raw_cost`, `weight`, `weighted_cost`, `log_likelihood_delta`, `evaluated_count`, and optional `note`), `rejected_candidates`, `acquired_experiments`, `suggestions`, `top_candidate_posterior`, `posterior_entropy_bits`, `is_degenerate`, `none_of_these_fit`, `none_of_these_fit_prob`, `none_of_these_fit_reason`, `probability_scope_note`, `verdict`, and `summary_note`.

---

## 3. Exotic Heteronuclei (`19F`, `31P`, `11B`, `29Si`) & Embedded `NMRexp` GNN Ensembles

`nmr-core::chem_analyt::heteronuclei_nmrexp` ships four embedded int8 **`FNMRGN01` V2** 4-member heteroscedastic GINE ensembles (`nmr_gnn_{19f,31p,11b,29si}_v1.bin`, `4.10 MB` total, `CC-BY-4.0` derived from `NMRexp`) while retaining rule-based `environment_label`, `h_count`, `multiplicity`, characteristic *J*-couplings (`1J(C,F)`, `2J(H,F)`, `1J(P,F)`, `1J(Si,F)`, `1J(Si,C)`, `2J(Si,H)`), and exact-identity inorganic ions/standards (`PF6-`, `BH4-`, `CFCl3`, `PH3`) referenced to IUPAC zero points (`BF4-` stays on the GNN, which outperforms the fixed rule on true `BF4-` and avoids mis-pinning `R-BF3-`/BODIPY species):

- **`19F`**: `CFCl3 (0.0 ppm)` — Dolbier (2009)
- **`31P`**: `85% H3PO4 (0.0 ppm)` — Kühl (2008)
- **`11B`**: `BF3·OEt2 (0.0 ppm)` — Nöth & Wrackmeyer (1978)
- **`29Si`**: `TMS (0.0 ppm)` — Marsmann (1981)

### Verified Single-Environment & Multi-Environment Accuracy (`NMRexp`)

Evaluated strictly with `InChIKey-14` firewall exclusions (`540` keys across `*_50_checked.csv`, `test_300_checked.csv`, and external benchmarks; `0` train/val/test `InChIKey-14` overlap). **Caveats:** scaffold `val` was also used for early stopping and Student-t5 `sigma_scale` calibration; `151` of `192` molecules in the same-corpus `*_50_checked.csv` subsets share a Bemis–Murcko generic scaffold with training; and multi-environment rows were matched by Hungarian assignment against unassigned parquet peaks:

| Nucleus | Size (int8) | Val MAE / Med AE (`rule` → **GNN**) | `*_50_checked.csv` Single-Env MAE / **Med AE** (`rule` → **GNN**) | `*_50` `≤1σ/≤2σ/≤3σ` | Multi-Env MAE (`rule` → **GNN**) | Multi-Env `≤1σ/≤2σ/≤3σ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **19F** | `1,599 KB` | `9.75` → **`2.42`** / **`0.36`** | `16.79` → **`10.60`*** / **`0.42`** | `69 / 77 / 89 %` | `13.12` → **`7.14`** | `54 / 75 / 85 %` |
| **31P** | `1,180 KB` | `14.14` → **`2.48`** / **`0.62`** | `16.75` → **`0.85`** / **`0.37`** | `79 / 96 / 100 %` | `13.16` → **`4.67`** | `35 / 61 / 78 %` |
| **11B** | `903 KB` | `6.29` → **`0.98`** / **`0.33`** | `5.94` → **`0.73`** / **`0.33`** | `74 / 88 / 98 %` | `5.93` → **`3.06`** | `42 / 69 / 78 %` |
| **29Si** | `521 KB` | `9.07` → **`2.18`** / **`0.65`** | `9.43` → **`1.07`** / **`0.56`** | `78 / 93 / 100 %` | `12.25` → **`7.70`** | `39 / 60 / 70 %` |

> [!WARNING] Honest Accuracy & Calibration Caveats
> - **`19F` `*_50` outliers:** Removing the single sign-flip row (`pred = -115.22` vs `obs = +115.95 ppm`) reduces MAE from `10.60` to **`4.11 ppm`**, with three additional large residuals (`53.8`, `44.9`, and `21.8 ppm`) that may include source-label errors or rare motifs.
> - **Multi-environment uncertainty:** Although GNN MAE beats rules substantially on multi-environment molecules, `1σ` coverage drops to `35–54%`. Accordingly, `uncertainty_calibrated` is **`false`** for multi-environment molecules, rule/inorganic outputs, and molecules with zero target atoms.
> - **Exact-identity inorganic ions/standards:** `PF6-`, `BH4-`, `CFCl3`, and `PH3` are sparse/absent in organic `NMRexp` and stay on `literature-rule-v1` in default `gnn` mode; external `FNMRGN01` V2 bundles share the same guard. `BF4-` stays on the GNN. Pass `--predictor rule` (CLI) or `"predictor": "rule"` (MCP) to force rule estimates for any molecule.

### CLI Usage (`ferric heteronuclei`)

```bash
# Default embedded NMRexp GNN v1 (CDCl3)
ferric heteronuclei --smiles "FC(F)(F)c1ccc(F)cc1" --nucleus 19F --json

# Explicit solvent conditioning and rule-based engine comparison
ferric heteronuclei --smiles "C[Si](C)(C)C#Cc1ccc(B(O)O)cc1" --nucleus all --solvent DMSO-d6 --json
ferric heteronuclei --smiles "CP(C)C" --nucleus 31P --predictor rule --json

# External SHA-256-verified FNMRGN01 V2 binary GNN bundle (requires matching target_nucleus + CC-BY-4.0)
ferric heteronuclei \
  --smiles "CCOP(=O)(OCC)C" --nucleus 31P \
  --nmrexp-weights ./weights/nmr_gnn_31p_v1.bin \
  --nmrexp-sha256 <64-hex-sha256> \
  --json

# Legacy NMREXP-V1 JSON linear-calibration bundle (applied on top of literature-rule-v1; layer_weights verify-only)
ferric heteronuclei \
  --smiles "CCOP(=O)(OCC)C" --nucleus 31P \
  --nmrexp-weights ./weights/nmrexp_p31_v1.json \
  --nmrexp-sha256 <64-hex-sha256> \
  --json
```

Supported CLI flags for `ferric heteronuclei`: `--smiles`, `--nucleus` (`19F`, `31P`, `11B`, `29Si`, `all`), `--predictor` (`gnn`, `rule`), `--solvent` (`CDCl3`, `DMSO-d6`, `CD3OD`, `D2O`, `Acetone-d6`, `C6D6`, `CD2Cl2`, `CD3CN`, `THF-d8`, `Toluene-d8`, `Other`; unknown names fail closed), `--nmrexp-weights`, `--nmrexp-sha256`, `--json`, `-o`, `--out`, `-h`, `--help`.

External `FNMRGN01` V2 binary bundles must declare matching `metadata.target_nucleus` and `metadata.license = "CC-BY-4.0"`, and are refused fail-closed on missing/mismatched metadata, tampered bytes, or untrained flags. Legacy `NMREXP-V1` JSON bundles (`MAX_NMREXP_BUNDLE_BYTES = 32 MiB`, `MAX_NMREXP_LAYERS = 16`, `MAX_NMREXP_LAYER_PARAMS = 131,072`, `NMREXP_CANONICAL_LICENSE = "CC-BY-4.0"`) are applied strictly on top of `literature-rule-v1` (not on top of GNN shifts) and rejected fail-closed by `nmr-core::lazy_model_loader` if unverified or untrained.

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
- **Live heteronuclear readout strip**: Displays predicted `19F`, `31P`, `11B`, and `29Si` chemical shifts (conditioned on the sketcher's active solvent), dynamic calibration scope note (single-env GNN vs multi-env/rule uncalibrated), and characteristic *J*-couplings interactively as the molecule is sketched or edited. *(Note: at narrow phone widths `< 640 px`, the compact phone layout omits the live heteronuclear shift readout strip; use a tablet or desktop viewport to view it.)*

---

## 6. Read-Only Sandboxed MCP Tools

Phase 35 adds **3 new read-only sandboxed MCP tools** to `nmr-core::mcp`, bringing the total to **34 tools (28 read-only)**:

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `elucidate_structure_loop` | `stdio` | `ReadOnly` | Run closed-loop `validate -> simulate -> score -> suggest-2D-experiment` CASE elucidation with pentavalent nitro normalization, rejected-candidate reporting, and Shannon mutual-information 2D recommendations |
| `predict_heteronucleus_shifts` | `stdio` | `ReadOnly` | Predict `19F`, `31P`, `11B`, or `29Si` chemical shifts, characteristic *J*-couplings, and Student-t5 calibrated `±σ` uncertainties via embedded `NMRexp` GNN v1 ensembles (with optional `solvent` and honest `literature-rule-v1` fallback; external bundle loading is CLI-only via `ferric heteronuclei`) |
| `conformer_dp4_score` | `stdio` | `ReadOnly` | Compute Boltzmann-averaged 3D conformer shifts (ring currents with self-bonded H exclusion, McConnell anisotropy, smooth $C^1$ Grant–Cheney taper) and `DP4` / `DP4+` stereoisomer posterior probabilities |
| `generate_structures` | `stdio` | `ReadOnly` | Generate constitutional isomers from a molecular formula and optional DEPT/HSQC/COSY/HMBC/fragment constraints (Stage 1 exhaustive, Stage 2 constraint propagation, Stage 3 Faulon 1996 guided SA; honest `status` and `violations_are_upper_bounds`) |

## 7. Pure-Rust 3D Conformer Generator (`nmr-core::chem_analyt::conformer_gen`)

`generate_conformers` and `generate_conformers_from_smiles` generate deduplicated, stereochemistry-checked 3D conformer ensembles in pure deterministic `f64` Rust (`wasm32`-clean, zero external binaries):

- **Algorithm**: Distance-geometry triangle bounds smoothing and 4D metric-matrix embedding with chiral signed-volume constraints (Crippen & Havel 1988; Blaney & Dixon 1994), torsion-informed initialization (Riniker & Landrum 2015 concepts), UFF-inspired analytic force-field L-BFGS minimization (Rappé et al. 1992), and closed-form 4×4 quaternion Kabsch heavy-atom RMSD alignment and pruning (Horn 1987).
- **Defaults & safety bounds**: Deterministic `SplitMix64` PRNG (`seed = 42`), `n_conformers = 8`, `max_attempts = 24`, `rmsd_threshold_a = 0.35 Å`, `energy_window_kcal_mol = 5.0 kcal/mol`, `max_ff_iters = 600`, `temperature_k = 298.15 K`. Capped at `MAX_CONFORMER_GEN_ATOMS = 256` explicit atoms and `MAX_CONFORMER_GEN_COUNT = 64` retained conformers.
- **Export & Boltzmann summary**: Formats multi-conformer `SDF` (`conformer_to_sdf_block`) and multi-frame `XYZ` (`conformer_to_xyz`) strings, reporting lowest energy (`kcal/mol`) and Kish effective sample size $N_{\text{eff}} = 1 / \sum_i w_i^2$ at `298.15 K`.
- **Entry points across surfaces**:
  - **GUI (`ferric-gui`)**: **Small molecule → File → Generate 3D Conformers (SDF/XYZ)** or **Inspector → 3D Conformers → Generate 3D Conformers (SDF/XYZ)** opens a conformer modal displaying conformer count, converged/pruned counts, lowest energy (`kcal/mol`), Boltzmann `N_eff`, format selector (`SDF`/`XYZ`), and one-click **Copy** / **Save** actions (native file write or browser Blob download on `wasm32`). *(Note: at narrow phone widths `< 640 px`, the compact phone layout omits the 3D conformer generator action; use a tablet or desktop viewport or the CLI/Python/MCP surfaces.)*
  - **CLI**: `ferric conformers` (see [Chapter 6](06-mcp-and-cli-reference.md) for CLI integration notes).
  - **Python (`ferric-nmr`)**: `generate_conformers` (see [Chapter 15](15-python-bindings.md)).
  - **MCP (`nmr-core::mcp`)**: `generate_3d_conformers` (see [Chapter 6](06-mcp-and-cli-reference.md)).
- **Known limits & geometry warnings**:
  - **Fused 3-ring cages**: Four-coordinate `sp3` centers belonging to two or more 3-membered rings that share a bond (`bicyclo[1.1.0]butane`, `azabicyclobutane`, `benzvalene`, `tetrahedrane`, `[1.1.1]propellane`) legitimately lie outside their neighbor tetrahedron, so barycentric containment and center-vector sign checks are waived only for those fused centers. Spiro[2.2] centers (`spiropentane`, `dispiro[2.0.2.1]heptane`) keep the strict checks and use `137°` inter-ring target angles. *Known limit:* impossible *trans*-bridgehead `bicyclo[1.1.0]butane` input stereoisomers are not currently rejected.
  - **Congested polycyclic natural products**: On rare highly congested polycycles (e.g., ryanodine, delphinine, α-copaene), stereochemistry is preserved but a non-cage `sp3` carbon may retain a distorted bond angle (`> 150°`, sometimes `165–178°`). FERRIC emits an explicit warning (1-based atom number, advising relaxation with another force field or QM before use) in `ferric conformers` (stderr and JSON `warnings`), Python `generate_conformers` (`UserWarning` and `warnings`), MCP `generate_3d_conformers` (`warnings`), and the GUI conformers modal whenever any non-3-ring `sp3` angle exceeds `150°`.

---

## 8. Per-Atom Unfamiliar-Chemistry Check (`nmr-core::chem_analyt::familiarity`)

Heteronuclear (`19F`, `31P`, `11B`, and `29Si`) chemical-shift predictions run a lightweight, strictly per-atom familiarity check backed by the compact `FAMV0001` table `crates/nmr-core/data/nmr_familiarity_v1.bin` (`6,718` bytes, `~6.6 KiB`). On zero-leakage `dev_unseen_v2`, neither local support nor ensemble disagreement beat chance for `1H`/`13C`, so **no familiarity check is provided for `1H`/`13C`** (disabled to avoid false positives on everyday molecules); `11B` is likewise not widened (`99.15%` raw `2σ` on the development split). On held-out single-site `val_*.jsonl` (`len(preds) == 1`; note `val_*.jsonl` was used for early stopping, so figures remain slightly optimistic): **`19F`** (`n = 4,880`, `0.90%` flagged, MAE `3.33` / `18.46 ppm`, `2.5×` widening moves flagged `2σ` from `63.6% → 95.5%` on `44` atoms, catching extreme outliers like `CH3F`, `Selectfluor`, and `DAST`, **but missing most large errors: `10/97` of the worst 2%**), **`31P`** (`n = 2,713`, `8.22%` flagged, MAE `1.25` / `14.32 ppm`, `2.0×` widening moves flagged `2σ` from `78.5% → 92.4%` on `223` sites, catching **`47/54`** of the worst 2%), and **`29Si`** (`insufficient_data` notice only):

- **Strictly per-atom & rule-free**: Computes Kekulé- and atom-order-invariant `(r0, r1, r2)` local bond-environment hashes (Bremser 1978; Rogers & Hahn 2010) and looks up development-set support counts (plus optional ensemble epistemic disagreement thresholds, Lakshminarayanan et al. 2017). An unusual substituent on one side of a molecule never flags ordinary atoms elsewhere on the same molecule.
- **Never alters predicted shifts**: `shift_ppm` is preserved bit-for-bit. For unfamiliar atoms, uncertainty (`sd_ppm`) is widened by `sigma_multiplier` (capped at the per-nucleus `max_sigma_ppm`) and paired with a plain-English warning naming the atom, nucleus, and reason.
- **Honest calibration gating**: Unfamiliar atoms, nuclei flagged `insufficient_data`, and supported heteronuclei (`19F`/`31P`/`29Si`) missing a loaded familiarity table are **never** labeled `"calibrated"`. `assess_hetero_calibration` returns `(false, NMREXP_UNFAMILIAR_UNCERTAINTY_LABEL)` or `(false, NMREXP_FAMILIARITY_UNAVAILABLE_LABEL)`, and `assess_hetero_calibration_with_warning` emits the full per-atom warning list.
- **Zero WASM boot bloat (lazy-loaded on `wasm32`)**: Native builds embed `nmr_familiarity_v1.bin` under the `embedded-models` feature. Browser `wasm32` builds omit it from the initial `.wasm` binary and fetch `./models/nmr_familiarity_v1.bin` on demand via `WebModelKey::Familiarity` with SHA-256 verification against `./models/manifest.json`. Until loaded, `embedded_familiarity_table()` returns `None` cleanly with zero crashes and heteronuclear outputs report `"Check unavailable"` / uncalibrated.
- **GUI surfacing**:
  - **Small molecule → 1D NMR panel**: No familiarity check is provided for `1H`/`13C` (disabled because neither support nor ensemble disagreement beat chance on `dev_unseen_v2`).
  - **2D Sketcher heteronuclear readout strip**: Uses `assess_hetero_calibration_with_warning`, switching the border/header to amber whenever uncalibrated (including unfamiliar sites, `insufficient_data`, or missing familiarity table) and annotating flagged sites inline.
  - **Elucidation → Heteronuclei table**: Adds a **`Status`** column distinguishing `Familiar` sites, `Unfamiliar (×N.N σ)` sites with reasons, `Low dev data (uncal.)` (`insufficient_data`) nuclei, and **`Check unavailable`** (amber) when the familiarity table is not loaded (`19F`/`31P`/`29Si`).

See [Chapter 6: MCP Integration, CLI & Keyboard Reference](06-mcp-and-cli-reference.md) for full `stdio` and loopback HTTP bridge configuration.

---

## 9. De Novo Constitutional Structure Generator (`nmr-core::chem_analyt::structure_gen`, Phase 39)

FERRIC provides a clean-room three-stage constitutional structure generator derived from peer-reviewed literature (Faulon 1996; McKay 1981 / McKay & Piperno 2014; Nuzillard & Massiot 1991; Elyashberg et al. 2012; zero RDKit/GPL/proprietary source):

- **Stage 1 (exhaustive orderly canonical multigraph generator):** exact neutral standard-valence (`C=4, N=3, O=2, S=2, P=3, F/Cl/Br/I=1, Si=4, B=3, H=1`) enumeration with exact McKay canonical labeling over aromatic-normalized bond orders (merging Kekulé resonance forms while preserving strained bicyclic 3/4-ring isomers).
- **Stage 2 (during-generation constraint propagation):** applies DEPT/edited-HSQC carbon types, H-count ranges, HSQC (1-bond), COSY (heavy-atom distance `0..=1`, `0..=2` with `allow_long_range`), HMBC (heavy-atom distance `1..=2`, `1..=3` with `allow_long_range`), ambiguous candidate sets, exchangeable `OH`/`NH`/`SH` bypass, and required/forbidden fragments incrementally during search. Default violation budgets: `max_hmbc_violations = 1`, `max_cosy_violations = 0`.
- **Stage 3 (guided simulated annealing, `structure_gen_guided.rs`):** auto-selected above the exhaustive cap (`> 8` heavy atoms) or when Stage 2 truncates. Uses deterministic SplitMix64-seeded degree-preserving 2-opt edge displacements, NMR violation-repair moves, open-heteroatom degree shifts, and a bounded quality-evicting pool ordered by `(total_violations, hmbc_violations, cosy_violations, strain)`.
- **Honest completeness reporting:** every run returns `status` (`Exhaustive`, `SearchBudgetCompleted`, `StoppedAtCandidateLimit`, `StoppedAtTimeLimit`, `StoppedAtNodeLimit`, or `Cancelled`), `violations_are_upper_bounds` (`true` whenever non-exhaustive with active correlations), and explicit `warnings` (including when `exclude_strained_cages` is enabled, above `40` heavy atoms to set runtime expectations, or when `max_time_ms` is a no-op on `wasm32-unknown-unknown`). Formulas are capped at `MAX_FORMULA_HEAVY_ATOMS = 200` and `MAX_FORMULA_H_ATOMS = 800`.
- **Shared interactive defaults & truncation warnings:** all five public surfaces — standalone `ferric generate`, `ferric elucidate --generate`, Python `generate_structures`, MCP `generate_structures`, and the GUI De Novo Generator — share the same default candidate limit: **`max_candidates = 500`** (with `max_nodes = 500_000` on `elucidate --generate`/MCP/GUI and an interactive `max_time_ms = 5_000` wall-clock guard on MCP RPC calls; `max_candidates = 0` is rejected on CLI, MCP, and Python). Whenever a search stops at `max_nodes`, `max_time_ms`, or `max_candidates`, an explicit warning is displayed (`WARNING (cap): ...` on CLI right next to the ranking / output header, `truncation_warning` on CLI JSON / Python / MCP, and the amber banner in GUI). When `--generate` produces more than `500` isomers, **all** generated structures are scored by actual Phase 38 NMR evidence before capping to `500`, so raising `--gen-max-candidates` from `500` to `5000` never drops a better-fitting isomer behind an earlier canonical-key label. Within the `512`-candidate `elucidate --generate` ranking pool, **user-supplied candidates are prioritized ahead of generated candidates** (deduplicated by canonical SMILES); if user-supplied inputs themselves exceed `512`, `supplied_dropped` is reported in JSON and an explicit `WARNING (cap):` is emitted in both text output and `generation.warnings[]`.
- **Measured unseen 12-molecule benchmark (honest `1× 4J` recovery & `none_of_these_fit`):** evaluated end-to-end through `ferric elucidate --generate` on 12 unseen molecules (3 each at 10–13 heavy atoms; **`real_1d_data=true`, `real_2d_data=false`, `simulated_2d_peaks=true`, `open_hetero_h=true`** with carbon multiplicities exact and heteroatom O/N/S H counts open). Settings: `seed=42`, `max_nodes=500000`, `max_hmbc_violations=1`, `max_cosy_violations=0`, `restarts=64`, `steps=6000`:

  | Regime | `--gen-max-candidates 500` Top-1 | `5000` Top-1 | `none_of_these_fit` on miss (`500` / `5000`) | Silent wrong (`500` / `5000`) | Mean runtime (`500` / `5000`) |
  |---|---:|---:|---:|---:|---:|
  | `perfect` (noise-free 2D) | **11/12** | **11/12** | 1/1 / 1/1 | 0 / 0 | 7.4 s / 40.5 s |
  | `missing_25pct` (25% HMBC/COSY dropped) | **9/12** | **9/12** | 3/3 / 3/3 | 0 / 0 | 5.9 s / 45.9 s |
  | `missing_25pct_plus_4j` (+ 1 spurious `4J` HMBC, budget 1) | **1/12** | **6/12** | 11/11 / 5/6 | 0 / 1 | 8.1 s / 43.7 s |
  | `ambiguous_2atom` (2-atom candidate sets on ~25% of peaks) | **11/12** | **11/12** | 1/1 / 1/1 | 0 / 0 | 8.4 s / 39.5 s |

  **Dominant failure mode:** a spurious long-range (`4J`) HMBC correlation is the dominant failure mode in real aromatic compounds — at `max_candidates=500`, zero-violation decoys can fill the candidate pool before the `1`-violation true structure is retained (raising the cap to `5000` improves `missing_25pct_plus_4j` from `1/12` to `6/12`, while generation-level `1× 4J` recovery at cap `5000` reached `8/12` with full peaks and `6/12` with 25% missing). When the true structure is missed, FERRIC explicitly flags **`none_of_these_fit = true`** rather than guessing silently (`0/48` silent wrong answers at cap `500`, `1/48` at cap `5000`, and `0/72` in independent R5 review with planted `4J` peaks).
- **Entry points across surfaces:**
  - **CLI**: `ferric generate --formula <FORMULA> [--constraints <file.json>] [--mode auto|exhaustive|guided] [--seed <u64>] [--max-candidates <N>] [--max-nodes <N>] [--max-time-ms <N>] [--max-hmbc-violations <N>] [--max-cosy-violations <N>] [--restarts <N>] [--steps <N>] [--exclude-strained-cages] [--json] [-o <out>]`, plus `ferric elucidate --generate` (`--gen-max-candidates` [default `500`], `--gen-max-nodes` [default `500000`], `--gen-max-time-ms`, `--gen-seed`, `--exclude-strained-cages`).
  - **Python (`ferric-nmr`)**: `generate_structures` (see [Chapter 15](15-python-bindings.md)).
  - **MCP (`nmr-core::mcp`)**: `generate_structures` (read-only, zero host paths; defaults `max_candidates=500`, `max_nodes=500000`, `max_time_ms=5000`; returns `truncation_warning` when a cap is hit).
  - **GUI (`ferric-gui`)**: **Elucidation → 4. De Novo Generator** tab with adaptive intra-restart step slicing (keeps frames responsive even for `C20`–`C60+`), live progress bar/cancel, 2D structure thumbnails, and one-click handoff to Tab 1 (where ranking is also frame-sliced with a live progress bar, cancel returning partial results, compact scrollable candidate list, and truncation banners directly next to the ranking).
