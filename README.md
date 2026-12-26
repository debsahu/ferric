<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/ferric-logo-dark.svg">
    <img src="docs/assets/brand/ferric-logo-light.svg" alt="FERRIC: FID-to-structure Engine for Relaxation, Resonance assignment, Integration & Chemometrics" width="520">
  </picture>
</p>

# FERRIC

**F**ID-to-structure **E**ngine for **R**elaxation, **R**esonance assignment, **I**ntegration & **C**hemometrics: an open-source Rust + WebGPU workbench for automated protein NMR resonance assignment, spin dynamics, analytical 1D/qNMR, DOSY diffusion, untargeted metabolomics, 2D chemical depiction, and sandboxed AI copilot workflows.

[![Licence: MIT](https://img.shields.io/badge/licence-MIT%20%2B%20Apache--2.0-blue.svg)](THIRD_PARTY.md)
[![Rust + WebGPU](https://img.shields.io/badge/engine-Rust%20%2B%20wgpu-orange.svg)](docs/specs/00-architecture.md)
[![User Manual](https://img.shields.io/badge/docs-User%20Manual-0284c7.svg)](https://debsahu.github.io/ferric/)
[![Browser Demo](https://img.shields.io/badge/WebGPU-Live%20Demo-059669.svg)](https://debsahu.github.io/ferric/demo/)
[![Interactive Video Tours](https://img.shields.io/badge/tours-Interactive%20Cinema-B7410E.svg)](https://debsahu.github.io/ferric/tours/)

**FERRIC** (`ferric` CLI + `ferric-gui` desktop/WebAssembly workbench) processes raw time-domain FIDs (Bruker `ser`/`fid` + custom `pulprog`, Varian/Agilent, JEOL Delta, JCAMP-DX) and frequency-domain spectra (Bruker `pdata`, NMRPipe, Sparky `.ucsf`) end-to-end in pure clean-room Rust (`f64` reference algorithms) and cross-vendor WebGPU (`wgpu` WGSL compute & contour shaders).

> **Human-in-the-Loop Development & Acknowledgements:** FERRIC is developed with a human NMR scientist ([`@debsahu`](https://github.com/debsahu)) in the loop throughout the entire process, owning the scientific specifications, spin-physics and scoring rules, benchmark validation, and release governance. Development was supported by compute credits generously given by Google under [**Google Gemini for Science**](https://ai.google/gemini-for-science/), and [`@debsahu`](https://github.com/debsahu)'s personal Claude ([Anthropic](https://www.anthropic.com/)) was used for independent code and scientific review.

## Deterministic Scientific Showcase

Every panel below is generated deterministically (`seed = 42`, zero external plotting libraries) directly from `nmr-core` forward models and solvers via `ferric export-fig --out-dir docs/assets`:

| Macromolecular Assignment & 3D Walk | Dynamics, 1D/qNMR, DOSY, Metabolomics, Exchange & Small Molecules |
| :---: | :---: |
| ![2D 1H-15N HSQC contour overlay](docs/assets/01_hsqc_contour_overlay.svg)<br>**1. 2D `1H-15N` HSQC Contours & `evo-graph` Roots**: Positive/aliased-negative marching-squares contours, F1/F2 skylines, and assigned Ubiquitin spin systems. | ![3D HNCACB sequential strip walk](docs/assets/02_sequential_strip_walk.svg)<br>**2. 3D `HNCACB` Sequential Strip Walk (`Phe4 -> Gly10`)**: Intra-residue `i` and sequential `i-1` `CA`/`CB` slices with `Thr7` `CB > CA` phase inversion and `Gly10` `CB` null. |
| ![Ubiquitin 1UBQ Lipari-Szabo S2 putty](docs/assets/03_pdb_s2_dynamics_putty.svg)<br>**3. `1UBQ` Lipari-Szabo `S^2` Putty & NOEs**: Dual-field `M1-M5` Model-Free order-parameter ribbon (`Gly76` flexible tail + `Ile23` `R_ex`) and long-range NOE restraints *(synthetic showcase)*. | ![1D multiplet J-tree, stack & qNMR](docs/assets/04_nmr1d_multiplet_stack.svg)<br>**4. Analytical 1D `J`-Tree, Kinetics Stack & `qNMR`**: Recursive Hoye `ddd` splitting tree, 5-timepoint arrayed stack, and GUM internal-standard purity *(synthetic showcase)*. |
| ![2D DOSY diffusion map](docs/assets/05_dosy_2d_diffusion_map.svg)<br>**5. Pseudo-2D `DOSY` Diffusion Map (`BPP-LED`)**: Discrete `K = 1..2` Stejskal-Tanner `BIC` mixture separation (`Maleate`, `Raffinose`, `Lysozyme`) and Stokes-Einstein `MW` *(synthetic showcase)*. | ![1D metabolomics PCA, OPLS-DA & STOCSY](docs/assets/06_metabolomics_oplsda_stocsy.svg)<br>**6. 1D Metabolomics (`PCA`, `OPLS-DA` & `STOCSY`)**: Adaptive intelligent bucketing, `95%` Hotelling `T^2` ellipse, Wiklund S-plot, and `L-Lactate` driver trace *(synthetic showcase)*. |
| ![CEST, CPMG & CSP exchange kinetics](docs/assets/07_cest_cpmg_csp_exchange.svg)<br>**7. Chemical Exchange (`CEST`, `CPMG` & `CSP` `Kd`)**: Higham `[6/6]` Padé 2-state `CEST` dip, dual-field Baldwin `CPMG` dispersion, and quadratic tight-binding `Kd` *(synthetic showcase)*. | ![2D structure & shift link](docs/assets/08_chem_structure_link.svg)<br>**8. 2D Chemical Structure Studio & `1H`/`13C` Link**: ACS-styled `(S)`-Ibuprofen depiction with CIP stereochemical perception and `FERRIC_NMRGNN_V2 + HOSE` / additivity shift table. |

## 30-Second Quickstart

Requires a stable Rust toolchain (`rustup`, Rust 1.80+) and a Vulkan, Metal, or DX12 GPU (falls back cleanly to multi-threaded `rayon` CPU `f64` everywhere).

### 1. Interactive Desktop Workbench (`ferric-gui`) & Prebuilt Packages

**RHEL 9 / AlmaLinux 9 / Rocky 9 / Fedora NMR Workstations (Bruker & Varian + NVIDIA GPU):**

```bash
# Official GPG-signed DNF/YUM RPM repository (x86_64 Desktop + CLI, glibc <= 2.34; plus 32-bit i386/i686 static CLI)
sudo curl -fsSL https://debsahu.github.io/ferric-rpm/ferric.repo -o /etc/yum.repos.d/ferric.repo
sudo dnf install -y ferric
ferric --version
ferric-gui
```

- **Automatic updates & GPG verification:** Upgrade anytime with `sudo dnf upgrade ferric`. Both packages (`gpgcheck=1`) and repo metadata (`repo_gpgcheck=1`) are signed with [`RPM-GPG-KEY-ferric`](https://debsahu.github.io/ferric-rpm/RPM-GPG-KEY-ferric) (RSA-4096 / SHA-256 fingerprint `A484 B4E4 D0D7 6A41 91DD 6228 8E1B 8E3E EAF5 655B`); browse indexed packages at [**debsahu.github.io/ferric-rpm**](https://debsahu.github.io/ferric-rpm/).
- Verified on RHEL 9.8 with NVIDIA proprietary Vulkan drivers (`wgpu` automatically selects the discrete NVIDIA GPU for `ferric-gui` and `--engine gpu`).
- On minimal or headless RHEL 9 installs without desktop X11/Vulkan libraries, install GUI runtime dependencies with: `sudo dnf install -y libxkbcommon libX11 vulkan-loader mesa-vulkan-drivers`.
- **Air-gapped / no-`sudo` fallbacks:** For offline workstations, download [`ferric-v0.24.0-linux-x86_64.rpm`](https://github.com/debsahu/ferric/releases) + `SHA256SUMS.txt` directly; without `sudo`, extract `ferric-v0.24.0-linux-x86_64.tar.gz` and run `./install-desktop.sh --prefix "$HOME/.local"` (see the [User Manual](https://debsahu.github.io/ferric/)).

Install via **Homebrew** (macOS Apple Silicon / Intel & Linux `x86_64`):

```bash
brew tap debsahu/tap
brew install ferric        # CLI (macOS arm64/x86_64 + Linux x86_64)
brew install --cask ferric # FERRIC.app GUI + CLI (macOS arm64/x86_64)
```

Or download pre-built packages directly from [**GitHub Releases**](https://github.com/debsahu/ferric/releases):
- **macOS**: Apple Silicon (`macos-arm64`) and Intel (`macos-x86_64`) `.dmg` (`FERRIC.app`) & `.tar.gz`. Because `FERRIC.app` is ad-hoc signed (not Apple-notarized), if Gatekeeper blocks first launch after installing via Homebrew Cask or dragging into `/Applications`, run once:
  ```bash
  xattr -dr com.apple.quarantine /Applications/FERRIC.app
  ```
  *(Or click **Open Anyway** in **System Settings → Privacy & Security**.)*
- **Linux `x86_64` (RHEL 9 / AlmaLinux 9 / Rocky 9 / Ubuntu / Debian, `glibc <= 2.34`)**: `.rpm`, `.deb`, & `.tar.gz`
- **Linux `i686` (32-bit static musl CLI)**: `.rpm`, `.deb`, & `.tar.gz`
- **Windows `x86_64`**: `.zip` (`ferric-gui.exe` + `ferric.exe`)

Or install directly with **Cargo** (from Git) or build from a local clone:

```bash
# Install the ferric CLI (and optionally ferric-gui) directly via Cargo
cargo install --git https://github.com/debsahu/ferric.git --tag v0.24.0 nmr-cli
cargo install --git https://github.com/debsahu/ferric.git --tag v0.24.0 nmr-gui

# Or run from a local checkout
cargo run --release -p nmr-gui --bin ferric-gui
```

Drag and drop any Bruker experiment directory (`ser`/`fid` or `pdata/1`), NMRPipe file, `.ucsf` spectrum, `.jdx`, NMR-STAR `.str`, or NMR Exchange Format (`.nef`) project onto the canvas, or launch the mobile/tablet-responsive, zero-install [**Live WebGPU Browser Demo**](https://debsahu.github.io/ferric/demo/) (local build: `bash scripts/build_web_demo.sh`).

### 2. Automated Command-Line Workflows (`ferric`)

*(The `nmrassign` compatibility alias from `v0.14.x` was removed in `v0.15.0`; use `ferric`.)*

```bash
# End-to-end raw-FID processing -> peak picking -> evo-graph assignment -> NEF v1.1 + HTML QC report
cargo run --release -p nmr-cli --bin ferric -- pipeline \
  --seq ubiquitin.fasta --fid-hsqc ./10_hsqc --fid-triple HNCACB=./20_hncacb \
  --fid-triple CBCACONH=./21_cbcaconh --out-dir ./ubq_out --engine auto

# Analytical 1D processing, multiplet J-tree extraction, pseudo-2D DOSY, and 1D metabolomics demos
cargo run --release -p nmr-cli --bin ferric -- nmr1d process --in ./1d_fid --out proc_1d.tsv --auto-phase
cargo run --release -p nmr-cli --bin ferric -- dosy fit --demo --criterion bic -o dosy_fit.json
cargo run --release -p nmr-cli --bin ferric -- metabolomics oplsda --demo -o metab_study.json

# Deterministically regenerate all 8 publication SVG figures in docs/assets/
cargo run --release -p nmr-cli --bin ferric -- export-fig --out-dir docs/assets --panel all
```

### 3. AI Assistant Copilot (`MCP` JSON-RPC 2.0 Server)

Expose 12 workspace-sandboxed core MCP tools (`inspect_nmr_directory`, `read_nmrstar_summary`, `read_peak_list_summary`, `evaluate_dataset_qc`, `predict_homolog_free_torsions` under `<= 25%` sequence-identity firewall, `fit_relaxation_or_exchange`, `track_csp_titration`, `analyze_nmr1d_spectrum`, `fit_dosy_diffusion`, `run_metabolomics_chemometrics`, plus `--mode read-write` `write_curated_peak_tsv` / `export_nmrstar_shifts`), 5 guided spectroscopist prompts, and live `ferric-gui` loopback bridge tools (`256`-step undo + viewport PNG capture) to AI research clients:

```bash
# Emit ready-to-paste client configuration JSON (antigravity, claude-desktop, cursor, generic)
ferric mcp-config --client antigravity --root ./ubq_out --mode read-only

# Launch sandboxed stdio MCP server directly (default --mode read-only forbids disk writes)
ferric mcp --transport stdio --root ./ubq_out --mode read-only
```

## Benchmark & Scientific Validation Summary

All macromolecular assignment solvers (`evo-graph` default, `standard` parallel-tempering SA, and opt-in `bayes-sa` Joint Bayesian Factor-Graph RJ-MCMC) are regression-gated across 5 deterministic seeds (`0..4`; `HC-Prec` = precision among assignments with calibrated confidence `>= 0.80`):

| Dataset & Regime | `evo-graph` (`CPU f64`) | `standard` (`CPU f64`) | `standard` (`WebGPU f32`) | `bayes-sa` (`CPU f64` / `WebGPU f32`, opt-in) |
| :--- | :--- | :--- | :--- | :--- |
| **Ubiquitin `--realistic`** (`5`-exp Bruker physics, `5` seeds) | **98.4% acc** / 90.8% rec<br>**98.4%** (`310/315`) HC-prec | **90.0% acc** / 72.5% rec<br>**97.1%** (`170/175`) HC-prec | **88.4% acc** / 70.2% rec<br>**95.8%** (`181/189`) HC-prec | **97.1% / 96.7% acc**, 86.1% / 85.3% rec<br>**99.3%** (`268/270`) / **99.2%** (`263/265`) HC-prec |
| **`CISD3` (`BMRB 51439`)** (`900 MHz` raw Bruker, missing `HNCACB`, dev target, `5` seeds) | **64.38% acc** / 40.39% rec<br>**100.00%** (`59/59`) HC-prec | **62.50% acc** / 39.22% rec<br>**92.86%** (`52/56`) HC-prec | **58.75% acc** / 36.86% rec<br>**96.61%** (`57/59`) HC-prec | **65.25% / 78.07% acc**, 40.94% / 47.06% rec<br>**86.25%** (`69/80`) / **100.00%** (`60/60`) HC-prec |
| **Heldout `N=9` Real BMRB Raw-FID Cohort** (`5` seeds, `evo-graph`) | **79.1% macro** / **80.0% micro** (`2327/2907`) acc, **71.6%** macro rec, **95.6% macro** / **94.7% micro** (`1442/1522`) HC-prec | `--` | `--` | `--` |
| **Unseen Cold BMRB Cohorts** (`cold_p12` `7/7`, `cold_p13` `5/7`, `seen_p13_w2` `5/7`) | `66.88%` macro-acc on `seen_p13_w2`; unseen cold micro HC-prec **88.25%–95.30%** | `63.28%` macro-acc on `seen_p13_w2`; unseen cold micro HC-prec **89.14%–94.14%** | `61.63%` macro-acc on `seen_p13_w2`; unseen cold micro HC-prec **88.58%–96.31%** | `79.08% / 80.56%` macro-acc on `seen_p13_w2`; unseen cold micro HC-prec **86.18% / 88.03%** |

### Small-Molecule ${}^{1}\text{H}$/${}^{13}\text{C}$ Prediction (`FERRIC_NMRGNN_V2` `K=8` + `HOSE`, [Spec 22](docs/specs/22-small-molecule-nmr-prediction.md))

Shipped **`v0.22.2`** bundle (`7.49 MB` combined embedded assets = `5,429,070 B` `nmr_gnn_v2.bin` [`K=8`, `4x Arm2 + 4x CompactVN_r32`, `108`-dim features, int8 PTQ FP32 weights warm-started on `NMRShiftDB2` `CC0` + `NMRexp` `CC-BY-4.0` teacher Hungarian pseudo-labels, clean `M6` calibration] + `ONMR v2` HOSE + gold-only scaffold tables; SHA-256 `a7907981e6b31c1ee4391217b4162311d43a65b50bf4f8ea9437c7f9f18c4d80`). On `Holdout C` (`250` mols, `0` `InChIKey-14` overlap; 4,000-resample paired bootstrap): `gnn` `13C` `1.8465 → 1.8294 ppm` (`[-0.0253, -0.0086]`), `gnn` `1H` `0.1696 → 0.1657` (`[-0.0050, -0.0027]`), default `ensemble` `13C` `1.8717 → 1.8622` (`[-0.0210, +0.0047]`, not sig.), default `ensemble` `1H` `0.1706 → 0.1671` (`[-0.0047, -0.0024]`). See [Manual Ch. 5](docs/manual/05-nmr1d-multiplets-and-dosy.md) and [`THIRD_PARTY.md`](THIRD_PARTY.md) for full provenance, overlap accounting, and caveats.

*Historical `v0.19.0` baseline comparison (preserved for longitudinal reference):*

<!-- V0190-SYNC:BEGIN readme_small_mol_summary -->
Pure-Rust CPU (`4.73 ms/mol`, `27.89 MB` peak RSS, `4.62 MB` [`4.40 MiB`] embedded assets = `2,663,532 B` `nmr_gnn_v2.bin` + `1,952,954 B` `nmr_hose_v2.onmr`, zero external runtime libraries, atom- and bond-line order-invariant on `HEAD` `3db8a88` with `v0.19.0` Kekule caveat on conjugated macrocycles and `Se+`/`Te+` rings deferred to `v0.19.1`):

| Benchmark Cohort | Scope & Structure Counts | ${}^{13}\text{C}$ MAE / RMSE (ppm) | All-${}^{1}\text{H}$ MAE / RMSE (ppm) | `1H C-H` / `1H X-H` MAE & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`InChIKey-14` Full Test (`4,427` recs)** | **Previously viewed** (`y_median`); `3,224` `13C` / `1,569` `1H` `ik14` | **`1.0781 / 2.1536`** (**PASS** `<= 1.45/2.80`) | `0.1853 / 0.4223` (**MISS** `<= 0.18/0.30`; `T24.3` open) | `C-H 0.1464` / `X-H 0.8801` (`Additivity 13C`: `3.7827`, **PASS** point est. vs `<= 3.80`, CI `[3.7076, 3.8635]`; `T24.1` open) |
| **Murcko `Scaffold` Test (`4,393` recs)** | **Previously viewed**, `0 train/test, 0 train/val, 0 val/test` on R1 `scaffold_key` (`0 train/test, 2 train/val, 0 val/test` on R3 canonical keys), unshipped V2; `2,957` `13C` / `1,614` `1H` `ik14` | `1.3902 / 2.4308` | `0.2312 / 0.5103` | `C-H 0.1928` / `X-H 1.1280` (`Additivity 13C`: `3.9840`, **MISS** `<= 3.80`) |
| **`ZERO_LEAKAGE_SHARED_TEST` (`pre3D`, `1,528` `ik14`)** | **Previously viewed** (R2), unused in R3 tuning; shipped `ik14` + unshipped `scaffold` V2 (`1,169` `13C` / `572` `1H` `ik14`) | `1.2873 / 2.3177` *(vs `NMRNet` `1.2670 / 2.2939`)* | `0.2069 / 0.4363` *(vs `NMRNet` `0.2036 / 0.4139`)* | `C-H 0.1752` *(vs `0.1754`)*; `ik14` subset `1.1390 / 0.1785` vs `1.2231 / 0.1930`; `Scaffold` `1.4584 / 0.2376` vs `1.3102 / 0.2153` |
| **`ZERO_LEAKAGE_SHARED_TEST` (`regen3D`, `1,525` `ik14`)** | **Previously viewed**; RDKit 3D regenerated (`3` conformer fails, `1,166` `13C` / `572` `1H` `ik14`) | `1.2831 / 2.3096` *(vs `NMRNet` `1.2802 / 2.3253`)* | `0.2069 / 0.4363` *(vs `NMRNet` `0.2052 / 0.4180`)* | `C-H 0.1752` *(vs `0.1769`)*; `NMRNet` `regen3D` speed: RDKit `12.14 ms/mol` + MPS `4.18/4.47 ms/mol` (`1287.0 MB` RSS); `pre3D` MPS `3.40/4.08 ms/mol` (`1120.8 MB` RSS); `181.6 MiB` weights / `544.7 MiB` ckpt per nucleus |
| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`99` `ik14` / `101` mols, NMRNet comparison not overlap-free)** | **Previously viewed** (R2); `0` FERRIC overlap; `13/297` candidates (`8/99` scored, `5/40` org) in NMRNet train by `InChIKey-14` (`0` full InChIKey); `24` `13C` / `27` `1H` org | `1.4255 / 3.0995` org (**MISS** RMSE) / `2.3555 / 5.9081` all (**MISS**) *(vs `NMRNet` `1.2923` / `1.6127`, `13C` unchanged)* | `0.2831 / 0.5091` org (**MISS**) / `0.3161 / 0.5431` all (**MISS**) *(vs `NMRNet` `0.1669` / `0.1837`; post-hoc overlap-removed `22/719` org `0.2993/0.5345` vs `0.1770/0.3153`; `59/882` full+OM `0.3317/0.5665` vs `0.1945/0.3439`)* | Organic (`0` metals) misses `All-1H` (`C-H 0.2437` vs `0.1544`) and `Additivity 13C` (`4.0444`, **MISS**); overlap does not explain gap; `NMRNet` Zenodo `19142375` `fold=0` |
<!-- V0190-SYNC:END readme_small_mol_summary -->

### Scientific Scope & Calibration Candor

- **Backbone Confidence Calibration & Spent Cold Cohorts (`data/benchmark/real_manifest.tsv`, 40 BMRB entries)**: Isotonic/hierarchical confidence maps achieve `94.07%–95.62%` out-of-fold micro HC-precision (`pooled_ECE_10 = 0.0222–0.0369`) on the `26`-protein non-cold LOPO pool *(in-sample with respect to `min_bidir_aliphatic_frac` feature selection)*. Across three pre-registered single-shot unseen cold cohorts (the latest `cold_p13_w2`, `5/7` runnable raw-FID entries, relabeled **`seen_p13_w2`** in `real_manifest.tsv` immediately after unblinding so spent cohorts are never reused as unseen claims; `2` entries remain newly sealed), empirical micro HC-precision at `confidence >= 0.80` spans **`86.18%–96.31%`**, so `>= 0.80` confidence should be interpreted as an empirical `~86%–96%` range rather than a guaranteed `>= 94%` floor on arbitrary unseen proteins.
- **Torsion Angles & Residual Dipolar Couplings**: `ferric torsions` (`200`-entry BMRB/PDB database under `<= 25%` sequence-identity / `TM < 0.50` `HomologFirewall`) reaches `70.0%` `Good` (`541/773`) and `phi/psi` `CircMAE = 13.79°` (`3.70%` wrong basin; in-sample wrt hyperparameter tuning). On the cold single-medium RDC target `1KHM -> 1ZZK`, adding RDCs improves NOE-only backbone RMSD on `5/5` seeds (`1.862–4.141 Å` CPU / `2.390–3.988 Å` WebGPU `lowE`), but the pre-registered single-shot holdout does **not** reach development-target accuracy (`0/5` seeds `< 1.80 Å`; `ByPeptidePlane Q_free < 0.55` on `3/5` CPU / `2/5` WebGPU seeds; `F8`).
- **Synthetic Forward-Model, Blind Empirical Scorecard, Protocol & Browser Validation Status (Phases 13–17)**: Spin relaxation & chemical exchange (`R1`/`R2`/hetNOE, Lipari–Szabo `S^2`, `CEST`/`DEST`, `CPMG`/`R1rho`, `CSP` `Kd`), analytical 1D (`Voigt` deconvolution, Hoye `J`-trees, `qNMR`), pseudo-2D `DOSY`, and 1D `Metabolomics` (`AIB`, `PQN`, `PCA`, `OPLS-DA`, `STOCSY`) modules are validated strictly on **synthetic forward-model self-consistency benchmarks** and make **no real-data accuracy claims**: across all `8` pre-registered Phase 17 blind single-shot empirical gates (`data/benchmark/p17_empirical_preregistration.json`, frozen `crates/` `02c6246a3cb2` & pre-download `bbc770a` adapters), the standing tally is **`0 PASS`, `5 FAIL` (`F10`, `F11`, `F14`, `F16`, `F17`), and `3 NOT_EVALUABLE` (`F13a`, `F13b`, `F13c`)**, with uncovered vendor/convention/scaling gaps tracked in `F28`–`F29`. `MCP` copilot (`F18`) and `wasm32` WebGPU browser compatibility (`F21`) are verified via automated protocol/headless tests plus single-host Apple Silicon smoke runs (`stdio`/loopback HTTP & headless `Chrome 157` `Metal`), while live multi-IDE (`Antigravity`/`Claude Desktop`/`Cursor` GUI), `D3D12`/`Vulkan`, `Safari`/`Firefox`, and physical mobile-device sessions remain `[ ]` open in [`TODO.md`](TODO.md) (`F10`, `F11`, `F13`, `F14`, `F16`–`F18`, `F21`, `F24`–`F29`).

## Documentation, Specifications & Live Demo

- **User Manual ([Hosted Site](https://debsahu.github.io/ferric/) · `docs/manual/`)**: [Overview](docs/manual/index.md) · [01 Quickstart & Workflows](docs/manual/01-quickstart-and-workflows.md) · [02 Custom `pulprog` & DSP](docs/manual/02-custom-pulprog-and-dsp.md) · [03 Solvers & Calibration](docs/manual/03-solvers-and-calibration.md) · [04 Dynamics & Exchange](docs/manual/04-dynamics-and-exchange.md) · [05 1D Multiplets, `qNMR` & `DOSY`](docs/manual/05-nmr1d-multiplets-and-dosy.md) · [06 `MCP` & CLI Reference](docs/manual/06-mcp-and-cli-reference.md) · [07 Clean-Room Provenance](docs/manual/07-clean-room-provenance.md) · [08 Metabolomics & Chemometrics](docs/manual/08-metabolomics-and-chemometrics.md) · [09 AlphaFold & Integrative NMR](docs/manual/09-alphafold-and-integrative-nmr.md) · [10 References & Acknowledgments](docs/manual/10-references-and-acknowledgments.md)
- **Technical Specifications, References & Live Demo**: [Crossref-Verified Bibliography (`REFERENCES.md`)](REFERENCES.md) · [Architecture & Specs (`docs/specs/`)](docs/specs/) · [**Interactive Video Tours**](https://debsahu.github.io/ferric/tours/) · [**Live WebGPU Browser Demo**](https://debsahu.github.io/ferric/demo/) ([source](docs/demo/)) · [Dataset Provenance (`data/benchmark/PROVENANCE.md`)](data/benchmark/PROVENANCE.md) · [Roadmap & Open Validation Gates (`TODO.md`)](TODO.md)

## Clean-Room Provenance & Licence

FERRIC's biomolecular NMR assignment, DSP, QM fitting, and GNN engines are clean-room implementations derived from peer-reviewed literature and public standards (NMR-STAR v3, NEF v1.1, JCAMP-DX), with zero code, parameters, or macros from proprietary, academic-only, GPL, or AGPL NMR packages.

Released under the **MIT Licence** (100% clean-room Rust codebase as of `v0.20.3`), incorporating **Public Domain** BMRB reference statistics and fixtures (`free access; citation requested`, hosted at UConn Health `© UConn Health`), and **CC0 1.0** wwPDB reference structures and topologies. Full dependency and data attribution is audited in [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`data/benchmark/PROVENANCE.md`](data/benchmark/PROVENANCE.md).
