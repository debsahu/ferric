# Chapter 6: MCP Integration, CLI & Keyboard Reference

This chapter serves as the complete reference for the `ferric` command-line interface, the clean-room **Model Context Protocol (`MCP`)** server and authenticated desktop workbench bridge (`nmr-core::mcp`, `nmr-gui::mcp_bridge`), and interactive keyboard accelerators (`nmr-gui::keymap`).

> [!NOTE] Desktop & CLI Only (Hidden in In-Browser `wasm32` WebGPU Demo)
> The live `MCP` server (`ferric mcp`) and `Tools -> MCP Live Bridge...` loopback HTTP bridge require a native local socket (`127.0.0.1`) and are available exclusively in the **native desktop WebGPU app (`ferric-gui`)** and **`ferric` CLI** on macOS, Linux, and Windows. Because browser sandboxes do not allow web pages to bind local TCP ports, `MCP Live Bridge...` is intentionally hidden in the in-browser `wasm32` WebGPU demo (`debsahu.github.io/ferric/demo/`).

> [!TIP] Interactive Tour & HD Video (PROTOCOL SHOWCASE · `F18` Open)
> Inspect the interactive JSON-RPC 2.0 packet drawer and `ferric mcp` workflow in **[Module 08: Metabolomics, STOCSY & MCP](tours/08_metabolomics_mcp.html)** (`60 fps` live canvas + `1280×720` HD video; protocol showcase), or browse **[All 8 Module Tours](tours/index.html)**.

---

## `ferric` CLI Subcommand Reference

Every `ferric` subcommand (the deprecated `v0.14.x` `nmrassign` compatibility alias was removed in `v0.15.0`) runs deterministically on macOS, Linux, and Windows (`--version` / `-V` prints the semantic version and embedded short Git SHA). Engine flags accept `--engine gpu` (WebGPU: Metal/Vulkan/DX12), `--engine cpu` (`f64` multi-threaded CPU), or `--engine auto` (hardware WebGPU with graceful CPU fallback).

### Summary of Subcommands

| Category | Subcommand | Primary Function |
| :--- | :--- | :--- |
| **Discovery & DSP** | `inspect` | Scan spectrometer folders or `.tar`/`.tgz`/`.zip` archives (`< 50 ms`) and classify experiments & regimes |
| **Discovery & DSP** | `process` | Deterministic 2D/3D Bruker/Varian FID processing, `IST`/`FISTA` NUS reconstruction & `processing_recipe.json` export |
| **Peak Picking** | `pick` | Classical MAD/parabolic or 2D/3D separable CNN (`--method neural`) peak picking + Pass-2 `StripBank3D` weak-peak rescue |
| **Assignment** | `assign` | Sequence-only backbone assignment (`globular`, `idp-13c`, `paramagnetic`) across `evo-graph`, `standard`, and opt-in `bayes-sa`, plus opt-in `--af-structure` 3D priors |
| **Assignment** | `sidechain` | Joint aliphatic, aromatic (`--aromatic --ph`), and Bayesian stereospecific prochiral (`--stereospec`) assignment |
| **Assignment** | `methyl` | Supramolecular `13C`-Methyl TROSY (`ILVMAT`, `ILV-proS`/`proR`) structure-based GPU contact-graph assignment |
| **Ensemble & Structure** | `propensity` | IDP Secondary Structure Propensity (`SSP`) and 4-state (`alpha`, `beta`, `PPII`, `coil`) HMM populations |
| **Ensemble & Structure** | `torsions` | Strictly post-assignment 3/9-mer `(phi, psi[, chi1])` prediction under the 4-layer `HomologFirewall` |
| **Ensemble & Structure** | `af-validate` | Guarded `mmCIF`/`PAE` ingestion, Kabsch–Sander `8 -> 4`-state secondary structure, and `pLDDT` vs `RCI-S²`/$S^2$ concordance |
| **Ensemble & Structure** | `predict-shifts` | Firewalled (`<= 25%` seq-id, `TM < 0.50`) 3D coordinates to backbone & `ILVMAT` methyl chemical-shift predictor |
| **Ensemble & Structure** | `structure` | 7-cycle NOESY + torsion + multi-medium `RDC` folding, plus `--pae-domains` rigid-domain `RDC`/`PCS`/`PRE` docking |
| **Ensemble & Structure** | `cofold` | `CSP`/`PRE`-guided `AlphaFold 3` JSON & `Boltz-2` YAML restraint export (`export`) and multi-pose complex re-scoring (`score`) |
| **Interchange & Reports** | `pipeline` | End-to-end single-command workflow (`FIDs/spectra/peaks + seq -> shifts.str + result.nef + report.html`) |
| **Interchange & Reports** | `report` | Standalone `HTML+SVG` quality report (`CSI`, strip ladders, Ramachandran, `RDC` $Q$/$Q_{\text{free}}$, IDP propensities) |
| **Interchange & Reports** | `export-fig` | Deterministic publication-ready SVG figure showcase generator across all 8 workbench modalities |
| **Interchange & Reports** | `nef-import` / `nef-export` | Lossless conversion between `NEF v1.1` (`.nef`), `NMR-STAR v3.2` (`.str`), and 7-column Peak `TSV` |
| **Interchange & Reports** | `xeasy-import` / `xeasy-export` | Clean-room XEASY/CARA `.prot` chemical-shift and 2D/3D/4D `.peaks` round-trip with `NMR-STAR v3`, `NEF v1.1`, and Peak `TSV` |
| **Dynamics & Exchange** | `relax` / `modelfree` / `cest` / `cpmg` / `exchange-state` / `csp` | Batched GPU $R_1$/$R_2$/hetNOE, Lipari–Szabo `M1`–`M5` $S^2$, Bloch–McConnell `CEST`, Baldwin `CPMG`, Bayesian `BIC` excited-state classifier, and tight-binding `CSP` $K_d$ |
| **1D, DOSY & Chemometrics** | `nmr1d` / `dosy` / `metabolomics` / `reaction` / `chem` / `generate` | Analytical 1D (`process`/`multiplet`/`qnmr`/`qm-fit`/`dossier`), pseudo-2D `DOSY` (`fit`/`ilt`/`mw`), untargeted 1D `metabolomics` (`bin`/`pca`/`oplsda`/`stocsy`), time-resolved `reaction` (`drift`/`fit`/`mcr`/`vtna`/`eyring`), 2D structure + `GNN`/`HOSE` shift prediction, and de novo constitutional isomer generation (`generate`) |
| **Services & AI** | `dag` / `serve` / `mcp` / `mcp-config` | Content-addressed `ferric-dag-v1` workflow compiler/runner/cache cleaner (`dag`), self-hosted loopback REST job dashboard (`serve`), and sandboxed JSON-RPC 2.0 `MCP` server & client config generator |
| **Benchmarks & Data** | `fetch-bmrb` / `priors` / `simulate` / `score` / `benchmark` / `benchmark-suite` / `real-benchmark` / `e2e-benchmark` | Rate-limited Public Domain BMRB archive downloader, prior builder, volumetric physics simulator, permutation-invariant scorer, and CI benchmark suites |

### Core Subcommand Syntax & Examples

#### 1. `inspect`, `process` & `pick`

```bash
# Classify all nested Bruker / Varian experiments as human-readable table or JSON
ferric inspect ./data/study_dir [--json]

# Process uniform or NUS 2D/3D raw FIDs into .ft2 / .ft3 or Bruker pdata
ferric process \
  --in ./data/study_dir/3 \
  --out ./out/hncacb.ft3 \
  --exp HNCACB \
  [--recipe custom_recipe.json] [--crop-h 5.5:11.5] [--no-crop] \
  [--lp] [--auto-phase] [--phase-x 0:0] [--hilbert] [--nus-method fista|ist]

# Pick peaks from processed spectra OR directly from raw FID directories
ferric pick \
  --fid-hsqc ./data/study_dir/2 \
  --fid-triple HNCACB=./data/study_dir/3 \
  --fid-triple CBCACONH=./data/study_dir/4 \
  --method classical \
  --snr 5.0 \
  --out ./out/peaks.tsv
```

#### 2. `assign`, `sidechain`, `methyl` & `propensity`

```bash
# Multi-regime backbone assignment (globular | idp-13c | paramagnetic)
ferric assign \
  --peaks ./out/peaks.tsv \
  --seq ./data/protein.fasta \
  --out ./out/assigned \
  [--regime globular|idp-13c|paramagnetic] \
  [--solver evo-graph|standard|bayes-sa] \
  [--engine auto|gpu|cpu] [--runs 16] [--steps 1500] \
  [--locks "12:ALA15,27:SER42"] [--no-auto-ref] \
  [--nef-out ./out/session.nef] [--report-out ./out/report.html] [--json-out ./out/qc.json]

# Aliphatic, aromatic, and stereospecific prochiral sidechain assignment
ferric sidechain \
  --star ./out/assigned.str \
  --peaks ./out/sidechain_peaks.tsv \
  [--aromatic] [--ph 6.8] [--his-hmqc ./data/his.ft2] \
  [--hbcbgcdhd ./data/hd.ft2] [--hbcbgcdce ./data/he.ft2] \
  [--stereospec] [--j-couplings ./data/3j.tsv] [--intra-noes ./data/intra_noe.tsv] \
  --out ./out/all_atom.str

# Supramolecular 13C-Methyl TROSY contact-graph assignment
ferric methyl \
  --pdb ./data/template.pdb \
  --hmqc ./data/methyl_hmqc.ft2 \
  --noesy ./data/methyl_noesy_3d.ft3 \
  --labeling ILV-proS \
  --engine gpu \
  -o ./out/methyl_assigned.str

# IDP Secondary Structure Propensity (SSP + 4-state delta2D populations)
ferric propensity \
  --shifts ./out/idp_assigned.str \
  --temp-k 298.15 --ph 7.0 --format tsv \
  -o ./out/propensity.tsv
```

#### 3. `torsions`, `structure`, `report`, `nef-import` / `nef-export` & `pipeline`

```bash
# Post-assignment 3/9-mer torsion prediction (chi1 omitted unless --include-chi1)
ferric torsions \
  --shifts ./out/all_atom.str \
  -o ./out/torsions.tsv \
  [--include-chi1] [--exclude-pdb 1UBQ,1D3Z] [--exclude-bmrb 17769]

# 3D NOESY + torsion + multi-medium Saupe RDC folding (default 20% RdcFree holdout)
ferric structure \
  --star ./out/all_atom.str \
  --noesy-peaks ./data/noesy_3d.tsv \
  --rdc ./data/rdcs.tsv \
  --torsion-db \
  --rdc-weight 0.75 --rdc-free-frac 0.20 \
  --conformers 20 --engine auto \
  --out-pdb ./out/ensemble.pdb

# Generate standalone HTML+SVG quality report
ferric report \
  --shifts ./out/all_atom.str \
  --peaks ./out/peaks.tsv \
  --pdb ./out/ensemble.pdb \
  --rdc ./data/rdcs.tsv \
  --out ./out/quality_report.html

# Single-command end-to-end workflow (raw FIDs/spectra/peaks + sequence -> STAR + NEF + HTML report)
ferric pipeline \
  --seq ./data/protein.fasta \
  --fid-hsqc ./data/study_dir/2 \
  --fid-triple HNCACB=./data/study_dir/3 \
  --fid-triple CBCACONH=./data/study_dir/4 \
  --out-dir ./out/pipeline_run \
  [--solver evo-graph] [--engine auto] [--fold]

# Lossless NEF v1.1 round-trip interchange
ferric nef-export --star ./out/all_atom.str --peaks ./out/peaks.tsv --out ./out/project.nef
ferric nef-import --in ./out/project.nef --out-star ./out/reloaded.str --out-peaks ./out/reloaded.tsv

# Clean-room XEASY/CARA .prot / .peaks round-trip interchange
ferric xeasy-import --prot ./data/shifts.prot [--seq ./data/protein.seq] [--peaks ./data/hncacb.peaks] [--exp HNCACB] [--axes N,h,H] [--out-star ./out/shifts.str] [--out-peaks ./out/peaks.tsv] [--out-nef ./out/project.nef]
ferric xeasy-export (--star ./out/shifts.str | --nef ./out/project.nef) [--peaks ./out/peaks.tsv] [--out-prot ./out/shifts.prot] [--out-peaks ./out/peaks.peaks]

# AlphaFold concordance, firewalled 3D shift prediction, PAE domain docking & co-folding (Chapter 9)
# (the PCS metal position comes from the pcs.tsv header: "# metal_pos: x y z" or "# metal_anchor: A:66 CB")
ferric af-validate --structure ./data/model.cif --pae ./data/pae.json --shifts ./out/assigned.str [--treat-as-model] [--chain A] -o ./out/af_concordance.json
ferric predict-shifts --structure ./data/model.cif --ph 6.5 --temp-k 298.15 --methyl-ilvmat -o ./out/pred_shifts.str
ferric structure --pae-domains --af-structure ./data/multidomain.cif --af-pae ./data/pae.json --rdc ./data/rdc_m1.tsv --pcs ./data/pcs.tsv --pre ./data/pre.tsv --pre-tau-c-ns 9.5 --pre-proton-mhz 600.13 -o ./out/docked.pdb
ferric cofold export --format boltz2 --fasta ./data/complex.fasta --apo-structure ./data/apo.cif --csp ./out/csp_kd.tsv [--pre ./data/pre.tsv --pre-tau-c 8.5 --pre-proton-mhz 600.13] -o ./out/complex.yaml
ferric cofold score --poses ./out/pose0.cif,./out/pose1.cif --apo-structure ./data/apo.cif --csp ./out/csp_kd.tsv [--pre ./data/pre.tsv --pre-tau-c 8.5 --pre-proton-mhz 600.13] [--csp-scoring burial|forward] -o ./out/pose_scores.json
```

#### 4. Dynamics, Chemical Exchange, 1D `qNMR`, `DOSY` & Metabolomics

See [Chapter 4: Relaxation Dynamics, CEST, CPMG & CSP](04-dynamics-and-exchange.md), [Chapter 5: 1D Multiplets, qNMR & DOSY](05-nmr1d-multiplets-and-dosy.md), and [Chapter 8: Untargeted 1D Metabolomics & Chemometrics](08-metabolomics-and-chemometrics.md) for physical models and validation-scope notes:

```bash
# Batched GPU R1, R2, R1rho or steady-state {1H}-15N hetNOE curve fitting + reduced J(omega)
ferric relax \
  --series ./data/ubq_r1_600 \
  --kind r1 --field-mhz 600.0 [--hetnoe-order sat-first|ref-first] --mc-trials 500 --engine gpu \
  --out ./out/r1_600.tsv

# Lipari-Szabo / Mandel-Akke-Palmer M1-M5 model-free & anisotropic diffusion tensor fit
ferric modelfree \
  --r1 ./out/r1_600.tsv --r2 ./out/r2_600.tsv --hetnoe ./out/noe_600.tsv \
  --r1 ./out/r1_800.tsv --r2 ./out/r2_800.tsv --hetnoe ./out/noe_800.tsv \
  --pdb ./data/template.pdb --diffusion auto --criterion aicc \
  --out ./out/modelfree.tsv

# Homogeneous Padé [6/6] Bloch-McConnell 15N/13C CEST & DEST excited-state fitting
ferric cest \
  --in ./data/cest_15hz.tsv --in ./data/cest_30hz.tsv \
  --states 2 --b1-quad 5 --engine gpu \
  --out ./out/cest_fit.tsv

# Exact Baldwin (2014) / Carver-Richards multi-field CPMG relaxation dispersion
ferric cpmg \
  --in ./data/cpmg_600.tsv --in ./data/cpmg_800.tsv \
  --model baldwin2014 --engine gpu \
  --out ./out/cpmg_fit.tsv

# Bayesian BIC / Bayes-factor structural hypothesis engine across signed CEST & unsigned CPMG
ferric exchange-state \
  --shifts ./out/assigned.str \
  --structure ./data/ground.cif \
  --exchange ./out/cest_fit.tsv \
  [--alt-structures ./data/alt1.cif,./data/alt2.pdb] \
  --ph 6.5 --temp-k 298.15 \
  -o ./out/excited_state.json

# Fast-exchange HSQC/HMQC ligand titration trajectory tracking & exact quadratic tight-binding Kd
ferric csp \
  --apo-peaks ./data/apo_hsqc.tsv \
  --step 20=./data/hsqc_20um.tsv --step 50=./data/hsqc_50um.tsv \
  --step 100=./data/hsqc_100um.tsv --step 250=./data/hsqc_250um.tsv \
  --protein-um 100.0 --experiment hsqc \
  --out ./out/csp_kd.tsv

# Analytical 1D DSP, Voigt/Hoye J-trees, second-order signed-J QM fitting, HTML/PDF dossier export, DEPT-90/135 CHn editing, journal export & NIST-traceable GUM qNMR purity
ferric nmr1d process --in ./data/compound_1h/1 --solvent CDCl3 --hsvd --deconvolve [--dept90 ./data/dept90.ft1] --out ./out/spec1d.tsv
ferric nmr1d multiplet --in ./out/spec1d.tsv --solvent CDCl3 --style acs --out ./out/multiplets.tsv --report-out ./out/multiplets.txt
ferric nmr1d qm-fit --in ./out/spec1d.tsv --spin-system ./data/abc_init.json --region 4.30:3.90 --fit-gaussian --try-sign-flips --max-iters 100 --out ./out/qm_fitted.tsv --json-out ./out/qm_fit.json
ferric nmr1d dossier --evidence ./data/evidence_graph.json --spec ./out/qm_fitted.tsv --smiles "CC(CCl)C(=O)O" --multiplets ./out/qm_fit.json --title "Assignment Dossier" --solvent CDCl3 --mhz 400 --html ./out/dossier.html --pdf ./out/dossier.pdf --json-out ./out/dossier.json
ferric nmr1d qnmr --in ./out/spec1d.tsv \
  --std-crm DMSO2 --std-mass-mg 5.12 --std-purity 0.9994 --std-region 3.05:2.95 \
  --analyte-mass-mg 12.40 --analyte-mw 180.16 --analyte-region 2.42:2.28:3:Ac \
  --out ./out/qnmr.tsv --json-out ./out/qnmr_report.json

# Pseudo-2D Stejskal-Tanner / Wu-Johnson BPP-LED DOSY (default BIC fit; opt-in Tikhonov ILT & MW)
ferric dosy fit --in ./data/mixture_decay.tsv --exp-dir ./data/mixture_dosy/10 --criterion bic --solvent CDCl3 --temp-k 298.15 --engine auto --out ./out/dosy_bic.tsv
ferric dosy ilt --in ./data/mixture_decay.tsv --exp-dir ./data/mixture_dosy/10 --strategy gcv --out ./out/dosy_ilt.tsv
ferric dosy mw --d 7.8e-10 --solvent CDCl3 --temp-k 298.15

# Untargeted 1D Metabolomics: AI-Binning + PQN, PCA Hotelling T^2/Q, k-fold OPLS-DA & STOCSY
ferric metabolomics bin --manifest cohort_manifest.tsv -o cohort_buckets.csv --study-out cohort_study.json --method aib --norm pqn --align auto --max-shift 0.025 --mask urine
ferric metabolomics pca --in cohort_buckets.csv -o pca_report.json --components 3 --scale pareto
ferric metabolomics oplsda --in cohort_buckets.csv --biomarkers-out oplsda_biomarkers.csv -o oplsda_summary.json --ortho 1 --scale pareto --cv-folds 7 --permutations 200
ferric metabolomics stocsy --in cohort_buckets.csv --driver-ppm 1.33 --min-r2 0.80 -o stocsy_1p33ppm.json

# Time-Resolved Reaction Monitoring, Drift Detection, MCR-ALS, Kinetics, VTNA & Eyring (Chapter 12)
ferric reaction drift (--in <file.csv|jdx|dir> | --demo) [--ref-ppm <f64>] [--fdr <f64>] [-o <out.json>]
ferric reaction fit (--in <file.csv|jdx|dir> | --demo) [--model auto|none|zero|first|reversible|consecutive|second-homo|second-hetero|abip] [--ref-ppm <f64>] [--ref-conc <f64>] [-o <out.json>]
ferric reaction mcr (--in <file.csv|jdx|dir> | --demo) [--rank <n>] [--ppm-lo <f64>] [--ppm-hi <f64>] [-o <out.json>]
ferric reaction vtna (--in <runs.json> | --demo) [-o <out.json>]
ferric reaction eyring (--in <rates.csv|json> | --demo) [-o <out.json>]
```

#### 5. `chem`, `export-fig`, `serve`, `mcp`, `mcp-config` & Reproducible Benchmark Suites

```bash
# Print version & embedded Git SHA
ferric --version

# 2D chemical rendering, IUPAC <-> Structure, 1D JCAMP-DX synthesis & GNN+HOSE+Additivity shift prediction
ferric chem --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" --solvent CDCl3 --mhz 600 --out caffeine.svg
ferric chem --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" --solvent CDCl3 --mhz 600 --predictor ensemble --details --per-atom-out ./out/caffeine_shifts.tsv
ferric chem --smiles "CC(=O)Oc1ccccc1C(=O)O" --solvent DMSO-d6 --predictor gnn|hose|additivity [--hose-table ./local_full.onmr] [--gnn-weights ./custom_gnn.bin] --details
ferric chem --build-hose --in ./nmrshiftdb2withsignals.sd --out ./out/local_full.onmr
ferric chem --eval --in ./heldout_exp.sd --predictor ensemble --per-atom-out ./out/eval_atoms.tsv
# Note: --eval computes strict HOSE hit-rate (covered vs fallback-to-additivity counts), marks additivity fallbacks explicitly with [fallback: additivity],
# and --predictor hose --details reports exact covered/total atoms without silently masking fallback accuracy.

# Deterministic publication-ready SVG figure showcase across all 8 workbench modalities
ferric export-fig --out-dir docs/assets [--panel all|hsqc|strips|pdb-s2|nmr1d-stack|dosy|metabolomics|exchange|chem]

# Self-hosted loopback HTTP REST job service & browser dashboard
ferric serve --bind 127.0.0.1:8080 --storage ./jobs

# Typed workflow DAG preset emission, validation, ferric-dag-v1 compilation, deterministic execution & cache eviction
ferric dag preset backbone -o ./out/backbone_dag.json
ferric dag validate --in ./out/backbone_dag.json --json
ferric dag compile --in ./out/backbone_dag.json -o ./out/backbone_manifest.json
ferric dag run --in ./out/backbone_manifest.json --out-dir ./out/dag_run --data-dir ./data --star ./data/shifts.str --peaks ./data/peaks.tsv --nef ./data/session.nef --seq ./data/protein.fasta --cache ./out/dag_cache.json --cache-max-bytes 67108864 --cache-max-entries 256 --dry-run --demo --seed 0 --runs 4 --steps 250 --json-out ./out/dag_trace.json
ferric dag clean --cache ./out/dag_cache.json --max-bytes 33554432 --max-entries 128
ferric dag clean --cache ./out/dag_cache.json --all

# Sandboxed JSON-RPC 2.0 MCP server (default --mode read-only; prefer NMR_MCP_BEARER_TOKEN >= 32 chars over ps-visible --token argv;
# omitting both on --transport http auto-generates a 256-bit 64-hex-char OS CSPRNG token emitted on stderr) & client config generator
ferric mcp --transport stdio --root ./project_dir --mode read-only
NMR_MCP_BEARER_TOKEN="<32+-char-session-token>" ferric mcp --transport http --bind 127.0.0.1:54912 --root ./project_dir --mode read-only
ferric mcp --transport http --bind 127.0.0.1:0 --root ./project_dir --mode read-only
NMR_MCP_BEARER_TOKEN="<32+-char-session-token>" ferric mcp-config --client antigravity --bridge-port 54912 --mode read-only
ferric mcp-config --client antigravity --root ./project_dir --mode read-only

# Rate-limited (<= 1 req/s) Public Domain BMRB downloader writing SHA-256 PROVENANCE.md
ferric fetch-bmrb --id 17769 --dest ./data/private/bmrb/17769

# Recompute amino-acid chemical shift priors JSON & run realistic Bruker 3D physics simulation
ferric priors --stars ./data/reference_stars --out ./out/custom_priors.json
ferric simulate --star data/fixtures/synthetic_ubiquitin.str --realistic --spectra-dir ./out/sim_cubes --out ./out/sim_peaks.tsv --seed 0

# Permutation-invariant shift scoring, 5-seed realistic gate, multi-protein suite, E2E CNN gate & real-FID evaluation
ferric score --pred ./out/assigned.str --truth ./data/ref.str --hc 0.80
ferric benchmark --star data/fixtures/synthetic_ubiquitin.str --realistic --seeds 5
ferric benchmark-suite --manifest data/benchmark/manifest.tsv --solver evo-graph --seed 0
ferric e2e-benchmark --star data/fixtures/synthetic_ubiquitin.str --noise 1.0 --seed 42
ferric real-benchmark --manifest data/benchmark/real_manifest.tsv --split dev --solver evo-graph --seeds 5
```

---

## Model Context Protocol (`MCP`) Server & Live Desktop Bridge

FERRIC implements the open **Model Context Protocol (`MCP`, JSON-RPC 2.0)** specification in pure safe Rust (`serde`, `serde_json`, `std::io`, `std::net`; zero external SDK or image-encoding crates) across two complementary transports:

> [!IMPORTANT] MCP Validation Scope (In-Process / Subprocess Protocol Self-Consistency)
> JSON-RPC 2.0 framing (`stdio` newline & `Content-Length` pre-allocation caps), canonicalized path sandboxing, loopback HTTP bearer-token (`>= 32`-character floor, `NMR_MCP_BEARER_TOKEN` environment injection, and 256-bit OS CSPRNG auto-generation on Unix `/dev/urandom` & Windows `BCryptGenRandom`) / DNS-rebinding guards, `256`-step Undo curation reversibility, and RFC 2083 viewport `PNG` encoding are verified via deterministic Rust unit tests and `ferric mcp` CLI subprocess E2E tests (`0` live interactive GUI sessions against external Antigravity, Claude Desktop, or Cursor binaries are executed in automated CI; live external client smoke testing is tracked openly under follow-up **`F18`**).

| Transport Mode | Implementation | Ideal Use Case |
| :--- | :--- | :--- |
| **Headless `stdio` Server** (`StdioCli`) | `nmr-core::mcp` (`run_mcp_stdio_loop`) | Autonomous workspace inspection, QC triage, peak/NMR-STAR analysis, and homolog-firewalled torsion prediction inside CLI/IDE coding agents. Auto-detects both newline-delimited JSON-RPC and `Content-Length` framing (`<= 16 MiB` frame cap). |
| **Live Desktop HTTP Bridge** (`HttpBridge`) | `nmr-gui::mcp_bridge` (`127.0.0.1:<port>`) | Interactive human-in-the-loop spectroscopist pairing with the running `ferric-gui` desktop workbench: inspect active strip crosshairs, navigate to ambiguous residues, propose **Undo-safe (`Cmd/Ctrl+Z`)** curation edits, and stream live `image/png` viewport snapshots. |

---

### Setting Up Antigravity, Claude Desktop & Cursor

Client JSON configurations can be generated programmatically via `generate_mcp_client_config` (`ferric mcp-config`) or copied in one click from the **`MCP Bridge`** panel inside `nmr-gui`.

#### 1. Headless `stdio` Mode (`ReadOnly` Default)

Add the following block to your client's `mcpServers` configuration file (for **Antigravity** `mcp_config.json`, **Claude Desktop** `claude_desktop_config.json`, **Cursor** `.cursor/mcp.json`, or `--client generic` MCP JSON), substituting your binary and project directory:

```json
{
  "mcpServers": {
    "ferric": {
      "command": "/opt/ferric/bin/ferric",
      "args": [
        "mcp",
        "--transport",
        "stdio",
        "--root",
        "/path/to/nmr_workspace",
        "--mode",
        "read-only"
      ]
    }
  }
}
```

*(To allow curated peak-list or NMR-STAR file export strictly inside `/path/to/nmr_workspace`, replace `"read-only"` with `"read-write"`.)*

#### 2. Live `nmr-gui` Desktop Loopback Bridge Mode (`HttpBridge`)

1. Open `ferric-gui` on your desktop, navigate to the **`MCP Bridge`** panel, or click the desktop-only (`#[cfg(not(target_arch = "wasm32"))]`) clickable **MCP footer status pill** in the bottom status bar (`MCP Off`, `MCP :<port> RO`, `MCP :<port> RW`, or `MCP :<port> RW!` when destructive actions are enabled, with endpoint and mode hover tooltip) to toggle the **`MCP Bridge`** window directly, choose **`ReadOnly`** (default) or **`ReadWrite`**, review/configure **Approved Workspace Roots** (fail-closed / empty by default until a non-`$HOME` study folder is open or explicit roots are added; optional CWD fallback is off by default and excludes `$HOME` and its ancestors), and click **Start Local Bridge**.
2. `nmr-gui` binds strictly to `127.0.0.1:<port>` (ephemeral loopback port by default) and generates a fresh 256-bit OS CSPRNG session bearer token (`nmr_mcp_<64-hex>`, drawn from `/dev/urandom` on Unix and Windows CNG `BCryptGenRandom` on Windows). Enabling **Show JSON** displays the client snippet with the bearer token masked (`••••••••••••`) unless **Reveal Token** is explicitly checked.
3. Click **Copy MCP Config** (or run `ferric mcp-config --client <antigravity|claude-desktop|cursor> --bridge-port <port>`), which emits the identical canonical `"ferric-workbench"` entry for your selected host client:

**Claude Desktop (`--client claude-desktop`)**:

```json
{
  "mcpServers": {
    "ferric-workbench": {
      "headers": {
        "Authorization": "Bearer <session-bearer-token>"
      },
      "transport": "streamable-http",
      "url": "http://127.0.0.1:54912/mcp"
    }
  }
}
```

**Antigravity (`--client antigravity`)**:

```json
{
  "mcpServers": {
    "ferric-workbench": {
      "headers": {
        "Authorization": "Bearer <session-bearer-token>",
        "X-Nmr-Access-Mode": "read-only"
      },
      "serverUrl": "http://127.0.0.1:54912/mcp"
    }
  }
}
```

**Cursor / Generic MCP (`--client cursor`)**:

```json
{
  "mcpServers": {
    "ferric-workbench": {
      "headers": {
        "Authorization": "Bearer <session-bearer-token>"
      },
      "url": "http://127.0.0.1:54912/mcp"
    }
  }
}
```

---

### `ReadOnly` / `ReadWrite` Permission & Sandboxing Guardrails

Every `MCP` request passes through defense-in-depth security checks (`McpSecurityPolicy`):

1. **Default-Safe `ReadOnly` Mode**: Both the `stdio` server and the `nmr-gui` bridge default to **`McpAccessMode::ReadOnly`**. State-modifying tools (`write_curated_peak_tsv`, `export_nmrstar_shifts`, `annotate_evidence_region`, `propose_assignment_alternatives`, `navigate_workbench`, `propose_curation_edit`, `undo_last_ai_edit`, `run_workbench_workflow`, `dispatch_workbench_action`) carry `readOnlyHint: false` and are unconditionally rejected (`-32002 ERR_READ_ONLY_DENIED` / `isError: true`) unless the user explicitly enables `ReadWrite`. Non-destructive evidence-graph annotations (`annotate_evidence_region`, `propose_assignment_alternatives`) validate referential integrity fail-closed via `EvidenceGraph::validate()` (`destructiveHint: false`), while file-writing and workspace-mutating tools enforce path sandboxing and explicit confirmation.
2. **Canonicalized Path Sandbox (`resolve_sandboxed_path`), Pre-Open `symlink_metadata`, Overwrite & Destructive-Action Guards**:
   - Rejects empty paths, embedded null bytes (`\0`), URI schemes (`file://`, `http://`, `nmr://`), and any lexical `..` (`ParentDir`) traversal before touching the filesystem.
   - Blocks access to hidden credential and secret locations (`.ssh`, `.aws`, `.gnupg`, `.env`, `.env.*`, `.netrc`, `.kube`, `id_rsa`, `id_ed25519`).
   - Verifies `std::fs::symlink_metadata` (`ft.is_file()`, rejecting FIFOs, sockets, device nodes, and escaping symlinks) and enforces pre-allocation file size (`<= 64 MiB`, `16 MiB` sequence cap in `nmr-gui`) and pose count (`<= 32` poses in `score_cofold_poses`) caps before opening files; canonicalizes every `allowed_root` and target path via `std::fs::canonicalize`; and sanitizes error strings so raw input lines or host paths are never echoed.
   - **`nmr-gui` `ReadWrite` Filesystem Sandboxing**: All filesystem-touching workflow inputs (`run_workbench_workflow`: `load_study_folder.path`, `set_sequence.sequence_path`, `export_results.prefix`) and file-backed `dispatch_workbench_action` operations (`SaveSessionNef`, `SaveSessionNefAs`, `LoadSessionNef`, `ExportNmrStar`, `ExportPeaksTsv`, `ExportQualityReportHtml`, `ProcessAllRawFids`, `ReconstructNusIstFista`) are canonicalized and prefix-checked against **Approved Workspace Roots**. When no roots are explicitly configured and no active study folder is open, the root list is **empty (fail-closed: all file read/write tools are denied)**; `$HOME` (`HOME` / `USERPROFILE`) and any ancestor of `$HOME` (as well as filesystem root `/`) are refused as automatic/default roots, and current-working-directory fallback is strictly behind an opt-in **Allow current working directory fallback** checkbox (off by default, still refusing `$HOME` and ancestors). Out-of-root paths, escaping or dangling symlinks (including nested symlinks inside a `load_study_folder` tree), and export prefixes equal to a root directory itself (which would produce `<root>.<ext>` outside the root) are refused (`-32001 ERR_SECURITY_VIOLATION` / `"status": "denied"`).
   - **Overwrite Refusal & Explicit Destructive Confirmation**: Existing output files are never silently overwritten by `export_results` or file-exporting `dispatch_workbench_action` calls unless `"overwrite": true` is explicitly supplied (`"error_kind": "overwrite_refused"`). All non-undoable / workspace-replacing actions carry `"destructive": true` metadata (`inspect_workbench_data(section="actions")`) and are denied (`"error_kind": "destructive_action_denied"` / `"confirmation_required"`) unless the user enables **Allow destructive MCP actions** in the **MCP Bridge** panel AND passes `"confirm": true`: `ResetWorkspace`, `LoadUbiquitinDemo`, `LoadSessionNef`, `ReSimulateSyntheticNoise`, `ProcessAllRawFids`, `ReconstructNusIstFista`, `run_workbench_workflow(action="load_study_folder")`, and `run_workbench_workflow(action="set_sequence")` whenever replacing existing sequence or assignment state. Interactive dialog dispatch `LoadPathOrSpectrum` also carries `"destructive": true` and remains unconditionally disabled via MCP (`"error_kind": "sandbox_required"`, use `load_study_folder`).
3. **Loopback-Only Binding, Pre-Body Validation, Slow-Loris Deadlines, `Accept` & Batch Handling**:
   - Both `ferric-gui` and `ferric mcp --transport http` refuse non-loopback bind addresses (`0.0.0.0`, LAN IPs, `[::]`), and `nmr-gui`'s HTTP bridge honors `X-Nmr-Access-Mode: read-only` to downgrade individual requests to `ReadOnly` even when the bridge was started in `ReadWrite` mode (never escalating `ReadOnly -> ReadWrite`).
   - Every HTTP request in `nmr-gui` is checked strictly **before** reading any request body: IPv4 loopback `Host` (`127.0.0.1` or `localhost`, matching the bound port when specified; IPv6 `[::1]` and non-loopback hosts are rejected by `validate_loopback_host_and_origin`) and **zero** cross-origin `Origin` headers (`403 Forbidden`), constant-time `Authorization: Bearer <token>` (`401 Unauthorized`), `/mcp` route (`404`) and `POST` method (`405`), `Accept` negotiation (`application/json`, `text/event-stream` SSE framing, `*/*`; `406 Not Acceptable` if neither is accepted or `q=0`), and bounded `Content-Length` (`<= 4 MiB`; `413`/`400`).
   - Bounded concurrent worker connections (`<= 16`) enforce `200 ms` socket read slices and a `2 s` total wall-clock request deadline (`408 Request Timeout`) across both headers and body, preventing slow-loris stalls; rejected responses drain bounded unread bytes into stack scratch (`0 B` heap allocation) and half-close cleanly (`Shutdown::Write`).
   - `nmr-gui` supports JSON-RPC 2.0 single objects, one-way notifications (`202 Accepted`), and batch arrays (`200 OK` JSON array or SSE event, or `202 Accepted` for all-notification batches).
   - For headless `ferric mcp --transport http` and `ferric mcp-config --bridge-port`, strongly prefer injecting `NMR_MCP_BEARER_TOKEN` via environment variables rather than passing `--token <bearer>` in `ps`-visible process `argv`. Any user-supplied token (`NMR_MCP_BEARER_TOKEN` or `--token`) must be at least **`32` trimmed characters** (`MIN_HTTP_BEARER_TOKEN_LEN = 32`, returning an error on shorter secrets); omitting both `NMR_MCP_BEARER_TOKEN` and `--token` on `ferric mcp --transport http` automatically generates a fresh 256-bit (`64`-hex-char) OS CSPRNG bearer token (`/dev/urandom` on Unix, Windows CNG `BCryptGenRandom` on Windows) and emits `MCP_HTTP_BEARER_TOKEN <hex64>` on `stderr` while keeping `stdout` clean.
4. **Unified Monotonic User + AI Undo Journal (`UndoJournal` + `256`-Step `McpUndoLog`)**:
   - In `nmr-gui`, all live workbench operations (`get_workbench_state`, `capture_viewport_png`, `undo_last_ai_edit`, `navigate_workbench`, `propose_curation_edit`) record monotonic sequence entries on the shared User+MCP `UndoJournal` (`UndoOrigin::{User, Mcp}`); pressing **`Cmd/Ctrl+Z`** undoes whichever User or MCP mutation occurred most recently (`Shift+Cmd/Ctrl+Z` redoes), while `undo_last_ai_edit` reverts the latest AI bridge action.

### Built-In `MCP` Tools, Resources, Prompts & Error Codes

#### Workspace `stdio` Tools (`nmr-core::mcp`) & Desktop Bridge Tools (`nmr-gui::mcp_bridge`)

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `inspect_nmr_directory` | `stdio` | `ReadOnly` | Classify nested Bruker/Varian folders and decode `pulprog` physics |
| `read_nmrstar_summary` | `stdio` | `ReadOnly` | Parse sequence, backbone/sidechain chemical shift counts & ambiguity codes |
| `read_peak_list_summary` | `stdio` | `ReadOnly` | Summarize picked peak counts per experiment and assembled `SpinSystem` roots |
| `evaluate_dataset_qc` | `stdio` | `ReadOnly` | Run `DatasetQcReport` completeness, aliphatic corroboration & referencing checks |
| `predict_homolog_free_torsions` | `stdio` | `ReadOnly` | Predict 3/9-mer $(\phi, \psi)$ restraints under the `<= 25%` sequence-identity 4-layer `HomologFirewall` |
| `fit_relaxation_or_exchange` | `stdio` | `ReadOnly` | Fit $R_1$/$R_2$/hetNOE, Lipari–Szabo `M1`–`M5` $S^2$, Bloch–McConnell `CEST`, or Baldwin `CPMG` |
| `track_csp_titration` | `stdio` | `ReadOnly` | Track 2D `HSQC`/`HMQC` ligand titration trajectories and fit quadratic tight-binding $K_d$ |
| `analyze_nmr1d_spectrum` | `stdio` | `ReadOnly` | Run 1D DSP, Fulmer solvent referencing, Voigt/Hoye `J`-trees, journal formatting & GUM `qNMR` |
| `fit_dosy_diffusion` | `stdio` | `ReadOnly` | Fit discrete `BIC` Stejskal–Tanner / `BPP-LED` `DOSY` decays, opt-in `ILT`, and Stokes–Einstein `MW` |
| `run_metabolomics_chemometrics` | `stdio` | `ReadOnly` | Run sandboxed `AI-Binning`, `PQN`, `PCA` Hotelling $T^2$/$Q$, leak-free `OPLS-DA`, and `STOCSY` |
| `reaction_detect_drift` | `stdio` | `ReadOnly` | Detect reacting mixtures, intermediates (`RiseThenDecay`), and site-specific shift drift via Mann–Kendall + BH-FDR + Theil–Sen (dir caps: `max depth 4`, `max 512 files`, `16 MiB/file`, `64 MiB/dir`, no symlinks) |
| `reaction_fit_kinetics` | `stdio` | `ReadOnly` | Fit analytical/ODE/null kinetic models (`none`, `zero`, `first`, `reversible`, `consecutive`, `second-homo`, `second-hetero`, `abip`) with `AICc`/`BIC` selection |
| `reaction_mcr_als` | `stdio` | `ReadOnly` | Estimate chemical rank (Malinowski `IND`) and resolve concentration & spectral profiles via constrained `MCR-ALS` |
| `af_concordance` | `stdio` | `ReadOnly` | Run Kabsch–Sander `8 -> 4`-state SS and `pLDDT` vs `RCI-S²`/$S^2$ concordance & 4-class discordance (`0` network I/O) |
| `predict_structure_shifts` | `stdio` | `ReadOnly` | Predict 3D-to-shift backbone & `ILVMAT` shifts under `<= 25%` seq-id / `TM < 0.50` `HomologFirewall` (`exclusion_list_sha256`) |
| `score_cofold_poses` | `stdio` | `ReadOnly` | Re-score co-folded `.cif`/`.pdb` poses against `CSP`, intermolecular `NOE`/`PRE`, `RDC` $Q_{\text{free}}$, and `PCS` |
| `classify_excited_state` | `stdio` | `ReadOnly` | Classify `CEST`/`R1rho` (signed) & `CPMG` (folded-$t_5$ unsigned) shift differences across `H0`–`H4` by `BIC` & $2\ln\mathrm{BF}$ |
| `write_curated_peak_tsv` | `stdio` | `ReadWrite` | Write filtered/curated 7-column peak `TSV` strictly inside `allowed_roots` |
| `export_nmrstar_shifts` | `stdio` | `ReadWrite` | Write `NMR-STAR v3.2` chemical shifts strictly inside `allowed_roots` |
| `get_active_selection` | `stdio` / `gui` | `ReadOnly` | Return active 1D/2D region-lasso bounds, residual metrics, fitted signed-$J$ multiplets, prompt summary, and overlapping `EvidenceGraph` entries |
| `annotate_evidence_region` | `stdio` / `gui` | `ReadWrite` | Validate and add/update a `SpectralObservation` (plus optional `ResonanceEntity` / `AssignmentLink`) in `EvidenceGraph` (`destructiveHint: false`) |
| `propose_assignment_alternatives` | `stdio` / `gui` | `ReadWrite` | Validate and register an `AssignmentAlternativeSet` swap set in `EvidenceGraph`, failing closed on dangling IDs or `Exact` conflicts (`destructiveHint: false`) |
| `get_workbench_state` | `gui` | `ReadOnly` | Snapshot active residue, `(1H, 15N, 13C)` crosshair, ranked strip candidates, undo depth & QC |
| `navigate_workbench` | `gui` | `ReadWrite` | Undo-logged navigation (`action`: `"jump_to_residue"`, `"set_crosshair_ppm"`, or `"highlight_residues_3d"`) |
| `capture_viewport_png` | `gui` | `ReadOnly` | Encode active 2D contour / 3D strip / 3D ribbon viewport as RFC 2083 `image/png` Base64 |
| `propose_curation_edit` | `gui` | `ReadWrite` | Undo-logged curation (`action`: `"assign_spin_system"`, `"unassign_residue"`, or `"toggle_peak_exclusion"`) |
| `undo_last_ai_edit` | `gui` | `ReadWrite` | Revert the most recent AI navigation or curation action from `McpUndoLog` |
| `run_workbench_workflow` | `gui` | `ReadWrite` | Execute parameterized workbench workflows (`load_study_folder`, `set_sequence`, `pick_peaks`, `run_assignment`, `select_workbook_page`, `set_contour_level`, `set_viewport_bounds`, `export_results`, `set_lock_residue`) inside approved roots |
| `dispatch_workbench_action` | `gui` | `ReadWrite` | Dispatch any registered `WorkbenchAction` (`PascalCase` or `snake_case`) with root-sandboxing, `overwrite`, and destructive `confirm` guards |
| `inspect_workbench_data` | `gui` | `ReadOnly` | Query filtered, paginated workbench tables (`assignments`, `spin_systems`, `peaks`, `unassigned_residues`, `low_confidence`, `qc_report`, `workbook_pages`, `actions`) |

#### Desktop GUI Workflow, Action & Inspection Tools (`nmr-gui`)

- **`run_workbench_workflow`** (`ReadWrite`, undo-logged):
  - `load_study_folder`: `path` (existing directory inside **Approved Workspace Roots** with no escaping nested symlinks), optional `run_full_pipeline` (`bool`), and `confirm: true` (destructive; requires enabling **Allow destructive MCP actions** in the **MCP Bridge** panel).
  - `set_sequence`: inline `sequence` (1-letter or FASTA) or sandboxed `sequence_path` (`<= 16 MiB` regular file inside approved roots); requires `confirm: true` plus **Allow destructive MCP actions** when replacing existing sequence or assignment state.
  - `pick_peaks`: optional `snr_threshold`, `auto_threshold`, `picker_mode` (`"classical"` \| `"neural"`).
  - `run_assignment`: optional `solver` (`"evo-graph"` \| `"standard"` \| `"bayes-sa"`), `engine` (`"cpu"` \| `"gpu"`). Fails closed with an explicit denial error when the active regime is `IdpJoint` and `engine` is `"gpu"` (matching CLI `--regime idp-joint --engine gpu` fail-closed policy).
  - `select_workbook_page`: `page_index` (`>= 0`) and/or `page_name`.
  - `set_contour_level`: optional `contour_base`, `multiplier`, `show_negative`.
  - `set_viewport_bounds`: `h_left`, `h_right`, `n_top`, `n_bottom`.
  - `export_results`: `prefix` (resolved inside approved roots; defaults to current export prefix), `format` (`"star"` \| `"peaks"` \| `"nef"` \| `"html"`), optional `overwrite` (`bool`, default `false`; existing files are refused unless `overwrite: true`). Under `IdpJoint`, `"html"` propagates `ReportInput::with_qc_status` (`#qc-status-banner`, withholding `propensity_report` & `dihedrals` and marking CSI/Ramachandran `[PROVISIONAL - QC=ABSTAIN]` when `QC = ABSTAIN`) and `"nef"` stamps structured `_nef_nmr_meta_data.ferric_qc_verdict` & `_nef_nmr_meta_data.ferric_provisional_status`.
  - `set_lock_residue`: `seq_id` (`integer`), `locked` (`bool`).
- **`dispatch_workbench_action`** (`ReadWrite`):
  - Accepts `action` (`PascalCase` or `snake_case`, enumerable with `"destructive"` flags via `inspect_workbench_data(section="actions")`), optional `overwrite` (`bool`, required to replace existing `.nef`/`.str`/`.tsv`/`.html` targets), and optional `confirm` (`bool`, required alongside enabling **Allow destructive MCP actions** in the **MCP Bridge** panel for `ResetWorkspace`, `LoadUbiquitinDemo`, `LoadSessionNef`, `ReSimulateSyntheticNoise`, `ProcessAllRawFids`, and `ReconstructNusIstFista`).
- **`inspect_workbench_data`** (`ReadOnly`):
  - `section`: `"assignments"` \| `"spin_systems"` \| `"peaks"` \| `"unassigned_residues"` \| `"low_confidence"` \| `"qc_report"` \| `"workbook_pages"` \| `"actions"`.
  - Pagination & filters: `limit` (`1..=500`), `offset` (`>= 0`), `experiment` (for `peaks`), `max_confidence` (for `low_confidence`, default `0.8`).
- **Small-Molecule Region-Lasso & `EvidenceGraph` Tools (`stdio` & `gui`)**:
  - **`get_active_selection`** (`ReadOnly`): Reads the current `ActiveRegionSelection` (`lo_ppm`, `hi_ppm`, optional `f1_lo_ppm`/`f1_hi_ppm`, `rms_residual`, `max_abs_residual`, nearby peaks, signed-$J$ `fitted_multiplets`, linked observation/resonance/target/swap-set IDs) alongside prompt-ready Markdown (`format_selection_context_prompt`).
  - **`annotate_evidence_region`** (`ReadWrite`, `destructiveHint: false`): Validates and appends or updates an anchored `SpectralObservation` (with optional `ResonanceEntity`, `ReferencingAudit`, `MultipletFitSummary`, or direct `AssignmentLink`) inside the active `EvidenceGraph`.
  - **`propose_assignment_alternatives`** (`ReadWrite`, `destructiveHint: false`): Validates and registers mutually exclusive `AssignmentAlternativeSet` swap candidates (e.g., ambiguous diastereotopic `CH2` protons or competing regioisomers), rejecting dangling IDs or conflicts with `Exact` direct links.
  - **Signed-$J$ CLI Handoff (`ferric nmr1d qm-fit`)**: Regions inspected or exported from the workbench fit directly via `ferric nmr1d qm-fit --in <spec.tsv> --spin-system <spin.json> --region <hi:lo> --fit-gaussian --try-sign-flips --max-iters <N> --out <fitted.tsv> --json-out <fit.json>` (plus `--no-sign-flips`, `--j-bound <hz>`, `--no-baseline`, `--fix-shifts`, `--fix-couplings`, `--fwhm <hz>`, `--gaussian-fraction <0..1>`, `--mhz <f64>`).
  - **Clickable Assignment Dossier CLI (`ferric nmr1d dossier`)**: Export standalone zero-CDN HTML5/SVG and vector `%PDF-1.4` dossiers directly from `EvidenceGraph` or `AssignmentDossierInput` JSON via `ferric nmr1d dossier (--in <dossier_input.json> | --evidence <graph.json>) [--spec <spec.tsv|spec.jdx|spec.json|pdata>] [--mol <file.mol|file.sdf> | --smiles <SMILES>] [--multiplets <fit.json>] [--title <str>] [--solvent <str>] [--mhz <f64>] [--html <out.html>] [--pdf <out.pdf>] [--json-out <dossier.json>]`.

#### Built-In `nmr://` Resources & Guided Spectroscopist Prompts

- **Resources (`resources/list`, `resources/read`)**: `nmr://workspace/policy`, `nmr://workspace/inventory`, `nmr://catalog/experiments`, and `nmr://file/<root_index>/<relative_path>`.
- **Prompts (`prompts/list`, `prompts/get`)**:
  - `triage-qc`: Step-by-step audit of unlabelled referencing offsets, `DatasetQcReport` gates, and unseen-protein confidence caveats.
  - `resolve-ambiguous-strips`: Multi-pathway `(i, i-1)` strip ladder disambiguation and pre-Proline shift checks.
  - `deconvolve-1d-mixture-dosy`: Fulmer referencing, Voigt/Hoye multiplet trees, `qNMR` stoichiometry, and `BIC` `DOSY` vs opt-in `ILT`.
  - `fit-cest-cpmg-exchange`: Locked-shape plane integration, flat-null gate, multi-field scaling, and Bloch–McConnell `CEST` / Baldwin `CPMG`.
  - `analyze-metabolomics-cohort`: Step-by-step `AI-Binning` + `PQN`, `PCA` Hotelling $T^2$/$Q$ outlier check, leak-free `k`-fold `OPLS-DA` ($Q^2$ & permutation $p$-value overfitting guards), and `STOCSY` spin-system annotation.
  - `validate-and-dock-alphafold-model`: Step-by-step AlphaFold `mmCIF`/`PAE` concordance audit (`af_concordance`), firewalled 3D shift check (`predict_structure_shifts`), co-folded complex pose ranking (`score_cofold_poses`, defaulting `restraints_path` to `".nmr_restraints.json"`), and `CEST`/`CPMG` excited-state classification (`classify_excited_state`), with CLI handoff to `ferric structure --pae-domains` for multi-domain `PAE` docking ([Chapter 9](09-alphafold-and-integrative-nmr.md)).

#### JSON-RPC 2.0 & MCP Error Codes

| Code | Constant | Meaning |
| :---: | :--- | :--- |
| `-32700` | `ERR_PARSE_ERROR` | Malformed UTF-8 or invalid JSON syntax |
| `-32600` | `ERR_INVALID_REQUEST` | Missing `"jsonrpc": "2.0"`, invalid `"method"`/`"id"`, or empty batch |
| `-32601` | `ERR_METHOD_NOT_FOUND` | Unknown JSON-RPC method |
| `-32602` | `ERR_INVALID_PARAMS` | Unknown tool/prompt name or invalid parameter schema |
| `-32603` | `ERR_INTERNAL_ERROR` | Internal serialization or I/O error |
| `-32001` | `ERR_SECURITY_VIOLATION` | Sandbox escape (`..`, escaping symlink, secret file, outside `allowed_roots`) |
| `-32002` | `ERR_READ_ONLY_DENIED` | Mutating tool called while `McpAccessMode::ReadOnly` is active |
| `-32003` | `ERR_RESOURCE_NOT_FOUND` | Unknown or missing `nmr://` resource URI |

---

## Interactive Workbench Keyboard Shortcuts

`ferric-gui` enforces one unified mouse, keyboard, and chord interaction grammar (`nmr-gui::interaction_grammar::INTERACTION_GRAMMAR`, driving both live canvas dispatch and the `?` shortcuts modal) across all six views (`1D`, `2D`, `3D plane`, `Strips`, `3D model`, `Sketcher`). Single-letter 1D tool keys (`H P R I M K`) route strictly through `ChordDispatcher::drain_single_key_tools()` when no two-letter chord (`450 ms` timeout) is pending, so two-letter chords never trigger accidental 1D mode changes.

### Canonical Unified Mouse & Keyboard Interaction Grammar (`C18`)

| Input | Kind | Meaning | Views |
| :---: | :---: | :--- | :--- |
| `Left-click` | Mouse | Select peak / residue / atom under the pointer (pick tool: add peak) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Cmd/Ctrl+click` | Mouse | Add to / remove from the selection | 1D, 2D, 3D plane, Strips |
| `Left-drag` | Mouse | Active tool (pan by default; move selected peak; phase / integrate in 1D tools) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Shift+drag` | Mouse | Zoom box (pushes zoom history) | 1D, 2D, 3D plane, Strips |
| `Space+drag` | Mouse | Pan while held (never toggles anything) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Right/Middle-drag` | Mouse | Pan (1D phase tool: PH1) | 1D, 2D, 3D plane, Strips |
| `Right-click` | Mouse | Context menu | 1D, 2D, 3D plane, Strips, 3D model, Sketcher, Page cards |
| `Double-click` | Mouse | Reset view (pushes zoom history; never adds a peak) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Scroll` | Mouse | Adjust signal intensity / contour floor (3D model & Sketcher: zoom; horizontal scroll pans) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Cmd/Ctrl+Scroll` | Mouse | Zoom about the pointer (pushes zoom history) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Shift+Scroll` | Mouse | Step 3D plane (CubePlane3d) / pan axis (1D, 2D, Strips) | 1D, 2D, 3D plane, Strips |
| `+ / -` | Key | More / less signal (1D gain x1.25; 2D/3D contour floor / 1.25) | 1D, 2D, 3D plane, Strips |
| `Arrow keys` | Key | Pan the view by 10% of the visible span | 1D, 2D, 3D plane, Strips |
| `Shift+Arrow` | Key | Nudge the selected peak (undoable) | 1D, 2D, 3D plane, Strips |
| `[ ] / PgUp PgDn` | Key | Previous / next 3D plane | 3D plane |
| `H P R I M K` | Key | 1D tools: Pan, Phase, Reference, Integrate, Multiplet, Peak pick (fire only when no chord is pending) | 1D |
| `Esc` | Key | Cancel pending chord / clear selection / exit tool | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Del / Backspace` | Key | Delete selected peak / integral / atom (undoable) | 1D, 2D, 3D plane, Strips, Sketcher |
| `xl` | Chord | Toggle crosshair lock | 1D, 2D, 3D plane, Strips |
| `Cmd/Ctrl+Z / Shift+Cmd/Ctrl+Z` | Modifier | Undo / redo the most recent change (user or MCP, one stack) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |
| `Cmd/Ctrl+K` | Modifier | Command palette (all commands, modes and developer toggles) | 1D, 2D, 3D plane, Strips, 3D model, Sketcher |

### Two-Key NMR Spectrum Chords

| Keys | Category | Action | Description |
| :---: | :--- | :--- | :--- |
| **`vt`** | Spectrum & Contours | View / Contour Threshold Popup | Open interactive base contour floor, geometric step, and level count popover |
| **`ci`** | Spectrum & Contours | More Signal (`+`) | Increase 1D vertical gain (`×1.25`) or lower 2D/3D contour floor (`÷1.25`) to reveal weak peaks |
| **`cb`** | Spectrum & Contours | Less Signal (`-`) | Decrease 1D vertical gain (`÷1.25`) or raise 2D/3D contour floor (`×1.25`) to suppress baseline noise |
| **`ws` / `wu`** | Solvent DSP | Water Suppression / Multi-Level Undo | Apply solvent suppression to the active trace/page or pop the per-spectrum `KeyedSnapshotStack` (`0` cross-cube mutation). If no dominant water peak is found in the solvent's window, nothing changes and no undo entry is pushed ([Chapter 2](02-custom-pulprog-and-dsp.md#4-workbench-water-action-ws-nmr-corewater)) |
| **`zf` / `ze`** | Zoom & Navigation | Zoom Out to Full Sweep | Reset viewport bounds to the full spectral sweep width (recording history for `zp`) |
| **`oz`** | Peak Editing | Ornament & Peak Label Size | Open the Sparky-style dialog to resize peak label font size and peak cross/marker size |
| **`zp`** | Zoom & Navigation | Previous Zoom | Step back through recorded zoom history (including `Shift+drag` and `Double-click` resets) |
| **`zi` / `zo`** | Zoom & Navigation | Zoom In / Out (`1.25×`) | Zoom into or out of the active 2D, 3D plane, or strip region |
| **`xl`** | Zoom & Navigation | Toggle Crosshair Lock | Pin or unpin synchronized `(1H, 15N, 13C)` frequency crosshairs across views (`Space+drag` only pans) |
| **`pa`** | Peak Editing | Add Peak at Crosshair | Insert a new cross-peak at the active cursor or locked crosshair |
| **`pd`** | Peak Editing | Delete Selected Peak(s) | Delete selected cross-peak(s) (reversible via `Cmd/Ctrl+Z`) |
| **`pc`** | Peak Editing | Parabolic Peak Center Snap | Snap selected peak(s) to the local 3-point log-parabolic extremum |
| **`pl`** | Peak Editing | Toggle Peak Labels | Show or hide greedy AABB-decluttered spin-system IDs and residue labels |
| **`st`** | Strips & Assignment | Tile `i-1 / i / i+1` Strips | Tile ranked predecessor (`i-1`), active (`i`), and successor (`i+1`) 3D strips |
| **`at`** | Strips & Assignment | Residue Assignment Popover | Open `U(s, k)` typing scores and hard-lock assignment popover for active root |
| **`?`** | Help & Reference | Keyboard & Mouse Cheat-Sheet | Open searchable reference modal generated from `INTERACTION_GRAMMAR` |

### Global Modifier Shortcuts

| Shortcut | Category | Action |
| :---: | :--- | :--- |
| **`Cmd/Ctrl+K`** | Navigation | Open fuzzy command palette across all `50+` workbench actions |
| **`Cmd/Ctrl+Z`** | Session & Undo | Undo most recent peak, assignment, lock, contour, or AI bridge edit (`256` steps) |
| **`Cmd/Ctrl+Shift+Z`** | Session & Undo | Redo most recently undone workbench command |
| **`Cmd/Ctrl+O`** | File & Session | Open spectrometer folder / archive Experiment Selection Matrix |
| **`Cmd/Ctrl+S`** | File & Session | Save lossless `NEF v1.1` workbench session |
| **`Cmd/Ctrl+Shift+S`** | File & Session | Save lossless `NEF v1.1` session to a new path |
| **`Cmd/Ctrl+E`** | File & Session | Export assigned chemical shifts (`NMR-STAR v3.2` `.str`) |
| **`Cmd/Ctrl+Enter`** | Assignment | Run automated backbone resonance assignment |

---

## Interactive Showcase Tours (`ferric export-tour`)

Generate deterministic `1280×720` tour bundles (`.tour.json` + PNG keyframes, plus optional H.264 `.mp4` and VP9 `.webm` HD videos) for all `8` showcase modules:

```bash
# JSON + deterministic 1280x720 PNG keyframes (no external tools required)
ferric export-tour --out-dir ./tours_out --module all --keyframes-only

# Full bundle including H.264 .mp4 and VP9 .webm videos (requires ffmpeg on PATH)
ferric export-tour --out-dir ./tours_out --module all --render-videos --keyframes-only
```

- **Flags**: `--out-dir <dir>`, `--module 01..08|all`, `--render-videos`, `--keyframes-only`.
- **External `ffmpeg` dependency**: `--render-videos` invokes `ffmpeg` (`libx264` + `libvpx-vp9`) as an external subprocess on `PATH`; without `ffmpeg`, `--keyframes-only` / JSON export still succeeds.

---

## Phase 34 CLI & MCP Additions (Protein CS, Ensembles & Starting-Point Planner)

See [Chapter 13: Protein Chemical-Shift Prediction, Ensembles & Starting-Point Planner](13-protein-cs-ensembles-and-planner.md) for physical models, `POTENCI` α-synuclein (`BMRB 6968`) benchmark tables, `HomologFirewall` details, and lazy SHA-256 weight-verification invariants.

### New & Extended CLI Subcommands

```bash
# Day-1 unknown-protein starting-point planner (FASTA or raw sequence + optional structure)
ferric plan \
  --fasta ./data/protein.fasta \
  [--sequence <sequence>] [--structure ./data/model.cif] \
  [--ph 6.5] [--temp-k 298.15] [--ionic-strength 0.15] [--field-mhz 600] \
  [--labeling uniform|perdeuterated|methyl-ilvmat|c13-idp] \
  [--json] [--out-ferric ./out/plan.ferric] [-o ./out/plan.json] [--out ./out/plan.json] [-h|--help]

# Bayesian / Maximum-Entropy (BME) multi-conformer ensemble reweighting
ferric bme \
  (--input ./data/observables.json | --demo) \
  [--theta 1.0] [--lcurve] [--cv-folds 5] \
  [--json] [-o ./out/bme.json] [--out ./out/bme.json] [-h|--help]

# Extended 3D-to-shift predictor flags (alongside existing flags)
ferric predict-shifts \
  --structure ./data/model.cif \
  [--potenci-hybrid] [--ionic-strength 0.15] \
  [--legolas-weights ./weights/legolas_v1.bin --legolas-sha256 <64-hex-sha256>] \
  -o ./out/pred_shifts.str

# Extended NUS method & optional FID-Net bundle verification (verify-only; runtime dispatch not yet wired — use ist or fista)
ferric process \
  --in ./data/study_dir/3 --out ./out/hncacb.ft3 \
  --nus-method ist|fista|fidnet \
  [--fidnet-weights ./weights/fidnet_v1.bin --fidnet-sha256 <64-hex-sha256>]
```

- **Fail-closed neural weight policy**: Both `LEGOLAS` (`--legolas-weights` / `--legolas-sha256`) and `FID-Net` (`--nus-method fidnet`, `--fidnet-weights` / `--fidnet-sha256`) load strictly on demand via `nmr-core::lazy_model_loader` (`O_NONBLOCK` + Unix `(dev, ino)` TOCTOU guard, `MAX_LAZY_MODEL_BYTES = 128 MiB`, mandatory SHA-256 verification) and refuse untrained bundles (`weights_trained == false`). `LEGOLAS` verified trained bundles run in `ferric predict-shifts`; `ferric process --nus-method fidnet` currently **verifies the bundle and fails closed** because end-to-end `FID-Net` NUS dispatch into `ferric process` is not yet wired (use `--nus-method ist` or `--nus-method fista` today).

### New Read-Only Sandboxed MCP Tools

Phase 34 adds **3 new read-only sandboxed tools** to `nmr-core::mcp`, bringing the total to **31 tools (25 read-only)**:

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `protein_plan_starting_point` | `stdio` | `ReadOnly` | Run the Day-1 planner from sequence/FASTA (plus optional sandboxed `.cif`/`.pdb`) returning regime, Uversky charge–hydropathy note, virtual `15N-HSQC`/`13C-CON`/`13C-Methyl HMQC` ellipses, anchor seeds, and experiment suite |
| `ensemble_bme_reweight` | `stdio` | `ReadOnly` | Execute `BME` / MaxEnt ensemble reweighting (`<CS>`, `<PRE>`, `<RDC>`, `<3J>`, `<Rh>`) with optional L-curve `theta` selection, Kish `phi_eff`, and K-fold held-out CV |
| `predict_protein_coil_shifts` | `stdio` | `ReadOnly` | Predict `POTENCI` sequence-dependent random-coil chemical shifts (`HN`, `15N`, `CA`, `CB`, `C'`, `HA`) at requested `pH`, temperature (K), and ionic strength (M) |

---

## Phase 35 CLI & MCP Additions (Structure Elucidation, Conformer Shifts & Heteronuclei)

See [Chapter 14: Structure Elucidation, Conformer Shifts & Heteronuclei](14-structure-elucidation-and-heteronuclei.md) for clean-room provenance, `ferric elucidate --input` JSON schema, verified single-env and multi-env `NMRexp` GNN v1 accuracy tables, exotic-nucleus 2D drawing tools, and `scripts/curate_nmrexp_corpus.py` requirements.

### New CLI Subcommands

```bash
# Closed-loop CASE structure elucidation (synthetic --demo or experimental --input JSON)
ferric elucidate --demo --json
ferric elucidate \
  --input ./data/elucidation_input.json \
  [--formula C6H12O2] [--solvent CDCl3] [--mhz 600] \
  [--expand-isomers] [--max-expanded 64] [--max-steps 1] \
  [--no-ring-shifts] [--no-linker-reversals] [--no-fg-swaps] \
  [--json] [-o ./out/elucidation.json] [--out ./out/elucidation.json] [-h|--help]

# Heteronucleus chemical-shift & J-coupling prediction (19F | 31P | 11B | 29Si | all)
ferric heteronuclei \
  --smiles "FC(F)(F)c1ccc(F)cc1" \
  [--nucleus 19F|31P|11B|29Si|all] \
  [--predictor gnn|rule] [--solvent CDCl3] \
  [--nmrexp-weights ./weights/nmr_gnn_19f_v1.bin --nmrexp-sha256 <64-hex-sha256>] \
  [--json] [-o ./out/hetero.json] [--out ./out/hetero.json] [-h|--help]
```

- **`ferric elucidate --demo` is synthetic**: Uses a built-in illustrative candidate set; pass `--input` with experimental 1D/2D peaks (`ObservedSpectra` schema in Chapter 14) for real elucidation. Standard pentavalent nitro groups (`CN(=O)=O`, `TNT`) are normalized internally to `R-[N+](=O)[O-]`; other invalid candidates are surfaced in `rejected_candidates` and `summary_note`.
- **`ferric heteronuclei` embedded GNN & fail-closed external bundles**: Ships four embedded int8 `FNMRGN01` V2 heteronucleus GNN ensembles (`4.10 MB` total, `CC-BY-4.0` `NMRexp`), keeps exact-identity inorganic ions/standards (`PF6-`, `BH4-`, `CFCl3`, `PH3`) on `literature-rule-v1` on both embedded and external `FNMRGN01` V2 paths (`BF4-` stays on GNN), validates `--solvent` fail-closed (including `MeCN`, `acetonitrile-d3`, and `pyridine-d5` aliases), exposes `--predictor gnn|rule`, and reports `uncertainty_calibrated: true` strictly for single-environment, familiar GNN outputs (the per-atom familiarity check in `nmr-core::chem_analyt::familiarity` widens `sd_ppm` and sets `uncertainty_calibrated: false` for unseen/low-support environments and `insufficient_data` nuclei). External `FNMRGN01` V2 bundles require matching `target_nucleus` and `CC-BY-4.0` license metadata; legacy `NMREXP-V1` JSON bundles apply linear calibration strictly on top of `literature-rule-v1`.
- **`NMRexp` corpus curator**: Use `python3 scripts/curate_nmrexp_corpus.py --holdout-inchikeys <path>`, `python3 scripts/curate_nmrexp_corpus.py --no-holdout`, or `python3 scripts/curate_nmrexp_corpus.py --source-license CC-BY-4.0`. Input CSVs require an `inchikey14` or `inchikey` column (raw Zenodo `NMRexp` CSVs provide `SMILES` / `smiles_actual` only) and decode as `UTF-8` or `GB18030` with `\xa8C` en-dash normalization.

### New Read-Only Sandboxed MCP Tools

Phase 35 adds **3 new read-only sandboxed tools** to `nmr-core::mcp`, bringing the total to **34 tools (28 read-only)**:

| Tool Name | Surface | Mode | Description |
| :--- | :---: | :---: | :--- |
| `elucidate_structure_loop` | `stdio` | `ReadOnly` | Run closed-loop `validate -> simulate -> score -> suggest-2D-experiment` CASE elucidation with pentavalent nitro normalization, rejected-candidate reporting, and Shannon mutual-information 2D recommendations |
| `predict_heteronucleus_shifts` | `stdio` | `ReadOnly` | Predict `19F`, `31P`, `11B`, or `29Si` chemical shifts, *J*-couplings, and Student-t5 calibrated `±σ` uncertainties via embedded `NMRexp` GNN v1 ensembles (with optional `solvent` and honest `literature-rule-v1` fallback; external bundle verification is CLI-only via `ferric heteronuclei`) |
| `conformer_dp4_score` | `stdio` | `ReadOnly` | Compute Boltzmann-averaged 3D conformer shifts (Haigh–Mallion with self-bonded aromatic H exclusion, McConnell anisotropy, smooth $C^1$ Grant–Cheney taper) and `DP4` / `DP4+` stereoisomer posteriors |

### Pure-Rust 3D Conformer Generator & Per-Atom Familiarity Check

See [Chapter 14 §7–8](14-structure-elucidation-and-heteronuclei.md) for the pure-Rust distance-geometry + UFF-inspired 3D conformer generator (`nmr-core::chem_analyt::conformer_gen`, exposed across `ferric conformers`, Python `generate_conformers`, MCP `generate_3d_conformers`, and the GUI **Generate 3D Conformers (SDF/XYZ)** action) and the per-atom unfamiliar-chemistry check (`nmr-core::chem_analyt::familiarity`, lazy-loaded on `wasm32` as `models/nmr_familiarity_v1.bin`).
