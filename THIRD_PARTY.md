# Third-Party Dependencies & Data Provenance

**FERRIC** is released under the **MIT License** (`LICENSE`). Every dependency in the workspace is audited via `cargo metadata --format-version 1` and `Cargo.lock` against the `AGENTS.md` licence allowlist:

- **Allowed**: `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `Apache-2.0`, `ISC`, `Zlib`.
- **Forbidden**: `GPL`, `AGPL`, non-commercial licences, unlicensed code (`LGPL` / `MPL-2.0` / `EPL` require explicit maintainer approval; **none** are used).

---

## 1. Direct Workspace Dependencies

| Crate | Version | SPDX Licence | Used in | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` | `nmr-core` | Serialization traits for chemical shift prior tables |
| `serde_json` | `1.0.154` | `MIT OR Apache-2.0` | `nmr-core`, `nmr-gui` | JSON reader/writer for BMRB prior tables and Octet `.oct` scenes |
| `bytemuck` | `1.25.2` | `Zlib OR Apache-2.0 OR MIT` | `nmr-gpu`, `nmr-gui` | Zero-copy POD struct casting for GPU uniform & storage buffers |
| `pollster` | `0.4.0` | `Apache-2.0 OR MIT` | `nmr-gpu` | Minimal single-threaded executor for headless `wgpu` initialization |
| `wgpu` | `30.0.1` | `MIT OR Apache-2.0` | `nmr-gpu`, `nmr-gui` | Cross-platform WebGPU / Metal / Vulkan / DX12 compute & rendering |
| `eframe` | `0.37.0` | `MIT OR Apache-2.0` | `nmr-gui` | Native (`winit`) & WebAssembly (`WebRunner`) GUI shell |
| `wasm-bindgen` | `0.2.130` | `MIT OR Apache-2.0` | `nmr-gui` (`wasm32`) | Rust/WebAssembly JavaScript interop bindings |
| `wasm-bindgen-futures` | `0.4.80` | `MIT OR Apache-2.0` | `nmr-gui` (`wasm32`) | Async Rust `Future` to JavaScript `Promise` bridge |
| `web-sys` | `0.3.107` | `MIT OR Apache-2.0` | `nmr-gui` (`wasm32`) | Browser DOM, `<canvas>`, and `Performance.now()` Web APIs |

---

## 2. Key Transitive Workspace Crates (`Cargo.lock` Audit)

All 333 resolved packages (329 external crates) in `Cargo.lock` were audited via `cargo metadata --format-version 1`. Zero `GPL-only`, `AGPL`, `LGPL-only`, or `MPL-2.0` crates are present.

| Crate Family | Version(s) | SPDX Licence | Notes |
| :--- | :--- | :--- | :--- |
| `egui`, `egui-wgpu`, `egui-winit`, `epaint`, `emath`, `ecolor` | `0.37.0` | `MIT OR Apache-2.0` | Immediate-mode GUI layout, vector tessellation, and `wgpu` render pass integration |
| `arboard`, `smithay-clipboard`, `wl-clipboard-rs` | `3.7` / `0.7` / `0.9` | `MIT OR Apache-2.0` / `MIT` | Cross-platform desktop OS clipboard support enabled via `eframe`'s `clipboard` feature (`arboard` on macOS/Windows/X11/Wayland + `smithay-clipboard` on Linux Wayland) |
| `wgpu-core`, `wgpu-hal`, `wgpu-types`, `naga` | `30.0.1` | `MIT OR Apache-2.0` | WebGPU validation layer, Metal/Vulkan/DX12/GLES HAL backends, and WGSL shader compiler |
| `winit`, `raw-window-handle`, `cursor-icon` | `0.30` / `0.6` / `1.2` | `Apache-2.0` / `MIT OR Apache-2.0 OR Zlib` | Cross-platform desktop windowing & input events |
| `js-sys`, `web-time` | `0.3.107` / `1.1.0` | `MIT OR Apache-2.0` | WebAssembly JS standard objects and browser time bindings |
| `parking_lot`, `lock_api`, `smallvec`, `hashbrown`, `indexmap` | `0.12` / `0.4` / `1.16` / `0.17` / `2.14` | `MIT OR Apache-2.0` | Synchronization primitives and compact data structures |
| `bytemuck_derive`, `objc2-*`, `dispatch2`, `foldhash`, `slotmap`, `zlib-rs` | various | `Zlib` / `Zlib OR Apache-2.0 OR MIT` | macOS Metal Objective-C bindings, fast hashing, and arena maps |
| `zerocopy`, `moxcms`, `pxfm`, `num_enum` | `0.8` / `0.1` / `0.7` | `BSD-2-Clause` / `BSD-3-Clause` (with `MIT`/`Apache-2.0`) | Safe byte transmutation and color/math helpers |
| `libloading` | `0.8.9` | `ISC` | Dynamic shared library loader for Vulkan/windowing backends |

### Transitive Multi-Licence & Platform-Specific Notes

1. **Dual/Multi-licensed crates with copyleft alternatives** (`self_cell 1.3.0`: `Apache-2.0 OR GPL-2.0-only`; `r-efi 5.3.0`/`6.0.0`: `MIT OR Apache-2.0 OR LGPL-2.1-or-later`): Used strictly under their **`Apache-2.0` / `MIT`** licence election.
2. **Bundled GUI fonts (`epaint_default_fonts 0.37.0`)**: Licensed `(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0` (covers the embedded Hack, NotoEmoji, and Ubuntu proportional/monospace UI font glyphs shipped by `eframe`'s `default_fonts` feature).
3. **Unicode character tables (`unicode-ident 1.0.27`, `unicode-properties 0.1.5`)**: Licensed `(MIT OR Apache-2.0) AND Unicode-3.0` (permissive OSI-approved Unicode Data Files licence).
4. **Windows-only clipboard bindings (`clipboard-win 5.4.3`, `error-code 3.4.0`)**: Licensed `BSL-1.0` (Boost Software License 1.0); target-gated to `cfg(windows)` via `arboard` and not compiled on macOS, Linux, or `wasm32-unknown-unknown`.

---

## 3. Public Scientific Data Provenance & Attribution

All empirical chemical-shift priors, topology tables, torsion/secondary-shift corpora, AlphaFold reference models, and real-protein benchmark fixtures derive exclusively from open scientific repositories under permissive public-domain (`CC0 1.0`), attribution (`CC-BY-4.0`), or open archival access policies:

- **RCSB Protein Data Bank (PDB) & Chemical Component Dictionary (CCD)** (<https://www.wwpdb.org/>): Public-domain / **CC0 1.0 Universal** macromolecular coordinate depositions (`data/pdb_refs/*.pdb`, `data/fixtures/*.pdb`, and backbone torsion/$\text{C}^\alpha$ coordinates in `data/torsion_db/torsion_corpus.tsv`) and standard amino-acid covalent atom nomenclature (`IUPAC` / `NMR-STAR v3.2`). Full wwPDB CC0 1.0 licence text is archived in [`.licenses/pdb_database_LICENSE.txt`](.licenses/pdb_database_LICENSE.txt).
- **Biological Magnetic Resonance Data Bank (BMRB & BMRB-BMSE Metabolomics Archive)** (<https://bmrb.io/>, <https://bmrb.io/metabolomics/>, <https://api.bmrb.io/v2/>; Ulrich, E. L. et al., *Nucleic Acids Res.* **2008**, 36, D402–D408; Hoch, J. C. et al., *Nucleic Acids Res.* **2023**, 51(D1), D368–D376): **Public Domain (free access; citation requested)** — BMRB's official mission statement on <https://bmrb.io/> states that it *"disseminates (worldwide in the public domain)"* NMR spectral and quantitative data free of charge (hosted at UConn Health, `© UConn Health`, wwPDB core archive partner; please cite Ulrich et al. 2008 / Hoch et al. 2023 when publishing results derived from BMRB data). Powers the amino-acid chemical-shift priors (`data/priors/PROVENANCE.md`), torsion/secondary-shift corpus (`data/torsion_db/PROVENANCE.md`), benchmark fixtures (`data/benchmark/manifest.tsv`, `data/benchmark/real_manifest.tsv`), the built-in offline `BMRB-BMSE` aqueous `1H`/`13C` compact metabolite index (`crates/nmr-core/src/metabolite_db.rs`, live-verified against `https://api.bmrb.io/v2/entry/<bmse_id>`), and opt-in desktop `BMRB v2` REST API queries. Strictly no HMDB or Chenomx data or libraries are bundled or consulted.
- **Natural Products Magnetic Resonance Database (`NP-MRD`, `CC-BY-NC-4.0`)** (<https://np-mrd.org/>; Wishart, D. S. et al., *Nucleic Acids Res.* **2022**, 50(D1), D665–D677): Distributed under **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)**. Verbatim `https://np-mrd.org/about` licence notice (via Wayback Machine `2026-11-15` snapshot, accessed `2026-12-14` while live `np-mrd.org/about` timed out): *"This work is licensed under a Creative Commons Attribution-NonCommercial 4.0 International License. This means that our data can be used in derivative works as long as proper attribution is given to the source of the data, but these derivative works may not be used for commercial purposes."* FERRIC bundles no NP-MRD data and excludes it from model training; referenced solely via its direct web search portal URL (`https://np-mrd.org/`) in `crates/nmr-core/src/metabolite_db.rs` and the metabolomics UI/CLI.
- **UniProtKB, CATH / Gene3D & PDBe SIFTS Classification Metadata (`CC-BY-4.0`)**:
  - **UniProt Consortium** (<https://www.uniprot.org/>; The UniProt Consortium, *Nucleic Acids Res.* **2023**, 51, D523–D531): UniProtKB primary accessions (`uniprot_id` column in `data/torsion_db/torsion_corpus.tsv` and `data/torsion_db/benchmark_refs.tsv`) are licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**.
  - **CATH Protein Structure Classification Database** (<https://www.cathdb.info/>; Sillitoe, I. et al., *Nucleic Acids Res.* **2021**, 49, D266–D273) & **PDBe SIFTS** (<https://www.ebi.ac.uk/pdbe/docs/sifts/>; Dana, J. M. et al., *Nucleic Acids Res.* **2019**, 47, D482–D489): CATH homologous superfamily (`family_id`, `C.A.T.H`) and topology fold (`topology_id`, `C.A.T`) identifiers mapped via PDBe SIFTS in `data/torsion_db/torsion_corpus.tsv` and `data/torsion_db/benchmark_refs.tsv` are licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**.
  - Accordingly, `data/torsion_db/torsion_corpus.tsv` (`129` chains, `13,647` residues) and `data/torsion_db/benchmark_refs.tsv` are **composite datasets**: the underlying wwPDB atomic coordinates are `CC0 1.0`, BMRB chemical shifts are **Public Domain (free access; citation requested; `© UConn Health`)**, and the embedded UniProt, CATH, and PDBe SIFTS identifier columns carry **`CC-BY-4.0`** attribution (`21.W1:P2-4`).
- **AlphaFold Protein Structure Database (`AFDB`, `CC-BY-4.0`)** (<https://alphafold.ebi.ac.uk/>; Jumper, J. et al., *Nature* **2021**, 596, 583–589; Varadi, M. et al., *Nucleic Acids Res.* **2022**, 50, D439–D444; **2024**, 52, D368–D375): Predicted mmCIF coordinates (`_ma_qa_metric_local` `pLDDT`) and Predicted Aligned Error (`PAE`) JSON matrices stored under `data/afdb/` (`AF-P0CG48-F1-model_v6.cif` and `AF-P0CG48-F1-predicted_aligned_error_v6.json`; see [`data/afdb/PROVENANCE.md`](data/afdb/PROVENANCE.md)) are distributed by EMBL-EBI and Google DeepMind under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**.
- **NMRShiftDB2 Open Content Data (`CC0 / Open Content Data`)** (<https://nmrshiftdb.nmr.uni-koeln.de/>; <https://sourceforge.net/projects/nmrshiftdb2/>; Steinbeck, C., Krause, S. & Kuhn, S., *J. Chem. Inf. Comput. Sci.* **2003**, 43, 1733–1739; Kuhn, S. & Schlörer, N. E., *Magn. Reson. Chem.* **2015**, 53(8), 582–589): Community-contributed organic chemical structures and NMR spectra distributed under the **NMRShiftDB2 Open Content Data / CC0 public-domain license** (`nmrshiftdb2withsignals.sd`). Strictly experimental ${}^{1}\text{H}$ and ${}^{13}\text{C}$ records (`44,279` records across `41,136` unique `InChIKey-14` structures; all `8,302` records flagged as calculated rejected; `0` overlap with the `449` sealed holdout keys in `docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt`) were used to train the pure-Rust `FERRIC_NMRGNN_V2` (`e3c_shared_dual`) weight bundle (`crates/nmr-core/data/nmr_gnn_v2.bin`, `2,664,098 B`, SHA-256 `c48c174e4000ceec9675247515c15058fe1ea8054e07c702519a58b77f38e62b`), construct the train-only pruned `ONMR v2` HOSE table (`crates/nmr-core/data/nmr_hose_v2.onmr`, `1,953,814 B`, SHA-256 `6b6c90437b1c674d84700b19de960193d5b9044b11471e7a1d70141e59638ecf`), and build the train-only Bemis-Murcko scaffold hash table (`crates/nmr-core/data/nmr_train_scaffolds_v2.bin`, `68,408 B`, SHA-256 `74394cac8d3f3b4d7921a9392f0d1ed6b9f0dcbb13b46eb70cf8fef301fc5b51`) per `docs/specs/22-small-molecule-nmr-prediction.md`.
- **`T25.2a` Sealed Open Experimental Holdout Sources (`docs/benchmarks/v0191_sealed_holdouts_manifest.json`)**: Pre-registered post-2024 experimental small-molecule ${}^{1}\text{H}$/${}^{13}\text{C}$ evaluation cohorts (`Holdout A` for `v0.19.2`: `259` records / `225` unique standard `InChIKey-14`; `Holdout B` for `v0.20.0`: `262` records / `224` unique standard `InChIKey-14`; spectra kept strictly sealed outside the repository, with `449` excluded standard IUPAC `InChIKey-14` keys listed in `docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt`), curated exclusively from permissive open sources:
  - **Edmond Open Research Data (`doi:10.17617/3.CBCNQG`, `CC-BY-4.0`)** (<https://doi.org/10.17617/3.CBCNQG>, published `2026-06-01`): Distributed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)** (`170` Holdout A + `172` Holdout B records across `275` unique `InChIKey-14`).
  - **BMRB 2025-2026 Small-Molecule & Metabolomics Entries (`Public Domain`)** (<https://bmrb.io/>, entries `31255`, `31256`, `52894`, `52965`, `52986`, `52987`, `52988`, `52990`, `52991`, `52993`, `53041`, `53707`, `53708`): Disseminated under BMRB's **Public Domain** open-archive policy (free access, `© UConn Health`, citation requested; `7` Holdout A + `6` Holdout B records across `12` unique `InChIKey-14`: `7` A + `5` B).
  - **Zenodo `19458261` (`CC-BY-4.0`)** (<https://zenodo.org/records/19458261>, published `2026-04-07`, Griselimycin): Distributed under **`CC-BY-4.0`** (`2` Holdout B records / `1` unique `InChIKey-14`).
  - **Open-Access `CC-BY-4.0` Literature NMR Deposits (2025-2026)** (32 peer-reviewed `CC-BY-4.0` articles across *Natural Products and Bioprospecting*, *Marine Drugs*, *Beilstein J. Org. Chem.*, and *Scientific Reports* enumerated by DOI in `docs/benchmarks/v0191_sealed_holdouts_manifest.json`): Distributed under **`CC-BY-4.0`** (`82` Holdout A / `81` unique `InChIKey-14` and `80` Holdout B / `79` unique `InChIKey-14`, excluding Zenodo `19458261` which shares the remaining `1` `InChIKey-14`).
  - **Live Post-Cutoff `NMRShiftDB2` Entries (`Open Content Data`)** (<https://nmrshiftdb.nmr.uni-koeln.de/>, molecule IDs `80042293`, `80042294`, post-`2026-03-15`): Distributed under **`NMRShiftDB2 Open Content Data`** (`2` Holdout B records / `1` unique `InChIKey-14`).
- **External Benchmark Only: `NMRNet` (Non-Bundled Reference Baseline)** (<https://github.com/Colin-Jay/NMRNet>, **MIT License**; Xu, F. et al., *Nat. Comput. Sci.* **2025**, 5(4), 292–300, `10.1038/s43588-025-00783-z`, `arXiv:2408.15681`; pretrained weights and datasets via **Zenodo** `13317524` & `19142375`, **CC-BY-4.0**): Evaluated strictly externally in offline Python scripts (`ZERO_LEAKAGE_SHARED_TEST` and `NEW_2024_EXTERNAL_NMRNET_TEST`) for clean-room accuracy, runtime, and memory comparison. Zero NMRNet weights, architectures, or code are embedded, adapted, or linked in FERRIC crates or binaries.
- **Synthetic Test Fixtures (`data/fixtures/synthetic_ubiquitin.str`)**: Clean-room synthetic 76-residue ubiquitin chemical shift table generated from random-coil priors for deterministic unit, GPU parity, and CI regression testing.

---

## 4. Adapted Open-Source Algorithm Attribution

- **Octet-Draw** (<https://github.com/SamChemMan/Octet-Draw>, Copyright (c) 2026 Sam Ellis, **Apache-2.0**): Chemical graph/stereochemistry layout (`octet_mol`), 1D ¹H/¹³C NMR & exact-mass/IUPAC analytical engines (`octet_analyt`), publication-quality ACS/RSC/JOC/Angewandte vector & raster 2D chemical rendering (`octet_render`), and interactive `egui` canvas workflows (`octet_canvas`) are adapted into pure Rust under the permissive Apache License 2.0.
- **LEGOLAS** (<https://github.com/roitberg-group/legolas>, Roitberg Group, **MIT License**; Darrows, M. Y., Kodituwakku, D., Xue, J., Pickering, I., Terrel, N. S. & Roitberg, A. E., "LEGOLAS: A Machine Learning Method for Rapid and Accurate Predictions of Protein NMR Chemical Shifts," *J. Chem. Theory Comput.* **2025**, 21(8), 4266–4275, `10.1021/acs.jctc.5c00026`; building on ANI-1 Atomic Environment Vectors, Smith, J. S., Isayev, O. & Roitberg, A. E., *Chem. Sci.* **2017**, 8, 3192–3203, `10.1039/C6SC05720A`): Architectural reference for the clean-room pure-Rust and WebGPU WGSL implementation of the species-resolved ANI-AEV descriptor, per-nucleus ensemble MLP shift predictor, epistemic uncertainty ($\sigma_{\text{ens}}$), and `LEGOLAS-V1` SHA-256 weight bundle codec (`crates/nmr-core/src/legolas_shifts.rs`, `crates/nmr-gpu/src/legolas_gpu.rs`, `crates/nmr-gpu/src/shaders/legolas_aev.wgsl`). No third-party source files or pre-trained weight binaries are vendored; untrained architectures carry `weights_trained = false` and fail closed on prediction until verified trained weights are loaded.
- **FID-Net** (<https://github.com/gogulan-k/FID-Net>, Gogulan Karunanithy (2021), **MIT License**; Karunanithy, G. & Hansen, D. F., "FID-Net: A versatile deep neural network architecture for NMR spectral reconstruction and virtual decoupling," *J. Biomol. NMR* **2021**, 75, 179–191, `10.1007/s10858-021-00366-w`): Architectural reference for the clean-room pure-Rust and WebGPU WGSL dilated 1D convolutional NMR time-domain reconstruction, denoising, and virtual-decoupling engine (`crates/nmr-core/src/fidnet.rs`, `crates/nmr-gpu/src/fidnet_gpu.rs`). No third-party source files or pre-trained HDF5 weight binaries are vendored.

---

## 5. Brand Assets & Wordmark Provenance

- **FERRIC Brand Suite (`docs/assets/brand/`)**: All icons (`ferric-icon.svg`, `ferric-icon-mono.svg`, `favicon.svg`, `favicon-32.png`), header lockups (`ferric-logo-light.svg`, `ferric-logo-dark.svg`), social preview (`ferric-social-preview.png`), and the `"FERRIC"` geometric `<path>` wordmark (`ferric-wordmark.svg`) are original works generated deterministically by `scripts/render_ferric_brand.py` under the project's **MIT License** (`LICENSE`). Zero external or proprietary OS fonts are referenced or embedded.

---

## External Optional Subprocess Tools (Not Linked or Distributed)

- **`ffmpeg` / `ffprobe` (`docs.yml` CI & optional `--render-videos`)**: Never linked into or distributed with FERRIC binaries. Invoked strictly as an external OS subprocess (`Command::new("ffmpeg")` stdin raw RGB24 pipe) only when the user passes `--render-videos` to `ferric export-tour`, and installed on CI runners via `apt-get` in `.github/workflows/docs.yml`. Standard system `ffmpeg` packages combine `FFmpeg` (LGPL-2.1+ or GPL-2.0+ depending on distributor build flags), `libvpx` (BSD-3-Clause, `.webm` VP9), and `libx264` (GPL-2.0+, `.mp4` H.264). Without `ffmpeg` on `PATH`, `ferric export-tour` still exports `.tour.json` and deterministic `1280×720` PNG keyframes cleanly.
