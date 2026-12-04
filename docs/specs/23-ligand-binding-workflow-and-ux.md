# 23. Cohesive Ligand-Binding, Titration ($K_d$), Overlay UX & Vector PDF Export

## Provenance & Scope
Original clean-room architectural specification grounded in peer-reviewed NMR spectroscopy literature (Williamson *Prog. Nucl. Magn. Reson. Spectrosc.* 2013; Waudby et al. *Sci. Rep.* 2016; Fielding *Prog. Nucl. Magn. Reson. Spectrosc.* 2007) and existing Ferric subsystems (`spectrum.rs`, `csp.rs`, `titration_2d.rs`, `workbook.rs`, `contour_painter.rs`, `dynamics_panel.rs`, `mol3d_overlay.rs`, `mol3d_viewer.rs`, `octet_render/svg_pdf.rs`, `mcp_bridge.rs`).

## Motivation
Routine protein–ligand NMR workflows (single-point covalent/slow-exchange screening, multi-point fast/slow titrations for $K_d$ determination, control comparisons, 3D pocket mapping on experimental PDB structures, and vector PDF figure generation) currently require switching between external scripts and disconnected panels, and suffer from several desktop UX friction points. This specification unifies the entire pipeline natively inside Ferric (`nmr-core`, `nmr-gui`, `nmr-cli`, `mcp_bridge`).

---

## `T28.1` — Desktop Startup, Overlay Color Persistence & Install Docs
1. **Clean Empty Startup (`crates/nmr-gui/src/main.rs`)**:
   - Remove the unconditional `app.load_builtin_demo_suite()` call from `NmrWorkbenchApp::new()` (and silent demo auto-fill in `set_workspace_mode` for DOSY/Metabolomics) on desktop launches.
   - Open an empty, ready-to-drop workspace by default; expose built-in demo loading exclusively via an explicit `--demo` CLI flag, a toolbar/empty-state **"Load Built-in Demo Suite"** button, and `wasm32` browser-showcase builds (preserving headless unit tests that explicitly call `load_builtin_demo_suite()`).
2. **Persist `ol` Custom Colors & Layer Edits (`workbook.rs`, `main.rs`)**:
   - Add `custom_pos_rgba: Option<[f32; 4]>` and `custom_neg_rgba: Option<[f32; 4]>` (alongside `base_level`, `num_levels`, `level_factor`, `show_negative`, `ppm_nudge`) to `Spectrum2DPage`.
   - Sync every adjustment made inside the `ol` Overlay panel immediately back to the matching `Spectrum2DPage`, and restore `custom_pos_rgba` / `custom_neg_rgba` (`custom_color = true`) inside `WorkbookState::build_compatible_overlay_layers` so navigating to another page to adjust contours or settings never overwrites custom overlay colors.
   - Persist `paper_white_canvas` preference (still toggleable anytime via `w t` / `ToggleCanvasTheme`).
3. **Homebrew `--no-quarantine` Cleanup (`README.md`, `docs/manual/index.md`, `debsahu/homebrew-tap`)**:
   - Remove obsolete `--no-quarantine` flag from Homebrew cask install commands and caveats (removed in modern Homebrew); document `brew install --cask ferric` followed by `xattr -dr com.apple.quarantine /Applications/FERRIC.app`.

## `T28.2` — Bruker `pdata/*/title` Metadata & Noise-Normalized Multi-Spectrum Overlays
1. **Read & Surface `title` (`nmr-core::spectrum`, `classify.rs`, `workbook.rs`, `mcp_bridge.rs`)**:
   - Read `pdata/<procno>/title` during Bruker `1r`/`2rr`/`3rrr` ingest (gracefully handling absent `title` files), store raw and single-line title strings on `Spectrum2D` / `Spectrum2DPage.subtitle`, display them in workbook tabs, overlay rows (`ol`), and figure legends, and expose them in `get_workbench_state` / `inspect_workbench_data`.
2. **Noise-Normalized Contour Floors & Folded-Core Intensity Scaling**:
   - Drive each overlay layer's default floor from its own `σ_MAD` (`noise_ref`) rather than sharing a single raw intensity floor across acquisitions with different `NC_proc` exponents or linewidths.
   - Provide an optional folded-core normalization scale factor (`med(top 50% unperturbed peaks)` vs reference apo spectrum) for multi-tube binding comparisons (`#8` vs `#9` vs `#10`).

## `T28.3` — Sparky/BMRB `.list` Importer & Empirical TROSY↔HSQC Transfer
1. **Sparky Peak List Parser (`nmr-core`)**:
   - Parse `Assignment w1 w2` tables (backbone `N-H` and sidechain e.g. Trp `NE1-HE1`).
2. **Empirical 2D Offset Registration**:
   - Perform global 2D `(Δ¹H, Δ¹⁵N)` translation search + median-residual refinement between an HSQC assignment list and an apo BEST-TROSY spectrum, followed by `linear_sum_assignment` transfer + `2rr` local-maximum shoulder rescue.

## `T28.4` — Unified Fast + Slow/Intermediate Titration & $K_d$ Engine (`nmr-core::csp`, `titration_2d`, `ferric csp`, `dynamics_panel`)
1. **Configurable CSP Metric**:
   - Support `--alpha-n 0.10` ($\sqrt{\Delta\delta_H^2 + (\Delta\delta_N / 10)^2}$) alongside `--alpha-n williamson` (`0.14` non-Gly / `0.20` Gly) in `csp.rs`, `ferric csp`, and `DynamicsStudioTab::LigandCsp`.
2. **Slow-Exchange Quantification & $K_d$ Fitting**:
   - Compute apo-position retention $I_k / I_0$ (with `< 5σ_MAD` noise-floor guard) and noise-guarded minimal CSP to unattributed emerging bound peaks (`SNR >= 9` within amide/indole bounds).
   - Fit 1:1 tight-binding $K_d$ from **both** fast-exchange CSP trajectories (`fit_csp_global_kd`) **and** slow-exchange apo-depletion / bound-growth fractions ($1 - I_{\text{apo}}/I_0$, $I_{\text{bound}}/I_{\text{sat}}$) via `quadratic_bound_fraction([P]_t, [L]_t, K_d)`, while surfacing `titration_2d` regime warnings (`|Δω|/k_ex`).
3. **1-Click Workbook → Titration Studio Flow**:
   - Send checked/overlaid 2D pages straight into `LigandCsp` (pre-filling `[L]_uM` or stoichiometry tags parsed from `title` where present), generating multi-panel slow-exchange apo/bound zoom boxes alongside residue CSP bars and $K_d$ curves.

## `T28.5` — Built-in 3D PDB Linear CSP Scale & Sequence Alignment (`mol3d_overlay`, `mol3d_viewer`)
- Add `ColormapKind::LinearGrayYlOrRd` (`#e2e8f0 → #fef08a → #f59e0b → #ea580c → #b91c1c`), constant-radius cartoon mode (`putty_enabled = false`) for clean CSP heatmaps, fixed `0.00–csp_max_ppm` scale bar legend, and automatic sequence-alignment offset (`BMRB ↔ PDB auth_seq_id`, e.g., `1SXE` `+104` with tag handling) when clicking **"Project CSP -> 3D"**.

## `T28.6` — Pure-Rust Vector PDF & Publication Export (`nmr-core`, `nmr-gui`, `ferric csp`, `mcp_bridge`)
- Extend Ferric's standalone pure-Rust `%PDF-1.4` writer (`octet_render/svg_pdf.rs`) with marching-squares 2D contour extraction to export publication-ready vector PDF + 300-dpi PNG figures (2D overlays with `title` legends and peak labels, slow-exchange zoom grids, CSP/retention profiles, $K_d$ isotherms, and 3D PDB snapshots + PyMOL `.pml` scripts) from GUI, CLI (`ferric csp --report-pdf`), and MCP.
