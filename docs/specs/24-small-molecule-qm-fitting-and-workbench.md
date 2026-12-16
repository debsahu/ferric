# 24. Intuitive Small-Molecule Sketch-to-Predict Workbench & General N-Spin Signed-J QM Multiplet Fitting (`v0.20.0`, Phase 30)

## 1. Provenance & Scope
Original clean-room architectural specification grounded in peer-reviewed NMR spectroscopy, numerical linear algebra, and cheminformatics literature:
- **Exact Nuclear Spin-1/2 Quantum Mechanics**: Pople, J. A.; Schneider, W. G.; Bernstein, H. J. (*High-Resolution Nuclear Magnetic Resonance*, McGraw-Hill, **1959**, Ch. 6: Zeeman-basis $M_z$-blocked secular Hamiltonian & electric-dipole transition intensities).
- **Iterative Spin-Parameter Least Squares**: Castellano, S.; Bothner-By, A. A. (*J. Chem. Phys.* **1964**, 41, 3863-3869: LAOCOON-style iterative refinement of chemical shifts and signed $J$ couplings).
- **Multiplet Tree Analysis & Second-Order AB Peeling**: Hoye, T. R.; Hanson, P. R.; Vyvyan, J. R. (*J. Org. Chem.* **1994**, 59, 4096-4103); Hoye, T. R.; Zhao, H. (*J. Org. Chem.* **2002**, 67, 4014-4016).
- **Symmetric Eigensolvers & Damped Nonlinear Least Squares**: Wilkinson, J. H. (*The Algebraic Eigenvalue Problem*, Clarendon Press, **1965**: Householder tridiagonalization + implicit QL with Wilkinson shift); Levenberg, K. (*Q. Appl. Math.* **1944**, 2, 164-168); Marquardt, D. W. (*SIAM J. Appl. Math.* **1963**, 11, 431-441); Golub, G. H.; Pereyra, V. (*SIAM J. Numer. Anal.* **1973**, 10, 413-432: variable projection of linear scale and baseline parameters).
- **NMR Assignment & Ambiguity Standards**: Ulrich, E. L. et al. (BMRB / NMR-STAR v3.2, *J. Biomol. NMR* **2019**: resonance entities, ambiguity classes, and stereospecific non-overclaiming).

**Goals**: Deliver an intuitive, offline, zero-dependency Pure-Rust workbench connecting (1) effortless 2D chemical drawing (`octet_canvas`) with live sub-10 ms debounced GNN+HOSE NMR prediction, (2) full $N$-spin signed-$J$ second-order quantum-mechanical multiplet fitting (recovering **relative** signs such as negative geminal ${}^2J$ and long-range ${}^nJ$ vs positive vicinal ${}^3J$ up to global $J \to -J$ gauge invariance where strongly coupled lineshapes break $\Delta\chi^2 \ge 4$, while flagging unidentifiable signs as $|J|$-only), (3) an auditable 3-layer cross-spectrum evidence graph with explicit swap sets, (4) interactive region-lasso selection -> MCP agent collaboration, and (5) self-contained clickable HTML + publication vector PDF assignment dossiers.

**Non-Goals**: Modifying protein backbone scoring semantics in `docs/specs/03-assignment.md`, sending raw experimental data off-machine without user invocation, or adding GPL/AGPL dependencies.

---

## 2. General $N$-Spin Signed-$J$ Quantum-Mechanical Multiplet Fitter (`T30.1`)
1. **Spin-System Model (`crates/nmr-core/src/qm_multiplet.rs`)**:
   - `QmSpinSystem` holds `spins: Vec<QmSpin>` (`1..=MAX_QM_SPINS = 10` spins, each with `label`, `shift_ppm`, `active: bool`), `couplings: Vec<QmCoupling>` (`spin_i < spin_j`, signed `j_hz` in Hz), and `field_mhz: f64` (`> 0`). `active = false` denotes a passive heteronuclear (different-isotope) spin contributing purely secular $\pm J/4$ splittings (`I_z S_z`, no flip-flop mixing, excluded from observe-axis shifts and shift fitting); homonuclear spins inside or near the window must set `active = true`.
   - All parameters are validated fail-closed (`EmptyOrInvalidSpectrum`, `InvalidParameter`) before constructing matrices.
2. **$M_z$-Blocked Hamiltonian & Householder+QL Diagonalization**:
   - Partition computational basis states $s \in \{0, \dots, 2^N - 1\}$ into symmetry-conserving blocks indexed by total spin-up count $k = \text{popcount}(s) \in [0, N]$ (max block dimension $\binom{10}{5} = 252$).
   - Within block $k$, diagonal entries use relative observe shifts centered on active spins only ($\nu_i = (\delta_i - \bar{\delta}_{\text{active}}) \cdot \text{field\_mhz}$ for `active = true`, `0.0` for `active = false`) plus secular couplings $\sum_{i<j} J_{ij} m_{s,i} m_{s,j}$ ($m_{s,i} = \pm 1/2$); off-diagonal secular flip-flop terms ($+J_{ij}/2$ whenever $s_i \ne s_j$) are included strictly for homonuclear active-active spin pairs (`active_i && active_j`).
   - Diagonalize each real symmetric $M_z$ block deterministically via pure-Rust Householder tridiagonalization followed by implicit QL with Wilkinson shifts (no heap churn or `wasm32`-incompatible calls).
   - Transition intensities between eigenstates $(p \in k, q \in k+1)$ equal $|\langle \psi^{(k)}_p | \sum_{i \in \text{active}} I_{-, i} | \psi^{(k+1)}_q \rangle|^2 / 2^{N-1}$, preserving $\sum I_{p,q} = N_{\text{active}}$.
3. **Pseudo-Voigt Lineshape, VarPro LM & Statistical Sign Identifiability**:
   - Synthesize spectra as weighted sums of unit-height area-coherent pseudo-Voigt profiles parameterized by FWHM ($\text{Hz}$) and Gaussian mixing fraction $\eta \in [0, 1]$, plus optional linear baseline (`offset + slope * (ppm - ppm_mid)`).
   - At each LM evaluation of nonlinear parameters (active $\delta_i$, signed $J_{ij}$, `fwhm_hz`, optional `gaussian_fraction`), project optimal linear `scale` and linear baseline terms via exact 3x3 normal-equation elimination.
   - When `try_sign_flips` is enabled on multi-coupling systems ($N \ge 3$) and primary fit residual exceeds a tight noise threshold, automatically probe single-coupling sign inversions $J \to -J$ (and pairwise flips when `3 <= |E| <= 4`), keeping the global minimum-residual solution (resolving exact global $J \to -J$ or passive $m_X \to -m_X$ ties by minimal sign reversals from the initial guess).
   - `assess_sign_identifiability` (enabled by default) then tests each coupling `k` via a sign-flipped constrained refit ($\Delta\chi^2 = (\text{SSE}_{\text{flip}} - \text{SSE}_{\text{best}}) / s^2$), emitting per-coupling `CouplingSignStatus::{Determined, GaugeRelative, Undetermined}` (`GaugeRelative` when $\Delta\chi^2 \ge 4.0$, `Undetermined` / `|J|`-only when $\Delta\chi^2 < 4.0$, such as `J_AB` in `ABX` with passive `X` or `AB` doublets) and an explicit global sign convention label (e.g., `"relative signs; global sign fixed so that Ha-Hx > 0"`).

---

## 3. Effortless 2D Sketch-to-Predict & Unified 3-Zone Workbench (`T30.2`, `T30.3`)
1. **Low-Friction 2D Sketching (`T30.2`)**:
   - Single-keystroke heteroatom assignment (`C`, `N`, `O`, `S`, `P`, `F`, `L` Cl, `B` Br, `I`), quick template rings (benzene, cyclohexane, cyclopentane, pyridine) and functional-group sprouts, smooth pointer bond-dragging/toggling, hotkey legend, and one-step SMILES/MOL/CDXML paste.
   - Debounced pure-Rust prediction pipeline triggers `< 10 ms` GNN+HOSE `1H`/`13C` prediction on structure or solvent edits (`wasm32`-safe using egui monotonic frame time, zero `std::time::Instant`) and updates the simulated 1D trace and peak table live.
2. **Unified 3-Zone Studio (`T30.3`)**:
   - **Zone 1 (Main 1D Canvas)**: Overlay `Measured`, `Fitted trace`, and aligned `Residual` difference curve with crisp visual toggles and bidirectional hover/click selection.
   - **Zone 2 (Right Inspector)**: Interactive 2D structure with bidirectional atom <-> 1D peak <-> 2D HSQC cross-peak highlight rings, compact provisional fit diagnostics (RMS residual, H-count discrepancies, unassigned lines), and zoomed **Signal detail** card displaying signed-$J$ couplings and 1-click **Refine** (`fit_qm_multiplet`).
   - **Zone 3 (Bottom Tabbed Drawer)**: Coordinated **Signals / Peaks / Integrals / Assignments / Residuals / Simulation** tabs with inline residual sparklines and 1-click zoom-to-signal.

---

## 4. Auditable Cross-Spectrum Evidence Graph & Ambiguous Swap Sets (`T30.5`)
1. **Three-Layer Relational Model (`crates/nmr-core/src/evidence_graph.rs`)**:
   - **Observations (`SpectralObservation`)**: Anchored `Point1D`, `Region1D`, or `CrossPeak2D` coordinates across `1H`, `13C`, `HSQC`, `HMBC`, `COSY`, `NOESY`, `TOCSY`, `DEPT135`, with experiment title, multiplet/fit metrics, and explicit `ReferencingAudit` (reference compound, F2/F1 offsets, notes).
   - **Resonance Entities (`ResonanceEntity`)**: Shared spin/resonance identities decoupling spectral peaks from molecular atom numbers.
   - **Molecular Targets (`MolecularTarget`) & Links (`AssignmentLink`, `AssignmentAlternativeSet`)**: Support `Exact`, `Collective`, and `Ambiguous` assignments plus mutually exclusive swap sets (e.g., unresolved diastereotopic `CH2` protons, geminal methyls, or competing regioisomers) without overclaiming unobservable stereochemistry.
2. **Referential Integrity Validator**:
   - Deterministic `EvidenceGraph::validate()` enforces unique IDs, zero dangling IDs, finite shifts/`0..=1` confidences, non-duplicate swap-set candidates (`>= 2`), and mutual exclusion between active swap sets and `Exact` direct links on the same resonance or target.
   - Safe mutators refuse non-cascade deletion of referenced entities; `from_octet_assignments` bridges directly from `octet_assign::AutoAssign1DResult`.

---

## 5. Interactive Region-Lasso -> Agent MCP Context Loop (`T30.6`)
- Users drag a 1D or 2D region lasso on the spectral canvas capturing exact ppm windows, measured/fitted/residual statistics, nearby QM multiplet fits, and linked evidence entities/atoms.
- Surface active selection state and evidence-editing actions through `ferric-workbench` MCP (read-only vs read-write authorization enforced) alongside 1-click **"Copy Selection Context"**, keeping all spectral math 100% local and offline.

---

## 6. Self-Contained Clickable Assignment Dossier (`T30.7`)
- Export a single-file, zero-CDN interactive HTML5/SVG dossier (`crates/nmr-core/src/dossier_export.rs`) and matching publication vector `%PDF-1.4` report (`crates/nmr-core/src/fig_pdf.rs`) featuring embedded 2D structure SVG, zoomable spectral views, bidirectional atom <-> multiplet <-> 2D correlation highlighting, explicit ambiguous/swap-set badges, and an unassigned residual audit.

---

## 7. Quantitative Gates & CLI / Manual Integration (`T30.4`)
- `qm_multiplet` matches analytical `AB`, `ABX`, `AB2`, and `AA'BB'` Hamiltonians to `< 0.02 Hz` / `< 1e-4` normalized intensity, recovers **relative** signs of coupled negative geminal ${}^2J$ and long-range ${}^4J$ spins in strongly coupled $N \ge 3$ systems up to global $J \to -J$ gauge ($R^2 > 0.999$), and flags unidentifiable couplings (such as `J_AB` in passive-`X` `ABX`) honestly as `Undetermined` (`|J|` only).
- `evidence_graph` rejects all dangling links, conflicting direct+alternative assignments, and invalid swap sets, while round-tripping losslessly via JSON.
- Both CLI multiplet fitting and dossier export integrate cleanly with `crates/nmr-cli`, `crates/nmr-gui`, `wasm32-unknown-unknown`, `check_docs_cli_flags.py --check`, `build_docs_manual.py --check`, and `AGENTS.md` non-regression solver gates (`0`-byte diff on `docs/specs/03-assignment.md`).
