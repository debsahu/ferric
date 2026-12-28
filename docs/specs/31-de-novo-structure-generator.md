# Spec 31: De Novo Constitutional Structure Generator (`REQUEST_04`, Phase 39)

- **Status:** Approved (Stages 1 & 2 core implemented in `crates/nmr-core/src/chem_analyt/structure_gen.rs`; Stage 3 guided search and CLI/GUI wiring planned).
- **CLI Subcommand (planned):** `ferric generate`
- **Scope Rule:** `docs/specs/03-assignment.md` is unmodified (`0`-byte diff).
- **Target:** Pure `f64` Rust, `wasm32-unknown-unknown` clean, zero GPL/LGPL/RDKit/proprietary source code.

## 1. Clean-Room Literature Provenance

All algorithms in `crates/nmr-core/src/chem_analyt/structure_gen.rs` are clean-room implementations derived exclusively from peer-reviewed literature and standard graph theory:

- **Faulon, J.-L.** (1996). *Stochastic Generator of Chemical Structure. 2. Using Simulated Annealing To Search the Space of Constitutional Isomers.* *J. Chem. Inf. Comput. Sci.* **36**(4), 731–740. (Constitutional graph space formulation, multigraph feasibility bounds, and foundation for Stage 3 guided search.)
- **McKay, B. D.** (1981). *Practical Graph Isomorphism.* *Congressus Numerantium* **30**, 45–87; and **McKay, B. D. & Piperno, A.** (2014). *Practical Graph Isomorphism, II.* *J. Symb. Comput.* **60**, 94–112. (Color refinement, individualization-refinement search tree, and exact canonical labeling for isomorphism-free orderly generation.)
- **Nuzillard, J.-M. & Massiot, G.** (1991). *Logic for structure determination.* *Anal. Chim. Acta* **242**, 37–41. (Incremental construction of molecular graphs constrained by 2D NMR bond-distance correlations.)
- **Elyashberg, M. E., Williams, A. J. & Blinov, K. A.** (2012). *Contemporary Computer-Assisted Approaches to Molecular Structure Elucidation.* Royal Society of Chemistry. (CASE correlation-table encoding, fault-tolerant HMBC `⁴J` violation budgets, ambiguous/overlapped cross-peak sets, and exchangeable-proton handling.)

## 2. Architecture & Phased Plan

| Stage | Scope | Status |
|---|---|---|
| **Stage 1** | Exhaustive orderly canonical multigraph generator for neutral standard-valence molecular formulas | **This phase** |
| **Stage 2** | During-generation constraint propagation (DEPT/edited-HSQC, HSQC, COSY, HMBC, ambiguous sets, required/forbidden fragments, violation budgets) | **This phase** |
| **Stage 3** | Guided / stochastic isomer search (Faulon 1996) auto-selected above the exhaustive cap | **This phase (`structure_gen_guided.rs`)** |
| **Stage 4** | CLI `ferric generate`, `ferric elucidate --generate`, forward 1D/2D NMR scoring via `elucidation.rs`, regioisomer expansion/scaffold restart, Python, MCP & GUI integration | **This phase** |

### 2.1 Auto-Switch Thresholds & Defaults

- **CLI subcommand:** `ferric generate`
- **Stage 1 exhaustive cap:** `<= 8` heavy atoms **and** `<= 5,000` generated isomers. Above either threshold, the workflow auto-switches to Stage 3 guided search (never silently claims exhaustiveness).
- **Default violation budgets:**
  - `max_hmbc_violations = 1` (tolerates one unexpected `⁴J`/`⁵J` long-range HMBC peak or artefact without discarding the true structure).
  - `max_cosy_violations = 0` (strict `1–3` bond `¹H–¹H` coupling by default; configurable for `⁴J` allylic/W-couplings).
- **Determinism:** `seed = 42` default; identical inputs and seed yield identical candidate ordering.
- **Default limits & WASM behavior:** `max_candidates` defaults to `5_000` (reached honestly with `StoppedAtCandidateLimit` on larger unsaturated formulas such as `C8H8` [`7,431` molecules] and `C7H6O2`). `max_time_ms` relies on `std::time::Instant` and is a no-op on `wasm32-unknown-unknown` (a warning is emitted in `result.warnings` if `max_nodes` is unset); WASM/GUI callers should use `max_nodes` or `max_candidates` to bound execution.
- **Stage 2 duplicate tie-break:** when multiple atom assignments map to the same canonical molecule, Stage 2 keeps the best-fitting assignment minimizing `(hmbc_violations + cosy_violations, hmbc_violations, cosy_violations, sorted_warnings)` (with warnings sorted deterministically), guaranteeing order-invariant minimum violation counts for `Exhaustive` runs. When search stops at a limit (`status != Exhaustive`) with active correlations, `violations_are_upper_bounds` is set to `true` and an explicit warning is emitted because a better-fitting assignment may not have been explored.
- **Search ordering & opt-in strained-cage filter:** Stage 2 explores bond vectors with a pure traversal-order heuristic (zero pruning; never removes valid structures unless `exclude_strained_cages` is enabled) sorted by `(exotic_pi, small_ring_closures, Reverse(n_double), deg.saturating_sub(1), Reverse(w_sum), w)`, deferring triple bonds, cumulated double bonds (allenes/ketenes/carbodiimides), and 3-/4-membered ring closures (`dist[i, j] <= 2`) behind conjugated `sp2` double bonds and 5-/6-membered rings or chains. `exclude_strained_cages` (default `false`) optionally prunes unsaturated 3-membered rings and edge-sharing fused 3-membered rings (e.g., bicyclo[1.1.0]butane, tetrahedrane, benzvalene) and emits an explicit warning in `result.warnings`.
- **Molecule counting (not Kekulé graphs):** emitted counts deduplicate Kekulé resonance forms of the same Hückel-aromatic ring via exact McKay canonical labeling over aromatic-normalized bond orders (`4` for aromatic bonds, `1`/`2`/`3` otherwise). For example, both Kekulé forms of `o-xylene`, `o-cresol`, and `1,2,3`-trisubstituted benzenes merge into a single molecule (`C8H10` yields `4,678` unique molecules rather than `4,679` raw Kekulé graphs).
- **SMILES fidelity:** strained bridged/chorded aromatic systems (non-aromatic bond joining two aromatic atoms within the same cycle, e.g. `Cc1cc2[nH]c1-2` and `Cn1c2ccc1=2` in `C5H5N`) emit explicit Kekulé SMILES via `AnalytMol::to_kekule_smiles()` so round-trips remain lossless.

### 2.2 Honest Completeness Reporting (`SearchStatus`)

Every run reports exactly how termination occurred:

- `Exhaustive` — search tree completed without hitting any cap or cancellation.
- `SearchBudgetCompleted` — guided stochastic search finished all configured restarts without hitting a user `max_nodes`, `max_time_ms`, `max_candidates`, or cancel limit (not exhaustive).
- `StoppedAtCandidateLimit` — stopped after collecting `max_candidates` unique canonical isomers.
- `StoppedAtTimeLimit` — stopped after exceeding `max_time_ms`.
- `StoppedAtNodeLimit` — stopped after exploring `max_nodes` search nodes.
- `Cancelled` — stopped cleanly in response to the caller's `AtomicBool` cancel flag.

## 3. Chemical Valence & Formula Conventions

### 3.1 Supported Elements & Standard Neutral Valences

`parse_molecular_formula(hill: &str)` parses Hill-ordered (and general) molecular formulas containing:

| Element | `C` | `N` | `O` | `S` | `P` | `F` | `Cl` | `Br` | `I` | `Si` | `B` | `H` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard neutral valence | `4` | `3` | `2` | `2` | `3` | `1` | `1` | `1` | `1` | `4` | `3` | `1` |

This standard neutral-valence convention matches classic constitutional isomer enumeration (e.g., alkane, alcohol, ether, carbonyl, amine, alkyne, diene, and haloalkane benchmarks). Hypervalent states (`S(IV)`, `S(VI)`, `P(V)`) and formal-charge/zwitterionic forms (e.g., nitro `-NO2`, amine oxides) are intentionally out of scope for Stage 1 neutral enumeration and documented explicitly rather than silently mixed into standard-valence isomer counts.

### 3.2 Structural Validity Invariants

Every emitted `GeneratedStructure` satisfies:

1. **Exact formula conservation:** heavy-atom counts match `formula`, and total implicit hydrogens `sum_i (valence(i) - bond_order_sum(i))` equal `formula.h_count()`.
2. **Valid valence:** every heavy atom satisfies `0 <= bond_order_sum(i) <= valence(i)`.
3. **Connectivity:** the heavy-atom graph is a single connected component (or trivial single-atom molecule such as `CH4`).
4. **Simple multigraph:** no self-loops; pairwise bond orders in `{0, 1, 2, 3}`.
5. **Aromaticity perception:** `AnalytMol::perceive_aromaticity()` runs on emitted molecules via the repository's Hückel `4n + 2` perceiver.
6. **Exact uniqueness:** canonical isomorphism elimination uses McKay-style color refinement + individualization-refinement canonical adjacency matrices (exact graph equality, never heuristic fingerprint or SMILES-only deduplication).

## 4. Stage 2 During-Generation Constraint Propagation

Constraints are enforced **incrementally during search** (not solely as post-filters) so infeasible branches are pruned as soon as partial graph assignments make satisfaction impossible:

1. **Atom multiplicity & H-count domains (`CarbonMultiplicityConstraint`, `AtomConstraint`):**
   - `C` (`0 H`, required bond-order sum `4`), `CH` (`1 H`, sum `3`), `CH2` (`2 H`, sum `2`), `CH3` (`3 H`, sum `1`).
   - Enforced directly as upper/lower degree & bond-order-sum bounds (`remaining_val`, `min_implicit_h`, `max_implicit_h`) on every partial graph.
   - Exchangeable atoms (`OH`, `NH`, `SH`, or `AtomConstraint::exchangeable = true`) bypass strict HSQC/COSY pruning.
2. **Correlation links (`CorrelationLink`):**
   Distances are measured in **heavy-atom graph bonds** (implicit hydrogens sit 1 bond from their parent heavy atom, so the `C–H` bond contributes 1 bond to `J(C, H)` and 2 bonds total to `J(H, H)`):
   - `Hsqc` — 1-bond heteronuclear attachment (`¹H–X` self-attachment when sets overlap, or direct heavy-atom `d == 1` when disjoint).
   - `Cosy` — heavy-atom distance `0..=1` (`2J` geminal / `3J` vicinal `¹H–¹H`; `0` violations allowed by default). If `allow_long_range` is true, heavy-atom distance up to `2` (`4J` allylic/W-coupling) is permitted. `5J` (`d == 3`, e.g. butane `H1–H4`) is always rejected.
   - `Hmbc` — heavy-atom distance `1..=2` (`2J`/`3J` `¹H–¹³C`; `1` violation allowed by default). If `allow_long_range` is true, heavy-atom distance up to `3` (`4J` `¹H–¹³C`) is permitted. `d == 0` (`1J` HSQC) is always rejected.
   - **Ambiguous / overlapping peaks:** each endpoint of a `CorrelationLink` is a candidate set of constraint-node indices (`from_nodes`, `to_nodes`); a link is satisfied if *any* pair `(u, v)` in `from_nodes × to_nodes` meets the distance constraint.
   - **Incremental distance bounds:**
     - Lower bound on shortest path `d_min(u, v)` in any completion of the current partial graph: if `u` and `v` are already at distance `<= D` in the current graph, adding future edges can only *decrease* (never increase) distance. For `HMBC`, `d ∈ {1, 2}` (`2J`/`3J` `C–H`; `d = 0` `1J` excluded; `d = 3` `4J` allowed only with `allow_long_range`). Since vertex-by-vertex construction never adds edges between already-placed vertices, `d = 1` and `d = 2` are preserved permanently; only `d = 0` (`u == v`) immediately violates `HMBC`.
     - Upper bound on shortest path: once the graph becomes saturated/complete (or when remaining unallocated valence budget makes bridging `u` and `v` within `d_hi` impossible), the violation counter increments immediately and prunes the subtree if `hmbc_violations > max_hmbc_violations` or `cosy_violations > max_cosy_violations`.
     - Missing cross-peaks **never** prune any graph.
3. **Substructure fragment constraints (`required_fragments`, `forbidden_fragments`):**
   - Forbidden bond/edge motifs (e.g., `O-O` peroxides, `C#C` triple bonds, or arbitrary small-graph patterns) prune immediately as soon as a partial graph contains a forbidden subgraph match.
   - Required fragments (e.g., carbonyl `C=O`, ester, aromatic ring, or connected bond motif) prune whenever remaining valence budget can no longer complete the required motif.

## 5. Verification Gates

### 5.1 Stage 1 Exact Constitutional Isomer Counts

All counts verified with zero duplicates and exact standard neutral valences:

- **Alkanes:** `CH4` (1), `C2H6` (1), `C3H8` (1), `C4H10` (2), `C5H12` (3), `C6H14` (5), `C7H16` (9), `C8H18` (18), `C9H20` (35).
- **Heteroatom & unsaturated:** `C2H6O` (2), `C3H8O` (3), `C4H10O` (7), `C3H6O` (9), `C4H8O` (26), `C3H6O2` (34), `C2H7N` (2), `C3H9N` (4), `C4H11N` (8), `C4H6` (9), `C5H8` (26), `C3H5Cl` (4), `C2H4Cl2` (2), `C3H6Cl2` (4), `C2H4O` (3), `C2H6S` (2).

### 5.2 Stage 2 Soundness, Robustness, Pruning & Determinism

- **Soundness:** true structure never eliminated on noise-free constraints across `>= 15` diverse molecules (linear, branched, cyclic, aromatic, carbonyl, ester, amide, amine, alcohol, ether, halogen).
- **Noise / `⁴J` robustness:** injected missing cross-peaks + `⁴J` HMBC links; true structure survives with `max_hmbc_violations = 1` (and is pruned or warned at `0`).
- **Pruning proof:** Stage 2 explores strictly fewer `nodes_explored` than Stage 1 exhaustive on the same molecular formula.
- **Honest truncation:** low `max_candidates` / `max_nodes` yield `StoppedAtCandidateLimit` / `StoppedAtNodeLimit`; triggered `AtomicBool` yields `Cancelled`.
- **Determinism:** identical input + `seed` produces identical candidate ordering.
