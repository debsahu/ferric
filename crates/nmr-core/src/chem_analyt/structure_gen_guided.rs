//! Clean-room Stage 3 guided/stochastic constitutional isomer generator (Faulon 1996)
//! and Stage 4 closed-loop de novo elucidation bridge integrating with Phase 38
//! `elucidation.rs` and `isomer_search.rs`
//! (`docs/specs/31-de-novo-structure-generator.md`, `REQUEST_04` / Phase 39).
//!
//! # Clean-Room Literature Provenance
//! Implemented exclusively from peer-reviewed methods and standard graph theory
//! (zero RDKit, GPL/LGPL, or proprietary source code consulted):
//! - **Faulon, J.-L.** (1996). *Stochastic Generator of Chemical Structure. 2. Using
//!   Simulated Annealing To Search the Space of Constitutional Isomers.*
//!   *J. Chem. Inf. Comput. Sci.* **36**(4), 731–740 (degree-preserving 2-opt edge
//!   displacements, simulated annealing over connected multigraphs, multi-restart search).
//! - **McKay, B. D.** (1981) & **McKay, B. D. & Piperno, A.** (2014) (exact McKay
//!   canonical labeling over aromatic-normalized bond orders for deduplication).
//! - **Nuzillard, J.-M. & Massiot, G.** (1991) (2D NMR correlation distance constraints).
//! - **Elyashberg, M. E., Williams, A. J. & Blinov, K. A.** (2012) (CASE fault tolerance,
//!   ambiguous correlation sets, exchangeable-proton handling, and ranking handoff).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::elucidation::{
    run_elucidation_loop, score_candidate_against_experiment, simulate_candidate_spectra,
    validate_candidate_smiles, CandidateValidationSpec, ElucidationSessionResult,
    ForwardSimulationConfig, ObservedSpectra, ScoringConfig, SuggestionConfig,
};
use crate::chem_analyt::isomer_search::{
    diagnose_elucidation_residuals, enumerate_regioisomers, IsomerExpansionConfig,
    IsomerExpansionResult, ResidualCritique,
};
use crate::chem_analyt::structure_gen::{
    all_pairs_dist_pub, build_generated_structure_pub, build_mol_and_arom_key_pub,
    compile_constraints_pub, effective_arom_bond_flags_pub, element_symbol_pub,
    generate_structures, has_strained_small_ring_cage_at_pub, is_connected_pub,
    validate_formula_feasibility, CompiledLink, CompiledSlot, CompiledStage2, CorrelationKind,
    Formula, GeneratedStructure, SearchStatus, StructureGenConfig, StructureGenError,
    StructureGenResult, LARGE_FORMULA_WARNING_HEAVY_ATOMS,
};
use crate::chem_analyt::AnalytMol;

/// Deterministic SplitMix64 PRNG (pure Rust, zero OS randomness, `wasm32` clean).
#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        for i in (1..len).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Timer abstraction that compiles cleanly on `wasm32-unknown-unknown`.
struct GuidedTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
    max_ms: Option<u64>,
}

impl GuidedTimer {
    fn start(max_ms: Option<u64>) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
            max_ms,
        }
    }

    fn elapsed_ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }

    fn is_expired(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(limit) = self.max_ms {
                return self.start.elapsed().as_millis() as u64 >= limit;
            }
            false
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self.max_ms;
            false
        }
    }
}

/// Configuration for Stage 3 guided simulated annealing search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuidedSearchConfig {
    /// Number of independent deterministic restarts (default `48`).
    pub num_restarts: usize,
    /// Simulated annealing steps per restart (default `5_000`).
    pub steps_per_restart: usize,
    /// Initial annealing temperature (default `12.0`).
    pub initial_temp: f64,
    /// Final annealing temperature (default `0.35`).
    pub final_temp: f64,
    /// Number of consecutive non-improving steps before triggering an early restart.
    pub stall_limit: usize,
}

impl Default for GuidedSearchConfig {
    fn default() -> Self {
        Self {
            num_restarts: 64,
            steps_per_restart: 6_000,
            initial_temp: 8.0,
            final_temp: 0.25,
            stall_limit: 900,
        }
    }
}

/// Options for Stage 4 closed-loop de novo elucidation (`generate -> rank -> expand`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeNovoElucidationConfig {
    /// Maximum number of generated unique isomers passed to Phase 38 scoring (default `64`).
    pub max_rank_candidates: usize,
    /// Run Phase 38 regioisomer expansion + scaffold restart on top ranked candidates.
    pub run_regioisomer_expansion: bool,
    /// Optional explicit regioisomer expansion settings.
    pub expansion_config: IsomerExpansionConfig,
    /// Guided search settings (used when formula exceeds Stage 1 cap or Stage 2 truncates).
    pub guided_config: GuidedSearchConfig,
}

impl Default for DeNovoElucidationConfig {
    fn default() -> Self {
        Self {
            max_rank_candidates: 500,
            run_regioisomer_expansion: true,
            expansion_config: IsomerExpansionConfig::default(),
            guided_config: GuidedSearchConfig::default(),
        }
    }
}

/// Complete result of Stage 4 de novo elucidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeNovoElucidationResult {
    /// Candidate generation result (with honest `SearchStatus` and `violations_are_upper_bounds`).
    pub generation: StructureGenResult,
    /// True when Stage 3 guided stochastic search ran (either directly or after Stage 2 truncation).
    pub used_guided_search: bool,
    /// Phase 38 elucidation loop output over the top generated candidates (updated with
    /// regioisomer expansion results when `run_regioisomer_expansion` is enabled).
    pub elucidation: ElucidationSessionResult,
    /// Optional Phase 38 residual critique / scaffold-restart diagnosis.
    pub residual_critique: Option<ResidualCritique>,
    /// Optional Phase 38 regioisomer expansion / scaffold restart output.
    pub expansion: Option<IsomerExpansionResult>,
}

/// Evaluation breakdown of one complete multigraph against compiled Stage 2 constraints
/// plus smooth general organic strain energy (zero molecule-specific rules).
struct GraphEval {
    energy: f64,
    strain: f64,
    hmbc_viol: usize,
    cosy_viol: usize,
    hsqc_fail: bool,
    frag_fail: usize,
    violated_links: Vec<usize>,
    warnings: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_full_graph(
    n: usize,
    colors: &[u8],
    adj: &[u8],
    bos: &[u8],
    slots: &[CompiledSlot],
    links: &[CompiledLink],
    compiled: &CompiledStage2,
    exclude_strained_cages: bool,
    relax_budget: Option<(usize, usize)>,
    collect_warnings: bool,
) -> GraphEval {
    let dist = all_pairs_dist_pub(n, adj, n);
    let mut hmbc_viol = 0usize;
    let mut cosy_viol = 0usize;
    let mut hsqc_fail_cnt = 0usize;
    let mut dist_excess = 0.0f64;
    let mut violated_links = Vec::new();
    let mut warnings = Vec::new();

    for (li, link) in links.iter().enumerate() {
        match link.kind {
            CorrelationKind::Hsqc => {
                if link.bypass_strict {
                    continue;
                }
                let ok = if link.overlapping {
                    link.from_slots
                        .iter()
                        .any(|&u| slots[u].exchangeable || bos[u] < slots[u].val)
                } else {
                    link.from_slots.iter().any(|&u| {
                        link.to_slots.iter().any(|&v| {
                            slots[u].exchangeable
                                || slots[v].exchangeable
                                || (u != v && adj[u * n + v] > 0)
                        })
                    })
                };
                if !ok {
                    hsqc_fail_cnt += 1;
                    violated_links.push(li);
                }
            }
            CorrelationKind::Cosy => {
                if link.bypass_strict {
                    continue;
                }
                let d_hi: u8 = if link.allow_long_range { 2 } else { 1 };
                let mut best_d = u8::MAX;
                let mut ok = false;
                for &u in &link.from_slots {
                    for &v in &link.to_slots {
                        if slots[u].exchangeable || slots[v].exchangeable {
                            ok = true;
                            best_d = 0;
                            break;
                        }
                        let d = dist[u * n + v];
                        if d < best_d {
                            best_d = d;
                        }
                        if d <= d_hi {
                            ok = true;
                            break;
                        }
                    }
                    if ok {
                        break;
                    }
                }
                if !ok {
                    cosy_viol += 1;
                    violated_links.push(li);
                    dist_excess += if best_d == u8::MAX {
                        6.0
                    } else {
                        (best_d - d_hi) as f64
                    };
                    if collect_warnings {
                        let lbl = link.label.as_deref().unwrap_or("COSY");
                        let j_hi = d_hi + 2;
                        warnings.push(format!(
                            "COSY violation on {lbl} (exceeded heavy-atom distance 0–{d_hi}, i.e. <= {j_hi}J)"
                        ));
                    }
                }
            }
            CorrelationKind::Hmbc => {
                let d_hi: u8 = if link.allow_long_range { 3 } else { 2 };
                let mut best_excess = u8::MAX;
                let mut ok = false;
                for &u in &link.from_slots {
                    for &v in &link.to_slots {
                        if u == v {
                            continue;
                        }
                        let d = dist[u * n + v];
                        if (1..=d_hi).contains(&d) {
                            ok = true;
                            best_excess = 0;
                            break;
                        }
                        if d != u8::MAX && d > d_hi {
                            let ex = d - d_hi;
                            if ex < best_excess {
                                best_excess = ex;
                            }
                        }
                    }
                    if ok {
                        break;
                    }
                }
                if !ok {
                    hmbc_viol += 1;
                    violated_links.push(li);
                    dist_excess += if best_excess == u8::MAX {
                        5.0
                    } else {
                        best_excess as f64
                    };
                    if collect_warnings {
                        let lbl = link.label.as_deref().unwrap_or("HMBC");
                        let j_hi = d_hi + 1;
                        warnings.push(format!(
                            "HMBC violation on {lbl} (outside heavy-atom distance 1–{d_hi}, i.e. 2J–{j_hi}J)"
                        ));
                    }
                }
            }
        }
    }

    let mut frag_fail = 0usize;
    for frag in &compiled.forbidden_frags {
        if frag.matches_full(n, colors, adj) {
            frag_fail += 1;
        }
    }
    for frag in &compiled.required_frags {
        if !frag.matches_full(n, colors, adj) {
            frag_fail += 1;
        }
    }

    let strain = compute_general_strain(n, colors, adj, &dist, exclude_strained_cages);

    // Budget-aware hinge energy (V5): on relaxed restarts, violations within the caller's
    // allowed budget (`max_hmbc_violations`, `max_cosy_violations`) incur only a gentle
    // penalty so 1-violation 4J HMBC solutions are explored freely rather than trapped in
    // 0-violation dead ends. Violations beyond the budget still pay the full penalty.
    let (hmbc_cost, cosy_cost, dist_cost) = if let Some((max_h, max_c)) = relax_budget {
        let h_in = hmbc_viol.min(max_h);
        let h_ex = hmbc_viol.saturating_sub(max_h);
        let c_in = cosy_viol.min(max_c);
        let c_ex = cosy_viol.saturating_sub(max_c);
        let within = h_ex == 0 && c_ex == 0 && hsqc_fail_cnt == 0 && frag_fail == 0;
        let dc = if within { 0.0 } else { 3.0 * dist_excess };
        (
            1.5 * h_in as f64 + 15.0 * h_ex as f64,
            1.5 * c_in as f64 + 18.0 * c_ex as f64,
            dc,
        )
    } else {
        (
            15.0 * hmbc_viol as f64,
            18.0 * cosy_viol as f64,
            3.0 * dist_excess,
        )
    };

    let energy = hmbc_cost
        + cosy_cost
        + 35.0 * hsqc_fail_cnt as f64
        + 25.0 * frag_fail as f64
        + dist_cost
        + strain;

    // On relaxed restarts, once within the allowed violation budget, stop steering Move A
    // aggressively against the allowed violation(s) so SA explores the entire feasible basin.
    if let Some((max_h, max_c)) = relax_budget {
        if hmbc_viol <= max_h && cosy_viol <= max_c && hsqc_fail_cnt == 0 && frag_fail == 0 {
            violated_links.clear();
        }
    }

    GraphEval {
        energy,
        strain,
        hmbc_viol,
        cosy_viol,
        hsqc_fail: hsqc_fail_cnt > 0,
        frag_fail,
        violated_links,
        warnings,
    }
}

/// General textbook organic strain heuristic (zero molecule-specific rules):
/// penalizes 3-/4-membered rings, strained unsaturated/fused 3-rings, cumulated double
/// bonds, triple bonds in small rings, and O-O peroxides; gently rewards conjugated
/// double bonds and 5-/6-membered rings.
fn compute_general_strain(
    n: usize,
    colors: &[u8],
    adj: &[u8],
    _dist: &[u8],
    exclude_strained_cages: bool,
) -> f64 {
    let mut energy = 0.0f64;

    // Count 3-membered rings, unsaturated 3-rings, and fused 3-rings.
    let mut tri_count = 0usize;
    let mut unsat_tri = 0usize;
    let mut fused_tri = false;
    for u in 0..n {
        let ur = u * n;
        for v in (u + 1)..n {
            let ouv = adj[ur + v];
            if ouv == 0 {
                continue;
            }
            let vr = v * n;
            let mut shared = 0usize;
            for w in (v + 1)..n {
                let ouw = adj[ur + w];
                let ovw = adj[vr + w];
                if ouw > 0 && ovw > 0 {
                    tri_count += 1;
                    shared += 1;
                    if ouv >= 2 || ouw >= 2 || ovw >= 2 {
                        unsat_tri += 1;
                    }
                }
            }
            if shared >= 2 {
                fused_tri = true;
            }
        }
    }
    energy += 3.5 * tri_count as f64 + 10.0 * unsat_tri as f64;
    if fused_tri {
        energy += 16.0;
    }
    if exclude_strained_cages && (unsat_tri > 0 || fused_tri) {
        energy += 40.0;
    }

    // Penalize cumulated double bonds (allenes/ketenes/carbodiimides), triple bonds, and O-O.
    for i in 0..n {
        let row = i * n;
        let mut doubles = 0usize;
        let mut triples = 0usize;
        for j in 0..n {
            let o = adj[row + j];
            if o == 2 {
                doubles += 1;
            } else if o == 3 {
                triples += 1;
            }
            if j > i && o == 1 && colors[i] == 5 && colors[j] == 5 {
                // Peroxide O-O single bond.
                energy += 4.5;
            }
        }
        if doubles >= 2 {
            energy += 5.5;
        }
        if triples > 0 {
            energy += 3.5;
        }
    }

    // Build adjacency list once (`deg <= 4` per heavy atom) so 4-ring and 6-ring scans
    // stay `O(n * deg^k)` instead of `O(n^4)` / `O(n^6)` on large formulas like `C60H90O6`.
    let mut nbrs: Vec<Vec<(usize, u8)>> = vec![Vec::with_capacity(4); n];
    for (i, nbrs_i) in nbrs.iter_mut().enumerate() {
        let row = i * n;
        for j in 0..n {
            let o = adj[row + j];
            if o > 0 {
                nbrs_i.push((j, o));
            }
        }
    }

    // Small-ring 4-cycle count (light penalty; cyclobutanes still allowed when data requires).
    let mut quad_count = 0usize;
    for a in 0..n {
        for &(b, _) in &nbrs[a] {
            if b <= a {
                continue;
            }
            for &(c, _) in &nbrs[b] {
                if c <= a || c == b {
                    continue;
                }
                for &(d, _) in &nbrs[c] {
                    if d <= b || d == c || d == a {
                        continue;
                    }
                    if adj[d * n + a] > 0 {
                        quad_count += 1;
                    }
                }
            }
        }
    }
    energy += 1.2 * quad_count as f64;

    // Gentle conjugation bonus for 1-3 dienes / enones / aromatics (double-single-double).
    let mut conj = 0usize;
    for a in 0..n {
        let a_has_dbl_other = |skip: usize| nbrs[a].iter().any(|&(x, o)| x != skip && o == 2);
        for &(b, o) in &nbrs[a] {
            if b <= a || o != 1 {
                continue;
            }
            if a_has_dbl_other(b) && nbrs[b].iter().any(|&(x, ox)| x != a && ox == 2) {
                conj += 1;
            }
        }
    }
    energy -= 0.45 * conj as f64;

    // Gentle reward for 6-membered conjugated rings (aromatic stabilization).
    let mut has_6ring_arom = 0usize;
    'outer: for a in 0..n {
        for &(b, ob) in &nbrs[a] {
            if b <= a || ob != 2 {
                continue;
            }
            for &(c, oc) in &nbrs[b] {
                if c <= a || c == b || oc != 1 {
                    continue;
                }
                for &(d, od) in &nbrs[c] {
                    if d <= a || d == b || d == c || od != 2 {
                        continue;
                    }
                    for &(e, oe) in &nbrs[d] {
                        if e <= a || e == b || e == c || e == d || oe != 1 {
                            continue;
                        }
                        for &(f, of) in &nbrs[e] {
                            if f <= a || f == b || f == c || f == d || f == e || of != 2 {
                                continue;
                            }
                            if adj[f * n + a] == 1 {
                                has_6ring_arom += 1;
                                if has_6ring_arom >= 4 {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    energy -= 1.8 * (has_6ring_arom.min(4) as f64);

    energy
}

fn build_link_bonus_matrix(n: usize, links: &[CompiledLink]) -> Vec<f64> {
    let mut bonus = vec![0.0f64; n * n];
    for link in links {
        if link.bypass_strict || link.overlapping {
            continue;
        }
        let w = match link.kind {
            CorrelationKind::Hsqc => 8.0,
            CorrelationKind::Cosy => 6.0,
            CorrelationKind::Hmbc => 2.0,
        };
        let norm = ((link.from_slots.len() * link.to_slots.len()).max(1)) as f64;
        let share = w / norm.sqrt();
        for &u in &link.from_slots {
            for &v in &link.to_slots {
                if u != v {
                    bonus[u * n + v] += share;
                    bonus[v * n + u] += share;
                }
            }
        }
    }
    bonus
}

/// Generates a random valid connected multigraph matching exact `total_bos` and per-slot
/// `[min_bos, max_bos]` bounds, biased toward COSY/HMBC-linked atom pairs.
fn build_initial_graph(
    n: usize,
    total_bos: usize,
    slots: &[CompiledSlot],
    link_bonus: &[f64],
    rng: &mut Rng,
) -> Option<(Vec<u8>, Vec<u8>)> {
    // 1. Sample a feasible degree sequence `target_bos[0..n]` summing to `2 * total_bos`.
    let target_sum = 2 * total_bos;
    let mut target_bos: Vec<u8> = slots
        .iter()
        .map(|s| if n > 1 { s.min_bos.max(1) } else { s.min_bos })
        .collect();
    let mut cur_sum: usize = target_bos.iter().map(|&b| b as usize).sum();
    if cur_sum > target_sum {
        return None;
    }
    let mut expandable: Vec<usize> = (0..n)
        .filter(|&i| target_bos[i] < slots[i].max_bos)
        .collect();
    while cur_sum < target_sum {
        if expandable.is_empty() {
            return None;
        }
        let pick = rng.gen_range(expandable.len());
        let i = expandable[pick];
        target_bos[i] += 1;
        cur_sum += 1;
        if target_bos[i] >= slots[i].max_bos {
            expandable.swap_remove(pick);
        }
    }

    // 2. Build a randomized spanning tree biased by `link_bonus`.
    let mut adj = vec![0u8; n * n];
    let mut bos = vec![0u8; n];
    let mut in_tree = vec![false; n];
    let root = rng.gen_range(n);
    in_tree[root] = true;
    let mut tree_cnt = 1usize;

    while tree_cnt < n {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_score = f64::NEG_INFINITY;
        for u in 0..n {
            if !in_tree[u] || bos[u] >= target_bos[u] {
                continue;
            }
            for v in 0..n {
                if in_tree[v] || bos[v] >= target_bos[v] {
                    continue;
                }
                let score = link_bonus[u * n + v] + rng.next_f64() * 2.5;
                if score > best_score {
                    best_score = score;
                    best_pair = Some((u, v));
                }
            }
        }
        let (u, v) = best_pair?;
        adj[u * n + v] = 1;
        adj[v * n + u] = 1;
        bos[u] += 1;
        bos[v] += 1;
        in_tree[v] = true;
        tree_cnt += 1;
    }

    // 3. Greedily match remaining valence stubs, preferring double bonds and linked pairs.
    let mut rem_bonds = total_bos.saturating_sub(n - 1);
    let mut order: Vec<usize> = (0..n).collect();
    for _ in 0..(rem_bonds * 3 + 16) {
        if rem_bonds == 0 {
            break;
        }
        rng.shuffle(&mut order);
        let mut best_edge: Option<(usize, usize)> = None;
        let mut best_score = f64::NEG_INFINITY;
        for &u in &order {
            if bos[u] >= target_bos[u] {
                continue;
            }
            for &v in &order {
                if v <= u || bos[v] >= target_bos[v] || adj[u * n + v] >= 3 {
                    continue;
                }
                let dbl_bonus = if adj[u * n + v] == 1 { 1.2 } else { 0.0 };
                let score = link_bonus[u * n + v] + dbl_bonus + rng.next_f64() * 3.0;
                if score > best_score {
                    best_score = score;
                    best_edge = Some((u, v));
                }
            }
        }
        let Some((u, v)) = best_edge else {
            break;
        };
        adj[u * n + v] += 1;
        adj[v * n + u] += 1;
        bos[u] += 1;
        bos[v] += 1;
        rem_bonds -= 1;
    }

    // 4. Repair any leftover stubs by splitting an existing edge (u-v + x, y -> u-x + v-y).
    let mut guard = 0usize;
    while rem_bonds > 0 && guard < 128 {
        guard += 1;
        let open: Vec<usize> = (0..n).filter(|&i| bos[i] < target_bos[i]).collect();
        if open.is_empty() {
            break;
        }
        let x = open[rng.gen_range(open.len())];
        let y = if open.len() >= 2 {
            let mut y2 = open[rng.gen_range(open.len())];
            if y2 == x {
                y2 = open[(open.iter().position(|&z| z == x).unwrap() + 1) % open.len()];
            }
            y2
        } else {
            x
        };
        // Find edge (u, v) that can split to absorb (x, y).
        let mut repaired = false;
        let mut cand_edges = collect_edges(n, &adj);
        rng.shuffle(&mut cand_edges);
        for (u, v) in cand_edges {
            if u == x || u == y || v == x || v == y {
                continue;
            }
            if x != y {
                if adj[u * n + x] >= 3 || adj[v * n + y] >= 3 {
                    continue;
                }
                adj[u * n + v] -= 1;
                adj[v * n + u] -= 1;
                adj[u * n + x] += 1;
                adj[x * n + u] += 1;
                adj[v * n + y] += 1;
                adj[y * n + v] += 1;
                if is_connected_pub(n, &adj) {
                    bos[x] += 1;
                    bos[y] += 1;
                    rem_bonds -= 1;
                    repaired = true;
                    break;
                }
                // Revert.
                adj[u * n + x] -= 1;
                adj[x * n + u] -= 1;
                adj[v * n + y] -= 1;
                adj[y * n + v] -= 1;
                adj[u * n + v] += 1;
                adj[v * n + u] += 1;
            } else if bos[x] + 2 <= target_bos[x] && adj[u * n + x] < 3 && adj[v * n + x] < 3 {
                adj[u * n + v] -= 1;
                adj[v * n + u] -= 1;
                adj[u * n + x] += 1;
                adj[x * n + u] += 1;
                adj[v * n + x] += 1;
                adj[x * n + v] += 1;
                if is_connected_pub(n, &adj) {
                    bos[x] += 2;
                    rem_bonds -= 1;
                    repaired = true;
                    break;
                }
                adj[u * n + x] -= 1;
                adj[x * n + u] -= 1;
                adj[v * n + x] -= 1;
                adj[x * n + v] -= 1;
                adj[u * n + v] += 1;
                adj[v * n + u] += 1;
            }
        }
        if !repaired {
            return None;
        }
    }

    if rem_bonds == 0 && is_connected_pub(n, &adj) {
        Some((adj, bos))
    } else {
        None
    }
}

fn collect_edges(n: usize, adj: &[u8]) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for i in 0..n {
        let row = i * n;
        for j in (i + 1)..n {
            if adj[row + j] > 0 {
                edges.push((i, j));
            }
        }
    }
    edges
}

/// Applies one reversible move and returns an undo record `(u, v, delta)` list.
#[allow(clippy::too_many_arguments)]
fn propose_move(
    n: usize,
    adj: &mut [u8],
    bos: &mut [u8],
    slots: &[CompiledSlot],
    links: &[CompiledLink],
    violated_links: &[usize],
    has_open_degree: bool,
    rng: &mut Rng,
) -> Option<Vec<(usize, usize, i8)>> {
    let edges = collect_edges(n, adj);
    if edges.len() < 2 {
        return None;
    }

    let r = rng.next_f64();

    // Move A: NMR-guided violation-repair 2-opt swap.
    if !violated_links.is_empty() && r < 0.48 {
        let li = violated_links[rng.gen_range(violated_links.len())];
        let link = &links[li];
        let u = link.from_slots[rng.gen_range(link.from_slots.len())];
        let v = link.to_slots[rng.gen_range(link.to_slots.len())];
        if u != v {
            // Try directly connecting (u, v) or connecting u to a neighbor of v (3J HMBC).
            let mut target = v;
            if matches!(link.kind, CorrelationKind::Hmbc) && rng.next_f64() < 0.45 {
                let v_nbs: Vec<usize> = (0..n).filter(|&x| x != u && adj[v * n + x] > 0).collect();
                if !v_nbs.is_empty() {
                    target = v_nbs[rng.gen_range(v_nbs.len())];
                }
            }
            if u != target && adj[u * n + target] < 3 {
                let u_nbs: Vec<usize> = (0..n)
                    .filter(|&x| x != target && x != u && adj[u * n + x] > 0)
                    .collect();
                let t_nbs: Vec<usize> = (0..n)
                    .filter(|&y| y != u && y != target && adj[target * n + y] > 0)
                    .collect();
                if !u_nbs.is_empty() && !t_nbs.is_empty() {
                    let x = u_nbs[rng.gen_range(u_nbs.len())];
                    let y = t_nbs[rng.gen_range(t_nbs.len())];
                    if x != y && adj[x * n + y] < 3 {
                        let deltas = vec![(u, x, -1), (target, y, -1), (u, target, 1), (x, y, 1)];
                        apply_deltas(n, adj, bos, &deltas);
                        if is_connected_pub(n, adj) {
                            return Some(deltas);
                        }
                        revert_deltas(n, adj, bos, &deltas);
                    }
                }
            }
        }
    }

    // Move C: Open-heteroatom degree shift (conserves total bond order sum and H count!).
    if has_open_degree && (0.48..0.70).contains(&r) {
        let (a, b) = edges[rng.gen_range(edges.len())];
        // Prefer 1-atom pivot (a-b -> a-d) half the time for smooth tautomer/carbonyl moves.
        if rng.next_f64() < 0.55 {
            let (pivot, drop_end) = if rng.next_f64() < 0.5 { (a, b) } else { (b, a) };
            let min_drop = if n > 1 {
                slots[drop_end].min_bos.max(1)
            } else {
                slots[drop_end].min_bos
            };
            if bos[drop_end] > min_drop {
                let open_targets: Vec<usize> = (0..n)
                    .filter(|&d| {
                        d != pivot
                            && d != drop_end
                            && bos[d] < slots[d].max_bos
                            && adj[pivot * n + d] < 3
                    })
                    .collect();
                if !open_targets.is_empty() {
                    let d = open_targets[rng.gen_range(open_targets.len())];
                    let deltas = vec![(pivot, drop_end, -1), (pivot, d, 1)];
                    apply_deltas(n, adj, bos, &deltas);
                    if is_connected_pub(n, adj) {
                        return Some(deltas);
                    }
                    revert_deltas(n, adj, bos, &deltas);
                }
            }
        } else {
            let min_a = if n > 1 {
                slots[a].min_bos.max(1)
            } else {
                slots[a].min_bos
            };
            let min_b = if n > 1 {
                slots[b].min_bos.max(1)
            } else {
                slots[b].min_bos
            };
            if bos[a] > min_a && bos[b] > min_b {
                let open: Vec<usize> = (0..n).filter(|&i| bos[i] < slots[i].max_bos).collect();
                if open.len() >= 2 {
                    let c = open[rng.gen_range(open.len())];
                    let d = open[rng.gen_range(open.len())];
                    if c != d && adj[c * n + d] < 3 && (c.min(d), c.max(d)) != (a.min(b), a.max(b))
                    {
                        let deltas = vec![(a, b, -1), (c, d, 1)];
                        apply_deltas(n, adj, bos, &deltas);
                        if is_connected_pub(n, adj) {
                            return Some(deltas);
                        }
                        revert_deltas(n, adj, bos, &deltas);
                    }
                }
            }
        }
    }

    // Move B: Standard Faulon (1996) degree-preserving 2-opt edge swap.
    let e1 = edges[rng.gen_range(edges.len())];
    let e2 = edges[rng.gen_range(edges.len())];
    let (a, b) = e1;
    let (c, d) = e2;
    if a == c || a == d || b == c || b == d {
        return None;
    }
    let (x1, y1, x2, y2) = if rng.next_f64() < 0.5 {
        (a, c, b, d)
    } else {
        (a, d, b, c)
    };
    if adj[x1 * n + y1] >= 3 || adj[x2 * n + y2] >= 3 {
        return None;
    }
    let deltas = vec![(a, b, -1), (c, d, -1), (x1, y1, 1), (x2, y2, 1)];
    apply_deltas(n, adj, bos, &deltas);
    if is_connected_pub(n, adj) {
        Some(deltas)
    } else {
        revert_deltas(n, adj, bos, &deltas);
        None
    }
}

fn apply_deltas(n: usize, adj: &mut [u8], bos: &mut [u8], deltas: &[(usize, usize, i8)]) {
    for &(u, v, d) in deltas {
        if d > 0 {
            adj[u * n + v] += d as u8;
            adj[v * n + u] += d as u8;
            bos[u] += d as u8;
            bos[v] += d as u8;
        } else {
            let m = (-d) as u8;
            adj[u * n + v] -= m;
            adj[v * n + u] -= m;
            bos[u] -= m;
            bos[v] -= m;
        }
    }
}

fn revert_deltas(n: usize, adj: &mut [u8], bos: &mut [u8], deltas: &[(usize, usize, i8)]) {
    for &(u, v, d) in deltas.iter().rev() {
        if d > 0 {
            adj[u * n + v] -= d as u8;
            adj[v * n + u] -= d as u8;
            bos[u] -= d as u8;
            bos[v] -= d as u8;
        } else {
            let m = (-d) as u8;
            adj[u * n + v] += m;
            adj[v * n + u] += m;
            bos[u] += m;
            bos[v] += m;
        }
    }
}

fn graph_has_strained_cage(n: usize, adj: &[u8]) -> bool {
    for v in 2..n {
        if has_strained_small_ring_cage_at_pub(v, v + 1, adj, n) {
            return true;
        }
    }
    false
}

struct ActiveRestartState {
    adj: Vec<u8>,
    bos: Vec<u8>,
    cur_eval: GraphEval,
    best_energy: f64,
    stall: usize,
    temp: f64,
    cool_ratio: f64,
    step_in_restart: usize,
    max_steps: usize,
    relax_budget: Option<(usize, usize)>,
}

/// Stateful incremental Stage 3 Faulon (1996) guided SA session supporting
/// non-blocking intra-restart frame-sliced execution (e.g., `step_steps(250)` per frame
/// in `nmr-gui` and `wasm32-unknown-unknown`) with immediate cooperative cancellation
/// and live progress.
pub struct GuidedSearchSession {
    formula_str: String,
    n: usize,
    total_bos: usize,
    compiled: CompiledStage2,
    slot_colors: Vec<u8>,
    has_open_degree: bool,
    link_bonus: Vec<f64>,
    has_violation_budget: bool,
    cfg: StructureGenConfig,
    guided_cfg: GuidedSearchConfig,
    timer: GuidedTimer,
    rng: Rng,
    seen: BTreeMap<Vec<u8>, usize>,
    structures: Vec<GeneratedStructure>,
    strains: Vec<f64>,
    evicted_any: bool,
    worst_cached: Option<(usize, usize, usize, usize, f64)>,
    nodes_explored: u64,
    nodes_pruned: u64,
    duplicates_rejected: u64,
    next_restart: usize,
    total_restarts: usize,
    active_restart: Option<ActiveRestartState>,
    finished: bool,
    status: SearchStatus,
    violations_are_upper_bounds: bool,
    warnings: Vec<String>,
}

impl std::fmt::Debug for GuidedSearchSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuidedSearchSession")
            .field("formula", &self.formula_str)
            .field("restart", &(self.next_restart, self.total_restarts))
            .field("found", &self.structures.len())
            .field("nodes", &self.nodes_explored)
            .field("status", &self.status)
            .finish()
    }
}

impl GuidedSearchSession {
    /// Initializes a deterministic Stage 3 guided simulated annealing session.
    pub fn new(
        formula: &Formula,
        constraints: &StructureGenConstraints,
        cfg: &StructureGenConfig,
        guided_cfg: &GuidedSearchConfig,
    ) -> Result<Self, StructureGenError> {
        let total_bos = validate_formula_feasibility(formula)?;
        let n = formula.heavy_atom_count();
        let timer = GuidedTimer::start(cfg.max_time_ms);

        let mut warnings = vec![
            "Stage 3 guided stochastic search used; result is not guaranteed exhaustive"
                .to_string(),
        ];
        if n > LARGE_FORMULA_WARNING_HEAVY_ATOMS {
            warnings.push(format!(
                "large formula ({n} heavy atoms > {LARGE_FORMULA_WARNING_HEAVY_ATOMS}): search may be slow and non-exhaustive; consider setting --max-time-ms or --max-nodes"
            ));
        }
        if cfg.exclude_strained_cages {
            warnings.push(
                "exclude_strained_cages is enabled; strained small-ring cages (unsaturated 3-membered rings and edge-sharing fused 3-membered rings) are excluded"
                    .to_string(),
            );
        }
        #[cfg(target_arch = "wasm32")]
        if cfg.max_time_ms.is_some() && cfg.max_nodes.is_none() {
            warnings.push(
                "max_time_ms is a no-op on wasm32-unknown-unknown; set max_nodes or max_candidates to bound execution"
                    .to_string(),
            );
        }

        let violations_are_upper_bounds = !constraints.correlations.is_empty();
        if violations_are_upper_bounds {
            warnings.push(
                "search is non-exhaustive; reported hmbc_violations and cosy_violations are upper bounds (a better-fitting assignment may not have been explored)"
                    .to_string(),
            );
        }

        let compiled = compile_constraints_pub(formula, constraints)?;
        let slot_colors: Vec<u8> = compiled.slots.iter().map(|s| s.element).collect();
        let has_open_degree = compiled.slots.iter().any(|s| s.min_bos < s.max_bos);
        let link_bonus = build_link_bonus_matrix(n, &compiled.links);

        // V5: When the caller permits >= 1 HMBC or COSY violation, alternate strict
        // restarts (prioritizing 0-violation solutions) with budget-aware hinge restarts
        // (exploring the entire `<= max_violations` feasible basin without needing to guess
        // which correlation link is a 4J artefact).
        let has_violation_budget = cfg.max_hmbc_violations >= 1 || cfg.max_cosy_violations >= 1;

        let total_restarts = guided_cfg.num_restarts.max(1);
        let mut finished = false;
        let mut status = SearchStatus::SearchBudgetCompleted;
        if cfg.max_candidates == 0 {
            finished = true;
            status = SearchStatus::StoppedAtCandidateLimit;
        } else if cfg
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            warnings.push("search cancelled before start".to_string());
            finished = true;
            status = SearchStatus::Cancelled;
        }

        let mut session = Self {
            formula_str: formula.to_hill_string(),
            n,
            total_bos,
            compiled,
            slot_colors,
            has_open_degree,
            link_bonus,
            has_violation_budget,
            cfg: cfg.clone(),
            guided_cfg: guided_cfg.clone(),
            timer,
            rng: Rng::new(cfg.seed),
            seen: BTreeMap::new(),
            structures: Vec::new(),
            strains: Vec::new(),
            evicted_any: false,
            worst_cached: None,
            nodes_explored: 0,
            nodes_pruned: 0,
            duplicates_rejected: 0,
            next_restart: 0,
            total_restarts,
            active_restart: None,
            finished,
            status,
            violations_are_upper_bounds,
            warnings,
        };

        // Handle single-atom formula immediately (e.g. CH4).
        if !session.finished && n == 1 {
            let adj = vec![0u8];
            let bos = vec![0u8];
            let ev = evaluate_full_graph(
                1,
                &session.slot_colors,
                &adj,
                &bos,
                &session.compiled.slots,
                &session.compiled.links,
                &session.compiled,
                session.cfg.exclude_strained_cages,
                None,
                true,
            );
            if !ev.hsqc_fail
                && ev.frag_fail == 0
                && ev.hmbc_viol <= session.cfg.max_hmbc_violations
                && ev.cosy_viol <= session.cfg.max_cosy_violations
            {
                let (mol, arom_code) = build_mol_and_arom_key_pub(&session.slot_colors, &adj);
                session.structures.push(build_generated_structure_pub(
                    mol,
                    &arom_code,
                    ev.hmbc_viol,
                    ev.cosy_viol,
                    ev.warnings,
                ));
            }
            session.nodes_explored = 1;
            session.next_restart = session.total_restarts;
            session.status = SearchStatus::SearchBudgetCompleted;
            session.finished = true;
        }

        Ok(session)
    }

    /// Returns `(restarts_done, total_restarts, unique_candidates_found, nodes_explored)`.
    pub fn progress(&self) -> (usize, usize, usize, u64) {
        (
            self.next_restart,
            self.total_restarts,
            self.structures.len(),
            self.nodes_explored,
        )
    }

    /// Requests cooperative cancellation at the next step.
    pub fn request_cancel(&mut self) {
        if let Some(flag) = &self.cfg.cancel {
            flag.store(true, Ordering::Relaxed);
        }
        if !self.finished {
            self.status = SearchStatus::Cancelled;
            self.finished = true;
        }
    }

    /// Advances the search by at most `max_steps_this_slice` SA steps, pausing cleanly
    /// **inside** a restart so GUI/WASM frames stay responsive even on large formulas
    /// (e.g. `C20H30O2`, `C60H90O6`) (U2). Returns `true` when finished or stopped.
    pub fn step_steps(&mut self, max_steps_this_slice: usize) -> bool {
        if self.finished {
            return true;
        }
        let n = self.n;
        let max_steps = self.guided_cfg.steps_per_restart.max(1);
        let t_start = self.guided_cfg.initial_temp.max(0.01);
        let t_end = self.guided_cfg.final_temp.max(0.005).min(t_start);
        let cool_ratio = (t_end / t_start).powf(1.0 / (max_steps as f64));
        let mut steps_done = 0usize;

        while steps_done < max_steps_this_slice {
            if self.active_restart.is_none() {
                if self.next_restart >= self.total_restarts {
                    break;
                }
                let restart = self.next_restart;
                self.next_restart += 1;

                let relax_budget = if self.has_violation_budget && restart % 2 == 1 {
                    Some((self.cfg.max_hmbc_violations, self.cfg.max_cosy_violations))
                } else {
                    None
                };

                let Some((adj, bos)) = build_initial_graph(
                    n,
                    self.total_bos,
                    &self.compiled.slots,
                    &self.link_bonus,
                    &mut self.rng,
                ) else {
                    self.nodes_pruned += 1;
                    steps_done += 1;
                    continue;
                };

                let cur_eval = evaluate_full_graph(
                    n,
                    &self.slot_colors,
                    &adj,
                    &bos,
                    &self.compiled.slots,
                    &self.compiled.links,
                    &self.compiled,
                    self.cfg.exclude_strained_cages,
                    relax_budget,
                    false,
                );
                let best_energy = cur_eval.energy;
                self.active_restart = Some(ActiveRestartState {
                    adj,
                    bos,
                    cur_eval,
                    best_energy,
                    stall: 0,
                    temp: t_start,
                    cool_ratio,
                    step_in_restart: 0,
                    max_steps,
                    relax_budget,
                });
            }

            let mut state = self.active_restart.take().unwrap();
            let mut restart_done = false;
            while state.step_in_restart < state.max_steps && steps_done < max_steps_this_slice {
                if let Some(flag) = &self.cfg.cancel {
                    if flag.load(Ordering::Relaxed) {
                        self.status = SearchStatus::Cancelled;
                        self.finished = true;
                        return true;
                    }
                }
                if self.timer.is_expired() {
                    self.status = SearchStatus::StoppedAtTimeLimit;
                    self.finished = true;
                    return true;
                }
                if let Some(max_n) = self.cfg.max_nodes {
                    if self.nodes_explored >= max_n {
                        self.status = SearchStatus::StoppedAtNodeLimit;
                        self.finished = true;
                        return true;
                    }
                }

                state.step_in_restart += 1;
                steps_done += 1;
                self.nodes_explored += 1;

                // Always evaluate true unrelaxed violation counts when recording into the pool.
                let feasible = !state.cur_eval.hsqc_fail
                    && state.cur_eval.frag_fail == 0
                    && state.cur_eval.hmbc_viol <= self.cfg.max_hmbc_violations
                    && state.cur_eval.cosy_viol <= self.cfg.max_cosy_violations
                    && (!self.cfg.exclude_strained_cages
                        || !graph_has_strained_cage(n, &state.adj));
                if feasible {
                    self.record_candidate(&state.adj, &state.bos, &state.cur_eval);
                }

                let Some(deltas) = propose_move(
                    n,
                    &mut state.adj,
                    &mut state.bos,
                    &self.compiled.slots,
                    &self.compiled.links,
                    &state.cur_eval.violated_links,
                    self.has_open_degree,
                    &mut self.rng,
                ) else {
                    state.temp *= state.cool_ratio;
                    continue;
                };

                let next_eval = evaluate_full_graph(
                    n,
                    &self.slot_colors,
                    &state.adj,
                    &state.bos,
                    &self.compiled.slots,
                    &self.compiled.links,
                    &self.compiled,
                    self.cfg.exclude_strained_cages,
                    state.relax_budget,
                    false,
                );
                let de = next_eval.energy - state.cur_eval.energy;
                if de <= 0.0 || self.rng.next_f64() < (-de / state.temp).exp() {
                    if next_eval.energy + 1e-9 < state.best_energy {
                        state.best_energy = next_eval.energy;
                        state.stall = 0;
                    } else {
                        state.stall += 1;
                    }
                    state.cur_eval = next_eval;
                } else {
                    revert_deltas(n, &mut state.adj, &mut state.bos, &deltas);
                    state.stall += 1;
                    self.nodes_pruned += 1;
                }

                state.temp *= state.cool_ratio;
                if state.stall >= self.guided_cfg.stall_limit {
                    restart_done = true;
                    break;
                }
            }
            if state.step_in_restart >= state.max_steps {
                restart_done = true;
            }
            if !restart_done {
                self.active_restart = Some(state);
            }
        }

        if self.active_restart.is_none() && self.next_restart >= self.total_restarts {
            if self.evicted_any && self.status == SearchStatus::SearchBudgetCompleted {
                self.status = SearchStatus::StoppedAtCandidateLimit;
            }
            self.finished = true;
            return true;
        }
        false
    }

    /// Advances the search by at most `max_restarts_this_slice` restarts.
    /// Returns `true` when the session is complete or stopped at a limit/cancellation.
    pub fn step_restarts(&mut self, max_restarts_this_slice: usize) -> bool {
        if self.finished {
            return true;
        }
        let target_restart = self
            .next_restart
            .saturating_add(max_restarts_this_slice)
            .min(self.total_restarts);
        while !self.finished {
            if self.active_restart.is_none() && self.next_restart >= target_restart {
                break;
            }
            if self.step_steps(usize::MAX) {
                return true;
            }
        }
        self.finished
    }

    fn record_candidate(&mut self, adj: &[u8], bos: &[u8], cur_eval: &GraphEval) {
        let cand_tot = cur_eval.hmbc_viol + cur_eval.cosy_viol;
        let cand_strain = cur_eval.strain;
        if self.structures.len() >= self.cfg.max_candidates {
            let is_better_than_worst = if let Some((_, wt, wh, wc, ws)) = self.worst_cached {
                cand_tot < wt
                    || (cand_tot == wt && cur_eval.hmbc_viol < wh)
                    || (cand_tot == wt && cur_eval.hmbc_viol == wh && cur_eval.cosy_viol < wc)
                    || (cand_tot == wt
                        && cur_eval.hmbc_viol == wh
                        && cur_eval.cosy_viol == wc
                        && cand_strain < ws)
            } else {
                true
            };
            if !is_better_than_worst {
                self.evicted_any = true;
                self.status = SearchStatus::StoppedAtCandidateLimit;
                return;
            }
        }

        let (mol, arom_code) = build_mol_and_arom_key_pub(&self.slot_colors, adj);
        let full_ev = evaluate_full_graph(
            self.n,
            &self.slot_colors,
            adj,
            bos,
            &self.compiled.slots,
            &self.compiled.links,
            &self.compiled,
            self.cfg.exclude_strained_cages,
            None,
            true,
        );
        let mut sorted_warnings = full_ev.warnings;
        sorted_warnings.sort_unstable();

        if let Some(&idx) = self.seen.get(&arom_code) {
            self.duplicates_rejected += 1;
            let existing = &mut self.structures[idx];
            let new_rank = (
                full_ev.hmbc_viol + full_ev.cosy_viol,
                full_ev.hmbc_viol,
                full_ev.cosy_viol,
                sorted_warnings.as_slice(),
            );
            let old_rank = (
                existing.hmbc_violations + existing.cosy_violations,
                existing.hmbc_violations,
                existing.cosy_violations,
                existing.warnings.as_slice(),
            );
            if new_rank < old_rank {
                existing.hmbc_violations = full_ev.hmbc_viol;
                existing.cosy_violations = full_ev.cosy_viol;
                existing.warnings = sorted_warnings;
                self.strains[idx] = cand_strain;
                self.worst_cached = None;
            } else if new_rank.0 == old_rank.0
                && new_rank.1 == old_rank.1
                && new_rank.2 == old_rank.2
                && cand_strain < self.strains[idx]
            {
                self.strains[idx] = cand_strain;
                self.worst_cached = None;
            }
        } else if self.structures.len() < self.cfg.max_candidates {
            let idx = self.structures.len();
            let gs = build_generated_structure_pub(
                mol,
                &arom_code,
                full_ev.hmbc_viol,
                full_ev.cosy_viol,
                sorted_warnings,
            );
            self.seen.insert(arom_code, idx);
            self.structures.push(gs);
            self.strains.push(cand_strain);
            self.worst_cached = None;
        } else {
            self.evicted_any = true;
            self.status = SearchStatus::StoppedAtCandidateLimit;
            let (worst_idx, wt, wh, wc, ws) = if let Some(cached) = self.worst_cached {
                cached
            } else {
                let mut wi = 0usize;
                let mut wk = (
                    self.structures[0].hmbc_violations + self.structures[0].cosy_violations,
                    self.structures[0].hmbc_violations,
                    self.structures[0].cosy_violations,
                    self.strains[0],
                );
                for (i, s) in self.structures.iter().enumerate().skip(1) {
                    let k = (
                        s.hmbc_violations + s.cosy_violations,
                        s.hmbc_violations,
                        s.cosy_violations,
                        self.strains[i],
                    );
                    if k.0 > wk.0
                        || (k.0 == wk.0 && k.1 > wk.1)
                        || (k.0 == wk.0 && k.1 == wk.1 && k.2 > wk.2)
                        || (k.0 == wk.0 && k.1 == wk.1 && k.2 == wk.2 && k.3 > wk.3)
                    {
                        wi = i;
                        wk = k;
                    }
                }
                let c = (wi, wk.0, wk.1, wk.2, wk.3);
                self.worst_cached = Some(c);
                c
            };
            let new_tot = full_ev.hmbc_viol + full_ev.cosy_viol;
            let better = new_tot < wt
                || (new_tot == wt && full_ev.hmbc_viol < wh)
                || (new_tot == wt && full_ev.hmbc_viol == wh && full_ev.cosy_viol < wc)
                || (new_tot == wt
                    && full_ev.hmbc_viol == wh
                    && full_ev.cosy_viol == wc
                    && cand_strain < ws);
            if better {
                if let Some(old_key) = self
                    .seen
                    .iter()
                    .find(|(_, &vi)| vi == worst_idx)
                    .map(|(k, _)| k.clone())
                {
                    self.seen.remove(&old_key);
                }
                let gs = build_generated_structure_pub(
                    mol,
                    &arom_code,
                    full_ev.hmbc_viol,
                    full_ev.cosy_viol,
                    sorted_warnings,
                );
                self.seen.insert(arom_code, worst_idx);
                self.structures[worst_idx] = gs;
                self.strains[worst_idx] = cand_strain;
                self.worst_cached = None;
            }
        }
    }

    /// Materializes the current snapshot / final result with deterministic ordering.
    pub fn finish(&self) -> StructureGenResult {
        let mut structures = self.structures.clone();
        structures.sort_by(|a, b| {
            (
                a.hmbc_violations + a.cosy_violations,
                a.hmbc_violations,
                a.cosy_violations,
                &a.canonical_key,
            )
                .cmp(&(
                    b.hmbc_violations + b.cosy_violations,
                    b.hmbc_violations,
                    b.cosy_violations,
                    &b.canonical_key,
                ))
        });
        StructureGenResult {
            formula: self.formula_str.clone(),
            status: self.status,
            structures,
            nodes_explored: self.nodes_explored,
            nodes_pruned: self.nodes_pruned,
            duplicates_rejected: self.duplicates_rejected,
            elapsed_ms: self.timer.elapsed_ms(),
            violations_are_upper_bounds: self.violations_are_upper_bounds,
            warnings: self.warnings.clone(),
        }
    }
}

/// Runs **Stage 3** clean-room Faulon (1996) guided simulated annealing isomer search.
///
/// Deterministically seeded via `cfg.seed`, enforces `max_candidates`, `max_nodes`,
/// `max_time_ms` (native only; no-op on `wasm32`), and cooperative `cancel` flag.
/// Never claims [`SearchStatus::Exhaustive`] (returns [`SearchStatus::SearchBudgetCompleted`]
/// when all restarts finish without hitting a user limit), and sets
/// `violations_are_upper_bounds = true` whenever correlation links are active.
pub fn generate_structures_guided(
    formula: &Formula,
    constraints: &StructureGenConstraints,
    cfg: &StructureGenConfig,
    guided_cfg: &GuidedSearchConfig,
) -> Result<StructureGenResult, StructureGenError> {
    let mut session = GuidedSearchSession::new(formula, constraints, cfg, guided_cfg)?;
    while !session.step_restarts(usize::MAX) {}
    Ok(session.finish())
}

/// Unified entry point: runs Stage 1/2 exhaustive search when `heavy_atoms <= cap`,
/// and automatically switches to Stage 3 guided search above the cap or when Stage 2
/// stops at a limit on a constrained problem.
pub fn generate_structures_auto(
    formula: &Formula,
    constraints: &StructureGenConstraints,
    cfg: &StructureGenConfig,
    guided_cfg: &GuidedSearchConfig,
) -> Result<(StructureGenResult, bool), StructureGenError> {
    let n = formula.heavy_atom_count();
    let over_cap = cfg.max_exhaustive_heavy_atoms.is_some_and(|cap| n > cap);
    if over_cap {
        let res = generate_structures_guided(formula, constraints, cfg, guided_cfg)?;
        return Ok((res, true));
    }
    let exact_res = generate_structures(formula, constraints, cfg)?;
    if exact_res.status == SearchStatus::Exhaustive || constraints.is_empty() {
        return Ok((exact_res, false));
    }
    if exact_res.status == SearchStatus::Cancelled {
        return Ok((exact_res, false));
    }
    // Stage 2 truncated: supplement with Stage 3 guided search and merge best assignments.
    let guided_res = generate_structures_guided(formula, constraints, cfg, guided_cfg)?;
    let mut merged: BTreeMap<String, GeneratedStructure> = BTreeMap::new();
    for gs in exact_res
        .structures
        .into_iter()
        .chain(guided_res.structures)
    {
        match merged.get_mut(&gs.canonical_key) {
            Some(existing) => {
                let nr = (
                    gs.hmbc_violations + gs.cosy_violations,
                    gs.hmbc_violations,
                    gs.cosy_violations,
                    gs.warnings.as_slice(),
                );
                let or = (
                    existing.hmbc_violations + existing.cosy_violations,
                    existing.hmbc_violations,
                    existing.cosy_violations,
                    existing.warnings.as_slice(),
                );
                if nr < or {
                    *existing = gs;
                }
            }
            None => {
                merged.insert(gs.canonical_key.clone(), gs);
            }
        }
    }
    let mut structures: Vec<GeneratedStructure> = merged.into_values().collect();
    structures.sort_by(|a, b| {
        (
            a.hmbc_violations + a.cosy_violations,
            a.hmbc_violations,
            a.cosy_violations,
            &a.canonical_key,
        )
            .cmp(&(
                b.hmbc_violations + b.cosy_violations,
                b.hmbc_violations,
                b.cosy_violations,
                &b.canonical_key,
            ))
    });
    if structures.len() > cfg.max_candidates {
        structures.truncate(cfg.max_candidates);
    }
    let mut warnings = exact_res.warnings;
    for w in guided_res.warnings {
        if !warnings.contains(&w) {
            warnings.push(w);
        }
    }
    Ok((
        StructureGenResult {
            formula: exact_res.formula,
            status: guided_res.status,
            structures,
            nodes_explored: exact_res.nodes_explored + guided_res.nodes_explored,
            nodes_pruned: exact_res.nodes_pruned + guided_res.nodes_pruned,
            duplicates_rejected: exact_res.duplicates_rejected + guided_res.duplicates_rejected,
            elapsed_ms: exact_res.elapsed_ms + guided_res.elapsed_ms,
            violations_are_upper_bounds: exact_res.violations_are_upper_bounds
                || guided_res.violations_are_upper_bounds,
            warnings,
        },
        true,
    ))
}

/// Selects up to `cap` candidates from an arbitrarily large generated pool **by actual
/// Phase 38 NMR evidence score** rather than canonical-key label order (U1).
///
/// When `observed` contains usable peaks and `structures.len() > cap`, every structure is
/// scored with `validate_candidate_smiles -> simulate_candidate_spectra ->
/// score_candidate_against_experiment` and sorted by `(total_cost, hmbc_v + cosy_v,
/// canonical_key)` so raising `--gen-max-candidates` from `500` to `5000` never drops a
/// better-fitting candidate behind an earlier canonical-key label.
pub fn select_top_candidates_by_nmr(
    structures: &[GeneratedStructure],
    cap: usize,
    observed: &ObservedSpectra,
    validation_spec: Option<&CandidateValidationSpec>,
    sim_cfg: &ForwardSimulationConfig,
    score_cfg: &ScoringConfig,
) -> Vec<String> {
    if structures.is_empty() || cap == 0 {
        return Vec::new();
    }
    if structures.len() <= cap || !observed.has_usable_peaks() {
        let mut sorted = structures.to_vec();
        sorted.sort_by(|a, b| {
            (
                a.hmbc_violations + a.cosy_violations,
                a.hmbc_violations,
                a.cosy_violations,
                &a.canonical_key,
            )
                .cmp(&(
                    b.hmbc_violations + b.cosy_violations,
                    b.hmbc_violations,
                    b.cosy_violations,
                    &b.canonical_key,
                ))
        });
        return sorted.into_iter().take(cap).map(|s| s.smiles).collect();
    }

    let mut scored: Vec<(f64, usize, usize, usize, &str, &str)> =
        Vec::with_capacity(structures.len());
    for s in structures {
        let cost = match validate_candidate_smiles(&s.smiles, validation_spec) {
            Ok(v) => match simulate_candidate_spectra(&v, sim_cfg, None) {
                Ok(sim) => score_candidate_against_experiment(&v, &sim, observed, score_cfg)
                    .map(|e| e.total_cost)
                    .unwrap_or(f64::INFINITY),
                Err(_) => f64::INFINITY,
            },
            Err(_) => f64::INFINITY,
        };
        let tot_v = s.hmbc_violations + s.cosy_violations;
        scored.push((
            cost,
            tot_v,
            s.hmbc_violations,
            s.cosy_violations,
            s.canonical_key.as_str(),
            s.smiles.as_str(),
        ));
    }
    scored.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (a.1, a.2, a.3, a.4).cmp(&(b.1, b.2, b.3, b.4)))
    });
    scored
        .into_iter()
        .take(cap)
        .map(|(_, _, _, _, _, smi)| smi.to_string())
        .collect()
}

/// Stage 4 closed-loop de novo elucidation:
/// `generate (Stage 1/2/3) -> Phase 38 rank & next-2D suggestion -> optional regioisomer expansion & scaffold restart`.
pub fn run_de_novo_elucidation(
    formula: &Formula,
    constraints: &StructureGenConstraints,
    gen_cfg: &StructureGenConfig,
    observed: &ObservedSpectra,
    solvent: Option<&str>,
    de_novo_cfg: &DeNovoElucidationConfig,
) -> Result<DeNovoElucidationResult, StructureGenError> {
    let (generation, used_guided_search) =
        generate_structures_auto(formula, constraints, gen_cfg, &de_novo_cfg.guided_config)?;

    let formula_str = formula.to_hill_string();
    let val_spec = CandidateValidationSpec {
        expected_formula: Some(formula_str.clone()),
        expected_exact_mass_da: None,
        exact_mass_tol_da: None,
        require_neutral: true,
    };
    let sim_cfg = ForwardSimulationConfig {
        solvent: solvent.map(|s| s.to_string()),
        ..Default::default()
    };
    let score_cfg = ScoringConfig::default();
    let sug_cfg = SuggestionConfig::default();

    // U1: score ALL generated candidates by actual Phase 38 NMR evidence before capping.
    let cap = de_novo_cfg.max_rank_candidates.max(1);
    let candidate_smiles = select_top_candidates_by_nmr(
        &generation.structures,
        cap,
        observed,
        Some(&val_spec),
        &sim_cfg,
        &score_cfg,
    );

    let mut elucidation = run_elucidation_loop(
        &candidate_smiles,
        observed,
        Some(&val_spec),
        &sim_cfg,
        &score_cfg,
        &sug_cfg,
        None,
    )
    .map_err(|e| StructureGenError::InvalidConstraint(format!("elucidation loop error: {e}")))?;

    let residual_critique = if !elucidation.ranked_candidates.is_empty() {
        Some(diagnose_elucidation_residuals(&elucidation))
    } else {
        None
    };

    let expansion =
        if de_novo_cfg.run_regioisomer_expansion && !elucidation.ranked_candidates.is_empty() {
            // V4: seed regioisomer expansion from the TOP-RANKED Phase 38 candidates
            // (never canonical-key label order), and MERGE expanded regioisomers back
            // into the original candidate pool instead of replacing it.
            let exp_seeds: Vec<String> = elucidation
                .ranked_candidates
                .iter()
                .take(4)
                .map(|c| c.smiles.clone())
                .collect();
            let exp_res =
                enumerate_regioisomers(&exp_seeds, Some(&val_spec), &de_novo_cfg.expansion_config);
            let mut merged_smiles: Vec<String> = candidate_smiles.clone();
            let mut seen_smi: std::collections::BTreeSet<String> =
                candidate_smiles.iter().cloned().collect();
            for c in &exp_res.candidates {
                if seen_smi.insert(c.smiles.clone()) {
                    merged_smiles.push(c.smiles.clone());
                }
            }
            if merged_smiles.len() > candidate_smiles.len() {
                if let Ok(merged_eluc) = run_elucidation_loop(
                    &merged_smiles,
                    observed,
                    Some(&val_spec),
                    &sim_cfg,
                    &score_cfg,
                    &sug_cfg,
                    None,
                ) {
                    if !merged_eluc.ranked_candidates.is_empty() {
                        elucidation = merged_eluc;
                    }
                }
            }
            Some(exp_res)
        } else {
            None
        };

    Ok(DeNovoElucidationResult {
        generation,
        used_guided_search,
        elucidation,
        residual_critique,
        expansion,
    })
}

/// Checks whether a `StructureGenResult` contains a molecule isomorphic to `target_smiles`.
pub fn result_contains_smiles(res: &StructureGenResult, target_smiles: &str) -> bool {
    let Ok(mol) = AnalytMol::from_smiles(target_smiles) else {
        return false;
    };
    let n = mol.atoms.len();
    let mut colors = Vec::with_capacity(n);
    for a in &mol.atoms {
        let Some((idx, _)) = crate::chem_analyt::structure_gen::element_info_pub(&a.element) else {
            return false;
        };
        colors.push(idx as u8);
    }
    let mut adj = vec![0u8; n * n];
    for b in &mol.bonds {
        adj[b.a * n + b.b] = b.order;
        adj[b.b * n + b.a] = b.order;
    }
    let (_, code) = build_mol_and_arom_key_pub(&colors, &adj);
    let mut hex = String::with_capacity(code.len() * 2);
    for b in code {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    res.structures.iter().any(|s| s.canonical_key == hex)
}

/// Utility helper to avoid unused import warning on `element_symbol_pub` and `effective_arom_bond_flags_pub`.
#[allow(dead_code)]
fn _keep_exports_warm(mol: &AnalytMol) {
    let _ = element_symbol_pub(0);
    let _ = effective_arom_bond_flags_pub(mol);
    let _ = VecDeque::<usize>::new();
}

// Re-export helper for internal tests / callers.
pub use crate::chem_analyt::structure_gen::StructureGenConstraints;
