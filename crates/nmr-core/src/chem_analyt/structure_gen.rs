//! Clean-room Stage 1 exhaustive canonical multigraph generator and Stage 2
//! NMR-constraint-propagating de novo constitutional structure generator
//! (`docs/specs/31-de-novo-structure-generator.md`, `REQUEST_04` / Phase 39).
//!
//! # Clean-Room Literature Provenance
//! Implemented exclusively from peer-reviewed methods and standard graph theory
//! (zero RDKit, GPL/LGPL, or proprietary source code consulted):
//! - **Faulon, J.-L.** (1996). *Stochastic Generator of Chemical Structure. 2. Using
//!   Simulated Annealing To Search the Space of Constitutional Isomers.*
//!   *J. Chem. Inf. Comput. Sci.* **36**(4), 731–740.
//! - **McKay, B. D.** (1981). *Practical Graph Isomorphism.* *Congressus Numerantium*
//!   **30**, 45–87; **McKay, B. D. & Piperno, A.** (2014). *Practical Graph Isomorphism, II.*
//!   *J. Symb. Comput.* **60**, 94–112 (color refinement, individualization-refinement
//!   canonical labeling, and automorphism-orbit canonical construction path pruning).
//! - **Nuzillard, J.-M. & Massiot, G.** (1991). *Logic for structure determination.*
//!   *Anal. Chim. Acta* **242**, 37–41 (incremental graph construction constrained by
//!   2D NMR bond-distance correlations).
//! - **Elyashberg, M. E., Williams, A. J. & Blinov, K. A.** (2012). *Contemporary
//!   Computer-Assisted Approaches to Molecular Structure Elucidation.* Royal Society
//!   of Chemistry (CASE fault tolerance for long-range `4J` HMBC correlations, ambiguous
//!   peak candidate sets, and exchangeable-proton handling).
//!
//! # Valence Convention
//! Stage 1 neutral standard valences:
//! `C=4, N=3, O=2, S=2, P=3, F=1, Cl=1, Br=1, I=1, Si=4, B=3, H=1`.
//! Hypervalent states (`S(IV)`, `S(VI)`, `P(V)`) and zwitterions / formal charges are
//! intentionally excluded from standard-valence neutral enumeration.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::mass_props::parse_formula_counts;
use crate::chem_analyt::{AnalytAtom, AnalytBond, AnalytMol};

/// Supported elements in fixed canonical color order.
const SUPPORTED_ELEMENTS: &[(&str, u8, u8)] = &[
    // (symbol, standard neutral valence, canonical color rank)
    ("C", 4, 0),
    ("Si", 4, 1),
    ("N", 3, 2),
    ("P", 3, 3),
    ("B", 3, 4),
    ("O", 2, 5),
    ("S", 2, 6),
    ("F", 1, 7),
    ("Cl", 1, 8),
    ("Br", 1, 9),
    ("I", 1, 10),
];

const NUM_HEAVY_ELEMENTS: usize = SUPPORTED_ELEMENTS.len();

/// Element index (color rank) and standard neutral valence for supported heavy atoms.
fn element_info(symbol: &str) -> Option<(usize, u8)> {
    SUPPORTED_ELEMENTS
        .iter()
        .find(|&&(sym, _, _)| sym == symbol)
        .map(|&(_, val, rank)| (rank as usize, val))
}

fn element_symbol(rank: u8) -> &'static str {
    SUPPORTED_ELEMENTS
        .get(rank as usize)
        .map(|&(sym, _, _)| sym)
        .unwrap_or("C")
}

fn element_valence(rank: u8) -> u8 {
    SUPPORTED_ELEMENTS
        .get(rank as usize)
        .map(|&(_, val, _)| val)
        .unwrap_or(0)
}

/// Errors produced by formula parsing, constraint validation, or structure generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructureGenError {
    InvalidFormula(String),
    UnsupportedElement(String),
    InfeasibleFormula(String),
    InvalidConstraint(String),
    AboveExhaustiveCap {
        heavy_atoms: usize,
        cap: usize,
        message: String,
    },
}

impl fmt::Display for StructureGenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormula(msg) => write!(f, "invalid molecular formula: {msg}"),
            Self::UnsupportedElement(el) => write!(f, "unsupported element in formula: {el}"),
            Self::InfeasibleFormula(msg) => write!(f, "infeasible molecular formula: {msg}"),
            Self::InvalidConstraint(msg) => write!(f, "invalid constraint: {msg}"),
            Self::AboveExhaustiveCap {
                heavy_atoms,
                cap,
                message,
            } => write!(
                f,
                "formula has {heavy_atoms} heavy atoms (exceeds Stage 1 exhaustive cap {cap}): {message}"
            ),
        }
    }
}

impl std::error::Error for StructureGenError {}

/// Parsed neutral molecular formula over `{C, H, N, O, S, P, F, Cl, Br, I, Si, B}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Formula {
    heavy_counts: [usize; NUM_HEAVY_ELEMENTS],
    h_count: usize,
}

impl Formula {
    /// Returns the number of atoms of `element` (supports `"H"` and supported heavy elements).
    pub fn element_count(&self, element: &str) -> usize {
        if element == "H" {
            return self.h_count;
        }
        element_info(element)
            .map(|(idx, _)| self.heavy_counts[idx])
            .unwrap_or(0)
    }

    /// Total number of hydrogens.
    pub fn h_count(&self) -> usize {
        self.h_count
    }

    /// Total number of non-hydrogen (heavy) atoms.
    pub fn heavy_atom_count(&self) -> usize {
        self.heavy_counts.iter().sum()
    }

    /// Sum of standard neutral valences of all heavy atoms.
    pub fn total_heavy_valence(&self) -> usize {
        self.heavy_counts
            .iter()
            .enumerate()
            .map(|(idx, &cnt)| cnt * element_valence(idx as u8) as usize)
            .sum()
    }

    /// Ring and Double Bond Equivalence (RDBE / degree of unsaturation) under standard
    /// neutral valences: `((sum_i n_i * (v_i - 2)) + 2) / 2`.
    pub fn rdbe(&self) -> f64 {
        let mut acc: i64 = 2 - self.h_count as i64;
        for (idx, &cnt) in self.heavy_counts.iter().enumerate() {
            let v = element_valence(idx as u8) as i64;
            acc += (cnt as i64) * (v - 2);
        }
        acc as f64 / 2.0
    }

    /// Formats the formula in standard Hill order (`C`, then `H`, then alphabetical).
    pub fn to_hill_string(&self) -> String {
        let mut out = String::new();
        let append = |buf: &mut String, sym: &str, count: usize| {
            if count == 0 {
                return;
            }
            buf.push_str(sym);
            if count > 1 {
                buf.push_str(&count.to_string());
            }
        };
        let c = self.element_count("C");
        if c > 0 {
            append(&mut out, "C", c);
            append(&mut out, "H", self.h_count);
            let mut rest: Vec<(&str, usize)> = SUPPORTED_ELEMENTS
                .iter()
                .filter(|&&(sym, _, _)| sym != "C")
                .map(|&(sym, _, _)| (sym, self.element_count(sym)))
                .filter(|&(_, cnt)| cnt > 0)
                .collect();
            rest.sort_by_key(|&(sym, _)| sym);
            for (sym, cnt) in rest {
                append(&mut out, sym, cnt);
            }
        } else {
            let mut all: Vec<(&str, usize)> = SUPPORTED_ELEMENTS
                .iter()
                .map(|&(sym, _, _)| (sym, self.element_count(sym)))
                .filter(|&(_, cnt)| cnt > 0)
                .collect();
            if self.h_count > 0 {
                all.push(("H", self.h_count));
            }
            all.sort_by_key(|&(sym, _)| sym);
            for (sym, cnt) in all {
                append(&mut out, sym, cnt);
            }
        }
        out
    }

    fn heavy_atom_list(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.heavy_atom_count());
        for (idx, &cnt) in self.heavy_counts.iter().enumerate() {
            for _ in 0..cnt {
                out.push(idx as u8);
            }
        }
        out
    }

    fn validate_feasibility(&self) -> Result<usize, StructureGenError> {
        let n = self.heavy_atom_count();
        if n == 0 {
            return Err(StructureGenError::InfeasibleFormula(
                "formula must contain at least one heavy atom".to_string(),
            ));
        }
        let total_v = self.total_heavy_valence();
        if total_v < self.h_count {
            return Err(StructureGenError::InfeasibleFormula(format!(
                "{} has more hydrogens ({}) than total heavy-atom valence ({})",
                self.to_hill_string(),
                self.h_count,
                total_v
            )));
        }
        let diff = total_v - self.h_count;
        if !diff.is_multiple_of(2) {
            return Err(StructureGenError::InfeasibleFormula(format!(
                "{} violates valence parity (heavy valence {total_v} - H {} = {diff} is odd)",
                self.to_hill_string(),
                self.h_count
            )));
        }
        let total_bos = diff / 2;
        if n > 1 && total_bos < n - 1 {
            return Err(StructureGenError::InfeasibleFormula(format!(
                "{} cannot form a connected graph (needs >= {} bonds, has {total_bos})",
                self.to_hill_string(),
                n - 1
            )));
        }
        Ok(total_bos)
    }
}

/// Parses a molecular formula (Hill-ordered or general) supporting
/// `C, H, N, O, S, P, F, Cl, Br, I, Si, B`.
pub fn parse_molecular_formula(hill: &str) -> Result<Formula, StructureGenError> {
    let counts = parse_formula_counts(hill).map_err(StructureGenError::InvalidFormula)?;
    let mut heavy_counts = [0usize; NUM_HEAVY_ELEMENTS];
    let mut h_count = 0usize;
    for (el, cnt) in counts {
        if el == "H" {
            h_count = h_count.saturating_add(cnt);
        } else if let Some((idx, _)) = element_info(&el) {
            heavy_counts[idx] = heavy_counts[idx].saturating_add(cnt);
        } else {
            return Err(StructureGenError::UnsupportedElement(el));
        }
    }
    let formula = Formula {
        heavy_counts,
        h_count,
    };
    if formula.heavy_atom_count() == 0 && formula.h_count == 0 {
        return Err(StructureGenError::InvalidFormula(
            "empty molecular formula".to_string(),
        ));
    }
    Ok(formula)
}

/// Honest termination status for structure generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchStatus {
    /// Complete search finished without hitting any limit or cancellation.
    Exhaustive,
    /// Stopped after reaching `max_candidates` unique isomers.
    StoppedAtCandidateLimit,
    /// Stopped after exceeding `max_time_ms`.
    StoppedAtTimeLimit,
    /// Stopped after exploring `max_nodes` search nodes.
    StoppedAtNodeLimit,
    /// Stopped cleanly due to the caller's cancellation flag.
    Cancelled,
}

/// Carbon multiplicity from DEPT / edited-HSQC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CarbonMultiplicityConstraint {
    /// Quaternary carbon (`0` attached H, required heavy-atom bond-order sum `4`).
    C,
    /// Methine (`1` attached H, required heavy-atom bond-order sum `3`).
    CH,
    /// Methylene (`2` attached H, required heavy-atom bond-order sum `2`).
    CH2,
    /// Methyl (`3` attached H, required heavy-atom bond-order sum `1`).
    CH3,
}

impl CarbonMultiplicityConstraint {
    pub fn h_count(self) -> u8 {
        match self {
            Self::C => 0,
            Self::CH => 1,
            Self::CH2 => 2,
            Self::CH3 => 3,
        }
    }
}

/// Per-atom constraint node (e.g., from DEPT / edited-HSQC / heteroatom knowledge).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomConstraint {
    pub id: usize,
    pub element: String,
    pub carbon_multiplicity: Option<CarbonMultiplicityConstraint>,
    pub exact_h_count: Option<u8>,
    pub h_count_range: Option<(u8, u8)>,
    /// Exchangeable proton bearing atom (`OH`, `NH`, `SH`). Bypasses strict HSQC/COSY pruning.
    pub exchangeable: bool,
    pub label: Option<String>,
}

impl AtomConstraint {
    /// Constructs a carbon constraint with a DEPT / edited-HSQC multiplicity.
    pub fn carbon(id: usize, mult: CarbonMultiplicityConstraint) -> Self {
        Self {
            id,
            element: "C".to_string(),
            carbon_multiplicity: Some(mult),
            exact_h_count: None,
            h_count_range: None,
            exchangeable: false,
            label: None,
        }
    }

    /// Constructs a heteroatom or unconstrained atom constraint.
    pub fn hetero(id: usize, element: &str) -> Self {
        Self {
            id,
            element: element.to_string(),
            carbon_multiplicity: None,
            exact_h_count: None,
            h_count_range: None,
            exchangeable: false,
            label: None,
        }
    }

    pub fn with_exact_h(mut self, h: u8) -> Self {
        self.exact_h_count = Some(h);
        self
    }

    pub fn with_h_range(mut self, min_h: u8, max_h: u8) -> Self {
        self.h_count_range = Some((min_h, max_h));
        self
    }

    pub fn with_exchangeable(mut self, exchangeable: bool) -> Self {
        self.exchangeable = exchangeable;
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// 2D NMR correlation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorrelationKind {
    /// 1-bond attachment (`¹H–X` self-attachment when sets overlap, or direct heavy-atom
    /// 1-bond `d == 1` when `from_nodes` and `to_nodes` are disjoint).
    Hsqc,
    /// `¹H–¹H` COSY correlation: topological distance `1..=3` (or `1..=4` if `allow_long_range`).
    Cosy,
    /// Heteronuclear HMBC correlation: topological distance `2..=3` (or `2..=4` if `allow_long_range`).
    Hmbc,
}

/// Correlation link between candidate sets of [`AtomConstraint`] node IDs.
///
/// Overlapped / ambiguous cross-peaks are encoded with `len > 1` candidate sets; the link
/// is satisfied if *any* pair `(u, v) in from_nodes × to_nodes` meets the distance rule.
/// Missing cross-peaks never prune any graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorrelationLink {
    pub kind: CorrelationKind,
    pub from_nodes: Vec<usize>,
    pub to_nodes: Vec<usize>,
    /// Permits 4-bond long-range couplings (`4J` COSY or `4J` HMBC).
    pub allow_long_range: bool,
    pub label: Option<String>,
}

impl CorrelationLink {
    pub fn new(kind: CorrelationKind, from_nodes: Vec<usize>, to_nodes: Vec<usize>) -> Self {
        Self {
            kind,
            from_nodes,
            to_nodes,
            allow_long_range: false,
            label: None,
        }
    }

    pub fn with_long_range(mut self, allow: bool) -> Self {
        self.allow_long_range = allow;
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Edge in a required or forbidden substructure fragment pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentBond {
    pub a: usize,
    pub b: usize,
    /// Required exact bond order (`1`, `2`, or `3`).
    pub order: u8,
}

/// Small substructure motif for incremental required/forbidden fragment propagation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FragmentPattern {
    pub name: String,
    /// Element symbol per fragment node (`"*"` matches any heavy atom).
    pub elements: Vec<String>,
    pub bonds: Vec<FragmentBond>,
}

/// Complete Stage 2 constraint specification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructureGenConstraints {
    pub atom_constraints: Vec<AtomConstraint>,
    pub correlations: Vec<CorrelationLink>,
    pub required_fragments: Vec<FragmentPattern>,
    pub forbidden_fragments: Vec<FragmentPattern>,
}

impl StructureGenConstraints {
    pub fn is_empty(&self) -> bool {
        self.atom_constraints.is_empty()
            && self.correlations.is_empty()
            && self.required_fragments.is_empty()
            && self.forbidden_fragments.is_empty()
    }
}

/// Execution configuration for [`generate_structures`].
#[derive(Debug, Clone)]
pub struct StructureGenConfig {
    /// Deterministic seed (default `42`).
    pub seed: u64,
    /// Maximum number of unique canonical isomers to collect (default `5_000`).
    pub max_candidates: usize,
    /// Optional wall-clock limit in milliseconds (ignored on `wasm32-unknown-unknown`).
    pub max_time_ms: Option<u64>,
    /// Optional limit on explored search nodes.
    pub max_nodes: Option<u64>,
    /// Maximum tolerated HMBC violations (default `1`, tolerating a `4J` peak / artefact).
    pub max_hmbc_violations: usize,
    /// Maximum tolerated COSY violations (default `0`).
    pub max_cosy_violations: usize,
    /// Stage 1 exhaustive heavy-atom cap (default `Some(8)`; set higher or `None` to override).
    pub max_exhaustive_heavy_atoms: Option<usize>,
    /// Optional cooperative cancellation flag.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for StructureGenConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            max_candidates: 5_000,
            max_time_ms: None,
            max_nodes: None,
            max_hmbc_violations: 1,
            max_cosy_violations: 0,
            max_exhaustive_heavy_atoms: Some(8),
            cancel: None,
        }
    }
}

/// One generated constitutional isomer with perceived aromaticity and canonical identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedStructure {
    pub mol: AnalytMol,
    pub smiles: String,
    pub canonical_key: String,
    pub hmbc_violations: usize,
    pub cosy_violations: usize,
    pub warnings: Vec<String>,
}

/// Output summary returned by [`generate_structures`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructureGenResult {
    pub formula: String,
    pub status: SearchStatus,
    pub structures: Vec<GeneratedStructure>,
    pub nodes_explored: u64,
    pub nodes_pruned: u64,
    pub duplicates_rejected: u64,
    pub elapsed_ms: f64,
    pub warnings: Vec<String>,
}

/// Timer abstraction that compiles cleanly on `wasm32-unknown-unknown`.
struct SearchTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
    max_ms: Option<u64>,
}

impl SearchTimer {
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

// ---------------------------------------------------------------------------
// Union-Find for exact automorphism orbit maintenance
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact McKay-style color refinement + individualization-refinement labeling
// ---------------------------------------------------------------------------

struct CanonicalResult {
    /// Flattened canonical code: `colors[perm[0..n]]` followed by upper triangle of `adj`.
    code: Vec<u8>,
    /// Canonical vertex ordering `perm[canon_pos] = orig_vertex`.
    perm: Vec<usize>,
    /// Exact orbit union-find for `Aut(G)`.
    orbit_uf: UnionFind,
}

fn refine_partition(n: usize, adj: &[u8], cells: &mut Vec<Vec<usize>>) {
    let mut cell_of = vec![0usize; n];
    loop {
        for (ci, cell) in cells.iter().enumerate() {
            for &v in cell {
                cell_of[v] = ci;
            }
        }
        let mut new_cells: Vec<Vec<usize>> = Vec::with_capacity(cells.len());
        let mut changed = false;
        for cell in cells.iter() {
            if cell.len() <= 1 {
                new_cells.push(cell.clone());
                continue;
            }
            let mut sigs: Vec<(Vec<(usize, u8)>, usize)> = Vec::with_capacity(cell.len());
            for &v in cell {
                let row = v * n;
                let mut sig: Vec<(usize, u8)> = Vec::new();
                for (u, &cu) in cell_of.iter().enumerate() {
                    let w = adj[row + u];
                    if w > 0 {
                        sig.push((cu, w));
                    }
                }
                sig.sort_unstable();
                sigs.push((sig, v));
            }
            sigs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut start = 0usize;
            while start < sigs.len() {
                let mut end = start + 1;
                while end < sigs.len() && sigs[end].0 == sigs[start].0 {
                    end += 1;
                }
                let mut sub: Vec<usize> = sigs[start..end].iter().map(|&(_, v)| v).collect();
                sub.sort_unstable();
                new_cells.push(sub);
                start = end;
            }
            if new_cells.last().map(|c| c.len()).unwrap_or(0) != cell.len() {
                changed = true;
            }
        }
        if !changed {
            return;
        }
        *cells = new_cells;
    }
}

fn encode_graph(n: usize, colors: &[u8], adj: &[u8], perm: &[usize]) -> Vec<u8> {
    let mut code = Vec::with_capacity(n + n * (n.saturating_sub(1)) / 2);
    for &v in perm {
        code.push(colors[v]);
    }
    for i in 0..n {
        let vi = perm[i];
        let row = vi * n;
        for &vj in &perm[(i + 1)..n] {
            code.push(adj[row + vj]);
        }
    }
    code
}

struct MckayCtx<'a> {
    n: usize,
    colors: &'a [u8],
    adj: &'a [u8],
    first_code: Option<Vec<u8>>,
    first_perm: Vec<usize>,
    best_code: Option<Vec<u8>>,
    best_perm: Vec<usize>,
    aut_gens: Vec<Vec<usize>>,
    orbit_uf: UnionFind,
}

impl<'a> MckayCtx<'a> {
    fn record_aut(&mut self, perm_a: &[usize], perm_b: &[usize]) {
        let n = self.n;
        let mut sigma = vec![0usize; n];
        for i in 0..n {
            sigma[perm_a[i]] = perm_b[i];
        }
        let is_id = sigma.iter().enumerate().all(|(i, &s)| i == s);
        if is_id {
            return;
        }
        for (i, &si) in sigma.iter().enumerate().take(n) {
            self.orbit_uf.union(i, si);
        }
        if self.aut_gens.len() < 256 && !self.aut_gens.contains(&sigma) {
            self.aut_gens.push(sigma);
        }
    }

    fn search(&mut self, cells: Vec<Vec<usize>>, ancestors: &mut Vec<usize>) {
        // Find first non-singleton cell.
        let target = cells.iter().position(|c| c.len() > 1);
        let Some(cell_idx) = target else {
            let perm: Vec<usize> = cells.into_iter().map(|c| c[0]).collect();
            let code = encode_graph(self.n, self.colors, self.adj, &perm);
            if self.first_code.is_none() {
                self.first_code = Some(code.clone());
                self.first_perm = perm.clone();
                self.best_code = Some(code);
                self.best_perm = perm;
                return;
            }
            if self.first_code.as_deref() == Some(code.as_slice()) {
                let fp = self.first_perm.clone();
                self.record_aut(&fp, &perm);
            }
            if let Some(best) = self.best_code.as_deref() {
                if code.as_slice() < best {
                    self.best_code = Some(code);
                    self.best_perm = perm;
                } else if code.as_slice() == best {
                    let bp = self.best_perm.clone();
                    self.record_aut(&bp, &perm);
                }
            }
            return;
        };

        let cell_verts = cells[cell_idx].clone();
        let mut tried: Vec<usize> = Vec::with_capacity(cell_verts.len());
        for &v in &cell_verts {
            // Check whether `v` lies in the same orbit as an already-tried sibling under
            // the subgroup of discovered automorphisms fixing all individualized ancestors.
            if !tried.is_empty() && !self.aut_gens.is_empty() {
                let mut local_uf = UnionFind::new(self.n);
                for gen in &self.aut_gens {
                    if ancestors.iter().all(|&a| gen[a] == a) {
                        for (i, &g) in gen.iter().enumerate() {
                            local_uf.union(i, g);
                        }
                    }
                }
                let rv = local_uf.find(v);
                if tried.iter().any(|&t| local_uf.find(t) == rv) {
                    continue;
                }
            }
            tried.push(v);

            let mut next_cells = cells.clone();
            let rest: Vec<usize> = cell_verts.iter().copied().filter(|&u| u != v).collect();
            next_cells[cell_idx] = vec![v];
            next_cells.insert(cell_idx + 1, rest);
            refine_partition(self.n, self.adj, &mut next_cells);
            ancestors.push(v);
            self.search(next_cells, ancestors);
            ancestors.pop();
        }
    }
}

fn canonical_label(n: usize, colors: &[u8], adj: &[u8]) -> CanonicalResult {
    let mut by_color: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
    for (v, &c) in colors.iter().enumerate() {
        by_color.entry(c).or_default().push(v);
    }
    let mut cells: Vec<Vec<usize>> = by_color.into_values().collect();
    refine_partition(n, adj, &mut cells);

    let mut ctx = MckayCtx {
        n,
        colors,
        adj,
        first_code: None,
        first_perm: Vec::new(),
        best_code: None,
        best_perm: Vec::new(),
        aut_gens: Vec::new(),
        orbit_uf: UnionFind::new(n),
    };
    let mut ancestors = Vec::with_capacity(n);
    ctx.search(cells, &mut ancestors);
    CanonicalResult {
        code: ctx.best_code.unwrap_or_default(),
        perm: ctx.best_perm,
        orbit_uf: ctx.orbit_uf,
    }
}

/// Computes all articulation points (cut vertices) of a connected graph using Tarjan's DFS.
fn find_cut_vertices(n: usize, adj: &[u8]) -> Vec<bool> {
    let is_cut = vec![false; n];
    if n <= 2 {
        return is_cut;
    }
    struct CutCtx<'a> {
        n: usize,
        adj: &'a [u8],
        disc: Vec<usize>,
        low: Vec<usize>,
        parent: Vec<usize>,
        is_cut: Vec<bool>,
        timer: usize,
    }

    impl CutCtx<'_> {
        fn dfs(&mut self, u: usize) {
            let mut children = 0usize;
            self.disc[u] = self.timer;
            self.low[u] = self.timer;
            self.timer += 1;
            let row = u * self.n;
            for v in 0..self.n {
                if self.adj[row + v] == 0 {
                    continue;
                }
                if self.disc[v] == 0 {
                    children += 1;
                    self.parent[v] = u;
                    self.dfs(v);
                    if self.low[v] < self.low[u] {
                        self.low[u] = self.low[v];
                    }
                    if self.parent[u] == usize::MAX && children > 1 {
                        self.is_cut[u] = true;
                    }
                    if self.parent[u] != usize::MAX && self.low[v] >= self.disc[u] {
                        self.is_cut[u] = true;
                    }
                } else if v != self.parent[u] && self.disc[v] < self.low[u] {
                    self.low[u] = self.disc[v];
                }
            }
        }
    }

    let mut ctx = CutCtx {
        n,
        adj,
        disc: vec![0usize; n],
        low: vec![0usize; n],
        parent: vec![usize::MAX; n],
        is_cut: vec![false; n],
        timer: 1usize,
    };
    ctx.dfs(0);
    ctx.is_cut
}

fn is_connected(n: usize, adj: &[u8]) -> bool {
    if n <= 1 {
        return true;
    }
    let mut seen = vec![false; n];
    let mut queue = VecDeque::with_capacity(n);
    seen[0] = true;
    queue.push_back(0usize);
    let mut count = 1usize;
    while let Some(u) = queue.pop_front() {
        let row = u * n;
        for v in 0..n {
            if adj[row + v] > 0 && !seen[v] {
                seen[v] = true;
                count += 1;
                queue.push_back(v);
            }
        }
    }
    count == n
}

fn format_canonical_key(code: &[u8]) -> String {
    let mut s = String::with_capacity(code.len() * 2);
    for &b in code {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn build_generated_structure(
    colors: &[u8],
    adj: &[u8],
    canonical_code: &[u8],
    hmbc_violations: usize,
    cosy_violations: usize,
    warnings: Vec<String>,
) -> GeneratedStructure {
    let n = colors.len();
    let mut mol = AnalytMol::new();
    for &c in colors {
        let sym = element_symbol(c);
        mol.add_atom(AnalytAtom::new(sym));
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let order = adj[i * n + j];
            if order > 0 {
                mol.add_bond(AnalytBond::new(i, j, order));
            }
        }
    }
    mol.perceive_aromaticity();
    let smiles = mol.to_smiles();
    GeneratedStructure {
        mol,
        smiles,
        canonical_key: format_canonical_key(canonical_code),
        hmbc_violations,
        cosy_violations,
        warnings,
    }
}

/// Exact necessary upper bound on total remaining bond orders from adding `r` remaining
/// heavy atoms with counts `rem_el` to a partial graph having free valences `rem_val`.
fn remaining_bonds_feasible(
    rem_val: &[u8],
    rem_el: &[usize; NUM_HEAVY_ELEMENTS],
    h_target: usize,
) -> bool {
    let f_val: usize = rem_val.iter().map(|&v| v as usize).sum();
    let mut r = 0usize;
    let mut r_val = 0usize;
    for (ei, &cnt) in rem_el.iter().enumerate() {
        r += cnt;
        r_val += cnt * element_valence(ei as u8) as usize;
    }
    if r == 0 {
        return f_val == h_target;
    }
    if f_val + r_val < h_target {
        return false;
    }
    let diff = f_val + r_val - h_target;
    if !diff.is_multiple_of(2) {
        return false;
    }
    let e_rem = diff / 2;
    if e_rem < r || f_val == 0 {
        return false;
    }
    // Every cross bond consumes 1 unit from f_val and 1 from r_val; every internal bond
    // consumes 2 from r_val: e_rem <= floor((r_val + min(f_val, r_val)) / 2).
    let max_e_val = (r_val + f_val.min(r_val)) / 2;
    if e_rem > max_e_val {
        return false;
    }
    // Simple-multigraph pairwise capacity bound (max bond order 3 between any pair).
    let mut e_cross_cap = 0usize;
    for &fv in rem_val {
        if fv == 0 {
            continue;
        }
        for (ei, &cnt) in rem_el.iter().enumerate() {
            if cnt > 0 {
                let rv = element_valence(ei as u8);
                e_cross_cap += cnt * (fv.min(rv).min(3) as usize);
            }
        }
    }
    let mut e_int_cap = 0usize;
    for ei in 0..NUM_HEAVY_ELEMENTS {
        let ci = rem_el[ei];
        if ci == 0 {
            continue;
        }
        let vi = element_valence(ei as u8);
        if ci >= 2 {
            e_int_cap += ci * (ci - 1) / 2 * (vi.min(3) as usize);
        }
        for (ej, &cj) in rem_el.iter().enumerate().skip(ei + 1) {
            if cj > 0 {
                let vj = element_valence(ej as u8);
                e_int_cap += ci * cj * (vi.min(vj).min(3) as usize);
            }
        }
    }
    e_rem <= e_cross_cap.min(f_val) + e_int_cap.min(r_val / 2)
}

/// Enumerates all bond-order vectors `w[0..k]` with `0 <= w[u] <= min(rem_val[u], 3)` and
/// `min_sum <= sum(w) <= max_sum`.
fn enum_bond_vectors(
    rem_val: &[u8],
    min_sum: usize,
    max_sum: usize,
    callback: &mut impl FnMut(&[u8]),
) {
    let k = rem_val.len();
    let mut suf_cap = vec![0usize; k + 1];
    for i in (0..k).rev() {
        suf_cap[i] = suf_cap[i + 1] + rem_val[i].min(3) as usize;
    }
    let w = vec![0u8; k];

    struct BondEnumCtx<'a> {
        rem_val: &'a [u8],
        suf_cap: Vec<usize>,
        min_sum: usize,
        max_sum: usize,
        w: Vec<u8>,
    }

    impl BondEnumCtx<'_> {
        fn rec(&mut self, idx: usize, cur_sum: usize, callback: &mut impl FnMut(&[u8])) {
            if idx == self.rem_val.len() {
                if cur_sum >= self.min_sum && cur_sum <= self.max_sum {
                    callback(&self.w);
                }
                return;
            }
            if cur_sum + self.suf_cap[idx] < self.min_sum {
                return;
            }
            let max_here = self.rem_val[idx].min(3) as usize;
            let max_allowed = max_here.min(self.max_sum - cur_sum);
            for order in 0..=max_allowed {
                self.w[idx] = order as u8;
                self.rec(idx + 1, cur_sum + order, callback);
            }
            self.w[idx] = 0;
        }
    }

    let mut ctx = BondEnumCtx {
        rem_val,
        suf_cap,
        min_sum,
        max_sum,
        w,
    };
    ctx.rec(0, 0, callback);
}

// ---------------------------------------------------------------------------
// Stage 1: Exhaustive orderly canonical multigraph generator
// ---------------------------------------------------------------------------

struct Stage1State {
    n: usize,
    h_target: usize,
    structures: Vec<GeneratedStructure>,
    nodes_explored: u64,
    nodes_pruned: u64,
    duplicates_rejected: u64,
    status: SearchStatus,
    timer: SearchTimer,
    max_candidates: usize,
    max_nodes: Option<u64>,
    cancel: Option<Arc<AtomicBool>>,
}

impl Stage1State {
    fn check_stop(&mut self) -> bool {
        if let Some(flag) = &self.cancel {
            if flag.load(Ordering::Relaxed) {
                self.status = SearchStatus::Cancelled;
                return true;
            }
        }
        if self.timer.is_expired() {
            self.status = SearchStatus::StoppedAtTimeLimit;
            return true;
        }
        if let Some(max_n) = self.max_nodes {
            if self.nodes_explored >= max_n {
                self.status = SearchStatus::StoppedAtNodeLimit;
                return true;
            }
        }
        if self.structures.len() >= self.max_candidates {
            self.status = SearchStatus::StoppedAtCandidateLimit;
            return true;
        }
        false
    }

    fn expand(
        &mut self,
        colors: &[u8],
        adj: &[u8],
        rem_val: &[u8],
        rem_el: &[usize; NUM_HEAVY_ELEMENTS],
    ) {
        if self.check_stop() {
            return;
        }
        self.nodes_explored += 1;
        let k = colors.len();
        let r = self.n - k;

        if r == 0 {
            let f_val: usize = rem_val.iter().map(|&v| v as usize).sum();
            if f_val == self.h_target {
                let canon = canonical_label(k, colors, adj);
                let gs = build_generated_structure(colors, adj, &canon.code, 0, 0, Vec::new());
                self.structures.push(gs);
                if self.structures.len() >= self.max_candidates {
                    self.status = SearchStatus::StoppedAtCandidateLimit;
                }
            }
            return;
        }

        if !remaining_bonds_feasible(rem_val, rem_el, self.h_target) {
            self.nodes_pruned += 1;
            return;
        }

        let f_val: usize = rem_val.iter().map(|&v| v as usize).sum();
        let r_val: usize = rem_el
            .iter()
            .enumerate()
            .map(|(ei, &cnt)| cnt * element_valence(ei as u8) as usize)
            .sum();
        let e_rem = (f_val + r_val - self.h_target) / 2;

        // Bound on total bond order added by the new vertex `k`.
        let max_sum_global = e_rem.saturating_sub(r - 1);
        let min_sum_global = if r == 1 { e_rem } else { 1 };

        // Collect children per parent so symmetric extensions of `H` emit each unique child once.
        let mut seen_children: BTreeSet<Vec<u8>> = BTreeSet::new();
        struct Stage1Child {
            colors: Vec<u8>,
            adj: Vec<u8>,
            rem_val: Vec<u8>,
            rem_el: [usize; NUM_HEAVY_ELEMENTS],
        }
        let mut next_children: Vec<Stage1Child> = Vec::new();

        for ei in 0..NUM_HEAVY_ELEMENTS {
            if rem_el[ei] == 0 {
                continue;
            }
            let new_el = ei as u8;
            let new_val = element_valence(new_el);
            let max_sum = max_sum_global.min(new_val as usize).min(f_val);
            if max_sum < min_sum_global {
                continue;
            }
            let mut next_rem_el = *rem_el;
            next_rem_el[ei] -= 1;

            let mut local_pruned = 0u64;
            let mut local_dups = 0u64;
            let h_target = self.h_target;

            enum_bond_vectors(rem_val, min_sum_global, max_sum, &mut |w| {
                let w_sum: usize = w.iter().map(|&x| x as usize).sum();
                let mut child_rem_val = Vec::with_capacity(k + 1);
                for i in 0..k {
                    child_rem_val.push(rem_val[i] - w[i]);
                }
                child_rem_val.push(new_val - w_sum as u8);

                if !remaining_bonds_feasible(&child_rem_val, &next_rem_el, h_target) {
                    local_pruned += 1;
                    return;
                }

                let nk = k + 1;
                let mut child_colors = Vec::with_capacity(nk);
                child_colors.extend_from_slice(colors);
                child_colors.push(new_el);

                let mut child_adj = vec![0u8; nk * nk];
                for i in 0..k {
                    for j in (i + 1)..k {
                        let o = adj[i * k + j];
                        child_adj[i * nk + j] = o;
                        child_adj[j * nk + i] = o;
                    }
                }
                for (i, &order) in w.iter().enumerate() {
                    if order > 0 {
                        child_adj[i * nk + k] = order;
                        child_adj[k * nk + i] = order;
                    }
                }

                let mut canon = canonical_label(nk, &child_colors, &child_adj);
                // Canonical construction path test (McKay 1981 / 1998):
                // Accept iff the newly added vertex `k` lies in the Aut(G)-orbit of the
                // last non-cut vertex in the canonical labeling.
                let is_cut = find_cut_vertices(nk, &child_adj);
                let mut p_star = None;
                for &v in canon.perm.iter().rev() {
                    if !is_cut[v] {
                        p_star = Some(v);
                        break;
                    }
                }
                let Some(u_star) = p_star else {
                    local_pruned += 1;
                    return;
                };
                if canon.orbit_uf.find(k) != canon.orbit_uf.find(u_star) {
                    local_dups += 1;
                    return;
                }
                if !seen_children.insert(canon.code.clone()) {
                    local_dups += 1;
                    return;
                }
                next_children.push(Stage1Child {
                    colors: child_colors,
                    adj: child_adj,
                    rem_val: child_rem_val,
                    rem_el: next_rem_el,
                });
            });

            self.nodes_pruned += local_pruned;
            self.duplicates_rejected += local_dups;
        }

        // Deterministic child ordering (already canonical by element and bond vector order).
        for child in next_children {
            self.expand(&child.colors, &child.adj, &child.rem_val, &child.rem_el);
            if self.status != SearchStatus::Exhaustive {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: During-generation NMR constraint propagation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Slot {
    element: u8,
    val: u8,
    min_bos: u8,
    max_bos: u8,
    exchangeable: bool,
    constraint_id: Option<usize>,
}

#[derive(Debug, Clone)]
struct ResolvedLink {
    kind: CorrelationKind,
    from_slots: Vec<usize>,
    to_slots: Vec<usize>,
    allow_long_range: bool,
    /// True if all candidates on either endpoint are exchangeable (for HSQC/COSY bypass).
    bypass_strict: bool,
    /// True if `from_slots` and `to_slots` overlap (self-HSQC H-bearing check).
    overlapping: bool,
    label: Option<String>,
}

#[derive(Debug, Clone)]
struct CompiledFragment {
    elements: Vec<Option<u8>>, // None == wildcard "*"
    edges: Vec<(usize, usize, u8)>,
    adj: Vec<Vec<(usize, u8)>>,
}

impl CompiledFragment {
    fn compile(pat: &FragmentPattern) -> Result<Self, StructureGenError> {
        if pat.elements.is_empty() {
            return Err(StructureGenError::InvalidConstraint(format!(
                "fragment '{}' has no atoms",
                pat.name
            )));
        }
        let m = pat.elements.len();
        let mut elements = Vec::with_capacity(m);
        for el in &pat.elements {
            if el == "*" {
                elements.push(None);
            } else if let Some((idx, _)) = element_info(el) {
                elements.push(Some(idx as u8));
            } else {
                return Err(StructureGenError::UnsupportedElement(el.clone()));
            }
        }
        let mut adj = vec![Vec::new(); m];
        let mut edges = Vec::with_capacity(pat.bonds.len());
        let mut seen = BTreeSet::new();
        for b in &pat.bonds {
            if b.a >= m || b.b >= m || b.a == b.b {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "fragment '{}' has invalid bond ({}, {})",
                    pat.name, b.a, b.b
                )));
            }
            if !(1..=3).contains(&b.order) {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "fragment '{}' has invalid bond order {}",
                    pat.name, b.order
                )));
            }
            let key = (b.a.min(b.b), b.a.max(b.b));
            if !seen.insert(key) {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "fragment '{}' has duplicate bond ({}, {})",
                    pat.name, b.a, b.b
                )));
            }
            edges.push((b.a, b.b, b.order));
            adj[b.a].push((b.b, b.order));
            adj[b.b].push((b.a, b.order));
        }
        Ok(Self {
            elements,
            edges,
            adj,
        })
    }

    /// Returns true if this fragment matches a subgraph of the already-placed graph `0..k`.
    fn matches_partial(&self, k: usize, colors: &[u8], adj: &[u8], stride: usize) -> bool {
        let m = self.elements.len();
        if m > k {
            return false;
        }
        let mapping = vec![usize::MAX; m];
        let used = vec![false; k];

        struct PartialMatchCtx<'a> {
            frag: &'a CompiledFragment,
            k: usize,
            colors: &'a [u8],
            adj: &'a [u8],
            stride: usize,
            mapping: Vec<usize>,
            used: Vec<bool>,
        }

        impl PartialMatchCtx<'_> {
            fn bt(&mut self, fi: usize) -> bool {
                if fi == self.frag.elements.len() {
                    return true;
                }
                let target_el = self.frag.elements[fi];
                for v in 0..self.k {
                    if self.used[v] {
                        continue;
                    }
                    if let Some(el) = target_el {
                        if self.colors[v] != el {
                            continue;
                        }
                    }
                    let mut ok = true;
                    for &(nb, req_ord) in &self.frag.adj[fi] {
                        let mv = self.mapping[nb];
                        if mv != usize::MAX && self.adj[v * self.stride + mv] != req_ord {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    self.mapping[fi] = v;
                    self.used[v] = true;
                    if self.bt(fi + 1) {
                        return true;
                    }
                    self.used[v] = false;
                    self.mapping[fi] = usize::MAX;
                }
                false
            }
        }

        let mut ctx = PartialMatchCtx {
            frag: self,
            k,
            colors,
            adj,
            stride,
            mapping,
            used,
        };
        ctx.bt(0)
    }

    /// Returns true if this fragment can still be embedded into a valid completion of `0..n`,
    /// given already-placed vertices `0..k` (whose internal edges are final) and remaining
    /// valence capacities `rem_val[0..n]`.
    fn can_complete(
        &self,
        k: usize,
        n: usize,
        colors: &[u8],
        adj: &[u8],
        stride: usize,
        rem_val: &[u8],
    ) -> bool {
        let m = self.elements.len();
        if m > n {
            return false;
        }
        // Quick required bond-order sum per fragment node.
        let mut req_bos = vec![0u8; m];
        for &(a, b, o) in &self.edges {
            req_bos[a] = req_bos[a].saturating_add(o);
            req_bos[b] = req_bos[b].saturating_add(o);
        }

        let mapping = vec![usize::MAX; m];
        let used = vec![false; n];

        struct CompleteMatchCtx<'a> {
            frag: &'a CompiledFragment,
            req_bos: Vec<u8>,
            k: usize,
            n: usize,
            colors: &'a [u8],
            adj: &'a [u8],
            stride: usize,
            rem_val: &'a [u8],
            mapping: Vec<usize>,
            used: Vec<bool>,
        }

        impl CompleteMatchCtx<'_> {
            fn bt(&mut self, fi: usize) -> bool {
                if fi == self.frag.elements.len() {
                    return true;
                }
                let target_el = self.frag.elements[fi];
                for v in 0..self.n {
                    if self.used[v] {
                        continue;
                    }
                    if let Some(el) = target_el {
                        if self.colors[v] != el {
                            continue;
                        }
                    }
                    let mut ok = true;
                    let mut extra_needed_on_v = 0u8;
                    for &(nb, req_ord) in &self.frag.adj[fi] {
                        let mv = self.mapping[nb];
                        if mv == usize::MAX {
                            continue;
                        }
                        if v < self.k && mv < self.k {
                            // Edge between two already-placed atoms is final.
                            if self.adj[v * self.stride + mv] != req_ord {
                                ok = false;
                                break;
                            }
                        } else {
                            // Future edge must fit in remaining valence capacities of both endpoints.
                            if self.rem_val[mv] < req_ord {
                                ok = false;
                                break;
                            }
                            extra_needed_on_v = extra_needed_on_v.saturating_add(req_ord);
                        }
                    }
                    if !ok || self.rem_val[v] < extra_needed_on_v {
                        continue;
                    }
                    // Check total future valence budget on v against all fragment incident edges
                    // not yet mapped into `0..k`.
                    let mut min_future_on_v = extra_needed_on_v;
                    for &(nb, req_ord) in &self.frag.adj[fi] {
                        if self.mapping[nb] == usize::MAX {
                            min_future_on_v = min_future_on_v.saturating_add(req_ord);
                        }
                    }
                    if v >= self.k && self.rem_val[v] < self.req_bos[fi] {
                        continue;
                    }
                    if v >= self.k && min_future_on_v > self.rem_val[v] {
                        continue;
                    }
                    self.mapping[fi] = v;
                    self.used[v] = true;
                    if self.bt(fi + 1) {
                        return true;
                    }
                    self.used[v] = false;
                    self.mapping[fi] = usize::MAX;
                }
                false
            }
        }

        let mut ctx = CompleteMatchCtx {
            frag: self,
            req_bos,
            k,
            n,
            colors,
            adj,
            stride,
            rem_val,
            mapping,
            used,
        };
        ctx.bt(0)
    }
}

/// Shortest-path matrix on already-placed vertices `0..k` (`u8::MAX` = unreachable).
fn all_pairs_dist(k: usize, adj: &[u8], stride: usize) -> Vec<u8> {
    let mut dist = vec![u8::MAX; k * k];
    let mut queue = VecDeque::with_capacity(k);
    for src in 0..k {
        dist[src * k + src] = 0;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            let du = dist[src * k + u];
            let row = u * stride;
            for v in 0..k {
                if adj[row + v] > 0 && dist[src * k + v] == u8::MAX {
                    dist[src * k + v] = du.saturating_add(1);
                    queue.push_back(v);
                }
            }
        }
    }
    dist
}

/// Shortest distance from each placed vertex `0..k` to any placed vertex with `rem_val > 0`.
fn dist_to_open(k: usize, dist: &[u8], rem_val: &[u8]) -> Vec<u8> {
    let mut out = vec![u8::MAX; k];
    for u in 0..k {
        if rem_val[u] > 0 {
            out[u] = 0;
            continue;
        }
        let mut best = u8::MAX;
        for v in 0..k {
            if rem_val[v] > 0 {
                let d = dist[u * k + v];
                if d < best {
                    best = d;
                }
            }
        }
        out[u] = best;
    }
    out
}

struct LinkEvalInput<'a> {
    k: usize,
    n: usize,
    adj: &'a [u8],
    rem_val: &'a [u8],
    slots: &'a [Slot],
    links: &'a [ResolvedLink],
    dist: &'a [u8],
    open_d: &'a [u8],
    collect_warnings: bool,
}

/// Returns `(hmbc_violations, cosy_violations, hsqc_failed, violated_warnings)` for the
/// current partial graph on `0..k` (with `r = n - k` unplaced vertices remaining).
fn evaluate_links(input: LinkEvalInput<'_>) -> (usize, usize, bool, Vec<String>) {
    let LinkEvalInput {
        k,
        n,
        adj,
        rem_val,
        slots,
        links,
        dist,
        open_d,
        collect_warnings,
    } = input;
    let r = n - k;
    let complete = r == 0;
    let max_future_bridge = (k..n).map(|i| slots[i].max_bos).max().unwrap_or(0);
    let mut hmbc_viol = 0usize;
    let mut cosy_viol = 0usize;
    let mut warnings = Vec::new();

    for link in links {
        match link.kind {
            CorrelationKind::Hsqc => {
                if link.bypass_strict {
                    continue;
                }
                if link.overlapping {
                    // Self-HSQC: at least one candidate can still carry >= 1 H.
                    // Note: heavy-atom bond-order sum can only increase as later atoms attach,
                    // so `rem_val[u] = max_bos - bos[u]` is NOT H count; check `val - min_bos`
                    // and `val - bos[u]`.
                    let feasible = link.from_slots.iter().any(|&u| {
                        slots[u].exchangeable || {
                            let cur_bos = slots[u].max_bos.saturating_sub(rem_val[u]);
                            let effective_min_bos = cur_bos.max(slots[u].min_bos);
                            effective_min_bos < slots[u].val
                        }
                    });
                    if !feasible {
                        return (hmbc_viol, cosy_viol, true, warnings);
                    }
                } else {
                    // Disjoint 1-bond HSQC attachment: some (u, v) in from × to must have d == 1.
                    let mut possible = false;
                    'outer_hsqc: for &u in &link.from_slots {
                        for &v in &link.to_slots {
                            if slots[u].exchangeable || slots[v].exchangeable {
                                possible = true;
                                break 'outer_hsqc;
                            }
                            if u == v {
                                continue;
                            }
                            if u < k && v < k {
                                if adj[u * n + v] > 0 {
                                    possible = true;
                                    break 'outer_hsqc;
                                }
                            } else if rem_val[u] > 0 && rem_val[v] > 0 {
                                possible = true;
                                break 'outer_hsqc;
                            }
                        }
                    }
                    if !possible {
                        return (hmbc_viol, cosy_viol, true, warnings);
                    }
                }
            }
            CorrelationKind::Cosy => {
                if link.bypass_strict {
                    continue;
                }
                let d_hi: u8 = if link.allow_long_range { 4 } else { 3 };
                let mut possible = false;
                'outer_cosy: for &u in &link.from_slots {
                    for &v in &link.to_slots {
                        if slots[u].exchangeable || slots[v].exchangeable {
                            possible = true;
                            break 'outer_cosy;
                        }
                        if u == v {
                            possible = true;
                            break 'outer_cosy;
                        }
                        if u < k && v < k {
                            let d_cur = dist[u * k + v];
                            if d_cur <= d_hi {
                                possible = true;
                                break 'outer_cosy;
                            }
                            if !complete && max_future_bridge >= 2 {
                                let ou = open_d[u];
                                let ov = open_d[v];
                                if ou != u8::MAX && ov != u8::MAX {
                                    let lb = ou.saturating_add(2).saturating_add(ov);
                                    if lb <= d_hi {
                                        possible = true;
                                        break 'outer_cosy;
                                    }
                                }
                            }
                        } else {
                            // At least one endpoint not yet placed.
                            possible = true;
                            break 'outer_cosy;
                        }
                    }
                }
                if !possible {
                    cosy_viol += 1;
                    if collect_warnings {
                        let lbl = link.label.as_deref().unwrap_or("COSY");
                        warnings.push(format!("COSY violation on {lbl} (exceeded 1–{d_hi} bonds)"));
                    }
                }
            }
            CorrelationKind::Hmbc => {
                let d_lo: u8 = 2;
                let d_hi: u8 = if link.allow_long_range { 4 } else { 3 };
                let mut possible = false;
                'outer_hmbc: for &u in &link.from_slots {
                    for &v in &link.to_slots {
                        if u == v {
                            // Distance 0 permanently violates HMBC [2, d_hi].
                            continue;
                        }
                        if u < k && v < k {
                            let d_cur = dist[u * k + v];
                            if d_cur < d_lo {
                                // Direct bond is permanent in vertex-by-vertex construction.
                                continue;
                            }
                            if d_cur <= d_hi {
                                possible = true;
                                break 'outer_hmbc;
                            }
                            if !complete && max_future_bridge >= 2 {
                                let ou = open_d[u];
                                let ov = open_d[v];
                                if ou != u8::MAX && ov != u8::MAX {
                                    let lb = ou.saturating_add(2).saturating_add(ov);
                                    if lb <= d_hi {
                                        possible = true;
                                        break 'outer_hmbc;
                                    }
                                }
                            }
                        } else {
                            // At least one endpoint not yet placed; check capacity for d >= 2.
                            if slots[u].max_bos >= 1 && slots[v].max_bos >= 1 {
                                possible = true;
                                break 'outer_hmbc;
                            }
                        }
                    }
                }
                if !possible {
                    hmbc_viol += 1;
                    if collect_warnings {
                        let lbl = link.label.as_deref().unwrap_or("HMBC");
                        warnings.push(format!(
                            "HMBC violation on {lbl} (outside {d_lo}–{d_hi} bonds)"
                        ));
                    }
                }
            }
        }
    }

    (hmbc_viol, cosy_viol, false, warnings)
}

struct ValidatedStage2 {
    slots: Vec<Slot>,
    slot_referenced: Vec<bool>,
    links: Vec<ResolvedLink>,
    required_frags: Vec<CompiledFragment>,
    forbidden_frags: Vec<CompiledFragment>,
}

fn validate_and_build_slots(
    formula: &Formula,
    constraints: &StructureGenConstraints,
) -> Result<ValidatedStage2, StructureGenError> {
    let mut id_to_raw: BTreeMap<usize, usize> = BTreeMap::new();
    let mut elem_used = [0usize; NUM_HEAVY_ELEMENTS];
    let mut raw_slots: Vec<Slot> = Vec::with_capacity(formula.heavy_atom_count());

    for ac in &constraints.atom_constraints {
        if id_to_raw.contains_key(&ac.id) {
            return Err(StructureGenError::InvalidConstraint(format!(
                "duplicate atom constraint id {}",
                ac.id
            )));
        }
        let Some((el_idx, val)) = element_info(&ac.element) else {
            return Err(StructureGenError::UnsupportedElement(ac.element.clone()));
        };
        elem_used[el_idx] += 1;
        if elem_used[el_idx] > formula.element_count(&ac.element) {
            return Err(StructureGenError::InvalidConstraint(format!(
                "more '{}' constraints ({}) than atoms in formula {} ({})",
                ac.element,
                elem_used[el_idx],
                formula.to_hill_string(),
                formula.element_count(&ac.element)
            )));
        }
        let mut min_h: u8 = 0;
        let mut max_h: u8 = val;
        if let Some(mult) = ac.carbon_multiplicity {
            if el_idx != 0 {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "carbon_multiplicity specified on non-carbon atom constraint {}",
                    ac.id
                )));
            }
            let h = mult.h_count();
            min_h = h;
            max_h = h;
        }
        if let Some((lo, hi)) = ac.h_count_range {
            if lo > hi || hi > val {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "invalid h_count_range ({lo}, {hi}) on atom constraint {} (valence {val})",
                    ac.id
                )));
            }
            min_h = min_h.max(lo);
            max_h = max_h.min(hi);
        }
        if let Some(h) = ac.exact_h_count {
            if h > val {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "exact_h_count {h} exceeds valence {val} on atom constraint {}",
                    ac.id
                )));
            }
            min_h = min_h.max(h);
            max_h = max_h.min(h);
        }
        if min_h > max_h {
            return Err(StructureGenError::InvalidConstraint(format!(
                "contradictory H-count bounds on atom constraint {}",
                ac.id
            )));
        }
        let idx = raw_slots.len();
        id_to_raw.insert(ac.id, idx);
        raw_slots.push(Slot {
            element: el_idx as u8,
            val,
            min_bos: val - max_h,
            max_bos: val - min_h,
            exchangeable: ac.exchangeable,
            constraint_id: Some(ac.id),
        });
    }

    // Fill remaining atoms from the formula as unconstrained slots.
    for (el_idx, &total_cnt) in formula.heavy_counts.iter().enumerate() {
        let val = element_valence(el_idx as u8);
        for _ in elem_used[el_idx]..total_cnt {
            raw_slots.push(Slot {
                element: el_idx as u8,
                val,
                min_bos: 0,
                max_bos: val,
                exchangeable: false,
                constraint_id: None,
            });
        }
    }

    // Track which raw slots are referenced by any correlation link.
    let mut ref_count = vec![0usize; raw_slots.len()];
    for link in &constraints.correlations {
        if link.from_nodes.is_empty() || link.to_nodes.is_empty() {
            return Err(StructureGenError::InvalidConstraint(
                "correlation link has empty candidate node set".to_string(),
            ));
        }
        for &id in link.from_nodes.iter().chain(link.to_nodes.iter()) {
            let Some(&ri) = id_to_raw.get(&id) else {
                return Err(StructureGenError::InvalidConstraint(format!(
                    "correlation link references unknown atom constraint id {id}"
                )));
            };
            ref_count[ri] += 1;
        }
    }

    // MRV ordering: place tightly constrained / highly referenced slots first so propagation
    // prunes infeasible branches as early as possible.
    let mut order: Vec<usize> = (0..raw_slots.len()).collect();
    order.sort_by_key(|&ri| {
        let s = &raw_slots[ri];
        let slack = s.max_bos - s.min_bos;
        let is_constrained = if s.constraint_id.is_some() { 0u8 } else { 1u8 };
        (
            is_constrained,
            slack,
            std::cmp::Reverse(ref_count[ri]),
            s.element,
            std::cmp::Reverse(s.max_bos),
            ri,
        )
    });

    let mut raw_to_slot = vec![0usize; raw_slots.len()];
    let mut slots = Vec::with_capacity(raw_slots.len());
    let mut slot_referenced = Vec::with_capacity(raw_slots.len());
    for (new_idx, &ri) in order.iter().enumerate() {
        raw_to_slot[ri] = new_idx;
        slots.push(raw_slots[ri].clone());
        slot_referenced.push(ref_count[ri] > 0);
    }

    let mut links = Vec::with_capacity(constraints.correlations.len());
    for link in &constraints.correlations {
        let mut from_slots: Vec<usize> = link
            .from_nodes
            .iter()
            .map(|id| raw_to_slot[id_to_raw[id]])
            .collect();
        let mut to_slots: Vec<usize> = link
            .to_nodes
            .iter()
            .map(|id| raw_to_slot[id_to_raw[id]])
            .collect();
        from_slots.sort_unstable();
        from_slots.dedup();
        to_slots.sort_unstable();
        to_slots.dedup();

        let from_all_exch = from_slots.iter().all(|&i| slots[i].exchangeable);
        let to_all_exch = to_slots.iter().all(|&i| slots[i].exchangeable);
        let overlapping = from_slots.iter().any(|u| to_slots.contains(u));
        let bypass_strict = matches!(link.kind, CorrelationKind::Hsqc | CorrelationKind::Cosy)
            && (from_all_exch || to_all_exch);

        links.push(ResolvedLink {
            kind: link.kind,
            from_slots,
            to_slots,
            allow_long_range: link.allow_long_range,
            bypass_strict,
            overlapping,
            label: link.label.clone(),
        });
    }

    let mut required_frags = Vec::with_capacity(constraints.required_fragments.len());
    for f in &constraints.required_fragments {
        required_frags.push(CompiledFragment::compile(f)?);
    }
    let mut forbidden_frags = Vec::with_capacity(constraints.forbidden_fragments.len());
    for f in &constraints.forbidden_fragments {
        forbidden_frags.push(CompiledFragment::compile(f)?);
    }

    Ok(ValidatedStage2 {
        slots,
        slot_referenced,
        links,
        required_frags,
        forbidden_frags,
    })
}

struct Stage2State {
    n: usize,
    total_bos: usize,
    slots: Vec<Slot>,
    slot_colors: Vec<u8>,
    slot_referenced: Vec<bool>,
    links: Vec<ResolvedLink>,
    required_frags: Vec<CompiledFragment>,
    forbidden_frags: Vec<CompiledFragment>,
    max_hmbc_violations: usize,
    max_cosy_violations: usize,
    seen_canonical: BTreeSet<Vec<u8>>,
    structures: Vec<GeneratedStructure>,
    nodes_explored: u64,
    nodes_pruned: u64,
    duplicates_rejected: u64,
    status: SearchStatus,
    timer: SearchTimer,
    max_candidates: usize,
    max_nodes: Option<u64>,
    cancel: Option<Arc<AtomicBool>>,
}

impl Stage2State {
    fn check_stop(&mut self) -> bool {
        if let Some(flag) = &self.cancel {
            if flag.load(Ordering::Relaxed) {
                self.status = SearchStatus::Cancelled;
                return true;
            }
        }
        if self.timer.is_expired() {
            self.status = SearchStatus::StoppedAtTimeLimit;
            return true;
        }
        if let Some(max_n) = self.max_nodes {
            if self.nodes_explored >= max_n {
                self.status = SearchStatus::StoppedAtNodeLimit;
                return true;
            }
        }
        if self.structures.len() >= self.max_candidates {
            self.status = SearchStatus::StoppedAtCandidateLimit;
            return true;
        }
        false
    }

    /// Exact necessary degree/bond-order-sum domain feasibility check for partial graph `0..k`.
    fn degree_domains_feasible(&self, k: usize, bos: &[u8]) -> bool {
        let n = self.n;
        let cur_bos_sum: usize = bos.iter().map(|&b| b as usize).sum();
        if !cur_bos_sum.is_multiple_of(2) {
            return false;
        }
        let used_bonds = cur_bos_sum / 2;
        if used_bonds > self.total_bos {
            return false;
        }
        let rem_bonds = self.total_bos - used_bonds;
        let r = n - k;
        if r == 0 {
            if rem_bonds != 0 {
                return false;
            }
            for (i, &bi) in bos.iter().enumerate().take(n) {
                if bi < self.slots[i].min_bos || bi > self.slots[i].max_bos {
                    return false;
                }
            }
            return true;
        }

        // Sum of remaining min/max bond-order capacities across all atoms.
        let mut sum_min_rem = 0usize;
        let mut sum_max_rem = 0usize;
        let mut open_placed_cap = 0usize;
        for (i, &bi) in bos.iter().enumerate().take(k) {
            let s = &self.slots[i];
            if bi > s.max_bos {
                return false;
            }
            let rem_max = (s.max_bos - bi) as usize;
            let rem_min = s.min_bos.saturating_sub(bi) as usize;
            // Maximum additional bond order placed atom `i` can receive from unplaced vertices.
            let mut gain_cap = 0usize;
            for j in k..n {
                gain_cap += self.slots[j].max_bos.min(3) as usize;
            }
            if rem_min > gain_cap.min(rem_max) {
                return false;
            }
            sum_min_rem += rem_min;
            sum_max_rem += rem_max;
            open_placed_cap += rem_max;
        }

        // Unplaced atoms must be reachable from `0..k`.
        if open_placed_cap == 0 {
            return false;
        }

        let mut unplaced_max_sum = 0usize;
        for i in k..n {
            let s = &self.slots[i];
            if s.min_bos == 0 {
                return false; // Cannot be connected to a >=2-atom graph with 0 bonds.
            }
            sum_min_rem += s.min_bos as usize;
            sum_max_rem += s.max_bos as usize;
            unplaced_max_sum += s.max_bos as usize;
        }

        let rem_bos_endpoints = 2 * rem_bonds;
        if rem_bos_endpoints < sum_min_rem || rem_bos_endpoints > sum_max_rem {
            return false;
        }
        // Remaining `r` atoms need at least `r` bonds to connect into the graph.
        if rem_bonds < r {
            return false;
        }
        // Upper bound from cross + internal capacities.
        let max_e_val = (unplaced_max_sum + open_placed_cap.min(unplaced_max_sum)) / 2;
        rem_bonds <= max_e_val
    }

    /// Exact sound connectivity check over partial graph `0..k`:
    /// - Every placed connected component must retain >= 1 free valence to attach later.
    /// - Merging `num_comps` placed components with `r` unplaced vertices requires at least
    ///   `num_comps + r - 1` remaining bonds.
    fn partial_connectivity_feasible(&self, k: usize, adj: &[u8], bos: &[u8]) -> bool {
        let n = self.n;
        let r = n - k;
        let mut seen = vec![false; k];
        let mut queue = VecDeque::with_capacity(k);
        let mut num_comps = 0usize;
        for start in 0..k {
            if seen[start] {
                continue;
            }
            num_comps += 1;
            seen[start] = true;
            queue.push_back(start);
            let mut comp_open = 0usize;
            while let Some(u) = queue.pop_front() {
                comp_open += self.slots[u].max_bos.saturating_sub(bos[u]) as usize;
                let row = u * n;
                for v in 0..k {
                    if adj[row + v] > 0 && !seen[v] {
                        seen[v] = true;
                        queue.push_back(v);
                    }
                }
            }
            if r > 0 && comp_open == 0 {
                return false;
            }
        }
        if r == 0 {
            return num_comps == 1;
        }
        let cur_bos_sum: usize = bos.iter().map(|&b| b as usize).sum();
        let rem_bonds = self.total_bos - cur_bos_sum / 2;
        rem_bonds >= num_comps + r - 1
    }

    fn expand(&mut self, k: usize, adj: &mut [u8], bos: &mut [u8]) {
        if self.check_stop() {
            return;
        }
        self.nodes_explored += 1;
        let n = self.n;

        if !self.degree_domains_feasible(k, bos) || !self.partial_connectivity_feasible(k, adj, bos)
        {
            self.nodes_pruned += 1;
            return;
        }

        // Build remaining valence vector for fragment/correlation checks.
        let mut rem_val = vec![0u8; n];
        for i in 0..n {
            rem_val[i] = self.slots[i].max_bos.saturating_sub(bos[i]);
        }

        // Forbidden fragment check on already-placed `0..k` (monotonic: once present, always present).
        for frag in &self.forbidden_frags {
            if frag.matches_partial(k, &self.slot_colors, adj, n) {
                self.nodes_pruned += 1;
                return;
            }
        }

        // Required fragment check: prune if fragment can no longer embed into any completion.
        for frag in &self.required_frags {
            if !frag.can_complete(k, n, &self.slot_colors, adj, n, &rem_val) {
                self.nodes_pruned += 1;
                return;
            }
        }

        // Incremental correlation propagation on already-placed `0..k`.
        let dist = all_pairs_dist(k, adj, n);
        let open_d = dist_to_open(k, &dist, &rem_val);
        let complete = k == n;
        let (hmbc_v, cosy_v, hsqc_fail, warnings) = evaluate_links(LinkEvalInput {
            k,
            n,
            adj,
            rem_val: &rem_val,
            slots: &self.slots,
            links: &self.links,
            dist: &dist,
            open_d: &open_d,
            collect_warnings: complete,
        });
        if hsqc_fail || hmbc_v > self.max_hmbc_violations || cosy_v > self.max_cosy_violations {
            self.nodes_pruned += 1;
            return;
        }

        if complete {
            if !is_connected(n, adj) {
                self.nodes_pruned += 1;
                return;
            }
            let canon = canonical_label(n, &self.slot_colors, adj);
            if !self.seen_canonical.insert(canon.code.clone()) {
                self.duplicates_rejected += 1;
                return;
            }
            let gs = build_generated_structure(
                &self.slot_colors,
                adj,
                &canon.code,
                hmbc_v,
                cosy_v,
                warnings,
            );
            self.structures.push(gs);
            if self.structures.len() >= self.max_candidates {
                self.status = SearchStatus::StoppedAtCandidateLimit;
            }
            return;
        }

        // Twin symmetry breaking: if slot `k` and slot `k - 1` have identical element/bounds/
        // exchangeable flag and neither is referenced by any correlation link, enforce
        // adj[k][0..k-1] <= adj[k-1][0..k-1].
        let twin_prev = if k >= 2
            && !self.slot_referenced[k]
            && !self.slot_referenced[k - 1]
            && self.slots[k].element == self.slots[k - 1].element
            && self.slots[k].min_bos == self.slots[k - 1].min_bos
            && self.slots[k].max_bos == self.slots[k - 1].max_bos
            && self.slots[k].exchangeable == self.slots[k - 1].exchangeable
        {
            Some(k - 1)
        } else {
            None
        };

        // Enumerate bond-order vectors connecting slot `k` to placed slots `0..k`.
        let rem_cap_prefix: Vec<u8> = (0..k).map(|i| rem_val[i]).collect();
        let cur_bos_sum: usize = bos.iter().map(|&b| b as usize).sum();
        let rem_bonds = self.total_bos - cur_bos_sum / 2;
        let r = n - k;

        let max_sum = (self.slots[k].max_bos as usize)
            .min(rem_bonds)
            .min(rem_cap_prefix.iter().map(|&v| v as usize).sum());
        let min_sum = if r == 1 {
            // Final vertex `n - 1` must consume every remaining bond.
            self.slots[k].min_bos.max(rem_bonds as u8) as usize
        } else {
            // In fixed MRV slot order, slot `k` need not connect directly to `0..k`
            // yet — a later slot `w > k` may bridge them.
            0
        };
        if max_sum < min_sum {
            self.nodes_pruned += 1;
            return;
        }
        // Check that slot `k` can still reach `min_bos` with `k+1..n`.
        let future_for_k: usize = (k + 1..n)
            .map(|j| self.slots[j].max_bos.min(3) as usize)
            .sum();

        let mut candidates: Vec<Vec<u8>> = Vec::new();
        let k_min_bos = self.slots[k].min_bos as usize;
        enum_bond_vectors(&rem_cap_prefix, min_sum, max_sum, &mut |w| {
            let w_sum: usize = w.iter().map(|&x| x as usize).sum();
            if w_sum + future_for_k < k_min_bos {
                return;
            }
            if let Some(prev) = twin_prev {
                let mut leq = true;
                for i in 0..prev {
                    let wp = adj[prev * n + i];
                    if w[i] < wp {
                        break;
                    } else if w[i] > wp {
                        leq = false;
                        break;
                    }
                }
                if !leq {
                    return;
                }
            }
            candidates.push(w.to_vec());
        });

        for w in candidates {
            let mut w_sum = 0u8;
            for (i, &order) in w.iter().enumerate() {
                if order > 0 {
                    adj[i * n + k] = order;
                    adj[k * n + i] = order;
                    bos[i] += order;
                    w_sum += order;
                }
            }
            bos[k] = w_sum;

            self.expand(k + 1, adj, bos);

            bos[k] = 0;
            for (i, &order) in w.iter().enumerate() {
                if order > 0 {
                    adj[i * n + k] = 0;
                    adj[k * n + i] = 0;
                    bos[i] -= order;
                }
            }
            if self.status != SearchStatus::Exhaustive {
                return;
            }
        }
    }
}

/// Generates constitutional isomers for `formula` under optional Stage 2 NMR constraints.
///
/// - When `constraints` is empty, runs the **Stage 1** exhaustive orderly canonical
///   multigraph generator (McKay 1981 / 1998).
/// - When `constraints` is non-empty, runs **Stage 2** during-generation constraint
///   propagation (DEPT/edited-HSQC domains, HSQC/COSY/HMBC distance bounds, ambiguous
///   candidate sets, exchangeable-proton bypass, and required/forbidden fragments).
///
/// Always reports honest termination via [`SearchStatus`] and never claims exhaustiveness
/// when truncated by candidate, node, time limits, or cancellation.
pub fn generate_structures(
    formula: &Formula,
    constraints: &StructureGenConstraints,
    cfg: &StructureGenConfig,
) -> Result<StructureGenResult, StructureGenError> {
    let total_bos = formula.validate_feasibility()?;
    let n = formula.heavy_atom_count();

    if let Some(cap) = cfg.max_exhaustive_heavy_atoms {
        if n > cap {
            return Err(StructureGenError::AboveExhaustiveCap {
                heavy_atoms: n,
                cap,
                message: "auto-switch to Stage 3 guided search is required above this cap"
                    .to_string(),
            });
        }
    }

    let timer = SearchTimer::start(cfg.max_time_ms);

    if cfg.max_candidates == 0 {
        return Ok(StructureGenResult {
            formula: formula.to_hill_string(),
            status: SearchStatus::StoppedAtCandidateLimit,
            structures: Vec::new(),
            nodes_explored: 0,
            nodes_pruned: 0,
            duplicates_rejected: 0,
            elapsed_ms: timer.elapsed_ms(),
            warnings: vec!["max_candidates is 0; no structures collected".to_string()],
        });
    }

    if let Some(flag) = &cfg.cancel {
        if flag.load(Ordering::Relaxed) {
            return Ok(StructureGenResult {
                formula: formula.to_hill_string(),
                status: SearchStatus::Cancelled,
                structures: Vec::new(),
                nodes_explored: 0,
                nodes_pruned: 0,
                duplicates_rejected: 0,
                elapsed_ms: timer.elapsed_ms(),
                warnings: vec!["search cancelled before start".to_string()],
            });
        }
    }

    if constraints.is_empty() {
        let mut state = Stage1State {
            n,
            h_target: formula.h_count(),
            structures: Vec::new(),
            nodes_explored: 0,
            nodes_pruned: 0,
            duplicates_rejected: 0,
            status: SearchStatus::Exhaustive,
            timer,
            max_candidates: cfg.max_candidates,
            max_nodes: cfg.max_nodes,
            cancel: cfg.cancel.clone(),
        };

        // Start from one single-vertex root per distinct element present in `formula`.
        for ei in 0..NUM_HEAVY_ELEMENTS {
            if formula.heavy_counts[ei] == 0 {
                continue;
            }
            let el = ei as u8;
            let mut rem_el = formula.heavy_counts;
            rem_el[ei] -= 1;
            let colors = vec![el];
            let adj = vec![0u8];
            let rem_val = vec![element_valence(el)];
            state.expand(&colors, &adj, &rem_val, &rem_el);
            if state.status != SearchStatus::Exhaustive {
                break;
            }
        }

        // Deterministic canonical ordering.
        state
            .structures
            .sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));

        let elapsed_ms = state.timer.elapsed_ms();
        return Ok(StructureGenResult {
            formula: formula.to_hill_string(),
            status: state.status,
            structures: state.structures,
            nodes_explored: state.nodes_explored,
            nodes_pruned: state.nodes_pruned,
            duplicates_rejected: state.duplicates_rejected,
            elapsed_ms,
            warnings: Vec::new(),
        });
    }

    // Stage 2: during-generation constraint propagation.
    let ValidatedStage2 {
        slots,
        slot_referenced,
        links,
        required_frags,
        forbidden_frags,
    } = validate_and_build_slots(formula, constraints)?;

    let mut warnings = Vec::new();
    let total_v = formula.total_heavy_valence();
    let sum_min_h: usize = slots.iter().map(|s| (s.val - s.max_bos) as usize).sum();
    let sum_max_h: usize = slots.iter().map(|s| (s.val - s.min_bos) as usize).sum();
    if formula.h_count() < sum_min_h || formula.h_count() > sum_max_h {
        warnings.push(format!(
            "H-count constraints [{sum_min_h}, {sum_max_h}] cannot satisfy formula H count {}",
            formula.h_count()
        ));
        return Ok(StructureGenResult {
            formula: formula.to_hill_string(),
            status: SearchStatus::Exhaustive,
            structures: Vec::new(),
            nodes_explored: 0,
            nodes_pruned: 1,
            duplicates_rejected: 0,
            elapsed_ms: timer.elapsed_ms(),
            warnings,
        });
    }

    // Ensure formula atoms sanity check.
    debug_assert_eq!(slots.len(), n);
    let _ = (formula.heavy_atom_list(), total_v);

    let slot_colors: Vec<u8> = slots.iter().map(|s| s.element).collect();
    let mut state = Stage2State {
        n,
        total_bos,
        slots,
        slot_colors,
        slot_referenced,
        links,
        required_frags,
        forbidden_frags,
        max_hmbc_violations: cfg.max_hmbc_violations,
        max_cosy_violations: cfg.max_cosy_violations,
        seen_canonical: BTreeSet::new(),
        structures: Vec::new(),
        nodes_explored: 0,
        nodes_pruned: 0,
        duplicates_rejected: 0,
        status: SearchStatus::Exhaustive,
        timer,
        max_candidates: cfg.max_candidates,
        max_nodes: cfg.max_nodes,
        cancel: cfg.cancel.clone(),
    };

    let mut adj = vec![0u8; n * n];
    let mut bos = vec![0u8; n];
    state.expand(1, &mut adj, &mut bos);

    state
        .structures
        .sort_by(|a, b| a.canonical_key.cmp(&b.canonical_key));

    let elapsed_ms = state.timer.elapsed_ms();
    Ok(StructureGenResult {
        formula: formula.to_hill_string(),
        status: state.status,
        structures: state.structures,
        nodes_explored: state.nodes_explored,
        nodes_pruned: state.nodes_pruned,
        duplicates_rejected: state.duplicates_rejected,
        elapsed_ms,
        warnings,
    })
}

/// Helper: checks whether any emitted structure in `res` is graph-isomorphic to `target_smiles`.
#[cfg(test)]
pub fn contains_smiles_isomer(res: &StructureGenResult, target_smiles: &str) -> bool {
    let Ok(mol) = AnalytMol::from_smiles(target_smiles) else {
        return false;
    };
    let n = mol.atoms.len();
    let mut colors = Vec::with_capacity(n);
    for a in &mol.atoms {
        let Some((idx, _)) = element_info(&a.element) else {
            return false;
        };
        colors.push(idx as u8);
    }
    let mut adj = vec![0u8; n * n];
    for b in &mol.bonds {
        adj[b.a * n + b.b] = b.order;
        adj[b.b * n + b.a] = b.order;
    }
    let target_key = format_canonical_key(&canonical_label(n, &colors, &adj).code);
    res.structures.iter().any(|s| s.canonical_key == target_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage1_cfg(max_heavy: usize) -> StructureGenConfig {
        StructureGenConfig {
            max_exhaustive_heavy_atoms: Some(max_heavy),
            ..Default::default()
        }
    }

    fn verify_all_valid(formula: &Formula, res: &StructureGenResult) {
        let mut keys = BTreeSet::new();
        for s in &res.structures {
            assert!(
                keys.insert(s.canonical_key.clone()),
                "duplicate canonical key {} in {}",
                s.canonical_key,
                formula.to_hill_string()
            );
            let n = s.mol.atoms.len();
            assert_eq!(n, formula.heavy_atom_count());
            let mut h_sum = 0usize;
            for i in 0..n {
                let (el_idx, val) = element_info(&s.mol.atoms[i].element).unwrap();
                let _ = el_idx;
                let bos = s.mol.bond_order_sum(i);
                assert!(
                    bos <= val,
                    "valence overflow on {} in {}",
                    s.smiles,
                    formula.to_hill_string()
                );
                h_sum += (val - bos) as usize;
            }
            assert_eq!(
                h_sum,
                formula.h_count(),
                "H count mismatch on {} for {}",
                s.smiles,
                formula.to_hill_string()
            );
            // Connectivity.
            let mut adj = vec![0u8; n * n];
            for b in &s.mol.bonds {
                assert_ne!(b.a, b.b);
                assert!((1..=3).contains(&b.order));
                adj[b.a * n + b.b] = b.order;
                adj[b.b * n + b.a] = b.order;
            }
            assert!(
                is_connected(n, &adj),
                "disconnected graph {} for {}",
                s.smiles,
                formula.to_hill_string()
            );
        }
    }

    #[test]
    fn stage1_exact_alkane_counts() {
        let cases = [
            ("CH4", 1usize),
            ("C2H6", 1),
            ("C3H8", 1),
            ("C4H10", 2),
            ("C5H12", 3),
            ("C6H14", 5),
            ("C7H16", 9),
            ("C8H18", 18),
            ("C9H20", 35),
        ];
        for (f_str, expected) in cases {
            let f = parse_molecular_formula(f_str).unwrap();
            let res = generate_structures(&f, &StructureGenConstraints::default(), &stage1_cfg(10))
                .unwrap();
            assert_eq!(res.status, SearchStatus::Exhaustive, "{f_str}");
            verify_all_valid(&f, &res);
            assert_eq!(
                res.structures.len(),
                expected,
                "{f_str}: expected {expected}, got {} ({:?})",
                res.structures.len(),
                res.structures
                    .iter()
                    .map(|s| s.smiles.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn stage1_exact_heteroatom_and_unsaturated_counts() {
        let cases = [
            ("C2H6O", 2usize),
            ("C3H8O", 3),
            ("C4H10O", 7),
            ("C3H6O", 9),
            ("C4H8O", 26),
            ("C3H6O2", 34),
            ("C2H7N", 2),
            ("C3H9N", 4),
            ("C4H11N", 8),
            ("C4H6", 9),
            ("C5H8", 26),
            ("C3H5Cl", 4),
            ("C2H4Cl2", 2),
            ("C3H6Cl2", 4),
            ("C2H4O", 3),
            ("C2H6S", 2),
        ];
        for (f_str, expected) in cases {
            let f = parse_molecular_formula(f_str).unwrap();
            let res = generate_structures(&f, &StructureGenConstraints::default(), &stage1_cfg(8))
                .unwrap();
            assert_eq!(res.status, SearchStatus::Exhaustive, "{f_str}");
            verify_all_valid(&f, &res);
            assert_eq!(
                res.structures.len(),
                expected,
                "{f_str}: expected {expected}, got {} ({:?})",
                res.structures.len(),
                res.structures
                    .iter()
                    .map(|s| s.smiles.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn stage1_formula_parser_and_cap() {
        let f = parse_molecular_formula("C6H12O2").unwrap();
        assert_eq!(f.element_count("C"), 6);
        assert_eq!(f.h_count(), 12);
        assert_eq!(f.element_count("O"), 2);
        assert_eq!(f.heavy_atom_count(), 8);
        assert_eq!(f.to_hill_string(), "C6H12O2");
        assert!((f.rdbe() - 1.0).abs() < 1e-12);

        // Supported exotic elements.
        let fs = parse_molecular_formula("C2H5BClBrIFNOSSiP").unwrap();
        assert_eq!(fs.element_count("Si"), 1);
        assert_eq!(fs.element_count("B"), 1);
        assert_eq!(fs.element_count("P"), 1);

        // Unsupported element rejected.
        assert!(matches!(
            parse_molecular_formula("FeCl3"),
            Err(StructureGenError::UnsupportedElement(_))
        ));

        // Exhaustive cap enforced at default 8 heavy atoms.
        let c9 = parse_molecular_formula("C9H20").unwrap();
        assert!(matches!(
            generate_structures(
                &c9,
                &StructureGenConstraints::default(),
                &StructureGenConfig::default()
            ),
            Err(StructureGenError::AboveExhaustiveCap {
                heavy_atoms: 9,
                cap: 8,
                ..
            })
        ));
    }

    /// Helper: builds exact noise-free Stage 2 constraints directly from a SMILES molecule.
    fn constraints_from_smiles(smiles: &str) -> (Formula, StructureGenConstraints, Vec<u8>) {
        let mol = AnalytMol::from_smiles(smiles).unwrap();
        let n = mol.atoms.len();
        let mut heavy_counts = [0usize; NUM_HEAVY_ELEMENTS];
        let mut h_total = 0usize;
        let mut adj = vec![0u8; n * n];
        for b in &mol.bonds {
            adj[b.a * n + b.b] = b.order;
            adj[b.b * n + b.a] = b.order;
        }
        let mut atom_constraints = Vec::with_capacity(n);
        for (i, a) in mol.atoms.iter().enumerate() {
            let (el_idx, val) = element_info(&a.element).unwrap();
            heavy_counts[el_idx] += 1;
            let h = val - mol.bond_order_sum(i);
            h_total += h as usize;
            let is_exch = matches!(a.element.as_str(), "O" | "N" | "S") && h >= 1;
            let mut ac = if a.element == "C" {
                let mult = match h {
                    0 => CarbonMultiplicityConstraint::C,
                    1 => CarbonMultiplicityConstraint::CH,
                    2 => CarbonMultiplicityConstraint::CH2,
                    _ => CarbonMultiplicityConstraint::CH3,
                };
                AtomConstraint::carbon(i, mult)
            } else {
                AtomConstraint::hetero(i, &a.element).with_exact_h(h)
            };
            ac.exchangeable = is_exch;
            atom_constraints.push(ac);
        }

        let dist = all_pairs_dist(n, &adj, n);
        let mut correlations = Vec::new();
        for i in 0..n {
            let (el_idx, val) = element_info(&mol.atoms[i].element).unwrap();
            let hi = val - mol.bond_order_sum(i);
            // Self-HSQC for protonated non-exchangeable carbons.
            if el_idx == 0 && hi >= 1 {
                correlations.push(CorrelationLink::new(
                    CorrelationKind::Hsqc,
                    vec![i],
                    vec![i],
                ));
            }
            for j in (i + 1)..n {
                let (ej, vj) = element_info(&mol.atoms[j].element).unwrap();
                let hj = vj - mol.bond_order_sum(j);
                let d = dist[i * n + j];
                let exch_i = matches!(mol.atoms[i].element.as_str(), "O" | "N" | "S") && hi >= 1;
                let exch_j = matches!(mol.atoms[j].element.as_str(), "O" | "N" | "S") && hj >= 1;
                // COSY between protonated heavy atoms at d == 1 (3J H-C-C-H).
                if hi >= 1 && hj >= 1 && d == 1 && !exch_i && !exch_j {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Cosy,
                        vec![i],
                        vec![j],
                    ));
                }
                // HMBC: proton on i -> carbon j at 2..=3 bonds.
                if hi >= 1 && ej == 0 && (2..=3).contains(&d) && !exch_i {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Hmbc,
                        vec![i],
                        vec![j],
                    ));
                }
                // Symmetric: proton on j -> carbon i at 2..=3 bonds.
                if hj >= 1 && el_idx == 0 && (2..=3).contains(&d) && !exch_j {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Hmbc,
                        vec![j],
                        vec![i],
                    ));
                }
            }
        }
        (
            Formula {
                heavy_counts,
                h_count: h_total,
            },
            StructureGenConstraints {
                atom_constraints,
                correlations,
                required_fragments: Vec::new(),
                forbidden_fragments: Vec::new(),
            },
            adj,
        )
    }

    #[test]
    fn stage2_soundness_across_18_diverse_molecules() {
        let smiles_list = [
            "CCCC",      // linear alkane (butane)
            "CC(C)C",    // branched alkane (isobutane)
            "C1CCC1",    // cyclic alkane (cyclobutane)
            "C1CCCCC1",  // cyclic alkane (cyclohexane)
            "c1ccccc1",  // aromatic (benzene)
            "Cc1ccccc1", // alkyl aromatic (toluene)
            "CC(=O)CC",  // ketone (2-butanone)
            "CCC=O",     // aldehyde (propanal)
            "CC(=O)OC",  // ester (methyl acetate)
            "CC(=O)N",   // amide (acetamide)
            "CCC(=O)O",  // carboxylic acid (propionic acid)
            "CCNCC",     // secondary amine (diethylamine)
            "CN(C)C",    // tertiary amine (trimethylamine)
            "CCCO",      // alcohol (1-propanol)
            "CC(C)O",    // secondary alcohol (2-propanol)
            "CCOCC",     // ether (diethyl ether)
            "CC(Cl)CC",  // halogen (2-chlorobutane)
            "ClCC=C",    // allyl chloride
        ];
        let cfg = StructureGenConfig {
            max_hmbc_violations: 0,
            max_cosy_violations: 0,
            max_exhaustive_heavy_atoms: Some(8),
            ..Default::default()
        };
        for smi in smiles_list {
            let (formula, constraints, _adj) = constraints_from_smiles(smi);
            let res = generate_structures(&formula, &constraints, &cfg).unwrap();
            assert_eq!(res.status, SearchStatus::Exhaustive, "{smi}");
            assert!(
                contains_smiles_isomer(&res, smi),
                "true structure {smi} was wrongly eliminated! got {:?}",
                res.structures
                    .iter()
                    .map(|s| s.smiles.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn stage2_noise_and_4j_hmbc_robustness() {
        let smi = "CC(=O)CC"; // 2-butanone: C0(CH3)-C1(=O2)-C3(CH2)-C4(CH3)
        let (formula, mut constraints, _adj) = constraints_from_smiles(smi);
        // Drop half of the correlations (missing cross-peaks must NEVER prune).
        constraints
            .correlations
            .retain(|c| c.kind != CorrelationKind::Cosy);
        // Inject a 4J/direct-bond conflicting HMBC link (between bonded atoms C0 and C1, d=1!).
        constraints.correlations.push(
            CorrelationLink::new(CorrelationKind::Hmbc, vec![0], vec![1])
                .with_label("noisy_1J_breakthrough"),
        );

        // At max_hmbc_violations = 0, the conflicting link prunes the true structure.
        let strict_cfg = StructureGenConfig {
            max_hmbc_violations: 0,
            max_cosy_violations: 0,
            ..Default::default()
        };
        let strict_res = generate_structures(&formula, &constraints, &strict_cfg).unwrap();
        assert!(!contains_smiles_isomer(&strict_res, smi));

        // At default max_hmbc_violations = 1, the true structure survives with a warning!
        let default_cfg = StructureGenConfig::default();
        assert_eq!(default_cfg.max_hmbc_violations, 1);
        assert_eq!(default_cfg.max_cosy_violations, 0);
        let rob_res = generate_structures(&formula, &constraints, &default_cfg).unwrap();
        assert!(contains_smiles_isomer(&rob_res, smi));
        let hit = rob_res
            .structures
            .iter()
            .find(|s| s.hmbc_violations == 1)
            .expect("expected warning on noisy link");
        assert!(!hit.warnings.is_empty());
    }

    #[test]
    fn stage2_ambiguous_sets_exchangeable_and_fragments() {
        // Test ambiguous candidate sets on 1-propanol (CCCO) + exchangeable OH bypass.
        let smi = "CCCO";
        let (formula, mut constraints, _adj) = constraints_from_smiles(smi);
        // Replace one link with an ambiguous candidate set {0, 1} -> {2}.
        constraints.correlations.push(CorrelationLink::new(
            CorrelationKind::Hmbc,
            vec![0, 1],
            vec![2],
        ));
        // Add an impossible COSY involving exchangeable OH (atom 3); must be bypassed.
        constraints.correlations.push(CorrelationLink::new(
            CorrelationKind::Cosy,
            vec![3],
            vec![0],
        ));
        // Add required C-O bond fragment and forbidden O-O peroxide fragment.
        constraints.required_fragments.push(FragmentPattern {
            name: "CO".to_string(),
            elements: vec!["C".to_string(), "O".to_string()],
            bonds: vec![FragmentBond {
                a: 0,
                b: 1,
                order: 1,
            }],
        });
        constraints.forbidden_fragments.push(FragmentPattern {
            name: "peroxide".to_string(),
            elements: vec!["O".to_string(), "O".to_string()],
            bonds: vec![FragmentBond {
                a: 0,
                b: 1,
                order: 1,
            }],
        });
        let res =
            generate_structures(&formula, &constraints, &StructureGenConfig::default()).unwrap();
        assert!(contains_smiles_isomer(&res, smi));
        assert_eq!(res.status, SearchStatus::Exhaustive);

        // Forbidden C-O bond must eliminate 1-propanol.
        constraints.forbidden_fragments.push(FragmentPattern {
            name: "no_CO".to_string(),
            elements: vec!["C".to_string(), "O".to_string()],
            bonds: vec![FragmentBond {
                a: 0,
                b: 1,
                order: 1,
            }],
        });
        let res_forbid =
            generate_structures(&formula, &constraints, &StructureGenConfig::default()).unwrap();
        assert!(res_forbid.structures.is_empty());
    }

    #[test]
    fn stage2_prunes_strictly_fewer_nodes_than_stage1() {
        let smi = "CC(=O)CC"; // C4H8O: 26 unconstrained isomers
        let (formula, constraints, _adj) = constraints_from_smiles(smi);
        let s1 = generate_structures(
            &formula,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        let s2 = generate_structures(
            &formula,
            &constraints,
            &StructureGenConfig {
                max_hmbc_violations: 0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s1.structures.len(), 26);
        assert!(contains_smiles_isomer(&s2, smi));
        let ratio = s1.nodes_explored as f64 / s2.nodes_explored.max(1) as f64;
        println!(
            "PRUNING_C4H8O s1_nodes={} s1_isomers={} s2_nodes={} s2_isomers={} s2_pruned={} ratio={:.2}x",
            s1.nodes_explored,
            s1.structures.len(),
            s2.nodes_explored,
            s2.structures.len(),
            s2.nodes_pruned,
            ratio
        );
        assert!(
            s2.nodes_explored < s1.nodes_explored,
            "Stage 2 ({}) should explore strictly fewer nodes than Stage 1 ({})",
            s2.nodes_explored,
            s1.nodes_explored
        );
    }

    #[test]
    fn honest_truncation_and_determinism() {
        let f = parse_molecular_formula("C4H8O").unwrap();
        let c_lim = StructureGenConfig {
            max_candidates: 5,
            ..Default::default()
        };
        let r_cand = generate_structures(&f, &StructureGenConstraints::default(), &c_lim).unwrap();
        assert_eq!(r_cand.status, SearchStatus::StoppedAtCandidateLimit);
        assert_eq!(r_cand.structures.len(), 5);

        let n_lim = StructureGenConfig {
            max_nodes: Some(5),
            ..Default::default()
        };
        let r_node = generate_structures(&f, &StructureGenConstraints::default(), &n_lim).unwrap();
        assert_eq!(r_node.status, SearchStatus::StoppedAtNodeLimit);

        let flag = Arc::new(AtomicBool::new(true));
        let cancel_cfg = StructureGenConfig {
            cancel: Some(flag),
            ..Default::default()
        };
        let r_cancel =
            generate_structures(&f, &StructureGenConstraints::default(), &cancel_cfg).unwrap();
        assert_eq!(r_cancel.status, SearchStatus::Cancelled);

        // Determinism check: identical input + seed yields identical ordering.
        let r1 = generate_structures(
            &f,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        let r2 = generate_structures(
            &f,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        let k1: Vec<&str> = r1
            .structures
            .iter()
            .map(|s| s.canonical_key.as_str())
            .collect();
        let k2: Vec<&str> = r2
            .structures
            .iter()
            .map(|s| s.canonical_key.as_str())
            .collect();
        assert_eq!(k1, k2);
    }
}
