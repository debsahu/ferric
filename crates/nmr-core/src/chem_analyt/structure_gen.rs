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
//! # Valence & Counting Convention
//! - Stage 1 neutral standard valences:
//!   `C=4, N=3, O=2, S=2, P=3, F=1, Cl=1, Br=1, I=1, Si=4, B=3, H=1`.
//!   Hypervalent states (`S(IV)`, `S(VI)`, `P(V)`) and zwitterions / formal charges are
//!   intentionally excluded from standard-valence neutral enumeration.
//! - **Molecule counting (not Kekulé graphs):** emitted counts deduplicate Kekulé
//!   resonance structures of the same Hückel-aromatic ring via exact McKay canonical
//!   labeling on aromatic-normalized bond orders (e.g., both Kekulé forms of `o-xylene`,
//!   `o-cresol`, and `1,2,3`-trisubstituted benzenes merge into a single molecule;
//!   `C8H10` yields `4,678` unique molecules rather than `4,679` raw Kekulé graphs).
//! - **Default limits & WASM behavior:** `max_candidates` defaults to `5_000` (reached
//!   honestly with [`SearchStatus::StoppedAtCandidateLimit`] on larger unsaturated
//!   formulas such as `C8H8` [`7,431` molecules] and `C7H6O2`). `max_time_ms` relies
//!   on `std::time::Instant` and is a no-op on `wasm32-unknown-unknown`; callers in
//!   WASM/GUI contexts should set `max_nodes` or `max_candidates` to bound execution.
//! - **Stage 2 duplicate tie-break:** when multiple atom assignments map to the same
//!   canonical molecule, Stage 2 keeps the single best assignment minimizing
//!   `(hmbc_violations + cosy_violations, hmbc_violations, cosy_violations, sorted_warnings)`.
//!   This guarantees constraint-order-invariant minimum violation counts for
//!   [`SearchStatus::Exhaustive`] runs; when search stops at a limit
//!   (`status != SearchStatus::Exhaustive`), [`StructureGenResult::violations_are_upper_bounds`]
//!   is set to `true` and a warning is emitted because a better-fitting assignment may
//!   not have been explored.
//! - **Opt-in strained-cage filter:** `StructureGenConfig::exclude_strained_cages`
//!   (default `false`) incrementally prunes unsaturated 3-membered rings and
//!   edge-sharing fused 3-membered rings (e.g., bicyclo[1.1.0]butane, tetrahedrane,
//!   benzvalene) and records an explicit warning in `result.warnings`.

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

/// Hard upper bound on heavy atoms accepted by [`parse_molecular_formula`] and all
/// structure-generation entry points to prevent OOM / abort on absurd inputs such as `C99999999H4`.
pub const MAX_FORMULA_HEAVY_ATOMS: usize = 200;

/// Hard upper bound on hydrogen atoms accepted by [`parse_molecular_formula`].
pub const MAX_FORMULA_H_ATOMS: usize = 800;

/// Heavy-atom threshold above which an explicit runtime-expectation warning is emitted.
pub const LARGE_FORMULA_WARNING_HEAVY_ATOMS: usize = 40;

/// Shared default candidate limit across interactive & integrated elucidation surfaces
/// (CLI `elucidate --generate`, MCP `generate_structures`, GUI De Novo Generator) (U3).
pub const DEFAULT_INTERACTIVE_MAX_CANDIDATES: usize = 500;

/// Shared default search-node limit across interactive & integrated elucidation surfaces
/// (provides >3x headroom over 10–13 heavy-atom guided searches while bounding runaway runs) (U3).
pub const DEFAULT_INTERACTIVE_MAX_NODES: u64 = 500_000;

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
        if n > MAX_FORMULA_HEAVY_ATOMS {
            return Err(StructureGenError::InfeasibleFormula(format!(
                "formula has {n} heavy atoms, exceeding maximum allowed limit ({MAX_FORMULA_HEAVY_ATOMS})"
            )));
        }
        if self.h_count > MAX_FORMULA_H_ATOMS {
            return Err(StructureGenError::InfeasibleFormula(format!(
                "formula has {} hydrogens, exceeding maximum allowed limit ({MAX_FORMULA_H_ATOMS})",
                self.h_count
            )));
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
    let mut heavy_total = 0usize;
    for (el, cnt) in counts {
        if el == "H" {
            h_count = h_count.checked_add(cnt).ok_or_else(|| {
                StructureGenError::InvalidFormula("hydrogen count overflow".to_string())
            })?;
            if h_count > MAX_FORMULA_H_ATOMS {
                return Err(StructureGenError::InfeasibleFormula(format!(
                    "formula has > {MAX_FORMULA_H_ATOMS} hydrogens (exceeds safe limit)"
                )));
            }
        } else if let Some((idx, _)) = element_info(&el) {
            heavy_counts[idx] = heavy_counts[idx].checked_add(cnt).ok_or_else(|| {
                StructureGenError::InvalidFormula(format!("element '{el}' count overflow"))
            })?;
            heavy_total = heavy_total.checked_add(cnt).ok_or_else(|| {
                StructureGenError::InvalidFormula("heavy-atom count overflow".to_string())
            })?;
            if heavy_total > MAX_FORMULA_HEAVY_ATOMS {
                return Err(StructureGenError::InfeasibleFormula(format!(
                    "formula has > {MAX_FORMULA_HEAVY_ATOMS} heavy atoms (exceeds safe limit)"
                )));
            }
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
    /// Guided stochastic search finished all configured restarts without hitting
    /// a user `max_nodes`, `max_time_ms`, `max_candidates`, or cancel limit.
    /// Not exhaustive.
    SearchBudgetCompleted,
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
///
/// Distances are measured in **heavy-atom graph bonds** (implicit hydrogens sit 1 bond
/// from their parent heavy atom, so the `C–H` bond contributes 1 bond to every `J(C, H)`
/// coupling and 2 bonds total to every `J(H, H)` coupling):
/// - `2J(C, H)` = heavy distance `1`, `3J(C, H)` = heavy distance `2`, `4J(C, H)` = `3`.
/// - `2J(H, H)` (geminal) = heavy distance `0`, `3J(H, H)` (vicinal) = `1`, `4J(H, H)` = `2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorrelationKind {
    /// 1-bond attachment (`¹H–X` self-attachment when sets overlap, or direct heavy-atom
    /// 1-bond `d == 1` when `from_nodes` and `to_nodes` are disjoint).
    Hsqc,
    /// `¹H–¹H` COSY correlation: heavy-atom distance `0..=1` (`2J` geminal / `3J` vicinal),
    /// or `0..=2` (`4J` allylic/W-coupling) when `allow_long_range` is true.
    Cosy,
    /// Heteronuclear HMBC correlation: heavy-atom distance `1..=2` (`2J`/`3J` `C–H`),
    /// or `1..=3` (`4J` `C–H`) when `allow_long_range` is true.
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
    /// Maximum number of unique canonical molecules to collect (default `5_000`; reached
    /// honestly on larger unsaturated formulas such as `C8H8` and `C7H6O2`).
    pub max_candidates: usize,
    /// Optional wall-clock limit in milliseconds.
    ///
    /// **Note (WASM):** `std::time::Instant` is unavailable on `wasm32-unknown-unknown`, so
    /// this limit is a no-op on WASM (a warning is emitted in `result.warnings` if
    /// `max_nodes` is unset). Use `max_nodes` or `max_candidates` as the execution guard on WASM.
    pub max_time_ms: Option<u64>,
    /// Optional limit on explored search nodes.
    pub max_nodes: Option<u64>,
    /// Maximum tolerated HMBC violations (default `1`, tolerating a `4J` peak / artefact).
    pub max_hmbc_violations: usize,
    /// Maximum tolerated COSY violations (default `0`).
    pub max_cosy_violations: usize,
    /// Stage 1 exhaustive heavy-atom cap (default `Some(8)`; set higher or `None` to override).
    pub max_exhaustive_heavy_atoms: Option<usize>,
    /// Opt-in filter excluding extreme strained small-ring cages (unsaturated 3-membered
    /// rings and edge-sharing fused 3-membered rings such as bicyclo[1.1.0]butane,
    /// tetrahedrane, and benzvalene). Defaults to `false`; emits an explicit warning in
    /// `result.warnings` when enabled.
    pub exclude_strained_cages: bool,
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
            exclude_strained_cages: false,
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
    /// `true` when search stopped before completion (`status != SearchStatus::Exhaustive`)
    /// with active correlations, indicating that reported `hmbc_violations`/`cosy_violations`
    /// are upper bounds rather than proven global minima across all atom assignments.
    pub violations_are_upper_bounds: bool,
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

/// Returns per-bond aromaticity flags suitable for Kekulé-form deduplication and
/// lossless SMILES emission. Clears flags on any connected aromatic component that
/// contains a 3- or 4-membered cycle of aromatic bonds (strained bridged/bicyclic
/// systems such as `CC1=CC2NC1=2` and `CN2C1C=CC=12` in `C5H5N`, whose localized
/// double-bond isomers are distinct molecules rather than Kekulé resonance forms).
fn effective_arom_bond_flags(mol: &AnalytMol) -> (Vec<bool>, bool) {
    let n = mol.atoms.len();
    let (_arom_atoms, arom_bonds) = mol.perceive_aromaticity_flags();
    let mut bad_atom = vec![false; n];
    let mut arom_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, b) in mol.bonds.iter().enumerate() {
        if arom_bonds[bi] {
            arom_adj[b.a].push(b.b);
            arom_adj[b.b].push(b.a);
        }
    }
    for u in 0..n {
        for &v in &arom_adj[u] {
            for &w in &arom_adj[v] {
                if w == u {
                    continue;
                }
                if arom_adj[w].contains(&u) {
                    bad_atom[u] = true;
                    bad_atom[v] = true;
                    bad_atom[w] = true;
                }
                for &z in &arom_adj[w] {
                    if z == v || z == u {
                        continue;
                    }
                    if arom_adj[z].contains(&u) {
                        bad_atom[u] = true;
                        bad_atom[v] = true;
                        bad_atom[w] = true;
                        bad_atom[z] = true;
                    }
                }
            }
        }
    }
    let mut queue = VecDeque::new();
    let mut had_strained = false;
    for (u, &is_bad) in bad_atom.iter().enumerate() {
        if is_bad {
            had_strained = true;
            queue.push_back(u);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &v in &arom_adj[u] {
            if !bad_atom[v] {
                bad_atom[v] = true;
                queue.push_back(v);
            }
        }
    }
    let eff = mol
        .bonds
        .iter()
        .enumerate()
        .map(|(bi, b)| arom_bonds[bi] && !bad_atom[b.a] && !bad_atom[b.b])
        .collect();
    (eff, had_strained)
}

/// Builds an `AnalytMol` from `(colors, adj)`, perceives Hückel aromaticity, and
/// returns the exact McKay canonical code over aromatic-normalized bond orders
/// (`4` for true aromatic ring bonds, `1/2/3` otherwise) so Kekulé resonance forms
/// of the same aromatic molecule share one canonical identity without merging
/// strained bicyclic 3/4-ring systems.
fn build_mol_and_arom_key(colors: &[u8], adj: &[u8]) -> (AnalytMol, Vec<u8>) {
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
    let (eff_arom, _had_strained) = effective_arom_bond_flags(&mol);
    let mut dedup_adj = vec![0u8; n * n];
    for (bi, b) in mol.bonds.iter().enumerate() {
        let code_ord = if eff_arom[bi] { 4u8 } else { b.order };
        dedup_adj[b.a * n + b.b] = code_ord;
        dedup_adj[b.b * n + b.a] = code_ord;
    }
    let canon = canonical_label(n, colors, &dedup_adj);
    (mol, canon.code)
}

/// Returns true if `mol` has a non-aromatic chord bond joining two aromatic atoms
/// within the same cycle (e.g. strained bridged pyrroles like `Cc1cc2[nH]c1-2` or
/// `Cn1c2ccc1=2`). Emitting Kekulé SMILES avoids round-trip loss in aromatic parsers.
fn has_aromatic_chord(mol: &AnalytMol) -> bool {
    let n = mol.atoms.len();
    let (arom_atoms, arom_bonds) = mol.perceive_aromaticity_flags();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if arom_bonds[bi] || !arom_atoms[b.a] || !arom_atoms[b.b] {
            continue;
        }
        let mut seen = vec![false; n];
        let mut queue = VecDeque::new();
        seen[b.a] = true;
        queue.push_back(b.a);
        while let Some(u) = queue.pop_front() {
            if u == b.b {
                return true;
            }
            for (oi, ob) in mol.bonds.iter().enumerate() {
                if oi == bi {
                    continue;
                }
                let next = if ob.a == u {
                    ob.b
                } else if ob.b == u {
                    ob.a
                } else {
                    continue;
                };
                if !seen[next] {
                    seen[next] = true;
                    queue.push_back(next);
                }
            }
        }
    }
    false
}

/// Incremental monotonic strained-cage detector: returns true if the newly added
/// vertex `v` (`0 <= v < k`) closes either:
/// - a 3-membered ring containing a double or triple bond (e.g., cyclopropene), or
/// - two edge-sharing fused 3-membered rings (e.g., bicyclo[1.1.0]butane, tetrahedrane,
///   benzvalene).
fn has_strained_small_ring_cage_at(v: usize, k: usize, adj: &[u8], stride: usize) -> bool {
    let mut nbs: Vec<usize> = Vec::new();
    let v_row = v * stride;
    for u in 0..k {
        if u != v && adj[v_row + u] > 0 {
            nbs.push(u);
        }
    }
    for i in 0..nbs.len() {
        let a = nbs[i];
        let a_row = a * stride;
        let o_va = adj[v_row + a];
        for &b in nbs.iter().skip(i + 1) {
            let o_ab = adj[a_row + b];
            if o_ab == 0 {
                continue;
            }
            let o_vb = adj[v_row + b];
            if o_va >= 2 || o_vb >= 2 || o_ab >= 2 {
                return true;
            }
            // Check whether any third vertex `z` shares an edge with triangle (v, a, b).
            let b_row = b * stride;
            for z in 0..k {
                if z == v || z == a || z == b {
                    continue;
                }
                let zv = adj[v_row + z] > 0;
                let za = adj[a_row + z] > 0;
                let zb = adj[b_row + z] > 0;
                if (za && zb) || (zv && za) || (zv && zb) {
                    return true;
                }
            }
        }
    }
    false
}

fn build_generated_structure(
    mol: AnalytMol,
    canonical_code: &[u8],
    hmbc_violations: usize,
    cosy_violations: usize,
    mut warnings: Vec<String>,
) -> GeneratedStructure {
    warnings.sort_unstable();
    let (_eff_arom, had_strained) = effective_arom_bond_flags(&mol);
    let smiles = if had_strained || has_aromatic_chord(&mol) {
        mol.to_kekule_smiles()
    } else {
        mol.to_smiles()
    };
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
    exclude_strained_cages: bool,
    seen_molecules: BTreeSet<Vec<u8>>,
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
                let (mol, arom_code) = build_mol_and_arom_key(colors, adj);
                if !self.seen_molecules.insert(arom_code.clone()) {
                    self.duplicates_rejected += 1;
                    return;
                }
                let gs = build_generated_structure(mol, &arom_code, 0, 0, Vec::new());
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

                if self.exclude_strained_cages
                    && has_strained_small_ring_cage_at(k, nk, &child_adj, nk)
                {
                    local_pruned += 1;
                    return;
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
                // Heavy-atom distance: 0 (geminal 2J), 1 (vicinal 3J); 2 (4J) if long-range.
                let d_hi: u8 = if link.allow_long_range { 2 } else { 1 };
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
                        let j_hi = d_hi + 2;
                        warnings.push(format!(
                            "COSY violation on {lbl} (exceeded heavy-atom distance 0–{d_hi}, i.e. <= {j_hi}J)"
                        ));
                    }
                }
            }
            CorrelationKind::Hmbc => {
                // Heavy-atom distance: 1 (2J C-H), 2 (3J C-H); 3 (4J C-H) if long-range.
                let d_lo: u8 = 1;
                let d_hi: u8 = if link.allow_long_range { 3 } else { 2 };
                let mut possible = false;
                'outer_hmbc: for &u in &link.from_slots {
                    for &v in &link.to_slots {
                        if u == v {
                            // Distance 0 (1J HSQC) permanently violates HMBC [1, d_hi].
                            continue;
                        }
                        if u < k && v < k {
                            let d_cur = dist[u * k + v];
                            if d_cur >= d_lo && d_cur <= d_hi {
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
                            // At least one endpoint not yet placed; check capacity for d >= 1.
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
                        let j_hi = d_hi + 1;
                        warnings.push(format!(
                            "HMBC violation on {lbl} (outside heavy-atom distance {d_lo}–{d_hi}, i.e. 2J–{j_hi}J)"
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
    exclude_strained_cages: bool,
    seen_canonical: BTreeMap<Vec<u8>, usize>,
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
            if s.max_bos == 0 {
                return false; // Cannot be connected to a >=2-atom graph with 0 max valence.
            }
            sum_min_rem += s.min_bos.max(1) as usize;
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

        if self.exclude_strained_cages
            && k >= 3
            && has_strained_small_ring_cage_at(k - 1, k, adj, n)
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
            let (mol, arom_code) = build_mol_and_arom_key(&self.slot_colors, adj);
            let mut sorted_warnings = warnings;
            sorted_warnings.sort_unstable();
            if let Some(&idx) = self.seen_canonical.get(&arom_code) {
                self.duplicates_rejected += 1;
                // Keep the best-fitting assignment across all valid slot mappings using
                // deterministic tie-break (total_violations, hmbc_violations, cosy_violations, sorted_warnings).
                let existing = &mut self.structures[idx];
                let new_rank = (hmbc_v + cosy_v, hmbc_v, cosy_v, sorted_warnings.as_slice());
                let old_rank = (
                    existing.hmbc_violations + existing.cosy_violations,
                    existing.hmbc_violations,
                    existing.cosy_violations,
                    existing.warnings.as_slice(),
                );
                if new_rank < old_rank {
                    existing.hmbc_violations = hmbc_v;
                    existing.cosy_violations = cosy_v;
                    existing.warnings = sorted_warnings;
                }
                return;
            }
            let idx = self.structures.len();
            let gs = build_generated_structure(mol, &arom_code, hmbc_v, cosy_v, sorted_warnings);
            self.seen_canonical.insert(arom_code, idx);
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

        // Pure traversal-order heuristic (zero pruning; preserves 100% soundness/exhaustiveness
        // unless `exclude_strained_cages` is enabled): defer exotic pi bonds (triple bonds and
        // cumulated double bonds such as allenes/ketenes/carbodiimides) and small-ring closures
        // (3- and 4-membered rings, `dist[i, j] <= 2`) behind conjugated sp2 double bonds and
        // 5-/6-membered rings or chains.
        let mut has_multi_bond = vec![false; k];
        for (i, flag) in has_multi_bond.iter_mut().enumerate().take(k) {
            let row = i * n;
            for j in 0..k {
                if adj[row + j] >= 2 {
                    *flag = true;
                    break;
                }
            }
        }
        let bond_vec_priority = |w: &[u8]| {
            let mut n_double = 0usize;
            let mut n_triple = 0usize;
            let mut cumulated_hit = false;
            let mut deg = 0usize;
            let mut w_sum = 0usize;
            for (i, &ord) in w.iter().enumerate() {
                if ord > 0 {
                    deg += 1;
                    w_sum += ord as usize;
                    if ord == 2 {
                        n_double += 1;
                        if has_multi_bond[i] {
                            cumulated_hit = true;
                        }
                    } else if ord == 3 {
                        n_triple += 1;
                    }
                }
            }
            let exotic_pi = u8::from(n_triple > 0 || n_double >= 2 || cumulated_hit);
            let mut small_ring_closures = 0usize;
            for i in 0..k {
                if w[i] == 0 {
                    continue;
                }
                let d_row = i * k;
                for j in (i + 1)..k {
                    if w[j] > 0 && dist[d_row + j] <= 2 {
                        small_ring_closures += 1;
                    }
                }
            }
            (
                exotic_pi,
                small_ring_closures,
                std::cmp::Reverse(n_double),
                deg.saturating_sub(1),
                std::cmp::Reverse(w_sum),
            )
        };
        candidates.sort_by(|a, b| {
            bond_vec_priority(a)
                .cmp(&bond_vec_priority(b))
                .then_with(|| a.cmp(b))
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

pub(crate) fn element_info_pub(symbol: &str) -> Option<(usize, u8)> {
    element_info(symbol)
}

pub(crate) fn element_symbol_pub(rank: u8) -> &'static str {
    element_symbol(rank)
}

pub(crate) fn validate_formula_feasibility(formula: &Formula) -> Result<usize, StructureGenError> {
    formula.validate_feasibility()
}

pub(crate) fn build_mol_and_arom_key_pub(colors: &[u8], adj: &[u8]) -> (AnalytMol, Vec<u8>) {
    build_mol_and_arom_key(colors, adj)
}

pub(crate) fn build_generated_structure_pub(
    mol: AnalytMol,
    canonical_code: &[u8],
    hmbc_violations: usize,
    cosy_violations: usize,
    warnings: Vec<String>,
) -> GeneratedStructure {
    build_generated_structure(
        mol,
        canonical_code,
        hmbc_violations,
        cosy_violations,
        warnings,
    )
}

pub(crate) fn is_connected_pub(n: usize, adj: &[u8]) -> bool {
    is_connected(n, adj)
}

pub(crate) fn all_pairs_dist_pub(k: usize, adj: &[u8], stride: usize) -> Vec<u8> {
    all_pairs_dist(k, adj, stride)
}

pub(crate) fn has_strained_small_ring_cage_at_pub(
    v: usize,
    k: usize,
    adj: &[u8],
    stride: usize,
) -> bool {
    has_strained_small_ring_cage_at(v, k, adj, stride)
}

pub(crate) fn effective_arom_bond_flags_pub(mol: &AnalytMol) -> (Vec<bool>, bool) {
    effective_arom_bond_flags(mol)
}

/// Validates and compiles Stage 2 slots/links/fragments for reuse by Stage 3 guided search.
pub(crate) struct CompiledStage2 {
    pub slots: Vec<CompiledSlot>,
    pub links: Vec<CompiledLink>,
    pub required_frags: Vec<CompiledFrag>,
    pub forbidden_frags: Vec<CompiledFrag>,
}

pub(crate) struct CompiledSlot {
    pub element: u8,
    pub val: u8,
    pub min_bos: u8,
    pub max_bos: u8,
    pub exchangeable: bool,
}

pub(crate) struct CompiledLink {
    pub kind: CorrelationKind,
    pub from_slots: Vec<usize>,
    pub to_slots: Vec<usize>,
    pub allow_long_range: bool,
    pub bypass_strict: bool,
    pub overlapping: bool,
    pub label: Option<String>,
}

pub(crate) struct CompiledFrag {
    inner: CompiledFragment,
}

impl CompiledFrag {
    pub fn matches_full(&self, n: usize, colors: &[u8], adj: &[u8]) -> bool {
        self.inner.matches_partial(n, colors, adj, n)
    }
}

pub(crate) fn compile_constraints_pub(
    formula: &Formula,
    constraints: &StructureGenConstraints,
) -> Result<CompiledStage2, StructureGenError> {
    let v = validate_and_build_slots(formula, constraints)?;
    Ok(CompiledStage2 {
        slots: v
            .slots
            .into_iter()
            .map(|s| CompiledSlot {
                element: s.element,
                val: s.val,
                min_bos: s.min_bos,
                max_bos: s.max_bos,
                exchangeable: s.exchangeable,
            })
            .collect(),
        links: v
            .links
            .into_iter()
            .map(|l| CompiledLink {
                kind: l.kind,
                from_slots: l.from_slots,
                to_slots: l.to_slots,
                allow_long_range: l.allow_long_range,
                bypass_strict: l.bypass_strict,
                overlapping: l.overlapping,
                label: l.label,
            })
            .collect(),
        required_frags: v
            .required_frags
            .into_iter()
            .map(|inner| CompiledFrag { inner })
            .collect(),
        forbidden_frags: v
            .forbidden_frags
            .into_iter()
            .map(|inner| CompiledFrag { inner })
            .collect(),
    })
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
                message: "rerun with --mode guided (or --mode auto)".to_string(),
            });
        }
    }

    let timer = SearchTimer::start(cfg.max_time_ms);
    let mut base_warnings = Vec::new();
    if n > LARGE_FORMULA_WARNING_HEAVY_ATOMS {
        base_warnings.push(format!(
            "large formula ({n} heavy atoms > {LARGE_FORMULA_WARNING_HEAVY_ATOMS}): search may be slow and non-exhaustive; consider setting --max-time-ms or --max-nodes"
        ));
    }
    if cfg.exclude_strained_cages {
        base_warnings.push(
            "exclude_strained_cages is enabled; strained small-ring cages (unsaturated 3-membered rings and edge-sharing fused 3-membered rings) are excluded"
                .to_string(),
        );
    }
    #[cfg(target_arch = "wasm32")]
    if cfg.max_time_ms.is_some() && cfg.max_nodes.is_none() {
        base_warnings.push(
            "max_time_ms is a no-op on wasm32-unknown-unknown; set max_nodes or max_candidates to bound execution"
                .to_string(),
        );
    }

    if cfg.max_candidates == 0 {
        base_warnings.push("max_candidates is 0; no structures collected".to_string());
        return Ok(StructureGenResult {
            formula: formula.to_hill_string(),
            status: SearchStatus::StoppedAtCandidateLimit,
            structures: Vec::new(),
            nodes_explored: 0,
            nodes_pruned: 0,
            duplicates_rejected: 0,
            elapsed_ms: timer.elapsed_ms(),
            violations_are_upper_bounds: false,
            warnings: base_warnings,
        });
    }

    if let Some(flag) = &cfg.cancel {
        if flag.load(Ordering::Relaxed) {
            base_warnings.push("search cancelled before start".to_string());
            return Ok(StructureGenResult {
                formula: formula.to_hill_string(),
                status: SearchStatus::Cancelled,
                structures: Vec::new(),
                nodes_explored: 0,
                nodes_pruned: 0,
                duplicates_rejected: 0,
                elapsed_ms: timer.elapsed_ms(),
                violations_are_upper_bounds: false,
                warnings: base_warnings,
            });
        }
    }

    if constraints.is_empty() {
        let mut state = Stage1State {
            n,
            h_target: formula.h_count(),
            exclude_strained_cages: cfg.exclude_strained_cages,
            seen_molecules: BTreeSet::new(),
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
            violations_are_upper_bounds: false,
            warnings: base_warnings,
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

    let mut warnings = base_warnings;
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
            violations_are_upper_bounds: false,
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
        exclude_strained_cages: cfg.exclude_strained_cages,
        seen_canonical: BTreeMap::new(),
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

    let violations_are_upper_bounds =
        state.status != SearchStatus::Exhaustive && !constraints.correlations.is_empty();
    if violations_are_upper_bounds {
        warnings.push(
            "search stopped before completion; reported hmbc_violations and cosy_violations are upper bounds (a better-fitting assignment may not have been explored)"
                .to_string(),
        );
    }

    let elapsed_ms = state.timer.elapsed_ms();
    Ok(StructureGenResult {
        formula: formula.to_hill_string(),
        status: state.status,
        structures: state.structures,
        nodes_explored: state.nodes_explored,
        nodes_pruned: state.nodes_pruned,
        duplicates_rejected: state.duplicates_rejected,
        elapsed_ms,
        violations_are_upper_bounds,
        warnings,
    })
}

/// Helper: checks whether any emitted structure in `res` is graph-isomorphic to `target_smiles`
/// (aromatic-normalized so Kekulé forms match identically).
#[cfg(test)]
pub fn contains_smiles_isomer(res: &StructureGenResult, target_smiles: &str) -> bool {
    let Ok(mol) = AnalytMol::from_smiles(target_smiles) else {
        return false;
    };
    let Some(target_key) = arom_canonical_key_of_mol(&mol) else {
        return false;
    };
    res.structures.iter().any(|s| s.canonical_key == target_key)
}

#[cfg(test)]
fn arom_canonical_key_of_mol(mol: &AnalytMol) -> Option<String> {
    let n = mol.atoms.len();
    let mut colors = Vec::with_capacity(n);
    for a in &mol.atoms {
        let (idx, _) = element_info(&a.element)?;
        colors.push(idx as u8);
    }
    let mut m = mol.clone();
    m.perceive_aromaticity();
    let (eff_arom, _had_strained) = effective_arom_bond_flags(&m);
    let mut adj = vec![0u8; n * n];
    for (bi, b) in m.bonds.iter().enumerate() {
        let ord = if eff_arom[bi] { 4u8 } else { b.order };
        adj[b.a * n + b.b] = ord;
        adj[b.b * n + b.a] = ord;
    }
    Some(format_canonical_key(
        &canonical_label(n, &colors, &adj).code,
    ))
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

    /// Helper: builds exact noise-free Stage 2 constraints **independently** by adding
    /// explicit hydrogen atoms to the molecule and counting real bond distances via BFS
    /// on the explicit-H graph (`1J=1`, `2J=2`, `3J=3` bonds).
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

        // Build explicit-H adjacency list independently of Stage 2 heavy-atom rules.
        let mut h_owners: Vec<usize> = Vec::new();
        let mut h_counts = vec![0u8; n];
        let mut atom_constraints = Vec::with_capacity(n);
        for (i, a) in mol.atoms.iter().enumerate() {
            let (el_idx, val) = element_info(&a.element).unwrap();
            heavy_counts[el_idx] += 1;
            let h = val - mol.bond_order_sum(i);
            h_counts[i] = h;
            h_total += h as usize;
            for _ in 0..h {
                h_owners.push(i);
            }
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

        let total_v = n + h_owners.len();
        let mut exh_adj: Vec<Vec<usize>> = vec![Vec::new(); total_v];
        for b in &mol.bonds {
            exh_adj[b.a].push(b.b);
            exh_adj[b.b].push(b.a);
        }
        for (hi, &parent) in h_owners.iter().enumerate() {
            let h_node = n + hi;
            exh_adj[parent].push(h_node);
            exh_adj[h_node].push(parent);
        }

        let bfs_from = |src: usize| -> Vec<usize> {
            let mut d = vec![usize::MAX; total_v];
            let mut q = VecDeque::new();
            d[src] = 0;
            q.push_back(src);
            while let Some(u) = q.pop_front() {
                for &v in &exh_adj[u] {
                    if d[v] == usize::MAX {
                        d[v] = d[u] + 1;
                        q.push_back(v);
                    }
                }
            }
            d
        };

        let mut correlations = Vec::new();
        let mut seen_hsqc = BTreeSet::new();
        let mut seen_cosy = BTreeSet::new();
        let mut seen_hmbc = BTreeSet::new();

        for (hi, &owner) in h_owners.iter().enumerate() {
            let h_node = n + hi;
            let owner_el = &mol.atoms[owner].element;
            let owner_exch = matches!(owner_el.as_str(), "O" | "N" | "S");
            if owner_exch {
                continue;
            }
            let d = bfs_from(h_node);
            // 1J(C, H) HSQC: explicit-H distance == 1 to carbon.
            for (c, dist_c) in d.iter().enumerate().take(n) {
                if *dist_c == 1 && mol.atoms[c].element == "C" && seen_hsqc.insert(c) {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Hsqc,
                        vec![c],
                        vec![c],
                    ));
                }
                // 2J and 3J(C, H) HMBC: explicit-H bond count in {2, 3}.
                if (*dist_c == 2 || *dist_c == 3)
                    && mol.atoms[c].element == "C"
                    && seen_hmbc.insert((owner, c))
                {
                    correlations.push(CorrelationLink::new(
                        CorrelationKind::Hmbc,
                        vec![owner],
                        vec![c],
                    ));
                }
            }
            // 3J(H, H) COSY: explicit-H bond count == 3 between distinct non-exchangeable H atoms.
            for (hj, &other_owner) in h_owners.iter().enumerate() {
                if hj == hi || owner == other_owner {
                    continue;
                }
                let other_exch = matches!(mol.atoms[other_owner].element.as_str(), "O" | "N" | "S");
                if other_exch {
                    continue;
                }
                if d[n + hj] == 3 {
                    let pair = (owner.min(other_owner), owner.max(other_owner));
                    if seen_cosy.insert(pair) {
                        correlations.push(CorrelationLink::new(
                            CorrelationKind::Cosy,
                            vec![pair.0],
                            vec![pair.1],
                        ));
                    }
                }
            }
        }
        let _ = h_counts;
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
    fn stage2_hmbc_and_cosy_distance_semantics_butane() {
        // Explicit butane C0(CH3)-C1(CH2)-C2(CH2)-C3(CH3):
        let f = parse_molecular_formula("C4H10").unwrap();
        let base_atoms = vec![
            AtomConstraint::carbon(0, CarbonMultiplicityConstraint::CH3),
            AtomConstraint::carbon(1, CarbonMultiplicityConstraint::CH2),
            AtomConstraint::carbon(2, CarbonMultiplicityConstraint::CH2),
            AtomConstraint::carbon(3, CarbonMultiplicityConstraint::CH3),
        ];
        let strict_cfg = StructureGenConfig {
            max_hmbc_violations: 0,
            max_cosy_violations: 0,
            ..Default::default()
        };
        let with_links = |links: Vec<CorrelationLink>| StructureGenConstraints {
            atom_constraints: base_atoms.clone(),
            correlations: links,
            ..Default::default()
        };
        let is_butane = |c: StructureGenConstraints| {
            let r = generate_structures(&f, &c, &strict_cfg).unwrap();
            contains_smiles_isomer(&r, "CCCC")
        };

        // Chain fixed by C0-C1-C2-C3 vicinal COSY links.
        let chain = vec![
            CorrelationLink::new(CorrelationKind::Cosy, vec![0], vec![1]),
            CorrelationLink::new(CorrelationKind::Cosy, vec![1], vec![2]),
            CorrelationLink::new(CorrelationKind::Cosy, vec![2], vec![3]),
        ];

        // P1: HMBC distance rules.
        let mut h2j = chain.clone();
        h2j.push(CorrelationLink::new(
            CorrelationKind::Hmbc,
            vec![0],
            vec![1],
        )); // 2J (heavy d=1)
        assert!(is_butane(with_links(h2j)));

        let mut h3j = chain.clone();
        h3j.push(CorrelationLink::new(
            CorrelationKind::Hmbc,
            vec![0],
            vec![2],
        )); // 3J (heavy d=2)
        assert!(is_butane(with_links(h3j)));

        let mut h4j_strict = chain.clone();
        h4j_strict.push(CorrelationLink::new(
            CorrelationKind::Hmbc,
            vec![0],
            vec![3],
        )); // 4J (heavy d=3)
        assert!(!is_butane(with_links(h4j_strict)));

        let mut h4j_lr = chain.clone();
        h4j_lr.push(
            CorrelationLink::new(CorrelationKind::Hmbc, vec![0], vec![3]).with_long_range(true),
        );
        assert!(is_butane(with_links(h4j_lr)));

        // P2: COSY distance rules.
        let mut c4j_strict = chain.clone();
        c4j_strict.push(CorrelationLink::new(
            CorrelationKind::Cosy,
            vec![0],
            vec![2],
        )); // 4J (heavy d=2)
        assert!(!is_butane(with_links(c4j_strict)));

        let mut c4j_lr = chain.clone();
        c4j_lr.push(
            CorrelationLink::new(CorrelationKind::Cosy, vec![0], vec![2]).with_long_range(true),
        );
        assert!(is_butane(with_links(c4j_lr)));

        // 5J COSY (butane H1-H4, heavy d=3) MUST be rejected even with allow_long_range = true.
        let mut c5j_strict = chain.clone();
        c5j_strict.push(CorrelationLink::new(
            CorrelationKind::Cosy,
            vec![0],
            vec![3],
        ));
        assert!(!is_butane(with_links(c5j_strict)));

        let mut c5j_lr = chain;
        c5j_lr.push(
            CorrelationLink::new(CorrelationKind::Cosy, vec![0], vec![3]).with_long_range(true),
        );
        assert!(!is_butane(with_links(c5j_lr)));
    }

    #[test]
    fn stage2_noise_and_4j_hmbc_robustness() {
        let smi = "CC(=O)CC"; // 2-butanone: C0(CH3)-C1(=O2)-C3(CH2)-C4(CH3)
        let (formula, mut constraints, _adj) = constraints_from_smiles(smi);
        // Drop all COSY cross-peaks (missing cross-peaks must NEVER prune).
        constraints
            .correlations
            .retain(|c| c.kind != CorrelationKind::Cosy);
        // Inject a real 4J HMBC link (C0(H) -> C4, heavy distance 3, 4 bonds H-C0-C1-C3-C4).
        constraints.correlations.push(
            CorrelationLink::new(CorrelationKind::Hmbc, vec![0], vec![4])
                .with_label("noisy_4J_HMBC"),
        );

        // At max_hmbc_violations = 0, the 4J link prunes the true structure.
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
            .expect("expected warning on noisy 4J link");
        assert!(!hit.warnings.is_empty());
    }

    #[test]
    fn stage2_unconstrained_matches_stage1_exact() {
        // P3: unconstrained node(s) and irrelevant forbidden I-I fragment must return the
        // EXACT same canonical molecule set as Stage 1.
        let cases = [
            ("C2H6O", 2usize),
            ("C3H8O", 3),
            ("C4H10O", 7),
            ("C3H6O", 9),
            ("C4H8O", 26),
            ("C3H6O2", 34),
            ("C4H6", 9),
            ("C5H8", 26),
            ("C3H7NO", 84),
            ("C3H5Cl", 4),
            ("C2H4Cl2", 2),
            ("C3H6Cl2", 4),
            ("C2H4O", 3),
            ("C2H6S", 2),
        ];
        let irrelevant_ii = FragmentPattern {
            name: "irrelevant_II".to_string(),
            elements: vec!["I".to_string(), "I".to_string()],
            bonds: vec![FragmentBond {
                a: 0,
                b: 1,
                order: 1,
            }],
        };
        let cfg = StructureGenConfig::default();

        for (f_str, expected) in cases {
            let f = parse_molecular_formula(f_str).unwrap();
            let s1 = generate_structures(&f, &StructureGenConstraints::default(), &cfg).unwrap();
            assert_eq!(s1.status, SearchStatus::Exhaustive, "{f_str}");
            assert_eq!(s1.structures.len(), expected, "{f_str}");
            let s1_keys: BTreeSet<&str> = s1
                .structures
                .iter()
                .map(|s| s.canonical_key.as_str())
                .collect();

            // 1) One unconstrained carbon atom.
            let c_one = StructureGenConstraints {
                atom_constraints: vec![AtomConstraint::hetero(0, "C")],
                ..Default::default()
            };
            let r_one = generate_structures(&f, &c_one, &cfg).unwrap();
            assert_eq!(r_one.status, SearchStatus::Exhaustive, "{f_str} one-free");
            let one_keys: BTreeSet<&str> = r_one
                .structures
                .iter()
                .map(|s| s.canonical_key.as_str())
                .collect();
            assert_eq!(one_keys, s1_keys, "{f_str} one-free mismatch");

            // 2) Irrelevant forbidden I-I fragment.
            let c_ii = StructureGenConstraints {
                forbidden_fragments: vec![irrelevant_ii.clone()],
                ..Default::default()
            };
            let r_ii = generate_structures(&f, &c_ii, &cfg).unwrap();
            assert_eq!(r_ii.status, SearchStatus::Exhaustive, "{f_str} I-I");
            let ii_keys: BTreeSet<&str> = r_ii
                .structures
                .iter()
                .map(|s| s.canonical_key.as_str())
                .collect();
            assert_eq!(ii_keys, s1_keys, "{f_str} irrelevant I-I mismatch");
        }
    }

    #[test]
    fn stage2_matches_brute_force_stage1_filter() {
        // Verify Stage 2 output equals brute-force filtering of Stage 1 by explicit H-count
        // multiset AND explicit correlation satisfaction.
        let targets = ["CCCC", "CCCO", "CC(=O)CC", "CC(=O)OC"];
        let cfg = StructureGenConfig {
            max_hmbc_violations: 0,
            max_cosy_violations: 0,
            ..Default::default()
        };
        for smi in targets {
            let (formula, constraints, _adj) = constraints_from_smiles(smi);
            let s1 =
                generate_structures(&formula, &StructureGenConstraints::default(), &cfg).unwrap();
            let s2 = generate_structures(&formula, &constraints, &cfg).unwrap();
            assert_eq!(s2.status, SearchStatus::Exhaustive, "{smi}");

            let req_mults = |m: &AnalytMol| -> BTreeMap<(String, u8), usize> {
                let mut map = BTreeMap::new();
                for i in 0..m.atoms.len() {
                    let el = m.atoms[i].element.clone();
                    let (_, val) = element_info(&el).unwrap();
                    let h = val - m.bond_order_sum(i);
                    *map.entry((el, h)).or_insert(0) += 1;
                }
                map
            };
            let target_mults = {
                let mut map = BTreeMap::new();
                for ac in &constraints.atom_constraints {
                    let (_, val) = element_info(&ac.element).unwrap();
                    let h = ac
                        .carbon_multiplicity
                        .map(|m| m.h_count())
                        .or(ac.exact_h_count)
                        .unwrap_or(val);
                    *map.entry((ac.element.clone(), h)).or_insert(0) += 1;
                }
                map
            };

            let bf_matches: BTreeSet<String> = s1
                .structures
                .iter()
                .filter(|gs| {
                    if req_mults(&gs.mol) != target_mults {
                        return false;
                    }
                    let n = gs.mol.atoms.len();
                    let mut adj = vec![0u8; n * n];
                    for b in &gs.mol.bonds {
                        adj[b.a * n + b.b] = b.order;
                        adj[b.b * n + b.a] = b.order;
                    }
                    let dist = all_pairs_dist(n, &adj, n);
                    let mut used = vec![false; n];
                    let mut assign = vec![0usize; n];
                    fn match_bt(
                        idx: usize,
                        gs: &GeneratedStructure,
                        constraints: &StructureGenConstraints,
                        dist: &[u8],
                        used: &mut [bool],
                        assign: &mut [usize],
                    ) -> bool {
                        let n = gs.mol.atoms.len();
                        if idx == n {
                            for link in &constraints.correlations {
                                let ok = link.from_nodes.iter().any(|&fu| {
                                    link.to_nodes.iter().any(|&tu| {
                                        let u = assign[fu];
                                        let v = assign[tu];
                                        let d = dist[u * n + v];
                                        match link.kind {
                                            CorrelationKind::Hsqc => {
                                                if fu == tu {
                                                    true
                                                } else {
                                                    d == 1
                                                }
                                            }
                                            CorrelationKind::Cosy => d <= 1,
                                            CorrelationKind::Hmbc => (1..=2).contains(&d),
                                        }
                                    })
                                });
                                if !ok {
                                    return false;
                                }
                            }
                            return true;
                        }
                        let ac = &constraints.atom_constraints[idx];
                        let (_, val) = element_info(&ac.element).unwrap();
                        let need_h = ac
                            .carbon_multiplicity
                            .map(|m| m.h_count())
                            .or(ac.exact_h_count)
                            .unwrap();
                        for v in 0..n {
                            if used[v] || gs.mol.atoms[v].element != ac.element {
                                continue;
                            }
                            let hv = val - gs.mol.bond_order_sum(v);
                            if hv != need_h {
                                continue;
                            }
                            used[v] = true;
                            assign[idx] = v;
                            if match_bt(idx + 1, gs, constraints, dist, used, assign) {
                                return true;
                            }
                            used[v] = false;
                        }
                        false
                    }
                    match_bt(0, gs, &constraints, &dist, &mut used, &mut assign)
                })
                .map(|gs| gs.canonical_key.clone())
                .collect();

            let s2_keys: BTreeSet<String> = s2
                .structures
                .iter()
                .map(|gs| gs.canonical_key.clone())
                .collect();
            assert_eq!(
                s2_keys, bf_matches,
                "Stage 2 != brute-force Stage 1 filter on {smi}"
            );
            assert!(contains_smiles_isomer(&s2, smi), "{smi}");
        }
    }

    #[test]
    fn kekule_deduplication_ortho_and_trisubstituted_benzenes() {
        // P4: Both Kekulé forms of o-xylene, o-cresol, and 1,2,3-trimethylbenzene must merge
        // into identical aromatic-normalized canonical keys.
        let check_pair = |name: &str, colors: &[u8], sub_bonds: &[(usize, usize)]| {
            let n = colors.len();
            let make_adj = |shift: usize| {
                let mut adj = vec![0u8; n * n];
                for i in 0..6 {
                    let j = (i + 1) % 6;
                    let ord = if (i + shift).is_multiple_of(2) { 2 } else { 1 };
                    adj[i * n + j] = ord;
                    adj[j * n + i] = ord;
                }
                for &(a, b) in sub_bonds {
                    adj[a * n + b] = 1;
                    adj[b * n + a] = 1;
                }
                adj
            };
            let (_, k1) = build_mol_and_arom_key(colors, &make_adj(0));
            let (_, k2) = build_mol_and_arom_key(colors, &make_adj(1));
            assert_eq!(k1, k2, "Kekulé forms of {name} were not merged");
        };
        let c = 0u8;
        let o = 5u8;
        check_pair("o-xylene", &[c, c, c, c, c, c, c, c], &[(0, 6), (1, 7)]);
        check_pair("o-cresol", &[c, c, c, c, c, c, c, o], &[(0, 6), (1, 7)]);
        check_pair(
            "1,2,3-trimethylbenzene",
            &[c, c, c, c, c, c, c, c, c],
            &[(0, 6), (1, 7), (2, 8)],
        );

        // Full C8H10 molecule count must merge o-xylene's two Kekulé forms (4678, not 4679).
        let c8h10 = parse_molecular_formula("C8H10").unwrap();
        let res = generate_structures(
            &c8h10,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        assert_eq!(res.status, SearchStatus::Exhaustive);
        assert_eq!(
            res.structures.len(),
            4678,
            "C8H10 should yield 4678 unique molecules (o-xylene merged)"
        );
        assert!(res.duplicates_rejected >= 1);
    }

    #[test]
    fn c5h5n_smiles_round_trip_no_loss() {
        // P5: Every emitted C5H5N SMILES must be unique and round-trip losslessly
        // (no loss on strained bridged pyrroles such as `Cc1cc2[nH]c1-2` / `Cn1c2ccc1=2`).
        let f = parse_molecular_formula("C5H5N").unwrap();
        let res = generate_structures(
            &f,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        assert_eq!(res.status, SearchStatus::Exhaustive);
        assert_eq!(res.structures.len(), 685);

        let mut seen_smiles = BTreeSet::new();
        for s in &res.structures {
            assert!(
                seen_smiles.insert(s.smiles.clone()),
                "duplicate SMILES emitted for C5H5N: {}",
                s.smiles
            );
            let parsed = AnalytMol::from_smiles(&s.smiles)
                .unwrap_or_else(|e| panic!("failed to re-parse {}: {e}", s.smiles));
            let rt_key = arom_canonical_key_of_mol(&parsed).unwrap();
            assert_eq!(
                rt_key, s.canonical_key,
                "SMILES round-trip mismatch for {}",
                s.smiles
            );
        }
    }

    #[test]
    fn default_cap_documented_on_c8h8() {
        // P6: Default max_candidates = 5_000 stops honestly on C8H8 (7,431 molecules).
        let f = parse_molecular_formula("C8H8").unwrap();
        let res = generate_structures(
            &f,
            &StructureGenConstraints::default(),
            &StructureGenConfig::default(),
        )
        .unwrap();
        assert_eq!(res.status, SearchStatus::StoppedAtCandidateLimit);
        assert_eq!(res.structures.len(), 5_000);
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

    #[test]
    fn stage2_min_violation_counts_and_reversal_invariance() {
        // Q1: Compare Stage 2 reported (hmbc_violations, cosy_violations) against exact
        // brute-force minimum across all valid slot assignments, AND verify reversing
        // the correlation list yields identical violation counts and warnings.
        let bf_min_violations = |gs: &GeneratedStructure,
                                 constraints: &StructureGenConstraints|
         -> Option<(usize, usize)> {
            let n = gs.mol.atoms.len();
            let mut adj = vec![0u8; n * n];
            for b in &gs.mol.bonds {
                adj[b.a * n + b.b] = b.order;
                adj[b.b * n + b.a] = b.order;
            }
            let dist = all_pairs_dist(n, &adj, n);
            let mut used = vec![false; n];
            let mut assign = vec![0usize; n];
            let mut best: Option<(usize, usize, usize)> = None;

            struct BfCtx<'a> {
                gs: &'a GeneratedStructure,
                constraints: &'a StructureGenConstraints,
                dist: &'a [u8],
                used: &'a mut [bool],
                assign: &'a mut [usize],
                best: &'a mut Option<(usize, usize, usize)>,
            }
            impl BfCtx<'_> {
                fn go(&mut self, idx: usize) {
                    let n = self.gs.mol.atoms.len();
                    if idx == n {
                        let mut hv = 0usize;
                        let mut cv = 0usize;
                        for link in &self.constraints.correlations {
                            let from_all_exch = link
                                .from_nodes
                                .iter()
                                .all(|&id| self.constraints.atom_constraints[id].exchangeable);
                            let to_all_exch = link
                                .to_nodes
                                .iter()
                                .all(|&id| self.constraints.atom_constraints[id].exchangeable);
                            if matches!(link.kind, CorrelationKind::Hsqc | CorrelationKind::Cosy)
                                && (from_all_exch || to_all_exch)
                            {
                                continue;
                            }
                            let ok = link.from_nodes.iter().any(|&fu| {
                                link.to_nodes.iter().any(|&tu| {
                                    let ex = self.constraints.atom_constraints[fu].exchangeable
                                        || self.constraints.atom_constraints[tu].exchangeable;
                                    let u = self.assign[fu];
                                    let v = self.assign[tu];
                                    let d = self.dist[u * n + v];
                                    match link.kind {
                                        CorrelationKind::Hsqc => {
                                            ex || if fu == tu { true } else { d == 1 }
                                        }
                                        CorrelationKind::Cosy => {
                                            let hi = if link.allow_long_range { 2 } else { 1 };
                                            ex || d <= hi
                                        }
                                        CorrelationKind::Hmbc => {
                                            let hi = if link.allow_long_range { 3 } else { 2 };
                                            (1..=hi).contains(&d)
                                        }
                                    }
                                })
                            });
                            if !ok {
                                match link.kind {
                                    CorrelationKind::Hsqc => return,
                                    CorrelationKind::Cosy => cv += 1,
                                    CorrelationKind::Hmbc => hv += 1,
                                }
                            }
                        }
                        let cand = (hv + cv, hv, cv);
                        if self.best.is_none_or(|b| cand < b) {
                            *self.best = Some(cand);
                        }
                        return;
                    }
                    let ac = &self.constraints.atom_constraints[idx];
                    let (_, val) = element_info(&ac.element).unwrap();
                    let need_h = ac
                        .carbon_multiplicity
                        .map(|m| m.h_count())
                        .or(ac.exact_h_count);
                    for v in 0..n {
                        if self.used[v] || self.gs.mol.atoms[v].element != ac.element {
                            continue;
                        }
                        if let Some(h) = need_h {
                            let hv = val - self.gs.mol.bond_order_sum(v);
                            if hv != h {
                                continue;
                            }
                        }
                        self.used[v] = true;
                        self.assign[idx] = v;
                        self.go(idx + 1);
                        self.used[v] = false;
                    }
                }
            }

            let mut ctx = BfCtx {
                gs,
                constraints,
                dist: &dist,
                used: &mut used,
                assign: &mut assign,
                best: &mut best,
            };
            ctx.go(0);
            best.map(|(_, hv, cv)| (hv, cv))
        };

        // Test C5H10O / CC(O)C1CC1 with relaxed budgets (1, 1) and verify exact brute-force
        // violation count parity for EVERY emitted molecule + reversal invariance.
        let (f, c_fwd, _) = constraints_from_smiles("CC(O)C1CC1");
        let mut c_rev = c_fwd.clone();
        c_rev.correlations.reverse();
        let cfg_11 = StructureGenConfig {
            max_hmbc_violations: 1,
            max_cosy_violations: 1,
            ..Default::default()
        };
        let r_fwd = generate_structures(&f, &c_fwd, &cfg_11).unwrap();
        let r_rev = generate_structures(&f, &c_rev, &cfg_11).unwrap();
        assert_eq!(r_fwd.status, SearchStatus::Exhaustive);
        assert_eq!(r_rev.status, SearchStatus::Exhaustive);
        assert_eq!(r_fwd.structures.len(), r_rev.structures.len());

        let mut target_seen = false;
        let target_key =
            arom_canonical_key_of_mol(&AnalytMol::from_smiles("CC(O)C1CC1").unwrap()).unwrap();
        for (gf, gr) in r_fwd.structures.iter().zip(r_rev.structures.iter()) {
            assert_eq!(gf.canonical_key, gr.canonical_key);
            assert_eq!(
                (gf.hmbc_violations, gf.cosy_violations, &gf.warnings),
                (gr.hmbc_violations, gr.cosy_violations, &gr.warnings),
                "reversal changed reported violations for {}",
                gf.smiles
            );
            let bf = bf_min_violations(gf, &c_fwd).expect("valid assignment must exist");
            assert_eq!(
                (gf.hmbc_violations, gf.cosy_violations),
                bf,
                "Stage 2 violation mismatch vs brute force on {} (got {:?}, expected {bf:?})",
                gf.smiles,
                (gf.hmbc_violations, gf.cosy_violations)
            );
            if gf.canonical_key == target_key {
                target_seen = true;
                assert_eq!((gf.hmbc_violations, gf.cosy_violations), (0, 0));
            }
        }
        assert!(target_seen, "CC(O)C1CC1 missing from C5H10O result");

        // Verify 3,4-dimethylpyridine (Cc1cnccc1C) and 2-pyridone (O=c1cccc[nH]1) report
        // (0, 0) violations for the true structure under default budgets (1, 0).
        let default_cfg = StructureGenConfig::default();
        for smi in ["Cc1cnccc1C", "O=c1cccc[nH]1"] {
            let (formula, c_f, _) = constraints_from_smiles(smi);
            let mut c_r = c_f.clone();
            c_r.correlations.reverse();
            let res_f = generate_structures(&formula, &c_f, &default_cfg).unwrap();
            let res_r = generate_structures(&formula, &c_r, &default_cfg).unwrap();
            let tkey = arom_canonical_key_of_mol(&AnalytMol::from_smiles(smi).unwrap()).unwrap();
            let hit_f = res_f
                .structures
                .iter()
                .find(|s| s.canonical_key == tkey)
                .unwrap_or_else(|| panic!("{smi} missing in forward run"));
            let hit_r = res_r
                .structures
                .iter()
                .find(|s| s.canonical_key == tkey)
                .unwrap_or_else(|| panic!("{smi} missing in reversed run"));
            assert_eq!(
                (hit_f.hmbc_violations, hit_f.cosy_violations),
                (0, 0),
                "{smi} forward reported nonzero violations"
            );
            assert_eq!(
                (hit_r.hmbc_violations, hit_r.cosy_violations),
                (0, 0),
                "{smi} reversed reported nonzero violations"
            );
        }
    }

    #[test]
    fn q3_strained_cage_filter_semantics() {
        // C4H6 has 9 molecules total; excluding unsaturated 3-rings (1-methylcyclopropene,
        // 3-methylcyclopropene) and edge-sharing fused 3-rings (bicyclo[1.1.0]butane)
        // keeps exactly 6 unstrained isomers and emits an explicit warning.
        let f = parse_molecular_formula("C4H6").unwrap();
        let cfg = StructureGenConfig {
            exclude_strained_cages: true,
            ..Default::default()
        };
        let res = generate_structures(&f, &StructureGenConstraints::default(), &cfg).unwrap();
        assert_eq!(res.status, SearchStatus::Exhaustive);
        assert_eq!(res.structures.len(), 6);
        assert!(res
            .warnings
            .iter()
            .any(|w| w.contains("exclude_strained_cages")));
        assert!(contains_smiles_isomer(&res, "C=CC=C"));
        assert!(contains_smiles_isomer(&res, "C1=CCC1"));
        assert!(contains_smiles_isomer(&res, "C=C1CC1"));
        assert!(contains_smiles_isomer(&res, "CCC#C"));
        assert!(contains_smiles_isomer(&res, "CC#CC"));
        assert!(contains_smiles_isomer(&res, "CC=C=C"));
        assert!(!contains_smiles_isomer(&res, "C1C2C1C2"));
        assert!(!contains_smiles_isomer(&res, "CC1=CC1"));
        assert!(!contains_smiles_isomer(&res, "C1=CC1C"));
    }

    #[test]
    fn q3_unsaturation_first_ordering_aromatics_and_aliphatics() {
        // Fast CI guard (< 10 s total in release) verifying the refined traversal ordering
        // retains aliphatics and common aromatics at default limits.
        let fast_panel = [
            ("menthol", "CC(C)C1CCC(C)CC1O"),
            ("camphor", "CC1(C)C2CCC1(C)C(=O)C2"),
            ("limonene", "CC1=CCC(C(=C)C)CC1"),
            ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
            ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ];
        let cfg = StructureGenConfig {
            max_exhaustive_heavy_atoms: None,
            max_candidates: 5_000,
            max_time_ms: Some(10_000),
            max_hmbc_violations: 1,
            max_cosy_violations: 0,
            exclude_strained_cages: false,
            ..Default::default()
        };
        for &(name, smi) in &fast_panel {
            let (formula, constraints, _) = constraints_from_smiles(smi);
            let res = generate_structures(&formula, &constraints, &cfg).unwrap();
            assert!(
                contains_smiles_isomer(&res, smi),
                "{name} missing at default limits (count={}, status={:?})",
                res.structures.len(),
                res.status
            );
        }
    }

    #[test]
    #[ignore = "slow 11-molecule Q3 benchmark sweep; run with -- --ignored --nocapture"]
    fn q3_11_molecule_benchmark_panel() {
        let panel = [
            ("vanillin", "COc1cc(C=O)ccc1O"),
            ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
            ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
            ("paracetamol", "CC(=O)Nc1ccc(O)cc1"),
            ("benzocaine", "CCOC(=O)c1ccc(N)cc1"),
            ("quinoline", "c1ccc2ncccc2c1"),
            ("azulene", "c1ccc2cccc2cc1"),
            ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
            ("menthol", "CC(C)C1CCC(C)CC1O"),
            ("camphor", "CC1(C)C2CCC1(C)C(=O)C2"),
            ("limonene", "CC1=CCC(C(=C)C)CC1"),
        ];
        println!("Q3_PANEL mode name found pos count status nodes elapsed_ms");
        for exclude_cages in [false, true] {
            let mode = if exclude_cages { "no_cages" } else { "default" };
            let cfg = StructureGenConfig {
                max_exhaustive_heavy_atoms: None,
                max_candidates: 5_000,
                max_time_ms: Some(30_000),
                max_hmbc_violations: 1,
                max_cosy_violations: 0,
                exclude_strained_cages: exclude_cages,
                ..Default::default()
            };
            let mut found_total = 0usize;
            for &(name, smi) in &panel {
                let (formula, constraints, _) = constraints_from_smiles(smi);
                let res = generate_structures(&formula, &constraints, &cfg).unwrap();
                let target_key =
                    arom_canonical_key_of_mol(&AnalytMol::from_smiles(smi).unwrap()).unwrap();
                let pos = res
                    .structures
                    .iter()
                    .position(|s| s.canonical_key == target_key)
                    .map(|i| i + 1);
                let found = pos.is_some();
                if found {
                    found_total += 1;
                }
                let pos_str = pos
                    .map(|p| format!("{p}/{}", res.structures.len()))
                    .unwrap_or_else(|| format!("-/{}", res.structures.len()));
                println!(
                    "Q3_PANEL {mode} {name} found={found} pos={pos_str} status={:?} nodes={} elapsed_ms={:.2}",
                    res.status,
                    res.nodes_explored,
                    res.elapsed_ms
                );
            }
            println!(
                "Q3_PANEL_SUMMARY {mode} found={found_total}/{}",
                panel.len()
            );
        }
    }
}
