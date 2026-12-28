//! Clean-room closed-loop `hypothesize -> simulate -> score -> suggest-2D-experiment`
//! small-molecule structure elucidation (CASE) engine (`T35.2`,
//! `docs/specs/29-agentic-structure-elucidation.md`).
//!
//! # Clean-Room Literature Provenance
//! - Elyashberg, M. E., Williams, A. J. & Blinov, K. A., *Contemporary Computer-Assisted
//!   Approaches to Molecular Structure Elucidation*, Royal Society of Chemistry, **2012**
//!   (candidate validation, forward spectral simulation, and residual ranking).
//! - Kuhn, H. W., *Nav. Res. Logist. Q.* **1955**, 2, 83–97; Munkres, J., *J. Soc. Ind.
//!   Appl. Math.* **1957**, 5, 32–38 (exact optimal linear assignment, delegated to
//!   [`crate::csp::hungarian_min_cost_assignment`]).
//! - Shannon, C. E., *Bell Syst. Tech. J.* **1948**, 27, 379–423; Lindley, D. V.,
//!   *Ann. Math. Stat.* **1956**, 27, 986–1005 (expected mutual information gain in bits
//!   for optimal 2D NMR experiment selection).
//! - Doddrell, D. M., Pegg, D. T. & Bendall, M. R., *J. Magn. Reson.* **1982**, 48, 323–327
//!   (DEPT-135 carbon multiplicity phase: `CH`/`CH3` positive, `CH2` negative, `C` absent).
//! - Huber, P. J., *Ann. Math. Stat.* **1964**, 35, 73–101 (robust bounded/capped loss terms
//!   for overlap, exchange broadening, and noisy peak evidence).
//! - Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q., *ICML* **2017** (temperature scaling
//!   and expected calibration error, ECE).
//! - Brier, G. W., *Mon. Weather Rev.* **1950**, 78, 1–3 (Brier proper scoring rule).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::chem_analyt::mass_props::{
    element_counts_of_mol, hill_formula, monoisotopic_mass, parse_formula_counts, rdbe_from_counts,
};
use crate::chem_analyt::nmr_predict::{
    predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPrediction, NmrPredictorMode,
    ShiftSource,
};
use crate::chem_analyt::{atomic_number, standard_valences, AnalytMol};
use crate::csp::hungarian_min_cost_assignment;

/// 2D and 1D experiment kinds handled by the closed-loop CASE engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ElucidationExperimentKind {
    H1,
    C13,
    Hsqc,
    Hmbc,
    Cosy,
    Noesy,
    Roesy,
}

impl ElucidationExperimentKind {
    /// Canonical uppercase label for reports and `EvidenceGraph` records.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::H1 => "1H",
            Self::C13 => "13C",
            Self::Hsqc => "HSQC",
            Self::Hmbc => "HMBC",
            Self::Cosy => "COSY",
            Self::Noesy => "NOESY",
            Self::Roesy => "ROESY",
        }
    }

    /// Standard 2D experiments evaluated by [`suggest_next_2d_experiments`].
    pub const ALL_2D: [Self; 5] = [Self::Hsqc, Self::Hmbc, Self::Cosy, Self::Noesy, Self::Roesy];

    /// Whether this experiment is homonuclear `1H-1H` (`COSY`, `NOESY`, `ROESY`).
    pub fn is_homonuclear_2d(&self) -> bool {
        matches!(self, Self::Cosy | Self::Noesy | Self::Roesy)
    }

    /// Whether this experiment is 2D.
    pub fn is_2d(&self) -> bool {
        !matches!(self, Self::H1 | Self::C13)
    }
}

impl fmt::Display for ElucidationExperimentKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured, fail-closed error returned by the elucidation engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ElucidationError {
    EmptySmiles,
    ParseError {
        smiles: String,
        message: String,
    },
    ValenceViolation {
        smiles: String,
        atom_index: usize,
        element: String,
        formal_charge: i8,
        bond_order_sum: u8,
        total_valence: u16,
        allowed_valences: Vec<u8>,
        reason: String,
    },
    InvalidRdbe {
        smiles: String,
        rdbe: f64,
        reason: String,
    },
    FormulaError {
        message: String,
    },
    FormulaMismatch {
        smiles: String,
        expected_formula: String,
        actual_formula: String,
    },
    ExactMassMismatch {
        smiles: String,
        expected_da: f64,
        actual_da: f64,
        tol_da: f64,
    },
    InvalidInput {
        message: String,
    },
    NumericalError {
        message: String,
    },
}

impl ElucidationError {
    /// Short machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::EmptySmiles => "EMPTY_SMILES",
            Self::ParseError { .. } => "SMILES_PARSE_ERROR",
            Self::ValenceViolation { .. } => "VALENCE_VIOLATION",
            Self::InvalidRdbe { .. } => "INVALID_RDBE",
            Self::FormulaError { .. } => "FORMULA_ERROR",
            Self::FormulaMismatch { .. } => "FORMULA_MISMATCH",
            Self::ExactMassMismatch { .. } => "EXACT_MASS_MISMATCH",
            Self::InvalidInput { .. } => "INVALID_INPUT",
            Self::NumericalError { .. } => "NUMERICAL_ERROR",
        }
    }
}

impl fmt::Display for ElucidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySmiles => f.write_str("candidate SMILES string is empty"),
            Self::ParseError { smiles, message } => {
                write!(f, "failed to parse candidate SMILES '{smiles}': {message}")
            }
            Self::ValenceViolation {
                smiles,
                atom_index,
                element,
                formal_charge,
                bond_order_sum,
                total_valence,
                allowed_valences,
                reason,
            } => write!(
                f,
                "invalid valence in '{smiles}' at atom {atom_index} ({element}, q={formal_charge:+}, bos={bond_order_sum}, total={total_valence}, allowed={allowed_valences:?}): {reason}"
            ),
            Self::InvalidRdbe {
                smiles,
                rdbe,
                reason,
            } => write!(f, "invalid RDBE ({rdbe:.3}) for '{smiles}': {reason}"),
            Self::FormulaError { message } => write!(f, "formula error: {message}"),
            Self::FormulaMismatch {
                smiles,
                expected_formula,
                actual_formula,
            } => write!(
                f,
                "formula mismatch for '{smiles}': expected {expected_formula}, got {actual_formula}"
            ),
            Self::ExactMassMismatch {
                smiles,
                expected_da,
                actual_da,
                tol_da,
            } => write!(
                f,
                "exact mass mismatch for '{smiles}': expected {expected_da:.5} Da ± {tol_da:.5}, got {actual_da:.5} Da"
            ),
            Self::InvalidInput { message } => write!(f, "invalid input: {message}"),
            Self::NumericalError { message } => write!(f, "numerical error: {message}"),
        }
    }
}

impl std::error::Error for ElucidationError {}

/// Optional molecular formula / exact-mass / neutrality constraints for candidate validation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateValidationSpec {
    pub expected_formula: Option<String>,
    pub expected_exact_mass_da: Option<f64>,
    pub exact_mass_tol_da: Option<f64>,
    pub require_neutral: bool,
}

/// Validated small-molecule candidate structure with canonical formula, exact mass, and RDBE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedCandidate {
    pub smiles: String,
    pub canonical_smiles: String,
    pub formula: String,
    pub element_counts: BTreeMap<String, usize>,
    pub net_charge: i32,
    pub exact_mass_da: f64,
    pub rdbe: f64,
    pub num_heavy_atoms: usize,
    pub num_bonds: usize,
    pub mol: AnalytMol,
}

/// Validate a candidate SMILES against standard valence, RDBE, formula, and exact-mass rules.
///
/// Reuses [`AnalytMol::from_smiles`] and [`crate::chem_analyt::mass_props`] directly without
/// duplicating SMILES or formula parsing. Standard pentavalent nitro groups (`R-N(=O)=O`,
/// `R ∈ {C, N, O, S}`) are normalized internally to charge-separated `R-[N+](=O)[O-]`.
/// Fails closed on other hypervalent neutral atoms (`C > 4`, `N > 3`, `O > 2`),
/// empty/malformed SMILES, invalid RDBE, and formula/mass mismatches.
pub fn validate_candidate_smiles(
    smiles: &str,
    spec: Option<&CandidateValidationSpec>,
) -> Result<ValidatedCandidate, ElucidationError> {
    let trimmed = smiles.trim();
    if trimmed.is_empty() {
        return Err(ElucidationError::EmptySmiles);
    }

    let mut mol =
        AnalytMol::from_smiles_raw(trimmed).map_err(|message| ElucidationError::ParseError {
            smiles: trimmed.to_string(),
            message,
        })?;

    if mol.atoms.is_empty() {
        return Err(ElucidationError::ParseError {
            smiles: trimmed.to_string(),
            message: "parsed molecule has zero atoms".to_string(),
        });
    }

    // Check bond structural integrity first.
    let n_atoms = mol.atoms.len();
    for (bi, b) in mol.bonds.iter().enumerate() {
        if b.a >= n_atoms || b.b >= n_atoms || b.a == b.b {
            return Err(ElucidationError::ParseError {
                smiles: trimmed.to_string(),
                message: format!("bond {bi} has invalid endpoints ({}, {})", b.a, b.b),
            });
        }
        if b.order == 0 || b.order > 3 {
            return Err(ElucidationError::ParseError {
                smiles: trimmed.to_string(),
                message: format!("bond {bi} has unsupported bond order {}", b.order),
            });
        }
    }

    // Normalize standard pentavalent nitro groups R-N(=O)=O to zwitterionic R-[N+](=O)[O-]
    // before valence checking, formula/RDBE derivation, canonicalization, and simulation.
    normalize_pentavalent_nitro(&mut mol);

    // Check per-atom element validity and standard valence (fail-closed on neutral hypervalence).
    let mut num_heavy_atoms = 0usize;
    for (idx, atom) in mol.atoms.iter().enumerate() {
        let z = atomic_number(&atom.element);
        if z == 0 {
            return Err(ElucidationError::ParseError {
                smiles: trimmed.to_string(),
                message: format!(
                    "atom {idx} has unknown or wildcard element '{}'",
                    atom.element
                ),
            });
        }
        if z != 1 {
            num_heavy_atoms += 1;
        }

        let bos = mol.bond_order_sum(idx);
        let ih = mol.implicit_h_count(idx);
        let total_val = u16::from(bos).saturating_add(u16::from(ih));
        let allowed = standard_valences(&atom.element, atom.formal_charge);

        // Explicit closed-shell neutral octet guards for organic C, N, O.
        if atom.formal_charge == 0 {
            let max_neutral = match atom.element.as_str() {
                "C" => Some(4u16),
                "N" => Some(3u16),
                "O" => Some(2u16),
                _ => None,
            };
            if let Some(max_v) = max_neutral {
                if u16::from(bos) > max_v || total_val > max_v {
                    return Err(ElucidationError::ValenceViolation {
                        smiles: trimmed.to_string(),
                        atom_index: idx,
                        element: atom.element.clone(),
                        formal_charge: atom.formal_charge,
                        bond_order_sum: bos,
                        total_valence: total_val,
                        allowed_valences: allowed.to_vec(),
                        reason: format!(
                            "neutral {} exceeds maximum standard valence {max_v}",
                            atom.element
                        ),
                    });
                }
            }
        }

        if !allowed.is_empty() && !allowed.iter().any(|&v| u16::from(v) == total_val) {
            return Err(ElucidationError::ValenceViolation {
                smiles: trimmed.to_string(),
                atom_index: idx,
                element: atom.element.clone(),
                formal_charge: atom.formal_charge,
                bond_order_sum: bos,
                total_valence: total_val,
                allowed_valences: allowed.to_vec(),
                reason: format!(
                    "total valence {total_val} is not in standard valences {allowed:?}"
                ),
            });
        }
    }

    let (element_counts, net_charge) = element_counts_of_mol(&mol);
    let formula = hill_formula(&element_counts);
    let exact_mass_da =
        monoisotopic_mass(&element_counts).ok_or_else(|| ElucidationError::FormulaError {
            message: format!("unable to compute monoisotopic mass for '{formula}'"),
        })?;
    if !exact_mass_da.is_finite() || exact_mass_da <= 0.0 {
        return Err(ElucidationError::FormulaError {
            message: format!("non-positive or non-finite monoisotopic mass for '{formula}'"),
        });
    }

    // `mass_props::rdbe_from_counts` ignores `net_charge`; adjust by +0.5 * charge
    // for closed-shell ions (e.g., quaternary ammonium C4H12N+ has RDBE = 0.0).
    let rdbe = rdbe_from_counts(&element_counts, net_charge) + 0.5 * f64::from(net_charge);
    if !rdbe.is_finite() || rdbe < -1e-9 {
        return Err(ElucidationError::InvalidRdbe {
            smiles: trimmed.to_string(),
            rdbe,
            reason: "RDBE must be finite and non-negative".to_string(),
        });
    }
    if net_charge == 0 && (rdbe - rdbe.round()).abs() > 1e-6 {
        return Err(ElucidationError::InvalidRdbe {
            smiles: trimmed.to_string(),
            rdbe,
            reason: "neutral closed-shell candidate must have integer RDBE".to_string(),
        });
    }

    if let Some(s) = spec {
        if s.require_neutral && net_charge != 0 {
            return Err(ElucidationError::InvalidInput {
                message: format!(
                    "candidate '{trimmed}' has net formal charge {net_charge:+} (neutral required)"
                ),
            });
        }
        if let Some(ref expected_raw) = s.expected_formula {
            let expected_counts = parse_formula_counts(expected_raw)
                .map_err(|message| ElucidationError::FormulaError { message })?;
            if expected_counts != element_counts {
                return Err(ElucidationError::FormulaMismatch {
                    smiles: trimmed.to_string(),
                    expected_formula: hill_formula(&expected_counts),
                    actual_formula: formula,
                });
            }
        }
        if let Some(expected_mass) = s.expected_exact_mass_da {
            if !expected_mass.is_finite() || expected_mass <= 0.0 {
                return Err(ElucidationError::InvalidInput {
                    message: format!("invalid expected_exact_mass_da: {expected_mass}"),
                });
            }
            let tol = s.exact_mass_tol_da.unwrap_or(0.005);
            if !tol.is_finite() || tol < 0.0 {
                return Err(ElucidationError::InvalidInput {
                    message: format!("invalid exact_mass_tol_da: {tol}"),
                });
            }
            if (exact_mass_da - expected_mass).abs() > tol {
                return Err(ElucidationError::ExactMassMismatch {
                    smiles: trimmed.to_string(),
                    expected_da: expected_mass,
                    actual_da: exact_mass_da,
                    tol_da: tol,
                });
            }
        }
    }

    let canonical_smiles = canonicalize_elucidation_smiles(&mol.to_smiles());
    let num_bonds = mol.bonds.len();
    Ok(ValidatedCandidate {
        smiles: trimmed.to_string(),
        canonical_smiles,
        formula,
        element_counts,
        net_charge,
        exact_mass_da,
        rdbe,
        num_heavy_atoms,
        num_bonds,
        mol,
    })
}

/// Produce an atom-order- and ring-direction-invariant canonical SMILES using
/// `chem_mol::smiles_inchi::write_canonical_smiles`, verifying that the result
/// round-trips through [`AnalytMol::from_smiles`]. Falls back to `raw_mol_smi`
/// only if `chem_mol` parsing or round-trip fails on an unsupported edge case.
pub(crate) fn canonicalize_elucidation_smiles(raw_mol_smi: &str) -> String {
    if let Ok(cm) = crate::chem_mol::parse_smiles(raw_mol_smi) {
        let can = crate::chem_mol::smiles_inchi::write_canonical_smiles(&cm);
        if !can.is_empty() && AnalytMol::from_smiles(&can).is_ok() {
            return can;
        }
    }
    raw_mol_smi.to_string()
}

/// Optional caller-supplied 3D through-space `H···H` contact for NOESY/ROESY simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThroughSpaceContact {
    /// Atom index (heavy parent or explicit H) in the parsed candidate [`AnalytMol`].
    pub atom_a: usize,
    /// Partner atom index (heavy parent or explicit H) in the parsed candidate [`AnalytMol`].
    pub atom_b: usize,
    /// Effective internuclear distance in Ångström (must be finite and `> 0`).
    pub distance_angstrom: f64,
}

/// Carbon multiplicity class from DEPT-135 or edited-HSQC experiments
/// (Doddrell, Pegg & Bendall, *J. Magn. Reson.* **1982**, 48, 323–327).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum CarbonType {
    C,
    CH,
    CH2,
    CH3,
}

impl CarbonType {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::C => "C",
            Self::CH => "CH",
            Self::CH2 => "CH2",
            Self::CH3 => "CH3",
        }
    }

    /// Strict case-insensitive parser accepting only `C`, `CH`, `CH2`, or `CH3`.
    pub fn parse(raw: &str) -> Result<Self, ElucidationError> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "C" => Ok(Self::C),
            "CH" => Ok(Self::CH),
            "CH2" => Ok(Self::CH2),
            "CH3" => Ok(Self::CH3),
            other => Err(ElucidationError::InvalidInput {
                message: format!("invalid carbon_type '{other}': expected one of C, CH, CH2, CH3"),
            }),
        }
    }
}

impl<'de> Deserialize<'de> for CarbonType {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        CarbonType::parse(&raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for CarbonType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical parsed representation of a `1H` NMR multiplet descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedMultiplicity {
    pub normalized: String,
    pub is_multiplet: bool,
    pub is_broad: bool,
    /// Splitting orders (`2` = doublet, `3` = triplet, `4` = quartet, ...); empty for `s`/`br`/`m`.
    pub orders: Vec<usize>,
}

/// Strictly parse an ACS/IUPAC-style `1H` multiplicity token (`s`, `d`, `t`, `q`, `quin`/`quint`/`p`,
/// `sext`/`sx`/`hex`/`hext`, `sept`/`sp`/`hept`, `oct`, `non`, compound `dd`/`dt`/`ddt`/etc.,
/// `br`/`br s`/`brs`/`br.s`/`br. s`/`brd`/`brt`/`brq`/`brm`, leading `app`/`ap`, or `m`).
/// Rejects empty or unrecognized strings with [`ElucidationError::InvalidInput`].
pub fn parse_h1_multiplicity(raw: &str) -> Result<ParsedMultiplicity, ElucidationError> {
    let mut norm = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if norm.is_empty() {
        return Err(ElucidationError::InvalidInput {
            message: "empty 1H multiplicity string".to_string(),
        });
    }
    // Strip optional leading apparent qualifier (`app `, `app. `, `ap `, `ap. `).
    for prefix in ["app. ", "app ", "ap. ", "ap "] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            norm = rest.trim().to_string();
            break;
        }
    }
    let (is_broad, body) = if norm == "br" || norm == "br." || norm == "broad" {
        return Ok(ParsedMultiplicity {
            normalized: "br".to_string(),
            is_multiplet: false,
            is_broad: true,
            orders: Vec::new(),
        });
    } else if let Some(rest) = norm
        .strip_prefix("br. ")
        .or_else(|| norm.strip_prefix("br."))
        .or_else(|| norm.strip_prefix("br "))
        .or_else(|| norm.strip_prefix("broad "))
    {
        (true, rest.trim())
    } else if let Some(rest) = match norm.as_str() {
        "brs" => Some("s"),
        "brd" => Some("d"),
        "brt" => Some("t"),
        "brq" => Some("q"),
        "brm" => Some("m"),
        _ => None,
    } {
        (true, rest)
    } else {
        (false, norm.as_str())
    };

    if body.is_empty() || body.contains(' ') {
        return Err(ElucidationError::InvalidInput {
            message: format!("invalid 1H multiplicity '{raw}'"),
        });
    }
    if body == "m" {
        return Ok(ParsedMultiplicity {
            normalized: if is_broad { "br m" } else { "m" }.to_string(),
            is_multiplet: true,
            is_broad,
            orders: Vec::new(),
        });
    }
    if body == "s" {
        return Ok(ParsedMultiplicity {
            normalized: if is_broad { "br s" } else { "s" }.to_string(),
            is_multiplet: false,
            is_broad,
            orders: Vec::new(),
        });
    }

    let mut orders = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("quintet") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("quint") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("quin") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("pentet") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("pent") {
            orders.push(5);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sext") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("hext") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("hex") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sept") {
            orders.push(7);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("hept") {
            orders.push(7);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("oct") {
            orders.push(8);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("non") {
            orders.push(9);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sx") {
            orders.push(6);
            rest = r;
        } else if let Some(r) = rest.strip_prefix("sp") {
            orders.push(7);
            rest = r;
        } else if let Some(r) = rest.strip_prefix('d') {
            orders.push(2);
            rest = r;
        } else if let Some(r) = rest.strip_prefix('t') {
            orders.push(3);
            rest = r;
        } else if let Some(r) = rest.strip_prefix('q') {
            orders.push(4);
            rest = r;
        } else if let Some(r) = rest.strip_prefix('p') {
            orders.push(5);
            rest = r;
        } else {
            return Err(ElucidationError::InvalidInput {
                message: format!(
                    "invalid 1H multiplicity '{raw}': unrecognized token near '{rest}'"
                ),
            });
        }
    }

    Ok(ParsedMultiplicity {
        normalized: if is_broad {
            format!("br {body}")
        } else {
            body.to_string()
        },
        is_multiplet: false,
        is_broad,
        orders,
    })
}

/// One simulated 1D NMR resonance peak.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedPeak1D {
    pub nucleus: NmrNucleus,
    pub shift_ppm: f64,
    pub sd_ppm: f64,
    pub nuclei_count: usize,
    pub atom_indices: Vec<usize>,
    pub group_label: String,
    pub multiplicity: String,
    pub source: ShiftSource,
    #[serde(default)]
    pub j_hz: Vec<f64>,
    #[serde(default)]
    pub broad: bool,
    #[serde(default)]
    pub carbon_type: Option<CarbonType>,
    /// True when this `CH2` signal sits on a diastereotopic carbon whose two geminal protons
    /// are symmetry-nonequivalent (chiral neighbor, stereogenic ring face, or rigid cage) and
    /// may resolve into two `1H` doublets with geminal `2J ~ 12–16 Hz`.
    #[serde(default)]
    pub diastereotopic: bool,
}

/// One simulated 2D NMR correlation cross-peak.
///
/// Homonuclear experiments (`COSY`, `NOESY`, `ROESY`) are emitted canonically in the upper
/// triangle (`f2_ppm >= f1_ppm`) to avoid double-counting symmetric spin pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedCrossPeak2D {
    pub experiment: ElucidationExperimentKind,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    pub f2_sd_ppm: f64,
    pub f1_sd_ppm: f64,
    /// Covalent bond separation (`Some(1)` HSQC, `Some(2|3)` HMBC, `Some(3)` COSY, `None` for 3D NOE).
    pub bond_distance: Option<usize>,
    /// Effective 3D distance in Ångström when derived from caller-supplied contacts.
    pub distance_angstrom: Option<f64>,
    pub relative_intensity: f64,
    pub f2_atom_indices: Vec<usize>,
    pub f1_atom_indices: Vec<usize>,
    pub label: String,
}

/// Configuration for forward 1D + 2D NMR spectral simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForwardSimulationConfig {
    pub solvent: Option<String>,
    pub predictor_mode: NmrPredictorMode,
    pub include_hmbc_2bond: bool,
    pub include_hmbc_3bond: bool,
    pub include_cosy_geminal: bool,
    /// Cutoff distance (Å) for caller-supplied 3D NOESY/ROESY contacts.
    pub noesy_cutoff_angstrom: f64,
    /// Fallback topological H–H bond cutoff (typically 4 or 5 bonds) when no 3D contacts are given.
    pub noesy_topological_max_bonds: usize,
}

impl Default for ForwardSimulationConfig {
    fn default() -> Self {
        Self {
            solvent: Some("CDCl3".to_string()),
            predictor_mode: NmrPredictorMode::Ensemble,
            include_hmbc_2bond: true,
            include_hmbc_3bond: true,
            include_cosy_geminal: false,
            noesy_cutoff_angstrom: 5.0,
            noesy_topological_max_bonds: 4,
        }
    }
}

/// Complete forward-simulated 1D and 2D NMR spectrum bundle for one validated candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulatedCandidateSpectra {
    pub smiles: String,
    pub canonical_smiles: String,
    pub formula: String,
    pub h1_peaks: Vec<SimulatedPeak1D>,
    pub c13_peaks: Vec<SimulatedPeak1D>,
    pub hsqc_peaks: Vec<SimulatedCrossPeak2D>,
    pub hmbc_peaks: Vec<SimulatedCrossPeak2D>,
    pub cosy_peaks: Vec<SimulatedCrossPeak2D>,
    pub noesy_peaks: Vec<SimulatedCrossPeak2D>,
    pub roesy_peaks: Vec<SimulatedCrossPeak2D>,
    /// True if NOESY/ROESY peaks came from caller-supplied 3D contacts rather than topological proxy.
    pub used_3d_contacts: bool,
}

impl SimulatedCandidateSpectra {
    /// Return simulated 2D cross-peaks for the requested 2D experiment.
    pub fn peaks_for_2d(&self, experiment: ElucidationExperimentKind) -> &[SimulatedCrossPeak2D] {
        match experiment {
            ElucidationExperimentKind::Hsqc => &self.hsqc_peaks,
            ElucidationExperimentKind::Hmbc => &self.hmbc_peaks,
            ElucidationExperimentKind::Cosy => &self.cosy_peaks,
            ElucidationExperimentKind::Noesy => &self.noesy_peaks,
            ElucidationExperimentKind::Roesy => &self.roesy_peaks,
            ElucidationExperimentKind::H1 | ElucidationExperimentKind::C13 => &[],
        }
    }
}

/// Forward-simulate `1H`, `13C`, `HSQC`, `HMBC`, `COSY`, `NOESY`, and `ROESY` spectra
/// for a validated candidate using existing `nmr_predict` models and exact graph distances.
pub fn simulate_candidate_spectra(
    candidate: &ValidatedCandidate,
    config: &ForwardSimulationConfig,
    through_space_contacts: Option<&[ThroughSpaceContact]>,
) -> Result<SimulatedCandidateSpectra, ElucidationError> {
    if !config.noesy_cutoff_angstrom.is_finite() || config.noesy_cutoff_angstrom <= 0.0 {
        return Err(ElucidationError::InvalidInput {
            message: format!(
                "noesy_cutoff_angstrom must be finite and > 0 (got {})",
                config.noesy_cutoff_angstrom
            ),
        });
    }

    let opts = NmrPredictOptions {
        mode: config.predictor_mode,
        custom_hose: None,
        custom_gnn: None,
    };
    let solvent = config.solvent.as_deref();
    let h1_pred = predict_nmr_with_options(&candidate.mol, NmrNucleus::H1, solvent, &opts);
    let c13_pred = predict_nmr_with_options(&candidate.mol, NmrNucleus::C13, solvent, &opts);

    let mut h1_peaks = prediction_to_peaks(&h1_pred, NmrNucleus::H1);
    let c13_peaks = prediction_to_peaks(&c13_pred, NmrNucleus::C13);

    let (parent_heavy, dist) = heavy_atom_shortest_paths(&candidate.mol);

    // Perceive diastereotopic CH2 geminal-proton nonequivalence via the graph symmetry engine
    // (skip the symmetry build when the molecule has no eligible CH2 signals).
    let has_ch2_candidate = h1_peaks.iter().any(|p| {
        !p.broad
            && p.group_label == "CH2"
            && p.nuclei_count >= 2
            && p.nuclei_count.is_multiple_of(2)
    });
    if has_ch2_candidate {
        if let Some(sym_map) = analyt_mol_to_chem_mol(&candidate.mol)
            .and_then(|cm| crate::chem_mol::symmetry::build_symmetry_constraint_map(&cm).ok())
        {
            for p in &mut h1_peaks {
                if !p.broad
                    && p.group_label == "CH2"
                    && p.nuclei_count >= 2
                    && p.nuclei_count.is_multiple_of(2)
                {
                    let heavies = map_to_heavy_indices(&p.atom_indices, &parent_heavy);
                    if heavies
                        .iter()
                        .any(|&ha| !sym_map.has_equivalent_geminal_protons(ha))
                    {
                        p.diastereotopic = true;
                    }
                }
            }
        }
    }

    // Map each predicted signal to its unique heavy-atom parent indices.
    let h_heavy_sets: Vec<Vec<usize>> = h1_peaks
        .iter()
        .map(|p| map_to_heavy_indices(&p.atom_indices, &parent_heavy))
        .collect();
    let c_heavy_sets: Vec<Vec<usize>> = c13_peaks
        .iter()
        .map(|p| map_to_heavy_indices(&p.atom_indices, &parent_heavy))
        .collect();

    let mut hsqc_peaks = Vec::new();
    let mut hmbc_peaks = Vec::new();

    for (hi, hp) in h1_peaks.iter().enumerate() {
        for (ci, cp) in c13_peaks.iter().enumerate() {
            let Some(d_heavy) = min_graph_distance(&h_heavy_sets[hi], &c_heavy_sets[ci], &dist)
            else {
                continue;
            };
            if d_heavy == 0 {
                // Verify directly bound to carbon (not OH/NH heteroatom sharing no carbon).
                let on_same_carbon = h_heavy_sets[hi].iter().any(|&ha| {
                    candidate
                        .mol
                        .atoms
                        .get(ha)
                        .is_some_and(|a| a.element == "C")
                        && c_heavy_sets[ci].contains(&ha)
                });
                if on_same_carbon {
                    hsqc_peaks.push(SimulatedCrossPeak2D {
                        experiment: ElucidationExperimentKind::Hsqc,
                        f2_ppm: hp.shift_ppm,
                        f1_ppm: cp.shift_ppm,
                        f2_sd_ppm: hp.sd_ppm.max(0.05),
                        f1_sd_ppm: cp.sd_ppm.max(0.5),
                        bond_distance: Some(1),
                        distance_angstrom: None,
                        relative_intensity: 1.0,
                        f2_atom_indices: hp.atom_indices.clone(),
                        f1_atom_indices: cp.atom_indices.clone(),
                        label: format!("{} -> {}", hp.group_label, cp.group_label),
                    });
                }
            } else if (d_heavy == 1 && config.include_hmbc_2bond)
                || (d_heavy == 2 && config.include_hmbc_3bond)
            {
                let bond_dist = d_heavy + 1;
                hmbc_peaks.push(SimulatedCrossPeak2D {
                    experiment: ElucidationExperimentKind::Hmbc,
                    f2_ppm: hp.shift_ppm,
                    f1_ppm: cp.shift_ppm,
                    f2_sd_ppm: hp.sd_ppm.max(0.05),
                    f1_sd_ppm: cp.sd_ppm.max(0.5),
                    bond_distance: Some(bond_dist),
                    distance_angstrom: None,
                    relative_intensity: if bond_dist == 3 { 1.0 } else { 0.8 },
                    f2_atom_indices: hp.atom_indices.clone(),
                    f1_atom_indices: cp.atom_indices.clone(),
                    label: format!("{}J {} -> {}", bond_dist, hp.group_label, cp.group_label),
                });
            }
        }
    }

    // COSY: canonical upper-triangle homonuclear pairs across distinct 1H signals.
    let mut cosy_peaks = Vec::new();
    for i in 0..h1_peaks.len() {
        for j in (i + 1)..h1_peaks.len() {
            let Some(d_heavy) = min_graph_distance(&h_heavy_sets[i], &h_heavy_sets[j], &dist)
            else {
                continue;
            };
            let emit = d_heavy == 1 || (config.include_cosy_geminal && d_heavy == 0);
            if !emit {
                continue;
            }
            let (p_hi, p_lo) = order_homonuclear_pair(&h1_peaks[i], &h1_peaks[j]);
            let bond_dist = d_heavy + 2;
            cosy_peaks.push(SimulatedCrossPeak2D {
                experiment: ElucidationExperimentKind::Cosy,
                f2_ppm: p_hi.shift_ppm,
                f1_ppm: p_lo.shift_ppm,
                f2_sd_ppm: p_hi.sd_ppm.max(0.05),
                f1_sd_ppm: p_lo.sd_ppm.max(0.05),
                bond_distance: Some(bond_dist),
                distance_angstrom: None,
                relative_intensity: 1.0,
                f2_atom_indices: p_hi.atom_indices.clone(),
                f1_atom_indices: p_lo.atom_indices.clone(),
                label: format!(
                    "{}J {} <-> {}",
                    bond_dist, p_hi.group_label, p_lo.group_label
                ),
            });
        }
    }

    // NOESY & ROESY: use caller-supplied 3D distances if available; otherwise topological proxy.
    let (mut noesy_peaks, mut roesy_peaks, used_3d_contacts) = if let Some(contacts) =
        through_space_contacts
    {
        for c in contacts {
            if !c.distance_angstrom.is_finite() || c.distance_angstrom <= 0.0 {
                return Err(ElucidationError::InvalidInput {
                    message: format!(
                        "through-space contact distance must be finite and > 0 (got {})",
                        c.distance_angstrom
                    ),
                });
            }
            if c.atom_a >= candidate.mol.atoms.len() || c.atom_b >= candidate.mol.atoms.len() {
                return Err(ElucidationError::InvalidInput {
                    message: format!(
                        "through-space contact atom index out of bounds ({}, {}) for {} atoms",
                        c.atom_a,
                        c.atom_b,
                        candidate.mol.atoms.len()
                    ),
                });
            }
        }
        // Build shortest effective distance per unique H-signal pair from supplied contacts.
        let mut pair_dist: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for c in contacts {
            if c.distance_angstrom > config.noesy_cutoff_angstrom {
                continue;
            }
            let ha = parent_heavy[c.atom_a];
            let hb = parent_heavy[c.atom_b];
            for (i, si) in h_heavy_sets.iter().enumerate() {
                if !si.contains(&ha) {
                    continue;
                }
                for (j, sj) in h_heavy_sets.iter().enumerate() {
                    if i == j || !sj.contains(&hb) {
                        continue;
                    }
                    let key = if i < j { (i, j) } else { (j, i) };
                    pair_dist
                        .entry(key)
                        .and_modify(|d| {
                            if c.distance_angstrom < *d {
                                *d = c.distance_angstrom;
                            }
                        })
                        .or_insert(c.distance_angstrom);
                }
            }
        }
        let mut noesy = Vec::with_capacity(pair_dist.len());
        let mut roesy = Vec::with_capacity(pair_dist.len());
        for ((i, j), r_ang) in pair_dist {
            let (p_hi, p_lo) = order_homonuclear_pair(&h1_peaks[i], &h1_peaks[j]);
            let rel = (2.5 / r_ang.max(1.5)).powi(6).clamp(0.01, 1.0);
            let lbl = format!(
                "{} <-> {} ({r_ang:.2} A)",
                p_hi.group_label, p_lo.group_label
            );
            noesy.push(SimulatedCrossPeak2D {
                experiment: ElucidationExperimentKind::Noesy,
                f2_ppm: p_hi.shift_ppm,
                f1_ppm: p_lo.shift_ppm,
                f2_sd_ppm: p_hi.sd_ppm.max(0.05),
                f1_sd_ppm: p_lo.sd_ppm.max(0.05),
                bond_distance: None,
                distance_angstrom: Some(r_ang),
                relative_intensity: rel,
                f2_atom_indices: p_hi.atom_indices.clone(),
                f1_atom_indices: p_lo.atom_indices.clone(),
                label: lbl.clone(),
            });
            roesy.push(SimulatedCrossPeak2D {
                experiment: ElucidationExperimentKind::Roesy,
                f2_ppm: p_hi.shift_ppm,
                f1_ppm: p_lo.shift_ppm,
                f2_sd_ppm: p_hi.sd_ppm.max(0.05),
                f1_sd_ppm: p_lo.sd_ppm.max(0.05),
                bond_distance: None,
                distance_angstrom: Some(r_ang),
                relative_intensity: rel,
                f2_atom_indices: p_hi.atom_indices.clone(),
                f1_atom_indices: p_lo.atom_indices.clone(),
                label: lbl,
            });
        }
        (noesy, roesy, true)
    } else {
        let mut noesy = Vec::new();
        let mut roesy = Vec::new();
        for i in 0..h1_peaks.len() {
            for j in (i + 1)..h1_peaks.len() {
                let Some(d_heavy) = min_graph_distance(&h_heavy_sets[i], &h_heavy_sets[j], &dist)
                else {
                    continue;
                };
                let total_bonds = d_heavy + 2;
                if total_bonds < 3 || total_bonds > config.noesy_topological_max_bonds {
                    continue;
                }
                let (p_hi, p_lo) = order_homonuclear_pair(&h1_peaks[i], &h1_peaks[j]);
                let rel = (1.0 / (total_bonds as f64 - 1.0).powi(2)).clamp(0.05, 1.0);
                let lbl = format!(
                    "{} <-> {} ({total_bonds}-bond proxy)",
                    p_hi.group_label, p_lo.group_label
                );
                noesy.push(SimulatedCrossPeak2D {
                    experiment: ElucidationExperimentKind::Noesy,
                    f2_ppm: p_hi.shift_ppm,
                    f1_ppm: p_lo.shift_ppm,
                    f2_sd_ppm: p_hi.sd_ppm.max(0.05),
                    f1_sd_ppm: p_lo.sd_ppm.max(0.05),
                    bond_distance: Some(total_bonds),
                    distance_angstrom: None,
                    relative_intensity: rel,
                    f2_atom_indices: p_hi.atom_indices.clone(),
                    f1_atom_indices: p_lo.atom_indices.clone(),
                    label: lbl.clone(),
                });
                roesy.push(SimulatedCrossPeak2D {
                    experiment: ElucidationExperimentKind::Roesy,
                    f2_ppm: p_hi.shift_ppm,
                    f1_ppm: p_lo.shift_ppm,
                    f2_sd_ppm: p_hi.sd_ppm.max(0.05),
                    f1_sd_ppm: p_lo.sd_ppm.max(0.05),
                    bond_distance: Some(total_bonds),
                    distance_angstrom: None,
                    relative_intensity: rel,
                    f2_atom_indices: p_hi.atom_indices.clone(),
                    f1_atom_indices: p_lo.atom_indices.clone(),
                    label: lbl,
                });
            }
        }
        (noesy, roesy, false)
    };

    sort_cross_peaks(&mut hsqc_peaks);
    sort_cross_peaks(&mut hmbc_peaks);
    sort_cross_peaks(&mut cosy_peaks);
    sort_cross_peaks(&mut noesy_peaks);
    sort_cross_peaks(&mut roesy_peaks);

    Ok(SimulatedCandidateSpectra {
        smiles: candidate.smiles.clone(),
        canonical_smiles: candidate.canonical_smiles.clone(),
        formula: candidate.formula.clone(),
        h1_peaks,
        c13_peaks,
        hsqc_peaks,
        hmbc_peaks,
        cosy_peaks,
        noesy_peaks,
        roesy_peaks,
        used_3d_contacts,
    })
}

/// One rich experimental `1H` NMR peak with optional integration, multiplicity, and `J` couplings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedH1Peak {
    pub shift_ppm: f64,
    #[serde(default)]
    pub integral: Option<f64>,
    #[serde(default)]
    pub multiplicity: Option<String>,
    #[serde(default)]
    pub j_hz: Option<Vec<f64>>,
}

/// One rich experimental `13C` NMR peak with optional DEPT/multiplicity carbon type.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedC13Peak {
    pub shift_ppm: f64,
    #[serde(default)]
    pub carbon_type: Option<CarbonType>,
}

/// Experimental 2D cross-peak `(f2_ppm, f1_ppm)` observed in a spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObservedCrossPeak2D {
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    #[serde(default)]
    pub carbon_type: Option<CarbonType>,
}

/// Collection of acquired experimental 1D/2D peak lists (`None` = not acquired).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ObservedSpectra {
    pub h1_ppm: Option<Vec<f64>>,
    pub c13_ppm: Option<Vec<f64>>,
    #[serde(default)]
    pub h1_peaks: Option<Vec<ObservedH1Peak>>,
    #[serde(default)]
    pub c13_peaks: Option<Vec<ObservedC13Peak>>,
    pub hsqc: Option<Vec<ObservedCrossPeak2D>>,
    pub hmbc: Option<Vec<ObservedCrossPeak2D>>,
    pub cosy: Option<Vec<ObservedCrossPeak2D>>,
    pub noesy: Option<Vec<ObservedCrossPeak2D>>,
    pub roesy: Option<Vec<ObservedCrossPeak2D>>,
}

impl ObservedSpectra {
    /// List of experiments for which observed peak lists were supplied.
    pub fn acquired_experiments(&self) -> Vec<ElucidationExperimentKind> {
        let mut out = Vec::new();
        if self.h1_ppm.is_some() || self.h1_peaks.is_some() {
            out.push(ElucidationExperimentKind::H1);
        }
        if self.c13_ppm.is_some() || self.c13_peaks.is_some() {
            out.push(ElucidationExperimentKind::C13);
        }
        if self.hsqc.is_some() {
            out.push(ElucidationExperimentKind::Hsqc);
        }
        if self.hmbc.is_some() {
            out.push(ElucidationExperimentKind::Hmbc);
        }
        if self.cosy.is_some() {
            out.push(ElucidationExperimentKind::Cosy);
        }
        if self.noesy.is_some() {
            out.push(ElucidationExperimentKind::Noesy);
        }
        if self.roesy.is_some() {
            out.push(ElucidationExperimentKind::Roesy);
        }
        out
    }

    /// Return `true` iff at least one 1D or 2D experiment contains at least one observed peak.
    pub fn has_usable_peaks(&self) -> bool {
        self.h1_ppm.as_ref().is_some_and(|v| !v.is_empty())
            || self.c13_ppm.as_ref().is_some_and(|v| !v.is_empty())
            || self.h1_peaks.as_ref().is_some_and(|v| !v.is_empty())
            || self.c13_peaks.as_ref().is_some_and(|v| !v.is_empty())
            || self.hsqc.as_ref().is_some_and(|v| !v.is_empty())
            || self.hmbc.as_ref().is_some_and(|v| !v.is_empty())
            || self.cosy.as_ref().is_some_and(|v| !v.is_empty())
            || self.noesy.as_ref().is_some_and(|v| !v.is_empty())
            || self.roesy.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// Return the observed 2D peak slice for `exp` if acquired.
    pub fn peaks_2d(&self, exp: ElucidationExperimentKind) -> Option<&[ObservedCrossPeak2D]> {
        match exp {
            ElucidationExperimentKind::Hsqc => self.hsqc.as_deref(),
            ElucidationExperimentKind::Hmbc => self.hmbc.as_deref(),
            ElucidationExperimentKind::Cosy => self.cosy.as_deref(),
            ElucidationExperimentKind::Noesy => self.noesy.as_deref(),
            ElucidationExperimentKind::Roesy => self.roesy.as_deref(),
            ElucidationExperimentKind::H1 | ElucidationExperimentKind::C13 => None,
        }
    }
}

/// Strictly validate all observed peak fields (fail closed with [`ElucidationError::InvalidInput`]).
pub fn validate_observed_spectra(observed: &ObservedSpectra) -> Result<(), ElucidationError> {
    if observed.h1_ppm.is_some() && observed.h1_peaks.is_some() {
        return Err(ElucidationError::InvalidInput {
            message: "supply either observed.h1_ppm or observed.h1_peaks, not both".to_string(),
        });
    }
    if observed.c13_ppm.is_some() && observed.c13_peaks.is_some() {
        return Err(ElucidationError::InvalidInput {
            message: "supply either observed.c13_ppm or observed.c13_peaks, not both".to_string(),
        });
    }
    if let Some(ref ps) = observed.h1_ppm {
        if ps.iter().any(|v| !v.is_finite()) {
            return Err(ElucidationError::InvalidInput {
                message: "observed.h1_ppm contains a non-finite shift".to_string(),
            });
        }
    }
    if let Some(ref ps) = observed.c13_ppm {
        if ps.iter().any(|v| !v.is_finite()) {
            return Err(ElucidationError::InvalidInput {
                message: "observed.c13_ppm contains a non-finite shift".to_string(),
            });
        }
    }
    if let Some(ref ps) = observed.h1_peaks {
        for (idx, p) in ps.iter().enumerate() {
            if !p.shift_ppm.is_finite() {
                return Err(ElucidationError::InvalidInput {
                    message: format!("observed.h1_peaks[{idx}].shift_ppm must be finite"),
                });
            }
            if let Some(integ) = p.integral {
                if !integ.is_finite() || integ <= 0.0 {
                    return Err(ElucidationError::InvalidInput {
                        message: format!(
                            "observed.h1_peaks[{idx}].integral must be finite and > 0 (got {integ})"
                        ),
                    });
                }
            }
            if let Some(ref mult) = p.multiplicity {
                parse_h1_multiplicity(mult)?;
            }
            if let Some(ref js) = p.j_hz {
                for (ji, &j) in js.iter().enumerate() {
                    if !j.is_finite() || j < 0.0 {
                        return Err(ElucidationError::InvalidInput {
                            message: format!(
                                "observed.h1_peaks[{idx}].j_hz[{ji}] must be finite and >= 0 (got {j})"
                            ),
                        });
                    }
                }
            }
        }
    }
    if let Some(ref ps) = observed.c13_peaks {
        for (idx, p) in ps.iter().enumerate() {
            if !p.shift_ppm.is_finite() {
                return Err(ElucidationError::InvalidInput {
                    message: format!("observed.c13_peaks[{idx}].shift_ppm must be finite"),
                });
            }
        }
    }
    for exp in ElucidationExperimentKind::ALL_2D {
        if let Some(ps) = observed.peaks_2d(exp) {
            for (idx, p) in ps.iter().enumerate() {
                if !p.f2_ppm.is_finite() || !p.f1_ppm.is_finite() {
                    return Err(ElucidationError::InvalidInput {
                        message: format!("observed {exp}[{idx}] contains non-finite f2_ppm/f1_ppm"),
                    });
                }
                if exp == ElucidationExperimentKind::Hsqc && p.carbon_type == Some(CarbonType::C) {
                    return Err(ElucidationError::InvalidInput {
                        message: format!(
                            "observed.hsqc[{idx}].carbon_type cannot be quaternary 'C' (HSQC requires a directly attached proton)"
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Exact global-minimum bipartite assignment result with dummy missing/spurious slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimalMatchResult {
    /// Matched `(pred_idx, obs_idx, match_cost)` triples.
    pub matched_pairs: Vec<(usize, usize, f64)>,
    /// Indices of unmatched predicted peaks.
    pub missing_pred_indices: Vec<usize>,
    /// Indices of unmatched observed peaks.
    pub spurious_obs_indices: Vec<usize>,
    /// Exact global minimum objective value including missing & spurious penalties.
    pub total_cost: f64,
}

/// Convert an [`AnalytMol`] into a [`crate::chem_mol::Molecule`] preserving exact `0..n` atom
/// indices for `build_symmetry_constraint_map`. Returns `None` for empty graphs or graphs larger
/// than [`crate::chem_mol::symmetry::MAX_SYMMETRY_ATOMS`].
fn analyt_mol_to_chem_mol(mol: &AnalytMol) -> Option<crate::chem_mol::Molecule> {
    if mol.atoms.is_empty() || mol.atoms.len() > crate::chem_mol::symmetry::MAX_SYMMETRY_ATOMS {
        return None;
    }
    let n = mol.atoms.len();
    let mut is_arom_atom = vec![false; n];
    for b in &mol.bonds {
        if b.aromatic {
            if b.a < n {
                is_arom_atom[b.a] = true;
            }
            if b.b < n {
                is_arom_atom[b.b] = true;
            }
        }
    }
    let mut cm = crate::chem_mol::Molecule::new();
    cm.atoms.reserve(n);
    for (i, a) in mol.atoms.iter().enumerate() {
        let mut ca = crate::chem_mol::Atom::new(&a.element);
        if let Some(iso) = a.isotope {
            ca.isotope = Some(iso);
        }
        ca.formal_charge = a.formal_charge;
        ca.explicit_hydrogens = Some(mol.implicit_h_count(i));
        ca.aromatic = is_arom_atom[i];
        ca.x = a.x;
        ca.y = a.y;
        cm.atoms.push(ca);
    }
    cm.bonds.reserve(mol.bonds.len());
    for b in &mol.bonds {
        if b.a >= n || b.b >= n || b.a == b.b {
            continue;
        }
        let kind = if b.aromatic {
            crate::chem_mol::BondKind::Aromatic
        } else {
            match b.order {
                2 => crate::chem_mol::BondKind::Double,
                3 => crate::chem_mol::BondKind::Triple,
                _ => crate::chem_mol::BondKind::Single,
            }
        };
        cm.bonds.push(crate::chem_mol::Bond::new(b.a, b.b, kind));
    }
    Some(cm)
}

/// Optimal assignment with explicit per-row missing penalties (reusing Kuhn–Munkres).
fn hungarian_optimal_match_per_row(
    cost_matrix: &[Vec<f64>],
    n_obs: usize,
    missing_penalties: &[f64],
    spurious_penalty: f64,
) -> Result<OptimalMatchResult, ElucidationError> {
    let n_pred = cost_matrix.len();
    if missing_penalties.len() != n_pred {
        return Err(ElucidationError::InvalidInput {
            message: format!(
                "missing_penalties length ({}) does not match row count ({n_pred})",
                missing_penalties.len()
            ),
        });
    }
    if !spurious_penalty.is_finite() || spurious_penalty < 0.0 {
        return Err(ElucidationError::InvalidInput {
            message: "spurious_penalty must be finite and >= 0".to_string(),
        });
    }
    if missing_penalties.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(ElucidationError::InvalidInput {
            message: "missing_penalties must be finite and >= 0".to_string(),
        });
    }
    if n_pred == 0 {
        return Ok(OptimalMatchResult {
            matched_pairs: Vec::new(),
            missing_pred_indices: Vec::new(),
            spurious_obs_indices: (0..n_obs).collect(),
            total_cost: (n_obs as f64) * spurious_penalty,
        });
    }
    if n_obs == 0 {
        return Ok(OptimalMatchResult {
            matched_pairs: Vec::new(),
            missing_pred_indices: (0..n_pred).collect(),
            spurious_obs_indices: Vec::new(),
            total_cost: missing_penalties.iter().sum(),
        });
    }
    for (i, row) in cost_matrix.iter().enumerate() {
        if row.len() != n_obs {
            return Err(ElucidationError::InvalidInput {
                message: format!(
                    "cost matrix row {i} has length {}, expected {n_obs}",
                    row.len()
                ),
            });
        }
        if row.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(ElucidationError::InvalidInput {
                message: format!("cost matrix row {i} contains non-finite or negative entry"),
            });
        }
    }

    let dim = n_pred + n_obs;
    let mut aug = vec![vec![0.0f64; dim]; dim];
    for (i, row) in cost_matrix.iter().enumerate() {
        aug[i][..n_obs].copy_from_slice(row);
        let mp = missing_penalties[i];
        for cell in &mut aug[i][n_obs..] {
            *cell = mp;
        }
    }
    for aug_row in &mut aug[n_pred..] {
        for cell in &mut aug_row[..n_obs] {
            *cell = spurious_penalty;
        }
    }

    let (row_to_col, total_cost) = hungarian_min_cost_assignment(&aug)
        .map_err(|message| ElucidationError::NumericalError { message })?;

    let mut matched_pairs = Vec::new();
    let mut missing_pred_indices = Vec::new();
    let mut obs_matched = vec![false; n_obs];

    for (i, &col) in row_to_col.iter().enumerate().take(n_pred) {
        if col < n_obs {
            matched_pairs.push((i, col, cost_matrix[i][col]));
            obs_matched[col] = true;
        } else {
            missing_pred_indices.push(i);
        }
    }

    let spurious_obs_indices: Vec<usize> = obs_matched
        .iter()
        .enumerate()
        .filter_map(|(j, &used)| (!used).then_some(j))
        .collect();

    Ok(OptimalMatchResult {
        matched_pairs,
        missing_pred_indices,
        spurious_obs_indices,
        total_cost,
    })
}

/// Solve the exact minimum-cost bipartite matching problem between `n_pred` predicted peaks
/// and `n_obs` observed peaks, allowing any predicted peak to remain unmatched at
/// `missing_penalty` and any observed peak to remain unmatched at `spurious_penalty`.
///
/// Reduces cleanly to an `(n_pred + n_obs) x (n_pred + n_obs)` assignment solved via
/// [`crate::csp::hungarian_min_cost_assignment`] (Kuhn 1955; Munkres 1957).
pub fn hungarian_optimal_match(
    cost_matrix: &[Vec<f64>],
    n_obs: usize,
    missing_penalty: f64,
    spurious_penalty: f64,
) -> Result<OptimalMatchResult, ElucidationError> {
    let n_pred = cost_matrix.len();
    if !missing_penalty.is_finite()
        || missing_penalty < 0.0
        || !spurious_penalty.is_finite()
        || spurious_penalty < 0.0
    {
        return Err(ElucidationError::InvalidInput {
            message: "missing_penalty and spurious_penalty must be finite and >= 0".to_string(),
        });
    }
    for (r, row) in cost_matrix.iter().enumerate() {
        if row.len() != n_obs {
            return Err(ElucidationError::InvalidInput {
                message: format!(
                    "cost_matrix row {r} length {} != n_obs ({n_obs})",
                    row.len()
                ),
            });
        }
        if row.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(ElucidationError::InvalidInput {
                message: format!("cost_matrix row {r} contains negative or non-finite entry"),
            });
        }
    }

    if n_pred == 0 {
        return Ok(OptimalMatchResult {
            matched_pairs: Vec::new(),
            missing_pred_indices: Vec::new(),
            spurious_obs_indices: (0..n_obs).collect(),
            total_cost: n_obs as f64 * spurious_penalty,
        });
    }
    if n_obs == 0 {
        return Ok(OptimalMatchResult {
            matched_pairs: Vec::new(),
            missing_pred_indices: (0..n_pred).collect(),
            spurious_obs_indices: Vec::new(),
            total_cost: n_pred as f64 * missing_penalty,
        });
    }

    let dim = n_pred + n_obs;
    let mut aug = vec![vec![0.0f64; dim]; dim];
    for (i, row) in cost_matrix.iter().enumerate() {
        aug[i][..n_obs].copy_from_slice(row);
        for cell in &mut aug[i][n_obs..] {
            *cell = missing_penalty;
        }
    }
    for aug_row in &mut aug[n_pred..] {
        for cell in &mut aug_row[..n_obs] {
            *cell = spurious_penalty;
        }
        // Dummy-to-dummy block stays 0.0.
    }

    let (row_to_col, total_cost) = hungarian_min_cost_assignment(&aug)
        .map_err(|message| ElucidationError::NumericalError { message })?;

    let mut matched_pairs = Vec::new();
    let mut missing_pred_indices = Vec::new();
    let mut obs_matched = vec![false; n_obs];

    for (i, &col) in row_to_col.iter().enumerate().take(n_pred) {
        if col < n_obs {
            matched_pairs.push((i, col, cost_matrix[i][col]));
            obs_matched[col] = true;
        } else {
            missing_pred_indices.push(i);
        }
    }

    let spurious_obs_indices: Vec<usize> = obs_matched
        .iter()
        .enumerate()
        .filter_map(|(j, &used)| (!used).then_some(j))
        .collect();

    Ok(OptimalMatchResult {
        matched_pairs,
        missing_pred_indices,
        spurious_obs_indices,
        total_cost,
    })
}

/// Per-peak residual record for a 1D spectrum match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeakResidual1D {
    pub pred_index: usize,
    pub obs_index: usize,
    pub group_label: String,
    pub pred_ppm: f64,
    pub obs_ppm: f64,
    pub error_ppm: f64,
    pub z_score: f64,
}

/// Per-peak residual record for a 2D cross-peak match.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeakResidual2D {
    pub pred_index: usize,
    pub obs_index: usize,
    pub label: String,
    pub pred_f2_ppm: f64,
    pub pred_f1_ppm: f64,
    pub obs_f2_ppm: f64,
    pub obs_f1_ppm: f64,
    pub error_f2_ppm: f64,
    pub error_f1_ppm: f64,
    pub z_distance: f64,
}

/// Scoring summary for one acquired experiment (1D or 2D).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentMatchScore {
    pub experiment: ElucidationExperimentKind,
    pub matched_count: usize,
    pub missing_count: usize,
    pub spurious_count: usize,
    pub mae_ppm: f64,
    pub rmsd_ppm: f64,
    pub max_error_ppm: f64,
    pub total_cost: f64,
    pub log_likelihood: f64,
    pub missing_pred_indices: Vec<usize>,
    pub spurious_obs_indices: Vec<usize>,
    pub residuals_1d: Vec<PeakResidual1D>,
    pub residuals_2d: Vec<PeakResidual2D>,
}

/// Dev-calibrated defaults fitted strictly on the 60% scaffold-split Dev-Fit subset of
/// `dev_unseen_v2.jsonl` (`n = 179` same-formula isomer pools, `45` omitted-truth pools;
/// acyclic molecules split by `inchikey14` hash; see `scripts/calibrate_elucidation_dev.py`).
pub const DEFAULT_CALIBRATED_BETA: f64 = 0.47;
pub const DEFAULT_WEIGHT_H1_INTEGRATION: f64 = 0.5;
pub const DEFAULT_WEIGHT_H1_MULTIPLICITY: f64 = 0.6;
pub const DEFAULT_WEIGHT_H1_J_COUPLING: f64 = 0.6;
pub const DEFAULT_WEIGHT_CARBON_TYPE: f64 = 0.7;
pub const DEFAULT_NOF_INTERCEPT: f64 = -3.0355;
pub const DEFAULT_NOF_W_SHIFT_COST_PER_PEAK: f64 = 1.7292;
pub const DEFAULT_NOF_W_UNEXPLAINED_FRAC: f64 = 0.4142;
pub const DEFAULT_NOF_W_MAX_PEAK_Z: f64 = 0.5504;
pub const DEFAULT_NOF_THRESHOLD: f64 = 0.5;

/// Explicit scope note reminding callers that candidate posteriors are normalized
/// strictly over the supplied pool (use `none_of_these_fit` for absolute fit).
pub const PROBABILITY_SCOPE_NOTE: &str =
    "Posterior probabilities are relative to the supplied candidate pool and sum to 1.0 across supplied candidates; use none_of_these_fit / none_of_these_fit_prob to assess absolute fit.";

fn default_weight_h1_integration() -> f64 {
    DEFAULT_WEIGHT_H1_INTEGRATION
}
fn default_weight_h1_multiplicity() -> f64 {
    DEFAULT_WEIGHT_H1_MULTIPLICITY
}
fn default_weight_h1_j_coupling() -> f64 {
    DEFAULT_WEIGHT_H1_J_COUPLING
}
fn default_weight_carbon_type() -> f64 {
    DEFAULT_WEIGHT_CARBON_TYPE
}
fn default_nof_intercept() -> f64 {
    DEFAULT_NOF_INTERCEPT
}
fn default_nof_w_shift_cost_per_peak() -> f64 {
    DEFAULT_NOF_W_SHIFT_COST_PER_PEAK
}
fn default_nof_w_unexplained_frac() -> f64 {
    DEFAULT_NOF_W_UNEXPLAINED_FRAC
}
fn default_nof_w_max_peak_z() -> f64 {
    DEFAULT_NOF_W_MAX_PEAK_Z
}
fn default_nof_threshold() -> f64 {
    DEFAULT_NOF_THRESHOLD
}

/// Overall CASE session verdict derived from absolute goodness-of-fit and pool separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ElucidationVerdict {
    Converged,
    #[default]
    RefineConnectivity,
    ScaffoldRestartRequired,
}

impl ElucidationVerdict {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::RefineConnectivity => "refine_connectivity",
            Self::ScaffoldRestartRequired => "scaffold_restart_required",
        }
    }
}

impl fmt::Display for ElucidationVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One reliability-diagram bin for calibration diagnostics (Guo et al., *ICML* **2017**).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub lo: f64,
    pub hi: f64,
    pub count: usize,
    pub mean_confidence: f64,
    pub empirical_accuracy: f64,
}

/// Brier proper scoring rule `mean((p_i - y_i)^2)` (Brier, *Mon. Weather Rev.* **1950**, 78, 1–3).
pub fn brier_score(probs: &[f64], labels: &[bool]) -> f64 {
    let n = probs.len().min(labels.len());
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = probs[..n]
        .iter()
        .zip(&labels[..n])
        .map(|(&p, &y)| {
            let yf = if y { 1.0 } else { 0.0 };
            (p - yf) * (p - yf)
        })
        .sum();
    sum / n as f64
}

/// Equal-width reliability-diagram bins over `[0, 1]` (Guo et al., *ICML* **2017**).
pub fn reliability_bins(probs: &[f64], labels: &[bool], n_bins: usize) -> Vec<ReliabilityBin> {
    let k = n_bins.max(1);
    let n = probs.len().min(labels.len());
    let mut bins = Vec::with_capacity(k);
    for b in 0..k {
        let lo = b as f64 / k as f64;
        let hi = (b + 1) as f64 / k as f64;
        let mut count = 0usize;
        let mut conf_sum = 0.0;
        let mut acc_sum = 0.0;
        for i in 0..n {
            let p = probs[i];
            let in_bin = (p >= lo && p < hi) || (b + 1 == k && (p - hi).abs() <= 1e-12);
            if in_bin {
                count += 1;
                conf_sum += p;
                if labels[i] {
                    acc_sum += 1.0;
                }
            }
        }
        let (mean_confidence, empirical_accuracy) = if count > 0 {
            (conf_sum / count as f64, acc_sum / count as f64)
        } else {
            (0.0, 0.0)
        };
        bins.push(ReliabilityBin {
            lo,
            hi,
            count,
            mean_confidence,
            empirical_accuracy,
        });
    }
    bins
}

/// Expected Calibration Error (ECE) over equal-width bins (Guo et al., *ICML* **2017**).
pub fn expected_calibration_error(probs: &[f64], labels: &[bool], n_bins: usize) -> f64 {
    let n = probs.len().min(labels.len());
    if n == 0 {
        return 0.0;
    }
    reliability_bins(probs, labels, n_bins)
        .into_iter()
        .filter(|b| b.count > 0)
        .map(|b| (b.count as f64 / n as f64) * (b.empirical_accuracy - b.mean_confidence).abs())
        .sum()
}

/// Per-evidence-type contribution record surfaced on [`ElucidationCandidateScore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceContribution {
    pub evidence_type: String,
    pub raw_cost: f64,
    pub weight: f64,
    pub weighted_cost: f64,
    pub log_likelihood_delta: f64,
    pub evaluated_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Parameters controlling peak matching tolerances, penalties, likelihood weights,
/// temperature scaling, and the pool-size-independent `"none of these fit"` detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoringConfig {
    pub min_sigma_h1_ppm: f64,
    pub min_sigma_c13_ppm: f64,
    pub missing_penalty_1d: f64,
    pub spurious_penalty_1d: f64,
    pub missing_penalty_2d: f64,
    pub spurious_penalty_2d: f64,
    pub weight_h1: f64,
    pub weight_c13: f64,
    pub weight_hsqc: f64,
    pub weight_hmbc: f64,
    pub weight_cosy: f64,
    pub weight_noesy: f64,
    pub weight_roesy: f64,
    /// Dev-calibrated soft weight for `1H` integration (`0.5`).
    #[serde(default = "default_weight_h1_integration")]
    pub weight_h1_integration: f64,
    /// Dev-calibrated soft weight for `1H` multiplicity (`0.6`).
    #[serde(default = "default_weight_h1_multiplicity")]
    pub weight_h1_multiplicity: f64,
    /// Dev-calibrated soft weight for `1H` `J` couplings (`0.6`).
    #[serde(default = "default_weight_h1_j_coupling")]
    pub weight_h1_j_coupling: f64,
    /// Dev-calibrated soft weight for DEPT/HSQC carbon type (`0.7`).
    #[serde(default = "default_weight_carbon_type")]
    pub weight_carbon_type: f64,
    /// Inverse temperature scaling log-likelihood before softmax posterior normalization
    /// (dev-calibrated default `0.47`; Guo et al., *ICML* **2017**).
    pub beta: f64,
    /// Monotone logistic intercept for `"none of these fit"` detection (fitted on Dev-Fit).
    #[serde(default = "default_nof_intercept")]
    pub nof_intercept: f64,
    /// Logistic weight on best candidate's per-peak 1D shift residual cost.
    #[serde(default = "default_nof_w_shift_cost_per_peak")]
    pub nof_w_shift_cost_per_peak: f64,
    /// Logistic weight on best candidate's unexplained missing/spurious peak fraction.
    #[serde(default = "default_nof_w_unexplained_frac")]
    pub nof_w_unexplained_frac: f64,
    /// Logistic weight on best candidate's worst matched 1D peak z-score (capped at `10.0`).
    #[serde(default = "default_nof_w_max_peak_z")]
    pub nof_w_max_peak_z: f64,
    /// Probability threshold for flagging `none_of_these_fit = true`.
    #[serde(default = "default_nof_threshold")]
    pub nof_threshold: f64,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            min_sigma_h1_ppm: 0.25,
            min_sigma_c13_ppm: 2.5,
            missing_penalty_1d: 4.0,
            spurious_penalty_1d: 4.0,
            missing_penalty_2d: 4.5,
            spurious_penalty_2d: 4.5,
            weight_h1: 1.0,
            weight_c13: 1.0,
            weight_hsqc: 1.0,
            weight_hmbc: 1.25,
            weight_cosy: 1.25,
            weight_noesy: 1.0,
            weight_roesy: 1.0,
            weight_h1_integration: DEFAULT_WEIGHT_H1_INTEGRATION,
            weight_h1_multiplicity: DEFAULT_WEIGHT_H1_MULTIPLICITY,
            weight_h1_j_coupling: DEFAULT_WEIGHT_H1_J_COUPLING,
            weight_carbon_type: DEFAULT_WEIGHT_CARBON_TYPE,
            beta: DEFAULT_CALIBRATED_BETA,
            nof_intercept: DEFAULT_NOF_INTERCEPT,
            nof_w_shift_cost_per_peak: DEFAULT_NOF_W_SHIFT_COST_PER_PEAK,
            nof_w_unexplained_frac: DEFAULT_NOF_W_UNEXPLAINED_FRAC,
            nof_w_max_peak_z: DEFAULT_NOF_W_MAX_PEAK_Z,
            nof_threshold: DEFAULT_NOF_THRESHOLD,
        }
    }
}

/// Complete scoring and provenance record for one elucidation candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElucidationCandidateScore {
    pub rank: usize,
    pub smiles: String,
    pub canonical_smiles: String,
    pub formula: String,
    pub exact_mass_da: f64,
    pub rdbe: f64,
    pub total_cost: f64,
    pub log_likelihood: f64,
    pub posterior_prob: f64,
    pub h1_mae_ppm: Option<f64>,
    pub h1_rmsd_ppm: Option<f64>,
    pub c13_mae_ppm: Option<f64>,
    pub c13_rmsd_ppm: Option<f64>,
    pub matched_peaks: usize,
    pub missing_peaks: usize,
    pub spurious_peaks: usize,
    pub experiment_scores: Vec<ExperimentMatchScore>,
    #[serde(default)]
    pub evidence_breakdown: Vec<EvidenceContribution>,
    pub simulated: SimulatedCandidateSpectra,
}

/// Score a single candidate's simulated spectra against all acquired observed spectra
/// using exact Hungarian assignment per experiment.
///
/// `posterior_prob` is initialized to `1.0` for single-candidate evaluation; call
/// [`normalize_candidate_posteriors`] or [`run_elucidation_loop`] to normalize across a pool.
pub fn score_candidate_against_experiment(
    candidate: &ValidatedCandidate,
    simulated: &SimulatedCandidateSpectra,
    observed: &ObservedSpectra,
    config: &ScoringConfig,
) -> Result<ElucidationCandidateScore, ElucidationError> {
    if !config.beta.is_finite() || config.beta <= 0.0 {
        return Err(ElucidationError::InvalidInput {
            message: format!("scoring beta must be finite and > 0 (got {})", config.beta),
        });
    }
    if !config.min_sigma_h1_ppm.is_finite()
        || config.min_sigma_h1_ppm <= 0.0
        || !config.min_sigma_c13_ppm.is_finite()
        || config.min_sigma_c13_ppm <= 0.0
    {
        return Err(ElucidationError::InvalidInput {
            message: "minimum sigma tolerances must be finite and > 0".to_string(),
        });
    }
    for (name, w) in [
        ("weight_h1_integration", config.weight_h1_integration),
        ("weight_h1_multiplicity", config.weight_h1_multiplicity),
        ("weight_h1_j_coupling", config.weight_h1_j_coupling),
        ("weight_carbon_type", config.weight_carbon_type),
    ] {
        if !w.is_finite() || w < 0.0 {
            return Err(ElucidationError::InvalidInput {
                message: format!("{name} must be finite and >= 0 (got {w})"),
            });
        }
    }
    validate_observed_spectra(observed)?;

    let mut experiment_scores = Vec::new();
    let mut evidence_breakdown = Vec::new();
    let mut total_cost = 0.0;
    let mut total_ll = 0.0;
    let mut matched_peaks = 0usize;
    let mut missing_peaks = 0usize;
    let mut spurious_peaks = 0usize;
    let mut h1_mae_ppm = None;
    let mut h1_rmsd_ppm = None;
    let mut c13_mae_ppm = None;
    let mut c13_rmsd_ppm = None;

    let h1_shift_vec: Option<Vec<f64>> = observed
        .h1_peaks
        .as_ref()
        .map(|ps| ps.iter().map(|p| p.shift_ppm).collect());
    let obs_h1_shifts = observed.h1_ppm.as_deref().or(h1_shift_vec.as_deref());
    let mut h1_match_score: Option<ExperimentMatchScore> = None;

    if let Some(obs_h1) = obs_h1_shifts {
        let sc = score_1d_experiment(
            ElucidationExperimentKind::H1,
            &simulated.h1_peaks,
            obs_h1,
            config.min_sigma_h1_ppm,
            config.missing_penalty_1d,
            config.spurious_penalty_1d,
            config.weight_h1,
        )?;
        h1_mae_ppm = (sc.matched_count > 0).then_some(sc.mae_ppm);
        h1_rmsd_ppm = (sc.matched_count > 0).then_some(sc.rmsd_ppm);
        let raw_cost = if config.weight_h1 > 0.0 {
            sc.total_cost / config.weight_h1
        } else {
            0.0
        };
        evidence_breakdown.push(EvidenceContribution {
            evidence_type: "h1_shift".to_string(),
            raw_cost,
            weight: config.weight_h1,
            weighted_cost: sc.total_cost,
            log_likelihood_delta: sc.log_likelihood,
            evaluated_count: sc.matched_count + sc.missing_count + sc.spurious_count,
            note: None,
        });
        total_cost += sc.total_cost;
        total_ll += sc.log_likelihood;
        matched_peaks += sc.matched_count;
        missing_peaks += sc.missing_count;
        spurious_peaks += sc.spurious_count;
        h1_match_score = Some(sc.clone());
        experiment_scores.push(sc);
    }

    let c13_shift_vec: Option<Vec<f64>> = observed
        .c13_peaks
        .as_ref()
        .map(|ps| ps.iter().map(|p| p.shift_ppm).collect());
    let obs_c13_shifts = observed.c13_ppm.as_deref().or(c13_shift_vec.as_deref());
    let mut c13_match_score: Option<ExperimentMatchScore> = None;

    if let Some(obs_c13) = obs_c13_shifts {
        let sc = score_1d_experiment(
            ElucidationExperimentKind::C13,
            &simulated.c13_peaks,
            obs_c13,
            config.min_sigma_c13_ppm,
            config.missing_penalty_1d,
            config.spurious_penalty_1d,
            config.weight_c13,
        )?;
        c13_mae_ppm = (sc.matched_count > 0).then_some(sc.mae_ppm);
        c13_rmsd_ppm = (sc.matched_count > 0).then_some(sc.rmsd_ppm);
        let raw_cost = if config.weight_c13 > 0.0 {
            sc.total_cost / config.weight_c13
        } else {
            0.0
        };
        evidence_breakdown.push(EvidenceContribution {
            evidence_type: "c13_shift".to_string(),
            raw_cost,
            weight: config.weight_c13,
            weighted_cost: sc.total_cost,
            log_likelihood_delta: sc.log_likelihood,
            evaluated_count: sc.matched_count + sc.missing_count + sc.spurious_count,
            note: None,
        });
        total_cost += sc.total_cost;
        total_ll += sc.log_likelihood;
        matched_peaks += sc.matched_count;
        missing_peaks += sc.missing_count;
        spurious_peaks += sc.spurious_count;
        c13_match_score = Some(sc.clone());
        experiment_scores.push(sc);
    }

    let mut hsqc_match_score: Option<ExperimentMatchScore> = None;
    for exp in ElucidationExperimentKind::ALL_2D {
        let Some(obs_2d) = observed.peaks_2d(exp) else {
            continue;
        };
        let weight = match exp {
            ElucidationExperimentKind::Hsqc => config.weight_hsqc,
            ElucidationExperimentKind::Hmbc => config.weight_hmbc,
            ElucidationExperimentKind::Cosy => config.weight_cosy,
            ElucidationExperimentKind::Noesy => config.weight_noesy,
            ElucidationExperimentKind::Roesy => config.weight_roesy,
            ElucidationExperimentKind::H1 | ElucidationExperimentKind::C13 => 0.0,
        };
        let sc = score_2d_experiment(
            exp,
            simulated.peaks_for_2d(exp),
            obs_2d,
            config.min_sigma_h1_ppm,
            config.min_sigma_c13_ppm,
            config.missing_penalty_2d,
            config.spurious_penalty_2d,
            weight,
        )?;
        let raw_cost = if weight > 0.0 {
            sc.total_cost / weight
        } else {
            0.0
        };
        evidence_breakdown.push(EvidenceContribution {
            evidence_type: exp.as_str().to_ascii_lowercase(),
            raw_cost,
            weight,
            weighted_cost: sc.total_cost,
            log_likelihood_delta: sc.log_likelihood,
            evaluated_count: sc.matched_count + sc.missing_count + sc.spurious_count,
            note: None,
        });
        total_cost += sc.total_cost;
        total_ll += sc.log_likelihood;
        matched_peaks += sc.matched_count;
        missing_peaks += sc.missing_count;
        spurious_peaks += sc.spurious_count;
        if exp == ElucidationExperimentKind::Hsqc {
            hsqc_match_score = Some(sc.clone());
        }
        experiment_scores.push(sc);
    }

    // Soft, bounded rich 1H evidence (integration, multiplicity, J couplings).
    if let (Some(ref obs_h1_peaks), Some(ref h1_sc)) = (&observed.h1_peaks, &h1_match_score) {
        if let Some(ev) = score_h1_integration_evidence(
            &simulated.h1_peaks,
            obs_h1_peaks,
            &h1_sc.residuals_1d,
            config.weight_h1_integration,
        ) {
            total_cost += ev.weighted_cost;
            total_ll += ev.log_likelihood_delta;
            evidence_breakdown.push(ev);
        }
        if let Some(ev) = score_h1_multiplicity_evidence(
            &simulated.h1_peaks,
            obs_h1_peaks,
            &h1_sc.residuals_1d,
            config.weight_h1_multiplicity,
        )? {
            total_cost += ev.weighted_cost;
            total_ll += ev.log_likelihood_delta;
            evidence_breakdown.push(ev);
        }
        if let Some(ev) = score_h1_j_coupling_evidence(
            &simulated.h1_peaks,
            obs_h1_peaks,
            &h1_sc.residuals_1d,
            config.weight_h1_j_coupling,
        )? {
            total_cost += ev.weighted_cost;
            total_ll += ev.log_likelihood_delta;
            evidence_breakdown.push(ev);
        }
    }

    // Anti-double-counted carbon_type evidence (c13_peaks DEPT takes precedence over HSQC).
    let has_c13_ctype = observed
        .c13_peaks
        .as_deref()
        .is_some_and(|ps| ps.iter().any(|p| p.carbon_type.is_some()));
    let has_hsqc_ctype = observed
        .hsqc
        .as_deref()
        .is_some_and(|ps| ps.iter().any(|p| p.carbon_type.is_some()));

    if has_c13_ctype {
        if let (Some(ref obs_c13_peaks), Some(ref c13_sc)) = (&observed.c13_peaks, &c13_match_score)
        {
            let note = has_hsqc_ctype.then(|| {
                "scored from c13_peaks (DEPT); skipped hsqc[*].carbon_type to avoid double-counting"
                    .to_string()
            });
            if let Some(ev) = score_c13_carbon_type_evidence(
                &simulated.c13_peaks,
                obs_c13_peaks,
                &c13_sc.residuals_1d,
                config.weight_carbon_type,
                note,
            ) {
                total_cost += ev.weighted_cost;
                total_ll += ev.log_likelihood_delta;
                evidence_breakdown.push(ev);
            }
        }
    } else if has_hsqc_ctype {
        if let (Some(ref obs_hsqc), Some(ref hsqc_sc)) = (&observed.hsqc, &hsqc_match_score) {
            if let Some(ev) = score_hsqc_carbon_type_evidence(
                &simulated.hsqc_peaks,
                &simulated.c13_peaks,
                obs_hsqc,
                &hsqc_sc.residuals_2d,
                config.weight_carbon_type,
            ) {
                total_cost += ev.weighted_cost;
                total_ll += ev.log_likelihood_delta;
                evidence_breakdown.push(ev);
            }
        }
    }

    Ok(ElucidationCandidateScore {
        rank: 1,
        // W2: emit canonical SMILES matching the dedup key so different input spellings
        // (e.g. COc1cccc2c1CC=C2 vs COc2cccc1C=CCc12) converge to the exact same output string.
        smiles: candidate.canonical_smiles.clone(),
        canonical_smiles: candidate.canonical_smiles.clone(),
        formula: candidate.formula.clone(),
        exact_mass_da: candidate.exact_mass_da,
        rdbe: candidate.rdbe,
        total_cost,
        log_likelihood: total_ll,
        posterior_prob: 1.0,
        h1_mae_ppm,
        h1_rmsd_ppm,
        c13_mae_ppm,
        c13_rmsd_ppm,
        matched_peaks,
        missing_peaks,
        spurious_peaks,
        experiment_scores,
        evidence_breakdown,
        simulated: simulated.clone(),
    })
}

/// Normalize candidate log-likelihoods into normalized posterior probabilities via
/// log-sum-exp stabilization (`sum(p_i) == 1.0 ± 1e-12`) and assign deterministic ranks.
pub fn normalize_candidate_posteriors(
    candidates: &mut [ElucidationCandidateScore],
    beta: f64,
) -> Result<(), ElucidationError> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(ElucidationError::InvalidInput {
            message: format!("beta must be finite and > 0 (got {beta})"),
        });
    }
    if candidates.is_empty() {
        return Ok(());
    }
    let mut max_scaled = f64::NEG_INFINITY;
    for c in candidates.iter() {
        if !c.log_likelihood.is_finite() {
            return Err(ElucidationError::NumericalError {
                message: format!("candidate '{}' has non-finite log_likelihood", c.smiles),
            });
        }
        let s = beta * c.log_likelihood;
        if s > max_scaled {
            max_scaled = s;
        }
    }
    let mut sum_exp = 0.0;
    for c in candidates.iter() {
        sum_exp += (beta * c.log_likelihood - max_scaled).exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(ElucidationError::NumericalError {
            message: "log-sum-exp denominator underflowed or became non-finite".to_string(),
        });
    }
    let log_z = max_scaled + sum_exp.ln();
    for c in candidates.iter_mut() {
        c.posterior_prob = (beta * c.log_likelihood - log_z).exp();
    }
    candidates.sort_by(|a, b| {
        b.posterior_prob
            .total_cmp(&a.posterior_prob)
            .then_with(|| a.total_cost.total_cmp(&b.total_cost))
            .then_with(|| a.canonical_smiles.cmp(&b.canonical_smiles))
    });
    for (idx, c) in candidates.iter_mut().enumerate() {
        c.rank = idx + 1;
    }
    Ok(())
}

/// One cross-peak that distinguishes two competing top-ranked candidate hypotheses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistinguishingPeakPair {
    pub experiment: ElucidationExperimentKind,
    pub candidate_a_smiles: String,
    pub candidate_b_smiles: String,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    /// Minimum normalized distance to any cross-peak in the opposing candidate.
    pub nearest_opposing_z: Option<f64>,
    pub present_in: String,
    pub absent_in: String,
    pub label: String,
}

/// Ranked 2D experiment recommendation scored by expected Shannon mutual information gain (bits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentSuggestion {
    pub experiment: ElucidationExperimentKind,
    pub information_gain_bits: f64,
    pub already_acquired: bool,
    pub pairwise_dissimilarity: f64,
    pub distinguishing_peak_pairs: Vec<DistinguishingPeakPair>,
    pub rationale: String,
}

/// Parameters controlling Shannon mutual-information 2D experiment selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestionConfig {
    /// Resolution tolerance for `1H` chemical shifts in ppm.
    pub tol_h1_ppm: f64,
    /// Resolution tolerance for `13C` chemical shifts in ppm.
    pub tol_c13_ppm: f64,
    /// Sharpness of the observation channel separating dissimilar peak sets.
    pub channel_gamma: f64,
    /// Number of top-ranked candidates included in the mutual-information calculation.
    pub top_k: usize,
    /// Maximum number of concrete distinguishing peak pairs recorded per experiment.
    pub max_distinguishing_pairs: usize,
}

impl Default for SuggestionConfig {
    fn default() -> Self {
        Self {
            tol_h1_ppm: 0.15,
            tol_c13_ppm: 2.0,
            channel_gamma: 6.0,
            top_k: 6,
            max_distinguishing_pairs: 8,
        }
    }
}

/// Rank unacquired 2D NMR experiments (`HSQC`, `HMBC`, `COSY`, `NOESY`, `ROESY`) by expected
/// Shannon mutual information gain `I(H; Y)` (bits) over the top competing hypotheses.
///
/// Already-acquired experiments and experiments whose simulated 2D peak sets are identical
/// across the top candidates strictly receive `information_gain_bits == 0.0`.
pub fn suggest_next_2d_experiments(
    ranked_candidates: &[ElucidationCandidateScore],
    acquired_experiments: &[ElucidationExperimentKind],
    config: &SuggestionConfig,
) -> Result<Vec<ExperimentSuggestion>, ElucidationError> {
    if !config.tol_h1_ppm.is_finite()
        || config.tol_h1_ppm <= 0.0
        || !config.tol_c13_ppm.is_finite()
        || config.tol_c13_ppm <= 0.0
        || !config.channel_gamma.is_finite()
        || config.channel_gamma <= 0.0
    {
        return Err(ElucidationError::InvalidInput {
            message: "suggestion tolerances and channel_gamma must be finite and > 0".to_string(),
        });
    }

    let acquired_set: BTreeSet<ElucidationExperimentKind> =
        acquired_experiments.iter().copied().collect();
    let k_n = ranked_candidates.len().min(config.top_k.max(2));
    let top = &ranked_candidates[..k_n];

    // Renormalize top-K posterior slice safely.
    let mut priors = Vec::with_capacity(k_n);
    if k_n > 0 {
        let sum_p: f64 = top.iter().map(|c| c.posterior_prob.max(0.0)).sum();
        if sum_p > 0.0 && sum_p.is_finite() {
            for c in top {
                priors.push(c.posterior_prob.max(0.0) / sum_p);
            }
        } else {
            priors.resize(k_n, 1.0 / k_n as f64);
        }
    }

    let mut suggestions = Vec::with_capacity(ElucidationExperimentKind::ALL_2D.len());
    for exp in ElucidationExperimentKind::ALL_2D {
        let already_acquired = acquired_set.contains(&exp);
        if already_acquired || k_n < 2 {
            let rationale = if already_acquired {
                format!("{exp} is already acquired (0.000 bits expected new information).")
            } else {
                format!("Fewer than two competing hypotheses remain for {exp} (0.000 bits).")
            };
            suggestions.push(ExperimentSuggestion {
                experiment: exp,
                information_gain_bits: 0.0,
                already_acquired,
                pairwise_dissimilarity: 0.0,
                distinguishing_peak_pairs: Vec::new(),
                rationale,
            });
            continue;
        }

        // Exact Hungarian peak-set similarity matrix K[i][j] in [0, 1].
        let mut sim = vec![vec![1.0f64; k_n]; k_n];
        let mut weighted_dissim = 0.0;
        let mut pair_weight_sum = 0.0;
        for i in 0..k_n {
            for j in (i + 1)..k_n {
                let s = peak_set_similarity_2d(
                    exp,
                    top[i].simulated.peaks_for_2d(exp),
                    top[j].simulated.peaks_for_2d(exp),
                    config.tol_h1_ppm,
                    config.tol_c13_ppm,
                )?;
                sim[i][j] = s;
                sim[j][i] = s;
                let w = priors[i] * priors[j];
                weighted_dissim += w * (1.0 - s);
                pair_weight_sum += w;
            }
        }
        let pairwise_dissimilarity = if pair_weight_sum > 0.0 {
            (weighted_dissim / pair_weight_sum).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let raw_ig_bits = shannon_mutual_info_from_similarity(&priors, &sim, config.channel_gamma);
        // Clamp negative zero and floating-point dust (< 1e-12) strictly to positive 0.0.
        let ig_bits = if !raw_ig_bits.is_finite() || raw_ig_bits < 1e-12 {
            0.0
        } else {
            raw_ig_bits
        };
        let distinguishing_peak_pairs = if ig_bits > 0.0 {
            collect_distinguishing_peaks(
                exp,
                top,
                config.tol_h1_ppm,
                config.tol_c13_ppm,
                config.max_distinguishing_pairs,
            )
        } else {
            Vec::new()
        };

        let rationale = if ig_bits == 0.0 {
            format!(
                "{exp} predicts indistinguishable cross-peak patterns across the top {k_n} candidates (0.000 bits)."
            )
        } else {
            format!(
                "{exp} yields {ig_bits:.3} bits expected Shannon mutual information across the top {k_n} candidates (weighted dissimilarity {pairwise_dissimilarity:.2}, {} distinguishing peaks).",
                distinguishing_peak_pairs.len()
            )
        };

        suggestions.push(ExperimentSuggestion {
            experiment: exp,
            information_gain_bits: ig_bits,
            already_acquired: false,
            pairwise_dissimilarity,
            distinguishing_peak_pairs,
            rationale,
        });
    }

    suggestions.sort_by(|a, b| {
        b.information_gain_bits
            .total_cmp(&a.information_gain_bits)
            .then_with(|| a.already_acquired.cmp(&b.already_acquired))
            .then_with(|| a.experiment.cmp(&b.experiment))
    });
    Ok(suggestions)
}

/// Record for a candidate rejected during validation in [`run_elucidation_loop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub smiles: String,
    pub error_code: String,
    pub reason: String,
}

/// Complete output of one closed-loop CASE iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElucidationSessionResult {
    pub ranked_candidates: Vec<ElucidationCandidateScore>,
    pub rejected_candidates: Vec<RejectedCandidate>,
    pub acquired_experiments: Vec<ElucidationExperimentKind>,
    pub suggestions: Vec<ExperimentSuggestion>,
    pub top_candidate_posterior: f64,
    pub posterior_entropy_bits: f64,
    pub is_degenerate: bool,
    #[serde(default)]
    pub none_of_these_fit: bool,
    #[serde(default)]
    pub none_of_these_fit_prob: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub none_of_these_fit_reason: Option<String>,
    #[serde(default)]
    pub probability_scope_note: String,
    #[serde(default)]
    pub verdict: ElucidationVerdict,
    pub summary_note: String,
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 40.0 {
        1.0
    } else if x <= -40.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Pool-size-independent `"none of these fit"` evaluation using only the top-ranked
/// candidate's absolute fit features (shift cost/peak, unexplained fraction, worst peak z).
fn evaluate_none_of_these_fit(
    top: Option<&ElucidationCandidateScore>,
    observed: &ObservedSpectra,
    cfg: &ScoringConfig,
) -> (bool, f64, Option<String>) {
    let Some(best) = top else {
        return (
            true,
            1.0,
            Some("No valid candidates remained after validation.".to_string()),
        );
    };
    let n_obs_h1 = observed
        .h1_ppm
        .as_ref()
        .map(Vec::len)
        .or_else(|| observed.h1_peaks.as_ref().map(Vec::len))
        .unwrap_or(0);
    let n_obs_c13 = observed
        .c13_ppm
        .as_ref()
        .map(Vec::len)
        .or_else(|| observed.c13_peaks.as_ref().map(Vec::len))
        .unwrap_or(0);
    let n_obs_2d: usize = ElucidationExperimentKind::ALL_2D
        .iter()
        .filter_map(|&e| observed.peaks_2d(e).map(|ps| ps.len()))
        .sum();
    if n_obs_h1 + n_obs_c13 + n_obs_2d == 0 {
        return (false, 0.0, None);
    }

    let shift_raw: f64 = best
        .evidence_breakdown
        .iter()
        .filter(|e| matches!(e.evidence_type.as_str(), "h1_shift" | "c13_shift"))
        .map(|e| e.raw_cost)
        .sum();
    let denom_shift = if n_obs_h1 + n_obs_c13 > 0 {
        (n_obs_h1 + n_obs_c13) as f64
    } else {
        n_obs_2d.max(1) as f64
    };
    let shift_cost_per_peak = if n_obs_h1 + n_obs_c13 > 0 {
        shift_raw / denom_shift
    } else {
        best.total_cost / denom_shift
    };
    let total_peaks = (best.matched_peaks + best.missing_peaks + best.spurious_peaks).max(1);
    let unexplained_frac = (best.missing_peaks + best.spurious_peaks) as f64 / total_peaks as f64;
    let mut max_z = 0.0f64;
    let mut matched_1d = 0usize;
    for es in &best.experiment_scores {
        for r in &es.residuals_1d {
            matched_1d += 1;
            max_z = max_z.max(r.z_score);
        }
        if es.experiment.is_2d() {
            for r in &es.residuals_2d {
                max_z = max_z.max(r.z_distance);
            }
        }
    }
    if matched_1d == 0 && (n_obs_h1 + n_obs_c13 > 0) && best.matched_peaks == 0 {
        max_z = cfg.missing_penalty_1d;
    }
    max_z = max_z.min(10.0);

    let logit = cfg.nof_intercept
        + cfg.nof_w_shift_cost_per_peak * shift_cost_per_peak
        + cfg.nof_w_unexplained_frac * unexplained_frac
        + cfg.nof_w_max_peak_z * max_z;
    let prob = sigmoid_f64(logit);
    let flagged = prob >= cfg.nof_threshold;
    let reason = flagged.then(|| {
        format!(
            "Best candidate {} fits poorly (p_none={prob:.3}, cost/peak={shift_cost_per_peak:.2}, unexplained={:.0}%, max_z={max_z:.2}); scaffold restart recommended.",
            best.canonical_smiles,
            unexplained_frac * 100.0
        )
    });
    (flagged, prob, reason)
}

/// Return `true` iff `observed` contains at least one usable 1D or 2D observed peak.
pub fn has_usable_observed_peaks(observed: &ObservedSpectra) -> bool {
    observed.has_usable_peaks()
}

/// Incremental, frame-sliceable elucidation loop session (U2) so desktop and WASM UIs
/// can score candidates progressively with a live progress bar and instant Cancel returning
/// partial ranked results.
#[derive(Clone)]
pub struct ElucidationLoopSession {
    candidate_smiles: Vec<String>,
    observed: ObservedSpectra,
    validation_spec: Option<CandidateValidationSpec>,
    sim_config: ForwardSimulationConfig,
    score_config: ScoringConfig,
    suggestion_config: SuggestionConfig,
    through_space_by_smiles: Option<BTreeMap<String, Vec<ThroughSpaceContact>>>,
    next_idx: usize,
    rejected_candidates: Vec<RejectedCandidate>,
    ranked_candidates: Vec<ElucidationCandidateScore>,
    seen_canonical: BTreeSet<String>,
}

impl std::fmt::Debug for ElucidationLoopSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElucidationLoopSession")
            .field("progress", &(self.next_idx, self.candidate_smiles.len()))
            .field("ranked", &self.ranked_candidates.len())
            .field("rejected", &self.rejected_candidates.len())
            .finish()
    }
}

impl ElucidationLoopSession {
    /// Initializes an incremental elucidation loop session after validating `observed`.
    pub fn new(
        candidate_smiles: &[String],
        observed: &ObservedSpectra,
        validation_spec: Option<&CandidateValidationSpec>,
        sim_config: &ForwardSimulationConfig,
        score_config: &ScoringConfig,
        suggestion_config: &SuggestionConfig,
        through_space_by_smiles: Option<&BTreeMap<String, Vec<ThroughSpaceContact>>>,
    ) -> Result<Self, ElucidationError> {
        validate_observed_spectra(observed)?;
        Ok(Self {
            candidate_smiles: candidate_smiles.to_vec(),
            observed: observed.clone(),
            validation_spec: validation_spec.cloned(),
            sim_config: sim_config.clone(),
            score_config: score_config.clone(),
            suggestion_config: suggestion_config.clone(),
            through_space_by_smiles: through_space_by_smiles.cloned(),
            next_idx: 0,
            rejected_candidates: Vec::new(),
            ranked_candidates: Vec::new(),
            seen_canonical: BTreeSet::new(),
        })
    }

    /// Returns `(candidates_processed, total_candidates, valid_ranked_so_far)`.
    pub fn progress(&self) -> (usize, usize, usize) {
        (
            self.next_idx,
            self.candidate_smiles.len(),
            self.ranked_candidates.len(),
        )
    }

    /// Scores up to `max_candidates_this_slice` candidates. Returns `true` when finished.
    pub fn step(&mut self, max_candidates_this_slice: usize) -> Result<bool, ElucidationError> {
        let mut ran = 0usize;
        while self.next_idx < self.candidate_smiles.len() && ran < max_candidates_this_slice {
            let raw = self.candidate_smiles[self.next_idx].clone();
            self.next_idx += 1;
            ran += 1;
            let validated = match validate_candidate_smiles(&raw, self.validation_spec.as_ref()) {
                Ok(v) => v,
                Err(e) => {
                    self.rejected_candidates.push(RejectedCandidate {
                        smiles: raw,
                        error_code: e.code().to_string(),
                        reason: e.to_string(),
                    });
                    continue;
                }
            };
            if !self
                .seen_canonical
                .insert(validated.canonical_smiles.clone())
            {
                continue;
            }
            let contacts = self.through_space_by_smiles.as_ref().and_then(|map| {
                map.get(raw.as_str())
                    .or_else(|| map.get(validated.canonical_smiles.as_str()))
                    .map(Vec::as_slice)
            });
            let simulated = simulate_candidate_spectra(&validated, &self.sim_config, contacts)?;
            let scored = score_candidate_against_experiment(
                &validated,
                &simulated,
                &self.observed,
                &self.score_config,
            )?;
            self.ranked_candidates.push(scored);
        }
        Ok(self.next_idx >= self.candidate_smiles.len())
    }

    /// Materializes normalized posteriors, next-2D suggestions, and summary over the
    /// candidates processed so far (safe to call mid-run for partial/cancelled results).
    pub fn finalize_snapshot(&self) -> Result<ElucidationSessionResult, ElucidationError> {
        finalize_elucidation_session(
            self.ranked_candidates.clone(),
            self.rejected_candidates.clone(),
            &self.observed,
            &self.score_config,
            &self.suggestion_config,
        )
    }

    /// Consumes the session and produces the final [`ElucidationSessionResult`].
    pub fn finish(self) -> Result<ElucidationSessionResult, ElucidationError> {
        finalize_elucidation_session(
            self.ranked_candidates,
            self.rejected_candidates,
            &self.observed,
            &self.score_config,
            &self.suggestion_config,
        )
    }
}

/// Run one full `validate -> simulate -> score -> rank -> suggest_next_2d_experiments` cycle.
pub fn run_elucidation_loop(
    candidate_smiles: &[String],
    observed: &ObservedSpectra,
    validation_spec: Option<&CandidateValidationSpec>,
    sim_config: &ForwardSimulationConfig,
    score_config: &ScoringConfig,
    suggestion_config: &SuggestionConfig,
    through_space_by_smiles: Option<&BTreeMap<String, Vec<ThroughSpaceContact>>>,
) -> Result<ElucidationSessionResult, ElucidationError> {
    let mut sess = ElucidationLoopSession::new(
        candidate_smiles,
        observed,
        validation_spec,
        sim_config,
        score_config,
        suggestion_config,
        through_space_by_smiles,
    )?;
    sess.step(usize::MAX)?;
    sess.finish()
}

fn finalize_elucidation_session(
    mut ranked_candidates: Vec<ElucidationCandidateScore>,
    rejected_candidates: Vec<RejectedCandidate>,
    observed: &ObservedSpectra,
    score_config: &ScoringConfig,
    suggestion_config: &SuggestionConfig,
) -> Result<ElucidationSessionResult, ElucidationError> {
    normalize_candidate_posteriors(&mut ranked_candidates, score_config.beta)?;
    let acquired_experiments = observed.acquired_experiments();
    let suggestions =
        suggest_next_2d_experiments(&ranked_candidates, &acquired_experiments, suggestion_config)?;

    let top_candidate_posterior = ranked_candidates
        .first()
        .map(|c| c.posterior_prob)
        .unwrap_or(0.0);
    let posterior_entropy_bits = shannon_entropy_bits(
        &ranked_candidates
            .iter()
            .map(|c| c.posterior_prob)
            .collect::<Vec<_>>(),
    );
    let is_degenerate = ranked_candidates.len() >= 2
        && (ranked_candidates[0].posterior_prob - ranked_candidates[1].posterior_prob) < 0.25;

    let mut summary_note = if let Some(top) = ranked_candidates.first() {
        if let Some(best_exp) = suggestions
            .iter()
            .find(|s| !s.already_acquired && s.information_gain_bits > 0.0)
        {
            format!(
                "Top candidate: {} (P={:.3}, H={:.3} bits); recommended next 2D experiment: {} ({:.3} bits)",
                top.canonical_smiles,
                top.posterior_prob,
                posterior_entropy_bits,
                best_exp.experiment,
                best_exp.information_gain_bits
            )
        } else {
            format!(
                "Top candidate: {} (P={:.3}, H={:.3} bits); no unacquired discriminating 2D experiment",
                top.canonical_smiles, top.posterior_prob, posterior_entropy_bits
            )
        }
    } else {
        format!(
            "No valid candidates remained ({} rejected).",
            rejected_candidates.len()
        )
    };
    if !ranked_candidates.is_empty() {
        if !rejected_candidates.is_empty() {
            summary_note.push_str(&format!(
                "; {} candidate(s) rejected during validation.",
                rejected_candidates.len()
            ));
        } else {
            summary_note.push('.');
        }
    }

    let usable_peaks = has_usable_observed_peaks(observed);
    let (none_of_these_fit, none_of_these_fit_prob, none_of_these_fit_reason) =
        evaluate_none_of_these_fit(ranked_candidates.first(), observed, score_config);
    let verdict = if ranked_candidates.is_empty() || none_of_these_fit {
        ElucidationVerdict::ScaffoldRestartRequired
    } else if !usable_peaks || ranked_candidates.len() == 1 {
        ElucidationVerdict::RefineConnectivity
    } else if top_candidate_posterior >= 0.75 && !is_degenerate {
        ElucidationVerdict::Converged
    } else {
        ElucidationVerdict::RefineConnectivity
    };
    let probability_scope_note = PROBABILITY_SCOPE_NOTE.to_string();

    if !usable_peaks && !ranked_candidates.is_empty() {
        summary_note.push_str(
            " No usable observed peaks supplied; cannot converge without spectral evidence.",
        );
    } else if ranked_candidates.len() == 1 && !none_of_these_fit {
        summary_note.push_str(
            " Single candidate scored with nothing to compare against; supply competing isomers or enable --expand-isomers.",
        );
    }

    if none_of_these_fit {
        if let Some(ref reason) = none_of_these_fit_reason {
            summary_note.push_str(&format!(" WARNING: {reason}"));
        }
    }

    Ok(ElucidationSessionResult {
        ranked_candidates,
        rejected_candidates,
        acquired_experiments,
        suggestions,
        top_candidate_posterior,
        posterior_entropy_bits,
        is_degenerate,
        none_of_these_fit,
        none_of_these_fit_prob,
        none_of_these_fit_reason,
        probability_scope_note,
        verdict,
        summary_note,
    })
}

// ============================================================================
// Internal helpers
// ============================================================================

/// Normalize standard pentavalent nitro groups (`R-N(=O)=O`, `R ∈ {C, N, O, S}`)
/// to charge-separated zwitterionic form (`R-[N+](=O)[O-]`) so valence checks,
/// canonicalization, formula/RDBE derivation, and forward simulation agree.
fn normalize_pentavalent_nitro(mol: &mut AnalytMol) {
    let adj = mol.adjacency();
    let mut updates: Vec<(usize, usize, usize)> = Vec::new();

    for (idx, atom) in mol.atoms.iter().enumerate() {
        if atom.element != "N" || atom.formal_charge != 0 || mol.implicit_h_count(idx) != 0 {
            continue;
        }
        if adj[idx].len() != 3 || mol.bond_order_sum(idx) != 5 {
            continue;
        }
        let mut double_ox: Vec<(usize, usize)> = Vec::new();
        let mut single_sub_count = 0usize;
        for &(nb, bi) in &adj[idx] {
            let bond = &mol.bonds[bi];
            let nb_atom = &mol.atoms[nb];
            if !bond.aromatic
                && bond.order == 2
                && nb_atom.element == "O"
                && nb_atom.formal_charge == 0
                && adj[nb].len() == 1
                && mol.implicit_h_count(nb) == 0
            {
                double_ox.push((nb, bi));
            } else if !bond.aromatic
                && bond.order == 1
                && matches!(nb_atom.element.as_str(), "C" | "N" | "O" | "S")
            {
                single_sub_count += 1;
            }
        }
        if double_ox.len() == 2 && single_sub_count == 1 {
            // Deterministically select one terminal oxygen to carry the negative charge.
            double_ox.sort_by_key(|&(o_idx, _)| (mol.atoms[o_idx].isotope, o_idx));
            let (o_neg_idx, o_neg_bi) = double_ox[0];
            updates.push((idx, o_neg_idx, o_neg_bi));
        }
    }

    for (n_idx, o_neg_idx, o_neg_bi) in updates {
        mol.atoms[n_idx].formal_charge = 1;
        mol.atoms[n_idx].implicit_h = Some(0);
        mol.atoms[o_neg_idx].formal_charge = -1;
        mol.atoms[o_neg_idx].implicit_h = Some(0);
        mol.bonds[o_neg_bi].order = 1;
        mol.bonds[o_neg_bi].aromatic = false;
    }
}

fn prediction_to_peaks(pred: &NmrPrediction, nucleus: NmrNucleus) -> Vec<SimulatedPeak1D> {
    let mut peaks: Vec<SimulatedPeak1D> = pred
        .signals
        .iter()
        .filter(|s| s.shift_ppm.is_finite())
        .map(|s| {
            let carbon_type = if nucleus == NmrNucleus::C13 {
                match s.group_label.as_str() {
                    "C" => Some(CarbonType::C),
                    "CH" => Some(CarbonType::CH),
                    "CH2" => Some(CarbonType::CH2),
                    "CH3" => Some(CarbonType::CH3),
                    _ => None,
                }
            } else {
                None
            };
            let j_hz = if nucleus == NmrNucleus::H1 && !s.broad {
                s.couplings.iter().map(|c| c.j_hz).collect()
            } else {
                Vec::new()
            };
            SimulatedPeak1D {
                nucleus,
                shift_ppm: s.shift_ppm,
                sd_ppm: if s.sd_ppm.is_finite() && s.sd_ppm > 0.0 {
                    s.sd_ppm
                } else if nucleus == NmrNucleus::H1 {
                    0.25
                } else {
                    2.5
                },
                nuclei_count: s.nuclei.max(1),
                atom_indices: s.atoms.clone(),
                group_label: s.group_label.clone(),
                multiplicity: s.multiplicity(),
                source: s.source,
                j_hz,
                broad: s.broad,
                carbon_type,
                diastereotopic: false,
            }
        })
        .collect();
    peaks.sort_by(|a, b| b.shift_ppm.total_cmp(&a.shift_ppm));
    peaks
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some(0.5 * (values[mid - 1] + values[mid]))
    }
}

/// Scale-invariant, overlap-tolerant, capped `1H` integration evidence (`<= 2.0` per peak).
fn score_h1_integration_evidence(
    pred: &[SimulatedPeak1D],
    obs: &[ObservedH1Peak],
    residuals: &[PeakResidual1D],
    weight: f64,
) -> Option<EvidenceContribution> {
    let matched_obs_with_int: BTreeSet<usize> = residuals
        .iter()
        .filter(|r| obs[r.obs_index].integral.is_some())
        .map(|r| r.pred_index)
        .collect();

    let mut match_counts = vec![0usize; pred.len()];
    for r in residuals {
        if r.pred_index < match_counts.len() {
            match_counts[r.pred_index] += 1;
        }
    }

    let mut ratios = Vec::new();
    let mut eval_pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut skipped_broad = 0usize;
    for r in residuals {
        let Some(integ) = obs[r.obs_index].integral else {
            continue;
        };
        if pred[r.pred_index].broad {
            skipped_broad += 1;
            continue;
        }
        let raw_n = pred[r.pred_index].nuclei_count.max(1);
        let sim_self = if pred[r.pred_index].diastereotopic && match_counts[r.pred_index] >= 2 {
            (raw_n / 2).max(1) as f64
        } else {
            raw_n as f64
        };
        ratios.push(integ / sim_self);
        eval_pairs.push((r.pred_index, r.obs_index, integ));
    }
    if eval_pairs.is_empty() {
        return (skipped_broad > 0).then(|| EvidenceContribution {
            evidence_type: "h1_integration".to_string(),
            raw_cost: 0.0,
            weight,
            weighted_cost: 0.0,
            log_likelihood_delta: 0.0,
            evaluated_count: 0,
            note: Some(format!(
                "skipped {skipped_broad} broad/exchangeable peak(s) from integration scaling"
            )),
        });
    }
    let scale = median_f64(&mut ratios)?;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }

    let mut raw_cost = 0.0;
    for &(pi, oi, obs_int) in &eval_pairs {
        let raw_n = pred[pi].nuclei_count.max(1);
        let sim_self = if pred[pi].diastereotopic && match_counts[pi] >= 2 {
            (raw_n / 2).max(1) as f64
        } else {
            raw_n as f64
        };
        let is_mult = obs[oi]
            .multiplicity
            .as_deref()
            .and_then(|m| parse_h1_multiplicity(m).ok())
            .is_some_and(|pm| pm.is_multiplet);
        let extra_overlap: f64 = pred
            .iter()
            .enumerate()
            .filter(|(p2, pp)| {
                *p2 != pi
                    && !pp.broad
                    && (pp.shift_ppm - pred[pi].shift_ppm).abs() <= 0.15
                    && (is_mult || !matched_obs_with_int.contains(p2))
            })
            .map(|(_, pp)| pp.nuclei_count.max(1) as f64)
            .sum();
        let n_obs = obs_int / scale;
        let n_best = n_obs.clamp(sim_self, sim_self + extra_overlap);
        let rel_err = (n_obs - n_best).abs() / n_best.max(1.0);
        raw_cost += ((rel_err / 0.25).powi(2)).min(2.0);
    }
    let weighted_cost = weight * raw_cost;
    let note = (skipped_broad > 0).then(|| {
        format!(
            "robust median scale={scale:.3}; skipped {skipped_broad} broad/exchangeable peak(s)"
        )
    });
    Some(EvidenceContribution {
        evidence_type: "h1_integration".to_string(),
        raw_cost,
        weight,
        weighted_cost,
        log_likelihood_delta: -weighted_cost,
        evaluated_count: eval_pairs.len(),
        note,
    })
}

fn splitting_order_diff_cost(obs_orders: &[usize], pred_orders: &[usize]) -> f64 {
    let mut a = obs_orders.to_vec();
    let mut b = pred_orders.to_vec();
    a.sort_unstable_by(|x, y| y.cmp(x));
    b.sort_unstable_by(|x, y| y.cmp(x));
    if a == b {
        return 0.0;
    }
    let shared = a.len().min(b.len());
    let mut cost = 0.0;
    for k in 0..shared {
        let diff = (a[k] as i64 - b[k] as i64).unsigned_abs() as f64;
        if diff > 0.0 {
            cost += 0.5 + 0.25 * diff;
        }
    }
    let extra = (a.len() as i64 - b.len() as i64).unsigned_abs() as f64;
    cost += extra;
    cost.min(1.5)
}

/// Soft, capped `1H` multiplicity evidence (`<= 1.5` per peak).
fn score_h1_multiplicity_evidence(
    pred: &[SimulatedPeak1D],
    obs: &[ObservedH1Peak],
    residuals: &[PeakResidual1D],
    weight: f64,
) -> Result<Option<EvidenceContribution>, ElucidationError> {
    let mut evaluated = 0usize;
    let mut raw_cost = 0.0;
    let mut skipped_m = 0usize;

    let mut match_counts = vec![0usize; pred.len()];
    for r in residuals {
        if r.pred_index < match_counts.len() {
            match_counts[r.pred_index] += 1;
        }
    }

    for r in residuals {
        let Some(ref obs_mult_str) = obs[r.obs_index].multiplicity else {
            continue;
        };
        let obs_m = parse_h1_multiplicity(obs_mult_str)?;
        let p = &pred[r.pred_index];
        let mut pred_m = parse_h1_multiplicity(&p.multiplicity).unwrap_or(ParsedMultiplicity {
            normalized: "m".to_string(),
            is_multiplet: true,
            is_broad: p.broad,
            orders: Vec::new(),
        });
        let split_diast = p.diastereotopic && match_counts[r.pred_index] >= 2;
        if split_diast && !p.broad {
            // A resolved diastereotopic CH2 proton gains a geminal doublet (2J_gem ~ 12.5 Hz).
            pred_m.is_multiplet = false;
            pred_m.orders.push(2);
        }
        evaluated += 1;

        if obs_m.is_multiplet {
            skipped_m += 1;
            continue;
        }
        if (obs_m.is_broad && p.broad) || (p.broad && obs_m.orders.is_empty()) {
            continue;
        }
        if obs_m.is_broad && !p.broad && obs_m.orders.is_empty() {
            raw_cost += 0.5;
            continue;
        }

        let mut obs_sorted = obs_m.orders.clone();
        let mut pred_sorted = pred_m.orders.clone();
        obs_sorted.sort_unstable_by(|x, y| y.cmp(x));
        pred_sorted.sort_unstable_by(|x, y| y.cmp(x));
        if obs_sorted == pred_sorted {
            continue;
        }

        // Partial credit when the only difference is an unresolved small coupling (< 2.5 Hz).
        let pred_resolved: Vec<usize> = pred_m
            .orders
            .iter()
            .enumerate()
            .filter_map(|(idx, &ord)| {
                let j = if split_diast && idx == pred_m.orders.len() - 1 {
                    12.5
                } else {
                    p.j_hz.get(idx).copied().unwrap_or(7.0)
                };
                (j >= 2.5).then_some(ord)
            })
            .collect();
        let mut pred_res_sorted = pred_resolved;
        pred_res_sorted.sort_unstable_by(|x, y| y.cmp(x));
        if obs_sorted == pred_res_sorted {
            raw_cost += 0.25;
            continue;
        }

        raw_cost += splitting_order_diff_cost(&obs_sorted, &pred_sorted);
    }

    if evaluated == 0 {
        return Ok(None);
    }
    let weighted_cost = weight * raw_cost;
    let note =
        (skipped_m > 0).then(|| format!("{skipped_m} unresolved 'm' peak(s) assigned 0.0 cost"));
    Ok(Some(EvidenceContribution {
        evidence_type: "h1_multiplicity".to_string(),
        raw_cost,
        weight,
        weighted_cost,
        log_likelihood_delta: -weighted_cost,
        evaluated_count: evaluated,
        note,
    }))
}

/// Exact Hungarian-matched, capped `1H` `J`-coupling evidence (`sigma_j = 1.5 Hz`, `<= 2.0` per peak).
fn score_h1_j_coupling_evidence(
    pred: &[SimulatedPeak1D],
    obs: &[ObservedH1Peak],
    residuals: &[PeakResidual1D],
    weight: f64,
) -> Result<Option<EvidenceContribution>, ElucidationError> {
    const SIGMA_J_HZ: f64 = 1.5;
    const SMALL_J_HZ: f64 = 2.2;

    let mut evaluated = 0usize;
    let mut raw_cost = 0.0;

    let mut match_counts = vec![0usize; pred.len()];
    for r in residuals {
        if r.pred_index < match_counts.len() {
            match_counts[r.pred_index] += 1;
        }
    }

    for r in residuals {
        let Some(ref obs_js) = obs[r.obs_index].j_hz else {
            continue;
        };
        if obs_js.is_empty() {
            continue;
        }
        evaluated += 1;
        let p = &pred[r.pred_index];
        let mut pred_j_buf;
        let pred_js: &[f64] = if p.diastereotopic && match_counts[r.pred_index] >= 2 && !p.broad {
            // Typical sp3 geminal 2J(H,H) ~ 12.5 Hz (Pretsch, Bühlmann & Badertscher 2009 §5.2).
            pred_j_buf = p.j_hz.clone();
            pred_j_buf.push(12.5);
            &pred_j_buf
        } else {
            &p.j_hz
        };
        let mut cost_mat = vec![vec![0.0f64; obs_js.len()]; pred_js.len()];
        for (i, &pj) in pred_js.iter().enumerate() {
            for (j, &oj) in obs_js.iter().enumerate() {
                cost_mat[i][j] = ((pj - oj) / SIGMA_J_HZ).powi(2).min(2.0);
            }
        }
        // Use small-J forgiveness (< 2.2 Hz -> 0.2) for unresolved missing/spurious couplings.
        let dim = pred_js.len() + obs_js.len();
        let mut peak_cost = if dim == 0 {
            0.0
        } else if pred_js.is_empty() {
            obs_js
                .iter()
                .map(|&oj| if oj < SMALL_J_HZ { 0.2 } else { 1.0 })
                .sum()
        } else {
            let mut aug = vec![vec![0.0f64; dim]; dim];
            for i in 0..pred_js.len() {
                aug[i][..obs_js.len()].copy_from_slice(&cost_mat[i]);
                let miss_pen = if pred_js[i] < SMALL_J_HZ { 0.2 } else { 1.0 };
                for cell in &mut aug[i][obs_js.len()..] {
                    *cell = miss_pen;
                }
            }
            for j in 0..obs_js.len() {
                let spur_pen = if obs_js[j] < SMALL_J_HZ { 0.2 } else { 1.0 };
                for aug_row in &mut aug[pred_js.len()..] {
                    aug_row[j] = spur_pen;
                }
            }
            let (_, total) = hungarian_min_cost_assignment(&aug)
                .map_err(|message| ElucidationError::NumericalError { message })?;
            total
        };
        if p.broad {
            peak_cost = peak_cost.min(1.0);
        }
        raw_cost += peak_cost.min(2.0);
    }

    if evaluated == 0 {
        return Ok(None);
    }
    let weighted_cost = weight * raw_cost;
    Ok(Some(EvidenceContribution {
        evidence_type: "h1_j_coupling".to_string(),
        raw_cost,
        weight,
        weighted_cost,
        log_likelihood_delta: -weighted_cost,
        evaluated_count: evaluated,
        note: None,
    }))
}

/// DEPT-135 phase-aware carbon-type mismatch penalty (Doddrell, Pegg & Bendall 1982).
fn carbon_type_mismatch_cost(pred: CarbonType, obs: CarbonType) -> f64 {
    if pred == obs {
        return 0.0;
    }
    match (pred, obs) {
        (CarbonType::CH, CarbonType::CH3) | (CarbonType::CH3, CarbonType::CH) => 0.8,
        (CarbonType::CH2, CarbonType::CH | CarbonType::CH3)
        | (CarbonType::CH | CarbonType::CH3, CarbonType::CH2) => 1.6,
        (CarbonType::C, _) | (_, CarbonType::C) => 1.8,
        (CarbonType::CH, CarbonType::CH)
        | (CarbonType::CH2, CarbonType::CH2)
        | (CarbonType::CH3, CarbonType::CH3) => 0.0,
    }
}

fn score_c13_carbon_type_evidence(
    pred: &[SimulatedPeak1D],
    obs: &[ObservedC13Peak],
    residuals: &[PeakResidual1D],
    weight: f64,
    note: Option<String>,
) -> Option<EvidenceContribution> {
    let mut evaluated = 0usize;
    let mut raw_cost = 0.0;
    for r in residuals {
        let Some(oct) = obs[r.obs_index].carbon_type else {
            continue;
        };
        let Some(pct) = pred[r.pred_index].carbon_type else {
            continue;
        };
        evaluated += 1;
        raw_cost += carbon_type_mismatch_cost(pct, oct);
    }
    if evaluated == 0 && note.is_none() {
        return None;
    }
    let weighted_cost = weight * raw_cost;
    Some(EvidenceContribution {
        evidence_type: "carbon_type".to_string(),
        raw_cost,
        weight,
        weighted_cost,
        log_likelihood_delta: -weighted_cost,
        evaluated_count: evaluated,
        note,
    })
}

fn score_hsqc_carbon_type_evidence(
    pred_hsqc: &[SimulatedCrossPeak2D],
    pred_c13: &[SimulatedPeak1D],
    obs_hsqc: &[ObservedCrossPeak2D],
    residuals: &[PeakResidual2D],
    weight: f64,
) -> Option<EvidenceContribution> {
    let mut evaluated = 0usize;
    let mut raw_cost = 0.0;
    for r in residuals {
        let Some(oct) = obs_hsqc[r.obs_index].carbon_type else {
            continue;
        };
        let f1_atoms = &pred_hsqc[r.pred_index].f1_atom_indices;
        let Some(pct) = pred_c13
            .iter()
            .find(|c| &c.atom_indices == f1_atoms)
            .and_then(|c| c.carbon_type)
        else {
            continue;
        };
        evaluated += 1;
        raw_cost += carbon_type_mismatch_cost(pct, oct);
    }
    if evaluated == 0 {
        return None;
    }
    let weighted_cost = weight * raw_cost;
    Some(EvidenceContribution {
        evidence_type: "carbon_type".to_string(),
        raw_cost,
        weight,
        weighted_cost,
        log_likelihood_delta: -weighted_cost,
        evaluated_count: evaluated,
        note: Some("scored from hsqc[*].carbon_type (edited HSQC)".to_string()),
    })
}

/// Build heavy-atom parent lookup (for explicit H atoms) and all-pairs heavy-atom BFS distances.
fn heavy_atom_shortest_paths(mol: &AnalytMol) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = mol.atoms.len();
    let adj = mol.adjacency();
    let is_h: Vec<bool> = mol
        .atoms
        .iter()
        .map(|a| atomic_number(&a.element) == 1)
        .collect();

    let mut parent_heavy: Vec<usize> = (0..n).collect();
    for i in 0..n {
        if is_h[i] {
            if let Some(&(nb, _)) = adj[i].iter().find(|&&(nb, _)| !is_h[nb]) {
                parent_heavy[i] = nb;
            }
        }
    }

    let mut dist = vec![vec![usize::MAX; n]; n];
    let mut q = VecDeque::new();
    for start in 0..n {
        if is_h[start] {
            continue;
        }
        dist[start][start] = 0;
        q.clear();
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            let d = dist[start][u];
            for &(v, _) in &adj[u] {
                if is_h[v] || dist[start][v] != usize::MAX {
                    continue;
                }
                dist[start][v] = d + 1;
                q.push_back(v);
            }
        }
    }
    (parent_heavy, dist)
}

fn map_to_heavy_indices(atoms: &[usize], parent_heavy: &[usize]) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for &idx in atoms {
        if let Some(&h) = parent_heavy.get(idx) {
            set.insert(h);
        }
    }
    set.into_iter().collect()
}

fn min_graph_distance(a: &[usize], b: &[usize], dist: &[Vec<usize>]) -> Option<usize> {
    let mut best = usize::MAX;
    for &u in a {
        for &v in b {
            let d = dist[u][v];
            if d < best {
                best = d;
            }
        }
    }
    (best != usize::MAX).then_some(best)
}

fn order_homonuclear_pair<'a>(
    a: &'a SimulatedPeak1D,
    b: &'a SimulatedPeak1D,
) -> (&'a SimulatedPeak1D, &'a SimulatedPeak1D) {
    if a.shift_ppm >= b.shift_ppm {
        (a, b)
    } else {
        (b, a)
    }
}

fn sort_cross_peaks(peaks: &mut [SimulatedCrossPeak2D]) {
    peaks.sort_by(|a, b| {
        b.f2_ppm
            .total_cmp(&a.f2_ppm)
            .then_with(|| b.f1_ppm.total_cmp(&a.f1_ppm))
            .then_with(|| a.label.cmp(&b.label))
    });
}

fn score_1d_experiment(
    experiment: ElucidationExperimentKind,
    pred: &[SimulatedPeak1D],
    obs: &[f64],
    min_sigma: f64,
    missing_penalty: f64,
    spurious_penalty: f64,
    weight: f64,
) -> Result<ExperimentMatchScore, ElucidationError> {
    if obs.iter().any(|v| !v.is_finite()) {
        return Err(ElucidationError::InvalidInput {
            message: format!("observed {experiment} spectrum contains non-finite ppm value"),
        });
    }

    // Typical diastereotopic CH2 geminal shift spread (Pretsch et al. 2009 §5.1).
    const DIAST_GEM_SPREAD_PPM: f64 = 0.35;
    const DIAST_MAX_WINDOW_PPM: f64 = 1.25;
    const DIAST_SPLIT_PRIOR: f64 = 0.50;
    const DIAST_DISTANT_COST: f64 = 1e6;

    // Build primary rows (0..pred.len()) plus optional diastereotopic CH2 partner slots for 1H.
    let mut cost: Vec<Vec<f64>> = Vec::with_capacity(pred.len());
    let mut missing_pens: Vec<f64> = Vec::with_capacity(pred.len());
    let mut row_to_pred: Vec<(usize, bool)> = Vec::with_capacity(pred.len());

    for (i, p) in pred.iter().enumerate() {
        let sigma = p.sd_ppm.max(min_sigma);
        let mut row = Vec::with_capacity(obs.len());
        for &o_ppm in obs {
            // Use 0.5 * z^2 in Hungarian assignment to match the Gaussian NLL term identically,
            // so outliers with 0.5 * z^2 > missing_penalty + spurious_penalty (e.g. exchangeable
            // OH/NH peaks with z > 4.0) stay cleanly unmatched instead of exploding in NLL.
            let z = (p.shift_ppm - o_ppm).abs() / sigma;
            row.push(0.5 * z * z);
        }
        cost.push(row);
        missing_pens.push(missing_penalty);
        row_to_pred.push((i, false));
    }

    if experiment == ElucidationExperimentKind::H1 {
        for (i, p) in pred.iter().enumerate() {
            if !p.diastereotopic {
                continue;
            }
            let sigma = p.sd_ppm.max(min_sigma);
            let sigma_diast = sigma.hypot(DIAST_GEM_SPREAD_PPM);
            let mut row = Vec::with_capacity(obs.len());
            for &o_ppm in obs {
                let d = (p.shift_ppm - o_ppm).abs();
                if d <= DIAST_MAX_WINDOW_PPM {
                    let z_d = d / sigma_diast;
                    row.push(0.5 * z_d * z_d + (sigma_diast / sigma).ln() + DIAST_SPLIT_PRIOR);
                } else {
                    row.push(DIAST_DISTANT_COST);
                }
            }
            cost.push(row);
            // Unresolved diastereotopic CH2 pays zero missing penalty when the partner slot is unused.
            missing_pens.push(0.0);
            row_to_pred.push((i, true));
        }
    }

    let matched_raw =
        hungarian_optimal_match_per_row(&cost, obs.len(), &missing_pens, spurious_penalty)?;

    // Canonicalize so a primary row for `pi` always activates before its partner row.
    let mut primary_match: Vec<Option<usize>> = vec![None; pred.len()];
    let mut partner_matches: Vec<(usize, usize)> = Vec::new();
    for &(ri, oi, _c) in &matched_raw.matched_pairs {
        let (pi, is_partner) = row_to_pred[ri];
        if !is_partner {
            primary_match[pi] = Some(oi);
        } else {
            partner_matches.push((pi, oi));
        }
    }
    let mut active_partners: Vec<(usize, usize)> = Vec::new();
    for (pi, oi) in partner_matches {
        if primary_match[pi].is_none() {
            primary_match[pi] = Some(oi);
        } else {
            active_partners.push((pi, oi));
        }
    }

    let mut residuals_1d = Vec::with_capacity(pred.len() + active_partners.len());
    let mut missing_pred_indices = Vec::new();
    let mut obs_matched = vec![false; obs.len()];
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let mut max_err = 0.0f64;
    let mut nll = 0.0;
    let mut adjusted_match_cost = 0.0;

    for (pi, p) in pred.iter().enumerate() {
        let Some(oi) = primary_match[pi] else {
            missing_pred_indices.push(pi);
            continue;
        };
        obs_matched[oi] = true;
        let err = p.shift_ppm - obs[oi];
        let ae = err.abs();
        sum_abs += ae;
        sum_sq += err * err;
        if ae > max_err {
            max_err = ae;
        }
        let sigma = p.sd_ppm.max(min_sigma);
        let z = ae / sigma;
        let half_z2 = 0.5 * z * z;
        adjusted_match_cost += half_z2;
        nll += half_z2 + (sigma / min_sigma).ln();
        residuals_1d.push(PeakResidual1D {
            pred_index: pi,
            obs_index: oi,
            group_label: p.group_label.clone(),
            pred_ppm: p.shift_ppm,
            obs_ppm: obs[oi],
            error_ppm: err,
            z_score: z,
        });
    }

    for (pi, oi) in active_partners {
        obs_matched[oi] = true;
        let p = &pred[pi];
        let err = p.shift_ppm - obs[oi];
        let ae = err.abs();
        sum_abs += ae;
        sum_sq += err * err;
        if ae > max_err {
            max_err = ae;
        }
        let sigma = p.sd_ppm.max(min_sigma);
        let sigma_diast = sigma.hypot(DIAST_GEM_SPREAD_PPM);
        let z_d = ae / sigma_diast;
        let half_zd2 = 0.5 * z_d * z_d;
        adjusted_match_cost += half_zd2 + (sigma_diast / sigma).ln() + DIAST_SPLIT_PRIOR;
        nll += half_zd2 + (sigma_diast / min_sigma).ln() + DIAST_SPLIT_PRIOR;
        residuals_1d.push(PeakResidual1D {
            pred_index: pi,
            obs_index: oi,
            group_label: p.group_label.clone(),
            pred_ppm: p.shift_ppm,
            obs_ppm: obs[oi],
            error_ppm: err,
            z_score: z_d,
        });
    }

    // Overlap-aware post-Hungarian penalty adjustment (smooth, bounded, zero-tuning physics).
    let spurious_obs_indices = matched_raw.spurious_obs_indices;
    if experiment == ElucidationExperimentKind::C13 {
        const C13_OVERLAP_PRIOR: f64 = 1.0;
        const C13_OVERLAP_SIGMA: f64 = 1.5;
        const C13_OVERLAP_WINDOW: f64 = 3.0;
        for &pi in &missing_pred_indices {
            let p_ppm = pred[pi].shift_ppm;
            let best_d = obs
                .iter()
                .map(|&o| (p_ppm - o).abs())
                .fold(f64::INFINITY, f64::min);
            let pen = if best_d <= C13_OVERLAP_WINDOW {
                missing_penalty.min(C13_OVERLAP_PRIOR + 0.5 * (best_d / C13_OVERLAP_SIGMA).powi(2))
            } else {
                missing_penalty
            };
            adjusted_match_cost += pen;
            nll += pen;
        }
        // Tolerance for extra 13C peaks near multi-carbon (nuclei_count >= 2) signals:
        // truly equivalent carbons cannot split into two 13C lines, so this bounded penalty
        // absorbs minor prediction, conformational, or impurity/near-coincidence discrepancies
        // rather than physical splitting. Assign (obs, pred) pairs globally sorted by
        // (distance, obs_ppm, pred_ppm) so scores are strictly independent of input peak order.
        let mut pairs: Vec<(f64, f64, f64, usize, usize)> = Vec::new();
        for (pos, &oi) in spurious_obs_indices.iter().enumerate() {
            let o_ppm = obs[oi];
            for (pi, p) in pred.iter().enumerate() {
                if p.nuclei_count < 2 {
                    continue;
                }
                let d = (p.shift_ppm - o_ppm).abs();
                if d <= C13_OVERLAP_WINDOW {
                    pairs.push((d, o_ppm, p.shift_ppm, pos, pi));
                }
            }
        }
        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
        });
        let mut used_extra = vec![0usize; pred.len()];
        let mut spur_assigned = vec![false; spurious_obs_indices.len()];
        for (d, _, _, pos, pi) in pairs {
            if spur_assigned[pos] || used_extra[pi] >= pred[pi].nuclei_count.saturating_sub(1) {
                continue;
            }
            spur_assigned[pos] = true;
            used_extra[pi] += 1;
            let pen =
                spurious_penalty.min(C13_OVERLAP_PRIOR + 0.5 * (d / C13_OVERLAP_SIGMA).powi(2));
            adjusted_match_cost += pen;
            nll += pen;
        }
        for &used in &spur_assigned {
            if !used {
                adjusted_match_cost += spurious_penalty;
                nll += spurious_penalty;
            }
        }
    } else if experiment == ElucidationExperimentKind::H1 {
        const H1_OVERLAP_PRIOR: f64 = 1.5;
        const H1_OVERLAP_SIGMA: f64 = 0.25;
        const H1_OVERLAP_WINDOW: f64 = 0.50;
        for &pi in &missing_pred_indices {
            let p_ppm = pred[pi].shift_ppm;
            let best_d = obs
                .iter()
                .enumerate()
                .filter(|&(j, _)| obs_matched[j])
                .map(|(_, &o)| (p_ppm - o).abs())
                .fold(f64::INFINITY, f64::min);
            let pen = if best_d <= H1_OVERLAP_WINDOW {
                missing_penalty.min(H1_OVERLAP_PRIOR + 0.5 * (best_d / H1_OVERLAP_SIGMA).powi(2))
            } else {
                missing_penalty
            };
            adjusted_match_cost += pen;
            nll += pen;
        }
        let spur_cost = spurious_obs_indices.len() as f64 * spurious_penalty;
        adjusted_match_cost += spur_cost;
        nll += spur_cost;
    } else {
        let rem = missing_pred_indices.len() as f64 * missing_penalty
            + spurious_obs_indices.len() as f64 * spurious_penalty;
        adjusted_match_cost += rem;
        nll += rem;
    }

    let mc = residuals_1d.len();
    let mae = if mc > 0 { sum_abs / mc as f64 } else { 0.0 };
    let rmsd = if mc > 0 {
        (sum_sq / mc as f64).sqrt()
    } else {
        0.0
    };

    Ok(ExperimentMatchScore {
        experiment,
        matched_count: mc,
        missing_count: missing_pred_indices.len(),
        spurious_count: spurious_obs_indices.len(),
        mae_ppm: mae,
        rmsd_ppm: rmsd,
        max_error_ppm: max_err,
        total_cost: weight * adjusted_match_cost,
        log_likelihood: -weight * nll,
        missing_pred_indices,
        spurious_obs_indices,
        residuals_1d,
        residuals_2d: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn score_2d_experiment(
    experiment: ElucidationExperimentKind,
    pred: &[SimulatedCrossPeak2D],
    obs: &[ObservedCrossPeak2D],
    min_sigma_h1: f64,
    min_sigma_f1_c13: f64,
    missing_penalty: f64,
    spurious_penalty: f64,
    weight: f64,
) -> Result<ExperimentMatchScore, ElucidationError> {
    if obs
        .iter()
        .any(|p| !p.f2_ppm.is_finite() || !p.f1_ppm.is_finite())
    {
        return Err(ElucidationError::InvalidInput {
            message: format!("observed {experiment} spectrum contains non-finite cross-peak"),
        });
    }
    let is_homo = experiment.is_homonuclear_2d();
    let mut cost = vec![vec![0.0f64; obs.len()]; pred.len()];
    for (i, p) in pred.iter().enumerate() {
        let sf2 = p.f2_sd_ppm.max(min_sigma_h1);
        let sf1 = if is_homo {
            p.f1_sd_ppm.max(min_sigma_h1)
        } else {
            p.f1_sd_ppm.max(min_sigma_f1_c13)
        };
        for (j, o) in obs.iter().enumerate() {
            let z =
                cross_peak_z_distance(p.f2_ppm, p.f1_ppm, o.f2_ppm, o.f1_ppm, sf2, sf1, is_homo);
            // Match on the exact 0.5 * z^2 Gaussian NLL contribution so a single
            // outlier peak is cleanly left unmatched at missing+spurious cost
            // instead of paying a quadratic penalty.
            cost[i][j] = 0.5 * z * z;
        }
    }

    let matched = hungarian_optimal_match(&cost, obs.len(), missing_penalty, spurious_penalty)?;
    let mut residuals_2d = Vec::with_capacity(matched.matched_pairs.len());
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let mut max_err = 0.0f64;
    let mut nll = 0.0;

    let min_sigma_f1 = if is_homo {
        min_sigma_h1
    } else {
        min_sigma_f1_c13
    };
    for &(pi, oi, matched_cost) in &matched.matched_pairs {
        let p = &pred[pi];
        let o = &obs[oi];
        let z = (2.0 * matched_cost.max(0.0)).sqrt();
        let (of2, of1) = if is_homo
            && (p.f2_ppm - o.f1_ppm).hypot(p.f1_ppm - o.f2_ppm)
                < (p.f2_ppm - o.f2_ppm).hypot(p.f1_ppm - o.f1_ppm)
        {
            (o.f1_ppm, o.f2_ppm)
        } else {
            (o.f2_ppm, o.f1_ppm)
        };
        let ef2 = p.f2_ppm - of2;
        let ef1 = p.f1_ppm - of1;
        let err_norm = if is_homo { ef2.hypot(ef1) } else { ef2.abs() };
        sum_abs += err_norm;
        sum_sq += err_norm * err_norm;
        if err_norm > max_err {
            max_err = err_norm;
        }
        // Properly normalized 2D Gaussian NLL so inflated uncertainty on an
        // unfamiliar candidate cannot outrank a sharp, accurate familiar match.
        let sf2 = p.f2_sd_ppm.max(min_sigma_h1);
        let sf1 = p.f1_sd_ppm.max(min_sigma_f1);
        nll += matched_cost + (sf2 / min_sigma_h1).ln() + (sf1 / min_sigma_f1).ln();
        residuals_2d.push(PeakResidual2D {
            pred_index: pi,
            obs_index: oi,
            label: p.label.clone(),
            pred_f2_ppm: p.f2_ppm,
            pred_f1_ppm: p.f1_ppm,
            obs_f2_ppm: of2,
            obs_f1_ppm: of1,
            error_f2_ppm: ef2,
            error_f1_ppm: ef1,
            z_distance: z,
        });
    }
    nll += matched.missing_pred_indices.len() as f64 * missing_penalty
        + matched.spurious_obs_indices.len() as f64 * spurious_penalty;

    let mc = residuals_2d.len();
    let mae = if mc > 0 { sum_abs / mc as f64 } else { 0.0 };
    let rmsd = if mc > 0 {
        (sum_sq / mc as f64).sqrt()
    } else {
        0.0
    };

    Ok(ExperimentMatchScore {
        experiment,
        matched_count: mc,
        missing_count: matched.missing_pred_indices.len(),
        spurious_count: matched.spurious_obs_indices.len(),
        mae_ppm: mae,
        rmsd_ppm: rmsd,
        max_error_ppm: max_err,
        total_cost: weight * matched.total_cost,
        log_likelihood: -weight * nll,
        missing_pred_indices: matched.missing_pred_indices,
        spurious_obs_indices: matched.spurious_obs_indices,
        residuals_1d: Vec::new(),
        residuals_2d,
    })
}

fn cross_peak_z_distance(
    pf2: f64,
    pf1: f64,
    of2: f64,
    of1: f64,
    sf2: f64,
    sf1: f64,
    is_homo: bool,
) -> f64 {
    let direct = ((pf2 - of2) / sf2).hypot((pf1 - of1) / sf1);
    if is_homo {
        let swapped = ((pf2 - of1) / sf2).hypot((pf1 - of2) / sf1);
        direct.min(swapped)
    } else {
        direct
    }
}

/// Exact Hungarian-aligned similarity `K(A, B) in [0, 1]` between two 2D cross-peak sets.
fn peak_set_similarity_2d(
    experiment: ElucidationExperimentKind,
    a: &[SimulatedCrossPeak2D],
    b: &[SimulatedCrossPeak2D],
    tol_h1: f64,
    tol_c13: f64,
) -> Result<f64, ElucidationError> {
    if a.is_empty() && b.is_empty() {
        return Ok(1.0);
    }
    if a.is_empty() || b.is_empty() {
        return Ok(0.0);
    }
    let is_homo = experiment.is_homonuclear_2d();
    let sf2 = tol_h1;
    let sf1 = if is_homo { tol_h1 } else { tol_c13 };

    // Cost = 1 - exp(-0.5 * z^2) in [0, 1]; dummy penalty = 1.0 so unmatched peaks give 0 sim.
    let mut cost = vec![vec![0.0f64; b.len()]; a.len()];
    for (i, pa) in a.iter().enumerate() {
        for (j, pb) in b.iter().enumerate() {
            let z = cross_peak_z_distance(
                pa.f2_ppm, pa.f1_ppm, pb.f2_ppm, pb.f1_ppm, sf2, sf1, is_homo,
            );
            cost[i][j] = 1.0 - (-0.5 * z * z).exp();
        }
    }
    let matched = hungarian_optimal_match(&cost, b.len(), 1.0, 1.0)?;
    let sim_sum: f64 = matched.matched_pairs.iter().map(|&(_, _, c)| 1.0 - c).sum();
    let denom = a.len().max(b.len()) as f64;
    let raw = (sim_sum / denom).clamp(0.0, 1.0);
    // Treat essentially identical peak sets as exact 1.0 to avoid floating noise > 0 bits.
    if (1.0 - raw) < 1e-6 {
        Ok(1.0)
    } else {
        Ok(raw)
    }
}

/// Shannon mutual information `I(H; O) = H(O) - sum_k P(H_k) H(O | H_k)` in bits
/// under a symmetric row-stochastic similarity channel `M[k][j] ∝ exp(-gamma * (1 - sim[k][j]))`.
fn shannon_mutual_info_from_similarity(priors: &[f64], sim: &[Vec<f64>], gamma: f64) -> f64 {
    let k = priors.len();
    if k < 2 {
        return 0.0;
    }
    let mut m_rows = vec![vec![0.0f64; k]; k];
    for i in 0..k {
        let mut s = 0.0;
        for j in 0..k {
            let v = (-gamma * (1.0 - sim[i][j]).max(0.0)).exp();
            m_rows[i][j] = v;
            s += v;
        }
        if s > 0.0 {
            for v in &mut m_rows[i] {
                *v /= s;
            }
        }
    }

    let mut marginal = vec![0.0f64; k];
    let mut cond_entropy = 0.0;
    for i in 0..k {
        cond_entropy += priors[i] * shannon_entropy_bits(&m_rows[i]);
        for j in 0..k {
            marginal[j] += priors[i] * m_rows[i][j];
        }
    }
    let h_marg = shannon_entropy_bits(&marginal);
    (h_marg - cond_entropy).max(0.0)
}

fn shannon_entropy_bits(probs: &[f64]) -> f64 {
    let mut h = 0.0;
    for &p in probs {
        if p > 0.0 && p.is_finite() {
            h -= p * p.log2();
        }
    }
    h.max(0.0)
}

fn collect_distinguishing_peaks(
    experiment: ElucidationExperimentKind,
    top: &[ElucidationCandidateScore],
    tol_h1: f64,
    tol_c13: f64,
    max_pairs: usize,
) -> Vec<DistinguishingPeakPair> {
    if top.len() < 2 || max_pairs == 0 {
        return Vec::new();
    }
    let is_homo = experiment.is_homonuclear_2d();
    let sf2 = tol_h1;
    let sf1 = if is_homo { tol_h1 } else { tol_c13 };
    let a = &top[0];
    let b = &top[1];
    let peaks_a = a.simulated.peaks_for_2d(experiment);
    let peaks_b = b.simulated.peaks_for_2d(experiment);

    let mut out = Vec::new();
    let push_unique = |out: &mut Vec<DistinguishingPeakPair>,
                       src_peaks: &[SimulatedCrossPeak2D],
                       opp_peaks: &[SimulatedCrossPeak2D],
                       present_in: &str,
                       absent_in: &str| {
        for p in src_peaks {
            if out.len() >= max_pairs {
                break;
            }
            let min_z = opp_peaks
                .iter()
                .map(|q| {
                    cross_peak_z_distance(p.f2_ppm, p.f1_ppm, q.f2_ppm, q.f1_ppm, sf2, sf1, is_homo)
                })
                .fold(f64::INFINITY, f64::min);
            if min_z > 1.0 || !min_z.is_finite() {
                out.push(DistinguishingPeakPair {
                    experiment,
                    candidate_a_smiles: a.canonical_smiles.clone(),
                    candidate_b_smiles: b.canonical_smiles.clone(),
                    f2_ppm: p.f2_ppm,
                    f1_ppm: p.f1_ppm,
                    nearest_opposing_z: min_z.is_finite().then_some(min_z),
                    present_in: present_in.to_string(),
                    absent_in: absent_in.to_string(),
                    label: p.label.clone(),
                });
            }
        }
    };

    push_unique(
        &mut out,
        peaks_a,
        peaks_b,
        &a.canonical_smiles,
        &b.canonical_smiles,
    );
    push_unique(
        &mut out,
        peaks_b,
        peaks_a,
        &b.canonical_smiles,
        &a.canonical_smiles,
    );
    out
}
