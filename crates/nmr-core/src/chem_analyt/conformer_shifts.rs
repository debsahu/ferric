//! Clean-room 3D conformer-aware small-molecule chemical-shift prediction, Boltzmann
//! ensemble averaging, `DP4`/`DP4+` stereoisomer probabilities, and lazy plugin hook
//! (`T35.1`, `docs/specs/29-agentic-structure-elucidation.md`).
//!
//! All calculators are pure `f64`, zero-bundled-weights, and `wasm32-unknown-unknown` clean.
//!
//! # Clean-Room Literature Provenance
//! - Haigh, C. W. & Mallion, R. B., *Mol. Phys.* **1972**, 24, 955–970;
//!   Case, D. A., *J. Biomol. NMR* **1995**, 6, 341–346 (aromatic ring currents).
//! - McConnell, H. M., *J. Chem. Phys.* **1957**, 27, 226–229 (carbonyl / alkyne magnetic anisotropy).
//! - Karplus, M., *J. Chem. Phys.* **1959**, 30, 11–15;
//!   Haasnoot, C. A. G., de Leeuw, F. A. A. M. & Altona, C., *Tetrahedron* **1980**, 36, 2783–2792
//!   (vicinal `3J(H,H)` dihedral couplings).
//! - Grant, D. M. & Cheney, B. V., *J. Am. Chem. Soc.* **1967**, 89, 5315–5318
//!   (steric γ-gauche `13C` shielding).
//! - Smith, S. G. & Goodman, J. M., *J. Am. Chem. Soc.* **2010**, 132, 12946–12959 (`DP4`).
//! - Grimblat, N., Zanardi, M. M. & Sarotti, A. M., *J. Org. Chem.* **2015**, 80, 12526–12534 (`DP4+`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use crate::chem_analyt::nmr_predict::{NmrNucleus, ShiftSource};
use crate::lazy_model_loader::{
    LazyModelError, LazyModelKind, LazyModelRegistry, LazyModelSpec, LazyModelState,
    MAX_LAZY_MODEL_BYTES,
};

// ============================================================================
// 1. Physical Constants & Error Types
// ============================================================================

/// Molar gas constant `R` in `kcal / (mol · K)` (exact CODATA 2018 conversion).
pub const GAS_CONSTANT_KCAL_MOL_K: f64 = 1.987_204_258_640_83e-3;

/// Standard room temperature (`25 °C`) in Kelvin.
pub const DEFAULT_TEMPERATURE_K: f64 = 298.15;

/// Haigh–Mallion / Case proton ring-current constant `B` (`ppm · Å³`, Case 1995).
pub const HAIGH_MALLION_CONSTANT_PPM_A3: f64 = 5.455;

/// Default aromatic ring-current spatial cutoff radius (`Å`).
pub const DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM: f64 = 12.0;

/// Clash floor (`Å`) applied to ring-vertex distances to avoid near-vertex singularities.
pub const RING_CURRENT_CLASH_FLOOR_ANGSTROM: f64 = 1.80;

/// Default McConnell anisotropy factor `Δχ_eff = (χ_⊥ - χ_∥) / (3 N_A)` (`ppm · Å³`)
/// for a planar `sp²` carbonyl group whose symmetry axis is normal to the `C=O` plane.
pub const DEFAULT_CARBONYL_ANISO_PPM_A3: f64 = 8.5;

/// Default McConnell anisotropy factor (`ppm · Å³`) for a linear `C≡C` alkyne bond axis.
pub const DEFAULT_ALKYNE_ANISO_PPM_A3: f64 = 16.0;

/// Default McConnell anisotropy factor (`ppm · Å³`) for a planar `sp²` alkene group
/// whose symmetry axis is normal to the `C=C` plane.
pub const DEFAULT_ALKENE_ANISO_PPM_A3: f64 = 6.0;

/// Default spatial cutoff (`Å`) for McConnell anisotropy evaluation.
pub const DEFAULT_ANISOTROPY_CUTOFF_ANGSTROM: f64 = 10.0;

/// Minimum distance floor (`Å`) for McConnell `1 / r³` evaluation.
pub const MIN_ANISOTROPY_DIST_ANGSTROM: f64 = 1.80;

/// Grant–Cheney (1967) steric exponential prefactor (`ppm`).
pub const GRANT_CHENEY_PREFACTOR_PPM: f64 = 1680.0;

/// Grant–Cheney (1967) steric exponential decay rate (`Å⁻¹`).
pub const GRANT_CHENEY_DECAY_PER_A: f64 = 2.671;

/// Distance (`Å`) at which the smooth `C¹` Hermite switching taper begins for the
/// Grant–Cheney H···H steric shielding term.
pub const GRANT_CHENEY_SWITCH_START_ANGSTROM: f64 = 2.80;

/// Cutoff distance (`Å`) beyond which non-bonded H···H steric shielding vanishes smoothly.
pub const GRANT_CHENEY_CUTOFF_ANGSTROM: f64 = 3.20;

/// Minimum H···H distance floor (`Å`) in the Grant–Cheney steric term.
pub const GRANT_CHENEY_MIN_DIST_ANGSTROM: f64 = 1.80;

/// Default γ-gauche `13C` dihedral shielding amplitude (`ppm`, peak at `φ = 0°`, `0.0` at `180°`).
/// At `φ = ±60°` (gauche), yields `-0.75 * 5.4 = -4.05 ppm`.
pub const DEFAULT_GAMMA_GAUCHE_AMPLITUDE_PPM: f64 = 5.40;

/// Minimum interproton distance floor (`Å`) for `<r^-6>` NOE averaging.
pub const MIN_NOE_DIST_ANGSTROM: f64 = 0.50;

/// Default upper cutoff (`Å`) for reporting NOE contacts.
pub const DEFAULT_NOE_CUTOFF_ANGSTROM: f64 = 5.50;

/// Maximum permitted size for an external 3D conformer shift plugin bundle (`128 MiB`).
pub const MAX_CONFORMER_PLUGIN_BYTES: usize = MAX_LAZY_MODEL_BYTES;

/// Format identifier for external 3D conformer shift plugin manifests.
pub const CONFORMER_PLUGIN_FORMAT_V1: &str = "CONFORMER-PLUGIN-V1";

/// Structured error type for conformer-aware shift prediction, `DP4`/`DP4+`, and plugins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConformerShiftError {
    EmptyInput(String),
    InvalidTemperature(String),
    NonFiniteValue(String),
    InvalidParameter(String),
    InvalidGeometry(String),
    MismatchedLength {
        context: String,
        expected: usize,
        actual: usize,
    },
    AtomIndexOutOfBounds {
        atom_index: usize,
        atom_count: usize,
    },
    ProbabilityNormalization(String),
    PluginUnavailable(String),
    PluginInvalidOutput(String),
    PluginManifestInvalid(String),
    LazyModel(LazyModelError),
}

impl std::fmt::Display for ConformerShiftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInput(msg) => write!(f, "empty input: {msg}"),
            Self::InvalidTemperature(msg) => write!(f, "invalid temperature: {msg}"),
            Self::NonFiniteValue(msg) => write!(f, "non-finite value: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidGeometry(msg) => write!(f, "invalid 3D geometry: {msg}"),
            Self::MismatchedLength {
                context,
                expected,
                actual,
            } => write!(
                f,
                "length mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::AtomIndexOutOfBounds {
                atom_index,
                atom_count,
            } => write!(
                f,
                "atom index {atom_index} out of bounds for conformer with {atom_count} atoms"
            ),
            Self::ProbabilityNormalization(msg) => {
                write!(f, "probability normalization failed: {msg}")
            }
            Self::PluginUnavailable(msg) => write!(f, "conformer shift plugin unavailable: {msg}"),
            Self::PluginInvalidOutput(msg) => {
                write!(f, "invalid conformer shift plugin output: {msg}")
            }
            Self::PluginManifestInvalid(msg) => {
                write!(f, "invalid conformer shift plugin manifest: {msg}")
            }
            Self::LazyModel(err) => write!(f, "lazy model error: {err}"),
        }
    }
}

impl std::error::Error for ConformerShiftError {}

impl From<LazyModelError> for ConformerShiftError {
    fn from(err: LazyModelError) -> Self {
        Self::LazyModel(err)
    }
}

// ============================================================================
// 2. 3D Conformer & Ensemble Data Structures
// ============================================================================

/// Single atom in a 3D conformer geometry (coordinates in Ångströms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom3D {
    pub element: String,
    pub coords_angstrom: [f64; 3],
    pub atom_index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formal_charge: Option<i8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isotope: Option<u16>,
}

impl Atom3D {
    pub fn new(element: impl Into<String>, coords_angstrom: [f64; 3], atom_index: usize) -> Self {
        Self {
            element: element.into(),
            coords_angstrom,
            atom_index,
            formal_charge: None,
            isotope: None,
        }
    }

    pub fn with_formal_charge(mut self, charge: i8) -> Self {
        self.formal_charge = Some(charge);
        self
    }

    pub fn with_isotope(mut self, isotope: u16) -> Self {
        self.isotope = Some(isotope);
        self
    }

    #[inline]
    pub fn is_hydrogen(&self) -> bool {
        let e = self.element.trim();
        e.eq_ignore_ascii_case("H")
    }

    #[inline]
    pub fn is_carbon(&self) -> bool {
        self.element.trim().eq_ignore_ascii_case("C")
    }
}

/// Covalent bond referencing positional indices inside [`Conformer3D::atoms`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bond3D {
    pub atom_a: usize,
    pub atom_b: usize,
    pub order: u8,
    #[serde(default)]
    pub aromatic: bool,
}

impl Bond3D {
    pub fn new(atom_a: usize, atom_b: usize, order: u8) -> Self {
        Self {
            atom_a,
            atom_b,
            order,
            aromatic: false,
        }
    }

    pub fn aromatic(atom_a: usize, atom_b: usize, order: u8) -> Self {
        Self {
            atom_a,
            atom_b,
            order,
            aromatic: true,
        }
    }
}

/// Planar aromatic ring descriptor for Haigh–Mallion (1972) / Case (1995) ring-current shifts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AromaticRing3D {
    /// Ordered ring vertex coordinates (`Å`) around the perimeter.
    pub vertices: Vec<[f64; 3]>,
    /// Ring centroid (`Å`).
    pub center: [f64; 3],
    /// Unit normal vector perpendicular to the ring plane.
    pub normal: [f64; 3],
    /// Relative ring-current intensity factor (`1.0` for benzene, `~1.05` for indole 6-ring, etc.).
    pub intensity_factor: f64,
    /// Optional atom indices belonging to this ring (excluded from self ring-current shifts).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub atom_indices: Vec<usize>,
}

impl AromaticRing3D {
    /// Construct an aromatic ring plane from ordered perimeter vertices (`>= 3`), computing the
    /// centroid and Newell unit normal automatically.
    pub fn from_vertices(
        vertices: Vec<[f64; 3]>,
        intensity_factor: f64,
        atom_indices: Vec<usize>,
    ) -> Result<Self, ConformerShiftError> {
        if vertices.len() < 3 {
            return Err(ConformerShiftError::InvalidGeometry(
                "aromatic ring requires at least 3 vertices".to_string(),
            ));
        }
        if !intensity_factor.is_finite() || intensity_factor < 0.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "ring intensity_factor must be finite and non-negative".to_string(),
            ));
        }
        for v in &vertices {
            validate_vec3(*v, "ring vertex")?;
        }
        let inv_n = 1.0 / (vertices.len() as f64);
        let mut center = [0.0; 3];
        for v in &vertices {
            center[0] += v[0] * inv_n;
            center[1] += v[1] * inv_n;
            center[2] += v[2] * inv_n;
        }
        let normal = compute_newell_unit_normal(&vertices)?;
        Ok(Self {
            vertices,
            center,
            normal,
            intensity_factor,
            atom_indices,
        })
    }
}

/// Family of axially symmetric magnetically anisotropic functional group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnisotropicGroupKind {
    /// Planar `sp²` carbonyl (`C=O`); symmetry axis is normal to the `sp²` plane.
    Carbonyl,
    /// Linear `C≡C` alkyne; symmetry axis is along the triple-bond vector.
    Alkyne,
    /// Planar `sp²` alkene (`C=C`); symmetry axis is normal to the `sp²` plane.
    Alkene,
    /// User-supplied magnetic anisotropy group.
    Custom,
}

/// Anisotropic magnetic susceptibility group for McConnell (1957) shift calculations.
///
/// Uses the sign convention:
/// `Δδ (ppm) = delta_chi_ppm_a3 * (1 - 3 cos²θ) / r³`
/// where `θ` is the angle between `r_atom - center` and `axis`, and positive `delta_chi_ppm_a3`
/// corresponds to shielding along `axis` (`θ = 0°`) and deshielding perpendicular to `axis`
/// (`θ = 90°`), reversing sign at the magic angle `arccos(1/√3) ≈ 54.7356°`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnisotropicGroup3D {
    pub kind: AnisotropicGroupKind,
    /// Electrical center (`Å`) of the anisotropic group.
    pub center: [f64; 3],
    /// Unit symmetry axis of the group.
    pub axis: [f64; 3],
    /// Effective anisotropy factor `(χ_⊥ - χ_∥) / (3 N_A)` in `ppm · Å³`.
    pub delta_chi_ppm_a3: f64,
    /// Atom indices belonging to the group itself (skipped when evaluating shifts).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_atom_indices: Vec<usize>,
}

impl AnisotropicGroup3D {
    /// Construct a custom anisotropic group, normalizing `axis` to unit length.
    pub fn new(
        kind: AnisotropicGroupKind,
        center: [f64; 3],
        axis: [f64; 3],
        delta_chi_ppm_a3: f64,
        excluded_atom_indices: Vec<usize>,
    ) -> Result<Self, ConformerShiftError> {
        validate_vec3(center, "anisotropic group center")?;
        validate_vec3(axis, "anisotropic group axis")?;
        if !delta_chi_ppm_a3.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(
                "delta_chi_ppm_a3 must be finite".to_string(),
            ));
        }
        let unit_axis = normalize_vec3(axis, "anisotropic group axis")?;
        Ok(Self {
            kind,
            center,
            axis: unit_axis,
            delta_chi_ppm_a3,
            excluded_atom_indices,
        })
    }

    /// Construct a carbonyl (`C=O`) group with its symmetry axis normal to the `C=O`/`R` `sp²` plane.
    pub fn carbonyl_from_atoms(
        c_pos: [f64; 3],
        o_pos: [f64; 3],
        substituent_pos: [f64; 3],
        excluded_atom_indices: Vec<usize>,
    ) -> Result<Self, ConformerShiftError> {
        validate_vec3(c_pos, "carbonyl C")?;
        validate_vec3(o_pos, "carbonyl O")?;
        validate_vec3(substituent_pos, "carbonyl substituent")?;
        let center = [
            0.45 * c_pos[0] + 0.55 * o_pos[0],
            0.45 * c_pos[1] + 0.55 * o_pos[1],
            0.45 * c_pos[2] + 0.55 * o_pos[2],
        ];
        let v_co = v_sub(o_pos, c_pos);
        let v_cr = v_sub(substituent_pos, c_pos);
        let normal = normalize_vec3(v_cross(v_co, v_cr), "carbonyl plane normal")?;
        Ok(Self {
            kind: AnisotropicGroupKind::Carbonyl,
            center,
            axis: normal,
            delta_chi_ppm_a3: DEFAULT_CARBONYL_ANISO_PPM_A3,
            excluded_atom_indices,
        })
    }

    /// Construct an alkyne (`C≡C`) group with its symmetry axis along the triple bond vector.
    pub fn alkyne_from_atoms(
        c1_pos: [f64; 3],
        c2_pos: [f64; 3],
        excluded_atom_indices: Vec<usize>,
    ) -> Result<Self, ConformerShiftError> {
        validate_vec3(c1_pos, "alkyne C1")?;
        validate_vec3(c2_pos, "alkyne C2")?;
        let center = [
            0.5 * (c1_pos[0] + c2_pos[0]),
            0.5 * (c1_pos[1] + c2_pos[1]),
            0.5 * (c1_pos[2] + c2_pos[2]),
        ];
        let axis = normalize_vec3(v_sub(c2_pos, c1_pos), "alkyne bond axis")?;
        Ok(Self {
            kind: AnisotropicGroupKind::Alkyne,
            center,
            axis,
            delta_chi_ppm_a3: DEFAULT_ALKYNE_ANISO_PPM_A3,
            excluded_atom_indices,
        })
    }
}

/// Single 3D conformer with relative/absolute energy (`kcal/mol`) and structural annotations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conformer3D {
    pub id: String,
    pub energy_kcal_mol: f64,
    pub atoms: Vec<Atom3D>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bonds: Vec<Bond3D>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aromatic_rings: Vec<AromaticRing3D>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anisotropic_groups: Vec<AnisotropicGroup3D>,
}

impl Conformer3D {
    /// Validate coordinates, energies, bond indices, ring geometries, and anisotropic axes.
    pub fn validate(&self) -> Result<(), ConformerShiftError> {
        if !self.energy_kcal_mol.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "conformer '{}' has non-finite energy {}",
                self.id, self.energy_kcal_mol
            )));
        }
        if self.atoms.is_empty() {
            return Err(ConformerShiftError::EmptyInput(format!(
                "conformer '{}' has no atoms",
                self.id
            )));
        }
        let n = self.atoms.len();
        for atom in &self.atoms {
            validate_vec3(atom.coords_angstrom, "atom coordinate")?;
        }
        for bond in &self.bonds {
            if bond.atom_a >= n {
                return Err(ConformerShiftError::AtomIndexOutOfBounds {
                    atom_index: bond.atom_a,
                    atom_count: n,
                });
            }
            if bond.atom_b >= n {
                return Err(ConformerShiftError::AtomIndexOutOfBounds {
                    atom_index: bond.atom_b,
                    atom_count: n,
                });
            }
            if bond.atom_a == bond.atom_b {
                return Err(ConformerShiftError::InvalidGeometry(format!(
                    "self-bond on atom index {} in conformer '{}'",
                    bond.atom_a, self.id
                )));
            }
        }
        for ring in &self.aromatic_rings {
            if ring.vertices.len() < 3 {
                return Err(ConformerShiftError::InvalidGeometry(
                    "aromatic ring requires at least 3 vertices".to_string(),
                ));
            }
            if !ring.intensity_factor.is_finite() || ring.intensity_factor < 0.0 {
                return Err(ConformerShiftError::InvalidParameter(
                    "ring intensity_factor must be finite and non-negative".to_string(),
                ));
            }
            validate_vec3(ring.center, "ring center")?;
            validate_vec3(ring.normal, "ring normal")?;
            if v_norm(ring.normal) < 1e-12 {
                return Err(ConformerShiftError::InvalidGeometry(
                    "aromatic ring normal has near-zero length".to_string(),
                ));
            }
            for v in &ring.vertices {
                validate_vec3(*v, "ring vertex")?;
            }
        }
        for group in &self.anisotropic_groups {
            validate_vec3(group.center, "anisotropic group center")?;
            validate_vec3(group.axis, "anisotropic group axis")?;
            if v_norm(group.axis) < 1e-12 {
                return Err(ConformerShiftError::InvalidGeometry(
                    "anisotropic group axis has near-zero length".to_string(),
                ));
            }
            if !group.delta_chi_ppm_a3.is_finite() {
                return Err(ConformerShiftError::NonFiniteValue(
                    "anisotropic group delta_chi_ppm_a3 must be finite".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Collection of 3D conformers belonging to a single stereoisomer or molecule.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConformerEnsemble {
    pub conformers: Vec<Conformer3D>,
}

impl ConformerEnsemble {
    pub fn new(conformers: Vec<Conformer3D>) -> Self {
        Self { conformers }
    }

    pub fn len(&self) -> usize {
        self.conformers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.conformers.is_empty()
    }

    /// Validate that the ensemble is non-empty, every conformer is geometrically valid, and all
    /// conformers share consistent atom counts and element ordering.
    pub fn validate(&self) -> Result<(), ConformerShiftError> {
        if self.conformers.is_empty() {
            return Err(ConformerShiftError::EmptyInput(
                "conformer ensemble is empty".to_string(),
            ));
        }
        self.conformers[0].validate()?;
        let expected_n = self.conformers[0].atoms.len();
        for conf in self.conformers.iter().skip(1) {
            conf.validate()?;
            if conf.atoms.len() != expected_n {
                return Err(ConformerShiftError::MismatchedLength {
                    context: format!("conformer '{}' atom count", conf.id),
                    expected: expected_n,
                    actual: conf.atoms.len(),
                });
            }
        }
        Ok(())
    }

    /// Compute log-sum-exp stabilized Boltzmann weights at `temp_k` Kelvin.
    pub fn boltzmann_weights(&self, temp_k: f64) -> Result<Vec<f64>, ConformerShiftError> {
        let energies: Vec<f64> = self.conformers.iter().map(|c| c.energy_kcal_mol).collect();
        compute_boltzmann_weights(&energies, temp_k)
    }
}

// ============================================================================
// 3. Boltzmann Weighting (Log-Sum-Exp Stabilized)
// ============================================================================

/// Compute Boltzmann populations `w_i = exp(-E_i / (R T)) / sum_j exp(-E_j / (R T))`
/// using log-sum-exp stabilization.
///
/// Guarantees `w_i >= 0.0`, all finite, and `sum(w_i) == 1.0 ± 1e-12` across arbitrary energy
/// offsets (including `±1e6 kcal/mol`). Rejects empty slices, `temp_k <= 0.0`, or non-finite values.
pub fn compute_boltzmann_weights(
    energies_kcal_mol: &[f64],
    temp_k: f64,
) -> Result<Vec<f64>, ConformerShiftError> {
    if energies_kcal_mol.is_empty() {
        return Err(ConformerShiftError::EmptyInput(
            "energies_kcal_mol must not be empty".to_string(),
        ));
    }
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return Err(ConformerShiftError::InvalidTemperature(format!(
            "temperature must be finite and > 0 K, got {temp_k}"
        )));
    }
    for (idx, &e) in energies_kcal_mol.iter().enumerate() {
        if !e.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "energy at index {idx} is not finite: {e}"
            )));
        }
    }

    let kt = GAS_CONSTANT_KCAL_MOL_K * temp_k;
    let e_min = energies_kcal_mol
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let log_unnorm: Vec<f64> = energies_kcal_mol
        .iter()
        .map(|&e| -(e - e_min) / kt)
        .collect();
    log_softmax_checked(&log_unnorm)
}

/// Numerically stable log-softmax converting arbitrary finite log-weights to normalized
/// probabilities summing to `1.0 ± 1e-12`.
fn log_softmax_checked(log_weights: &[f64]) -> Result<Vec<f64>, ConformerShiftError> {
    if log_weights.is_empty() {
        return Err(ConformerShiftError::EmptyInput(
            "log_weights must not be empty".to_string(),
        ));
    }
    let mut max_lw = f64::NEG_INFINITY;
    for (idx, &lw) in log_weights.iter().enumerate() {
        if !lw.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "log-weight at index {idx} is not finite: {lw}"
            )));
        }
        if lw > max_lw {
            max_lw = lw;
        }
    }

    let mut exp_vals = Vec::with_capacity(log_weights.len());
    let mut sum = 0.0;
    for &lw in log_weights {
        let shifted = lw - max_lw;
        let v = if shifted < -745.0 { 0.0 } else { shifted.exp() };
        exp_vals.push(v);
        sum += v;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(ConformerShiftError::ProbabilityNormalization(
            "partition function sum is non-positive or non-finite".to_string(),
        ));
    }

    let inv_sum = 1.0 / sum;
    let mut weights: Vec<f64> = exp_vals.into_iter().map(|v| v * inv_sum).collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || (total - 1.0).abs() > 1e-12 {
        // One refinement pass absorbs rare floating-point rounding drift across large arrays.
        if total.is_finite() && total > 0.0 {
            let corr = 1.0 / total;
            for w in &mut weights {
                *w *= corr;
            }
        } else {
            return Err(ConformerShiftError::ProbabilityNormalization(format!(
                "normalized weights sum to {total}"
            )));
        }
    }
    Ok(weights)
}

// ============================================================================
// 4. Clean-Room 3D Physics Calculators
// ============================================================================

/// Evaluate the Haigh–Mallion (1972) / Case (1995) aromatic ring-current chemical-shift
/// contribution `Δδ_rc` (`ppm`) from a single ring at target coordinate `point_angstrom`.
///
/// Convention:
/// - **Negative** (`< 0`, upfield shielding) directly above or below the ring face.
/// - **Positive** (`> 0`, downfield deshielding) in the ring plane outside the perimeter.
/// - Decays monotonically as `1 / r³` at long range.
/// - The ring normal is aligned automatically with right-hand vertex winding so callers cannot
///   accidentally invert shielding/deshielding signs by flipping the normal vector.
pub fn haigh_mallion_ring_current_ppm(
    ring: &AromaticRing3D,
    point_angstrom: [f64; 3],
    cutoff_angstrom: f64,
) -> Result<f64, ConformerShiftError> {
    validate_vec3(point_angstrom, "target point")?;
    validate_vec3(ring.center, "ring center")?;
    if ring.vertices.len() < 3 {
        return Err(ConformerShiftError::InvalidGeometry(
            "aromatic ring requires at least 3 vertices".to_string(),
        ));
    }
    if !ring.intensity_factor.is_finite() || ring.intensity_factor < 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "ring intensity_factor must be finite and non-negative".to_string(),
        ));
    }
    if !cutoff_angstrom.is_finite() || cutoff_angstrom <= 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "cutoff_angstrom must be finite and > 0".to_string(),
        ));
    }

    let d_cen_sq = v_dist_sq(point_angstrom, ring.center);
    if d_cen_sq > cutoff_angstrom * cutoff_angstrom {
        return Ok(0.0);
    }

    // Align provided normal with the vertex winding direction (Newell normal) to keep sign exact.
    let newell = compute_newell_unit_normal(&ring.vertices)?;
    let normal = if v_norm(ring.normal) > 1e-12 {
        let unit = normalize_vec3(ring.normal, "ring normal")?;
        if v_dot(unit, newell) < 0.0 {
            [-unit[0], -unit[1], -unit[2]]
        } else {
            unit
        }
    } else {
        newell
    };

    let m = ring.vertices.len();
    let mut geom_sum = 0.0;
    for k in 0..m {
        let vk = ring.vertices[k];
        let vn = ring.vertices[(k + 1) % m];
        validate_vec3(vk, "ring vertex")?;
        validate_vec3(vn, "ring vertex")?;
        let u = v_sub(vk, point_angstrom);
        let v = v_sub(vn, point_angstrom);
        let r_u = v_norm(u).max(RING_CURRENT_CLASH_FLOOR_ANGSTROM);
        let r_v = v_norm(v).max(RING_CURRENT_CLASH_FLOOR_ANGSTROM);
        let signed_area2 = v_dot(normal, v_cross(u, v));
        geom_sum += 0.5 * signed_area2 * (1.0 / (r_u * r_u * r_u) + 1.0 / (r_v * r_v * r_v));
    }

    // Positive Haigh–Mallion geometric shielding factor above the π cloud gives Δδ = -σ < 0.
    let delta_ppm = -ring.intensity_factor * HAIGH_MALLION_CONSTANT_PPM_A3 * geom_sum;
    Ok(delta_ppm)
}

/// Sum Haigh–Mallion ring-current contributions across all aromatic rings for an atom,
/// skipping rings that explicitly contain `atom_index`.
///
/// # Note on Self-Bonded Aromatic Protons
/// Because this function does not take a covalent bond graph, it only excludes atoms listed
/// directly in `ring.atom_indices`. When a [`Conformer3D`] with `bonds` is available, prefer
/// [`total_ring_current_ppm_with_bonds`] (used internally by
/// [`predict_conformer_ensemble_shifts`]) so hydrogens directly bonded to a ring atom (e.g., a
/// benzene ring's own attached aromatic `H` at `~2.47 Å` in-plane) are also excluded from
/// self-ring-current shifts while external and inter-ring protons continue to receive full
/// Haigh–Mallion shielding/deshielding.
pub fn total_ring_current_ppm(
    rings: &[AromaticRing3D],
    point_angstrom: [f64; 3],
    atom_index: usize,
    cutoff_angstrom: f64,
) -> Result<f64, ConformerShiftError> {
    let mut sum = 0.0;
    for ring in rings {
        if ring.atom_indices.contains(&atom_index) {
            continue;
        }
        sum += haigh_mallion_ring_current_ppm(ring, point_angstrom, cutoff_angstrom)?;
    }
    Ok(sum)
}

/// Check whether `atom_pos` is a hydrogen atom directly bonded to any atom belonging to `ring`
/// (matching against each bonded partner's [`Atom3D::atom_index`]).
fn is_hydrogen_bonded_to_ring(
    conformer: &Conformer3D,
    atom_pos: usize,
    ring: &AromaticRing3D,
) -> bool {
    if ring.atom_indices.is_empty() || conformer.bonds.is_empty() {
        return false;
    }
    let Some(atom) = conformer.atoms.get(atom_pos) else {
        return false;
    };
    if !atom.is_hydrogen() {
        return false;
    }
    conformer.bonds.iter().any(|bond| {
        let neighbor_pos = if bond.atom_a == atom_pos {
            Some(bond.atom_b)
        } else if bond.atom_b == atom_pos {
            Some(bond.atom_a)
        } else {
            None
        };
        neighbor_pos
            .and_then(|pos| conformer.atoms.get(pos))
            .is_some_and(|nbr| ring.atom_indices.contains(&nbr.atom_index))
    })
}

/// Sum Haigh–Mallion ring-current contributions across all aromatic rings for atom `atom_pos`
/// in `conformer`, skipping both:
/// - rings whose `atom_indices` directly contain `conformer.atoms[atom_pos].atom_index`, and
/// - rings to which a hydrogen atom at `atom_pos` is directly covalently bonded via
///   `conformer.bonds` (so a ring's own attached aromatic `H` receives `0.0` self-ring-current
///   shift instead of spurious in-plane shielding/deshielding).
///
/// External and inter-ring protons (not bonded to `ring.atom_indices`) continue to receive the
/// full Haigh–Mallion contribution.
pub fn total_ring_current_ppm_with_bonds(
    conformer: &Conformer3D,
    atom_pos: usize,
    cutoff_angstrom: f64,
) -> Result<f64, ConformerShiftError> {
    let atom = conformer
        .atoms
        .get(atom_pos)
        .ok_or(ConformerShiftError::AtomIndexOutOfBounds {
            atom_index: atom_pos,
            atom_count: conformer.atoms.len(),
        })?;
    let mut sum = 0.0;
    for ring in &conformer.aromatic_rings {
        if ring.atom_indices.contains(&atom.atom_index)
            || is_hydrogen_bonded_to_ring(conformer, atom_pos, ring)
        {
            continue;
        }
        sum += haigh_mallion_ring_current_ppm(ring, atom.coords_angstrom, cutoff_angstrom)?;
    }
    Ok(sum)
}

/// Evaluate the McConnell (1957) magnetic anisotropy chemical-shift contribution (`ppm`)
/// for a single axially symmetric group:
///
/// `Δδ = delta_chi_ppm_a3 * (1 - 3 cos²θ) / r³`
///
/// Sign reversal occurs identically at the magic angle `θ = arccos(1/√3) ≈ 54.7356°`.
/// Positive `delta_chi_ppm_a3` gives shielding (`< 0`) along the symmetry axis (`θ = 0°`) and
/// deshielding (`> 0`) perpendicular to the symmetry axis (`θ = 90°`).
pub fn mcconnell_anisotropy_ppm(
    group: &AnisotropicGroup3D,
    point_angstrom: [f64; 3],
    cutoff_angstrom: f64,
) -> Result<f64, ConformerShiftError> {
    validate_vec3(group.center, "anisotropic group center")?;
    validate_vec3(point_angstrom, "target point")?;
    if !group.delta_chi_ppm_a3.is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(
            "delta_chi_ppm_a3 must be finite".to_string(),
        ));
    }
    if !cutoff_angstrom.is_finite() || cutoff_angstrom <= 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "cutoff_angstrom must be finite and > 0".to_string(),
        ));
    }
    let axis = normalize_vec3(group.axis, "anisotropic group axis")?;
    let dv = v_sub(point_angstrom, group.center);
    let r_raw = v_norm(dv);
    if r_raw > cutoff_angstrom || r_raw < 1e-12 {
        return Ok(0.0);
    }
    let cos_theta = (v_dot(dv, axis) / r_raw).clamp(-1.0, 1.0);
    let r = r_raw.max(MIN_ANISOTROPY_DIST_ANGSTROM);
    let delta_ppm = group.delta_chi_ppm_a3 * (1.0 - 3.0 * cos_theta * cos_theta) / (r * r * r);
    Ok(delta_ppm)
}

/// Sum McConnell magnetic anisotropy contributions across all groups for an atom,
/// skipping groups listing `atom_index` in `excluded_atom_indices`.
pub fn total_anisotropy_ppm(
    groups: &[AnisotropicGroup3D],
    point_angstrom: [f64; 3],
    atom_index: usize,
    cutoff_angstrom: f64,
) -> Result<f64, ConformerShiftError> {
    let mut sum = 0.0;
    for group in groups {
        if group.excluded_atom_indices.contains(&atom_index) {
            continue;
        }
        sum += mcconnell_anisotropy_ppm(group, point_angstrom, cutoff_angstrom)?;
    }
    Ok(sum)
}

/// Compute the IUPAC torsion (dihedral) angle `p0–p1–p2–p3` in degrees `(-180.0, 180.0]`.
pub fn compute_dihedral_deg(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Result<f64, ConformerShiftError> {
    validate_vec3(p0, "dihedral p0")?;
    validate_vec3(p1, "dihedral p1")?;
    validate_vec3(p2, "dihedral p2")?;
    validate_vec3(p3, "dihedral p3")?;
    let b0 = v_sub(p0, p1);
    let b1 = v_sub(p2, p1);
    let b2 = v_sub(p3, p2);

    let b1_norm = v_norm(b1);
    if b1_norm < 1e-12 {
        return Err(ConformerShiftError::InvalidGeometry(
            "central bond in dihedral has near-zero length".to_string(),
        ));
    }
    let b1_unit = v_scale(b1, 1.0 / b1_norm);
    let v = v_sub(b0, v_scale(b1_unit, v_dot(b0, b1_unit)));
    let w = v_sub(b2, v_scale(b1_unit, v_dot(b2, b1_unit)));
    if v_norm(v) < 1e-12 || v_norm(w) < 1e-12 {
        return Err(ConformerShiftError::InvalidGeometry(
            "collinear atoms in dihedral angle".to_string(),
        ));
    }
    let x = v_dot(v, w);
    let y = v_dot(v_cross(b1_unit, v), w);
    Ok(y.atan2(x).to_degrees())
}

/// Classic homonuclear aliphatic vicinal `3J(H,H)` Karplus relation (Hz):
/// `9.5 cos²(φ) - 1.6 cos(φ) + 1.8` (Karplus 1959; consistent with `stereospec.rs`).
///
/// Satisfies `3J(180°) > 3J(0°) > 3J(90°) > 0`.
pub fn karplus_3j_hh_hz(dihedral_deg: f64) -> Result<f64, ConformerShiftError> {
    if !dihedral_deg.is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(format!(
            "dihedral_deg must be finite, got {dihedral_deg}"
        )));
    }
    let cs = dihedral_deg.to_radians().cos();
    Ok(9.5 * cs * cs - 1.6 * cs + 1.8)
}

/// Substituent descriptor for the Haasnoot–de Leeuw–Altona (1980) generalized Karplus equation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VicinalSubstituent {
    /// Huggins electronegativity difference `Δχ_i = χ_i - χ_H`.
    pub delta_chi: f64,
    /// Orientation sign `ξ_i ∈ {+1.0, -1.0}` relative to the coupled proton (Newman projection).
    pub orientation_xi: f64,
}

impl VicinalSubstituent {
    pub fn new(delta_chi: f64, orientation_xi: f64) -> Result<Self, ConformerShiftError> {
        if !delta_chi.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(
                "delta_chi must be finite".to_string(),
            ));
        }
        if orientation_xi != 1.0 && orientation_xi != -1.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "orientation_xi must be exactly +1.0 or -1.0".to_string(),
            ));
        }
        Ok(Self {
            delta_chi,
            orientation_xi,
        })
    }
}

/// Huggins electronegativity difference `Δχ = χ_el - χ_H` (`χ_H = 2.20`) for common organic elements.
pub fn huggins_delta_chi(element: &str) -> f64 {
    match element.trim().to_ascii_lowercase().as_str() {
        "h" => 0.00,
        "c" => 0.40,
        "n" => 0.85,
        "o" => 1.30,
        "f" => 1.70,
        "si" => -0.30,
        "p" => 0.00,
        "s" => 0.40,
        "cl" => 1.00,
        "br" => 0.75,
        "i" => 0.45,
        _ => 0.40,
    }
}

/// Haasnoot–de Leeuw–Altona (1980) generalized Karplus equation for vicinal `3J(H,H)` (Hz):
///
/// `³J = P₁ cos²(φ) + P₂ cos(φ) + P₃ + Σ Δχ_i [P₄ + P₅ cos²(ξ_i φ + P₆ |Δχ_i|)]`
///
/// Uses the general Table 1 parameter set from Haasnoot et al., *Tetrahedron* **1980**, 36,
/// 2783–2792 (`P₁ = 13.86`, `P₂ = -0.81`, `P₃ = 0.0`, `P₄ = 0.56`, `P₅ = -2.32`, `P₆ = 17.9°`).
pub fn haasnoot_altona_3j_hh_hz(
    dihedral_deg: f64,
    substituents: &[VicinalSubstituent],
) -> Result<f64, ConformerShiftError> {
    const P1: f64 = 13.86;
    const P2: f64 = -0.81;
    const P3: f64 = 0.0;
    const P4: f64 = 0.56;
    const P5: f64 = -2.32;
    const P6_DEG: f64 = 17.9;

    if !dihedral_deg.is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(format!(
            "dihedral_deg must be finite, got {dihedral_deg}"
        )));
    }
    let phi = dihedral_deg.to_radians();
    let cos_phi = phi.cos();
    let mut j_hz = P1 * cos_phi * cos_phi + P2 * cos_phi + P3;
    for sub in substituents {
        if !sub.delta_chi.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(
                "substituent delta_chi must be finite".to_string(),
            ));
        }
        if sub.orientation_xi != 1.0 && sub.orientation_xi != -1.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "substituent orientation_xi must be +1.0 or -1.0".to_string(),
            ));
        }
        let arg = (sub.orientation_xi * dihedral_deg + P6_DEG * sub.delta_chi.abs()).to_radians();
        let cs = arg.cos();
        j_hz += sub.delta_chi * (P4 + P5 * cs * cs);
    }
    Ok(j_hz.max(0.0))
}

/// Grant–Cheney (1967) steric H···H non-bonded `13C` chemical-shift shielding delta (`ppm`):
///
/// `Δδ_γ = S(r_HH) * max(-10.0, -1680 * exp(-2.671 * max(r_HH, 1.80)) * max(cos θ_CH, 0))`
///
/// where `S(r)` is a `C¹`-continuous cubic Hermite switching taper equal to `1.0` for
/// `r <=` [`GRANT_CHENEY_SWITCH_START_ANGSTROM`] (`2.80 Å`), decaying smoothly with zero endpoint
/// derivatives via `1 - t²(3 - 2t)` (`t = (r - 2.80) / 0.40`) over `(2.80, 3.20) Å`, and equal
/// to `0.0` for `r >=` [`GRANT_CHENEY_CUTOFF_ANGSTROM`] (`3.20 Å`).
///
/// Preserves negative upfield γ-gauche shielding in close contacts (`r <= 2.80 Å`) while
/// eliminating the step discontinuity at the cutoff boundary.
pub fn grant_cheney_hh_steric_delta_ppm(
    r_hh_angstrom: f64,
    cos_ch_angle: f64,
) -> Result<f64, ConformerShiftError> {
    if !r_hh_angstrom.is_finite() || r_hh_angstrom <= 0.0 {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "r_hh_angstrom must be finite and > 0, got {r_hh_angstrom}"
        )));
    }
    if !cos_ch_angle.is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(
            "cos_ch_angle must be finite".to_string(),
        ));
    }
    if r_hh_angstrom >= GRANT_CHENEY_CUTOFF_ANGSTROM {
        return Ok(0.0);
    }
    let proj = cos_ch_angle.clamp(0.0, 1.0);
    if proj <= 0.0 {
        return Ok(0.0);
    }
    let switch = if r_hh_angstrom <= GRANT_CHENEY_SWITCH_START_ANGSTROM {
        1.0
    } else {
        let t = (r_hh_angstrom - GRANT_CHENEY_SWITCH_START_ANGSTROM)
            / (GRANT_CHENEY_CUTOFF_ANGSTROM - GRANT_CHENEY_SWITCH_START_ANGSTROM);
        1.0 - t * t * (3.0 - 2.0 * t)
    };
    let r_eff = r_hh_angstrom.max(GRANT_CHENEY_MIN_DIST_ANGSTROM);
    let raw = -GRANT_CHENEY_PREFACTOR_PPM * (-GRANT_CHENEY_DECAY_PER_A * r_eff).exp() * proj;
    let clamped = raw.clamp(-10.0, 0.0);
    Ok(clamped * switch)
}

/// Smooth γ-gauche `13C` shielding delta (`ppm`) parameterized by the `C_α–C_β–C_γ–X` torsion:
///
/// `Δδ_γ(φ) = -amplitude_ppm * cos²(φ / 2)`
///
/// Produces zero shift in the anti (`φ = ±180°`) conformation and strong upfield shielding in
/// the gauche (`φ = ±60°`, `-0.75 * amplitude_ppm`) conformation.
pub fn gamma_gauche_dihedral_delta_ppm(
    torsion_deg: f64,
    amplitude_ppm: f64,
) -> Result<f64, ConformerShiftError> {
    if !torsion_deg.is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(format!(
            "torsion_deg must be finite, got {torsion_deg}"
        )));
    }
    if !amplitude_ppm.is_finite() || amplitude_ppm < 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "amplitude_ppm must be finite and non-negative".to_string(),
        ));
    }
    let half_cos = (0.5 * torsion_deg.to_radians()).cos();
    Ok(-amplitude_ppm * half_cos * half_cos)
}

/// Strategy for combining γ-gauche `13C` steric terms from a 3D conformer's bond graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GammaGaucheMode {
    /// Use explicit H···H Grant–Cheney contact when both γ-terminal atoms carry explicit `H`
    /// atoms within `GRANT_CHENEY_CUTOFF_ANGSTROM`, otherwise fall back to the `C–X–X–Y`
    /// dihedral term.
    #[default]
    Auto,
    /// Use only the `C_α–C_β–C_γ–X` torsion term.
    DihedralOnly,
    /// Use only explicit H···H Grant–Cheney steric contacts.
    ExplicitHhOnly,
    /// Disable γ-gauche contributions.
    Disabled,
}

/// Compute per-atom γ-gauche `13C` shielding deltas (`ppm`) across all 3-bond paths
/// `a–b–c–d` where `a` is carbon and `d` is a non-hydrogen heavy atom.
pub fn conformer_gamma_gauche_c13_deltas(
    conformer: &Conformer3D,
    mode: GammaGaucheMode,
    amplitude_ppm: f64,
) -> Result<Vec<f64>, ConformerShiftError> {
    conformer.validate()?;
    if !amplitude_ppm.is_finite() || amplitude_ppm < 0.0 {
        return Err(ConformerShiftError::InvalidParameter(
            "amplitude_ppm must be finite and non-negative".to_string(),
        ));
    }
    let n = conformer.atoms.len();
    let mut deltas = vec![0.0; n];
    if mode == GammaGaucheMode::Disabled || conformer.bonds.is_empty() {
        return Ok(deltas);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bond in &conformer.bonds {
        adj[bond.atom_a].push(bond.atom_b);
        adj[bond.atom_b].push(bond.atom_a);
    }
    // Deduplicate γ-pairs `(a, d)` so fused/small rings do not double-count the same steric pair.
    let mut visited_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    for a in 0..n {
        if !conformer.atoms[a].is_carbon() {
            continue;
        }
        let h_on_a: Vec<usize> = adj[a]
            .iter()
            .copied()
            .filter(|&x| conformer.atoms[x].is_hydrogen())
            .collect();

        for &b in &adj[a] {
            if conformer.atoms[b].is_hydrogen() {
                continue;
            }
            for &c in &adj[b] {
                if c == a || conformer.atoms[c].is_hydrogen() {
                    continue;
                }
                for &d in &adj[c] {
                    if d == a || d == b || conformer.atoms[d].is_hydrogen() {
                        continue;
                    }
                    // Skip 1–2 and 1–3 pairs inside 3- or 4-membered rings.
                    if adj[a].contains(&d) || adj[b].contains(&d) || adj[c].contains(&a) {
                        continue;
                    }
                    if !visited_pairs.insert((a, d)) {
                        continue;
                    }

                    let h_on_d: Vec<usize> = adj[d]
                        .iter()
                        .copied()
                        .filter(|&x| conformer.atoms[x].is_hydrogen())
                        .collect();

                    let mut hh_delta: Option<f64> = None;
                    if mode != GammaGaucheMode::DihedralOnly
                        && !h_on_a.is_empty()
                        && !h_on_d.is_empty()
                    {
                        let mut best_upfield = 0.0_f64;
                        let mut saw_contact = false;
                        for &ha in &h_on_a {
                            let p_ca = conformer.atoms[a].coords_angstrom;
                            let p_ha = conformer.atoms[ha].coords_angstrom;
                            let ch_vec = v_sub(p_ha, p_ca);
                            let ch_len = v_norm(ch_vec);
                            if ch_len < 1e-12 {
                                continue;
                            }
                            let ch_unit = v_scale(ch_vec, 1.0 / ch_len);
                            for &hd in &h_on_d {
                                let p_hd = conformer.atoms[hd].coords_angstrom;
                                let hh_vec = v_sub(p_hd, p_ha);
                                let r_hh = v_norm(hh_vec);
                                if r_hh < GRANT_CHENEY_CUTOFF_ANGSTROM && r_hh > 1e-12 {
                                    let cos_ang = v_dot(ch_unit, v_scale(hh_vec, 1.0 / r_hh));
                                    let term = grant_cheney_hh_steric_delta_ppm(r_hh, cos_ang)?;
                                    if term < best_upfield {
                                        best_upfield = term;
                                        saw_contact = true;
                                    }
                                }
                            }
                        }
                        if saw_contact {
                            hh_delta = Some(best_upfield);
                        }
                    }

                    let contribution = match (mode, hh_delta) {
                        (GammaGaucheMode::ExplicitHhOnly, Some(val)) => val,
                        (GammaGaucheMode::ExplicitHhOnly, None) => 0.0,
                        (GammaGaucheMode::Auto, Some(val)) => val,
                        (GammaGaucheMode::Auto, None) | (GammaGaucheMode::DihedralOnly, _) => {
                            let torsion = compute_dihedral_deg(
                                conformer.atoms[a].coords_angstrom,
                                conformer.atoms[b].coords_angstrom,
                                conformer.atoms[c].coords_angstrom,
                                conformer.atoms[d].coords_angstrom,
                            )?;
                            gamma_gauche_dihedral_delta_ppm(torsion, amplitude_ppm)?
                        }
                        (GammaGaucheMode::Disabled, _) => 0.0,
                    };
                    deltas[a] += contribution;
                }
            }
        }
    }
    Ok(deltas)
}

// ============================================================================
// 5. Through-Space r^-6 NOE Contacts
// ============================================================================

/// Qualitative NOE intensity bin derived from effective `<r^-6>^(-1/6)` distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoeStrength {
    Strong,
    Medium,
    Weak,
    VeryWeak,
}

impl NoeStrength {
    pub fn from_distance_angstrom(r_eff: f64) -> Self {
        if r_eff <= 2.7 {
            Self::Strong
        } else if r_eff <= 3.5 {
            Self::Medium
        } else if r_eff <= 5.0 {
            Self::Weak
        } else {
            Self::VeryWeak
        }
    }
}

/// Boltzmann-averaged through-space `1H–1H` NOE contact summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoeContact {
    pub atom_i: usize,
    pub atom_j: usize,
    /// Boltzmann-averaged `<r^-6>` (`Å⁻⁶`).
    pub mean_inv_r6: f64,
    /// Effective NOE distance `r_eff = <r^-6>^(-1/6)` (`Å`).
    pub r_eff_angstrom: f64,
    /// Linearly Boltzmann-averaged distance `<r>` (`Å`) for comparison.
    pub linear_mean_distance_angstrom: f64,
    /// Shortest distance (`Å`) observed across all conformers.
    pub min_distance_angstrom: f64,
    pub strength: NoeStrength,
}

/// Compute Boltzmann-averaged through-space `<r^-6>` NOE contacts across a conformer ensemble,
/// keeping proton pairs whose effective distance satisfies `r_eff <= cutoff_angstrom`.
///
/// Output is deterministically sorted by `r_eff_angstrom` ascending, then `(atom_i, atom_j)`.
pub fn compute_ensemble_noe_contacts(
    ensemble: &ConformerEnsemble,
    temp_k: f64,
    cutoff_angstrom: f64,
) -> Result<Vec<NoeContact>, ConformerShiftError> {
    ensemble.validate()?;
    if !cutoff_angstrom.is_finite() || cutoff_angstrom <= 0.0 {
        return Err(ConformerShiftError::InvalidParameter(format!(
            "NOE cutoff_angstrom must be finite and > 0, got {cutoff_angstrom}"
        )));
    }
    let weights = ensemble.boltzmann_weights(temp_k)?;
    let n_atoms = ensemble.conformers[0].atoms.len();
    let h_indices: Vec<usize> = (0..n_atoms)
        .filter(|&i| ensemble.conformers[0].atoms[i].is_hydrogen())
        .collect();

    let mut contacts = Vec::new();
    for (p, &i) in h_indices.iter().enumerate() {
        for &j in h_indices.iter().skip(p + 1) {
            let mut mean_inv_r6 = 0.0;
            let mut linear_mean = 0.0;
            let mut min_dist = f64::INFINITY;
            for (conf, &w) in ensemble.conformers.iter().zip(weights.iter()) {
                let d_raw = v_dist(conf.atoms[i].coords_angstrom, conf.atoms[j].coords_angstrom);
                if d_raw < min_dist {
                    min_dist = d_raw;
                }
                linear_mean += w * d_raw;
                let r = d_raw.max(MIN_NOE_DIST_ANGSTROM);
                let inv_r2 = 1.0 / (r * r);
                mean_inv_r6 += w * inv_r2 * inv_r2 * inv_r2;
            }
            if mean_inv_r6 <= 0.0 || !mean_inv_r6.is_finite() {
                continue;
            }
            let r_eff = mean_inv_r6.powf(-1.0 / 6.0);
            if r_eff <= cutoff_angstrom {
                contacts.push(NoeContact {
                    atom_i: ensemble.conformers[0].atoms[i].atom_index,
                    atom_j: ensemble.conformers[0].atoms[j].atom_index,
                    mean_inv_r6,
                    r_eff_angstrom: r_eff,
                    linear_mean_distance_angstrom: linear_mean,
                    min_distance_angstrom: min_dist,
                    strength: NoeStrength::from_distance_angstrom(r_eff),
                });
            }
        }
    }

    contacts.sort_by(|a, b| {
        a.r_eff_angstrom
            .total_cmp(&b.r_eff_angstrom)
            .then_with(|| a.atom_i.cmp(&b.atom_i))
            .then_with(|| a.atom_j.cmp(&b.atom_j))
    });
    Ok(contacts)
}

// ============================================================================
// 6. Optional Pluggable 3D Neural Plugin via LazyModelRegistry
// ============================================================================

/// Provenance manifest embedded inside an optional external 3D conformer shift plugin bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConformerPluginManifest {
    pub format_version: String,
    pub plugin_id: String,
    pub architecture: String,
    pub weights_trained: bool,
    pub license: String,
    pub provenance: String,
}

impl ConformerPluginManifest {
    /// Validate manifest metadata and enforce the fail-closed `weights_trained` gate.
    pub fn validate(&self, require_trained: bool) -> Result<(), ConformerShiftError> {
        if self.format_version.trim() != CONFORMER_PLUGIN_FORMAT_V1 {
            return Err(ConformerShiftError::PluginManifestInvalid(format!(
                "unsupported plugin format_version '{}', expected '{}'",
                self.format_version, CONFORMER_PLUGIN_FORMAT_V1
            )));
        }
        if self.plugin_id.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "plugin_id must not be empty".to_string(),
            ));
        }
        if self.license.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "license must not be empty".to_string(),
            ));
        }
        if self.provenance.trim().is_empty() {
            return Err(ConformerShiftError::PluginManifestInvalid(
                "provenance must not be empty".to_string(),
            ));
        }
        if require_trained && !self.weights_trained {
            return Err(ConformerShiftError::LazyModel(
                LazyModelError::UntrainedWeights(format!(
                    "plugin '{}' carries untrained weights",
                    self.plugin_id
                )),
            ));
        }
        Ok(())
    }
}

/// Parse a JSON [`ConformerPluginManifest`] and reject untrained or malformed descriptors.
pub fn parse_conformer_plugin_manifest(
    bytes: &[u8],
    require_trained: bool,
) -> Result<ConformerPluginManifest, ConformerShiftError> {
    let json = std::str::from_utf8(bytes).map_err(|e| {
        ConformerShiftError::PluginManifestInvalid(format!("invalid UTF-8 manifest: {e}"))
    })?;
    let manifest: ConformerPluginManifest = serde_json::from_str(json).map_err(|e| {
        ConformerShiftError::PluginManifestInvalid(format!("invalid JSON manifest: {e}"))
    })?;
    manifest.validate(require_trained)?;
    Ok(manifest)
}

/// Build a [`LazyModelSpec`] for an external 3D conformer neural shift plugin bundle bounded by
/// `min(MAX_CONFORMER_PLUGIN_BYTES, MAX_LAZY_MODEL_BYTES)`.
pub fn conformer_plugin_lazy_spec(
    model_id: impl Into<String>,
    kind: LazyModelKind,
    filename: impl Into<String>,
    expected_sha256: impl Into<String>,
    license: impl Into<String>,
    source_url: impl Into<String>,
) -> LazyModelSpec {
    LazyModelSpec {
        kind,
        model_id: model_id.into(),
        format_version: CONFORMER_PLUGIN_FORMAT_V1.to_string(),
        expected_sha256: expected_sha256.into(),
        filename: filename.into(),
        max_bytes: MAX_CONFORMER_PLUGIN_BYTES.min(MAX_LAZY_MODEL_BYTES),
        license: license.into(),
        source_url: source_url.into(),
    }
}

/// Optional pluggable 3D neural residual shift predictor.
///
/// No neural weights are bundled with `nmr-core`; external plugins must load through
/// [`LazyConformerPluginHandle`] and [`LazyModelRegistry`] with SHA-256 verification and
/// `weights_trained() == true`.
pub trait ConformerShiftPlugin: Send + Sync {
    /// Human-readable plugin identifier.
    fn plugin_id(&self) -> &str;

    /// Returns `true` only when the plugin carries verified, trained weights.
    fn weights_trained(&self) -> bool;

    /// Optional manifest describing plugin provenance and licensing.
    fn manifest(&self) -> Option<&ConformerPluginManifest> {
        None
    }

    /// Predict per-atom residual shift adjustments (`ppm`) for one 3D conformer.
    fn predict_conformer_residuals(
        &self,
        conformer: &Conformer3D,
    ) -> Result<Vec<f64>, ConformerShiftError>;
}

/// Fail-closed lazy handle owning an optional verified [`ConformerShiftPlugin`].
pub struct LazyConformerPluginHandle {
    model_id: String,
    plugin: Option<Box<dyn ConformerShiftPlugin>>,
}

impl LazyConformerPluginHandle {
    /// Create an unloaded plugin handle referencing `model_id` in a [`LazyModelRegistry`].
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            plugin: None,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn is_loaded(&self) -> bool {
        self.plugin.is_some()
    }

    pub fn loaded_plugin_id(&self) -> Option<&str> {
        self.plugin.as_deref().map(ConformerShiftPlugin::plugin_id)
    }

    /// Query the underlying [`LazyModelRegistry`] verification state for this handle.
    pub fn registry_state(&self, registry: &LazyModelRegistry) -> LazyModelState {
        registry.state(&self.model_id)
    }

    /// Unload the plugin instance from memory.
    pub fn unload(&mut self) {
        self.plugin = None;
    }

    /// Verify raw bundle bytes through [`LazyModelRegistry`], parse the plugin via `parser`,
    /// and enforce fail-closed `weights_trained` / manifest validation.
    pub fn load_from_bytes(
        &mut self,
        registry: &mut LazyModelRegistry,
        bytes: Vec<u8>,
        parser: impl FnOnce(&[u8]) -> Result<Box<dyn ConformerShiftPlugin>, ConformerShiftError>,
    ) -> Result<(), ConformerShiftError> {
        self.plugin = None;
        let verified = registry.load_from_bytes(&self.model_id, bytes)?;
        let plugin = parser(&verified.bytes)?;
        validate_loaded_plugin(plugin.as_ref())?;
        self.plugin = Some(plugin);
        Ok(())
    }

    /// Safely load and SHA-256-verify a plugin bundle from `cache_dir` via
    /// [`LazyModelRegistry`], then parse and enforce fail-closed `weights_trained` validation.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_cache_dir(
        &mut self,
        registry: &mut LazyModelRegistry,
        cache_dir: &std::path::Path,
        parser: impl FnOnce(&[u8]) -> Result<Box<dyn ConformerShiftPlugin>, ConformerShiftError>,
    ) -> Result<(), ConformerShiftError> {
        self.plugin = None;
        let verified = registry.load_from_cache_dir(&self.model_id, cache_dir)?;
        let plugin = parser(&verified.bytes)?;
        validate_loaded_plugin(plugin.as_ref())?;
        self.plugin = Some(plugin);
        Ok(())
    }

    /// Predict per-atom residual shifts (`ppm`) for `conformer`, failing closed when unloaded,
    /// untrained, or returning wrong length / non-finite values.
    pub fn predict_conformer_residuals(
        &self,
        conformer: &Conformer3D,
    ) -> Result<Vec<f64>, ConformerShiftError> {
        let Some(plugin) = self.plugin.as_deref() else {
            return Err(ConformerShiftError::PluginUnavailable(format!(
                "plugin '{}' is not loaded in LazyModelRegistry",
                self.model_id
            )));
        };
        validate_loaded_plugin(plugin)?;
        let residuals = plugin.predict_conformer_residuals(conformer)?;
        if residuals.len() != conformer.atoms.len() {
            return Err(ConformerShiftError::PluginInvalidOutput(format!(
                "expected {} residuals, got {}",
                conformer.atoms.len(),
                residuals.len()
            )));
        }
        for (idx, &r) in residuals.iter().enumerate() {
            if !r.is_finite() {
                return Err(ConformerShiftError::PluginInvalidOutput(format!(
                    "non-finite residual at atom index {idx}: {r}"
                )));
            }
        }
        Ok(residuals)
    }
}

fn validate_loaded_plugin(plugin: &dyn ConformerShiftPlugin) -> Result<(), ConformerShiftError> {
    if !plugin.weights_trained() {
        return Err(ConformerShiftError::LazyModel(
            LazyModelError::UntrainedWeights(format!(
                "plugin '{}' reports weights_trained == false",
                plugin.plugin_id()
            )),
        ));
    }
    if let Some(manifest) = plugin.manifest() {
        manifest.validate(true)?;
    }
    Ok(())
}

// ============================================================================
// 7. Ensemble Shift Prediction
// ============================================================================

/// Configuration for [`predict_conformer_ensemble_shifts`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsembleShiftConfig {
    pub temp_k: f64,
    pub ring_current_cutoff_angstrom: f64,
    pub anisotropy_cutoff_angstrom: f64,
    pub ring_current_scale: f64,
    pub anisotropy_scale: f64,
    pub gamma_gauche_mode: GammaGaucheMode,
    pub gamma_gauche_amplitude_ppm: f64,
    pub include_c13_ring_current: bool,
    pub include_c13_anisotropy: bool,
    /// Calibrated base predictive uncertainty (`ppm`) for `1H` shifts when not overridden.
    pub base_sigma_h1_ppm: f64,
    /// Calibrated base predictive uncertainty (`ppm`) for `13C` shifts when not overridden.
    pub base_sigma_c13_ppm: f64,
    /// Calibrated base predictive uncertainty (`ppm`) for other nuclei.
    pub base_sigma_other_ppm: f64,
    /// Optional per-atom base uncertainty override (`ppm`), length matching `atoms.len()`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_sigma_overrides_ppm: Option<Vec<f64>>,
    /// Small epistemic variance floor (`ppm`) guaranteeing strictly positive `±σ`.
    pub epistemic_floor_ppm: f64,
}

impl Default for EnsembleShiftConfig {
    fn default() -> Self {
        Self {
            temp_k: DEFAULT_TEMPERATURE_K,
            ring_current_cutoff_angstrom: DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM,
            anisotropy_cutoff_angstrom: DEFAULT_ANISOTROPY_CUTOFF_ANGSTROM,
            ring_current_scale: 1.0,
            anisotropy_scale: 1.0,
            gamma_gauche_mode: GammaGaucheMode::Auto,
            gamma_gauche_amplitude_ppm: DEFAULT_GAMMA_GAUCHE_AMPLITUDE_PPM,
            include_c13_ring_current: true,
            include_c13_anisotropy: true,
            base_sigma_h1_ppm: 0.185,
            base_sigma_c13_ppm: 2.306,
            base_sigma_other_ppm: 1.0,
            base_sigma_overrides_ppm: None,
            epistemic_floor_ppm: 0.02,
        }
    }
}

/// Boltzmann-averaged chemical-shift prediction and uncertainty breakdown for a single atom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsembleAtomShift {
    pub atom_index: usize,
    pub element: String,
    pub nucleus: Option<NmrNucleus>,
    pub base_shift_ppm: f64,
    pub mean_ring_current_ppm: f64,
    pub mean_anisotropy_ppm: f64,
    pub mean_gamma_gauche_ppm: f64,
    pub mean_plugin_residual_ppm: f64,
    pub mean_shift_ppm: f64,
    pub conformer_variance_ppm2: f64,
    pub conformer_std_ppm: f64,
    pub epistemic_sigma_ppm: f64,
    pub shift_source: ShiftSource,
    pub per_conformer_shifts_ppm: Vec<f64>,
}

/// Full Boltzmann-averaged chemical-shift prediction across a 3D conformer ensemble.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsembleShiftPrediction {
    pub temperature_k: f64,
    pub boltzmann_weights: Vec<f64>,
    pub atom_shifts: Vec<EnsembleAtomShift>,
    pub plugin_id: Option<String>,
}

/// Predict Boltzmann-averaged chemical shifts combining base 2D/reference shifts with 3D
/// Haigh–Mallion ring currents, McConnell magnetic anisotropy, Grant–Cheney γ-gauche `13C`
/// shielding, and an optional verified [`LazyConformerPluginHandle`].
pub fn predict_conformer_ensemble_shifts(
    ensemble: &ConformerEnsemble,
    base_shifts_ppm: &[f64],
    config: &EnsembleShiftConfig,
    plugin: Option<&LazyConformerPluginHandle>,
) -> Result<EnsembleShiftPrediction, ConformerShiftError> {
    ensemble.validate()?;
    let n_atoms = ensemble.conformers[0].atoms.len();
    if base_shifts_ppm.len() != n_atoms {
        return Err(ConformerShiftError::MismatchedLength {
            context: "base_shifts_ppm".to_string(),
            expected: n_atoms,
            actual: base_shifts_ppm.len(),
        });
    }
    for (idx, &s) in base_shifts_ppm.iter().enumerate() {
        if !s.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "base_shifts_ppm[{idx}] is not finite: {s}"
            )));
        }
    }
    validate_ensemble_config(config, n_atoms)?;

    let weights = ensemble.boltzmann_weights(config.temp_k)?;
    let n_conf = ensemble.conformers.len();

    // Precompute per-conformer γ-gauche deltas and optional verified plugin residuals.
    let mut gg_by_conf = Vec::with_capacity(n_conf);
    let mut plugin_by_conf = Vec::with_capacity(n_conf);
    for conf in &ensemble.conformers {
        gg_by_conf.push(conformer_gamma_gauche_c13_deltas(
            conf,
            config.gamma_gauche_mode,
            config.gamma_gauche_amplitude_ppm,
        )?);
        if let Some(handle) = plugin {
            plugin_by_conf.push(Some(handle.predict_conformer_residuals(conf)?));
        } else {
            plugin_by_conf.push(None);
        }
    }

    let shift_source = if plugin.is_some() {
        ShiftSource::Gnn
    } else {
        ShiftSource::Ensemble
    };
    let plugin_id = plugin
        .and_then(LazyConformerPluginHandle::loaded_plugin_id)
        .map(str::to_string);

    let mut atom_shifts = Vec::with_capacity(n_atoms);
    for i in 0..n_atoms {
        let atom0 = &ensemble.conformers[0].atoms[i];
        let is_h = atom0.is_hydrogen();
        let is_c = atom0.is_carbon();
        let nucleus = if is_h {
            Some(NmrNucleus::H1)
        } else if is_c {
            Some(NmrNucleus::C13)
        } else {
            None
        };
        let base = base_shifts_ppm[i];

        let mut mean_rc = 0.0;
        let mut mean_aniso = 0.0;
        let mut mean_gg = 0.0;
        let mut mean_plug = 0.0;
        let mut mean_shift = 0.0;
        let mut per_conf = Vec::with_capacity(n_conf);

        for k in 0..n_conf {
            let conf = &ensemble.conformers[k];
            let w = weights[k];
            let atom_k = &conf.atoms[i];
            let apply_rc = is_h || (is_c && config.include_c13_ring_current);
            let apply_aniso = is_h || (is_c && config.include_c13_anisotropy);

            let rc = if apply_rc {
                config.ring_current_scale
                    * total_ring_current_ppm_with_bonds(
                        conf,
                        i,
                        config.ring_current_cutoff_angstrom,
                    )?
            } else {
                0.0
            };
            let aniso = if apply_aniso {
                config.anisotropy_scale
                    * total_anisotropy_ppm(
                        &conf.anisotropic_groups,
                        atom_k.coords_angstrom,
                        atom_k.atom_index,
                        config.anisotropy_cutoff_angstrom,
                    )?
            } else {
                0.0
            };
            let gg = if is_c { gg_by_conf[k][i] } else { 0.0 };
            let plug = plugin_by_conf[k].as_deref().map_or(0.0, |v| v[i]);

            let shift_k = base + rc + aniso + gg + plug;
            mean_rc += w * rc;
            mean_aniso += w * aniso;
            mean_gg += w * gg;
            mean_plug += w * plug;
            mean_shift += w * shift_k;
            per_conf.push(shift_k);
        }

        let mut var = 0.0;
        for (&s_k, &w) in per_conf.iter().zip(weights.iter()) {
            let diff = s_k - mean_shift;
            var += w * diff * diff;
        }
        let std_dev = var.max(0.0).sqrt();
        let base_sigma = config.base_sigma_overrides_ppm.as_deref().map_or(
            match nucleus {
                Some(NmrNucleus::H1) => config.base_sigma_h1_ppm,
                Some(NmrNucleus::C13) => config.base_sigma_c13_ppm,
                None => config.base_sigma_other_ppm,
            },
            |ov| ov[i],
        );
        let epistemic_sigma =
            (base_sigma * base_sigma + var.max(0.0) + config.epistemic_floor_ppm.powi(2)).sqrt();

        atom_shifts.push(EnsembleAtomShift {
            atom_index: atom0.atom_index,
            element: atom0.element.clone(),
            nucleus,
            base_shift_ppm: base,
            mean_ring_current_ppm: mean_rc,
            mean_anisotropy_ppm: mean_aniso,
            mean_gamma_gauche_ppm: mean_gg,
            mean_plugin_residual_ppm: mean_plug,
            mean_shift_ppm: mean_shift,
            conformer_variance_ppm2: var.max(0.0),
            conformer_std_ppm: std_dev,
            epistemic_sigma_ppm: epistemic_sigma,
            shift_source,
            per_conformer_shifts_ppm: per_conf,
        });
    }

    Ok(EnsembleShiftPrediction {
        temperature_k: config.temp_k,
        boltzmann_weights: weights,
        atom_shifts,
        plugin_id,
    })
}

fn validate_ensemble_config(
    config: &EnsembleShiftConfig,
    n_atoms: usize,
) -> Result<(), ConformerShiftError> {
    if !config.temp_k.is_finite() || config.temp_k <= 0.0 {
        return Err(ConformerShiftError::InvalidTemperature(format!(
            "config.temp_k must be finite and > 0, got {}",
            config.temp_k
        )));
    }
    for (name, val) in [
        (
            "ring_current_cutoff_angstrom",
            config.ring_current_cutoff_angstrom,
        ),
        (
            "anisotropy_cutoff_angstrom",
            config.anisotropy_cutoff_angstrom,
        ),
    ] {
        if !val.is_finite() || val <= 0.0 {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{name} must be finite and > 0, got {val}"
            )));
        }
    }
    for (name, val) in [
        ("ring_current_scale", config.ring_current_scale),
        ("anisotropy_scale", config.anisotropy_scale),
        (
            "gamma_gauche_amplitude_ppm",
            config.gamma_gauche_amplitude_ppm,
        ),
        ("base_sigma_h1_ppm", config.base_sigma_h1_ppm),
        ("base_sigma_c13_ppm", config.base_sigma_c13_ppm),
        ("base_sigma_other_ppm", config.base_sigma_other_ppm),
        ("epistemic_floor_ppm", config.epistemic_floor_ppm),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{name} must be finite and >= 0, got {val}"
            )));
        }
    }
    if let Some(overrides) = config.base_sigma_overrides_ppm.as_deref() {
        if overrides.len() != n_atoms {
            return Err(ConformerShiftError::MismatchedLength {
                context: "base_sigma_overrides_ppm".to_string(),
                expected: n_atoms,
                actual: overrides.len(),
            });
        }
        for (idx, &v) in overrides.iter().enumerate() {
            if !v.is_finite() || v < 0.0 {
                return Err(ConformerShiftError::InvalidParameter(format!(
                    "base_sigma_overrides_ppm[{idx}] must be finite and >= 0, got {v}"
                )));
            }
        }
    }
    Ok(())
}

// ============================================================================
// 8. DP4 (Smith & Goodman 2010) & DP4+ (Grimblat et al. 2015)
// ============================================================================

/// Mode selection for stereoisomer Bayesian assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Dp4Mode {
    /// Classic scaled Student-t `DP4` (Smith & Goodman, *J. Am. Chem. Soc.* 2010).
    #[default]
    Dp4,
    /// Combined scaled + unscaled Student-t `DP4+` (Grimblat et al., *J. Org. Chem.* 2015).
    Dp4Plus,
}

/// Student-t error-distribution parameters `(mu, sigma, nu)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StudentTErrorParams {
    pub mu_ppm: f64,
    pub sigma_ppm: f64,
    pub nu: f64,
}

impl StudentTErrorParams {
    fn validate(&self, label: &str) -> Result<(), ConformerShiftError> {
        if !self.mu_ppm.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "{label}.mu_ppm is not finite"
            )));
        }
        if !self.sigma_ppm.is_finite() || self.sigma_ppm <= 0.0 {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.sigma_ppm must be finite and > 0, got {}",
                self.sigma_ppm
            )));
        }
        if !self.nu.is_finite() || self.nu <= 0.0 {
            return Err(ConformerShiftError::InvalidParameter(format!(
                "{label}.nu must be finite and > 0, got {}",
                self.nu
            )));
        }
        Ok(())
    }
}

/// Configuration and calibrated Student-t error parameters for [`compute_dp4_probabilities`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dp4Config {
    pub mode: Dp4Mode,
    /// Scaled `1H` Student-t parameters (Smith & Goodman 2010 defaults: `σ = 0.185, ν = 14.18`).
    pub h1_scaled: StudentTErrorParams,
    /// Scaled `13C` Student-t parameters (Smith & Goodman 2010 defaults: `σ = 2.306, ν = 11.38`).
    pub c13_scaled: StudentTErrorParams,
    /// Unscaled `1H` Student-t parameters used in `DP4+` mode.
    pub h1_unscaled: StudentTErrorParams,
    /// Unscaled `13C` Student-t parameters used in `DP4+` mode.
    pub c13_unscaled: StudentTErrorParams,
    /// Log-likelihood weight on the scaled term (`DP4+`: `1.0`).
    pub scaled_weight: f64,
    /// Log-likelihood weight on the unscaled term (`DP4+`: `1.0`).
    pub unscaled_weight: f64,
}

impl Default for Dp4Config {
    fn default() -> Self {
        Self::dp4()
    }
}

impl Dp4Config {
    /// Default Smith & Goodman (2010) `DP4` parameters.
    pub fn dp4() -> Self {
        Self {
            mode: Dp4Mode::Dp4,
            h1_scaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 0.185,
                nu: 14.18,
            },
            c13_scaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 2.306,
                nu: 11.38,
            },
            h1_unscaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 0.180,
                nu: 11.40,
            },
            c13_unscaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 2.200,
                nu: 11.40,
            },
            scaled_weight: 1.0,
            unscaled_weight: 0.0,
        }
    }

    /// Default Grimblat, Zanardi & Sarotti (2015) `DP4+` parameters (combined scaled + unscaled).
    pub fn dp4_plus() -> Self {
        Self {
            mode: Dp4Mode::Dp4Plus,
            h1_scaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 0.140,
                nu: 11.40,
            },
            c13_scaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 1.980,
                nu: 11.40,
            },
            h1_unscaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 0.180,
                nu: 11.40,
            },
            c13_unscaled: StudentTErrorParams {
                mu_ppm: 0.0,
                sigma_ppm: 2.200,
                nu: 11.40,
            },
            scaled_weight: 1.0,
            unscaled_weight: 1.0,
        }
    }

    fn validate(&self) -> Result<(), ConformerShiftError> {
        self.h1_scaled.validate("h1_scaled")?;
        self.c13_scaled.validate("c13_scaled")?;
        self.h1_unscaled.validate("h1_unscaled")?;
        self.c13_unscaled.validate("c13_unscaled")?;
        if !self.scaled_weight.is_finite() || self.scaled_weight < 0.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "scaled_weight must be finite and >= 0".to_string(),
            ));
        }
        if !self.unscaled_weight.is_finite() || self.unscaled_weight < 0.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "unscaled_weight must be finite and >= 0".to_string(),
            ));
        }
        if self.mode == Dp4Mode::Dp4 && self.scaled_weight <= 0.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "DP4 requires scaled_weight > 0".to_string(),
            ));
        }
        if self.mode == Dp4Mode::Dp4Plus && (self.scaled_weight + self.unscaled_weight) <= 0.0 {
            return Err(ConformerShiftError::InvalidParameter(
                "DP4+ requires scaled_weight + unscaled_weight > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Candidate stereoisomer with predicted `1H` and `13C` chemical shifts (`ppm`) aligned to the
/// experimental shift arrays passed to [`compute_dp4_probabilities`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dp4Candidate {
    pub id: String,
    pub h1_shifts_ppm: Vec<f64>,
    pub c13_shifts_ppm: Vec<f64>,
}

impl Dp4Candidate {
    pub fn new(id: impl Into<String>, h1_shifts_ppm: Vec<f64>, c13_shifts_ppm: Vec<f64>) -> Self {
        Self {
            id: id.into(),
            h1_shifts_ppm,
            c13_shifts_ppm,
        }
    }
}

/// Error statistics and linear-scaling parameters for one candidate and one nucleus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dp4NucleusStats {
    pub scale_slope: f64,
    pub scale_intercept: f64,
    pub scaled_rmse_ppm: f64,
    pub scaled_mae_ppm: f64,
    pub unscaled_rmse_ppm: f64,
    pub unscaled_mae_ppm: f64,
    pub max_abs_scaled_error_ppm: f64,
    pub log_likelihood_scaled: f64,
    pub log_likelihood_unscaled: f64,
}

/// Per-candidate diagnostic summary returned by [`compute_dp4_probabilities`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dp4CandidateDiagnostics {
    pub id: String,
    pub h1_stats: Option<Dp4NucleusStats>,
    pub c13_stats: Option<Dp4NucleusStats>,
    pub total_log_likelihood: f64,
}

/// Posterior stereoisomer assignment probabilities and per-candidate diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dp4Result {
    pub mode: Dp4Mode,
    pub probabilities: Vec<f64>,
    pub h1_probabilities: Option<Vec<f64>>,
    pub c13_probabilities: Option<Vec<f64>>,
    pub scaled_probabilities: Option<Vec<f64>>,
    pub unscaled_probabilities: Option<Vec<f64>>,
    pub candidate_diagnostics: Vec<Dp4CandidateDiagnostics>,
    pub best_candidate_index: usize,
}

/// Compute `DP4` (Smith & Goodman 2010) or `DP4+` (Grimblat et al. 2015) posterior probabilities
/// across candidate stereoisomers given aligned experimental `1H` and `13C` chemical shifts.
///
/// Guarantees posteriors sum strictly to `1.0 ± 1e-12` and rejects `NaN`/non-finite, empty, or
/// mismatched inputs cleanly.
pub fn compute_dp4_probabilities(
    candidates: &[Dp4Candidate],
    exp_h1_ppm: &[f64],
    exp_c13_ppm: &[f64],
    config: &Dp4Config,
) -> Result<Dp4Result, ConformerShiftError> {
    config.validate()?;
    if candidates.is_empty() {
        return Err(ConformerShiftError::EmptyInput(
            "candidates must not be empty".to_string(),
        ));
    }
    if exp_h1_ppm.is_empty() && exp_c13_ppm.is_empty() {
        return Err(ConformerShiftError::EmptyInput(
            "at least one of exp_h1_ppm or exp_c13_ppm must be non-empty".to_string(),
        ));
    }
    for (idx, &v) in exp_h1_ppm.iter().enumerate() {
        if !v.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "exp_h1_ppm[{idx}] is not finite: {v}"
            )));
        }
    }
    for (idx, &v) in exp_c13_ppm.iter().enumerate() {
        if !v.is_finite() {
            return Err(ConformerShiftError::NonFiniteValue(format!(
                "exp_c13_ppm[{idx}] is not finite: {v}"
            )));
        }
    }

    let n_cand = candidates.len();
    let mut ll_h1_scaled = vec![0.0; n_cand];
    let mut ll_h1_unscaled = vec![0.0; n_cand];
    let mut ll_c13_scaled = vec![0.0; n_cand];
    let mut ll_c13_unscaled = vec![0.0; n_cand];
    let mut ll_h1_total = vec![0.0; n_cand];
    let mut ll_c13_total = vec![0.0; n_cand];
    let mut ll_scaled_total = vec![0.0; n_cand];
    let mut ll_unscaled_total = vec![0.0; n_cand];
    let mut ll_total = vec![0.0; n_cand];
    let mut diagnostics = Vec::with_capacity(n_cand);

    let (w_scaled, w_unscaled) = match config.mode {
        Dp4Mode::Dp4 => (config.scaled_weight, 0.0),
        Dp4Mode::Dp4Plus => (config.scaled_weight, config.unscaled_weight),
    };

    for (k, cand) in candidates.iter().enumerate() {
        let h1_stats = if !exp_h1_ppm.is_empty() {
            if cand.h1_shifts_ppm.len() != exp_h1_ppm.len() {
                return Err(ConformerShiftError::MismatchedLength {
                    context: format!("candidate '{}' h1_shifts_ppm", cand.id),
                    expected: exp_h1_ppm.len(),
                    actual: cand.h1_shifts_ppm.len(),
                });
            }
            for (idx, &v) in cand.h1_shifts_ppm.iter().enumerate() {
                if !v.is_finite() {
                    return Err(ConformerShiftError::NonFiniteValue(format!(
                        "candidate '{}' h1_shifts_ppm[{idx}] is not finite: {v}",
                        cand.id
                    )));
                }
            }
            let st = eval_dp4_nucleus_stats(
                &cand.h1_shifts_ppm,
                exp_h1_ppm,
                config.h1_scaled,
                config.h1_unscaled,
            )?;
            ll_h1_scaled[k] = st.log_likelihood_scaled;
            ll_h1_unscaled[k] = st.log_likelihood_unscaled;
            ll_h1_total[k] =
                w_scaled * st.log_likelihood_scaled + w_unscaled * st.log_likelihood_unscaled;
            Some(st)
        } else {
            None
        };

        let c13_stats = if !exp_c13_ppm.is_empty() {
            if cand.c13_shifts_ppm.len() != exp_c13_ppm.len() {
                return Err(ConformerShiftError::MismatchedLength {
                    context: format!("candidate '{}' c13_shifts_ppm", cand.id),
                    expected: exp_c13_ppm.len(),
                    actual: cand.c13_shifts_ppm.len(),
                });
            }
            for (idx, &v) in cand.c13_shifts_ppm.iter().enumerate() {
                if !v.is_finite() {
                    return Err(ConformerShiftError::NonFiniteValue(format!(
                        "candidate '{}' c13_shifts_ppm[{idx}] is not finite: {v}",
                        cand.id
                    )));
                }
            }
            let st = eval_dp4_nucleus_stats(
                &cand.c13_shifts_ppm,
                exp_c13_ppm,
                config.c13_scaled,
                config.c13_unscaled,
            )?;
            ll_c13_scaled[k] = st.log_likelihood_scaled;
            ll_c13_unscaled[k] = st.log_likelihood_unscaled;
            ll_c13_total[k] =
                w_scaled * st.log_likelihood_scaled + w_unscaled * st.log_likelihood_unscaled;
            Some(st)
        } else {
            None
        };

        ll_scaled_total[k] = ll_h1_scaled[k] + ll_c13_scaled[k];
        ll_unscaled_total[k] = ll_h1_unscaled[k] + ll_c13_unscaled[k];
        ll_total[k] = ll_h1_total[k] + ll_c13_total[k];

        diagnostics.push(Dp4CandidateDiagnostics {
            id: cand.id.clone(),
            h1_stats,
            c13_stats,
            total_log_likelihood: ll_total[k],
        });
    }

    let probabilities = log_softmax_checked(&ll_total)?;
    let h1_probabilities = if !exp_h1_ppm.is_empty() {
        Some(log_softmax_checked(&ll_h1_total)?)
    } else {
        None
    };
    let c13_probabilities = if !exp_c13_ppm.is_empty() {
        Some(log_softmax_checked(&ll_c13_total)?)
    } else {
        None
    };
    let scaled_probabilities = Some(log_softmax_checked(&ll_scaled_total)?);
    let unscaled_probabilities = if config.mode == Dp4Mode::Dp4Plus {
        Some(log_softmax_checked(&ll_unscaled_total)?)
    } else {
        None
    };

    let mut best_candidate_index = 0usize;
    let mut best_prob = f64::NEG_INFINITY;
    for (idx, &p) in probabilities.iter().enumerate() {
        if p > best_prob {
            best_prob = p;
            best_candidate_index = idx;
        }
    }

    Ok(Dp4Result {
        mode: config.mode,
        probabilities,
        h1_probabilities,
        c13_probabilities,
        scaled_probabilities,
        unscaled_probabilities,
        candidate_diagnostics: diagnostics,
        best_candidate_index,
    })
}

fn eval_dp4_nucleus_stats(
    calc: &[f64],
    exp: &[f64],
    scaled_params: StudentTErrorParams,
    unscaled_params: StudentTErrorParams,
) -> Result<Dp4NucleusStats, ConformerShiftError> {
    let n = exp.len();
    let (slope, intercept) = fit_linear_scaling(calc, exp);

    let mut ll_scaled = 0.0;
    let mut ll_unscaled = 0.0;
    let mut sum_sq_s = 0.0;
    let mut sum_abs_s = 0.0;
    let mut sum_sq_u = 0.0;
    let mut sum_abs_u = 0.0;
    let mut max_abs_s = 0.0_f64;

    for (&c, &e) in calc.iter().zip(exp.iter()) {
        let scaled_c = if slope.abs() > 1e-9 {
            (c - intercept) / slope
        } else {
            c - intercept
        };
        let err_s = scaled_c - e;
        let err_u = c - e;

        sum_sq_s += err_s * err_s;
        sum_abs_s += err_s.abs();
        sum_sq_u += err_u * err_u;
        sum_abs_u += err_u.abs();
        if err_s.abs() > max_abs_s {
            max_abs_s = err_s.abs();
        }

        let t_s = (err_s - scaled_params.mu_ppm).abs() / scaled_params.sigma_ppm;
        let t_u = (err_u - unscaled_params.mu_ppm).abs() / unscaled_params.sigma_ppm;
        ll_scaled += student_t_log_survival(t_s, scaled_params.nu)?;
        ll_unscaled += student_t_log_survival(t_u, unscaled_params.nu)?;
    }

    let inv_n = 1.0 / (n as f64);
    Ok(Dp4NucleusStats {
        scale_slope: slope,
        scale_intercept: intercept,
        scaled_rmse_ppm: (sum_sq_s * inv_n).sqrt(),
        scaled_mae_ppm: sum_abs_s * inv_n,
        unscaled_rmse_ppm: (sum_sq_u * inv_n).sqrt(),
        unscaled_mae_ppm: sum_abs_u * inv_n,
        max_abs_scaled_error_ppm: max_abs_s,
        log_likelihood_scaled: ll_scaled,
        log_likelihood_unscaled: ll_unscaled,
    })
}

/// Ordinary least squares fit `calc = slope * exp + intercept` (Smith & Goodman 2010).
///
/// Falls back cleanly to mean-offset scaling `(1.0, mean_calc - mean_exp)` when fewer than two
/// distinct experimental shifts exist or the fit would invert/collapse.
fn fit_linear_scaling(calc: &[f64], exp: &[f64]) -> (f64, f64) {
    let n = exp.len();
    if n < 2 {
        let offset = if n == 1 { calc[0] - exp[0] } else { 0.0 };
        return (1.0, offset);
    }
    let inv_n = 1.0 / (n as f64);
    let mean_e: f64 = exp.iter().sum::<f64>() * inv_n;
    let mean_c: f64 = calc.iter().sum::<f64>() * inv_n;
    let mut s_ee = 0.0;
    let mut s_ec = 0.0;
    for (&e, &c) in exp.iter().zip(calc.iter()) {
        let de = e - mean_e;
        s_ee += de * de;
        s_ec += de * (c - mean_c);
    }
    if s_ee < 1e-12 {
        return (1.0, mean_c - mean_e);
    }
    let slope = s_ec / s_ee;
    if !slope.is_finite() || slope <= 1e-6 {
        return (1.0, mean_c - mean_e);
    }
    let intercept = mean_c - slope * mean_e;
    if !intercept.is_finite() {
        return (1.0, mean_c - mean_e);
    }
    (slope, intercept)
}

/// Compute `ln P(T_ν >= |t|) = ln(0.5 * I_x(ν/2, 1/2))` where `x = ν / (ν + t²)`, exact and
/// overflow/underflow-safe even for extreme `|t|` (e.g., `|t| = 1e4`).
fn student_t_log_survival(abs_t: f64, nu: f64) -> Result<f64, ConformerShiftError> {
    if !abs_t.is_finite() || !nu.is_finite() || nu <= 0.0 {
        return Err(ConformerShiftError::NonFiniteValue(
            "invalid argument to student_t_log_survival".to_string(),
        ));
    }
    if abs_t == 0.0 {
        return Ok((0.5_f64).ln());
    }
    let a = 0.5 * nu;
    let b = 0.5;
    let t2 = abs_t * abs_t;
    let x = nu / (nu + t2);
    let ln_reg = if x < (a + 1.0) / (a + b + 2.0) {
        // Compute log(I_x(a, b)) directly in log-space to avoid underflow when x -> 0.
        let ln_pref =
            a * x.ln() + b * (1.0 - x).max(f64::MIN_POSITIVE).ln() - ln_beta(a, b) - a.ln();
        let cf = beta_continued_fraction(a, b, x);
        ln_pref + cf.max(f64::MIN_POSITIVE).ln()
    } else {
        // Near x -> 1, use the exact complement I_x(a, b) = 1 - I_{1-x}(b, a).
        let omx = t2 / (nu + t2);
        let ln_pref = b * omx.ln() + a * x.ln() - ln_beta(b, a) - b.ln();
        let cf = beta_continued_fraction(b, a, omx);
        let comp = (ln_pref + cf.max(f64::MIN_POSITIVE).ln())
            .exp()
            .clamp(0.0, 1.0);
        (1.0 - comp).max(f64::MIN_POSITIVE).ln()
    };
    Ok((0.5_f64).ln() + ln_reg)
}

#[inline]
fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// Lanczos `g = 7` approximation to `ln(Γ(z))` for `z > 0` (`< 1e-14` relative error).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return (PI / (PI * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    let zm = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm + (i as f64));
    }
    let t = zm + 7.5;
    0.5 * (2.0 * PI).ln() + (zm + 0.5) * t.ln() - t + x.ln()
}

/// Modified Lentz continued fraction for the regularized incomplete beta function.
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 1.0e-14;
    const FP_MIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FP_MIN {
        d = FP_MIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FP_MIN {
            d = FP_MIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FP_MIN {
            c = FP_MIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FP_MIN {
            d = FP_MIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FP_MIN {
            c = FP_MIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

// ============================================================================
// 9. Small Vector Helpers (pure f64, no external deps)
// ============================================================================

#[inline]
fn validate_vec3(v: [f64; 3], label: &str) -> Result<(), ConformerShiftError> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return Err(ConformerShiftError::NonFiniteValue(format!(
            "{label} contains non-finite coordinate: [{}, {}, {}]",
            v[0], v[1], v[2]
        )));
    }
    Ok(())
}

#[inline]
fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v_dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = v_sub(a, b);
    v_dot(d, d)
}

#[inline]
fn v_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    v_dist_sq(a, b).sqrt()
}

#[inline]
fn v_norm(a: [f64; 3]) -> f64 {
    v_dot(a, a).sqrt()
}

fn normalize_vec3(v: [f64; 3], label: &str) -> Result<[f64; 3], ConformerShiftError> {
    let norm = v_norm(v);
    if !norm.is_finite() || norm < 1e-12 {
        return Err(ConformerShiftError::InvalidGeometry(format!(
            "{label} has near-zero or non-finite length"
        )));
    }
    Ok(v_scale(v, 1.0 / norm))
}

fn compute_newell_unit_normal(vertices: &[[f64; 3]]) -> Result<[f64; 3], ConformerShiftError> {
    let m = vertices.len();
    let mut n = [0.0; 3];
    for k in 0..m {
        let cur = vertices[k];
        let next = vertices[(k + 1) % m];
        n[0] += (cur[1] - next[1]) * (cur[2] + next[2]);
        n[1] += (cur[2] - next[2]) * (cur[0] + next[0]);
        n[2] += (cur[0] - next[0]) * (cur[1] + next[1]);
    }
    normalize_vec3(n, "aromatic ring plane normal")
}

/// Optional deterministic lookup helper mapping atom indices to predicted shifts.
pub fn shift_map_by_atom_index(prediction: &EnsembleShiftPrediction) -> BTreeMap<usize, f64> {
    prediction
        .atom_shifts
        .iter()
        .map(|s| (s.atom_index, s.mean_shift_ppm))
        .collect()
}
