//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use super::graph::{
    covalent_radius, is_metal, BondKind, DoubleBondGeometry, Molecule, TetrahedralParity,
};

use super::stereo::{perceive_aromaticity, perceive_cip, perceive_sssr, permutation_is_odd};

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use std::f64::consts::PI;

pub const ACS_BOND_LENGTH_ANGSTROM: f64 = 1.54;

pub const ACS_BOND_LENGTH_PT: f64 = 14.4;

pub const ANGSTROM_TO_PT: f64 = ACS_BOND_LENGTH_PT / ACS_BOND_LENGTH_ANGSTROM;

pub fn clean_2d(mol: &mut Molecule) {
    todo!("Spec 26 clean-room implementation")
}

pub fn clean_2d_with_bond_length(mol: &mut Molecule, bond_length: f64) {
    todo!("Spec 26 clean-room implementation")
}

pub fn assign_wedges_from_parity(mol: &mut Molecule) {
    todo!("Spec 26 clean-room implementation")
}

pub fn clean_3d(mol: &mut Molecule) {
    todo!("Spec 26 clean-room implementation")
}
