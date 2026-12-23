//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use super::graph::{atomic_number_from_symbol, Atom, BondKind, ChemError, Molecule};

use super::layout::clean_2d;

use super::smiles_inchi::parse_smiles;

use std::collections::BTreeSet;

pub const SUPERATOM_TEMPLATES: &[(&str, &[&str], &str)] = &[];

pub fn lookup_abbreviation_smiles(label: &str) -> Option<&'static str> {
    todo!("Spec 26 clean-room implementation")
}

pub fn canonical_abbreviation_name(label: &str) -> Option<&'static str> {
    todo!("Spec 26 clean-room implementation")
}

pub fn supported_abbreviations() -> Vec<&'static str> {
    todo!("Spec 26 clean-room implementation")
}

pub fn expand_abbreviations(mol: &mut Molecule) -> Result<usize, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn collapse_abbreviation(
    mol: &mut Molecule,
    group_atoms: &[usize],
    label: &str,
) -> Result<usize, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn parse_condensed_formula(formula: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn condensed_formula_to_smiles(formula: &str) -> Result<String, ChemError> {
    todo!("Spec 26 clean-room implementation")
}
