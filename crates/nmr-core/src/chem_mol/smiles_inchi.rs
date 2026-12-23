//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use super::graph::{
    atomic_number_from_symbol, symbol_from_atomic_number, Atom, BondKind, ChemDocument, ChemError,
    DoubleBondGeometry, Molecule, Radical, ReactionArrow, ReactionArrowKind, TetrahedralParity,
};

use super::layout::clean_2d;

use super::stereo::{
    is_double_bond_stereogenic, kekulize, perceive_aromaticity, perceive_cip, perceive_sssr,
    CipAtomDescriptor, CipBondDescriptor,
};

use std::collections::{BTreeMap, BTreeSet};

pub fn parse_smiles(smiles: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn parse_reaction_smiles(rxn_smiles: &str) -> Result<ChemDocument, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_reaction_smiles(doc: &ChemDocument) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn canonical_atom_ranks(mol: &Molecule, include_isotopes_and_charges: bool) -> Vec<usize> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_canonical_smiles(mol: &Molecule) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_inchi(mol: &Molecule) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn parse_inchi(inchi: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_inchikey(mol: &Molecule) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn inchi_to_inchikey(inchi: &str) -> Result<String, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    todo!("Spec 26 clean-room implementation")
}
