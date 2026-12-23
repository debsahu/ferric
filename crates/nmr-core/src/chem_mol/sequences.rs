//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use super::graph::{ChemError, Molecule};

use super::layout::clean_2d;

use super::smiles_inchi::parse_smiles;

pub const AMINO_ACIDS: &[(char, &str, &str)] = &[];

pub fn peptide_to_smiles(seq: &str) -> Result<String, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn build_peptide_2d(seq: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn oligonucleotide_to_smiles(seq: &str, is_dna: bool) -> Result<String, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn build_oligonucleotide_2d(seq: &str, is_dna: bool) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn parse_biopolymer_sequence(text: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}
