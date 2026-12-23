//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use super::graph::{
    symbol_from_atomic_number, Atom, BondKind, ChemError, DoubleBondGeometry, Molecule, Radical,
};

use super::stereo::kekulize;

use serde::{Deserialize, Serialize};

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SdfRecord {
    pub molecule: Molecule,
    pub properties: BTreeMap<String, String>,
}

impl SdfRecord {
    pub fn new(mut molecule: Molecule, properties: BTreeMap<String, String>) -> Self {
        todo!("Spec 26 clean-room implementation")
    }
}

pub fn read_mol(mol_text: &str) -> Result<Molecule, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_mol_v2000(mol: &Molecule) -> Result<String, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_mol_v3000(mol: &Molecule) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn read_sdf(sdf_text: &str) -> Result<Vec<SdfRecord>, ChemError> {
    todo!("Spec 26 clean-room implementation")
}

pub fn write_sdf(records: &[SdfRecord]) -> String {
    todo!("Spec 26 clean-room implementation")
}
