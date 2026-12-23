//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use crate::chem_analyt::{
    AnalytAtom, AnalytBond, AnalytMol, AtomStereoTag, BondStereoTag, PerceivedStereo,
};

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub fn alkane_stem(n: usize) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn stem_to_length(stem: &str) -> Option<usize> {
    todo!("Spec 26 clean-room implementation")
}

pub(crate) fn try_inorganic_or_hydride_name(mol: &AnalytMol) -> Option<String> {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone)]
pub(crate) struct VonBaeyerNumbering {
    pub descriptor: String,

    pub candidate_orders: Vec<Vec<usize>>,
}

pub(crate) fn analyze_von_baeyer_or_spiro(
    mol: &AnalytMol,
    ring_atoms: &[usize],
) -> Option<VonBaeyerNumbering> {
    todo!("Spec 26 clean-room implementation")
}

pub fn mol_to_iupac_name(raw_mol: &AnalytMol) -> Result<String, String> {
    todo!("Spec 26 clean-room implementation")
}

pub fn lookup_common_or_drug_smiles(raw: &str) -> Option<&'static str> {
    todo!("Spec 26 clean-room implementation")
}

pub fn iupac_name_to_mol(name: &str) -> Result<AnalytMol, String> {
    todo!("Spec 26 clean-room implementation")
}

pub fn iupac_name_to_smiles(name: &str) -> Result<String, String> {
    todo!("Spec 26 clean-room implementation")
}
