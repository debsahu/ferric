//! Clean-room API declaration stub for Spec 26 (Phase 32 Wave 1).
//!
//! Generated strictly as public declarations with `todo!()` bodies (zero comments or implementations copied).
#![allow(unused_variables, unused_imports, unused_mut, dead_code, clippy::all)]

use crate::chem_analyt::{atomic_number, AnalytMol};

use serde::{Deserialize, Serialize};

use std::collections::{BTreeMap, HashMap, HashSet};

pub const ELECTRON_MASS_U: f64 = 5.485_799_090_441e-4;

pub fn natural_isotopes(symbol: &str) -> Option<&'static [(f64, f64)]> {
    todo!("Spec 26 clean-room implementation")
}

pub fn isotopes_of_key(key: &str) -> Option<Vec<(f64, f64)>> {
    todo!("Spec 26 clean-room implementation")
}

pub fn average_atomic_mass(key: &str) -> Option<f64> {
    todo!("Spec 26 clean-room implementation")
}

pub fn monoisotopic_atomic_mass(key: &str) -> Option<f64> {
    todo!("Spec 26 clean-room implementation")
}

pub type ElementCounts = BTreeMap<String, usize>;

pub fn element_counts_of_mol(mol: &AnalytMol) -> (ElementCounts, i32) {
    todo!("Spec 26 clean-room implementation")
}

pub fn parse_formula_counts(formula: &str) -> Result<ElementCounts, String> {
    todo!("Spec 26 clean-room implementation")
}

pub fn hill_formula(counts: &ElementCounts) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn monoisotopic_mass(counts: &ElementCounts) -> Option<f64> {
    todo!("Spec 26 clean-room implementation")
}

pub fn molecular_weight(counts: &ElementCounts) -> Option<f64> {
    todo!("Spec 26 clean-room implementation")
}

pub fn elemental_composition(counts: &ElementCounts) -> Option<BTreeMap<String, f64>> {
    todo!("Spec 26 clean-room implementation")
}

pub fn format_elemental_analysis(comp: &BTreeMap<String, f64>) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn rdbe_from_counts(counts: &ElementCounts, net_charge: i32) -> f64 {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotopePeak {
    pub mz: f64,

    pub rel_abundance: f64,

    pub probability: f64,
}

pub fn isotope_envelope(counts: &ElementCounts, min_rel_percent: f64) -> Option<Vec<IsotopePeak>> {
    todo!("Spec 26 clean-room implementation")
}

pub fn isotope_envelope_for_mol(mol: &AnalytMol, min_rel_percent: f64) -> Option<Vec<IsotopePeak>> {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsIonKind {
    MPlusH,

    MPlusNa,

    MPlusK,

    MPlusNH4,

    MPlusLi,

    MPlusAg,

    TwoMPlusH,

    TwoMPlusNa,

    TwoMPlusK,

    MMinusClPos,

    MRadicalPos,

    MIntrinsic,

    MMinusH,

    MPlusClNeg,

    MPlusFormate,

    MPlusAcetate,

    TwoMMinusH,

    MRadicalNeg,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsIonAdduct {
    pub kind: MsIonKind,

    pub label: String,

    pub formula: String,
    pub counts: ElementCounts,
    pub charge: i32,
    pub radical: bool,

    pub monoisotopic_mz: f64,

    pub base_peak_mz: f64,

    pub pattern: Vec<IsotopePeak>,
}

pub fn calculate_ms_ion_from_counts(
    base_counts: &ElementCounts,
    base_charge: i32,
    kind: MsIonKind,
    z: usize,
) -> Option<MsIonAdduct> {
    todo!("Spec 26 clean-room implementation")
}

pub fn calculate_standard_ms_adducts(mol: &AnalytMol) -> Vec<MsIonAdduct> {
    todo!("Spec 26 clean-room implementation")
}

pub fn hrms_report_line(
    source: &str,
    adduct: &MsIonAdduct,
    found_mz: Option<f64>,
    decimals: usize,
) -> String {
    todo!("Spec 26 clean-room implementation")
}

pub fn mass_error_ppm(found_mz: f64, calcd_mz: f64) -> f64 {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FragmentationMode {
    Combinatorial,
    Sequential,
    Simultaneous,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsFragment {
    pub atoms: Vec<usize>,

    pub formula: String,
    pub counts: ElementCounts,

    pub exact_mass: f64,
    pub cation_mz: f64,

    pub cleaved_indices: Vec<usize>,

    pub cleavage_kind: String,
}

pub fn predict_ms_fragments(mol: &AnalytMol) -> Vec<MsFragment> {
    todo!("Spec 26 clean-room implementation")
}

pub fn crossed_bonds_along_path(mol: &AnalytMol, path: &[(f64, f64)]) -> Vec<(usize, i8)> {
    todo!("Spec 26 clean-room implementation")
}

pub fn fragments_from_bond_cuts(
    mol: &AnalytMol,
    cut_lines_bonds: &[Vec<usize>],
    mode: FragmentationMode,
) -> Vec<MsFragment> {
    todo!("Spec 26 clean-room implementation")
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JobackThermo {
    pub boiling_point_k: f64,
    pub melting_point_k: f64,
    pub critical_temp_k: f64,
    pub critical_pressure_bar: f64,
    pub critical_volume_cm3_mol: f64,
    pub enthalpy_formation_kj_mol: f64,
    pub gibbs_energy_kj_mol: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PkaSite {
    pub atom_index: usize,
    pub kind: String,
    pub pka: f64,
    pub sd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysChemProps {
    pub formula: String,
    pub molecular_weight: f64,
    pub monoisotopic_mass: f64,
    pub elemental_percent: BTreeMap<String, f64>,
    pub elemental_analysis_text: String,

    pub rdbe: f64,

    pub clogp: f64,

    pub molar_refractivity: f64,

    pub tpsa: f64,

    pub h_bond_donors: usize,

    pub h_bond_acceptors: usize,

    pub rotatable_bonds: usize,

    pub aromatic_proportion: f64,

    pub esol_logs: f64,

    pub lipinski_ro5_pass: bool,

    pub joback: Option<JobackThermo>,

    pub pka_sites: Vec<PkaSite>,
}

pub fn compute_phys_chem_props(mol: &AnalytMol) -> Result<PhysChemProps, String> {
    todo!("Spec 26 clean-room implementation")
}
