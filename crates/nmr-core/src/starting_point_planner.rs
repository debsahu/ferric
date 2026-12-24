//! Unknown-protein assignment starting-point predictor & Day-1 experiment planner (`T34.5`,
//! `docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! Original clean-room planning engine built from peer-reviewed biomolecular NMR literature:
//! - Wishart, D. S., Bigam, C. G., Holm, A., Hodges, R. S. & Sykes, B. D. (*J. Biomol. NMR* 1995,
//!   5, 67–81) baseline random-coil chemical shifts (via `crate::dihedrals::random_coil_shifts`).
//! - Nielsen, J. T. & Mulder, F. A. A. (*J. Biomol. NMR* 2018, 70, 141–165) and Kjaergaard, M.,
//!   Brander, S. & Poulsen, F. M. (*J. Biomol. NMR* 2011, 49, 139–149) for pH, temperature,
//!   ionic-strength, and sequence-neighbor corrections (Wave 1 local helper pending Wave 2 wiring
//!   to `crate::potenci`).
//! - Platzer, G., Okon, M. & McIntosh, L. P. (*J. Biomol. NMR* 2014, 60, 109–129) for ionizable
//!   sidechain `pKa` values.
//! - Bermel, W., Bertini, I., Felli, I. C., Lee, Y.-M., Luchinat, C. & Pierattelli, R.
//!   (*J. Am. Chem. Soc.* 2006, 128, 3918–3919) for proline-inclusive `13C`-detected `CON`
//!   strategies in intrinsically disordered proteins.
//! - Tugarinov, V., Hwang, P. M., Ollerenshaw, J. E. & Kay, L. E. (*J. Am. Chem. Soc.* 2003,
//!   125, 10420–10428) for `ILVMAT` `13C`-methyl TROSY strategies in high-MW proteins.
//! - Kyte, J. & Doolittle, R. F. (*J. Mol. Biol.* 1982, 157, 105–132) for the amino-acid
//!   hydropathy scale.
//! - Uversky, V. N., Gillespie, J. R. & Fink, A. L. (*Proteins* 2000, 41, 415–427) for the
//!   sequence-only charge–hydropathy disorder boundary.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::dihedrals::random_coil_shifts;
use crate::methyl_trosy::MethylGroupKind;
use crate::priors::one_to_three;

const WATER_MASS_DA: f64 = 18.015_28;
const REF_PH: f64 = 5.0;
const REF_TEMP_K: f64 = 298.15;
const REF_IONIC_M: f64 = 0.10;
const REF_FIELD_MHZ: f64 = 600.0;
const PROLINE_IDP_FRACTION_THRESHOLD: f64 = 0.12;
const HIGH_MW_METHYL_KDA_THRESHOLD: f64 = 35.0;
const IDP_PLDDT_THRESHOLD: f64 = 65.0;
const C13_IDP_PLDDT_THRESHOLD: f64 = 70.0;
const N_TERM_PKA: f64 = 8.00;
const C_TERM_PKA: f64 = 3.10;
const UVERSKY_INTERCEPT: f64 = 1.151;
const UVERSKY_SLOPE: f64 = 2.785;
const UVERSKY_BORDERLINE_MARGIN: f64 = 0.03;
const EXPORT_SCHEMA_VERSION: &str = "ferric-starting-point-v1";
const EXPORT_FORMAT_TAG: &str = "ferric-project-plan";

/// Isotopic labeling scheme selected for Day-1 planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlannerLabeling {
    Uniform15N13C,
    Perdeuterated2H15N13C,
    MethylIlvmat13C,
    C13DetectedIdp,
}

/// Target acquisition conditions and optional sample parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannerInput {
    pub protein_name: String,
    pub sequence: String,
    pub ph: f64,
    pub temperature_k: f64,
    pub ionic_strength_m: f64,
    pub field_mhz: f64,
    pub labeling: PlannerLabeling,
    /// Optional estimated molecular weight override (kDa); inferred from sequence if `None`.
    pub molecular_weight_kda: Option<f64>,
    /// Optional per-residue `pLDDT` (`0..=100`) when a structure model is supplied.
    pub plddt: Option<Vec<f64>>,
}

/// Predicted protein NMR regime inferred from sequence and optional `pLDDT` / MW.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlannerRegime {
    GlobularTripleRes,
    HighProlineIdp13C,
    IntrinsicallyDisorderedHn,
    LargeSupramolecularMethyl,
}

/// One virtual predicted cross-peak ellipse in a reference 2D plane (`15N-HSQC`, `13C-CON`, `13C-Methyl HMQC`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VirtualPeakEllipse {
    pub res_index: usize,
    pub aa: char,
    pub label: String,
    pub experiment: String,
    pub f2_ppm: f64,
    pub f1_ppm: f64,
    pub f2_sigma_ppm: f64,
    pub f1_sigma_ppm: f64,
    pub crowding_score: f64,
    pub is_anchor_seed: bool,
}

/// Recommended NMR experiment entry with rationale.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecommendedExperiment {
    pub name: String,
    pub priority: u8,
    pub rationale: String,
}

/// Complete Day-1 assignment starting-point plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartingPointPlan {
    pub protein_name: String,
    pub residue_count: usize,
    pub estimated_mw_kda: f64,
    pub proline_fraction: f64,
    pub glycine_fraction: f64,
    pub regime: PlannerRegime,
    pub crowding_index: f64,
    pub diagnostics: Vec<String>,
    pub recommended_experiments: Vec<RecommendedExperiment>,
    pub anchor_seed_indices: Vec<usize>,
    pub virtual_hsqc: Vec<VirtualPeakEllipse>,
    pub virtual_con: Vec<VirtualPeakEllipse>,
    pub virtual_methyl: Vec<VirtualPeakEllipse>,
}

/// Portable `.ferric` JSON wrapper containing schema metadata and the starting-point plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct FerricPlanExport {
    schema_version: String,
    format: String,
    plan: StartingPointPlan,
}

/// Adjusted backbone chemical shifts for a single residue at target `(pH, T, I)`.
#[derive(Clone, Copy, Debug)]
struct AdjustedBackboneShifts {
    h: f64,
    n: f64,
    c: f64,
}

/// Validate and normalize the input sequence to uppercase standard 20 amino acids.
fn validate_and_clean_sequence(raw: &str) -> Result<Vec<char>, String> {
    let mut seq = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !ch.is_ascii_alphabetic() {
            return Err(format!(
                "invalid non-amino-acid character '{ch}' in sequence; expected standard 20 amino acids"
            ));
        }
        let up = ch.to_ascii_uppercase();
        if one_to_three(up) == "UNK" {
            return Err(format!(
                "unsupported amino-acid code '{up}' in sequence; expected standard 20 amino acids"
            ));
        }
        seq.push(up);
    }
    if seq.is_empty() {
        return Err("sequence must contain at least one standard amino acid".to_string());
    }
    Ok(seq)
}

/// Validate scalar conditions and optional per-residue `pLDDT` array.
fn validate_input(input: &PlannerInput) -> Result<Vec<char>, String> {
    let seq = validate_and_clean_sequence(&input.sequence)?;
    if !input.ph.is_finite() || !(0.0..=14.0).contains(&input.ph) {
        return Err(format!(
            "invalid pH {}: must be finite and within [0.0, 14.0]",
            input.ph
        ));
    }
    if !input.temperature_k.is_finite() || input.temperature_k <= 0.0 {
        return Err(format!(
            "invalid temperature_k {}: must be finite and > 0.0",
            input.temperature_k
        ));
    }
    if !input.ionic_strength_m.is_finite() || input.ionic_strength_m < 0.0 {
        return Err(format!(
            "invalid ionic_strength_m {}: must be finite and >= 0.0",
            input.ionic_strength_m
        ));
    }
    if !input.field_mhz.is_finite() || input.field_mhz <= 0.0 {
        return Err(format!(
            "invalid field_mhz {}: must be finite and > 0.0",
            input.field_mhz
        ));
    }
    if let Some(mw) = input.molecular_weight_kda {
        if !mw.is_finite() || mw <= 0.0 {
            return Err(format!(
                "invalid molecular_weight_kda {mw}: must be finite and > 0.0"
            ));
        }
    }
    if let Some(plddt) = &input.plddt {
        if plddt.len() != seq.len() {
            return Err(format!(
                "plddt length {} does not match cleaned sequence length {}",
                plddt.len(),
                seq.len()
            ));
        }
        for (idx, &val) in plddt.iter().enumerate() {
            if !val.is_finite() || !(0.0..=100.0).contains(&val) {
                return Err(format!(
                    "invalid pLDDT {val} at residue index {idx}: must be finite and within [0.0, 100.0]"
                ));
            }
        }
    }
    Ok(seq)
}

/// IUPAC average residue mass (Da, dehydrated peptide unit) for each standard amino acid.
fn average_residue_mass_da(aa: char) -> f64 {
    match aa {
        'A' => 71.0779,
        'R' => 156.1857,
        'N' => 114.1026,
        'D' => 115.0874,
        'C' => 103.1429,
        'E' => 129.1140,
        'Q' => 128.1292,
        'G' => 57.0513,
        'H' => 137.1393,
        'I' => 113.1576,
        'L' => 113.1576,
        'K' => 128.1723,
        'M' => 131.1961,
        'F' => 147.1739,
        'P' => 97.1152,
        'S' => 87.0773,
        'T' => 101.1039,
        'W' => 186.2099,
        'Y' => 163.1733,
        'V' => 99.1311,
        _ => 110.0,
    }
}

/// Estimate molecular weight in kDa from sequence average residue masses plus terminal water.
fn estimate_mw_kda(seq: &[char]) -> f64 {
    let sum_da: f64 = seq.iter().map(|&aa| average_residue_mass_da(aa)).sum();
    (sum_da + WATER_MASS_DA) / 1000.0
}

/// Sequence-only Uversky et al. (*Proteins* 2000, 41, 415–427) charge–hydropathy metrics.
#[derive(Clone, Copy, Debug)]
struct ChargeHydropathy {
    /// Mean absolute net charge per residue `<R> = |Q(pH)| / N`.
    mean_abs_charge: f64,
    /// Mean normalized Kyte–Doolittle hydropathy `<H> ∈ [0, 1]`.
    mean_hydropathy: f64,
    /// Uversky disorder boundary `<H>_b = (<R> + 1.151) / 2.785`.
    boundary_hydropathy: f64,
}

impl ChargeHydropathy {
    /// Returns `true` when the sequence falls on the disordered side (`<H> < <H>_b`).
    fn is_disordered(self) -> bool {
        self.mean_hydropathy < self.boundary_hydropathy
    }
}

/// Standard Kyte & Doolittle (*J. Mol. Biol.* 1982, 157, 105–132) hydropathy index.
fn kyte_doolittle_hydropathy(aa: char) -> f64 {
    match aa {
        'I' => 4.5,
        'V' => 4.2,
        'L' => 3.8,
        'F' => 2.8,
        'C' => 2.5,
        'M' => 1.9,
        'A' => 1.8,
        'G' => -0.4,
        'T' => -0.7,
        'S' => -0.8,
        'W' => -0.9,
        'Y' => -1.3,
        'P' => -1.6,
        'H' => -3.2,
        'E' => -3.5,
        'Q' => -3.5,
        'D' => -3.5,
        'N' => -3.5,
        'K' => -3.9,
        'R' => -4.5,
        _ => 0.0,
    }
}

/// Compute Henderson–Hasselbalch net charge per residue and normalized Kyte–Doolittle hydropathy.
fn compute_charge_hydropathy(seq: &[char], ph: f64) -> ChargeHydropathy {
    let n = seq.len().max(1) as f64;
    let frac_prot = |pka: f64| 1.0 / (1.0 + 10.0_f64.powf(ph - pka));

    // Terminal groups: N-terminus (+1 when protonated), C-terminus (-1 when deprotonated).
    let mut net_charge = frac_prot(N_TERM_PKA) - (1.0 - frac_prot(C_TERM_PKA));
    let mut hydro_sum = 0.0_f64;

    for &aa in seq {
        hydro_sum += (kyte_doolittle_hydropathy(aa) + 4.5) / 9.0;
        net_charge += match aa {
            'K' => frac_prot(10.50),
            'R' => frac_prot(12.50),
            'H' => frac_prot(6.45),
            'D' => -(1.0 - frac_prot(3.86)),
            'E' => -(1.0 - frac_prot(4.34)),
            'C' => -(1.0 - frac_prot(8.55)),
            'Y' => -(1.0 - frac_prot(9.80)),
            _ => 0.0,
        };
    }

    let mean_abs_charge = net_charge.abs() / n;
    let mean_hydropathy = (hydro_sum / n).clamp(0.0, 1.0);
    let boundary_hydropathy = (mean_abs_charge + UVERSKY_INTERCEPT) / UVERSKY_SLOPE;

    ChargeHydropathy {
        mean_abs_charge,
        mean_hydropathy,
        boundary_hydropathy,
    }
}

/// Classify the primary NMR assignment strategy regime.
fn classify_regime(
    estimated_mw_kda: f64,
    proline_fraction: f64,
    mean_plddt: Option<f64>,
    labeling: PlannerLabeling,
    charge_hydropathy: Option<ChargeHydropathy>,
) -> PlannerRegime {
    if estimated_mw_kda >= HIGH_MW_METHYL_KDA_THRESHOLD
        || labeling == PlannerLabeling::MethylIlvmat13C
    {
        return PlannerRegime::LargeSupramolecularMethyl;
    }

    match mean_plddt {
        Some(p) => {
            if p < C13_IDP_PLDDT_THRESHOLD
                && (proline_fraction >= PROLINE_IDP_FRACTION_THRESHOLD
                    || labeling == PlannerLabeling::C13DetectedIdp)
            {
                PlannerRegime::HighProlineIdp13C
            } else if p < IDP_PLDDT_THRESHOLD {
                PlannerRegime::IntrinsicallyDisorderedHn
            } else {
                PlannerRegime::GlobularTripleRes
            }
        }
        None => {
            let seq_disordered = charge_hydropathy.is_some_and(ChargeHydropathy::is_disordered);
            if proline_fraction >= PROLINE_IDP_FRACTION_THRESHOLD
                || labeling == PlannerLabeling::C13DetectedIdp
            {
                PlannerRegime::HighProlineIdp13C
            } else if seq_disordered {
                PlannerRegime::IntrinsicallyDisorderedHn
            } else {
                PlannerRegime::GlobularTripleRes
            }
        }
    }
}

/// Return residue-specific amide proton temperature coefficient `dδ(H^N)/dT` (`ppm/K`).
fn amide_h_temp_coeff(aa: char) -> f64 {
    match aa {
        'G' => -0.0078,
        'A' => -0.0074,
        'S' => -0.0076,
        'T' => -0.0072,
        'D' | 'N' => -0.0071,
        'E' | 'Q' => -0.0069,
        'K' | 'R' => -0.0068,
        'H' => -0.0070,
        'I' | 'V' => -0.0060,
        'L' => -0.0064,
        'F' | 'Y' | 'W' => -0.0062,
        'C' | 'M' => -0.0066,
        _ => -0.0068,
    }
}

/// Simple Debye–Hückel ionic-strength screening term relative to `0.10 M`.
fn debye_huckel_delta(ionic_strength_m: f64) -> f64 {
    let cur = ionic_strength_m.clamp(0.0, 2.0).sqrt();
    let ref_s = REF_IONIC_M.sqrt();
    cur / (1.0 + cur) - ref_s / (1.0 + ref_s)
}

/// Henderson–Hasselbalch protonation fraction shift relative to `pH 5.0` for ionizable residues.
fn protonation_delta(aa: char, ph: f64, ionic_strength_m: f64) -> (f64, f64, f64) {
    let dh = debye_huckel_delta(ionic_strength_m);
    let (pka0, z_shift, dh_h, dh_n, dh_c) = match aa {
        // Acidic sidechains deprotonate above pKa: Δδ = (δ_prot - δ_deprot) * (f_prot - f_prot_ref)
        'D' => (3.86, 0.509, -0.07, -0.90, -0.55),
        'E' => (4.34, 0.509, -0.06, -0.75, -0.45),
        'H' => (6.45, -0.509, 0.14, 1.35, -0.40),
        'C' => (8.55, 0.509, -0.08, -0.60, -0.35),
        'Y' => (9.80, 0.509, -0.04, -0.30, -0.20),
        'K' => (10.50, -0.509, 0.05, 0.40, 0.15),
        'R' => (12.50, -0.509, 0.03, 0.25, 0.10),
        _ => return (0.0, 0.0, 0.0),
    };
    let pka_eff = (pka0 + z_shift * dh).clamp(2.0, 13.5);
    let f_cur = 1.0 / (1.0 + 10.0_f64.powf(ph - pka_eff));
    let f_ref = 1.0 / (1.0 + 10.0_f64.powf(REF_PH - pka0));
    let df = f_cur - f_ref;
    (dh_h * df, dh_n * df, dh_c * df)
}

/// Nearest-neighbor (`i - 1` and `i + 1`) coil adjustments for `H^N`, `15N`, and `13C'`.
fn neighbor_backbone_delta(prev_aa: Option<char>, next_aa: Option<char>) -> (f64, f64, f64) {
    let mut dh = 0.0;
    let mut dn = 0.0;
    let mut dc = 0.0;
    if let Some(p) = prev_aa {
        match p {
            'P' => {
                dh += 0.12;
                dn += 1.90;
                dc += 0.15;
            }
            'G' => {
                dh += 0.08;
                dn -= 1.20;
                dc -= 0.10;
            }
            'A' => {
                dh -= 0.04;
                dn -= 0.55;
            }
            'S' | 'T' => {
                dh += 0.06;
                dn += 1.35;
                dc -= 0.12;
            }
            'I' | 'V' => {
                dh -= 0.05;
                dn += 2.10;
                dc -= 0.20;
            }
            'L' | 'M' => {
                dh -= 0.03;
                dn += 0.70;
            }
            'F' | 'Y' | 'W' => {
                dh -= 0.16;
                dn += 0.90;
                dc -= 0.30;
            }
            'D' | 'N' => {
                dh += 0.07;
                dn += 0.85;
            }
            'E' | 'Q' | 'K' | 'R' => {
                dh += 0.02;
                dn += 0.45;
            }
            'H' | 'C' => {
                dh += 0.04;
                dn += 1.15;
            }
            _ => {}
        }
    }
    if let Some(nxt) = next_aa {
        match nxt {
            'P' => {
                // Additional small amide adjustment (C'/CA/CB already adjusted by `random_coil_shifts`).
                dh += 0.05;
                dn -= 0.65;
            }
            'G' => {
                dh += 0.04;
                dn += 0.40;
            }
            'F' | 'Y' | 'W' => {
                dh -= 0.09;
                dn -= 0.35;
                dc -= 0.18;
            }
            'I' | 'V' => {
                dh -= 0.03;
                dn -= 0.45;
            }
            'S' | 'T' => {
                dh += 0.03;
                dn += 0.30;
            }
            _ => {}
        }
    }
    (dh, dn, dc)
}

/// Predict baseline backbone `(H^N, 15N, 13C')` shifts at `(pH, T, I)` using
/// `crate::dihedrals::random_coil_shifts` plus local pH/T/ionic-strength/neighbor corrections.
fn predict_adjusted_backbone(
    seq: &[char],
    ph: f64,
    temperature_k: f64,
    ionic_strength_m: f64,
) -> Vec<AdjustedBackboneShifts> {
    let dt = temperature_k - REF_TEMP_K;
    let dh_screen = debye_huckel_delta(ionic_strength_m);
    let n = seq.len();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let aa = seq[i];
        let prev_aa = (i > 0).then(|| seq[i - 1]);
        let next_aa = (i + 1 < n).then(|| seq[i + 1]);
        let next_is_pro = next_aa == Some('P');
        let rc = random_coil_shifts(one_to_three(aa), false, next_is_pro);

        let (ph_h, ph_n, ph_c) = protonation_delta(aa, ph, ionic_strength_m);
        let (nb_h, nb_n, nb_c) = neighbor_backbone_delta(prev_aa, next_aa);

        let charge_factor = match aa {
            'D' | 'E' => -1.0,
            'K' | 'R' | 'H' => 1.0,
            _ => 0.0,
        };
        let ion_h = 0.035 * charge_factor * dh_screen;
        let ion_n = 0.18 * charge_factor * dh_screen;
        let ion_c = 0.08 * charge_factor * dh_screen;

        let t_h = amide_h_temp_coeff(aa) * dt;
        let t_n = -0.025 * dt;
        let t_c = -0.008 * dt;

        let h = if aa == 'P' {
            0.0
        } else {
            rc.h + ph_h + nb_h + ion_h + t_h
        };
        let n_shift = rc.n + ph_n + nb_n + ion_n + t_n;
        let c_shift = rc.c + ph_c + nb_c + ion_c + t_c;

        out.push(AdjustedBackboneShifts {
            h,
            n: n_shift,
            c: c_shift,
        });
    }

    out
}

/// Deterministic neighbor dispersion term for methyl groups so repeated residue types
/// separate realistically around their BMRB prior cluster.
fn methyl_neighbor_offset(prev_aa: Option<char>, next_aa: Option<char>, dt: f64) -> (f64, f64) {
    let aromatic_bonus = |ch: Option<char>| match ch {
        Some('F' | 'Y') => -0.06,
        Some('W') => -0.10,
        Some('G' | 'A') => 0.02,
        Some('P') => 0.04,
        Some('I' | 'V' | 'L') => -0.02,
        _ => 0.0,
    };
    let dh = aromatic_bonus(prev_aa) + 0.5 * aromatic_bonus(next_aa) - 0.0010 * dt;
    let dc = 1.8 * aromatic_bonus(prev_aa) - 0.9 * aromatic_bonus(next_aa) - 0.0050 * dt;
    (dh, dc)
}

/// Return the methyl group kinds observed for a given amino acid in `ILVMAT` labeling.
fn ilvmat_groups_for_aa(aa: char) -> &'static [MethylGroupKind] {
    match aa {
        'I' => &[MethylGroupKind::IleCd1],
        'L' => &[MethylGroupKind::LeuCd1, MethylGroupKind::LeuCd2],
        'V' => &[MethylGroupKind::ValCg1, MethylGroupKind::ValCg2],
        'M' => &[MethylGroupKind::MetCe],
        'A' => &[MethylGroupKind::AlaCb],
        'T' => &[MethylGroupKind::ThrCg2],
        _ => &[],
    }
}

/// Disorder broadening multiplier for uncertainty ellipses from optional per-residue `pLDDT`.
fn disorder_sigma_factor(plddt: Option<&[f64]>, res_index: usize, regime: PlannerRegime) -> f64 {
    if let Some(scores) = plddt {
        let p = scores[res_index];
        1.0 + 0.38 * ((C13_IDP_PLDDT_THRESHOLD - p).max(0.0) / C13_IDP_PLDDT_THRESHOLD)
    } else if matches!(
        regime,
        PlannerRegime::HighProlineIdp13C | PlannerRegime::IntrinsicallyDisorderedHn
    ) {
        1.18
    } else {
        1.0
    }
}

/// Compute pairwise Gaussian overlap crowding score in `[0.0, 1.0)` for every peak in a 2D plane.
fn compute_plane_crowding(peaks: &mut [VirtualPeakEllipse]) {
    let n = peaks.len();
    if n <= 1 {
        for p in peaks.iter_mut() {
            p.crowding_score = 0.0;
        }
        return;
    }
    let mut raw_scores = vec![0.0_f64; n];
    for i in 0..n {
        let a = &peaks[i];
        let mut sum = 0.0_f64;
        for (j, b) in peaks.iter().enumerate() {
            if i == j {
                continue;
            }
            let sx = a.f2_sigma_ppm.hypot(b.f2_sigma_ppm).max(1e-6);
            let sy = a.f1_sigma_ppm.hypot(b.f1_sigma_ppm).max(1e-6);
            let dx = (a.f2_ppm - b.f2_ppm) / sx;
            let dy = (a.f1_ppm - b.f1_ppm) / sy;
            let d2 = dx * dx + dy * dy;
            if d2 < 32.0 {
                sum += (-0.5 * d2).exp();
            }
        }
        raw_scores[i] = sum;
    }
    for (p, raw) in peaks.iter_mut().zip(raw_scores) {
        p.crowding_score = (1.0 - (-0.5 * raw).exp()).clamp(0.0, 1.0);
    }
}

/// Compute mean crowding index `[0.0, 1.0]` for a plane.
fn mean_crowding(peaks: &[VirtualPeakEllipse]) -> f64 {
    if peaks.is_empty() {
        return 0.0;
    }
    let sum: f64 = peaks.iter().map(|p| p.crowding_score).sum();
    (sum / peaks.len() as f64).clamp(0.0, 1.0)
}

/// Diagnostic residue bonus favoring unambiguous chemical-shift signatures during anchor selection.
fn diagnostic_residue_bonus(aa: char, regime: PlannerRegime) -> f64 {
    match aa {
        'G' => 1.60,
        'T' => 1.50,
        'S' => 1.40,
        'A' => 1.30,
        'I' | 'V' => 1.20,
        'W' | 'M' | 'C' | 'H' => 1.05,
        'P' if regime == PlannerRegime::HighProlineIdp13C => 0.85,
        'L' => 0.70,
        'D' | 'N' | 'F' | 'Y' => 0.55,
        _ => 0.30,
    }
}

/// Candidate residue evaluated during deterministic anchor-seed selection.
#[derive(Clone, Copy, Debug)]
struct AnchorCandidate {
    res_index: usize,
    crowding: f64,
    motif: Option<(char, char)>,
}

/// Summary metrics passed to `build_diagnostics`.
#[derive(Clone, Copy, Debug)]
struct DiagnosticsContext {
    estimated_mw_kda: f64,
    proline_fraction: f64,
    glycine_fraction: f64,
    mean_plddt: Option<f64>,
    charge_hydropathy: Option<ChargeHydropathy>,
    regime: PlannerRegime,
    crowding_index: f64,
    methyl_count: usize,
}

/// Pick deterministic top `5..=15` anchor-seed residue indices favoring low crowding,
/// rare/diagnostic residues, and unique `(i - 1, i)` motifs.
fn select_anchor_seeds(
    seq: &[char],
    regime: PlannerRegime,
    virtual_hsqc: &[VirtualPeakEllipse],
    virtual_con: &[VirtualPeakEllipse],
    virtual_methyl: &[VirtualPeakEllipse],
) -> Vec<usize> {
    let n = seq.len();
    if n == 0 {
        return Vec::new();
    }

    // Count (i - 1, i) dipeptide motif multiplicities across the sequence.
    let mut motif_counts: BTreeMap<(char, char), usize> = BTreeMap::new();
    for i in 1..n {
        *motif_counts.entry((seq[i - 1], seq[i])).or_insert(0) += 1;
    }

    // Build candidate list from the regime's primary plane.
    let mut candidates: Vec<AnchorCandidate> = Vec::new();
    match regime {
        PlannerRegime::HighProlineIdp13C => {
            for p in virtual_con {
                let motif = (p.res_index > 0).then(|| (seq[p.res_index - 1], seq[p.res_index]));
                candidates.push(AnchorCandidate {
                    res_index: p.res_index,
                    crowding: p.crowding_score,
                    motif,
                });
            }
        }
        PlannerRegime::LargeSupramolecularMethyl => {
            // One entry per methyl-bearing residue using its best (lowest crowding) methyl cross-peak.
            let mut best_by_res: BTreeMap<usize, f64> = BTreeMap::new();
            for p in virtual_methyl {
                let entry = best_by_res.entry(p.res_index).or_insert(p.crowding_score);
                if p.crowding_score < *entry {
                    *entry = p.crowding_score;
                }
            }
            for (res_idx, crowd) in best_by_res {
                let motif = (res_idx > 0).then(|| (seq[res_idx - 1], seq[res_idx]));
                candidates.push(AnchorCandidate {
                    res_index: res_idx,
                    crowding: crowd,
                    motif,
                });
            }
            if candidates.is_empty() {
                for p in virtual_hsqc {
                    let motif = (p.res_index > 0).then(|| (seq[p.res_index - 1], seq[p.res_index]));
                    candidates.push(AnchorCandidate {
                        res_index: p.res_index,
                        crowding: p.crowding_score,
                        motif,
                    });
                }
            }
        }
        PlannerRegime::GlobularTripleRes | PlannerRegime::IntrinsicallyDisorderedHn => {
            for p in virtual_hsqc {
                let motif = (p.res_index > 0).then(|| (seq[p.res_index - 1], seq[p.res_index]));
                candidates.push(AnchorCandidate {
                    res_index: p.res_index,
                    crowding: p.crowding_score,
                    motif,
                });
            }
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    let target_count = ((n as f64) / 8.0).round() as usize;
    let target_count = target_count.clamp(5, 15).min(candidates.len());

    let mut chosen: Vec<usize> = Vec::with_capacity(target_count);
    let mut chosen_set: BTreeSet<usize> = BTreeSet::new();
    let mut chosen_motifs: BTreeSet<(char, char)> = BTreeSet::new();

    for _ in 0..target_count {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;

        for &cand in &candidates {
            let res_idx = cand.res_index;
            if chosen_set.contains(&res_idx) {
                continue;
            }
            let aa = seq[res_idx];
            // Favor low crowding strongly.
            let mut score = 4.0 * (1.0 - cand.crowding);
            score += diagnostic_residue_bonus(aa, regime);

            if let Some(m) = cand.motif {
                let mult = motif_counts.get(&m).copied().unwrap_or(1);
                if mult == 1 {
                    score += 1.25;
                } else {
                    score -= 0.45 * (mult.saturating_sub(1) as f64).min(3.0);
                }
                if chosen_motifs.contains(&m) {
                    score -= 0.90;
                }
            }

            // Avoid proline breaks immediately following an amide-detected anchor seed.
            if matches!(
                regime,
                PlannerRegime::GlobularTripleRes | PlannerRegime::IntrinsicallyDisorderedHn
            ) && res_idx + 1 < n
                && seq[res_idx + 1] == 'P'
            {
                score -= 0.65;
            }

            // Mild spatial spread penalty so anchors span distinct regions of the sequence.
            if chosen.iter().any(|&c| c.abs_diff(res_idx) <= 1) {
                score -= 0.75;
            } else if chosen.iter().any(|&c| c.abs_diff(res_idx) <= 3) {
                score -= 0.25;
            }

            let is_better = match best_idx {
                None => true,
                Some(prev) => {
                    score > best_score + 1e-12
                        || ((score - best_score).abs() <= 1e-12 && res_idx < prev)
                }
            };
            if is_better {
                best_score = score;
                best_idx = Some(res_idx);
            }
        }

        if let Some(idx) = best_idx {
            chosen.push(idx);
            chosen_set.insert(idx);
            if idx > 0 {
                chosen_motifs.insert((seq[idx - 1], seq[idx]));
            }
        } else {
            break;
        }
    }

    chosen.sort_unstable();
    chosen
}

/// Build prioritized NMR experiment recommendations tailored to the inferred regime.
fn recommend_experiments(
    regime: PlannerRegime,
    ph: f64,
    estimated_mw_kda: f64,
) -> Vec<RecommendedExperiment> {
    match regime {
        PlannerRegime::GlobularTripleRes => {
            let mut exps = vec![
                RecommendedExperiment {
                    name: "15N-HSQC".to_string(),
                    priority: 1,
                    rationale: "Primary 2D backbone amide fingerprint and peak-count QC plane."
                        .to_string(),
                },
                RecommendedExperiment {
                    name: "HNCACB".to_string(),
                    priority: 2,
                    rationale:
                        "Delivers both intra-residue (i) and sequential (i-1) CA/CB shifts for residue typing."
                            .to_string(),
                },
                RecommendedExperiment {
                    name: "CBCA(CO)NH".to_string(),
                    priority: 3,
                    rationale:
                        "Selectively yields sequential (i-1) CA/CB shifts to disambiguate HNCACB links."
                            .to_string(),
                },
                RecommendedExperiment {
                    name: "HNCO".to_string(),
                    priority: 4,
                    rationale:
                        "High-sensitivity sequential (i-1) carbonyl reference resolving overlapped CA/CB strips."
                            .to_string(),
                },
                RecommendedExperiment {
                    name: "HN(CA)CO".to_string(),
                    priority: 5,
                    rationale:
                        "Pairs intra-residue (i) and sequential (i-1) carbonyl shifts for orthogonal walk closure."
                            .to_string(),
                },
            ];
            if estimated_mw_kda >= 22.0 {
                exps.push(RecommendedExperiment {
                    name: "TROSY-HNCA".to_string(),
                    priority: 6,
                    rationale:
                        "TROSY sensitivity boost mitigates elevated transverse relaxation above ~22 kDa."
                            .to_string(),
                });
            }
            exps
        }
        PlannerRegime::HighProlineIdp13C => vec![
            RecommendedExperiment {
                name: "13C-CON".to_string(),
                priority: 1,
                rationale:
                    "Protonless 2D (C'(i-1), N(i)) fingerprint observes Proline residues and avoids amide exchange loss."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "CANCO".to_string(),
                priority: 2,
                rationale:
                    "Links sequential (i-1) and intra-residue (i) CA across Proline-rich stretches."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "CBCACON".to_string(),
                priority: 3,
                rationale:
                    "Provides (i-1) CA/CB sidechain typing anchored to the dispersion-rich CON plane."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "CCCON".to_string(),
                priority: 4,
                rationale:
                    "Resolves repetitive Gly/Ala/Pro/Ser segments via full aliphatic sidechain correlations."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "NCACO".to_string(),
                priority: 5,
                rationale:
                    "Adds intra-residue (N, CA, C') connectivity to close breaks across low-complexity tracts."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "15N-HSQC".to_string(),
                priority: 6,
                rationale: if ph >= 7.5 {
                    "Secondary reference for non-Proline amides; monitor signal loss from fast exchange at elevated pH."
                        .to_string()
                } else {
                    "Secondary fast 2D amide reference for non-Proline residues.".to_string()
                },
            },
        ],
        PlannerRegime::IntrinsicallyDisorderedHn => vec![
            RecommendedExperiment {
                name: "15N-HSQC".to_string(),
                priority: 1,
                rationale:
                    "Fast 2D amide fingerprint; pair with lower temperature/pH if solvent exchange attenuates peaks."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "13C-CON".to_string(),
                priority: 2,
                rationale:
                    "High carbonyl/nitrogen dispersion resolves collapsed random-coil amide regions and captures Prolines."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "HN(CA)CO".to_string(),
                priority: 3,
                rationale:
                    "Carbonyl-resolved sequential connectivity exploits superior IDP 13C' chemical-shift dispersion."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "HNCO".to_string(),
                priority: 4,
                rationale:
                    "High-sensitivity sequential carbonyl pairing complementary to HN(CA)CO."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "HNCACB".to_string(),
                priority: 5,
                rationale:
                    "Provides residue-type CA/CB fingerprints for anchor-seed anchoring."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "CBCA(CO)NH".to_string(),
                priority: 6,
                rationale:
                    "Unambiguously isolates (i-1) CA/CB shifts to separate overlapped IDP spin systems."
                        .to_string(),
            },
        ],
        PlannerRegime::LargeSupramolecularMethyl => vec![
            RecommendedExperiment {
                name: "13C-HMQC Methyl-TROSY".to_string(),
                priority: 1,
                rationale:
                    "Cancels intra-methyl dipolar relaxation for sharp high-sensitivity ILVMAT peaks at high MW."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "3D/4D Methyl-NOESY".to_string(),
                priority: 2,
                rationale:
                    "Provides dense through-space methyl–methyl distance networks for structure-based assignment."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "2H/15N-TROSY-HSQC".to_string(),
                priority: 3,
                rationale:
                    "Perdeuterated amide TROSY fingerprint complements methyl probes across solvent-exposed loops."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "HMCM(CG)CBCA".to_string(),
                priority: 4,
                rationale:
                    "Scalar-coupled out-and-back methyl typing and geminal Leu/Val pairing."
                        .to_string(),
            },
            RecommendedExperiment {
                name: "TROSY-HNCA".to_string(),
                priority: 5,
                rationale:
                    "Optional partial backbone linkage for mobile termini and smaller domains."
                        .to_string(),
            },
        ],
    }
}

/// Generate actionable scientific diagnostics summarizing sequence composition,
/// exchange/linewidth risks, crowding, and structure-model confidence.
fn build_diagnostics(seq: &[char], input: &PlannerInput, ctx: DiagnosticsContext) -> Vec<String> {
    let DiagnosticsContext {
        estimated_mw_kda,
        proline_fraction,
        glycine_fraction,
        mean_plddt,
        charge_hydropathy,
        regime,
        crowding_index,
        methyl_count,
    } = ctx;
    let mut notes = Vec::new();
    let n = seq.len();

    notes.push(format!(
        "Regime classified as {regime:?} ({n} aa, ~{estimated_mw_kda:.1} kDa, {:.0} MHz, pH {:.2}, {:.1} K).",
        input.field_mhz, input.ph, input.temperature_k
    ));

    let pro_count = seq.iter().filter(|&&c| c == 'P').count();
    let has_pp_motif = seq.windows(2).any(|w| w == ['P', 'P']);
    let has_pro_cluster = seq
        .windows(10.min(n))
        .any(|w| w.iter().filter(|&&c| c == 'P').count() >= 3);
    if proline_fraction >= PROLINE_IDP_FRACTION_THRESHOLD || has_pp_motif || has_pro_cluster {
        if regime == PlannerRegime::GlobularTripleRes {
            notes.push(format!(
                "Elevated Proline content ({pro_count}/{n}, {:.1}%) in folded backbone: creates up to {pro_count} sequential HN walk chain breaks{}; consider supplemental 13C-detected CON/CANCO to bridge Proline-rich segments.",
                100.0 * proline_fraction,
                if has_pp_motif { " (consecutive PP motifs detected)" } else { "" }
            ));
        } else {
            notes.push(format!(
                "Elevated Proline content ({pro_count}/{n}, {:.1}%): standard HN walks break at Proline{}; 13C-detected CON/CANCO recommended.",
                100.0 * proline_fraction,
                if has_pp_motif { " (consecutive PP motifs detected)" } else { "" }
            ));
        }
    } else if pro_count > 0 {
        notes.push(format!(
            "Proline count: {pro_count}/{n} ({:.1}%) creating up to {pro_count} sequential HN walk breaks.",
            100.0 * proline_fraction
        ));
    }

    let ala_count = seq.iter().filter(|&&c| c == 'A').count();
    let ala_fraction = ala_count as f64 / n as f64;
    if glycine_fraction >= 0.12 || ala_fraction >= 0.12 || crowding_index >= 0.55 {
        notes.push(format!(
            "Crowding alert (index {crowding_index:.2}): Gly {:.1}%, Ala {:.1}% — prioritize carbonyl/CB dispersion and higher field strength.",
            100.0 * glycine_fraction,
            100.0 * ala_fraction
        ));
    }

    if estimated_mw_kda >= HIGH_MW_METHYL_KDA_THRESHOLD {
        notes.push(format!(
            "High molecular weight (~{estimated_mw_kda:.1} kDa): severe 1H/15N/13C line broadening expected; perdeuteration and ILVMAT Methyl-TROSY strongly advised."
        ));
    } else if estimated_mw_kda >= 22.0 {
        notes.push(format!(
            "Moderate-to-high molecular weight (~{estimated_mw_kda:.1} kDa): TROSY-based triple-resonance pulses recommended to preserve sensitivity."
        ));
    }

    if input.ph >= 7.5 {
        notes.push(format!(
            "High pH ({:.2}): rapid base-catalyzed amide proton exchange may attenuate solvent-exposed H^N peaks; consider cooling or 13C-detected CON.",
            input.ph
        ));
    } else if input.ph <= 4.5 {
        notes.push(format!(
            "Acidic pH ({:.2}): slower amide exchange benefits flexible loops; Asp/Glu sidechain protonation will shift nearby 15N/13C resonances.",
            input.ph
        ));
    }

    if let (Some(mean), Some(scores)) = (mean_plddt, input.plddt.as_ref()) {
        let low_frac = scores
            .iter()
            .filter(|&&p| p < C13_IDP_PLDDT_THRESHOLD)
            .count() as f64
            / n as f64;
        notes.push(format!(
            "Structure model pLDDT: mean {mean:.1} ({:.1}% residues < 70; widened uncertainty ellipses applied to disordered segments).",
            100.0 * low_frac
        ));
    } else if let Some(ch) = charge_hydropathy {
        if ch.is_disordered() {
            notes.push(format!(
                "No 3D structure/pLDDT supplied; Uversky (2000) charge-hydropathy predicts disorder (<R>={:.4}, <H>={:.4} < <H>_b={:.4}).",
                ch.mean_abs_charge, ch.mean_hydropathy, ch.boundary_hydropathy
            ));
        } else {
            notes.push(format!(
                "No 3D structure/pLDDT supplied; regime assumes a folded protein based on sequence charge-hydropathy (<R>={:.4}, <H>={:.4} >= <H>_b={:.4}).",
                ch.mean_abs_charge, ch.mean_hydropathy, ch.boundary_hydropathy
            ));
        }
        if (ch.mean_hydropathy - ch.boundary_hydropathy).abs() < UVERSKY_BORDERLINE_MARGIN {
            notes.push(format!(
                "Borderline global charge-hydropathy margin (|<H> - <H>_b| = {:.4} < {:.2}); supply a 3D model/pLDDT to disambiguate local disorder or amphipathic/NAC domains.",
                (ch.mean_hydropathy - ch.boundary_hydropathy).abs(),
                UVERSKY_BORDERLINE_MARGIN
            ));
        }
    }

    notes.push(format!(
        "ILVMAT methyl probes predicted: {methyl_count} cross-peaks."
    ));

    notes
}

/// Build a Day-1 assignment starting-point plan from FASTA (+ optional `pLDDT` & conditions).
pub fn build_starting_point_plan(input: &PlannerInput) -> Result<StartingPointPlan, String> {
    let seq = validate_input(input)?;
    let n = seq.len();

    let estimated_mw_kda = input
        .molecular_weight_kda
        .unwrap_or_else(|| estimate_mw_kda(&seq));
    let proline_fraction = seq.iter().filter(|&&c| c == 'P').count() as f64 / n as f64;
    let glycine_fraction = seq.iter().filter(|&&c| c == 'G').count() as f64 / n as f64;
    let mean_plddt = input
        .plddt
        .as_ref()
        .map(|vals| vals.iter().sum::<f64>() / vals.len() as f64);
    let charge_hydropathy = mean_plddt
        .is_none()
        .then(|| compute_charge_hydropathy(&seq, input.ph));

    let regime = classify_regime(
        estimated_mw_kda,
        proline_fraction,
        mean_plddt,
        input.labeling,
        charge_hydropathy,
    );
    let shifts =
        predict_adjusted_backbone(&seq, input.ph, input.temperature_k, input.ionic_strength_m);

    // Linewidth / ppm-uncertainty scaling: strictly narrows with increasing field_mhz.
    let field_scale = REF_FIELD_MHZ / input.field_mhz;
    let mw_scale_backbone = (estimated_mw_kda / 10.0).clamp(0.75, 4.0).powf(0.32);
    let mw_scale_methyl = (estimated_mw_kda / 10.0).clamp(0.75, 4.0).powf(0.18);
    let dt = input.temperature_k - REF_TEMP_K;

    let mut virtual_hsqc = Vec::with_capacity(n);
    let mut virtual_con = Vec::with_capacity(n);
    let mut virtual_methyl = Vec::new();

    for i in 0..n {
        let aa = seq[i];
        let disorder = disorder_sigma_factor(input.plddt.as_deref(), i, regime);

        // 15N-HSQC: non-Proline backbone amides starting from residue index 1.
        if i >= 1 && aa != 'P' {
            let s = shifts[i];
            virtual_hsqc.push(VirtualPeakEllipse {
                res_index: i,
                aa,
                label: format!("{aa}{}", i + 1),
                experiment: "15N-HSQC".to_string(),
                f2_ppm: s.h,
                f1_ppm: s.n,
                f2_sigma_ppm: 0.045 * field_scale * mw_scale_backbone * disorder,
                f1_sigma_ppm: 0.45 * field_scale * mw_scale_backbone * disorder,
                crowding_score: 0.0,
                is_anchor_seed: false,
            });
        }

        // 13C-CON: all (i-1 C', i N) pairs including Proline at position i.
        if i >= 1 {
            let prev_aa = seq[i - 1];
            let prev_disorder = disorder_sigma_factor(input.plddt.as_deref(), i - 1, regime);
            let pair_disorder = 0.5 * (prev_disorder + disorder);
            virtual_con.push(VirtualPeakEllipse {
                res_index: i,
                aa,
                label: format!("{prev_aa}{}->{aa}{}", i, i + 1),
                experiment: "13C-CON".to_string(),
                f2_ppm: shifts[i - 1].c,
                f1_ppm: shifts[i].n,
                f2_sigma_ppm: 0.25 * field_scale * mw_scale_backbone * pair_disorder,
                f1_sigma_ppm: 0.40 * field_scale * mw_scale_backbone * pair_disorder,
                crowding_score: 0.0,
                is_anchor_seed: false,
            });
        }

        // 13C-Methyl HMQC: ILVMAT methyl probes.
        let prev_aa = (i > 0).then(|| seq[i - 1]);
        let next_aa = (i + 1 < n).then(|| seq[i + 1]);
        let (me_dh, me_dc) = methyl_neighbor_offset(prev_aa, next_aa, dt);
        for &kind in ilvmat_groups_for_aa(aa) {
            let (mu_c, _sd_c, mu_h, _sd_h) = kind.bmrb_prior();
            virtual_methyl.push(VirtualPeakEllipse {
                res_index: i,
                aa,
                label: format!("{aa}{}_{}", i + 1, kind.carbon_atom()),
                experiment: "13C-Methyl HMQC".to_string(),
                f2_ppm: mu_h + me_dh,
                f1_ppm: mu_c + me_dc,
                f2_sigma_ppm: 0.030 * field_scale * mw_scale_methyl * disorder,
                f1_sigma_ppm: 0.28 * field_scale * mw_scale_methyl * disorder,
                crowding_score: 0.0,
                is_anchor_seed: false,
            });
        }
    }

    compute_plane_crowding(&mut virtual_hsqc);
    compute_plane_crowding(&mut virtual_con);
    compute_plane_crowding(&mut virtual_methyl);

    let crowding_index = match regime {
        PlannerRegime::HighProlineIdp13C if !virtual_con.is_empty() => mean_crowding(&virtual_con),
        PlannerRegime::LargeSupramolecularMethyl if !virtual_methyl.is_empty() => {
            mean_crowding(&virtual_methyl)
        }
        _ if !virtual_hsqc.is_empty() => mean_crowding(&virtual_hsqc),
        _ if !virtual_con.is_empty() => mean_crowding(&virtual_con),
        _ => mean_crowding(&virtual_methyl),
    };

    let anchor_seed_indices =
        select_anchor_seeds(&seq, regime, &virtual_hsqc, &virtual_con, &virtual_methyl);
    let anchor_set: BTreeSet<usize> = anchor_seed_indices.iter().copied().collect();

    for p in virtual_hsqc
        .iter_mut()
        .chain(virtual_con.iter_mut())
        .chain(virtual_methyl.iter_mut())
    {
        p.is_anchor_seed = anchor_set.contains(&p.res_index);
    }

    let recommended_experiments = recommend_experiments(regime, input.ph, estimated_mw_kda);
    let diagnostics = build_diagnostics(
        &seq,
        input,
        DiagnosticsContext {
            estimated_mw_kda,
            proline_fraction,
            glycine_fraction,
            mean_plddt,
            charge_hydropathy,
            regime,
            crowding_index,
            methyl_count: virtual_methyl.len(),
        },
    );

    Ok(StartingPointPlan {
        protein_name: input.protein_name.trim().to_string(),
        residue_count: n,
        estimated_mw_kda,
        proline_fraction,
        glycine_fraction,
        regime,
        crowding_index,
        diagnostics,
        recommended_experiments,
        anchor_seed_indices,
        virtual_hsqc,
        virtual_con,
        virtual_methyl,
    })
}

/// Strip directory prefixes so exported JSON never leaks host filesystem paths.
fn sanitize_portable_name(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.contains('/') || trimmed.contains('\\') {
        trimmed
            .rsplit(['/', '\\'])
            .find(|seg| !seg.is_empty())
            .unwrap_or("unnamed_protein")
            .to_string()
    } else {
        trimmed.to_string()
    }
}

/// Serialize a portable `.ferric` starting-point project summary JSON (zero host paths).
pub fn export_plan_ferric_json(plan: &StartingPointPlan) -> Result<String, String> {
    if plan.residue_count == 0 {
        return Err("cannot export starting-point plan with zero residues".to_string());
    }
    if !plan.estimated_mw_kda.is_finite()
        || !plan.proline_fraction.is_finite()
        || !plan.glycine_fraction.is_finite()
        || !plan.crowding_index.is_finite()
    {
        return Err("cannot export starting-point plan containing non-finite metrics".to_string());
    }
    for peak in plan
        .virtual_hsqc
        .iter()
        .chain(plan.virtual_con.iter())
        .chain(plan.virtual_methyl.iter())
    {
        if !peak.f2_ppm.is_finite()
            || !peak.f1_ppm.is_finite()
            || !peak.f2_sigma_ppm.is_finite()
            || !peak.f1_sigma_ppm.is_finite()
            || !peak.crowding_score.is_finite()
        {
            return Err(format!(
                "cannot export starting-point plan with non-finite peak values for '{}'",
                peak.label
            ));
        }
    }

    let mut clean_plan = plan.clone();
    clean_plan.protein_name = sanitize_portable_name(&clean_plan.protein_name);

    let bundle = FerricPlanExport {
        schema_version: EXPORT_SCHEMA_VERSION.to_string(),
        format: EXPORT_FORMAT_TAG.to_string(),
        plan: clean_plan,
    };

    serde_json::to_string_pretty(&bundle)
        .map_err(|e| format!("failed to serialize starting-point plan JSON: {e}"))
}
