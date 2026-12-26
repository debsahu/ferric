//! `POTENCI`-grade sequence-dependent protein random-coil chemical-shift predictor
//! with `i ± 2` neighbor, pH, temperature, and ionic-strength corrections (`T34.3`,
//! `docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! Grounded strictly in peer-reviewed biomolecular NMR literature:
//! - Nielsen, J. T. & Mulder, F. A. A. (*J. Biomol. NMR* **2018**, 70, 141–165) — `POTENCI`.
//! - Tamiola, K., Acar, B. & Mulder, F. A. A. (*J. Am. Chem. Soc.* **2010**, 132, 18000–18003) — `ncIDP`.
//! - Kjaergaard, M., Brander, S. & Poulsen, F. M. (*J. Biomol. NMR* **2011**, 49, 139–149).
//! - Platzer, G., Okon, M. & McIntosh, L. P. (*J. Biomol. NMR* **2014**, 60, 109–129).
//! - Wishart, D. S., Bigam, C. G., Holm, A., Hodges, R. S. & Sykes, B. D. (*J. Biomol. NMR* **1995**, 5, 67–81).
//!
//! All baseline shifts are DSS-referenced (ppm) at `pH 6.5`, `298.15 K`, and `I = 0.15 M`.

use serde::{Deserialize, Serialize};

/// Reference pH for baseline `POTENCI` / `ncIDP` random-coil shifts.
const REF_PH: f64 = 6.5;
/// Reference temperature in Kelvin (`25.0 °C`) for baseline random-coil shifts.
const REF_TEMP_K: f64 = 298.15;
/// Reference ionic strength in Molar for baseline random-coil shifts.
const REF_IONIC_STRENGTH_M: f64 = 0.15;
/// Aqueous Debye–Hückel limiting-law constant `A` at `298.15 K` (`M^(-1/2)`).
const DEBYE_HUCKEL_A: f64 = 0.509;

/// Solution conditions for `POTENCI`-grade coil shift prediction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PotenciConditions {
    /// Sample pH (valid range `[0.0, 14.0]`).
    pub ph: f64,
    /// Sample temperature in Kelvin (default `298.15 K`).
    pub temperature_k: f64,
    /// Ionic strength in Molar (`>= 0.0`, default `0.15 M`).
    pub ionic_strength_m: f64,
}

impl Default for PotenciConditions {
    fn default() -> Self {
        Self {
            ph: REF_PH,
            temperature_k: REF_TEMP_K,
            ionic_strength_m: REF_IONIC_STRENGTH_M,
        }
    }
}

/// Predicted random-coil backbone chemical shifts (ppm, DSS-referenced) for one residue.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PotenciResidueShifts {
    pub res_index: usize,
    pub aa: char,
    pub hn: Option<f64>,
    pub n15: Option<f64>,
    pub ca: Option<f64>,
    pub cb: Option<f64>,
    pub c_prime: Option<f64>,
    pub ha: Option<f64>,
}

/// Six-nucleus additive shift delta vector ordered `[H^N, N, CA, CB, C', HA]`.
#[derive(Clone, Copy, Debug, Default)]
struct ShiftVec {
    hn: f64,
    n15: f64,
    ca: f64,
    cb: f64,
    c_prime: f64,
    ha: f64,
}

impl ShiftVec {
    const fn new(hn: f64, n15: f64, ca: f64, cb: f64, c_prime: f64, ha: f64) -> Self {
        Self {
            hn,
            n15,
            ca,
            cb,
            c_prime,
            ha,
        }
    }

    fn add_scaled(&mut self, other: Self, scale: f64) {
        self.hn += other.hn * scale;
        self.n15 += other.n15 * scale;
        self.ca += other.ca * scale;
        self.cb += other.cb * scale;
        self.c_prime += other.c_prime * scale;
        self.ha += other.ha * scale;
    }
}

/// Compute Henderson–Hasselbalch protonation fraction `1 / (1 + 10^(pH - pKa))`.
///
/// Always returns a finite value clamped to `[0.0, 1.0]`. Non-finite inputs return `0.0`.
pub fn protonation_fraction(ph: f64, pka: f64) -> f64 {
    if ph.is_nan() || pka.is_nan() {
        return 0.0;
    }
    let diff = ph - pka;
    if diff.is_nan() {
        return 0.0;
    }
    if diff >= 300.0 {
        0.0
    } else if diff <= -300.0 {
        1.0
    } else {
        let val = 1.0 / (1.0 + 10.0_f64.powf(diff));
        if val.is_finite() {
            val.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Compute extended Debye–Hückel electrostatic `pKa` shift correction for ionic strength `I` (M):
/// `ΔpKa = -0.509 * charge_product * sqrt(I) / (1 + sqrt(I))` for `I >= 0.0`.
///
/// Here `charge_product` follows `Δ(z²) = z_base² - z_acid²`:
/// - Neutral acids (`Asp`, `Glu`, `Cys`, `Tyr`, C-terminus: `HA⁰ ⇌ A⁻ + H⁺`): `charge_product = +1.0`
///   yields a negative `ΔpKa` (ionic screening stabilizes `A⁻`, lowering `pKa`).
/// - Cationic acids (`His`, `Lys`, `Arg`, N-terminus: `BH⁺ ⇌ B⁰ + H⁺`): `charge_product = -1.0`
///   yields a positive `ΔpKa` (ionic screening stabilizes `BH⁺`, raising `pKa`).
///
/// Negative ionic strengths are clamped to `0.0`; non-finite inputs return `0.0`.
pub fn ionic_strength_pka_shift(charge_product: f64, ionic_strength_m: f64) -> f64 {
    if !charge_product.is_finite() || !ionic_strength_m.is_finite() {
        return 0.0;
    }
    let sqrt_i = ionic_strength_m.max(0.0).sqrt();
    -DEBYE_HUCKEL_A * charge_product * sqrt_i / (1.0 + sqrt_i)
}

/// Validate a sequence string into uppercase standard 20-AA single-letter codes.
fn parse_sequence(sequence: &str) -> Result<Vec<char>, String> {
    let mut seq = Vec::new();
    for ch in sequence.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        let up = ch.to_ascii_uppercase();
        if matches!(
            up,
            'A' | 'R'
                | 'N'
                | 'D'
                | 'C'
                | 'Q'
                | 'E'
                | 'G'
                | 'H'
                | 'I'
                | 'L'
                | 'K'
                | 'M'
                | 'F'
                | 'P'
                | 'S'
                | 'T'
                | 'W'
                | 'Y'
                | 'V'
        ) {
            seq.push(up);
        } else {
            return Err(format!(
                "invalid amino-acid character '{ch}' in sequence for POTENCI prediction"
            ));
        }
    }
    if seq.is_empty() {
        return Err("sequence must not be empty for POTENCI prediction".to_string());
    }
    Ok(seq)
}

/// Validate solution conditions against physical bounds.
fn validate_conditions(conditions: &PotenciConditions) -> Result<(), String> {
    if !conditions.ph.is_finite() || !(0.0..=14.0).contains(&conditions.ph) {
        return Err(format!(
            "invalid pH {}: must be finite and within [0.0, 14.0]",
            conditions.ph
        ));
    }
    if !conditions.temperature_k.is_finite() || conditions.temperature_k <= 0.0 {
        return Err(format!(
            "invalid temperature_k {}: must be finite and > 0.0 K",
            conditions.temperature_k
        ));
    }
    if !conditions.ionic_strength_m.is_finite() || conditions.ionic_strength_m < 0.0 {
        return Err(format!(
            "invalid ionic_strength_m {}: must be finite and >= 0.0 M",
            conditions.ionic_strength_m
        ));
    }
    Ok(())
}

/// Baseline DSS-referenced random-coil chemical shifts (`ncIDP` / Tamiola et al. 2010 Table 1,
/// aligned with `crate::idp_solver::ncidp_base_shifts` for `15N`, adjusted to `pH 6.5`,
/// `298.15 K`, `I = 0.15 M`).
///
/// For `15N`, these baseline values follow the `ncIDP` convention where the preceding-residue
/// correction `prev1_neighbor_corr('G').n15 = -0.95 ppm` maps `ncIDP(X) + Δ_{-1}(G)` onto
/// Wishart et al. (1995) `GGXGG` peptide shifts (mean diff `-0.16 ppm`, RMSE `0.45 ppm`).
fn baseline_coil_shifts(aa: char) -> ShiftVec {
    match aa {
        'A' => ShiftVec::new(8.26, 124.50, 52.48, 19.07, 177.82, 4.32),
        'R' => ShiftVec::new(8.26, 121.30, 56.02, 30.76, 176.35, 4.34),
        'N' => ShiftVec::new(8.40, 119.00, 53.12, 38.74, 175.24, 4.74),
        'D' => ShiftVec::new(8.32, 120.70, 54.22, 41.05, 176.32, 4.62),
        'C' => ShiftVec::new(8.32, 119.80, 58.25, 28.02, 174.65, 4.55),
        'Q' => ShiftVec::new(8.34, 120.30, 55.75, 29.35, 176.04, 4.34),
        'E' => ShiftVec::new(8.38, 121.20, 56.62, 30.02, 176.62, 4.33),
        'G' => ShiftVec::new(8.33, 109.70, 45.14, 0.00, 173.95, 3.97),
        'H' => ShiftVec::new(8.38, 119.60, 55.52, 29.25, 174.85, 4.68),
        'I' => ShiftVec::new(8.04, 121.20, 61.12, 38.68, 176.42, 4.17),
        'L' => ShiftVec::new(8.18, 122.60, 55.12, 42.32, 177.55, 4.35),
        'K' => ShiftVec::new(8.29, 121.60, 56.24, 32.95, 176.62, 4.32),
        'M' => ShiftVec::new(8.28, 120.60, 55.42, 32.78, 176.28, 4.48),
        'F' => ShiftVec::new(8.28, 120.90, 57.74, 39.55, 175.82, 4.62),
        'P' => ShiftVec::new(0.00, 136.80, 63.28, 32.02, 177.26, 4.42),
        'S' => ShiftVec::new(8.31, 116.50, 58.30, 63.76, 174.65, 4.47),
        'T' => ShiftVec::new(8.16, 115.00, 61.78, 69.75, 174.72, 4.35),
        'W' => ShiftVec::new(8.22, 121.70, 57.42, 29.58, 176.12, 4.66),
        'Y' => ShiftVec::new(8.14, 120.80, 57.88, 38.75, 175.88, 4.55),
        'V' => ShiftVec::new(8.06, 120.60, 62.22, 32.82, 176.32, 4.12),
        _ => ShiftVec::default(),
    }
}

/// Preceding (`i - 1`) nearest-neighbor shift corrections (Tamiola et al. 2010 Table 2;
/// Nielsen & Mulder 2018), with `15N` aligned to the `ncIDP` reference frame matching
/// `baseline_coil_shifts` and `crate::idp_solver::ncidp_prev_neighbor_delta` (unshifted).
fn prev1_neighbor_corr(prev: char) -> ShiftVec {
    match prev {
        'A' => ShiftVec::new(0.00, -0.55, 0.00, 0.00, 0.00, 0.00),
        'R' => ShiftVec::new(0.02, 0.62, -0.05, 0.02, -0.04, 0.01),
        'N' => ShiftVec::new(0.04, 0.42, -0.08, 0.03, -0.06, 0.02),
        'D' => ShiftVec::new(0.03, 0.32, -0.07, 0.03, -0.05, 0.02),
        'C' => ShiftVec::new(0.05, 0.80, -0.10, 0.04, -0.08, 0.02),
        'Q' => ShiftVec::new(0.01, 0.62, -0.04, 0.02, -0.03, 0.01),
        'E' => ShiftVec::new(0.02, 0.52, -0.04, 0.02, -0.03, 0.01),
        'G' => ShiftVec::new(0.04, -0.95, 0.05, -0.02, 0.08, 0.01),
        'H' => ShiftVec::new(-0.02, 1.05, -0.08, 0.02, -0.06, -0.01),
        'I' => ShiftVec::new(0.07, 2.85, -0.12, 0.05, -0.10, 0.02),
        'L' => ShiftVec::new(-0.02, 0.68, -0.04, 0.01, -0.02, -0.01),
        'K' => ShiftVec::new(0.01, 0.60, -0.05, 0.02, -0.04, 0.01),
        'M' => ShiftVec::new(0.01, 0.60, -0.04, 0.01, -0.03, 0.00),
        'F' => ShiftVec::new(-0.08, 1.42, -0.15, 0.04, -0.10, -0.05),
        'P' => ShiftVec::new(0.03, 1.10, -0.10, 0.05, -0.08, 0.02),
        'S' => ShiftVec::new(0.04, 0.20, -0.08, 0.03, -0.06, 0.02),
        'T' => ShiftVec::new(0.06, 1.55, -0.11, 0.05, -0.09, 0.02),
        'W' => ShiftVec::new(-0.10, 1.30, -0.16, 0.05, -0.12, -0.07),
        'Y' => ShiftVec::new(-0.08, 1.50, -0.14, 0.04, -0.10, -0.05),
        'V' => ShiftVec::new(0.07, 2.55, -0.12, 0.05, -0.10, 0.02),
        _ => ShiftVec::default(),
    }
}

/// Succeeding (`i + 1`) nearest-neighbor shift corrections, including strong pre-Proline effects
/// (Wishart et al. 1995 Table 3; Tamiola et al. 2010; Nielsen & Mulder 2018).
fn next1_neighbor_corr(cur: char, next: char) -> ShiftVec {
    if next == 'P' {
        return if cur == 'G' {
            ShiftVec::new(-0.04, 0.85, -1.00, 0.00, -1.50, 0.20)
        } else {
            ShiftVec::new(-0.05, 1.05, -1.95, 0.22, -1.95, 0.24)
        };
    }
    match next {
        'V' | 'I' | 'T' => ShiftVec::new(0.03, -0.35, -0.10, 0.04, -0.22, 0.01),
        'F' | 'Y' | 'W' => ShiftVec::new(-0.06, 0.10, -0.12, 0.03, -0.18, -0.05),
        'G' => ShiftVec::new(0.01, 0.20, 0.04, -0.02, 0.15, 0.00),
        'D' | 'E' => ShiftVec::new(0.02, 0.15, 0.02, -0.01, 0.05, 0.01),
        'N' | 'Q' => ShiftVec::new(0.01, 0.10, -0.02, 0.01, -0.04, 0.00),
        'S' => ShiftVec::new(0.02, 0.15, -0.03, 0.01, -0.12, 0.01),
        'K' | 'R' => ShiftVec::new(0.01, -0.10, -0.02, 0.01, -0.08, 0.00),
        'H' => ShiftVec::new(-0.02, 0.08, -0.05, 0.01, -0.08, -0.02),
        'C' => ShiftVec::new(0.01, 0.12, -0.04, 0.02, -0.08, 0.01),
        _ => ShiftVec::default(),
    }
}

/// Next-nearest preceding (`i - 2`) neighbor corrections (Nielsen & Mulder 2018).
fn prev2_neighbor_corr(prev2: char) -> ShiftVec {
    match prev2 {
        'P' => ShiftVec::new(-0.02, 0.18, -0.08, 0.02, -0.06, 0.01),
        'F' | 'Y' | 'W' => ShiftVec::new(-0.04, 0.20, -0.05, 0.02, -0.04, -0.03),
        'V' | 'I' | 'T' => ShiftVec::new(0.02, 0.25, -0.05, 0.02, -0.06, 0.01),
        'G' => ShiftVec::new(0.01, -0.18, 0.02, -0.01, 0.05, 0.00),
        'D' | 'E' => ShiftVec::new(0.01, 0.10, -0.02, 0.01, -0.02, 0.00),
        'K' | 'R' => ShiftVec::new(0.00, 0.06, -0.01, 0.00, -0.02, 0.00),
        _ => ShiftVec::default(),
    }
}

/// Next-nearest succeeding (`i + 2`) neighbor corrections (Nielsen & Mulder 2018).
fn next2_neighbor_corr(next2: char) -> ShiftVec {
    match next2 {
        'P' => ShiftVec::new(-0.02, 0.22, -0.18, 0.04, -0.14, 0.04),
        'F' | 'Y' | 'W' => ShiftVec::new(-0.04, 0.08, -0.06, 0.02, -0.04, -0.03),
        'V' | 'I' | 'T' => ShiftVec::new(0.01, -0.12, -0.04, 0.01, -0.06, 0.00),
        'G' => ShiftVec::new(0.00, 0.10, 0.02, -0.01, 0.05, 0.00),
        'D' | 'E' => ShiftVec::new(0.01, 0.06, -0.01, 0.00, -0.02, 0.00),
        'K' | 'R' => ShiftVec::new(0.00, -0.05, -0.01, 0.00, -0.02, 0.00),
        _ => ShiftVec::default(),
    }
}

/// Sidechain titration parameters (`pKa0`, `charge_product = z_base² - z_acid²`, and
/// `δ_protonated - δ_deprotonated` ppm shifts from Platzer et al. 2014).
struct TitrationParams {
    pka0: f64,
    charge_product: f64,
    /// Shift difference `δ(protonated) - δ(deprotonated)` (ppm).
    delta_prot_minus_deprot: ShiftVec,
}

fn sidechain_titration(aa: char) -> Option<TitrationParams> {
    match aa {
        'D' => Some(TitrationParams {
            pka0: 3.86,
            charge_product: 1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.16, -0.35, -1.48, -3.25, -1.05, 0.14),
        }),
        'E' => Some(TitrationParams {
            pka0: 4.34,
            charge_product: 1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.10, 0.25, -1.38, -1.65, -0.75, 0.09),
        }),
        'H' => Some(TitrationParams {
            pka0: 6.45,
            charge_product: -1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.22, 0.90, -1.25, -0.85, -0.75, 0.12),
        }),
        'C' => Some(TitrationParams {
            pka0: 8.49,
            charge_product: 1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.12, -0.40, -1.90, -3.60, -0.90, 0.18),
        }),
        'Y' => Some(TitrationParams {
            pka0: 9.76,
            charge_product: 1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.06, 0.20, -0.45, -0.35, -0.25, 0.08),
        }),
        'K' => Some(TitrationParams {
            pka0: 10.34,
            charge_product: -1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.08, 0.40, -0.65, -1.50, -0.40, 0.10),
        }),
        'R' => Some(TitrationParams {
            pka0: 12.10,
            charge_product: -1.0,
            delta_prot_minus_deprot: ShiftVec::new(0.05, 0.30, -0.50, -0.40, -0.30, 0.06),
        }),
        _ => None,
    }
}

/// Linear temperature coefficients `dδ/dT` (ppm/K) relative to `298.15 K`
/// (Kjaergaard et al. 2011; `dδ(H^N)/dT ≈ -6.0 to -8.5 ppb/K`).
fn temperature_coeffs(aa: char) -> ShiftVec {
    let (hn_t, n_t) = match aa {
        'A' => (-0.0068, -0.020),
        'R' => (-0.0072, -0.019),
        'N' => (-0.0078, -0.022),
        'D' => (-0.0074, -0.021),
        'C' => (-0.0071, -0.020),
        'Q' => (-0.0075, -0.021),
        'E' => (-0.0073, -0.019),
        'G' => (-0.0064, -0.024),
        'H' => (-0.0079, -0.022),
        'I' => (-0.0069, -0.018),
        'L' => (-0.0072, -0.020),
        'K' => (-0.0073, -0.020),
        'M' => (-0.0070, -0.019),
        'F' => (-0.0080, -0.021),
        'P' => (0.0000, -0.016),
        'S' => (-0.0076, -0.023),
        'T' => (-0.0074, -0.022),
        'W' => (-0.0082, -0.021),
        'Y' => (-0.0079, -0.020),
        'V' => (-0.0068, -0.018),
        _ => (-0.0070, -0.020),
    };
    ShiftVec::new(hn_t, n_t, -0.0025, 0.0030, -0.0055, -0.0005)
}

/// Predict `i ± 2` neighbor, pH, temperature, and ionic-strength corrected random-coil shifts.
///
/// Rejects empty sequences, non-standard amino-acid codes, non-finite or out-of-range
/// `ph` outside `[0.0, 14.0]`, `temperature_k <= 0.0`, and `ionic_strength_m < 0.0`.
/// The N-terminal residue (`res_index == 0`) always reports `hn = None` and `n15 = None`
/// (free α-amine is unobservable in `15N-HSQC`); Proline always reports `hn = None`;
/// Glycine always reports `cb = None`.
pub fn predict_potenci_coil_shifts(
    sequence: &str,
    conditions: &PotenciConditions,
) -> Result<Vec<PotenciResidueShifts>, String> {
    predict_potenci_coil_shifts_with_seq_ids(sequence, None, conditions)
}

/// Variant of [`predict_potenci_coil_shifts`] that breaks `i±1` and `i±2` sequence-neighbor
/// corrections across gaps when `seq_ids` is non-contiguous (`seq_ids[b] != seq_ids[a] + (b - a)`).
pub fn predict_potenci_coil_shifts_with_seq_ids(
    sequence: &str,
    seq_ids: Option<&[i32]>,
    conditions: &PotenciConditions,
) -> Result<Vec<PotenciResidueShifts>, String> {
    validate_conditions(conditions)?;
    let seq = parse_sequence(sequence)?;
    let len = seq.len();
    let ids_opt = seq_ids.filter(|ids| ids.len() == len);
    let is_contig = |a: usize, b: usize| -> bool {
        ids_opt.is_none_or(|ids| {
            let delta = (b as i64) - (a as i64);
            i64::from(ids[b]) - i64::from(ids[a]) == delta
        })
    };
    let dt = conditions.temperature_k - REF_TEMP_K;

    let mut out = Vec::with_capacity(len);
    for (i, &aa) in seq.iter().enumerate() {
        let mut s = baseline_coil_shifts(aa);

        // 1. Sequence-neighbor corrections (`i - 2`, `i - 1`, `i + 1`, `i + 2`), broken at gaps.
        if i >= 2 && is_contig(i - 2, i) {
            s.add_scaled(prev2_neighbor_corr(seq[i - 2]), 1.0);
        }
        if i >= 1 && is_contig(i - 1, i) {
            s.add_scaled(prev1_neighbor_corr(seq[i - 1]), 1.0);
        }
        if i + 1 < len && is_contig(i, i + 1) {
            s.add_scaled(next1_neighbor_corr(aa, seq[i + 1]), 1.0);
        }
        if i + 2 < len && is_contig(i, i + 2) {
            s.add_scaled(next2_neighbor_corr(seq[i + 2]), 1.0);
        }

        // 2. Sidechain Henderson–Hasselbalch pH titration with Debye–Hückel ionic-strength pKa shift.
        if let Some(tit) = sidechain_titration(aa) {
            let pka_eff = tit.pka0
                + ionic_strength_pka_shift(tit.charge_product, conditions.ionic_strength_m);
            let pka_ref =
                tit.pka0 + ionic_strength_pka_shift(tit.charge_product, REF_IONIC_STRENGTH_M);
            let df = protonation_fraction(conditions.ph, pka_eff)
                - protonation_fraction(REF_PH, pka_ref);
            s.add_scaled(tit.delta_prot_minus_deprot, df);
        }

        // 3. N-terminal α-amino titration (`pKa0 = 7.70`, cationic acid -> `charge_product = -1.0`).
        if i == 0 {
            const N_TERM_PKA0: f64 = 7.70;
            const N_TERM_DELTA: ShiftVec = ShiftVec::new(0.15, 0.50, -1.10, -0.80, -3.10, 0.25);
            let pka_eff = N_TERM_PKA0 + ionic_strength_pka_shift(-1.0, conditions.ionic_strength_m);
            let pka_ref = N_TERM_PKA0 + ionic_strength_pka_shift(-1.0, REF_IONIC_STRENGTH_M);
            let df = protonation_fraction(conditions.ph, pka_eff)
                - protonation_fraction(REF_PH, pka_ref);
            s.add_scaled(N_TERM_DELTA, df);
        }

        // 4. C-terminal α-carboxyl deprotonation shift relative to an internal peptide bond
        // (`pKa0 = 3.55`, neutral acid -> `charge_product = +1.0`). Unlike sidechain baselines,
        // `baseline_coil_shifts` represents an internal `-CO-NH-` amide rather than a free
        // `-COO-`, so apply the full `f_deprot` shift directly (downfield `+4.50 ppm` on `15N`,
        // `+4.00 ppm` on `C'`, `+1.20 ppm` on `CA`, upfield `-0.25 ppm` on `H^N` and `HA`,
        // consistent with `struct_shifts.rs` and BMRB free C-termini).
        if i + 1 == len {
            const C_TERM_PKA0: f64 = 3.55;
            const C_TERM_DEPROT_SHIFT: ShiftVec =
                ShiftVec::new(-0.25, 4.50, 1.20, 0.00, 4.00, -0.25);
            let pka_eff = C_TERM_PKA0 + ionic_strength_pka_shift(1.0, conditions.ionic_strength_m);
            let f_deprot = 1.0 - protonation_fraction(conditions.ph, pka_eff);
            s.add_scaled(C_TERM_DEPROT_SHIFT, f_deprot);
        }

        // 5. Linear temperature coefficients relative to `298.15 K`.
        if dt != 0.0 {
            s.add_scaled(temperature_coeffs(aa), dt);
        }

        // Free N-terminal α-amine (`i == 0`) is unobservable in `15N-HSQC`.
        let hn = (i > 0 && aa != 'P').then_some(s.hn);
        let n15 = (i > 0).then_some(s.n15);
        let ca = Some(s.ca);
        let cb = (aa != 'G').then_some(s.cb);
        let c_prime = Some(s.c_prime);
        let ha = Some(s.ha);

        for (label, val) in [
            ("H", hn),
            ("N", n15),
            ("CA", ca),
            ("CB", cb),
            ("C", c_prime),
            ("HA", ha),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(format!(
                        "non-finite predicted {label} shift at residue {} ({aa})",
                        i + 1
                    ));
                }
            }
        }

        out.push(PotenciResidueShifts {
            res_index: i,
            aa,
            hn,
            n15,
            ca,
            cb,
            c_prime,
            ha,
        });
    }

    Ok(out)
}
