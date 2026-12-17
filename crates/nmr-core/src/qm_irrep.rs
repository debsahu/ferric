//! Composite-spin symmetry irreducible representation (irrep) block decomposition and
//! sparse $M_z$-sector CSR Chebyshev time-domain NMR propagator (`T30.11`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Original pure-Rust implementation derived strictly from peer-reviewed literature:
//! - Whitman, D. R. "Direct analysis of NMR spectra", *J. Mol. Spectrosc.* **1963**, 10, 250
//!   (symmetry-adapted composite-particle decomposition of symmetric NMR spin Hamiltonians).
//! - Forsén, S.; Hoffman, R. A. (*J. Chem. Phys.* **1963**, 39, 2892) and Hoffman, R. A.;
//!   Forsén, S. (*Prog. Nucl. Magn. Reson. Spectrosc.* **1966**, 1, 15–204) (composite-spin
//!   symmetry decomposition and multi-spin resonance analysis).
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (Zeeman product basis, total $M_z$
//!   block factorization, and composite-spin transition rules).
//! - Kuprov, I.; Wagner-Rundell, N.; Hore, P. J. "Polynomially scaling spin dynamics simulation
//!   algorithm based on adaptive state-space restriction", *J. Magn. Reson.* **2007** (sparse
//!   restricted spin state spaces and matrix-free propagation for large coupled spin networks).
//! - Tal-Ezer, H.; Kosloff, R. "An accurate and efficient scheme for propagating the time
//!   dependent Schrödinger equation", *J. Chem. Phys.* **1984**, 81, 3967–3971; Kosloff, R.
//!   "Time-dependent quantum-mechanical methods for molecular dynamics", *J. Phys. Chem.* **1988**,
//!   92, 2087–2100 (Bessel-weighted Chebyshev polynomial propagation of $e^{-iHt}$).
//! - Otting, G.; Widmer, H.; Wagner, G.; Wüthrich, K. (*J. Magn. Reson.* **1986**, 66, 187–193)
//!   (first-point trapezoidal scaling `0.5` eliminating causal-FFT baseline offset).

use std::f64::consts::{LN_2, PI};

use serde::{Deserialize, Serialize};

use crate::fid::Complex64;
use crate::multiplet::MultipletError;
use crate::ops::{fft_arbitrary_in_place, fftshift_in_place};
use crate::qm_multiplet::{
    evaluate_qm_spectrum, symmetric_eigen_householder_ql, QmCoupling, QmLineshapeConfig, QmSpin,
    QmSpinSystem, QmTransition, MAX_QM_SPINS,
};

/// Maximum spin count supported by the sparse $M_z$-sector CSR Chebyshev simulator.
pub const MAX_SPARSE_QM_SPINS: usize = 16;

/// Maximum spin count supported by the independent exact $M_z$-block Householder+QL reference
/// solver (`C(12, 6) = 924`).
pub const MAX_EXACT_MZ_SPINS: usize = 12;

/// Default maximum $M_z$-sector dimension (`max_k dim(H_k)`) for which `ChebyshevSimConfig`
/// automatically selects exact deterministic basis trace (`256` covers up to $N = 10$ spins,
/// where $\binom{10}{5} = 252 \le 256$).
pub const DEFAULT_EXACT_TRACE_MAX_SECTOR_DIM: usize = 256;

/// Default number of deterministic random-phase probe pairs used when the largest $M_z$ sector
/// exceeds `max_exact_sector_dim` and `ChebyshevSimConfig::n_probes` is `None`.
pub const DEFAULT_STOCHASTIC_PROBES: usize = 32;

/// Maximum product-state dimension allowed for a single irrep sector in Part A before
/// failing closed and directing the caller to the Part B sparse Chebyshev engine.
const MAX_IRREP_SECTOR_STATES: usize = 200_000;

/// Maximum single $M_z$ block matrix dimension diagonalized via dense Householder+QL in Part A.
const MAX_IRREP_BLOCK_DIM: usize = 2_048;

// ============================================================================
// Part A: Composite-Spin Symmetry Irrep Block Decomposition
// ============================================================================

/// A magnetically equivalent group of `n_spins` spin-1/2 nuclei sharing a chemical shift,
/// intra-group scalar coupling `j_intra_hz`, and identical inter-group couplings to all external
/// groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquivalentSpinGroup {
    pub label: String,
    pub n_spins: usize,
    pub shift_ppm: f64,
    pub j_intra_hz: f64,
}

impl EquivalentSpinGroup {
    /// Construct an equivalent spin-1/2 group.
    pub fn new(label: impl Into<String>, n_spins: usize, shift_ppm: f64, j_intra_hz: f64) -> Self {
        Self {
            label: label.into(),
            n_spins,
            shift_ppm,
            j_intra_hz,
        }
    }
}

/// Scalar coupling $J_{\text{Hz}}$ shared identically by every spin in `group_a` with every
/// spin in `group_b`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InterGroupCoupling {
    pub group_a: usize,
    pub group_b: usize,
    pub j_hz: f64,
}

impl InterGroupCoupling {
    /// Construct a canonically ordered inter-group coupling (`group_a <= group_b`).
    pub fn new(a: usize, b: usize, j_hz: f64) -> Self {
        if a <= b {
            Self {
                group_a: a,
                group_b: b,
                j_hz,
            }
        } else {
            Self {
                group_a: b,
                group_b: a,
                j_hz,
            }
        }
    }
}

/// Strongly coupled NMR spin system decomposed into magnetically equivalent spin-1/2 groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeSpinSystem {
    pub groups: Vec<EquivalentSpinGroup>,
    pub couplings: Vec<InterGroupCoupling>,
    pub field_mhz: f64,
}

impl CompositeSpinSystem {
    /// Total number of physical spin-1/2 nuclei $\sum_g n_g$.
    pub fn total_spins(&self) -> usize {
        self.groups.iter().map(|g| g.n_spins).sum()
    }

    /// Fail-closed validation of group counts, shifts, couplings, and spectrometer frequency.
    pub fn validate(&self) -> Result<(), MultipletError> {
        if self.groups.is_empty() {
            return Err(MultipletError::InvalidParameter(
                "CompositeSpinSystem requires at least one EquivalentSpinGroup".to_string(),
            ));
        }
        if !self.field_mhz.is_finite() || self.field_mhz <= 0.0 {
            return Err(MultipletError::InvalidParameter(format!(
                "field_mhz must be finite and > 0, got {}",
                self.field_mhz
            )));
        }
        let mut total_n = 0usize;
        for (idx, g) in self.groups.iter().enumerate() {
            if g.n_spins == 0 {
                return Err(MultipletError::InvalidParameter(format!(
                    "equivalent group {idx} ({}) must have n_spins >= 1",
                    g.label
                )));
            }
            if !g.shift_ppm.is_finite() || !g.j_intra_hz.is_finite() {
                return Err(MultipletError::InvalidParameter(format!(
                    "equivalent group {idx} ({}) has non-finite shift_ppm or j_intra_hz",
                    g.label
                )));
            }
            total_n = total_n
                .checked_add(g.n_spins)
                .ok_or_else(|| MultipletError::InvalidParameter("total_spins overflow".into()))?;
        }
        if total_n > 1000 {
            return Err(MultipletError::InvalidParameter(format!(
                "total spin count {total_n} exceeds 1000 limit"
            )));
        }

        let ng = self.groups.len();
        let mut seen = Vec::with_capacity(self.couplings.len());
        for c in &self.couplings {
            if c.group_a >= ng || c.group_b >= ng || c.group_a == c.group_b {
                return Err(MultipletError::InvalidParameter(format!(
                    "invalid inter-group coupling ({}, {}) for {ng} groups",
                    c.group_a, c.group_b
                )));
            }
            if !c.j_hz.is_finite() {
                return Err(MultipletError::InvalidParameter(format!(
                    "coupling ({}, {}) has non-finite j_hz={}",
                    c.group_a, c.group_b, c.j_hz
                )));
            }
            let key = (c.group_a.min(c.group_b), c.group_a.max(c.group_b));
            if seen.contains(&key) {
                return Err(MultipletError::InvalidParameter(format!(
                    "duplicate inter-group coupling ({}, {})",
                    key.0, key.1
                )));
            }
            seen.push(key);
        }
        Ok(())
    }

    /// Expand a small (`total_spins <= MAX_QM_SPINS`) composite system into an explicit
    /// full-Hilbert `QmSpinSystem` for exact cross-validation against `simulate_qm_transitions`.
    pub fn to_full_qm_spin_system(&self) -> Result<QmSpinSystem, MultipletError> {
        self.validate()?;
        let total = self.total_spins();
        if total > MAX_QM_SPINS {
            return Err(MultipletError::InvalidParameter(format!(
                "cannot expand {total}-spin composite system to dense QmSpinSystem (max {MAX_QM_SPINS})"
            )));
        }
        let mut spins = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(self.groups.len());
        for g in &self.groups {
            offsets.push(spins.len());
            for k in 0..g.n_spins {
                spins.push(QmSpin::new(format!("{}_{}", g.label, k + 1), g.shift_ppm));
            }
        }
        let mut couplings = Vec::new();
        for (gi, g) in self.groups.iter().enumerate() {
            let off = offsets[gi];
            if g.j_intra_hz != 0.0 {
                for a in 0..g.n_spins {
                    for b in (a + 1)..g.n_spins {
                        couplings.push(QmCoupling::new(off + a, off + b, g.j_intra_hz));
                    }
                }
            }
        }
        for c in &self.couplings {
            let off_a = offsets[c.group_a];
            let off_b = offsets[c.group_b];
            let na = self.groups[c.group_a].n_spins;
            let nb = self.groups[c.group_b].n_spins;
            for ia in 0..na {
                for ib in 0..nb {
                    couplings.push(QmCoupling::new(off_a + ia, off_b + ib, c.j_hz));
                }
            }
        }
        Ok(QmSpinSystem {
            spins,
            couplings,
            field_mhz: self.field_mhz,
        })
    }
}

/// Exact `u128` binomial coefficient $\binom{n}{k}$.
fn binom_u128(n: usize, k: usize) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut num = 1u128;
    for i in 1..=k {
        let factor = (n - k + i) as u128;
        num = num.checked_mul(factor)? / (i as u128);
    }
    Some(num)
}

/// Exact Clebsch-Gordan / Catalan irrep multiplicity $g(n, I)$ for $n$ equivalent spin-1/2
/// particles coupled to total spin $I = \text{doubled\_spin} / 2$:
///
/// $$g(n, I) = \binom{n}{n/2 - I} - \binom{n}{n/2 - I - 1}$$
///
/// Returns `0` if `doubled_spin > n` or `(n - doubled_spin)` is odd.
///
/// Examples:
/// - `CH2` (`n = 2`): `doubled_spin = 2` ($I=1$) $\to 1$, `doubled_spin = 0` ($I=0$) $\to 1$.
/// - `CH3` (`n = 3`): `doubled_spin = 3` ($I=3/2$) $\to 1$, `doubled_spin = 1` ($I=1/2$) $\to 2$.
pub fn irrep_multiplicity(n: usize, doubled_spin: usize) -> usize {
    if doubled_spin > n || !((n - doubled_spin).is_multiple_of(2)) {
        return 0;
    }
    let r = (n - doubled_spin) / 2;
    let c0 = binom_u128(n, r).unwrap_or(0);
    let c1 = if r > 0 {
        binom_u128(n, r - 1).unwrap_or(0)
    } else {
        0
    };
    usize::try_from(c0.saturating_sub(c1)).unwrap_or(usize::MAX)
}

/// Enumerate all non-zero `(doubled_spin, multiplicity)` irrep components for `n` equivalent
/// spin-1/2 nuclei, ordered from highest spin `doubled_spin = n` down to `n % 2`.
pub fn composite_irrep_components(n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(n / 2 + 1);
    let mut d = n as isize;
    while d >= 0 {
        let du = d as usize;
        let g = irrep_multiplicity(n, du);
        if g > 0 {
            out.push((du, g));
        }
        d -= 2;
    }
    out
}

/// Coalesce degenerate or nearly coincident transitions whose `freq_hz` differ by at most `tol_hz`
/// into single intensity-summed lines sorted descending by `shift_ppm` (tie-break intensity descending).
pub fn coalesce_transitions(transitions: &[QmTransition], tol_hz: f64) -> Vec<QmTransition> {
    if transitions.is_empty() {
        return Vec::new();
    }
    let tol = tol_hz.max(0.0);
    let mut sorted = transitions.to_vec();
    sorted.sort_by(|a, b| {
        b.freq_hz
            .total_cmp(&a.freq_hz)
            .then_with(|| b.intensity.total_cmp(&a.intensity))
    });

    let mut merged: Vec<QmTransition> = Vec::with_capacity(sorted.len());
    let mut cur = sorted[0];
    let mut weighted_freq = cur.freq_hz * cur.intensity;
    let mut weighted_shift = cur.shift_ppm * cur.intensity;
    let mut dom_int = cur.intensity;

    for tr in sorted.into_iter().skip(1) {
        if (cur.freq_hz - tr.freq_hz).abs() <= tol {
            let new_int = cur.intensity + tr.intensity;
            weighted_freq += tr.freq_hz * tr.intensity;
            weighted_shift += tr.shift_ppm * tr.intensity;
            if tr.intensity > dom_int {
                dom_int = tr.intensity;
                cur.lower_block = tr.lower_block;
                cur.upper_block = tr.upper_block;
            }
            cur.intensity = new_int;
            if new_int > 0.0 {
                cur.freq_hz = weighted_freq / new_int;
                cur.shift_ppm = weighted_shift / new_int;
            }
        } else {
            merged.push(cur);
            cur = tr;
            weighted_freq = cur.freq_hz * cur.intensity;
            weighted_shift = cur.shift_ppm * cur.intensity;
            dom_int = cur.intensity;
        }
    }
    merged.push(cur);

    merged.sort_by(|a, b| {
        b.shift_ppm
            .total_cmp(&a.shift_ppm)
            .then_with(|| b.intensity.total_cmp(&a.intensity))
    });
    merged
}

struct IrrepSolveCtx<'a> {
    system: &'a CompositeSpinSystem,
    nu_rel_hz: &'a [f64],
    center_hz: f64,
    total_spins: usize,
    norm: f64,
}

/// Solve a single composite-spin irrep sector `(d_0, ..., d_{G-1})` with total multiplicity `mult`
/// and append allowed $\Delta M_z = +1$ transitions into `out`.
fn solve_composite_irrep_sector(
    ctx: &IrrepSolveCtx<'_>,
    doubled_spins: &[usize],
    mult: f64,
    out: &mut Vec<QmTransition>,
) -> Result<(), MultipletError> {
    let system = ctx.system;
    let nu_rel_hz = ctx.nu_rel_hz;
    let center_hz = ctx.center_hz;
    let total_spins = ctx.total_spins;
    let norm = ctx.norm;
    let ng = doubled_spins.len();
    let mut sector_states = 1usize;
    let mut radices = Vec::with_capacity(ng);
    for &d in doubled_spins {
        let r = d + 1;
        radices.push(r);
        sector_states = sector_states.checked_mul(r).ok_or_else(|| {
            MultipletError::InvalidParameter("irrep sector dimension overflow".to_string())
        })?;
    }
    if sector_states > MAX_IRREP_SECTOR_STATES {
        return Err(MultipletError::InvalidParameter(format!(
            "irrep sector state count ({sector_states}) exceeds limit ({MAX_IRREP_SECTOR_STATES}); use sparse Chebyshev solver"
        )));
    }

    let mut strides = vec![1usize; ng];
    for g in (0..ng.saturating_sub(1)).rev() {
        strides[g] = strides[g + 1] * radices[g + 1];
    }

    let total_d: usize = doubled_spins.iter().sum();
    if total_d == 0 {
        return Ok(());
    }
    let full_k_offset = (total_spins - total_d) / 2;

    // Constant intra-group scalar energy shift for this irrep sector.
    let mut e_intra = 0.0_f64;
    for (g_idx, grp) in system.groups.iter().enumerate() {
        if grp.j_intra_hz != 0.0 {
            let i_val = 0.5 * (doubled_spins[g_idx] as f64);
            e_intra += 0.5 * grp.j_intra_hz * (i_val * (i_val + 1.0) - 0.75 * (grp.n_spins as f64));
        }
    }

    let mut blocks: Vec<Vec<usize>> = vec![Vec::new(); total_d + 1];
    let mut state_pos = vec![0usize; sector_states];
    let mut coords = vec![0usize; ng];

    for (flat_idx, pos_slot) in state_pos.iter_mut().enumerate() {
        let mut rem = flat_idx;
        let mut k = 0usize;
        for g in 0..ng {
            let x_g = rem / strides[g];
            rem %= strides[g];
            coords[g] = x_g;
            k += x_g;
        }
        *pos_slot = blocks[k].len();
        blocks[k].push(flat_idx);
    }

    for (k, blk) in blocks.iter().enumerate() {
        if blk.len() > MAX_IRREP_BLOCK_DIM {
            return Err(MultipletError::InvalidParameter(format!(
                "irrep Mz block {k} dimension ({}) exceeds {MAX_IRREP_BLOCK_DIM}; use sparse Chebyshev solver",
                blk.len()
            )));
        }
    }

    struct IrrepEigenBlock {
        evals: Vec<f64>,
        evecs: Vec<f64>,
    }

    let mut solved = Vec::with_capacity(total_d + 1);
    let mut m_vals = vec![0.0_f64; ng];

    for states in &blocks {
        let dim = states.len();
        let mut h = vec![0.0_f64; dim * dim];
        for (a, &flat_a) in states.iter().enumerate() {
            let mut rem = flat_a;
            let mut diag = e_intra;
            for g in 0..ng {
                let x_g = rem / strides[g];
                rem %= strides[g];
                coords[g] = x_g;
                let m_g = (x_g as f64) - 0.5 * (doubled_spins[g] as f64);
                m_vals[g] = m_g;
                diag += nu_rel_hz[g] * m_g;
            }
            for c in &system.couplings {
                let ga = c.group_a;
                let gb = c.group_b;
                let ma = m_vals[ga];
                let mb = m_vals[gb];
                diag += c.j_hz * ma * mb;

                // Ladder term 0.5 * J * (I_a^+ I_b^- + I_a^- I_b^+):
                // Applying I_a^+ I_b^- on (coords[ga] < d_a, coords[gb] > 0) populates both
                // upper and lower triangles symmetrically.
                let da = doubled_spins[ga];
                let xa = coords[ga];
                let xb = coords[gb];
                if xa < da && xb > 0 {
                    let ia = 0.5 * (da as f64);
                    let ib = 0.5 * (doubled_spins[gb] as f64);
                    let lad_a = ((ia - ma) * (ia + ma + 1.0)).sqrt();
                    let lad_b = ((ib + mb) * (ib - mb + 1.0)).sqrt();
                    let off_val = 0.5 * c.j_hz * lad_a * lad_b;
                    let flat_b = flat_a + strides[ga] - strides[gb];
                    let b = state_pos[flat_b];
                    h[a * dim + b] += off_val;
                    h[b * dim + a] += off_val;
                }
            }
            h[a * dim + a] += diag;
        }
        let (evals, evecs) = symmetric_eigen_householder_ql(&h, dim)?;
        solved.push(IrrepEigenBlock { evals, evecs });
    }

    for k in 0..total_d {
        let states_k = &blocks[k];
        let d0 = states_k.len();
        let d1 = blocks[k + 1].len();
        let blk0 = &solved[k];
        let blk1 = &solved[k + 1];

        let mut w = vec![0.0_f64; d0 * d1];
        for (a, &flat_a) in states_k.iter().enumerate() {
            let mut rem = flat_a;
            let w_row = &mut w[a * d1..(a + 1) * d1];
            for g in 0..ng {
                let x_g = rem / strides[g];
                rem %= strides[g];
                let d_g = doubled_spins[g];
                if x_g < d_g {
                    let i_g = 0.5 * (d_g as f64);
                    let m_g = (x_g as f64) - i_g;
                    let lad = ((i_g - m_g) * (i_g + m_g + 1.0)).sqrt();
                    let flat_b = flat_a + strides[g];
                    let b = state_pos[flat_b];
                    let v1_row = &blk1.evecs[b * d1..(b + 1) * d1];
                    for (dst, &src) in w_row.iter_mut().zip(v1_row.iter()) {
                        *dst += lad * src;
                    }
                }
            }
        }

        let mut t_mat = vec![0.0_f64; d0 * d1];
        for a in 0..d0 {
            let v0_row = &blk0.evecs[a * d0..(a + 1) * d0];
            let w_row = &w[a * d1..(a + 1) * d1];
            for p in 0..d0 {
                let vp = v0_row[p];
                let t_row = &mut t_mat[p * d1..(p + 1) * d1];
                for q in 0..d1 {
                    t_row[q] += vp * w_row[q];
                }
            }
        }

        let full_lower = full_k_offset + k;
        let full_upper = full_lower + 1;
        for p in 0..d0 {
            let e0 = blk0.evals[p];
            let t_row = &t_mat[p * d1..(p + 1) * d1];
            for (q, &amp) in t_row.iter().enumerate() {
                let intensity = mult * amp * amp * norm;
                if intensity > 0.0 {
                    let freq_hz = (blk1.evals[q] - e0) + center_hz;
                    out.push(QmTransition {
                        freq_hz,
                        shift_ppm: freq_hz / system.field_mhz,
                        intensity,
                        lower_block: full_lower,
                        upper_block: full_upper,
                    });
                }
            }
        }
    }

    Ok(())
}

/// Simulate exact second-order single-quantum NMR transitions for a [`CompositeSpinSystem`]
/// via exact Clebsch-Gordan / Catalan irrep decomposition and $M_z$ block diagonalization.
///
/// Transition intensities satisfy $\sum I = \sum_g n_g$. Transitions weaker than
/// `min_rel_intensity` are omitted after coalescing exact degeneracies (`1e-10 Hz`).
pub fn simulate_composite_irrep_transitions(
    system: &CompositeSpinSystem,
    min_rel_intensity: f64,
) -> Result<Vec<QmTransition>, MultipletError> {
    system.validate()?;
    if !min_rel_intensity.is_finite() || min_rel_intensity < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "min_rel_intensity must be finite and >= 0, got {min_rel_intensity}"
        )));
    }

    let total_spins = system.total_spins();
    let shift_ref_ppm = system
        .groups
        .iter()
        .map(|g| (g.n_spins as f64) * g.shift_ppm)
        .sum::<f64>()
        / (total_spins as f64);
    let nu_rel_hz: Vec<f64> = system
        .groups
        .iter()
        .map(|g| (g.shift_ppm - shift_ref_ppm) * system.field_mhz)
        .collect();
    let center_hz = shift_ref_ppm * system.field_mhz;
    let norm = 2.0_f64.powi(1 - (total_spins as i32));

    let group_irreps: Vec<Vec<(usize, usize)>> = system
        .groups
        .iter()
        .map(|g| composite_irrep_components(g.n_spins))
        .collect();

    let ng = system.groups.len();
    let mut doubled_spins = vec![0usize; ng];
    let mut raw_transitions = Vec::new();

    let ctx = IrrepSolveCtx {
        system,
        nu_rel_hz: &nu_rel_hz,
        center_hz,
        total_spins,
        norm,
    };

    fn recurse_irreps(
        g_idx: usize,
        mult_acc: f64,
        ctx: &IrrepSolveCtx<'_>,
        group_irreps: &[Vec<(usize, usize)>],
        doubled_spins: &mut [usize],
        out: &mut Vec<QmTransition>,
    ) -> Result<(), MultipletError> {
        if g_idx == group_irreps.len() {
            return solve_composite_irrep_sector(ctx, doubled_spins, mult_acc, out);
        }
        for &(d, mult) in &group_irreps[g_idx] {
            doubled_spins[g_idx] = d;
            recurse_irreps(
                g_idx + 1,
                mult_acc * (mult as f64),
                ctx,
                group_irreps,
                doubled_spins,
                out,
            )?;
        }
        Ok(())
    }

    recurse_irreps(
        0,
        1.0,
        &ctx,
        &group_irreps,
        &mut doubled_spins,
        &mut raw_transitions,
    )?;

    let coalesced = coalesce_transitions(&raw_transitions, 1e-10);
    let filtered: Vec<QmTransition> = coalesced
        .into_iter()
        .filter(|tr| {
            if min_rel_intensity > 0.0 {
                tr.intensity >= min_rel_intensity
            } else {
                tr.intensity > 1e-16
            }
        })
        .collect();
    Ok(filtered)
}

/// Evaluate a 1D pseudo-Voigt NMR spectrum from a [`CompositeSpinSystem`] over `ppm_grid`.
pub fn evaluate_composite_irrep_spectrum(
    system: &CompositeSpinSystem,
    ppm_grid: &[f64],
    lineshape: &QmLineshapeConfig,
    min_rel_intensity: f64,
) -> Result<Vec<f64>, MultipletError> {
    lineshape.validate()?;
    let transitions = simulate_composite_irrep_transitions(system, min_rel_intensity)?;
    Ok(evaluate_qm_spectrum(
        ppm_grid,
        &transitions,
        system.field_mhz,
        lineshape,
    ))
}

// ============================================================================
// Part B: Sparse Mz-Sector CSR Hamiltonian & Chebyshev Time-Domain Propagator
// ============================================================================

/// Generic Compressed Sparse Row (CSR) matrix with `u32` indices and `f64` values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseOperatorCsr {
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f64>,
}

/// Block-diagonal $M_z$-sector sparse CSR spin Hamiltonian and adjacent-$M_z$ raising operator
/// ($I_+^{\text{act}}$) over all $2^N$ Zeeman basis states ordered by $M_z$ sector $k = 0..=N$.
///
/// Built directly in CSR without ever allocating a dense $2^N \times 2^N$ or $\binom{N}{k}^2$ matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseSectorHamiltonian {
    pub n_spins: usize,
    pub n_states: usize,
    pub n_active_spins: usize,
    pub field_mhz: f64,
    pub shift_ref_ppm: f64,
    pub center_hz: f64,
    /// Boundaries of each $M_z$ sector (`len = n_spins + 2`); sector `k` occupies `sector_offsets[k]..sector_offsets[k + 1]`.
    pub sector_offsets: Vec<usize>,
    /// Mapping from CSR row index `row in 0..n_states` to computational basis bitmask `s in 0..(1 << n_spins)`.
    pub sector_states: Vec<u32>,
    /// CSR row pointers for $H$ (`len = n_states + 1`).
    pub row_ptr: Vec<u32>,
    /// Sorted CSR column indices for $H$ (`len = nnz`).
    pub col_idx: Vec<u32>,
    /// CSR non-zero entries of $H$ in Hz relative to `center_hz` (`len = nnz`).
    pub values: Vec<f64>,
    /// Diagonal entries $H_{r,r}$ in Hz relative to `center_hz` (`len = n_states`).
    pub diag_shift_hz: Vec<f64>,
    /// Adjacent-$M_z$ raising transition matrix $A = I_+^{\text{act}}$ mapping sector $k \to k+1$,
    /// stored by target row (`row` in sector $k+1$, `col` in sector $k$).
    pub ix_raising: SparseOperatorCsr,
    /// Gershgorin lower eigenvalue bound of $H$ in Hz.
    pub e_min_hz: f64,
    /// Gershgorin upper eigenvalue bound of $H$ in Hz.
    pub e_max_hz: f64,
    /// Spectral midpoint $0.5 (e_{\min} + e_{\max})$ in Hz.
    pub e_mid_hz: f64,
    /// Spectral half-width $\ge 1.0$ Hz ensuring $\tilde{H} = (H - e_{\text{mid}} I) / e_{\text{half}}$
    /// has spectrum strictly inside $(-1, 1)$.
    pub e_half_hz: f64,
}

/// Validate a [`QmSpinSystem`] up to `MAX_SPARSE_QM_SPINS` (`16`) spins.
fn validate_sparse_spin_system(system: &QmSpinSystem) -> Result<(), MultipletError> {
    let n = system.spins.len();
    if n == 0 || n > MAX_SPARSE_QM_SPINS {
        return Err(MultipletError::InvalidParameter(format!(
            "sparse QM spin system requires 1..={MAX_SPARSE_QM_SPINS} spins, got {n}"
        )));
    }
    if !system.field_mhz.is_finite() || system.field_mhz <= 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "field_mhz must be finite and > 0, got {}",
            system.field_mhz
        )));
    }
    if !system.spins.iter().any(|s| s.active) {
        return Err(MultipletError::InvalidParameter(
            "at least one QM spin must have active=true".to_string(),
        ));
    }
    for (idx, sp) in system.spins.iter().enumerate() {
        if !sp.shift_ppm.is_finite() {
            return Err(MultipletError::InvalidParameter(format!(
                "spin {idx} ({}) has non-finite shift_ppm={}",
                sp.label, sp.shift_ppm
            )));
        }
    }
    let mut seen = Vec::with_capacity(system.couplings.len());
    for c in &system.couplings {
        if c.spin_i >= n || c.spin_j >= n || c.spin_i >= c.spin_j {
            return Err(MultipletError::InvalidParameter(format!(
                "coupling pair ({}, {}) invalid for {n} spins (expected spin_i < spin_j < {n})",
                c.spin_i, c.spin_j
            )));
        }
        if !c.j_hz.is_finite() {
            return Err(MultipletError::InvalidParameter(format!(
                "coupling ({}, {}) has non-finite j_hz={}",
                c.spin_i, c.spin_j, c.j_hz
            )));
        }
        let key = (c.spin_i, c.spin_j);
        if seen.contains(&key) {
            return Err(MultipletError::InvalidParameter(format!(
                "duplicate coupling pair ({}, {})",
                c.spin_i, c.spin_j
            )));
        }
        seen.push(key);
    }
    Ok(())
}

/// Build an $M_z$-sector block-diagonal sparse CSR Hamiltonian [`SparseSectorHamiltonian`]
/// directly from a [`QmSpinSystem`] (`1..=16` spins) with ZERO dense matrix allocation.
pub fn build_sparse_sector_hamiltonian(
    system: &QmSpinSystem,
) -> Result<SparseSectorHamiltonian, MultipletError> {
    validate_sparse_spin_system(system)?;

    let n = system.spins.len();
    let n_states = 1usize << n;

    let active_indices: Vec<usize> = system
        .spins
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.active.then_some(i))
        .collect();
    let n_active_spins = active_indices.len();

    let shift_ref_ppm = active_indices
        .iter()
        .map(|&i| system.spins[i].shift_ppm)
        .sum::<f64>()
        / (n_active_spins as f64);
    let nu_rel_hz: Vec<f64> = system
        .spins
        .iter()
        .map(|s| {
            if s.active {
                (s.shift_ppm - shift_ref_ppm) * system.field_mhz
            } else {
                0.0
            }
        })
        .collect();
    let center_hz = shift_ref_ppm * system.field_mhz;

    let mut sector_counts = vec![0usize; n + 1];
    for s in 0..n_states {
        sector_counts[s.count_ones() as usize] += 1;
    }
    let mut sector_offsets = vec![0usize; n + 2];
    for k in 0..=n {
        sector_offsets[k + 1] = sector_offsets[k] + sector_counts[k];
    }

    let mut sector_states = vec![0u32; n_states];
    let mut state_to_row = vec![0u32; n_states];
    let mut fill_cursor = sector_offsets[..=n].to_vec();
    for (s, row_slot) in state_to_row.iter_mut().enumerate().take(n_states) {
        let k = s.count_ones() as usize;
        let row = fill_cursor[k];
        fill_cursor[k] += 1;
        sector_states[row] = s as u32;
        *row_slot = row as u32;
    }

    let active_couplings: Vec<(usize, usize, f64)> = system
        .couplings
        .iter()
        .filter(|c| system.spins[c.spin_i].active && system.spins[c.spin_j].active)
        .map(|c| (c.spin_i, c.spin_j, c.j_hz))
        .collect();

    let mut row_ptr = Vec::with_capacity(n_states + 1);
    row_ptr.push(0u32);
    let mut col_idx = Vec::with_capacity(n_states * (1 + active_couplings.len() / 2));
    let mut values = Vec::with_capacity(n_states * (1 + active_couplings.len() / 2));
    let mut diag_shift_hz = Vec::with_capacity(n_states);

    let mut a_row_ptr = Vec::with_capacity(n_states + 1);
    a_row_ptr.push(0u32);
    let mut a_col_idx = Vec::with_capacity(n_states * n_active_spins / 2);
    let mut a_values = Vec::with_capacity(n_states * n_active_spins / 2);

    let mut row_entries: Vec<(u32, f64)> = Vec::with_capacity(1 + active_couplings.len());
    let mut a_entries: Vec<u32> = Vec::with_capacity(n_active_spins);

    let mut e_min_hz = f64::INFINITY;
    let mut e_max_hz = f64::NEG_INFINITY;

    for (row, &sa_u32) in sector_states.iter().enumerate() {
        let sa = sa_u32 as usize;

        let mut diag = 0.0_f64;
        for (i, &nu_i) in nu_rel_hz.iter().enumerate() {
            let m_i = if ((sa >> i) & 1) != 0 { 0.5 } else { -0.5 };
            diag += nu_i * m_i;
        }
        for c in &system.couplings {
            let bi = (sa >> c.spin_i) & 1;
            let bj = (sa >> c.spin_j) & 1;
            if bi == bj {
                diag += 0.25 * c.j_hz;
            } else {
                diag -= 0.25 * c.j_hz;
            }
        }
        diag_shift_hz.push(diag);

        row_entries.clear();
        row_entries.push((row as u32, diag));
        let mut off_abs_sum = 0.0_f64;

        for &(si, sj, j_hz) in &active_couplings {
            let bi = (sa >> si) & 1;
            let bj = (sa >> sj) & 1;
            if bi != bj && j_hz != 0.0 {
                let sb = sa ^ (1usize << si) ^ (1usize << sj);
                let col = state_to_row[sb];
                let val = 0.5 * j_hz;
                row_entries.push((col, val));
                off_abs_sum += val.abs();
            }
        }

        row_entries.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &row_entries {
            col_idx.push(c);
            values.push(v);
        }
        let next_ptr = u32::try_from(col_idx.len()).map_err(|_| {
            MultipletError::InvalidParameter("CSR nnz exceeds u32 index limit".to_string())
        })?;
        row_ptr.push(next_ptr);

        e_min_hz = e_min_hz.min(diag - off_abs_sum);
        e_max_hz = e_max_hz.max(diag + off_abs_sum);

        // Build row of raising operator A = I_+^{act} indexed by target state `sa` in sector `k+1`:
        // `(A v)[row(sa)] = sum_{i active, bit_i(sa) == 1} v[row(sa ^ (1 << i))]`.
        a_entries.clear();
        for &i in &active_indices {
            if ((sa >> i) & 1) != 0 {
                let s_prev = sa ^ (1usize << i);
                a_entries.push(state_to_row[s_prev]);
            }
        }
        a_entries.sort_unstable();
        for &c in &a_entries {
            a_col_idx.push(c);
            a_values.push(1.0);
        }
        let a_next_ptr = u32::try_from(a_col_idx.len()).map_err(|_| {
            MultipletError::InvalidParameter("Raising CSR nnz exceeds u32 index limit".to_string())
        })?;
        a_row_ptr.push(a_next_ptr);
    }

    let e_mid_hz = 0.5 * (e_min_hz + e_max_hz);
    let e_half_hz = (0.5 * (e_max_hz - e_min_hz) * (1.0 + 1e-6)).max(1.0);

    Ok(SparseSectorHamiltonian {
        n_spins: n,
        n_states,
        n_active_spins,
        field_mhz: system.field_mhz,
        shift_ref_ppm,
        center_hz,
        sector_offsets,
        sector_states,
        row_ptr,
        col_idx,
        values,
        diag_shift_hz,
        ix_raising: SparseOperatorCsr {
            n_rows: n_states,
            n_cols: n_states,
            row_ptr: a_row_ptr,
            col_idx: a_col_idx,
            values: a_values,
        },
        e_min_hz,
        e_max_hz,
        e_mid_hz,
        e_half_hz,
    })
}

/// Sparse CSR matrix-vector product `y = H * v` over all $M_z$ sectors (`ZERO` dense allocation).
pub fn sparse_sector_matvec(
    ham: &SparseSectorHamiltonian,
    v: &[f64],
) -> Result<Vec<f64>, MultipletError> {
    if v.len() != ham.n_states {
        return Err(MultipletError::InvalidParameter(format!(
            "sparse_sector_matvec vector length {} != n_states {}",
            v.len(),
            ham.n_states
        )));
    }
    let mut out = vec![0.0_f64; ham.n_states];
    for (r, dst) in out.iter_mut().enumerate() {
        let start = ham.row_ptr[r] as usize;
        let end = ham.row_ptr[r + 1] as usize;
        let mut acc = 0.0_f64;
        for (&col, &val) in ham.col_idx[start..end]
            .iter()
            .zip(ham.values[start..end].iter())
        {
            acc += val * v[col as usize];
        }
        *dst = acc;
    }
    Ok(out)
}

/// Return CSR values for the rescaled Hamiltonian $\tilde{H} = (H - e_{\text{mid}} I) / e_{\text{half}}$
/// whose spectrum lies strictly inside $(-1, 1)$ while preserving the exact CSR sparsity pattern.
pub fn sparse_sector_rescaled_csr_values(ham: &SparseSectorHamiltonian) -> Vec<f64> {
    let inv_half = 1.0 / ham.e_half_hz;
    let mut scaled = Vec::with_capacity(ham.values.len());
    for r in 0..ham.n_states {
        let start = ham.row_ptr[r] as usize;
        let end = ham.row_ptr[r + 1] as usize;
        let r_u32 = r as u32;
        for (&col, &val) in ham.col_idx[start..end]
            .iter()
            .zip(ham.values[start..end].iter())
        {
            let shifted = if col == r_u32 {
                val - ham.e_mid_hz
            } else {
                val
            };
            scaled.push(shifted * inv_half);
        }
    }
    scaled
}

/// Evaluate Bessel functions of the first kind $J_0(\alpha), J_1(\alpha), \dots, J_{\text{max\_order}}(\alpha)$
/// via Miller's unconditionally stable backward recurrence normalized by Neumann's identity
/// $J_0(\alpha) + 2 \sum_{m=1}^{\infty} J_{2m}(\alpha) = 1$.
pub fn bessel_j_series(max_order: usize, alpha: f64) -> Vec<f64> {
    let a = alpha.abs();
    if a == 0.0 {
        let mut out = vec![0.0_f64; max_order + 1];
        out[0] = 1.0;
        return out;
    }
    let extra = 48usize + ((a.sqrt() * 6.0).ceil() as usize);
    let m_start = max_order.max(a.ceil() as usize) + extra;

    let mut f = vec![0.0_f64; m_start + 2];
    f[m_start] = 1e-30;
    let inv_a = 1.0 / a;

    for k in (1..=m_start).rev() {
        let next = (2.0 * (k as f64) * inv_a) * f[k] - f[k + 1];
        f[k - 1] = next;
        if next.abs() > 1e150 {
            for slot in &mut f[(k - 1)..=m_start] {
                *slot *= 1e-150;
            }
        }
    }

    let mut norm_sum = f[0];
    let mut k = 2usize;
    while k <= m_start {
        norm_sum += 2.0 * f[k];
        k += 2;
    }
    let inv_norm = if norm_sum.abs() > 1e-300 {
        1.0 / norm_sum
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(max_order + 1);
    let sign_flip = alpha < 0.0;
    for (ord, &val) in f[..=max_order].iter().enumerate() {
        let mut j_val = val * inv_norm;
        if sign_flip && (ord & 1) == 1 {
            j_val = -j_val;
        }
        out.push(j_val);
    }
    out
}

/// Compute Bessel-weighted Chebyshev expansion coefficients $c_k(\alpha)$ for
/// $e^{-i \alpha x} \approx \sum_{k=0}^{K} c_k(\alpha) T_k(x)$ with $|x| \le 1$,
/// truncating once $|J_k(\alpha)| < \text{tol}$ beyond the oscillatory turning point $k > |\alpha|$.
pub fn chebyshev_expansion_coeffs(alpha: f64, tol: f64) -> Vec<Complex64> {
    let a = alpha.abs();
    let tol_clamped = tol.clamp(1e-15, 1e-4);
    if a < 1e-15 {
        return vec![[1.0, 0.0]];
    }
    let turn = a.ceil() as usize;
    let est_max = turn + 20 + ((a.sqrt() * 5.0).ceil() as usize) + 32;
    let j_vals = bessel_j_series(est_max, alpha);

    let mut k_cut = turn.max(1);
    while k_cut < est_max && (j_vals[k_cut].abs() * 2.0) >= tol_clamped {
        k_cut += 1;
    }

    let mut coeffs = Vec::with_capacity(k_cut + 1);
    coeffs.push([j_vals[0], 0.0]);
    for (k, &jk) in j_vals.iter().enumerate().take(k_cut + 1).skip(1) {
        let amp = 2.0 * jk;
        // (-i)^k: k%4 == 0 -> +1, 1 -> -i, 2 -> -1, 3 -> +i
        let c = match k & 3 {
            0 => [amp, 0.0],
            1 => [0.0, -amp],
            2 => [-amp, 0.0],
            _ => [0.0, amp],
        };
        coeffs.push(c);
    }
    coeffs
}

/// Configuration for sparse $M_z$-sector Chebyshev time-domain NMR simulation.
///
/// Supports two trace-evaluation modes:
/// 1. **Exact deterministic sector-basis trace** (`exact_trace = true`): propagates every active
///    computational basis state `(e_r, A e_r)` in its conserved $M_z$ sector with zero stochastic
///    variance. Selected automatically whenever `n_probes` is `None` and the largest $M_z$ block
///    dimension `max_k C(N, k) <= max_exact_sector_dim` (default `256`, covering $N \le 10$), or
///    when `n_probes == Some(0)`.
/// 2. **Deterministic random-phase quantum typicality** (`exact_trace = false`): averages over
///    `p` seeded unit-modulus random-phase probe pairs `(phi_p, A phi_p)` (`O(1 / sqrt(p * 2^N))`
///    convergence to the exact ensemble FID) for large `11..=16` spin networks. Selected when
///    `max_sector_dim > max_exact_sector_dim` (`DEFAULT_STOCHASTIC_PROBES = 32`) or `n_probes == Some(p)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChebyshevSimConfig {
    /// Spectral width in Hz (`None` = auto-selected from active spin shifts, couplings, and lineshape).
    pub sw_hz: Option<f64>,
    /// Spectrometer carrier frequency in ppm (`None` = active-spin mean shift `shift_ref_ppm`).
    pub carrier_ppm: Option<f64>,
    /// Number of time-domain FID samples (`None` = auto-sized from `3.0 * sw_hz / fwhm_hz`).
    pub n_fid_points: Option<usize>,
    /// Zero-fill multiplier before radix-2 FFT (`>= 1`, default `4`).
    pub zero_fill_factor: usize,
    /// Lineshape parameters (`fwhm_hz`, `gaussian_fraction`, `scale`, baseline).
    pub lineshape: QmLineshapeConfig,
    /// Chebyshev truncation tolerance for Bessel expansion (default `1e-12`).
    pub cheb_tol: f64,
    /// Maximum $M_z$-sector dimension (`max_k dim(H_k)`) for automatic exact basis trace when
    /// `n_probes` is `None` (default `256`, covering all $N \le 10$ spin systems).
    pub max_exact_sector_dim: usize,
    /// Optional override for trace evaluation:
    /// - `None`: exact basis trace if `max_sector_dim <= max_exact_sector_dim`, else `DEFAULT_STOCHASTIC_PROBES`.
    /// - `Some(0)`: force exact basis trace regardless of sector dimension.
    /// - `Some(p)` (`p >= 1`): use `p` deterministic random-phase probe pairs.
    pub n_probes: Option<usize>,
    /// Deterministic PRNG seed for stochastic probe generation.
    pub seed: u64,
}

impl Default for ChebyshevSimConfig {
    fn default() -> Self {
        Self {
            sw_hz: None,
            carrier_ppm: None,
            n_fid_points: None,
            zero_fill_factor: 4,
            lineshape: QmLineshapeConfig::default(),
            cheb_tol: 1e-12,
            max_exact_sector_dim: DEFAULT_EXACT_TRACE_MAX_SECTOR_DIM,
            n_probes: None,
            seed: 0x51A9_2026_u64,
        }
    }
}

/// Complex time-domain FID and diagnostic invariants produced by sparse Chebyshev propagation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChebyshevFidResult {
    pub fid: Vec<Complex64>,
    pub dt_s: f64,
    pub sw_hz: f64,
    pub carrier_ppm: f64,
    pub field_mhz: f64,
    pub shift_ref_ppm: f64,
    pub n_active_spins: usize,
    pub n_probes_used: usize,
    pub exact_trace: bool,
    pub cheb_order_per_step: usize,
    /// Maximum relative norm drift $\max_{t, r} \left|\|\psi_r(t)\|^2 - \|\psi_r(0)\|^2\right| / \|\psi_r(0)\|^2$.
    pub max_norm_drift: f64,
}

/// Resolve `(sw_hz, carrier_ppm, n_fid_points)` deterministically from `ham`, `cfg`, and optional `ppm_grid`.
pub fn resolve_chebyshev_fid_grid(
    ham: &SparseSectorHamiltonian,
    cfg: &ChebyshevSimConfig,
    ppm_grid_opt: Option<&[f64]>,
) -> Result<(f64, f64, usize), MultipletError> {
    cfg.lineshape.validate()?;
    if !cfg.cheb_tol.is_finite() || cfg.cheb_tol <= 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "cheb_tol must be finite and > 0, got {}",
            cfg.cheb_tol
        )));
    }
    let carrier_ppm = match cfg.carrier_ppm {
        Some(c) => {
            if !c.is_finite() {
                return Err(MultipletError::InvalidParameter(format!(
                    "carrier_ppm must be finite, got {c}"
                )));
            }
            c
        }
        None => ham.shift_ref_ppm,
    };

    let carrier_hz = carrier_ppm * ham.field_mhz;
    let sw_hz = match cfg.sw_hz {
        Some(sw) => {
            if !sw.is_finite() || sw <= 0.0 {
                return Err(MultipletError::InvalidParameter(format!(
                    "sw_hz must be finite and > 0, got {sw}"
                )));
            }
            sw
        }
        None => {
            // Cover both Hamiltonian eigenvalue span and any requested ppm grid with generous margin.
            let ham_half = (ham.e_max_hz - ham.center_hz)
                .abs()
                .max((ham.e_min_hz - ham.center_hz).abs())
                + (ham.center_hz - carrier_hz).abs();
            let mut max_half = ham_half + 40.0 * cfg.lineshape.fwhm_hz + 80.0;
            if let Some(grid) = ppm_grid_opt {
                for &ppm in grid {
                    let df = (ppm * ham.field_mhz - carrier_hz).abs();
                    max_half = max_half.max(df + 30.0 * cfg.lineshape.fwhm_hz + 40.0);
                }
            }
            (2.4 * max_half).max(100.0)
        }
    };

    let n_fid_points = match cfg.n_fid_points {
        Some(n) => {
            if n < 8 {
                return Err(MultipletError::InvalidParameter(format!(
                    "n_fid_points must be >= 8, got {n}"
                )));
            }
            n
        }
        None => {
            // Ensure exp(-pi * fwhm * T_acq) <= 8e-5 (~3.0 / fwhm) for clean Lorentzian wings.
            let target = ((3.0 / cfg.lineshape.fwhm_hz) * sw_hz).ceil() as usize;
            target.max(256).next_power_of_two().min(16_384)
        }
    };

    Ok((sw_hz, carrier_ppm, n_fid_points))
}

/// SplitMix64 deterministic PRNG step returning a uniform `f64` in `[0, 1)`.
#[inline]
fn splitmix64_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic probe batch `(phi_mat, chi_mat)` packed row-major as `[n_states * n_pairs]`.
#[derive(Debug, Clone)]
pub struct SparseProbeBatch {
    pub phi_mat: Vec<Complex64>,
    pub chi_mat: Vec<Complex64>,
    pub n_pairs: usize,
    pub exact_trace: bool,
    pub trace_scale: f64,
}

/// Generate deterministic initial `(phi_rows, chi_rows)` probe matrices packed row-major as
/// `[n_states * n_pairs]` complex values (each pair $p$ has `chi_p = A * phi_p`).
///
/// Both CPU (`nmr-core`) and WebGPU (`nmr-gpu`) share this exact initialization so multi-step
/// GPU/CPU parity can be verified to `< 1e-4` even in stochastic typicality mode.
pub fn generate_sparse_chebyshev_probes(
    ham: &SparseSectorHamiltonian,
    cfg: &ChebyshevSimConfig,
) -> Result<SparseProbeBatch, MultipletError> {
    let n_states = ham.n_states;
    let norm_denom = 2.0_f64.powi((ham.n_spins as i32) - 1);
    let max_sector_dim = ham
        .sector_offsets
        .windows(2)
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(0);

    // Determine whether to run exact sector-basis trace or deterministic random-phase probes.
    let (exact_trace, n_pairs) = match cfg.n_probes {
        None if max_sector_dim <= cfg.max_exact_sector_dim => {
            let active_count = n_states.saturating_sub(1);
            (true, active_count.max(1))
        }
        None => (false, DEFAULT_STOCHASTIC_PROBES),
        Some(0) => {
            let active_count = n_states.saturating_sub(1);
            (true, active_count.max(1))
        }
        Some(p) => (false, p),
    };

    let len = n_states.checked_mul(n_pairs).ok_or_else(|| {
        MultipletError::InvalidParameter("probe buffer size overflow".to_string())
    })?;
    let mut phi_mat = vec![[0.0_f64, 0.0_f64]; len];
    let mut chi_mat = vec![[0.0_f64, 0.0_f64]; len];

    if exact_trace {
        let mut p = 0usize;
        for row in 0..n_states {
            if p >= n_pairs {
                break;
            }
            // Only states below the top sector can be raised by A.
            if row >= ham.sector_offsets[ham.n_spins] {
                continue;
            }
            phi_mat[row * n_pairs + p] = [1.0, 0.0];
            p += 1;
        }
    } else {
        let mut rng = cfg.seed ^ 0xA5A5_5A5A_1234_5678_u64;
        for row in 0..n_states {
            for p in 0..n_pairs {
                let theta = 2.0 * PI * splitmix64_f64(&mut rng);
                let (s, c) = theta.sin_cos();
                phi_mat[row * n_pairs + p] = [c, s];
            }
        }
    }

    // Compute `chi = A * phi` row by row via `ham.ix_raising`.
    for row in 0..n_states {
        let start = ham.ix_raising.row_ptr[row] as usize;
        let end = ham.ix_raising.row_ptr[row + 1] as usize;
        let dst = &mut chi_mat[row * n_pairs..(row + 1) * n_pairs];
        for (&col, &val) in ham.ix_raising.col_idx[start..end]
            .iter()
            .zip(ham.ix_raising.values[start..end].iter())
        {
            let src = &phi_mat[(col as usize) * n_pairs..((col as usize) + 1) * n_pairs];
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                d[0] += val * s[0];
                d[1] += val * s[1];
            }
        }
    }

    let trace_scale = if exact_trace {
        1.0 / norm_denom
    } else {
        1.0 / ((n_pairs as f64) * norm_denom)
    };

    Ok(SparseProbeBatch {
        phi_mat,
        chi_mat,
        n_pairs,
        exact_trace,
        trace_scale,
    })
}

#[inline]
fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn vec_norm_sq(v: &[Complex64]) -> f64 {
    v.iter().map(|c| c[0] * c[0] + c[1] * c[1]).sum()
}

struct ChebStepEnv<'a> {
    row_ptr: &'a [u32],
    col_idx: &'a [u32],
    h_tilde: &'a [f64],
    coeffs: &'a [Complex64],
    mid_phase: Complex64,
}

struct ChebScratch {
    t0: Vec<Complex64>,
    t1: Vec<Complex64>,
    t2: Vec<Complex64>,
    acc: Vec<Complex64>,
}

impl ChebScratch {
    fn new(n_states: usize) -> Self {
        Self {
            t0: vec![[0.0_f64, 0.0_f64]; n_states],
            t1: vec![[0.0_f64, 0.0_f64]; n_states],
            t2: vec![[0.0_f64, 0.0_f64]; n_states],
            acc: vec![[0.0_f64, 0.0_f64]; n_states],
        }
    }
}

/// Apply one Chebyshev propagation step `state[range] <- e^{-i 2*pi*H*dt} state[range]`.
fn advance_chebyshev_range(
    range: std::ops::Range<usize>,
    env: &ChebStepEnv<'_>,
    state: &mut [Complex64],
    scratch: &mut ChebScratch,
) {
    let k_max = env.coeffs.len().saturating_sub(1);
    let t0 = &mut scratch.t0;
    let t1 = &mut scratch.t1;
    let t2 = &mut scratch.t2;
    let acc = &mut scratch.acc;

    t0[range.clone()].copy_from_slice(&state[range.clone()]);
    let c0 = env.coeffs[0];
    for r in range.clone() {
        acc[r] = cmul(c0, t0[r]);
    }

    if k_max >= 1 {
        let c1 = env.coeffs[1];
        for r in range.clone() {
            let start = env.row_ptr[r] as usize;
            let end = env.row_ptr[r + 1] as usize;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (&col, &val) in env.col_idx[start..end]
                .iter()
                .zip(env.h_tilde[start..end].iter())
            {
                let s = t0[col as usize];
                re += val * s[0];
                im += val * s[1];
            }
            t1[r] = [re, im];
            let term = cmul(c1, [re, im]);
            acc[r][0] += term[0];
            acc[r][1] += term[1];
        }
    }

    for (k, &ck) in env.coeffs.iter().enumerate().skip(2) {
        let (prev, curr, next) = match (k - 2) % 3 {
            0 => (&*t0, &*t1, &mut *t2),
            1 => (&*t1, &*t2, &mut *t0),
            _ => (&*t2, &*t0, &mut *t1),
        };
        for r in range.clone() {
            let start = env.row_ptr[r] as usize;
            let end = env.row_ptr[r + 1] as usize;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (&col, &val) in env.col_idx[start..end]
                .iter()
                .zip(env.h_tilde[start..end].iter())
            {
                let s = curr[col as usize];
                re += val * s[0];
                im += val * s[1];
            }
            let nx = [2.0 * re - prev[r][0], 2.0 * im - prev[r][1]];
            next[r] = nx;
            let term = cmul(ck, nx);
            acc[r][0] += term[0];
            acc[r][1] += term[1];
        }
    }

    for r in range {
        state[r] = cmul(env.mid_phase, acc[r]);
    }
}

/// Propagate a single complex Hilbert state vector `psi0` over `n_steps` steps of duration `dt_s`
/// under $e^{-i 2\pi H \Delta t}$ via sparse CSR Chebyshev propagation, returning
/// `(final_state, max_rel_norm_drift)`.
pub fn chebyshev_propagate_state(
    ham: &SparseSectorHamiltonian,
    psi0: &[Complex64],
    dt_s: f64,
    n_steps: usize,
    cheb_tol: f64,
) -> Result<(Vec<Complex64>, f64), MultipletError> {
    if psi0.len() != ham.n_states {
        return Err(MultipletError::InvalidParameter(format!(
            "state length {} != n_states {}",
            psi0.len(),
            ham.n_states
        )));
    }
    if !dt_s.is_finite() || !cheb_tol.is_finite() || cheb_tol <= 0.0 {
        return Err(MultipletError::InvalidParameter(
            "dt_s and cheb_tol must be finite and positive".to_string(),
        ));
    }
    let norm0 = vec_norm_sq(psi0);
    if norm0 <= 0.0 {
        return Ok((psi0.to_vec(), 0.0));
    }

    let h_tilde = sparse_sector_rescaled_csr_values(ham);
    let alpha = 2.0 * PI * ham.e_half_hz * dt_s;
    let coeffs = chebyshev_expansion_coeffs(alpha, cheb_tol);
    let mid_ang = -2.0 * PI * ham.e_mid_hz * dt_s;
    let env = ChebStepEnv {
        row_ptr: &ham.row_ptr,
        col_idx: &ham.col_idx,
        h_tilde: &h_tilde,
        coeffs: &coeffs,
        mid_phase: [mid_ang.cos(), mid_ang.sin()],
    };

    let mut state = psi0.to_vec();
    let mut scratch = ChebScratch::new(ham.n_states);

    let mut max_drift = 0.0_f64;
    for _ in 0..n_steps {
        advance_chebyshev_range(0..ham.n_states, &env, &mut state, &mut scratch);
        let nrm = vec_norm_sq(&state);
        max_drift = max_drift.max((nrm - norm0).abs() / norm0);
    }

    Ok((state, max_drift))
}

/// Simulate one probe pair `(phi, chi)` on CPU and return `(fid_contrib, max_norm_drift)`.
fn simulate_single_probe_pair(
    ham: &SparseSectorHamiltonian,
    env: &ChebStepEnv<'_>,
    n_fid_points: usize,
    mut phi: Vec<Complex64>,
    mut chi: Vec<Complex64>,
    exact_sector_hint: Option<usize>,
) -> (Vec<Complex64>, f64) {
    let (phi_range, chi_range) = match exact_sector_hint {
        Some(k_sec) => (
            ham.sector_offsets[k_sec]..ham.sector_offsets[k_sec + 1],
            ham.sector_offsets[k_sec + 1]..ham.sector_offsets[k_sec + 2],
        ),
        None => (0..ham.n_states, 0..ham.n_states),
    };
    let norm0_phi = vec_norm_sq(&phi[phi_range.clone()]);
    let norm0_chi = vec_norm_sq(&chi[chi_range.clone()]);

    let mut fid = Vec::with_capacity(n_fid_points);
    let mut max_drift = 0.0_f64;
    let mut scratch = ChebScratch::new(ham.n_states);

    for step in 0..n_fid_points {
        let mut dot_re = 0.0_f64;
        let mut dot_im = 0.0_f64;
        for (r_offset, &c_val) in chi[chi_range.clone()].iter().enumerate() {
            let r = chi_range.start + r_offset;
            let start = ham.ix_raising.row_ptr[r] as usize;
            let end = ham.ix_raising.row_ptr[r + 1] as usize;
            let mut eta_re = 0.0_f64;
            let mut eta_im = 0.0_f64;
            for (&col, &val) in ham.ix_raising.col_idx[start..end]
                .iter()
                .zip(ham.ix_raising.values[start..end].iter())
            {
                let p_val = phi[col as usize];
                eta_re += val * p_val[0];
                eta_im += val * p_val[1];
            }
            dot_re += eta_re * c_val[0] + eta_im * c_val[1];
            dot_im += eta_re * c_val[1] - eta_im * c_val[0];
        }
        fid.push([dot_re, dot_im]);

        if step + 1 < n_fid_points {
            advance_chebyshev_range(phi_range.clone(), env, &mut phi, &mut scratch);
            advance_chebyshev_range(chi_range.clone(), env, &mut chi, &mut scratch);
            if norm0_phi > 0.0 {
                let n_p = vec_norm_sq(&phi[phi_range.clone()]);
                max_drift = max_drift.max((n_p - norm0_phi).abs() / norm0_phi);
            }
            if norm0_chi > 0.0 {
                let n_c = vec_norm_sq(&chi[chi_range.clone()]);
                max_drift = max_drift.max((n_c - norm0_chi).abs() / norm0_chi);
            }
        }
    }

    (fid, max_drift)
}

/// Simulate the complex 1D NMR time-domain FID $G(t_n)$ on CPU via sparse $M_z$-sector CSR
/// Chebyshev propagation (`O(NNZ)` per step, zero dense matrix allocation).
pub fn simulate_sparse_chebyshev_fid(
    ham: &SparseSectorHamiltonian,
    cfg: &ChebyshevSimConfig,
) -> Result<ChebyshevFidResult, MultipletError> {
    simulate_sparse_chebyshev_fid_with_grid(ham, cfg, None)
}

fn simulate_sparse_chebyshev_fid_with_grid(
    ham: &SparseSectorHamiltonian,
    cfg: &ChebyshevSimConfig,
    ppm_grid_opt: Option<&[f64]>,
) -> Result<ChebyshevFidResult, MultipletError> {
    let (sw_hz, carrier_ppm, n_fid_points) = resolve_chebyshev_fid_grid(ham, cfg, ppm_grid_opt)?;
    let dt_s = 1.0 / sw_hz;
    let h_tilde = sparse_sector_rescaled_csr_values(ham);
    let alpha = 2.0 * PI * ham.e_half_hz * dt_s;
    let coeffs = chebyshev_expansion_coeffs(alpha, cfg.cheb_tol);
    let mid_ang = -2.0 * PI * ham.e_mid_hz * dt_s;
    let env = ChebStepEnv {
        row_ptr: &ham.row_ptr,
        col_idx: &ham.col_idx,
        h_tilde: &h_tilde,
        coeffs: &coeffs,
        mid_phase: [mid_ang.cos(), mid_ang.sin()],
    };

    let probes = generate_sparse_chebyshev_probes(ham, cfg)?;
    let n_pairs = probes.n_pairs;
    let exact_trace = probes.exact_trace;
    let trace_scale = probes.trace_scale;

    let mut pair_tasks: Vec<(Vec<Complex64>, Vec<Complex64>, Option<usize>)> =
        Vec::with_capacity(n_pairs);
    for p in 0..n_pairs {
        let mut phi_p = Vec::with_capacity(ham.n_states);
        let mut chi_p = Vec::with_capacity(ham.n_states);
        let mut active_row = None;
        for row in 0..ham.n_states {
            let ph = probes.phi_mat[row * n_pairs + p];
            let ch = probes.chi_mat[row * n_pairs + p];
            if exact_trace && (ph[0] != 0.0 || ph[1] != 0.0) {
                active_row = Some(row);
            }
            phi_p.push(ph);
            chi_p.push(ch);
        }
        let sec_hint = active_row.and_then(|r| {
            (0..ham.n_spins).find(|&k| r >= ham.sector_offsets[k] && r < ham.sector_offsets[k + 1])
        });
        pair_tasks.push((phi_p, chi_p, sec_hint));
    }

    #[cfg(not(target_arch = "wasm32"))]
    let pair_outputs: Vec<(Vec<Complex64>, f64)> = if n_pairs > 1 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(n_pairs)
            .max(1);
        let chunk_size = n_pairs.div_ceil(n_threads);
        let env_ref = &env;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in pair_tasks.chunks_mut(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (phi_p, chi_p, sec_hint) in chunk.iter_mut() {
                        let phi_owned = std::mem::take(phi_p);
                        let chi_owned = std::mem::take(chi_p);
                        out.push(simulate_single_probe_pair(
                            ham,
                            env_ref,
                            n_fid_points,
                            phi_owned,
                            chi_owned,
                            *sec_hint,
                        ));
                    }
                    out
                }));
            }
            let mut combined = Vec::with_capacity(n_pairs);
            for h in handles {
                combined.extend(h.join().expect("chebyshev probe worker panicked"));
            }
            combined
        })
    } else {
        pair_tasks
            .into_iter()
            .map(|(phi_p, chi_p, sec_hint)| {
                simulate_single_probe_pair(ham, &env, n_fid_points, phi_p, chi_p, sec_hint)
            })
            .collect()
    };

    #[cfg(target_arch = "wasm32")]
    let pair_outputs: Vec<(Vec<Complex64>, f64)> = pair_tasks
        .into_iter()
        .map(|(phi_p, chi_p, sec_hint)| {
            simulate_single_probe_pair(ham, &env, n_fid_points, phi_p, chi_p, sec_hint)
        })
        .collect();

    let mut fid = vec![[0.0_f64, 0.0_f64]; n_fid_points];
    let mut max_norm_drift = 0.0_f64;
    for (p_fid, drift) in pair_outputs {
        max_norm_drift = max_norm_drift.max(drift);
        for (dst, src) in fid.iter_mut().zip(p_fid.iter()) {
            dst[0] += src[0] * trace_scale;
            dst[1] += src[1] * trace_scale;
        }
    }

    Ok(ChebyshevFidResult {
        fid,
        dt_s,
        sw_hz,
        carrier_ppm,
        field_mhz: ham.field_mhz,
        shift_ref_ppm: ham.shift_ref_ppm,
        n_active_spins: ham.n_active_spins,
        n_probes_used: n_pairs,
        exact_trace,
        cheb_order_per_step: coeffs.len().saturating_sub(1),
        max_norm_drift,
    })
}

/// Apply pseudo-Voigt exponential/Gaussian apodization + Otting first-point `0.5` scaling,
/// execute a zero-filled radix-2 Cooley-Tukey FFT (`O(M log M)`), and interpolate cleanly
/// onto `ppm_grid` with `lineshape` scaling and linear baseline.
pub fn evaluate_chebyshev_fid_spectrum(
    fid: &ChebyshevFidResult,
    ppm_grid: &[f64],
    lineshape: &QmLineshapeConfig,
    zero_fill_factor: usize,
) -> Result<Vec<f64>, MultipletError> {
    lineshape.validate()?;
    if ppm_grid.is_empty() {
        return Ok(Vec::new());
    }
    if fid.fid.is_empty() || !fid.dt_s.is_finite() || fid.dt_s <= 0.0 || !fid.sw_hz.is_finite() {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "invalid ChebyshevFidResult for spectral transformation".to_string(),
        ));
    }

    let zf = zero_fill_factor.max(1);
    let min_res_pts = ((8.0 * fid.sw_hz) / lineshape.fwhm_hz.max(0.05)).ceil() as usize;
    let m_fft = fid
        .fid
        .len()
        .saturating_mul(zf)
        .max(min_res_pts)
        .max(64)
        .next_power_of_two()
        .min(65_536);

    let mut work = vec![[0.0_f64, 0.0_f64]; m_fft];
    let eta = lineshape.gaussian_fraction.clamp(0.0, 1.0);
    let w_lor = 1.0 - eta;
    let lor_rate = PI * lineshape.fwhm_hz;
    let gau_rate = (PI * lineshape.fwhm_hz).powi(2) / (4.0 * LN_2);
    let gau_amp = PI.sqrt() * lineshape.fwhm_hz / LN_2.sqrt();
    let carrier_diff_hz = (fid.shift_ref_ppm - fid.carrier_ppm) * fid.field_mhz;

    for (n, &sample) in fid.fid.iter().enumerate() {
        let t = (n as f64) * fid.dt_s;
        let mut wt = 0.0_f64;
        if w_lor > 0.0 {
            wt += w_lor * lor_rate * (-lor_rate * t).exp();
        }
        if eta > 0.0 {
            wt += eta * gau_amp * (-gau_rate * t * t).exp();
        }
        wt *= fid.dt_s;
        if n == 0 {
            wt *= 0.5;
        }
        let (re, im) = if carrier_diff_hz.abs() > 1e-12 {
            let ang = -2.0 * PI * carrier_diff_hz * t;
            let (sa, ca) = ang.sin_cos();
            (
                sample[0] * ca - sample[1] * sa,
                sample[0] * sa + sample[1] * ca,
            )
        } else {
            (sample[0], sample[1])
        };
        // Conjugate FID before forward DFT so G(t) = exp(-i 2*pi*f_rel*t) peaks at +f_rel.
        work[n] = [re * wt, -im * wt];
    }

    fft_arbitrary_in_place(&mut work, false);
    fftshift_in_place(&mut work);

    let spec_fft: Vec<f64> = work.iter().map(|c| c[0]).collect();

    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ppm_mid = 0.5 * (ppm_min + ppm_max);

    let carrier_hz = fid.carrier_ppm * fid.field_mhz;
    let m_f = m_fft as f64;
    let m_i = m_fft as isize;
    let mut out = Vec::with_capacity(ppm_grid.len());

    for &ppm in ppm_grid {
        let f_hz = ppm * fid.field_mhz;
        let u = ((f_hz - carrier_hz) / fid.sw_hz + 0.5) * m_f;
        let i1 = u.floor() as isize;
        let t = u - (i1 as f64);
        let p0 = spec_fft[(i1 - 1).rem_euclid(m_i) as usize];
        let p1 = spec_fft[i1.rem_euclid(m_i) as usize];
        let p2 = spec_fft[(i1 + 1).rem_euclid(m_i) as usize];
        let p3 = spec_fft[(i1 + 2).rem_euclid(m_i) as usize];
        let t2 = t * t;
        let t3 = t2 * t;
        let unit_val = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);

        out.push(
            lineshape.scale * unit_val
                + lineshape.baseline_offset
                + lineshape.baseline_slope * (ppm - ppm_mid),
        );
    }

    Ok(out)
}

/// Simulate a 1D NMR spectrum directly from a [`QmSpinSystem`] (`1..=16` spins) via sparse
/// $M_z$-sector CSR Chebyshev time-domain propagation and radix-2 FFT, returning
/// `(spectrum, fid_result)`.
pub fn simulate_sparse_chebyshev_fid_and_spectrum(
    system: &QmSpinSystem,
    ppm_grid: &[f64],
    cfg: &ChebyshevSimConfig,
) -> Result<(Vec<f64>, ChebyshevFidResult), MultipletError> {
    let ham = build_sparse_sector_hamiltonian(system)?;
    let fid = simulate_sparse_chebyshev_fid_with_grid(&ham, cfg, Some(ppm_grid))?;
    let spec =
        evaluate_chebyshev_fid_spectrum(&fid, ppm_grid, &cfg.lineshape, cfg.zero_fill_factor)?;
    Ok((spec, fid))
}

/// Simulate a 1D NMR spectrum from a [`QmSpinSystem`] (`1..=16` spins) via sparse $M_z$-sector
/// CSR Chebyshev propagation and radix-2 FFT onto `ppm_grid`.
pub fn simulate_sparse_chebyshev_spectrum(
    system: &QmSpinSystem,
    ppm_grid: &[f64],
    cfg: &ChebyshevSimConfig,
) -> Result<Vec<f64>, MultipletError> {
    let (spec, _) = simulate_sparse_chebyshev_fid_and_spectrum(system, ppm_grid, cfg)?;
    Ok(spec)
}

// ============================================================================
// Independent Exact Mz-Block Householder+QL Reference Solver (up to 12 Spins)
// ============================================================================

/// Compute exact single-quantum NMR transitions for up to `MAX_EXACT_MZ_SPINS` (`12`) spins
/// by building each conserved-$M_z$ block independently and diagonalizing via
/// [`symmetric_eigen_householder_ql`] (parallelized across $M_z$ blocks on native targets).
///
/// Serves as an exact symmetry-free reference for verifying sparse Chebyshev (11–12 spins)
/// and composite-irrep solvers without `MAX_QM_SPINS = 10` truncation.
pub fn simulate_exact_mz_block_transitions(
    system: &QmSpinSystem,
    min_rel_intensity: f64,
) -> Result<Vec<QmTransition>, MultipletError> {
    validate_sparse_spin_system(system)?;
    let n = system.spins.len();
    if n > MAX_EXACT_MZ_SPINS {
        return Err(MultipletError::InvalidParameter(format!(
            "exact Mz-block reference supports up to {MAX_EXACT_MZ_SPINS} spins, got {n}"
        )));
    }
    if !min_rel_intensity.is_finite() || min_rel_intensity < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "min_rel_intensity must be finite and >= 0, got {min_rel_intensity}"
        )));
    }

    let n_states = 1usize << n;
    let active_indices: Vec<usize> = system
        .spins
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.active.then_some(i))
        .collect();
    let shift_ref_ppm = active_indices
        .iter()
        .map(|&i| system.spins[i].shift_ppm)
        .sum::<f64>()
        / (active_indices.len() as f64);
    let nu_rel_hz: Vec<f64> = system
        .spins
        .iter()
        .map(|s| {
            if s.active {
                (s.shift_ppm - shift_ref_ppm) * system.field_mhz
            } else {
                0.0
            }
        })
        .collect();
    let center_hz = shift_ref_ppm * system.field_mhz;

    let mut blocks: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut state_pos = vec![0usize; n_states];
    for (s, pos) in state_pos.iter_mut().enumerate() {
        let k = s.count_ones() as usize;
        *pos = blocks[k].len();
        blocks[k].push(s);
    }

    struct ExactEigenBlock {
        evals: Vec<f64>,
        evecs: Vec<f64>,
    }

    let solve_one_block = |states: &[usize]| -> Result<ExactEigenBlock, MultipletError> {
        let dim = states.len();
        let mut h = vec![0.0_f64; dim * dim];
        for (a, &sa) in states.iter().enumerate() {
            let mut diag = 0.0_f64;
            for (i, &nu_i) in nu_rel_hz.iter().enumerate() {
                let m_i = if ((sa >> i) & 1) != 0 { 0.5 } else { -0.5 };
                diag += nu_i * m_i;
            }
            for c in &system.couplings {
                let bi = (sa >> c.spin_i) & 1;
                let bj = (sa >> c.spin_j) & 1;
                if bi == bj {
                    diag += 0.25 * c.j_hz;
                } else {
                    diag -= 0.25 * c.j_hz;
                    if system.spins[c.spin_i].active && system.spins[c.spin_j].active {
                        let sb = sa ^ (1 << c.spin_i) ^ (1 << c.spin_j);
                        let b = state_pos[sb];
                        h[a * dim + b] += 0.5 * c.j_hz;
                    }
                }
            }
            h[a * dim + a] = diag;
        }
        let (evals, evecs) = symmetric_eigen_householder_ql(&h, dim)?;
        Ok(ExactEigenBlock { evals, evecs })
    };

    #[cfg(not(target_arch = "wasm32"))]
    let solved_blocks: Vec<ExactEigenBlock> = {
        let results: Vec<Result<ExactEigenBlock, MultipletError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = blocks
                .iter()
                .map(|blk| scope.spawn(|| solve_one_block(blk)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("exact Mz block worker panicked"))
                .collect()
        });
        let mut out = Vec::with_capacity(n + 1);
        for res in results {
            out.push(res?);
        }
        out
    };

    #[cfg(target_arch = "wasm32")]
    let solved_blocks: Vec<ExactEigenBlock> = {
        let mut out = Vec::with_capacity(n + 1);
        for blk in &blocks {
            out.push(solve_one_block(blk)?);
        }
        out
    };

    let norm = 2.0_f64.powi(1 - (n as i32));
    let solve_pair_transitions = |k: usize| -> Vec<QmTransition> {
        let states_k = &blocks[k];
        let d0 = states_k.len();
        let d1 = blocks[k + 1].len();
        let blk0 = &solved_blocks[k];
        let blk1 = &solved_blocks[k + 1];

        let mut w = vec![0.0_f64; d0 * d1];
        for (a, &sa) in states_k.iter().enumerate() {
            let w_row = &mut w[a * d1..(a + 1) * d1];
            for &i in &active_indices {
                if ((sa >> i) & 1) == 0 {
                    let sb = sa | (1 << i);
                    let b = state_pos[sb];
                    let v1_row = &blk1.evecs[b * d1..(b + 1) * d1];
                    for (dst, &src) in w_row.iter_mut().zip(v1_row.iter()) {
                        *dst += src;
                    }
                }
            }
        }

        let mut t_mat = vec![0.0_f64; d0 * d1];
        for a in 0..d0 {
            let v0_row = &blk0.evecs[a * d0..(a + 1) * d0];
            let w_row = &w[a * d1..(a + 1) * d1];
            for p in 0..d0 {
                let vp = v0_row[p];
                let t_row = &mut t_mat[p * d1..(p + 1) * d1];
                for q in 0..d1 {
                    t_row[q] += vp * w_row[q];
                }
            }
        }

        let mut local = Vec::new();
        for p in 0..d0 {
            let e0 = blk0.evals[p];
            let t_row = &t_mat[p * d1..(p + 1) * d1];
            for (q, &amp) in t_row.iter().enumerate() {
                let intensity = amp * amp * norm;
                if intensity >= min_rel_intensity {
                    let freq_hz = (blk1.evals[q] - e0) + center_hz;
                    local.push(QmTransition {
                        freq_hz,
                        shift_ppm: freq_hz / system.field_mhz,
                        intensity,
                        lower_block: k,
                        upper_block: k + 1,
                    });
                }
            }
        }
        local
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut transitions: Vec<QmTransition> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .map(|k| scope.spawn(move || solve_pair_transitions(k)))
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.extend(h.join().expect("exact Mz transition worker panicked"));
        }
        all
    });

    #[cfg(target_arch = "wasm32")]
    let mut transitions: Vec<QmTransition> = (0..n).flat_map(solve_pair_transitions).collect();

    transitions.sort_by(|a, b| {
        b.shift_ppm
            .total_cmp(&a.shift_ppm)
            .then_with(|| b.intensity.total_cmp(&a.intensity))
    });
    Ok(transitions)
}

/// Evaluate an exact $M_z$-block reference 1D pseudo-Voigt spectrum for up to 12 spins.
pub fn evaluate_exact_mz_block_spectrum(
    system: &QmSpinSystem,
    ppm_grid: &[f64],
    lineshape: &QmLineshapeConfig,
    min_rel_intensity: f64,
) -> Result<Vec<f64>, MultipletError> {
    lineshape.validate()?;
    let tr = simulate_exact_mz_block_transitions(system, min_rel_intensity)?;
    Ok(evaluate_qm_spectrum(
        ppm_grid,
        &tr,
        system.field_mhz,
        lineshape,
    ))
}
