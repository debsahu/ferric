//! General N-spin second-order quantum-mechanical NMR multiplet simulator and signed-J
//! nonlinear lineshape fitter (`T30.1`).
//!
//! # Clean-Room Provenance & Literature Citations
//! Original pure-Rust implementation derived strictly from peer-reviewed literature:
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (Zeeman product basis, $M_z$ block
//!   factorization of the isotropic nuclear spin-1/2 secular Hamiltonian, and transition
//!   intensities).
//! - Castellano, S.; Bothner-By, A. A. "Analysis of NMR Spectra by Least Squares",
//!   *J. Chem. Phys.* **1964**, 41 (12), 3863-3869 (LAOCOON-style iterative refinement of
//!   chemical shifts and relative signs of scalar coupling constants $J_{ij}$).
//! - Hoye, T. R.; Hanson, P. R.; Vyvyan, J. R. (*J. Org. Chem.* **1994**, 59, 4096-4103) and
//!   Hoye, T. R.; Zhao, H. (*J. Org. Chem.* **2002**, 67, 4014-4016) (second-order multiplet
//!   diagnostics and strong-coupling sign sensitivity).
//! - Wilkinson, J. H. *The Algebraic Eigenvalue Problem*, Clarendon Press, **1965** (Householder
//!   tridiagonalization and implicit QL iterations with Wilkinson shift for dense symmetric blocks).
//! - Levenberg, K. (*Q. Appl. Math.* **1944**, 2, 164-168), Marquardt, D. W. (*SIAM J. Appl.
//!   Math.* **1963**, 11, 431-441), and Golub, G. H.; Pereyra, V. (*SIAM J. Numer. Anal.*
//!   **1973**, 10, 413-432) (variable-projection damped nonlinear least squares).

use serde::{Deserialize, Serialize};

use crate::multiplet::MultipletError;

/// Maximum supported number of coupled spin-1/2 nuclei per strongly coupled spin system.
/// At $N = 10$, the largest $M_z$ block ($k = 5$) has dimension $\binom{10}{5} = 252$.
pub const MAX_QM_SPINS: usize = 10;

/// Single spin-1/2 nucleus in a quantum-mechanical spin system.
///
/// Note on `active`:
/// `active = false` denotes a passive heteronuclear (different-isotope) spin coupled only via the
/// secular $I_z S_z$ term and excluded from both the observe-nucleus frequency axis and chemical-shift
/// optimization. Any homonuclear spin inside or near the spectral window must set `active = true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmSpin {
    /// Human-readable nucleus/atom label (e.g., `"H-4a"`, `"Ha"`).
    pub label: String,
    /// Isotropic chemical shift $\delta_i$ in ppm.
    pub shift_ppm: f64,
    /// Whether this spin is an observed same-isotope spin (`true`) or a passive heteronucleus (`false`).
    /// Homonuclear spins must leave this `true`; passive heteronuclei keep purely secular $\pm J/4$ couplings.
    pub active: bool,
}

impl QmSpin {
    /// Construct an active observe spin-1/2 nucleus with `label` and `shift_ppm`.
    pub fn new(label: impl Into<String>, shift_ppm: f64) -> Self {
        Self {
            label: label.into(),
            shift_ppm,
            active: true,
        }
    }

    /// Construct a passive heteronuclear (different-isotope) spin-1/2 nucleus (`active = false`).
    /// Contributes purely secular $\pm J/4$ splittings with zero flip-flop mixing or observe-axis shift.
    pub fn passive(label: impl Into<String>, shift_ppm: f64) -> Self {
        Self {
            label: label.into(),
            shift_ppm,
            active: false,
        }
    }
}

/// Signed scalar coupling $J_{ij}$ (Hz) between two distinct spins `spin_i < spin_j`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QmCoupling {
    pub spin_i: usize,
    pub spin_j: usize,
    /// Scalar coupling constant in Hz (explicitly signed, e.g. `-12.5` Hz for geminal ${}^2J$).
    pub j_hz: f64,
}

impl QmCoupling {
    /// Construct a coupling ordered canonically with `spin_i < spin_j`.
    pub fn new(a: usize, b: usize, j_hz: f64) -> Self {
        if a <= b {
            Self {
                spin_i: a,
                spin_j: b,
                j_hz,
            }
        } else {
            Self {
                spin_i: b,
                spin_j: a,
                j_hz,
            }
        }
    }
}

/// Full strongly coupled spin-1/2 system specification at Larmor frequency `field_mhz`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmSpinSystem {
    pub spins: Vec<QmSpin>,
    pub couplings: Vec<QmCoupling>,
    /// Observe Larmor frequency in MHz (must be finite and strictly positive).
    pub field_mhz: f64,
}

impl QmSpinSystem {
    /// Fail-closed validation of spin counts, Larmor frequency, finite parameters, and edges.
    pub fn validate(&self) -> Result<(), MultipletError> {
        let n = self.spins.len();
        if n == 0 || n > MAX_QM_SPINS {
            return Err(MultipletError::InvalidParameter(format!(
                "QM spin system requires 1..={MAX_QM_SPINS} spins, got {n}"
            )));
        }
        if !self.field_mhz.is_finite() || self.field_mhz <= 0.0 {
            return Err(MultipletError::InvalidParameter(format!(
                "field_mhz must be finite and > 0, got {}",
                self.field_mhz
            )));
        }
        if !self.spins.iter().any(|s| s.active) {
            return Err(MultipletError::InvalidParameter(
                "at least one QM spin must have active=true".to_string(),
            ));
        }
        for (idx, sp) in self.spins.iter().enumerate() {
            if !sp.shift_ppm.is_finite() {
                return Err(MultipletError::InvalidParameter(format!(
                    "spin {idx} ({}) has non-finite shift_ppm={}",
                    sp.label, sp.shift_ppm
                )));
            }
        }
        let mut seen = Vec::with_capacity(self.couplings.len());
        for c in &self.couplings {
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
}

/// Single allowed quantum-mechanical transition ($\Delta M_z = \pm 1$) sorted in ppm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QmTransition {
    /// Transition frequency in Hz relative to TMS/DSS (`shift_ppm * field_mhz`).
    pub freq_hz: f64,
    /// Transition chemical shift in ppm.
    pub shift_ppm: f64,
    /// Normalized intensity (sum over all transitions equals number of active spins).
    pub intensity: f64,
    /// Spin-up count `k` of the lower-energy block (`k -> k + 1`).
    pub lower_block: usize,
    /// Spin-up count `k + 1` of the upper-energy block.
    pub upper_block: usize,
}

/// Lineshape and linear baseline parameters for pseudo-Voigt spectral evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QmLineshapeConfig {
    /// Full width at half maximum in Hz (must be > 0).
    pub fwhm_hz: f64,
    /// Pseudo-Voigt Gaussian mixing fraction $\eta \in [0, 1]$ (`0.0` = pure Lorentzian).
    pub gaussian_fraction: f64,
    /// Global multiplicative amplitude scale factor.
    pub scale: f64,
    /// Constant baseline offset at midpoint of the ppm grid.
    pub baseline_offset: f64,
    /// Linear baseline slope in intensity units per ppm relative to grid midpoint.
    pub baseline_slope: f64,
}

impl Default for QmLineshapeConfig {
    fn default() -> Self {
        Self {
            fwhm_hz: 1.0,
            gaussian_fraction: 0.0,
            scale: 1.0,
            baseline_offset: 0.0,
            baseline_slope: 0.0,
        }
    }
}

impl QmLineshapeConfig {
    /// Validate finiteness and physical domain of lineshape settings.
    pub fn validate(&self) -> Result<(), MultipletError> {
        if !self.fwhm_hz.is_finite() || self.fwhm_hz <= 0.0 {
            return Err(MultipletError::InvalidParameter(format!(
                "fwhm_hz must be finite and > 0, got {}",
                self.fwhm_hz
            )));
        }
        if !self.gaussian_fraction.is_finite() || !(0.0..=1.0).contains(&self.gaussian_fraction) {
            return Err(MultipletError::InvalidParameter(format!(
                "gaussian_fraction must lie in [0, 1], got {}",
                self.gaussian_fraction
            )));
        }
        if !self.scale.is_finite()
            || !self.baseline_offset.is_finite()
            || !self.baseline_slope.is_finite()
        {
            return Err(MultipletError::InvalidParameter(
                "scale and baseline terms must be finite".to_string(),
            ));
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

/// Statistical identifiability status of an individual scalar coupling sign $J_k$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CouplingSignStatus {
    /// Sign is uniquely fixed without global $J \to -J$ ambiguity (e.g. externally constrained).
    Determined,
    /// Sign is statistically identified ($\Delta\chi^2 \ge 4$) up to the global $J \to -J$ gauge convention.
    GaugeRelative,
    /// Inverting this coupling's sign does not measurably degrade the fit ($\Delta\chi^2 < 4$); only $|J|$ is known.
    Undetermined,
}

impl CouplingSignStatus {
    /// Compact badge label for GUI cards, dossiers, and tables.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Determined => "det",
            Self::GaugeRelative => "rel",
            Self::Undetermined => "|J| only",
        }
    }
}

/// Configuration for Levenberg-Marquardt signed-$J$ nonlinear multiplet lineshape optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmFitConfig {
    pub max_iters: usize,
    pub lambda_init: f64,
    pub tol_cost: f64,
    pub tol_step: f64,
    pub fit_shifts: bool,
    pub fit_couplings: bool,
    pub fit_fwhm: bool,
    pub fit_gaussian_fraction: bool,
    pub fit_baseline: bool,
    /// Probe relative-sign flips $J_k \to -J_k$ for systems with $N \ge 3$ and $\ge 2$ couplings.
    pub try_sign_flips: bool,
    /// Assess per-coupling sign identifiability via sign-flipped refit $\Delta\chi^2$ test (`default: true`).
    #[serde(default = "default_true")]
    pub assess_sign_identifiability: bool,
    /// Optional `(min_ppm, max_ppm)` clamp for chemical shifts during fitting.
    pub shift_bounds_ppm: Option<(f64, f64)>,
    /// Symmetric absolute bound `[-j_bound_hz, +j_bound_hz]` for scalar couplings.
    pub j_bound_hz: f64,
}

impl Default for QmFitConfig {
    fn default() -> Self {
        Self {
            max_iters: 80,
            lambda_init: 1e-2,
            tol_cost: 1e-9,
            tol_step: 1e-7,
            fit_shifts: true,
            fit_couplings: true,
            fit_fwhm: true,
            fit_gaussian_fraction: false,
            fit_baseline: true,
            try_sign_flips: true,
            assess_sign_identifiability: true,
            shift_bounds_ppm: None,
            j_bound_hz: 30.0,
        }
    }
}

/// Asymptotic parameter standard errors derived from $(J^T J)^{-1} s^2$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmParamStdErrors {
    pub shift_ppm_se: Vec<f64>,
    pub coupling_hz_se: Vec<f64>,
    pub fwhm_hz_se: Option<f64>,
}

/// Complete output of signed-$J$ quantum-mechanical multiplet fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QmFitResult {
    pub fitted_system: QmSpinSystem,
    pub lineshape: QmLineshapeConfig,
    pub transitions: Vec<QmTransition>,
    pub fitted_trace: Vec<f64>,
    pub residual_trace: Vec<f64>,
    pub rms_residual: f64,
    pub normalized_rms: f64,
    pub r_squared: f64,
    pub iterations: usize,
    pub converged: bool,
    pub sign_flips_tested: usize,
    pub param_std_errors: QmParamStdErrors,
    /// Per-coupling sign identifiability status aligned with `fitted_system.couplings`.
    #[serde(default)]
    pub coupling_sign_status: Vec<CouplingSignStatus>,
    /// Per-coupling sign-flip $\Delta\chi^2 = (\text{SSE}_{\text{flip}} - \text{SSE}_{\text{best}}) / s^2$.
    #[serde(default)]
    pub coupling_sign_delta_chi2: Vec<f64>,
    /// Explicit global sign convention or `|J|`-only identifiability statement.
    #[serde(default)]
    pub sign_convention_note: String,
}

// ============================================================================
// Householder Tridiagonalization + Implicit QL Symmetric Eigensolver
// ============================================================================

/// Diagonalize an `n x n` real symmetric row-major matrix using Householder reduction
/// to tridiagonal form (`tred2`) followed by implicit QL with Wilkinson shifts (`tql2`).
///
/// Returns `(eigenvalues_sorted_asc, eigenvectors_row_major)` where eigenvector column `c`
/// satisfies `v[row * n + c]`.
pub fn symmetric_eigen_householder_ql(
    mat: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), MultipletError> {
    if mat.len() != n * n {
        return Err(MultipletError::InvalidParameter(format!(
            "symmetric matrix length {} != {n}*{n}",
            mat.len()
        )));
    }
    if mat.iter().any(|x| !x.is_finite()) {
        return Err(MultipletError::InvalidParameter(
            "non-finite entry in symmetric matrix".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n == 1 {
        return Ok((vec![mat[0]], vec![1.0]));
    }
    if n == 2 {
        let a = mat[0];
        let b = 0.5 * (mat[1] + mat[2]);
        let d = mat[3];
        let half_diff = 0.5 * (a - d);
        let rad = half_diff.hypot(b);
        let avg = 0.5 * (a + d);
        let l0 = avg - rad;
        let l1 = avg + rad;
        if b.abs() <= 1e-15 * (a.abs() + d.abs() + 1.0) {
            return if a <= d {
                Ok((vec![a, d], vec![1.0, 0.0, 0.0, 1.0]))
            } else {
                Ok((vec![d, a], vec![0.0, 1.0, 1.0, 0.0]))
            };
        }
        // Closed-form eigenvectors for `[[a, b], [b, d]]` matching `l0 <= l1`
        let (c, s) = if half_diff >= 0.0 {
            let ux = b;
            let uy = -(half_diff + rad);
            let norm = ux.hypot(uy);
            (ux / norm, uy / norm)
        } else {
            let ux = half_diff - rad;
            let uy = b;
            let norm = ux.hypot(uy);
            (ux / norm, uy / norm)
        };
        // Column 0 is (c, s); orthogonal column 1 is (-s, c)
        return Ok((vec![l0, l1], vec![c, -s, s, c]));
    }

    let mut z = vec![0.0_f64; n * n];
    for r in 0..n {
        z[r * n + r] = mat[r * n + r];
        for c in (r + 1)..n {
            let avg = 0.5 * (mat[r * n + c] + mat[c * n + r]);
            z[r * n + c] = avg;
            z[c * n + r] = avg;
        }
    }

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];

    // Householder reduction to tridiagonal form (`tred2`, EISPACK formulation).
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    let v = z[i * n + k] / scale;
                    z[i * n + k] = v;
                    h += v * v;
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0_f64;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0_f64;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (2.0 * h);
                for j in 0..=l {
                    let f = z[i * n + j];
                    let g = e[j] - hh * f;
                    e[j] = g;
                    for k in 0..=j {
                        z[j * n + k] -= f * e[k] + g * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal Householder transformations into `z`.
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0_f64;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[i * n + j] = 0.0;
            z[j * n + i] = 0.0;
        }
    }

    // Implicit QL algorithm (`tql2`, Wilkinson shift).
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd || e[m].abs() + dd == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(MultipletError::InvalidParameter(
                    "symmetric eigensolver did not converge within 60 QL iterations".to_string(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut broke_early = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke_early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let t = z[k * n + (i + 1)];
                    z[k * n + (i + 1)] = s * z[k * n + i] + c * t;
                    z[k * n + i] = c * z[k * n + i] - s * t;
                }
            }
            if broke_early {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Deterministic ascending eigenvalue sort via permutation of eigen-columns.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let sorted_d: Vec<f64> = order.iter().map(|&idx| d[idx]).collect();
    let mut sorted_z = vec![0.0_f64; n * n];
    for row in 0..n {
        for (new_c, &old_c) in order.iter().enumerate() {
            sorted_z[row * n + new_c] = z[row * n + old_c];
        }
    }

    Ok((sorted_d, sorted_z))
}

// ============================================================================
// Mz-Blocked Spin-Hamiltonian Builder & Transition Simulator
// ============================================================================

/// Diagonalize each $M_z$ symmetry block and compute allowed single-quantum transitions.
///
/// Transition intensities satisfy $\sum I = N_{\text{active}}$. Transitions strictly weaker
/// than `min_rel_intensity` (e.g. `1e-6`) are omitted, and output is sorted descending by
/// `shift_ppm` (tie-break by intensity descending).
pub fn simulate_qm_transitions(
    system: &QmSpinSystem,
    min_rel_intensity: f64,
) -> Result<Vec<QmTransition>, MultipletError> {
    system.validate()?;
    if !min_rel_intensity.is_finite() || min_rel_intensity < 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "min_rel_intensity must be finite and >= 0, got {min_rel_intensity}"
        )));
    }

    let n = system.spins.len();
    let n_states = 1usize << n;

    let active_indices: Vec<usize> = system
        .spins
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.active.then_some(i))
        .collect();

    // Subtract mean shift of active observe spins only; passive heteronuclei (`active = false`)
    // couple solely via the secular I_z S_z term (`nu_rel_hz = 0`, zero flip-flop term).
    let shift_ref_ppm = if active_indices.is_empty() {
        0.0
    } else {
        active_indices
            .iter()
            .map(|&i| system.spins[i].shift_ppm)
            .sum::<f64>()
            / (active_indices.len() as f64)
    };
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
    for s in 0..n_states {
        let k = s.count_ones() as usize;
        state_pos[s] = blocks[k].len();
        blocks[k].push(s);
    }

    struct EigenBlock {
        evals: Vec<f64>,
        evecs: Vec<f64>,
    }

    let mut solved_blocks = Vec::with_capacity(n + 1);
    for states in &blocks {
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
                    // Only homonuclear active-active pairs undergo secular flip-flop mixing.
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
        solved_blocks.push(EigenBlock { evals, evecs });
    }

    let norm = 1.0 / (2.0_f64.powi((n as i32) - 1));
    let mut transitions = Vec::new();

    for k in 0..n {
        let states_k = &blocks[k];
        let d0 = states_k.len();
        let d1 = blocks[k + 1].len();
        let blk0 = &solved_blocks[k];
        let blk1 = &solved_blocks[k + 1];

        // Compute `w[a * d1 + q] = sum_{i active, bit_i(s_a) == 0} V_{k+1}[pos(s_a | (1<<i)), q]`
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

        // Compute `T[p, q] = sum_a V_k[a, p] * W[a, q]`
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

        for p in 0..d0 {
            let e0 = blk0.evals[p];
            let t_row = &t_mat[p * d1..(p + 1) * d1];
            for (q, &amp) in t_row.iter().enumerate() {
                let intensity = amp * amp * norm;
                if intensity >= min_rel_intensity {
                    let freq_hz = (blk1.evals[q] - e0) + center_hz;
                    transitions.push(QmTransition {
                        freq_hz,
                        shift_ppm: freq_hz / system.field_mhz,
                        intensity,
                        lower_block: k,
                        upper_block: k + 1,
                    });
                }
            }
        }
    }

    transitions.sort_by(|a, b| {
        b.shift_ppm
            .total_cmp(&a.shift_ppm)
            .then_with(|| b.intensity.total_cmp(&a.intensity))
    });
    Ok(transitions)
}

/// Evaluate unit-scale pseudo-Voigt spectral intensity over `ppm_grid` without baseline/scale.
fn evaluate_unit_basis(
    ppm_grid: &[f64],
    transitions: &[QmTransition],
    field_mhz: f64,
    fwhm_hz: f64,
    gaussian_fraction: f64,
) -> Vec<f64> {
    let gamma = (0.5 * fwhm_hz).max(1e-6);
    let inv_gamma_sq = 1.0 / (gamma * gamma);
    let gauss_k = 4.0 * std::f64::consts::LN_2 / (fwhm_hz * fwhm_hz).max(1e-12);
    let eta = gaussian_fraction.clamp(0.0, 1.0);
    let w_lor = 1.0 - eta;

    let mut out = vec![0.0_f64; ppm_grid.len()];
    for (dst, &ppm) in out.iter_mut().zip(ppm_grid.iter()) {
        let mut acc = 0.0_f64;
        for tr in transitions {
            let df_hz = (ppm - tr.shift_ppm) * field_mhz;
            let df2 = df_hz * df_hz;
            let lor = if w_lor > 0.0 {
                w_lor / (1.0 + df2 * inv_gamma_sq)
            } else {
                0.0
            };
            let gau = if eta > 0.0 {
                eta * (-gauss_k * df2).exp()
            } else {
                0.0
            };
            acc += tr.intensity * (lor + gau);
        }
        *dst = acc;
    }
    out
}

/// Synthesize a 1D pseudo-Voigt spectrum from `transitions` with `lineshape` scaling and baseline.
pub fn evaluate_qm_spectrum(
    ppm_grid: &[f64],
    transitions: &[QmTransition],
    field_mhz: f64,
    lineshape: &QmLineshapeConfig,
) -> Vec<f64> {
    if ppm_grid.is_empty() {
        return Vec::new();
    }
    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ppm_mid = 0.5 * (ppm_min + ppm_max);

    let mut out = evaluate_unit_basis(
        ppm_grid,
        transitions,
        field_mhz,
        lineshape.fwhm_hz,
        lineshape.gaussian_fraction,
    );
    for (val, &ppm) in out.iter_mut().zip(ppm_grid.iter()) {
        *val = lineshape.scale * (*val)
            + lineshape.baseline_offset
            + lineshape.baseline_slope * (ppm - ppm_mid);
    }
    out
}

// ============================================================================
// Variable-Projection + Damped Levenberg-Marquardt Signed-J Optimizer
// ============================================================================

/// Solve a tiny symmetric/positive-semidefinite linear system `a * x = b` (`dim <= 32`)
/// via partial-pivoted Gaussian elimination.
fn solve_linear_system(a_in: &[f64], b_in: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || a_in.len() != dim * dim || b_in.len() != dim {
        return None;
    }
    let mut aug = vec![0.0_f64; dim * (dim + 1)];
    for r in 0..dim {
        for c in 0..dim {
            aug[r * (dim + 1) + c] = a_in[r * dim + c];
        }
        aug[r * (dim + 1) + dim] = b_in[r];
    }

    for col in 0..dim {
        let mut piv_row = col;
        let mut piv_val = aug[col * (dim + 1) + col].abs();
        for r in (col + 1)..dim {
            let v = aug[r * (dim + 1) + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1e-18 {
            return None;
        }
        if piv_row != col {
            for k in col..=dim {
                let i1 = col * (dim + 1) + k;
                let i2 = piv_row * (dim + 1) + k;
                aug.swap(i1, i2);
            }
        }
        let inv_piv = 1.0 / aug[col * (dim + 1) + col];
        for r in (col + 1)..dim {
            let factor = aug[r * (dim + 1) + col] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            aug[r * (dim + 1) + col] = 0.0;
            for k in (col + 1)..=dim {
                aug[r * (dim + 1) + k] -= factor * aug[col * (dim + 1) + k];
            }
        }
    }

    let mut x = vec![0.0_f64; dim];
    for r in (0..dim).rev() {
        let mut rhs = aug[r * (dim + 1) + dim];
        for c in (r + 1)..dim {
            rhs -= aug[r * (dim + 1) + c] * x[c];
        }
        let diag = aug[r * (dim + 1) + r];
        if !diag.is_finite() || diag.abs() <= 1e-18 {
            return None;
        }
        x[r] = rhs / diag;
    }
    Some(x)
}

#[derive(Clone, Copy)]
enum ParamKind {
    Shift(usize),
    Coupling(usize),
    Fwhm,
    GaussianFraction,
}

fn invert_spd_or_ridge(jtj: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim == 0 {
        return Some(Vec::new());
    }
    let mut reg = jtj.to_vec();
    for i in 0..dim {
        reg[i * dim + i] += 1e-12;
    }
    let mut inv = vec![0.0_f64; dim * dim];
    let mut rhs = vec![0.0_f64; dim];
    for col in 0..dim {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let x = solve_linear_system(&reg, &rhs, dim)?;
        for r in 0..dim {
            inv[r * dim + col] = x[r];
        }
    }
    Some(inv)
}

/// Golub-Pereyra variable projection of `(scale, baseline_offset, baseline_slope)`
/// for a precomputed unit-scale basis trace `basis` against `observed`.
fn project_linear_scale_baseline(
    ppm_grid: &[f64],
    observed: &[f64],
    basis: &[f64],
    fit_baseline: bool,
    ppm_mid: f64,
    half_span: f64,
) -> (f64, f64, f64, Vec<f64>, Vec<f64>) {
    let m = ppm_grid.len();
    if !fit_baseline {
        let mut bb = 0.0_f64;
        let mut by = 0.0_f64;
        for (&b, &y) in basis.iter().zip(observed.iter()) {
            bb += b * b;
            by += b * y;
        }
        let scale = if bb > 1e-18 { (by / bb).max(1e-9) } else { 1.0 };
        let mut pred = Vec::with_capacity(m);
        let mut res = Vec::with_capacity(m);
        for (&b, &y) in basis.iter().zip(observed.iter()) {
            let p = scale * b;
            pred.push(p);
            res.push(p - y);
        }
        return (scale, 0.0, 0.0, pred, res);
    }

    let inv_span = if half_span > 1e-12 {
        1.0 / half_span
    } else {
        1.0
    };
    let mut ata = [0.0_f64; 9];
    let mut aty = [0.0_f64; 3];
    for i in 0..m {
        let x0 = basis[i];
        let x1 = 1.0_f64;
        let x2 = (ppm_grid[i] - ppm_mid) * inv_span;
        let y = observed[i];
        let cols = [x0, x1, x2];
        for r in 0..3 {
            aty[r] += cols[r] * y;
            for c in 0..3 {
                ata[r * 3 + c] += cols[r] * cols[c];
            }
        }
    }
    ata[0] += 1e-12;
    ata[4] += 1e-12;
    ata[8] += 1e-12;

    let coeffs = solve_linear_system(&ata, &aty, 3).unwrap_or_else(|| vec![1.0, 0.0, 0.0]);
    let mut scale = coeffs[0];
    let mut offset = coeffs[1];
    let mut slope_norm = coeffs[2];

    if scale < 1e-9 {
        // Re-solve baseline-only if signal amplitude hits zero floor.
        scale = 1e-9;
        let b2 = [ata[4], ata[5], ata[7], ata[8]];
        let y2 = [aty[1] - scale * ata[1], aty[2] - scale * ata[2]];
        if let Some(c2) = solve_linear_system(&b2, &y2, 2) {
            offset = c2[0];
            slope_norm = c2[1];
        }
    }

    let slope = slope_norm * inv_span;
    let mut pred = Vec::with_capacity(m);
    let mut res = Vec::with_capacity(m);
    for i in 0..m {
        let p = scale * basis[i] + offset + slope * (ppm_grid[i] - ppm_mid);
        pred.push(p);
        res.push(p - observed[i]);
    }
    (scale, offset, slope, pred, res)
}

#[derive(Clone)]
struct EvaluatedCandidate {
    system: QmSpinSystem,
    lineshape: QmLineshapeConfig,
    transitions: Vec<QmTransition>,
    fitted_trace: Vec<f64>,
    residual_trace: Vec<f64>,
    cost: f64,
}

#[derive(Clone, Copy)]
struct FitContext<'a> {
    ppm_grid: &'a [f64],
    observed: &'a [f64],
    config: &'a QmFitConfig,
    kinds: &'a [ParamKind],
    ppm_mid: f64,
    half_span: f64,
    shift_min: f64,
    shift_max: f64,
    j_bound: f64,
    sign_locks: Option<&'a [i8]>,
}

fn j_bounds_for_coupling(ctx: &FitContext<'_>, idx: usize) -> (f64, f64) {
    match ctx
        .sign_locks
        .and_then(|s| s.get(idx).copied())
        .unwrap_or(0)
    {
        lock if lock > 0 => (0.0, ctx.j_bound),
        lock if lock < 0 => (-ctx.j_bound, 0.0),
        _ => (-ctx.j_bound, ctx.j_bound),
    }
}

fn evaluate_candidate(
    ctx: &FitContext<'_>,
    system: &QmSpinSystem,
    fwhm_hz: f64,
    gaussian_fraction: f64,
    cached_transitions: Option<&[QmTransition]>,
) -> Result<EvaluatedCandidate, MultipletError> {
    let transitions = match cached_transitions {
        Some(tr) => tr.to_vec(),
        None => simulate_qm_transitions(system, 1e-6)?,
    };
    let basis = evaluate_unit_basis(
        ctx.ppm_grid,
        &transitions,
        system.field_mhz,
        fwhm_hz,
        gaussian_fraction,
    );
    let (scale, baseline_offset, baseline_slope, fitted_trace, residual_trace) =
        project_linear_scale_baseline(
            ctx.ppm_grid,
            ctx.observed,
            &basis,
            ctx.config.fit_baseline,
            ctx.ppm_mid,
            ctx.half_span,
        );
    let cost = 0.5 * residual_trace.iter().map(|r| r * r).sum::<f64>();
    Ok(EvaluatedCandidate {
        system: system.clone(),
        lineshape: QmLineshapeConfig {
            fwhm_hz,
            gaussian_fraction,
            scale,
            baseline_offset,
            baseline_slope,
        },
        transitions,
        fitted_trace,
        residual_trace,
        cost,
    })
}

fn build_param_spec(system: &QmSpinSystem, config: &QmFitConfig) -> Vec<ParamKind> {
    let mut kinds = Vec::new();
    if config.fit_shifts {
        for (i, spin) in system.spins.iter().enumerate() {
            // Passive heteronuclei (`active = false`) do not lie on the observe-nucleus shift axis.
            if spin.active {
                kinds.push(ParamKind::Shift(i));
            }
        }
    }
    if config.fit_couplings {
        for k in 0..system.couplings.len() {
            kinds.push(ParamKind::Coupling(k));
        }
    }
    if config.fit_fwhm {
        kinds.push(ParamKind::Fwhm);
    }
    if config.fit_gaussian_fraction {
        kinds.push(ParamKind::GaussianFraction);
    }
    kinds
}

fn clamp_and_apply(
    ctx: &FitContext<'_>,
    system: &mut QmSpinSystem,
    fwhm_hz: &mut f64,
    gaussian_fraction: &mut f64,
    theta: &[f64],
) {
    for (kind, &val) in ctx.kinds.iter().zip(theta.iter()) {
        match *kind {
            ParamKind::Shift(i) => {
                system.spins[i].shift_ppm = val.clamp(ctx.shift_min, ctx.shift_max);
            }
            ParamKind::Coupling(k) => {
                let (j_lo, j_hi) = j_bounds_for_coupling(ctx, k);
                system.couplings[k].j_hz = val.clamp(j_lo, j_hi);
            }
            ParamKind::Fwhm => {
                *fwhm_hz = val.clamp(0.05, 50.0);
            }
            ParamKind::GaussianFraction => {
                *gaussian_fraction = val.clamp(0.0, 1.0);
            }
        }
    }
}

fn extract_theta(
    system: &QmSpinSystem,
    fwhm_hz: f64,
    gaussian_fraction: f64,
    kinds: &[ParamKind],
) -> Vec<f64> {
    kinds
        .iter()
        .map(|k| match *k {
            ParamKind::Shift(i) => system.spins[i].shift_ppm,
            ParamKind::Coupling(idx) => system.couplings[idx].j_hz,
            ParamKind::Fwhm => fwhm_hz,
            ParamKind::GaussianFraction => gaussian_fraction,
        })
        .collect()
}

struct LmRun {
    best: EvaluatedCandidate,
    jtj: Vec<f64>,
    iterations: usize,
    converged: bool,
}

fn run_lm_from_start(
    ctx: &FitContext<'_>,
    start_system: &QmSpinSystem,
    start_fwhm: f64,
    start_gauss: f64,
    max_iters: usize,
) -> Result<LmRun, MultipletError> {
    let m = ctx.ppm_grid.len();
    let p = ctx.kinds.len();
    let mut cur_sys = start_system.clone();
    let mut cur_fwhm = start_fwhm.clamp(0.05, 50.0);
    let mut cur_gauss = start_gauss.clamp(0.0, 1.0);

    let mut cur = evaluate_candidate(ctx, &cur_sys, cur_fwhm, cur_gauss, None)?;

    if p == 0 || max_iters == 0 {
        return Ok(LmRun {
            best: cur,
            jtj: vec![0.0; p * p],
            iterations: 0,
            converged: true,
        });
    }

    let mut lambda = ctx.config.lambda_init.max(1e-6);
    let mut iterations = 0usize;
    let mut converged = false;
    let mut final_jtj = vec![0.0_f64; p * p];

    for iter in 0..max_iters {
        iterations = iter + 1;
        let theta = extract_theta(&cur_sys, cur_fwhm, cur_gauss, ctx.kinds);

        // Compute central-difference Jacobian `m x p` (column-major `jac[col * m + row]`).
        let mut jac = vec![0.0_f64; p * m];
        for (col, kind) in ctx.kinds.iter().enumerate() {
            let eps = match *kind {
                ParamKind::Shift(_) => (1.0 / cur_sys.field_mhz).clamp(1e-6, 1e-4),
                ParamKind::Coupling(_) => 1e-3,
                ParamKind::Fwhm => (cur_fwhm * 1e-3).clamp(1e-4, 2e-2),
                ParamKind::GaussianFraction => 1e-3,
            };

            let mut th_p = theta.clone();
            let mut th_m = theta.clone();
            th_p[col] += eps;
            th_m[col] -= eps;

            let (reuse_tr, inv_2h) = match *kind {
                ParamKind::Shift(_) => {
                    let dp = th_p[col].clamp(ctx.shift_min, ctx.shift_max)
                        - th_m[col].clamp(ctx.shift_min, ctx.shift_max);
                    (None, if dp.abs() > 1e-12 { 1.0 / dp } else { 0.0 })
                }
                ParamKind::Coupling(k) => {
                    let (j_lo, j_hi) = j_bounds_for_coupling(ctx, k);
                    let dj = th_p[col].clamp(j_lo, j_hi) - th_m[col].clamp(j_lo, j_hi);
                    (None, if dj.abs() > 1e-12 { 1.0 / dj } else { 0.0 })
                }
                ParamKind::Fwhm => {
                    let df = th_p[col].clamp(0.05, 50.0) - th_m[col].clamp(0.05, 50.0);
                    (
                        Some(cur.transitions.as_slice()),
                        if df.abs() > 1e-12 { 1.0 / df } else { 0.0 },
                    )
                }
                ParamKind::GaussianFraction => {
                    let dg = th_p[col].clamp(0.0, 1.0) - th_m[col].clamp(0.0, 1.0);
                    (
                        Some(cur.transitions.as_slice()),
                        if dg.abs() > 1e-12 { 1.0 / dg } else { 0.0 },
                    )
                }
            };

            if inv_2h == 0.0 {
                continue;
            }

            let mut sys_p = cur_sys.clone();
            let mut fwhm_p = cur_fwhm;
            let mut gauss_p = cur_gauss;
            clamp_and_apply(ctx, &mut sys_p, &mut fwhm_p, &mut gauss_p, &th_p);
            let eval_p = evaluate_candidate(ctx, &sys_p, fwhm_p, gauss_p, reuse_tr)?;

            let mut sys_m = cur_sys.clone();
            let mut fwhm_m = cur_fwhm;
            let mut gauss_m = cur_gauss;
            clamp_and_apply(ctx, &mut sys_m, &mut fwhm_m, &mut gauss_m, &th_m);
            let eval_m = evaluate_candidate(ctx, &sys_m, fwhm_m, gauss_m, reuse_tr)?;

            let dst_col = &mut jac[col * m..(col + 1) * m];
            for row in 0..m {
                dst_col[row] = (eval_p.residual_trace[row] - eval_m.residual_trace[row]) * inv_2h;
            }
        }

        // Form `J^T J` and `J^T r`.
        let mut jtj = vec![0.0_f64; p * p];
        let mut neg_jtr = vec![0.0_f64; p];
        for c1 in 0..p {
            let col1 = &jac[c1 * m..(c1 + 1) * m];
            let mut g = 0.0_f64;
            for r in 0..m {
                g += col1[r] * cur.residual_trace[r];
            }
            neg_jtr[c1] = -g;
            for c2 in c1..p {
                let col2 = &jac[c2 * m..(c2 + 1) * m];
                let mut dot = 0.0_f64;
                for r in 0..m {
                    dot += col1[r] * col2[r];
                }
                jtj[c1 * p + c2] = dot;
                jtj[c2 * p + c1] = dot;
            }
        }
        final_jtj = jtj.clone();

        let mut accepted = false;
        let mut best_step_norm = 0.0_f64;
        let mut best_cost_drop = 0.0_f64;

        for _sub in 0..16 {
            let mut damped = jtj.clone();
            for i in 0..p {
                let diag_i = damped[i * p + i].max(1e-6);
                damped[i * p + i] += lambda * (diag_i + 1e-3);
            }
            let Some(mut step) = solve_linear_system(&damped, &neg_jtr, p) else {
                lambda = (lambda * 8.0).clamp(1e-6, 1e10);
                continue;
            };

            // Cap per-iteration step sizes on individual chemical shifts and couplings
            // so strong coupling eigenvalues never overshoot into unrelated symmetry regions.
            let mut max_ratio = 1.0_f64;
            for (k_idx, kind) in ctx.kinds.iter().enumerate() {
                let cap = match *kind {
                    ParamKind::Shift(_) => 15.0 / cur_sys.field_mhz,
                    ParamKind::Coupling(_) => 4.0,
                    ParamKind::Fwhm => 2.5,
                    ParamKind::GaussianFraction => 0.25,
                };
                if cap > 0.0 {
                    max_ratio = max_ratio.max(step[k_idx].abs() / cap);
                }
            }
            if max_ratio > 1.0 {
                let inv = 1.0 / max_ratio;
                for s in &mut step {
                    *s *= inv;
                }
            }

            let mut trial_theta = theta.clone();
            for i in 0..p {
                trial_theta[i] += step[i];
            }
            let mut trial_sys = cur_sys.clone();
            let mut trial_fwhm = cur_fwhm;
            let mut trial_gauss = cur_gauss;
            clamp_and_apply(
                ctx,
                &mut trial_sys,
                &mut trial_fwhm,
                &mut trial_gauss,
                &trial_theta,
            );

            let cand = evaluate_candidate(ctx, &trial_sys, trial_fwhm, trial_gauss, None)?;

            if cand.cost < cur.cost {
                best_cost_drop = (cur.cost - cand.cost) / cur.cost.max(1e-18);
                best_step_norm = step
                    .iter()
                    .enumerate()
                    .map(|(i, s)| match ctx.kinds[i] {
                        ParamKind::Shift(_) => s.abs() * cur_sys.field_mhz,
                        _ => s.abs(),
                    })
                    .fold(0.0_f64, f64::max);
                cur = cand;
                cur_sys = cur.system.clone();
                cur_fwhm = cur.lineshape.fwhm_hz;
                cur_gauss = cur.lineshape.gaussian_fraction;
                lambda = (lambda * 0.35).max(1e-4);
                accepted = true;
                break;
            } else {
                lambda = (lambda * 8.0).clamp(1e-4, 1e10);
            }
        }

        if !accepted
            || best_cost_drop <= ctx.config.tol_cost
            || best_step_norm <= ctx.config.tol_step
        {
            converged = true;
            break;
        }
    }

    Ok(LmRun {
        best: cur,
        jtj: final_jtj,
        iterations,
        converged,
    })
}

fn best_global_sign_orientation(
    initial: &[QmCoupling],
    fitted: &[QmCoupling],
) -> (bool, usize, f64) {
    let score = |negate: bool| -> (usize, f64) {
        let sign = if negate { -1.0 } else { 1.0 };
        let mut flips = 0usize;
        let mut flipped_w = 0.0_f64;
        for (init_c, fit_c) in initial.iter().zip(fitted.iter()) {
            if init_c.j_hz.abs() >= 1e-3
                && fit_c.j_hz.abs() >= 1e-3
                && (init_c.j_hz * (sign * fit_c.j_hz) < 0.0)
            {
                flips += 1;
                flipped_w += fit_c.j_hz.abs();
            }
        }
        (flips, flipped_w)
    };
    let (flips_pos, w_pos) = score(false);
    let (flips_neg, w_neg) = score(true);
    if (flips_neg < flips_pos) || (flips_neg == flips_pos && w_neg + 1e-6 < w_pos) {
        (true, flips_neg, w_neg)
    } else {
        (false, flips_pos, w_pos)
    }
}

/// Fit an N-spin quantum-mechanical multiplet (`QmSpinSystem`) and pseudo-Voigt lineshape
/// directly against an observed 1D NMR lineshape over `ppm_grid`.
///
/// Uses Golub-Pereyra variable projection for exact linear amplitude + baseline elimination and
/// damped Levenberg-Marquardt nonlinear refinement of shifts and signed couplings, with
/// automatic relative-sign exploration for $N \ge 3$ systems.
pub fn fit_qm_multiplet(
    ppm_grid: &[f64],
    observed: &[f64],
    initial: &QmSpinSystem,
    initial_lineshape: &QmLineshapeConfig,
    config: &QmFitConfig,
) -> Result<QmFitResult, MultipletError> {
    initial.validate()?;
    initial_lineshape.validate()?;
    if ppm_grid.len() != observed.len() || ppm_grid.len() < 5 {
        return Err(MultipletError::EmptyOrInvalidSpectrum(format!(
            "ppm_grid ({}) and observed ({}) must have identical length >= 5",
            ppm_grid.len(),
            observed.len()
        )));
    }
    if ppm_grid.iter().any(|x| !x.is_finite()) || observed.iter().any(|y| !y.is_finite()) {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "ppm_grid and observed must contain only finite values".to_string(),
        ));
    }
    if !config.j_bound_hz.is_finite() || config.j_bound_hz <= 0.0 {
        return Err(MultipletError::InvalidParameter(format!(
            "j_bound_hz must be finite and > 0, got {}",
            config.j_bound_hz
        )));
    }

    let ppm_min = ppm_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let ppm_max = ppm_grid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let half_span = 0.5 * (ppm_max - ppm_min);
    if half_span <= 1e-12 {
        return Err(MultipletError::EmptyOrInvalidSpectrum(
            "ppm_grid must span a non-zero width".to_string(),
        ));
    }
    let ppm_mid = 0.5 * (ppm_min + ppm_max);

    let (shift_min, shift_max) = config
        .shift_bounds_ppm
        .unwrap_or((ppm_min - 0.5, ppm_max + 0.5));
    if !shift_min.is_finite() || !shift_max.is_finite() || shift_min >= shift_max {
        return Err(MultipletError::InvalidParameter(format!(
            "invalid shift_bounds_ppm ({shift_min}, {shift_max})"
        )));
    }

    let kinds = build_param_spec(initial, config);
    let ctx = FitContext {
        ppm_grid,
        observed,
        config,
        kinds: &kinds,
        ppm_mid,
        half_span,
        shift_min,
        shift_max,
        j_bound: config.j_bound_hz.abs(),
        sign_locks: None,
    };

    let best_run = run_lm_from_start(
        &ctx,
        initial,
        initial_lineshape.fwhm_hz,
        initial_lineshape.gaussian_fraction,
        config.max_iters,
    )?;

    let m = observed.len();
    let y_mean = observed.iter().sum::<f64>() / (m as f64);
    let sst = observed
        .iter()
        .map(|y| {
            let d = *y - y_mean;
            d * d
        })
        .sum::<f64>();
    let y_range = {
        let ymin = observed.iter().copied().fold(f64::INFINITY, f64::min);
        let ymax = observed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (ymax - ymin).max(1e-12)
    };

    let mut sign_flips_tested = 0usize;
    let n_spins = initial.spins.len();
    let n_coupl = initial.couplings.len();
    let initial_rms = (2.0 * best_run.best.cost / (m as f64)).sqrt();
    let initial_nrms = initial_rms / y_range;
    let initial_r2 = if sst > 1e-18 {
        1.0 - (2.0 * best_run.best.cost / sst)
    } else {
        1.0
    };

    // For N >= 3 strongly coupled systems, wrong J signs trap LM in distinct local minima.
    // Probe relative-sign flips warm-started from BOTH the primary optimum and the user's initial shifts.
    let mut candidate_runs = vec![best_run];
    if config.try_sign_flips
        && n_spins >= 3
        && config.fit_couplings
        && n_coupl >= 2
        && (initial_r2 < 0.9995 || initial_nrms > 0.005)
    {
        let anchor_sys = candidate_runs[0].best.system.clone();
        let anchor_fwhm = candidate_runs[0].best.lineshape.fwhm_hz;
        let anchor_gauss = candidate_runs[0].best.lineshape.gaussian_fraction;
        let probe_iters = (config.max_iters / 2).clamp(20, 40);

        // 1. Flip individual couplings (relative to remaining signs).
        for idx in 0..n_coupl {
            if anchor_sys.couplings[idx].j_hz.abs() < 1e-3
                && initial.couplings[idx].j_hz.abs() < 1e-3
            {
                continue;
            }
            let mut flipped = anchor_sys.clone();
            flipped.couplings[idx].j_hz = if anchor_sys.couplings[idx].j_hz.abs() >= 0.05 {
                -anchor_sys.couplings[idx].j_hz
            } else {
                -initial.couplings[idx].j_hz
            };
            sign_flips_tested += 1;
            candidate_runs.push(run_lm_from_start(
                &ctx,
                &flipped,
                anchor_fwhm,
                anchor_gauss,
                probe_iters,
            )?);
        }

        // 2. Also probe flipping coupling `idx` directly from `initial` (preserving initial shift guesses
        // in case the wrong-sign primary fit dragged shifts far away), plus pairs when `3 <= n_coupl <= 4`.
        for idx in 0..n_coupl {
            let mut flipped = initial.clone();
            flipped.couplings[idx].j_hz = -flipped.couplings[idx].j_hz;
            sign_flips_tested += 1;
            candidate_runs.push(run_lm_from_start(
                &ctx,
                &flipped,
                initial_lineshape.fwhm_hz,
                initial_lineshape.gaussian_fraction,
                config.max_iters,
            )?);
        }

        let min_cost_so_far = candidate_runs
            .iter()
            .map(|r| r.best.cost)
            .fold(f64::INFINITY, f64::min);
        let cur_r2 = if sst > 1e-18 {
            1.0 - (2.0 * min_cost_so_far / sst)
        } else {
            1.0
        };
        if (3..=4).contains(&n_coupl) && cur_r2 < 0.999 {
            for a in 0..n_coupl {
                for b in (a + 1)..n_coupl {
                    let mut flipped = initial.clone();
                    flipped.couplings[a].j_hz = -flipped.couplings[a].j_hz;
                    flipped.couplings[b].j_hz = -flipped.couplings[b].j_hz;
                    sign_flips_tested += 1;
                    candidate_runs.push(run_lm_from_start(
                        &ctx,
                        &flipped,
                        initial_lineshape.fwhm_hz,
                        initial_lineshape.gaussian_fraction,
                        probe_iters,
                    )?);
                }
            }
        }
    }

    // Among global-minimum fit candidates (within tight cost equivalence), resolve exact symmetry
    // degeneracies (e.g., global J -> -J or passive m_X -> -m_X sign inversions) by preferring
    // the candidate & global sign orientation requiring fewest/smallest coupling sign reversals
    // relative to the user's initial model.
    let min_cost = candidate_runs
        .iter()
        .map(|r| r.best.cost)
        .fold(f64::INFINITY, f64::min);
    let tie_tol = min_cost * 1e-5 + 1e-12;
    let mut chosen_idx = 0usize;
    let mut chosen_negate = false;
    let mut chosen_key: Option<(usize, f64, f64)> = None;
    for (idx, run) in candidate_runs.iter().enumerate() {
        if run.best.cost > min_cost + tie_tol {
            continue;
        }
        let (negate, flips, flipped_w) = if config.fit_couplings && !initial.couplings.is_empty() {
            best_global_sign_orientation(&initial.couplings, &run.best.system.couplings)
        } else {
            (false, 0usize, 0.0_f64)
        };
        let key = (flips, flipped_w, run.best.cost);
        let better = match chosen_key {
            None => true,
            Some((bf, bw, bc)) => {
                key.0 < bf
                    || (key.0 == bf
                        && (key.1 + 1e-4 < bw || ((key.1 - bw).abs() <= 1e-4 && key.2 < bc)))
            }
        };
        if better {
            chosen_key = Some(key);
            chosen_idx = idx;
            chosen_negate = negate;
        }
    }
    let mut best_run = candidate_runs.swap_remove(chosen_idx);
    if chosen_negate {
        for c in &mut best_run.best.system.couplings {
            c.j_hz = -c.j_hz;
        }
        best_run.best.transitions = simulate_qm_transitions(&best_run.best.system, 1e-6)?;
    }

    let sse = 2.0 * best_run.best.cost;
    let rms_residual = (sse / (m as f64)).sqrt();
    let normalized_rms = rms_residual / y_range;
    let r_squared = if sst > 1e-18 {
        (1.0 - sse / sst).clamp(-1.0, 1.0)
    } else {
        1.0
    };

    // Estimate parameter standard errors from diagonal of `(J^T J + eps I)^-1 * (sse / dof)`.
    let p = kinds.len();
    let n_lin = if config.fit_baseline { 3 } else { 1 };
    let dof = m.saturating_sub(p + n_lin).max(1) as f64;
    let s_sq = sse / dof;
    let mut shift_ppm_se = vec![0.0_f64; n_spins];
    let mut coupling_hz_se = vec![0.0_f64; n_coupl];
    let mut fwhm_hz_se = None;

    if let Some(cov_base) = invert_spd_or_ridge(&best_run.jtj, p) {
        for (col, kind) in kinds.iter().enumerate() {
            let var = (cov_base[col * p + col] * s_sq).max(0.0);
            let se = var.sqrt();
            match *kind {
                ParamKind::Shift(i) => shift_ppm_se[i] = se,
                ParamKind::Coupling(k) => coupling_hz_se[k] = se,
                ParamKind::Fwhm => fwhm_hz_se = Some(se),
                ParamKind::GaussianFraction => {}
            }
        }
    }

    let (coupling_sign_status, coupling_sign_delta_chi2, sign_convention_note) =
        assess_coupling_sign_identifiability(&ctx, &best_run.best, sse, sst, s_sq)?;

    Ok(QmFitResult {
        fitted_system: best_run.best.system,
        lineshape: best_run.best.lineshape,
        transitions: best_run.best.transitions,
        fitted_trace: best_run.best.fitted_trace,
        residual_trace: best_run.best.residual_trace,
        rms_residual,
        normalized_rms,
        r_squared,
        iterations: best_run.iterations,
        converged: best_run.converged,
        sign_flips_tested,
        param_std_errors: QmParamStdErrors {
            shift_ppm_se,
            coupling_hz_se,
            fwhm_hz_se,
        },
        coupling_sign_status,
        coupling_sign_delta_chi2,
        sign_convention_note,
    })
}

/// Assess per-coupling sign identifiability by refitting under a sign-inverted orthant constraint
/// for coupling `k` and comparing the resulting $\Delta\chi^2 = (\text{SSE}_{\text{flip}} - \text{SSE}_{\text{best}}) / s^2$.
///
/// Global negation $J \to -J$ leaves every 1D spin-1/2 NMR lineshape invariant, so identifiable
/// couplings are classified as [`CouplingSignStatus::GaugeRelative`] (with global sign stated
/// explicitly as a convention) unless `fit_couplings == false`, while couplings whose sign inversion
/// degrades the fit by $\Delta\chi^2 < 4$ are marked [`CouplingSignStatus::Undetermined`].
fn assess_coupling_sign_identifiability(
    base_ctx: &FitContext<'_>,
    best: &EvaluatedCandidate,
    sse_best: f64,
    sst: f64,
    s_sq: f64,
) -> Result<(Vec<CouplingSignStatus>, Vec<f64>, String), MultipletError> {
    let n_coupl = best.system.couplings.len();
    if n_coupl == 0 {
        return Ok((Vec::new(), Vec::new(), "no couplings".to_string()));
    }
    if !base_ctx.config.fit_couplings {
        return Ok((
            vec![CouplingSignStatus::Undetermined; n_coupl],
            vec![0.0; n_coupl],
            "couplings held fixed during fit; signs not tested".to_string(),
        ));
    }
    if !base_ctx.config.assess_sign_identifiability {
        return Ok((
            vec![CouplingSignStatus::Undetermined; n_coupl],
            vec![0.0; n_coupl],
            "sign identifiability assessment disabled".to_string(),
        ));
    }

    let sse_floor = 1e-10 * sst.max(1e-12);
    let noise_var = s_sq.max(1e-18);
    let probe_iters = (base_ctx.config.max_iters / 2).clamp(20, 35);
    let mut statuses = Vec::with_capacity(n_coupl);
    let mut delta_chi2s = Vec::with_capacity(n_coupl);

    for k in 0..n_coupl {
        let j_opt = best.system.couplings[k].j_hz;
        if j_opt.abs() < 1e-3 {
            statuses.push(CouplingSignStatus::Undetermined);
            delta_chi2s.push(0.0);
            continue;
        }
        let mut probe_sys = best.system.clone();
        probe_sys.couplings[k].j_hz = -j_opt;

        let mut locks = vec![0i8; n_coupl];
        locks[k] = if probe_sys.couplings[k].j_hz >= 0.0 {
            1
        } else {
            -1
        };
        for (idx, c) in best.system.couplings.iter().enumerate() {
            if idx != k && c.j_hz.abs() >= 1e-3 {
                locks[idx] = if c.j_hz >= 0.0 { 1 } else { -1 };
            }
        }

        let probe_ctx = FitContext {
            sign_locks: Some(&locks),
            ..*base_ctx
        };
        let flip_run = run_lm_from_start(
            &probe_ctx,
            &probe_sys,
            best.lineshape.fwhm_hz,
            best.lineshape.gaussian_fraction,
            probe_iters,
        )?;
        let sse_flip = 2.0 * flip_run.best.cost;
        let delta_sse = (sse_flip - sse_best).max(0.0);
        let dchi2 = if delta_sse > sse_floor {
            delta_sse / noise_var
        } else {
            0.0
        };
        let status = if dchi2 >= 4.0 {
            CouplingSignStatus::GaugeRelative
        } else {
            CouplingSignStatus::Undetermined
        };
        statuses.push(status);
        delta_chi2s.push(dchi2);
    }

    let pos_ref = statuses
        .iter()
        .enumerate()
        .filter(|&(idx, &st)| {
            matches!(st, CouplingSignStatus::GaugeRelative) && best.system.couplings[idx].j_hz > 0.0
        })
        .max_by(|&(ia, _), &(ib, _)| {
            best.system.couplings[ia]
                .j_hz
                .abs()
                .total_cmp(&best.system.couplings[ib].j_hz.abs())
        })
        .map(|(idx, _)| idx);
    let any_ref = pos_ref.or_else(|| {
        statuses
            .iter()
            .enumerate()
            .filter(|&(_, &st)| matches!(st, CouplingSignStatus::GaugeRelative))
            .max_by(|&(ia, _), &(ib, _)| {
                best.system.couplings[ia]
                    .j_hz
                    .abs()
                    .total_cmp(&best.system.couplings[ib].j_hz.abs())
            })
            .map(|(idx, _)| idx)
    });

    let note = if let Some(ref_idx) = any_ref {
        let c = &best.system.couplings[ref_idx];
        let s1 = &best.system.spins[c.spin_i].label;
        let s2 = &best.system.spins[c.spin_j].label;
        let cmp = if c.j_hz >= 0.0 { "> 0" } else { "< 0" };
        format!("relative signs; global sign fixed so that {s1}-{s2} {cmp}")
    } else {
        "only |J| identifiable (coupling signs undetermined from 1D lineshape)".to_string()
    };

    Ok((statuses, delta_chi2s, note))
}
