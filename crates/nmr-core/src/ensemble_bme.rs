//! Clean-room Bayesian / Maximum-Entropy (`BME`) multi-conformer IDP ensemble reweighting
//! and forward-observable calculator (`<CS>`, `<PRE>`, `<RDC>`, `<3J>`, `<Rh>`) (`T34.4`,
//! `docs/specs/28-protein-cs-ensemble-and-planner.md`).
//!
//! # Clean-Room Provenance
//! - Bottaro, S., Bengtsen, T. & Lindorff-Larsen, K. (*Methods Mol. Biol.* **2020**, 2112, 219–240).
//! - Hummer, G. & Köfinger, J. (*J. Chem. Phys.* **2015**, 143, 243150).
//! - Kish, L. (*Survey Sampling*, Wiley **1965**) — effective sample size `N_eff` / `phi_eff`.
//! - Hansen, P. C. (*SIAM Rev.* **1992**, 34, 561–580) — L-curve elbow selection criterion.
//! - Kirkwood, J. G. & Riseman, J. (*J. Chem. Phys.* **1948**, 16, 565–573) — harmonic mean `<Rh>`.
//! - Vuister, G. W. & Bax, A. (*J. Am. Chem. Soc.* **1993**, 115, 7772–7777) — Karplus `3J(HN, HA)`.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Supported experimental observable modalities for ensemble reweighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BmeObservableKind {
    ChemicalShift,
    Pre,
    Rdc,
    JCoupling3,
    HydrodynamicRadius,
}

/// One experimental restraint with predicted values across all `N` ensemble conformers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeObservable {
    pub id: String,
    pub kind: BmeObservableKind,
    pub exp_value: f64,
    pub exp_sigma: f64,
    /// Per-conformer back-calculated values (`len == n_conformers`).
    pub conformer_preds: Vec<f64>,
}

/// Hyperparameters for `BME` / MaxEnt optimization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeConfig {
    /// Prior regularization scale `theta > 0` (`KL(w || w0) + (1 / (2 * theta)) * chi2`).
    pub theta: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for BmeConfig {
    fn default() -> Self {
        Self {
            theta: 1.0,
            max_iter: 400,
            tol: 1e-10,
        }
    }
}

/// Result of one `BME` ensemble reweighting solve at a single `theta`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeResult {
    pub theta: f64,
    pub weights: Vec<f64>,
    pub prior_weights: Vec<f64>,
    pub chi2_prior: f64,
    pub chi2_reweighted: f64,
    pub reduced_chi2_prior: f64,
    pub reduced_chi2_reweighted: f64,
    pub kl_divergence: f64,
    /// Kish effective fraction `phi_eff = (1 / sum(w_i^2)) / N` (`(0, 1]`).
    pub phi_eff: f64,
    pub lagrange_multipliers: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub backcalc_prior: Vec<f64>,
    pub backcalc_reweighted: Vec<f64>,
}

/// One point on an automated `theta` L-curve sweep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeLCurvePoint {
    pub theta: f64,
    pub chi2_reweighted: f64,
    pub kl_divergence: f64,
    pub phi_eff: f64,
}

/// Result of an automated `theta` L-curve scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeLCurveResult {
    pub points: Vec<BmeLCurvePoint>,
    pub selected_theta: f64,
    pub selected_result: BmeResult,
}

/// Result of K-fold held-out restraint cross-validation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BmeCvResult {
    pub folds: usize,
    pub theta: f64,
    pub train_chi2_reduced: f64,
    pub heldout_chi2_reduced_prior: f64,
    pub heldout_chi2_reduced_reweighted: f64,
    pub mean_phi_eff: f64,
}

const NEWTON_MAX_OBSERVABLES: usize = 64;
const LBFGS_HISTORY: usize = 10;
const ARMIJO_C1: f64 = 1e-4;
const MAX_LINE_SEARCH_STEPS: usize = 64;
const WEIGHT_SUM_TOL: f64 = 1e-6;

/// Vuister & Bax (1993) Karplus parameters for `3J(H^N, H^A)` (Hz).
const KARPLUS_A_HNHA: f64 = 6.51;
const KARPLUS_B_HNHA: f64 = -1.76;
const KARPLUS_C_HNHA: f64 = 1.60;

fn validate_config(config: &BmeConfig) -> Result<(), String> {
    if !config.theta.is_finite() || config.theta <= 0.0 {
        return Err(format!(
            "BME config theta must be finite and > 0, got {}",
            config.theta
        ));
    }
    if config.max_iter == 0 {
        return Err("BME config max_iter must be > 0".to_string());
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(format!(
            "BME config tol must be finite and > 0, got {}",
            config.tol
        ));
    }
    Ok(())
}

fn validate_observables(observables: &[BmeObservable]) -> Result<usize, String> {
    if observables.is_empty() {
        return Err("BME observables slice must not be empty".to_string());
    }
    let n_conformers = observables[0].conformer_preds.len();
    if n_conformers == 0 {
        return Err("BME observables must contain at least one conformer".to_string());
    }
    for (j, obs) in observables.iter().enumerate() {
        if !obs.exp_value.is_finite() {
            return Err(format!(
                "observable[{j}] ('{}') has non-finite exp_value {}",
                obs.id, obs.exp_value
            ));
        }
        if !obs.exp_sigma.is_finite() || obs.exp_sigma <= 0.0 {
            return Err(format!(
                "observable[{j}] ('{}') has invalid exp_sigma {} (must be finite and > 0)",
                obs.id, obs.exp_sigma
            ));
        }
        if obs.conformer_preds.len() != n_conformers {
            return Err(format!(
                "observable[{j}] ('{}') has {} conformer_preds, expected {n_conformers}",
                obs.id,
                obs.conformer_preds.len()
            ));
        }
        if let Some((i, &val)) = obs
            .conformer_preds
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(format!(
                "observable[{j}] ('{}') has non-finite conformer_preds[{i}] = {val}",
                obs.id
            ));
        }
    }
    Ok(n_conformers)
}

fn validate_and_normalize_prior(
    prior_weights: Option<&[f64]>,
    n_conformers: usize,
) -> Result<Vec<f64>, String> {
    match prior_weights {
        None => Ok(vec![1.0 / n_conformers as f64; n_conformers]),
        Some(raw) => {
            if raw.len() != n_conformers {
                return Err(format!(
                    "prior_weights length {} does not match n_conformers {n_conformers}",
                    raw.len()
                ));
            }
            let mut sum = 0.0_f64;
            for (i, &w) in raw.iter().enumerate() {
                if !w.is_finite() || w < 0.0 {
                    return Err(format!(
                        "prior_weights[{i}] = {w} must be finite and non-negative"
                    ));
                }
                sum += w;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(format!(
                    "prior_weights sum {sum} must be finite and strictly positive"
                ));
            }
            let inv = 1.0 / sum;
            Ok(raw.iter().map(|&w| w * inv).collect())
        }
    }
}

fn validate_normalized_weights(weights: &[f64], expected_len: usize) -> Result<(), String> {
    if weights.len() != expected_len {
        return Err(format!(
            "weights length {} does not match values length {expected_len}",
            weights.len()
        ));
    }
    let mut sum = 0.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(format!(
                "weights[{i}] = {w} must be finite and non-negative"
            ));
        }
        sum += w;
    }
    if (sum - 1.0).abs() > WEIGHT_SUM_TOL {
        return Err(format!(
            "weights must sum to 1.0 (within {WEIGHT_SUM_TOL}), got {sum}"
        ));
    }
    Ok(())
}

/// Dimensionless, centered dual problem:
/// `f_tilde[j, i] = (f[j, i] - y[j]) / sigma[j]`, `lam_tilde[j] = lam[j] * sigma[j]`.
///
/// Minimizing
/// `Gamma(lam_tilde) = ln(sum_i w0_i exp(-sum_j lam_tilde_j f_tilde_ji)) + (theta/2) ||lam_tilde||^2`
/// is strictly equivalent to minimizing the original dual objective
/// `ln(Z(lam)) + sum_j lam_j y_j + (theta/2) sum_j (lam_j sigma_j)^2`.
struct DualProblem {
    m: usize,
    n_active: usize,
    active_indices: Vec<usize>,
    log_w0: Vec<f64>,
    theta: f64,
    /// Row-major `m x n_active` dimensionless centered predictions.
    f_tilde: Vec<f64>,
    /// Original experimental standard deviations `sigma_j`.
    sigmas: Vec<f64>,
}

impl DualProblem {
    fn new(observables: &[BmeObservable], prior: &[f64], theta: f64) -> Self {
        let m = observables.len();
        let mut active_indices = Vec::new();
        let mut log_w0 = Vec::new();
        for (i, &w) in prior.iter().enumerate() {
            if w > 0.0 {
                active_indices.push(i);
                log_w0.push(w.ln());
            }
        }
        let n_active = active_indices.len();
        let mut f_tilde = Vec::with_capacity(m * n_active);
        let mut sigmas = Vec::with_capacity(m);
        for obs in observables {
            let inv_sigma = 1.0 / obs.exp_sigma;
            sigmas.push(obs.exp_sigma);
            for &i in &active_indices {
                f_tilde.push((obs.conformer_preds[i] - obs.exp_value) * inv_sigma);
            }
        }
        Self {
            m,
            n_active,
            active_indices,
            log_w0,
            theta,
            f_tilde,
            sigmas,
        }
    }

    /// Evaluate `Gamma(lam_tilde)`, stabilized weights `w`, log-weights `log_w`,
    /// mean dimensionless observables `<f_tilde>_w`, and gradient `grad = -<f_tilde>_w + theta * lam_tilde`.
    /// Returns `f64::INFINITY` on overflow/non-finite exponents so line search backtracks cleanly.
    fn eval(
        &self,
        lam_tilde: &[f64],
        exponents: &mut [f64],
        out_w: &mut [f64],
        out_log_w: &mut [f64],
        out_mean_f: &mut [f64],
        out_grad: &mut [f64],
    ) -> f64 {
        exponents.copy_from_slice(&self.log_w0);
        for (j, &lt) in lam_tilde.iter().enumerate() {
            if lt == 0.0 {
                continue;
            }
            let row = &self.f_tilde[j * self.n_active..(j + 1) * self.n_active];
            for (e, &fij) in exponents.iter_mut().zip(row.iter()) {
                *e -= lt * fij;
            }
        }

        let mut max_exp = f64::NEG_INFINITY;
        for &e in exponents.iter() {
            if !e.is_finite() {
                return f64::INFINITY;
            }
            if e > max_exp {
                max_exp = e;
            }
        }

        let mut sum_exp = 0.0_f64;
        for (w, &e) in out_w.iter_mut().zip(exponents.iter()) {
            let v = (e - max_exp).exp();
            *w = v;
            sum_exp += v;
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return f64::INFINITY;
        }

        let log_z = max_exp + sum_exp.ln();
        if !log_z.is_finite() {
            return f64::INFINITY;
        }

        let inv_sum = 1.0 / sum_exp;
        for ((w, lw), &e) in out_w
            .iter_mut()
            .zip(out_log_w.iter_mut())
            .zip(exponents.iter())
        {
            *w *= inv_sum;
            *lw = e - log_z;
        }

        let mut reg = 0.0_f64;
        for (j, (&lt, (mf, g))) in lam_tilde
            .iter()
            .zip(out_mean_f.iter_mut().zip(out_grad.iter_mut()))
            .enumerate()
        {
            let row = &self.f_tilde[j * self.n_active..(j + 1) * self.n_active];
            let mut mean = 0.0_f64;
            for (&w, &fij) in out_w.iter().zip(row.iter()) {
                mean += w * fij;
            }
            *mf = mean;
            *g = -mean + self.theta * lt;
            reg += lt * lt;
        }

        let obj = log_z + 0.5 * self.theta * reg;
        if obj.is_finite() {
            obj
        } else {
            f64::INFINITY
        }
    }

    /// Evaluate only the objective value `Gamma(lam_tilde)` (no gradient work) for fast line search.
    fn eval_obj_only(&self, lam_tilde: &[f64], exponents: &mut [f64]) -> f64 {
        exponents.copy_from_slice(&self.log_w0);
        for (j, &lt) in lam_tilde.iter().enumerate() {
            if lt == 0.0 {
                continue;
            }
            let row = &self.f_tilde[j * self.n_active..(j + 1) * self.n_active];
            for (e, &fij) in exponents.iter_mut().zip(row.iter()) {
                *e -= lt * fij;
            }
        }
        let mut max_exp = f64::NEG_INFINITY;
        for &e in exponents.iter() {
            if !e.is_finite() {
                return f64::INFINITY;
            }
            if e > max_exp {
                max_exp = e;
            }
        }
        let mut sum_exp = 0.0_f64;
        for &e in exponents.iter() {
            sum_exp += (e - max_exp).exp();
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return f64::INFINITY;
        }
        let log_z = max_exp + sum_exp.ln();
        let reg: f64 = lam_tilde.iter().map(|&lt| lt * lt).sum();
        let obj = log_z + 0.5 * self.theta * reg;
        if obj.is_finite() {
            obj
        } else {
            f64::INFINITY
        }
    }

    /// Compute the symmetric positive-definite Hessian `H_{jk} = Cov_w(f_tilde_j, f_tilde_k) + theta * delta_{jk}`
    /// (lower triangle populated).
    fn compute_hessian(&self, w: &[f64], mean_f: &[f64], out_h: &mut [f64]) {
        let m = self.m;
        let n = self.n_active;
        for j in 0..m {
            let row_j = &self.f_tilde[j * n..(j + 1) * n];
            let mj = mean_f[j];
            for k in 0..=j {
                let row_k = &self.f_tilde[k * n..(k + 1) * n];
                let mk = mean_f[k];
                let mut cov = 0.0_f64;
                for i in 0..n {
                    cov += w[i] * (row_j[i] - mj) * (row_k[i] - mk);
                }
                if j == k {
                    cov += self.theta;
                }
                out_h[j * m + k] = cov;
                out_h[k * m + j] = cov;
            }
        }
    }

    /// Check dual convergence against either:
    /// 1. scaled dual infinity-norm `grad_inf / (1.0 + grad_scale) <= tol`, or
    /// 2. relative dual objective change `|gamma_new - gamma_old| / (1.0 + |gamma_old|) <= tol * 1e-2`
    ///    while scaled gradient `<= tol.sqrt() * 1e-1`.
    ///
    /// Returns `(accepted, strict_stop)` where `strict_stop` additionally drives the unscaled
    /// gradient below `max(tol, tol * max_sigma * 1e-4)` whenever representable in `f64`.
    fn dual_converged(
        &self,
        grad_tilde: &[f64],
        mean_f: &[f64],
        lam_tilde: &[f64],
        gamma_prev: Option<f64>,
        gamma_curr: f64,
        tol: f64,
    ) -> (bool, bool) {
        let mut grad_inf = 0.0_f64;
        let mut grad_scale = 0.0_f64;
        let mut norm_unscaled_sq = 0.0_f64;
        for ((&gt, &mf), (&lt, &s)) in grad_tilde
            .iter()
            .zip(mean_f.iter())
            .zip(lam_tilde.iter().zip(self.sigmas.iter()))
        {
            grad_inf = grad_inf.max(gt.abs());
            grad_scale = grad_scale.max(mf.abs() + self.theta * lt.abs());
            let gu = gt * s;
            norm_unscaled_sq += gu * gu;
        }
        let scaled_grad = grad_inf / (1.0 + grad_scale);
        let grad_ok = scaled_grad <= tol;
        let obj_ok = match gamma_prev {
            Some(prev) if prev.is_finite() && gamma_curr.is_finite() => {
                let rel_obj = (gamma_curr - prev).abs() / (1.0 + prev.abs());
                rel_obj <= tol * 1e-2 && scaled_grad <= tol.sqrt() * 1e-1
            }
            _ => false,
        };
        let accepted = grad_ok || obj_ok;
        let max_sigma = self.sigmas.iter().copied().fold(1.0_f64, f64::max);
        // Tight target drives unscaled gradient below tol as well whenever representable in f64.
        let unscaled_target = tol.max(tol * max_sigma * 1e-4);
        let unscaled_ok = norm_unscaled_sq.sqrt() <= unscaled_target;
        (accepted, accepted && unscaled_ok)
    }

    fn avg_diagonal_hessian(&self, w: &[f64], mean_f: &[f64]) -> f64 {
        let n = self.n_active;
        let mut sum_diag = 0.0_f64;
        for (j, &mj) in mean_f.iter().enumerate() {
            let row = &self.f_tilde[j * n..(j + 1) * n];
            let mut var = 0.0_f64;
            for (&wi, &fij) in w.iter().zip(row.iter()) {
                let d = fij - mj;
                var += wi * d * d;
            }
            sum_diag += var + self.theta;
        }
        (sum_diag / self.m as f64).max(1e-12)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Pure-Rust Cholesky solve `A x = b` for symmetric positive-definite `n x n` matrix `A`.
/// Returns `false` if `A` is numerically non-SPD.
fn solve_cholesky_spd(
    n: usize,
    a: &[f64],
    l_buf: &mut [f64],
    b: &[f64],
    out_x: &mut [f64],
) -> bool {
    l_buf.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l_buf[i * n + k] * l_buf[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return false;
                }
                l_buf[i * n + j] = sum.sqrt();
            } else {
                l_buf[i * n + j] = sum / l_buf[j * n + j];
            }
        }
    }
    // Forward substitution: L y = b (reuse out_x for y).
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l_buf[i * n + k] * out_x[k];
        }
        out_x[i] = sum / l_buf[i * n + i];
    }
    // Backward substitution: L^T x = y.
    for i in (0..n).rev() {
        let mut sum = out_x[i];
        for k in (i + 1)..n {
            sum -= l_buf[k * n + i] * out_x[k];
        }
        let val = sum / l_buf[i * n + i];
        if !val.is_finite() {
            return false;
        }
        out_x[i] = val;
    }
    true
}

struct SolveOutput {
    lam_tilde: Vec<f64>,
    w_active: Vec<f64>,
    log_w_active: Vec<f64>,
    converged: bool,
    iterations: usize,
}

fn solve_newton(prob: &DualProblem, tol: f64, max_iter: usize) -> SolveOutput {
    let m = prob.m;
    let n = prob.n_active;
    let mut lam = vec![0.0_f64; m];
    let mut lam_trial = vec![0.0_f64; m];
    let mut dir = vec![0.0_f64; m];
    let mut neg_grad = vec![0.0_f64; m];
    let mut exponents = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut log_w = vec![0.0_f64; n];
    let mut mean_f = vec![0.0_f64; m];
    let mut grad = vec![0.0_f64; m];
    let mut hess = vec![0.0_f64; m * m];
    let mut hess_reg = vec![0.0_f64; m * m];
    let mut chol_buf = vec![0.0_f64; m * m];

    let mut obj = prob.eval(
        &lam,
        &mut exponents,
        &mut w,
        &mut log_w,
        &mut mean_f,
        &mut grad,
    );
    let (mut scaled_ok, mut full_ok) = prob.dual_converged(&grad, &mean_f, &lam, None, obj, tol);
    if full_ok {
        return SolveOutput {
            lam_tilde: lam,
            w_active: w,
            log_w_active: log_w,
            converged: true,
            iterations: 0,
        };
    }

    let mut iters = 0usize;
    let mut stalled = false;
    for iter in 0..max_iter {
        iters = iter + 1;
        let obj_prev = obj;
        prob.compute_hessian(&w, &mean_f, &mut hess);
        for (ng, &g) in neg_grad.iter_mut().zip(grad.iter()) {
            *ng = -g;
        }

        // Factorize H + mu * I (start with exact Newton, escalate LM damping if needed).
        let diag_scale = (0..m).map(|j| hess[j * m + j]).sum::<f64>() / m as f64;
        let mut factored = solve_cholesky_spd(m, &hess, &mut chol_buf, &neg_grad, &mut dir);
        if !factored {
            let mut mu = (1e-10 * diag_scale.max(1.0)).max(1e-14);
            for _ in 0..20 {
                hess_reg.copy_from_slice(&hess);
                for j in 0..m {
                    hess_reg[j * m + j] += mu;
                }
                if solve_cholesky_spd(m, &hess_reg, &mut chol_buf, &neg_grad, &mut dir) {
                    factored = true;
                    break;
                }
                mu *= 10.0;
            }
        }
        if !factored || dot(&grad, &dir) >= 0.0 {
            dir.copy_from_slice(&neg_grad);
        }

        let slope = dot(&grad, &dir);
        if !slope.is_finite() || slope >= 0.0 {
            stalled = true;
            break;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..MAX_LINE_SEARCH_STEPS {
            for ((lt, &l), &d) in lam_trial.iter_mut().zip(lam.iter()).zip(dir.iter()) {
                *lt = l + alpha * d;
            }
            let trial_obj = prob.eval_obj_only(&lam_trial, &mut exponents);
            if trial_obj.is_finite() && trial_obj <= obj + ARMIJO_C1 * alpha * slope {
                lam.copy_from_slice(&lam_trial);
                obj = prob.eval(
                    &lam,
                    &mut exponents,
                    &mut w,
                    &mut log_w,
                    &mut mean_f,
                    &mut grad,
                );
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }

        let conv =
            prob.dual_converged(&grad, &mean_f, &lam, accepted.then_some(obj_prev), obj, tol);
        scaled_ok = conv.0;
        full_ok = conv.1;
        if full_ok {
            break;
        }
        if !accepted {
            stalled = true;
            break;
        }
    }

    if !full_ok && stalled && !scaled_ok && iters < max_iter {
        let fallback = solve_lbfgs_from(prob, lam, tol, max_iter - iters);
        return SolveOutput {
            lam_tilde: fallback.lam_tilde,
            w_active: fallback.w_active,
            log_w_active: fallback.log_w_active,
            converged: fallback.converged,
            iterations: iters + fallback.iterations,
        };
    }

    SolveOutput {
        lam_tilde: lam,
        w_active: w,
        log_w_active: log_w,
        converged: scaled_ok,
        iterations: iters,
    }
}

fn solve_lbfgs_from(
    prob: &DualProblem,
    init_lam: Vec<f64>,
    tol: f64,
    max_iter: usize,
) -> SolveOutput {
    let m = prob.m;
    let n = prob.n_active;
    let mut lam = init_lam;
    let mut lam_next = vec![0.0_f64; m];
    let mut grad = vec![0.0_f64; m];
    let mut grad_next = vec![0.0_f64; m];
    let mut dir = vec![0.0_f64; m];
    let mut q = vec![0.0_f64; m];
    let mut s_vec = vec![0.0_f64; m];
    let mut y_vec = vec![0.0_f64; m];
    let mut exponents = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut log_w = vec![0.0_f64; n];
    let mut mean_f = vec![0.0_f64; m];
    let mut w_next = vec![0.0_f64; n];
    let mut log_w_next = vec![0.0_f64; n];
    let mut mean_f_next = vec![0.0_f64; m];

    let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(LBFGS_HISTORY);
    let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(LBFGS_HISTORY);
    let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(LBFGS_HISTORY);
    let mut alphas = [0.0_f64; LBFGS_HISTORY];

    let mut obj = prob.eval(
        &lam,
        &mut exponents,
        &mut w,
        &mut log_w,
        &mut mean_f,
        &mut grad,
    );
    let (mut scaled_ok, full_ok) = prob.dual_converged(&grad, &mean_f, &lam, None, obj, tol);
    if full_ok {
        return SolveOutput {
            lam_tilde: lam,
            w_active: w,
            log_w_active: log_w,
            converged: true,
            iterations: 0,
        };
    }

    let mut gamma = 1.0 / prob.avg_diagonal_hessian(&w, &mean_f);
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;

        // L-BFGS two-loop recursion to obtain search direction d = -H_k g_k.
        q.copy_from_slice(&grad);
        let k_len = s_hist.len();
        for idx in (0..k_len).rev() {
            let a = rho_hist[idx] * dot(&s_hist[idx], &q);
            alphas[idx] = a;
            for (qi, &yi) in q.iter_mut().zip(y_hist[idx].iter()) {
                *qi -= a * yi;
            }
        }
        for (di, &qi) in dir.iter_mut().zip(q.iter()) {
            *di = gamma * qi;
        }
        for idx in 0..k_len {
            let beta = rho_hist[idx] * dot(&y_hist[idx], &dir);
            let coeff = alphas[idx] - beta;
            for (di, &si) in dir.iter_mut().zip(s_hist[idx].iter()) {
                *di += si * coeff;
            }
        }
        for di in dir.iter_mut() {
            *di = -*di;
        }

        let mut slope = dot(&grad, &dir);
        if !slope.is_finite() || slope >= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let scale = 1.0 / prob.avg_diagonal_hessian(&w, &mean_f);
            for (di, &gi) in dir.iter_mut().zip(grad.iter()) {
                *di = -gi * scale;
            }
            slope = dot(&grad, &dir);
            if !slope.is_finite() || slope >= 0.0 {
                break;
            }
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut obj_next = obj;
        for _ in 0..MAX_LINE_SEARCH_STEPS {
            for ((ln, &l), &d) in lam_next.iter_mut().zip(lam.iter()).zip(dir.iter()) {
                *ln = l + step * d;
            }
            let trial_obj = prob.eval_obj_only(&lam_next, &mut exponents);
            if trial_obj.is_finite() && trial_obj <= obj + ARMIJO_C1 * step * slope {
                obj_next = prob.eval(
                    &lam_next,
                    &mut exponents,
                    &mut w_next,
                    &mut log_w_next,
                    &mut mean_f_next,
                    &mut grad_next,
                );
                accepted = obj_next.is_finite();
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            // Reset curvature history once and retry steepest descent step before giving up.
            if !s_hist.is_empty() {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                gamma = 1.0 / prob.avg_diagonal_hessian(&w, &mean_f);
                continue;
            }
            break;
        }

        for ((sv, &ln), &l) in s_vec.iter_mut().zip(lam_next.iter()).zip(lam.iter()) {
            *sv = ln - l;
        }
        for ((yv, &gn), &g) in y_vec.iter_mut().zip(grad_next.iter()).zip(grad.iter()) {
            *yv = gn - g;
        }
        let sy = dot(&s_vec, &y_vec);
        let yy = dot(&y_vec, &y_vec);
        let sn = l2_norm(&s_vec);
        let yn = yy.sqrt();
        if sy.is_finite() && yy.is_finite() && sy > 1e-14 * sn * yn && yy > 0.0 {
            if s_hist.len() == LBFGS_HISTORY {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
            s_hist.push_back(s_vec.clone());
            y_hist.push_back(y_vec.clone());
            rho_hist.push_back(1.0 / sy);
            gamma = sy / yy;
        }

        let obj_prev = obj;
        lam.copy_from_slice(&lam_next);
        grad.copy_from_slice(&grad_next);
        w.copy_from_slice(&w_next);
        log_w.copy_from_slice(&log_w_next);
        mean_f.copy_from_slice(&mean_f_next);
        obj = obj_next;

        let conv = prob.dual_converged(&grad, &mean_f, &lam, Some(obj_prev), obj, tol);
        scaled_ok = conv.0;
        if conv.1 {
            break;
        }
    }

    SolveOutput {
        lam_tilde: lam,
        w_active: w,
        log_w_active: log_w,
        converged: scaled_ok,
        iterations: iters,
    }
}

fn backcalc_and_chi2(observables: &[BmeObservable], weights: &[f64]) -> (Vec<f64>, f64) {
    let mut backcalc = Vec::with_capacity(observables.len());
    let mut chi2 = 0.0_f64;
    for obs in observables {
        let pred: f64 = weights
            .iter()
            .zip(obs.conformer_preds.iter())
            .map(|(&w, &f)| w * f)
            .sum();
        let residual = (pred - obs.exp_value) / obs.exp_sigma;
        chi2 += residual * residual;
        backcalc.push(pred);
    }
    (backcalc, chi2)
}

/// Compute `BME` / MaxEnt optimal conformer weights minimizing `KL(w || w0) + (1 / (2*theta)) chi2`.
pub fn run_bme_reweighting(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    config: &BmeConfig,
) -> Result<BmeResult, String> {
    validate_config(config)?;
    let n_conformers = validate_observables(observables)?;
    let prior = validate_and_normalize_prior(prior_weights, n_conformers)?;
    let m = observables.len();

    let (backcalc_prior, chi2_prior) = backcalc_and_chi2(observables, &prior);
    let reduced_chi2_prior = chi2_prior / m as f64;

    let prob = DualProblem::new(observables, &prior, config.theta);
    let solve = if prob.n_active == 1 {
        SolveOutput {
            lam_tilde: vec![0.0_f64; m],
            w_active: vec![1.0_f64],
            log_w_active: vec![0.0_f64],
            converged: true,
            iterations: 0,
        }
    } else if m <= NEWTON_MAX_OBSERVABLES {
        solve_newton(&prob, config.tol, config.max_iter)
    } else {
        solve_lbfgs_from(&prob, vec![0.0_f64; m], config.tol, config.max_iter)
    };

    // Expand active weights back to full conformer vector and enforce exact normalization.
    let mut weights = vec![0.0_f64; n_conformers];
    let mut w_sum = 0.0_f64;
    for (&idx, &wa) in prob.active_indices.iter().zip(solve.w_active.iter()) {
        let clamped = wa.max(0.0);
        weights[idx] = clamped;
        w_sum += clamped;
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err("BME optimization produced degenerate non-normalizable weights".to_string());
    }
    let inv_w_sum = 1.0 / w_sum;
    for w in &mut weights {
        *w *= inv_w_sum;
    }

    // Compute exact KL divergence directly from log-weights to avoid cancellation near w = w0.
    let mut kl_divergence = 0.0_f64;
    for ((&wa, &lwa), &lw0) in solve
        .w_active
        .iter()
        .zip(solve.log_w_active.iter())
        .zip(prob.log_w0.iter())
    {
        if wa > 0.0 {
            kl_divergence += (wa * inv_w_sum) * (lwa - lw0);
        }
    }
    if !kl_divergence.is_finite() {
        return Err("BME optimization produced non-finite KL divergence".to_string());
    }
    kl_divergence = kl_divergence.max(0.0);

    // Kish effective fraction: phi_eff = (1 / sum(w_i^2)) / N in (0, 1].
    let sum_w2: f64 = weights.iter().map(|&w| w * w).sum();
    let phi_eff = (1.0 / (sum_w2 * n_conformers as f64)).clamp(f64::MIN_POSITIVE, 1.0);

    let lagrange_multipliers: Vec<f64> = solve
        .lam_tilde
        .iter()
        .zip(prob.sigmas.iter())
        .map(|(&lt, &s)| lt / s)
        .collect();

    let (backcalc_reweighted, chi2_reweighted) = backcalc_and_chi2(observables, &weights);
    let reduced_chi2_reweighted = chi2_reweighted / m as f64;

    Ok(BmeResult {
        theta: config.theta,
        weights,
        prior_weights: prior,
        chi2_prior,
        chi2_reweighted,
        reduced_chi2_prior,
        reduced_chi2_reweighted,
        kl_divergence,
        phi_eff,
        lagrange_multipliers,
        converged: solve.converged,
        iterations: solve.iterations,
        backcalc_prior,
        backcalc_reweighted,
    })
}

/// Sweep `theta_grid` and pick the L-curve elbow balancing `phi_eff` and `chi2`.
pub fn select_bme_theta_lcurve(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    theta_grid: &[f64],
    base_config: &BmeConfig,
) -> Result<BmeLCurveResult, String> {
    if theta_grid.is_empty() {
        return Err("theta_grid must not be empty".to_string());
    }
    for (i, &t) in theta_grid.iter().enumerate() {
        if !t.is_finite() || t <= 0.0 {
            return Err(format!(
                "theta_grid[{i}] = {t} must be finite and strictly positive"
            ));
        }
    }

    let mut sorted_thetas = theta_grid.to_vec();
    sorted_thetas.sort_by(f64::total_cmp);

    let mut points = Vec::with_capacity(sorted_thetas.len());
    let mut results = Vec::with_capacity(sorted_thetas.len());
    for &theta in &sorted_thetas {
        let cfg = BmeConfig {
            theta,
            max_iter: base_config.max_iter,
            tol: base_config.tol,
        };
        let res = run_bme_reweighting(observables, prior_weights, &cfg)?;
        points.push(BmeLCurvePoint {
            theta,
            chi2_reweighted: res.chi2_reweighted,
            kl_divergence: res.kl_divergence,
            phi_eff: res.phi_eff,
        });
        results.push(res);
    }

    let selected_idx = pick_lcurve_elbow(&points);
    let selected_theta = points[selected_idx].theta;
    let selected_result = results.swap_remove(selected_idx);

    Ok(BmeLCurveResult {
        points,
        selected_theta,
        selected_result,
    })
}

/// Pick the L-curve elbow index using maximum signed perpendicular distance to the chord
/// in the normalized `(kl_divergence, chi2_reweighted)` plane, with clean degenerate fallbacks.
fn pick_lcurve_elbow(points: &[BmeLCurvePoint]) -> usize {
    let n = points.len();
    if n <= 1 {
        return 0;
    }
    if n == 2 {
        return if points[1].chi2_reweighted <= points[0].chi2_reweighted * 1.05 {
            1
        } else {
            0
        };
    }

    let mut kl_min = f64::INFINITY;
    let mut kl_max = f64::NEG_INFINITY;
    let mut c2_min = f64::INFINITY;
    let mut c2_max = f64::NEG_INFINITY;
    for p in points {
        kl_min = kl_min.min(p.kl_divergence);
        kl_max = kl_max.max(p.kl_divergence);
        c2_min = c2_min.min(p.chi2_reweighted);
        c2_max = c2_max.max(p.chi2_reweighted);
    }

    let kl_span = kl_max - kl_min;
    let c2_span = c2_max - c2_min;
    // Degenerate flat curve (e.g. prior already fits data): prefer highest theta (highest phi_eff).
    if kl_span < 1e-12 || c2_span < 1e-12 {
        return n - 1;
    }

    let x0 = (points[0].kl_divergence - kl_min) / kl_span;
    let y0 = (points[0].chi2_reweighted - c2_min) / c2_span;
    let x1 = (points[n - 1].kl_divergence - kl_min) / kl_span;
    let y1 = (points[n - 1].chi2_reweighted - c2_min) / c2_span;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let chord_len = vx.hypot(vy);
    if chord_len < 1e-12 {
        return n / 2;
    }

    let mut best_signed_idx = 0usize;
    let mut best_signed = f64::NEG_INFINITY;
    let mut best_abs_idx = 0usize;
    let mut best_abs = -1.0_f64;

    for (idx, p) in points.iter().enumerate().take(n - 1).skip(1) {
        let x = (p.kl_divergence - kl_min) / kl_span;
        let y = (p.chi2_reweighted - c2_min) / c2_span;
        let signed = (vx * (y - y0) - vy * (x - x0)) / chord_len;
        if signed > best_signed {
            best_signed = signed;
            best_signed_idx = idx;
        }
        let abs_d = signed.abs();
        if abs_d > best_abs {
            best_abs = abs_d;
            best_abs_idx = idx;
        }
    }

    if best_signed > 0.0 {
        best_signed_idx
    } else if best_abs > 1e-12 {
        best_abs_idx
    } else {
        n / 2
    }
}

/// Evaluate held-out restraint cross-validation across `k_folds`.
pub fn cross_validate_bme(
    observables: &[BmeObservable],
    prior_weights: Option<&[f64]>,
    k_folds: usize,
    config: &BmeConfig,
) -> Result<BmeCvResult, String> {
    validate_config(config)?;
    let n_conformers = validate_observables(observables)?;
    let _ = validate_and_normalize_prior(prior_weights, n_conformers)?;
    if k_folds < 2 {
        return Err(format!("k_folds must be >= 2, got {k_folds}"));
    }
    if k_folds > observables.len() {
        return Err(format!(
            "k_folds ({k_folds}) must not exceed observables count ({})",
            observables.len()
        ));
    }

    let mut sum_train_rchi2 = 0.0_f64;
    let mut sum_val_rchi2_prior = 0.0_f64;
    let mut sum_val_rchi2_rew = 0.0_f64;
    let mut sum_phi_eff = 0.0_f64;

    for fold in 0..k_folds {
        let mut train = Vec::with_capacity(observables.len());
        let mut val = Vec::new();
        for (j, obs) in observables.iter().enumerate() {
            if j % k_folds == fold {
                val.push(obs);
            } else {
                train.push(obs.clone());
            }
        }

        let res = run_bme_reweighting(&train, prior_weights, config)?;
        sum_train_rchi2 += res.reduced_chi2_reweighted;
        sum_phi_eff += res.phi_eff;

        let mut val_chi2_prior = 0.0_f64;
        let mut val_chi2_rew = 0.0_f64;
        for obs in &val {
            let p_prior: f64 = res
                .prior_weights
                .iter()
                .zip(obs.conformer_preds.iter())
                .map(|(&w, &f)| w * f)
                .sum();
            let p_rew: f64 = res
                .weights
                .iter()
                .zip(obs.conformer_preds.iter())
                .map(|(&w, &f)| w * f)
                .sum();
            let r_prior = (p_prior - obs.exp_value) / obs.exp_sigma;
            let r_rew = (p_rew - obs.exp_value) / obs.exp_sigma;
            val_chi2_prior += r_prior * r_prior;
            val_chi2_rew += r_rew * r_rew;
        }
        let inv_n_val = 1.0 / val.len() as f64;
        sum_val_rchi2_prior += val_chi2_prior * inv_n_val;
        sum_val_rchi2_rew += val_chi2_rew * inv_n_val;
    }

    let inv_k = 1.0 / k_folds as f64;
    Ok(BmeCvResult {
        folds: k_folds,
        theta: config.theta,
        train_chi2_reduced: sum_train_rchi2 * inv_k,
        heldout_chi2_reduced_prior: sum_val_rchi2_prior * inv_k,
        heldout_chi2_reduced_reweighted: sum_val_rchi2_rew * inv_k,
        mean_phi_eff: sum_phi_eff * inv_k,
    })
}

/// Compute ensemble hydrodynamic radius `<Rh>` (Å) from conformer radii via
/// Kirkwood–Riseman harmonic averaging: `1 / sum(w_i / Rh_i)`.
pub fn ensemble_hydrodynamic_radius(
    conformer_rh_ang: &[f64],
    weights: &[f64],
) -> Result<f64, String> {
    if conformer_rh_ang.is_empty() {
        return Err("conformer_rh_ang must not be empty".to_string());
    }
    validate_normalized_weights(weights, conformer_rh_ang.len())?;
    let mut inv_rh_sum = 0.0_f64;
    for (i, (&rh, &w)) in conformer_rh_ang.iter().zip(weights.iter()).enumerate() {
        if !rh.is_finite() || rh <= 0.0 {
            return Err(format!(
                "conformer_rh_ang[{i}] = {rh} must be finite and strictly positive"
            ));
        }
        inv_rh_sum += w / rh;
    }
    if !inv_rh_sum.is_finite() || inv_rh_sum <= 0.0 {
        return Err("harmonic average denominator must be finite and positive".to_string());
    }
    Ok(1.0 / inv_rh_sum)
}

/// Compute ensemble Karplus `3J(H^N, H^A)` (Hz) from per-conformer backbone `phi` angles (radians)
/// using Vuister & Bax (1993) parameters (`A = 6.51`, `B = -1.76`, `C = 1.60`, `theta = phi - PI/3`).
pub fn ensemble_karplus_3j_hnha(conformer_phi_rad: &[f64], weights: &[f64]) -> Result<f64, String> {
    if conformer_phi_rad.is_empty() {
        return Err("conformer_phi_rad must not be empty".to_string());
    }
    validate_normalized_weights(weights, conformer_phi_rad.len())?;
    let offset = PI / 3.0;
    let mut avg_j = 0.0_f64;
    for (i, (&phi, &w)) in conformer_phi_rad.iter().zip(weights.iter()).enumerate() {
        if !phi.is_finite() {
            return Err(format!("conformer_phi_rad[{i}] = {phi} must be finite"));
        }
        let cos_t = (phi - offset).cos();
        let j_val = KARPLUS_A_HNHA * cos_t * cos_t + KARPLUS_B_HNHA * cos_t + KARPLUS_C_HNHA;
        avg_j += w * j_val;
    }
    Ok(avg_j)
}
