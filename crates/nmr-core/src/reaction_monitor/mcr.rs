//! Pure-Rust SVD rank estimation and clean-room `MCR-ALS` curve resolution (`T33.3`).
//!
//! # Clean-Room Provenance
//! - Malinowski, E. R. "Theory of error in factor analysis", *Anal. Chem.* **1977**, 49, 606–612
//!   (Real Error `RE` and Factor Indicator Function `IND`).
//! - Windig, W. & Guilment, J. "Interactive self-modeling mixture analysis", *Anal. Chem.*
//!   **1991**, 63, 1425–1432 (purest-variable / successive-projection initialization).
//! - Tauler, R. "Multivariate curve resolution applied to second order data", *Chemom. Intell.
//!   Lab. Syst.* **1995**, 30, 133–146 (`MCR-ALS` with non-negativity, unimodality, and closure).
//! - Lawson, C. L. & Hanson, R. J. *Solving Least Squares Problems*, Prentice-Hall **1974**
//!   (via [`crate::dosy::solve_nnls_lawson_hanson`]).

use crate::dosy::solve_nnls_lawson_hanson;

use super::{McrAlsConfig, McrAlsResult, ReactionSeries, SvdRankEstimate};

/// Estimate the chemical rank of a reaction spectral matrix (`n_timepoints x n_ppm`) via SVD & Malinowski `IND`.
pub fn estimate_svd_rank(matrix: &[Vec<f64>]) -> Result<SvdRankEstimate, String> {
    let (m, n) = validate_matrix(matrix)?;
    let singular_values = compute_singular_values(matrix, m, n)?;
    Ok(build_rank_estimate(singular_values, m, n))
}

/// Run clean-room `MCR-ALS` on a [`ReactionSeries`] (with optional `(lo_ppm, hi_ppm)` sub-window).
pub fn run_mcr_als(
    series: &ReactionSeries,
    window_ppm: Option<(f64, f64)>,
    config: &McrAlsConfig,
) -> Result<McrAlsResult, String> {
    if series.points.is_empty() {
        return Err("MCR-ALS requires a non-empty ReactionSeries".to_string());
    }
    if config.rank == 0 {
        return Err("MCR-ALS rank must be >= 1".to_string());
    }
    if config.max_iter == 0 {
        return Err("MCR-ALS max_iter must be >= 1".to_string());
    }
    if !config.tol_lof_pct.is_finite() || config.tol_lof_pct < 0.0 {
        return Err("MCR-ALS tol_lof_pct must be finite and >= 0".to_string());
    }
    if let Some(ct) = config.closure_total {
        if !ct.is_finite() || ct <= 0.0 {
            return Err("MCR-ALS closure_total must be finite and > 0".to_string());
        }
    }

    let first_len = series.points[0].spectrum.real.len();
    if first_len == 0 {
        return Err("MCR-ALS input spectra are empty".to_string());
    }
    for (idx, pt) in series.points.iter().enumerate() {
        if pt.spectrum.real.len() != first_len {
            return Err(format!(
                "MCR-ALS grid length mismatch at timepoint {idx}: expected {first_len}, got {}",
                pt.spectrum.real.len()
            ));
        }
        if !pt.time_s.is_finite() {
            return Err(format!("MCR-ALS non-finite time_s at timepoint {idx}"));
        }
    }

    let col_indices = select_window_indices(&series.points[0].spectrum.axis, window_ppm)?;
    let n_rows = series.points.len();
    let n_cols = col_indices.len();
    let r = config.rank;

    if r > n_rows || r > n_cols {
        return Err(format!(
            "MCR-ALS rank {r} exceeds spectral matrix dimensions ({n_rows} x {n_cols})"
        ));
    }

    let mut data = Vec::with_capacity(n_rows);
    let mut d_sq = 0.0_f64;
    for (ti, pt) in series.points.iter().enumerate() {
        let mut row = Vec::with_capacity(n_cols);
        for &ci in &col_indices {
            let v = pt.spectrum.real[ci];
            if !v.is_finite() {
                return Err(format!(
                    "MCR-ALS non-finite spectral intensity at timepoint {ti}, bin {ci}"
                ));
            }
            d_sq += v * v;
            row.push(v);
        }
        data.push(row);
    }

    let d_norm = d_sq.sqrt();
    if d_norm == 0.0 || !d_norm.is_finite() {
        return Err("MCR-ALS spectral matrix has zero or non-finite Frobenius norm".to_string());
    }

    let mut warnings = Vec::new();
    let svd_est = estimate_svd_rank(&data)?;
    if svd_est.suggested_rank != r {
        warnings.push(format!(
            "Configured rank ({r}) differs from Malinowski IND suggested rank ({})",
            svd_est.suggested_rank
        ));
    }

    // Work on a scaled copy of D for numerical conditioning across arbitrary spectrometer scales.
    let inv_norm = 1.0 / d_norm;
    let d_scaled: Vec<Vec<f64>> = data
        .iter()
        .map(|row| row.iter().map(|&v| v * inv_norm).collect())
        .collect();

    // Initialize C (n_rows x r) deterministically via purest-variable successive projection.
    let mut c_mat = init_concentration_spa(&d_scaled, r, config.non_negative_conc);
    if config.unimodal_conc {
        enforce_unimodality(&mut c_mat, config.non_negative_conc);
    }
    if let Some(ct) = config.closure_total {
        enforce_closure(&mut c_mat, ct);
    }

    let mut s_mat = vec![vec![0.0; n_cols]; r];
    let mut prev_lof = f64::INFINITY;
    let mut lof_pct = f64::INFINITY;
    let mut r_squared = 0.0_f64;
    let mut iterations = 0usize;
    let mut converged = false;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        // Step 1: update S (r x n_cols) minimizing ||D_s - C S||_F^2.
        update_spectra(&d_scaled, &c_mat, &mut s_mat, config.non_negative_spec)?;

        // When closure is inactive, keep S rows unit-norm during ALS to prevent scale drift.
        if config.closure_total.is_none() {
            normalize_rows_l2(&mut s_mat);
        }

        // Step 2: update C (n_rows x r) minimizing ||D_s - C S||_F^2.
        update_concentrations(&d_scaled, &s_mat, &mut c_mat, config.non_negative_conc)?;

        // Step 3: apply optional unimodality projection on each concentration column.
        if config.unimodal_conc {
            enforce_unimodality(&mut c_mat, config.non_negative_conc);
        }

        // Step 4: apply optional closure constraint on each concentration row.
        if let Some(ct) = config.closure_total {
            enforce_closure(&mut c_mat, ct);
            // Re-solve S once against the closed C so S carries the consistent scale factor.
            update_spectra(&d_scaled, &c_mat, &mut s_mat, config.non_negative_spec)?;
        }

        let res_sq = compute_residual_sq(&d_scaled, &c_mat, &s_mat);
        lof_pct = 100.0 * res_sq.sqrt();
        r_squared = 1.0 - res_sq;

        if iter >= 1 && (prev_lof - lof_pct).abs() <= config.tol_lof_pct {
            converged = true;
            break;
        }
        prev_lof = lof_pct;
    }

    if !converged {
        warnings.push(format!(
            "MCR-ALS did not converge within {} iterations (final LOF = {lof_pct:.4}%)",
            config.max_iter
        ));
    }

    // Rescale back to the original spectral magnitude.
    // With closure active, keep C summing to closure_total and place d_norm on S.
    // Without closure, keep S rows unit-norm and place d_norm on C.
    if config.closure_total.is_some() {
        for row in &mut s_mat {
            for v in row {
                *v *= d_norm;
            }
        }
    } else {
        for row in &mut c_mat {
            for v in row {
                *v *= d_norm;
            }
        }
        // Ensure exact unit L2 norm on spectral rows, transferring any residual norm to C.
        for (k, s_row) in s_mat.iter_mut().enumerate() {
            let norm = s_row.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-15 {
                let inv = 1.0 / norm;
                for v in s_row {
                    *v *= inv;
                }
                for c_row in &mut c_mat {
                    c_row[k] *= norm;
                }
            }
        }
    }

    // Deterministically order resolved components by ascending time-weighted centroid.
    let times: Vec<f64> = series.points.iter().map(|p| p.time_s).collect();
    reorder_components_by_centroid(&mut c_mat, &mut s_mat, &times);

    Ok(McrAlsResult {
        rank: r,
        singular_values: svd_est.singular_values,
        ind_values: svd_est.malinowski_ind,
        concentration_profiles: c_mat,
        spectral_profiles: s_mat,
        lof_pct,
        r_squared,
        iterations,
        converged,
        warnings,
    })
}

// ============================================================================
// Matrix Validation & Windowing
// ============================================================================

fn validate_matrix(matrix: &[Vec<f64>]) -> Result<(usize, usize), String> {
    let m = matrix.len();
    if m == 0 {
        return Err("Input matrix must have at least one row".to_string());
    }
    let n = matrix[0].len();
    if n == 0 {
        return Err("Input matrix must have at least one column".to_string());
    }
    for (i, row) in matrix.iter().enumerate() {
        if row.len() != n {
            return Err(format!(
                "Ragged matrix row {i}: expected {n} columns, got {}",
                row.len()
            ));
        }
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("Non-finite matrix entry at ({i}, {j})"));
            }
        }
    }
    Ok((m, n))
}

fn select_window_indices(
    axis: &crate::spectrum::AxisPpm,
    window_ppm: Option<(f64, f64)>,
) -> Result<Vec<usize>, String> {
    let Some((a, b)) = window_ppm else {
        return Ok((0..axis.size).collect());
    };
    if !a.is_finite() || !b.is_finite() {
        return Err("MCR-ALS window_ppm bounds must be finite".to_string());
    }
    let lo = a.min(b);
    let hi = a.max(b);
    let indices: Vec<usize> = (0..axis.size)
        .filter(|&i| {
            let ppm = axis.index_to_ppm(i as f64);
            ppm >= lo && ppm <= hi
        })
        .collect();
    if indices.is_empty() {
        return Err(format!(
            "MCR-ALS window [{lo:.4}, {hi:.4}] ppm contains no spectral points"
        ));
    }
    Ok(indices)
}

// ============================================================================
// Pure-Rust SVD (One-Sided Jacobi + Large-Matrix Gram Jacobi Fallback)
// ============================================================================

fn compute_singular_values(matrix: &[Vec<f64>], m: usize, n: usize) -> Result<Vec<f64>, String> {
    let max_abs = matrix
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let p = m.min(n);
    if max_abs == 0.0 {
        return Ok(vec![0.0; p]);
    }
    let inv_scale = 1.0 / max_abs;

    // Orient working matrix `w` as `p x q` where `p = min(m, n)` and `q = max(m, n)`.
    let mut w: Vec<Vec<f64>> = if m <= n {
        matrix
            .iter()
            .map(|row| row.iter().map(|&v| v * inv_scale).collect())
            .collect()
    } else {
        let mut wt = vec![vec![0.0; m]; n];
        for (i, row) in matrix.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                wt[j][i] = v * inv_scale;
            }
        }
        wt
    };

    let q = m.max(n);
    let mut sv = if p == 1 {
        let norm = w[0].iter().map(|&v| v * v).sum::<f64>().sqrt();
        vec![norm * max_abs]
    } else if p <= 64 {
        // One-sided Jacobi on rows of `w` preserves full precision on small singular values.
        one_sided_jacobi_row_sv(&mut w, p, q)
            .into_iter()
            .map(|s| s * max_abs)
            .collect()
    } else {
        // Symmetric Jacobi on the smaller Gram matrix W W^T (p x p) for very large matrices.
        let mut gram = vec![vec![0.0; p]; p];
        for i in 0..p {
            for j in i..p {
                let dot: f64 = w[i]
                    .iter()
                    .zip(w[j].iter())
                    .take(q)
                    .map(|(&a, &b)| a * b)
                    .sum();
                gram[i][j] = dot;
                gram[j][i] = dot;
            }
        }
        symmetric_jacobi_eigenvalues(&mut gram, p)
            .into_iter()
            .map(|lam| lam.max(0.0).sqrt() * max_abs)
            .collect()
    };

    sv.sort_by(|a, b| b.total_cmp(a));
    Ok(sv)
}

fn one_sided_jacobi_row_sv(w: &mut [Vec<f64>], p: usize, q: usize) -> Vec<f64> {
    let max_sweeps = 60usize;
    let eps = 1e-13_f64;

    for _sweep in 0..max_sweeps {
        let mut converged = true;
        for i in 0..p {
            for j in (i + 1)..p {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for (&wi, &wj) in w[i].iter().zip(w[j].iter()).take(q) {
                    alpha += wi * wi;
                    beta += wj * wj;
                    gamma += wi * wj;
                }
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                if gamma.abs() <= eps * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                let (left, right) = w.split_at_mut(j);
                let row_i = &mut left[i];
                let row_j = &mut right[0];
                for (wi_ref, wj_ref) in row_i.iter_mut().zip(row_j.iter_mut()).take(q) {
                    let wi = *wi_ref;
                    let wj = *wj_ref;
                    *wi_ref = c * wi - s * wj;
                    *wj_ref = s * wi + c * wj;
                }
            }
        }
        if converged {
            break;
        }
    }

    (0..p)
        .map(|i| w[i].iter().map(|&v| v * v).sum::<f64>().sqrt())
        .collect()
}

fn symmetric_jacobi_eigenvalues(a: &mut [Vec<f64>], n: usize) -> Vec<f64> {
    let max_sweeps = 60usize;
    let eps = 1e-13_f64;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate().take(n) {
            for &val in row.iter().take(n).skip(i + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= eps {
            break;
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let aij = a[i][j];
                if aij.abs() <= eps * (a[i][i].abs() + a[j][j].abs()).max(1e-30) {
                    continue;
                }
                let tau = (a[j][j] - a[i][i]) / (2.0 * aij);
                let sign = if tau >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                let aii = a[i][i];
                let ajj = a[j][j];
                a[i][i] = aii - t * aij;
                a[j][j] = ajj + t * aij;
                a[i][j] = 0.0;
                a[j][i] = 0.0;

                for (k, row_k) in a.iter_mut().enumerate().take(n) {
                    if k != i && k != j {
                        let aki = row_k[i];
                        let akj = row_k[j];
                        row_k[i] = c * aki - s * akj;
                        row_k[j] = s * aki + c * akj;
                    }
                }
                let col_i: Vec<f64> = a.iter().take(n).map(|row| row[i]).collect();
                let col_j: Vec<f64> = a.iter().take(n).map(|row| row[j]).collect();
                for (k, (v_i, v_j)) in col_i.into_iter().zip(col_j).enumerate() {
                    if k != i && k != j {
                        a[i][k] = v_i;
                        a[j][k] = v_j;
                    }
                }
            }
        }
    }

    (0..n).map(|i| a[i][i]).collect()
}

fn build_rank_estimate(singular_values: Vec<f64>, m: usize, n: usize) -> SvdRankEstimate {
    let p = singular_values.len();
    let r_big = m.max(n) as f64;
    let c_small = p;

    let sq: Vec<f64> = singular_values.iter().map(|&s| s * s).collect();
    let total_var: f64 = sq.iter().sum();

    let mut cumulative_variance_ratio = Vec::with_capacity(p);
    let mut running = 0.0_f64;
    for &v in &sq {
        running += v;
        cumulative_variance_ratio.push(if total_var > 0.0 {
            (running / total_var).clamp(0.0, 1.0)
        } else {
            0.0
        });
    }

    // Malinowski (1977) IND(k) = RE(k) / (c - k)^2 for k = 1 .. p-1.
    let mut malinowski_ind = Vec::with_capacity(p.saturating_sub(1));
    for k in 1..c_small {
        let df_c = (c_small - k) as f64;
        let rss: f64 = sq[k..].iter().sum();
        let re = (rss / (r_big * df_c)).max(0.0).sqrt();
        let ind = re / (df_c * df_c);
        malinowski_ind.push(ind);
    }

    let suggested_rank = if total_var <= 0.0 {
        0
    } else if p == 1 {
        1
    } else {
        let s0 = singular_values[0];
        // Guard against floating-point rounding noise past the true rank on noiseless matrices.
        let eff_rank = singular_values
            .iter()
            .take_while(|&&s| s > 1e-8 * s0)
            .count()
            .max(1);
        if eff_rank < p && singular_values[eff_rank] <= 1e-6 * s0 {
            eff_rank
        } else {
            let mut best_k = 1usize;
            let mut best_ind = f64::INFINITY;
            for (idx, &ind) in malinowski_ind.iter().enumerate() {
                if ind.is_finite() && ind < best_ind {
                    best_ind = ind;
                    best_k = idx + 1;
                }
            }
            best_k
        }
    };

    SvdRankEstimate {
        singular_values,
        cumulative_variance_ratio,
        malinowski_ind,
        suggested_rank,
    }
}

// ============================================================================
// Purest-Variable Initialization (Successive Projection Algorithm)
// ============================================================================

fn init_concentration_spa(d: &[Vec<f64>], rank: usize, non_negative: bool) -> Vec<Vec<f64>> {
    let m = d.len();
    let n = d[0].len();

    // Build column norms and select informative columns above a small relative threshold.
    let mut col_norms = vec![0.0_f64; n];
    let mut max_norm = 0.0_f64;
    for j in 0..n {
        let mut s = 0.0_f64;
        for row in d {
            let v = if non_negative {
                row[j].max(0.0)
            } else {
                row[j]
            };
            s += v * v;
        }
        let norm = s.sqrt();
        col_norms[j] = norm;
        if norm > max_norm {
            max_norm = norm;
        }
    }

    let threshold = 0.01 * max_norm;
    let mut residual_cols: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let norm = col_norms[j];
            if norm > threshold {
                (0..m)
                    .map(|i| {
                        let v = if non_negative {
                            d[i][j].max(0.0)
                        } else {
                            d[i][j]
                        };
                        v / norm
                    })
                    .collect()
            } else {
                vec![0.0; m]
            }
        })
        .collect();

    let mut chosen = Vec::with_capacity(rank);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);

    for step in 0..rank {
        let mut best_j = 0usize;
        let mut best_score = -1.0_f64;
        for j in 0..n {
            if col_norms[j] <= threshold || chosen.contains(&j) {
                continue;
            }
            let score = if step == 0 {
                // First pick maximizes column norm among significant variables.
                col_norms[j]
            } else {
                // Subsequent picks maximize orthogonal residual norm (SPA).
                residual_cols[j].iter().map(|&v| v * v).sum::<f64>().sqrt()
            };
            if score > best_score {
                best_score = score;
                best_j = j;
            }
        }
        chosen.push(best_j);

        // Gram-Schmidt orthogonalization against the newly chosen residual direction.
        let mut q = residual_cols[best_j].clone();
        let q_norm = q.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if q_norm > 1e-12 {
            let inv = 1.0 / q_norm;
            for v in &mut q {
                *v *= inv;
            }
            for col in &mut residual_cols {
                let dot: f64 = col.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for (cv, &qv) in col.iter_mut().zip(q.iter()) {
                    *cv -= dot * qv;
                }
            }
            basis.push(q);
        }
    }

    let mut c_mat = vec![vec![0.0; rank]; m];
    for (k, &j) in chosen.iter().enumerate() {
        let norm = col_norms[j].max(1e-15);
        for i in 0..m {
            let v = if non_negative {
                d[i][j].max(0.0)
            } else {
                d[i][j]
            };
            c_mat[i][k] = v / norm;
        }
    }
    c_mat
}

// ============================================================================
// ALS Updates, Constraints & Linear Solvers
// ============================================================================

fn update_spectra(
    d: &[Vec<f64>],
    c_mat: &[Vec<f64>],
    s_mat: &mut [Vec<f64>],
    non_negative: bool,
) -> Result<(), String> {
    let m = d.len();
    let n = d[0].len();
    let r = c_mat[0].len();

    let mut c_flat = Vec::with_capacity(m * r);
    for row in c_mat {
        c_flat.extend_from_slice(row);
    }
    let mut d_col = vec![0.0; m];

    let ctc = if !non_negative {
        Some(gram_matrix(&c_flat, m, r))
    } else {
        None
    };

    for j in 0..n {
        let mut max_abs = 0.0_f64;
        for (i, row) in d.iter().enumerate() {
            let v = row[j];
            d_col[i] = v;
            max_abs = max_abs.max(v.abs());
        }
        if max_abs == 0.0 {
            for s_row in s_mat.iter_mut() {
                s_row[j] = 0.0;
            }
            continue;
        }
        let sol = if non_negative {
            // Scale RHS to O(1) so NNLS dual tolerance is scale-invariant.
            let inv = 1.0 / max_abs;
            let rhs_scaled: Vec<f64> = d_col.iter().map(|&v| v * inv).collect();
            let mut x = solve_nnls_lawson_hanson(&c_flat, &rhs_scaled, m, r)
                .map_err(|e| format!("MCR-ALS NNLS spectra update failed: {e}"))?;
            for v in &mut x {
                *v *= max_abs;
            }
            x
        } else {
            let at_b = mat_t_vec(&c_flat, m, r, &d_col);
            let gram = ctc.as_ref().ok_or("missing Gram matrix")?;
            solve_regularized_linear(gram, &at_b, r).ok_or_else(|| {
                "MCR-ALS OLS spectra update encountered singular matrix".to_string()
            })?
        };
        for (k, &v) in sol.iter().enumerate() {
            s_mat[k][j] = v;
        }
    }
    Ok(())
}

fn update_concentrations(
    d: &[Vec<f64>],
    s_mat: &[Vec<f64>],
    c_mat: &mut [Vec<f64>],
    non_negative: bool,
) -> Result<(), String> {
    let m = d.len();
    let r = s_mat.len();
    let n = s_mat[0].len();

    // Build S^T as row-major (n x r).
    let mut st_flat = vec![0.0; n * r];
    for k in 0..r {
        for j in 0..n {
            st_flat[j * r + k] = s_mat[k][j];
        }
    }

    let sts = if !non_negative {
        Some(gram_matrix(&st_flat, n, r))
    } else {
        None
    };

    for i in 0..m {
        let d_row = &d[i];
        let max_abs = d_row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 {
            c_mat[i].fill(0.0);
            continue;
        }
        let sol = if non_negative {
            let inv = 1.0 / max_abs;
            let rhs_scaled: Vec<f64> = d_row.iter().map(|&v| v * inv).collect();
            let mut x = solve_nnls_lawson_hanson(&st_flat, &rhs_scaled, n, r)
                .map_err(|e| format!("MCR-ALS NNLS concentration update failed: {e}"))?;
            for v in &mut x {
                *v *= max_abs;
            }
            x
        } else {
            let at_b = mat_t_vec(&st_flat, n, r, d_row);
            let gram = sts.as_ref().ok_or("missing Gram matrix")?;
            solve_regularized_linear(gram, &at_b, r).ok_or_else(|| {
                "MCR-ALS OLS concentration update encountered singular matrix".to_string()
            })?
        };
        c_mat[i] = sol;
    }
    Ok(())
}

fn normalize_rows_l2(mat: &mut [Vec<f64>]) {
    for row in mat {
        let norm = row.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-15 {
            let inv = 1.0 / norm;
            for v in row {
                *v *= inv;
            }
        }
    }
}

/// Tauler (1995) unimodal projection using exact Pool-Adjacent-Violators isotonic regression
/// on the left (non-decreasing) and right (non-increasing) flanks around the column maximum.
fn enforce_unimodality(c_mat: &mut [Vec<f64>], non_negative: bool) {
    let m = c_mat.len();
    if m <= 2 {
        return;
    }
    let r = c_mat[0].len();
    let mut col = vec![0.0; m];

    for k in 0..r {
        let mut peak = 0usize;
        let mut peak_val = f64::NEG_INFINITY;
        for (i, row) in c_mat.iter().enumerate() {
            let v = row[k];
            col[i] = v;
            if v > peak_val {
                peak_val = v;
                peak = i;
            }
        }

        // Left flank: non-decreasing isotonic regression on 0..=peak.
        if peak >= 1 {
            pav_non_decreasing(&mut col[..=peak]);
        }
        // Right flank: non-increasing isotonic regression on peak..m.
        if peak + 1 < m {
            for v in &mut col[peak..] {
                *v = -*v;
            }
            pav_non_decreasing(&mut col[peak..]);
            for v in &mut col[peak..] {
                *v = -*v;
            }
        }

        for (i, row) in c_mat.iter_mut().enumerate() {
            row[k] = if non_negative {
                col[i].max(0.0)
            } else {
                col[i]
            };
        }
    }
}

/// Exact Pool-Adjacent-Violators (PAV) algorithm for L2-optimal non-decreasing regression.
fn pav_non_decreasing(y: &mut [f64]) {
    let n = y.len();
    if n <= 1 {
        return;
    }
    // Stack of (sum, count).
    let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(n);
    for &val in y.iter() {
        blocks.push((val, 1));
        while blocks.len() >= 2 {
            let len = blocks.len();
            let (sum_b, cnt_b) = blocks[len - 1];
            let (sum_a, cnt_a) = blocks[len - 2];
            if sum_a / (cnt_a as f64) > sum_b / (cnt_b as f64) {
                blocks.pop();
                blocks[len - 2] = (sum_a + sum_b, cnt_a + cnt_b);
            } else {
                break;
            }
        }
    }
    let mut idx = 0usize;
    for (sum, cnt) in blocks {
        let mean = sum / (cnt as f64);
        for _ in 0..cnt {
            y[idx] = mean;
            idx += 1;
        }
    }
}

fn enforce_closure(c_mat: &mut [Vec<f64>], target_total: f64) {
    let r = c_mat[0].len();
    for row in c_mat {
        let sum: f64 = row.iter().sum();
        if sum.abs() > 1e-15 {
            let scale = target_total / sum;
            for v in row {
                *v *= scale;
            }
        } else {
            let fill = target_total / (r as f64);
            row.fill(fill);
        }
    }
}

fn compute_residual_sq(d: &[Vec<f64>], c_mat: &[Vec<f64>], s_mat: &[Vec<f64>]) -> f64 {
    let r = s_mat.len();
    let n = s_mat[0].len();
    let mut res_sq = 0.0_f64;
    for (i, d_row) in d.iter().enumerate() {
        let c_row = &c_mat[i];
        for j in 0..n {
            let mut pred = 0.0_f64;
            for k in 0..r {
                pred += c_row[k] * s_mat[k][j];
            }
            let diff = d_row[j] - pred;
            res_sq += diff * diff;
        }
    }
    res_sq
}

fn reorder_components_by_centroid(c_mat: &mut [Vec<f64>], s_mat: &mut [Vec<f64>], times: &[f64]) {
    let r = s_mat.len();
    let mut order: Vec<(usize, f64)> = (0..r)
        .map(|k| {
            let mut w_sum = 0.0_f64;
            let mut wt_sum = 0.0_f64;
            for (i, row) in c_mat.iter().enumerate() {
                let w = row[k].max(0.0);
                w_sum += w;
                wt_sum += w * times[i];
            }
            let centroid = if w_sum > 1e-15 { wt_sum / w_sum } else { 0.0 };
            (k, centroid)
        })
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let perm: Vec<usize> = order.into_iter().map(|(idx, _)| idx).collect();
    let new_s: Vec<Vec<f64>> = perm.iter().map(|&k| s_mat[k].clone()).collect();
    s_mat.clone_from_slice(&new_s);
    for row in c_mat.iter_mut() {
        let new_row: Vec<f64> = perm.iter().map(|&k| row[k]).collect();
        *row = new_row;
    }
}

fn gram_matrix(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut g = vec![0.0; cols * cols];
    for i in 0..cols {
        for j in i..cols {
            let mut s = 0.0_f64;
            for r in 0..rows {
                s += a[r * cols + i] * a[r * cols + j];
            }
            g[i * cols + j] = s;
            g[j * cols + i] = s;
        }
    }
    g
}

fn mat_t_vec(a: &[f64], rows: usize, cols: usize, b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cols];
    for (r, &br) in b.iter().enumerate().take(rows) {
        let base = r * cols;
        for c in 0..cols {
            out[c] += a[base + c] * br;
        }
    }
    out
}

fn solve_regularized_linear(g: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = g.to_vec();
    let mut b = rhs.to_vec();
    let max_diag = (0..n).fold(0.0_f64, |acc, i| acc.max(a[i * n + i].abs()));
    let reg = 1e-12 * max_diag.max(1.0);
    for i in 0..n {
        a[i * n + i] += reg;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for i in (k + 1)..n {
            let cand = a[i * n + k].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = i;
            }
        }
        if pivot_abs <= 1e-18 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != k {
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            b.swap(k, pivot_row);
        }
        let piv = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / piv;
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let val = sum / a[i * n + i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}
