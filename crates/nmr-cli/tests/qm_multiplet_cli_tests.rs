//! End-to-end CLI integration tests for `ferric nmr1d qm-fit` (`T30.4`).
//!
//! # Clean-Room Provenance & Literature Citations
//! - Pople, J. A.; Schneider, W. G.; Bernstein, H. J. *High-Resolution Nuclear Magnetic
//!   Resonance*, McGraw-Hill, New York, **1959**, Ch. 6 (second-order spin-1/2 Hamiltonians).
//! - Castellano, S.; Bothner-By, A. A. (*J. Chem. Phys.* **1964**, 41, 3863-3869).
//! - Thompson, P.; Cox, D. E.; Hastings, J. B. (*J. Appl. Crystallogr.* **1987**, 20, 79-83).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, simulate_qm_transitions, QmCoupling, QmLineshapeConfig, QmSpin,
    QmSpinSystem,
};
use nmr_core::spectrum::AxisPpm;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ferric_qm_fit_cli_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform().max(1e-12);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn add_snr_noise(clean: &[f64], snr: f64, seed: u64) -> Vec<f64> {
    let ymin = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let ymax = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sigma = (ymax - ymin).max(1e-12) / snr;
    let mut rng = SplitMix64(seed);
    clean
        .iter()
        .map(|&y| y + sigma * rng.next_normal())
        .collect()
}

#[test]
fn cli_nmr1d_qm_fit_tsv_and_json_signed_j_sign_recovery() {
    let tmp = ScopedTempDir::new("tsv_signed_j");
    let field_mhz = 400.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.180),
            QmSpin::new("Hb", 4.112),
            QmSpin::new("Hc", 4.035),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 6.80),
            QmCoupling::new(1, 2, 10.20),
        ],
        field_mhz,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.22,
        gaussian_fraction: 0.25,
        scale: 3.1,
        baseline_offset: 0.06,
        baseline_slope: -0.02,
    };
    let transitions = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate true ABC");

    let n_pts = 800usize;
    let ppm_full: Vec<f64> = (0..n_pts)
        .map(|i| 4.55 - (0.85 * (i as f64)) / ((n_pts - 1) as f64))
        .collect();
    let clean_y = evaluate_qm_spectrum(&ppm_full, &transitions, field_mhz, &true_ls);
    let noisy_y = add_snr_noise(&clean_y, 85.0, 202_601);

    let mut tsv = String::from("# name=abc_geminal; obs_mhz=400.0\nppm\treal\n");
    for (&p, &y) in ppm_full.iter().zip(noisy_y.iter()) {
        tsv.push_str(&format!("{p:.6}\t{y:.8e}\n"));
    }
    let spec_tsv_path = tmp.path.join("abc_spectrum.tsv");
    fs::write(&spec_tsv_path, tsv).expect("write spectrum TSV");

    // Deliberately perturbed shifts and WRONG POSITIVE sign for geminal 2J_01 (+11.20 instead of -12.40).
    let spin_json_path = tmp.path.join("abc_init.json");
    let spin_json = json!({
        "spins": [
            {"label": "Ha", "shift_ppm": 4.185},
            {"label": "Hb", "shift_ppm": 4.107, "active": true},
            {"label": "Hc", "shift_ppm": 4.040}
        ],
        "couplings": [
            {"spin_i": 0, "spin_j": 1, "j_hz": 11.20},
            {"spin_i": 0, "spin_j": 2, "j_hz": 7.30},
            {"spin_i": 1, "spin_j": 2, "j_hz": 9.60}
        ],
        "field_mhz": field_mhz
    });
    fs::write(
        &spin_json_path,
        serde_json::to_string_pretty(&spin_json).expect("serialize spin JSON"),
    )
    .expect("write spin JSON");

    let out_tsv_path = tmp.path.join("abc_fitted.tsv");
    let out_json_path = tmp.path.join("abc_fit.json");

    let output = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            spec_tsv_path.to_str().expect("utf8"),
            "--spin-system",
            spin_json_path.to_str().expect("utf8"),
            "--region",
            "4.30:3.92",
            "--fwhm",
            "1.55",
            "--gaussian-fraction",
            "0.10",
            "--fit-gaussian",
            "--try-sign-flips",
            "--max-iters",
            "100",
            "--out",
            out_tsv_path.to_str().expect("utf8"),
            "--json-out",
            out_json_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ferric nmr1d qm-fit");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "ferric nmr1d qm-fit failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("nmr1d qm-fit:"));
    assert!(stdout.contains("-12.4"));

    // Verify TSV output columns and metadata headers.
    let fitted_tsv = fs::read_to_string(&out_tsv_path).expect("read fitted TSV");
    assert!(fitted_tsv.contains("# name=abc_geminal; obs_mhz=400.000000;"));
    assert!(fitted_tsv.contains("# coupling[0]"));
    assert!(fitted_tsv.contains("ppm\tobserved\tfitted\tresidual"));
    let data_lines: Vec<&str> = fitted_tsv
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("ppm\t") && !l.trim().is_empty())
        .collect();
    assert!(data_lines.len() >= 300);
    for line in &data_lines {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 4, "expected 4 columns in fitted TSV: {line:?}");
        for col in cols {
            assert!(
                col.parse::<f64>().is_ok_and(f64::is_finite),
                "non-numeric/non-finite TSV cell {col:?}"
            );
        }
    }

    // Verify JSON report accuracy.
    let report: Value =
        serde_json::from_str(&fs::read_to_string(&out_json_path).expect("read fit JSON"))
            .expect("parse fit JSON");
    let fit_res = &report["fit_result"];
    let r2 = fit_res["r_squared"].as_f64().expect("r_squared");
    let rms = fit_res["rms_residual"].as_f64().expect("rms_residual");
    let flips = fit_res["sign_flips_tested"]
        .as_u64()
        .expect("sign_flips_tested");
    assert!(r2 >= 0.995, "expected R^2 >= 0.995, got {r2}");
    assert!(rms < 0.08, "expected low RMS residual, got {rms}");
    assert!(flips > 0, "expected sign-flip exploration to run");

    let fitted_spins = fit_res["fitted_system"]["spins"]
        .as_array()
        .expect("fitted spins");
    for (idx, exp_ppm) in [4.180_f64, 4.112, 4.035].iter().enumerate() {
        let got_ppm = fitted_spins[idx]["shift_ppm"].as_f64().expect("shift_ppm");
        assert!(
            (got_ppm - exp_ppm).abs() <= 0.005,
            "spin {idx} shift {got_ppm} vs expected {exp_ppm}"
        );
    }

    let fitted_couplings = fit_res["fitted_system"]["couplings"]
        .as_array()
        .expect("fitted couplings");
    let expected_j = [-12.40_f64, 6.80, 10.20];
    for (idx, exp_j) in expected_j.iter().enumerate() {
        let got_j = fitted_couplings[idx]["j_hz"].as_f64().expect("j_hz");
        assert!(
            (got_j - exp_j).abs() <= 0.05,
            "coupling {idx} J={got_j} vs expected {exp_j}"
        );
    }

    let se_shifts = fit_res["param_std_errors"]["shift_ppm_se"]
        .as_array()
        .expect("shift_ppm_se");
    let se_j = fit_res["param_std_errors"]["coupling_hz_se"]
        .as_array()
        .expect("coupling_hz_se");
    assert_eq!(se_shifts.len(), 3);
    assert_eq!(se_j.len(), 3);
    assert!(se_shifts
        .iter()
        .all(|v| v.as_f64().is_some_and(|x| x.is_finite() && x > 0.0)));
    assert!(se_j
        .iter()
        .all(|v| v.as_f64().is_some_and(|x| x.is_finite() && x > 0.0)));
}

#[test]
fn cli_nmr1d_qm_fit_json_spectrum_and_no_sign_flips_comparison() {
    let tmp = ScopedTempDir::new("json_no_sign_flips");
    let field_mhz = 500.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 3.850),
            QmSpin::new("Hb", 3.792),
            QmSpin::new("Hc", 3.715),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -16.20),
            QmCoupling::new(0, 2, 4.70),
            QmCoupling::new(1, 2, 11.10),
        ],
        field_mhz,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.15,
        gaussian_fraction: 0.20,
        scale: 2.0,
        baseline_offset: 0.02,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate");
    let n_pts = 512usize;
    let axis = AxisPpm::from_bounds("1H", n_pts, 3.96, 3.60, field_mhz);
    let ppm_grid: Vec<f64> = (0..n_pts).map(|i| axis.index_to_ppm(i as f64)).collect();
    let y = evaluate_qm_spectrum(&ppm_grid, &tr, field_mhz, &true_ls);

    let spec = Spectrum1D::new("abc_16hz_json", Experiment1DKind::Proton1D, axis, y, None);
    let spec_json_path = tmp.path.join("spec1d.json");
    fs::write(
        &spec_json_path,
        serde_json::to_string(&spec).expect("serialize Spectrum1D"),
    )
    .expect("write spec1d.json");

    let wrong_init_path = tmp.path.join("spin_bundle.json");
    let bundle = json!({
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 3.854, "active": true},
                {"label": "Hb", "shift_ppm": 3.788, "active": true},
                {"label": "Hc", "shift_ppm": 3.719, "active": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": 15.00},
                {"spin_i": 0, "spin_j": 2, "j_hz": 5.20},
                {"spin_i": 1, "spin_j": 2, "j_hz": 10.60}
            ],
            "field_mhz": field_mhz
        },
        "lineshape": {
            "fwhm_hz": 1.4,
            "gaussian_fraction": 0.20
        }
    });
    fs::write(
        &wrong_init_path,
        serde_json::to_string_pretty(&bundle).expect("bundle json"),
    )
    .expect("write bundle");

    let no_flip_json = tmp.path.join("no_flip.json");
    let out_no_flip = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            spec_json_path.to_str().expect("utf8"),
            "--spin-system",
            wrong_init_path.to_str().expect("utf8"),
            "--no-sign-flips",
            "--json-out",
            no_flip_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("run qm-fit --no-sign-flips");
    assert!(
        out_no_flip.status.success(),
        "no-sign-flips failed: {}",
        String::from_utf8_lossy(&out_no_flip.stderr)
    );
    let rep_no_flip: Value =
        serde_json::from_str(&fs::read_to_string(&no_flip_json).expect("read no_flip"))
            .expect("parse no_flip");
    assert_eq!(rep_no_flip["fit_config"]["try_sign_flips"], json!(false));
    assert_eq!(rep_no_flip["fit_result"]["sign_flips_tested"], json!(0));
    let rms_no_flip = rep_no_flip["fit_result"]["rms_residual"]
        .as_f64()
        .expect("rms");

    let flip_json = tmp.path.join("with_flip.json");
    let out_flip = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            spec_json_path.to_str().expect("utf8"),
            "--spin-system",
            wrong_init_path.to_str().expect("utf8"),
            "--try-sign-flips",
            "--max-iters",
            "100",
            "--json-out",
            flip_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("run qm-fit --try-sign-flips");
    assert!(
        out_flip.status.success(),
        "try-sign-flips failed: {}",
        String::from_utf8_lossy(&out_flip.stderr)
    );
    let rep_flip: Value = serde_json::from_str(&fs::read_to_string(&flip_json).expect("read flip"))
        .expect("parse flip");
    let rms_flip = rep_flip["fit_result"]["rms_residual"]
        .as_f64()
        .expect("rms");
    let j01_flip = rep_flip["fit_result"]["fitted_system"]["couplings"][0]["j_hz"]
        .as_f64()
        .expect("j01");
    assert!(
        (j01_flip - (-16.20)).abs() <= 0.05,
        "expected recovered J_01 = -16.20 Hz, got {j01_flip}"
    );
    assert!(
        rms_flip < rms_no_flip,
        "sign-flip exploration must improve residual: with_flip={rms_flip} vs no_flip={rms_no_flip}"
    );
}

#[test]
fn cli_nmr1d_qm_fit_combined_json_and_abx_passive_spin() {
    let tmp = ScopedTempDir::new("combined_abx");
    let field_mhz = 500.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.310),
            QmSpin::new("Hb", 4.265),
            QmSpin::passive("X", 112.0),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 8.60),
            QmCoupling::new(1, 2, -2.60),
        ],
        field_mhz,
    };
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.0,
        gaussian_fraction: 0.15,
        scale: 1.8,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate ABX");
    let ppm_grid: Vec<f64> = (0..360)
        .map(|i| 4.18 + (0.22 * (i as f64)) / 359.0)
        .collect();
    let observed = evaluate_qm_spectrum(&ppm_grid, &tr, field_mhz, &ls);

    // Combined JSON omitting field_mhz on spins/top-level to exercise --mhz override, plus passive spin.
    let combined_path = tmp.path.join("abx_combined.json");
    let combined = json!({
        "name": "abx_passive_x",
        "ppm_grid": ppm_grid,
        "observed": observed,
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 4.310, "active": true},
                {"label": "Hb", "shift_ppm": 4.265, "active": true},
                {"label": "X", "shift_ppm": 112.0, "active": false}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": -12.10},
                {"spin_i": 0, "spin_j": 2, "j_hz": 8.20},
                {"spin_i": 1, "spin_j": 2, "j_hz": 2.40}
            ]
        }
    });
    fs::write(
        &combined_path,
        serde_json::to_string(&combined).expect("serialize combined"),
    )
    .expect("write combined JSON");

    let out_json = tmp.path.join("abx_out.json");
    let output = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            combined_path.to_str().expect("utf8"),
            "--mhz",
            "500.0",
            "--j-bound",
            "25.0",
            "--no-baseline",
            "--fix-shifts",
            "--fit-gaussian",
            "--json-out",
            out_json.to_str().expect("utf8"),
        ])
        .output()
        .expect("run combined qm-fit");
    assert!(
        output.status.success(),
        "combined qm-fit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let rep: Value = serde_json::from_str(&fs::read_to_string(&out_json).expect("read abx_out"))
        .expect("parse abx_out");
    assert_eq!(
        rep["fit_result"]["fitted_system"]["spins"][2]["active"],
        json!(false)
    );
    assert!(
        rep["fit_result"]["r_squared"].as_f64().unwrap_or(0.0) >= 0.999,
        "expected R^2 >= 0.999, got {:?}",
        rep["fit_result"]["r_squared"]
    );
    let j12 = rep["fit_result"]["fitted_system"]["couplings"][2]["j_hz"]
        .as_f64()
        .expect("j12");
    assert!(
        (j12 - (-2.60)).abs() <= 0.05,
        "expected recovered opposite-sign J_BX = -2.60 Hz, got {j12}"
    );
    let sum_tr: f64 = rep["fit_result"]["transitions"]
        .as_array()
        .expect("transitions")
        .iter()
        .map(|t| t["intensity"].as_f64().unwrap_or(0.0))
        .sum();
    assert!(
        (sum_tr - 2.0).abs() < 1e-4,
        "passive X spin ABX total intensity must equal 2.0 (2 active spins), got {sum_tr}"
    );
}

#[test]
fn cli_nmr1d_qm_fit_help_and_fail_closed_validation() {
    let help = Command::new(ferric_bin())
        .args(["nmr1d", "--help"])
        .output()
        .expect("run nmr1d --help");
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("qm-fit"));
    assert!(help_text.contains("--try-sign-flips"));
    assert!(help_text.contains("--fit-gaussian"));

    let top_help = Command::new(ferric_bin())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(top_help.status.success());
    assert!(String::from_utf8_lossy(&top_help.stdout).contains("qm-fit"));

    // Invalid gaussian-fraction rejected
    let bad_gauss = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--gaussian-fraction", "1.5"])
        .output()
        .expect("run bad gaussian-fraction");
    assert!(!bad_gauss.status.success());

    // Missing --in rejected when options are supplied
    let missing_in = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--out", "unused.tsv"])
        .output()
        .expect("run missing --in");
    assert!(!missing_in.status.success());

    // Missing --spin-system on TSV rejected
    let tmp = ScopedTempDir::new("fail_closed");
    let tsv_path = tmp.path.join("tiny.tsv");
    fs::write(
        &tsv_path,
        "ppm\treal\n4.20\t0.1\n4.15\t0.5\n4.10\t1.0\n4.05\t0.4\n4.00\t0.1\n",
    )
    .expect("write tiny tsv");
    let missing_sys = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--in", tsv_path.to_str().expect("utf8")])
        .output()
        .expect("run missing spin-system");
    assert!(!missing_sys.status.success());
}

#[test]
fn cli_nmr1d_qm_fit_f6_scoped_help_only() {
    let qm_help = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--help"])
        .output()
        .expect("run nmr1d qm-fit --help");
    assert!(qm_help.status.success());
    let txt = String::from_utf8_lossy(&qm_help.stdout);
    assert!(
        txt.contains("ferric nmr1d qm-fit"),
        "missing qm-fit header: {txt}"
    );
    assert!(txt.contains("--strict"), "missing --strict option: {txt}");
    assert!(txt.contains("--try-sign-flips"));
    assert!(
        !txt.contains("ferric nmr1d process"),
        "F6 leaked process help"
    );
    assert!(
        !txt.contains("ferric nmr1d multiplet"),
        "F6 leaked multiplet help"
    );
    assert!(!txt.contains("ferric nmr1d qnmr"), "F6 leaked qnmr help");
    assert!(
        !txt.contains("ferric nmr1d dossier"),
        "F6 leaked dossier help"
    );
}

#[test]
fn cli_nmr1d_qm_fit_f1_ni_f5_clamped_warnings_unreliable_and_strict_exit() {
    let tmp = ScopedTempDir::new("f1_f5_warnings");
    let field_mhz = 500.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.310),
            QmSpin::new("Hb", 4.265),
            QmSpin::passive("X", 112.0),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -12.40),
            QmCoupling::new(0, 2, 8.60),
            QmCoupling::new(1, 2, -2.60),
        ],
        field_mhz,
    };
    let ls = QmLineshapeConfig::default();
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("simulate");
    let ppm_grid: Vec<f64> = (0..220)
        .map(|i| 4.18 + (0.22 * (i as f64)) / 219.0)
        .collect();
    let mut obs = evaluate_qm_spectrum(&ppm_grid, &tr, field_mhz, &ls);
    for (idx, y) in obs.iter_mut().enumerate() {
        *y += (((idx * 73 + 17) % 100) as f64 - 50.0) * 1e-4;
    }

    // F10 / F9: Passive/fixed spins must render "(fixed)" (never "+/- n.i. ppm (passive)"),
    // while an active rank-deficient parameter (unobservable passive-passive J(P1, P2)) must
    // render "+/- n.i." in stdout and "j_se_hz=n.i." in TSV, and finite SEs use 2 sig figs.
    let passive_json = tmp.path.join("passive_se.json");
    let passive_tsv = tmp.path.join("passive_se.tsv");
    let ok_in = json!({
        "name": "abx_passive_ni",
        "field_mhz": field_mhz,
        "ppm_grid": ppm_grid,
        "observed": obs,
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 4.310, "active": true},
                {"label": "Hb", "shift_ppm": 4.265, "active": true},
                {"label": "P1", "shift_ppm": 112.0, "active": false},
                {"label": "P2", "shift_ppm": 118.0, "active": false}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": -12.0},
                {"spin_i": 0, "spin_j": 2, "j_hz": 8.4},
                {"spin_i": 1, "spin_j": 2, "j_hz": -2.5},
                {"spin_i": 2, "spin_j": 3, "j_hz": 5.0}
            ]
        }
    });
    fs::write(&passive_json, serde_json::to_string(&ok_in).unwrap()).unwrap();
    let ni_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            passive_json.to_str().unwrap(),
            "--out",
            passive_tsv.to_str().unwrap(),
        ])
        .output()
        .expect("run passive fixed + rank-deficient n.i. check");
    assert!(ni_out.status.success());
    let ni_stdout = String::from_utf8_lossy(&ni_out.stdout);
    assert!(
        ni_stdout.contains("ppm (fixed)"),
        "expected (fixed) on passive spin: {ni_stdout}"
    );
    assert!(
        !ni_stdout.contains("(passive)"),
        "must not print (passive) anymore: {ni_stdout}"
    );
    assert!(
        ni_stdout.contains("+/- n.i. Hz"),
        "expected n.i. on rank-deficient active coupling J(P1, P2): {ni_stdout}"
    );
    assert!(
        !ni_stdout.contains("+/- 0.00000") && !ni_stdout.contains("+/- 0.000 "),
        "must never print collapsed zero SEs: {ni_stdout}"
    );
    let tsv_txt = fs::read_to_string(&passive_tsv).unwrap();
    assert!(
        tsv_txt.contains("shift_se_ppm=fixed"),
        "expected shift_se_ppm=fixed on passive spin in TSV: {tsv_txt}"
    );
    assert!(
        tsv_txt.contains("j_se_hz=n.i."),
        "expected j_se_hz=n.i. on rank-deficient coupling in TSV: {tsv_txt}"
    );

    // F8: Two-spin AB coupling has Undetermined sign -> CLI stdout must print `|J| = ...` without +/- sign
    let ab_only_json = tmp.path.join("ab_undet.json");
    let ab_sys = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 4.25), QmSpin::new("Hb", 4.20)],
        couplings: vec![QmCoupling::new(0, 1, -11.2)],
        field_mhz: 400.0,
    };
    let ab_grid: Vec<f64> = (0..220).map(|i| 4.14 + (i as f64) * 0.0008).collect();
    let ab_tr = simulate_qm_transitions(&ab_sys, 1e-9).unwrap();
    let ab_obs = evaluate_qm_spectrum(&ab_grid, &ab_tr, 400.0, &QmLineshapeConfig::default());
    let ab_in = json!({
        "name": "ab_undet",
        "field_mhz": 400.0,
        "ppm_grid": ab_grid,
        "observed": ab_obs,
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 4.25, "active": true},
                {"label": "Hb", "shift_ppm": 4.20, "active": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": -11.2}
            ]
        }
    });
    fs::write(&ab_only_json, serde_json::to_string(&ab_in).unwrap()).unwrap();
    let ab_out = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--in", ab_only_json.to_str().unwrap()])
        .output()
        .expect("run AB undetermined sign check");
    assert!(ab_out.status.success());
    let ab_stdout = String::from_utf8_lossy(&ab_out.stdout);
    assert!(
        ab_stdout.contains("|J| = 11.20"),
        "Undetermined sign coupling must render unsigned |J| = 11.20: {ab_stdout}"
    );
    assert!(
        !ab_stdout.contains("-11.20") && !ab_stdout.contains("+11.20"),
        "Undetermined sign coupling must not show +/- sign: {ab_stdout}"
    );

    // Bad / clamped input: J=1e9 silently clamped -> WARNING, wrong shifts far from spectrum -> R^2 < 0.9, --max-iters 1 -> non-converged
    let bad_json = tmp.path.join("bad_clamped.json");
    let bad_report = tmp.path.join("bad_report.json");
    let bad_in = json!({
        "name": "bad_clamped_test",
        "field_mhz": field_mhz,
        "ppm_grid": ppm_grid,
        "observed": vec![0.0; ppm_grid.len()],
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 4.310, "active": true},
                {"label": "Hb", "shift_ppm": 4.265, "active": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": 1.0e9}
            ]
        }
    });
    fs::write(&bad_json, serde_json::to_string(&bad_in).unwrap()).unwrap();

    // Non-strict run: exits 0, warns on stderr, populates warnings & sign_statuses_reliable=false in JSON
    let warn_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            bad_json.to_str().unwrap(),
            "--j-bound",
            "29.5",
            "--max-iters",
            "0",
            "--json-out",
            bad_report.to_str().unwrap(),
        ])
        .output()
        .expect("run non-strict bad fit");
    assert!(
        warn_out.status.success(),
        "default non-strict policy should warn and exit 0"
    );
    let stderr = String::from_utf8_lossy(&warn_out.stderr);
    assert!(
        stderr.contains("WARNING:"),
        "expected WARNING on stderr, got: {stderr}"
    );
    assert!(
        stderr.contains("clamped"),
        "expected clamped-J warning on stderr, got: {stderr}"
    );
    assert!(
        stderr.contains("did not converge"),
        "expected non-convergence warning on stderr, got: {stderr}"
    );
    let rep: Value = serde_json::from_str(&fs::read_to_string(&bad_report).unwrap()).unwrap();
    assert_eq!(rep["sign_statuses_reliable"], json!(false));
    assert_eq!(rep["stop_reason"], json!("max_iterations"));
    assert_eq!(rep["fit_result"]["stop_reason"], json!("max_iterations"));
    assert!(!rep["warnings"].as_array().unwrap().is_empty());

    // N2: --max-iters 2 with try_sign_flips=true must keep iterations <= 2 and report total_iterations_all_hypotheses
    let cap_json = tmp.path.join("cap_3spin.json");
    let cap_report = tmp.path.join("capped_iters_report.json");
    let cap_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.10),
            QmSpin::new("Hb", 4.30),
            QmSpin::new("Hc", 4.55),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.2),
            QmCoupling::new(1, 2, -5.8),
            QmCoupling::new(0, 2, 1.4),
        ],
        field_mhz: 500.0,
    };
    let cap_grid: Vec<f64> = (0..500).map(|i| 3.92 + (i as f64) * 0.0016).collect();
    let cap_tr = simulate_qm_transitions(&cap_sys, 1e-6).unwrap();
    let cap_obs = evaluate_qm_spectrum(&cap_grid, &cap_tr, 500.0, &QmLineshapeConfig::default());
    let cap_in = json!({
        "name": "cap_3spin",
        "field_mhz": 500.0,
        "ppm_grid": cap_grid,
        "observed": cap_obs,
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 4.104, "active": true},
                {"label": "Hb", "shift_ppm": 4.304, "active": true},
                {"label": "Hc", "shift_ppm": 4.554, "active": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": 7.6},
                {"spin_i": 1, "spin_j": 2, "j_hz": 6.2},
                {"spin_i": 0, "spin_j": 2, "j_hz": 1.9}
            ]
        }
    });
    fs::write(&cap_json, serde_json::to_string(&cap_in).unwrap()).unwrap();
    let cap_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            cap_json.to_str().unwrap(),
            "--try-sign-flips",
            "--max-iters",
            "2",
            "--json-out",
            cap_report.to_str().unwrap(),
        ])
        .output()
        .expect("run max-iters 2 capped fit");
    let cap_stdout = String::from_utf8_lossy(&cap_out.stdout);
    assert!(
        cap_stdout.contains("budget=2/hyp, total="),
        "expected per-hypothesis budget + total iteration count in stdout: {cap_stdout}"
    );
    let cap_rep: Value = serde_json::from_str(&fs::read_to_string(&cap_report).unwrap()).unwrap();
    let got_iters = cap_rep["fit_result"]["iterations"].as_u64().unwrap();
    let got_total = cap_rep["fit_result"]["total_iterations_all_hypotheses"]
        .as_u64()
        .unwrap();
    assert!(
        got_iters <= 2,
        "CLI iterations ({got_iters}) exceeded --max-iters 2"
    );
    assert!(
        got_total >= got_iters,
        "total_iterations_all_hypotheses ({got_total}) < iterations ({got_iters})"
    );

    // Strict run: must exit non-zero
    let strict_out = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            bad_json.to_str().unwrap(),
            "--j-bound",
            "29.5",
            "--max-iters",
            "0",
            "--strict",
        ])
        .output()
        .expect("run strict bad fit");
    assert!(
        !strict_out.status.success(),
        "--strict must exit non-zero on non-converged / poor / bound-hit fit"
    );
}

#[test]
fn cli_nmr1d_qm_fit_c1_spin_system_new_fields_roundtrip_and_deny_unknown() {
    let tmp = ScopedTempDir::new("c1_fields_and_deny_unknown");
    let field_mhz = 600.13;
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-10#1", 4.340).with_shift_group(0),
            QmSpin::new("H-10#2", 4.340).with_shift_group(0),
            QmSpin::fixed_active("H-11#1", 1.370),
            QmSpin::fixed_active("H-11#2", 1.370),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 7.10).with_group(0),
            QmCoupling::new(0, 3, 7.10).with_group(0),
            QmCoupling::new(1, 2, 7.10).with_group(0),
            QmCoupling::new(1, 3, 7.10).with_group(0),
            QmCoupling::new(2, 3, 12.50).with_fixed(true),
        ],
        field_mhz,
    };
    let grid: Vec<f64> = (0..300).map(|i| 4.26 + (i as f64) * 0.0005).collect();
    let tr = simulate_qm_transitions(&truth, 1e-7).unwrap();
    let obs = evaluate_qm_spectrum(&grid, &tr, field_mhz, &QmLineshapeConfig::default());

    let in_path = tmp.path.join("c1_roundtrip.json");
    let out_json = tmp.path.join("c1_report.json");
    let out_tsv = tmp.path.join("c1_report.tsv");
    let payload = json!({
        "name": "c1_roundtrip",
        "field_mhz": field_mhz,
        "ppm_grid": grid,
        "observed": obs,
        "spin_system": {
            "spins": [
                {"label": "H-10#1", "shift_ppm": 4.342, "active": true, "fixed_shift": false, "shift_group": 0},
                {"label": "H-10#2", "shift_ppm": 4.342, "active": true, "fixed_shift": false, "shift_group": 0},
                {"label": "H-11#1", "shift_ppm": 1.370, "active": true, "fixed_shift": true},
                {"label": "H-11#2", "shift_ppm": 1.370, "active": true, "fixed_shift": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 2, "j_hz": 6.95, "coupling_group": 0, "fixed": false},
                {"spin_i": 0, "spin_j": 3, "j_hz": 6.95, "coupling_group": 0},
                {"spin_i": 1, "spin_j": 2, "j_hz": 6.95, "coupling_group": 0},
                {"spin_i": 3, "spin_j": 1, "j_hz": 6.95, "coupling_group": 0},
                {"spin_i": 2, "spin_j": 3, "j_hz": 12.50, "fixed": true}
            ]
        }
    });
    fs::write(&in_path, serde_json::to_string(&payload).unwrap()).unwrap();
    let run = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            in_path.to_str().unwrap(),
            "--json-out",
            out_json.to_str().unwrap(),
            "--out",
            out_tsv.to_str().unwrap(),
        ])
        .output()
        .expect("run qm-fit c1 roundtrip");
    assert!(
        run.status.success(),
        "C1 roundtrip failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let rep: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let spins = rep["fit_result"]["fitted_system"]["spins"]
        .as_array()
        .unwrap();
    assert_eq!(spins[0]["fixed_shift"], false);
    assert_eq!(spins[0]["shift_group"], 0);
    assert_eq!(spins[1]["shift_group"], 0);
    assert_eq!(spins[2]["fixed_shift"], true);
    assert!(
        (spins[2]["shift_ppm"].as_f64().unwrap() - 1.370).abs() < 1e-12,
        "fixed_shift=true spin must remain locked at 1.370 ppm"
    );
    let couplings = rep["fit_result"]["fitted_system"]["couplings"]
        .as_array()
        .unwrap();
    assert_eq!(couplings[0]["coupling_group"], 0);
    assert_eq!(couplings[0]["fixed"], false);
    // Reversed spin_i > spin_j input still preserves coupling_group=0
    assert_eq!(couplings[3]["coupling_group"], 0);
    assert_eq!(couplings[4]["fixed"], true);
    assert!(
        (couplings[4]["j_hz"].as_f64().unwrap() - 12.50).abs() < 1e-12,
        "fixed=true coupling must remain locked at 12.50 Hz"
    );
    let tsv = fs::read_to_string(&out_tsv).unwrap();
    assert!(
        tsv.contains(
            "coupling[4] pair=2-3 (H-11#1-H-11#2); j_hz=+12.5000; j_se_hz=fixed; sign_status=fixed"
        ),
        "expected fixed coupling SE and signed j_hz reported as fixed in TSV: {tsv}"
    );

    // Fail-closed rejection on unknown JSON keys on QmSpinInputJson and QmCouplingInputJson
    let bad_spin_path = tmp.path.join("c1_bad_spin.json");
    let mut bad_spin_payload = payload.clone();
    bad_spin_payload["spin_system"]["spins"][0]["unexpected_spin_key"] = json!(true);
    fs::write(
        &bad_spin_path,
        serde_json::to_string(&bad_spin_payload).unwrap(),
    )
    .unwrap();
    let bad_spin_out = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--in", bad_spin_path.to_str().unwrap()])
        .output()
        .expect("run unknown spin key");
    assert!(
        !bad_spin_out.status.success(),
        "unknown field on spin JSON must fail closed"
    );
    let bad_spin_err = String::from_utf8_lossy(&bad_spin_out.stderr);
    assert!(
        bad_spin_err.contains("unknown field"),
        "expected serde unknown field diagnostic on spin JSON, got: {bad_spin_err}"
    );

    let bad_coupl_path = tmp.path.join("c1_bad_coupling.json");
    let mut bad_coupl_payload = payload;
    bad_coupl_payload["spin_system"]["couplings"][0]["unexpected_coupling_key"] = json!(123);
    fs::write(
        &bad_coupl_path,
        serde_json::to_string(&bad_coupl_payload).unwrap(),
    )
    .unwrap();
    let bad_coupl_out = Command::new(ferric_bin())
        .args(["nmr1d", "qm-fit", "--in", bad_coupl_path.to_str().unwrap()])
        .output()
        .expect("run unknown coupling key");
    assert!(
        !bad_coupl_out.status.success(),
        "unknown field on coupling JSON must fail closed"
    );
    let bad_coupl_err = String::from_utf8_lossy(&bad_coupl_out.stderr);
    assert!(
        bad_coupl_err.contains("unknown field"),
        "expected serde unknown field diagnostic on coupling JSON must fail closed, got: {bad_coupl_err}"
    );
}

#[test]
fn test_r8_f17_cli_negative_fixed_coupling_sign_and_tsv() {
    let tmp = ScopedTempDir::new("r8_f17_neg_fixed");
    let grid: Vec<f64> = (0..320).map(|i| 7.02 + (i as f64) * 0.0005).collect();
    let truth = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 7.100),
            QmSpin::fixed_active("Hb", 7.160),
            QmSpin::fixed_active("P", 7.950),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 8.20),
            QmCoupling::new(0, 2, -2.40),
            QmCoupling::new(1, 2, -2.80).with_fixed(true),
        ],
        field_mhz: 600.13,
    };
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.10,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let tr = simulate_qm_transitions(&truth, 1e-6).expect("simulate neg fixed truth");
    let trace = evaluate_qm_spectrum(&grid, &tr, truth.field_mhz, &ls);

    let in_json = tmp.path.join("neg_fixed_input.json");
    let out_json = tmp.path.join("neg_fixed_out.json");
    let out_tsv = tmp.path.join("neg_fixed_out.tsv");
    let payload = json!({
        "name": "neg_fixed_abc",
        "field_mhz": 600.13,
        "ppm_grid": grid,
        "observed": trace,
        "spin_system": {
            "spins": [
                {"label": "Ha", "shift_ppm": 7.100, "active": true},
                {"label": "Hb", "shift_ppm": 7.160, "active": true, "fixed_shift": true},
                {"label": "P", "shift_ppm": 7.950, "active": true, "fixed_shift": true}
            ],
            "couplings": [
                {"spin_i": 0, "spin_j": 1, "j_hz": 8.00},
                {"spin_i": 0, "spin_j": 2, "j_hz": 2.20},
                {"spin_i": 1, "spin_j": 2, "j_hz": -2.80, "fixed": true}
            ]
        }
    });
    fs::write(&in_json, serde_json::to_string(&payload).unwrap()).unwrap();

    let run = Command::new(ferric_bin())
        .args([
            "nmr1d",
            "qm-fit",
            "--in",
            in_json.to_str().unwrap(),
            "--json-out",
            out_json.to_str().unwrap(),
            "--out",
            out_tsv.to_str().unwrap(),
        ])
        .output()
        .expect("run qm-fit neg fixed");
    assert!(
        run.status.success(),
        "F17 CLI negative fixed coupling failed:\nstderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("-2.80 Hz (fixed)"),
        "F17: expected signed fixed coupling line `= -2.80 Hz (fixed)` in stdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("assumed > 0"),
        "F17: stdout must never claim `assumed > 0`:\n{stdout}"
    );
    let fixed_line = stdout
        .lines()
        .find(|l| l.contains("J(Hb, P)"))
        .expect("J(Hb, P) line");
    assert!(
        !fixed_line.contains("|J|")
            && !fixed_line.contains("+/- fixed")
            && !fixed_line.contains("|J| only"),
        "F17: fixed coupling line must not strip sign or print +/- fixed / |J| only: {fixed_line}"
    );
    assert!(
        stdout.contains("signs relative to fixed background J (as listed)"),
        "F17: expected honest `(as listed)` sign convention note:\n{stdout}"
    );

    let tsv = fs::read_to_string(&out_tsv).unwrap();
    assert!(
        tsv.contains("j_hz=-2.8000; j_se_hz=fixed; sign_status=fixed"),
        "F17: expected signed TSV fixed coupling row:\n{tsv}"
    );
    assert!(!tsv.contains("assumed > 0"));
}
