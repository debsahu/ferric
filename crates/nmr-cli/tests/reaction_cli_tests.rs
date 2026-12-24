//! Integration tests for `ferric reaction` CLI subcommands (`T33.5`):
//! `drift`, `fit`, `mcr`, `vtna`, and `eyring` across `--demo`, CSV/JCAMP/JSON inputs,
//! `-o` file export, and strict validation errors.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use nmr_core::reaction_monitor::{
    synthesize_five_component_reaction, synthesize_stationary_control,
    synthesize_temperature_series, synthesize_vtna_pair, ReactionSeries, SyntheticReactionConfig,
};
use serde_json::Value;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

fn temp_dir(prefix: &str) -> PathBuf {
    let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_ferric(args: &[&str]) -> Output {
    Command::new(ferric_bin())
        .args(args)
        .output()
        .expect("execute ferric")
}

fn write_series_csv(path: &std::path::Path, series: &ReactionSeries) {
    let mut csv = String::from("ppm");
    for pt in &series.points {
        csv.push_str(&format!(",{:.1}s", pt.time_s));
    }
    csv.push('\n');
    let n_bins = series.points[0].spectrum.real.len();
    for i in 0..n_bins {
        csv.push_str(&format!("{:.5}", series.points[0].spectrum.ppm_at(i)));
        for pt in &series.points {
            csv.push_str(&format!(",{:.6}", pt.spectrum.real[i]));
        }
        csv.push('\n');
    }
    fs::write(path, csv).expect("write stacked csv");
}

fn write_stacked_csv(path: &std::path::Path) {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 10,
        duration_s: 600.0,
        n_points_ppm: 256,
        noise_sigma: 0.001,
        ..SyntheticReactionConfig::default()
    };
    let (series, _) = synthesize_five_component_reaction(&cfg, 3.0e-3, 1.0e-3);
    write_series_csv(path, &series);
}

fn write_stacked_jcamp(path: &std::path::Path) {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 6,
        duration_s: 300.0,
        n_points_ppm: 128,
        noise_sigma: 0.001,
        ..SyntheticReactionConfig::default()
    };
    let (series, _) = synthesize_five_component_reaction(&cfg, 3.0e-3, 1.0e-3);
    let mut out = String::new();
    for (idx, pt) in series.points.iter().enumerate() {
        let first_x = pt.spectrum.ppm_at(0);
        let last_x = pt.spectrum.ppm_at(pt.spectrum.real.len() - 1);
        out.push_str(&format!(
            "##TITLE=rxn_tp_{idx} t={:.1}s\n\
             ##JCAMP-DX=5.00\n\
             ##DATA TYPE=NMR SPECTRUM\n\
             ##XUNITS=PPM\n\
             ##YUNITS=ARBITRARY UNITS\n\
             ##OBSERVE FREQUENCY=400.0\n\
             ##FIRSTX={first_x:.5}\n\
             ##LASTX={last_x:.5}\n\
             ##NPOINTS={}\n\
             ##XYDATA=(X++(Y..Y))\n",
            pt.time_s,
            pt.spectrum.real.len()
        ));
        for (i, &y) in pt.spectrum.real.iter().enumerate() {
            let x = pt.spectrum.ppm_at(i);
            out.push_str(&format!("{x:.5} {y:.6}\n"));
        }
        out.push_str("##END=\n");
    }
    fs::write(path, out).expect("write stacked jcamp");
}

#[test]
fn test_reaction_all_subcommands_demo_and_output_file() {
    let dir = temp_dir("ferric_rxn_demo");

    // 1. drift --demo -o
    let drift_out = dir.join("drift.json");
    let res = run_ferric(&[
        "reaction",
        "drift",
        "--demo",
        "--fdr",
        "0.05",
        "-o",
        drift_out.to_str().unwrap(),
    ]);
    assert!(
        res.status.success(),
        "drift failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let drift_json: Value = serde_json::from_str(&fs::read_to_string(&drift_out).unwrap()).unwrap();
    assert_eq!(drift_json["is_reacting"], true);
    assert!(drift_json["total_peaks_tested"].as_u64().unwrap() >= 3);

    // 2. fit --demo (stdout)
    let res = run_ferric(&["reaction", "fit", "--demo", "--model", "auto"]);
    assert!(
        res.status.success(),
        "fit auto failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let fit_json: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert!(!fit_json["model_comparison"].as_array().unwrap().is_empty());
    assert!(fit_json["best_fit"]["r_squared"].as_f64().unwrap() > 0.90);

    // 3. mcr --demo --rank 4 --ppm-lo 2.0 --ppm-hi 8.0
    let res = run_ferric(&[
        "reaction", "mcr", "--demo", "--rank", "4", "--ppm-lo", "2.0", "--ppm-hi", "8.0",
    ]);
    assert!(
        res.status.success(),
        "mcr failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let mcr_json: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(mcr_json["rank"], 4);
    assert!(mcr_json["r_squared"].as_f64().unwrap() > 0.95);

    // 4. vtna --demo
    let res = run_ferric(&["reaction", "vtna", "--demo"]);
    assert!(
        res.status.success(),
        "vtna failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let vtna_json: Value = serde_json::from_slice(&res.stdout).unwrap();
    let best_order = vtna_json["best_order"].as_f64().unwrap();
    assert!((best_order - 1.0).abs() <= 0.15, "got order={best_order}");

    // 5. eyring --demo
    let res = run_ferric(&["reaction", "eyring", "--demo"]);
    assert!(
        res.status.success(),
        "eyring failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let eyring_json: Value = serde_json::from_slice(&res.stdout).unwrap();
    let dh = eyring_json["eyring"]["dh_kj_per_mol"]["value"]
        .as_f64()
        .unwrap();
    assert!((dh - 65.0).abs() < 5.0, "got dH={dh}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_reaction_file_inputs_csv_jcamp_and_json() {
    let dir = temp_dir("ferric_rxn_files");

    // Stacked CSV -> drift, fit, mcr
    let csv_path = dir.join("rxn.csv");
    write_stacked_csv(&csv_path);
    let res = run_ferric(&[
        "reaction",
        "drift",
        "--in",
        csv_path.to_str().unwrap(),
        "--ref-ppm",
        "0.0",
    ]);
    assert!(
        res.status.success(),
        "csv drift failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(v["is_reacting"], true);

    let res = run_ferric(&[
        "reaction",
        "fit",
        "--in",
        csv_path.to_str().unwrap(),
        "--model",
        "first",
        "--ref-ppm",
        "0.0",
        "--ref-conc",
        "1.0",
    ]);
    assert!(
        res.status.success(),
        "csv fit failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let fit_v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(fit_v["best_fit"]["model"], "FirstOrder");
    assert_eq!(fit_v["trajectories"]["concentration_unit"], "mM");
    assert_eq!(fit_v["verdict"], "reacting");

    // Without --ref-conc, unit must be "a.u."
    let res = run_ferric(&[
        "reaction",
        "fit",
        "--in",
        csv_path.to_str().unwrap(),
        "--model",
        "none",
        "--ref-ppm",
        "0.0",
    ]);
    assert!(
        res.status.success(),
        "csv fit --model none failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let none_v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(none_v["best_fit"]["model"], "NoReaction");
    assert_eq!(none_v["trajectories"]["concentration_unit"], "a.u.");
    assert_eq!(none_v["verdict"], "no_reaction_stationary");

    // Stationary control CSV -> auto selects NoReaction with no_reaction_stationary verdict
    let stat_cfg = SyntheticReactionConfig {
        n_timepoints: 16,
        duration_s: 900.0,
        n_points_ppm: 512,
        noise_sigma: 0.005,
        vary_receiver_gain: false,
        ref_jitter_ppm: 0.0,
        ..SyntheticReactionConfig::default()
    };
    let stat_series = synthesize_stationary_control(&stat_cfg);
    let stat_csv = dir.join("stationary.csv");
    write_series_csv(&stat_csv, &stat_series);
    let res = run_ferric(&[
        "reaction",
        "fit",
        "--in",
        stat_csv.to_str().unwrap(),
        "--model",
        "auto",
        "--ref-ppm",
        "0.5",
    ]);
    assert!(
        res.status.success(),
        "stationary csv fit failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let stat_v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(stat_v["best_fit"]["model"], "NoReaction");
    assert_eq!(stat_v["trajectories"]["concentration_unit"], "a.u.");
    assert_eq!(stat_v["verdict"], "no_reaction_stationary");
    assert_eq!(stat_v["model_comparison"].as_array().unwrap().len(), 8);

    let res = run_ferric(&[
        "reaction",
        "mcr",
        "--in",
        csv_path.to_str().unwrap(),
        "--rank",
        "3",
    ]);
    assert!(
        res.status.success(),
        "csv mcr failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    // Stacked JCAMP -> drift
    let jdx_path = dir.join("rxn.jdx");
    write_stacked_jcamp(&jdx_path);
    let res = run_ferric(&["reaction", "drift", "--in", jdx_path.to_str().unwrap()]);
    assert!(
        res.status.success(),
        "jdx drift failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    // VTNA JSON
    let vtna_path = dir.join("vtna.json");
    let runs = synthesize_vtna_pair(1.5, 0.08, 7);
    fs::write(&vtna_path, serde_json::to_string(&runs).unwrap()).unwrap();
    let res = run_ferric(&["reaction", "vtna", "--in", vtna_path.to_str().unwrap()]);
    assert!(
        res.status.success(),
        "vtna json failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let vtna_v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert!((vtna_v["best_order"].as_f64().unwrap() - 1.5).abs() <= 0.15);

    // Eyring CSV and JSON
    let pts = synthesize_temperature_series(55.0, -20.0, &[280.0, 290.0, 300.0, 310.0], 0.0, 9);
    let eyring_csv = dir.join("rates.csv");
    let mut csv = String::from("temperature_k,rate_constant\n");
    for p in &pts {
        csv.push_str(&format!(
            "{:.3},{:.10e}\n",
            p.temperature_k, p.rate_constant
        ));
    }
    fs::write(&eyring_csv, csv).unwrap();
    let res = run_ferric(&["reaction", "eyring", "--in", eyring_csv.to_str().unwrap()]);
    assert!(
        res.status.success(),
        "eyring csv failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let ey_v: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert!((ey_v["eyring"]["dh_kj_per_mol"]["value"].as_f64().unwrap() - 55.0).abs() < 1.0);

    let eyring_json = dir.join("rates.json");
    fs::write(&eyring_json, serde_json::to_string(&pts).unwrap()).unwrap();
    let res = run_ferric(&["reaction", "eyring", "--in", eyring_json.to_str().unwrap()]);
    assert!(
        res.status.success(),
        "eyring json failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_reaction_cli_error_cases() {
    // Missing subcommand
    assert!(!run_ferric(&["reaction"]).status.success());
    // Unknown subcommand
    assert!(!run_ferric(&["reaction", "bogus"]).status.success());
    // Neither --in nor --demo
    assert!(!run_ferric(&["reaction", "drift"]).status.success());
    // Conflicting --in and --demo
    assert!(
        !run_ferric(&["reaction", "drift", "--demo", "--in", "foo.csv"])
            .status
            .success()
    );
    // NaN / Inf / invalid FDR
    assert!(
        !run_ferric(&["reaction", "drift", "--demo", "--fdr", "NaN"])
            .status
            .success()
    );
    assert!(
        !run_ferric(&["reaction", "drift", "--demo", "--fdr", "1.5"])
            .status
            .success()
    );
    assert!(
        !run_ferric(&["reaction", "drift", "--demo", "--ref-ppm", "inf"])
            .status
            .success()
    );
    // Invalid model / ref-conc
    assert!(
        !run_ferric(&["reaction", "fit", "--demo", "--model", "magic"])
            .status
            .success()
    );
    assert!(
        !run_ferric(&["reaction", "fit", "--demo", "--ref-conc", "-1.0"])
            .status
            .success()
    );
    // Invalid mcr rank / half window / inverted window
    assert!(!run_ferric(&["reaction", "mcr", "--demo", "--rank", "0"])
        .status
        .success());
    assert!(
        !run_ferric(&["reaction", "mcr", "--demo", "--ppm-lo", "2.0"])
            .status
            .success()
    );
    assert!(
        !run_ferric(&["reaction", "mcr", "--demo", "--ppm-lo", "8.0", "--ppm-hi", "2.0"])
            .status
            .success()
    );
    // Neither --in nor --demo on vtna / eyring
    assert!(!run_ferric(&["reaction", "vtna"]).status.success());
    assert!(!run_ferric(&["reaction", "eyring"]).status.success());
}
