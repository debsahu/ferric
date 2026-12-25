//! End-to-end CLI tests for `ferric xeasy-import` and `ferric xeasy-export` (`T36.1`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use nmr_core::nef::read_nef_file;
use nmr_core::nmrstar::read_star_all_atoms;
use nmr_core::peaks::read_peaks;
use nmr_core::xeasy_io::{read_prot, read_xeasy_peaks};

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ferric_xeasy_cli_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn xeasy_import_and_export_round_trip() {
    let dir = temp_dir("roundtrip");
    let prot_in = dir.join("shifts.prot");
    let peaks_in = dir.join("hncacb.peaks");
    let out_star = dir.join("shifts.str");
    let out_peaks_tsv = dir.join("peaks.tsv");
    let out_nef = dir.join("project.nef");

    fs::write(
        &prot_in,
        "\
# FERRIC-SEQ 1:ALA 2:GLY
   1   8.210   0.020   HN      1
   2 120.400   0.200   N       1
   3 999.000   0.000   CB      1
   4  52.100   0.150   CA      1
   5   8.450   0.020   H       2
   6 109.200   0.200   N       2
",
    )
    .unwrap();

    fs::write(
        &peaks_in,
        "\
# Number of dimensions 3
#INAME 1 1H
#INAME 2 15N
#INAME 3 13C
#SPECTRUM HNCACB
   1   8.2100 120.4000  52.1000 1 U  1.200e+05  5.000e+02 e   1   2   4
   2   8.2100 120.4000  18.5000 2 U -9.000e+04  5.000e+02 e   1   2   -
",
    )
    .unwrap();

    let status = Command::new(ferric_bin())
        .args([
            "xeasy-import",
            "--prot",
            prot_in.to_str().unwrap(),
            "--peaks",
            peaks_in.to_str().unwrap(),
            "--out-star",
            out_star.to_str().unwrap(),
            "--out-peaks",
            out_peaks_tsv.to_str().unwrap(),
            "--out-nef",
            out_nef.to_str().unwrap(),
        ])
        .output()
        .expect("run xeasy-import");
    assert!(
        status.status.success(),
        "xeasy-import failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );

    let star = read_star_all_atoms(&out_star, None).expect("read out_star");
    assert_eq!(star.sequence, vec!["ALA".to_string(), "GLY".to_string()]);
    assert_eq!(star.shifts.len(), 5);

    let tsv_peaks = read_peaks(&out_peaks_tsv).expect("read out_peaks_tsv");
    assert_eq!(tsv_peaks.len(), 2);
    assert_eq!(tsv_peaks[0].exp, "HNCACB");
    assert_eq!(tsv_peaks[1].sign, -1);

    let nef = read_nef_file(&out_nef).expect("read out_nef");
    assert_eq!(nef.peak_lists.len(), 1);
    assert_eq!(nef.peak_lists[0].peaks.len(), 2);

    // Export from STAR + TSV
    let prot_from_star = dir.join("from_star.prot");
    let peaks_from_star = dir.join("from_star.peaks");
    let st2 = Command::new(ferric_bin())
        .args([
            "xeasy-export",
            "--star",
            out_star.to_str().unwrap(),
            "--peaks",
            out_peaks_tsv.to_str().unwrap(),
            "--out-prot",
            prot_from_star.to_str().unwrap(),
            "--out-peaks",
            peaks_from_star.to_str().unwrap(),
        ])
        .output()
        .expect("run xeasy-export --star");
    assert!(
        st2.status.success(),
        "xeasy-export --star failed: {}",
        String::from_utf8_lossy(&st2.stderr)
    );
    let p_back = read_prot(&prot_from_star).expect("read prot_from_star");
    assert_eq!(p_back.assigned_count(), 5);
    let pk_back = read_xeasy_peaks(&peaks_from_star).expect("read peaks_from_star");
    assert_eq!(pk_back.ndim, 3);
    assert_eq!(pk_back.peaks.len(), 2);

    // Export from NEF (without explicit --peaks)
    let prot_from_nef = dir.join("from_nef.prot");
    let peaks_from_nef = dir.join("from_nef.peaks");
    let st3 = Command::new(ferric_bin())
        .args([
            "xeasy-export",
            "--nef",
            out_nef.to_str().unwrap(),
            "--out-prot",
            prot_from_nef.to_str().unwrap(),
            "--out-peaks",
            peaks_from_nef.to_str().unwrap(),
        ])
        .output()
        .expect("run xeasy-export --nef");
    assert!(
        st3.status.success(),
        "xeasy-export --nef failed: {}",
        String::from_utf8_lossy(&st3.stderr)
    );
    let p_nef = read_prot(&prot_from_nef).expect("read prot_from_nef");
    assert_eq!(p_nef.assigned_count(), 5);
    let pk_nef = read_xeasy_peaks(&peaks_from_nef).expect("read peaks_from_nef");
    assert_eq!(pk_nef.peaks.len(), 2);
    assert_eq!(pk_nef.peaks[0].assignments[0], Some(1));

    // Experiment override flag test
    let override_tsv = dir.join("override.tsv");
    let st4 = Command::new(ferric_bin())
        .args([
            "xeasy-import",
            "--prot",
            prot_in.to_str().unwrap(),
            "--peaks",
            peaks_in.to_str().unwrap(),
            "--exp",
            "HNCA",
            "--out-peaks",
            override_tsv.to_str().unwrap(),
        ])
        .output()
        .expect("run xeasy-import --exp");
    assert!(st4.status.success());
    let ov_pks = read_peaks(&override_tsv).expect("read override_tsv");
    assert!(ov_pks.iter().all(|p| p.exp == "HNCA"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn xeasy_cli_rejects_invalid_invocations() {
    // Missing --prot
    let out = Command::new(ferric_bin())
        .args(["xeasy-import"])
        .output()
        .expect("run");
    assert!(!out.status.success());

    // Neither --star nor --nef
    let out2 = Command::new(ferric_bin())
        .args(["xeasy-export"])
        .output()
        .expect("run");
    assert!(!out2.status.success());

    // Both --star and --nef
    let out3 = Command::new(ferric_bin())
        .args(["xeasy-export", "--star", "a.str", "--nef", "b.nef"])
        .output()
        .expect("run");
    assert!(!out3.status.success());

    // Unknown flag
    let out4 = Command::new(ferric_bin())
        .args(["xeasy-import", "--bogus"])
        .output()
        .expect("run");
    assert!(!out4.status.success());
}
