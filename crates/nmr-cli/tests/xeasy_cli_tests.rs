//! End-to-end CLI tests for `ferric xeasy-import` and `ferric xeasy-export` (`T36.1` R2).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use nmr_core::nef::{
    read_nef_file, write_nef_file, NefDocument, NefPeak, NefPeakList, NefSpectrumDimension,
};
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
fn xeasy_import_with_seq_documented_layout_and_export_round_trip() {
    let dir = temp_dir("roundtrip_r2");
    let prot_in = dir.join("shifts.prot");
    let seq_in = dir.join("protein.seq");
    let peaks_in = dir.join("hncacb.peaks");
    let out_star = dir.join("shifts.str");
    let out_peaks_tsv = dir.join("peaks.tsv");
    let out_nef = dir.join("project.nef");

    fs::write(&seq_in, "ALA 1\nGLY 2\n").unwrap();
    fs::write(
        &prot_in,
        "\
   101   8.210   0.020   HN      1
   205 120.400   0.200   N       1
   309 999.000   0.000   CB      1
   410  52.100   0.150   CA      1
   511   8.450   0.020   H       2
   612 109.200   0.200   N       2
",
    )
    .unwrap();

    // Documented layout with unused integer `0`, permuted 13C/15N/1H order, and continuation line
    fs::write(
        &peaks_in,
        "\
# Number of dimensions 3
#INAME 1 13C
#INAME 2 15N
#INAME 3 1H
#SPECTRUM HNCACB
   1  52.100 120.400   8.210 1 U  1.234567e+06  5.000e+02 r   0 410 205 101  # height=0.0012
                                                               410 612 511  #VC 0 #QU 0.85
   2  18.500 120.400   8.210 2 T -9.000000e+04  5.000e+02 r   0   - 205 101
",
    )
    .unwrap();

    let status = Command::new(ferric_bin())
        .args([
            "xeasy-import",
            "--prot",
            prot_in.to_str().unwrap(),
            "--seq",
            seq_in.to_str().unwrap(),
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
    assert!(
        (tsv_peaks[0].h - 8.21).abs() < 1e-4 && (tsv_peaks[0].c.unwrap() - 52.1).abs() < 1e-3,
        "permuted 13C,15N,1H coordinates must map accurately"
    );
    assert_eq!(tsv_peaks[1].sign, -1);

    let nef = read_nef_file(&out_nef).expect("read out_nef");
    let axes: Vec<&str> = nef.peak_lists[0]
        .dimensions
        .iter()
        .map(|d| d.axis_code.as_str())
        .collect();
    assert_eq!(axes, vec!["13C", "15N", "1H"]);
    assert_eq!(
        nef.peak_lists[0].peaks.len(),
        3,
        "primary + continuation + second peak"
    );

    // Export back from NEF -> verify original atom IDs + 999.000 sentinel + continuation survive
    let prot_from_nef = dir.join("from_nef.prot");
    let peaks_from_nef = dir.join("from_nef.peaks");
    let st_nef = Command::new(ferric_bin())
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
        st_nef.status.success(),
        "xeasy-export --nef failed: {}",
        String::from_utf8_lossy(&st_nef.stderr)
    );
    let p_nef = read_prot(&prot_from_nef).expect("read prot_from_nef");
    assert_eq!(p_nef.entries[0].atom_id, 101);
    assert_eq!(p_nef.unassigned_count(), 1);
    let pk_nef = read_xeasy_peaks(&peaks_from_nef).expect("read peaks_from_nef");
    assert_eq!(pk_nef.peaks.len(), 2);
    assert_eq!(pk_nef.peaks[0].alt_assignments.len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn xeasy_export_duplicate_experiment_names_use_unique_filenames() {
    let dir = temp_dir("dup_names");
    let nef_in = dir.join("two_hncacb.nef");
    let out_peaks = dir.join("two.peaks");

    let mut doc = NefDocument::new("two_lists");
    doc.molecular_system = nmr_core::nef::NefMolecularSystem {
        residues: vec![nmr_core::nef::NefSequenceResidue {
            chain_code: "A".to_string(),
            sequence_code: 1,
            insertion_code: None,
            residue_name: "ALA".to_string(),
            linking: "single".to_string(),
            residue_variant: None,
            cis_peptide: None,
        }],
    };
    let make_list = |name: &str, peaks: Vec<NefPeak>| NefPeakList {
        spectrum_name: name.to_string(),
        experiment_classification: None,
        experiment_type: Some("HNCACB".to_string()),
        chemical_shift_list: "default".to_string(),
        dimensions: vec![
            NefSpectrumDimension::ppm_axis(1, "1H", 600.13, true),
            NefSpectrumDimension::ppm_axis(2, "15N", 60.81, false),
            NefSpectrumDimension::ppm_axis(3, "13C", 150.90, false),
        ],
        peaks,
    };
    doc.peak_lists.push(make_list(
        "HNCACB",
        vec![
            NefPeak::unassigned(1, 1, vec![8.1, 120.0, 54.0], None, Some(100.0), None),
            NefPeak::unassigned(2, 2, vec![8.2, 121.0, 55.0], None, Some(110.0), None),
            NefPeak::unassigned(3, 3, vec![8.3, 122.0, 56.0], None, Some(120.0), None),
        ],
    ));
    doc.peak_lists.push(make_list(
        "HNCACB",
        vec![NefPeak::unassigned(
            1,
            1,
            vec![8.4, 123.0, 57.0],
            None,
            Some(90.0),
            None,
        )],
    ));
    write_nef_file(&nef_in, &doc).expect("write two_hncacb.nef");

    let st = Command::new(ferric_bin())
        .args([
            "xeasy-export",
            "--nef",
            nef_in.to_str().unwrap(),
            "--out-peaks",
            out_peaks.to_str().unwrap(),
        ])
        .output()
        .expect("run xeasy-export dup names");
    assert!(
        st.status.success(),
        "xeasy-export failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    let f1 = dir.join("two_HNCACB_1.peaks");
    let f2 = dir.join("two_HNCACB_2.peaks");
    assert!(f1.is_file(), "expected {}", f1.display());
    assert!(f2.is_file(), "expected {}", f2.display());
    assert_eq!(read_xeasy_peaks(&f1).unwrap().peaks.len(), 3);
    assert_eq!(read_xeasy_peaks(&f2).unwrap().peaks.len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn xeasy_import_warns_on_unk_residues() {
    let dir = temp_dir("unk_warn");
    let prot_in = dir.join("no_names.prot");
    fs::write(&prot_in, "  1  8.210  0.020  H  1\n").unwrap();

    let out = Command::new(ferric_bin())
        .args(["xeasy-import", "--prot", prot_in.to_str().unwrap()])
        .output()
        .expect("run xeasy-import");
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("UNK"),
        "expected UNK warning on stderr, got: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn xeasy_import_rejects_unlabelled_with_exp_and_accepts_axes() {
    let dir = temp_dir("r3_axes");
    let prot_in = dir.join("s.prot");
    let peaks_in = dir.join("q.peaks");
    let out_tsv = dir.join("q.tsv");

    fs::write(
        &prot_in,
        "  1  8.875  0.020  HN  1 ALA\n  2 119.917  0.200  N  1 ALA\n",
    )
    .unwrap();
    fs::write(
        &peaks_in,
        "\
# Number of dimensions 3
#INAME 1 ?
#INAME 2 ?
#INAME 3 ?
   1 119.917   4.120   8.875 1 U  1.000e+05  0.000e+00 e   0   0   0   0
",
    )
    .unwrap();

    let bad = Command::new(ferric_bin())
        .args([
            "xeasy-import",
            "--prot",
            prot_in.to_str().unwrap(),
            "--peaks",
            peaks_in.to_str().unwrap(),
            "--exp",
            "NOESY15N",
            "--out-peaks",
            out_tsv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !bad.status.success(),
        "must reject ?-labelled list with --exp alone"
    );
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_err.contains("--axes"),
        "expected --axes in error: {bad_err}"
    );

    let good = Command::new(ferric_bin())
        .args([
            "xeasy-import",
            "--prot",
            prot_in.to_str().unwrap(),
            "--peaks",
            peaks_in.to_str().unwrap(),
            "--exp",
            "NOESY15N",
            "--axes",
            "N,h,H",
            "--out-peaks",
            out_tsv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        good.status.success(),
        "failed with --axes N,h,H: {}",
        String::from_utf8_lossy(&good.stderr)
    );
    let pks = read_peaks(&out_tsv).unwrap();
    assert!((pks[0].h - 8.875).abs() < 1e-4);
    assert!((pks[0].n - 119.917).abs() < 1e-3);
    assert!((pks[0].h2.unwrap() - 4.120).abs() < 1e-4);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn xeasy_cli_rejects_invalid_invocations() {
    assert!(!Command::new(ferric_bin())
        .args(["xeasy-import"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(!Command::new(ferric_bin())
        .args(["xeasy-export"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(!Command::new(ferric_bin())
        .args(["xeasy-export", "--star", "a.str", "--nef", "b.nef"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(!Command::new(ferric_bin())
        .args(["xeasy-import", "--bogus"])
        .output()
        .unwrap()
        .status
        .success());
}
