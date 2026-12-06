//! Clean-room end-to-end CLI tests for assigned 2D/3D peak export:
//! assigned peak list export across `ferric assign` and `ferric pipeline`
//! (18-column TSV, per-experiment Sparky `.list` files, and NEF peak assignments).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use nmr_core::nef::read_nef_str;

fn ferric_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ferric"))
}

fn synthetic_seq_and_peaks() -> (&'static str, &'static str) {
    let seq = ">toy_peptide\nMGKVAL\n";
    let peaks = "\
# exp\tH\tN\tC\tsign\theight\tvolume\n\
HSQC\t8.250\t109.200\t.\t1\t950000\t9500000\n\
HSQC\t7.910\t119.800\t.\t1\t1100000\t11000000\n\
HSQC\t8.460\t121.400\t.\t1\t1050000\t10500000\n\
HSQC\t8.110\t123.600\t.\t1\t1020000\t10200000\n\
HSQC\t7.740\t125.100\t.\t1\t990000\t9900000\n\
HSQC\t9.750\t132.400\t.\t1\t180000\t1800000\n\
HNCACB\t8.250\t109.200\t45.100\t1\t420000\t4200000\n\
HNCACB\t8.250\t109.200\t55.400\t1\t240000\t2400000\n\
HNCACB\t8.250\t109.200\t17.200\t-1\t-210000\t-2100000\n\
HNCACB\t7.910\t119.800\t56.300\t1\t480000\t4800000\n\
HNCACB\t7.910\t119.800\t33.100\t-1\t-390000\t-3900000\n\
HNCACB\t7.910\t119.800\t45.100\t1\t290000\t2900000\n\
HNCACB\t8.460\t121.400\t62.400\t1\t460000\t4600000\n\
HNCACB\t8.460\t121.400\t32.800\t-1\t-370000\t-3700000\n\
HNCACB\t8.460\t121.400\t56.300\t1\t260000\t2600000\n\
HNCACB\t8.460\t121.400\t33.100\t-1\t-220000\t-2200000\n\
HNCACB\t8.110\t123.600\t52.600\t1\t470000\t4700000\n\
HNCACB\t8.110\t123.600\t19.000\t-1\t-380000\t-3800000\n\
HNCACB\t8.110\t123.600\t62.400\t1\t250000\t2500000\n\
HNCACB\t8.110\t123.600\t32.800\t-1\t-210000\t-2100000\n\
HNCACB\t7.740\t125.100\t55.100\t1\t450000\t4500000\n\
HNCACB\t7.740\t125.100\t42.300\t-1\t-350000\t-3500000\n\
HNCACB\t7.740\t125.100\t52.600\t1\t270000\t2700000\n\
HNCACB\t7.740\t125.100\t19.000\t-1\t-230000\t-2300000\n\
CBCACONH\t8.250\t109.200\t55.400\t1\t310000\t3100000\n\
CBCACONH\t8.250\t109.200\t17.200\t-1\t-260000\t-2600000\n\
CBCACONH\t7.910\t119.800\t45.100\t1\t340000\t3400000\n\
CBCACONH\t8.460\t121.400\t56.300\t1\t330000\t3300000\n\
CBCACONH\t8.460\t121.400\t33.100\t-1\t-280000\t-2800000\n\
CBCACONH\t8.110\t123.600\t62.400\t1\t320000\t3200000\n\
CBCACONH\t8.110\t123.600\t32.800\t-1\t-270000\t-2700000\n\
CBCACONH\t7.740\t125.100\t52.600\t1\t325000\t3250000\n\
CBCACONH\t7.740\t125.100\t19.000\t-1\t-265000\t-2650000\n\
HNCA\t7.910\t119.800\t56.300\t1\t410000\t4100000\n\
HNCA\t7.910\t119.800\t45.100\t1\t250000\t2500000\n\
HNCO\t7.910\t119.800\t174.100\t1\t650000\t6500000\n\
HNCO\t8.460\t121.400\t176.200\t1\t640000\t6400000\n\
HNCO\t8.110\t123.600\t175.400\t1\t630000\t6300000\n\
HNCO\t9.750\t132.400\t175.000\t1\t90000\t900000\n";
    (seq, peaks)
}

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(tag: &str) -> Self {
        let unique = format!(
            "{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let p = std::env::temp_dir().join(unique);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_cli_assign_and_pipeline_export_assigned_peaks_and_sparky_and_nef() {
    let dir = TempTestDir::new("ferric_assigned_peaks_cli_test");
    let seq_path = dir.path().join("toy.fasta");
    let peaks_path = dir.path().join("peaks.tsv");
    let (seq, peaks) = synthetic_seq_and_peaks();
    fs::write(&seq_path, seq).expect("write fasta");
    fs::write(&peaks_path, peaks).expect("write peaks");

    // 1. `ferric assign` default <prefix>_assigned_peaks.tsv + --sparky-peaks-dir + --nef-out
    let assign_prefix = dir.path().join("toy_out");
    let sparky_dir = dir.path().join("custom_sparky");
    let nef_out = dir.path().join("toy_out.nef");
    let out = Command::new(ferric_bin())
        .args([
            "assign",
            "--seq",
            seq_path.to_str().unwrap(),
            "--peaks",
            peaks_path.to_str().unwrap(),
            "--solver",
            "standard",
            "--runs",
            "6",
            "--steps",
            "500",
            "--out",
            assign_prefix.to_str().unwrap(),
            "--sparky-peaks-dir",
            sparky_dir.to_str().unwrap(),
            "--nef-out",
            nef_out.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric assign");
    assert!(
        out.status.success(),
        "ferric assign failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let default_ap_tsv = dir.path().join("toy_out_assigned_peaks.tsv");
    assert!(
        default_ap_tsv.is_file(),
        "default assigned peaks TSV must exist at {}",
        default_ap_tsv.display()
    );
    let tsv_txt = fs::read_to_string(&default_ap_tsv).expect("read assigned_peaks.tsv");
    let lines: Vec<&str> = tsv_txt.lines().collect();
    assert_eq!(
        lines.len(),
        peaks.lines().count(),
        "header + 1 row per peak"
    );
    assert_eq!(lines[0].split('\t').count(), 18);
    assert!(tsv_txt.contains("\tassigned\n") || tsv_txt.contains("\tassigned"));
    assert!(
        tsv_txt.contains("\tunassigned"),
        "orphan 9.75/132.4 peaks must stay labeled unassigned:\n{tsv_txt}"
    );
    assert!(tsv_txt.contains("K3CA"));
    assert!(tsv_txt.contains("G2CA"));

    for list_name in [
        "HSQC_assigned.list",
        "HNCACB_assigned.list",
        "CBCACONH_assigned.list",
        "HNCA_assigned.list",
        "HNCO_assigned.list",
    ] {
        let p = sparky_dir.join(list_name);
        assert!(p.is_file(), "expected Sparky list {}", p.display());
        let txt = fs::read_to_string(&p).expect("read sparky list");
        assert!(txt.contains("Assignment"));
        assert!(txt.contains("DataHeight"));
    }
    let hnco_sparky = fs::read_to_string(sparky_dir.join("HNCO_assigned.list")).unwrap();
    assert!(hnco_sparky.contains("G2C-K3N-H"));
    assert!(hnco_sparky.contains("?-?-?"));

    let nef_txt = fs::read_to_string(&nef_out).expect("read NEF");
    let nef_doc = read_nef_str(&nef_txt).expect("parse NEF");
    let hsqc_nef = nef_doc
        .peak_lists
        .iter()
        .find(|pl| pl.spectrum_name == "HSQC")
        .expect("HSQC NEF list");
    assert!(
        hsqc_nef
            .peaks
            .iter()
            .any(|p| p.sequence_codes == vec![Some(3), Some(3)]
                && p.atom_names == vec![Some("H".to_string()), Some("N".to_string())]),
        "HSQC NEF peaks must carry K3 H/N assignments: {:?}",
        hsqc_nef.peaks
    );
    let hnca_nef = nef_doc
        .peak_lists
        .iter()
        .find(|pl| pl.spectrum_name == "HNCA")
        .expect("HNCA NEF list");
    assert!(
        hnca_nef
            .peaks
            .iter()
            .any(|p| p.sequence_codes == vec![Some(3), Some(3), Some(2)]
                && p.atom_names
                    == vec![
                        Some("H".to_string()),
                        Some("N".to_string()),
                        Some("CA".to_string())
                    ]),
        "HNCA NEF peak must carry K3(H,N) -> G2(CA): {:?}",
        hnca_nef.peaks
    );

    // 2. Explicit `--assigned-peaks-out` overrides default filename
    let assign2_prefix = dir.path().join("custom_run");
    let custom_ap = dir.path().join("explicit/my_peaks.tsv");
    let out2 = Command::new(ferric_bin())
        .args([
            "assign",
            "--seq",
            seq_path.to_str().unwrap(),
            "--peaks",
            peaks_path.to_str().unwrap(),
            "--solver",
            "standard",
            "--runs",
            "6",
            "--steps",
            "500",
            "--out",
            assign2_prefix.to_str().unwrap(),
            "--assigned-peaks-out",
            custom_ap.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric assign --assigned-peaks-out");
    assert!(
        out2.status.success(),
        "ferric assign --assigned-peaks-out failed:\n{}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(custom_ap.is_file());
    assert!(!dir.path().join("custom_run_assigned_peaks.tsv").exists());

    // 3. `ferric pipeline` auto-writes `assigned_peaks.tsv` + `assigned_peaks_sparky/` + `result.nef`
    let pipe_dir = dir.path().join("pipe_out");
    let out3 = Command::new(ferric_bin())
        .args([
            "pipeline",
            "--seq",
            seq_path.to_str().unwrap(),
            "--peaks",
            peaks_path.to_str().unwrap(),
            "--solver",
            "standard",
            "--runs",
            "6",
            "--steps",
            "500",
            "--out-dir",
            pipe_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run ferric pipeline");
    assert!(
        out3.status.success(),
        "ferric pipeline failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out3.stdout),
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(pipe_dir.join("assigned_peaks.tsv").is_file());
    assert!(pipe_dir
        .join("assigned_peaks_sparky/HSQC_assigned.list")
        .is_file());
    assert!(pipe_dir
        .join("assigned_peaks_sparky/HNCACB_assigned.list")
        .is_file());
    assert!(pipe_dir
        .join("assigned_peaks_sparky/HNCO_assigned.list")
        .is_file());
    let pipe_nef =
        read_nef_str(&fs::read_to_string(pipe_dir.join("result.nef")).expect("read result.nef"))
            .expect("parse result.nef");
    assert!(pipe_nef
        .peak_lists
        .iter()
        .any(|pl| pl.spectrum_name == "HNCACB"
            && pl
                .peaks
                .iter()
                .any(|p| p.atom_names.len() == 3 && p.atom_names[2].is_some())));
}
