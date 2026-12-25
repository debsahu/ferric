//! Integration tests for clean-room XEASY & CARA `.prot` / `.peaks` interchange (`T36.1`).

use nmr_core::nef::{read_nef_str, write_nef_str};
use nmr_core::nmrstar::{read_star_str_all_atoms, Reference};
use nmr_core::peaks::{read_peaks_str, Peak};
use nmr_core::xeasy_io::{
    format_peaks, format_prot, from_nef_document, looks_like_prot_str, looks_like_xeasy_peaks_str,
    parse_peaks_str, parse_prot_str, to_nef_document, ProtList, XeasyPeakList,
    UNASSIGNED_SHIFT_SENTINEL,
};

#[test]
fn prot_parse_format_round_trip_with_sentinel_and_comments() {
    let raw = "\
# XEASY/CARA shift list fixture
# Collected at 298 K

   1   8.245   0.020   HN      1  # amide proton
   2 120.410   0.200   N       1
   3 999.000   0.000   CB      1  # unassigned sentinel
   4  54.320   0.150   CA      1
   5  -1.234   0.020   H      -2  # negative cloning tag residue
";
    let prot = parse_prot_str(raw).expect("parse .prot");
    assert_eq!(prot.entries.len(), 5);
    assert_eq!(prot.assigned_count(), 4);
    assert_eq!(prot.unassigned_count(), 1);
    assert_eq!(prot.comments.len(), 2);

    assert_eq!(prot.entries[0].atom_id, 1);
    assert_eq!(prot.entries[0].shift_ppm, Some(8.245));
    assert_eq!(prot.entries[0].atom_name, "HN");
    assert_eq!(prot.entries[0].comment.as_deref(), Some("amide proton"));

    assert_eq!(prot.entries[2].shift_ppm, None);
    assert_eq!(prot.entries[4].res_seq, -2);
    assert_eq!(prot.entries[4].shift_ppm, Some(-1.234));

    let formatted = format_prot(&prot);
    assert!(formatted.contains("999.000"));
    assert!(formatted.contains("# XEASY/CARA shift list fixture"));
    let reparsed = parse_prot_str(&formatted).expect("reparse formatted .prot");
    assert_eq!(reparsed, prot);

    // Converting to Reference skips 999.000 sentinel and normalizes HN -> H
    let ref_data = prot.to_reference().expect("to_reference");
    assert_eq!(ref_data.shifts.len(), 4);
    let idx_1 = ref_data.seq_ids.iter().position(|&s| s == 1).unwrap();
    assert_eq!(ref_data.shifts.get(&(idx_1, "H".to_string())), Some(&8.245));
    assert_eq!(
        ref_data.shifts.get(&(idx_1, "N".to_string())),
        Some(&120.410)
    );
    assert_eq!(
        ref_data.shifts.get(&(idx_1, "CB".to_string())),
        None,
        "999.000 sentinel must not leak into assigned shifts"
    );
    assert_eq!(UNASSIGNED_SHIFT_SENTINEL, 999.0);
}

#[test]
fn prot_to_star_to_nef_to_prot_lossless_round_trip() {
    let mut ref_data = Reference::new(
        vec!["MET".to_string(), "ALA".to_string(), "GLY".to_string()],
        vec![1, 2, 3],
    );
    ref_data.shifts.insert((0, "H".to_string()), 8.112);
    ref_data.shifts.insert((0, "N".to_string()), 119.345);
    ref_data.shifts.insert((0, "CA".to_string()), 55.120);
    ref_data.shifts.insert((1, "H".to_string()), 8.456);
    ref_data.shifts.insert((1, "N".to_string()), 123.789);
    ref_data.shifts.insert((1, "CA".to_string()), 52.340);
    ref_data.shifts.insert((1, "CB".to_string()), 18.910);
    ref_data.shifts.insert((2, "C".to_string()), 174.220);

    let prot1 = ProtList::from_reference(&ref_data);
    let prot1_text = format_prot(&prot1);
    let prot1_parsed = parse_prot_str(&prot1_text).expect("parse exported .prot");

    // Round-trip through NEF v1.1 text
    let nef_doc = to_nef_document("ubq_mini", &prot1_parsed, &[], None).expect("to_nef");
    let nef_text = write_nef_str(&nef_doc);
    let nef_reparsed = read_nef_str(&nef_text).expect("read_nef_str");
    let (prot2, _) = from_nef_document(&nef_reparsed).expect("from_nef");

    let ref2 = prot2.to_reference().expect("prot2 -> ref");
    assert_eq!(ref2.sequence, ref_data.sequence);
    assert_eq!(ref2.seq_ids, ref_data.seq_ids);
    assert_eq!(ref2.shifts.len(), ref_data.shifts.len());
    for (k, &expected) in &ref_data.shifts {
        let got = ref2.shifts.get(k).copied().expect("shift preserved");
        assert!(
            (got - expected).abs() < 1e-3,
            "mismatch for {k:?}: got {got}, expected {expected}"
        );
    }
    assert_eq!(prot2.entries.len(), prot1.entries.len());
    for (a, b) in prot1.entries.iter().zip(prot2.entries.iter()) {
        assert!((a.shift_err - b.shift_err).abs() < 1e-3);
    }

    // Also verify NMR-STAR fixture text round-trip
    let star_raw = "\
data_test
save_assigned_chem_shift_list_1
   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Entity_ID
      _Atom_chem_shift.Seq_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Val
      1 1 10 VAL H   8.321
      2 1 10 VAL N 121.654
      3 1 10 VAL CA 61.987
   stop_
save_
";
    let star_ref = read_star_str_all_atoms(star_raw, None).expect("read_star_str_all_atoms");
    let star_prot = ProtList::from_reference(&star_ref);
    let star_ref_back = parse_prot_str(&format_prot(&star_prot))
        .expect("reparse")
        .to_reference()
        .expect("to_reference");
    assert_eq!(star_ref_back.sequence, vec!["VAL".to_string()]);
    assert_eq!(star_ref_back.seq_ids, vec![10]);
    assert_eq!(star_ref_back.shifts.len(), 3);
}

#[test]
fn peaks_2d_3d_4d_parse_format_and_unassigned_tokens() {
    let raw_2d = "\
# Number of dimensions 2
#INAME 1 1H
#INAME 2 15N
#SPECTRUM HSQC
#FORMAT w1 w2
  1   8.2100 120.4000 1 U  1.250e+05  5.000e+02 e   1   2  # assigned
  2   7.9500 118.1000 1 U  9.500e+04  0.000e+00 r   0   -  # unassigned
";
    let pl2 = parse_peaks_str(raw_2d).expect("parse 2D");
    assert_eq!(pl2.ndim, 2);
    assert_eq!(pl2.axis_names, vec!["1H", "15N"]);
    assert_eq!(pl2.spectrum.as_deref(), Some("HSQC"));
    assert_eq!(pl2.header_comments.len(), 2);
    assert_eq!(pl2.peaks[0].assignments, vec![Some(1), Some(2)]);
    assert_eq!(pl2.peaks[1].assignments, vec![None, None]);
    let reparsed_2d = parse_peaks_str(&format_peaks(&pl2)).expect("reparse 2D");
    assert_eq!(reparsed_2d, pl2);

    let raw_3d = "\
# Number of dimensions 3
#INAME 1 HN
#INAME 2 N
#INAME 3 C
#SPECTRUM HNCACB
  1   8.2100 120.4000  54.3000 1 U  2.000e+05  1.000e+03 e   1   2   3
  2   8.2100 120.4000  18.9000 2 U -1.500e+05  1.000e+03 e   1   2   -
";
    let pl3 = parse_peaks_str(raw_3d).expect("parse 3D");
    assert_eq!(pl3.ndim, 3);
    assert_eq!(pl3.peaks.len(), 2);
    let pks3 = pl3.to_peaks(None).expect("to_peaks 3D");
    assert_eq!(pks3[0].exp, "HNCACB");
    assert_eq!(pks3[0].sign, 1);
    assert_eq!(pks3[1].sign, -1);
    assert_eq!(pks3[1].volume, Some(150_000.0));
    assert_eq!(pks3[1].c, Some(18.9));

    let raw_4d = "\
# Number of dimensions 4
#INAME 1 1H
#INAME 2 15N
#INAME 3 13C
#INAME 4 1H
#SPECTRUM NOESY4D
  1   8.2100 120.4000  42.1000   1.2500 1 U  4.200e+04  2.000e+02 e   1   2   0   -  # 4D crosspeak
";
    let pl4 = parse_peaks_str(raw_4d).expect("parse 4D");
    assert_eq!(pl4.ndim, 4);
    assert_eq!(pl4.peaks[0].coords, vec![8.21, 120.4, 42.1, 1.25]);
    assert_eq!(pl4.peaks[0].assignments, vec![Some(1), Some(2), None, None]);
    let reparsed_4d = parse_peaks_str(&format_peaks(&pl4)).expect("reparse 4D");
    assert_eq!(reparsed_4d, pl4);
    let pks4 = pl4.to_peaks(None).expect("to_peaks 4D");
    assert_eq!(pks4[0].h2, Some(1.25));
    assert_eq!(pks4[0].c, Some(42.1));
}

#[test]
fn peak_tsv_and_nef_assigned_peak_round_trip() {
    let peaks = vec![
        Peak::triple("HNCACB", 8.2104, 120.412, 54.321, 1).with_intensity(1000.0, Some(5000.0)),
        Peak::triple("HNCACB", 8.2104, 120.412, 18.905, -1).with_intensity(800.0, None),
        Peak::triple("HNCA", 7.9912, 118.234, 58.111, -1),
    ];

    let grouped = XeasyPeakList::from_peaks_grouped(&peaks).expect("from_peaks_grouped");
    assert_eq!(grouped.len(), 2);
    let mut restored = Vec::new();
    for g in &grouped {
        let reparsed = parse_peaks_str(&format_peaks(g)).expect("reparse grouped");
        restored.extend(reparsed.to_peaks(None).expect("to_peaks"));
    }
    assert_eq!(restored.len(), peaks.len());
    for (a, b) in peaks.iter().zip(restored.iter()) {
        assert_eq!(a.exp, b.exp);
        assert!((a.h - b.h).abs() < 1e-4);
        assert!((a.n - b.n).abs() < 1e-3);
        assert_eq!(a.sign, b.sign);
        assert_eq!(a.volume, b.volume);
        assert_eq!(a.height, b.height);
    }

    // TSV sanity check using peaks.rs parser
    let tsv = "\
experiment\tH\tN\tC\tsign\theight\tvolume
HSQC\t8.1200\t121.300\t.\t1\t.\t1234.50
";
    let parsed_tsv = read_peaks_str(tsv).expect("read_peaks_str");
    let xl = XeasyPeakList::from_peaks("HSQC", &parsed_tsv).expect("from_peaks");
    let back = xl.to_peaks(None).expect("to_peaks");
    assert_eq!(back[0].exp, "HSQC");
    assert!((back[0].h - 8.12).abs() < 1e-4);
    assert!((back[0].n - 121.3).abs() < 1e-3);
    assert_eq!(back[0].volume, Some(1234.5));

    // Assigned .prot + .peaks <-> NEF preserves peak dimension assignments
    let prot = parse_prot_str(
        "\
# FERRIC-SEQ 1:ALA
  1   8.210   0.020   H   1
  2 120.400   0.200   N   1
",
    )
    .unwrap();
    let pks = parse_peaks_str(
        "\
# Number of dimensions 2
#INAME 1 1H
#INAME 2 15N
#SPECTRUM HSQC
  1   8.2100 120.4000 1 U  1.000e+04  0.000e+00 e   1   2
",
    )
    .unwrap();
    let doc = to_nef_document("assigned_demo", &prot, &[pks], None).expect("to_nef");
    assert_eq!(
        doc.peak_lists[0].peaks[0].sequence_codes,
        vec![Some(1), Some(1)]
    );
    assert_eq!(
        doc.peak_lists[0].peaks[0].atom_names,
        vec![Some("H".to_string()), Some("N".to_string())]
    );
    let (_, back_lists) = from_nef_document(&doc).expect("from_nef");
    assert_eq!(back_lists[0].peaks[0].assignments, vec![Some(1), Some(2)]);
}

#[test]
fn sniff_helpers_and_adversarial_error_cases() {
    assert!(looks_like_prot_str("  1  8.210  0.020  H  1\n"));
    assert!(!looks_like_prot_str("HSQC\t8.21\t120.4\t.\t1\n"));
    assert!(looks_like_xeasy_peaks_str(
        "# Number of dimensions 3\n#INAME 1 H\n"
    ));
    assert!(!looks_like_xeasy_peaks_str("# just a comment\n1 2 3\n"));

    // Bad dimension counts
    for bad in ["1", "5", "0", "abc"] {
        let txt = format!("# Number of dimensions {bad}\n");
        let err = parse_peaks_str(&txt).expect_err("must reject bad dimension count");
        assert!(err.contains("line 1"), "missing line number: {err}");
    }

    // Missing dimension header
    assert!(parse_peaks_str("1 8.2 120.4 1 U 100 0 e 0 0\n").is_err());

    // Wrong column count
    let bad_cols = "# Number of dimensions 2\n1 8.2 120.4 1 U 100 0 e 0\n";
    let err = parse_peaks_str(bad_cols).expect_err("must reject wrong col count");
    assert!(err.contains("line 2"));

    // NaN / Inf coordinates & volume
    for bad_num in ["NaN", "inf", "-inf"] {
        let txt = format!("# Number of dimensions 2\n1 {bad_num} 120.4 1 U 100 0 e 0 0\n");
        assert!(parse_peaks_str(&txt).is_err());
        let ptxt = format!("1 {bad_num} 0.02 H 1\n");
        assert!(parse_prot_str(&ptxt).is_err());
    }

    // .prot wrong column count, zero atom_id, negative uncertainty
    assert!(parse_prot_str("1 8.2 0.02 H\n").is_err());
    assert!(parse_prot_str("0 8.2 0.02 H 1\n").is_err());
    assert!(parse_prot_str("1 8.2 -0.02 H 1\n").is_err());

    // Excessive residue span DoS guard
    let span_prot = parse_prot_str("1 8.2 0.02 H 1\n2 8.3 0.02 H 500000\n").unwrap();
    assert!(span_prot.to_reference().is_err());
}
