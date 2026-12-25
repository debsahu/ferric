//! Integration tests for clean-room XEASY & CARA `.prot` / `.peaks` interchange (`T36.1` R2).
//!
//! All fixtures are self-authored directly from the published Bartels et al. (1995) and
//! open XEASY/CARA format descriptions (never generated from `format_peaks` output).

use nmr_core::nef::{
    read_nef_str, write_nef_str, NefAssignedShift, NefMolecularSystem, NefSequenceResidue,
    NefShiftList,
};
use nmr_core::nmrstar::{read_star_str_all_atoms, Reference};
use nmr_core::peaks::Peak;
use nmr_core::xeasy_io::{
    classify_axis_nucleus, format_peaks, format_prot, from_nef_document_with_warnings,
    looks_like_prot_str, looks_like_xeasy_peaks_str, parse_peaks_str, parse_prot_str,
    to_nef_document_with_warnings, unique_peak_list_filenames, AxisNucleus, ProtList,
    XeasyPeakList, UNASSIGNED_SHIFT_SENTINEL,
};

#[test]
fn b1_all_four_public_peaks_layouts_and_b2_continuation_lines() {
    // 1. Documented layout: unused integer column `0` between int_method and a1..an
    let doc_layout = "\
# Number of dimensions 2
#INAME 1 1H
#INAME 2 15N
#SPECTRUM HSQC
   1   8.210 120.400 1 U  1.234567e+06  5.000e+02 r   0   101   205  # primary
                                                          102   206  #VC 0 #QU 0.85 #SUP 0.90
                                                          103   207  #VC 1 #QU 0.40
";
    let pl_doc = parse_peaks_str(doc_layout).expect("parse documented layout + continuations");
    assert_eq!(pl_doc.ndim, 2);
    assert_eq!(pl_doc.peaks.len(), 1);
    let pk = &pl_doc.peaks[0];
    assert_eq!(pk.int_method, "r");
    assert_eq!(pk.spec_code, "U");
    assert_eq!(pk.unused_int, 0);
    assert_eq!(pk.assignments, vec![Some(101), Some(205)]);
    assert_eq!(pk.alt_assignments.len(), 2);
    assert_eq!(
        pk.alt_assignments[0].assignments,
        vec![Some(102), Some(206)]
    );
    assert_eq!(
        pk.alt_assignments[0].comment.as_deref(),
        Some("VC 0 #QU 0.85 #SUP 0.90")
    );
    assert_eq!(
        pk.alt_assignments[1].assignments,
        vec![Some(103), Some(207)]
    );

    // R2 test #2: verify format_peaks emits the unused integer column in the EXACT documented slot
    let written = format_peaks(&pl_doc);
    let first_data_line = written
        .lines()
        .find(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .expect("data line");
    let data_tokens: Vec<&str> = first_data_line
        .split_once('#')
        .map(|(l, _)| l)
        .unwrap_or(first_data_line)
        .split_whitespace()
        .collect();
    assert_eq!(
        data_tokens.len(),
        11,
        "2D documented row must have 2*2+7=11 tokens, got {data_tokens:?}"
    );
    assert_eq!(data_tokens[7], "r", "integration method slot");
    assert_eq!(data_tokens[8], "0", "documented unused integer slot");
    assert_eq!(data_tokens[9], "101", "first atom id slot");
    assert_eq!(data_tokens[10], "205", "second atom id slot");

    // 2. Trailing zero layout: `0 a1..an 0`
    let trailing_zero = "\
# Number of dimensions 3
#INAME 1 1H
#INAME 2 15N
#INAME 3 13C
#SPECTRUM HNCACB
   7   8.210 120.400  54.300 2 T -1.234567e+06  1.000e+02 r   0   10   20   30   0
";
    let pl_tz = parse_peaks_str(trailing_zero).expect("parse trailing-zero layout");
    assert_eq!(pl_tz.peaks[0].spec_code, "T");
    assert_eq!(pl_tz.peaks[0].int_method, "r");
    assert_eq!(pl_tz.peaks[0].unused_int, 0);
    assert_eq!(
        pl_tz.peaks[0].assignments,
        vec![Some(10), Some(20), Some(30)]
    );
    assert_eq!(pl_tz.peaks[0].trailing_int, Some(0));
    assert!((pl_tz.peaks[0].volume + 1_234_567.0).abs() < 1e-2);

    // 3. Text assignments plus tags + dashes
    let text_assign = "\
# Number of dimensions 3
#INAME 1 HN
#INAME 2 H
#INAME 3 N
#SPECTRUM NOESY15N
   1   8.210   4.320 120.400 1 U  2.500000e+05  0.000e+00 e   0   H.A2  H.A3  N.A4  #MAP 403
   2   7.950   2.150 118.200 1 U  1.500000e+05  0.000e+00 e   0   -     -     -
";
    let pl_txt = parse_peaks_str(text_assign).expect("parse text-assignment layout");
    assert_eq!(
        pl_txt.peaks[0].text_assignments,
        vec![
            Some("H.A2".to_string()),
            Some("H.A3".to_string()),
            Some("N.A4".to_string())
        ]
    );
    assert_eq!(pl_txt.peaks[0].comment.as_deref(), Some("MAP 403"));
    assert_eq!(pl_txt.peaks[1].assignments, vec![None, None, None]);
    assert_eq!(pl_txt.peaks[1].text_assignments, vec![None, None, None]);

    // 4. Short unassigned row ending right after vol_err
    let short_row = "\
# Number of dimensions 2
#INAME 1 1H
#INAME 2 15N
#SPECTRUM HSQC
   1   8.123 121.456 1 U  5.000e+04  2.500e+02
";
    let pl_short = parse_peaks_str(short_row).expect("parse short unassigned row");
    assert_eq!(pl_short.peaks[0].int_method, "-");
    assert_eq!(pl_short.peaks[0].unused_int, 0);
    assert_eq!(pl_short.peaks[0].assignments, vec![None, None]);
}

#[test]
fn b4_permuted_axis_orders_and_4d_preservation() {
    // 3D permuted: 13C, 15N, 1H (no #SPECTRUM)
    let p3 = "\
# Number of dimensions 3
#INAME 1 13C
#INAME 2 15N
#INAME 3 1H
   1  54.300 120.400   8.210 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let pks3 = parse_peaks_str(p3).unwrap().to_peaks(None).unwrap();
    assert!((pks3[0].h - 8.21).abs() < 1e-4);
    assert!((pks3[0].n - 120.4).abs() < 1e-3);
    assert!((pks3[0].c.unwrap() - 54.3).abs() < 1e-3);

    // 2D permuted: 15N, 1H (no #SPECTRUM)
    let p2 = "\
# Number of dimensions 2
#INAME 1 15N
#INAME 2 1H
   1 120.400   8.210 1 U  1.000e+05  0.000e+00 e   0   0   0
";
    let pks2 = parse_peaks_str(p2).unwrap().to_peaks(None).unwrap();
    assert_eq!(pks2[0].exp, "HSQC");
    assert!((pks2[0].h - 8.21).abs() < 1e-4);
    assert!((pks2[0].n - 120.4).abs() < 1e-3);

    // 4D permuted via generic axis-format header: H, C, HN, N (no #SPECTRUM)
    let p4 = "\
# Number of dimensions 4
#AXISFORMAT H C HN N
   1   1.250  42.100   8.210 120.400 1 U  4.200e+04  2.000e+02 e   0   0   0   0   0
";
    let pks4 = parse_peaks_str(p4).unwrap().to_peaks(None).unwrap();
    assert_eq!(pks4[0].exp, "NOESY4D");
    assert!((pks4[0].h - 8.21).abs() < 1e-4);
    assert!((pks4[0].n - 120.4).abs() < 1e-3);
    assert!((pks4[0].c.unwrap() - 42.1).abs() < 1e-3);
    assert!((pks4[0].h2.unwrap() - 1.25).abs() < 1e-4);

    // Re-exporting that 4D Peak MUST stay 4D (never drop a dimension to 3D!)
    let re_4d = XeasyPeakList::from_peaks("NOESY4D", &pks4).unwrap();
    assert_eq!(re_4d.ndim, 4);
    let reparsed = parse_peaks_str(&format_peaks(&re_4d)).unwrap();
    assert_eq!(reparsed.ndim, 4);
    assert_eq!(reparsed.peaks[0].coords.len(), 4);

    // Permuted 3D with #SPECTRUM override
    let p3_spec = "\
# Number of dimensions 3
#INAME 1 13C
#INAME 2 15N
#INAME 3 1H
#SPECTRUM HNCACB
   1  18.900 120.400   8.210 2 U -5.000e+04  1.000e+02 r   0   0   0   0
";
    let pks3s = parse_peaks_str(p3_spec).unwrap().to_peaks(None).unwrap();
    assert_eq!(pks3s[0].exp, "HNCACB");
    assert!((pks3s[0].h - 8.21).abs() < 1e-4);
    assert!((pks3s[0].c.unwrap() - 18.9).abs() < 1e-3);
    assert_eq!(pks3s[0].sign, -1);

    // Ambiguous w1, w2 without #SPECTRUM must fail explicitly
    let amb = "\
# Number of dimensions 2
#INAME 1 w1
#INAME 2 w2
   1 8.21 120.4 1 U 1.0e4 0.0 e 0 0 0
";
    assert!(parse_peaks_str(amb).unwrap().to_peaks(None).is_err());
}

#[test]
fn b5_nef_nucleus_classification_for_hn_hc_n_c_isotopes() {
    assert_eq!(classify_axis_nucleus("HN"), AxisNucleus::H1);
    assert_eq!(classify_axis_nucleus("HC"), AxisNucleus::H1);
    assert_eq!(classify_axis_nucleus("1H"), AxisNucleus::H1);
    assert_eq!(classify_axis_nucleus("N"), AxisNucleus::N15);
    assert_eq!(classify_axis_nucleus("15N"), AxisNucleus::N15);
    assert_eq!(classify_axis_nucleus("C"), AxisNucleus::C13);
    assert_eq!(classify_axis_nucleus("13C"), AxisNucleus::C13);
    assert_eq!(classify_axis_nucleus("w1"), AxisNucleus::Unknown);

    let prot = parse_prot_str(
        "\
 101   8.210   0.020   HN      1 ALA A
 205 120.400   0.200   N       1 ALA A
 309  54.300   0.150   CA      1 ALA A
 410   4.120   0.020   HC      1 ALA A
 511 999.000   0.000   CB      1 ALA A
",
    )
    .expect("parse 7-col .prot");

    let pks = parse_peaks_str(
        "\
# Number of dimensions 3
#INAME 1 HN
#INAME 2 N
#INAME 3 C
#SPECTRUM HNCACB
   1   8.210 120.400  54.300 1 U  1.234567e+06  1.000e+02 r   0 101 205 309  # height=0.0012
                                                               410 205 309  #VC 0 #QU 0.85
   2   8.210 120.400  18.900 2 T -5.000000e+04  1.000e+02 r   0 101 205 999
",
    )
    .expect("parse peaks with HN/N/C, alt assignment, and dangling atom ID 999");

    let (doc, warnings) =
        to_nef_document_with_warnings("nucleus_test", &prot, &[pks], None).expect("to_nef");
    let axes: Vec<&str> = doc.peak_lists[0]
        .dimensions
        .iter()
        .map(|d| d.axis_code.as_str())
        .collect();
    assert_eq!(axes, vec!["1H", "15N", "13C"]);
    assert!(
        warnings.iter().any(|w| w.contains("999")),
        "missing atom_id 999 must warn: {warnings:?}"
    );

    // Round-trip through NEF text: verify S1 (atom_id 101/205/309/410/511 + 999.000),
    // B2 (continuation alt assignment), and S3 (volume/height/r/T) survive!
    let nef_txt = write_nef_str(&doc);
    let reparsed = read_nef_str(&nef_txt).expect("read_nef_str");
    let (prot_back, lists_back, _) = from_nef_document_with_warnings(&reparsed).expect("from_nef");

    assert_eq!(prot_back.entries.len(), 5);
    assert_eq!(prot_back.entries[0].atom_id, 101);
    assert_eq!(prot_back.entries[1].atom_id, 205);
    assert_eq!(prot_back.entries[4].atom_id, 511);
    assert_eq!(prot_back.entries[4].shift_ppm, None);

    let pk_back = &lists_back[0].peaks[0];
    assert_eq!(pk_back.int_method, "r");
    assert_eq!(pk_back.assignments, vec![Some(101), Some(205), Some(309)]);
    assert_eq!(pk_back.alt_assignments.len(), 1);
    assert_eq!(
        pk_back.alt_assignments[0].assignments,
        vec![Some(410), Some(205), Some(309)]
    );
    assert_eq!(lists_back[0].peaks[1].spec_code, "T");
    assert!(
        pk_back.comment.as_deref().unwrap_or("").contains("0.0012"),
        "height=0.0012 must not truncate to 0.00, got {:?}",
        pk_back.comment
    );
    assert!((pk_back.volume - 1_234_567.0).abs() < 1e-1);
    assert_eq!(UNASSIGNED_SHIFT_SENTINEL, 999.0);
}

#[test]
fn b3_prot_5_6_7_cols_and_s2_s4_s5_s6() {
    // S6: UTF-8 BOM at start of both .prot and .peaks
    let bom_prot = "\u{feff}   1   8.210   0.020   H   1 ALA\n   2 999.900   0.000   CA  1 ALA\n   3 -999.000  0.000   CB  1 ALA\n";
    let p = parse_prot_str(bom_prot).expect("BOM .prot");
    assert_eq!(p.assigned_count(), 1);
    assert_eq!(
        p.unassigned_count(),
        2,
        "999.9 and -999.0 must be unassigned"
    );
    assert_eq!(p.entries[0].res_name.as_deref(), Some("ALA"));

    let bom_peaks = "\u{feff}# Number of dimensions 2\n#INAME 1 1H\n#INAME 2 15N\n  1 8.21 120.4 1 U 1e4 0 e 0 0 0\n";
    assert!(parse_peaks_str(bom_peaks).is_ok());
    assert!(looks_like_prot_str(bom_prot));
    assert!(looks_like_xeasy_peaks_str(bom_peaks));

    // S4: Duplicate atom ID fails closed
    assert!(parse_prot_str("1 8.2 0.02 H 1\n1 8.3 0.02 N 1\n").is_err());

    // S4: Duplicate (res_seq, canonical atom_name) warns explicitly (H and HN on residue 1)
    let dup_atom = parse_prot_str("1 8.21 0.02 H 1 ALA\n2 8.25 0.02 HN 1 ALA\n").unwrap();
    let (_, warns) = dup_atom.to_reference_with_warnings(None).unwrap();
    assert!(
        warns.iter().any(|w| w.contains("duplicate")),
        "expected duplicate shift warning, got {warns:?}"
    );

    // B3: 5-col .prot without residue names emits UNK warning
    let p5 = parse_prot_str("1 8.21 0.02 H 1\n").unwrap();
    let (r5, w5) = p5.to_reference_with_warnings(None).unwrap();
    assert_eq!(r5.sequence, vec!["UNK".to_string()]);
    assert!(w5.iter().any(|w| w.contains("UNK")));

    // S5: Multi-chain NEF exports ALL chains and emits warning
    let mut doc = nmr_core::nef::NefDocument::new("multi");
    doc.molecular_system = NefMolecularSystem {
        residues: vec![
            NefSequenceResidue {
                chain_code: "A".to_string(),
                sequence_code: 1,
                insertion_code: None,
                residue_name: "ALA".to_string(),
                linking: "single".to_string(),
                residue_variant: None,
                cis_peptide: None,
            },
            NefSequenceResidue {
                chain_code: "B".to_string(),
                sequence_code: 1,
                insertion_code: None,
                residue_name: "GLY".to_string(),
                linking: "single".to_string(),
                residue_variant: None,
                cis_peptide: None,
            },
        ],
    };
    doc.shift_lists.push(NefShiftList {
        name: "default".to_string(),
        atom_chem_shift_units: "ppm".to_string(),
        shifts: vec![
            NefAssignedShift {
                chain_code: "A".to_string(),
                sequence_code: Some(1),
                residue_name: "ALA".to_string(),
                atom_name: "H".to_string(),
                element: Some("H".to_string()),
                isotope_number: Some(1),
                value: 8.11,
                value_uncertainty: Some(0.02),
            },
            NefAssignedShift {
                chain_code: "B".to_string(),
                sequence_code: Some(1),
                residue_name: "GLY".to_string(),
                atom_name: "H".to_string(),
                element: Some("H".to_string()),
                isotope_number: Some(1),
                value: 8.44,
                value_uncertainty: Some(0.02),
            },
        ],
        shift_insertion_codes: Default::default(),
    });
    let (multi_prot, _, mc_warns) = from_nef_document_with_warnings(&doc).expect("multi-chain");
    assert_eq!(multi_prot.entries.len(), 2, "both chains must be exported");
    assert!(mc_warns.iter().any(|w| w.contains("multi-chain")));

    // STAR -> .prot -> format_prot -> parse_prot_str round-trip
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
   stop_
save_
";
    let star_ref: Reference = read_star_str_all_atoms(star_raw, None).unwrap();
    let p_back = parse_prot_str(&format_prot(&ProtList::from_reference(&star_ref))).unwrap();
    let r_back = p_back.to_reference().unwrap();
    assert_eq!(r_back.sequence, vec!["VAL".to_string()]);
    assert_eq!(r_back.seq_ids, vec![10]);
}

#[test]
fn b7_unique_peak_list_filenames_prevent_overwrite() {
    let l1 = XeasyPeakList::from_peaks("HNCACB", &[Peak::triple("HNCACB", 8.1, 120.0, 54.0, 1)])
        .unwrap();
    let l2 = XeasyPeakList::from_peaks("HNCACB", &[Peak::triple("HNCACB", 8.2, 121.0, 55.0, 1)])
        .unwrap();
    let l3 = XeasyPeakList::from_peaks("HSQC", &[Peak::hsqc(8.1, 120.0)]).unwrap();
    let names = unique_peak_list_filenames(&[l1, l2, l3], "two", "peaks");
    assert_eq!(
        names,
        vec![
            "two_HNCACB_1.peaks".to_string(),
            "two_HNCACB_2.peaks".to_string(),
            "two_HSQC.peaks".to_string()
        ]
    );
}

#[test]
fn adversarial_error_cases() {
    for bad in ["1", "5", "0", "abc"] {
        let err = parse_peaks_str(&format!("# Number of dimensions {bad}\n")).unwrap_err();
        assert!(err.contains("line 1"));
    }
    assert!(parse_peaks_str("1 8.2 120.4 1 U 100 0 e 0 0 0\n").is_err());
    // Continuation line before any peak
    assert!(parse_peaks_str("# Number of dimensions 2\n1 2\n").is_err());
    // NaN / Inf
    for bad_num in ["NaN", "inf", "-inf"] {
        assert!(parse_peaks_str(&format!(
            "# Number of dimensions 2\n1 {bad_num} 120.4 1 U 100 0 e 0 0 0\n"
        ))
        .is_err());
        assert!(parse_prot_str(&format!("1 {bad_num} 0.02 H 1\n")).is_err());
    }
    // Bad .prot column counts / zero atom_id / negative err / huge span
    assert!(parse_prot_str("1 8.2 0.02 H\n").is_err());
    assert!(parse_prot_str("1 8.2 0.02 H 1 ALA A EXTRA\n").is_err());
    assert!(parse_prot_str("0 8.2 0.02 H 1\n").is_err());
    assert!(parse_prot_str("1 8.2 -0.02 H 1\n").is_err());
    let span_prot = parse_prot_str("1 8.2 0.02 H 1\n2 8.3 0.02 H 500000\n").unwrap();
    assert!(span_prot.to_reference().is_err());
}

#[test]
fn r3_b2_compact_format_codes_nhh_chh_hch_hhc_and_direct_role() {
    use nmr_core::xeasy_io::parse_axes_spec;

    // NhH: N, h, H -> direct H is dim 3 (8.870), indirect h is dim 2 (7.137)
    let nhh = "\
# Number of dimensions 3
#INAME 1 N
#INAME 2 h
#INAME 3 H
#AXISFORMAT NhH
   1 104.802   7.137   8.870 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let p_nhh = parse_peaks_str(nhh).unwrap().to_peaks(None).unwrap();
    assert!((p_nhh[0].h - 8.870).abs() < 1e-4);
    assert!((p_nhh[0].h2.unwrap() - 7.137).abs() < 1e-4);
    assert!((p_nhh[0].n - 104.802).abs() < 1e-3);

    // ChH (aromatic): C, h, H -> direct H is 6.755
    let chh_aro = "\
# Number of dimensions 3
#INAME 1 C
#INAME 2 h
#INAME 3 H
#AXISFORMAT ChH
   1 117.941   2.851   6.755 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let p_aro = parse_peaks_str(chh_aro).unwrap().to_peaks(None).unwrap();
    assert!((p_aro[0].h - 6.755).abs() < 1e-4);
    assert!((p_aro[0].h2.unwrap() - 2.851).abs() < 1e-4);

    // ChH (aliphatic): C, h, H -> direct H is -1.063
    let chh_ali = "\
# Number of dimensions 3
#INAME 1 C
#INAME 2 h
#INAME 3 H
#AXISFORMAT ChH
   1   9.831   3.108  -1.063 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let p_ali = parse_peaks_str(chh_ali).unwrap().to_peaks(None).unwrap();
    assert!((p_ali[0].h - (-1.063)).abs() < 1e-4);
    assert!((p_ali[0].h2.unwrap() - 3.108).abs() < 1e-4);

    // hCH with positional H1, C2, H3 labels -> H1 must NOT be treated as direct; compact hCH wins!
    let hch = "\
# Number of dimensions 3
#INAME 1 H1
#INAME 2 C2
#INAME 3 H3
#AXISFORMAT hCH
   1   7.050  10.374   0.889 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let p_hch = parse_peaks_str(hch).unwrap().to_peaks(None).unwrap();
    assert!((p_hch[0].h - 0.889).abs() < 1e-4);
    assert!((p_hch[0].h2.unwrap() - 7.050).abs() < 1e-4);
    assert!((p_hch[0].c.unwrap() - 10.374).abs() < 1e-3);

    // HhC -> direct H is dim 1 (4.120)
    let hhc = "\
# Number of dimensions 3
#INAME 1 H
#INAME 2 h
#INAME 3 C
#AXISFORMAT HhC
   1   4.120   1.850  54.300 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let p_hhc = parse_peaks_str(hhc).unwrap().to_peaks(None).unwrap();
    assert!((p_hhc[0].h - 4.120).abs() < 1e-4);
    assert!((p_hhc[0].h2.unwrap() - 1.850).abs() < 1e-4);

    // Ambiguous H1, N, H2 without compact code must fail explicitly naming --axes
    let amb_h = "\
# Number of dimensions 3
#INAME 1 H1
#INAME 2 N
#INAME 3 H2
   1   7.050 120.400   8.870 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let err = parse_peaks_str(amb_h).unwrap().to_peaks(None).unwrap_err();
    assert!(err.contains("--axes"), "expected --axes hint, got: {err}");
    // Succeeds with explicit --axes override
    let axes = parse_axes_spec("hNH");
    let fixed = parse_peaks_str(amb_h)
        .unwrap()
        .to_peaks_with_axes(None, Some(&axes))
        .unwrap();
    assert!((fixed[0].h - 8.870).abs() < 1e-4);
    assert!((fixed[0].h2.unwrap() - 7.050).abs() < 1e-4);
}

#[test]
fn r3_b2_s4_peaks_to_nef_to_peaks_to_tsv_preserves_direct_and_indirect_h() {
    let prot = parse_prot_str(
        "\
   1   8.210   0.020   HN      1 ALA A
   2   4.310   0.020   HA      1 ALA A
   3 120.400   0.200   N       1 ALA A
",
    )
    .unwrap();
    let peaks_in = "\
# Number of dimensions 3
#INAME 1 H
#INAME 2 HN
#INAME 3 N
#SPECTRUM NOESY15N
   1   4.310   8.210 120.400 1 U  1.000e+05  0.000e+00 e   0   2   1   3
";
    let pl = parse_peaks_str(peaks_in).unwrap();
    let orig_pks = pl.to_peaks(None).unwrap();
    assert!((orig_pks[0].h - 8.210).abs() < 1e-4);
    assert!((orig_pks[0].h2.unwrap() - 4.310).abs() < 1e-4);

    let (doc, _) = to_nef_document_with_warnings("noesy_rt", &prot, &[pl], None).unwrap();
    // S4: acquired dimension MUST be dim 2 (HN), not dim 1!
    let acq_flags: Vec<bool> = doc.peak_lists[0]
        .dimensions
        .iter()
        .map(|d| d.is_acquisition)
        .collect();
    assert_eq!(acq_flags, vec![false, true, false]);

    let nef_txt = write_nef_str(&doc);
    let reparsed_doc = read_nef_str(&nef_txt).unwrap();
    let (_, back_lists, _) = from_nef_document_with_warnings(&reparsed_doc).unwrap();
    let back_peaks_txt = format_peaks(&back_lists[0]);
    let reparsed_pl = parse_peaks_str(&back_peaks_txt).unwrap();
    let back_pks = reparsed_pl.to_peaks(None).unwrap();
    assert!(
        (back_pks[0].h - 8.210).abs() < 1e-4 && (back_pks[0].h2.unwrap() - 4.310).abs() < 1e-4,
        "H and H2 must NOT swap across .peaks -> NEF -> .peaks -> TSV: got h={} h2={:?}",
        back_pks[0].h,
        back_pks[0].h2
    );

    // S4: 13C, 15N, 1H marks dim 3 (1H) as is_acquisition=true
    let hnca_pl = parse_peaks_str(
        "\
# Number of dimensions 3
#INAME 1 13C
#INAME 2 15N
#INAME 3 1H
#SPECTRUM HNCA
   1  54.300 120.400   8.210 1 U  1.000e+05  0.000e+00 e   0   0   0   0
",
    )
    .unwrap();
    let (hnca_doc, _) = to_nef_document_with_warnings("hnca_acq", &prot, &[hnca_pl], None).unwrap();
    let hnca_acq: Vec<bool> = hnca_doc.peak_lists[0]
        .dimensions
        .iter()
        .map(|d| d.is_acquisition)
        .collect();
    assert_eq!(hnca_acq, vec![false, false, true]);
}

#[test]
fn r3_b3_unlabelled_lists_and_shift_range_guards() {
    use nmr_core::xeasy_io::parse_axes_spec;

    let q_list = "\
# Number of dimensions 3
#INAME 1 ?
#INAME 2 ?
#INAME 3 ?
   1 119.917   4.120   8.875 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    let err = parse_peaks_str(q_list)
        .unwrap()
        .to_peaks(Some("NOESY15N"))
        .unwrap_err();
    assert!(err.contains("--axes"), "error must mention --axes: {err}");

    let axes = parse_axes_spec("N,h,H");
    let ok = parse_peaks_str(q_list)
        .unwrap()
        .to_peaks_with_axes(Some("NOESY15N"), Some(&axes))
        .unwrap();
    assert!((ok[0].n - 119.917).abs() < 1e-3);
    assert!((ok[0].h - 8.875).abs() < 1e-4);
    assert!((ok[0].h2.unwrap() - 4.120).abs() < 1e-4);

    // Impossible 1H chemical shift (119.9 ppm) must be rejected cleanly
    let bad_h = "\
# Number of dimensions 3
#INAME 1 1H
#INAME 2 15N
#INAME 3 13C
#SPECTRUM HNCACB
   1 119.917  54.300   8.875 1 U  1.000e+05  0.000e+00 e   0   0   0   0
";
    assert!(parse_peaks_str(bad_h).unwrap().to_peaks(None).is_err());
}

#[test]
fn r3_s1_s2_s5_unresolved_text_warning_tag_spacing_and_chain_prefix() {
    // S5: chain-prefixed residue number `A1` in .prot
    let prot = parse_prot_str(
        "\
   1   8.210   0.020   H   A1
   2 120.400   0.200   N   A1
",
    )
    .expect("parse chain-prefixed .prot");
    assert_eq!(prot.entries[0].chain_code.as_deref(), Some("A"));
    assert_eq!(prot.entries[0].res_seq, 1);
    let prot_out = format_prot(&prot);
    assert!(
        prot_out.contains("A1"),
        "formatted .prot must preserve A1: {prot_out}"
    );
    assert!(looks_like_prot_str("   1   8.210   0.020   H   A1\n"));

    // S1: unresolved text assignment `N.A9` warns explicitly
    // S2: `#VC 0.479` stays `#VC 0.479` (no inserted space)
    let pks = parse_peaks_str(
        "\
# Number of dimensions 2
#INAME 1 H
#INAME 2 N
#SPECTRUM HSQC
   1   8.210 120.400 1 U  1.000e+05  0.000e+00 e   0   H.A1  N.A9
                                                          1     2  #VC 0.479
",
    )
    .unwrap();
    let written = format_peaks(&pks);
    assert!(
        written.contains("#VC 0.479"),
        "tag spacing must remain verbatim (#VC 0.479), got:\n{written}"
    );
    assert!(!written.contains("# VC 0.479"));

    let (_, warnings) = to_nef_document_with_warnings("s1_warn", &prot, &[pks], None).unwrap();
    assert!(
        warnings.iter().any(|w| w.contains("N.A9")),
        "unresolved text assignment N.A9 must emit warning: {warnings:?}"
    );
}

#[test]
fn r4_b2_multichain_prot_rejected_single_chain_preserved_and_comment_spacing() {
    // B2: Two-chain .prot (`A1` + `B1`) must return a clear multi-chain error (never drop/merge)
    let multi = "\
   1   8.210   0.020   HN   A1
   2 120.400   0.200   N    A1
   3   7.500   0.020   HN   B1
   4 110.000   0.200   N    B1
";
    let multi_prot = parse_prot_str(multi).expect("parse multi-chain .prot");
    let err_ref = multi_prot.to_reference_with_warnings(None).unwrap_err();
    assert!(
        err_ref.contains("multi-chain") && err_ref.contains("A") && err_ref.contains("B"),
        "expected clear multi-chain error, got: {err_ref}"
    );
    let err_nef = to_nef_document_with_warnings("mc", &multi_prot, &[], None).unwrap_err();
    assert!(
        err_nef.contains("multi-chain"),
        "expected clear multi-chain NEF error, got: {err_nef}"
    );

    // Single-chain `A1` prefix survives .prot -> NEF -> .prot
    let single = "   1   8.210   0.020   HN   A1\n   2 120.400   0.200   N    A1\n";
    let single_prot = parse_prot_str(single).unwrap();
    let (doc, _) = to_nef_document_with_warnings("sc", &single_prot, &[], None).unwrap();
    let reparsed_doc = read_nef_str(&write_nef_str(&doc)).unwrap();
    let (back_prot, _, _) = from_nef_document_with_warnings(&reparsed_doc).unwrap();
    assert_eq!(back_prot.entries[0].chain_code.as_deref(), Some("A"));
    assert!(format_prot(&back_prot).contains("A1"));

    // S2: `# HSQC noise` keeps its space while `#VC 0.479` stays tight (no guessing!)
    let pks = parse_peaks_str(
        "\
# Number of dimensions 2
#INAME 1 H
#INAME 2 N
#SPECTRUM HSQC
   1   8.210 120.400 1 U  1.000e+05  0.000e+00 e   0   1   2  # HSQC noise
                                                          1   2  #VC 0.479
",
    )
    .unwrap();
    let out = format_peaks(&pks);
    assert!(
        out.contains("# HSQC noise"),
        "ordinary comment with space must keep space:\n{out}"
    );
    assert!(
        out.contains("#VC 0.479"),
        "tag comment without space must stay tight:\n{out}"
    );

    // S1: `#VC 0.479` stays tight and `# HSQC noise` keeps space through .peaks -> NEF -> .peaks!
    let (doc, _) = to_nef_document_with_warnings("s1_vc", &single_prot, &[pks], None).unwrap();
    let reparsed_nef = read_nef_str(&write_nef_str(&doc)).unwrap();
    let (_, back_lists, _) = from_nef_document_with_warnings(&reparsed_nef).unwrap();
    let back_out = format_peaks(&back_lists[0]);
    assert!(
        back_out.contains("#VC 0.479"),
        "#VC 0.479 must stay tight through NEF round-trip:\n{back_out}"
    );
    assert!(
        back_out.contains("# HSQC noise"),
        "# HSQC noise must keep space through NEF round-trip:\n{back_out}"
    );
}
