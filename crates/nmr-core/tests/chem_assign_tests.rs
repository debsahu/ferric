//! Integration tests for `nmr_core::chem_assign` (1D experimental-to-structure Hungarian
//! auto-assignment, manual swap/lock overrides, raw trace peak extraction, and ACS formatting).
//!
//! Provenance: Clean-room test suite for FERRIC (`nmr-core`).

use nmr_core::chem_assign::{
    auto_assign_1d_to_structure, auto_assign_1d_to_structure_with_locks, c13_frequency_mhz,
    decimate_trace_peak_preserving, extract_experimental_peaks_from_spectrum,
    extract_experimental_peaks_full_res, format_acs_with_atom_labels,
    predicted_groups_from_signals, predicted_groups_from_signals_with_sd, swap_or_lock_assignment,
    ExperimentalPeak1D, PredictedGroup1D,
};
use nmr_core::chem_render::{SceneSpectrum1D, SpectrumSignal1D};

fn aspirin_predicted_1h() -> Vec<PredictedGroup1D> {
    vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![8],
            label: "COOH".to_string(),
            shift_ppm: 11.40,
            sd_ppm: 0.45,
            expected_integral: 1.0,
            multiplicity: "br s".to_string(),
            couplings_hz: vec![],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![5],
            label: "H-6".to_string(),
            shift_ppm: 8.10,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "dd".to_string(),
            couplings_hz: vec![7.8, 1.6],
        },
        PredictedGroup1D {
            group_idx: 2,
            atom_indices: vec![3],
            label: "H-4".to_string(),
            shift_ppm: 7.60,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "td".to_string(),
            couplings_hz: vec![7.7, 1.6],
        },
        PredictedGroup1D {
            group_idx: 3,
            atom_indices: vec![4],
            label: "H-5".to_string(),
            shift_ppm: 7.34,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "td".to_string(),
            couplings_hz: vec![7.6, 1.1],
        },
        PredictedGroup1D {
            group_idx: 4,
            atom_indices: vec![2],
            label: "H-3".to_string(),
            shift_ppm: 7.11,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "dd".to_string(),
            couplings_hz: vec![8.1, 1.1],
        },
        PredictedGroup1D {
            group_idx: 5,
            atom_indices: vec![12],
            label: "OAc CH3".to_string(),
            shift_ppm: 2.32,
            sd_ppm: 0.35,
            expected_integral: 3.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
    ]
}

#[test]
fn aspirin_1h_auto_assign_recovers_all_six_groups_and_rejects_solvent_peak() {
    let pred = aspirin_predicted_1h();
    // Shuffled experimental peaks with realistic 0.02-0.08 ppm shift offsets + extra CDCl3 peak at 7.26
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 10,
            ppm: 2.35,
            integral: Some(3.02),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 3.0,
        },
        ExperimentalPeak1D {
            peak_idx: 11,
            ppm: 7.26, // residual CHCl3 solvent peak!
            integral: Some(0.18),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 0.3,
        },
        ExperimentalPeak1D {
            peak_idx: 12,
            ppm: 8.13,
            integral: Some(0.98),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![7.9, 1.7],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 13,
            ppm: 7.12,
            integral: Some(1.01),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![8.1, 1.2],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 14,
            ppm: 11.46,
            integral: Some(0.94),
            multiplicity: Some("br s".to_string()),
            couplings_hz: vec![],
            intensity: 0.8,
        },
        ExperimentalPeak1D {
            peak_idx: 15,
            ppm: 7.62,
            integral: Some(1.00),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![7.8, 1.6],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 16,
            ppm: 7.36,
            integral: Some(0.99),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![7.6, 1.1],
            intensity: 1.0,
        },
    ];

    let res = auto_assign_1d_to_structure(&pred, &exp, "1H", 500.0, "CDCl3");
    assert_eq!(res.nucleus, "1H");
    assert_eq!(res.matched_count, 6);
    assert_eq!(
        res.unassigned_peaks,
        vec![11],
        "CHCl3 solvent peak must remain unassigned"
    );
    assert!(
        res.rmsd_ppm < 0.08,
        "Expected tight RMSD < 0.08 ppm, got {:.4}",
        res.rmsd_ppm
    );
    assert!(
        res.mean_confidence > 0.70 && res.mean_confidence <= 1.0,
        "Expected high mean confidence, got {:.3}",
        res.mean_confidence
    );

    // Check exact 1-to-1 assignments
    assert_eq!(res.assignments[0].peak_idx, Some(14)); // COOH
    assert_eq!(res.assignments[1].peak_idx, Some(12)); // H-6
    assert_eq!(res.assignments[2].peak_idx, Some(15)); // H-4
    assert_eq!(res.assignments[3].peak_idx, Some(16)); // H-5
    assert_eq!(res.assignments[4].peak_idx, Some(13)); // H-3
    assert_eq!(res.assignments[5].peak_idx, Some(10)); // OAc CH3

    // Verify atom & peak bidirectional lookup
    assert_eq!(
        res.assignment_for_atom(12).and_then(|a| a.peak_idx),
        Some(10)
    );
    assert_eq!(
        res.assignment_for_peak(10).map(|a| a.label.as_str()),
        Some("OAc CH3")
    );

    // Verify ACS string formatting
    let acs = format_acs_with_atom_labels(&res);
    assert!(acs.starts_with("¹H NMR (500 MHz, CDCl3) δ 11.46"));
    assert!(acs.contains("COOH"));
    assert!(acs.contains("H-6"));
    assert!(acs.contains("J = 7.9, 1.7 Hz"));
    assert!(acs.contains("2.35 (s, 3H, OAc CH3)"));
}

#[test]
fn integral_and_multiplicity_disambiguate_crossed_close_shifts() {
    // OMe (3H singlet) predicted at 3.72 ppm vs methine CH (1H quartet) predicted at 3.76 ppm,
    // while in experiment OMe sits slightly downfield at 3.79 and CH sits at 3.70.
    // Shift alone would cross-assign them, but integral (3H vs 1H) + multiplicity (s vs q) resolves cleanly!
    let pred = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![1],
            label: "OCH3".to_string(),
            shift_ppm: 3.72,
            sd_ppm: 0.35,
            expected_integral: 3.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![2],
            label: "CH".to_string(),
            shift_ppm: 3.76,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "q".to_string(),
            couplings_hz: vec![6.8],
        },
    ];
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 3.79,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 3.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 3.70,
            integral: Some(1.0),
            multiplicity: Some("q".to_string()),
            couplings_hz: vec![6.9],
            intensity: 1.0,
        },
    ];

    let res = auto_assign_1d_to_structure(&pred, &exp, "1H", 400.0, "CDCl3");
    assert_eq!(
        res.assignments[0].peak_idx,
        Some(0),
        "OCH3 3H singlet must match peak 0"
    );
    assert_eq!(
        res.assignments[1].peak_idx,
        Some(1),
        "CH 1H quartet must match peak 1"
    );
}

#[test]
fn carbon_13c_auto_assign_and_acs_format() {
    let pred_signals = vec![
        SpectrumSignal1D {
            ppm: 171.2,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![0],
            assignment_label: Some("C=O".to_string()),
        },
        SpectrumSignal1D {
            ppm: 60.4,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![2],
            assignment_label: Some("OCH2".to_string()),
        },
        SpectrumSignal1D {
            ppm: 21.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![1],
            assignment_label: Some("Ac CH3".to_string()),
        },
        SpectrumSignal1D {
            ppm: 14.2,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![3],
            assignment_label: Some("Et CH3".to_string()),
        },
    ];
    let pred = predicted_groups_from_signals(&pred_signals, "13C");
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 14.1,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.9,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 20.8,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.85,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 60.5,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 3,
            ppm: 171.0,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.4,
        },
    ];

    let res = auto_assign_1d_to_structure(&pred, &exp, "13C", 125.76, "CDCl3");
    assert_eq!(res.nucleus, "13C");
    assert_eq!(res.matched_count, 4);
    assert_eq!(res.assignments[0].peak_idx, Some(3));
    assert_eq!(res.assignments[1].peak_idx, Some(2));
    assert_eq!(res.assignments[2].peak_idx, Some(1));
    assert_eq!(res.assignments[3].peak_idx, Some(0));

    let acs = format_acs_with_atom_labels(&res);
    assert_eq!(
        acs,
        "¹³C NMR (126 MHz, CDCl3) δ 171.0 (C=O), 60.5 (OCH2), 20.8 (Ac CH3), 14.1 (Et CH3)."
    );
}

#[test]
fn missing_peak_and_severe_outlier_remain_unassigned() {
    let pred = aspirin_predicted_1h();
    // Omit COOH (11.40) and add a severe outlier at 0.00 (TMS)
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 8.11,
            integral: Some(1.0),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 7.59,
            integral: Some(1.0),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 7.35,
            integral: Some(1.0),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 3,
            ppm: 7.10,
            integral: Some(1.0),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 4,
            ppm: 2.33,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 3.0,
        },
        ExperimentalPeak1D {
            peak_idx: 5,
            ppm: 0.00, // TMS reference, > 20 sigma away from COOH!
            integral: Some(0.5),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 0.5,
        },
    ];

    let res = auto_assign_1d_to_structure(&pred, &exp, "1H", 500.0, "CDCl3");
    assert_eq!(res.matched_count, 5);
    assert_eq!(
        res.assignments[0].peak_idx, None,
        "Broadened COOH should be unassigned"
    );
    assert_eq!(res.assignments[0].confidence, 0.0);
    assert_eq!(
        res.unassigned_peaks,
        vec![5],
        "TMS outlier must remain unassigned"
    );
}

#[test]
fn swap_or_lock_assignment_performs_atomic_swap_and_respects_locks_on_refit() {
    let pred = aspirin_predicted_1h();
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 11.42,
            integral: Some(1.0),
            multiplicity: Some("br s".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 8.10,
            integral: Some(1.0),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 7.58,
            integral: Some(1.0),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 3,
            ppm: 7.36,
            integral: Some(1.0),
            multiplicity: Some("td".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 4,
            ppm: 7.12,
            integral: Some(1.0),
            multiplicity: Some("dd".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 5,
            ppm: 2.34,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 3.0,
        },
    ];

    let mut res = auto_assign_1d_to_structure(&pred, &exp, "1H", 500.0, "CDCl3");
    assert_eq!(res.assignments[2].peak_idx, Some(2));
    assert_eq!(res.assignments[3].peak_idx, Some(3));

    // Swap group 2 (H-4) onto peak 3 and lock it -> group 3 (H-5) automatically receives peak 2!
    swap_or_lock_assignment(&mut res, 2, Some(3), true).expect("swap succeeds");
    assert_eq!(res.assignments[2].peak_idx, Some(3));
    assert!(res.assignments[2].locked);
    assert_eq!(res.assignments[2].confidence, 1.0);
    assert_eq!(res.assignments[3].peak_idx, Some(2));
    assert_eq!(res.matched_count, 6);
    assert!(res.unassigned_peaks.is_empty());

    // Re-running auto-assign with locks strictly preserves the locked (2 -> 3) override
    let locks = res.locked_pairs();
    assert_eq!(locks, vec![(2, 3)]);
    let refit = auto_assign_1d_to_structure_with_locks(&pred, &exp, "1H", 500.0, "CDCl3", &locks);
    assert_eq!(refit.assignments[2].peak_idx, Some(3));
    assert!(refit.assignments[2].locked);
    assert_eq!(refit.assignments[3].peak_idx, Some(2));

    // Unassigning group 0 releases peak 0 to unassigned_peaks
    swap_or_lock_assignment(&mut res, 0, None, false).expect("unassign succeeds");
    assert_eq!(res.assignments[0].peak_idx, None);
    assert_eq!(res.matched_count, 5);
    assert_eq!(res.unassigned_peaks, vec![0]);

    // Invalid group / peak return clean Err
    assert!(swap_or_lock_assignment(&mut res, 99, Some(0), true).is_err());
    assert!(swap_or_lock_assignment(&mut res, 0, Some(99), true).is_err());
}

#[test]
fn degenerate_tie_reports_honest_ambiguous_confidence_and_handles_empty_inputs() {
    let pred = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![0],
            label: "H-a".to_string(),
            shift_ppm: 7.20,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "d".to_string(),
            couplings_hz: vec![8.0],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![1],
            label: "H-b".to_string(),
            shift_ppm: 7.20,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "d".to_string(),
            couplings_hz: vec![8.0],
        },
    ];
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 7.20,
            integral: Some(1.0),
            multiplicity: Some("d".to_string()),
            couplings_hz: vec![8.0],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 7.20,
            integral: Some(1.0),
            multiplicity: Some("d".to_string()),
            couplings_hz: vec![8.0],
            intensity: 1.0,
        },
    ];
    let res = auto_assign_1d_to_structure(&pred, &exp, "1H", 500.0, "CDCl3");
    assert_eq!(res.matched_count, 2);
    for a in &res.assignments {
        assert!(
            (a.confidence - 0.5).abs() < 0.05,
            "Exact symmetric tie should yield ~0.50 confidence, got {:.3}",
            a.confidence
        );
    }

    // Empty inputs
    let empty = auto_assign_1d_to_structure(&[], &[], "1H", 500.0, "CDCl3");
    assert_eq!(empty.matched_count, 0);
    assert_eq!(empty.rmsd_ppm, 0.0);
    assert!(format_acs_with_atom_labels(&empty).contains("no assigned peaks"));
}

#[test]
fn extract_experimental_peaks_from_raw_custom_trace() {
    // Synthesize a clean 3-peak Lorentzian 1H spectrum trace at 7.40, 3.85, 1.25 ppm
    let true_peaks = [(7.40, 1.0), (3.85, 0.7), (1.25, 1.4)];
    let gamma = 0.015_f64;
    let n = 1000_usize;
    let trace: Vec<[f64; 2]> = (0..n)
        .map(|k| {
            let ppm = 10.0 - (k as f64 / (n - 1) as f64) * 10.0;
            let y: f64 = true_peaks
                .iter()
                .map(|&(p, amp)| {
                    let d = (ppm - p) / gamma;
                    amp / (1.0 + d * d)
                })
                .sum();
            [ppm, y]
        })
        .collect();

    let spec = SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 10.0,
        height_mol: 3.0,
        nucleus: "1H".to_string(),
        spectrometer_mhz: 500.0,
        ppm_min: 0.0,
        ppm_max: 10.0,
        linewidth_hz: 1.5,
        show_integrals: true,
        show_peak_labels: true,
        title: Some("Raw Experimental 1H".to_string()),
        signals: Vec::new(),
        custom_trace: trace,
    };

    let peaks = extract_experimental_peaks_from_spectrum(&spec);
    assert_eq!(peaks.len(), 3, "Expected 3 picked peaks, got {peaks:?}");
    assert!((peaks[0].ppm - 7.40).abs() < 0.015);
    assert!((peaks[1].ppm - 3.85).abs() < 0.015);
    assert!((peaks[2].ppm - 1.25).abs() < 0.015);
}

#[test]
fn p0_1_honest_experimental_acs_omits_unmeasured_fields_and_rejects_nan() {
    // Ethyl acetate predicted signals (intentionally carrying bare nuclei-count labels "2H"/"3H"
    // and repeated J=[7.0, 7.0, 7.0] as previously emitted by the backend adapter).
    let pred_signals = vec![
        SpectrumSignal1D {
            ppm: 4.12,
            multiplicity: "q".to_string(),
            couplings_hz: vec![7.0, 7.0, 7.0],
            integral: 2.0,
            atom_indices: vec![2],
            assignment_label: Some("2H".to_string()),
        },
        SpectrumSignal1D {
            ppm: 2.05,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 3.0,
            atom_indices: vec![0],
            assignment_label: Some("3H".to_string()),
        },
        SpectrumSignal1D {
            ppm: 1.26,
            multiplicity: "t".to_string(),
            couplings_hz: vec![7.0, 7.0],
            integral: 3.0,
            atom_indices: vec![3],
            assignment_label: Some("3H".to_string()),
        },
        // Non-finite predicted shift must be excluded cleanly
        SpectrumSignal1D {
            ppm: f64::NAN,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![4],
            assignment_label: Some("Bad".to_string()),
        },
    ];
    let pred = predicted_groups_from_signals(&pred_signals, "1H");
    assert_eq!(
        pred.len(),
        3,
        "NaN predicted signal must be filtered out cleanly"
    );
    // Labels must be true atom-group labels, never bare nuclei counts
    assert_eq!(pred[0].label, "H-3");
    assert_eq!(pred[1].label, "H-1");
    assert_eq!(pred[2].label, "H-4");
    assert_eq!(pred[0].couplings_hz, vec![7.0]);

    // Case A: Raw trace peaks with NO measured multiplicity/J/integral + unknown solvent & MHz
    let raw_exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 4.13,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.7,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 2.04,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 1.25,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.9,
        },
        // NaN experimental peak must never be assigned or emitted as "0.00" / "NaN"
        ExperimentalPeak1D {
            peak_idx: 3,
            ppm: f64::NAN,
            integral: Some(1.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
    ];
    let res_unknown = auto_assign_1d_to_structure(&pred, &raw_exp, "1H", 0.0, "");
    assert_eq!(res_unknown.matched_count, 3);
    assert_eq!(res_unknown.experimental_solvent, None);
    let acs_unknown = format_acs_with_atom_labels(&res_unknown);
    assert_eq!(acs_unknown, "¹H NMR δ 4.13 (H-3), 2.04 (H-1), 1.25 (H-4).");
    assert!(!acs_unknown.contains("600 MHz"));
    assert!(!acs_unknown.contains("500 MHz"));
    assert!(!acs_unknown.contains("CDCl3"));
    assert!(!acs_unknown.contains("J ="));
    assert!(!acs_unknown.contains("NaN"));
    assert!(!acs_unknown.contains("2H, 2H"));

    // Case B: Known 400 MHz, unknown solvent -> "¹H NMR (400 MHz) δ ..."
    let res_400 = auto_assign_1d_to_structure(&pred, &raw_exp, "1H", 400.0, "");
    let acs_400 = format_acs_with_atom_labels(&res_400);
    assert!(
        acs_400.starts_with("¹H NMR (400 MHz) δ "),
        "Expected 400 MHz header without fabricated solvent: {acs_400}"
    );
    assert!(!acs_400.contains("CDCl3"));

    // Case C: Measured experimental multiplicity, repeated J, and integral -> deduplicated J and no "2H, 2H"
    let measured_exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 4.13,
            integral: Some(2.0),
            multiplicity: Some("q".to_string()),
            couplings_hz: vec![7.0, 7.0, 7.0],
            intensity: 0.7,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 2.04,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 1.25,
            integral: Some(3.0),
            multiplicity: Some("t".to_string()),
            couplings_hz: vec![7.0, 7.0],
            intensity: 0.9,
        },
    ];
    let res_meas = auto_assign_1d_to_structure(&pred, &measured_exp, "1H", 400.0, "CDCl3");
    let acs_meas = format_acs_with_atom_labels(&res_meas);
    assert_eq!(
        acs_meas,
        "¹H NMR (400 MHz, CDCl3) δ 4.13 (q, J = 7.0 Hz, 2H, H-3), 2.04 (s, 3H, H-1), 1.25 (t, J = 7.0 Hz, 3H, H-4)."
    );
    assert!(!acs_meas.contains("7.0, 7.0"));
    assert!(!acs_meas.contains("2H, 2H"));

    // Case D: 13C Larmor frequency helper (0.25145 * proton_mhz)
    let c13_mhz = c13_frequency_mhz(400.0);
    assert!((c13_mhz - 100.58).abs() < 1e-6);
    let c_pred = vec![PredictedGroup1D {
        group_idx: 0,
        atom_indices: vec![1],
        label: "1C".to_string(),
        shift_ppm: 171.1,
        sd_ppm: 4.0,
        expected_integral: 1.0,
        multiplicity: "s".to_string(),
        couplings_hz: vec![],
    }];
    let c_exp = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 171.0,
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let c_res = auto_assign_1d_to_structure(&c_pred, &c_exp, "13C", c13_mhz, "");
    let c_acs = format_acs_with_atom_labels(&c_res);
    assert_eq!(c_acs, "¹³C NMR (101 MHz) δ 171.0 (C-2).");
}

#[test]
fn p1_1_full_res_and_peak_preserving_decimation_detect_all_three_sharp_singlets_600mhz_64k() {
    // 600 MHz 64k-point 1H spectrum with 3 sharp 0.8 Hz FWHM Lorentzian singlets.
    // Naive `.step_by(65536 / 1024)` stride decimation drops 2 of 3 sharp singlets;
    // both `extract_experimental_peaks_full_res` and `decimate_trace_peak_preserving` must detect 3/3!
    let n = 65_536_usize;
    let freq_mhz = 600.0_f64;
    let fwhm_hz = 0.8_f64;
    let gamma_ppm = (0.5 * fwhm_hz) / freq_mhz; // 0.0006667 ppm HWHM
    let true_singlets = [(7.260, 1.0), (3.752, 0.85), (1.248, 0.92)];

    let ppm_hi = 11.5_f64;
    let ppm_lo = -0.5_f64;
    let mut ppms = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for k in 0..n {
        let p = ppm_hi - (k as f64 / (n - 1) as f64) * (ppm_hi - ppm_lo);
        let mut y = 0.0;
        for &(center, amp) in &true_singlets {
            let d = (p - center) / gamma_ppm;
            if d.abs() < 60.0 {
                y += amp / (1.0 + d * d);
            }
        }
        ppms.push(p);
        ys.push(y);
    }

    // 1. Direct full-resolution extraction
    let peaks_full = extract_experimental_peaks_full_res(&ppms, &ys, "1H");
    assert_eq!(
        peaks_full.len(),
        3,
        "Full-res extraction must detect all 3/3 sharp 0.8 Hz singlets, got {peaks_full:?}"
    );
    for (pk, &(expected_ppm, _)) in peaks_full.iter().zip(true_singlets.iter()) {
        assert!(
            (pk.ppm - expected_ppm).abs() < 0.002,
            "Expected peak near {expected_ppm:.3}, got {:.4}",
            pk.ppm
        );
        assert!(pk.multiplicity.is_none());
        assert!(pk.integral.is_none());
        assert!(pk.couplings_hz.is_empty());
    }

    // 2. Peak-preserving min-max envelope decimation -> SceneSpectrum1D extraction
    let decimated = decimate_trace_peak_preserving(&ppms, &ys, 1024);
    assert!(decimated.len() <= 2048);
    let spec = SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 10.0,
        height_mol: 3.0,
        nucleus: "1H".to_string(),
        spectrometer_mhz: freq_mhz,
        ppm_min: ppm_lo,
        ppm_max: ppm_hi,
        linewidth_hz: fwhm_hz,
        show_integrals: false,
        show_peak_labels: false,
        title: Some("600 MHz 64k Sharp Singlets".to_string()),
        signals: Vec::new(),
        custom_trace: decimated,
    };
    let peaks_dec = extract_experimental_peaks_from_spectrum(&spec);
    assert_eq!(
        peaks_dec.len(),
        3,
        "Peak-preserving decimation must also retain all 3/3 sharp 0.8 Hz singlets, got {peaks_dec:?}"
    );
    for (pk, &(expected_ppm, _)) in peaks_dec.iter().zip(true_singlets.iter()) {
        assert!(
            (pk.ppm - expected_ppm).abs() < 0.002,
            "Decimated peak expected near {expected_ppm:.3}, got {:.4}",
            pk.ppm
        );
    }
}

#[test]
fn p1_2_toluene_5h_composite_aromatic_multiplet_assigns_all_constituent_groups() {
    // Toluene predicted 1H groups: o-ArH (2H), m-ArH (2H), p-ArH (1H), CH3 (3H) = 8H total
    let pred = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![1, 5],
            label: "o-ArH".to_string(),
            shift_ppm: 7.17,
            sd_ppm: 0.35,
            expected_integral: 2.0,
            multiplicity: "d".to_string(),
            couplings_hz: vec![7.5],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![2, 4],
            label: "m-ArH".to_string(),
            shift_ppm: 7.25,
            sd_ppm: 0.35,
            expected_integral: 2.0,
            multiplicity: "t".to_string(),
            couplings_hz: vec![7.5],
        },
        PredictedGroup1D {
            group_idx: 2,
            atom_indices: vec![3],
            label: "p-ArH".to_string(),
            shift_ppm: 7.15,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "t".to_string(),
            couplings_hz: vec![7.4],
        },
        PredictedGroup1D {
            group_idx: 3,
            atom_indices: vec![6],
            label: "CH3".to_string(),
            shift_ppm: 2.34,
            sd_ppm: 0.35,
            expected_integral: 3.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
    ];

    // Overlapping experimental 5H aromatic multiplet + 3H methyl singlet + trace CDCl3 peak
    let exp = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 7.22,
            integral: Some(5.0),
            multiplicity: Some("m".to_string()),
            couplings_hz: vec![],
            intensity: 5.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 2.35,
            integral: Some(3.0),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 3.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 7.26,
            integral: Some(0.15),
            multiplicity: Some("s".to_string()),
            couplings_hz: vec![],
            intensity: 0.15,
        },
    ];

    let res = auto_assign_1d_to_structure(&pred, &exp, "1H", 400.0, "CDCl3");
    assert_eq!(
        res.matched_count, 4,
        "All 4 toluene groups (2H+2H+1H aromatic + 3H CH3) must be matched, got {:?}",
        res.assignments
    );
    assert_eq!(res.assignments[0].peak_idx, Some(0)); // o-ArH -> 5H multiplet
    assert_eq!(res.assignments[1].peak_idx, Some(0)); // m-ArH -> 5H multiplet
    assert_eq!(res.assignments[2].peak_idx, Some(0)); // p-ArH -> 5H multiplet
    assert_eq!(res.assignments[3].peak_idx, Some(1)); // CH3   -> 3H singlet
    assert_eq!(
        res.unassigned_peaks,
        vec![2],
        "Trace CDCl3 solvent peak must remain unassigned"
    );
    assert_eq!(res.assignments_for_peak(0).len(), 3);

    // ACS string must merge all 3 aromatic groups under ONE 7.22 (m, 5H, ...) entry
    let acs = format_acs_with_atom_labels(&res);
    assert_eq!(
        acs,
        "¹H NMR (400 MHz, CDCl3) δ 7.22 (m, 5H, o-ArH, m-ArH, p-ArH), 2.35 (s, 3H, CH3)."
    );

    // Negative guard: a 1H experimental peak must NOT absorb two 1H groups
    let two_1h = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![0],
            label: "H-1".to_string(),
            shift_ppm: 7.20,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "d".to_string(),
            couplings_hz: vec![7.5],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![1],
            label: "H-2".to_string(),
            shift_ppm: 7.22,
            sd_ppm: 0.35,
            expected_integral: 1.0,
            multiplicity: "d".to_string(),
            couplings_hz: vec![7.5],
        },
    ];
    let single_1h_peak = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 7.21,
        integral: Some(1.0),
        multiplicity: Some("d".to_string()),
        couplings_hz: vec![7.5],
        intensity: 1.0,
    }];
    let res_1h = auto_assign_1d_to_structure(&two_1h, &single_1h_peak, "1H", 400.0, "CDCl3");
    assert_eq!(
        res_1h.matched_count, 1,
        "A 1H peak must not absorb a second 1H group"
    );
}

#[test]
fn t24_4d_calibrated_sd_ppm_from_nmr_prediction_flows_into_cost_and_confidence() {
    use nmr_core::chem_analyt::nmr_predict::{
        predict_nmr, NmrNucleus, NmrPrediction, NmrSignal, ShiftSource,
    };
    use nmr_core::chem_analyt::AnalytMol;

    // 1. Verify from_nmr_signal preserves calibrated sd_ppm, floors tiny positive values,
    //    and defaults <= 0 / non-finite values cleanly.
    let base_sig = NmrSignal {
        atoms: vec![0],
        shift_ppm: 58.3,
        nuclei: 1,
        couplings: vec![],
        multiplet_lines: vec![],
        broad: false,
        sd_ppm: 0.90,
        sphere_level: 6,
        group_label: "CH2".to_string(),
        hose_hash: String::new(),
        hose_code: String::new(),
        solvent: Some("CDCl3".to_string()),
        source: ShiftSource::Ensemble,
        familiarity: None,
    };
    let g_cal = PredictedGroup1D::from_nmr_signal(0, &base_sig, true);
    assert!((g_cal.sd_ppm - 0.90).abs() < 1e-12);
    assert_eq!(g_cal.label, "CH2");

    let mut tiny_sig = base_sig.clone();
    tiny_sig.sd_ppm = 0.05;
    assert!((PredictedGroup1D::from_nmr_signal(0, &tiny_sig, true).sd_ppm - 0.50).abs() < 1e-12);
    assert!((PredictedGroup1D::from_nmr_signal(0, &tiny_sig, false).sd_ppm - 0.06).abs() < 1e-12);

    let mut bad_sig = base_sig.clone();
    bad_sig.sd_ppm = f64::NAN;
    assert!((PredictedGroup1D::from_nmr_signal(0, &bad_sig, true).sd_ppm - 4.0).abs() < 1e-12);
    bad_sig.sd_ppm = 0.0;
    assert!((PredictedGroup1D::from_nmr_signal(0, &bad_sig, false).sd_ppm - 0.40).abs() < 1e-12);

    // 2. Verify heteroscedastic Student-t + 2 ln(sigma / sigma_floor) scoring:
    //    - At moderate residual (+1.5 ppm), the 2 ln(sigma / sigma_floor) normalization penalty
    //      causes tight calibrated sd_ppm (0.9) to beat wide sd_ppm (3.6) instead of wide sigma
    //      unfairly winning on small z alone.
    //    - At larger residual (+3.0 ppm, >3 sigma for tight vs <1 sigma for wide), tight exceeds
    //      its uncertainty and incurs higher cost & lower confidence than wide.
    let mut wide_sig = base_sig.clone();
    wide_sig.sd_ppm = 3.6;
    let tight_pred = NmrPrediction {
        nucleus: NmrNucleus::C13,
        signals: vec![base_sig],
        solvent: "CDCl3".to_string(),
        uncertainty_warning: None,
    };
    let wide_pred = NmrPrediction {
        nucleus: NmrNucleus::C13,
        signals: vec![wide_sig],
        solvent: "CDCl3".to_string(),
        uncertainty_warning: None,
    };
    let groups_tight = PredictedGroup1D::from_nmr_prediction(&tight_pred);
    let groups_wide = PredictedGroup1D::from_nmr_prediction(&wide_pred);
    let moderate_peak = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 59.8, // +1.5 ppm residual
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let res_tight_mod =
        auto_assign_1d_to_structure(&groups_tight, &moderate_peak, "13C", 100.6, "CDCl3");
    let res_wide_mod =
        auto_assign_1d_to_structure(&groups_wide, &moderate_peak, "13C", 100.6, "CDCl3");
    assert!(
        res_tight_mod.assignments[0].cost < res_wide_mod.assignments[0].cost,
        "Heteroscedastic log(sigma) penalty must prevent wide sigma from beating tight at +1.5 ppm: tight={}, wide={}",
        res_tight_mod.assignments[0].cost,
        res_wide_mod.assignments[0].cost
    );

    let far_peak = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 61.3, // +3.0 ppm residual: 3.33 sigma under tight (0.9), 0.83 sigma under wide (3.6)
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let res_tight = auto_assign_1d_to_structure(&groups_tight, &far_peak, "13C", 100.6, "CDCl3");
    let res_wide = auto_assign_1d_to_structure(&groups_wide, &far_peak, "13C", 100.6, "CDCl3");
    assert!(
        res_tight.assignments[0].cost > res_wide.assignments[0].cost + 2.0,
        "Outside tight sigma (+3.0 ppm = 3.33 sigma), tight must yield strictly higher cost than wide: tight={}, wide={}",
        res_tight.assignments[0].cost,
        res_wide.assignments[0].cost
    );
    assert!(
        res_tight.assignments[0].confidence < res_wide.assignments[0].confidence,
        "Higher shift residual z must yield lower confidence: tight={}, wide={}",
        res_tight.assignments[0].confidence,
        res_wide.assignments[0].confidence
    );

    // 3. End-to-end ethyl acetate 13C assignment directly from embedded Ensemble `NmrPrediction`
    let etoac = AnalytMol::from_smiles("CC(=O)OCC").unwrap();
    let c13_pred = predict_nmr(&etoac, NmrNucleus::C13, Some("CDCl3"), None);
    let groups = PredictedGroup1D::from_nmr_prediction(&c13_pred);
    assert_eq!(groups.len(), 4);
    let exp_c13 = vec![
        ExperimentalPeak1D {
            peak_idx: 0,
            ppm: 14.2,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 1,
            ppm: 21.0,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 2,
            ppm: 60.4,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 1.0,
        },
        ExperimentalPeak1D {
            peak_idx: 3,
            ppm: 171.1,
            integral: None,
            multiplicity: None,
            couplings_hz: vec![],
            intensity: 0.5,
        },
    ];
    let assign_res = auto_assign_1d_to_structure(&groups, &exp_c13, "13C", 100.6, "CDCl3");
    assert_eq!(assign_res.matched_count, 4);
    assert!(assign_res.rmsd_ppm < 2.0);
    // Signals are sorted downfield->upfield (C=O, OCH2, Ac CH3, Et CH3) -> peaks 3, 2, 1, 0
    assert_eq!(assign_res.assignments[0].peak_idx, Some(3));
    assert_eq!(assign_res.assignments[1].peak_idx, Some(2));
    assert_eq!(assign_res.assignments[2].peak_idx, Some(1));
    assert_eq!(assign_res.assignments[3].peak_idx, Some(0));
}

#[test]
fn p1_7_predicted_groups_from_signals_with_sd_and_heteroscedastic_student_t_cost() {
    // 1. Verify `predicted_groups_from_signals_with_sd` populates calibrated `sd_ppm`,
    //    floors tiny values, and defaults invalid/missing entries while preserving `predicted_groups_from_signals`.
    let signals = vec![
        SpectrumSignal1D {
            ppm: 58.3,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![1],
            assignment_label: Some("CH2O".to_string()),
        },
        SpectrumSignal1D {
            ppm: 18.4,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![0],
            assignment_label: Some("CH3".to_string()),
        },
        SpectrumSignal1D {
            ppm: 128.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![2],
            assignment_label: Some("Ar".to_string()),
        },
        SpectrumSignal1D {
            ppm: f64::NAN,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
            integral: 1.0,
            atom_indices: vec![3],
            assignment_label: Some("Invalid".to_string()),
        },
    ];
    let sds = vec![0.85, 0.10, f64::NAN];
    let groups_c13 = predicted_groups_from_signals_with_sd(&signals, &sds, "13C");
    assert_eq!(groups_c13.len(), 3);
    assert!((groups_c13[0].sd_ppm - 0.85).abs() < 1e-12);
    assert!((groups_c13[1].sd_ppm - 0.50).abs() < 1e-12); // floored at 0.50 for 13C
    assert!((groups_c13[2].sd_ppm - 4.0).abs() < 1e-12); // NaN falls back to 4.0

    let groups_h1 = predicted_groups_from_signals_with_sd(&signals[..2], &[0.01, 0.22], "1H");
    assert!((groups_h1[0].sd_ppm - 0.06).abs() < 1e-12); // floored at 0.06 for 1H
    assert!((groups_h1[1].sd_ppm - 0.22).abs() < 1e-12);

    // Legacy `predicted_groups_from_signals` continues to use fixed defaults cleanly
    let groups_legacy = predicted_groups_from_signals(&signals, "13C");
    assert_eq!(groups_legacy.len(), 3);
    assert!((groups_legacy[0].sd_ppm - 4.0).abs() < 1e-12);

    // 2. Competitive matching with a missing peak:
    //    Tight high-confidence group (pred 50.0, sd=0.60) vs ambiguous wide-sigma group (pred 52.0, sd=5.0)
    //    competing for a single observed peak at 50.6 ppm.
    //    Without 2*ln(sigma/floor), wide sigma had smaller z (0.28 < 1.0) and stole the peak;
    //    with heteroscedastic Student-t + 2*ln(sigma/floor), the tight close prediction wins!
    let comp_groups = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![0],
            label: "C-tight".to_string(),
            shift_ppm: 50.0,
            sd_ppm: 0.60,
            expected_integral: 1.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![1],
            label: "C-wide".to_string(),
            shift_ppm: 52.0,
            sd_ppm: 5.00,
            expected_integral: 1.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
    ];
    let single_peak = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 50.6,
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let comp_res = auto_assign_1d_to_structure(&comp_groups, &single_peak, "13C", 125.7, "CDCl3");
    assert_eq!(comp_res.matched_count, 1);
    assert_eq!(
        comp_res.assignments[0].peak_idx,
        Some(0),
        "Tight high-confidence group must win peak over wide-sigma competitor: {:?}",
        comp_res.assignments
    );
    assert_eq!(comp_res.assignments[1].peak_idx, None);

    // Equal residuals: tight sd (0.60) also beats wide sd (5.00) at 0.5 ppm residual
    let equal_res_groups = vec![
        PredictedGroup1D {
            group_idx: 0,
            atom_indices: vec![0],
            label: "C-tight".to_string(),
            shift_ppm: 50.0,
            sd_ppm: 0.60,
            expected_integral: 1.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
        PredictedGroup1D {
            group_idx: 1,
            atom_indices: vec![1],
            label: "C-wide".to_string(),
            shift_ppm: 51.0,
            sd_ppm: 5.00,
            expected_integral: 1.0,
            multiplicity: "s".to_string(),
            couplings_hz: vec![],
        },
    ];
    let mid_peak = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 50.5,
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let eq_res = auto_assign_1d_to_structure(&equal_res_groups, &mid_peak, "13C", 125.7, "CDCl3");
    assert_eq!(eq_res.assignments[0].peak_idx, Some(0));
    assert_eq!(eq_res.assignments[1].peak_idx, None);

    // 3. Unassigned dummy balance:
    //    Valid wide-sigma predictions (13C sd=6.0 at 1.0 ppm offset; 1H X-H sd=1.5 at 0.5 ppm offset)
    //    must NOT collapse to the unassigned dummy, while a severe outlier (100 ppm off) obeys
    //    Student-t bounded cost and stays unassigned.
    let wide_valid_13c = vec![PredictedGroup1D {
        group_idx: 0,
        atom_indices: vec![0],
        label: "C-wide-valid".to_string(),
        shift_ppm: 120.0,
        sd_ppm: 6.0,
        expected_integral: 1.0,
        multiplicity: "s".to_string(),
        couplings_hz: vec![],
    }];
    let pk_13c = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 121.0,
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let res_wide_c = auto_assign_1d_to_structure(&wide_valid_13c, &pk_13c, "13C", 125.7, "CDCl3");
    assert_eq!(
        res_wide_c.matched_count, 1,
        "Valid wide-sigma 13C prediction must assign instead of collapsing to dummy"
    );

    let wide_valid_xh = vec![PredictedGroup1D {
        group_idx: 0,
        atom_indices: vec![0],
        label: "OH".to_string(),
        shift_ppm: 5.0,
        sd_ppm: 1.5,
        expected_integral: 1.0,
        multiplicity: "br s".to_string(),
        couplings_hz: vec![],
    }];
    let pk_xh = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 5.5,
        integral: Some(1.0),
        multiplicity: Some("br s".to_string()),
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let res_wide_xh = auto_assign_1d_to_structure(&wide_valid_xh, &pk_xh, "1H", 500.0, "CDCl3");
    assert_eq!(
        res_wide_xh.matched_count, 1,
        "Valid wide-sigma X-H prediction must assign instead of collapsing to dummy"
    );

    let outlier_pk = vec![ExperimentalPeak1D {
        peak_idx: 0,
        ppm: 220.0, // +100 ppm outlier
        integral: None,
        multiplicity: None,
        couplings_hz: vec![],
        intensity: 1.0,
    }];
    let res_outlier =
        auto_assign_1d_to_structure(&wide_valid_13c, &outlier_pk, "13C", 125.7, "CDCl3");
    assert_eq!(
        res_outlier.matched_count, 0,
        "Severe +100 ppm outlier must remain unassigned"
    );
}
