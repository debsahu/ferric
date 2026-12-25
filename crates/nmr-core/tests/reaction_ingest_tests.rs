use std::f64::consts::PI;

use nmr_core::nmr1d::{Experiment1DKind, Spectrum1D};
use nmr_core::reaction_monitor::{
    ingest_spectra_series, ingest_stacked_csv_str, ingest_stacked_jcamp_str,
    normalize_and_align_series, parse_bruker_acqus_time_and_gain, parse_bruker_vdlist_str,
    parse_varian_procpar_pad, synthesize_five_component_reaction, synthesize_stationary_control,
    synthesize_temperature_series, synthesize_vtna_pair, IngestConfig, IngestNormalization,
    KineticModelKind, SpeciesRole, SyntheticReactionConfig, TimeAxisSource,
};
use nmr_core::spectrum::AxisPpm;

fn lorentzian_spectrum(
    name: &str,
    axis: &AxisPpm,
    peaks: &[(f64, f64)],
    gamma_ppm: f64,
) -> Spectrum1D {
    let norm = gamma_ppm / PI;
    let g2 = gamma_ppm * gamma_ppm;
    let real = (0..axis.size)
        .map(|i| {
            let x = axis.index_to_ppm(i as f64);
            peaks
                .iter()
                .map(|&(c, area)| {
                    let d = x - c;
                    area * norm / (d * d + g2)
                })
                .sum()
        })
        .collect();
    Spectrum1D::new(name, Experiment1DKind::Proton1D, axis.clone(), real, None)
}

fn integrate_window(spec: &Spectrum1D, lo: f64, hi: f64) -> f64 {
    let mut area = 0.0_f64;
    for i in 0..(spec.real.len() - 1) {
        let x0 = spec.ppm_at(i);
        let x1 = spec.ppm_at(i + 1);
        let seg_lo = x0.min(x1);
        let seg_hi = x0.max(x1);
        if seg_hi <= lo || seg_lo >= hi {
            continue;
        }
        let a = seg_lo.max(lo);
        let b = seg_hi.min(hi);
        let span = seg_hi - seg_lo;
        if span <= 1e-18 {
            continue;
        }
        let (y_lo, y_hi) = if x0 <= x1 {
            (spec.real[i], spec.real[i + 1])
        } else {
            (spec.real[i + 1], spec.real[i])
        };
        let ya = y_lo + ((a - seg_lo) / span) * (y_hi - y_lo);
        let yb = y_lo + ((b - seg_lo) / span) * (y_hi - y_lo);
        area += 0.5 * (ya + yb) * (b - a);
    }
    area
}

fn peak_center_parabolic(spec: &Spectrum1D, center: f64, half_width: f64) -> f64 {
    let mut bi = 0usize;
    let mut by = f64::NEG_INFINITY;
    for i in 0..spec.real.len() {
        let x = spec.ppm_at(i);
        if (x - center).abs() <= half_width && spec.real[i] > by {
            by = spec.real[i];
            bi = i;
        }
    }
    if bi > 0 && bi + 1 < spec.real.len() {
        let y0 = spec.real[bi - 1];
        let y1 = spec.real[bi];
        let y2 = spec.real[bi + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-18 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            return spec.axis.index_to_ppm(bi as f64 + delta);
        }
    }
    spec.ppm_at(bi)
}

// ============================================================================
// vdlist / acqus / procpar parsing tests
// ============================================================================

#[test]
fn parse_vdlist_units_comments_and_errors() {
    let raw = r#"
        # header comment
        ; semicolon comment
        $$ jcamp comment
        0
        500us
        250MS
        2.5s # inline comment
        1.5 m
        0.5H
        12.0
    "#;
    let delays = parse_bruker_vdlist_str(raw).expect("valid vdlist");
    let expected = [0.0, 5e-4, 0.25, 2.5, 90.0, 1800.0, 12.0];
    assert_eq!(delays.len(), expected.len());
    for (got, exp) in delays.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
    }

    assert!(parse_bruker_vdlist_str("").is_err());
    assert!(parse_bruker_vdlist_str("# only comment\n; another\n").is_err());
    assert!(parse_bruker_vdlist_str("-1.0s").is_err());
    assert!(parse_bruker_vdlist_str("NaN").is_err());
    assert!(parse_bruker_vdlist_str("inf").is_err());
    assert!(parse_bruker_vdlist_str("-inf").is_err());
    assert!(parse_bruker_vdlist_str("5days").is_err());
    assert!(parse_bruker_vdlist_str("abc").is_err());
}

#[test]
fn parse_acqus_prefers_date_start_and_reads_procs_nc_proc() {
    let acqus = r#"
        ##TITLE= Parameter file
        ##$DATE= 1700000100
        ##$DATE_START= 1700000005.5
        ##$RG= 64.0
        ##$TE= 298.15
        ##$NS= 16
        ##$AQ= 2.0
        ##$D1= 1.5
    "#;
    let procs = "##$NC_proc= -3\n##$SI= 4096\n";
    let meta = parse_bruker_acqus_time_and_gain(acqus, Some(procs));
    assert_eq!(meta.epoch_s, Some(1700000005.5));
    assert_eq!(meta.used_date_start, Some(true));
    assert_eq!(meta.acquisition_duration_s, Some(56.0));
    assert_eq!(meta.receiver_gain, Some(64.0));
    assert_eq!(meta.temperature_k, Some(298.15));
    assert_eq!(meta.num_scans, Some(16));
    assert_eq!(meta.nc_proc, Some(-3));

    // Falls back to DATE when DATE_START is absent; ignores invalid RG/NC_proc.
    let acqus_fallback = "##$DATE= 1700000500\n##$RG= -4\n##$TE= NaN\n";
    let bad_procs = "##$NC_proc= 500\n";
    let meta2 = parse_bruker_acqus_time_and_gain(acqus_fallback, Some(bad_procs));
    assert_eq!(meta2.epoch_s, Some(1700000500.0));
    assert_eq!(meta2.used_date_start, Some(false));
    assert_eq!(meta2.acquisition_duration_s, None);
    assert_eq!(meta2.receiver_gain, None);
    assert_eq!(meta2.temperature_k, None);
    assert_eq!(meta2.nc_proc, None);

    // Falls back to TD / (2 * SW_h) for AQ and ##$D= array index 1 for D1.
    let acqus_td = "##$DATE_START= 1700000000\n##$NS= 8\n##$TD= 32768\n##$SW_h= 8192.0\n##$D= (0..3)\n0.0 3.0 0.0 0.0\n";
    let meta3 = parse_bruker_acqus_time_and_gain(acqus_td, None);
    assert_eq!(meta3.used_date_start, Some(true));
    assert_eq!(meta3.acquisition_duration_s, Some(8.0 * (2.0 + 3.0)));
}

#[test]
fn parse_varian_procpar_pad_valid_and_adversarial() {
    let single = "temp 1 1 100 -100 0 0 1 1 1 64\n1 25\n0\npad 1 1 1e+09 0 0 0 1 1 1 64\n4 0.0 10.5 30 60.25\n0\n";
    assert_eq!(
        parse_varian_procpar_pad(single).unwrap(),
        vec![0.0, 10.5, 30.0, 60.25]
    );

    let wrapped = "pad 1 1 1e+09 0 0 0 1 1 1 64\n5 0 5\n10 20\n40\n0\n";
    assert_eq!(
        parse_varian_procpar_pad(wrapped).unwrap(),
        vec![0.0, 5.0, 10.0, 20.0, 40.0]
    );

    assert!(parse_varian_procpar_pad("temp 1 1 0 0 0 0 1 1 1 64\n1 25\n0\n").is_err());
    assert!(parse_varian_procpar_pad("pad 1 1 0 0 0 0 1 1 1 64\n0\n").is_err());
    assert!(parse_varian_procpar_pad("pad 1 1 0 0 0 0 1 1 1 64\n3 0.0 -1.0 2.0\n").is_err());
    assert!(parse_varian_procpar_pad("pad 1 1 0 0 0 0 1 1 1 64\n3 0.0 NaN 2.0\n").is_err());
    assert!(parse_varian_procpar_pad("pad 1 1 0 0 0 0 1 1 1 64\n3 0.0 inf 2.0\n").is_err());
    assert!(parse_varian_procpar_pad("pad 1 1 0 0 0 0 1 1 1 64\n4 0.0 1.0\n").is_err());
}

// ============================================================================
// ingest_spectra_series / CSV / JCAMP tests
// ============================================================================

#[test]
fn ingest_spectra_series_sorts_and_validates() {
    let axis = AxisPpm::from_bounds("1H", 256, 8.0, 0.0, 400.0);
    let s0 = lorentzian_spectrum("s0", &axis, &[(4.0, 1.0)], 0.05);
    let s1 = lorentzian_spectrum("s1", &axis, &[(4.0, 2.0)], 0.05);
    let s2 = lorentzian_spectrum("s2", &axis, &[(4.0, 3.0)], 0.05);
    let cfg = IngestConfig {
        normalization: IngestNormalization::None,
        fallback_step_s: 30.0,
        ..IngestConfig::default()
    };

    // Unsorted timestamps are sorted ascending.
    let series = ingest_spectra_series(
        "test",
        vec![s2.clone(), s0.clone(), s1.clone()],
        Some(&[120.0, 0.0, 60.0]),
        &cfg,
    )
    .expect("valid unsorted series");
    assert_eq!(
        series.points.iter().map(|p| p.time_s).collect::<Vec<_>>(),
        vec![0.0, 60.0, 120.0]
    );
    assert_eq!(series.points[0].time_source, TimeAxisSource::Explicit);
    assert_eq!(series.points[0].spectrum.name, "s0");

    // Fallback uniform timestamps.
    let fb = ingest_spectra_series("fb", vec![s0.clone(), s1.clone()], None, &cfg).unwrap();
    assert_eq!(fb.points[0].time_s, 0.0);
    assert_eq!(fb.points[1].time_s, 30.0);
    assert_eq!(fb.points[0].time_source, TimeAxisSource::IndexFallback);

    // Adversarial rejections.
    assert!(ingest_spectra_series("empty", vec![], None, &cfg).is_err());
    assert!(
        ingest_spectra_series("len", vec![s0.clone(), s1.clone()], Some(&[0.0]), &cfg).is_err()
    );
    assert!(ingest_spectra_series(
        "neg",
        vec![s0.clone(), s1.clone()],
        Some(&[-1.0, 1.0]),
        &cfg
    )
    .is_err());
    assert!(ingest_spectra_series(
        "nan_t",
        vec![s0.clone(), s1.clone()],
        Some(&[0.0, f64::NAN]),
        &cfg
    )
    .is_err());

    let mut bad_val = s0.clone();
    bad_val.real[10] = f64::INFINITY;
    assert!(ingest_spectra_series("inf", vec![bad_val], Some(&[0.0]), &cfg).is_err());

    let diff_size_axis = AxisPpm::from_bounds("1H", 128, 8.0, 0.0, 400.0);
    let s_diff = lorentzian_spectrum("diff", &diff_size_axis, &[(4.0, 1.0)], 0.05);
    assert!(ingest_spectra_series("mismatch_n", vec![s0.clone(), s_diff], None, &cfg).is_err());

    let diff_bounds_axis = AxisPpm::from_bounds("1H", 256, 9.0, 0.0, 400.0);
    let s_bounds = lorentzian_spectrum("bounds", &diff_bounds_axis, &[(4.0, 1.0)], 0.05);
    assert!(ingest_spectra_series("mismatch_b", vec![s0.clone(), s_bounds], None, &cfg).is_err());

    let asc_axis = AxisPpm {
        label: "1H".to_string(),
        size: 16,
        first_ppm: 0.0,
        step_ppm: 0.5,
        obs_mhz: 400.0,
    };
    let s_asc = Spectrum1D::new(
        "asc",
        Experiment1DKind::Proton1D,
        asc_axis,
        vec![0.0; 16],
        None,
    );
    assert!(ingest_spectra_series("asc", vec![s_asc], None, &cfg).is_err());
}

#[test]
fn ingest_stacked_csv_and_tsv_roundtrip_and_errors() {
    let csv = "\
# stacked csv reaction
ppm,t=2.0min,60s,t=0,0.5h
1.0,1.0,0.5,0.1,2.0
2.0,2.0,1.0,0.2,4.0
3.0,3.0,1.5,0.3,6.0
4.0,4.0,2.0,0.4,8.0
";
    let cfg = IngestConfig {
        normalization: IngestNormalization::None,
        ..IngestConfig::default()
    };
    let series = ingest_stacked_csv_str("csv_rxn", csv, 400.0, &cfg).expect("valid ascending CSV");
    assert_eq!(
        series.points.iter().map(|p| p.time_s).collect::<Vec<_>>(),
        vec![0.0, 60.0, 120.0, 1800.0]
    );
    assert!(series.points[0].spectrum.axis.step_ppm < 0.0);
    assert!((series.points[0].spectrum.ppm_at(0) - 4.0).abs() < 1e-12);
    assert!((series.points[0].spectrum.real[0] - 0.4).abs() < 1e-12);
    assert_eq!(
        series.points[0].time_source,
        TimeAxisSource::StackedFileHeader
    );

    // Tab-delimited with non-numeric headers falls back to IndexFallback.
    let tsv = "ppm\trunA\trunB\n4.0\t1.0\t2.0\n2.0\t3.0\t4.0\n";
    let tsv_series = ingest_stacked_csv_str(
        "tsv",
        tsv,
        500.0,
        &IngestConfig {
            fallback_step_s: 45.0,
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        },
    )
    .unwrap();
    assert_eq!(tsv_series.points[1].time_s, 45.0);
    assert_eq!(
        tsv_series.points[0].time_source,
        TimeAxisSource::IndexFallback
    );

    // Adversarial cases.
    assert!(ingest_stacked_csv_str("empty", "", 400.0, &cfg).is_err());
    assert!(ingest_stacked_csv_str("onecol", "ppm\n4.0\n2.0\n", 400.0, &cfg).is_err());
    assert!(
        ingest_stacked_csv_str("ragged", "ppm,0s,10s\n4.0,1.0\n2.0,2.0,3.0\n", 400.0, &cfg)
            .is_err()
    );
    assert!(ingest_stacked_csv_str("nan", "ppm,0s\n4.0,NaN\n2.0,1.0\n", 400.0, &cfg).is_err());
    assert!(ingest_stacked_csv_str("inf", "ppm,0s\n4.0,inf\n2.0,1.0\n", 400.0, &cfg).is_err());
    assert!(ingest_stacked_csv_str(
        "nonmono",
        "ppm,0s\n4.0,1.0\n2.0,1.0\n3.0,1.0\n",
        400.0,
        &cfg
    )
    .is_err());
    assert!(ingest_stacked_csv_str("negt", "ppm,-5s\n4.0,1.0\n2.0,1.0\n", 400.0, &cfg).is_err());
    assert!(ingest_stacked_csv_str("nant", "ppm,NaN\n4.0,1.0\n2.0,1.0\n", 400.0, &cfg).is_err());
}

#[test]
fn ingest_stacked_jcamp_multiblock() {
    let jdx = "\
##TITLE= Reaction block B t=120s
##JCAMP-DX= 5.01
##DATA TYPE= NMR SPECTRUM
##.OBSERVE FREQUENCY= 500.0
##FIRSTX= 10.0
##LASTX= 0.0
##NPOINTS= 4
##XYDATA= (X++(Y..Y))
10.0 0.1 0.5 1.0 0.2
##END=
##TITLE= Reaction block A
##JCAMP-DX= 5.01
##DATA TYPE= NMR SPECTRUM
##TIME= 0s
##.OBSERVE FREQUENCY= 500.0
##FIRSTX= 10.0
##LASTX= 0.0
##NPOINTS= 4
##XYDATA= (X++(Y..Y))
10.0 0.2 0.3 0.4 0.1
##END=
";
    let cfg = IngestConfig {
        normalization: IngestNormalization::None,
        ..IngestConfig::default()
    };
    let series = ingest_stacked_jcamp_str("jdx_rxn", jdx, &cfg).expect("valid stacked JCAMP");
    assert_eq!(series.points.len(), 2);
    assert_eq!(series.points[0].time_s, 0.0);
    assert_eq!(series.points[1].time_s, 120.0);
    assert_eq!(
        series.points[0].time_source,
        TimeAxisSource::StackedFileHeader
    );
    assert!((series.points[0].spectrum.real[1] - 0.3).abs() < 1e-12);
    assert!((series.points[1].spectrum.real[2] - 1.0).abs() < 1e-12);

    assert!(ingest_stacked_jcamp_str("empty_jdx", "", &cfg).is_err());
}

// ============================================================================
// Normalization & alignment tests
// ============================================================================

#[test]
fn normalize_rg_nc_proc_ref_area_and_alignment() {
    let axis = AxisPpm::from_bounds("1H", 2048, 10.0, 0.0, 400.0);
    let shift0 = 0.018_f64;
    let rg0 = 32.0_f64;
    let nc0 = 2_i32; // factor 2^2 = 4 -> total raw scale 128
    let raw_scale0 = rg0 * 2.0_f64.powi(nc0);

    let mut s0 = lorentzian_spectrum(
        "s0",
        &axis,
        &[
            (0.5 + shift0, 1.0 * raw_scale0),
            (5.0 + shift0, 2.0 * raw_scale0),
        ],
        0.02,
    );
    s0.temperature_k = Some(298.15);

    let mut series = ingest_spectra_series(
        "norm_test",
        vec![s0],
        Some(&[0.0]),
        &IngestConfig {
            normalization: IngestNormalization::None,
            ..IngestConfig::default()
        },
    )
    .unwrap();
    series.points[0].receiver_gain = Some(rg0);
    series.points[0].nc_proc = Some(nc0);

    let cfg = IngestConfig {
        ref_target_ppm: Some(0.5),
        ref_search_half_width_ppm: 0.1,
        max_ref_drift_ppm: 0.01, // smaller than 0.018 to verify warning emission
        ref_integral_window_ppm: Some((0.35, 0.65)),
        ref_target_area: 1.0,
        normalization: IngestNormalization::ReceiverGainAndRefArea,
        fallback_step_s: 60.0,
    };
    normalize_and_align_series(&mut series, &cfg).expect("normalize succeeds");
    assert_eq!(series.warnings.len(), 1, "expected drift warning");
    assert!((series.points[0].applied_shift_ppm + shift0).abs() < 0.002);

    let aligned_ref = peak_center_parabolic(&series.points[0].spectrum, 0.5, 0.05);
    assert!(
        (aligned_ref - 0.5).abs() < 0.001,
        "aligned_ref={aligned_ref}"
    );
    let ref_area = integrate_window(&series.points[0].spectrum, 0.35, 0.65);
    assert!((ref_area - 1.0).abs() < 1e-6, "ref_area={ref_area}");
    // Integrate analyte over the same ±0.15 ppm half-width so Lorentzian wing fraction cancels identically.
    let analyte_area_matched = integrate_window(&series.points[0].spectrum, 4.85, 5.15);
    assert!(
        (analyte_area_matched - 2.0).abs() < 1e-2,
        "analyte_area_matched={analyte_area_matched}"
    );
    // And verify the wider ±0.30 ppm window matches exact analytic Lorentzian wing ratio (atan(15)/atan(7.5)).
    let analyte_area_wide = integrate_window(&series.points[0].spectrum, 4.7, 5.3);
    let expected_wide = 2.0 * (15.0_f64.atan() / 7.5_f64.atan());
    assert!(
        (analyte_area_wide - expected_wide).abs() < 1e-2,
        "analyte_area_wide={analyte_area_wide}, expected={expected_wide}"
    );

    // Reject invalid RG and out-of-bounds NC_proc.
    let mut bad_rg = series.clone();
    bad_rg.points[0].receiver_gain = Some(0.0);
    assert!(normalize_and_align_series(&mut bad_rg, &cfg).is_err());

    let mut bad_nc = series.clone();
    bad_nc.points[0].nc_proc = Some(200);
    assert!(normalize_and_align_series(&mut bad_nc, &cfg).is_err());

    let mut zero_ref = series.clone();
    zero_ref.points[0].spectrum.real.fill(0.0);
    assert!(normalize_and_align_series(&mut zero_ref, &cfg).is_err());
}

// ============================================================================
// Filesystem ingest tests (non-wasm32)
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn ingest_bruker_directories_and_pseudo2d() {
    use nmr_core::reaction_monitor::{ingest_bruker_pseudo2d_dir, ingest_directory_series};
    use nmr_core::spectrum::{write_bruker_pdata_2d, Spectrum2D};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::temp_dir().join(format!("ferric_p33_t1_{}_{}", std::process::id(), uniq));
    let seq_dir = base.join("seq");
    let axis = AxisPpm::from_bounds("1H", 64, 10.0, 0.0, 400.0);

    // Create numbered subdirs 1/, 2/, 10/ (tests numeric sort order!).
    let entries = [
        (10u64, 120.0_f64, 32.0_f64, 100.0_f64),
        (1, 0.0, 16.0, 50.0),
        (2, 60.0, 64.0, 200.0),
    ];
    for (expno, dt, rg, amp) in entries {
        let pdir = seq_dir.join(expno.to_string()).join("pdata").join("1");
        fs::create_dir_all(&pdir).unwrap();
        let acqus = format!(
            "##$DATE_START= {:.1}\n##$RG= {:.1}\n##$TE= 298.0\n##$NS= 8\n##$NUC1= <1H>\n",
            1700000000.0 + dt,
            rg
        );
        fs::write(seq_dir.join(expno.to_string()).join("acqus"), acqus).unwrap();
        let sw_hz = axis.sw_ppm() * axis.obs_mhz;
        let procs = format!(
            "##$SI= {}\n##$SF= {:.6}\n##$SW_p= {:.6}\n##$OFFSET= {:.6}\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 1\n",
            axis.size, axis.obs_mhz, sw_hz, axis.first_ppm
        );
        fs::write(pdir.join("procs"), procs).unwrap();
        // Raw int32 scaled so `int * 2^NC_proc = amp * rg` (with NC_proc=1, store amp*rg/2).
        let mut bytes = Vec::with_capacity(axis.size * 4);
        for i in 0..axis.size {
            let v = if i == 32 { (amp * rg / 2.0) as i32 } else { 0 };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(pdir.join("1r"), bytes).unwrap();
    }

    let cfg = IngestConfig {
        normalization: IngestNormalization::ReceiverGain,
        ..IngestConfig::default()
    };
    let seq = ingest_directory_series(&seq_dir, &cfg).expect("ingest Bruker 1D directory");
    assert_eq!(seq.points.len(), 3);
    assert_eq!(
        seq.points.iter().map(|p| p.time_s).collect::<Vec<_>>(),
        vec![0.0, 60.0, 120.0]
    );
    assert_eq!(seq.points[0].time_source, TimeAxisSource::BrukerAcqusDate);
    assert!((seq.points[0].spectrum.real[32] - 50.0).abs() < 1e-6);
    assert!((seq.points[1].spectrum.real[32] - 200.0).abs() < 1e-6);
    assert!((seq.points[2].spectrum.real[32] - 100.0).abs() < 1e-6);

    // Processed Bruker pseudo-2D 2rr directory.
    let p2d_dir = base.join("pseudo2d");
    let p2d_pdata = p2d_dir.join("pdata").join("1");
    fs::create_dir_all(&p2d_pdata).unwrap();
    fs::write(
        p2d_dir.join("acqus"),
        "##$DATE_START= 1700000000\n##$RG= 16\n##$TE= 300.0\n",
    )
    .unwrap();
    fs::write(p2d_dir.join("vdlist"), "0s\n15s\n45s\n").unwrap();
    let ay = AxisPpm::from_bounds("T", 3, 2.0, 0.0, 1.0);
    let mut data = vec![0.0_f32; 64 * 3];
    data[10] = 160.0;
    data[64 + 10] = 320.0;
    data[2 * 64 + 10] = 480.0;
    let spec2d = Spectrum2D {
        name: "p2d".to_string(),
        axis_x: axis.clone(),
        axis_y: ay,
        data,
    };
    write_bruker_pdata_2d(&p2d_pdata, &spec2d).unwrap();
    let p2d = ingest_bruker_pseudo2d_dir(&p2d_dir, &cfg).expect("ingest pseudo2d 2rr");
    assert_eq!(p2d.points.len(), 3);
    assert_eq!(p2d.points[2].time_s, 45.0);
    assert_eq!(p2d.points[0].time_source, TimeAxisSource::BrukerVdlist);
    assert!((p2d.points[0].spectrum.real[10] - 10.0).abs() < 0.05);
    assert!((p2d.points[1].spectrum.real[10] - 20.0).abs() < 0.05);
    assert!((p2d.points[2].spectrum.real[10] - 30.0).abs() < 0.05);

    // Raw Bruker pseudo-2D `ser` directory.
    let ser_dir = base.join("pseudo2d_ser");
    fs::create_dir_all(&ser_dir).unwrap();
    let td = 32usize; // 16 complex points
    let td2 = 3usize;
    fs::write(
        ser_dir.join("acqus"),
        format!(
            "##$TD= {td}\n##$SFO1= 400.0\n##$SW_h= 4000.0\n##$O1P= 5.0\n##$RG= 8\n##$BYTORDA= 0\n##$DTYPA= 0\n"
        ),
    ).unwrap();
    fs::write(ser_dir.join("acqu2s"), format!("##$TD= {td2}\n")).unwrap();
    fs::write(ser_dir.join("vdlist"), "0s\n10s\n20s\n").unwrap();
    let mut ser_bytes = Vec::with_capacity(td2 * td * 4);
    for row in 0..td2 {
        for k in 0..(td / 2) {
            let re = if k == 0 { ((row + 1) * 800) as i32 } else { 0 };
            ser_bytes.extend_from_slice(&re.to_le_bytes());
            ser_bytes.extend_from_slice(&0_i32.to_le_bytes());
        }
    }
    fs::write(ser_dir.join("ser"), ser_bytes).unwrap();
    let ser = ingest_bruker_pseudo2d_dir(&ser_dir, &cfg).expect("ingest pseudo2d ser");
    assert_eq!(ser.points.len(), 3);
    assert_eq!(ser.points[1].time_s, 10.0);
    assert!(
        ser.points[2].spectrum.real.iter().sum::<f64>()
            > ser.points[0].spectrum.real.iter().sum::<f64>()
    );

    // Clean error on missing acqus / missing dir.
    let _ = fs::remove_file(ser_dir.join("acqus"));
    assert!(ingest_bruker_pseudo2d_dir(&ser_dir, &cfg).is_err());
    assert!(ingest_directory_series(base.join("does_not_exist"), &cfg).is_err());

    let _ = fs::remove_dir_all(&base);
}

// ============================================================================
// Synthetic reaction generators & end-to-end recovery tests
// ============================================================================

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn ingest_bruker_midpoint_adjustment_and_mixed_date_warning() {
    use nmr_core::reaction_monitor::ingest_directory_series;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::temp_dir().join(format!("ferric_p33_n3_{}_{}", std::process::id(), uniq));
    let axis = AxisPpm::from_bounds("1H", 32, 10.0, 0.0, 400.0);
    let sw_hz = axis.sw_ppm() * axis.obs_mhz;
    let procs = format!(
        "##$SI= {}\n##$SF= {:.6}\n##$SW_p= {:.6}\n##$OFFSET= {:.6}\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n",
        axis.size, axis.obs_mhz, sw_hz, axis.first_ppm
    );
    let mut bytes = Vec::with_capacity(axis.size * 4);
    for i in 0..axis.size {
        let v: i32 = if i == 16 { 100 } else { 0 };
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    // 1. Midpoint adjustment: varying NS shifts DATE_START midpoints by 0.5 * NS * (AQ + D1).
    let mid_dir = base.join("midpoint");
    for (expno, date_start, ns) in [(1u64, 1700000000.0, 8u32), (2, 1700000100.0, 32)] {
        let pdir = mid_dir.join(expno.to_string()).join("pdata").join("1");
        fs::create_dir_all(&pdir).unwrap();
        let acqus = format!(
            "##$DATE_START= {date_start:.1}\n##$NS= {ns}\n##$AQ= 2.0\n##$D1= 2.0\n##$RG= 16.0\n"
        );
        fs::write(mid_dir.join(expno.to_string()).join("acqus"), acqus).unwrap();
        fs::write(pdir.join("procs"), &procs).unwrap();
        fs::write(pdir.join("1r"), &bytes).unwrap();
    }
    let cfg = IngestConfig {
        normalization: IngestNormalization::None,
        ..IngestConfig::default()
    };
    let mid_series = ingest_directory_series(&mid_dir, &cfg).expect("midpoint ingest");
    // exp1 midpoint = 1700000000 + 0.5*(8*4) = 1700000016
    // exp2 midpoint = 1700000100 + 0.5*(32*4) = 1700000164
    // delta = 148 s (vs 100 s unadjusted!)
    assert!((mid_series.points[0].time_s - 0.0).abs() < 1e-9);
    assert!((mid_series.points[1].time_s - 148.0).abs() < 1e-9);
    assert!(mid_series.warnings.is_empty());

    // 2. Mixed DATE_START and DATE-only emits an explicit warning.
    let mix_dir = base.join("mixed");
    for (expno, acqus) in [
        (
            1u64,
            "##$DATE_START= 1700000000.0\n##$NS= 10\n##$AQ= 2.0\n##$D1= 0.0\n##$RG= 16.0\n",
        ),
        (2, "##$DATE= 1700000100.0\n##$RG= 16.0\n"),
    ] {
        let pdir = mix_dir.join(expno.to_string()).join("pdata").join("1");
        fs::create_dir_all(&pdir).unwrap();
        fs::write(mix_dir.join(expno.to_string()).join("acqus"), acqus).unwrap();
        fs::write(pdir.join("procs"), &procs).unwrap();
        fs::write(pdir.join("1r"), &bytes).unwrap();
    }
    let mix_series = ingest_directory_series(&mix_dir, &cfg).expect("mixed ingest");
    assert!(
        mix_series
            .warnings
            .iter()
            .any(|w| w.contains("DATE_START") && w.contains("DATE")),
        "expected mixed DATE_START/DATE warning, got {:?}",
        mix_series.warnings
    );
    // exp1 midpoint = 1700000010, exp2 DATE = 1700000100 -> delta = 90 s.
    assert!((mix_series.points[1].time_s - 90.0).abs() < 1e-9);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn synthetic_five_component_mass_balance_and_rg_ref_recovery() {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 20,
        duration_s: 1200.0,
        n_points_ppm: 2048,
        ppm_max: 10.0,
        ppm_min: 0.0,
        obs_mhz: 400.0,
        linewidth_hz: 1.5,
        noise_sigma: 0.001,
        seed: 7,
        vary_receiver_gain: true,
        ref_jitter_ppm: 0.02,
    };
    let (mut series, truth) = synthesize_five_component_reaction(&cfg, 0.005, 0.002);
    assert_eq!(truth.model, KineticModelKind::SecondOrderConsecutiveAbip);
    assert_eq!(
        truth.species_roles,
        vec![
            SpeciesRole::Reactant,
            SpeciesRole::Reactant,
            SpeciesRole::Intermediate,
            SpeciesRole::Product,
        ]
    );
    assert_eq!(series.points.len(), 20);
    assert_eq!(series.ref_target_ppm, Some(truth.internal_std_ppm));

    // Exact RK4 mass balance: [A]+[I]+[P] == A0 and [B]+[I]+[P] == B0.
    for t in 0..truth.times_s.len() {
        let mb_a =
            truth.concentrations[0][t] + truth.concentrations[2][t] + truth.concentrations[3][t];
        let mb_b =
            truth.concentrations[1][t] + truth.concentrations[2][t] + truth.concentrations[3][t];
        assert!(
            (mb_a - 1.0).abs() < 1e-10,
            "mass balance A err at t={t}: {mb_a}"
        );
        assert!(
            (mb_b - 1.0).abs() < 1e-10,
            "mass balance B err at t={t}: {mb_b}"
        );
    }

    // Intermediate exhibits a true rise-then-decay apex.
    let i_traj = &truth.concentrations[2];
    let (apex_idx, &apex_val) = i_traj
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!(
        apex_idx > 0 && apex_idx < i_traj.len() - 1,
        "apex_idx={apex_idx}"
    );
    assert!(apex_val > i_traj[0] + 0.1 && apex_val > *i_traj.last().unwrap() + 0.02);

    // End-to-end RG normalization + internal-reference alignment recovers peak positions & areas.
    let is_ppm = truth.internal_std_ppm;
    let ingest_cfg = IngestConfig {
        ref_target_ppm: Some(is_ppm),
        ref_search_half_width_ppm: 0.12,
        max_ref_drift_ppm: 0.05,
        ref_integral_window_ppm: Some((is_ppm - 0.25, is_ppm + 0.25)),
        ref_target_area: truth.internal_std_conc,
        normalization: IngestNormalization::ReceiverGainAndRefArea,
        fallback_step_s: 60.0,
    };
    normalize_and_align_series(&mut series, &ingest_cfg).expect("normalize synthetic series");

    for (idx, pt) in series.points.iter().enumerate() {
        let pos = peak_center_parabolic(&pt.spectrum, is_ppm, 0.06);
        assert!(
            (pos - is_ppm).abs() < 0.002,
            "t={idx}: ref peak at {pos}, expected {is_ppm}"
        );
        // Check A and P integrals track ground truth closely (accounting for ±0.35 ppm Lorentzian wing factor).
        let is_raw_area = integrate_window(&pt.spectrum, is_ppm - 0.35, is_ppm + 0.35);
        for (sp_idx, &sp_ppm) in truth.species_ppm.iter().enumerate() {
            let sp_area = integrate_window(&pt.spectrum, sp_ppm - 0.35, sp_ppm + 0.35);
            let est_conc = sp_area / is_raw_area;
            let gt_conc = truth.concentrations[sp_idx][idx];
            assert!(
                (est_conc - gt_conc).abs() < 0.015,
                "t={idx}, sp={sp_idx}: est={est_conc:.4}, gt={gt_conc:.4}"
            );
        }
    }

    // With ppm_min = -1.0, internal standard sits at exact 0.00 ppm.
    let cfg_tms = SyntheticReactionConfig {
        ppm_min: -1.0,
        n_timepoints: 3,
        ..cfg
    };
    let (_, truth_tms) = synthesize_five_component_reaction(&cfg_tms, 0.005, 0.002);
    assert_eq!(truth_tms.internal_std_ppm, 0.0);

    // Deterministic reproducibility.
    let (s1, t1) = synthesize_five_component_reaction(&cfg, 0.005, 0.002);
    let (s2, t2) = synthesize_five_component_reaction(&cfg, 0.005, 0.002);
    assert_eq!(s1, s2);
    assert_eq!(t1, t2);
}

#[test]
fn synthetic_stationary_vtna_and_eyring_generators() {
    let cfg = SyntheticReactionConfig {
        n_timepoints: 8,
        noise_sigma: 0.0005,
        vary_receiver_gain: true,
        ref_jitter_ppm: 0.015,
        seed: 99,
        ..SyntheticReactionConfig::default()
    };
    let mut ctrl = synthesize_stationary_control(&cfg);
    let is_ppm = ctrl.ref_target_ppm.unwrap();
    normalize_and_align_series(
        &mut ctrl,
        &IngestConfig {
            ref_target_ppm: Some(is_ppm),
            ref_search_half_width_ppm: 0.10,
            max_ref_drift_ppm: 0.05,
            ref_integral_window_ppm: Some((is_ppm - 0.25, is_ppm + 0.25)),
            ref_target_area: 1.0,
            normalization: IngestNormalization::ReceiverGainAndRefArea,
            fallback_step_s: 60.0,
        },
    )
    .unwrap();
    for pt in &ctrl.points {
        let a_area = integrate_window(&pt.spectrum, 7.20 - 0.30, 7.20 + 0.30);
        let is_area = integrate_window(&pt.spectrum, is_ppm - 0.30, is_ppm + 0.30);
        assert!(((a_area / is_area) - 1.0).abs() < 0.01);
    }

    // VTNA pair: 2 runs at catalyst loadings 0.05 and 0.10.
    let runs = synthesize_vtna_pair(1.5, 0.05, 123);
    assert_eq!(runs.len(), 2);
    assert_ne!(runs[0].catalyst_conc[0], runs[1].catalyst_conc[0]);
    assert!(runs[1].product_or_substrate_conc[5] > runs[0].product_or_substrate_conc[5]);
    assert_eq!(runs, synthesize_vtna_pair(1.5, 0.05, 123));

    // Exact Eyring temperature series.
    let temps = [280.0, 290.0, 300.0, 310.0, 320.0];
    let dh_kj = 72.0;
    let ds_j = -35.0;
    let pts = synthesize_temperature_series(dh_kj, ds_j, &temps, 0.0, 7);
    assert_eq!(pts.len(), temps.len());
    const KB: f64 = 1.380_649e-23;
    const H: f64 = 6.626_070_15e-34;
    const R: f64 = 8.314_462_618;
    for pt in &pts {
        let expected = (KB * pt.temperature_k / H)
            * (-(dh_kj * 1000.0) / (R * pt.temperature_k) + ds_j / R).exp();
        let rel_err = (pt.rate_constant - expected).abs() / expected;
        assert!(rel_err < 1e-12, "T={} rel_err={rel_err}", pt.temperature_k);
    }

    let noisy = synthesize_temperature_series(dh_kj, ds_j, &temps, 0.02, 7);
    assert_eq!(noisy.len(), temps.len());
    assert!(noisy
        .iter()
        .all(|p| p.rate_constant.is_finite() && p.rate_constant > 0.0));
    assert_eq!(
        noisy,
        synthesize_temperature_series(dh_kj, ds_j, &temps, 0.02, 7)
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn bounded_directory_ingest_enforces_limits_without_prevalidate_pass() {
    use nmr_core::reaction_monitor::{
        ingest_directory_series_bounded, DirectoryIngestErrorKind, DirectoryIngestLimits,
    };

    let tmp = std::env::temp_dir().join(format!("ferric_bounded_rxn_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let csv_path = tmp.join("series.csv");
    std::fs::write(
        &csv_path,
        "ppm,0,60\n8.0,0.0,0.0\n7.0,1.0,0.5\n6.0,0.0,0.5\n",
    )
    .unwrap();

    let ok_limits = DirectoryIngestLimits {
        max_depth: 4,
        max_files: 8,
        max_file_bytes: 1024,
        max_total_bytes: 2048,
        reject_symlinks: true,
    };
    let s = ingest_directory_series_bounded(&tmp, &IngestConfig::default(), ok_limits)
        .expect("bounded ingest ok");
    assert_eq!(s.points.len(), 2);

    let tiny_file = DirectoryIngestLimits {
        max_file_bytes: 10,
        ..ok_limits
    };
    let err = ingest_directory_series_bounded(&tmp, &IngestConfig::default(), tiny_file)
        .expect_err("must reject oversize file");
    assert_eq!(err.kind, DirectoryIngestErrorKind::FileTooLarge, "{err}");

    let zero_files = DirectoryIngestLimits {
        max_files: 0,
        ..ok_limits
    };
    let err = ingest_directory_series_bounded(&tmp, &IngestConfig::default(), zero_files)
        .expect_err("must reject file count cap");
    assert_eq!(
        err.kind,
        DirectoryIngestErrorKind::FileCountExceeded,
        "{err}"
    );

    let tiny_total = DirectoryIngestLimits {
        max_total_bytes: 10,
        ..ok_limits
    };
    let err = ingest_directory_series_bounded(&tmp, &IngestConfig::default(), tiny_total)
        .expect_err("must reject total bytes cap");
    assert_eq!(
        err.kind,
        DirectoryIngestErrorKind::TotalSizeExceeded,
        "{err}"
    );

    // S3: Empty folder literally named `symlink_test` must return Parse (NOT SymlinkRejected).
    let sym_name_dir = tmp.join("symlink_test");
    std::fs::create_dir_all(&sym_name_dir).unwrap();
    let err = ingest_directory_series_bounded(&sym_name_dir, &IngestConfig::default(), ok_limits)
        .expect_err("empty folder must error");
    assert_eq!(err.kind, DirectoryIngestErrorKind::Parse, "{err}");

    #[cfg(unix)]
    {
        let sym_dir = tmp.join("sym");
        std::fs::create_dir_all(&sym_dir).unwrap();
        std::os::unix::fs::symlink(&csv_path, sym_dir.join("link.csv")).unwrap();
        let err = ingest_directory_series_bounded(&sym_dir, &IngestConfig::default(), ok_limits)
            .expect_err("must reject symlink");
        assert_eq!(err.kind, DirectoryIngestErrorKind::SymlinkRejected, "{err}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
