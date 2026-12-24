use std::collections::BTreeMap;

use nmr_core::potenci::{
    ionic_strength_pka_shift, predict_potenci_coil_shifts, protonation_fraction, PotenciConditions,
};
use nmr_core::struct_shifts::{
    apply_opt_in_homology_transfer, blend_3d_and_potenci_shifts, blend_shift_value,
    predict_structure_shifts, smoothstep_plddt_weight, HomologyDonorMetadata,
    HomologyTransferConfig, ShiftSourceKind, StructShiftConfig, StructureModel,
};

fn build_alpha_helical_model(res_names: &[&str], uniform_plddt: Option<f64>) -> StructureModel {
    let n = res_names.len();
    let seq_ids: Vec<i32> = (1..=(n as i32)).collect();
    let names: Vec<String> = res_names.iter().map(|s| s.to_string()).collect();
    let ca_coords: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let t = (i as f64) * 100.0_f64.to_radians();
            [2.3 * t.cos(), 2.3 * t.sin(), 1.5 * (i as f64)]
        })
        .collect();
    let phi = vec![Some(-63.5); n];
    let psi = vec![Some(-42.0); n];
    let chi1 = vec![Some(-65.0); n];
    let mut model =
        StructureModel::from_ca_and_torsions("A", &seq_ids, &names, &ca_coords, &phi, &psi, &chi1)
            .expect("valid synthetic alpha helix");
    for r in &mut model.residues {
        r.plddt = uniform_plddt;
    }
    model
}

#[test]
fn henderson_hasselbalch_and_debye_huckel_properties() {
    assert!((protonation_fraction(6.5, 6.5) - 0.5).abs() < 1e-12);
    assert!(protonation_fraction(2.0, 6.5) > 0.999);
    assert!(protonation_fraction(11.0, 6.5) < 0.001);
    assert!((protonation_fraction(1000.0, 6.5) - 0.0).abs() < 1e-12);
    assert!((protonation_fraction(-1000.0, 6.5) - 1.0).abs() < 1e-12);
    let nan_val = protonation_fraction(f64::NAN, 6.5);
    assert!(nan_val.is_finite() && (0.0..=1.0).contains(&nan_val));

    let mut prev = 1.0;
    for step in 0..=140 {
        let ph = (step as f64) * 0.1;
        let f = protonation_fraction(ph, 6.4);
        assert!(f.is_finite() && (0.0..=1.0).contains(&f));
        assert!(f <= prev + 1e-15);
        prev = f;
    }

    assert_eq!(ionic_strength_pka_shift(1.0, 0.0), 0.0);
    assert_eq!(ionic_strength_pka_shift(-1.0, 0.0), 0.0);
    assert_eq!(ionic_strength_pka_shift(1.0, -0.5), 0.0);
    assert_eq!(ionic_strength_pka_shift(f64::NAN, 0.15), 0.0);

    // Acidic group (charge_product = +1.0): ΔpKa < 0 and strictly decreases with ionic strength.
    let i_vals = [0.01, 0.05, 0.15, 0.50, 1.00];
    let mut prev_acid = 0.0;
    let mut prev_base = 0.0;
    for i in i_vals {
        let d_acid = ionic_strength_pka_shift(1.0, i);
        let d_base = ionic_strength_pka_shift(-1.0, i);
        assert!(d_acid < prev_acid);
        assert!(d_base > prev_base);
        let expected = -0.509 * i.sqrt() / (1.0 + i.sqrt());
        assert!((d_acid - expected).abs() < 1e-12);
        assert!((d_base + expected).abs() < 1e-12);
        prev_acid = d_acid;
        prev_base = d_base;
    }
}

#[test]
fn potenci_ph_titration_directions_his_asp_glu() {
    let low_ph = PotenciConditions {
        ph: 4.0,
        temperature_k: 298.15,
        ionic_strength_m: 0.15,
    };
    let high_ph = PotenciConditions {
        ph: 8.5,
        temperature_k: 298.15,
        ionic_strength_m: 0.15,
    };

    let lo = predict_potenci_coil_shifts("AGDHGEGA", &low_ph).expect("low pH shifts");
    let hi = predict_potenci_coil_shifts("AGDHGEGA", &high_ph).expect("high pH shifts");

    // Asp (index 2): deprotonating pH 4.0 -> 8.5 shifts CA, CB, C' downfield; H^N, HA upfield.
    assert!(hi[2].ca.unwrap() > lo[2].ca.unwrap() + 0.4);
    assert!(hi[2].cb.unwrap() > lo[2].cb.unwrap() + 1.0);
    assert!(hi[2].c_prime.unwrap() > lo[2].c_prime.unwrap() + 0.3);
    assert!(hi[2].hn.unwrap() < lo[2].hn.unwrap() - 0.04);
    assert!(hi[2].ha.unwrap() < lo[2].ha.unwrap() - 0.04);

    // His (index 3): deprotonating pH 4.0 -> 8.5 shifts CA, CB, C' downfield; N, H^N, HA upfield.
    assert!(hi[3].ca.unwrap() > lo[3].ca.unwrap() + 1.0);
    assert!(hi[3].cb.unwrap() > lo[3].cb.unwrap() + 0.7);
    assert!(hi[3].c_prime.unwrap() > lo[3].c_prime.unwrap() + 0.6);
    assert!(hi[3].n15.unwrap() < lo[3].n15.unwrap() - 0.7);
    assert!(hi[3].hn.unwrap() < lo[3].hn.unwrap() - 0.15);
    assert!(hi[3].ha.unwrap() < lo[3].ha.unwrap() - 0.08);

    // Glu (index 5): deprotonating pH 4.0 -> 8.5 shifts CA, CB, C' downfield; H^N, HA upfield.
    assert!(hi[5].ca.unwrap() > lo[5].ca.unwrap() + 0.7);
    assert!(hi[5].cb.unwrap() > lo[5].cb.unwrap() + 0.9);
    assert!(hi[5].c_prime.unwrap() > lo[5].c_prime.unwrap() + 0.4);
    assert!(hi[5].hn.unwrap() < lo[5].hn.unwrap() - 0.05);
    assert!(hi[5].ha.unwrap() < lo[5].ha.unwrap() - 0.04);

    // Ionic-strength screening lowers Asp pKa (more deprotonated at pH 4.0 -> higher CB)
    // and raises His pKa (more protonated at pH 6.4 -> lower CA).
    let d_lo_i = predict_potenci_coil_shifts(
        "AGDGA",
        &PotenciConditions {
            ph: 4.0,
            temperature_k: 298.15,
            ionic_strength_m: 0.01,
        },
    )
    .unwrap();
    let d_hi_i = predict_potenci_coil_shifts(
        "AGDGA",
        &PotenciConditions {
            ph: 4.0,
            temperature_k: 298.15,
            ionic_strength_m: 1.00,
        },
    )
    .unwrap();
    assert!(d_hi_i[2].cb.unwrap() > d_lo_i[2].cb.unwrap());

    let h_lo_i = predict_potenci_coil_shifts(
        "AGHGA",
        &PotenciConditions {
            ph: 6.4,
            temperature_k: 298.15,
            ionic_strength_m: 0.01,
        },
    )
    .unwrap();
    let h_hi_i = predict_potenci_coil_shifts(
        "AGHGA",
        &PotenciConditions {
            ph: 6.4,
            temperature_k: 298.15,
            ionic_strength_m: 1.00,
        },
    )
    .unwrap();
    assert!(h_hi_i[2].ca.unwrap() < h_lo_i[2].ca.unwrap());
}

#[test]
fn potenci_temperature_coefficients_and_special_residues() {
    let seq = "ACDEFGHIKLMNPQRSTVWY";
    let cold = predict_potenci_coil_shifts(
        seq,
        &PotenciConditions {
            ph: 6.5,
            temperature_k: 280.0,
            ionic_strength_m: 0.15,
        },
    )
    .expect("280 K shifts");
    let warm = predict_potenci_coil_shifts(
        seq,
        &PotenciConditions {
            ph: 6.5,
            temperature_k: 310.0,
            ionic_strength_m: 0.15,
        },
    )
    .expect("310 K shifts");

    assert_eq!(cold.len(), 20);
    for (c, w) in cold.iter().zip(warm.iter()) {
        assert_eq!(c.aa, w.aa);
        if c.res_index == 0 {
            // N-terminal free α-amine is unobservable in 15N-HSQC.
            assert_eq!(c.hn, None);
            assert_eq!(w.hn, None);
            assert_eq!(c.n15, None);
            assert_eq!(w.n15, None);
        } else {
            if c.aa == 'P' {
                assert_eq!(c.hn, None);
                assert_eq!(w.hn, None);
            } else {
                let slope = (w.hn.unwrap() - c.hn.unwrap()) / 30.0;
                assert!(
                    (-0.009..=-0.006).contains(&slope),
                    "unexpected dδ(H^N)/dT = {slope:.5} ppm/K for {}",
                    c.aa
                );
            }
            assert!(c.n15.unwrap().is_finite() && w.n15.unwrap().is_finite());
        }
        if c.aa == 'G' {
            assert_eq!(c.cb, None);
            assert_eq!(w.cb, None);
        } else {
            assert!(c.cb.unwrap().is_finite() && w.cb.unwrap().is_finite());
        }
        assert!(c.ca.unwrap().is_finite() && w.ca.unwrap().is_finite());
        assert!(c.c_prime.unwrap().is_finite() && w.c_prime.unwrap().is_finite());
        assert!(c.ha.unwrap().is_finite() && w.ha.unwrap().is_finite());
    }
}

#[test]
fn potenci_neighbor_corrections_including_pre_proline_and_i_pm_2() {
    let cond = PotenciConditions::default();
    let ctrl = predict_potenci_coil_shifts("AAAAA", &cond).unwrap();
    let pre_pro = predict_potenci_coil_shifts("AAAPA", &cond).unwrap();
    let post_pro = predict_potenci_coil_shifts("APAAA", &cond).unwrap();
    let prev2_pro = predict_potenci_coil_shifts("PAAAA", &cond).unwrap();
    let next2_pro = predict_potenci_coil_shifts("AAAAP", &cond).unwrap();

    // Index 2 in "AAAPA" is directly before Proline (i + 1 == 'P').
    let d_ca = pre_pro[2].ca.unwrap() - ctrl[2].ca.unwrap();
    let d_c = pre_pro[2].c_prime.unwrap() - ctrl[2].c_prime.unwrap();
    let d_cb = pre_pro[2].cb.unwrap() - ctrl[2].cb.unwrap();
    let d_n = pre_pro[2].n15.unwrap() - ctrl[2].n15.unwrap();
    assert!((d_ca + 1.95).abs() < 0.05, "pre-Pro dCA = {d_ca}");
    assert!((d_c + 1.95).abs() < 0.05, "pre-Pro dC' = {d_c}");
    assert!(d_cb > 0.15, "pre-Pro dCB = {d_cb}");
    assert!(d_n > 0.80, "pre-Pro dN = {d_n}");

    // Verify i - 1, i - 2, and i + 2 neighbor effects are active on residue index 2.
    assert!((post_pro[2].n15.unwrap() - ctrl[2].n15.unwrap()).abs() > 0.5);
    assert!((prev2_pro[2].n15.unwrap() - ctrl[2].n15.unwrap()).abs() > 0.1);
    assert!((next2_pro[2].ca.unwrap() - ctrl[2].ca.unwrap()).abs() > 0.1);
}

#[test]
fn potenci_rejects_invalid_and_adversarial_inputs() {
    let ok = PotenciConditions::default();
    assert!(predict_potenci_coil_shifts("", &ok).is_err());
    assert!(predict_potenci_coil_shifts("   \n\t ", &ok).is_err());
    assert!(predict_potenci_coil_shifts("ACXDE", &ok).is_err());
    assert!(predict_potenci_coil_shifts("AC1DE", &ok).is_err());

    for bad_ph in [-0.01, 14.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cond = PotenciConditions { ph: bad_ph, ..ok };
        assert!(predict_potenci_coil_shifts("ACDE", &cond).is_err());
    }
    for bad_t in [0.0, -298.15, f64::NAN, f64::INFINITY] {
        let cond = PotenciConditions {
            temperature_k: bad_t,
            ..ok
        };
        assert!(predict_potenci_coil_shifts("ACDE", &cond).is_err());
    }
    for bad_i in [-0.001, f64::NAN, f64::INFINITY] {
        let cond = PotenciConditions {
            ionic_strength_m: bad_i,
            ..ok
        };
        assert!(predict_potenci_coil_shifts("ACDE", &cond).is_err());
    }
}

#[test]
fn smoothstep_plddt_blending_is_monotonic_and_exact_at_endpoints() {
    assert_eq!(smoothstep_plddt_weight(0.0), 0.0);
    assert_eq!(smoothstep_plddt_weight(50.0), 0.0);
    assert!((smoothstep_plddt_weight(70.0) - 0.5).abs() < 1e-12);
    assert_eq!(smoothstep_plddt_weight(90.0), 1.0);
    assert_eq!(smoothstep_plddt_weight(100.0), 1.0);
    assert_eq!(smoothstep_plddt_weight(f64::NAN), 0.0);

    let mut prev = -1.0;
    for p in 0..=100 {
        let w = smoothstep_plddt_weight(p as f64);
        assert!((0.0..=1.0).contains(&w));
        assert!(w >= prev);
        prev = w;
    }

    assert!((blend_shift_value(52.0, 56.0, 0.0) - 52.0).abs() < 1e-12);
    assert!((blend_shift_value(52.0, 56.0, 70.0) - 54.0).abs() < 1e-12);
    assert!((blend_shift_value(52.0, 56.0, 100.0) - 56.0).abs() < 1e-12);

    let seq = [
        "ALA", "GLU", "ALA", "ALA", "LYS", "GLU", "ALA", "ALA", "LYS", "GLU", "ALA", "ALA",
    ];
    let seq1 = "AEAAKEAAKEAA";
    let cond = PotenciConditions::default();
    let coil = predict_potenci_coil_shifts(seq1, &cond).unwrap();

    let cfg = StructShiftConfig::default();
    let rep_0 =
        predict_structure_shifts(&build_alpha_helical_model(&seq, Some(0.0)), &cfg).unwrap();
    let rep_70 =
        predict_structure_shifts(&build_alpha_helical_model(&seq, Some(70.0)), &cfg).unwrap();
    let rep_100 =
        predict_structure_shifts(&build_alpha_helical_model(&seq, Some(100.0)), &cfg).unwrap();

    let h0 = blend_3d_and_potenci_shifts(&rep_0, &cond).unwrap();
    let h70 = blend_3d_and_potenci_shifts(&rep_70, &cond).unwrap();
    let h100 = blend_3d_and_potenci_shifts(&rep_100, &cond).unwrap();

    let mut checked_strict_mid = 0usize;
    for i in 0..seq.len() {
        assert_eq!(h0[i].source, ShiftSourceKind::PotenciCoil);
        assert_eq!(h70[i].source, ShiftSourceKind::HybridPlddt);
        assert_eq!(h100[i].source, ShiftSourceKind::Physics3D);
        assert!((h0[i].ca.unwrap() - coil[i].ca.unwrap()).abs() < 1e-12);
        let s3d = rep_100.residues[i].backbone["CA"].struct_ppm;
        assert!((h100[i].ca.unwrap() - s3d).abs() < 1e-12);
        let mid_expected = 0.5 * (coil[i].ca.unwrap() + s3d);
        assert!((h70[i].ca.unwrap() - mid_expected).abs() < 1e-12);
        if (s3d - coil[i].ca.unwrap()).abs() > 0.1 {
            let lo = coil[i].ca.unwrap().min(s3d);
            let hi = coil[i].ca.unwrap().max(s3d);
            assert!(h70[i].ca.unwrap() > lo && h70[i].ca.unwrap() < hi);
            checked_strict_mid += 1;
        }
    }
    assert!(checked_strict_mid >= 5);
}

#[test]
fn homology_transfer_is_strictly_opt_in_and_provenance_tagged() {
    // Verify all 5 ShiftSourceKind variants exist.
    let all_kinds = [
        ShiftSourceKind::Physics3D,
        ShiftSourceKind::PotenciCoil,
        ShiftSourceKind::HybridPlddt,
        ShiftSourceKind::LegolasNeural,
        ShiftSourceKind::HomologyTransferOptIn,
    ];
    assert_eq!(all_kinds.len(), 5);

    let seq = [
        "ALA", "GLU", "ALA", "ALA", "LYS", "GLU", "ALA", "ALA", "LYS", "ALA",
    ];
    let cond = PotenciConditions::default();
    let rep = predict_structure_shifts(
        &build_alpha_helical_model(&seq, Some(80.0)),
        &StructShiftConfig::default(),
    )
    .unwrap();
    let base = blend_3d_and_potenci_shifts(&rep, &cond).unwrap();
    let base_snapshot = base.clone();

    let mut donor_shifts = BTreeMap::new();
    donor_shifts.insert((3, "CA".to_string()), 59.75);
    donor_shifts.insert((3, "CB".to_string()), 16.25);

    // Default config: disabled, donor shifts completely ignored.
    let default_cfg = HomologyTransferConfig::default();
    assert!(!default_cfg.enable_homology_transfer);
    let untouched = apply_opt_in_homology_transfer(&base, &donor_shifts, &default_cfg).unwrap();
    for (u, b) in untouched.iter().zip(base.iter()) {
        assert_eq!(u.source, b.source);
        assert_eq!(u.homology_provenance, None);
        assert!((u.shifts["CA"] - b.ca.unwrap()).abs() < 1e-12);
    }

    // Fail-closed validation when enabled without valid donor metadata.
    assert!(apply_opt_in_homology_transfer(
        &base,
        &donor_shifts,
        &HomologyTransferConfig {
            enable_homology_transfer: true,
            donor: None,
            transfer_weight: 1.0,
        },
    )
    .is_err());

    assert!(apply_opt_in_homology_transfer(
        &base,
        &donor_shifts,
        &HomologyTransferConfig {
            enable_homology_transfer: true,
            donor: Some(HomologyDonorMetadata {
                bmrb_accession: "   ".to_string(),
                sequence_identity: 0.85,
                notes: None,
            }),
            transfer_weight: 1.0,
        },
    )
    .is_err());

    assert!(apply_opt_in_homology_transfer(
        &base,
        &donor_shifts,
        &HomologyTransferConfig {
            enable_homology_transfer: true,
            donor: Some(HomologyDonorMetadata {
                bmrb_accession: "bmr15536".to_string(),
                sequence_identity: 1.2,
                notes: None,
            }),
            transfer_weight: 1.0,
        },
    )
    .is_err());

    // Valid opt-in transfer tags only donor-matched residue and never mutates `base`.
    let opt_in_cfg = HomologyTransferConfig {
        enable_homology_transfer: true,
        donor: Some(HomologyDonorMetadata {
            bmrb_accession: "bmr15536".to_string(),
            sequence_identity: 0.82,
            notes: Some("explicit opt-in test".to_string()),
        }),
        transfer_weight: 0.75,
    };
    let tagged = apply_opt_in_homology_transfer(&base, &donor_shifts, &opt_in_cfg).unwrap();
    assert_eq!(base, base_snapshot);

    for t in &tagged {
        if t.seq_id == 3 {
            assert_eq!(t.source, ShiftSourceKind::HomologyTransferOptIn);
            let prov = t.homology_provenance.as_ref().expect("provenance tag");
            assert_eq!(prov.source, ShiftSourceKind::HomologyTransferOptIn);
            assert_eq!(prov.bmrb_accession, "bmr15536");
            assert!((prov.sequence_identity - 0.82).abs() < 1e-12);
            assert!((prov.transfer_weight - 0.75).abs() < 1e-12);
            let expected_ca = 0.75 * 59.75 + 0.25 * base[2].ca.unwrap();
            assert!((t.shifts["CA"] - expected_ca).abs() < 1e-12);
        } else {
            assert_eq!(t.source, ShiftSourceKind::HybridPlddt);
            assert_eq!(t.homology_provenance, None);
        }
    }

    // Non-finite donor shift fails closed.
    let mut bad_donor = BTreeMap::new();
    bad_donor.insert((3, "CA".to_string()), f64::NAN);
    assert!(apply_opt_in_homology_transfer(&base, &bad_donor, &opt_in_cfg).is_err());
}

#[test]
fn potenci_terminal_residues_and_cterm_titration() {
    let neutral = PotenciConditions {
        ph: 6.5,
        temperature_k: 298.15,
        ionic_strength_m: 0.15,
    };
    let acid = PotenciConditions {
        ph: 2.0,
        temperature_k: 298.15,
        ionic_strength_m: 0.15,
    };
    let base_ph = PotenciConditions {
        ph: 7.0,
        temperature_k: 298.15,
        ionic_strength_m: 0.15,
    };

    // N-terminus always returns hn = None and n15 = None, including single-residue sequences.
    for seq in ["MGEK", "PAAA", "A"] {
        let preds = predict_potenci_coil_shifts(seq, &neutral).expect("terminal prediction");
        assert_eq!(preds[0].hn, None, "N-term hn must be None for {seq}");
        assert_eq!(preds[0].n15, None, "N-term n15 must be None for {seq}");
        assert!(preds[0].ca.unwrap().is_finite());
        assert!(preds[0].c_prime.unwrap().is_finite());
    }

    // C-terminal carboxylate shifts at pH 6.5 land C' in [178.0, 182.0] and titrate cleanly
    // across pH 2.0 -> 7.0 (pKa0 = 3.55).
    for seq in ["AAAAA", "AAQAA", "AAKAA", "AAVAA"] {
        let internal = predict_potenci_coil_shifts(seq, &neutral).unwrap();
        let cterm_seq = &seq[..3]; // C-terminal residue matches index 2 of `seq`.
        let c_neutral = predict_potenci_coil_shifts(cterm_seq, &neutral).unwrap();
        let c_acid = predict_potenci_coil_shifts(cterm_seq, &acid).unwrap();
        let c_base = predict_potenci_coil_shifts(cterm_seq, &base_ph).unwrap();

        let last = cterm_seq.len() - 1;
        let cp = c_neutral[last].c_prime.unwrap();
        assert!(
            (178.0..=182.0).contains(&cp),
            "C-term C' for {cterm_seq} at pH 6.5 = {cp:.3}, expected [178.0, 182.0]"
        );

        let d_c = c_base[last].c_prime.unwrap() - c_acid[last].c_prime.unwrap();
        let d_n = c_base[last].n15.unwrap() - c_acid[last].n15.unwrap();
        let d_ca = c_base[last].ca.unwrap() - c_acid[last].ca.unwrap();
        let d_ha = c_base[last].ha.unwrap() - c_acid[last].ha.unwrap();
        let d_h = c_base[last].hn.unwrap() - c_acid[last].hn.unwrap();
        assert!(d_c > 3.5, "C-term dC' (pH 2->7) = {d_c:.3}");
        assert!(d_n > 3.9, "C-term dN (pH 2->7) = {d_n:.3}");
        assert!(d_ca > 1.0, "C-term dCA (pH 2->7) = {d_ca:.3}");
        assert!(d_ha < -0.20, "C-term dHA (pH 2->7) = {d_ha:.3}");
        assert!(d_h < -0.20, "C-term dHN (pH 2->7) = {d_h:.3}");

        // Compare C-terminus against same residue placed internally (with same i-1/i-2 context).
        assert!(c_neutral[last].n15.unwrap() > internal[last].n15.unwrap() + 4.0);
        assert!(c_neutral[last].ca.unwrap() > internal[last].ca.unwrap() + 1.0);
        assert!(c_neutral[last].ha.unwrap() < internal[last].ha.unwrap() - 0.15);
    }

    // Ionic strength lowers C-term pKa -> higher deprotonation and higher C' at pH 3.5.
    let lo_i = predict_potenci_coil_shifts(
        "AAA",
        &PotenciConditions {
            ph: 3.5,
            temperature_k: 298.15,
            ionic_strength_m: 0.01,
        },
    )
    .unwrap();
    let hi_i = predict_potenci_coil_shifts(
        "AAA",
        &PotenciConditions {
            ph: 3.5,
            temperature_k: 298.15,
            ionic_strength_m: 1.00,
        },
    )
    .unwrap();
    assert!(hi_i[2].c_prime.unwrap() > lo_i[2].c_prime.unwrap() + 0.3);
}

#[test]
fn potenci_ncidp_15n_reference_consistency() {
    // Wishart et al. (1995) J. Biomol. NMR 5, 67-81 Table 1 GGXGG 15N values (ppm, liquid NH3).
    // In ncIDP convention, GGXGG corresponds to residue X preceded by G (i - 1 = 'G') and followed by G.
    let wishart95_ggxgg_n15: &[(char, f64)] = &[
        ('A', 123.8),
        ('R', 121.2),
        ('N', 119.0),
        ('D', 120.4),
        ('C', 118.6),
        ('Q', 119.8),
        ('E', 120.2),
        ('G', 108.8),
        ('H', 118.2),
        ('I', 119.9),
        ('L', 121.8),
        ('K', 120.9),
        ('M', 119.6),
        ('F', 120.3),
        ('S', 115.7),
        ('T', 113.6),
        ('W', 121.3),
        ('Y', 120.3),
        ('V', 119.2),
    ];
    let cond = PotenciConditions::default();
    let mut sum_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for &(aa, w95) in wishart95_ggxgg_n15 {
        let seq = format!("GGG{aa}GGG");
        let preds = predict_potenci_coil_shifts(&seq, &cond).unwrap();
        let err = preds[3].n15.unwrap() - w95;
        sum_err += err;
        sum_sq += err * err;
    }
    let n = wishart95_ggxgg_n15.len() as f64;
    let mean_err = sum_err / n;
    let rmse = (sum_sq / n).sqrt();
    assert!(
        mean_err.abs() < 0.25,
        "GGXGG 15N mean bias too large: {mean_err:+.3} ppm (expected < 0.25)"
    );
    assert!(
        rmse < 0.55,
        "GGXGG 15N RMSE too large: {rmse:.3} ppm (expected < 0.55)"
    );

    // Verify ncIDP i-1 beta-branched downfield shift (Val/Ile vs Gly) is preserved cleanly.
    let after_g = predict_potenci_coil_shifts("AAGAA", &cond).unwrap();
    let after_v = predict_potenci_coil_shifts("AAVAA", &cond).unwrap();
    let after_i = predict_potenci_coil_shifts("AAIAA", &cond).unwrap();
    assert!(after_v[3].n15.unwrap() - after_g[3].n15.unwrap() > 3.2);
    assert!(after_i[3].n15.unwrap() - after_g[3].n15.unwrap() > 3.5);
}
