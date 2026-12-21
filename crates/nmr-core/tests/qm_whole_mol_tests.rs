//! Integration & Benchmark Suite for `octet_mol::symmetry` and `qm_whole_mol` (`T30.9` / `T30.10`).
//!
//! # Literature & Synthetic Fixtures
//! - Synthetic 1,4-cyclohexadiene `AA'AA''BB'BB''` homoallylic `3J`/`4J`/`5J` ring Hamiltonian
//!   derived from Garbisch & Griffith (*J. Am. Chem. Soc.* **1968**, 90, 3590); synthetic only
//!   (note public BMRB entry `bmse000778` contains gamma-terpinene, not unsubstituted 1,4-cyclohexadiene).
//! - Weisfeiler & Leman (1968); McKay & Piperno (2014) (`nauty`/`Traces` automorphism orbits).
//! - Mislow & Raban (*Top. Stereochem.* **1967**, 1, 1–38) enantiotopic vs diastereotopic topicity.
//! - Pople, Schneider & Bernstein (1959) weak-coupling secular perturbation theory.
//! - Fulmer et al. (*Organometallics* **2010**, 29, 2176) solvent/water/TMS shifts.

use std::time::Instant;

use nmr_core::octet_mol::{
    build_all_atom_symmetry_constraint_map, build_symmetry_constraint_map, parse_smiles, Atom,
    BondKind,
};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, simulate_qm_transitions, QmCoupling, QmFitConfig,
    QmLineshapeConfig, QmSpin, QmSpinSystem, QmTransition, MAX_QM_SPINS,
};
use nmr_core::qm_whole_mol::{
    convolve_spectrum_with_fwhm, detect_nuisance_singlet_masks, fit_qm_continuation,
    fit_whole_molecule_1d, partition_spin_network, simulate_partitioned_spectrum,
    simulate_partitioned_transitions, ContinuationSchedule, NuisanceHandlingMode,
    NuisanceMaskConfig, SymmetryTiedFitConfig, WholeMolFitConfig, WholeMolPartitionConfig,
};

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

fn make_grid(lo_ppm: f64, hi_ppm: f64, n_pts: usize) -> Vec<f64> {
    (0..n_pts)
        .map(|i| lo_ppm + (hi_ppm - lo_ppm) * (i as f64) / ((n_pts - 1) as f64))
        .collect()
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

fn add_lorentzian_singlet(
    ppm_grid: &[f64],
    trace: &mut [f64],
    center_ppm: f64,
    field_mhz: f64,
    fwhm_hz: f64,
    amplitude: f64,
) {
    let gamma = (0.5 * fwhm_hz).max(1e-6);
    let inv_g2 = 1.0 / (gamma * gamma);
    for (y, &ppm) in trace.iter_mut().zip(ppm_grid.iter()) {
        let df = (ppm - center_ppm) * field_mhz;
        *y += amplitude / (1.0 + df * df * inv_g2);
    }
}

fn r_squared(observed: &[f64], predicted: &[f64]) -> f64 {
    let n = observed.len() as f64;
    let mean = observed.iter().sum::<f64>() / n;
    let sst: f64 = observed.iter().map(|&y| (y - mean) * (y - mean)).sum();
    let sse: f64 = observed
        .iter()
        .zip(predicted.iter())
        .map(|(&y, &p)| (p - y) * (p - y))
        .sum();
    if sst > 1e-18 {
        1.0 - sse / sst
    } else {
        1.0
    }
}

// ============================================================================
// Test 1: AA'BB' / AA'XX' Orbit & Coupling-Pair Detection
// ============================================================================

#[test]
fn test_aabb_aaxx_symmetry_orbits_para_benzene_and_14_cyclohexadiene() {
    // 1. para-Bromochlorobenzene (`Brc1ccc(Cl)cc1`): classic AA'BB' / AA'XX' ring.
    // Atom indices in parse_smiles("Brc1ccc(Cl)cc1"):
    // 0:Br, 1:C1, 2:C2, 3:C3, 4:C4, 5:Cl, 6:C5, 7:C6
    let mol_pbc = parse_smiles("Brc1ccc(Cl)cc1").expect("para-bromochlorobenzene");
    let sym_pbc = build_symmetry_constraint_map(&mol_pbc).expect("pbc symmetry");

    // Verify exact heavy-atom chemical-shift equivalence orbits.
    assert_eq!(sym_pbc.shift_peers_for_atom(2), vec![2, 7]); // ortho to Br (A, A')
    assert_eq!(sym_pbc.shift_peers_for_atom(3), vec![3, 6]); // ortho to Cl (B, B')
    assert_eq!(sym_pbc.shift_peers_for_atom(0), vec![0]); // Br
    assert_eq!(sym_pbc.shift_peers_for_atom(5), vec![5]); // Cl
    assert_eq!(sym_pbc.shift_orbits.len(), 6);

    // Verify unordered pair orbits capture AA'BB' ties while preserving J_AB != J_AB'!
    let orb_ortho_ab = sym_pbc.coupling_group_for_pair(2, 3).expect("C2-C3");
    let orb_ortho_ab_prime = sym_pbc.coupling_group_for_pair(7, 6).expect("C6-C5");
    assert_eq!(
        orb_ortho_ab, orb_ortho_ab_prime,
        "ortho J_AB and J_A'B' must share one coupling orbit"
    );

    let orb_para_ab = sym_pbc.coupling_group_for_pair(2, 6).expect("C2-C5");
    let orb_para_ab_prime = sym_pbc.coupling_group_for_pair(7, 3).expect("C6-C3");
    assert_eq!(
        orb_para_ab, orb_para_ab_prime,
        "para J_AB' and J_A'B must share one coupling orbit"
    );
    assert_ne!(
        orb_ortho_ab, orb_para_ab,
        "magnetic non-equivalence requires J_AB != J_AB' (distinct pair orbits!)"
    );
    assert_ne!(
        sym_pbc.coupling_group_for_pair(2, 7).expect("J_AA'"),
        sym_pbc.coupling_group_for_pair(3, 6).expect("J_BB'")
    );

    // 2. 1,4-Cyclohexadiene (`C1=CCC=CC1`): AA'AA''BB'BB'' ring.
    // 0:C1(=C2), 1:C2(-C3), 2:C3(CH2), 3:C4(=C5), 4:C5(-C6), 5:C6(CH2)
    let mol_chd = parse_smiles("C1=CCC=CC1").expect("1,4-cyclohexadiene");
    let sym_chd = build_symmetry_constraint_map(&mol_chd).expect("chd symmetry");

    assert_eq!(
        sym_chd.shift_orbits.len(),
        2,
        "2 heavy-atom shift orbits: vinyl + allylic"
    );
    assert_eq!(sym_chd.shift_peers_for_atom(0), vec![0, 1, 3, 4]); // 4 vinyl CHs
    assert_eq!(sym_chd.shift_peers_for_atom(2), vec![2, 5]); // 2 allylic CH2s

    // Pair orbits distinguish 3J(vinyl=vinyl), 3J(vinyl-allylic), 4J(vinyl..allylic), 5J(allylic..allylic)!
    let g_3j_vv = sym_chd.coupling_group_for_pair(0, 1).expect("C1=C2");
    assert_eq!(
        g_3j_vv,
        sym_chd.coupling_group_for_pair(3, 4).expect("C4=C5")
    );
    let g_3j_va = sym_chd.coupling_group_for_pair(1, 2).expect("C2-C3");
    assert_eq!(sym_chd.coupling_peers_for_pair(1, 2).len(), 4);
    let g_4j_va = sym_chd.coupling_group_for_pair(0, 2).expect("C1..C3");
    assert_eq!(sym_chd.coupling_peers_for_pair(0, 2).len(), 4);
    let g_5j_aa = sym_chd.coupling_group_for_pair(2, 5).expect("C3..C6");
    assert_eq!(sym_chd.coupling_peers_for_pair(2, 5), vec![(2, 5)]);
    assert_ne!(g_3j_vv, g_3j_va);
    assert_ne!(g_3j_va, g_4j_va);
    assert_ne!(g_4j_va, g_5j_aa);

    // 3. Also verify explicit-H all-atom symmetry on 1,4-cyclohexadiene.
    let mut mol_chd_h = mol_chd.clone();
    let mut h_idx = Vec::new();
    for c in 0..6 {
        let nh = mol_chd.total_hydrogens(c);
        for _ in 0..nh {
            let hi = mol_chd_h.add_atom(Atom::new("H"));
            mol_chd_h.add_bond(c, hi, BondKind::Single);
            h_idx.push(hi);
        }
    }
    let sym_chd_all = build_all_atom_symmetry_constraint_map(&mol_chd_h).expect("all-atom chd");
    // 4 vinyl H orbits + 4 allylic H orbits -> two 4-proton shift orbits!
    let vinyl_h_orbit = sym_chd_all.shift_peers_for_atom(h_idx[0]);
    assert_eq!(vinyl_h_orbit.len(), 4);
    let allylic_h_orbit = sym_chd_all.shift_peers_for_atom(h_idx[2]);
    assert_eq!(allylic_h_orbit.len(), 4);
}

// ============================================================================
// Test 2: Broadened-to-Sharp Continuation Rescuing +-0.15 ppm Shift Offset
// ============================================================================

#[test]
fn test_continuation_rescues_large_shift_offset_where_direct_fit_stalls() {
    let field = 400.0;
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.130),
            QmSpin::new("Hb", 4.095),
            QmSpin::new("Hc", 3.920),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -15.40),
            QmCoupling::new(0, 2, 7.10),
            QmCoupling::new(1, 2, 4.30),
        ],
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.1,
        gaussian_fraction: 0.15,
        scale: 2.2,
        baseline_offset: 0.03,
        baseline_slope: -0.01,
    };
    let grid = make_grid(3.65, 4.45, 1601);
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("tr");
    let clean = evaluate_qm_spectrum(&grid, &tr, field, &true_ls);
    let obs = add_snr_noise(&clean, 350.0, 2026);

    // Verify convolution helper preserves DC integral and matches analytical Lorentzian addition.
    let pure_lor_ls = QmLineshapeConfig {
        fwhm_hz: 1.5,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.1,
        baseline_slope: 0.02,
    };
    let s1 = QmSpinSystem {
        spins: vec![QmSpin::new("H", 4.05)],
        couplings: Vec::new(),
        field_mhz: field,
    };
    let t1 = simulate_qm_transitions(&s1, 1e-8).expect("s1");
    let y1 = evaluate_qm_spectrum(&grid, &t1, field, &pure_lor_ls);
    let y1_conv = convolve_spectrum_with_fwhm(&grid, &y1, field, 5.0, 0.0).expect("conv");
    let mut y1_analytic_ls = pure_lor_ls;
    y1_analytic_ls.fwhm_hz = 6.5;
    y1_analytic_ls.scale = 1.5 / 6.5; // unit-peak Lorentzian area ratio
    let y1_analytic = evaluate_qm_spectrum(&grid, &t1, field, &y1_analytic_ls);
    let conv_r2 = r_squared(&y1_analytic, &y1_conv);
    assert!(
        conv_r2 >= 0.999,
        "Lorentzian convolution must match analytical 1.5+5.0=6.5 Hz width: R^2={conv_r2:.6}"
    );

    // Perturb ALL initial shifts by +-0.15 ppm (`60 Hz`, ~55 linewidths off peak!).
    let perturbed_init = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ha", 4.130 + 0.150),
            QmSpin::new("Hb", 4.095 + 0.150),
            QmSpin::new("Hc", 3.920 - 0.150),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -14.0),
            QmCoupling::new(0, 2, 6.0),
            QmCoupling::new(1, 2, 5.0),
        ],
        field_mhz: field,
    };
    let init_ls = QmLineshapeConfig {
        fwhm_hz: 1.4,
        ..QmLineshapeConfig::default()
    };

    // 1. Direct unbroadened fit stalls/fails on flat baseline tails.
    let direct_fit = fit_qm_multiplet(
        &grid,
        &obs,
        &perturbed_init,
        &init_ls,
        &QmFitConfig {
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
    )
    .expect("direct fit");
    let direct_max_shift_err = direct_fit
        .fitted_system
        .spins
        .iter()
        .zip(true_sys.spins.iter())
        .map(|(a, b)| (a.shift_ppm - b.shift_ppm).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        direct_fit.r_squared < 0.90 || direct_max_shift_err > 0.05,
        "direct unbroadened fit was expected to stall from +-0.15 ppm offset, got R^2={:.4}, err={:.4}",
        direct_fit.r_squared,
        direct_max_shift_err
    );

    // 2. Broadened-to-sharp continuation rescues +-0.15 ppm smoothly.
    let cont_cfg = SymmetryTiedFitConfig {
        fit: QmFitConfig {
            fit_gaussian_fraction: true,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
        continuation: ContinuationSchedule::default(),
        apply_nuisance_mask: false,
        ..SymmetryTiedFitConfig::default()
    };
    let cont_rep = fit_qm_continuation(
        &grid,
        &obs,
        &perturbed_init,
        &init_ls,
        None,
        None,
        &cont_cfg,
    )
    .expect("continuation fit");
    let fit = &cont_rep.fit_result;
    assert!(
        fit.r_squared >= 0.995,
        "continuation fit R^2={:.6} < 0.995",
        fit.r_squared
    );
    for (sp_fit, sp_true) in fit.fitted_system.spins.iter().zip(true_sys.spins.iter()) {
        let err = (sp_fit.shift_ppm - sp_true.shift_ppm).abs();
        assert!(
            err < 0.001,
            "spin {} shift {:.5} vs {:.5} (err={err:.5})",
            sp_fit.label,
            sp_fit.shift_ppm,
            sp_true.shift_ppm
        );
    }
    for (c_fit, c_true) in fit
        .fitted_system
        .couplings
        .iter()
        .zip(true_sys.couplings.iter())
    {
        let err = (c_fit.j_hz - c_true.j_hz).abs();
        assert!(
            err < 0.05,
            "coupling J={:.3} vs {:.3} (err={err:.4})",
            c_fit.j_hz,
            c_true.j_hz
        );
    }
}

// ============================================================================
// Test 3: Nuisance-Singlet Masking (CDCl3 7.26 + H2O + Impurity Singlet)
// ============================================================================

#[test]
fn test_nuisance_singlet_masking_cdcl3_h2o_and_adjacent_impurity() {
    let field = 400.0;
    // Target AB multiplet near CDCl3 (7.26) and adjacent impurity singlet (7.05), plus H2O (1.56)
    // and TMS (0.00).
    let true_sys = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 7.185), QmSpin::new("Hb", 7.145)],
        couplings: vec![QmCoupling::new(0, 1, 8.40)],
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.15,
        gaussian_fraction: 0.0,
        scale: 1.8,
        baseline_offset: 0.02,
        baseline_slope: 0.0,
    };
    let grid = make_grid(-0.2, 7.6, 5201);
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("tr");
    let clean_target = evaluate_qm_spectrum(&grid, &tr, field, &true_ls);
    // Add noise calibrated to the target multiplet amplitude (SNR ~ 800 relative to target peak)
    // across the 7.8 ppm trace before adding tall solvent/TMS/H2O/impurity spikes.
    let mut spec = add_snr_noise(&clean_target, 800.0, 303);

    // Add large nuisance singlets: TMS (0.00), H2O (1.56), adjacent impurity (7.05), CDCl3 (7.26).
    add_lorentzian_singlet(&grid, &mut spec, 0.00, field, 1.0, 1.6);
    add_lorentzian_singlet(&grid, &mut spec, 1.56, field, 1.8, 1.2);
    add_lorentzian_singlet(&grid, &mut spec, 7.05, field, 1.1, 1.8);
    add_lorentzian_singlet(&grid, &mut spec, 7.26, field, 1.0, 2.2);
    let obs = spec;

    let active_shifts = [7.185, 7.145];
    // Default config disables aggressive unmodeled-singlet masking while retaining known solvents.
    assert!(!NuisanceMaskConfig::default().mask_unmodeled_singlets);
    let default_mask = detect_nuisance_singlet_masks(
        &grid,
        &obs,
        &active_shifts,
        field,
        &NuisanceMaskConfig::default(),
    )
    .expect("default nuisance mask");
    assert!(
        default_mask
            .windows
            .iter()
            .all(|w| (w.center_ppm - 7.05).abs() >= 0.02),
        "default config must NOT mask unmodeled singlet at 7.05: {:?}",
        default_mask.windows
    );

    // Explicit opt-in for sharp unmodeled impurity masking.
    let mask_cfg = NuisanceMaskConfig {
        mask_unmodeled_singlets: true,
        ..NuisanceMaskConfig::default()
    };
    let mask = detect_nuisance_singlet_masks(&grid, &obs, &active_shifts, field, &mask_cfg)
        .expect("nuisance mask");

    assert!(
        mask.windows
            .iter()
            .any(|w| (w.center_ppm - 7.26).abs() < 0.02 && w.is_known_solvent),
        "CDCl3 7.26 must be masked: {:?}",
        mask.windows
    );
    assert!(
        mask.windows
            .iter()
            .any(|w| (w.center_ppm - 1.56).abs() < 0.02 && w.is_known_solvent),
        "H2O 1.56 must be masked: {:?}",
        mask.windows
    );
    assert!(
        mask.windows
            .iter()
            .any(|w| (w.center_ppm - 0.00).abs() < 0.02 && w.is_known_solvent),
        "TMS 0.00 must be masked: {:?}",
        mask.windows
    );
    assert!(
        mask.windows
            .iter()
            .any(|w| (w.center_ppm - 7.05).abs() < 0.02 && !w.is_known_solvent),
        "adjacent sharp impurity singlet at 7.05 must be masked: {:?}",
        mask.windows
    );
    // Target multiplet bins near 7.165 must remain unmasked (weight == 1.0).
    let target_idx = grid
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - 7.165).abs().total_cmp(&(*b - 7.165).abs()))
        .unwrap()
        .0;
    assert_eq!(mask.weights[target_idx], 1.0);

    // Fit with perturbed starting guesses (+-0.02 ppm and J=7.2 Hz) and nuisance masking.
    let init_sys = QmSpinSystem {
        spins: vec![QmSpin::new("Ha", 7.200), QmSpin::new("Hb", 7.130)],
        couplings: vec![QmCoupling::new(0, 1, 7.20)],
        field_mhz: field,
    };
    let cont_cfg = SymmetryTiedFitConfig {
        fit: QmFitConfig {
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
        continuation: ContinuationSchedule {
            extra_fwhm_stages_hz: vec![5.0, 1.5, 0.0],
            ..ContinuationSchedule::default()
        },
        nuisance_mask: mask_cfg,
        apply_nuisance_mask: true,
        ..SymmetryTiedFitConfig::default()
    };
    let rep = fit_qm_continuation(
        &grid,
        &obs,
        &init_sys,
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        None,
        None,
        &cont_cfg,
    )
    .expect("masked continuation fit");

    assert!(
        rep.masked_r_squared >= 0.995,
        "expected masked R^2 >= 0.995, got {:.6}",
        rep.masked_r_squared
    );
    let err_a = (rep.fit_result.fitted_system.spins[0].shift_ppm - 7.185).abs();
    let err_b = (rep.fit_result.fitted_system.spins[1].shift_ppm - 7.145).abs();
    let err_j = (rep.fit_result.fitted_system.couplings[0].j_hz - 8.40).abs();
    assert!(
        err_a < 0.0005 && err_b < 0.0005,
        "expected shift errors < 0.0005 ppm, got ({err_a:.6}, {err_b:.6})"
    );
    assert!(err_j < 0.05, "expected J error < 0.05 Hz, got {err_j:.5}");
}

// ============================================================================
// Test 4: Weak-Coupling Partition Parity Against Full 2^8 Exact QM Spectrum
// ============================================================================

#[test]
fn test_weak_coupling_partition_parity_8_spin_vs_full_qm() {
    // 8-spin weakly-coupled 3-group system at 500 MHz:
    // Group 0: CH3 (3 spins @ 1.15 ppm) <-> Group 1: CH2 (2 strongly coupled spins @ 3.580, 3.545 ppm)
    // <-> Group 2: ABX-like vinyl/methine (3 strongly coupled spins @ 5.78, 5.95, 6.02 ppm)
    let field = 500.0;
    let sys_8 = QmSpinSystem {
        spins: vec![
            QmSpin::new("Me1", 1.150),
            QmSpin::new("Me2", 1.150),
            QmSpin::new("Me3", 1.150),
            QmSpin::new("CH2a", 4.050),
            QmSpin::new("CH2b", 4.015),
            QmSpin::new("CH", 6.180),
            QmSpin::new("V1", 6.360),
            QmSpin::new("V2", 6.410),
        ],
        couplings: vec![
            // CH3 - CH2 (weak inter-cluster)
            QmCoupling::new(0, 3, 7.10),
            QmCoupling::new(0, 4, 7.10),
            QmCoupling::new(1, 3, 7.10),
            QmCoupling::new(1, 4, 7.10),
            QmCoupling::new(2, 3, 7.10),
            QmCoupling::new(2, 4, 7.10),
            // Intra-CH2 (strong)
            QmCoupling::new(3, 4, -12.40),
            // CH2 - CH (weak inter-cluster)
            QmCoupling::new(3, 5, 5.60),
            QmCoupling::new(4, 5, 5.60),
            // Intra-Group 2 (strong/moderate)
            QmCoupling::new(5, 6, 9.80),
            QmCoupling::new(5, 7, 16.50),
            QmCoupling::new(6, 7, -1.80),
        ],
        field_mhz: field,
    };
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.2,
        gaussian_fraction: 0.1,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let grid = make_grid(0.8, 6.8, 6001);

    let exact_tr = simulate_qm_transitions(&sys_8, 1e-6).expect("full 2^8 exact");
    let exact_spec = evaluate_qm_spectrum(&grid, &exact_tr, field, &ls);

    let part_cfg = WholeMolPartitionConfig {
        strong_coupling_threshold: 15.0,
        max_cluster_spins: MAX_QM_SPINS,
        ..WholeMolPartitionConfig::default()
    };
    let part = partition_spin_network(&sys_8, &part_cfg).expect("partition 8-spin");
    assert_eq!(
        part.clusters.len(),
        3,
        "expected 3 weakly-coupled clusters (CH3, CH2, CH=CH2)"
    );
    assert!(part
        .clusters
        .iter()
        .all(|c| c.spin_indices.len() <= MAX_QM_SPINS));

    let part_spec = simulate_partitioned_spectrum(&grid, &part, &ls, &part_cfg).expect("part spec");
    let parity_r2 = r_squared(&exact_spec, &part_spec);
    assert!(
        parity_r2 >= 0.9995,
        "8-spin weak-coupling partition parity R^2={parity_r2:.6} < 0.9995"
    );
}

// ============================================================================
// Test 5: 20-Spin Whole-Molecule End-to-End Fit (4-6 Clusters, +-0.12 ppm, Mask)
// ============================================================================

#[test]
fn test_20_spin_whole_molecule_end_to_end_fit_with_nuisance_mask_and_timing() {
    let field = 400.0;

    // Construct a realistic 20-proton molecule (6 clusters):
    // C0 (4 spins): para-disubstituted benzene AA'BB' @ 7.38, 7.14
    // C1 (4 spins): para-disubstituted benzene AA'BB' @ 6.46, 6.23
    // C2 (3 spins): strongly coupled ABC @ 4.55, 4.35, 4.10
    // C3 (2 spins): O-CH2 @ 3.52 (coupled 7.0 Hz to C4)
    // C4 (3 spins): O-CH2-CH3 @ 1.18 (coupled 7.0 Hz to C3)
    // C5 (4 spins): CH2-CH2 AA'BB' @ 2.46, 2.32
    let true_spins = vec![
        // 0..4: C0 AA'BB'
        QmSpin::new("ArA1", 7.380),
        QmSpin::new("ArA2", 7.380),
        QmSpin::new("ArB1", 7.140),
        QmSpin::new("ArB2", 7.140),
        // 4..8: C1 AA'BB'
        QmSpin::new("HetA1", 6.460),
        QmSpin::new("HetA2", 6.460),
        QmSpin::new("HetB1", 6.230),
        QmSpin::new("HetB2", 6.230),
        // 8..11: C2 ABC
        QmSpin::new("AbcA", 4.550),
        QmSpin::new("AbcB", 4.350),
        QmSpin::new("AbcC", 4.100),
        // 11..13: C3 CH2
        QmSpin::new("OCh2a", 3.520),
        QmSpin::new("OCh2b", 3.520),
        // 13..16: C4 CH3
        QmSpin::new("EtMe1", 1.180),
        QmSpin::new("EtMe2", 1.180),
        QmSpin::new("EtMe3", 1.180),
        // 16..20: C5 CH2-CH2
        QmSpin::new("Ch2A1", 2.460),
        QmSpin::new("Ch2A2", 2.460),
        QmSpin::new("Ch2B1", 2.320),
        QmSpin::new("Ch2B2", 2.320),
    ];

    let true_couplings = vec![
        // C0 AA'BB'
        QmCoupling::new(0, 1, 2.1).with_group(10),
        QmCoupling::new(2, 3, 2.3).with_group(11),
        QmCoupling::new(0, 2, 8.5).with_group(12),
        QmCoupling::new(1, 3, 8.5).with_group(12),
        QmCoupling::new(0, 3, 0.6).with_group(13),
        QmCoupling::new(1, 2, 0.6).with_group(13),
        // C1 AA'BB'
        QmCoupling::new(4, 5, 1.8).with_group(20),
        QmCoupling::new(6, 7, 2.0).with_group(21),
        QmCoupling::new(4, 6, 6.5).with_group(22),
        QmCoupling::new(5, 7, 6.5).with_group(22),
        QmCoupling::new(4, 7, 0.8).with_group(23),
        QmCoupling::new(5, 6, 0.8).with_group(23),
        // C2 ABC
        QmCoupling::new(8, 9, -12.8),
        QmCoupling::new(8, 10, 7.2),
        QmCoupling::new(9, 10, 4.8),
        // C3 <-> C4 (ethyl)
        QmCoupling::new(11, 13, 7.0).with_group(30),
        QmCoupling::new(11, 14, 7.0).with_group(30),
        QmCoupling::new(11, 15, 7.0).with_group(30),
        QmCoupling::new(12, 13, 7.0).with_group(30),
        QmCoupling::new(12, 14, 7.0).with_group(30),
        QmCoupling::new(12, 15, 7.0).with_group(30),
        // W3: Cross-cluster bridge C2 (AbcC=4.100) <-> C3 (OCh2=3.520) right near threshold 30.0:
        // |Δν/J| = (4.100 - 3.520)*400 / 7.50 = 30.93 -> exact 2^8 target vs partitioned fit!
        QmCoupling::new(10, 11, 7.5).with_group(31),
        QmCoupling::new(10, 12, 7.5).with_group(31),
        // C5 CH2-CH2
        QmCoupling::new(16, 17, -14.2).with_group(40),
        QmCoupling::new(18, 19, -13.8).with_group(41),
        QmCoupling::new(16, 18, 7.6).with_group(42),
        QmCoupling::new(17, 19, 7.6).with_group(42),
        QmCoupling::new(16, 19, 5.2).with_group(43),
        QmCoupling::new(17, 18, 5.2).with_group(43),
    ];
    // Build a multi-component `Molecule` + `SymmetryConstraintMap` tying all symmetry-equivalent
    // spins & couplings across the 20-spin network.
    let mut mol_20 = parse_smiles("Brc1ccc(Cl)cc1").expect("pbc"); // C0: 2,7 (A,A'), 3,6 (B,B')
    let c1_off = mol_20.atoms.len();
    let mol_het = parse_smiles("Fc1ccc(I)cc1").expect("c1");
    mol_20.append_molecule(&mol_het);
    let c34_off = mol_20.atoms.len();
    let mol_et = parse_smiles("CCO").expect("et"); // 0:CH3, 1:CH2, 2:O
    mol_20.append_molecule(&mol_et);
    let c5_off = mol_20.atoms.len();
    let mol_ch2ch2 = parse_smiles("ClCCBr").expect("ch2ch2"); // 0:Cl, 1:C1(2.46), 2:C2(2.32), 3:Br
    mol_20.append_molecule(&mol_ch2ch2);
    let c2_off = mol_20.atoms.len();
    let mol_abc = parse_smiles("OCC(C)I").expect("abc");
    mol_20.append_molecule(&mol_abc);

    let sym_20 = build_symmetry_constraint_map(&mol_20).expect("sym 20");
    let spin_to_atom_20 = [
        // C0: pbc atoms 2,7 (A) and 3,6 (B)
        2usize,
        7,
        3,
        6,
        // C1: het atoms c1_off + (2,7) and c1_off + (3,6)
        c1_off + 2,
        c1_off + 7,
        c1_off + 3,
        c1_off + 6,
        // C2: distinct carbons c2_off + 1,2,3
        c2_off + 1,
        c2_off + 2,
        c2_off + 3,
        // C3: Et CH2 (c34_off + 1)
        c34_off + 1,
        c34_off + 1,
        // C4: Et CH3 (c34_off + 0)
        c34_off,
        c34_off,
        c34_off,
        // C5: ClCCBr -> C1 (c5_off + 1), C2 (c5_off + 2)
        c5_off + 1,
        c5_off + 1,
        c5_off + 2,
        c5_off + 2,
    ];

    let true_sys = QmSpinSystem {
        spins: true_spins,
        couplings: true_couplings,
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.2,
        gaussian_fraction: 0.0,
        scale: 1.5,
        baseline_offset: 0.015,
        baseline_slope: -0.002,
    };

    let grid = make_grid(-0.2, 8.0, 4101);
    let true_part_cfg = WholeMolPartitionConfig::default();
    let true_part = partition_spin_network(&true_sys, &true_part_cfg).expect("p");
    assert_eq!(
        true_part.clusters.len(),
        6,
        "expected 6 clusters at default threshold 30.0, got {}",
        true_part.clusters.len()
    );

    // W3: Synthesize ground-truth 20-spin target strictly from exact 2^N diagonalization of
    // each independent connected sub-molecule (`4 + 4 + 8 + 4` spins) via
    // `qm_multiplet::simulate_qm_transitions`. Note `C2-C3-C4` (`8..=15`, 8 coupled spins across
    // the near-threshold |Δν/J|=30.93 bridge `10 <-> 11,12`) is simulated with full exact 2^8
    // Hamiltonian diagonalization while `fit_whole_molecule_1d` partitions it into 3 clusters.
    let sub_components: [&[usize]; 4] = [
        &[0, 1, 2, 3],                   // C0: 4 spins
        &[4, 5, 6, 7],                   // C1: 4 spins
        &[8, 9, 10, 11, 12, 13, 14, 15], // C2+C3+C4: 8 coupled spins exact 2^8 QM!
        &[16, 17, 18, 19],               // C5: 4 spins
    ];
    let mut exact_20_transitions: Vec<QmTransition> = Vec::new();
    for &comp_spins in &sub_components {
        let mut g2l = std::collections::BTreeMap::new();
        let mut sub_s = Vec::with_capacity(comp_spins.len());
        for (li, &gi) in comp_spins.iter().enumerate() {
            g2l.insert(gi, li);
            sub_s.push(true_sys.spins[gi].clone());
        }
        let mut sub_c = Vec::new();
        for c in &true_sys.couplings {
            if let (Some(&la), Some(&lb)) = (g2l.get(&c.spin_i), g2l.get(&c.spin_j)) {
                sub_c.push(QmCoupling::new(la, lb, c.j_hz));
            }
        }
        let sub_sys = QmSpinSystem {
            spins: sub_s,
            couplings: sub_c,
            field_mhz: field,
        };
        exact_20_transitions.extend(simulate_qm_transitions(&sub_sys, 1e-7).expect("exact sub"));
    }
    let clean_target = evaluate_qm_spectrum(&grid, &exact_20_transitions, field, &true_ls);
    let mut spec = add_snr_noise(&clean_target, 450.0, 2020);

    // Inject nuisance singlets: TMS (0.00), H2O (1.56), CH2Cl2 (5.30), CDCl3 (7.26), plus unmodeled impurity @ 3.15.
    add_lorentzian_singlet(&grid, &mut spec, 0.00, field, 1.0, 2.0);
    add_lorentzian_singlet(&grid, &mut spec, 1.56, field, 2.0, 1.5);
    add_lorentzian_singlet(&grid, &mut spec, 3.15, field, 1.1, 1.8);
    add_lorentzian_singlet(&grid, &mut spec, 5.30, field, 1.1, 1.8);
    add_lorentzian_singlet(&grid, &mut spec, 7.26, field, 1.0, 2.8);
    let obs = spec;

    // Perturb ALL 20 initial shifts by +-0.12 ppm and initial J couplings by +-0.8 Hz.
    let mut init_sys = true_sys.clone();
    let deltas = [
        0.12, 0.12, 0.12, 0.12, // C0 (+0.12)
        -0.12, -0.12, -0.12, -0.12, // C1 (-0.12)
        0.12, 0.12, 0.12, // C2 (+0.12)
        -0.12, -0.12, // C3 (-0.12)
        0.12, 0.12, 0.12, // C4 (+0.12)
        -0.12, -0.12, -0.12, -0.12, // C5 (-0.12)
    ];
    for (sp, &d) in init_sys.spins.iter_mut().zip(deltas.iter()) {
        sp.shift_ppm += d;
    }
    for (idx, c) in init_sys.couplings.iter_mut().enumerate() {
        c.j_hz += if idx % 2 == 0 { 0.8 } else { -0.8 };
    }

    let mut whole_cfg = WholeMolFitConfig::default();
    whole_cfg.fit.fit_fwhm = true;
    whole_cfg.nuisance_mask.solvent = Some("CDCl3".to_string());
    whole_cfg.nuisance_mask.mask_unmodeled_singlets = true;

    let t0 = Instant::now();
    let report = fit_whole_molecule_1d(
        &grid,
        &obs,
        &init_sys,
        &QmLineshapeConfig {
            fwhm_hz: 1.4,
            ..QmLineshapeConfig::default()
        },
        Some(&sym_20),
        Some(&spin_to_atom_20),
        &whole_cfg,
    )
    .expect("20-spin whole mol fit");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let max_shift_err = report
        .fitted_system
        .spins
        .iter()
        .zip(true_sys.spins.iter())
        .map(|(f, t)| (f.shift_ppm - t.shift_ppm).abs())
        .fold(0.0_f64, f64::max);
    // Check all observable couplings (< 0.1 Hz), AA'BB' K=J_AA'+J_BB' and |M|=|J_AA'-J_BB'|
    // invariants (< 0.1 Hz; note symmetric AA'BB' is invariant to swapping J_AA' <-> J_BB'), while
    // excluding degenerate weakly observable magnetic self/geminal couplings inside symmetric
    // AA'BB' / CH2-CH2 pairs (indices 0, 1, 6, 7, 23, 24).
    let mut max_obs_j_err = 0.0_f64;
    for (ci, (f, t)) in report
        .fitted_system
        .couplings
        .iter()
        .zip(true_sys.couplings.iter())
        .enumerate()
    {
        if matches!(ci, 0 | 1 | 6 | 7 | 23 | 24) {
            // AA'BB' magnetic self-couplings (0,1,6,7) tested via K and |M| below;
            // symmetric CH2-CH2 geminal J_AA/J_BB modes (23, 24) are O((L/K)^2)-degenerate.
            continue;
        }
        max_obs_j_err = max_obs_j_err.max((f.j_hz - t.j_hz).abs());
    }
    let fitted_c = &report.fitted_system.couplings;
    let true_c = &true_sys.couplings;
    for &(ia, ib) in &[(0usize, 1usize), (6usize, 7usize)] {
        let k_fit = fitted_c[ia].j_hz + fitted_c[ib].j_hz;
        let k_true = true_c[ia].j_hz + true_c[ib].j_hz;
        let m_fit = (fitted_c[ia].j_hz - fitted_c[ib].j_hz).abs();
        let m_true = (true_c[ia].j_hz - true_c[ib].j_hz).abs();
        max_obs_j_err = max_obs_j_err
            .max((k_fit - k_true).abs())
            .max((m_fit - m_true).abs());
    }

    println!(
        "[bench] 20-spin whole-molecule fit ({} clusters): masked R^2={:.6}, max_d_err={:.6} ppm, max_obs_j_err={:.4} Hz, min_|Δν/J|={:.2}, bound_pos_err={:.4} Hz, runtime={:.2} ms",
        report.partition.clusters.len(),
        report.global_masked_r_squared,
        max_shift_err,
        max_obs_j_err,
        report.partition_error_bound.min_delta_nu_over_j,
        report.partition_error_bound.max_position_error_hz,
        elapsed_ms
    );

    assert!(
        report.partition_error_bound.num_inter_cluster_edges >= 8,
        "expected both C3-C4 (6) and C2-C3 bridge (2) edges cut: {:?}",
        report.partition_error_bound
    );
    assert!(
        report.partition_error_bound.within_precision_target
            && report.partition_error_bound.max_position_error_hz <= 0.10
            && report.partition_error_bound.max_spin_position_error_hz
                >= report.partition_error_bound.max_position_error_hz
            && report.partition_error_bound.max_spin_position_error_hz <= 0.15,
        "partition error bound must satisfy per-edge <= 0.10 Hz and per-spin sum <= 0.15 Hz: {:?}",
        report.partition_error_bound
    );

    assert!(
        (4..=6).contains(&report.partition.clusters.len()),
        "expected 4..=6 clusters, got {}",
        report.partition.clusters.len()
    );
    assert!(
        report.global_masked_r_squared >= 0.995,
        "20-spin masked R^2={:.6} < 0.995 (stages={:?})",
        report.global_masked_r_squared,
        report.stage_masked_r_squared
    );
    assert!(
        max_shift_err < 0.002,
        "20-spin max shift err={max_shift_err:.6} ppm >= 0.002"
    );
    assert!(
        max_obs_j_err < 0.1,
        "20-spin max observable J / AA'BB' invariant err={max_obs_j_err:.4} Hz >= 0.1"
    );
    assert!(
        report.applied_masks.len() >= 5,
        "expected >= 5 applied nuisance masks recorded in WholeMolFitReport, got {:?}",
        report.applied_masks
    );
    for (idx, cr) in report.cluster_reports.iter().enumerate() {
        assert!(
            cr.local_masked_r_squared >= 0.985,
            "cluster {idx} ({:?}) local masked R^2={:.5}",
            cr.spin_labels,
            cr.local_masked_r_squared
        );
    }
}

// ============================================================================
// Test 6: Synthetic 1,4-Cyclohexadiene AA'AA''BB'BB'' 3J/4J/5J Ring Fit
// ============================================================================

#[test]
fn test_synthetic_14_cyclohexadiene_homoallylic_5j_fit() {
    // Synthetic 1,4-cyclohexadiene benchmark (Garbisch & Griffith 1968 parameters; zero BMRB
    // claim — note BMRB entry `bmse000778` contains gamma-terpinene, not 1,4-cyclohexadiene).
    // 8-spin AA'AA''BB'BB'' ring:
    // Vinyl CH: H1(0), H2(1), H4(2), H5(3) @ 5.710 ppm
    // Allylic CH2: H3a(4), H3b(5) on C3 and H6a(6), H6b(7) on C6 @ 2.680 ppm
    let mol_chd = parse_smiles("C1=CCC=CC1").expect("1,4-cyclohexadiene");
    let sym_chd = build_symmetry_constraint_map(&mol_chd).expect("chd sym map");

    // Map each of the 8 protons to its carbon atom in `mol_chd` (`0..6`).
    // C0=C1-C2-C3=C4-C5: vinyl carbons = [0, 1, 3, 4], allylic carbons = [2, 5].
    let spin_to_atom = [0usize, 1, 3, 4, 2, 2, 5, 5];

    let field = 500.0;
    let delta_vinyl = 5.710;
    let delta_allyl = 2.680;
    let j3_vv = 10.30; // ^3J(H1, H2) = ^3J(H4, H5)
    let j3_va = 3.30; // ^3J(H2, H3) = ^3J(H4, H3) = ^3J(H1, H6) = ^3J(H5, H6)
    let j4_va = -1.80; // ^4J(H1, H3) = ^4J(H5, H3) = ^4J(H2, H6) = ^4J(H4, H6)
    let j5_aa = 8.05; // ^5J(H3a/b, H6a/b) homoallylic across 1,4-cyclohexadiene ring!

    let build_chd_couplings = |j3vv: f64, j3va: f64, j4va: f64, j5aa: f64| -> Vec<QmCoupling> {
        let mut cs = Vec::new();
        // Vinyl-vinyl 3J: (0,1), (2,3)
        cs.push(QmCoupling::new(0, 1, j3vv));
        cs.push(QmCoupling::new(2, 3, j3vv));
        // Vinyl-allylic 3J: H2(1)-C3(4,5), H4(2)-C3(4,5), H1(0)-C6(6,7), H5(3)-C6(6,7)
        for &a in &[4, 5] {
            cs.push(QmCoupling::new(1, a, j3va));
            cs.push(QmCoupling::new(2, a, j3va));
        }
        for &a in &[6, 7] {
            cs.push(QmCoupling::new(0, a, j3va));
            cs.push(QmCoupling::new(3, a, j3va));
        }
        // Vinyl-allylic 4J: H1(0)-C3(4,5), H5(3)-C3(4,5), H2(1)-C6(6,7), H4(2)-C6(6,7)
        for &a in &[4, 5] {
            cs.push(QmCoupling::new(0, a, j4va));
            cs.push(QmCoupling::new(3, a, j4va));
        }
        for &a in &[6, 7] {
            cs.push(QmCoupling::new(1, a, j4va));
            cs.push(QmCoupling::new(2, a, j4va));
        }
        // Allylic-allylic homoallylic 5J: (4,6), (4,7), (5,6), (5,7)
        for &a in &[4, 5] {
            for &b in &[6, 7] {
                cs.push(QmCoupling::new(a, b, j5aa));
            }
        }
        cs
    };

    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H1", delta_vinyl),
            QmSpin::new("H2", delta_vinyl),
            QmSpin::new("H4", delta_vinyl),
            QmSpin::new("H5", delta_vinyl),
            QmSpin::new("H3a", delta_allyl),
            QmSpin::new("H3b", delta_allyl),
            QmSpin::new("H6a", delta_allyl),
            QmSpin::new("H6b", delta_allyl),
        ],
        couplings: build_chd_couplings(j3_vv, j3_va, j4_va, j5_aa),
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 0.90,
        gaussian_fraction: 0.0,
        scale: 1.6,
        baseline_offset: 0.01,
        baseline_slope: 0.0,
    };

    // Full 2^8 exact spectrum over both vinyl (~5.71) and allylic (~2.68) regions.
    let grid = make_grid(2.55, 5.85, 3301);
    let exact_tr = simulate_qm_transitions(&true_sys, 1e-7).expect("1,4-chd 2^8");
    let clean = evaluate_qm_spectrum(&grid, &exact_tr, field, &true_ls);
    let obs = add_snr_noise(&clean, 450.0, 778);

    // Perturb shifts and couplings (including 5J off by ~1.3 Hz and 3J/4J off by ~1 Hz).
    let init_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H1", delta_vinyl + 0.06),
            QmSpin::new("H2", delta_vinyl + 0.06),
            QmSpin::new("H4", delta_vinyl + 0.06),
            QmSpin::new("H5", delta_vinyl + 0.06),
            QmSpin::new("H3a", delta_allyl - 0.06),
            QmSpin::new("H3b", delta_allyl - 0.06),
            QmSpin::new("H6a", delta_allyl - 0.06),
            QmSpin::new("H6b", delta_allyl - 0.06),
        ],
        couplings: build_chd_couplings(9.2, 4.1, -1.1, 6.7),
        field_mhz: field,
    };

    // Fit full symmetry-tied 8-spin ring Hamiltonian with continuation (`fit_qm_continuation`).
    let cfg = SymmetryTiedFitConfig {
        fit: QmFitConfig {
            fit_fwhm: true,
            max_iters: 50,
            try_sign_flips: true,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
        continuation: ContinuationSchedule {
            extra_fwhm_stages_hz: vec![15.0, 5.0, 1.5, 0.0],
            ..ContinuationSchedule::default()
        },
        apply_nuisance_mask: false,
        ..SymmetryTiedFitConfig::default()
    };

    let rep = fit_qm_continuation(
        &grid,
        &obs,
        &init_sys,
        &QmLineshapeConfig {
            fwhm_hz: 1.2,
            ..QmLineshapeConfig::default()
        },
        Some(&sym_chd),
        Some(&spin_to_atom),
        &cfg,
    )
    .expect("synthetic 1,4-chd fit");

    assert!(
        rep.masked_r_squared >= 0.995,
        "synthetic 1,4-chd R^2={:.6} < 0.995 (stages={:?})",
        rep.masked_r_squared,
        rep.stage_masked_r_squared
    );
    // Verify symmetry tying kept all 4 vinyls identical and all 4 allylics identical, and
    // verify recovered chemical shifts + ALL 3J/4J/5J couplings against ground truth.
    let fit_sys = &rep.fit_result.fitted_system;
    let v0 = fit_sys.spins[0].shift_ppm;
    for si in 1..4 {
        assert!((fit_sys.spins[si].shift_ppm - v0).abs() < 1e-12);
    }
    let a0 = fit_sys.spins[4].shift_ppm;
    for si in 5..8 {
        assert!((fit_sys.spins[si].shift_ppm - a0).abs() < 1e-12);
    }
    assert!(
        (v0 - delta_vinyl).abs() < 0.001,
        "vinyl shift {v0:.5} vs {delta_vinyl:.5}"
    );
    assert!(
        (a0 - delta_allyl).abs() < 0.001,
        "allyl shift {a0:.5} vs {delta_allyl:.5}"
    );

    let find_j = |a: usize, b: usize| {
        fit_sys
            .couplings
            .iter()
            .find(|c| (c.spin_i == a && c.spin_j == b) || (c.spin_i == b && c.spin_j == a))
            .expect("coupling")
            .j_hz
    };
    let fitted_3jvv = find_j(0, 1);
    let fitted_3jva = find_j(1, 4);
    let fitted_4jva = find_j(0, 4);
    let fitted_5jaa = find_j(4, 6);
    // Allow 0.10 Hz (<1%) on weakly second-order AA' vinyl-vinyl 3Jvv to absorb minor
    // cross-platform libm/FMA rounding differences between x86_64 glibc and arm64 at SNR 450.
    assert!(
        (fitted_3jvv - j3_vv).abs() < 0.10,
        "3Jvv={fitted_3jvv:.4} vs {j3_vv:.4}"
    );
    assert!(
        (fitted_3jva - j3_va).abs() < 0.05,
        "3Jva={fitted_3jva:.4} vs {j3_va:.4}"
    );
    assert!(
        (fitted_4jva - j4_va).abs() < 0.05,
        "4Jva={fitted_4jva:.4} vs {j4_va:.4}"
    );
    let err_5j = (fitted_5jaa - j5_aa).abs();
    assert!(
        err_5j < 0.05,
        "synthetic 1,4-chd 5J={fitted_5jaa:.4} Hz vs {j5_aa:.4} Hz (err={err_5j:.4} >= 0.05 Hz)"
    );
}

// ============================================================================
// Test 7: Fallback Weak-Link Splitting for >10-Spin Coupled Chains
// ============================================================================

#[test]
fn test_partition_fallback_splitting_enforces_max_qm_spins_cap() {
    // Construct a 15-spin tightly coupled ladder/chain where |Δν / J| <= threshold everywhere,
    // forcing fallback weak-link splitting so every cluster strictly obeys active_spins <= 10.
    let field = 400.0;
    let mut spins = Vec::new();
    for i in 0..15 {
        spins.push(QmSpin::new(format!("H{i}"), 3.00 + 0.015 * (i as f64)));
    }
    let mut couplings = Vec::new();
    for i in 0..14 {
        // Make link (6, 7) slightly weaker (larger Δν / smaller J) so fallback prefers cutting there.
        let j = if i == 6 { 2.0 } else { 8.5 };
        couplings.push(QmCoupling::new(i, i + 1, j));
    }
    let sys = QmSpinSystem {
        spins,
        couplings,
        field_mhz: field,
    };
    let cfg = WholeMolPartitionConfig {
        strong_coupling_threshold: 25.0,
        max_cluster_spins: MAX_QM_SPINS,
        ..WholeMolPartitionConfig::default()
    };
    let part = partition_spin_network(&sys, &cfg).expect("fallback partition");
    assert!(part.clusters.len() >= 2, "must split 15-spin chain");
    for c in &part.clusters {
        assert!(
            !c.spin_indices.is_empty() && c.spin_indices.len() <= MAX_QM_SPINS,
            "cluster {} violated MAX_QM_SPINS: {}",
            c.cluster_id,
            c.spin_indices.len()
        );
    }
    // Weakest link (6, 7) should become an inter-cluster coupling.
    assert!(
        part.inter_cluster_couplings
            .iter()
            .any(|ic| ic.global_spin_a == 6 && ic.global_spin_b == 7),
        "expected weakest link (6, 7) to be cut"
    );
}

// ============================================================================
// Test 8: Canonical 8-Solvent Singlet Detection Coverage
// ============================================================================

#[test]
fn test_detect_nuisance_singlet_masks_covers_all_canonical_solvents() {
    let field = 400.0;
    let grid = make_grid(-0.3, 7.6, 3951);
    let mut spec = vec![0.0_f64; grid.len()];
    let canonical = [
        (0.00, 1.0, 1.5, "TMS"),
        (1.56, 2.5, 1.2, "H2O"),
        (2.05, 1.2, 1.1, "Acetone"),
        (2.50, 1.5, 1.3, "DMSO"),
        (3.31, 1.2, 1.1, "MeOD"),
        (4.79, 2.8, 1.4, "H2O/D2O"),
        (5.30, 1.0, 1.3, "CH2Cl2"),
        (7.26, 1.0, 2.0, "CDCl3"),
    ];
    for &(ppm, fwhm, amp, _) in &canonical {
        add_lorentzian_singlet(&grid, &mut spec, ppm, field, fwhm, amp);
    }
    let res = detect_nuisance_singlet_masks(
        &grid,
        &spec,
        &[6.50], // active target spin away from solvents
        field,
        &NuisanceMaskConfig::default(),
    )
    .expect("all 8 solvents");
    assert_eq!(res.windows.len(), 8, "windows: {:?}", res.windows);
    for &(ppm, _, _, name) in &canonical {
        assert!(
            res.windows
                .iter()
                .any(|w| (w.center_ppm - ppm).abs() < 0.015 && w.is_known_solvent),
            "missing canonical solvent {name} at {ppm} ppm"
        );
    }
}

// ============================================================================
// Test 9 (W1): Diastereotopic CH2 Topicity & Chiral ABX Parameter Recovery
// ============================================================================

fn expand_mol_explicit_hs(mol: &nmr_core::octet_mol::Molecule) -> nmr_core::octet_mol::Molecule {
    let mut out = mol.clone();
    for c in 0..mol.atoms.len() {
        let nh = mol.implicit_hydrogens(c);
        for _ in 0..nh {
            let mut h = Atom::new("H");
            h.explicit_hydrogens = Some(0);
            let hi = out.add_atom(h);
            out.add_bond(c, hi, BondKind::Single);
        }
        if out.atoms[c].explicit_hydrogens.is_some() {
            out.atoms[c].explicit_hydrogens = Some(0);
        }
    }
    out
}

#[test]
fn test_diastereotopic_ch2_orbit_splitting_and_abx_fit() {
    // 1. (S)-2-butanol (`CC[C@H](O)C`): C1(atom 1) is diastereotopic CH2.
    let butanol = parse_smiles("CC[C@H](O)C").expect("2-butanol");
    let but_all = expand_mol_explicit_hs(&butanol);
    let sym_but_all = build_all_atom_symmetry_constraint_map(&but_all).expect("all-atom 2-butanol");
    let but_ch2_hs: Vec<usize> = but_all
        .covalent_neighbors(1)
        .into_iter()
        .filter_map(|(nb, _)| (but_all.atoms[nb].z == 1).then_some(nb))
        .collect();
    let but_c2_h = but_all
        .covalent_neighbors(2)
        .into_iter()
        .find_map(|(nb, _)| (but_all.atoms[nb].z == 1).then_some(nb))
        .expect("methine H");
    assert_eq!(but_ch2_hs.len(), 2);
    assert_ne!(
        sym_but_all.shift_group_for_atom(but_ch2_hs[0]),
        sym_but_all.shift_group_for_atom(but_ch2_hs[1]),
        "(S)-2-butanol CH2 protons must be in distinct shift orbits"
    );
    assert_ne!(
        sym_but_all.coupling_group_for_pair(but_ch2_hs[0], but_c2_h),
        sym_but_all.coupling_group_for_pair(but_ch2_hs[1], but_c2_h),
        "(S)-2-butanol CH2-CH couplings must be in distinct pair orbits"
    );

    // 2. (L)-Phenylalanine (`N[C@@H](Cc1ccccc1)C(=O)O`): atom 2 is beta-CH2, atom 1 is alpha-CH.
    let l_phe = parse_smiles("N[C@@H](Cc1ccccc1)C(=O)O").expect("L-Phe");
    let sym_phe_heavy = build_symmetry_constraint_map(&l_phe).expect("heavy L-Phe");
    assert!(
        !sym_phe_heavy.has_equivalent_geminal_protons(2),
        "(L)-Phe beta-CH2 must be flagged diastereotopic in heavy-atom map"
    );
    let phe_all = expand_mol_explicit_hs(&l_phe);
    let sym_phe_all = build_all_atom_symmetry_constraint_map(&phe_all).expect("all-atom L-Phe");
    let phe_ch2_hs: Vec<usize> = phe_all
        .covalent_neighbors(2)
        .into_iter()
        .filter_map(|(nb, _)| (phe_all.atoms[nb].z == 1).then_some(nb))
        .collect();
    let phe_alpha_h = phe_all
        .covalent_neighbors(1)
        .into_iter()
        .find_map(|(nb, _)| (phe_all.atoms[nb].z == 1).then_some(nb))
        .expect("alpha H");
    assert_ne!(
        sym_phe_all.shift_group_for_atom(phe_ch2_hs[0]),
        sym_phe_all.shift_group_for_atom(phe_ch2_hs[1])
    );
    assert_ne!(
        sym_phe_all.coupling_group_for_pair(phe_ch2_hs[0], phe_alpha_h),
        sym_phe_all.coupling_group_for_pair(phe_ch2_hs[1], phe_alpha_h)
    );

    // 3. Verify all W1r verdict molecules: achiral ethanol, diethyl ether, isopentane, propane,
    //    plus (R,R)-2,4-pentanediol keep CH2 tied, whereas glycerol, methylcyclopropane,
    //    methylcyclohexane ring CH2s, citric acid, 1,3-dioxolane-4-methanol, 2-butanol, Phe, and
    //    meso-2,4-pentanediol put geminal CH2 protons into distinct shift & pair orbits.
    for &(smiles, ch2_c, adj_c) in &[("CCO", 1usize, 0usize), ("CCC", 1usize, 0usize)] {
        let m = parse_smiles(smiles).expect("smiles");
        let sh = build_symmetry_constraint_map(&m).expect("heavy sym");
        assert!(
            sh.has_equivalent_geminal_protons(ch2_c),
            "{smiles} CH2 must stay equivalent"
        );
        let ma = expand_mol_explicit_hs(&m);
        let sa = build_all_atom_symmetry_constraint_map(&ma).expect("all sym");
        let hs: Vec<usize> = ma
            .covalent_neighbors(ch2_c)
            .into_iter()
            .filter_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
            .collect();
        let adj_h = ma
            .covalent_neighbors(adj_c)
            .into_iter()
            .find_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
            .expect("adj H");
        assert_eq!(
            sa.shift_group_for_atom(hs[0]),
            sa.shift_group_for_atom(hs[1])
        );
        assert_eq!(
            sa.coupling_group_for_pair(hs[0], adj_h),
            sa.coupling_group_for_pair(hs[1], adj_h)
        );
    }
    for &smiles in &[
        "CCOCC",
        "CCC(C)C",
        "C[C@@H](O)C[C@H](O)C",
        "C[C@@H]1C[C@H]1C",
        "CCS(=O)(=O)CC",
        "CC[N+](C)(C)c1ccccc1",
        "O=S1(=O)CCCC1",
        "C1CC2CCC1CC2",
        "C1C2CC3CC1CC(C2)C3",
        "C1C2CC1C2",
    ] {
        let m = parse_smiles(smiles).expect(smiles);
        let sh = build_symmetry_constraint_map(&m).expect(smiles);
        let ma = expand_mol_explicit_hs(&m);
        let sa = build_all_atom_symmetry_constraint_map(&ma).expect(smiles);
        for c in 0..m.atoms.len() {
            if m.atoms[c].z == 6 && m.total_hydrogens(c) == 2 {
                assert!(sh.has_equivalent_geminal_protons(c), "{smiles} atom {c}");
                let hs: Vec<usize> = ma
                    .covalent_neighbors(c)
                    .into_iter()
                    .filter_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
                    .collect();
                assert_eq!(
                    sa.shift_group_for_atom(hs[0]),
                    sa.shift_group_for_atom(hs[1]),
                    "{smiles} atom {c}"
                );
            }
        }
    }
    for &smiles in &[
        "OCC(O)CO",
        "CC1CC1",
        "CC1CCCCC1",
        "OC(=O)CC(O)(CC(=O)O)C(=O)O",
        "OCC1COCO1",
        "CCC(O)C",
        "NC(Cc1ccccc1)C(=O)O",
        "C[C@@H](O)C[C@@H](O)C",
        "OC1CCCCC1",
        "CC(C)(C)C1CCC(O)CC1",
        "C[C@@H]1C[C@@H]1C",
        "O=C1CC2CCC1C2",
        "CCS(=O)C",
        "CCS(=O)c1ccccc1",
        "CCS(=O)CC",
        "CCP(=O)(C)c1ccccc1",
        "CC[N+](C)(CCC)c1ccccc1",
        "O=S1CCCC1",
    ] {
        let m = parse_smiles(smiles).expect(smiles);
        let sh = build_symmetry_constraint_map(&m).expect(smiles);
        let ma = expand_mol_explicit_hs(&m);
        let sa = build_all_atom_symmetry_constraint_map(&ma).expect(smiles);
        let mut saw_ch2 = false;
        for c in 0..m.atoms.len() {
            if m.atoms[c].z == 6 && m.total_hydrogens(c) == 2 {
                saw_ch2 = true;
                assert!(
                    !sh.has_equivalent_geminal_protons(c),
                    "{smiles} atom {c} CH2 must be diastereotopic"
                );
                let hs: Vec<usize> = ma
                    .covalent_neighbors(c)
                    .into_iter()
                    .filter_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
                    .collect();
                assert_ne!(
                    sa.shift_group_for_atom(hs[0]),
                    sa.shift_group_for_atom(hs[1]),
                    "{smiles} atom {c} all-atom CH2 must be split"
                );
            }
        }
        assert!(saw_ch2, "{smiles} should have >=1 CH2");
    }

    // 3b. Bridgehead-substituted symmetric cages (W1b-r): preserve enantiotopic/homotopic CH2s
    //     on bridgehead symmetry planes while keeping distal / ethano / ring-substituted CH2s split.
    for &(smiles, equiv_atoms, split_atoms) in &[
        ("CC12CCC(CC1)C2", &[7usize][..], &[2usize, 3, 5, 6][..]), // 1-methylnorbornane
        ("CC12CCC(C)(CC1)C2", &[8], &[2, 3, 6, 7]),                // 1,4-dimethylnorbornane
        ("OC12CCC(CC1)C2", &[7], &[2, 3, 5, 6]),                   // norbornan-1-ol
        ("OC12CCC(CC2)CC1", &[2, 3, 5, 6, 7, 8], &[]),             // bicyclo[2.2.2]octan-1-ol
        ("OC12CC3CC(CC(C3)C1)C2", &[2, 9, 10], &[4, 6, 8]),        // adamantan-1-ol
        ("CC1CC2CCC1C2", &[], &[7]),                               // 2-methylnorbornane C7
        ("CC1(C)C2CCC1(C)C(=O)C2", &[], &[4, 5, 10]),              // camphor
    ] {
        let m = parse_smiles(smiles).expect(smiles);
        let sh = build_symmetry_constraint_map(&m).expect(smiles);
        let ma = expand_mol_explicit_hs(&m);
        let sa = build_all_atom_symmetry_constraint_map(&ma).expect(smiles);
        for &c in equiv_atoms {
            assert!(
                sh.has_equivalent_geminal_protons(c),
                "{smiles} atom {c} must be equivalent"
            );
            let hs: Vec<usize> = ma
                .covalent_neighbors(c)
                .into_iter()
                .filter_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
                .collect();
            assert_eq!(hs.len(), 2);
            assert_eq!(
                sa.shift_group_for_atom(hs[0]),
                sa.shift_group_for_atom(hs[1]),
                "{smiles} atom {c} all-atom CH2 must stay tied"
            );
        }
        for &c in split_atoms {
            assert!(
                !sh.has_equivalent_geminal_protons(c),
                "{smiles} atom {c} must be diastereotopic"
            );
            let hs: Vec<usize> = ma
                .covalent_neighbors(c)
                .into_iter()
                .filter_map(|(nb, _)| (ma.atoms[nb].z == 1).then_some(nb))
                .collect();
            assert_eq!(hs.len(), 2);
            assert_ne!(
                sa.shift_group_for_atom(hs[0]),
                sa.shift_group_for_atom(hs[1]),
                "{smiles} atom {c} all-atom CH2 must be split"
            );
        }
    }

    // 4. Synthetic chiral ABX fitted WITH (L)-Phe heavy-atom SymmetryConstraintMap recovers
    //    distinct delta_A != delta_B and J_AX != J_BX within 0.05 Hz!
    let field = 500.0;
    let true_abx = QmSpinSystem {
        spins: vec![
            QmSpin::new("Hb_proR", 3.160),
            QmSpin::new("Hb_proS", 2.940),
            QmSpin::new("Ha_x", 4.210),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -14.20),
            QmCoupling::new(0, 2, 5.10),
            QmCoupling::new(1, 2, 8.60),
        ],
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.0,
        gaussian_fraction: 0.0,
        scale: 1.5,
        baseline_offset: 0.01,
        baseline_slope: 0.0,
    };
    let grid = make_grid(2.70, 4.45, 3501);
    let tr = simulate_qm_transitions(&true_abx, 1e-7).expect("abx tr");
    let obs = add_snr_noise(
        &evaluate_qm_spectrum(&grid, &tr, field, &true_ls),
        450.0,
        909,
    );

    let init_abx = QmSpinSystem {
        spins: vec![
            QmSpin::new("Hb_proR", 3.200),
            QmSpin::new("Hb_proS", 2.900),
            QmSpin::new("Ha_x", 4.260),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -13.00),
            QmCoupling::new(0, 2, 6.20),
            QmCoupling::new(1, 2, 7.20),
        ],
        field_mhz: field,
    };
    let spin_to_phe_heavy = [2usize, 2, 1];
    let cfg = SymmetryTiedFitConfig {
        fit: QmFitConfig {
            fit_fwhm: true,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
        continuation: ContinuationSchedule {
            extra_fwhm_stages_hz: vec![5.0, 1.5, 0.0],
            ..ContinuationSchedule::default()
        },
        apply_nuisance_mask: false,
        ..SymmetryTiedFitConfig::default()
    };
    let rep = fit_qm_continuation(
        &grid,
        &obs,
        &init_abx,
        &QmLineshapeConfig {
            fwhm_hz: 1.2,
            ..QmLineshapeConfig::default()
        },
        Some(&sym_phe_heavy),
        Some(&spin_to_phe_heavy),
        &cfg,
    )
    .expect("abx fit with L-Phe symmetry");
    assert!(rep.masked_r_squared >= 0.995);
    let fit = &rep.fit_result.fitted_system;
    for si in 0..3 {
        let serr = (fit.spins[si].shift_ppm - true_abx.spins[si].shift_ppm).abs();
        assert!(serr < 0.0005, "ABX spin {si} shift err={serr:.6}");
    }
    for ci in 0..3 {
        let jerr = (fit.couplings[ci].j_hz - true_abx.couplings[ci].j_hz).abs();
        assert!(
            jerr < 0.05,
            "ABX coupling {ci} fitted {:.4} vs {:.4} (err={jerr:.4} >= 0.05)",
            fit.couplings[ci].j_hz,
            true_abx.couplings[ci].j_hz
        );
    }
}

// ============================================================================
// Test 10 (W3): Independent Exact M_z-Block 11-Spin Diagonalization Test
// ============================================================================

fn symmetric_tridiagonal_householder_ql(mut mat: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    if n == 0 {
        return (d, mat);
    }
    if n == 1 {
        d[0] = mat[0];
        mat[0] = 1.0;
        return (d, mat);
    }

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += mat[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = mat[i * n + l];
            } else {
                let inv_s = 1.0 / scale;
                for k in 0..=l {
                    mat[i * n + k] *= inv_s;
                    h += mat[i * n + k] * mat[i * n + k];
                }
                let f = mat[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                mat[i * n + l] = f - g;
                let mut f_acc = 0.0_f64;
                for j in 0..=l {
                    mat[j * n + i] = mat[i * n + j] / h;
                    let mut g_acc = 0.0_f64;
                    for k in 0..=j {
                        g_acc += mat[j * n + k] * mat[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += mat[k * n + j] * mat[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * mat[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_j = mat[i * n + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        mat[j * n + k] -= f_j * e[k] + g_j * mat[i * n + k];
                    }
                }
            }
        } else {
            e[i] = mat[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0_f64;
                for k in 0..i {
                    g += mat[i * n + k] * mat[k * n + j];
                }
                for k in 0..i {
                    mat[k * n + j] -= g * mat[k * n + i];
                }
            }
        }
        d[i] = mat[i * n + i];
        mat[i * n + i] = 1.0;
        for j in 0..i {
            mat[j * n + i] = 0.0;
            mat[i * n + j] = 0.0;
        }
    }

    // Shift e[0..n-1] left for QL (`tqli` convention).
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        for _iter in 0..80 {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-13 * dd + 1e-30 {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_i = f.hypot(g);
                e[i + 1] = r_i;
                if r_i == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r_i;
                c = g / r_i;
                g = d[i + 1] - p;
                let r2 = (d[i] - g) * s + 2.0 * c * b;
                p = s * r2;
                d[i + 1] = g + p;
                g = c * r2 - b;
                for k in 0..n {
                    let f_k = mat[k * n + i + 1];
                    mat[k * n + i + 1] = s * mat[k * n + i] + c * f_k;
                    mat[k * n + i] = c * mat[k * n + i] - s * f_k;
                }
            }
            if !(e[l] == 0.0 && l != m) {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    (d, mat)
}

fn simulate_exact_mz_block_transitions(
    system: &QmSpinSystem,
    min_rel_intensity: f64,
) -> Vec<QmTransition> {
    let n = system.spins.len();
    assert!((1..=14).contains(&n));
    let mut blocks: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for s in 0..(1usize << n) {
        blocks[s.count_ones() as usize].push(s);
    }

    let freqs_hz: Vec<f64> = system
        .spins
        .iter()
        .map(|sp| sp.shift_ppm * system.field_mhz)
        .collect();
    let norm = 1.0 / 2.0_f64.powi((n - 1) as i32);

    let mut evals: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    let mut evecs: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    for blk in &blocks {
        let dim = blk.len();
        let mut h = vec![0.0_f64; dim * dim];
        for (a, &s) in blk.iter().enumerate() {
            let mut diag = 0.0_f64;
            for (i, &f_i) in freqs_hz.iter().enumerate() {
                let m_i = if ((s >> i) & 1) == 1 { 0.5 } else { -0.5 };
                diag += m_i * f_i;
            }
            for c in &system.couplings {
                let b_i = ((s >> c.spin_i) & 1) == 1;
                let b_j = ((s >> c.spin_j) & 1) == 1;
                let m_i = if b_i { 0.5 } else { -0.5 };
                let m_j = if b_j { 0.5 } else { -0.5 };
                diag += c.j_hz * m_i * m_j;
                if b_i != b_j {
                    let s2 = s ^ ((1usize << c.spin_i) | (1usize << c.spin_j));
                    if let Ok(b) = blk.binary_search(&s2) {
                        h[a * dim + b] += 0.5 * c.j_hz;
                    }
                }
            }
            h[a * dim + a] += diag;
        }
        let (d, z) = symmetric_tridiagonal_householder_ql(h, dim);
        evals.push(d);
        evecs.push(z);
    }

    let mut trs = Vec::new();
    for k in 0..n {
        let b0 = &blocks[k];
        let b1 = &blocks[k + 1];
        let d0 = b0.len();
        let d1 = b1.len();
        let mut raised = vec![0.0_f64; d1 * d0];
        for (row0, &s0) in b0.iter().enumerate() {
            for (i, sp) in system.spins.iter().enumerate() {
                if !sp.active || ((s0 >> i) & 1) != 0 {
                    continue;
                }
                let s1 = s0 | (1usize << i);
                if let Ok(row1) = b1.binary_search(&s1) {
                    for eig0 in 0..d0 {
                        raised[row1 * d0 + eig0] += evecs[k][row0 * d0 + eig0];
                    }
                }
            }
        }
        for eig1 in 0..d1 {
            for eig0 in 0..d0 {
                let mut amp = 0.0_f64;
                for row1 in 0..d1 {
                    amp += evecs[k + 1][row1 * d1 + eig1] * raised[row1 * d0 + eig0];
                }
                let intensity = amp * amp * norm;
                if intensity >= min_rel_intensity {
                    let freq_hz = evals[k + 1][eig1] - evals[k][eig0];
                    trs.push(QmTransition {
                        freq_hz,
                        shift_ppm: freq_hz / system.field_mhz,
                        intensity,
                        lower_block: k,
                        upper_block: k + 1,
                    });
                }
            }
        }
    }
    trs
}

#[test]
fn test_independent_exact_mz_block_11_spin_recovery() {
    // First cross-check our independent M_z-block diagonalizer against `simulate_qm_transitions` on 6 spins.
    let field = 500.0;
    let check_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("S0", 4.12),
            QmSpin::new("S1", 4.05),
            QmSpin::new("S2", 3.92),
            QmSpin::new("S3", 2.35),
            QmSpin::new("S4", 2.28),
            QmSpin::new("S5", 1.15),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, -13.5),
            QmCoupling::new(0, 2, 7.2),
            QmCoupling::new(1, 2, 4.6),
            QmCoupling::new(2, 3, 6.4),
            QmCoupling::new(3, 4, -14.8),
            QmCoupling::new(3, 5, 7.1),
            QmCoupling::new(4, 5, 7.1),
        ],
        field_mhz: field,
    };
    let ref_ls = QmLineshapeConfig::default();
    let ref_grid = make_grid(0.9, 4.4, 1751);
    let mz_tr = simulate_exact_mz_block_transitions(&check_sys, 1e-7);
    let ref_tr = simulate_qm_transitions(&check_sys, 1e-7).expect("6-spin ref");
    let mz_spec = evaluate_qm_spectrum(&ref_grid, &mz_tr, field, &ref_ls);
    let ref_spec = evaluate_qm_spectrum(&ref_grid, &ref_tr, field, &ref_ls);
    let mz_parity = r_squared(&ref_spec, &mz_spec);
    assert!(
        mz_parity >= 0.9999999,
        "6-spin M_z-block parity={mz_parity}"
    );

    // Now construct an 11-spin connected molecule (> MAX_QM_SPINS=10) with 3 strongly-coupled blocks:
    // Cluster 0 (4 spins: 6.34, 6.26, 6.17, 6.08) <-> Cluster 1 (4 spins: 4.18, 4.10, 4.01, 3.92)
    // <-> Cluster 2 (3 spins: 2.28, 2.19, 2.09), linked end-to-end by weak J=6.6 & J=5.8 Hz.
    let true_11 = QmSpinSystem {
        spins: vec![
            QmSpin::new("H1", 6.340),
            QmSpin::new("H2", 6.260),
            QmSpin::new("H3", 6.170),
            QmSpin::new("H4", 6.080),
            QmSpin::new("H5", 4.180),
            QmSpin::new("H6", 4.100),
            QmSpin::new("H7", 4.010),
            QmSpin::new("H8", 3.920),
            QmSpin::new("H9", 2.280),
            QmSpin::new("H10", 2.190),
            QmSpin::new("H11", 2.090),
        ],
        couplings: vec![
            // Block 0 (4 spins)
            QmCoupling::new(0, 1, 9.20),
            QmCoupling::new(1, 2, -13.40),
            QmCoupling::new(2, 3, 6.80),
            QmCoupling::new(0, 3, 2.80),
            // Inter-cluster 0 <-> 1
            QmCoupling::new(3, 4, 6.60),
            // Block 1 (4 spins)
            QmCoupling::new(4, 5, -14.60),
            QmCoupling::new(5, 6, 7.80),
            QmCoupling::new(6, 7, 6.20),
            QmCoupling::new(4, 7, 2.10),
            // Inter-cluster 1 <-> 2
            QmCoupling::new(7, 8, 5.80),
            // Block 2 (3 spins)
            QmCoupling::new(8, 9, -12.90),
            QmCoupling::new(8, 10, 7.40),
            QmCoupling::new(9, 10, 6.40),
        ],
        field_mhz: field,
    };
    assert!(
        simulate_qm_transitions(&true_11, 1e-6).is_err(),
        "11 > MAX_QM_SPINS=10"
    );

    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.1,
        gaussian_fraction: 0.0,
        scale: 1.4,
        baseline_offset: 0.01,
        baseline_slope: 0.0,
    };
    let grid = make_grid(1.70, 6.70, 5001);
    let exact_11_tr = simulate_exact_mz_block_transitions(&true_11, 1e-7);
    let clean_11 = evaluate_qm_spectrum(&grid, &exact_11_tr, field, &true_ls);
    let obs_11 = add_snr_noise(&clean_11, 500.0, 1111);

    let mut init_11 = true_11.clone();
    // Perturb shifts within half the intra-cluster spacing (0.04..0.05 ppm = 20..25 Hz) while
    // shifting whole blocks cleanly, keeping intra-cluster connectivity & spin order unambiguous.
    let d_blk = [
        0.042, 0.038, 0.045, 0.040, // Block 0 (+~0.042 ppm)
        -0.040, -0.045, -0.038, -0.042, // Block 1 (-~0.042 ppm)
        0.042, 0.038, 0.045, // Block 2 (+~0.042 ppm)
    ];
    for (sp, &d) in init_11.spins.iter_mut().zip(d_blk.iter()) {
        sp.shift_ppm += d;
    }
    for (ci, c) in init_11.couplings.iter_mut().enumerate() {
        c.j_hz += if ci % 2 == 0 { 0.8 } else { -0.8 };
    }

    let mut cfg = WholeMolFitConfig::default();
    cfg.partition.strong_coupling_threshold = 20.0;
    cfg.fit.fit_fwhm = true;
    cfg.apply_nuisance_mask = false;

    let rep = fit_whole_molecule_1d(
        &grid,
        &obs_11,
        &init_11,
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        None,
        None,
        &cfg,
    )
    .expect("11-spin fit");

    let max_shift_err = rep
        .fitted_system
        .spins
        .iter()
        .zip(true_11.spins.iter())
        .map(|(f, t)| (f.shift_ppm - t.shift_ppm).abs())
        .fold(0.0_f64, f64::max);
    let max_j_err = rep
        .fitted_system
        .couplings
        .iter()
        .zip(true_11.couplings.iter())
        .map(|(f, t)| (f.j_hz - t.j_hz).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "[w3] 11-spin independent exact M_z-block recovery ({} clusters): R^2={:.6}, max_d_err={:.6} ppm, max_j_err={:.4} Hz",
        rep.partition.clusters.len(),
        rep.global_masked_r_squared,
        max_shift_err,
        max_j_err
    );
    assert_eq!(rep.partition.clusters.len(), 3);
    assert!(rep.global_masked_r_squared >= 0.995);
    assert!(max_shift_err <= 0.002, "max_shift_err={max_shift_err:.6}");
    assert!(max_j_err <= 0.1, "max_j_err={max_j_err:.4}");
}

// ============================================================================
// Test 11 (W4): Weak-Coupling Partition Parity Regime Sweep (|Δν / J| 3..30)
// ============================================================================

#[test]
fn test_partition_parity_regime_sweep_delta_nu_over_j() {
    let field = 400.0;
    let j_hz = 10.0;
    let ls = QmLineshapeConfig {
        fwhm_hz: 1.2,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let grid = make_grid(2.7, 4.1, 2801);
    let ratios = [3.0, 5.0, 8.0, 12.0, 15.0, 20.0, 25.0, 30.0, 32.0];
    let mut prev_pos_err = f64::INFINITY;
    let mut prev_int_err = f64::INFINITY;

    for &r in &ratios {
        let dnu_hz = r * j_hz;
        let sys = QmSpinSystem {
            spins: vec![
                QmSpin::new("HA", 3.000 + dnu_hz / field),
                QmSpin::new("HB", 3.000),
            ],
            couplings: vec![QmCoupling::new(0, 1, j_hz)],
            field_mhz: field,
        };
        let exact_tr = simulate_qm_transitions(&sys, 1e-8).expect("exact 2-spin");
        let exact_spec = evaluate_qm_spectrum(&grid, &exact_tr, field, &ls);

        // Force secular split at `r` to measure exact secular error across every regime.
        let forced_cfg = WholeMolPartitionConfig {
            strong_coupling_threshold: (r - 0.5).max(0.5),
            max_cluster_spins: MAX_QM_SPINS,
            ..WholeMolPartitionConfig::default()
        };
        let forced_part = partition_spin_network(&sys, &forced_cfg).expect("forced split");
        assert_eq!(forced_part.clusters.len(), 2);
        let bound = forced_part.error_bound();
        let part_tr =
            simulate_partitioned_transitions(&forced_part, &forced_cfg, 1e-8).expect("part tr");
        let part_spec = simulate_partitioned_spectrum(&grid, &forced_part, &ls, &forced_cfg)
            .expect("part spec");
        assert_eq!(exact_tr.len(), 4);
        assert_eq!(part_tr.len(), 4);

        // Exact & first-order transitions are sorted descending in `shift_ppm`.
        let max_pos_err_hz = exact_tr
            .iter()
            .zip(part_tr.iter())
            .map(|(a, b)| (a.freq_hz - b.freq_hz).abs())
            .fold(0.0_f64, f64::max);
        let max_rel_int_err = exact_tr
            .iter()
            .zip(part_tr.iter())
            .map(|(a, b)| ((a.intensity - b.intensity).abs()) / a.intensity.max(1e-9))
            .fold(0.0_f64, f64::max);
        let spec_r2 = r_squared(&exact_spec, &part_spec);

        println!(
            "[w4-sweep] |Δν/J|={r:4.1}: max_pos_err={max_pos_err_hz:.4} Hz, max_int_err={:.2}%, R^2={spec_r2:.6}, bound_within_0.1Hz={}",
            max_rel_int_err * 100.0,
            bound.within_precision_target
        );

        assert!((bound.max_position_error_hz - max_pos_err_hz).abs() < 1e-4);
        assert!((bound.max_spin_position_error_hz - bound.max_position_error_hz).abs() < 1e-12);
        assert!((bound.max_relative_intensity_error - max_rel_int_err).abs() < 1e-4);
        assert!(
            (bound.max_spin_relative_intensity_error - bound.max_relative_intensity_error).abs()
                < 1e-12
        );

        assert!(
            max_pos_err_hz <= prev_pos_err + 1e-6,
            "position error must monotonically decrease with |Δν/J|"
        );
        assert!(
            max_rel_int_err <= prev_int_err + 1e-6,
            "intensity error must monotonically decrease with |Δν/J|"
        );
        prev_pos_err = max_pos_err_hz;
        prev_int_err = max_rel_int_err;

        // Analytical Pople-Schneider-Bernstein position bound: ~0.5*(sqrt(dnu^2 + J^2) - dnu).
        let expected_shift = 0.5 * ((dnu_hz * dnu_hz + j_hz * j_hz).sqrt() - dnu_hz);
        assert!((max_pos_err_hz - expected_shift).abs() < 1e-4);

        if r >= 15.0 {
            assert!(
                max_pos_err_hz <= 0.175 && max_rel_int_err <= 0.075 && spec_r2 >= 0.955,
                "r={r} weak-coupling regime exceeded bounds: pos={max_pos_err_hz:.4}, int={max_rel_int_err:.4}, R2={spec_r2:.5}"
            );
        }
        if r >= 25.0 {
            assert!(
                max_pos_err_hz <= 0.105 && max_rel_int_err <= 0.045 && spec_r2 >= 0.984 && bound.within_precision_target,
                "precision regime |Δν/J|={r} exceeded bounds: pos={max_pos_err_hz:.4}, int={max_rel_int_err:.4}, R2={spec_r2:.5}"
            );
        }
        if r >= 30.0 {
            assert!(
                max_pos_err_hz <= 0.085 && max_rel_int_err <= 0.036 && spec_r2 >= 0.989,
                "default threshold regime |Δν/J|={r} exceeded bounds: pos={max_pos_err_hz:.4}, int={max_rel_int_err:.4}, R2={spec_r2:.5}"
            );
        }

        // Verify default config (`threshold = 30.0`) keeps `r <= 30.0` together in 1 exact block
        // while `r > 30.0` partitions with `< 0.085 Hz` error!
        let def_part =
            partition_spin_network(&sys, &WholeMolPartitionConfig::default()).expect("default");
        if r <= 30.0 {
            assert_eq!(
                def_part.clusters.len(),
                1,
                "r={r} must stay strongly coupled at default threshold 30.0"
            );
        } else {
            assert_eq!(def_part.clusters.len(), 2, "r={r} safely partitions");
            assert!(def_part.error_bound().within_precision_target);
        }
    }

    // Verify per-spin cut-edge error accumulation across an AX2 network (`A` cuts 2 edges to `X1, X2`).
    let ax2_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("A", 5.000),
            QmSpin::new("X1", 3.500),
            QmSpin::new("X2", 3.500),
        ],
        couplings: vec![QmCoupling::new(0, 1, 7.0), QmCoupling::new(0, 2, 7.0)],
        field_mhz: 400.0,
    };
    let ax2_part =
        partition_spin_network(&ax2_sys, &WholeMolPartitionConfig::default()).expect("ax2");
    assert_eq!(ax2_part.clusters.len(), 2);
    let ax2_bound = ax2_part.error_bound();
    assert_eq!(ax2_bound.num_inter_cluster_edges, 2);
    assert!(
        (ax2_bound.max_spin_position_error_hz - 2.0 * ax2_bound.max_position_error_hz).abs()
            < 1e-12,
        "spin A has two cut edges so accumulated bound must equal 2x per-edge bound: {:?}",
        ax2_bound
    );
    assert!(
        (ax2_bound.max_spin_relative_intensity_error
            - 2.0 * ax2_bound.max_relative_intensity_error)
            .abs()
            < 1e-12
    );
}

// ============================================================================
// Test 12 (W6): Overlapping CDCl3 @ 7.26 ppm Joint Solvent Lorentzian Fitting
// ============================================================================

#[test]
fn test_overlapping_cdcl3_fitted_jointly_preserving_analyte_at_726_ppm() {
    let field = 400.0;
    // Analyte A2X aromatic multiplet where `Ha` (`7.260 ppm`) triplet center sits DIRECTLY on
    // top of the `CDCl3` residual solvent singlet (`7.260 ppm`), coupled with `J = 7.80 Hz` to `Hb1, Hb2`.
    let true_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ar_Ha", 7.260),
            QmSpin::new("Ar_Hb1", 7.185),
            QmSpin::new("Ar_Hb2", 7.185),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 7.80).with_group(1),
            QmCoupling::new(0, 2, 7.80).with_group(1),
        ],
        field_mhz: field,
    };
    let true_ls = QmLineshapeConfig {
        fwhm_hz: 1.15,
        gaussian_fraction: 0.0,
        scale: 1.8,
        baseline_offset: 0.02,
        baseline_slope: 0.0,
    };
    let grid = make_grid(7.00, 7.45, 2251);
    let tr = simulate_qm_transitions(&true_sys, 1e-7).expect("tr");
    let clean = evaluate_qm_spectrum(&grid, &tr, field, &true_ls);
    let mut spec = add_snr_noise(&clean, 450.0, 7260);
    // Inject strong overlapping CDCl3 singlet directly at 7.260 ppm (taller than analyte peak!).
    add_lorentzian_singlet(&grid, &mut spec, 7.260, field, 0.95, 2.4);

    let init_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("Ar_Ha", 7.285),
            QmSpin::new("Ar_Hb1", 7.160),
            QmSpin::new("Ar_Hb2", 7.160),
        ],
        couplings: vec![
            QmCoupling::new(0, 1, 6.60).with_group(1),
            QmCoupling::new(0, 2, 6.60).with_group(1),
        ],
        field_mhz: field,
    };
    let mut cont_cfg = SymmetryTiedFitConfig {
        fit: QmFitConfig {
            fit_fwhm: true,
            assess_sign_identifiability: false,
            ..QmFitConfig::default()
        },
        continuation: ContinuationSchedule {
            extra_fwhm_stages_hz: vec![5.0, 1.5, 0.0],
            ..ContinuationSchedule::default()
        },
        apply_nuisance_mask: true,
        ..SymmetryTiedFitConfig::default()
    };
    cont_cfg.nuisance_mask.solvent = Some("CDCl3".to_string());

    let rep = fit_qm_continuation(
        &grid,
        &spec,
        &init_sys,
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        None,
        None,
        &cont_cfg,
    )
    .expect("joint overlapping CDCl3 continuation fit");

    // Points directly at 7.260 ppm MUST keep weight == 1.0 (NOT zero-weighted!).
    let idx_726 = grid
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - 7.260).abs().total_cmp(&(*b - 7.260).abs()))
        .unwrap()
        .0;
    let nm = rep.nuisance_mask.as_ref().expect("nuisance mask");
    assert_eq!(
        nm.weights[idx_726], 1.0,
        "overlapping analyte region at 7.26 ppm must keep weight 1.0"
    );
    assert!(
        rep.applied_masks.iter().any(|w| {
            w.handling == NuisanceHandlingMode::FittedLorentzian
                && (w.center_ppm - 7.260).abs() < 0.003
                && w.peak_amplitude > 1.5
        }),
        "expected FittedLorentzian CDCl3 record in applied_masks, got {:?}",
        rep.applied_masks
    );
    assert!(
        rep.masked_r_squared >= 0.995,
        "R^2={}",
        rep.masked_r_squared
    );

    let fit = &rep.fit_result.fitted_system;
    assert!(
        (fit.spins[0].shift_ppm - 7.260).abs() < 0.001,
        "Ha={:.5} vs 7.260",
        fit.spins[0].shift_ppm
    );
    assert!(
        (fit.spins[1].shift_ppm - 7.185).abs() < 0.001,
        "Hb={:.5} vs 7.185",
        fit.spins[1].shift_ppm
    );
    assert!(
        (fit.couplings[0].j_hz - 7.80).abs() < 0.05,
        "J={:.4} vs 7.80",
        fit.couplings[0].j_hz
    );

    // Also verify end-to-end inside `fit_whole_molecule_1d` with TMS (0.00) zero-weight masked AND
    // CDCl3 (7.26) fitted jointly over a multi-cluster spectrum.
    let full_grid = make_grid(-0.2, 7.6, 3901);
    let mut sys_6 = true_sys.clone();
    sys_6.spins.extend([
        QmSpin::new("Al_H1", 3.620),
        QmSpin::new("Al_H2", 1.240),
        QmSpin::new("Al_H3", 1.240),
    ]);
    sys_6.couplings.extend([
        QmCoupling::new(3, 4, 7.10).with_group(2),
        QmCoupling::new(3, 5, 7.10).with_group(2),
    ]);
    let tr_6 = simulate_qm_transitions(&sys_6, 1e-7).expect("6-spin exact");
    let mut spec_6 = add_snr_noise(
        &evaluate_qm_spectrum(&full_grid, &tr_6, field, &true_ls),
        450.0,
        7261,
    );
    add_lorentzian_singlet(&full_grid, &mut spec_6, 0.00, field, 1.0, 1.8);
    add_lorentzian_singlet(&full_grid, &mut spec_6, 7.260, field, 0.95, 2.4);

    let mut init_6 = sys_6.clone();
    init_6.spins[0].shift_ppm += 0.03;
    init_6.spins[1].shift_ppm -= 0.03;
    init_6.spins[2].shift_ppm -= 0.03;
    init_6.spins[3].shift_ppm += 0.08;
    init_6.spins[4].shift_ppm -= 0.08;
    init_6.spins[5].shift_ppm -= 0.08;
    let mut whole_cfg = WholeMolFitConfig::default();
    whole_cfg.fit.fit_fwhm = true;
    whole_cfg.nuisance_mask.solvent = Some("CDCl3".to_string());
    let wrep = fit_whole_molecule_1d(
        &full_grid,
        &spec_6,
        &init_6,
        &QmLineshapeConfig {
            fwhm_hz: 1.3,
            ..QmLineshapeConfig::default()
        },
        None,
        None,
        &whole_cfg,
    )
    .expect("whole mol overlapping CDCl3");
    let idx_f726 = full_grid
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - 7.260).abs().total_cmp(&(*b - 7.260).abs()))
        .unwrap()
        .0;
    assert_eq!(wrep.nuisance_mask.weights[idx_f726], 1.0);
    assert!(wrep.global_masked_r_squared >= 0.995);
    assert!(
        wrep.applied_masks
            .iter()
            .any(|w| w.handling == NuisanceHandlingMode::ZeroWeightMask
                && (w.center_ppm).abs() < 0.02)
    );
    assert!(wrep.applied_masks.iter().any(|w| {
        w.handling == NuisanceHandlingMode::FittedLorentzian && (w.center_ppm - 7.260).abs() < 0.01
    }));
    assert!((wrep.fitted_system.spins[0].shift_ppm - 7.260).abs() < 0.001);
    assert!((wrep.fitted_system.couplings[0].j_hz - 7.80).abs() < 0.05);
}

#[test]
fn test_12spin_multi_fwhm_exact_small_components_and_per_cluster_linewidth() {
    let field = 600.13_f64;
    let grid = make_grid(-0.40, 9.20, 32_768);
    let add_area_lor = |trace: &mut [f64], center_ppm: f64, fwhm_hz: f64, area: f64| {
        let gamma_ppm = (0.5 * fwhm_hz / field).max(1e-6);
        let g2 = gamma_ppm * gamma_ppm;
        let inv_pi = 1.0 / std::f64::consts::PI;
        for (dst, &ppm) in trace.iter_mut().zip(grid.iter()) {
            let dp = ppm - center_ppm;
            *dst += area * inv_pi * gamma_ppm / (dp * dp + g2);
        }
    };
    let add_sys = |trace: &mut [f64], sys: &QmSpinSystem, fwhm_hz: f64| {
        let trs = simulate_qm_transitions(sys, 1e-6).expect("sim");
        for t in trs {
            add_area_lor(trace, t.shift_ppm, fwhm_hz, t.intensity);
        }
    };

    let arom_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-6", 7.980),
            QmSpin::new("H-4", 7.540),
            QmSpin::new("H-5", 7.100),
            QmSpin::new("H-3", 6.940),
        ],
        couplings: vec![
            QmCoupling::new(0, 2, 7.90),
            QmCoupling::new(2, 1, 7.50),
            QmCoupling::new(1, 3, 8.20),
            QmCoupling::new(0, 1, 1.70),
            QmCoupling::new(2, 3, 1.10),
        ],
        field_mhz: field,
    };
    let mut ethyl_c = Vec::new();
    for a in 0..2 {
        for b in 2..5 {
            ethyl_c.push(QmCoupling::new(a, b, 7.10));
        }
    }
    let ethyl_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-10a", 4.340),
            QmSpin::new("H-10b", 4.340),
            QmSpin::new("H-11a", 1.370),
            QmSpin::new("H-11b", 1.370),
            QmSpin::new("H-11c", 1.370),
        ],
        couplings: ethyl_c,
        field_mhz: field,
    };
    let acetyl_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-15a", 2.350),
            QmSpin::new("H-15b", 2.350),
            QmSpin::new("H-15c", 2.350),
        ],
        couplings: Vec::new(),
        field_mhz: field,
    };

    let mut obs = vec![0.0_f64; grid.len()];
    add_sys(&mut obs, &arom_sys, 1.15);
    add_sys(&mut obs, &ethyl_sys, 1.10);
    add_sys(&mut obs, &acetyl_sys, 1.05);
    add_area_lor(&mut obs, 7.260, 1.05, 0.14);
    add_area_lor(&mut obs, 0.000, 1.00, 0.18);

    // Zero-mean uniform thermal noise matching the showcase demo (`sigma ~ 0.0065`).
    let mut seed_state = 0x5EED_1D01_u64;
    for r in &mut obs {
        seed_state = seed_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed_state >> 32) as f64 / (u32::MAX as f64)) - 0.5;
        *r += u * 0.0225;
    }

    let mut init_couplings = vec![
        QmCoupling::new(0, 2, 7.80),
        QmCoupling::new(2, 1, 7.60),
        QmCoupling::new(1, 3, 8.10),
        QmCoupling::new(0, 1, 1.60),
        QmCoupling::new(2, 3, 1.20),
    ];
    for a in 4..6 {
        for b in 6..9 {
            init_couplings.push(QmCoupling::new(a, b, 7.00).with_group(99));
        }
    }
    let init_sys = QmSpinSystem {
        spins: vec![
            QmSpin::new("H-6", 7.982),
            QmSpin::new("H-4", 7.538),
            QmSpin::new("H-5", 7.102),
            QmSpin::new("H-3", 6.938),
            QmSpin::new("H-10a", 4.342).with_shift_group(10),
            QmSpin::new("H-10b", 4.342).with_shift_group(10),
            QmSpin::new("H-11a", 1.368).with_shift_group(11),
            QmSpin::new("H-11b", 1.368).with_shift_group(11),
            QmSpin::new("H-11c", 1.368).with_shift_group(11),
            QmSpin::new("H-15a", 2.352).with_shift_group(15),
            QmSpin::new("H-15b", 2.352).with_shift_group(15),
            QmSpin::new("H-15c", 2.352).with_shift_group(15),
        ],
        couplings: init_couplings,
        field_mhz: field,
    };

    let mut cfg = WholeMolFitConfig {
        partition: WholeMolPartitionConfig {
            keep_connected_components_up_to: 6,
            ..WholeMolPartitionConfig::default()
        },
        nuisance_mask: NuisanceMaskConfig {
            solvent: Some("CDCl3".to_string()),
            mask_known_solvents: true,
            fit_overlapping_known_solvents: true,
            mask_unmodeled_singlets: false,
            ..NuisanceMaskConfig::default()
        },
        apply_nuisance_mask: true,
        fit_per_cluster_fwhm: true,
        ..WholeMolFitConfig::default()
    };
    cfg.fit.fit_fwhm = true;
    cfg.fit.fit_baseline = true;
    let init_ls = QmLineshapeConfig {
        fwhm_hz: 1.07,
        gaussian_fraction: 0.0,
        scale: 1.0,
        baseline_offset: 0.0,
        baseline_slope: 0.0,
    };
    let rep = fit_whole_molecule_1d(&grid, &obs, &init_sys, &init_ls, None, None, &cfg)
        .expect("12-spin multi-FWHM fit");
    assert_eq!(
        rep.partition.clusters.len(),
        3,
        "expected exact 3 connected components (arom 4, ethyl 5, acetyl 3)"
    );
    let expected_j = [
        (0, 2, 7.90),
        (1, 2, 7.50),
        (1, 3, 8.20),
        (0, 1, 1.70),
        (2, 3, 1.10),
        (4, 6, 7.10),
    ];
    for (si, sj, j_true) in expected_j {
        let j_fit = rep
            .fitted_system
            .couplings
            .iter()
            .find(|c| (c.spin_i == si && c.spin_j == sj) || (c.spin_i == sj && c.spin_j == si))
            .expect("coupling present")
            .j_hz;
        assert!(
            (j_fit - j_true).abs() <= 0.02,
            "J({si},{sj}) = {j_fit:.4} Hz vs true {j_true:.4} Hz"
        );
    }
    let expected_fwhm = [1.15, 1.10, 1.05];
    for (cid, &f_true) in expected_fwhm.iter().enumerate() {
        let f_fit = rep.cluster_fwhm_hz[cid];
        assert!(
            (f_fit - f_true).abs() <= 0.02,
            "cluster {cid} FWHM = {f_fit:.4} Hz vs true {f_true:.4} Hz"
        );
    }
    let rms_over_sigma = rep.masked_rms_residual / rep.nuisance_mask.noise_sigma.max(1e-12);
    assert!(
        rms_over_sigma <= 1.5,
        "expected masked RMS/sigma <= 1.5, got {rms_over_sigma:.3} (rms={}, sigma={})",
        rep.masked_rms_residual,
        rep.nuisance_mask.noise_sigma
    );
}
