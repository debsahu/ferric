//! Integration & Benchmark Suite for `octet_mol::symmetry` and `qm_whole_mol` (`T30.9` / `T30.10`).
//!
//! # BMRB & Literature Fixtures
//! - BMRB ID `bmse000778` (1,4-cyclohexadiene scaffold benchmark; note public BMRB `bmse000778`
//!   records gamma-terpinene 1-isopropyl-4-methyl-1,4-cyclohexadiene in CDCl3, and this suite
//!   benchmarks the parent 8-spin `AA'AA''BB'BB''` 1,4-cyclohexadiene homoallylic `3J`/`4J`/`5J`
//!   ring Hamiltonian following Garbisch & Griffith, *J. Am. Chem. Soc.* **1968**, 90, 3590).
//! - Weisfeiler & Leman (1968); McKay & Piperno (2014) (`nauty`/`Traces` automorphism orbits).
//! - Fulmer et al. (*Organometallics* **2010**, 29, 2176) solvent/water/TMS shifts.

use std::time::Instant;

use nmr_core::octet_mol::{
    build_all_atom_symmetry_constraint_map, build_symmetry_constraint_map, parse_smiles, Atom,
    BondKind,
};
use nmr_core::qm_multiplet::{
    evaluate_qm_spectrum, fit_qm_multiplet, simulate_qm_transitions, QmCoupling, QmFitConfig,
    QmLineshapeConfig, QmSpin, QmSpinSystem, MAX_QM_SPINS,
};
use nmr_core::qm_whole_mol::{
    convolve_spectrum_with_fwhm, detect_nuisance_singlet_masks, fit_qm_continuation,
    fit_whole_molecule_1d, partition_spin_network, simulate_partitioned_spectrum,
    ContinuationSchedule, NuisanceMaskConfig, SymmetryTiedFitConfig, WholeMolFitConfig,
    WholeMolPartitionConfig,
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
    let mask = detect_nuisance_singlet_masks(
        &grid,
        &obs,
        &active_shifts,
        field,
        &NuisanceMaskConfig::default(),
    )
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
    let true_part_cfg = WholeMolPartitionConfig {
        strong_coupling_threshold: 25.0,
        ..WholeMolPartitionConfig::default()
    };
    let true_part = partition_spin_network(&true_sys, &true_part_cfg).expect("p");
    assert!(
        (4..=6).contains(&true_part.clusters.len()),
        "expected 4..=6 clusters, got {}",
        true_part.clusters.len()
    );
    let clean_target = simulate_partitioned_spectrum(&grid, &true_part, &true_ls, &true_part_cfg)
        .expect("sim 20-spin");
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
    whole_cfg.partition.strong_coupling_threshold = 25.0;
    whole_cfg.fit.fit_fwhm = true;
    whole_cfg.nuisance_mask.solvent = Some("CDCl3".to_string());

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
    println!(
        "[bench] 20-spin whole-molecule fit ({} clusters): masked R^2={:.6}, runtime={:.2} ms",
        report.partition.clusters.len(),
        report.global_masked_r_squared,
        elapsed_ms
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
// Test 6: BMRB bmse000778 (1,4-Cyclohexadiene AA'AA''BB'BB'' 3J/4J/5J Fit)
// ============================================================================

#[test]
fn test_bmrb_bmse000778_14_cyclohexadiene_homoallylic_5j_fit() {
    // BMRB ID: bmse000778 (1,4-cyclohexadiene scaffold benchmark; Garbisch & Griffith 1968).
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

    // Because 1,4-cyclohexadiene is an 8-spin AA'AA''BB'BB'' ring (<= MAX_QM_SPINS=10)
    // with identical shifts across strongly coupled pairs (3J_vv=10.30, 5J_aa=8.05), fit the
    // full symmetry-tied 8-spin ring Hamiltonian with continuation (`fit_qm_continuation`).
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
    .expect("bmse000778 fit");

    assert!(
        rep.masked_r_squared >= 0.995,
        "bmse000778 R^2={:.6} < 0.995 (stages={:?})",
        rep.masked_r_squared,
        rep.stage_masked_r_squared
    );
    // Verify symmetry tying kept all 4 vinyls identical and all 4 allylics identical.
    let fit_sys = &rep.fit_result.fitted_system;
    let v0 = fit_sys.spins[0].shift_ppm;
    for si in 1..4 {
        assert!((fit_sys.spins[si].shift_ppm - v0).abs() < 1e-12);
    }
    let a0 = fit_sys.spins[4].shift_ppm;
    for si in 5..8 {
        assert!((fit_sys.spins[si].shift_ppm - a0).abs() < 1e-12);
    }
    // Check 5J homoallylic coupling recovery (< 0.05 Hz)!
    let fitted_5j = fit_sys
        .couplings
        .iter()
        .find(|c| c.spin_i == 4 && c.spin_j == 6)
        .expect("5J edge")
        .j_hz;
    let err_5j = (fitted_5j.abs() - j5_aa.abs()).abs();
    assert!(
        err_5j < 0.05,
        "bmse000778 5J={fitted_5j:.4} Hz vs {j5_aa:.4} Hz (err={err_5j:.4} >= 0.05 Hz)"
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
