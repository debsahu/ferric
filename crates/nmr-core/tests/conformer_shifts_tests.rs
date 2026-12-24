//! Comprehensive tests for Phase 35 `T35.1`: 3D conformer-aware chemical-shift prediction,
//! Boltzmann ensemble averaging, `DP4`/`DP4+` stereoisomer probabilities, and fail-closed
//! lazy neural plugin integration (`docs/specs/29-agentic-structure-elucidation.md`).

use std::f64::consts::PI;

use nmr_core::chem_analyt::conformer_shifts::{
    compute_boltzmann_weights, compute_dihedral_deg, compute_dp4_probabilities,
    compute_ensemble_noe_contacts, conformer_gamma_gauche_c13_deltas, conformer_plugin_lazy_spec,
    gamma_gauche_dihedral_delta_ppm, grant_cheney_hh_steric_delta_ppm, haasnoot_altona_3j_hh_hz,
    haigh_mallion_ring_current_ppm, huggins_delta_chi, karplus_3j_hh_hz, mcconnell_anisotropy_ppm,
    parse_conformer_plugin_manifest, predict_conformer_ensemble_shifts,
    total_ring_current_ppm_with_bonds, AnisotropicGroup3D, AnisotropicGroupKind, AromaticRing3D,
    Atom3D, Bond3D, Conformer3D, ConformerEnsemble, ConformerPluginManifest, ConformerShiftError,
    ConformerShiftPlugin, Dp4Candidate, Dp4Config, Dp4Mode, EnsembleShiftConfig, GammaGaucheMode,
    LazyConformerPluginHandle, NoeStrength, VicinalSubstituent, CONFORMER_PLUGIN_FORMAT_V1,
    DEFAULT_ALKYNE_ANISO_PPM_A3, DEFAULT_CARBONYL_ANISO_PPM_A3, DEFAULT_GAMMA_GAUCHE_AMPLITUDE_PPM,
    DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM, DEFAULT_TEMPERATURE_K, GRANT_CHENEY_CUTOFF_ANGSTROM,
    GRANT_CHENEY_SWITCH_START_ANGSTROM,
};
use nmr_core::chem_analyt::nmr_predict::ShiftSource;
use nmr_core::lazy_model_loader::{LazyModelError, LazyModelKind, LazyModelRegistry};
use nmr_core::torsion_db::sha256_hex;

fn regular_benzene_ring(intensity: f64, atom_indices: Vec<usize>) -> AromaticRing3D {
    let radius = 1.397;
    let vertices: Vec<[f64; 3]> = (0..6)
        .map(|k| {
            let theta = (k as f64) * PI / 3.0;
            [radius * theta.cos(), radius * theta.sin(), 0.0]
        })
        .collect();
    AromaticRing3D::from_vertices(vertices, intensity, atom_indices).expect("valid benzene ring")
}

/// Build an idealized 3D cyclohexane chair with realistic C–C (`1.54 Å`), C–O (`1.43 Å`),
/// C–CH3 (`1.54 Å`), and axial/equatorial C–H (`1.09 Å`) bond lengths.
///
/// Atom ordering (identical 2D graph across *cis* and *trans* stereoisomers):
/// - `0..6`: ring carbons C1..C6 (C1 bears OH, C4 bears methyl C7)
/// - `6`: O (OH on C1)
/// - `7`: C7 (methyl on C4)
/// - `8`: H1 (methine proton on C1)
/// - `9`: H4 (methine proton on C4)
/// - `10`: H2_ax (axial on C2)
/// - `11`: H2_eq (equatorial on C2)
/// - `12`: H3_ax (axial on C3)
/// - `13`: H3_eq (equatorial on C3)
/// - `14`: H5_ax (axial on C5)
/// - `15`: H5_eq (equatorial on C5)
/// - `16`: H6_ax (axial on C6)
/// - `17`: H6_eq (equatorial on C6)
fn build_4_methylcyclohexanol_chair(oh_axial: bool, me_axial: bool) -> Conformer3D {
    let r_ring = 1.46; // projects C–C ≈ 1.54 Å with ±0.255 Å chair pucker
    let dz = 0.255;
    let mut ring_c = [[0.0; 3]; 6];
    for (i, pos) in ring_c.iter_mut().enumerate() {
        let ang = (i as f64) * PI / 3.0;
        let z = if i % 2 == 0 { dz } else { -dz };
        *pos = [r_ring * ang.cos(), r_ring * ang.sin(), z];
    }

    // Idealized axial (+z on even carbons, -z on odd carbons) and equatorial unit vectors
    // tilted ~19.5° out of the mean plane to match sp³ tetrahedral chair geometry.
    let eq_tilt = 19.5_f64.to_radians();
    let dir_ax =
        |i: usize| -> [f64; 3] { [0.0, 0.0, if i.is_multiple_of(2) { 1.0 } else { -1.0 }] };
    let dir_eq = |i: usize| -> [f64; 3] {
        let ang = (i as f64) * PI / 3.0;
        let z_sign = if i.is_multiple_of(2) { -1.0 } else { 1.0 };
        [
            eq_tilt.cos() * ang.cos(),
            eq_tilt.cos() * ang.sin(),
            z_sign * eq_tilt.sin(),
        ]
    };
    let place = |origin: [f64; 3], dir: [f64; 3], len: f64| -> [f64; 3] {
        [
            origin[0] + len * dir[0],
            origin[1] + len * dir[1],
            origin[2] + len * dir[2],
        ]
    };

    let oh_pos = if oh_axial {
        place(ring_c[0], dir_ax(0), 1.43)
    } else {
        place(ring_c[0], dir_eq(0), 1.43)
    };
    let h1_pos = if oh_axial {
        place(ring_c[0], dir_eq(0), 1.09)
    } else {
        place(ring_c[0], dir_ax(0), 1.09)
    };
    let me_pos = if me_axial {
        place(ring_c[3], dir_ax(3), 1.54)
    } else {
        place(ring_c[3], dir_eq(3), 1.54)
    };
    let h4_pos = if me_axial {
        place(ring_c[3], dir_eq(3), 1.09)
    } else {
        place(ring_c[3], dir_ax(3), 1.09)
    };

    let mut atoms = Vec::with_capacity(18);
    for (i, &c) in ring_c.iter().enumerate() {
        atoms.push(Atom3D::new("C", c, i));
    }
    atoms.push(Atom3D::new("O", oh_pos, 6));
    atoms.push(Atom3D::new("C", me_pos, 7));
    atoms.push(Atom3D::new("H", h1_pos, 8));
    atoms.push(Atom3D::new("H", h4_pos, 9));
    for (slot, c_idx) in [1usize, 2, 4, 5].into_iter().enumerate() {
        let base_idx = 10 + 2 * slot;
        atoms.push(Atom3D::new(
            "H",
            place(ring_c[c_idx], dir_ax(c_idx), 1.09),
            base_idx,
        ));
        atoms.push(Atom3D::new(
            "H",
            place(ring_c[c_idx], dir_eq(c_idx), 1.09),
            base_idx + 1,
        ));
    }

    let mut bonds = vec![
        Bond3D::new(0, 1, 1),
        Bond3D::new(1, 2, 1),
        Bond3D::new(2, 3, 1),
        Bond3D::new(3, 4, 1),
        Bond3D::new(4, 5, 1),
        Bond3D::new(5, 0, 1),
        Bond3D::new(0, 6, 1),
        Bond3D::new(3, 7, 1),
        Bond3D::new(0, 8, 1),
        Bond3D::new(3, 9, 1),
    ];
    for (slot, c_idx) in [1usize, 2, 4, 5].into_iter().enumerate() {
        let base_idx = 10 + 2 * slot;
        bonds.push(Bond3D::new(c_idx, base_idx, 1));
        bonds.push(Bond3D::new(c_idx, base_idx + 1, 1));
    }

    // Add an anisotropic C–O dipole proxy anchored at C1–O so the chair stereochemistry also
    // differentiates H2/H6 axial vs equatorial shifts via through-space anisotropy.
    let oh_axis = [
        oh_pos[0] - ring_c[0][0],
        oh_pos[1] - ring_c[0][1],
        oh_pos[2] - ring_c[0][2],
    ];
    let oh_aniso = AnisotropicGroup3D::new(
        AnisotropicGroupKind::Custom,
        oh_pos,
        oh_axis,
        14.0,
        vec![0, 6],
    )
    .expect("valid C-O anisotropy group");

    Conformer3D {
        id: format!("oh_ax_{oh_axial}_me_ax_{me_axial}"),
        energy_kcal_mol: 0.0,
        atoms,
        bonds,
        aromatic_rings: Vec::new(),
        anisotropic_groups: vec![oh_aniso],
    }
}

#[test]
fn boltzmann_exact_ratio_and_extreme_stability() {
    // At 298.15 K, RT ln(10) = 1.36426... kcal/mol -> 10:1 population ratio.
    let w = compute_boltzmann_weights(&[0.0, 1.364], DEFAULT_TEMPERATURE_K)
        .expect("valid Boltzmann weights");
    assert_eq!(w.len(), 2);
    let ratio = w[0] / w[1];
    assert!(
        (ratio - 10.0).abs() < 0.05,
        "expected ~10:1 ratio at ΔG=1.364 kcal/mol, got {ratio}"
    );
    let sum: f64 = w.iter().sum();
    assert!((sum - 1.0).abs() <= 1e-12, "sum={sum}");

    // Extreme positive and negative energy offsets must not overflow or underflow.
    let hi = compute_boltzmann_weights(&[1.0e6, 1.0e6 + 1.364, 1.0e6 + 50.0], 298.15)
        .expect("stable at +1e6");
    let lo = compute_boltzmann_weights(&[-1.0e6, -1.0e6 + 1.364, -1.0e6 + 50.0], 298.15)
        .expect("stable at -1e6");
    for weights in [&hi, &lo] {
        let s: f64 = weights.iter().sum();
        assert!((s - 1.0).abs() <= 1e-12, "sum={s}");
        assert!(weights.iter().all(|&x| x >= 0.0 && x.is_finite()));
        assert!((weights[0] / weights[1] - 10.0).abs() < 0.05);
        assert!(weights[2] < 1e-15);
    }

    // Degenerate huge separation should still produce exact normalized [1.0, 0.0].
    let sep = compute_boltzmann_weights(&[-1.0e6, 1.0e6], 298.15).expect("extreme separation");
    assert!((sep[0] - 1.0).abs() <= 1e-12);
    assert_eq!(sep[1], 0.0);
}

#[test]
fn boltzmann_rejects_invalid_inputs() {
    assert!(matches!(
        compute_boltzmann_weights(&[], 298.15),
        Err(ConformerShiftError::EmptyInput(_))
    ));
    assert!(matches!(
        compute_boltzmann_weights(&[0.0, 1.0], 0.0),
        Err(ConformerShiftError::InvalidTemperature(_))
    ));
    assert!(matches!(
        compute_boltzmann_weights(&[0.0, 1.0], -50.0),
        Err(ConformerShiftError::InvalidTemperature(_))
    ));
    assert!(matches!(
        compute_boltzmann_weights(&[0.0, 1.0], f64::NAN),
        Err(ConformerShiftError::InvalidTemperature(_))
    ));
    assert!(matches!(
        compute_boltzmann_weights(&[0.0, f64::INFINITY], 298.15),
        Err(ConformerShiftError::NonFiniteValue(_))
    ));
    assert!(matches!(
        compute_boltzmann_weights(&[f64::NAN, 1.0], 298.15),
        Err(ConformerShiftError::NonFiniteValue(_))
    ));
}

#[test]
fn haigh_mallion_ring_current_sign_winding_and_decay() {
    let ring = regular_benzene_ring(1.0, vec![0, 1, 2, 3, 4, 5]);
    let mut flipped_ring = ring.clone();
    flipped_ring.normal = [0.0, 0.0, -1.0];

    let above = haigh_mallion_ring_current_ppm(&ring, [0.0, 0.0, 3.0], 12.0).expect("above");
    let below = haigh_mallion_ring_current_ppm(&ring, [0.0, 0.0, -3.0], 12.0).expect("below");
    let flipped =
        haigh_mallion_ring_current_ppm(&flipped_ring, [0.0, 0.0, 3.0], 12.0).expect("flipped");
    let eq_plane = haigh_mallion_ring_current_ppm(&ring, [3.0, 0.0, 0.0], 12.0).expect("in-plane");

    assert!(
        above < -0.5,
        "axial proton above ring must be shielded: {above}"
    );
    assert!((above - below).abs() < 1e-12, "above/below symmetry broken");
    assert!(
        (above - flipped).abs() < 1e-12,
        "flipped normal must preserve shielding sign"
    );
    assert!(
        eq_plane > 0.2,
        "in-plane external proton must be deshielded: {eq_plane}"
    );

    // Monotonic 1/r³ decay along the ring axis.
    let mut prev_abs = f64::INFINITY;
    for r in [2.5_f64, 3.5, 5.0, 7.5, 10.0] {
        let rc = haigh_mallion_ring_current_ppm(&ring, [0.0, 0.0, r], 12.0).expect("decay");
        assert!(rc < 0.0);
        assert!(
            rc.abs() < prev_abs,
            "ring current did not decay monotonically at r={r}"
        );
        prev_abs = rc.abs();
    }

    // Outside cutoff -> exact zero.
    let far =
        haigh_mallion_ring_current_ppm(&ring, [0.0, 0.0, 15.0], 12.0).expect("outside cutoff");
    assert_eq!(far, 0.0);
}

#[test]
fn mcconnell_carbonyl_and_alkyne_magic_angle_reversal() {
    let co = AnisotropicGroup3D::carbonyl_from_atoms(
        [0.0, 0.0, 0.0],
        [1.22, 0.0, 0.0],
        [-0.75, 1.30, 0.0],
        vec![0, 1],
    )
    .expect("valid carbonyl");
    assert!((co.delta_chi_ppm_a3 - DEFAULT_CARBONYL_ANISO_PPM_A3).abs() < 1e-12);

    let cc = AnisotropicGroup3D::alkyne_from_atoms([-0.60, 0.0, 0.0], [0.60, 0.0, 0.0], vec![0, 1])
        .expect("valid alkyne");
    assert!((cc.delta_chi_ppm_a3 - DEFAULT_ALKYNE_ANISO_PPM_A3).abs() < 1e-12);

    let magic_rad = (1.0_f64 / 3.0_f64.sqrt()).acos();
    let r = 3.0_f64;

    // Carbonyl: axis is ±z (normal to xy sp² plane).
    let co_small = mcconnell_anisotropy_ppm(
        &co,
        [
            co.center[0] + r * (30.0_f64.to_radians()).sin(),
            co.center[1],
            co.center[2] + r * (30.0_f64.to_radians()).cos(),
        ],
        10.0,
    )
    .expect("co 30 deg");
    let co_magic = mcconnell_anisotropy_ppm(
        &co,
        [
            co.center[0] + r * magic_rad.sin(),
            co.center[1],
            co.center[2] + r * magic_rad.cos(),
        ],
        10.0,
    )
    .expect("co magic angle");
    let co_large = mcconnell_anisotropy_ppm(
        &co,
        [
            co.center[0] + r * (75.0_f64.to_radians()).sin(),
            co.center[1],
            co.center[2] + r * (75.0_f64.to_radians()).cos(),
        ],
        10.0,
    )
    .expect("co 75 deg");

    assert!(co_small < 0.0, "carbonyl θ<54.7° must shield: {co_small}");
    assert!(
        co_magic.abs() < 1e-12,
        "carbonyl must vanish at magic angle: {co_magic}"
    );
    assert!(co_large > 0.0, "carbonyl θ>54.7° must deshield: {co_large}");

    // Alkyne: axis is +x (along C≡C triple bond).
    let cc_axial = mcconnell_anisotropy_ppm(&cc, [r, 0.0, 0.0], 10.0).expect("cc 0 deg");
    let cc_magic =
        mcconnell_anisotropy_ppm(&cc, [r * magic_rad.cos(), r * magic_rad.sin(), 0.0], 10.0)
            .expect("cc magic angle");
    let cc_eq = mcconnell_anisotropy_ppm(&cc, [0.0, r, 0.0], 10.0).expect("cc 90 deg");

    assert!(
        cc_axial < 0.0,
        "alkyne axial H must be shielded: {cc_axial}"
    );
    assert!(
        cc_magic.abs() < 1e-12,
        "alkyne must vanish at magic angle: {cc_magic}"
    );
    assert!(
        cc_eq > 0.0,
        "alkyne perpendicular H must be deshielded: {cc_eq}"
    );
    assert!((cc_axial / cc_eq + 2.0).abs() < 1e-12);
}

#[test]
fn karplus_altona_and_gamma_gauche_physics() {
    let j0 = karplus_3j_hh_hz(0.0).expect("j0");
    let j60 = karplus_3j_hh_hz(60.0).expect("j60");
    let j90 = karplus_3j_hh_hz(90.0).expect("j90");
    let j180 = karplus_3j_hh_hz(180.0).expect("j180");

    assert!(j180 > j0, "expected J(180°) > J(0°): {j180} vs {j0}");
    assert!(j0 > j60, "expected J(0°) > J(60°): {j0} vs {j60}");
    assert!(j60 > j90, "expected J(60°) > J(90°): {j60} vs {j90}");
    assert!(j90 > 0.0);

    // Haasnoot–de Leeuw–Altona with electronegative substituents (e.g., O, C) preserves anti > syn > orthogonal.
    let subs = [
        VicinalSubstituent::new(huggins_delta_chi("O"), 1.0).expect("O sub"),
        VicinalSubstituent::new(huggins_delta_chi("C"), -1.0).expect("C sub"),
    ];
    let ha0 = haasnoot_altona_3j_hh_hz(0.0, &subs).expect("ha0");
    let ha90 = haasnoot_altona_3j_hh_hz(90.0, &subs).expect("ha90");
    let ha180 = haasnoot_altona_3j_hh_hz(180.0, &subs).expect("ha180");
    assert!(ha180 > ha0 && ha0 > ha90);
    assert!(ha90 >= 0.0);

    // Exact IUPAC dihedral calculation check.
    let d_cis = compute_dihedral_deg(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    )
    .expect("cis");
    let d_trans = compute_dihedral_deg(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    )
    .expect("trans");
    let d_gauche = compute_dihedral_deg(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 1.0, 3.0_f64.sqrt() / 2.0],
    )
    .expect("gauche");
    assert!(d_cis.abs() < 1e-9);
    assert!((d_trans.abs() - 180.0).abs() < 1e-9);
    assert!((d_gauche.abs() - 60.0).abs() < 1e-9);

    // Grant–Cheney H···H steric shielding: strongly upfield at 2.2 Å, weaker at 2.5 Å, zero past cutoff.
    let g22 = grant_cheney_hh_steric_delta_ppm(2.2, 1.0).expect("g22");
    let g25 = grant_cheney_hh_steric_delta_ppm(2.5, 1.0).expect("g25");
    let g_far =
        grant_cheney_hh_steric_delta_ppm(GRANT_CHENEY_CUTOFF_ANGSTROM + 0.1, 1.0).expect("g_far");
    assert!(
        g22 < -4.0 && g22 > -6.0,
        "expected ~-4.7 ppm at 2.2 Å, got {g22}"
    );
    assert!(
        g25 < 0.0 && g25 > g22,
        "expected monotonic attenuation: {g25} vs {g22}"
    );
    assert_eq!(g_far, 0.0);

    // Dihedral γ-gauche: upfield at ±60°, zero at 180°.
    let gg_gauche =
        gamma_gauche_dihedral_delta_ppm(60.0, DEFAULT_GAMMA_GAUCHE_AMPLITUDE_PPM).expect("gauche");
    let gg_anti =
        gamma_gauche_dihedral_delta_ppm(180.0, DEFAULT_GAMMA_GAUCHE_AMPLITUDE_PPM).expect("anti");
    assert!((gg_gauche - (-4.05)).abs() < 1e-12);
    assert!(gg_anti.abs() < 1e-12);
}

#[test]
fn noe_r_minus_6_dominated_by_closer_minor_conformer() {
    let kt_ln_9 = 298.15 * 1.987_204_258_640_83e-3 * 9.0_f64.ln();
    // Major conformer (90%): H–H = 5.0 Å; Minor conformer (10%): H–H = 2.0 Å.
    let c_major = Conformer3D {
        id: "major_far".to_string(),
        energy_kcal_mol: 0.0,
        atoms: vec![
            Atom3D::new("H", [0.0, 0.0, 0.0], 0),
            Atom3D::new("H", [5.0, 0.0, 0.0], 1),
            Atom3D::new("H", [20.0, 0.0, 0.0], 2), // always outside cutoff
        ],
        bonds: Vec::new(),
        aromatic_rings: Vec::new(),
        anisotropic_groups: Vec::new(),
    };
    let c_minor = Conformer3D {
        id: "minor_close".to_string(),
        energy_kcal_mol: kt_ln_9,
        atoms: vec![
            Atom3D::new("H", [0.0, 0.0, 0.0], 0),
            Atom3D::new("H", [2.0, 0.0, 0.0], 1),
            Atom3D::new("H", [20.0, 0.0, 0.0], 2),
        ],
        bonds: Vec::new(),
        aromatic_rings: Vec::new(),
        anisotropic_groups: Vec::new(),
    };
    let ens = ConformerEnsemble::new(vec![c_major, c_minor]);
    let contacts = compute_ensemble_noe_contacts(&ens, DEFAULT_TEMPERATURE_K, 5.0).expect("noe");
    assert_eq!(contacts.len(), 1);
    let c = &contacts[0];
    assert_eq!((c.atom_i, c.atom_j), (0, 1));
    let expected_inv_r6 = 0.9 * 5.0_f64.powi(-6) + 0.1 * 2.0_f64.powi(-6);
    let expected_r_eff = expected_inv_r6.powf(-1.0 / 6.0);
    assert!((c.r_eff_angstrom - expected_r_eff).abs() < 1e-6);
    assert!(
        c.r_eff_angstrom < 3.0 && c.linear_mean_distance_angstrom > 4.6,
        "r_eff={} must be heavily dominated by minor conformer (linear_mean={})",
        c.r_eff_angstrom,
        c.linear_mean_distance_angstrom
    );
    assert_eq!(c.strength, NoeStrength::Medium);
    assert!((c.min_distance_angstrom - 2.0).abs() < 1e-12);
}

#[test]
fn dp4_and_dp4_plus_separate_identical_2d_stereoisomers() {
    // Compare cis-4-methylcyclohexanol vs trans-4-methylcyclohexanol: identical 2D connectivity
    // graph and identical 2D base shifts; 3D chair physics alone separates the diastereomers.
    let trans_conf = build_4_methylcyclohexanol_chair(false, false); // diequatorial (favored)
    let cis_conf = build_4_methylcyclohexanol_chair(false, true); // 1-OH eq, 4-Me ax
    let cis_flip = Conformer3D {
        energy_kcal_mol: 0.45, // minor ring-flipped chair (1-OH ax, 4-Me eq)
        ..build_4_methylcyclohexanol_chair(true, false)
    };
    assert_eq!(trans_conf.atoms.len(), cis_conf.atoms.len());
    assert_eq!(trans_conf.bonds.len(), cis_conf.bonds.len());

    // Shared 2D base shifts for all 18 atoms (C1..C6, O, C7(Me), H1, H4, 8 ring H).
    let base_shifts = vec![
        71.0, 35.0, 31.0, 32.0, 31.0, 35.0, // C1..C6
        0.0,  // O (unused in DP4)
        22.0, // C7 (Me)
        3.55, 1.40, // H1, H4
        1.25, 1.85, 1.10, 1.65, 1.10, 1.65, 1.25, 1.85, // H2/H3/H5/H6 ax/eq
    ];
    let config = EnsembleShiftConfig {
        gamma_gauche_mode: GammaGaucheMode::DihedralOnly,
        ring_current_cutoff_angstrom: DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM,
        ..EnsembleShiftConfig::default()
    };

    let trans_pred = predict_conformer_ensemble_shifts(
        &ConformerEnsemble::new(vec![trans_conf]),
        &base_shifts,
        &config,
        None,
    )
    .expect("trans prediction");
    let cis_pred = predict_conformer_ensemble_shifts(
        &ConformerEnsemble::new(vec![cis_conf, cis_flip]),
        &base_shifts,
        &config,
        None,
    )
    .expect("cis prediction");

    // Extract aligned 1H (atom indices 8..18) and 13C (atom indices 0..6 and 7) vectors.
    let c_idx = [0usize, 1, 2, 3, 4, 5, 7];
    let h_idx = [8usize, 9, 10, 11, 12, 13, 14, 15, 16, 17];

    let trans_c: Vec<f64> = c_idx
        .iter()
        .map(|&i| trans_pred.atom_shifts[i].mean_shift_ppm)
        .collect();
    let trans_h: Vec<f64> = h_idx
        .iter()
        .map(|&i| trans_pred.atom_shifts[i].mean_shift_ppm)
        .collect();
    let cis_c: Vec<f64> = c_idx
        .iter()
        .map(|&i| cis_pred.atom_shifts[i].mean_shift_ppm)
        .collect();
    let cis_h: Vec<f64> = h_idx
        .iter()
        .map(|&i| cis_pred.atom_shifts[i].mean_shift_ppm)
        .collect();

    // Confirm γ-gauche produces measurable upfield 13C shielding on cis vs trans.
    let cis_c2_gg = cis_pred.atom_shifts[1].mean_gamma_gauche_ppm;
    let trans_c2_gg = trans_pred.atom_shifts[1].mean_gamma_gauche_ppm;
    assert!(
        cis_c2_gg < trans_c2_gg - 1.5,
        "expected γ-gauche upfield shielding on cis C2 ({cis_c2_gg}) vs trans C2 ({trans_c2_gg})"
    );
    assert!(trans_pred
        .atom_shifts
        .iter()
        .all(|s| s.shift_source == ShiftSource::Ensemble && s.epistemic_sigma_ppm > 0.0));

    // Confirm conformer variance is positive on the two-conformer cis ensemble.
    assert!(cis_pred.atom_shifts[1].conformer_variance_ppm2 > 0.0);
    assert_eq!(trans_pred.atom_shifts[1].conformer_variance_ppm2, 0.0);

    // Synthesize experimental shifts from the true `cis` stereoisomer with realistic noise.
    let exp_h_noise = [
        0.02, -0.01, 0.03, -0.02, 0.01, -0.01, 0.02, 0.00, -0.03, 0.01,
    ];
    let exp_c_noise = [0.25, -0.30, 0.15, -0.10, 0.20, -0.25, 0.10];
    let exp_h: Vec<f64> = cis_h.iter().zip(exp_h_noise).map(|(s, n)| s + n).collect();
    let exp_c: Vec<f64> = cis_c.iter().zip(exp_c_noise).map(|(s, n)| s + n).collect();

    let candidates = vec![
        Dp4Candidate::new("trans", trans_h, trans_c),
        Dp4Candidate::new("cis", cis_h, cis_c),
    ];

    let dp4 = compute_dp4_probabilities(&candidates, &exp_h, &exp_c, &Dp4Config::dp4())
        .expect("DP4 result");
    assert_eq!(dp4.mode, Dp4Mode::Dp4);
    assert_eq!(dp4.best_candidate_index, 1);
    assert!(
        dp4.probabilities[1] >= 0.90,
        "DP4 must assign cis >= 0.90, got {:?}",
        dp4.probabilities
    );
    assert!((dp4.probabilities.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    assert!(dp4.unscaled_probabilities.is_none());

    let dp4p = compute_dp4_probabilities(&candidates, &exp_h, &exp_c, &Dp4Config::dp4_plus())
        .expect("DP4+ result");
    assert_eq!(dp4p.mode, Dp4Mode::Dp4Plus);
    assert_eq!(dp4p.best_candidate_index, 1);
    assert!(
        dp4p.probabilities[1] >= 0.90,
        "DP4+ must assign cis >= 0.90, got {:?}",
        dp4p.probabilities
    );
    assert!((dp4p.probabilities.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    assert!(dp4p.scaled_probabilities.is_some());
    assert!(dp4p.unscaled_probabilities.is_some());
}

#[test]
fn dp4_single_nucleus_extreme_outliers_and_invalid_inputs() {
    let c0 = Dp4Candidate::new("a", vec![1.0, 2.0, 3.0], vec![10.0, 20.0, 30.0]);
    let c1 = Dp4Candidate::new("b", vec![1.0, 2.0, 1003.0], vec![10.0, 20.0, 1030.0]);

    // Extreme outlier stays finite and strictly normalized.
    let res = compute_dp4_probabilities(
        &[c0.clone(), c1.clone()],
        &[1.0, 2.0, 3.0],
        &[10.0, 20.0, 30.0],
        &Dp4Config::dp4_plus(),
    )
    .expect("extreme outlier");
    assert_eq!(res.best_candidate_index, 0);
    assert!(res.probabilities[0] > 0.999);
    assert!((res.probabilities.iter().sum::<f64>() - 1.0).abs() <= 1e-12);

    // H-only mode succeeds.
    let h_only = compute_dp4_probabilities(
        &[c0.clone(), c1.clone()],
        &[1.0, 2.0, 3.0],
        &[],
        &Dp4Config::dp4(),
    )
    .expect("H-only DP4");
    assert!(h_only.h1_probabilities.is_some());
    assert!(h_only.c13_probabilities.is_none());

    // Error paths.
    assert!(matches!(
        compute_dp4_probabilities(&[], &[1.0], &[10.0], &Dp4Config::dp4()),
        Err(ConformerShiftError::EmptyInput(_))
    ));
    assert!(matches!(
        compute_dp4_probabilities(std::slice::from_ref(&c0), &[], &[], &Dp4Config::dp4()),
        Err(ConformerShiftError::EmptyInput(_))
    ));
    assert!(matches!(
        compute_dp4_probabilities(
            std::slice::from_ref(&c0),
            &[f64::NAN, 2.0, 3.0],
            &[],
            &Dp4Config::dp4()
        ),
        Err(ConformerShiftError::NonFiniteValue(_))
    ));
    assert!(matches!(
        compute_dp4_probabilities(
            std::slice::from_ref(&c0),
            &[1.0, 2.0],
            &[],
            &Dp4Config::dp4()
        ),
        Err(ConformerShiftError::MismatchedLength { .. })
    ));
    let mut nan_cand = c0.clone();
    nan_cand.c13_shifts_ppm[1] = f64::INFINITY;
    assert!(matches!(
        compute_dp4_probabilities(
            &[nan_cand],
            &[1.0, 2.0, 3.0],
            &[10.0, 20.0, 30.0],
            &Dp4Config::dp4()
        ),
        Err(ConformerShiftError::NonFiniteValue(_))
    ));
}

struct MockConformerPlugin {
    id: String,
    trained: bool,
    manifest: ConformerPluginManifest,
    residuals: Vec<f64>,
}

impl ConformerShiftPlugin for MockConformerPlugin {
    fn plugin_id(&self) -> &str {
        &self.id
    }

    fn weights_trained(&self) -> bool {
        self.trained
    }

    fn manifest(&self) -> Option<&ConformerPluginManifest> {
        Some(&self.manifest)
    }

    fn predict_conformer_residuals(
        &self,
        _conformer: &Conformer3D,
    ) -> Result<Vec<f64>, ConformerShiftError> {
        Ok(self.residuals.clone())
    }
}

#[test]
fn lazy_conformer_plugin_fail_closed_and_verified_roundtrip() {
    let conf = Conformer3D {
        id: "c0".to_string(),
        energy_kcal_mol: 0.0,
        atoms: vec![
            Atom3D::new("C", [0.0, 0.0, 0.0], 0),
            Atom3D::new("H", [1.09, 0.0, 0.0], 1),
        ],
        bonds: vec![Bond3D::new(0, 1, 1)],
        aromatic_rings: Vec::new(),
        anisotropic_groups: Vec::new(),
    };
    let ens = ConformerEnsemble::new(vec![conf.clone()]);

    // Unloaded handle fails closed.
    let mut handle = LazyConformerPluginHandle::new("mock-3d-plugin");
    assert!(!handle.is_loaded());
    assert!(matches!(
        handle.predict_conformer_residuals(&conf),
        Err(ConformerShiftError::PluginUnavailable(_))
    ));
    assert!(matches!(
        predict_conformer_ensemble_shifts(
            &ens,
            &[20.0, 1.0],
            &EnsembleShiftConfig::default(),
            Some(&handle)
        ),
        Err(ConformerShiftError::PluginUnavailable(_))
    ));

    // Manifest validation rejects untrained weights and malformed metadata.
    let untrained_manifest = ConformerPluginManifest {
        format_version: CONFORMER_PLUGIN_FORMAT_V1.to_string(),
        plugin_id: "mock-3d-plugin".to_string(),
        architecture: "equivariant-gnn".to_string(),
        weights_trained: false,
        license: "MIT".to_string(),
        provenance: "synthetic unit test".to_string(),
    };
    let untrained_bytes = serde_json::to_vec(&untrained_manifest).expect("serialize");
    assert!(matches!(
        parse_conformer_plugin_manifest(&untrained_bytes, true),
        Err(ConformerShiftError::LazyModel(
            LazyModelError::UntrainedWeights(_)
        ))
    ));

    // SHA-256 mismatch fails closed via LazyModelRegistry.
    let mut registry = LazyModelRegistry::new();
    let payload = serde_json::to_vec(&ConformerPluginManifest {
        weights_trained: true,
        ..untrained_manifest.clone()
    })
    .expect("serialize trained manifest");
    let bad_spec = conformer_plugin_lazy_spec(
        "mock-3d-plugin",
        LazyModelKind::LegolasBackbone,
        "mock_plugin.json",
        "0".repeat(64),
        "MIT",
        "https://example.invalid/mock_plugin.json",
    );
    registry.register(bad_spec);
    assert!(matches!(
        handle.load_from_bytes(&mut registry, payload.clone(), |_| {
            Ok(Box::new(MockConformerPlugin {
                id: "mock-3d-plugin".to_string(),
                trained: true,
                manifest: ConformerPluginManifest {
                    weights_trained: true,
                    ..untrained_manifest.clone()
                },
                residuals: vec![0.5, -0.25],
            }))
        }),
        Err(ConformerShiftError::LazyModel(
            LazyModelError::Sha256Mismatch { .. }
        ))
    ));

    // Valid SHA-256 but untrained plugin flag still fails closed.
    let valid_sha = sha256_hex(&payload);
    let good_spec = conformer_plugin_lazy_spec(
        "mock-3d-plugin",
        LazyModelKind::LegolasBackbone,
        "mock_plugin.json",
        valid_sha,
        "MIT",
        "https://example.invalid/mock_plugin.json",
    );
    registry.register(good_spec);
    assert!(matches!(
        handle.load_from_bytes(&mut registry, payload.clone(), |_| {
            Ok(Box::new(MockConformerPlugin {
                id: "mock-3d-plugin".to_string(),
                trained: false,
                manifest: untrained_manifest.clone(),
                residuals: vec![0.5, -0.25],
            }))
        }),
        Err(ConformerShiftError::LazyModel(
            LazyModelError::UntrainedWeights(_)
        ))
    ));
    assert!(!handle.is_loaded());

    // Verified trained plugin loads and shifts mean_shift_ppm with ShiftSource::Gnn provenance.
    let trained_manifest = ConformerPluginManifest {
        weights_trained: true,
        ..untrained_manifest
    };
    handle
        .load_from_bytes(&mut registry, payload.clone(), |bytes| {
            let parsed = parse_conformer_plugin_manifest(bytes, true)?;
            Ok(Box::new(MockConformerPlugin {
                id: parsed.plugin_id.clone(),
                trained: true,
                manifest: parsed,
                residuals: vec![0.5, -0.25],
            }))
        })
        .expect("verified trained plugin loads");
    assert!(handle.is_loaded());

    let pred = predict_conformer_ensemble_shifts(
        &ens,
        &[20.0, 1.0],
        &EnsembleShiftConfig::default(),
        Some(&handle),
    )
    .expect("ensemble prediction with plugin");
    assert_eq!(pred.plugin_id.as_deref(), Some("mock-3d-plugin"));
    assert_eq!(pred.atom_shifts[0].shift_source, ShiftSource::Gnn);
    assert!((pred.atom_shifts[0].mean_shift_ppm - 20.5).abs() < 1e-12);
    assert!((pred.atom_shifts[1].mean_shift_ppm - 0.75).abs() < 1e-12);

    // Wrong residual length and NaN residuals fail closed.
    let mut bad_len_handle = LazyConformerPluginHandle::new("mock-3d-plugin");
    bad_len_handle
        .load_from_bytes(&mut registry, payload.clone(), |_| {
            Ok(Box::new(MockConformerPlugin {
                id: "bad-len".to_string(),
                trained: true,
                manifest: trained_manifest.clone(),
                residuals: vec![0.1],
            }))
        })
        .expect("load bad-len");
    assert!(matches!(
        bad_len_handle.predict_conformer_residuals(&conf),
        Err(ConformerShiftError::PluginInvalidOutput(_))
    ));

    let mut nan_handle = LazyConformerPluginHandle::new("mock-3d-plugin");
    nan_handle
        .load_from_bytes(&mut registry, payload, |_| {
            Ok(Box::new(MockConformerPlugin {
                id: "nan-plugin".to_string(),
                trained: true,
                manifest: trained_manifest,
                residuals: vec![0.1, f64::NAN],
            }))
        })
        .expect("load nan-plugin");
    assert!(matches!(
        nan_handle.predict_conformer_residuals(&conf),
        Err(ConformerShiftError::PluginInvalidOutput(_))
    ));
}

#[test]
fn explicit_hh_gamma_gauche_mode_and_self_exclusions() {
    // 3-bond butane-like fragment with close H···H contact (2.25 Å) aligned with C–H.
    let conf = Conformer3D {
        id: "gauche_butane".to_string(),
        energy_kcal_mol: 0.0,
        atoms: vec![
            Atom3D::new("C", [0.0, 0.0, 0.0], 0),   // C1
            Atom3D::new("C", [1.54, 0.0, 0.0], 1),  // C2
            Atom3D::new("C", [2.05, 1.45, 0.0], 2), // C3
            Atom3D::new("C", [0.95, 2.50, 0.0], 3), // C4
            Atom3D::new("H", [0.0, 1.09, 0.0], 4),  // H on C1 pointing toward H on C4
            Atom3D::new("H", [0.0, 3.30, 0.0], 5),  // H on C4 at r_HH = 2.21 Å from H4
        ],
        bonds: vec![
            Bond3D::new(0, 1, 1),
            Bond3D::new(1, 2, 1),
            Bond3D::new(2, 3, 1),
            Bond3D::new(0, 4, 1),
            Bond3D::new(3, 5, 1),
        ],
        aromatic_rings: vec![regular_benzene_ring(1.0, vec![0, 1, 2])],
        anisotropic_groups: vec![AnisotropicGroup3D::new(
            AnisotropicGroupKind::Custom,
            [0.0, 0.0, 2.5],
            [0.0, 0.0, 1.0],
            10.0,
            vec![0],
        )
        .expect("valid group")],
    };

    let gg = conformer_gamma_gauche_c13_deltas(&conf, GammaGaucheMode::ExplicitHhOnly, 5.4)
        .expect("explicit H···H gamma-gauche");
    assert!(
        gg[0] < -3.0,
        "C1 should experience upfield steric γ-gauche shift: {}",
        gg[0]
    );
    assert!(gg[3] <= 0.0);

    // Self-ring and self-anisotropy exclusion on atom 0.
    let ens = ConformerEnsemble::new(vec![conf]);
    let pred = predict_conformer_ensemble_shifts(
        &ens,
        &[13.0, 25.0, 25.0, 13.0, 0.9, 0.9],
        &EnsembleShiftConfig::default(),
        None,
    )
    .expect("predict with exclusions");
    assert_eq!(pred.atom_shifts[0].mean_ring_current_ppm, 0.0);
    assert_eq!(pred.atom_shifts[0].mean_anisotropy_ppm, 0.0);
}

#[test]
fn grant_cheney_cutoff_taper_is_continuous_and_monotonic() {
    // Continuity across the cutoff boundary r = 3.2000 Å (eliminates the old 0.3262 ppm jump).
    let d_before = grant_cheney_hh_steric_delta_ppm(3.1999, 1.0).expect("just below cutoff");
    let d_at =
        grant_cheney_hh_steric_delta_ppm(GRANT_CHENEY_CUTOFF_ANGSTROM, 1.0).expect("at cutoff");
    let d_after = grant_cheney_hh_steric_delta_ppm(3.2001, 1.0).expect("just above cutoff");
    assert_eq!(d_at, 0.0);
    assert_eq!(d_after, 0.0);
    assert!(
        (d_before - d_at).abs() < 1e-3,
        "expected smooth cutoff transition < 1e-3 ppm, got d(3.1999)={d_before}, d(3.2000)={d_at}"
    );
    assert!(d_before <= 0.0);

    // Continuity across the taper onset r = 2.8000 Å.
    let d_on_before =
        grant_cheney_hh_steric_delta_ppm(GRANT_CHENEY_SWITCH_START_ANGSTROM - 1e-4, 1.0)
            .expect("just below switch start");
    let d_on = grant_cheney_hh_steric_delta_ppm(GRANT_CHENEY_SWITCH_START_ANGSTROM, 1.0)
        .expect("at switch start");
    let d_on_after =
        grant_cheney_hh_steric_delta_ppm(GRANT_CHENEY_SWITCH_START_ANGSTROM + 1e-4, 1.0)
            .expect("just above switch start");
    assert!((d_on - d_on_before).abs() < 1e-3);
    assert!((d_on_after - d_on).abs() < 1e-3);

    // Strictly monotonic attenuation (increasing from negative toward 0.0) across [2.80, 3.20] Å.
    let mut prev = grant_cheney_hh_steric_delta_ppm(2.20, 1.0).expect("r=2.20");
    assert!(
        prev < -4.0,
        "close-contact shielding must stay strongly negative: {prev}"
    );
    for step in 1..=80 {
        let r = 2.80 + (step as f64) * 0.005;
        let cur = grant_cheney_hh_steric_delta_ppm(r, 1.0).expect("taper step");
        assert!(
            cur > prev && cur <= 0.0,
            "expected monotonic increase toward 0.0 at r={r}: cur={cur}, prev={prev}"
        );
        prev = cur;
    }
    assert_eq!(prev, 0.0);
}

#[test]
fn benzene_self_bonded_aromatic_h_excluded_from_ring_current() {
    let radius = 1.397;
    let ring_c_coords: Vec<[f64; 3]> = (0..6)
        .map(|k| {
            let theta = (k as f64) * PI / 3.0;
            [radius * theta.cos(), radius * theta.sin(), 0.0]
        })
        .collect();
    let ring = AromaticRing3D::from_vertices(ring_c_coords.clone(), 1.0, vec![0, 1, 2, 3, 4, 5])
        .expect("valid benzene ring");

    let mut atoms: Vec<Atom3D> = ring_c_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| Atom3D::new("C", c, i))
        .collect();
    let mut bonds: Vec<Bond3D> = (0..6)
        .map(|k| Bond3D::aromatic(k, (k + 1) % 6, 2))
        .collect();

    // Attached aromatic H on C0 at r = 2.47 Å in-plane (bonded to ring carbon 0).
    let attached_h_pos = [2.47, 0.0, 0.0];
    atoms.push(Atom3D::new("H", attached_h_pos, 6));
    bonds.push(Bond3D::new(0, 6, 1));

    // Unbonded probe H at the exact same in-plane position (not bonded to the ring).
    atoms.push(Atom3D::new("H", attached_h_pos, 7));

    // Unbonded probe H directly above the ring center (classic Haigh–Mallion shielding).
    atoms.push(Atom3D::new("H", [0.0, 0.0, 3.0], 8));

    // External in-plane probe H further outside the ring (classic deshielding).
    atoms.push(Atom3D::new("H", [3.0, 0.0, 0.0], 9));

    let conf = Conformer3D {
        id: "benzene_with_h".to_string(),
        energy_kcal_mol: 0.0,
        atoms,
        bonds,
        aromatic_rings: vec![ring.clone()],
        anisotropic_groups: Vec::new(),
    };

    // Attached aromatic H must receive exact 0.0 self-ring-current shift.
    let self_h_rc =
        total_ring_current_ppm_with_bonds(&conf, 6, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)
            .expect("attached H ring current");
    assert_eq!(self_h_rc, 0.0);

    // Unbonded probe H at the same coordinates receives the full Haigh–Mallion value.
    let probe_same_expected =
        haigh_mallion_ring_current_ppm(&ring, attached_h_pos, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)
            .expect("expected raw HM at 2.47 A");
    let probe_same_rc =
        total_ring_current_ppm_with_bonds(&conf, 7, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)
            .expect("probe H same pos ring current");
    assert!((probe_same_rc - probe_same_expected).abs() < 1e-12);
    assert!(probe_same_rc.abs() > 0.1);

    // Above-ring and external in-plane unbonded probes receive full shielding/deshielding.
    let above_rc =
        total_ring_current_ppm_with_bonds(&conf, 8, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)
            .expect("above probe");
    let outside_rc =
        total_ring_current_ppm_with_bonds(&conf, 9, DEFAULT_RING_CURRENT_CUTOFF_ANGSTROM)
            .expect("outside probe");
    assert!(above_rc < -0.5, "expected shielding above ring: {above_rc}");
    assert!(
        outside_rc > 0.2,
        "expected deshielding outside ring plane: {outside_rc}"
    );

    // Full ensemble prediction pipeline matches total_ring_current_ppm_with_bonds.
    let ens = ConformerEnsemble::new(vec![conf]);
    let base_shifts = vec![
        128.5, 128.5, 128.5, 128.5, 128.5, 128.5, 7.34, 7.34, 7.34, 7.34,
    ];
    let pred = predict_conformer_ensemble_shifts(
        &ens,
        &base_shifts,
        &EnsembleShiftConfig::default(),
        None,
    )
    .expect("ensemble prediction");
    assert_eq!(pred.atom_shifts[6].mean_ring_current_ppm, 0.0);
    assert!((pred.atom_shifts[7].mean_ring_current_ppm - probe_same_expected).abs() < 1e-12);
    assert!((pred.atom_shifts[8].mean_ring_current_ppm - above_rc).abs() < 1e-12);
    assert!((pred.atom_shifts[9].mean_ring_current_ppm - outside_rc).abs() < 1e-12);
}
