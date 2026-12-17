//! Unit and integration tests for `nmr_core::octet_analyt::nmr_gnn`.

use nmr_core::octet_analyt::nmr_gnn::{
    compute_murcko_scaffold_hash, compute_murcko_scaffold_key, extract_nmr_graph_features,
    extract_nmr_graph_features_v2, is_solvent_missing, solvent_to_index,
    solvent_to_index_for_model, solvent_to_index_legacy_v0192, solvent_to_physics,
    try_extract_nmr_graph_features, try_extract_nmr_graph_features_for_model,
    try_extract_nmr_graph_features_t25_1, try_extract_nmr_graph_features_t25_1_for_model,
    try_extract_nmr_graph_features_v2, EdgeGatedLayerV2, GineEnsemble, GineLayer, GineMember,
    GnnBundleMetadata, LayerNormParams, NmrGnnBundle, NmrGnnError, NmrGnnV2Bundle,
    NmrGnnV2Ensemble, NmrGnnV2Member, QuantLinear, TrainScaffoldTable, UncertaintyCalibrationV1,
    EDGE_FEAT_DIM, EDGE_FEAT_DIM_V2, FERRIC_NMRGNN_MAGIC, FERRIC_NMRGNN_VERSION,
    FERRIC_NMRGNN_VERSION_V2, HBOND_FEAT_DIM, MAX_ATOMS, MAX_BUNDLE_BYTES, NODE_FEAT_DIM,
    NODE_FEAT_DIM_V2, NODE_FEAT_DIM_V2_HBOND, SOLVENT_DIM, SOLVENT_PHYS_DIM,
    SOLVENT_TOTAL_DIM_T25_1,
};
use nmr_core::octet_analyt::nmr_predict::{
    is_exchanging_solvent, try_predict_nmr_with_options, NmrNucleus, NmrPredictOptions,
    NmrPredictorMode,
};
use nmr_core::octet_analyt::{AnalytAtom, AnalytBond, AnalytMol, BondStereoTag};
use nmr_core::octet_mol::{
    clean_2d, parse_inchi, parse_smiles, perceive_aromaticity, perceive_cip, read_mol,
    write_canonical_smiles, write_inchi, write_mol_v2000, write_mol_v3000, CipBondDescriptor,
    DoubleBondGeometry, Molecule,
};
use nmr_core::octet_render::RenderScene;
use nmr_core::torsion_db::sha256_hex;

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xffff_ffff) as f32) / (u32::MAX as f32); // [0, 1]
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn next_ql(
    s: &mut u64,
    out_d: usize,
    in_d: usize,
    w_scale: f32,
    b_scale: f32,
) -> Result<QuantLinear, NmrGnnError> {
    *s = s.wrapping_add(17);
    let w = deterministic_vec(out_d * in_d, *s, w_scale);
    let b = deterministic_vec(out_d, *s + 3, b_scale);
    QuantLinear::quantize_from_f32(out_d, in_d, &w, &b)
}

fn next_ln(s: &mut u64, dim: usize) -> LayerNormParams {
    *s = s.wrapping_add(29);
    let gamma = deterministic_vec(dim, *s, 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let beta = deterministic_vec(dim, *s + 5, 0.1);
    LayerNormParams { dim, gamma, beta }
}

fn build_dummy_member(
    hidden_dim: usize,
    num_layers: usize,
    seed: u64,
) -> Result<GineMember, NmrGnnError> {
    let mut s = seed;
    let node_enc = next_ql(&mut s, hidden_dim, NODE_FEAT_DIM, 0.25, 0.05)?;
    let node_norm = next_ln(&mut s, hidden_dim);

    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        layers.push(GineLayer {
            eps: 0.05 * ((l % 3) as f32),
            edge_enc: next_ql(&mut s, hidden_dim, EDGE_FEAT_DIM, 0.2, 0.05)?,
            mlp1: next_ql(&mut s, hidden_dim, hidden_dim, 0.2, 0.05)?,
            norm1: next_ln(&mut s, hidden_dim),
            mlp2: next_ql(&mut s, hidden_dim, hidden_dim, 0.2, 0.05)?,
            norm2: next_ln(&mut s, hidden_dim),
        });
    }

    let jk_dim = 2 * hidden_dim + SOLVENT_DIM;
    let head_fc1 = next_ql(&mut s, hidden_dim, jk_dim, 0.25, 0.05)?;
    let head_norm = next_ln(&mut s, hidden_dim);
    // Keep head_fc2 weights large enough that solvent conditioning strongly propagates.
    let head_fc2 = next_ql(&mut s, 2, hidden_dim, 0.5, 1.0)?;

    Ok(GineMember {
        hidden_dim,
        node_enc,
        node_norm,
        layers,
        head_fc1,
        head_norm,
        head_fc2,
    })
}

fn build_dummy_bundle(trained: bool) -> NmrGnnBundle {
    let c13 = GineEnsemble {
        hidden_dim: 96,
        num_layers: 6,
        sigma_scale: 1.0,
        members: (0..3)
            .map(|k| build_dummy_member(96, 6, 100 + k * 1000).unwrap())
            .collect(),
    };
    let h1 = GineEnsemble {
        hidden_dim: 80,
        num_layers: 6,
        sigma_scale: 1.0,
        members: (0..3)
            .map(|k| build_dummy_member(80, 6, 500 + k * 1000).unwrap())
            .collect(),
    };
    let meta = GnnBundleMetadata {
        created_utc: "2026-11-30T00:00:00Z".to_string(),
        train_records: 42,
        val_mae_c13: Some(1.35),
        val_mae_h1: Some(0.16),
        ..Default::default()
    };
    if trained {
        NmrGnnBundle::new_trained(c13, h1, meta)
    } else {
        NmrGnnBundle::new_untrained(c13, h1, meta)
    }
}

#[test]
fn test_quant_linear_int8_accuracy() {
    let out_dim = 32;
    let in_dim = 64;
    let weights = deterministic_vec(out_dim * in_dim, 777, 1.5);
    let bias = deterministic_vec(out_dim, 888, 0.5);
    let input = deterministic_vec(in_dim, 999, 1.0);

    let ql = QuantLinear::quantize_from_f32(out_dim, in_dim, &weights, &bias).unwrap();
    let deq = ql.dequantize_weights();

    let mut max_w_err = 0.0f32;
    for r in 0..out_dim {
        let row_max = weights[r * in_dim..(r + 1) * in_dim]
            .iter()
            .fold(0.0f32, |a, &v| a.max(v.abs()));
        let expected_step = row_max / 127.0;
        for c in 0..in_dim {
            let err = (weights[r * in_dim + c] - deq[r * in_dim + c]).abs();
            max_w_err = max_w_err.max(err);
            assert!(
                err <= expected_step * 0.5001 + 1e-6,
                "quantization error {err} exceeded half-step {expected_step}"
            );
        }
    }
    assert!(max_w_err < 0.01, "max weight quant error {max_w_err}");

    let mut y_quant = vec![0.0f32; out_dim];
    ql.forward_into(&input, &mut y_quant);
    for r in 0..out_dim {
        let mut y_ref = bias[r];
        for c in 0..in_dim {
            y_ref += weights[r * in_dim + c] * input[c];
        }
        assert!(
            (y_quant[r] - y_ref).abs() < 0.06,
            "row {r}: quant={:.4} vs ref={:.4}",
            y_quant[r],
            y_ref
        );
    }
}

#[test]
fn test_codec_roundtrip_and_sha256_tamper_rejection() {
    let bundle = build_dummy_bundle(true);
    let bytes = bundle.to_bytes().expect("serialize bundle");
    assert_eq!(&bytes[0..8], FERRIC_NMRGNN_MAGIC);
    // Compact target check: 3 C13 (D=96) + 3 H1 (D=80) should be well under 1.5 MB (~900 KB).
    assert!(
        bytes.len() < 1_500_000,
        "bundle size {} bytes unexpectedly large",
        bytes.len()
    );

    let decoded = NmrGnnBundle::from_bytes(&bytes).expect("decode round-trip");
    assert_eq!(bundle, decoded);

    // Tamper 1 bit in payload -> ChecksumMismatch
    let mut tampered_payload = bytes.clone();
    let last = tampered_payload.len() - 1;
    tampered_payload[last] ^= 0x01;
    match NmrGnnBundle::from_bytes(&tampered_payload) {
        Err(NmrGnnError::ChecksumMismatch { .. }) => {}
        other => panic!("expected ChecksumMismatch on payload tamper, got {other:?}"),
    }

    // Tamper 1 bit in SHA-256 header -> ChecksumMismatch
    let mut tampered_hash = bytes.clone();
    tampered_hash[25] ^= 0x80;
    match NmrGnnBundle::from_bytes(&tampered_hash) {
        Err(NmrGnnError::ChecksumMismatch { .. }) => {}
        other => panic!("expected ChecksumMismatch on hash tamper, got {other:?}"),
    }

    // Bad magic / truncation / oversized bundle DoS caps
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bad_magic),
        Err(NmrGnnError::InvalidFormat(_))
    ));
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes[..20]),
        Err(NmrGnnError::InvalidFormat(_))
    ));
    let oversized = vec![0u8; MAX_BUNDLE_BYTES + 1];
    assert!(matches!(
        NmrGnnBundle::from_bytes(&oversized),
        Err(NmrGnnError::BundleTooLarge { .. })
    ));
}

#[test]
fn test_untrained_weights_fail_closed_and_opt_in() {
    let untrained = build_dummy_bundle(false);
    let raw = untrained.to_bytes().unwrap();
    let reloaded = NmrGnnBundle::from_bytes(&raw).unwrap();
    assert!(!reloaded.weights_trained);

    let mol = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin");
    assert_eq!(
        reloaded.predict_c13(&mol, Some("CDCl3")),
        Err(NmrGnnError::UntrainedWeights)
    );
    assert_eq!(
        reloaded.predict_h1(&mol, Some("CDCl3")),
        Err(NmrGnnError::UntrainedWeights)
    );

    // Explicit test opt-in works
    let c13 = reloaded
        .predict_c13_with_options(&mol, Some("CDCl3"), true)
        .expect("opt-in c13");
    let h1 = reloaded
        .predict_h1_with_options(&mol, Some("CDCl3"), true)
        .expect("opt-in h1");
    assert_eq!(c13.len(), 9, "aspirin has 9 carbons");
    assert!(!h1.is_empty());
    for p in &c13 {
        assert_eq!(p.element, "C");
        assert!(p.mu_ppm.is_finite() && p.sd_ppm > 0.0);
        // Verify exact Deep Ensemble variance decomposition formula.
        let k = p.member_mus.len() as f64;
        let mean_mu = p.member_mus.iter().sum::<f64>() / k;
        let aleatoric_v = p.member_sigmas.iter().map(|&s| s * s).sum::<f64>() / k;
        let epistemic_v = p
            .member_mus
            .iter()
            .map(|&m| (m - mean_mu).powi(2))
            .sum::<f64>()
            / k;
        assert!((p.mu_ppm - mean_mu).abs() < 1e-12);
        assert!((p.sd_ppm - (aleatoric_v + epistemic_v).sqrt()).abs() < 1e-12);
    }
    for p in &h1 {
        assert!(p.total_h > 0);
        assert!(p.mu_ppm.is_finite() && p.sd_ppm > 0.0);
    }
}

#[test]
fn test_permutation_invariance_and_explicit_h_mapping() {
    let bundle = build_dummy_bundle(true);

    // Build ethyl benzoate with interleaved explicit H atoms to verify both permutation invariance
    // and exact heavy_idx -> mol_atom_idx mapping!
    let base = AnalytMol::from_smiles("CCOC(=O)c1ccccc1").expect("ethyl benzoate");
    let n_base = base.atoms.len();
    assert_eq!(n_base, 11);

    // Deterministic permutation of heavy atoms [0..11] -> permuted indices + explicit Hs inserted
    let perm: [usize; 11] = [7, 2, 10, 0, 5, 8, 3, 9, 1, 6, 4];
    let mut inv_perm = [0usize; 11];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }

    let mut permuted = AnalytMol::new();
    let mut old_to_new_mol_idx = vec![0usize; n_base];

    // Insert an explicit H BEFORE heavy atom 0, and another between heavy atoms, adjusting implicit_h!
    for (new_pos, &old_i) in perm.iter().enumerate() {
        let mut a = base.atoms[old_i].clone();
        let h_tot = base.total_h_count(old_i);
        if new_pos == 0 && h_tot > 0 {
            // Add explicit H first so mol_atom_idx shifts!
            let h_idx = permuted.add_atom(AnalytAtom::new("H"));
            a.implicit_h = Some(h_tot - 1);
            let new_mol_i = permuted.add_atom(a);
            permuted.add_bond(AnalytBond::single(h_idx, new_mol_i));
            old_to_new_mol_idx[old_i] = new_mol_i;
        } else {
            a.implicit_h = Some(h_tot);
            let new_mol_i = permuted.add_atom(a);
            old_to_new_mol_idx[old_i] = new_mol_i;
        }
    }
    // Add bonds in reversed order and flipped endpoints (b, a)
    for b in base.bonds.iter().rev() {
        let mut nb = b.clone();
        nb.a = old_to_new_mol_idx[b.b];
        nb.b = old_to_new_mol_idx[b.a];
        permuted.add_bond(nb);
    }

    let feat_base = extract_nmr_graph_features(&base, Some("CDCl3"));
    let feat_perm = extract_nmr_graph_features(&permuted, Some("CDCl3"));
    assert_eq!(feat_base.num_atoms, feat_perm.num_atoms);
    assert_eq!(feat_base.num_edges, feat_perm.num_edges);

    // Check bidirectional index mapping on permuted molecule with explicit H at atom 0.
    assert_eq!(feat_perm.to_heavy[0], None, "atom 0 is explicit protium H");
    for &new_mol_i in old_to_new_mol_idx.iter().take(n_base) {
        let perm_heavy_i = feat_perm.to_heavy[new_mol_i].expect("heavy atom mapped");
        assert_eq!(feat_perm.from_mol[perm_heavy_i], new_mol_i);
    }

    // Check exact feature invariance and GNN prediction invariance per atom!
    let c13_base = bundle.predict_c13(&base, Some("CDCl3")).unwrap();
    let c13_perm = bundle.predict_c13(&permuted, Some("CDCl3")).unwrap();
    assert_eq!(c13_base.len(), c13_perm.len());

    for pb in &c13_base {
        let expected_mol_idx = old_to_new_mol_idx[pb.mol_atom_idx];
        let pp = c13_perm
            .iter()
            .find(|x| x.mol_atom_idx == expected_mol_idx)
            .expect("matching permuted carbon");
        assert!(
            (pb.mu_ppm - pp.mu_ppm).abs() < 1e-4,
            "13C mu mismatch on atom {}: {} vs {}",
            pb.mol_atom_idx,
            pb.mu_ppm,
            pp.mu_ppm
        );
        assert!(
            (pb.sd_ppm - pp.sd_ppm).abs() < 1e-4,
            "13C sd mismatch on atom {}: {} vs {}",
            pb.mol_atom_idx,
            pb.sd_ppm,
            pp.sd_ppm
        );
    }

    let h1_base = bundle.predict_h1(&base, Some("CDCl3")).unwrap();
    let h1_perm = bundle.predict_h1(&permuted, Some("CDCl3")).unwrap();
    assert_eq!(h1_base.len(), h1_perm.len());
    for pb in &h1_base {
        let expected_mol_idx = old_to_new_mol_idx[pb.mol_atom_idx];
        let pp = h1_perm
            .iter()
            .find(|x| x.mol_atom_idx == expected_mol_idx)
            .expect("matching permuted proton-bearing atom");
        assert!(
            (pb.mu_ppm - pp.mu_ppm).abs() < 1e-4,
            "1H mu mismatch on atom {}: {} vs {}",
            pb.mol_atom_idx,
            pb.mu_ppm,
            pp.mu_ppm
        );
    }
}

#[test]
fn test_solvent_conditioning_and_feature_semantics() {
    let bundle = build_dummy_bundle(true);
    let caffeine = AnalytMol::from_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").expect("caffeine");

    let f_cdcl3 = extract_nmr_graph_features(&caffeine, Some("Chloroform-D1 (CDCl3)"));
    let f_dmso = extract_nmr_graph_features(&caffeine, Some("Dimethylsulphoxide-D6 (DMSO-D6)"));
    let f_d2o = extract_nmr_graph_features(&caffeine, Some("D2O"));
    assert_eq!(f_cdcl3.solvent_idx, 0);
    assert_eq!(f_dmso.solvent_idx, 1);
    assert_eq!(f_d2o.solvent_idx, 3);
    assert_eq!(solvent_to_index(Some("CD3OD")), 2);
    assert_eq!(solvent_to_index(Some("Acetone-d6")), 4);
    assert_eq!(solvent_to_index(Some("C6D6")), 5);
    assert_eq!(solvent_to_index(Some("CD3CN")), 6);

    let p_cdcl3 = bundle.predict_c13(&caffeine, Some("CDCl3")).unwrap();
    let p_dmso = bundle.predict_c13(&caffeine, Some("DMSO-d6")).unwrap();
    let max_diff = p_cdcl3
        .iter()
        .zip(p_dmso.iter())
        .map(|(a, b)| (a.mu_ppm - b.mu_ppm).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff > 1e-4,
        "solvent conditioning produced identical shifts (max_diff={max_diff})"
    );

    // Check specific feature bits on Aspirin (acid + ester + aromatic + ortho ring junction)
    let aspirin = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin");
    let f_asp = extract_nmr_graph_features(&aspirin, Some("CDCl3"));
    let row = |i: usize| &f_asp.x_node[i * NODE_FEAT_DIM..(i + 1) * NODE_FEAT_DIM];

    // Atom 0: CH3 carbon -> C(0), 3H(15), deg=1(18), q=0(23), sp3(27), adj_carbonyl(40)
    assert_eq!(row(0)[0], 1.0);
    assert_eq!(row(0)[15], 1.0);
    assert_eq!(row(0)[18], 1.0);
    assert_eq!(row(0)[23], 1.0);
    assert_eq!(row(0)[27], 1.0);
    assert_eq!(row(0)[40], 1.0);

    // Atom 1: ester carbonyl C -> carbonyl_c(38), acid_ester_amide_c(39), adj_o_n_f(42), sp2(26)
    assert_eq!(row(1)[26], 1.0);
    assert_eq!(row(1)[38], 1.0);
    assert_eq!(row(1)[39], 1.0);
    assert_eq!(row(1)[42], 1.0);

    // Atom 4: ipso aromatic C attached to ester O -> aromatic(29), ring_any(30), ring_6(34), adj_o_n_f(42)
    assert_eq!(row(4)[29], 1.0);
    assert_eq!(row(4)[30], 1.0);
    assert_eq!(row(4)[34], 1.0);
    assert_eq!(row(4)[42], 1.0);

    // Naphthalene ring_fusion check (`[36]`)
    let naph = AnalytMol::from_smiles("c1ccc2ccccc2c1").expect("naphthalene");
    let f_naph = extract_nmr_graph_features(&naph, None);
    let fused_count = (0..f_naph.num_atoms)
        .filter(|&i| f_naph.x_node[i * NODE_FEAT_DIM + 36] > 0.5)
        .count();
    assert_eq!(
        fused_count, 2,
        "naphthalene has exactly 2 bridgehead fused carbons"
    );

    // E vs Z double bond stereo edge feature check (`[12]` = E, `[13]` = Z)
    let trans_butene = AnalytMol::from_smiles("C/C=C/C").expect("E-2-butene");
    let cis_butene = AnalytMol::from_smiles("C/C=C\\C").expect("Z-2-butene");
    let f_e = extract_nmr_graph_features(&trans_butene, None);
    let f_z = extract_nmr_graph_features(&cis_butene, None);
    let has_e = (0..f_e.num_edges).any(|e| f_e.edge_attr[e * EDGE_FEAT_DIM + 12] > 0.5);
    let has_z = (0..f_z.num_edges).any(|e| f_z.edge_attr[e * EDGE_FEAT_DIM + 13] > 0.5);
    assert!(has_e, "E-2-butene must mark stereo E feature [12]");
    assert!(has_z, "Z-2-butene must mark stereo Z feature [13]");

    // DoS cap check for > MAX_ATOMS
    let mut big = AnalytMol::new();
    for _ in 0..=MAX_ATOMS {
        big.add_atom(AnalytAtom::new("C"));
    }
    assert!(matches!(
        try_extract_nmr_graph_features(&big, None),
        Err(NmrGnnError::TooManyAtoms { .. })
    ));

    // Bond stereo explicit tag check
    let mut explicit_cis = AnalytMol::new();
    let c0 = explicit_cis.add_atom(AnalytAtom::new("C"));
    let c1 = explicit_cis.add_atom(AnalytAtom::new("C"));
    let c2 = explicit_cis.add_atom(AnalytAtom::new("C"));
    let c3 = explicit_cis.add_atom(AnalytAtom::new("C"));
    explicit_cis.add_bond(AnalytBond::single(c0, c1));
    explicit_cis.add_bond(AnalytBond::double(c1, c2).with_stereo(BondStereoTag::Cis));
    explicit_cis.add_bond(AnalytBond::single(c2, c3));
    let f_ecis = extract_nmr_graph_features(&explicit_cis, None);
    assert!(
        (0..f_ecis.num_edges).any(|e| f_ecis.edge_attr[e * EDGE_FEAT_DIM + 13] > 0.5),
        "explicit BondStereoTag::Cis must set edge feature [13]"
    );
}

#[test]
fn test_p1_5_ez_stereo_across_smiles_mol_inchi_and_scene_paths() {
    let extract_ez_counts = |amol: &AnalytMol| -> (usize, usize) {
        let f = extract_nmr_graph_features(amol, Some("CDCl3"));
        let e_cnt = (0..f.num_edges)
            .filter(|&e| f.edge_attr[e * EDGE_FEAT_DIM + 12] > 0.5)
            .count();
        let z_cnt = (0..f.num_edges)
            .filter(|&e| f.edge_attr[e * EDGE_FEAT_DIM + 13] > 0.5)
            .count();
        (e_cnt, z_cnt)
    };

    // Disubstituted 2-butene: (E) vs (Z)
    for (smi, expect_e, expect_z) in [("C/C=C/C", 2, 0), ("C/C=C\\C", 0, 2)] {
        let omol = parse_smiles(smi).expect("parse_smiles");
        let a_from_omol = AnalytMol::from(&omol);
        let a_direct = AnalytMol::from_smiles(smi).expect("AnalytMol::from_smiles");
        assert_eq!(
            extract_ez_counts(&a_from_omol),
            (expect_e, expect_z),
            "{smi}"
        );
        assert_eq!(extract_ez_counts(&a_direct), (expect_e, expect_z), "{smi}");

        let mut omol_2d = omol.clone();
        clean_2d(&mut omol_2d);
        assert_eq!(
            extract_ez_counts(&AnalytMol::from(&omol_2d)),
            (expect_e, expect_z),
            "clean_2d {smi}"
        );

        let scene = RenderScene::from(&omol_2d);
        let from_scene = Molecule::from(&scene);
        assert_eq!(
            extract_ez_counts(&AnalytMol::from(&from_scene)),
            (expect_e, expect_z),
            "RenderScene roundtrip {smi}"
        );

        let mol_block = write_mol_v2000(&omol_2d).expect("write_mol_v2000");
        let from_mol = read_mol(&mol_block).expect("read_mol");
        assert_eq!(
            extract_ez_counts(&AnalytMol::from(&from_mol)),
            (expect_e, expect_z),
            "MolFile roundtrip {smi}"
        );

        let inchi = write_inchi(&omol);
        let from_inchi = parse_inchi(&inchi).expect("parse_inchi");
        assert_eq!(
            extract_ez_counts(&AnalytMol::from(&from_inchi)),
            (expect_e, expect_z),
            "InChI roundtrip {smi} -> {inchi}"
        );
    }

    // Methyl angelate (Z) written in two different SMILES reference-atom orders:
    // previously failed P1-5 because `C/C(C(=O)OC)=C/C` had DoubleBondGeometry::Trans
    // relative to methyl reference atoms despite being CIP (Z)!
    let bundle = build_dummy_bundle(true);
    let angelate_spellings = ["C/C(C(=O)OC)=C/C", "COC(=O)/C(C)=C\\C", "C/C=C(/C)C(=O)OC"];
    let mut angelate_preds = Vec::new();
    for smi in angelate_spellings {
        let omol = parse_smiles(smi).expect(smi);
        let amol = AnalytMol::from(&omol);
        assert_eq!(
            extract_ez_counts(&amol),
            (0, 2),
            "methyl angelate {smi} must have CIP (Z) edge feature [13]"
        );

        let mut omol_2d = omol.clone();
        clean_2d(&mut omol_2d);
        assert_eq!(extract_ez_counts(&AnalytMol::from(&omol_2d)), (0, 2));

        let scene = RenderScene::from(&omol_2d);
        assert_eq!(
            extract_ez_counts(&AnalytMol::from(&Molecule::from(&scene))),
            (0, 2)
        );

        let inchi = write_inchi(&omol);
        let from_inchi = parse_inchi(&inchi).expect("parse_inchi angelate");
        assert_eq!(extract_ez_counts(&AnalytMol::from(&from_inchi)), (0, 2));

        assert_eq!(
            extract_ez_counts(&AnalytMol::from_smiles(smi).unwrap()),
            (0, 2)
        );

        let mut c13 = bundle.predict_c13(&amol, Some("CDCl3")).unwrap();
        c13.sort_by(|a, b| a.mu_ppm.total_cmp(&b.mu_ppm));
        angelate_preds.push(c13.into_iter().map(|p| p.mu_ppm).collect::<Vec<_>>());
    }
    for (a, b) in angelate_preds[0].iter().zip(angelate_preds[1].iter()) {
        assert!(
            (a - b).abs() < 1e-4,
            "methyl angelate spellings diverged: {a} vs {b}"
        );
    }
    for (a, b) in angelate_preds[0].iter().zip(angelate_preds[2].iter()) {
        assert!(
            (a - b).abs() < 1e-4,
            "methyl angelate spellings diverged (0 vs 2): {a} vs {b}"
        );
    }

    // Methyl tiglate (E) in two SMILES spellings + tetrasubstituted alkene (E) vs (Z)
    for smi in ["C/C=C(\\C)C(=O)OC", "COC(=O)/C(C)=C/C"] {
        let omol = parse_smiles(smi).expect(smi);
        let amol = AnalytMol::from(&omol);
        assert_eq!(
            extract_ez_counts(&amol),
            (2, 0),
            "methyl tiglate {smi} must have CIP (E) edge feature [12]"
        );
        let inchi = write_inchi(&omol);
        let from_inchi = parse_inchi(&inchi).expect("parse_inchi tiglate");
        assert_eq!(extract_ez_counts(&AnalytMol::from(&from_inchi)), (2, 0));
    }

    for (smi, expect) in [
        ("Br/C(Cl)=C(/F)I", (0, 2)),  // I > F, Br > Cl: Z
        ("Br/C(Cl)=C(\\F)I", (2, 0)), // I > F, Br > Cl: E
    ] {
        let omol = parse_smiles(smi).expect(smi);
        assert_eq!(extract_ez_counts(&AnalytMol::from(&omol)), expect, "{smi}");
    }
}

fn permute_analyt_mol(base: &AnalytMol, seed: u64) -> (AnalytMol, Vec<usize>) {
    let n = base.atoms.len();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s as usize) % (i + 1);
        perm.swap(i, j);
    }

    let mut old_to_new = vec![0usize; n];
    let mut out = AnalytMol::new();
    for (new_i, &old_i) in perm.iter().enumerate() {
        old_to_new[old_i] = new_i;
        let mut a = base.atoms[old_i].clone();
        a.smiles_neighbor_order.clear();
        out.add_atom(a);
    }

    let m = base.bonds.len();
    let mut bond_perm: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s as usize) % (i + 1);
        bond_perm.swap(i, j);
    }
    for &bi in &bond_perm {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let flip = (s & 1) == 1;
        let mut b = base.bonds[bi].clone();
        let (na, nb) = (old_to_new[b.a], old_to_new[b.b]);
        if flip {
            b.a = nb;
            b.b = na;
            b.stereo = match b.stereo {
                BondStereoTag::Slash => BondStereoTag::Backslash,
                BondStereoTag::Backslash => BondStereoTag::Slash,
                other => other,
            };
        } else {
            b.a = na;
            b.b = nb;
        }
        out.add_bond(b);
    }

    (out, old_to_new)
}

#[test]
fn test_p1_6_50_permutation_invariance_bridged_cage_fused_polycycles() {
    let bundle = build_dummy_bundle(true);
    let polycycles = [
        ("adamantane", "C1C2CC3CC1CC(C2)C3"),
        ("norbornane", "C1CC2CCC1C2"),
        ("cubane", "C12C3C4C1C5C4C3C25"),
        ("bullvalene", "C1=CC2C3C2C=CC1C=C3"),
        ("quinuclidine", "C1CN2CCC1CC2"),
        ("dabco", "C1CN2CCN1CC2"),
        ("bicyclo222octane", "C1CC2CCC1CC2"),
        ("steroid_estrone", "Oc1ccc2c(c1)CCC1C2CCC2(C)C1CCC2=O"),
        ("triptycene", "c1ccc2c(c1)C1c3ccccc3C2c2ccccc12"),
    ];

    for (name, smi) in polycycles {
        let omol = parse_smiles(smi).unwrap_or_else(|e| panic!("{name}: {e}"));
        let base = AnalytMol::from(&omol);
        let feat_base = extract_nmr_graph_features(&base, Some("CDCl3"));
        let pred_base = bundle.predict_c13(&base, Some("CDCl3")).unwrap();

        let edge_map = |f: &nmr_core::octet_analyt::nmr_gnn::NmrGraphFeatures,
                        inv_map: Option<&[usize]>| {
            let mut map = std::collections::BTreeMap::new();
            for (ei, &[u, v]) in f.edge_index.iter().enumerate() {
                let mu = inv_map.map_or(u, |m| m[u]);
                let mv = inv_map.map_or(v, |m| m[v]);
                let attr = f.edge_attr[ei * EDGE_FEAT_DIM..(ei + 1) * EDGE_FEAT_DIM].to_vec();
                map.insert((mu, mv), attr);
            }
            map
        };
        let base_edges = edge_map(&feat_base, None);

        for seed in 0..50u64 {
            let (perm_mol, old_to_new) = permute_analyt_mol(&base, seed + 1);
            let feat_perm = extract_nmr_graph_features(&perm_mol, Some("CDCl3"));
            assert_eq!(
                feat_base.num_atoms, feat_perm.num_atoms,
                "{name} seed={seed}"
            );
            assert_eq!(
                feat_base.num_edges, feat_perm.num_edges,
                "{name} seed={seed}"
            );

            let mut perm_heavy_to_base = vec![0usize; feat_base.num_atoms];
            for old_h in 0..feat_base.num_atoms {
                let new_mol_idx = old_to_new[feat_base.from_mol[old_h]];
                let new_h = feat_perm.to_heavy[new_mol_idx].unwrap();
                perm_heavy_to_base[new_h] = old_h;

                let base_row =
                    &feat_base.x_node[old_h * NODE_FEAT_DIM..(old_h + 1) * NODE_FEAT_DIM];
                let perm_row =
                    &feat_perm.x_node[new_h * NODE_FEAT_DIM..(new_h + 1) * NODE_FEAT_DIM];
                assert_eq!(
                    base_row, perm_row,
                    "{name} seed={seed} node {old_h} feature mismatch"
                );
            }

            let perm_edges = edge_map(&feat_perm, Some(&perm_heavy_to_base));
            assert_eq!(
                base_edges, perm_edges,
                "{name} seed={seed} edge_attr mismatch"
            );

            let pred_perm = bundle.predict_c13(&perm_mol, Some("CDCl3")).unwrap();
            for pb in &pred_base {
                let target_mol_idx = old_to_new[pb.mol_atom_idx];
                let pp = pred_perm
                    .iter()
                    .find(|x| x.mol_atom_idx == target_mol_idx)
                    .unwrap();
                assert!(
                    (pb.mu_ppm - pp.mu_ppm).abs() < 1e-4,
                    "{name} seed={seed} pred diff: {} vs {}",
                    pb.mu_ppm,
                    pp.mu_ppm
                );
            }
        }
    }

    // Two distinct SMILES spellings of quinuclidine (reproduced in Round-1 P1-6) must agree!
    let q1 = AnalytMol::from(&parse_smiles("C1CN2CCC1CC2").unwrap());
    let q2 = AnalytMol::from(&parse_smiles("N12CCC(CC1)CC2").unwrap());
    let mut p1: Vec<f64> = bundle
        .predict_h1(&q1, Some("CDCl3"))
        .unwrap()
        .into_iter()
        .map(|p| p.mu_ppm)
        .collect();
    let mut p2: Vec<f64> = bundle
        .predict_h1(&q2, Some("CDCl3"))
        .unwrap()
        .into_iter()
        .map(|p| p.mu_ppm)
        .collect();
    p1.sort_by(|a, b| a.total_cmp(b));
    p2.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(p1.len(), p2.len());
    for (a, b) in p1.iter().zip(p2.iter()) {
        assert!((a - b).abs() < 1e-4, "quinuclidine 1H mismatch: {a} vs {b}");
    }
}

#[test]
fn test_p2_10_solvent_normalization_chlorobenzene_mixtures_and_bmrb() {
    // Canonical classes 0..=5
    assert_eq!(solvent_to_index(Some("CDCl3")), 0);
    assert_eq!(solvent_to_index(Some("Chloroform-D1 (CDCl3)")), 0);
    assert_eq!(solvent_to_index(Some("Deuterochloroform")), 0);
    assert_eq!(solvent_to_index(Some("DMSO-d6")), 1);
    assert_eq!(solvent_to_index(Some("Dimethylsulphoxide-D6 (DMSO-D6)")), 1);
    assert_eq!(solvent_to_index(Some("(CD3)2SO")), 1);
    assert_eq!(solvent_to_index(Some("CD3OD")), 2);
    assert_eq!(solvent_to_index(Some("Methanol-d4 (CD3OD)")), 2);
    assert_eq!(solvent_to_index(Some("CD3OD/D4")), 2);
    assert_eq!(solvent_to_index(Some("D2O")), 3);
    assert_eq!(solvent_to_index(Some("Deuteriumoxide (D2O)")), 3);
    assert_eq!(solvent_to_index(Some("H2O/D2O")), 6);
    assert_eq!(solvent_to_index(Some("90% H2O / 10% D2O")), 6);
    assert_eq!(solvent_to_index(Some("H2O + D2O")), 6);
    assert_eq!(solvent_to_index(Some("H2O")), 6);
    assert_eq!(solvent_to_index(Some("Acetone-d6")), 4);
    assert_eq!(solvent_to_index(Some("Acetone-D6 ((CD3)2CO)")), 4);
    assert_eq!(solvent_to_index(Some("C6D6")), 5);
    assert_eq!(solvent_to_index(Some("Benzene-D6 (C6D6)")), 5);
    assert_eq!(solvent_to_index(Some("Benzene")), 5);
    assert_eq!(solvent_to_index(Some("Hexadeuterobenzene")), 5);

    // Chlorobenzene & substituted benzenes MUST map to Other (6), NOT C6D6 (5)
    assert_eq!(solvent_to_index(Some("C6D5Cl")), 6);
    assert_eq!(solvent_to_index(Some("chlorobenzene-d5")), 6);
    assert_eq!(solvent_to_index(Some("Chlorobenzene")), 6);
    assert_eq!(solvent_to_index(Some("1,2-Dichlorobenzene-d4")), 6);
    assert_eq!(solvent_to_index(Some("Toluene-d8")), 6);

    // Mixtures MUST map to Other (6)
    assert_eq!(solvent_to_index(Some("CDCl3/CD3OD")), 6);
    assert_eq!(solvent_to_index(Some("CDCl3 / CD3OD (1:1)")), 6);
    assert_eq!(solvent_to_index(Some("DMSO-d6/D2O")), 6);
    assert_eq!(solvent_to_index(Some("DMSO-d6 + D2O")), 6);
    assert_eq!(solvent_to_index(Some("CDCl3:CD3OD")), 6);
    assert_eq!(solvent_to_index(Some("Methanol-d4/D2O")), 6);
    assert_eq!(solvent_to_index(Some("CDCl3 CD3OD")), 6);

    // Unreported / None / Other
    assert_eq!(solvent_to_index(None), 6);
    assert_eq!(solvent_to_index(Some("")), 6);
    assert_eq!(solvent_to_index(Some("Unreported")), 6);
    assert_eq!(solvent_to_index(Some("CD3CN")), 6);
    assert_eq!(solvent_to_index(Some("THF-d8")), 6);
}

fn resign_bundle_bytes(mut raw: Vec<u8>) -> Vec<u8> {
    let payload = &raw[52..];
    let hex = sha256_hex(payload);
    for i in 0..32 {
        raw[20 + i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    raw
}

#[test]
fn test_p2_5_malformed_weights_nan_inf_bounds_rejected() {
    // 1. QuantLinear rejects NaN / Inf inputs
    let mut bad_w = vec![0.0f32; 8];
    bad_w[3] = f32::NAN;
    assert!(matches!(
        QuantLinear::quantize_from_f32(2, 4, &bad_w, &[0.0, 0.0]),
        Err(NmrGnnError::InvalidFormat(_))
    ));
    assert!(matches!(
        QuantLinear::quantize_from_f32(2, 4, &[0.0; 8], &[0.0, f32::INFINITY]),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    // 2. Corrupt scales / sigma_scale / NaN / Inf with VALID SHA-256 checksums must fail cleanly
    let mut bad_sigma = build_dummy_bundle(true);
    bad_sigma.c13.sigma_scale = 0.0;
    let bytes_zero_sigma = resign_bundle_bytes(bad_sigma.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes_zero_sigma),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    let mut absurd_sigma = build_dummy_bundle(true);
    absurd_sigma.h1.sigma_scale = 1e9;
    let bytes_absurd_sigma = resign_bundle_bytes(absurd_sigma.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes_absurd_sigma),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    let mut absurd_scale = build_dummy_bundle(true);
    absurd_scale.c13.members[0].node_enc.scales[0] = 1e20;
    let bytes_absurd_scale = resign_bundle_bytes(absurd_scale.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes_absurd_scale),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    let mut zero_scale = build_dummy_bundle(true);
    zero_scale.c13.members[0].head_fc2.scales[0] = 0.0;
    let bytes_zero_scale = resign_bundle_bytes(zero_scale.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes_zero_scale),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    let mut nan_scale = build_dummy_bundle(true);
    nan_scale.c13.members[0].node_enc.scales[0] = f32::NAN;
    let bytes_nan = resign_bundle_bytes(nan_scale.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bytes_nan),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    // 3. Trailing bytes inside valid-checksum payload rejected
    let mut with_trailing = build_dummy_bundle(true).to_bytes().unwrap();
    with_trailing.push(0x42);
    let new_payload_len = (with_trailing.len() - 52) as u32;
    with_trailing[16..20].copy_from_slice(&new_payload_len.to_le_bytes());
    let with_trailing = resign_bundle_bytes(with_trailing);
    assert!(matches!(
        NmrGnnBundle::from_bytes(&with_trailing),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    // 4. Trained bundle with 0 members rejected
    let empty_trained = NmrGnnBundle::new_trained(
        GineEnsemble::empty(8, 2),
        GineEnsemble::empty(8, 2),
        GnnBundleMetadata::default(),
    );
    let empty_trained_bytes = resign_bundle_bytes(empty_trained.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&empty_trained_bytes),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    // 5. Direct forward() call with mismatched edge_index length returns Err instead of panicking
    let member = build_dummy_member(16, 2, 7).unwrap();
    let mol = AnalytMol::from_smiles("CCO").unwrap();
    let mut bad_feat = extract_nmr_graph_features(&mol, None);
    bad_feat.edge_index.pop();
    assert!(matches!(
        member.forward(&bad_feat),
        Err(NmrGnnError::DimensionMismatch(_))
    ));
}

fn build_dummy_v2_member(
    hidden_dim: usize,
    edge_dim: usize,
    num_layers: usize,
    shared_dual_head: bool,
    has_xh_head: bool,
    seed: u64,
) -> Result<NmrGnnV2Member, NmrGnnError> {
    let mut s = seed;
    let node_enc = next_ql(
        &mut s,
        hidden_dim,
        NODE_FEAT_DIM_V2 + SOLVENT_DIM,
        0.2,
        0.05,
    )?;
    let node_norm = next_ln(&mut s, hidden_dim);
    let edge_init = next_ql(&mut s, edge_dim, EDGE_FEAT_DIM_V2, 0.2, 0.05)?;
    let edge_init_norm = next_ln(&mut s, edge_dim);

    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        s = s.wrapping_add(31);
        layers.push(EdgeGatedLayerV2 {
            eps: 0.05 * ((l % 3) as f32),
            edge_u: next_ql(&mut s, edge_dim, hidden_dim, 0.15, 0.02)?,
            edge_v: next_ql(&mut s, edge_dim, hidden_dim, 0.15, 0.02)?,
            edge_e: next_ql(&mut s, edge_dim, edge_dim, 0.15, 0.02)?,
            edge_norm: next_ln(&mut s, edge_dim),
            gate_e: next_ql(&mut s, hidden_dim, edge_dim, 0.15, 0.02)?,
            msg_e: next_ql(&mut s, hidden_dim, edge_dim, 0.15, 0.02)?,
            alpha_mean: deterministic_vec(hidden_dim, s, 0.5),
            mlp1: next_ql(&mut s, hidden_dim, hidden_dim, 0.15, 0.02)?,
            norm1: next_ln(&mut s, hidden_dim),
            mlp2: next_ql(&mut s, hidden_dim, hidden_dim, 0.15, 0.02)?,
            norm2: next_ln(&mut s, hidden_dim),
        });
    }

    let jk_dim = 3 * hidden_dim + SOLVENT_DIM;
    let head_fc1 = next_ql(&mut s, hidden_dim, jk_dim, 0.2, 0.05)?;
    let head_norm = next_ln(&mut s, hidden_dim);
    let head_fc2 = next_ql(&mut s, 2, hidden_dim, 0.4, 0.8)?;

    let (head_h1_fc1, head_h1_norm, head_h1_fc2) = if shared_dual_head {
        (
            Some(next_ql(&mut s, hidden_dim, jk_dim, 0.2, 0.05)?),
            Some(next_ln(&mut s, hidden_dim)),
            Some(next_ql(&mut s, 2, hidden_dim, 0.3, 0.5)?),
        )
    } else {
        (None, None, None)
    };

    let (xh_fc1, xh_norm, xh_fc2) = if has_xh_head {
        let xh_d = hidden_dim / 2;
        (
            Some(next_ql(
                &mut s,
                xh_d,
                hidden_dim + 19 + SOLVENT_DIM,
                0.2,
                0.05,
            )?),
            Some(next_ln(&mut s, xh_d)),
            Some(next_ql(&mut s, 2, xh_d, 0.25, 0.2)?),
        )
    } else {
        (None, None, None)
    };

    Ok(NmrGnnV2Member {
        hidden_dim,
        edge_dim,
        node_feat_dim: NODE_FEAT_DIM_V2,
        edge_feat_dim: EDGE_FEAT_DIM_V2,
        shared_dual_head,
        has_xh_head,
        has_solvent_physics: false,
        compact_vn: None,
        node_enc,
        node_norm,
        edge_init,
        edge_init_norm,
        layers,
        head_fc1,
        head_norm,
        head_fc2,
        head_h1_fc1,
        head_h1_norm,
        head_h1_fc2,
        xh_fc1,
        xh_norm,
        xh_fc2,
    })
}

fn build_dummy_v2_bundle(shared: bool, trained: bool) -> NmrGnnBundle {
    let v2 = if shared {
        NmrGnnV2Bundle {
            shared_dual_head: true,
            c13: NmrGnnV2Ensemble {
                hidden_dim: 48,
                edge_dim: 24,
                num_layers: 3,
                node_feat_dim: NODE_FEAT_DIM_V2,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: true,
                has_xh_head: true,
                has_solvent_physics: false,
                sigma_scale: 1.05,
                sigma_scale_h1: 1.15,
                members: (0..3)
                    .map(|k| build_dummy_v2_member(48, 24, 3, true, true, 10 + k * 77).unwrap())
                    .collect(),
            },
            h1: None,
        }
    } else {
        NmrGnnV2Bundle {
            shared_dual_head: false,
            c13: NmrGnnV2Ensemble {
                hidden_dim: 48,
                edge_dim: 24,
                num_layers: 3,
                node_feat_dim: NODE_FEAT_DIM_V2,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: false,
                has_xh_head: false,
                has_solvent_physics: false,
                sigma_scale: 1.05,
                sigma_scale_h1: 1.0,
                members: (0..3)
                    .map(|k| build_dummy_v2_member(48, 24, 3, false, false, 20 + k * 77).unwrap())
                    .collect(),
            },
            h1: Some(NmrGnnV2Ensemble {
                hidden_dim: 40,
                edge_dim: 20,
                num_layers: 3,
                node_feat_dim: NODE_FEAT_DIM_V2,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: false,
                has_xh_head: true,
                has_solvent_physics: false,
                sigma_scale: 1.12,
                sigma_scale_h1: 1.0,
                members: (0..3)
                    .map(|k| build_dummy_v2_member(40, 20, 3, false, true, 300 + k * 77).unwrap())
                    .collect(),
            }),
        }
    };
    let meta = GnnBundleMetadata {
        format: "FERRIC_NMRGNN_V2".to_string(),
        created_utc: "2026-11-30T00:00:00Z".to_string(),
        train_records: 100,
        ..Default::default()
    };
    if trained {
        NmrGnnBundle::new_v2_trained(v2, meta)
    } else {
        NmrGnnBundle::new_v2_untrained(v2, meta)
    }
}

#[test]
fn test_v2_codec_roundtrip_tamper_and_v1_backward_compat() {
    // 1. V1 bundle format backward compatibility via FERRIC_NMRGNN_V1 blob + embedded V2 bundle.
    let v1_bytes = build_dummy_bundle(true).to_bytes().expect("serialize V1");
    let v1_bundle = NmrGnnBundle::from_bytes(&v1_bytes).expect("decode V1 bundle");
    assert_eq!(v1_bundle.version, FERRIC_NMRGNN_VERSION);
    assert!(v1_bundle.weights_trained);
    let asp = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    assert_eq!(v1_bundle.predict_c13(&asp, Some("CDCl3")).unwrap().len(), 9);

    let v2_shipped_bytes = include_bytes!("../data/nmr_gnn_v2.bin");
    let v2_shipped = NmrGnnBundle::from_bytes(v2_shipped_bytes).expect("decode embedded V2 bundle");
    assert_eq!(v2_shipped.version, FERRIC_NMRGNN_VERSION_V2);
    assert!(v2_shipped.weights_trained);
    assert_eq!(
        v2_shipped.predict_c13(&asp, Some("CDCl3")).unwrap().len(),
        9
    );

    // 2. Both shared_dual_head=true and shared_dual_head=false V2 roundtrips + SHA-256 tamper rejection.
    for shared in [true, false] {
        let bundle = build_dummy_v2_bundle(shared, true);
        let bytes = bundle.to_bytes().expect("serialize V2");
        assert_eq!(&bytes[0..8], FERRIC_NMRGNN_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            FERRIC_NMRGNN_VERSION_V2
        );
        let decoded = NmrGnnBundle::from_bytes(&bytes).expect("decode V2");
        assert_eq!(bundle, decoded);

        let mut tampered = bytes.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(matches!(
            NmrGnnBundle::from_bytes(&tampered),
            Err(NmrGnnError::ChecksumMismatch { .. })
        ));

        let untrained = build_dummy_v2_bundle(shared, false);
        let u_bytes = untrained.to_bytes().unwrap();
        let u_dec = NmrGnnBundle::from_bytes(&u_bytes).unwrap();
        assert_eq!(
            u_dec.predict_c13(&asp, Some("CDCl3")),
            Err(NmrGnnError::UntrainedWeights)
        );
        assert_eq!(
            u_dec.predict_h1(&asp, Some("CDCl3")),
            Err(NmrGnnError::UntrainedWeights)
        );
        assert_eq!(
            u_dec
                .predict_c13_with_options(&asp, Some("CDCl3"), true)
                .unwrap()
                .len(),
            9
        );
    }
}

#[test]
fn test_v2_50_permutation_invariance_and_chelate_semantics() {
    // Verify V2 X-H sub-class and H-bond chelate semantic bits.
    let sal = AnalytMol::from_smiles("Oc1ccccc1C=O").expect("salicylaldehyde");
    let f_sal = extract_nmr_graph_features_v2(&sal, Some("CDCl3"));
    let row_sal = |i: usize| &f_sal.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2];
    // Atom 0: phenolic OH -> phenol Ar-OH [45]=1, 6-atom chelate [57]=1, conjugated 6-atom chelate [59]=1, O-acceptor [60]=1
    assert_eq!(row_sal(0)[45], 1.0);
    assert_eq!(row_sal(0)[57], 1.0);
    assert_eq!(row_sal(0)[59], 1.0);
    assert_eq!(row_sal(0)[60], 1.0);
    // Atom 8: carbonyl O -> chelate acceptor [62]=1
    assert_eq!(row_sal(8)[62], 1.0);

    let asp = AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin");
    let f_asp = extract_nmr_graph_features_v2(&asp, Some("DMSO-d6"));
    let row_asp = |i: usize| &f_asp.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2];
    // Atom 12: -COOH OH -> -COOH [44]=1, 4-atom chelate [55]=1
    assert_eq!(row_asp(12)[44], 1.0);
    assert_eq!(row_asp(12)[55], 1.0);

    let sulf = AnalytMol::from_smiles("NS(=O)(=O)c1ccc(N)cc1").expect("sulfanilamide");
    let f_sulf = extract_nmr_graph_features_v2(&sulf, Some("DMSO-d6"));
    let row_sulf = |i: usize| &f_sulf.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2];
    // Atom 0: SO2NH2 -> [50]=1; Atom 8: aniline Ar-NH2 -> [51]=1 (atom 7 is ipso aromatic C)
    assert_eq!(row_sulf(0)[50], 1.0);
    assert_eq!(row_sulf(8)[51], 1.0);

    // 50-permutation invariance across bridged polycycles + chelates + heteroaromatics
    let bundle = build_dummy_v2_bundle(true, true);
    let mols = [
        ("salicylaldehyde", "Oc1ccccc1C=O"),
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("sulfanilamide", "NS(=O)(=O)c1ccc(N)cc1"),
        ("indole", "c1ccc2[nH]ccc2c1"),
        ("adamantane", "C1C2CC3CC1CC(C2)C3"),
        ("cubane", "C12C3C4C1C5C4C3C25"),
        ("quinuclidine", "C1CN2CCC1CC2"),
        ("estrone", "Oc1ccc2c(c1)CCC1C2CCC2(C)C1CCC2=O"),
        ("triptycene", "c1ccc2c(c1)C1c3ccccc3C2c2ccccc12"),
    ];
    for (name, smi) in mols {
        let base = AnalytMol::from(&parse_smiles(smi).unwrap());
        let f_base = try_extract_nmr_graph_features_v2(&base, Some("DMSO-d6")).unwrap();
        let c13_base = bundle.predict_c13(&base, Some("DMSO-d6")).unwrap();
        let h1_base = bundle.predict_h1(&base, Some("DMSO-d6")).unwrap();

        let edge_map = |f: &nmr_core::octet_analyt::nmr_gnn::NmrGraphFeatures,
                        inv_map: Option<&[usize]>| {
            let mut map = std::collections::BTreeMap::new();
            for (ei, &[u, v]) in f.edge_index.iter().enumerate() {
                let mu = inv_map.map_or(u, |m| m[u]);
                let mv = inv_map.map_or(v, |m| m[v]);
                let attr = f.edge_attr[ei * EDGE_FEAT_DIM_V2..(ei + 1) * EDGE_FEAT_DIM_V2].to_vec();
                map.insert((mu, mv), attr);
            }
            map
        };
        let base_edges = edge_map(&f_base, None);

        for seed in 0..50u64 {
            let (perm_mol, old_to_new) = permute_analyt_mol(&base, seed + 101);
            let f_perm = try_extract_nmr_graph_features_v2(&perm_mol, Some("DMSO-d6")).unwrap();
            let mut perm_heavy_to_base = vec![0usize; f_base.num_atoms];
            for old_h in 0..f_base.num_atoms {
                let new_mol_idx = old_to_new[f_base.from_mol[old_h]];
                let new_h = f_perm.to_heavy[new_mol_idx].unwrap();
                perm_heavy_to_base[new_h] = old_h;
                let b_row =
                    &f_base.x_node[old_h * NODE_FEAT_DIM_V2..(old_h + 1) * NODE_FEAT_DIM_V2];
                let p_row =
                    &f_perm.x_node[new_h * NODE_FEAT_DIM_V2..(new_h + 1) * NODE_FEAT_DIM_V2];
                assert_eq!(b_row, p_row, "{name} seed={seed} V2 node {old_h} mismatch");
            }
            assert_eq!(
                base_edges,
                edge_map(&f_perm, Some(&perm_heavy_to_base)),
                "{name} seed={seed} V2 edge mismatch"
            );

            let c13_perm = bundle.predict_c13(&perm_mol, Some("DMSO-d6")).unwrap();
            for pb in &c13_base {
                let target_idx = old_to_new[pb.mol_atom_idx];
                let pp = c13_perm
                    .iter()
                    .find(|x| x.mol_atom_idx == target_idx)
                    .unwrap();
                assert!((pb.mu_ppm - pp.mu_ppm).abs() < 1e-4);
            }
            let h1_perm = bundle.predict_h1(&perm_mol, Some("DMSO-d6")).unwrap();
            for pb in &h1_base {
                let target_idx = old_to_new[pb.mol_atom_idx];
                let pp = h1_perm
                    .iter()
                    .find(|x| x.mol_atom_idx == target_idx)
                    .unwrap();
                assert!((pb.mu_ppm - pp.mu_ppm).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn test_v2_latency_under_5ms_per_mol() {
    // Construct a full-size K=4 shared dual-head V2 bundle (D=136, E=48, L=7) and verify < 5 ms/mol.
    let v2 = NmrGnnV2Bundle {
        shared_dual_head: true,
        c13: NmrGnnV2Ensemble {
            hidden_dim: 136,
            edge_dim: 48,
            num_layers: 7,
            node_feat_dim: NODE_FEAT_DIM_V2,
            edge_feat_dim: EDGE_FEAT_DIM_V2,
            shared_dual_head: true,
            has_xh_head: true,
            has_solvent_physics: false,
            sigma_scale: 1.0,
            sigma_scale_h1: 1.0,
            members: (0..4)
                .map(|k| build_dummy_v2_member(136, 48, 7, true, true, 900 + k * 37).unwrap())
                .collect(),
        },
        h1: None,
    };
    let bundle = NmrGnnBundle::new_v2_trained(v2, GnnBundleMetadata::default());
    let bytes = bundle.to_bytes().unwrap();
    assert!(
        bytes.len() < 2_850_000,
        "K=4 V2 bundle {} bytes exceeds 2.85 MB headroom",
        bytes.len()
    );

    let mols = [
        AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap(),
        AnalytMol::from_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap(),
        AnalytMol::from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1").unwrap(),
        AnalytMol::from_smiles("Oc1ccc2c(c1)CCC1C2CCC2(C)C1CCC2=O").unwrap(),
    ];
    for mol in &mols {
        let _ = bundle.predict_c13(mol, Some("CDCl3")).unwrap();
    }
    let mut feat_ns = 0u128;
    let mut fwd_ns = 0u128;
    let iters = 20usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for mol in &mols {
            let tf = std::time::Instant::now();
            let feat = try_extract_nmr_graph_features_v2(mol, Some("CDCl3")).unwrap();
            feat_ns += tf.elapsed().as_nanos();
            let tm = std::time::Instant::now();
            let _ = bundle.forward_all_heavy_atoms(&feat, true, false).unwrap();
            fwd_ns += tm.elapsed().as_nanos();
        }
    }
    let denom = (iters * mols.len()) as f64;
    let ms_per_mol = (t0.elapsed().as_secs_f64() * 1000.0) / denom;
    let feat_ms = (feat_ns as f64 / 1e6) / denom;
    let fwd_ms = (fwd_ns as f64 / 1e6) / denom;
    eprintln!(
        "V2 K=4 D=136 L=7 bundle={} bytes, total={ms_per_mol:.3} ms/mol (feat={feat_ms:.3}, fwd={fwd_ms:.3})",
        bytes.len()
    );
    let budget_ms = if cfg!(debug_assertions) {
        1500.0
    } else if std::env::var("CI").is_ok() {
        60.0
    } else {
        5.0
    };
    assert!(
        ms_per_mol < budget_ms,
        "V2 inference latency {ms_per_mol:.3} ms/mol >= {budget_ms:.1} ms/mol"
    );
}

#[test]
fn test_v2_analytical_forward_parity() {
    // Compare Rust quantized V2 bundle against an independent f64 reference evaluation
    // using `dequantize_weights()` and standard `f64::exp`/`ln` on salicylaldehyde (C + O-H).
    let ref_linear = |ql: &QuantLinear, xs: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let w = ql.dequantize_weights();
        xs.iter()
            .map(|x| {
                (0..ql.out_dim)
                    .map(|r| {
                        let mut acc = ql.bias[r] as f64;
                        for c in 0..ql.in_dim {
                            acc += (w[r * ql.in_dim + c] as f64) * x[c];
                        }
                        acc
                    })
                    .collect()
            })
            .collect()
    };
    let ref_ln = |ln: &LayerNormParams, xs: &[Vec<f64>]| -> Vec<Vec<f64>> {
        xs.iter()
            .map(|x| {
                let n = x.len() as f64;
                let mean = x.iter().sum::<f64>() / n;
                let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
                let inv_std = 1.0 / (var + 1e-5f64).sqrt();
                (0..x.len())
                    .map(|i| (x[i] - mean) * inv_std * (ln.gamma[i] as f64) + (ln.beta[i] as f64))
                    .collect()
            })
            .collect()
    };
    let ref_silu = |v: f64| -> f64 { v / (1.0 + (-v).exp()) };
    let ref_sig = |v: f64| -> f64 { 1.0 / (1.0 + (-v).exp()) };
    let ref_member = |m: &NmrGnnV2Member,
                      feat: &nmr_core::octet_analyt::nmr_gnn::NmrGraphFeatures,
                      use_h1: bool|
     -> Vec<(f64, f64)> {
        let n = feat.num_atoms;
        let ne = feat.num_edges;
        let nf = m.node_feat_dim;
        let ef = m.edge_feat_dim;
        let x_in: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = feat.x_node[i * nf..(i + 1) * nf]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                row.extend(feat.solvent_onehot.iter().map(|&v| v as f64));
                row
            })
            .collect();
        let mut h: Vec<Vec<f64>> = ref_ln(&m.node_norm, &ref_linear(&m.node_enc, &x_in))
            .into_iter()
            .map(|row| row.into_iter().map(ref_silu).collect())
            .collect();
        let h_0 = h.clone();
        let mut h_2 = h.clone();
        let e_in: Vec<Vec<f64>> = (0..ne)
            .map(|ei| {
                feat.edge_attr[ei * ef..(ei + 1) * ef]
                    .iter()
                    .map(|&v| v as f64)
                    .collect()
            })
            .collect();
        let mut e: Vec<Vec<f64>> = ref_ln(&m.edge_init_norm, &ref_linear(&m.edge_init, &e_in))
            .into_iter()
            .map(|row| row.into_iter().map(ref_silu).collect())
            .collect();
        let mut deg = vec![0.0f64; n];
        for &[_, dst] in &feat.edge_index {
            deg[dst] += 1.0;
        }
        let tap = if m.layers.len() >= 2 { 1 } else { 0 };
        for (li, l) in m.layers.iter().enumerate() {
            let eu = ref_linear(&l.edge_u, &h);
            let ev = ref_linear(&l.edge_v, &h);
            let ee = ref_linear(&l.edge_e, &e);
            let e_pre: Vec<Vec<f64>> = (0..ne)
                .map(|ei| {
                    let [u, v] = feat.edge_index[ei];
                    (0..m.edge_dim)
                        .map(|k| eu[u][k] + ev[v][k] + ee[ei][k])
                        .collect()
                })
                .collect();
            let e_upd = ref_ln(&l.edge_norm, &e_pre);
            for ei in 0..ne {
                for k in 0..m.edge_dim {
                    e[ei][k] += ref_silu(e_upd[ei][k]);
                }
            }
            let gates = ref_linear(&l.gate_e, &e);
            let msgs = ref_linear(&l.msg_e, &e);
            let mut agg = vec![vec![0.0f64; m.hidden_dim]; n];
            for ei in 0..ne {
                let [u, v] = feat.edge_index[ei];
                for c in 0..m.hidden_dim {
                    agg[v][c] += ref_sig(gates[ei][c]) * ref_silu(h[u][c] + msgs[ei][c]);
                }
            }
            let comb: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let idg = 1.0 / deg[i].max(1.0);
                    (0..m.hidden_dim)
                        .map(|c| {
                            (1.0 + l.eps as f64) * h[i][c]
                                + agg[i][c]
                                + (l.alpha_mean[c] as f64) * agg[i][c] * idg
                        })
                        .collect()
                })
                .collect();
            let z1: Vec<Vec<f64>> = ref_ln(&l.norm1, &ref_linear(&l.mlp1, &comb))
                .into_iter()
                .map(|row| row.into_iter().map(ref_silu).collect())
                .collect();
            let z2 = ref_ln(&l.norm2, &ref_linear(&l.mlp2, &z1));
            for i in 0..n {
                for c in 0..m.hidden_dim {
                    h[i][c] += z2[i][c];
                }
            }
            if li == tap {
                h_2 = h.clone();
            }
        }
        let jk: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row = Vec::new();
                row.extend_from_slice(&h_0[i]);
                row.extend_from_slice(&h_2[i]);
                row.extend_from_slice(&h[i]);
                row.extend(feat.solvent_onehot.iter().map(|&v| v as f64));
                row
            })
            .collect();
        let (fc1, hn, fc2) = if use_h1 && m.shared_dual_head {
            (
                m.head_h1_fc1.as_ref().unwrap(),
                m.head_h1_norm.as_ref().unwrap(),
                m.head_h1_fc2.as_ref().unwrap(),
            )
        } else {
            (&m.head_fc1, &m.head_norm, &m.head_fc2)
        };
        let hh: Vec<Vec<f64>> = ref_ln(hn, &ref_linear(fc1, &jk))
            .into_iter()
            .map(|row| row.into_iter().map(ref_silu).collect())
            .collect();
        let mut out = ref_linear(fc2, &hh);
        if m.has_xh_head && (!m.shared_dual_head || use_h1) {
            let xh_in: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let mut row = hh[i].clone();
                    row.extend(
                        feat.x_node[i * nf + 44..i * nf + 63]
                            .iter()
                            .map(|&v| v as f64),
                    );
                    row.extend(feat.solvent_onehot.iter().map(|&v| v as f64));
                    row
                })
                .collect();
            let xh_h: Vec<Vec<f64>> = ref_ln(
                m.xh_norm.as_ref().unwrap(),
                &ref_linear(m.xh_fc1.as_ref().unwrap(), &xh_in),
            )
            .into_iter()
            .map(|row| row.into_iter().map(ref_silu).collect())
            .collect();
            let xh_d = ref_linear(m.xh_fc2.as_ref().unwrap(), &xh_h);
            for i in 0..n {
                if feat.x_node[i * nf] < 0.5 {
                    out[i][0] += xh_d[i][0];
                    out[i][1] += xh_d[i][1];
                }
            }
        }
        out.into_iter()
            .map(|o| (o[0], (1.0 + o[1].exp()).ln() + 1e-3f64))
            .collect()
    };

    let bundle = build_dummy_v2_bundle(true, true);
    let sal = AnalytMol::from_smiles("Oc1ccccc1C=O").unwrap();
    let feat = try_extract_nmr_graph_features_v2(&sal, Some("DMSO-d6")).unwrap();
    let v2 = bundle.v2.as_ref().unwrap();
    for (is_c13, use_h1, scale) in [
        (true, false, v2.c13.sigma_scale as f64),
        (false, true, v2.c13.sigma_scale_h1 as f64),
    ] {
        let rust_preds = bundle
            .forward_all_heavy_atoms(&feat, is_c13, false)
            .unwrap();
        let ref_members: Vec<Vec<(f64, f64)>> = v2
            .c13
            .members
            .iter()
            .map(|m| ref_member(m, &feat, use_h1))
            .collect();
        let k = ref_members.len() as f64;
        for (i, rp) in rust_preds.iter().enumerate() {
            let mu_ref = ref_members.iter().map(|rm| rm[i].0).sum::<f64>() / k;
            let alea = ref_members
                .iter()
                .map(|rm| (rm[i].1 * scale).powi(2))
                .sum::<f64>()
                / k;
            let epi = ref_members
                .iter()
                .map(|rm| (rm[i].0 - mu_ref).powi(2))
                .sum::<f64>()
                / k;
            let sd_ref = (alea + epi).sqrt();
            assert!(
                (rp.mu_ppm - mu_ref).abs() < 1e-4,
                "atom {i} is_c13={is_c13} mu diff: {} vs {}",
                rp.mu_ppm,
                mu_ref
            );
            assert!(
                (rp.sd_ppm - sd_ref).abs() < 1e-4,
                "atom {i} is_c13={is_c13} sd diff: {} vs {}",
                rp.sd_ppm,
                sd_ref
            );
        }
    }
}

#[test]
fn test_v2_sigma_scale_h1_xh_scales_only_xh_atoms() {
    // Metadata JSON without `sigma_scale_h1_xh` must default to 1.0 cleanly.
    let legacy_json = r#"{"format":"FERRIC_NMRGNN_V2","provenance":"p","created_utc":"t","train_records":1,"val_mae_c13":null,"val_mae_h1":null,"solvent_names":["CDCl3"]}"#;
    let parsed_meta: GnnBundleMetadata =
        serde_json::from_str(legacy_json).expect("legacy metadata");
    assert_eq!(parsed_meta.sigma_scale_h1_xh, 1.0);

    let b1 = build_dummy_v2_bundle(true, true);
    let mut b2 = b1.clone();
    b2.metadata.sigma_scale_h1_xh = 2.25;
    let bytes2 = b2.to_bytes().expect("serialize with sigma_scale_h1_xh");
    let dec2 = NmrGnnBundle::from_bytes(&bytes2).expect("decode with sigma_scale_h1_xh");
    assert!((dec2.metadata.sigma_scale_h1_xh - 2.25).abs() < 1e-6);

    let sal = AnalytMol::from_smiles("Oc1ccccc1C=O").unwrap();
    let feat = try_extract_nmr_graph_features_v2(&sal, Some("DMSO-d6")).unwrap();

    // 13C must be unaffected by sigma_scale_h1_xh
    let c13_1 = b1.forward_all_heavy_atoms(&feat, true, false).unwrap();
    let c13_2 = dec2.forward_all_heavy_atoms(&feat, true, false).unwrap();
    for (p1, p2) in c13_1.iter().zip(c13_2.iter()) {
        assert!((p1.sd_ppm - p2.sd_ppm).abs() < 1e-12);
    }

    // 1H: C-H (x_node[0] >= 0.5) unchanged, X-H (atom 0, O) scaled by 2.25
    let h1_1 = b1.forward_all_heavy_atoms(&feat, false, false).unwrap();
    let h1_2 = dec2.forward_all_heavy_atoms(&feat, false, false).unwrap();
    for (i, (p1, p2)) in h1_1.iter().zip(h1_2.iter()).enumerate() {
        assert!((p1.mu_ppm - p2.mu_ppm).abs() < 1e-12);
        if p1.element == "C" {
            assert!(
                (p1.sd_ppm - p2.sd_ppm).abs() < 1e-12,
                "C atom {i} sd_ppm should not scale"
            );
        } else {
            assert!(
                (p2.sd_ppm - p1.sd_ppm * 2.25).abs() < 1e-6,
                "X-H atom {i} ({}) sd_ppm={} expected {}",
                p1.element,
                p2.sd_ppm,
                p1.sd_ppm * 2.25
            );
        }
    }

    // Invalid sigma_scale_h1_xh <= 0 must be rejected
    let mut bad = b1;
    bad.metadata.sigma_scale_h1_xh = 0.0;
    let bad_bytes = bad.to_bytes().expect("serialize bad");
    assert!(NmrGnnBundle::from_bytes(&bad_bytes).is_err());
}

fn shuffle_v2000_mol_text(mol_txt: &str, seed: u64) -> (String, Vec<usize>) {
    let lines: Vec<&str> = mol_txt.lines().collect();
    assert!(lines.len() >= 4);
    let counts = lines[3];
    let n_atoms: usize = counts[0..3].trim().parse().unwrap();
    let n_bonds: usize = counts[3..6].trim().parse().unwrap();

    let mut s = seed ^ 0x517c_c1b7_2722_0a95;
    let mut next_rand = || -> u64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };

    let mut atom_perm: Vec<usize> = (0..n_atoms).collect();
    for i in (1..n_atoms).rev() {
        let j = (next_rand() as usize) % (i + 1);
        atom_perm.swap(i, j);
    }
    let mut old_to_new = vec![0usize; n_atoms];
    for (new_i, &old_i) in atom_perm.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }

    let mut bond_perm: Vec<usize> = (0..n_bonds).collect();
    for i in (1..n_bonds).rev() {
        let j = (next_rand() as usize) % (i + 1);
        bond_perm.swap(i, j);
    }

    let mut out = String::new();
    for l in &lines[0..4] {
        out.push_str(l);
        out.push('\n');
    }
    for &old_i in &atom_perm {
        out.push_str(lines[4 + old_i]);
        out.push('\n');
    }
    for &old_bi in &bond_perm {
        let bline = lines[4 + n_atoms + old_bi];
        let a1: usize = bline[0..3].trim().parse().unwrap();
        let a2: usize = bline[3..6].trim().parse().unwrap();
        let na1 = old_to_new[a1 - 1] + 1;
        let na2 = old_to_new[a2 - 1] + 1;
        let (wa, wb) = if (next_rand() & 1) == 1 {
            (na2, na1)
        } else {
            (na1, na2)
        };
        out.push_str(&format!("{:>3}{:>3}{}\n", wa, wb, &bline[6..]));
    }
    for &l in &lines[4 + n_atoms + n_bonds..] {
        if let Some(prefix) = ["M  CHG", "M  ISO", "M  RAD"]
            .into_iter()
            .find(|p| l.starts_with(p))
        {
            let toks: Vec<&str> = l[prefix.len()..].split_whitespace().collect();
            if let Some(cnt_str) = toks.first() {
                if let Ok(cnt) = cnt_str.parse::<usize>() {
                    let mut rebuilt = format!("{prefix}{cnt:>3}");
                    for k in 0..cnt {
                        let old_num: usize = toks[1 + 2 * k].parse().unwrap();
                        let val: i32 = toks[1 + 2 * k + 1].parse().unwrap();
                        let new_num = old_to_new[old_num - 1] + 1;
                        rebuilt.push_str(&format!(" {new_num:>3} {val:>3}"));
                    }
                    out.push_str(&rebuilt);
                    out.push('\n');
                    continue;
                }
            }
        }
        out.push_str(l);
        out.push('\n');
    }
    (out, old_to_new)
}

#[test]
fn test_r2_p1_1_parser_to_gnn_v2_24_molfile_shuffles_and_kekule_invariance() {
    let shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("shipped V2");

    // All 6 R2-P1-1 verdict molecules + ellipticine + 5 non-dev polycycles,
    // each with aromatic SMILES and Kekule SMILES.
    let cases = [
        (
            "9-aminoacridine",
            "Nc1c2ccccc2nc2ccccc12",
            "NC1=C2C=CC=CC2=NC2=CC=CC=C12",
            14usize,
        ),
        (
            "9-nitroanthracene",
            "[O-][N+](=O)c1c2ccccc2cc2ccccc12",
            "[O-][N+](=O)C1=C2C=CC=CC2=CC2=CC=CC=C12",
            14,
        ),
        (
            "9-bromoanthracene",
            "Brc1c2ccccc2cc2ccccc12",
            "BrC1=C2C=CC=CC2=CC2=CC=CC=C12",
            14,
        ),
        (
            "9-methylacridine",
            "Cc1c2ccccc2nc2ccccc12",
            "CC1=C2C=CC=CC2=NC2=CC=CC=C12",
            14,
        ),
        (
            "anthracene-9-carboxylic_acid",
            "O=C(O)c1c2ccccc2cc2ccccc12",
            "O=C(O)C1=C2C=CC=CC2=CC2=CC=CC=C12",
            14,
        ),
        (
            "1,10-phenanthroline",
            "c1cnc2c(c1)ccc1cccnc12",
            "C1=CC=C2C(=N1)C1=NC=CC=C1C=C2",
            14,
        ),
        (
            "ellipticine",
            "Cc1c2ccncc2c(C)c2c1[nH]c1ccccc12",
            "C=12C3=CC=CC=C3NC2=C(C)C=4C(C=1C)=CN=CC=4",
            17,
        ),
        (
            "carbazole",
            "c1ccc2c(c1)[nH]c1ccccc21",
            "C1=CC=C2C(=C1)NC1=CC=CC=C21",
            13,
        ),
        (
            "acridone",
            "O=c1c2ccccc2[nH]c2ccccc12",
            "O=C1C2=CC=CC=C2NC2=CC=CC=C12",
            14,
        ),
        (
            "phenazine",
            "c1ccc2nc3ccccc3nc2c1",
            "C1=CC=C2N=C3C=CC=CC3=NC2=C1",
            14,
        ),
        (
            "pyrene",
            "c1cc2ccc3cccc4ccc(c1)c2c34",
            "C1=CC2=CC=C3C=CC=C4C=CC(=C1)C2=C34",
            16,
        ),
        (
            "chrysene",
            "c1ccc2c(c1)ccc1c2ccc2ccccc12",
            "C1=CC=C2C(=C1)C=CC1=C2C=CC2=CC=CC=C12",
            18,
        ),
    ];

    type SortedShiftSummary = (Vec<(f64, f64)>, Vec<(f64, f64)>);

    let sorted_c13_h1 = |amol: &AnalytMol| -> SortedShiftSummary {
        let mut c13: Vec<(f64, f64)> = shipped
            .predict_c13(amol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| (p.mu_ppm, p.sd_ppm))
            .collect();
        let mut h1: Vec<(f64, f64)> = shipped
            .predict_h1(amol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| (p.mu_ppm, p.sd_ppm))
            .collect();
        c13.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        h1.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        (c13, h1)
    };

    for (name, smi_arom, smi_kek, expected_arom_atoms) in cases {
        let mut omol_arom = parse_smiles(smi_arom).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut omol_kek = parse_smiles(smi_kek).unwrap_or_else(|e| panic!("{name} kek: {e}"));
        clean_2d(&mut omol_arom);
        clean_2d(&mut omol_kek);

        let arom_a = perceive_aromaticity(&omol_arom);
        let arom_k = perceive_aromaticity(&omol_kek);
        assert_eq!(
            arom_a.aromatic_atoms.iter().filter(|&&b| b).count(),
            expected_arom_atoms,
            "{name} aromatic SMILES aromatic atom count"
        );
        assert_eq!(
            arom_k.aromatic_atoms.iter().filter(|&&b| b).count(),
            expected_arom_atoms,
            "{name} Kekule SMILES aromatic atom count"
        );

        let amol_cli_arom = AnalytMol::from(&omol_arom);
        let amol_cli_kek = AnalytMol::from(&omol_kek);
        let amol_1d_arom = AnalytMol::from_smiles(smi_arom).unwrap();
        let amol_1d_kek = AnalytMol::from_smiles(smi_kek).unwrap();

        assert_eq!(
            amol_1d_arom.aromatic_atoms().iter().filter(|&&b| b).count(),
            expected_arom_atoms,
            "{name} AnalytMol::from_smiles aromatic count"
        );
        assert_eq!(
            amol_1d_kek.aromatic_atoms().iter().filter(|&&b| b).count(),
            expected_arom_atoms,
            "{name} AnalytMol::from_smiles Kekule aromatic count"
        );

        let base_mol_txt = write_mol_v2000(&omol_kek).unwrap();
        let base_from_mol = AnalytMol::from(&read_mol(&base_mol_txt).unwrap());
        let base_feat = try_extract_nmr_graph_features_v2(&base_from_mol, Some("DMSO-d6")).unwrap();
        let base_c13 = shipped
            .predict_c13(&base_from_mol, Some("DMSO-d6"))
            .unwrap();
        let base_h1 = shipped.predict_h1(&base_from_mol, Some("DMSO-d6")).unwrap();
        let base_sorted = sorted_c13_h1(&base_from_mol);

        // Compare CLI SMILES (arom & kek) and 1D Suite SMILES (arom & kek) against Molfile baseline.
        for (label, variant) in [
            ("cli_arom", &amol_cli_arom),
            ("cli_kek", &amol_cli_kek),
            ("1d_arom", &amol_1d_arom),
            ("1d_kek", &amol_1d_kek),
        ] {
            let var_sorted = sorted_c13_h1(variant);
            assert_eq!(
                base_sorted.0.len(),
                var_sorted.0.len(),
                "{name} {label} 13C len"
            );
            assert_eq!(
                base_sorted.1.len(),
                var_sorted.1.len(),
                "{name} {label} 1H len"
            );
            for (k, ((bmu, bsd), (vmu, vsd))) in
                base_sorted.0.iter().zip(var_sorted.0.iter()).enumerate()
            {
                assert!(
                    (bmu - vmu).abs() < 1e-12 && (bsd - vsd).abs() < 1e-12,
                    "{name} {label} 13C[{k}] diverged: ({bmu}, {bsd}) vs ({vmu}, {vsd})"
                );
            }
            for (k, ((bmu, bsd), (vmu, vsd))) in
                base_sorted.1.iter().zip(var_sorted.1.iter()).enumerate()
            {
                assert!(
                    (bmu - vmu).abs() < 1e-12 && (bsd - vsd).abs() < 1e-12,
                    "{name} {label} 1H[{k}] diverged: ({bmu}, {bsd}) vs ({vmu}, {vsd})"
                );
            }
        }

        // 24 shuffled Molfile atom+bond orderings BEFORE parsing.
        let edge_map = |f: &nmr_core::octet_analyt::nmr_gnn::NmrGraphFeatures,
                        inv_map: Option<&[usize]>| {
            let mut map = std::collections::BTreeMap::new();
            for (ei, &[u, v]) in f.edge_index.iter().enumerate() {
                let mu = inv_map.map_or(u, |m| m[u]);
                let mv = inv_map.map_or(v, |m| m[v]);
                let attr = f.edge_attr[ei * EDGE_FEAT_DIM_V2..(ei + 1) * EDGE_FEAT_DIM_V2].to_vec();
                map.insert((mu, mv), attr);
            }
            map
        };
        let base_edges = edge_map(&base_feat, None);

        for seed in 0..24u64 {
            let (shuf_txt, old_to_new) = shuffle_v2000_mol_text(&base_mol_txt, seed + 1);
            let parsed = read_mol(&shuf_txt).unwrap();
            let shuf_amol = AnalytMol::from(&parsed);
            let shuf_feat = try_extract_nmr_graph_features_v2(&shuf_amol, Some("DMSO-d6")).unwrap();

            assert_eq!(base_feat.num_atoms, shuf_feat.num_atoms);
            assert_eq!(base_feat.num_edges, shuf_feat.num_edges);

            let mut shuf_heavy_to_base = vec![0usize; base_feat.num_atoms];
            for old_h in 0..base_feat.num_atoms {
                let new_mol_idx = old_to_new[base_feat.from_mol[old_h]];
                let new_h = shuf_feat.to_heavy[new_mol_idx].unwrap();
                shuf_heavy_to_base[new_h] = old_h;

                let b_row =
                    &base_feat.x_node[old_h * NODE_FEAT_DIM_V2..(old_h + 1) * NODE_FEAT_DIM_V2];
                let s_row =
                    &shuf_feat.x_node[new_h * NODE_FEAT_DIM_V2..(new_h + 1) * NODE_FEAT_DIM_V2];
                assert_eq!(
                    b_row, s_row,
                    "{name} Molfile shuffle seed={seed} node {old_h} V2 feature mismatch"
                );
            }
            assert_eq!(
                base_edges,
                edge_map(&shuf_feat, Some(&shuf_heavy_to_base)),
                "{name} Molfile shuffle seed={seed} V2 edge feature mismatch"
            );

            let shuf_c13 = shipped.predict_c13(&shuf_amol, Some("DMSO-d6")).unwrap();
            for pb in &base_c13 {
                let target_idx = old_to_new[pb.mol_atom_idx];
                let pp = shuf_c13
                    .iter()
                    .find(|x| x.mol_atom_idx == target_idx)
                    .unwrap();
                assert!(
                    (pb.mu_ppm - pp.mu_ppm).abs() < 1e-12 && (pb.sd_ppm - pp.sd_ppm).abs() < 1e-12,
                    "{name} seed={seed} 13C diverged: ({}, {}) vs ({}, {})",
                    pb.mu_ppm,
                    pb.sd_ppm,
                    pp.mu_ppm,
                    pp.sd_ppm
                );
            }
            let shuf_h1 = shipped.predict_h1(&shuf_amol, Some("DMSO-d6")).unwrap();
            for pb in &base_h1 {
                let target_idx = old_to_new[pb.mol_atom_idx];
                let pp = shuf_h1
                    .iter()
                    .find(|x| x.mol_atom_idx == target_idx)
                    .unwrap();
                assert!(
                    (pb.mu_ppm - pp.mu_ppm).abs() < 1e-12 && (pb.sd_ppm - pp.sd_ppm).abs() < 1e-12,
                    "{name} seed={seed} 1H diverged: ({}, {}) vs ({}, {})",
                    pb.mu_ppm,
                    pb.sd_ppm,
                    pp.mu_ppm,
                    pp.sd_ppm
                );
            }
        }
    }
}

#[test]
fn test_p2_11_cyclooctene_molfile_and_unspecified_double_bonds() {
    // 1. (E)-cyclooctene preserves E through clean_2d, V2000/V3000 Molfile export & re-import, and canonical SMILES.
    let e_cyc = parse_smiles("C1/C=C/CCCCC1").expect("(E)-cyclooctene");
    assert_eq!(
        perceive_cip(&e_cyc)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );

    let mut e_cyc_2d = e_cyc.clone();
    clean_2d(&mut e_cyc_2d);
    assert_eq!(
        perceive_cip(&e_cyc_2d)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );

    let v2k_from_2d = write_mol_v2000(&e_cyc_2d).unwrap();
    let rt_v2k_2d = read_mol(&v2k_from_2d).unwrap();
    assert_eq!(
        perceive_cip(&rt_v2k_2d)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E],
        "(E)-cyclooctene must preserve E through clean_2d -> V2000 -> read_mol"
    );

    let v2k_direct = write_mol_v2000(&e_cyc).unwrap();
    let rt_v2k_direct = read_mol(&v2k_direct).unwrap();
    assert_eq!(
        perceive_cip(&rt_v2k_direct)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E],
        "(E)-cyclooctene must preserve E through direct V2000 -> read_mol"
    );

    let v3k = write_mol_v3000(&e_cyc_2d);
    let rt_v3k = read_mol(&v3k).unwrap();
    assert_eq!(
        perceive_cip(&rt_v3k)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E],
        "(E)-cyclooctene must preserve E through V3000 -> read_mol"
    );

    let can_smi = write_canonical_smiles(&e_cyc_2d);
    let rt_smi = parse_smiles(&can_smi).unwrap();
    assert_eq!(
        perceive_cip(&rt_smi)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::E]
    );

    let f_e_cyc = extract_nmr_graph_features(&AnalytMol::from(&rt_v2k_2d), Some("CDCl3"));
    assert!(
        (0..f_e_cyc.num_edges).any(|e| f_e_cyc.edge_attr[e * EDGE_FEAT_DIM + 12] > 0.5),
        "(E)-cyclooctene after Molfile roundtrip must mark GNN E feature [12]"
    );
    assert!(
        !(0..f_e_cyc.num_edges).any(|e| f_e_cyc.edge_attr[e * EDGE_FEAT_DIM + 13] > 0.5),
        "(E)-cyclooctene after Molfile roundtrip must not mark Z feature [13]"
    );

    // (Z)-cyclooctene stays Z through Molfile export & re-import.
    let mut z_cyc = parse_smiles("C1/C=C\\CCCCC1").expect("(Z)-cyclooctene");
    clean_2d(&mut z_cyc);
    let rt_z = read_mol(&write_mol_v2000(&z_cyc).unwrap()).unwrap();
    assert_eq!(
        perceive_cip(&rt_z)
            .bonds
            .values()
            .copied()
            .collect::<Vec<_>>(),
        vec![CipBondDescriptor::Z]
    );

    // 2. Unspecified double bonds stay unspecified across CLI SMILES path and 1D Suite AnalytMol::from_smiles.
    let shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("shipped V2");
    for (smi_a, smi_b) in [
        ("CC=CC", "C(C)=CC"),
        ("CC=C(C)Cl", "ClC(C)=CC"),
        ("C1=CCCCCCC1", "C1CCC=CCCC1"),
    ] {
        let mut ma = parse_smiles(smi_a).unwrap();
        let mut mb = parse_smiles(smi_b).unwrap();
        assert!(ma
            .bonds
            .iter()
            .any(|b| b.double_geometry == DoubleBondGeometry::Either));
        assert!(mb
            .bonds
            .iter()
            .any(|b| b.double_geometry == DoubleBondGeometry::Either));
        clean_2d(&mut ma);
        clean_2d(&mut mb);
        assert!(
            perceive_cip(&ma).bonds.is_empty(),
            "{smi_a} must stay unspecified"
        );
        assert!(
            perceive_cip(&mb).bonds.is_empty(),
            "{smi_b} must stay unspecified"
        );

        let cli_a = AnalytMol::from(&ma);
        let cli_b = AnalytMol::from(&mb);
        let suite_a = AnalytMol::from_smiles(smi_a).unwrap();
        let suite_b = AnalytMol::from_smiles(smi_b).unwrap();
        for amol in [&cli_a, &cli_b, &suite_a, &suite_b] {
            assert!(amol.perceive_cip_stereo().bond_ez.is_empty());
            assert!(amol.bonds.iter().any(|b| b.stereo == BondStereoTag::Either));
            let f = extract_nmr_graph_features(amol, Some("CDCl3"));
            assert!(!(0..f.num_edges).any(|e| f.edge_attr[e * EDGE_FEAT_DIM + 12] > 0.5));
            assert!(!(0..f.num_edges).any(|e| f.edge_attr[e * EDGE_FEAT_DIM + 13] > 0.5));
        }

        // Permuting AnalytMol (clearing smiles_neighbor_order) must still keep unspecified double bond unspecified!
        let (perm_suite_a, _) = permute_analyt_mol(&suite_a, 123);
        assert!(perm_suite_a.perceive_cip_stereo().bond_ez.is_empty());

        let mut p_cli: Vec<f64> = shipped
            .predict_c13(&cli_a, Some("CDCl3"))
            .unwrap()
            .into_iter()
            .map(|p| p.mu_ppm)
            .collect();
        let mut p_suite: Vec<f64> = shipped
            .predict_c13(&suite_b, Some("CDCl3"))
            .unwrap()
            .into_iter()
            .map(|p| p.mu_ppm)
            .collect();
        p_cli.sort_by(|x, y| x.total_cmp(y));
        p_suite.sort_by(|x, y| x.total_cmp(y));
        assert_eq!(p_cli.len(), p_suite.len());
        for (x, y) in p_cli.iter().zip(p_suite.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    // Non-stereogenic double bonds (e.g. carbonyls, terminal alkenes, cyclohexene) must NOT get Either.
    for non_stereo in ["CC(=O)O", "C=CC", "C1=CCCCC1"] {
        let mol = parse_smiles(non_stereo).unwrap();
        assert!(
            mol.bonds
                .iter()
                .all(|b| b.double_geometry != DoubleBondGeometry::Either),
            "{non_stereo} must not mark non-stereogenic double bond as Either"
        );
    }
}

#[test]
fn test_p2_8_solvent_parsing_edge_cases() {
    assert_eq!(solvent_to_index(Some("hexafluoroacetone")), 6);
    assert_eq!(
        solvent_to_index(Some("Hexafluoroacetone sesquideuterate")),
        6
    );
    assert_eq!(solvent_to_index(Some("acetylacetone")), 6);
    assert_eq!(solvent_to_index(Some("Acetylacetone-d2")), 6);

    assert_eq!(solvent_to_index(Some("CDCl3 w/ 0.03% v/v TMS")), 0);
    assert_eq!(solvent_to_index(Some("CDCl3 (0.03% v/v TMS)")), 0);
    assert_eq!(solvent_to_index(Some("CDCl3 / 0.03% v/v TMS")), 0);
    assert_eq!(solvent_to_index(Some("CDCl3 w/ 0.05% w/v TMS")), 0);
    assert_eq!(solvent_to_index(Some("DMSO-d6 w/ 0.05% w/w TMS")), 1);
    assert_eq!(solvent_to_index(Some("D2O w/ 0.1% v/v DSS")), 3);

    assert_eq!(solvent_to_index(Some("heavy water")), 3);
    assert_eq!(solvent_to_index(Some("deuterated water")), 3);
    assert_eq!(solvent_to_index(Some("water-d2")), 3);
    assert_eq!(solvent_to_index(Some("2H2O")), 3);
    assert_eq!(solvent_to_index(Some("90% H2O/10% D2O")), 6);
    assert_eq!(solvent_to_index(Some("90% H2O / 10% 2H2O")), 6);

    assert_eq!(solvent_to_index(Some("CD4O")), 2);
    assert_eq!(solvent_to_index(Some("CD3OH")), 2);
}

#[test]
fn test_p2_12_fail_closed_head_bias_and_sigma_scale_bounds() {
    // Shipped nmr_gnn_v2.bin must remain valid.
    let shipped = NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin"))
        .expect("shipped nmr_gnn_v2.bin must pass P2-12 validation");
    shipped.v2.as_ref().unwrap().validate(true).unwrap();

    // 1. Custom V1 bundle with head_fc2 bias = 1e5 must fail validate() and from_bytes().
    let mut bad_v1_bias = build_dummy_bundle(true);
    bad_v1_bias.c13.members[0].head_fc2.bias[0] = 1e5;
    assert!(bad_v1_bias.c13.validate(true).is_err());
    let bad_v1_bytes = resign_bundle_bytes(bad_v1_bias.to_bytes().unwrap());
    assert!(matches!(
        NmrGnnBundle::from_bytes(&bad_v1_bytes),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    // 2. Custom V2 bundle with head_fc2, head_h1_fc2, or xh_fc2 bias = 1e5 must fail validate() and from_bytes().
    let mut bad_v2_c13_bias = build_dummy_v2_bundle(true, true);
    bad_v2_c13_bias.v2.as_mut().unwrap().c13.members[0]
        .head_fc2
        .bias[0] = 1e5;
    assert!(bad_v2_c13_bias.v2.as_ref().unwrap().validate(true).is_err());
    assert!(bad_v2_c13_bias.to_bytes().is_err());

    // Also verify from_bytes() rejects a custom-crafted binary bundle whose head_fc2 bias is 1e5.
    let mut sentinel_v2 = build_dummy_v2_bundle(true, true);
    let sentinel_bias = 777.125f32;
    sentinel_v2.v2.as_mut().unwrap().c13.members[0]
        .head_fc2
        .bias[0] = sentinel_bias;
    let mut patched_bias_bytes = sentinel_v2.to_bytes().unwrap();
    let needle = sentinel_bias.to_le_bytes();
    let pos = patched_bias_bytes
        .windows(4)
        .rposition(|w| w == needle)
        .expect("locate sentinel bias in payload");
    patched_bias_bytes[pos..pos + 4].copy_from_slice(&1e5f32.to_le_bytes());
    let patched_bias_bytes = resign_bundle_bytes(patched_bias_bytes);
    assert!(matches!(
        NmrGnnBundle::from_bytes(&patched_bias_bytes),
        Err(NmrGnnError::InvalidFormat(_))
    ));

    let mut bad_v2_h1_bias = build_dummy_v2_bundle(true, true);
    bad_v2_h1_bias.v2.as_mut().unwrap().c13.members[0]
        .head_h1_fc2
        .as_mut()
        .unwrap()
        .bias[0] = -1e5;
    assert!(bad_v2_h1_bias.v2.as_ref().unwrap().validate(true).is_err());

    let mut bad_v2_xh_bias = build_dummy_v2_bundle(true, true);
    bad_v2_xh_bias.v2.as_mut().unwrap().c13.members[0]
        .xh_fc2
        .as_mut()
        .unwrap()
        .bias[0] = 1e5;
    assert!(bad_v2_xh_bias.v2.as_ref().unwrap().validate(true).is_err());

    // 3. Too-small (< 1e-3) or too-large (> 1e3) sigma_scale / sigma_scale_h1 / sigma_scale_h1_xh must fail.
    for bad_scale in [1e-4f32, 1001.0f32] {
        let mut b_sig = build_dummy_v2_bundle(true, true);
        b_sig.v2.as_mut().unwrap().c13.sigma_scale = bad_scale;
        assert!(b_sig.v2.as_ref().unwrap().validate(true).is_err());
        assert!(b_sig.to_bytes().is_err());

        let mut b_sig_patch = build_dummy_v2_bundle(true, true);
        let s_marker = 13.375f32;
        b_sig_patch.v2.as_mut().unwrap().c13.sigma_scale = s_marker;
        let mut raw_sig = b_sig_patch.to_bytes().unwrap();
        let spos = raw_sig
            .windows(4)
            .position(|w| w == s_marker.to_le_bytes())
            .expect("locate sigma_scale in payload");
        raw_sig[spos..spos + 4].copy_from_slice(&bad_scale.to_le_bytes());
        let raw_sig = resign_bundle_bytes(raw_sig);
        assert!(NmrGnnBundle::from_bytes(&raw_sig).is_err());

        let mut b_sig_h1 = build_dummy_v2_bundle(true, true);
        b_sig_h1.v2.as_mut().unwrap().c13.sigma_scale_h1 = bad_scale;
        assert!(b_sig_h1.v2.as_ref().unwrap().validate(true).is_err());
        assert!(b_sig_h1.to_bytes().is_err());

        let mut b_sig_xh = build_dummy_v2_bundle(true, true);
        b_sig_xh.metadata.sigma_scale_h1_xh = bad_scale;
        let raw_xh = resign_bundle_bytes(b_sig_xh.to_bytes().unwrap());
        assert!(NmrGnnBundle::from_bytes(&raw_xh).is_err());
    }
}

fn assert_kekule_variants_invariant(cases: &[(&str, &[&str], bool)]) {
    use nmr_core::octet_analyt::nmr_predict::{
        predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPredictorMode,
    };

    let shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("shipped V2");

    let sorted_shifts = |amol: &AnalytMol, mode: NmrPredictorMode| {
        let opts = NmrPredictOptions {
            mode,
            ..Default::default()
        };
        let mut c13: Vec<(f64, f64)> =
            predict_nmr_with_options(amol, NmrNucleus::C13, Some("CDCl3"), &opts)
                .signals
                .into_iter()
                .map(|s| (s.shift_ppm, s.sd_ppm))
                .collect();
        let mut h1: Vec<(f64, f64)> =
            predict_nmr_with_options(amol, NmrNucleus::H1, Some("CDCl3"), &opts)
                .signals
                .into_iter()
                .map(|s| (s.shift_ppm, s.sd_ppm))
                .collect();
        c13.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        h1.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        (c13, h1)
    };

    for &(name, variants, gnn_in_domain) in cases {
        let mut cli_amols: Vec<(String, AnalytMol)> = Vec::new();
        let mut oned_amols: Vec<(String, AnalytMol)> = Vec::new();
        for (vi, &smi) in variants.iter().enumerate() {
            let mut omol = parse_smiles(smi).unwrap_or_else(|e| panic!("{name}[{vi}]: {e}"));
            clean_2d(&mut omol);
            cli_amols.push((format!("cli_smiles[{vi}]"), AnalytMol::from(&omol)));
            oned_amols.push((
                format!("1d_smiles[{vi}]"),
                AnalytMol::from_smiles(smi).unwrap_or_else(|e| panic!("{name}[{vi}] 1d: {e}")),
            ));
            let mol_txt = write_mol_v2000(&omol).unwrap();
            for seed in 0..4u64 {
                let (shuf_txt, _) = shuffle_v2000_mol_text(&mol_txt, seed + 1);
                let parsed = read_mol(&shuf_txt).unwrap();
                cli_amols.push((format!("mol_shuf[{vi},{seed}]"), AnalytMol::from(&parsed)));
            }
        }

        // Verify V2 graph feature multiset invariance across ALL variants (CLI + 1D + Molfile shuffles).
        let base_feat = try_extract_nmr_graph_features_v2(&cli_amols[0].1, Some("CDCl3")).unwrap();
        let mut base_rows: Vec<Vec<u32>> = (0..base_feat.num_atoms)
            .map(|i| {
                base_feat.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2]
                    .iter()
                    .map(|&v| v.to_bits())
                    .collect()
            })
            .collect();
        base_rows.sort();

        for (vlabel, amol) in cli_amols.iter().skip(1).chain(oned_amols.iter()) {
            let feat = try_extract_nmr_graph_features_v2(amol, Some("CDCl3")).unwrap();
            let mut rows: Vec<Vec<u32>> = (0..feat.num_atoms)
                .map(|i| {
                    feat.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2]
                        .iter()
                        .map(|&v| v.to_bits())
                        .collect()
                })
                .collect();
            rows.sort();
            assert_eq!(
                base_rows, rows,
                "{name} {vlabel}: V2 node feature multiset mismatch"
            );
        }

        if gnn_in_domain {
            let mut base_gnn_c13: Vec<f64> = shipped
                .predict_c13(&cli_amols[0].1, Some("CDCl3"))
                .unwrap()
                .into_iter()
                .map(|p| p.mu_ppm)
                .collect();
            base_gnn_c13.sort_by(f64::total_cmp);
            for (vlabel, amol) in cli_amols.iter().skip(1).chain(oned_amols.iter()) {
                let mut cur: Vec<f64> = shipped
                    .predict_c13(amol, Some("CDCl3"))
                    .unwrap()
                    .into_iter()
                    .map(|p| p.mu_ppm)
                    .collect();
                cur.sort_by(f64::total_cmp);
                assert_eq!(base_gnn_c13.len(), cur.len());
                for (k, (&b, &c)) in base_gnn_c13.iter().zip(cur.iter()).enumerate() {
                    assert!(
                        (b - c).abs() < 1e-6,
                        "{name} {vlabel} raw GNN 13C[{k}]: {b} vs {c}"
                    );
                }
            }
        }

        for mode in [
            NmrPredictorMode::Ensemble,
            NmrPredictorMode::GnnOnly,
            NmrPredictorMode::HoseOnly,
            NmrPredictorMode::Additivity,
        ] {
            for group in [&cli_amols, &oned_amols] {
                let base_s = sorted_shifts(&group[0].1, mode);
                for (vlabel, amol) in &group[1..] {
                    let cur_s = sorted_shifts(amol, mode);
                    assert_eq!(
                        base_s.0.len(),
                        cur_s.0.len(),
                        "{name} {mode:?} {vlabel} 13C len"
                    );
                    assert_eq!(
                        base_s.1.len(),
                        cur_s.1.len(),
                        "{name} {mode:?} {vlabel} 1H len"
                    );
                    for (k, (&(bm, bs), &(cm, cs))) in
                        base_s.0.iter().zip(cur_s.0.iter()).enumerate()
                    {
                        assert!(
                            (bm - cm).abs() < 1e-6 && (bs - cs).abs() < 1e-4,
                            "{name} {mode:?} {vlabel} 13C[{k}] delta: ({bm}, {bs}) vs ({cm}, {cs})"
                        );
                    }
                    for (k, (&(bm, bs), &(cm, cs))) in
                        base_s.1.iter().zip(cur_s.1.iter()).enumerate()
                    {
                        assert!(
                            (bm - cm).abs() < 1e-6 && (bs - cs).abs() < 1e-4,
                            "{name} {mode:?} {vlabel} 1H[{k}] delta: ({bm}, {bs}) vs ({cm}, {cs})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_t25_0_se_te_and_macrocycle_kekule_invariance() {
    let cases: &[(&str, &[&str], bool)] = &[
        (
            "2-methylselenopyrylium_Se+",
            &["CC1=CC=CC=[Se+]1", "CC1=[Se+]C=CC=C1", "Cc1cccc[se+]1"],
            true,
        ),
        (
            "2-methyltelluropyrylium_Te+",
            &["CC1=CC=CC=[Te+]1", "CC1=[Te+]C=CC=C1", "Cc1cccc[te+]1"],
            false,
        ),
        (
            "12-atom_bis_pyrrole_macrocycle_20176779",
            &[
                "C1=CC2=CC=CC3=CC=C(C=CC=C1N2)N3",
                "N1C2=CC=C1C=CC=C1NC(=CC=C2)C=C1",
            ],
            true,
        ),
        (
            "12-atom_bis_pyrrole_diester_20170958",
            &[
                "CCOC(=O)/C1=C/C=C2C=C/C(=C/C=C(/C(=O)OCC)C3=CC=C1N3)N/2",
                "CCOC(=O)C1=CC=C2NC(=CC=C(C(=O)OCC)C3=CC=C1N3)C=C2",
            ],
            true,
        ),
        (
            "16-atom_inner_porphine",
            &[
                "C1=CC2=CC3=CC=C(N3)C=C3C=CC(=N3)C=C3C=CC(=CC1=N2)N3",
                "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1[nH]2)n5)[nH]4)n3",
            ],
            true,
        ),
        (
            "16-atom_chlorin_2296_pheophorbide_a_methyl_ester",
            &[
                "C=CC1=C(C)C2=CC3=NC(=C4C5=C(C(=O)C4C(=O)OC)C(C)=C(C=C4N=C(C=C1N2)C(C)=C4CC)N5)[C@@H](CCC(=O)O)[C@@H]3C",
                "C=CC1=C2C=C3N=C(C=C4NC5=C(C6=NC(=CC(=C1C)N2)[C@@H](C)[C@@H]6CCC(=O)O)C(C(=O)OC)C(=O)C5=C4C)C(CC)=C3C",
                "C=Cc1c(C)c2cc3nc(c4c5[nH]c(cc6nc(cc1[nH]2)C(C)=C6CC)c(C)c5C(=O)C4C(=O)OC)[C@@H](CCC(=O)O)[C@@H]3C",
            ],
            true,
        ),
    ];
    assert_kekule_variants_invariant(cases);
}

#[test]
fn test_t25_0_b_minus_phosphazene_antiaromatic_and_polycycle_kekule_invariance() {
    let cases: &[(&str, &[&str], bool)] = &[
        (
            "boratabenzene_20165574",
            &["CN(Cc1ccccc1)[b-]1ccccc1", "CN(CC1=CC=CC=C1)[B-]1=CC=CC=C1"],
            true,
        ),
        (
            "aza_boranaphthalene_20167764",
            &[
                "c1cc[n+]2cccc[b-]2c1",
                "[N+]12=CC=CC=[B-]1C=CC=C2",
                "C1=CC=[N+]2C=CC=C[B-]2=C1",
            ],
            true,
        ),
        (
            "cyclophosphazene_20165598",
            &[
                "CCN(CC)C1=NP(Cl)(Cl)=NC=C1C#N",
                "CCN(CC)C1=C(C#N)C=NP(Cl)(Cl)=N1",
            ],
            true,
        ),
        (
            "biphenylene_10023687",
            &[
                "C#Cc1cccc2c1-c1ccccc1-2",
                "C#CC1=C2C3=CC=CC=C3C2=CC=C1",
                "C#CC1=CC=CC2=C3C=CC=CC3=C12",
            ],
            true,
        ),
        (
            "pentalene_20168941",
            &[
                "CN(C)C1=CC(N(C)C)=C2C=CC=C12",
                "C1(N(C)C)=CC(N(C)C)=C2C1=CC=C2",
                "C1(N(C)C)=C2C(=CC=C2)C(N(C)C)=C1",
            ],
            true,
        ),
        (
            "cyclobutadiene_pyrone_20180545",
            &[
                "CC1=C(C)c2c1oc(=O)c1c(C)c(C)c(=O)oc21",
                "C12=C(C(=O)OC3=C1C(C)=C3C)C(C)=C(C)C(=O)O2",
                "C12=C(C(=O)OC3=C(C)C(C)=C13)C(C)=C(C)C(=O)O2",
            ],
            true,
        ),
        (
            "cot_diindole_11220",
            &[
                "COC(=O)/C1=C/c2c([nH]c3ccccc23)/C(C(=O)OC)=C\\c2c1[nH]c1ccccc21",
                "C1=C(/C(OC)=O)C2=C(/C=C(/C(OC)=O)C3=C/1C1=CC=CC=C1N3)C1=CC=CC=C1N2",
                "C1=C2\\C(=C(C(OC)=O)/C=C3\\C(=C/1C(OC)=O)NC1=CC=CC=C31)NC1=CC=CC=C21",
            ],
            true,
        ),
        (
            "phenalenyl_anion_20168289",
            &[
                "C1=CC2=CC=CC3=CC=CC(=C1)[C-]23",
                "C12=CC=CC3=CC=CC(=CC=C1)[C-]23",
            ],
            true,
        ),
        (
            "pyracylene_10017788",
            &[
                "C1=Cc2ccc3c4c(ccc1c24)C=C3",
                "C12=C3C4=C(C=C1)C=CC4=CC=C3C=C2",
                "C12=CC=C3C1=C1C(=CC=C1C=C3)C=C2",
            ],
            true,
        ),
        (
            "heptalene_benzo_10019074",
            &[
                "COC(=O)C1=C2C=CC=CC=C2c2ccccc2C=C1",
                "C12=CC=CC=CC1=C(C(OC)=O)C=CC1=CC=CC=C21",
                "C12=C3C(=CC=C(C(OC)=O)C1=CC=CC=C2)C=CC=C3",
            ],
            true,
        ),
        (
            "bridged_12annulene_20176808",
            &[
                "COC(=O)C1=C/C=C2/C=C\\C=C/C=C(/C=C\\1C(=O)OC)C2",
                "C12=C/C=C\\C=C/C(=C/C=C(C(=O)OC)\\C(C(=O)OC)=C/1)C2",
                "C12=C/C(C(=O)OC)=C(C(=O)OC)\\C=C/C(=C/C=C\\C=C/1)C2",
            ],
            true,
        ),
        (
            "substituted_12annulene_probe",
            &["CC1=CC(O)=CC=CC=CC=CC=C1", "C=1C(C)=CC(O)=CC=CC=CC=CC1"],
            true,
        ),
        (
            "substituted_16annulene_probe",
            &[
                "CC1=CC(O)=CC=CC=CC=CC=CC=CC=C1",
                "C=1C(C)=CC(O)=CC=CC=CC=CC=CC=CC1",
            ],
            true,
        ),
    ];
    assert_kekule_variants_invariant(cases);
}

#[test]
fn test_t25_2a_m6_uncertainty_calibration_backcompat_and_validation() {
    use nmr_core::octet_analyt::nmr_predict::{
        all_hose_codes, embedded_gnn_ensemble, fnv1a_code_hash, perceive_topological_env,
        try_embedded_train_scaffolds, try_predict_nmr_with_options_and_scaffolds, NmrNucleus,
        NmrPredictOptions, NmrPredictorMode, OnmrShiftTable, OnmrTables,
    };

    // 1. Legacy v0.19.0 metadata JSON without `uncertainty_calibration` must deserialize as None.
    let legacy_json = r#"{"format":"FERRIC_NMRGNN_V2","provenance":"p","created_utc":"t","train_records":1,"val_mae_c13":null,"val_mae_h1":null,"solvent_names":["CDCl3"],"sigma_scale_h1_xh":1.65}"#;
    let parsed: GnnBundleMetadata = serde_json::from_str(legacy_json).expect("legacy metadata");
    assert!(parsed.uncertainty_calibration.is_none());
    assert!((parsed.sigma_scale_h1_xh - 1.65).abs() < 1e-6);

    // 2. Shipped v0.19.4 Leg 2 K=8 assets must decode with M6 calibration, 108-d H-bond features,
    // has_solvent_physics=true, 4 Arm 2 + 4 CompactVN_r32 members, <= 5.5 MB GNN / <= 8.0 MB total,
    // and 7,482 training scaffolds.
    let shipped_gnn = embedded_gnn_ensemble().expect("shipped nmr_gnn_v2.bin");
    let v2 = shipped_gnn.v2.as_ref().expect("shipped bundle must be V2");
    assert_eq!(v2.c13.node_feat_dim, NODE_FEAT_DIM_V2_HBOND);
    assert!(v2.c13.has_solvent_physics);
    assert!(v2.shared_dual_head);
    assert_eq!(v2.c13.members.len(), 8);
    let plain_members = v2
        .c13
        .members
        .iter()
        .filter(|m| m.compact_vn.is_none())
        .count();
    let vn32_members = v2
        .c13
        .members
        .iter()
        .filter(|m| m.compact_vn.as_ref().map(|v| v.vn_rank) == Some(32))
        .count();
    assert_eq!(plain_members, 4);
    assert_eq!(vn32_members, 4);
    let gnn_bytes = include_bytes!("../data/nmr_gnn_v2.bin").len();
    assert!(
        gnn_bytes <= 5_500_000,
        "nmr_gnn_v2.bin exceeds 5.5 MB budget: {gnn_bytes}"
    );
    let total_embedded_bytes = gnn_bytes
        + include_bytes!("../data/nmr_hose_v2.onmr").len()
        + include_bytes!("../data/nmr_train_scaffolds_v2.bin").len();
    assert!(
        total_embedded_bytes <= 8_000_000,
        "embedded assets exceed 8.0 MB budget: {total_embedded_bytes}"
    );
    let cal = shipped_gnn
        .metadata
        .uncertainty_calibration
        .as_ref()
        .expect("shipped bundle must carry M6 uncertainty_calibration");
    assert_eq!(cal.method, "M6_alea_epi_hose_scaf_ens");
    assert!((cal.student_t_nu - 5.0).abs() < 1e-12);
    assert!((cal.c13_gnn_sd_scale - 1.0).abs() < 1e-12);
    assert!((cal.h1_gnn_sd_scale - 1.0).abs() < 1e-12);
    let shipped_scaf = try_embedded_train_scaffolds().expect("shipped nmr_train_scaffolds_v2.bin");
    assert_eq!(shipped_scaf.len(), 7482);

    // 3. Invalid calibration values must be rejected on to_bytes / from_bytes.
    let mut bad_bundle = build_dummy_v2_bundle(true, true);
    let mut bad_cal = cal.clone();
    bad_cal.student_t_nu = 1.5;
    bad_bundle.metadata.uncertainty_calibration = Some(bad_cal);
    assert!(bad_bundle.to_bytes().is_err());

    let mut bad_cal2 = cal.clone();
    bad_cal2.c13_disagree_scale = -0.1;
    bad_bundle.metadata.uncertainty_calibration = Some(bad_cal2);
    assert!(bad_bundle.to_bytes().is_err());

    // 4. Round-trip and verify M6 parameters (s_al, s_ep, s_hose_hit, disagree_scale, s_novel).
    let mut b_m6 = build_dummy_v2_bundle(true, true);
    b_m6.metadata.uncertainty_calibration = Some(UncertaintyCalibrationV1 {
        method: "M6_alea_epi_hose_scaf_ens".to_string(),
        student_t_nu: 5.0,
        c13_s_al: 1.5,
        c13_s_ep: 2.0,
        c13_gnn_sd_scale: 1.0,
        c13_disagree_scale: 2.5,
        c13_s_hose_hit: 0.5,
        c13_s_novel: 1.4,
        h1_ch_s_al: 1.2,
        h1_ch_s_ep: 1.6,
        h1_xh_s_al: 1.8,
        h1_xh_s_ep: 2.4,
        h1_gnn_sd_scale: 1.0,
        h1_disagree_scale: 1.5,
        h1_s_hose_hit: 0.8,
        h1_ch_s_novel: 1.3,
        h1_xh_s_novel: 1.25,
    });
    let raw_m6 = b_m6.to_bytes().expect("serialize M6 bundle");
    let dec_m6 = NmrGnnBundle::from_bytes(&raw_m6).expect("decode M6 bundle");
    assert_eq!(
        dec_m6.metadata.uncertainty_calibration,
        b_m6.metadata.uncertainty_calibration
    );

    // Check GNN pre-fusion decomposition uses raw unscaled aleatoric + s_al/s_ep (ignoring legacy sigma_scale).
    let benz = AnalytMol::from_smiles("c1ccccc1").unwrap();
    let feat_benz = try_extract_nmr_graph_features_v2(&benz, Some("CDCl3")).unwrap();
    let scaf_hash_benz = compute_murcko_scaffold_hash(&feat_benz).expect("benzene is cyclic");
    assert!(shipped_scaf.contains(scaf_hash_benz));

    let preds_m6 = dec_m6
        .forward_all_heavy_atoms(&feat_benz, true, false)
        .unwrap();
    let p0 = &preds_m6[0];
    let expected_sd = (p0.aleatoric_sd_ppm * p0.aleatoric_sd_ppm
        + p0.epistemic_sd_ppm * p0.epistemic_sd_ppm)
        .sqrt();
    assert!((p0.sd_ppm - expected_sd).abs() < 1e-12);

    // Check s_novel multiplier via seen vs empty TrainScaffoldTable on GnnOnly & Ensemble.
    let seen_tbl = TrainScaffoldTable::from_hashes(vec![scaf_hash_benz]);
    let novel_tbl = TrainScaffoldTable::default();
    let empty_hose = OnmrTables::default();
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        custom_hose: Some(&empty_hose),
        custom_gnn: Some(&dec_m6),
    };
    let pred_seen = try_predict_nmr_with_options_and_scaffolds(
        &benz,
        NmrNucleus::C13,
        Some("CDCl3"),
        &opts,
        Some(&seen_tbl),
    )
    .unwrap();
    let pred_novel = try_predict_nmr_with_options_and_scaffolds(
        &benz,
        NmrNucleus::C13,
        Some("CDCl3"),
        &opts,
        Some(&novel_tbl),
    )
    .unwrap();
    assert!(
        (pred_novel.signals[0].sd_ppm - pred_seen.signals[0].sd_ppm * 1.4).abs() < 1e-6,
        "novel scaffold must scale sd_ppm by 1.4: seen={}, novel={}",
        pred_seen.signals[0].sd_ppm,
        pred_novel.signals[0].sd_ppm
    );

    // Check s_hose_hit scales HOSE-fused sd_ppm when HOSE hits cleanly.
    let env_benz = perceive_topological_env(&benz);
    let codes_c0 = all_hose_codes(&env_benz, 0);
    let h_c0 = fnv1a_code_hash(NmrNucleus::C13, &codes_c0[6]);
    let hit_tables = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![h_c0],
            shifts_centi_ppm: vec![(p0.mu_ppm * 100.0).round() as i16],
            sds_centi_ppm: vec![100],
            counts: vec![50],
        },
        h1: OnmrShiftTable::default(),
        solvent_c13: None,
        solvent_h1: None,
    };
    let opts_hit = NmrPredictOptions {
        mode: NmrPredictorMode::Ensemble,
        custom_hose: Some(&hit_tables),
        custom_gnn: Some(&dec_m6),
    };
    let pred_hit_seen = try_predict_nmr_with_options_and_scaffolds(
        &benz,
        NmrNucleus::C13,
        Some("CDCl3"),
        &opts_hit,
        Some(&seen_tbl),
    )
    .unwrap();
    let pred_hit_novel = try_predict_nmr_with_options_and_scaffolds(
        &benz,
        NmrNucleus::C13,
        Some("CDCl3"),
        &opts_hit,
        Some(&novel_tbl),
    )
    .unwrap();
    assert!(
        (pred_hit_novel.signals[0].sd_ppm - pred_hit_seen.signals[0].sd_ppm * 1.4).abs() < 1e-6
    );
}

#[test]
fn test_t25_2a_student_t5_interval_helpers_and_distinct_sigma_bands() {
    use nmr_core::octet_analyt::nmr_predict::{
        predict_nmr, student_t5_interval_68, student_t5_interval_95, student_t5_sigma_band,
        NmrNucleus, STUDENT_T5_COVERAGE_1SIGMA, STUDENT_T5_COVERAGE_2SIGMA, STUDENT_T5_QUANTILE_68,
        STUDENT_T5_QUANTILE_95,
    };

    assert!((STUDENT_T5_COVERAGE_1SIGMA - 0.636_782_5).abs() < 1e-6);
    assert!((STUDENT_T5_COVERAGE_2SIGMA - 0.898_060_5).abs() < 1e-6);
    assert!((STUDENT_T5_QUANTILE_68 - 1.103_668_3).abs() < 1e-6);
    assert!((STUDENT_T5_QUANTILE_95 - 2.570_581_8).abs() < 1e-6);

    let (lo68, hi68) = student_t5_interval_68(128.5, 2.0);
    let (lo1s, hi1s) = student_t5_sigma_band(128.5, 2.0, 1.0);
    assert!(((hi68 - lo68) - 2.0 * STUDENT_T5_QUANTILE_68 * 2.0).abs() < 1e-12);
    assert!(((hi1s - lo1s) - 4.0).abs() < 1e-12);
    assert!((hi68 - lo68) > (hi1s - lo1s));

    let (lo95, hi95) = student_t5_interval_95(128.5, 2.0);
    let (lo2s, hi2s) = student_t5_sigma_band(128.5, 2.0, 2.0);
    assert!(((hi95 - lo95) - 2.0 * STUDENT_T5_QUANTILE_95 * 2.0).abs() < 1e-12);
    assert!(((hi2s - lo2s) - 8.0).abs() < 1e-12);
    assert!((hi95 - lo95) > (hi2s - lo2s));

    let ibu = AnalytMol::from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1").unwrap();
    let pred = predict_nmr(&ibu, NmrNucleus::C13, Some("CDCl3"), None);
    let sig = &pred.signals[0];
    let (s_lo68, s_hi68) = sig.interval_68_ppm();
    let (s_lo95, s_hi95) = sig.interval_95_ppm();
    assert!((s_hi68 - s_lo68 - 2.0 * STUDENT_T5_QUANTILE_68 * sig.sd_ppm).abs() < 1e-12);
    assert!((s_hi95 - s_lo95 - 2.0 * STUDENT_T5_QUANTILE_95 * sig.sd_ppm).abs() < 1e-12);
}

#[test]
fn test_t25_2a_murcko_scaffold_hash_kekule_and_atom_order_invariance() {
    // Acyclic molecules must yield None / "ACYCLIC" across V1 and V2 features.
    let etoh = AnalytMol::from_smiles("CCO").unwrap();
    let f1 = try_extract_nmr_graph_features(&etoh, Some("CDCl3")).unwrap();
    let f2 = try_extract_nmr_graph_features_v2(&etoh, Some("CDCl3")).unwrap();
    assert_eq!(compute_murcko_scaffold_hash(&f1), None);
    assert_eq!(compute_murcko_scaffold_hash(&f2), None);
    assert_eq!(compute_murcko_scaffold_key(&f1), "ACYCLIC");
    assert_eq!(compute_murcko_scaffold_key(&f2), "ACYCLIC");

    // Multi-Kekule molecules must produce identical Murcko scaffold hashes in V1 and V2,
    // and identical Ensemble sd_ppm.
    let kekule_pairs = [
        ("Nc1c2ccccc2nc2ccccc12", "NC1=C2C=CC=CC2=NC2=CC=CC=C12"),
        ("[O-]c1c[n+](-c2ccccc2)no1", "c1ccc([n+]2cc([O-])on2)cc1"),
        ("CN(Cc1ccccc1)[b-]1ccccc1", "CN(CC1=CC=CC=C1)[B-]1=CC=CC=C1"),
        (
            "COC(=O)C1=C/C=C2/C=C\\C=C/C=C(/C=C\\1C(=O)OC)C2",
            "C12=C/C=C\\C=C/C(=C/C=C(C(=O)OC)\\C(C(=O)OC)=C/1)C2",
        ),
        ("c1ccc2c(c1)ccc1ccccc12", "C1=CC=C2C(=C1)C=CC1=CC=CC=C21"),
    ];
    for (s1, s2) in kekule_pairs {
        use nmr_core::octet_analyt::nmr_predict::{predict_nmr, NmrNucleus};
        let m1 = AnalytMol::from_smiles(s1).unwrap();
        let m2 = AnalytMol::from_smiles(s2).unwrap();
        let v1_1 = try_extract_nmr_graph_features(&m1, None).unwrap();
        let v2_1 = try_extract_nmr_graph_features_v2(&m1, None).unwrap();
        let v2_2 = try_extract_nmr_graph_features_v2(&m2, None).unwrap();
        let h1 = compute_murcko_scaffold_hash(&v1_1).expect("cyclic");
        assert_eq!(h1, compute_murcko_scaffold_hash(&v2_1).expect("cyclic"));
        assert_eq!(h1, compute_murcko_scaffold_hash(&v2_2).expect("cyclic"));
        let p1 = predict_nmr(&m1, NmrNucleus::C13, Some("CDCl3"), None);
        let p2 = predict_nmr(&m2, NmrNucleus::C13, Some("CDCl3"), None);
        assert_eq!(p1.signals.len(), p2.signals.len());
        for (a, b) in p1.signals.iter().zip(p2.signals.iter()) {
            assert!((a.sd_ppm - b.sd_ppm).abs() < 1e-12);
        }
    }

    // Atom-order shuffling of a Molfile must preserve the Murcko scaffold hash.
    let cmol = parse_smiles("c1ccc2c(c1)Nc1ccccc1S2").unwrap();
    let mf = write_mol_v2000(&cmol).unwrap();
    let (shuf_mf, _) = shuffle_v2000_mol_text(&mf, 42);
    let m_ref = AnalytMol::from(&read_mol(&mf).unwrap());
    let m_shuf = AnalytMol::from(&read_mol(&shuf_mf).unwrap());
    let f_ref = try_extract_nmr_graph_features_v2(&m_ref, Some("DMSO-d6")).unwrap();
    let f_shuf = try_extract_nmr_graph_features_v2(&m_shuf, Some("DMSO-d6")).unwrap();
    assert_eq!(
        compute_murcko_scaffold_hash(&f_ref),
        compute_murcko_scaffold_hash(&f_shuf)
    );
}

#[test]
fn test_t25_1_solvent_missing_and_zero_invention() {
    let missing_inputs = [
        None,
        Some(""),
        Some("   "),
        Some("Unreported"),
        Some("unknown"),
        Some("1"),
        Some("solid"),
        Some("neat"),
        Some("CDCl3/CD3OD"),
        Some("CD3CN or CDCL3"),
        Some("some_unmapped_exotic_solvent"),
    ];
    for s in missing_inputs {
        let p = solvent_to_physics(s);
        assert!(
            p.solvent_missing,
            "expected solvent_missing=true for {s:?}, got {p:?}"
        );
        assert!(is_solvent_missing(s));
        assert_eq!(p.eps_r, 0.0, "eps_r must not be invented for {s:?}");
        assert_eq!(p.alpha, 0.0, "alpha must not be invented for {s:?}");
        assert_eq!(p.beta, 0.0, "beta must not be invented for {s:?}");
        assert_eq!(p.pi_star, 0.0, "pi_star must not be invented for {s:?}");
        assert_eq!(p.to_feature_array(), [1.0, 0.0, 0.0, 0.0, 0.0]);
    }

    let known_inputs = [
        ("CDCl3", 0usize, 4.81f32, 0.44f32, 0.00f32, 0.58f32),
        ("DMSO-d6", 1, 46.7, 0.00, 0.76, 1.00),
        ("CD3OD", 2, 32.7, 0.98, 0.66, 0.60),
        ("D2O", 3, 78.4, 1.17, 0.47, 1.09),
        ("Acetone-d6", 4, 20.7, 0.08, 0.48, 0.71),
        ("C6D6", 5, 2.27, 0.00, 0.10, 0.59),
        ("CD3CN", 6, 35.9, 0.19, 0.40, 0.75),
        ("CCl4", 6, 2.24, 0.00, 0.00, 0.28),
        ("Pyridin-D5", 6, 12.4, 0.00, 0.64, 0.87),
        ("THF-d8", 6, 7.58, 0.00, 0.55, 0.58),
        ("CD2Cl2", 6, 8.93, 0.13, 0.10, 0.82),
        ("Toluol-d8", 6, 2.38, 0.00, 0.11, 0.54),
    ];
    for (s, exp_idx, exp_eps, exp_alpha, exp_beta, exp_pi) in known_inputs {
        assert_eq!(solvent_to_index(Some(s)), exp_idx);
        let p = solvent_to_physics(Some(s));
        assert!(!p.solvent_missing, "expected known solvent for {s}");
        assert!(!is_solvent_missing(Some(s)));
        assert!((p.eps_r - exp_eps).abs() < 1e-4);
        assert!((p.alpha - exp_alpha).abs() < 1e-4);
        assert!((p.beta - exp_beta).abs() < 1e-4);
        assert!((p.pi_star - exp_pi).abs() < 1e-4);
        let arr = p.to_feature_array();
        assert_eq!(arr[0], 0.0);
        let expected_log_eps = exp_eps.ln() / 80.0f32.ln();
        assert!((arr[1] - expected_log_eps).abs() < 1e-5);
        assert!((arr[2] - exp_alpha).abs() < 1e-5);
        assert!((arr[3] - exp_beta).abs() < 1e-5);
        assert!((arr[4] - exp_pi).abs() < 1e-5);
    }

    assert_eq!(SOLVENT_DIM + SOLVENT_PHYS_DIM, SOLVENT_TOTAL_DIM_T25_1);
    assert_eq!(NODE_FEAT_DIM_V2 + HBOND_FEAT_DIM, NODE_FEAT_DIM_V2_HBOND);
}

#[test]
fn test_t25_1_intramolecular_hbond_features_semantics() {
    // 1) Salicylaldehyde: O=Cc1ccccc1O -> 6-ring chelate RAHB + ortho-aryl lock.
    let sal = AnalytMol::from_smiles("O=Cc1ccccc1O").unwrap();
    let f_sal = try_extract_nmr_graph_features_t25_1(&sal, Some("CDCl3")).unwrap();
    assert_eq!(f_sal.x_node.len(), f_sal.num_atoms * NODE_FEAT_DIM_V2_HBOND);
    assert!(!f_sal.solvent_missing);
    let mut found_phenolic_chelate = false;
    let mut found_ald_acceptor = false;
    for i in 0..f_sal.num_atoms {
        let off = i * NODE_FEAT_DIM_V2_HBOND;
        let hb = &f_sal.x_node[off + NODE_FEAT_DIM_V2..off + NODE_FEAT_DIM_V2_HBOND];
        if f_sal.heavy_elements[i] == "O" && f_sal.heavy_total_h[i] > 0 {
            assert_eq!(hb[0], 0.0, "salicylaldehyde OH is 6-ring, not 5-ring");
            assert_eq!(hb[1], 1.0, "salicylaldehyde OH must close 6-ring H-bond");
            assert_eq!(hb[5], 1.0, "salicylaldehyde OH must flag RAHB/enol chelate");
            assert_eq!(hb[6], 1.0, "salicylaldehyde OH must flag ortho-aryl lock");
            assert!(hb[13] >= 0.45, "phenol acidity proxy too low: {}", hb[13]);
            found_phenolic_chelate = true;
        } else if f_sal.heavy_elements[i] == "O" && f_sal.heavy_total_h[i] == 0 {
            assert_eq!(hb[3], 1.0, "carbonyl O must flag participating acceptor");
            assert!(
                hb[14] > 0.35,
                "carbonyl acceptor basicity too low: {}",
                hb[14]
            );
            found_ald_acceptor = true;
        }
    }
    assert!(found_phenolic_chelate && found_ald_acceptor);

    // 2) Guaiacol: COc1ccccc1O -> 5-ring with sp3 ether O acceptor.
    let gua = AnalytMol::from_smiles("COc1ccccc1O").unwrap();
    let f_gua = try_extract_nmr_graph_features_t25_1(&gua, None).unwrap();
    assert!(f_gua.solvent_missing);
    assert_eq!(f_gua.solvent_physics, [1.0, 0.0, 0.0, 0.0, 0.0]);
    for i in 0..f_gua.num_atoms {
        if f_gua.heavy_elements[i] == "O" && f_gua.heavy_total_h[i] > 0 {
            let off = i * NODE_FEAT_DIM_V2_HBOND;
            let hb = &f_gua.x_node[off + NODE_FEAT_DIM_V2..off + NODE_FEAT_DIM_V2_HBOND];
            assert_eq!(hb[0], 1.0, "guaiacol OH must close 5-ring H-bond");
            assert_eq!(hb[2], 1.0, "guaiacol OH must flag sp3 O acceptor");
            assert_eq!(hb[6], 1.0, "guaiacol OH must flag ortho-aryl lock");
        }
    }

    // 3) Trans (E) vs Cis (Z) enol-carbonyl: trans-3-hydroxyacrolein cannot close across E double bond.
    let trans_enol = AnalytMol::from_smiles("O/C=C/C=O").unwrap();
    let cis_enol = AnalytMol::from_smiles("O/C=C\\C=O").unwrap();
    let f_trans = try_extract_nmr_graph_features_t25_1(&trans_enol, Some("CDCl3")).unwrap();
    let f_cis = try_extract_nmr_graph_features_t25_1(&cis_enol, Some("CDCl3")).unwrap();
    let trans_oh = (0..f_trans.num_atoms)
        .find(|&i| f_trans.heavy_elements[i] == "O" && f_trans.heavy_total_h[i] > 0)
        .unwrap();
    let cis_oh = (0..f_cis.num_atoms)
        .find(|&i| f_cis.heavy_elements[i] == "O" && f_cis.heavy_total_h[i] > 0)
        .unwrap();
    assert_eq!(
        f_trans.x_node[trans_oh * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2 + 1],
        0.0,
        "(E) double bond must block intramolecular H-bond closure"
    );
    assert_eq!(
        f_cis.x_node[cis_oh * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2 + 1],
        1.0,
        "(Z) double bond must allow 6-ring intramolecular H-bond closure"
    );

    // 4) Non-ortho aromatic false-positive guard: 3-hydroxypyridine must NOT close a 5-ring across meta ring edges.
    let py3 = AnalytMol::from_smiles("Oc1cccnc1").unwrap();
    let f_py3 = try_extract_nmr_graph_features_t25_1(&py3, Some("DMSO-d6")).unwrap();
    for i in 0..f_py3.num_atoms {
        if f_py3.heavy_elements[i] == "O" && f_py3.heavy_total_h[i] > 0 {
            let off = i * NODE_FEAT_DIM_V2_HBOND;
            assert_eq!(
                f_py3.x_node[off + NODE_FEAT_DIM_V2],
                0.0,
                "3-hydroxypyridine must not trigger false 5-ring closure"
            );
            assert_eq!(
                f_py3.x_node[off + NODE_FEAT_DIM_V2 + 1],
                0.0,
                "3-hydroxypyridine must not trigger false 6-ring closure"
            );
        }
    }

    // 5) 8-hydroxyquinoline HAS an ortho-fused 5-ring H-bond closure across the ring fusion!
    let oxine = AnalytMol::from_smiles("Oc1cccc2cccnc12").unwrap();
    let f_ox = try_extract_nmr_graph_features_t25_1(&oxine, Some("CDCl3")).unwrap();
    let ox_oh = (0..f_ox.num_atoms)
        .find(|&i| f_ox.heavy_elements[i] == "O" && f_ox.heavy_total_h[i] > 0)
        .unwrap();
    assert_eq!(
        f_ox.x_node[ox_oh * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2],
        1.0,
        "8-hydroxyquinoline must detect 5-ring closure across fused ring junction"
    );

    // 6) Acidity proxies for cationic [NH3+] and oxime =N-OH, plus symmetric carboxylate basicity.
    let cat = AnalytMol::from_smiles("[NH3+]C").unwrap();
    let f_cat = try_extract_nmr_graph_features_t25_1(&cat, Some("D2O")).unwrap();
    let cat_n = (0..f_cat.num_atoms)
        .find(|&i| f_cat.heavy_elements[i] == "N")
        .unwrap();
    assert!(
        f_cat.x_node[cat_n * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2 + 13] >= 0.70,
        "protonated [NH3+] acidity proxy should be >= 0.70"
    );

    let oxime = AnalytMol::from_smiles("CC(=NO)C").unwrap();
    let f_oxime = try_extract_nmr_graph_features_t25_1(&oxime, Some("DMSO-d6")).unwrap();
    let oxime_oh = (0..f_oxime.num_atoms)
        .find(|&i| f_oxime.heavy_elements[i] == "O" && f_oxime.heavy_total_h[i] > 0)
        .unwrap();
    assert!(
        f_oxime.x_node[oxime_oh * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2 + 13] >= 0.50,
        "oxime OH acidity proxy should be >= 0.50"
    );

    let acet = AnalytMol::from_smiles("CC(=O)[O-]").unwrap();
    let f_acet = try_extract_nmr_graph_features_t25_1(&acet, Some("D2O")).unwrap();
    let o_basics: Vec<f32> = (0..f_acet.num_atoms)
        .filter(|&i| f_acet.heavy_elements[i] == "O")
        .map(|i| f_acet.x_node[i * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2 + 14])
        .collect();
    assert_eq!(o_basics.len(), 2);
    assert!(
        (o_basics[0] - o_basics[1]).abs() < 1e-5 && o_basics[0] >= 0.85,
        "carboxylate oxygens must be Kekule-symmetrized and basic: {o_basics:?}"
    );
}

#[test]
fn test_t25_1_permutation_and_kekule_invariance() {
    let kekule_pairs = [
        ("O=Cc1ccccc1O", "O=CC1=CC=CC=C1O"),
        ("COc1ccccc1O", "COC1=CC=CC=C1O"),
        ("Oc1cccc2cccnc12", "OC1=CC=CC2=CC=CN=C12"),
        ("CC(=O)[O-]", "CC([O-])=O"),
        ("O=C(O)c1ccccc1O", "O=C(O)C1=CC=CC=C1O"),
        ("c1ccc2c(c1)ccc1ccccc12", "C1=CC=C2C(=C1)C=CC1=CC=CC=C21"),
    ];
    for (s1, s2) in kekule_pairs {
        let m1 = AnalytMol::from_smiles(s1).unwrap();
        let m2 = AnalytMol::from_smiles(s2).unwrap();
        let f1 = try_extract_nmr_graph_features_t25_1(&m1, Some("CDCl3")).unwrap();
        let f2 = try_extract_nmr_graph_features_t25_1(&m2, Some("CDCl3")).unwrap();
        let v2_1 = try_extract_nmr_graph_features_v2(&m1, Some("CDCl3")).unwrap();
        assert_eq!(f1.num_atoms, f2.num_atoms);
        // V2 dims [0..92] inside T25.1 must match V2 extractor identically.
        for i in 0..f1.num_atoms {
            assert_eq!(
                &f1.x_node
                    [i * NODE_FEAT_DIM_V2_HBOND..i * NODE_FEAT_DIM_V2_HBOND + NODE_FEAT_DIM_V2],
                &v2_1.x_node[i * NODE_FEAT_DIM_V2..(i + 1) * NODE_FEAT_DIM_V2]
            );
        }
        // Multiset of full 108-d node feature vectors must be identical across Kekule variants.
        let mut rows1: Vec<Vec<i32>> = (0..f1.num_atoms)
            .map(|i| {
                f1.x_node[i * NODE_FEAT_DIM_V2_HBOND..(i + 1) * NODE_FEAT_DIM_V2_HBOND]
                    .iter()
                    .map(|v| (v * 1e4).round() as i32)
                    .collect()
            })
            .collect();
        let mut rows2: Vec<Vec<i32>> = (0..f2.num_atoms)
            .map(|i| {
                f2.x_node[i * NODE_FEAT_DIM_V2_HBOND..(i + 1) * NODE_FEAT_DIM_V2_HBOND]
                    .iter()
                    .map(|v| (v * 1e4).round() as i32)
                    .collect()
            })
            .collect();
        rows1.sort();
        rows2.sort();
        assert_eq!(rows1, rows2, "Kekule mismatch for pair ({s1}, {s2})");
    }

    // 50 atom-order permutations of Molfile V2000 for salicylaldehyde & 8-hydroxyquinoline.
    for smi in ["O=Cc1ccccc1O", "Oc1cccc2cccnc12"] {
        let cmol = parse_smiles(smi).unwrap();
        let mf = write_mol_v2000(&cmol).unwrap();
        let m_ref = AnalytMol::from(&read_mol(&mf).unwrap());
        let f_ref = try_extract_nmr_graph_features_t25_1(&m_ref, Some("DMSO-d6")).unwrap();
        for seed in 1u64..=50 {
            let (shuf_mf, old_to_new) = shuffle_v2000_mol_text(&mf, seed);
            let m_shuf = AnalytMol::from(&read_mol(&shuf_mf).unwrap());
            let f_shuf = try_extract_nmr_graph_features_t25_1(&m_shuf, Some("DMSO-d6")).unwrap();
            assert_eq!(f_shuf.num_atoms, f_ref.num_atoms);
            for (old_i, &new_i) in old_to_new.iter().enumerate() {
                let a = &f_shuf.x_node
                    [new_i * NODE_FEAT_DIM_V2_HBOND..(new_i + 1) * NODE_FEAT_DIM_V2_HBOND];
                let b = &f_ref.x_node
                    [old_i * NODE_FEAT_DIM_V2_HBOND..(old_i + 1) * NODE_FEAT_DIM_V2_HBOND];
                for (d, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(
                        (va - vb).abs() < 1e-6,
                        "{smi} seed={seed} atom {old_i}->{new_i} dim {d}: {va} vs {vb}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_t25_1_bundle_codec_and_forward_modes() {
    let modes = [
        ("solvent_only", NODE_FEAT_DIM_V2, true),
        ("hbond_only", NODE_FEAT_DIM_V2_HBOND, false),
        ("both", NODE_FEAT_DIM_V2_HBOND, true),
    ];
    let mol_sal = AnalytMol::from_smiles("O=Cc1ccccc1O").unwrap();
    let mol_sal_kek = AnalytMol::from_smiles("O=CC1=CC=CC=C1O").unwrap();

    for (label, node_dim, has_solv_phys) in modes {
        let ens = NmrGnnV2Ensemble {
            hidden_dim: 24,
            edge_dim: 12,
            num_layers: 2,
            node_feat_dim: node_dim,
            edge_feat_dim: EDGE_FEAT_DIM_V2,
            shared_dual_head: true,
            has_xh_head: true,
            has_solvent_physics: has_solv_phys,
            sigma_scale: 1.0,
            sigma_scale_h1: 1.0,
            members: vec![NmrGnnV2Member::zeros_with_dims(
                24,
                12,
                2,
                node_dim,
                true,
                true,
                has_solv_phys,
            )
            .unwrap()],
        };
        let bundle = NmrGnnBundle::new_v2_trained(
            NmrGnnV2Bundle {
                shared_dual_head: true,
                c13: ens,
                h1: None,
            },
            GnnBundleMetadata::default(),
        );
        let bytes = bundle.to_bytes().unwrap();
        let rt = NmrGnnBundle::from_bytes(&bytes).unwrap();
        let v2_rt = rt.v2.as_ref().unwrap();
        assert_eq!(v2_rt.c13.node_feat_dim, node_dim, "{label}");
        assert_eq!(v2_rt.c13.has_solvent_physics, has_solv_phys, "{label}");
        assert_eq!(
            v2_rt.c13.members[0].has_solvent_physics, has_solv_phys,
            "{label}"
        );

        let p_c13 = rt.predict_c13(&mol_sal, Some("CD3CN")).unwrap();
        let p_h1 = rt.predict_h1(&mol_sal, None).unwrap();
        let p_h1_kek = rt.predict_h1(&mol_sal_kek, None).unwrap();
        assert!(!p_c13.is_empty());
        assert!(!p_h1.is_empty());
        assert_eq!(p_h1.len(), p_h1_kek.len());

        // Verify `sigma_scale_h1_xh` scales only X-H atoms (and matches scaffold hash across V2 / 108-d).
        let f_v2 = try_extract_nmr_graph_features_v2(&mol_sal, Some("CDCl3")).unwrap();
        let f_t1 = try_extract_nmr_graph_features_t25_1(&mol_sal, Some("CDCl3")).unwrap();
        assert_eq!(
            compute_murcko_scaffold_hash(&f_t1),
            compute_murcko_scaffold_hash(&f_v2),
            "T25.1 108-d scaffold hash must match V2 92-d ({label})"
        );
        let mut scaled = rt.clone();
        scaled.metadata.sigma_scale_h1_xh = 1.62;
        let p_base = rt.predict_h1(&mol_sal, Some("CDCl3")).unwrap();
        let p_scaled = scaled.predict_h1(&mol_sal, Some("CDCl3")).unwrap();
        for (a, b) in p_base.iter().zip(p_scaled.iter()) {
            if a.element == "C" {
                assert!(
                    (a.sd_ppm - b.sd_ppm).abs() < 1e-6,
                    "C-H sd_ppm must ignore sigma_scale_h1_xh ({label})"
                );
            } else {
                assert!(
                    (b.sd_ppm - a.sd_ppm * 1.62).abs() < 1e-5,
                    "X-H sd_ppm must scale by sigma_scale_h1_xh ({label}): {} vs {}",
                    b.sd_ppm,
                    a.sd_ppm * 1.62
                );
            }
        }
    }
}

#[test]
fn test_macrocycles_80_to_120_heavy_atoms_108d_invariance_and_gnn_inference() {
    use nmr_core::octet_analyt::nmr_predict::{
        try_predict_nmr_with_options, NmrNucleus, NmrPredictOptions, NmrPredictorMode,
    };

    let macrocycles = [
        (
            "cyclic_peptolide_sulfonamide_88",
            80usize,
            120usize,
            "O=C1NC(Cc2ccc(O)cc2)C(=O)NC(Cc2ccc(OC)c(Cl)c2)C(=O)OC(C)C(=O)NC(Cc2c[nH]c3ccccc23)C(=O)NC(CCCCN)C(=O)NC(CC(=O)O)C(=O)NC(c2ccc(S(N)(=O)=O)cc2)C(=O)OCCOCCOCC1",
        ),
        (
            "cyclic_heteroaryl_depsipeptide_117",
            80usize,
            120usize,
            "O=C1NC(Cc2ccc(O)c(F)c2)C(=O)NC(Cc2ccc(OC)c(Br)c2)C(=O)OC(C)C(=O)NC(Cc2c[nH]c3ccccc23)C(=O)NC(CCCCNC(=O)c2ccncc2)C(=O)NC(CC(=O)O)C(=O)NC(c2ccc(S(=O)(=O)N3CCOCC3)cc2)C(=O)NCC(=O)NC(Cc2ccc(O)cc2)C(=O)OCCOCCOCC1",
        ),
        (
            "extended_macrocycle_over_128",
            129usize,
            MAX_ATOMS,
            "O=C1NC(Cc2ccc(O)c(F)c2)C(=O)NC(Cc2ccc(OC)c(Br)c2)C(=O)OC(C)C(=O)NC(Cc2c[nH]c3ccccc23)C(=O)NC(CCCCNC(=O)c2ccncc2)C(=O)NC(CC(=O)O)C(=O)NC(c2ccc(S(=O)(=O)N3CCOCC3)cc2)C(=O)NCC(=O)NC(Cc2ccc(O)cc2)C(=O)NC(Cc2ccc(O)cc2)C(=O)NC(CC(C)C)C(=O)NC(C(=O)O)C(=O)OCCOCCOCC1",
        ),
    ];

    let shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("shipped V2");

    for (name, min_heavy, max_heavy, smi) in macrocycles {
        let mut cmol = parse_smiles(smi).unwrap_or_else(|e| panic!("{name}: parse_smiles: {e}"));
        clean_2d(&mut cmol);
        let mol = AnalytMol::from(&cmol);
        let feat = try_extract_nmr_graph_features_t25_1(&mol, Some("DMSO-d6"))
            .unwrap_or_else(|e| panic!("{name}: feature extraction failed: {e}"));

        assert!(
            (min_heavy..=max_heavy).contains(&feat.num_atoms),
            "{name}: expected num_atoms in {min_heavy}..={max_heavy}, got {}",
            feat.num_atoms
        );
        assert_eq!(feat.x_node.len(), feat.num_atoms * NODE_FEAT_DIM_V2_HBOND);
        assert_eq!(feat.edge_attr.len(), feat.num_edges * EDGE_FEAT_DIM_V2);
        assert!(
            feat.x_node.iter().all(|v| v.is_finite()),
            "{name}: non-finite x_node"
        );
        assert!(
            feat.edge_attr.iter().all(|v| v.is_finite()),
            "{name}: non-finite edge_attr"
        );
        assert!(!feat.solvent_missing, "{name}: DMSO-d6 must not be missing");

        let base_scaf = compute_murcko_scaffold_hash(&feat);
        assert!(
            base_scaf.is_some(),
            "{name}: macrocycle must have non-acyclic scaffold"
        );

        // Verify atom-order permutation invariance on 108-d features across both
        // direct AnalytMol permutations and V2000 Molfile atom/bond line shuffles.
        for seed in 1u64..=8 {
            let (perm_mol, perm_map) = permute_analyt_mol(&mol, seed);
            let f_perm = try_extract_nmr_graph_features_t25_1(&perm_mol, Some("DMSO-d6")).unwrap();
            assert_eq!(f_perm.num_atoms, feat.num_atoms);
            assert_eq!(compute_murcko_scaffold_hash(&f_perm), base_scaf);
            for (old_mol_idx, &new_mol_idx) in perm_map.iter().enumerate().take(mol.atoms.len()) {
                if let (Some(old_hi), Some(new_hi)) =
                    (feat.to_heavy[old_mol_idx], f_perm.to_heavy[new_mol_idx])
                {
                    let a = &feat.x_node
                        [old_hi * NODE_FEAT_DIM_V2_HBOND..(old_hi + 1) * NODE_FEAT_DIM_V2_HBOND];
                    let b = &f_perm.x_node
                        [new_hi * NODE_FEAT_DIM_V2_HBOND..(new_hi + 1) * NODE_FEAT_DIM_V2_HBOND];
                    for (d, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                        assert!(
                            (va - vb).abs() < 1e-6,
                            "{name} perm seed={seed} atom {old_hi}->{new_hi} dim {d}: {va} vs {vb}"
                        );
                    }
                }
            }
        }

        let mf = write_mol_v2000(&cmol).unwrap();
        let m_mol_ref = AnalytMol::from(&read_mol(&mf).unwrap());
        let f_mol_ref = try_extract_nmr_graph_features_t25_1(&m_mol_ref, Some("CDCl3")).unwrap();
        assert_eq!(f_mol_ref.num_atoms, feat.num_atoms);
        for seed in 1u64..=4 {
            let (shuf_mf, old_to_new) = shuffle_v2000_mol_text(&mf, seed);
            let m_shuf = AnalytMol::from(&read_mol(&shuf_mf).unwrap());
            let f_shuf = try_extract_nmr_graph_features_t25_1(&m_shuf, Some("CDCl3")).unwrap();
            assert_eq!(f_shuf.num_atoms, f_mol_ref.num_atoms);
            for (old_i, &new_i) in old_to_new.iter().enumerate() {
                let a = &f_shuf.x_node
                    [new_i * NODE_FEAT_DIM_V2_HBOND..(new_i + 1) * NODE_FEAT_DIM_V2_HBOND];
                let b = &f_mol_ref.x_node
                    [old_i * NODE_FEAT_DIM_V2_HBOND..(old_i + 1) * NODE_FEAT_DIM_V2_HBOND];
                for (d, (va, vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(
                        (va - vb).abs() < 1e-6,
                        "{name} v2000 seed={seed} atom {old_i}->{new_i} dim {d}: {va} vs {vb}"
                    );
                }
            }
        }

        // Run raw bundle inference + predictor pipeline cleanly with finite outputs & invariance.
        let mut c13_ref: Vec<f64> = shipped
            .predict_c13(&mol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| {
                assert!(p.mu_ppm.is_finite() && p.sd_ppm.is_finite() && p.sd_ppm > 0.0);
                p.mu_ppm
            })
            .collect();
        let mut h1_ref: Vec<f64> = shipped
            .predict_h1(&mol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| {
                assert!(p.mu_ppm.is_finite() && p.sd_ppm.is_finite() && p.sd_ppm > 0.0);
                p.mu_ppm
            })
            .collect();
        assert!(!c13_ref.is_empty() && !h1_ref.is_empty());
        c13_ref.sort_by(f64::total_cmp);
        h1_ref.sort_by(f64::total_cmp);

        let (perm_mol, _) = permute_analyt_mol(&mol, 42);
        let mut c13_perm: Vec<f64> = shipped
            .predict_c13(&perm_mol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| p.mu_ppm)
            .collect();
        let mut h1_perm: Vec<f64> = shipped
            .predict_h1(&perm_mol, Some("DMSO-d6"))
            .unwrap()
            .into_iter()
            .map(|p| p.mu_ppm)
            .collect();
        c13_perm.sort_by(f64::total_cmp);
        h1_perm.sort_by(f64::total_cmp);
        assert_eq!(c13_ref.len(), c13_perm.len());
        assert_eq!(h1_ref.len(), h1_perm.len());
        for (a, b) in c13_ref.iter().zip(c13_perm.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "{name}: 13C permutation mismatch {a} vs {b}"
            );
        }
        for (a, b) in h1_ref.iter().zip(h1_perm.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "{name}: 1H permutation mismatch {a} vs {b}"
            );
        }

        for mode in [NmrPredictorMode::GnnOnly, NmrPredictorMode::Ensemble] {
            let opts = NmrPredictOptions {
                mode,
                ..Default::default()
            };
            let pred_c = try_predict_nmr_with_options(&mol, NmrNucleus::C13, Some("CDCl3"), &opts)
                .unwrap_or_else(|e| panic!("{name} {mode:?} 13C failed: {e}"));
            let pred_h = try_predict_nmr_with_options(&mol, NmrNucleus::H1, Some("CDCl3"), &opts)
                .unwrap_or_else(|e| panic!("{name} {mode:?} 1H failed: {e}"));
            assert!(!pred_c.signals.is_empty());
            assert!(!pred_h.signals.is_empty());
            for sig in pred_c.signals.iter().chain(pred_h.signals.iter()) {
                assert!(
                    sig.shift_ppm.is_finite() && sig.sd_ppm.is_finite() && sig.sd_ppm > 0.0,
                    "{name} {mode:?}: invalid signal {sig:?}"
                );
            }
        }
    }
}

#[test]
fn test_t27_10_comma_solvent_physics_preservation_and_mixture_isolation() {
    // Canonical single solvents with parenthetical formula lists, comma-separated TMS/DSS
    // internal standards, or recovered abbreviations/typos must keep valid bulk physics.
    let preserved = [
        (
            "Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)",
            1usize,
            "DMSO-d6",
            46.7f32,
            0.00f32,
            0.76f32,
            1.00f32,
        ),
        ("CDCL3,TMS", 0, "CDCl3", 4.81, 0.44, 0.00, 0.58),
        ("CDCl3, 0.03% v/v TMS", 0, "CDCl3", 4.81, 0.44, 0.00, 0.58),
        ("MeOH", 2, "CD3OD", 32.7, 0.98, 0.66, 0.60),
        ("CD3COCD", 4, "Acetone-d6", 20.7, 0.08, 0.48, 0.71),
        ("DMCO-d6", 1, "DMSO-d6", 46.7, 0.00, 0.76, 1.00),
        ("D2O", 3, "D2O", 78.4, 1.17, 0.47, 1.09),
        (
            "Tetrahydrofuran-D8 (THF-D8, C4D4O)",
            6,
            "THF-d8",
            7.58,
            0.00,
            0.55,
            0.58,
        ),
        (
            "Trifluoroacetic Acid (TFA-D1, C2DF3O2)",
            6,
            "TFA-d1",
            8.55,
            1.96,
            0.00,
            0.50,
        ),
    ];
    for (raw, exp_idx, exp_key, exp_eps, exp_alpha, exp_beta, exp_pi) in preserved {
        assert_eq!(
            solvent_to_index(Some(raw)),
            exp_idx,
            "solvent_idx mismatch for {raw}"
        );
        let p = solvent_to_physics(Some(raw));
        assert!(
            !p.solvent_missing,
            "expected solvent_missing=false for {raw}, got {p:?}"
        );
        assert_eq!(p.solvent_idx, exp_idx);
        assert_eq!(p.canonical_key, exp_key);
        assert!((p.eps_r - exp_eps).abs() < 1e-4);
        assert!((p.alpha - exp_alpha).abs() < 1e-4);
        assert!((p.beta - exp_beta).abs() < 1e-4);
        assert!((p.pi_star - exp_pi).abs() < 1e-4);
    }

    // Genuine mixtures (slash/plus/comma-separated), locant-comma unmapped solvents,
    // and aqueous/organic mixtures must stay s6 (Other) with zeroed physics.
    let isolated = [
        ("CDCl3/CD3OD", "mixture"),
        ("DMSO-d6/D2O", "mixture"),
        ("DMSO-d6, DMCO-d6, CD3OD, CDCl3", "mixture"),
        ("CDCl3, CD3OD", "mixture"),
        (
            "Chloroform-D1 (CDCl3) + Dimethylsulphoxide (DMSO-D6, C2D6SO)",
            "mixture",
        ),
        (
            "Chloroform-D1 (CDCl3) + Methanol-D4 (CD3OD) (9:1)",
            "mixture",
        ),
        ("CDCl3 + THF-d8", "mixture"),
        ("acetone-d6 + 1 drop D2O", "mixture"),
        ("1,2-Dichlorobenzene-d4", "other_unmapped"),
        ("2,2,2-Trifluoroethanol-d3", "other_unmapped"),
        ("CD3CN or CDCL3", "missing"),
        ("CDCl3, unknown", "missing"),
        ("98% H2SO4/2% H2O", "mixture"),
        ("DMSO-d6 + 10% H2O", "mixture"),
    ];
    for (raw, exp_key) in isolated {
        assert_eq!(solvent_to_index(Some(raw)), 6, "expected s6 for {raw}");
        let p = solvent_to_physics(Some(raw));
        assert!(
            p.solvent_missing,
            "expected solvent_missing=true for {raw}, got {p:?}"
        );
        assert_eq!(p.solvent_idx, 6);
        assert_eq!(p.canonical_key, exp_key);
        assert_eq!(p.to_feature_array(), [1.0, 0.0, 0.0, 0.0, 0.0]);
    }
    let aq_h2o_inputs = [
        "H2O/D2O",
        "90% H2O / 10% D2O",
        "H2O + D2O",
        "90% H2O/10% D2O",
        "90% H2O / 10% 2H2O",
        "90% H2O, 10% D2O",
        "H2O+D2O",
        "H2O",
        "water",
    ];
    for raw in aq_h2o_inputs {
        assert_eq!(solvent_to_index(Some(raw)), 6, "expected s6 for {raw}");
        let p = solvent_to_physics(Some(raw));
        assert!(!p.solvent_missing, "expected aqueous physics for {raw}");
        assert_eq!(p.solvent_idx, 6);
        assert_eq!(p.canonical_key, "H2O/D2O");
        assert!((p.eps_r - 78.4).abs() < 1e-4);
        assert!((p.alpha - 1.17).abs() < 1e-4);
        assert!((p.beta - 0.47).abs() < 1e-4);
        assert!((p.pi_star - 1.09).abs() < 1e-4);
    }
    for pure_d2o in [
        "D2O",
        "2H2O",
        "Deuteriumoxide (D2O)",
        "heavy water",
        "deuterated water",
        "D2O w/ 0.1% v/v DSS",
    ] {
        assert_eq!(solvent_to_index(Some(pure_d2o)), 3);
        let p = solvent_to_physics(Some(pure_d2o));
        assert!(!p.solvent_missing);
        assert_eq!(p.canonical_key, "D2O");
    }
}

#[test]
fn test_p1_1_v0192_legacy_bundle_h2o_d2o_gating() {
    assert_eq!(solvent_to_index_legacy_v0192(Some("90% H2O/10% D2O")), 3);
    assert_eq!(solvent_to_index_legacy_v0192(Some("H2O")), 3);
    assert_eq!(
        solvent_to_index_for_model(Some("90% H2O/10% D2O"), false),
        3
    );
    assert_eq!(solvent_to_index_for_model(Some("90% H2O/10% D2O"), true), 6);

    let mol = AnalytMol::from_smiles("CC(=O)NC(C)C(=O)O").expect("valid peptide-like acid");

    // 1. Feature extractor gating: legacy model sees s3, v0.19.3 model sees s6 + H2O/D2O physics
    let f_legacy =
        try_extract_nmr_graph_features_for_model(&mol, Some("90% H2O/10% D2O"), false).unwrap();
    assert_eq!(f_legacy.solvent_idx, 3);
    assert_eq!(f_legacy.solvent_onehot[3], 1.0);

    let f_v0193 =
        try_extract_nmr_graph_features_t25_1_for_model(&mol, Some("90% H2O/10% D2O"), true)
            .unwrap();
    assert_eq!(f_v0193.solvent_idx, 6);
    assert_eq!(f_v0193.solvent_onehot[6], 1.0);
    assert!(!f_v0193.solvent_missing);

    // 2. Legacy v0.19.2-style bundle (`has_solvent_physics == false`) must keep exact index 3
    // mapping for "90% H2O/10% D2O", matching "D2O" predictions bit-for-bit and differing from s6.
    let v2_legacy = build_dummy_v2_bundle(true, true);
    assert!(
        !v2_legacy.uses_solvent_physics(),
        "legacy bundle must report uses_solvent_physics=false"
    );

    let c13_h2o_d2o = v2_legacy
        .predict_c13(&mol, Some("90% H2O/10% D2O"))
        .unwrap();
    let c13_d2o = v2_legacy.predict_c13(&mol, Some("D2O")).unwrap();
    let c13_unrep = v2_legacy.predict_c13(&mol, Some("Unreported")).unwrap();
    assert_eq!(c13_h2o_d2o.len(), c13_d2o.len());
    for (a, b) in c13_h2o_d2o.iter().zip(c13_d2o.iter()) {
        assert_eq!(
            a.mu_ppm, b.mu_ppm,
            "legacy bundle must give bit-identical 13C prediction for 90% H2O/10% D2O vs D2O"
        );
    }
    assert!(
        c13_h2o_d2o
            .iter()
            .zip(c13_unrep.iter())
            .any(|(a, b)| (a.mu_ppm - b.mu_ppm).abs() > 1e-5),
        "legacy bundle must route 90% H2O/10% D2O to legacy s3 (not s6 Unreported)"
    );

    let h1_h2o_d2o = v2_legacy.predict_h1(&mol, Some("90% H2O/10% D2O")).unwrap();
    let h1_d2o = v2_legacy.predict_h1(&mol, Some("D2O")).unwrap();
    for (a, b) in h1_h2o_d2o.iter().zip(h1_d2o.iter()) {
        assert_eq!(
            a.mu_ppm, b.mu_ppm,
            "legacy bundle must give bit-identical 1H prediction for 90% H2O/10% D2O vs D2O"
        );
    }

    // 3. Shipped v0.19.4 bundle (`has_solvent_physics == true`) must enable solvent physics and
    // distinguish "90% H2O/10% D2O" (s6 + aqueous physics) from both "Unreported" and "D2O" (s3).
    let v2_shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("decode v0.19.4");
    assert!(
        v2_shipped.uses_solvent_physics(),
        "shipped v0.19.4 bundle must report uses_solvent_physics=true"
    );
    let s_c13_h2o_d2o = v2_shipped
        .predict_c13(&mol, Some("90% H2O/10% D2O"))
        .unwrap();
    let s_c13_d2o = v2_shipped.predict_c13(&mol, Some("D2O")).unwrap();
    let s_c13_unrep = v2_shipped.predict_c13(&mol, Some("Unreported")).unwrap();
    assert!(s_c13_h2o_d2o.iter().all(|p| p.mu_ppm.is_finite()));
    assert!(
        s_c13_h2o_d2o
            .iter()
            .zip(s_c13_unrep.iter())
            .any(|(a, b)| (a.mu_ppm - b.mu_ppm).abs() > 1e-5),
        "shipped v0.19.4 bundle must distinguish 90% H2O/10% D2O from Unreported"
    );
    assert!(
        s_c13_h2o_d2o
            .iter()
            .zip(s_c13_d2o.iter())
            .any(|(a, b)| (a.mu_ppm - b.mu_ppm).abs() > 1e-5),
        "shipped v0.19.4 bundle must distinguish 90% H2O/10% D2O (s6) from D2O (s3)"
    );
}

#[test]
fn test_p2_6_d2o_vs_h2o_d2o_exchangeable_h_suppression() {
    assert!(is_exchanging_solvent("D2O"));
    assert!(is_exchanging_solvent("heavy water"));
    assert!(!is_exchanging_solvent("90% H2O/10% D2O"));
    assert!(!is_exchanging_solvent("H2O/D2O"));

    let eth = AnalytMol::from_smiles("CCO").expect("ethanol");
    let opts = NmrPredictOptions {
        mode: NmrPredictorMode::Additivity,
        ..Default::default()
    };
    let pred_d2o = try_predict_nmr_with_options(&eth, NmrNucleus::H1, Some("D2O"), &opts)
        .expect("predict ethanol in D2O");
    let pred_90_10 =
        try_predict_nmr_with_options(&eth, NmrNucleus::H1, Some("90% H2O/10% D2O"), &opts)
            .expect("predict ethanol in 90% H2O/10% D2O");

    assert_eq!(
        pred_d2o.signals.len(),
        2,
        "pure D2O (s3) must suppress exchangeable OH, keeping only CH3 and CH2"
    );
    assert_eq!(
        pred_90_10.signals.len(),
        3,
        "90% H2O/10% D2O (s6) must score exchangeable OH (CH3, CH2, and OH)"
    );
    assert!(pred_90_10
        .signals
        .iter()
        .any(|s| s.broad && s.group_label == "OH"));
    assert!(!pred_d2o.signals.iter().any(|s| s.broad));

    // Also verify GnnOnly pipeline retains OH in 90% H2O/10% D2O and suppresses it in pure D2O
    let v2_shipped =
        NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin")).expect("decode v0.19.2");
    let gnn_opts = NmrPredictOptions {
        mode: NmrPredictorMode::GnnOnly,
        custom_gnn: Some(&v2_shipped),
        ..Default::default()
    };
    let gnn_d2o = try_predict_nmr_with_options(&eth, NmrNucleus::H1, Some("D2O"), &gnn_opts)
        .expect("gnn predict ethanol in D2O");
    let gnn_90_10 =
        try_predict_nmr_with_options(&eth, NmrNucleus::H1, Some("90% H2O/10% D2O"), &gnn_opts)
            .expect("gnn predict ethanol in 90% H2O/10% D2O");
    assert_eq!(gnn_d2o.signals.len(), 2);
    assert_eq!(gnn_90_10.signals.len(), 3);
}

#[test]
fn test_minor_hose_only_uses_legacy_h2o_d2o_index() {
    use nmr_core::octet_analyt::nmr_predict::{
        all_hose_codes, fnv1a_code_hash, perceive_topological_env, try_predict_nmr_with_options,
        NmrNucleus, NmrPredictOptions, NmrPredictorMode, OnmrShiftTable, OnmrTables, ShiftSource,
    };

    let mol = AnalytMol::from_smiles("CC").expect("ethane");
    let env = perceive_topological_env(&mol);
    let codes = all_hose_codes(&env, 0);
    let lv = codes.len() - 1;
    let base_hash = fnv1a_code_hash(NmrNucleus::C13, &codes[lv]);
    let solv_hash_d2o = fnv1a_code_hash(NmrNucleus::C13, &format!("D2O|{}", codes[lv]));

    let tables = OnmrTables {
        c13: OnmrShiftTable {
            hashes: vec![base_hash],
            shifts_centi_ppm: vec![1500],
            sds_centi_ppm: vec![50],
            counts: vec![20],
        },
        h1: OnmrShiftTable::default(),
        solvent_c13: Some(OnmrShiftTable {
            hashes: vec![solv_hash_d2o],
            shifts_centi_ppm: vec![3250],
            sds_centi_ppm: vec![50],
            counts: vec![20],
        }),
        solvent_h1: None,
    };

    let hose_opts = NmrPredictOptions {
        mode: NmrPredictorMode::HoseOnly,
        custom_hose: Some(&tables),
        custom_gnn: None,
    };
    let pred_90_10 =
        try_predict_nmr_with_options(&mol, NmrNucleus::C13, Some("90% H2O/10% D2O"), &hose_opts)
            .expect("hose predict 90/10 H2O/D2O");
    let pred_d2o = try_predict_nmr_with_options(&mol, NmrNucleus::C13, Some("D2O"), &hose_opts)
        .expect("hose predict D2O");
    let pred_unrep =
        try_predict_nmr_with_options(&mol, NmrNucleus::C13, Some("Unreported"), &hose_opts)
            .expect("hose predict Unreported");

    assert_eq!(pred_90_10.signals.len(), 1);
    assert_eq!(pred_90_10.signals[0].source, ShiftSource::Hose);
    assert_eq!(
        pred_90_10.signals[0].solvent.as_deref(),
        Some("D2O"),
        "HoseOnly without a GNN must look up legacy D2O solvent table for 90% H2O/10% D2O"
    );
    assert!((pred_90_10.signals[0].shift_ppm - 32.50).abs() < 1e-6);
    assert_eq!(
        pred_90_10.signals[0].shift_ppm,
        pred_d2o.signals[0].shift_ppm
    );
    assert!((pred_unrep.signals[0].shift_ppm - 15.00).abs() < 1e-6);
}

#[test]
fn test_quant_linear_neon_vs_scalar_arbitrary_shapes() {
    use nmr_core::octet_analyt::nmr_gnn::QuantLinear;

    let shapes = [
        (2usize, 17usize, 1usize),
        (2, 17, 7),
        (3, 21, 5),
        (48, 136, 65),
        (136, 426, 67),
    ];
    for &(out_dim, in_dim, batch) in &shapes {
        let mut weights_f32 = vec![0.0f32; out_dim * in_dim];
        for r in 0..out_dim {
            for c in 0..in_dim {
                let idx = (r * 131 + c * 17) as f32;
                weights_f32[r * in_dim + c] = (idx * 0.013).sin() * 0.5;
            }
        }
        let bias: Vec<f32> = (0..out_dim)
            .map(|r| (r as f32 * 0.11).cos() * 0.2)
            .collect();
        let ql = QuantLinear::quantize_from_f32(out_dim, in_dim, &weights_f32, &bias)
            .expect("quantize shape");

        let mut inputs = vec![0.0f32; batch * in_dim];
        for (idx, v) in inputs.iter_mut().enumerate() {
            *v = ((idx as f32) * 0.037).sin();
        }
        let mut out_batch = vec![0.0f32; batch * out_dim];
        ql.forward_batch(&inputs, batch, &mut out_batch);

        for b in 0..batch {
            let x = &inputs[b * in_dim..(b + 1) * in_dim];
            let mut single = vec![0.0f32; out_dim];
            ql.forward_into(x, &mut single);
            for r in 0..out_dim {
                let ref_dot: f64 = ql.weights_i8[r * in_dim..(r + 1) * in_dim]
                    .iter()
                    .zip(x.iter().take(in_dim))
                    .map(|(&w, &xv)| (w as f64) * (xv as f64))
                    .sum();
                let ref_val = (ref_dot * (ql.scales[r] as f64) + (ql.bias[r] as f64)) as f32;
                let db = (out_batch[b * out_dim + r] - ref_val).abs();
                let ds = (single[r] - ref_val).abs();
                assert!(
                    db < 1e-4 && ds < 1e-4,
                    "shape ({out_dim},{in_dim},{batch}) mismatch at ({b},{r}): batch={db}, single={ds}"
                );
            }
        }
    }
}

#[test]
fn test_v2_forward_both_and_predict_both_exact_parity_with_single_pass() {
    use nmr_core::octet_analyt::nmr_gnn::{
        try_extract_nmr_graph_features_t25_1_for_model,
        try_extract_nmr_graph_features_v2_for_model, NmrGnnBundle, TrainScaffoldTable,
        NODE_FEAT_DIM_V2_HBOND,
    };
    use nmr_core::octet_analyt::nmr_predict::{
        try_predict_nmr_both_with_options_and_scaffolds,
        try_predict_nmr_with_options_and_scaffolds, NmrNucleus, NmrPredictOptions,
        NmrPredictorMode,
    };

    let bundle = NmrGnnBundle::from_bytes(include_bytes!("../data/nmr_gnn_v2.bin"))
        .expect("decode embedded V2 bundle");
    let v2 = bundle.v2.as_ref().expect("v2 payload");
    assert!(v2.shared_dual_head);

    let scaf_bytes = include_bytes!("../data/nmr_train_scaffolds_v2.bin");
    let scaf_tbl = TrainScaffoldTable::from_bytes(scaf_bytes).expect("decode embedded scaffolds");

    let smiles_cases = [
        "CC(=O)Nc1ccc(O)cc1",
        "CC(C)NCC(O)COc1cccc2ccccc12",
        "CC(=O)O.[Na+]",
    ];
    for smi in smiles_cases {
        let mol = AnalytMol::from_smiles(smi).expect("parse smiles");
        for solv in [Some("CDCl3"), Some("DMSO-d6")] {
            if !smi.contains('.') {
                let nf = v2.c13.node_feat_dim;
                let use_phys = bundle.uses_solvent_physics();
                let feat = if nf == NODE_FEAT_DIM_V2_HBOND {
                    try_extract_nmr_graph_features_t25_1_for_model(&mol, solv, use_phys)
                } else {
                    try_extract_nmr_graph_features_v2_for_model(&mol, solv, use_phys)
                }
                .expect("extract features");

                let (both_c, both_h) = bundle
                    .forward_both_heavy_atoms(&feat, false)
                    .expect("forward_both_heavy_atoms");
                let single_c = bundle
                    .forward_all_heavy_atoms(&feat, true, false)
                    .expect("single C13");
                let single_h = bundle
                    .forward_all_heavy_atoms(&feat, false, false)
                    .expect("single H1");
                for (a, b) in both_c
                    .iter()
                    .zip(single_c.iter())
                    .chain(both_h.iter().zip(single_h.iter()))
                {
                    assert!((a.mu_ppm - b.mu_ppm).abs() < 1e-6);
                    assert!((a.sd_ppm - b.sd_ppm).abs() < 1e-6);
                    assert!((a.aleatoric_sd_ppm - b.aleatoric_sd_ppm).abs() < 1e-6);
                    assert!((a.epistemic_sd_ppm - b.epistemic_sd_ppm).abs() < 1e-6);
                }

                let m0 = &v2.c13.members[0];
                let (mc, mh) = m0.forward_both(&feat).expect("member forward_both");
                let sc = m0.forward(&feat, false).expect("member forward C13");
                let sh = m0.forward(&feat, true).expect("member forward H1");
                for (a, b) in mc.iter().zip(sc.iter()).chain(mh.iter().zip(sh.iter())) {
                    assert!((a.0 - b.0).abs() < 1e-6);
                    assert!((a.1 - b.1).abs() < 1e-6);
                }
            }

            for mode in [
                NmrPredictorMode::Ensemble,
                NmrPredictorMode::GnnOnly,
                NmrPredictorMode::HoseOnly,
                NmrPredictorMode::Additivity,
            ] {
                let opts = NmrPredictOptions {
                    mode,
                    custom_hose: None,
                    custom_gnn: Some(&bundle),
                };
                let (bc, bh) = try_predict_nmr_both_with_options_and_scaffolds(
                    &mol,
                    solv,
                    &opts,
                    Some(&scaf_tbl),
                )
                .expect("joint predict_nmr_both");
                let sc = try_predict_nmr_with_options_and_scaffolds(
                    &mol,
                    NmrNucleus::C13,
                    solv,
                    &opts,
                    Some(&scaf_tbl),
                )
                .expect("single predict_nmr C13");
                let sh = try_predict_nmr_with_options_and_scaffolds(
                    &mol,
                    NmrNucleus::H1,
                    solv,
                    &opts,
                    Some(&scaf_tbl),
                )
                .expect("single predict_nmr H1");
                assert_eq!(bc.signals.len(), sc.signals.len());
                assert_eq!(bh.signals.len(), sh.signals.len());
                for (p, q) in bc
                    .signals
                    .iter()
                    .zip(sc.signals.iter())
                    .chain(bh.signals.iter().zip(sh.signals.iter()))
                {
                    assert_eq!(p.atoms, q.atoms);
                    assert_eq!(p.shift_ppm, q.shift_ppm);
                    assert!((p.sd_ppm - q.sd_ppm).abs() < 1e-9);
                    assert_eq!(p.source, q.source);
                }
            }
        }
    }
}

#[test]
fn test_v2_forward_both_non_shared_member_err_and_bundle_fallback() {
    use nmr_core::octet_analyt::nmr_gnn::{
        try_extract_nmr_graph_features_v2_for_model, GineEnsemble, GnnBundleMetadata, NmrGnnBundle,
        NmrGnnV2Bundle, NmrGnnV2Ensemble, NmrGnnV2Member, EDGE_FEAT_DIM_V2,
        FERRIC_NMRGNN_VERSION_V2, NODE_FEAT_DIM_V2,
    };

    let mol = AnalytMol::from_smiles("CCO").expect("ethanol");
    let feat = try_extract_nmr_graph_features_v2_for_model(&mol, Some("CDCl3"), false)
        .expect("extract features");
    let m_c = NmrGnnV2Member::zeros(16, 8, 2, false, false).expect("non-shared c member");
    let m_h = NmrGnnV2Member::zeros(16, 8, 2, false, false).expect("non-shared h member");
    assert!(
        m_c.forward_both(&feat).is_err(),
        "NmrGnnV2Member::forward_both must reject shared_dual_head=false"
    );

    let bundle = NmrGnnBundle {
        version: FERRIC_NMRGNN_VERSION_V2,
        weights_trained: true,
        metadata: GnnBundleMetadata::default(),
        c13: GineEnsemble::empty(16, 2),
        h1: GineEnsemble::empty(16, 2),
        v2: Some(NmrGnnV2Bundle {
            shared_dual_head: false,
            c13: NmrGnnV2Ensemble {
                hidden_dim: 16,
                edge_dim: 8,
                num_layers: 2,
                node_feat_dim: NODE_FEAT_DIM_V2,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: false,
                has_xh_head: false,
                has_solvent_physics: false,
                sigma_scale: 1.0,
                sigma_scale_h1: 1.0,
                members: vec![m_c],
            },
            h1: Some(NmrGnnV2Ensemble {
                hidden_dim: 16,
                edge_dim: 8,
                num_layers: 2,
                node_feat_dim: NODE_FEAT_DIM_V2,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: false,
                has_xh_head: false,
                has_solvent_physics: false,
                sigma_scale: 1.0,
                sigma_scale_h1: 1.0,
                members: vec![m_h],
            }),
        }),
    };
    let (bc, bh) = bundle
        .forward_both_heavy_atoms(&feat, false)
        .expect("bundle fallback must support shared_dual_head=false");
    let sc = bundle.forward_all_heavy_atoms(&feat, true, false).unwrap();
    let sh = bundle.forward_all_heavy_atoms(&feat, false, false).unwrap();
    assert_eq!(bc.len(), sc.len());
    assert_eq!(bh.len(), sh.len());
}

fn build_dummy_v2_t25_member(
    hidden_dim: usize,
    edge_dim: usize,
    num_layers: usize,
    vn_rank: Option<usize>,
    seed: u64,
) -> Result<NmrGnnV2Member, NmrGnnError> {
    let mut s = seed;
    let s_dim = SOLVENT_TOTAL_DIM_T25_1;
    let xh_slice = 19 + HBOND_FEAT_DIM;
    let node_enc = next_ql(
        &mut s,
        hidden_dim,
        NODE_FEAT_DIM_V2_HBOND + s_dim,
        0.2,
        0.05,
    )?;
    let node_norm = next_ln(&mut s, hidden_dim);
    let edge_init = next_ql(&mut s, edge_dim, EDGE_FEAT_DIM_V2, 0.2, 0.05)?;
    let edge_init_norm = next_ln(&mut s, edge_dim);

    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        s = s.wrapping_add(31);
        layers.push(EdgeGatedLayerV2 {
            eps: 0.05 * ((l % 3) as f32),
            edge_u: next_ql(&mut s, edge_dim, hidden_dim, 0.15, 0.02)?,
            edge_v: next_ql(&mut s, edge_dim, hidden_dim, 0.15, 0.02)?,
            edge_e: next_ql(&mut s, edge_dim, edge_dim, 0.15, 0.02)?,
            edge_norm: next_ln(&mut s, edge_dim),
            gate_e: next_ql(&mut s, hidden_dim, edge_dim, 0.15, 0.02)?,
            msg_e: next_ql(&mut s, hidden_dim, edge_dim, 0.15, 0.02)?,
            alpha_mean: deterministic_vec(hidden_dim, s, 0.5),
            mlp1: next_ql(&mut s, hidden_dim, hidden_dim, 0.15, 0.02)?,
            norm1: next_ln(&mut s, hidden_dim),
            mlp2: next_ql(&mut s, hidden_dim, hidden_dim, 0.15, 0.02)?,
            norm2: next_ln(&mut s, hidden_dim),
        });
    }

    let compact_vn = match vn_rank {
        Some(r) => Some(nmr_core::octet_analyt::nmr_gnn::CompactVirtualNodeV2 {
            vn_rank: r,
            vn_init: next_ql(&mut s, hidden_dim, s_dim, 0.2, 0.05)?,
            fc1: next_ql(&mut s, r, hidden_dim, 0.2, 0.05)?,
            norm1: next_ln(&mut s, r),
            fc2: next_ql(&mut s, hidden_dim, r, 0.2, 0.05)?,
            norm2: next_ln(&mut s, hidden_dim),
        }),
        None => None,
    };

    let jk_dim = 3 * hidden_dim + s_dim;
    let xh_d = hidden_dim / 2;
    Ok(NmrGnnV2Member {
        hidden_dim,
        edge_dim,
        node_feat_dim: NODE_FEAT_DIM_V2_HBOND,
        edge_feat_dim: EDGE_FEAT_DIM_V2,
        shared_dual_head: true,
        has_xh_head: true,
        has_solvent_physics: true,
        compact_vn,
        node_enc,
        node_norm,
        edge_init,
        edge_init_norm,
        layers,
        head_fc1: next_ql(&mut s, hidden_dim, jk_dim, 0.2, 0.05)?,
        head_norm: next_ln(&mut s, hidden_dim),
        head_fc2: next_ql(&mut s, 2, hidden_dim, 0.4, 0.8)?,
        head_h1_fc1: Some(next_ql(&mut s, hidden_dim, jk_dim, 0.2, 0.05)?),
        head_h1_norm: Some(next_ln(&mut s, hidden_dim)),
        head_h1_fc2: Some(next_ql(&mut s, 2, hidden_dim, 0.3, 0.5)?),
        xh_fc1: Some(next_ql(
            &mut s,
            xh_d,
            hidden_dim + xh_slice + s_dim,
            0.2,
            0.05,
        )?),
        xh_norm: Some(next_ln(&mut s, xh_d)),
        xh_fc2: Some(next_ql(&mut s, 2, xh_d, 0.25, 0.2)?),
    })
}

#[test]
fn test_v2_heterogeneous_k8_compact_vn_roundtrip_budget_and_validation() {
    use nmr_core::octet_analyt::nmr_gnn::{CompactVirtualNodeV2, MAX_VN_RANK};

    let mut members = Vec::with_capacity(8);
    for k in 0..4u64 {
        members.push(build_dummy_v2_t25_member(136, 48, 7, None, 100 + k * 41).unwrap());
    }
    for k in 0..4u64 {
        members.push(build_dummy_v2_t25_member(136, 48, 7, Some(32), 500 + k * 41).unwrap());
    }

    let bundle = NmrGnnBundle::new_v2_trained(
        NmrGnnV2Bundle {
            shared_dual_head: true,
            c13: NmrGnnV2Ensemble {
                hidden_dim: 136,
                edge_dim: 48,
                num_layers: 7,
                node_feat_dim: NODE_FEAT_DIM_V2_HBOND,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: true,
                has_xh_head: true,
                has_solvent_physics: true,
                sigma_scale: 1.0,
                sigma_scale_h1: 1.0,
                members,
            },
            h1: None,
        },
        GnnBundleMetadata::default(),
    );

    let bytes = bundle.to_bytes().expect("serialize K=8 Leg 2 bundle");
    assert!(
        bytes.len() <= 5_500_000,
        "K=8 Leg 2 GNN bundle {} B exceeds 5.5 MB GNN gate",
        bytes.len()
    );
    let meta_len = u32::from_le_bytes(bytes[52..56].try_into().unwrap()) as usize;
    let ens_flags = bytes[52 + 4 + meta_len + 1 + 12];
    assert_ne!(
        ens_flags & (1 << 3),
        0,
        "V2_ENSEMBLE_FLAG_HAS_COMPACT_VN must be set"
    );

    let decoded = NmrGnnBundle::from_bytes(&bytes).expect("roundtrip K=8 Leg 2 bundle");
    assert_eq!(decoded, bundle);

    for (smi, solv) in [
        ("CC(=O)Oc1ccccc1C(=O)O", Some("CDCl3")),
        ("CCO", Some("90% H2O/10% D2O")),
    ] {
        let mol = AnalytMol::from_smiles(smi).expect("parse smiles");
        let (c_preds, h_preds, _) = decoded
            .predict_both_with_scaffold_hash(&mol, solv, false)
            .expect("predict_both on K=8 Leg 2 bundle");
        assert!(!c_preds.is_empty() && !h_preds.is_empty());
        for p in c_preds.iter().chain(h_preds.iter()) {
            assert!(p.mu_ppm.is_finite() && p.sd_ppm.is_finite() && p.sd_ppm > 0.0);
        }
    }

    // Reject vn_rank > MAX_VN_RANK
    let mut bad_member = build_dummy_v2_t25_member(136, 48, 7, Some(32), 999).unwrap();
    bad_member.compact_vn.as_mut().unwrap().vn_rank = MAX_VN_RANK + 1;
    assert!(
        bad_member.validate().is_err(),
        "vn_rank > MAX_VN_RANK must be rejected"
    );

    // Measure K=8 Leg 2 release CPU latency (predict_both_with_scaffold_hash: feat + 13C + 1H).
    let bench_mols = [
        AnalytMol::from_smiles("CC(=O)Oc1ccccc1C(=O)O").unwrap(),
        AnalytMol::from_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap(),
        AnalytMol::from_smiles("CC(C)Cc1ccc(C(C)C(=O)O)cc1").unwrap(),
        AnalytMol::from_smiles("Oc1ccc2c(c1)CCC1C2CCC2(C)C1CCC2=O").unwrap(),
        AnalytMol::from_smiles("C[C@@H](N)C(=O)O").unwrap(),
    ];
    for mol in &bench_mols {
        let _ = decoded
            .predict_both_with_scaffold_hash(mol, Some("90% H2O/10% D2O"), false)
            .unwrap();
    }
    let mut feat_ns = 0u128;
    let mut fwd_ns = 0u128;
    let iters = 20usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        for mol in &bench_mols {
            let tf = std::time::Instant::now();
            let feat =
                try_extract_nmr_graph_features_t25_1_for_model(mol, Some("90% H2O/10% D2O"), true)
                    .unwrap();
            feat_ns += tf.elapsed().as_nanos();
            let tm = std::time::Instant::now();
            let _ = decoded.forward_both_heavy_atoms(&feat, false).unwrap();
            fwd_ns += tm.elapsed().as_nanos();
        }
    }
    let denom = (iters * bench_mols.len()) as f64;
    let ms_per_mol = (t0.elapsed().as_secs_f64() * 1000.0) / denom;
    let feat_ms = (feat_ns as f64 / 1e6) / denom;
    let fwd_ms = (fwd_ns as f64 / 1e6) / denom;
    eprintln!(
        "V2 K=8 Leg 2 (4x V2 + 4x CompactVN_r32) D=136 L=7 bundle={} bytes, both_heads total={ms_per_mol:.3} ms/mol (feat={feat_ms:.3}, fwd={fwd_ms:.3})",
        bytes.len()
    );

    // Zero-rank / no-VN bundle omits V2_ENSEMBLE_FLAG_HAS_COMPACT_VN
    let no_vn_bundle = build_dummy_v2_bundle(true, true);
    let no_vn_bytes = no_vn_bundle.to_bytes().unwrap();
    let no_vn_meta_len = u32::from_le_bytes(no_vn_bytes[52..56].try_into().unwrap()) as usize;
    let no_vn_flags = no_vn_bytes[52 + 4 + no_vn_meta_len + 1 + 12];
    assert_eq!(no_vn_flags & (1 << 3), 0, "no-VN bundle must omit VN flag");
    let _ = CompactVirtualNodeV2::zeros(136, SOLVENT_TOTAL_DIM_T25_1, 32).unwrap();
}

#[test]
fn test_v2_rejects_unknown_ensemble_flag_bits() {
    let base_bundle = build_dummy_v2_bundle(true, true);
    let base_bytes = base_bundle.to_bytes().unwrap();
    let meta_len = u32::from_le_bytes(base_bytes[52..56].try_into().unwrap()) as usize;
    let ens_flags_idx = 52 + 4 + meta_len + 1 + 12;

    for bad_bit in [1u8 << 4, 1u8 << 7] {
        let mut mutated = base_bytes.clone();
        mutated[ens_flags_idx] |= bad_bit;
        let resigned = resign_bundle_bytes(mutated);
        let err = NmrGnnBundle::from_bytes(&resigned)
            .expect_err("unknown V2 ensemble flag bits must be rejected");
        match err {
            NmrGnnError::InvalidFormat(msg) => {
                assert!(
                    msg.contains("unknown bits"),
                    "unexpected InvalidFormat message: {msg}"
                );
            }
            other => panic!("expected InvalidFormat for unknown flag bit, got {other:?}"),
        }
    }
}

#[test]
fn test_v2_tiny_heterogeneous_compact_vn_pytorch_parity() {
    #[derive(serde::Deserialize)]
    struct ParityCase {
        name: String,
        smiles: String,
        solvent: String,
        c13_preds: Vec<(usize, f64, f64)>,
        h1_preds: Vec<(usize, f64, f64)>,
    }
    #[derive(serde::Deserialize)]
    struct ParityDoc {
        bundle_bytes: usize,
        bundle_sha256: String,
        cases: Vec<ParityCase>,
    }

    let bundle_bytes = include_bytes!("fixtures/tiny_leg2_compact_vn.bin");
    let parity: ParityDoc =
        serde_json::from_str(include_str!("fixtures/tiny_leg2_compact_vn_parity.json"))
            .expect("parse tiny_leg2_compact_vn_parity.json");
    assert_eq!(bundle_bytes.len(), parity.bundle_bytes);
    assert_eq!(sha256_hex(bundle_bytes), parity.bundle_sha256);

    let bundle = NmrGnnBundle::from_bytes(bundle_bytes).expect("decode tiny V2+CompactVN bundle");
    let v2 = bundle.v2.as_ref().expect("v2 payload");
    assert_eq!(v2.c13.members.len(), 2);
    assert!(v2.c13.members[0].compact_vn.is_none());
    assert_eq!(
        v2.c13.members[1]
            .compact_vn
            .as_ref()
            .expect("compact_vn member")
            .vn_rank,
        4
    );

    let mut max_abs_diff = 0.0f64;
    for case in &parity.cases {
        let mol = AnalytMol::from_smiles(&case.smiles).expect("parse smiles");
        let (both_c, both_h, _) = bundle
            .predict_both_with_scaffold_hash(&mol, Some(&case.solvent), false)
            .expect("predict_both_with_scaffold_hash");
        let single_c = bundle
            .predict_c13(&mol, Some(&case.solvent))
            .expect("predict_c13");
        let single_h = bundle
            .predict_h1(&mol, Some(&case.solvent))
            .expect("predict_h1");

        assert_eq!(
            both_c.len(),
            case.c13_preds.len(),
            "{} 13C count mismatch",
            case.name
        );
        assert_eq!(
            both_h.len(),
            case.h1_preds.len(),
            "{} 1H count mismatch",
            case.name
        );

        for ((pred, single), &(exp_hi, exp_mu, exp_sd)) in
            both_c.iter().zip(single_c.iter()).zip(&case.c13_preds)
        {
            assert_eq!(pred.heavy_idx, exp_hi, "{} 13C heavy_idx", case.name);
            assert_eq!(single.heavy_idx, exp_hi);
            let d_mu = (pred.mu_ppm - exp_mu).abs();
            let d_sd = (pred.sd_ppm - exp_sd).abs();
            max_abs_diff = max_abs_diff
                .max(d_mu)
                .max(d_sd)
                .max((single.mu_ppm - exp_mu).abs())
                .max((single.sd_ppm - exp_sd).abs());
            assert!(
                d_mu < 1e-4 && d_sd < 1e-4,
                "{} 13C atom {} parity exceeded 1e-4 ppm: d_mu={d_mu:.3e}, d_sd={d_sd:.3e}",
                case.name,
                exp_hi
            );
        }

        for ((pred, single), &(exp_hi, exp_mu, exp_sd)) in
            both_h.iter().zip(single_h.iter()).zip(&case.h1_preds)
        {
            assert_eq!(pred.heavy_idx, exp_hi, "{} 1H heavy_idx", case.name);
            assert_eq!(single.heavy_idx, exp_hi);
            let d_mu = (pred.mu_ppm - exp_mu).abs();
            let d_sd = (pred.sd_ppm - exp_sd).abs();
            max_abs_diff = max_abs_diff
                .max(d_mu)
                .max(d_sd)
                .max((single.mu_ppm - exp_mu).abs())
                .max((single.sd_ppm - exp_sd).abs());
            assert!(
                d_mu < 1e-4 && d_sd < 1e-4,
                "{} 1H atom {} parity exceeded 1e-4 ppm: d_mu={d_mu:.3e}, d_sd={d_sd:.3e}",
                case.name,
                exp_hi
            );
        }
    }
    assert!(
        max_abs_diff < 1e-4,
        "max PyTorch-vs-Rust parity diff {max_abs_diff:.3e} >= 1e-4 ppm"
    );
}

#[test]
fn test_v2_parallel_member_inference_bit_identical_to_serial() {
    use nmr_core::octet_analyt::nmr_gnn::{
        try_extract_nmr_graph_features_t25_1_for_model, AtomShiftPrediction, NODE_FEAT_DIM_V2_HBOND,
    };

    let mut members = Vec::with_capacity(8);
    for k in 0..4u64 {
        members.push(build_dummy_v2_t25_member(64, 24, 3, None, 200 + k * 41).unwrap());
    }
    for k in 0..4u64 {
        members.push(build_dummy_v2_t25_member(64, 24, 3, Some(16), 600 + k * 41).unwrap());
    }
    let bundle = NmrGnnBundle::new_v2_trained(
        NmrGnnV2Bundle {
            shared_dual_head: true,
            c13: NmrGnnV2Ensemble {
                hidden_dim: 64,
                edge_dim: 24,
                num_layers: 3,
                node_feat_dim: NODE_FEAT_DIM_V2_HBOND,
                edge_feat_dim: EDGE_FEAT_DIM_V2,
                shared_dual_head: true,
                has_xh_head: true,
                has_solvent_physics: true,
                sigma_scale: 1.07,
                sigma_scale_h1: 1.13,
                members,
            },
            h1: None,
        },
        GnnBundleMetadata {
            sigma_scale_h1_xh: 1.35,
            ..Default::default()
        },
    );

    let cases = [
        ("CC(=O)Oc1ccccc1C(=O)O", Some("CDCl3")),
        ("C[C@@H](N)C(=O)O", Some("90% H2O/10% D2O")),
        (
            "CC(=O)Nc1ccc(OCC(O)CN2CCN(CC2)C(=O)c2ccccc2)cc1",
            Some("DMSO-d6"),
        ),
    ];

    let assert_bit_eq = |par: &[AtomShiftPrediction], ser: &[AtomShiftPrediction], label: &str| {
        assert_eq!(par.len(), ser.len(), "{label} len mismatch");
        for (a, b) in par.iter().zip(ser.iter()) {
            assert_eq!(a.heavy_idx, b.heavy_idx);
            assert_eq!(a.mol_atom_idx, b.mol_atom_idx);
            assert_eq!(a.element, b.element);
            assert_eq!(a.total_h, b.total_h);
            assert_eq!(a.mu_ppm.to_bits(), b.mu_ppm.to_bits(), "{label} mu bits");
            assert_eq!(a.sd_ppm.to_bits(), b.sd_ppm.to_bits(), "{label} sd bits");
            assert_eq!(
                a.aleatoric_sd_ppm.to_bits(),
                b.aleatoric_sd_ppm.to_bits(),
                "{label} alea bits"
            );
            assert_eq!(
                a.epistemic_sd_ppm.to_bits(),
                b.epistemic_sd_ppm.to_bits(),
                "{label} epi bits"
            );
            assert_eq!(a.member_mus.len(), b.member_mus.len());
            for (ma, mb) in a.member_mus.iter().zip(b.member_mus.iter()) {
                assert_eq!(ma.to_bits(), mb.to_bits(), "{label} member_mu bits");
            }
            for (sa, sb) in a.member_sigmas.iter().zip(b.member_sigmas.iter()) {
                assert_eq!(sa.to_bits(), sb.to_bits(), "{label} member_sigma bits");
            }
        }
    };

    // Build an explicit single-member serial reference ensemble (`k=1` serial per member? No:
    // test against serial `NmrGnnV2Member::forward_both` + exact same `aggregate` formula).
    let v2 = bundle.v2.as_ref().unwrap();
    let feats: Vec<_> = cases
        .iter()
        .map(|(smi, solv)| {
            let mol = AnalytMol::from_smiles(smi).unwrap();
            try_extract_nmr_graph_features_t25_1_for_model(&mol, *solv, true).unwrap()
        })
        .collect();

    for (idx, feat) in feats.iter().enumerate() {
        let (par_c, par_h) = bundle.forward_both_heavy_atoms(feat, false).unwrap();
        let single_c = bundle.forward_all_heavy_atoms(feat, true, false).unwrap();
        let single_h = bundle.forward_all_heavy_atoms(feat, false, false).unwrap();
        assert_bit_eq(&par_c, &single_c, &format!("case{idx}_both_vs_single_c"));
        assert_bit_eq(&par_h, &single_h, &format!("case{idx}_both_vs_single_h"));

        // Independent strictly-serial member loop
        let mut ser_c_outs = Vec::with_capacity(v2.c13.members.len());
        let mut ser_h_outs = Vec::with_capacity(v2.c13.members.len());
        for m in &v2.c13.members {
            let (mc, mh) = m.forward_both(feat).unwrap();
            ser_c_outs.push(mc);
            ser_h_outs.push(mh);
        }
        let k = v2.c13.members.len() as f64;
        for i in 0..feat.num_atoms {
            let mut mus_c = Vec::new();
            let mut sigs_c = Vec::new();
            for m in &ser_c_outs {
                mus_c.push(m[i].0);
                sigs_c.push(m[i].1 * (v2.c13.sigma_scale as f64));
            }
            let mu_c = mus_c.iter().sum::<f64>() / k;
            let al_c = sigs_c.iter().map(|&s| s * s).sum::<f64>() / k;
            let ep_c = mus_c.iter().map(|&m| (m - mu_c) * (m - mu_c)).sum::<f64>() / k;
            let sd_c = (al_c + ep_c).sqrt();
            assert_eq!(par_c[i].mu_ppm.to_bits(), mu_c.to_bits());
            assert_eq!(par_c[i].sd_ppm.to_bits(), sd_c.to_bits());

            let mut mus_h = Vec::new();
            let mut sigs_h = Vec::new();
            for m in &ser_h_outs {
                mus_h.push(m[i].0);
                sigs_h.push(m[i].1 * (v2.c13.sigma_scale_h1 as f64));
            }
            let mu_h = mus_h.iter().sum::<f64>() / k;
            let al_h = sigs_h.iter().map(|&s| s * s).sum::<f64>() / k;
            let ep_h = mus_h.iter().map(|&m| (m - mu_h) * (m - mu_h)).sum::<f64>() / k;
            let is_ch = feat.x_node[i * NODE_FEAT_DIM_V2_HBOND] >= 0.5;
            let xh_mult = if is_ch {
                1.0
            } else {
                bundle.metadata.sigma_scale_h1_xh as f64
            };
            let sd_h = (al_h + ep_h).sqrt() * xh_mult;
            assert_eq!(par_h[i].mu_ppm.to_bits(), mu_h.to_bits());
            assert_eq!(par_h[i].sd_ppm.to_bits(), sd_h.to_bits());
        }
    }

    // Concurrent external molecule callers (exercising oversubscription guard) must also match bit-identically
    let (ref_c, ref_h) = bundle.forward_both_heavy_atoms(&feats[2], false).unwrap();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(s.spawn(|| bundle.forward_both_heavy_atoms(&feats[2], false).unwrap()));
        }
        for h in handles {
            let (cc, ch) = h.join().unwrap();
            assert_bit_eq(&cc, &ref_c, "concurrent_c");
            assert_bit_eq(&ch, &ref_h, "concurrent_h");
        }
    });
}
