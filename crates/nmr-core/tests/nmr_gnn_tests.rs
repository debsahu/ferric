//! Unit and integration tests for `nmr_core::octet_analyt::nmr_gnn`.

use nmr_core::octet_analyt::nmr_gnn::{
    extract_nmr_graph_features, solvent_to_index, try_extract_nmr_graph_features, GineEnsemble,
    GineLayer, GineMember, GnnBundleMetadata, LayerNormParams, NmrGnnBundle, NmrGnnError,
    QuantLinear, EDGE_FEAT_DIM, FERRIC_NMRGNN_MAGIC, MAX_ATOMS, MAX_BUNDLE_BYTES, NODE_FEAT_DIM,
    SOLVENT_DIM,
};
use nmr_core::octet_analyt::{AnalytAtom, AnalytBond, AnalytMol, BondStereoTag};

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
    for old_i in 0..n_base {
        let new_mol_i = old_to_new_mol_idx[old_i];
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
