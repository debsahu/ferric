//! Unit and integration tests for `nmr_core::octet_analyt::nmr_gnn`.

use nmr_core::octet_analyt::nmr_gnn::{
    extract_nmr_graph_features, solvent_to_index, try_extract_nmr_graph_features, GineEnsemble,
    GineLayer, GineMember, GnnBundleMetadata, LayerNormParams, NmrGnnBundle, NmrGnnError,
    QuantLinear, EDGE_FEAT_DIM, FERRIC_NMRGNN_MAGIC, MAX_ATOMS, MAX_BUNDLE_BYTES, NODE_FEAT_DIM,
    SOLVENT_DIM,
};
use nmr_core::octet_analyt::{AnalytAtom, AnalytBond, AnalytMol, BondStereoTag};
use nmr_core::octet_mol::{
    clean_2d, parse_inchi, parse_smiles, read_mol, write_inchi, write_mol_v2000, Molecule,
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
    assert_eq!(solvent_to_index(Some("H2O/D2O")), 3);
    assert_eq!(solvent_to_index(Some("90% H2O / 10% D2O")), 3);
    assert_eq!(solvent_to_index(Some("H2O + D2O")), 3);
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
