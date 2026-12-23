//! Clean-room verification tests for `nmr_core::chem_render` (Spec 26 §3.3, T32.2).

use flate2::read::ZlibDecoder;
use nmr_core::chem_render::{
    build_peptide_scene, chair_sprout_vectors, compile_scene_primitives, element_cpk_color,
    encode_rgba_png, expand_multiplet_lines_hz, flatten_path_commands, fuse_polygon_on_bond,
    implicit_hydrogens, is_h_first_element, layout_atom_label, make_chair_cyclohexane_scene,
    normalize_amino_acid_code, parse_peptide_sequence, perceive_small_rings, regular_polygon_scene,
    render_scene_pdf, render_scene_png, render_scene_png_default, render_scene_ppm,
    render_scene_svg, text_advance_pt, tokenize_chemical_formula, ArrowKind, BondOrder, BondStereo,
    BracketStyle, DocumentStyle, DoubleBondSide, JournalStyle, LabelDirection, OrbitalShading,
    OrbitalType, PageSetup, PathCmd, PushingArrowKind, RenderScene, RgbaColor, SceneAtom,
    SceneBond, SceneBracket, SceneCurvedArrow, SceneOrbital, SceneReactionArrow, SceneRingFill,
    SceneSpectrum1D, SceneText, SceneTlcPlate, ScriptKind, SpectrumSignal1D, TemplateCategory,
    TemplateLibrary, TlcSpot, TlcSpotStyle, VectorPrimitive, HIGHLIGHT_PALETTE, INK_PALETTE,
};
use std::collections::HashSet;
use std::f64::consts::PI;
use std::io::Read;

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn verify_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    assert!(bytes.len() > 8 + 25 + 12, "PNG too short");
    assert_eq!(
        &bytes[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "invalid PNG signature"
    );

    let mut pos = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut idat = Vec::new();

    while pos < bytes.len() {
        assert!(pos + 12 <= bytes.len(), "truncated PNG chunk");
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let payload_end = pos + 8 + len;
        assert!(payload_end + 4 <= bytes.len(), "truncated PNG payload");
        let payload = &bytes[pos + 8..payload_end];
        let expected_crc =
            u32::from_be_bytes(bytes[payload_end..payload_end + 4].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[pos + 4..payload_end]);
        assert_eq!(
            actual_crc,
            expected_crc,
            "CRC mismatch for chunk {:?}",
            std::str::from_utf8(ctype)
        );

        match ctype {
            b"IHDR" => {
                assert_eq!(len, 13);
                width = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                height = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                assert_eq!(payload[8], 8, "expected 8-bit depth");
                assert_eq!(payload[9], 6, "expected RGBA color type");
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => {
                assert_eq!(len, 0);
                saw_iend = true;
            }
            _ => {}
        }
        pos = payload_end + 4;
    }

    assert!(saw_ihdr, "missing IHDR");
    assert!(saw_iend, "missing IEND");
    assert!(!idat.is_empty(), "missing IDAT");

    let mut decoder = ZlibDecoder::new(idat.as_slice());
    let mut raw = Vec::new();
    decoder.read_to_end(&mut raw).expect("valid zlib stream");
    let expected_raw = (width as usize * 4 + 1) * height as usize;
    assert_eq!(raw.len(), expected_raw, "decoded scanline length mismatch");
    (width, height, raw)
}

fn verify_pdf_structure(pdf: &[u8]) {
    assert!(pdf.starts_with(b"%PDF-1.4\n"), "missing %PDF-1.4 header");
    let text = String::from_utf8_lossy(pdf);
    assert!(text.contains("%%EOF"), "missing %%EOF");
    assert!(text.contains("/Type /Catalog"), "missing Catalog");
    assert!(text.contains("/Type /Page"), "missing Page");
    assert!(text.contains("/BaseFont /Helvetica"), "missing Helvetica");

    let startxref_idx = text.rfind("startxref\n").expect("missing startxref");
    let after = &text[startxref_idx + "startxref\n".len()..];
    let xref_off: usize = after
        .lines()
        .next()
        .expect("missing xref offset line")
        .trim()
        .parse()
        .expect("numeric xref offset");
    assert_eq!(&pdf[xref_off..xref_off + 5], b"xref\n", "bad xref offset");

    let xref_section = String::from_utf8_lossy(&pdf[xref_off..startxref_idx]);
    let mut lines = xref_section.lines();
    assert_eq!(lines.next(), Some("xref"));
    let header_parts: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
    let count: usize = header_parts[1].parse().unwrap();
    assert!(count >= 5);

    let free_entry = lines.next().unwrap();
    assert_eq!(free_entry.len(), 19, "xref entry must be 20 bytes incl LF");
    assert!(free_entry.ends_with(" f "));

    for obj_num in 1..count {
        let entry = lines.next().expect("missing xref entry");
        assert_eq!(entry.len(), 19, "xref entry must be 20 bytes incl LF");
        assert!(entry.ends_with(" n "), "expected in-use entry: {entry}");
        let off: usize = entry[..10].parse().expect("valid 10-digit offset");
        let expected_prefix = format!("{obj_num} 0 obj\n");
        assert!(
            pdf[off..].starts_with(expected_prefix.as_bytes()),
            "object {obj_num} offset mismatch: got {:?}",
            String::from_utf8_lossy(&pdf[off..(off + 16).min(pdf.len())])
        );
    }
}

fn rich_kitchen_sink_scene() -> RenderScene {
    let mut s = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, false);
    for b in &mut s.bonds {
        b.order = BondOrder::Aromatic;
    }
    s.ring_fills.push(SceneRingFill {
        atoms: (0..6).collect(),
        color: HIGHLIGHT_PALETTE[0].1,
    });
    s.aromatic_circles.push((0..6).collect());

    let extra_start = s.atoms.len();
    for i in 0..10 {
        s.add_atom(SceneAtom::carbon(2.0 + i as f64 * 0.9, 0.0));
    }
    s.atoms[extra_start].label = "O".to_string();
    s.atoms[extra_start].cip_label = Some("R".to_string());
    s.atoms[extra_start].lone_pairs = 2;
    s.atoms[extra_start].highlight = Some(HIGHLIGHT_PALETTE[2].1);

    s.atoms[extra_start + 1].label = "N".to_string();
    s.atoms[extra_start + 1].charge = 1;
    s.atoms[extra_start + 1].isotope = Some(15);

    s.atoms[extra_start + 2].label = "C".to_string();
    s.atoms[extra_start + 2].radical = 1;
    s.atoms[extra_start + 2].show_carbon = true;

    s.atoms[extra_start + 3].label = "C".to_string();
    s.atoms[extra_start + 3].text = Some("A & <B> \"C\" 'D'".to_string());

    // Cover every BondOrder & BondStereo variant.
    let all_bonds = [
        (0, extra_start, BondOrder::Single, BondStereo::None),
        (
            extra_start,
            extra_start + 1,
            BondOrder::Single,
            BondStereo::UpWedge,
        ),
        (
            extra_start + 1,
            extra_start + 2,
            BondOrder::Single,
            BondStereo::DownHash,
        ),
        (
            extra_start + 2,
            extra_start + 3,
            BondOrder::Single,
            BondStereo::UpHollow,
        ),
        (
            extra_start + 3,
            extra_start + 4,
            BondOrder::Single,
            BondStereo::Wavy,
        ),
        (
            extra_start + 4,
            extra_start + 5,
            BondOrder::Single,
            BondStereo::Dative,
        ),
        (
            extra_start + 5,
            extra_start + 6,
            BondOrder::Single,
            BondStereo::Bold,
        ),
        (
            extra_start + 6,
            extra_start + 7,
            BondOrder::Single,
            BondStereo::Dashed,
        ),
        (
            extra_start + 7,
            extra_start + 8,
            BondOrder::Double,
            BondStereo::CrossedDouble,
        ),
        (
            extra_start + 8,
            extra_start + 9,
            BondOrder::Triple,
            BondStereo::None,
        ),
        (
            extra_start + 4,
            extra_start + 6,
            BondOrder::Quadruple,
            BondStereo::None,
        ),
        (
            extra_start,
            extra_start + 5,
            BondOrder::HydrogenBond,
            BondStereo::None,
        ),
    ];
    for (a, b, order, stereo) in all_bonds {
        let mut bnd = SceneBond::new(a, b, order);
        bnd.stereo = stereo;
        if stereo == BondStereo::CrossedDouble {
            bnd.ez_label = Some("E/Z".to_string());
        }
        s.add_bond(bnd);
    }

    let mut dbl = SceneBond::double(1, 2);
    dbl.side = DoubleBondSide::Right;
    s.add_bond(dbl);

    for (i, kind) in [
        ArrowKind::Solid,
        ArrowKind::Equilibrium,
        ArrowKind::UnbalancedEquilibrium,
        ArrowKind::Resonance,
        ArrowKind::Retrosynthetic,
        ArrowKind::NoGo,
        ArrowKind::Dashed,
    ]
    .into_iter()
    .enumerate()
    {
        s.reaction_arrows.push(SceneReactionArrow {
            from: [-2.0 + i as f64 * 1.8, -2.5],
            to: [-0.7 + i as f64 * 1.8, -2.5],
            kind,
            above_text: Some("H2O & heat".to_string()),
            below_text: Some("cat. <Pd>".to_string()),
            color: None,
        });
    }

    s.curved_arrows.push(SceneCurvedArrow::from_chord(
        [0.0, 1.0],
        [1.5, 1.0],
        0.5,
        PushingArrowKind::FullTwoElectron,
    ));
    let mut fh = SceneCurvedArrow::from_chord(
        [2.0, 1.0],
        [3.5, 1.0],
        -0.5,
        PushingArrowKind::FishhookOneElectron,
    );
    fh.fishhook_left = true;
    fh.dashed = true;
    s.curved_arrows.push(fh);

    for (i, bstyle) in [
        BracketStyle::Square,
        BracketStyle::Parenthesis,
        BracketStyle::CurlyBrace,
    ]
    .into_iter()
    .enumerate()
    {
        s.brackets.push(SceneBracket {
            min: [-1.5 + i as f64 * 2.0, -4.5],
            max: [-0.3 + i as f64 * 2.0, -3.5],
            style: bstyle,
            subscript: Some("n".to_string()),
            superscript: Some("+".to_string()),
            color: None,
        });
    }

    for (i, ot) in [
        OrbitalType::S,
        OrbitalType::P,
        OrbitalType::DClover,
        OrbitalType::Dz2,
        OrbitalType::HybridSp3,
    ]
    .into_iter()
    .enumerate()
    {
        s.orbitals.push(SceneOrbital {
            center: [-2.0 + i as f64 * 2.0, 2.5],
            size_mol: 0.7,
            angle_deg: 30.0 * i as f64,
            orbital_type: ot,
            shading: OrbitalShading::DualPhaseColored,
            color: None,
        });
    }

    s.tlc_plates.push(SceneTlcPlate {
        origin: [7.0, -5.0],
        width_mol: 3.0,
        height_mol: 4.0,
        lane_labels: vec!["A".into(), "B".into()],
        baseline_frac: 0.15,
        solvent_front_frac: 0.85,
        show_rf_scale: true,
        spots: vec![
            TlcSpot {
                lane: 0,
                rf: 0.4,
                radius_mol: 0.15,
                tailing: 0.0,
                style: TlcSpotStyle::Solid,
                label: Some("SM".into()),
                color: None,
            },
            TlcSpot {
                lane: 1,
                rf: 0.7,
                radius_mol: 0.15,
                tailing: 0.0,
                style: TlcSpotStyle::UvActive,
                label: Some("P".into()),
                color: None,
            },
        ],
    });

    s.spectra_1d.push(SceneSpectrum1D {
        origin: [0.0, -8.0],
        width_mol: 6.0,
        height_mol: 2.0,
        nucleus: "1H".into(),
        spectrometer_mhz: 400.0,
        ppm_min: 0.0,
        ppm_max: 10.0,
        linewidth_hz: 1.5,
        show_integrals: true,
        show_peak_labels: true,
        title: Some("1H NMR (400 MHz)".into()),
        signals: vec![
            SpectrumSignal1D {
                ppm: 1.25,
                multiplicity: "t".into(),
                couplings_hz: vec![7.0],
                integral: 3.0,
                atom_indices: vec![],
                assignment_label: Some("CH3".into()),
            },
            SpectrumSignal1D {
                ppm: 4.10,
                multiplicity: "q".into(),
                couplings_hz: vec![7.0],
                integral: 2.0,
                atom_indices: vec![],
                assignment_label: Some("CH2".into()),
            },
        ],
        custom_trace: Vec::new(),
    });

    s.texts.push(SceneText {
        pos: [0.0, 4.0],
        text: "A < B & C > D \"ok\" 'yes'".to_string(),
        font_size_pt: Some(11.0),
        bold: true,
        italic: true,
        centered: true,
        color: Some(INK_PALETTE[2].1),
    });

    s
}

#[test]
fn journal_styles_palettes_and_page_setups() {
    assert_eq!(JournalStyle::ALL.len(), 7);
    let mut slugs = HashSet::new();
    for &preset in JournalStyle::ALL {
        assert!(!preset.name().is_empty());
        assert!(slugs.insert(preset.slug()));
        assert_eq!(JournalStyle::from_name(preset.slug()), Some(preset));
        assert_eq!(JournalStyle::from_name(preset.name()), Some(preset));
        let st = preset.to_style();
        assert!(st.bond_length_pt > 0.0);
        assert!(st.line_width_pt > 0.0);
        assert!(st.double_bond_spacing_pt() > 0.0);
        assert!(st.hash_count(st.bond_length_pt) >= 3);
        let scaled = st.with_scale(2.0);
        assert!((scaled.bond_length_pt - 2.0 * st.bond_length_pt).abs() < 1e-9);
    }

    assert_eq!(INK_PALETTE.len(), 9);
    let ink_colors: HashSet<RgbaColor> = INK_PALETTE.iter().map(|(_, c)| *c).collect();
    assert_eq!(ink_colors.len(), 9);
    for (label, _) in &INK_PALETTE {
        assert!(!label.is_empty());
    }

    assert_eq!(HIGHLIGHT_PALETTE.len(), 8);
    let hl_colors: HashSet<RgbaColor> = HIGHLIGHT_PALETTE.iter().map(|(_, c)| *c).collect();
    assert_eq!(hl_colors.len(), 8);
    for (label, _) in &HIGHLIGHT_PALETTE {
        assert!(!label.is_empty());
    }

    assert_eq!(PageSetup::US_LETTER.width_pt, 612.0);
    assert_eq!(PageSetup::US_LETTER.height_pt, 792.0);
    assert_eq!(PageSetup::US_LETTER.margin_pt, 36.0);
    assert_eq!(PageSetup::A4.width_pt, 595.0);
    assert_eq!(PageSetup::A4.height_pt, 842.0);
    assert_eq!(PageSetup::A4.margin_pt, 36.0);
    assert_eq!(PageSetup::SLIDE_16_9.width_pt, 960.0);
    assert_eq!(PageSetup::SLIDE_16_9.height_pt, 540.0);
    assert_eq!(PageSetup::SLIDE_16_9.margin_pt, 36.0);

    assert_eq!(
        RgbaColor::from_hex("#f0a"),
        Some(RgbaColor::rgb(255, 0, 170))
    );
    assert_eq!(
        RgbaColor::from_hex("#1D4ED8"),
        Some(RgbaColor::rgb(29, 78, 216))
    );
    assert_eq!(
        RgbaColor::from_hex("1D4ED880"),
        Some(RgbaColor::rgba(29, 78, 216, 128))
    );
    assert_eq!(RgbaColor::from_hex("xyz"), None);
    assert_eq!(RgbaColor::rgb(16, 32, 255).to_svg_hex(), "#1020FF");
    assert_ne!(element_cpk_color("O"), element_cpk_color("N"));
}

#[test]
fn direction_aware_atom_labels_and_formula_tokens() {
    let style = DocumentStyle::default();
    assert!(is_h_first_element("O"));
    assert!(is_h_first_element("Cl"));
    assert!(!is_h_first_element("C"));

    assert_eq!(implicit_hydrogens("C", 0, 1.0, 0), 3);
    assert_eq!(implicit_hydrogens("O", 0, 1.0, 0), 1);
    assert_eq!(implicit_hydrogens("N", 1, 1.0, 0), 3);
    assert_eq!(implicit_hydrogens("O", -1, 1.0, 0), 0);
    assert_eq!(implicit_hydrogens("B", -1, 4.0, 0), 0);

    // Bond going right -> OH flips to HO (H before O).
    let ho = layout_atom_label(
        "O",
        None,
        0,
        0,
        None,
        None,
        false,
        1.0,
        &[[1.0, 0.0]],
        &style,
    )
    .expect("O label");
    assert_eq!(ho.direction, LabelDirection::RightToLeft);
    assert_eq!(ho.plain, "HO");

    // Bond going left -> OH stays OH.
    let oh = layout_atom_label(
        "O",
        None,
        0,
        0,
        None,
        None,
        false,
        1.0,
        &[[-1.0, 0.0]],
        &style,
    )
    .expect("O label");
    assert_eq!(oh.direction, LabelDirection::LeftToRight);
    assert_eq!(oh.plain, "OH");

    // Bond going right -> NH2 flips to H2N.
    let h2n = layout_atom_label(
        "N",
        None,
        0,
        0,
        None,
        None,
        false,
        1.0,
        &[[1.0, 0.0]],
        &style,
    )
    .expect("N label");
    assert_eq!(h2n.plain, "H2N");

    // Isolated water -> H2O.
    let water = layout_atom_label("O", None, 0, 0, None, None, false, 0.0, &[], &style).unwrap();
    assert_eq!(water.plain, "H2O");

    // Internal neutral carbon -> implicit None.
    assert!(layout_atom_label(
        "C",
        None,
        0,
        0,
        None,
        None,
        false,
        2.0,
        &[[-1.0, 0.0], [1.0, 0.0]],
        &style
    )
    .is_none());

    // Formula tokenizer subscripts and superscripts.
    let toks = tokenize_chemical_formula("CO2H");
    assert_eq!(toks[1].text, "2");
    assert_eq!(toks[1].script, ScriptKind::Subscript);
    let ion = tokenize_chemical_formula("SO4^2-");
    assert!(ion
        .iter()
        .any(|t| t.script == ScriptKind::Subscript && t.text == "4"));
    assert!(ion
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "2-"));
    assert!(text_advance_pt("COOH", 10.0) > 0.0);
}

#[test]
fn svg_export_well_formed_escaped_and_offline() {
    let scene = rich_kitchen_sink_scene();
    let style = JournalStyle::Jacs.to_style();
    let svg = render_scene_svg(&scene, &style);

    assert!(svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(svg.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("version=\"1.1\""));
    assert!(svg.trim_end().ends_with("</svg>"));

    // Zero external URLs / references (only the mandatory SVG XML namespace URI).
    assert!(!svg.contains("href="));
    assert!(!svg.contains("xlink:href"));
    assert!(!svg.contains("@import"));
    assert!(!svg.contains("<image"));
    assert!(!svg.contains("https://"));
    let http_count = svg.matches("http://").count();
    assert_eq!(http_count, 1, "unexpected external http:// URL in SVG");

    // Strict XML escaping of special chars.
    assert!(svg.contains("A &amp; &lt;B&gt; &quot;C&quot; &apos;D&apos;"));
    assert!(svg.contains("H2O &amp; heat"));
    assert!(svg.contains("cat. &lt;Pd&gt;"));
    assert!(!svg.contains("<Pd>"));

    // No banned vendor trademarks.
    let lower = svg.to_ascii_lowercase();
    for banned in ["octet", "samchemman", "sam ellis", "chemdraw"] {
        assert!(!lower.contains(banned), "forbidden token {banned} in SVG");
    }
}

#[test]
fn pdf_export_has_valid_header_xref_and_eof() {
    let scene = rich_kitchen_sink_scene();
    let style = JournalStyle::Acs1996.to_style();
    let pdf = render_scene_pdf(&scene, &style);
    verify_pdf_structure(&pdf);
}

#[test]
fn png_and_ppm_export_integrity() {
    // Raw RGBA PNG round-trip check.
    let rgba: Vec<u8> = (0..(4 * 3))
        .flat_map(|i| [(i * 20) as u8, (255 - i * 15) as u8, 128, 255])
        .collect();
    let raw_png = encode_rgba_png(4, 3, &rgba);
    let (w, h, raw) = verify_png(&raw_png);
    assert_eq!((w, h), (4, 3));
    assert_eq!(raw[0], 0);
    assert_eq!(&raw[1..5], &rgba[0..4]);

    let scene = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    let style = JournalStyle::Presentation.to_style();
    let png = render_scene_png(&scene, &style, 144.0);
    let (pw, ph, _) = verify_png(&png);
    assert!(pw >= 16 && ph >= 16);

    let png_default = render_scene_png_default(&scene, &style);
    let (dw, dh, _) = verify_png(&png_default);
    assert!(dw > pw && dh > ph);

    let ppm = render_scene_ppm(&scene, &style, 72.0);
    assert!(ppm.starts_with(b"P6\n"));
}

#[test]
fn multiplet_binomial_expansion_exact() {
    let s = expand_multiplet_lines_hz("s", &[]);
    assert_eq!(s.len(), 1);
    assert!((s[0].0).abs() < 1e-12 && (s[0].1 - 1.0).abs() < 1e-12);

    let d = expand_multiplet_lines_hz("d", &[7.2]);
    assert_eq!(d.len(), 2);
    assert!((d[0].0 + 3.6).abs() < 1e-9 && (d[0].1 - 0.5).abs() < 1e-9);
    assert!((d[1].0 - 3.6).abs() < 1e-9 && (d[1].1 - 0.5).abs() < 1e-9);

    let t = expand_multiplet_lines_hz("t", &[7.0]);
    assert_eq!(t.len(), 3);
    assert!((t[0].1 - 0.25).abs() < 1e-9);
    assert!((t[1].1 - 0.50).abs() < 1e-9);
    assert!((t[2].1 - 0.25).abs() < 1e-9);

    let q = expand_multiplet_lines_hz("q", &[7.0]);
    assert_eq!(q.len(), 4);
    for (i, expected_w) in [0.125, 0.375, 0.375, 0.125].into_iter().enumerate() {
        assert!((q[i].1 - expected_w).abs() < 1e-9);
    }

    // dd with distinct couplings -> 4 equal lines.
    let dd = expand_multiplet_lines_hz("dd", &[12.0, 4.0]);
    assert_eq!(dd.len(), 4);
    assert!((dd.iter().map(|l| l.1).sum::<f64>() - 1.0).abs() < 1e-12);

    // dt with equal J collapses exactly into a quartet (1:3:3:1).
    let dt_eq = expand_multiplet_lines_hz("dt", &[6.0, 6.0]);
    assert_eq!(dt_eq.len(), 4);
    for (i, expected_w) in [0.125, 0.375, 0.375, 0.125].into_iter().enumerate() {
        assert!((dt_eq[i].1 - expected_w).abs() < 1e-9);
    }

    // septet -> 7 Pascal lines summing to 1.
    let sept = expand_multiplet_lines_hz("sept", &[6.8]);
    assert_eq!(sept.len(), 7);
    assert!((sept.iter().map(|l| l.1).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((sept[3].1 - 20.0 / 64.0).abs() < 1e-12);
}

#[test]
fn ring_perception_path_flatten_and_templates() {
    let mut naph = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    fuse_polygon_on_bond(&mut naph, 0, 6, false);
    let rings = perceive_small_rings(naph.atoms.len(), &naph.bonds);
    assert_eq!(rings.iter().filter(|r| r.len() == 6).count(), 2);

    let flat = flatten_path_commands(
        &[
            PathCmd::MoveTo(0.0, 0.0),
            PathCmd::CubicTo(0.0, 10.0, 10.0, 10.0, 10.0, 0.0),
            PathCmd::Close,
        ],
        8,
    );
    assert_eq!(flat.len(), 1);
    assert!(flat[0].1);
    assert_eq!(flat[0].0.len(), 9);

    assert_eq!(TemplateCategory::ALL.len(), 5);
    let lib = TemplateLibrary::builtin();
    for &cat in TemplateCategory::ALL {
        assert!(!cat.name().is_empty());
        assert!(!lib.by_category(cat).is_empty(), "empty category {cat:?}");
    }
    assert!(lib.get("benzene").is_some());
    assert!(lib.get("Pyridine").is_some());
    assert!(!lib.search("chair").is_empty());
    assert!(!lib.search("ferrocene").is_empty());

    // Every template compiles cleanly to SVG and PDF.
    let style = DocumentStyle::default();
    for tpl in &lib.templates {
        assert!(!tpl.scene.is_empty(), "empty template {}", tpl.id);
        let compiled = compile_scene_primitives(&tpl.scene, &style);
        assert!(compiled.width_pt > 0.0 && compiled.height_pt > 0.0);
        assert!(
            !compiled.primitives.is_empty(),
            "no primitives for {}",
            tpl.id
        );
        let svg = render_scene_svg(&tpl.scene, &style);
        assert!(svg.trim_end().ends_with("</svg>"));
    }

    let chair = make_chair_cyclohexane_scene(false);
    let chair_flip = make_chair_cyclohexane_scene(true);
    assert_eq!(chair.atoms.len(), 6);
    assert_ne!(chair.atoms[0].y, chair_flip.atoms[0].y);
    for i in 0..6 {
        let sv = chair_sprout_vectors(&chair, i).expect("chair sprout");
        assert!((sv.axial[0].hypot(sv.axial[1]) - 1.0).abs() < 1e-9);
        assert!((sv.equatorial[0].hypot(sv.equatorial[1]) - 1.0).abs() < 1e-9);
    }

    assert_eq!(normalize_amino_acid_code("a"), Some("Ala"));
    assert_eq!(normalize_amino_acid_code("GLY"), Some("Gly"));
    assert_eq!(normalize_amino_acid_code("trp"), Some("Trp"));
    assert_eq!(normalize_amino_acid_code("???"), None);
    assert_eq!(parse_peptide_sequence("GAV"), vec!["Gly", "Ala", "Val"]);
    assert_eq!(
        parse_peptide_sequence("Gly-Ala-Ser"),
        vec!["Gly", "Ala", "Ser"]
    );
    let pep = build_peptide_scene(&["Gly", "Ala", "Val"]);
    assert!(pep.atoms.len() > 10 && pep.bonds.len() > 9);
    assert!(compile_scene_primitives(&pep, &style)
        .primitives
        .iter()
        .any(|p| matches!(p, VectorPrimitive::Text { .. })));
}
