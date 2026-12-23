//! Clean-room verification tests for `nmr_core::chem_render` (Spec 26 §3.1 & §3.3, T32.2 R2).

use flate2::read::ZlibDecoder;
use nmr_core::chem_render::{
    build_peptide_scene, chair_sprout_vectors, compile_scene_primitives, element_cpk_color,
    encode_rgba_png, expand_multiplet_lines_hz, flatten_path_commands, fuse_polygon_on_bond,
    implicit_hydrogens, is_h_first_element, layout_atom_label, make_chair_cyclohexane_scene,
    normalize_amino_acid_code, parse_peptide_sequence, perceive_small_rings, regular_polygon_scene,
    render_scene_pdf, render_scene_png, render_scene_png_default, render_scene_ppm,
    render_scene_svg, text_advance_pt, tokenize_chemical_formula, ArrowKind, BondOrder, BondStereo,
    BracketStyle, DocumentStyle, DoubleBondSide, JournalStyle, LabelDirection, OrbitalShading,
    OrbitalType, PageSetup, PushingArrowKind, RenderScene, RgbaColor, SceneAtom, SceneBond,
    SceneBracket, SceneCurvedArrow, SceneOrbital, SceneReactionArrow, SceneRingFill,
    SceneSpectrum1D, SceneText, SceneTlcPlate, ScriptKind, SpectrumSignal1D, TemplateLibrary,
    TlcSpot, TlcSpotStyle, VectorPrimitive, HIGHLIGHT_PALETTE, INK_PALETTE,
};
use std::collections::{BTreeMap, HashSet};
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
            "object {obj_num} offset mismatch"
        );
    }
}

fn scene_formula(scene: &RenderScene) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut bo_sum = vec![0.0f64; scene.atoms.len()];
    for b in &scene.bonds {
        if b.order == BondOrder::HydrogenBond {
            continue;
        }
        let vo = b.order.valence_order();
        bo_sum[b.a] += vo;
        bo_sum[b.b] += vo;
    }
    for (i, a) in scene.atoms.iter().enumerate() {
        if a.is_multi_center() {
            continue;
        }
        *counts.entry(a.label.clone()).or_insert(0) += 1;
        let h = a
            .explicit_h
            .unwrap_or_else(|| implicit_hydrogens(&a.label, a.charge, bo_sum[i], a.radical));
        if h > 0 {
            *counts.entry("H".to_string()).or_insert(0) += h as usize;
        }
    }
    let mut out = String::new();
    for el in ["C", "H"] {
        if let Some(c) = counts.remove(el) {
            out.push_str(el);
            if c > 1 {
                out.push_str(&c.to_string());
            }
        }
    }
    for (el, c) in counts {
        out.push_str(&el);
        if c > 1 {
            out.push_str(&c.to_string());
        }
    }
    out
}

fn min_atom_distance(scene: &RenderScene) -> f64 {
    let mut min_d = f64::INFINITY;
    for i in 0..scene.atoms.len() {
        if scene.atoms[i].is_multi_center() {
            continue;
        }
        for j in (i + 1)..scene.atoms.len() {
            if scene.atoms[j].is_multi_center() {
                continue;
            }
            let d =
                (scene.atoms[i].x - scene.atoms[j].x).hypot(scene.atoms[i].y - scene.atoms[j].y);
            min_d = min_d.min(d);
        }
    }
    min_d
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
        text: "δ 7.26, 25 °C, 1.54 Å, α, café & <tag>".to_string(),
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
        assert!(
            st.label_clearance_pt() > st.margin_width_pt,
            "clearance must exceed margin for {preset:?}"
        );
        assert!(st.double_bond_spacing_pt() > 0.0);
        assert!(st.hash_count(st.bond_length_pt) >= 3);
    }

    // Spec 26 §3.1 exact preset contract values.
    let wiley = JournalStyle::Wiley.to_style();
    assert_eq!(wiley.bond_length_pt, 17.0);
    assert_eq!(wiley.atom_label_size_pt, 12.0);
    assert_eq!(wiley.bold_width_pt, 2.6);
    assert_eq!(wiley.margin_width_pt, 2.0);
    assert_eq!(wiley.hash_spacing_pt, 2.6);
    assert_eq!(wiley.line_width_pt, 0.75);

    let angew = JournalStyle::Angewandte.to_style();
    assert_eq!(angew.bond_length_pt, 17.0);
    assert_eq!(angew.atom_label_size_pt, 12.0);
    assert_eq!(angew.line_width_pt, 0.8);

    let rsc = JournalStyle::Rsc.to_style();
    assert_eq!(rsc.bond_length_pt, 12.2);
    assert_eq!(rsc.atom_label_size_pt, 7.0);
    assert_eq!(rsc.bold_width_pt, 1.6);

    let nature = JournalStyle::Nature.to_style();
    assert_eq!(nature.bond_length_pt, 10.8);
    assert_eq!(nature.atom_label_size_pt, 6.0);
    assert!(!nature.color_by_element);
    assert!(!JournalStyle::Jacs.to_style().color_by_element);

    assert_eq!(INK_PALETTE.len(), 9);
    assert_eq!(HIGHLIGHT_PALETTE.len(), 8);
    assert_eq!(PageSetup::US_LETTER.width_pt, 612.0);
    assert_eq!(PageSetup::A4.width_pt, 595.0);
    assert_eq!(PageSetup::SLIDE_16_9.width_pt, 960.0);
    assert_ne!(element_cpk_color("O"), element_cpk_color("N"));
}

#[test]
fn direction_aware_labels_charges_and_stacked_above() {
    let style = DocumentStyle::default();
    assert!(is_h_first_element("O"));
    assert!(!is_h_first_element("C"));

    // A8: charge vs subscript rules.
    let nh4 = tokenize_chemical_formula("NH4+");
    assert!(nh4
        .iter()
        .any(|t| t.script == ScriptKind::Subscript && t.text == "4"));
    assert!(nh4
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "+"));

    let nh3 = tokenize_chemical_formula("NH3+");
    assert!(nh3
        .iter()
        .any(|t| t.script == ScriptKind::Subscript && t.text == "3"));
    assert!(nh3
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "+"));

    let aco = tokenize_chemical_formula("CH3CO2-");
    assert!(aco
        .iter()
        .any(|t| t.script == ScriptKind::Subscript && t.text == "2"));
    assert!(aco
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "-"));

    let fe3 = tokenize_chemical_formula("Fe3+");
    assert!(fe3
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "3+"));

    let ca2 = tokenize_chemical_formula("Ca2+");
    assert!(ca2
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "2+"));

    let so4_sp = tokenize_chemical_formula("SO4 2-");
    assert!(so4_sp
        .iter()
        .any(|t| t.script == ScriptKind::Subscript && t.text == "4"));
    assert!(so4_sp
        .iter()
        .any(|t| t.script == ScriptKind::Superscript && t.text == "2-"));

    // A9: direction-aware condensed labels when bond is on the right.
    for (input, expected) in [
        ("CO2H", "HO2C"),
        ("OMe", "MeO"),
        ("NO2", "O2N"),
        ("COOH", "HOOC"),
    ] {
        let lbl = layout_atom_label(
            "C",
            Some(input),
            0,
            0,
            None,
            None,
            false,
            1.0,
            &[[1.0, 0.0]],
            &style,
        )
        .unwrap();
        assert_eq!(lbl.direction, LabelDirection::RightToLeft);
        assert_eq!(lbl.plain, expected, "wrong RTL flip for {input}");
        assert_eq!(lbl.anchor_token_index, lbl.tokens.len() - 1);
    }

    // Spec 26 §3.1: StackedAbove (2+ neighbors spanning left/right) places H token first, then element.
    let stacked = layout_atom_label(
        "N",
        None,
        0,
        0,
        None,
        None,
        false,
        2.0,
        &[[-0.866, -0.5], [0.866, -0.5]],
        &style,
    )
    .unwrap();
    assert_eq!(stacked.direction, LabelDirection::StackedAbove);
    assert_eq!(stacked.tokens[0].text, "H");
    assert_eq!(stacked.tokens[1].text, "N");
    assert!(text_advance_pt("COOH", 10.0) > 0.0);
}

#[test]
fn svg_pdf_png_and_ppm_quality_and_encodings() {
    let scene = rich_kitchen_sink_scene();
    let style = JournalStyle::Acs1996.to_style();

    // SVG well-formed, starts directly with <svg xmlns=..., escaped, zero external URLs.
    let svg = render_scene_svg(&scene, &style);
    assert!(
        svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""),
        "SVG must start directly with <svg xmlns=...> (no <?xml?> prolog)"
    );
    assert_eq!(svg.matches("http://").count(), 1);
    assert!(!svg.contains("https://"));
    assert!(svg.contains("A &amp; &lt;B&gt; &quot;C&quot; &apos;D&apos;"));
    assert!(svg.contains("δ 7.26"));

    // PDF structure + WinAnsi/Symbol encoding + ExtGState alpha (A12).
    let pdf = render_scene_pdf(&scene, &style);
    verify_pdf_structure(&pdf);
    let pdf_str = String::from_utf8_lossy(&pdf);
    assert!(pdf_str.contains("/Encoding /WinAnsiEncoding"));
    assert!(pdf_str.contains("/BaseFont /Symbol"));
    assert!(pdf_str.contains("/ExtGState"));
    assert!(pdf_str.contains(" gs"));
    // Greek δ rendered via Symbol font /F5 (d), NOT '?'!
    assert!(pdf_str.contains("/F5"));
    assert!(pdf_str.contains("\\260C")); // WinAnsi degree sign 0xB0 = \260
    assert!(pdf_str.contains("\\305")); // WinAnsi Angstrom 0xC5 = \305
    assert!(pdf_str.contains("\\351")); // WinAnsi é 0xE9 = \351

    // Raw PNG round-trip.
    let rgba: Vec<u8> = (0..(4 * 3))
        .flat_map(|i| [(i * 20) as u8, (255 - i * 15) as u8, 128, 255])
        .collect();
    let (w, h, raw) = verify_png(&encode_rgba_png(4, 3, &rgba));
    assert_eq!((w, h), (4, 3));
    assert_eq!(&raw[1..5], &rgba[0..4]);

    let hex = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    let png = render_scene_png(&hex, &JournalStyle::Presentation.to_style(), 144.0);
    let png_def = render_scene_png_default(&hex, &JournalStyle::Presentation.to_style());
    let (pw, _, _) = verify_png(&png);
    let (dw, _, _) = verify_png(&png_def);
    assert!(dw > pw);
    assert!(render_scene_ppm(&hex, &style, 72.0).starts_with(b"P6\n"));
}

#[test]
fn raster_case_sensitive_text_and_dashed_lines() {
    let style = JournalStyle::Presentation.to_style();

    // A10: `Co` MUST render different pixels from `CO`.
    let make_text_scene = |s: &str| {
        let mut sc = RenderScene::new();
        sc.texts.push(SceneText {
            pos: [0.0, 0.0],
            text: s.to_string(),
            font_size_pt: Some(24.0),
            bold: false,
            italic: false,
            centered: false,
            color: Some(RgbaColor::BLACK),
        });
        sc
    };
    let (_, _, raw_co_lower) = verify_png(&render_scene_png(&make_text_scene("Co"), &style, 144.0));
    let (_, _, raw_co_upper) = verify_png(&render_scene_png(&make_text_scene("CO"), &style, 144.0));
    assert_ne!(
        raw_co_lower, raw_co_upper,
        "raster must distinguish `Co` from `CO`"
    );

    // A11: dashed bond MUST have visible white gaps between dark dashes.
    let mut dash_scene = RenderScene::new();
    dash_scene.add_atom(SceneAtom::carbon(0.0, 0.0));
    dash_scene.add_atom(SceneAtom::carbon(4.0, 0.0));
    let mut db = SceneBond::single(0, 1);
    db.stereo = BondStereo::Dashed;
    dash_scene.add_bond(db);
    let (dw, dh, raw) = verify_png(&render_scene_png(&dash_scene, &style, 144.0));
    let mid_y = (dh / 2) as usize;
    let row_stride = dw as usize * 4 + 1;
    let mut transitions = 0usize;
    let mut prev_dark = false;
    for x in 0..dw as usize {
        let r = raw[mid_y * row_stride + 1 + x * 4];
        let dark = r < 200;
        if x > 0 && dark != prev_dark {
            transitions += 1;
        }
        prev_dark = dark;
    }
    assert!(
        transitions >= 6,
        "dashed line must have visible gaps (transitions={transitions})"
    );
}

#[test]
fn spectrum_adaptive_sampling_labels_and_ab_quartet() {
    // A13: AB q with 12 Hz coupling emits the two split lines at ±6 Hz (NOT 1:3:3:1 quartet).
    let abq = expand_multiplet_lines_hz("AB q", &[12.0]);
    assert_eq!(abq.len(), 2, "AB q with J=12 should emit 2 lines at ±J/2");
    assert!((abq[0].0 + 6.0).abs() < 1e-9 && (abq[1].0 - 6.0).abs() < 1e-9);

    // Exact binomial checks still hold.
    let dt_eq = expand_multiplet_lines_hz("dt", &[6.0, 6.0]);
    assert_eq!(dt_eq.len(), 4);
    assert!((dt_eq[1].1 - 0.375).abs() < 1e-9);

    // A6: equal-integral singlets at arbitrary ppm (8.00 and 6.03) within 5% height.
    let style = DocumentStyle::default();
    let mut sc = RenderScene::new();
    sc.spectra_1d.push(SceneSpectrum1D {
        origin: [0.0, 0.0],
        width_mol: 10.0,
        height_mol: 3.0,
        nucleus: "1H".into(),
        spectrometer_mhz: 400.0,
        ppm_min: 0.0,
        ppm_max: 10.0,
        linewidth_hz: 1.5,
        show_integrals: true,
        show_peak_labels: true,
        title: None,
        signals: vec![
            SpectrumSignal1D {
                ppm: 8.00,
                multiplicity: "s".into(),
                couplings_hz: vec![],
                integral: 1.0,
                atom_indices: vec![],
                assignment_label: Some("Ha".into()),
            },
            SpectrumSignal1D {
                ppm: 6.03,
                multiplicity: "s".into(),
                couplings_hz: vec![],
                integral: 1.0,
                atom_indices: vec![],
                assignment_label: Some("Hb".into()),
            },
        ],
        custom_trace: Vec::new(),
    });
    let compiled = compile_scene_primitives(&sc, &style);
    // Find spectrum trace (first Path primitive).
    let trace_pts = compiled
        .primitives
        .iter()
        .find_map(|p| match p {
            VectorPrimitive::Path { cmds, .. } => Some(flatten_path_commands(cmds, 1)[0].0.clone()),
            _ => None,
        })
        .expect("spectrum trace path");
    let baseline_y = trace_pts
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let min_x = trace_pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let max_x = trace_pts
        .iter()
        .map(|p| p[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let ppm_to_x = |ppm: f64| min_x + (max_x - min_x) * (10.0 - ppm) / 10.0;
    let peak_height = |ppm: f64| -> f64 {
        let tx = ppm_to_x(ppm);
        trace_pts
            .iter()
            .filter(|p| (p[0] - tx).abs() < 1.0)
            .map(|p| baseline_y - p[1])
            .fold(0.0f64, f64::max)
    };
    let h1 = peak_height(8.00);
    let h2 = peak_height(6.03);
    assert!(
        h1 > 20.0 && h2 > 20.0,
        "peaks disappeared: h1={h1}, h2={h2}"
    );
    assert!(
        ((h1 - h2).abs() / h1.max(h2)) < 0.05,
        "equal singlets differ by >5%: h1={h1}, h2={h2}"
    );

    // A7: integrals, assignment labels, and nucleus rendered.
    let texts: Vec<&str> = compiled
        .primitives
        .iter()
        .filter_map(|p| match p {
            VectorPrimitive::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(texts.iter().any(|t| t.contains("1H")));
    assert!(texts.contains(&"Ha") && texts.contains(&"Hb"));
    assert!(texts.contains(&"1.0"));
}

#[test]
fn polygon_winding_fusion_chair_and_template_formulas() {
    // Clockwise regular polygon (y up) + B20 odd-n no double-bond collision.
    let hex = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    let a0 = (hex.atoms[0].y).atan2(hex.atoms[0].x);
    let a1 = (hex.atoms[1].y).atan2(hex.atoms[1].x);
    assert!(a1 < a0, "polygon vertices must run clockwise in y-up");

    let cp = regular_polygon_scene(5, 0.0, 0.0, PI * 0.5, true);
    for i in 0..5 {
        let dbl_deg = cp
            .bonds
            .iter()
            .filter(|b| b.order == BondOrder::Double && (b.a == i || b.b == i))
            .count();
        assert!(dbl_deg <= 1, "odd ring atom {i} has {dbl_deg} double bonds");
    }

    // A1 + A2 + C: fuse_polygon_on_bond returns all m atoms, no overlap, Kekule orders.
    let mut naph = regular_polygon_scene(6, 0.0, 0.0, PI * 0.5, true);
    let ring = fuse_polygon_on_bond(&mut naph, 0, 6, true);
    assert_eq!(ring.len(), 6);
    assert_eq!(scene_formula(&naph), "C10H8");
    assert!(naph.bonds.iter().all(|b| b.order != BondOrder::Aromatic));
    assert!(min_atom_distance(&naph) >= 0.90);

    // A5 + C: Chair has uniform bond length 1.0, alternating axial, proper next_recommended.
    let mut chair = make_chair_cyclohexane_scene(false);
    for b in &chair.bonds {
        let bl = (chair.atoms[b.a].x - chair.atoms[b.b].x)
            .hypot(chair.atoms[b.a].y - chair.atoms[b.b].y);
        assert!((bl - 1.0).abs() < 0.01, "non-uniform chair bond {bl}");
    }
    let ax_signs: Vec<f64> = (0..6)
        .map(|i| chair_sprout_vectors(&chair, i).unwrap().axial[1])
        .collect();
    assert_eq!(ax_signs, vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    let sv_unsub = chair_sprout_vectors(&chair, 0).unwrap();
    assert_eq!(sv_unsub.next_recommended, sv_unsub.axial);
    let sub = chair.add_atom(SceneAtom::carbon(chair.atoms[0].x, chair.atoms[0].y - 1.0));
    chair.add_bond(SceneBond::single(0, sub));
    let sv_sub = chair_sprout_vectors(&chair, 0).unwrap();
    assert_eq!(sv_sub.next_recommended, sv_sub.equatorial);

    // C: >= 50 underscore templates including all Spec 26 §3.1 required IDs.
    let lib = TemplateLibrary::builtin();
    assert!(lib.templates.len() >= 50);
    for required in [
        "cyclopentadiene",
        "purine",
        "chair_cyclohexane_1",
        "chair_cyclohexane_2",
        "boat_cyclohexane",
        "norbornane",
        "adamantane",
        "trans_decalin",
        "cis_decalin",
        "steroid_core",
        "alpha_d_glucopyranose_haworth",
        "beta_d_glucopyranose_haworth",
        "beta_d_glucopyranose_chair",
        "beta_d_ribofuranose",
        "adenosine",
        "atp",
        "peptide_beta_turn",
        "ferrocene",
        "square_planar_complex",
        "octahedral_complex",
        "tlc_plate",
        "orbital_s",
        "orbital_p",
        "orbital_d",
        "orbital_dz2",
        "orbital_sp3",
        "l_aspartate",
        "l_glutamate",
        "l_glycine",
        "l_threonine",
        "l_isoleucine",
        "l_proline",
        "l_tryptophan",
        "l_histidine",
    ] {
        assert!(lib.get(required).is_some(), "missing template {required}");
    }

    // Exact formulas and minimum atom distances >= 0.5 for every molecular template.
    let expected_formulas = [
        ("benzene", "C6H6"),
        ("naphthalene", "C10H8"),
        ("anthracene", "C14H10"),
        ("phenanthrene", "C14H10"),
        ("pyridine", "C5H5N"),
        ("indole", "C8H7N"),
        ("purine", "C5H4N4"),
        ("adamantane", "C10H16"),
        ("steroid_core", "C17H28"),
        ("alpha_d_glucopyranose_haworth", "C6H12O6"),
        ("beta_d_glucopyranose_haworth", "C6H12O6"),
        ("beta_d_glucopyranose_chair", "C6H12O6"),
        ("beta_d_ribofuranose", "C5H10O5"),
        ("adenosine", "C10H13N5O4"),
        ("atp", "C10H16N5O13P3"),
        ("l_glycine", "C2H5NO2"),
        ("l_alanine", "C3H7NO2"),
        ("l_valine", "C5H11NO2"),
        ("l_leucine", "C6H13NO2"),
        ("l_isoleucine", "C6H13NO2"),
        ("l_proline", "C5H9NO2"),
        ("l_phenylalanine", "C9H11NO2"),
        ("l_tryptophan", "C11H12N2O2"),
        ("l_methionine", "C5H11NO2S"),
        ("l_serine", "C3H7NO3"),
        ("l_threonine", "C4H9NO3"),
        ("l_cysteine", "C3H7NO2S"),
        ("l_tyrosine", "C9H11NO3"),
        ("l_asparagine", "C4H8N2O3"),
        ("l_glutamine", "C5H10N2O3"),
        ("l_aspartate", "C4H7NO4"),
        ("l_glutamate", "C5H9NO4"),
        ("l_lysine", "C6H14N2O2"),
        ("l_arginine", "C6H14N4O2"),
        ("l_histidine", "C6H9N3O2"),
    ];
    for (id, want) in expected_formulas {
        let tpl = lib.get(id).unwrap();
        assert_eq!(scene_formula(&tpl.scene), want, "wrong formula for {id}");
        assert!(
            tpl.scene.atoms.iter().all(|a| a.text.is_none()),
            "template {id} must use real atoms, not condensed text"
        );
    }

    let mut bad_clashes = Vec::new();
    for tpl in &lib.templates {
        assert!(
            !tpl.id.contains('-'),
            "template ID must use underscores: {}",
            tpl.id
        );
        let d = min_atom_distance(&tpl.scene);
        if d < 0.50 {
            bad_clashes.push(format!("{}: {d:.3}", tpl.id));
        }
    }
    assert!(
        bad_clashes.is_empty(),
        "overlapping templates: {}",
        bad_clashes.join(", ")
    );

    // Ring perception sanity.
    assert_eq!(perceive_small_rings(naph.atoms.len(), &naph.bonds).len(), 2);
}

#[test]
fn peptide_backbone_uniform_and_all_residues_l_stereo() {
    let all_20 = [
        "Gly", "Ala", "Val", "Leu", "Ile", "Pro", "Phe", "Trp", "Met", "Ser", "Thr", "Cys", "Tyr",
        "Asn", "Gln", "Asp", "Glu", "Lys", "Arg", "His",
    ];
    // Test every residue at both even (index 0) and odd (index 1) positions.
    for &res in &all_20 {
        let pep = build_peptide_scene(&[res, res]);
        assert!(
            pep.atoms.iter().all(|a| a.text.is_none()),
            "{res} must use real atoms, not condensed text"
        );
        // Verify backbone C-N, N-CA, CA-C bond lengths are all 1.0.
        let n0 = 0;
        let ca0 = 1;
        let c0 = pep
            .bonds
            .iter()
            .find(|b| {
                b.a == ca0
                    && pep.atoms[b.b].label == "C"
                    && pep
                        .bonds
                        .iter()
                        .any(|b2| (b2.a == b.b || b2.b == b.b) && b2.order == BondOrder::Double)
            })
            .unwrap()
            .b;
        let n1 = pep
            .bonds
            .iter()
            .find(|b| {
                (b.a == c0 && pep.atoms[b.b].label == "N")
                    || (b.b == c0 && pep.atoms[b.a].label == "N")
            })
            .map(|b| if b.a == c0 { b.b } else { b.a })
            .unwrap();
        let cn_len = (pep.atoms[n1].x - pep.atoms[c0].x).hypot(pep.atoms[n1].y - pep.atoms[c0].y);
        assert!(
            (cn_len - 1.0).abs() < 1e-6,
            "C-N bond len {cn_len} != 1.0 for {res}"
        );

        // Verify signed cross product + wedge/hash = L-stereochemistry for both positions.
        if res != "Gly" {
            let ca_indices = [
                ca0,
                pep.bonds
                    .iter()
                    .find(|b| b.a == n1 && b.b != c0 && pep.atoms[b.b].label == "C")
                    .unwrap()
                    .b,
            ];
            for (pos_idx, &ca_idx) in ca_indices.iter().enumerate() {
                let n_idx = if pos_idx == 0 { n0 } else { n1 };
                let c_idx = pep
                    .bonds
                    .iter()
                    .find(|b| b.a == ca_idx && b.b != n_idx && b.stereo == BondStereo::None)
                    .unwrap()
                    .b;
                let r_bond = pep
                    .bonds
                    .iter()
                    .find(|b| b.a == ca_idx && b.stereo != BondStereo::None)
                    .unwrap();
                let v1 = [
                    pep.atoms[n_idx].x - pep.atoms[ca_idx].x,
                    pep.atoms[n_idx].y - pep.atoms[ca_idx].y,
                ];
                let v2 = [
                    pep.atoms[c_idx].x - pep.atoms[ca_idx].x,
                    pep.atoms[c_idx].y - pep.atoms[ca_idx].y,
                ];
                let cross = v1[0] * v2[1] - v1[1] * v2[0];
                // cross > 0 means N->C->R is CCW => R must be UpWedge (H back) for L!
                // cross < 0 means N->C->R is CW  => R must be DownHash (H front) for L!
                let expected = if cross > 0.0 {
                    BondStereo::UpWedge
                } else {
                    BondStereo::DownHash
                };
                assert_eq!(
                    r_bond.stereo, expected,
                    "wrong L-stereo for {res} at pos {pos_idx}"
                );
            }
        }
    }
    assert_eq!(normalize_amino_acid_code("a"), Some("Ala"));
    assert_eq!(parse_peptide_sequence("GAV"), vec!["Gly", "Ala", "Val"]);
}

#[test]
fn regression_b14_from_hex_multibyte_utf8() {
    assert_eq!(RgbaColor::from_hex("€€"), None);
    assert_eq!(RgbaColor::from_hex("#ééé"), None);
    assert_eq!(
        RgbaColor::from_hex("#f0a"),
        Some(RgbaColor::rgb(255, 0, 170))
    );
}

#[test]
fn regression_b15_spectrum_extreme_and_inverted_ranges() {
    let style = DocumentStyle::default();
    for (pmin, pmax) in [(0.0, 1e18), (0.0, f64::INFINITY), (12.0, 2.0)] {
        let mut sc = RenderScene::new();
        sc.spectra_1d.push(SceneSpectrum1D {
            origin: [0.0, 0.0],
            width_mol: 6.0,
            height_mol: 2.0,
            nucleus: "1H".into(),
            spectrometer_mhz: 400.0,
            ppm_min: pmin,
            ppm_max: pmax,
            linewidth_hz: 1.5,
            show_integrals: true,
            show_peak_labels: true,
            title: None,
            signals: vec![],
            custom_trace: vec![],
        });
        let compiled = compile_scene_primitives(&sc, &style);
        assert!(compiled.width_pt.is_finite() && compiled.height_pt.is_finite());
        assert!(compiled.primitives.len() < 200);
    }
}

#[test]
fn regression_b16_extreme_coord_1e300_no_overflow() {
    let mut sc = RenderScene::new();
    sc.add_atom(SceneAtom::carbon(0.0, 0.0));
    sc.add_atom(SceneAtom::carbon(1e300, 0.0));
    sc.add_bond(SceneBond::single(0, 1));
    let png = render_scene_png(&sc, &DocumentStyle::default(), 72.0);
    verify_png(&png);
}

#[test]
fn regression_b17_non_finite_coords_and_j_skipped() {
    let mut sc = RenderScene::new();
    sc.add_atom(SceneAtom::carbon(0.0, 0.0));
    sc.add_atom(SceneAtom::carbon(f64::NAN, f64::INFINITY));
    sc.add_bond(SceneBond::single(0, 1));
    let style = DocumentStyle::default();
    let svg = render_scene_svg(&sc, &style);
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    let pdf = String::from_utf8_lossy(&render_scene_pdf(&sc, &style)).into_owned();
    assert!(!pdf.contains("NaN") && !pdf.contains("inf"));
    let lines = expand_multiplet_lines_hz("dd", &[f64::NAN, 7.0]);
    assert!(lines.iter().all(|(o, a)| o.is_finite() && a.is_finite()));
}

#[test]
fn regression_b18_xml_control_chars_stripped() {
    let mut sc = RenderScene::new();
    sc.texts.push(SceneText {
        pos: [0.0, 0.0],
        text: "ok\u{0000}\u{0001}\u{000B}\u{FFFE}!".to_string(),
        font_size_pt: Some(10.0),
        bold: false,
        italic: false,
        centered: false,
        color: None,
    });
    let svg = render_scene_svg(&sc, &DocumentStyle::default());
    assert!(svg.contains("ok!"));
    assert!(!svg.contains('\u{0000}'));
    assert!(!svg.contains('\u{0001}'));
    assert!(!svg.contains('\u{000B}'));
    assert!(!svg.contains('\u{FFFE}'));
}

#[test]
fn regression_b19_oversized_raster_downscales_instead_of_cropping() {
    let mut sc = RenderScene::new();
    sc.add_atom(SceneAtom::carbon(0.0, 0.0));
    sc.add_atom(SceneAtom::carbon(100.0, 0.0));
    sc.add_bond(SceneBond::single(0, 1));
    let style = JournalStyle::Presentation.to_style(); // ~2800 pt wide => >11,000 px at 300 dpi
    let png = render_scene_png(&sc, &style, 300.0);
    let (w, h, raw) = verify_png(&png);
    assert!(w <= 4096 && h <= 4096);
    // Rightmost end of the bond must still be present near right edge (not cropped).
    let row_stride = w as usize * 4 + 1;
    let mid_y = (h / 2) as usize;
    let dark_right =
        ((w as usize * 9) / 10..w as usize).any(|x| raw[mid_y * row_stride + 1 + x * 4] < 200);
    assert!(dark_right, "oversized scene appears cropped on right edge");
}

fn seg_properly_crosses(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]) -> bool {
    let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let d1 = cross(p1, p2, p3);
    let d2 = cross(p1, p2, p4);
    let d3 = cross(p3, p4, p1);
    let d4 = cross(p3, p4, p2);
    let eps = 1e-6;
    ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps))
        && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))
}

#[test]
fn r3_group_label_anchoring_and_4dir_clipping() {
    let style = JournalStyle::Acs1996.to_style();
    let groups = [
        ("O", "OMe"),
        ("O", "OH"),
        ("N", "NO2"),
        ("C", "CO2H"),
        ("N", "NH3+"),
        ("C", "CN"),
        ("S", "SO3H"),
        ("N", "NHBoc"),
        ("C", "CF3"),
        ("C", "tBu"),
    ];
    let dirs = [
        ([1.0, 0.0], "right"),
        ([-1.0, 0.0], "left"),
        ([0.0, 1.0], "up"),
        ([0.0, -1.0], "down"),
    ];
    for &(el, grp) in &groups {
        for &(dir, dname) in &dirs {
            let mut sc = RenderScene::new();
            let c0 = sc.add_atom(SceneAtom::carbon(0.0, 0.0));
            let g1 = sc.add_atom(SceneAtom::with_group(el, grp, dir[0], dir[1]));
            sc.add_bond(SceneBond::single(c0, g1));
            let compiled = compile_scene_primitives(&sc, &style);
            let line = compiled
                .primitives
                .iter()
                .find_map(|p| match p {
                    VectorPrimitive::Line { p1, p2, .. } => Some((*p1, *p2)),
                    _ => None,
                })
                .expect("clipped bond line");
            // Bond end must stop short of the full atom position (clearance > margin_width_pt).
            let full_len = style.bond_length_pt;
            let drawn_len = (line.1[0] - line.0[0]).hypot(line.1[1] - line.0[1]);
            assert!(
                drawn_len < full_len - style.margin_width_pt,
                "{grp} ({dname}): bond not clipped (drawn={drawn_len:.2}, full={full_len:.2})"
            );
            // Attachment element must sit directly on the atom position for vertical bonds.
            if dir[0] == 0.0 {
                let lbl = compiled.atom_labels[g1].as_ref().unwrap();
                let anchor_tok = &lbl.tokens[lbl.anchor_token_index];
                if matches!(
                    grp,
                    "OMe" | "NHBoc" | "OH" | "NO2" | "CO2H" | "CN" | "SO3H" | "CF3"
                ) {
                    assert_eq!(
                        anchor_tok.text, el,
                        "{grp} ({dname}): wrong anchor token {:?} (expected {el})",
                        anchor_tok.text
                    );
                }
            }
            // Verify SVG/PDF/PNG all produce valid non-empty output.
            assert!(render_scene_svg(&sc, &style).starts_with("<svg xmlns="));
            verify_pdf_structure(&render_scene_pdf(&sc, &style));
            verify_png(&render_scene_png(&sc, &style, 150.0));
        }
    }
}

#[test]
fn r3_all_templates_and_residues_bond_lengths_and_no_crossings() {
    let crossing_exceptions: HashSet<&str> = [
        "adamantane",
        "octahedral_complex",
        "alpha_d_glucopyranose_haworth",
        "beta_d_glucopyranose_haworth",
        "beta_d_ribofuranose",
    ]
    .into_iter()
    .collect();

    let check_scene = |name: &str, sc: &RenderScene| {
        for b in &sc.bonds {
            if sc.atoms[b.a].is_multi_center() || sc.atoms[b.b].is_multi_center() {
                continue;
            }
            let len = (sc.atoms[b.a].x - sc.atoms[b.b].x).hypot(sc.atoms[b.a].y - sc.atoms[b.b].y);
            assert!(
                (0.6..=1.5).contains(&len),
                "{name}: bond ({}, {}) length {len:.3} out of [0.6, 1.5]",
                b.a,
                b.b
            );
        }
        if !crossing_exceptions.contains(name) {
            for i in 0..sc.bonds.len() {
                let bi = &sc.bonds[i];
                if bi.order == BondOrder::HydrogenBond
                    || sc.atoms[bi.a].is_multi_center()
                    || sc.atoms[bi.b].is_multi_center()
                {
                    continue;
                }
                for j in (i + 1)..sc.bonds.len() {
                    let bj = &sc.bonds[j];
                    if bj.order == BondOrder::HydrogenBond
                        || sc.atoms[bj.a].is_multi_center()
                        || sc.atoms[bj.b].is_multi_center()
                        || bi.a == bj.a
                        || bi.a == bj.b
                        || bi.b == bj.a
                        || bi.b == bj.b
                    {
                        continue;
                    }
                    let pa = [sc.atoms[bi.a].x, sc.atoms[bi.a].y];
                    let pb = [sc.atoms[bi.b].x, sc.atoms[bi.b].y];
                    let pc = [sc.atoms[bj.a].x, sc.atoms[bj.a].y];
                    let pd = [sc.atoms[bj.b].x, sc.atoms[bj.b].y];
                    assert!(
                        !seg_properly_crosses(pa, pb, pc, pd),
                        "{name}: crossing bonds ({},{}) and ({},{})",
                        bi.a,
                        bi.b,
                        bj.a,
                        bj.b
                    );
                }
            }
        }
    };

    let lib = TemplateLibrary::builtin();
    for tpl in &lib.templates {
        check_scene(&tpl.id, &tpl.scene);
    }

    let all_20 = [
        "Gly", "Ala", "Val", "Leu", "Ile", "Pro", "Phe", "Trp", "Met", "Ser", "Thr", "Cys", "Tyr",
        "Asn", "Gln", "Asp", "Glu", "Lys", "Arg", "His",
    ];
    for &res in &all_20 {
        check_scene(res, &build_peptide_scene(&[res, res]));
    }
}

#[test]
fn r3_glucose_4c1_unknown_peptide_ammine_and_control_chars() {
    let lib = TemplateLibrary::builtin();

    // 4C1 beta-D-glucopyranose: C1..C5 substituents strictly up, down, up, down, up.
    let glc = &lib.get("beta_d_glucopyranose_chair").unwrap().scene;
    let c4 = glc.atoms[0].y;
    let c1 = glc.atoms[3].y;
    assert!(
        c4 > c1,
        "4C1 chair must have C4 raised left, C1 lowered right"
    );
    let sub_dy = |ring_idx: usize| -> f64 {
        let sub_idx = glc
            .bonds
            .iter()
            .filter_map(|b| {
                if b.a == ring_idx && b.b >= 6 {
                    Some(b.b)
                } else if b.b == ring_idx && b.a >= 6 {
                    Some(b.a)
                } else {
                    None
                }
            })
            .next()
            .unwrap();
        glc.atoms[sub_idx].y - glc.atoms[ring_idx].y
    };
    let pattern: Vec<bool> = [3usize, 4, 5, 0, 1]
        .into_iter()
        .map(|i| sub_dy(i) > 0.0)
        .collect();
    assert_eq!(
        pattern,
        vec![true, false, true, false, true],
        "beta-D-glucopyranose C1..C5 must be up, down, up, down, up"
    );

    // Unknown peptide residues preserved visibly instead of turning into Ala.
    assert_eq!(
        parse_peptide_sequence("Gly-Xyz-Ala"),
        vec!["Gly", "Xaa", "Ala"]
    );
    let pep = build_peptide_scene(&["Gly", "Xyz", "Ala"]);
    let svg = render_scene_svg(&pep, &DocumentStyle::default());
    assert!(
        svg.contains("Xyz"),
        "unknown residue Xyz must remain visible"
    );

    // Ammine ligands labeled NH3; square_planar_complex has plain Pt-Cl and dative Pt-NH3.
    let sq = &lib.get("square_planar_complex").unwrap().scene;
    let sq_labels: Vec<String> = compile_scene_primitives(sq, &DocumentStyle::default())
        .atom_labels
        .into_iter()
        .flatten()
        .map(|l| l.plain)
        .collect();
    assert!(
        sq_labels
            .iter()
            .filter(|l| *l == "NH3" || *l == "H3N")
            .count()
            == 2,
        "square planar ammine ligands must be NH3/H3N: {sq_labels:?}"
    );
    for b in &sq.bonds {
        let non_pt = if sq.atoms[b.a].label == "Pt" {
            &sq.atoms[b.b]
        } else {
            &sq.atoms[b.a]
        };
        if non_pt.label == "Cl" {
            assert_eq!(
                b.stereo,
                BondStereo::None,
                "Pt-Cl must be plain single line"
            );
        } else {
            assert_eq!(b.stereo, BondStereo::Dative, "Pt-NH3 must be dative arrow");
        }
    }
    let oct = &lib.get("octahedral_complex").unwrap().scene;
    let oct_labels: Vec<String> = compile_scene_primitives(oct, &DocumentStyle::default())
        .atom_labels
        .into_iter()
        .flatten()
        .map(|l| l.plain)
        .collect();
    assert!(
        oct_labels
            .iter()
            .all(|l| l == "Co" || l == "NH3" || l == "H3N"),
        "octahedral ammine ligands must be NH3: {oct_labels:?}"
    );

    // Control characters stripped in SVG, PDF, AND PNG (no '?' in PDF, no tofu boxes in PNG).
    let mut ctrl_sc = RenderScene::new();
    ctrl_sc.texts.push(SceneText {
        pos: [0.0, 0.0],
        text: "A\u{0000}\u{0001}\u{000B}\u{FFFE}B".to_string(),
        font_size_pt: Some(14.0),
        bold: false,
        italic: false,
        centered: false,
        color: Some(RgbaColor::BLACK),
    });
    let mut clean_sc = ctrl_sc.clone();
    clean_sc.texts[0].text = "AB".to_string();
    let style = DocumentStyle::default();
    let ctrl_svg = render_scene_svg(&ctrl_sc, &style);
    assert!(ctrl_svg.contains("AB") && !ctrl_svg.contains('\u{0001}'));
    let ctrl_pdf = String::from_utf8_lossy(&render_scene_pdf(&ctrl_sc, &style)).into_owned();
    assert!(ctrl_pdf.contains("(AB)") && !ctrl_pdf.contains('?'));
    let (_, _, raw_ctrl) = verify_png(&render_scene_png(&ctrl_sc, &style, 150.0));
    let (_, _, raw_clean) = verify_png(&render_scene_png(&clean_sc, &style, 150.0));
    assert_eq!(raw_ctrl, raw_clean, "PNG must strip control chars cleanly");

    // Antialiased PNG text: check intermediate gray pixels exist.
    let mut txt_sc = RenderScene::new();
    txt_sc.texts.push(SceneText {
        pos: [0.0, 0.0],
        text: "8.00 (ppm) tBu".to_string(),
        font_size_pt: Some(12.0),
        bold: false,
        italic: false,
        centered: false,
        color: Some(RgbaColor::BLACK),
    });
    let (aw, ah, raw_aa) = verify_png(&render_scene_png(&txt_sc, &style, 150.0));
    let stride = aw as usize * 4 + 1;
    let has_aa = (0..ah as usize).any(|y| {
        raw_aa[y * stride + 1..(y + 1) * stride]
            .chunks_exact(4)
            .any(|px| px[0] > 20 && px[0] < 235)
    });
    assert!(has_aa, "expected antialiased intermediate coverage pixels");
}

#[test]
fn r4_all_20_residues_start_middle_end_nonbonded_clearance() {
    let all_20 = [
        "Gly", "Ala", "Val", "Leu", "Ile", "Pro", "Phe", "Trp", "Met", "Ser", "Thr", "Cys", "Tyr",
        "Asn", "Gln", "Asp", "Glu", "Lys", "Arg", "His",
    ];
    for &res in &all_20 {
        for (pos_name, seq) in [
            ("start", [res, "Gly", "Gly"]),
            ("middle", ["Gly", res, "Gly"]),
            ("end", ["Gly", "Gly", res]),
        ] {
            let sc = build_peptide_scene(&seq);
            let mut bonded = HashSet::new();
            for b in &sc.bonds {
                bonded.insert((b.a.min(b.b), b.a.max(b.b)));
            }
            let mut min_nb = f64::INFINITY;
            let mut pair = (0usize, 0usize);
            for i in 0..sc.atoms.len() {
                for j in (i + 1)..sc.atoms.len() {
                    if bonded.contains(&(i, j)) {
                        continue;
                    }
                    let d = (sc.atoms[i].x - sc.atoms[j].x).hypot(sc.atoms[i].y - sc.atoms[j].y);
                    if d < min_nb {
                        min_nb = d;
                        pair = (i, j);
                    }
                }
            }
            assert!(
                min_nb >= 0.60,
                "{res} at {pos_name}: non-bonded atoms {pair:?} too close ({min_nb:.3} < 0.60)"
            );
        }
    }
}

#[test]
fn r4_nh_108deg_rotated_no_bond_crosses_h() {
    let style = JournalStyle::Acs1996.to_style();
    for step in 0..12 {
        let base_deg = step as f64 * 30.0;
        let a1 = base_deg.to_radians();
        let a2 = (base_deg + 108.0).to_radians();
        let mut sc = RenderScene::new();
        let n = sc.add_atom(SceneAtom::new("N", 0.0, 0.0));
        let c1 = sc.add_atom(SceneAtom::carbon(a1.cos(), a1.sin()));
        let c2 = sc.add_atom(SceneAtom::carbon(a2.cos(), a2.sin()));
        sc.add_bond(SceneBond::single(n, c1));
        sc.add_bond(SceneBond::single(n, c2));
        let compiled = compile_scene_primitives(&sc, &style);
        let nx = compiled.shift_x_pt;
        let ny = compiled.shift_y_pt;
        let h_prim = compiled.primitives.iter().find_map(|p| match p {
            VectorPrimitive::Text {
                pos,
                text,
                font_size_pt,
                ..
            } if text == "H" => Some((*pos, *font_size_pt)),
            _ => None,
        });
        let (h_pos, h_sz) = h_prim.expect("NH must draw H label");
        let h_cx = h_pos[0] + 0.36 * h_sz;
        let h_cy = h_pos[1] - 0.36 * h_sz;
        let h_ang = (-(h_cy - ny)).atan2(h_cx - nx);
        for bond_ang in [a1, a2] {
            let raw_d = (h_ang - bond_ang).rem_euclid(2.0 * PI);
            let diff = raw_d.min(2.0 * PI - raw_d);
            assert!(
                diff > 0.35,
                "step {base_deg} deg: H sits too close to bond (diff={diff:.3} rad)"
            );
        }
    }
}

#[test]
fn r4_glucose_ho_separation_and_png_tbu_clipping() {
    let style = JournalStyle::Acs1996.to_style();
    let lib = TemplateLibrary::builtin();

    // Chair glucose C3-OH and C4-OH label boxes must NOT overlap.
    let chair = &lib.get("beta_d_glucopyranose_chair").unwrap().scene;
    let cc = compile_scene_primitives(chair, &style);
    let label_box = |idx: usize| -> [f64; 4] {
        let lbl = cc.atom_labels[idx].as_ref().unwrap();
        let ax = chair.atoms[idx].x * style.bond_length_pt + cc.shift_x_pt;
        let ay = -chair.atoms[idx].y * style.bond_length_pt + cc.shift_y_pt;
        [
            ax + lbl.min_x_pt,
            ay + lbl.min_y_pt,
            ax + lbl.max_x_pt,
            ay + lbl.max_y_pt,
        ]
    };
    let b_oh4 = label_box(6); // C4-OH
    let b_oh3 = label_box(11); // C3-OH
    let overlaps =
        b_oh4[0] < b_oh3[2] && b_oh4[2] > b_oh3[0] && b_oh4[1] < b_oh3[3] && b_oh4[3] > b_oh3[1];
    assert!(
        !overlaps,
        "glucose chair C3-OH and C4-OH labels overlap: {b_oh4:?} vs {b_oh3:?}"
    );

    // Haworth glucose C3-OH must not overlap C4 corner.
    let haw = &lib.get("beta_d_glucopyranose_haworth").unwrap().scene;
    let ch = compile_scene_primitives(haw, &style);
    let lbl_c3oh = ch.atom_labels[8].as_ref().unwrap();
    let c3oh_left = haw.atoms[8].x * style.bond_length_pt + ch.shift_x_pt + lbl_c3oh.min_x_pt;
    let c4_x = haw.atoms[4].x * style.bond_length_pt + ch.shift_x_pt;
    assert!(
        c3oh_left > c4_x + 2.0,
        "Haworth C3-OH left edge {c3oh_left:.2} overlaps C4 ({c4_x:.2})"
    );

    // PNG right-hand tBu: clear white gap between rightmost glyph pixel and clipped bond end.
    let mut tbu_sc = RenderScene::new();
    let t0 = tbu_sc.add_atom(SceneAtom::with_group("C", "tBu", 0.0, 0.0));
    let c1 = tbu_sc.add_atom(SceneAtom::carbon(1.2, 0.0));
    tbu_sc.add_bond(SceneBond::single(t0, c1));
    let (pw, ph, raw) = verify_png(&render_scene_png(&tbu_sc, &style, 150.0));
    let stride = pw as usize * 4 + 1;
    let mid_y = (ph / 2) as usize;
    let compiled = compile_scene_primitives(&tbu_sc, &style);
    let line = compiled
        .primitives
        .iter()
        .find_map(|p| match p {
            VectorPrimitive::Line { p1, p2, .. } => Some((*p1, *p2)),
            _ => None,
        })
        .unwrap();
    let bond_left_px = ((line.0[0].min(line.1[0])) * (150.0 / 72.0)).floor() as usize;
    let has_gap = (bond_left_px.saturating_sub(4)..bond_left_px)
        .any(|x| raw[mid_y * stride + 1 + x * 4] > 240);
    assert!(has_gap, "PNG bond touches `u` of right-hand tBu");
}

fn seg_intersects_rect(p1: [f64; 2], p2: [f64; 2], r: [f64; 4]) -> bool {
    let [min_x, min_y, max_x, max_y] = r;
    // Liang-Barsky slab intersection test.
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, p1[0] - min_x),
        (dx, max_x - p1[0]),
        (-dy, p1[1] - min_y),
        (dy, max_y - p1[1]),
    ] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return false;
            }
        }
    }
    t0 <= t1
}

#[test]
fn r5_one_neighbor_never_stacks_across_all_angles() {
    let style = JournalStyle::Acs1996.to_style();
    for (el, exp_h, ltr_plain, rtl_plain) in [
        ("O", None, "OH", "HO"),
        ("N", None, "NH2", "H2N"),
        ("N", Some(3), "NH3", "H3N"),
        ("S", None, "SH", "HS"),
    ] {
        for step in 0..12 {
            let deg = step as f64 * 30.0;
            let rad = deg.to_radians();
            let dir = [rad.cos(), rad.sin()];
            let lbl = layout_atom_label(el, None, 0, 0, None, exp_h, false, 1.0, &[dir], &style)
                .expect("label");
            assert!(
                !matches!(
                    lbl.direction,
                    LabelDirection::StackedAbove | LabelDirection::StackedBelow
                ),
                "{el} ({deg} deg): 1-neighbor atom must never stack vertically ({:?})",
                lbl.direction
            );
            if dir[0] > 0.15 {
                assert_eq!(
                    lbl.direction,
                    LabelDirection::RightToLeft,
                    "{el} ({deg} deg)"
                );
                assert_eq!(lbl.plain, rtl_plain, "{el} ({deg} deg)");
            } else {
                assert_eq!(
                    lbl.direction,
                    LabelDirection::LeftToRight,
                    "{el} ({deg} deg)"
                );
                assert_eq!(lbl.plain, ltr_plain, "{el} ({deg} deg)");
            }
        }
    }
}

#[test]
fn r5_no_template_label_box_intersects_non_incident_bond() {
    let style = JournalStyle::Acs1996.to_style();
    let lib = TemplateLibrary::builtin();
    let mut hits = Vec::new();
    for tpl in &lib.templates {
        let sc = &tpl.scene;
        let cc = compile_scene_primitives(sc, &style);
        for (idx, lbl_opt) in cc.atom_labels.iter().enumerate() {
            let Some(lbl) = lbl_opt else {
                continue;
            };
            let ax = sc.atoms[idx].x * style.bond_length_pt + cc.shift_x_pt;
            let ay = -sc.atoms[idx].y * style.bond_length_pt + cc.shift_y_pt;
            let rect = [
                ax + lbl.min_x_pt,
                ay + lbl.min_y_pt,
                ax + lbl.max_x_pt,
                ay + lbl.max_y_pt,
            ];
            for b in &sc.bonds {
                if b.a == idx
                    || b.b == idx
                    || sc.atoms[b.a].is_multi_center()
                    || sc.atoms[b.b].is_multi_center()
                {
                    continue;
                }
                let p1 = [
                    sc.atoms[b.a].x * style.bond_length_pt + cc.shift_x_pt,
                    -sc.atoms[b.a].y * style.bond_length_pt + cc.shift_y_pt,
                ];
                let p2 = [
                    sc.atoms[b.b].x * style.bond_length_pt + cc.shift_x_pt,
                    -sc.atoms[b.b].y * style.bond_length_pt + cc.shift_y_pt,
                ];
                if seg_intersects_rect(p1, p2, rect) {
                    hits.push(format!(
                        "{}: atom {} ({}) hits bond ({},{})",
                        tpl.id, idx, lbl.plain, b.a, b.b
                    ));
                }
            }
        }
    }
    assert!(
        hits.is_empty(),
        "label boxes intersect non-incident bonds:\n{}",
        hits.join("\n")
    );
}
