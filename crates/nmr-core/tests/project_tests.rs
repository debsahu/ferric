//! Integration tests for hardened ZIP archive I/O, scientific floating-point codecs,
//! `FerricProject` v1 containers, starting points, sanitization, diff, relinking,
//! `#p=v1:` URL fragments, and `?from=` HTTPS validation.

use std::fs;
use std::io::Write;
use std::path::PathBuf;

use flate2::write::DeflateEncoder;
use flate2::Compression;
use nmr_core::archive_io::{
    base64url_decode, base64url_encode, crc32, decode_f32_array, decode_f64_array,
    encode_f32_array, encode_f64_array, validate_finite_f32, validate_finite_f64,
    validate_zip_entry_path, ArchiveError, ArrayCodec, ZipArchive, ZipLimits, ZipWriter,
    DEFAULT_MAX_ENTRY_COUNT, FERRIC_PROJECT_MIME, FERRIC_TEMPLATE_MIME,
};
use nmr_core::project::{
    builtin_starting_points, decode_share_fragment, diff_projects, encode_share_fragment,
    encode_share_fragment_with_title_mode, inspect_project_bytes, load_builtin_starting_point,
    load_project_bytes, load_project_file, parse_bounded_json_value, relink_missing_spectra,
    save_project_bytes, save_project_file, validate_remote_project_url, ArrayData, AssetStorage,
    FerricProject, JsonParseLimits, ProjectError, ProjectKind, ProvenanceEvent, RegenerateRecipe,
    SanitizeOptions, SpectrumAsset, StorageMode, BUILTIN_STARTING_POINT_IDS,
    DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, DEFAULT_MAX_JSON_DEPTH, DEFAULT_MAX_JSON_ENTRY_BYTES,
    DEFAULT_MAX_JSON_NODES, DEFAULT_MAX_JSON_STRING_BYTES, SHARE_FRAGMENT_MAX_BYTES,
    SHARE_FRAGMENT_WARN_BYTES,
};
use nmr_core::session::WorkbenchSessionState;
use nmr_core::torsion_db::sha256_hex;
use serde_json::json;

type RawZipEntry<'a> = (&'a str, u16, &'a [u8], Option<u32>, Option<u32>);

/// Raw ZIP writer bypassing `ZipWriter` path/duplicate/cap checks to craft adversarial archives.
fn build_raw_zip(entries: &[RawZipEntry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, method, raw_data, override_crc, override_uncomp) in entries {
        let offset = out.len() as u32;
        let payload = if method == 8 {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
            enc.write_all(raw_data).expect("deflate write");
            enc.finish().expect("deflate finish")
        } else {
            raw_data.to_vec()
        };
        let checksum = override_crc.unwrap_or_else(|| crc32(raw_data));
        let uncomp = override_uncomp.unwrap_or(raw_data.len() as u32);
        let name_b = name.as_bytes();
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&uncomp.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(&payload);

        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&checksum.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&uncomp.to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Deterministic Lorentzian multi-peak NMR 1D trace with optional baseline noise amplitude.
fn synthetic_lorentzian_f64(n: usize, noise_amp: f64) -> Vec<f64> {
    let peaks = [
        (0.12, 0.0025, 1.0),
        (0.27, 0.0030, 0.65),
        (0.31, 0.0018, 0.85),
        (0.49, 0.0040, 1.40),
        (0.68, 0.0022, 0.55),
        (0.81, 0.0035, 0.95),
    ];
    let mut state: u64 = 0x5f37_59df_1234_5678;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f64) / (n as f64);
        let mut y = 0.0f64;
        for &(c, w, amp) in &peaks {
            let d = (x - c) / w;
            y += amp / (1.0 + d * d);
        }
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let noise = (((state & 0xffff) as f64) / 65535.0 - 0.5) * noise_amp;
        out.push(y + noise);
    }
    out
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let base =
        std::env::temp_dir().join(format!("ferric_project_tests_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).expect("create temp dir");
    base
}

#[test]
fn archive_security_rejections_and_mimetype() {
    // 1. Entry #0 mimetype layout check (ODF-style uncompressed payload at byte offset 38).
    let mut writer = ZipWriter::new_ferric_project().expect("new project zip");
    writer
        .add_deflated("manifest.json", br#"{"schema_version":1}"#, 6)
        .expect("add manifest");
    let zip_bytes = writer.finish().expect("finish zip");
    assert_eq!(
        &zip_bytes[30..38],
        b"mimetype",
        "filename starts at offset 30"
    );
    assert_eq!(
        &zip_bytes[38..38 + FERRIC_PROJECT_MIME.len()],
        FERRIC_PROJECT_MIME.as_bytes(),
        "uncompressed mimetype payload starts at byte 38"
    );
    let arc = ZipArchive::open(&zip_bytes).expect("open valid archive");
    arc.verify_mimetype_first(FERRIC_PROJECT_MIME)
        .expect("verify mimetype");

    // 1b. Template MIME type round-trip at byte offset 38.
    let mut tmpl = FerricProject::new("tpl", "Lab Template", WorkbenchSessionState::default());
    tmpl.kind = ProjectKind::Template;
    let tmpl_bytes = save_project_bytes(&tmpl).expect("save template");
    assert_eq!(
        &tmpl_bytes[38..38 + FERRIC_TEMPLATE_MIME.len()],
        FERRIC_TEMPLATE_MIME.as_bytes()
    );
    let tmpl_loaded = load_project_bytes(&tmpl_bytes).expect("load template");
    assert_eq!(tmpl_loaded.kind, ProjectKind::Template);

    // 2. Zip-slip, absolute paths, backslashes, Windows drive prefixes, NUL bytes.
    let bad_paths = [
        "",
        "../evil.txt",
        "dir/../../evil.txt",
        "/etc/passwd",
        "dir\\file.bin",
        "C:/Windows/win.ini",
        "C:relative.txt",
        "dir/C:evil.txt",
        "bad\0name.bin",
        "dir/./file.bin",
        "dir//file.bin",
        "dir/",
    ];
    for p in bad_paths {
        assert!(
            matches!(
                validate_zip_entry_path(p),
                Err(ArchiveError::InvalidPath(_))
            ),
            "expected InvalidPath for {p:?}"
        );
        let raw = build_raw_zip(&[(p, 0, b"x", None, None)]);
        assert!(
            matches!(ZipArchive::open(&raw), Err(ArchiveError::InvalidPath(_))),
            "reader must reject unsafe path {p:?}"
        );
    }

    // 3. Duplicate entries (exact and ASCII case-insensitive).
    let dup_exact = build_raw_zip(&[
        ("manifest.json", 0, b"{}", None, None),
        ("manifest.json", 0, b"{}", None, None),
    ]);
    assert!(matches!(
        ZipArchive::open(&dup_exact),
        Err(ArchiveError::DuplicateEntry(_))
    ));
    let dup_case = build_raw_zip(&[
        ("Manifest.json", 0, b"{}", None, None),
        ("manifest.json", 0, b"{}", None, None),
    ]);
    assert!(matches!(
        ZipArchive::open(&dup_case),
        Err(ArchiveError::DuplicateEntry(_))
    ));

    // 4. Entry count cap (both writer and reader at 1024 default limit).
    let mut over_cap_entries: Vec<(String, u16, &[u8])> = Vec::new();
    for i in 0..=DEFAULT_MAX_ENTRY_COUNT {
        over_cap_entries.push((format!("e{i}.txt"), 0, b"1"));
    }
    let refs: Vec<RawZipEntry<'_>> = over_cap_entries
        .iter()
        .map(|(n, m, b)| (n.as_str(), *m, *b, None, None))
        .collect();
    let over_cap_zip = build_raw_zip(&refs);
    assert!(matches!(
        ZipArchive::open(&over_cap_zip),
        Err(ArchiveError::TooManyEntries { .. })
    ));

    // 5. Zip-bomb ratio guard (both honest header and forged smaller header).
    let zeros = vec![0u8; 512 * 1024];
    let honest_bomb = build_raw_zip(&[("bomb.bin", 8, &zeros, None, None)]);
    assert!(matches!(
        ZipArchive::open(&honest_bomb),
        Err(ArchiveError::CompressionBomb { .. })
    ));
    let forged_bomb = build_raw_zip(&[("bomb.bin", 8, &zeros, None, Some(128))]);
    let forged_arc = ZipArchive::open(&forged_bomb).expect("header lied small");
    assert!(matches!(
        forged_arc.read_entry("bomb.bin"),
        Err(ArchiveError::SizeMismatch { .. })
    ));

    // 6. Configurable byte limit.
    let small_limit = ZipLimits {
        max_entry_bytes: 16,
        ..ZipLimits::default()
    };
    let big = build_raw_zip(&[("data.bin", 0, &[42u8; 32], None, None)]);
    assert!(matches!(
        ZipArchive::open_with_limits(&big, small_limit),
        Err(ArchiveError::EntryTooLarge { .. })
    ));

    // 7. Bad CRC-32 detection.
    let bad_crc = build_raw_zip(&[("data.bin", 0, b"hello world", Some(0xdead_beef), None)]);
    let bad_crc_arc = ZipArchive::open(&bad_crc).expect("parse header");
    assert!(matches!(
        bad_crc_arc.read_entry("data.bin"),
        Err(ArchiveError::CrcMismatch { .. })
    ));

    // 8. Non-finite float hygiene checks.
    assert!(matches!(
        validate_finite_f32(&[1.0, f32::NAN]),
        Err(ArchiveError::NonFiniteFloat { index: 1, .. })
    ));
    assert!(matches!(
        validate_finite_f32(&[1.0, 2.0, f32::INFINITY]),
        Err(ArchiveError::NonFiniteFloat { index: 2, .. })
    ));
    assert!(matches!(
        encode_f32_array(&[f32::NEG_INFINITY], ArrayCodec::ShuffleDeltaDeflateF32),
        Err(ArchiveError::NonFiniteFloat { index: 0, .. })
    ));
    assert!(matches!(
        validate_finite_f64(&[0.0, f64::NAN]),
        Err(ArchiveError::NonFiniteFloat { index: 1, .. })
    ));
    assert!(matches!(
        encode_f64_array(&[0.0, f64::INFINITY], ArrayCodec::ShuffleDeltaDeflateF64),
        Err(ArchiveError::NonFiniteFloat { index: 1, .. })
    ));

    // 9. Base64url round-trip and strict rejection.
    let sample = b"\xfb\xff\xfe\x00\x01\x02hello-world";
    let enc = base64url_encode(sample);
    assert!(!enc.contains('=') && !enc.contains('+') && !enc.contains('/'));
    assert_eq!(base64url_decode(&enc).expect("b64url decode"), sample);
    assert!(base64url_decode("ab==").is_err());
    assert!(base64url_decode("ab+c").is_err());
    assert!(base64url_decode("a").is_err());
}

#[test]
fn array_codecs_lorentzian_lossless_and_bit_grooming() {
    let n = 16_384usize;
    let trace_f64 = synthetic_lorentzian_f64(n, 2e-4);
    let mut trace_f32: Vec<f32> = trace_f64.iter().map(|&v| v as f32).collect();
    // Include signed zeros and exact zero to verify strict IEEE-754 bit-exact preservation.
    trace_f32[0] = -0.0;
    trace_f32[1] = 0.0;

    // Also measure clean noiseless Lorentzian traces (high compressibility baseline).
    let clean_f64 = synthetic_lorentzian_f64(n, 0.0);
    let clean_f32: Vec<f32> = clean_f64.iter().map(|&v| v as f32).collect();
    let enc_clean_f32 =
        encode_f32_array(&clean_f32, ArrayCodec::ShuffleDeltaDeflateF32).expect("encode clean f32");
    let enc_clean_f64 =
        encode_f64_array(&clean_f64, ArrayCodec::ShuffleDeltaDeflateF64).expect("encode clean f64");
    let raw_f32_bytes = n * 4;
    let raw_f64_bytes = n * 8;
    let ratio_clean_f32 = (raw_f32_bytes as f64) / (enc_clean_f32.len() as f64);
    let ratio_clean_f64 = (raw_f64_bytes as f64) / (enc_clean_f64.len() as f64);

    // Lossless f32 round-trip (noisy).
    let enc_f32 =
        encode_f32_array(&trace_f32, ArrayCodec::ShuffleDeltaDeflateF32).expect("encode f32");
    let dec_f32 =
        decode_f32_array(&enc_f32, ArrayCodec::ShuffleDeltaDeflateF32, n).expect("decode f32");
    for (i, (&orig, &got)) in trace_f32.iter().zip(dec_f32.iter()).enumerate() {
        assert_eq!(
            orig.to_bits(),
            got.to_bits(),
            "f32 bit mismatch at index {i}"
        );
    }
    let ratio_f32 = (raw_f32_bytes as f64) / (enc_f32.len() as f64);

    // Lossless f64 round-trip (noisy).
    let enc_f64 =
        encode_f64_array(&trace_f64, ArrayCodec::ShuffleDeltaDeflateF64).expect("encode f64");
    let dec_f64 =
        decode_f64_array(&enc_f64, ArrayCodec::ShuffleDeltaDeflateF64, n).expect("decode f64");
    for (i, (&orig, &got)) in trace_f64.iter().zip(dec_f64.iter()).enumerate() {
        assert_eq!(
            orig.to_bits(),
            got.to_bits(),
            "f64 bit mismatch at index {i}"
        );
    }
    let ratio_f64 = (raw_f64_bytes as f64) / (enc_f64.len() as f64);

    // Zender (2016) alternating bit-grooming (12 kept mantissa bits) on noisy f32.
    let groom_codec = ArrayCodec::bit_groomed_f32_default();
    let enc_groom = encode_f32_array(&trace_f32, groom_codec).expect("encode groomed");
    let dec_groom = decode_f32_array(&enc_groom, groom_codec, n).expect("decode groomed");
    assert_eq!(dec_groom[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(dec_groom[1].to_bits(), (0.0f32).to_bits());
    let mut max_rel_err = 0.0f64;
    let mut rel_err_sum = 0.0f64;
    let mut nonzero_count = 0usize;
    for (&orig, &got) in trace_f32.iter().zip(dec_groom.iter()) {
        if orig != 0.0 {
            let rel = ((got as f64) - (orig as f64)) / (orig as f64);
            max_rel_err = max_rel_err.max(rel.abs());
            rel_err_sum += rel;
            nonzero_count += 1;
        }
    }
    let mean_rel_err = rel_err_sum / (nonzero_count as f64);
    let ratio_groom = (raw_f32_bytes as f64) / (enc_groom.len() as f64);

    println!(
        "CODEC_RATIOS n={n} clean_f32={ratio_clean_f32:.2}x ({}B/{}B) clean_f64={ratio_clean_f64:.2}x ({}B/{}B) noisy_f32={ratio_f32:.2}x ({}B/{}B) noisy_f64={ratio_f64:.2}x ({}B/{}B) noisy_f32_bitgroom12={ratio_groom:.2}x ({}B/{}B) max_rel_err={max_rel_err:.2e} mean_rel_err={mean_rel_err:.2e}",
        enc_clean_f32.len(),
        raw_f32_bytes,
        enc_clean_f64.len(),
        raw_f64_bytes,
        enc_f32.len(),
        raw_f32_bytes,
        enc_f64.len(),
        raw_f64_bytes,
        enc_groom.len(),
        raw_f32_bytes
    );

    assert!(
        ratio_clean_f32 > 1.8 && ratio_clean_f64 > 1.3,
        "expected strong clean Lorentzian compression ratios, got f32={ratio_clean_f32:.2}x f64={ratio_clean_f64:.2}x"
    );
    assert!(
        ratio_f32 > 1.3 && ratio_f64 > 1.15,
        "expected positive noisy Lorentzian lossless compression, got f32={ratio_f32:.2}x f64={ratio_f64:.2}x"
    );
    assert!(
        ratio_groom > ratio_f32 * 1.5,
        "expected bit-grooming ({ratio_groom:.2}x) to strongly beat lossless ({ratio_f32:.2}x)"
    );
    assert!(
        max_rel_err <= 2.0f64.powi(-12) * 1.05,
        "max relative error {max_rel_err:.3e} exceeded 2^-12 bound"
    );
    assert!(
        mean_rel_err.abs() < 1e-5,
        "alternating bit-grooming should be nearly unbiased, got mean_rel_err={mean_rel_err:.3e}"
    );
}

#[test]
fn storage_modes_autohybrid_25mb_boundary_and_per_spectrum_override() {
    assert_eq!(DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES, 25_000_000);

    // 1. Exact 25,000,000-byte boundary (6,250,000 f32 embeds; 6,250,001 f32 = 25,000,004 bytes links).
    let at_cap_n = 6_250_000usize;
    let over_cap_n = 6_250_001usize;
    let mut proj_eq = FerricProject::new("eq", "At 25 MB", WorkbenchSessionState::default());
    proj_eq.storage_mode = StorageMode::AutoHybrid {
        max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
    };
    proj_eq.spectra.push(SpectrumAsset {
        id: "exact_25mb".into(),
        title: "Exact 25MB".into(),
        experiment: "1H".into(),
        dims: vec![at_cap_n],
        sha256: String::new(),
        storage: AssetStorage::Linked {
            relative_path: "exact.bin".into(),
            original_path_hint: None,
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: Some(ArrayCodec::RawF32Le),
        notes: None,
        inline_data: Some(ArrayData::F32(vec![1.0; at_cap_n])),
    });
    let eq_bytes = save_project_bytes(&proj_eq).expect("save exact 25mb");
    let eq_manifest = inspect_project_bytes(&eq_bytes).expect("inspect exact 25mb");
    assert!(
        matches!(
            eq_manifest.spectra[0].storage,
            AssetStorage::Embedded {
                byte_len: 25_000_000,
                ..
            }
        ),
        "25,000,000 bytes must embed under AutoHybrid"
    );

    let mut proj_over = FerricProject::new("over", "Over 25 MB", WorkbenchSessionState::default());
    proj_over.storage_mode = StorageMode::AutoHybrid {
        max_embed_bytes: DEFAULT_AUTO_HYBRID_MAX_EMBED_BYTES,
    };
    proj_over.spectra.push(SpectrumAsset {
        id: "over_25mb".into(),
        title: "Over 25MB".into(),
        experiment: "1H".into(),
        dims: vec![over_cap_n],
        sha256: String::new(),
        storage: AssetStorage::Linked {
            relative_path: "over.bin".into(),
            original_path_hint: Some("/Users/dev/over.bin".into()),
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: Some(ArrayCodec::RawF32Le),
        notes: None,
        inline_data: Some(ArrayData::F32(vec![1.0; over_cap_n])),
    });
    let over_bytes = save_project_bytes(&proj_over).expect("save over 25mb");
    let over_manifest = inspect_project_bytes(&over_bytes).expect("inspect over 25mb");
    assert!(
        matches!(
            over_manifest.spectra[0].storage,
            AssetStorage::Linked { .. }
        ),
        "25,000,004 bytes must link under AutoHybrid"
    );

    // 2. All 4 modes + per-spectrum overrides.
    let small_vals = vec![0.1f32, 0.5, 1.25, 0.3];
    let make_base = |mode: StorageMode| {
        let mut p = FerricProject::new("modes", "Modes", WorkbenchSessionState::default());
        p.storage_mode = mode;
        p.spectra.push(SpectrumAsset {
            id: "s_data".into(),
            title: "Data".into(),
            experiment: "1H".into(),
            dims: vec![small_vals.len()],
            sha256: String::new(),
            storage: AssetStorage::Linked {
                relative_path: "s_data.bin".into(),
                original_path_hint: None,
                expected_sha256: String::new(),
            },
            storage_override: None,
            codec_override: None,
            notes: None,
            inline_data: Some(ArrayData::F32(small_vals.clone())),
        });
        p.spectra.push(SpectrumAsset {
            id: "s_override_embed".into(),
            title: "Forced Embed".into(),
            experiment: "13C".into(),
            dims: vec![small_vals.len()],
            sha256: String::new(),
            storage: AssetStorage::Linked {
                relative_path: "s_override.bin".into(),
                original_path_hint: None,
                expected_sha256: String::new(),
            },
            storage_override: Some(StorageMode::Embedded),
            codec_override: None,
            notes: None,
            inline_data: Some(ArrayData::F32(small_vals.clone())),
        });
        p.spectra.push(SpectrumAsset {
            id: "s_recipe".into(),
            title: "Recipe".into(),
            experiment: "HSQC".into(),
            dims: vec![64, 64],
            sha256: sha256_hex(b"recipe"),
            storage: AssetStorage::RegenerateFromRecipe {
                recipe: RegenerateRecipe {
                    kind: "synthetic".into(),
                    source_ref: None,
                    params: json!({"seed": 1}),
                },
            },
            storage_override: None,
            codec_override: None,
            notes: None,
            inline_data: None,
        });
        p
    };

    let embedded_bytes = save_project_bytes(&make_base(StorageMode::Embedded)).expect("embedded");
    let emb_load = load_project_bytes(&embedded_bytes).expect("load embedded");
    assert!(matches!(
        emb_load.spectra[0].storage,
        AssetStorage::Embedded { .. }
    ));
    assert!(matches!(
        emb_load.spectra[1].storage,
        AssetStorage::Embedded { .. }
    ));
    assert!(matches!(
        emb_load.spectra[2].storage,
        AssetStorage::RegenerateFromRecipe { .. }
    ));
    assert_eq!(
        emb_load.spectra[0].inline_data,
        Some(ArrayData::F32(small_vals.clone()))
    );

    let linked_bytes = save_project_bytes(&make_base(StorageMode::Linked)).expect("linked");
    let lnk_load = load_project_bytes(&linked_bytes).expect("load linked");
    assert!(matches!(
        lnk_load.spectra[0].storage,
        AssetStorage::Linked { .. }
    ));
    assert!(matches!(
        lnk_load.spectra[1].storage,
        AssetStorage::Embedded { .. }
    ));

    let compact_bytes = save_project_bytes(&make_base(StorageMode::Compact)).expect("compact");
    let cmp_load = load_project_bytes(&compact_bytes).expect("load compact");
    assert!(matches!(
        cmp_load.spectra[0].storage,
        AssetStorage::Linked { .. }
    ));
    assert!(matches!(
        cmp_load.spectra[1].storage,
        AssetStorage::Embedded { .. }
    ));
    assert!(matches!(
        cmp_load.spectra[2].storage,
        AssetStorage::RegenerateFromRecipe { .. }
    ));

    // File save/load/inspect round-trip.
    let tmp = temp_test_dir("file_rt");
    let proj_path = tmp.join("test.ferric");
    save_project_file(&proj_path, &make_base(StorageMode::Embedded)).expect("save file");
    let loaded = load_project_file(&proj_path).expect("load file");
    assert_eq!(
        loaded.spectra[0].inline_data,
        Some(ArrayData::F32(small_vals))
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn inspect_skips_bulk_spectrum_decoding() {
    let mut proj = FerricProject::new("insp", "Inspect Test", WorkbenchSessionState::default());
    proj.storage_mode = StorageMode::Embedded;
    proj.spectra.push(SpectrumAsset {
        id: "bulk".into(),
        title: "Bulk".into(),
        experiment: "1H".into(),
        dims: vec![1024],
        sha256: String::new(),
        storage: AssetStorage::Linked {
            relative_path: "bulk.bin".into(),
            original_path_hint: None,
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: Some(ArrayData::F32(vec![0.25; 1024])),
    });
    let valid_bytes = save_project_bytes(&proj).expect("save valid");
    let arc = ZipArchive::open(&valid_bytes).expect("open valid");
    let mut tampered = Vec::new();
    for meta in arc.entries() {
        let mut payload = arc.read_entry(&meta.name).expect("read");
        if meta.name.starts_with("spectra/") {
            payload[0] ^= 0xff; // corrupt bulk spectrum entry only
        }
        tampered.push((meta.name.clone(), meta.method, payload));
    }
    let refs: Vec<RawZipEntry<'_>> = tampered
        .iter()
        .map(|(n, m, p)| (n.as_str(), *m, p.as_slice(), None, None))
        .collect();
    let corrupted_bulk_zip = build_raw_zip(&refs);

    let manifest =
        inspect_project_bytes(&corrupted_bulk_zip).expect("inspect must ignore bulk spectrum");
    assert_eq!(manifest.project_id, "insp");
    assert_eq!(manifest.spectra_count, 1);

    // Full load must still catch corruption!
    assert!(matches!(
        load_project_bytes(&corrupted_bulk_zip),
        Err(ProjectError::Archive(ArchiveError::SizeMismatch { .. }))
            | Err(ProjectError::Archive(ArchiveError::Codec(_)))
            | Err(ProjectError::IntegrityMismatch { .. })
    ));
}

#[test]
fn sanitize_diff_and_relink_missing_spectra() {
    let mut session = WorkbenchSessionState::new("Test", vec!["ALA".into(), "GLY".into()]);
    session
        .load_warnings
        .push("Imported from /Users/alice/private/exp.fid".into());
    let mut proj = FerricProject::new("p1", "Confidential Study", session);
    proj.description = "Acquired at /Users/alice/lab/run1 and C:\\Data\\sample.dx".into();
    proj.authors = vec!["Dr. Alice Smith".into()];
    proj.created_utc = "2026-12-01T10:00:00Z".into();
    proj.updated_utc = "2026-12-19T12:00:00Z".into();
    proj.private_notes = Some("Unpublished lead compound".into());
    proj.small_molecule = Some(json!({"source": "/home/alice/mol.sdf", "name": "Compound X"}));
    proj.spectra.push(SpectrumAsset {
        id: "spec1".into(),
        title: "1H".into(),
        experiment: "1H_1D".into(),
        dims: vec![16],
        sha256: "abc".into(),
        storage: AssetStorage::Linked {
            relative_path: "/Users/alice/lab/run1/spec1.bin".into(),
            original_path_hint: Some("/Users/alice/lab/run1/spec1.bin".into()),
            expected_sha256: "abc".into(),
        },
        storage_override: None,
        codec_override: None,
        notes: Some("Private note from /tmp/secret.txt".into()),
        inline_data: None,
    });
    proj.provenance.push(ProvenanceEvent {
        timestamp_utc: "2026-12-01T10:00:00Z".into(),
        actor: Some("Dr. Alice Smith".into()),
        action: "imported (/Users/alice/lab/run1/spec1.bin)".into(),
        input_sha256: vec!["abc".into()],
        output_sha256: None,
        tool_version: "0.20.0".into(),
        note: Some("Internal review pending".into()),
    });

    // Sanitize all fields.
    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    assert!(clean.authors.is_empty());
    assert!(clean.created_utc.is_empty());
    assert!(clean.updated_utc.is_empty());
    assert!(clean.private_notes.is_none());
    assert!(clean.session.load_warnings.is_empty());
    assert!(!clean.description.contains("/Users/alice"));
    assert!(!clean.description.contains("C:\\Data"));
    assert!(!clean.provenance[0].action.contains("/Users/alice"));
    assert!(clean.provenance[0].actor.is_none());
    assert!(clean.provenance[0].timestamp_utc.is_empty());
    assert!(clean.provenance[0].note.is_none());
    assert!(clean.spectra[0].notes.is_none());
    assert_eq!(
        clean.small_molecule.as_ref().unwrap()["source"],
        "[redacted-path]"
    );
    match &clean.spectra[0].storage {
        AssetStorage::Linked {
            relative_path,
            original_path_hint,
            ..
        } => {
            assert_eq!(relative_path, "spec1.bin");
            assert!(original_path_hint.is_none());
        }
        other => panic!("unexpected storage: {other:?}"),
    }

    // Diff identical and mutated.
    assert!(diff_projects(&proj, &proj).is_empty());
    let diff = diff_projects(&proj, &clean);
    assert!(!diff.is_empty());
    assert!(diff.session_changed);
    assert!(diff.molecule_changed);
    assert_eq!(diff.provenance_added, 1);
    assert_eq!(diff.provenance_removed, 1);
    assert!(diff.metadata_changes.iter().any(|c| c.field == "authors"));
    assert!(diff.spectra_modified.iter().any(|m| m.id == "spec1"));

    // Relink missing spectra with SHA-256 verification.
    let tmp = temp_test_dir("relink");
    let dir_bad = tmp.join("wrong");
    let dir_good = tmp.join("archive/nested");
    fs::create_dir_all(&dir_bad).expect("mkdir bad");
    fs::create_dir_all(&dir_good).expect("mkdir good");
    let good_bytes = b"authentic-spectrum-bytes-v1";
    let good_sha = sha256_hex(good_bytes);
    fs::write(dir_bad.join("good.bin"), b"wrong-bytes").expect("write bad");
    fs::write(dir_good.join("good.bin"), good_bytes).expect("write good");

    let mut relink_proj = FerricProject::new("rl", "Relink", WorkbenchSessionState::default());
    relink_proj.spectra.push(SpectrumAsset {
        id: "found_ok".into(),
        title: "Good".into(),
        experiment: "1H".into(),
        dims: vec![1],
        sha256: good_sha.clone(),
        storage: AssetStorage::Linked {
            relative_path: "old/good.bin".into(),
            original_path_hint: None,
            expected_sha256: good_sha,
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    });
    relink_proj.spectra.push(SpectrumAsset {
        id: "missing_one".into(),
        title: "Missing".into(),
        experiment: "13C".into(),
        dims: vec![1],
        sha256: "00".repeat(32),
        storage: AssetStorage::Linked {
            relative_path: "gone.bin".into(),
            original_path_hint: None,
            expected_sha256: "00".repeat(32),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    });

    let report = relink_missing_spectra(&mut relink_proj, &[dir_bad, tmp.join("archive")]);
    assert_eq!(report.relinked.len(), 1);
    assert_eq!(report.relinked[0].spectrum_id, "found_ok");
    assert_eq!(report.relinked[0].new_relative_path, "nested/good.bin");
    assert_eq!(report.hash_mismatches.len(), 1);
    assert_eq!(report.hash_mismatches[0].spectrum_id, "found_ok");
    assert_eq!(report.missing, vec!["missing_one"]);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn all_eight_builtin_starting_points_round_trip() {
    let list = builtin_starting_points();
    assert_eq!(list.len(), 8);
    let ids: Vec<&str> = list.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, BUILTIN_STARTING_POINT_IDS.to_vec());

    for id in BUILTIN_STARTING_POINT_IDS {
        let proj = load_builtin_starting_point(id).expect("load starting point");
        assert_eq!(proj.project_id, id);
        assert_eq!(proj.schema_version, 1);
        proj.session.validate_invariants().expect("valid session");

        let archive_bytes = save_project_bytes(&proj).expect("save starting point zip");
        let loaded = load_project_bytes(&archive_bytes).expect("reload starting point zip");
        assert!(
            diff_projects(&proj, &loaded).is_empty(),
            "starting point {id} changed on ZIP round-trip"
        );

        let frag = encode_share_fragment(&proj).expect("encode starting point fragment");
        assert!(
            frag.fragment.starts_with("#p=v1:") && !frag.exceeds_warn_threshold,
            "starting point {id} fragment unexpectedly large ({} bytes)",
            frag.byte_len
        );
        let from_frag = decode_share_fragment(&frag.fragment).expect("decode fragment");
        let expected_sanitized = proj.sanitize_for_sharing(SanitizeOptions::default());
        assert!(
            diff_projects(&expected_sanitized, &from_frag).is_empty(),
            "starting point {id} changed beyond blind-review sanitization on URL fragment round-trip"
        );
    }
    assert!(matches!(
        load_builtin_starting_point("does-not-exist"),
        Err(ProjectError::StartingPointNotFound(_))
    ));
}

#[test]
fn share_fragment_warn_cap_and_bomb_guards() {
    // Build a project with pseudo-random uncompressible tag strings to cross 8 KB warn and 64 KB hard cap.
    let make_randomish_string = |len: usize, seed: u64| -> String {
        let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let mut s = seed;
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((s >> 33) as usize) % alphabet.len();
            out.push(alphabet[idx] as char);
        }
        out
    };

    let mut warn_proj = FerricProject::new("warn", "Warn", WorkbenchSessionState::default());
    warn_proj.description = make_randomish_string(12_000, 1);
    let warn_enc = encode_share_fragment(&warn_proj).expect("warn fragment fits under 64 KB");
    assert!(warn_enc.byte_len > SHARE_FRAGMENT_WARN_BYTES);
    assert!(warn_enc.byte_len <= SHARE_FRAGMENT_MAX_BYTES);
    assert!(warn_enc.exceeds_warn_threshold);
    let warn_dec = decode_share_fragment(&warn_enc.fragment).expect("decode warn fragment");
    assert_eq!(warn_dec.description, warn_proj.description);

    let mut huge_proj = FerricProject::new("huge", "Huge", WorkbenchSessionState::default());
    huge_proj.description = make_randomish_string(100_000, 2);
    assert!(matches!(
        encode_share_fragment(&huge_proj),
        Err(ProjectError::ShareFragmentTooLarge { .. })
    ));

    // Bomb 1: compressed payload expands > 2 MiB.
    let bomb_raw = vec![b' '; 3 * 1024 * 1024];
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&bomb_raw).expect("write bomb");
    let bomb_comp = enc.finish().expect("finish bomb");
    let bomb_frag = format!("#p=v1:{}", base64url_encode(&bomb_comp));
    assert!(matches!(
        decode_share_fragment(&bomb_frag),
        Err(ProjectError::ShareFragmentBomb { .. })
    ));

    // Bomb 2: compressed payload expands to 256 KiB (> 64 KiB and > 100x ratio).
    let ratio_raw = vec![b' '; 256 * 1024];
    let mut enc2 = DeflateEncoder::new(Vec::new(), Compression::best());
    enc2.write_all(&ratio_raw).expect("write ratio bomb");
    let ratio_comp = enc2.finish().expect("finish ratio bomb");
    let ratio_frag = format!("#p=v1:{}", base64url_encode(&ratio_comp));
    assert!(matches!(
        decode_share_fragment(&ratio_frag),
        Err(ProjectError::ShareFragmentBomb { .. })
    ));
}

#[test]
fn validate_remote_project_url_ssrf_matrix() {
    let ok = validate_remote_project_url(
        "https://zenodo.org/records/12345/files/sample.ferric?download=1#frag",
    )
    .expect("valid https url");
    assert_eq!(ok.host, "zenodo.org");
    assert_eq!(ok.port, None);
    assert_eq!(ok.path, "/records/12345/files/sample.ferric");
    assert_eq!(
        ok.normalized_url,
        "https://zenodo.org/records/12345/files/sample.ferric?download=1"
    );

    let ok_port = validate_remote_project_url("https://93.184.216.34:8443/a/b.ferric")
        .expect("public ipv4 with port");
    assert_eq!(ok_port.port, Some(8443));

    let rejected = [
        "",
        "http://zenodo.org/a.ferric",
        "file:///etc/passwd",
        "data:application/json,{}",
        "javascript:alert(1)",
        "ftp://zenodo.org/a.ferric",
        "//zenodo.org/a.ferric",
        "https://user:pass@zenodo.org/a.ferric",
        "https://localhost/a.ferric",
        "https://localhost./a.ferric",
        "https://sub.localhost/a.ferric",
        "https://printer.local/a.ferric",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://127.0.0.1/a.ferric",
        "https://127.1.2.3/a.ferric",
        "https://0.0.0.0/a.ferric",
        "https://10.0.0.1/a.ferric",
        "https://172.16.0.1/a.ferric",
        "https://172.31.255.255/a.ferric",
        "https://192.168.1.1/a.ferric",
        "https://169.254.169.254/latest/meta-data/",
        "https://100.64.0.1/a.ferric",
        "https://224.0.0.1/a.ferric",
        "https://2130706433/a.ferric",
        "https://2130706433/",
        "https://0x7f000001/a.ferric",
        "https://0x7f000001/",
        "https://127.0x.0x.1/",
        "https://0x/",
        "https://0X/",
        "https://10.0x.0x.1/",
        "https://192.168.0x.1/",
        "https://0177.0.0.1/a.ferric",
        "https://[::1]/a.ferric",
        "https://[::]/a.ferric",
        "https://[fc00::1]/a.ferric",
        "https://[fd12:3456::1]/a.ferric",
        "https://[fe80::1]/a.ferric",
        "https://[ff02::1]/a.ferric",
        "https://[::ffff:127.0.0.1]/a.ferric",
        "https://[::ffff:127.0.0.1]/",
        "https://[::ffff:7f00:1]/",
        "https://[::ffff:93.184.216.34]/",
        "https://[::ffff:10.0.0.1]/a.ferric",
        "https://[64:ff9b::127.0.0.1]/a.ferric",
        "https://[64:ff9b::7f00:1]/a.ferric",
        "https://[64:ff9b::169.254.169.254]/latest/meta-data/",
        "https://[64:ff9b::93.184.216.34]/a.ferric",
        "https://[64:ff9b:1::127.0.0.1]/a.ferric",
        "https://[64:ff9b:1:abcd::10.0.0.1]/a.ferric",
        "https://[2001:db8::1]/a.ferric",
        "https://zenodo.org\\evil/a.ferric",
        "https://zenodo.org/has space.ferric",
    ];
    for url in rejected {
        assert!(
            matches!(
                validate_remote_project_url(url),
                Err(ProjectError::InvalidRemoteUrl(_))
            ),
            "expected InvalidRemoteUrl for {url:?}"
        );
    }
}

#[test]
fn b3_codec_bomb_shared_budget_duplicate_path_and_local_header_checks() {
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    // 1. Direct codec ratio bomb (> 100x with >= 64 KiB floor) rejected fast for f32 and f64.
    let zeros_f32 = vec![0.0f32; 4 * 1024 * 1024]; // 16 MiB raw
    let bomb_f32 =
        encode_f32_array(&zeros_f32, ArrayCodec::ShuffleDeltaDeflateF32).expect("encode bomb f32");
    assert!(bomb_f32.len() < 32 * 1024);
    assert!(matches!(
        decode_f32_array(
            &bomb_f32,
            ArrayCodec::ShuffleDeltaDeflateF32,
            zeros_f32.len()
        ),
        Err(ArchiveError::CompressionBomb { .. })
    ));

    let zeros_f64 = vec![0.0f64; 2 * 1024 * 1024]; // 16 MiB raw
    let bomb_f64 =
        encode_f64_array(&zeros_f64, ArrayCodec::ShuffleDeltaDeflateF64).expect("encode bomb f64");
    assert!(matches!(
        decode_f64_array(
            &bomb_f64,
            ArrayCodec::ShuffleDeltaDeflateF64,
            zeros_f64.len()
        ),
        Err(ArchiveError::CompressionBomb { .. })
    ));

    // 2. Small repetitive buffers (< 64 KiB floor) do NOT false-positive (spectrum + molecule.json).
    let small_zeros = vec![0.0f32; 4096]; // 16 KiB < 64 KiB floor
    let enc_small =
        encode_f32_array(&small_zeros, ArrayCodec::ShuffleDeltaDeflateF32).expect("encode small");
    let dec_small = decode_f32_array(
        &enc_small,
        ArrayCodec::ShuffleDeltaDeflateF32,
        small_zeros.len(),
    )
    .expect("small repetitive spectrum must succeed");
    assert_eq!(dec_small.len(), small_zeros.len());

    let mut rep_proj =
        FerricProject::new("rep", "Repetitive Mol", WorkbenchSessionState::default());
    rep_proj.small_molecule = Some(json!({ "pad": "a".repeat(20_000) })); // ~20 KiB < 64 KiB floor
    rep_proj.sync_manifest();
    let rep_bytes = save_project_bytes(&rep_proj).expect("save repetitive molecule project");
    let rep_loaded = load_project_bytes(&rep_bytes).expect("molecule.json under 64 KiB must load");
    assert!(rep_loaded.small_molecule.is_some());

    // 3. ~256 KB multi-spectrum codec bomb (17 x 16 MiB zeros -> 272 MiB > 256 MiB) rejected fast.
    let mut bomb_proj = FerricProject::new("bomb", "Codec Bomb", WorkbenchSessionState::default());
    let bomb_sha = sha256_hex(&vec![0u8; zeros_f32.len() * 4]);
    let mut bomb_entries: Vec<(String, u16, Vec<u8>)> = Vec::new();
    for i in 0..17 {
        let entry_path = format!("spectra/{i:03}_z.bin");
        bomb_proj.spectra.push(SpectrumAsset {
            id: format!("s{i}"),
            title: format!("S{i}"),
            experiment: "1H".into(),
            dims: vec![zeros_f32.len()],
            sha256: bomb_sha.clone(),
            storage: AssetStorage::Embedded {
                archive_path: entry_path.clone(),
                codec: ArrayCodec::ShuffleDeltaDeflateF32,
                dims: vec![zeros_f32.len()],
                byte_len: (zeros_f32.len() * 4) as u64,
            },
            storage_override: None,
            codec_override: None,
            notes: None,
            inline_data: None,
        });
        bomb_entries.push((entry_path, 0, bomb_f32.clone()));
    }
    bomb_proj.sync_manifest();
    let manifest_json = serde_json::to_vec(&bomb_proj.manifest).expect("manifest json");
    let session_json = serde_json::to_vec(&bomb_proj.session).expect("session json");
    let mut raw_entries: Vec<RawZipEntry<'_>> = vec![
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
    ];
    for (p, m, b) in &bomb_entries {
        raw_entries.push((p.as_str(), *m, b.as_slice(), None, None));
    }
    let bomb_zip = build_raw_zip(&raw_entries);
    assert!(
        bomb_zip.len() < 512 * 1024,
        "expected compact ~256 KB bomb archive, got {} bytes",
        bomb_zip.len()
    );
    assert!(matches!(
        load_project_bytes(&bomb_zip),
        Err(ProjectError::Archive(ArchiveError::CompressionBomb { .. }))
            | Err(ProjectError::Archive(ArchiveError::TotalTooLarge { .. }))
    ));

    // 4. Duplicate archive_path across manifest.spectra rejected before decoding.
    let mut dup_proj = FerricProject::new("dup", "Dup Path", WorkbenchSessionState::default());
    for i in 0..2 {
        dup_proj.spectra.push(SpectrumAsset {
            id: format!("dup_{i}"),
            title: format!("Dup {i}"),
            experiment: "1H".into(),
            dims: vec![zeros_f32.len()],
            sha256: bomb_sha.clone(),
            storage: AssetStorage::Embedded {
                archive_path: if i == 0 {
                    "spectra/shared.bin".into()
                } else {
                    "SPECTRA/SHARED.BIN".into()
                },
                codec: ArrayCodec::ShuffleDeltaDeflateF32,
                dims: vec![zeros_f32.len()],
                byte_len: (zeros_f32.len() * 4) as u64,
            },
            storage_override: None,
            codec_override: None,
            notes: None,
            inline_data: None,
        });
    }
    dup_proj.sync_manifest();
    let dup_manifest = serde_json::to_vec(&dup_proj.manifest).expect("dup manifest");
    let dup_session = serde_json::to_vec(&dup_proj.session).expect("dup session");
    let dup_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &dup_manifest, None, None),
        ("session.json", 8, &dup_session, None, None),
        ("spectra/shared.bin", 0, &bomb_f32, None, None),
    ]);
    assert!(matches!(
        load_project_bytes(&dup_zip),
        Err(ProjectError::Archive(ArchiveError::DuplicateEntry(_)))
    ));

    // 5. Shared total decoded-byte budget across ZIP entries + decoded arrays (each < max_entry_bytes and < 100x).
    let mut noisy_vals = Vec::with_capacity(65_536); // 256 KiB raw f32
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..65_536 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        noisy_vals.push(((rng & 0xffff) as f32) * 0.001);
    }
    let noisy_enc =
        encode_f32_array(&noisy_vals, ArrayCodec::ShuffleDeltaDeflateF32).expect("encode noisy");
    let noisy_raw_len = (noisy_vals.len() * 4) as u64;
    let noisy_sha = ArrayData::F32(noisy_vals.clone()).sha256_hex();
    let mut budget_proj = FerricProject::new("budget", "Budget", WorkbenchSessionState::default());
    for i in 0..3 {
        budget_proj.spectra.push(SpectrumAsset {
            id: format!("b{i}"),
            title: format!("B{i}"),
            experiment: "1H".into(),
            dims: vec![noisy_vals.len()],
            sha256: noisy_sha.clone(),
            storage: AssetStorage::Embedded {
                archive_path: format!("spectra/{i:03}_b.bin"),
                codec: ArrayCodec::ShuffleDeltaDeflateF32,
                dims: vec![noisy_vals.len()],
                byte_len: noisy_raw_len,
            },
            storage_override: None,
            codec_override: None,
            notes: None,
            inline_data: None,
        });
    }
    budget_proj.sync_manifest();
    let bm_json = serde_json::to_vec(&budget_proj.manifest).expect("bm");
    let bs_json = serde_json::to_vec(&budget_proj.session).expect("bs");
    let budget_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &bm_json, None, None),
        ("session.json", 8, &bs_json, None, None),
        ("spectra/000_b.bin", 0, &noisy_enc, None, None),
        ("spectra/001_b.bin", 0, &noisy_enc, None, None),
        ("spectra/002_b.bin", 0, &noisy_enc, None, None),
    ]);
    let tight_limits = ZipLimits {
        max_entry_bytes: 512 * 1024,
        max_total_bytes: 600 * 1024, // < 3 * 256 KiB (768 KiB)
        max_compression_ratio: 100.0,
        min_bomb_check_bytes: 64 * 1024,
        ..ZipLimits::default()
    };
    assert!(matches!(
        nmr_core::project::load_project_bytes_with_limits(&budget_zip, tight_limits),
        Err(ProjectError::Archive(ArchiveError::TotalTooLarge { .. }))
    ));

    // 6. Local-header vs central-directory mismatch rejected (CRC, comp_size, uncomp_size).
    let base_zip = build_raw_zip(&[("data.bin", 0, b"hello world", None, None)]);
    // Flip local header CRC-32 (offset 14)
    let mut bad_lh_crc = base_zip.clone();
    bad_lh_crc[14] ^= 0x01;
    assert!(matches!(
        ZipArchive::open(&bad_lh_crc),
        Err(ArchiveError::InvalidZip(_))
    ));
    // Flip local header compressed size (offset 18)
    let mut bad_lh_comp = base_zip.clone();
    bad_lh_comp[18] ^= 0x01;
    assert!(matches!(
        ZipArchive::open(&bad_lh_comp),
        Err(ArchiveError::InvalidZip(_))
    ));
    // Flip local header uncompressed size (offset 22)
    let mut bad_lh_uncomp = base_zip;
    bad_lh_uncomp[22] ^= 0x01;
    assert!(matches!(
        ZipArchive::open(&bad_lh_uncomp),
        Err(ArchiveError::InvalidZip(_))
    ));

    // 7. Unicode NFC/NFD, zero-width, and bidi duplicate folding.
    let dup_nfd = build_raw_zip(&[
        ("caf\u{00e9}.bin", 0, b"1", None, None),
        ("cafe\u{0301}.bin", 0, b"2", None, None),
    ]);
    assert!(matches!(
        ZipArchive::open(&dup_nfd),
        Err(ArchiveError::DuplicateEntry(_))
    ));
    let dup_zw = build_raw_zip(&[
        ("manifest.json", 0, b"{}", None, None),
        ("mani\u{200b}fest.json", 0, b"{}", None, None),
    ]);
    assert!(matches!(
        ZipArchive::open(&dup_zw),
        Err(ArchiveError::DuplicateEntry(_))
    ));
    let dup_bidi = build_raw_zip(&[
        ("manifest.json", 0, b"{}", None, None),
        ("mani\u{202e}fest.json", 0, b"{}", None, None),
    ]);
    assert!(matches!(
        ZipArchive::open(&dup_bidi),
        Err(ArchiveError::DuplicateEntry(_))
    ));

    // Sanity check we can inflate a normal share fragment cleanly (smoke test).
    let mut dec = DeflateDecoder::new(&enc_small[..]);
    let mut raw = Vec::new();
    let _ = dec.read_to_end(&mut raw).expect("inflate small");
}

#[test]
fn b4_linked_mode_preserves_recipes_and_rejects_embedded_without_backing_path() {
    let mut dyn_proj = load_builtin_starting_point("dynamics-t1-t2-hetnoe").expect("starter");
    assert_eq!(dyn_proj.spectra.len(), 5);
    dyn_proj.storage_mode = StorageMode::Linked;
    let packed = save_project_bytes(&dyn_proj).expect("pack dynamics in linked mode");
    let loaded = load_project_bytes(&packed).expect("reload linked dynamics");
    assert_eq!(loaded.spectra.len(), 5);
    for spec in &loaded.spectra {
        assert!(
            matches!(spec.storage, AssetStorage::RegenerateFromRecipe { .. }),
            "expected recipe preserved for {}, got {:?}",
            spec.id,
            spec.storage
        );
    }

    // Embedded spectrum with no backing link path must fail instead of inventing `<id>.bin`.
    let mut emb = FerricProject::new("emb", "Embedded", WorkbenchSessionState::default());
    emb.storage_mode = StorageMode::Embedded;
    emb.spectra.push(SpectrumAsset {
        id: "inmem".into(),
        title: "InMem".into(),
        experiment: "1H".into(),
        dims: vec![4],
        sha256: String::new(),
        storage: AssetStorage::Linked {
            relative_path: "inmem.bin".into(),
            original_path_hint: None,
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: Some(ArrayData::F32(vec![1.0, 2.0, 3.0, 4.0])),
    });
    let emb_bytes = save_project_bytes(&emb).expect("save embedded");
    let mut reloaded = load_project_bytes(&emb_bytes).expect("reload embedded");
    reloaded.storage_mode = StorageMode::Linked;
    let err = save_project_bytes(&reloaded).expect_err("linked mode must reject embedded");
    let msg = err.to_string();
    assert!(msg.contains("--mode embedded") && msg.contains("--mode auto-hybrid"));
}

#[test]
fn b5_sanitize_hardening_and_compact_share_fragment_no_double_manifest() {
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    let mut session = WorkbenchSessionState::new("SecretProteinName", vec!["ALA".into()]);
    session
        .load_warnings
        .push("loaded from /Users/Jane Doe/foo and ~/secret".into());
    let mut proj = FerricProject::new("secret-id", "Top Secret Compound X", session);
    proj.description =
        "Line 1: /Users/Jane Doe/foo\nLine 2: path=/home/Jane Doe/bar and C:\\Users\\Jane Doe\\baz\r\nLine 3: ~/secret and \\\\host\\share\\exp\nLine 4: file=/data/exp and /scratch/run1\nLine 5: https://zenodo.org/data/123"
            .into();
    proj.authors = vec!["Dr. Jane Doe".into()];
    proj.tags = vec!["public".into(), "unpublished-batch".into()];
    proj.created_utc = "2026-12-01T10:00:00Z".into();
    proj.updated_utc = "2026-12-02T10:00:00Z".into();
    proj.private_notes = Some("ULTRA_PRIVATE_NOTE_TOKEN".into());
    proj.small_molecule = Some(json!({
        "/Users/Jane Doe/secret_key": "value_under_key",
        "private_notes": "hidden_mol_note",
        "secret_compound": "hidden_secret_compound",
        "path_field": "file=\\\\host\\share\\raw.dx",
        "home_field": "~/secret/mol.sdf",
        "smiles": "CCO"
    }));
    proj.spectra.push(SpectrumAsset {
        id: "private_run_1".into(),
        title: "Confidential Title /Users/Jane Doe/foo".into(),
        experiment: "1H_1D".into(),
        dims: vec![16],
        sha256: "deadbeef".into(),
        storage: AssetStorage::RegenerateFromRecipe {
            recipe: RegenerateRecipe {
                kind: "analytical".into(),
                source_ref: Some("/data/exp/private_run".into()),
                params: json!({
                    "/Users/Jane Doe/param_key": "val",
                    "private_token": "MUST_NOT_LEAK",
                    "dir": "/scratch/run1/sub"
                }),
            },
        },
        storage_override: None,
        codec_override: None,
        notes: Some("SPECTRUM_PRIVATE_NOTE".into()),
        inline_data: None,
    });
    proj.provenance.push(ProvenanceEvent {
        timestamp_utc: "2026-12-02T10:00:00Z".into(),
        actor: Some("Dr. Jane Doe".into()),
        action: "import by jdoe@labhost.local host=labbox user=jdoe from /Users/Jane Doe/foo"
            .into(),
        input_sha256: vec![],
        output_sha256: None,
        tool_version: "0.20.1".into(),
        note: Some("PROVENANCE_PRIVATE_NOTE".into()),
    });
    proj.sync_manifest();

    // 1. Direct sanitize_for_sharing(SanitizeOptions::default()).
    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    assert!(
        clean.description.contains('\n'),
        "must preserve LF newlines"
    );
    assert!(
        clean.description.contains("\r\n"),
        "must preserve CRLF newlines"
    );
    assert!(
        clean.description.contains("https://zenodo.org/data/123"),
        "must preserve public https URL"
    );
    let clean_json = serde_json::to_string(&clean).expect("serialize sanitized");
    for forbidden in [
        "Top Secret Compound X",
        "SecretProteinName",
        "Dr. Jane Doe",
        "ULTRA_PRIVATE_NOTE_TOKEN",
        "SPECTRUM_PRIVATE_NOTE",
        "PROVENANCE_PRIVATE_NOTE",
        "hidden_mol_note",
        "hidden_secret_compound",
        "MUST_NOT_LEAK",
        "unpublished-batch",
        "private_run_1",
        "Confidential Title",
        "/Users/Jane Doe",
        "Jane Doe",
        "/home/Jane",
        "C:\\Users\\",
        "~/secret",
        "\\\\host\\share",
        "/data/exp",
        "/scratch/run1",
        "secret_key",
        "param_key",
        "jdoe@labhost.local",
        "labbox",
        "user=jdoe",
    ] {
        assert!(
            !clean_json.contains(forbidden),
            "sanitized output leaked {forbidden:?}:\n{clean_json}"
        );
    }

    // 2. encode_share_fragment MUST auto-sanitize AND omit redundant `manifest`.
    let encoded = encode_share_fragment(&proj).expect("encode share fragment");
    let compressed = base64url_decode(encoded.fragment.strip_prefix("#p=v1:").expect("prefix"))
        .expect("b64 decode");
    let mut dec = DeflateDecoder::new(&compressed[..]);
    let mut frag_json_bytes = Vec::new();
    dec.read_to_end(&mut frag_json_bytes).expect("inflate");
    let frag_json_str = String::from_utf8(frag_json_bytes).expect("utf8");
    let frag_val: serde_json::Value = serde_json::from_str(&frag_json_str).expect("json");
    assert!(
        frag_val.get("manifest").is_none(),
        "share fragment must omit redundant manifest field"
    );
    for forbidden in [
        "Top Secret Compound X",
        "Dr. Jane Doe",
        "ULTRA_PRIVATE_NOTE_TOKEN",
        "/Users/Jane Doe",
        "~/secret",
        "\\\\host\\share",
        "/data/exp",
        "secret_key",
        "hidden_mol_note",
    ] {
        assert!(
            !frag_json_str.contains(forbidden),
            "share fragment leaked {forbidden:?}"
        );
    }
    let decoded = decode_share_fragment(&encoded.fragment).expect("decode fragment");
    assert_eq!(decoded.manifest.spectra_count, 1);

    // 3. Size comparison vs legacy double-manifest JSON on a multi-spectrum starter.
    let starter = load_builtin_starting_point("dynamics-t1-t2-hetnoe").expect("starter");
    let starter_frag = encode_share_fragment(&starter).expect("encode starter");
    let starter_comp =
        base64url_decode(starter_frag.fragment.strip_prefix("#p=v1:").unwrap()).unwrap();
    let mut sdec = DeflateDecoder::new(&starter_comp[..]);
    let mut compact_json = Vec::new();
    sdec.read_to_end(&mut compact_json).unwrap();
    let sanitized_starter = starter.sanitize_for_sharing(SanitizeOptions::default());
    let legacy_json = serde_json::to_vec(&sanitized_starter).expect("legacy json");
    let manifest_json = serde_json::to_vec(&sanitized_starter.manifest).expect("manifest json");
    assert!(
        legacy_json.len() - compact_json.len() >= manifest_json.len(),
        "compact share JSON must drop the entire redundant manifest (compact={} B, legacy={} B, manifest={} B)",
        compact_json.len(),
        legacy_json.len(),
        manifest_json.len()
    );
    assert!(
        compact_json.len() * 10 < legacy_json.len() * 7,
        "expected significantly smaller JSON without double manifest (compact={} B vs legacy={} B)",
        compact_json.len(),
        legacy_json.len()
    );
    // Legacy fragment WITH redundant manifest still decodes cleanly!
    let mut legacy_enc = DeflateEncoder::new(Vec::new(), Compression::best());
    legacy_enc.write_all(&legacy_json).unwrap();
    let legacy_frag = format!("#p=v1:{}", base64url_encode(&legacy_enc.finish().unwrap()));
    let legacy_dec = decode_share_fragment(&legacy_frag).expect("decode legacy fragment");
    assert_eq!(legacy_dec.spectra.len(), 5);
}

#[test]
fn m4_relink_rejects_traversal_absolute_drive_and_symlink_escape() {
    let tmp = temp_test_dir("m4_relink");
    let search_dir = tmp.join("search");
    let outside_dir = tmp.join("outside");
    fs::create_dir_all(&search_dir).expect("mkdir search");
    fs::create_dir_all(&outside_dir).expect("mkdir outside");

    // Multi-chunk (> 128 KiB) file verifies streaming SHA-256 parity with `sha256_hex`.
    let big_bytes: Vec<u8> = (0..150_000usize)
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    let big_sha = sha256_hex(&big_bytes);
    fs::write(search_dir.join("big.bin"), &big_bytes).expect("write big");

    let secret_bytes = b"outside-secret-payload";
    let secret_sha = sha256_hex(secret_bytes);
    let outside_file = outside_dir.join("secret.bin");
    fs::write(&outside_file, secret_bytes).expect("write outside");

    let hosts_sha = fs::read("/etc/hosts")
        .map(|b| sha256_hex(&b))
        .unwrap_or_else(|_| "aa".repeat(32));
    // Even if a matching basename `hosts` exists inside search_dir, `/etc/hosts` and `../../../etc/hosts` MUST be rejected.
    if let Ok(hosts_bytes) = fs::read("/etc/hosts") {
        let _ = fs::write(search_dir.join("hosts"), &hosts_bytes);
    }

    let mut proj = FerricProject::new("m4", "M4 Relink", WorkbenchSessionState::default());
    let mk_linked = |id: &str, rel: &str, sha: &str| SpectrumAsset {
        id: id.into(),
        title: id.into(),
        experiment: "1H".into(),
        dims: vec![1],
        sha256: sha.into(),
        storage: AssetStorage::Linked {
            relative_path: rel.into(),
            original_path_hint: Some("/etc/hosts".into()),
            expected_sha256: sha.into(),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    };
    proj.spectra
        .push(mk_linked("abs_hosts", "/etc/hosts", &hosts_sha));
    proj.spectra
        .push(mk_linked("trav_hosts", "../../../etc/hosts", &hosts_sha));
    proj.spectra
        .push(mk_linked("drive_path", "C:\\Windows\\win.ini", &secret_sha));
    proj.spectra.push(mk_linked("ok_big", "big.bin", &big_sha));

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside_file, search_dir.join("escape.bin"))
            .expect("create symlink");
        proj.spectra
            .push(mk_linked("sym_escape", "escape.bin", &secret_sha));
    }

    let report = relink_missing_spectra(&mut proj, std::slice::from_ref(&search_dir));
    assert_eq!(report.relinked.len(), 1);
    assert_eq!(report.relinked[0].spectrum_id, "ok_big");
    assert!(report.missing.contains(&"abs_hosts".to_string()));
    assert!(report.missing.contains(&"trav_hosts".to_string()));
    assert!(report.missing.contains(&"drive_path".to_string()));
    #[cfg(unix)]
    assert!(report.missing.contains(&"sym_escape".to_string()));
    assert!(report.hash_mismatches.is_empty());

    // Never persist absolute host path in original_path_hint.
    let ok_spec = proj.spectra.iter().find(|s| s.id == "ok_big").unwrap();
    match &ok_spec.storage {
        AssetStorage::Linked {
            relative_path,
            original_path_hint,
            ..
        } => {
            assert_eq!(relative_path, "big.bin");
            assert_eq!(original_path_hint.as_deref(), Some("big.bin"));
            assert!(!original_path_hint
                .as_deref()
                .unwrap()
                .contains(&tmp.to_string_lossy().to_string()));
        }
        other => panic!("expected Linked storage, got {other:?}"),
    }

    let _ = fs::remove_dir_all(&tmp);
}

fn minimal_manifest_and_session() -> (Vec<u8>, Vec<u8>) {
    let proj = FerricProject::new("n1", "N1 Test", WorkbenchSessionState::default());
    let manifest_json = serde_json::to_vec(&proj.manifest).expect("manifest json");
    let session_json = serde_json::to_vec(&proj.session).expect("session json");
    (manifest_json, session_json)
}

#[test]
fn n1_molecule_json_entry_cap_node_bomb_depth_bomb_and_string_cap() {
    assert_eq!(DEFAULT_MAX_JSON_ENTRY_BYTES, 8 * 1024 * 1024);
    assert_eq!(DEFAULT_MAX_JSON_NODES, 250_000);
    assert_eq!(DEFAULT_MAX_JSON_DEPTH, 64);
    assert_eq!(DEFAULT_MAX_JSON_STRING_BYTES, 2 * 1024 * 1024);

    let (manifest_json, session_json) = minimal_manifest_and_session();

    // (a) Crafted molecule.json inflating beyond 8 MiB of small objects (Deflate ratio < 100x so it hits the 8 MiB cap).
    let mut big_mol = Vec::with_capacity(DEFAULT_MAX_JSON_ENTRY_BYTES + 128 * 1024);
    big_mol.push(b'[');
    let mut rng: u64 = 0xfeed_face_cafe_beef;
    let mut idx = 0u64;
    while big_mol.len() < DEFAULT_MAX_JSON_ENTRY_BYTES + 64 * 1024 {
        if idx > 0 {
            big_mol.push(b',');
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let tok = format!(r#"{{"k":{:x}}}"#, rng & 0xffff_ffff);
        big_mol.extend_from_slice(tok.as_bytes());
        idx += 1;
    }
    big_mol.push(b']');
    let big_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 8, &big_mol, None, None),
    ]);
    assert!(matches!(
        load_project_bytes(&big_zip),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, limit, .. }))
            if name == "molecule.json" && limit == DEFAULT_MAX_JSON_ENTRY_BYTES as u64
    ));
    assert!(matches!(
        inspect_project_bytes(&big_zip),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, limit, .. }))
            if name == "molecule.json" && limit == DEFAULT_MAX_JSON_ENTRY_BYTES as u64
    ));

    // (a2) Forged smaller declared uncompressed size on molecule.json caught during bounded inflate.
    let forged_mol_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 8, &big_mol, None, Some(1024)),
    ]);
    assert!(matches!(
        load_project_bytes(&forged_mol_zip),
        Err(ProjectError::Archive(ArchiveError::SizeMismatch { .. }))
            | Err(ProjectError::Archive(ArchiveError::CompressionBomb { .. }))
            | Err(ProjectError::Archive(ArchiveError::EntryTooLarge { .. }))
    ));

    // (a3) provenance.json > 8 MiB also rejected by both inspect and load.
    let prov_big = vec![b' '; DEFAULT_MAX_JSON_ENTRY_BYTES + 16];
    let prov_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("provenance.json", 0, &prov_big, None, None),
    ]);
    assert!(matches!(
        inspect_project_bytes(&prov_zip),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, .. }))
            if name == "provenance.json"
    ));
    assert!(matches!(
        load_project_bytes(&prov_zip),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, .. }))
            if name == "provenance.json"
    ));

    // (b) < 8 MiB JSON node bomb (> 250,000 tiny objects).
    let mut node_bomb = String::with_capacity(260_000 * 3 + 2);
    node_bomb.push('[');
    for i in 0..255_000 {
        if i > 0 {
            node_bomb.push(',');
        }
        node_bomb.push_str("{}");
    }
    node_bomb.push(']');
    assert!(node_bomb.len() < DEFAULT_MAX_JSON_ENTRY_BYTES);
    let node_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 0, node_bomb.as_bytes(), None, None),
    ]);
    match load_project_bytes(&node_zip) {
        Err(ProjectError::Json(msg)) => assert!(msg.contains("node count"), "got: {msg}"),
        other => panic!("expected node count JSON error, got {other:?}"),
    }

    // (c) Nesting depth bomb (> 64) in molecule.json and in #p=v1: fragment and in recipe.params.
    let depth_ok = format!("{}{}", "[".repeat(64), "]".repeat(64));
    let depth_bad = format!("{}{}", "[".repeat(65), "]".repeat(65));
    assert!(parse_bounded_json_value(depth_ok.as_bytes(), JsonParseLimits::default()).is_ok());
    let depth_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 8, depth_bad.as_bytes(), None, None),
    ]);
    match load_project_bytes(&depth_zip) {
        Err(ProjectError::Json(msg)) => assert!(msg.contains("nesting depth"), "got: {msg}"),
        other => panic!("expected nesting depth JSON error, got {other:?}"),
    }

    let mut frag_enc = DeflateEncoder::new(Vec::new(), Compression::best());
    frag_enc.write_all(depth_bad.as_bytes()).expect("write");
    let depth_frag = format!("#p=v1:{}", base64url_encode(&frag_enc.finish().unwrap()));
    match decode_share_fragment(&depth_frag) {
        Err(ProjectError::Json(msg)) => assert!(msg.contains("nesting depth"), "got: {msg}"),
        other => panic!("expected share fragment depth error, got {other:?}"),
    }

    // (c2) Nesting depth bomb inside manifest.json recipe.params caught by DeserializeSeed.
    let mut bad_recipe_proj = FerricProject::new("rcp", "Rcp", WorkbenchSessionState::default());
    bad_recipe_proj.spectra.push(SpectrumAsset {
        id: "r0".into(),
        title: "R0".into(),
        experiment: "1H".into(),
        dims: vec![1],
        sha256: "abc".into(),
        storage: AssetStorage::RegenerateFromRecipe {
            recipe: RegenerateRecipe {
                kind: "syn".into(),
                source_ref: None,
                params: json!("PLACEHOLDER"),
            },
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    });
    bad_recipe_proj.sync_manifest();
    let bad_manifest = serde_json::to_string(&bad_recipe_proj.manifest)
        .unwrap()
        .replace("\"PLACEHOLDER\"", &depth_bad);
    let recipe_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, bad_manifest.as_bytes(), None, None),
        ("session.json", 8, &session_json, None, None),
    ]);
    match inspect_project_bytes(&recipe_zip) {
        Err(ProjectError::Json(msg)) => assert!(msg.contains("nesting depth"), "got: {msg}"),
        other => panic!("expected recipe.params depth error, got {other:?}"),
    }

    // (d) Single string > 2 MiB inside < 8 MiB molecule.json rejected during deserialization.
    let big_str = format!(
        r#"{{"blob":"{}"}}"#,
        "a".repeat(DEFAULT_MAX_JSON_STRING_BYTES + 1)
    );
    assert!(big_str.len() < DEFAULT_MAX_JSON_ENTRY_BYTES);
    let str_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_json, None, None),
        ("session.json", 8, &session_json, None, None),
        ("molecule.json", 0, big_str.as_bytes(), None, None),
    ]);
    match load_project_bytes(&str_zip) {
        Err(ProjectError::Json(msg)) => assert!(msg.contains("string length"), "got: {msg}"),
        other => panic!("expected string length JSON error, got {other:?}"),
    }

    // (e) Trailing garbage rejected by parse_bounded_json_value.
    assert!(parse_bounded_json_value(br#"{} trailing"#, JsonParseLimits::default()).is_err());

    // (f) Compact mode marks stripped Embedded spectra clearly in notes while remaining valid Linked metadata.
    let mut emb = FerricProject::new("cmp", "Compact Note", WorkbenchSessionState::default());
    emb.storage_mode = StorageMode::Embedded;
    emb.spectra.push(SpectrumAsset {
        id: "s0".into(),
        title: "S0".into(),
        experiment: "1H".into(),
        dims: vec![4],
        sha256: String::new(),
        storage: AssetStorage::Linked {
            relative_path: "s0.bin".into(),
            original_path_hint: None,
            expected_sha256: String::new(),
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: Some(ArrayData::F32(vec![1.0, 2.0, 3.0, 4.0])),
    });
    let emb_bytes = save_project_bytes(&emb).unwrap();
    let mut reloaded_emb = load_project_bytes(&emb_bytes).unwrap();
    reloaded_emb.storage_mode = StorageMode::Compact;
    let compact_bytes = save_project_bytes(&reloaded_emb).unwrap();
    let compact_loaded = load_project_bytes(&compact_bytes).unwrap();
    assert!(matches!(
        compact_loaded.spectra[0].storage,
        AssetStorage::Linked { .. }
    ));
    assert!(compact_loaded.spectra[0]
        .notes
        .as_deref()
        .is_some_and(|n| n.contains("stripped in compact mode")));
}

#[test]
fn n4_share_link_secret_key_denylist_allowlist_and_title_mode() {
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    let mut proj = FerricProject::new(
        "n4-id",
        "Aspirin Benchmark Title",
        WorkbenchSessionState::default(),
    );
    proj.authors = vec!["Dr. Jane Doe".into()];
    proj.created_utc = "2026-12-01T10:00:00Z".into();
    proj.private_notes = Some("SECRET_TOP_LEVEL_NOTE".into());
    proj.description = "Path /Users/alice/secret/sample.fid".into();
    proj.small_molecule = Some(json!({
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "hotkey": "Ctrl+S",
        "layout_key": "grid_2x2",
        "cache_key": "v1_aspirin",
        "sort_key": "ppm_desc",
        "color_key": "teal",
        "api_key": "sk-LEAK-API-KEY",
        "token": "tok-LEAK-TOKEN",
        "password": "pw-LEAK-PASSWORD",
        "access_key": "AKIA-LEAK-ACCESS",
        "auth_header": "Bearer LEAK-AUTH-HDR",
        "credential_id": "cred-LEAK-ID",
        "Authorization": "Basic LEAK-BASIC",
        "bearer_val": "LEAK-BEARER",
        "cookie_jar": "LEAK-COOKIE",
        "jwt": "eyJ-LEAK-JWT",
        "oauth": "LEAK-OAUTH",
        "session_id": "LEAK-SID-1",
        "sessionid": "LEAK-SID-2",
        "private_notes": "LEAK-MOL-PRIV",
        "secret_meta": "LEAK-SECRET-META",
        "confidential_batch": "LEAK-CONF-BATCH"
    }));
    proj.sync_manifest();

    for strip_title in [true, false] {
        let enc = encode_share_fragment_with_title_mode(&proj, strip_title)
            .expect("encode share fragment");
        let comp = base64url_decode(enc.fragment.strip_prefix("#p=v1:").unwrap()).unwrap();
        let mut raw_str = String::new();
        DeflateDecoder::new(&comp[..])
            .read_to_string(&mut raw_str)
            .unwrap();

        for forbidden in [
            "Dr. Jane Doe",
            "2026-12-01T10:00:00Z",
            "SECRET_TOP_LEVEL_NOTE",
            "/Users/alice/secret",
            "sk-LEAK-API-KEY",
            "tok-LEAK-TOKEN",
            "pw-LEAK-PASSWORD",
            "AKIA-LEAK-ACCESS",
            "LEAK-AUTH-HDR",
            "cred-LEAK-ID",
            "LEAK-BASIC",
            "LEAK-BEARER",
            "LEAK-COOKIE",
            "eyJ-LEAK-JWT",
            "LEAK-OAUTH",
            "LEAK-SID-1",
            "LEAK-SID-2",
            "LEAK-MOL-PRIV",
            "LEAK-SECRET-META",
            "LEAK-CONF-BATCH",
            "api_key",
            "access_key",
            "auth_header",
            "credential_id",
            "Authorization",
            "private_notes",
        ] {
            assert!(
                !raw_str.contains(forbidden),
                "share link (strip_title={strip_title}) leaked {forbidden:?}: {raw_str}"
            );
        }
        let decoded = decode_share_fragment(&enc.fragment).expect("decode fragment");
        let mol = decoded.small_molecule.expect("small_molecule preserved");
        assert_eq!(mol["smiles"], "CC(=O)Oc1ccccc1C(=O)O");
        assert_eq!(mol["inchi_key"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N");
        assert_eq!(mol["inchikey"], "BSYNRYMUTXBXSQ-UHFFFAOYSA-N");
        assert_eq!(mol["hotkey"], "Ctrl+S");
        assert_eq!(mol["layout_key"], "grid_2x2");
        assert_eq!(mol["cache_key"], "v1_aspirin");
        assert_eq!(mol["sort_key"], "ppm_desc");
        assert_eq!(mol["color_key"], "teal");
        if strip_title {
            assert_eq!(decoded.title, "[redacted-title]");
            assert_eq!(decoded.project_id, "sanitized-project");
        } else {
            assert_eq!(decoded.title, "Aspirin Benchmark Title");
            assert_eq!(decoded.project_id, "n4-id");
        }
    }

    // Default `encode_share_fragment` keeps `strip_title = true`.
    let default_enc = encode_share_fragment(&proj).unwrap();
    let default_dec = decode_share_fragment(&default_enc.fragment).unwrap();
    assert_eq!(default_dec.title, "[redacted-title]");
}

#[test]
fn test_n1b_manifest_recipe_params_shared_node_budget() {
    use nmr_core::archive_io::{ZipWriter, FERRIC_PROJECT_MIME};
    use nmr_core::project::{
        inspect_project_bytes, load_builtin_starting_point, load_project_bytes,
    };

    let mut base = load_builtin_starting_point("dynamics-t1-t2-hetnoe").unwrap();
    let r0 = base
        .spectra
        .iter()
        .find(|s| {
            matches!(
                s.storage,
                nmr_core::project::AssetStorage::RegenerateFromRecipe { .. }
            )
        })
        .unwrap()
        .clone();
    // 12 recipes x 82,000 one-key objects (each ~246k nodes < 250k individually; combined > 2.9M).
    // Use deterministic pseudo-random keys/digits so deflate ratio stays well below the 100x bomb cap.
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut recipes = Vec::with_capacity(12);
    for i in 0..12 {
        let mut s = r0.clone();
        s.id = format!("x{i}");
        let mut one_key_arr = String::with_capacity(82_000 * 8 + 2);
        one_key_arr.push('[');
        for j in 0..82_000usize {
            if j > 0 {
                one_key_arr.push(',');
            }
            let r = next_u64();
            let k = (b'a' + (r % 26) as u8) as char;
            let d = (r >> 8) % 10;
            one_key_arr.push_str(&format!(r#"{{"{k}":{d}}}"#));
        }
        one_key_arr.push(']');
        let arr_val: serde_json::Value = serde_json::from_str(&one_key_arr).unwrap();
        if let nmr_core::project::AssetStorage::RegenerateFromRecipe { ref mut recipe } = s.storage
        {
            recipe.params = json!({ "a": arr_val });
        }
        recipes.push(s);
    }
    base.spectra = recipes;
    base.sync_manifest();

    let manifest_bytes = serde_json::to_vec(&base.manifest).unwrap();
    let session_bytes = serde_json::to_vec(&base.session).unwrap();
    assert!(
        manifest_bytes.len() < 8 * 1024 * 1024,
        "manifest must be under 8 MiB entry cap (was {} B)",
        manifest_bytes.len()
    );

    let mut zw = ZipWriter::new();
    zw.add_stored("mimetype", FERRIC_PROJECT_MIME.as_bytes())
        .unwrap();
    zw.add_deflated("manifest.json", &manifest_bytes, 6)
        .unwrap();
    zw.add_deflated("session.json", &session_bytes, 6).unwrap();
    let zip_bytes = zw.finish().unwrap();

    let err_inspect = inspect_project_bytes(&zip_bytes).unwrap_err().to_string();
    assert!(
        err_inspect.contains("JSON node count exceeds limit"),
        "expected shared node budget rejection on inspect, got: {err_inspect}"
    );
    let err_load = load_project_bytes(&zip_bytes).unwrap_err().to_string();
    assert!(
        err_load.contains("JSON node count exceeds limit"),
        "expected shared node budget rejection on load, got: {err_load}"
    );
}

#[test]
fn test_n1b_cross_entry_shared_json_node_budget() {
    use nmr_core::archive_io::{ZipWriter, FERRIC_PROJECT_MIME};
    use nmr_core::project::{inspect_project_bytes, load_project_bytes};

    // Put ~140k nodes in manifest.json and ~140k nodes in molecule.json:
    // each is well under 250k alone, so inspect passes, while load rejects combined > 250k.
    let mut base = FerricProject::new("n1b-cross", "Cross", WorkbenchSessionState::default());
    let mut half_arr = Vec::with_capacity(46_000);
    for i in 0..46_000usize {
        half_arr.push(json!({ "k": i % 10 }));
    }
    base.spectra.push(SpectrumAsset {
        id: "r0".into(),
        title: "R0".into(),
        experiment: "T1_15N".into(),
        dims: vec![16],
        sha256: "0".repeat(64),
        storage: AssetStorage::RegenerateFromRecipe {
            recipe: RegenerateRecipe {
                kind: "relaxation_series".into(),
                source_ref: None,
                params: json!({ "a": half_arr }),
            },
        },
        storage_override: None,
        codec_override: None,
        notes: None,
        inline_data: None,
    });
    base.sync_manifest();

    let manifest_bytes = serde_json::to_vec(&base.manifest).unwrap();
    let session_bytes = serde_json::to_vec(&base.session).unwrap();
    let mol_bytes = serde_json::to_vec(&json!({ "a": half_arr })).unwrap();

    let mut zw = ZipWriter::new();
    zw.add_stored("mimetype", FERRIC_PROJECT_MIME.as_bytes())
        .unwrap();
    zw.add_stored("manifest.json", &manifest_bytes).unwrap();
    zw.add_stored("session.json", &session_bytes).unwrap();
    zw.add_stored("molecule.json", &mol_bytes).unwrap();
    let zip_bytes = zw.finish().unwrap();

    assert!(inspect_project_bytes(&zip_bytes).is_ok());
    let err_load = load_project_bytes(&zip_bytes).unwrap_err().to_string();
    assert!(
        err_load.contains("JSON node count exceeds limit"),
        "expected cross-entry shared node budget rejection, got: {err_load}"
    );
}

#[test]
fn test_n4b_token_boundary_secret_key_scrubbing() {
    let mut proj = FerricProject::new("n4b", "N4b", WorkbenchSessionState::default());
    proj.small_molecule = Some(json!({
        "smiles": "CCO",
        "pwd": "LEAK_PWD",
        "db_pwd": "LEAK_DB_PWD",
        "client_secret": "LEAK_CLIENT_SECRET",
        "clientSecret": "LEAK_CLIENT_SECRET_CAMEL",
        "api_key": "LEAK_API_KEY",
        "accessToken": "LEAK_ACCESS_TOKEN",
        "keywords": ["ethanol", "nmr"],
        "monkey": "patch-value",
        "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "inchi_key": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "hotkey": "Cmd+S",
        "layout_key": "compact",
        "cache_key": "v2",
        "sort_key": "shift",
        "color_key": "blue",
        "note": "keep me"
    }));
    proj.sync_manifest();

    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    let raw = serde_json::to_string(&clean).unwrap();
    for secret in [
        "LEAK_PWD",
        "LEAK_DB_PWD",
        "LEAK_CLIENT_SECRET",
        "LEAK_CLIENT_SECRET_CAMEL",
        "LEAK_API_KEY",
        "LEAK_ACCESS_TOKEN",
    ] {
        assert!(!raw.contains(secret), "secret {secret} leaked: {raw}");
    }
    let mol = clean.small_molecule.expect("small_molecule kept");
    assert_eq!(mol["keywords"], json!(["ethanol", "nmr"]));
    assert_eq!(mol["monkey"], "patch-value");
    assert_eq!(mol["inchikey"], "LFQSCWFLJHTTHZ-UHFFFAOYSA-N");
    assert_eq!(mol["inchi_key"], "LFQSCWFLJHTTHZ-UHFFFAOYSA-N");
    assert_eq!(mol["hotkey"], "Cmd+S");
    assert_eq!(mol["layout_key"], "compact");
    assert_eq!(mol["cache_key"], "v2");
    assert_eq!(mol["sort_key"], "shift");
    assert_eq!(mol["color_key"], "blue");
    assert_eq!(mol["note"], "keep me");
}

#[test]
fn test_n3b_small_mol_starters_use_c13_larmor_frequency() {
    use nmr_core::octet_assign::c13_frequency_mhz;
    use nmr_core::project::load_builtin_starting_point;

    for (id, expected_h1) in [
        ("small-mol-ethyl-2-acetoxybenzoate", 600.13),
        ("small-mol-aspirin-1h-13c", 400.0),
        ("small-mol-ibuprofen-chiral", 400.0),
    ] {
        let proj = load_builtin_starting_point(id).unwrap();
        let spec_13c = proj
            .spectra
            .iter()
            .find(|s| s.id == "spec_13c")
            .expect("spec_13c asset");
        let AssetStorage::RegenerateFromRecipe { ref recipe } = spec_13c.storage else {
            panic!("expected recipe storage for spec_13c");
        };
        let got = recipe.params["field_mhz"].as_f64().unwrap();
        let expected_c13 = c13_frequency_mhz(expected_h1);
        assert!(
            (got - expected_c13).abs() < 1e-6,
            "{id}: expected 13C field {expected_c13:.4} MHz, got {got:.4} MHz"
        );
        assert_eq!(recipe.params["nucleus"], "13C");
        assert!(
            (recipe.params["h1_field_mhz"].as_f64().unwrap() - expected_h1).abs() < 1e-9,
            "{id}: expected h1_field_mhz={expected_h1}"
        );
    }
}

#[test]
fn test_b2_r5_secret_key_scrubbing_and_allowlist() {
    let mut proj = FerricProject::new("b2-r5", "B2 R5", WorkbenchSessionState::default());
    proj.small_molecule = Some(json!({
        "smiles": "CCO",
        // All 21 keys that must be scrubbed:
        "pwd": "LEAK_01",
        "client_secret": "LEAK_02",
        "clientSecret": "LEAK_03",
        "clientsecret": "LEAK_04",
        "accesstoken": "LEAK_05",
        "authtoken": "LEAK_06",
        "refreshtoken": "LEAK_07",
        "tokens": "LEAK_08",
        "api_keys": "LEAK_09",
        "apiKeys": "LEAK_10",
        "secrets": "LEAK_11",
        "passwords": "LEAK_12",
        "passcode": "LEAK_13",
        "pass": "LEAK_14",
        "db_pass": "LEAK_15",
        "userpass": "LEAK_16",
        "userpassword": "LEAK_17",
        "privatekey": "LEAK_18",
        "secretkey": "LEAK_19",
        "encryptionkey": "LEAK_20",
        "sshkey": "LEAK_21",
        // All 5 keys from R4 repro that must be kept + extra benign keys:
        "keywords": ["ethanol", "nmr"],
        "monkey": "patch-value",
        "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "inchi_key": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "InChIKey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "bypass": true,
        "compass": "north",
        "lowpass": 500,
        "bandpass": [100, 1000],
        "hotkey": "Cmd+S",
        "layout_key": "compact",
        "cache_key": "v2",
        "sort_key": "shift",
        "color_key": "blue",
    }));
    proj.sync_manifest();

    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    let raw = serde_json::to_string(&clean).unwrap();
    for idx in 1..=21 {
        let sentinel = format!("LEAK_{idx:02}");
        assert!(
            !raw.contains(&sentinel),
            "secret sentinel {sentinel} leaked in sanitized JSON: {raw}"
        );
    }

    let mol = clean.small_molecule.expect("small_molecule preserved");
    assert_eq!(mol["keywords"], json!(["ethanol", "nmr"]));
    assert_eq!(mol["monkey"], "patch-value");
    assert_eq!(mol["inchikey"], "LFQSCWFLJHTTHZ-UHFFFAOYSA-N");
    assert_eq!(mol["inchi_key"], "LFQSCWFLJHTTHZ-UHFFFAOYSA-N");
    assert_eq!(mol["InChIKey"], "LFQSCWFLJHTTHZ-UHFFFAOYSA-N");
    assert_eq!(mol["bypass"], true);
    assert_eq!(mol["compass"], "north");
    assert_eq!(mol["lowpass"], 500);
    assert_eq!(mol["bandpass"], json!([100, 1000]));
    assert_eq!(mol["hotkey"], "Cmd+S");
    assert_eq!(mol["layout_key"], "compact");
    assert_eq!(mol["cache_key"], "v2");
    assert_eq!(mol["sort_key"], "shift");
    assert_eq!(mol["color_key"], "blue");
}

#[test]
fn test_b1_60k_peak_session_roundtrip_and_save_limits() {
    use nmr_core::archive_io::{ZipArchive, DEFAULT_MAX_JSON_ENTRY_BYTES};
    use nmr_core::peaks::Peak;
    use nmr_core::project::DEFAULT_MAX_SESSION_JSON_BYTES;
    use nmr_core::session::MAX_SESSION_PEAKS;

    // 1. 60,000 realistic triple-resonance peaks must save and reload cleanly.
    let mut session = WorkbenchSessionState::new("HugePeakList", vec!["ALA".into()]);
    session.peaks = (0..60_000usize)
        .map(|i| Peak {
            exp: "HNCACB".to_string(),
            h: 7.0 + (i as f64) * 0.000123456789,
            n: 110.0 + (i as f64) * 0.00123456789,
            c: Some(45.0 + (i as f64) * 0.0023456789),
            sign: if i % 2 == 0 { 1 } else { -1 },
            height: Some(10000.0 + (i as f64) * 1.37),
            volume: Some(50000.0 + (i as f64) * 2.71),
            h2: Some(4.1 + (i as f64) * 0.0000123),
        })
        .collect();
    let session_json_len = serde_json::to_vec(&session).unwrap().len();
    assert!(
        session_json_len <= DEFAULT_MAX_SESSION_JSON_BYTES,
        "60k peak session.json ({session_json_len} B) exceeds DEFAULT_MAX_SESSION_JSON_BYTES ({DEFAULT_MAX_SESSION_JSON_BYTES} B)"
    );
    let proj = FerricProject::new("b1-60k", "60k Peaks", session);
    let zip_bytes = save_project_bytes(&proj).expect("60k peak session must save");
    let archive = ZipArchive::open(&zip_bytes).expect("open saved archive");
    let session_meta = archive.entry_meta("session.json").expect("session.json");
    assert_eq!(session_meta.uncompressed_size as usize, session_json_len);
    println!(
        "B1_60K_SESSION_JSON_BYTES={session_json_len} (exceeds_8mib={})",
        session_json_len > DEFAULT_MAX_JSON_ENTRY_BYTES
    );

    let loaded = load_project_bytes(&zip_bytes).expect("60k peak session must reload");
    assert_eq!(loaded.session.peaks.len(), 60_000);
    assert_eq!(loaded.session.peaks[59_999], proj.session.peaks[59_999]);

    // 2. Over-250k-node small_molecule must fail at save_project_bytes.
    let mut node_proj = FerricProject::new("b1-nodes", "Nodes", WorkbenchSessionState::default());
    let mut arr = Vec::with_capacity(255_000);
    for _ in 0..255_000 {
        arr.push(json!({}));
    }
    node_proj.small_molecule = Some(serde_json::Value::Array(arr));
    match save_project_bytes(&node_proj) {
        Err(ProjectError::Json(msg)) => assert!(
            msg.contains("node count"),
            "expected node count error on save, got: {msg}"
        ),
        other => panic!("expected ProjectError::Json node count on save, got: {other:?}"),
    }

    // 3. Over-8-MiB small_molecule JSON must fail at save_project_bytes.
    let mut big_proj = FerricProject::new("b1-bigmol", "BigMol", WorkbenchSessionState::default());
    let chunk = "x".repeat(1_000_000);
    big_proj.small_molecule = Some(json!({
        "c0": chunk, "c1": chunk, "c2": chunk, "c3": chunk,
        "c4": chunk, "c5": chunk, "c6": chunk, "c7": chunk,
        "c8": chunk,
    }));
    assert!(matches!(
        save_project_bytes(&big_proj),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, limit, .. }))
            if name == "molecule.json" && limit == DEFAULT_MAX_JSON_ENTRY_BYTES as u64
    ));

    // 4. Over-MAX_SESSION_PEAKS must fail at save_project_bytes via validate_invariants.
    let mut over_peaks_session = WorkbenchSessionState::new("TooManyPeaks", vec!["ALA".into()]);
    over_peaks_session.peaks = vec![Peak::hsqc(8.0, 120.0); MAX_SESSION_PEAKS + 1];
    let over_peaks_proj = FerricProject::new("b1-overpeaks", "TooMany", over_peaks_session);
    assert!(matches!(
        save_project_bytes(&over_peaks_proj),
        Err(ProjectError::InvalidSession(ref msg)) if msg.contains("peaks length")
    ));

    // 5. Over-DEFAULT_MAX_SESSION_JSON_BYTES session.json must fail at load_project_bytes.
    let small_proj = FerricProject::new("b1-bigsess", "BigSess", WorkbenchSessionState::default());
    let manifest_bytes = serde_json::to_vec(&small_proj.manifest).unwrap();
    let oversession = vec![b' '; DEFAULT_MAX_SESSION_JSON_BYTES + 16];
    let oversession_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_bytes, None, None),
        ("session.json", 0, &oversession, None, None),
    ]);
    assert!(matches!(
        load_project_bytes(&oversession_zip),
        Err(ProjectError::Archive(ArchiveError::EntryTooLarge { ref name, limit, .. }))
            if name == "session.json" && limit == DEFAULT_MAX_SESSION_JSON_BYTES as u64
    ));
}

#[test]
fn test_c1_compressible_traces_roundtrip_bit_exact() {
    let assert_trace_roundtrip = |id: &str, vals: Vec<f64>| {
        let mut proj = FerricProject::new(id, id, WorkbenchSessionState::default());
        proj.storage_mode = StorageMode::Embedded;
        let asset = SpectrumAsset {
            id: id.to_string(),
            title: id.to_string(),
            experiment: "1D_1H".to_string(),
            dims: vec![vals.len()],
            sha256: String::new(),
            storage: AssetStorage::Embedded {
                archive_path: String::new(),
                codec: ArrayCodec::ShuffleDeltaDeflateF64,
                dims: vec![vals.len()],
                byte_len: (vals.len() * 8) as u64,
            },
            storage_override: None,
            codec_override: Some(ArrayCodec::ShuffleDeltaDeflateF64),
            notes: None,
            inline_data: Some(ArrayData::F64(vals.clone())),
        };
        proj.spectra.push(asset);
        proj.sync_manifest();

        let bytes = save_project_bytes(&proj).unwrap_or_else(|e| panic!("{id}: save failed: {e}"));
        let loaded =
            load_project_bytes(&bytes).unwrap_or_else(|e| panic!("{id}: load failed: {e}"));
        let loaded_spec = loaded.spectra.first().expect("loaded spectrum");
        let Some(ArrayData::F64(ref round)) = loaded_spec.inline_data else {
            panic!("{id}: expected F64 inline_data");
        };
        assert_eq!(round.len(), vals.len(), "{id}: length mismatch");
        for (i, (&a, &b)) in vals.iter().zip(round.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{id}: bit mismatch at index {i}: {a} vs {b}"
            );
        }
    };

    // 1. All-zero 65,536-pt trace.
    assert_trace_roundtrip("zero_64k", vec![0.0; 65_536]);

    // 2. One-peak zero-filled 262,144-pt trace.
    let mut one_peak = vec![0.0; 262_144];
    one_peak[131_072] = 1234.5678;
    assert_trace_roundtrip("one_peak_256k", one_peak);

    // 3. Constant 1,048,576-pt trace.
    assert_trace_roundtrip("const_1m", vec![42.125; 1_048_576]);

    // 4. Noise-free 3-Gaussian 65,536-pt trace.
    let mut gauss = vec![0.0; 65_536];
    for (i, slot) in gauss.iter_mut().enumerate() {
        let x = i as f64;
        let g = |mu: f64, sig: f64, amp: f64| amp * (-0.5 * ((x - mu) / sig).powi(2)).exp();
        *slot = g(12_000.0, 24.0, 1.0) + g(32_768.0, 36.0, 0.75) + g(51_000.0, 18.0, 0.5);
    }
    assert_trace_roundtrip("gauss3_64k", gauss);
}

#[test]
fn test_c1_load_warnings_cap_rejected() {
    use nmr_core::session::{MAX_SESSION_LOAD_WARNINGS, MAX_SESSION_LOAD_WARNINGS_BYTES};

    // 1. Count cap: 1,025 entries rejected by validate_invariants, save, and load.
    let warn_session = WorkbenchSessionState {
        load_warnings: (0..=MAX_SESSION_LOAD_WARNINGS)
            .map(|i| format!("w{i}"))
            .collect(),
        ..WorkbenchSessionState::default()
    };
    assert!(warn_session.validate_invariants().is_err());

    let proj = FerricProject::new("warn-cap", "WarnCap", warn_session.clone());
    assert!(matches!(
        save_project_bytes(&proj),
        Err(ProjectError::InvalidSession(ref msg)) if msg.contains("load_warnings")
    ));

    let clean_proj = FerricProject::new("warn-zip", "WarnZip", WorkbenchSessionState::default());
    let manifest_bytes = serde_json::to_vec(&clean_proj.manifest).unwrap();
    let hostile_session_bytes = serde_json::to_vec(&warn_session).unwrap();
    let hostile_zip = build_raw_zip(&[
        ("mimetype", 0, FERRIC_PROJECT_MIME.as_bytes(), None, None),
        ("manifest.json", 8, &manifest_bytes, None, None),
        ("session.json", 8, &hostile_session_bytes, None, None),
    ]);
    assert!(matches!(
        load_project_bytes(&hostile_zip),
        Err(ProjectError::InvalidSession(ref msg)) if msg.contains("load_warnings")
    ));

    // 2. Total byte cap: fewer than 1,024 entries totaling > 256 KiB rejected cleanly.
    let big_entry = "x".repeat(4_096);
    let count = (MAX_SESSION_LOAD_WARNINGS_BYTES / big_entry.len()) + 1;
    let big_warn_session = WorkbenchSessionState {
        load_warnings: vec![big_entry; count],
        ..WorkbenchSessionState::default()
    };
    assert!(big_warn_session.load_warnings.len() <= MAX_SESSION_LOAD_WARNINGS);
    assert!(big_warn_session.validate_invariants().is_err());
}

#[test]
fn test_d3_r6_secret_key_scrubbing_and_safe_keys() {
    let mut proj = FerricProject::new("d3-r6", "D3 R6", WorkbenchSessionState::default());
    proj.small_molecule = Some(json!({
        // Must all be scrubbed:
        "PASSWORD": "LEAK_D3_01",
        "password2": "LEAK_D3_02",
        "apiKey2": "LEAK_D3_03",
        "ssh_keys": "LEAK_D3_04",
        "secret_access_key": "LEAK_D3_05",
        "bearerToken": "LEAK_D3_06",
        "authkey": "LEAK_D3_07",
        "masterkey": "LEAK_D3_08",
        "signing_key": "LEAK_D3_09",
        "idToken": "LEAK_D3_10",
        "x-api-key": "LEAK_D3_11",
        "session_ids": "LEAK_D3_12",
        "passkey": "LEAK_D3_13",
        "encryption_keys": "LEAK_D3_14",
        // Must all be kept:
        "high_pass_hz": 120.0,
        "low_pass_filter": "butterworth",
        "n_passes": 4,
        "bandpass_hz": [50, 500],
        "author_note": "measured at 298 K",
        "tokenizer": "default",
        "compass": "north",
        "keyword": "ibuprofen",
        "peak_key": "p1",
        "integral_key": "i1",
        "bypass": false,
        "turnkey": true,
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    }));
    proj.sync_manifest();

    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    let raw = serde_json::to_string(&clean).unwrap();
    for idx in 1..=14 {
        let sentinel = format!("LEAK_D3_{idx:02}");
        assert!(
            !raw.contains(&sentinel),
            "D3 secret sentinel {sentinel} leaked in sanitized JSON: {raw}"
        );
    }

    let mol = clean.small_molecule.expect("small_molecule preserved");
    assert_eq!(mol["high_pass_hz"], 120.0);
    assert_eq!(mol["low_pass_filter"], "butterworth");
    assert_eq!(mol["n_passes"], 4);
    assert_eq!(mol["bandpass_hz"], json!([50, 500]));
    assert_eq!(mol["author_note"], "measured at 298 K");
    assert_eq!(mol["tokenizer"], "default");
    assert_eq!(mol["compass"], "north");
    assert_eq!(mol["keyword"], "ibuprofen");
    assert_eq!(mol["peak_key"], "p1");
    assert_eq!(mol["integral_key"], "i1");
    assert_eq!(mol["bypass"], false);
    assert_eq!(mol["turnkey"], true);
    assert_eq!(mol["smiles"], "CC(C)Cc1ccc(C(C)C(=O)O)cc1");
}

#[test]
fn test_f2_r7_version_suffix_secret_key_scrubbing_and_safe_keys() {
    let mut proj = FerricProject::new("f2-r7", "F2 R7", WorkbenchSessionState::default());
    proj.small_molecule = Some(json!({
        // Section M keys that must all be scrubbed:
        "apikeyv2": "LEAK_F2_01",
        "api_key_v2": "LEAK_F2_02",
        "tokenv3": "LEAK_F2_03",
        "secretv1": "LEAK_F2_04",
        "pass2": "LEAK_F2_05",
        "pwd1": "LEAK_F2_06",
        "token3": "LEAK_F2_07",
        "key1": "LEAK_F2_08",
        "keys2": "LEAK_F2_09",
        "mypassword99": "LEAK_F2_10",
        "auth_key": "LEAK_F2_11",
        "MasterKey": "LEAK_F2_12",
        "x_pass_key": "LEAK_F2_13",
        "multi_pass_token": "LEAK_F2_14",
        "high_pass_password": "LEAK_F2_15",
        // Section M safe keys that must all be kept:
        "low_pass": 10,
        "highPass": 20,
        "band_pass_filter": "cheby",
        "first_pass": true,
        "allpass": "on",
        "peak_key_1": "pk1",
        "hotkey": "ctrl+s",
        "turn_key": true,
        "bypass_code": "none",
        "sha256": "deadbeef",
        "c13": 129.0,
        "h1": 7.25,
        "monkey2": "safe",
    }));
    proj.sync_manifest();

    let clean = proj.sanitize_for_sharing(SanitizeOptions::default());
    let raw = serde_json::to_string(&clean).unwrap();
    for idx in 1..=15 {
        let sentinel = format!("LEAK_F2_{idx:02}");
        assert!(
            !raw.contains(&sentinel),
            "F2 secret sentinel {sentinel} leaked in sanitized JSON: {raw}"
        );
    }

    let mol = clean.small_molecule.expect("small_molecule preserved");
    assert_eq!(mol["low_pass"], 10);
    assert_eq!(mol["highPass"], 20);
    assert_eq!(mol["band_pass_filter"], "cheby");
    assert_eq!(mol["first_pass"], true);
    assert_eq!(mol["allpass"], "on");
    assert_eq!(mol["peak_key_1"], "pk1");
    assert_eq!(mol["hotkey"], "ctrl+s");
    assert_eq!(mol["turn_key"], true);
    assert_eq!(mol["bypass_code"], "none");
    assert_eq!(mol["sha256"], "deadbeef");
    assert_eq!(mol["c13"], 129.0);
    assert_eq!(mol["h1"], 7.25);
    assert_eq!(mol["monkey2"], "safe");
}
