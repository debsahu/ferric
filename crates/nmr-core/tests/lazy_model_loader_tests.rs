//! Integration tests for `lazy_model_loader`, `legolas_shifts` lazy/trained-gate bindings,
//! and `fidnet` lazy/trained-gate bindings (`T34.2` / `T34.7`).

use nmr_core::fidnet::{
    fidnet_lazy_bundle_spec, is_untrained_fidnet_provenance, load_fidnet_bundle_lazy,
    load_fidnet_bundle_lazy_from_cache_dir, require_trained_fidnet_bundle,
    require_trained_fidnet_model, FidNetBundleMetadata, FidNetConfig, FidNetModel,
    FidNetWeightBundle,
};
use nmr_core::lazy_model_loader::{
    validate_bundle_filename, verify_model_bytes, LazyModelError, LazyModelKind, LazyModelRegistry,
    LazyModelSpec, LazyModelState, MAX_LAZY_MODEL_BYTES,
};
use nmr_core::legolas_shifts::{
    legolas_lazy_bundle_spec, load_legolas_bundle_lazy, load_legolas_bundle_lazy_from_cache_dir,
    require_trained_legolas, ActivationKind, AevConfig, LegolasModel, LegolasTrainConfig,
    TargetNucleus,
};
use nmr_core::torsion_db::sha256_hex;

fn make_spec(
    model_id: &str,
    filename: &str,
    expected_sha256: &str,
    max_bytes: usize,
) -> LazyModelSpec {
    LazyModelSpec {
        kind: LazyModelKind::LegolasBackbone,
        model_id: model_id.to_string(),
        format_version: "LEGOLAS-V1".to_string(),
        expected_sha256: expected_sha256.to_string(),
        filename: filename.to_string(),
        max_bytes,
        license: "MIT".to_string(),
        source_url: "https://example.invalid/model.bin".to_string(),
    }
}

fn make_temp_dir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ferric_p34_lazy_test_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn registry_starts_empty_verifies_caches_once_and_clears() {
    let mut reg = LazyModelRegistry::new();
    assert_eq!(reg.loaded_bytes_total(), 0);
    assert_eq!(reg.state("missing"), LazyModelState::Unavailable);

    let payload = b"clean-room-verified-weight-payload".to_vec();
    let digest = sha256_hex(&payload);
    reg.register(make_spec("m1", "model_v1.bin", &digest, 1024));
    assert_eq!(reg.state("m1"), LazyModelState::NotLoaded);
    assert!(!reg.is_loaded("m1"));
    assert_eq!(reg.loaded_bytes_total(), 0);

    let first = reg
        .load_from_bytes("m1", payload.clone())
        .expect("valid load");
    assert_eq!(first.sha256_hex, digest);
    assert_eq!(first.bytes, payload);
    assert_eq!(reg.state("m1"), LazyModelState::LoadedVerified);
    assert!(reg.is_loaded("m1"));
    assert_eq!(reg.loaded_bytes_total(), payload.len());

    // Subsequent call returns the cached entry without duplicating bytes.
    let second_len = {
        let second = reg.load_from_bytes("m1", payload).expect("cached load");
        assert_eq!(second.sha256_hex, digest);
        second.bytes.len()
    };
    assert_eq!(reg.loaded_bytes_total(), second_len);

    reg.clear_cache();
    assert_eq!(reg.loaded_bytes_total(), 0);
    assert!(!reg.is_loaded("m1"));
    assert_eq!(reg.state("m1"), LazyModelState::NotLoaded);
}

#[test]
fn verify_rejects_tamper_uppercase_digest_and_oversize() {
    let payload = b"abcdefghij".to_vec();
    let digest = sha256_hex(&payload);
    let spec = make_spec("m1", "m1.bin", &digest, 16);

    assert_eq!(verify_model_bytes(&spec, &payload).unwrap(), digest);

    let mut tampered = payload.clone();
    tampered[0] ^= 0x01;
    let err = verify_model_bytes(&spec, &tampered).unwrap_err();
    assert!(matches!(err, LazyModelError::Sha256Mismatch { .. }));

    let upper_spec = make_spec("m1", "m1.bin", &digest.to_ascii_uppercase(), 16);
    let err_upper = verify_model_bytes(&upper_spec, &payload).unwrap_err();
    assert!(matches!(err_upper, LazyModelError::Sha256Mismatch { .. }));

    let small_spec = make_spec("m1", "m1.bin", &digest, 4);
    let err_big = verify_model_bytes(&small_spec, &payload).unwrap_err();
    assert_eq!(
        err_big,
        LazyModelError::TooLarge {
            actual: payload.len(),
            limit: 4
        }
    );

    assert_eq!(MAX_LAZY_MODEL_BYTES, 128 * 1024 * 1024);
}

#[test]
fn filename_validation_rejects_traversal_and_special_names() {
    for valid in ["legolas_v1.bin", "fidnet-nus-2d.json", "model_01.bin"] {
        assert!(validate_bundle_filename(valid).is_ok(), "rejected {valid}");
    }
    let long_name = "a".repeat(256);
    for invalid in [
        "",
        ".",
        "..",
        ".hidden",
        "../evil",
        "a/b",
        "a\\b",
        "foo\0bar",
        "C:model.bin",
        "bad..name.bin",
        "trailing.",
        "trailing ",
        long_name.as_str(),
    ] {
        let err = validate_bundle_filename(invalid).unwrap_err();
        assert!(
            matches!(err, LazyModelError::PathTraversal(_)),
            "expected PathTraversal for {invalid:?}, got {err:?}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn cache_dir_enforces_missing_oversize_path_leak_and_symlink_guards() {
    let dir = make_temp_dir("cache_guards");
    let payload = b"legit-bundle-bytes".to_vec();
    let digest = sha256_hex(&payload);
    let file_path = dir.join("model.bin");
    std::fs::write(&file_path, &payload).expect("write payload");

    let mut reg = LazyModelRegistry::new();
    reg.register(make_spec("ok", "model.bin", &digest, 1024));
    let loaded = reg.load_from_cache_dir("ok", &dir).expect("valid file");
    assert_eq!(loaded.sha256_hex, digest);

    // Missing file error must not leak the host temp directory path.
    reg.register(make_spec("missing", "absent.bin", &digest, 1024));
    let miss_err = reg.load_from_cache_dir("missing", &dir).unwrap_err();
    assert!(matches!(miss_err, LazyModelError::NotFound(_)));
    assert!(!miss_err
        .to_string()
        .contains(&dir.to_string_lossy().into_owned()));
    assert_eq!(reg.state("missing"), LazyModelState::Unavailable);

    // Oversize file rejected before reading.
    reg.register(make_spec("big", "model.bin", &digest, 4));
    let big_err = reg.load_from_cache_dir("big", &dir).unwrap_err();
    assert_eq!(
        big_err,
        LazyModelError::TooLarge {
            actual: payload.len(),
            limit: 4
        }
    );

    // Traversal filename rejected before FS access.
    reg.register(make_spec("trav", "../model.bin", &digest, 1024));
    let trav_err = reg.load_from_cache_dir("trav", &dir).unwrap_err();
    assert!(matches!(trav_err, LazyModelError::PathTraversal(_)));

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link_path = dir.join("link.bin");
        symlink(&file_path, &link_path).expect("create symlink");
        reg.register(make_spec("sym", "link.bin", &digest, 1024));
        let sym_err = reg.load_from_cache_dir("sym", &dir).unwrap_err();
        assert!(matches!(sym_err, LazyModelError::SymlinkRejected(_)));
        assert!(!sym_err
            .to_string()
            .contains(&dir.to_string_lossy().into_owned()));

        let link_dir = dir.join("symlink_dir");
        symlink(&dir, &link_dir).expect("create dir symlink");
        reg.register(make_spec("symdir", "model.bin", &digest, 1024));
        let symdir_err = reg.load_from_cache_dir("symdir", &link_dir).unwrap_err();
        assert!(matches!(symdir_err, LazyModelError::SymlinkRejected(_)));

        // Non-regular FIFO must also be rejected without blocking on open.
        let fifo_path = dir.join("pipe.bin");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success());
        reg.register(make_spec("fifo", "pipe.bin", &digest, 1024));
        let fifo_err = reg.load_from_cache_dir("fifo", &dir).unwrap_err();
        assert!(matches!(fifo_err, LazyModelError::SymlinkRejected(_)));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(all(
    not(target_arch = "wasm32"),
    any(target_os = "macos", target_os = "linux")
))]
#[test]
fn cache_dir_never_blocks_on_fifo_and_handles_regular_and_symlink() {
    use std::os::unix::fs::symlink;
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = make_temp_dir("fifo_nonblock_regression");
    let payload = b"regular-file-verified-payload".to_vec();
    let digest = sha256_hex(&payload);
    let regular_path = dir.join("regular.bin");
    std::fs::write(&regular_path, &payload).expect("write regular file");

    let link_path = dir.join("link.bin");
    symlink(&regular_path, &link_path).expect("create symlink");

    let fifo_path = dir.join("pipe.bin");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("invoke mkfifo");
    assert!(status.success());

    let dir_for_thread = dir.clone();
    let digest_for_thread = digest.clone();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let mut reg = LazyModelRegistry::new();
        reg.register(make_spec("fifo", "pipe.bin", &digest_for_thread, 1024));
        reg.register(make_spec("sym", "link.bin", &digest_for_thread, 1024));
        reg.register(make_spec("reg", "regular.bin", &digest_for_thread, 1024));

        let fifo_res = reg.load_from_cache_dir("fifo", &dir_for_thread).cloned();
        let sym_res = reg.load_from_cache_dir("sym", &dir_for_thread).cloned();
        let reg_res = reg.load_from_cache_dir("reg", &dir_for_thread).cloned();
        let _ = tx.send((fifo_res, sym_res, reg_res));
    });

    let (fifo_res, sym_res, reg_res) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("load_from_cache_dir must not block on FIFO");
    handle.join().expect("join nonblock regression thread");

    assert!(matches!(fifo_res, Err(LazyModelError::SymlinkRejected(_))));
    assert!(matches!(sym_res, Err(LazyModelError::SymlinkRejected(_))));
    let loaded = reg_res.expect("regular file must load cleanly");
    assert_eq!(loaded.sha256_hex, digest);
    assert_eq!(loaded.bytes, payload);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn legolas_lazy_loader_and_trained_gate() {
    let aev = AevConfig::compact();
    let untrained =
        LegolasModel::init_random_all_backbone(aev.clone(), &[4], ActivationKind::Gelu, 1, 7)
            .expect("init untrained legolas");
    assert!(matches!(
        require_trained_legolas(&untrained, true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    assert!(require_trained_legolas(&untrained, false).is_ok());

    let bin_bytes = untrained.to_binary_bundle().expect("binary bundle");
    let json_bytes = untrained
        .to_json_bundle()
        .expect("json bundle")
        .into_bytes();
    let bin_sha = sha256_hex(&bin_bytes);
    let json_sha = sha256_hex(&json_bytes);

    let mut reg = LazyModelRegistry::new();
    reg.register(legolas_lazy_bundle_spec(
        "legolas-bin",
        LazyModelKind::LegolasBackbone,
        "legolas_untrained.bin",
        &bin_sha,
        "MIT",
        "https://github.com/roitberg-group/legolas",
    ));
    reg.register(legolas_lazy_bundle_spec(
        "legolas-json",
        LazyModelKind::LegolasBackbone,
        "legolas_untrained.json",
        &json_sha,
        "MIT",
        "https://github.com/roitberg-group/legolas",
    ));

    // Fail closed when require_trained == true.
    assert!(matches!(
        load_legolas_bundle_lazy(&mut reg, "legolas-bin", bin_bytes.clone(), true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    assert!(matches!(
        load_legolas_bundle_lazy(&mut reg, "legolas-json", json_bytes.clone(), true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    // Allowed when require_trained == false (parity/testing).
    let loaded_untrained =
        load_legolas_bundle_lazy(&mut reg, "legolas-bin", bin_bytes.clone(), false)
            .expect("allow untrained for testing");
    assert!(!loaded_untrained.is_trained());

    // Verify a trained model passes require_trained == true via cache_dir.
    let mut trained =
        LegolasModel::init_random_all_backbone(aev.clone(), &[4], ActivationKind::Gelu, 1, 11)
            .expect("init model to train");
    let dummy_aev = vec![0.1; aev.total_dim()];
    let cfg = LegolasTrainConfig::default();
    for nuc in TargetNucleus::ALL {
        trained
            .train_nucleus(
                nuc,
                std::slice::from_ref(&dummy_aev),
                &[nuc.default_mean_ppm()],
                1,
                &cfg,
                42,
                "synthetic-p34-integration-test",
            )
            .expect("train nucleus");
    }
    assert!(trained.is_trained());
    let trained_bin = trained.to_binary_bundle().expect("trained bin");
    let trained_sha = sha256_hex(&trained_bin);
    let dir = make_temp_dir("legolas_trained");
    std::fs::write(dir.join("legolas_trained.bin"), &trained_bin).expect("write trained bin");
    reg.register(legolas_lazy_bundle_spec(
        "legolas-trained",
        LazyModelKind::LegolasBackbone,
        "legolas_trained.bin",
        &trained_sha,
        "MIT",
        "https://github.com/roitberg-group/legolas",
    ));
    let loaded_trained =
        load_legolas_bundle_lazy_from_cache_dir(&mut reg, "legolas-trained", &dir, true)
            .expect("load trained legolas");
    assert!(loaded_trained.is_trained());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fidnet_lazy_loader_and_trained_gate() {
    assert!(is_untrained_fidnet_provenance(""));
    assert!(is_untrained_fidnet_provenance(
        "untrained architecture (no bundled pretrained weights)"
    ));
    assert!(!is_untrained_fidnet_provenance("trained-bmrb-synthetic-v1"));

    let cfg = FidNetConfig::nus_default(2, 2);
    let untrained = FidNetModel::init_random(cfg.clone(), 7).expect("init fidnet");
    assert!(matches!(
        require_trained_fidnet_model(&untrained, true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    assert!(require_trained_fidnet_model(&untrained, false).is_ok());

    let untrained_bundle = untrained
        .to_bundle(FidNetBundleMetadata::default())
        .expect("untrained bundle");
    assert!(matches!(
        require_trained_fidnet_bundle(&untrained_bundle, true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    let untrained_bin = untrained_bundle.to_bytes().expect("untrained bin");
    let untrained_sha = sha256_hex(&untrained_bin);

    let trained_meta = FidNetBundleMetadata {
        description: "synthetic trained bundle".to_string(),
        license: "MIT".to_string(),
        provenance: "trained-synthetic-p34-test".to_string(),
    };
    let trained_bundle = FidNetWeightBundle::new_with_trained_flag(
        cfg.clone(),
        &untrained.weights,
        trained_meta,
        true,
    )
    .expect("trained bundle");
    let trained_bin = trained_bundle.to_bytes().expect("trained bin");
    let trained_bin_sha = sha256_hex(&trained_bin);
    let trained_json = trained_bundle.to_json().expect("trained json").into_bytes();
    let trained_json_sha = sha256_hex(&trained_json);

    // JSON bundle claiming weights_trained=true with untrained provenance must fail closed.
    let lying_bundle = FidNetWeightBundle::new_with_trained_flag(
        cfg,
        &untrained.weights,
        FidNetBundleMetadata::default(),
        true,
    )
    .expect("lying bundle");
    let lying_json = lying_bundle.to_json().expect("lying json").into_bytes();
    let lying_sha = sha256_hex(&lying_json);

    let mut reg = LazyModelRegistry::new();
    reg.register(fidnet_lazy_bundle_spec(
        "fid-untrained",
        LazyModelKind::FidNetNus2d,
        "fid_untrained.bin",
        &untrained_sha,
        "MIT",
        "https://github.com/gogulan-k/FID-Net",
    ));
    reg.register(fidnet_lazy_bundle_spec(
        "fid-trained-bin",
        LazyModelKind::FidNetNus2d,
        "fid_trained.bin",
        &trained_bin_sha,
        "MIT",
        "https://github.com/gogulan-k/FID-Net",
    ));
    reg.register(fidnet_lazy_bundle_spec(
        "fid-trained-json",
        LazyModelKind::FidNetNus2d,
        "fid_trained.json",
        &trained_json_sha,
        "MIT",
        "https://github.com/gogulan-k/FID-Net",
    ));
    reg.register(fidnet_lazy_bundle_spec(
        "fid-lying-json",
        LazyModelKind::FidNetNus2d,
        "fid_lying.json",
        &lying_sha,
        "MIT",
        "https://github.com/gogulan-k/FID-Net",
    ));

    assert!(matches!(
        load_fidnet_bundle_lazy(&mut reg, "fid-untrained", untrained_bin.clone(), true),
        Err(LazyModelError::UntrainedWeights(_))
    ));
    assert!(
        !load_fidnet_bundle_lazy(&mut reg, "fid-untrained", untrained_bin, false)
            .expect("allow untrained")
            .weights_trained
    );
    assert!(matches!(
        load_fidnet_bundle_lazy(&mut reg, "fid-lying-json", lying_json, true),
        Err(LazyModelError::UntrainedWeights(_))
    ));

    let loaded_json = load_fidnet_bundle_lazy(&mut reg, "fid-trained-json", trained_json, true)
        .expect("valid trained json");
    assert!(loaded_json.is_trained());

    let dir = make_temp_dir("fidnet_trained");
    std::fs::write(dir.join("fid_trained.bin"), &trained_bin).expect("write trained bin");
    let loaded_bin =
        load_fidnet_bundle_lazy_from_cache_dir(&mut reg, "fid-trained-bin", &dir, true)
            .expect("valid trained bin");
    assert!(loaded_bin.is_trained());
    let _ = std::fs::remove_dir_all(&dir);
}
