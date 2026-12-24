#!/usr/bin/env python3
"""Clean-room converter from documented FID-Net checkpoint JSON/NPZ specs to
SHA-256-verified ``FIDNET-V1`` JSON and ``FIDNET1\\0`` compact binary bundles.

Provenance & License Attribution:
    Format strictly matches FERRIC's clean-room ``crates/nmr-core/src/fidnet.rs``
    implementation derived from:
    - Karunanithy, G. & Hansen, D. F. (2021), *J. Biomol. NMR* 75, 179-191.
    - Karunanithy, G., Mackenzie, H. W. & Hansen, D. F. (2021), *J. Am. Chem. Soc.*
      143(41), 16935-16942.
    - Reference architecture repository: gogulan-k/FID-Net (MIT License).

Zero external dependencies are required; ``.npz`` archives are read directly with
Python's standard-library ``zipfile`` and ``struct`` modules (float32/float64 C-order).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import zipfile
from typing import Any, Dict, List, Tuple

FIDNET_BUNDLE_FORMAT_VERSION = "FIDNET-V1"
FIDNET_BINARY_MAGIC = b"FIDNET1\x00"
MAX_LAZY_MODEL_BYTES = 128 * 1024 * 1024
MAX_FIDNET_CHANNELS = 256
MAX_FIDNET_BLOCKS = 64
MAX_FIDNET_KERNEL_SIZE = 31
MAX_FIDNET_DILATION = 4096
MAX_FIDNET_PARAMS = 16_777_216

TASK_TAG: Dict[str, int] = {
    "NusReconstruction": 1,
    "VirtualDecoupling": 2,
    "Denoising": 3,
}


def canon_f32(value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"non-finite float encountered: {value!r}")
    # Round to IEEE-754 binary32 and normalize -0.0 to +0.0.
    raw = struct.pack("<f", f)
    val = struct.unpack("<f", raw)[0]
    if not math.isfinite(val):
        raise ValueError(f"float overflows IEEE-754 f32: {value!r}")
    return 0.0 if val == 0.0 else val


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_untrained_provenance(provenance: str) -> bool:
    trimmed = provenance.strip()
    if not trimmed:
        return True
    lower = trimmed.lower()
    return (
        "untrained" in lower
        or "random-init" in lower
        or "random init" in lower
        or "no bundled" in lower
        or lower in ("none", "n/a")
    )


def validate_filename(filename: str) -> None:
    if not filename or len(filename) > 255:
        raise ValueError(f"invalid bundle filename length: {filename!r}")
    if filename.startswith(".") or filename.endswith((".", " ")):
        raise ValueError(f"invalid leading/trailing char in filename: {filename!r}")
    if ".." in filename or ":" in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"forbidden path characters in filename: {filename!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in filename):
        raise ValueError(f"control character in filename: {filename!r}")


def _read_npy_array(raw: bytes) -> List[float]:
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid .npy magic header")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        hdr_end = 10 + hlen
        hdr_bytes = raw[10:hdr_end]
    elif major in (2, 3):
        hlen = struct.unpack("<I", raw[8:12])[0]
        hdr_end = 12 + hlen
        hdr_bytes = raw[12:hdr_end]
    else:
        raise ValueError(f"unsupported .npy format version {major}")
    hdr = hdr_bytes.decode("latin1")
    descr_m = re.search(r"'descr'\s*:\s*'([^']+)'", hdr)
    fort_m = re.search(r"'fortran_order'\s*:\s*(True|False)", hdr)
    if not descr_m or not fort_m:
        raise ValueError(f"malformed .npy header: {hdr!r}")
    if fort_m.group(1) == "True":
        raise ValueError("Fortran-order .npy arrays are not supported")
    descr = descr_m.group(1)
    if descr in ("<f4", "=f4", "f4"):
        fmt, width = "<f", 4
    elif descr == ">f4":
        fmt, width = ">f", 4
    elif descr in ("<f8", "=f8", "f8"):
        fmt, width = "<d", 8
    elif descr == ">f8":
        fmt, width = ">d", 8
    else:
        raise ValueError(f"unsupported .npy dtype {descr!r} (expected f32/f64)")
    body = raw[hdr_end:]
    if len(body) % width != 0:
        raise ValueError("truncated .npy payload")
    count = len(body) // width
    if count == 0:
        return []
    return [canon_f32(x) for x in struct.unpack(fmt[0] + str(count) + fmt[1], body)]


def _write_npy_f32(values: List[float]) -> bytes:
    hdr = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({len(values)},), }}".encode("latin1")
    pad = (16 - ((10 + len(hdr) + 1) % 16)) % 16
    hdr = hdr + (b" " * pad) + b"\n"
    out = bytearray(b"\x93NUMPY\x01\x00")
    out.extend(struct.pack("<H", len(hdr)))
    out.extend(hdr)
    for v in values:
        out.extend(struct.pack("<f", canon_f32(v)))
    return bytes(out)


def load_spec_and_tensors(input_path: str) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    if input_path.lower().endswith(".npz"):
        tensors: Dict[str, List[float]] = {}
        with zipfile.ZipFile(input_path, "r") as zf:
            names = set(zf.namelist())
            if "spec.json" not in names:
                raise ValueError(".npz checkpoint archive must contain 'spec.json'")
            spec = json.loads(zf.read("spec.json").decode("utf-8"))
            for name in sorted(names):
                if name.endswith(".npy"):
                    tensors[name[:-4]] = _read_npy_array(zf.read(name))
        return spec, tensors
    with open(input_path, "r", encoding="utf-8") as fh:
        return json.load(fh), {}


def _resolve_array(val: Any, tensors: Dict[str, List[float]], expected: int, label: str) -> List[float]:
    if isinstance(val, str):
        if val not in tensors:
            raise ValueError(f"missing tensor {val!r} referenced by {label}")
        arr = [canon_f32(x) for x in tensors[val]]
    elif isinstance(val, list):
        arr = [canon_f32(x) for x in val]
    else:
        raise ValueError(f"invalid tensor specification for {label}")
    if len(arr) != expected:
        raise ValueError(f"{label} length {len(arr)} != expected {expected}")
    return arr


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    task = str(cfg["task"])
    if task not in TASK_TAG:
        raise ValueError(f"unknown FidNetTask {task!r}")
    c = int(cfg["residual_channels"])
    s = int(cfg["skip_channels"])
    k = int(cfg["kernel_size"])
    dilations = [int(d) for d in cfg["dilations"]]
    if not (1 <= c <= MAX_FIDNET_CHANNELS):
        raise ValueError(f"residual_channels={c} out of range")
    if not (1 <= s <= MAX_FIDNET_CHANNELS):
        raise ValueError(f"skip_channels={s} out of range")
    if not (1 <= k <= MAX_FIDNET_KERNEL_SIZE) or (k % 2 == 0):
        raise ValueError(f"kernel_size={k} must be odd in 1..={MAX_FIDNET_KERNEL_SIZE}")
    if not (1 <= len(dilations) <= MAX_FIDNET_BLOCKS):
        raise ValueError(f"num_blocks={len(dilations)} out of range")
    for d in dilations:
        if not (1 <= d <= MAX_FIDNET_DILATION):
            raise ValueError(f"dilation={d} out of range")
    return {
        "task": task,
        "use_mask_channel": bool(cfg["use_mask_channel"]),
        "use_coupling_channel": bool(cfg["use_coupling_channel"]),
        "residual_channels": c,
        "skip_channels": s,
        "kernel_size": k,
        "dilations": dilations,
        "input_residual_skip": bool(cfg["input_residual_skip"]),
    }


def flatten_weights(weights: Dict[str, Any]) -> List[float]:
    flat: List[float] = []
    flat.extend(weights["stem_w"])
    flat.extend(weights["stem_b"])
    for blk in weights["blocks"]:
        for key in (
            "filter_w",
            "filter_b",
            "gate_w",
            "gate_b",
            "res_w",
            "res_b",
            "skip_w",
            "skip_b",
        ):
            flat.extend(blk[key])
    flat.extend(weights["head1_w"])
    flat.extend(weights["head1_b"])
    flat.extend(weights["out_w"])
    flat.extend(weights["out_b"])
    return flat


def compute_fidnet_bundle_sha256(
    format_version: str,
    cfg: Dict[str, Any],
    flat_weights: List[float],
    weights_trained: bool,
) -> str:
    payload = bytearray()
    payload.extend(format_version.encode("utf-8"))
    payload.append(0)
    payload.append(TASK_TAG[cfg["task"]])
    payload.append(1 if cfg["use_mask_channel"] else 0)
    payload.append(1 if cfg["use_coupling_channel"] else 0)
    payload.append(1 if cfg["input_residual_skip"] else 0)
    payload.append(1 if weights_trained else 0)
    payload.extend(struct.pack("<III", cfg["residual_channels"], cfg["skip_channels"], cfg["kernel_size"]))
    payload.extend(struct.pack("<I", len(cfg["dilations"])))
    for d in cfg["dilations"]:
        payload.extend(struct.pack("<I", d))
    for v in flat_weights:
        payload.extend(struct.pack("<f", canon_f32(v)))
    return sha256_hex(bytes(payload))


def normalize_spec(spec: Dict[str, Any], tensors: Dict[str, List[float]]) -> Dict[str, Any]:
    cfg = validate_config(spec["config"])
    weights_trained = bool(spec.get("weights_trained", False))
    meta = dict(spec.get("metadata", {}))
    provenance = str(
        meta.get(
            "provenance",
            "Clean-room FIDNET-V1 conversion (Karunanithy & Hansen, J. Biomol. NMR 2021, MIT)"
            if weights_trained
            else "untrained architecture (no bundled pretrained weights)",
        )
    )
    if weights_trained and is_untrained_provenance(provenance):
        raise ValueError(f"weights_trained=true contradicts provenance={provenance!r}")

    in_ch = 2 + int(cfg["use_mask_channel"]) + int(cfg["use_coupling_channel"])
    c = cfg["residual_channels"]
    s = cfg["skip_channels"]
    k = cfg["kernel_size"]
    raw_w = spec["weights"]
    blocks = []
    for bi, blk in enumerate(raw_w["blocks"]):
        blocks.append(
            {
                "filter_w": _resolve_array(blk["filter_w"], tensors, c * c * k, f"blocks[{bi}].filter_w"),
                "filter_b": _resolve_array(blk["filter_b"], tensors, c, f"blocks[{bi}].filter_b"),
                "gate_w": _resolve_array(blk["gate_w"], tensors, c * c * k, f"blocks[{bi}].gate_w"),
                "gate_b": _resolve_array(blk["gate_b"], tensors, c, f"blocks[{bi}].gate_b"),
                "res_w": _resolve_array(blk["res_w"], tensors, c * c, f"blocks[{bi}].res_w"),
                "res_b": _resolve_array(blk["res_b"], tensors, c, f"blocks[{bi}].res_b"),
                "skip_w": _resolve_array(blk["skip_w"], tensors, s * c, f"blocks[{bi}].skip_w"),
                "skip_b": _resolve_array(blk["skip_b"], tensors, s, f"blocks[{bi}].skip_b"),
            }
        )
    if len(blocks) != len(cfg["dilations"]):
        raise ValueError(f"blocks count {len(blocks)} != dilations count {len(cfg['dilations'])}")

    weights = {
        "stem_w": _resolve_array(raw_w["stem_w"], tensors, c * in_ch, "stem_w"),
        "stem_b": _resolve_array(raw_w["stem_b"], tensors, c, "stem_b"),
        "blocks": blocks,
        "head1_w": _resolve_array(raw_w["head1_w"], tensors, s * s, "head1_w"),
        "head1_b": _resolve_array(raw_w["head1_b"], tensors, s, "head1_b"),
        "out_w": _resolve_array(raw_w["out_w"], tensors, 2 * s, "out_w"),
        "out_b": _resolve_array(raw_w["out_b"], tensors, 2, "out_b"),
    }
    flat = flatten_weights(weights)
    if len(flat) > MAX_FIDNET_PARAMS:
        raise ValueError(f"parameter count {len(flat)} exceeds MAX_FIDNET_PARAMS")
    bundle_sha = compute_fidnet_bundle_sha256(
        FIDNET_BUNDLE_FORMAT_VERSION, cfg, flat, weights_trained
    )
    return {
        "format_version": FIDNET_BUNDLE_FORMAT_VERSION,
        "weights_trained": weights_trained,
        "config": cfg,
        "metadata": {
            "description": str(meta.get("description", "FERRIC FIDNET-V1 converted weight bundle")),
            "license": str(meta.get("license", "MIT")),
            "provenance": provenance,
        },
        "weights": weights,
        "sha256": bundle_sha,
    }


def encode_fidnet_binary(bundle: Dict[str, Any]) -> bytes:
    cfg = bundle["config"]
    flat = flatten_weights(bundle["weights"])
    out = bytearray(FIDNET_BINARY_MAGIC)
    out.append(TASK_TAG[cfg["task"]])
    out.append(1 if cfg["use_mask_channel"] else 0)
    out.append(1 if cfg["use_coupling_channel"] else 0)
    out.append(1 if cfg["input_residual_skip"] else 0)
    out.append(1 if bundle["weights_trained"] else 0)
    out.extend(struct.pack("<III", cfg["residual_channels"], cfg["skip_channels"], cfg["kernel_size"]))
    out.extend(struct.pack("<I", len(cfg["dilations"])))
    for d in cfg["dilations"]:
        out.extend(struct.pack("<I", d))
    out.extend(struct.pack("<Q", len(flat)))
    for v in flat:
        out.extend(struct.pack("<f", canon_f32(v)))
    out.extend(bundle["sha256"].encode("ascii"))
    if len(out) > MAX_LAZY_MODEL_BYTES:
        raise ValueError(f"binary bundle size {len(out)} exceeds MAX_LAZY_MODEL_BYTES")
    return bytes(out)


def verify_fidnet_binary(data: bytes) -> Dict[str, Any]:
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise ValueError("truncated FIDNET1 binary bundle")
        s = data[pos : pos + n]
        pos += n
        return s

    if take(8) != FIDNET_BINARY_MAGIC:
        raise ValueError("invalid FIDNET1 magic header")
    flags = take(5)
    inv_task = {v: k for k, v in TASK_TAG.items()}
    if flags[0] not in inv_task:
        raise ValueError(f"invalid task tag {flags[0]}")
    for idx, label in ((1, "mask"), (2, "coupling"), (3, "skip"), (4, "weights_trained")):
        if flags[idx] not in (0, 1):
            raise ValueError(f"invalid {label} flag {flags[idx]}")
    c, s, k, n_blocks = struct.unpack("<IIII", take(16))
    dilations = [struct.unpack("<I", take(4))[0] for _ in range(n_blocks)]
    cfg = validate_config(
        {
            "task": inv_task[flags[0]],
            "use_mask_channel": bool(flags[1]),
            "use_coupling_channel": bool(flags[2]),
            "input_residual_skip": bool(flags[3]),
            "residual_channels": c,
            "skip_channels": s,
            "kernel_size": k,
            "dilations": dilations,
        }
    )
    n_params = struct.unpack("<Q", take(8))[0]
    if len(data) - pos != n_params * 4 + 64:
        raise ValueError("FIDNET1 payload length mismatch")
    flat = [canon_f32(struct.unpack("<f", take(4))[0]) for _ in range(n_params)]
    stored_sha = take(64).decode("ascii")
    computed_sha = compute_fidnet_bundle_sha256(
        FIDNET_BUNDLE_FORMAT_VERSION, cfg, flat, bool(flags[4])
    )
    if stored_sha != computed_sha:
        raise ValueError(f"FIDNET1 SHA-256 mismatch: stored={stored_sha}, computed={computed_sha}")
    return {"payload_sha256": computed_sha, "bundle_sha256": sha256_hex(data), "size": len(data)}


def build_manifest(
    model_id: str,
    kind: str,
    filename: str,
    bundle_bytes: bytes,
    license_str: str,
    source_url: str,
) -> Dict[str, Any]:
    validate_filename(filename)
    return {
        "kind": kind,
        "model_id": model_id,
        "format_version": FIDNET_BUNDLE_FORMAT_VERSION,
        "expected_sha256": sha256_hex(bundle_bytes),
        "filename": filename,
        "max_bytes": MAX_LAZY_MODEL_BYTES,
        "license": license_str,
        "source_url": source_url,
    }


def _make_synthetic_spec(weights_trained: bool = True, provenance: str = "synthetic-selftest-trained") -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    c, s, k = 2, 2, 3
    in_ch = 3  # Re, Im, mask
    spec = {
        "weights_trained": weights_trained,
        "config": {
            "task": "NusReconstruction",
            "use_mask_channel": True,
            "use_coupling_channel": False,
            "residual_channels": c,
            "skip_channels": s,
            "kernel_size": k,
            "dilations": [1],
            "input_residual_skip": True,
        },
        "metadata": {
            "description": "offline self-test FID-Net bundle",
            "license": "MIT",
            "provenance": provenance,
        },
        "weights": {
            "stem_w": "stem_w",
            "stem_b": [0.0] * c,
            "blocks": [
                {
                    "filter_w": [0.01 * (i + 1) for i in range(c * c * k)],
                    "filter_b": [0.0] * c,
                    "gate_w": [-0.01 * (i + 1) for i in range(c * c * k)],
                    "gate_b": [0.0] * c,
                    "res_w": [0.05] * (c * c),
                    "res_b": [0.0] * c,
                    "skip_w": [0.02] * (s * c),
                    "skip_b": [0.0] * s,
                }
            ],
            "head1_w": [0.1, 0.0, 0.0, 0.1],
            "head1_b": [0.0] * s,
            "out_w": [0.05, -0.05, 0.02, -0.02],
            "out_b": [0.0, 0.0],
        },
    }
    return spec, {"stem_w": [0.1 * (i + 1) for i in range(c * in_ch)]}


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. NPZ round-trip conversion + FIDNET1 verification
        spec, tensors = _make_synthetic_spec()
        npz_path = os.path.join(tmp, "fidnet.npz")
        with zipfile.ZipFile(npz_path, "w") as zf:
            zf.writestr("spec.json", json.dumps(spec))
            for k, v in tensors.items():
                zf.writestr(f"{k}.npy", _write_npy_f32(v))
        loaded_spec, loaded_tensors = load_spec_and_tensors(npz_path)
        bundle = normalize_spec(loaded_spec, loaded_tensors)
        bin_bytes = encode_fidnet_binary(bundle)
        info = verify_fidnet_binary(bin_bytes)
        assert info["size"] == len(bin_bytes)

        # 2. Tamper rejection
        tampered = bytearray(bin_bytes)
        tampered[len(FIDNET_BINARY_MAGIC) + 20] ^= 0x01
        try:
            verify_fidnet_binary(bytes(tampered))
            raise AssertionError("tampered FIDNET1 bundle must fail verification")
        except ValueError:
            pass

        # 3. Manifest check
        manifest = build_manifest(
            "fidnet-nus-selftest",
            "FidNetNus2d",
            "fidnet_nus_selftest.bin",
            bin_bytes,
            "MIT",
            "https://github.com/gogulan-k/FID-Net",
        )
        assert manifest["expected_sha256"] == info["bundle_sha256"]

        # 4. Untrained provenance guard must fail closed when weights_trained=True
        bad_spec, bad_tensors = _make_synthetic_spec(
            weights_trained=True, provenance="untrained-random-init"
        )
        try:
            normalize_spec(bad_spec, bad_tensors)
            raise AssertionError("untrained provenance with weights_trained=True must fail")
        except ValueError:
            pass

    print(
        f"convert_fidnet_weights.py --self-test PASSED "
        f"(bytes={info['size']}, sha256={info['bundle_sha256'][:16]}...)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Input FID-Net checkpoint JSON or NPZ file")
    parser.add_argument("--output-bin", help="Output FIDNET1 binary bundle path")
    parser.add_argument("--output-json", help="Optional output FIDNET-V1 JSON bundle path")
    parser.add_argument("--manifest", help="Optional output LazyModelSpec JSON manifest path")
    parser.add_argument("--model-id", default="fidnet-nus2d-v1")
    parser.add_argument("--kind", default="FidNetNus2d")
    parser.add_argument("--license", default="MIT")
    parser.add_argument("--source-url", default="https://github.com/gogulan-k/FID-Net")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.input:
        parser.error("--input is required unless --self-test is set")

    spec, tensors = load_spec_and_tensors(args.input)
    bundle = normalize_spec(spec, tensors)
    bin_bytes = encode_fidnet_binary(bundle)
    info = verify_fidnet_binary(bin_bytes)

    if args.dry_run:
        print(json.dumps(info, indent=2))
        return 0

    if args.output_bin:
        with open(args.output_bin, "wb") as fh:
            fh.write(bin_bytes)
        if args.manifest:
            manifest = build_manifest(
                args.model_id,
                args.kind,
                os.path.basename(args.output_bin),
                bin_bytes,
                args.license,
                args.source_url,
            )
            with open(args.manifest, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)
                fh.write("\n")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump(bundle, fh, indent=2)
            fh.write("\n")

    print(
        f"converted FID-Net bundle: bytes={info['size']} sha256={info['bundle_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
