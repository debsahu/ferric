#!/usr/bin/env python3
"""Clean-room converter from documented LEGOLAS checkpoint JSON/NPZ specs to
SHA-256-verified ``LEGOLAS-V1`` JSON and ``LEGLSV01`` compact binary bundles.

Provenance & License Attribution:
    Format strictly matches FERRIC's clean-room ``crates/nmr-core/src/legolas_shifts.rs``
    implementation derived from:
    - Darrows, M. Y., Kodituwakku, D., Xue, J., Pickering, I., Terrel, N. S. &
      Roitberg, A. E., "LEGOLAS: A Machine Learning Method for Rapid and Accurate
      Predictions of Protein NMR Chemical Shifts", *J. Chem. Theory Comput.* 2025,
      21(8), 4266-4275 (reference repository: roitberg-group/legolas, MIT License).
    - Smith, J. S., Isayev, O. & Roitberg, A. E., *Chem. Sci.* 2017, 8, 3192-3203.

Zero external dependencies are required; ``.npz`` archives are read directly with
Python's standard-library ``zipfile`` and ``struct`` modules (float32/float64 C-order).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import zipfile
from typing import Any, Dict, List, Tuple

LEGOLAS_BUNDLE_FORMAT_V1 = "LEGOLAS-V1"
LEGOLAS_BINARY_MAGIC = b"LEGLSV01"
MAX_LEGOLAS_BUNDLE_BYTES = 32 * 1024 * 1024
MAX_LEGOLAS_AEV_DIM = 4096
MAX_LEGOLAS_HIDDEN_DIM = 1024
MAX_LEGOLAS_LAYERS = 8
MAX_LEGOLAS_ENSEMBLE_MEMBERS = 64
UNTRAINED_PROVENANCE = "untrained-architecture-no-bundled-weights"

NUCLEUS_INDEX: Dict[str, int] = {
    "H": 0,
    "HN": 0,
    "N": 1,
    "N15": 1,
    "CA": 2,
    "CA13": 2,
    "CB": 3,
    "CB13": 3,
    "C": 4,
    "CO": 4,
    "CO13": 4,
    "HA": 5,
    "HA1": 5,
}
NUCLEUS_CANONICAL = {0: "Hn", 1: "N15", 2: "Ca13", 3: "Cb13", 4: "Co13", 5: "Ha1"}
ANGULAR_FORMULA_CODE = {"ExactAtan2": 0, "TorchAniAcos095": 1}


def canon_f64(value: float) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"non-finite float encountered: {value!r}")
    return 0.0 if f == 0.0 else f


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_untrained_provenance(provenance: str) -> bool:
    trimmed = provenance.strip()
    if not trimmed:
        return True
    lower = trimmed.lower()
    return (
        lower == UNTRAINED_PROVENANCE
        or "untrained" in lower
        or "random-init" in lower
        or "random init" in lower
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


def _push_u32_le(buf: bytearray, val: int) -> None:
    if val < 0 or val > 0xFFFFFFFF:
        raise ValueError(f"u32 out of range: {val}")
    buf.extend(struct.pack("<I", val))


def _push_f64_le(buf: bytearray, val: float) -> None:
    buf.extend(struct.pack("<d", canon_f64(val)))


def _push_str_le(buf: bytearray, text: str) -> None:
    raw = text.encode("utf-8")
    _push_u32_le(buf, len(raw))
    buf.extend(raw)


def _push_f64_slice_le(buf: bytearray, values: List[float]) -> None:
    _push_u32_le(buf, len(values))
    for v in values:
        _push_f64_le(buf, v)


def _read_npy_array(raw: bytes) -> List[float]:
    """Minimal pure-stdlib NumPy ``.npy`` v1/v2 reader for C-order f32/f64 arrays."""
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
    if descr in ("<f8", "=f8", "f8"):
        fmt, width = "<d", 8
    elif descr == ">f8":
        fmt, width = ">d", 8
    elif descr in ("<f4", "=f4", "f4"):
        fmt, width = "<f", 4
    elif descr == ">f4":
        fmt, width = ">f", 4
    else:
        raise ValueError(f"unsupported .npy dtype {descr!r} (expected f32/f64)")
    body = raw[hdr_end:]
    if len(body) % width != 0:
        raise ValueError("truncated .npy payload")
    count = len(body) // width
    if count == 0:
        return []
    unpack_fmt = fmt[0] + str(count) + fmt[1]
    return [canon_f64(x) for x in struct.unpack(unpack_fmt, body)]


def _write_npy_f64(values: List[float]) -> bytes:
    """Minimal pure-stdlib NumPy ``.npy`` v1.0 writer for 1D C-order ``<f8`` arrays."""
    hdr = f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({len(values)},), }}".encode("latin1")
    pad = (16 - ((10 + len(hdr) + 1) % 16)) % 16
    hdr = hdr + (b" " * pad) + b"\n"
    out = bytearray(b"\x93NUMPY\x01\x00")
    out.extend(struct.pack("<H", len(hdr)))
    out.extend(hdr)
    for v in values:
        out.extend(struct.pack("<d", canon_f64(v)))
    return bytes(out)


def load_spec_and_tensors(input_path: str) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Load a checkpoint spec from ``.json`` or ``.npz`` (with ``spec.json`` entry)."""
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
        spec = json.load(fh)
    return spec, {}


def _resolve_array(val: Any, tensors: Dict[str, List[float]], label: str) -> List[float]:
    if isinstance(val, str):
        if val not in tensors:
            raise ValueError(f"missing tensor {val!r} referenced by {label}")
        return [canon_f64(x) for x in tensors[val]]
    if isinstance(val, list):
        return [canon_f64(x) for x in val]
    raise ValueError(f"invalid tensor specification for {label}: expected list or key")


def _compute_aev_dim(aev: Dict[str, Any]) -> int:
    rad = 5 * len(aev["eta_radial"]) * len(aev["rs_radial"])
    ang = (
        15
        * len(aev["eta_angular"])
        * len(aev["rs_angular"])
        * len(aev["zeta_angular"])
        * len(aev["theta_s_angular"])
    )
    total = rad + ang
    if total <= 0 or total > MAX_LEGOLAS_AEV_DIM:
        raise ValueError(f"AEV dimension {total} outside 1..={MAX_LEGOLAS_AEV_DIM}")
    return total


def normalize_model_spec(spec: Dict[str, Any], tensors: Dict[str, List[float]]) -> Dict[str, Any]:
    """Validate and normalize a LEGOLAS checkpoint specification."""
    meta = dict(spec.get("metadata", {}))
    weights_trained = bool(meta.get("weights_trained", False))
    weights_provenance = str(meta.get("weights_provenance", UNTRAINED_PROVENANCE))
    if weights_trained and is_untrained_provenance(weights_provenance):
        raise ValueError(
            f"weights_trained=true contradicts weights_provenance={weights_provenance!r}"
        )
    if not weights_trained and not weights_provenance.strip():
        raise ValueError("untrained model must carry non-empty weights_provenance")

    aev = spec["aev_config"]
    ang_formula = str(aev.get("angular_formula", "ExactAtan2"))
    if ang_formula not in ANGULAR_FORMULA_CODE:
        raise ValueError(f"unsupported angular_formula {ang_formula!r}")
    norm_aev = {
        "r_cut_radial": canon_f64(aev["r_cut_radial"]),
        "r_cut_angular": canon_f64(aev["r_cut_angular"]),
        "eta_radial": [canon_f64(x) for x in aev["eta_radial"]],
        "rs_radial": [canon_f64(x) for x in aev["rs_radial"]],
        "eta_angular": [canon_f64(x) for x in aev["eta_angular"]],
        "rs_angular": [canon_f64(x) for x in aev["rs_angular"]],
        "zeta_angular": [canon_f64(x) for x in aev["zeta_angular"]],
        "theta_s_angular": [canon_f64(x) for x in aev["theta_s_angular"]],
        "angular_formula": ang_formula,
    }
    if norm_aev["r_cut_radial"] <= 0.0 or norm_aev["r_cut_angular"] <= 0.0:
        raise ValueError("AEV cutoff radii must be > 0")
    aev_dim = _compute_aev_dim(norm_aev)

    raw_ensembles = spec.get("ensembles", {})
    if not isinstance(raw_ensembles, dict) or not raw_ensembles:
        raise ValueError("spec must contain non-empty 'ensembles' mapping")

    norm_ensembles: List[Tuple[int, Dict[str, Any]]] = []
    seen_idx = set()
    for key, ens in raw_ensembles.items():
        up = str(key).strip().upper()
        if up not in NUCLEUS_INDEX:
            raise ValueError(f"unknown target nucleus {key!r}")
        nuc_idx = NUCLEUS_INDEX[up]
        if nuc_idx in seen_idx:
            raise ValueError(f"duplicate ensemble for nucleus index {nuc_idx}")
        seen_idx.add(nuc_idx)

        act = ens.get("activation", {"Celu": {"alpha": 0.1}})
        if isinstance(act, dict) and "Celu" in act:
            act_tag, act_param = 1, canon_f64(act["Celu"]["alpha"])
            if act_param <= 0.0:
                raise ValueError("CELU alpha must be > 0")
            act_json: Any = {"Celu": {"alpha": act_param}}
        elif act == "Gelu":
            act_tag, act_param, act_json = 2, 0.0, "Gelu"
        elif act == "Silu":
            act_tag, act_param, act_json = 3, 0.0, "Silu"
        else:
            raise ValueError(f"unsupported activation {act!r}")

        output_mean = canon_f64(ens["output_mean"])
        output_scale = canon_f64(ens["output_scale"])
        if output_scale <= 0.0:
            raise ValueError("output_scale must be > 0")
        ens_trained = bool(ens.get("weights_trained", weights_trained))
        if weights_trained and not ens_trained:
            raise ValueError(f"weights_trained=true but ensemble {key!r} is untrained")

        raw_members = ens.get("members", [])
        if not raw_members or len(raw_members) > MAX_LEGOLAS_ENSEMBLE_MEMBERS:
            raise ValueError(f"ensemble {key!r} member count outside 1..={MAX_LEGOLAS_ENSEMBLE_MEMBERS}")

        norm_members = []
        for mi, member in enumerate(raw_members):
            raw_layers = member.get("layers", [])
            if not raw_layers or len(raw_layers) > MAX_LEGOLAS_LAYERS:
                raise ValueError(f"ensemble {key!r} member {mi} layer count outside 1..={MAX_LEGOLAS_LAYERS}")
            norm_layers = []
            expected_in = aev_dim
            for li, layer in enumerate(raw_layers):
                in_dim = int(layer["in_dim"])
                out_dim = int(layer["out_dim"])
                if in_dim != expected_in:
                    raise ValueError(
                        f"layer {li} in_dim={in_dim} != expected {expected_in}"
                    )
                if out_dim <= 0 or out_dim > MAX_LEGOLAS_HIDDEN_DIM:
                    raise ValueError(f"layer {li} out_dim={out_dim} out of range")
                weights = _resolve_array(layer["weights"], tensors, f"{key}.m{mi}.l{li}.weights")
                biases = _resolve_array(layer["biases"], tensors, f"{key}.m{mi}.l{li}.biases")
                if len(weights) != in_dim * out_dim:
                    raise ValueError(
                        f"layer {li} weights len {len(weights)} != {in_dim * out_dim}"
                    )
                if len(biases) != out_dim:
                    raise ValueError(f"layer {li} biases len {len(biases)} != {out_dim}")
                norm_layers.append(
                    {
                        "in_dim": in_dim,
                        "out_dim": out_dim,
                        "weights": weights,
                        "biases": biases,
                    }
                )
                expected_in = out_dim
            if expected_in != 1:
                raise ValueError(f"ensemble {key!r} member {mi} final out_dim={expected_in} != 1")
            norm_members.append({"layers": norm_layers})

        norm_ensembles.append(
            (
                nuc_idx,
                {
                    "nucleus": NUCLEUS_CANONICAL[nuc_idx],
                    "activation_tag": act_tag,
                    "activation_param": act_param,
                    "activation": act_json,
                    "output_mean": output_mean,
                    "output_scale": output_scale,
                    "weights_trained": ens_trained,
                    "members": norm_members,
                },
            )
        )

    norm_ensembles.sort(key=lambda item: item[0])
    return {
        "metadata": {
            "model_name": str(meta.get("model_name", "legolas-ani-aev-backbone")),
            "provenance": str(
                meta.get(
                    "provenance",
                    "Clean-room LEGOLAS-V1 conversion (Darrows et al. JCTC 2025, MIT)",
                )
            ),
            "license": str(meta.get("license", "MIT")),
            "ferric_version": str(meta.get("ferric_version", "0.21.0")),
            "weights_trained": weights_trained,
            "weights_provenance": weights_provenance,
        },
        "aev_config": norm_aev,
        "ensembles": norm_ensembles,
    }


def encode_legolas_binary(model: Dict[str, Any]) -> bytes:
    """Encode a normalized model dict into a ``LEGLSV01`` compact binary bundle."""
    payload = bytearray()
    meta = model["metadata"]
    _push_str_le(payload, LEGOLAS_BUNDLE_FORMAT_V1)
    _push_str_le(payload, meta["model_name"])
    _push_str_le(payload, meta["provenance"])
    _push_str_le(payload, meta["license"])
    _push_str_le(payload, meta["ferric_version"])
    payload.append(1 if meta["weights_trained"] else 0)
    _push_str_le(payload, meta["weights_provenance"])

    aev = model["aev_config"]
    _push_f64_le(payload, aev["r_cut_radial"])
    _push_f64_le(payload, aev["r_cut_angular"])
    for key in (
        "eta_radial",
        "rs_radial",
        "eta_angular",
        "rs_angular",
        "zeta_angular",
        "theta_s_angular",
    ):
        _push_f64_slice_le(payload, aev[key])
    payload.append(ANGULAR_FORMULA_CODE[aev["angular_formula"]])

    ensembles = model["ensembles"]
    _push_u32_le(payload, len(ensembles))
    for nuc_idx, ens in ensembles:
        payload.append(nuc_idx)
        payload.append(ens["activation_tag"])
        _push_f64_le(payload, ens["activation_param"])
        _push_f64_le(payload, ens["output_mean"])
        _push_f64_le(payload, ens["output_scale"])
        payload.append(1 if ens["weights_trained"] else 0)
        _push_u32_le(payload, len(ens["members"]))
        for member in ens["members"]:
            _push_u32_le(payload, len(member["layers"]))
            for layer in member["layers"]:
                _push_u32_le(payload, layer["in_dim"])
                _push_u32_le(payload, layer["out_dim"])
                _push_f64_slice_le(payload, layer["weights"])
                _push_f64_slice_le(payload, layer["biases"])

    total_len = 8 + 64 + 4 + len(payload)
    if total_len > MAX_LEGOLAS_BUNDLE_BYTES:
        raise ValueError(f"bundle size {total_len} exceeds MAX_LEGOLAS_BUNDLE_BYTES")
    digest = sha256_hex(bytes(payload)).encode("ascii")
    out = bytearray(LEGOLAS_BINARY_MAGIC)
    out.extend(digest)
    _push_u32_le(out, len(payload))
    out.extend(payload)
    return bytes(out)


def verify_legolas_binary(data: bytes) -> Dict[str, Any]:
    """Verify header, length, and SHA-256 of a ``LEGLSV01`` binary bundle."""
    if len(data) < 76:
        raise ValueError("LEGLSV01 bundle too short")
    if data[:8] != LEGOLAS_BINARY_MAGIC:
        raise ValueError("invalid LEGLSV01 magic header")
    stored_sha = data[8:72].decode("ascii")
    payload_len = struct.unpack("<I", data[72:76])[0]
    if len(data) != 76 + payload_len:
        raise ValueError(f"payload length mismatch: header={payload_len}, actual={len(data) - 76}")
    payload = data[76:]
    computed_sha = sha256_hex(payload)
    if stored_sha != computed_sha:
        raise ValueError(f"LEGLSV01 SHA-256 mismatch: stored={stored_sha}, computed={computed_sha}")
    return {"payload_sha256": computed_sha, "bundle_sha256": sha256_hex(data), "size": len(data)}


def encode_legolas_json_bundle(model: Dict[str, Any]) -> str:
    """Encode a normalized model dict into a ``LEGOLAS-V1`` JSON bundle."""
    json_ensembles = {
        ens["nucleus"]: {
            "nucleus": ens["nucleus"],
            "activation": ens["activation"],
            "output_mean": ens["output_mean"],
            "output_scale": ens["output_scale"],
            "members": ens["members"],
            "weights_trained": ens["weights_trained"],
        }
        for _, ens in model["ensembles"]
    }
    rust_model = {
        "aev_config": model["aev_config"],
        "ensembles": json_ensembles,
        "metadata": model["metadata"],
    }
    compact_model = json.dumps(rust_model, separators=(",", ":"))
    payload_sha = sha256_hex(compact_model.encode("utf-8"))
    bundle = {
        "format": LEGOLAS_BUNDLE_FORMAT_V1,
        "weights_trained": model["metadata"]["weights_trained"],
        "weights_provenance": model["metadata"]["weights_provenance"],
        "payload_sha256": payload_sha,
        "model": rust_model,
    }
    return json.dumps(bundle, indent=2) + "\n"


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
        "format_version": LEGOLAS_BUNDLE_FORMAT_V1,
        "expected_sha256": sha256_hex(bundle_bytes),
        "filename": filename,
        "max_bytes": MAX_LEGOLAS_BUNDLE_BYTES,
        "license": license_str,
        "source_url": source_url,
    }


def _make_synthetic_spec(weights_trained: bool = True, provenance: str = "synthetic-selftest-ckpt") -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    aev = {
        "r_cut_radial": 5.2,
        "r_cut_angular": 3.5,
        "eta_radial": [16.0],
        "rs_radial": [1.0],
        "eta_angular": [8.0],
        "rs_angular": [1.0],
        "zeta_angular": [16.0],
        "theta_s_angular": [0.5],
        "angular_formula": "TorchAniAcos095",
    }
    aev_dim = 5 * 1 + 15 * 1  # 20
    hidden = 4
    w0 = [round((i + 1) * 0.001, 6) for i in range(aev_dim * hidden)]
    b0 = [0.0] * hidden
    w1 = [0.01, -0.02, 0.03, -0.01]
    b1 = [0.0]
    spec = {
        "metadata": {
            "model_name": "legolas-selftest-backbone",
            "provenance": "offline self-test synthetic checkpoint",
            "license": "MIT",
            "ferric_version": "0.21.0",
            "weights_trained": weights_trained,
            "weights_provenance": provenance,
        },
        "aev_config": aev,
        "ensembles": {
            "CA": {
                "activation": {"Celu": {"alpha": 0.1}},
                "output_mean": 55.5,
                "output_scale": 5.5,
                "weights_trained": weights_trained,
                "members": [
                    {
                        "layers": [
                            {"in_dim": aev_dim, "out_dim": hidden, "weights": "ca_l0_w", "biases": b0},
                            {"in_dim": hidden, "out_dim": 1, "weights": w1, "biases": b1},
                        ]
                    }
                ],
            }
        },
    }
    return spec, {"ca_l0_w": w0}


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. NPZ round-trip conversion + LEGLSV01 verification
        spec, tensors = _make_synthetic_spec()
        npz_path = os.path.join(tmp, "ckpt.npz")
        with zipfile.ZipFile(npz_path, "w") as zf:
            zf.writestr("spec.json", json.dumps(spec))
            for k, v in tensors.items():
                zf.writestr(f"{k}.npy", _write_npy_f64(v))
        loaded_spec, loaded_tensors = load_spec_and_tensors(npz_path)
        norm = normalize_model_spec(loaded_spec, loaded_tensors)
        bin_bytes = encode_legolas_binary(norm)
        info = verify_legolas_binary(bin_bytes)
        assert info["size"] == len(bin_bytes)

        # 2. Tamper rejection
        tampered = bytearray(bin_bytes)
        tampered[-1] ^= 0xFF
        try:
            verify_legolas_binary(bytes(tampered))
            raise AssertionError("tampered LEGLSV01 bundle must fail verification")
        except ValueError:
            pass

        # 3. JSON bundle + manifest generation
        json_text = encode_legolas_json_bundle(norm)
        parsed = json.loads(json_text)
        assert parsed["format"] == LEGOLAS_BUNDLE_FORMAT_V1
        compact_model = json.dumps(parsed["model"], separators=(",", ":"))
        assert parsed["payload_sha256"] == sha256_hex(compact_model.encode("utf-8"))
        manifest = build_manifest(
            "legolas-selftest",
            "LegolasBackbone",
            "legolas_selftest.bin",
            bin_bytes,
            "MIT",
            "https://github.com/roitberg-group/legolas",
        )
        assert manifest["expected_sha256"] == info["bundle_sha256"]

        # 4. Untrained provenance guard must fail closed when weights_trained=True
        bad_spec, bad_tensors = _make_synthetic_spec(
            weights_trained=True, provenance=UNTRAINED_PROVENANCE
        )
        try:
            normalize_model_spec(bad_spec, bad_tensors)
            raise AssertionError("untrained provenance with weights_trained=True must fail")
        except ValueError:
            pass

    print(
        f"convert_legolas_weights.py --self-test PASSED "
        f"(bytes={info['size']}, sha256={info['bundle_sha256'][:16]}...)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Input LEGOLAS checkpoint JSON or NPZ file")
    parser.add_argument("--output-bin", help="Output LEGLSV01 binary bundle path")
    parser.add_argument("--output-json", help="Optional output LEGOLAS-V1 JSON bundle path")
    parser.add_argument("--manifest", help="Optional output LazyModelSpec JSON manifest path")
    parser.add_argument("--model-id", default="legolas-backbone-v1")
    parser.add_argument("--kind", default="LegolasBackbone")
    parser.add_argument("--license", default="MIT")
    parser.add_argument("--source-url", default="https://github.com/roitberg-group/legolas")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.input:
        parser.error("--input is required unless --self-test is set")

    spec, tensors = load_spec_and_tensors(args.input)
    norm = normalize_model_spec(spec, tensors)
    bin_bytes = encode_legolas_binary(norm)
    info = verify_legolas_binary(bin_bytes)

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
            fh.write(encode_legolas_json_bundle(norm))

    print(
        f"converted LEGOLAS bundle: bytes={info['size']} sha256={info['bundle_sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
