#!/usr/bin/env python3
"""Clean-room PyTorch/MPS training, ONMR v2 HOSE building, parity verification, and
held-out ablation benchmarking for FERRIC small-molecule 13C/1H chemical shift predictors.

Usage:
    uv run --with torch --with numpy scripts/build_nmr_shift_models.py \
      --features-dir <features_dir> \
      --gnn-engine-manifest <path/to/Cargo.toml> \
      --target-dir <cargo_target_dir> \
      --scratch-dir <scratch_dir> \
      --out-bundle crates/nmr-core/data/nmr_gnn_v1.bin \
      --out-hose crates/nmr-core/data/nmr_hose_v2.onmr

Provenance & Literature Citations:
- Experimental dataset: NMRShiftDB2 (`nmrshiftdb2withsignals.sd`), strictly filtered to
  experimental records (all records with calculated-spectrum tags such as `Program`,
  `NMRProgram`, `NMRMethod`, `NMRBasisSet`, `GeomMethod`, `GeomBasisSet` are rejected).
- Graph Isomorphism Network with Edge features (GINE):
  Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V. & Leskovec, J. (2020).
  Strategies for Pre-training Graph Neural Networks. ICLR 2020.
- Deep graph neural network NMR chemical shift & uncertainty prediction:
  Jonas, E. & Kuhn, S. (2019). Rapid prediction of NMR spectral properties with quantified
  uncertainty. J. Cheminform. 11, 50.
- Jumping-Knowledge readout:
  Xu, K., Hu, W., Leskovec, J. & Jegelka, S. (2019). How Powerful are Graph Neural
  Networks? ICLR 2019.
- HOSE topological sphere codes:
  Bremser, W. (1978). HOSE - a novel substructure code. Anal. Chim. Acta 103(4), 355-365.
- Heteroscedastic Deep Ensembles:
  Nix, D. A. & Weigend, A. S. (1994). IEEE ICNN; Lakshminarayanan, B., Pritzel, A. &
  Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep
  Ensembles. NeurIPS 2017.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import pathlib
import random
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODE_FEAT_DIM = 44
EDGE_FEAT_DIM = 14
SOLVENT_DIM = 7
SIGMA_FLOOR = 1e-3
LAYER_NORM_EPS = 1e-5

FERRIC_NMRGNN_MAGIC = b"FNMRGN01"
FERRIC_NMRGNN_VERSION = 1
FLAG_WEIGHTS_TRAINED = 1

SOLVENT_NAMES = [
    "CDCl3",
    "DMSO-d6",
    "CD3OD",
    "D2O",
    "Acetone-d6",
    "C6D6",
    "Other",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fnv1a_code_hash(nucleus: str, code: str) -> int:
    """32-bit FNV-1a hash of `"{nucleus}:{code}"` matching `nmr_predict::fnv1a_code_hash`."""
    h = 0x811C9DC5
    for b in f"{nucleus}:{code}".encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


# ============================================================================
# ONMR v2 Binary Reader & HOSE Evaluation
# ============================================================================


@dataclass
class OnmrTablesPy:
    c13: Dict[int, Tuple[float, float, int]]
    h1: Dict[int, Tuple[float, float, int]]
    solv_c13: Optional[Dict[int, Tuple[float, float, int]]]
    solv_h1: Optional[Dict[int, Tuple[float, float, int]]]


def read_onmr_tables(path: pathlib.Path) -> OnmrTablesPy:
    """Read ONMR v1/v2 binary buffer into fast hash->(shift, sd, count) dicts."""
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"ONMR":
        raise ValueError(f"Not an ONMR file: {path}")
    version = struct.unpack_from("<I", data, 4)[0]
    parts = 4 if version == 2 else 2
    counts = [struct.unpack_from("<I", data, 8 + 4 * k)[0] for k in range(parts)]
    at = 8 + 4 * parts
    parsed: List[Dict[int, Tuple[float, float, int]]] = []
    for count in counts:
        hashes = np.frombuffer(data, dtype="<u4", count=count, offset=at)
        at += 4 * count
        shifts = np.frombuffer(data, dtype="<i2", count=count, offset=at).astype(np.float64) / 100.0
        at += 2 * count
        sds = np.frombuffer(data, dtype="<u2", count=count, offset=at).astype(np.float64) / 100.0
        at += 2 * count
        cnts = np.frombuffer(data, dtype="<u2", count=count, offset=at)
        at += 2 * count
        d: Dict[int, Tuple[float, float, int]] = {}
        for h, sh, sd, cnt in zip(hashes.tolist(), shifts.tolist(), sds.tolist(), cnts.tolist()):
            d[h] = (sh, sd, cnt)
        parsed.append(d)
    return OnmrTablesPy(
        c13=parsed[0],
        h1=parsed[1],
        solv_c13=parsed[2] if parts == 4 else None,
        solv_h1=parsed[3] if parts == 4 else None,
    )


def lookup_hose_for_records(
    records: Sequence[Dict[str, Any]],
    tables: OnmrTablesPy,
    nucleus: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query ONMR v2 tables for every target atom in `records`, matching `nmr_predict.rs`.

    Returns `(mus, sds, counts, levels)`.
    """
    main_t = tables.c13 if nucleus == "13C" else tables.h1
    solv_t = tables.solv_c13 if nucleus == "13C" else tables.solv_h1
    targets_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    hose_key = "c13_hose_hashes" if nucleus == "13C" else "h1_hose_hashes"

    mus: List[float] = []
    sds: List[float] = []
    counts: List[int] = []
    levels: List[int] = []

    for rec in records:
        hose_by_hi = {e["heavy_idx"]: e for e in rec[hose_key]}
        use_solv = solv_t is not None and int(rec["solvent_idx"]) < 6
        for hi, _ in rec[targets_key]:
            entry = hose_by_hi.get(hi)
            hit = None
            if entry is not None:
                base_h = entry["base_hashes"]
                solv_h = entry["solvent_hashes"]
                for level in range(6, -1, -1):
                    bh = base_h[level]
                    res = main_t.get(bh)
                    if res is not None:
                        if use_solv:
                            sres = solv_t.get(solv_h[level])  # type: ignore[union-attr]
                            if sres is not None and (sres[2] >= 2 or res[2] < 2):
                                hit = (sres[0], sres[1], sres[2], level)
                                break
                        hit = (res[0], res[1], res[2], level)
                        break
            if hit is None:
                mus.append(float("nan"))
                sds.append(float("nan"))
                counts.append(0)
                levels.append(-1)
            else:
                mus.append(hit[0])
                sds.append(hit[1])
                counts.append(hit[2])
                levels.append(hit[3])

    return (
        np.asarray(mus, dtype=np.float64),
        np.asarray(sds, dtype=np.float64),
        np.asarray(counts, dtype=np.int32),
        np.asarray(levels, dtype=np.int32),
    )


# ============================================================================
# PyTorch GINE + Jumping Knowledge Dual-Head Model (Matches `nmr_gnn.rs`)
# ============================================================================


def quantize_dequantize_ste(w: torch.Tensor) -> torch.Tensor:
    """Straight-through symmetric per-row int8 quantization matching `QuantLinear`."""
    with torch.no_grad():
        max_abs = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
        w_q = q * scale
    return w + (w_q - w).detach()


def apply_linear(layer: nn.Linear, x: torch.Tensor, qat: bool) -> torch.Tensor:
    if not qat:
        return F.linear(x, layer.weight, layer.bias)
    w_eff = quantize_dequantize_ste(layer.weight)
    return F.linear(x, w_eff, layer.bias)


class GineLayerModule(nn.Module):
    """Single residual GINE layer (Hu et al. ICLR 2020) matching `nmr_gnn::GineLayer`."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(()))
        self.edge_enc = nn.Linear(EDGE_FEAT_DIM, hidden_dim)
        self.mlp1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.mlp2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        edge_emb = apply_linear(self.edge_enc, edge_attr, qat)
        if edge_attr.shape[0] > 0:
            msg = F.relu(h[src] + edge_emb)
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        comb = (1.0 + self.eps) * h + agg
        z1 = F.silu(self.norm1(apply_linear(self.mlp1, comb, qat)))
        z2 = self.norm2(apply_linear(self.mlp2, z1, qat))
        return h + z2


class GineMemberModel(nn.Module):
    """GINE network with Jumping-Knowledge `[h_L || h_2 || solvent_onehot]` dual head."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 6,
        init_mu_bias: float = 0.0,
        init_mu_w_std: Optional[float] = None,
        init_sig_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.node_enc = nn.Linear(NODE_FEAT_DIM, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.layers = nn.ModuleList([GineLayerModule(hidden_dim) for _ in range(num_layers)])
        jk_dim = 2 * hidden_dim + SOLVENT_DIM
        self.head_fc1 = nn.Linear(jk_dim, hidden_dim)
        self.head_norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.head_fc2 = nn.Linear(hidden_dim, 2)
        with torch.no_grad():
            if init_mu_w_std is not None:
                self.head_fc2.weight[0].normal_(0.0, init_mu_w_std)
            self.head_fc2.bias[0] = float(init_mu_bias)
            self.head_fc2.bias[1] = float(init_sig_bias)

    def forward(
        self,
        x_node: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
        node_solvent: torch.Tensor,
        qat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.node_norm(apply_linear(self.node_enc, x_node, qat)))
        h_2 = h
        jk_tap = 1 if self.num_layers >= 2 else 0
        for l_idx, layer in enumerate(self.layers):
            h = layer(h, src, dst, edge_attr, qat=qat)
            if l_idx == jk_tap:
                h_2 = h
        jk = torch.cat([h, h_2, node_solvent], dim=-1)
        head_h = F.silu(self.head_norm(apply_linear(self.head_fc1, jk, qat)))
        out = apply_linear(self.head_fc2, head_h, qat)
        mu = out[:, 0]
        sigma = F.softplus(out[:, 1]) + SIGMA_FLOOR
        return mu, sigma


# ============================================================================
# FERRIC_NMRGNN_V1 Quantization & Binary Codec (Matches `nmr_gnn.rs`)
# ============================================================================


def quantize_linear_params(weight: np.ndarray, bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row symmetric int8 quantization matching `QuantLinear::quantize_from_f32`."""
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    scaled = w / scales[:, None]
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    q_i8 = np.clip(rounded, -127.0, 127.0).astype(np.int8)
    return q_i8, scales, b


def _write_quant_linear(buf: bytearray, layer: nn.Linear) -> None:
    w = layer.weight.detach().cpu().numpy().astype(np.float32)
    b = layer.bias.detach().cpu().numpy().astype(np.float32)
    q_i8, scales, bias = quantize_linear_params(w, b)
    out_dim, in_dim = w.shape
    buf.extend(struct.pack("<HH", out_dim, in_dim))
    buf.extend(q_i8.tobytes())
    buf.extend(scales.astype("<f4").tobytes())
    buf.extend(bias.astype("<f4").tobytes())


def _write_layer_norm(buf: bytearray, ln: nn.LayerNorm) -> None:
    gamma = ln.weight.detach().cpu().numpy().astype("<f4")
    beta = ln.bias.detach().cpu().numpy().astype("<f4")
    dim = gamma.shape[0]
    buf.extend(struct.pack("<H", dim))
    buf.extend(gamma.tobytes())
    buf.extend(beta.tobytes())


def _write_ensemble(
    buf: bytearray,
    members: Sequence[GineMemberModel],
    hidden_dim: int,
    num_layers: int,
    sigma_scale: float,
) -> None:
    buf.extend(struct.pack("<HHHf", len(members), hidden_dim, num_layers, float(sigma_scale)))
    for m in members:
        _write_quant_linear(buf, m.node_enc)
        _write_layer_norm(buf, m.node_norm)
        for layer in m.layers:
            buf.extend(struct.pack("<f", float(layer.eps.detach().cpu().item())))
            _write_quant_linear(buf, layer.edge_enc)
            _write_quant_linear(buf, layer.mlp1)
            _write_layer_norm(buf, layer.norm1)
            _write_quant_linear(buf, layer.mlp2)
            _write_layer_norm(buf, layer.norm2)
        _write_quant_linear(buf, m.head_fc1)
        _write_layer_norm(buf, m.head_norm)
        _write_quant_linear(buf, m.head_fc2)


def serialize_ferric_nmrgnn_v1(
    metadata: Dict[str, Any],
    c13_members: Sequence[GineMemberModel],
    c13_sigma_scale: float,
    h1_members: Sequence[GineMemberModel],
    h1_sigma_scale: float,
) -> bytes:
    """Serialize trained 13C and 1H ensembles to `FERRIC_NMRGNN_V1` bytes with SHA-256."""
    payload = bytearray()
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    payload.extend(struct.pack("<I", len(meta_bytes)))
    payload.extend(meta_bytes)
    _write_ensemble(
        payload,
        c13_members,
        c13_members[0].hidden_dim,
        c13_members[0].num_layers,
        c13_sigma_scale,
    )
    _write_ensemble(
        payload,
        h1_members,
        h1_members[0].hidden_dim,
        h1_members[0].num_layers,
        h1_sigma_scale,
    )
    digest = hashlib.sha256(bytes(payload)).digest()
    out = bytearray()
    out.extend(FERRIC_NMRGNN_MAGIC)
    out.extend(struct.pack("<III", FERRIC_NMRGNN_VERSION, FLAG_WEIGHTS_TRAINED, len(payload)))
    out.extend(digest)
    out.extend(payload)
    return bytes(out)


def _read_quant_linear_into(buf: bytes, pos: int, layer: nn.Linear) -> int:
    out_dim, in_dim = struct.unpack_from("<HH", buf, pos)
    pos += 4
    n_w = out_dim * in_dim
    q_i8 = np.frombuffer(buf, dtype=np.int8, count=n_w, offset=pos).reshape(out_dim, in_dim)
    pos += n_w
    scales = np.frombuffer(buf, dtype="<f4", count=out_dim, offset=pos)
    pos += 4 * out_dim
    bias = np.frombuffer(buf, dtype="<f4", count=out_dim, offset=pos)
    pos += 4 * out_dim
    w_deq = (q_i8.astype(np.float32) * scales[:, None]).astype(np.float32)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(w_deq.copy()))
        layer.bias.copy_(torch.from_numpy(bias.astype(np.float32).copy()))
    return pos


def _read_layer_norm_into(buf: bytes, pos: int, ln: nn.LayerNorm) -> int:
    dim = struct.unpack_from("<H", buf, pos)[0]
    pos += 2
    gamma = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos)
    pos += 4 * dim
    beta = np.frombuffer(buf, dtype="<f4", count=dim, offset=pos)
    pos += 4 * dim
    with torch.no_grad():
        ln.weight.copy_(torch.from_numpy(gamma.astype(np.float32).copy()))
        ln.bias.copy_(torch.from_numpy(beta.astype(np.float32).copy()))
    return pos


def _read_ensemble(buf: bytes, pos: int) -> Tuple[List[GineMemberModel], float, int]:
    n_members, hidden_dim, num_layers, sigma_scale = struct.unpack_from("<HHHf", buf, pos)
    pos += 10
    members: List[GineMemberModel] = []
    for _ in range(n_members):
        m = GineMemberModel(hidden_dim, num_layers)
        pos = _read_quant_linear_into(buf, pos, m.node_enc)
        pos = _read_layer_norm_into(buf, pos, m.node_norm)
        for layer in m.layers:
            eps = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
            with torch.no_grad():
                layer.eps.fill_(eps)
            pos = _read_quant_linear_into(buf, pos, layer.edge_enc)
            pos = _read_quant_linear_into(buf, pos, layer.mlp1)
            pos = _read_layer_norm_into(buf, pos, layer.norm1)
            pos = _read_quant_linear_into(buf, pos, layer.mlp2)
            pos = _read_layer_norm_into(buf, pos, layer.norm2)
        pos = _read_quant_linear_into(buf, pos, m.head_fc1)
        pos = _read_layer_norm_into(buf, pos, m.head_norm)
        pos = _read_quant_linear_into(buf, pos, m.head_fc2)
        m.eval()
        members.append(m)
    return members, float(sigma_scale), pos


def decode_ferric_nmrgnn_v1_bytes(
    raw: bytes,
) -> Tuple[Dict[str, Any], List[GineMemberModel], float, List[GineMemberModel], float]:
    if len(raw) < 52 or raw[:8] != FERRIC_NMRGNN_MAGIC:
        raise ValueError("Invalid FERRIC_NMRGNN_V1 magic")
    version, flags, payload_len = struct.unpack_from("<III", raw, 8)
    if version != FERRIC_NMRGNN_VERSION:
        raise ValueError(f"Unsupported version {version}")
    if (flags & FLAG_WEIGHTS_TRAINED) == 0:
        raise ValueError("Bundle marked untrained")
    expected_digest = raw[20:52]
    payload = raw[52:]
    if len(payload) != payload_len:
        raise ValueError("Payload length mismatch")
    actual_digest = hashlib.sha256(payload).digest()
    if actual_digest != expected_digest:
        raise ValueError("SHA-256 digest mismatch")
    meta_len = struct.unpack_from("<I", payload, 0)[0]
    pos = 4
    metadata = json.loads(payload[pos : pos + meta_len].decode("utf-8"))
    pos += meta_len
    c13_members, c13_scale, pos = _read_ensemble(payload, pos)
    h1_members, h1_scale, pos = _read_ensemble(payload, pos)
    if pos != len(payload):
        raise ValueError(f"Trailing {len(payload) - pos} bytes")
    return metadata, c13_members, c13_scale, h1_members, h1_scale


def read_ferric_nmrgnn_v1(
    path: pathlib.Path,
) -> Tuple[Dict[str, Any], List[GineMemberModel], float, List[GineMemberModel], float]:
    return decode_ferric_nmrgnn_v1_bytes(path.read_bytes())


# ============================================================================
# Dataset Loading, Zero-Leakage Splits & Fast Batching
# ============================================================================


@dataclass
class ExportedDataset:
    x_node: np.ndarray        # [total_nodes, 44] float32
    edge_index: np.ndarray    # [total_edges, 2] int32
    edge_attr: np.ndarray     # [total_edges, 14] float32
    records: List[Dict[str, Any]]
    meta: Dict[str, Any]
    # Pre-extracted per-record slices for fast collation
    rec_n: np.ndarray
    rec_e: np.ndarray
    rec_no: np.ndarray
    rec_eo: np.ndarray
    rec_solv: np.ndarray


def load_exported_dataset(features_dir: pathlib.Path) -> ExportedDataset:
    meta = json.loads((features_dir / "meta.json").read_text(encoding="utf-8"))
    x_node = np.fromfile(features_dir / "x_node.bin", dtype="<f4").reshape(-1, NODE_FEAT_DIM)
    edge_index = np.fromfile(features_dir / "edge_index.bin", dtype="<i4").reshape(-1, 2)
    edge_attr = np.fromfile(features_dir / "edge_attr.bin", dtype="<f4").reshape(-1, EDGE_FEAT_DIM)
    records: List[Dict[str, Any]] = []
    with (features_dir / "records.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    rec_n = np.array([r["n_heavy"] for r in records], dtype=np.int64)
    rec_e = np.array([r["n_edges"] for r in records], dtype=np.int64)
    rec_no = np.array([r["node_offset"] for r in records], dtype=np.int64)
    rec_eo = np.array([r["edge_offset"] for r in records], dtype=np.int64)
    rec_solv = np.array([min(r["solvent_idx"], SOLVENT_DIM - 1) for r in records], dtype=np.int64)
    return ExportedDataset(
        x_node=x_node,
        edge_index=edge_index,
        edge_attr=edge_attr,
        records=records,
        meta=meta,
        rec_n=rec_n,
        rec_e=rec_e,
        rec_no=rec_no,
        rec_eo=rec_eo,
        rec_solv=rec_solv,
    )


def make_disjoint_splits(
    records: Sequence[Dict[str, Any]],
    group_key: str,
    seed: int = 20260419,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
) -> Tuple[List[int], List[int], List[int], Dict[str, set]]:
    """Deterministic 80/10/10 split grouped by `group_key` with strict disjoint assertions."""
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, rec in enumerate(records):
        key = str(rec[group_key]).strip()
        if not key:
            raise ValueError(f"Empty {group_key!r} on record {idx}")
        groups[key].append(idx)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n_total = len(records)
    n_train_target = int(round(n_total * train_frac))
    n_val_target = int(round(n_total * val_frac))

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    train_keys, val_keys, test_keys = set(), set(), set()

    for k in keys:
        idxs = groups[k]
        if len(train_idx) < n_train_target:
            train_idx.extend(idxs)
            train_keys.add(k)
        elif len(val_idx) < n_val_target:
            val_idx.extend(idxs)
            val_keys.add(k)
        else:
            test_idx.extend(idxs)
            test_keys.add(k)

    assert len(train_keys & val_keys) == 0, f"Overlap train/val on {group_key}"
    assert len(train_keys & test_keys) == 0, f"Overlap train/test on {group_key}"
    assert len(val_keys & test_keys) == 0, f"Overlap val/test on {group_key}"
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    return train_idx, val_idx, test_idx, {
        "train_keys": train_keys,
        "val_keys": val_keys,
        "test_keys": test_keys,
    }


def make_batches(
    ds: ExportedDataset,
    rec_indices: Sequence[int],
    nucleus: str,
    batch_size: int = 128,
    shuffle: bool = False,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, torch.Tensor]]:
    """Collate graph batches cleanly using preallocated numpy buffers."""
    t_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    valid_indices = [i for i in rec_indices if len(ds.records[i][t_key]) > 0]
    if shuffle:
        valid_indices = list(valid_indices)
        (rng or random).shuffle(valid_indices)

    eye_solv = np.eye(SOLVENT_DIM, dtype=np.float32)
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(valid_indices), batch_size):
        chunk = valid_indices[start : start + batch_size]
        tot_n = int(ds.rec_n[chunk].sum())
        tot_e = int(ds.rec_e[chunk].sum())

        x_buf = np.empty((tot_n, NODE_FEAT_DIM), dtype=np.float32)
        solv_buf = np.empty((tot_n, SOLVENT_DIM), dtype=np.float32)
        src_buf = np.empty(tot_e, dtype=np.int64)
        dst_buf = np.empty(tot_e, dtype=np.int64)
        ea_buf = np.empty((tot_e, EDGE_FEAT_DIM), dtype=np.float32)
        target_nodes: List[int] = []
        target_vals: List[float] = []

        nb = 0
        eb = 0
        for ri in chunk:
            n = int(ds.rec_n[ri])
            e = int(ds.rec_e[ri])
            no = int(ds.rec_no[ri])
            eo = int(ds.rec_eo[ri])
            x_buf[nb : nb + n] = ds.x_node[no : no + n]
            solv_buf[nb : nb + n] = eye_solv[ds.rec_solv[ri]]
            if e > 0:
                ei = ds.edge_index[eo : eo + e]
                src_buf[eb : eb + e] = ei[:, 0] + nb
                dst_buf[eb : eb + e] = ei[:, 1] + nb
                ea_buf[eb : eb + e] = ds.edge_attr[eo : eo + e]
            for hi, val in ds.records[ri][t_key]:
                target_nodes.append(nb + hi)
                target_vals.append(val)
            nb += n
            eb += e

        batches.append(
            {
                "x": torch.from_numpy(x_buf),
                "src": torch.from_numpy(src_buf),
                "dst": torch.from_numpy(dst_buf),
                "ea": torch.from_numpy(ea_buf),
                "solv": torch.from_numpy(solv_buf),
                "tnode": torch.tensor(target_nodes, dtype=torch.int64),
                "tval": torch.tensor(target_vals, dtype=torch.float32),
            }
        )
    return batches


HOSE_FUSION_CONFIG: Dict[str, Any] = {
    "min_sphere_level": 4,
    "min_count": 2,
    "nu0": 2.0,
    "sigma_prior": {
        "13C": {"6": 1.0, "5": 1.5, "4": 2.5},
        "1H": {"6": 0.12, "5": 0.18, "4": 0.28},
    },
    "sigma_floor": {"13C": 0.50, "1H": 0.06},
    "posterior_predictive_factor": "1 + 1/n",
    "disagreement_variance_inflation": True,
}


def predict_ensemble_on_records(
    ds: ExportedDataset,
    rec_indices: Sequence[int],
    nucleus: str,
    members: Sequence[GineMemberModel],
    sigma_scale: float,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Run ensemble forward pass in deterministic record/target order.

    Returns `(y_true, mu_ens, sd_ens, aleatoric_var_raw, epistemic_var, meta_pairs)` where
    `aleatoric_var_raw` is unscaled `mean(sigma_k^2)` and `sd_ens = sqrt(s^2 * aleatoric_var_raw + epistemic_var)`.
    """
    t_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    batches = make_batches(ds, rec_indices, nucleus, batch_size=batch_size, shuffle=False)
    for m in members:
        m.to(device)
        m.eval()

    all_y: List[np.ndarray] = []
    all_mu_ens: List[np.ndarray] = []
    all_sd_ens: List[np.ndarray] = []
    all_alea_raw: List[np.ndarray] = []
    all_epistemic: List[np.ndarray] = []

    with torch.no_grad():
        for b in batches:
            x = b["x"].to(device)
            src = b["src"].to(device)
            dst = b["dst"].to(device)
            ea = b["ea"].to(device)
            solv = b["solv"].to(device)
            tnode = b["tnode"].to(device)
            y = b["tval"].numpy().astype(np.float64)

            mus = []
            sigs = []
            for m in members:
                mu, sig = m(x, src, dst, ea, solv, qat=False)
                mus.append(mu[tnode].cpu().numpy().astype(np.float64))
                sigs.append(sig[tnode].cpu().numpy().astype(np.float64))

            mus_arr = np.stack(mus, axis=0)
            sigs_arr = np.stack(sigs, axis=0)
            mu_ens = np.mean(mus_arr, axis=0)
            aleatoric_var_raw = np.mean(sigs_arr ** 2, axis=0)
            epistemic_var = np.mean((mus_arr - mu_ens[None, :]) ** 2, axis=0)
            sd_ens = np.sqrt((sigma_scale ** 2) * aleatoric_var_raw + epistemic_var)

            all_y.append(y)
            all_mu_ens.append(mu_ens)
            all_sd_ens.append(sd_ens)
            all_alea_raw.append(aleatoric_var_raw)
            all_epistemic.append(epistemic_var)

    meta_pairs: List[Tuple[int, int]] = []
    for ri in rec_indices:
        rec = ds.records[ri]
        for hi, _ in rec[t_key]:
            meta_pairs.append((ri, hi))

    if not all_y:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, empty, meta_pairs

    return (
        np.concatenate(all_y, axis=0),
        np.concatenate(all_mu_ens, axis=0),
        np.concatenate(all_sd_ens, axis=0),
        np.concatenate(all_alea_raw, axis=0),
        np.concatenate(all_epistemic, axis=0),
        meta_pairs,
    )


# ============================================================================
# Training & Calibration
# ============================================================================


def train_single_member(
    ds: ExportedDataset,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    nucleus: str,
    hidden_dim: int,
    num_layers: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[GineMemberModel, float]:
    set_seed(seed)
    t_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    train_vals = [v for i in train_idx for _, v in ds.records[i][t_key]]
    init_bias = float(np.mean(train_vals)) if train_vals else 0.0
    init_w_std = (2.5 / math.sqrt(hidden_dim)) if nucleus == "13C" else (0.5 / math.sqrt(hidden_dim))
    init_sig_bias = 0.0 if nucleus == "13C" else -2.0

    model = GineMemberModel(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        init_mu_bias=init_bias,
        init_mu_w_std=init_w_std,
        init_sig_bias=init_sig_bias,
    ).to(device)

    no_decay = [
        p
        for n, p in model.named_parameters()
        if ("bias" in n or "norm" in n or "head_fc2" in n or "eps" in n)
    ]
    decay = [
        p
        for n, p in model.named_parameters()
        if not ("bias" in n or "norm" in n or "head_fc2" in n or "eps" in n)
    ]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr * 0.25,
    )

    val_batches = make_batches(ds, val_idx, nucleus, batch_size=256, shuffle=False)
    n_steps_per_ep = max(1, len(make_batches(ds, train_idx, nucleus, batch_size=batch_size, shuffle=False)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=n_steps_per_ep,
        pct_start=0.12,
        div_factor=10.0,
        final_div_factor=100.0,
    )

    huber_beta = 1.0 if nucleus == "13C" else 0.10
    nll_weight = 0.10
    student_t_nu = 5.0

    rng = random.Random(seed)
    best_val_mae = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_qat_val_mae = float("inf")
    best_qat_state: Optional[Dict[str, torch.Tensor]] = None
    qat_start = max(1, int(epochs * 0.75))

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        use_qat = ep >= qat_start
        train_batches = make_batches(ds, train_idx, nucleus, batch_size=batch_size, shuffle=True, rng=rng)
        total_loss = 0.0
        total_n = 0
        for b in train_batches:
            x = b["x"].to(device)
            src = b["src"].to(device)
            dst = b["dst"].to(device)
            ea = b["ea"].to(device)
            solv = b["solv"].to(device)
            tnode = b["tnode"].to(device)
            tval = b["tval"].to(device)

            optimizer.zero_grad(set_to_none=True)
            mu, sigma = model(x, src, dst, ea, solv, qat=use_qat)
            p_mu = mu[tnode]
            p_sig = sigma[tnode]
            loss_mu = F.smooth_l1_loss(p_mu, tval, beta=huber_beta)
            loss_sig = (
                0.5 * (student_t_nu + 1.0)
                * torch.log1p(((tval - p_mu.detach()) ** 2) / (student_t_nu * (p_sig ** 2 + 1e-6)))
                + torch.log(p_sig)
            )
            loss = loss_mu + nll_weight * loss_sig.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            n_t = int(tval.numel())
            total_loss += float(loss.item()) * n_t
            total_n += n_t

        model.eval()
        val_abs_sum = 0.0
        val_sq_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for b in val_batches:
                mu, _ = model(
                    b["x"].to(device),
                    b["src"].to(device),
                    b["dst"].to(device),
                    b["ea"].to(device),
                    b["solv"].to(device),
                    qat=use_qat,
                )
                err = mu[b["tnode"].to(device)] - b["tval"].to(device)
                val_abs_sum += float(torch.abs(err).sum().item())
                val_sq_sum += float((err ** 2).sum().item())
                val_n += int(err.numel())
        val_mae = val_abs_sum / max(val_n, 1)
        val_rmse = math.sqrt(val_sq_sum / max(val_n, 1))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if use_qat and val_mae < best_qat_val_mae:
            best_qat_val_mae = val_mae
            best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"  [{nucleus} seed={seed}] ep {ep:3d}/{epochs} "
                f"loss={total_loss/max(total_n,1):.4f} val_mae={val_mae:.4f} val_rmse={val_rmse:.4f} "
                f"qat={int(use_qat)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_qat_state is not None:
        model.load_state_dict(best_qat_state)
        final_val_mae = best_qat_val_mae
    else:
        model.load_state_dict(best_state)
        final_val_mae = best_val_mae
    model.cpu().eval()
    return model, final_val_mae


def calibrate_sigma_scale(
    ds: ExportedDataset,
    val_idx: Sequence[int],
    nucleus: str,
    members: Sequence[GineMemberModel],
    device: torch.device,
) -> float:
    """Optimize aleatoric `sigma_scale` on validation split using Student-t (nu=5) NLL
    matching `nmr_gnn.rs`: `sd_ens = sqrt(s^2 * aleatoric_var + epistemic_var)`."""
    y_val, mu_val, _, aleatoric_var, epistemic_var, _ = predict_ensemble_on_records(
        ds, val_idx, nucleus, members, sigma_scale=1.0, device=device
    )
    if len(y_val) == 0:
        return 1.0

    err2 = (y_val - mu_val) ** 2
    nu = 5.0
    best_s = 1.0
    best_nll = float("inf")
    for s in np.linspace(0.3, 3.0, 271):
        sd_s = np.sqrt((s ** 2) * aleatoric_var + epistemic_var)
        sd_s = np.maximum(sd_s, 1e-4)
        nll = float(np.mean(0.5 * (nu + 1.0) * np.log1p(err2 / (nu * (sd_s ** 2))) + np.log(sd_s)))
        if nll < best_nll:
            best_nll = nll
            best_s = float(s)
    return best_s


# ============================================================================
# Metrics, Ensemble Combination & Breakdown Reports
# ============================================================================


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_sd: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    n_total = int(len(y_true))
    n_cov = int(np.sum(valid))
    if n_cov == 0:
        return {"n_total": n_total, "n_covered": 0, "coverage": 0.0}
    yt = y_true[valid]
    yp = y_pred[valid]
    err = yp - yt
    abs_err = np.abs(err)
    out: Dict[str, Any] = {
        "n_total": n_total,
        "n_covered": n_cov,
        "coverage": float(n_cov / max(n_total, 1)),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "medae": float(np.median(abs_err)),
        "p95_ae": float(np.percentile(abs_err, 95)),
        "max_ae": float(np.max(abs_err)),
    }
    if y_sd is not None:
        sd = np.maximum(y_sd[valid], 1e-6)
        z = abs_err / sd
        out["cov_1sigma"] = float(np.mean(z <= 1.0))
        out["cov_2sigma"] = float(np.mean(z <= 2.0))
        out["mean_sigma"] = float(np.mean(sd))
        out["nll"] = float(np.mean(0.5 * np.log(2.0 * math.pi * sd ** 2) + 0.5 * (err / sd) ** 2))
    return out


def inverse_variance_combine(
    mu_gnn: np.ndarray,
    sd_gnn: np.ndarray,
    mu_hose: Optional[np.ndarray],
    sd_hose: Optional[np.ndarray],
    count_hose: Optional[np.ndarray],
    level_hose: Optional[np.ndarray],
    nucleus: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical-Bayes HOSE predictive SD + sphere/count gate + disagreement variance inflation."""
    if mu_hose is None or sd_hose is None or count_hose is None or level_hose is None:
        return mu_gnn, sd_gnn

    min_lv = int(HOSE_FUSION_CONFIG["min_sphere_level"])
    min_cnt = int(HOSE_FUSION_CONFIG["min_count"])
    nu0 = float(HOSE_FUSION_CONFIG["nu0"])
    prior_map = HOSE_FUSION_CONFIG["sigma_prior"][nucleus]
    sigma_floor = float(HOSE_FUSION_CONFIG["sigma_floor"][nucleus])

    valid = (
        np.isfinite(mu_hose)
        & np.isfinite(sd_hose)
        & (level_hose >= min_lv)
        & (count_hose >= min_cnt)
    )
    mu_out = mu_gnn.copy()
    sd_out = sd_gnn.copy()
    if np.any(valid):
        n_v = count_hose[valid].astype(np.float64)
        lv_v = level_hose[valid]
        sd_raw = sd_hose[valid]
        # Map sphere level (4, 5, 6) to empirical-Bayes prior SD
        sigma_prior = np.where(
            lv_v >= 6,
            float(prior_map["6"]),
            np.where(lv_v == 5, float(prior_map["5"]), float(prior_map["4"])),
        )
        var_hose_eff = (
            ((n_v - 1.0) * (sd_raw ** 2) + nu0 * (sigma_prior ** 2)) / ((n_v - 1.0) + nu0)
        ) * (1.0 + 1.0 / n_v) + (sigma_floor ** 2)

        inv_g = 1.0 / (np.maximum(sd_gnn[valid], 1e-4) ** 2)
        inv_h = 1.0 / var_hose_eff
        inv_sum = inv_g + inv_h
        w_g = inv_g / inv_sum
        w_h = inv_h / inv_sum

        mu_g_v = mu_gnn[valid]
        mu_h_v = mu_hose[valid]
        mu_out[valid] = w_g * mu_g_v + w_h * mu_h_v
        var_out = (1.0 / inv_sum) + w_g * w_h * ((mu_g_v - mu_h_v) ** 2)
        sd_out[valid] = np.sqrt(var_out)
    return mu_out, sd_out


def classify_atom_environment(ds: ExportedDataset, rec_idx: int, heavy_idx: int) -> str:
    rec = ds.records[rec_idx]
    row = ds.x_node[rec["node_offset"] + heavy_idx]
    if row[38] > 0.5:
        return "carbonyl"
    if row[29] > 0.5:
        return "aromatic"
    if row[26] > 0.5:
        return "sp2_alkene_other"
    if row[25] > 0.5:
        return "sp"
    if row[42] > 0.5:
        return "sp3_alpha_ONF"
    if row[0] > 0.5:
        return "sp3_aliphatic_C"
    return "heteroatom_attached"


def build_breakdown(
    ds: ExportedDataset,
    meta_pairs: Sequence[Tuple[int, int]],
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sd_pred: np.ndarray,
    nucleus: str,
) -> Dict[str, Any]:
    by_solvent: Dict[str, List[int]] = collections.defaultdict(list)
    by_class: Dict[str, List[int]] = collections.defaultdict(list)
    known_solv_idxs: List[int] = []
    ch_idxs: List[int] = []
    xh_idxs: List[int] = []
    for idx, (ri, hi) in enumerate(meta_pairs):
        rec = ds.records[ri]
        by_solvent[rec["solvent_name"]].append(idx)
        if int(rec["solvent_idx"]) < 6:
            known_solv_idxs.append(idx)
        by_class[classify_atom_environment(ds, ri, hi)].append(idx)
        if nucleus == "1H":
            if ds.x_node[rec["node_offset"] + hi, 0] > 0.5:
                ch_idxs.append(idx)
            else:
                xh_idxs.append(idx)

    solv_metrics = {}
    if known_solv_idxs:
        arr = np.array(known_solv_idxs, dtype=np.int64)
        solv_metrics["KNOWN_SOLVENTS_ALL (<6)"] = compute_metrics(y_true[arr], mu_pred[arr], sd_pred[arr])
    for k, idxs in sorted(by_solvent.items()):
        arr = np.array(idxs, dtype=np.int64)
        solv_metrics[k] = compute_metrics(y_true[arr], mu_pred[arr], sd_pred[arr])

    class_metrics = {}
    for k, idxs in sorted(by_class.items()):
        arr = np.array(idxs, dtype=np.int64)
        class_metrics[k] = compute_metrics(y_true[arr], mu_pred[arr], sd_pred[arr])

    out: Dict[str, Any] = {"by_solvent": solv_metrics, "by_class": class_metrics}
    if nucleus == "1H":
        h1_subsets: Dict[str, Any] = {
            "ALL_1H": compute_metrics(y_true, mu_pred, sd_pred),
        }
        if ch_idxs:
            arr = np.array(ch_idxs, dtype=np.int64)
            h1_subsets["1H_CH_non_labile"] = compute_metrics(y_true[arr], mu_pred[arr], sd_pred[arr])
        if xh_idxs:
            arr = np.array(xh_idxs, dtype=np.int64)
            h1_subsets["1H_XH_labile_OH_NH_SH"] = compute_metrics(y_true[arr], mu_pred[arr], sd_pred[arr])
        out["h1_subsets"] = h1_subsets
    return out


# ============================================================================
# Rust CLI Helpers (Train-only ONMR v2 & PyTorch-vs-Rust Forward Parity)
# ============================================================================


def run_rust_build_hose(
    manifest_path: pathlib.Path,
    target_dir: pathlib.Path,
    features_dir: pathlib.Path,
    train_keys_json: pathlib.Path,
    out_full_onmr: pathlib.Path,
    out_pruned_onmr: pathlib.Path,
) -> None:
    cmd = [
        "cargo",
        "+1.100.0",
        "run",
        "--release",
        "--manifest-path",
        str(manifest_path),
        "--target-dir",
        str(target_dir),
        "-p",
        "nmr-core",
        "--example",
        "export_nmrshiftdb_features",
        "--",
        "--build-hose",
        "--features-dir",
        str(features_dir),
        "--split-json",
        str(train_keys_json),
        "--out-onmr",
        str(out_full_onmr),
        "--out-pruned-onmr",
        str(out_pruned_onmr),
    ]
    print("Running Rust train-only ONMR v2 builder:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def verify_pytorch_vs_rust_parity(
    bundle_path: pathlib.Path,
    features_dir: pathlib.Path,
    ds: ExportedDataset,
    test_indices: Sequence[int],
    manifest_path: pathlib.Path,
    target_dir: pathlib.Path,
    scratch_dir: pathlib.Path,
    n_mols: int = 100,
    seed: int = 20260419,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    candidates = [i for i in test_indices if ds.records[i]["c13_targets"] or ds.records[i]["h1_targets"]]
    chosen_idx = rng.sample(candidates, min(n_mols, len(candidates)))
    chosen_spec_ids = [ds.records[i]["spectrum_id"] for i in chosen_idx]
    parity_keys_path = scratch_dir / "parity_test_keys.json"
    rust_preds_path = scratch_dir / "rust_parity_preds.json"
    parity_keys_path.write_text(json.dumps(chosen_spec_ids, indent=2), encoding="utf-8")

    cmd = [
        "cargo",
        "+1.100.0",
        "run",
        "--release",
        "--manifest-path",
        str(manifest_path),
        "--target-dir",
        str(target_dir),
        "-p",
        "nmr-core",
        "--example",
        "export_nmrshiftdb_features",
        "--",
        "--predict-bundle",
        str(bundle_path),
        "--features-dir",
        str(features_dir),
        "--split-json",
        str(parity_keys_path),
        "--out-preds",
        str(rust_preds_path),
    ]
    print("Running Rust parity inference on", len(chosen_idx), "test records...", flush=True)
    subprocess.run(cmd, check=True)

    rust_entries = {e["spectrum_id"]: e for e in json.loads(rust_preds_path.read_text(encoding="utf-8"))}
    _, c13_members, c13_scale, h1_members, h1_scale = read_ferric_nmrgnn_v1(bundle_path)
    cpu_dev = torch.device("cpu")

    _, py_c13_mu, py_c13_sd, _, _, _ = predict_ensemble_on_records(
        ds, chosen_idx, "13C", c13_members, c13_scale, cpu_dev
    )
    _, py_h1_mu, py_h1_sd, _, _, _ = predict_ensemble_on_records(
        ds, chosen_idx, "1H", h1_members, h1_scale, cpu_dev
    )

    rust_c13_mu_list: List[float] = []
    rust_c13_sd_list: List[float] = []
    for ri in chosen_idx:
        rec = ds.records[ri]
        if not rec["c13_targets"]:
            continue
        re_entry = rust_entries[rec["spectrum_id"]]
        for _, mu, sd in re_entry["c13_preds"]:
            rust_c13_mu_list.append(mu)
            rust_c13_sd_list.append(sd)

    rust_h1_mu_list: List[float] = []
    rust_h1_sd_list: List[float] = []
    for ri in chosen_idx:
        rec = ds.records[ri]
        if not rec["h1_targets"]:
            continue
        re_entry = rust_entries[rec["spectrum_id"]]
        for _, mu, sd in re_entry["h1_preds"]:
            rust_h1_mu_list.append(mu)
            rust_h1_sd_list.append(sd)

    c13_mu_diff = np.abs(py_c13_mu - np.asarray(rust_c13_mu_list, dtype=np.float64))
    c13_sd_diff = np.abs(py_c13_sd - np.asarray(rust_c13_sd_list, dtype=np.float64))
    h1_mu_diff = np.abs(py_h1_mu - np.asarray(rust_h1_mu_list, dtype=np.float64))
    h1_sd_diff = np.abs(py_h1_sd - np.asarray(rust_h1_sd_list, dtype=np.float64))

    max_c13_mu = float(np.max(c13_mu_diff)) if len(c13_mu_diff) else 0.0
    max_c13_sd = float(np.max(c13_sd_diff)) if len(c13_sd_diff) else 0.0
    max_h1_mu = float(np.max(h1_mu_diff)) if len(h1_mu_diff) else 0.0
    max_h1_sd = float(np.max(h1_sd_diff)) if len(h1_sd_diff) else 0.0

    max_all = max(max_c13_mu, max_c13_sd, max_h1_mu, max_h1_sd)
    assert max_all < 1e-3, f"PyTorch-vs-Rust parity diff {max_all:.6e} >= 1e-3 ppm!"

    return {
        "n_molecules": len(chosen_idx),
        "n_c13_atoms": len(c13_mu_diff),
        "n_h1_atoms": len(h1_mu_diff),
        "max_c13_mu_diff_ppm": max_c13_mu,
        "max_c13_sd_diff_ppm": max_c13_sd,
        "max_h1_mu_diff_ppm": max_h1_mu,
        "max_h1_sd_diff_ppm": max_h1_sd,
        "max_overall_diff_ppm": max_all,
        "passed_1e_3_ppm": max_all < 1e-3,
    }


# ============================================================================
# End-to-End Pipeline Driver
# ============================================================================


def run_split_ablation(
    ds: ExportedDataset,
    split_name: str,
    group_key: str,
    k_c13: int,
    k_h1: int,
    epochs_c13: int,
    epochs_h1: int,
    args: argparse.Namespace,
    device: torch.device,
    save_artifacts: bool,
) -> Dict[str, Any]:
    print(f"\n=== Running {split_name} split (grouped by {group_key}) ===", flush=True)
    train_idx, val_idx, test_idx, split_sets = make_disjoint_splits(
        ds.records, group_key=group_key, seed=args.seed
    )
    print(
        f"Split sizes: train={len(train_idx)} ({len(split_sets['train_keys'])} keys), "
        f"val={len(val_idx)} ({len(split_sets['val_keys'])} keys), "
        f"test={len(test_idx)} ({len(split_sets['test_keys'])} keys)",
        flush=True,
    )

    split_dir = args.scratch_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    train_keys_path = split_dir / "train_keys.json"
    train_spec_ids = [ds.records[i]["spectrum_id"] for i in train_idx]
    train_keys_path.write_text(json.dumps(train_spec_ids), encoding="utf-8")

    train_ik14s = {ds.records[i]["inchikey14"] for i in train_idx}
    val_ik14s = {ds.records[i]["inchikey14"] for i in val_idx}
    test_ik14s = {ds.records[i]["inchikey14"] for i in test_idx}
    if group_key == "inchikey14":
        assert len(train_ik14s & val_ik14s) == 0
        assert len(train_ik14s & test_ik14s) == 0
        assert len(val_ik14s & test_ik14s) == 0

    full_onmr_path = split_dir / "train_full.onmr"
    pruned_onmr_path = split_dir / "train_pruned.onmr"
    run_rust_build_hose(
        args.gnn_engine_manifest,
        args.target_dir,
        args.features_dir,
        train_keys_path,
        full_onmr_path,
        pruned_onmr_path,
    )

    # Train 13C ensemble
    print(f"\nTraining 13C GINE ensemble (K={k_c13}, D={args.d_c13}, L={args.layers}, ep={epochs_c13})...", flush=True)
    c13_members: List[GineMemberModel] = []
    for k in range(k_c13):
        m, _ = train_single_member(
            ds,
            train_idx,
            val_idx,
            "13C",
            args.d_c13,
            args.layers,
            epochs_c13,
            args.lr,
            args.weight_decay,
            args.batch_size,
            args.seed + k * 101,
            device,
        )
        c13_members.append(m)

    # Train 1H ensemble
    print(f"\nTraining 1H GINE ensemble (K={k_h1}, D={args.d_h1}, L={args.layers}, ep={epochs_h1})...", flush=True)
    h1_members: List[GineMemberModel] = []
    for k in range(k_h1):
        m, _ = train_single_member(
            ds,
            train_idx,
            val_idx,
            "1H",
            args.d_h1,
            args.layers,
            epochs_h1,
            args.lr,
            args.weight_decay,
            args.batch_size,
            args.seed + 1000 + k * 101,
            device,
        )
        h1_members.append(m)

    # Quantize first, then calibrate aleatoric sigma_scale on quantized ensembles using val split!
    init_meta = {
        "format": "FERRIC_NMRGNN_V1",
        "provenance": "Clean-room GINE (Jonas & Kuhn 2019; Hu et al. ICLR 2020) trained on NMRShiftDB2 experimental spectra only",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_records": len(train_idx),
        "val_mae_c13": None,
        "val_mae_h1": None,
        "solvent_names": SOLVENT_NAMES,
    }
    raw_tmp = serialize_ferric_nmrgnn_v1(init_meta, c13_members, 1.0, h1_members, 1.0)
    _, q_c13_tmp, _, q_h1_tmp, _ = decode_ferric_nmrgnn_v1_bytes(raw_tmp)

    c13_sigma_scale = calibrate_sigma_scale(ds, val_idx, "13C", q_c13_tmp, device)
    h1_sigma_scale = calibrate_sigma_scale(ds, val_idx, "1H", q_h1_tmp, device)
    print(f"Calibrated quantized aleatoric sigma_scales: 13C={c13_sigma_scale:.3f}, 1H={h1_sigma_scale:.3f}", flush=True)

    val_y_c13, val_mu_c13, _, _, _, _ = predict_ensemble_on_records(
        ds, val_idx, "13C", q_c13_tmp, c13_sigma_scale, device
    )
    val_y_h1, val_mu_h1, _, _, _, _ = predict_ensemble_on_records(
        ds, val_idx, "1H", q_h1_tmp, h1_sigma_scale, device
    )
    val_mae_c13 = float(np.mean(np.abs(val_y_c13 - val_mu_c13))) if len(val_y_c13) else 0.0
    val_mae_h1 = float(np.mean(np.abs(val_y_h1 - val_mu_h1))) if len(val_y_h1) else 0.0

    metadata = dict(init_meta)
    metadata["val_mae_c13"] = val_mae_c13
    metadata["val_mae_h1"] = val_mae_h1

    bundle_bytes = serialize_ferric_nmrgnn_v1(
        metadata, c13_members, c13_sigma_scale, h1_members, h1_sigma_scale
    )
    bundle_path = split_dir / "nmr_gnn_v1.bin"
    bundle_path.write_bytes(bundle_bytes)

    # Reload final quantized bundle for held-out evaluation
    _, q_c13_members, q_c13_scale, q_h1_members, q_h1_scale = read_ferric_nmrgnn_v1(bundle_path)
    test_records = [ds.records[i] for i in test_idx]
    full_onmr = read_onmr_tables(full_onmr_path)
    pruned_onmr = read_onmr_tables(pruned_onmr_path)

    ablation: Dict[str, Any] = {
        "split_name": split_name,
        "group_key": group_key,
        "train_records": len(train_idx),
        "val_records": len(val_idx),
        "test_records": len(test_idx),
        "inchikey14_overlap_train_test": len(train_ik14s & test_ik14s),
        "inchikey14_overlap_train_val": len(train_ik14s & val_ik14s),
        "inchikey14_overlap_val_test": len(val_ik14s & test_ik14s),
        "gnn_bundle_bytes": len(bundle_bytes),
        "full_onmr_bytes": full_onmr_path.stat().st_size,
        "pruned_onmr_bytes": pruned_onmr_path.stat().st_size,
        "c13_sigma_scale": c13_sigma_scale,
        "h1_sigma_scale": h1_sigma_scale,
        "val_mae_c13": val_mae_c13,
        "val_mae_h1": val_mae_h1,
    }

    for nucleus, q_members, q_scale in [
        ("13C", q_c13_members, q_c13_scale),
        ("1H", q_h1_members, q_h1_scale),
    ]:
        y_true, mu_gnn, sd_gnn, _, _, meta_pairs = predict_ensemble_on_records(
            ds, test_idx, nucleus, q_members, q_scale, device
        )
        mu_hose_full, sd_hose_full, cnt_hose_full, lv_hose_full = lookup_hose_for_records(
            test_records, full_onmr, nucleus
        )
        mu_hose_pruned, sd_hose_pruned, cnt_hose_pruned, lv_hose_pruned = lookup_hose_for_records(
            test_records, pruned_onmr, nucleus
        )

        mu_ens_full, sd_ens_full = inverse_variance_combine(
            mu_gnn, sd_gnn, mu_hose_full, sd_hose_full, cnt_hose_full, lv_hose_full, nucleus
        )
        mu_ens_pruned, sd_ens_pruned = inverse_variance_combine(
            mu_gnn, sd_gnn, mu_hose_pruned, sd_hose_pruned, cnt_hose_pruned, lv_hose_pruned, nucleus
        )

        ablation[nucleus] = {
            "hose_full_only": compute_metrics(y_true, mu_hose_full, sd_hose_full),
            "hose_pruned_only": compute_metrics(y_true, mu_hose_pruned, sd_hose_pruned),
            "gnn_quantized_only": compute_metrics(y_true, mu_gnn, sd_gnn),
            "ensemble_gnn_plus_hose_full": compute_metrics(y_true, mu_ens_full, sd_ens_full),
            "ensemble_gnn_plus_hose_pruned": compute_metrics(y_true, mu_ens_pruned, sd_ens_pruned),
            "gnn_breakdown": build_breakdown(ds, meta_pairs, y_true, mu_gnn, sd_gnn, nucleus),
            "ensemble_pruned_breakdown": build_breakdown(
                ds, meta_pairs, y_true, mu_ens_pruned, sd_ens_pruned, nucleus
            ),
        }

    ablation["parity"] = verify_pytorch_vs_rust_parity(
        bundle_path,
        args.features_dir,
        ds,
        test_idx,
        args.gnn_engine_manifest,
        args.target_dir,
        split_dir,
        n_mols=100,
        seed=args.seed,
    )

    if save_artifacts:
        c13_ens = ablation["13C"]["ensemble_gnn_plus_hose_pruned"]
        h1_ens = ablation["1H"]["ensemble_gnn_plus_hose_pruned"]
        print(
            f"\nTarget gate check (InChIKey-14 held-out GNN+HOSE_pruned): "
            f"13C MAE={c13_ens['mae']:.4f} (<=1.45), RMSE={c13_ens['rmse']:.4f} (<=2.80); "
            f"1H MAE={h1_ens['mae']:.4f} (<=0.18), RMSE={h1_ens['rmse']:.4f} (<=0.30)",
            flush=True,
        )
        args.out_bundle.parent.mkdir(parents=True, exist_ok=True)
        args.out_bundle.write_bytes(bundle_bytes)
        args.out_hose.parent.mkdir(parents=True, exist_ok=True)
        args.out_hose.write_bytes(pruned_onmr_path.read_bytes())
        ablation["bundle_sha256"] = hashlib.sha256(args.out_bundle.read_bytes()).hexdigest()
        ablation["hose_sha256"] = hashlib.sha256(args.out_hose.read_bytes()).hexdigest()

    return ablation


def compute_dataset_audit(ds: ExportedDataset) -> Dict[str, Any]:
    ik14_set = {r["inchikey14"] for r in ds.records}
    ik14_solv_pairs = {(r["inchikey14"], int(r["solvent_idx"])) for r in ds.records}
    return {
        "total_exported_records": len(ds.records),
        "unique_inchikey14": len(ik14_set),
        "unique_inchikey14_solvent_pairs": len(ik14_solv_pairs),
        "duplicate_ik14_solvent_records": len(ds.records) - len(ik14_solv_pairs),
        "multi_solvent_same_ik14_records": len(ik14_solv_pairs) - len(ik14_set),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FERRIC NMR 13C/1H GNN + ONMR v2 trainer")
    parser.add_argument("--features-dir", type=pathlib.Path, required=True)
    parser.add_argument("--gnn-engine-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--target-dir", type=pathlib.Path, required=True)
    parser.add_argument("--scratch-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-bundle", type=pathlib.Path, required=True)
    parser.add_argument("--out-hose", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20260419)
    parser.add_argument("--k-c13", type=int, default=4)
    parser.add_argument("--d-c13", type=int, default=96)
    parser.add_argument("--k-h1", type=int, default=4)
    parser.add_argument("--d-h1", type=int, default=80)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--epochs-c13", type=int, default=65)
    parser.add_argument("--epochs-h1", type=int, default=65)
    parser.add_argument("--scaffold-k", type=int, default=3)
    parser.add_argument("--scaffold-epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-scaffold", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = get_device(prefer_mps=not args.cpu)
    print(f"Using PyTorch {torch.__version__} on device={device} (mps={torch.backends.mps.is_available()})")

    ds = load_exported_dataset(args.features_dir)
    audit = compute_dataset_audit(ds)
    print(
        f"Loaded exported dataset: {len(ds.records)} records, "
        f"total_nodes={len(ds.x_node)}, total_edges={len(ds.edge_index)}, audit={audit}",
        flush=True,
    )

    results: Dict[str, Any] = {
        "meta_stats": ds.meta.get("stats", {}),
        "dataset_audit": audit,
        "hose_fusion_config": HOSE_FUSION_CONFIG,
        "inchikey14_split": run_split_ablation(
            ds,
            "inchikey14",
            "inchikey14",
            args.k_c13,
            args.k_h1,
            args.epochs_c13,
            args.epochs_h1,
            args,
            device,
            save_artifacts=True,
        ),
    }

    if not args.skip_scaffold:
        results["scaffold_split"] = run_split_ablation(
            ds,
            "scaffold",
            "scaffold_key",
            args.scaffold_k,
            args.scaffold_k,
            args.scaffold_epochs,
            args.scaffold_epochs,
            args,
            device,
            save_artifacts=False,
        )

    for fname in ("benchmark_summary.json", "benchmark_report.json"):
        out_p = args.scratch_dir / fname
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved full benchmark report to {out_p}")


if __name__ == "__main__":
    main()
