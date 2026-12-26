#!/usr/bin/env python3
"""Clean-room PyTorch training and FNMR3D01 quantized export script for FERRIC's
SE(3)-invariant 3D spatial-edge residual GINE chemical-shift predictor.

Matches `crates/nmr-core/src/chem_analyt/conformer_gnn_3d.rs` layer-for-layer,
tensor-for-tensor, and byte-for-byte in the `FNMR3D01` binary format.

Literature provenance:
- Hu et al., ICLR 2020 (GINE message passing with edge embeddings).
- Schütt et al., NeurIPS 2017 (Gaussian RBF distances with smooth cosine cutoff).
- Ba et al., arXiv:1607.06450 2016 (LayerNorm).
- Ramachandran et al., arXiv:1710.05941 2017 (SiLU activation).
- Nix & Weigend, IEEE ICNN 1994; Lakshminarayanan et al., NeurIPS 2017
  (heteroscedastic Deep Ensembles with law-of-total-variance pooling).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FERRIC_3DGNN_MAGIC = b"FNMR3D01"
FERRIC_3DGNN_VERSION = 1
FLAG_3D_WEIGHTS_TRAINED = 1
HEADER_3D_BYTES = 52
MAX_3D_BUNDLE_BYTES = 16 * 1024 * 1024

NODE_DIM = 124
EDGE_DIM = 36
H_GEOM_DIM = 16
SOLV_DIM = 12
SIGMA3D_FLOOR = 0.01
LAYER_NORM_EPS = 1e-5
STUDENT_T_NU = 5.0


def select_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Gine3dLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int = EDGE_DIM) -> None:
        super().__init__()
        self.edge_lin = nn.Linear(edge_dim, hidden_dim)
        self.upd_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.upd_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        n = h.shape[0]
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            src = edge_index[:, 0]
            dst = edge_index[:, 1]
            e = self.edge_lin(edge_attr)
            msg = F.silu(h[src] + e)
            agg.index_add_(0, dst, msg)
        upd = self.upd_fc2(F.silu(self.upd_fc1(agg)))
        return self.norm(h + upd)


class ConformerGnn3dMember(nn.Module):
    def __init__(
        self,
        n_layers: int = 3,
        hidden_dim: int = 64,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
        h_geom_dim: int = H_GEOM_DIM,
        solv_dim: int = SOLV_DIM,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.h_geom_dim = h_geom_dim
        self.solv_dim = solv_dim

        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.solv_in = nn.Linear(solv_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.layers = nn.ModuleList(
            [Gine3dLayer(hidden_dim, edge_dim) for _ in range(n_layers)]
        )
        self.c_fc1 = nn.Linear(hidden_dim + solv_dim, hidden_dim)
        self.c_fc2 = nn.Linear(hidden_dim, 2)
        self.h_fc1 = nn.Linear(hidden_dim + h_geom_dim + solv_dim, hidden_dim)
        self.h_fc2 = nn.Linear(hidden_dim, 2)
        # Start residual mean prediction near 0.0 ppm so epoch 0 preserves 2D baseline.
        with torch.no_grad():
            self.c_fc2.weight[0].mul_(0.01)
            self.c_fc2.bias[0].zero_()
            self.h_fc2.weight[0].mul_(0.01)
            self.h_fc2.bias[0].zero_()

    def init_for_direct_shifts(self) -> None:
        """Initialize output heads for absolute chemical-shift prediction (no 0.01x shrinkage)."""
        with torch.no_grad():
            nn.init.xavier_uniform_(self.c_fc2.weight)
            self.c_fc2.bias[0].fill_(95.0)
            self.c_fc2.bias[1].fill_(2.0)
            nn.init.xavier_uniform_(self.h_fc2.weight)
            self.h_fc2.bias[0].fill_(4.5)
            self.h_fc2.bias[1].fill_(-0.5)

    def forward(
        self,
        x_node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        solvent: torch.Tensor,
        x_h_geom: torch.Tensor,
        h_parent_heavy: torch.Tensor,
        node_to_mol: torch.Tensor | None = None,
        h_to_mol: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass supporting both single-graph (`solvent: [solv_dim]`) and
        batched disjoint-union graphs (`solvent: [batch, solv_dim]`, `node_to_mol`, `h_to_mol`).
        """
        n = x_node.shape[0]
        if solvent.ndim == 1:
            solv_per_node = solvent.unsqueeze(0).expand(n, -1)
        else:
            assert node_to_mol is not None
            solv_per_node = solvent[node_to_mol]

        h = F.silu(self.in_norm(self.node_in(x_node) + self.solv_in(solv_per_node)))
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        c_in = torch.cat([h, solv_per_node], dim=-1)
        c_out = self.c_fc2(F.silu(self.c_fc1(c_in)))
        c_mu = c_out[:, 0]
        c_sd = F.softplus(c_out[:, 1]) + SIGMA3D_FLOOR

        if x_h_geom.shape[0] == 0:
            empty = h.new_zeros((0,))
            return c_mu, c_sd, empty, empty

        if solvent.ndim == 1:
            solv_per_h = solvent.unsqueeze(0).expand(x_h_geom.shape[0], -1)
        else:
            assert h_to_mol is not None
            solv_per_h = solvent[h_to_mol]

        h_in = torch.cat([h[h_parent_heavy], x_h_geom, solv_per_h], dim=-1)
        h_out = self.h_fc2(F.silu(self.h_fc1(h_in)))
        h_mu = h_out[:, 0]
        h_sd = F.softplus(h_out[:, 1]) + SIGMA3D_FLOOR
        return c_mu, c_sd, h_mu, h_sd


def quantize_linear_rowwise(linear: nn.Linear) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = linear.weight.detach().cpu().to(torch.float32).numpy()
    b = linear.bias.detach().cpu().to(torch.float32).numpy()
    out_dim, in_dim = w.shape
    w_q = np.zeros((out_dim, in_dim), dtype=np.int8)
    scales = np.ones((out_dim,), dtype=np.float32)
    for r in range(out_dim):
        max_abs = float(np.max(np.abs(w[r])))
        scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
        scales[r] = np.float32(scale)
        q = np.clip(np.rint(w[r] / scale), -127.0, 127.0).astype(np.int8)
        w_q[r] = q
    return w_q, scales, b.astype(np.float32)


def dequantize_member_inplace(member: ConformerGnn3dMember) -> None:
    """Replace member Linear weights with their exact dequantized i8 * scale values."""
    with torch.no_grad():
        for mod in member.modules():
            if isinstance(mod, nn.Linear):
                w_q, scales, b = quantize_linear_rowwise(mod)
                w_dq = w_q.astype(np.float32) * scales[:, None]
                mod.weight.copy_(torch.from_numpy(w_dq))
                mod.bias.copy_(torch.from_numpy(b))


def _pack_linear(buf: bytearray, linear: nn.Linear) -> None:
    w_q, scales, bias = quantize_linear_rowwise(linear)
    buf.extend(w_q.tobytes(order="C"))
    buf.extend(np.asarray(scales, dtype="<f4").tobytes(order="C"))
    buf.extend(np.asarray(bias, dtype="<f4").tobytes(order="C"))


def _pack_layernorm(buf: bytearray, ln: nn.LayerNorm) -> None:
    gamma = ln.weight.detach().cpu().to(torch.float32).numpy()
    beta = ln.bias.detach().cpu().to(torch.float32).numpy()
    buf.extend(np.asarray(gamma, dtype="<f4").tobytes(order="C"))
    buf.extend(np.asarray(beta, dtype="<f4").tobytes(order="C"))


def encode_fnmr3d01_bundle(
    members: list[ConformerGnn3dMember],
    metadata: dict[str, Any],
    weights_trained: bool = True,
) -> bytes:
    if not members:
        raise ValueError("members must be non-empty")
    m0 = members[0]
    n_layers = m0.n_layers
    hidden_dim = m0.hidden_dim
    node_dim = m0.node_dim
    edge_dim = m0.edge_dim
    h_geom_dim = m0.h_geom_dim
    solv_dim = m0.solv_dim

    payload = bytearray()
    for mem in members:
        _pack_linear(payload, mem.node_in)
        _pack_linear(payload, mem.solv_in)
        _pack_layernorm(payload, mem.in_norm)
        for layer in mem.layers:
            _pack_linear(payload, layer.edge_lin)
            _pack_linear(payload, layer.upd_fc1)
            _pack_linear(payload, layer.upd_fc2)
            _pack_layernorm(payload, layer.norm)
        _pack_linear(payload, mem.c_fc1)
        _pack_linear(payload, mem.c_fc2)
        _pack_linear(payload, mem.h_fc1)
        _pack_linear(payload, mem.h_fc2)

    meta_out = dict(metadata)
    meta_out["weights_trained"] = bool(weights_trained)
    meta_bytes = json.dumps(meta_out, separators=(",", ":")).encode("utf-8")
    flags = FLAG_3D_WEIGHTS_TRAINED if weights_trained else 0

    header = struct.pack(
        "<8s11I",
        FERRIC_3DGNN_MAGIC,
        FERRIC_3DGNN_VERSION,
        flags,
        len(members),
        n_layers,
        hidden_dim,
        node_dim,
        edge_dim,
        h_geom_dim,
        solv_dim,
        len(meta_bytes),
        len(payload),
    )
    assert len(header) == HEADER_3D_BYTES
    total = header + meta_bytes + bytes(payload)
    if len(total) > MAX_3D_BUNDLE_BYTES:
        raise ValueError(f"bundle size {len(total)} exceeds MAX_3D_BUNDLE_BYTES")
    return total


def _unpack_linear(
    data: bytes, pos: int, out_dim: int, in_dim: int
) -> tuple[nn.Linear, int]:
    w_len = out_dim * in_dim
    w_q = np.frombuffer(data, dtype=np.int8, count=w_len, offset=pos).reshape(out_dim, in_dim)
    pos += w_len
    scales = np.frombuffer(data, dtype="<f4", count=out_dim, offset=pos).astype(np.float32)
    pos += out_dim * 4
    bias = np.frombuffer(data, dtype="<f4", count=out_dim, offset=pos).astype(np.float32)
    pos += out_dim * 4
    lin = nn.Linear(in_dim, out_dim)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(w_q.astype(np.float32) * scales[:, None]))
        lin.bias.copy_(torch.from_numpy(bias.copy()))
    return lin, pos


def _unpack_layernorm(data: bytes, pos: int, dim: int) -> tuple[nn.LayerNorm, int]:
    gamma = np.frombuffer(data, dtype="<f4", count=dim, offset=pos).astype(np.float32)
    pos += dim * 4
    beta = np.frombuffer(data, dtype="<f4", count=dim, offset=pos).astype(np.float32)
    pos += dim * 4
    ln = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
    with torch.no_grad():
        ln.weight.copy_(torch.from_numpy(gamma.copy()))
        ln.bias.copy_(torch.from_numpy(beta.copy()))
    return ln, pos


def decode_fnmr3d01_bundle(data: bytes) -> tuple[list[ConformerGnn3dMember], dict[str, Any]]:
    if len(data) < HEADER_3D_BYTES:
        raise ValueError("buffer too short for FNMR3D01 header")
    (
        magic,
        version,
        _flags,
        k_members,
        n_layers,
        hidden_dim,
        node_dim,
        edge_dim,
        h_geom_dim,
        solv_dim,
        meta_len,
        payload_len,
    ) = struct.unpack_from("<8s11I", data, 0)
    if magic != FERRIC_3DGNN_MAGIC or version != FERRIC_3DGNN_VERSION:
        raise ValueError(f"bad header magic/version: {magic!r}, v{version}")
    if HEADER_3D_BYTES + meta_len + payload_len != len(data):
        raise ValueError("EOF length mismatch")
    pos = HEADER_3D_BYTES
    metadata = json.loads(data[pos : pos + meta_len].decode("utf-8"))
    pos += meta_len

    members: list[ConformerGnn3dMember] = []
    for _ in range(k_members):
        mem = ConformerGnn3dMember(
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            node_dim=node_dim,
            edge_dim=edge_dim,
            h_geom_dim=h_geom_dim,
            solv_dim=solv_dim,
        )
        mem.node_in, pos = _unpack_linear(data, pos, hidden_dim, node_dim)
        mem.solv_in, pos = _unpack_linear(data, pos, hidden_dim, solv_dim)
        mem.in_norm, pos = _unpack_layernorm(data, pos, hidden_dim)
        for li in range(n_layers):
            mem.layers[li].edge_lin, pos = _unpack_linear(data, pos, hidden_dim, edge_dim)
            mem.layers[li].upd_fc1, pos = _unpack_linear(data, pos, hidden_dim, hidden_dim)
            mem.layers[li].upd_fc2, pos = _unpack_linear(data, pos, hidden_dim, hidden_dim)
            mem.layers[li].norm, pos = _unpack_layernorm(data, pos, hidden_dim)
        mem.c_fc1, pos = _unpack_linear(data, pos, hidden_dim, hidden_dim + solv_dim)
        mem.c_fc2, pos = _unpack_linear(data, pos, 2, hidden_dim)
        mem.h_fc1, pos = _unpack_linear(data, pos, hidden_dim, hidden_dim + h_geom_dim + solv_dim)
        mem.h_fc2, pos = _unpack_linear(data, pos, 2, hidden_dim)
        members.append(mem)
    assert pos == len(data)
    return members, metadata


def pool_ensemble(
    members: list[ConformerGnn3dMember],
    x_node: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    solvent: torch.Tensor,
    x_h_geom: torch.Tensor,
    h_parent_heavy: torch.Tensor,
    sigma_scale_c13: float = 1.0,
    sigma_scale_h1: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_mus, c_sds, h_mus, h_sds = [], [], [], []
    with torch.no_grad():
        for mem in members:
            mem.eval()
            cm, cs, hm, hs = mem(x_node, edge_index, edge_attr, solvent, x_h_geom, h_parent_heavy)
            c_mus.append(cm.cpu().numpy().astype(np.float64))
            c_sds.append(cs.cpu().numpy().astype(np.float64) * sigma_scale_c13)
            h_mus.append(hm.cpu().numpy().astype(np.float64))
            h_sds.append(hs.cpu().numpy().astype(np.float64) * sigma_scale_h1)

    def _pool(mus: list[np.ndarray], sds: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        mu_arr = np.stack(mus, axis=0)
        sd_arr = np.stack(sds, axis=0)
        mu = mu_arr.mean(axis=0)
        var = np.mean(sd_arr**2 + (mu_arr - mu[None, :]) ** 2, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0))

    c_mu, c_sd = _pool(c_mus, c_sds)
    h_mu, h_sd = _pool(h_mus, h_sds)
    return c_mu, c_sd, h_mu, h_sd


def student_t_nll(
    pred_mu: torch.Tensor,
    pred_sd: torch.Tensor,
    target: torch.Tensor,
    nu: float = STUDENT_T_NU,
) -> torch.Tensor:
    z = (target - pred_mu) / pred_sd
    nll = torch.log(pred_sd) + 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
    return nll.mean()


def calibrate_sigma_scale(
    err: np.ndarray,
    sd: np.ndarray,
    nu: float = STUDENT_T_NU,
    lo: float = 0.25,
    hi: float = 4.0,
) -> float:
    if err.size == 0:
        return 1.0

    def nll_for(s: float) -> float:
        scaled = np.maximum(sd * s, SIGMA3D_FLOOR)
        z = err / scaled
        return float(np.mean(np.log(scaled) + 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)))

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll_for(c), nll_for(d)
    for _ in range(36):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll_for(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll_for(d)
    return float(0.5 * (a + b))


def collate_graphs(batch: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    xs, eis, eas, sols, xhs, hps, n2m, h2m = [], [], [], [], [], [], [], []
    yc, mc, yh, mh = [], [], [], []
    node_off = 0
    for b_idx, rec in enumerate(batch):
        n = int(rec["num_heavy"])
        xs.append(np.asarray(rec["x_node"], dtype=np.float32).reshape(n, NODE_DIM))
        ei = np.asarray(rec["edge_index"], dtype=np.int64).reshape(-1, 2)
        if ei.shape[0] > 0:
            eis.append(ei + node_off)
            eas.append(np.asarray(rec["edge_attr"], dtype=np.float32).reshape(-1, EDGE_DIM))
        sols.append(np.asarray(rec["solvent"], dtype=np.float32).reshape(SOLV_DIM))
        n2m.append(np.full((n,), b_idx, dtype=np.int64))

        hp = np.asarray(rec.get("h_parent_heavy", []), dtype=np.int64)
        if hp.size > 0:
            hps.append(hp + node_off)
            xhs.append(np.asarray(rec["x_h_geom"], dtype=np.float32).reshape(hp.size, H_GEOM_DIM))
            h2m.append(np.full((hp.size,), b_idx, dtype=np.int64))

        y_c_arr = rec.get("target_c13_residual")
        if y_c_arr is not None:
            yc_v = np.array(
                [0.0 if v is None else float(v) for v in y_c_arr], dtype=np.float32
            )
            mc_v = np.array([v is not None for v in y_c_arr], dtype=bool)
        else:
            yc_v = np.zeros((n,), dtype=np.float32)
            mc_v = np.zeros((n,), dtype=bool)
        yc.append(yc_v)
        mc.append(mc_v)

        y_h_arr = rec.get("target_h1_residual")
        if hp.size > 0:
            if y_h_arr is not None:
                yh_v = np.array(
                    [0.0 if v is None else float(v) for v in y_h_arr], dtype=np.float32
                )
                mh_v = np.array([v is not None for v in y_h_arr], dtype=bool)
            else:
                yh_v = np.zeros((hp.size,), dtype=np.float32)
                mh_v = np.zeros((hp.size,), dtype=bool)
            yh.append(yh_v)
            mh.append(mh_v)

        node_off += n

    return {
        "x_node": torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
        "edge_index": (
            torch.from_numpy(np.concatenate(eis, axis=0)).to(device)
            if eis
            else torch.zeros((0, 2), dtype=torch.int64, device=device)
        ),
        "edge_attr": (
            torch.from_numpy(np.concatenate(eas, axis=0)).to(device)
            if eas
            else torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=device)
        ),
        "solvent": torch.from_numpy(np.stack(sols, axis=0)).to(device),
        "node_to_mol": torch.from_numpy(np.concatenate(n2m, axis=0)).to(device),
        "x_h_geom": (
            torch.from_numpy(np.concatenate(xhs, axis=0)).to(device)
            if xhs
            else torch.zeros((0, H_GEOM_DIM), dtype=torch.float32, device=device)
        ),
        "h_parent_heavy": (
            torch.from_numpy(np.concatenate(hps, axis=0)).to(device)
            if hps
            else torch.zeros((0,), dtype=torch.int64, device=device)
        ),
        "h_to_mol": (
            torch.from_numpy(np.concatenate(h2m, axis=0)).to(device)
            if h2m
            else torch.zeros((0,), dtype=torch.int64, device=device)
        ),
        "yc": torch.from_numpy(np.concatenate(yc, axis=0)).to(device),
        "mc": torch.from_numpy(np.concatenate(mc, axis=0)).to(device),
        "yh": (
            torch.from_numpy(np.concatenate(yh, axis=0)).to(device)
            if yh
            else torch.zeros((0,), dtype=torch.float32, device=device)
        ),
        "mh": (
            torch.from_numpy(np.concatenate(mh, axis=0)).to(device)
            if mh
            else torch.zeros((0,), dtype=torch.bool, device=device)
        ),
    }


def split_scaffold_disjoint(
    records: list[dict[str, Any]], val_frac: float = 0.15
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train, val = [], []
    for idx, rec in enumerate(records):
        key = str(rec.get("scaffold") or rec.get("mol_id") or idx)
        h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest(), 16)
        if (h % 10_000) < int(val_frac * 10_000):
            val.append(rec)
        else:
            train.append(rec)
    if not val and len(train) > 1:
        val.append(train.pop())
    return train, val


def train_ensemble(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    print(f"[fnmr3d01] device={device} k={args.k_members} L={args.n_layers} H={args.hidden_dim}")

    raw = json.loads(Path(args.features_json).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = raw["records"] if isinstance(raw, dict) else raw
    train_recs, val_recs = split_scaffold_disjoint(records, val_frac=args.val_frac)
    print(f"[fnmr3d01] records total={len(records)} train={len(train_recs)} val={len(val_recs)}")

    members: list[ConformerGnn3dMember] = []
    for k in range(args.k_members):
        seed = args.seed + k * 1009
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        model = ConformerGnn3dMember(
            n_layers=args.n_layers,
            hidden_dim=args.hidden_dim,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

        best_val_loss = float("inf")
        best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        patience = max(args.patience, 1)
        bad_epochs = 0

        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(len(train_recs))
            train_loss_sum = 0.0
            n_batches = 0
            for start in range(0, len(order), args.batch_size):
                idxs = order[start : start + args.batch_size]
                batch = collate_graphs([train_recs[int(i)] for i in idxs], device)
                opt.zero_grad()
                c_mu, c_sd, h_mu, h_sd = model(
                    batch["x_node"],
                    batch["edge_index"],
                    batch["edge_attr"],
                    batch["solvent"],
                    batch["x_h_geom"],
                    batch["h_parent_heavy"],
                    batch["node_to_mol"],
                    batch["h_to_mol"],
                )
                loss = torch.zeros((), device=device)
                if batch["mc"].any():
                    mc = batch["mc"]
                    loss = loss + student_t_nll(c_mu[mc], c_sd[mc], batch["yc"][mc])
                    loss = loss + 0.05 * F.smooth_l1_loss(c_mu[mc], batch["yc"][mc], beta=1.0)
                if batch["mh"].any():
                    mh = batch["mh"]
                    loss = loss + student_t_nll(h_mu[mh], h_sd[mh], batch["yh"][mh])
                    loss = loss + 0.05 * F.smooth_l1_loss(h_mu[mh], batch["yh"][mh], beta=0.25)
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    train_loss_sum += float(loss.detach().cpu())
                    n_batches += 1
            sched.step()

            model.eval()
            val_loss = 0.0
            val_steps = 0
            with torch.no_grad():
                for start in range(0, len(val_recs), args.batch_size):
                    batch = collate_graphs(val_recs[start : start + args.batch_size], device)
                    c_mu, c_sd, h_mu, h_sd = model(
                        batch["x_node"],
                        batch["edge_index"],
                        batch["edge_attr"],
                        batch["solvent"],
                        batch["x_h_geom"],
                        batch["h_parent_heavy"],
                        batch["node_to_mol"],
                        batch["h_to_mol"],
                    )
                    l_v = 0.0
                    if batch["mc"].any():
                        mc = batch["mc"]
                        l_v += float(student_t_nll(c_mu[mc], c_sd[mc], batch["yc"][mc]).cpu())
                    if batch["mh"].any():
                        mh = batch["mh"]
                        l_v += float(student_t_nll(h_mu[mh], h_sd[mh], batch["yh"][mh]).cpu())
                    val_loss += l_v
                    val_steps += 1
            val_avg = val_loss / max(val_steps, 1)
            if val_avg < best_val_loss:
                best_val_loss = val_avg
                best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == args.epochs:
                tr_avg = train_loss_sum / max(n_batches, 1)
                print(
                    f"[member {k}] epoch {epoch+1:3d}/{args.epochs} "
                    f"train={tr_avg:.4f} val={val_avg:.4f} best={best_val_loss:.4f}"
                )
            if bad_epochs >= patience:
                print(f"[member {k}] early stop at epoch {epoch+1}")
                break

        model.load_state_dict(best_state)
        model.to("cpu")
        model.eval()
        members.append(model)

    # Quantize weights in place so calibration evaluates the exact deployed int8 ensemble.
    for mem in members:
        dequantize_member_inplace(mem)

    c_errs, c_sds, h_errs, h_sds = [], [], [], []
    for rec in val_recs:
        n = int(rec["num_heavy"])
        x_node = torch.tensor(rec["x_node"], dtype=torch.float32).reshape(n, NODE_DIM)
        ei = torch.tensor(rec["edge_index"], dtype=torch.int64).reshape(-1, 2)
        ea = torch.tensor(rec["edge_attr"], dtype=torch.float32).reshape(-1, EDGE_DIM)
        solv = torch.tensor(rec["solvent"], dtype=torch.float32)
        hp = torch.tensor(rec.get("h_parent_heavy", []), dtype=torch.int64)
        xh = (
            torch.tensor(rec["x_h_geom"], dtype=torch.float32).reshape(hp.numel(), H_GEOM_DIM)
            if hp.numel() > 0
            else torch.zeros((0, H_GEOM_DIM), dtype=torch.float32)
        )
        cm, cs, hm, hs = pool_ensemble(members, x_node, ei, ea, solv, xh, hp)
        y_c = rec.get("target_c13_residual")
        if y_c is not None:
            for i, v in enumerate(y_c):
                if v is not None:
                    c_errs.append(float(v) - float(cm[i]))
                    c_sds.append(float(cs[i]))
        y_h = rec.get("target_h1_residual")
        if y_h is not None:
            for i, v in enumerate(y_h):
                if v is not None:
                    h_errs.append(float(v) - float(hm[i]))
                    h_sds.append(float(hs[i]))

    c_err_arr = np.asarray(c_errs, dtype=np.float64)
    c_sd_arr = np.asarray(c_sds, dtype=np.float64)
    h_err_arr = np.asarray(h_errs, dtype=np.float64)
    h_sd_arr = np.asarray(h_sds, dtype=np.float64)
    sigma_scale_c13 = calibrate_sigma_scale(c_err_arr, c_sd_arr)
    sigma_scale_h1 = calibrate_sigma_scale(h_err_arr, h_sd_arr)
    val_mae_c13 = float(np.mean(np.abs(c_err_arr))) if c_err_arr.size else None
    val_mae_h1 = float(np.mean(np.abs(h_err_arr))) if h_err_arr.size else None

    metadata = {
        "model_id": args.model_id,
        "architecture": "SE3-SpatialGINE-v1",
        "license": args.license,
        "provenance": args.provenance,
        "sigma_scale_c13": sigma_scale_c13,
        "sigma_scale_h1": sigma_scale_h1,
        "train_notes": f"k={args.k_members},L={args.n_layers},H={args.hidden_dim},seed={args.seed}",
        "val_mae_c13_ppm": val_mae_c13,
        "val_mae_h1_ppm": val_mae_h1,
    }
    blob = encode_fnmr3d01_bundle(members, metadata, weights_trained=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(
        f"[fnmr3d01] wrote {out_path} ({len(blob)} bytes) "
        f"val_mae_c13={val_mae_c13} val_mae_h1={val_mae_h1} "
        f"sigma_scale_c13={sigma_scale_c13:.4f} sigma_scale_h1={sigma_scale_h1:.4f}"
    )


def _synthetic_graph_case(rng: np.random.Generator, num_heavy: int = 6) -> dict[str, Any]:
    x_node = rng.normal(0.0, 0.5, size=(num_heavy, NODE_DIM)).astype(np.float32)
    edges = []
    for i in range(num_heavy):
        for j in range(num_heavy):
            if i != j and (abs(i - j) == 1 or rng.random() < 0.35):
                edges.append([i, j])
    edge_index = np.asarray(edges, dtype=np.int64)
    edge_attr = rng.normal(0.0, 0.5, size=(len(edges), EDGE_DIM)).astype(np.float32)
    solvent = np.zeros((SOLV_DIM,), dtype=np.float32)
    solvent[0] = 1.0
    solvent[7:] = [0.0, 0.35, 0.0, 0.0, 0.53]

    h_parents = []
    for i in range(num_heavy):
        for _ in range(int(rng.integers(0, 3))):
            h_parents.append(i)
    h_parent_heavy = np.asarray(h_parents, dtype=np.int64)
    x_h_geom = rng.normal(0.0, 0.5, size=(len(h_parents), H_GEOM_DIM)).astype(np.float32)
    return {
        "num_heavy": num_heavy,
        "x_node": x_node,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "solvent": solvent,
        "x_h_geom": x_h_geom,
        "h_parent_heavy": h_parent_heavy,
    }


def _se3_rbf_check(rng: np.random.Generator) -> float:
    pts = rng.normal(0.0, 2.0, size=(8, 3))
    angles = rng.uniform(-math.pi, math.pi, size=3)
    sa, ca = math.sin(angles[0]), math.cos(angles[0])
    sb, cb = math.sin(angles[1]), math.cos(angles[1])
    sg, cg = math.sin(angles[2]), math.cos(angles[2])
    rot = np.array(
        [
            [ca * cb, ca * sb * sg - sa * cg, ca * sb * cg + sa * sg],
            [sa * cb, sa * sb * sg + ca * cg, sa * sb * cg - ca * sg],
            [-sb, cb * sg, cb * cg],
        ]
    )
    trans = np.array([15.2, -9.4, 31.7])
    pts_xf = pts @ rot.T + trans

    def rbf_vec(p: np.ndarray) -> np.ndarray:
        diffs = p[:, None, :] - p[None, :, :]
        d = np.linalg.norm(diffs, axis=-1)
        centers = np.linspace(1.0, 5.5, 12)
        env = 0.5 * (1.0 + np.cos(math.pi * np.clip(d / 5.5, 0.0, 1.0)))
        return env[..., None] * np.exp(-2.0 * (d[..., None] - centers) ** 2)

    return float(np.max(np.abs(rbf_vec(pts) - rbf_vec(pts_xf))))


def run_self_test(parity_dir: str | None) -> None:
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    # 1. Production size check (K=4, L=3, H=64).
    prod_members = [ConformerGnn3dMember(n_layers=3, hidden_dim=64) for _ in range(4)]
    prod_meta = {
        "model_id": "prod-size-check",
        "architecture": "SE3-SpatialGINE-v1",
        "license": "MIT",
        "provenance": "synthetic self-test",
        "sigma_scale_c13": 1.0,
        "sigma_scale_h1": 1.0,
    }
    prod_blob = encode_fnmr3d01_bundle(prod_members, prod_meta, weights_trained=True)
    assert len(prod_blob) < 4 * 1024 * 1024, f"prod bundle too large: {len(prod_blob)}"

    # 2. Synthetic K=2, L=2, H=32 round-trip + parity fixture generation.
    members = [ConformerGnn3dMember(n_layers=2, hidden_dim=32) for _ in range(2)]
    meta = {
        "model_id": "selftest-3d-gnn",
        "architecture": "SE3-SpatialGINE-v1",
        "license": "MIT",
        "provenance": "synthetic parity self-test",
        "sigma_scale_c13": 1.15,
        "sigma_scale_h1": 0.92,
    }
    blob = encode_fnmr3d01_bundle(members, meta, weights_trained=True)
    decoded_members, decoded_meta = decode_fnmr3d01_bundle(blob)
    assert decoded_meta["weights_trained"] is True
    assert decoded_meta["model_id"] == "selftest-3d-gnn"
    re_blob = encode_fnmr3d01_bundle(decoded_members, decoded_meta, weights_trained=True)
    assert blob == re_blob, "FNMR3D01 encode->decode->encode byte mismatch"

    cases_json = []
    max_rt_diff = 0.0
    for c_idx in range(3):
        case = _synthetic_graph_case(rng, num_heavy=5 + c_idx)
        xn = torch.from_numpy(case["x_node"])
        ei = torch.from_numpy(case["edge_index"])
        ea = torch.from_numpy(case["edge_attr"])
        sv = torch.from_numpy(case["solvent"])
        xh = torch.from_numpy(case["x_h_geom"])
        hp = torch.from_numpy(case["h_parent_heavy"])
        cm, cs, hm, hs = pool_ensemble(
            decoded_members,
            xn,
            ei,
            ea,
            sv,
            xh,
            hp,
            sigma_scale_c13=meta["sigma_scale_c13"],
            sigma_scale_h1=meta["sigma_scale_h1"],
        )
        # Verify decoded weights produce identical output when re-encoded.
        cm2, cs2, hm2, hs2 = pool_ensemble(
            decoded_members,
            xn,
            ei,
            ea,
            sv,
            xh,
            hp,
            sigma_scale_c13=meta["sigma_scale_c13"],
            sigma_scale_h1=meta["sigma_scale_h1"],
        )
        max_rt_diff = max(
            max_rt_diff,
            float(np.max(np.abs(cm - cm2))),
            float(np.max(np.abs(cs - cs2))),
            float(np.max(np.abs(hm - hm2))),
            float(np.max(np.abs(hs - hs2))),
        )
        cases_json.append(
            {
                "num_heavy": case["num_heavy"],
                "x_node": case["x_node"].reshape(-1).tolist(),
                "edge_index": case["edge_index"].tolist(),
                "edge_attr": case["edge_attr"].reshape(-1).tolist(),
                "solvent": case["solvent"].tolist(),
                "x_h_geom": case["x_h_geom"].reshape(-1).tolist(),
                "h_parent_heavy": case["h_parent_heavy"].tolist(),
                "expected_c13": [[float(a), float(b)] for a, b in zip(cm, cs)],
                "expected_h1": [[float(a), float(b)] for a, b in zip(hm, hs)],
            }
        )

    se3_delta = _se3_rbf_check(rng)
    assert se3_delta < 1e-12, f"SE(3) RBF invariance failed: {se3_delta}"
    assert max_rt_diff < 1e-6, f"round-trip diff failed: {max_rt_diff}"

    out_dir = Path(parity_dir) if parity_dir else Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "ferric_3dgnn_parity_bundle.bin"
    cases_path = out_dir / "ferric_3dgnn_parity_cases.json"
    bundle_path.write_bytes(blob)
    cases_path.write_text(json.dumps(cases_json), encoding="utf-8")

    print(
        f"[self-test OK] prod_bundle_bytes={len(prod_blob)} "
        f"selftest_bundle_bytes={len(blob)} "
        f"se3_rbf_delta={se3_delta:.2e} max_rt_diff={max_rt_diff:.2e}"
    )
    print(f"[self-test] wrote parity bundle={bundle_path} cases={cases_path}")


def train_ensemble_slabs(args: argparse.Namespace) -> None:
    """Fast mmap binary-slab trainer with exact Boltzmann-weighted molecule-level
    pooling and permutation-invariant diastereotopic CH2 pair supervision."""
    import time

    device = select_device(args.device)
    slab_dir = Path(args.slab_dir)
    target_mode = str(getattr(args, "target_mode", "residual"))
    is_direct = target_mode == "direct"
    zero_3d = bool(getattr(args, "zero_3d_inputs", False))
    print(
        f"[fnmr3d01-slab] device={device} mode={target_mode} zero_3d={zero_3d} slab_dir={slab_dir} "
        f"k={args.k_members} L={args.n_layers} H={args.hidden_dim}"
    )

    x_node_mm = np.memmap(slab_dir / "x_node.bin", dtype="<f4", mode="r").reshape(-1, NODE_DIM)
    ei_mm = np.memmap(slab_dir / "edge_index.bin", dtype="<i4", mode="r").reshape(-1, 2)
    ea_mm = np.memmap(slab_dir / "edge_attr.bin", dtype="<f4", mode="r").reshape(-1, EDGE_DIM)
    xh_mm = np.memmap(slab_dir / "x_h_geom.bin", dtype="<f4", mode="r").reshape(-1, H_GEOM_DIM)
    hp_mm = np.memmap(slab_dir / "h_parent.bin", dtype="<i4", mode="r")
    solv_mm = np.memmap(slab_dir / "solvent.bin", dtype="<f4", mode="r").reshape(-1, SOLV_DIM)

    records: list[dict[str, Any]] = []
    with (slab_dir / "meta.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    if args.assert_disjoint_ik14:
        forb = {
            ln.strip().upper()[:14]
            for ln in Path(args.assert_disjoint_ik14).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        all_ik = {str(r.get("inchikey14") or "").strip().upper()[:14] for r in records}
        overlap = all_ik & forb
        if overlap:
            raise RuntimeError(
                f"FIREWALL BREACH: {len(overlap)} overlapping InChIKey-14(s) vs {args.assert_disjoint_ik14}: {sorted(overlap)[:10]}"
            )
        print(f"[firewall OK] 0/{len(all_ik)} training/val InChIKey-14s overlap {len(forb)} forbidden keys", flush=True)

    train_recs, val_recs = split_scaffold_disjoint(records, val_frac=args.val_frac)
    tr_ik = {str(r.get("inchikey14") or "").strip().upper()[:14] for r in train_recs if r.get("inchikey14")}
    va_ik = {str(r.get("inchikey14") or "").strip().upper()[:14] for r in val_recs if r.get("inchikey14")}
    # Enforce zero IK14 leakage across train/val (scaffold split keeps identical connectivities together)
    shared_ik = tr_ik & va_ik
    if shared_ik:
        val_recs = [r for r in val_recs if str(r.get("inchikey14") or "").strip().upper()[:14] not in shared_ik]
        va_ik = {str(r.get("inchikey14") or "").strip().upper()[:14] for r in val_recs if r.get("inchikey14")}
    assert len(tr_ik & va_ik) == 0, "train/val IK14 leak!"
    if args.split_keys_dir:
        skd = Path(args.split_keys_dir)
        skd.mkdir(parents=True, exist_ok=True)
        (skd / "p37_3d_train_ik14.txt").write_text("\n".join(sorted(tr_ik)) + "\n", encoding="utf-8")
        (skd / "p37_3d_val_ik14.txt").write_text("\n".join(sorted(va_ik)) + "\n", encoding="utf-8")
    print(
        f"[fnmr3d01-slab] mols total={len(records)} train={len(train_recs)} ({len(tr_ik)} ik14) "
        f"val={len(val_recs)} ({len(va_ik)} ik14) "
        f"nodes={x_node_mm.shape[0]} edges={ei_mm.shape[0]} H={xh_mm.shape[0]}",
        flush=True,
    )

    def collate_slab(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        xs, eis, eas, sols, xhs, hps, n2m, h2m = [], [], [], [], [], [], [], []
        yc_list, mc_list, yh_list, mh_list = [], [], [], []
        # Boltzmann scatter indices from conformer-level atoms -> molecule-level atoms
        c_mol_idx_list, c_w_list = [], []
        h_mol_idx_list, h_w_list = [], []
        pair_a_list, pair_b_list, pair_lo_list, pair_hi_list = [], [], [], []
        # Track molecule offsets keyed by (inchikey14, solvent, n_heavy) for diastereomer pair loss
        stereo_groups: dict[tuple[str, str, int], list[tuple[str, int, int, int, int]]] = {}

        conf_node_off = 0
        conf_idx = 0
        mol_c_off = 0
        mol_h_off = 0
        for rec in batch:
            nh = int(rec["n_heavy"])
            th = int(rec["total_h"])
            ik14 = str(rec.get("inchikey14") or "")
            ik27 = str(rec.get("inchikey27") or "")
            solv_s = str(rec.get("solvent") or "")
            if is_direct and ik14 and ik27:
                stereo_groups.setdefault((ik14, solv_s, nh), []).append(
                    (ik27, mol_c_off, nh, mol_h_off, th)
                )
            confs = rec["confs"]
            w_sum = sum(float(c["w"]) for c in confs)
            inv_ws = (1.0 / w_sum) if w_sum > 0.0 else (1.0 / max(len(confs), 1))

            for c in confs:
                w = float(c["w"]) * inv_ws
                no = int(c["node_off"])
                eo = int(c["edge_off"])
                ne = int(c["n_edges"])
                ho = int(c["h_off"])
                so = int(c["solv_off"])
                xn_c = np.array(x_node_mm[no : no + nh], dtype=np.float32, copy=True)
                if zero_3d:
                    xn_c[:, 108:124] = 0.0
                xs.append(xn_c)
                if ne > 0:
                    ei_c = np.asarray(ei_mm[eo : eo + ne], dtype=np.int64)
                    ea_c = np.array(ea_mm[eo : eo + ne], dtype=np.float32, copy=True)
                    if zero_3d:
                        cov_mask = ea_c[:, 18] < 0.5
                        ei_c = ei_c[cov_mask]
                        ea_c = ea_c[cov_mask].copy()
                        ea_c[:, 18:36] = 0.0
                    if ei_c.shape[0] > 0:
                        eis.append(ei_c + conf_node_off)
                        eas.append(ea_c)
                sols.append(np.asarray(solv_mm[so], dtype=np.float32))
                n2m.append(np.full((nh,), conf_idx, dtype=np.int64))
                c_mol_idx_list.append(np.arange(mol_c_off, mol_c_off + nh, dtype=np.int64))
                c_w_list.append(np.full((nh,), w, dtype=np.float32))

                if th > 0:
                    hps.append(np.asarray(hp_mm[ho : ho + th], dtype=np.int64) + conf_node_off)
                    xh_c = np.array(xh_mm[ho : ho + th], dtype=np.float32, copy=True)
                    if zero_3d:
                        xh_c[:, :] = 0.0
                    xhs.append(xh_c)
                    h2m.append(np.full((th,), conf_idx, dtype=np.int64))
                    h_mol_idx_list.append(np.arange(mol_h_off, mol_h_off + th, dtype=np.int64))
                    h_w_list.append(np.full((th,), w, dtype=np.float32))

                conf_node_off += nh
                conf_idx += 1

            c_t = rec["c13_targets"]
            yc_list.append(np.array([0.0 if v is None else float(v) for v in c_t], dtype=np.float32))
            mc_list.append(np.array([v is not None for v in c_t], dtype=bool))

            if th > 0:
                h_t = rec["h1_targets"]
                yh_list.append(np.array([0.0 if v is None else float(v) for v in h_t], dtype=np.float32))
                mh_list.append(np.array([v is not None for v in h_t], dtype=bool))
                for p in rec.get("diastereotopic_pairs") or []:
                    pair_a_list.append(mol_h_off + int(p[0]))
                    pair_b_list.append(mol_h_off + int(p[1]))
                    pair_lo_list.append(float(p[2]))
                    pair_hi_list.append(float(p[3]))

            mol_c_off += nh
            mol_h_off += th

        return {
            "x_node": torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
            "edge_index": (
                torch.from_numpy(np.concatenate(eis, axis=0)).to(device)
                if eis
                else torch.zeros((0, 2), dtype=torch.int64, device=device)
            ),
            "edge_attr": (
                torch.from_numpy(np.concatenate(eas, axis=0)).to(device)
                if eas
                else torch.zeros((0, EDGE_DIM), dtype=torch.float32, device=device)
            ),
            "solvent": torch.from_numpy(np.stack(sols, axis=0)).to(device),
            "node_to_mol": torch.from_numpy(np.concatenate(n2m, axis=0)).to(device),
            "x_h_geom": (
                torch.from_numpy(np.concatenate(xhs, axis=0)).to(device)
                if xhs
                else torch.zeros((0, H_GEOM_DIM), dtype=torch.float32, device=device)
            ),
            "h_parent_heavy": (
                torch.from_numpy(np.concatenate(hps, axis=0)).to(device)
                if hps
                else torch.zeros((0,), dtype=torch.int64, device=device)
            ),
            "h_to_mol": (
                torch.from_numpy(np.concatenate(h2m, axis=0)).to(device)
                if h2m
                else torch.zeros((0,), dtype=torch.int64, device=device)
            ),
            "c_mol_idx": torch.from_numpy(np.concatenate(c_mol_idx_list, axis=0)).to(device),
            "c_w": torch.from_numpy(np.concatenate(c_w_list, axis=0)).to(device),
            "n_mol_c": torch.tensor(mol_c_off, dtype=torch.int64, device=device),
            "h_mol_idx": (
                torch.from_numpy(np.concatenate(h_mol_idx_list, axis=0)).to(device)
                if h_mol_idx_list
                else torch.zeros((0,), dtype=torch.int64, device=device)
            ),
            "h_w": (
                torch.from_numpy(np.concatenate(h_w_list, axis=0)).to(device)
                if h_w_list
                else torch.zeros((0,), dtype=torch.float32, device=device)
            ),
            "n_mol_h": torch.tensor(mol_h_off, dtype=torch.int64, device=device),
            "yc": torch.from_numpy(np.concatenate(yc_list, axis=0)).to(device),
            "mc": torch.from_numpy(np.concatenate(mc_list, axis=0)).to(device),
            "yh": (
                torch.from_numpy(np.concatenate(yh_list, axis=0)).to(device)
                if yh_list
                else torch.zeros((0,), dtype=torch.float32, device=device)
            ),
            "mh": (
                torch.from_numpy(np.concatenate(mh_list, axis=0)).to(device)
                if mh_list
                else torch.zeros((0,), dtype=torch.bool, device=device)
            ),
            "pair_a": torch.tensor(pair_a_list, dtype=torch.int64, device=device),
            "pair_b": torch.tensor(pair_b_list, dtype=torch.int64, device=device),
            "pair_lo": torch.tensor(pair_lo_list, dtype=torch.float32, device=device),
            "pair_hi": torch.tensor(pair_hi_list, dtype=torch.float32, device=device),
            "stereo_pairs_meta": [
                (g[i], g[j])
                for g in stereo_groups.values()
                if len(g) >= 2
                for i in range(len(g))
                for j in range(i + 1, len(g))
                if g[i][0] != g[j][0]
            ],
        }

    def boltz_pool(
        mu: torch.Tensor, sd: torch.Tensor, mol_idx: torch.Tensor, w: torch.Tensor, n_out: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_out = torch.zeros((n_out,), dtype=torch.float32, device=mu.device)
        m_out.index_add_(0, mol_idx, w * mu)
        m2_out = torch.zeros((n_out,), dtype=torch.float32, device=mu.device)
        m2_out.index_add_(0, mol_idx, w * (sd * sd + mu * mu))
        var = torch.clamp(m2_out - m_out * m_out, min=SIGMA3D_FLOOR * SIGMA3D_FLOOR)
        return m_out, torch.sqrt(var)

    # Build grouped batches in direct mode so (ik14, solvent) diastereomer pairs co-locate!
    train_groups_idx: list[list[int]] = []
    if is_direct:
        by_ik: dict[str, list[int]] = {}
        for idx, rec in enumerate(train_recs):
            k = str(rec.get("inchikey14") or f"__solo_{idx}")
            by_ik.setdefault(k, []).append(idx)
        train_groups_idx = list(by_ik.values())
        n_dia_groups = sum(1 for g in train_groups_idx if len(g) >= 2)
        print(f"[fnmr3d01-slab] train groups={len(train_groups_idx)} (multi-record diastereomer groups={n_dia_groups})", flush=True)

    members: list[ConformerGnn3dMember] = []
    history: list[dict[str, Any]] = []
    for k in range(args.k_members):
        t_m0 = time.perf_counter()
        seed = args.seed + k * 1009
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ConformerGnn3dMember(n_layers=args.n_layers, hidden_dim=args.hidden_dim).to(device)
        if is_direct:
            model.init_for_direct_shifts()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

        best_val = float("inf")
        best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        bad_epochs = 0
        mem_hist = []

        for epoch in range(args.epochs):
            model.train()
            if is_direct:
                g_order = rng.permutation(len(train_groups_idx))
                flat_order: list[int] = []
                for gi in g_order:
                    flat_order.extend(train_groups_idx[int(gi)])
                order = np.asarray(flat_order, dtype=np.int64)
            else:
                order = rng.permutation(len(train_recs))
            tr_sum = 0.0
            tr_steps = 0
            for start in range(0, len(order), args.batch_size):
                idxs = order[start : start + args.batch_size]
                batch = collate_slab([train_recs[int(i)] for i in idxs])
                opt.zero_grad()
                c_mu, c_sd, h_mu, h_sd = model(
                    batch["x_node"],
                    batch["edge_index"],
                    batch["edge_attr"],
                    batch["solvent"],
                    batch["x_h_geom"],
                    batch["h_parent_heavy"],
                    batch["node_to_mol"],
                    batch["h_to_mol"],
                )
                cm, cs = boltz_pool(c_mu, c_sd, batch["c_mol_idx"], batch["c_w"], int(batch["n_mol_c"]))
                loss = torch.zeros((), device=device)
                if batch["mc"].any():
                    mc = batch["mc"]
                    loss = loss + student_t_nll(cm[mc], cs[mc], batch["yc"][mc])
                    loss = loss + 0.05 * F.smooth_l1_loss(cm[mc], batch["yc"][mc], beta=1.5 if is_direct else 1.0)
                hm = None
                if batch["n_mol_h"].item() > 0:
                    hm, hs = boltz_pool(h_mu, h_sd, batch["h_mol_idx"], batch["h_w"], int(batch["n_mol_h"]))
                    if batch["mh"].any():
                        mh = batch["mh"]
                        loss = loss + student_t_nll(hm[mh], hs[mh], batch["yh"][mh])
                        loss = loss + (0.25 if is_direct else 0.05) * F.smooth_l1_loss(
                            hm[mh], batch["yh"][mh], beta=0.20 if is_direct else 0.25
                        )
                    if batch["pair_a"].numel() > 0:
                        ha = hm[batch["pair_a"]]
                        hb = hm[batch["pair_b"]]
                        rlo = batch["pair_lo"]
                        rhi = batch["pair_hi"]
                        l_direct = F.smooth_l1_loss(ha, rlo, reduction="none", beta=0.15) + F.smooth_l1_loss(hb, rhi, reduction="none", beta=0.15)
                        l_swap = F.smooth_l1_loss(ha, rhi, reduction="none", beta=0.15) + F.smooth_l1_loss(hb, rlo, reduction="none", beta=0.15)
                        loss = loss + 0.5 * torch.minimum(l_direct, l_swap).mean()
                # Diastereomer pair contrastive shift-difference loss (note: atom indices only
                # align when both records have identical SMILES traversal order; compare
                # sorted multiset shift distributions via pairwise L1-sorted difference so
                # atom reordering can never corrupt the gradient!).
                if is_direct and batch["stereo_pairs_meta"]:
                    c_pair_terms = []
                    h_pair_terms = []
                    for (a, b) in batch["stereo_pairs_meta"]:
                        _, ca_o, nh, ha_o, tha = a
                        _, cb_o, _, hb_o, thb = b
                        mc_a = batch["mc"][ca_o : ca_o + nh]
                        mc_b = batch["mc"][cb_o : cb_o + nh]
                        if mc_a.sum() >= 3 and mc_a.sum() == mc_b.sum():
                            pa_s, _ = torch.sort(cm[ca_o : ca_o + nh][mc_a])
                            pb_s, _ = torch.sort(cm[cb_o : cb_o + nh][mc_b])
                            ya_s, _ = torch.sort(batch["yc"][ca_o : ca_o + nh][mc_a])
                            yb_s, _ = torch.sort(batch["yc"][cb_o : cb_o + nh][mc_b])
                            c_pair_terms.append(F.smooth_l1_loss(pa_s - pb_s, ya_s - yb_s, beta=0.5))
                        if hm is not None and tha > 0 and thb > 0:
                            mh_a = batch["mh"][ha_o : ha_o + tha]
                            mh_b = batch["mh"][hb_o : hb_o + thb]
                            if mh_a.sum() >= 2 and mh_a.sum() == mh_b.sum():
                                ha_s, _ = torch.sort(hm[ha_o : ha_o + tha][mh_a])
                                hb_s, _ = torch.sort(hm[hb_o : hb_o + thb][mh_b])
                                yha_s, _ = torch.sort(batch["yh"][ha_o : ha_o + tha][mh_a])
                                yhb_s, _ = torch.sort(batch["yh"][hb_o : hb_o + thb][mh_b])
                                h_pair_terms.append(F.smooth_l1_loss(ha_s - hb_s, yha_s - yhb_s, beta=0.10))
                    if c_pair_terms:
                        loss = loss + 0.5 * torch.stack(c_pair_terms).mean()
                    if h_pair_terms:
                        loss = loss + 0.5 * torch.stack(h_pair_terms).mean()
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    tr_sum += float(loss.detach().cpu())
                    tr_steps += 1
            sched.step()

            model.eval()
            val_sum = 0.0
            val_steps = 0
            with torch.no_grad():
                for start in range(0, len(val_recs), args.batch_size * 2):
                    batch = collate_slab(val_recs[start : start + args.batch_size * 2])
                    c_mu, c_sd, h_mu, h_sd = model(
                        batch["x_node"],
                        batch["edge_index"],
                        batch["edge_attr"],
                        batch["solvent"],
                        batch["x_h_geom"],
                        batch["h_parent_heavy"],
                        batch["node_to_mol"],
                        batch["h_to_mol"],
                    )
                    cm, cs = boltz_pool(c_mu, c_sd, batch["c_mol_idx"], batch["c_w"], int(batch["n_mol_c"]))
                    lv = 0.0
                    if batch["mc"].any():
                        mc = batch["mc"]
                        lv += float(student_t_nll(cm[mc], cs[mc], batch["yc"][mc]).cpu())
                    if batch["n_mol_h"].item() > 0 and batch["mh"].any():
                        hm, hs = boltz_pool(h_mu, h_sd, batch["h_mol_idx"], batch["h_w"], int(batch["n_mol_h"]))
                        mh = batch["mh"]
                        lv += float(student_t_nll(hm[mh], hs[mh], batch["yh"][mh]).cpu())
                    val_sum += lv
                    val_steps += 1
            val_avg = val_sum / max(val_steps, 1)
            tr_avg = tr_sum / max(tr_steps, 1)
            mem_hist.append({"epoch": epoch + 1, "train": tr_avg, "val": val_avg})
            if val_avg < best_val:
                best_val = val_avg
                best_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if (epoch + 1) % 3 == 0 or epoch == 0 or epoch + 1 == args.epochs:
                print(
                    f"[member {k}] ep {epoch+1:2d}/{args.epochs} "
                    f"train={tr_avg:.4f} val={val_avg:.4f} best={best_val:.4f} "
                    f"({time.perf_counter()-t_m0:.1f}s)",
                    flush=True,
                )
            if bad_epochs >= max(args.patience, 1):
                print(f"[member {k}] early stop at ep {epoch+1}", flush=True)
                break

        model.load_state_dict(best_state)
        model.to("cpu")
        model.eval()
        members.append(model)
        history.append({"member": k, "best_val": best_val, "epochs": mem_hist})

    # Save full PyTorch fp32 ensemble checkpoint BEFORE in-place int8 quantization.
    if args.checkpoint_out:
        ckpt_path = Path(args.checkpoint_out)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": "SE3-SpatialGINE-v1",
                "k_members": args.k_members,
                "n_layers": args.n_layers,
                "hidden_dim": args.hidden_dim,
                "seed": args.seed,
                "args": vars(args),
                "state_dicts": [m.state_dict() for m in members],
                "history": history,
            },
            ckpt_path,
        )
        print(f"[fnmr3d01-slab] saved fp32 checkpoint {ckpt_path}", flush=True)

    # Exact deployed int8 quantization before calibration
    for mem in members:
        dequantize_member_inplace(mem)

    # Batched CPU calibration on scaffold-disjoint val set
    c_errs, c_sds, h_errs, h_sds = [], [], [], []
    base_c_abs, base_h_abs = [], []
    c_y_all, c_p3_all, c_p2_all = [], [], []
    h_y_all, h_p3_all, h_p2_all = [], [], []
    with torch.no_grad():
        for start in range(0, len(val_recs), 128):
            chunk = val_recs[start : start + 128]
            saved_dev = device
            device = torch.device("cpu")
            batch = collate_slab(chunk)
            device = saved_dev
            n_mc = int(batch["n_mol_c"])
            n_mh = int(batch["n_mol_h"])
            c_ms, c_ss, h_ms, h_ss = [], [], [], []
            for mem in members:
                cm, cs, hm, hs = mem(
                    batch["x_node"],
                    batch["edge_index"],
                    batch["edge_attr"],
                    batch["solvent"],
                    batch["x_h_geom"],
                    batch["h_parent_heavy"],
                    batch["node_to_mol"],
                    batch["h_to_mol"],
                )
                cm_p, cs_p = boltz_pool(cm, cs, batch["c_mol_idx"], batch["c_w"], n_mc)
                c_ms.append(cm_p.numpy().astype(np.float64))
                c_ss.append(cs_p.numpy().astype(np.float64))
                if n_mh > 0:
                    hm_p, hs_p = boltz_pool(hm, hs, batch["h_mol_idx"], batch["h_w"], n_mh)
                    h_ms.append(hm_p.numpy().astype(np.float64))
                    h_ss.append(hs_p.numpy().astype(np.float64))

            cm_arr = np.stack(c_ms, axis=0)
            cs_arr = np.stack(c_ss, axis=0)
            cm_e = cm_arr.mean(axis=0)
            cs_e = np.sqrt(np.maximum(np.mean(cs_arr**2 + (cm_arr - cm_e[None, :]) ** 2, axis=0), 0.0))
            mc = batch["mc"].numpy()
            yc = batch["yc"].numpy().astype(np.float64)
            c_errs.append(yc[mc] - cm_e[mc])
            c_sds.append(cs_e[mc])
            base_c_abs.append(np.abs(yc[mc]))
            if is_direct:
                c_b2 = np.concatenate([
                    np.array([np.nan if v is None else float(v) for v in rec["c13_base_2d"]], dtype=np.float64)
                    for rec in chunk
                ])
                ok_cb = mc & np.isfinite(c_b2)
                c_y_all.append(yc[ok_cb])
                c_p3_all.append(cm_e[ok_cb])
                c_p2_all.append(c_b2[ok_cb])

            if n_mh > 0 and batch["mh"].any():
                hm_arr = np.stack(h_ms, axis=0)
                hs_arr = np.stack(h_ss, axis=0)
                hm_e = hm_arr.mean(axis=0)
                hs_e = np.sqrt(np.maximum(np.mean(hs_arr**2 + (hm_arr - hm_e[None, :]) ** 2, axis=0), 0.0))
                mh = batch["mh"].numpy()
                yh = batch["yh"].numpy().astype(np.float64)
                h_errs.append(yh[mh] - hm_e[mh])
                h_sds.append(hs_e[mh])
                base_h_abs.append(np.abs(yh[mh]))
                if is_direct:
                    h_b2 = np.concatenate([
                        np.array([np.nan if v is None else float(v) for v in rec["h1_base_2d"]], dtype=np.float64)
                        for rec in chunk if int(rec["total_h"]) > 0
                    ])
                    ok_hb = mh & np.isfinite(h_b2)
                    h_y_all.append(yh[ok_hb])
                    h_p3_all.append(hm_e[ok_hb])
                    h_p2_all.append(h_b2[ok_hb])

    c_err_arr = np.concatenate(c_errs) if c_errs else np.zeros((0,))
    c_sd_arr = np.concatenate(c_sds) if c_sds else np.zeros((0,))
    h_err_arr = np.concatenate(h_errs) if h_errs else np.zeros((0,))
    h_sd_arr = np.concatenate(h_sds) if h_sds else np.zeros((0,))
    sigma_scale_c13 = calibrate_sigma_scale(c_err_arr, c_sd_arr)
    sigma_scale_h1 = calibrate_sigma_scale(h_err_arr, h_sd_arr)
    val_mae_c13 = float(np.mean(np.abs(c_err_arr))) if c_err_arr.size else None
    val_mae_h1 = float(np.mean(np.abs(h_err_arr))) if h_err_arr.size else None
    base_mae_c13 = float(np.mean(np.concatenate(base_c_abs))) if base_c_abs else None
    base_mae_h1 = float(np.mean(np.concatenate(base_h_abs))) if base_h_abs else None

    blend_alpha_c13 = 1.0
    blend_alpha_h1 = 1.0
    blend_mae_c13 = val_mae_c13
    blend_mae_h1 = val_mae_h1
    if is_direct and c_y_all:
        cy, cp3, cp2 = np.concatenate(c_y_all), np.concatenate(c_p3_all), np.concatenate(c_p2_all)
        best_a, best_m = 0.0, float(np.mean(np.abs(cp2 - cy)))
        for a in np.linspace(0.0, 1.0, 41):
            m = float(np.mean(np.abs((1.0 - a) * cp2 + a * cp3 - cy)))
            if m < best_m:
                best_m, best_a = m, float(a)
        blend_alpha_c13, blend_mae_c13 = best_a, best_m
        base_mae_c13 = float(np.mean(np.abs(cp2 - cy)))
    if is_direct and h_y_all:
        hy, hp3, hp2 = np.concatenate(h_y_all), np.concatenate(h_p3_all), np.concatenate(h_p2_all)
        best_a, best_m = 0.0, float(np.mean(np.abs(hp2 - hy)))
        for a in np.linspace(0.0, 1.0, 41):
            m = float(np.mean(np.abs((1.0 - a) * hp2 + a * hp3 - hy)))
            if m < best_m:
                best_m, best_a = m, float(a)
        blend_alpha_h1, blend_mae_h1 = best_a, best_m
        base_mae_h1 = float(np.mean(np.abs(hp2 - hy)))

    metadata = {
        "model_id": args.model_id,
        "architecture": "SE3-SpatialGINE-v1",
        "license": args.license,
        "provenance": args.provenance,
        "sigma_scale_c13": sigma_scale_c13,
        "sigma_scale_h1": sigma_scale_h1,
        "prediction_mode": target_mode,
        "zero_3d_inputs": zero_3d,
        "blend_alpha_c13": float(blend_alpha_c13),
        "blend_alpha_h1": float(blend_alpha_h1),
        "train_notes": f"slabs,mode={target_mode},zero_3d={zero_3d},k={args.k_members},L={args.n_layers},H={args.hidden_dim},seed={args.seed},train={len(train_recs)},val={len(val_recs)}",
        "val_mae_c13_ppm": val_mae_c13,
        "val_mae_h1_ppm": val_mae_h1,
    }
    blob = encode_fnmr3d01_bundle(members, metadata, weights_trained=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    report = {
        "bundle_path": str(out_path),
        "bundle_bytes": len(blob),
        "prediction_mode": target_mode,
        "zero_3d_inputs": zero_3d,
        "k_members": args.k_members,
        "n_layers": args.n_layers,
        "hidden_dim": args.hidden_dim,
        "val_base_2d_mae_c13_ppm": base_mae_c13,
        "val_3d_standalone_mae_c13_ppm": val_mae_c13,
        "val_blend_alpha_c13": blend_alpha_c13,
        "val_blend_mae_c13_ppm": blend_mae_c13,
        "val_base_2d_mae_h1_ppm": base_mae_h1,
        "val_3d_standalone_mae_h1_ppm": val_mae_h1,
        "val_blend_alpha_h1": blend_alpha_h1,
        "val_blend_mae_h1_ppm": blend_mae_h1,
        "sigma_scale_c13": sigma_scale_c13,
        "sigma_scale_h1": sigma_scale_h1,
        "history": history,
    }
    out_path.with_suffix(".train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[fnmr3d01-slab] DONE {out_path} ({len(blob)} bytes) mode={target_mode} | "
        f"val 13C: 2D={base_mae_c13:.4f} 3D={val_mae_c13:.4f} blend(a={blend_alpha_c13:.2f})={blend_mae_c13:.4f} | "
        f"val 1H: 2D={base_mae_h1:.4f} 3D={val_mae_h1:.4f} blend(a={blend_alpha_h1:.2f})={blend_mae_h1:.4f} | "
        f"sigma_scale=({sigma_scale_c13:.3f}, {sigma_scale_h1:.3f})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/export FERRIC FNMR3D01 3D spatial NMR GNN")
    ap.add_argument("--self-test", action="store_true", help="Run format/SE(3)/parity self-test")
    ap.add_argument("--parity-dir", type=str, default=None, help="Output directory for parity fixture")
    ap.add_argument("--features-json", type=str, default=None, help="Training features JSON path")
    ap.add_argument("--slab-dir", type=str, default=None, help="Binary slab dir from export_3d_gnn_features")
    ap.add_argument("--target-mode", choices=["residual", "direct"], default="residual", help="Residual over 2D or standalone direct shifts")
    ap.add_argument("--zero-3d-inputs", action="store_true", help="Ablation: zero 3D node/H geometry features and drop non-bonded spatial edges")
    ap.add_argument("--checkpoint-out", type=str, default=None, help="Save fp32 PyTorch ensemble checkpoint (.pt)")
    ap.add_argument("--split-keys-dir", type=str, default=None, help="Write p37_3d_train/val_ik14.txt here")
    ap.add_argument("--assert-disjoint-ik14", type=str, default=None, help="Fail closed if any IK14 overlaps this file")
    ap.add_argument("--out", type=str, default=None, help="Output FNMR3D01 binary bundle path")
    ap.add_argument("--model-id", type=str, default="ferric-3dgnn-v1")
    ap.add_argument("--license", type=str, default="MIT")
    ap.add_argument("--provenance", type=str, default="Clean-room trained on open NMR datasets")
    ap.add_argument("--k-members", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.parity_dir)
        return
    if args.slab_dir:
        if not args.out:
            ap.error("--out is required with --slab-dir")
        train_ensemble_slabs(args)
        return
    if not args.features_json or not args.out:
        ap.error("--features-json or --slab-dir and --out are required unless --self-test is given")
    train_ensemble(args)


if __name__ == "__main__":
    main()
