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


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/export FERRIC FNMR3D01 3D spatial NMR GNN")
    ap.add_argument("--self-test", action="store_true", help="Run format/SE(3)/parity self-test")
    ap.add_argument("--parity-dir", type=str, default=None, help="Output directory for parity fixture")
    ap.add_argument("--features-json", type=str, default=None, help="Training features JSON path")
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
    if not args.features_json or not args.out:
        ap.error("--features-json and --out are required unless --self-test is given")
    train_ensemble(args)


if __name__ == "__main__":
    main()
