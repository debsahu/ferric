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
- Missing-flagged bulk solvent physics (eps_r, alpha, beta, pi*; zeroed when solvent_missing=1;
  sample concentration, temperature, and trace water/acid are unmodelled):
  Kamlet, M. J., Abboud, J.-L. M., Abraham, M. H. & Taft, R. W. (1983). J. Org. Chem. 48, 2877-2887;
  Abraham, M. H. (1993). Chem. Soc. Rev. 22, 73-83;
  Marcus, Y. (1993). Chem. Soc. Rev. 22, 409-416;
  Reichardt, C. & Welton, T. (2011). Solvents and Solvent Effects in Organic Chemistry, 4th ed.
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
NODE_FEAT_DIM_V2 = 92
HBOND_FEAT_DIM = 16
NODE_FEAT_DIM_V2_HBOND = NODE_FEAT_DIM_V2 + HBOND_FEAT_DIM
EDGE_FEAT_DIM_V2 = 18
SOLVENT_DIM = 7
SOLVENT_PHYS_DIM = 5
SOLVENT_TOTAL_DIM_T25_1 = SOLVENT_DIM + SOLVENT_PHYS_DIM
SIGMA_FLOOR = 1e-3
LAYER_NORM_EPS = 1e-5

FERRIC_NMRGNN_MAGIC = b"FNMRGN01"
FERRIC_NMRGNN_VERSION = 1
FERRIC_NMRGNN_VERSION_V2 = 2
FLAG_WEIGHTS_TRAINED = 1
V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD = 1
V2_ENSEMBLE_FLAG_HAS_XH_HEAD = 2
V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS = 4

FERRIC_SCAFFOLD_MAGIC = b"FERRSCAF"
FERRIC_SCAFFOLD_VERSION = 1

STUDENT_T5_NU = 5.0
STUDENT_T5_COV_1SIGMA = 0.6367825323508773
STUDENT_T5_COV_2SIGMA = 0.8980605211701418
STUDENT_T5_Q68 = 1.1036682729560623
STUDENT_T5_Q95 = 2.5705818356363146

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


def lookup_hose_for_records_detailed(
    records: Sequence[Dict[str, Any]],
    tables: OnmrTablesPy,
    nucleus: str,
    for_fusion: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query ONMR v2 tables for every target atom in `records`, matching `nmr_predict.rs`
    and `run_e6_e8_fusion.py` (`prefer_solv_ge3` for 13C, `prefer_solv_ge2` for 1H).

    Returns `(mus, sds, counts, levels, is_solv_matched)`.
    """
    main_t = tables.c13 if nucleus == "13C" else tables.h1
    solv_t = tables.solv_c13 if nucleus == "13C" else tables.solv_h1
    targets_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    hose_key = "c13_hose_hashes" if nucleus == "13C" else "h1_hose_hashes"
    solv_mode = HOSE_FUSION_CONFIG.get("solvent_mode", {}).get(nucleus, "prefer_solv_ge2")
    min_lv = int(HOSE_FUSION_CONFIG["min_sphere_level"])

    mus: List[float] = []
    sds: List[float] = []
    counts: List[int] = []
    levels: List[int] = []
    is_solv_matched: List[bool] = []

    for rec in records:
        hose_by_hi = {e["heavy_idx"]: e for e in rec[hose_key]}
        use_solv = solv_t is not None and int(rec["solvent_idx"]) < 6
        for hi, _ in rec[targets_key]:
            entry = hose_by_hi.get(hi)
            pool_hit = None
            solv_hit = None
            if entry is not None:
                base_h = entry["base_hashes"]
                solv_h = entry["solvent_hashes"]
                for level in range(6, -1, -1):
                    if pool_hit is None:
                        res = main_t.get(base_h[level])
                        if res is not None and res[2] >= 1:
                            pool_hit = (res[0], res[1], res[2], level)
                    if use_solv and solv_hit is None:
                        sres = solv_t.get(solv_h[level])  # type: ignore[union-attr]
                        if sres is not None and sres[2] >= 1:
                            solv_hit = (sres[0], sres[1], sres[2], level)
                    if pool_hit is not None and (not use_solv or solv_hit is not None):
                        break

            chosen = pool_hit
            chosen_solv = False
            if solv_hit is not None:
                s_lv = solv_hit[3]
                s_cnt = solv_hit[2]
                p_cnt = pool_hit[2] if pool_hit is not None else 0
                p_lv = pool_hit[3] if pool_hit is not None else -1
                if for_fusion:
                    if solv_mode == "prefer_solv_ge3":
                        use_s = (s_lv >= min_lv) and (s_cnt >= 3)
                    elif solv_mode == "prefer_solv_ge2":
                        use_s = (s_lv >= min_lv) and (s_cnt >= 2 or p_cnt < 2)
                    else:
                        use_s = False
                    if use_s:
                        chosen = solv_hit
                        chosen_solv = True
                else:
                    if solv_mode == "prefer_solv_ge3":
                        use_s = (s_cnt >= 3) and (s_lv >= 4 or pool_hit is None or s_lv >= p_lv)
                    else:
                        use_s = (s_cnt >= 2 or p_cnt < 2) and (s_lv >= 4 or pool_hit is None or s_lv >= p_lv)
                    if use_s or pool_hit is None:
                        chosen = solv_hit
                        chosen_solv = True

            if chosen is None:
                mus.append(float("nan"))
                sds.append(float("nan"))
                counts.append(0)
                levels.append(-1)
                is_solv_matched.append(False)
            else:
                mus.append(chosen[0])
                sds.append(chosen[1])
                counts.append(chosen[2])
                levels.append(chosen[3])
                is_solv_matched.append(chosen_solv)

    return (
        np.asarray(mus, dtype=np.float64),
        np.asarray(sds, dtype=np.float64),
        np.asarray(counts, dtype=np.int32),
        np.asarray(levels, dtype=np.int32),
        np.asarray(is_solv_matched, dtype=bool),
    )


def lookup_hose_for_records(
    records: Sequence[Dict[str, Any]],
    tables: OnmrTablesPy,
    nucleus: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Query ONMR v2 tables for every target atom in `records`, matching `nmr_predict.rs`."""
    mus, sds, counts, levels, _ = lookup_hose_for_records_detailed(records, tables, nucleus, for_fusion=True)
    return mus, sds, counts, levels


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


class EdgeGatedLayerV2Model(nn.Module):
    """Residual edge-gated & edge-updated MP layer with sum + degree-scaled mean (FERRIC_NMRGNN_V2)."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.eps = nn.Parameter(torch.zeros(()))
        self.edge_u = nn.Linear(hidden_dim, edge_dim)
        self.edge_v = nn.Linear(hidden_dim, edge_dim)
        self.edge_e = nn.Linear(edge_dim, edge_dim)
        self.edge_norm = nn.LayerNorm(edge_dim, eps=LAYER_NORM_EPS)
        self.gate_e = nn.Linear(edge_dim, hidden_dim)
        self.msg_e = nn.Linear(edge_dim, hidden_dim)
        self.alpha_mean = nn.Parameter(torch.zeros(hidden_dim))
        self.mlp1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.mlp2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        inv_deg: torch.Tensor,
        qat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if e.shape[0] > 0:
            eu = apply_linear(self.edge_u, h, qat)
            ev = apply_linear(self.edge_v, h, qat)
            ee = apply_linear(self.edge_e, e, qat)
            e_upd = self.edge_norm(eu[src] + ev[dst] + ee)
            e_next = e + F.silu(e_upd)
            gate = torch.sigmoid(apply_linear(self.gate_e, e_next, qat))
            me = apply_linear(self.msg_e, e_next, qat)
            msg = gate * F.silu(h[src] + me)
            agg_sum = torch.zeros_like(h)
            agg_sum.index_add_(0, dst, msg)
        else:
            e_next = e
            agg_sum = torch.zeros_like(h)
        agg_mean = agg_sum * inv_deg
        comb = (1.0 + self.eps) * h + agg_sum + self.alpha_mean * agg_mean
        z1 = F.silu(self.norm1(apply_linear(self.mlp1, comb, qat)))
        z2 = self.norm2(apply_linear(self.mlp2, z1, qat))
        return h + z2, e_next


class NmrGnnV2MemberModel(nn.Module):
    """FERRIC_NMRGNN_V2 edge-gated GNN with multi-scale JK, dual/separate head, and optional X-H residual."""

    def __init__(
        self,
        node_feat_dim: int = NODE_FEAT_DIM_V2,
        edge_feat_dim: int = EDGE_FEAT_DIM_V2,
        hidden_dim: int = 136,
        edge_dim: int = 48,
        num_layers: int = 7,
        shared_dual_head: bool = True,
        has_xh_head: bool = True,
        has_solvent_physics: bool = False,
        init_mu_bias: float = 0.0,
        init_mu_w_std: Optional[float] = None,
        init_sig_bias: float = 0.0,
        init_mu_bias_h1: float = 4.5,
    ) -> None:
        super().__init__()
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_layers = num_layers
        self.shared_dual_head = shared_dual_head
        self.has_xh_head = has_xh_head
        self.has_solvent_physics = has_solvent_physics

        s_dim = SOLVENT_TOTAL_DIM_T25_1 if has_solvent_physics else SOLVENT_DIM
        xh_slice = (19 + HBOND_FEAT_DIM) if node_feat_dim == NODE_FEAT_DIM_V2_HBOND else 19

        self.node_enc = nn.Linear(node_feat_dim + s_dim, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.edge_init = nn.Linear(edge_feat_dim, edge_dim)
        self.edge_init_norm = nn.LayerNorm(edge_dim, eps=LAYER_NORM_EPS)
        self.layers = nn.ModuleList([EdgeGatedLayerV2Model(hidden_dim, edge_dim) for _ in range(num_layers)])

        jk_dim = 3 * hidden_dim + s_dim
        self.head_fc1 = nn.Linear(jk_dim, hidden_dim)
        self.head_norm = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
        self.head_fc2 = nn.Linear(hidden_dim, 2)

        if shared_dual_head:
            self.head_h1_fc1: Optional[nn.Linear] = nn.Linear(jk_dim, hidden_dim)
            self.head_h1_norm: Optional[nn.LayerNorm] = nn.LayerNorm(hidden_dim, eps=LAYER_NORM_EPS)
            self.head_h1_fc2: Optional[nn.Linear] = nn.Linear(hidden_dim, 2)
        else:
            self.head_h1_fc1 = None
            self.head_h1_norm = None
            self.head_h1_fc2 = None

        if has_xh_head:
            self.xh_fc1: Optional[nn.Linear] = nn.Linear(hidden_dim + xh_slice + s_dim, hidden_dim // 2)
            self.xh_norm: Optional[nn.LayerNorm] = nn.LayerNorm(hidden_dim // 2, eps=LAYER_NORM_EPS)
            self.xh_fc2: Optional[nn.Linear] = nn.Linear(hidden_dim // 2, 2)
            with torch.no_grad():
                self.xh_fc2.weight.normal_(0.0, 0.02)
                self.xh_fc2.bias.zero_()
        else:
            self.xh_fc1 = None
            self.xh_norm = None
            self.xh_fc2 = None

        with torch.no_grad():
            if init_mu_w_std is not None:
                self.head_fc2.weight[0].normal_(0.0, init_mu_w_std)
            self.head_fc2.bias[0] = float(init_mu_bias)
            self.head_fc2.bias[1] = float(init_sig_bias)
            if self.head_h1_fc2 is not None:
                self.head_h1_fc2.weight[0].normal_(0.0, 0.5 / math.sqrt(hidden_dim))
                self.head_h1_fc2.bias[0] = float(init_mu_bias_h1)
                self.head_h1_fc2.bias[1] = -2.0

    def encode_trunk(
        self,
        x_node: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
        node_solvent: torch.Tensor,
        inv_deg: torch.Tensor,
        qat: bool = False,
    ) -> torch.Tensor:
        x_in = torch.cat([x_node, node_solvent], dim=-1)
        h = F.silu(self.node_norm(apply_linear(self.node_enc, x_in, qat)))
        h_0 = h
        h_2 = h
        jk_tap = 1 if self.num_layers >= 2 else 0
        e = F.silu(self.edge_init_norm(apply_linear(self.edge_init, edge_attr, qat)))
        for l_idx, layer in enumerate(self.layers):
            h, e = layer(h, e, src, dst, inv_deg, qat=qat)
            if l_idx == jk_tap:
                h_2 = h
        return torch.cat([h_0, h_2, h, node_solvent], dim=-1)

    def forward_head(
        self,
        jk: torch.Tensor,
        x_node: torch.Tensor,
        node_solvent: torch.Tensor,
        head_type: str = "primary",
        qat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if head_type == "h1" and self.head_h1_fc1 is not None:
            fc1, norm, fc2 = self.head_h1_fc1, self.head_h1_norm, self.head_h1_fc2
        else:
            fc1, norm, fc2 = self.head_fc1, self.head_norm, self.head_fc2
        head_h = F.silu(norm(apply_linear(fc1, jk, qat)))  # type: ignore[arg-type]
        out = apply_linear(fc2, head_h, qat)  # type: ignore[arg-type]
        mu = out[:, 0]
        raw_sig = out[:, 1]
        if self.xh_fc1 is not None and (not self.shared_dual_head or head_type == "h1"):
            is_xh = (x_node[:, 0] < 0.5).to(out.dtype)
            if self.node_feat_dim == NODE_FEAT_DIM_V2_HBOND:
                xh_node = torch.cat(
                    [x_node[:, 44:63], x_node[:, NODE_FEAT_DIM_V2:NODE_FEAT_DIM_V2_HBOND]],
                    dim=-1,
                )
            else:
                xh_node = x_node[:, 44:63]
            xh_feats = torch.cat([head_h, xh_node, node_solvent], dim=-1)
            xh_h = F.silu(self.xh_norm(apply_linear(self.xh_fc1, xh_feats, qat)))  # type: ignore[arg-type]
            xh_delta = apply_linear(self.xh_fc2, xh_h, qat)  # type: ignore[arg-type]
            mu = mu + is_xh * xh_delta[:, 0]
            raw_sig = raw_sig + is_xh * xh_delta[:, 1]
        sigma = F.softplus(raw_sig) + SIGMA_FLOOR
        return mu, sigma

    def forward(
        self,
        x_node: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
        node_solvent: torch.Tensor,
        inv_deg: torch.Tensor,
        head_type: str = "primary",
        qat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        jk = self.encode_trunk(x_node, src, dst, edge_attr, node_solvent, inv_deg, qat=qat)
        return self.forward_head(jk, x_node, node_solvent, head_type=head_type, qat=qat)


def extract_v2_mol_features(
    x1: np.ndarray,
    ei: np.ndarray,
    ea1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Augment V1 `[n, 44]` / `[e, 14]` features to permutation-invariant V2 `[n, 92]` / `[e, 18]`."""
    n = x1.shape[0]
    m_edges = ei.shape[0]
    x2 = np.zeros((n, NODE_FEAT_DIM_V2), dtype=np.float32)
    x2[:, :NODE_FEAT_DIM] = x1[:, :NODE_FEAT_DIM]
    ea2 = np.zeros((m_edges, EDGE_FEAT_DIM_V2), dtype=np.float32)
    if m_edges > 0:
        ea2[:, :EDGE_FEAT_DIM] = ea1[:, :EDGE_FEAT_DIM]

    adj: List[List[Tuple[int, int, int]]] = [[] for _ in range(n)]
    for e_idx in range(m_edges):
        u = int(ei[e_idx, 0])
        v = int(ei[e_idx, 1])
        if ea1[e_idx, 3] > 0.5:
            bo = 4
        elif ea1[e_idx, 2] > 0.5:
            bo = 3
        elif ea1[e_idx, 1] > 0.5:
            bo = 2
        else:
            bo = 1
        adj[u].append((v, bo, e_idx))

    el_idx = np.argmax(x1[:, :12], axis=1)
    has_h = x1[:, 12] < 0.5
    neg_q = x1[:, 22] > 0.5
    is_sp = x1[:, 25] > 0.5
    is_sp2 = x1[:, 26] > 0.5
    is_arom = x1[:, 29] > 0.5
    in_ring = x1[:, 30] > 0.5
    in_ring5 = x1[:, 33] > 0.5
    in_ring6 = x1[:, 34] > 0.5
    is_fused = x1[:, 36] > 0.5
    is_carbonyl_c = x1[:, 38] > 0.5

    has_double_to_o = np.zeros(n, dtype=bool)
    has_triple = np.zeros(n, dtype=bool)
    c_eq_s_c = np.zeros(n, dtype=bool)
    is_so_or_so2 = np.zeros(n, dtype=bool)
    is_po = np.zeros(n, dtype=bool)
    is_nitro_n = np.zeros(n, dtype=bool)
    for i in range(n):
        cnt_o_pi = 0
        for nb, bo, _ in adj[i]:
            nb_el = int(el_idx[nb])
            if bo == 2:
                if nb_el == 2:
                    has_double_to_o[i] = True
                    cnt_o_pi += 1
                if el_idx[i] == 0 and nb_el == 5:
                    c_eq_s_c[i] = True
            elif bo == 3:
                has_triple[i] = True
            elif bo == 1 and nb_el == 2 and neg_q[nb]:
                cnt_o_pi += 1
        if el_idx[i] == 5 and cnt_o_pi >= 1:
            is_so_or_so2[i] = True
        if el_idx[i] == 4 and cnt_o_pi >= 1:
            is_po[i] = True
        if el_idx[i] == 1 and cnt_o_pi >= 2:
            is_nitro_n[i] = True

    for i in range(n):
        if not has_h[i]:
            continue
        el = int(el_idx[i])
        nbs = [nb for nb, _, _ in adj[i]]
        if el == 0:
            x2[i, 54] = 1.0
        elif el == 2:
            if any(is_carbonyl_c[nb] for nb in nbs):
                x2[i, 44] = 1.0
            elif any(is_arom[nb] for nb in nbs):
                x2[i, 45] = 1.0
            elif any((int(el_idx[nb]) == 0 and not is_arom[nb] and is_sp2[nb] and not is_carbonyl_c[nb]) for nb in nbs):
                x2[i, 46] = 1.0
            else:
                x2[i, 47] = 1.0
        elif el == 1:
            if is_arom[i]:
                x2[i, 49] = 1.0
            elif any((is_carbonyl_c[nb] or c_eq_s_c[nb]) for nb in nbs):
                x2[i, 48] = 1.0
            elif any((is_so_or_so2[nb] or is_po[nb]) for nb in nbs):
                x2[i, 50] = 1.0
            elif any(is_arom[nb] for nb in nbs):
                x2[i, 51] = 1.0
            else:
                x2[i, 52] = 1.0
        else:
            x2[i, 53] = 1.0

    spd = np.full((n, n), 255, dtype=np.uint8)
    for src in range(n):
        dist = spd[src]
        dist[src] = 0
        q = collections.deque([src])
        while q:
            u = q.popleft()
            du = int(dist[u])
            for v, _, _ in adj[u]:
                if dist[v] == 255:
                    dist[v] = du + 1
                    q.append(v)

    is_donor = np.array([has_h[i] and int(el_idx[i]) in (1, 2) for i in range(n)], dtype=bool)
    is_o_acc = np.zeros(n, dtype=bool)
    is_n_acc = np.zeros(n, dtype=bool)
    for i in range(n):
        el = int(el_idx[i])
        if el == 2:
            if (neg_q[i] and not has_h[i]) or any((bo == 2 and int(el_idx[nb]) in (0, 1, 4, 5)) for nb, bo, _ in adj[i]):
                is_o_acc[i] = True
        elif el == 1 and not has_h[i]:
            if (is_arom[i] and len(adj[i]) <= 2) or any((bo == 2 and int(el_idx[nb]) == 0) for nb, bo, _ in adj[i]):
                is_n_acc[i] = True
    is_acc = is_o_acc | is_n_acc

    for d_idx in range(n):
        if not is_donor[d_idx]:
            continue
        conj_dist = [255] * n
        conj_dist[d_idx] = 0
        q = collections.deque([d_idx])
        while q:
            u = q.popleft()
            du = conj_dist[u]
            if du >= 4:
                continue
            for v, _, _ in adj[u]:
                if spd[d_idx, v] == du + 1:
                    u_ok = (u == d_idx) or bool(is_sp2[u] or is_arom[u])
                    if u_ok and conj_dist[v] > du + 1:
                        conj_dist[v] = du + 1
                        if du + 1 < 4 and (is_sp2[v] or is_arom[v]):
                            q.append(v)
        for a_idx in range(n):
            if not is_acc[a_idx]:
                continue
            d = int(spd[d_idx, a_idx])
            if d in (2, 3, 4):
                if d == 2:
                    x2[d_idx, 55] = 1.0
                elif d == 3:
                    x2[d_idx, 56] = 1.0
                    if conj_dist[a_idx] == 3:
                        x2[d_idx, 58] = 1.0
                elif d == 4:
                    x2[d_idx, 57] = 1.0
                    if conj_dist[a_idx] == 4:
                        x2[d_idx, 59] = 1.0
                if is_o_acc[a_idx]:
                    x2[d_idx, 60] = 1.0
                if is_n_acc[a_idx]:
                    x2[d_idx, 61] = 1.0
                x2[a_idx, 62] = 1.0

    arom_nodes = np.where(is_arom)[0]
    carb_nodes = np.where(is_carbonyl_c)[0]
    het_nodes = np.where((el_idx == 1) | (el_idx == 2) | (el_idx == 3) | (el_idx == 5) | (el_idx == 6) | (el_idx == 7) | (el_idx == 8))[0]
    for i in range(n):
        d_row = spd[i]
        da = int(d_row[arom_nodes].min()) if len(arom_nodes) > 0 else 255
        x2[i, 63 + min(da, 4)] = 1.0
        dc = int(d_row[carb_nodes].min()) if len(carb_nodes) > 0 else 255
        x2[i, 68 + min(dc, 4)] = 1.0
        dh = int(d_row[het_nodes].min()) if len(het_nodes) > 0 else 255
        x2[i, 73 + min(dh, 4)] = 1.0
        if len(arom_nodes) > 0:
            ad = d_row[arom_nodes]
            x2[i, 78] = min(int(np.sum((ad >= 1) & (ad <= 2))), 6) / 6.0
            x2[i, 79] = min(int(np.sum((ad >= 1) & (ad <= 3))), 10) / 10.0

    for i in range(n):
        c_nb = n_nb = o_nb = s_nb = hal_nb = pi_on_nb = 0
        ewg_adj = False
        alpha_sp = False
        for nb, bo, _ in adj[i]:
            nel = int(el_idx[nb])
            if nel == 0:
                c_nb += 1
            elif nel == 1:
                n_nb += 1
            elif nel == 2:
                o_nb += 1
            elif nel == 5:
                s_nb += 1
            elif nel in (3, 6, 7, 8):
                hal_nb += 1
            if nel in (1, 2) and bo >= 2:
                pi_on_nb += 1
            if is_nitro_n[nb] or is_so_or_so2[nb] or (nel == 0 and has_triple[nb]):
                ewg_adj = True
            if is_sp[nb]:
                alpha_sp = True
        x2[i, 80] = min(c_nb, 4) / 4.0
        x2[i, 81] = min(n_nb, 4) / 4.0
        x2[i, 82] = min(o_nb, 4) / 4.0
        x2[i, 83] = min(s_nb, 4) / 4.0
        x2[i, 84] = min(hal_nb, 4) / 4.0
        x2[i, 85] = min(pi_on_nb, 3) / 3.0
        if ewg_adj:
            x2[i, 86] = 1.0
        if is_arom[i] and any(is_arom[j] and int(el_idx[j]) in (1, 2, 5) and spd[i, j] <= 2 for j in range(n)):
            x2[i, 87] = 1.0
        if in_ring[i] and (len(adj[i]) >= 3 or is_fused[i]):
            x2[i, 88] = 1.0
        if is_arom[i] and in_ring5[i]:
            x2[i, 89] = 1.0
        if is_arom[i] and in_ring6[i]:
            x2[i, 90] = 1.0
        if alpha_sp:
            x2[i, 91] = 1.0

    for e_idx in range(m_edges):
        u = int(ei[e_idx, 0])
        v = int(ei[e_idx, 1])
        is_arom_e = ea1[e_idx, 3] > 0.5
        is_single = ea1[e_idx, 0] > 0.5
        is_double = ea1[e_idx, 1] > 0.5
        if is_single:
            if (is_carbonyl_c[u] and int(el_idx[v]) == 1) or (is_carbonyl_c[v] and int(el_idx[u]) == 1):
                ea2[e_idx, 14] = 1.0
            if (is_carbonyl_c[u] and int(el_idx[v]) == 2 and len(adj[v]) >= 2) or (
                is_carbonyl_c[v] and int(el_idx[u]) == 2 and len(adj[u]) >= 2
            ):
                ea2[e_idx, 15] = 1.0
        if is_double and not is_arom_e and (in_ring[u] != in_ring[v]):
            ea2[e_idx, 16] = 1.0
        if is_arom[u] and is_arom[v]:
            ea2[e_idx, 17] = 1.0

    return x2, ea2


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


def _write_v2_ensemble(
    buf: bytearray,
    members: Sequence[NmrGnnV2MemberModel],
    sigma_scale: float,
    sigma_scale_h1: float,
) -> None:
    m0 = members[0]
    buf.extend(
        struct.pack(
            "<HHHHHH",
            len(members),
            m0.hidden_dim,
            m0.edge_dim,
            m0.num_layers,
            m0.node_feat_dim,
            m0.edge_feat_dim,
        )
    )
    ens_flags = 0
    if m0.shared_dual_head:
        ens_flags |= V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD
    if m0.has_xh_head:
        ens_flags |= V2_ENSEMBLE_FLAG_HAS_XH_HEAD
    if getattr(m0, "has_solvent_physics", False):
        ens_flags |= V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS
    buf.extend(struct.pack("<Bff", ens_flags, float(sigma_scale), float(sigma_scale_h1)))
    for m in members:
        _write_quant_linear(buf, m.node_enc)
        _write_layer_norm(buf, m.node_norm)
        _write_quant_linear(buf, m.edge_init)
        _write_layer_norm(buf, m.edge_init_norm)
        for layer in m.layers:
            buf.extend(struct.pack("<f", float(layer.eps.detach().cpu().item())))
            _write_quant_linear(buf, layer.edge_u)
            _write_quant_linear(buf, layer.edge_v)
            _write_quant_linear(buf, layer.edge_e)
            _write_layer_norm(buf, layer.edge_norm)
            _write_quant_linear(buf, layer.gate_e)
            _write_quant_linear(buf, layer.msg_e)
            buf.extend(layer.alpha_mean.detach().cpu().numpy().astype("<f4").tobytes())
            _write_quant_linear(buf, layer.mlp1)
            _write_layer_norm(buf, layer.norm1)
            _write_quant_linear(buf, layer.mlp2)
            _write_layer_norm(buf, layer.norm2)
        _write_quant_linear(buf, m.head_fc1)
        _write_layer_norm(buf, m.head_norm)
        _write_quant_linear(buf, m.head_fc2)
        if m0.shared_dual_head:
            _write_quant_linear(buf, m.head_h1_fc1)  # type: ignore[arg-type]
            _write_layer_norm(buf, m.head_h1_norm)  # type: ignore[arg-type]
            _write_quant_linear(buf, m.head_h1_fc2)  # type: ignore[arg-type]
        if m0.has_xh_head:
            _write_quant_linear(buf, m.xh_fc1)  # type: ignore[arg-type]
            _write_layer_norm(buf, m.xh_norm)  # type: ignore[arg-type]
            _write_quant_linear(buf, m.xh_fc2)  # type: ignore[arg-type]


def _read_v2_ensemble(buf: bytes, pos: int) -> Tuple[List[NmrGnnV2MemberModel], float, float, bool, int]:
    n_members, hidden_dim, edge_dim, num_layers, node_feat_dim, edge_feat_dim = struct.unpack_from("<HHHHHH", buf, pos)
    pos += 12
    ens_flags, sigma_scale, sigma_scale_h1 = struct.unpack_from("<Bff", buf, pos)
    pos += 9
    shared_dual_head = (ens_flags & V2_ENSEMBLE_FLAG_SHARED_DUAL_HEAD) != 0
    has_xh_head = (ens_flags & V2_ENSEMBLE_FLAG_HAS_XH_HEAD) != 0
    has_solvent_physics = (ens_flags & V2_ENSEMBLE_FLAG_HAS_SOLVENT_PHYSICS) != 0
    members: List[NmrGnnV2MemberModel] = []
    for _ in range(n_members):
        m = NmrGnnV2MemberModel(
            node_feat_dim=node_feat_dim,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_layers=num_layers,
            shared_dual_head=shared_dual_head,
            has_xh_head=has_xh_head,
            has_solvent_physics=has_solvent_physics,
        )
        pos = _read_quant_linear_into(buf, pos, m.node_enc)
        pos = _read_layer_norm_into(buf, pos, m.node_norm)
        pos = _read_quant_linear_into(buf, pos, m.edge_init)
        pos = _read_layer_norm_into(buf, pos, m.edge_init_norm)
        for layer in m.layers:
            eps = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
            with torch.no_grad():
                layer.eps.fill_(eps)
            pos = _read_quant_linear_into(buf, pos, layer.edge_u)
            pos = _read_quant_linear_into(buf, pos, layer.edge_v)
            pos = _read_quant_linear_into(buf, pos, layer.edge_e)
            pos = _read_layer_norm_into(buf, pos, layer.edge_norm)
            pos = _read_quant_linear_into(buf, pos, layer.gate_e)
            pos = _read_quant_linear_into(buf, pos, layer.msg_e)
            alpha = np.frombuffer(buf, dtype="<f4", count=hidden_dim, offset=pos)
            pos += 4 * hidden_dim
            with torch.no_grad():
                layer.alpha_mean.copy_(torch.from_numpy(alpha.astype(np.float32).copy()))
            pos = _read_quant_linear_into(buf, pos, layer.mlp1)
            pos = _read_layer_norm_into(buf, pos, layer.norm1)
            pos = _read_quant_linear_into(buf, pos, layer.mlp2)
            pos = _read_layer_norm_into(buf, pos, layer.norm2)
        pos = _read_quant_linear_into(buf, pos, m.head_fc1)
        pos = _read_layer_norm_into(buf, pos, m.head_norm)
        pos = _read_quant_linear_into(buf, pos, m.head_fc2)
        if shared_dual_head:
            pos = _read_quant_linear_into(buf, pos, m.head_h1_fc1)  # type: ignore[arg-type]
            pos = _read_layer_norm_into(buf, pos, m.head_h1_norm)  # type: ignore[arg-type]
            pos = _read_quant_linear_into(buf, pos, m.head_h1_fc2)  # type: ignore[arg-type]
        if has_xh_head:
            pos = _read_quant_linear_into(buf, pos, m.xh_fc1)  # type: ignore[arg-type]
            pos = _read_layer_norm_into(buf, pos, m.xh_norm)  # type: ignore[arg-type]
            pos = _read_quant_linear_into(buf, pos, m.xh_fc2)  # type: ignore[arg-type]
        m.eval()
        members.append(m)
    return members, float(sigma_scale), float(sigma_scale_h1), shared_dual_head, pos


def serialize_ferric_nmrgnn_v2(
    metadata: Dict[str, Any],
    c13_members: Sequence[NmrGnnV2MemberModel],
    c13_sigma_scale: float,
    h1_sigma_scale: float,
    h1_members: Optional[Sequence[NmrGnnV2MemberModel]] = None,
) -> bytes:
    """Serialize trained V2 ensemble(s) to `FERRIC_NMRGNN_V2` bytes with SHA-256."""
    shared = bool(c13_members[0].shared_dual_head)
    if not shared and not h1_members:
        raise ValueError("h1_members required when shared_dual_head=False")
    payload = bytearray()
    meta_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    payload.extend(struct.pack("<I", len(meta_bytes)))
    payload.extend(meta_bytes)
    payload.append(1 if shared else 0)
    _write_v2_ensemble(payload, c13_members, c13_sigma_scale, h1_sigma_scale if shared else 1.0)
    if not shared:
        _write_v2_ensemble(payload, h1_members, h1_sigma_scale, h1_sigma_scale)  # type: ignore[arg-type]
    digest = hashlib.sha256(bytes(payload)).digest()
    out = bytearray()
    out.extend(FERRIC_NMRGNN_MAGIC)
    out.extend(struct.pack("<III", FERRIC_NMRGNN_VERSION_V2, FLAG_WEIGHTS_TRAINED, len(payload)))
    out.extend(digest)
    out.extend(payload)
    return bytes(out)


def decode_ferric_nmrgnn_v2_bytes(
    raw: bytes,
) -> Tuple[Dict[str, Any], bool, List[NmrGnnV2MemberModel], float, Optional[List[NmrGnnV2MemberModel]], float]:
    if len(raw) < 52 or raw[:8] != FERRIC_NMRGNN_MAGIC:
        raise ValueError("Invalid FERRIC_NMRGNN magic")
    version, flags, payload_len = struct.unpack_from("<III", raw, 8)
    if version != FERRIC_NMRGNN_VERSION_V2:
        raise ValueError(f"Unsupported V2 version {version}")
    if (flags & FLAG_WEIGHTS_TRAINED) == 0:
        raise ValueError("Bundle marked untrained")
    expected_digest = raw[20:52]
    payload = raw[52:]
    if len(payload) != payload_len:
        raise ValueError("Payload length mismatch")
    if hashlib.sha256(payload).digest() != expected_digest:
        raise ValueError("SHA-256 digest mismatch")
    meta_len = struct.unpack_from("<I", payload, 0)[0]
    pos = 4
    metadata = json.loads(payload[pos : pos + meta_len].decode("utf-8"))
    pos += meta_len
    shared_byte = payload[pos]
    pos += 1
    shared_dual_head = shared_byte == 1
    c13_members, c13_scale, c13_scale_h1, ens_shared, pos = _read_v2_ensemble(payload, pos)
    if ens_shared != shared_dual_head:
        raise ValueError("V2 shared_dual_head flag mismatch")
    if shared_dual_head:
        h1_members = None
        h1_scale = c13_scale_h1
    else:
        h1_members, h1_scale, _, h1_shared, pos = _read_v2_ensemble(payload, pos)
        if h1_shared:
            raise ValueError("Separate V2 h1 ensemble marked shared")
    if pos != len(payload):
        raise ValueError(f"Trailing {len(payload) - pos} bytes")
    return metadata, shared_dual_head, c13_members, c13_scale, h1_members, h1_scale


def read_ferric_nmrgnn_v2(
    path: pathlib.Path,
) -> Tuple[Dict[str, Any], bool, List[NmrGnnV2MemberModel], float, Optional[List[NmrGnnV2MemberModel]], float]:
    return decode_ferric_nmrgnn_v2_bytes(path.read_bytes())


# ============================================================================
# Dataset Loading, Zero-Leakage Splits & Fast Batching
# ============================================================================


@dataclass
class ExportedDataset:
    x_node: np.ndarray        # [total_nodes, nf] float32 (44 for V1, 92 for V2, 108 for T25.1)
    edge_index: np.ndarray    # [total_edges, 2] int32
    edge_attr: np.ndarray     # [total_edges, ef] float32 (14 for V1, 18 for V2)
    records: List[Dict[str, Any]]
    meta: Dict[str, Any]
    # Pre-extracted per-record slices for fast collation
    rec_n: np.ndarray
    rec_e: np.ndarray
    rec_no: np.ndarray
    rec_eo: np.ndarray
    rec_solv: np.ndarray
    rec_solv_vec: Optional[np.ndarray] = None  # [n_recs, 12] float32 ([onehot(7), phys(5)])


def build_rec_solv_vec(records: Sequence[Dict[str, Any]], rec_solv: np.ndarray) -> np.ndarray:
    """Build [N_recs, 12] solvent feature matrix `[onehot(7), solvent_missing, eps, alpha, beta, pi*]`."""
    n = len(records)
    out = np.zeros((n, SOLVENT_TOTAL_DIM_T25_1), dtype=np.float32)
    for i, r in enumerate(records):
        si = int(rec_solv[i])
        out[i, si] = 1.0
        sp = r.get("solvent_physics")
        if isinstance(sp, list) and len(sp) == SOLVENT_PHYS_DIM:
            out[i, SOLVENT_DIM:] = np.asarray(sp, dtype=np.float32)
        else:
            out[i, SOLVENT_DIM] = 1.0  # solvent_missing=1, continuous=0
    return out


def load_exported_dataset(features_dir: pathlib.Path) -> ExportedDataset:
    meta = json.loads((features_dir / "meta.json").read_text(encoding="utf-8"))
    nf = int(meta.get("node_feat_dim", NODE_FEAT_DIM))
    ef = int(meta.get("edge_feat_dim", EDGE_FEAT_DIM))
    x_node = np.fromfile(features_dir / "x_node.bin", dtype="<f4").reshape(-1, nf)
    edge_index = np.fromfile(features_dir / "edge_index.bin", dtype="<i4").reshape(-1, 2)
    edge_attr = np.fromfile(features_dir / "edge_attr.bin", dtype="<f4").reshape(-1, ef)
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
    rec_solv_vec = build_rec_solv_vec(records, rec_solv)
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
        rec_solv_vec=rec_solv_vec,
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
    use_solvent_physics: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    """Collate graph batches cleanly using preallocated numpy buffers."""
    t_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    valid_indices = [i for i in rec_indices if len(ds.records[i][t_key]) > 0]
    if shuffle:
        valid_indices = list(valid_indices)
        (rng or random).shuffle(valid_indices)

    nf = ds.x_node.shape[1]
    ef = ds.edge_attr.shape[1]
    s_dim = SOLVENT_TOTAL_DIM_T25_1 if use_solvent_physics else SOLVENT_DIM
    eye_solv = np.eye(SOLVENT_DIM, dtype=np.float32)
    solv_table = ds.rec_solv_vec if (use_solvent_physics and ds.rec_solv_vec is not None) else None
    batches: List[Dict[str, torch.Tensor]] = []
    for start in range(0, len(valid_indices), batch_size):
        chunk = valid_indices[start : start + batch_size]
        tot_n = int(ds.rec_n[chunk].sum())
        tot_e = int(ds.rec_e[chunk].sum())

        x_buf = np.empty((tot_n, nf), dtype=np.float32)
        solv_buf = np.empty((tot_n, s_dim), dtype=np.float32)
        src_buf = np.empty(tot_e, dtype=np.int64)
        dst_buf = np.empty(tot_e, dtype=np.int64)
        ea_buf = np.empty((tot_e, ef), dtype=np.float32)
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
            solv_buf[nb : nb + n] = solv_table[ri] if solv_table is not None else eye_solv[ds.rec_solv[ri]]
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

        deg = np.bincount(dst_buf, minlength=tot_n).astype(np.float32) if tot_e > 0 else np.zeros(tot_n, dtype=np.float32)
        inv_deg = (1.0 / np.maximum(deg, 1.0))[:, None].astype(np.float32)

        batches.append(
            {
                "x": torch.from_numpy(x_buf),
                "src": torch.from_numpy(src_buf),
                "dst": torch.from_numpy(dst_buf),
                "ea": torch.from_numpy(ea_buf),
                "solv": torch.from_numpy(solv_buf),
                "inv_deg": torch.from_numpy(inv_deg),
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
        "13C": {"6": 1.3, "5": 2.0, "4": 3.2},
        "1H": {"6": 0.12, "5": 0.18, "4": 0.28},
    },
    "sigma_floor": {"13C": 0.70, "1H": 0.05},
    "gnn_sd_scale": {"13C": 0.85, "1H": 1.0},
    "disagreement_scale": 1.0,
    "solvent_mode": {"13C": "prefer_solv_ge3", "1H": "prefer_solv_ge2"},
    "xh_hose_gate": "solv_matched_only",
    "calibrated_fusion_sigma_scales": {"13C": 1.31, "1H_CH": 1.30, "1H_XH": 2.20},
    "posterior_predictive_factor": "1 + 1/n",
    "disagreement_variance_inflation": True,
}


def upgrade_dataset_to_v2(ds: ExportedDataset) -> ExportedDataset:
    """Return a copy of `ds` with V2 [N, 92] and [E, 18] features (no-op if already V2 or T25.1)."""
    if ds.x_node.shape[1] in (NODE_FEAT_DIM_V2, NODE_FEAT_DIM_V2_HBOND) and ds.edge_attr.shape[1] == EDGE_FEAT_DIM_V2:
        return ds
    n_recs = len(ds.records)
    x2 = np.empty((len(ds.x_node), NODE_FEAT_DIM_V2), dtype=np.float32)
    ea2 = np.empty((len(ds.edge_attr), EDGE_FEAT_DIM_V2), dtype=np.float32)
    for ri in range(n_recs):
        n = int(ds.rec_n[ri])
        e = int(ds.rec_e[ri])
        no = int(ds.rec_no[ri])
        eo = int(ds.rec_eo[ri])
        rx2, rea2 = extract_v2_mol_features(
            ds.x_node[no : no + n],
            ds.edge_index[eo : eo + e],
            ds.edge_attr[eo : eo + e],
        )
        x2[no : no + n] = rx2
        ea2[eo : eo + e] = rea2
    return ExportedDataset(
        x_node=x2,
        edge_index=ds.edge_index,
        edge_attr=ea2,
        records=ds.records,
        meta=ds.meta,
        rec_n=ds.rec_n,
        rec_e=ds.rec_e,
        rec_no=ds.rec_no,
        rec_eo=ds.rec_eo,
        rec_solv=ds.rec_solv,
        rec_solv_vec=ds.rec_solv_vec,
    )


def predict_v2_ensemble_on_records(
    ds: ExportedDataset,
    rec_indices: Sequence[int],
    nucleus: str,
    members: Sequence[NmrGnnV2MemberModel],
    sigma_scale: float,
    device: torch.device,
    batch_size: int = 256,
    sigma_scale_xh: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Run V2 ensemble forward pass matching Rust `NmrGnnBundle::forward_all_heavy_atoms`."""
    t_key = "c13_targets" if nucleus == "13C" else "h1_targets"
    use_solv_phys = bool(getattr(members[0], "has_solvent_physics", False))
    target_nf = int(members[0].node_feat_dim)
    if ds.x_node.shape[1] > target_nf:
        ds_eval = ExportedDataset(
            x_node=np.ascontiguousarray(ds.x_node[:, :target_nf]),
            edge_index=ds.edge_index,
            edge_attr=ds.edge_attr,
            records=ds.records,
            meta=ds.meta,
            rec_n=ds.rec_n,
            rec_e=ds.rec_e,
            rec_no=ds.rec_no,
            rec_eo=ds.rec_eo,
            rec_solv=ds.rec_solv,
            rec_solv_vec=ds.rec_solv_vec,
        )
    else:
        ds_eval = ds
    batches = make_batches(
        ds_eval,
        rec_indices,
        nucleus,
        batch_size=batch_size,
        shuffle=False,
        use_solvent_physics=use_solv_phys,
    )
    for m in members:
        m.to(device)
        m.eval()

    head_type = "h1" if (members[0].shared_dual_head and nucleus == "1H") else "primary"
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
            inv_deg = b["inv_deg"].to(device)
            tnode = b["tnode"].to(device)
            y = b["tval"].numpy().astype(np.float64)

            mus = []
            sigs = []
            for m in members:
                mu, sig = m(x, src, dst, ea, solv, inv_deg, head_type=head_type, qat=False)
                mus.append(mu[tnode].cpu().numpy().astype(np.float64))
                sigs.append(sig[tnode].cpu().numpy().astype(np.float64))

            mus_arr = np.stack(mus, axis=0)
            sigs_arr = np.stack(sigs, axis=0)
            mu_ens = np.mean(mus_arr, axis=0)
            aleatoric_var_raw = np.mean(sigs_arr ** 2, axis=0)
            epistemic_var = np.mean((mus_arr - mu_ens[None, :]) ** 2, axis=0)
            sd_ens = np.sqrt((sigma_scale ** 2) * aleatoric_var_raw + epistemic_var)
            if nucleus == "1H" and sigma_scale_xh != 1.0:
                is_xh = (x[tnode, 0] < 0.5).cpu().numpy()
                sd_ens = np.where(is_xh, sd_ens * sigma_scale_xh, sd_ens)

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


def train_v2_shared_member(
    ds: ExportedDataset,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    hidden_dim: int,
    edge_dim: int,
    num_layers: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    has_solvent_physics: bool = False,
) -> Tuple[NmrGnnV2MemberModel, float]:
    """Train one shared-trunk dual-head V2 Edge-Gated member (`e3c_shared_dual`)."""
    set_seed(seed)
    c_vals = [v for i in train_idx for _, v in ds.records[i]["c13_targets"]]
    h_vals = [v for i in train_idx for _, v in ds.records[i]["h1_targets"]]
    init_c = float(np.mean(c_vals)) if c_vals else 75.0
    init_h = float(np.mean(h_vals)) if h_vals else 4.5

    model = NmrGnnV2MemberModel(
        node_feat_dim=ds.x_node.shape[1],
        edge_feat_dim=ds.edge_attr.shape[1],
        hidden_dim=hidden_dim,
        edge_dim=edge_dim,
        num_layers=num_layers,
        shared_dual_head=True,
        has_xh_head=True,
        has_solvent_physics=has_solvent_physics,
        init_mu_bias=init_c,
        init_mu_w_std=2.5 / math.sqrt(hidden_dim),
        init_sig_bias=0.0,
        init_mu_bias_h1=init_h,
    ).to(device)

    no_decay = [
        p
        for n, p in model.named_parameters()
        if ("bias" in n or "norm" in n or "head_fc2" in n or "head_h1_fc2" in n or "eps" in n)
    ]
    decay = [
        p
        for n, p in model.named_parameters()
        if not ("bias" in n or "norm" in n or "head_fc2" in n or "head_h1_fc2" in n or "eps" in n)
    ]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )

    val_c = make_batches(ds, val_idx, "13C", batch_size=256, shuffle=False, use_solvent_physics=has_solvent_physics)
    val_h = make_batches(ds, val_idx, "1H", batch_size=256, shuffle=False, use_solvent_physics=has_solvent_physics)

    def make_joint_batches(indices: Sequence[int], do_shuffle: bool, rng_obj: Optional[random.Random]) -> List[Dict[str, torch.Tensor]]:
        valid = [i for i in indices if len(ds.records[i]["c13_targets"]) > 0 or len(ds.records[i]["h1_targets"]) > 0]
        if do_shuffle:
            valid = list(valid)
            (rng_obj or random).shuffle(valid)
        eye_solv = np.eye(SOLVENT_DIM, dtype=np.float32)
        solv_table = ds.rec_solv_vec if has_solvent_physics else None
        if has_solvent_physics and solv_table is None:
            solv_table = build_rec_solv_vec(ds.records, ds.rec_solv)
        sdim = SOLVENT_TOTAL_DIM_T25_1 if has_solvent_physics else SOLVENT_DIM
        nf = ds.x_node.shape[1]
        ef = ds.edge_attr.shape[1]
        out_b: List[Dict[str, torch.Tensor]] = []
        for s in range(0, len(valid), batch_size):
            chunk = valid[s : s + batch_size]
            tot_n = int(ds.rec_n[chunk].sum())
            tot_e = int(ds.rec_e[chunk].sum())
            x_buf = np.empty((tot_n, nf), dtype=np.float32)
            solv_buf = np.empty((tot_n, sdim), dtype=np.float32)
            src_buf = np.empty(tot_e, dtype=np.int64)
            dst_buf = np.empty(tot_e, dtype=np.int64)
            ea_buf = np.empty((tot_e, ef), dtype=np.float32)
            c_nodes, c_tvals, h_nodes, h_tvals = [], [], [], []
            nb = eb = 0
            for ri in chunk:
                n = int(ds.rec_n[ri]); e = int(ds.rec_e[ri]); no = int(ds.rec_no[ri]); eo = int(ds.rec_eo[ri])
                x_buf[nb : nb + n] = ds.x_node[no : no + n]
                solv_buf[nb : nb + n] = solv_table[ri] if solv_table is not None else eye_solv[ds.rec_solv[ri]]
                if e > 0:
                    ei = ds.edge_index[eo : eo + e]
                    src_buf[eb : eb + e] = ei[:, 0] + nb
                    dst_buf[eb : eb + e] = ei[:, 1] + nb
                    ea_buf[eb : eb + e] = ds.edge_attr[eo : eo + e]
                for hi, val in ds.records[ri]["c13_targets"]:
                    c_nodes.append(nb + hi); c_tvals.append(val)
                for hi, val in ds.records[ri]["h1_targets"]:
                    h_nodes.append(nb + hi); h_tvals.append(val)
                nb += n; eb += e
            deg = np.bincount(dst_buf, minlength=tot_n).astype(np.float32) if tot_e > 0 else np.zeros(tot_n, dtype=np.float32)
            inv_deg = (1.0 / np.maximum(deg, 1.0))[:, None].astype(np.float32)
            out_b.append({
                "x": torch.from_numpy(x_buf), "src": torch.from_numpy(src_buf), "dst": torch.from_numpy(dst_buf),
                "ea": torch.from_numpy(ea_buf), "solv": torch.from_numpy(solv_buf), "inv_deg": torch.from_numpy(inv_deg),
                "c_tnode": torch.tensor(c_nodes, dtype=torch.int64), "c_tval": torch.tensor(c_tvals, dtype=torch.float32),
                "h_tnode": torch.tensor(h_nodes, dtype=torch.int64), "h_tval": torch.tensor(h_tvals, dtype=torch.float32),
            })
        return out_b

    n_steps = max(1, len(make_joint_batches(train_idx, False, None)))
    total_steps = epochs * n_steps
    warmup_steps = int(0.08 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_qat_score = float("inf")
    best_qat_state: Optional[Dict[str, torch.Tensor]] = None
    qat_start = max(1, int(epochs * 0.78))
    rng = random.Random(seed)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        use_qat = ep >= qat_start
        for b in make_joint_batches(train_idx, True, rng):
            x = b["x"].to(device); src = b["src"].to(device); dst = b["dst"].to(device)
            ea = b["ea"].to(device); solv = b["solv"].to(device); inv_deg = b["inv_deg"].to(device)
            optimizer.zero_grad(set_to_none=True)
            jk = model.encode_trunk(x, src, dst, ea, solv, inv_deg, qat=use_qat)
            loss = torch.zeros((), device=device)
            if b["c_tval"].numel() > 0:
                mc, sc = model.forward_head(jk, x, solv, head_type="primary", qat=use_qat)
                cn = b["c_tnode"].to(device); ct = b["c_tval"].to(device)
                pm, ps = mc[cn], sc[cn]
                lc = F.smooth_l1_loss(pm, ct, beta=1.0)
                lsc = 0.5 * 6.0 * torch.log1p(((ct - pm.detach()) ** 2) / (5.0 * (ps ** 2 + 1e-6))) + torch.log(ps)
                loss = loss + lc + 0.10 * lsc.mean()
            if b["h_tval"].numel() > 0:
                mh, sh = model.forward_head(jk, x, solv, head_type="h1", qat=use_qat)
                hn = b["h_tnode"].to(device); ht = b["h_tval"].to(device)
                pm, ps = mh[hn], sh[hn]
                lh = F.smooth_l1_loss(pm, ht, beta=0.10)
                lsh = 0.5 * 6.0 * torch.log1p(((ht - pm.detach()) ** 2) / (5.0 * (ps ** 2 + 1e-6))) + torch.log(ps)
                loss = loss + 5.0 * (lh + 0.10 * lsh.mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    vc = v.detach().cpu()
                    if vc.is_floating_point():
                        ema_state[k].mul_(0.995).add_(vc, alpha=0.005)
                    else:
                        ema_state[k].copy_(vc)

        cur_state = None
        if ep >= 5:
            cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
        model.eval()
        c_abs = c_n = h_abs = h_n = 0
        with torch.no_grad():
            for b in val_c:
                mc, _ = model(b["x"].to(device), b["src"].to(device), b["dst"].to(device), b["ea"].to(device), b["solv"].to(device), b["inv_deg"].to(device), head_type="primary", qat=use_qat)
                err = torch.abs(mc[b["tnode"].to(device)] - b["tval"].to(device))
                c_abs += float(err.sum().item()); c_n += int(err.numel())
            for b in val_h:
                mh, _ = model(b["x"].to(device), b["src"].to(device), b["dst"].to(device), b["ea"].to(device), b["solv"].to(device), b["inv_deg"].to(device), head_type="h1", qat=use_qat)
                err = torch.abs(mh[b["tnode"].to(device)] - b["tval"].to(device))
                h_abs += float(err.sum().item()); h_n += int(err.numel())
        c_mae = c_abs / max(c_n, 1)
        h_mae = h_abs / max(h_n, 1)
        score = c_mae + 6.0 * h_mae
        if score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if use_qat and score < best_qat_score:
            best_qat_score = score
            best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if cur_state is not None:
            model.load_state_dict(cur_state)
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f"  [V2 BOTH seed={seed}] ep {ep:3d}/{epochs} 13C_mae={c_mae:.4f} 1H_mae={h_mae:.4f} qat={int(use_qat)} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_qat_state if best_qat_state is not None else best_state)
    model.cpu().eval()
    return model, (best_qat_score if best_qat_state is not None else best_score)


def calibrate_v2_sigma_scale(
    ds: ExportedDataset,
    val_idx: Sequence[int],
    nucleus: str,
    members: Sequence[NmrGnnV2MemberModel],
    device: torch.device,
) -> float:
    """Optimize aleatoric `sigma_scale` for V2 members via Student-t (nu=5) NLL."""
    y_val, mu_val, _, aleatoric_var, epistemic_var, _ = predict_v2_ensemble_on_records(
        ds, val_idx, nucleus, members, sigma_scale=1.0, device=device
    )
    if len(y_val) == 0:
        return 1.0
    err2 = (y_val - mu_val) ** 2
    nu = 5.0
    best_s = 1.0
    best_nll = float("inf")
    for s in np.linspace(0.3, 3.0, 271):
        sd_s = np.maximum(np.sqrt((s ** 2) * aleatoric_var + epistemic_var), 1e-4)
        nll = float(np.mean(0.5 * (nu + 1.0) * np.log1p(err2 / (nu * (sd_s ** 2))) + np.log(sd_s)))
        if nll < best_nll:
            best_nll = nll
            best_s = float(s)
    return best_s


def calibrate_v2_h1_ch_and_xh_sigma_scales(
    ds: ExportedDataset,
    val_idx: Sequence[int],
    members: Sequence[NmrGnnV2MemberModel],
    device: torch.device,
) -> Tuple[float, float]:
    """Optimize aleatoric `h1_ch_sigma_scale` on C-H val atoms and `sigma_scale_h1_xh` on X-H val atoms."""
    y_val, mu_val, _, aleatoric_var, epistemic_var, meta_pairs = predict_v2_ensemble_on_records(
        ds, val_idx, "1H", members, sigma_scale=1.0, device=device
    )
    if len(y_val) == 0:
        return 1.0, 1.0
    is_ch = np.array(
        [ds.x_node[ds.records[ri]["node_offset"] + hi, 0] > 0.5 for ri, hi in meta_pairs],
        dtype=bool,
    )
    nu = 5.0

    def opt_subset(mask: np.ndarray, base_scale: Optional[float] = None) -> float:
        if not np.any(mask):
            return 1.0
        err2 = (y_val[mask] - mu_val[mask]) ** 2
        av = aleatoric_var[mask]
        ev = epistemic_var[mask]
        best_s = 1.0
        best_nll = float("inf")
        if base_scale is None:
            for s in np.linspace(0.3, 3.0, 271):
                sd_s = np.maximum(np.sqrt((s ** 2) * av + ev), 1e-4)
                nll = float(np.mean(0.5 * (nu + 1.0) * np.log1p(err2 / (nu * (sd_s ** 2))) + np.log(sd_s)))
                if nll < best_nll:
                    best_nll = nll
                    best_s = float(s)
        else:
            sd_base = np.maximum(np.sqrt((base_scale ** 2) * av + ev), 1e-4)
            for s in np.linspace(0.3, 4.0, 371):
                sd_s = np.maximum(sd_base * s, 1e-4)
                nll = float(np.mean(0.5 * (nu + 1.0) * np.log1p(err2 / (nu * (sd_s ** 2))) + np.log(sd_s)))
                if nll < best_nll:
                    best_nll = nll
                    best_s = float(s)
        return best_s

    h1_ch_scale = opt_subset(is_ch, base_scale=None)
    h1_xh_scale = opt_subset(~is_ch, base_scale=h1_ch_scale)
    return h1_ch_scale, h1_xh_scale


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
    is_ch: Optional[np.ndarray] = None,
    is_solv_matched: Optional[np.ndarray] = None,
    gnn_sd_scale_override: Optional[float] = None,
    disagree_scale: float = 1.0,
    s_hose_hit: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical-Bayes HOSE predictive SD + sphere/count/X-H gate + disagreement variance inflation."""
    if mu_hose is None or sd_hose is None or count_hose is None or level_hose is None:
        return mu_gnn, sd_gnn

    min_lv = int(HOSE_FUSION_CONFIG["min_sphere_level"])
    min_cnt = int(HOSE_FUSION_CONFIG["min_count"])
    nu0 = float(HOSE_FUSION_CONFIG["nu0"])
    prior_map = HOSE_FUSION_CONFIG["sigma_prior"][nucleus]
    sigma_floor = float(HOSE_FUSION_CONFIG["sigma_floor"][nucleus])
    gnn_sd_scale = (
        float(gnn_sd_scale_override)
        if gnn_sd_scale_override is not None
        else float(HOSE_FUSION_CONFIG.get("gnn_sd_scale", {}).get(nucleus, 1.0))
    )

    valid = (
        np.isfinite(mu_hose)
        & np.isfinite(sd_hose)
        & (level_hose >= min_lv)
        & (count_hose >= min_cnt)
    )
    if nucleus == "1H" and HOSE_FUSION_CONFIG.get("xh_hose_gate") == "solv_matched_only" and is_ch is not None:
        xh_ok = is_solv_matched if is_solv_matched is not None else np.zeros_like(valid)
        valid = valid & (is_ch | xh_ok)

    mu_out = mu_gnn.copy()
    sd_out = np.clip(sd_gnn * gnn_sd_scale, 1e-4, 100.0) if gnn_sd_scale_override is not None else sd_gnn.copy()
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

        sd_g_v = np.clip(sd_gnn[valid] * gnn_sd_scale, 1e-4, 100.0)
        inv_g = 1.0 / (sd_g_v ** 2)
        inv_h = 1.0 / np.clip(var_hose_eff, 1e-6, 1e4)
        inv_sum = inv_g + inv_h
        w_g = inv_g / inv_sum
        w_h = inv_h / inv_sum

        mu_g_v = mu_gnn[valid]
        mu_h_v = mu_hose[valid]
        mu_out[valid] = w_g * mu_g_v + w_h * mu_h_v
        var_out = (1.0 / inv_sum) + float(disagree_scale) * w_g * w_h * ((mu_g_v - mu_h_v) ** 2)
        sd_out[valid] = np.sqrt(np.maximum(var_out, 1e-8)) * float(s_hose_hit)
    return mu_out, sd_out


def student_t5_interval_68(mu: np.ndarray, sd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nominal 68% Student-t (nu=5) prediction interval (distinct from 1-sigma ~63.7%)."""
    hw = STUDENT_T5_Q68 * np.maximum(sd, 0.0)
    return mu - hw, mu + hw


def student_t5_interval_95(mu: np.ndarray, sd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nominal 95% Student-t (nu=5) prediction interval (distinct from 2-sigma ~89.8%)."""
    hw = STUDENT_T5_Q95 * np.maximum(sd, 0.0)
    return mu - hw, mu + hw


def read_train_scaffolds_v2_bin(path: pathlib.Path) -> Set[int]:
    """Read and validate a FERRSCAF v1 sorted unique u64 Murcko scaffold hash table."""
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:8] != FERRIC_SCAFFOLD_MAGIC:
        raise ValueError(f"Invalid FERRSCAF header in {path}")
    version, count = struct.unpack_from("<II", raw, 8)
    if version != FERRIC_SCAFFOLD_VERSION:
        raise ValueError(f"Unsupported FERRSCAF version {version}")
    if len(raw) != 16 + count * 8:
        raise ValueError(f"FERRSCAF length mismatch in {path}: {len(raw)} != {16 + count * 8}")
    arr = np.frombuffer(raw, dtype="<u8", count=count, offset=16)
    if count > 1 and np.any(arr[:-1] >= arr[1:]):
        raise ValueError(f"FERRSCAF hashes not strictly ascending in {path}")
    return set(int(x) for x in arr.tolist())


def write_train_scaffolds_v2_bin(hashes: Sequence[int], path: pathlib.Path) -> int:
    """Write sorted unique u64 Murcko scaffold hashes in FERRSCAF v1 binary format."""
    uniq = sorted({int(h) for h in hashes})
    buf = bytearray(FERRIC_SCAFFOLD_MAGIC)
    buf.extend(struct.pack("<II", FERRIC_SCAFFOLD_VERSION, len(uniq)))
    if uniq:
        buf.extend(np.asarray(uniq, dtype="<u8").tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return len(buf)


def parse_scaffold_key_u64(scaffold_key: str) -> Optional[int]:
    """Parse Rust `compute_murcko_scaffold_key` output (`SCAFFOLD_<16-hex>` or `ACYCLIC`)."""
    k = scaffold_key.strip()
    if k == "ACYCLIC":
        return None
    if not k.startswith("SCAFFOLD_"):
        raise ValueError(f"Unexpected scaffold_key: {scaffold_key!r}")
    return int(k[len("SCAFFOLD_"):], 16)


def attach_uncertainty_calibration_to_v2_bundle(
    src_bundle_path: pathlib.Path,
    uncertainty_calibration: Dict[str, Any],
    dst_bundle_path: pathlib.Path,
) -> int:
    """Update `metadata.uncertainty_calibration` in a FERRIC_NMRGNN_V2 bundle and re-sign SHA-256."""
    raw = src_bundle_path.read_bytes()
    if len(raw) < 52 or raw[:8] != FERRIC_NMRGNN_MAGIC:
        raise ValueError(f"Invalid FERRIC_NMRGNN header in {src_bundle_path}")
    version, flags, payload_len = struct.unpack_from("<III", raw, 8)
    if version != FERRIC_NMRGNN_VERSION_V2:
        raise ValueError(f"Expected V2 bundle, got version {version}")
    payload = raw[52:]
    if len(payload) != payload_len:
        raise ValueError("Payload length mismatch")
    if hashlib.sha256(payload).digest() != raw[20:52]:
        raise ValueError("Source bundle SHA-256 mismatch")

    meta_len = struct.unpack_from("<I", payload, 0)[0]
    meta = json.loads(payload[4 : 4 + meta_len].decode("utf-8"))
    meta["uncertainty_calibration"] = uncertainty_calibration
    new_meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    new_payload = struct.pack("<I", len(new_meta_bytes)) + new_meta_bytes + payload[4 + meta_len :]
    new_digest = hashlib.sha256(new_payload).digest()

    out = bytearray(FERRIC_NMRGNN_MAGIC)
    out.extend(struct.pack("<III", version, flags, len(new_payload)))
    out.extend(new_digest)
    out.extend(new_payload)
    dst_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    dst_bundle_path.write_bytes(bytes(out))
    return len(out)


def compute_m6_calibrated_gnn_sd(
    aleatoric_var_raw: np.ndarray,
    epistemic_var: np.ndarray,
    nucleus: str,
    cal: Dict[str, Any],
    is_ch: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute M6 calibrated pre-fusion GNN SD matching Rust `NmrGnnBundle::forward_all_heavy_atoms`."""
    if nucleus == "13C":
        s_al = np.full_like(aleatoric_var_raw, float(cal["c13_s_al"]))
        s_ep = np.full_like(epistemic_var, float(cal["c13_s_ep"]))
    else:
        assert is_ch is not None, "is_ch mask required for 1H M6 calibration"
        s_al = np.where(is_ch, float(cal["h1_ch_s_al"]), float(cal["h1_xh_s_al"]))
        s_ep = np.where(is_ch, float(cal["h1_ch_s_ep"]), float(cal["h1_xh_s_ep"]))
    return np.sqrt((s_al ** 2) * aleatoric_var_raw + (s_ep ** 2) * epistemic_var)


def apply_m6_ensemble_calibration(
    ds: ExportedDataset,
    rec_indices: Sequence[int],
    nucleus: str,
    mu_gnn: np.ndarray,
    aleatoric_var_raw: np.ndarray,
    epistemic_var: np.ndarray,
    meta_pairs: Sequence[Tuple[int, int]],
    tables: Optional[OnmrTables],
    cal: Dict[str, Any],
    train_scaffold_hashes: Set[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Full M6_alea_epi_hose_scaf_ens forward pass matching Rust `predict_nmr`."""
    is_ch = np.array(
        [ds.x_node[ds.records[ri]["node_offset"] + hi, 0] > 0.5 for ri, hi in meta_pairs],
        dtype=bool,
    )
    sd_gnn = compute_m6_calibrated_gnn_sd(aleatoric_var_raw, epistemic_var, nucleus, cal, is_ch=is_ch)

    if tables is not None:
        recs = [ds.records[ri] for ri in rec_indices]
        mu_h, sd_h, cnt_h, lv_h, solv_h = lookup_hose_for_records_detailed(
            recs, tables, nucleus, for_fusion=True
        )
        gnn_sc = float(cal["c13_gnn_sd_scale"] if nucleus == "13C" else cal["h1_gnn_sd_scale"])
        d_sc = float(cal["c13_disagree_scale"] if nucleus == "13C" else cal["h1_disagree_scale"])
        h_sc = float(cal["c13_s_hose_hit"] if nucleus == "13C" else cal["h1_s_hose_hit"])
        mu_ens, sd_ens = inverse_variance_combine(
            mu_gnn,
            sd_gnn,
            mu_h,
            sd_h,
            cnt_h,
            lv_h,
            nucleus,
            is_ch=is_ch,
            is_solv_matched=solv_h,
            gnn_sd_scale_override=gnn_sc,
            disagree_scale=d_sc,
            s_hose_hit=h_sc,
        )
    else:
        gnn_sc = float(cal["c13_gnn_sd_scale"] if nucleus == "13C" else cal["h1_gnn_sd_scale"])
        mu_ens = mu_gnn.copy()
        sd_ens = np.clip(sd_gnn * gnn_sc, 1e-4, 100.0)

    is_novel = np.array(
        [
            (lambda h: h is not None and h not in train_scaffold_hashes)(
                parse_scaffold_key_u64(str(ds.records[ri]["scaffold_key"]))
            )
            for ri, _ in meta_pairs
        ],
        dtype=bool,
    )
    if nucleus == "13C":
        mult = np.where(is_novel, float(cal["c13_s_novel"]), 1.0)
    else:
        nov_mult = np.where(is_ch, float(cal["h1_ch_s_novel"]), float(cal["h1_xh_s_novel"]))
        mult = np.where(is_novel, nov_mult, 1.0)
    return mu_ens, sd_ens * mult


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
    if n_mols <= 0 or n_mols >= len(candidates):
        chosen_idx = list(candidates)
    else:
        chosen_idx = rng.sample(candidates, n_mols)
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
    raw_hdr = bundle_path.read_bytes()[:20]
    bundle_ver = struct.unpack_from("<I", raw_hdr, 8)[0]
    cpu_dev = torch.device("cpu")

    if bundle_ver == FERRIC_NMRGNN_VERSION_V2:
        ds_eval = upgrade_dataset_to_v2(ds)
        meta_v2, shared_dual, c13_members, c13_scale, h1_members, h1_scale = read_ferric_nmrgnn_v2(bundle_path)
        if ds_eval.rec_solv_vec is None:
            ds_eval.rec_solv_vec = build_rec_solv_vec(ds_eval.records, ds_eval.rec_solv)
        sigma_scale_xh = float(meta_v2.get("sigma_scale_h1_xh", 1.0))
        cal_v1 = meta_v2.get("uncertainty_calibration")
        h1_eval_members = c13_members if shared_dual else h1_members  # type: ignore[assignment]
        _, py_c13_mu, py_c13_sd, py_c13_al, py_c13_ep, _ = predict_v2_ensemble_on_records(
            ds_eval, chosen_idx, "13C", c13_members, c13_scale, cpu_dev
        )
        _, py_h1_mu, py_h1_sd, py_h1_al, py_h1_ep, py_h1_pairs = predict_v2_ensemble_on_records(
            ds_eval, chosen_idx, "1H", h1_eval_members, h1_scale, cpu_dev, sigma_scale_xh=sigma_scale_xh
        )
        if isinstance(cal_v1, dict):
            py_c13_sd = compute_m6_calibrated_gnn_sd(py_c13_al, py_c13_ep, "13C", cal_v1)
            py_h1_ch = np.array(
                [ds_eval.x_node[ds_eval.records[ri]["node_offset"] + hi, 0] >= 0.5 for ri, hi in py_h1_pairs],
                dtype=bool,
            )
            py_h1_sd = compute_m6_calibrated_gnn_sd(py_h1_al, py_h1_ep, "1H", cal_v1, is_ch=py_h1_ch)
    else:
        _, c13_members_v1, c13_scale, h1_members_v1, h1_scale = read_ferric_nmrgnn_v1(bundle_path)
        _, py_c13_mu, py_c13_sd, _, _, _ = predict_ensemble_on_records(
            ds, chosen_idx, "13C", c13_members_v1, c13_scale, cpu_dev
        )
        _, py_h1_mu, py_h1_sd, _, _, _ = predict_ensemble_on_records(
            ds, chosen_idx, "1H", h1_members_v1, h1_scale, cpu_dev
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
    tol = 1e-4 if bundle_ver == FERRIC_NMRGNN_VERSION_V2 else 1e-3
    assert max_all < tol, f"PyTorch-vs-Rust parity diff {max_all:.6e} >= {tol:.1e} ppm!"

    return {
        "bundle_version": int(bundle_ver),
        "n_molecules": len(chosen_idx),
        "n_c13_atoms": len(c13_mu_diff),
        "n_h1_atoms": len(h1_mu_diff),
        "max_c13_mu_diff_ppm": max_c13_mu,
        "max_c13_sd_diff_ppm": max_c13_sd,
        "max_h1_mu_diff_ppm": max_h1_mu,
        "max_h1_sd_diff_ppm": max_h1_sd,
        "max_overall_diff_ppm": max_all,
        "passed_1e_4_ppm": max_all < 1e-4,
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

    if getattr(args, "arch", "v1") == "v2":
        ds_work = upgrade_dataset_to_v2(ds)
        print(
            f"\nTraining V2 Shared Edge-Gated Ensemble (K={k_c13}, D={args.d_c13}, E={args.edge_dim}, L={args.layers}, ep={epochs_c13})...",
            flush=True,
        )
        v2_members: List[NmrGnnV2MemberModel] = []
        for k in range(k_c13):
            m, _ = train_v2_shared_member(
                ds_work,
                train_idx,
                val_idx,
                args.d_c13,
                args.edge_dim,
                args.layers,
                epochs_c13,
                args.lr,
                args.weight_decay,
                args.batch_size,
                args.seed + k * 101,
                device,
            )
            v2_members.append(m)

        init_meta = {
            "format": "FERRIC_NMRGNN_V2",
            "provenance": "Clean-room Edge-Gated MP + multi-scale JK + X-H chelate 2D GNN trained on NMRShiftDB2 experimental spectra only",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "train_records": len(train_idx),
            "val_mae_c13": None,
            "val_mae_h1": None,
            "solvent_names": SOLVENT_NAMES,
        }
        raw_tmp = serialize_ferric_nmrgnn_v2(init_meta, v2_members, 1.0, 1.0)
        _, _, q_v2_tmp, _, _, _ = decode_ferric_nmrgnn_v2_bytes(raw_tmp)

        c13_sigma_scale = calibrate_v2_sigma_scale(ds_work, val_idx, "13C", q_v2_tmp, device)
        h1_sigma_scale, h1_xh_sigma_scale = calibrate_v2_h1_ch_and_xh_sigma_scales(ds_work, val_idx, q_v2_tmp, device)
        print(
            f"Calibrated quantized V2 sigma_scales: 13C={c13_sigma_scale:.3f}, "
            f"1H_CH={h1_sigma_scale:.3f}, 1H_XH_mult={h1_xh_sigma_scale:.3f}",
            flush=True,
        )

        val_y_c13, val_mu_c13, _, _, _, _ = predict_v2_ensemble_on_records(ds_work, val_idx, "13C", q_v2_tmp, c13_sigma_scale, device)
        val_y_h1, val_mu_h1, _, _, _, _ = predict_v2_ensemble_on_records(
            ds_work, val_idx, "1H", q_v2_tmp, h1_sigma_scale, device, sigma_scale_xh=h1_xh_sigma_scale
        )
        val_mae_c13 = float(np.mean(np.abs(val_y_c13 - val_mu_c13))) if len(val_y_c13) else 0.0
        val_mae_h1 = float(np.mean(np.abs(val_y_h1 - val_mu_h1))) if len(val_y_h1) else 0.0

        metadata = dict(init_meta)
        metadata["val_mae_c13"] = val_mae_c13
        metadata["val_mae_h1"] = val_mae_h1
        metadata["sigma_scale_h1_xh"] = h1_xh_sigma_scale
        bundle_bytes = serialize_ferric_nmrgnn_v2(metadata, v2_members, c13_sigma_scale, h1_sigma_scale)
        bundle_path = split_dir / "nmr_gnn_v2.bin"
        bundle_path.write_bytes(bundle_bytes)

        _, _, q_v2_members, q_c13_scale, _, q_h1_scale = read_ferric_nmrgnn_v2(bundle_path)
        q_c13_members: Sequence[Any] = q_v2_members
        q_h1_members: Sequence[Any] = q_v2_members
        predict_fn = predict_v2_ensemble_on_records
        sigma_scale_h1_xh = h1_xh_sigma_scale
    else:
        ds_work = ds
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
        predict_fn = predict_ensemble_on_records
        sigma_scale_h1_xh = 1.0

    test_records = [ds_work.records[i] for i in test_idx]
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
        "sigma_scale_h1_xh": sigma_scale_h1_xh,
        "val_mae_c13": val_mae_c13,
        "val_mae_h1": val_mae_h1,
    }

    for nucleus, q_members, q_scale in [
        ("13C", q_c13_members, q_c13_scale),
        ("1H", q_h1_members, q_h1_scale),
    ]:
        if predict_fn is predict_v2_ensemble_on_records and nucleus == "1H":
            y_true, mu_gnn, sd_gnn, _, _, meta_pairs = predict_v2_ensemble_on_records(
                ds_work, test_idx, nucleus, q_members, q_scale, device, sigma_scale_xh=sigma_scale_h1_xh
            )
        else:
            y_true, mu_gnn, sd_gnn, _, _, meta_pairs = predict_fn(
                ds_work, test_idx, nucleus, q_members, q_scale, device
            )
        is_ch = np.array(
            [ds_work.x_node[ds_work.records[ri]["node_offset"] + hi, 0] > 0.5 for ri, hi in meta_pairs],
            dtype=bool,
        )
        mu_hose_full, sd_hose_full, cnt_hose_full, lv_hose_full, solv_full = lookup_hose_for_records_detailed(
            test_records, full_onmr, nucleus, for_fusion=True
        )
        mu_hose_pruned, sd_hose_pruned, cnt_hose_pruned, lv_hose_pruned, solv_pruned = lookup_hose_for_records_detailed(
            test_records, pruned_onmr, nucleus, for_fusion=True
        )

        mu_ens_full, sd_ens_full = inverse_variance_combine(
            mu_gnn, sd_gnn, mu_hose_full, sd_hose_full, cnt_hose_full, lv_hose_full, nucleus,
            is_ch=is_ch, is_solv_matched=solv_full,
        )
        mu_ens_pruned, sd_ens_pruned = inverse_variance_combine(
            mu_gnn, sd_gnn, mu_hose_pruned, sd_hose_pruned, cnt_hose_pruned, lv_hose_pruned, nucleus,
            is_ch=is_ch, is_solv_matched=solv_pruned,
        )

        ablation[nucleus] = {
            "hose_full_only": compute_metrics(y_true, mu_hose_full, sd_hose_full),
            "hose_pruned_only": compute_metrics(y_true, mu_hose_pruned, sd_hose_pruned),
            "gnn_quantized_only": compute_metrics(y_true, mu_gnn, sd_gnn),
            "ensemble_gnn_plus_hose_full": compute_metrics(y_true, mu_ens_full, sd_ens_full),
            "ensemble_gnn_plus_hose_pruned": compute_metrics(y_true, mu_ens_pruned, sd_ens_pruned),
            "gnn_breakdown": build_breakdown(ds_work, meta_pairs, y_true, mu_gnn, sd_gnn, nucleus),
            "ensemble_pruned_breakdown": build_breakdown(
                ds_work, meta_pairs, y_true, mu_ens_pruned, sd_ens_pruned, nucleus
            ),
        }

    ablation["parity"] = verify_pytorch_vs_rust_parity(
        bundle_path,
        args.features_dir,
        ds_work,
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
    parser.add_argument("--arch", choices=["v1", "v2"], default="v1")
    parser.add_argument("--edge-dim", type=int, default=48)
    parser.add_argument("--exclude-ik14-json", type=pathlib.Path, default=None)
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
    if args.exclude_ik14_json is not None:
        raw_excl = json.loads(args.exclude_ik14_json.read_text(encoding="utf-8"))
        excl_ik14 = set(raw_excl["all_r1_test_ik14"] if isinstance(raw_excl, dict) and "all_r1_test_ik14" in raw_excl else raw_excl)
        keep_idx = np.array([i for i, r in enumerate(ds.records) if r["inchikey14"] not in excl_ik14], dtype=np.int64)
        ds = ExportedDataset(
            x_node=ds.x_node,
            edge_index=ds.edge_index,
            edge_attr=ds.edge_attr,
            records=[ds.records[int(i)] for i in keep_idx],
            meta=ds.meta,
            rec_n=ds.rec_n[keep_idx],
            rec_e=ds.rec_e[keep_idx],
            rec_no=ds.rec_no[keep_idx],
            rec_eo=ds.rec_eo[keep_idx],
            rec_solv=ds.rec_solv[keep_idx],
        )
        print(f"Excluded {len(excl_ik14)} ik14 keys -> {len(ds.records)} remaining records", flush=True)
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
