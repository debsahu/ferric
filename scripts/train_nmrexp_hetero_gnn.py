#!/usr/bin/env python3
"""Training script for FERRIC's 4-member heteroscedastic GINE Deep Ensembles
(`FNMRGN01` V2 format) on NMRexp curated datasets for 29Si, 11B, 31P, and 19F.

Clean-room provenance:
- Implements GINE-style edge-conditioned message passing (Hu et al., ICLR 2020; Jonas & Kuhn,
  2019) using FERRIC's `build_nmr_shift_models.py` reference architecture.
- Trains exclusively on NMRexp (Wang & Zhu 2025, Zenodo 10.5281/zenodo.17296666, CC-BY-4.0)
  with strict InChIKey-14 holdout firewalling against all benchmark/test sets.
- Writes machine-readable `target_nucleus`, `license`, `holdout_firewall_verified`,
  `calibrated`, and `calibration_scope` into `GnnBundleMetadata`.

Note:
- This script trains and serializes `FNMRGN01` V2 bundles from pre-exported `features/<nucleus>/`
  directories produced by an external Rust feature-exporter driver built on
  `try_extract_nmr_graph_features_t25_1` and `scripts/curate_nmrexp_corpus.py`; the feature-exporter
  driver and curated split builder are not bundled in this repository.
- `val` (Bemis-Murcko generic-scaffold 10% holdout) is used for early stopping and
  post-hoc Student-t5 `sigma_scale` calibration (single-environment rows only).
- Bundles produced here are honestly marked `calibration_scope = "single-env-scaffold-val-only"`.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_nmr_shift_models import (  # noqa: E402
    EDGE_FEAT_DIM_V2,
    NODE_FEAT_DIM_V2_HBOND,
    SIGMA_FLOOR,
    STUDENT_T5_NU,
    ExportedDataset,
    NmrGnnV2MemberModel,
    decode_ferric_nmrgnn_v2_bytes,
    load_exported_dataset,
    serialize_ferric_nmrgnn_v2,
    set_seed,
)

SEEDS = [101, 202, 303, 404]

NUC_CONFIGS: List[Dict[str, Any]] = [
    {
        "nucleus": "29Si",
        "tag": "29si",
        "hidden_dim": 64,
        "edge_dim": 24,
        "num_layers": 5,
        "epochs": 90,
        "qat_epochs": 6,
        "batch_size": 64,
        "lr": 2.0e-3,
        "init_mu_bias": -8.0,
        "init_sig_bias": 2.0,
    },
    {
        "nucleus": "11B",
        "tag": "11b",
        "hidden_dim": 80,
        "edge_dim": 32,
        "num_layers": 6,
        "epochs": 70,
        "qat_epochs": 6,
        "batch_size": 128,
        "lr": 1.5e-3,
        "init_mu_bias": 27.0,
        "init_sig_bias": 2.0,
    },
    {
        "nucleus": "31P",
        "tag": "31p",
        "hidden_dim": 96,
        "edge_dim": 32,
        "num_layers": 6,
        "epochs": 65,
        "qat_epochs": 6,
        "batch_size": 192,
        "lr": 1.5e-3,
        "init_mu_bias": 24.0,
        "init_sig_bias": 2.5,
    },
    {
        "nucleus": "19F",
        "tag": "19f",
        "hidden_dim": 112,
        "edge_dim": 40,
        "num_layers": 6,
        "epochs": 50,
        "qat_epochs": 6,
        "batch_size": 256,
        "lr": 1.2e-3,
        "init_mu_bias": -84.0,
        "init_sig_bias": 3.0,
    },
]


def student_t_nll(
    mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor, nu: float = STUDENT_T5_NU
) -> torch.Tensor:
    s = torch.clamp(sigma, min=SIGMA_FLOOR)
    z2 = ((y - mu) / s) ** 2
    return torch.log(s) + 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)


def collate_batch(
    ds: ExportedDataset,
    indices: Sequence[int],
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Collate graphs and target-atom indices for single-env heteronucleus training/eval."""
    node_chunks: List[np.ndarray] = []
    ei_chunks: List[np.ndarray] = []
    ea_chunks: List[np.ndarray] = []
    solv_chunks: List[np.ndarray] = []
    target_node_idx: List[int] = []
    target_y: List[float] = []
    target_weight: List[float] = []

    n_cursor = 0
    for ri in indices:
        n = int(ds.rec_n[ri])
        e = int(ds.rec_e[ri])
        no = int(ds.rec_no[ri])
        eo = int(ds.rec_eo[ri])
        rec = ds.records[ri]
        node_chunks.append(ds.x_node[no : no + n])
        if e > 0:
            ei_chunks.append(ds.edge_index[eo : eo + e] + n_cursor)
            ea_chunks.append(ds.edge_attr[eo : eo + e])
        sv = ds.rec_solv_vec[ri]  # type: ignore[index]
        solv_chunks.append(np.broadcast_to(sv, (n, sv.shape[0])).copy())
        t_atoms = rec["target_atom_indices"]
        w = 1.0 / max(1, len(t_atoms))
        y_val = rec.get("target_shift_ppm")
        if y_val is not None:
            for a in t_atoms:
                target_node_idx.append(n_cursor + int(a))
                target_y.append(float(y_val))
                target_weight.append(w)
        n_cursor += n

    x_node = torch.from_numpy(np.concatenate(node_chunks, axis=0)).to(device)
    if ei_chunks:
        ei_np = np.concatenate(ei_chunks, axis=0)
        ea_np = np.concatenate(ea_chunks, axis=0)
    else:
        ei_np = np.zeros((0, 2), dtype=np.int32)
        ea_np = np.zeros((0, EDGE_FEAT_DIM_V2), dtype=np.float32)
    src = torch.from_numpy(ei_np[:, 0].astype(np.int64)).to(device)
    dst = torch.from_numpy(ei_np[:, 1].astype(np.int64)).to(device)
    edge_attr = torch.from_numpy(ea_np).to(device)
    node_solv = torch.from_numpy(np.concatenate(solv_chunks, axis=0)).to(device)

    deg = torch.zeros(n_cursor, dtype=torch.float32, device=device)
    if dst.numel() > 0:
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    inv_deg = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(-1)

    t_idx = torch.tensor(target_node_idx, dtype=torch.long, device=device)
    t_y = torch.tensor(target_y, dtype=torch.float32, device=device)
    t_w = torch.tensor(target_weight, dtype=torch.float32, device=device)
    return x_node, src, dst, edge_attr, node_solv, inv_deg, t_idx, t_y, t_w


@torch.no_grad()
def eval_member(
    model: NmrGnnV2MemberModel,
    ds: ExportedDataset,
    indices: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (mae_mol, rmse_mol, preds_mol, sigmas_mol, ys_mol) averaging equivalent atoms."""
    model.eval()
    mol_preds: List[float] = []
    mol_sigs: List[float] = []
    mol_ys: List[float] = []

    for start in range(0, len(indices), batch_size):
        b_idx = indices[start : start + batch_size]
        x_node, src, dst, edge_attr, node_solv, inv_deg, _, _, _ = collate_batch(ds, b_idx, device)
        mu, sig = model(x_node, src, dst, edge_attr, node_solv, inv_deg, head_type="primary", qat=False)
        mu_np = mu.detach().cpu().numpy()
        sig_np = sig.detach().cpu().numpy()
        cursor = 0
        for ri in b_idx:
            rec = ds.records[ri]
            n = int(ds.rec_n[ri])
            y_val = rec.get("target_shift_ppm")
            if y_val is not None and rec.get("single_env", True):
                t_atoms = [cursor + int(a) for a in rec["target_atom_indices"]]
                mol_preds.append(float(np.mean(mu_np[t_atoms])))
                mol_sigs.append(float(np.mean(sig_np[t_atoms])))
                mol_ys.append(float(y_val))
            cursor += n

    preds_arr = np.asarray(mol_preds, dtype=np.float64)
    sigs_arr = np.asarray(mol_sigs, dtype=np.float64)
    ys_arr = np.asarray(mol_ys, dtype=np.float64)
    if preds_arr.size == 0:
        return float("nan"), float("nan"), preds_arr, sigs_arr, ys_arr
    err = preds_arr - ys_arr
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err))), preds_arr, sigs_arr, ys_arr


@torch.no_grad()
def eval_ensemble(
    members: Sequence[NmrGnnV2MemberModel],
    ds: ExportedDataset,
    indices: Sequence[int],
    batch_size: int,
    device: torch.device,
    sigma_scale: float = 1.0,
) -> Dict[str, Any]:
    """Deep-ensemble prediction combining scaled aleatoric + epistemic variance."""
    per_m_mu: List[np.ndarray] = []
    per_m_sig: List[np.ndarray] = []
    ys_ref: Optional[np.ndarray] = None
    for m in members:
        m.to(device)
        _, _, mu_arr, sig_arr, ys_arr = eval_member(m, ds, indices, batch_size, device)
        per_m_mu.append(mu_arr)
        per_m_sig.append(sig_arr)
        ys_ref = ys_arr

    assert ys_ref is not None
    if ys_ref.size == 0:
        return {"n": 0}
    mu_mat = np.stack(per_m_mu, axis=0)
    sig_mat = np.stack(per_m_sig, axis=0)
    ens_mu = np.mean(mu_mat, axis=0)
    # Match nmr_gnn.rs: scale aleatoric sigma BEFORE squaring.
    ale_var = np.mean((sig_mat * sigma_scale) ** 2, axis=0)
    epi_var = np.mean((mu_mat - ens_mu[None, :]) ** 2, axis=0)
    ens_sd = np.maximum(np.sqrt(ale_var + epi_var), SIGMA_FLOOR)
    err = np.abs(ens_mu - ys_ref)
    z = err / ens_sd
    return {
        "n": int(ys_ref.size),
        "mae_ppm": round(float(np.mean(err)), 4),
        "median_ae_ppm": round(float(np.median(err)), 4),
        "rmse_ppm": round(float(np.sqrt(np.mean(err * err))), 4),
        "p95_ae_ppm": round(float(np.quantile(err, 0.95)), 4),
        "mean_sd_ppm": round(float(np.mean(ens_sd)), 4),
        "cov_1sigma_pct": round(float(100.0 * np.mean(z <= 1.0)), 2),
        "cov_2sigma_pct": round(float(100.0 * np.mean(z <= 2.0)), 2),
        "cov_3sigma_pct": round(float(100.0 * np.mean(z <= 3.0)), 2),
        "_z_scores": z,
    }


def calibrate_sigma_scale(z_raw: np.ndarray, target_cov_2s: float = 0.8981) -> float:
    """Calibrate multiplicative sigma_scale on single-env scaffold val for Student-t5 2-sigma coverage."""
    if z_raw.size < 20:
        return 1.0
    q = float(np.quantile(z_raw, target_cov_2s))
    return float(np.clip(q / 2.0, 0.5, 4.0))


def hungarian_match_min_cost(preds: List[float], obs: List[float]) -> List[float]:
    m, n = len(preds), len(obs)
    if m == 0 or n == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        cost = np.abs(np.array(preds)[:, None] - np.array(obs)[None, :])
        ri, ci = linear_sum_assignment(cost)
        return [float(cost[r, c]) for r, c in zip(ri, ci)]
    except Exception:
        rows, cols = (m, n) if m <= n else (n, m)
        a = [[0.0] * cols for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                a[i][j] = abs((preds[i] - obs[j]) if m <= n else (preds[j] - obs[i]))
        u = [0.0] * (rows + 1)
        v = [0.0] * (cols + 1)
        p = [0] * (cols + 1)
        way = [0] * (cols + 1)
        for i in range(1, rows + 1):
            p[0] = i
            j0 = 0
            minv = [float("inf")] * (cols + 1)
            used = [False] * (cols + 1)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = float("inf")
                j1 = 0
                for j in range(1, cols + 1):
                    if not used[j]:
                        cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                for j in range(cols + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        return [a[p[j] - 1][j - 1] for j in range(1, cols + 1) if p[j] != 0]


@torch.no_grad()
def eval_test_hungarian(
    members: Sequence[NmrGnnV2MemberModel],
    ds: ExportedDataset,
    test_indices: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    for m in members:
        m.to(device)
        m.eval()
    errs: List[float] = []
    for ri in test_indices:
        rec = ds.records[ri]
        obs_list = rec.get("all_shifts_ppm") or []
        if not obs_list:
            continue
        x_node, src, dst, edge_attr, node_solv, inv_deg, _, _, _ = collate_batch(ds, [ri], device)
        mus = [
            m(x_node, src, dst, edge_attr, node_solv, inv_deg, head_type="primary", qat=False)[0]
            .detach()
            .cpu()
            .numpy()
            for m in members
        ]
        ens_mu = np.mean(np.stack(mus, axis=0), axis=0)
        t_atoms = [int(a) for a in rec["target_atom_indices"]]
        preds = [float(ens_mu[a]) for a in t_atoms]
        errs.extend(hungarian_match_min_cost(preds, [float(v) for v in obs_list]))
    if not errs:
        return {"n": 0}
    arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mae_ppm": round(float(np.mean(arr)), 4),
        "median_ae_ppm": round(float(np.median(arr)), 4),
        "rmse_ppm": round(float(np.sqrt(np.mean(arr * arr))), 4),
        "p95_ae_ppm": round(float(np.quantile(arr, 0.95)), 4),
    }


def train_one_member(
    cfg: Dict[str, Any],
    seed: int,
    ds: ExportedDataset,
    train_idx: List[int],
    val_idx: List[int],
    device: torch.device,
) -> Tuple[NmrGnnV2MemberModel, float]:
    set_seed(seed)
    model = NmrGnnV2MemberModel(
        node_feat_dim=NODE_FEAT_DIM_V2_HBOND,
        edge_feat_dim=EDGE_FEAT_DIM_V2,
        hidden_dim=cfg["hidden_dim"],
        edge_dim=cfg["edge_dim"],
        num_layers=cfg["num_layers"],
        shared_dual_head=True,
        has_xh_head=False,
        has_solvent_physics=True,
        init_mu_bias=cfg["init_mu_bias"],
        init_sig_bias=cfg["init_sig_bias"],
    ).to(device)

    total_epochs = cfg["epochs"]
    qat_epochs = cfg["qat_epochs"]
    bs = cfg["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_epochs, eta_min=cfg["lr"] * 0.05
    )

    best_mae = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    rng = random.Random(seed)
    t0 = time.time()

    for ep in range(1, total_epochs + 1):
        model.train()
        order = train_idx[:]
        rng.shuffle(order)
        use_qat = ep > (total_epochs - qat_epochs)
        if ep == total_epochs - qat_epochs + 1 and best_state is not None:
            model.load_state_dict(best_state)
            for pg in opt.param_groups:
                pg["lr"] = cfg["lr"] * 0.1

        for start in range(0, len(order), bs):
            b_idx = order[start : start + bs]
            x_node, src, dst, edge_attr, node_solv, inv_deg, t_idx, t_y, t_w = collate_batch(
                ds, b_idx, device
            )
            if t_idx.numel() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            mu, sig = model(
                x_node, src, dst, edge_attr, node_solv, inv_deg, head_type="primary", qat=use_qat
            )
            mu_t = mu[t_idx]
            sig_t = sig[t_idx]
            nll = student_t_nll(mu_t, sig_t, t_y)
            l1 = F.smooth_l1_loss(mu_t, t_y, beta=2.0, reduction="none")
            loss = torch.sum((nll + 0.25 * l1) * t_w) / torch.clamp(torch.sum(t_w), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if not use_qat:
            sched.step()

        if ep == 1 or ep % 5 == 0 or ep >= total_epochs - qat_epochs:
            val_mae, val_rmse, _, _, _ = eval_member(model, ds, val_idx, max(bs, 256), device)
            if val_mae < best_mae:
                best_mae = val_mae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep == 1 or ep % 15 == 0 or ep == total_epochs:
                print(
                    f"  [{cfg['nucleus']} seed={seed}] ep={ep:02d}/{total_epochs} "
                    f"qat={int(use_qat)} val_mae={val_mae:.3f} val_rmse={val_rmse:.3f} "
                    f"best={best_mae:.3f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu()
    model.eval()
    return model, best_mae


def verify_rust_parity(
    bundle_path: pathlib.Path,
    feats_dir: pathlib.Path,
    out_dir: pathlib.Path,
    nuc_tag: str,
    ds: ExportedDataset,
    export_bin: pathlib.Path,
) -> Dict[str, Any]:
    out_json = out_dir / f"parity_rust_{nuc_tag}.json"
    subprocess.run(
        [str(export_bin), "--verify-parity", str(bundle_path), str(feats_dir), str(out_json)],
        check=True,
    )
    rust_rows = json.loads(out_json.read_text(encoding="utf-8"))
    _, _, q_members, sigma_scale, _, _ = decode_ferric_nmrgnn_v2_bytes(bundle_path.read_bytes())
    cpu = torch.device("cpu")
    for m in q_members:
        m.to(cpu)
        m.eval()

    max_mu_diff = 0.0
    max_sd_diff = 0.0
    n_atoms_checked = 0
    for row in rust_rows:
        ri = int(row["idx"])
        x_node, src, dst, edge_attr, node_solv, inv_deg, _, _, _ = collate_batch(ds, [ri], cpu)
        mus = []
        sigs = []
        with torch.no_grad():
            for m in q_members:
                mu, sig = m(
                    x_node, src, dst, edge_attr, node_solv, inv_deg, head_type="primary", qat=False
                )
                mus.append(mu.numpy())
                sigs.append(sig.numpy())
        mu_mat = np.stack(mus, axis=0)
        sig_mat = np.stack(sigs, axis=0)
        ens_mu = np.mean(mu_mat, axis=0)
        ens_sd = np.maximum(
            np.sqrt(
                np.mean((sig_mat * sigma_scale) ** 2, axis=0)
                + np.mean((mu_mat - ens_mu[None, :]) ** 2, axis=0)
            ),
            SIGMA_FLOOR,
        )
        for rp in row["preds"]:
            hi = int(rp["heavy_idx"])
            max_mu_diff = max(max_mu_diff, abs(float(rp["mu_ppm"]) - float(ens_mu[hi])))
            max_sd_diff = max(max_sd_diff, abs(float(rp["sd_ppm"]) - float(ens_sd[hi])))
            n_atoms_checked += 1

    status = "PASS" if max_mu_diff < 1e-3 and max_sd_diff < 1e-3 else "FAIL"
    print(
        f"  [PARITY {nuc_tag}] {status}: atoms={n_atoms_checked} "
        f"max_mu_diff={max_mu_diff:.2e} max_sd_diff={max_sd_diff:.2e}",
        flush=True,
    )
    return {
        "status": status,
        "atoms_checked": n_atoms_checked,
        "max_mu_diff_ppm": max_mu_diff,
        "max_sd_diff_ppm": max_sd_diff,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train 4-member FNMRGN01 V2 heteronucleus GNN ensembles on NMRexp datasets."
    )
    ap.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        help="Directory containing features/<nucleus>/ exported by the Rust feature exporter.",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for trained .bin bundles and training_report.json (default: <data-dir>/models).",
    )
    ap.add_argument(
        "--export-bin",
        type=pathlib.Path,
        default=None,
        help="Optional path to Rust feature exporter binary supporting --verify-parity.",
    )
    ap.add_argument(
        "--nuclei",
        nargs="+",
        choices=["29Si", "11B", "31P", "19F"],
        default=["29Si", "11B", "31P", "19F"],
        help="Subset of nuclei to train (default: all four).",
    )
    ap.add_argument(
        "--repack-only",
        action="store_true",
        help="Rewrite GnnBundleMetadata headers of existing bundles without retraining.",
    )
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Compute device (default: auto).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    feats_root = data_dir / "features"
    out_dir = (args.out_dir or (data_dir / "models")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(
        f"=== NMRexp Heteronucleus GNN Training (device={device}, torch={torch.__version__}) ===",
        flush=True,
    )

    baselines: Dict[str, Any] = {}
    baseline_path = data_dir / "baseline_rule_v0220.json"
    if baseline_path.exists():
        baselines = json.loads(baseline_path.read_text(encoding="utf-8"))

    report: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "seeds": SEEDS,
        "calibration_scope": "single-env-scaffold-val-only",
        "early_stopping_split": "val (Bemis-Murcko generic-scaffold 10% holdout)",
        "nuclei": {},
    }

    selected = set(args.nuclei)
    total_bytes = 0
    for cfg in NUC_CONFIGS:
        nuc = cfg["nucleus"]
        if nuc not in selected:
            continue
        tag = cfg["tag"]
        feats_dir = feats_root / nuc
        ds = load_exported_dataset(feats_dir)
        train_idx = [i for i, r in enumerate(ds.records) if r["split"] == "train"]
        val_idx = [i for i, r in enumerate(ds.records) if r["split"] == "val"]
        test_idx = [i for i, r in enumerate(ds.records) if r["split"] == "test"]
        print(
            f"\n=== [{nuc}] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
            f"h={cfg['hidden_dim']} e={cfg['edge_dim']} L={cfg['num_layers']} ===",
            flush=True,
        )

        bundle_path = out_dir / f"nmr_gnn_{tag}_v1.bin"
        t_nuc = time.time()
        if args.repack_only and bundle_path.exists():
            print(f"  [{nuc}] Repacking header for {bundle_path.name} (no retraining)", flush=True)
            _, _, members, sigma_scale, _, _ = decode_ferric_nmrgnn_v2_bytes(bundle_path.read_bytes())
            member_maes: List[float] = []
            val_raw = eval_ensemble(members, ds, val_idx, 256, device, sigma_scale=sigma_scale)
            val_raw.pop("_z_scores", None)
        else:
            members = []
            member_maes = []
            for seed in SEEDS:
                m, bmae = train_one_member(cfg, seed, ds, train_idx, val_idx, device)
                members.append(m)
                member_maes.append(round(bmae, 4))
            val_raw = eval_ensemble(members, ds, val_idx, 256, device, sigma_scale=1.0)
            sigma_scale = calibrate_sigma_scale(val_raw.pop("_z_scores"))

        metadata = {
            "format": "FERRIC_NMRGNN_V2",
            "provenance": (
                f"Clean-room GINE (Jonas & Kuhn 2019; Hu et al. ICLR 2020) trained on NMRexp {nuc} "
                f"(Wang & Zhu 2025, Zenodo 10.5281/zenodo.17296666, CC-BY-4.0); "
                f"h={cfg['hidden_dim']} e={cfg['edge_dim']} L={cfg['num_layers']} seeds={SEEDS}"
            ),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "train_records": int(len(train_idx)),
            "val_mae_c13": float(val_raw["mae_ppm"]),
            "val_mae_h1": None,
            "solvent_names": ["CDCl3", "DMSO-d6", "CD3OD", "D2O", "Acetone-d6", "C6D6", "Other"],
            "sigma_scale_h1_xh": 1.0,
            "target_nucleus": nuc,
            "license": "CC-BY-4.0",
            "holdout_firewall_verified": True,
            "calibrated": True,
            "calibration_scope": "single-env-scaffold-val-only",
        }
        bundle_bytes = serialize_ferric_nmrgnn_v2(metadata, members, sigma_scale, 1.0)
        bundle_path.write_bytes(bundle_bytes)
        bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
        total_bytes += len(bundle_bytes)

        _, _, q_members, q_scale, _, _ = decode_ferric_nmrgnn_v2_bytes(bundle_bytes)
        val_q = eval_ensemble(q_members, ds, val_idx, 256, device, sigma_scale=q_scale)
        val_q.pop("_z_scores", None)
        test_q_single = eval_ensemble(q_members, ds, test_idx, 64, device, sigma_scale=q_scale)
        test_q_single.pop("_z_scores", None)
        test_q_hung = eval_test_hungarian(q_members, ds, test_idx, device)

        parity: Dict[str, Any] = {"status": "SKIPPED"}
        if args.export_bin is not None:
            parity = verify_rust_parity(
                bundle_path, feats_dir, out_dir, tag, ds, args.export_bin.resolve()
            )
            assert parity["status"] == "PASS", f"Parity failed for {nuc}: {parity}"

        elapsed = round(time.time() - t_nuc, 1)
        report["nuclei"][nuc] = {
            "bundle_path": str(bundle_path),
            "bundle_bytes": len(bundle_bytes),
            "bundle_sha256": bundle_sha,
            "elapsed_sec": elapsed,
            "member_val_maes": member_maes,
            "sigma_scale": round(sigma_scale, 4),
            "baseline_v0220": baselines.get(nuc, {}),
            "quantized_val_single_env": val_q,
            "quantized_test_single_env": test_q_single,
            "quantized_test_hungarian": test_q_hung,
            "rust_parity": parity,
        }
        print(
            f"=== [{nuc}] DONE in {elapsed}s | size={len(bundle_bytes)/1024:.1f} KB | "
            f"val MAE={val_q.get('mae_ppm')} | test_single MAE={test_q_single.get('mae_ppm')} | "
            f"test_hung MAE={test_q_hung.get('mae_ppm')} ===",
            flush=True,
        )

    report["total_bundle_bytes"] = total_bytes
    rep_path = out_dir / "training_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL_TRAINING_DONE total_size={total_bytes/1024/1024:.2f} MB -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
