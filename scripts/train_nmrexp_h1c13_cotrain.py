#!/usr/bin/env python3
"""Stage 2 (v0.22.2): K=8 warm-start co-training & clean-M6 calibration for 13C + 1H GNNs.

Combines:
- 100% gold NMRShiftDB2 (`CC0`, `t27_10_arm2_v0193`, `33,687` train records, weight=1.0,
  full `13C` + `1H` incl. `X-H`; `0` overlap with `excl_9743` and `Holdout C 250`; `5` keys
  appear in `nmrexp_540` — see `THIRD_PARTY.md`).
- Sampled firewalled `NMRexp` (`CC-BY-4.0`, Wang & Zhu 2025, DOI `10.5281/zenodo.17296666`)
  `13C` (`197,553` mols / `1,264,402` strict Hungarian atom labels, weight=0.5).
- Sampled firewalled `NMRexp` `1H` (`162,767` mols / `465,173` strict non-labile `C-H`
  labels, weight=0.5).

Private / external inputs required (not bundled in git):
- `--evidence-dir`: `v0194_evidence/` containing `features/t27_10_arm2_v0193`,
  `prod_run_outputs/prod_{arm2,cvn}_m{0..3}.pt`, `prod_run_outputs/nmr_hose_v2.onmr`,
  `prod_run_outputs/nmr_train_scaffolds_v2.bin`, and helper scripts in `scripts/`.
- `--prereg-json`: `v0194_preregistration.json`.
- `--weak-dir`: curated `NMRexp` feature directory containing `features/{13C,1H}/`
  (`meta.json`, `records.jsonl`, `x_node.bin`, `edge_index.bin`, `edge_attr.bin`) and
  BOTH `c13_candidates.jsonl` and `h1_candidates.jsonl`.

Note on base trunks, quantization & clean calibration:
- All 8 base checkpoints (`prod_{arm2,cvn}_m{0..3}.pt`) are `v0.19.4` models whose Stage 1
  trunks were pretrained on `QM9-NMR` (`CC-BY-4.0`, NOMAD `10.17172/NOMAD/2021.10.16-1`,
  `126,902` DFT records, `C/H/O/N/F`, `<= 9` heavy atoms).
- All 8 selected `v0.22.2` checkpoints came from FP32 epochs 7-9 (before QAT epochs 10-12);
  shipped int8 weights are therefore post-training-quantized (PTQ) FP32, not QAT.
- `M6_alea_epi_hose_scaf_ens` Student-t5 calibration excludes all `96` unique
  `inner_val_non_pep` `InChIKey-14` (`112` records) present in `NMRexp` candidate files
  (`3,594 -> 3,482` clean records). Note: shipped `v0.22.2` checkpoints were originally
  selected on all `3,594` `inner_val_non_pep` records (before clean `M6` refit on `3,482`);
  rerunning this script selects checkpoints on the `3,482` clean records and is therefore
  not an exact byte-for-byte reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

EPOCHS = 12
QAT_EPOCHS = 3
LR_FP32 = 2.0e-4
LR_FP32_MIN = 2.0e-5
LR_QAT = 4.0e-5
WEIGHT_DECAY = 1.0e-4
BATCH_SIZE = 192
WEAK_SAMPLE_C13 = 35_000
WEAK_SAMPLE_H1 = 35_000
WEAK_WEIGHT_C13 = 0.5
WEAK_WEIGHT_H1 = 0.5
CANDIDATE_FILES = ("c13_candidates.jsonl", "h1_candidates.jsonl")


@dataclass
class WeakDataset:
    x_node: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    rec_n: np.ndarray
    rec_e: np.ndarray
    rec_no: np.ndarray
    rec_eo: np.ndarray
    rec_solv_vec: np.ndarray
    rec_to: np.ndarray
    rec_tn: np.ndarray
    tgt_heavy_idx: np.ndarray
    tgt_shift: np.ndarray
    nucleus: str


def load_weak_overlap_keys(weak_dir: pathlib.Path) -> Set[str]:
    """Load InChIKey-14 keys from NMRexp candidate JSONLs; fail closed if missing/empty."""
    weak_iks: Set[str] = set()
    for fname in CANDIDATE_FILES:
        p = weak_dir / fname
        if not p.is_file():
            raise FileNotFoundError(
                f"Required NMRexp overlap candidate file missing: {p}"
            )
        file_keys = 0
        with p.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                ik = str(rec.get("inchikey14", "")).strip()
                if not ik:
                    raise RuntimeError(
                        f"Missing/empty inchikey14 in {p}:{line_no}"
                    )
                weak_iks.add(ik)
                file_keys += 1
        if file_keys == 0:
            raise RuntimeError(
                f"NMRexp overlap candidate file yielded 0 keys: {p}"
            )
    if not weak_iks:
        raise RuntimeError(f"No InChIKey-14 overlap keys loaded from {weak_dir}")
    return weak_iks


def load_weak_dataset(
    feat_dir: pathlib.Path,
    nucleus: str,
    solvent_dim: int,
    solvent_phys_dim: int,
) -> WeakDataset:
    """Load weak NMRexp feature tensors and assert exact record/label counts vs meta.json."""
    t0 = time.time()
    meta_path = feat_dir / "meta.json"
    records_path = feat_dir / "records.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing weak dataset meta.json: {meta_path}")
    if not records_path.is_file():
        raise FileNotFoundError(f"Missing weak dataset records.jsonl: {records_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    nf = int(meta["node_feat_dim"])
    ef = int(meta["edge_feat_dim"])
    x_node = np.fromfile(feat_dir / "x_node.bin", dtype="<f4").reshape(-1, nf)
    edge_index = np.fromfile(feat_dir / "edge_index.bin", dtype="<i4").reshape(-1, 2)
    edge_attr = np.fromfile(feat_dir / "edge_attr.bin", dtype="<f4").reshape(-1, ef)

    n_recs = int(meta["total_records"])
    n_lbls = int(meta["total_atom_labels"])
    if n_recs <= 0 or n_lbls <= 0:
        raise RuntimeError(
            f"Weak dataset {feat_dir} meta.json must have positive counts: "
            f"total_records={n_recs}, total_atom_labels={n_lbls}"
        )

    solv_total_dim = solvent_dim + solvent_phys_dim
    rec_n = np.empty(n_recs, dtype=np.int64)
    rec_e = np.empty(n_recs, dtype=np.int64)
    rec_no = np.empty(n_recs, dtype=np.int64)
    rec_eo = np.empty(n_recs, dtype=np.int64)
    rec_solv_vec = np.zeros((n_recs, solv_total_dim), dtype=np.float32)
    rec_to = np.empty(n_recs, dtype=np.int64)
    rec_tn = np.empty(n_recs, dtype=np.int64)
    tgt_hi = np.empty(n_lbls, dtype=np.int32)
    tgt_sh = np.empty(n_lbls, dtype=np.float32)

    rec_count = 0
    cur_t = 0
    with records_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            if rec_count >= n_recs:
                raise RuntimeError(
                    f"Weak dataset {records_path} has more records than meta.json total_records={n_recs}"
                )
            r = json.loads(line)
            if "labels" not in r:
                raise RuntimeError(
                    f"Weak dataset {records_path}:{line_no} missing required 'labels' field"
                )
            rec_n[rec_count] = int(r["n_heavy"])
            rec_e[rec_count] = int(r["n_edges"])
            rec_no[rec_count] = int(r["node_offset"])
            rec_eo[rec_count] = int(r["edge_offset"])
            si = min(max(int(r["solvent_idx"]), 0), solvent_dim - 1)
            rec_solv_vec[rec_count, si] = 1.0
            sp = r.get("solvent_physics")
            if isinstance(sp, list) and len(sp) == solvent_phys_dim:
                rec_solv_vec[rec_count, solvent_dim:] = np.asarray(sp, dtype=np.float32)
            else:
                rec_solv_vec[rec_count, solvent_dim] = 1.0
            lbls = r["labels"]
            rec_to[rec_count] = cur_t
            rec_tn[rec_count] = len(lbls)
            if cur_t + len(lbls) > n_lbls:
                raise RuntimeError(
                    f"Weak dataset {records_path}:{line_no} exceeds meta.json total_atom_labels={n_lbls}"
                )
            for lbl in lbls:
                tgt_hi[cur_t] = int(lbl["heavy_idx"])
                tgt_sh[cur_t] = float(lbl["shift_ppm"])
                cur_t += 1
            rec_count += 1

    if rec_count != n_recs:
        raise RuntimeError(
            f"Weak dataset {feat_dir} record count mismatch: loaded={rec_count} != meta.json={n_recs}"
        )
    if cur_t != n_lbls:
        raise RuntimeError(
            f"Weak dataset {feat_dir} label count mismatch: loaded={cur_t} != meta.json={n_lbls}"
        )

    print(
        f"[load_weak {nucleus}] recs={rec_count} nodes={x_node.shape[0]} labels={cur_t} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return WeakDataset(
        x_node=x_node,
        edge_index=edge_index,
        edge_attr=edge_attr,
        rec_n=rec_n,
        rec_e=rec_e,
        rec_no=rec_no,
        rec_eo=rec_eo,
        rec_solv_vec=rec_solv_vec,
        rec_to=rec_to,
        rec_tn=rec_tn,
        tgt_heavy_idx=tgt_hi,
        tgt_shift=tgt_sh,
        nucleus=nucleus,
    )


def collate_weak_batch(
    wd: WeakDataset, indices: Sequence[int], edge_feat_dim: int, device: torch.device
) -> Dict[str, Any]:
    node_chunks: List[np.ndarray] = []
    ei_chunks: List[np.ndarray] = []
    ea_chunks: List[np.ndarray] = []
    solv_chunks: List[np.ndarray] = []
    mol_ids: List[np.ndarray] = []
    mol_counts: List[float] = []
    tnodes: List[np.ndarray] = []
    tvals: List[np.ndarray] = []

    n_cur = 0
    for gi, ri in enumerate(indices):
        n = int(wd.rec_n[ri])
        e = int(wd.rec_e[ri])
        no = int(wd.rec_no[ri])
        eo = int(wd.rec_eo[ri])
        node_chunks.append(wd.x_node[no : no + n])
        if e > 0:
            ei_chunks.append(wd.edge_index[eo : eo + e] + n_cur)
            ea_chunks.append(wd.edge_attr[eo : eo + e])
        sv = wd.rec_solv_vec[ri]
        solv_chunks.append(np.broadcast_to(sv, (n, sv.shape[0])).copy())
        mol_ids.append(np.full(n, gi, dtype=np.int64))
        mol_counts.append(float(n))
        to = int(wd.rec_to[ri])
        tn = int(wd.rec_tn[ri])
        if tn > 0:
            tnodes.append(wd.tgt_heavy_idx[to : to + tn].astype(np.int64) + n_cur)
            tvals.append(wd.tgt_shift[to : to + tn])
        n_cur += n

    x = torch.from_numpy(np.concatenate(node_chunks, axis=0)).to(device)
    if ei_chunks:
        ei_np = np.concatenate(ei_chunks, axis=0)
        ea_np = np.concatenate(ea_chunks, axis=0)
    else:
        ei_np = np.zeros((0, 2), dtype=np.int32)
        ea_np = np.zeros((0, edge_feat_dim), dtype=np.float32)
    src = torch.from_numpy(ei_np[:, 0].astype(np.int64)).to(device)
    dst = torch.from_numpy(ei_np[:, 1].astype(np.int64)).to(device)
    ea = torch.from_numpy(ea_np).to(device)
    solv = torch.from_numpy(np.concatenate(solv_chunks, axis=0)).to(device)
    deg = torch.zeros(n_cur, dtype=torch.float32, device=device)
    if dst.numel() > 0:
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    inv_deg = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(-1)
    return {
        "x": x,
        "src": src,
        "dst": dst,
        "ea": ea,
        "solv": solv,
        "inv_deg": inv_deg,
        "mol_id": torch.from_numpy(np.concatenate(mol_ids, axis=0)).to(device),
        "mol_counts": torch.tensor(mol_counts, dtype=torch.float32, device=device).unsqueeze(-1),
        "num_graphs": len(indices),
        "tnode": (
            torch.from_numpy(np.concatenate(tnodes, axis=0)).to(device)
            if tnodes
            else torch.zeros(0, dtype=torch.long, device=device)
        ),
        "tval": (
            torch.from_numpy(np.concatenate(tvals, axis=0)).to(device)
            if tvals
            else torch.zeros(0, dtype=torch.float32, device=device)
        ),
    }


def student_t5_loss(
    mu: torch.Tensor, sig: torch.Tensor, y: torch.Tensor, beta: float, sigma_floor: float
) -> torch.Tensor:
    s = torch.clamp(sig, min=sigma_floor)
    z2 = ((y - mu) / s) ** 2
    nll = torch.log(s) + 3.0 * torch.log1p(z2 / 5.0)
    l1 = F.smooth_l1_loss(mu, y, beta=beta, reduction="none")
    return nll + 0.25 * l1


def forward_member_dual(
    model: Any,
    x: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    ea: torch.Tensor,
    solv: torch.Tensor,
    inv_deg: torch.Tensor,
    mol_id: torch.Tensor,
    mol_counts: torch.Tensor,
    ng: int,
    head_type: str,
    qat: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(model, "vn_block"):
        return model(
            x, src, dst, ea, solv, inv_deg,
            mol_id=mol_id, num_graphs=ng, head_type=head_type, qat=qat, mol_counts=mol_counts,
        )
    return model(x, src, dst, ea, solv, inv_deg, head_type=head_type, qat=qat)


def forward_member_both(
    model: Any,
    x: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    ea: torch.Tensor,
    solv: torch.Tensor,
    inv_deg: torch.Tensor,
    mol_id: torch.Tensor,
    mol_counts: torch.Tensor,
    ng: int,
    qat: bool,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(model, "vn_block"):
        jk = model.encode_trunk(
            x, src, dst, ea, solv, inv_deg,
            mol_id=mol_id, num_graphs=ng, qat=qat, mol_counts=mol_counts,
        )
    else:
        jk = model.encode_trunk(x, src, dst, ea, solv, inv_deg, qat=qat)
    return (
        model.forward_head(jk, x, solv, head_type="primary", qat=qat),
        model.forward_head(jk, x, solv, head_type="h1", qat=qat),
    )


@torch.no_grad()
def eval_member_val(
    model: Any,
    cvn_mod: Any,
    ds: Any,
    val_idx: Sequence[int],
    device: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    c_err: List[np.ndarray] = []
    h_err: List[np.ndarray] = []
    for nuc, head, acc in [("13C", "primary", c_err), ("1H", "h1", h_err)]:
        batches = cvn_mod.make_batches_vn(ds, val_idx, nuc, batch_size=256, use_solvent_physics=True)
        for b in batches:
            mu, _ = forward_member_dual(
                model,
                b["x"].to(device), b["src"].to(device), b["dst"].to(device),
                b["ea"].to(device), b["solv"].to(device), b["inv_deg"].to(device),
                b["mol_id"].to(device), b["mol_counts"].to(device), int(b["num_graphs"]),
                head_type=head, qat=False,
            )
            tn = b["tnode"].to(device)
            acc.append(np.abs(mu[tn].cpu().numpy() - b["tval"].numpy()))
    mae_c = float(np.mean(np.concatenate(c_err)))
    mae_h = float(np.mean(np.concatenate(h_err)))
    return mae_c, mae_h, mae_c + 10.0 * mae_h


def load_v0194_member(
    prod_dir: pathlib.Path, base_mod: Any, cvn_mod: Any, lib_mod: Any, kind: str, idx: int
) -> Any:
    p = prod_dir / f"prod_{kind}_m{idx}.pt"
    payload = torch.load(p, map_location="cpu", weights_only=True)
    if kind == "arm2":
        mod = base_mod.NmrGnnV2MemberModel(
            node_feat_dim=lib_mod.NODE_FEAT_DIM,
            edge_feat_dim=lib_mod.EDGE_FEAT_DIM,
            hidden_dim=lib_mod.HIDDEN_DIM,
            edge_dim=lib_mod.EDGE_DIM,
            num_layers=lib_mod.NUM_LAYERS,
            shared_dual_head=True,
            has_xh_head=True,
            has_solvent_physics=True,
        )
    else:
        mod = cvn_mod.CompactVNMemberModel(
            node_feat_dim=lib_mod.NODE_FEAT_DIM,
            edge_feat_dim=lib_mod.EDGE_FEAT_DIM,
            hidden_dim=lib_mod.HIDDEN_DIM,
            edge_dim=lib_mod.EDGE_DIM,
            num_layers=lib_mod.NUM_LAYERS,
            vn_rank=cvn_mod.VN_RANK,
            vn_dropout=cvn_mod.VN_DROPOUT,
            shared_dual_head=True,
            has_xh_head=True,
            has_solvent_physics=True,
        )
    mod.load_state_dict(payload["state_dict"], strict=True)
    return mod


def build_gold_dual_batches(
    ds: Any,
    indices: Sequence[int],
    batch_size: int,
    edge_feat_dim: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build dual-head gold NMRShiftDB2 batches containing both 13C and 1H targets."""
    order = list(indices)
    rng.shuffle(order)
    batches: List[Dict[str, Any]] = []
    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        node_chunks: List[np.ndarray] = []
        ei_chunks: List[np.ndarray] = []
        ea_chunks: List[np.ndarray] = []
        solv_chunks: List[np.ndarray] = []
        mol_ids: List[np.ndarray] = []
        mol_counts: List[float] = []
        c_tn, c_tv, h_tn, h_tv = [], [], [], []
        n_cur = 0
        for gi, ri in enumerate(b_idx):
            n = int(ds.rec_n[ri])
            e = int(ds.rec_e[ri])
            no = int(ds.rec_no[ri])
            eo = int(ds.rec_eo[ri])
            node_chunks.append(ds.x_node[no : no + n])
            if e > 0:
                ei_chunks.append(ds.edge_index[eo : eo + e] + n_cur)
                ea_chunks.append(ds.edge_attr[eo : eo + e])
            sv = ds.rec_solv_vec[ri]
            solv_chunks.append(np.broadcast_to(sv, (n, sv.shape[0])).copy())
            mol_ids.append(np.full(n, gi, dtype=np.int64))
            mol_counts.append(float(n))
            rec = ds.records[ri]
            for hi, val in rec.get("c13_targets", ()):
                c_tn.append(n_cur + int(hi))
                c_tv.append(float(val))
            for hi, val in rec.get("h1_targets", ()):
                h_tn.append(n_cur + int(hi))
                h_tv.append(float(val))
            n_cur += n
        if ei_chunks:
            ei_np = np.concatenate(ei_chunks, axis=0)
            ea_np = np.concatenate(ea_chunks, axis=0)
        else:
            ei_np = np.zeros((0, 2), dtype=np.int32)
            ea_np = np.zeros((0, edge_feat_dim), dtype=np.float32)
        batches.append(
            {
                "x": np.concatenate(node_chunks, axis=0),
                "ei": ei_np,
                "ea": ea_np,
                "solv": np.concatenate(solv_chunks, axis=0),
                "mol_id": np.concatenate(mol_ids, axis=0),
                "mol_counts": np.asarray(mol_counts, dtype=np.float32),
                "num_graphs": len(b_idx),
                "c_tn": np.asarray(c_tn, dtype=np.int64),
                "c_tv": np.asarray(c_tv, dtype=np.float32),
                "h_tn": np.asarray(h_tn, dtype=np.int64),
                "h_tv": np.asarray(h_tv, dtype=np.float32),
            }
        )
    return batches


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def fit_clean_m6(
    ds: Any,
    train_gold_idx: Sequence[int],
    inner_val_clean: Sequence[int],
    members: Sequence[Any],
    onmr_path: pathlib.Path,
    base_mod: Any,
    rescore_mod: Any,
    prod_mod: Any,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pruned_tbl = base_mod.read_onmr_tables(onmr_path)
    cpu = torch.device("cpu")
    yc, muc, _, alc, epc, _ = prod_mod.predict_leg2_heterogeneous_ensemble_on_records(
        ds, inner_val_clean, "13C", members, 1.0, cpu
    )
    yh, muh, _, alh, eph, mph = prod_mod.predict_leg2_heterogeneous_ensemble_on_records(
        ds, inner_val_clean, "1H", members, 1.0, cpu
    )
    is_ch = np.array(
        [ds.x_node[int(ds.rec_no[ri]) + int(hi), 0] > 0.5 for ri, hi in mph], dtype=bool
    )
    scaf_tr = {
        str(ds.records[i].get("scaffold_key", "")).strip()
        for i in train_gold_idx
        if str(ds.records[i].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
    }
    nov_c = np.array(
        [
            bool(
                str(ds.records[ri].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
                and str(ds.records[ri].get("scaffold_key", "")).strip() not in scaf_tr
            )
            for ri in inner_val_clean
            for _ in ds.records[ri]["c13_targets"]
        ],
        dtype=bool,
    )
    nov_h = np.array(
        [
            bool(
                str(ds.records[ri].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
                and str(ds.records[ri].get("scaffold_key", "")).strip() not in scaf_tr
            )
            for ri in inner_val_clean
            for _ in ds.records[ri]["h1_targets"]
        ],
        dtype=bool,
    )
    hc_iv = rescore_mod.rust_lookup_for_fusion(
        ds, inner_val_clean, pruned_tbl, "13C", np.ones(len(yc), dtype=bool)
    )
    hh_iv = rescore_mod.rust_lookup_for_fusion(ds, inner_val_clean, pruned_tbl, "1H", is_ch)
    cal = rescore_mod.fit_m6_on_slices(
        [{
            "y": yc, "mu_g": muc, "al_v": alc, "ep_v": epc, "hose": hc_iv,
            "is_ch": np.ones(len(yc), dtype=bool), "is_novel": nov_c,
            "is_peptide": np.zeros(len(yc), dtype=bool),
        }],
        [{
            "y": yh, "mu_g": muh, "al_v": alh, "ep_v": eph, "hose": hh_iv,
            "is_ch": is_ch, "is_novel": nov_h,
            "is_peptide": np.zeros(len(yh), dtype=bool),
        }],
        target_cov95=0.942,
    )["calibrated_params"]
    mc_iv, _ = rescore_mod.apply_rust_fuse_m6(
        muc, alc, epc, hc_iv, np.ones(len(yc), dtype=bool), nov_c, "13C", cal
    )
    mh_iv, _ = rescore_mod.apply_rust_fuse_m6(muh, alh, eph, hh_iv, is_ch, nov_h, "1H", cal)
    return cal, yc, muc, mc_iv, yh, muh, mh_iv


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2 K=8 warm-start 1H/13C co-training (NMRShiftDB2 + NMRexp pseudo-labels)."
    )
    ap.add_argument("--evidence-dir", type=pathlib.Path, required=True, help="Private v0194_evidence/ dir.")
    ap.add_argument("--prereg-json", type=pathlib.Path, required=True, help="v0194_preregistration.json path.")
    ap.add_argument("--weak-dir", type=pathlib.Path, required=True, help="Curated NMRexp 1H/13C feature dir.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for candidate bundle.")
    ap.add_argument(
        "--bundle-in",
        type=pathlib.Path,
        default=None,
        help="Input bundle path for --calibrate-only (defaults to <out-dir>/nmr_gnn_v2_candidate.bin).",
    )
    ap.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Refit clean M6 calibration only on an existing bundle (no retraining).",
    )
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ev_dir = args.evidence_dir.resolve()
    prod_dir = ev_dir / "prod_run_outputs"
    weak_dir = args.weak_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (REPO_ROOT / "scripts", ev_dir / "scripts", ev_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import build_nmr_shift_models as base  # noqa: E402
    import export_and_verify_fold0_leg2 as leg2_pack  # noqa: E402
    import rescore_leg2_fuse_m6 as rescore  # noqa: E402
    import run_compact_vn_3fold as cvn  # noqa: E402
    import train_v0194_leg2_prod as prod  # noqa: E402
    import v0193_lib as lib  # noqa: E402

    prod.configure_lib_paths()
    prereg = json.loads(args.prereg_json.resolve().read_text(encoding="utf-8"))
    state = prod.assert_prereg_splits_and_seeds(prereg, verify_qm9=False)
    ds = state["ds"]
    train_gold_idx: List[int] = list(state["train_prod_idx"])
    inner_val_idx: List[int] = list(state["inner_val_non_pep_idx"])

    weak_iks = load_weak_overlap_keys(weak_dir)
    inner_val_clean = [
        i for i in inner_val_idx if str(ds.records[i].get("inchikey14", "")).strip() not in weak_iks
    ]
    n_excl = len(inner_val_idx) - len(inner_val_clean)
    n_excl_keys = len({
        str(ds.records[i].get("inchikey14", "")).strip()
        for i in inner_val_idx
        if str(ds.records[i].get("inchikey14", "")).strip() in weak_iks
    })
    scope_str = (
        f"inner-val-non-pep-clean-m6 ({n_excl_keys} nmrexp-overlap keys / {n_excl} recs excluded); "
        "firewall=excl_9743+holdout_c_250 (gold has 5 keys in nmrexp_540)"
    )
    print(
        f"Loaded gold_train={len(train_gold_idx)}, inner_val={len(inner_val_idx)}, "
        f"inner_val_clean={len(inner_val_clean)} (excluded {n_excl_keys} overlap keys / {n_excl} recs)",
        flush=True,
    )

    onmr_path = prod_dir / "nmr_hose_v2.onmr"
    scaf_path = prod_dir / "nmr_train_scaffolds_v2.bin"

    if args.calibrate_only:
        bundle_p = args.bundle_in.resolve() if args.bundle_in else (out_dir / "nmr_gnn_v2_candidate.bin")
        meta, members, _, _ = leg2_pack.decode_leg2_v2_bundle(bundle_p.read_bytes())
        cal, _, _, _, _, _, _ = fit_clean_m6(
            ds, train_gold_idx, inner_val_clean, members, onmr_path, base, rescore, prod
        )
        meta["val_records_non_pep"] = len(inner_val_clean)
        meta["uncertainty_calibration"] = cal
        meta["sigma_scale_h1_xh"] = float(cal["h1_xh_s_al"])
        meta["license"] = "CC-BY-4.0"
        meta["holdout_firewall_verified"] = True
        meta["calibration_scope"] = scope_str
        out_bytes = leg2_pack.serialize_leg2_v2_bundle(meta, members, 1.0, 1.0)
        assert len(out_bytes) <= 5_500_000, f"bundle {len(out_bytes)} > 5.5 MB"
        combined = len(out_bytes) + onmr_path.stat().st_size + scaf_path.stat().st_size
        assert combined <= 8_000_000, f"combined {combined} > 8.0 MB"
        out_p = out_dir / "nmr_gnn_v2_clean_m6.bin"
        out_p.write_bytes(out_bytes)
        print(
            f"WROTE {out_p} ({len(out_bytes)} bytes, combined={combined}, "
            f"sha256={hashlib.sha256(out_bytes).hexdigest()})",
            flush=True,
        )
        return

    device = select_device(args.device)
    print(f"=== v0.22.2 K=8 Warm-Start Co-Training (device={device}) ===", flush=True)

    weak_c13 = load_weak_dataset(
        weak_dir / "features" / "13C", "13C", base.SOLVENT_DIM, base.SOLVENT_PHYS_DIM
    )
    weak_h1 = load_weak_dataset(
        weak_dir / "features" / "1H", "1H", base.SOLVENT_DIM, base.SOLVENT_PHYS_DIM
    )

    base_members = [load_v0194_member(prod_dir, base, cvn, lib, "arm2", i) for i in range(4)] + [
        load_v0194_member(prod_dir, base, cvn, lib, "cvn", i) for i in range(4)
    ]
    q_base = [cvn.quantize_dequantize_member(m) for m in base_members]
    cpu = torch.device("cpu")
    yc_b, muc_b, _, _, _, _ = prod.predict_leg2_heterogeneous_ensemble_on_records(
        ds, inner_val_clean, "13C", q_base, 1.0, cpu
    )
    yh_b, muh_b, _, _, _, _ = prod.predict_leg2_heterogeneous_ensemble_on_records(
        ds, inner_val_clean, "1H", q_base, 1.0, cpu
    )
    base_mae_c = float(np.mean(np.abs(yc_b - muc_b)))
    base_mae_h = float(np.mean(np.abs(yh_b - muh_b)))
    print(
        f"[BASELINE v0.19.4 int8 raw GNN] inner_val_clean 13C MAE={base_mae_c:.4f} | 1H MAE={base_mae_h:.4f}",
        flush=True,
    )

    new_members: List[Any] = []
    member_reports: List[Dict[str, Any]] = []
    specs = [("arm2", i, 20261201 + i) for i in range(4)] + [("cvn", i, 20261301 + i) for i in range(4)]

    for pos_m, (kind, idx, seed) in enumerate(specs):
        ckpt_p = out_dir / f"v0222_{kind}_m{idx}.pt"
        if ckpt_p.is_file():
            payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            mod = load_v0194_member(prod_dir, base, cvn, lib, kind, idx)
            mod.load_state_dict(payload["state_dict"], strict=True)
            mod.eval()
            new_members.append(mod)
            print(f"[{kind}_m{idx}] Resumed from {ckpt_p.name} (best={payload.get('best_score'):.4f})", flush=True)
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)
        mod = load_v0194_member(prod_dir, base, cvn, lib, kind, idx).to(device)
        b_c, b_h, b_sc = eval_member_val(mod, cvn, ds, inner_val_clean, device)
        print(
            f"\n=== [{kind}_m{idx}] start v0.19.4 13C={b_c:.4f} 1H={b_h:.4f} score={b_sc:.4f} ===",
            flush=True,
        )

        best_score = b_sc
        best_c, best_h = b_c, b_h
        best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

        opt = torch.optim.AdamW(mod.parameters(), lr=LR_FP32, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=(EPOCHS - QAT_EPOCHS), eta_min=LR_FP32_MIN
        )
        t_m = time.time()

        all_wc_idx = list(range(len(weak_c13.rec_n)))
        all_wh_idx = list(range(len(weak_h1.rec_n)))

        for ep in range(1, EPOCHS + 1):
            use_qat = ep > (EPOCHS - QAT_EPOCHS)
            if ep == EPOCHS - QAT_EPOCHS + 1:
                mod.load_state_dict(best_state)
                for pg in opt.param_groups:
                    pg["lr"] = LR_QAT
            mod.train()

            gold_batches = build_gold_dual_batches(
                ds, train_gold_idx, BATCH_SIZE, base.EDGE_FEAT_DIM_V2, rng
            )
            wc_sample = rng.sample(all_wc_idx, min(WEAK_SAMPLE_C13, len(all_wc_idx)))
            wh_sample = rng.sample(all_wh_idx, min(WEAK_SAMPLE_H1, len(all_wh_idx)))
            wc_slices = [wc_sample[s : s + BATCH_SIZE] for s in range(0, len(wc_sample), BATCH_SIZE)]
            wh_slices = [wh_sample[s : s + BATCH_SIZE] for s in range(0, len(wh_sample), BATCH_SIZE)]

            tasks: List[Tuple[str, Any]] = [("gold", gb) for gb in gold_batches]
            tasks.extend(("wc", sl) for sl in wc_slices)
            tasks.extend(("wh", sl) for sl in wh_slices)
            rng.shuffle(tasks)

            for kind_b, payload_b in tasks:
                opt.zero_grad(set_to_none=True)
                if kind_b == "gold":
                    x = torch.from_numpy(payload_b["x"]).to(device)
                    ei = payload_b["ei"]
                    src = torch.from_numpy(ei[:, 0].astype(np.int64)).to(device)
                    dst = torch.from_numpy(ei[:, 1].astype(np.int64)).to(device)
                    ea = torch.from_numpy(payload_b["ea"]).to(device)
                    solv = torch.from_numpy(payload_b["solv"]).to(device)
                    n_cur = x.shape[0]
                    deg = torch.zeros(n_cur, dtype=torch.float32, device=device)
                    if dst.numel() > 0:
                        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
                    inv_deg = torch.where(deg > 0, 1.0 / deg, torch.zeros_like(deg)).unsqueeze(-1)
                    mol_id = torch.from_numpy(payload_b["mol_id"]).to(device)
                    mol_counts = torch.from_numpy(payload_b["mol_counts"]).to(device).unsqueeze(-1)
                    (mu_c, sg_c), (mu_h, sg_h) = forward_member_both(
                        mod, x, src, dst, ea, solv, inv_deg, mol_id, mol_counts,
                        int(payload_b["num_graphs"]), qat=use_qat,
                    )
                    loss = torch.tensor(0.0, device=device)
                    if payload_b["c_tn"].size > 0:
                        ctn = torch.from_numpy(payload_b["c_tn"]).to(device)
                        ctv = torch.from_numpy(payload_b["c_tv"]).to(device)
                        loss = loss + student_t5_loss(
                            mu_c[ctn], sg_c[ctn], ctv, beta=2.0, sigma_floor=base.SIGMA_FLOOR
                        ).mean()
                    if payload_b["h_tn"].size > 0:
                        htn = torch.from_numpy(payload_b["h_tn"]).to(device)
                        htv = torch.from_numpy(payload_b["h_tv"]).to(device)
                        loss = loss + student_t5_loss(
                            mu_h[htn], sg_h[htn], htv, beta=0.3, sigma_floor=base.SIGMA_FLOOR
                        ).mean()
                elif kind_b == "wc":
                    wb = collate_weak_batch(weak_c13, payload_b, base.EDGE_FEAT_DIM_V2, device)
                    if wb["tnode"].numel() == 0:
                        continue
                    mu_c, sg_c = forward_member_dual(
                        mod, wb["x"], wb["src"], wb["dst"], wb["ea"], wb["solv"], wb["inv_deg"],
                        wb["mol_id"], wb["mol_counts"], wb["num_graphs"], head_type="primary", qat=use_qat,
                    )
                    loss = WEAK_WEIGHT_C13 * student_t5_loss(
                        mu_c[wb["tnode"]], sg_c[wb["tnode"]], wb["tval"],
                        beta=2.0, sigma_floor=base.SIGMA_FLOOR,
                    ).mean()
                else:
                    wb = collate_weak_batch(weak_h1, payload_b, base.EDGE_FEAT_DIM_V2, device)
                    if wb["tnode"].numel() == 0:
                        continue
                    mu_h, sg_h = forward_member_dual(
                        mod, wb["x"], wb["src"], wb["dst"], wb["ea"], wb["solv"], wb["inv_deg"],
                        wb["mol_id"], wb["mol_counts"], wb["num_graphs"], head_type="h1", qat=use_qat,
                    )
                    loss = WEAK_WEIGHT_H1 * student_t5_loss(
                        mu_h[wb["tnode"]], sg_h[wb["tnode"]], wb["tval"],
                        beta=0.3, sigma_floor=base.SIGMA_FLOOR,
                    ).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()

            if not use_qat:
                sched.step()

            vc, vh, vsc = eval_member_val(mod, cvn, ds, inner_val_clean, device)
            improved = vsc < best_score
            if improved:
                best_score, best_c, best_h = vsc, vc, vh
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            print(
                f"  [{kind}_m{idx}] ep={ep:02d}/{EPOCHS} qat={int(use_qat)} "
                f"13C={vc:.4f} 1H={vh:.4f} score={vsc:.4f} {'*' if improved else ''} ({time.time()-t_m:.1f}s)",
                flush=True,
            )

        mod.load_state_dict(best_state)
        mod.cpu()
        mod.eval()
        lib.atomic_save_torch(
            {
                "state_dict": mod.state_dict(),
                "best_score": float(best_score),
                "best_c13": float(best_c),
                "best_h1": float(best_h),
                "seed": seed,
            },
            ckpt_p,
        )
        new_members.append(mod)
        member_reports.append(
            {"member": f"{kind}_m{idx}", "base_c13": b_c, "base_h1": b_h, "best_c13": best_c, "best_h1": best_h}
        )
        if device.type == "mps":
            lib.mps_cleanup(device)

        if pos_m == 0 and best_score > b_sc + 0.05:
            print(
                f"EARLY_STOP: member 0 degraded ({b_sc:.4f} -> {best_score:.4f}); tune LR/weight ratio!",
                flush=True,
            )
            sys.exit(2)

    q_members = [cvn.quantize_dequantize_member(m) for m in new_members]
    cal, yc, muc, mc_iv, yh, muh, mh_iv = fit_clean_m6(
        ds, train_gold_idx, inner_val_clean, q_members, onmr_path, base, rescore, prod
    )
    new_raw_c = float(np.mean(np.abs(yc - muc)))
    new_raw_h = float(np.mean(np.abs(yh - muh)))
    print(
        f"\n[CANDIDATE v0.22.2 int8 raw GNN] inner_val_clean 13C MAE={new_raw_c:.4f} (was {base_mae_c:.4f}) "
        f"| 1H MAE={new_raw_h:.4f} (was {base_mae_h:.4f})",
        flush=True,
    )

    raw_meta = {
        "format": "FERRIC_NMRGNN_V2",
        "provenance": (
            "FERRIC v0.22.2 K=8 int8 PTQ (NMRShiftDB2 CC0 gold + NMRexp CC-BY-4.0 "
            "DOI 10.5281/zenodo.17296666 1.73M Hungarian pseudo-labels; "
            "4x Arm2 + 4x CompactVN_r32 + PrunedONMR + clean-M6)"
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_records": len(train_gold_idx),
        "val_records_non_pep": len(inner_val_clean),
        "solvent_names": list(base.SOLVENT_NAMES),
        "sigma_scale_h1_xh": float(cal["h1_xh_s_al"]),
        "uncertainty_calibration": cal,
        "calibrated": True,
        "calibrated_excluding_is_peptide": True,
        "license": "CC-BY-4.0",
        "holdout_firewall_verified": True,
        "calibration_scope": scope_str,
    }
    b_bytes = leg2_pack.serialize_leg2_v2_bundle(raw_meta, new_members, 1.0, 1.0)
    assert len(b_bytes) <= 5_500_000, f"bundle {len(b_bytes)} > 5.5 MB"
    combined = len(b_bytes) + onmr_path.stat().st_size + scaf_path.stat().st_size
    assert combined <= 8_000_000, f"combined {combined} > 8.0 MB"
    out_bundle = out_dir / "nmr_gnn_v2_candidate.bin"
    out_bundle.write_bytes(b_bytes)

    report = {
        "baseline_v0194_raw_inner_val_clean": {"c13_mae": base_mae_c, "h1_mae": base_mae_h},
        "candidate_v0222_raw_inner_val_clean": {"c13_mae": new_raw_c, "h1_mae": new_raw_h},
        "candidate_v0222_fused_inner_val_clean": {
            "c13_mae": float(np.mean(np.abs(yc - mc_iv))),
            "h1_mae": float(np.mean(np.abs(yh - mh_iv))),
        },
        "excluded_overlap_keys": n_excl_keys,
        "excluded_overlap_records": n_excl,
        "bundle_bytes": len(b_bytes),
        "bundle_sha256": hashlib.sha256(b_bytes).hexdigest(),
        "combined_bytes": combined,
        "members": member_reports,
        "m6_params": cal,
    }
    rep_path = out_dir / "cotrain_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"COTRAIN_DONE -> {out_bundle} ({len(b_bytes)} bytes) | report={rep_path}", flush=True)


if __name__ == "__main__":
    main()
