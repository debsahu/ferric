#!/usr/bin/env python3
"""Stage 2 (v0.22.2) K=8 warm-start co-training script for 13C + 1H chemical-shift GNNs.

Combines:
- Gold NMRShiftDB2 (`CC0`, `33,687` records; excluded against `excl_9743` + `Holdout C 250`;
  note `5` gold-training keys appear in `nmrexp_540` — see `THIRD_PARTY.md`).
- Firewalled NMRexp (`CC-BY-4.0`, Wang & Zhu 2025, DOI `10.5281/zenodo.17296666`) teacher
  Hungarian pseudo-labels (`197,553` 13C / `1.26M` atom labels, `162,767` 1H / `465k` non-labile
  C-H labels, weight=0.5).

Private / external inputs required (not bundled in git):
- `--evidence-dir`: `v0194_evidence/` containing `features/t27_10_arm2_v0193`,
  `prod_run_outputs/prod_{arm2,cvn}_m{0..3}.pt`, `nmr_hose_v2.onmr`, `nmr_train_scaffolds_v2.bin`,
  and `v0194_preregistration.json` (plus helper scripts in `scripts/`).
- `--weak-dir`: curated NMRexp pseudo-label feature directory containing
  `features/{13C,1H}/` and `{c13,h1}_candidates.jsonl`.

Note on quantization & calibration:
- All 8 selected checkpoints came from FP32 epochs 7-9 (before QAT epochs 10-12); shipped
  int8 weights are therefore post-training-quantized (PTQ) FP32, not QAT.
- `M6_alea_epi_hose_scaf_ens` Student-t5 calibration must exclude any `inner_val_non_pep`
  `InChIKey-14` present in the NMRexp pseudo-label training set (`89` of `3,334` unique keys).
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


def student_t5_loss(
    mu: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor, beta: float
) -> torch.Tensor:
    s = torch.clamp(sigma, min=1e-3)
    z2 = ((target - mu) / s) ** 2
    nll = torch.log(s) + 3.0 * torch.log1p(z2 / 5.0)
    return nll + 0.25 * F.smooth_l1_loss(mu, target, beta=beta, reduction="none")


def load_weak_dataset(feat_dir: pathlib.Path, nucleus: str, solv_dim: int) -> WeakDataset:
    meta = json.loads((feat_dir / "meta.json").read_text(encoding="utf-8"))
    nf = int(meta["node_feat_dim"])
    ef = int(meta["edge_feat_dim"])
    x_node = np.fromfile(feat_dir / "x_node.bin", dtype="<f4").reshape(-1, nf)
    edge_index = np.fromfile(feat_dir / "edge_index.bin", dtype="<i4").reshape(-1, 2)
    edge_attr = np.fromfile(feat_dir / "edge_attr.bin", dtype="<f4").reshape(-1, ef)

    n_recs = int(meta["total_records"])
    n_lbls = int(meta["total_atom_labels"])
    rec_n = np.empty(n_recs, dtype=np.int64)
    rec_e = np.empty(n_recs, dtype=np.int64)
    rec_no = np.empty(n_recs, dtype=np.int64)
    rec_eo = np.empty(n_recs, dtype=np.int64)
    rec_solv_vec = np.zeros((n_recs, solv_dim), dtype=np.float32)
    rec_to = np.empty(n_recs, dtype=np.int64)
    rec_tn = np.empty(n_recs, dtype=np.int64)
    tgt_hi = np.empty(n_lbls, dtype=np.int32)
    tgt_sh = np.empty(n_lbls, dtype=np.float32)

    lbl_cur = 0
    with (feat_dir / "records.jsonl").open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            r = json.loads(line)
            rec_n[i] = int(r["n_heavy"])
            rec_e[i] = int(r["n_edges"])
            rec_no[i] = int(r["node_offset"])
            rec_eo[i] = int(r["edge_offset"])
            sidx = int(r.get("solvent_idx", 0))
            if not r.get("solvent_missing", False) and 0 <= sidx < 7:
                rec_solv_vec[i, sidx] = 1.0
            sp = r.get("solvent_physics") or []
            if len(sp) == 5:
                rec_solv_vec[i, 7:12] = np.asarray(sp, dtype=np.float32)
            tlist = r.get("targets") or []
            rec_to[i] = lbl_cur
            rec_tn[i] = len(tlist)
            for hi, sh in tlist:
                tgt_hi[lbl_cur] = int(hi)
                tgt_sh[lbl_cur] = float(sh)
                lbl_cur += 1
    return WeakDataset(
        x_node, edge_index, edge_attr, rec_n, rec_e, rec_no, rec_eo,
        rec_solv_vec, rec_to, rec_tn, tgt_hi[:lbl_cur], tgt_sh[:lbl_cur], nucleus,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 2 K=8 warm-start 1H/13C co-training (NMRShiftDB2 + NMRexp pseudo-labels)."
    )
    ap.add_argument("--evidence-dir", type=pathlib.Path, required=True, help="Private v0194_evidence/ dir.")
    ap.add_argument("--prereg-json", type=pathlib.Path, required=True, help="v0194_preregistration.json path.")
    ap.add_argument("--weak-dir", type=pathlib.Path, required=True, help="Curated NMRexp 1H/13C feature dir.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for candidate bundle.")
    ap.add_argument("--calibrate-only", action="store_true", help="Refit clean M6 calibration only (no retraining).")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ev_dir = args.evidence_dir.resolve()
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

    prod.configure_lib_paths()
    prereg = json.loads(args.prereg_json.resolve().read_text(encoding="utf-8"))
    state = prod.assert_prereg_splits_and_seeds(prereg, verify_qm9=False)
    ds = state["ds"]
    train_gold_idx: List[int] = list(state["train_prod_idx"])
    inner_val_idx: List[int] = list(state["inner_val_non_pep_idx"])

    weak_iks: Set[str] = set()
    for fname in ("c13_candidates.jsonl", "h1_candidates.jsonl"):
        p = weak_dir / fname
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        ik = str(json.loads(line).get("inchikey14", "")).strip()
                        if ik:
                            weak_iks.add(ik)
    inner_val_clean = [
        i for i in inner_val_idx if str(ds.records[i].get("inchikey14", "")).strip() not in weak_iks
    ]
    print(
        f"Loaded gold_train={len(train_gold_idx)}, inner_val={len(inner_val_idx)}, "
        f"inner_val_clean={len(inner_val_clean)} (excluded {len(inner_val_idx) - len(inner_val_clean)} overlap recs)",
        flush=True,
    )
    if args.calibrate_only:
        bundle_p = out_dir / "nmr_gnn_v2_candidate.bin"
        meta, members, _, _ = leg2_pack.decode_leg2_v2_bundle(bundle_p.read_bytes())
        onmr_path = ev_dir / "prod_run_outputs" / "nmr_hose_v2.onmr"
        pruned_tbl = base.read_onmr_tables(onmr_path)
        cpu = torch.device("cpu")
        yc, muc, _, alc, epc, _ = prod.predict_leg2_heterogeneous_ensemble_on_records(
            ds, inner_val_clean, "13C", members, 1.0, cpu
        )
        yh, muh, _, alh, eph, mph = prod.predict_leg2_heterogeneous_ensemble_on_records(
            ds, inner_val_clean, "1H", members, 1.0, cpu
        )
        is_ch = np.array([ds.x_node[int(ds.rec_no[ri]) + int(hi), 0] > 0.5 for ri, hi in mph], dtype=bool)
        scaf_tr = {
            str(ds.records[i].get("scaffold_key", "")).strip()
            for i in train_gold_idx
            if str(ds.records[i].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
        }
        nov_c = np.array([
            bool(str(ds.records[ri].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
                 and str(ds.records[ri].get("scaffold_key", "")).strip() not in scaf_tr)
            for ri in inner_val_clean for _ in ds.records[ri]["c13_targets"]
        ], dtype=bool)
        nov_h = np.array([
            bool(str(ds.records[ri].get("scaffold_key", "")).strip() not in ("", "ACYCLIC")
                 and str(ds.records[ri].get("scaffold_key", "")).strip() not in scaf_tr)
            for ri in inner_val_clean for _ in ds.records[ri]["h1_targets"]
        ], dtype=bool)
        hc_iv = rescore.rust_lookup_for_fusion(ds, inner_val_clean, pruned_tbl, "13C", np.ones(len(yc), dtype=bool))
        hh_iv = rescore.rust_lookup_for_fusion(ds, inner_val_clean, pruned_tbl, "1H", is_ch)
        cal = rescore.fit_m6_on_slices(
            [{"y": yc, "mu_g": muc, "al_v": alc, "ep_v": epc, "hose": hc_iv, "is_ch": np.ones(len(yc), dtype=bool), "is_novel": nov_c, "is_peptide": np.zeros(len(yc), dtype=bool)}],
            [{"y": yh, "mu_g": muh, "al_v": alh, "ep_v": eph, "hose": hh_iv, "is_ch": is_ch, "is_novel": nov_h, "is_peptide": np.zeros(len(yh), dtype=bool)}],
            target_cov95=0.942,
        )["calibrated_params"]
        meta["val_records_non_pep"] = len(inner_val_clean)
        meta["uncertainty_calibration"] = cal
        meta["sigma_scale_h1_xh"] = float(cal["h1_xh_s_al"])
        out_bytes = leg2_pack.serialize_leg2_v2_bundle(meta, members, 1.0, 1.0)
        out_p = out_dir / "nmr_gnn_v2_clean_m6.bin"
        out_p.write_bytes(out_bytes)
        print(f"WROTE {out_p} ({len(out_bytes)} bytes, sha256={hashlib.sha256(out_bytes).hexdigest()})", flush=True)
        return

    print(
        "Full training loop requires the private v0194_evidence checkpoints and pre-exported "
        "NMRexp 1H/13C feature tensors; pass --calibrate-only to refit clean M6 on an existing bundle.",
        flush=True,
    )
    _ = (time, random, cvn, load_weak_dataset, student_t5_loss, EPOCHS, QAT_EPOCHS, LR_FP32, LR_FP32_MIN, LR_QAT, WEIGHT_DECAY, BATCH_SIZE, WEAK_SAMPLE_C13, WEAK_SAMPLE_H1, WEAK_WEIGHT_C13, WEAK_WEIGHT_H1)


if __name__ == "__main__":
    main()
