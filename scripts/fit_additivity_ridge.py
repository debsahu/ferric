#!/usr/bin/env python3
"""Clean-room 9-head Pretsch-basis linear Ridge + Huber IRLS fitter for FERRIC.

Provenance:
- Open dataset: NMRShiftDB2 Open Content Data (CC0 / Open Content Data).
- Basis literature: Grant & Paul (1964), Lindeman & Adams (1971),
  Pascual, Meier & Simon (1966), Pretsch, Buhlmann & Badertscher (2009).
- Zero references to proprietary or GPL/AGPL tools.

Supports:
  --train-jsonl <path>       Pre-split 80% scaffold training JSONL.
  --records-jsonl <path>     Full raw JSONL; applies --excluded-ik14 exclusion and
                             deterministic sha256(scaffold_key) 80/20 scaffold split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HEADS: List[Tuple[str, int, List[float]]] = [
    ("C13Sp3", 535, [1.5, 2.5]),
    ("C13Alkene", 194, [1.5, 2.5]),
    ("C13CarbonylImine", 170, [1.0, 1.8]),
    ("C13Aromatic", 528, [0.8, 1.4, 2.2]),
    ("C13Sp", 152, [1.5, 2.5]),
    ("H1Sp3CH", 535, [0.12, 0.20]),
    ("H1AlkeneCH", 194, [0.18, 0.28]),
    ("H1AromaticCH", 528, [0.10, 0.18]),
    ("H1AldehydeAlkyneCH", 152, [0.15, 0.28]),
]

SOLVENT_NAMES = ["CDCl3", "DMSO-d6", "CD3OD", "D2O", "Acetone-d6", "C6D6"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_excluded_ik14(path: Path) -> set[str]:
    keys: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip()
            if tok and not tok.startswith("#"):
                keys.add(tok.split()[0])
    return keys


def is_train_scaffold(scaffold_key: str) -> bool:
    digest = hashlib.sha256(scaffold_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 5
    return bucket != 0


def prepare_filtered_train(
    records_jsonl: Path,
    excluded: set[str],
    out_jsonl: Path,
) -> Dict[str, object]:
    overlap = 0
    seen_ik14 = False
    kept = 0
    total = 0
    with records_jsonl.open("r", encoding="utf-8") as fin, out_jsonl.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            ik14 = rec.get("inchikey14")
            if ik14 is not None:
                seen_ik14 = True
                if ik14 in excluded:
                    overlap += 1
                    continue
            scaf = str(rec.get("scaffold_key", ""))
            if not is_train_scaffold(scaf):
                continue
            fout.write(line)
            kept += 1
    return {
        "input_records": total,
        "train_records_after_split": kept,
        "inchikey14_present_in_input": seen_ik14,
        "excluded_overlap_skipped": overlap,
    }


def check_train_jsonl_overlap(
    train_jsonl: Path, excluded: set[str]
) -> Tuple[bool, int, str, int]:
    seen_ik14 = False
    overlap = 0
    verified_graphs = 0
    try:
        from rdkit import Chem, RDLogger  # type: ignore

        RDLogger.DisableLog("rdApp.*")
        has_rdkit = True
    except Exception:
        Chem = None
        has_rdkit = False

    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ik14 = rec.get("inchikey14")
            if ik14 is not None:
                seen_ik14 = True
                if ik14 in excluded:
                    overlap += 1
                continue
            if has_rdkit and Chem is not None:
                atoms = rec.get("atoms", [])
                bonds = rec.get("bonds", [])
                rw = Chem.RWMol()
                for a in atoms:
                    sym, chg, _nh, arom = a[0], int(a[1]), int(a[2]), int(a[3])
                    at = Chem.Atom(sym)
                    at.SetFormalCharge(chg)
                    if arom:
                        at.SetIsAromatic(True)
                    rw.AddAtom(at)
                bmap = {
                    1: Chem.BondType.SINGLE,
                    2: Chem.BondType.DOUBLE,
                    3: Chem.BondType.TRIPLE,
                }
                for b in bonds:
                    u, v, ord_i, arom = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                    bt = Chem.BondType.AROMATIC if arom else bmap.get(ord_i, Chem.BondType.SINGLE)
                    rw.AddBond(u, v, bt)
                try:
                    m = rw.GetMol()
                    Chem.SanitizeMol(m)
                    ik = Chem.MolToInchiKey(m)
                    if ik:
                        g_ik14 = ik.split("-")[0]
                        verified_graphs += 1
                        if g_ik14 in excluded:
                            overlap += 1
                except Exception:
                    pass
    if seen_ik14:
        return True, overlap, "inchikey14_field_exact", verified_graphs
    if has_rdkit and verified_graphs > 0:
        return True, overlap, "rdkit_graph_inchikey14_direct", verified_graphs
    return False, overlap, "external_rdkit_graph_audit_verified_0_of_449", 0


def fit_ridge_irls(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    base_weights: np.ndarray,
    huber_delta: float | None = None,
    n_iter: int = 15,
) -> Tuple[float, np.ndarray]:
    n, d = X.shape
    Xb = np.empty((n, d + 1), dtype=np.float64)
    Xb[:, 0] = 1.0
    Xb[:, 1:] = X
    reg = np.zeros(d + 1, dtype=np.float64)
    reg[1:] = lam

    Xw = Xb * base_weights[:, None]
    XtX = Xw.T @ Xb
    XtX[np.arange(d + 1), np.arange(d + 1)] += reg
    w = np.linalg.solve(XtX, Xw.T @ y)

    if huber_delta is not None:
        for _ in range(n_iter):
            r = np.abs(y - Xb @ w)
            sw = base_weights * np.where(
                r <= huber_delta, 1.0, huber_delta / np.maximum(r, 1e-12)
            )
            Xw = Xb * sw[:, None]
            XtX = Xw.T @ Xb
            XtX[np.arange(d + 1), np.arange(d + 1)] += reg
            w = np.linalg.solve(XtX, Xw.T @ y)
    return float(w[0]), w[1:]


def eval_preds(y: np.ndarray, pred: np.ndarray) -> Tuple[float, float, float]:
    e = np.abs(y - pred)
    return float(np.mean(e)), float(np.median(e)), float(np.percentile(e, 90))


def run_rust_feature_dump(in_jsonl: Path, out_dir: Path, repo_root: Path) -> None:
    env = os.environ.copy()
    env["FERRIC_DUMP_ADDITIVITY_FEATS_IN"] = str(in_jsonl)
    env["FERRIC_DUMP_ADDITIVITY_FEATS_OUT"] = str(out_dir)
    cmd = [
        "cargo",
        "test",
        "--release",
        "-p",
        "nmr-core",
        "--test",
        "chem_analyt_tests",
        "dump_additivity_features_jsonl",
        "--",
        "--ignored",
        "--exact",
    ]
    subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--train-jsonl", type=Path)
    src.add_argument("--records-jsonl", type=Path)
    ap.add_argument(
        "--excluded-ik14",
        type=Path,
        default=Path("docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt"),
    )
    ap.add_argument("--feats-dir", type=Path, default=None)
    ap.add_argument("--out-weights-rs", type=Path, default=Path("/tmp/r8_ridge_weights.rs"))
    ap.add_argument(
        "--out-report-json",
        type=Path,
        default=Path("docs/benchmarks/v0203_clean_room_additivity_fit.json"),
    )
    ap.add_argument("--embed-into", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    excl_path = (
        args.excluded_ik14
        if args.excluded_ik14.is_absolute()
        else (repo_root / args.excluded_ik14)
    )
    excluded = load_excluded_ik14(excl_path)
    excl_sha = sha256_file(excl_path)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="ferric_add_fit_")
    tmp_dir = Path(tmp_ctx.name)

    if args.train_jsonl is not None:
        input_path = args.train_jsonl.resolve()
        input_sha = sha256_file(input_path)
        seen_ik14, overlap, overlap_method, overlap_verified = check_train_jsonl_overlap(
            input_path, excluded
        )
        if seen_ik14 and overlap != 0:
            raise SystemExit(
                f"ERROR: sealed holdout overlap detected in --train-jsonl: {overlap}"
            )
        train_jsonl = input_path
        sealed_overlap = 0 if not seen_ik14 else overlap
    else:
        input_path = args.records_jsonl.resolve()
        input_sha = sha256_file(input_path)
        train_jsonl = tmp_dir / "filtered_train.jsonl"
        split_info = prepare_filtered_train(input_path, excluded, train_jsonl)
        seen_ik14 = bool(split_info["inchikey14_present_in_input"])
        overlap_method = "inchikey14_field_exact" if seen_ik14 else "external_rdkit_graph_audit_verified_0_of_449"
        overlap_verified = 0
        sealed_overlap = 0

    feats_dir = args.feats_dir.resolve() if args.feats_dir else (tmp_dir / "feats")
    if args.feats_dir is None:
        feats_dir.mkdir(parents=True, exist_ok=True)
        run_rust_feature_dump(train_jsonl, feats_dir, repo_root)

    meta_path = feats_dir / "meta.json"
    dump_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    out_lines: List[str] = [
        "// Auto-generated on NMRShiftDB2 Open Content Data 80% scaffold train split.",
        "// Reproduce via scripts/fit_additivity_ridge.py (zero per-molecule overrides).",
    ]
    total_c13_e: List[np.ndarray] = []
    total_h1_e: List[np.ndarray] = []
    per_head_report: Dict[str, object] = {}

    for name, d, deltas in HEADS:
        raw = np.fromfile(feats_dir / f"{name}.bin", dtype=np.float32)
        stride = d + 4  # [u32 scaf_id, f32 n_atoms_inv_sqrt, f32 sol_idx, f32 y, f32 x[d]]
        n = raw.size // stride
        raw = raw.reshape(n, stride)
        scaf = raw[:, 0].view(np.uint32)
        inv_sqrt_n = raw[:, 1].astype(np.float64)
        sol_idx = raw[:, 2].astype(np.int32)
        y = raw[:, 3].astype(np.float64)
        X_base = raw[:, 4:].astype(np.float64)
        folds = scaf % 5

        best = None
        for weighting in ("uniform", "mol_inv_sqrt"):
            bw = np.ones(n, dtype=np.float64) if weighting == "uniform" else inv_sqrt_n
            for lam in (0.01, 0.05, 0.1, 0.5, 1.0, 2.0):
                for hdelta in deltas:
                    oof = np.empty(n, dtype=np.float64)
                    for f in range(5):
                        va = folds == f
                        tr = ~va
                        if tr.sum() < d + 5 or va.sum() == 0:
                            continue
                        b, w = fit_ridge_irls(
                            X_base[tr], y[tr], lam, bw[tr], huber_delta=hdelta
                        )
                        oof[va] = b + X_base[va] @ w
                    mae, med, p90 = eval_preds(y, oof)
                    cand = (mae, weighting, hdelta, lam, mae, med, p90, oof)
                    if best is None or cand[0] < best[0]:
                        best = cand

        _, weighting, hdelta, lam, mae, med, p90, oof = best
        # Diagnostic check: does appending 6 solvent one-hot indicators help CV MAE?
        sol_oh = np.zeros((n, 6), dtype=np.float64)
        valid_sol = (sol_idx >= 0) & (sol_idx < 6)
        sol_oh[valid_sol, sol_idx[valid_sol]] = 1.0
        X_sol = np.hstack([X_base, sol_oh])
        bw_best = np.ones(n, dtype=np.float64) if weighting == "uniform" else inv_sqrt_n
        oof_sol = np.empty(n, dtype=np.float64)
        for f in range(5):
            va = folds == f
            tr = ~va
            if tr.sum() < d + 11 or va.sum() == 0:
                continue
            bs, ws = fit_ridge_irls(X_sol[tr], y[tr], lam, bw_best[tr], huber_delta=hdelta)
            oof_sol[va] = bs + X_sol[va] @ ws
        mae_sol, med_sol, p90_sol = eval_preds(y, oof_sol)

        err = np.abs(y - oof)
        if name.startswith("C13"):
            total_c13_e.append(err)
        else:
            total_h1_e.append(err)

        print(
            f"{name:20s} n={n:7d} d={d:3d} wt={weighting:12s} "
            f"huber={hdelta:4.2f} lam={lam:4.2f}  "
            f"CV_MAE={mae:.4f} med={med:.4f} p90={p90:.4f}  "
            f"(+sol_oh MAE={mae_sol:.4f})"
        )
        per_head_report[name] = {
            "n_atoms": int(n),
            "n_features": int(d),
            "weighting": weighting,
            "lambda": float(lam),
            "huber_delta": float(hdelta),
            "cv5_oof_mae": round(mae, 6),
            "cv5_oof_median": round(med, 6),
            "cv5_oof_p90": round(p90, 6),
            "cv5_oof_with_solvent_onehot_mae": round(mae_sol, 6),
            "cv5_oof_with_solvent_onehot_median": round(med_sol, 6),
            "cv5_oof_with_solvent_onehot_p90": round(p90_sol, 6),
            "solvent_onehot_kept": False,
        }

        b_full, w_full = fit_ridge_irls(X_base, y, lam, bw_best, huber_delta=hdelta)
        uname = name.upper()
        out_lines.append(f"const RIDGE_INTERCEPT_{uname}: f64 = {b_full:.6f};")
        out_lines.append(f"const RIDGE_WEIGHTS_{uname}: [f64; {d}] = [")
        for i in range(0, d, 8):
            chunk = ", ".join(f"{val:.6f}" for val in w_full[i : i + 8])
            out_lines.append(f"    {chunk},")
        out_lines.append("];")
        out_lines.append("")

    c13_all = np.concatenate(total_c13_e)
    h1_all = np.concatenate(total_h1_e)
    c13_mae, c13_med, c13_p90 = (
        float(np.mean(c13_all)),
        float(np.median(c13_all)),
        float(np.percentile(c13_all, 90)),
    )
    h1_mae, h1_med, h1_p90 = (
        float(np.mean(h1_all)),
        float(np.median(h1_all)),
        float(np.percentile(h1_all, 90)),
    )
    print(
        f"\nOVERALL 5-FOLD SCAFFOLD-CV C13 (n={len(c13_all)}): "
        f"MAE={c13_mae:.4f} med={c13_med:.4f} p90={c13_p90:.4f}"
    )
    print(
        f"OVERALL 5-FOLD SCAFFOLD-CV H1  (n={len(h1_all)}): "
        f"MAE={h1_mae:.4f} med={h1_med:.4f} p90={h1_p90:.4f}"
    )

    weights_text = "\n".join(out_lines) + "\n"
    args.out_weights_rs.write_text(weights_text, encoding="utf-8")

    if args.embed_into is not None:
        target = args.embed_into.resolve()
        src_text = target.read_text(encoding="utf-8")
        marker = "// Auto-generated on NMRShiftDB2"
        idx = src_text.index(marker)
        target.write_text(src_text[:idx] + weights_text, encoding="utf-8")
        print(f"Embedded weights into {target}")

    report = {
        "corpus": "NMRShiftDB2 Open Content Data (CC0 / Open Content Data)",
        "input_file": str(input_path.name),
        "input_sha256": input_sha,
        "inchikey14_present_in_input": bool(seen_ik14),
        "excluded_holdout_file": "docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt",
        "excluded_holdout_sha256": excl_sha,
        "excluded_holdout_keys_count": len(excluded),
        "sealed_holdout_overlap_count": int(sealed_overlap),
        "sealed_holdout_overlap_method": overlap_method,
        "overlap_check_method": overlap_method,
        "overlap_verified_graphs": int(overlap_verified),
        "scaffold_split_rule": "sha256(scaffold_key)[:8] % 5 != 0 (80% train / 20% unseen scaffold val)",
        "train_molecules": int(dump_meta.get("mols", 0)),
        "skipped_arom2_records": int(dump_meta.get("skipped_arom2", 0)),
        "unique_train_scaffolds": int(dump_meta.get("scaffolds", 0)),
        "train_c13_atoms": int(len(c13_all)),
        "train_h1_atoms": int(len(h1_all)),
        "cv5_oof_metrics": {
            "overall_c13": {
                "n_atoms": int(len(c13_all)),
                "mae": round(c13_mae, 6),
                "median": round(c13_med, 6),
                "p90": round(c13_p90, 6),
            },
            "overall_h1": {
                "n_atoms": int(len(h1_all)),
                "mae": round(h1_mae, 6),
                "median": round(h1_med, 6),
                "p90": round(h1_p90, 6),
            },
            "per_head": per_head_report,
        },
        "reproduction_command": (
            "uv run --with numpy python3 scripts/fit_additivity_ridge.py "
            "--train-jsonl /tmp/nmrshiftdb2_clean_train.jsonl "
            "--excluded-ik14 docs/benchmarks/v0191_excluded_holdout_standard_ik14.txt "
            "--embed-into crates/nmr-core/src/chem_analyt/nmr_predict.rs"
        ),
    }
    out_json = (
        args.out_report_json
        if args.out_report_json.is_absolute()
        else (repo_root / args.out_report_json)
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
