#!/usr/bin/env python3
"""Reproducible tuning & ablation script for the S2 HOSE-vs-GNN disagreement guard.

Strictly operates on `inner_val_clean` (`3,482` non-peptide NMRShiftDB2 records
excluding the `96` unique `InChIKey-14` present in `NMRexp` candidate JSONLs).
Never reads `Holdout C`, `test_300`, or `google_nmr_20`.

Private / external inputs required (not bundled in git):
- `--evidence-dir`: `v0194_evidence/` directory containing `prod_run_outputs/`,
  `features/t27_10_arm2_v0193`, and helper scripts in `scripts/`.
- `--prereg-json`: `v0194_preregistration.json`.
- `--weak-dir`: curated `NMRexp` directory containing `c13_candidates.jsonl`
  and `h1_candidates.jsonl` (for excluding overlap keys from `inner_val`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.stats as st
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
T5_NU = 5.0
T5_Q95 = float(st.t.ppf(0.975, df=T5_NU))


def t5_nll(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    return float(-st.t.logpdf(y, df=T5_NU, loc=mu, scale=np.maximum(sd, 1e-6)).mean())


def t5_cov95(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    return float(np.mean(np.abs(y - mu) <= T5_Q95 * np.maximum(sd, 1e-6)))


def apply_guard(
    mu_g: np.ndarray,
    al_v: np.ndarray,
    ep_v: np.ndarray,
    has_hit: np.ndarray,
    mu_h: np.ndarray,
    sd_raw: np.ndarray,
    cnt_h: np.ndarray,
    lv_h: np.ndarray,
    is_ch: np.ndarray,
    is_novel: np.ndarray,
    nucleus: str,
    p: Dict[str, Any],
    mode: str,
    p1: Optional[float] = None,
    p2: Optional[float] = None,
    z_reject: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if nucleus == "13C":
        sd_g = np.sqrt((p["c13_s_al"] ** 2) * al_v + (p["c13_s_ep"] ** 2) * ep_v)
        sd_g_sc = np.clip(sd_g * p["c13_gnn_sd_scale"], 1e-4, 100.0)
        ds = float(p["c13_disagree_scale"])
        s_hh = float(p["c13_s_hose_hit"])
        s_nov = np.full(len(mu_g), float(p["c13_s_novel"]), dtype=np.float64)
        sp_map = {6: 1.3, 5: 2.0, 4: 3.2}
        sigma_floor = 0.70
        lo, hi, s_lo, s_hi = -100.0, 300.0, 0.10, 25.0
    else:
        sal = np.where(is_ch, float(p["h1_ch_s_al"]), float(p["h1_xh_s_al"]))
        sep = np.where(is_ch, float(p["h1_ch_s_ep"]), float(p["h1_xh_s_ep"]))
        sd_g = np.sqrt((sal ** 2) * al_v + (sep ** 2) * ep_v)
        sd_g_sc = np.clip(sd_g * float(p["h1_gnn_sd_scale"]), 1e-4, 100.0)
        ds = float(p["h1_disagree_scale"])
        s_hh = float(p["h1_s_hose_hit"])
        s_nov = np.where(is_ch, float(p["h1_ch_s_novel"]), float(p["h1_xh_s_novel"]))
        sp_map = {6: 0.12, 5: 0.18, 4: 0.28}
        sigma_floor = 0.05
        lo, hi, s_lo, s_hi = -20.0, 25.0, 0.02, 5.0

    mu_out = mu_g.copy()
    sd_out = sd_g_sc.copy()
    used_hose = np.zeros(len(mu_g), dtype=bool)
    z_all = np.zeros(len(mu_g), dtype=np.float64)
    var_h_all = np.zeros(len(mu_g), dtype=np.float64)

    hh = has_hit.astype(bool)
    if np.any(hh):
        nv = cnt_h[hh].astype(np.float64)
        lvv = lv_h[hh]
        sdr = sd_raw[hh]
        sp = np.array([sp_map[int(lv)] for lv in lvv], dtype=np.float64)
        nu0 = 2.0
        var_h = (
            ((nv - 1.0) * (sdr ** 2) + nu0 * (sp ** 2)) / (nv - 1.0 + nu0)
        ) * (1.0 + 1.0 / nv) + (sigma_floor ** 2)
        var_h = np.clip(var_h, 1e-6, 1e4)
        var_h_all[hh] = var_h

        mg = mu_g[hh]
        mh = mu_h[hh]
        sg = sd_g_sc[hh]
        diff = mg - mh
        z = np.abs(diff) / np.sqrt(sg * sg + var_h)
        z_all[hh] = z

        if mode == "none":
            r = np.ones_like(z)
            keep = np.ones_like(z, dtype=bool)
        elif mode == "hard":
            assert p1 is not None
            keep = np.isfinite(z) & (z <= p1)
            r = np.where(keep, 1.0, 0.0)
        elif mode == "student_t":
            assert p1 is not None
            r = p1 / (p1 + z * z)
            keep = np.isfinite(z) & ((z <= z_reject) if z_reject is not None else True)
            r = np.where(keep, r, 0.0)
        elif mode == "gated_student_t":
            assert p1 is not None and p2 is not None
            r = np.where(z <= p1, 1.0, p2 / (p2 + (z - p1) ** 2))
            keep = np.isfinite(z) & ((z <= z_reject) if z_reject is not None else True)
            r = np.where(keep, r, 0.0)
        else:
            raise ValueError(f"Unknown guard mode: {mode}")

        inv_g = 1.0 / (sg * sg)
        inv_h_eff = (1.0 / var_h) * r
        inv_sum = inv_g + inv_h_eff
        w_g = inv_g / inv_sum
        w_h = inv_h_eff / inv_sum
        mu_f = w_g * mg + w_h * mh
        var_f = (1.0 / inv_sum) + ds * w_g * w_h * (diff * diff)
        sd_f = np.sqrt(np.maximum(var_f, 1e-8)) * s_hh
        mu_out[hh] = np.where(keep, mu_f, mg)
        sd_out[hh] = np.where(keep, sd_f, sg)
        used_hose[hh] = keep & (r > 0.0)

    sd_out = np.where(is_novel, sd_out * s_nov, sd_out)
    return (
        np.clip(mu_out, lo, hi),
        np.clip(sd_out, s_lo, s_hi),
        used_hose,
        z_all,
        sd_g_sc,
        var_h_all,
    )


def summarize_z_bands(
    y: np.ndarray,
    mu_g: np.ndarray,
    mu_h: np.ndarray,
    mu_b: np.ndarray,
    mu_a: np.ndarray,
    has_hit: np.ndarray,
    z: np.ndarray,
    nucleus: str,
) -> List[Dict[str, Any]]:
    hh = has_hit.astype(bool)
    err_g = np.abs(y - mu_g)
    err_h = np.abs(y - mu_h)
    bins = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 1000.0]
    rows: List[Dict[str, Any]] = []
    print(f"\n=== {nucleus} Disagreement Bands (inner_val_clean, HOSE hits={int(hh.sum())}/{len(y)}) ===")
    print(f"{'z band':>13s} | {'n':>6s} | {'GNN MAE':>7s} | {'HOSE MAE':>8s} | {'Before':>7s} | {'After':>7s} | {'GNN wins':>8s}")
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = hh & (z >= lo) & (z < hi)
        n = int(m.sum())
        if n == 0:
            continue
        gm = float(err_g[m].mean())
        hm = float(err_h[m].mean())
        bm = float(np.abs(y[m] - mu_b[m]).mean())
        am = float(np.abs(y[m] - mu_a[m]).mean())
        gw = float(np.mean(err_g[m] < err_h[m]) * 100.0)
        print(f"[{lo:4.1f}, {hi:5.1f}) | {n:6d} | {gm:7.4f} | {hm:8.4f} | {bm:7.4f} | {am:7.4f} | {gw:7.1f}%")
        rows.append(
            {
                "z_lo": lo,
                "z_hi": hi,
                "n": n,
                "gnn_mae": gm,
                "hose_mae": hm,
                "before_mae": bm,
                "after_mae": am,
                "gnn_win_pct": gw,
            }
        )
    return rows


CANDIDATE_GRID: Sequence[Tuple[str, str, Optional[float], Optional[float], Optional[float]]] = (
    ("none (baseline)", "none", None, None, None),
    ("hard z<=2.0", "hard", 2.0, None, None),
    ("hard z<=2.5", "hard", 2.5, None, None),
    ("hard z<=3.0", "hard", 3.0, None, None),
    ("hard z<=3.5", "hard", 3.5, None, None),
    ("hard z<=4.0", "hard", 4.0, None, None),
    ("student_t nu=5 z_rej=4", "student_t", 5.0, None, 4.0),
    ("student_t nu=2 z_rej=4", "student_t", 2.0, None, 4.0),
    ("student_t nu=1 z_rej=4", "student_t", 1.0, None, 4.0),
    ("gated_st k=1.0 nu=1 z_rej=4", "gated_student_t", 1.0, 1.0, 4.0),
    ("gated_st k=1.0 nu=1 z_rej=3.5", "gated_student_t", 1.0, 1.0, 3.5),
    ("gated_st k=1.5 nu=1 z_rej=4", "gated_student_t", 1.5, 1.0, 4.0),
    ("gated_st k=2.0 nu=1 z_rej=4", "gated_student_t", 2.0, 1.0, 4.0),
)

# Selection rule:
# 1. Keep exact Spec 26 §3.1 inverse-variance fusion for concordant hits (z <= 1.0)
#    so legitimate HOSE matches remain unperturbed (`hard z<=4.0` or `gated_st` with
#    k >= 1.0).
# 2. Use z_reject = 4.0 (chosen conservatively over z_reject = 3.5, which is marginally
#    better on 13C MAE at 1.0558 vs 1.0560; both preserve all three 1H hits in
#    z in [3.0, 3.5) and reject only 1 1H atom).
# 3. Among eligible candidates, choose the lowest 13C MAE and Student-t(nu=5) NLL
#    with 13C and 1H Student-t(nu=5) 95% coverage within 0.05 percentage points of
#    baseline.
SELECTED_CONFIG = ("gated_st k=1.0 nu=1 z_rej=4", "gated_student_t", 1.0, 1.0, 4.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tune/ablate S2 HOSE-vs-GNN guard strictly on inner_val_clean.")
    ap.add_argument("--evidence-dir", type=pathlib.Path, required=True)
    ap.add_argument("--prereg-json", type=pathlib.Path, required=True)
    ap.add_argument("--weak-dir", type=pathlib.Path, required=True)
    ap.add_argument(
        "--bundle",
        type=pathlib.Path,
        default=REPO_ROOT / "crates/nmr-core/data/nmr_gnn_v2.bin",
    )
    ap.add_argument(
        "--onmr",
        type=pathlib.Path,
        default=REPO_ROOT / "crates/nmr-core/data/nmr_hose_v2.onmr",
    )
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ev_dir = args.evidence_dir.resolve()
    weak_dir = args.weak_dir.resolve()
    for p in (REPO_ROOT / "scripts", ev_dir / "scripts", ev_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import build_nmr_shift_models as base
    import export_and_verify_fold0_leg2 as leg2_pack
    import rescore_leg2_fuse_m6 as rescore
    import train_nmrexp_h1c13_cotrain as cotrain
    import train_v0194_leg2_prod as prod

    t0 = time.time()
    prod.configure_lib_paths()
    prereg = json.loads(args.prereg_json.resolve().read_text(encoding="utf-8"))
    state = prod.assert_prereg_splits_and_seeds(prereg, verify_qm9=False)
    ds = state["ds"]
    train_gold_idx = list(state["train_prod_idx"])
    inner_val_idx = list(state["inner_val_non_pep_idx"])
    weak_iks = cotrain.load_weak_overlap_keys(weak_dir)
    inner_val_clean = [
        i for i in inner_val_idx if str(ds.records[i].get("inchikey14", "")).strip() not in weak_iks
    ]
    print(f"Loaded inner_val_clean={len(inner_val_clean)} (from {len(inner_val_idx)})", flush=True)

    meta, members, _, _ = leg2_pack.decode_leg2_v2_bundle(args.bundle.resolve().read_bytes())
    cal = {k: float(v) if isinstance(v, (int, float)) else v for k, v in meta["uncertainty_calibration"].items()}
    pruned_tbl = base.read_onmr_tables(args.onmr.resolve())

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
    hc = rescore.rust_lookup_for_fusion(ds, inner_val_clean, pruned_tbl, "13C", np.ones(len(yc), dtype=bool))
    hh = rescore.rust_lookup_for_fusion(ds, inner_val_clean, pruned_tbl, "1H", is_ch)

    datasets = {
        "13C": (yc, muc, alc, epc, hc, np.ones(len(yc), dtype=bool), nov_c, 0.05),
        "1H": (yh, muh, alh, eph, hh, is_ch, nov_h, 0.005),
    }

    report: Dict[str, Any] = {
        "inner_val_clean_records": len(inner_val_clean),
        "selected": {
            "label": SELECTED_CONFIG[0],
            "mode": SELECTED_CONFIG[1],
            "z_safe": SELECTED_CONFIG[2],
            "nu": SELECTED_CONFIG[3],
            "z_reject": SELECTED_CONFIG[4],
        },
        "nuclei": {},
    }

    for nuc, (y, mg, al, ep, hose, ch_mask, nov_mask, wl_tol) in datasets.items():
        mu0, sd0, _, z0, _, _ = apply_guard(
            mg, al, ep, hose["has_hit"], hose["mu_h"], hose["sd_h"], hose["cnt_h"], hose["lv_h"],
            ch_mask, nov_mask, nuc, cal, "none",
        )
        mu_sel, sd_sel, _, _, _, _ = apply_guard(
            mg, al, ep, hose["has_hit"], hose["mu_h"], hose["sd_h"], hose["cnt_h"], hose["lv_h"],
            ch_mask, nov_mask, nuc, cal, SELECTED_CONFIG[1], SELECTED_CONFIG[2], SELECTED_CONFIG[3], SELECTED_CONFIG[4],
        )
        bands = summarize_z_bands(y, mg, hose["mu_h"], mu0, mu_sel, hose["has_hit"], z0, nuc)

        err0 = np.abs(y - mu0)
        grid_rows: List[Dict[str, Any]] = []
        print(f"\n=== {nucleus_hdr(nuc)} Guard Ablation Grid (inner_val_clean, n={len(y)}) ===")
        print(f"{'config':>30s} | {'MAE':>7s} | {'RMSE':>7s} | {'NLL':>7s} | {'t5-95%':>6s} | {'W/L':>9s} | {'rej':>4s}")
        for label, mode, p1, p2, zr in CANDIDATE_GRID:
            mu, sd, uh, _, _, _ = apply_guard(
                mg, al, ep, hose["has_hit"], hose["mu_h"], hose["sd_h"], hose["cnt_h"], hose["lv_h"],
                ch_mask, nov_mask, nuc, cal, mode, p1, p2, zr,
            )
            mae = float(np.mean(np.abs(y - mu)))
            rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
            nll = t5_nll(y, mu, sd)
            cov = t5_cov95(y, mu, sd) * 100.0
            chg = np.abs(mu - mu0) > wl_tol
            wins = int(np.sum(np.abs(y[chg] - mu[chg]) < err0[chg]))
            losses = int(np.sum(np.abs(y[chg] - mu[chg]) > err0[chg]))
            rej = int(np.sum(hose["has_hit"].astype(bool)) - int(uh.sum()))
            wl_s = f"{wins}/{losses}" if mode != "none" else "-"
            mark = " *" if label == SELECTED_CONFIG[0] else ""
            print(f"{label:>30s} | {mae:7.4f} | {rmse:7.4f} | {nll:7.4f} | {cov:5.2f}% | {wl_s:>9s} | {rej:4d}{mark}")
            grid_rows.append(
                {
                    "label": label,
                    "mae": mae,
                    "rmse": rmse,
                    "t5_nll": nll,
                    "t5_cov95_pct": cov,
                    "wins": wins,
                    "losses": losses,
                    "rejected": rej,
                }
            )
        report["nuclei"][nuc] = {"z_bands": bands, "grid": grid_rows}

    c_rows = {r["label"]: r for r in report["nuclei"]["13C"]["grid"]}
    h_rows = {r["label"]: r for r in report["nuclei"]["1H"]["grid"]}
    c_base_cov = c_rows["none (baseline)"]["t5_cov95_pct"]
    h_base_cov = h_rows["none (baseline)"]["t5_cov95_pct"]
    eligible = []
    for label, mode, p1, p2, zr in CANDIDATE_GRID:
        exact_z_le_1 = (
            (mode == "hard" and p1 is not None and p1 >= 1.0)
            or (mode == "gated_student_t" and p1 is not None and p1 >= 1.0)
        )
        uses_z_rej_4 = (
            (mode == "hard" and p1 == 4.0)
            or (mode == "gated_student_t" and zr == 4.0)
        )
        cov_ok = (
            abs(c_rows[label]["t5_cov95_pct"] - c_base_cov) <= 0.05
            and abs(h_rows[label]["t5_cov95_pct"] - h_base_cov) <= 0.05
        )
        if exact_z_le_1 and uses_z_rej_4 and cov_ok:
            eligible.append((c_rows[label]["mae"], c_rows[label]["t5_nll"], label))
    assert eligible, "No candidate satisfied the S2 selection rule"
    eligible.sort()
    chosen_label = eligible[0][2]
    assert chosen_label == SELECTED_CONFIG[0], (
        f"Selection rule picked {chosen_label!r}, expected {SELECTED_CONFIG[0]!r}"
    )
    print(
        f"\nSELECTED_CONFIG verified by rule: {chosen_label} "
        f"(13C MAE={c_rows[chosen_label]['mae']:.4f}, NLL={c_rows[chosen_label]['t5_nll']:.4f}, "
        f"eligible={len(eligible)})",
        flush=True,
    )

    if args.out_json:
        args.out_json.resolve().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out_json}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


def nucleus_hdr(nuc: str) -> str:
    return nuc


if __name__ == "__main__":
    main()
