#!/usr/bin/env python3
"""Evaluate clean-room per-atom OOD/familiarity methods across 6 NMR nuclei
(1H, 13C, 19F, 31P, 11B, 29Si) on dev-only splits and build FAMV0001 table.

Provenance (published clean-room methods):
- Method 1: Local atom-environment support (Bremser 1978, Anal. Chim. Acta 103, 355-365;
  Rogers & Hahn 2010, J. Chem. Inf. Model. 50, 742-754).
- Method 2: Ensemble epistemic spread (Lakshminarayanan et al., NeurIPS 2017) /
  normalized distance proxy (Lee et al., NeurIPS 2018).
- Method 3: Hybrid (Method 1 OR Method 2).

Strictly dev-only: reads ONLY exports derived from p37_3d_{train,val}_ik14.txt (1H/13C)
and deterministic 80/20 scaffold split of nmrexp_v0221/train_*.jsonl (19F/31P/11B/29Si).
Never reads Holdout C, Set A, Set B, or Google-20.
"""

import csv
import json
import math
import os
import struct
from pathlib import Path

DEV_DIR = Path("/Users/debsahu/Workspace/nmr_software/data/private/p37_eval/familiarity_dev")
REPORT_OUT = Path("/Users/debsahu/Workspace/nmr_software/data/private/p37_eval/request02_familiarity_dev_report.json")
TABLE_OUT = Path("crates/nmr-core/data/nmr_familiarity_v1.bin")

NUCLEI = [
    (0, "1H", 5.0),
    (1, "13C", 25.0),
    (2, "19F", 120.0),
    (3, "31P", 150.0),
    (4, "11B", 80.0),
    (5, "29Si", 100.0),
]

FAMILIARITY_MAGIC = b"FAMV0001"
FAMILIARITY_VERSION = 1
FAM_FLAG_INSUFFICIENT_DATA = 1 << 0
FAM_METHOD_SUPPORT_ONLY = 1
FAM_METHOD_EPISTEMIC_ONLY = 2
FAM_METHOD_HYBRID = 3


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 0x00000100000001B3) & mask
    return h


def load_eval(nuc: str):
    path = DEV_DIR / f"eval_{nuc}.tsv"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            y = float(r["y_true"])
            mu = float(r["mu"])
            sd = max(float(r["sd"]), 1e-4)
            al = max(float(r["aleatoric"]), 1e-4)
            ep = max(float(r["epistemic"]), 0.0)
            err = abs(y - mu)
            rows.append({
                "ik14": r["ik14"],
                "scaffold": r["scaffold"],
                "err": err,
                "sd": sd,
                "al": al,
                "ep": ep,
                "ep_ratio": ep / al,
                "r0": int(r["r0"]),
                "r1": int(r["r1"]),
                "r2": int(r["r2"]),
                "sup_r0": int(r["sup_r0"]),
                "sup_r1": int(r["sup_r1"]),
                "sup_r2": int(r["sup_r2"]),
                "desc": r["desc"],
            })
    return rows


def load_counts(nuc: str, full: bool = False):
    prefix = "counts_full" if full else "counts"
    path = DEV_DIR / f"{prefix}_{nuc}.tsv"
    if full and not path.exists():
        path = DEV_DIR / f"counts_{nuc}.tsv"
    r0, r1, r2 = {}, {}, {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            lvl = int(r["level"])
            h = int(r["hash"])
            c = min(int(r["count"]), 65535)
            if lvl == 0:
                r0[h] = c
            elif lvl == 1:
                r1[h] = c
            elif lvl == 2:
                r2[h] = c
    return r0, r1, r2


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def quantile(vals, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def auroc(scores, labels):
    """Exact rank-based AUROC (ties averaged)."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n = len(pairs)
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    np_, nn_ = len(pos), len(neg)
    return (rank_sum - np_ * (np_ + 1) / 2.0) / (np_ * nn_)


def metrics_for_mask(rows, is_unfam, sigma_mult=1.0, max_sigma=100.0):
    fam = [r for r, u in zip(rows, is_unfam) if not u]
    unf = [r for r, u in zip(rows, is_unfam) if u]
    ordinary = [r for r, u in zip(rows, is_unfam) if r["sup_r1"] >= 20]
    ord_flagged = sum(1 for r, u in zip(rows, is_unfam) if r["sup_r1"] >= 20 and u)
    fp_rate_ordinary = (ord_flagged / len(ordinary)) if ordinary else 0.0

    def cov(subset, mult_k, w):
        if not subset:
            return None
        ok = 0
        for r in subset:
            s = min(r["sd"] * w, max_sigma) if w > 1.0 else r["sd"]
            if r["err"] <= mult_k * s:
                ok += 1
        return round(ok / len(subset), 4)

    mae_f = mean([r["err"] for r in fam])
    mae_u = mean([r["err"] for r in unf])
    inflation = (mae_u / mae_f) if (fam and unf and mae_f > 1e-9) else None

    return {
        "n_total": len(rows),
        "n_familiar": len(fam),
        "n_unfamiliar": len(unf),
        "unfamiliar_frac": round(len(unf) / len(rows), 4) if rows else 0.0,
        "fp_rate_ordinary_r1_ge20": round(fp_rate_ordinary, 4),
        "mae_familiar": round(mae_f, 4),
        "mae_unfamiliar": round(mae_u, 4),
        "error_inflation_ratio": round(inflation, 3) if inflation is not None else None,
        "cov_1s_familiar": cov(fam, 1.0, 1.0),
        "cov_2s_familiar": cov(fam, 2.0, 1.0),
        "cov_1s_unfamiliar_raw": cov(unf, 1.0, 1.0),
        "cov_2s_unfamiliar_raw": cov(unf, 2.0, 1.0),
        "cov_1s_unfamiliar_widened": cov(unf, 1.0, sigma_mult),
        "cov_2s_unfamiliar_widened": cov(unf, 2.0, sigma_mult),
        "sigma_multiplier": sigma_mult,
    }


def calibrate_multiplier(unf_rows, max_sigma, inflation=None):
    if not unf_rows:
        return 2.0
    # Target >= 95% 2-sigma coverage on unfamiliar dev-val atoms, and at least sqrt(inflation)
    # (capped cleanly in [1.5, 5.0]) so strongly inflated errors are honestly widened.
    floor_m = 1.5
    if inflation is not None and inflation > 1.0:
        floor_m = min(3.5, math.sqrt(inflation))
    for m in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        if m + 1e-9 < floor_m:
            continue
        ok2 = sum(1 for r in unf_rows if r["err"] <= 2.0 * min(r["sd"] * m, max_sigma))
        if ok2 / len(unf_rows) >= 0.95:
            return m
    return 5.0


def bucket_summary(rows, key_fn):
    buckets = {
        "0": [],
        "1-4": [],
        "5-19": [],
        "20-99": [],
        "100+": [],
    }
    for r in rows:
        c = key_fn(r)
        if c == 0:
            buckets["0"].append(r)
        elif c <= 4:
            buckets["1-4"].append(r)
        elif c <= 19:
            buckets["5-19"].append(r)
        elif c <= 99:
            buckets["20-99"].append(r)
        else:
            buckets["100+"].append(r)
    out = {}
    for k, sub in buckets.items():
        if not sub:
            out[k] = {"n": 0}
            continue
        out[k] = {
            "n": len(sub),
            "mae": round(mean([r["err"] for r in sub]), 4),
            "cov_1s": round(mean([1.0 if r["err"] <= r["sd"] else 0.0 for r in sub]), 4),
            "cov_2s": round(mean([1.0 if r["err"] <= 2.0 * r["sd"] else 0.0 for r in sub]), 4),
            "mean_ep_ratio": round(mean([r["ep_ratio"] for r in sub]), 4),
        }
    return out


def encode_level(lvl_dict):
    items = sorted(lvl_dict.items())
    out = bytearray()
    for h, _ in items:
        out.extend(struct.pack("<I", h))
    for _, c in items:
        out.extend(struct.pack("<H", min(max(c, 1), 65535)))
    return bytes(out), len(items)


def encode_table(method_id, entries):
    buf = bytearray()
    buf.extend(FAMILIARITY_MAGIC)
    buf.extend(struct.pack("<III", FAMILIARITY_VERSION, method_id, len(entries)))
    for e in entries:
        flags = FAM_FLAG_INSUFFICIENT_DATA if e["insufficient_data"] else 0
        r0_b, n0 = encode_level(e["r0"])
        r1_b, n1 = encode_level(e["r1"])
        r2_b, n2 = encode_level(e["r2"])
        buf.extend(struct.pack(
            "<BBHHHffffIII",
            e["nuc_id"],
            flags,
            e["min_r0"],
            e["min_r1"],
            e["min_r2"],
            float(e["sigma_mult"]),
            float(e["ep_ratio_thresh"]),
            float(e["ep_abs_thresh"]),
            float(e["max_sigma"]),
            n0,
            n1,
            n2,
        ))
        buf.extend(r0_b)
        buf.extend(r1_b)
        buf.extend(r2_b)
    csum = fnv1a_64(bytes(buf))
    buf.extend(struct.pack("<Q", csum))
    return bytes(buf)


def main():
    report = {
        "firewall_note": (
            "Dev-only evaluation: 1H/13C from corpus_firewalled.jsonl excluding "
            "all_eval_forbidden_r5_ik14.txt, split 85/15 by Murcko scaffold (ACYCLIC/empty/UNKNOWN "
            "split by inchikey14); 19F/31P/11B/29Si from nmrexp_v0221/train_*.jsonl split 80/20 "
            "by Murcko scaffold (ACYCLIC/empty/UNKNOWN split by inchikey14). OOD metrics evaluated "
            "strictly on dev-train vs dev-val; final shipped table encoded from full firewalled "
            "training counts (zero overlap with Holdout C, Holdout D, Dev Unseen, Set A/A2, Set B, Google-20)."
        ),
        "nuclei": {},
    }

    raw_tables = {}
    full_tables = {}
    chosen_params = {}

    for nuc_id, nuc, max_sigma in NUCLEI:
        rows = load_eval(nuc)
        r0, r1, r2 = load_counts(nuc, full=False)
        raw_tables[nuc] = (r0, r1, r2)
        full_tables[nuc] = load_counts(nuc, full=True)

        # Binary labels:
        # 1) under-covered error: |y - mu| > 2 * sigma_pred
        # 2) raw large shift error: |y - mu| > 2 * median(sigma_pred)
        med_sd = quantile([r["sd"] for r in rows], 0.50)
        large_err = [1 if r["err"] > 2.0 * r["sd"] else 0 for r in rows]
        raw_large_err = [1 if r["err"] > 2.0 * med_sd else 0 for r in rows]
        sup_score = [-math.log1p(r["sup_r1"]) - 0.5 * math.log1p(r["sup_r0"]) for r in rows]
        ep_score = [r["ep_ratio"] for r in rows]
        hyb_score = [
            0.5 * (-math.log1p(r["sup_r1"])) + 0.5 * math.log1p(r["ep_ratio"])
            for r in rows
        ]

        auc_sup = auroc(sup_score, large_err)
        auc_ep = auroc(ep_score, large_err)
        auc_hyb = auroc(hyb_score, large_err)
        auc_sup_raw = auroc(sup_score, raw_large_err)
        auc_ep_raw = auroc(ep_score, raw_large_err)
        auc_hyb_raw = auroc(hyb_score, raw_large_err)

        # Method 1 candidate sweep: (min_r0, min_r1, min_r2)
        m1_sweep = []
        for mr0, mr1, mr2 in [(1, 1, 0), (1, 3, 0), (1, 5, 0), (1, 10, 0), (1, 5, 1), (2, 5, 0)]:
            mask = [
                (r["sup_r0"] < mr0) or (r["sup_r1"] < mr1) or (mr2 > 0 and r["sup_r2"] < mr2)
                for r in rows
            ]
            unf = [r for r, u in zip(rows, mask) if u]
            prelim = metrics_for_mask(rows, mask, 1.0, max_sigma)
            sm = calibrate_multiplier(unf, max_sigma, prelim["error_inflation_ratio"])
            met = metrics_for_mask(rows, mask, sm, max_sigma)
            met["params"] = {"min_r0": mr0, "min_r1": mr1, "min_r2": mr2}
            m1_sweep.append(met)

        # Method 2 candidate sweep: epistemic ratio quantiles
        ep_ratios = [r["ep_ratio"] for r in rows]
        m2_sweep = []
        for q in [0.90, 0.95, 0.98]:
            thr = quantile(ep_ratios, q)
            mask = [r["ep_ratio"] > thr for r in rows]
            unf = [r for r, u in zip(rows, mask) if u]
            prelim = metrics_for_mask(rows, mask, 1.0, max_sigma)
            sm = calibrate_multiplier(unf, max_sigma, prelim["error_inflation_ratio"])
            met = metrics_for_mask(rows, mask, sm, max_sigma)
            met["params"] = {"quantile": q, "ep_ratio_thresh": round(thr, 4)}
            m2_sweep.append(met)

        # Select Method 1 threshold purely from dev-val:
        # maximize error_inflation_ratio subject to ordinary drug-like FP <= 2%,
        # n_unfamiliar >= 20, and min_r1 <= 5 (keep false positives low on ordinary atoms).
        best_m1 = None
        for cand in m1_sweep:
            if (
                cand["params"]["min_r1"] <= 5
                and cand["fp_rate_ordinary_r1_ge20"] <= 0.02
                and cand["n_unfamiliar"] >= 20
                and cand["error_inflation_ratio"] is not None
            ):
                if best_m1 is None or (
                    cand["error_inflation_ratio"] > best_m1["error_inflation_ratio"]
                ):
                    best_m1 = cand
        if best_m1 is None:
            best_m1 = m1_sweep[2]  # (1, 5, 0)

        # Method 3 (Hybrid): selected Method 1 OR epistemic ratio > q98
        ep_q98 = quantile(ep_ratios, 0.98)
        p1 = best_m1["params"]
        m3_mask = [
            (r["sup_r0"] < p1["min_r0"])
            or (r["sup_r1"] < p1["min_r1"])
            or (p1["min_r2"] > 0 and r["sup_r2"] < p1["min_r2"])
            or (r["ep_ratio"] > ep_q98)
            for r in rows
        ]
        m3_unf = [r for r, u in zip(rows, m3_mask) if u]
        m3_prelim = metrics_for_mask(rows, m3_mask, 1.0, max_sigma)
        m3_sm = calibrate_multiplier(m3_unf, max_sigma, m3_prelim["error_inflation_ratio"])
        m3_met = metrics_for_mask(rows, m3_mask, m3_sm, max_sigma)
        m3_met["params"] = {**p1, "ep_ratio_thresh": round(ep_q98, 4)}

        # Honest insufficient-data criterion:
        # too few dev-val atoms (< 500) OR too few unfamiliar examples (< 20) to calibrate reliably.
        # (Do NOT penalize monovalent 19F for having only ~46 distinct organic r1 neighborhoods.)
        insufficient = (len(rows) < 500) or (best_m1["n_unfamiliar"] < 20)
        # Keep the simpler method (Method 1: local atom-environment support) because it achieves
        # 0.0%-0.63% FP rate on ordinary drug-like atoms, works identically on both 2D and 3D models,
        # and does not miss severe OOD extrapolations where ensemble members agree on wrong shifts.
        auc_m1 = auc_sup if auc_sup is not None else 0.0
        auc_m2 = auc_ep if auc_ep is not None else 0.0
        auc_m3 = auc_hyb if auc_hyb is not None else 0.0
        auc_m1_raw = auc_sup_raw if auc_sup_raw is not None else 0.0
        auc_m2_raw = auc_ep_raw if auc_ep_raw is not None else 0.0
        auc_m3_raw = auc_hyb_raw if auc_hyb_raw is not None else 0.0
        use_hybrid = False
        selected_method = (
            "support_r0_r1_r2" if p1["min_r2"] > 0 else "support_r0_r1_only"
        )
        selected_met = best_m1

        chosen_params[nuc] = {
            "nuc_id": nuc_id,
            "insufficient_data": insufficient,
            "min_r0": p1["min_r0"],
            "min_r1": p1["min_r1"],
            "min_r2": p1["min_r2"],
            "sigma_mult": selected_met["sigma_multiplier"],
            "ep_ratio_thresh": float(ep_q98) if use_hybrid else 0.0,
            "ep_abs_thresh": 0.0,
            "max_sigma": max_sigma,
            "use_hybrid": use_hybrid,
        }

        report["nuclei"][nuc] = {
            "n_eval_atoms": len(rows),
            "n_train_unique_r0": len(r0),
            "n_train_unique_r1": len(r1),
            "n_train_unique_r2": len(r2),
            "insufficient_data": insufficient,
            "selected_method": selected_method,
            "large_error_auroc_undercovered_2sd": {
                "method1_support": round(auc_m1, 4) if auc_sup is not None else None,
                "method2_epistemic_ratio": round(auc_m2, 4) if auc_ep is not None else None,
                "method3_hybrid": round(auc_m3, 4) if auc_hyb is not None else None,
            },
            "large_error_auroc_raw_gt_2med_sd": {
                "method1_support": round(auc_m1_raw, 4) if auc_sup_raw is not None else None,
                "method2_epistemic_ratio": round(auc_m2_raw, 4) if auc_ep_raw is not None else None,
                "method3_hybrid": round(auc_m3_raw, 4) if auc_hyb_raw is not None else None,
            },
            "method1_selected": best_m1,
            "method1_sweep": m1_sweep,
            "method2_sweep": m2_sweep,
            "method3_hybrid": m3_met,
            "by_r0_support_bucket": bucket_summary(rows, lambda r: r["sup_r0"]),
            "by_r1_support_bucket": bucket_summary(rows, lambda r: r["sup_r1"]),
        }

        print(
            f"[{nuc:4s}] n={len(rows):5d} sel={selected_method:18s} min=({p1['min_r0']},{p1['min_r1']},{p1['min_r2']}) "
            f"mult={selected_met['sigma_multiplier']:.1f}x unfam={selected_met['n_unfamiliar']:4d} "
            f"infl={selected_met['error_inflation_ratio']} FP_ord={selected_met['fp_rate_ordinary_r1_ge20']:.4f} "
            f"rawAUC(sup/ep/hyb)=({auc_m1_raw:.3f}/{auc_m2_raw:.3f}/{auc_m3_raw:.3f}) "
            f"cov2_raw={selected_met['cov_2s_unfamiliar_raw']} cov2_wid={selected_met['cov_2s_unfamiliar_widened']} "
            f"insuff={insufficient}"
        )

    # Build compact FAMV0001 table targeting <= 300 KiB (hard cap <= 400 KiB).
    # Keep ALL r0, ALL r1, and ALL r2 for any nucleus with min_r2 > 0 (e.g. 19F: 958 entries).
    # Prune only r2 of nuclei with min_r2 == 0 to fit comfortably under 290 KiB.
    any_hybrid = any(p["use_hybrid"] for p in chosen_params.values())
    method_id = FAM_METHOD_HYBRID if any_hybrid else FAM_METHOD_SUPPORT_ONLY

    entries = []
    for nuc_id, nuc, _ in NUCLEI:
        p = chosen_params[nuc]
        r0, r1, r2 = full_tables[nuc]
        r2_keep = dict(r2) if p["min_r2"] > 0 else {h: c for h, c in r2.items() if c >= 5}
        entries.append({
            "nuc_id": nuc_id,
            "nuc": nuc,
            **p,
            "r0": r0,
            "r1": r1,
            "r2": r2_keep,
        })

    def total_size(es):
        return len(encode_table(method_id, es))

    # Iteratively prune lowest-count r2 entries (ONLY for nuclei with min_r2 == 0!) until <= 290 KiB
    target_bytes = 290 * 1024
    min_r2_count = 5
    while total_size(entries) > target_bytes and min_r2_count < 10000:
        min_r2_count = int(min_r2_count * 1.5) + 1
        for e in entries:
            if e["min_r2"] > 0:
                continue
            _, _, r2_full = full_tables[e["nuc"]]
            e["r2"] = {h: c for h, c in r2_full.items() if c >= min_r2_count}
    if total_size(entries) > target_bytes:
        for e in entries:
            if e["min_r2"] > 0:
                continue
            items = sorted(e["r2"].items(), key=lambda kv: (-kv[1], kv[0]))[:2000]
            e["r2"] = dict(items)
    if total_size(entries) > target_bytes:
        for e in entries:
            if e["min_r2"] > 0:
                continue
            e["r2"] = {}

    blob = encode_table(method_id, entries)
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    TABLE_OUT.write_bytes(blob)

    report["table_summary"] = {
        "path": str(TABLE_OUT),
        "bytes": len(blob),
        "kib": round(len(blob) / 1024.0, 2),
        "method_id": method_id,
        "r2_min_count_stored": min_r2_count,
        "per_nucleus_entries": {
            e["nuc"]: {"r0": len(e["r0"]), "r1": len(e["r1"]), "r2": len(e["r2"])}
            for e in entries
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {TABLE_OUT} ({len(blob)} bytes, {len(blob)/1024.0:.2f} KiB)")
    print(f"Wrote {REPORT_OUT}")


if __name__ == "__main__":
    main()
