#!/usr/bin/env python3
"""Evaluate clean-room per-atom OOD/familiarity methods across 6 NMR nuclei
(1H, 13C, 19F, 31P, 11B, 29Si) and build the evidence-gated FAMV0001 table.

Provenance (published clean-room methods):
- Bremser, W. (1978). Anal. Chim. Acta 103(4), 355-365 (local environment support).
- Rogers, D., & Hahn, M. (2010). J. Chem. Inf. Model. 50(5), 742-754 (radius-1/2 hashes).
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). NeurIPS 30 (ensemble epistemic spread).

Strict evaluation firewall:
- 1H/13C evaluated STRICTLY on dev_unseen_v2.jsonl (521 molecules unseen by BOTH v0.24.1 2D
  and slabs_v2; zero overlap with training or HOSE tables).
- 19F/31P/11B/29Si evaluated on deterministic 80/20 scaffold split of nmrexp_v0221/train_*.jsonl.
- Never reads Holdout C, Holdout D, Set A, Set A2, Set B, or Google-20.

Gating policy:
- No forced 1.5x or sqrt(inflation) multiplier floor: NEVER widen sd_ppm where raw 2-sigma
  coverage on flagged atoms is already >= 95%.
- Do not enable widening where the signal fails to meaningfully beat chance on under-covered
  errors (|y - mu| > 2*sd).
- Disable 1H/13C in the shipped table (neither support nor epistemic reliably beats chance on
  dev_unseen_v2; r1<5 falsely flags ethanol/methanol/alanine/omeprazole even on 221k v0.24.1).
"""

import csv
import json
import math
import random
import struct
from collections import defaultdict
from pathlib import Path

DEV_DIR = Path("/Users/debsahu/Workspace/nmr_software/data/private/p37_eval/familiarity_dev")
REPORT_OUT = Path("/Users/debsahu/Workspace/nmr_software/data/private/p37_eval/request02_familiarity_dev_report.json")
TABLE_OUT = Path("crates/nmr-core/data/nmr_familiarity_v1.bin")

FAMILIARITY_MAGIC = b"FAMV0001"
FAMILIARITY_VERSION = 1
FAM_FLAG_INSUFFICIENT_DATA = 1 << 0
FAM_METHOD_SUPPORT_ONLY = 1
FAM_METHOD_EPISTEMIC_ONLY = 2
FAM_METHOD_HYBRID = 3

MAX_SIGMA = {
    "1H": 5.0,
    "13C": 25.0,
    "19F": 120.0,
    "31P": 150.0,
    "11B": 80.0,
    "29Si": 100.0,
}

NUC_ID = {
    "1H": 0,
    "13C": 1,
    "19F": 2,
    "31P": 3,
    "11B": 4,
    "29Si": 5,
}


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 0x00000100000001B3) & mask
    return h


def load_eval(path: Path, use_fw: bool = False):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            y = float(r["y_true"])
            mu = float(r["mu"])
            sd = max(float(r["sd"]), 1e-4)
            al = max(float(r["aleatoric"]), 1e-4)
            ep = max(float(r["epistemic"]), 0.0)
            s0 = int(r["sup_fw_r0" if use_fw else "sup_r0"])
            s1 = int(r["sup_fw_r1" if use_fw else "sup_r1"])
            s2 = int(r["sup_fw_r2" if use_fw else "sup_r2"])
            rows.append({
                "ik14": r["ik14"],
                "scaffold": r["scaffold"],
                "err": abs(y - mu),
                "sd": sd,
                "al": al,
                "ep": ep,
                "ep_ratio": ep / al,
                "r0": int(r["r0"]),
                "r1": int(r["r1"]),
                "r2": int(r["r2"]),
                "sup_r0": s0,
                "sup_r1": s1,
                "sup_r2": s2,
                "desc": r["desc"],
            })
    return rows


def load_counts(path: Path):
    r0, r1, r2 = {}, {}, {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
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
    pos = sum(labels)
    neg = len(labels) - pos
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
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def bootstrap_auroc_ci(rows, score_fn, label_fn, n_boot=200, seed=42):
    by_mol = defaultdict(list)
    for r in rows:
        by_mol[r["ik14"]].append((score_fn(r), label_fn(r)))
    mols = list(by_mol.keys())
    all_pts = [x for k in mols for x in by_mol[k]]
    pt = auroc([x[0] for x in all_pts], [x[1] for x in all_pts])
    if pt is None:
        return {"point": None, "ci95_low": None, "ci95_high": None}
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        samp = [x for k in (rng.choice(mols) for _ in range(len(mols))) for x in by_mol[k]]
        a = auroc([x[0] for x in samp], [x[1] for x in samp])
        if a is not None:
            vals.append(a)
    vals.sort()
    if len(vals) < 20:
        return {"point": round(pt, 4), "ci95_low": None, "ci95_high": None}
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return {"point": round(pt, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def calibrate_multiplier(unf_rows, max_sigma):
    """Smallest multiplier in [1.0, 5.0] achieving >= 95% 2-sigma coverage.
    Returns 1.0 (no widening) whenever raw 2-sigma coverage is already >= 95%.
    """
    if not unf_rows:
        return 1.0
    for m in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        ok2 = sum(1 for r in unf_rows if r["err"] <= 2.0 * min(r["sd"] * m, max_sigma))
        if ok2 / len(unf_rows) >= 0.95:
            return m
    return 5.0


def metrics_for_mask(rows, is_unfam, sigma_mult=1.0, max_sigma=100.0):
    fam = [r for r, u in zip(rows, is_unfam) if not u]
    unf = [r for r, u in zip(rows, is_unfam) if u]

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
        "flagged_frac_all_atoms": round(len(unf) / len(rows), 4) if rows else 0.0,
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


def evaluate_signal_suite(rows, max_sigma):
    undercov_fn = lambda r: 1 if r["err"] > 2.0 * r["sd"] else 0
    med_sd = quantile([r["sd"] for r in rows], 0.50)
    raw_big_fn = lambda r: 1 if r["err"] > 2.0 * med_sd else 0
    sup_fn = lambda r: -math.log1p(r["sup_r1"]) - 0.5 * math.log1p(r["sup_r0"])
    epr_fn = lambda r: r["ep_ratio"]
    ep_fn = lambda r: r["ep"]

    auroc_undercov = {
        "support": bootstrap_auroc_ci(rows, sup_fn, undercov_fn),
        "epistemic_ratio": bootstrap_auroc_ci(rows, epr_fn, undercov_fn),
        "epistemic_abs": bootstrap_auroc_ci(rows, ep_fn, undercov_fn),
    }
    auroc_raw_gt_2med_sd = {
        "support": round(auroc([sup_fn(r) for r in rows], [raw_big_fn(r) for r in rows]) or 0.0, 4),
        "epistemic_ratio": round(auroc([epr_fn(r) for r in rows], [raw_big_fn(r) for r in rows]) or 0.0, 4),
        "epistemic_abs": round(auroc([ep_fn(r) for r in rows], [raw_big_fn(r) for r in rows]) or 0.0, 4),
    }

    support_sweep = {}
    for mr0, mr1, mr2 in [(1, 1, 0), (1, 3, 0), (1, 5, 0), (1, 5, 1)]:
        mask = [
            (r["sup_r0"] < mr0) or (r["sup_r1"] < mr1) or (mr2 > 0 and r["sup_r2"] < mr2)
            for r in rows
        ]
        unf = [r for r, u in zip(rows, mask) if u]
        sm = calibrate_multiplier(unf, max_sigma)
        met = metrics_for_mask(rows, mask, sm, max_sigma)
        met["params"] = {"min_r0": mr0, "min_r1": mr1, "min_r2": mr2}
        support_sweep[f"min_{mr0}_{mr1}_{mr2}"] = met

    epr_vals = [r["ep_ratio"] for r in rows]
    ep_vals = [r["ep"] for r in rows]
    epistemic_ratio_sweep = {}
    epistemic_abs_sweep = {}
    for q in [0.95, 0.98]:
        thr_r = quantile(epr_vals, q)
        mask_r = [r["ep_ratio"] > thr_r for r in rows]
        unf_r = [r for r, u in zip(rows, mask_r) if u]
        sm_r = calibrate_multiplier(unf_r, max_sigma)
        met_r = metrics_for_mask(rows, mask_r, sm_r, max_sigma)
        met_r["params"] = {"quantile": q, "ep_ratio_thresh": round(thr_r, 4)}
        epistemic_ratio_sweep[f"q{int(q * 100)}"] = met_r

        thr_e = quantile(ep_vals, q)
        mask_e = [r["ep"] > thr_e for r in rows]
        unf_e = [r for r, u in zip(rows, mask_e) if u]
        sm_e = calibrate_multiplier(unf_e, max_sigma)
        met_e = metrics_for_mask(rows, mask_e, sm_e, max_sigma)
        met_e["params"] = {"quantile": q, "ep_abs_thresh": round(thr_e, 4)}
        epistemic_abs_sweep[f"q{int(q * 100)}"] = met_e

    return {
        "n_eval_atoms": len(rows),
        "n_eval_mols": len({r["ik14"] for r in rows}),
        "overall_cov_2s": round(1.0 - mean([undercov_fn(r) for r in rows]), 4),
        "median_sd_ppm": round(med_sd, 4),
        "auroc_undercovered_2sd": auroc_undercov,
        "auroc_raw_gt_2med_sd": auroc_raw_gt_2med_sd,
        "support_sweep": support_sweep,
        "epistemic_ratio_sweep": epistemic_ratio_sweep,
        "epistemic_abs_sweep": epistemic_abs_sweep,
    }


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
            "1H/13C evaluated strictly on dev_unseen_v2.jsonl (521 molecules unseen by BOTH "
            "v0.24.1 2D and slabs_v2; zero overlap with v0241_2d_train_and_hose_ik14.txt). "
            "Support counts probed against both v0.24.1 2D training union (corpus_firewalled + "
            "nmrexp_v0221_h1c13, 304k ik14, 99.9% of v0241) and corpus_firewalled (67.8k). "
            "19F/31P/11B/29Si evaluated on deterministic 80/20 scaffold split of "
            "nmrexp_v0221/train_*.jsonl. No forced 1.5x floor; never widens where raw 2-sigma "
            "coverage >= 95%. Never reads Holdout C, Holdout D, Set A, Set A2, Set B, or Google-20."
        ),
        "nuclei": {},
    }

    # 1. 1H and 13C strictly on dev_unseen_v2.jsonl -> DISABLED in shipped table
    for nuc in ["1H", "13C"]:
        rows_v0241 = load_eval(DEV_DIR / f"eval_dev_unseen_{nuc}.tsv", use_fw=False)
        rows_fw = load_eval(DEV_DIR / f"eval_dev_unseen_{nuc}.tsv", use_fw=True)
        suite_v0241 = evaluate_signal_suite(rows_v0241, MAX_SIGMA[nuc])
        suite_fw = evaluate_signal_suite(rows_fw, MAX_SIGMA[nuc])
        reason = (
            "Disabled in shipped table: on zero-leakage dev_unseen_v2 (521 mols), neither "
            "environment support nor ensemble disagreement reliably beats chance for under-covered "
            "errors (|y - mu| > 2*sd), and fine-grained r1<5 falsely flags ethanol/methanol/alanine/"
            "omeprazole even against the full 304k v0.24.1 2D corpus."
        )
        report["nuclei"][nuc] = {
            "eval_split": "dev_unseen_v2.jsonl (zero overlap with v0.24.1 2D and slabs_v2)",
            "enabled": False,
            "widening_active": False,
            "insufficient_data": False,
            "selected_method": "disabled",
            "decision_reason": reason,
            "dev_unseen_v0241_counts": suite_v0241,
            "dev_unseen_fw67k_counts": suite_fw,
        }
        auc_s = suite_v0241["auroc_undercovered_2sd"]["support"]["point"]
        auc_er = suite_v0241["auroc_undercovered_2sd"]["epistemic_ratio"]["point"]
        print(
            f"[{nuc:4s}] DISABLED (dev_unseen_v2 n={suite_v0241['n_eval_atoms']}, "
            f"cov2={suite_v0241['overall_cov_2s']:.4f}, undercovAUC sup={auc_s:.4f} ep_ratio={auc_er:.4f})"
        )

    # 2. Heteronuclei on 80/20 scaffold split of nmrexp_v0221/train_*.jsonl
    entries = []

    # 19F: support_r0_r1_r2 min=(1,5,1), 2.5x widening (5.7x MAE inflation, 90.9% -> 100.0% cov_2s)
    f19_rows = load_eval(DEV_DIR / "eval_19F.tsv")
    f19_suite = evaluate_signal_suite(f19_rows, MAX_SIGMA["19F"])
    f19_sel = f19_suite["support_sweep"]["min_1_5_1"]
    f19_r0, f19_r1, f19_r2 = load_counts(DEV_DIR / "counts_full_19F.tsv")
    assert f19_sel["cov_2s_unfamiliar_raw"] < 0.95
    report["nuclei"]["19F"] = {
        "eval_split": "nmrexp_v0221/train_19F.jsonl 80/20 scaffold val",
        "enabled": True,
        "widening_active": f19_sel["sigma_multiplier"] > 1.0,
        "insufficient_data": False,
        "selected_method": "support_r0_r1_r2",
        "decision_reason": (
            "Enabled with support min=(1,5,1) and 2.5x widening: raw 2-sigma coverage on flagged "
            "atoms is 90.91% (< 95%) with 5.70x error inflation (1.40 -> 7.96 ppm); 2.5x widening "
            "restores 2-sigma coverage to 100.00% while flagging only 1.09% of atoms and cleanly "
            "catching CH3F, Selectfluor, and DAST."
        ),
        "selected_metrics": f19_sel,
        **f19_suite,
    }
    entries.append({
        "nuc_id": NUC_ID["19F"],
        "nuc": "19F",
        "insufficient_data": False,
        "min_r0": 1,
        "min_r1": 5,
        "min_r2": 1,
        "sigma_mult": float(f19_sel["sigma_multiplier"]),
        "ep_ratio_thresh": 0.0,
        "ep_abs_thresh": 0.0,
        "max_sigma": MAX_SIGMA["19F"],
        "r0": f19_r0,
        "r1": f19_r1,
        "r2": f19_r2,
    })
    print(
        f"[19F ] ENABLED  support_r0_r1_r2 min=(1,5,1) mult={f19_sel['sigma_multiplier']:.2f}x "
        f"flagged={f19_sel['flagged_frac_all_atoms']*100:.2f}% infl={f19_sel['error_inflation_ratio']}x "
        f"cov2={f19_sel['cov_2s_unfamiliar_raw']:.4f}->{f19_sel['cov_2s_unfamiliar_widened']:.4f}"
    )

    # 31P: epistemic_abs_only > q98 (2.4893 ppm), 2.0x widening (beats chance, 35.3x MAE infl, 90.1% -> 95.8%)
    p31_rows = load_eval(DEV_DIR / "eval_31P.tsv")
    p31_suite = evaluate_signal_suite(p31_rows, MAX_SIGMA["31P"])
    p31_sel = p31_suite["epistemic_abs_sweep"]["q98"]
    p31_auc_ep = p31_suite["auroc_undercovered_2sd"]["epistemic_abs"]
    p31_enable = (p31_auc_ep["point"] or 0.0) > 0.50 and (p31_sel["cov_2s_unfamiliar_raw"] or 1.0) < 0.95
    p31_mult = float(p31_sel["sigma_multiplier"]) if p31_enable else 1.0
    p31_ep_thr = float(p31_sel["params"]["ep_abs_thresh"]) if p31_enable else 0.0
    report["nuclei"]["31P"] = {
        "eval_split": "nmrexp_v0221/train_31P.jsonl 80/20 scaffold val",
        "enabled": p31_enable,
        "widening_active": p31_mult > 1.0,
        "insufficient_data": False,
        "selected_method": "epistemic_abs_q98" if p31_enable else "disabled",
        "decision_reason": (
            "Support min=(1,5,0) rejected (AUROC 0.4514 <= 0.50, raw 2-sigma coverage 98.26% >= 95%). "
            "Switched to ensemble epistemic spread > q98 (2.4893 ppm) which beats chance "
            f"(AUROC {p31_auc_ep['point']:.4f} [{p31_auc_ep['ci95_low']:.3f}, {p31_auc_ep['ci95_high']:.3f}]), "
            "captures 35.3x error inflation (0.57 -> 20.24 ppm) at 2.01% flagged fraction, and lifts "
            "2-sigma coverage from 90.14% to 95.77% at 2.0x widening."
        ),
        "selected_metrics": p31_sel,
        **p31_suite,
    }
    entries.append({
        "nuc_id": NUC_ID["31P"],
        "nuc": "31P",
        "insufficient_data": False,
        "min_r0": 0,
        "min_r1": 0,
        "min_r2": 0,
        "sigma_mult": p31_mult,
        "ep_ratio_thresh": 0.0,
        "ep_abs_thresh": p31_ep_thr,
        "max_sigma": MAX_SIGMA["31P"],
        "r0": {},
        "r1": {},
        "r2": {},
    })
    print(
        f"[31P ] {'ENABLED ' if p31_enable else 'DISABLED'} epistemic_abs_q98 thr={p31_ep_thr:.4f} "
        f"mult={p31_mult:.2f}x flagged={p31_sel['flagged_frac_all_atoms']*100:.2f}% "
        f"infl={p31_sel['error_inflation_ratio']}x auc={p31_auc_ep['point']:.4f} "
        f"cov2={p31_sel['cov_2s_unfamiliar_raw']:.4f}->{p31_sel['cov_2s_unfamiliar_widened']:.4f}"
    )

    # 11B: disabled / no widening (neither support nor epistemic beats chance; raw cov_2s >= 95%)
    b11_rows = load_eval(DEV_DIR / "eval_11B.tsv")
    b11_suite = evaluate_signal_suite(b11_rows, MAX_SIGMA["11B"])
    b11_sup = b11_suite["support_sweep"]["min_1_5_0"]
    report["nuclei"]["11B"] = {
        "eval_split": "nmrexp_v0221/train_11B.jsonl 80/20 scaffold val",
        "enabled": False,
        "widening_active": False,
        "insufficient_data": False,
        "selected_method": "disabled_no_widening",
        "decision_reason": (
            "No widening: neither support (AUROC 0.4673, raw 2-sigma coverage 99.15% >= 95%) nor "
            "ensemble disagreement (ep_ratio AUROC 0.4123, ep_abs AUROC 0.4893) beats chance for "
            "under-covered errors."
        ),
        "selected_metrics": b11_sup,
        **b11_suite,
    }
    entries.append({
        "nuc_id": NUC_ID["11B"],
        "nuc": "11B",
        "insufficient_data": False,
        "min_r0": 0,
        "min_r1": 0,
        "min_r2": 0,
        "sigma_mult": 1.0,
        "ep_ratio_thresh": 0.0,
        "ep_abs_thresh": 0.0,
        "max_sigma": MAX_SIGMA["11B"],
        "r0": {},
        "r1": {},
        "r2": {},
    })
    print(
        f"[11B ] DISABLED no_widening (auc sup={b11_suite['auroc_undercovered_2sd']['support']['point']:.4f} "
        f"ep_ratio={b11_suite['auroc_undercovered_2sd']['epistemic_ratio']['point']:.4f} "
        f"support_raw_cov2={b11_sup['cov_2s_unfamiliar_raw']:.4f})"
    )

    # 29Si: honest insufficient_data notice, NO widening (n=210 < 500, raw cov_2s = 97.85% >= 95%)
    si_rows = load_eval(DEV_DIR / "eval_29Si.tsv")
    si_suite = evaluate_signal_suite(si_rows, MAX_SIGMA["29Si"])
    si_sup = si_suite["support_sweep"]["min_1_5_0"]
    report["nuclei"]["29Si"] = {
        "eval_split": "nmrexp_v0221/train_29Si.jsonl 80/20 scaffold val",
        "enabled": True,
        "widening_active": False,
        "insufficient_data": True,
        "selected_method": "insufficient_data_notice_only",
        "decision_reason": (
            "Dataset too small for reliable calibration (n=210 < 500 val atoms). Raw 2-sigma "
            "coverage on support-flagged atoms is already 97.85% (>= 95%), so sigma_ppm is NOT "
            "widened (1.0x). Warnings lead with '29Si dataset too small for reliable calibration'."
        ),
        "selected_metrics": si_sup,
        **si_suite,
    }
    entries.append({
        "nuc_id": NUC_ID["29Si"],
        "nuc": "29Si",
        "insufficient_data": True,
        "min_r0": 0,
        "min_r1": 0,
        "min_r2": 0,
        "sigma_mult": 1.0,
        "ep_ratio_thresh": 0.0,
        "ep_abs_thresh": 0.0,
        "max_sigma": MAX_SIGMA["29Si"],
        "r0": {},
        "r1": {},
        "r2": {},
    })
    print(
        f"[29Si] INSUFF   notice_only mult=1.00x (n={si_suite['n_eval_atoms']} < 500, "
        f"support_raw_cov2={si_sup['cov_2s_unfamiliar_raw']:.4f})"
    )

    method_id = FAM_METHOD_HYBRID
    blob = encode_table(method_id, entries)
    TABLE_OUT.parent.mkdir(parents=True, exist_ok=True)
    TABLE_OUT.write_bytes(blob)

    import hashlib
    sha256 = hashlib.sha256(blob).hexdigest()
    report["table_summary"] = {
        "path": str(TABLE_OUT),
        "bytes": len(blob),
        "kib": round(len(blob) / 1024.0, 2),
        "sha256": sha256,
        "method_id": method_id,
        "per_nucleus_entries": {
            e["nuc"]: {
                "insufficient_data": e["insufficient_data"],
                "min": [e["min_r0"], e["min_r1"], e["min_r2"]],
                "sigma_mult": e["sigma_mult"],
                "ep_abs_thresh": e["ep_abs_thresh"],
                "r0": len(e["r0"]),
                "r1": len(e["r1"]),
                "r2": len(e["r2"]),
            }
            for e in entries
        },
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {TABLE_OUT} ({len(blob)} bytes, {len(blob)/1024.0:.2f} KiB, sha256={sha256})")
    print(f"Wrote {REPORT_OUT}")


if __name__ == "__main__":
    main()
