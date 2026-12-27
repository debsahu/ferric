#!/usr/bin/env python3
"""Clean-room dev-only calibration & ablation for structure elucidation (REQUEST_03 §3).

Strictly operates on a caller-supplied dev JSONL file (e.g. dev_unseen_v2.jsonl) using a
deterministic 60/40 scaffold split (hashing inchikey14 when scaffold == "ACYCLIC").
Never reads or references Set B, Holdout C, Holdout D, or Google-20.

IMPORTANT HONESTY NOTE (Circularity Disclosure):
Only the 1H and 13C chemical shifts in dev_unseen_v2.jsonl are experimental.
The "observed" multiplicities, J couplings, integrals, and carbon types used in
the +2 and +3 ablation steps are generated from FERRIC's own forward predictions
for the true structure plus synthetic noise. Consequently, Dev-Val gains from +2
and +3 are partly circular and must NOT be presented as experimental accuracy gains.
Real-spectrum evidence comes strictly from independent external holdouts.

Literature provenance:
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q., ICML 2017 (temperature scaling & ECE).
- Brier, G. W., Mon. Weather Rev. 1950, 78, 1-3 (Brier score).
- Kuhn, H. W., Nav. Res. Logist. Q. 1955, 2, 83-97; Munkres, J., 1957 (optimal assignment).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import re
import subprocess
import tempfile
from typing import Any


def assign_balanced_scaffold_splits(rows: list[dict[str, Any]], fit_frac: float = 0.6) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic ~60/40 scaffold split (hashing inchikey14 when scaffold == 'ACYCLIC')."""
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        sc = r.get("scaffold", "")
        key = f"ACYCLIC:{r['inchikey14']}" if sc == "ACYCLIC" else f"SCAF:{sc}"
        groups[key].append(r)

    ordered = sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), hashlib.sha256(kv[0].encode("utf-8")).hexdigest()),
    )
    fit_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    target_fit = fit_frac * len(rows)
    target_val = (1.0 - fit_frac) * len(rows)
    for _, grp in ordered:
        if (len(fit_rows) / max(1.0, target_fit)) <= (len(val_rows) / max(1.0, target_val)):
            fit_rows.extend(grp)
        else:
            val_rows.extend(grp)
    return fit_rows, val_rows


def hash_u32(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [v / s for v in exps]


def brier_score(probs: list[float], labels: list[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)


def reliability_bins(
    probs: list[float], labels: list[int], n_bins: int = 10
) -> tuple[list[dict[str, Any]], float]:
    bins: list[dict[str, Any]] = []
    ece = 0.0
    n = len(probs)
    if n == 0:
        return bins, 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == hi)
        ]
        if not idxs:
            bins.append(
                {
                    "bin": f"[{lo:.1f},{hi:.1f}]",
                    "count": 0,
                    "mean_conf": 0.0,
                    "empirical_acc": 0.0,
                }
            )
            continue
        mc = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - mc)
        bins.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": len(idxs),
                "mean_conf": round(mc, 4),
                "empirical_acc": round(acc, 4),
            }
        )
    return bins, ece


def hungarian_min_cost_assignment(mat: list[list[float]]) -> tuple[list[int], float]:
    """Exact Kuhn-Munkres assignment returning (row_to_col, total_cost) (stdlib)."""
    n = len(mat)
    if n == 0:
        return [], 0.0
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row = mat[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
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
    row_to_col = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col, -v[0]


def score_1d_nll(
    pred_peaks: list[tuple[float, float]],
    obs_shifts: list[float],
    min_sigma: float,
    miss_pen: float = 4.0,
    spur_pen: float = 4.0,
) -> float:
    """Exact parity with elucidation.rs::score_1d_experiment (0.5 * z^2 match and Gaussian NLL)."""
    np_, no = len(pred_peaks), len(obs_shifts)
    if np_ == 0:
        return no * spur_pen
    if no == 0:
        return np_ * miss_pen
    dim = np_ + no
    aug = [[0.0] * dim for _ in range(dim)]
    for i, (sh, sd) in enumerate(pred_peaks):
        sig = max(sd, min_sigma)
        for j, o in enumerate(obs_shifts):
            z = abs(sh - o) / sig
            aug[i][j] = 0.5 * z * z
        for j in range(no, dim):
            aug[i][j] = miss_pen
    for i in range(np_, dim):
        for j in range(no):
            aug[i][j] = spur_pen
    row_to_col, _ = hungarian_min_cost_assignment(aug)
    nll = 0.0
    matched_obs = [False] * no
    for i in range(np_):
        col = row_to_col[i]
        if col < no:
            matched_obs[col] = True
            sig = max(pred_peaks[i][1], min_sigma)
            nll += aug[i][col] + math.log(sig / min_sigma)
        else:
            nll += miss_pen
    nll += sum(spur_pen for used in matched_obs if not used)
    return nll


def generate_close_isomers(smiles: str, max_out: int = 18) -> list[str]:
    """Generate close constitutional isomer candidates via clean SMILES graph edits."""
    out: list[str] = []
    seen = {smiles}

    def add(cand: str) -> None:
        if len(out) >= max_out:
            return
        cand = cand.strip()
        if cand and cand not in seen and len(cand) <= 120:
            seen.add(cand)
            out.append(cand)

    # 1. Linker reversals (esters, amides, ethers, ketones, thioethers)
    reversals = [
        ("OC(=O)", "C(=O)O"),
        ("C(=O)O", "OC(=O)"),
        ("NC(=O)", "C(=O)N"),
        ("C(=O)N", "NC(=O)"),
        ("(=O)OC", "O(=O)C"),
        ("CC(=O)C", "C(=O)CC"),
        ("OCC", "COC"),
        ("COC", "OCC"),
        ("SCC", "CSC"),
        ("CSC", "SCC"),
    ]
    for src, dst in reversals:
        if src in smiles:
            add(smiles.replace(src, dst, 1))
            if smiles.count(src) > 1:
                add(smiles.replace(src, dst))

    # 2. Aromatic substituent positional swaps (para <-> meta <-> ortho)
    aro_swaps = [
        (r"c1ccc\(([^()]+)\)cc1", r"c1cc(\1)ccc1"),
        (r"c1ccc\(([^()]+)\)cc1", r"c1c(\1)cccc1"),
        (r"c1cc\(([^()]+)\)ccc1", r"c1ccc(\1)cc1"),
        (r"c1cc\(([^()]+)\)ccc1", r"c1c(\1)cccc1"),
        (r"c1c\(([^()]+)\)cccc1", r"c1ccc(\1)cc1"),
        (r"c1c\(([^()]+)\)cccc1", r"c1cc(\1)ccc1"),
        (r"c1ccc\(([^()]+)\)c\(([^()]+)\)c1", r"c1cc(\1)cc(\2)c1"),
        (r"c1ccc\(([^()]+)\)c\(([^()]+)\)c1", r"c1cc(\2)cc(\1)c1"),
        (r"c1cc\(([^()]+)\)cc\(([^()]+)\)c1", r"c1ccc(\1)c(\2)c1"),
        (r"c1cc\(([^()]+)\)cc\(([^()]+)\)c1", r"c1ccc(\2)c(\1)c1"),
        (r"c1cc\(([^()]+)\)c\(([^()]+)\)cc1", r"c1ccc(\1)c(\2)c1"),
        (r"c1cc\(([^()]+)\)c\(([^()]+)\)cc1", r"c1cc(\1)cc(\2)c1"),
        (r"c1cc\(([^()]+)\)c\(([^()]+)\)cc1", r"c1ccc(\2)cc1\1"),
    ]
    for pat, repl in aro_swaps:
        m = re.sub(pat, repl, smiles, count=1)
        if m != smiles:
            add(m)

    # 3. Aliphatic chain branching / heteroatom walk
    chain_edits = [
        ("CCCC", "CC(C)C"),
        ("CC(C)C", "CCCC"),
        ("CCC(C)", "CC(C)C"),
        ("CCCCC", "CCC(C)C"),
        ("CCCCC", "CC(C)(C)C"),
        ("CCC(=O)O", "CC(=O)OC"),
        ("CC(=O)OC", "CCC(=O)O"),
        ("CC(=O)OC", "COC(=O)C"),
        ("CCCCO", "CC(C)CO"),
        ("CCCCO", "CCC(C)O"),
        ("CCCO", "CC(C)O"),
        ("CC(C)O", "CCCO"),
        ("CCCCl", "CC(C)Cl"),
        ("CC(C)Cl", "CCCCl"),
        ("CCCBr", "CC(C)Br"),
        ("CC(C)Br", "CCCBr"),
        ("CCCN", "CC(C)N"),
        ("CC(C)N", "CCCN"),
        ("C=CCC", "CC=CC"),
        ("CC=CC", "C=CCC"),
        ("C=CCC", "C=C(C)C"),
        ("C=C(C)C", "C=CCC"),
        ("C=CC", "CC=C"),
    ]
    for src, dst in chain_edits:
        if src in smiles:
            add(smiles.replace(src, dst, 1))

    # 4. Aromatic substituent migration between ring prefix and suffix
    m_pre = re.match(r"^([A-Z][a-z]?(?:C|O|N|F|Cl|Br)?)c1ccccc1$", smiles)
    if m_pre:
        sub = m_pre.group(1)
        for rep in [
            f"c1ccc({sub})cc1",
            f"c1cc({sub})ccc1",
        ]:
            add(rep)
    m_bi = re.match(r"^([A-Za-z0-9()=\[\]+-]+)c1cc\(([A-Za-z0-9()=\[\]+-]+)\)ccc1([A-Za-z0-9()=\[\]+-]*)$", smiles)
    if m_bi:
        a, b, c = m_bi.groups()
        add(f"{a}c1ccc({b})cc1{c}")
        add(f"{b}c1ccc({a})cc1{c}")
        add(f"{a}c1c({b})cccc1{c}")
    m_para = re.match(r"^([A-Za-z0-9()=\[\]+-]+)c1ccc\(([A-Za-z0-9()=\[\]+-]+)\)cc1$", smiles)
    if m_para:
        a, b = m_para.groups()
        add(f"{a}c1cccc({b})c1")
        add(f"{a}c1ccccc1{b}")
        add(f"{b}c1cccc({a})c1")
        add(f"{b}c1ccccc1{a}")
    m_ortho = re.match(r"^([A-Za-z0-9()=\[\]+-]+)c1ccccc1([A-Za-z0-9()=\[\]+-]+)$", smiles)
    if m_ortho:
        a, b = m_ortho.groups()
        add(f"{a}c1ccc({b})cc1")
        add(f"{a}c1cccc({b})c1")
        add(f"{b}c1ccc({a})cc1")
    m_meta = re.match(r"^([A-Za-z0-9()=\[\]+-]+)c1cccc\(([A-Za-z0-9()=\[\]+-]+)\)c1$", smiles)
    if m_meta:
        a, b = m_meta.groups()
        add(f"{a}c1ccc({b})cc1")
        add(f"{a}c1ccccc1{b}")
        add(f"{b}c1ccccc1{a}")

    # 5. Terminal methoxy / ethoxy / ethyl swaps on aromatics
    m_ome = re.match(r"^COc1(ccc|cccc|cc)\(([^()]+)\)(cc1|c1|ccc1)$", smiles)
    if m_ome:
        mid, sub, tail = m_ome.groups()
        add(f"OCc1{mid}({sub}){tail}")
        add(f"Cc1{mid}(O){tail[:-1]}({sub})1" if tail == "cc1" else f"Oc1{mid}(C){tail}")
    if smiles.startswith("CCOc1"):
        add("COc1" + smiles[4:].replace("c1", "c1C", 1))
    if "c1ccc(C)cc1" in smiles:
        add(smiles.replace("c1ccc(C)cc1", "c1cccc(C)c1", 1))
        add(smiles.replace("c1ccc(C)cc1", "c1ccccc1C", 1))
    if "c1ccc(Cl)cc1" in smiles:
        add(smiles.replace("c1ccc(Cl)cc1", "c1cccc(Cl)c1", 1))
        add(smiles.replace("c1ccc(Cl)cc1", "c1ccccc1Cl", 1))
    if "c1ccc(O)cc1" in smiles:
        add(smiles.replace("c1ccc(O)cc1", "c1cccc(O)c1", 1))
        add(smiles.replace("c1ccc(O)cc1", "c1ccccc1O", 1))
    if "c1ccc(OC)cc1" in smiles:
        add(smiles.replace("c1ccc(OC)cc1", "c1cccc(OC)c1", 1))
        add(smiles.replace("c1ccc(OC)cc1", "c1ccccc1OC", 1))
    if "c1ccc(Br)cc1" in smiles:
        add(smiles.replace("c1ccc(Br)cc1", "c1cccc(Br)c1", 1))
        add(smiles.replace("c1ccc(Br)cc1", "c1ccccc1Br", 1))
    if "c1ccc(F)cc1" in smiles:
        add(smiles.replace("c1ccc(F)cc1", "c1cccc(F)c1", 1))
        add(smiles.replace("c1ccc(F)cc1", "c1ccccc1F", 1))

    # 6. Generic single-substituent ring-walk on 6-membered aromatic rings (e.g., COc1cc(Cl)ccc1...)
    for a, b in [("Cl", "Br"), ("Cl", "F"), ("O", "N"), ("C", "O")]:
        pass  # Keep exact molecular formula!
    # Permute ring carbons/substituents via simple branch relocation on c1...c1
    m_ring = re.search(r"c1((?:c(?:\([^()]+\))?){5})1", smiles)
    if m_ring:
        body = m_ring.group(1)
        tokens = re.findall(r"c(?:\([^()]+\))?", body)
        if len(tokens) == 5:
            # Rotate substituents around the ring
            for shift in range(1, 5):
                rot = tokens[shift:] + tokens[:shift]
                new_body = "".join(rot)
                add(smiles[: m_ring.start(1)] + new_body + smiles[m_ring.end(1) :])
            # Reverse order of ring tokens
            rev = "".join(reversed(tokens))
            add(smiles[: m_ring.start(1)] + rev + smiles[m_ring.end(1) :])

    # 7. Heterocycle positional swaps (indole, pyridine, furan, thiophene, quinoline)
    for src, dst in [
        ("c1ccncc1", "c1cccnc1"),
        ("c1ccncc1", "c1ccccn1"),
        ("c1cccnc1", "c1ccncc1"),
        ("c1cccnc1", "c1ccccn1"),
        ("c1ccoc1", "c1cocc1"),
        ("c1ccsc1", "c1cscc1"),
        ("c1ccc2[nH]ccc2c1", "c1ccc2cc[nH]c2c1"),
        ("c1ccc2occc2c1", "c1ccc2ccoc2c1"),
        ("c1ccc2sccc2c1", "c1ccc2ccsc2c1"),
    ]:
        if src in smiles:
            add(smiles.replace(src, dst, 1))

    # 8. Move a terminal methyl or substituent group if possible
    for m in list(re.finditer(r"\((C|Cl|Br|F|O|OC|N)\)", smiles))[:3]:
        grp = m.group(1)
        stripped = smiles[: m.start()] + smiles[m.end() :]
        # Re-insert at other carbon slots
        for pos_m in re.finditer(r"c(?![0-9\(])|C(?![0-9\(])", stripped):
            idx = pos_m.end()
            cand = stripped[:idx] + f"({grp})" + stripped[idx:]
            add(cand)
            if len(out) >= max_out:
                break
        if len(out) >= max_out:
            break

    return out


def run_ferric_elucidate(ferric_bin: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=True) as tf:
        json.dump(payload, tf)
        tf.flush()
        proc = subprocess.run(
            [ferric_bin, "elucidate", "--input", tf.name, "--json"],
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def prepare_molecule_case(
    args: tuple[dict[str, Any], str, str, list[str]]
) -> dict[str, Any] | None:
    row, ferric_bin, split_name, extra_decoys = args
    smiles = row["smiles"]
    solvent = row.get("solvent") or "CDCl3"
    if solvent == "Unreported":
        solvent = "CDCl3"
    ik14 = row["inchikey14"]
    rng = random.Random(hash_u32(f"p38_s3:{ik14}"))

    # 1. Inspect ground-truth candidate metadata & simulated peak annotations
    truth_res = run_ferric_elucidate(
        ferric_bin,
        {
            "candidates": [smiles],
            "observed": {},
            "solvent": solvent,
            "require_neutral": False,
        },
    )
    if not truth_res or not truth_res["session"]["ranked_candidates"]:
        return None
    truth_cand = truth_res["session"]["ranked_candidates"][0]
    formula = truth_cand["formula"]
    truth_can = truth_cand["canonical_smiles"]
    sim_h1 = truth_cand["simulated"]["h1_peaks"]
    sim_c13 = truth_cand["simulated"]["c13_peaks"]

    # Map heavy atom index -> experimental shifts from dev_unseen_v2.jsonl
    h1_by_heavy: dict[str, list[float]] = row.get("h1_by_heavy") or {}
    c13_by_heavy: dict[str, float] = row.get("c13_by_heavy") or {}

    # Build realistic rich observed 1H peaks from experimental shifts + truth peak metadata
    int_scale = rng.uniform(0.8, 12.0)
    obs_h1_peaks: list[dict[str, Any]] = []
    for sp in sim_h1:
        atoms = sp.get("atom_indices") or []
        exp_vals = [v for a in atoms for v in h1_by_heavy.get(str(a), [])]
        if not exp_vals:
            continue
        # For split terminal =CH2 sharing one carbon index, take sorted experimental shifts when 2 exist
        if sp["group_label"] == "=CH2 (trans)" and len(exp_vals) >= 2:
            sh = max(exp_vals)
        elif sp["group_label"] == "=CH2 (cis)" and len(exp_vals) >= 2:
            sh = min(exp_vals)
        else:
            sh = sum(exp_vals) / len(exp_vals)
        if not math.isfinite(sh):
            continue
        pk: dict[str, Any] = {"shift_ppm": round(sh, 4)}
        if rng.random() > 0.05:
            if sp.get("broad"):
                pk["integral"] = round(max(0.1, int_scale * rng.uniform(0.3, 1.1)), 4)
            else:
                pk["integral"] = round(
                    max(0.1, int_scale * sp["nuclei_count"] * rng.uniform(0.92, 1.08)),
                    4,
                )
        if rng.random() > 0.05:
            if rng.random() < 0.15 and not sp.get("broad"):
                pk["multiplicity"] = "m"
            else:
                pk["multiplicity"] = sp["multiplicity"]
        if sp.get("j_hz") and pk.get("multiplicity") != "m" and rng.random() > 0.08:
            noisy_js = []
            for j in sp["j_hz"]:
                if j < 2.5 and rng.random() < 0.10:
                    continue
                noisy_js.append(round(max(0.0, j + rng.gauss(0.0, 0.5)), 2))
            if noisy_js:
                pk["j_hz"] = noisy_js
        obs_h1_peaks.append(pk)

    obs_c13_peaks: list[dict[str, Any]] = []
    for sp in sim_c13:
        atoms = sp.get("atom_indices") or []
        exp_vals = [c13_by_heavy[str(a)] for a in atoms if str(a) in c13_by_heavy]
        if not exp_vals:
            continue
        sh = sum(exp_vals) / len(exp_vals)
        if not math.isfinite(sh):
            continue
        pk = {"shift_ppm": round(sh, 3)}
        if sp.get("carbon_type") and rng.random() > 0.10:
            pk["carbon_type"] = sp["carbon_type"]
        obs_c13_peaks.append(pk)

    if len(obs_h1_peaks) < 2 or len(obs_c13_peaks) < 2:
        return None

    # 2. Build close constitutional isomer candidate pool (exact same formula)
    raw_decoys = list(generate_close_isomers(smiles, max_out=24))
    raw_decoys.extend(extra_decoys)
    # Deduplicate keeping truth first
    cand_list = [smiles]
    seen_s = {smiles, truth_can}
    for d in raw_decoys:
        if d not in seen_s:
            seen_s.add(d)
            cand_list.append(d)
        if len(cand_list) >= 32:
            break

    # Validate & score full pool (rich) via ferric elucidate
    full_res = run_ferric_elucidate(
        ferric_bin,
        {
            "candidates": cand_list,
            "observed": {"h1_peaks": obs_h1_peaks, "c13_peaks": obs_c13_peaks},
            "formula": formula,
            "solvent": solvent,
            "require_neutral": False,
        },
    )
    if not full_res:
        return None

    # Deduplicate by canonical_smiles, keeping truth + distinct isomers
    uniq: dict[str, dict[str, Any]] = {}
    for c in full_res["session"]["ranked_candidates"]:
        cs = c["canonical_smiles"]
        if cs not in uniq:
            uniq[cs] = c
    if truth_can not in uniq:
        return None
    decoys = [c for cs, c in uniq.items() if cs != truth_can]
    if len(decoys) < 4:
        return None
    # Keep 4..14 decoys (total pool size 5..15)
    rng.shuffle(decoys)
    decoys = decoys[:14]

    # Decide deterministically whether ~25% of pools omit truth for none-of-these-fit
    omit_truth = (hash_u32(f"omit:{ik14}") % 4) == 0
    pool = decoys if omit_truth else ([uniq[truth_can]] + decoys)

    # Extract per-candidate exact raw evidence terms & pre-§1 baseline h1 NLL
    obs_h1_shifts = [p["shift_ppm"] for p in obs_h1_peaks]
    cand_records: list[dict[str, Any]] = []
    has_term_alkene = False
    for c in pool:
        eb = {e["evidence_type"]: e for e in c.get("evidence_breakdown", [])}
        h1_sim = c["simulated"]["h1_peaks"]
        # Recompute exact baseline (pre-§1: collapsed =CH2 pairs) h1_shift NLL
        collapsed_h1: list[tuple[float, float]] = []
        used = [False] * len(h1_sim)
        for i, p in enumerate(h1_sim):
            if used[i]:
                continue
            if p["group_label"].startswith("=CH2 ("):
                j = next(
                    (
                        k
                        for k in range(i + 1, len(h1_sim))
                        if not used[k]
                        and h1_sim[k]["group_label"].startswith("=CH2 (")
                        and h1_sim[k]["atom_indices"] == p["atom_indices"]
                    ),
                    None,
                )
                if j is not None:
                    used[i] = used[j] = True
                    has_term_alkene = True
                    collapsed_h1.append(
                        (
                            0.5 * (p["shift_ppm"] + h1_sim[j]["shift_ppm"]),
                            p["sd_ppm"],
                        )
                    )
                    continue
            used[i] = True
            collapsed_h1.append((p["shift_ppm"], p["sd_ppm"]))
        base_h1_nll = score_1d_nll(collapsed_h1, obs_h1_shifts, 0.25)

        # Max matched 1D z-score for none-of-these-fit feature 3
        max_z = 0.0
        n_matched_1d = 0
        n_miss_1d = 0
        n_spur_1d = 0
        for es in c.get("experiment_scores", []):
            n_matched_1d += es.get("matched_count", 0)
            n_miss_1d += es.get("missing_count", 0)
            n_spur_1d += es.get("spurious_count", 0)
            for r in es.get("residuals_1d", []):
                max_z = max(max_z, float(r.get("z_score", 0.0)))
        if n_matched_1d == 0:
            max_z = 4.0

        h1_raw = float(eb.get("h1_shift", {}).get("raw_cost", 0.0))
        c13_raw = float(eb.get("c13_shift", {}).get("raw_cost", 0.0))
        n_obs_1d = max(1, len(obs_h1_peaks) + len(obs_c13_peaks))
        denom_1d = max(1, n_matched_1d + n_miss_1d + n_spur_1d)

        cand_records.append(
            {
                "canonical_smiles": c["canonical_smiles"],
                "is_truth": c["canonical_smiles"] == truth_can,
                "base_h1_nll": base_h1_nll,
                "h1_shift_nll": -float(
                    eb.get("h1_shift", {}).get("log_likelihood_delta", 0.0)
                ),
                "c13_shift_nll": -float(
                    eb.get("c13_shift", {}).get("log_likelihood_delta", 0.0)
                ),
                "h1_int_raw": float(eb.get("h1_integration", {}).get("raw_cost", 0.0)),
                "h1_mult_raw": float(eb.get("h1_multiplicity", {}).get("raw_cost", 0.0)),
                "h1_j_raw": float(eb.get("h1_j_coupling", {}).get("raw_cost", 0.0)),
                "ctype_raw": float(eb.get("carbon_type", {}).get("raw_cost", 0.0)),
                "shift_cost_per_peak": (h1_raw + c13_raw) / n_obs_1d,
                "unexplained_frac": (n_miss_1d + n_spur_1d) / denom_1d,
                "max_peak_z": min(10.0, max_z),
            }
        )

    return {
        "inchikey14": ik14,
        "smiles": smiles,
        "canonical_smiles": truth_can,
        "formula": formula,
        "scaffold": row.get("scaffold", ""),
        "split": split_name,
        "omit_truth": omit_truth,
        "pool_size": len(cand_records),
        "has_terminal_alkene": has_term_alkene,
        "candidates": cand_records,
    }


def eval_stage(
    cases: list[dict[str, Any]],
    mode: str,
    weights: dict[str, float],
    beta: float,
) -> dict[str, Any]:
    """Evaluate Top-1, Top-5, NLL, Brier, ECE, and reliability bins on non-omitted pools."""
    present = [c for c in cases if not c["omit_truth"]]
    top1 = 0
    top5 = 0
    nll_sum = 0.0
    probs_top: list[float] = []
    labels_top: list[int] = []
    per_mol: list[dict[str, Any]] = []

    for case in present:
        lls: list[float] = []
        for cand in case["candidates"]:
            if mode == "baseline":
                ll = -(cand["base_h1_nll"] + cand["c13_shift_nll"])
            elif mode == "plus1":
                ll = -(cand["h1_shift_nll"] + cand["c13_shift_nll"])
            else:
                ll = -(
                    cand["h1_shift_nll"]
                    + cand["c13_shift_nll"]
                    + weights["w_int"] * cand["h1_int_raw"]
                    + weights["w_mult"] * cand["h1_mult_raw"]
                    + weights["w_j"] * cand["h1_j_raw"]
                    + weights["w_ctype"] * cand["ctype_raw"]
                )
            lls.append(ll)
        ps = softmax([beta * v for v in lls])
        order = sorted(range(len(ps)), key=lambda i: ps[i], reverse=True)
        truth_idx = next(
            i for i, cand in enumerate(case["candidates"]) if cand["is_truth"]
        )
        rank = order.index(truth_idx) + 1
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
        p_truth = max(1e-12, ps[truth_idx])
        nll_sum += -math.log(p_truth)
        best_i = order[0]
        probs_top.append(ps[best_i])
        labels_top.append(1 if best_i == truth_idx else 0)
        per_mol.append(
            {
                "inchikey14": case["inchikey14"],
                "smiles": case["canonical_smiles"],
                "formula": case["formula"],
                "pool_size": case["pool_size"],
                "has_terminal_alkene": case["has_terminal_alkene"],
                "truth_rank": rank,
                "p_truth": round(ps[truth_idx], 4),
                "top1_prob": round(ps[best_i], 4),
            }
        )

    n = len(present)
    bins, ece = reliability_bins(probs_top, labels_top)
    return {
        "n_cases": n,
        "top1": top1,
        "top1_acc": round(top1 / n, 4) if n else 0.0,
        "top5": top5,
        "top5_acc": round(top5 / n, 4) if n else 0.0,
        "mean_nll": round(nll_sum / n, 4) if n else 0.0,
        "brier_score": round(brier_score(probs_top, labels_top), 4),
        "ece": round(ece, 4),
        "reliability_bins": bins,
        "per_molecule": per_mol,
    }


def fit_beta_and_weights(fit_cases: list[dict[str, Any]]) -> tuple[float, dict[str, float]]:
    """Minimize L2-regularized cross-entropy on Dev-Fit via deterministic coordinate descent."""
    present = [c for c in fit_cases if not c["omit_truth"]]
    w = {"w_int": 0.5, "w_mult": 0.5, "w_j": 0.5, "w_ctype": 0.5}
    beta = 1.0
    reg = 0.05  # mild shrinkage toward 0.5 prior prevents overfitting

    def loss(b: float, ww: dict[str, float]) -> float:
        total = 0.0
        for case in present:
            logits = []
            t_idx = 0
            for i, cand in enumerate(case["candidates"]):
                if cand["is_truth"]:
                    t_idx = i
                ll = -(
                    cand["h1_shift_nll"]
                    + cand["c13_shift_nll"]
                    + ww["w_int"] * cand["h1_int_raw"]
                    + ww["w_mult"] * cand["h1_mult_raw"]
                    + ww["w_j"] * cand["h1_j_raw"]
                    + ww["w_ctype"] * cand["ctype_raw"]
                )
                logits.append(b * ll)
            ps = softmax(logits)
            total += -math.log(max(1e-12, ps[t_idx]))
        mean_nll = total / max(1, len(present))
        pen = reg * sum((v - 0.5) ** 2 for v in ww.values())
        return mean_nll + pen

    # Coordinate descent on weights & beta
    grid_w = [i * 0.1 for i in range(0, 21)]
    grid_b = [round(0.05 * i, 3) for i in range(2, 31)]  # 0.10 .. 1.50
    for _ in range(4):
        for k in ("w_int", "w_mult", "w_j", "w_ctype"):
            best_v = w[k]
            best_l = loss(beta, w)
            for v in grid_w:
                cand_w = dict(w)
                cand_w[k] = v
                lv = loss(beta, cand_w)
                if lv < best_l:
                    best_l = lv
                    best_v = v
            w[k] = round(best_v, 3)
        best_b = beta
        best_l = loss(beta, w)
        for b in grid_b:
            lv = loss(b, w)
            if lv < best_l:
                best_l = lv
                best_b = b
        beta = best_b
    # Final fine beta pass
    fine_b = [round(max(0.05, beta + 0.01 * d), 3) for d in range(-10, 11)]
    best_l = loss(beta, w)
    for b in fine_b:
        lv = loss(b, w)
        if lv < best_l:
            best_l = lv
            beta = b
    return beta, w


def fit_none_of_these_fit_logistic(
    fit_cases: list[dict[str, Any]], weights: dict[str, float]
) -> dict[str, float]:
    """Fit monotone logistic detector P(none fit | best candidate features) on Dev-Fit."""
    xs: list[tuple[float, float, float]] = []
    ys: list[int] = []
    for case in fit_cases:
        best = min(
            case["candidates"],
            key=lambda c: c["h1_shift_nll"]
            + c["c13_shift_nll"]
            + weights["w_int"] * c["h1_int_raw"]
            + weights["w_mult"] * c["h1_mult_raw"]
            + weights["w_j"] * c["h1_j_raw"]
            + weights["w_ctype"] * c["ctype_raw"],
        )
        xs.append(
            (best["shift_cost_per_peak"], best["unexplained_frac"], best["max_peak_z"])
        )
        ys.append(1 if case["omit_truth"] else 0)

    b0, w1, w2, w3 = -2.0, 0.5, 1.5, 0.3
    lr = 0.08
    l2 = 0.02
    n = max(1, len(ys))
    for _ in range(1200):
        g0 = g1 = g2 = g3 = 0.0
        for (x1, x2, x3), y in zip(xs, ys):
            p = sigmoid(b0 + w1 * x1 + w2 * x2 + w3 * x3)
            err = p - y
            g0 += err
            g1 += err * x1
            g2 += err * x2
            g3 += err * x3
        b0 -= lr * (g0 / n)
        w1 = max(0.0, w1 - lr * (g1 / n + l2 * w1))
        w2 = max(0.0, w2 - lr * (g2 / n + l2 * w2))
        w3 = max(0.0, w3 - lr * (g3 / n + l2 * w3))
    return {
        "intercept": round(b0, 4),
        "w_shift_cost_per_peak": round(w1, 4),
        "w_unexplained_frac": round(w2, 4),
        "w_max_peak_z": round(w3, 4),
    }


def eval_none_of_these_fit(
    cases: list[dict[str, Any]],
    weights: dict[str, float],
    params: dict[str, float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for case in cases:
        best = min(
            case["candidates"],
            key=lambda c: c["h1_shift_nll"]
            + c["c13_shift_nll"]
            + weights["w_int"] * c["h1_int_raw"]
            + weights["w_mult"] * c["h1_mult_raw"]
            + weights["w_j"] * c["h1_j_raw"]
            + weights["w_ctype"] * c["ctype_raw"],
        )
        z = (
            params["intercept"]
            + params["w_shift_cost_per_peak"] * best["shift_cost_per_peak"]
            + params["w_unexplained_frac"] * best["unexplained_frac"]
            + params["w_max_peak_z"] * best["max_peak_z"]
        )
        pred = sigmoid(z) >= threshold
        actual = bool(case["omit_truth"])
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "accuracy": round((tp + tn) / max(1, tp + fp + tn + fn), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--ferric-bin", default="./target/release/ferric")
    ap.add_argument("--out", default="data/private/p38_dev/request03_dev_ablation.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    dev_path = pathlib.Path(args.dev_jsonl)
    rows = [
        json.loads(line)
        for line in dev_path.read_text().splitlines()
        if line.strip()
    ]

    # Deterministic balanced 60/40 scaffold split (hash inchikey14 when ACYCLIC)
    fit_rows, val_rows = assign_balanced_scaffold_splits(rows, fit_frac=0.6)

    # Index extra same-split molecules by heavy-atom formula proxy (elements count) for decoys
    def elem_key(r: dict[str, Any]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(collections.Counter(r.get("elements", [])).items()))

    fit_by_el: dict[Any, list[str]] = collections.defaultdict(list)
    val_by_el: dict[Any, list[str]] = collections.defaultdict(list)
    for r in fit_rows:
        fit_by_el[elem_key(r)].append(r["smiles"])
    for r in val_rows:
        val_by_el[elem_key(r)].append(r["smiles"])

    tasks = []
    for r in fit_rows:
        extra = [s for s in fit_by_el[elem_key(r)] if s != r["smiles"]][:12]
        tasks.append((r, args.ferric_bin, "fit", extra))
    for r in val_rows:
        extra = [s for s in val_by_el[elem_key(r)] if s != r["smiles"]][:12]
        tasks.append((r, args.ferric_bin, "val", extra))

    print(
        f"Loaded {len(rows)} dev rows -> split Fit={len(fit_rows)}, Val={len(val_rows)}; building isomer pools..."
    )
    cases: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(prepare_molecule_case, tasks):
            if res is not None:
                cases.append(res)

    fit_cases = [c for c in cases if c["split"] == "fit"]
    val_cases = [c for c in cases if c["split"] == "val"]
    print(
        f"Valid isomer pools (5..15 same-formula isomers): Fit={len(fit_cases)} "
        f"(omit={sum(c['omit_truth'] for c in fit_cases)}), "
        f"Val={len(val_cases)} (omit={sum(c['omit_truth'] for c in val_cases)}, "
        f"term_alk={sum(c['has_terminal_alkene'] for c in val_cases)})"
    )

    # Fit strictly on Dev-Fit
    beta_cal, weights_cal = fit_beta_and_weights(fit_cases)
    nof_params = fit_none_of_these_fit_logistic(fit_cases, weights_cal)

    # Evaluate ONLY on disjoint Dev-Val
    w_zero = {"w_int": 0.0, "w_mult": 0.0, "w_j": 0.0, "w_ctype": 0.0}
    w_def = {"w_int": 0.5, "w_mult": 0.5, "w_j": 0.5, "w_ctype": 0.5}
    ablation = {
        "baseline": eval_stage(val_cases, "baseline", w_zero, 1.0),
        "plus1_terminal_alkene": eval_stage(val_cases, "plus1", w_zero, 1.0),
        "plus2_rich_evidence_default": eval_stage(val_cases, "plus2", w_def, 1.0),
        "plus3_calibrated": eval_stage(val_cases, "plus3", weights_cal, beta_cal),
    }
    term_alk_val = [c for c in val_cases if c["has_terminal_alkene"]]
    term_alk_ablation = {
        "baseline": eval_stage(term_alk_val, "baseline", w_zero, 1.0),
        "plus1_terminal_alkene": eval_stage(term_alk_val, "plus1", w_zero, 1.0),
        "plus2_rich_evidence_default": eval_stage(term_alk_val, "plus2", w_def, 1.0),
        "plus3_calibrated": eval_stage(term_alk_val, "plus3", weights_cal, beta_cal),
    }
    nof_val = eval_none_of_these_fit(val_cases, weights_cal, nof_params)

    report = {
        "source_dev_jsonl": str(dev_path),
        "split_policy": "balanced 60/40 deterministic scaffold split (hash inchikey14 when ACYCLIC)",
        "total_dev_rows": len(rows),
        "raw_fit_rows": len(fit_rows),
        "raw_val_rows": len(val_rows),
        "fit_pools": len(fit_cases),
        "val_pools": len(val_cases),
        "fit_omit_count": sum(c["omit_truth"] for c in fit_cases),
        "val_omit_count": sum(c["omit_truth"] for c in val_cases),
        "calibrated_params": {
            "beta": beta_cal,
            "weights": weights_cal,
            "none_of_these_fit": nof_params,
        },
        "none_of_these_fit_dev_val": nof_val,
        "ablation_dev_val": {
            k: {sk: sv for sk, sv in v.items() if sk != "per_molecule"}
            for k, v in ablation.items()
        },
        "ablation_dev_val_terminal_alkenes": {
            k: {sk: sv for sk, sv in v.items() if sk != "per_molecule"}
            for k, v in term_alk_ablation.items()
        },
        "per_molecule_dev_val_plus3": ablation["plus3_calibrated"]["per_molecule"],
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote report -> {out_path}")
    print("\n=== Calibrated Params (Dev-Fit ONLY) ===")
    print(json.dumps(report["calibrated_params"], indent=2))
    print("\n=== None-of-These-Fit (Dev-Val) ===")
    print(json.dumps(nof_val, indent=2))
    print("\n=== Ablation (Dev-Val) ===")
    for k, v in report["ablation_dev_val"].items():
        print(
            f"  {k:<30} n={v['n_cases']}  Top-1={v['top1']}/{v['n_cases']} ({v['top1_acc']:.3f})  "
            f"Top-5={v['top5']}/{v['n_cases']} ({v['top5_acc']:.3f})  "
            f"NLL={v['mean_nll']:.3f}  Brier={v['brier_score']:.3f}  ECE={v['ece']:.3f}"
        )


if __name__ == "__main__":
    main()
