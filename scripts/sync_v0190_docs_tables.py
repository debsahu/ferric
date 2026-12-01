#!/usr/bin/env python3
"""Deterministic small-molecule documentation table generator & validator (`v0.19.0`).

Reads either the compact repo-committed report
``docs/benchmarks/v0190_r3_small_molecule_report.json`` (default) or a raw
``stepc_r3_master_report.json`` via ``--report <path>``, renders all marked
``<!-- V0190-SYNC:BEGIN <id> --> ... <!-- V0190-SYNC:END <id> -->`` blocks,
and verifies:
- All ``V0190-SYNC`` tables and summary blocks match the report JSON
- Honest cohort provenance labels (``previously viewed`` vs ``first scored in Round 3; not pre-specified; now viewed; FERRIC only``)
- Honest freeze/evaluation history flags (no ``test_set_scored_prior_to_freeze`` falsehood)
- Honest atom-/bond-line order invariance scope (no unsupported SMILES/Kekule claim)
- Handwritten headline metrics checked against the report (`README.md`, `CHANGELOG.md` Known Limitations & prose `3.0995` / `3.7827`, `TODO.md` & `MASTER_ROADMAP.md` `T24.1` `3.7827` and `T24.3` `0.1853 / 0.4223`)
- ``boot_win_frac`` naming, open ``[ ]`` status of ``T24.1``/``T24.3``, protein solver gate parity, zero ``\\u2014`` em-dashes, zero forbidden third-party tokens, and absence of stale unlabelled Round-2 numbers across:

- ``README.md``
- ``docs/specs/22-small-molecule-nmr-prediction.md``
- ``docs/manual/05-nmr1d-multiplets-and-dosy.md``
- ``docs/manual/06-mcp-and-cli-reference.md``
- ``docs/manual/07-clean-room-provenance.md``
- ``docs/manual/index.md``
- ``docs/roadmap/MASTER_ROADMAP.md``
- ``TODO.md``
- ``CHANGELOG.md``

Provenance: original clean-room Python 3 standard-library script (MIT License).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = REPO_ROOT / "docs" / "benchmarks" / "v0190_r3_small_molecule_report.json"

SYNC_BLOCK_RE = re.compile(
    r"(?P<begin><!-- V0190-SYNC:BEGIN (?P<id>[A-Za-z0-9_]+) -->\n)(?P<body>.*?)(?P<end><!-- V0190-SYNC:END (?P=id) -->)",
    re.S,
)

OWNED_DOCS = [
    "README.md",
    "docs/specs/22-small-molecule-nmr-prediction.md",
    "docs/manual/05-nmr1d-multiplets-and-dosy.md",
    "docs/manual/06-mcp-and-cli-reference.md",
    "docs/manual/07-clean-room-provenance.md",
    "docs/manual/index.md",
    "docs/roadmap/MASTER_ROADMAP.md",
    "TODO.md",
    "CHANGELOG.md",
]


def load_report(report_path: Path) -> Dict[str, Any]:
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    if raw.get("schema") == "ferric_v0190_r3_small_molecule_report_v1":
        return raw

    # Raw stepc_r3_master_report.json path: read all Step C data directly from it
    # and pull non-StepC companion data (R3 freeze/retrain/reexport, Fold-0, HOSE-5way)
    # from sibling manifests or the repo-committed distilled JSON fallback.
    fallback = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8")) if DEFAULT_REPORT.exists() else {}
    out: Dict[str, Any] = {
        "schema": "stepc_r3_master_report_live",
        "round": raw["round"],
        "wave": raw["wave"],
        "created_utc": raw["created_utc"],
        "git_head": raw["git_head"],
        "bootstrap_config": raw["bootstrap_config"],
        "cohort_1_inchikey14": raw["cohort_1_inchikey14"],
        "cohort_2_scaffold": raw["cohort_2_scaffold"],
        "cohort_3_zero_leakage_shared_test": raw["cohort_3_zero_leakage_shared_test"],
        "cohort_4_new_2024_external_nmrnet_test": raw["cohort_4_new_2024_external_nmrnet_test"],
        "post_retrain_invariance_4278": raw["post_retrain_invariance_4278"],
        "agents_md_protein_solver_gates": raw["agents_md_protein_solver_gates"],
        "round2_vs_round3_comparison": raw["round2_vs_round3_comparison"],
        "fold0_ablations": fallback.get("fold0_ablations", {}),
        "hose_covered_5way": fallback.get("hose_covered_5way", {}),
        "dataset_and_reexport": fallback.get("dataset_and_reexport", {}),
        "kekule_invariance_limitations": fallback.get("kekule_invariance_limitations", {}),
        "cohort_4_posthoc_nmrnet_overlap_sensitivity": fallback.get("cohort_4_posthoc_nmrnet_overlap_sensitivity", {}),
    }

    prov = json.loads(json.dumps(fallback.get("provenance", {})))
    prov["stepc_r3_master_report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    prov["r3_freeze_manifest_sha256"] = raw.get("freeze_manifest_sha256", prov.get("r3_freeze_manifest_sha256"))
    freeze_path_str = raw.get("freeze_manifest_path")
    if freeze_path_str and Path(freeze_path_str).exists():
        f_path = Path(freeze_path_str)
        freeze = json.loads(f_path.read_text(encoding="utf-8"))
        prov["r3_freeze_manifest_sha256"] = hashlib.sha256(f_path.read_bytes()).hexdigest()
        prov["frozen_model_and_fusion_spec"] = freeze["frozen_model_and_fusion_spec"]
        ship = freeze["shipped_repo_artifacts"]
        prov.setdefault("shipped_repo_artifacts", {})
        prov["shipped_repo_artifacts"]["nmr_gnn_v2_bin"] = {
            "bytes": ship["nmr_gnn_v2_bin"]["bytes"],
            "sha256": ship["nmr_gnn_v2_bin"]["sha256"],
        }
        prov["shipped_repo_artifacts"].setdefault("nmr_hose_v2_onmr", {})
        prov["shipped_repo_artifacts"]["nmr_hose_v2_onmr"]["bytes"] = ship["nmr_hose_v2_onmr"]["bytes"]
        prov["shipped_repo_artifacts"]["nmr_hose_v2_onmr"]["sha256"] = ship["nmr_hose_v2_onmr"]["sha256"]
        prov["shipped_repo_artifacts"]["octet_svg"] = {
            "bytes": ship["octet_svg"]["bytes"],
            "sha256": ship["octet_svg"]["sha256"],
        }
        retrain_path = f_path.parent / "retrain" / "r3_retrain_manifest.json"
        if retrain_path.exists():
            retrain = json.loads(retrain_path.read_text(encoding="utf-8"))
            prov["r3_retrain_manifest_sha256"] = hashlib.sha256(retrain_path.read_bytes()).hexdigest()
            prov["shipped_repo_artifacts"]["nmr_hose_v2_onmr"]["subtables"] = (
                retrain["splits"]["inchikey14"]["artifacts"]["pruned_onmr"]["subtables"]
            )
            prov["shipped_repo_artifacts"]["nmr_hose_v2_onmr"]["total_entries"] = (
                retrain["splits"]["inchikey14"]["artifacts"]["pruned_onmr"]["total_entries"]
            )
            prov["shipped_repo_artifacts"]["combined_gnn_plus_hose_bytes"] = (
                retrain["shipped_repo_artifacts"]["combined_gnn_plus_hose_bytes"]
            )
            prov["shipped_repo_artifacts"]["combined_gnn_plus_hose_mb"] = (
                retrain["shipped_repo_artifacts"]["combined_gnn_plus_hose_mb"]
            )
            prov["shipped_repo_artifacts"]["combined_gnn_plus_hose_mib"] = (
                retrain["shipped_repo_artifacts"]["combined_gnn_plus_hose_mib"]
            )

    # Cross-check companion hose_covered_5way against live stepc_r3_master_report.json
    for sp_key, c_key in [("inchikey14", "cohort_1_inchikey14"), ("scaffold", "cohort_2_scaffold")]:
        hc = out.get("hose_covered_5way", {}).get(sp_key, {})
        for nuc in ("13C", "ALL_1H"):
            if nuc in hc:
                live_hs = raw[c_key]["evaluations"]["y_median"]["methods"]["hose_strict"][nuc]
                hc_hs = hc[nuc]["y_median"]["hose"]
                if hc[nuc]["n_covered"] != live_hs["n_covered"]:
                    raise ValueError(
                        f"HOSE covered count mismatch on {sp_key}/{nuc}: "
                        f"{hc[nuc]['n_covered']} != {live_hs['n_covered']}"
                    )
                if abs(hc_hs["mae"] - live_hs["mae"]) > 1e-4:
                    raise ValueError(
                        f"HOSE strict MAE mismatch on {sp_key}/{nuc}: "
                        f"{hc_hs['mae']:.6f} != {live_hs['mae']:.6f}"
                    )

    out["provenance"] = prov
    return out


def f4(x: float) -> str:
    return f"{x:.4f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def pct1(x: float) -> str:
    return f"{x * 100:.1f}%"


def pct2(x: float) -> str:
    return f"{x * 100:.2f}%"


def ci4(ci: List[float]) -> str:
    return f"`[{ci[0]:.4f}, {ci[1]:.4f}]`"


def render_blocks(d: Dict[str, Any]) -> Dict[str, str]:
    prov = d["provenance"]
    ship = prov["shipped_repo_artifacts"]
    gnn_b = ship["nmr_gnn_v2_bin"]["bytes"]
    gnn_sha = ship["nmr_gnn_v2_bin"]["sha256"]
    hose_b = ship["nmr_hose_v2_onmr"]["bytes"]
    hose_sha = ship["nmr_hose_v2_onmr"]["sha256"]
    comb_b = ship["combined_gnn_plus_hose_bytes"]
    comb_mb = ship["combined_gnn_plus_hose_mb"]
    comb_mib = ship["combined_gnn_plus_hose_mib"]
    subt = ship["nmr_hose_v2_onmr"]["subtables"]

    val_scales = prov["frozen_model_and_fusion_spec"]["val_only_sigma_scales"]
    ik_sc = val_scales["shipped_inchikey14"]
    sc_sc = val_scales["unshipped_scaffold"]

    c1 = d["cohort_1_inchikey14"]
    c2 = d["cohort_2_scaffold"]
    c3 = d["cohort_3_zero_leakage_shared_test"]
    c4 = d["cohort_4_new_2024_external_nmrnet_test"]

    c1_m = c1["evaluations"]["y_median"]["methods"]
    c1_mean_m = c1["evaluations"]["y_mean"]["methods"]
    c2_m = c2["evaluations"]["y_median"]["methods"]

    c1_g = c1["preregistered_gate_status"]["against_median_targets"]
    c1_ens_c = c1_m["ensemble"]["13C"]
    c1_ens_h = c1_m["ensemble"]["ALL_1H"]
    c1_ens_ch = c1_m["ensemble"]["1H_CH"]
    c1_ens_xh = c1_m["ensemble"]["1H_XH"]
    c1_add_c = c1_m["additivity"]["13C"]

    c2_ens_c = c2_m["ensemble"]["13C"]
    c2_ens_h = c2_m["ensemble"]["ALL_1H"]
    c2_ens_ch = c2_m["ensemble"]["1H_CH"]
    c2_ens_xh = c2_m["ensemble"]["1H_XH"]
    c2_add_c = c2_m["additivity"]["13C"]

    lat = c3["latency_and_footprint"]
    fer_ms = lat["ferric_ik14_ensemble"]["ms_per_mol_1538"]
    fer_rss = lat["ferric_ik14_ensemble"]["max_rss_mb"]
    pre_nm_c = lat["nmrnet_fold0_pre3d_mps"]["nucleus_metrics"]["13C"]["forward_ms_per_mol"]
    pre_nm_h = lat["nmrnet_fold0_pre3d_mps"]["nucleus_metrics"]["1H"]["forward_ms_per_mol"]
    pre_rss = lat["nmrnet_fold0_pre3d_mps"]["peak_rss_mb"]
    reg_rdkit_ms = lat["nmrnet_fold0_regen3d_mps"]["load_stats"]["rdkit_3d_ms_per_embedded_mol"]
    reg_nm_c = lat["nmrnet_fold0_regen3d_mps"]["nucleus_metrics"]["13C"]["forward_ms_per_mol"]
    reg_nm_h = lat["nmrnet_fold0_regen3d_mps"]["nucleus_metrics"]["1H"]["forward_ms_per_mol"]
    reg_rss = lat["nmrnet_fold0_regen3d_mps"]["peak_rss_mb"]
    nm_w_mb = lat["nmrnet_weights_only_per_nucleus_mb"]
    nm_ckpt_mb = lat["nmrnet_ckpt_per_nucleus_mb"]

    pre3d_comb = c3["pre3d"]["subsets"]["combined_zero_leakage"]
    pre3d_ik = c3["pre3d"]["subsets"]["inchikey14_zero_leakage"]
    pre3d_sc = c3["pre3d"]["subsets"]["scaffold_zero_leakage"]
    reg3d_comb = c3["regen3d"]["subsets"]["combined_zero_leakage"]

    c4_org = c4["organic_chem_eval_subset"]
    c4_full = c4["full_cohort_with_organometallic_additivity_fallback"]
    c4_1467_org = c4["full_1467_sdf_organic_ferric_unseen"]
    c4_1467_full = c4["full_1467_sdf_with_om_ferric_unseen"]
    ds_re = d["dataset_and_reexport"]
    sc_n24 = ds_re["split_counts"]["new_2024_external_sdf"]
    sc_n24_ik14_cnt = sc_n24.get("unique_ik14_in_nmrnet_test_ferric_unseen", sc_n24.get("unique_ik14_in_nmrnet_test_unseen_by_both", 297))
    sc_n24_rec_cnt = sc_n24.get("records_in_nmrnet_test_ferric_unseen", sc_n24.get("records_in_nmrnet_test_unseen_by_both", 299))
    c4_ov = d["cohort_4_posthoc_nmrnet_overlap_sensitivity"]
    c4_ov_sens = c4_ov["posthoc_1h_sensitivity_from_saved_predictions"]
    ov_org = c4_ov_sens["organic_overlap_removed_posthoc"]
    ov_full = c4_ov_sens["with_organometallics_overlap_removed_posthoc"]
    r5_corr_short = prov.get("r3_freeze_manifest_correction_r5_sha256", "")[:12]
    r4_corr_short = prov.get("r3_freeze_manifest_correction_r4_sha256", "")[:12]

    blocks: Dict[str, str] = {}

    # 1. README small-molecule summary + table
    blocks["readme_small_mol_summary"] = "\n".join([
        f"Pure-Rust CPU (`{fer_ms:.2f} ms/mol`, `{fer_rss:.2f} MB` peak RSS, `{comb_mb:.2f} MB` [`{comb_mib:.2f} MiB`] embedded assets = `{gnn_b:,} B` `nmr_gnn_v2.bin` + `{hose_b:,} B` `nmr_hose_v2.onmr`, zero external runtime libraries, atom- and bond-line order-invariant on `HEAD` `3db8a88` with `v0.19.0` Kekule caveat on conjugated macrocycles and `Se+`/`Te+` rings deferred to `v0.19.1`):",
        "",
        "| Benchmark Cohort | Scope & Structure Counts | ${}^{13}\\text{C}$ MAE / RMSE (ppm) | All-${}^{1}\\text{H}$ MAE / RMSE (ppm) | `1H C-H` / `1H X-H` MAE & Notes |",
        "| :--- | :--- | :---: | :---: | :--- |",
        f"| **`InChIKey-14` Full Test (`{c1['n_test_records']:,}` recs)** | **Previously viewed** (`y_median`); `{c1['n_unique_ik14_13C']:,}` `13C` / `{c1['n_unique_ik14_1H']:,}` `1H` `ik14` | **`{f4(c1_ens_c['mae'])} / {f4(c1_ens_c['rmse'])}`** (**{c1_g['shipped_13C_gate_MAE<=1.45_RMSE<=2.80']['status']}** `<= 1.45/2.80`) | `{f4(c1_ens_h['mae'])} / {f4(c1_ens_h['rmse'])}` (**{c1_g['shipped_All1H_gate_MAE<=0.18_RMSE<=0.30']['status']}** `<= 0.18/0.30`; `T24.3` open) | `C-H {f4(c1_ens_ch['mae'])}` / `X-H {f4(c1_ens_xh['mae'])}` (`Additivity 13C`: `{f4(c1_add_c['mae'])}`, **PASS** point est. vs `<= 3.80`, CI `[3.7076, 3.8635]`; `T24.1` open) |",
        f"| **Murcko `Scaffold` Test (`{c2['n_test_records']:,}` recs)** | **Previously viewed**, `0 train/test, 0 train/val, 0 val/test` on R1 `scaffold_key` (`0 train/test, 2 train/val, 0 val/test` on R3 canonical keys), unshipped V2; `{c2['n_unique_ik14_13C']:,}` `13C` / `{c2['n_unique_ik14_1H']:,}` `1H` `ik14` | `{f4(c2_ens_c['mae'])} / {f4(c2_ens_c['rmse'])}` | `{f4(c2_ens_h['mae'])} / {f4(c2_ens_h['rmse'])}` | `C-H {f4(c2_ens_ch['mae'])}` / `X-H {f4(c2_ens_xh['mae'])}` (`Additivity 13C`: `{f4(c2_add_c['mae'])}`, **MISS** `<= 3.80`) |",
        f"| **`ZERO_LEAKAGE_SHARED_TEST` (`pre3D`, `{pre3d_comb['n_paired_unique_ik14']:,}` `ik14`)** | **Previously viewed** (R2), unused in R3 tuning; shipped `ik14` + unshipped `scaffold` V2 (`{pre3d_comb['n_paired_unique_ik14_13C']:,}` `13C` / `{pre3d_comb['n_paired_unique_ik14_1H']}` `1H` `ik14`) | `{f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `{f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}`)* | `{f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `{f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])} / {f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}`)* | `C-H {f4(pre3d_comb['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` *(vs `{f4(pre3d_comb['metrics']['1H_CH']['nmrnet_fold0']['mae'])}`)*; `ik14` subset `{f4(pre3d_ik['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(pre3d_ik['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` vs `{f4(pre3d_ik['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(pre3d_ik['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`; `Scaffold` `{f4(pre3d_sc['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(pre3d_sc['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` vs `{f4(pre3d_sc['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(pre3d_sc['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}` |",
        f"| **`ZERO_LEAKAGE_SHARED_TEST` (`regen3D`, `{reg3d_comb['n_paired_unique_ik14']:,}` `ik14`)** | **Previously viewed**; RDKit 3D regenerated (`3` conformer fails, `{reg3d_comb['n_paired_unique_ik14_13C']:,}` `13C` / `{reg3d_comb['n_paired_unique_ik14_1H']}` `1H` `ik14`) | `{f4(reg3d_comb['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(reg3d_comb['metrics']['13C']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `{f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}`)* | `{f4(reg3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(reg3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `{f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])} / {f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}`)* | `C-H {f4(reg3d_comb['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` *(vs `{f4(reg3d_comb['metrics']['1H_CH']['nmrnet_fold0']['mae'])}`)*; `NMRNet` `regen3D` speed: RDKit `{reg_rdkit_ms:.2f} ms/mol` + MPS `{reg_nm_c:.2f}/{reg_nm_h:.2f} ms/mol` (`{reg_rss:.1f} MB` RSS); `pre3D` MPS `{pre_nm_c:.2f}/{pre_nm_h:.2f} ms/mol` (`{pre_rss:.1f} MB` RSS); `{nm_w_mb:.1f} MiB` weights / `{nm_ckpt_mb:.1f} MiB` ckpt per nucleus |",
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`{c4_full['n_paired_unique_ik14']}` `ik14` / `{c4_full['n_paired_unique_mols']}` mols, NMRNet comparison not overlap-free)** | **Previously viewed** (R2); `0` FERRIC overlap; `13/297` candidates (`8/99` scored, `5/40` org) in NMRNet train by `InChIKey-14` (`0` full InChIKey); `{c4_org['n_paired_unique_ik14_13C']}` `13C` / `{c4_org['n_paired_unique_ik14_1H']}` `1H` org | `{f4(c4_org['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` org (**MISS** RMSE) / `{f4(c4_full['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_full['metrics']['13C']['ferric']['ensemble']['rmse'])}` all (**MISS**) *(vs `NMRNet` `{f4(c4_org['metrics']['13C']['nmrnet_fold0']['mae'])}` / `{f4(c4_full['metrics']['13C']['nmrnet_fold0']['mae'])}`, `13C` unchanged)* | `{f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` org (**MISS**) / `{f4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` all (**MISS**) *(vs `NMRNet` `{f4(c4_org['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}` / `{f4(c4_full['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`; post-hoc overlap-removed `{ov_org['n_structures_ik14']}/{ov_org['n_atoms_1H']}` org `{ov_org['ferric_1H_mae']:.4f}/{ov_org['ferric_1H_rmse']:.4f}` vs `{ov_org['nmrnet_1H_mae']:.4f}/{ov_org['nmrnet_1H_rmse']:.4f}`; `{ov_full['n_structures_ik14']}/{ov_full['n_atoms_1H']}` full+OM `{ov_full['ferric_1H_mae']:.4f}/{ov_full['ferric_1H_rmse']:.4f}` vs `{ov_full['nmrnet_1H_mae']:.4f}/{ov_full['nmrnet_1H_rmse']:.4f}`)* | Organic (`0` metals) misses `All-1H` (`C-H {f4(c4_org['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` vs `{f4(c4_org['metrics']['1H_CH']['nmrnet_fold0']['mae'])}`) and `Additivity 13C` (`{f4(c4_org['metrics']['13C']['ferric']['additivity']['mae'])}`, **MISS**); overlap does not explain gap; `NMRNet` Zenodo `19142375` `fold=0` |",
    ])

    # 2. Spec 22 blocks
    blocks["spec22_assets_table"] = "\n".join([
        "| Artifact | Path | Exact Size | SHA-256 Digest |",
        "| :--- | :--- | ---: | :--- |",
        f"| **`FERRIC_NMRGNN_V2` bundle** | `crates/nmr-core/data/nmr_gnn_v2.bin` | `{gnn_b:,}` B (`{gnn_b / (1024*1024):.3f} MiB`) | `{gnn_sha}` |",
        f"| **Pruned `ONMR v2` HOSE table** | `crates/nmr-core/data/nmr_hose_v2.onmr` | `{hose_b:,}` B (`{hose_b / (1024*1024):.3f} MiB`) | `{hose_sha}` |",
        f"| **Combined Embedded Total** | `nmr_gnn_v2.bin + nmr_hose_v2.onmr` | **`{comb_b:,}` B** (`{comb_mib:.2f} MiB` / `{comb_mb:.2f} MB`, `< 5 MB`) | `PASS` |",
        "",
        f"- `nmr_hose_v2.onmr` retains train-only `spheres 4..=6, count >= 2`: `{subt['c13']['entries']:,}` general ${{}}^{{13}}\\text{{C}}$, `{subt['h1']['entries']:,}` general ${{}}^{{1}}\\text{{H}}$, `{subt['solv_c13']['entries']:,}` solvent-specific ${{}}^{{13}}\\text{{C}}$, and `{subt['solv_h1']['entries']:,}` solvent-specific ${{}}^{{1}}\\text{{H}}$ entries (`{ship['nmr_hose_v2_onmr']['total_entries']:,}` total, `0` duplicate hashes).",
        f"- Separate unshipped `Scaffold` `K = 4` V2 bundle (`{prov['unshipped_scaffold_artifacts']['scaffold_gnn_v2_bin']['bytes']:,} B`, SHA-256 `{prov['unshipped_scaffold_artifacts']['scaffold_gnn_v2_bin']['sha256'][:16]}...`) + pruned HOSE (`{prov['unshipped_scaffold_artifacts']['scaffold_train_pruned_onmr']['bytes']:,} B`) uses val-only Student-$t(\\nu=5)$ sigma scales `13C={sc_sc['13C']:.2f}, 1H_CH={sc_sc['1H_CH']:.2f}, 1H_XH={sc_sc['1H_XH']:.2f}`; shipped `InChIKey-14` uses val-only scales `13C={ik_sc['13C']:.2f}, 1H_CH={ik_sc['1H_CH']:.2f}, 1H_XH={ik_sc['1H_XH']:.2f}`.",
        f"- Pure-Rust CPU runtime footprint & speed (`ZERO_LEAKAGE_SHARED_TEST`, `1,538` molecules): **`{fer_ms:.2f} ms/mol`** (`{lat['ferric_ik14_ensemble']['wall_sec']:.2f} s` wall time, `{fer_rss:.2f} MB` peak RSS).",
    ])

    blocks["spec22_gate_scorecard"] = "\n".join([
        "| Gate ID & Task | Original Limit | `InChIKey-14` (`y_median` / `y_mean`, **previously viewed**, `{:,}` `13C` / `{:,}` `1H` `ik14`) | 95% Molecule CI (`MAE` / `RMSE`) | Verdict | Secondary Post-Hoc Diagnostic |".format(c1["n_unique_ik14_13C"], c1["n_unique_ik14_1H"]),
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
        f"| **`T24.3` ${{}}^{{13}}\\text{{C}}$ Shipped Ensemble** | `MAE <= 1.45 / RMSE <= 2.80 ppm` | `{f4(c1_ens_c['mae'])} / {f4(c1_ens_c['rmse'])}` (`{f4(c1_mean_m['ensemble']['13C']['mae'])} / {f4(c1_mean_m['ensemble']['13C']['rmse'])}` mean) | {ci4(c1_ens_c['bootstrap']['mae_ci95'])} / {ci4(c1_ens_c['bootstrap']['rmse_ci95'])} | **{c1_g['shipped_13C_gate_MAE<=1.45_RMSE<=2.80']['status']}** | `--` |",
        f"| **`T24.3` All-${{}}^{{1}}\\text{{H}}$ Shipped Ensemble** | `MAE <= 0.18 / RMSE <= 0.30 ppm` *(all 1H, no C-H filter)* | `{f4(c1_ens_h['mae'])} / {f4(c1_ens_h['rmse'])}` (`{f4(c1_mean_m['ensemble']['ALL_1H']['mae'])} / {f4(c1_mean_m['ensemble']['ALL_1H']['rmse'])}` mean) | {ci4(c1_ens_h['bootstrap']['mae_ci95'])} / {ci4(c1_ens_h['bootstrap']['rmse_ci95'])} | **{c1_g['shipped_All1H_gate_MAE<=0.18_RMSE<=0.30']['status']}** | `1H C-H` (`n = {c1_ens_ch['n_total']:,}`): `{f4(c1_ens_ch['mae'])} / {f4(c1_ens_ch['rmse'])} ppm`; `1H X-H` (`n = {c1_ens_xh['n_total']:,}`): `{f4(c1_ens_xh['mae'])} / {f4(c1_ens_xh['rmse'])} ppm` |",
        f"| **`T24.1` Additivity Fallback ${{}}^{{13}}\\text{{C}}$** | `MAE <= 3.80 ppm` | `{f4(c1_add_c['mae'])} / {f4(c1_add_c['rmse'])}` (`{f4(c1_mean_m['additivity']['13C']['mae'])} / {f4(c1_mean_m['additivity']['13C']['rmse'])}` mean) | {ci4(c1_add_c['bootstrap']['mae_ci95'])} / {ci4(c1_add_c['bootstrap']['rmse_ci95'])} | **{c1_g['additivity_13C_gate_MAE<=3.80']['status']}** *(CI crosses 3.80)* | Still **MISS** on `Scaffold` (`{f4(c2_add_c['mae'])}`) & `NEW_2024` (`{f4(c4_org['metrics']['13C']['ferric']['additivity']['mae'])}` org / `{f4(c4_full['metrics']['13C']['ferric']['additivity']['mae'])}` full); down from `6.8036` (`v0.18.0`) & `3.8064` (R2) |",
    ])

    p1 = c1["unrounded_rust_vs_python_parity"]
    p2 = c2["unrounded_rust_vs_python_parity"]
    q1 = c1["float32_vs_int8_summary"]
    q2 = c2["float32_vs_int8_summary"]
    blocks["spec22_parity_table"] = "\n".join([
        "| Split (`ALL` test records) | Records | ${}^{13}\\text{C}$ / ${}^{1}\\text{H}$ Atoms | Unrounded Rust-vs-Py Max $\\|\\Delta\\mu\\|$ | Quantization (`float32 -> int8` `13C` MAE / `All-1H` MAE) |",
        "| :--- | ---: | :---: | :---: | :---: |",
        f"| **`InChIKey-14` (`nmr_gnn_v2.bin`)** | `{c1['n_test_records']:,}` | `{c1['n_c13_atoms']:,}` / `{c1['n_1h_atoms']:,}` | **`{p1['max_c13_mu_diff_ppm']:.3e} ppm`** (`13C`) / `{p1['max_h1_mu_diff_ppm']:.3e} ppm` (`1H`) | `{f4(q1['13C']['float32']['mae'])} -> {f4(q1['13C']['int8']['mae'])}` (`13C`) / `{f4(q1['1H']['float32']['ALL_1H']['mae'])} -> {f4(q1['1H']['int8']['ALL_1H']['mae'])}` (`All-1H`) |",
        f"| **`Scaffold` (`K = 4, 75` ep, separate)** | `{c2['n_test_records']:,}` | `{c2['n_c13_atoms']:,}` / `{c2['n_1h_atoms']:,}` | **`{p2['max_c13_mu_diff_ppm']:.3e} ppm`** (`13C`) / `{p2['max_h1_mu_diff_ppm']:.3e} ppm` (`1H`) | `{f4(q2['13C']['float32']['mae'])} -> {f4(q2['13C']['int8']['mae'])}` (`13C`) / `{f4(q2['1H']['float32']['ALL_1H']['mae'])} -> {f4(q2['1H']['int8']['ALL_1H']['mae'])}` (`All-1H`) |",
    ])

    # Fold-0 ablation table (all 11 runs + 3-fold OOF)
    f0 = d.get("fold0_ablations", {})
    f0_lines = [
        "> **Same-Fold Disclosure & No Pre-Committed Selection Rule (`P2-1`)**: All 11 runs below are evaluated on the **identical Fold-0 validation split** (`11,961` records in `R2_DEV`, `mean` targets as primary comparison column alongside `median` targets). **No formal pre-committed selection rule existed in Round 2.** In particular, `e2_median_baseline_huber_st5` (`1.2857` `13C` / `0.2210` `All-1H`) does not beat `e0_baseline_mean` (`1.2825` / `0.2210`) on Fold-0 MAE, and both `e2_median_huber_gauss` (`1.2839`) and `e2_median_joint_st5` (`1.2791`) score lower on `13C` MAE than `e2_median_baseline_huber_st5`. On Fold-0, the chosen `e3c_shared_dual` (`1.1817` `13C` / `0.1940` `1H` / `0.8733` `X-H`) trades `+0.0127 ppm` `13C` MAE against `e3c_sep_scaled` (`1.1691` `13C` / `0.2027` `1H` / `0.8936` `X-H`; 95% CI `[+0.0069, +0.0185]`) for `-0.0086 ppm` `All-1H` MAE.",
        "",
        "| Run ID | Eval Split | Loss / Features | `13C` MAE (mean) | `13C` RMSE (mean) | `All-1H` MAE (mean) | `1H` RMSE (mean) | `1H C-H` MAE | `1H X-H` MAE | `13C` / `1H` MAE (median) |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for run in f0.get("runs", []):
        em = run["eval_mean_targets"]
        ed = run["eval_median_targets"]
        f0_lines.append(
            f"| `{run['run_id']}` | Fold 0 | `{run['loss']}` / `{run['features']}` | `{f4(em['13C_mae'])}` | `{f4(em['13C_rmse'])}` | `{f4(em['ALL_1H_mae'])}` | `{f4(em['ALL_1H_rmse'])}` | `{f4(em['1H_CH_mae'])}` | `{f4(em['1H_XH_mae'])}` | `{f4(ed['13C_mae'])}` / `{f4(ed['ALL_1H_mae'])}` |"
        )
    oof3 = f0.get("three_fold_oof_mean_targets", {})
    if "e0_baseline_mean" in oof3 and "e3c_shared_dual" in oof3:
        e0_3 = oof3["e0_baseline_mean"]
        sd_3 = oof3["e3c_shared_dual"]
        f0_lines.append(
            f"| `e0_baseline_mean` *(3-fold OOF)* | `R2_DEV` 3-fold | `huber_st5` / `V1 (44/14)` | `{f4(e0_3['13C_mae'])}` | `{f4(e0_3['13C_rmse'])}` | `{f4(e0_3['ALL_1H_mae'])}` | `{f4(e0_3['ALL_1H_rmse'])}` | `{f4(e0_3['1H_CH_mae'])}` | `{f4(e0_3['1H_XH_mae'])}` | `--` |"
        )
        f0_lines.append(
            f"| `e3c_shared_dual` *(3-fold OOF)* | `R2_DEV` 3-fold | `huber_st5` / `V2 (92/18)` | `{f4(sd_3['13C_mae'])}` | `{f4(sd_3['13C_rmse'])}` | `{f4(sd_3['ALL_1H_mae'])}` | `{f4(sd_3['ALL_1H_rmse'])}` | `{f4(sd_3['1H_CH_mae'])}` | `{f4(sd_3['1H_XH_mae'])}` | `--` |"
        )
    blocks["spec22_fold0_ablation"] = "\n".join(f0_lines)

    def render_5way_table(methods_dict: Dict[str, Any], label_ens: str) -> str:
        rows = [
            "| Nucleus / Subset | Predictor | Coverage | MAE [95% CI] | RMSE [95% CI] | MedAE | P95 AE | Max AE | `1σ` / `2σ` Cov |",
            "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
        ]
        ordered_methods = [
            ("v0180", "`v0.18.0` (legacy tag)"),
            ("additivity", "`Additivity` (E7 + R2-P1-2)"),
            ("hose_strict", "`HOSE strict` (train-only)"),
            ("hose_full", "`HOSE` full-with-fallback"),
            ("gnn", "`GNN only (int8)`"),
            ("ensemble", label_ens),
        ]
        for nuc, nuc_label in [("13C", "**${}^{13}\\text{C}$**"), ("ALL_1H", "**All ${}^{1}\\text{H}$**"), ("1H_CH", "**${}^{1}\\text{H}$ C-H**"), ("1H_XH", "**${}^{1}\\text{H}$ X-H**")]:
            for idx_m, (mk, mlabel) in enumerate(ordered_methods):
                md = methods_dict[mk][nuc]
                n_cov = md["n_covered"]
                n_tot = md["n_total"]
                cov_s = f"`{pct2(md['coverage'])}` (`{n_cov:,}`)"
                n_col = f"{nuc_label} (`n = {n_tot:,}`)" if idx_m == 0 else nuc_label
                rows.append(
                    f"| {n_col} | {mlabel} | {cov_s} | `{f4(md['mae'])}` {ci4(md['bootstrap']['mae_ci95'])} | `{f4(md['rmse'])}` {ci4(md['bootstrap']['rmse_ci95'])} | `{f3(md['medae'])}` | `{f3(md['p95'])}` | `{f3(md['max'])}` | `{pct1(md['cov_1s'])} / {pct1(md['cov_2s'])}` |"
                )
        return "\n".join(rows)

    blocks["spec22_ik14_5way_full"] = render_5way_table(c1_m, "**`GNN + HOSE` (shipped)**")
    blocks["spec22_scaffold_5way_full"] = render_5way_table(c2_m, "**`GNN + HOSE` (unshipped scaffold)**")

    # 5-way on identical HOSE-covered atoms
    hc5 = d.get("hose_covered_5way", {})
    hc_rows = [
        "| Split & Nucleus (`y_median` / `y_mean` on identical HOSE-covered atoms) | Predictor | `n` Atoms (`ik14` Clusters) | MAE [95% CI] (`y_median`) | RMSE [95% CI] (`y_median`) | MedAE | MAE (`y_mean`) |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: |",
    ]
    for sp_key, sp_lbl in [("inchikey14", "`InChIKey-14`"), ("scaffold", "`Scaffold`")]:
        sp_d = hc5.get(sp_key, {})
        for nuc, nuc_lbl in [("13C", "${}^{13}\\text{C}$"), ("ALL_1H", "${}^{1}\\text{H}$")]:
            nd = sp_d.get(nuc, {})
            ym = nd.get("y_median", {})
            yn = nd.get("y_mean", {})
            for idx_m, (mk, mlabel) in enumerate([
                ("v0180", "`v0.18.0` (legacy tag)"),
                ("additivity", "`Additivity`"),
                ("hose", "`HOSE strict`"),
                ("gnn", "`GNN only (int8)`"),
                ("ensemble", "**`GNN + HOSE`**"),
            ]):
                md = ym[mk]
                mn = yn[mk]
                lbl = f"{sp_lbl} {nuc_lbl}" if idx_m == 0 else f"{sp_lbl} {nuc_lbl}"
                hc_rows.append(
                    f"| {lbl} | {mlabel} | `{md['n_atoms']:,}` (`{md['n_clusters']:,}`) | `{f4(md['mae'])}` {ci4(md['mae_ci95'])} | `{f4(md['rmse'])}` {ci4(md['rmse_ci95'])} | `{f4(md['medae'])}` | `{f4(mn['mae'])}` |"
                )
    blocks["spec22_5way_hose_covered"] = "\n".join(hc_rows)

    # Calibration + Solvent + Class strata
    c1_bd = c1["evaluations"]["y_median"]["breakdowns"]["ensemble"]
    cal_lines = [
        f"1. **Empirical `1σ / 2σ / 3σ` Coverage & Frozen Scale Distinction (`P2-1`, `P2-4`)**: Reported `sd_ppm` (`±σ`) is a heteroscedastic Student-$t(\\nu = 5)$ scale parameter, **not** a Gaussian `68% / 95%` confidence interval. Shipped `InChIKey-14` calibrates GNN sigma scales strictly on `val_spectrum_ids` via Student-$t(\\nu=5)$ NLL (`{ik_sc['13C']:.2f} / {ik_sc['1H_CH']:.2f} / {ik_sc['1H_XH']:.2f}`; unshipped `Scaffold` `{sc_sc['13C']:.2f} / {sc_sc['1H_CH']:.2f} / {sc_sc['1H_XH']:.2f}`), and `nmr_predict.rs` feeds these directly into inverse-variance fusion **without** applying the exploratory `R2_DEV` 3-fold OOF CV post-fusion multipliers (`1.31 / 1.30 / 2.20` from `E6_E8_oof_fusion_and_calibration`, which gave `~67%–69%` OOF `1σ` coverage):",
        f"   - **`InChIKey-14` (`GNN+HOSE`, previously viewed)**: `13C` `1σ = {pct1(c1_ens_c['cov_1s'])}`, `2σ = {pct1(c1_ens_c['cov_2s'])}`, `3σ = {pct1(c1_ens_c['cov_3s'])}` (conformal `q68 = {f2(c1_ens_c['conformal_q68'])}x`, `q95 = {f2(c1_ens_c['conformal_q95'])}x`); `All-1H` `{pct1(c1_ens_h['cov_1s'])} / {pct1(c1_ens_h['cov_2s'])} / {pct1(c1_ens_h['cov_3s'])}` (`q68 = {f2(c1_ens_h['conformal_q68'])}x`, `q95 = {f2(c1_ens_h['conformal_q95'])}x`); `1H C-H` `{pct1(c1_ens_ch['cov_1s'])} / {pct1(c1_ens_ch['cov_2s'])} / {pct1(c1_ens_ch['cov_3s'])}`; `1H X-H` `{pct1(c1_ens_xh['cov_1s'])} / {pct1(c1_ens_xh['cov_2s'])} / {pct1(c1_ens_xh['cov_3s'])}` (`q68 = {f2(c1_ens_xh['conformal_q68'])}x`, `q95 = {f2(c1_ens_xh['conformal_q95'])}x`).",
        f"   - **`Scaffold` (`GNN+HOSE`, previously viewed, unshipped)**: `13C` `{pct1(c2_ens_c['cov_1s'])} / {pct1(c2_ens_c['cov_2s'])} / {pct1(c2_ens_c['cov_3s'])}` (`q68 = {f2(c2_ens_c['conformal_q68'])}x`, `q95 = {f2(c2_ens_c['conformal_q95'])}x`); `All-1H` `{pct1(c2_ens_h['cov_1s'])} / {pct1(c2_ens_h['cov_2s'])} / {pct1(c2_ens_h['cov_3s'])}` (`q68 = {f2(c2_ens_h['conformal_q68'])}x`, `q95 = {f2(c2_ens_h['conformal_q95'])}x`); `1H C-H` `{pct1(c2_ens_ch['cov_1s'])} / {pct1(c2_ens_ch['cov_2s'])} / {pct1(c2_ens_ch['cov_3s'])}`; `1H X-H` `{pct1(c2_ens_xh['cov_1s'])} / {pct1(c2_ens_xh['cov_2s'])} / {pct1(c2_ens_xh['cov_3s'])}`.",
        f"   - **`NEW_2024_EXTERNAL_NMRNET_TEST` (previously viewed)**: Uncertainties are substantially **narrower** on the new 2024 cohort (`Organic`: `13C` `{pct1(c4_org['metrics']['13C']['ferric']['ensemble']['cov_1s'])} / {pct1(c4_org['metrics']['13C']['ferric']['ensemble']['cov_2s'])}`, `All-1H` **`{pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])} / {pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`**; `Full incl. OM`: `13C` `{pct1(c4_full['metrics']['13C']['ferric']['ensemble']['cov_1s'])} / {pct1(c4_full['metrics']['13C']['ferric']['ensemble']['cov_2s'])}`, `All-1H` `{pct1(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])} / {pct1(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`).",
        f"2. **Solvent Coverage & Class Strata (`P2-3`, `InChIKey-14` `GNN+HOSE`)**: `{c1_bd['13C']['by_solvent']['Other']['n_total'] / c1_ens_c['n_total'] * 100:.1f}%` of ${{}}^{{13}}\\text{{C}}$ targets (`{c1_bd['13C']['by_solvent']['Other']['n_total']:,} / {c1_ens_c['n_total']:,}`) and `{c1_bd['ALL_1H']['by_solvent']['Other']['n_total'] / c1_ens_h['n_total'] * 100:.1f}%` of ${{}}^{{1}}\\text{{H}}$ targets (`{c1_bd['ALL_1H']['by_solvent']['Other']['n_total']:,} / {c1_ens_h['n_total']:,}`) belong to `Other`:",
        "",
        "| Stratum (`InChIKey-14`, `GNN+HOSE`) | ${}^{13}\\text{C}$ `n` | ${}^{13}\\text{C}$ MAE | ${}^{13}\\text{C}$ RMSE | ${}^{1}\\text{H}$ `n` | `All-1H` MAE | `All-1H` RMSE | `1H C-H` MAE / RMSE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for sv_key, sv_lbl in [
        ("KNOWN_SOLVENTS_ALL (<6)", "**`KNOWN_SOLVENTS_ALL (<6)`**"),
        ("CDCl3", "`CDCl3`"),
        ("DMSO-d6", "`DMSO-d6`"),
        ("CD3OD", "`CD3OD`"),
        ("D2O", "`D2O`"),
        ("Acetone-d6", "`Acetone-d6`"),
        ("C6D6", "`C6D6`"),
        ("Other", "`Other` (unreported / non-canonical)"),
    ]:
        sc13 = c1_bd["13C"]["by_solvent"][sv_key]
        sh1 = c1_bd["ALL_1H"]["by_solvent"][sv_key]
        sch = c1_bd["1H_CH"]["by_solvent"][sv_key]
        cal_lines.append(
            f"| {sv_lbl} | `{sc13['n_total']:,}` | `{f4(sc13['mae'])}` | `{f4(sc13['rmse'])}` | `{sh1['n_total']:,}` | `{f4(sh1['mae'])}` | `{f4(sh1['rmse'])}` | `{f4(sch['mae'])} / {f4(sch['rmse'])}` |"
        )
    for cl_a, cl_b in [("aromatic", "sp3_aliphatic_C"), ("sp3_alpha_ONF", "carbonyl"), ("sp2_alkene_other", "sp")]:
        c_a = c1_bd["13C"]["by_class"][cl_a]
        c_b = c1_bd["13C"]["by_class"][cl_b]
        h_a = c1_bd["ALL_1H"]["by_class"][cl_a]
        h_b = c1_bd["ALL_1H"]["by_class"][cl_b]
        ch_a = c1_bd["1H_CH"]["by_class"][cl_a]
        ch_b = c1_bd["1H_CH"]["by_class"][cl_b]
        cal_lines.append(
            f"| Class: `{cl_a}` / `{cl_b}` | `{c_a['n_total']:,}` / `{c_b['n_total']:,}` | `{f4(c_a['mae'])}` / `{f4(c_b['mae'])}` | `{f4(c_a['rmse'])}` / `{f4(c_b['rmse'])}` | `{h_a['n_total']:,}` / `{h_b['n_total']:,}` | `{f4(h_a['mae'])}` / `{f4(h_b['mae'])}` | `{f4(h_a['rmse'])}` / `{f4(h_b['rmse'])}` | `{f4(ch_a['mae'])}` / `{f4(ch_b['mae'])}` MAE |"
        )
    het_h = c1_bd["ALL_1H"]["by_class"]["heteroatom_attached"]
    cal_lines.append(
        f"| Class: `heteroatom_attached` | `--` | `--` | `--` | `{het_h['n_total']:,}` | `{f4(het_h['mae'])}` | `{f4(het_h['rmse'])}` | `--` |"
    )
    blocks["spec22_calibration_strata"] = "\n".join(cal_lines)

    # Spec 22 NMRNet comparison table
    nn_lines = [
        "| Cohort (**Previously Viewed** in R2; Unused in R3 Tuning) | `ik14` (`13C`/`1H`) / `mols` | Atoms | Nucleus / Subset | FERRIC `GNN+HOSE` MAE [95% CI] / RMSE [95% CI] | `NMRNet` (fold 0) MAE [95% CI] / RMSE [95% CI] | Paired $\\Delta\\text{MAE}$ / `boot_win_frac` |",
        "| :--- | :---: | ---: | :--- | :---: | :---: | :---: |",
    ]
    def add_nn_rows(label: str, sub: Dict[str, Any], nuclei: List[Tuple[str, str]]) -> None:
        ik_str = f"`{sub['n_paired_unique_ik14']:,}` (`{sub['n_paired_unique_ik14_13C']:,}`/`{sub['n_paired_unique_ik14_1H']:,}`) / `{sub['n_paired_unique_mols']:,}`"
        for nuc, nlabel in nuclei:
            nm = sub["metrics"][nuc]
            fe = nm["ferric"]["ensemble"]
            nn = nm["nmrnet_fold0"]
            pd = nm["paired_diff_ferric_minus_nmrnet"]["ensemble"]
            nn_lines.append(
                f"| {label} | {ik_str} | `{fe['n_total']:,}` | {nlabel} | `{f4(fe['mae'])}` {ci4(fe['bootstrap']['mae_ci95'])} / `{f4(fe['rmse'])}` {ci4(fe['bootstrap']['rmse_ci95'])} | `{f4(nn['mae'])}` {ci4(nn['bootstrap']['mae_ci95'])} / `{f4(nn['rmse'])}` {ci4(nn['bootstrap']['rmse_ci95'])} | `{pd['delta_mae']:+.4f}` / `{pd['boot_win_frac']:.3f}` |"
            )

    add_nn_rows("**`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `ik14` shipped V2)", pre3d_ik, [("13C", "${}^{13}\\text{C}$"), ("ALL_1H", "All-${}^{1}\\text{H}$"), ("1H_CH", "`1H C-H`")])
    add_nn_rows("**`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, `Scaffold` unshipped V2)", pre3d_sc, [("13C", "${}^{13}\\text{C}$"), ("ALL_1H", "All-${}^{1}\\text{H}$"), ("1H_CH", "`1H C-H`")])
    add_nn_rows("**`ZERO_LEAKAGE_SHARED_TEST`** (`pre3D`, **Combined**)", pre3d_comb, [("13C", "**${}^{13}\\text{C}$**"), ("ALL_1H", "**All-${}^{1}\\text{H}$**"), ("1H_CH", "`1H C-H`")])
    add_nn_rows("**`ZERO_LEAKAGE_SHARED_TEST`** (`regen3D`, **Combined**, `3` RDKit fails)", reg3d_comb, [("13C", "**${}^{13}\\text{C}$**"), ("ALL_1H", "**All-${}^{1}\\text{H}$**"), ("1H_CH", "`1H C-H`")])
    add_nn_rows("**`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, `0` metals, **not overlap-free** for NMRNet)", c4_org, [("13C", "**${}^{13}\\text{C}$** (**MISS** RMSE)"), ("ALL_1H", "**All-${}^{1}\\text{H}$** (**MISS**)"), ("1H_CH", "`1H C-H`")])
    nn_lines.append(
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Organic`, **post-hoc sensitivity, overlap removed**, `0` metals) | `{ov_org['n_structures_ik14']}` (`{ov_org['n_structures_ik14']}` `1H`) | `{ov_org['n_atoms_1H']:,}` | **All-${{}}^{{1}}\\text{{H}}$** (**MISS**, `13C` unchanged) | `{ov_org['ferric_1H_mae']:.4f}` / `{ov_org['ferric_1H_rmse']:.4f}` | `{ov_org['nmrnet_1H_mae']:.4f}` / `{ov_org['nmrnet_1H_rmse']:.4f}` | Overlap removed (`5` org `ik14` excluded; saved predictions; no CIs) |"
    )
    add_nn_rows("**`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. 60 organometallics`, **not overlap-free** for NMRNet)", c4_full, [("13C", "**${}^{13}\\text{C}$** (**MISS**)"), ("ALL_1H", "**All-${}^{1}\\text{H}$** (**MISS**)"), ("1H_CH", "`1H C-H`")])
    nn_lines.append(
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST`** (`Full incl. OM`, **post-hoc sensitivity, overlap removed**) | `{ov_full['n_structures_ik14']}` (`{ov_full['n_structures_ik14']}` `1H`) | `{ov_full['n_atoms_1H']:,}` | **All-${{}}^{{1}}\\text{{H}}$** (**MISS**, `13C` unchanged) | `{ov_full['ferric_1H_mae']:.4f}` / `{ov_full['ferric_1H_rmse']:.4f}` | `{ov_full['nmrnet_1H_mae']:.4f}` / `{ov_full['nmrnet_1H_rmse']:.4f}` | Overlap removed (`8` `ik14` excluded; saved predictions; no CIs) |"
    )

    ck = c3["nmrnet_checkpoint_audit"]
    nn_lines.extend([
        "",
        f"- **Matched Speed & Resource Caveat (`pre3D` vs `regen3D`)**: On `ZERO_LEAKAGE_SHARED_TEST` (`1,538` molecules), FERRIC runs in pure Rust CPU at **`{fer_ms:.2f} ms/mol`** (`{fer_rss:.2f} MB` peak RSS) from **`{comb_mb:.2f} MB`** (`{comb_mib:.2f} MiB`) of embedded assets. `NMRNet` uses `181.6 MiB` weights-only / `{nm_ckpt_mb:.1f} MiB` checkpoint per nucleus (`~1.09 GB` for `13C + 1H`): with `pre3D` (dataset-supplied 3D coordinates), MPS forward latency is `{pre_nm_c:.2f} ms/mol` (`13C`) and `{pre_nm_h:.2f} ms/mol` (`1H`, `{pre_rss:.1f} MB` RSS); with `regen3D` (RDKit 3D conformer generation `{reg_rdkit_ms:.2f} ms/mol`, `3/1,538` conformers failed) + MPS forward `{reg_nm_c:.2f}/{reg_nm_h:.2f} ms/mol`, peak RSS is `{reg_rss:.1f} MB`.",
        f"- **Checkpoint Selection & Unshipped Model Caveats**: (1) Combined `ZERO_LEAKAGE_SHARED_TEST` uses FERRIC's shipped `InChIKey-14` V2 bundle for the `{pre3d_ik['n_paired_unique_ik14']}` `ik14` subset and the separate **unshipped** `Scaffold` V2 bundle for the `{pre3d_sc['n_paired_unique_ik14']}` `Scaffold` subset (`713` scaffold-only). (2) `NMRNet`'s Zenodo `{ck['zenodo_record']}` `checkpoint_best.pt` weights use `split_mode={ck['split_mode']}`, `nfolds={ck['nfolds']}`, `fold={ck['fold']}`, `cv_seed={ck['cv_seed']}`, `best_checkpoint_metric={ck['best_checkpoint_metric']}` on `train.lmdb`, and upstream per-epoch training logs are not bundled in the Zenodo release.",
        f"- **`new_2024_external.sdf` Full Context, NMRNet Overlap Disclosure & Gate Verdicts (`first scored in Round 3; not pre-specified; now viewed; FERRIC only`)**: Full `new_2024_external.sdf` contains `{sc_n24['records_total']:,}` records (`{sc_n24['unique_ik14_total']:,}` unique `ik14`), with **`0` FERRIC overlap** across all `1,423` structures. However, the original `overlap_audit.json` (`fab1c8d5...`) / `audit_overlap.py` (`d5d86399...`) name `'unseen by both'` for the `{sc_n24_rec_cnt}`-record (`{sc_n24_ik14_cnt}` `ik14`) candidate subset is **wrong**: it removed FERRIC training data only, and by `InChIKey-14`, `13` of the `297` candidates (`8` of the `99` scored structures, including `5` of the `40` organic ones; `0` full InChIKeys) appear in `NMRNet`'s training portion (`1,139 / 1,423` in full file). Therefore the `99`-`ik14` `NEW_2024_EXTERNAL_NMRNET_TEST` comparison is labeled **not overlap-free** for NMRNet (`ZERO_LEAKAGE_SHARED_TEST` does exclude NMRNet train and is unaffected; future holdouts and NMRNet comparisons must use the corrected filter excluding both tools' training data). All `8` overlapping scored structures have `1H` shifts only (`13C` is unchanged). In the post-hoc sensitivity analysis computed from saved predictions, excluding those structures yields `1H` MAE/RMSE: organic (`22` structures / `719` atoms) FERRIC `{ov_org['ferric_1H_mae']:.4f} / {ov_org['ferric_1H_rmse']:.4f}` vs NMRNet `{ov_org['nmrnet_1H_mae']:.4f} / {ov_org['nmrnet_1H_rmse']:.4f}`; with organometallics (`59` / `882`) FERRIC `{ov_full['ferric_1H_mae']:.4f} / {ov_full['ferric_1H_rmse']:.4f}` vs NMRNet `{ov_full['nmrnet_1H_mae']:.4f} / {ov_full['nmrnet_1H_rmse']:.4f}` -- FERRIC still misses the `1H` gate and overlap does not explain its gap to NMRNet. Subsets of all `1,467` records (first scored in Round 3; not pre-specified; now viewed; FERRIC only): `full_1467_sdf_organic_ferric_unseen` (`{c4_1467_org['n_unique_ik14_13C']}` `13C` / `{c4_1467_org['n_unique_ik14_1H']}` `1H` `ik14`) gets `13C {f4(c4_1467_org['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_1467_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` (**PASS**), `All-1H {f4(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` (`3,993` paired; CLI parent-atom `3,700` rows `0.2519 / 0.4165`, both **MISS**), `Additivity {f4(c4_1467_org['metrics']['13C']['ferric']['additivity']['mae'])}` (**MISS**); `full_1467_sdf_with_om_ferric_unseen` (`{c4_1467_full['n_unique_ik14_13C']}` `13C` / `{c4_1467_full['n_unique_ik14_1H']}` `1H` `ik14`) gets `13C {f4(c4_1467_full['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_1467_full['metrics']['13C']['ferric']['ensemble']['rmse'])}` (**MISS**), `All-1H {f4(c4_1467_full['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_1467_full['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` (**MISS**), `Additivity {f4(c4_1467_full['metrics']['13C']['ferric']['additivity']['mae'])}` (**MISS**). Crucially, on the `0`-metal `organic_chem_eval_subset` (`99`-`ik14` cohort), FERRIC still misses `All-1H` (`{f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}`, `1H C-H {f4(c4_org['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` vs `NMRNet` `{f4(c4_org['metrics']['1H_CH']['nmrnet_fold0']['mae'])}`) and `13C` RMSE (`{f4(c4_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` vs `2.80`), so the organic `1H` gap is intrinsic and **not** caused by organometallics.",
    ])
    blocks["spec22_nmrnet_comparison"] = "\n".join(nn_lines)

    # Spec 22 invariance summary
    inv = d["post_retrain_invariance_4278"]["modes"]
    blocks["spec22_invariance_summary"] = "\n".join([
        f"- **Post-Retrain 4,278-Molecule Atom- and Bond-Line Order Invariance Audit (`HEAD` `{d['git_head'][:7]}`, same Kekule form)**: Across `4,278` `InChIKey-14` test molecules (`46,870` target atom rows per ordering) with atom and bond lines shuffled `8` times BEFORE parsing while keeping each record's supplied Kekule form fixed, `eps > 1e-6` changing molecules = **`0`** and formatted `2f/4f` changing molecules = **`0`** across all 4 modes (`ensemble`, `gnn`, `hose`, `additivity`), with `0` `ShiftSource` mismatches, `max_13c_delta = 0.0`, `max_1h_delta = 0.0` (`1` molecule `mol_id=10929` shows `max_sd_delta = {inv['ensemble']['max_sd_delta']:.3e}` in raw `f64` < `1e-6` under `ensemble`/`gnn`, `0.0` in `hose`/`additivity`). Separately, an independent 3-variant RDKit Kekule check (`V0190_R3_CLAUDE_VERDICT.md`) found `6 / 4,278` `InChIKey-14` (`4` additivity) and `16 / 4,319` `Scaffold` (`15` additivity) molecules (`20` unique `GNN+HOSE` molecules: `17` conjugated macrocycles such as porphyrins/`2296` up to `19.6 ppm` `13C`, plus `3` selenopyryliums up to `1.52 ppm` `1H`; `CC1=CC=CC=[Se+]1` vs `CC1=[Se+]C=CC=C1` gives `169.8 vs 196.0 ppm` = `26.2 ppm` `13C`; `Te+` rings use additivity fallback; `N-phenylsydnone` alternate formal-charge Lewis SMILES differ). Code fix is deferred to `v0.19.1` (`T25.0`).",
    ])

    # 3. Manual Ch. 5 small-molecule benchmark table
    blocks["manual05_small_mol_table"] = "\n".join([
        "| Benchmark Cohort & Provenance Label (Unused in R3 Tuning) | Unique `ik14` (`13C` / `1H`) | ${}^{13}\\text{C}$ MAE [95% CI] / RMSE [95% CI] | `All-1H` MAE [95% CI] / RMSE [95% CI] | `1H C-H` / `X-H` MAE & `Additivity` `13C` | Gate Verdicts & `1σ`/`2σ` Coverage |",
        "| :--- | :---: | :---: | :---: | :--- | :--- |",
        f"| **`InChIKey-14` full (`{c1['n_test_records']:,}` recs, previously viewed)** | `{c1['n_unique_ik14']:,}` (`{c1['n_unique_ik14_13C']:,}` / `{c1['n_unique_ik14_1H']:,}`) | `{f4(c1_ens_c['mae'])}` {ci4(c1_ens_c['bootstrap']['mae_ci95'])} / `{f4(c1_ens_c['rmse'])}` {ci4(c1_ens_c['bootstrap']['rmse_ci95'])} | `{f4(c1_ens_h['mae'])}` {ci4(c1_ens_h['bootstrap']['mae_ci95'])} / `{f4(c1_ens_h['rmse'])}` {ci4(c1_ens_h['bootstrap']['rmse_ci95'])} | `C-H {f4(c1_ens_ch['mae'])}` / `X-H {f4(c1_ens_xh['mae'])}`; `Add {f4(c1_add_c['mae'])}` {ci4(c1_add_c['bootstrap']['mae_ci95'])} | `13C` **PASS**, `All-1H` **MISS**, `Add 13C` **PASS** *(CI crosses 3.80)*; `13C {pct1(c1_ens_c['cov_1s'])}/{pct1(c1_ens_c['cov_2s'])}`, `1H {pct1(c1_ens_h['cov_1s'])}/{pct1(c1_ens_h['cov_2s'])}` |",
        f"| **Murcko `Scaffold` (`{c2['n_test_records']:,}` recs, previously viewed, unshipped V2)** | `{c2['n_unique_ik14']:,}` (`{c2['n_unique_ik14_13C']:,}` / `{c2['n_unique_ik14_1H']:,}`) | `{f4(c2_ens_c['mae'])}` {ci4(c2_ens_c['bootstrap']['mae_ci95'])} / `{f4(c2_ens_c['rmse'])}` {ci4(c2_ens_c['bootstrap']['rmse_ci95'])} | `{f4(c2_ens_h['mae'])}` {ci4(c2_ens_h['bootstrap']['mae_ci95'])} / `{f4(c2_ens_h['rmse'])}` {ci4(c2_ens_h['bootstrap']['rmse_ci95'])} | `C-H {f4(c2_ens_ch['mae'])}` / `X-H {f4(c2_ens_xh['mae'])}`; `Add {f4(c2_add_c['mae'])}` {ci4(c2_add_c['bootstrap']['mae_ci95'])} | `Add 13C` **MISS** vs `3.80`; `13C {pct1(c2_ens_c['cov_1s'])}/{pct1(c2_ens_c['cov_2s'])}`, `1H {pct1(c2_ens_h['cov_1s'])}/{pct1(c2_ens_h['cov_2s'])}` |",
        f"| **`ZERO_LEAKAGE_SHARED_TEST` (`pre3D` / `regen3D`, previously viewed)** | `{pre3d_comb['n_paired_unique_ik14']:,}` (`{pre3d_comb['n_paired_unique_ik14_13C']:,}` / `{pre3d_comb['n_paired_unique_ik14_1H']}`) | `{f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['mae'])}` / `{f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `pre3D` `{f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])}/{f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}`, `regen3D` `{f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])}/{f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}`)* | `{f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` / `{f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` *(vs `NMRNet` `pre3D` `{f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}/{f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}`, `regen3D` `{f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}/{f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}`)* | `C-H {f4(pre3d_comb['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` / `X-H {f4(pre3d_comb['metrics']['1H_XH']['ferric']['ensemble']['mae'])}`; `pre3D` `boot_win_frac = {pre3d_comb['metrics']['13C']['paired_diff_ferric_minus_nmrnet']['ensemble']['boot_win_frac']:.3f}` (`13C`), `{pre3d_comb['metrics']['ALL_1H']['paired_diff_ferric_minus_nmrnet']['ensemble']['boot_win_frac']:.3f}` (`1H`) | `13C {pct1(pre3d_comb['metrics']['13C']['ferric']['ensemble']['cov_1s'])}/{pct1(pre3d_comb['metrics']['13C']['ferric']['ensemble']['cov_2s'])}`, `1H {pct1(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])}/{pct1(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`; mixes shipped `ik14` + unshipped `scaffold` V2 |",
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`Organic`, `0` metals, `41` mols, previously viewed; NMRNet not overlap-free)** | `{c4_org['n_paired_unique_ik14']}` (`{c4_org['n_paired_unique_ik14_13C']}` / `{c4_org['n_paired_unique_ik14_1H']}`) | `{f4(c4_org['metrics']['13C']['ferric']['ensemble']['mae'])}` {ci4(c4_org['metrics']['13C']['ferric']['ensemble']['bootstrap']['mae_ci95'])} / `{f4(c4_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` {ci4(c4_org['metrics']['13C']['ferric']['ensemble']['bootstrap']['rmse_ci95'])} *(vs `NMRNet` `{f4(c4_org['metrics']['13C']['nmrnet_fold0']['mae'])}`, `13C` unchanged)* | `{f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` {ci4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['bootstrap']['mae_ci95'])} / `{f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` {ci4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['bootstrap']['rmse_ci95'])} *(vs `NMRNet` `{f4(c4_org['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`)* | `C-H {f4(c4_org['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` / `X-H {f4(c4_org['metrics']['1H_XH']['ferric']['ensemble']['mae'])}`; `Add {f4(c4_org['metrics']['13C']['ferric']['additivity']['mae'])}` {ci4(c4_org['metrics']['13C']['ferric']['additivity']['bootstrap']['mae_ci95'])} | `13C` **MISS** (RMSE), `All-1H` **MISS**, `Add 13C` **MISS**; `13C {pct1(c4_org['metrics']['13C']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_org['metrics']['13C']['ferric']['ensemble']['cov_2s'])}`, `1H {pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`; `5` `ik14` in NMRNet train |",
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST` (`Full incl. OM`, `101` mols, previously viewed; NMRNet not overlap-free)** | `{c4_full['n_paired_unique_ik14']}` (`{c4_full['n_paired_unique_ik14_13C']}` / `{c4_full['n_paired_unique_ik14_1H']}`) | `{f4(c4_full['metrics']['13C']['ferric']['ensemble']['mae'])}` {ci4(c4_full['metrics']['13C']['ferric']['ensemble']['bootstrap']['mae_ci95'])} / `{f4(c4_full['metrics']['13C']['ferric']['ensemble']['rmse'])}` {ci4(c4_full['metrics']['13C']['ferric']['ensemble']['bootstrap']['rmse_ci95'])} *(vs `NMRNet` `{f4(c4_full['metrics']['13C']['nmrnet_fold0']['mae'])}`, `13C` unchanged)* | `{f4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` {ci4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['bootstrap']['mae_ci95'])} / `{f4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` {ci4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['bootstrap']['rmse_ci95'])} *(vs `NMRNet` `{f4(c4_full['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`)* | `C-H {f4(c4_full['metrics']['1H_CH']['ferric']['ensemble']['mae'])}` / `X-H {f4(c4_full['metrics']['1H_XH']['ferric']['ensemble']['mae'])}`; `Add {f4(c4_full['metrics']['13C']['ferric']['additivity']['mae'])}` {ci4(c4_full['metrics']['13C']['ferric']['additivity']['bootstrap']['mae_ci95'])} | `13C` **MISS**, `All-1H` **MISS**, `Add 13C` **MISS**; `13C {pct1(c4_full['metrics']['13C']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_full['metrics']['13C']['ferric']['ensemble']['cov_2s'])}`, `1H {pct1(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`; `8` `ik14` in NMRNet train |",
        f"| **`NEW_2024_EXTERNAL_NMRNET_TEST` (post-hoc NMRNet overlap-removed sensitivity)** | `{ov_org['n_structures_ik14']}` org (`719` `1H`) / `{ov_full['n_structures_ik14']}` full+OM (`882` `1H`) | `13C` unchanged (`0` overlapping scored `13C`) | Org `{ov_org['ferric_1H_mae']:.4f} / {ov_org['ferric_1H_rmse']:.4f}` *(vs `NMRNet` `{ov_org['nmrnet_1H_mae']:.4f} / {ov_org['nmrnet_1H_rmse']:.4f}`)*; Full+OM `{ov_full['ferric_1H_mae']:.4f} / {ov_full['ferric_1H_rmse']:.4f}` *(vs `{ov_full['nmrnet_1H_mae']:.4f} / {ov_full['nmrnet_1H_rmse']:.4f}`)* | `0` FERRIC overlap; `0` full InChIKeys overlap; saved predictions (no CIs) | `All-1H` still **MISS**; overlap does not explain gap to NMRNet |",
        f"| **`new_2024_external.sdf` (`{sc_n24['records_total']:,}` recs; first scored in Round 3; not pre-specified; now viewed; FERRIC only; `1,139/1,423` in NMRNet train)** | `{c4_1467_org['n_unique_ik14']}` org / `{c4_1467_full['n_unique_ik14']}` full (`{c4_1467_org['n_unique_ik14_13C']}`/`{c4_1467_org['n_unique_ik14_1H']}` org; `{c4_1467_full['n_unique_ik14_13C']}`/`{c4_1467_full['n_unique_ik14_1H']}` full) | `{f4(c4_1467_org['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_1467_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` org; `{f4(c4_1467_full['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_1467_full['metrics']['13C']['ferric']['ensemble']['rmse'])}` full | `{f4(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` org (`3,993` paired; CLI parent `0.2519/0.4165`); `{f4(c4_1467_full['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_1467_full['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` full | `Add 13C`: `{f4(c4_1467_org['metrics']['13C']['ferric']['additivity']['mae'])}` org (**MISS**); `{f4(c4_1467_full['metrics']['13C']['ferric']['additivity']['mae'])}` full (**MISS**) | Org `13C` **PASS**, Org `All-1H` **MISS**; Full `13C` **MISS**, Full `All-1H` **MISS**; `1H {pct1(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_1467_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}` org |",
    ])

    # 4. Shared compact R3 summary lines for Roadmap / TODO / CHANGELOG
    r2r3_ik = d["round2_vs_round3_comparison"]["cohort_1_inchikey14_y_median"]
    summary_bullets = [
        f"- **Assets & Parity (`R3_FREEZE_MANIFEST_CORRECTION_20261130_R5.json` `{r5_corr_short}...` superseding `a1c12868...` / manifest `e43ee95d...` -> `1a6f7ccc...` -> `d57fb7b9...`; Attempt 0 & Run 1 overwritten; `81,333 B` evaluator used for Run 2 only; `20:01:54` CISD3 flag edit)**: Combined `{comb_b:,} B` (`{comb_mib:.2f} MiB` / `{comb_mb:.2f} MB`, `< 5.0 MB`) = `nmr_gnn_v2.bin` (`{gnn_b:,} B`, SHA-256 `{gnn_sha}`) + `nmr_hose_v2.onmr` (`{hose_b:,} B`, SHA-256 `{hose_sha}`); val-only sigma scales `13C={ik_sc['13C']:.2f}, 1H_CH={ik_sc['1H_CH']:.2f}, 1H_XH={ik_sc['1H_XH']:.2f}` (unshipped `Scaffold`: `{sc_sc['13C']:.2f}/{sc_sc['1H_CH']:.2f}/{sc_sc['1H_XH']:.2f}`; exploratory `R2_DEV` CV multipliers `1.31/1.30/2.20` not applied in shipped code); unrounded Rust-vs-Python `int8` max diff `{p1['max_c13_mu_diff_ppm']:.3e} ppm` (`13C`) / `{p1['max_h1_mu_diff_ppm']:.3e} ppm` (`1H`) on `InChIKey-14` (`{p2['max_c13_mu_diff_ppm']:.3e}` / `{p2['max_h1_mu_diff_ppm']:.3e} ppm` on `Scaffold`); pure-Rust CPU `{fer_ms:.2f} ms/mol` (`{fer_rss:.2f} MB` peak RSS); `4,278`-mol atom-/bond-line order invariance `0` `eps>1e-6` or formatted changes (Kekule changes on conjugated macrocycles & `Se+`/`Te+` rings: `6/4,278` `ik14` & `16/4,319` `scaffold`, code fix deferred to `v0.19.1` `T25.0`).",
        f"- **Gate Scorecard on `InChIKey-14` (`{c1['n_test_records']:,}` recs, `{c1['n_unique_ik14_13C']:,}` `13C` / `{c1['n_unique_ik14_1H']:,}` `1H` `ik14`, previously viewed)**: `13C` **`{f4(c1_ens_c['mae'])} / {f4(c1_ens_c['rmse'])} ppm`** (`95% CI {ci4(c1_ens_c['bootstrap']['mae_ci95'])} / {ci4(c1_ens_c['bootstrap']['rmse_ci95'])}`, **PASS** `<= 1.45/2.80`); `All-1H` **`{f4(c1_ens_h['mae'])} / {f4(c1_ens_h['rmse'])} ppm`** (`95% CI {ci4(c1_ens_h['bootstrap']['mae_ci95'])} / {ci4(c1_ens_h['bootstrap']['rmse_ci95'])}`, **MISS** `<= 0.18/0.30`, `T24.3` open; `1H C-H {f4(c1_ens_ch['mae'])} / {f4(c1_ens_ch['rmse'])}`, `1H X-H {f4(c1_ens_xh['mae'])} / {f4(c1_ens_xh['rmse'])}`); `Additivity 13C` **`{f4(c1_add_c['mae'])} / {f4(c1_add_c['rmse'])} ppm`** (`95% CI {ci4(c1_add_c['bootstrap']['mae_ci95'])} / {ci4(c1_add_c['bootstrap']['rmse_ci95'])}`, **PASS** point est. vs `<= 3.80` on `InChIKey-14` with CI crossing `3.80`, **MISS** on `Scaffold` `{f4(c2_add_c['mae'])}` & `2024` `{f4(c4_org['metrics']['13C']['ferric']['additivity']['mae'])}` / `{f4(c4_full['metrics']['13C']['ferric']['additivity']['mae'])}`, `T24.1` open).",
        f"- **5-Way & External `NMRNet` Cohorts (all previously viewed, unused in R3 tuning)**: `InChIKey-14` (`13C` / `All-1H` MAE): `v0.18.0` `{f4(c1_m['v0180']['13C']['mae'])} / {f4(c1_m['v0180']['ALL_1H']['mae'])}`, `Additivity` `{f4(c1_m['additivity']['13C']['mae'])} / {f4(c1_m['additivity']['ALL_1H']['mae'])}`, `HOSE strict` `{f4(c1_m['hose_strict']['13C']['mae'])} ({pct2(c1_m['hose_strict']['13C']['coverage'])}) / {f4(c1_m['hose_strict']['ALL_1H']['mae'])} ({pct2(c1_m['hose_strict']['ALL_1H']['coverage'])})`, `HOSE full` `{f4(c1_m['hose_full']['13C']['mae'])} / {f4(c1_m['hose_full']['ALL_1H']['mae'])}`, `GNN` `{f4(c1_m['gnn']['13C']['mae'])} / {f4(c1_m['gnn']['ALL_1H']['mae'])}`, `GNN+HOSE` `{f4(c1_ens_c['mae'])} / {f4(c1_ens_h['mae'])}`. `Scaffold` (`{c2['n_test_records']:,}` recs, separate unshipped V2): `GNN+HOSE` `{f4(c2_ens_c['mae'])} / {f4(c2_ens_c['rmse'])}` (`13C`) & `{f4(c2_ens_h['mae'])} / {f4(c2_ens_h['rmse'])}` (`All-1H`). `ZERO_LEAKAGE_SHARED_TEST` (`{pre3d_comb['n_paired_unique_ik14']:,}` `ik14` `pre3D`): FERRIC `{f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(pre3d_comb['metrics']['13C']['ferric']['ensemble']['rmse'])}` (`13C`) & `{f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(pre3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` (`1H`) vs `NMRNet pre3D` `{f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(pre3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}` & `{f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])} / {f4(pre3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}` (`regen3D` `{f4(reg3d_comb['metrics']['13C']['ferric']['ensemble']['mae'])}/{f4(reg3d_comb['metrics']['13C']['ferric']['ensemble']['rmse'])}` vs `{f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['mae'])}/{f4(reg3d_comb['metrics']['13C']['nmrnet_fold0']['rmse'])}` `13C`, `{f4(reg3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}/{f4(reg3d_comb['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` vs `{f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}/{f4(reg3d_comb['metrics']['ALL_1H']['nmrnet_fold0']['rmse'])}` `1H`). `NEW_2024_EXTERNAL_NMRNET_TEST` (FERRIC overlap `0`, **NMRNet comparison not overlap-free**; `8/99` [`5/40` org] `ik14` in NMRNet train, `0` full InChIKey; `{c4_org['n_paired_unique_ik14_13C']}/{c4_org['n_paired_unique_ik14_1H']}` org, `0` metals): `{f4(c4_org['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_org['metrics']['13C']['ferric']['ensemble']['rmse'])}` (`13C`, **MISS** RMSE) & `{f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['mae'])} / {f4(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['rmse'])}` (`All-1H`, **MISS**, `1σ/2σ {pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_1s'])}/{pct1(c4_org['metrics']['ALL_1H']['ferric']['ensemble']['cov_2s'])}`) vs `NMRNet` `{f4(c4_org['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(c4_org['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`; full `{c4_full['n_paired_unique_ik14']}` `ik14` incl. organometallics `{f4(c4_full['metrics']['13C']['ferric']['ensemble']['mae'])} / {f4(c4_full['metrics']['ALL_1H']['ferric']['ensemble']['mae'])}` (**MISS**) vs `NMRNet` `{f4(c4_full['metrics']['13C']['nmrnet_fold0']['mae'])} / {f4(c4_full['metrics']['ALL_1H']['nmrnet_fold0']['mae'])}`; post-hoc overlap-removed `1H` (`13C` unchanged): org `{ov_org['n_structures_ik14']}/{ov_org['n_atoms_1H']}` FERRIC `{ov_org['ferric_1H_mae']:.4f}/{ov_org['ferric_1H_rmse']:.4f}` vs NMRNet `{ov_org['nmrnet_1H_mae']:.4f}/{ov_org['nmrnet_1H_rmse']:.4f}`, full+OM `{ov_full['n_structures_ik14']}/{ov_full['n_atoms_1H']}` `{ov_full['ferric_1H_mae']:.4f}/{ov_full['ferric_1H_rmse']:.4f}` vs `{ov_full['nmrnet_1H_mae']:.4f}/{ov_full['nmrnet_1H_rmse']:.4f}`.",
        f"- **Round-2 -> Round-3 Historical Delta (`InChIKey-14` `y_median`, after `R2-P1-1`/`R2-P1-2` canonicalization & retrain)**: `GNN+HOSE` `13C` `{f4(r2r3_ik['ensemble']['13C']['r2_mae'])} -> {f4(r2r3_ik['ensemble']['13C']['r3_mae'])}` (`{r2r3_ik['ensemble']['13C']['delta_mae_r3_minus_r2']:+.4f}`), `All-1H` `{f4(r2r3_ik['ensemble']['ALL_1H']['r2_mae'])} -> {f4(r2r3_ik['ensemble']['ALL_1H']['r3_mae'])}` (`{r2r3_ik['ensemble']['ALL_1H']['delta_mae_r3_minus_r2']:+.4f}`), `Additivity 13C` `{f4(r2r3_ik['additivity']['13C']['r2_mae'])} -> {f4(r2r3_ik['additivity']['13C']['r3_mae'])}` (`{r2r3_ik['additivity']['13C']['delta_mae_r3_minus_r2']:+.4f}`).",
    ]
    blocks["roadmap_t24_metrics"] = "\n".join(summary_bullets)
    blocks["todo_t24_metrics"] = "\n".join("  " + b for b in summary_bullets)
    blocks["changelog_v0190_metrics"] = "\n".join(summary_bullets)

    return blocks


def sync_file(path: Path, blocks: Dict[str, str], write: bool) -> Tuple[bool, List[str]]:
    text = path.read_text(encoding="utf-8")
    diffs: List[str] = []

    def repl(m: re.Match[str]) -> str:
        bid = m.group("id")
        if bid not in blocks:
            diffs.append(f"{path.name}: unknown V0190-SYNC block '{bid}'")
            return m.group(0)
        expected_body = blocks[bid].rstrip("\n") + "\n"
        if m.group("body") != expected_body:
            diffs.append(f"{path.name}: V0190-SYNC block '{bid}' differs from report")
        return m.group("begin") + expected_body + m.group("end")

    new_text = SYNC_BLOCK_RE.sub(repl, text)
    if write and new_text != text:
        path.write_text(new_text, encoding="utf-8")
    return (len(diffs) == 0), diffs


def check_numerical_claims_and_hygiene(d: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    prov = d["provenance"]
    ship = prov["shipped_repo_artifacts"]
    c1 = d["cohort_1_inchikey14"]
    c2 = d["cohort_2_scaffold"]
    c3 = d["cohort_3_zero_leakage_shared_test"]
    c4 = d["cohort_4_new_2024_external_nmrnet_test"]

    gnn_b = f"{ship['nmr_gnn_v2_bin']['bytes']:,}"
    hose_b = f"{ship['nmr_hose_v2_onmr']['bytes']:,}"
    comb_b = f"{ship['combined_gnn_plus_hose_bytes']:,}"
    gnn_sha = ship["nmr_gnn_v2_bin"]["sha256"]
    hose_sha = ship["nmr_hose_v2_onmr"]["sha256"]
    ik_sc = prov["frozen_model_and_fusion_spec"]["val_only_sigma_scales"]["shipped_inchikey14"]

    c1_ens_c = c1["evaluations"]["y_median"]["methods"]["ensemble"]["13C"]
    c1_ens_h = c1["evaluations"]["y_median"]["methods"]["ensemble"]["ALL_1H"]
    c1_add_c = c1["evaluations"]["y_median"]["methods"]["additivity"]["13C"]
    c2_ens_c = c2["evaluations"]["y_median"]["methods"]["ensemble"]["13C"]
    c2_ens_h = c2["evaluations"]["y_median"]["methods"]["ensemble"]["ALL_1H"]

    pre3d_comb = c3["pre3d"]["subsets"]["combined_zero_leakage"]["metrics"]
    reg3d_comb = c3["regen3d"]["subsets"]["combined_zero_leakage"]["metrics"]
    c4_org = c4["organic_chem_eval_subset"]["metrics"]
    c4_full = c4["full_cohort_with_organometallic_additivity_fallback"]["metrics"]

    # Stale Round-2 values that MUST NOT appear outside explicitly labeled historical R2->R3 delta lines
    stale_r2_tokens = [
        "2.4008",
        "0.4494",
        "1.0783",
        "0.1842",
        "2,663,514",
        "1,952,004",
        "4,615,518",
        "f4d19fb9",
        "a653d89f",
        "9.155e-5",
        "1.419e-5",
        "8.011e-5",
        "1.2833",
        "0.2051",
        "1.3935",
        "0.2306",
        "1.4216",
        "0.2827",
        "2.3523",
        "0.3158",
        "3.1730",
        "0.3766",
        "3.6399",
        "0.4355",
        "0.9494",
        "0.1375",
        "0.1507",
        "1.1349",
        "0.1778",
        "1.4550",
        "0.2351",
    ]

    expected_blocks_files = {
        "README.md": ["readme_small_mol_summary"],
        "docs/specs/22-small-molecule-nmr-prediction.md": [
            "spec22_assets_table",
            "spec22_gate_scorecard",
            "spec22_parity_table",
            "spec22_fold0_ablation",
            "spec22_ik14_5way_full",
            "spec22_5way_hose_covered",
            "spec22_scaffold_5way_full",
            "spec22_calibration_strata",
            "spec22_nmrnet_comparison",
            "spec22_invariance_summary",
        ],
        "docs/manual/05-nmr1d-multiplets-and-dosy.md": ["manual05_small_mol_table"],
        "docs/roadmap/MASTER_ROADMAP.md": ["roadmap_t24_metrics"],
        "TODO.md": ["todo_t24_metrics"],
        "CHANGELOG.md": ["changelog_v0190_metrics"],
    }

    for rel in OWNED_DOCS:
        p = REPO_ROOT / rel
        if not p.exists():
            errors.append(f"Missing owned doc: {rel}")
            continue
        txt = p.read_text(encoding="utf-8")

        if "\u2014" in txt:
            errors.append(f"{rel}: contains forbidden em-dash (\\u2014)")
        lower_txt = txt.lower()
        for hx in ("6d65737472656e6f7661", "6d6e6f7661"):
            tok = bytes.fromhex(hx).decode("ascii")
            if tok in lower_txt:
                errors.append(f"{rel}: contains forbidden third-party product token '{tok}'")

        if rel in expected_blocks_files:
            found_ids = [m.group("id") for m in SYNC_BLOCK_RE.finditer(txt)]
            for bid in expected_blocks_files[rel]:
                if bid not in found_ids:
                    errors.append(f"{rel}: missing required V0190-SYNC block '{bid}'")

        # Check stale Round-2 tokens line by line (allow only in explicitly labeled historical R2->R3 lines)
        for lineno, line in enumerate(txt.splitlines(), 1):
            is_hist = (
                ("Round-2 -> Round-3" in line or "Round 2 -> Round 3" in line or "(R2)" in line or "from `3.8064`" in line)
            )
            if is_hist:
                continue
            for tok in stale_r2_tokens:
                if tok in line:
                    errors.append(f"{rel}:{lineno}: stale Round-2 value '{tok}' outside labeled historical delta line")

    # Specific numerical/provenance assertions per doc
    if DEFAULT_REPORT.exists():
        rep_raw_txt = DEFAULT_REPORT.read_text(encoding="utf-8")
        if '"test_set_scored_prior_to_freeze"' in rep_raw_txt:
            errors.append("v0190_r3_small_molecule_report.json: must not contain false 'test_set_scored_prior_to_freeze' field")
        if "unseen_by_both" in rep_raw_txt:
            errors.append("v0190_r3_small_molecule_report.json: must not contain misnamed 'unseen_by_both' key")
        for bad_rep in [
            "failed on CLI flag guards before scoring",
            "reproduces all reported CLI predictions",
            "failed immediately on Cohort 1",
        ]:
            if bad_rep in rep_raw_txt:
                errors.append(f"v0190_r3_small_molecule_report.json: contains stale Round-4 claim '{bad_rep}'")
        for req_rep in [
            '"first scored in Round 3; not pre-specified; now viewed; FERRIC only"',
            '"first_eval_outputs_overwritten": true',
            '"attempt0_and_run1_outputs_overwritten": true',
            '"evaluator_81333b_used_for_run2_only": true',
            '"nmrnet_comparison_status": "not overlap-free"',
            '"scaffold_key_reexport_audit"',
            '"kekule_invariance_limitations"',
            '"cohort_4_posthoc_nmrnet_overlap_sensitivity"',
            '"e43ee95d8b3c875d9dd67ccbf88bc53e91b7e52fb68c826f0d13d06c8c283b40"',
            '"1a6f7ccca621fade099bdc5d6886a57e8be208f0d3987231746f14b27bdfd344"',
            '"d57fb7b9e31d46d7a47f98f11335f35b2ccea6e1e753b972643ff3b2b469c2d7"',
        ]:
            if req_rep not in rep_raw_txt:
                errors.append(f"v0190_r3_small_molecule_report.json: missing Round-5 field {req_rep}")

    forbidden_claims = [
        "Order & Kekul",
        "SMILES/Kekule",
        "SMILES, and Kekule invariance across arbitrary",
        "All Previously Viewed",
        "FERRIC-unseen",
        "failed on CLI flag guards before scoring",
        "failed immediately on Cohort 1",
        "reproduces all reported CLI predictions",
        "0 overlap with FERRIC & NMRNet train",
        "absent from NMRNet training data (`NEW_2024_EXTERNAL_NMRNET_TEST`",
        "absent from **both** tools' training splits yields `ZERO_LEAKAGE_SHARED_TEST` and `NEW_2024_EXTERNAL_NMRNET_TEST`",
        "plus `25`-molecule targeted SMILES and Kekule cases",
        "plus `25` targeted SMILES and Kekule cases",
        "and `25`-molecule targeted SMILES and Kekule cases",
        "(2,0,0)",
        "(2, 0, 0)",
        "> 18 pi atoms",
        "> 18` pi atoms",
    ]
    for rel in OWNED_DOCS:
        doc_txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        doc_plain = doc_txt.replace("`", "")
        for bad in forbidden_claims:
            if bad in doc_txt or (bad == "0 overlap with FERRIC & NMRNet train" and bad in doc_plain):
                errors.append(f"{rel}: contains unsupported/mislabeled Round-3/4 claim '{bad}'")

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for tok in [
        gnn_b, hose_b,
        f4(c1_ens_c["mae"]), f4(c1_ens_c["rmse"]),
        f4(c1_ens_h["mae"]), f4(c1_ens_h["rmse"]),
        f4(pre3d_comb["13C"]["nmrnet_fold0"]["rmse"]),
        f4(pre3d_comb["ALL_1H"]["nmrnet_fold0"]["rmse"]),
        f4(reg3d_comb["13C"]["nmrnet_fold0"]["rmse"]),
        f4(reg3d_comb["ALL_1H"]["nmrnet_fold0"]["rmse"]),
        "Previously viewed",
    ]:
        if tok not in readme:
            errors.append(f"README.md: missing expected Round-3 token '{tok}'")

    spec22 = (REPO_ROOT / "docs/specs/22-small-molecule-nmr-prediction.md").read_text(encoding="utf-8")
    for tok in [
        gnn_sha, hose_sha, comb_b,
        f"{ik_sc['13C']:.2f}", f"{ik_sc['1H_CH']:.2f}", f"{ik_sc['1H_XH']:.2f}",
        "boot_win_frac",
        "No formal pre-committed selection rule existed in Round 2",
        "e2_median_huber_gauss", "e2_median_joint_st5", "e3c_sep_opt", "e3c_sep_scaled",
        "previously viewed",
        "literature-initialized",
        "first scored in Round 3; not pre-specified; now viewed; FERRIC only",
        "19.6 ppm",
        "26.2 ppm",
        "6 / 4,278",
        "16 / 4,319",
    ]:
        if tok not in spec22:
            errors.append(f"Spec 22: missing expected Round-3/Round-4 token '{tok}'")
    if "p-value" in spec22.lower() or "`p = " in spec22.lower():
        errors.append("Spec 22: contains mislabelled bootstrap p-value reference")

    man05 = (REPO_ROOT / "docs/manual/05-nmr1d-multiplets-and-dosy.md").read_text(encoding="utf-8")
    for tok in [
        gnn_b, hose_b, comb_b, gnn_sha[:8], hose_sha[:8],
        "NEW_2024_EXTERNAL_NMRNET_TEST",
        f4(c4_org["13C"]["ferric"]["ensemble"]["mae"]),
        f4(c4_org["ALL_1H"]["ferric"]["ensemble"]["mae"]),
        f4(c4_full["13C"]["ferric"]["ensemble"]["mae"]),
        f4(c4_full["ALL_1H"]["ferric"]["ensemble"]["mae"]),
        "previously viewed",
        "first scored in Round 3; not pre-specified; now viewed; FERRIC only",
        "boot_win_frac",
    ]:
        if tok not in man05:
            errors.append(f"Manual Ch. 5: missing expected Round-3/Round-4 token '{tok}'")

    prov_doc = (REPO_ROOT / "docs/manual/07-clean-room-provenance.md").read_text(encoding="utf-8")
    expected_xu_title = "Toward a unified benchmark and framework for deep learning-based prediction of nuclear magnetic resonance chemical shifts"
    if expected_xu_title not in prov_doc:
        errors.append("Manual Ch. 7: missing exact Xu et al. (2025) title")
    for tok in [gnn_b, hose_b]:
        if tok not in prov_doc:
            errors.append(f"Manual Ch. 7: missing updated Round-3 asset size '{tok}'")

    roadmap = (REPO_ROOT / "docs/roadmap/MASTER_ROADMAP.md").read_text(encoding="utf-8")
    todo = (REPO_ROOT / "TODO.md").read_text(encoding="utf-8")
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for fname, txt in [("MASTER_ROADMAP.md", roadmap), ("TODO.md", todo), ("CHANGELOG.md", changelog)]:
        for tok in [
            gnn_b, hose_b, comb_b, gnn_sha, hose_sha,
            f4(c1_ens_c["mae"]), f4(c1_ens_h["mae"]), f4(c1_add_c["mae"]),
            f4(c2_ens_c["mae"]), f4(c2_ens_h["mae"]),
            f4(pre3d_comb["13C"]["nmrnet_fold0"]["rmse"]),
            f4(pre3d_comb["ALL_1H"]["nmrnet_fold0"]["rmse"]),
            "previously viewed",
        ]:
            if tok not in txt:
                errors.append(f"{fname}: missing expected Round-3 token '{tok}'")

    # Check handwritten headline values outside V0190-SYNC blocks (P2-4)
    c4_org_c_rmse = f4(c4_org["13C"]["ferric"]["ensemble"]["rmse"])
    c4_full_c_rmse = f4(c4_full["13C"]["ferric"]["ensemble"]["rmse"])
    c4_org_h_mae = f4(c4_org["ALL_1H"]["ferric"]["ensemble"]["mae"])
    c4_org_h_rmse = f4(c4_org["ALL_1H"]["ferric"]["ensemble"]["rmse"])
    c4_full_h_mae = f4(c4_full["ALL_1H"]["ferric"]["ensemble"]["mae"])
    c4_full_h_rmse = f4(c4_full["ALL_1H"]["ferric"]["ensemble"]["rmse"])
    c4_org_add = f4(c4_org["13C"]["ferric"]["additivity"]["mae"])
    c4_full_add = f4(c4_full["13C"]["ferric"]["additivity"]["mae"])
    add_c_mae = f4(c1_add_c["mae"])
    c2_add_c = c2["evaluations"]["y_median"]["methods"]["additivity"]["13C"]
    sc_add_c_mae = f4(c2_add_c["mae"])
    ens_h_mae = f4(c1_ens_h["mae"])
    ens_h_rmse = f4(c1_ens_h["rmse"])
    sc_h_mae = f4(c2_ens_h["mae"])
    sc_h_rmse = f4(c2_ens_h["rmse"])
    changelog_pre_sync = SYNC_BLOCK_RE.sub("", changelog)
    expected_ch_phrases = [
        f"`13C RMSE` (`{c4_org_c_rmse}`)",
        f"`All-1H` (`{c4_org_h_mae} / {c4_org_h_rmse}`)",
        f"`InChIKey-14` `{ens_h_mae} / {ens_h_rmse} ppm`",
        f"`Scaffold` `{sc_h_mae} / {sc_h_rmse} ppm`",
        f"`NEW_2024_EXTERNAL_NMRNET_TEST` organic `{c4_org_h_mae} / {c4_org_h_rmse} ppm`, full+OM `{c4_full_h_mae} / {c4_full_h_rmse} ppm`",
        f"(`{c4_org_c_rmse}` organic / `{c4_full_c_rmse}` full+OM)",
        f"hits `{add_c_mae} ppm` point estimate on `InChIKey-14`",
        f"misses on `Scaffold` (`{sc_add_c_mae} ppm`) and `2024` (`{c4_org_add} ppm` organic / `{c4_full_add} ppm` full+OM)",
    ]
    for phrase in expected_ch_phrases:
        if phrase not in changelog_pre_sync:
            errors.append(f"CHANGELOG.md: handwritten notes missing exact phrase '{phrase}'")

    if not re.search(rf"- \[ \] \(A\) \*\*`T24\.1` \(`v0\.19\.0`, Open: `InChIKey-14` `{re.escape(add_c_mae)}`", todo):
        errors.append(f"TODO.md: T24.1 heading must remain OPEN [ ] and match Additivity 13C MAE '{add_c_mae}'")
    if not re.search(rf"- \[ \] \(A\) \*\*`T24\.3` \(`v0\.19\.0`, Open: `All-1H` `{re.escape(ens_h_mae)} / {re.escape(ens_h_rmse)}`", todo):
        errors.append(f"TODO.md: T24.3 heading must remain OPEN [ ] and match All-1H '{ens_h_mae} / {ens_h_rmse}'")
    if not re.search(rf"### T24\.1: [^\n]*`\[ \]` \*\(Open: `InChIKey-14` `{re.escape(add_c_mae)}`", roadmap):
        errors.append(f"MASTER_ROADMAP.md: T24.1 heading must remain OPEN [ ] and match '{add_c_mae}'")
    if not re.search(rf"### T24\.3: [^\n]*`\[ \]` \*\(Open: `All-1H` `{re.escape(ens_h_mae)} / {re.escape(ens_h_rmse)}`", roadmap):
        errors.append(f"MASTER_ROADMAP.md: T24.3 heading must remain OPEN [ ] and match '{ens_h_mae} / {ens_h_rmse}'")
    r3_p1_2_label = "first scored in Round 3; not pre-specified; now viewed; FERRIC only"
    for fname, txt in [("CHANGELOG.md", changelog), ("Spec 22", spec22), ("Manual Ch. 5", man05)]:
        if r3_p1_2_label not in txt:
            errors.append(f"{fname}: missing R3-P1-2 label '{r3_p1_2_label}'")

    # R4-P1-1..3 & P2-1..3 required checks
    for fname, txt in [("CHANGELOG.md", changelog), ("Spec 22", spec22), ("Spec 22 Sec 6", spec22.split("## 6.")[-1]), ("TODO.md", todo), ("MASTER_ROADMAP.md", roadmap)]:
        if fname != "Spec 22 Sec 6" and "23 of 25" not in txt:
            errors.append(f"{fname}: missing R4-P1-3 '23 of 25' SMILES/Kekule disclosure")
        for mh in ["e43ee95d", "1a6f7ccc", "d57fb7b9"]:
            if mh not in txt:
                errors.append(f"{fname}: missing R4-P1-1 manifest hash '{mh}'")
        if "R3_FREEZE_MANIFEST_CORRECTION_20261130_R5.json" not in txt:
            errors.append(f"{fname}: missing R5 correction file reference")

    for fname, txt in [("README.md", readme), ("Spec 22", spec22), ("Manual Ch. 5", man05), ("CHANGELOG.md", changelog)]:
        if "not overlap-free" not in txt:
            errors.append(f"{fname}: missing R4-P1-2 'not overlap-free' disclosure")
        for ov_tok in ["0.2993", "0.5345", "0.1770", "0.3153", "0.3317", "0.5665", "0.1945", "0.3439"]:
            if ov_tok not in txt:
                errors.append(f"{fname}: missing R4-P1-2 post-hoc sensitivity metric '{ov_tok}'")

    for fname, txt in [("README.md", readme), ("CHANGELOG.md", changelog), ("Spec 22", spec22)]:
        if "0 train/test, 2 train/val, 0 val/test" not in txt:
            errors.append(f"{fname}: missing canonical scaffold overlap order '0 train/test, 2 train/val, 0 val/test'")

    for tok in ["19.6 ppm", "26.2 ppm", "1.52 ppm", "6/4,278", "16/4,319", "N-phenylsydnone", "0.2069 / 0.4363"]:
        if tok not in changelog_pre_sync:
            errors.append(f"CHANGELOG.md: Known Limitations (handwritten) missing required token '{tok}'")

    # Protein gate check against agents_md_protein_solver_gates in README/CHANGELOG
    ubq = d["agents_md_protein_solver_gates"]["ubiquitin_realistic_5seed"]
    cisd3 = d["agents_md_protein_solver_gates"]["cisd3_real_benchmark_5seed"]
    for fname, txt in [("README.md", readme), ("CHANGELOG.md", changelog)]:
        plain_txt = re.sub(r"[*`]", "", txt)
        for tok in [
            ubq["evo-graph cpu"]["accuracy_pct"],
            ubq["evo-graph cpu"]["hc_precision"],
            ubq["standard cpu"]["hc_precision"],
            ubq["standard gpu"]["hc_precision"],
            f"{cisd3['evograph_cpu']['micro_average']['hc_correct']}/{cisd3['evograph_cpu']['micro_average']['hc_assigned']}",
            f"{cisd3['standard_cpu']['micro_average']['hc_correct']}/{cisd3['standard_cpu']['micro_average']['hc_assigned']}",
            f"{cisd3['standard_gpu']['micro_average']['hc_correct']}/{cisd3['standard_gpu']['micro_average']['hc_assigned']}",
        ]:
            if tok not in plain_txt:
                errors.append(f"{fname}: missing protein gate token '{tok}'")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync/check v0.19.0 Round-3 small-molecule doc tables.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Path to distilled or master JSON report.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Regenerate marked V0190-SYNC blocks in owned docs.")
    mode.add_argument("--check", action="store_true", help="Verify marked V0190-SYNC blocks and numerical claims match report.")
    args = parser.parse_args()

    report_path = args.report if args.report.is_absolute() else (REPO_ROOT / args.report)
    if not report_path.exists():
        print(f"ERROR: report not found: {report_path}", file=sys.stderr)
        return 2

    data = load_report(report_path)
    blocks = render_blocks(data)

    all_errors: List[str] = []
    for rel in OWNED_DOCS:
        p = REPO_ROOT / rel
        if not p.exists():
            all_errors.append(f"Missing owned doc: {rel}")
            continue
        ok, diffs = sync_file(p, blocks, write=args.write)
        if not ok and args.check:
            all_errors.extend(diffs)

    if args.check:
        all_errors.extend(check_numerical_claims_and_hygiene(data))
        if all_errors:
            for e in all_errors:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print(f"OK [sync_v0190_docs_tables]: report={report_path.name}, all V0190-SYNC blocks and numerical claims verified.")
        return 0

    print(f"WROTE V0190-SYNC blocks from {report_path.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
