#!/usr/bin/env python3
"""Clean-room 3D conformer benchmark for FERRIC against RDKit ETKDGv3 + MMFF94.

Uses RDKit solely as an external referee (never imported by or bundled with FERRIC).
Run with:
    uv run --no-project --with rdkit python3 scripts/bench_conformers_3d.py [--ferric target/release/ferric]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolTransforms


def run_ferric(
    ferric_bin: str,
    *,
    smiles: str | None = None,
    input_path: Path | None = None,
    n_conformers: int = 8,
    max_attempts: int = 24,
    seed: int = 42,
    energy_window: float = 5.0,
    rmsd_threshold: float = 0.35,
    fmt: str = "sdf",
) -> str:
    cmd = [ferric_bin, "conformers"]
    if smiles is not None:
        cmd.extend(["--smiles", smiles])
    elif input_path is not None:
        cmd.extend(["--input", str(input_path)])
    else:
        raise ValueError("Provide either smiles or input_path")
    cmd.extend(
        [
            "--n-conformers",
            str(n_conformers),
            "--max-attempts",
            str(max_attempts),
            "--seed",
            str(seed),
            "--energy-window",
            str(energy_window),
            "--rmsd-threshold",
            str(rmsd_threshold),
            "--format",
            fmt,
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ferric failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def load_sdf_mols(sdf_text: str) -> list[Chem.Mol]:
    suppl = Chem.SDMolSupplier()
    suppl.SetData(sdf_text, sanitize=True, removeHs=False)
    return [m for m in suppl if m is not None]


def rdkit_etkdg_mmff(smiles: str, seed: int = 42) -> tuple[Chem.Mol | None, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, float("nan")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None, float("nan")
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        return mol, float("nan")
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    if ff is None:
        return mol, float("nan")
    ff.Minimize(maxIts=500)
    return mol, float(ff.CalcEnergy())


def mmff_energy(mol: Chem.Mol) -> float:
    props = AllChem.MMFFGetMoleculeProperties(mol)
    if props is None:
        return float("nan")
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    if ff is None:
        return float("nan")
    return float(ff.CalcEnergy())


def bench_geometry_and_is3d(ferric_bin: str) -> dict:
    panel = [
        ("alanine_s", "C[C@H](N)C(=O)O"),
        ("benzene", "c1ccccc1"),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("indole", "c1ccc2[nH]ccc2c1"),
        ("e_butene", "C/C=C/C"),
        ("z_butene", "C/C=C\\C"),
        ("e_stilbene", "c1ccccc1/C=C/c2ccccc2"),
        ("z_stilbene", "c1ccccc1/C=C\\c2ccccc2"),
        ("cyclohexane", "C1CCCCC1"),
        ("ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ]
    rows = []
    all_is3d = True
    for name, smi in panel:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=4, max_attempts=16)
        mols = load_sdf_mols(sdf)
        if not mols:
            rows.append({"name": name, "ok": False, "reason": "no SDF mol parsed"})
            all_is3d = False
            continue
        is_3d = all(m.GetConformer().Is3D() for m in mols)
        all_is3d = all_is3d and is_3d
        ref, _ = rdkit_etkdg_mmff(smi)
        bond_errs = []
        rmsd = float("nan")
        if ref is not None:
            m0 = mols[0]
            try:
                rmsd = float(
                    rdMolAlign.GetBestRMS(Chem.RemoveHs(m0), Chem.RemoveHs(ref))
                )
            except Exception:
                rmsd = float("nan")
            cf = m0.GetConformer()
            cr = ref.GetConformer()
            match = m0.GetSubstructMatch(ref)
            if len(match) == ref.GetNumAtoms():
                for b in ref.GetBonds():
                    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                    dr = rdMolTransforms.GetBondLength(cr, i, j)
                    df = rdMolTransforms.GetBondLength(cf, match[i], match[j])
                    bond_errs.append(abs(df - dr))
        rows.append(
            {
                "name": name,
                "ok": is_3d,
                "is_3d": is_3d,
                "n_conf": len(mols),
                "bond_mae_a": sum(bond_errs) / len(bond_errs) if bond_errs else None,
                "heavy_rmsd_vs_rdkit": rmsd if math.isfinite(rmsd) else None,
            }
        )
    return {"all_is3d": all_is3d, "rows": rows}


def bench_h3_cases(ferric_bin: str) -> list[dict]:
    cases = [
        ("N-methylacetamide", "CC(=O)NC", (0, 1, 3, 4), 180.0, 0.0, "cis-trans", (2.0, 3.5)),
        ("Methyl acetate", "CC(=O)OC", (2, 1, 3, 4), 0.0, 180.0, "E-Z", (5.0, 9.0)),
        ("Butane", "CCCC", (0, 1, 2, 3), 180.0, 60.0, "gauche-anti", (0.6, 1.2)),
        ("Methylcyclohexane", "CC1CCCCC1", (0, 1, 2, 3), 180.0, 60.0, "ax-eq", (1.4, 2.0)),
        ("t-Butylcyclohexane", "CC(C)(C)C1CCCCC1", (1, 4, 5, 6), 180.0, 60.0, "ax-eq", (4.0, 6.0)),
    ]
    results = []
    for name, smi, dih, low_deg, high_deg, label, target in cases:
        sdf = run_ferric(
            ferric_bin,
            smiles=smi,
            n_conformers=32,
            max_attempts=64,
            energy_window=20.0,
            rmsd_threshold=0.05,
        )
        mols = load_sdf_mols(sdf)
        e_low, e_high = [], []
        mmff_low, mmff_high = [], []
        for m in mols:
            phi = abs(rdMolTransforms.GetDihedralDeg(m.GetConformer(), *dih))
            fe = float(m.GetProp("ENERGY_KCAL_MOL"))
            me = mmff_energy(m)
            if abs(phi - low_deg) < 35.0:
                e_low.append(fe)
                mmff_low.append(me)
            elif abs(phi - high_deg) < 35.0:
                e_high.append(fe)
                mmff_high.append(me)
        delta_ferric = (min(e_high) - min(e_low)) if (e_low and e_high) else None
        delta_mmff = (min(mmff_high) - min(mmff_low)) if (mmff_low and mmff_high) else None
        results.append(
            {
                "name": name,
                "label": label,
                "target_range": target,
                "n_low": len(e_low),
                "n_high": len(e_high),
                "ferric_rel_delta": delta_ferric,
                "rdkit_mmff_delta_on_ferric_geoms": delta_mmff,
            }
        )

    # Cyclohexane chair spread.
    cy_sdf = run_ferric(
        ferric_bin,
        smiles="C1CCCCC1",
        n_conformers=8,
        max_attempts=24,
        energy_window=10.0,
        rmsd_threshold=0.0,
    )
    cy_mols = load_sdf_mols(cy_sdf)
    cy_es = [float(m.GetProp("ENERGY_KCAL_MOL")) for m in cy_mols]
    cy_spread = (max(cy_es) - min(cy_es)) if cy_es else None
    results.append(
        {
            "name": "Cyclohexane",
            "label": "chair_spread",
            "target_range": (0.0, 0.02),
            "n_conf": len(cy_es),
            "ferric_rel_delta": cy_spread,
        }
    )
    return results


def bench_flexible_ensembles(ferric_bin: str) -> list[dict]:
    panel = [
        ("icosane", "CCCCCCCCCCCCCCCCCCCC"),
        ("dodecane", "CCCCCCCCCCCC"),
        ("ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
        ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
        ("atropine", "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2"),
        ("quinine", "COc1ccc2nccc([C@@H](O)[C@H]3C[C@@H]4CCN3C[C@@H]4C=C)c2c1"),
        ("penicillin_g", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"),
        ("cholesterol", "CC(C)CCCC(C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C"),
    ]
    rows = []
    for name, smi in panel:
        js = json.loads(run_ferric(ferric_bin, smiles=smi, n_conformers=8, max_attempts=24, fmt="json"))
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=8, max_attempts=24, fmt="sdf")
        mols = load_sdf_mols(sdf)
        is_3d = bool(mols) and all(m.GetConformer().Is3D() for m in mols)
        mmff_vals = [mmff_energy(m) for m in mols]
        rows.append(
            {
                "name": name,
                "kept": len(js["conformers"]),
                "converged": js.get("converged_count"),
                "is_3d": is_3d,
                "mmff_min": min(mmff_vals) if mmff_vals else None,
            }
        )
    return rows


def bench_mol_inputs(ferric_bin: str) -> list[dict]:
    cases = [
        ("ala_2d", "C[C@H](N)C(=O)O", False),
        ("ala_3d", "C[C@H](N)C(=O)O", True),
        ("e_butene_2d", "C/C=C/C", False),
        ("z_butene_3d", "C/C=C\\C", True),
    ]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for name, smi, make_3d in cases:
            mol = Chem.MolFromSmiles(smi)
            if make_3d:
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            else:
                AllChem.Compute2DCoords(mol)
            path = Path(td) / f"{name}.mol"
            Chem.MolToMolFile(mol, str(path))
            sdf = run_ferric(ferric_bin, input_path=path, n_conformers=2, max_attempts=12)
            out_mols = load_sdf_mols(sdf)
            ok = bool(out_mols) and out_mols[0].GetConformer().Is3D()
            rows.append({"name": name, "ok": ok, "n_conf": len(out_mols)})
    return rows


def bench_isotopes_and_sulfur_stereo(ferric_bin: str) -> dict:
    # Isotope preservation ([2H] and [13C]).
    iso_cases = [
        ("deuterated_ethanol", "[2H]C([2H])([2H])CO", 2, 3),
        ("c13_acetic_acid", "[13C]C(=O)O", 13, 1),
    ]
    iso_rows = []
    for name, smi, expected_iso, expected_count in iso_cases:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=1, max_attempts=8)
        mols = load_sdf_mols(sdf)
        found = 0
        if mols:
            found = sum(1 for a in mols[0].GetAtoms() if a.GetIsotope() == expected_iso)
        iso_rows.append(
            {
                "name": name,
                "expected_iso": expected_iso,
                "expected_count": expected_count,
                "found_count": found,
                "ok": found == expected_count and bool(mols) and mols[0].GetConformer().Is3D(),
            }
        )

    # Sulfoxide stereo preservation verified with IUPAC 2013 CIP from 3D coordinates.
    s_rows = []
    for name, smi, expected_cip in [
        ("sulfoxide_cw", "C[S@@](=O)c1ccccc1", "R"),
        ("sulfoxide_ccw", "C[S@](=O)c1ccccc1", "S"),
    ]:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=2, max_attempts=16)
        mols = load_sdf_mols(sdf)
        cip_3d = None
        if mols:
            m_no_h = Chem.RemoveHs(Chem.Mol(mols[0]))
            for a in m_no_h.GetAtoms():
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            Chem.AssignStereochemistryFrom3D(m_no_h)
            centers = Chem.FindMolChiralCenters(m_no_h, useLegacyImplementation=False)
            for idx, code in centers:
                if m_no_h.GetAtomWithIdx(idx).GetSymbol() == "S":
                    cip_3d = code
        s_rows.append(
            {
                "name": name,
                "smiles": smi,
                "expected_iupac2013_cip": expected_cip,
                "rdkit_3d_iupac2013_cip": cip_3d,
                "ok": cip_3d == expected_cip,
            }
        )
    return {"isotopes": iso_rows, "sulfur_stereo": s_rows}


def _twist_from_plane(phi_deg: float) -> float:
    a = abs(phi_deg) % 180.0
    return min(a, 180.0 - a)


def _measure_bond_dihedral(mol: Chem.Mol, a: int, b: int) -> float:
    conf = mol.GetConformer()
    atom_a = mol.GetAtomWithIdx(a)
    atom_b = mol.GetAtomWithIdx(b)
    nbs_a = [nb.GetIdx() for nb in atom_a.GetNeighbors() if nb.GetIdx() != b]
    nbs_b = [nb.GetIdx() for nb in atom_b.GetNeighbors() if nb.GetIdx() != a]
    # Prefer heavy-atom substituents; fall back to H (e.g. phenol OH).
    i = next((x for x in nbs_a if mol.GetAtomWithIdx(x).GetAtomicNum() > 1), nbs_a[0])
    l = next((x for x in nbs_b if mol.GetAtomWithIdx(x).GetAtomicNum() > 1), nbs_b[0])
    return float(rdMolTransforms.GetDihedralDeg(conf, i, a, b, l))


def _n_eff_from_mols(mols: list[Chem.Mol], temp_k: float = 298.15) -> float:
    kt = 0.0019872041 * temp_k
    es = [float(m.GetProp("ENERGY_KCAL_MOL")) for m in mols]
    e0 = min(es)
    ws = [math.exp(-(e - e0) / kt) for e in es]
    s = sum(ws)
    return 1.0 / sum((w / s) ** 2 for w in ws)


def bench_n1_conjugated_torsions(ferric_bin: str) -> dict:
    # (name, smiles, selector_kind, min_twist, max_twist, extra_check)
    cases = [
        ("phenol", "Oc1ccccc1", "ar_O", 0.0, 10.0, None),
        ("anisole", "COc1ccccc1", "ar_O", 0.0, 10.0, None),
        ("vanillin", "COc1cc(C=O)ccc1O", "ar_all_OC", 0.0, 10.0, None),
        ("thioanisole", "CSc1ccccc1", "ar_S", 0.0, 10.0, None),
        ("N,N-dimethylaniline", "CN(C)c1ccccc1", "ar_N", 0.0, 20.0, None),
        ("nitrobenzene", "O=[N+]([O-])c1ccccc1", "ar_N", 0.0, 10.0, None),
        ("acetophenone", "CC(=O)c1ccccc1", "ar_C", 0.0, 10.0, None),
        ("methyl_benzoate", "COC(=O)c1ccccc1", "ar_C", 0.0, 10.0, None),
        ("benzoic_acid", "O=C(O)c1ccccc1", "ar_C", 0.0, 10.0, None),
        ("acetanilide", "CC(=O)Nc1ccccc1", "ar_N", 0.0, 20.0, None),
        ("methyl_vinyl_ether", "C=COC", "enol_co", 0.0, 15.0, "s_cis"),
        ("S-methyl_thioacetate", "CC(=O)SC", "thioester_cs", 0.0, 10.0, "z_thioester"),
        ("styrene", "C=Cc1ccccc1", "ar_C", 0.0, 25.0, None),
        ("2,2'-bipyridine", "c1ccc(-c2ccccn2)nc1", "ar_ar", 0.0, 10.0, "trans_nccn"),
        ("biphenyl", "c1ccc(-c2ccccc2)cc1", "ar_ar", 35.0, 55.0, None),
        # Ortho-crowded negative controls
        ("2,6-dimethylanisole", "COc1c(C)cccc1C", "ar_O", 55.0, 90.0, None),
        ("2,2'-dimethylbiphenyl", "Cc1ccccc1-c1ccccc1C", "ar_ar", 65.0, 90.0, None),
        ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C", "ar_N", 50.0, 90.0, None),
    ]
    rows = []
    all_ok = True
    for name, smi, kind, lo, hi, extra in cases:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=8, max_attempts=24, seed=42)
        mols = load_sdf_mols(sdf)
        if not mols:
            rows.append({"name": name, "ok": False, "reason": "no SDF mol parsed"})
            all_ok = False
            continue
        m0 = mols[0]
        matched_bonds = []
        for b in m0.GetBonds():
            if b.GetIsAromatic() or b.GetBondTypeAsDouble() != 1.0:
                continue
            a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            aa, ac = m0.GetAtomWithIdx(a), m0.GetAtomWithIdx(c)
            if aa.GetAtomicNum() == 1 or ac.GetAtomicNum() == 1:
                continue
            if kind == "ar_ar" and aa.GetIsAromatic() and ac.GetIsAromatic():
                matched_bonds.append((a, c))
            elif kind == "ar_all_OC" and (aa.GetIsAromatic() != ac.GetIsAromatic()):
                sub = ac if aa.GetIsAromatic() else aa
                if sub.GetSymbol() in ("O", "C"):
                    matched_bonds.append((a, c))
            elif kind.startswith("ar_") and (aa.GetIsAromatic() != ac.GetIsAromatic()):
                target_el = kind.split("_", 1)[1]
                sub = ac if aa.GetIsAromatic() else aa
                if sub.GetSymbol() == target_el:
                    matched_bonds.append((a, c))
            elif kind == "enol_co" and {aa.GetSymbol(), ac.GetSymbol()} == {"C", "O"}:
                matched_bonds.append((a, c))
            elif kind == "thioester_cs" and {aa.GetSymbol(), ac.GetSymbol()} == {"C", "S"}:
                c_atom = aa if aa.GetSymbol() == "C" else ac
                if any(nb.GetSymbol() == "O" for nb in c_atom.GetNeighbors()):
                    matched_bonds.append((a, c))

        if not matched_bonds:
            rows.append({"name": name, "ok": False, "reason": f"no bond matched {kind}"})
            all_ok = False
            continue

        twists = []
        phis = []
        ok = True
        for a, c in matched_bonds:
            phi = _measure_bond_dihedral(m0, a, c)
            tw = _twist_from_plane(phi)
            phis.append(round(phi, 2))
            twists.append(round(tw, 2))
            if not (lo <= tw <= hi):
                ok = False

        extra_val = None
        if extra == "s_cis":
            extra_val = phis[0]
            ok = ok and abs(extra_val) < 15.0
        elif extra == "z_thioester":
            a, c = matched_bonds[0]
            c_idx = a if m0.GetAtomWithIdx(a).GetSymbol() == "C" else c
            s_idx = c if c_idx == a else a
            o_idx = next(
                nb.GetIdx()
                for nb in m0.GetAtomWithIdx(c_idx).GetNeighbors()
                if nb.GetSymbol() == "O"
            )
            cm_idx = next(
                nb.GetIdx()
                for nb in m0.GetAtomWithIdx(s_idx).GetNeighbors()
                if nb.GetIdx() != c_idx and nb.GetAtomicNum() > 1
            )
            extra_val = round(
                float(rdMolTransforms.GetDihedralDeg(m0.GetConformer(), o_idx, c_idx, s_idx, cm_idx)),
                2,
            )
            ok = ok and abs(extra_val) < 15.0
        elif extra == "trans_nccn":
            a, c = matched_bonds[0]
            n1 = next(
                nb.GetIdx()
                for nb in m0.GetAtomWithIdx(a).GetNeighbors()
                if nb.GetIdx() != c and nb.GetSymbol() == "N"
            )
            n2 = next(
                nb.GetIdx()
                for nb in m0.GetAtomWithIdx(c).GetNeighbors()
                if nb.GetIdx() != a and nb.GetSymbol() == "N"
            )
            extra_val = round(
                float(rdMolTransforms.GetDihedralDeg(m0.GetConformer(), n1, a, c, n2)),
                2,
            )
            ok = ok and abs(extra_val) > 170.0

        all_ok = all_ok and ok
        rows.append(
            {
                "name": name,
                "smiles": smi,
                "target_twist": [lo, hi],
                "phi_deg": phis[0] if len(phis) == 1 else phis,
                "twist_deg": twists[0] if len(twists) == 1 else twists,
                "extra": extra,
                "extra_deg": extra_val,
                "kept": len(mols),
                "ok": ok,
            }
        )
    return {"all_ok": all_ok, "rows": rows}


def _count_unique_achiral(no_hs: list[Chem.Mol], mirror_tol: float = 0.05) -> int:
    reps: list[Chem.Mol] = []
    for m in no_hs:
        m_mir = Chem.Mol(m)
        conf = m_mir.GetConformer()
        for a in range(m_mir.GetNumAtoms()):
            p = conf.GetAtomPosition(a)
            conf.SetAtomPosition(a, (-p.x, p.y, p.z))
        is_enantiomer = any(
            float(rdMolAlign.GetBestRMS(m, r)) < mirror_tol
            or float(rdMolAlign.GetBestRMS(m_mir, r)) < mirror_tol
            for r in reps
        )
        if not is_enantiomer:
            reps.append(m)
    return len(reps)


def bench_n2_symmetry_dedup(ferric_bin: str) -> dict:
    # (name, smiles, max_so3_kept_or_none, max_achiral_unique, exact_one)
    cases = [
        ("neopentylbenzene", "CC(C)(C)Cc1ccccc1", 1, 1, True),
        ("t-butylcyclohexane", "CC(C)(C)C1CCCCC1", 1, 1, True),
        ("anisole", "COc1ccccc1", 1, 1, True),
        ("triethylamine", "CCN(CC)CC", None, 5, False),
        ("pentane", "CCCCC", 6, 4, False),
        ("diisopropyl_ether", "CC(C)OC(C)C", None, 5, False),
        ("tri_t_butylbenzene", "CC(C)(C)c1cc(C(C)(C)C)cc(C(C)(C)C)c1", 2, 2, False),
        (
            "Si_SiMe3_4",
            "C[Si](C)(C)[Si]([Si](C)(C)C)([Si](C)(C)C)[Si](C)(C)C",
            2,
            2,
            False,
        ),
    ]
    rows = []
    all_ok = True
    for name, smi, max_so3, max_achiral, exact_one in cases:
        sdf = run_ferric(
            ferric_bin,
            smiles=smi,
            n_conformers=8,
            max_attempts=24,
            seed=42,
            energy_window=5.0,
            rmsd_threshold=0.35,
        )
        mols = load_sdf_mols(sdf)
        kept = len(mols)
        neff = _n_eff_from_mols(mols) if mols else 0.0
        no_hs = [Chem.RemoveHs(Chem.Mol(m)) for m in mols]
        n_achiral = _count_unique_achiral(no_hs) if no_hs else 0
        # Check for any remaining RDKit proper-rotation symmetry-aware duplicate pairs (< 0.35 Å).
        min_pair_rms = None
        if kept > 1:
            min_pair_rms = min(
                float(rdMolAlign.GetBestRMS(no_hs[i], no_hs[j]))
                for i in range(kept)
                for j in range(i + 1, kept)
            )
        no_dups = min_pair_rms is None or min_pair_rms >= 0.35
        ok = (
            (kept == 1 and abs(neff - 1.0) < 1e-4)
            if exact_one
            else (no_dups and n_achiral <= max_achiral and (max_so3 is None or kept <= max_so3))
        )
        all_ok = all_ok and ok
        rows.append(
            {
                "name": name,
                "smiles": smi,
                "kept_so3": kept,
                "unique_achiral": n_achiral,
                "max_achiral": max_achiral,
                "n_eff": round(neff, 3),
                "min_rdkit_best_rms": round(min_pair_rms, 4) if min_pair_rms is not None else None,
                "ok": ok,
            }
        )

    # t-butylcyclohexane at 8 kcal/mol window: eq + ax (2 unique achiral; SO(3) may split ax+/ax- mirror twist-boats).
    tbu8_sdf = run_ferric(
        ferric_bin,
        smiles="CC(C)(C)C1CCCCC1",
        n_conformers=8,
        max_attempts=32,
        seed=42,
        energy_window=8.0,
        rmsd_threshold=0.35,
    )
    tbu8_mols = load_sdf_mols(tbu8_sdf)
    tbu8_nohs = [Chem.RemoveHs(Chem.Mol(m)) for m in tbu8_mols]
    tbu8_achiral = _count_unique_achiral(tbu8_nohs)
    tbu8_min_rms = (
        min(
            float(rdMolAlign.GetBestRMS(tbu8_nohs[i], tbu8_nohs[j]))
            for i in range(len(tbu8_nohs))
            for j in range(i + 1, len(tbu8_nohs))
        )
        if len(tbu8_nohs) > 1
        else None
    )
    tbu8_ok = tbu8_achiral == 2 and (tbu8_min_rms is None or tbu8_min_rms >= 0.35)
    all_ok = all_ok and tbu8_ok

    # Butane & pentane mirror-image gauche+ / gauche- preservation.
    but_mols = load_sdf_mols(
        run_ferric(ferric_bin, smiles="CCCC", n_conformers=16, max_attempts=48, seed=42)
    )
    but_phis = [
        round(float(rdMolTransforms.GetDihedralDeg(m.GetConformer(), 0, 1, 2, 3)), 1)
        for m in but_mols
    ]
    but_gp = any(35.0 <= p <= 85.0 for p in but_phis)
    but_gm = any(-85.0 <= p <= -35.0 for p in but_phis)
    but_ok = but_gp and but_gm
    all_ok = all_ok and but_ok

    pen_mols = load_sdf_mols(
        run_ferric(ferric_bin, smiles="CCCCC", n_conformers=16, max_attempts=48, seed=42)
    )
    pen_pairs = [
        (
            round(float(rdMolTransforms.GetDihedralDeg(m.GetConformer(), 0, 1, 2, 3)), 1),
            round(float(rdMolTransforms.GetDihedralDeg(m.GetConformer(), 1, 2, 3, 4)), 1),
        )
        for m in pen_mols
    ]
    pen_pos = any(p1 > 35.0 or p2 > 35.0 for p1, p2 in pen_pairs)
    pen_neg = any(p1 < -35.0 or p2 < -35.0 for p1, p2 in pen_pairs)
    pen_ok = pen_pos and pen_neg
    all_ok = all_ok and pen_ok

    return {
        "all_ok": all_ok,
        "rows": rows,
        "t_butylcyclohexane_8kcal": {
            "kept_so3": len(tbu8_mols),
            "unique_achiral": tbu8_achiral,
            "min_rdkit_best_rms": round(tbu8_min_rms, 4) if tbu8_min_rms is not None else None,
            "energies": [float(m.GetProp("ENERGY_KCAL_MOL")) for m in tbu8_mols],
            "ok": tbu8_ok,
        },
        "butane_mirror_images": {
            "kept": len(but_mols),
            "dihedrals_deg": but_phis,
            "has_g_plus": but_gp,
            "has_g_minus": but_gm,
            "ok": but_ok,
        },
        "pentane_mirror_images": {
            "kept": len(pen_mols),
            "dihedral_pairs_deg": pen_pairs,
            "has_pos_gauche": pen_pos,
            "has_neg_gauche": pen_neg,
            "ok": pen_ok,
        },
    }


def bench_p1_conjugation_limits(ferric_bin: str) -> dict:
    """Verify R4 P1 cases: aryl esters/carbamates, di-ortho aryl ethers, enones, and enamines."""
    def _twist(phi: float) -> float:
        a = abs(phi) % 180.0
        return min(a, 180.0 - a)

    cases = [
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", "[#6;a]:[#6;a]-[#8;X2]-[#6](=O)", 55.0, 90.0),
        ("phenyl_benzoate", "O=C(Oc1ccccc1)c1ccccc1", "[#6;a]:[#6;a]-[#8;X2]-[#6](=O)", 55.0, 90.0),
        ("4-nitrophenyl_acetate", "CC(=O)Oc1ccc([N+](=O)[O-])cc1", "[#6;a]:[#6;a]-[#8;X2]-[#6](=O)", 55.0, 90.0),
        ("phenyl_N-methylcarbamate", "CNC(=O)Oc1ccccc1", "[#6;a]:[#6;a]-[#8;X2]-[#6](=O)", 55.0, 90.0),
        ("trimethoprim_mid", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC", "[#6;a]:[#6;a](-[!#1])-[#8;X2]-[CH3]", 60.0, 90.0),
        ("1,2,3-trimethoxybenzene", "COc1cccc(OC)c1OC", "[#6;a](-[OX2])-[#6;a](-[OX2])-[#6;a](-[OX2])", 60.0, 90.0),
        ("2,6-dichloroanisole", "COc1c(Cl)cccc1Cl", "[#6;a]:[#6;a]-[#8;X2]-[CH3]", 60.0, 90.0),
        ("chalcone", "O=C(/C=C/c1ccccc1)c1ccccc1", "[#6]=[#6]-[#6](=O)-[#6]", 0.0, 20.0),
        ("4-methoxychalcone", "COc1ccc(/C=C/C(=O)c2ccccc2)cc1", "[#6]=[#6]-[#6](=O)-[#6]", 0.0, 20.0),
        ("N,N-dimethylvinylamine", "CN(C)C=C", "[#6]-[#7](-[#6])-[#6]=[#6]", 0.0, 20.0),
        ("enaminone", "CN(C)/C=C/C(=O)C", "[#6]-[#7](-[#6])-[#6]=[#6]", 0.0, 20.0),
    ]
    rows = []
    all_ok = True
    for name, smi, smarts, lo, hi in cases:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=8, max_attempts=24, seed=42)
        mols = load_sdf_mols(sdf)
        if not mols:
            all_ok = False
            rows.append({"name": name, "ok": False, "error": "no conformers"})
            continue
        m0 = Chem.RemoveHs(Chem.Mol(mols[0]))
        conf = m0.GetConformer()
        if name == "trimethoprim_mid":
            patt = Chem.MolFromSmarts("[#6;a]:[#6;a](:[#6;a](-[#8;X2])):([#8;X2]-[CH3])")
            # Directly find central OMe bonded to an aromatic C with two substituted ortho neighbors.
            mid_o = None
            for a in m0.GetAtoms():
                if a.GetSymbol() == "O":
                    nbs = a.GetNeighbors()
                    ar_nbs = [x for x in nbs if x.GetIsAromatic()]
                    c_nbs = [x for x in nbs if not x.GetIsAromatic() and x.GetSymbol() == "C"]
                    if ar_nbs and c_nbs:
                        ar = ar_nbs[0]
                        ortho_sub = sum(
                            1 for nb in ar.GetNeighbors() if nb.GetIsAromatic() and nb.GetDegree() >= 3
                        )
                        if ortho_sub >= 2:
                            ring_nb = [nb for nb in ar.GetNeighbors() if nb.GetIsAromatic()][0]
                            phi = float(rdMolTransforms.GetDihedralDeg(conf, ring_nb.GetIdx(), ar.GetIdx(), a.GetIdx(), c_nbs[0].GetIdx()))
                            mid_o = phi
                            break
            tw = _twist(mid_o) if mid_o is not None else None
        elif name == "1,2,3-trimethoxybenzene":
            tw = None
            mid_o = None
            for a in m0.GetAtoms():
                if a.GetSymbol() == "O":
                    ar_nbs = [x for x in a.GetNeighbors() if x.GetIsAromatic()]
                    c_nbs = [x for x in a.GetNeighbors() if not x.GetIsAromatic() and x.GetSymbol() == "C"]
                    if ar_nbs and c_nbs:
                        ar = ar_nbs[0]
                        ortho_sub = sum(
                            1 for nb in ar.GetNeighbors() if nb.GetIsAromatic() and nb.GetDegree() >= 3
                        )
                        if ortho_sub >= 2:
                            ring_nb = [nb for nb in ar.GetNeighbors() if nb.GetIsAromatic()][0]
                            mid_o = float(rdMolTransforms.GetDihedralDeg(conf, ring_nb.GetIdx(), ar.GetIdx(), a.GetIdx(), c_nbs[0].GetIdx()))
                            tw = _twist(mid_o)
                            break
        else:
            patt = Chem.MolFromSmarts(smarts)
            match = m0.GetSubstructMatch(patt) if patt else ()
            if len(match) >= 4:
                mid_o = float(rdMolTransforms.GetDihedralDeg(conf, match[0], match[1], match[2], match[3]))
                tw = _twist(mid_o)
            else:
                mid_o = None
                tw = None
        ok = tw is not None and lo <= tw <= hi
        all_ok = all_ok and ok
        rows.append(
            {
                "name": name,
                "smiles": smi,
                "phi_deg": round(mid_o, 2) if mid_o is not None else None,
                "twist_deg": round(tw, 2) if tw is not None else None,
                "target": [lo, hi],
                "kept": len(mols),
                "ok": ok,
            }
        )
    return {"all_ok": all_ok, "rows": rows}


def bench_q1_q2_q3(ferric_bin: str) -> dict:
    """Verify R5 Q1 (ring E/Z closure tags & respellings), Q2 (SDF explicit-H E/Z roundtrip), Q3 (strained N)."""
    # Q1: Ring E/Z dihedrals from raw SMILES.
    q1_cases = [
        ("1,5-cyclooctadiene_ZZ", "C1C/C=C\\CC/C=C\\1", [True, True]),
        ("E-cyclooctene_close_slash", "C1=C/CCCCCC/1", [False]),
        ("Z-cyclooctene_close_slash", "C1=C\\CCCCCC/1", [True]),
        ("E-cyclododecene_close_slash", "C1=C/CCCCCCCCCC/1", [False]),
        ("E-cyclooct-2-en-1-one", "C1=C/C(=O)CCCCC/1", [False]),
        ("E-cyclooctene_alt", "C1CCC/C=C/CC1", [False]),
        ("Z-cyclooctene_open_slash", "C/1=C/CCCCCC1", [True]),
        ("E-cyclooctene_open_bslash", "C\\1=C/CCCCCC1", [False]),
    ]
    q1_rows = []
    q1_ok = True
    for name, smi, expect_cis in q1_cases:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=2, max_attempts=16, seed=42)
        mols = load_sdf_mols(sdf)
        if not mols:
            q1_ok = False
            q1_rows.append({"name": name, "ok": False, "error": "no conformers"})
            continue
        m0 = Chem.RemoveHs(Chem.Mol(mols[0]))
        conf = m0.GetConformer()
        got_cis = []
        phis = []
        for b in m0.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetBeginAtom().GetSymbol() == "C" and b.GetEndAtom().GetSymbol() == "C":
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                nb_u = [x.GetIdx() for x in b.GetBeginAtom().GetNeighbors() if x.GetIdx() != v and x.GetSymbol() == "C"][0]
                nb_v = [x.GetIdx() for x in b.GetEndAtom().GetNeighbors() if x.GetIdx() != u and x.GetSymbol() == "C"][0]
                phi = float(rdMolTransforms.GetDihedralDeg(conf, nb_u, u, v, nb_v))
                phis.append(round(phi, 1))
                got_cis.append(abs(phi) < 45.0)
        ok = got_cis == expect_cis
        q1_ok = q1_ok and ok
        q1_rows.append({"name": name, "smiles": smi, "phis_deg": phis, "got_cis": got_cis, "expect_cis": expect_cis, "ok": ok})

    # Q2: SMILES -> conformer SDF -> ferric chem info --json keeps E/Z.
    q2_cases = [
        ("E-cyclooctene", "C1CCC/C=C/CC1", "STEREOE"),
        ("Z-cyclooctene", "C1CCC/C=C\\CC1", "STEREOZ"),
        ("E-cyclododecene", "C1=C/CCCCCCCCCC/1", "STEREOE"),
        ("Z-cyclododecene", "C1=C\\CCCCCCCCCC/1", "STEREOZ"),
        ("E-2-butene", "C/C=C/C", "STEREOE"),
        ("Z-2-butene", "C/C=C\\C", "STEREOZ"),
    ]
    q2_rows = []
    q2_ok = True
    p_keep = Chem.SmilesParserParams()
    p_keep.removeHs = False
    with tempfile.TemporaryDirectory() as td:
        for name, smi, expect_st in q2_cases:
            sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=1, max_attempts=16, seed=42)
            sdf_path = Path(td) / f"{name}.sdf"
            sdf_path.write_text(sdf)
            res = subprocess.run(
                [ferric_bin, "chem", "info", "--input", str(sdf_path), "--json"],
                capture_output=True, text=True, check=True,
            )
            canon = json.loads(res.stdout).get("canonical_smiles", "")
            rm = Chem.MolFromSmiles(canon, p_keep)
            sts = [str(b.GetStereo()) for b in rm.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE] if rm else []
            ok = sts == [expect_st]
            q2_ok = q2_ok and ok
            q2_rows.append({"name": name, "canon": canon, "rdkit_stereo": sts, "expect": expect_st, "ok": ok})

    # Q3: Strained 3/4-ring and bridgehead N angle sums & MMFF strain.
    q3_cases = [
        ("N-vinylaziridine", "C=CN1CC1", 315.0, True),
        ("N-phenylaziridine", "c1ccc(N2CC2)cc1", 315.0, True),
        ("2-azetine", "C1=CNC1", 345.0, True),
        ("dehydroquinuclidine", "C1=CN2CCC1CC2", 340.0, True),
        ("N-vinylpyrrolidine", "C=CN1CCCC1", 350.0, False),
    ]
    q3_rows = []
    q3_ok = True
    for name, smi, thresh, is_max in q3_cases:
        sdf = run_ferric(ferric_bin, smiles=smi, n_conformers=2, max_attempts=16, seed=42)
        mols = load_sdf_mols(sdf)
        m0 = mols[0]
        conf = m0.GetConformer()
        n_atom = next(a for a in m0.GetAtoms() if a.GetSymbol() == "N")
        nbs = [x.GetIdx() for x in n_atom.GetNeighbors()]
        ang_sum = (
            float(rdMolTransforms.GetAngleDeg(conf, nbs[0], n_atom.GetIdx(), nbs[1]))
            + float(rdMolTransforms.GetAngleDeg(conf, nbs[1], n_atom.GetIdx(), nbs[2]))
            + float(rdMolTransforms.GetAngleDeg(conf, nbs[0], n_atom.GetIdx(), nbs[2]))
        )
        ok = (ang_sum <= thresh) if is_max else (ang_sum >= thresh)
        q3_ok = q3_ok and ok
        q3_rows.append({"name": name, "angle_sum_deg": round(ang_sum, 1), "thresh": thresh, "is_max": is_max, "mmff": mmff_energy(m0), "ok": ok})

    return {"all_ok": q1_ok and q2_ok and q3_ok, "q1": q1_rows, "q2": q2_rows, "q3": q3_rows}


def bench_s1_natural_products_n1(ferric_bin: str) -> dict:
    """Verify R6 S1: n=1 stereocentre preservation on PubChem natural products, macrolactone, and cages."""
    natural_products = [
        ("oleanolic_acid", "C[C@]12CC[C@@H](C([C@@H]1CC[C@@]3([C@@H]2CC=C4[C@]3(CC[C@@]5([C@H]4CC(CC5)(C)C)C(=O)O)C)C)(C)C)O"),
        ("ursolic_acid", "C[C@@H]1CC[C@@]2(CC[C@@]3(C(=CC[C@H]4[C@]3(CC[C@@H]5[C@@]4(CC[C@@H](C5(C)C)O)C)C)[C@@H]2[C@H]1C)C)C(=O)O"),
        ("betulin", "CC(=C)[C@@H]1CC[C@]2([C@H]1[C@H]3CC[C@@H]4[C@]5(CC[C@@H](C([C@@H]5CC[C@]4([C@@]3(CC2)C)C)(C)C)O)C)CO"),
        ("lupeol", "CC(=C)[C@@H]1CC[C@]2([C@H]1[C@H]3CC[C@@H]4[C@]5(CC[C@@H](C([C@@H]5CC[C@]4([C@@]3(CC2)C)C)(C)C)O)C)C"),
        ("erythromycin", "CC[C@@H]1[C@@]([C@@H]([C@H](C(=O)[C@@H](C[C@@]([C@@H]([C@H]([C@@H]([C@H](C(=O)O1)C)O[C@H]2C[C@@]([C@H]([C@@H](O2)C)O)(C)OC)C)O[C@H]3[C@@H]([C@H](C[C@H](O3)C)N(C)C)O)(C)O)C)C)O)(C)O"),
        ("reserpine", "CO[C@H]1[C@@H](C[C@@H]2CN3CCC4=C([C@H]3C[C@@H]2[C@@H]1C(=O)OC)NC5=C4C=CC(=C5)OC)OC(=O)C6=CC(=C(C(=C6)OC)OC)OC"),
    ]
    cages = [
        ("quadricyclane", "C1C2C3C4C2C1C34"),
        ("methyl_quadricyclane", "C[C@@]12[C@H]3[C@@H]4[C@H]2[C@H]1[C@@H]34"),
        ("quadricyclane_acid", "O=C(O)[C@]12[C@@H]3C[C@H]4[C@@H]1[C@@H]3[C@H]24"),
        ("cubane", "C12C3C4C1C5C2C3C45"),
        ("prismane", "C12C3C1C4C2C34"),
        ("camphor", "CC1(C)[C@@H]2CC[C@@]1(C)C(=O)C2"),
    ]
    seeds16 = [42] + list(range(1, 16))
    seeds8 = [42, 1, 2, 3, 4, 5, 6, 7]

    def _iso_can(smi: str) -> str:
        m = Chem.MolFromSmiles(smi)
        assert m is not None
        return Chem.MolToSmiles(m, isomericSmiles=True)

    def _min_bary(mol: Chem.Mol) -> float:
        conf = mol.GetConformer()
        worst = 10.0
        for a in mol.GetAtoms():
            if a.GetDegree() == 4 and a.GetHybridization() == Chem.HybridizationType.SP3:
                pc = np.array(conf.GetAtomPosition(a.GetIdx()))
                nbs = [np.array(conf.GetAtomPosition(nb.GetIdx())) for nb in a.GetNeighbors()]
                p0, p1, p2, p3 = nbs
                v_tot = float(np.dot(np.cross(p2 - p1, p3 - p1), p0 - p1))
                if abs(v_tot) < 1e-6:
                    return -999.0
                v = [p - pc for p in nbs]
                ts = [
                    float(np.dot(v[1], np.cross(v[3], v[2]))),
                    float(np.dot(v[0], np.cross(v[2], v[3]))),
                    float(np.dot(v[0], np.cross(v[3], v[1]))),
                    float(np.dot(v[0], np.cross(v[1], v[2]))),
                ]
                worst = min(worst, *(t / v_tot for t in ts))
        return worst

    np_rows = []
    all_ok = True
    for name, smi in natural_products:
        exp = _iso_can(smi)
        wrong = 0
        errs = 0
        min_b = 10.0
        times_ms = []
        for seed in seeds16:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", "1", "--seed", str(seed), "--format", "sdf"],
                capture_output=True, text=True,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if proc.returncode != 0:
                errs += 1
                continue
            mols = load_sdf_mols(proc.stdout)
            if not mols:
                errs += 1
                continue
            m = mols[0]
            min_b = min(min_b, _min_bary(m))
            Chem.AssignStereochemistryFrom3D(m)
            got = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
            if got != exp:
                wrong += 1
        ok = wrong == 0 and errs == 0
        all_ok = all_ok and ok
        np_rows.append(
            {
                "name": name,
                "wrong": wrong,
                "errors": errs,
                "seeds": len(seeds16),
                "min_bary": round(min_b, 3),
                "avg_ms": round(float(np.mean(times_ms)), 1),
                "max_ms": round(float(np.max(times_ms)), 1),
                "ok": ok,
            }
        )

    # Smaller macrolactone at n=1, max_attempts=8.
    macro_smi = "[C@H]1(C(=O)O[C@@H]2[C@]([C@H]1O)(C)O[C@H]([C@H](OC(/C=C/[C@H](CCCC)O)=O)[C@H]2C)C)C"
    macro_exp = _iso_can(macro_smi)
    macro_wrong = 0
    macro_errs = 0
    macro_min_b = 10.0
    for seed in seeds8:
        proc = subprocess.run(
            [ferric_bin, "conformers", "--smiles", macro_smi, "--n-conformers", "1", "--max-attempts", "8", "--seed", str(seed), "--format", "sdf"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            macro_errs += 1
            continue
        mols = load_sdf_mols(proc.stdout)
        if not mols:
            macro_errs += 1
            continue
        m = mols[0]
        macro_min_b = min(macro_min_b, _min_bary(m))
        Chem.AssignStereochemistryFrom3D(m)
        if Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True) != macro_exp:
            macro_wrong += 1
    macro_ok = macro_wrong == 0 and macro_errs == 0
    all_ok = all_ok and macro_ok

    cage_rows = []
    for name, smi in cages:
        has_input_stereo = "@" in smi
        exp = _iso_can(smi)
        exp_conn = Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)
        proc = subprocess.run(
            [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", "1", "--seed", "42", "--format", "sdf"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            all_ok = False
            cage_rows.append({"name": name, "ok": False, "error": proc.stderr.strip()})
            continue
        mols = load_sdf_mols(proc.stdout)
        if not mols:
            all_ok = False
            cage_rows.append({"name": name, "ok": False, "error": "no conformers"})
            continue
        m = mols[0]
        mb = _min_bary(m)
        Chem.AssignStereochemistryFrom3D(m)
        m_no_h = Chem.RemoveHs(m)
        if has_input_stereo:
            got = Chem.MolToSmiles(m_no_h, isomericSmiles=True)
            ok = got == exp and mb >= -0.18
        else:
            got_conn = Chem.MolToSmiles(m_no_h, isomericSmiles=False)
            ok = got_conn == exp_conn and mb >= -0.18
        all_ok = all_ok and ok
        cage_rows.append({"name": name, "min_bary": round(mb, 3), "has_input_stereo": has_input_stereo, "ok": ok})

    # Minor parser check: chem info rejects contradictory ring-closure tags.
    ci_proc = subprocess.run(
        [ferric_bin, "chem", "info", "--smiles", "C/1=C/CCCCCC/1", "--json"],
        capture_output=True, text=True,
    )
    ci_reject_ok = ci_proc.returncode != 0
    all_ok = all_ok and ci_reject_ok

    return {
        "all_ok": all_ok,
        "natural_products_n1": np_rows,
        "small_macrolactone_8att": {
            "wrong": macro_wrong,
            "errors": macro_errs,
            "seeds": len(seeds8),
            "min_bary": round(macro_min_b, 3),
            "ok": macro_ok,
        },
        "strained_cages": cage_rows,
        "chem_info_rejects_contradictory_ring_tags": ci_reject_ok,
    }


def bench_u1_u2(ferric_bin: str) -> dict:
    """Verify R7 U1 (n_conformers cap) and U2 (7+ fused 3-ring cages across 6 seeds)."""
    u1_rows = []
    u1_ok = True
    for name, smi in [
        ("butane", "CCCC"),
        ("octane", "CCCCCCCC"),
        ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("E-cyclooctene", "C1CCC/C=C/CC1"),
    ]:
        for target in (1, 2, 3):
            proc = subprocess.run(
                [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", str(target), "--seed", "42", "--format", "json"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                u1_ok = False
                u1_rows.append({"name": name, "target": target, "ok": False, "error": proc.stderr.strip()})
                continue
            data = json.loads(proc.stdout)
            got = int(data["n_conformers"])
            ok = (1 <= got <= target) and (target != 1 or got == 1) and isinstance(data.get("warnings"), list)
            u1_ok = u1_ok and ok
            u1_rows.append({"name": name, "target": target, "got": got, "ok": ok})

    u2_cases = [
        ("bicyclo[1.1.0]butane", "C1C2CC12"),
        ("chiral_bicyclobutane_ester", "COC(=O)[C@]12C[C@@]1(C)C2"),
        ("bicyclobutane_phenyl_sulfone", "O=S(=O)(c1ccccc1)C12CC1C2"),
        ("azabicyclobutane", "C1N2CC12"),
        ("benzvalene", "C1=CC2C3C1C23"),
        ("tetrahedrane", "C12C3C1C23"),
        ("[1.1.1]propellane", "C1C23CC12C3"),
        ("spiropentane", "C1CC12CC2"),
        ("tetra_tert_butyltetrahedrane", "CC(C)(C)C12C3(C(C)(C)C)C1(C(C)(C)C)C23C(C)(C)C"),
    ]
    u2_rows = []
    u2_ok = True
    for name, smi in u2_cases:
        errs = 0
        wrong = 0
        has_stereo = "@" in smi
        exp_iso = Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=True)
        exp_conn = Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=False)
        for seed in (42, 1, 2, 3, 4, 5):
            proc = subprocess.run(
                [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", "1", "--seed", str(seed), "--format", "sdf"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errs += 1
                continue
            mols = load_sdf_mols(proc.stdout)
            if len(mols) != 1:
                errs += 1
                continue
            m = mols[0]
            Chem.AssignStereochemistryFrom3D(m)
            m_no_h = Chem.RemoveHs(m)
            if has_stereo:
                if Chem.MolToSmiles(m_no_h, isomericSmiles=True) != exp_iso:
                    wrong += 1
            elif Chem.MolToSmiles(m_no_h, isomericSmiles=False) != exp_conn:
                wrong += 1
        ok = errs == 0 and wrong == 0
        u2_ok = u2_ok and ok
        u2_rows.append({"name": name, "errors": errs, "wrong": wrong, "seeds": 6, "ok": ok})

    # V1: substituted spiropentane stereoisomers + perpendicular inter-ring angles.
    v1_spiro_families = [
        ("1,4-dimethylspiropentane", [
            "C[C@H]1C[C@]12C[C@H]2C",
            "C[C@H]1C[C@]12C[C@@H]2C",
            "C[C@@H]1C[C@]12C[C@H]2C",
            "C[C@@H]1C[C@]12C[C@@H]2C",
        ]),
        ("1-fluoro-4-methylspiropentane", [
            "C[C@H]1C[C@]12C[C@H]2F",
            "C[C@H]1C[C@]12C[C@@H]2F",
            "C[C@@H]1C[C@]12C[C@H]2F",
            "C[C@@H]1C[C@]12C[C@@H]2F",
            "C[C@H]1C[C@@]12C[C@H]2F",
            "C[C@H]1C[C@@]12C[C@@H]2F",
            "C[C@@H]1C[C@@]12C[C@H]2F",
            "C[C@@H]1C[C@@]12C[C@@H]2F",
        ]),
        ("4-methyl-1-carboxylic_spiropentane", [
            "C[C@H]1C[C@]12C[C@H]2C(=O)O",
            "C[C@H]1C[C@]12C[C@@H]2C(=O)O",
            "C[C@@H]1C[C@]12C[C@H]2C(=O)O",
            "C[C@@H]1C[C@]12C[C@@H]2C(=O)O",
            "C[C@H]1C[C@@]12C[C@H]2C(=O)O",
            "C[C@H]1C[C@@]12C[C@@H]2C(=O)O",
            "C[C@@H]1C[C@@]12C[C@H]2C(=O)O",
            "C[C@@H]1C[C@@]12C[C@@H]2C(=O)O",
        ]),
    ]
    v1_ok = True
    v1_iso_rows = []
    for fam_name, smis in v1_spiro_families:
        wrong = 0
        errs = 0
        for smi in smis:
            exp = Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=True)
            proc = subprocess.run(
                [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", "1", "--seed", "42", "--format", "sdf"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errs += 1
                continue
            mols = load_sdf_mols(proc.stdout)
            if len(mols) != 1:
                errs += 1
                continue
            m = mols[0]
            Chem.AssignStereochemistryFrom3D(m)
            got = Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)
            if got != exp:
                wrong += 1
        ok = errs == 0 and wrong == 0
        v1_ok = v1_ok and ok
        v1_iso_rows.append({"family": fam_name, "wrong": wrong, "errors": errs, "total": len(smis), "ok": ok})

    def _spiro_angles_deg(mol: Chem.Mol) -> list[float]:
        conf = mol.GetConformer()
        m_nh = Chem.RemoveHs(Chem.Mol(mol))
        conf_nh = m_nh.GetConformer()
        edges = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m_nh.GetBonds()}
        angs = []
        for a in m_nh.GetAtoms():
            nbs = [x.GetIdx() for x in a.GetNeighbors()]
            if len(nbs) != 4:
                continue
            tris = [(nbs[i], nbs[j]) for i in range(4) for j in range(i + 1, 4) if (min(nbs[i], nbs[j]), max(nbs[i], nbs[j])) in edges]
            if len(tris) != 2:
                continue
            (u1, v1), (u2, v2) = tris
            if {u1, v1} & {u2, v2}:
                continue
            ps = np.array(conf_nh.GetAtomPosition(a.GetIdx()))
            n1 = np.cross(np.array(conf_nh.GetAtomPosition(u1)) - ps, np.array(conf_nh.GetAtomPosition(v1)) - ps)
            n2 = np.cross(np.array(conf_nh.GetAtomPosition(u2)) - ps, np.array(conf_nh.GetAtomPosition(v2)) - ps)
            c = abs(float(np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2))))
            angs.append(round(math.degrees(math.acos(min(1.0, c))), 1))
        return angs

    v1_geom_rows = []
    for name, smi, expect_n in [
        ("spiropentane", "C1CC12CC2", 1),
        ("spiropentylamine", "NC1CC12CC2", 1),
        ("dispiro[2.0.2.1]heptane", "C1CC12CC21CC1", 2),
    ]:
        errs = 0
        min_ang = 999.0
        for seed in (42, 1, 2, 3, 4, 5):
            proc = subprocess.run(
                [ferric_bin, "conformers", "--smiles", smi, "--n-conformers", "1", "--seed", str(seed), "--format", "sdf"],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                errs += 1
                continue
            mols = load_sdf_mols(proc.stdout)
            if len(mols) != 1:
                errs += 1
                continue
            angs = _spiro_angles_deg(mols[0])
            if len(angs) != expect_n:
                errs += 1
                continue
            min_ang = min(min_ang, *angs)
        ok = errs == 0 and min_ang > 80.0
        v1_ok = v1_ok and ok
        v1_geom_rows.append({"name": name, "errors": errs, "min_inter_ring_deg": min_ang, "ok": ok})

    return {
        "all_ok": u1_ok and u2_ok and v1_ok,
        "u1_ok": u1_ok,
        "u2_ok": u2_ok,
        "v1_ok": v1_ok,
        "u1": u1_rows,
        "u2": u2_rows,
        "v1_spiro_isomers": v1_iso_rows,
        "v1_spiro_angles": v1_geom_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ferric", default="target/release/ferric", help="Path to ferric binary")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    geom = bench_geometry_and_is3d(args.ferric)
    h3 = bench_h3_cases(args.ferric)
    flex = bench_flexible_ensembles(args.ferric)
    mol_io = bench_mol_inputs(args.ferric)
    iso_s = bench_isotopes_and_sulfur_stereo(args.ferric)
    n1 = bench_n1_conjugated_torsions(args.ferric)
    n2 = bench_n2_symmetry_dedup(args.ferric)
    p1 = bench_p1_conjugation_limits(args.ferric)
    q123 = bench_q1_q2_q3(args.ferric)
    s1 = bench_s1_natural_products_n1(args.ferric)
    u12 = bench_u1_u2(args.ferric)

    report = {
        "geometry_is3d": geom,
        "h3_energies": h3,
        "flexible_ensembles": flex,
        "mol_file_inputs": mol_io,
        "isotopes_and_sulfur_stereo": iso_s,
        "n1_conjugated_torsions": n1,
        "n2_symmetry_dedup": n2,
        "p1_conjugation_limits": p1,
        "q1_q2_q3": q123,
        "s1_natural_products_n1": s1,
        "u1_u2": u12,
    }
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    failed = (
        not geom["all_is3d"]
        or any(not r["ok"] for r in mol_io)
        or any(not r["ok"] for r in iso_s["isotopes"])
        or any(not r["ok"] for r in iso_s["sulfur_stereo"])
        or not n1["all_ok"]
        or not n2["all_ok"]
        or not p1["all_ok"]
        or not q123["all_ok"]
        or not s1["all_ok"]
        or not u12["all_ok"]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
