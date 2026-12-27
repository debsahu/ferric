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
from pathlib import Path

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

    report = {
        "geometry_is3d": geom,
        "h3_energies": h3,
        "flexible_ensembles": flex,
        "mol_file_inputs": mol_io,
        "isotopes_and_sulfur_stereo": iso_s,
    }
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    failed = (
        not geom["all_is3d"]
        or any(not r["ok"] for r in mol_io)
        or any(not r["ok"] for r in iso_s["isotopes"])
        or any(not r["ok"] for r in iso_s["sulfur_stereo"])
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
