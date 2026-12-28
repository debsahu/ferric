"""Smoke tests covering every exported function in the ferric_nmr Python module."""

from pathlib import Path
import numpy as np
import pytest

import ferric_nmr


def test_version():
    v = ferric_nmr.version()
    assert isinstance(v, str)
    assert len(v.split(".")) >= 3
    assert ferric_nmr.__version__ == v


def test_predict_small_molecule_shifts():
    res = ferric_nmr.predict_small_molecule_shifts("CC(=O)OCC", solvent="CDCl3", mode="ensemble")
    assert res["smiles"] == "CC(=O)OCC"
    assert res["mode"] == "ensemble"
    assert len(res["h1"]) >= 2
    assert len(res["c13"]) >= 3
    for sig in res["h1"]:
        assert np.isfinite(sig["shift_ppm"])
        assert sig["sd_ppm"] > 0.0

    with pytest.raises(ValueError):
        ferric_nmr.predict_small_molecule_shifts("not-a-valid-smiles%%%")


def test_predict_heteronucleus_shifts():
    f19 = ferric_nmr.predict_heteronucleus_shifts("FC(F)(F)c1ccccc1", nucleus="19F")
    assert len(f19) >= 1
    assert f19[0]["nucleus"] == "19F"
    assert np.isfinite(f19[0]["shift_ppm"])

    p31 = ferric_nmr.predict_heteronucleus_shifts("COP(=O)(OC)OC", nucleus="31P")
    assert len(p31) == 1
    assert p31[0]["nucleus"] == "31P"

    b11 = ferric_nmr.predict_heteronucleus_shifts("OB(O)c1ccccc1", nucleus="11B")
    assert len(b11) == 1
    assert b11[0]["nucleus"] == "11B"

    si29 = ferric_nmr.predict_heteronucleus_shifts("C[Si](C)(C)C", nucleus="29Si")
    assert len(si29) == 1
    assert si29[0]["nucleus"] == "29Si"
    assert si29[0]["insufficient_data"] is True

    # REQUEST_02: unfamiliar chemistry fields exposed without altering shift
    ch3f = ferric_nmr.predict_heteronucleus_shifts("CF", nucleus="19F")
    assert len(ch3f) == 1
    assert ch3f[0]["unfamiliar"] is True
    assert ch3f[0]["is_familiar"] is False
    assert isinstance(ch3f[0]["warning"], str) and "CH3" in ch3f[0]["warning"]
    assert ch3f[0]["familiarity"]["sigma_multiplier"] > 1.0
    assert "unfamiliar" in ch3f[0]["uncertainty_label"].lower()

    # Ordinary phenyl fluorine stays familiar
    phf = ferric_nmr.predict_heteronucleus_shifts("Fc1ccccc1", nucleus="19F")
    assert len(phf) == 1
    assert phf[0]["unfamiliar"] is False
    assert phf[0]["is_familiar"] is True

    # Small-molecule 1H/13C familiarity is disabled (did not beat chance on dev_unseen_v2),
    # so ordinary molecules are never falsely flagged, per-signal fields stay None,
    # and uncertainty_calibrated stays False.
    for smi in ("Cc1ccccc1", "CCO"):
        mol_pred = ferric_nmr.predict_small_molecule_shifts(smi, solvent="CDCl3", mode="ensemble")
        assert mol_pred["has_unfamiliar_atoms"] is False
        assert mol_pred["uncertainty_calibrated"] is False
        assert "no familiarity check" in mol_pred["uncertainty_label"]
        assert "unavailable" not in mol_pred["uncertainty_label"]
        assert mol_pred["h1"][0]["familiarity"] is None
        assert mol_pred["h1"][0]["is_familiar"] is None
        assert mol_pred["h1"][0]["unfamiliar"] is None
        assert mol_pred["h1"][0]["warning"] is None


def test_generate_structures():
    res = ferric_nmr.generate_structures("C4H8O", mode="exhaustive", seed=42)
    assert res["formula"] == "C4H8O"
    assert res["status"] == "Exhaustive"
    assert res["truncation_warning"] is None
    assert res["violations_are_upper_bounds"] is False
    assert res["used_guided_search"] is False
    assert len(res["structures"]) == 26

    # W1: default max_candidates is 500 with explicit truncation_warning on C8H10O.
    capped = ferric_nmr.generate_structures("C8H10O", seed=42)
    assert len(capped["structures"]) == 500
    assert capped["status"] == "StoppedAtCandidateLimit"
    assert isinstance(capped["truncation_warning"], str) and "500" in capped["truncation_warning"]

    # W1: max_candidates=0 rejected with ValueError (matching CLI and MCP).
    with pytest.raises(ValueError, match="1..=5000"):
        ferric_nmr.generate_structures("C4H8O", max_candidates=0)

    tr = ferric_nmr.generate_structures("C4H8O", mode="guided", seed=42, max_candidates=5, restarts=2, steps=200)
    assert tr["used_guided_search"] is True
    assert tr["status"] != "Exhaustive"
    assert len(tr["structures"]) <= 5


def test_generate_conformers():
    res = ferric_nmr.generate_conformers(
        "CCCC", n_conformers=4, seed=42, temperature_k=298.15, include_sdf=True, include_xyz=True
    )
    assert res["seed"] == 42
    assert res["temperature_k"] == pytest.approx(298.15)
    n = res["n_conformers"]
    assert 1 <= n <= 4
    assert len(res["elements"]) == 14  # C4H10
    assert len(res["bonds"]) == 13
    assert len(res["coords"]) == n
    assert res["coords"][0].shape == (14, 3)
    assert np.all(np.isfinite(res["coords"][0]))
    weights = np.array(res["boltzmann_weights"], dtype=np.float64)
    assert np.isclose(weights.sum(), 1.0, atol=1e-9)
    assert 1.0 - 1e-9 <= res["n_eff"] <= n + 1e-9
    assert isinstance(res["sdf"], str) and "M  END" in res["sdf"]
    assert isinstance(res["xyz"], str) and "energy_kcal_mol=" in res["xyz"]

    # Deterministic for same seed
    res2 = ferric_nmr.generate_conformers("CCCC", n_conformers=4, seed=42, temperature_k=298.15)
    assert res["energies_kcal_mol"] == res2["energies_kcal_mol"]
    assert res["boltzmann_weights"] == res2["boltzmann_weights"]
    assert isinstance(res["warnings"], list)

    # U1: n_conformers cap is strictly respected (especially n=1)
    for target in (1, 2, 3):
        r_oct = ferric_nmr.generate_conformers("CCCCCCCC", n_conformers=target, seed=42)
        assert 1 <= r_oct["n_conformers"] <= target
        assert len(r_oct["coords"]) == r_oct["n_conformers"]
        assert len(r_oct["boltzmann_weights"]) == r_oct["n_conformers"]
        assert isinstance(r_oct["warnings"], list)
        if target == 1:
            assert r_oct["n_conformers"] == 1
            assert np.isclose(r_oct["boltzmann_weights"][0], 1.0, atol=1e-12)

    with pytest.raises(ValueError):
        ferric_nmr.generate_conformers("CCCC", n_conformers=0)
    with pytest.raises(ValueError):
        ferric_nmr.generate_conformers("CCCC", temperature_k=0.0)


def test_predict_protein_coil_shifts():
    res = ferric_nmr.predict_protein_coil_shifts("MQIFVKTLTG", ph=6.5, temp_k=298.15, ionic_strength=0.15)
    assert len(res) == 10
    assert res[0]["aa"] == "M"
    assert res[0]["hn"] is None  # N-terminus unobservable in 15N-HSQC
    assert res[-1]["aa"] == "G"
    assert res[-1]["cb"] is None  # Glycine has no CB
    assert np.isfinite(res[-1]["ca"])


def test_pick_peaks_2d_classical():
    rng = np.random.default_rng(42)
    axis_h = np.linspace(10.5, 6.5, 96)
    axis_n = np.linspace(132.0, 108.0, 96)
    hh, nn = np.meshgrid(axis_h, axis_n)
    mat = rng.normal(0.0, 0.5, size=(96, 96)).astype(np.float32)
    mat += 50.0 * np.exp(-(((hh - 8.25) / 0.05) ** 2 + ((nn - 120.5) / 0.4) ** 2))
    mat += 40.0 * np.exp(-(((hh - 7.75) / 0.05) ** 2 + ((nn - 115.0) / 0.4) ** 2))

    peaks = ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, snr=5.0, method="classical")
    assert len(peaks) >= 2
    assert any(abs(p["h"] - 8.25) < 0.1 and abs(p["n"] - 120.5) < 0.8 for p in peaks)


def test_assign_backbone():
    seq = "ALAG"
    peaks = [
        {"exp": "HSQC", "h": 8.25, "n": 124.2, "height": 100.0},
        {"exp": "HNCA", "h": 8.25, "n": 124.2, "c": 52.5, "height": 80.0},
        {"exp": "HSQC", "h": 8.18, "n": 122.4, "height": 100.0},
        {"exp": "HNCA", "h": 8.18, "n": 122.4, "c": 55.1, "height": 80.0},
        {"exp": "HNCA", "h": 8.18, "n": 122.4, "c": 52.5, "height": 40.0},
        {"exp": "HSQC", "h": 8.33, "n": 109.7, "height": 100.0},
        {"exp": "HNCA", "h": 8.33, "n": 109.7, "c": 45.1, "height": 80.0},
    ]
    res = ferric_nmr.assign_backbone(seq, peaks, solver="evo-graph", seeds=1)
    assert res["solver"] == "evo-graph"
    assert len(res["assignments"]) == 3
    assert len(res["seed_scores"]) == 1

    res_std = ferric_nmr.assign_backbone(seq, peaks, solver="standard", seeds=1)
    assert res_std["solver"] == "standard"
    assert len(res_std["assignments"]) == 3


def test_fit_dosy_1d():
    b = np.linspace(1.0e8, 1.5e10, 14)
    y = 1.0 * np.exp(-b * 3.0e-10)
    res = ferric_nmr.fit_dosy_1d(b, y, max_components=2, criterion="bic", bootstrap_samples=20, seed=7)
    assert res["selected_k"] == 1
    d_est = res["best_fit"]["components"][0]["d_m2_s"]
    assert abs(d_est - 3.0e-10) / 3.0e-10 < 0.05
    assert isinstance(res["best_fit"]["fitted_curve"], np.ndarray)
    assert len(res["best_fit"]["residuals"]) == len(b)


def test_fit_1d_multiplets():
    ppm = np.linspace(4.02, 4.18, 400)
    j_ppm = 7.0 / 500.0
    lw_ppm = 1.0 / 500.0
    y = (
        1.0 / (1.0 + ((ppm - (4.10 - 0.5 * j_ppm)) / (0.5 * lw_ppm)) ** 2)
        + 1.0 / (1.0 + ((ppm - (4.10 + 0.5 * j_ppm)) / (0.5 * lw_ppm)) ** 2)
    )
    res = ferric_nmr.fit_1d_multiplets(ppm, y, 4.03, 4.17, spectrometer_mhz=500.0)
    assert res["label"] == "d"
    assert abs(res["center_ppm"] - 4.10) < 0.01
    assert abs(res["couplings"][0]["j_hz"] - 7.0) < 0.5


def test_interchange_nmrstar_roundtrip(tmp_path: Path):
    sample = {
        "sequence": ["ALA", "GLY"],
        "seq_ids": [1, 2],
        "shifts": [
            {"res_index": 0, "atom": "CA", "shift_ppm": 52.5},
            {"res_index": 1, "atom": "H", "shift_ppm": 8.33},
            {"res_index": 1, "atom": "N", "shift_ppm": 109.7},
            {"res_index": 1, "atom": "CA", "shift_ppm": 45.1},
        ],
    }
    star_path = tmp_path / "test.str"
    ferric_nmr.write_nmrstar(str(star_path), sample, header_comment="ferric-nmr test")
    parsed = ferric_nmr.read_nmrstar(str(star_path))
    assert parsed["sequence"] == ["ALA", "GLY"]
    assert parsed["seq_ids"] == [1, 2]
    assert len(parsed["shifts"]) == 4


def test_interchange_xeasy_and_nef(tmp_path: Path):
    prot_data = {
        "comments": ["# synthetic prot"],
        "entries": [
            {"atom_id": 1, "shift_ppm": 8.25, "shift_err": 0.02, "atom_name": "H", "res_seq": 2, "res_name": "ALA"},
            {"atom_id": 2, "shift_ppm": 122.4, "shift_err": 0.10, "atom_name": "N", "res_seq": 2, "res_name": "ALA"},
        ],
    }
    prot_path = tmp_path / "test.prot"
    ferric_nmr.write_xeasy_prot(str(prot_path), prot_data)
    parsed_prot = ferric_nmr.read_xeasy_prot(str(prot_path))
    assert len(parsed_prot["entries"]) == 2
    assert parsed_prot["entries"][0]["atom_name"] == "H"

    peaks_text = "\n".join([
        "# Number of dimensions 2",
        "#INAME 1 H",
        "#INAME 2 N",
        "1 8.250 122.400 1 U 1.000e+02 0.000e+00 e 0 1 2",
    ])
    parsed_peaks = ferric_nmr.read_xeasy_peaks(peaks_text)
    assert parsed_peaks["ndim"] == 2
    assert len(parsed_peaks["peaks"]) == 1

    nef_text = "\n".join([
        "data_nef_test",
        "save_nef_nmr_meta_data",
        "   _nef_nmr_meta_data.sf_category  nef_nmr_meta_data",
        "   _nef_nmr_meta_data.sf_framecode nef_nmr_meta_data",
        "   _nef_nmr_meta_data.format_name  nmr_exchange_format",
        "   _nef_nmr_meta_data.format_version 1.1",
        "   _nef_nmr_meta_data.program_name ferric",
        "   _nef_nmr_meta_data.program_version 0.23.0",
        "   _nef_nmr_meta_data.creation_date 2026-12-25T00:00:00Z",
        "   _nef_nmr_meta_data.uuid test-uuid-1234",
        "save_",
        "save_nef_molecular_system",
        "   _nef_molecular_system.sf_category nef_molecular_system",
        "   _nef_molecular_system.sf_framecode nef_molecular_system",
        "   loop_",
        "      _nef_sequence.index",
        "      _nef_sequence.chain_code",
        "      _nef_sequence.sequence_code",
        "      _nef_sequence.residue_name",
        "      _nef_sequence.linking",
        "      _nef_sequence.residue_variant",
        "      1 A 1 ALA start .",
        "      2 A 2 GLY end .",
        "   stop_",
        "save_",
    ])
    parsed_nef = ferric_nmr.read_nef(nef_text)
    assert parsed_nef["project_name"] == "test"
    assert len(parsed_nef["molecular_system"]["residues"]) == 2


def test_pick_peaks_2d_axis_and_param_validation():
    axis_h = np.linspace(10.5, 6.5, 64)
    axis_n = np.linspace(132.0, 108.0, 64)
    mat = np.zeros((64, 64), dtype=np.float32)

    # B2: uneven axis rejected
    uneven_h = axis_h.copy()
    uneven_h[20] += 0.25
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, uneven_h, axis_n)

    # B2: shuffled axis rejected
    shuffled_h = axis_h.copy()
    shuffled_h[10], shuffled_h[11] = shuffled_h[11], shuffled_h[10]
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, shuffled_h, axis_n)

    # S5: bad obs_mhz and reversed/non-finite amide_window rejected
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, obs_mhz_h=0.0)
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, obs_mhz_n=float("nan"))
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, amide_window=(10.0, 9.0))
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, amide_window=(float("nan"), 10.0))

    # S4: integer NumPy matrix accepted
    rng = np.random.default_rng(7)
    hh, nn = np.meshgrid(axis_h, axis_n)
    int_mat = np.rint(
        rng.normal(0.0, 2.0, size=(64, 64))
        + 500.0 * np.exp(-(((hh - 8.2) / 0.06) ** 2 + ((nn - 120.5) / 0.5) ** 2))
    ).astype(np.int32)
    int_peaks = ferric_nmr.pick_peaks_2d(int_mat, axis_h, axis_n, snr=5.0, method="classical")
    assert len(int_peaks) >= 1


def test_pick_peaks_2d_neural_respects_snr_and_amide_window():
    rng = np.random.default_rng(123)
    axis_h = np.linspace(10.5, 6.5, 96)
    axis_n = np.linspace(132.0, 108.0, 96)
    hh, nn = np.meshgrid(axis_h, axis_n)
    mat = rng.normal(0.0, 0.5, size=(96, 96)).astype(np.float32)
    mat += 50.0 * np.exp(-(((hh - 8.21) / 0.05) ** 2 + ((nn - 120.5) / 0.4) ** 2))

    # B3: extreme SNR suppresses neural peaks
    assert ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, snr=1e9, method="neural") == []

    # B3: amide_window filters out peaks outside [9.0, 10.0]
    win_peaks = ferric_nmr.pick_peaks_2d(
        mat, axis_h, axis_n, snr=3.0, method="neural", amide_window=(9.0, 10.0)
    )
    assert all(9.0 <= p["h"] <= 10.0 for p in win_peaks)


def test_validation_and_pathlike_support(tmp_path: Path):
    # S1 / M1: axes rounded to 4 decimals and 1,024-pt 3-decimal axes both pass
    rounded_h = np.round(np.linspace(11.0, 6.0, 86), 4)
    rounded_n = np.round(np.linspace(132.0, 108.0, 64), 4)
    ferric_nmr.pick_peaks_2d(np.zeros((64, 86), dtype=np.float32), rounded_h, rounded_n)
    rounded_1k_h = np.round(np.linspace(11.0, 6.0, 1024), 3)
    ferric_nmr.pick_peaks_2d(np.zeros((64, 1024), dtype=np.float32), rounded_1k_h, rounded_n)

    # S2: complex arrays are rejected explicitly (no silent real-part truncation)
    with pytest.raises(ValueError):
        ferric_nmr.pick_peaks_2d(
            np.zeros((32, 32), dtype=np.complex128),
            np.linspace(10.5, 6.5, 32),
            np.linspace(132.0, 108.0, 32),
        )
    with pytest.raises(ValueError):
        ferric_nmr.fit_dosy_1d(
            np.linspace(1.0e8, 1.0e10, 10),
            np.ones(10, dtype=np.complex64),
        )
    with pytest.raises(ValueError):
        ferric_nmr.fit_1d_multiplets(
            np.linspace(4.0, 4.2, 100),
            np.ones(100, dtype=np.complex128),
            4.02,
            4.18,
        )

    # B4 / M4 / S3: bad res_index (including -1), empty/dup seq_ids, whitespace names
    bad_star = {
        "sequence": ["ALA"],
        "seq_ids": [1],
        "shifts": [{"res_index": 5, "atom": "CA", "shift_ppm": 52.5}],
    }
    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(tmp_path / "bad.str", bad_star)

    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(
            tmp_path / "neg.str",
            {
                "sequence": ["ALA"],
                "seq_ids": [1],
                "shifts": [{"res_index": -1, "atom": "CA", "shift_ppm": 52.5}],
            },
        )

    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(tmp_path / "empty.str", {"sequence": [], "seq_ids": [], "shifts": []})

    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(
            tmp_path / "dup.str",
            {"sequence": ["ALA", "GLY"], "seq_ids": [1, 1], "shifts": []},
        )

    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(
            tmp_path / "ws_res.str",
            {"sequence": ["X Y"], "seq_ids": [1], "shifts": []},
        )

    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(
            tmp_path / "ws_atom.str",
            {
                "sequence": ["ALA"],
                "seq_ids": [1],
                "shifts": [{"res_index": 0, "atom": "C A", "shift_ppm": 52.5}],
            },
        )

    bad_shift_nan = {
        "sequence": ["ALA"],
        "seq_ids": [1],
        "shifts": [{"res_index": 0, "atom": "CA", "shift_ppm": float("nan")}],
    }
    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(tmp_path / "bad_nan.str", bad_shift_nan)

    # S4: pathlib.Path accepted in read/write helpers
    good_star = {
        "sequence": ["ALA"],
        "seq_ids": [1],
        "shifts": [{"res_index": 0, "atom": "CA", "shift_ppm": 52.5}],
    }
    star_path = tmp_path / "pathlike.str"
    ferric_nmr.write_nmrstar(star_path, good_star)
    parsed = ferric_nmr.read_nmrstar(star_path)
    assert parsed["sequence"] == ["ALA"]

    prot_path = tmp_path / "pathlike.prot"
    ferric_nmr.write_xeasy_prot(
        prot_path,
        {
            "entries": [
                {"atom_id": 1, "shift_ppm": 52.5, "shift_err": 0.1, "atom_name": "CA", "res_seq": 1}
            ]
        },
    )
    assert len(ferric_nmr.read_xeasy_prot(prot_path)["entries"]) == 1

    # S5: bad DOSY max_components rejected rather than silently clamped
    b = np.linspace(1.0e8, 1.0e10, 10)
    y = np.exp(-b * 3.0e-10)
    with pytest.raises(ValueError):
        ferric_nmr.fit_dosy_1d(b, y, max_components=0)
    with pytest.raises(ValueError):
        ferric_nmr.fit_dosy_1d(b, y, max_components=9)

    # S5: NaN peak shift and unknown experiment rejected
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALA", [{"exp": "HSQC", "h": float("nan"), "n": 120.0}])
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALA", [{"exp": "TOTALLYWRONG", "h": 8.2, "n": 120.0}])

    # M1: seeds=0 rejected
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "ALA", [{"exp": "HSQC", "h": 8.2, "n": 120.0}], seeds=0
        )

    # M2 (STAR-reserved/quote/comment names) and M3 (duplicate (res_index, atom))
    for bad_res in ("#ALA", "'ALA", '"ALA', ";ALA", "loop_", "stop_", "save_", "data_", "global_"):
        with pytest.raises(ValueError):
            ferric_nmr.write_nmrstar(
                tmp_path / "reserved_res.str",
                {"sequence": [bad_res], "seq_ids": [1], "shifts": []},
            )
    for bad_atom in ("#CA", "'CA", '"CA', ";CA", "loop_", "stop_"):
        with pytest.raises(ValueError):
            ferric_nmr.write_nmrstar(
                tmp_path / "reserved_atom.str",
                {
                    "sequence": ["ALA"],
                    "seq_ids": [1],
                    "shifts": [{"res_index": 0, "atom": bad_atom, "shift_ppm": 52.5}],
                },
            )
    with pytest.raises(ValueError):
        ferric_nmr.write_nmrstar(
            tmp_path / "dup_shift.str",
            {
                "sequence": ["ALA"],
                "seq_ids": [1],
                "shifts": [
                    {"res_index": 0, "atom": "CA", "shift_ppm": 52.5},
                    {"res_index": 0, "atom": "CA", "shift_ppm": 53.0},
                ],
            },
        )

    # M4: unknown peak dict key (e.g. 'intensity' instead of 'sign') raises ValueError
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "ALA",
            [{"exp": "HSQC", "h": 8.2, "n": 120.0, "intensity": 100.0}],
            seeds=1,
        )

    # S1: passing HSQC + 15N-HSQC + TROSY selects ONLY ONE winning root list (no doubling!)
    hsqc_only = [
        {"exp": "HSQC", "h": 8.25, "n": 124.2, "height": 100.0},
        {"exp": "HNCA", "h": 8.25, "n": 124.2, "c": 52.5, "height": 80.0},
        {"exp": "HSQC", "h": 8.18, "n": 122.4, "height": 100.0},
        {"exp": "HNCA", "h": 8.18, "n": 122.4, "c": 55.1, "height": 80.0},
        {"exp": "HNCA", "h": 8.18, "n": 122.4, "c": 52.5, "height": 40.0},
        {"exp": "HSQC", "h": 8.33, "n": 109.7, "height": 100.0},
        {"exp": "HNCA", "h": 8.33, "n": 109.7, "c": 45.1, "height": 80.0},
    ]
    mixed_roots = hsqc_only + [
        {"exp": "15N-HSQC", "h": 8.25, "n": 124.2, "height": 100.0},
        {"exp": "15N-HSQC", "h": 8.18, "n": 122.4, "height": 100.0},
        {"exp": "15N-HSQC", "h": 8.33, "n": 109.7, "height": 100.0},
        {"exp": "TROSY", "h": 8.30, "n": 124.8, "height": 100.0},
    ]
    res_single = ferric_nmr.assign_backbone("ALAG", hsqc_only, solver="evo-graph", seeds=1)
    res_mixed = ferric_nmr.assign_backbone("ALAG", mixed_roots, solver="evo-graph", seeds=1)
    assert res_mixed["root_experiment_used"] == "HSQC"
    assert len(res_single["assignments"]) == 3
    assert len(res_mixed["assignments"]) == 3
    assert res_mixed["position"] == res_single["position"]
    assert res_mixed["confidence"] == res_single["confidence"]

    res_std_single = ferric_nmr.assign_backbone("ALAG", hsqc_only, solver="standard", seeds=1)
    res_std_mixed = ferric_nmr.assign_backbone("ALAG", mixed_roots, solver="standard", seeds=1)
    assert res_std_mixed["root_experiment_used"] == "HSQC"
    assert len(res_std_mixed["assignments"]) == 3
    assert res_std_mixed["position"] == res_std_single["position"]
    assert res_std_mixed["confidence"] == res_std_single["confidence"]

    # Alias-only root list still works and chooses the highest-priority label (15N-HSQC over TROSY)
    res_alias = ferric_nmr.assign_backbone(
        "ALAG",
        [
            {"exp": "15N-HSQC", "h": 8.25, "n": 124.2},
            {"exp": "TROSY", "h": 8.18, "n": 122.4},
        ],
        solver="evo-graph",
        seeds=1,
    )
    assert res_alias["root_experiment_used"] == "15NHSQC"
    assert len(res_alias["assignments"]) == 1
    assert abs(res_alias["assignments"][0]["h"] - 8.25) < 1e-6

    # R2 H1: highest peak count wins regardless of input order, with UserWarning + result["warnings"]
    for label_small, label_big, expected_used in [
        ("15N-TROSY", "TROSY", "TROSY"),
        ("N15-HSQC", "15N-HSQC", "15NHSQC"),
        ("HSQC", "15N-HSQC", "15NHSQC"),
    ]:
        small = [
            {"exp": label_small, "h": 7.4 + 0.05 * i, "n": 114.0 + i, "height": 100.0}
            for i in range(3)
        ]
        big = [
            {"exp": label_big, "h": 7.8 + 0.02 * i, "n": 118.0 + 0.25 * i, "height": 100.0}
            for i in range(20)
        ]
        seq20 = "MQIFVKTLTGKTITLEVEPS"
        for ordered in (small + big, big + small):
            with pytest.warns(UserWarning, match="dropped duplicate/secondary root"):
                res_w = ferric_nmr.assign_backbone(seq20, ordered, solver="evo-graph", seeds=1)
            assert res_w["root_experiment_used"] == expected_used
            assert len(res_w["assignments"]) == 20
            assert len(res_w["warnings"]) >= 1
            assert any("20 peaks" in w and "3 peaks" in w for w in res_w["warnings"])

    # R3 H1: 3D-support-first root selection in Python assign_backbone
    # (a) 20 HSQC + 21 offset TROSY (+0.08 H / -0.8 N), 3D in HSQC frame -> HSQC wins
    seq21 = "MQIFVKTLTGKTITLEVEPSA"
    p_hsqc_frame = []
    for i in range(21):
        h = 6.5 + i * 0.08
        n = 108.0 + (i % 10) * 1.8
        if i < 20:
            p_hsqc_frame.append({"exp": "HSQC", "h": h, "n": n, "height": 100.0})
            p_hsqc_frame.append({"exp": "HNCA", "h": h, "n": n, "c": 54.0 + (i % 5), "height": 80.0})
        p_hsqc_frame.append({"exp": "TROSY", "h": h + 0.08, "n": n - 0.8, "height": 100.0})
    with pytest.warns(UserWarning, match="3D-supported"):
        res_hf = ferric_nmr.assign_backbone(seq21, p_hsqc_frame, solver="evo-graph", seeds=1)
    assert res_hf["root_experiment_used"] == "HSQC"
    assert len(res_hf["assignments"]) == 20

    # (b) 21 HSQC + 21 offset TROSY, 3D in TROSY frame -> TROSY wins
    p_trosy_frame = []
    for i in range(21):
        h = 6.5 + i * 0.08
        n = 108.0 + (i % 10) * 1.8
        p_trosy_frame.append({"exp": "HSQC", "h": h, "n": n, "height": 100.0})
        p_trosy_frame.append({"exp": "TROSY", "h": h + 0.08, "n": n - 0.8, "height": 100.0})
        p_trosy_frame.append({"exp": "HNCA", "h": h + 0.08, "n": n - 0.8, "c": 54.0 + (i % 5), "height": 80.0})
    with pytest.warns(UserWarning, match="3D-supported"):
        res_tf = ferric_nmr.assign_backbone(seq21, p_trosy_frame, solver="evo-graph", seeds=1)
    assert res_tf["root_experiment_used"] == "TROSY"
    assert len(res_tf["assignments"]) == 21

    # (c) Clean HSQC (20) vs noisy 15N-HSQC (25) with same 20 supported roots -> clean HSQC wins
    p_clean = []
    for i in range(20):
        h = 6.5 + i * 0.08
        n = 108.0 + (i % 10) * 1.8
        p_clean.append({"exp": "HSQC", "h": h, "n": n, "height": 100.0})
        p_clean.append({"exp": "15N-HSQC", "h": h, "n": n, "height": 100.0})
        p_clean.append({"exp": "HNCA", "h": h, "n": n, "c": 54.0 + (i % 5), "height": 80.0})
    for i in range(5):
        p_clean.append({"exp": "15N-HSQC", "h": 9.8 + i * 0.05, "n": 132.0, "height": 100.0})
    with pytest.warns(UserWarning, match="3D-supported"):
        res_cl = ferric_nmr.assign_backbone(seq21, p_clean, solver="evo-graph", seeds=1)
    assert res_cl["root_experiment_used"] == "HSQC"
    assert len(res_cl["assignments"]) == 20

    # M3: both standard and evo-graph reject HNCA-only inputs missing HSQC roots
    for slv in ("evo-graph", "standard"):
        with pytest.raises(ValueError):
            ferric_nmr.assign_backbone(
                "ALA",
                [{"exp": "HNCA", "h": 8.25, "n": 124.2, "c": 52.5}],
                solver=slv,
                seeds=1,
            )


def test_gil_released_during_dosy_fit():
    import threading
    import time

    # Large workload (>= 100 ms total wall time) so the ticker measurement is deterministic
    # across both fast and slow CI runners.
    b = np.linspace(1.0e8, 2.0e10, 4000)
    y = 1.0 * np.exp(-b * 2.5e-10) + 0.5 * np.exp(-b * 9.0e-10)

    def count_ticks(fn):
        ticks = 0
        stop = threading.Event()

        def ticker():
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                time.sleep(0.005)

        t = threading.Thread(target=ticker)
        t.start()
        t0 = time.perf_counter()
        try:
            fn()
        finally:
            elapsed = time.perf_counter() - t0
            stop.set()
            t.join()
        return ticks, elapsed

    def workload():
        t_end = time.perf_counter() + 0.15
        while True:
            ferric_nmr.fit_dosy_1d(b, y, max_components=3, bootstrap_samples=40, seed=42)
            if time.perf_counter() >= t_end:
                break

    fit_ticks, fit_elapsed = count_ticks(workload)
    base_ticks, _ = count_ticks(lambda: time.sleep(fit_elapsed))
    assert base_ticks >= 10
    assert fit_ticks >= max(5, int(0.25 * base_ticks))


def _write_bruker_1d_fixture(fid_dir: Path, n_cplx: int = 256, sw_hz: float = 5000.0):
    fid_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_cplx, dtype=np.float64) / sw_hz
    sig = np.exp(1j * 2.0 * np.pi * 600.0 * t) * np.exp(-t * 25.0)
    interleaved = np.empty(n_cplx * 2, dtype="<i4")
    interleaved[0::2] = np.rint(sig.real * 1_000_000.0).astype("<i4")
    interleaved[1::2] = np.rint(sig.imag * 1_000_000.0).astype("<i4")
    (fid_dir / "fid").write_bytes(interleaved.tobytes())
    (fid_dir / "acqus").write_text(
        "\n".join([
            "##TITLE= Synthetic 1D FID",
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n_cplx * 2}",
            f"##$SW_h= {sw_hz}",
            "##$SFO1= 500.0025",
            "##$BF1= 500.0",
            "##$O1= 2500.0",
            "##$GRPDLY= 0.0",
            "##$AQ_mod= 3",
            "##$PULPROG= <zg30>",
            "##END=",
        ])
    )


def _write_bruker_2d_fixture(fid_dir: Path, n0: int = 128, n1_cplx: int = 16):
    fid_dir.mkdir(parents=True, exist_ok=True)
    t0 = np.arange(n0, dtype=np.float64) / 4000.0
    t1 = np.arange(n1_cplx, dtype=np.float64) / 1500.0
    rows = []
    for k1 in range(n1_cplx):
        c1 = np.cos(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        s1 = np.sin(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        base = np.exp(-1j * 2.0 * np.pi * 400.0 * t0) * np.exp(-t0 * 25.0)
        for ch in (c1 * base, s1 * base):
            row = np.empty(n0 * 2, dtype="<i4")
            row[0::2] = np.rint(ch.real * 100_000.0).astype("<i4")
            row[1::2] = np.rint(ch.imag * 100_000.0).astype("<i4")
            rows.append(row)
    (fid_dir / "ser").write_bytes(np.concatenate(rows).tobytes())
    (fid_dir / "acqus").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n0 * 2}",
            "##$SW_h= 4000.0",
            "##$SFO1= 600.00492",
            "##$BF1= 600.0",
            "##$O1= 4920.0",
            "##$GRPDLY= 0.0",
            "##$AQ_mod= 3",
            "##$PULPROG= <hsqcfpf3gpphwg>",
            "##END=",
        ])
    )
    (fid_dir / "acqu2s").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n1_cplx * 2}",
            "##$SW_h= 1500.0",
            "##$SFO1= 60.807296",
            "##$BF1= 60.8",
            "##$O1= 7296.0",
            "##$FnMODE= 4",
            "##END=",
        ])
    )


def _write_nmrpipe_2d(path: Path, ny: int = 16, nx: int = 32):
    hdr = np.zeros(512, dtype="<f4")
    hdr[0] = 0.0  # FDMAGIC
    hdr[2] = 2.3456789  # FDFLTORDER
    hdr[9] = 2.0  # FDDIMCOUNT
    hdr[24] = 2.0  # FDDIMORDER1 (X)
    hdr[25] = 1.0  # FDDIMORDER2 (Y)
    hdr[99] = float(nx)  # FDSIZE
    hdr[219] = float(ny)  # FDSPECNUM
    hdr[220] = 1.0  # FDQUADFLAG (real)
    hdr[221] = 0.0  # FDTRANSPOSED
    hdr[100] = 2400.0  # FDF2SW
    hdr[119] = 600.0  # FDF2OBS
    hdr[101] = 3600.0  # FDF2ORIG (6.0 ppm)
    hdr[229] = 1500.0  # FDF1SW
    hdr[218] = 60.8  # FDF1OBS
    hdr[249] = 6566.4  # FDF1ORIG (108.0 ppm)
    data = np.zeros((ny, nx), dtype="<f4")
    data[ny // 2, nx // 2] = 42.0
    path.write_bytes(hdr.tobytes() + data.tobytes())


def _write_nmrpipe_3d(path: Path, nz: int = 8, ny: int = 12, nx: int = 16):
    hdr = np.zeros(512, dtype="<f4")
    hdr[0] = 0.0
    hdr[2] = 2.3456789
    hdr[9] = 3.0  # FDDIMCOUNT
    hdr[24] = 2.0
    hdr[25] = 1.0
    hdr[26] = 3.0
    hdr[99] = float(nx)
    hdr[219] = float(ny)
    hdr[15] = float(nz)  # FDF3SIZE
    hdr[220] = 1.0
    hdr[100] = 2400.0
    hdr[119] = 600.0
    hdr[101] = 3600.0
    hdr[229] = 1500.0
    hdr[218] = 60.8
    hdr[249] = 6566.4
    hdr[11] = 1800.0  # FDF3SW
    hdr[10] = 150.9  # FDF3OBS
    hdr[12] = 25653.0  # FDF3ORIG
    data = np.zeros((nz, ny, nx), dtype="<f4")
    data[2, 3, 4] = 17.5
    path.write_bytes(hdr.tobytes() + data.tobytes())


def test_read_and_process_fid_1d_2d_3d(tmp_path: Path):
    # 1D Bruker FID directory
    d1 = tmp_path / "fid1d"
    _write_bruker_1d_fixture(d1)
    raw1 = ferric_nmr.read_fid(d1)
    assert raw1["ndim"] == 1
    assert raw1["vendor"] == "Bruker"
    assert raw1["data"].ndim == 1
    assert raw1["data"].dtype == np.complex128
    assert raw1["axes"][0]["sw_hz"] == 5000.0

    p1_dir = ferric_nmr.process_fid_1d(d1, zerofill=512, auto_phase=True, baseline=True)
    assert p1_dir["ppm"].shape == p1_dir["intensity"].shape
    assert np.all(np.isfinite(p1_dir["intensity"]))

    # 1D raw complex NumPy array
    t = np.arange(512, dtype=np.float64) / 5000.0
    arr1 = np.exp(1j * 2.0 * np.pi * 500.0 * t) * np.exp(-t * 20.0)
    p1_arr = ferric_nmr.process_fid_1d(arr1, sw_hz=5000.0, obs_mhz=500.0, carrier_ppm=5.0, zerofill=1024)
    assert p1_arr["ppm"].shape == (1024,)
    assert np.all(np.isfinite(p1_arr["intensity"]))

    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(arr1, sw_hz=-10.0, obs_mhz=500.0, carrier_ppm=5.0)
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(arr1, sw_hz=5000.0, obs_mhz=0.0, carrier_ppm=5.0)

    # 2D Bruker FID directory
    d2 = tmp_path / "fid2d"
    _write_bruker_2d_fixture(d2)
    raw2 = ferric_nmr.read_fid(d2)
    assert raw2["ndim"] == 2
    assert raw2["data"].shape == (32, 128)
    p2_dir = ferric_nmr.process_fid_2d(d2)
    assert p2_dir["data"].ndim == 2
    assert p2_dir["axis_h"].shape[0] == p2_dir["data"].shape[1]
    assert p2_dir["axis_n"].shape[0] == p2_dir["data"].shape[0]
    assert np.all(np.isfinite(p2_dir["data"]))

    # 2D raw complex hypercomplex array
    arr2 = raw2["data"].copy()
    p2_arr = ferric_nmr.process_fid_2d(
        arr2,
        axes=[
            {"label": "1H", "sw_hz": 4000.0, "obs_mhz": 600.0, "carrier_ppm": 8.2, "quadrature": "dqd"},
            {"label": "15N", "sw_hz": 1500.0, "obs_mhz": 60.8, "carrier_ppm": 120.0, "quadrature": "states"},
        ],
    )
    assert p2_arr["data"].ndim == 2
    assert np.all(np.isfinite(p2_arr["data"]))

    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(d2, nus_method="bogus")
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(d2, nus_method="fidnet")

    # 3D raw complex hypercomplex array
    rng = np.random.default_rng(7)
    arr3 = (rng.normal(0.0, 0.01, (8, 8, 16)) + 1j * rng.normal(0.0, 0.01, (8, 8, 16))).astype(np.complex128)
    arr3[0, 0, 0] = 10.0 + 0.0j
    p3 = ferric_nmr.process_fid_3d(
        arr3,
        exp_hint="HNCO",
        axes=[
            {"label": "1H", "sw_hz": 4000.0, "obs_mhz": 600.0, "carrier_ppm": 8.2, "quadrature": "dqd"},
            {"label": "15N", "sw_hz": 1500.0, "obs_mhz": 60.8, "carrier_ppm": 120.0, "quadrature": "states"},
            {"label": "13C", "sw_hz": 1800.0, "obs_mhz": 150.9, "carrier_ppm": 173.0, "quadrature": "states"},
        ],
    )
    assert p3["experiment"] == "HNCO"
    assert p3["data"].ndim == 3
    assert p3["axis_h"].shape[0] == p3["data"].shape[2]
    assert p3["axis_n"].shape[0] == p3["data"].shape[1]
    assert p3["axis_c"].shape[0] == p3["data"].shape[0]

    # Processed 2D / 3D NMRPipe readers
    ft2 = tmp_path / "test.ft2"
    _write_nmrpipe_2d(ft2)
    s2 = ferric_nmr.read_spectrum_2d(ft2)
    assert s2["data"].shape == (16, 32)
    assert s2["data"][8, 16] == 42.0

    ft3 = tmp_path / "test.ft3"
    _write_nmrpipe_3d(ft3)
    s3 = ferric_nmr.read_spectrum_3d(ft3, exp="HNCO")
    assert s3["data"].shape == (8, 12, 16)
    assert s3["data"][2, 3, 4] == 17.5
    assert s3["experiment"] == "HNCO"


def test_assign_backbone_idp_joint_and_seq_id_gaps():
    # CON-only dataset works without HSQC under solver="idp-joint"
    con_peaks = [
        {"exp": "CON", "c": 177.8, "n": 122.6, "height": 100.0},
        {"exp": "CON", "c": 177.5, "n": 109.7, "height": 100.0},
        {"exp": "CANCO", "c_prev": 177.8, "n": 122.6, "ca": 55.1, "height": 80.0},
        {"exp": "CANCO", "c_prev": 177.8, "n": 122.6, "ca": 52.5, "height": 60.0},
    ]
    res_con = ferric_nmr.assign_backbone(
        "MALG", con_peaks, solver="idp-joint", seeds=1, runs=8, steps=300
    )
    assert res_con["solver"] == "idp-joint"
    assert res_con["root_experiment_used"] is None
    assert "qc_verdict" in res_con
    assert "fitted_offsets" in res_con

    # Gapped seq_ids (1..=6, 30..=35) with an impossible C'(6) -> N(30) CON bridge:
    # the gap must prevent claiming residue 30 is covalently linked to residue 6.
    seq = "MKTLTG" + "AGVSDE"
    gapped_ids = [1, 2, 3, 4, 5, 6, 30, 31, 32, 33, 34, 35]
    gap_peaks = [
        {"exp": "HSQC", "h": 8.15, "n": 122.0, "height": 100.0},
        {"exp": "HNCO", "h": 8.15, "n": 122.0, "c": 174.0, "height": 90.0},
        {"exp": "CON", "c": 174.0, "n": 122.0, "height": 90.0},
        {"exp": "CON", "c": 173.95, "n": 124.5, "height": 90.0},
    ]
    res_gap = ferric_nmr.assign_backbone(
        seq,
        gap_peaks,
        solver="idp-joint",
        seq_ids=gapped_ids,
        seeds=1,
        runs=8,
        steps=300,
    )
    assert res_gap["seq_ids"] == gapped_ids
    assert res_gap["root_experiment_used"] == "HSQC"
    assert len(res_gap["residue_assignments"]) == len(seq)

    # Strict seq_ids validation
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALA", gap_peaks, solver="idp-joint", seq_ids=[1, 2])
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALAG", gap_peaks, solver="idp-joint", seq_ids=[1, 3, 2, 4])
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALAG", gap_peaks, solver="idp-joint", seq_ids=[1, 2, 2, 4])

    # M5: idp-joint-only args rejected on evo-graph/standard
    for bad_kw in ({"temp_k": 300.0}, {"ph": 7.0}, {"auto_reference": False}, {"runs": 8}, {"steps": 300}):
        with pytest.raises(ValueError):
            ferric_nmr.assign_backbone(
                "ALA", [{"exp": "HSQC", "h": 8.2, "n": 120.0}], solver="evo-graph", **bad_kw
            )

    # M6: CANCO with only one carbon shift rejected
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "MALG",
            [{"exp": "CANCO", "c": 177.8, "n": 122.6}],
            solver="idp-joint",
            seeds=1,
            runs=4,
            steps=200,
        )

    # M7: C13DetectedExp::from_name aliases (CANCO3D, HCON, HCACO) accepted
    res_alias_c13 = ferric_nmr.assign_backbone(
        "MALG",
        [
            {"exp": "HCON", "c": 177.8, "n": 122.6, "height": 100.0},
            {"exp": "HCACO", "c": 177.8, "ca": 52.5, "height": 80.0},
            {"exp": "CANCO3D", "c_prev": 177.8, "n": 122.6, "ca": 55.1, "height": 80.0},
        ],
        solver="idp-joint",
        seeds=1,
        runs=4,
        steps=200,
    )
    assert res_alias_c13["solver"] == "idp-joint"

    # M9: bogus residue names in cas_spectra rejected
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "MALG",
            [{"exp": "CON", "c": 177.8, "n": 122.6}],
            solver="idp-joint",
            cas_spectra=[
                {
                    "name": "bad",
                    "mode": "cacon",
                    "residues": ["BOGUS"],
                    "peaks": [{"c_prev": 177.8, "n": 122.6}],
                }
            ],
        )


def test_r5_group_delay_nus_recipe_and_validation(tmp_path: Path):
    # S1: 1D Bruker FID with non-zero GRPDLY (71.6) — dir and array+axes MUST match exactly
    n_cplx = 256
    sw_hz = 5000.0
    grpdly = 71.6
    d1 = tmp_path / "fid1d_gd"
    d1.mkdir()
    t = np.arange(n_cplx, dtype=np.float64) / sw_hz
    # Shift FID causally by group_delay points to emulate Bruker digital filter
    sig = np.exp(1j * 2.0 * np.pi * 600.0 * (t - grpdly / sw_hz)) * np.exp(-np.abs(t - grpdly / sw_hz) * 25.0)
    inter = np.empty(n_cplx * 2, dtype="<i4")
    inter[0::2] = np.rint(sig.real * 1_000_000.0).astype("<i4")
    inter[1::2] = np.rint(sig.imag * 1_000_000.0).astype("<i4")
    (d1 / "fid").write_bytes(inter.tobytes())
    (d1 / "acqus").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n_cplx * 2}",
            f"##$SW_h= {sw_hz}",
            "##$SFO1= 500.0025",
            "##$BF1= 500.0",
            "##$O1= 2500.0",
            f"##$GRPDLY= {grpdly}",
            "##$AQ_mod= 3",
            "##$PULPROG= <zg30>",
            "##END=",
        ])
    )
    raw1 = ferric_nmr.read_fid(d1)
    assert abs(raw1["axes"][0]["group_delay"] - grpdly) < 1e-6
    p1_dir = ferric_nmr.process_fid_1d(d1)
    p1_arr = ferric_nmr.process_fid_1d(raw1["data"], axes=raw1["axes"])
    assert np.allclose(p1_dir["intensity"], p1_arr["intensity"], atol=1e-6)
    assert np.allclose(p1_dir["ppm"], p1_arr["ppm"], atol=1e-9)

    # S3: 1D recipe round-trip preserves explicit phase & baseline=False
    r1 = ferric_nmr.process_fid_1d(raw1["data"], axes=raw1["axes"], ph0_deg=40.0, ph1_deg=10.0, baseline=False)
    r2 = ferric_nmr.process_fid_1d(raw1["data"], axes=raw1["axes"], recipe=r1["recipe"])
    assert np.allclose(r1["intensity"], r2["intensity"], atol=1e-6)
    assert abs(r2["metadata"]["p0_deg"] - 40.0) < 1e-6
    assert abs(r2["metadata"]["p1_deg"] - 10.0) < 1e-6

    # M2: absurd zerofill raises ValueError instead of aborting process
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(raw1["data"], axes=raw1["axes"], zerofill=2**45)

    # M3: NaN/Inf rejected in FID arrays
    bad1 = raw1["data"].copy()
    bad1[5] = np.nan + 0j
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(bad1, axes=raw1["axes"])

    # M4: axis args rejected alongside a directory path; unknown axis key rejected
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(d1, sw_hz=5000.0)
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(
            raw1["data"],
            axes=[{"sw_hz": 5000.0, "obs_mhz": 500.0, "carrier_ppm": 5.0, "bogus_key": 1}],
        )

    # S2: 2D NUS fixture — directory and array+axes+nus_schedule MUST match exactly
    d2_nus = tmp_path / "fid2d_nus"
    d2_nus.mkdir()
    n0, n1_full = 128, 16
    sampled = [0, 1, 2, 3, 5, 7, 9, 12]
    t0 = np.arange(n0, dtype=np.float64) / 4000.0
    t1 = np.arange(n1_full, dtype=np.float64) / 1500.0
    rows = []
    for k1 in sampled:
        c1 = np.cos(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        s1 = np.sin(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        base = np.exp(-1j * 2.0 * np.pi * 400.0 * t0) * np.exp(-t0 * 25.0)
        for ch in (c1 * base, s1 * base):
            row = np.empty(n0 * 2, dtype="<i4")
            row[0::2] = np.rint(ch.real * 100_000.0).astype("<i4")
            row[1::2] = np.rint(ch.imag * 100_000.0).astype("<i4")
            rows.append(row)
    (d2_nus / "ser").write_bytes(np.concatenate(rows).tobytes())
    (d2_nus / "nuslist").write_text("\n".join(str(k) for k in sampled) + "\n")
    (d2_nus / "acqus").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n0 * 2}",
            "##$SW_h= 4000.0",
            "##$SFO1= 600.00492",
            "##$BF1= 600.0",
            "##$O1= 4920.0",
            "##$GRPDLY= 0.0",
            "##$AQ_mod= 3",
            "##$FnTYPE= 2",
            "##$PULPROG= <hsqcfpf3gpphwg>",
            "##END=",
        ])
    )
    (d2_nus / "acqu2s").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n1_full * 2}",
            f"##$NusTD= {n1_full * 2}",
            "##$SW_h= 1500.0",
            "##$SFO1= 60.807296",
            "##$BF1= 60.8",
            "##$O1= 7296.0",
            "##$FnMODE= 4",
            "##END=",
        ])
    )
    raw2n = ferric_nmr.read_fid(d2_nus)
    assert raw2n["nus_schedule"] is not None
    p2n_dir = ferric_nmr.process_fid_2d(d2_nus)
    p2n_arr = ferric_nmr.process_fid_2d(
        raw2n["data"],
        axes=raw2n["axes"],
        nus_schedule=raw2n["nus_schedule"],
        recipe=p2n_dir["recipe"],
    )
    assert p2n_arr["metadata"]["is_nus"] is True
    assert np.allclose(p2n_dir["data"], p2n_arr["data"], atol=1e-5)

    # NUS recipe without nus_schedule (neither explicit nor carried in axes) MUST raise ValueError
    axes_no_nus = [{k: v for k, v in ax.items() if k != "nus_schedule"} for ax in raw2n["axes"]]
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(raw2n["data"], axes=axes_no_nus, recipe=p2n_dir["recipe"])

    # M10: dimensionality check & missing 3D exp label
    ft2 = tmp_path / "dim_check.ft2"
    _write_nmrpipe_2d(ft2)
    with pytest.raises(ValueError):
        ferric_nmr.read_spectrum_3d(ft2, exp="HNCO")
    ft3_amb = tmp_path / "unknown_cube.ft3"
    _write_nmrpipe_3d(ft3_amb)
    with pytest.raises(ValueError):
        ferric_nmr.read_spectrum_2d(ft3_amb)
    with pytest.raises(ValueError):
        ferric_nmr.read_spectrum_3d(ft3_amb)


def _write_varian_2d_fixture(fid_dir: Path, n0_cplx: int = 64, n1_cplx: int = 16):
    """Create a minimal synthetic Varian 2D FID with non-zero rp/lp stored phases."""
    import struct

    fid_dir.mkdir(parents=True, exist_ok=True)
    t0 = np.arange(n0_cplx, dtype=np.float64) / 4000.0
    t1 = np.arange(n1_cplx, dtype=np.float64) / 1500.0

    # Big-endian Varian datafilehead (32 bytes) + 2*n1_cplx blocks each with 28-byte header + float32 cplx trace
    nblocks = n1_cplx * 2
    ntraces = 1
    np_words = n0_cplx * 2
    ebytes = 4
    tbytes = np_words * ebytes
    bbytes = 28 + tbytes
    # S_DATA (0x01) | S_FLOAT (0x08) | S_COMPLEX (0x10)
    status = 0x01 | 0x08 | 0x10
    buf = bytearray()
    buf += struct.pack(">iiiiiiHHI", nblocks, ntraces, np_words, ebytes, tbytes, bbytes, 0, status, 1)
    for k1 in range(n1_cplx):
        c1 = np.cos(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        s1 = np.sin(2.0 * np.pi * 150.0 * t1[k1]) * np.exp(-t1[k1] * 20.0)
        base = np.exp(-1j * 2.0 * np.pi * 300.0 * t0) * np.exp(-t0 * 25.0)
        for idx_ch, ch in enumerate((c1 * base, s1 * base)):
            blk_idx = k1 * 2 + idx_ch + 1
            buf += struct.pack(">HHHHiffff", 0, status, blk_idx, 1, 1, 0.0, 0.0, 0.0, 0.0)
            arr = np.empty(np_words, dtype=">f4")
            arr[0::2] = ch.real.astype(">f4")
            arr[1::2] = ch.imag.astype(">f4")
            buf += arr.tobytes()
    (fid_dir / "fid").write_bytes(bytes(buf))

    def param(name, val, subtype=1, kind="real"):
        if kind == "str":
            return f"{name} {subtype} 1 1 0 0 0 0 1 0 0\n1 \"{val}\"\n0\n"
        return f"{name} {subtype} 1 1 0 0 0 0 1 0 0\n1 {val}\n0\n"

    procpar = (
        param("np", np_words)
        + param("ni", n1_cplx)
        + param("sw", 4000.0)
        + param("sw1", 1500.0)
        + param("sfrq", 600.0)
        + param("dfrq2", 60.8)
        + param("reffrq", 599.99508)
        + param("reffrq1", 60.792704)
        + param("rfl", 0.0)
        + param("rfp", 0.0)
        + param("rfl1", 0.0)
        + param("rfp1", 0.0)
        + param("phase", 1)
        + param("rp", 137.5)
        + param("lp", -42.0)
        + param("rp1", 95.0)
        + param("lp1", 30.0)
        + param("seqfil", "gNhsqc", kind="str")
        + param("tn", "H1", kind="str")
        + param("dn2", "N15", kind="str")
    )
    (fid_dir / "procpar").write_text(procpar)


def test_r7_varian_vendor_si_caps_infer_and_cas(tmp_path: Path):
    # S1: Varian 2D FID with non-zero rp/lp — directory and array+axes MUST match exactly
    vdir = tmp_path / "varian_2d"
    _write_varian_2d_fixture(vdir)
    vraw = ferric_nmr.read_fid(vdir)
    assert vraw["vendor"] == "Varian"
    assert vraw["axes"][0]["vendor"] == "Varian"
    assert vraw["axes"][1]["vendor"] == "Varian"
    vp_dir = ferric_nmr.process_fid_2d(vdir)
    vp_arr = ferric_nmr.process_fid_2d(vraw["data"], axes=vraw["axes"])
    assert vp_arr["metadata"]["vendor"] == "Varian"
    assert vp_dir["data"].shape == vp_arr["data"].shape
    assert np.allclose(vp_dir["data"], vp_arr["data"], atol=1e-5)

    # S1: inconsistent vendor across axes rejected
    bad_axes = [dict(vraw["axes"][0]), dict(vraw["axes"][1])]
    bad_axes[1]["vendor"] = "Bruker"
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(vraw["data"], axes=bad_axes)

    # M2 (v0.24.1): contradicting vendor= kwarg vs axes[idx]['vendor'] raises ValueError
    with pytest.raises(ValueError, match="contradicts"):
        ferric_nmr.process_fid_2d(vraw["data"], axes=vraw["axes"], vendor="Bruker")
    arr1_m = np.ones(64, dtype=np.complex128)
    with pytest.raises(ValueError, match="contradicts"):
        ferric_nmr.process_fid_1d(
            arr1_m,
            axes=[
                {
                    "vendor": "Varian",
                    "sw_hz": 5000.0,
                    "obs_mhz": 500.0,
                    "carrier_ppm": 5.0,
                }
            ],
            vendor="Bruker",
        )

    # M1 (v0.24.1): omitted vendor with stored_proc phases (p0_deg/p1_deg) raises ValueError
    axes_no_vendor_p0 = [
        {k: v for k, v in vraw["axes"][0].items() if k != "vendor"},
        {k: v for k, v in vraw["axes"][1].items() if k != "vendor"},
    ]
    axes_no_vendor_p0[0]["stored_proc"] = {
        **axes_no_vendor_p0[0]["stored_proc"],
        "p0_deg": 15.0,
    }
    with pytest.raises(ValueError, match="vendor-dependent"):
        ferric_nmr.process_fid_2d(vraw["data"], axes=axes_no_vendor_p0)
    # Explicit vendor= or axes[*]['vendor'] succeeds
    ok_v = ferric_nmr.process_fid_2d(vraw["data"], axes=axes_no_vendor_p0, vendor="Varian")
    assert ok_v["metadata"]["vendor"] == "Varian"
    ok_b = ferric_nmr.process_fid_2d(vraw["data"], axes=axes_no_vendor_p0, vendor="Bruker")
    assert ok_b["metadata"]["vendor"] == "Bruker"
    # L4 (v0.24.1): exact 0.0/0.0 stored phases do NOT depend on vendor and succeed without vendor
    ok_zero = ferric_nmr.process_fid_1d(
        arr1_m,
        axes=[
            {
                "sw_hz": 5000.0,
                "obs_mhz": 500.0,
                "carrier_ppm": 5.0,
                "stored_proc": {"p0_deg": 0.0, "p1_deg": 0.0, "reverse": False},
            }
        ],
    )
    assert ok_zero["intensity"].shape[0] >= 64
    # 1D omitted vendor with non-zero p1_deg still fails closed
    with pytest.raises(ValueError, match="vendor-dependent"):
        ferric_nmr.process_fid_1d(
            arr1_m,
            axes=[
                {
                    "sw_hz": 5000.0,
                    "obs_mhz": 500.0,
                    "carrier_ppm": 5.0,
                    "stored_proc": {"p1_deg": 5.0, "reverse": False},
                }
            ],
        )

    # M2: process_fid_1d rejects sw_hz/obs_mhz/carrier_ppm together with axes
    arr1 = np.ones(64, dtype=np.complex128)
    ax1 = [{"sw_hz": 5000.0, "obs_mhz": 500.0, "carrier_ppm": 5.0}]
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(arr1, axes=ax1, sw_hz=5000.0)
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(arr1, axes=ax1, obs_mhz=500.0)
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_1d(arr1, axes=ax1, carrier_ppm=5.0)

    # S3: integer overflow attempts (si = 2**40) rejected cleanly across axes, stored_proc, and recipe
    arr2 = np.zeros((8, 16), dtype=np.complex128)
    base_ax2 = [
        {"label": "1H", "sw_hz": 4000.0, "obs_mhz": 600.0, "carrier_ppm": 8.2},
        {"label": "15N", "sw_hz": 1500.0, "obs_mhz": 60.8, "carrier_ppm": 120.0},
    ]
    huge = 2**40
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(
            arr2,
            axes=[{**base_ax2[0], "si": huge}, {**base_ax2[1], "si": huge}],
        )
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(
            arr2,
            axes=[
                {**base_ax2[0], "stored_proc": {"si": huge, "reverse": False}},
                {**base_ax2[1], "stored_proc": {"si": huge, "reverse": False}},
            ],
        )
    ok_rec2 = ferric_nmr.process_fid_2d(arr2, axes=base_ax2)["recipe"]
    ok_rec2["dims"][0]["si"] = huge
    ok_rec2["dims"][1]["si"] = huge
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_2d(arr2, axes=base_ax2, recipe=ok_rec2)

    arr3 = np.zeros((8, 8, 16), dtype=np.complex128)
    base_ax3 = base_ax2 + [
        {"label": "13C", "sw_hz": 1800.0, "obs_mhz": 150.9, "carrier_ppm": 173.0}
    ]
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_3d(
            arr3,
            axes=[
                {**base_ax3[0], "si": huge},
                {**base_ax3[1], "si": huge},
                {**base_ax3[2], "si": huge},
            ],
        )
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_3d(
            arr3,
            axes=[
                {**base_ax3[0], "stored_proc": {"si": huge, "reverse": False}},
                base_ax3[1],
                base_ax3[2],
            ],
        )
    ok_rec3 = ferric_nmr.process_fid_3d(arr3, axes=base_ax3, exp_hint="HNCO")["recipe"]
    ok_rec3["dims"][0]["si"] = huge
    ok_rec3["dims"][1]["si"] = huge
    ok_rec3["dims"][2]["si"] = huge
    with pytest.raises(ValueError):
        ferric_nmr.process_fid_3d(arr3, axes=base_ax3, exp_hint="HNCO", recipe=ok_rec3)

    # S2: (b) zerofill=(8192, 256, 128) is within caps and accepted by validation
    wide_ax3 = [
        {"label": "1H", "sw_hz": 60000.0, "obs_mhz": 600.0, "carrier_ppm": 8.2},
        base_ax3[1],
        base_ax3[2],
    ]
    zf_ok = ferric_nmr.process_fid_3d(
        arr3, axes=wide_ax3, exp_hint="HNCO", zerofill=(8192, 256, 128)
    )
    assert zf_ok["data"].shape[0] == 128
    assert zf_ok["data"].shape[1] == 256

    # S2: (a) 3D directory whose default grid is 2048 x 512 x 512 is NOT refused
    d3_big = tmp_path / "fid3d_2048x512x512"
    (d3_big / "pdata" / "1").mkdir(parents=True)
    n0, n1_c, n2_c = 128, 2, 2
    ser_big = np.zeros(n2_c * 2 * n1_c * 2 * n0 * 2, dtype="<i4")
    (d3_big / "ser").write_bytes(ser_big.tobytes())
    (d3_big / "acqus").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n0 * 2}",
            "##$SW_h= 60000.0",
            "##$SFO1= 600.00492",
            "##$BF1= 600.0",
            "##$O1= 4920.0",
            "##$GRPDLY= 0.0",
            "##$AQ_mod= 3",
            "##$PULPROG= <hncogp3d>",
            "##END=",
        ])
    )
    (d3_big / "acqu2s").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n1_c * 2}",
            "##$SW_h= 1500.0",
            "##$SFO1= 60.807296",
            "##$BF1= 60.8",
            "##$O1= 7296.0",
            "##$FnMODE= 4",
            "##END=",
        ])
    )
    (d3_big / "acqu3s").write_text(
        "\n".join([
            "##$BYTORDA= 0",
            "##$DTYPA= 0",
            f"##$TD= {n2_c * 2}",
            "##$SW_h= 1800.0",
            "##$SFO1= 150.926",
            "##$BF1= 150.9",
            "##$O1= 26105.7",
            "##$FnMODE= 4",
            "##END=",
        ])
    )
    (d3_big / "pdata" / "1" / "procs").write_text("##$SI= 2048\n##END=\n")
    (d3_big / "pdata" / "1" / "proc2s").write_text("##$SI= 512\n##END=\n")
    (d3_big / "pdata" / "1" / "proc3s").write_text("##$SI= 512\n##END=\n")
    p3_big = ferric_nmr.process_fid_3d(d3_big, exp_hint="HNCO")
    assert p3_big["data"].shape[0] == 512
    assert p3_big["data"].shape[1] == 512

    # M1: read_spectrum_3d infers from filename stem first and recognizes HNCOCACB -> CBCACONH
    f_hncocacb = tmp_path / "hncocacb.ft3"
    _write_nmrpipe_3d(f_hncocacb)
    assert ferric_nmr.read_spectrum_3d(f_hncocacb)["experiment"] == "CBCACONH"
    proj_dir = tmp_path / "HNCACB_proj"
    proj_dir.mkdir()
    f_hnco = proj_dir / "hnco.ft3"
    _write_nmrpipe_3d(f_hnco)
    assert ferric_nmr.read_spectrum_3d(f_hnco)["experiment"] == "HNCO"

    # M3: 2D and 3D NUS arrays using axes=raw["axes"] (no explicit nus_schedule kwarg)
    d2_nus = tmp_path / "r7_fid2d_nus"
    d2_nus.mkdir()
    n0_n, n1_full = 128, 8
    sampled2 = [0, 1, 2, 4, 6]
    rows2 = []
    for k1 in sampled2:
        t0_n = np.arange(n0_n, dtype=np.float64) / 4000.0
        base = np.exp(-1j * 2.0 * np.pi * 400.0 * t0_n) * np.exp(-t0_n * 25.0)
        for ch in (base * np.cos(0.4 * k1), base * np.sin(0.4 * k1)):
            row = np.empty(n0_n * 2, dtype="<i4")
            row[0::2] = np.rint(ch.real * 100_000.0).astype("<i4")
            row[1::2] = np.rint(ch.imag * 100_000.0).astype("<i4")
            rows2.append(row)
    (d2_nus / "ser").write_bytes(np.concatenate(rows2).tobytes())
    (d2_nus / "nuslist").write_text("\n".join(str(k) for k in sampled2) + "\n")
    (d2_nus / "acqus").write_text(
        "##$BYTORDA= 0\n##$DTYPA= 0\n##$TD= 256\n##$SW_h= 4000.0\n##$SFO1= 600.00492\n##$BF1= 600.0\n##$O1= 4920.0\n##$GRPDLY= 0.0\n##$AQ_mod= 3\n##$FnTYPE= 2\n##$PULPROG= <hsqcfpf3gpphwg>\n##END=\n"
    )
    (d2_nus / "acqu2s").write_text(
        "##$BYTORDA= 0\n##$DTYPA= 0\n##$TD= 16\n##$NusTD= 16\n##$SW_h= 1500.0\n##$SFO1= 60.807296\n##$BF1= 60.8\n##$O1= 7296.0\n##$FnMODE= 4\n##END=\n"
    )
    r2n = ferric_nmr.read_fid(d2_nus)
    assert r2n["axes"][1]["nus_schedule"] is not None
    p2n_d = ferric_nmr.process_fid_2d(d2_nus)
    p2n_a = ferric_nmr.process_fid_2d(r2n["data"], axes=r2n["axes"], recipe=p2n_d["recipe"])
    assert p2n_a["metadata"]["is_nus"] is True
    assert np.allclose(p2n_d["data"], p2n_a["data"], atol=1e-5)

    d3_nus = tmp_path / "r7_fid3d_nus"
    d3_nus.mkdir()
    n1_3, n2_3 = 4, 4
    sampled3 = [(0, 0), (1, 0), (0, 1), (2, 1), (1, 2), (3, 3)]
    rows3 = []
    for k1, k2 in sampled3:
        t0_n = np.arange(n0_n, dtype=np.float64) / 4000.0
        base = np.exp(-1j * 2.0 * np.pi * 400.0 * t0_n) * np.exp(-t0_n * 25.0)
        for _ in range(4):
            row = np.empty(n0_n * 2, dtype="<i4")
            row[0::2] = np.rint(base.real * 100_000.0).astype("<i4")
            row[1::2] = np.rint(base.imag * 100_000.0).astype("<i4")
            rows3.append(row)
    (d3_nus / "ser").write_bytes(np.concatenate(rows3).tobytes())
    (d3_nus / "nuslist").write_text("\n".join(f"{k1} {k2}" for k1, k2 in sampled3) + "\n")
    (d3_nus / "acqus").write_text(
        "##$BYTORDA= 0\n##$DTYPA= 0\n##$TD= 256\n##$SW_h= 4000.0\n##$SFO1= 600.00492\n##$BF1= 600.0\n##$O1= 4920.0\n##$GRPDLY= 0.0\n##$AQ_mod= 3\n##$FnTYPE= 2\n##$PULPROG= <hncogp3d>\n##END=\n"
    )
    (d3_nus / "acqu2s").write_text(
        "##$BYTORDA= 0\n##$DTYPA= 0\n##$TD= 8\n##$NusTD= 8\n##$SW_h= 1500.0\n##$SFO1= 60.807296\n##$BF1= 60.8\n##$O1= 7296.0\n##$FnMODE= 4\n##END=\n"
    )
    (d3_nus / "acqu3s").write_text(
        "##$BYTORDA= 0\n##$DTYPA= 0\n##$TD= 8\n##$NusTD= 8\n##$SW_h= 1800.0\n##$SFO1= 150.926\n##$BF1= 150.9\n##$O1= 26105.7\n##$FnMODE= 4\n##END=\n"
    )
    r3n = ferric_nmr.read_fid(d3_nus)
    assert r3n["axes"][2]["nus_schedule"] is not None
    p3n_d = ferric_nmr.process_fid_3d(d3_nus, exp_hint="HNCO")
    p3n_a = ferric_nmr.process_fid_3d(
        r3n["data"], axes=r3n["axes"], exp_hint="HNCO", recipe=p3n_d["recipe"]
    )
    assert p3n_a["metadata"]["is_nus"] is True
    assert np.allclose(p3n_d["data"], p3n_a["data"], atol=1e-5)

    # M4: cas_spectra accepts both 1-letter and 3-letter amino acid codes, rejects unknown
    res_cas_1l = ferric_nmr.assign_backbone(
        "MALG",
        [{"exp": "CON", "c": 177.8, "n": 122.6}],
        solver="idp-joint",
        seeds=1,
        runs=4,
        steps=200,
        cas_spectra=[
            {
                "name": "sel_ga",
                "mode": "cacon",
                "residues": ["G", "A"],
                "peaks": [{"c_prev": 177.8, "n": 122.6}],
            }
        ],
    )
    assert res_cas_1l["solver"] == "idp-joint"
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "MALG",
            [{"exp": "CON", "c": 177.8, "n": 122.6}],
            solver="idp-joint",
            cas_spectra=[
                {
                    "name": "bad_1l",
                    "mode": "cacon",
                    "residues": ["X"],
                    "peaks": [{"c_prev": 177.8, "n": 122.6}],
                }
            ],
        )


def test_elucidate_structure_rich_evidence():
    res = ferric_nmr.elucidate_structure(
        ["CCOC(=O)C", "CCC(=O)OC"],
        {
            "h1_peaks": [
                {"shift_ppm": 4.12, "integral": 2.0, "multiplicity": "q", "j_hz": [7.0]},
                {"shift_ppm": 2.04, "integral": 3.0, "multiplicity": "s"},
                {"shift_ppm": 1.26, "integral": 3.0, "multiplicity": "t", "j_hz": [7.0]},
            ],
            "c13_peaks": [
                {"shift_ppm": 171.1, "carbon_type": "C"},
                {"shift_ppm": 60.4, "carbon_type": "CH2"},
                {"shift_ppm": 21.0, "carbon_type": "CH3"},
                {"shift_ppm": 14.2, "carbon_type": "CH3"},
            ],
            "hsqc": [{"f2_ppm": 4.12, "f1_ppm": 60.4, "carbon_type": "CH2"}],
        },
        formula="C4H8O2",
    )
    top = res["ranked_candidates"][0]
    assert top["canonical_smiles"] == "CCOC(C)=O"
    ev_types = {e["evidence_type"] for e in top["evidence_breakdown"]}
    assert {"h1_integration", "h1_multiplicity", "h1_j_coupling", "carbon_type"} <= ev_types
    assert "relative to the supplied candidate pool" in res["probability_scope_note"]
    assert res["none_of_these_fit"] is False
    assert res["verdict"] in ("converged", "refine_connectivity")

    nof = ferric_nmr.elucidate_structure(
        ["CCCC", "CC(C)C"],
        {
            "h1_ppm": [7.85, 7.62, 7.48, 7.41, 10.02],
            "c13_ppm": [192.4, 136.2, 134.5, 129.8, 129.1],
        },
    )
    assert nof["none_of_these_fit"] is True
    assert nof["verdict"] == "scaffold_restart_required"
    assert nof["critique"]["banned_scaffold_signature"] == "ACYCLIC"

    # T38.3: expand_isomers, enumerate_regioisomers, extract_murcko_scaffold
    exp = ferric_nmr.elucidate_structure(
        ["Cc1ccc(O)cc1"],
        {"h1_ppm": [7.01, 6.72, 2.26], "c13_ppm": [153.4, 130.1, 130.0, 115.2, 20.5]},
        expand_isomers=True,
        max_expanded=16,
        max_steps=1,
    )
    assert exp["expansion"]["generated_count"] >= 3
    assert "provenance" in exp["expansion"]
    assert "verdict" in exp["critique"]

    enum_res = ferric_nmr.enumerate_regioisomers(["Cc1ccc(O)cc1"], max_candidates=16, max_steps=1)
    assert len(enum_res["candidates"]) >= 3
    assert ferric_nmr.extract_murcko_scaffold("CCC(=O)OCC") == "ACYCLIC"
    assert ferric_nmr.extract_murcko_scaffold("Cc1ccccc1") == "c1ccccc1"

    with pytest.raises(ValueError):
        ferric_nmr.elucidate_structure(
            ["CCOC(=O)C"],
            {"hsqc": [{"f2_ppm": 4.12, "f1_ppm": 171.1, "carbon_type": "C"}]},
        )

    # Phase 38 R2 A1: formula constraint and rejected seeds preserved under expand_isomers=True.
    a1 = ferric_nmr.elucidate_structure(
        ["CCOC(C)=O", "CCCCO", "NOT_VALID!!!"],
        {"h1_ppm": [4.12, 2.04, 1.26], "c13_ppm": [171.1, 60.4, 21.0, 14.2]},
        formula="C4H8O2",
        expand_isomers=True,
    )
    assert a1["expansion"]["rejected_seed_count"] == 2
    assert len(a1["rejected_candidates"]) == 2
    assert all(c["formula"] == "C4H8O2" for c in a1["ranked_candidates"])

    # Phase 38 R2 A2: 5 valid seeds with max_expanded=4 keeps all 5 and sets truncated=True.
    a2 = ferric_nmr.elucidate_structure(
        ["CCC(=O)OC", "CCCC(=O)O", "CC(C)C(=O)O", "C1COCCO1", "CCOC(=O)C"],
        {"h1_ppm": [4.12, 2.04, 1.26], "c13_ppm": [171.1, 60.4, 21.0, 14.2]},
        formula="C4H8O2",
        expand_isomers=True,
        max_expanded=4,
    )
    assert a2["expansion"]["truncated"] is True
    assert len(a2["ranked_candidates"]) == 5
    assert a2["ranked_candidates"][0]["canonical_smiles"] == "CCOC(C)=O"

    # Phase 38 R2 B4: unknown field 'integration' on new h1_peaks raises ValueError.
    with pytest.raises(ValueError):
        ferric_nmr.elucidate_structure(
            ["CCOC(=O)C"],
            {"h1_peaks": [{"shift_ppm": 4.12, "integration": 2.0}]},
        )

    # Phase 38 R3 C2: legacy unknown fields in observed and 2D peaks warn instead of failing.
    c2 = ferric_nmr.elucidate_structure(
        ["CCOC(=O)C", "CCC(=O)OC"],
        {
            "solvent": "CDCl3",
            "h1_ppm": [4.12, 2.04, 1.26],
            "hsqc": [{"f2_ppm": 4.12, "f1_ppm": 60.4, "intensity": 99.0}],
        },
    )
    wjoined = " | ".join(c2["warnings"])
    assert "solvent" in wjoined and "intensity" in wjoined

    # Phase 38 R3 C1: chiral seed does not duplicate as flat constitution; pair preserved.
    c1_single = ferric_nmr.enumerate_regioisomers(["C[C@@H](O)c1ccccc1"], max_candidates=16, max_steps=1)
    assert len(c1_single["candidates"]) == len({c["canonical_smiles"] for c in c1_single["candidates"]})
    c1_pair = ferric_nmr.enumerate_regioisomers(
        ["C[C@@H](O)c1ccccc1", "C[C@H](O)c1ccccc1"], max_candidates=16, max_steps=1
    )
    assert sum(1 for c in c1_pair["candidates"] if c["move_kind"] == "seed") == 2

    # Phase 38 R2 B3: carbonyl-preserving Murcko scaffold.
    assert ferric_nmr.extract_murcko_scaffold(
        "O=C(c1ccccc1)c1ccccc1"
    ) != ferric_nmr.extract_murcko_scaffold("c1ccc(Cc2ccccc2)cc1")
    assert ferric_nmr.extract_murcko_scaffold("Cn1cnc2c1c(=O)n(C)c(=O)n2C").count("O") == 2

