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

    # S5: NaN peak shift and unknown experiment rejected; S2: idp-joint deferred message
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALA", [{"exp": "HSQC", "h": float("nan"), "n": 120.0}])
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone("ALA", [{"exp": "TOTALLYWRONG", "h": 8.2, "n": 120.0}])
    with pytest.raises(ValueError):
        ferric_nmr.assign_backbone(
            "ALA", [{"exp": "HSQC", "h": 8.2, "n": 120.0}], solver="idp-joint"
        )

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
    assert len(res_single["assignments"]) == 3
    assert len(res_mixed["assignments"]) == 3
    assert res_mixed["position"] == res_single["position"]
    assert res_mixed["confidence"] == res_single["confidence"]

    res_std_single = ferric_nmr.assign_backbone("ALAG", hsqc_only, solver="standard", seeds=1)
    res_std_mixed = ferric_nmr.assign_backbone("ALAG", mixed_roots, solver="standard", seeds=1)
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
    assert len(res_alias["assignments"]) == 1
    assert abs(res_alias["assignments"][0]["h"] - 8.25) < 1e-6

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

