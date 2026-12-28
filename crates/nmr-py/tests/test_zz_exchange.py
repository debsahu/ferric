"""Tests for ZZ-exchange Python bindings (Spec 32 / REQUEST_06, X2/X3)."""

import warnings

import pytest

ferric_nmr = pytest.importorskip("ferric_nmr")


def _sample_csv(include_large_unitless_t: bool = False) -> str:
    rows = ["residue,t_mix,I_AA,I_BB,I_AB,I_BA,sigma"]
    pts = [
        (0.02, 0.72, 0.24, 0.015, 0.015),
        (0.08, 0.61, 0.20, 0.050, 0.048),
        (0.20, 0.45, 0.15, 0.090, 0.088),
        (0.45, 0.26, 0.09, 0.105, 0.102),
        (0.90, 0.10, 0.04, 0.068, 0.065),
    ]
    for t, aa, bb, ab, ba in pts:
        rows.append(f"G1,{t},{aa},{bb},{ab},{ba},0.002")
    if include_large_unitless_t:
        rows.append("G1,100,0.001,0.001,0.001,0.001,0.002")
    return "\n".join(rows) + "\n"


def test_zz_exchange_parser_warnings_and_eta_assumption():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = ferric_nmr.parse_zz_exchange_table(_sample_csv(True))
    assert any("unitless mixing-time" in w for w in out["parser_warnings"])
    assert any("unitless mixing-time" in str(w.message) for w in caught)

    fit = ferric_nmr.fit_zz_exchange(
        _sample_csv(True),
        eta_mode="shared-r1",
        mc_replicates=0,
    )
    assert "shared_r1" in fit["eta_assumption"]
    assert any("unitless mixing-time" in w for w in fit["parser_warnings"])
    assert fit["results"][0]["eta_assumption"] == fit["eta_assumption"]


def test_zz_exchange_kon_and_temperature():
    kon = ferric_nmr.convert_zz_exchange_kon(12.0, 0.6, 1.5e-4, 7.5e-6)
    assert abs(kon["k_on_m_inv_s_inv"] - 8.0e4) < 1e-6

    temp = ferric_nmr.fit_zz_exchange_temperature(
        [
            (283.15, 0.50, 0.01),
            (293.15, 1.25, 0.02),
            (303.15, 2.90, 0.05),
            (313.15, 6.40, 0.10),
        ]
    )
    assert temp["eyring"]["dh_kj_per_mol"] > 40.0
    assert temp["eyring"]["corr_dh_ds"] > 0.99
    assert "chi2_red" in temp["eyring"]

    temp_c = ferric_nmr.fit_zz_exchange_temperature(
        [
            (10.0, 0.50, 0.01),
            (20.0, 1.25, 0.02),
            (30.0, 2.90, 0.05),
            (40.0, 6.40, 0.10),
        ],
        temp_unit="C",
    )
    assert abs(temp_c["eyring"]["dh_kj_per_mol"] - temp["eyring"]["dh_kj_per_mol"]) < 1e-9

    with pytest.raises(FileNotFoundError):
        ferric_nmr.parse_zz_exchange_table("nope_does_not_exist.csv")
