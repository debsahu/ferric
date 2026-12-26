# `ferric-nmr` — Python Bindings for FERRIC

Pure-Rust (`PyO3` + `maturin`, `abi3-py39`) Python bindings exposing FERRIC's `nmr-core`
engines with NumPy-friendly interfaces. Licensed under **MIT**.

All heavy compute and I/O calls release the Python GIL (`allow_threads`) so multi-threaded
Python code and Jupyter notebooks remain responsive.

## Install / Build

From the repository root with `maturin` installed:

```bash
pip install maturin numpy pytest
maturin build --release --out dist
pip install dist/*.whl
```

Prebuilt wheels (`manylinux_2_28`, macOS `arm64`/`x86_64`, Windows `x86_64`) and source
distributions (`sdist`) are built and verified by `.github/workflows/python-wheels.yml`.

## Features Exposed

- **1D/2D/3D FID reading & processing:** `read_fid`, `process_fid_1d`, `process_fid_2d`, `process_fid_3d` (Bruker/Varian directories or raw NumPy complex/real arrays; defaults match `ferric process`).
- **Processed spectrum I/O:** `read_spectrum_2d`, `read_spectrum_3d` (Bruker `pdata`, NMRPipe `.ft2`/`.ft3`, Sparky `.ucsf`).
- **Small-molecule & protein shift prediction:** `predict_small_molecule_shifts` (${}^{1}\text{H}/{}^{13}\text{C}$), `predict_heteronucleus_shifts` (${}^{19}\text{F}/{}^{31}\text{P}/{}^{11}\text{B}/{}^{29}\text{Si}$), `predict_protein_coil_shifts` (`POTENCI`-grade pH/T/I model).
- **2D peak picking:** `pick_peaks_2d` (classical MAD and separable neural picker; accepts `float64`, `float32`, or integer NumPy arrays; rejects complex arrays).
- **Backbone assignment:** `assign_backbone` with `solver="evo-graph"`, `solver="standard"`, and `solver="idp-joint"` (unified ${}^{1}\text{H}$ + ${}^{13}\text{C}$-detected IDP solver with gapped `seq_ids`, `CON`/`CACO`/`CANCO`/`CBCACON`/`CCCON`/`NCACO`/`HNCACON`/`BT_HNCACONH`/`CAS` support).
- **1D fitting:** `fit_dosy_1d` (mono/bi/tri-exponential Stejskal–Tanner with bootstrap 95% CIs) and `fit_1d_multiplets` (recursive $J$-tree extraction).
- **Interchange:** `read_nmrstar` / `write_nmrstar`, `read_xeasy_prot` / `write_xeasy_prot`, `read_xeasy_peaks`, `read_nef`.

## Quickstart (NumPy & Jupyter)

```python
import numpy as np
import ferric_nmr

print("FERRIC version:", ferric_nmr.version())

# 1. Process a 1D FID from a complex NumPy array
t = np.arange(1024, dtype=np.float64) / 5000.0
fid = np.exp(1j * 2 * np.pi * 500.0 * t) * np.exp(-t * 15.0)
spec1d = ferric_nmr.process_fid_1d(
    fid, sw_hz=5000.0, obs_mhz=500.0, carrier_ppm=5.0, zerofill=2048
)
print("1D peak ppm:", spec1d["ppm"][int(np.argmax(spec1d["intensity"]))])

# 2. Read & process a Bruker 2D/3D FID directory (matching `ferric process`)
# raw = ferric_nmr.read_fid("path/to/hsqc_dir")
# spec2d = ferric_nmr.process_fid_2d("path/to/hsqc_dir")
# spec3d = ferric_nmr.process_fid_3d("path/to/hnco_dir", exp_hint="HNCO")
# loaded = ferric_nmr.read_spectrum_2d("path/to/pdata/1")

# 3. Unified joint HN + 13C IDP backbone assignment (with optional gapped seq_ids)
res = ferric_nmr.assign_backbone(
    "MQIFVKTLTG",
    [
        {"exp": "HSQC", "h": 8.15, "n": 122.0, "height": 100.0},
        {"exp": "CON", "c": 173.8, "n": 122.0, "height": 80.0},
        {"exp": "HNCACB", "h": 8.15, "n": 122.0, "c": 56.2, "sign": 1, "height": 80.0},
    ],
    solver="idp-joint",
    seq_ids=[1, 2, 3, 4, 5, 10, 11, 12, 13, 14],
    seeds=2,
)
print("QC:", res["qc_verdict"], "root used:", res["root_experiment_used"])

# 4. Small-molecule 1H and 13C chemical shifts
pred = ferric_nmr.predict_small_molecule_shifts("CC(=O)OCC", solvent="CDCl3", mode="ensemble")
print("1H signals:", len(pred["h1"]), "13C signals:", len(pred["c13"]))

# 5. Heteronucleus shifts (19F, 31P, 11B, 29Si)
f19 = ferric_nmr.predict_heteronucleus_shifts("FC(F)(F)c1ccccc1", nucleus="19F")
print("19F shift (ppm):", f19[0]["shift_ppm"], "±", f19[0]["sigma_ppm"])
```

## Interoperability with `nmrglue`

For **raw 1D Bruker FIDs** loaded via `nmrglue.bruker.read`, pass the digital-filter
`group_delay` (or use `ferric_nmr.read_fid(dir)` and pass `axes=raw["axes"]`) so the
causal group delay is removed before FFT — otherwise a raw Bruker FID shows severe
first-order phase roll. For **non-uniformly sampled (NUS)** 2D/3D arrays, pass
`nus_schedule=raw["nus_schedule"]`.

For **Varian/Agilent hand-built `axes`**, set `vendor="Varian"` on the call or
`"vendor": "Varian"` inside each axis dict. Non-zero stored phases (`stored_proc` with
`p0_deg != 0.0` or `p1_deg != 0.0`) are vendor-dependent, so omitting both `vendor=` and
`axes[*]["vendor"]` when non-zero stored phases are present raises `ValueError`, and
contradicting `vendor=` vs `axes[*]["vendor"]` also raises `ValueError`:

```python
spec2d = ferric_nmr.process_fid_2d(
    hypercomplex_2d,
    vendor="Varian",
    axes=[
        {"label": "1H", "vendor": "Varian", "sw_hz": 8000.0, "obs_mhz": 600.0, "carrier_ppm": 4.7},
        {"label": "15N", "vendor": "Varian", "sw_hz": 2000.0, "obs_mhz": 60.8, "carrier_ppm": 118.0, "quadrature": "states"},
    ],
)
```

```python
import nmrglue as ng
import numpy as np
import ferric_nmr

dic, data = ng.bruker.read_pdata("path/to/pdata/1")
udic = ng.bruker.guess_udic(dic, data)
uc_n = ng.fileiobase.uc_from_udic(udic, dim=0)
uc_h = ng.fileiobase.uc_from_udic(udic, dim=1)
peaks = ferric_nmr.pick_peaks_2d(
    np.asarray(data, dtype=np.float32),
    uc_h.ppm_scale(),
    uc_n.ppm_scale(),
    snr=5.5,
)
```

## HSQC Root Selection Rule

When multiple HSQC/TROSY root labels appear in a single `assign_backbone` call (for example
`HSQC` alongside `15N-HSQC` or `TROSY`), `ferric_nmr` keeps **only one** winning root list
using the shared core **3D-support-first** rule:

- When non-root (3D) peaks are present, selects the list with the **most 3D-supported roots**
  within tolerance, breaking ties by priority order
  (`HSQC` > `15N-HSQC` / `N15-HSQC` > `TROSY` / `15N-TROSY` / `N15-TROSY` / `HSQC-TROSY`),
  then fewer total (unsupported) peaks, then exact `HSQC`, then alphabetical order.
- When no 3D peaks are present (or zero roots match), ignores tiny fragments (`< 25%` of the
  largest list) and breaks ties by priority order, then highest count, then exact `HSQC`,
  then alphabetical order.

Any dropped duplicate/secondary root list (or 0-support mismatch) emits a `UserWarning` and is
included in `result["warnings"]`. The winning label is returned under
`result["root_experiment_used"]` (`None` for `CON`-only `idp-joint` datasets).
