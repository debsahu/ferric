# Chapter 15: Python Bindings (`ferric-nmr`)

FERRIC provides pure-Rust Python bindings (`ferric_nmr`, PyPI package `ferric-nmr`) built with **PyO3** and **maturin** targeting Python `>=3.9` via the `abi3-py39` stable ABI. The extension lives in `crates/nmr-py/` and is excluded from the root Cargo workspace so standard Rust CI builds do not require `libpython`.

---

## 1. Installation & Local Builds

Install prebuilt wheels (Linux `manylinux`, macOS `arm64`/`x86_64`, Windows `x86_64`) or build locally from source with `maturin`:

```bash
pip install maturin numpy pytest
maturin develop --release
pytest crates/nmr-py/tests/test_ferric_nmr.py
```

The Python package depends only on `numpy>=1.22` at runtime, with optional extras:

- `ferric-nmr[nmrglue]` — interop with `nmrglue` readers for Bruker/NMRPipe/Sparky arrays
- `ferric-nmr[dev]` — `pytest` test suite

---

## 2. Exported API Summary

| Function | Description |
| :--- | :--- |
| `version()` | Returns `nmr_core::VERSION` (also exposed as `__version__`). |
| `predict_small_molecule_shifts(smiles, solvent="CDCl3", mode="ensemble")` | Predicts ${}^{1}\text{H}$ and ${}^{13}\text{C}$ chemical shifts, calibrated Student-$t_5$ intervals, multiplicities, and $J$-couplings. |
| `predict_heteronucleus_shifts(smiles, nucleus, solvent="CDCl3", mode="gnn")` | Predicts ${}^{19}\text{F}$, ${}^{31}\text{P}$, ${}^{11}\text{B}$, or ${}^{29}\text{Si}$ shifts via embedded `FNMRGN01` ensembles or rule tables. |
| `predict_protein_coil_shifts(sequence, ph=7.0, temp_k=298.0, ionic_strength=0.1)` | Computes pH-, temperature-, and ionic-strength-corrected random-coil backbone shifts (`POTENCI`-grade model). |
| `pick_peaks_2d(matrix, axis_h, axis_n, snr=5.0, method="classical", ...)` | Picks 2D ${}^{15}\text{N}$-HSQC peaks from a NumPy `float64`/`float32` array (`method="classical"` or `"neural"`). |
| `assign_backbone(sequence, peaks, solver="evo-graph", seeds=3)` | Runs automated backbone resonance assignment (`"evo-graph"` or `"standard"`) across multiple seeds. |
| `fit_dosy_1d(b_values, intensities, max_components=3, criterion="bic", ...)` | Fits mono-, bi-, or tri-exponential Stejskal–Tanner decays with bootstrap 95% CIs and NumPy residuals. |
| `fit_1d_multiplets(ppm, intensity, ppm_a, ppm_b, spectrometer_mhz=500.0, ...)` | Analyzes a 1D multiplet region, extracting scalar $J$-couplings, tree levels, and second-order leaning metrics. |
| `read_nmrstar(path_or_text, entity=None, all_atoms=False)` | Reads an NMR-STAR v3 chemical-shift file or text block into a Python dict. |
| `write_nmrstar(path, data, header_comment=None)` | Writes an NMR-STAR v3 chemical-shift dict to disk. |
| `read_xeasy_prot(path_or_text)` / `write_xeasy_prot(path, data)` | Reads or writes XEASY/CARA `.prot` chemical-shift lists. |
| `read_xeasy_peaks(path_or_text)` | Reads XEASY/CARA 2D/3D/4D `.peaks` lists. |
| `read_nef(path_or_text)` | Parses a NEF v1.1 document from file or raw text into a structured dict. |

---

## 3. NumPy & Jupyter Quickstart

```python
import numpy as np
import ferric_nmr

# Small-molecule 1H and 13C chemical shifts
pred = ferric_nmr.predict_small_molecule_shifts("CC(=O)OCC", solvent="CDCl3", mode="ensemble")
for sig in pred["h1"]:
    print(f"{sig['shift_ppm']:.2f} ppm ({sig['multiplicity']}, {sig['source']})")

# 19F heteronucleus shift prediction
f19 = ferric_nmr.predict_heteronucleus_shifts("FC(F)(F)c1ccccc1", nucleus="19F")
print("CF3 19F:", f19[0]["shift_ppm"], "±", f19[0]["sigma_ppm"], "ppm")

# 2D 15N-HSQC peak picking directly on a NumPy array
axis_h = np.linspace(10.5, 6.5, 128)
axis_n = np.linspace(132.0, 108.0, 128)
hh, nn = np.meshgrid(axis_h, axis_n)
mat = (100.0 * np.exp(-(((hh - 8.2) / 0.04) ** 2 + ((nn - 120.5) / 0.35) ** 2))).astype(np.float32)
peaks = ferric_nmr.pick_peaks_2d(mat, axis_h, axis_n, snr=5.0, method="classical")
print(peaks)
```

> [!TIP]
> Pass arrays produced by `nmrglue` directly into `pick_peaks_2d`, `fit_dosy_1d`, or `fit_1d_multiplets` without intermediate text files. Both `float64` and `float32` NumPy arrays are accepted.

---

## 4. Packaging & Licensing

All Python-binding dependencies satisfy FERRIC's permissive licence allowlist (`THIRD_PARTY.md`):

- `pyo3` (`MIT OR Apache-2.0`)
- `numpy` (`BSD-2-Clause`, `rust-numpy`)
- `maturin` (`MIT OR Apache-2.0`, build-time tool only)

Release wheels and source distributions are built and published on `v*` tag pushes via `.github/workflows/python-wheels.yml` using PyPI Trusted Publishing (OIDC).
