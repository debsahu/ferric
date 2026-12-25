# Chapter 15: Python Bindings (`ferric-nmr`)

FERRIC provides pure-Rust Python bindings (`ferric_nmr`, PyPI package `ferric-nmr`) built with **PyO3** and **maturin** targeting Python `>=3.9` via the `abi3-py39` stable ABI. The extension lives in `crates/nmr-py/` and is excluded from the root Cargo workspace so standard Rust CI builds do not require `libpython` (a dedicated `python-bindings` job in `.github/workflows/ci.yml` keeps it green against `nmr-core`).

---

## 1. Installation & Local Builds

Install prebuilt wheels (Linux `manylinux_2_28`, macOS `arm64`/`x86_64`, Windows `x86_64`), install from source (`sdist`), or build locally with `maturin`:

```bash
pip install maturin numpy pytest
maturin develop --release
pytest crates/nmr-py/tests/test_ferric_nmr.py
```

The Python package depends only on `numpy>=1.22` at runtime, with optional extras:

- `ferric-nmr[nmrglue]` — interop with `nmrglue` readers for Bruker/NMRPipe/Sparky arrays
- `ferric-nmr[dev]` — `pytest` test suite

All heavy compute calls release the Python GIL so notebooks and multi-threaded scripts stay responsive, and all file-path arguments accept both `str` and `os.PathLike` (`pathlib.Path`).

---

## 2. Exported API Summary

| Function | Description |
| :--- | :--- |
| `version()` | Returns `nmr_core::VERSION` (also exposed as `__version__`). |
| `predict_small_molecule_shifts(smiles, solvent="CDCl3", mode="ensemble")` | Predicts ${}^{1}\text{H}$ and ${}^{13}\text{C}$ chemical shifts, calibrated Student-$t_5$ intervals, multiplicities, and $J$-couplings. |
| `predict_heteronucleus_shifts(smiles, nucleus, solvent="CDCl3", mode="gnn")` | Predicts ${}^{19}\text{F}$, ${}^{31}\text{P}$, ${}^{11}\text{B}$, or ${}^{29}\text{Si}$ shifts via embedded `FNMRGN01` ensembles or rule tables. |
| `predict_protein_coil_shifts(sequence, ph=7.0, temp_k=298.0, ionic_strength=0.1)` | Computes pH-, temperature-, and ionic-strength-corrected random-coil backbone shifts (`POTENCI`-grade model). |
| `pick_peaks_2d(matrix, axis_h, axis_n, snr=5.0, method="classical", ...)` | Picks 2D ${}^{15}\text{N}$-HSQC peaks from a NumPy `float64`/`float32`/integer array (`method="classical"` or `"neural"`; enforces uniform monotonic axes, `snr`, and `amide_window`). |
| `assign_backbone(sequence, peaks, solver="evo-graph", seeds=3)` | Runs automated backbone resonance assignment (`"evo-graph"` or `"standard"`) across multiple seeds. |
| `fit_dosy_1d(b_values, intensities, max_components=3, criterion="bic", ...)` | Fits mono-, bi-, or tri-exponential Stejskal–Tanner decays with bootstrap 95% CIs and NumPy residuals. |
| `fit_1d_multiplets(ppm, intensity, ppm_a, ppm_b, spectrometer_mhz=500.0, ...)` | Analyzes a 1D multiplet region, extracting scalar $J$-couplings, tree levels, and second-order leaning metrics. |
| `read_nmrstar(path_or_text, entity=None, all_atoms=False)` | Reads an NMR-STAR v3 chemical-shift file (`str` or `PathLike`) or text block into a Python dict. |
| `write_nmrstar(path, data, header_comment=None)` | Writes a validated NMR-STAR v3 chemical-shift dict to disk (`str` or `PathLike`). |
| `read_xeasy_prot(path_or_text)` / `write_xeasy_prot(path, data)` | Reads or writes XEASY/CARA `.prot` chemical-shift lists. |
| `read_xeasy_peaks(path_or_text)` | Reads XEASY/CARA 2D/3D/4D `.peaks` lists. |
| `read_nef(path_or_text)` | Parses a NEF v1.1 document from file or raw text into a structured dict. |

> [!NOTE] Deferred Follow-Up Scope
> 1D/2D/3D raw FID & spectrum processing bindings and the `idp-joint` backbone solver are deferred to a follow-up release. Calling `assign_backbone(..., solver="idp-joint")` raises a clear `ValueError`.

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
> Pass arrays produced by `nmrglue` directly into `pick_peaks_2d`, `fit_dosy_1d`, or `fit_1d_multiplets` without intermediate text files. `float64`, `float32`, and integer NumPy arrays are accepted.

---

## 4. Packaging & Licensing

All Python-binding dependencies satisfy FERRIC's permissive licence allowlist (`THIRD_PARTY.md`):

- `pyo3` (`MIT OR Apache-2.0`)
- `numpy` (`BSD-2-Clause`, `rust-numpy`)
- `maturin` (`MIT OR Apache-2.0`, build-time tool only)

Both wheels and source distributions bundle `LICENSE`, `THIRD_PARTY.md`, `LICENSES/Apache-2.0.txt`, `crates/nmr-py/LICENSES/` (`BSD-2-Clause` and `CC-BY-4.0` attribution notices), and provenance docs (`data/priors/PROVENANCE.md`, `data/torsion_db/PROVENANCE.md`).

Release wheels and source distributions are built, verified (including clean-venv `sdist` install and Linux/macOS/Windows smoke tests), and published on `v*` tag pushes via `.github/workflows/python-wheels.yml` using PyPI Trusted Publishing (OIDC) with full SHA-pinned actions and strict version-consistency checks.
