# Chapter 15: Python Bindings (`ferric-nmr`)

FERRIC provides pure-Rust Python bindings (`ferric_nmr`, PyPI package `ferric-nmr`) built with **PyO3** and **maturin** targeting Python `>=3.9` via the `abi3-py39` stable ABI. The extension lives in `crates/nmr-py/` and is excluded from the root Cargo workspace so standard Rust CI builds do not require `libpython` (a dedicated `python-bindings` job in `.github/workflows/ci.yml` builds and tests the wheel on every push and PR).

---

## 1. Installation & Local Builds

Install prebuilt wheels (Linux `manylinux_2_28`, macOS `arm64`/`x86_64`, Windows `x86_64`), install from source (`sdist`), or build locally with `maturin`:

```bash
pip install maturin numpy pytest
maturin build --release --out dist
pip install dist/*.whl
pytest crates/nmr-py/tests/test_ferric_nmr.py
```

The Python package depends only on `numpy>=1.22` at runtime, with optional extras:

- `ferric-nmr[nmrglue]` — interop with `nmrglue` readers for Bruker/NMRPipe/Sparky arrays
- `ferric-nmr[dev]` — `pytest` test suite

All heavy compute and I/O calls release the Python GIL so notebooks and multi-threaded scripts stay responsive, and all file-path arguments accept both `str` and `os.PathLike` (`pathlib.Path`).

---

## 2. Exported API Summary

| Function | Description |
| :--- | :--- |
| `version()` | Returns `nmr_core::VERSION` (also exposed as `__version__`). |
| `read_fid(path, *, allow_truncated=False)` | Reads raw 1D/2D/3D Bruker or Varian FID directories into `complex128` NumPy arrays and axis/NUS metadata. |
| `process_fid_1d(fid_or_path, *, sw_hz=None, obs_mhz=None, carrier_ppm=None, ...)` | Processes a 1D FID directory or NumPy array into `(ppm, intensity)` with optional zero-filling, auto-phasing, and baseline correction. |
| `process_fid_2d(fid_or_path, *, axes=None, nus_method="ist", zerofill=None, auto_phase=None, recipe=None, allow_truncated=False)` | Processes a 2D FID directory or hypercomplex array into `(data, axis_h, axis_n)` matching `ferric process` defaults. |
| `process_fid_3d(fid_or_path, *, axes=None, exp_hint=None, nus_method="ist", zerofill=None, auto_phase=None, recipe=None, allow_truncated=False)` | Processes a 3D FID directory or hypercomplex array into `(data, axis_h, axis_n, axis_c)` matching `ferric process` defaults. |
| `read_spectrum_2d(path)` / `read_spectrum_3d(path, *, exp=None)` | Loads processed 2D/3D Bruker `pdata`, NMRPipe `.ft2`/`.ft3`, or Sparky `.ucsf` spectra into NumPy arrays and ppm axes. |
| `predict_small_molecule_shifts(smiles, solvent="CDCl3", mode="ensemble")` | Predicts ${}^{1}\text{H}$ and ${}^{13}\text{C}$ chemical shifts, calibrated Student-$t_5$ intervals, multiplicities, and $J$-couplings. |
| `predict_heteronucleus_shifts(smiles, nucleus, solvent="CDCl3", mode="gnn")` | Predicts ${}^{19}\text{F}$, ${}^{31}\text{P}$, ${}^{11}\text{B}$, or ${}^{29}\text{Si}$ shifts via embedded `FNMRGN01` ensembles or rule tables. |
| `elucidate_structure(candidates, observed, ..., expand_isomers=False, max_expanded=64, max_steps=1)` | Runs closed-loop CASE elucidation with rich `1H`/DEPT/HSQC evidence, optional regioisomer expansion, `none_of_these_fit`, and `critique`. |
| `enumerate_regioisomers(seeds, max_candidates=64, max_steps=1, ...)` | Expands seed SMILES into exact-formula, valence-valid constitutional isomers with move provenance. |
| `generate_structures(formula, constraints_json=None, mode="auto", seed=42, max_candidates=500, max_nodes=None, max_time_ms=None, max_hmbc_violations=1, max_cosy_violations=0, exclude_strained_cages=False, restarts=None, steps=None)` | Generates constitutional isomers from a molecular formula and optional DEPT/HSQC/COSY/HMBC/fragment constraints (clean-room Stage 1 exhaustive, Stage 2 constraint propagation, Stage 3 Faulon 1996 guided SA; `max_candidates` must be in `1..=5000`, default `500`), returning honest `status`, `truncation_warning` (`None` unless capped), `violations_are_upper_bounds`, `warnings`, and `structures`. |
| `extract_murcko_scaffold(smiles)` | Extracts the Bemis–Murcko scaffold canonical SMILES (`"ACYCLIC"` when ringless). |
| `generate_conformers` | Generates deduplicated 3D conformer ensembles (SDF/XYZ, lowest energy, Boltzmann `N_eff`) via the pure-Rust distance-geometry + UFF-inspired engine (`nmr-core::chem_analyt::conformer_gen`; see [Chapter 14 §7](14-structure-elucidation-and-heteronuclei.md)). |
| `predict_protein_coil_shifts(sequence, ph=7.0, temp_k=298.0, ionic_strength=0.1)` | Computes pH-, temperature-, and ionic-strength-corrected random-coil backbone shifts (`POTENCI`-grade model). |
| `pick_peaks_2d(matrix, axis_h, axis_n, snr=5.0, method="classical", ...)` | Picks 2D ${}^{15}\text{N}$-HSQC peaks from a NumPy `float64`/`float32`/integer array (`method="classical"` or `"neural"`; enforces uniform monotonic axes, `snr`, and `amide_window`). |
| `assign_backbone(sequence, peaks, solver="evo-graph", seeds=3, *, seq_ids=None, ...)` | Runs automated backbone assignment (`"evo-graph"`, `"standard"`, or `"idp-joint"` with gapped `seq_ids`, `CON`/`13C`, and `CAS` support; `cas_spectra` `residues` accepts 1-letter or 3-letter codes). Returns `root_experiment_used`. |
| `fit_dosy_1d(b_values, intensities, max_components=3, criterion="bic", ...)` | Fits mono-, bi-, or tri-exponential Stejskal–Tanner decays with bootstrap 95% CIs and NumPy residuals. |
| `fit_1d_multiplets(ppm, intensity, ppm_a, ppm_b, spectrometer_mhz=500.0, ...)` | Analyzes a 1D multiplet region, extracting scalar $J$-couplings, tree levels, and second-order leaning metrics. |
| `read_nmrstar(path_or_text, entity=None, all_atoms=False)` | Reads an NMR-STAR v3 chemical-shift file (`str` or `PathLike`) or text block into a Python dict. |
| `write_nmrstar(path, data, header_comment=None)` | Writes a validated NMR-STAR v3 chemical-shift dict to disk (`str` or `PathLike`). |
| `read_xeasy_prot(path_or_text)` / `write_xeasy_prot(path, data)` | Reads or writes XEASY/CARA `.prot` chemical-shift lists. |
| `read_xeasy_peaks(path_or_text)` | Reads XEASY/CARA 2D/3D/4D `.peaks` lists. |
| `read_nef(path_or_text)` | Parses a NEF v1.1 document from file or raw text into a structured dict. |

> [!NOTE] Single Winning HSQC Root List
> When multiple HSQC/TROSY root labels appear in a single `assign_backbone` call (`HSQC`, `15N-HSQC`, `TROSY`), only one winning root list is kept using the shared core **3D-support-first** rule: when 3D peaks exist, picks the list with the most 3D-supported roots within tolerance, breaking ties by priority (`HSQC` > `15N-HSQC`/`N15-HSQC` > `TROSY`/`15N-TROSY`/`N15-TROSY`/`HSQC-TROSY`), then fewer total peaks, then exact `HSQC`, then alphabetical order. With no 3D peaks (or 0 matches), ignores fragments `< 25%` of the largest list and breaks ties by priority, then highest count, then exact `HSQC`, then alphabetical order. Any dropped list or 0-support mismatch emits a `UserWarning` and is listed in `result["warnings"]`. The winning label is reported in `result["root_experiment_used"]` (`None` for `CON`-only `idp-joint` datasets).

---

## 3. NumPy & Jupyter Quickstart

```python
import numpy as np
import ferric_nmr

# 1D FID processing from a complex NumPy array
t = np.arange(1024, dtype=np.float64) / 5000.0
fid = np.exp(1j * 2 * np.pi * 500.0 * t) * np.exp(-t * 15.0)
spec1d = ferric_nmr.process_fid_1d(
    fid, sw_hz=5000.0, obs_mhz=500.0, carrier_ppm=5.0, zerofill=2048
)
print("1D peak ppm:", spec1d["ppm"][int(np.argmax(spec1d["intensity"]))])

# 2D & 3D FID processing directly from Bruker/Varian directories
# spec2d = ferric_nmr.process_fid_2d("path/to/hsqc_dir")
# spec3d = ferric_nmr.process_fid_3d("path/to/hnco_dir", exp_hint="HNCO")
# loaded = ferric_nmr.read_spectrum_2d("path/to/pdata/1")

# Unified joint HN + 13C IDP assignment with gapped seq_ids
res = ferric_nmr.assign_backbone(
    "MQIFVKTLTG",
    [
        {"exp": "HSQC", "h": 8.15, "n": 122.0, "height": 100.0},
        {"exp": "CON", "c": 173.8, "n": 122.0, "height": 80.0},
    ],
    solver="idp-joint",
    seq_ids=[1, 2, 3, 4, 5, 10, 11, 12, 13, 14],
    seeds=2,
)
print("QC:", res["qc_verdict"], "root:", res["root_experiment_used"])

# Small-molecule 1H and 13C chemical shifts
pred = ferric_nmr.predict_small_molecule_shifts("CC(=O)OCC", solvent="CDCl3", mode="ensemble")
for sig in pred["h1"]:
    print(f"{sig['shift_ppm']:.2f} ppm ({sig['multiplicity']}, {sig['source']})")
```

> [!TIP]
> Pass real arrays produced by `nmrglue` directly into `pick_peaks_2d`, `fit_dosy_1d`, or `fit_1d_multiplets` without intermediate text files. `float64`, `float32`, and integer NumPy arrays are accepted; complex arrays are rejected explicitly for peak/1D fitting (pass `.real` after phasing) and accepted by `process_fid_1d`/`2d`/`3d`. When passing raw **Bruker 1D FIDs** from `nmrglue.bruker.read` into `process_fid_1d`, always forward `group_delay` (or load via `ferric_nmr.read_fid` and pass `axes=raw["axes"]`) so the digital-filter delay is removed before FFT. For **NUS 2D/3D** NumPy arrays, pass `nus_schedule=raw["nus_schedule"]`.
>
> For **Varian/Agilent** hand-built `axes` dicts passed to `process_fid_1d`/`2d`/`3d`, specify `vendor="Varian"` as a keyword argument and/or `"vendor": "Varian"` inside each axis dict. Non-zero stored phases (`stored_proc` with `p0_deg != 0.0` or `p1_deg != 0.0`) are vendor-dependent: omitting vendor when non-zero stored phases are set raises `ValueError`, and contradicting `vendor=` vs `axes[*]["vendor"]` also raises `ValueError`.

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

---

## 4. Packaging & Licensing

All Python-binding dependencies satisfy FERRIC's permissive licence allowlist (`THIRD_PARTY.md`):

- `pyo3` (`MIT OR Apache-2.0`)
- `numpy` (`BSD-2-Clause`, `rust-numpy`)
- `maturin` (`MIT OR Apache-2.0`, build-time tool only)

Both wheels (`ferric_nmr-*.dist-info/licenses/` via PEP 639 `license-files`) and source distributions bundle `LICENSE`, `THIRD_PARTY.md`, `LICENSES/Apache-2.0.txt`, `crates/nmr-py/LICENSES/` (`BSD-2-Clause` and `CC-BY-4.0` attribution notices), and provenance docs (`data/priors/PROVENANCE.md`, `data/torsion_db/PROVENANCE.md`).

Release wheels and source distributions are built, verified (including clean-venv `sdist` install, `zipfile` wheel layout checks, and Linux/macOS/Windows smoke tests), and published on `v*` tag pushes via `.github/workflows/python-wheels.yml` using PyPI Trusted Publishing (OIDC) with full SHA-pinned actions and strict version-consistency checks.
