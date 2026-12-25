# `ferric-nmr` — Python Bindings for FERRIC

Pure-Rust (`PyO3` + `maturin`, `abi3-py39`) Python bindings exposing FERRIC's `nmr-core`
engines with NumPy-friendly interfaces. Licensed under **MIT**.

All heavy compute calls release the Python GIL (`allow_threads`) so multi-threaded Python
code and Jupyter notebooks remain responsive.

## Install / Build

From the repository root with `maturin` installed:

```bash
pip install maturin numpy pytest
maturin develop --release
```

Prebuilt wheels (`manylinux_2_28`, macOS `arm64`/`x86_64`, Windows `x86_64`) and source
distributions (`sdist`) are built and verified by `.github/workflows/python-wheels.yml`.

## Scope Note

Currently exposed: small-molecule ${}^{1}\text{H}/{}^{13}\text{C}$ and heteronucleus
(${}^{19}\text{F}/{}^{31}\text{P}/{}^{11}\text{B}/{}^{29}\text{Si}$) shift prediction,
random-coil protein shift prediction, 2D ${}^{15}\text{N}$-HSQC peak picking (classical and
neural), backbone assignment (`evo-graph` and `standard`), 1D Stejskal–Tanner DOSY fitting,
1D multiplet $J$-coupling analysis, and NMR-STAR v3 / XEASY / NEF interchange.

Deferred to a follow-up release: 1D/2D/3D raw FID & spectrum processing bindings and the
`idp-joint` backbone assignment solver (passing `solver="idp-joint"` currently raises
`ValueError`).

## Quickstart (NumPy & Jupyter)

```python
import numpy as np
import ferric_nmr

print("FERRIC version:", ferric_nmr.version())

# 1. Small-molecule 1H and 13C chemical shifts (ensemble / gnn / hose / additivity)
pred = ferric_nmr.predict_small_molecule_shifts("CC(=O)OCC", solvent="CDCl3", mode="ensemble")
print("1H signals:", len(pred["h1"]), "13C signals:", len(pred["c13"]))

# 2. Heteronucleus shifts (19F, 31P, 11B, 29Si)
f19 = ferric_nmr.predict_heteronucleus_shifts("FC(F)(F)c1ccccc1", nucleus="19F")
print("19F shift (ppm):", f19[0]["shift_ppm"], "±", f19[0]["sigma_ppm"])

# 3. Random-coil protein backbone shifts (POTENCI-grade pH/T/I model)
coil = ferric_nmr.predict_protein_coil_shifts("MQIFVKTLTG", ph=6.5, temp_k=298.15, ionic_strength=0.15)
print("Gly10 CA (ppm):", coil[-1]["ca"])

# 4. 2D 15N-HSQC peak picking from a NumPy array (float64, float32, or integer)
axis_h = np.linspace(10.5, 6.5, 128)
axis_n = np.linspace(132.0, 108.0, 128)
matrix = np.zeros((128, 128), dtype=np.float32)
hh, nn = np.meshgrid(axis_h, axis_n)
matrix += 100.0 * np.exp(-(((hh - 8.2) / 0.04) ** 2 + ((nn - 120.5) / 0.35) ** 2))
peaks = ferric_nmr.pick_peaks_2d(matrix, axis_h, axis_n, snr=5.0, method="classical")
print("Picked peaks:", peaks)
```

## Interoperability with `nmrglue`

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

## DOSY & 1D Multiplet Fitting

```python
import numpy as np
import ferric_nmr

b = np.linspace(1.0e8, 2.0e10, 16)
y = 1.0 * np.exp(-b * 2.5e-10) + 0.5 * np.exp(-b * 9.0e-10)
dosy = ferric_nmr.fit_dosy_1d(b, y, max_components=3, criterion="bic", bootstrap_samples=40)
print("Selected K:", dosy["selected_k"])

# 1D doublet centered at 4.10 ppm with J = 7.0 Hz at 500 MHz
ppm = np.linspace(4.02, 4.18, 400)
j_ppm = 7.0 / 500.0
lw_ppm = 1.2 / 500.0
spec = (
    1.0 / (1.0 + ((ppm - (4.10 - 0.5 * j_ppm)) / (0.5 * lw_ppm)) ** 2)
    + 1.0 / (1.0 + ((ppm - (4.10 + 0.5 * j_ppm)) / (0.5 * lw_ppm)) ** 2)
)
mult = ferric_nmr.fit_1d_multiplets(ppm, spec, 4.03, 4.17, spectrometer_mhz=500.0)
print("Multiplet:", mult["label"], mult["couplings"])
```

## Interchange Helpers

All file-path parameters accept both `str` and `os.PathLike` (such as `pathlib.Path`):

- `read_nmrstar(path_or_text, entity=None, all_atoms=False)` / `write_nmrstar(path, data, header_comment=None)`
- `read_xeasy_prot(path_or_text)` / `write_xeasy_prot(path, data)`
- `read_xeasy_peaks(path_or_text)`
- `read_nef(path_or_text)`
