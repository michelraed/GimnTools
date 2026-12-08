# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

GimnTools: research toolkit for preclinical PET — sinogram building from PETSYS (hardware) and GATE (Monte Carlo ROOT) coincidence data, and **slice-wise 2-D** FBP/MLEM/OSEM reconstruction, plus a 3-D list-mode EM path. Not a validated full-3D/TOF/clinical system; do not describe it as one.

Import name is case-sensitive: `Gimntools.GimnRec` (distribution name `GimnTools`). The old 1.x `GimnTools.ImaGIMN` API does not exist here.

## Commands

```bash
pip install -e ".[dev,qt]"         # extras: qt (PySide6), cuda (numba-cuda), opengate
pytest                             # testpaths=tests, -q by default
pytest tests/test_doi.py::test_name
QT_QPA_PLATFORM=offscreen pytest tests/test_qt_desktop.py   # desktop tests, headless
python -m build && twine check dist/*
```

Entry points (pyproject `[project.scripts]`): `reconstruct_gate`, `reconstruct_petsys`, `gimntools_physics` (cli/), `gimntools_ui`/`gimntools_qt` (PySide6 desktop). Several tests `importorskip`/`skipif` on optional deps (PySide6, CUDA). Headless Linux may need `libegl1`/`libxkbcommon-x11-0` for Qt.

Release: CI (`.github/workflows/publish.yml`) publishes on GitHub release and requires tag `v<version>` to match pyproject. Version string is duplicated in `pyproject.toml`, `src/Gimntools/__init__.py`, `src/Gimntools/GimnRec/__init__.py` and README — keep them in sync. `PUBLISHING_PYPI.md` (Portuguese) has release steps.

## Architecture (src/Gimntools/GimnRec)

- `__init__.py` re-exports the public API **lazily** so missing optional deps never fail package import; keep new heavy imports inside functions/submodules.
- Sinogram building: `utils.coincidence_to_lor` / `sinogramer.py` / `systemSpace.py` (detector geometry from `detector_config`, `rotate_along`, angle maps). GATE ROOT reading lives in `gate_input.py` (`GateOptions` holds every `detector_config["gate_*"]` key; `read_gate_coincidences`/`gate_branch_map`), which renames GATE 10 branches (`PostPosition_X1`, `RunID1`, …) to the GATE 9.x names the rest of the code uses. Portable sinogram archives: `sinogram_io.py`.
- Core solver: `reconstructor.siddon_reconstructor` (FBP, MLEM, OSEM; `project`/`backproject` = public forward model and adjoint, used to simulate data; `for_volume`, `build_subsets`, `resolve_image_grid`). `examples/api_tour.ipynb` is the executed API tour on synthetic data — re-execute it after API changes (`nbclient`). Projectors in `projectors.py` (Siddon 2-D parallel beam, matched backprojector). `legacy=True` reproduces older MLEM/OSEM output.
- Detector response models plugged into EM: `detector_response.py` (matched slice-wise operators, PSF/DOI), `doi.py`, `analytical_response.py` (LUT fitting), `physical_response.py` (sparse operator from MC tallies), `filters.py` (ramp/cosine filters, PSF kernels, resampling), `normalization.py`.
- Library entry point: `reconstruct.reconstruct(entry, options)` with `RECON_DEFAULTS` (single defaults table; `PIPELINE_DEFAULTS` for the file pipelines), used by the desktop, `sinogram_entry` builds its input. `volume_io.py` writes MHD/NRRD/NPZ. `reconstruction_v2.process_file_v2` (the PETSYS/CLI pipeline; reuses `reconstruct` helpers; uses `calibration.py` joint COR/phi_offset fit; COR applied in projector geometry, encoder offset to angles; prompts and scaled background kept separate in Poisson EM). `corrections.py` = COR analysis.
- 3-D list mode: `listmode.py`, `listmode_response.py`, `listmode_psf.py`, `root_listmode.py`, `listmode_io.py`.
- Backends: `reconstruction_backend.reconstruction_accelerator("cpu"|"cuda")`; CUDA kernels (`cuda_reconstruction.py`) run in a subprocess via `cuda_worker.py` so native crashes cannot kill the GUI.
- Analysis/output: `quality_metrics.py`, `convergence*.py`, `iteration_history.py`, `phantoms.py`, `pseudo_simulator.py`, `dicom_export.py`, `volume_io.save_reconstructions` (MHD/NRRD via SimpleITK, NPZ with JSON metadata — NPZ must stay loadable with `allow_pickle=False`).
- `normalization.crystal_pair_coverage`: crystal-pair multiplicity per sinogram bin (0 = unmeasured). Sparse discrete-crystal PETSYS sinograms reach only ~20 % of bins; EM must get it as `norm_sino` (default in `process_file_v2` and the desktop) or unmeasured bins act as zero counts. OSEM raises rather than zeroing the image when a subset has no counts but nonzero sensitivity.
- `storage.py`: SQLite store shared by both GUIs (preferences, last settings); path override via `GIMNTOOLS_DB`. Columns `pesquisador`/`experimento` are kept in Portuguese for DB compatibility.
- Desktop: `ui/workspace.py` is the toolkit-free controller (`post(kind, payload)` queues GUI-thread messages drained via `_handle`; `guard()` for handlers; `set_sinogram`, `run_recon`). `ui/qt/` is the PySide6 view: `panels.PAGES` is the single page registry (sidebar, panel factory and session restore all read it), `window.py` (theme menu, log, status), `core.py` (`Var` with the Tk-variable API + `bind`, `Section`/`Form`, `Table`, `PlotView`, `debounce`, Tk-signature `filedialog`/`messagebox` shims), `theme.py` (light/dark palettes, QSS, SVG icons, `Theme.from_store`), and one module per page (`acquisition`, `reconstruction`, `em`, `profiles`, `nema`, `composer`, …). Panel values that are persisted live in `panel.fields` (a namespace of `Var`s) because attributes named like QWidget virtuals (`font`, `metric`, `geometry`…) crash PySide. The Tk interface was removed (see CHANGELOG, Unreleased).

Public API units: geometry in **mm**, projection angles in **degrees**; sinogram shape `(n_slices, n_radial_bins, n_angles)`.

## Project rules (from CONTRIBUTING.md)

- Scientific honesty: never claim a correction fixes an artifact without demonstration (synthetic phantom, known source, ground truth); separate measured effects from hypotheses in commits/docs.
- Changes to numerical output must be justified, recorded in `CHANGELOG.md` ("Unreleased"), and where feasible keep a `legacy=True`-style escape hatch.
- No fabricated data: examples generate clearly labelled synthetic data or require user files and fail loudly when absent. The repo intentionally contains no scanner datasets.
- All code/docs in English; NumPy-style docstrings; units in names (`fov_mm`, `sigma_bins`, `phi_offset_deg`); keep a file's existing formatting.
- Useful test invariants: projector adjointness `<Ax,y> == <x,Aᵀy>`, `build_subsets` partitions angles exactly once, legacy bit-for-bit reproduction, JSON config round-trips (`data_loaders.py`).
