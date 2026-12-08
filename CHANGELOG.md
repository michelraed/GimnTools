# Changelog

## Unreleased

- **Breaking:** the deprecated Tk desktop is removed: entry point `gimntools_tk` and modules `ui/app.py`, `em_panels.py`, `iteration_panel.py`, `pseudo_panel.py`, `dicom_panel.py`, `tk_analytical.py`, `appearance.py`, `selection.py`. Also removed: `pipelines.process_file` (legacy; use `reconstruct.reconstruct` or `process_file_v2`), `rendering.py`, `Sinogramer.fill_sino`/`get_sinogram`, `systemSpace.getGlobalPosition`, `quality_metrics.measure_triple_source`/`print_metrics_report`/`plot_metric_overview`.
- **New (library):** `Gimntools.GimnRec.reconstruct` (`reconstruct()`, `sinogram_entry()`, `RECON_DEFAULTS`) is the library entry point the desktop now uses; `gate_input.py` (`GateOptions`, all GATE 9/10 reading) and `volume_io.py` (`save_reconstructions`) split out of `utils.py`; GATE reading helpers moved from `utils` to `gate_input`.
- **Changed:** `coincidence_to_lor` normalizes `detector_config["data_from"]` (case-insensitive) and raises `ValueError` for an unknown value instead of printing and returning `(None, None)`; its mutable defaults are now `None`.
- **Changed:** `load_sinogram` returns the angles under `angles_deg` (was `angles_override`); `Workspace.set_sinogram(angles_deg=...)`.
- Numerical output of reconstruction is unchanged by this refactor (checked on synthetic data and on the GATE reader with a real ROOT file).

- **Changed (internal, desktop):** `Workspace.post(kind, payload)`, `guard()` (ValueError shown as its message, other errors with the traceback, both in the log), `tabs`, `idle` and `active_task` are public; `panels.FORMATS`; `PLANES`, `Panel` and `debounce` in `ui.qt.core`; `DesktopSession` takes its timer from `root.debounce`. Panel methods used across panels or by tests lost their underscore (`DetectorConfigForm.populate`, `build_async`/`build_worker`, `SinogramPanel.sync_cor_from_sino`, `nudge`, `PlotReconPanel.add_row` and friends, `PseudoSimulatorPanel.simulate`/`use`, ...). Removed `theme.contrast_ratio`/`relative_luminance` (now in the tests), `theme.ICON_NAMES`, `Table.item(option=)`. ValueErrors raised while building a sinogram now show a short message instead of a traceback. No change to numerical output.

- **Breaking (internal API):** `reconstruct._fbp_input`, `_fbp`, `_with_coverage` and `detector_response._doi_matrix` are now public (`fbp_input`, `fbp`, `with_coverage`, `doi_matrix`); the underscore names are gone. Removed unused `quality_metrics.measure_triple_source`, `print_metrics_report`, `plot_metric_overview`, `Sinogramer.fill_sino` and `Sinogramer.get_sinogram`. New `PIPELINE_DEFAULTS` holds `n_dist_out`, `angular_sigma` and `mlem_iters` (defaults of `process_file_v2` and the CLIs that `reconstruct` does not read; `RECON_DEFAULTS` stays the table of `reconstruct` options, so passing those keys to `reconstruct` is an unknown-option error as before); `PETSYS_OSEM_SUBSETS` (5) and `cli.CLI_MLEM_ITERS` (50) name the values that differ. `cli.add_recon_arguments` lost its `osem_subsets` argument (`reconstruct_petsys` uses `set_defaults`). Narrower `except` in the Gaussian ROI fit and the calibration covariance. New modules `crystal_geometry` (from `pseudo_simulator`, still re-exported there), `listmode_trace` (from `listmode`, still re-exported there); `EVENT_COLUMNS` lives in `listmode_io` (still importable from `listmode`). No numerical change.

- **Breaking:** `process_file_v2` no longer takes `coincidence_to_lor_fn`, `interpolate_distance_fn`, `smooth_angular_fn`, `siddon_reconstructor_cls`, `ramLak_fn`, `plot_stages_fn` or `plot_comparison_fn`; it calls the library functions directly and plots with `plot=True`. Grid rule, FBP preparation, FBP filter and crystal-pair coverage now come from `reconstruct.py` (`grid_kwargs`, `fbp_input`, `fbp`, `with_coverage`, new `parse_methods`); defaults for iterations, regularizer, PSF width, chunks and COR come from `RECON_DEFAULTS` (subsets 5 and 100 MLEM iterations stay as before). Numerical output unchanged. `reconstruct_gate` and `reconstruct_petsys` share their reconstruction options through `cli.add_recon_arguments` (same flags and defaults).

- **New:** GATE gantry angle of run 0 (`gate_start_angle_deg`, `reconstruct_gate --start-angle-deg`, **Angle of run 0** on the GATE page); run k is placed at start + k × step. Found with a user GATE 10 file whose two sources should lie on the x axis but reconstructed turned by 7.5° (half the 15° step): with start = 7.5° they reconstruct at (−7.40, +0.01) and (+7.37, −0.01) mm. A synthetic test with poses at exactly k × 15° reconstructs on the axis with start = 0, so the offset comes from the simulation's pose convention, not from GimnTools.

- **New:** warning (also in the desktop log) when `process_as='GeneralGlobalPosition'` is used with hits that keep the same transaxial direction in every run, i.e. detector-frame positions that this mode does not rotate. Found with a user GATE 10 file (fixed heads, object rotating about z): GeneralGlobalPosition filled 40 of 180 angle bins and gave a wrong image, while GateGlobalPositions with `rotate_along='z'` gave two compact sources at about ±7.3 mm.

- **Changed:** singles trees are recognised by regular expressions like coincidence trees, so GATE 9.x `Singles` (`globalPosX`, `time` in s, `energy`, `runID`, `crystalID`, `rsectorID`) and variant names are paired as well as GATE 10 singles (`PostPosition_X`, `GlobalTime` in ns). The window is converted to the recognised time unit (override with `gate_time_unit`); GATE 9.x crystal and sector IDs pass through to the CrystalID mode and identify the volume for same-volume rejection.

- **New:** GATE 10 position leaves named `PostPosition1_X` (hit number before the axis, as in GATE 10 files seen in practice) are recognised. Singles sorting gains opengate's `min_transaxial_distance` (`gate_min_transaxial_distance_mm`, `--min-transaxial-distance-mm`, **Min transaxial distance** on the GATE page) and `transaxial_plane`, which remove pairs inside one head. Checked on a user GATE 10 file (2 heads × 64 LYSO crystals, 12 positions): nearest-crystal assignment matched the GATE volume copy numbers for 100 % of hits, and singles sorted with a 4 ns window and a 40 mm cut gave 20 815 coincidences against 20 824 in the file's coincidence tree.

- **New:** the CrystalID mode accepts GATE 10 trees without crystal IDs (singles or coincidences): each hit is assigned to the nearest crystal centre of the configured geometry. The frame of the positions (detector frame or rotating with the gantry, ± pose) is not stored in the file, so the one with the smallest median distance is used and logged; a median distance larger than the crystal depth/pitch bound raises an error.

- **New:** GATE 10 singles trees (one single per row) are paired into coincidences inside GimnTools, following opengate's CoincidenceSorter with `multi_window=True`: time-sorted singles, a window opened by every single, same-volume pairs rejected (and same-run required). Window in ns (**Coincidence window**, `--coincidence-window-ns`, `gate_coincidence_window_ns`); policies `TakeAllGoods` and `RemoveMultiples`. Transaxial/axial cuts and the other opengate policies are not implemented.

- **New:** GATE leaves are recognised by regular expressions in the API, CLI and desktop: exact GATE 9.x names (GATE 9 manual, "Data output" 4.8.4), exact GATE 10 coincidence-sorter names (`PostPosition_X1`, `RunID1`, `TotalEnergyDeposit1`; `PostPosition` preferred over `PrePosition`), then close variants. Non-standard but recognisable names read without an explicit selection; an unrecognised hit position or (with several gantry positions) run ID raises an error naming the expected leaves.
- **New:** GATE leaf selection. **Tree leaves** on the GATE page lists the leaves of the chosen tree (hit positions, run ID, energies, crystal and head IDs) with the recognised ones preselected; the API takes `detector_config["gate_branches"]`. Without a run leaf the coincidences form one pose. The separate **GATE version** field left the page (`gate_version` remains in the API and CLI).
- **New:** selectable GATE coincidence tree (`detector_config["gate_tree"]`, `reconstruct_gate --gate-tree`, **Coincidence tree** on the GATE page); a missing tree raises an error listing the trees in the file.

- **New:** the CrystalID mode works with user-named leaves: **Tree leaves** also offers crystal index and head/rsector ID for each hit (`crystalID1/2`, `rsectorID1/2` roles). In CrystalID mode those four are required and positions are not read. GATE 10's own volume identifier (`PreStepUniqueVolumeID`, a string) is not parsed, because its format is not documented.

- **New:** GATE 10 (opengate) `Coincidences` trees are read alongside GATE 9.x (`detector_config["gate_version"]` = `auto`/`9`/`10`; `reconstruct_gate --gate-version`; GATE version on the desktop GATE page). `PostPosition_*1/2` map to `globalPos*1/2`, `RunID1` to `runID` and `TotalEnergyDeposit1/2` to the list-mode energies. The `CrystalID` mode is refused for GATE 10 (no crystal/sector IDs) and a missing `RunID1` gives an explanation. Verified with synthetic trees (same sinogram and list mode as the GATE 9.x equivalent); not yet with real GATE 10 output.

## 2.2.0 — 2026-11-29

### Reconstruction accuracy (numerical results change; see `legacy`/opt-out flags)

These changes follow an audit with measured PETSYS point-source sinograms
(15 radial × 180 angle bins from 12 gantry positions) and synthetic phantoms.

- **Fixed:** OSEM could return an all-zero image. Subset sensitivities were floored at `1e-9`, which defeated the `sens > 0` guard: a subset whose angle columns are all unmeasured multiplied every pixel by `0/1e-9`. On the PETSYS files above, 5 and 10 subsets (the `process_file_v2`/CLI default is 5) produced empty images. The floor now applies only with `legacy=True`; pixels no subset sees stay at 0; and OSEM raises a `ValueError` instead of erasing the image when a subset has counts nowhere but nonzero modelled sensitivity.
- **New:** `normalization.crystal_pair_coverage` counts the crystal pairs (over gantry poses) that bin into each sinogram bin, with the same binning as the measured data. Only 589 of 2700 bins are reachable in the PETSYS acquisition above. MLEM/OSEM in `process_file_v2` (`model_coverage=True`; `reconstruct_petsys --no-coverage` opts out) and in the desktop (**Treat bins no crystal pair reaches as unmeasured**, on by default) now use it as `norm_sino`, so unreached bins are unmeasured rather than zero counts. On the centred-source file this lowered the per-bin deviance from 928 to 9 and removed a false secondary peak (44 % of maximum); the remaining single peak is wider in x (FWHM 4.9 mm against 1.3 mm for the split peak, MLEM 50 iterations, 0.5 mm voxels), and the true resolution of this acquisition has not been independently measured. It is an acceptance count, not a measured flood: per-pair efficiencies are not modelled.
- **Changed:** `filters.make_psf_kernel` uses the discrete Gaussian `exp(-t) I_n(t)`, whose variance equals the requested one at any width. The point-sampled kernel (`legacy=True`) gave an effective 0.81 mm for a requested 1.5 mm FWHM on 1.79 mm bins; widths of several bins are unchanged.
- **Desktop default grid:** new grid mode **sampled field** (FOV = sinogram radial span, voxel 0.5 mm) is the default. With the acquisition FOV (70 mm) and a 26.9 mm radial span, EM placed spurious maxima in image corners that only a few angles see; the former default `sinogram` mode gave 4.7 mm voxels that snapped source positions to the grid. The desktop log now warns when the FOV exceeds the sampled span, when the voxel is coarser than the radial bin, and when FBP is used on a sinogram with unmeasured bins.
- **Known limitations found by the audit (not changed here):** PETSYS radial bin centres (1.792 mm) do not coincide with the 1.68 mm LOR lattice of a 3.36 mm-pitch head, so line positions carry up to 0.78 mm binning error (about 7 % radial magnification in a synthetic test); the conventional and DOI-aware models disagree by about 2 mm on source position because they treat the stored PETSYS bin offsets differently; a constant `cor_mm` cannot represent a head-frame offset in a sinogram folded into [0°, 180°); FBP assumes uniform angular sampling and is unsuitable for these sparse sinograms. Each needs a design decision and independent validation with sources at known absolute positions.

### Python API

- `siddon_reconstructor.project(image, angles_deg, psf_kernel=None)` and `.backproject(...)`: public forward model and exact adjoint for a slice or a volume, using the reconstruction geometry (no numerical change; they wrap the existing operators).
- `Gimntools.GimnRec` exports, lazily, the grid, projector, filter, normalization, COR, phantom, pseudo-simulator, list-mode, metric, convergence and I/O functions (37 names in `__all__`).
- `examples/api_tour.ipynb`: executed tour on synthetic data covering every reconstruction path; `tests/test_public_api.py` checks the exports and the projector adjointness.

### Desktop

- **New PySide6 desktop** (`gimntools_ui`, alias `gimntools_qt`; install `GimnTools[qt]`). Native Qt widgets with a workflow sidebar, light, dark and follow-system themes whose colours are applied consistently to widgets, popups, icons and Matplotlib figures (text contrast checked in tests), line icons drawn for the application, selectable interface font, a status bar with a busy indicator and a collapsible log. Scientific code paths of every page are unchanged; panel state is shared through the toolkit-free `ui/workspace.py`.
- **Deprecated:** the Tk desktop, now `gimntools_tk`. It is frozen and will be removed in 3.0. **Removed:** the VTK-over-Tk launcher (`ui/qt_app.py`); the `qt` extra no longer installs `vtk`.
- `ui/session.py` no longer imports `tkinter` at module load.

### Earlier unreleased changes

- **Breaking:** `calibration.load_calibration` rejects a file missing `dx_cor_mm`, `dy_cor_mm` or `phi_offset_deg`, or holding a non-finite value. A misspelled key previously meant a silent zero correction. Write `0.0` explicitly for no correction.
- **Breaking:** `coincidence_to_lor` returns `(sinogram, None)` unless `return_events=True`; the per-event DataFrame cost 24 bytes per event and no pipeline used it.
- GUI ROI FWHM now uses the shared `quality_metrics.fwhm_by_bins(baseline="zero", parabolic_peak=True)`; `roi_box_mask`/`roi_metrics` moved to `quality_metrics`.
- `reconstruct_petsys --rays-per-bin` rejects invalid values (as `reconstruct_gate` already did) instead of silently using `auto`.
- Removed unused `conf.py`, `sinogramer.generateRsectorAngle`, `Sinogramer.get_slice_seg`, `data_loaders.get_coincidence_loader`/`get_pipeline_functions` and `utils.salvar_reconstrucoes_mhd`.
- Tk GUI tests are skipped when `tkinter` is unavailable.

## 2.1.0

- Added optional depth-of-interaction modeling and spatially varying PSF for MLEM and OSEM in PETSYS and GATE.
- Added GUI and CLI controls, LUT validation, and detector response provenance in exports.
- Added synthetic numerical verification and a point-source benchmark. Scanner-specific validation requires independent calibration data.

## 2.0.0 — Public release

- Unified PyPI distribution name: `GimnTools` (previous internal distribution name `GimnToolsV2`).
- The importable namespace remains `Gimntools.GimnRec` (case-sensitive on Linux).
- **Breaking change:** GimnTools 2.0.0 targets preclinical PET reconstruction (PETSYS/GATE). It does not preserve the complete `GimnTools.ImaGIMN` API from PyPI version 1.0.0.0. Users requiring older APIs should pin `GimnTools==1.0.0.0`.
- Numerical, statistical and geometrical fixes described in the 0.4.3 development changelog.
- Scanner-specific experimental validation is pending.


## 0.4.3 — 2026-10-15 — revisão estatística, geométrica e de integridade

- Separação explícita dos prompts e do fundo aditivo no MLEM/OSEM. `--background-scale` obrigatório na CLI PETSYS.
- Calibração COR e encoder integrada à geometria, sem alterar bins medidos de EM. A função de reamostragem angular auxiliar agora respeita a paridade de 180 graus.
- Rebin radial e suavização angular limitados ao ramo FBP (CLI PETSYS/GATE, GUI); nova seleção real de algoritmos em PETSYS.
- Correção da grade retangular de SiPMs e do mapeamento CrystalID parametrizado; suporte a `runID` não consecutivo no GATE.
- Regras estritas para dimensões de hardware, intervalos de energia e parâmetros inválidos.
- Metadados NPZ sem objetos serializados. Para abrir: `np.load(..., allow_pickle=False)` e `json.loads(str(f['geometry_json']))`. **Incompatibilidade intencional** com o antigo formato NPZ `geometry` de objeto Python.
- Métricas FWHM cartesiana e em eixos principais separadas.
- Isolamento mais robusto de aquisições e resultados assíncronos da GUI; importação sob demanda de dependências ROOT e SimpleITK.
- Regressões expandidas e documentação de escopo científico.

**Avisos de compatibilidade**: novos resultados iterativos podem diferir materialmente dos anteriores, em especial com fundo, interpolação, suavização e offsets calibrados. Essa diferença é intencional. Reprocessar datasets anteriores e registrar versão, flags, calibrações e parâmetros antes de comparar valores.

## <= 0.4.2

Código de base distribuído anteriormente pelo projeto. Ver documentação no histórico original.
