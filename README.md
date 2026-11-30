# GimnTools

**Research-oriented small object PET reconstruction — PETSYS and GATE**  
**Version:** 2.2.0 · **Python:** 3.10+ · **License:** MIT · **Author:** Michel David Raed

GimnTools is an open-source Python toolkit for creating sinograms from
coincidence events and reconstructing **slice-wise 2-D PET images** from
rotating-detector PET acquisitions. It supports experimental **PETSYS** data
and **GATE** Monte Carlo simulation ROOT files, with a Python API, terminal
commands and a PySide6 (Qt) desktop interface.

> **Scientific status:** Research software. The included numerical and GUI
> regression tests do not prove scanner-specific accuracy, quantitative
> activity calibration, NEMA compliance or fitness for clinical diagnosis.
> This is a slice-wise reconstruction framework, **not** a validated full-3-D,
> oblique-LOR or time-of-flight PET reconstruction system.

## Compatibility with GimnTools 1.x

**Major-version compatibility warning:** Version 2.0.0 replaces the previous `GimnTools` distribution (1.0.0.0) with a PETSYS/GATE reconstruction toolkit. The old `GimnTools.ImaGIMN` Python API is **not** included. Existing users who depend on that API should remain on `GimnTools==1.0.0.0` until their code is migrated. Python imports for this version are case-sensitive: `Gimntools.GimnRec`.

## Features

- PETSYS coincidence-to-LOR processing and GATE ROOT event processing.
- Sinogram creation with configurable detector geometry, angle maps, crystal
  dimensions, rotation axes, energy windows and discretization.
- Siddon ray-tracing projector and matched backprojector.
- **FBP**, **MLEM** and **OSEM**, selectable individually or together.
- Additive nonnegative background model for PETSYS MLEM/OSEM; measured prompt
  count bins remain unchanged by interpolation and angular smoothing.
- Geometric centre-of-rotation (COR) / encoder-angle correction in projector
  coordinates, with support for a joint PETSYS calibration JSON.
- Optional radial PSF model, image-space Gaussian smoothing, geometric
  sensitivity normalization and configurable image matrix / voxel size.
- MHD and NRRD export through SimpleITK; NPZ arrays and JSON metadata.
- Graphical workflow including sinogram display, reconstruction, image views,
  image profiles and spatial-resolution analysis.

## Requirements

Python **3.10 or newer**; supported scientific dependencies are installed by
`pip`: NumPy, SciPy, Pandas, Matplotlib, Numba, uproot and SimpleITK. A C/C++
compiler is usually unnecessary when compatible prebuilt dependency wheels
exist. Initial calls to Numba-accelerated reconstruction can take longer
because kernels are JIT compiled.

The desktop interface needs the optional Qt dependency:

```bash
python -m pip install 'GimnTools[qt]'
```

On headless Linux servers use the CLI. Minimal Linux images may also need the
system libraries Qt loads at start-up (for example `libegl1` and
`libxkbcommon-x11-0` on Debian/Ubuntu).

## Install

**From PyPI, after publication** (the uploaded wheel is already installable
locally even if the PyPI project does not exist yet):

```bash
python -m pip install GimnTools==2.2.0
```

**From the project directory** (editable development checkout):

```bash
python -m pip install -e .
```

**From the wheel** distributed in this release:

```bash
python -m pip install ./dist/gimntools-2.2.0-py3-none-any.whl
```

We recommend an isolated environment to avoid incompatible scientific
library versions:

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .

# Windows PowerShell (run from the repository root)
# py -3 -m venv .venv
# .\.venv\Scripts\Activate.ps1
# python -m pip install --upgrade pip
# python -m pip install -e .
```

Confirm that the package and scripts are installed:

```bash
python -c "from Gimntools.GimnRec import __version__; print(__version__)"
reconstruct_gate --help
reconstruct_petsys --help
gimntools_ui   # optional: requires a graphical desktop and GimnTools[qt]
```

> Distribution/project name: `GimnTools`. **Python import is case-sensitive:**
> `Gimntools.GimnRec`. Console scripts: `reconstruct_petsys`,
> `reconstruct_gate`, and `gimntools_ui`.

## Quick start: Python API

```python
import numpy as np
from Gimntools.GimnRec import siddon_reconstructor

# A real sinogram with axes (slice, radial_bin, angle_bin).
# Replace this array with your measured or simulated sinogram.
sino = np.zeros((1, 64, 12), dtype=np.float64)
sino[0, 32, :] = 100.0  # synthetic input ONLY: not scanner data

# Acquisition convention must match the scanner / simulator.
angles_deg = (np.arange(sino.shape[2]) + 0.5) * (180.0 / sino.shape[2])

rec = siddon_reconstructor.for_volume(
    sino, n_img=64, voxel_mm=0.42, sino_range_mm=26.88,
)
volume = rec.osem(
    angles_deg, iterations=3, subsets_n=3,
    regularization_every=0,
    verbose=False,
)
print(volume.shape, rec.geometry())
```

This intentionally simplistic artificial input is only a smoke-test; it is
**not** a physically realistic PET acquisition or a validation phantom.
All reconstruction geometry must be expressed in **millimetres** and physical
projection angles in **degrees** at the public API boundary.

### Simulating data and the full API

`siddon_reconstructor.project` and `.backproject` expose the forward model and
its exact adjoint with the reconstruction geometry (grid, COR, rays per bin,
optional radial PSF), so synthetic data can be generated with the same
operator that reconstructs it:

```python
sim = siddon_reconstructor(np.zeros((1, 96, 72)), sino_range_mm=64.0,
                           n_img=128, voxel_mm=0.5, verbose=False)
expected = sim.project(image_128x128, angles_deg)      # noise-free counts
counts = np.random.default_rng(0).poisson(expected * scale)
```

`examples/api_tour.ipynb` is an executed, end-to-end tour on synthetic data:
phantoms, projection and the adjoint test, detector blur, background and
Poisson noise, FBP/MLEM/OSEM, PSF modelling, regularization, convergence
metrics, unmeasured bins, centre-of-rotation estimation, image-grid choices,
MHD/DICOM export and 3-D list mode from the pseudo-simulator. The public names
are listed in `Gimntools.GimnRec.__all__` and import lazily.

### Geometry and conventions

- Sinogram shape: `(n_slices, n_radial_bins, n_angles)`.
- `sino_range_mm`: total physical radial extent of the sinogram bins.
- `n_img`, `voxel_mm`: output matrix width and in-plane voxel size.
- Reconstruction FOV: `n_img * voxel_mm` when both are supplied.
- `rays_per_bin`: optional sampling of sub-rays within each radial bin.
- `cor_mm`: constant radial axis offset. PETSYS can also use calibrated
  angular-dependent `dx_cor_mm`, `dy_cor_mm` and `phi_offset_deg`.
- Rotation axes depend on `detector_config['rotate_along']`; raw ROOT branch
  conventions and detector mapping must match the corresponding acquisition.

## Command line: GATE

```bash
reconstruct_gate \
  --measurement /path/to/simulation.root \
  --detector-config examples/CONFIG_GATE/detector_config_gate.json \
  --detectors-angles examples/CONFIG_GATE/detectors_angles.json \
  --rsectors examples/CONFIG_GATE/rsectors_gate.json \
  --process-as GateGlobalPositions \
  --methods osem \
  --n-img 128 \
  --osem-iters 10 --osem-subsets 4 \
  --gauss-every 0 \
  --save-format nrrd --output-dir ./output_gate --no-plots
```

GATE modes include `CrystalID`, `GateGlobalPositions`,
`GeneralGlobalPosition`, and `PaulGlobalPosition` as available in the relevant
branch schema. Override `--rotate-along x|y|z` only when it matches the
simulation geometry. Discover options with `reconstruct_gate --help`.


### GATE 9.x and GATE 10 ROOT files

Both GATE versions are read. Choose the coincidence tree with
`detector_config["gate_tree"]`, `reconstruct_gate --gate-tree` or
**Coincidence tree** on the GATE page (default `Coincidences`; GATE 10 lets the
simulation name it, and the desktop lists the trees of the selected file and
asks when there are several).

Leaves are recognised by regular expressions, in this order:

1. GATE 9.x names from the GATE 9 manual ("Data output", 4.8.4):
   `globalPosX1…Z2`, `runID`, `energy1/2`, `crystalID1/2`, `rsectorID1/2`;
2. GATE 10 coincidence-sorter names (opengate appends `1`/`2` to each single
   attribute): `PostPosition_X1…Z2`, `RunID1`, `TotalEnergyDeposit1/2`
   (`PostPosition` is preferred over `PrePosition`);
3. close variants from user scripts (case, `_1`, `pos_x1`, `Run_ID`, …).

`detector_config["gate_version"]` (`"9"`/`"10"`, CLI `--gate-version`)
restricts the search to one version's exact names. The **Tree leaves**
section lists every leaf of the tree with the recognised ones preselected, so
any other naming can be chosen by hand (`detector_config["gate_branches"]` =
`{role: leaf}` in the API). For GATE 10:

- record `RunID` in the hits/singles attributes; each run (one entry of
  `sim.run_timing_intervals`) is treated as one gantry position, as `runID`
  is in GATE 9.x. Without a run leaf all coincidences form one position;
- `CrystalID` works without crystal ID leaves: each hit position is assigned
  to the nearest crystal centre of the configured detector (group the
  `DigitizerAdderActor` by crystal so positions lie inside the crystal); the
  log reports the frame used and the median distance. Crystal and head ID
  leaves can also be mapped, or a global-position mode used;
- run k is placed at **Angle of run 0** + k × step (`gate_start_angle_deg`,
  default 0). If symmetric sources come out turned by half a step, the
  simulation placed its poses mid-interval: set the start angle to that offset;
- positions are read as Geant4 world coordinates in mm, and list-mode
  energies follow the selected unit (MeV by default).

**Singles trees.** A tree with one single per row — GATE 10
DigitizerAdderActor output (`PostPosition_X`, `GlobalTime` in ns,
`TotalEnergyDeposit`, `PreStepUniqueVolumeID`, `RunID`), the GATE 9.x
`Singles` tree (`globalPosX`, `time` in s, `energy`, `runID`, `crystalID`,
`rsectorID`) or close variants, recognised by regular expressions — is paired into
coincidences by GimnTools, following opengate's `CoincidenceSorter`
(`multi_window=True`): singles sorted by `GlobalTime` (ns), a window opened by
every single, pairs within the window taken, pairs in the same volume (and,
here, the same run) rejected. Set the window with **Coincidence window** on the
GATE page, `reconstruct_gate --coincidence-window-ns` or
`detector_config["gate_coincidence_window_ns"]`; policies `TakeAllGoods`
(GATE 10 default) and `RemoveMultiples` are available, and opengate's
`min_transaxial_distance` (**Min transaxial distance**,
`gate_min_transaxial_distance_mm`) removes pairs inside one head. The axial
distance cut and the other opengate policies are not implemented.

The GATE 10 recognition follows the opengate coincidence-sorter source and has
been checked with synthetic trees only; confirm it with your own GATE 10
output before relying on it.

## Command line: PETSYS

```bash
reconstruct_petsys \
  --measurement /path/to/prompts.root \
  --background /path/to/background.root \
  --background-scale 1.0 \
  --detector-config examples/CONFIG_PETSYS/detector_config_petsys.json \
  --detectors-angles /path/to/measured_detector_angles.json \
  --rsectors examples/CONFIG_PETSYS/rsectors_petsys.json \
  --calibration /path/to/measured_calibration.json \
  --methods osem \
  --n-img 128 \
  --osem-iters 10 --osem-subsets 4 \
  --gauss-every 0 \
  --save-format mhd --output-dir ./output_petsys --no-plots
```

`--background-scale` must represent the physically justified scaling from
background acquisition to prompt acquisition (e.g. `T_prompts / T_background`
if acquisition conditions and estimator permit simple time scaling).
**Do not simply subtract a background histogram for MLEM/OSEM.** These
algorithms use the nonnegative prompt count histogram and include the
background estimate **additively** in the forward model. Background
uncertainty is not propagated by the implemented likelihood.

The PETSYS `calibration_TEMPLATE_DO_NOT_USE_FOR_REAL_DATA.json` is a schema
example with zero offsets, **not** a calibration of any scanner. Determine
COR and encoder offsets from a proper source/phantom calibration before
quantitative processing. Sample detector mappings and hardware dimensions
must be replaced with actual acquisition values.

### Physical and statistical limitations

The iterative model is based on independent Poisson prompt bins:

\[
Y_i \sim \operatorname{Poisson}(\mu_i),\qquad
\mu_i = n_i (Hx)_i + b_i,\qquad x_j\ge 0.
\]

Here `H` is the geometric projector (optionally with an approximate radial
PSF), `n_i` is a per-bin normalization factor and `b_i` is a background
estimate in prompt-equivalent counts. Using `norm_sino = 1` implicitly
assumes unit response and does **not** produce absolute activity units.

For FBP, a linear background-subtracted sinogram may be used. Optional
radial rebinning and angular smoothing are confined to the FBP branch,
because preprocessing count bins as continuous intensities generally breaks
independent-Poisson assumptions for EM reconstruction. The PSF here is an
**approximate 1-D radial model**, not a full spatially varying detector
response. Image smoothing during EM is heuristic regularization, not an
unpenalized MLE solution. OSEM with several subsets does not generally
provide monotonic whole-cycle log-likelihood ascent.

The project does **not** provide independently validated scanner-specific
corrections for attenuation, scatter, randoms, absolute normalization,
dead time, TOF, or full 3-D oblique LOR geometry. Preserve raw data and
reconstruction metadata for reproducibility.

## GUI

```bash
gimntools_ui
```

Optional MLEM/OSEM detector response models include DOI and spatially varying PSF, independently or combined. See the [detector response guide](docs/detector_response_geometry.md) for acquisition requirements and the GATE LUT format.

Run `gimntools_ui` (or its alias `gimntools_qt`) for the PySide6 desktop.
Pages are grouped in the sidebar in workflow order: acquisition (GATE,
PETSYS), sinogram, reconstruction (sinogram, list mode, convergence,
iterations), analysis (NEMA resolution, figure composer), DICOM export and
tools (pseudo-simulator, saved profiles). Use the appearance button at the
top right to follow the system theme or choose **Light** or **Dark**, and to
pick the interface font. The log can be hidden with **Ctrl+L**.
The desktop stores its preferences, last page, acquisition and
reconstruction settings, and the last folder for each type of import or
export in the SQLite database. Set `GIMNTOOLS_DB` to the path of an existing
database to share it across installations.

> **Deprecated:** the Tk interface (`gimntools_tk`, module
> `Gimntools.GimnRec.ui.app`) is frozen, receives no fixes and will be
> removed in GimnTools 3.0. The former VTK-over-Tk launcher has been removed.

Desktop pages support GATE and PETSYS input, sinogram visualization, EM/FBP
reconstruction, orthogonal display, profile analysis and FWHM analysis.
Loading or acquisition changes should be checked before exporting results.
The **DICOM series** page exports the selected reconstruction as one PET DICOM
series. Enter a study name and choose an equipment name, which defaults
to `GIMN_PET`. The series stores the volume spacing and orientation, and
uses a common linear rescale for unitless reconstructed intensities.

Use **Build multiple ROOTs…** on the corresponding acquisition page
to build several sinograms in one batch. PETSYS reads the distinct positions
from `angleGantry_1`. GATE counts the recorded `runID`s and retains the
configured step to map those IDs into angles. Names include `_rotang_<n>`.
Use **Threads** (0 = automatic) on the GATE page to control sinogram workers.
Automatic mode uses up to four threads for geometry batches. The GATE
CLI exposes the same control as `--sino-threads`.
On the **Sinogram** page, use **Save…** to export one or more
portable NPZ files and **Load…** to open them. The archives carry
counts, acquisition metadata and calibration, so they can be reconstructed
without the ROOTs. On the **Reconstruct** page, **Batch…** applies the selected image grid
and method to the selection in sequence, preserving each sinogram's detector
setup and COR.

### 3D list mode and convergence

On the **List mode** page, select an NPZ with an `events` matrix
of shape `(N, 8)` or eight one-dimensional arrays named
`x1, y1, z1, E1, x2, y2, z2, E2`. Positions are in mm and energies are
in keV. Use a single common XYZ object frame. For endpoints still in the
scanner frame, add one `gantry_deg` per event and an optional scalar
`rotation_axis` (`x`, `y` or `z`, default `z`). The importer rotates
both endpoints by the negative gantry angle. Enter the reconstruction grid
and its centre in the same physical frame. One subset runs 3D LM-MLEM;
more runs LM-OSEM with deterministic randomized event subsets. The 3D rays
are projected directly from their two endpoints.

For quantitative relative efficiency, include either a nonnegative
`sensitivity` volume in `(z,y,x)` order, matching the entered grid, or
independent `normalization_lors` in the same object frame as an `(N,6)`
array of XYZ endpoint pairs with optional `normalization_weights`.
Without calibration the reconstruction assumes uniform sensitivity on
illuminated voxels. The optional energy window applies to both hits.

Use **Select NPZ batch...** to choose multiple list-mode acquisitions,
then **Reconstruct batch...** to apply the same EM and grid settings to
each. The queue shows each file's progress. Each file retains its own
detector geometry and acquisition poses. Both launchers remember the
**Backend** setting for sinogram and list-mode reconstruction in the
same SQLite database. CUDA is optional and requires a compatible
NVIDIA driver. From a checkout, install `python -m pip install -e '.[cuda]'`.
See the [CUDA and profiling guide](docs/RECONSTRUCTION_PERFORMANCE.md).

With independently simulated or measured crystal-pair tallies, use
**Use physical crystal-pair matrix** to load the response and
sensitivity together. A companion `acquisition.physical.npz` can be
discovered next to `acquisition.npz`. This is available for discrete
PETSYS and GATE crystal readout in list mode. The
[calibration guide](docs/DETECTOR_RESPONSE_LUT.md) covers the
`gimntools_physics` CLI and compatible acquisitions.

### Pseudo-simulator

Select **Pseudo-simulator → Phantom** to design a Derenzo, IEC-inspired
or homogeneous cylinder. Set the body dimensions, the Derenzo sector count
and one rod diameter per sector, or enter an IEC sphere diameter list.
Derenzo sectors are equal by default. To use different widths, enter one
angle per sector totalling 360°. The default Derenzo layout leaves a
1.5 mm rod-free radius at the centre and at least 1 mm between rods in
different sectors. Both distances can be changed. Insert and background
activity concentrations are independent. For example, insert activity 4
with background activity 1 gives 4:1, and background activity 0 gives a
cold background. Preview shows the central cross-section.

In **Acquisition**, select the live GATE or PETSYS detector setup, the
primaries per step, optional scan overrides and a random seed. The run
rotates the source between batches. With the default plan, GATE uses the
configured runs with step size 360° / (heads × runs), and PETSYS uses the
configured angular coverage and pose count. The detector model uses the
mapped head angles, front distance, depth, material, face width, pitch and
pixel layout. It traces ideal back-to-back 511 keV photons and samples the
first crystal interaction, including inactive gaps. It models geometry
and crystal efficiency without scatter, random coincidences, or electronics.
**Match acquisition** saves the PETSYS readout position or the GATE hit
position according to its configured position mode.

**ROOT to list mode** reads the original GATE or PETSYS coincidence tree
in batches and exports the recorded events. PETSYS uses the recorded
gantry angle, corrected energy and SiPM coordinates. GATE uses a recorded
pose branch when available or the recorded run IDs with their configured
angular step. Custom branches can specify degrees or radians. A GATE file
may also supply object-frame global positions instead of crystal centres.
The GATE energy unit defaults to MeV. **Export multiple ROOTs...** writes
one NPZ per input and sends the completed outputs to the list-mode queue.
Binned sinograms have already lost individual hit pairs and energies.

Both exports contain `events`, `pose_deg`, `step_index` and `metadata_json`.
The coordinates are already in the object frame, with XYZ aligned to the
two sinogram plane axes and the slice axis. Use **Open in List mode** to
send the exported NPZ to Reconstruction.

List-mode reconstruction automatically uses the scanner and poses saved in
pseudo-simulator archives, including existing ones. For segmented readout
positions it integrates the candidate rays through the active volumes of
both crystals, accounting for interaction depth and attenuation. The same
operator and its transpose handle projection and backprojection. Sensitivity
includes the exposure of all detector pairs at each pose, including pairs
that recorded zero coincidences. The reconstruction uses the chosen voxel
grid and the scanner geometry independently of the simulated phantom.
Exact interaction positions use Siddon rays with the simulated scanner
sensitivity.

Segmented PETSYS coincidence exports and GATE CrystalID exports use the
same matched list-mode crystal projector. PETSYS uses verified channel
alignment from the ROOT export, or verifies the complete translated
coordinate lattice in older NPZ archives. The alignment translates the
physical crystal volumes used by both projection and sensitivity. The
poses come from the archive. ROOT data use equal pose exposure unless
explicit positive `exposure` values are saved in all pose records.
**PETSYS radius override (mm, optional)** applies a corrected physical bore
radius while decoding the positions using their original export radius.
Use **Use detector geometry saved in NPZ** to select the crystal response
or direct endpoint projection. ROOT archives with continuous global hit
coordinates already use direct endpoints.

The scanner calculation samples each crystal pair independently to avoid
periodic sampling errors on the detector lattice. List-mode sensitivity
support defaults to 1% of peak for modeled detector geometry. A percentage of zero
keeps all positive measured support. The desktop also uses the cylinder
stored with a simulated phantom by default. **Use simulated phantom
cylinder when available** controls this independent spatial prior.

**Residual spatially variant PSF** applies an image-space response before
the list-mode projection. Its transpose is applied to the backprojection
and voxel sensitivity in LM-MLEM and LM-OSEM, including convergence
sweeps. **3D Gaussian field** accepts separate central XY and Z FWHM in mm
and a peripheral increase in percent. These settings describe residual
blur, ideally measured with point sources. The variation is scaled by the
saved detector field, or the image field for plain endpoint archives.
**Calibrated LUT** accepts nonnegative unit-sum kernels indexed by
`(y, x, dy, dx)` with axes `x_mm, y_mm, dx_mm, dy_mm`, or by
`(z, y, x, dz, dy, dx)` with additional `z_mm, dz_mm` axes. Positions and
offsets use the list-mode object frame in mm. Include scalar
`provenance` and `doi_included=False` for a residual kernel. Sinogram
LUTs with DOI or per-bin reference factors include response terms already
modeled by the list-mode crystal projector.

### Convergence

The **Convergence** page runs selected EM checkpoints for a
sinogram or the current list-mode NPZ. The matrix and voxel size can be
set directly in this tab. Leave them blank to use the existing grid.
Select iterations and subsets, then compare percent contrast, background
coefficient of variation (CV), and contrast-to-noise ratio (CNR). The tool
detects source positions in a short MLEM reference and keeps the same source
and local background ROIs across checkpoints. **Background noise** in
**Chart** selects the robust CV, the classical CV, or both. Classical CV
is 100 times the sample standard deviation divided by the arithmetic mean
of all background ROI voxels. The background shell keeps a transverse
clearance of 3 mm from the edge of every detected source ROI in all slices.
Adjust **Background gap (mm)**
in **Sweep** and inspect the resulting masks in **Iterations & ROIs**.
Robust CV applies the same formula after
clamping values to the 5th and 95th percentiles when the ROI contains at
least 12 voxels. A nonpositive mean or fewer than two voxels gives an
undefined CV. Contrast and CNR continue to use the robust statistics.

**Run batch…** sweeps several loaded acquisitions together and opens their
comparison. **Compare results…** combines existing sweeps. The figure places
contrast, CNR and the selected CV measures in rows with a shared Y scale per
metric and one column per result. The **Chart** controls change axes, colours,
typography and line style. CSV exports include both CVs, and comparison
exports also identify the acquisition on each row. The suggested checkpoint
minimizes subset updates among settings within 95% of the best median
normalized CNR on the first case tested.

**Iterations & ROIs** shows the actual images after individual subsets
and iterations when **Record iteration images** is enabled. It also
displays the exact source and background masks over the MLEM reference
used for the measurements. Choose a plane and slice and export a PNG,
PDF or SVG. The reference and iteration images are temporary for the open
session.

The **Sinogram** COR estimator fits a radial constant and two sinusoidal
terms for unknown object position. It reports how the constant changes
when leaving out angular blocks. For sinograms, **Compare estimated COR**
reconstructs with both the saved and estimated values on the same ROIs.
Bias from angular acceptance or truncation can remain. The analytical
GUI model's **Min sensitivity** defaults to 0.5% of peak modeled
sensitivity in `auto`, limiting unstable updates in weakly covered voxels.
The explicit value `0` keeps all voxels in the model support.

The desktop needs an available graphical display. First Numba compilation can be
slow. In case of GUI problems, first reproduce the computation with the CLI.

## Outputs and data provenance

- `*.mhd` + `*.raw` or `*.nrrd`: reconstructed image data via SimpleITK.
- `*.npz`: NumPy arrays (including raw/FBP sinograms, reconstructed arrays
  and JSON-encoded metadata depending on workflow).
- `geometry_json` and (where provided) `calibration_used_json` are text
  arrays, not Python object pickles. Read with:

```python
import json
import numpy as np

with np.load('output.npz', allow_pickle=False) as d:
    geom = json.loads(str(d['geometry_json']))
    print(geom)
```

These keys are applicable to newly generated NPZ outputs; specific keys and
file names depend on the selected CLI/pipeline. Record software version,
scan duration, energy window, binning, calibration, background scale, matrix,
voxel size, algorithm, iterations, subsets and all post-processing options.

## Testing

For contributors with the source checkout:

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/ -q
```

Desktop tests run headless with Qt's offscreen platform (install
`GimnTools[qt]`; they are skipped without PySide6):

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q
```

Tests of the deprecated Tk interface are skipped when `tkinter` is missing.

The prior repaired codebase reported **183 passing automated tests** using a
virtual graphical display. That is a historical regression result and not
an assertion of scanner-specific quantitative validation. Re-run the suite
with your environment and dependencies before any tagged publication.

## Repository tree

```text
GimnTools/
├── pyproject.toml               # build metadata, dependencies and CLI entry points
├── README.md                    # complete technical user guide
├── LICENSE, NOTICE              # MIT terms and scientific attribution request
├── CITATION.cff                 # machine-readable publication citation
├── CODE_OF_CONDUCT.md           # participation and moderation policy
├── CONTRIBUTING.md              # contribution / reproducibility rules
├── CHANGELOG.md                 # changes affecting numerical results
├── PUBLISHING_PYPI.md           # release steps (in Portuguese)
├── examples/                    # scripts and editable JSON templates (NO scanner data)
├── tests/                       # regression tests (source checkout / sdist)
└── src/Gimntools/GimnRec/      # package, geometry, pipelines, CLI and GUI
```

The public repository intentionally excludes recorded PET datasets, phantom
image files, calibration fit outputs, notebooks run on measured data, logs and audits.
The one executed notebook, `examples/api_tour.ipynb`, uses synthetic data only.
Generated wheels contain only importable package modules, packaging metadata
and license notices. The source distribution contains tests and examples.

## Citation and reuse

**Please cite GimnTools in publications, theses, reports and conference
presentations that use its outputs**, indicating the exact version. The
recommended software citation is:

> Raed, M. D. (2026). *GimnTools: Tomographic Reconstruction Toolkit for
> Preclinical PET* (Version 2.2.0) [Computer software].

BibTeX (add a repository URL and archival DOI when these exist):

```bibtex
@software{raed_gimntools_2026,
  author = {Raed, Michel David},
  title = {GimnTools: Tomographic Reconstruction Toolkit for Preclinical PET},
  year = {2026},
  version = {2.2.0},
  note = {Computer software; MIT License}
}
```

See [CITATION.cff](CITATION.cff). Once the project has a GitHub release, you
can connect the repository to Zenodo to receive a persistent DOI; **do not
cite an invented DOI**. In an article Methods section, also report the
reconstruction pipeline and parameters needed to reproduce the results.

**Legal distinction:** MIT is a genuine permissive open-source license;
any redistribution must retain its copyright and license notices.
A **scholarly paper citation is strongly requested but is not a separate
legal condition of the MIT License**. An additional enforceable citation
condition would require a different, specialist-reviewed license and could
prevent classification as standard open-source software. See [NOTICE](NOTICE).

## Contributing, conduct and license

Contributions, reproducible bug reports and numerical validation phantoms
are welcome; read [CONTRIBUTING.md](CONTRIBUTING.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). All project code is distributed
under the [MIT License](LICENSE). Copyright © 2026 Michel David Raed.

## Algorithm references

- Shepp LA, Vardi Y. Maximum likelihood reconstruction for emission
  tomography. *IEEE Trans Med Imaging*. 1982;1:113–122.
  [doi:10.1109/TMI.1982.4307558](https://doi.org/10.1109/TMI.1982.4307558)
- Hudson HM, Larkin RS. Accelerated image reconstruction using ordered
  subsets of projection data. *IEEE Trans Med Imaging*. 1994;13:601–609.
  [doi:10.1109/42.363108](https://doi.org/10.1109/42.363108)
- Siddon RL. Fast calculation of the exact radiological path for a
  three-dimensional CT array. *Med Phys*. 1985;12:252–255.
  [doi:10.1118/1.595715](https://doi.org/10.1118/1.595715)
- Goertzen AL et al. NEMA NU 4-2008 comparison of preclinical PET imaging
  systems. *J Nucl Med*. 2012;53:1300–1309.
  [doi:10.2967/jnumed.111.099382](https://doi.org/10.2967/jnumed.111.099382)
