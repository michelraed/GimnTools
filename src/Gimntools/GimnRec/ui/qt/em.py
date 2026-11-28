"""List-mode reconstruction and EM convergence pages."""

import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.convergence import (
    DEFAULT_BACKGROUND_GAP_MM, convergence_operating_point, convergence_series, detect_source_regions,
    save_convergence_csv,
)
from Gimntools.GimnRec.convergence_plot import (
    NOISE_METRICS, ROBUST_CV, convergence_metrics, draw_convergence_chart,
)
from Gimntools.GimnRec.corrections import estimate_sinogram_cor
from Gimntools.GimnRec.iteration_history import IterationHistory
from Gimntools.GimnRec.listmode import CALIBRATION_FIELDS, load_listmode, reconstruct_listmode
from Gimntools.GimnRec.listmode_psf import prepare_listmode_psf
from Gimntools.GimnRec.listmode_response import prepare_listmode_response
from Gimntools.GimnRec.reconstruction_backend import reconstruction_accelerator
from Gimntools.GimnRec.ui.qt.core import (
    SplitLayout,
    PlotView, ScrollColumn, Section, SessionToolbar, Table, Var, bind, button, filedialog, hint, row,
    select_entries,
)


def _numbers(value, length, convert, label):
    try:
        result = tuple(convert(part) for part in re.split(r"[\s,;]+", value.strip()))
        if length is not None and len(result) != length:
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Enter {label} as numbers separated by spaces or commas") from exc
    return result


def choice_box(var, values=()):
    """Read-only combo bound to ``var`` whose items can be replaced with ``set_choices``."""
    box = QComboBox()
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(8)
    box.addItems([str(v) for v in values])
    return bind(box, var)


def set_choices(box, var, values):
    """Replace the items of ``box``; keep the current value when it is still offered."""
    values = [str(v) for v in values]
    box.blockSignals(True)
    box.clear()
    box.addItems(values)
    box.blockSignals(False)
    current = str(var.get())
    target = current if current in values else (values[0] if values else "")
    box.setCurrentText(target)
    var.set(target)


def labeled(text, widget):
    """Caption + widget for toolbar-style rows."""
    label = QLabel(text)
    label.setBuddy(widget)
    return row(label, widget)


def set_enabled(section, widget, enabled):
    """Enable a form field together with its caption."""
    widget.setEnabled(enabled)
    caption = section.form.labelForField(widget)
    if caption is not None:
        caption.setEnabled(enabled)


class ListmodePanel(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.batch_paths = ()
        # Persisted values live in ``fields``: names such as "center" must not shadow QWidget members.
        self.fields = f = SimpleNamespace(
            path=Var(""), matrix=Var("75 75 31"), voxel=Var("0.84 0.84 0.84"), center=Var("0 0 0"),
            energy_enabled=Var(False), energy=Var("450 650"), iterations=Var(5), backend=Var("CPU"),
            subsets=Var(1), relaxation=Var(0.8), ratio_cap=Var(1e6), sensitivity_floor=Var(""),
            archive_geometry=Var(True), detector_radius=Var(""), use_physical=Var(False),
            physical_lut=Var(""), phantom_support=Var(True), psf_mode=Var("Off"),
            psf_fwhm=Var("1.0 1.2"), psf_growth=Var(50.), psf_lut=Var(""),
        )
        self.batch_selection = Var("")
        self.physical_status = Var("")
        self.result = Var("")
        f.path.trace_add("write", lambda: f.detector_radius.set(""))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        acquisition = Section("Acquisition")
        acquisition.file("Coincidences NPZ", f.path, "listmode.open", patterns=(("List-mode NPZ", "*.npz"),))
        acquisition.add(row(button("Select NPZ batch…", self._browse_batch, icon_name="stack",
                                   tooltip="Choose several acquisitions to reconstruct with the same settings"),
                            None))
        acquisition.note("Columns x1, y1, z1, E1, x2, y2, z2, E2 · positions in mm, energies in keV.")
        outer.addWidget(acquisition)

        outer.addWidget(row(button("Reconstruct list mode", self._start, icon_name="play", primary=True),
                            button("Reconstruct batch…", self._start_batch, icon_name="stack"), None))
        outer.addWidget(bind(hint(""), self.result))

        scroll = ScrollColumn()
        outer.addWidget(scroll, 1)
        columns = QWidget()
        layout = QHBoxLayout(columns)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        scroll.add(columns)
        left, right = QVBoxLayout(), QVBoxLayout()
        left.setSpacing(10)
        right.setSpacing(10)
        layout.addLayout(left, 2)
        layout.addLayout(right, 3)

        controls = Section("Volume and EM settings")
        controls.entry("Matrix (X Y Z, voxels)", f.matrix)
        controls.entry("Voxel size (X Y Z, mm)", f.voxel)
        controls.entry("FOV centre (X Y Z, mm)", f.center)
        controls.check("Filter both energies", f.energy_enabled)
        controls.entry("Energy window (low high, keV)", f.energy)
        controls.spin("Iterations", f.iterations, 1, 10000)
        controls.combo("Backend", f.backend, ("CPU", "CUDA"))
        controls.spin("Subsets (1 = MLEM)", f.subsets, 1, 1000)
        controls.spin("EM relaxation", f.relaxation, 0.0, 10.0, step=0.05, decimals=3)
        controls.entry("EM ratio cap", f.ratio_cap)
        left.addWidget(controls)
        left.addStretch(1)

        self.queue_panel = Section("Batch acquisitions")
        self.queue_panel.add(row(bind(hint(""), self.batch_selection), None,
                                 button("Clear batch", lambda: self.set_batch(()), icon_name="trash")))
        self.jobs = self.queue_panel.add(Table(("Acquisition", "Status"), (300, 90), height=3))
        self.jobs.selection_changed.connect(self._focus_batch_file)
        self.queue_panel.hide()
        right.addWidget(self.queue_panel)

        self.response_panel = response = Section("Detector response and support")
        response.check("Use detector geometry saved in the NPZ", f.archive_geometry)
        response.entry("PETSYS radius override (mm)", f.detector_radius, placeholder="optional")
        response.entry("Min. sensitivity (% of peak)", f.sensitivity_floor, placeholder="auto")
        response.check("Use simulated phantom cylinder when available", f.phantom_support)
        response.combo("Residual SV-PSF", f.psf_mode, ("Off", "3D Gaussian field", "Calibrated LUT"))
        self.fwhm_field = response.entry("Central FWHM (XY Z, mm)", f.psf_fwhm)
        self.growth_field = response.spin("Peripheral FWHM increase", f.psf_growth, 0.0, 1000.0, step=5,
                                          decimals=1, suffix="%")
        self.lut_edit = bind(QLineEdit(), f.psf_lut)
        self.lut_edit.setPlaceholderText("No file selected")
        self.lut_button = button("Browse…", self._browse_lut, icon_name="open")
        self.lut_field = response.field("PSF LUT", row(self.lut_edit, self.lut_button))
        f.psf_mode.trace_add("write", self.sync_response_fields)
        right.addWidget(response)

        physics = Section("Calibrated detector response")
        physics.check("Use physical crystal-pair matrix", f.use_physical)
        physical_edit = bind(QLineEdit(), f.physical_lut)
        physical_edit.setPlaceholderText("Companion .physical.npz")
        physics.field("Matrix", row(physical_edit, button("Choose matrix…", self._browse_physical,
                                                          icon_name="open")))
        physics.add(bind(hint(""), self.physical_status))
        for field in (f.path, f.physical_lut, f.use_physical):
            field.trace_add("write", self._update_physical_status)
        self._update_physical_status()
        right.addWidget(physics)
        right.addStretch(1)
        self.response_section = response
        self.sync_response_fields()
        f.path.trace_add("write", self._path_changed)

    def _path_changed(self):
        convergence = getattr(self.app, "convergence_panel", None)
        if convergence is not None:
            convergence.refresh()

    def sync_response_fields(self):
        mode = self.fields.psf_mode.get()
        gaussian = mode == "3D Gaussian field"
        lut = mode == "Calibrated LUT"
        set_enabled(self.response_section, self.fwhm_field, gaussian)
        set_enabled(self.response_section, self.growth_field, gaussian)
        set_enabled(self.response_section, self.lut_field, lut)

    def _browse_lut(self):
        path = self.app.session.choose("listmode.psf.open", filedialog.askopenfilename, parent=self,
                                       filetypes=[("Residual SV-PSF LUT", "*.npz")])
        if path:
            self.fields.psf_lut.set(path)

    def _browse_physical(self):
        path = self.app.session.choose("listmode.physical.open", filedialog.askopenfilename, parent=self,
                                       filetypes=[("Physical crystal-pair matrix", "*.npz")])
        if path:
            self.fields.physical_lut.set(path)
            self.fields.use_physical.set(True)

    def _update_physical_status(self, *_):
        f = self.fields
        path, explicit = f.path.get().strip(), f.physical_lut.get().strip()
        candidate = Path(path).with_suffix(".physical.npz") if path and Path(path).name else None
        if explicit:
            status = f"Selected matrix · {Path(explicit).name}"
        elif candidate and candidate.is_file():
            status = f"Companion matrix found · {candidate.name}"
        else:
            status = "Choose a calibrated matrix or place a matching .physical.npz next to each acquisition."
        if explicit or (candidate and candidate.is_file()):
            status += " · Compatibility checked during preparation" if f.use_physical.get() else " · Optional"
        self.physical_status.set(status)

    @staticmethod
    def _resolve_physical(path, options):
        if options.get("physical_lut") == "auto":
            candidate = path.with_suffix(".physical.npz")
            if not candidate.is_file():
                raise ValueError(f"Choose a physical matrix or put {candidate.name} next to the acquisition")
            options["physical_lut"] = candidate

    def set_batch(self, paths):
        f = self.fields
        self.batch_paths = tuple(dict.fromkeys(Path(path).resolve() for path in paths))
        self.app.session.remember("listmode.batch_paths", [str(path) for path in self.batch_paths])
        self.batch_selection.set(f"{len(self.batch_paths)} NPZ selected for batch reconstruction")
        self.jobs.blockSignals(True)
        self.jobs.delete(*self.jobs.get_children())
        for path in self.batch_paths:
            self.jobs.insert(iid=str(path), values=(path.name, "Ready"))
        self.jobs.blockSignals(False)
        self.queue_panel.setVisible(bool(self.batch_paths))
        if self.batch_paths and (not f.path.get() or Path(f.path.get()).resolve() not in self.batch_paths):
            f.path.set(str(self.batch_paths[0]))
            self.app.convergence_panel.refresh()

    def _focus_batch_file(self):
        selected = self.jobs.selection()
        if selected and self.fields.path.get() != selected[0]:
            self.fields.path.set(selected[0])
            self.app.convergence_panel.refresh()

    def batch_status(self, path, state):
        if path in self.jobs.get_children():
            self.jobs.set(path, "Status", state)

    def _browse_batch(self):
        paths = self.app.session.choose("listmode.open", filedialog.askopenfilenames, parent=self,
                                        title="Select list-mode acquisitions", filetypes=[("List-mode NPZ", "*.npz")])
        if paths:
            self.set_batch(paths)

    def settings(self):
        f = self.fields
        path = f.path.get().strip()
        if not path:
            raise ValueError("Select a list-mode NPZ file")
        shape = _numbers(f.matrix.get(), 3, int, "matrix X Y Z")[::-1]
        spacing = _numbers(f.voxel.get(), 3, float, "voxel X Y Z")
        center = _numbers(f.center.get(), 3, float, "FOV centre X Y Z")
        energy = _numbers(f.energy.get(), 2, float, "energy low high") if f.energy_enabled.get() else None
        psf = None
        if f.psf_mode.get() == "3D Gaussian field":
            psf = dict(fwhm_mm=_numbers(f.psf_fwhm.get(), 2, float, "XY and Z FWHM"),
                       growth=f.psf_growth.get() / 100.)
        elif f.psf_mode.get() == "Calibrated LUT":
            lut = f.psf_lut.get().strip()
            if not lut:
                raise ValueError("Select a residual SV-PSF LUT for list mode")
            psf = dict(lut=lut)
        floor = f.sensitivity_floor.get().strip()
        radius = f.detector_radius.get().strip()
        physical = (f.physical_lut.get().strip() or "auto") if f.use_physical.get() else None
        return Path(path), shape, spacing, energy, dict(center=center, relaxation=f.relaxation.get(),
            ratio_cap=f.ratio_cap.get(), sensitivity_floor=float(floor) / 100. if floor else None,
            restrict_to_phantom="auto" if f.phantom_support.get() else False, psf=psf,
            detector_radius_mm=float(radius) if radius and f.archive_geometry.get() else None,
            use_detector_geometry=f.archive_geometry.get(), backend=f.backend.get(), physical_lut=physical,
            energy_window=energy)

    def _start(self):
        self._start_reconstructions()

    def _start_batch(self):
        if not self.batch_paths:
            self._browse_batch()
        if self.batch_paths:
            self._start_reconstructions(self.batch_paths)

    def _start_reconstructions(self, paths=None):
        try:
            selected, shape, spacing, energy, options = self.settings()
            iterations, subsets = self.fields.iterations.get(), self.fields.subsets.get()
            use_geometry = options.pop("use_detector_geometry")
        except ValueError as exc:
            self.app.error(str(exc))
            return

        batch = paths is not None
        paths = paths if batch else (selected,)
        selected = selected.resolve()

        def reconstruct(path):
            rays, metadata = load_listmode(path, energy, use_detector_geometry=use_geometry)
            calibration = {k: metadata.pop(k) for k in CALIBRATION_FIELDS}
            file_options = dict(options)
            if path.resolve() != selected:
                file_options["detector_radius_mm"] = None
            self._resolve_physical(path, file_options)
            reported = 0

            def model_progress(done, total):
                nonlocal reported
                milestone = done * 4 // total
                if milestone > reported:
                    reported = milestone
                    self.app.log(f"[List mode] {path.stem} · {done:,}/{total:,} detector pairs")

            volume, geometry = reconstruct_listmode(
                rays, shape, spacing, iterations=iterations, subsets=subsets,
                model_progress=model_progress,
                progress=lambda it: self.app.log(f"[List mode] {path.stem} · iteration {it}/{iterations}"),
                **file_options, **calibration)
            geometry.update(metadata)
            method = "LM-MLEM" if subsets == 1 else "LM-OSEM"
            info = (f"{path.stem} · {method} · {geometry['backend'].upper()} · {geometry['traced_events']:,} of "
                    f"{geometry['total_events']:,} coincidences traced · {geometry['sensitivity']}")
            if geometry["sv_psf"]:
                info += f" · {geometry['sv_psf']}"
            if geometry["sensitivity_floor"]:
                info += f" · sensitivity ≥ {100 * geometry['sensitivity_floor']:g}%"
            if geometry["phantom_support"]:
                info += " · phantom cylinder support"
            model = geometry["detector_model"]
            if model:
                info += f" · {model['positions']} poses"
                if model.get("alignment"):
                    info += f" · radius {model['detector_radius_mm']:g} mm · {model['exposure']} pose exposure"
                if "operator_bytes" in model:
                    info += f" · cached operator {model['operator_bytes'] / 1024**2:.1f} MiB"
            info += f" · prep {geometry['preparation_s']:.1f} s · reconstruction {geometry['reconstruction_s']:.1f} s"
            entry = {"name": f"{path.stem}_{method.lower()}", "source": path.stem, "method": method,
                     "volume": volume, "spacing": spacing, "origin": geometry["origin"],
                     "geometry": geometry, "info": info}
            self.app._q.put(("listmode_ready", entry))
            self.app.log(info)

        def run():
            done = 0
            for path in paths:
                if batch:
                    self.app._q.put(("listmode_batch_status", (str(path), "Running")))
                try:
                    reconstruct(path)
                except Exception as exc:
                    if batch:
                        self.app.log(f"[List mode] {path.name}: {exc}")
                        self.app._q.put(("listmode_batch_status", (str(path), "Failed")))
                    else:
                        self.app.error(f"{path.name}: {exc}")
                else:
                    done += 1
                    if batch:
                        self.app._q.put(("listmode_batch_status", (str(path), "Complete")))
            if batch:
                summary = f"{done}/{len(paths)} list-mode acquisitions reconstructed"
                self.app._q.put(("listmode_batch_done", summary))
                self.app.log(f"[List mode] {summary}")

        status = f"Reconstructing {len(paths)} list-mode acquisitions..." if batch else f"Reconstructing {selected.name}..."
        if self.app.start_worker("list-mode reconstruction", run):
            self.result.set(status)


class ConvergencePanel(QWidget):
    LISTMODE = "List mode (selected NPZ)"
    EMPTY = "Run a convergence sweep to plot contrast and noise against iterations."

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.results = {}
        self.comparison = ()
        self.source = Var("")
        self.history = Var("")
        self.status = Var("")
        self.selected_source = Var("All")
        # Persisted values live in ``fields``: "font", "style", "metric", "palette" and "title"
        # are QWidget members and must not be shadowed.
        self.fields = f = SimpleNamespace(
            matrix=Var(""), voxel=Var(""), record_steps=Var(True), iterations=Var("1, 2, 4, 6, 8, 12"),
            subsets=Var("1, 2, 4"), radius=Var(2.0), background_gap=Var(float(DEFAULT_BACKGROUND_GAP_MM)),
            source_count=Var(0), threshold=Var(25.), search_radius=Var(0.), compare_cor=Var(False),
            x_axis=Var("Iterations"), metric=Var("Contrast (%)"), noise_metric=Var(ROBUST_CV), title=Var(""),
            font=Var("sans-serif"), legend=Var("best"), style=Var("Lines + points"), palette=Var("tab10"),
            dpi=Var(200),
        )

        layout = SplitLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.setMaximumWidth(400)
        tabs.setMinimumWidth(330)
        layout.addWidget(tabs)

        sweep_tab = QWidget()
        sweep_layout = QVBoxLayout(sweep_tab)
        sweep_layout.setContentsMargins(0, 6, 0, 0)
        sweep = ScrollColumn()
        sweep_layout.addWidget(sweep, 1)
        tabs.addTab(sweep_tab, "Sweep")
        chart = ScrollColumn()
        tabs.addTab(chart, "Chart")

        study = sweep.add(Section("Acquisition"))
        self.source_selector = study.field("Acquisition", choice_box(self.source))
        study.entry("Matrix (px)", f.matrix, placeholder="current grid")
        study.entry("Voxel (mm)", f.voxel, placeholder="current grid")
        study.note("Blank uses the current grid. Use one XY value or X Y Z for list mode.")
        grid = sweep.add(Section("Iteration checkpoints"))
        grid.entry("Iterations", f.iterations, tooltip="Iteration counts to record, separated by commas")
        grid.entry("Subsets", f.subsets, tooltip="Subset counts to compare, separated by commas")
        regions = sweep.add(Section("Source and background regions"))
        regions.spin("Source ROI radius (mm)", f.radius, 0.0, 200.0, step=0.1, decimals=2)
        regions.spin("Background gap (mm)", f.background_gap, 0.0, 200.0, step=0.1, decimals=2)
        regions.note("Transverse clearance from every source ROI, across all slices.")
        regions.spin("Source count (0 = auto)", f.source_count, 0, 64)
        regions.spin("Peak threshold (%)", f.threshold, 0.0, 100.0, step=1.0, decimals=1)
        regions.spin("Search radius (mm, 0 = auto)", f.search_radius, 0.0, 500.0, step=1.0, decimals=1)
        options = sweep.add(Section("Options"))
        options.check("Compare estimated COR", f.compare_cor)
        options.check("Record iteration images", f.record_steps,
                      tooltip="Needed to browse the iterations on the Iterations & ROIs page")
        footer = QWidget()
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(0, 4, 8, 0)
        footer_layout.addWidget(button("Run convergence sweep", self._start, icon_name="play", primary=True))
        footer_layout.addWidget(button("Run batch…", self._start_batch, icon_name="stack"))
        footer_layout.addWidget(bind(hint(""), self.status))
        sweep_layout.addWidget(footer)

        signal = chart.add(Section("Signal"))
        signal.combo("X axis", f.x_axis, ("Iterations", "Subset updates"))
        signal.combo("Single-result signal", f.metric, ("Contrast (%)", "CNR"))
        signal.combo("Background noise", f.noise_metric, NOISE_METRICS)
        self.source_view = signal.field("Source", choice_box(self.selected_source, ("All",)))
        look = chart.add(Section("Appearance"))
        look.entry("Title", f.title)
        look.combo("Font", f.font, ("sans-serif", "serif", "monospace"))
        look.combo("Legend", f.legend, ("best", "upper right", "upper left", "lower right", "off"))
        look.combo("Line style", f.style, ("Lines + points", "Lines", "Points"))
        look.combo("Colours", f.palette, ("tab10", "Dark2", "Set2", "viridis"))
        export = chart.add(Section("Export"))
        export.spin("Resolution (dpi)", f.dpi, 50, 1200, step=50)
        export.add(button("Apply chart settings", self.redraw, icon_name="refresh"))

        right = QVBoxLayout()
        layout.addLayout(right, 1)
        self.history_combo = choice_box(self.history)
        self.history_combo.setMinimumContentsLength(14)
        self.history_combo.activated.connect(lambda _i: self._select_single_result())
        right.addWidget(row(QLabel("Result"), self.history_combo, stretch_last=True))
        right.addWidget(row(button("Iterations && ROIs", self._open_history, icon_name="layers",
                                   tooltip="Browse the recorded iterations and source ROIs of this result"),
                            button("Compare…", self._compare_results, icon_name="stack",
                                   tooltip="Compare results"), None,
                            button("CSV…", self._save_csv, icon_name="export", tooltip="Save CSV"),
                            button("Figure…", self._save_figure, icon_name="save", tooltip="Save figure")))
        self.plot = PlotView((7, 5), toolbar=False)
        self.figure = self.plot.figure
        self.canvas = self.plot.canvas
        right.addWidget(SessionToolbar(self.canvas, self))
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setWidgetResizable(True)
        self.plot_scroll.setWidget(self.plot)
        right.addWidget(self.plot_scroll, 1)
        self.redraw()
        for var in (f.x_axis, f.metric, f.noise_metric, f.font, f.legend, f.style, f.palette,
                    self.selected_source):
            var.trace_add("write", self.redraw)

    def showEvent(self, event):   # refresh the acquisition list whenever the page is shown
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        names = [entry["name"] for entry in self.app.sinograms]
        names.append(self.LISTMODE)
        self.source_selector.blockSignals(True)
        self.source_selector.clear()
        self.source_selector.addItems(names)
        self.source_selector.blockSignals(False)
        listmode_path = self.app.listmode_panel.fields.path.get()
        if self.source.get() not in names:
            self.source.set(self.app.current_sino_name or names[0])
        elif self.source.get() == self.LISTMODE and len(names) > 1 and not listmode_path:
            self.source.set(self.app.current_sino_name or names[0])
        self.source_selector.setCurrentText(self.source.get())

    def _open_history(self):
        name = self.history.get()
        if name:
            self.app.iteration_panel.select_result(name)
            self.app.show_page("iterations")

    @staticmethod
    def _grid_value(raw, convert, label, *, listmode):
        if not raw.strip():
            return ()
        values = _numbers(raw, None, convert, label)
        if len(values) not in ((1, 3) if listmode else (1,)) or not np.isfinite(values).all() or min(values) <= 0:
            description = "one XY value or three X Y Z values" if listmode else "one positive number"
            raise ValueError(f"Enter {label} as {description}")
        return values

    def _start_batch(self):
        entries = list(self.app.sinograms)
        if self.app.listmode_panel.fields.path.get().strip():
            entries.append({"name": self.LISTMODE})
        if not entries:
            self.app.error("Load a sinogram or select a list-mode NPZ")
            return
        selected = select_entries(
            self, entries, title="Batch convergence",
            prompt="Select acquisitions to sweep and plot side by side.",
            hint_text="The same iteration and subset settings apply to each acquisition.",
        )
        if selected:
            self._start(tuple(entry["name"] for entry in selected))

    def _sweep_spec(self, name, matrix_text, voxel_text, snapshot):
        is_listmode = name == self.LISTMODE
        matrix = self._grid_value(matrix_text, int, "matrix", listmode=is_listmode)
        voxel = self._grid_value(voxel_text, float, "voxel size", listmode=is_listmode)
        if is_listmode:
            path, shape, spacing, energy, settings = self.app.listmode_panel.settings()
            if matrix:
                shape = matrix[::-1] if len(matrix) == 3 else (shape[0], matrix[0], matrix[0])
            if voxel:
                spacing = voxel if len(voxel) == 3 else (voxel[0], voxel[0], spacing[2])
            return path, shape, spacing, energy, settings

        entry = self.app.get_sinogram(name)
        if entry is None:
            raise ValueError("Load a sinogram or select a list-mode NPZ")
        snapshot = snapshot.copy()
        if matrix or voxel:
            mode = "matrix+voxel" if matrix and voxel else "matrix" if matrix else "voxel"
            snapshot["grid_mode"] = SimpleNamespace(get=lambda: mode)
            if matrix:
                snapshot["n_img"] = SimpleNamespace(get=lambda: matrix[0])
            if voxel:
                snapshot["voxel_mm"] = SimpleNamespace(get=lambda: voxel[0])
        if name != self.app.recon_panel.var_sino.get():
            self._use_acquisition_response(snapshot, entry)
        return entry, snapshot

    def _start(self, names=None):
        f = self.fields
        names = names if names is not None else (self.source.get(),)
        try:
            iterations = _numbers(f.iterations.get(), None, int, "iterations")
            subsets = _numbers(f.subsets.get(), None, int, "subsets")
            if min(iterations + subsets) < 1:
                raise ValueError("Iterations and subsets must be positive")
            options = dict(iterations=iterations, subsets=subsets, radius_mm=f.radius.get(),
                           background_gap_mm=f.background_gap.get(),
                           source_count=f.source_count.get(), threshold=f.threshold.get() / 100,
                           search_radius_mm=f.search_radius.get(), record_steps=f.record_steps.get())
            compare = f.compare_cor.get()
            has_sinogram = any(name != self.LISTMODE for name in names)
            if compare and not has_sinogram:
                raise ValueError("Estimated COR comparison requires a sinogram")
            snapshot = self.app.recon_panel._snapshot() if has_sinogram else None
            matrix, voxel = f.matrix.get(), f.voxel.get()
            jobs = [(name, self._sweep_spec(name, matrix, voxel, snapshot)) for name in names]
        except ValueError as exc:
            self.app.error(str(exc))
            return

        def run():
            outputs, failures = [], []
            for name, spec in jobs:
                history = None
                try:
                    history = IterationHistory()
                    spec_options = dict(options, history=history)
                    self.app.log(f"[convergence] Sweeping {name}")
                    if name == self.LISTMODE:
                        output_name, rows, regions, summary = self._run_listmode(spec, spec_options)
                    else:
                        output_name = name
                        rows, regions, summary = self._run_sinogram(*spec, spec_options, compare)
                    outputs.append((output_name, rows, regions, summary, history))
                except Exception as exc:
                    if history is not None:
                        history.close()
                    failures.append(f"{name}: {exc}")
            if outputs:
                self.app._q.put(("convergence_ready", outputs))
            else:
                self.app._q.put(("convergence_failed", None))
            if failures:
                self.app.error("Convergence:\n" + "\n".join(failures))

        if self.app.start_worker("EM convergence", run):
            self.status.set(f"Computing iteration checkpoints for {len(jobs)} acquisition(s)...")

    @staticmethod
    def _use_acquisition_response(snapshot, entry):
        from Gimntools.GimnRec.detector_response import CRYSTAL_MU_511, DEFAULT_FACE_WIDTH_MM, crystal_material

        config = entry["detector_config"] or {}
        if snapshot["response_mode"].get() in ("DOI-aware", "DOI + residual SV response",
                                               "Analytical detector response", "Automatic SV-PSF"):
            material = crystal_material(config.get("crystal_material"))
            snapshot.update({
                "doi_material": SimpleNamespace(get=lambda: material),
                "doi_mu": SimpleNamespace(get=lambda: config.get("mu_511_mm_inv", CRYSTAL_MU_511.get(material, ""))),
                "doi_face": SimpleNamespace(get=lambda: config.get("crystal_face_width_mm", DEFAULT_FACE_WIDTH_MM)),
            })

    def _run_sinogram(self, entry, snapshot, options, compare):
        snapshot["method"] = SimpleNamespace(get=lambda: "mlem")
        current_cor = entry["cor_mm"]
        snapshot["cor_mm"] = SimpleNamespace(get=lambda: current_cor)
        rows, regions = self.app.run_recon(snapshot, entry["name"],
                                          sweep=dict(options, case="Saved COR"))
        summary = f"Saved COR {current_cor:+.3f} mm."
        if compare:
            candidate, info = estimate_sinogram_cor(entry["sino"], entry["sino_range_mm"],
                                                    entry["angles"], background=entry["background"])
            snapshot["cor_mm"] = SimpleNamespace(get=lambda: candidate)
            extra, _ = self.app.run_recon(snapshot, entry["name"],
                                          sweep=dict(options, case="Estimated COR", regions=regions))
            rows.extend(extra)
            summary += f" Estimate {candidate:+.3f} mm ± {info['stability_mm']:.3f} mm (angular variation)."
        return rows, regions, summary

    @staticmethod
    def _run_listmode(spec, options):
        path, shape, spacing, energy, settings = spec
        settings = settings.copy()
        rays, meta = load_listmode(path, energy, use_detector_geometry=settings.pop("use_detector_geometry", True))
        calibration = {k: meta[k] for k in CALIBRATION_FIELDS}
        ListmodePanel._resolve_physical(path, settings)

        def run(iterations, subsets, callback=None, *, update_callback=None):
            def visit(iteration, volume):
                for z, image in enumerate(volume):
                    callback(z, iteration, image)

            def record(iteration, subset, volume):
                update_callback(None, iteration, subset, volume)

            return reconstruct_listmode(
                rays, shape, spacing, iterations=iterations, subsets=subsets,
                checkpoint=visit if callback else None, update_callback=record if update_callback else None,
                **settings, **calibration,
            )

        if calibration["detector_model"] is not None:
            physical_lut = settings.pop("physical_lut", None)
            if physical_lut and any(calibration[key] is not None for key in ("sensitivity", "normalization_lors")):
                raise ValueError("A physical response provides its own sensitivity; remove the separate normalization")
            calibration["detector_model"] = prepare_listmode_response(
                rays, shape, spacing, settings["center"], calibration["detector_model"],
                detector_radius_mm=settings.pop("detector_radius_mm", None),
                accelerator=reconstruction_accelerator(settings.get("backend", "cpu")),
                physical_lut=physical_lut, energy_window=energy,
            )
        if settings.get("psf"):
            response = calibration["detector_model"]
            psf = prepare_listmode_psf(shape, spacing, settings["center"], settings["psf"],
                                       response.detector_config if response else None)
            settings = dict(settings, psf=psf)
        reference, geometry = run(min(4, max(options["iterations"])), 1)
        regions = detect_source_regions(reference, spacing, radius_mm=options["radius_mm"],
                                        background_gap_mm=options["background_gap_mm"],
                                        source_count=options["source_count"],
                                        relative_threshold=options["threshold"], support=reference > 0,
                                        search_radius_mm=options["search_radius_mm"] or None)
        history = options["history"]
        history.set_reference(reference, spacing, regions)
        recording = partial(history.record, "List mode", shape=shape, spacing=spacing) if options["record_steps"] else None
        rows = convergence_series(run, regions, options["iterations"], options["subsets"],
                                  cor_mm=None, label="List mode", recording=recording)
        model = " · ".join(name for name in (geometry["sensitivity"], geometry["sv_psf"]) if name)
        return path.stem, rows, regions, model

    def _register_result(self, name, rows, regions, summary, history):
        result_name = self.app._unique_name(name, self.results)
        if history is not None:
            from Gimntools.GimnRec.iteration_history import grid_labels

            grid = grid_labels(history.reference.shape, history.reference.spacing)
            summary = f"{summary} {grid['matrix_xyz']} voxels at {grid['voxel_xyz_mm']} mm."
            for result_row in rows:
                result_row.update(grid)
            self.app.iteration_panel.add_history(result_name, history)
        self.results[result_name] = rows, len(regions), summary
        return result_name

    def show_results(self, outputs):
        names = tuple(self._register_result(*output) for output in outputs)
        set_choices(self.history_combo, self.history, list(self.results))
        self.history.set(names[-1])
        self.comparison = names if len(names) > 1 else ()
        self._select_result()

    def _compare_results(self):
        if len(self.results) < 2:
            self.app.error("Run convergence sweeps for at least two results first")
            return
        selected = select_entries(
            self, [{"name": name} for name in self.results], title="Compare convergence",
            prompt="Each selected result will occupy one column of the comparison.",
        )
        if selected:
            names = tuple(item["name"] for item in selected)
            self.history.set(names[0])
            self.comparison = names if len(names) > 1 else ()
            self._select_result()

    def _select_single_result(self):
        self.comparison = ()
        self._select_result()

    def _selected_results(self):
        names = self.comparison or (self.history.get(),)
        return {name: self.results[name][0] for name in names if name in self.results}

    def _select_result(self):
        if self.comparison:
            count = max(self.results[name][1] for name in self.comparison)
            self.status.set(f"Comparing {len(self.comparison)} results.")
        else:
            rows, count, summary = self.results[self.history.get()]
            point = convergence_operating_point(rows)
            suggestion = f" Suggested checkpoint: {point[0]} iteration(s), {point[1]} subset(s)." if point else ""
            self.status.set(f"Detected sources: {count}. {summary}{suggestion}")
        set_choices(self.source_view, self.selected_source, ["All", *map(str, range(1, count + 1))])
        self.selected_source.set("All")
        self.redraw()

    def _metrics(self, selected):
        f = self.fields
        return convergence_metrics(f.metric.get(), f.noise_metric.get(), comparison=len(selected) > 1)

    def _draw_chart(self, figure, selected, metrics):
        f = self.fields
        draw_convergence_chart(
            figure, selected, metrics, x_axis=f.x_axis.get(), source=self.selected_source.get(),
            title=f.title.get(), family=f.font.get(), legend=f.legend.get(),
            style=f.style.get(), palette=f.palette.get(),
        )

    def redraw(self):
        selected = self._selected_results()
        if not selected:
            self.plot.setMinimumSize(360, 300)
            self.plot.empty(self.EMPTY)
            return
        metrics = self._metrics(selected)
        self.plot.setMinimumSize(max(360, 245 * len(selected)), max(300, 145 * len(metrics)))
        self._draw_chart(self.figure, selected, metrics)
        self.canvas.draw_idle()

    def _export_stem(self):
        return "convergence-comparison" if self.comparison else f"{Path(self.history.get()).name}-convergence"

    def _save_csv(self):
        selected = self._selected_results()
        if not selected:
            self.app.notify("Run a convergence sweep before saving a table.")
            return
        path = self.app.session.choose(
            "convergence.table.save", filedialog.asksaveasfilename, parent=self, defaultextension=".csv",
            initialfile=f"{self._export_stem()}.csv", filetypes=[("CSV", "*.csv")],
        )
        if path:
            try:
                rows = ([dict(acquisition=name, **row) for name, series in selected.items() for row in series]
                        if self.comparison else next(iter(selected.values())))
                save_convergence_csv(path, rows)
            except OSError as exc:
                self.app.error(str(exc))

    def _save_figure(self):
        selected = self._selected_results()
        if not selected:
            self.app.notify("Run a convergence sweep before saving a figure.")
            return
        path = self.app.session.choose(
            "figure.save", filedialog.asksaveasfilename, parent=self, defaultextension=".png",
            initialfile=f"{self._export_stem()}.png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
        )
        if path:
            try:
                metrics = self._metrics(selected)
                size = (max(7, 3.4 * len(selected)), max(5, 2.25 * len(metrics)))
                figure = Figure(figsize=size, constrained_layout=True)   # unthemed: exports stay on white
                self._draw_chart(figure, selected, metrics)
                figure.savefig(path, dpi=self.fields.dpi.get())
            except (OSError, ValueError) as exc:
                self.app.error(str(exc))
