"""Browse EM subset images and export the masks used in convergence metrics."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.pyplot import get_cmap
from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget

from Gimntools.GimnRec.iteration_history import grid_labels
from Gimntools.GimnRec.ui.qt.core import PlotView, SessionToolbar, SliceSlider, Var, bind, button, filedialog, hint, row
from Gimntools.GimnRec.ui.qt.em import choice_box, labeled, set_choices
from Gimntools.GimnRec.ui.rendering import show_image

_PLANES = {"Axial": (0, 0, 1), "Coronal": (1, 0, 2), "Sagittal": (2, 1, 2)}


def _plane_mask(region, shape, axis, index, field):
    nz, ny, nx = shape
    flat = getattr(region, field)
    if axis == 0:
        mask = np.zeros((ny, nx), dtype=bool)
        if index in region.axial:
            mask.flat[flat[region.axial.index(index)]] = True
        return mask
    mask = np.zeros((nz, nx if axis == 1 else ny), dtype=bool)
    for z, pixels in zip(region.axial, flat):
        y, x = np.divmod(pixels, nx)
        if axis == 1:
            mask[z, x[y == index]] = True
        else:
            mask[z, y[x == index]] = True
    return mask


def _mask_edges(mask, x0, y0, width, height):
    """Return physical edges where adjacent pixels differ in ROI membership."""
    boundaries = []
    for y, x in np.argwhere(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)):
        px, py = x0 + x * width, y0 + y * height
        boundaries.append(((px, py), (px, py + height)))
    for y, x in np.argwhere(np.diff(np.pad(mask, ((1, 1), (0, 0))), axis=0)):
        px, py = x0 + x * width, y0 + y * height
        boundaries.append(((px, py), (px + width, py)))
    return boundaries


class IterationPanel(QWidget):
    MODES = ("Iterations", "Source ROIs")
    EMPTY = "Run a convergence sweep with “Record iteration images” to view iterations and source ROIs."

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.histories = {}
        self.result = Var("")
        self.mode = Var(self.MODES[0])
        self.case = Var("")
        self.subsets = Var("")
        self.iteration = Var("")
        self.subset = Var("")
        self.source = Var("All")
        self.slice_index = Var(0)
        self.fields = SimpleNamespace(plane=Var("Axial"), fixed_scale=Var(True))
        self.info = Var("")
        self._frame_key = self._limit_key = None
        self._frame = None
        self._limit = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.result_combo = self._combo(self.result, self._result_changed)
        self.result_combo.setMinimumContentsLength(24)
        mode_combo = self._combo(self.mode, self._result_changed, self.MODES)
        layout.addWidget(row(labeled("Result", self.result_combo), labeled("Show", mode_combo), None,
                             button("Save figure…", self._save, icon_name="save")))

        self.case_combo = self._combo(self.case, self._case_changed)
        self.subsets_combo = self._combo(self.subsets, self._run_changed)
        self.iteration_combo = self._combo(self.iteration, self.redraw)
        self.subset_combo = self._combo(self.subset, self.redraw)
        self.run_row = row(labeled("COR case", self.case_combo), labeled("Subsets per iteration", self.subsets_combo),
                           labeled("Iteration", self.iteration_combo), labeled("Subset", self.subset_combo), None)
        self.roi_combo = self._combo(self.source, self._plane_changed, ("All",))
        self.roi_row = row(labeled("Source", self.roi_combo), None)
        layout.addWidget(self.run_row)
        layout.addWidget(self.roi_row)

        plane = self._combo(self.fields.plane, self._plane_changed, tuple(_PLANES))
        self.slider = SliceSlider("Slice")
        self.slider.changed.connect(self._slice_changed)
        fixed = bind(QCheckBox("Fixed intensity scale"), self.fields.fixed_scale)
        fixed.setToolTip("Use the final iteration's maximum for every iteration, so brightness is comparable")
        view = row(labeled("Plane", plane), self.slider, fixed)
        view.layout().setStretch(1, 1)
        layout.addWidget(view)
        layout.addWidget(bind(hint(""), self.info))

        self.plot = PlotView((6, 5), toolbar=False)
        self.figure = self.plot.figure
        self.canvas = self.plot.canvas
        layout.addWidget(SessionToolbar(self.canvas, self))
        layout.addWidget(self.plot, 1)
        self.fields.fixed_scale.trace_add("write", self.redraw)
        self._result_changed()

    @staticmethod
    def _combo(var, command, values=()):
        box = choice_box(var, values)
        box.activated.connect(lambda _i: command())
        return box

    @staticmethod
    def _choices(combo, var, values):
        set_choices(combo, var, tuple(map(str, values)))

    def add_history(self, name, history):
        self.histories[name] = history
        self._choices(self.result_combo, self.result, self.histories)
        self.select_result(name)

    def select_result(self, name):
        if name in self.histories:
            self.result.set(name)
            self._result_changed()

    def close_histories(self):
        for history in self.histories.values():
            history.close()
        self.histories.clear()

    def _result_changed(self):
        history = self.histories.get(self.result.get())
        self.run_row.hide()
        self.roi_row.hide()
        if history is None:
            self.redraw()
            return
        self._choices(self.roi_combo, self.source, ["All", *range(1, len(history.regions) + 1)])
        if not history.runs:
            self.mode.set(self.MODES[1])
        if self.mode.get() == self.MODES[1]:
            self.roi_row.show()
            self._plane_changed()
        else:
            self.run_row.show()
            self._choices(self.case_combo, self.case, dict.fromkeys(case for case, _ in history.runs))
            self._case_changed()

    def _case_changed(self):
        history = self.histories[self.result.get()]
        self._choices(self.subsets_combo, self.subsets,
                      [count for case, count in history.runs if case == self.case.get()])
        self._run_changed()

    def _run_changed(self):
        series = self._series()
        self._choices(self.iteration_combo, self.iteration, range(1, series.iterations + 1))
        self._choices(self.subset_combo, self.subset, range(1, series.subsets + 1))
        self._plane_changed()

    def _series(self):
        history = self.histories.get(self.result.get())
        if history is None:
            return None
        if self.mode.get() == self.MODES[1]:
            return history.reference
        return history.runs.get((self.case.get(), int(self.subsets.get())))

    def _plane_changed(self):
        series = self._series()
        if series is None:
            return
        axis = _PLANES[self.fields.plane.get()][0]
        history = self.histories[self.result.get()]
        if self.source.get() == "All":
            source = history.regions[0]
        else:
            source = history.regions[int(self.source.get()) - 1]
        best = source.center_zyx[axis]
        self.slider.set_maximum(max(series.shape[axis] - 1, 0))
        self.slice_index.set(best)
        self.slider.set(best, emit=False)
        self.redraw()

    def _slice_changed(self, value):
        self.slice_index.set(round(float(value)))
        self.redraw()

    def _draw(self, figure, *, desktop):
        figure.clear()
        series = self._series()
        if series is None:
            if desktop:
                self.plot.empty(self.EMPTY)
            else:
                figure.suptitle("Run a convergence sweep to view iterations and source ROIs.")
            return
        plane = self.fields.plane.get()
        axis, h, v = _PLANES[plane]
        index = min(series.shape[axis] - 1, max(0, self.slice_index.get()))
        is_roi = self.mode.get() == self.MODES[1]
        iteration, subset = (1, 1) if is_roi else (int(self.iteration.get()), int(self.subset.get()))
        frame_key = (series.path, iteration, subset)
        if frame_key != self._frame_key:
            self._frame = series.read(iteration, subset)
            self._frame_key = frame_key
        volume = self._frame
        image = np.take(volume, index, axis=axis)
        width, height = series.spacing[h], series.spacing[v]
        span_x, span_y = image.shape[1] * width, image.shape[0] * height
        extent = (-span_x / 2, span_x / 2, -span_y / 2, span_y / 2)
        if self.fields.fixed_scale.get() and not is_roi:
            if self._limit_key != series.path:
                final = series.read(series.iterations, series.subsets)
                self._limit = max(float(np.max(final)), float(np.max(volume)), np.finfo(np.float32).tiny)
                self._limit_key = series.path
            vmax = self._limit
        else:
            vmax = max(float(image.max()), np.finfo(np.float32).tiny)
        axes = figure.subplots()
        renderer = show_image if desktop else lambda _app, ax, data, **kw: ax.imshow(data, **kw)
        renderer(self.app, axes, image, extent=extent, cmap="gray", origin="lower",
                 interpolation="nearest", vmin=0, vmax=vmax)
        axes.set(xlabel=f"{'XYZ'[h]} (mm)", ylabel=f"{'XYZ'[v]} (mm)")
        label = f"{plane} · slice {index + 1}/{series.shape[axis]}"
        grid = grid_labels(series.shape, series.spacing)
        if is_roi:
            self._draw_regions(axes, series, axis, index, extent, width, height)
            axes.set_title(f"{self.result.get()} · MLEM reference\n{label}")
        else:
            axes.set_title(f"{self.result.get()} · {self.case.get()}\n"
                           f"Iteration {iteration}/{series.iterations}, subset {subset}/{series.subsets} · {label}")
        if desktop:
            self.info.set(f"{grid['matrix_xyz']} voxels · {grid['voxel_xyz_mm']} mm · {label}")

    def _draw_regions(self, axes, series, axis, index, extent, width, height):
        history = self.histories[self.result.get()]
        cmap = get_cmap("tab10")
        handles = []
        for number, region in enumerate(history.regions, 1):
            if self.source.get() not in ("All", str(number)):
                continue
            color = cmap((number - 1) % 10)
            for field, style, label in (("foreground", "-", "source"), ("background", "--", "background")):
                mask = _plane_mask(region, series.shape, axis, index, field)
                edges = _mask_edges(mask, extent[0], extent[2], width, height)
                if edges:
                    axes.add_collection(LineCollection(edges, colors=[color], linestyles=style, linewidths=1.35))
                    handles.append(Line2D([], [], color=color, linestyle=style, label=f"{number} · {label}"))
        if handles:
            axes.legend(handles=handles, loc="upper right", fontsize=8)

    def redraw(self):
        try:
            self._draw(self.figure, desktop=True)
            self.canvas.draw_idle()
        except (OSError, ValueError) as exc:
            self.app.error(f"Iteration viewer: {exc}")

    def _save(self):
        if self._series() is None:
            self.app.notify("Run a convergence sweep before saving a figure.")
            return
        kind = "rois" if self.mode.get() == self.MODES[1] else "iteration"
        default = f"{Path(self.result.get()).name}-{kind}.png"
        path = self.app.session.choose(
            "figure.save", filedialog.asksaveasfilename, parent=self,
            defaultextension=".png", initialfile=default,
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
        )
        if path:
            try:
                figure = Figure(figsize=(7, 6), constrained_layout=True, facecolor="white")
                self._draw(figure, desktop=False)
                if self.figure.axes:
                    figure.axes[0].set(xlim=self.figure.axes[0].get_xlim(), ylim=self.figure.axes[0].get_ylim())
                figure.savefig(path, dpi=300)
            except (OSError, ValueError) as exc:
                self.app.error(f"Iteration viewer: {exc}")
