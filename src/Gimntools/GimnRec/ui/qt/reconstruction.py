"""Sinogram viewer (with the centre-of-rotation line) and sinogram reconstruction."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget

from Gimntools.GimnRec.detector_response import (
    CRYSTAL_MATERIALS, CRYSTAL_MU_511, DEFAULT_FACE_WIDTH_MM, crystal_material,
)
from Gimntools.GimnRec.filters import FBP_WINDOWS, PAD_MODES
from Gimntools.GimnRec.ui.qt.core import (
    Form, ImageControls, PlotView, ScrollColumn, Section, SliceSlider, Table, Var, bind, button,
    filedialog, hint, messagebox, row, select_entries,
)
from Gimntools.GimnRec.ui.rendering import show_image

METHOD_OPTIONS = ["osem", "mlem", "fbp"]
RESPONSE_MODES = ["Conventional", "Existing radial Gaussian", "DOI-aware", "Spatially variant PSF",
                  "Automatic SV-PSF", "DOI + residual SV response", "Analytical detector response"]


class SinogramPanel(QWidget):
    """Sinogram viewer with an interactive centre-of-rotation (COR) line.

    The COR is a constant radial offset of every angular column, so it is a
    horizontal line here. It is stored per sinogram and applied to the
    projector geometry; the counts are never shifted or resampled.
    """

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._cor_line = None
        self._axis_line = None
        self._dragging = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        side = ScrollColumn(max_width=380)
        layout.addWidget(side)
        right = QWidget()
        rlayout = QVBoxLayout(right)
        rlayout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(right, 1)

        files = side.add(Section("Sinogram files"))
        files.add(row(button("Load…", self._load_files, icon_name="open"),
                      button("Save…", self._save_files, icon_name="save"), None))
        self.info = files.add(hint("No sinogram yet. Build one on an acquisition page or load a saved NPZ."))

        cor = side.add(Section("Centre of rotation"))
        self.var_cor = Var(0.0)
        self.var_step = Var(0.10)
        self.var_click = Var(True)
        self.spin_cor = cor.spin("COR", self.var_cor, -1e4, 1e4, step=0.1, decimals=4, suffix="mm")
        cor.field("Nudge", row(button("", lambda: self._nudge(-1), icon_name="minus", flat=True,
                                      tooltip="Move the COR down by one step"),
                               button("", lambda: self._nudge(+1), icon_name="plus", flat=True,
                                      tooltip="Move the COR up by one step"), None))
        cor.spin("Step", self.var_step, 0.001, 10.0, step=0.05, decimals=4, suffix="mm")
        cor.check("Click or drag on the sinogram to set", self.var_click)
        cor.add(row(button("Estimate from data", self._estimate, icon_name="crosshair"),
                    button("Reset to 0", lambda: self.var_cor.set(0.0)), None))
        self.cor_info = cor.add(hint("The dashed line marks the rotation axis on the radial axis. "
                                     "It is applied to the projector geometry, not by shifting the sinogram."))
        self.var_cor.trace_add("write", self._on_cor_changed)

        self.plot = PlotView((7, 5))
        self.fig = self.plot.figure
        self.ax = self.fig.add_subplot(111)
        self.canvas = self.plot.canvas
        rlayout.addWidget(self.plot, 1)
        self.scale = SliceSlider("Slice")
        self.scale.changed.connect(lambda _v: self.draw())
        rlayout.addWidget(self.scale)
        self.ctrl = ImageControls(self.draw, default_cmap="hot", default_mode="volume")
        rlayout.addWidget(self.ctrl)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.plot.empty("No sinogram loaded")
        self.ax = None

    def _load_files(self):
        paths = self.app.session.choose("sinogram.open", filedialog.askopenfilenames, parent=self,
                                        title="Load sinograms", filetypes=[("GimnTools sinograms", "*.npz")])
        if not paths:
            return

        def load():
            from Gimntools.GimnRec.sinogram_io import load_sinogram
            for path in paths:
                try:
                    self.app.set_sinogram(**load_sinogram(path))
                except (OSError, ValueError) as exc:
                    self.app.error(f"{os.path.basename(path)}: {exc}")

        self.app.start_worker("load sinograms", load)

    def _save_files(self):
        entries = tuple(entry for entry in self.app.sinograms
                        if (entry.get("acquisition") or {}).get("observed_count") is not None)
        if not entries:
            messagebox.showwarning("Nothing to save", "Build a sinogram from ROOT before saving it.", parent=self)
            return
        if len(entries) > 1:
            entries = select_entries(self, entries, title="Save sinograms",
                                     prompt="Select sinograms to export as portable NPZ files.")
        if not entries:
            return

        def filename(entry):
            return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", entry["name"]).strip(" .") or "sinogram"

        if len(entries) == 1:
            path = self.app.session.choose("sinogram.save", filedialog.asksaveasfilename, parent=self,
                                           defaultextension=".npz", initialfile=f"{filename(entries[0])}.npz",
                                           filetypes=[("GimnTools sinogram", "*.npz")])
            if not path:
                return
            paths = [Path(path)]
        else:
            directory = self.app.session.choose("sinogram.save", filedialog.askdirectory, directory=True,
                                                parent=self, title="Choose the sinogram destination")
            if not directory:
                return
            folder = Path(directory)
            existing = {p.stem for p in folder.glob("*.npz")}
            paths = []
            for entry in entries:
                name = self.app._unique_name(filename(entry), existing)
                existing.add(name)
                paths.append(folder / f"{name}.npz")

        def save():
            from Gimntools.GimnRec.sinogram_io import save_sinogram
            for path, entry in zip(paths, entries):
                try:
                    save_sinogram(path, entry)
                except (OSError, ValueError) as exc:
                    self.app.error(f"{path.name}: {exc}")
                else:
                    self.app.log(f"[sinogram] Saved {path}")

        self.app.start_worker("save sinograms", save)

    def _bin_mm(self):
        if self.app.sino is None or not self.app.sino_range_mm:
            return None
        return float(self.app.sino_range_mm) / self.app.sino.shape[1]

    def _nudge(self, sign):
        self.var_cor.set(round(float(self.var_cor.get()) + sign * float(self.var_step.get() or 0.1), 6))

    def _on_cor_changed(self):
        cor = float(self.var_cor.get())
        entry = self.app.get_sinogram(self.app.current_sino_name)
        if entry is not None:
            entry["cor_mm"] = cor
        self.app.cor_mm = cor
        bw = self._bin_mm()
        txt = f"{cor:+.4f} mm"
        if bw:
            txt += f" ({cor / bw:+.3f} radial bins of {bw:.4f} mm)"
        self.cor_info.setText(txt + ". Applied to the projector geometry; counts are not resampled.")
        recon = getattr(self.app, "recon_panel", None)
        if recon is not None:
            recon.v["cor_mm"].set(cor)
        self._update_cor_line()

    def _update_cor_line(self):
        if self.app.sino is None or self.ax is None:
            return
        cor = float(self.var_cor.get())
        if self._axis_line is None or self._axis_line.axes is not self.ax:
            self._axis_line = self.ax.axhline(0.0, color="#7fd1ff", lw=0.8, ls=":", alpha=0.8)
        if self._cor_line is None or self._cor_line.axes is not self.ax:
            self._cor_line = self.ax.axhline(cor, color="#00ff66", lw=1.4, ls="--")
        else:
            self._cor_line.set_ydata([cor, cor])
        self.canvas.draw_idle()

    def _on_click(self, event):
        if (not self.var_click.get() or self.ax is None or event.inaxes is not self.ax
                or event.ydata is None or event.button != 1):
            return
        if getattr(self.canvas, "toolbar", None) is not None and getattr(self.canvas.toolbar, "mode", ""):
            return   # do not fight the pan/zoom tools
        self._dragging = True
        self.var_cor.set(round(float(event.ydata), 6))

    def _on_motion(self, event):
        if self._dragging and event.inaxes is self.ax and event.ydata is not None:
            self.var_cor.set(round(float(event.ydata), 6))

    def _on_release(self, _event):
        self._dragging = False

    def _estimate(self):
        entry = self.app.get_sinogram(self.app.current_sino_name)
        if entry is None:
            messagebox.showwarning("No sinogram", "Build or load a sinogram first.", parent=self)
            return
        from Gimntools.GimnRec.corrections import estimate_sinogram_cor
        try:
            value, info = estimate_sinogram_cor(entry["sino"], entry["sino_range_mm"], entry["angles"],
                                                background=entry["background"])
        except ValueError as exc:
            self.app.error(str(exc))
            return
        self.var_cor.set(round(value, 6))
        self.app.log(f"[COR] {entry['name']}: {value:+.3f} mm from {info['used_angles']} projections, "
                     f"angular-block variation {info['stability_mm']:.3f} mm, residual RMS {info['rms_mm']:.3f} mm")

    def _on_scroll(self, event):
        if self.app.sino is not None:
            self.scale.step(1 if event.button == "up" else -1)

    def on_new(self):
        nz = self.app.sino.shape[0]
        self.scale.set_maximum(nz - 1)
        self.scale.set(nz // 2, emit=False)
        entry = self.app.get_sinogram(self.app.current_sino_name)
        self.var_cor.set(float((entry or {}).get("cor_mm", 0.0)))
        bw = self._bin_mm()
        if bw:
            self.spin_cor.setSingleStep(round(bw, 6))
            self.var_step.set(round(bw, 6))
        self.info.setText(f"{self.app.current_sino_name} · {self.app.last_source} · shape {self.app.sino.shape} "
                          f"(slice, radial, angle) · {self.app.sino.sum():.0f} counts")
        self.draw()

    def draw(self):
        if self.app.sino is None:
            return
        z = min(max(self.scale.get(), 0), self.app.sino.shape[0] - 1)
        img = self.app.sino[z]
        vmin, vmax = self.ctrl.clim(img, self.app.sino)
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._cor_line = self._axis_line = None
        r = self.app.sino_range_mm or 1.0
        artist = show_image(self.app, self.ax, img, aspect="auto", origin="lower", cmap=self.ctrl.get_cmap(),
                            extent=[0, 180, -r / 2, r / 2], vmin=vmin, vmax=vmax, interpolation="nearest")
        self.fig.colorbar(artist, ax=self.ax, label="counts")
        self.ax.set_xlabel("Angle (deg)")
        self.ax.set_ylabel("Radial distance (mm)")
        self.ax.set_title(f"{self.app.current_sino_name or 'Sinogram'} · slice {z}")
        self._update_cor_line()
        self.canvas.draw_idle()


class ReconstructionPanel(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.current_recon = None
        self._displayed_recon = None
        self._response_sino_name = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.var_sino = Var("")
        self.backend = Var("CPU")
        self.sino_combo = QComboBox()
        self.sino_combo.setPlaceholderText("Build or load a sinogram first")
        self.sino_combo.setMinimumContentsLength(24)
        bind(self.sino_combo, self.var_sino)
        backend = QComboBox()
        backend.addItems(("CPU", "CUDA"))
        bind(backend, self.backend)
        self.reconstruct_button = button("Reconstruct", self._recon_async, icon_name="play", primary=True)
        self.reconstruct_batch_button = button("Batch…", self._recon_batch, icon_name="stack",
                                               tooltip="Reconstruct several sinograms with these settings")
        sino_label = QLabel("Sinogram")
        sino_label.setBuddy(self.sino_combo)
        backend_label = QLabel("Backend")
        backend_label.setBuddy(backend)
        bar = row(sino_label, self.sino_combo, backend_label, backend, None,
                  self.reconstruct_batch_button, self.reconstruct_button)
        bar.layout().setStretch(1, 2)
        outer.addWidget(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        self.ctrl_scroll = ScrollColumn(max_width=430)
        split.addWidget(self.ctrl_scroll)
        ctrl = self.ctrl_scroll

        self.v = {
            "method": Var("osem"), "iters": Var(10), "backend": self.backend,
            "subsets": Var(4), "gevery": Var(5), "em_relaxation": Var(1.0), "ratio_cap": Var(1e6),
            "sensitivity_pct": Var("auto"), "gsigma": Var(0.4), "use_psf": Var(False),
            "fwhm": Var(3.0), "legacy": Var(False),
            "grid_mode": Var("sampled field"), "n_img": Var(128), "voxel_mm": Var(0.5),
            "model_coverage": Var(True),
            "rays_auto": Var(True), "rays_per_bin": Var(1), "bp_chunks": Var(1),
            "cor_mm": Var(0.0),
            "fbp_window": Var("ramp"), "fbp_cutoff": Var(1.0), "fbp_order": Var(5),
            "fbp_hard_cut": Var(True), "fbp_pad_mode": Var("pow2"), "fbp_pad_factor": Var(2),
            "fbp_interp": Var("none"), "fbp_interp_factor": Var(2), "fbp_legacy_scale": Var(False),
            "zoom": Var(1),
            "response_mode": Var("Conventional"), "doi_material": Var("LYSO"),
            "doi_mu": Var(str(CRYSTAL_MU_511["LYSO"])), "doi_face": Var(str(DEFAULT_FACE_WIDTH_MM)),
            "doi_face_order": Var("auto"), "doi_depth_order": Var("3"), "sv_lut": Var(""),
        }
        v = self.v

        box = ctrl.add(Section("Algorithm"))
        box.combo("Method", v["method"], METHOD_OPTIONS)
        self.em_box = ctrl.add(Section("Iterative (MLEM / OSEM)"))
        em = self.em_box
        em.spin("Iterations", v["iters"], 1, 500)
        em.spin("Subsets (OSEM)", v["subsets"], 1, 64)
        em.spin("Relaxation", v["em_relaxation"], 0.1, 1.0, step=0.05, decimals=2)
        em.entry("Ratio cap", v["ratio_cap"])
        em.entry("Min sensitivity (auto or %)", v["sensitivity_pct"],
                 tooltip="Auto uses 0.5% of peak sensitivity for analytical and automatic response; 0 keeps full support")
        em.spin("Gaussian every (iterations)", v["gevery"], 0, 100, tooltip="0 disables inter-iteration smoothing")
        em.spin("Gaussian sigma (px)", v["gsigma"], 0.0, 10.0, step=0.1, decimals=2)
        em.check("Treat bins no crystal pair reaches as unmeasured", v["model_coverage"],
                 tooltip="Uses the crystal-pair coverage of the acquisition as the EM sensitivity. "
                         "Off reproduces GimnTools 2.1.0, which treated those bins as zero counts.")
        em.check("Legacy EM (previous behaviour)", v["legacy"])

        response = self.response_box = ctrl.add(Section("Detector response model"))
        response.combo("EM model", v["response_mode"], RESPONSE_MODES)
        self.radial_box = QWidget()
        radial = QVBoxLayout(self.radial_box)
        radial.setContentsMargins(0, 0, 0, 0)
        rf = Form()
        radial.addLayout(rf)
        rf.spin("Radial PSF FWHM", v["fwhm"], 0.0, 30.0, step=0.1, decimals=3, suffix="mm")
        self.doi_box = QWidget()
        df = Form()
        self.doi_box.setLayout(df)
        df.note("Uses the selected sinogram's detector setup.")
        df.combo("Crystal material", v["doi_material"], CRYSTAL_MATERIALS)
        df.entry("Segment face (mm)", v["doi_face"])
        df.entry("μ at 511 keV (1/mm)", v["doi_mu"])
        df.entry("Face quadrature order", v["doi_face_order"], placeholder="auto")
        df.entry("Depth quadrature order", v["doi_depth_order"], placeholder="auto")
        self.sv_box = QWidget()
        sf = Form()
        self.sv_box.setLayout(sf)
        sf.file("SV-PSF LUT", v["sv_lut"], "lut.open", patterns=(("NPZ", "*.npz"),))
        sf.note("Exploratory until independently calibrated.")
        for widget in (self.radial_box, self.doi_box, self.sv_box):
            response.add(widget)
        self.save_psf = button("Save fitted PSF…", self._save_psf_map, icon_name="save")
        self.save_psf.setEnabled(False)
        response.add(row(button("Analytical LUT…", self._generate_analytical, icon_name="settings"),
                         self.save_psf, None))
        v["doi_material"].trace_add("write", self._set_material_mu)
        v["response_mode"].trace_add("write", self._show_method_options)
        v["method"].trace_add("write", self._show_method_options)

        grid = ctrl.add(Section("Image grid"))
        grid.combo("Mode", v["grid_mode"], ["sampled field", "sinogram", "matrix", "voxel", "matrix+voxel"],
                   tooltip="sampled field = FOV equals the sinogram's radial span, at the chosen voxel (recommended); "
                           "sinogram = matrix follows the radial bins (legacy); matrix/voxel = acquisition FOV on the "
                           "grid you ask for; matrix+voxel also redefines the FOV as n_img × voxel")
        grid.spin("Matrix (px)", v["n_img"], 8, 2048)
        grid.spin("Voxel", v["voxel_mm"], 0.0, 50.0, step=0.05, decimals=4, suffix="mm")
        grid.check("Rays per bin: automatic", v["rays_auto"])
        grid.spin("Rays per bin (manual)", v["rays_per_bin"], 1, 32)
        grid.spin("Backprojection chunks", v["bp_chunks"], 1, 32)
        grid.spin("Z upsample (display only)", v["zoom"], 1, 12)

        self.fbp_box = fbp = ctrl.add(Section("FBP filter"))
        fbp.combo("Window", v["fbp_window"], list(FBP_WINDOWS))
        fbp.spin("Cutoff (× Nyquist)", v["fbp_cutoff"], 0.05, 1.0, step=0.05, decimals=3)
        self.lbl_cutoff = fbp.add(hint(""))
        fbp.spin("Butterworth order", v["fbp_order"], 1, 20)
        fbp.check("Rescale window onto the cutoff", v["fbp_hard_cut"])
        fbp.combo("Zero padding", v["fbp_pad_mode"], list(PAD_MODES))
        fbp.spin("Padding factor", v["fbp_pad_factor"], 1, 8)
        fbp.combo("Radial interpolation", v["fbp_interp"], ["none", "linear", "cubic", "conservative"])
        fbp.spin("Interpolation factor", v["fbp_interp_factor"], 1, 8)
        fbp.check("Legacy FBP scale (pre-0.4.1)", v["fbp_legacy_scale"])
        fbp.add(hint("Cutoff is a fraction of the radial Nyquist frequency (0.5 cycles/bin). Lowering it trades "
                     "resolution for noise; it is not a correction. Radial interpolation resamples the projections "
                     "before backprojection; the Siddon projector's sub-sampling is set by rays per bin."))
        for key in ("fbp_window", "fbp_cutoff", "fbp_interp", "fbp_interp_factor"):
            v[key].trace_add("write", self._update_fbp_hint)

        cbox = ctrl.add(Section("Centre of rotation"))
        cbox.spin("COR", v["cor_mm"], -1e4, 1e4, step=0.05, decimals=4, suffix="mm")
        cbox.add(row(button("Edit on the sinogram", self._goto_sinogram, icon_name="sinogram"), None))
        cbox.add(hint("Constant radial offset of the rotation axis, applied to the projector geometry. "
                      "It stays in sync with the line on the Sinogram page."))

        out = ctrl.add(Section("Result"))
        self.var_recon_name = Var("")
        out.entry("Name", self.var_recon_name, placeholder="<sinogram>_<method>")
        self.recon_tree = out.add(Table(("name", "shape", "spacing (mm)", "source"), (130, 80, 110, 80), height=6))
        self.recon_tree.setSelectionMode(Table.SelectionMode.SingleSelection)
        self.recon_tree.selection_changed.connect(self._show_selected)
        self.var_fmt = Var("mhd")
        fmt = QComboBox()
        fmt.addItems(["mhd", "nrrd"])
        bind(fmt, self.var_fmt)
        out.add(row(button("Add MHD…", self._add_mhd, icon_name="plus"),
                    button("Remove", self._remove, icon_name="trash"), None))
        out.add(row(None, fmt, button("Save volume…", self._save, icon_name="save")))

        view = QWidget()
        vlayout = QVBoxLayout(view)
        vlayout.setContentsMargins(0, 0, 0, 0)
        split.addWidget(view)
        split.setStretchFactor(1, 1)
        self.plot = PlotView((9, 4.6))
        self.fig = self.plot.figure
        self.canvas = self.plot.canvas
        vlayout.addWidget(self.plot, 1)
        sliders = QWidget()
        sl = QHBoxLayout(sliders)
        sl.setContentsMargins(0, 0, 0, 0)
        self.scales = {}
        for key, label in (("z", "Axial Z"), ("y", "Coronal Y"), ("x", "Sagittal X")):
            self.scales[key] = SliceSlider(label)
            self.scales[key].changed.connect(lambda _v: self.draw())
            sl.addWidget(self.scales[key])
        vlayout.addWidget(sliders)
        self.ctrl = ImageControls(self.draw, default_cmap="gray", default_mode="volume")
        vlayout.addWidget(self.ctrl)
        vlayout.addWidget(hint("Scroll over a view to change its slice."))
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.plot.empty("Reconstruct a sinogram to see axial, coronal and sagittal views")
        self.ax_ax = self.ax_co = self.ax_sa = None
        self.var_sino.trace_add("write", self._sync_cor_from_sino)
        self._show_method_options()

    # ---- visibility -----------------------------------------------------
    def _show_method_options(self):
        fbp = self.v["method"].get() == "fbp"
        self.em_box.setVisible(not fbp)
        self.response_box.setVisible(not fbp)
        self.fbp_box.setVisible(fbp)
        mode = self.v["response_mode"].get()
        self.radial_box.setVisible(mode == "Existing radial Gaussian")
        self.doi_box.setVisible(mode in ("DOI-aware", "DOI + residual SV response",
                                         "Analytical detector response", "Automatic SV-PSF"))
        self.sv_box.setVisible(mode in ("Spatially variant PSF", "DOI + residual SV response"))

    def set_psf_save_enabled(self, enabled):
        self.save_psf.setEnabled(bool(enabled))

    def _generate_analytical(self):
        from Gimntools.GimnRec.ui.qt.analytical import open_generator
        open_generator(self)

    # ---- lists (called from the workspace) ------------------------------
    def refresh_sino_list(self, select=None):
        names = [s["name"] for s in self.app.sinograms]
        current = self.var_sino.get()
        self.sino_combo.blockSignals(True)
        self.sino_combo.clear()
        self.sino_combo.addItems(names)
        self.sino_combo.blockSignals(False)
        if select and select in names:
            target = select
        elif current in names:
            target = current
        else:
            target = names[-1] if names else ""
        self.sino_combo.setCurrentText(target)
        self.var_sino.set(target)
        self._sync_cor_from_sino()

    def refresh_recon_list(self):
        self.recon_tree.blockSignals(True)
        self.recon_tree.clear()
        for r in self.app.reconstructions:
            sx, sy, sz = r.get("spacing", (1, 1, 1))
            shape = "×".join(str(d) for d in r["volume"].shape)
            self.recon_tree.insert(iid=r["name"], values=(r["name"], shape, f"{sx:.3g}, {sy:.3g}, {sz:.3g}",
                                                           r.get("source", "")))
        if self.current_recon and self.current_recon.get("name") in self.recon_tree.get_children():
            self.recon_tree.selection_set(self.current_recon["name"])
        self.recon_tree.blockSignals(False)

    def _goto_sinogram(self):
        entry = self.app.get_sinogram(self.var_sino.get())
        if entry is not None:
            self.app.sino = entry["sino"]
            self.app.sino_range_mm = entry["sino_range_mm"]
            self.app.fov_mm = entry["fov_mm"]
            self.app.angles = entry["angles"]
            self.app.last_source = entry["source"]
            self.app.current_sino_name = entry["name"]
            self.app.sino_panel.on_new()
        self.app.show_page("sinogram")

    def _set_material_mu(self):
        self.v["doi_mu"].set(str(CRYSTAL_MU_511.get(self.v["doi_material"].get(), "")))

    def _sync_cor_from_sino(self):
        entry = self.app.get_sinogram(self.var_sino.get())
        if entry is not None:
            self.v["cor_mm"].set(float(entry.get("cor_mm", 0.0)))
            if self._response_sino_name != entry["name"]:
                self._response_sino_name = entry["name"]
                cfg = entry.get("detector_config") or {}
                self.v["doi_material"].set(crystal_material(cfg.get("crystal_material")))
                override = cfg.get("mu_511_mm_inv")
                if override is not None:
                    self.v["doi_mu"].set(str(override))
                self.v["doi_face"].set(str(cfg.get("crystal_face_width_mm", DEFAULT_FACE_WIDTH_MM)))
        self._update_fbp_hint()

    def _update_fbp_hint(self):
        """Show the cutoff in physical units for the selected sinogram."""
        entry = self.app.get_sinogram(self.var_sino.get())
        if entry is None:
            self.lbl_cutoff.setText("Select a sinogram to see the cutoff in mm⁻¹.")
            return
        srange = float(entry.get("sino_range_mm") or 0.0)
        n_dist = int(entry["sino"].shape[1])
        if self.v["fbp_interp"].get() != "none":
            n_dist *= max(1, int(self.v["fbp_interp_factor"].get()))
        if srange <= 0 or n_dist <= 0:
            self.lbl_cutoff.setText("Unknown radial range.")
            return
        bin_mm = srange / n_dist
        nyq = 1.0 / (2.0 * bin_mm)
        cut = float(self.v["fbp_cutoff"].get())
        txt = (f"Bin {bin_mm:.4f} mm → Nyquist {nyq:.3f} mm⁻¹; cutoff {cut * nyq:.3f} mm⁻¹ "
               f"({cut * nyq * 10:.2f} cycles/cm)")
        if self.v["fbp_window"].get() == "butterworth":
            txt += ", −3 dB point"
        self.lbl_cutoff.setText(txt)

    # ---- jobs ------------------------------------------------------------
    def _recon_async(self):
        name = self.var_sino.get() or (self.app.sinograms[-1]["name"] if self.app.sinograms else "")
        if not name:
            messagebox.showwarning("No sinogram", "Build a sinogram on the GATE or PETSYS page first.", parent=self)
            return
        self.app.start_worker("reconstruction", self.app.run_recon, self._snapshot(), name,
                              self.var_recon_name.get())

    def _snapshot(self):
        return {key: SimpleNamespace(get=lambda value=var.get(): value) for key, var in self.v.items()}

    def _recon_batch(self):
        entries = tuple(self.app.sinograms)
        if not entries:
            messagebox.showwarning("No sinograms", "Build or load sinograms first.", parent=self)
            return
        selected = select_entries(self, entries, title="Reconstruct batch",
                                  prompt="Select sinograms to reconstruct with the current method and image grid.",
                                  hint_text="Each sinogram keeps its saved detector setup and COR.")
        if not selected:
            return
        snapshots = self._snapshot()
        prefix = self.var_recon_name.get().strip()

        def run():
            for entry in selected:
                cfg = entry.get("detector_config") or {}
                try:
                    material = crystal_material(cfg.get("crystal_material"))
                except ValueError as exc:
                    self.app.error(f"{entry['name']}: {exc}")
                    continue
                defaults = {
                    "doi_material": material,
                    "doi_mu": cfg.get("mu_511_mm_inv", CRYSTAL_MU_511.get(material, "")),
                    "doi_face": cfg.get("crystal_face_width_mm", DEFAULT_FACE_WIDTH_MM),
                    "cor_mm": entry.get("cor_mm", 0.0),
                }
                options = dict(snapshots)
                options.update({key: SimpleNamespace(get=lambda value=value: value) for key, value in defaults.items()})
                self.app.run_recon(options, entry["name"], f"{prefix}_{entry['name']}" if prefix else "")

        self.app.start_worker("reconstruct batch", run)

    def _add_mhd(self):
        path = self.app.session.choose("volume.open", filedialog.askopenfilename, parent=self,
                                       title="Add a reconstruction",
                                       filetypes=[("MHD/NRRD", "*.mhd *.nrrd")])
        if not path:
            return
        try:
            import SimpleITK as sitk
            img = sitk.ReadImage(path)
            arr = np.asarray(sitk.GetArrayFromImage(img), float)
            sp = img.GetSpacing()
            if img.GetDimension() != 3 or arr.ndim != 3:
                raise ValueError("Select a 3D scalar reconstruction")
            name = os.path.basename(path).rsplit(".", 1)[0]
            self.app.add_reconstruction({
                "name": name, "volume": arr, "spacing": (float(sp[0]), float(sp[1]), float(sp[2])),
                "origin": img.GetOrigin(), "direction": img.GetDirection(),
                "source": "MHD", "method": "external", "info": f"{name} {arr.shape}"})
            self.app.log(f"[recon+] MHD: {name} {arr.shape} spacing {tuple(round(s, 3) for s in sp)}")
        except Exception as exc:
            messagebox.showerror("Could not add the volume", str(exc), parent=self)

    def _remove(self):
        sel = self.recon_tree.selection()
        if not sel:
            return
        name = sel[0]
        self.app.reconstructions[:] = [r for r in self.app.reconstructions if r["name"] != name]
        if self.current_recon and self.current_recon.get("name") == name:
            self.current_recon = None
            self.set_psf_save_enabled(False)
        self.app._q.put(("recon_list_refresh", None))
        self.app.log(f"[recon−] removed: {name}")

    def _show_selected(self):
        sel = self.recon_tree.selection()
        if not sel:
            return
        entry = next((r for r in self.app.reconstructions if r["name"] == sel[0]), None)
        if entry is None or entry is self.current_recon:
            return
        self.current_recon = entry
        self.app.volume = entry["volume"]
        self.app.last_source = entry.get("source", "-")
        self.app.last_method = entry.get("method", "-")
        self.on_new_volume()

    def _save_psf_map(self):
        from Gimntools.GimnRec.analytical_response import save_analytical_lut
        entry = self.current_recon or {}
        payload = entry.get("psf_lut_bytes")
        if payload is None:
            return
        path = self.app.session.choose("lut.save", filedialog.asksaveasfilename, parent=self, title="Save PSF map",
                                       defaultextension=".npz", initialfile=f"{Path(entry['name']).name}_psf.npz",
                                       filetypes=[("NPZ LUT", "*.npz")])
        if path:
            try:
                save_analytical_lut(path, payload)
                self.app.log(f"[SV-PSF] Saved the fitted map to {path}")
            except OSError as exc:
                self.app.error(str(exc))

    def _voxel_sizes(self):
        if self.current_recon and self.current_recon.get("spacing"):
            return tuple(map(float, self.current_recon["spacing"]))
        nx = self.app.volume.shape[2] if self.app.volume is not None else 128
        dxy = self.app.fov_mm / nx if self.app.fov_mm else 1.0
        entry = self.app.get_sinogram(self.app.current_sino_name)
        dz = self.app._axial_spacing(entry, dxy) if entry else dxy
        return dxy, dxy, dz / (getattr(self.app, "vol_zoom", 1) or 1)

    def on_new_volume(self):
        if self.current_recon is not self._displayed_recon:
            if self._displayed_recon is not None:
                if self.ctrl.mode.get() == "manual":
                    self._displayed_recon["display_limits"] = (self.ctrl.vmin.get(), self.ctrl.vmax.get())
                else:
                    self._displayed_recon.pop("display_limits", None)
            limits = (self.current_recon or {}).get("display_limits")
            if limits is not None:
                self.ctrl.vmin.set(limits[0])
                self.ctrl.vmax.set(limits[1])
                self.ctrl.mode.set("manual")
            elif self.ctrl.mode.get() == "manual":
                self.ctrl.mode.set("volume")
            self._displayed_recon = self.current_recon
        self.set_psf_save_enabled(self.current_recon and self.current_recon.get("psf_lut_bytes"))
        nz, ny, nx = self.app.volume.shape
        for key, n in (("z", nz), ("y", ny), ("x", nx)):
            self.scales[key].set_maximum(n - 1)
            self.scales[key].set(n // 2, emit=False)
        self.refresh_recon_list()
        self.draw()

    def _on_scroll(self, event):
        if self.app.volume is None or event.inaxes is None:
            return
        key = {id(self.ax_ax): "z", id(self.ax_co): "y", id(self.ax_sa): "x"}.get(id(event.inaxes))
        if key is not None:
            self.scales[key].step(1 if event.button == "up" else -1)

    def draw(self):
        if self.app.volume is None:
            return
        v = self.app.volume
        nz, ny, nx = v.shape
        z = min(max(self.scales["z"].get(), 0), nz - 1)
        y = min(max(self.scales["y"].get(), 0), ny - 1)
        x = min(max(self.scales["x"].get(), 0), nx - 1)
        sx, sy, sz = self._voxel_sizes()
        rec = self.current_recon or {}
        origin = rec.get("origin") if rec.get("method", "").startswith("LM-") else None
        low = np.asarray(origin) - np.asarray((sx, sy, sz)) / 2 if origin is not None else (0, 0, 0)
        x_range = (low[0], low[0] + nx * sx)
        y_range = (low[1], low[1] + ny * sy)
        z_range = (low[2], low[2] + nz * sz)
        cmap = self.ctrl.get_cmap()
        self.fig.clear()
        axes = self.fig.subplots(1, 3)
        self.ax_ax, self.ax_co, self.ax_sa = axes
        artist = None
        for i, (ax, img, title, ext, labels) in enumerate([
            (self.ax_ax, v[z], f"Axial · Z {z}", x_range + y_range, ("x (mm)", "y (mm)")),
            (self.ax_co, v[:, y, :], f"Coronal · Y {y}", x_range + z_range, ("x (mm)", "z (mm)")),
            (self.ax_sa, v[:, :, x], f"Sagittal · X {x}", y_range + z_range, ("y (mm)", "z (mm)")),
        ]):
            vmin, vmax = self.ctrl.clim(img, v, update_display=(i == 0))
            artist = show_image(self.app, ax, img, cmap=cmap, origin="lower", extent=ext, aspect="equal",
                                vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(labels[0], fontsize=8)
            ax.set_ylabel(labels[1], fontsize=8)
            ax.tick_params(labelsize=7)
        if artist is not None:
            self.fig.colorbar(artist, ax=list(axes), shrink=0.8, label="intensity (a.u.)")
        name = self.current_recon["name"] if self.current_recon else self.app.last_source
        self.fig.suptitle(f"{name} · {self.app.last_method}", fontsize=11)
        self.canvas.draw_idle()

    def _save(self):
        if self.app.volume is None:
            messagebox.showwarning("No volume", "Reconstruct or select a volume first.", parent=self)
            return
        fmt = self.var_fmt.get()
        base = self.current_recon["name"] if self.current_recon else self.app.last_source
        path = self.app.session.choose("volume.save", filedialog.asksaveasfilename, parent=self,
                                       defaultextension=f".{fmt}", filetypes=[(fmt.upper(), f"*.{fmt}")],
                                       initialfile=f"{base}.{fmt}")
        if not path:
            return
        try:
            import SimpleITK as sitk
            sx, sy, sz = self._voxel_sizes()
            arr = np.asarray(self.app.volume).astype(np.float32)
            img = sitk.GetImageFromArray(arr)
            img.SetSpacing((sx, sy, sz))
            entry = self.current_recon or {}
            img.SetOrigin(entry.get("origin", (-(arr.shape[2] - 1) * sx / 2, -(arr.shape[1] - 1) * sy / 2,
                                               -(arr.shape[0] - 1) * sz / 2)))
            if "direction" in entry:
                img.SetDirection(entry["direction"])
            geometry = entry.get("geometry", {})
            if "detector_response" in geometry:
                img.SetMetaData("GimnToolsDetectorResponse", json.dumps(geometry["detector_response"]))
            sitk.WriteImage(img, path)
            self.app.log(f"[{fmt.upper()} saved] {path} (voxel {sx:.3f}×{sy:.3f}×{sz:.3f} mm)")
            self.app.notify(f"Volume saved to {path}")
        except Exception as exc:
            messagebox.showerror("Could not save the volume", str(exc), parent=self)
