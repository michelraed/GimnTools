"""NEMA NU 4-2008 resolution analysis page."""

import os
from math import hypot
from types import SimpleNamespace

import matplotlib.patches as patches
import numpy as np
from matplotlib.backend_bases import MouseButton
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QPlainTextEdit, QRadioButton, QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.quality_metrics import roi_metrics
from Gimntools.GimnRec.ui.qt.core import (
    ImageControls, PlotView, ScrollColumn, Section, SliceSlider, SplitLayout, Table, Var,
    button, filedialog, hint, messagebox, row as hbox,
)




def _radios(var, options, command=None, horizontal=False):
    """Radio buttons bound to ``var``; ``options`` are (text, value) pairs."""
    holder = QWidget()
    layout = QHBoxLayout(holder) if horizontal else QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4 if not horizontal else 12)
    group = QButtonGroup(holder)
    buttons = {}
    for text, value in options:
        radio = QRadioButton(text)
        group.addButton(radio)
        layout.addWidget(radio)
        buttons[value] = radio
        radio.toggled.connect(lambda on, v=value: on and var.get() != v and var.set(v))
    if horizontal:
        layout.addStretch(1)

    def show():
        if var.get() in buttons:
            buttons[var.get()].setChecked(True)

    var.trace_add("write", show)
    show()
    if command is not None:
        var.trace_add("write", command)
    return holder


# ===========================================================================
#  NEMA tab: FWHM analysis (NEMA NU 4-2008) with ROIs
# ===========================================================================

class NemaPanel(QWidget):
    """Multi-image FWHM analyzer (NEMA NU 4-2008).

    - Image list (loaded MHD and/or imported reconstructions); each image
      keeps ITS OWN ROIs/measurements and is individually selectable.
    - ROIs: square/circle of user-defined size, free contour, and
      drag-resizable; copy/replicate and reposition.
    - Exports an Excel file with ONE SHEET per image (its ROI metrics).
    - Shared image controls (colormap, vmin/vmax) + slice scrolling.
    """

    EMPTY = "Import reconstructions or add an MHD volume, then select an image to place ROIs."
    PENDING = "Draw a ROI on the image to see its FWHM (NEMA NU 4-2008) and statistics."

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.images = []        # [{name, array, spacing(dx,dy,dz), rois:[...]}]
        self.cur = -1
        self.current_slice = 0
        self.fields = SimpleNamespace(plane=Var("Axial"), roi_shape=Var("square"),
                                      side=Var(21.0), radius=Var(10.0))
        self.selected_roi = None
        self.pending = None
        self.ax = None
        self._drawing = False
        self._moving = False
        self._press = None
        self._free_pts = []
        self.current_patch = None
        self._ruler_view = None
        self._ruler_points = None
        self._ruler_dragging = False
        self._ruler_artists = None
        self._build_ui()

    def _build_ui(self):
        f = self.fields
        layout = SplitLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = ScrollColumn(max_width=380)
        layout.addWidget(left)

        images = left.add(Section("Images"))
        self.img_tree = images.add(Table(("Name", "Shape"), (150, 110), height=5))
        self.img_tree.setSelectionMode(Table.SelectionMode.SingleSelection)
        self.img_tree.selection_changed.connect(self._on_image_select)
        images.add(hbox(button("Add MHD…", self._add_mhd, icon_name="plus"),
                        button("Import", self._import_recons, icon_name="import",
                               tooltip="Import the reconstructions of this session"),
                        button("", self._remove_image, icon_name="trash", flat=True,
                               tooltip="Remove the selected image"), None))

        view = left.add(Section("View"))
        view.field(None, _radios(f.plane, [(p, p) for p in ("Axial", "Coronal", "Sagittal")],
                                 command=self.update_image, horizontal=True))
        self.slice_slider = SliceSlider("Slice")
        self.slice_slider.changed.connect(self.on_slice_change)
        view.add(self.slice_slider)
        view.add(hint("Scroll over the image to change slice."))

        tools = left.add(Section("ROI tool"))
        tools.field(None, _radios(f.roi_shape, [("Square (side)", "square"), ("Circle (radius)", "circle"),
                                                ("Free contour", "free"), ("Move or select", "move"),
                                                ("Ruler (drag)", "ruler")]))
        tools.spin("Square side (px)", f.side, 1.0, 2000.0, step=1.0, decimals=1)
        tools.spin("Circle radius (px)", f.radius, 1.0, 2000.0, step=1.0, decimals=1)
        tools.note("Click for a fixed-size ROI; drag for a variable one.")
        tools.add(button("Clear ruler", self._clear_ruler))

        right = QVBoxLayout()
        layout.addLayout(right, 1)
        self.plot = PlotView((6, 6), toolbar=False)   # no pan/zoom tool: it would compete with ROI drawing
        self.fig = self.plot.figure
        self.canvas = self.plot.canvas
        right.addWidget(self.plot, 1)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.ctrl = ImageControls(self.update_image, default_cmap="gray", default_mode="volume")
        self.session_extra = {"nema.display": {"cmap": self.ctrl.cmap, "scale": self.ctrl.mode}}
        right.addWidget(self.ctrl)

        results = QWidget()
        results.setMaximumHeight(270)
        rl = QHBoxLayout(results)
        rl.setContentsMargins(0, 0, 0, 0)
        pending = Section("Pending ROI")
        self.stats_text = QPlainTextEdit()
        self.stats_text.setReadOnly(True)
        self.stats_text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.stats_text.setPlaceholderText(self.PENDING)
        self.stats_text.setAccessibleName("Pending ROI statistics")
        pending.add(self.stats_text)
        pending.add(hbox(button("Add to table", self._commit_pending, icon_name="plus", primary=True),
                         button("Copy ROI", self.copy_roi, icon_name="stack", tooltip="Copy the selected ROI"), None))
        rl.addWidget(pending, 3)
        table = Section("ROIs of the current image")
        self.tree = table.add(Table(("ID", "Shape", "FWHM X (mm)", "FWHM Y (mm)", "Max", "Mean", "Std"),
                                    (30, 56, 104, 104, 50, 50, 50), height=4))
        self.tree.setSelectionMode(Table.SelectionMode.SingleSelection)
        table.add(hbox(button("Remove", self.remove_roi, icon_name="trash", tooltip="Remove the selected ROI"),
                       button("Excel…", self.save_excel, icon_name="export",
                              tooltip="Export Excel, one sheet per image"),
                       button("CSV…", self.save_csv, icon_name="export",
                              tooltip="Export the ROIs of the current image as CSV"), None))
        rl.addWidget(table, 7)
        right.addWidget(results)
        self.plot.empty(self.EMPTY)

    # ---------- images ----------
    def cur_image(self):
        return self.images[self.cur] if 0 <= self.cur < len(self.images) else None

    def _cur_rois(self):
        im = self.cur_image()
        return im["rois"] if im else []

    def refresh_images(self):
        self.img_tree.blockSignals(True)
        self.img_tree.delete(*self.img_tree.get_children())
        for i, im in enumerate(self.images):
            self.img_tree.insert(iid=str(i), values=(im["name"], "×".join(str(d) for d in im["array"].shape)))
        if 0 <= self.cur < len(self.images):
            self.img_tree.selection_set(str(self.cur))
        self.img_tree.blockSignals(False)
        if self.cur < 0 and self.images:
            self.img_tree.selection_set("0")   # show the first image right away

    def _add_mhd(self):
        paths = self.app.session.choose(
            "volume.open", filedialog.askopenfilenames, parent=self,
            filetypes=[("MHD/NRRD", "*.mhd *.nrrd"), ("All files", "*.*")],
        )
        if not paths:
            return
        import SimpleITK as sitk
        for path in paths:
            try:
                img = sitk.ReadImage(path)
                arr = np.asarray(sitk.GetArrayFromImage(img), float)
                sp = img.GetSpacing()
                nm = os.path.basename(path).rsplit(".", 1)[0]
                self.images.append({"name": nm, "array": arr,
                                    "spacing": (float(sp[0]), float(sp[1]), float(sp[2])),
                                    "rois": []})
                self.app.log(f"[NEMA+] {nm} {arr.shape}")
            except Exception as e:
                messagebox.showerror("Error", f"{path}: {e}", parent=self)
        self.refresh_images()

    def _import_recons(self):
        existing = {im["name"] for im in self.images}
        n = 0
        for r in self.app.reconstructions:
            if r["name"] in existing:
                continue
            self.images.append({"name": r["name"],
                                "array": np.asarray(r["volume"], float),
                                "spacing": tuple(r.get("spacing", (1, 1, 1))),
                                "rois": []})
            n += 1
        self.refresh_images()
        self.app.log(f"[NEMA] imported {n} reconstruction(s) from the list.")

    def _remove_image(self):
        sel = self.img_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.images.pop(idx)
        self.cur = -1
        self.selected_roi = None
        self.pending = None
        self.img_tree.blockSignals(True)
        self.refresh_images()
        self.img_tree.blockSignals(False)
        self._clear_ruler()
        self.ax = None
        self.plot.empty(self.EMPTY)
        self.stats_text.clear()
        self.refresh_table()

    def _on_image_select(self):
        sel = self.img_tree.selection()
        if not sel:
            return
        self.cur = int(sel[0])
        self.current_slice = 0
        self.selected_roi = None; self.pending = None
        self.stats_text.clear()
        self.update_image(); self.refresh_table()

    # ---------- views ----------
    def get_current_view(self):
        im = self.cur_image()
        if im is None:
            return None, (1, 1)
        dx, dy, dz = im["spacing"]
        idx = self.current_slice
        arr = im["array"]
        if self.fields.plane.get() == "Axial":
            return arr[idx, :, :], (dy, dx)
        elif self.fields.plane.get() == "Coronal":
            return arr[:, idx, :], (dz, dx)
        else:
            return arr[:, :, idx], (dz, dy)

    def max_slice(self):
        im = self.cur_image()
        if im is None:
            return 0
        z, y, x = im["array"].shape
        return {"Axial": z - 1, "Coronal": y - 1, "Sagittal": x - 1}[self.fields.plane.get()]

    def update_image(self, *args):
        im = self.cur_image()
        if im is None:
            return
        ms = self.max_slice()
        if self.current_slice > ms:
            self.current_slice = ms
        self.slice_slider.set_maximum(ms)
        self.slice_slider.set(self.current_slice, emit=False)
        plane = self.fields.plane.get()
        view = (self.cur, plane, self.current_slice)
        if self._ruler_view != view:
            self._ruler_points = None
            self._ruler_dragging = False
            self._ruler_view = view
        data, _ = self.get_current_view()
        vmin, vmax = self.ctrl.clim(data, im["array"])
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.imshow(data, cmap=self.ctrl.get_cmap(), vmin=vmin, vmax=vmax)
        self.ax.set_title(f"{im['name']} · {plane} · slice {self.current_slice}", fontsize=9)
        self.ax.axis('off')
        for i, roi in enumerate(im["rois"]):
            if roi["plane"] == plane and roi["slice"] == self.current_slice:
                color = 'yellow' if i == self.selected_roi else 'lime'
                self._add_patch(self.ax, roi["shape"], roi["geom"], color)
                cx, cy = self._center(roi["shape"], roi["geom"])
                self.ax.text(cx, cy, str(i + 1), color=color, fontsize=10, weight='bold',
                             ha='center', va='center')
        self.current_patch = None
        self._ruler_artists = None
        if self._ruler_points is not None:
            self._draw_ruler()
        self.canvas.draw_idle()

    def on_slice_change(self, val):
        self.current_slice = int(float(val))
        self.update_image()

    def _on_scroll(self, event):
        if self.cur_image() is None:
            return
        self.current_slice = min(max(self.current_slice + (1 if event.button == "up" else -1),
                                     0), self.max_slice())
        self.update_image()

    # ---------- ROI geometry ----------
    @staticmethod
    def _center(shape, geom):
        if shape == "square":
            return geom["x0"] + geom["size"] / 2, geom["y0"] + geom["size"] / 2
        if shape == "circle":
            return geom["cx"], geom["cy"]
        pts = geom["points"]
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    @staticmethod
    def _translate(shape, geom, dx, dy):
        if shape == "square":
            geom["x0"] += dx; geom["y0"] += dy
        elif shape == "circle":
            geom["cx"] += dx; geom["cy"] += dy
        else:
            geom["points"] = [(p[0] + dx, p[1] + dy) for p in geom["points"]]

    @staticmethod
    def _add_patch(ax, shape, geom, color, ls='-'):
        if shape == "square":
            ax.add_patch(patches.Rectangle((geom["x0"], geom["y0"]), geom["size"],
                         geom["size"], linewidth=1.5, edgecolor=color, facecolor='none',
                         linestyle=ls))
        elif shape == "circle":
            ax.add_patch(patches.Circle((geom["cx"], geom["cy"]), geom["r"], linewidth=1.5,
                         edgecolor=color, facecolor='none', linestyle=ls))
        else:
            ax.add_patch(patches.Polygon(geom["points"], closed=True, linewidth=1.5,
                         edgecolor=color, facecolor='none', linestyle=ls))

    def create_temp_patch(self, shape, geom):
        # redraw the base image and overlay the temporary patch (dashed cyan)
        self.update_image()
        self._add_patch(self.ax, shape, geom, 'cyan', ls='--')
        self.canvas.draw_idle()

    def _pick_roi(self, x, y):
        best, bestd = None, 1e9
        plane = self.fields.plane.get()
        for i, roi in enumerate(self._cur_rois()):
            if roi["plane"] != plane or roi["slice"] != self.current_slice:
                continue
            cx, cy = self._center(roi["shape"], roi["geom"])
            d = ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5
            if d < bestd:
                best, bestd = i, d
        thr = max(15.0, float(self.fields.side.get()))
        return best if bestd <= thr else None

    def _clear_ruler(self):
        self._ruler_points = None
        self._ruler_dragging = False
        if self._ruler_artists is not None:
            for artist in self._ruler_artists:
                artist.remove()
            self._ruler_artists = None
            self.canvas.draw_idle()

    def _draw_ruler(self):
        (sx, sy), (ex, ey) = self._ruler_points
        _, (sp_v, sp_h) = self.get_current_view()
        distance = hypot((ex - sx) * sp_h, (ey - sy) * sp_v)
        if self._ruler_artists is None:
            line, = self.ax.plot([], [], color="cyan", marker="o", markersize=4,
                                 linewidth=1.5, zorder=5)
            label = self.ax.annotate("", (0, 0), xytext=(0, 8), textcoords="offset points",
                                     ha="center", color="white", zorder=6,
                                     bbox={"facecolor": "black", "alpha": 0.8, "pad": 2})
            self._ruler_artists = line, label
        line, label = self._ruler_artists
        line.set_data((sx, ex), (sy, ey))
        label.xy = ((sx + ex) / 2, (sy + ey) / 2)
        label.set_text(f"{distance:.2f} mm")

    def _extend_ruler(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            self._ruler_points = self._ruler_points[0], (event.xdata, event.ydata)
            self._draw_ruler()
            self.canvas.draw_idle()

    # ---------- interaction ----------
    def on_click(self, event):
        if self.ax is None or event.inaxes != self.ax or self.cur_image() is None:
            return
        mode = self.fields.roi_shape.get()
        if mode == "ruler":
            if event.button == MouseButton.LEFT and event.xdata is not None and event.ydata is not None:
                point = (event.xdata, event.ydata)
                self._ruler_points = point, point
                self._ruler_dragging = True
                self._extend_ruler(event)
            return
        self._press = (event.xdata, event.ydata)
        if mode == "move":
            self.selected_roi = self._pick_roi(event.xdata, event.ydata)
            self._moving = self.selected_roi is not None
            self.update_image()
            return
        if mode == "free":
            self._free_pts = [(event.xdata, event.ydata)]
        self._drawing = True

    def on_drag(self, event):
        if self._ruler_dragging:
            self._extend_ruler(event)
            return
        if self.ax is None or event.inaxes != self.ax or self.cur_image() is None or event.xdata is None:
            return
        mode = self.fields.roi_shape.get()
        if mode == "move" and self._moving and self.selected_roi is not None:
            sx, sy = self._press
            roi = self._cur_rois()[self.selected_roi]
            self._translate(roi["shape"], roi["geom"], event.xdata - sx, event.ydata - sy)
            self._press = (event.xdata, event.ydata)
            self.update_image()
            return
        if not self._drawing:
            return
        sx, sy = self._press
        if mode == "square":
            side = max(abs(event.xdata - sx), abs(event.ydata - sy))
            x0 = sx if event.xdata > sx else sx - side
            y0 = sy if event.ydata > sy else sy - side
            self.create_temp_patch("square", {"x0": x0, "y0": y0, "size": side})
        elif mode == "circle":
            r = max(1.0, ((event.xdata - sx) ** 2 + (event.ydata - sy) ** 2) ** 0.5)
            self.create_temp_patch("circle", {"cx": sx, "cy": sy, "r": r})
        elif mode == "free":
            self._free_pts.append((event.xdata, event.ydata))
            self.create_temp_patch("free", {"points": self._free_pts})

    def on_release(self, event):
        if self._ruler_dragging:
            if event.button == MouseButton.LEFT:
                self._ruler_dragging = False
                self._extend_ruler(event)
            return
        mode = self.fields.roi_shape.get()
        if mode == "move":
            if self._moving and self.selected_roi is not None:
                self._recompute(self.selected_roi); self.refresh_table()
            self._moving = False
            return
        if not self._drawing:
            return
        self._drawing = False
        sx, sy = self._press
        ex = event.xdata if event.xdata is not None else sx
        ey = event.ydata if event.ydata is not None else sy
        moved = (abs(ex - sx) + abs(ey - sy)) > 2
        if mode == "square":
            if moved:
                side = max(abs(ex - sx), abs(ey - sy))
                x0 = sx if ex > sx else sx - side; y0 = sy if ey > sy else sy - side
            else:
                side = float(self.fields.side.get()); x0 = sx - side / 2; y0 = sy - side / 2
            self._make_pending("square", {"x0": x0, "y0": y0, "size": max(1.0, side)})
        elif mode == "circle":
            r = ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5 if moved else float(self.fields.radius.get())
            self._make_pending("circle", {"cx": sx, "cy": sy, "r": max(1.0, r)})
        elif mode == "free" and len(self._free_pts) >= 3:
            self._make_pending("free", {"points": list(self._free_pts)})

    # ---------- metrics / table ----------
    def _make_pending(self, shape, geom):
        data, (sp_v, sp_h) = self.get_current_view()
        m = roi_metrics(data, shape, geom, sp_v, sp_h)
        if m is None:
            return
        self.pending = {"shape": shape, "geom": geom, "plane": self.fields.plane.get(),
                        "slice": self.current_slice, "metrics": m}
        self.update_image()
        self._add_patch(self.ax, shape, geom, 'cyan', ls='--')
        self.canvas.draw_idle()
        self.stats_text.setPlainText(
            f"[NEMA NU 4-2008] shape={shape}\n"
            f"FWHM X: {m['FWHM_X_px']:.2f} px | {m['FWHM_X_mm']:.2f} mm\n"
            f"FWHM Y: {m['FWHM_Y_px']:.2f} px | {m['FWHM_Y_mm']:.2f} mm\n"
            "----------------------------------------\n"
            f"Max: {m['Max']} | Min: {m['Min']}\n"
            f"Mean: {m['Mean']} | Std: {m['Std']}")

    def _recompute(self, idx):
        roi = self._cur_rois()[idx]
        data, (sp_v, sp_h) = self.get_current_view()
        m = roi_metrics(data, roi["shape"], roi["geom"], sp_v, sp_h)
        if m:
            roi["metrics"] = m

    def _commit_pending(self):
        im = self.cur_image()
        if im is None or self.pending is None:
            self.app.notify("Draw a ROI on the image first.")
            return
        im["rois"].append(self.pending)
        self.pending = None
        self.refresh_table(); self.update_image()

    def copy_roi(self):
        im = self.cur_image()
        if im is None or self.selected_roi is None:
            messagebox.showinfo("Copy", "Select a ROI (Move or select tool) to copy.", parent=self)
            return
        import copy as _copy
        roi = _copy.deepcopy(im["rois"][self.selected_roi])
        self._translate(roi["shape"], roi["geom"], 6, 6)   # offset the copy
        self._recompute_into(roi)
        im["rois"].append(roi)
        self.selected_roi = len(im["rois"]) - 1
        self.refresh_table(); self.update_image()

    def _recompute_into(self, roi):
        data, (sp_v, sp_h) = self.get_current_view()
        m = roi_metrics(data, roi["shape"], roi["geom"], sp_v, sp_h)
        if m:
            roi["metrics"] = m

    def remove_roi(self):
        im = self.cur_image()
        sel = self.tree.selection()
        if im is None or not sel:
            return
        idx = self.tree.get_children().index(sel[0])
        im["rois"].pop(idx)
        self.selected_roi = None
        self.refresh_table(); self.update_image()

    def refresh_table(self):
        self.tree.delete(*self.tree.get_children())
        for i, roi in enumerate(self._cur_rois()):
            m = roi["metrics"]
            self.tree.insert(values=(i + 1, roi["shape"], m["FWHM_X_mm"],
                             m["FWHM_Y_mm"], m["Max"], m["Mean"], m["Std"]))

    # ---------- export ----------
    def _rois_dataframe(self, im):
        import pandas as pd
        rows = []
        for i, roi in enumerate(im["rois"]):
            cx, cy = self._center(roi["shape"], roi["geom"])
            m = roi["metrics"]
            rows.append({"ID": i + 1, "shape": roi["shape"], "plane": roi["plane"],
                         "slice": roi["slice"], "center_x_px": round(cx, 1),
                         "center_y_px": round(cy, 1), **m})
        cols = ["ID", "shape", "plane", "slice", "center_x_px", "center_y_px",
                "FWHM_X_px", "FWHM_X_mm", "FWHM_Y_px", "FWHM_Y_mm",
                "Max", "Min", "Mean", "Std"]
        return pd.DataFrame(rows, columns=cols)

    @staticmethod
    def _sheet_name(name, used):
        bad = '[]:*?/\\'
        s = "".join(c for c in str(name) if c not in bad)[:31] or "image"
        base = s; i = 2
        while s in used:
            suf = f"_{i}"; s = base[:31 - len(suf)] + suf; i += 1
        used.add(s)
        return s

    def save_excel(self):
        if not self.images:
            messagebox.showinfo("No images", "Load images first.", parent=self)
            return
        path = self.app.session.choose(
            "nema.save", filedialog.asksaveasfilename, parent=self, defaultextension=".xlsx",
            filetypes=[("Excel", "*.xlsx")],
        )
        if not path:
            return
        try:
            import pandas as pd
            used = set()
            with pd.ExcelWriter(path, engine="openpyxl") as xw:
                for im in self.images:
                    df = self._rois_dataframe(im)
                    df.to_excel(xw, sheet_name=self._sheet_name(im["name"], used), index=False)
            self.app.log(f"[NEMA] Excel saved: {path} ({len(self.images)} sheet(s))")
            messagebox.showinfo("Saved", f"Excel saved:\n{path}\n(1 sheet per image)", parent=self)
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=self)

    def save_csv(self):
        im = self.cur_image()
        if im is None or not im["rois"]:
            self.app.notify("Add at least one ROI to the table before exporting.")
            return
        path = self.app.session.choose(
            "nema.save", filedialog.asksaveasfilename, parent=self, defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if path:
            self._rois_dataframe(im).to_csv(path, index=False)
            messagebox.showinfo("Saved", "CSV exported.", parent=self)
