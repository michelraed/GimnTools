"""Publication figure composer page."""

from types import SimpleNamespace

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QAbstractItemView, QScrollArea, QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.ui.qt.core import (
    PlotView, ScrollColumn, Section, SessionToolbar, SliceSlider, SplitLayout, Var, bind,
    button, choice_box, filedialog, hint, messagebox, row as hbox, set_choices,
)




# ===========================================================================
#  Figure composer: publication-ready figure
# ===========================================================================

PLANES = ("Axial", "Coronal", "Sagittal")
CMAPS = ["gray", "gray_r", "viridis", "inferno", "magma", "plasma", "hot",
         "cividis", "bone", "jet", "turbo"]


def _f(txt):
    """Parse an optional float entry ('' -> None)."""
    txt = (txt or "").strip()
    if txt == "":
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def _range_edits(low, high):
    """Two small entries for an optional minimum and maximum."""
    edits = []
    for var, name in ((low, "minimum"), (high, "maximum")):
        edit = bind(QLineEdit(), var)
        edit.setPlaceholderText(name[:3])
        edit.setMaximumWidth(80)
        edit.setAccessibleName(name.capitalize())
        edits.append(edit)
    return edits


class PlotReconPanel(QWidget):
    """Compose a publication figure as a ROW x COLUMN grid of panels.

    Model
    -----
    * A **column** is one *case* being compared. It fixes the anatomical
      location once (plane, slice index and column heading) so that every
      row of that column shows the SAME slice of the SAME object. That is
      the only way an FBP-vs-MLEM comparison down a column is meaningful.
    * A **row** is one representation of that case, and is one of two kinds:

      ``sinogram``  the measured data. The panel does not ask the user which
                    sinogram to draw: it is looked up from the reconstruction
                    placed in a chosen *reference row* of the same column,
                    via that reconstruction's ``source`` field, which
                    ``run_recon`` sets to the name of the sinogram it
                    actually reconstructed. The figure therefore cannot show
                    a sinogram next to a reconstruction that did not come
                    from it.
      ``image``     a reconstruction. Each cell of the row picks one
                    reconstruction from the registry, so a row can be "FBP"
                    and the next row "MLEM".

    Every row carries its own supertitle, colormap, scaling mode and default
    vmin/vmax; every cell may override vmin/vmax. Sinogram rows are scaled
    independently of image rows, which is required because counts and
    reconstructed concentration are different quantities.

    Honest note on slice-matched sinograms: a sinogram is indexed by the
    AXIAL index of the volume, so a slice-matched sinogram only exists when
    the column's plane is Axial. For Coronal/Sagittal the panel shows the
    sinogram summed over slices and says so in the panel title, rather than
    pretending a per-slice sinogram exists.
    """

    ROW_KINDS = ("image", "sinogram")
    EMPTY = ("Select reconstructions in the list and choose Add as columns,\n"
             "then add an image or sinogram row.")

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.rows = []             # ordered list of row dicts
        self.columns = []          # ordered list of column dicts
        self._uid = 0
        self.fields = SimpleNamespace(
            v_aspect=Var("equal"), v_row_title_pos=Var("left"), v_fs_title=Var(11.0), v_fs_row=Var(12.0),
            v_fs_label=Var(10.0), v_fs_tick=Var(9.0), v_fs_cbar=Var(8.0), v_colw=Var(3.2), v_dpi=Var(300),
            v_suptitle=Var(""), v_letters=Var(False), v_letter_color=Var("white"), v_cbars=Var(True),
            v_family=Var("sans-serif"), v_axes_off=Var(False), v_col_titles_top=Var(True), v_fmt=Var("png"),
            v_wspace=Var(0.06), v_hspace=Var(0.06), v_cbar_pad=Var(0.03),
        )
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self.update_preview)
        self._build_ui()

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        f = self.fields
        layout = SplitLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = ScrollColumn(max_width=440)
        layout.addWidget(left)

        # --- available reconstructions -------------------------------
        box = left.add(Section("Available reconstructions"))
        self.avail = QListWidget()
        self.avail.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.avail.setMinimumHeight(110)
        self.avail.setAccessibleName("Available reconstructions")
        box.add(self.avail)
        box.add(hbox(button("Add as columns", self._add_selected_as_columns, icon_name="right",
                            tooltip="One column per selected reconstruction, side by side"),
                     button("Add as a row", self._add_selected_as_row, icon_name="down",
                            tooltip="One image row filled with the selected reconstructions, in order"),
                     None, button("", self.refresh_available, icon_name="refresh", flat=True,
                                  tooltip="Refresh the list")))
        box.add(hint("Add as columns makes one column per selected reconstruction. Add as a row makes one "
                     "image row and fills the existing columns in order, which is how you stack FBP over MLEM."))

        # --- rows -----------------------------------------------------
        rbox = left.add(Section("Rows (top to bottom)"))
        rbox.add(hbox(button("Image row", lambda: self._add_row("image"), icon_name="plus"),
                      button("Sinogram row", lambda: self._add_row("sinogram"), icon_name="plus"),
                      None, button("Clear rows", self._clear_rows, icon_name="trash")))
        self.row_host = QWidget()
        self.row_layout = QVBoxLayout(self.row_host)
        self.row_layout.setContentsMargins(0, 0, 0, 0)
        rbox.add(self.row_host)

        # --- columns --------------------------------------------------
        cbox = left.add(Section("Columns (left to right)"))
        cbox.add(hbox(button("Empty column", lambda: self._add_column(), icon_name="plus"),
                      None, button("Clear columns", self._clear_columns, icon_name="trash")))
        self.col_host = QWidget()
        self.col_layout = QVBoxLayout(self.col_host)
        self.col_layout.setContentsMargins(0, 0, 0, 0)
        cbox.add(self.col_host)

        # --- style ----------------------------------------------------
        st = left.add(Section("Style"))
        st.combo("Image aspect", f.v_aspect, ["equal", "auto"])
        st.combo("Row title position", f.v_row_title_pos, ["left", "above", "off"])
        st.spin("Column title font", f.v_fs_title, 4.0, 48.0, step=0.5, decimals=1, suffix="pt")
        st.spin("Row title font", f.v_fs_row, 4.0, 48.0, step=0.5, decimals=1, suffix="pt")
        st.spin("Axis label font", f.v_fs_label, 4.0, 48.0, step=0.5, decimals=1, suffix="pt")
        st.spin("Tick font", f.v_fs_tick, 4.0, 48.0, step=0.5, decimals=1, suffix="pt")
        st.spin("Colorbar font", f.v_fs_cbar, 4.0, 48.0, step=0.5, decimals=1, suffix="pt")
        st.spin("Column width", f.v_colw, 0.5, 20.0, step=0.1, decimals=2, suffix="in")
        st.spin("Horizontal spacing", f.v_wspace, 0.0, 1.0, step=0.02, decimals=2,
                tooltip="Extra gap between columns, as a fraction of the panel width. The layout already "
                        "keeps titles, labels and colorbars apart; raise this if they still touch.")
        st.spin("Vertical spacing", f.v_hspace, 0.0, 1.0, step=0.02, decimals=2,
                tooltip="Extra gap between rows, as a fraction of the panel height")
        st.spin("Colorbar gap", f.v_cbar_pad, 0.0, 0.3, step=0.01, decimals=2,
                tooltip="Space between each image and its colorbar, as a fraction of the panel width")
        st.entry("Figure title", f.v_suptitle)
        st.combo("Font family", f.v_family, ["sans-serif", "serif", "monospace"])
        st.check("Show colorbars", f.v_cbars)
        st.check("Column titles only on the top row", f.v_col_titles_top)
        st.check("Hide axes (ticks and mm labels)", f.v_axes_off)
        st.check("Panel letters (a), (b), …", f.v_letters)
        st.combo("Letter colour", f.v_letter_color, ["white", "black", "yellow", "red"])

        ex = left.add(Section("Export"))
        ex.combo("Format", f.v_fmt, ["png", "pdf", "svg", "tiff"])
        ex.spin("Resolution", f.v_dpi, 50, 1200, step=50, suffix="dpi")
        ex.add(hbox(button("Update preview", self.update_preview, icon_name="refresh"),
                    button("Save figure…", self.save_figure, icon_name="save", primary=True), None))

        # --- preview --------------------------------------------------
        right = QVBoxLayout()
        layout.addLayout(right, 1)
        # Not themed: the preview is drawn on white exactly as it will be exported.
        self.plot = PlotView((8, 6), themed=False, toolbar=False)
        self.fig = self.plot.figure
        self.canvas = self.plot.canvas
        right.addWidget(SessionToolbar(self.canvas, self))
        # The preview keeps the exported figure size in inches (scaled to fit), so its layout is what you save.
        self.plot_scroll = QScrollArea()
        self.plot_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_scroll.setWidget(self.plot)
        right.addWidget(self.plot_scroll, 1)
        right.addWidget(hint("The preview shows the exported layout on white at screen resolution; the saved "
                             "file uses the resolution set under Export."))
        for name in ("v_aspect", "v_row_title_pos", "v_fs_title", "v_fs_row", "v_fs_label", "v_fs_tick",
                     "v_fs_cbar", "v_colw", "v_suptitle", "v_letters", "v_letter_color", "v_cbars",
                     "v_family", "v_axes_off", "v_col_titles_top",
                     "v_wspace", "v_hspace", "v_cbar_pad"):
            getattr(f, name).trace_add("write", self._debounced_preview)
        self.refresh_available()
        self.update_preview()

    # ------------------------------------------------------------------
    #  registry helpers
    # ------------------------------------------------------------------
    def refresh_available(self):
        self.avail.clear()
        for r in self.app.reconstructions:
            self.avail.addItem(f"{r['name']}  {r['volume'].shape}")
        for row in self.rows:
            if row["kind"].get() == "image":
                self._refresh_row_cell_choices(row)
        self._refresh_ref_row_choices()

    def _rec_names(self):
        return [r["name"] for r in self.app.reconstructions]

    def _rec_by_name(self, name):
        return next((r for r in self.app.reconstructions
                     if r["name"] == name), None)

    def _selected_recs(self):
        return [self.app.reconstructions[i] for i in sorted(ix.row() for ix in self.avail.selectedIndexes())]

    def _next_uid(self):
        self._uid += 1
        return self._uid

    @staticmethod
    def _discard(widget):
        widget.setParent(None)
        widget.deleteLater()

    @staticmethod
    def _relayout(layout, widgets):
        for widget in widgets:
            layout.removeWidget(widget)
        for widget in widgets:
            layout.addWidget(widget)

    # ------------------------------------------------------------------
    #  rows
    # ------------------------------------------------------------------
    def _add_row(self, kind, title=None, recs=None):
        uid = self._next_uid()
        card = Section(f"{kind.capitalize()} row")
        row = {
            "uid": uid, "frame": card,
            "kind": Var(kind),
            "title": Var(title if title is not None
                         else ("Sinogram" if kind == "sinogram" else "Reconstruction")),
            "cmap": Var("viridis" if kind == "sinogram" else "gray"),
            "scale": Var("per-panel"),
            "vmin": Var(""), "vmax": Var(""),
            "cbar_label": Var("counts" if kind == "sinogram" else ""),
            "height": Var(2.2 if kind == "sinogram" else 3.0),
            "ref_row": Var(""),   # sinogram rows only
            "cells": [],          # image rows: one cell / column
        }

        card.outer.insertWidget(0, hbox(None,
                      button("", lambda r=row: self._move_row(r, -1), icon_name="up", flat=True,
                             tooltip="Move row up"),
                      button("", lambda r=row: self._move_row(r, +1), icon_name="down", flat=True,
                             tooltip="Move row down"),
                      button("", lambda r=row: self._remove_row(r), icon_name="trash", flat=True,
                             tooltip="Remove row")))
        card.entry("Row title", row["title"])
        card.combo("Colormap", row["cmap"], CMAPS)
        card.combo("Scale", row["scale"], ["per-panel", "shared in row"],
                   tooltip="shared in row: every panel of the row uses the same minimum and maximum")
        lo, hi = _range_edits(row["vmin"], row["vmax"])
        card.field("Default range", hbox(lo, hi, None), tooltip="Optional minimum and maximum for the row")
        card.spin("Height (in)", row["height"], 0.3, 50.0, step=0.1, decimals=2)
        card.entry("Colorbar label", row["cbar_label"])

        if kind == "sinogram":
            row["ref_combo"] = card.field("Sinogram of", choice_box(row["ref_row"]))
            card.add(hint("The sinogram of each column is looked up from the reconstruction in the chosen row, "
                          "through the source recorded when it was reconstructed. Per-column ranges are set in "
                          "the column boxes below."))
        else:
            row["cell_host"] = QWidget()
            cells = QVBoxLayout(row["cell_host"])
            cells.setContentsMargins(0, 0, 0, 0)
            cells.setSpacing(3)
            card.add(hint("One image per column: reconstruction, then optional minimum and maximum."))
            card.add(row["cell_host"])

        for key in ("title", "cmap", "scale", "vmin", "vmax", "cbar_label", "height", "ref_row"):
            row[key].trace_add("write", self._debounced_preview)
        self.rows.append(row)
        self.row_layout.addWidget(card)
        if kind == "image":
            self._sync_row_cells(row)
            if recs:
                for i, rec in enumerate(recs):
                    if i < len(row["cells"]):
                        row["cells"][i]["rec"].set(rec["name"])
        self._refresh_ref_row_choices()
        if kind == "image" and recs:
            self._on_cell_changed()      # cells now define the slice range
        else:
            self.update_preview()
        return row

    def _remove_row(self, row):
        self._discard(row["frame"])
        self.rows.remove(row)
        self._refresh_ref_row_choices()
        self.update_preview()

    def _clear_rows(self):
        for r in list(self.rows):
            self._discard(r["frame"])
        self.rows = []
        self._refresh_ref_row_choices()
        self.update_preview()

    def _move_row(self, row, delta):
        i = self.rows.index(row)
        j = i + delta
        if not (0 <= j < len(self.rows)):
            return
        self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
        self._relayout(self.row_layout, [r["frame"] for r in self.rows])
        self.update_preview()

    def _image_rows(self):
        return [r for r in self.rows if r["kind"].get() == "image"]

    def _row_label(self, row):
        return f"row {self.rows.index(row) + 1}: {row['title'].get()}"

    def _refresh_ref_row_choices(self):
        labels = [self._row_label(r) for r in self._image_rows()]
        for row in self.rows:
            if row["kind"].get() != "sinogram" or "ref_combo" not in row:
                continue
            set_choices(row["ref_combo"], row["ref_row"], labels)

    def _ref_image_row(self, sino_row):
        """Resolve the reference image row of a sinogram row."""
        img_rows = self._image_rows()
        if not img_rows:
            return None
        want = sino_row["ref_row"].get()
        for r in img_rows:
            if self._row_label(r) == want:
                return r
        return img_rows[0]

    # ------------------------------------------------------------------
    #  columns
    # ------------------------------------------------------------------
    def _add_column(self, title=None):
        uid = self._next_uid()
        card = Section("Column")
        col = {
            "uid": uid, "frame": card,
            "title": Var(title or f"case {len(self.columns)+1}"),
            "plane": Var("Axial"),
            "slice": Var(0),
            "sino_vmin": Var(""),
            "sino_vmax": Var(""),
        }
        card.outer.insertWidget(0, hbox(None,
                      button("", lambda c=col: self._move_column(c, -1), icon_name="left", flat=True,
                             tooltip="Move column left"),
                      button("", lambda c=col: self._move_column(c, +1), icon_name="right", flat=True,
                             tooltip="Move column right"),
                      button("", lambda c=col: self._remove_column(c), icon_name="trash", flat=True,
                             tooltip="Remove column")))
        card.entry("Column title", col["title"])
        plane = choice_box(col["plane"], PLANES)
        plane.activated.connect(lambda _i, c=col: self._on_plane(c))
        col["lbl_mm"] = QLabel("—")
        col["lbl_mm"].setProperty("role", "hint")
        card.field("Plane", hbox(plane, col["lbl_mm"], None))
        col["scale_w"] = SliceSlider("Slice")
        col["scale_w"].changed.connect(lambda v, c=col: (c["slice"].set(v), self._debounced_preview()))
        col["slice"].trace_add("write", lambda c=col: c["scale_w"].set(c["slice"].get(), emit=False))
        card.add(col["scale_w"])
        lo, hi = _range_edits(col["sino_vmin"], col["sino_vmax"])
        card.field("Sinogram range", hbox(lo, hi, None), tooltip="Optional minimum and maximum for sinogram rows")
        for key in ("title", "sino_vmin", "sino_vmax"):
            col[key].trace_add("write", self._debounced_preview)

        self.columns.append(col)
        self.col_layout.addWidget(card)
        for row in self._image_rows():
            self._sync_row_cells(row)
        self._on_plane(col)
        return col

    def _remove_column(self, col):
        i = self.columns.index(col)
        self._discard(col["frame"])
        self.columns.remove(col)
        for row in self._image_rows():
            if i < len(row["cells"]):
                self._discard(row["cells"][i]["frame"])
                del row["cells"][i]
        self.update_preview()

    def _clear_columns(self):
        for c in list(self.columns):
            self._discard(c["frame"])
        self.columns = []
        for row in self._image_rows():
            for cell in row["cells"]:
                self._discard(cell["frame"])
            row["cells"] = []
        self.update_preview()

    def _move_column(self, col, delta):
        i = self.columns.index(col)
        j = i + delta
        if not (0 <= j < len(self.columns)):
            return
        self.columns[i], self.columns[j] = self.columns[j], self.columns[i]
        for row in self._image_rows():
            if max(i, j) < len(row["cells"]):
                row["cells"][i], row["cells"][j] = row["cells"][j], row["cells"][i]
                self._relayout(row["cell_host"].layout(), [cell["frame"] for cell in row["cells"]])
                self._renumber_cells(row)
        self._relayout(self.col_layout, [c["frame"] for c in self.columns])
        self.update_preview()

    def _add_selected_as_columns(self):
        recs = self._selected_recs()
        if not recs:
            messagebox.showinfo("Select", "Select one or more reconstructions.", parent=self)
            return
        rows = self._image_rows()
        if not rows:
            rows = [self._add_row("image", title="Reconstruction")]
        for rec in recs:
            col = self._add_column(title=rec["name"])
            i = self.columns.index(col)
            if i < len(rows[0]["cells"]):
                rows[0]["cells"][i]["rec"].set(rec["name"])
        # The slice slider is bounded by the column's reference volume, which
        # only exists once the cells above have been filled in.
        self._on_cell_changed()

    def _add_selected_as_row(self):
        recs = self._selected_recs()
        if not recs:
            messagebox.showinfo("Select", "Select one or more reconstructions.", parent=self)
            return
        while len(self.columns) < len(recs):
            self._add_column()
        title = recs[0].get("method", "Reconstruction")
        if all(r.get("method") == title for r in recs):
            title = str(title).upper()
        self._add_row("image", title=title, recs=recs)

    def _on_plane(self, col):
        n = self._n_slices(col)
        col["scale_w"].set_maximum(max(0, n - 1))
        if col["slice"].get() >= n:
            col["slice"].set(max(0, n // 2))
        col["scale_w"].set(col["slice"].get(), emit=False)
        self._debounced_preview()

    def _column_ref_rec(self, col):
        """First reconstruction present in this column, top row first.

        Used to define the column's slice range and its physical geometry.
        """
        j = self.columns.index(col)
        for row in self.rows:
            if row["kind"].get() != "image":
                continue
            if j < len(row["cells"]):
                rec = self._rec_by_name(row["cells"][j]["rec"].get())
                if rec is not None:
                    return rec
        return None

    def _n_slices(self, col):
        rec = self._column_ref_rec(col)
        if rec is None:
            return 1
        vol = rec["volume"]
        p = col["plane"].get()
        return (vol.shape[0] if p == "Axial"
                else vol.shape[1] if p == "Coronal" else vol.shape[2])

    # ------------------------------------------------------------------
    #  cells (one per image row per column)
    # ------------------------------------------------------------------
    def _sync_row_cells(self, row):
        """Make the row have exactly one cell per existing column."""
        host = row.get("cell_host")
        if host is None:
            return
        while len(row["cells"]) > len(self.columns):
            self._discard(row["cells"].pop()["frame"])
        while len(row["cells"]) < len(self.columns):
            j = len(row["cells"])
            frame = QWidget()
            fl = QHBoxLayout(frame)
            fl.setContentsMargins(0, 0, 0, 0)
            fl.setSpacing(4)
            cell = {"frame": frame, "rec": Var(""), "vmin": Var(""), "vmax": Var("")}
            cell["label"] = QLabel(f"c{j+1}")
            cell["combo"] = choice_box(cell["rec"])
            cell["combo"].setAccessibleName(f"Reconstruction for column {j+1}")
            cell["combo"].activated.connect(lambda _i: self._on_cell_changed())
            lo, hi = _range_edits(cell["vmin"], cell["vmax"])
            fl.addWidget(cell["label"])
            fl.addWidget(cell["combo"], 1)
            fl.addWidget(lo)
            fl.addWidget(hi)
            for key in ("vmin", "vmax"):
                cell[key].trace_add("write", self._debounced_preview)
            host.layout().addWidget(frame)
            row["cells"].append(cell)
        self._refresh_row_cell_choices(row)

    @staticmethod
    def _renumber_cells(row):
        for j, cell in enumerate(row["cells"]):
            cell["label"].setText(f"c{j+1}")

    def _refresh_row_cell_choices(self, row):
        names = [""] + self._rec_names()
        for cell in row["cells"]:
            set_choices(cell["combo"], cell["rec"], names)

    def _on_cell_changed(self):
        for col in self.columns:
            self._on_plane(col)
        self.update_preview()

    # ------------------------------------------------------------------
    #  data extraction
    # ------------------------------------------------------------------
    @staticmethod
    def _view(rec, plane, idx):
        """(image, extent_mm, xlabel, ylabel, position_mm) for one slice.

        Volume is (Z, Y, X); spacing is (dx, dy, dz). Extents are centred on
        the origin, consistent with the exported MHD/NRRD geometry.
        """
        vol = rec["volume"]
        dx, dy, dz = rec["spacing"]
        nz, ny, nx = vol.shape
        idx = int(np.clip(idx, 0,
                          {"Axial": nz, "Coronal": ny, "Sagittal": nx}[plane] - 1))
        if plane == "Axial":
            return (vol[idx, :, :],
                    [-nx*dx/2, nx*dx/2, -ny*dy/2, ny*dy/2],
                    "x (mm)", "y (mm)", idx*dz - nz*dz/2 + dz/2)
        if plane == "Coronal":
            return (vol[:, idx, :],
                    [-nx*dx/2, nx*dx/2, -nz*dz/2, nz*dz/2],
                    "x (mm)", "z (mm)", idx*dy - ny*dy/2 + dy/2)
        return (vol[:, :, idx],
                [-ny*dy/2, ny*dy/2, -nz*dz/2, nz*dz/2],
                "y (mm)", "z (mm)", idx*dx - nx*dx/2 + dx/2)

    def _sino_for(self, sino_row, col):
        """Sinogram of a column: (array, extent, note, source_name) or None.

        The sinogram is NOT chosen by hand: it is the one recorded as the
        ``source`` of the reconstruction sitting in the reference row of the
        same column. If that reconstruction was imported from disk rather
        than reconstructed here, no source exists and the panel says so.
        """
        ref_row = self._ref_image_row(sino_row)
        if ref_row is None:
            return None
        j = self.columns.index(col)
        if j >= len(ref_row["cells"]):
            return None
        rec = self._rec_by_name(ref_row["cells"][j]["rec"].get())
        if rec is None:
            return None
        entry = self.app.get_sinogram(rec.get("source", ""))
        if entry is None:
            return None
        sino = entry["sino"]                      # (n_slices, n_dist, n_ang)
        srange = float(entry.get("sino_range_mm") or 0.0)
        ext = ([0.0, 180.0, -srange/2, srange/2] if srange > 0
               else [0.0, 180.0, 0, sino.shape[1]])
        if col["plane"].get() == "Axial":
            z = int(np.clip(col["slice"].get(), 0, sino.shape[0] - 1))
            return sino[z], ext, f"slice {z}", entry["name"]
        return (sino.sum(axis=0), ext, "summed over slices", entry["name"])

    # ------------------------------------------------------------------
    #  figure
    # ------------------------------------------------------------------
    def _build_figure(self, fig, resize=True):
        with matplotlib.rc_context({"font.family": self.fields.v_family.get()}):
            self._build_figure_inner(fig, resize)

    def _msg(self, fig, text):
        ax = fig.add_subplot(111); ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", color="#555555")

    def _build_figure_inner(self, fig, resize):
        f = self.fields
        fig.clear()
        if not self.rows or not self.columns:
            self._msg(fig, self.EMPTY)
            return

        rows, cols = self.rows, self.columns
        nrows, ncols = len(rows), len(cols)
        fs_t = float(f.v_fs_title.get()); fs_r = float(f.v_fs_row.get())
        fs_l = float(f.v_fs_label.get()); fs_k = float(f.v_fs_tick.get())
        fs_c = float(f.v_fs_cbar.get())
        show_cbar = bool(f.v_cbars.get())
        letters = bool(f.v_letters.get())
        axes_off = bool(f.v_axes_off.get())
        titles_top = bool(f.v_col_titles_top.get())
        row_pos = f.v_row_title_pos.get()
        aspect = f.v_aspect.get()

        w = max(0.5, float(f.v_colw.get()))
        heights = [max(0.3, float(r["height"].get())) for r in rows]
        if resize:
            fig.set_size_inches(ncols * w, sum(heights))
        # Constrained layout reserves room for titles, tick labels and colorbars, which
        # tight_layout ignored for fig.colorbar(ax=...) and let overlap the next panel.
        fig.set_layout_engine("constrained", w_pad=0.04, h_pad=0.04,
                              wspace=float(f.v_wspace.get()), hspace=float(f.v_hspace.get()))
        gs = fig.add_gridspec(nrows, ncols, height_ratios=heights)

        # Per-column mm position of the displayed slice, from the column's
        # reference reconstruction; also refreshes the sidebar label.
        pos_mm = {}
        for col in cols:
            rec = self._column_ref_rec(col)
            if rec is None:
                pos_mm[col["uid"]] = None
                col["lbl_mm"].setText("—")
            else:
                _, _, _, _, p = self._view(rec, col["plane"].get(),
                                           col["slice"].get())
                pos_mm[col["uid"]] = p
                col["lbl_mm"].setText(f"{p:+.2f} mm")

        # --- gather every panel's data first, so 'shared in row' can be
        #     computed from exactly the slices that will be displayed ---
        panels = {}
        for i, row in enumerate(rows):
            kind = row["kind"].get()
            for j, col in enumerate(cols):
                if kind == "sinogram":
                    s = self._sino_for(row, col)
                    panels[(i, j)] = (
                        None if s is None
                        else {"data": s[0], "ext": s[1], "note": s[2],
                              "src": s[3], "xl": "projection angle (deg)",
                              "yl": "r (mm)"})
                else:
                    rec = (self._rec_by_name(row["cells"][j]["rec"].get())
                           if j < len(row["cells"]) else None)
                    if rec is None:
                        panels[(i, j)] = None
                    else:
                        img, ext, xl, yl, _ = self._view(
                            rec, col["plane"].get(), col["slice"].get())
                        panels[(i, j)] = {"data": img, "ext": ext, "xl": xl,
                                          "yl": yl, "rec": rec,
                                          "note": rec["name"]}

        shared = {}
        for i, row in enumerate(rows):
            if row["scale"].get() != "shared in row":
                continue
            vals = [panels[(i, j)]["data"] for j in range(ncols)
                    if panels[(i, j)] is not None]
            if vals:
                shared[i] = (min(float(v.min()) for v in vals),
                             max(float(v.max()) for v in vals))

        k = 0
        for i, row in enumerate(rows):
            kind = row["kind"].get()
            cmap = row["cmap"].get()
            row_vmin, row_vmax = _f(row["vmin"].get()), _f(row["vmax"].get())
            for j, col in enumerate(cols):
                ax = fig.add_subplot(gs[i, j])
                p = panels[(i, j)]
                if p is None:
                    ax.axis("off")
                    ax.text(0.5, 0.5,
                            "no sinogram\n(source not recorded)"
                            if kind == "sinogram" else "no reconstruction",
                            ha="center", va="center", fontsize=fs_l,
                            color="#888")
                    k += 1
                    continue

                # vmin/vmax precedence: cell override > row default >
                # shared-in-row > matplotlib autoscale.
                if kind == "sinogram":
                    vmin = _f(col["sino_vmin"].get())
                    vmax = _f(col["sino_vmax"].get())
                else:
                    cell = row["cells"][j]
                    vmin, vmax = _f(cell["vmin"].get()), _f(cell["vmax"].get())
                if vmin is None:
                    vmin = row_vmin
                if vmax is None:
                    vmax = row_vmax
                if i in shared:
                    vmin = shared[i][0] if vmin is None else vmin
                    vmax = shared[i][1] if vmax is None else vmax

                im = ax.imshow(p["data"], cmap=cmap, origin="lower",
                                extent=p["ext"], vmin=vmin, vmax=vmax,
                                aspect="auto" if kind == "sinogram" else aspect)

                if axes_off:
                    ax.set_xticks([]); ax.set_yticks([])
                else:
                    ax.set_xlabel(p["xl"], fontsize=fs_l)
                    ax.set_ylabel(p["yl"], fontsize=fs_l)
                    ax.tick_params(labelsize=fs_k)

                # Column heading: on the top row only (default) or on each.
                if j >= 0 and (i == 0 or not titles_top):
                    head = col["title"].get()
                    if kind != "sinogram" and pos_mm[col["uid"]] is not None:
                        head += (f"\n{col['plane'].get()} · "
                                 f"{pos_mm[col['uid']]:+.2f} mm")
                    elif kind == "sinogram":
                        head += f"\n{p['src']} · {p['note']}"
                    ax.set_title(head, fontsize=fs_t)
                elif kind == "sinogram":
                    ax.set_title(f"{p['src']} · {p['note']}", fontsize=fs_t)

                # Row supertitle, on the leftmost panel.
                if j == 0 and row_pos != "off" and row["title"].get():
                    if row_pos == "left":
                        ax.annotate(row["title"].get(),
                                    xy=(0, 0.5), xycoords="axes fraction",
                                    xytext=(-fs_r * 4.2, 0),
                                    textcoords="offset points",
                                    rotation=90, ha="center", va="center",
                                    fontsize=fs_r, fontweight="bold")
                    else:  # above: must clear the column title, which may
                           # itself be two lines tall on the top row
                        title_lines = len(ax.get_title().split("\n")) \
                            if ax.get_title() else 0
                        dy = fs_r * 0.8 + title_lines * fs_t * 1.5
                        ax.annotate(row["title"].get(),
                                    xy=(0, 1), xycoords="axes fraction",
                                    xytext=(0, dy),
                                    textcoords="offset points",
                                    ha="left", va="bottom",
                                    fontsize=fs_r, fontweight="bold")

                if show_cbar:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=float(f.v_cbar_pad.get()))
                    cb.ax.tick_params(labelsize=fs_c)
                    if row["cbar_label"].get():
                        cb.set_label(row["cbar_label"].get(), fontsize=fs_c)

                if letters:
                    ax.text(0.02, 0.97, f"({chr(ord('a') + k)})",
                            transform=ax.transAxes, ha="left", va="top",
                            fontsize=fs_t, color=f.v_letter_color.get(),
                            fontweight="bold")
                k += 1

        if f.v_suptitle.get():
            fig.suptitle(f.v_suptitle.get(), fontsize=fs_r + 2)

    # ------------------------------------------------------------------
    #  preview / export
    # ------------------------------------------------------------------
    def _debounced_preview(self):
        self._preview_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._debounced_preview()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._debounced_preview()

    def _fit_preview(self):
        """Size the canvas so the figure keeps its exported size in inches, scaled to the viewport."""
        view = self.plot_scroll.viewport().size()
        ratio = self.canvas.device_pixel_ratio
        if self.rows and self.columns:
            f = self.fields
            width = len(self.columns) * max(0.5, float(f.v_colw.get()))
            height = sum(max(0.3, float(r["height"].get())) for r in self.rows)
            scale = min(max(min(view.width() / width, view.height() / height), 40.0), 150.0)   # px per inch
            self.fig.set_dpi(scale * ratio)
            self.fig.set_size_inches(width, height)
            self.plot.setFixedSize(round(width * scale), round(height * scale))
        else:
            self.fig.set_dpi(100 * ratio)
            self.plot.setFixedSize(max(view.width(), 200), max(view.height(), 150))
            self.fig.set_size_inches(self.plot.width() / 100, self.plot.height() / 100)

    def update_preview(self):
        self._preview_timer.stop()
        try:
            self.fig.set_layout_engine("none")   # tight_layout below; the figure is built constrained
            self._fit_preview()
            self._build_figure(self.fig, resize=False)
            self.canvas.draw_idle()
        except Exception as e:
            self.app.error(f"[plot] {e}")

    def save_figure(self):
        if not self.rows or not self.columns:
            messagebox.showinfo("Nothing to save",
                                "Add at least one row and one column.", parent=self)
            return
        fmt = self.fields.v_fmt.get()
        path = self.app.session.choose(
            "figure.save", filedialog.asksaveasfilename, parent=self, defaultextension=f".{fmt}",
            filetypes=[(fmt.upper(), f"*.{fmt}")],
        )
        if not path:
            return
        try:
            dpi = int(self.fields.v_dpi.get())
            out = Figure(figsize=(4, 3), dpi=dpi)
            self._build_figure(out)
            out.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
            self.app.log(f"[plot] figure saved: {path} ({dpi} dpi, "
                         f"{out.get_size_inches()[0]:.1f}×"
                         f"{out.get_size_inches()[1]:.1f} in, "
                         f"{len(self.rows)}×{len(self.columns)} panels)")
            messagebox.showinfo("Saved", f"Figure saved to:\n{path}", parent=self)
        except Exception as e:
            messagebox.showerror("Save error", str(e), parent=self)
