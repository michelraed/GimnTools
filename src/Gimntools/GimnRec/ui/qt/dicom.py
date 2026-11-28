"""DICOM series export from the shared reconstruction list."""

from types import SimpleNamespace

from PySide6.QtWidgets import QVBoxLayout, QWidget

from Gimntools.GimnRec.dicom_export import DEFAULT_EQUIPMENT, export_dicom_series
from Gimntools.GimnRec.ui.qt.core import Section, Var, bind, button, filedialog, hint, messagebox
from Gimntools.GimnRec.ui.qt.em import choice_box, set_choices


class DicomPanel(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.fields = SimpleNamespace(study=Var(""), equipment=Var(DEFAULT_EQUIPMENT))
        self.reconstruction = Var("")
        self.detail = Var("")
        self.result = Var("")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        box = Section("DICOM export")
        box.setMaximumWidth(620)
        self.selection = box.field("Reconstruction", choice_box(self.reconstruction))
        box.entry("Study name", self.fields.study, tooltip="Written to the series description of every slice")
        box.entry("Equipment name", self.fields.equipment)
        box.field(None, bind(hint(""), self.detail))
        self.export_button = button("Export DICOM series…", self._export, icon_name="export", primary=True)
        box.add(self.export_button)
        layout.addWidget(box)
        layout.addWidget(bind(hint(""), self.result))
        layout.addStretch(1)
        self.reconstruction.trace_add("write", self._update_selection)
        self.refresh()

    def _selected(self):
        name = self.reconstruction.get()
        return next((entry for entry in self.app.reconstructions if entry["name"] == name), None)

    def refresh(self):
        names = [entry["name"] for entry in self.app.reconstructions]
        set_choices(self.selection, self.reconstruction, names)
        self._update_selection()

    def _update_selection(self, *_):
        entry = self._selected()
        self.export_button.setEnabled(bool(entry))
        if entry:
            dimensions = " × ".join(map(str, entry["volume"].shape[::-1]))
            spacing = " × ".join(f"{value:.4g}" for value in entry["spacing"])
            self.detail.set(f"{dimensions} voxels · {spacing} mm")
        else:
            self.detail.set("No reconstruction available. Reconstruct a sinogram or add a volume first.")

    def _export(self):
        entry = self._selected()
        if entry is None:
            return
        study, equipment = self.fields.study.get().strip(), self.fields.equipment.get().strip()
        if not study or not equipment:
            messagebox.showwarning("DICOM export", "Enter the study and equipment names.", parent=self)
            return
        directory = self.app.session.choose(
            "dicom.save", filedialog.askdirectory, directory=True, parent=self,
            title="Choose the DICOM destination",
        )
        if not directory:
            return

        def run():
            try:
                output = export_dicom_series(
                    entry["volume"], entry["spacing"], directory,
                    study_name=study, series_name=entry["name"], equipment_name=equipment,
                    origin=entry.get("origin"), direction=entry.get("direction"),
                )
            except (OSError, ValueError) as exc:
                self.app.error(f"DICOM export: {exc}")
            else:
                self.app._q.put(("dicom_ready", str(output)))

        if self.app.start_worker("DICOM export", run):
            self.result.set("Exporting DICOM series...")

    def export_ready(self, directory):
        self.result.set(f"Saved series in {directory}")
