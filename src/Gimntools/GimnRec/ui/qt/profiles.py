"""Saved-profile manager page."""

from types import SimpleNamespace

from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

from Gimntools.GimnRec.ui.qt.core import (
    ScrollColumn, Section, SplitLayout, Table, Var, button, hint, messagebox, row as hbox,
)




# ===========================================================================
#  Profiles (researcher / config / rsectors / calibration / experiment)
# ===========================================================================

class ProfilesPanel(QWidget):
    """CRUD for profiles stored in the local SQLite database.

    A profile groups: name, researcher, experiment, format, detector_config,
    rsectors, angles and calibration. On save, it captures the CURRENT state
    of the chosen format's page; on load, it restores that state into the page.
    """

    EMPTY = "No saved profiles yet. Fill in the form and save a snapshot of an acquisition page."

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.fields = SimpleNamespace(var_name=Var(""), var_pesq=Var(""), var_exp=Var(""), var_fmt=Var("petsys"))
        f = self.fields

        layout = SplitLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = ScrollColumn(max_width=380)
        layout.addWidget(left)
        form = left.add(Section("Profile"))
        form.entry("Profile name", f.var_name)
        form.entry("Researcher", f.var_pesq)
        form.entry("Experiment", f.var_exp)
        form.combo("Format", f.var_fmt, ["gate", "petsys"])
        self.txt_notes = QPlainTextEdit()
        self.txt_notes.setPlaceholderText("Optional notes")
        self.txt_notes.setMaximumHeight(90)
        self.txt_notes.setAccessibleName("Notes")
        form.field("Notes", self.txt_notes)
        form.add(button("Save profile", self._save, icon_name="save", primary=True,
                        tooltip="Store a snapshot of the selected format's page"))
        form.add(hint("The snapshot holds the detector configuration, angles, sector map and, for PETSYS, "
                      "the calibration currently shown on that page."))

        right = QVBoxLayout()
        layout.addLayout(right, 1)
        self.tree = Table(("Name", "Researcher", "Experiment", "Format", "Updated"), (150, 130, 160, 70, 150),
                          height=10)
        self.tree.setSelectionMode(Table.SelectionMode.SingleSelection)
        right.addWidget(self.tree, 1)
        self.empty_hint = hint(self.EMPTY)
        right.addWidget(self.empty_hint)
        right.addWidget(hbox(button("Load profile", self._load, icon_name="import"),
                             button("Remove profile", self._delete, icon_name="trash"), None,
                             button("Refresh list", self.refresh, icon_name="refresh")))
        self.refresh()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        import datetime
        profiles = self.app.store.list_profiles()
        self.app.refresh_acquisition_profiles(profiles)
        for p in profiles:
            ts = p.get("updated_at") or 0
            when = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else ""
            self.tree.insert(values=(p["name"], p.get("pesquisador", ""),
                             p.get("experimento", ""), p.get("fmt", ""), when))
        self.empty_hint.setVisible(not profiles)

    def _tab_for(self, fmt):
        return self.app.gate if fmt == "gate" else self.app.petsys

    def _save(self):
        f = self.fields
        name = f.var_name.get().strip()
        if not name:
            messagebox.showwarning("No name", "Give the profile a name.", parent=self)
            return
        fmt = f.var_fmt.get()
        tab = self._tab_for(fmt)
        try:
            cfg = tab.cfg_form.get_config()
            angles = tab.angles.get_angles()
            rsec = tab.angles.get_rsectors()
            calib = self.app.petsys.calibration if fmt == "petsys" else None
            self.app.store.save_profile(
                name, pesquisador=f.var_pesq.get(), experimento=f.var_exp.get(),
                fmt=fmt, detector_config=cfg, rsectors=rsec, angles=angles,
                calibration=calib, notes=self.txt_notes.toPlainText().strip())
            self.app.log(f"[profile] '{name}' saved (snapshot of the {fmt.upper()} tab).")
            self.refresh()
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=self)

    def _selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Select", "Select a profile in the list.", parent=self)
            return None
        return self.tree.item(sel[0], "values")[0]

    def _load(self):
        name = self._selected()
        if not name:
            return
        try:
            p = self.app.load_acquisition_profile(name)
        except ValueError as exc:
            self.app.error(str(exc))
            return
        f = self.fields
        fmt = str(p["fmt"]).strip().lower()
        # restore the profile form fields
        f.var_name.set(p["name"]); f.var_pesq.set(p.get("pesquisador", ""))
        f.var_exp.set(p.get("experimento", "")); f.var_fmt.set(fmt)
        self.txt_notes.setPlainText(p.get("notes", "") or "")
        self.app.show_page(fmt)

    def _delete(self):
        name = self._selected()
        if not name:
            return
        if messagebox.askyesno("Remove", f"Remove profile '{name}'?", parent=self):
            self.app.store.delete_profile(name)
            self.refresh()
            self.app.log(f"[profile] '{name}' removed.")
