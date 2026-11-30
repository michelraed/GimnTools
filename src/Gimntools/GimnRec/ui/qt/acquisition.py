"""GATE and PETSYS acquisition pages: detector setup, angles, sinogram building."""

import json
import os
import traceback

import numpy as np
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QTabWidget, QVBoxLayout, QWidget,
)

from Gimntools.GimnRec.data_loaders import generate_rsector_angle
from Gimntools.GimnRec.detector_response import CRYSTAL_MATERIALS, DEFAULT_FACE_WIDTH_MM, crystal_material
from Gimntools.GimnRec.ui.qt.core import (
    ScrollColumn, Section, Table, Var, bind, button, filedialog, hint, messagebox, row,
)

PROCESS_AS_OPTIONS = ["GeneralGlobalPosition", "GateGlobalPositions", "CrystalID"]

_COMMON_COMBOS = [("crystal_type", "Crystal type", ["segmented", "monolithic"]),
                  ("rotate_along", "Rotation axis", ["x", "y", "z"]),
                  ("crystal_material", "Crystal material", CRYSTAL_MATERIALS)]
_GATE_COMBOS = [("process_as", "Process as", PROCESS_AS_OPTIONS)]
_COMMON_SCALARS = [
    ("pla_thickness", "PLA thickness (mm)", "float"),
    ("radius", "Radius (mm)", "float"),
    ("rotation_angles", "Rotation positions", "int"),
    ("arround", "Rotation span (180/360°)", "float"),
    ("detNum", "Detector heads", "int"),
    ("Half_FOV", "Half FOV (mm)", "float"),
    ("sino_range_mm", "Sinogram range (mm)", "float"),
    ("crystal_face_width_mm", "Segment face (mm)", "float"),
    ("mu_511_mm_inv", "μ override (1/mm)", "float"),
]
_PETSYS_SCALARS = [
    ("e_min", "Energy min (keV)", "float"),
    ("e_max", "Energy max (keV)", "float"),
    ("det_z_rotation", "Head z rotation (°)", "float"),
]
_CFG_ARRAYS = [
    ("crystal_size", "Crystal size (3 values, mm)", "float"),
    ("sipm_pitch", "SiPM pitch (2 values, mm)", "float"),
    ("sipm_pixel_n", "SiPM pixels (2 values)", "int"),
]
_CFG_DEFAULTS = {
    "process_as": "GeneralGlobalPosition", "crystal_type": "segmented",
    "rotate_along": "z", "pla_thickness": "0.0", "radius": "53",
    "rotation_angles": "10", "arround": "180", "detNum": "12",
    "Half_FOV": "53", "sino_range_mm": "53", "e_min": "450", "e_max": "650",
    "det_z_rotation": "90", "crystal_size": "20, 26.88, 26.88",
    "sipm_pitch": "3.36, 3.36", "sipm_pixel_n": "8, 8",
    "crystal_material": "LYSO", "crystal_face_width_mm": str(DEFAULT_FACE_WIDTH_MM),
}


class DetectorConfigForm(Section):
    """detector_config editor; ``fmt`` fixes data_from and the format-specific fields."""

    def __init__(self, app, fmt):
        super().__init__(f"Detector setup ({fmt.upper()})")
        self.app = app
        self.fmt = fmt.lower()
        self.vars = {}
        self._extra = {}
        combos = _COMMON_COMBOS + (_GATE_COMBOS if self.fmt == "gate" else [])
        scalars = _COMMON_SCALARS + ([] if self.fmt == "gate" else _PETSYS_SCALARS)
        fields = [(key, label, values) for key, label, values in combos]
        fields += [(key, label, None) for key, label, _ in scalars + _CFG_ARRAYS]

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        height = (len(fields) + 1) // 2
        for index, (key, label, values) in enumerate(fields):
            column, line = divmod(index, height)
            var = self.vars[key] = Var(_CFG_DEFAULTS.get(key, ""))
            if values is None:
                widget = bind(QLineEdit(), var)
                widget.setPlaceholderText("not set")
            else:
                widget = QComboBox()
                widget.addItems(values)
                bind(widget, var)
            widget.setToolTip(key)
            text = QLabel(label)
            text.setBuddy(widget)
            grid.addWidget(text, line, column * 2)
            grid.addWidget(widget, line, column * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.outer.insertLayout(0, grid)
        self.add(row(button("Load JSON…", self._load, icon_name="import"),
                     button("Export JSON…", self._save, icon_name="export"),
                     button("Validate", self._validate, icon_name="check"), None))
        self._scalar_kinds = {k: kind for k, _l, kind in (_COMMON_SCALARS + _PETSYS_SCALARS)}
        self._array_kinds = {k: kind for k, _l, kind in _CFG_ARRAYS}

    def get_config(self):
        cfg = dict(self._extra, data_from=self.fmt.upper())
        for key in self.vars:
            txt = self.vars[key].get().strip()
            if txt == "":
                continue
            if key in self._array_kinds:
                kind = self._array_kinds[key]
                parts = [p for p in txt.replace(";", ",").split(",") if p.strip() != ""]
                cfg[key] = np.asarray([int(float(p)) if kind == "int" else float(p) for p in parts])
            elif key in self._scalar_kinds:
                val = float(txt.replace(",", "."))
                cfg[key] = int(val) if self._scalar_kinds[key] == "int" else val
            else:
                cfg[key] = txt
        return cfg

    def _populate(self, cfg):
        source = str(cfg.get("data_from", self.fmt))
        if source.strip().lower() != self.fmt:
            raise ValueError(f"{source} configuration belongs in the {source.upper()} page")
        material = crystal_material(cfg.get("crystal_material"))
        self._extra = {key: value for key, value in cfg.items() if key not in self.vars and key != "data_from"}
        for key, var in self.vars.items():
            val = material if key == "crystal_material" else cfg.get(key, _CFG_DEFAULTS.get(key, ""))
            if isinstance(val, (list, tuple, np.ndarray)):
                var.set(", ".join(str(x) for x in np.asarray(val).tolist()))
            else:
                var.set("" if val is None else str(val))

    def _validate(self):
        from Gimntools.GimnRec.data_loaders import validate_detector_config
        try:
            warnings = validate_detector_config(dict(self.get_config()), self.fmt)
        except ValueError as exc:
            self.app.error(str(exc))
            return
        for w in warnings:
            self.app.log(f"[WARNING] {w}")
        if not warnings:
            self.app.log(f"[{self.fmt.upper()}] detector setup is valid.")
            self.app.notify(f"{self.fmt.upper()} detector setup is valid")
        else:
            self.app.notify(f"{len(warnings)} warning(s) in the detector setup — see the log")

    def _load(self):
        from Gimntools.GimnRec.data_loaders import load_detector_config
        path = self.app.session.choose(f"{self.fmt}.geometry.open", filedialog.askopenfilename, parent=self,
                                       title="Load detector_config.json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self._populate(load_detector_config(path))
            self.app.log(f"[{self.fmt.upper()}] setup loaded from {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Could not load the detector setup", str(exc), parent=self)

    def _save(self):
        from Gimntools.GimnRec.data_loaders import save_detector_config
        path = self.app.session.choose(f"{self.fmt}.geometry.save", filedialog.asksaveasfilename, parent=self,
                                       title="Export detector_config.json", defaultextension=".json",
                                       filetypes=[("JSON", "*.json")], initialfile="detector_config.json")
        if not path:
            return
        try:
            save_detector_config(self.get_config(), path)
            self.app.log(f"[{self.fmt.upper()}] setup exported to {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Could not export the detector setup", str(exc), parent=self)


class AngleRsectorPanel(Section):
    """Detector heads, their rsector IDs and angles (angle column is editable)."""

    def __init__(self, fmt, log_fn=None, default_n=12):
        super().__init__("Detector angles and rsectors")
        self.fmt = fmt
        self._log = log_fn or (lambda m: None)
        self.var_n = Var(default_n)
        self.spin("Detector heads", self.var_n, 1, 512)
        self.add(row(button("Generate 0–360°", self.generate, icon_name="refresh"),
                     button("Load angles…", self._load_angles, icon_name="import"),
                     button("Load rsectors…", self._load_rsectors, icon_name="import"), None))
        self.tree = self.add(Table(("rsectorID", "detector", "angle_deg"), (90, 140, 90), height=5,
                                   editable=("angle_deg",)))
        self.tree.itemChanged.connect(self._check_angle)
        self.add(hint("Double-click an angle to edit it."))
        self.add(row(button("Export angles…", self._save_angles, icon_name="export"),
                     button("Export rsectors…", self._save_rsectors, icon_name="export"), None))
        self.generate()

    def _check_angle(self, item, column):
        if column == 2:
            try:
                float(item.text(2))
            except ValueError:
                item.setText(2, "0")
                self._log("[angles] Angles must be numbers; the value was reset to 0.")

    def generate(self):
        n = int(self.var_n.get())
        angles, rsectors = generate_rsector_angle(n)
        self._fill(angles, rsectors)
        self._log(f"[angles] generated {n} detectors (0-360).")

    def _choose(self, title, save=False, initialfile=None):
        session = self.window().session
        if save:
            return session.choose(f"{self.fmt}.geometry.save", filedialog.asksaveasfilename, parent=self,
                                  title=title, defaultextension=".json", filetypes=[("JSON", "*.json")],
                                  initialfile=initialfile)
        return session.choose(f"{self.fmt}.geometry.open", filedialog.askopenfilename, parent=self,
                              title=title, filetypes=[("JSON", "*.json")])

    def _load_angles(self):
        from Gimntools.GimnRec.data_loaders import load_detectors_angles
        path = self._choose("detectors_angles.json")
        if not path:
            return
        try:
            angles = load_detectors_angles(path)
            rsec = self.get_rsectors()
            if set(rsec.values()) != set(angles.keys()):
                rsec = {i: name for i, name in enumerate(angles.keys())}
            self._fill(angles, rsec)
            self._log(f"[angles] loaded from {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Could not load angles", str(exc), parent=self)

    def _load_rsectors(self):
        from Gimntools.GimnRec.data_loaders import load_rsectors
        path = self._choose("rsectors.json")
        if not path:
            return
        try:
            rsec = load_rsectors(path)
            angles = self.get_angles()
            for name in rsec.values():
                angles.setdefault(name, 0.0)
            self._fill(angles, rsec)
            self._log(f"[rsectors] loaded from {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Could not load rsectors", str(exc), parent=self)

    def _save_angles(self):
        path = self._choose("Export detectors_angles.json", True, "detectors_angles.json")
        if path:
            try:
                with open(path, "w") as f:
                    json.dump(self.get_angles(), f, indent=2)
                self._log(f"[angles] exported to {os.path.basename(path)}")
            except Exception as exc:
                messagebox.showerror("Could not export angles", str(exc), parent=self)

    def _save_rsectors(self):
        path = self._choose("Export rsectors.json", True, "rsectors.json")
        if path:
            try:
                with open(path, "w") as f:
                    json.dump({str(k): v for k, v in self.get_rsectors().items()}, f, indent=2)
                self._log(f"[rsectors] exported to {os.path.basename(path)}")
            except Exception as exc:
                messagebox.showerror("Could not export rsectors", str(exc), parent=self)

    def _fill(self, angles, rsectors):
        self.tree.blockSignals(True)
        self.tree.clear()
        for rid in sorted(rsectors.keys(), key=lambda k: int(k)):
            name = rsectors[rid]
            self.tree.insert(values=(int(rid), name, f"{float(angles.get(name, 0.0)):.4g}"))
        self.tree.blockSignals(False)

    def set_data(self, angles, rsectors):
        rsec = {int(k): v for k, v in (rsectors or {}).items()}
        ang = {k: float(v) for k, v in (angles or {}).items()}
        if not rsec and ang:
            rsec = {i: name for i, name in enumerate(ang.keys())}
        self._fill(ang, rsec)

    def get_angles(self):
        return {name: float(ang) for _rid, name, ang in (self.tree.item(i) for i in self.tree.get_children())}

    def get_rsectors(self):
        return {int(rid): name for rid, name, _ in (self.tree.item(i) for i in self.tree.get_children())}


class AcquisitionProfilePicker(QWidget):
    def __init__(self, app, fmt):
        super().__init__()
        self.app, self.fmt = app, fmt
        self.selected = Var("")
        self.combo = QComboBox()
        self.combo.setPlaceholderText("No saved profile")
        self.combo.setMinimumContentsLength(18)
        bind(self.combo, self.selected)
        label = QLabel(f"Saved {fmt.upper()} profile")
        label.setBuddy(self.combo)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (label, self.combo, button("Load", self._load, icon_name="import"),
                       button("", app.refresh_acquisition_profiles, icon_name="refresh", flat=True,
                              tooltip="Refresh the profile list")):
            layout.addWidget(widget)
        layout.setStretch(1, 1)

    def refresh(self, profiles):
        names = [p["name"] for p in profiles if str(p["fmt"]).strip().lower() == self.fmt]
        current = self.selected.get()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(names)
        self.combo.blockSignals(False)
        self.selected.set(current if current in names else "")
        self.combo.setCurrentIndex(names.index(current) if current in names else -1)
        return names

    def _load(self):
        if self.selected.get():
            try:
                self.app.load_acquisition_profile(self.selected.get(), expected=self.fmt)
            except ValueError as exc:
                self.app.error(str(exc))


def _build_root_batch(panel, paths, spec):
    """Queue one batch to avoid holding multiple raw ROOT acquisitions in memory."""
    prefix = spec["name"].strip()

    def build():
        for path in paths:
            name = prefix
            if prefix and len(paths) > 1:
                name = f"{prefix}_{os.path.splitext(os.path.basename(path))[0]}"
            panel._build_worker(dict(spec, path=path, name=name))

    panel.app.start_worker("build sinograms", build)


def _pick_root_batch(panel):
    paths = panel.app.session.choose(f"{panel.cfg_form.fmt}.root.open", filedialog.askopenfilenames,
                                     parent=panel, title="Select acquisition ROOTs", filetypes=[("ROOT", "*.root")])
    if paths:
        panel._build_async(paths=paths)


class _AcquisitionPage(ScrollColumn):
    def __init__(self, app, fmt):
        super().__init__(max_width=980)
        self.app = app
        self.profile = AcquisitionProfilePicker(app, fmt)
        self.add(self.profile)
        self.cfg_form = self.add(DetectorConfigForm(app, fmt))

    def build_buttons(self, section):
        section.add(row(button("Build multiple ROOTs…", lambda: _pick_root_batch(self), icon_name="stack"),
                        None, button("Build sinogram", self._build_async, icon_name="play", primary=True)))


class GatePanel(_AcquisitionPage):
    def __init__(self, app):
        super().__init__(app, "gate")
        files = self.add(Section("GATE data"))
        self.var_root = Var("")
        self.var_interp = Var(False)
        self.var_gnorm = Var(False)
        self.var_ndist = Var(128)
        self.var_asigma = Var(0.5)
        self.var_sino_threads = Var(0)
        self.var_name = Var("")
        self.var_tree = Var("")
        files.file("GATE ROOT", self.var_root, "gate.root.open")
        self.tree_box = files.combo("Coincidence tree", self.var_tree, [],
                                    tooltip="GATE 10 names the coincidence output in the simulation; "
                                            "the trees of the selected ROOT file are listed here")
        self.tree_box.setPlaceholderText("Select a ROOT file")
        self.tree_hint = files.note("")
        self.var_start_angle = Var(0.0)
        files.spin("Angle of run 0", self.var_start_angle, -360.0, 360.0, step=0.5, decimals=3, suffix="°",
                   tooltip="Gantry angle of the first run; run k is at this angle + k × step. Use it when the "
                           "simulation places its positions with an offset (for example half a step)")
        self.var_root.trace_add("write", self._refresh_trees)
        from Gimntools.GimnRec.utils import GATE_ROLES
        self.leaves = self.add(Section("Tree leaves"))
        self.leaves.note("Choose the leaf that holds each value. Suggestions follow GATE 9.x "
                         "(globalPosX1, runID, energy1) and GATE 10 (PostPosition_X1, RunID1, "
                         "TotalEnergyDeposit1) naming; check them against your simulation output.")
        self.leaf_vars, self.leaf_boxes = {}, {}
        for role, label in GATE_ROLES.items():
            self.leaf_vars[role] = Var("")
            self.leaf_boxes[role] = box = self.leaves.combo(label, self.leaf_vars[role], [])
            box.setPlaceholderText("not used")
        from Gimntools.GimnRec.utils import SINGLES_POLICIES
        self.singles = self.add(Section("Coincidence sorting (singles tree)"))
        self.singles.note("This tree holds singles, one per row (GATE 10 DigitizerAdderActor output). "
                          "GimnTools pairs them as opengate's CoincidenceSorter does: time-sorted singles, "
                          "a window opened by every single, pairs in the same volume or run rejected.")
        self.var_window_ns = Var(4.0)
        self.var_policy = Var("TakeAllGoods")
        self.singles.spin("Coincidence window", self.var_window_ns, 0.01, 1000.0, step=0.5, decimals=2,
                          suffix="ns", tooltip="Use the window of your scanner or simulation")
        self.singles.combo("Multiples policy", self.var_policy, list(SINGLES_POLICIES),
                           tooltip="TakeAllGoods keeps every good pair (GATE 10 default); "
                                   "RemoveMultiples keeps only windows with a single pair")
        self.var_min_transaxial = Var(0.0)
        self.var_plane = Var("XY")
        self.singles.spin("Min transaxial distance", self.var_min_transaxial, 0.0, 1000.0, step=1.0, decimals=1,
                          suffix="mm", tooltip="opengate min_transaxial_distance; 0 disables it. A value between "
                                               "the largest in-head and the smallest head-to-head distance "
                                               "removes pairs inside one head")
        self.singles.combo("Transaxial plane", self.var_plane, ["XY", "YZ", "XZ"])
        self.singles.hide()
        self.var_tree.trace_add("write", self._refresh_leaves)
        files.spin("Threads", self.var_sino_threads, 0, 16, tooltip="0 chooses automatically (up to four)")
        files.check("Interpolate radially (crystalID)", self.var_interp)
        files.check("Geometric normalization (dual-head sensitivity)", self.var_gnorm)
        files.spin("Radial bins after rebinning", self.var_ndist, 16, 1024)
        files.spin("Angular sigma", self.var_asigma, 0.0, 10.0, step=0.1, decimals=2,
                   tooltip="Ignored for EM count histograms")
        self.angles = self.add(AngleRsectorPanel("gate", log_fn=app.log, default_n=12))
        build = self.add(Section("Build"))
        build.entry("Sinogram name", self.var_name, placeholder="defaults to the ROOT file name")
        self.build_buttons(build)

    @staticmethod
    def _trees(path):
        import uproot
        from Gimntools.GimnRec.utils import root_trees
        with uproot.open(path) as root:
            return root_trees(root)

    def _refresh_trees(self):
        """List the trees of the chosen ROOT file; preselect the obvious one."""
        path = self.var_root.get()
        try:
            trees = self._trees(path) if path else []
        except Exception as exc:   # unreadable or not a ROOT file
            trees = []
            self.tree_hint.setText(f"Could not read the trees: {exc}")
        else:
            self.tree_hint.setText(f"Trees in the file: {', '.join(trees)}" if trees else "")
        self.tree_box.blockSignals(True)
        self.tree_box.clear()
        self.tree_box.addItems(trees)
        self.tree_box.blockSignals(False)
        choice = "Coincidences" if "Coincidences" in trees else (trees[0] if len(trees) == 1 else "")
        self.tree_box.setCurrentIndex(trees.index(choice) if choice else -1)
        self.var_tree.set(choice)
        self.tree_box.setPlaceholderText("Choose the coincidence tree" if trees else "Select a ROOT file")

    NOT_USED = "(not used)"

    def _refresh_leaves(self):
        """List the leaves of the selected tree and preselect the recognised ones."""
        from Gimntools.GimnRec.utils import guess_gate_branches
        path, tree = self.var_root.get(), self.var_tree.get()
        leaves = []
        if path and tree:
            try:
                import uproot
                with uproot.open(path) as root:
                    leaves = list(root[tree].keys())
            except Exception as exc:
                self.tree_hint.setText(f"Could not read the leaves of {tree}: {exc}")
        from Gimntools.GimnRec.utils import is_singles_tree
        self.is_singles = bool(leaves) and is_singles_tree(leaves)
        self.singles.setVisible(self.is_singles)
        self.leaves.setVisible(not self.is_singles)
        guess = guess_gate_branches(leaves)
        for role, box in self.leaf_boxes.items():
            box.blockSignals(True)
            box.clear()
            box.addItems([self.NOT_USED, *leaves] if leaves else [])
            box.blockSignals(False)
            self.leaf_vars[role].set(guess.get(role, self.NOT_USED if leaves else ""))

    def branch_selection(self):
        """``{role: leaf}`` for the leaves chosen on the page (empty when none are listed)."""
        return {role: var.get() for role, var in self.leaf_vars.items() if var.get() not in ("", self.NOT_USED)}

    def _choose_tree(self, path):
        """Return the tree to read, asking when the file holds several; None if cancelled."""
        tree = self.var_tree.get()
        if tree:
            return tree
        trees = self._trees(path)
        if len(trees) == 1:
            return trees[0]
        if not trees:
            raise ValueError(f"{os.path.basename(path)} contains no TTree")
        from PySide6.QtWidgets import QInputDialog
        tree, ok = QInputDialog.getItem(self, "Coincidence tree",
                                        f"{os.path.basename(path)} has several trees. Which one holds the "
                                        "coincidences?", trees, 0, False)
        if ok:
            self.var_tree.set(tree)
            return tree
        return None

    def _build_async(self, paths=None):
        paths = paths or (self.var_root.get(),)
        if not all(paths):
            messagebox.showwarning("No ROOT file", "Select a GATE ROOT file first.", parent=self)
            return
        try:
            tree = self._choose_tree(paths[0])
            if tree is None:
                return
            cfg = dict(self.cfg_form.get_config(), gate_tree=tree,
                       gate_start_angle_deg=float(self.var_start_angle.get()))
            selection = {} if getattr(self, "is_singles", False) else self.branch_selection()
            if getattr(self, "is_singles", False):
                cfg.update(gate_coincidence_window_ns=float(self.var_window_ns.get()),
                           gate_multiples_policy=self.var_policy.get(),
                           gate_min_transaxial_distance_mm=float(self.var_min_transaxial.get()) or None,
                           gate_transaxial_plane=self.var_plane.get())
            if selection:
                from Gimntools.GimnRec.utils import GATE_ROLES
                from Gimntools.GimnRec.utils import CRYSTAL_ROLES
                crystal = cfg.get("process_as") == "CrystalID" and all(r in selection for r in CRYSTAL_ROLES)
                # Without crystal IDs the positions are read (CrystalID assigns them to crystal centres).
                needed = CRYSTAL_ROLES if crystal else [r for r in self.leaf_vars if r.startswith("globalPos")]
                missing = [GATE_ROLES[r] for r in needed if r not in selection]
                if missing:
                    messagebox.showwarning("Leaves missing", "Choose a leaf for: " + ", ".join(missing), parent=self)
                    return
                cfg["gate_branches"] = selection
            spec = dict(cfg=cfg, angles=self.angles.get_angles(),
                        rsec=self.angles.get_rsectors(), interpolate=self.var_interp.get(),
                        n_dist=self.var_ndist.get(), angular_sigma=self.var_asigma.get(),
                        workers=self.var_sino_threads.get() or None, use_norm=self.var_gnorm.get(),
                        name=self.var_name.get())
            _build_root_batch(self, paths, spec)
        except Exception:
            self.app.error(traceback.format_exc())

    def _build_worker(self, spec):
        try:
            from Gimntools.GimnRec.data_loaders import get_default_parameters, validate_detector_config
            from Gimntools.GimnRec.filters import interpolate_distance
            from Gimntools.GimnRec.utils import coincidence_to_lor
            cfg, angles, rsec = spec["cfg"], spec["angles"], spec["rsec"]
            for w in validate_detector_config(dict(cfg), "gate"):
                self.app.log(f"[WARNING] {w}")
            acquisition = {}
            import warnings
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sino, _ = coincidence_to_lor(spec["path"], cfg, angles, get_default_parameters("gate"),
                                             rsectors=rsec, verbose=True, geometry_out=acquisition,
                                             workers=spec["workers"])
            for warning in caught:
                self.app.log(f"[WARNING] {warning.message}")
            self.app.log(f"[GATE] {acquisition['observed_count']} runs detected in ROOT "
                         f"(rotation plan: {cfg['rotation_angles']} positions)")
            if spec["interpolate"]:
                sino = interpolate_distance(sino, n_out=spec["n_dist"], kind="conservative")
                self.app.log("[GATE] count-conserving rebin (correlated bins)")
            if spec["angular_sigma"] > 0:
                self.app.log("[GATE] angular smoothing disabled for EM count histograms; "
                             "use FBP preprocessing if required")
            norm = None
            if spec["use_norm"]:
                from Gimntools.GimnRec.normalization import geometric_norm_sinogram
                norm = geometric_norm_sinogram(cfg, angles, sino.shape[1], sino.shape[2])
            fov = 2.0 * cfg["Half_FOV"]
            srange = cfg.get("sino_range_mm", float(cfg["crystal_size"][1]))
            name = spec["name"].strip() or os.path.basename(spec["path"]).replace(".root", "")
            self.app.set_sinogram(sino, fov, srange, source="GATE", detector_config=cfg, name=name,
                                  norm=norm, acquisition=acquisition, rebinned=spec["interpolate"])
        except Exception:
            self.app.error(traceback.format_exc())


class PetsysPanel(_AcquisitionPage):
    def __init__(self, app):
        super().__init__(app, "petsys")
        self.calibration = None
        self.angles = self.add(AngleRsectorPanel("petsys", log_fn=app.log, default_n=12))
        self.notebook = QTabWidget()
        self.notebook.setDocumentMode(True)
        self.add(self.notebook)
        self.tab_data = QWidget()
        self.tab_cal = QWidget()
        self.notebook.addTab(self.tab_data, "Data and sinogram")
        self.notebook.addTab(self.tab_cal, "Create calibration")
        self._build_data_tab()
        self._build_cal_tab()

    def _build_data_tab(self):
        layout = QVBoxLayout(self.tab_data)
        layout.setContentsMargins(0, 6, 0, 0)
        t = Section("PETSYS data")
        layout.addWidget(t)
        self.var_meas, self.var_bg, self.var_cal = Var(""), Var(""), Var("")
        self.var_apply_corr = Var(False)
        self.var_gnorm = Var(False)
        self.var_bg_scale = Var(1.0)
        self.var_ndist = Var(128)
        self.var_asigma = Var(0.5)
        self.var_sino_threads = Var(0)
        self.var_name = Var("")
        t.file("Measurement ROOT", self.var_meas, "petsys.root.open")
        t.file("Background ROOT", self.var_bg, "petsys.background.open")
        t.file("Calibration (optional)", self.var_cal, "calibration.open", patterns=(("JSON", "*.json"),))
        t.check("Apply corrections (COR + encoder offset)", self.var_apply_corr)
        t.check("Geometric normalization (prefer a measured flood when available)", self.var_gnorm)
        t.entry("Background scale (T prompt / T background)", self.var_bg_scale)
        t.spin("Threads", self.var_sino_threads, 0, 16, tooltip="0 chooses automatically (up to four)")
        t.spin("Radial bins after rebinning", self.var_ndist, 16, 1024)
        t.spin("Angular sigma", self.var_asigma, 0.0, 10.0, step=0.1, decimals=2,
               tooltip="Ignored for Poisson EM")
        t.entry("Sinogram name", self.var_name, placeholder="defaults to the ROOT file name")
        self.build_buttons(t)

    def _build_async(self, paths=None):
        paths = paths or (self.var_meas.get(),)
        if not all(paths):
            messagebox.showwarning("No ROOT file", "Select the measurement ROOT first.", parent=self)
            return
        try:
            spec = dict(bg=self.var_bg.get(), bg_scale=float(self.var_bg_scale.get()),
                        cfg=self.cfg_form.get_config(), angles_cfg=self.angles.get_angles(),
                        rsec=self.angles.get_rsectors(), cal_file=self.var_cal.get(),
                        calibration=self.calibration, apply_corr=self.var_apply_corr.get(),
                        use_norm=self.var_gnorm.get(), n_dist=self.var_ndist.get(),
                        workers=self.var_sino_threads.get() or None,
                        angular_sigma=self.var_asigma.get(), name=self.var_name.get())
            if not np.isfinite(spec["bg_scale"]) or spec["bg_scale"] < 0:
                raise ValueError("background scale (Tprompt/Tbg) must be finite and nonnegative")
            if spec["bg_scale"] != 1:
                self.app.log(f"[PETSYS] scaling background by {spec['bg_scale']:.6g}")
            _build_root_batch(self, paths, spec)
        except Exception:
            self.app.error(traceback.format_exc())

    def _build_worker(self, spec):
        try:
            from Gimntools.GimnRec.data_loaders import get_default_parameters, validate_detector_config
            from Gimntools.GimnRec.utils import coincidence_to_lor
            cfg, angles_cfg, rsec = spec["cfg"], spec["angles_cfg"], spec["rsec"]
            for w in validate_detector_config(dict(cfg), "petsys"):
                self.app.log(f"[WARNING] {w}")
            params = get_default_parameters("petsys")
            acquisition = {}
            sino, _ = coincidence_to_lor(spec["path"], cfg, angles_cfg, params, rsectors=rsec, verbose=True,
                                         geometry_out=acquisition, workers=spec["workers"],
                                         infer_rotation_angles=True)
            cfg = acquisition["detector_config"]
            self.app.log(f"[PETSYS] {acquisition['observed_count']} positions detected in ROOT")
            if spec["bg"]:
                acquisition["background"] = spec["bg"]
                acquisition["background_scale"] = spec["bg_scale"]
            background = None
            if spec["bg"]:
                if not os.path.isfile(spec["bg"]):
                    raise FileNotFoundError(f"Background ROOT not found: {spec['bg']}")
                bg, _ = coincidence_to_lor(spec["bg"], cfg, angles_cfg, params, rsectors=rsec,
                                           workers=spec["workers"])
                if bg.shape != sino.shape:
                    raise ValueError("background and prompt sinograms have different dimensions")
                background = np.asarray(bg, float) * spec["bg_scale"]
            sino = np.asarray(sino, float)
            if not np.isfinite(sino).all() or (sino < 0).any() or (background is not None and (
                    not np.isfinite(background).all() or (background < 0).any())):
                raise ValueError("invalid prompt or background counts")
            self.app.log(f"[PETSYS] prompts {sino.sum():.0f}; "
                         f"scaled background {0 if background is None else background.sum():.1f}")
            if spec["angular_sigma"] > 0:
                self.app.log("[PETSYS] angular smoothing disabled for Poisson EM")
            angles = (np.arange(sino.shape[2]) + 0.5) * (180.0 / sino.shape[2])
            dx = dy = 0.0
            if spec["apply_corr"]:
                cal = spec["calibration"]
                if cal is None and spec["cal_file"]:
                    from Gimntools.GimnRec.calibration import load_calibration
                    cal = load_calibration(spec["cal_file"])
                if cal is None:
                    raise ValueError("Corrections enabled without a valid calibration")
                dx = float(cal.get("dx_cor_mm", 0.0))
                dy = float(cal.get("dy_cor_mm", 0.0))
                phi = float(cal.get("phi_offset_deg", 0.0))
                if not np.isfinite([dx, dy, phi]).all():
                    raise ValueError("invalid calibration offsets")
                angles = angles + phi
                self.app.log(f"[PETSYS] geometry calibration dx={dx:.3f} dy={dy:.3f} phi={phi:.3f}° "
                             "(raw bins unchanged)")
            norm = None
            if spec["use_norm"]:
                from Gimntools.GimnRec.normalization import geometric_norm_sinogram
                norm = geometric_norm_sinogram(cfg, angles_cfg, sino.shape[1], sino.shape[2])
            fov = 2.0 * cfg["Half_FOV"]
            srange = cfg.get("sino_range_mm", float(cfg["crystal_size"][1]))
            name = spec["name"].strip() or os.path.basename(spec["path"]).replace(".root", "")
            self.app.set_sinogram(sino, fov, srange, source="PETSYS", detector_config=cfg,
                                  angles_override=angles, name=name, norm=norm, background=background,
                                  dx_cor_mm=dx, dy_cor_mm=dy, acquisition=acquisition)
        except Exception:
            self.app.error(traceback.format_exc())

    def _build_cal_tab(self):
        layout = QVBoxLayout(self.tab_cal)
        layout.setContentsMargins(0, 6, 0, 0)
        t = Section("Joint calibration")
        layout.addWidget(t)
        t.add(hint("Each row is an acquisition with source(s) at a known position in mm. "
                   "Sources are x,y pairs separated by ';' — for example '0,0' (centred), "
                   "'7.5,0' (off-centre) or '7.5,0;-7.5,0' (two sources)."))
        self.cal_bg = Var("")
        self.cal_out = Var("calibration.json")
        t.file("Background ROOT", self.cal_bg, "petsys.background.open")
        self.cal_tree = t.add(Table(("label", "root", "sources", "I"), (110, 240, 140, 50), height=5,
                                    editable=("label", "sources", "I")))
        t.add(row(button("Centred source", lambda: self._add_row("centre", "0,0", "1"), icon_name="plus"),
                  button("Off-centre source", lambda: self._add_row("off_centre", "7.5,0", "1"), icon_name="plus"),
                  button("Two sources", lambda: self._add_row("2sources", "7.5,0;-7.5,0", "1;1"), icon_name="plus"),
                  None))
        t.add(row(button("Set row ROOT…", self._set_row_root, icon_name="open"),
                  button("Remove row", self._remove_row, icon_name="trash"), None))
        t.file("Save calibration to", self.cal_out, "calibration.save", kind="save", patterns=(("JSON", "*.json"),))
        t.add(row(None, button("Generate calibration", self._run_cal_async, icon_name="play", primary=True)))

    def _add_row(self, label, sources, intensity):
        self.cal_tree.insert(values=(label, "(choose ROOT)", sources, intensity))

    def _set_row_root(self):
        sel = self.cal_tree.selection()
        if not sel:
            messagebox.showinfo("Select a row", "Select a calibration row first.", parent=self)
            return
        path = self.app.session.choose("petsys.calibration.root.open", filedialog.askopenfilename, parent=self,
                                       title="Acquisition ROOT", filetypes=[("ROOT", "*.root")])
        if path:
            self.cal_tree.set(sel[0], "root", path)

    def _remove_row(self):
        self.cal_tree.delete(*self.cal_tree.selection())

    @staticmethod
    def _parse_sources(text):
        out = []
        for pair in text.split(";"):
            pair = pair.strip()
            if pair:
                sx, sy = pair.split(",")
                out.append((float(sx), float(sy)))
        return out

    def _run_cal_async(self):
        if not self.cal_tree.get_children():
            messagebox.showwarning("No acquisitions", "Add at least one calibration row.", parent=self)
            return
        try:
            cfg = self.cfg_form.get_config()
            specs = []
            for iid in self.cal_tree.get_children():
                label, root, sources, intensity = self.cal_tree.item(iid)
                if not os.path.exists(root):
                    self.app.log(f"[CAL] skipping missing ROOT: {root}")
                    continue
                srcs = self._parse_sources(sources)
                weights = [float(x) for x in str(intensity).split(";") if x.strip()]
                if len(weights) != len(srcs):
                    weights = [1.0] * len(srcs)
                specs.append({"path": root, "sources": srcs, "I": weights, "label": label,
                              "n_gantry_angles": int(cfg.get("rotation_angles", 12))})
            if not specs:
                raise ValueError("No valid calibration acquisition")
            options = dict(specs=specs, cfg=cfg, angles=self.angles.get_angles(), rsec=self.angles.get_rsectors(),
                           bg=self.cal_bg.get() or None, n_dist=self.var_ndist.get(), sigma=self.var_asigma.get(),
                           output=self.cal_out.get() or "calibration.json")
            self.app.start_worker("calibration", self._cal_worker, options)
        except Exception:
            self.app.error(traceback.format_exc())

    def _cal_worker(self, options):
        try:
            from Gimntools.GimnRec.calibration import joint_calibration, save_calibration
            from Gimntools.GimnRec.data_loaders import get_default_parameters
            from Gimntools.GimnRec.filters import interpolate_distance, smooth_angular
            from Gimntools.GimnRec.utils import coincidence_to_lor
            par, _report = joint_calibration(
                options["specs"], options["bg"], options["cfg"], options["angles"],
                get_default_parameters("petsys"), options["rsec"], coincidence_to_lor_fn=coincidence_to_lor,
                interpolate_distance_fn=interpolate_distance, smooth_angular_fn=smooth_angular,
                n_dist_out=options["n_dist"], angular_sigma=options["sigma"], verbose=True)
            save_calibration(par, options["output"])
            self.app._q.put(("calibration_ready", (par, options["output"])))
        except Exception:
            self.app.error(traceback.format_exc())
