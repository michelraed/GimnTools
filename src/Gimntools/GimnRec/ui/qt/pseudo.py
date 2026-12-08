"""Phantom design, synthetic acquisition and ROOT export workspace."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

from matplotlib.patches import Circle
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QTabWidget, QVBoxLayout, QWidget

from Gimntools.GimnRec.phantoms import make_phantom
from Gimntools.GimnRec.pseudo_simulator import acquisition_plan, simulate_listmode
from Gimntools.GimnRec.root_listmode import export_root_listmode
from Gimntools.GimnRec.ui.workspace import unique_name
from Gimntools.GimnRec.ui.qt.core import (
    PlotView, ScrollColumn, Section, SplitLayout, Var, bind, button, filedialog, hint, parse_numbers, row,
    set_enabled,
)


class PseudoSimulatorPanel(QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.last_output = None
        self.last_outputs = ()
        # "height" and "geometry" are QWidget members: every persisted value lives in ``fields``.
        self.fields = SimpleNamespace(
            phantom_type=Var("Derenzo"), diameter=Var(24.), height=Var(20.), sectors=Var(6),
            sector_angles=Var(""), rods=Var("0.9, 1.2, 1.5, 1.8, 2.1, 2.4"), spheres=Var("2, 2.5, 3, 3.5, 4, 5"),
            contrast=Var(4.), background=Var(1.), center_clearance=Var(1.5), sector_gap=Var(1.),
            geometry=Var("PETSYS"), primaries=Var(100000), steps=Var(""), arc=Var(""), start_angle=Var(0.),
            seed=Var(0), hit_mode=Var("Match acquisition"), root_format=Var("PETSYS"), root_path=Var(""),
            gate_unit=Var("MeV"), gate_angle_branch=Var(""), gate_angle_unit=Var("deg"), gate_global=Var(False),
        )
        self.description = Var("")
        self.status = Var("")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.notebook = QTabWidget()
        self.notebook.setDocumentMode(True)
        layout.addWidget(self.notebook, 1)
        phantom, acquisition, root = QWidget(), ScrollColumn(max_width=560), ScrollColumn(max_width=640)
        self.notebook.addTab(phantom, "Phantom")
        self.notebook.addTab(acquisition, "Acquisition")
        self.notebook.addTab(root, "ROOT to list mode")
        self._build_phantom(phantom)
        self._build_acquisition(acquisition)
        self._build_root(root)

        self.use_button = button("Open in List mode", self._use, icon_name="right",
                                 tooltip="Send the last exported NPZ to the List mode page")
        self.use_button.setEnabled(False)
        footer = QHBoxLayout()
        footer.addWidget(bind(hint(""), self.status), 1)
        footer.addWidget(self.use_button)
        layout.addLayout(footer)
        self.notebook.currentChanged.connect(lambda _i: self._update_geometry())
        for name in ("geometry", "primaries", "steps", "arc", "start_angle", "seed"):
            getattr(self.fields, name).trace_add("write", self._update_geometry)

    def showEvent(self, event):
        super().showEvent(event)
        self._update_geometry()

    def _build_phantom(self, parent):
        f = self.fields
        layout = SplitLayout(parent, "PseudoPhantom")
        layout.setContentsMargins(0, 6, 0, 0)
        side = ScrollColumn(max_width=400)
        layout.addWidget(side)
        self.controls = controls = side.add(Section("Activity distribution"))
        controls.combo("Phantom", f.phantom_type, ("Derenzo", "IEC-inspired", "Homogeneous"))
        controls.spin("Body diameter (mm)", f.diameter, 1.0, 500.0, step=1.0, decimals=2)
        controls.spin("Axial length (mm)", f.height, 0.1, 500.0, step=1.0, decimals=2)
        self.contrast_field = controls.spin("Insert activity (relative)", f.contrast, 0.0, 1000.0, step=0.5,
                                            decimals=3)
        self.background_field = controls.spin("Background activity (relative)", f.background, 0.0, 1000.0,
                                              step=0.5, decimals=3)
        self.sector_field = controls.spin("Derenzo sectors", f.sectors, 1, 24)
        self.sector_angles_field = controls.entry("Sector angles (°)", f.sector_angles, placeholder="equal sectors")
        self.rods_field = controls.entry("Rod diameters (mm)", f.rods)
        self.clearance_field = controls.spin("Rod-free centre radius (mm)", f.center_clearance, 0.0, 250.0,
                                             step=0.1, decimals=2)
        self.gap_field = controls.spin("Gap between sectors (mm)", f.sector_gap, 0.0, 100.0, step=0.1, decimals=2)
        self.spheres_field = controls.entry("Sphere diameters (mm)", f.spheres)
        controls.note("Enter one rod diameter per sector, or a list of sphere diameters. "
                      "Use zero activity for cold inserts or a cold background.")
        controls.add(button("Preview phantom", self.preview, icon_name="refresh"))
        self.plot = PlotView((5.5, 4.2), toolbar=False)
        self.figure = self.plot.figure
        self.canvas = self.plot.canvas
        layout.addWidget(self.plot, 1)
        f.phantom_type.trace_add("write", self.preview)
        self.preview()

    def _build_acquisition(self, parent):
        f = self.fields
        controls = parent.add(Section("Acquisition sequence"))
        controls.combo("Detector setup", f.geometry, ("PETSYS", "GATE"))
        controls.spin("Primaries per step", f.primaries, 1, 2_000_000_000, step=10000)
        controls.entry("Steps", f.steps, placeholder="from detector setup")
        controls.entry("Rotation arc (°)", f.arc, placeholder="from detector setup")
        controls.spin("Start angle (°)", f.start_angle, -360.0, 360.0, step=1.0, decimals=2)
        controls.spin("Random seed", f.seed, 0, 2_147_483_647)
        controls.combo("Saved hit positions", f.hit_mode,
                       ("Match acquisition", "Crystal centres", "Interaction positions"))
        controls.add(bind(hint(""), self.description))
        controls.add(hint("Each step emits a new batch of back-to-back 511 keV pairs, then rotates "
                          "the source. The model includes crystal gaps and first interactions."))
        parent.add(row(button("Simulate and save NPZ…", self._simulate, icon_name="play", primary=True), None))

    def _build_root(self, parent):
        f = self.fields
        controls = parent.add(Section("Original coincidence ROOT"))
        controls.combo("Acquisition format", f.root_format, ("PETSYS", "GATE"))
        edit = bind(QLineEdit(), f.root_path)
        edit.setPlaceholderText("No file selected")
        controls.field("ROOT file", row(edit, button("Browse…", self._browse_root, icon_name="open")))
        controls.add(row(button("Use ROOT from the acquisition page", self._use_current_root,
                                icon_name="import"), None))
        controls.combo("GATE input energy unit", f.gate_unit, ("MeV", "keV"))
        controls.entry("GATE angle branch", f.gate_angle_branch, placeholder="auto")
        controls.combo("GATE custom angle unit", f.gate_angle_unit, ("deg", "rad"))
        controls.check("Export GATE global XYZ when using CrystalID", f.gate_global)
        controls.add(hint("Each ROOT supplies its own poses. In GATE files with run IDs alone, the "
                          "configured run step converts IDs to angles."))
        parent.add(row(button("Export list-mode NPZ…", self._export, icon_name="export", primary=True),
                       button("Export multiple ROOTs…", self._export_batch, icon_name="stack"), None))

    def phantom(self):
        f = self.fields
        kind = f.phantom_type.get()
        values = ()
        if kind == "Derenzo":
            values = parse_numbers(f.rods.get(), None, float, "rod diameters")
        elif kind == "IEC-inspired":
            values = parse_numbers(f.spheres.get(), None, float, "sphere diameters")
        angles = f.sector_angles.get().strip() if kind == "Derenzo" else ""
        return make_phantom(kind, f.diameter.get(), f.height.get(),
                            contrast=1. if kind == "Homogeneous" else f.contrast.get(),
                            background_activity=1. if kind == "Homogeneous" else f.background.get(),
                            center_clearance_mm=f.center_clearance.get() if kind == "Derenzo" else 0.,
                            sector_gap_mm=f.sector_gap.get() if kind == "Derenzo" else 0.,
                            sectors=f.sectors.get() if kind == "Derenzo" else 0, diameters=values,
                            sector_angles_deg=parse_numbers(angles, None, float, "sector angles") if angles else ())

    def preview(self):
        kind = self.fields.phantom_type.get()
        for field, enabled in ((self.contrast_field, kind != "Homogeneous"),
                               (self.background_field, kind != "Homogeneous"),
                               (self.clearance_field, kind == "Derenzo"), (self.gap_field, kind == "Derenzo"),
                               (self.sector_field, kind == "Derenzo"), (self.rods_field, kind == "Derenzo"),
                               (self.sector_angles_field, kind == "Derenzo"),
                               (self.spheres_field, kind == "IEC-inspired")):
            set_enabled(self.controls, field, enabled)
        try:
            phantom = self.phantom()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.figure.clear()
        ax = self.figure.subplots()
        radius = phantom.diameter_mm / 2
        bg_color = "#dbe7ea" if phantom.background_activity > 0 else "none"
        ax.add_patch(Circle((0, 0), radius, edgecolor="#728898", facecolor=bg_color, linewidth=1.5))
        if phantom.center_clearance_mm:
            ax.add_patch(Circle((0, 0), phantom.center_clearance_mm, fill=False,
                                edgecolor="#728898", linestyle="--", linewidth=1))
        for insert in phantom.inserts:
            shade = "#147c83" if phantom.insert_activity >= phantom.background_activity else "#52687a"
            ax.add_patch(Circle(insert.center[:2], insert.radius, color=shade))
        ax.set(xlabel="X (mm)", ylabel="Y (mm)", title=f"{phantom.kind} · Central plane",
               xlim=(-1.12 * radius, 1.12 * radius), ylim=(-1.12 * radius, 1.12 * radius), aspect="equal")
        self.canvas.draw_idle()
        self.status.set(f"{phantom.kind} · Ø {phantom.diameter_mm:g} × {phantom.height_mm:g} mm · "
                        f"{len(phantom.inserts)} inserts · background activity {phantom.background_activity:g}")

    def _detector_setup(self, fmt):
        panel = getattr(self.app, fmt.lower(), None)
        if panel is None:
            raise ValueError("The detector setup pages are not ready yet")
        return panel.cfg_form.get_config(), panel.angles.get_angles(), panel.angles.get_rsectors()

    def _simulation_options(self):
        f = self.fields
        return dict(primaries=f.primaries.get(), steps=int(f.steps.get()) if f.steps.get().strip() else None,
                    arc_deg=float(f.arc.get()) if f.arc.get().strip() else None, start_deg=f.start_angle.get(),
                    seed=f.seed.get(), hit_mode=f.hit_mode.get())

    def _update_geometry(self):
        try:
            config, angles, mapping = self._detector_setup(self.fields.geometry.get())
            options = self._simulation_options()
            plan = acquisition_plan(config, options["steps"], options["arc_deg"], options["start_deg"])
            count = len({name for name in mapping.values() if name in angles})
            self.description.set(f"{count} mapped heads · {len(plan)} steps · "
                                 f"{plan[0]:g}° to {plan[-1]:g}° · "
                                 f"{options['primaries'] * len(plan):,} total primaries")
        except ValueError as exc:
            self.description.set(str(exc))

    def _browse_root(self):
        path = self.app.session.choose("pseudo.root.open", filedialog.askopenfilename, parent=self,
                                       filetypes=[("Coincidence ROOT", "*.root")])
        if path:
            self.fields.root_path.set(path)

    def _use_current_root(self):
        value = self.app.gate.var_root if self.fields.root_format.get() == "GATE" else self.app.petsys.var_meas
        self.fields.root_path.set(value.get())

    def _output(self, name):
        return self.app.session.choose("pseudo.listmode.save", filedialog.asksaveasfilename, parent=self,
                                       initialfile=name + ".npz", defaultextension=".npz",
                                       filetypes=[("List-mode NPZ", "*.npz")])

    def _simulate(self):
        try:
            config, angles, mapping = self._detector_setup(self.fields.geometry.get())
            phantom, options = self.phantom(), self._simulation_options()
            action = partial(simulate_listmode, phantom=phantom, config=config, detector_angles=angles,
                             mapping=mapping, **options,
                             progress=lambda i, n, count: self.app.log(
                                 f"[Pseudo-simulator] Step {i}/{n} · {count:,} coincidences"))
        except ValueError as exc:
            self.app.error(str(exc))
            return
        name = f"{phantom.kind.lower()}_{config['data_from'].lower()}_listmode"
        if output := self._output(name):
            self._start(output, action)

    def _export(self):
        try:
            source = Path(self.fields.root_path.get().strip())
            if not source.is_file():
                raise ValueError("Select the original coincidence ROOT file")
            export = self._root_exporter()
        except ValueError as exc:
            self.app.error(str(exc))
            return
        if output := self._output(f"{source.stem}_listmode"):
            self._start(output, partial(export, source))

    def _root_exporter(self):
        f = self.fields
        config, angles, mapping = self._detector_setup(f.root_format.get())
        return partial(export_root_listmode, config=config, detector_angles=angles, mapping=mapping,
                       gate_global_hits=f.gate_global.get(), gate_energy_unit=f.gate_unit.get(),
                       gate_angle_branch=f.gate_angle_branch.get().strip() or None,
                       gate_angle_unit=f.gate_angle_unit.get())

    def _export_batch(self):
        selected = self.app.session.choose("pseudo.root.open", filedialog.askopenfilenames, parent=self,
                                           filetypes=[("Coincidence ROOT", "*.root")],
                                           title=f"Select {self.fields.root_format.get()} ROOT acquisitions")
        if not selected:
            return
        try:
            export = self._root_exporter()
        except ValueError as exc:
            self.app.error(str(exc))
            return
        directory = self.app.session.choose("pseudo.listmode.save", filedialog.askdirectory, directory=True,
                                            parent=self, mustexist=True, title="Choose the NPZ destination")
        if not directory:
            return
        folder = Path(directory)
        sources = tuple(dict.fromkeys(Path(path).resolve() for path in selected))

        def jobs():
            names = {path.stem for path in folder.iterdir() if path.suffix.lower() == ".npz"}
            for source in sources:
                name = unique_name(f"{source.stem}_listmode", names)
                names.add(name)
                yield str(folder / f"{name}.npz"), partial(export, source)

        self._start_exports(jobs, len(sources), batch=True)

    def _start(self, output, action):
        self._start_exports(lambda: ((output, action),), 1)

    def _start_exports(self, jobs, total, *, batch=False):
        def run():
            results = []
            try:
                for output, action in jobs():
                    try:
                        metadata = action(output)
                    except Exception as exc:
                        message = f"{Path(output).name}: {exc}"
                        if batch:
                            self.app.log(f"[List-mode export] {message}")
                        else:
                            self.app.error(message)
                    else:
                        results.append((output, metadata))
            except Exception as exc:
                self.app.error(str(exc))
            self.app._q.put(("pseudo_complete", (results, total, batch)))

        if self.app.start_worker("list-mode generation", run):
            self.status.set(f"Generating {total} list-mode NPZ..." if batch else "Generating list-mode NPZ...")

    def complete(self, result):
        outputs, total, batch = result
        if not outputs and not batch:
            self.status.set("List-mode export could not be completed.")
            return
        self.last_outputs = tuple(path for path, _ in outputs)
        self.last_output = self.last_outputs[0] if self.last_outputs else None
        for output, metadata in outputs:
            info = (f"{Path(output).name} · {metadata['coincidences']:,} coincidences"
                    f" · {len(metadata['poses'])} poses/runs")
            self.app.log(f"[List-mode export] {info}")
        status = f"{len(outputs)}/{total} list-mode NPZ exported" if batch else (
            f"{Path(self.last_output).name} · {metadata['coincidences']:,} coincidences")
        self.status.set(status)
        if batch:
            self.app.log(f"[List-mode export] {self.status.get()}")
        self.use_button.setEnabled(bool(outputs))

    def _use(self):
        if len(self.last_outputs) > 1:
            self.app.listmode_panel.set_batch(self.last_outputs)
        else:
            self.app.listmode_panel.fields.path.set(self.last_output)
            self.app.convergence_panel.refresh()
        self.app.show_page("listmode")
