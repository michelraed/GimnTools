"""Analytical LUT generator dialog and LUT preview."""

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout,
)

from Gimntools.GimnRec.analytical_response import generate_analytical_lut, kernel_summary
from Gimntools.GimnRec.detector_response import (
    CRYSTAL_MATERIALS, CRYSTAL_MU_511, crystal_response_settings,
)
from Gimntools.GimnRec.reconstruct import grid_kwargs, resolve_options
from Gimntools.GimnRec.reconstructor import siddon_reconstructor
from Gimntools.GimnRec.ui.qt.core import PlotView, filedialog, hint, messagebox


class _Settings(QDialog):
    fields = (
        ("511 keV μ (mm⁻¹)", "doi_mu"),
        ("Active segment width (mm)", "doi_face"),
        ("Face quadrature order", "doi_face_order"),
        ("Depth order (auto or 1–12)", "doi_depth_order"),
        ("Source samples per axis", "5"),
        ("Kernel half width (samples)", "2"),
        ("Kernel step (voxels)", "1"),
        ("Fit regularization", "0.0001"),
    )

    def __init__(self, panel, config):
        super().__init__(panel.window())
        self.panel = panel
        self.config = config
        self.chosen = None
        self.setWindowTitle("Analytical detector response and LUT generator")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.material = QComboBox()
        self.material.addItems(CRYSTAL_MATERIALS)
        self.material.setCurrentText(str(panel.v["doi_material"].get()))
        form.addRow("Crystal material", self.material)
        self.edits = []
        for label, default in self.fields:
            value = panel.v[default].get() if default in panel.v else default
            edit = QLineEdit(str(value))
            edit.setAccessibleName(label)
            form.addRow(label, edit)
            self.edits.append(edit)
        self.material.currentTextChanged.connect(
            lambda name: self.edits[0].setText(str(CRYSTAL_MU_511.get(name, ""))))
        layout.addWidget(hint("Uses the selected image grid. The full response includes depth of interaction."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Choose file…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(440)

    def accept(self):
        mu, face, face_order, depth_order, samples, support, stride, reg = (
            edit.text().strip() for edit in self.edits
        )
        try:
            settings = crystal_response_settings(
                self.config, material=self.material.currentText(), mu=mu, face=face,
                face_order=face_order, depth_order=depth_order, analytical=True,
            )
        except ValueError as exc:
            messagebox.showerror("Analytical LUT", str(exc), parent=self)
            return
        try:
            options = dict(sample_count=int(samples), half_support=int(support),
                           kernel_stride=int(stride), regularization=float(reg.replace(",", ".")))
        except ValueError:
            messagebox.showerror("Analytical LUT",
                                 "Enter valid source samples, kernel support, step and regularization.",
                                 parent=self)
            return
        self.chosen = settings, options
        super().accept()


def open_generator(panel):
    app = panel.app
    entry = app.get_sinogram(panel.var_sino.get())
    if entry is None or not entry.get("acquisition") or entry.get("rebinned"):
        messagebox.showerror("Analytical LUT", "Build and select an unrebinned sinogram from ROOT.",
                             parent=panel)
        return
    panel._sync_cor_from_sino()
    dialog = _Settings(panel, entry["detector_config"])
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return
    settings, options = dialog.chosen
    path = app.session.choose(
        "lut.save", filedialog.asksaveasfilename, parent=panel, title="Save analytical LUT",
        defaultextension=".npz", filetypes=[("NPZ LUT", "*.npz")],
    )
    if not path:
        return
    try:
        grid = grid_kwargs(resolve_options(panel.v), entry["fov_mm"], entry["sino_range_mm"])
    except ValueError as exc:
        messagebox.showerror("Analytical LUT", str(exc), parent=panel)
        return
    grid.update(dx_cor_mm=entry["dx_cor_mm"], dy_cor_mm=entry["dy_cor_mm"])

    def run():
        try:
            recon = siddon_reconstructor(entry["sino"], **grid)
            result = generate_analytical_lut(
                recon, entry["angles"], settings, entry["acquisition"], path,
                **options,
            )
            app._q.put(("analytical_lut_ready", (path, result)))
        except Exception as exc:
            app.error(str(exc))

    app.start_worker("analytical LUT", run)


def show_lut(panel, path, result):
    panel.v["sv_lut"].set(path)
    panel.v["response_mode"].set("Spatially variant PSF")
    window = QDialog(panel.window())
    window.setWindowTitle("Analytical LUT preview")
    window.setModal(False)
    layout = QVBoxLayout(window)
    selection = QComboBox()
    selection.addItems([f"x {x:.2f} mm, y {y:.2f} mm" for y in result["y_mm"] for x in result["x_mm"]])
    selection.setAccessibleName("LUT node")
    layout.addWidget(selection)
    plot = PlotView((10, 3.6))
    figure = plot.figure
    image, profiles, coverage = figure.subplots(1, 3)
    efficiency = result["source_efficiency"]
    half_fov = float(result["reference_grid"][1]) / 2
    coverage.imshow(efficiency, cmap="magma", origin="lower", extent=[-half_fov, half_fov] * 2)
    coverage.set(title="Predicted efficiency", xlabel="X (mm)", ylabel="Y (mm)")
    nominal_marker, = coverage.plot([], [], marker="x", color="#62d0fa", linestyle="none", label="LUT node")
    fitted_marker, = coverage.plot([], [], marker="o", markerfacecolor="none", color="white",
                                   linestyle="none", label="Fit location")
    coverage.legend(loc="upper right", fontsize=8)
    layout.addWidget(plot, 1)
    stats = QLabel()
    stats.setWordWrap(True)
    layout.addWidget(stats)

    def update(_index=None):
        iy, ix = divmod(selection.currentIndex(), len(result["x_mm"]))
        dx, dy = result["dx_mm"], result["dy_mm"]
        summary = kernel_summary(result, iy, ix)
        image.clear()
        image.imshow(result["kernels"][iy, ix], origin="lower", cmap="viridis")
        image.set_title("Kernel weights")
        profiles.clear()
        profiles.plot(dx, summary["x_profile"], label="X")
        profiles.plot(dy, summary["y_profile"], label="Y")
        profiles.set_xlabel("Offset (mm)")
        profiles.legend()
        cx, cy = summary["centroid"]
        wx, wy = summary["fwhm"]
        error = result["relative_error"][iy, ix]
        extra = "\nHigh residual. Prefer the analytical operator directly." if error > 0.30 else ""
        x, y = result["x_mm"][ix], result["y_mm"][iy]
        fit_x, fit_y = result["fit_positions_mm"][iy, ix]
        nominal_marker.set_data([x], [y])
        fitted_marker.set_data([fit_x], [fit_y])
        if x != fit_x or y != fit_y:
            extra += f"\nAdjusted fit location ({fit_x:.2f}, {fit_y:.2f}) mm · node efficiency {result['efficiency'][iy, ix]:.3g}"
        stats.setText(f"Centroid ({cx:.2f}, {cy:.2f}) mm · FWHM ({wx:.2f}, {wy:.2f}) mm\n"
                      f"Asymmetry {summary['asymmetry']:.3f} · Fit error {error:.1%} · "
                      f"{result['elapsed_seconds']:.1f} s{extra}")
        plot.canvas.draw_idle()

    selection.currentIndexChanged.connect(update)
    update()
    window.resize(980, 520)
    window.show()
