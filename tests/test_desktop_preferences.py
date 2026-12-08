"""Session settings persist across desktop restarts and keep folders per workflow (PySide6 desktop)."""

from Gimntools.GimnRec.storage import Store


def test_restore_controls_and_remember_dialog_folders(open_desktop, tmp_path):
    db_path = tmp_path / "prefs.db"
    source_dir, export_dir = tmp_path / "acquisitions", tmp_path / "plots"
    source_dir.mkdir()
    export_dir.mkdir()
    root_path, events = source_dir / "legacy.root", source_dir / "events.npz"
    store = Store(db_path)
    store.set_setting("last_files", {"gate_root": str(root_path)})

    first = open_desktop(theme="light", db=db_path)
    assert first.gate.var_root.get() == str(root_path)   # legacy last_files migrate
    first.set_theme("dark")
    first.set_font("Courier")
    first.session.choose("listmode.open", lambda **_: str(events))
    first.session.choose("figure.save", lambda **_: str(export_dir / "figure.png"))
    first.recon_panel.v["iters"].set(27)
    lm, cv, ps = first.listmode_panel.fields, first.convergence_panel.fields, first.pseudo_panel.fields
    lm.path.set(str(events))
    lm.matrix.set("31 35 39")
    lm.psf_mode.set("3D Gaussian field")
    lm.psf_fwhm.set("1.3 1.8")
    ps.background.set(.75)
    cv.subsets.set("1, 3, 6")
    cv.matrix.set("63")
    cv.noise_metric.set("Classical CV (%)")
    first.sino_panel.ctrl.cmap.set("gray")
    first.dicom_panel.fields.equipment.set("GIMN_PET_2")
    first.gate.cfg_form.vars["radius"].set("71.2")
    first.gate.angles.set_data({"Left": 3., "Right": 183.}, {1: "Left", 8: "Right"})
    first.show_page("convergence")
    first.close()
    assert store.get_setting("desktop_theme") == "dark"
    assert store.get_setting("desktop.ui.font") == "Courier"
    assert store.get_setting("desktop.ui.page") == "convergence"

    second = open_desktop(theme="dark", db=db_path)
    lm, cv, ps = second.listmode_panel.fields, second.convergence_panel.fields, second.pseudo_panel.fields
    assert second.recon_panel.v["iters"].get() == 27
    assert lm.path.get() == str(events)
    assert lm.matrix.get() == "31 35 39"
    assert lm.psf_mode.get() == "3D Gaussian field"
    assert lm.psf_fwhm.get() == "1.3 1.8"
    assert ps.background.get() == .75
    assert cv.subsets.get() == "1, 3, 6"
    assert cv.matrix.get() == "63"
    assert cv.noise_metric.get() == "Classical CV (%)"
    assert second.sino_panel.ctrl.cmap.get() == "gray"
    assert second.dicom_panel.fields.equipment.get() == "GIMN_PET_2"
    assert second.gate.cfg_form.get_config()["radius"] == 71.2
    assert second.gate.angles.get_rsectors() == {1: "Left", 8: "Right"}
    assert second.stack.currentWidget() is second.convergence_panel

    opened = []
    second.session.choose("listmode.open", lambda **opts: opened.append(opts["initialdir"]) or "")
    second.session.choose("figure.save", lambda **opts: opened.append(opts["initialdir"]) or "")
    assert opened == [str(source_dir), str(export_dir)]
    source_dir.rmdir()
    assert second.session.directory("listmode.open") == str(export_dir)   # falls back to the last valid folder


def test_detector_drafts_follow_the_profile_revision(open_desktop, tmp_path):
    db_path = tmp_path / "profiles.db"
    store = Store(db_path)
    store.save_profile("GATE", fmt="gate", detector_config={"data_from": "GATE", "radius": 39.})
    first = open_desktop(db=db_path)
    first.gate.cfg_form.vars["radius"].set("42")
    first.close()
    assert store.get_profile("GATE")["detector_config"]["radius"] == 39.
    second = open_desktop(db=db_path)
    assert second.gate.cfg_form.get_config()["radius"] == 42.
    second.close()

    store.save_profile("GATE", fmt="gate", detector_config={"data_from": "GATE", "radius": 46.})
    third = open_desktop(db=db_path)
    assert third.gate.cfg_form.get_config()["radius"] == 46.


def test_restore_keys_stored_before_the_field_registry(open_desktop, tmp_path):
    """Keys written by earlier releases (hard-coded name lists) must still restore every panel."""
    db_path = tmp_path / "old.db"
    Store(db_path).set_settings({
        "desktop.gate.var_ndist": 256, "desktop.gate.var_start_angle": 7.5,
        "desktop.petsys.var_bg_scale": 2.5, "desktop.petsys.var_name": "old_run",
        "desktop.files.petsys_meas": "/data/meas.root", "desktop.files.gate_root": "/data/g.root",
        "desktop.files.cal_out": "cal_old.json", "desktop.sinogram.var_click": False,
        "desktop.volume.var_fmt": "nrrd", "desktop.volume.var_recon_name": "mine",
        "desktop.reconstruction.iters": 31, "desktop.listmode.iterations": 9,
        "desktop.convergence.palette": "Set2", "desktop.iteration_viewer.plane": "Coronal",
        "desktop.dicom.study": "old study", "desktop.pseudo.seed": 12, "desktop.profiles.var_pesq": "who",
        "desktop.nema.side": 33.0, "desktop.nema.display.scale": "slice", "desktop.plot.v_dpi": 450,
        "desktop.volume.display.cmap": "viridis", "desktop.sinogram.display.cmap": "magma",
    })
    w = open_desktop(db=db_path)
    assert w.gate.fields.var_ndist.get() == 256 and w.gate.fields.var_start_angle.get() == 7.5
    assert w.petsys.fields.var_bg_scale.get() == 2.5 and w.petsys.fields.var_name.get() == "old_run"
    assert w.petsys.var_meas.get() == "/data/meas.root" and w.gate.var_root.get() == "/data/g.root"
    assert w.petsys.cal_out.get() == "cal_old.json"
    assert w.sino_panel.fields.var_click.get() is False
    assert w.recon_panel.fields.var_fmt.get() == "nrrd" and w.recon_panel.fields.var_recon_name.get() == "mine"
    assert w.recon_panel.v["iters"].get() == 31 and w.listmode_panel.fields.iterations.get() == 9
    assert w.convergence_panel.fields.palette.get() == "Set2"
    assert w.iteration_panel.fields.plane.get() == "Coronal"
    assert w.dicom_panel.fields.study.get() == "old study" and w.pseudo_panel.fields.seed.get() == 12
    assert w.profiles_panel.fields.var_pesq.get() == "who"
    assert w.nema_panel.fields.side.get() == 33.0 and w.plot_panel.fields.v_dpi.get() == 450
    assert w.nema_panel.ctrl.mode.get() == "slice"
    assert w.recon_panel.ctrl.cmap.get() == "viridis" and w.sino_panel.ctrl.cmap.get() == "magma"


def test_theme_from_store_round_trips_mode_and_font(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QFontDatabase

    from Gimntools.GimnRec.ui.qt.theme import Theme

    monkeypatch.setenv("GIMNTOOLS_DB", str(tmp_path / "theme.db"))
    store = Store()
    family = QFontDatabase.families()[0]
    store.set_setting("desktop_theme", "dark")
    store.set_setting("desktop.ui.font", family)
    theme = Theme.from_store(qapp, store)
    assert (theme.mode, theme.font_family) == ("dark", family)

    store.set_settings({"desktop_theme": "light", "desktop.ui.font": "No Such Family"})
    theme = Theme.from_store(qapp, store)
    assert theme.mode == "light" and theme.font_family in QFontDatabase.families()
