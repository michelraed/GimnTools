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
