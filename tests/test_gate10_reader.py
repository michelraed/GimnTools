"""GATE 10 (opengate) Coincidences trees read like GATE 9.x ones (synthetic ROOT files)."""

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")

from Gimntools.GimnRec.data_loaders import get_default_parameters  # noqa: E402
from Gimntools.GimnRec.root_listmode import export_root_listmode  # noqa: E402
from Gimntools.GimnRec.utils import coincidence_to_lor, gate_branch_map  # noqa: E402

ANGLES = {"first": 0.0, "second": -180.0}
MAPPING = {0: "first", 15: "second"}


def config(**extra):
    extra.setdefault("process_as", "GateGlobalPositions")
    return dict(data_from="GATE", radius=35.0, pla_thickness=2.0,
                Half_FOV=35.0, crystal_size=[20.0, 26.88, 26.88], sipm_pitch=[3.36, 3.36], sipm_pixel_n=[8, 8],
                crystal_type="segmented", rotation_angles=12, arround=180.0, detNum=2, rotate_along="y",
                **extra)


def events(n=400, seed=1):
    """Synthetic hit pairs on two opposite heads (x = +-37 mm) over 4 gantry runs."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-12, 12, (2, n))
    z = rng.uniform(-12, 12, (2, n))
    return dict(x=np.array([np.full(n, 37.0), np.full(n, -37.0)]), y=y, z=z,
                run=rng.integers(0, 4, n), energy=rng.uniform(0.45, 0.6, (2, n)),
                time=np.sort(rng.uniform(0, 1e9, n)), event=np.arange(n))


def write_gate9(path, e):
    columns = {f"globalPos{axis}{hit}": e[axis.lower()][hit - 1] for axis in "XYZ" for hit in (1, 2)}
    columns.update(runID=e["run"], energy1=e["energy"][0], energy2=e["energy"][1],
                   crystalID1=np.zeros_like(e["run"]), crystalID2=np.zeros_like(e["run"]),
                   rsectorID1=np.zeros_like(e["run"]), rsectorID2=np.full_like(e["run"], 15))
    with uproot.recreate(path) as root:
        root["Coincidences"] = columns


def write_gate10(path, e, *, run_id=True, trees=("Coincidences",)):
    # Column names as produced by opengate's coincidences_sorter: single attributes + "1"/"2".
    columns = {f"PostPosition_{axis}{hit}": e[axis.lower()][hit - 1] for axis in "XYZ" for hit in (1, 2)}
    columns.update(TotalEnergyDeposit1=e["energy"][0], TotalEnergyDeposit2=e["energy"][1],
                   GlobalTime1=e["time"], GlobalTime2=e["time"] + 0.5,
                   EventID1=e["event"], EventID2=e["event"])
    if run_id:
        columns.update(RunID1=e["run"], RunID2=e["run"])
    with uproot.recreate(path) as root:
        for name in trees:
            root[name] = columns


def sinogram(path, cfg):
    geometry = {}
    sino, _ = coincidence_to_lor(path, cfg, ANGLES, get_default_parameters("GATE"), rsectors=MAPPING,
                                 geometry_out=geometry, workers=1)
    return sino, geometry


def test_gate10_tree_gives_the_same_sinogram_as_gate9(tmp_path):
    e = events()
    write_gate9(tmp_path / "g9.root", e)
    write_gate10(tmp_path / "g10.root", e)
    s9, g9 = sinogram(tmp_path / "g9.root", config())
    for version in ("auto", "10"):
        s10, g10 = sinogram(tmp_path / "g10.root", config(gate_version=version))
        np.testing.assert_array_equal(s10, s9)
        assert g10["gate_run_ids"] == g9["gate_run_ids"] == [0, 1, 2, 3]
    assert s9.sum() > 0


def test_gate_version_selection_and_errors(tmp_path):
    e = events(50)
    write_gate10(tmp_path / "g10.root", e)
    write_gate10(tmp_path / "no_run.root", e, run_id=False)
    with uproot.open(tmp_path / "g10.root") as root:
        keys = root["Coincidences"].keys()
    assert gate_branch_map(keys, config())["runID"] == "RunID1"
    assert gate_branch_map(["globalPosX1", "runID"], config()) == {}
    with pytest.raises(Exception):                      # forced 9.x names are absent
        sinogram(tmp_path / "g10.root", config(gate_version="9"))
    with pytest.raises(ValueError, match="crystalID"):
        sinogram(tmp_path / "g10.root", config(process_as="CrystalID"))
    with pytest.raises(ValueError, match="RunID1"):
        sinogram(tmp_path / "no_run.root", config())
    with pytest.raises(ValueError, match="gate_version"):
        gate_branch_map(keys, config(gate_version="8"))


def test_gate10_list_mode_export_matches_gate9(tmp_path):
    e = events(120)
    write_gate9(tmp_path / "g9.root", e)
    write_gate10(tmp_path / "g10.root", e)
    for name in ("g9", "g10"):
        export_root_listmode(tmp_path / f"{name}.root", tmp_path / f"{name}.npz", config(), ANGLES, MAPPING,
                             gate_energy_unit="MeV")
    with np.load(tmp_path / "g9.npz") as a, np.load(tmp_path / "g10.npz") as b:
        np.testing.assert_allclose(b["events"], a["events"])
        np.testing.assert_array_equal(b["step_index"], a["step_index"])


def test_user_named_gate10_trees_need_a_choice(tmp_path):
    e = events(80)
    path = tmp_path / "pet2.root"
    write_gate10(path, e, trees=("coincidencias_peak", "coincidencias_coinc"))
    write_gate9(tmp_path / "g9.root", e)
    with pytest.raises(ValueError, match="coincidencias_peak, coincidencias_coinc"):
        sinogram(path, config())
    chosen, _ = sinogram(path, config(gate_tree="coincidencias_coinc"))
    np.testing.assert_array_equal(chosen, sinogram(tmp_path / "g9.root", config())[0])


def test_gate_page_lists_trees_and_asks_when_several(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QInputDialog
    from Gimntools.GimnRec.ui.qt.acquisition import GatePanel

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("GIMNTOOLS_DB", str(tmp_path / "d.db"))
    app = type("App", (), {"log": print, "refresh_acquisition_profiles": lambda self: None})()
    panel = GatePanel(app)
    single, several = tmp_path / "single.root", tmp_path / "several.root"
    write_gate10(single, events(10))
    write_gate10(several, events(10), trees=("coincidencias_peak", "coincidencias_coinc"))
    panel.var_root.set(str(single))
    assert panel.var_tree.get() == "Coincidences"
    panel.var_root.set(str(several))
    assert panel.var_tree.get() == "" and panel.tree_box.count() == 2
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ("coincidencias_coinc", True)))
    assert panel._choose_tree(str(several)) == "coincidencias_coinc"
    assert panel.var_tree.get() == "coincidencias_coinc"
