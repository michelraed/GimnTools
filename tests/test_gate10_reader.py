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
    gate9 = [f"globalPos{a}{h}" for a in "XYZ" for h in (1, 2)] + ["runID"]
    assert gate_branch_map(gate9, config()) == {}
    with pytest.raises(Exception):                      # forced 9.x names are absent
        sinogram(tmp_path / "g10.root", config(gate_version="9"))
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
    # Leaves of the chosen tree are listed and the GATE 10 names preselected.
    assert panel.leaf_vars["globalPosZ2"].get() == "PostPosition_Z2"
    assert panel.leaf_vars["runID"].get() == "RunID1"
    assert panel.leaf_boxes["globalPosX1"].findText("GlobalTime1") >= 0
    panel.leaf_vars["runID"].set(panel.NOT_USED)
    selection = panel.branch_selection()
    assert "runID" not in selection and selection["edep1"] == "TotalEnergyDeposit1" and len(selection) == 8


def test_leaf_guesses_for_gate9_and_gate10_names():
    from Gimntools.GimnRec.utils import guess_gate_branches
    g9 = guess_gate_branches(["globalPosX1", "globalPosY1", "globalPosZ1", "globalPosX2", "globalPosY2",
                              "globalPosZ2", "runID", "energy1", "energy2"])
    g10 = guess_gate_branches([f"PostPosition_{a}{h}" for a in "XYZ" for h in (1, 2)]
                              + ["RunID1", "RunID2", "TotalEnergyDeposit1", "TotalEnergyDeposit2"])
    assert g9["globalPosY2"] == "globalPosY2" and g9["edep1"] == "energy1" and g9["runID"] == "runID"
    assert g10["globalPosY2"] == "PostPosition_Y2" and g10["edep2"] == "TotalEnergyDeposit2"
    assert g10["runID"] == "RunID1"


def test_explicit_leaf_selection_reads_any_naming(tmp_path):
    e = events(150)
    custom = {f"globalPos{a}{h}": f"hit{h}_{a.lower()}" for a in "XYZ" for h in (1, 2)}
    columns = {leaf: e[role[9].lower()][int(role[-1]) - 1] for role, leaf in custom.items()}
    columns["pose"] = e["run"]
    with uproot.recreate(tmp_path / "custom.root") as root:
        root["coincidencias_coinc"] = columns
    write_gate9(tmp_path / "g9.root", e)
    selection = dict(custom, runID="pose")
    chosen, geometry = sinogram(tmp_path / "custom.root", config(gate_tree="coincidencias_coinc",
                                                                 gate_branches=selection))
    np.testing.assert_array_equal(chosen, sinogram(tmp_path / "g9.root", config())[0])
    assert geometry["gate_run_ids"] == [0, 1, 2, 3]
    single, geometry = sinogram(tmp_path / "custom.root", config(gate_tree="coincidencias_coinc",
                                                                 process_as="GeneralGlobalPosition",
                                                                 gate_branches=custom))
    assert geometry["gate_run_ids"] == [0] and single.sum() > 0      # no run leaf: one pose
    with pytest.raises(ValueError, match="not in the tree"):
        sinogram(tmp_path / "custom.root", config(gate_tree="coincidencias_coinc",
                                                  gate_branches=dict(custom, runID="missing")))
    with pytest.raises(ValueError, match="every hit position"):
        sinogram(tmp_path / "custom.root", config(gate_tree="coincidencias_coinc",
                                                  gate_branches={"globalPosX1": "hit1_x"}))


def test_crystal_id_mode_with_user_named_leaves(tmp_path):
    from test_detector_response import setup_geometry, write_root

    write_root(tmp_path / "g9.root", "GATE")                 # GATE 9.x CrystalID tree
    cfg, detector_angles, mapping = setup_geometry("GATE")
    with uproot.open(tmp_path / "g9.root") as root:
        data = root["Coincidences"].arrays(library="np")
    rename = {"crystalID1": "cristal_1", "crystalID2": "cristal_2", "rsectorID1": "cabeca_1",
              "rsectorID2": "cabeca_2", "runID": "posicao"}
    with uproot.recreate(tmp_path / "custom.root") as root:   # crystal IDs only, no positions
        root["coincidencias_coinc"] = {new: data[old] for old, new in rename.items()}

    def build(path, **extra):
        sino, _ = coincidence_to_lor(path, dict(cfg, **extra), detector_angles, get_default_parameters("GATE"),
                                     rsectors=mapping, workers=1)
        return sino

    expected = build(tmp_path / "g9.root")
    selection = {old: new for old, new in rename.items()}
    got = build(tmp_path / "custom.root", gate_tree="coincidencias_coinc", gate_branches=selection)
    np.testing.assert_array_equal(got, expected)
    assert expected.sum() == 96
    with pytest.raises(ValueError, match="every hit position"):   # no IDs and no positions
        build(tmp_path / "custom.root", gate_tree="coincidencias_coinc",
              gate_branches={k: v for k, v in selection.items() if k != "rsectorID2"})


GATE9_MANUAL = (   # GATE 9 manual, "Data output" 4.8.4, Coincidences variables
    "runID eventID1 eventID2 sourceID1 sourceID2 sourcePosX1 sourcePosX2 sourcePosY1 sourcePosY2 sourcePosZ1 "
    "sourcePosZ2 rotationAngle axialPos globalPosX1 globalPosX2 globalPosY1 globalPosY2 globalPosZ1 globalPosZ2 "
    "time1 time2 energy1 energy2 comptVolName1 comptVolName2 RayleighVolName1 RayleighVolName2 comptonPhantom1 "
    "comptonPhantom2 comptonCrystal1 comptonCrystal2 RayleighPhantom1 RayleighPhantom2 RayleighCrystal1 "
    "RayleighCrystal2 gantryID1 rsectorID1 moduleID1 submoduleID1 crystalID1 layerID1 gantryID2 rsectorID2 "
    "moduleID2 submoduleID2 crystalID2 layerID2 sinogramTheta sinogramS").split()
GATE10_SORTER = [f"{name}{h}" for h in (1, 2) for name in (       # opengate coincidence sorter output
    "EventID", "GlobalTime", "PreStepUniqueVolumeID", "TotalEnergyDeposit", "RunID", "TrackID",
    "PrePosition_X", "PrePosition_Y", "PrePosition_Z", "PostPosition_X", "PostPosition_Y", "PostPosition_Z")]


def test_regex_recognises_the_gate9_manual_leaves():
    from Gimntools.GimnRec.utils import GATE_ROLES, guess_gate_branches
    guess = guess_gate_branches(GATE9_MANUAL)
    assert guess == {role: role.replace("edep", "energy") for role in GATE_ROLES}


def test_regex_prefers_post_positions_in_gate10_output():
    from Gimntools.GimnRec.utils import guess_gate_branches
    guess = guess_gate_branches(GATE10_SORTER)
    assert {guess[f"globalPos{a}{h}"] for a in "XYZ" for h in (1, 2)} == {
        f"PostPosition_{a}{h}" for a in "XYZ" for h in (1, 2)}
    assert guess["runID"] == "RunID1" and guess["edep2"] == "TotalEnergyDeposit2"
    assert "crystalID1" not in guess
    assert guess_gate_branches(GATE10_SORTER, "9") == {}
    assert guess_gate_branches(GATE9_MANUAL, "10") == {}


def test_regex_accepts_close_variants():
    from Gimntools.GimnRec.utils import guess_gate_branches
    names = ["pos_x_1", "POS_Y_1", "posZ1", "PostPositionX2", "global_pos_y_2", "z_2", "Run_ID",
             "edep_1", "Energy2", "crystal_id_1", "CrystalID_2", "sector_id_1", "RSectorID2"]
    guess = guess_gate_branches(names)
    assert guess["globalPosX1"] == "pos_x_1" and guess["globalPosY1"] == "POS_Y_1"
    assert guess["globalPosX2"] == "PostPositionX2" and guess["globalPosZ2"] == "z_2"
    assert guess["runID"] == "Run_ID" and guess["edep1"] == "edep_1" and guess["edep2"] == "Energy2"
    assert guess["crystalID2"] == "CrystalID_2" and guess["rsectorID1"] == "sector_id_1"


def test_auto_reads_user_named_leaves_without_explicit_selection(tmp_path):
    e = events(60)
    columns = {f"pos_{a.lower()}_{h}": e[a.lower()][h - 1] for a in "XYZ" for h in (1, 2)}
    columns["Run_ID"] = e["run"]
    with uproot.recreate(tmp_path / "custom.root") as root:
        root["coincidencias_coinc"] = columns
    write_gate9(tmp_path / "g9.root", e)
    got, _ = sinogram(tmp_path / "custom.root", config(gate_tree="coincidencias_coinc"))
    np.testing.assert_array_equal(got, sinogram(tmp_path / "g9.root", config())[0])


def write_singles(path, e, tree="coincidencias_coinc"):
    """GATE 10 singles: each event gives two singles 0.1 ns apart in opposite heads; events are 1 µs apart."""
    n = len(e["run"])
    t0 = np.arange(n) * 1000.0
    columns = {
        "PostPosition_X": np.r_[e["x"][0], e["x"][1]], "PostPosition_Y": np.r_[e["y"][0], e["y"][1]],
        "PostPosition_Z": np.r_[e["z"][0], e["z"][1]], "GlobalTime": np.r_[t0, t0 + 0.1],
        "TotalEnergyDeposit": np.r_[e["energy"][0], e["energy"][1]], "RunID": np.r_[e["run"], e["run"]],
        "EventID": np.r_[np.arange(n), np.arange(n)],
        "PreStepUniqueVolumeID": np.r_[np.full(n, 1), np.full(n, 2)].astype(str),
    }
    with uproot.recreate(path) as root:
        root[tree] = columns


def test_singles_tree_is_sorted_into_the_same_coincidences(tmp_path):
    e = events(200)
    write_singles(tmp_path / "singles.root", e)
    write_gate9(tmp_path / "g9.root", e)
    with pytest.raises(ValueError, match="coincidence window"):
        sinogram(tmp_path / "singles.root", config(gate_tree="coincidencias_coinc"))
    got, geometry = sinogram(tmp_path / "singles.root",
                             config(gate_tree="coincidencias_coinc", gate_coincidence_window_ns=4.0))
    np.testing.assert_array_equal(got, sinogram(tmp_path / "g9.root", config())[0])
    assert geometry["gate_run_ids"] == [0, 1, 2, 3]


def test_sorter_window_volume_and_policies():
    from Gimntools.GimnRec.utils import sort_coincidences
    # three singles inside 2 ns in different volumes, one isolated, one same-volume pair
    singles = {"time": np.array([0.0, 1.0, 2.0, 100.0, 200.0, 200.5]),
               "x": np.zeros(6), "y": np.zeros(6), "z": np.zeros(6),
               "volume": np.array(["a", "b", "c", "a", "d", "d"])}
    i, j = sort_coincidences(singles, 4.0)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (0, 2), (1, 2)]   # TakeAllGoods
    i, j = sort_coincidences(singles, 4.0, "RemoveMultiples")
    assert sorted(zip(i.tolist(), j.tolist())) == [(1, 2)]   # only the window opened by single 1 holds one pair
    i, j = sort_coincidences(singles, 0.5)
    assert len(i) == 0                                          # 1 ns apart > 0.5 ns; same-volume pair rejected
    with pytest.raises(ValueError):
        sort_coincidences(singles, 0.0)


def test_gate_page_switches_to_coincidence_sorting_for_singles(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication
    from Gimntools.GimnRec.ui.qt.acquisition import GatePanel

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("GIMNTOOLS_DB", str(tmp_path / "d.db"))
    app = type("App", (), {"log": print, "refresh_acquisition_profiles": lambda self: None})()
    panel = GatePanel(app)
    write_singles(tmp_path / "s.root", events(10))
    panel.var_root.set(str(tmp_path / "s.root"))
    assert panel.var_tree.get() == "coincidencias_coinc" and panel.is_singles
    assert not panel.singles.isHidden() and panel.leaves.isHidden()


def test_crystal_id_mode_assigns_hits_to_the_nearest_crystal(tmp_path):
    """GATE 10 positions (no IDs) near crystal centres give the CrystalID sinogram of the true IDs."""
    from test_detector_response import setup_geometry, write_root
    from Gimntools.GimnRec.systemSpace import systemSpace
    from Gimntools.GimnRec.utils import _gate_centers

    write_root(tmp_path / "g9.root", "GATE")
    cfg, detector_angles, mapping = setup_geometry("GATE")
    with uproot.open(tmp_path / "g9.root") as root:
        data = root["Coincidences"].arrays(library="np")
    space = systemSpace(detector_angles, cfg["rotate_along"], dict(cfg, crystal_size=np.asarray(cfg["crystal_size"])),
                        cfg["rotate_along"])
    centers = _gate_centers(space, dict(cfg, crystal_size=np.asarray(cfg["crystal_size"])), mapping)
    rng = np.random.default_rng(3)
    columns = {"RunID1": data["runID"], "RunID2": data["runID"]}
    for hit in (1, 2):
        xyz = np.array([centers[s][c] for s, c in zip(data[f"rsectorID{hit}"], data[f"crystalID{hit}"])])
        xyz += rng.uniform(-0.8, 0.8, xyz.shape)            # inside the 3.36 mm crystal
        columns.update({f"PostPosition_{a}{hit}": xyz[:, k] for k, a in enumerate("XYZ")})
    with uproot.recreate(tmp_path / "g10.root") as root:
        root["Coincidences"] = columns

    def build(path):
        sino, _ = coincidence_to_lor(path, cfg, detector_angles, get_default_parameters("GATE"),
                                     rsectors=mapping, workers=1)
        return sino

    np.testing.assert_array_equal(build(tmp_path / "g10.root"), build(tmp_path / "g9.root"))


def test_hit_number_before_axis_naming_is_recognised(tmp_path):
    """GATE 10 files seen in practice name positions PostPosition1_X (number before the axis)."""
    e = events(80)
    columns = {f"PostPosition{h}_{a}": e[a.lower()][h - 1] for a in "XYZ" for h in (1, 2)}
    columns.update({f"Position{h}_{a}": e[a.lower()][h - 1] + 0.3 for a in "XYZ" for h in (1, 2)},
                   RunID1=e["run"], RunID2=e["run"],
                   TotalEnergyDeposit1=e["energy"][0], TotalEnergyDeposit2=e["energy"][1])
    with uproot.recreate(tmp_path / "pet.root") as root:
        root["coincidencias_coinc"] = columns
    write_gate9(tmp_path / "g9.root", e)
    got, _ = sinogram(tmp_path / "pet.root", config(gate_tree="coincidencias_coinc"))
    np.testing.assert_array_equal(got, sinogram(tmp_path / "g9.root", config())[0])   # PostPosition, not Position


def test_min_transaxial_distance_removes_pairs_inside_one_head():
    from Gimntools.GimnRec.utils import sort_coincidences
    singles = {"time": np.array([0.0, 0.5, 1000.0, 1000.5]),
               "x": np.array([37.0, 45.0, 37.0, -37.0]), "y": np.array([0.0, 10.0, 0.0, 0.0]),
               "z": np.zeros(4), "volume": np.array(["a", "b", "a", "c"])}
    assert len(sort_coincidences(singles, 4.0)[0]) == 2
    i, j = sort_coincidences(singles, 4.0, min_transaxial_distance_mm=40.0)
    assert list(zip(i.tolist(), j.tolist())) == [(2, 3)]
    with pytest.raises(ValueError):
        sort_coincidences(singles, 4.0, min_transaxial_distance_mm=40.0, transaxial_plane="AB")


def test_gate9_singles_tree_time_in_seconds_and_crystal_ids(tmp_path):
    """GATE 9.x Singles (globalPosX, time [s], energy, runID, crystalID, rsectorID) are paired too."""
    from Gimntools.GimnRec.utils import guess_singles_leaves, is_singles_tree
    e = events(120)
    n = len(e["run"])
    t0 = np.arange(n) * 1e-6                          # 1 µs apart, in seconds
    columns = {"globalPosX": np.r_[e["x"][0], e["x"][1]], "globalPosY": np.r_[e["y"][0], e["y"][1]],
               "globalPosZ": np.r_[e["z"][0], e["z"][1]], "time": np.r_[t0, t0 + 0.2e-9],
               "energy": np.r_[e["energy"][0], e["energy"][1]], "runID": np.r_[e["run"], e["run"]],
               "eventID": np.r_[np.arange(n), np.arange(n)],
               "crystalID": np.r_[np.zeros(n), np.zeros(n)].astype(int),
               "rsectorID": np.r_[np.zeros(n), np.full(n, 15)].astype(int)}
    with uproot.recreate(tmp_path / "singles9.root") as root:
        root["Singles"] = columns
    leaves, unit = guess_singles_leaves(columns)
    assert unit == "s" and leaves["x"] == "globalPosX" and leaves["sector"] == "rsectorID"
    assert is_singles_tree(columns)
    write_gate9(tmp_path / "g9.root", e)
    got, _ = sinogram(tmp_path / "singles9.root", config(gate_tree="Singles", gate_coincidence_window_ns=4.0))
    np.testing.assert_array_equal(got, sinogram(tmp_path / "g9.root", config())[0])
    # A 0.1 ns window is shorter than the 0.2 ns spacing: no pairs (seconds were converted correctly).
    empty, _ = sinogram(tmp_path / "singles9.root", config(gate_tree="Singles", gate_coincidence_window_ns=0.1))
    assert empty.sum() == 0


def test_singles_leaves_with_variant_names():
    from Gimntools.GimnRec.utils import guess_singles_leaves, is_singles_tree
    names = ["Pos_X", "pos_y", "POSZ", "Time", "Edep", "Run_ID", "UniqueVolumeID"]
    leaves, unit = guess_singles_leaves(names)
    assert leaves == {"x": "Pos_X", "y": "pos_y", "z": "POSZ", "time": "Time", "edep": "Edep",
                      "run": "Run_ID", "volume": "UniqueVolumeID"} and unit == "ns"
    assert is_singles_tree(names)
    assert not is_singles_tree([f"PostPosition{h}_{a}" for a in "XYZ" for h in (1, 2)] + ["GlobalTime1"])


def test_general_global_position_warns_for_detector_frame_hits(tmp_path):
    import warnings
    from scipy.spatial.transform import Rotation
    e = events(400)
    write_gate10(tmp_path / "detector_frame.root", e)               # heads fixed at x = +-37 mm in every run
    with pytest.warns(UserWarning, match="detector-frame"):
        sinogram(tmp_path / "detector_frame.root", config(process_as="GeneralGlobalPosition"))
    # Same hits turned with the object (15 deg per run about y): no warning.
    turned = dict(e)
    for hit in (0, 1):
        xyz = np.column_stack([e["x"][hit], e["y"][hit], e["z"][hit]])
        xyz = Rotation.from_euler("y", 15.0 * e["run"][:, None], degrees=True).apply(xyz)
        for k, axis in enumerate("xyz"):
            turned[axis] = turned[axis].copy() if turned[axis] is e[axis] else turned[axis]
            turned[axis][hit] = xyz[:, k]
    write_gate10(tmp_path / "object_frame.root", turned)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sinogram(tmp_path / "object_frame.root", config(process_as="GeneralGlobalPosition"))


def test_start_angle_aligns_runs_offset_by_half_a_step(tmp_path):
    """Run k simulated at k*15 + 7.5 deg: the image turns by 7.5 deg unless the start angle is given."""
    from scipy.spatial.transform import Rotation
    from Gimntools.GimnRec.reconstructor import siddon_reconstructor
    rng = np.random.default_rng(1)
    n = 30000
    run = rng.integers(0, 12, n)
    src = Rotation.from_euler("z", (15.0 * run + 7.5)[:, None], degrees=True).apply(np.tile([7.5, 0, 0], (n, 1)))
    d = np.column_stack([np.ones(n), rng.uniform(-0.25, 0.25, n), rng.uniform(-0.2, 0.2, n)])
    p1 = src + ((40 - src[:, 0]) / d[:, 0])[:, None] * d
    p2 = src + ((-40 - src[:, 0]) / d[:, 0])[:, None] * d
    columns = {f"PostPosition{h}_{a}": (p1 if h == 1 else p2)[:, k] for h in (1, 2) for k, a in enumerate("XYZ")}
    columns.update(RunID1=run, RunID2=run)
    with uproot.recreate(tmp_path / "offset.root") as root:
        root["Coincidences"] = columns

    def angle_of_source(**extra):
        cfg = dict(config(sino_range_mm=26.88, **extra), rotate_along="z")
        sino, _ = coincidence_to_lor(tmp_path / "offset.root", cfg, ANGLES, get_default_parameters("GATE"),
                                     matrix=[8, 32, 90], rsectors=MAPPING, workers=1)
        img = siddon_reconstructor(sino, fov_mm=26.88, sino_range_mm=26.88, voxel_mm=0.5, verbose=False).mlem(
            (np.arange(90) + 0.5) * 2, iterations=20, regularization_every=0, verbose=False).sum(0)
        c = (np.arange(img.shape[0]) - (img.shape[0] - 1) / 2) * 0.5
        iy, ix = np.unravel_index(img.argmax(), img.shape)
        return np.degrees(np.arctan2(c[iy], c[ix]))

    assert abs(angle_of_source() - 7.5) < 3.0
    assert abs(angle_of_source(gate_start_angle_deg=7.5)) < 3.0
