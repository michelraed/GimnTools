"""Page registry: sidebar entries, their panels and the session group of their persisted fields."""

from collections import namedtuple
from importlib import import_module

# ``panel`` is "module:Class" inside Gimntools.GimnRec.ui.qt; ``attr`` is the window attribute holding it;
# ``session_group`` prefixes the stored keys of ``panel.fields`` (kept stable for existing preferences).
Page = namedtuple("Page", "id section title icon panel attr session_group")

#: Acquisition formats; each has a window attribute of the same name (see ``Workspace.tabs``).
FORMATS = ("gate", "petsys")

def _page(id, section, title, icon, panel, attr=None, session_group=None):
    """``attr`` defaults to ``<id>_panel`` and ``session_group`` to ``id``."""
    return Page(id, section, title, icon, panel, attr or f"{id}_panel", session_group or id)


PAGES = (
    _page("gate", "Acquisition", "GATE simulation", "detector", "acquisition:GatePanel", "gate"),
    _page("petsys", "Acquisition", "PETSYS scanner", "chip", "acquisition:PetsysPanel", "petsys"),
    _page("sinogram", "Data", "Sinogram", "sinogram", "reconstruction:SinogramPanel", "sino_panel"),
    _page("reconstruction", "Reconstruction", "Reconstruct", "reconstruct", "reconstruction:ReconstructionPanel",
          "recon_panel", "volume"),
    _page("listmode", "Reconstruction", "List mode", "listmode", "em:ListmodePanel"),
    _page("convergence", "Reconstruction", "Convergence", "convergence", "em:ConvergencePanel"),
    _page("iterations", "Reconstruction", "Iterations & ROIs", "layers", "iterations:IterationPanel",
          "iteration_panel", "iteration_viewer"),
    _page("nema", "Analysis", "NEMA resolution", "target", "nema:NemaPanel"),
    _page("plot", "Analysis", "Figure composer", "figure", "composer:PlotReconPanel"),
    _page("dicom", "Export", "DICOM series", "dicom", "dicom:DicomPanel"),
    _page("pseudo", "Tools", "Pseudo-simulator", "simulate", "pseudo:PseudoSimulatorPanel"),
    _page("profiles", "Tools", "Saved profiles", "database", "profiles:ProfilesPanel"),
)


def create(page, app):
    module, name = page.panel.split(":")
    return getattr(import_module(f"Gimntools.GimnRec.ui.qt.{module}"), name)(app)
