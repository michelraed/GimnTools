"""Page registry: sidebar entries, their panels and the session group of their persisted fields."""

from collections import namedtuple
from importlib import import_module

# ``panel`` is "module:Class" inside Gimntools.GimnRec.ui.qt; ``attr`` is the window attribute holding it;
# ``session_group`` prefixes the stored keys of ``panel.fields`` (kept stable for existing preferences).
Page = namedtuple("Page", "id section title icon panel attr session_group")

PAGES = (
    Page("gate", "Acquisition", "GATE simulation", "detector", "acquisition:GatePanel", "gate", "gate"),
    Page("petsys", "Acquisition", "PETSYS scanner", "chip", "acquisition:PetsysPanel", "petsys", "petsys"),
    Page("sinogram", "Data", "Sinogram", "sinogram", "reconstruction:SinogramPanel", "sino_panel", "sinogram"),
    Page("reconstruction", "Reconstruction", "Reconstruct", "reconstruct", "reconstruction:ReconstructionPanel",
         "recon_panel", "volume"),
    Page("listmode", "Reconstruction", "List mode", "listmode", "em:ListmodePanel", "listmode_panel", "listmode"),
    Page("convergence", "Reconstruction", "Convergence", "convergence", "em:ConvergencePanel",
         "convergence_panel", "convergence"),
    Page("iterations", "Reconstruction", "Iterations & ROIs", "layers", "iterations:IterationPanel",
         "iteration_panel", "iteration_viewer"),
    Page("nema", "Analysis", "NEMA resolution", "target", "nema:NemaPanel", "nema_panel", "nema"),
    Page("plot", "Analysis", "Figure composer", "figure", "composer:PlotReconPanel", "plot_panel", "plot"),
    Page("dicom", "Export", "DICOM series", "dicom", "dicom:DicomPanel", "dicom_panel", "dicom"),
    Page("pseudo", "Tools", "Pseudo-simulator", "simulate", "pseudo:PseudoSimulatorPanel", "pseudo_panel", "pseudo"),
    Page("profiles", "Tools", "Saved profiles", "database", "profiles:ProfilesPanel", "profiles_panel", "profiles"),
)


def create(page, app):
    module, name = page.panel.split(":")
    return getattr(import_module(f"Gimntools.GimnRec.ui.qt.{module}"), name)(app)
