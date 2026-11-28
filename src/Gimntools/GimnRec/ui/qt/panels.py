"""Page factory: one panel per sidebar entry."""


def create(page_id, app):
    if page_id == "gate":
        from Gimntools.GimnRec.ui.qt.acquisition import GatePanel
        return GatePanel(app)
    if page_id == "petsys":
        from Gimntools.GimnRec.ui.qt.acquisition import PetsysPanel
        return PetsysPanel(app)
    if page_id == "sinogram":
        from Gimntools.GimnRec.ui.qt.reconstruction import SinogramPanel
        return SinogramPanel(app)
    if page_id == "reconstruction":
        from Gimntools.GimnRec.ui.qt.reconstruction import ReconstructionPanel
        return ReconstructionPanel(app)
    if page_id == "listmode":
        from Gimntools.GimnRec.ui.qt.em import ListmodePanel
        return ListmodePanel(app)
    if page_id == "convergence":
        from Gimntools.GimnRec.ui.qt.em import ConvergencePanel
        return ConvergencePanel(app)
    if page_id == "iterations":
        from Gimntools.GimnRec.ui.qt.iterations import IterationPanel
        return IterationPanel(app)
    if page_id == "nema":
        from Gimntools.GimnRec.ui.qt.analysis import NemaPanel
        return NemaPanel(app)
    if page_id == "plot":
        from Gimntools.GimnRec.ui.qt.analysis import PlotReconPanel
        return PlotReconPanel(app)
    if page_id == "dicom":
        from Gimntools.GimnRec.ui.qt.dicom import DicomPanel
        return DicomPanel(app)
    if page_id == "pseudo":
        from Gimntools.GimnRec.ui.qt.pseudo import PseudoSimulatorPanel
        return PseudoSimulatorPanel(app)
    if page_id == "profiles":
        from Gimntools.GimnRec.ui.qt.analysis import ProfilesPanel
        return ProfilesPanel(app)
    raise KeyError(page_id)
