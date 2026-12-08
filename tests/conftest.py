"""Shared fixtures: the PySide6 desktop, headless and with a private preferences database."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("PySide6.QtSvg")
    from PySide6.QtWidgets import QApplication

    # PlotView builds Qt canvases directly, so pyplot's backend can stay whatever other tests chose.
    return QApplication.instance() or QApplication([])


@pytest.fixture
def open_desktop(qapp, tmp_path, monkeypatch):
    """Factory ``open_desktop(theme="dark", db=None)`` returning a MainWindow; windows close at teardown.

    Calling it again with the same ``db`` reopens the desktop on the same preferences, like a restart.
    """
    from PySide6.QtCore import QCoreApplication, QEvent

    from Gimntools.GimnRec.ui.qt.theme import Theme
    from Gimntools.GimnRec.ui.qt.window import MainWindow

    opened = []

    def open_(theme="dark", db=None):
        monkeypatch.setenv("GIMNTOOLS_DB", str(db or tmp_path / "desktop.db"))
        chrome = Theme(qapp, mode=theme)
        chrome.apply()
        window = MainWindow(chrome)
        opened.append(window)
        return window

    yield open_
    for window in opened:
        window.close()
        window.deleteLater()
    # Closed windows left alive make every later Theme.apply() restyle them: setup grew from 2 s to 70 s.
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def window(open_desktop):
    return open_desktop()
