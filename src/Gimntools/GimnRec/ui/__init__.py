"""Desktop entry point: the PySide6 interface."""


def qt_main():
    """Launch the PySide6 desktop (``gimntools_ui`` / ``gimntools_qt``)."""
    try:
        from Gimntools.GimnRec.ui.qt.window import main
    except ModuleNotFoundError as exc:
        if exc.name.split(".")[0] == "PySide6":
            raise SystemExit("The desktop needs PySide6: pip install 'GimnTools[qt]'") from exc
        raise
    return main()
