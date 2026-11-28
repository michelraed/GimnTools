"""Desktop entry points: the PySide6 interface and the deprecated Tk interface."""

import warnings


def qt_main():
    """Launch the PySide6 desktop (``gimntools_ui`` / ``gimntools_qt``)."""
    try:
        from Gimntools.GimnRec.ui.qt.window import main
    except ModuleNotFoundError as exc:
        if exc.name.split(".")[0] == "PySide6":
            raise SystemExit("The desktop needs PySide6: pip install 'GimnTools[qt]'") from exc
        raise
    return main()


def tk_main():
    """Launch the deprecated Tk desktop (``gimntools_tk``); it will be removed in 3.0."""
    message = ("The Tk desktop is deprecated and no longer maintained; it will be removed in GimnTools 3.0. "
               "Use gimntools_ui (PySide6) instead.")
    warnings.warn(message, DeprecationWarning, stacklevel=2)
    print(f"WARNING: {message}")
    from Gimntools.GimnRec.ui.app import main

    return main()
