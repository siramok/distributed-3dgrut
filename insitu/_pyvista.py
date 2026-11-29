"""Headless PyVista import shared by the pipeline modules."""

import os


def import_pyvista():
    """Import pyvista for off-screen use.

    Sets PYVISTA_OFF_SCREEN / PYVISTA_USE_EGL first, exactly as the pipeline scripts do before their own
    pyvista import, so a module of this package never initializes pyvista/VTK in on-screen mode.
    """
    os.environ["PYVISTA_OFF_SCREEN"] = "true"
    os.environ["PYVISTA_USE_EGL"] = "true"
    import pyvista

    return pyvista
