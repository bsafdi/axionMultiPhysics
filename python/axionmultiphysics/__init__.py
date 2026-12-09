"""axionMultiPhysics: a finite-element package for designing and evaluating axion dark-matter detectors.

Quick start::

    import axionmultiphysics as axmp
    d = axmp.template("toroid", R=2.0, H=2.0)   # parametric design
    d.set(y=0.6)                             # edit parameters
    res = d.solve()                          # mesh + solve (C++)
    print(res.summary())                     # Psi, L_p, F/F_req, fields, cost metric
    res.export_html("toroid.html")           # interactive 3D viewer

The design format is documented in docs/design_format.md; ``axmp.schema()``
returns its JSON Schema and ``axmp.templates()`` lists parametric templates.
"""
from __future__ import annotations

import os as _os

from . import _paths  # noqa: F401  (locates the mesher before the core loads)
from ._core import AxionMultiPhysicsError, version
from .design import Design, load, physics, schema, template, templates
from .model_mesh import mesh
from .results import Results, Results3D, conductors, jc, load_solution, requirement
from . import circuit  # readout-circuit networks
from ._beta import BetaWarning
from .sensitivity import objectives
from .global_opt import global_optimize, optimize

__version__ = version()

__all__ = [
    "AxionMultiPhysicsError",
    "BetaWarning",
    "Design",
    "Results",
    "Results3D",
    "build_info",
    "conductors",
    "import_comsol",
    "jc",
    "load",
    "load_solution",
    "mesh",
    "objectives",
    "optimize",
    "global_optimize",
    "physics",
    "plugin_include_dir",
    "requirement",
    "schema",
    "set_threads",
    "show",
    "template",
    "templates",
    "version",
]


def build_info() -> dict:
    """What this build can do: MPI and the 3D engine, OpenMP, GPU backend, MFEM.

    The sequential build (also the configuration of the wheels) has no MPI, so
    ``build_info()["engine_3d"]`` is False there and 3D designs raise an error that says how to get a
    build with it. See docs/guides/install.md.
    """
    import json as _json

    from ._core import build_info as _bi

    return _json.loads(_bi())


def show(scene, **kw):
    """Display a scene (or a ``Results``) in a Jupyter notebook.

    ``Results.show()`` is the usual entry point; this helps with a saved
    ``scene.json``.  See :mod:`axionmultiphysics.widget`.
    """
    from .widget import show as _show

    return _show(scene, **kw)


def import_comsol(path, out=None, **kw):
    """Import a COMSOL ``.mph`` model as a :class:`Design` (beta; docs/comsol_import.md).

    See :func:`axionmultiphysics.comsol_import.import_comsol` for the options; the import report is attached as
    ``design.import_report``."""
    from .comsol_import import import_comsol as _imp

    return _imp(path, out, **kw)


def plugin_include_dir() -> str:
    """The directory to compile a magnetic-law plug-in against: it holds ``axionmultiphysics/magnetic_law_plugin.h``,
    the C interface of plug-in laws (``cc -I"$(python -c 'import axionmultiphysics as a; print(a.plugin_include_dir())')"
    ...``; docs/guides/plugin_laws.md). The installed package carries the header; a source checkout uses
    ``cpp/include``."""
    here = _os.path.dirname(_os.path.abspath(__file__))
    for d in (_os.path.join(here, "include"),
              _os.path.join(_os.path.dirname(_os.path.dirname(here)), "cpp", "include")):
        if _os.path.isfile(_os.path.join(d, "axionmultiphysics", "magnetic_law_plugin.h")):
            return d
    raise FileNotFoundError("the header axionmultiphysics/magnetic_law_plugin.h is not installed with this package")


def set_threads(n: int) -> None:
    """Number of OpenMP threads used by the C++ core, for the calling thread only: OpenMP keeps the count per OS
    thread, so Python worker threads keep the count of `OMP_NUM_THREADS` (or call this themselves)."""
    from ._core import set_threads as _st

    _st(int(n))


if "AXMP_THREADS" in _os.environ:
    set_threads(int(_os.environ["AXMP_THREADS"]))
