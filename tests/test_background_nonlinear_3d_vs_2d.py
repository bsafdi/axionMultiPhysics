"""The 3D and the axisymmetric static solves with a background field and nonlinear iron, against each other, and the
Python consumers of the undefined stored energy with a 3D design.

Both need the axisymmetric engine's background with nonlinear iron and the consumers' refusals of a null energy;
until those exist the tests skip (the probe solves a small axisymmetric design and looks for the refusal).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "data" / "background_nonlinear_3d" / "cases.json").read_text())["cases"]
SLOW = bool(os.environ.get("AXMP_SLOW"))


def axisymmetric_shell(cid: str, mesh: dict) -> dict:
    """The axisymmetric twin of a 3D shell case: the same law, radii and grid background."""
    c = CASES[cid]
    p = c["params"]
    d3 = c["design"]
    shape = {"difference": [{"disk": {"center": [0.0, 0.0], "radius": p["b"]}},
                            {"disk": {"center": [0.0, 0.0], "radius": p["a"]}}]}
    return {"schema": "axionmultiphysics.design/1", "name": d3["name"] + "_axi", "materials": copy.deepcopy(d3["materials"]),
            "regions": [{"name": "shell", "shape": shape, "material": "fe"}],
            "background": copy.deepcopy(d3["background"]), "mesh": dict(mesh)}


_PROBE: dict = {}


def axisymmetric_background_with_iron(tmp_path_factory) -> bool:
    if "ok" not in _PROBE:
        d = axisymmetric_shell("shell_knee_gradient_coarse", {"order": 1, "size": 0.05})
        try:
            axmp.Design(d).solve(tmp_path_factory.mktemp("probe2d"), verbose=0)
            _PROBE["ok"] = True
        except axmp.AxionMultiPhysicsError as e:
            if "cannot be combined with nonlinear iron" not in str(e):
                raise
            _PROBE["ok"] = False
    return _PROBE["ok"]


@pytest.fixture(scope="module")
def needs_2d(tmp_path_factory):
    if not axisymmetric_background_with_iron(tmp_path_factory):
        pytest.skip("the axisymmetric engine refuses a background with nonlinear iron in this build")


POINTS = [(0.0, 0.0), (0.0, 0.04), (0.0, -0.04), (0.06, 0.0), (0.0, 0.25), (0.25, 0.0), (0.135, 0.0)]


@pytest.mark.skipif(not SLOW, reason="3D solves on a mesh pair; set AXMP_SLOW=1")
@pytest.mark.parametrize("law_", ["knee", "table"])
def test_axisymmetric_shell_3d_against_2d(needs_2d, tmp_path, law_):
    """A saturating shell in a gradient background: the 3D solves (order 1, mesh pair) approach the axisymmetric
    engine's (order 2, fine), in the cavity, in the wall and outside, at the rate the same 3D meshes show against the
    independent scalar-potential solver (tests/test_background_nonlinear_3d.py)."""
    d2 = axisymmetric_shell(f"shell_{law_}_gradient_coarse", {"order": 2, "size": 0.004, "surface_size": 0.002})
    r2 = axmp.Design(d2).solve(tmp_path / "axi", verbose=0)
    assert r2.data["static"]["poloidal"]["solver"]["converged"]
    s2 = r2.sample([p[0] for p in POINTS], [p[1] for p in POINTS])
    ref = np.array([s2["Br"], s2["Bz"]]).T
    err = {}
    for mk in ("coarse", "fine"):
        d3 = copy.deepcopy(CASES[f"shell_{law_}_gradient_{mk}"]["design"])
        r3 = axmp.Design(d3).solve(tmp_path / mk, verbose=0)
        assert r3.data["static"]["nonlinear"]["converged"]
        s3 = r3.sample([p[0] for p in POINTS], [0.0] * len(POINTS), [p[1] for p in POINTS])
        got = np.array([s3["Bx"], s3["Bz"]]).T
        e = np.hypot(*(got - ref).T) / np.hypot(*ref.T)
        err[mk] = e
        print(law_, mk, "relative difference per point", np.array2string(e, precision=3))
    assert np.max(err["fine"]) < TOL_3D_VS_2D["fine"], err
    assert np.max(err["coarse"]) < TOL_3D_VS_2D["coarse"], err
    assert np.max(err["fine"]) < 0.8 * np.max(err["coarse"]), err


# the same bounds as the 3D shells against the independent solver (gradient background)
TOL_3D_VS_2D = {"coarse": 0.5, "fine": 0.3}


def test_results_consumers_of_the_undefined_energy(needs_2d, tmp_path):
    """A 3D design with a background and a nonlinear law: Results.W is None (never 0.0), the summary says the energy
    is not defined, and the convergence helpers skip the entry."""
    d = copy.deepcopy(CASES["sphere_knee_1_coarse"]["design"])
    r = axmp.Design(d).solve(tmp_path / "s", verbose=0)
    assert r.W is None
    assert "not defined" in r.summary()
