"""The COMSOL export of a magnetic material's B-H law (docs/comsol_export.md): the emw model keeps the material's
initial relative permeability and gains the law as the interpolation function BH of a BHCurve property group, with
the rows of the law report's sample, and a warning that says what COMSOL will not reproduce. Designs without iron are
exported as before.

References: the law report (tests/test_material_report.py checks its sample against the closed form); the existing
export of the frame design (tests/test_comsol_export.py), here with an iron block.

Needs the compiled core (the curve is sampled by the law).
"""
from __future__ import annotations

import copy
import json

import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core
from axionmultiphysics import comsol as cx
from axionmultiphysics import comsol_physics as cph

# the designs are 3D full-wave designs, resolved (not solved) through the core
pytestmark = pytest.mark.skipif(not axmp.build_info().get("engine_3d"),
                                reason="resolves 3D designs: needs a build with the 3D engine")

# The steel's reversible small-signal permeability (isotropic, real, the same at both frequency rows, falling with the
# static field): a full-wave sweep through an object law needs reversible data covering every swept frequency.
STEEL_REVERSIBLE = {"f_Hz": [1e5, 1e7], "B_T": [0.0, 1.0, 2.0], "re": [[500.0, 200.0, 20.0]] * 2,
                    "im": [[0.0, 0.0, 0.0]] * 2}
FRAME_DOC = {
    "schema": "axionmultiphysics.design/1", "name": "frame_port_iron", "symmetry": "3d",
    "materials": {"steel": {"kind": "iron", "bh": {"law": "froehlich_kennelly", "Js_T": 2.0, "mu_r_initial": 1e4,
                                                   "source": "generic soft steel (Froehlich 1881; Kennelly 1891)",
                                                   "small_signal": {"model": "reversible",
                                                                    "mu_r_parallel": STEEL_REVERSIBLE,
                                                                    "mu_r_transverse": STEEL_REVERSIBLE}}}},
    "regions": [
        {"name": "loop", "material": "copper", "solid": {"difference": [
            {"box": {"min": [-0.3, -0.05, -0.3], "max": [0.3, 0.05, 0.3]}},
            {"box": {"min": [-0.2, -0.06, -0.2], "max": [0.2, 0.06, 0.2]}},
            {"box": {"min": [-0.04, -0.06, 0.19], "max": [0.04, 0.06, 0.31]}}]}},
        {"name": "gap0", "material": "vacuum", "solid": {"box": {"min": [-0.04, -0.05, 0.2], "max": [0.04, -0.005, 0.3]}}},
        {"name": "block", "material": "steel", "solid": {"box": {"min": [-0.1, -0.1, -0.1], "max": [0.1, 0.1, 0.1]}}},
        {"name": "block2", "material": "iron", "solid": {"box": {"min": [-0.1, -0.1, 0.12], "max": [0.1, 0.1, 0.15]}}},
    ],
    "pickup": {"type": "port", "port": "gap0", "toward": [1, 0, 0]},
    "fullwave": {"frequencies": [1e6], "boundary": "pec", "source": {"kind": "uniform", "B_T": [0, 0, 1]}},
    "mesh": {"domain_radius": 0.7},
}


def resolved(doc):
    return json.loads(_core.resolve(json.dumps(doc)))


def test_the_spec_carries_the_curves_of_the_iron_materials():
    spec = cph.physics_spec(FRAME_DOC, resolved(FRAME_DOC))
    curves = spec["bh_curves"]
    assert set(curves) == {"steel", "iron"}, set(curves)
    for m, kind, form in (("steel", "froehlich_kennelly", "object"), ("iron", "knee", "legacy")):
        rep = axmp.Design(copy.deepcopy(FRAME_DOC)).material_report(m)
        c = curves[m]
        assert c["kind"] == kind and c["form"] == form, c
        assert c["H_A_m"] == rep["sample"]["H_A_m"] and c["B_T"] == rep["sample"]["B_T"], m
        # COMSOL inverts the monotone table for the A formulation: both columns must be strictly increasing
        for col in ("H_A_m", "B_T"):
            assert all(b > a for a, b in zip(c[col], c[col][1:])), (m, col)
        assert c["mu_r"] == resolved(FRAME_DOC)["materials"][m]["mu_r"] == rep["mu_r_initial"], (c["mu_r"], rep["mu_r_initial"])
        w = [x for x in spec["warnings"] if f"material '{m}' has a nonlinear B-H law" in x]
        assert len(w) == 1, spec["warnings"]
        for word in ("initial relative permeability", "interpolation function BH", "BHCurve", "402 rows",
                     "none of its checks"):
            assert word in w[0], (word, w[0])
        # the full wave reads an object law's reversible data, not its initial permeability: the warning says so
        if form == "object":
            assert "reversible small-signal data" in w[0] and "does not carry" in w[0], w[0]
            assert "as axionMultiPhysics's full-wave solve does" not in w[0], w[0]
        else:
            assert "as axionMultiPhysics's full-wave solve does" in w[0], w[0]


def test_the_java_writes_the_curve(tmp_path):
    spec = cph.physics_spec(FRAME_DOC, resolved(FRAME_DOC))
    cx.write_java(resolved(FRAME_DOC), tmp_path / "FramePortIron.java", raw=FRAME_DOC, physics=spec)
    src = (tmp_path / "FramePortIron.java").read_text()
    assert src.count('.propertyGroup().create("BHCurve", "BHCurve", "B-H curve");') == 2, src.count("BHCurve")
    assert src.count('.func().create("BH", "Interpolation");') == 2
    rows = spec["bh_curves"]["steel"]
    first = '{"' + cph._num(rows["H_A_m"][0]) + '", "' + cph._num(rows["B_T"][0]) + '"}, {"' + \
        cph._num(rows["H_A_m"][1]) + '", "' + cph._num(rows["B_T"][1]) + '"}'
    assert first in src, first
    for line in src.splitlines():
        if 'propertyGroup("BHCurve")' in line or '.create("BHCurve"' in line:
            assert "UNVERIFIED" in line, line
    assert '.set("argunit", new String[]{"A/m"});' in src and '.set("fununit", new String[]{"T"});' in src
    # the emw relative permeability of the steel is the law's initial one
    mu = cph._num(resolved(FRAME_DOC)["materials"]["steel"]["mu_r"])
    assert f'set("relpermeability", ' in src and mu in src, mu


def test_a_design_without_iron_gains_nothing():
    doc = copy.deepcopy(FRAME_DOC)
    doc["regions"] = [r for r in doc["regions"] if r["name"] not in ("block", "block2")]
    spec = cph.physics_spec(doc, resolved(doc))
    assert spec.get("bh_curves", {}) == {}
    assert not [w for w in spec["warnings"] if "B-H law" in w], spec["warnings"]


def test_without_the_core_the_curve_is_not_exported_and_says_so(monkeypatch):
    from axionmultiphysics import bh

    def no_core(*a, **k):
        raise ImportError("no compiled core")

    monkeypatch.setattr(bh, "material_report", no_core)
    spec = cph.physics_spec(FRAME_DOC, resolved(FRAME_DOC))
    assert spec.get("bh_curves", {}) == {}
    w = [x for x in spec["warnings"] if "is not exported" in x and "compiled core" in x]
    assert len(w) == 2, spec["warnings"]
