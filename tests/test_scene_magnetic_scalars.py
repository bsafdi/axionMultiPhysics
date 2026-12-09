"""The scene scalars of iron regions (docs/scene_format.md): the secant and differential relative permeability and
M/M_sat at the scene's |B|, written for designs with iron only, NaN outside iron, in the 2D scene and in the 3D slices.

Reference: the material's law at the same |B| (``Design.material_report(name, B_T=...)``, whose numbers the law tests
check against closed forms); the scene stores float32, so the comparison is at 1e-4 relative (float32 rounding of |B|,
6e-8, times d ln mu / d ln B, below 100 on these designs, plus the rounding of the stored value).
"""
from __future__ import annotations

import base64
import copy
import os

import numpy as np
import pytest

import axionmultiphysics as axmp

MU0 = 1.25663706212e-6
SLOW = os.environ.get("AXMP_SLOW") == "1"
KEYS = ("mu_r_secant", "mu_r_differential", "M_over_Msat")
IRON_R, IRON_Z = (0.0, 0.05), (0.02, 0.06)


def design(material, name="scene_iron", three_d=False):
    iron = {"rect": {"r": list(IRON_R), "z": list(IRON_Z)}}
    coil = {"rect": {"r": [0.02, 0.04], "z": [-0.04, 0.0]}}
    if three_d:
        regions = [{"name": "block", "solid": {"revolve": {"profile": iron}}, "material": "core"},
                   {"name": "coil", "solid": {"revolve": {"profile": coil}}, "material": "winding"}]
        mesh = {"order": 1, "size": 0.05, "surface_size": 0.02}
    else:
        regions = [{"name": "block", "shape": iron, "material": "core", "mesh_size": 0.004},
                   {"name": "coil", "shape": coil, "material": "winding"}]
        mesh = {"order": 2, "size": 0.02}
    d = {"schema": "axionmultiphysics.design/1", "name": name, "materials": {"core": material}, "regions": regions,
         "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 3e5}], "mesh": mesh}
    if three_d:
        d["symmetry"] = "3d"
    return d


FK = {"kind": "iron", "bh": {"law": "froehlich_kennelly", "Js_T": 1.6, "mu_r_initial": 2000.0}}


def arr(a):
    data = np.frombuffer(base64.b64decode(a["data"]), dtype=a["dtype"])
    return data.reshape(a["shape"]).astype(float)


def law_at(doc, B):
    rep = axmp.Design(copy.deepcopy(doc)).material_report("core", B_T=[float(b) for b in B])
    ev = rep["evaluated"]
    H, g = np.array(ev["H_A_m"]), np.array(ev["dHdB_A_mT"])
    Msat = rep["J_saturation_T"] / MU0
    with np.errstate(divide="ignore", invalid="ignore"):
        sec = np.where(B > 0, B / (MU0 * H), rep["mu_r_initial"])
    return sec, 1.0 / (MU0 * g), (B / MU0 - H) / Msat


def check_values(doc, B, q, inside, outside):
    assert inside.sum() > 50 and outside.sum() > 50, (inside.sum(), outside.sum())
    sec, dif, mm = law_at(doc, B[inside])
    for key, want in zip(KEYS, (sec, dif, mm)):
        got = q[key][inside]
        assert np.all(np.isfinite(got)), key
        err = np.abs(got - want) / np.maximum(np.abs(want), 1e-6)
        assert err.max() <= 1e-4, (key, err.max(), int(err.argmax()))
        assert np.all(np.isnan(q[key][outside])), key
    assert np.nanmax(q["M_over_Msat"]) <= 1.0 + 1e-4 and np.nanmin(q["mu_r_differential"]) >= 1.0 - 1e-4


@pytest.mark.parametrize("material", [FK, {"kind": "iron"}], ids=["object_law", "legacy_knee"])
def test_the_2d_scene_carries_the_iron_scalars(material):
    doc = design(material)
    sc = axmp.Design(copy.deepcopy(doc)).solve(threads=1).scene()
    f = sc["field"]
    for k in KEYS:
        assert k in f["quantities"] and f["units"][k] == "1" and k in f["ranges"], k
    V = arr(f["vertices"])
    q = {k: arr(f["quantities"][k])[:, 0] for k in KEYS}
    B = arr(f["quantities"]["Bmag"])[:, 0]
    m = 1e-6
    r, z = V[:, 0], V[:, 1]
    inside = (r > IRON_R[0] + m) & (r < IRON_R[1] - m) & (z > IRON_Z[0] + m) & (z < IRON_Z[1] - m)
    outside = (r > IRON_R[1] + m) | (z < IRON_Z[0] - m) | (z > IRON_Z[1] + m)
    check_values(doc, B, q, inside, outside)
    # the field is strong enough that the scalars vary: the iron is partly saturated
    assert np.nanmax(q["M_over_Msat"]) > 0.5 and np.nanmin(q["mu_r_secant"][inside]) < 0.5 * np.nanmax(q["mu_r_secant"])


def test_an_approach_to_saturation_table_takes_the_polarization_of_the_report():
    """The saturation polarization of the scene's M/M_sat is the law report's, mu0 Ms of the fitted tail for a table with
    out_of_range "approach_to_saturation" (not B - mu0 H at the data end): the values agree with the report's to 1e-4 and
    never exceed 1."""
    H = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 1e4, 1e5]
    Ms = 1.6 / MU0
    a = Ms / 1999.0
    doc = design({"kind": "iron", "bh": {"law": "table", "H_A_m": H, "B_T": [MU0 * (h + Ms * h / (a + h)) for h in H],
                                         "out_of_range": "approach_to_saturation"}}, name="scene_tail")
    rep = axmp.Design(copy.deepcopy(doc)).material_report("core")
    assert rep["J_saturation_source"] in ("fitted", "given"), rep["J_saturation_source"]
    BN = rep["law"]["range"]["B_max_T"]
    assert abs(rep["J_saturation_T"] - (BN - MU0 * 1e5)) > 1e-4  # the data end is not the report's value
    f = axmp.Design(doc).solve(threads=1).scene()["field"]
    V = arr(f["vertices"])
    q = {k: arr(f["quantities"][k])[:, 0] for k in KEYS}
    B = arr(f["quantities"]["Bmag"])[:, 0]
    m = 1e-6
    r, z = V[:, 0], V[:, 1]
    inside = (r > IRON_R[0] + m) & (r < IRON_R[1] - m) & (z > IRON_Z[0] + m) & (z < IRON_Z[1] - m)
    outside = (r > IRON_R[1] + m) | (z < IRON_Z[0] - m) | (z > IRON_Z[1] + m)
    check_values(doc, B, q, inside, outside)


def test_a_vacuum_knee_has_no_saturation_to_divide_by():
    """A knee with mu_r 1 is vacuum: J_saturation_T = 0, and M/M_sat is written as 0 in its region (not 0/0)."""
    doc = design({"kind": "iron", "mu_r": 1.0}, name="scene_vacuum_knee")
    f = axmp.Design(copy.deepcopy(doc)).solve(threads=1).scene()["field"]
    V = arr(f["vertices"])
    q = arr(f["quantities"]["M_over_Msat"])[:, 0]
    m = 1e-6
    inside = (V[:, 0] > IRON_R[0] + m) & (V[:, 0] < IRON_R[1] - m) & (V[:, 1] > IRON_Z[0] + m) & (V[:, 1] < IRON_Z[1] - m)
    assert inside.sum() > 50 and np.all(q[inside] == 0.0), q[inside][:5]


def test_a_design_without_iron_has_no_iron_scalars():
    doc = design({"kind": "linear", "mu_r": 50.0}, name="scene_linear")
    sc = axmp.Design(copy.deepcopy(doc)).solve(threads=1).scene()
    for k in KEYS:
        assert k not in sc["field"]["quantities"] and k not in sc["field"]["units"], k


@pytest.mark.skipif(not SLOW or not axmp.build_info().get("engine_3d"),
                    reason="3D solve (about a minute): AXMP_SLOW=1 and a build with the 3D engine")
def test_the_3d_slices_carry_the_iron_scalars():
    doc = design(FK, name="scene_iron_3d", three_d=True)
    sc = axmp.Design(copy.deepcopy(doc)).solve().scene()
    iron_attrs = {int(a) for a, n in sc["attr_names"].items() if n == "block"}
    for sl in sc["slices"]:
        for k in KEYS:
            assert k in sl["quantities"] and sl["units"][k] == "1", k
        q = {k: arr(sl["quantities"][k])[:, 0] for k in KEYS}
        B = arr(sl["quantities"]["Bmag"])[:, 0]
        # region_attr is per triangle and the quantities are per vertex; the vertices of a slice are not shared between
        # elements (each cut polygon writes its own), so a vertex has the region of the triangles that use it
        attr = np.zeros(len(B), dtype=int)
        attr[arr(sl["indices"]).astype(int).ravel()] = np.repeat(arr(sl["region_attr"])[:, 0].astype(int), 3)
        inside = np.isin(attr, list(iron_attrs))
        check_values(doc, B, q, inside, ~inside)
