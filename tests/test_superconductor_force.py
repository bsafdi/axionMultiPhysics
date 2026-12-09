"""The force on a superconducting body converges under mesh refinement, in both engines.

References (tests/_sc_force_reference.py, derivations there):

- a superconducting sphere (R = 0.1 m) in a field with a uniform gradient, B = (B0 + G z) e_z - (G rho/2) e_rho:
  F_z = -(2 pi R^3/mu0) B0 G exactly, -5000 N for B0 = 1 T, G = 1 T/m. The field is a `background` grid, which the
  engines' Hermite interpolation reproduces exactly (psi is bilinear in r^2 and z);
- the sphere near a coaxial winding: the exact multipole series of the sphere's response. The winding's own J x B
  force, a volume integral of the field, reproduces it to 1e-6 at order 2 and 1e-8 at order 3;
- Newton's third law with a second body: the winding, or a second superconductor in a uniform field (no net force
  on the pair);
- the axisymmetric engine's converged force for an axisymmetric 3D design (its order 2 and order 3 values agree to
  5 digits).

The rate test refines one mesh uniformly (`mesh.refinements`), so the geometry is fixed and the successive differences
of the force measure the discretization's order alone: the force is a smooth functional of the field and converges at
the energy's rate h^(2p) (measured 1.93 and 1.96 at order 1, 3.99 and 4.03 at order 2), where the surface integral of
the magnetic pressure converges at the field's rate h^p (0.78 and 1.95 on the same meshes) or not at all in 3D.
The bounds against the references are discretization bounds: the error measured on that mesh times a margin, each far
below the surface integral's error on the same mesh (quoted next to each bound).
"""
from __future__ import annotations

import math
import os

import pytest

import axionmultiphysics as axmp
import _mpi_launch  # tests/_mpi_launch.py: the launcher and the MPI slot count
from _sc_force_reference import (gradient_grid, sphere_in_gradient_Fz, sphere_in_linear_field, sphere_near_winding_Fz,
                                 sphere_near_winding_in_uniform_field_Fz)

SCH = "axionmultiphysics.design/1"
R_BALL = 0.1
F_GRAD = sphere_in_gradient_Fz(R_BALL, 1.0, 1.0)  # -5000 N
VOLUME = "volume (eggshell) Maxwell stress"
# a winding 4.4 mm below the sphere, well inside the 35 mm layer, which thins to 2.2 mm towards it
COIL_R, COIL_Z, COIL_NI = (0.03, 0.07), (-0.13, -0.10), 1e5
F_COIL = sphere_near_winding_Fz(R_BALL, COIL_R, COIL_Z, COIL_NI, n=20, L=700)  # +5998.53 N (L = 1000: same)

slow = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="3D solves: set AXMP_SLOW=1")
needs_3d = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (MPI build)")


def _ball(sym, h):
    if sym == "axi":
        return {"name": "ball", "shape": {"disk": {"center": [0.0, 0.0], "radius": R_BALL}}, "material": "nb",
                "surface_size": h}
    return {"name": "ball", "solid": {"sphere": {"center": [0, 0, 0], "radius": R_BALL}}, "material": "nb",
            "surface_size": h}


def _grad_doc(order, h, sym="axi", refinements=0):
    doc = {"schema": SCH, "name": "sc_gradient", "background": gradient_grid(1.0, 1.0, 1.5, -1.5, 1.5, 0.5),
           "regions": [_ball(sym, h)], "mesh": {"order": order, "size": 0.05, "surface_size": h}}
    if sym == "axi":
        doc["mesh"]["domain_radius"] = 0.6
    else:
        doc["symmetry"], doc["mesh"]["size"] = "3d", 0.1
    if refinements:
        doc["mesh"]["refinements"] = refinements
    return doc


def _coil_doc(order, h, sym="axi"):
    if sym == "axi":
        coil = {"name": "coil", "shape": {"rect": {"r": list(COIL_R), "z": list(COIL_Z)}}, "material": "winding"}
    else:
        coil = {"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": list(COIL_R), "z": list(COIL_Z)}}}},
                "material": "winding"}
    doc = {"schema": SCH, "name": "sc_coil", "regions": [_ball(sym, h), coil],
           "mesh": {"order": order, "size": 0.05 if sym == "axi" else 0.1, "surface_size": h},
           "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": COIL_NI}]}
    if sym != "axi":
        doc["symmetry"] = "3d"
    return doc


def _axi(r, body):
    return r.data["forces"]["superconductor:" + body]


def _f3d(r, body):
    return r.data["forces"]["superconductors"][body]


# ---------------------------------------------------------------- axisymmetric engine

@pytest.mark.parametrize("order, min_rate", [(1, 1.75), (2, 3.5)])
def test_axi_force_converges_at_the_energy_rate(tmp_path, order, min_rate):
    """Three nested meshes: F_k - F_(k+1) ~ h^q. Theory q = 2p (energy rate); measured 1.93 (order 1) and 3.99
    (order 2) from this mesh, against 0.78 and 1.95 for the surface integral of the pressure."""
    F = []
    for k in range(3):
        r = axmp.Design(_grad_doc(order, 0.01, refinements=k)).solve(tmp_path / f"o{order}r{k}", verbose=0)
        F.append(_axi(r, "ball")["Fz_N"])
    rate = math.log2(abs((F[0] - F[1]) / (F[1] - F[2])))
    print("order", order, "forces", F, "observed order", rate)
    assert rate > min_rate


@pytest.mark.parametrize("order, h, tol", [
    (1, 0.0025, 0.01),     # measured 0.14 %; the surface integral -5.0 %
    (2, 0.005, 1e-4),      # measured 2.5e-6; the surface integral -2.8e-3
])
def test_axi_sphere_in_a_gradient_matches_the_closed_form(tmp_path, order, h, tol):
    r = axmp.Design(_grad_doc(order, h)).solve(tmp_path / "g", verbose=0)
    f = _axi(r, "ball")
    err = f["Fz_N"] / F_GRAD - 1
    surface = r.data["forces"]["distributions"]["ball"]["Fz_N"]   # the integral of the surface traction
    print("order", order, "h", h, "force", f["Fz_N"], "relative error", err, "surface form", surface)
    assert abs(err) < tol
    assert f["method"] == VOLUME


def test_axi_sphere_near_a_winding_matches_the_series_and_balances_the_winding(tmp_path):
    """The winding is 4.4 mm away, so the layer thins out towards it (it must stay out of the current). Order 2,
    h = 5 mm: measured -5.7e-5 against the series and 5.1e-5 closure with the winding's J x B force (itself 6e-6 off);
    the surface integral is -7.2e-3 off. Bounds 3e-4."""
    r = axmp.Design(_coil_doc(2, 0.005)).solve(tmp_path / "c", verbose=0)
    F = _axi(r, "ball")["Fz_N"]
    Fw = r.data["forces"]["w"]["Fz_excluding_self_N"]
    print("sphere", F, "series", F_COIL, "winding", Fw)
    assert F == pytest.approx(F_COIL, rel=3e-4)
    assert abs(F + Fw) < 3e-4 * abs(F)


def test_axi_two_superconductors_in_a_uniform_field_balance(tmp_path):
    """No net force acts on bodies in a uniform field. Two spheres 2 cm apart (both layers thin out towards the other
    body): measured closure 1.3e-5 of the force at order 2, h = 5 mm; the surface integrals close to 5.7e-3."""
    doc = {"schema": SCH, "name": "sc_pair", "background": {"type": "uniform", "Bz": 1.0},
           "regions": [{"name": "big", "shape": {"disk": {"center": [0.0, 0.0], "radius": 0.1}}, "material": "nb"},
                       {"name": "small", "shape": {"disk": {"center": [0.0, 0.17], "radius": 0.05}}, "material": "nb"}],
           "mesh": {"order": 2, "size": 0.05, "surface_size": 0.005, "domain_radius": 0.6}}
    r = axmp.Design(doc).solve(tmp_path / "pair", verbose=0)
    Fb, Fs = _axi(r, "big")["Fz_N"], _axi(r, "small")["Fz_N"]
    print("big", Fb, "small", Fs)
    assert Fb > 0 > Fs                     # the two diamagnetic bodies repel along the field
    assert abs(Fb + Fs) < 3e-4 * abs(Fs)


def _edge_doc(half, sym="axi", h=0.005):
    """The gradient sphere in a grid that ends `half` from the centre (r and |z|): the tabulated field is cut there."""
    doc = _grad_doc(2 if sym == "axi" else 1, h, sym)
    doc["background"] = gradient_grid(1.0, 1.0, half, -half, half, 0.005)
    return doc


@pytest.mark.parametrize("half", [0.125, 0.11])
def test_axi_grid_edge_in_the_layer_is_an_obstacle(tmp_path, half):
    """A grid background is zero outside its box, so its edge is a current sheet and a sheet of div B: where it crosses
    the layer the volume identity fails (-4.6 % and -44 % measured before the edge was an obstacle, without a warning).
    The layer thins towards the edge instead: measured 3.3e-5 (box 0.125 m) and 1.2e-5 (0.11 m) at order 2, 5 mm, as
    without an edge. Bound 3e-4."""
    r = axmp.Design(_edge_doc(half)).solve(tmp_path / "e", verbose=0)
    f = _axi(r, "ball")
    print("box", half, "force", f["Fz_N"], f["method"])
    assert f["method"] == VOLUME
    assert f["Fz_N"] == pytest.approx(F_GRAD, rel=3e-4)


def test_axi_grid_edge_on_the_body_keeps_the_surface_form(tmp_path):
    r = axmp.Design(_edge_doc(0.1)).solve(tmp_path / "e", verbose=0)
    f = _axi(r, "ball")
    assert f["method"] == "surface Maxwell stress"
    assert any("superconductor 'ball' touches the edge of the background grid" in w for w in r.data["warnings"])


def test_axi_touching_superconducting_regions_are_one_body(tmp_path):
    """The gradient sphere built of two regions that share a face: one body for the force, as in the 3D engine (named
    after its first region, `regions` lists both), with the volume form; measured 4.3e-6, as for one region."""
    R = R_BALL
    lower = {"contour": {"start": [0.0, -R], "segments": [
        {"ellipse": {"center": [0.0, 0.0], "axes": [R, R], "t": [-math.pi / 2, 0.0]}}, {"line": [0.0, 0.0]},
        {"line": [0.0, -R]}]}}
    upper = {"contour": {"start": [0.0, 0.0], "segments": [
        {"line": [R, 0.0]}, {"ellipse": {"center": [0.0, 0.0], "axes": [R, R], "t": [0.0, math.pi / 2]}},
        {"line": [0.0, 0.0]}]}}
    doc = _grad_doc(2, 0.005)
    doc["regions"] = [{"name": "upper", "shape": upper, "material": "nb", "surface_size": 0.005},
                      {"name": "lower", "shape": lower, "material": "nb", "surface_size": 0.005}]
    r = axmp.Design(doc).solve(tmp_path / "two", verbose=0)
    f = r.data["forces"]
    assert "superconductor:upper" not in f
    body = f["superconductor:lower"]
    print(body)
    assert body["regions"] == ["lower", "upper"] and body["method"] == VOLUME
    assert body["Fz_N"] == pytest.approx(F_GRAD, rel=1e-4)


def test_axi_contact_with_magnetic_material_uses_the_tangential_H(tmp_path):
    """A superconducting can standing on a mu_r = 1000 slab in 0.2 T (pressure scale B^2/(2 mu0) x face area = 500 N).
    On the shared face B.n = 0 and H_t is continuous, so the stress there is mu0 |H_t|^2/2, not |B|^2/(2 mu0) of the
    slab's field: measured -395, -459, -463 N at 4, 2, 1 mm, where |B|^2/(2 mu0) gave +2250, +2814, +3306 N and grew
    under refinement. (It is not the force through a closing gap, about +87 N: see docs/physics/forces.md.)"""
    def run(h):
        doc = {"schema": SCH, "name": "can_on_slab", "background": {"type": "uniform", "Bz": 0.2},
               "materials": {"fe": {"kind": "linear", "mu_r": 1000.0}},
               "regions": [{"name": "can", "shape": {"rect": {"r": [0.0, 0.1], "z": [0.0, 0.1]}}, "material": "nb"},
                           {"name": "slab", "shape": {"rect": {"r": [0.0, 0.1], "z": [-0.06, 0.0]}}, "material": "fe"}],
               "mesh": {"order": 2, "size": 0.05, "surface_size": h, "domain_radius": 0.8}}
        r = axmp.Design(doc).solve(tmp_path / f"c{h}", verbose=0)
        assert any("superconductor 'can' touches region 'slab'" in w for w in r.data["warnings"])
        return _axi(r, "can")
    a, b = run(0.004), run(0.002)
    print(a, b)
    assert a["method"] == b["method"] == "surface Maxwell stress"
    assert abs(b["Fz_N"]) < 600 and abs(a["Fz_N"] / b["Fz_N"] - 1) < 0.2


def test_axi_body_touching_a_winding_keeps_the_surface_form(tmp_path):
    """No vacuum layer separates a superconductor from a winding it touches: the surface form is reported, says so,
    and a warning names the winding."""
    doc = {"schema": SCH, "name": "touch",
           "regions": [{"name": "can", "shape": {"rect": {"r": [0.0, 0.1], "z": [0.0, 0.1]}}, "material": "nb"},
                       {"name": "coil", "shape": {"rect": {"r": [0.1, 0.14], "z": [0.0, 0.1]}}, "material": "winding"}],
           "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1e5}],
           "mesh": {"order": 2, "size": 0.05, "surface_size": 0.01}}
    r = axmp.Design(doc).solve(tmp_path / "touch", verbose=0)
    f = _axi(r, "can")
    assert f["method"] == "surface Maxwell stress"
    assert f["Fz_N"] == pytest.approx(r.data["forces"]["distributions"]["can"]["Fz_N"], rel=1e-9)
    assert any("superconductor 'can' touches region 'coil'" in w for w in r.data["warnings"])


# ---------------------------------------------------------------- 3D engine

@slow
@needs_3d
def test_3d_sphere_in_a_gradient_converges_to_the_closed_form(tmp_path):
    """Order 1 on two meshes (the surface size halved; geometry and field converge together) and order 2 on the
    coarse one. Measured: -2.4 % and -0.26 % at order 1 (the surface integral -33 % and -15 %), +0.04 % at order 2
    (surface -5.5 %). Order 2 at a surface size of R/2.5 is a percent method (another sphere at the same surface size:
    -0.7 % to -1.2 %, one component -4 % off the axis), so its bound is 2 %; the torque test asserts order 2 on a mesh
    with margin."""
    errs = []
    for h in (0.04, 0.02):
        r = axmp.Design(_grad_doc(1, h, "3d")).solve(tmp_path / f"o1_{h}", verbose=0)
        errs.append(_f3d(r, "ball")["F_N"][2] / F_GRAD - 1)
    r = axmp.Design(_grad_doc(2, 0.04, "3d")).solve(tmp_path / "o2", verbose=0)
    f = _f3d(r, "ball")
    e2 = f["F_N"][2] / F_GRAD - 1
    print("order 1 relative errors", errs, "order 2", e2)
    assert abs(errs[1]) < 0.01
    assert abs(errs[0] / errs[1]) > 3          # observed order > 1.6 (theory 2)
    assert abs(e2) < 0.02
    assert f["method"] == VOLUME and abs(f["F_N"][0]) + abs(f["F_N"][1]) < 0.01 * abs(f["F_N"][2])


# the 3D winding: 2.1 cm below the sphere, inside the sphere's 35 mm layer, which has to thin out towards it
COIL3_R, COIL3_Z = (0.06, 0.10), (-0.125, -0.105)


@slow
@needs_3d
def test_3d_sphere_near_a_winding_matches_the_series_and_balances_the_winding(tmp_path):
    """Order 2, surface size 4 cm: measured -0.72 % against the series (the surface integral -8.1 %) and 2.7 % closure
    with the winding's J x B force (which is itself -3.4 % off: the winding's 2 cm cross-section is one element). Bounds
    3 % and 6 %; a layer that reached into the winding would carry part of its Lorentz force, tens of percent."""
    doc = _coil_doc(2, 0.04, "3d")
    doc["regions"][1]["solid"] = {"revolve": {"profile": {"rect": {"r": list(COIL3_R), "z": list(COIL3_Z)}}}}
    ref = sphere_near_winding_Fz(R_BALL, COIL3_R, COIL3_Z, COIL_NI, n=16, L=160)
    r = axmp.Design(doc).solve(tmp_path / "c3", verbose=0)
    F = _f3d(r, "ball")["F_N"][2]
    Fw = r.data["forces"]["windings"]["w"]["F_N"][2]
    print("sphere", F, "series", ref, "winding", Fw)
    assert F == pytest.approx(ref, rel=0.03)
    assert abs(F + Fw) < 0.06 * abs(F)


@slow
@needs_3d
def test_3d_superconductor_next_to_a_magnetic_sphere_matches_the_axisymmetric_engine(tmp_path):
    """A superconducting sphere 4 cm from a mu_r = 1000 sphere in a uniform 1 T field. The axisymmetric engine's force
    on the superconductor, +3584.48 N, is converged (order 2 at h = 4, 2, 1 mm and order 3 at 4, 2 mm agree to five
    digits, and close with the magnetic sphere's force to 4e-6). 3D, order 2, surface size 3 cm: measured -1.5 % (the
    surface integral -4.2 %) and 0.65 % closure with the magnetic sphere's eggshell force (surface integral: 3.3 %).
    Bounds 3 % and 2 %."""
    doc = {"schema": SCH, "name": "sc_pair_3d", "symmetry": "3d", "background": {"type": "uniform", "Bz": 1.0},
           "materials": {"fe": {"kind": "linear", "mu_r": 1000.0}},
           "regions": [{"name": "ball", "solid": {"sphere": {"center": [0, 0, 0], "radius": 0.08}}, "material": "fe"},
                       {"name": "scball", "solid": {"sphere": {"center": [0, 0, 0.18], "radius": 0.06}},
                        "material": "nb"}],
           "mesh": {"size": 0.12, "surface_size": 0.03, "order": 2}}
    r = axmp.Design(doc).solve(tmp_path / "pair", verbose=0)
    f = r.data["forces"]
    F = f["superconductors"]["scball"]["F_N"][2]
    Fm = f["magnetic_materials"]["ball"]["F_N"][2]
    print("superconductor", F, "magnetic sphere", Fm)
    assert F == pytest.approx(3584.48, rel=0.03)
    assert abs(F + Fm) < 0.02 * abs(F)


@slow
@needs_3d
def test_3d_two_superconductors_in_a_uniform_field_balance(tmp_path):
    """The two spheres of the axisymmetric test, 2 cm apart: the larger one's layer (35 mm) thins out towards the
    smaller one. The axisymmetric engine gives +/-1492.50 N (order 3). 3D, order 2, surface size 3 cm (one element
    across the gap): measured +0.32 % on the larger sphere, -2.4 % on the smaller, closure 2.7 %; the surface integral
    is -13 % off on the larger sphere. Bounds 2 %, 5 % and 5 % (a layer reaching the other body would carry a share
    of that body's force, tens of percent)."""
    doc = {"schema": SCH, "name": "sc_pair_3d", "symmetry": "3d", "background": {"type": "uniform", "Bz": 1.0},
           "regions": [{"name": "big", "solid": {"sphere": {"center": [0, 0, 0], "radius": 0.1}}, "material": "nb"},
                       {"name": "small", "solid": {"sphere": {"center": [0, 0, 0.17], "radius": 0.05}},
                        "material": "nb"}],
           "mesh": {"order": 2, "size": 0.1, "surface_size": 0.03}}
    r = axmp.Design(doc).solve(tmp_path / "pair", verbose=0)
    Fb, Fs = _f3d(r, "big")["F_N"][2], _f3d(r, "small")["F_N"][2]
    print("big", Fb, "small", Fs)
    assert Fb == pytest.approx(1492.50, rel=0.02)
    assert Fs == pytest.approx(-1492.50, rel=0.05)
    assert abs(Fb + Fs) < 0.05 * Fb


@slow
@needs_3d
def test_3d_contact_with_magnetic_material_uses_the_tangential_H(tmp_path):
    """The can on the slab of the axisymmetric test, in 3D: the fallback takes mu0 |H_t|^2/2 on the shared face, as the
    axisymmetric engine does (-463 N there). Measured -188, -262 N at order 1 (surface 2 and 1 cm) and -305 N at
    order 2 (2 cm): the surface form converges slowly, but |B|^2/(2 mu0) of the slab's field gives thousands of
    newtons pushing the other way."""
    doc = {"schema": SCH, "name": "can_on_slab_3d", "symmetry": "3d", "background": {"type": "uniform", "Bz": 0.2},
           "materials": {"fe": {"kind": "linear", "mu_r": 1000.0}},
           "regions": [{"name": "can", "solid": {"cylinder": {"base": [0, 0, 0], "axis": [0, 0, 0.1], "radius": 0.1}},
                        "material": "nb"},
                       {"name": "slab", "solid": {"cylinder": {"base": [0, 0, -0.06], "axis": [0, 0, 0.06], "radius": 0.1}},
                        "material": "fe"}],
           "mesh": {"order": 1, "size": 0.1, "surface_size": 0.01, "domain_radius": 0.8}}
    r = axmp.Design(doc).solve(tmp_path / "c", verbose=0)
    f = _f3d(r, "can")
    print(f)
    assert f["method"] == "surface Maxwell stress"
    assert any("superconducting body 'can' touches region 'slab'" in w for w in r.data["warnings"])
    assert -600 < f["F_N"][2] < -100


@needs_3d
def test_3d_body_touching_a_winding_keeps_the_surface_form(tmp_path):
    doc = {"schema": SCH, "name": "touch_3d", "symmetry": "3d",
           "regions": [{"name": "can", "solid": {"revolve": {"profile": {"rect": {"r": [0.0, 0.1], "z": [0.0, 0.1]}}}},
                        "material": "nb"},
                       {"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": [0.1, 0.14], "z": [0.0, 0.1]}}}},
                        "material": "winding"}],
           "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1e5}],
           "mesh": {"order": 1, "size": 0.1, "surface_size": 0.04}}
    r = axmp.Design(doc).solve(tmp_path / "touch", verbose=0)
    f = _f3d(r, "can")
    assert f["method"] == "surface Maxwell stress" and f["F_N"] == f["F_surface_N"]
    assert "layer_thickness_m" not in f
    assert any("superconducting body 'can' touches region 'coil'" in w for w in r.data["warnings"])


@slow
@needs_3d
def test_3d_grid_edge_in_the_layer_is_an_obstacle(tmp_path):
    """The 3D engine: a box ending 0.025 m from the sphere cuts its 35 mm layer, which thins towards the edge: measured
    +0.33 % at order 1, 1 cm. With the edge on the body the surface form is reported, with a warning naming the edge."""
    r = axmp.Design(_edge_doc(0.125, "3d", 0.01)).solve(tmp_path / "e", verbose=0)
    f = _f3d(r, "ball")
    assert f["method"] == VOLUME and f["F_N"][2] == pytest.approx(F_GRAD, rel=0.01)
    r = axmp.Design(_edge_doc(0.1, "3d", 0.02)).solve(tmp_path / "on", verbose=0)
    assert _f3d(r, "ball")["method"] == "surface Maxwell stress"
    assert any("superconducting body 'ball' touches the edge of the background grid" in w for w in r.data["warnings"])


@slow
@needs_3d
def test_3d_force_and_torque_on_a_sphere_off_the_axis(tmp_path):
    """A sphere (R = 0.08 m) centred at c = (0.08, 0.05, 0.03) m in B = (B0 + G z) e_z - (G rho/2) e_rho, B0 = 0.5 T,
    G = 4 T/m: F = -(pi R^3/mu0) grad |B|^2 at c = (-819, -512, -6349) N and, the pressure on a sphere passing through
    its centre, the torque about the origin c x F = (-302.1, 483.3, 0) N m. Order 2, surface size 2 cm: measured
    F within 0.2 % per component, torque (-301.3, 482.3, 0.06) N m, and the torque about the centre 3e-4 of |c x F|.
    Bounds 1 %, 1 % and 3e-3."""
    R, c, B0, G = 0.08, (0.08, 0.05, 0.03), 0.5, 4.0
    Fref, Tref = sphere_in_linear_field(R, c, B0, G)
    doc = {"schema": SCH, "name": "sc_off_axis", "symmetry": "3d", "background": gradient_grid(B0, G, 1.5, -1.5, 1.5, 0.5),
           "regions": [{"name": "ball", "solid": {"sphere": {"center": list(c), "radius": R}}, "material": "nb",
                        "surface_size": 0.02}],
           "mesh": {"order": 2, "size": 0.1, "surface_size": 0.02}}
    r = axmp.Design(doc).solve(tmp_path / "off", verbose=0)
    f = _f3d(r, "ball")
    F, T = f["F_N"], f["torque_Nm"]
    print("force", F, Fref, "torque", T, Tref)
    nF, nT = math.hypot(*Fref), math.hypot(*Tref)
    assert f["method"] == VOLUME
    assert all(abs(a - b) < 0.01 * nF for a, b in zip(F, Fref))
    assert all(abs(a - b) < 0.01 * nT for a, b in zip(T, Tref))
    cxF = [c[1] * F[2] - c[2] * F[1], c[2] * F[0] - c[0] * F[2], c[0] * F[1] - c[1] * F[0]]
    assert math.hypot(*(a - b for a, b in zip(T, cxF))) < 3e-3 * math.hypot(*cxF)


# ---------------------------------------------------------------- 3D engine on several MPI ranks

# The sphere beside the winding of the tests above, in a uniform background of 1 T: F_z = +14779.87 N, the winding's
# force plus the background's cross term with the winding's gradient at the centre (tests/_sc_force_reference.py).
B_CUT = 1.0
F_CUT = sphere_near_winding_in_uniform_field_Fz(R_BALL, COIL_R, COIL_Z, COIL_NI, B_CUT, n=20, L=700)


def _cut_doc():
    coil = {"name": "coil", "solid": {"revolve": {"profile": {"rect": {"r": list(COIL_R), "z": list(COIL_Z)}}}},
            "material": "winding"}
    return {"schema": SCH, "name": "sc_cut", "symmetry": "3d", "background": {"type": "uniform", "Bz": B_CUT},
            "regions": [{"name": "ball", "solid": {"sphere": {"center": [0, 0, 0], "radius": R_BALL}},
                         "material": "nb"}, coil],
            "windings": [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": COIL_NI}],
            "mesh": {"order": 2, "size": 0.1, "surface_size": 0.04}}


def _cut_observed(r):
    f = _f3d(r, "ball")
    return {"method": f["method"], "F": f["F_N"], "T": f["torque_Nm"], "Fs": f["F_surface_N"],
            "Fw": r.data["forces"]["windings"]["w"]["F_N"], "W": r.data["static"]["energy_J"],
            "peak": r.data["fields"]["superconductor_surface_T"]["ball"]}


def _rank_case(ranks):
    """One rank count, skipped when the run cannot have that many ranks (AXMP_MPI_SLOTS, else SLURM_NTASKS)."""
    slots = _mpi_launch.slots()
    return pytest.param(ranks, id=f"{ranks}ranks", marks=pytest.mark.skipif(
        slots is not None and ranks > slots,
        reason=f"{ranks} ranks need {ranks} MPI slots; {slots} available (AXMP_MPI_SLOTS, else SLURM_NTASKS)"))


@pytest.fixture(scope="module")
def _cut_one_rank(tmp_path_factory):
    """The one-rank solve, shared by the rank counts."""
    return _cut_observed(axmp.Design(_cut_doc()).solve(tmp_path_factory.mktemp("cut_np1"), verbose=0))


@needs_3d
@pytest.mark.skipif(not os.environ.get("AXMP_MPI") or not _mpi_launch.available(),
                    reason="needs >= 2 MPI slots and a launcher; set AXMP_MPI=1")
@pytest.mark.parametrize("ranks", [_rank_case(n) for n in (2, 4, 6, 8, 12, 16)])
def test_3d_force_on_a_superconductor_cut_by_the_partition(tmp_path, _cut_one_rank, ranks):
    """The sphere beside the winding in a uniform background (order 2), on one rank and on rank counts whose
    partitions cut the sphere (asserted). The background makes the sphere's DOFs prescribed values, minus the
    background's interpolant, which every rank must take from the DOF's owner: with Nedelec elements of order >= 2 two
    ranks' copies of a shared triangle's DOFs are related by an orientation block, not equal. A shared triangle inside
    the sphere changes only the field inside it (energy_J); one on its surface also the field outside, hence the force.

    Physics on either rank count: F_z against the closed form, the transverse force and the torque about the centre (0
    by symmetry), and Newton's third law with the winding (a uniform background puts no net force on the pair).
    Measured on Lawrencium (gmsh 4.15.2, 118k DOFs): F_z -0.23 %, transverse 0.33 % of F_z, torque 4.9e-3 of
    F_z R, the sum with the winding's force 0.80 % of F_z; bounds 0.6 %, 1 %, 1.5e-2 and 2 %. Against one rank, on 2
    to 16 ranks: forces, torque and the winding's force within 5e-12 of |F|, the peak surface field 2e-11, energy_J
    2e-13 (the static solve's relative tolerance is 1e-12); bounds 1e-8. With the ranks' copies averaged instead
    (the code before the restriction) energy_J was 16 to 53 % off on every rank count, and the force 1e-3 off on 6
    ranks and 13 % on 12, where shared triangles lie on the sphere's surface."""
    o1 = _cut_one_rank
    rn = axmp.Design(_cut_doc()).solve(tmp_path / f"np{ranks}", verbose=0, mpi_ranks=ranks)
    assert rn.data["mesh"]["mpi_ranks"] == ranks
    (body,) = [b for b in rn.data["static"]["bodies"] if b["names"] == ["ball"]]
    assert body["mpi_ranks"] >= 2, "the partition must cut the sphere, else this case checks nothing"
    on = _cut_observed(rn)
    print(f"{ranks} ranks, the sphere on {body['mpi_ranks']}: F", on["F"], "1 rank", o1["F"], "closed form", F_CUT,
          "; torque", on["T"], "; winding", on["Fw"], "; energy", on["W"], o1["W"])
    for o in (o1, on):
        assert o["method"] == VOLUME
        assert o["F"][2] == pytest.approx(F_CUT, rel=6e-3)
        assert math.hypot(o["F"][0], o["F"][1]) < 0.01 * F_CUT
        assert math.hypot(*o["T"]) < 1.5e-2 * F_CUT * R_BALL
        assert math.dist(o["F"], [-x for x in o["Fw"]]) < 0.02 * F_CUT
    scale = math.hypot(*o1["F"])
    for k, s in (("F", scale), ("Fs", scale), ("Fw", scale), ("T", scale * R_BALL)):
        assert max(abs(a - b) for a, b in zip(on[k], o1[k])) < 1e-8 * s, k
    assert on["peak"] == pytest.approx(o1["peak"], rel=1e-8)
    assert on["W"] == pytest.approx(o1["W"], rel=1e-8)

