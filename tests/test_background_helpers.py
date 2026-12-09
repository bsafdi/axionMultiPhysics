"""The Python helpers of general backgrounds (python/axionmultiphysics/background.py; docs/design_format.md):
loop_field, dipole_field, coil_loops, A_from_B_grid, evaluate_background. References:
tests/reference/background_sources_reference.py (quadratures, closed forms, the tricubic interpolant) and
tests/_coil_field.py (a thick coil by Gauss quadrature of loops). Seconds.

Return conventions fixed by this file: loop_field and dipole_field return
(B, A) as arrays of shape (n, 3); A_from_B_grid returns {"block": <grid_A block>, "checks": {...}};
evaluate_background returns (B, A) of shape (n, 3).
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from axionmultiphysics import background as bgh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
sys.path.insert(0, str(ROOT / "tests"))
import background_sources_reference as ref  # noqa: E402
import _coil_field  # noqa: E402

warnings.filterwarnings("ignore", module="scipy.integrate")
MU0 = ref.MU0


def _rel(a, b):
    return np.max(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)) / np.max(np.linalg.norm(b, axis=1))


def test_loop_field_against_quadrature():
    """The AGM form in numpy against the paired Biot-Savart quadrature, near the axis (1e-9 a) and near the wire
    included (1e-3 a): relative 1e-10 (design T1)."""
    c, n, a, at = [0.1, -0.2, 0.3], [0.3, -0.5, 1.0], 0.4, 2.5e4
    lp = ref.Loop(c, n, a, at)
    e1, e2, e3 = lp.e1, lp.e2, lp.e3
    pts = [lp.c + z * e3 + rho * (0.6 * e1 + 0.8 * e2) for rho, z in
           [(1e-9 * a, 0.3), (0.2, 0.1), (0.4 * (1 + 1e-3), 0.0), (0.7, -0.3), (5.0, 2.0)]]
    B, A = bgh.loop_field(c, n, a, at, np.array(pts))
    Br, Ar = lp.field_quad(np.array(pts))
    for i in range(len(pts)):
        assert np.linalg.norm(B[i] - Br[i]) <= 1e-10 * np.linalg.norm(Br[i]), i
        assert np.linalg.norm(A[i] - Ar[i]) <= 1e-10 * np.linalg.norm(Ar[i]) + 1e-30, i


def test_dipole_field_closed_form():
    c, m = [1.2, -0.4, 0.3], [30.0, -12.0, 150.0]
    X = np.array([[0.1, 0.2, -0.3], [2.0, 1.0, 1.0]])
    B, A = bgh.dipole_field(c, m, X)
    Br, Ar, _, _ = ref.dipole(c, m, X)
    assert _rel(B, Br) <= 1e-13 and _rel(A, Ar) <= 1e-13


def test_coil_loops_is_a_sum_of_loops_with_the_coils_field():
    """coil_loops: a `sum` of loops at Gauss-Legendre points of the rectangular cross-section, the weights as
    currents: total ampere-turns kept; its field equals the thick coil's (Gauss quadrature of loops in the
    reference) to the quadrature's accuracy at points away from the winding."""
    blk = bgh.coil_loops([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.8, 0.9, 1.2, 2.0e5, 4, 24)
    assert blk["type"] == "sum" and len(blk["terms"]) == 4 * 24
    assert sum(t["ampere_turns"] for t in blk["terms"]) == pytest.approx(2.0e5, rel=1e-12)
    for t in blk["terms"]:
        assert t["type"] == "loop" and 0.8 < t["radius"] < 0.9 and abs(t["center"][2]) < 0.6
    rho = np.array([0.0, 0.2, 0.4, 0.5])
    z = np.array([0.0, 0.1, -0.3, 0.2])
    Br_ref, Bz_ref = _coil_field.coil_field([0.8, 0.9], [-0.6, 0.6], 2.0e5, rho, z, nr=8, nz=160)
    pts = np.stack([rho, 0 * rho, z], -1)
    B = np.zeros((len(rho), 3))
    for t in blk["terms"]:
        B += bgh.loop_field(t["center"], t["axis"], t["radius"], t["ampere_turns"], pts)[0]
    want = np.stack([Br_ref, 0 * rho, Bz_ref], -1) * MU0 / _coil_field.MU0
    assert _rel(B, want) <= 1e-6


def test_A_from_B_grid():
    """A_from_B_grid (homotopy formula about a centre in the box): its curl is the input field to the interpolation
    order (checks returned with the block), the block is gauge "unspecified" with psi false, and B does not depend on
    the centre while A does (by a gradient)."""
    lp = ref.Loop([0.6, 2.2, -0.4], [0.3, 1.0, 0.2], 1.5, 1.0e4)
    xs = np.linspace(-0.5, 0.5, 21)
    Z, Y, X = np.meshgrid(xs, xs, xs, indexing="ij")
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
    B = lp.field_textbook(P)[0]
    out = bgh.A_from_B_grid(xs, xs, xs, B[:, 0], B[:, 1], B[:, 2])
    blk, checks = out["block"], out["checks"]
    assert blk["type"] == "grid_A" and blk.get("gauge", "unspecified") == "unspecified" and blk["psi"] is False
    out2 = bgh.A_from_B_grid(xs, xs, xs, B[:, 0], B[:, 1], B[:, 2], center=[0.2, -0.1, 0.3])
    g1 = ref.GridA(blk["x"], blk["y"], blk["z"], blk["Ax"], blk["Ay"], blk["Az"])
    b2 = out2["block"]
    g2 = ref.GridA(b2["x"], b2["y"], b2["z"], b2["Ax"], b2["Ay"], b2["Az"])
    rng = np.random.default_rng(4)
    Q = rng.uniform(-0.45, 0.45, size=(100, 3))
    Bex = lp.field_textbook(Q)[0]
    A1, B1, _ = g1.eval(Q)
    A2, B2, _ = g2.eval(Q)
    # h = 0.05 m on the design's smooth case: the interpolant's own error is ~2e-5 (h = 1/16 in design 3.5: 2.2e-6
    # at h = 1/16 of a unit box; here 1/20 of a unit box), the 16-point homotopy quadrature adds less
    assert _rel(B1, Bex) <= 1e-4 and _rel(B2, Bex) <= 1e-4
    assert _rel(B1, B2) <= 1e-4
    assert _rel(A1, A2) > 1e-3       # different gauges
    assert checks["curl_error"] <= 1e-4 and checks["divB_h_over_B"] <= 1e-3
    # a uniform field gives B x (x - x0)/2 (design 10: [V] by hand)
    Bu = np.tile([0.1, -0.2, 0.3], (len(P), 1))
    u = bgh.A_from_B_grid(xs, xs, xs, Bu[:, 0], Bu[:, 1], Bu[:, 2], center=[0.1, 0.0, -0.2])["block"]
    Au = np.stack([u["Ax"], u["Ay"], u["Az"]], -1)
    exact = 0.5 * np.cross([0.1, -0.2, 0.3], P - np.array([0.1, 0.0, -0.2]))
    assert np.max(np.abs(Au - exact)) <= 1e-14 * np.max(np.abs(exact)) + 1e-17


def test_evaluate_background_any_block():
    """evaluate_background: B and A of any block, as the engine evaluates it (loop, a sum with scale, grid_A)."""
    c, n, a, at = [0.1, -0.2, 0.3], [0.3, -0.5, 1.0], 0.4, 2.5e4
    X = np.array([[0.4, 0.1, 0.2], [-0.3, 0.6, 0.9]])
    B, A = bgh.evaluate_background({"type": "loop", "center": c, "axis": n, "radius": a, "ampere_turns": at}, X)
    Br, Ar = ref.Loop(c, n, a, at).field_quad(X)
    assert _rel(B, Br) <= 1e-12 and _rel(A, Ar) <= 1e-12
    s = {"type": "sum", "scale": 2.0, "terms": [{"type": "loop", "center": c, "axis": n, "radius": a, "ampere_turns": at},
                                                {"type": "dipole", "center": [1.2, 0, 0], "moment_A_m2": [0, 0, 150.0]}]}
    Bs, _ = bgh.evaluate_background(s, X)
    assert _rel(Bs, 2 * (Br + ref.dipole([1.2, 0, 0], [0, 0, 150.0], X)[0])) <= 1e-12
    xs = np.linspace(-0.5, 0.5, 9)
    g = ref.GridA.sample(lambda P: ref.Loop(c, n, a, at).field_textbook(P)[1], xs, xs * 0.8, xs * 1.2)
    Bg, Ag = bgh.evaluate_background(g.block(gauge="free_space"), X * 0.5)
    Ag_ref, Bg_ref, _ = g.eval(X * 0.5)
    assert _rel(Bg, Bg_ref) <= 1e-11 and _rel(Ag, Ag_ref) <= 1e-12
