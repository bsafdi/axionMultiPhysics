"""General background fields in the 3D static engine, and the pickup flux Psi with the exterior term.

The design of general backgrounds (docs/design_format.md, "General background kinds"; docs/physics/
general_backgrounds.md); its tests are numbered T3 and T5 to T14 below. References, all independent of the engine:
tests/reference/background_sources_reference.py (Biot-Savart quadratures, the tricubic interpolant written from its
specification, the flux of the free-space potential through a filamentary pickup, the uniform field's thirds), the
engine's own default path (a design whose magnet's axis passes through the domain centre has no exterior term: the
reference for the same physics with the sphere elsewhere), and a meshed winding (a design without background, whose
Psi is the all-space integral). Designs: tests/_general_background_cases.py.

Tolerances are ceilings with their reason: ten times the measured value (3D on 4 ranks) under a ceiling, with the
measurement recorded next to it. Every design that tests the exterior term asserts the strength rule: |E| / |Psi| >=
0.05 and at least 30 times the Psi tolerance used.

Order 2 elements throughout (the Psi integrand converges at O(h^2p)). AXMP_SLOW runs the solves (about 40 small 3D
designs); AXMP_MPI runs them on 4 ranks.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp

pytestmark = pytest.mark.skipif(not axmp.build_info()["engine_3d"], reason="needs the 3D engine (an MPI build)")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "g0"))
import _general_background_cases as C  # noqa: E402

ref = C.ref
SLOW = bool(os.environ.get("AXMP_SLOW"))
MPI = bool(os.environ.get("AXMP_MPI"))
RANKS = 4 if MPI else 1
slow = pytest.mark.skipif(not SLOW, reason="3D solves; set AXMP_SLOW=1")
MU0 = ref.MU0

# ------------------------------------------------------------------------------------------------ ceilings
# Psi of two designs of the same physics on different meshes (order 2, MESH): the Psi integrand converges at O(h^4);
# measured on main: T5's D0 (uniform) on MESH and on half the sizes differ by 1.4e-3 (31 585 and 80 489 elements)
PSI_MESH = 1e-2
# an identity of the form on one solution (Psi = mu0 m . k for a pickup at the centre in a shifted uniform field):
# quadrature only
PSI_IDENTITY = 3e-3
# the filamentary references for the slit ring (w/b = 0.1): measured on main, the ring gives 0.953 (D0, MESH), 0.954
# (D0, half the sizes) and 0.954 (T6's meshed winding) of the filament's Psi: a finite-section effect of the ring (w/b =
# 0.1; the distribution of the readout current over the wire's surface), not the mesh (equal at half the sizes). Ceiling 8e-2,
# still four times below the exterior term's 1/3 in T7 (i)
PSI_FILAMENT = 8e-2
# probe fields of the same physics on two meshes, relative to the largest |B| sampled. Measured beside the ring (2.5 w
# from its centre line, about 1.5 elements from its surface at MESH): T5's D0 against D1 differ by 5.2 % at the worst of
# the 32 points (median 1.2 %), D0 against D0 at half the sizes by 3.2 % (median 0.8 %), T6's analytic design against
# the meshed winding by 6.6 % (median 0.7 %) and against itself at half the sizes by 6.5 % (median 0.5 %): the mesh's
# error of the field next to a superconductor two elements across. The worst point is held to B_MESH (2.3 times the
# largest measured) and the median to B_MESH_MEDIAN (2.5 times); a reversed or unrotated source is an error of order 1
B_MESH = 0.15
B_MESH_MEDIAN = 3e-2
# T10's Psi against the meshed winding (see test_domain_radius)
PSI_T10 = 3e-3


# ------------------------------------------------------------------------------------------------ helpers
@contextlib.contextmanager
def environ(env: dict):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("bg_general_3d")

    def run(doc: dict, ranks: int = RANKS, env: dict | None = None):
        key = (json.dumps(doc, sort_keys=True), ranks, json.dumps(env or {}, sort_keys=True))
        if key not in _SOLVED:
            with environ(env or {}):
                _SOLVED[key] = axmp.Design(copy.deepcopy(doc)).solve(root / f"{doc['name']}_{len(_SOLVED)}", verbose=0,
                                                                     mpi_ranks=ranks)
        return _SOLVED[key]

    return run


def psi(res) -> float:
    return float(res.coupling["Psi_SI_H_T_m2"])


def exterior(res) -> dict:
    return res.data["checks"]["Psi_exterior"]


def codes(res) -> list:
    return [f.get("code") for f in res.data.get("findings", [])]


def B_at(res, pts) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    s = res.sample(pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist())
    return np.array([s["Bx"], s["By"], s["Bz"]]).T


def assert_numbers_close(x, y, rtol: float, path: str = "") -> None:
    """Every number of two JSON values equal to rtol (relative to the largest magnitude of its list or object)."""
    if isinstance(x, dict):
        assert set(x) == set(y), path
        nums = [abs(v) for v in x.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        for k in x:
            if isinstance(x[k], (int, float)) and not isinstance(x[k], bool):
                assert abs(x[k] - y[k]) <= rtol * max(nums + [1e-300]), (path + "/" + k, x[k], y[k])
            else:
                assert_numbers_close(x[k], y[k], rtol, path + "/" + k)
    elif isinstance(x, list):
        assert len(x) == len(y), path
        nums = [abs(v) for v in x if isinstance(v, (int, float)) and not isinstance(v, bool)]
        for i, (u, w) in enumerate(zip(x, y)):
            if isinstance(u, (int, float)) and not isinstance(u, bool):
                assert abs(u - w) <= rtol * max(nums + [1e-300]), (f"{path}/{i}", u, w)
            else:
                assert_numbers_close(u, w, rtol, f"{path}/{i}")
    else:
        assert x == y, path


def strength(res, tol: float, what: str) -> float:
    """The strength rule: the exterior term is at least 5 % of Psi and 30 times the tolerance."""
    f = float(exterior(res)["fraction"])
    print(f"{what}: exterior fraction {f:.4f}, tolerance {tol:.2e}")
    assert abs(f) >= 0.05 and abs(f) >= 30 * tol, (what, f, tol)
    return f


def ring_points(center, axis, n: int = 8, radius: float = C.RING_B, offset: float = 2.5 * C.RING_W):
    """Points in air beside the pickup ring (outside its cross-section), in its frame: on circles of radius b +- offset
    in its plane and at height +-offset."""
    e1, e2, e3 = ref.frame(axis)
    c = np.asarray(center, float)
    out = []
    for k in range(n):
        p = 2 * math.pi * (k + 0.37) / n
        u = math.cos(p) * e1 + math.sin(p) * e2
        out += [c + (radius + offset) * u, c + (radius - offset) * u, c + radius * u + offset * e3,
                c + radius * u - offset * e3]
    return np.array(out)


def ring_interior_points(center, axis, n: int = 8):
    """Points inside the ring's superconducting cross-section (half-way to its surface)."""
    e1, e2, e3 = ref.frame(axis)
    c = np.asarray(center, float)
    return np.array([c + C.RING_B * (math.cos(2 * math.pi * (k + 0.2) / n) * e1 + math.sin(2 * math.pi * (k + 0.2) / n) * e2)
                     + 0.4 * C.RING_W * (e3 if k % 2 else -e3) for k in range(n)])


# ======================================================================================== T3 (results byte-equal)
_VOLATILE = ("seconds", "hostname", "pid", "timestamp")


def comparable(res) -> dict:
    """results.json without the echoed document, paths and timings (the G0 masks: tests/g0/g0.py `maskable`)."""
    import g0
    doc = json.loads((Path(res.workdir) / "results.json").read_text()) if hasattr(res, "workdir") else copy.deepcopy(res.data)
    for k in ("design", "input", "name", "source"):
        doc.pop(k, None)
    out = {}
    for ptr, val in g0.leaves(doc):
        if g0.maskable(ptr) or ptr.endswith("/file") or "/mesh/info/" in ptr:
            continue
        out[ptr] = val
    return out


def ring3d_small(bg: dict) -> dict:
    return C.pickup_design("t3", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], bg,
                           mesh={"order": 1, "size": 0.1, "surface_size": 0.015})


@pytest.mark.parametrize("variant", [
    {"type": "uniform", "B": [0.0, 0.0, 0.37]},
    {"type": "uniform", "Bz": 0.37, "center": [0.0, 0.0, 0.7]},
    {"type": "uniform", "Bz": 0.37, "axis": [0.0, 0.0, 2.0], "psi": True},
])
def test_default_path_spellings_give_byte_equal_results(solve, variant):
    """T3: a spelling whose A_bg is the legacy potential runs the legacy code: every result equal (bits)."""
    a = solve(ring3d_small({"type": "uniform", "Bz": 0.37}), ranks=1)
    b = solve(ring3d_small(variant), ranks=1)
    ca, cb = comparable(a), comparable(b)
    assert set(ca) == set(cb), sorted(set(ca) ^ set(cb))[:10]
    diff = [p for p in ca if ca[p] != cb[p]]
    assert not diff, diff[:10]
    assert "background" not in a.data.get("static", {}), "no static.background for the default path"


# ======================================================================================== T5 (rigid motion)
@slow
@pytest.mark.parametrize("kind", ["uniform", "grid", "loop"])
def test_rigid_motion_of_design_and_magnet(solve, kind):
    """T5: D1 = D0 moved by x -> Q x + s (design and magnet together); the domain sphere stays at the origin, so the
    magnet's axis misses its centre by about 0.165 m in D1 (the exterior term about 1/3 of Psi) and passes through it
    in D0 (no exterior term). Psi, L_p, the static energy and the fields at corresponding points are equal, and the
    ring's force and torque rotate."""
    d0, d1 = solve(C.t5_d0(kind)), solve(C.t5_d1(kind))
    p0, p1 = psi(d0), psi(d1)
    print(kind, "Psi D0", p0, "D1", p1, "rel", p1 / p0 - 1)
    strength(d1, PSI_MESH, f"T5 {kind} D1")
    assert p1 == pytest.approx(p0, rel=PSI_MESH)
    assert d1.data["pickup"]["L_p_H"] == pytest.approx(d0.data["pickup"]["L_p_H"], rel=PSI_MESH)
    # D0: the axis passes through the centre: no exterior term (default path) or zero
    if "Psi_exterior" in d0.data["checks"]:
        assert abs(exterior(d0)["fraction"]) < 1e-9
    # fields at corresponding points beside the ring: B1(Q x + s) = Q B0(x)
    s = C.t5_shift()
    X0 = ring_points(C.P0, C.N0)
    B0 = B_at(d0, X0)
    B1 = B_at(d1, X0 @ C.Q5.T + s)
    scale = np.max(np.linalg.norm(B0, axis=1))
    dB = np.linalg.norm(B1 - B0 @ C.Q5.T, axis=1)
    print(kind, "fields D1 against D0: max", np.max(dB) / scale, "median", np.median(dB) / scale)
    assert np.max(dB) <= B_MESH * scale and np.median(dB) <= B_MESH_MEDIAN * scale
    # the static energy (here the interaction potential) is invariant, and the ring's force and torque rotate with the
    # design (the torque is about the origin: T1 = Q T0 + s x F1). The force is zero by symmetry for the uniform field
    # and small for the others, so both are compared on the scale of the magnetic pressure on the ring,
    # F_s = max|B|^2 / (2 mu0) x its surface 16 pi w b (torque: F_s b). Measured (MESH): energy 6.1e-4, 6.0e-4,
    # 1.0e-3 (uniform, grid, loop); |F1 - Q F0| / F_s 1.1e-4, 1.1e-4, 9.9e-5; the torque's 2.0e-4, 2.0e-4, 1.8e-4 of
    # F_s b; ceilings ten times the largest. (`sample` returns 0 inside a
    # superconductor, so a field there is not compared; an unrotated A is caught by Psi and the C++ test.)
    e0, e1 = d0.data["static"]["energy_J"], d1.data["static"]["energy_J"]
    f0, f1 = d0.data["forces"]["superconductors"]["ring"], d1.data["forces"]["superconductors"]["ring"]
    F0, F1 = np.asarray(f0["F_N"]), np.asarray(f1["F_N"])
    T0, T1 = np.asarray(f0["torque_Nm"]), np.asarray(f1["torque_Nm"])
    Fs = scale ** 2 / (2 * MU0) * 16 * math.pi * C.RING_W * C.RING_B
    dF = np.linalg.norm(F1 - C.Q5 @ F0) / Fs
    dT = np.linalg.norm(T1 - C.Q5 @ T0 - np.cross(s, F1)) / (Fs * C.RING_B)
    print(kind, "energy D0", e0, "D1", e1, "rel", e1 / e0 - 1, "force", dF, "torque", dT, "of the pressure scale")
    assert e1 == pytest.approx(e0, rel=PSI_MESH)
    assert dF <= 1.2e-3 and dT <= 2e-3


@slow
def test_rigid_motion_on_the_default_path_is_measured_on_two_meshes(solve):
    """The reference uncertainty of T5: D0 (uniform; the default path) on MESH and on half the sizes."""
    fine = dict(C.MESH, size=C.MESH["size"] / 2, surface_size=C.MESH["surface_size"] / 2)
    a, b = solve(C.t5_d0("uniform")), solve(C.t5_d0("uniform", mesh=fine))
    print("D0 uniform Psi", psi(a), "fine", psi(b), "rel", psi(a) / psi(b) - 1)
    assert psi(a) == pytest.approx(psi(b), rel=PSI_MESH / 3)


# ======================================================================================== T6, T7 (ii), T10
@slow
def test_analytic_loop_against_a_meshed_winding(solve):
    """T6: the tilted, off-axis loop as a background against the same loop meshed as a thin winding (no background:
    Psi is the all-space integral of A_lab . B_pick, which contains the exterior term with all degrees). The winding's
    cross-section changes its field by O((w/a)^2) = 2e-3 at w/a = 0.04."""
    an, me = solve(C.t6_analytic()), solve(C.t6_meshed())
    pa, pm = psi(an), psi(me)
    print("T6 Psi analytic", pa, "meshed", pm, "rel", pa / pm - 1)
    strength(an, PSI_MESH, "T6")
    ext = exterior(an)
    by = np.asarray(ext["by_degree"], float)   # by_degree[i]: the part of degree i + 1
    assert abs(np.sum(by[1:])) / abs(pa) >= 0.05, by   # degrees >= 2 matter (filament: 0.12 of Psi)
    assert pa == pytest.approx(pm, rel=PSI_MESH)
    X = ring_points(C.T6_RING_CENTER, C.T6_RING_AXIS)
    Ba, Bm = B_at(an, X), B_at(me, X)
    dB = np.linalg.norm(Ba - Bm, axis=1) / np.max(np.linalg.norm(Bm, axis=1))
    print("T6 fields beside the ring: max", np.max(dB), "median", np.median(dB))
    assert np.max(dB) <= B_MESH and np.median(dB) <= B_MESH_MEDIAN
    for k in ("L", "tail", "quadrature", "form"):
        assert k in ext, k
    assert ext["tail"] <= 1e-6 and ext["quadrature"] <= 1e-5, ext
    # T7 (ii): the filamentary reference (flux of the loop's free-space A through the ring's disc)
    t = C.t6_filament_reference()
    print("T7(ii) filament", t["total"], "engine", pa)
    assert abs(pa) == pytest.approx(abs(t["total"]), rel=PSI_FILAMENT)


@slow
def test_domain_radius(solve):
    """T10: Psi of T6's background design at three domain radii, the source outside the sphere at the first two and
    inside it at the third (wire >= 0.1 R1 from the sphere each time): the exterior term changes (and must), Psi does
    not. A source outside every sphere gives the same E at every radius (the ball's integral is radius-independent
    then), so only the third radius tests E by this route; the meshed winding (T6) tests it absolutely."""
    res = [solve(C.t6_analytic(R)) for R in C.R1_T10]
    me = solve(C.t6_meshed())
    ps = [psi(r) for r in res]
    Es = [exterior(r)["value_SI_H_T_m2"] for r in res]
    by = np.asarray(exterior(res[0])["by_degree"], float)
    print("T10 Psi", ps, "E", Es, "meshed", psi(me), "degrees >= 2 at the first radius", np.sum(by[1:]) / ps[0])
    # T10's own tolerance: the strength rule (30 times the tolerance) cannot hold at PSI_MESH for the degrees >= 2,
    # which carry 0.12 of Psi here (filament). Measured against the meshed winding: 1.23e-3 and 1.16e-3 at 0.28 and
    # 0.31 m (the analytic design's mesh: at half the sizes it agrees to 2.5e-5); PSI_T10 = 2.4 times the largest
    for p in ps:
        assert p == pytest.approx(psi(me), rel=PSI_T10)
    assert abs(Es[2] - Es[0]) >= 30 * PSI_T10 * abs(ps[0]), Es   # the radii differ in E
    assert abs(np.sum(by[1:])) >= 30 * PSI_T10 * abs(ps[0]), by   # degrees >= 2 above the tolerance


# ======================================================================================== T7 (i)
@slow
def test_uniform_field_with_the_magnet_axis_off_the_pickup(solve):
    """T7 (i): the ring at the domain centre in -B0 e_x whose magnet axis passes at d = 0.15 m (through (0, -d, 0)).
    Psi = mu0 m . k, k = B x (c - p)/2 the constant part of A (the local part vanishes by symmetry); E = Psi/3. The
    same physics with the axis through the centre is T5's D0 (the default path, no exterior term)."""
    r = solve(C.t7_uniform())
    d0 = solve(C.t5_d0("uniform"))
    p = psi(r)
    ext = exterior(r)
    print("T7(i) Psi", p, "D0", psi(d0), "fraction", ext["fraction"], "moment", ext["pickup_moment_A_m2_per_A"])
    strength(r, PSI_MESH, "T7(i)")
    assert ext["fraction"] == pytest.approx(1 / 3, abs=PSI_IDENTITY)
    assert p == pytest.approx(psi(d0), rel=PSI_MESH)
    # the identity with the reported moment (an independent use of it): |Psi| = mu0 |m . k|
    s = C.t5_shift(C.Q_T7, [0.0, 0.0, 0.0])
    k = 0.5 * np.cross(C.B0 * (C.Q_T7 @ np.array([0.0, 0.0, 1.0])), -s)
    m = np.asarray(ext["pickup_moment_A_m2_per_A"], float)
    assert abs(p) == pytest.approx(MU0 * abs(m @ k), rel=PSI_IDENTITY)
    # the moment of the slit ring: pi b^2 along its axis (z), to the ring's finite section (0.954 measured: PSI_FILAMENT)
    assert np.linalg.norm(m) == pytest.approx(math.pi * C.RING_B ** 2, rel=PSI_FILAMENT)
    assert abs(m[2]) / np.linalg.norm(m) > 0.999
    # the filament
    assert abs(p) == pytest.approx(abs(C.t7_uniform_reference()["total"]), rel=PSI_FILAMENT)
    # the reported form
    assert "exterior" in r.data["checks"]["Psi_reported_form"], r.data["checks"]["Psi_reported_form"]
    # this design's automatic orientation flips (the raw reciprocal integral is negative): E must be added before
    assert r.data["checks"]["Psi_A_lab_dot_B_pick"] < 0 and p > 0


@slow
def test_psi_false_term_stays_out_of_psi(solve):
    """T11 (psi: false): a second uniform term with its magnet's axis off the ring, excluded from Psi: the static
    problem sees it (the ring screens the sum), Psi equals T7 (i)'s (the screening of a uniform transverse field by
    the ring couples to the readout by zero, by symmetry), the warning names the term. If it entered the exterior term
    alone, Psi would change by a third of mu0 m . k2 = 44 % of T7's."""
    base = C.t7_uniform()
    d = copy.deepcopy(base)
    excluded = {"type": "uniform", "B": [0.5, 0.0, 0.0], "center": [0.0, 0.2, 0.0], "psi": False}
    d["background"] = {"type": "sum", "terms": [copy.deepcopy(base["background"]), excluded]}
    d["name"] = "t11_psi_false"
    r, b = solve(d), solve(base)
    print("psi:false Psi", psi(r), "T7", psi(b))
    assert psi(r) == pytest.approx(psi(b), rel=PSI_IDENTITY)
    assert "background.psi_term_excluded" in codes(r) or any("psi_term_excluded" in w for w in r.data["warnings"])
    terms = r.data["static"]["background"]["terms"]
    assert terms[1]["psi"] is False and terms[0].get("psi", True) is True
    # the excluded field acts on the static problem: the field beside the ring differs
    X = ring_points([0, 0, 0], [0, 0, 1])
    assert np.max(np.linalg.norm(B_at(r, X) - B_at(b, X), axis=1)) > 0.2


# ======================================================================================== T8 (grid_A)
def t8_design(bg: dict, body: bool = True) -> dict:
    regions = [{"name": "ball", "material": "superconductor", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.08}}}]
    if not body:
        regions = [{"name": "probe", "material": "vacuum", "solid": {"sphere": {"center": [0.0, 0.0, 0.0], "radius": 0.08}}}]
    return {"schema": "axionmultiphysics.design/1", "name": "t8", "symmetry": "3d", "regions": regions,
            "mesh": {**C.MESH, "domain_radius": C.R1}, "background": copy.deepcopy(bg)}


T8_LOOP = C.loop_block(C.LOOP_D0)
T8_H = (C.R1 / 4, C.R1 / 8, C.R1 / 16)


def t8_grid(h: float) -> dict:
    lp = ref.Loop(C.LOOP_D0["center"], C.LOOP_D0["axis"], C.LOOP_D0["radius"], C.LOOP_D0["ampere_turns"])
    return C.grid_A_of(lambda P: lp.field_textbook(P)[1], C.R1 + 0.03, h, gauge="free_space")


T8_PROBES = np.array([[r * math.sin(t) * math.cos(p), r * math.sin(t) * math.sin(p), r * math.cos(t)]
                      for r in (0.12, 0.18, 0.24) for t in (0.4, 1.3, 2.2) for p in (0.3, 2.4, 4.5)])


@slow
def test_grid_A_evaluates_the_specified_interpolant(solve):
    """T8: with no material the probes are the background itself: the engine's grid_A field is the curl of the C1
    tricubic interpolant of design 3.5 (reference: ref.GridA, written from the design text) to round-off, and it is
    zero outside the box."""
    blk = t8_grid(T8_H[0])
    r = solve(t8_design(blk, body=False))
    g = ref.GridA(blk["x"], blk["y"], blk["z"], blk["Ax"], blk["Ay"], blk["Az"])
    want = g.eval(T8_PROBES)[1]
    got = B_at(r, T8_PROBES)
    err = np.max(np.linalg.norm(got - want, axis=1)) / np.max(np.linalg.norm(want, axis=1))
    print("grid_A probes against the reference interpolant", err)
    assert err <= 1e-10
    # design 2 and 7: the size is written to the results (24 bytes per node), with the kinds
    sb = r.data["static"]["background"]
    assert sb["memory_bytes"] == 24 * len(blk["x"]) * len(blk["y"]) * len(blk["z"]), sb.get("memory_bytes")
    assert sb["axisymmetric_about_z"] is False


@slow
def test_grid_A_converges_to_the_loop_with_rate_three(solve):
    """T8: grid_A sampled from the loop's free-space A on uniform grids h = R1/4, R1/8, R1/16, around a
    superconducting ball, against the loop kind on the same mesh: the probe difference falls as h^3 (rate within 0.3
    of 3 between the two finest; the mesh's error cancels in the difference). (A field inside the superconductor is
    not compared: `sample` returns 0 there by construction. B read from a second grid instead of the curl of A is
    caught by the C++ test and by test_grid_A_evaluates_the_specified_interpolant.)"""
    lp = solve(t8_design(T8_LOOP))
    Bl = B_at(lp, T8_PROBES)
    scale = np.max(np.linalg.norm(Bl, axis=1))
    errs = []
    for h in T8_H:
        r = solve(t8_design(t8_grid(h)))
        errs.append(np.max(np.linalg.norm(B_at(r, T8_PROBES) - Bl, axis=1)) / scale)
        print("h", h, "probe error", errs[-1])
    rate = math.log2(errs[1] / errs[2])
    print("T8 errors", errs, "rate", rate)
    assert abs(rate - 3.0) <= 0.3


# ======================================================================================== T9 (gradients)
@slow
def test_gauge_change_inside_the_sphere_changes_nothing(solve):
    """T9 (i): A + grad chi, chi a bump supported inside the domain sphere: Psi unchanged. Only Psi is asserted. The
    bump chi = (1 - q)^4 is C^2 and its gradient is as large as A itself, so the interpolant of grad chi is a gradient
    only to O(h^2) in its curl: measured, the grid_A of grad chi alone has |B| up to 0.65, 0.12, 0.027, 0.0064 of the base
    field at h = 75, 37.5, 18.75, 9.4 mm, and the solve's field changed by 0.105 (h = 37.5 mm) on two meshes. That is the
    discretization of the input (a grid_A's field is the curl of the interpolant of A, gauge part included), not of the
    form; Psi moves by 1.1e-3 (A is interpolated to higher order than its curl)."""
    a, b = solve(C.t9_design("base")), solve(C.t9_design("bump"))
    print("T9(i) Psi", psi(a), psi(b))
    strength(a, PSI_IDENTITY, "T9 base")
    assert psi(b) == pytest.approx(psi(a), rel=PSI_IDENTITY)


@slow
@pytest.mark.parametrize("variant", ["linear", "quadratic"])
def test_gradient_not_vanishing_at_infinity_is_a_change_of_magnet(solve, variant):
    """T9 (ii): A + c (chi = c . x) and A + grad of a harmonic quadratic: the interpolant reproduces both gradients
    exactly, so fields and forces are unchanged to solver tolerance; Psi changes by the flux of grad chi through the
    pickup: mu0 m . c with m the reported total moment (an independent use of it), and, for the quadratic, the
    filamentary flux of grad chi (T7's reference)."""
    a, b = solve(C.t9_design("base")), solve(C.t9_design(variant))
    X = ring_points(C.T9_RING_CENTER, C.T9_RING_AXIS)
    Ba = B_at(a, X)
    # A constant (linear chi) leaves the fields unchanged to round-off: measured 1.3e-10 (MESH), 2.4e-10 (half the
    # sizes). The gradient of the quadratic chi is reproduced exactly by the interpolant (its grid_A alone gives 1.4e-15
    # of the field at these points), but the superconductor's offset -Pi(grad chi) is not a discrete gradient on curved
    # order-2 elements (the covariant map does not contain linear fields): measured 4.8e-4 on MESH and 1.5e-4 at half
    # the sizes, a geometric discretization error that converges. Tolerances: 1e-8 for the constant, 10 times the
    # measured 4.8e-4 for the quadratic, for the fields and the superconductors' forces alike
    tol = 1e-8 if variant == "linear" else 5e-3
    dB = np.max(np.linalg.norm(B_at(b, X) - Ba, axis=1)) / np.max(np.linalg.norm(Ba, axis=1))
    print("T9(ii)", variant, "field change", dB)
    assert dB <= tol
    assert_numbers_close(a.data["forces"]["superconductors"], b.data["forces"]["superconductors"], tol)
    # orientation: both designs report Psi with their own automatic sign; compare raw (signed) changes
    sa = 1.0 if a.data["checks"]["Psi_A_lab_dot_B_pick"] * psi(a) > 0 else -1.0
    sb = 1.0 if b.data["checks"]["Psi_A_lab_dot_B_pick"] * psi(b) > 0 else -1.0
    dpsi = sb * psi(b) - sa * psi(a)
    exp = C.t9_expected_changes()[variant]
    print("T9(ii)", variant, "dPsi", dpsi, "filament", exp)
    if variant == "linear":
        m = np.asarray(exterior(a)["pickup_moment_A_m2_per_A"], float) * sa
        assert dpsi == pytest.approx(MU0 * float(m @ C.T9_C), rel=PSI_IDENTITY)
    assert dpsi == pytest.approx(exp, rel=PSI_FILAMENT)


@slow
def test_shielded_readout_has_no_exterior_dependence(solve):
    """T9 (iii): the ring inside a closed superconducting shell: B_pick . n = 0 on its inner surface, so the total
    moment and E vanish (to the mesh's tolerance) and A + c leaves Psi unchanged; unshielded, A + c changes Psi by
    mu0 m . c (the previous test)."""
    a, b = solve(C.shielded(C.t9_design("base"))), solve(C.shielded(C.t9_design("linear")))
    m = np.asarray(exterior(a)["pickup_moment_A_m2_per_A"], float) if "Psi_exterior" in a.data["checks"] else np.zeros(3)
    unshielded = MU0 * math.pi * C.RING_B ** 2 * np.linalg.norm(C.T9_C)
    print("shielded moment", m, "Psi", psi(a), psi(b))
    assert np.linalg.norm(m) <= 1e-3 * math.pi * C.RING_B ** 2
    assert abs(psi(b) - psi(a)) <= 1e-3 * unshielded


@slow
def test_series_truncation_is_reported(solve):
    """5.3 step 6 (T11: background.psi_exterior_truncated): the ring at 0.19 m from the centre (it reaches 0.28 m) and a
    small loop whose wire passes 0.335 m from it (0.12 R1 outside S): the series falls as (a/d)^l with a/d = 0.83,
    and the filamentary model leaves |E_24 - E_22| = 5.2e-5 of Psi, five times the warning's 1e-5. The hint is the one
    for a source outside S (the domain radius does not help)."""
    d = C.pickup_design("t11_truncated", [0.19, 0.0, 0.0], [0.0, 0.0, 1.0],
                        {"type": "loop", "center": [0.385, 0.0, 0.0], "axis": [0.0, 0.3, 1.0], "radius": 0.05,
                         "ampere_turns": 1.0e4})
    r = solve(d)
    f = [x for x in r.data.get("findings", []) if x.get("code") == "background.psi_exterior_truncated"]
    assert f, codes(r)
    det = f[0]["details"]
    assert det["L"] == 24 and max(det["tail"], det["quadrature"]) > 1e-5, det
    assert "domain radius does not help" in (f[0].get("hint", "") + f[0].get("error", "")), f[0]
    assert len(det["by_degree"]) == 24


# ======================================================================================== T11 (at solve start)
@slow
def test_source_in_magnetic_material_is_refused(solve):
    """A loop wire through a magnetic region: background.source_in_material (region, distance, term)."""
    d = C.pickup_design("t11_wire_in_iron", [0, 0, 0], [0, 0, 1],
                        {"type": "loop", "center": [0.0, 0.0, 0.18], "axis": [0.0, 0.0, 1.0], "radius": 0.2,
                         "ampere_turns": 1.0e4})
    d["materials"] = {"mu50": {"kind": "linear", "mu_r": 50.0}}
    d["regions"].append({"name": "block", "material": "mu50", "solid": {"box": {"min": [0.17, -0.03, 0.15],
                                                                                 "max": [0.23, 0.03, 0.21]}}})
    # the block's far corner is 0.313 m from the centre: a domain of 0.4 m contains it (at 0.3 m the mesher refuses
    # the design, "region 'block' extends into the infinity shell"); the wire stays 0.13 m inside the sphere
    d["mesh"]["domain_radius"] = 0.4
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        solve(d)
    assert e.value.code == "background.source_in_material", (e.value.code, str(e.value))
    assert e.value.details["region"] == "block" and e.value.details["distance_m"] >= 0


# ======================================================================================== T12 (D14, indicators)
KNEE = {"kind": "iron", "bh": "knee", "mu_r": 1000.0, "B_sat": 2.0}


def t12_design(bg: dict, material: dict, box=((0.05, -0.05, -0.05), (0.15, 0.05, 0.05))) -> dict:
    return {"schema": "axionmultiphysics.design/1", "name": "t12", "symmetry": "3d",
            "materials": {"fe": copy.deepcopy(material)},
            "regions": [{"name": "iron", "material": "fe", "solid": {"box": {"min": list(box[0]), "max": list(box[1])}}},
                        {"name": "bore", "material": "vacuum", "solid": {"sphere": {"center": [-0.12, 0.0, 0.0],
                                                                                    "radius": 0.04}}}],
            "mesh": {"order": 1, "size": 0.05, "surface_size": 0.012, "domain_radius": 0.35},
            "background": copy.deepcopy(bg)}


def uniform_A(P, B=(0.0, 0.0, 0.2)):
    return 0.5 * np.cross(np.asarray(B, float), np.atleast_2d(P))


@slow
@pytest.mark.parametrize("law", ["knee", "linear"])
def test_grid_A_box_edge_in_magnetic_material(solve, law):
    """T12 / D14: the grid_A box ends inside the iron block (x = 0.1 m): refused with a nonlinear law
    (background.grid_edge_in_magnetic_region; the tangential field at the cut from inside is the grid's 0.2 T), a
    finding with a linear one."""
    blk = C.grid_A_of(uniform_A, 0.1, 0.025)   # box [-0.1, 0.1]^3, cut at x = 0.1 through the block
    blk["psi"] = False
    mat = KNEE if law == "knee" else {"kind": "linear", "mu_r": 100.0}
    d = t12_design(blk, mat)
    if law == "knee":
        with pytest.raises(axmp.AxionMultiPhysicsError) as e:
            solve(d)
        assert e.value.code == "background.grid_edge_in_magnetic_region", (e.value.code, str(e.value))
        reg = {r["region"]: r for r in e.value.details["regions"]}
        assert reg["iron"]["tangential_B_T"] == pytest.approx(0.2, rel=1e-6)
    else:
        r = solve(d)
        assert "background.grid_edge_in_magnetic_region" in codes(r)


@slow
def test_placed_grid_edge_is_decided_in_its_frame(solve):
    """T12 (plant: edge_distance of a placed grid in design coordinates): a placed grid about the x axis whose cut
    r' = 0.6 m (in its frame) is far from the iron, while hypot(x, y) and z of the iron are outside the table in the
    design's coordinates: accepted (no grid_edge finding); the same table about z: the cut z = 0.45 m does not reach
    the block either, so the designs differ only in the frame."""
    g = C.coil_rz_grid()
    g.update(center=[0.0, 0.0, 0.0], axis=[1.0, 0.0, 0.0])   # z' along x: |x| <= 0.45, r' = hypot(y, z) <= 0.6
    g["psi"] = False
    box = ((0.30, -0.05, 0.50), (0.40, 0.05, 0.56))          # inside in the frame (x 0.3-0.4, r' <= 0.56)
    d = t12_design(g, KNEE, box)
    d["mesh"]["domain_radius"] = 0.75
    r = solve(d)
    assert "background.grid_edge_in_magnetic_region" not in codes(r)
    assert "background.magnetic_region_outside_grid" not in codes(r)


@slow
def test_planted_curl_in_the_iron_is_found_and_fitted(solve):
    """T12: a grid_A whose curl B = mu0 J0 e_x is planted everywhere (A = A_uniform + mu0 J0/4 (y^2 + z^2) e_x, a
    quadratic the interpolant reproduces exactly): background.not_curl_free fires for the iron and the fitted current
    density matches J0 along x (20 %). A fit by azimuthal moments about z cannot give a vector along x."""
    J0 = 2.0e6   # A/m^2: mu0 J0 t ~ 0.25 T over the 0.1 m block, against 0.2 T in the bore

    def A(P):
        P = np.atleast_2d(P)
        out = uniform_A(P)
        out[:, 0] += -MU0 * J0 / 4 * (P[:, 1] ** 2 + P[:, 2] ** 2)
        return out

    blk = C.grid_A_of(A, 0.3, 0.05)
    blk["psi"] = False
    r = solve(t12_design(blk, KNEE))
    assert "background.not_curl_free" in codes(r)
    reg = {v["region"]: v for v in r.data["static"]["background_checks"]["not_curl_free"]["regions"]}
    J = reg["iron"]
    assert J["current_density_A_per_m2"] == pytest.approx(J0, rel=0.2)
    vec = np.asarray(J["current_density_vector_A_per_m2"], float)
    assert abs(vec[0]) / np.linalg.norm(vec) > 0.9 and np.linalg.norm(vec) == pytest.approx(J0, rel=0.2)


# ======================================================================================== T13 (domain centre)
@slow
def test_domain_centre_off_the_axis(solve, tmp_path_factory):
    """T13 (result 3 of the design; the declared change): D0 (uniform, default path) meshed with the domain sphere
    centred at c = (0.05, 0.15, 0.04), off the z axis and off the origin. The physics is D0's; without the exterior
    term the reported Psi is 2/3 of it (A = A_c + k, k = B0 e_z x c / 2: the ball holds two thirds of mu0 m . k).
    The automatic orientation flips this design (raw integral negative)."""
    import g0
    wrapper = C.mesher_wrapper(tmp_path_factory.mktemp("mesher"), g0.mesher_exe(), C.T13_CENTER)
    d = C.t5_d0("uniform")
    d["name"] = "t13_centre_off_axis"
    r = solve(d, env={"AXMP_MESHER": str(wrapper)})
    ref0 = solve(C.t5_d0("uniform"))
    print("T13 Psi", psi(r), "generated-mesh reference", psi(ref0), "ratio", psi(r) / psi(ref0),
          "(2/3 without the exterior term)")
    info_c = r.data["mesh"]["info"]["domain_center"]
    assert np.allclose(info_c, C.T13_CENTER), info_c   # the wrapper did centre the sphere there
    strength(r, PSI_MESH, "T13")
    assert exterior(r)["fraction"] == pytest.approx(C.t13_parts()["fraction"], abs=PSI_MESH)
    assert psi(r) == pytest.approx(psi(ref0), rel=PSI_MESH)
    assert r.data["checks"]["Psi_A_lab_dot_B_pick"] < 0 < psi(r)


# ======================================================================================== T14 (ranks)
@slow
@pytest.mark.skipif(not MPI, reason="rank independence: AXMP_MPI=1")
def test_rank_independence(solve):
    """T14: T7 (i) and T8's grid_A design on 1 and 4 ranks: Psi, the exterior term and the fields agree to the
    solver's tolerance (the moments are reduced over ranks; grid_A is read on every rank)."""
    for doc in (C.t7_uniform(), t8_design(t8_grid(T8_H[1]))):
        a, b = solve(doc, ranks=1), solve(doc, ranks=4)
        if "pickup" in doc:
            assert psi(b) == pytest.approx(psi(a), rel=1e-7)
            assert exterior(b)["value_SI_H_T_m2"] == pytest.approx(exterior(a)["value_SI_H_T_m2"], rel=1e-7)
        X = T8_PROBES
        Ba, Bb = B_at(a, X), B_at(b, X)
        assert np.max(np.linalg.norm(Bb - Ba, axis=1)) <= 1e-7 * np.max(np.linalg.norm(Ba, axis=1))


@slow
@pytest.mark.skipif(not MPI, reason="the moment pass across ranks: AXMP_MPI=1")
def test_moments_on_faces_shared_between_ranks(solve):
    """The surface moments of the exterior term are summed over the faces between the mapped shell and the elements
    inside it; a face whose two elements sit on different ranks is counted once, by the rank of its inner element. On
    T7 (i)'s mesh METIS keeps the interface inside ranks at 2 and 4 ranks; at 8 ranks one of its 1976 interface faces
    is shared (measured; E on 1 and 8 ranks 6.0222121965e-10 and 6.0222121964e-10, 1.9e-11 apart). Against 1 rank:
    the same faces, at least one shared, and E to 1e-7."""
    doc = C.t7_uniform()
    a, b = solve(doc, ranks=1), solve(doc, ranks=8)
    ea, eb = exterior(a), exterior(b)
    print("faces 1 rank", ea["interface_faces"], ea["interface_faces_shared"], "8 ranks", eb["interface_faces"],
          eb["interface_faces_shared"], "E", ea["value_SI_H_T_m2"], eb["value_SI_H_T_m2"])
    assert ea["interface_faces_shared"] == 0
    assert eb["interface_faces"] == ea["interface_faces"] and eb["interface_faces_shared"] >= 1
    assert eb["value_SI_H_T_m2"] == pytest.approx(ea["value_SI_H_T_m2"], rel=1e-7)
    assert psi(b) == pytest.approx(psi(a), rel=1e-7)


# ======================================================================================== interaction potential
IP_AXIS = np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81])
IP_D = (0.116, 0.118, 0.120, 0.122, 0.124)   # the loop's centre along IP_AXIS from the sphere's centre (m)


def ip_design(d: float) -> dict:
    """A linear sphere (mu_r = 10, radius 0.05 m) at the origin in the field of a tilted loop (radius 0.10 m, 2e4 A)
    coaxial with it at distance d: the loop's wire 0.10 m or more from the sphere's surface."""
    return {"schema": "axionmultiphysics.design/1", "name": f"ip_loop_{d:g}", "symmetry": "3d",
            "materials": {"mu10": {"kind": "linear", "mu_r": 10.0}},
            "regions": [{"name": "ball", "solid": {"sphere": {"center": [0, 0, 0], "radius": 0.05}}, "material": "mu10"}],
            "mesh": {"order": 2, "size": 0.03, "surface_size": 0.005, "domain_radius": 0.3},
            "background": {"type": "loop", "center": [float(v) for v in d * IP_AXIS], "axis": [float(v) for v in IP_AXIS],
                           "radius": 0.10, "ampere_turns": 2.0e4}}


@slow
def test_interaction_potential_with_a_loop_background(solve):
    """The interaction potential with a general kind: a tilted loop moved along its axis past a linear sphere.
    Pi_c against its closed form -2 pi mu0 (mu_r - 1) sum l b_l^2 a^(2l+1) / (l mu_r + l + 1) (the loop's axial
    coefficients b_l, reference module), and the force on the sphere along the axis against dPi_c/dd (the loop moved by
    d; four-point difference of the engine's own Pi_c). Measured on this mesh: Pi_c -1.08e-4 at every distance and the
    force -1.4e-5 (the one-element layer of an isolated magnetic body; -6.95e-5 with the smooth layer); ceilings
    1.1e-3 and 7e-4."""
    res = [solve(ip_design(d)) for d in IP_D]
    Pi = np.array([r.data["static"]["interaction_potential_J"] for r in res])
    want = np.array([ref.interaction_potential_linear_sphere(
        0.05, 10.0, ref.applied_coefficients_loop(2.0e4, 0.10, d, 40)) for d in IP_D])
    print("Pi_c", Pi, "closed form", want, "rel", Pi / want - 1)
    assert np.max(np.abs(Pi / want - 1)) <= 1.1e-3
    h = IP_D[1] - IP_D[0]
    dPi = (-Pi[4] + 8 * Pi[3] - 8 * Pi[1] + Pi[0]) / (12 * h)
    F = float(np.dot(res[2].data["forces"]["magnetic_materials"]["ball"]["F_N"], IP_AXIS))
    print("F . n", F, "dPi_c/dd", dPi, "rel", F / dPi - 1)
    assert F == pytest.approx(dPi, rel=7e-4)


@slow
def test_wire_inside_the_force_layer_3d(solve):
    """A loop's wire inside a superconductor's force layer (3D): the elements within one diameter of the wire are
    obstacles of the layer (the volume form needs div T = 0 wherever the layer function is not zero). The
    superconducting sphere (radius 0.05 m, 2 mm surface elements, layer 0.0173 m) and a tilted loop coaxial with it
    (radius 0.05 m, 2e4 A, axis IP_AXIS) whose wire passes 0.015 m from the surface; the force along the axis against
    the multipole series (reference module). Measured 6.8e-5; ceiling 7e-4, and the force must be the volume form."""
    r = solve(C.wire_layer_design(0.015, axis=IP_AXIS, axisymmetric=False), ranks=RANKS)
    f = r.data["forces"]["superconductors"]["ball"]
    F = float(np.dot(f["F_N"], IP_AXIS))
    want = C.wire_layer_force(0.015)
    print("wire in the layer (3D): F . n", F, "series", want, "rel", F / want - 1, "method", f["method"], "layer",
          f.get("layer_thickness_m"), "elements", r.data["mesh"]["elements"])
    assert f["method"].startswith("volume"), f
    assert F == pytest.approx(want, rel=7e-4)


@slow
def test_force_on_a_sphere_and_a_split_sphere_next_to_a_dipole(solve):
    """A mu_r 10 sphere (radius 0.05 m, 4 mm elements) 0.03 m below a dipole just outside the domain sphere, on the
    default air (tests/_general_background_cases.py, dipole_sphere_design; its layer's elements stay below twice their
    distance to the dipole, so the volume form applies); the force against the multipole series. (i) The isolated
    sphere, the one-element layer: measured -4.75e-3, transverse 1.1e-3 of it. (ii) The same sphere split at its equator
    into two touching regions, a cluster whose total is the smooth layer around both: measured -1.76e-3, transverse
    1.25e-3. The background's own stress, left out of the integrand off the default path, changed (ii)
    from +3.7e-3 to -784 % before the layer's elements next to a dipole became obstacles; with that rule it makes no
    measurable difference here (-4.73e-3 and -1.73e-3 with it, measured out of tree), and the coarse-air test below guards the
    rule. Ceilings: 1e-2 along z (the indicator is 0.99, below the 3D threshold, where the docs give 1 %), 1e-2
    across."""
    want = C.dipole_sphere_force(0.03, 10.0)
    r = solve(C.dipole_sphere_design(0.03, 0.004, "mu10"), ranks=RANKS)
    f = r.data["forces"]["magnetic_materials"]["ball"]
    print("next to a dipole: F", f["F_N"], "series", want, "rel", f["F_N"][2] / want - 1, "method", f["method"])
    assert f["method"].startswith("volume"), f
    assert f["F_N"][2] == pytest.approx(want, rel=1e-2)
    assert math.hypot(f["F_N"][0], f["F_N"][1]) <= 1e-2 * abs(want)
    r = solve(C.dipole_split_sphere_design(0.03, 0.004), ranks=RANKS)
    (cl,) = r.data["forces"]["clusters"]
    print("next to a dipole, the split sphere: cluster F", cl["F_N"], "rel", cl["F_N"][2] / want - 1, "method",
          cl["method"])
    assert sorted(cl["bodies"]) == ["bottom", "top"] and cl["method"].startswith("volume"), cl
    assert cl["F_N"][2] == pytest.approx(want, rel=1e-2)
    assert math.hypot(cl["F_N"][0], cl["F_N"][1]) <= 1e-2 * abs(want)


@slow
def test_force_layer_with_coarse_air_next_to_a_dipole_falls_back(solve):
    """An air element with a vertex nearer to a dipole than half its own diameter is an obstacle of the force layer
    (the neighbourhood of a background dipole): the dipole's field changes by orders of magnitude across it, which the
    layer's quadrature does not integrate. A mu_r 10 sphere (4 mm elements) 0.04 m below the dipole, the air coarse
    (mesh.size 0.08: layer elements reach from the sphere to the domain sphere next to the dipole, largest diameter
    over distance to it 22.5): before the rule the volume form, -19.5 % with no finding; now the surface form, `touches`
    naming the dipole's neighbourhood, and a warning that says how to refine; measured -3.79e-2 (transverse 7.2e-2 of
    it; ceiling 5e-2 along z). The same with a vacuum sphere of radius 0.016 m and mesh_size 0.006 m in the gap
    (tests/_general_background_cases.py, gap_fill; largest diameter over distance 1.68): the volume form, measured
    -7.7e-3 (ceiling 1e-2)."""
    want = C.dipole_sphere_force(0.04, 10.0)
    r = solve(C.dipole_sphere_design(0.04, 0.004, "mu10", size=0.08), ranks=RANKS)
    f = r.data["forces"]["magnetic_materials"]["ball"]
    warn = [w for w in r.data.get("warnings", []) if "the neighbourhood of a background dipole" in w]
    print("coarse air next to a dipole: F", f["F_N"], "series", want, "rel", f["F_N"][2] / want - 1, "method",
          f["method"], "touches", f.get("touches"), "warnings", warn)
    assert f["method"].startswith("surface") and "the neighbourhood of a background dipole" in f.get("touches", ""), f
    assert len(warn) == 1 and "mesh.size" in warn[0] and "vacuum region" in warn[0], warn
    assert f["F_N"][2] == pytest.approx(want, rel=5e-2)
    r = solve(C.dipole_sphere_design(0.04, 0.004, "mu10", size=0.08, gap_fill=(0.016, 0.006)), ranks=RANKS)
    f = r.data["forces"]["magnetic_materials"]["ball"]
    print("the gap filled: F", f["F_N"], "rel", f["F_N"][2] / want - 1, "method", f["method"])
    assert f["method"].startswith("volume") and "touches" not in f, f
    assert not [w for w in r.data.get("warnings", []) if "dipole" in w]
    assert f["F_N"][2] == pytest.approx(want, rel=1e-2)


@slow
def test_superconductor_with_a_coarse_interior_is_not_refused(solve):
    """A superconductor sees the background through its surface only, so the refusal at two element diameters is taken
    over its surface elements: the sphere (radius 0.05 m, 6 mm surface elements) 0.024 m below the dipole was refused
    before for an interior element 16 mm across 0.0315 m from the dipole; now it solves, its value (1.76, measured)
    above the superconductors' threshold 1.5 is warned, and the force is within 1e-2 of the series (measured 1.5e-3;
    superconductors measured within 1.5e-3 up to that value)."""
    r = solve(C.dipole_sphere_design(0.024, 0.006, "superconductor"), ranks=RANKS)
    f = r.data["forces"]["superconductors"]["ball"]
    want = C.dipole_sphere_force(0.024, 0.0)
    (reg,) = r.data["static"]["background"]["source_resolution"]["regions"]
    print("coarse interior: F", f["F_N"][2], "series", want, "rel", f["F_N"][2] / want - 1, "resolution", reg)
    assert reg["region"] == "ball" and reg["threshold"] == 1.5 and reg["value"] > 1.5, reg
    assert [x["details"]["regions"] for x in C.near_findings(r)] == [[reg]]
    assert f["F_N"][2] == pytest.approx(want, rel=1e-2)


@pytest.mark.parametrize("pickup", [True, False])
def test_dipole_inside_an_automatic_domain_is_refused_before_the_solve_3d(tmp_path, pickup):
    """Without mesh.domain_radius the domain sphere is the mesher's (1.6 times the device's radius about its centre:
    0.1995 m for the pickup ring), so validate cannot decide: the solve refuses a dipole inside it before the solve,
    with or without a pickup. The dipole at 0.19 m is also within 0.1 R1 of the sphere, which the pickup flux refuses
    too; the dipole's refusal comes first (no change of the pickup would help it)."""
    d = C.pickup_design("dipole_auto_domain_3d", [0, 0, 0], [0, 0, 1],
                        {"type": "dipole", "center": [0.0, 0.0, 0.19], "moment_A_m2": [0.0, 0.0, 10.0]})
    d["mesh"].pop("domain_radius")
    if not pickup:
        d.pop("pickup")
    assert axmp.Design(copy.deepcopy(d)).validate()["ok"] is True
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        axmp.Design(d).solve(tmp_path / "auto", verbose=0)
    assert e.value.code == "background.dipole_in_domain", (e.value.code, str(e.value))
    det = e.value.details
    assert det["distance_m"] == pytest.approx(0.19) and det["distance_m"] < det["domain_radius_m"] < 0.21, det


# ======================================================================================== the helper's centre
@slow
def test_fields_and_forces_do_not_depend_on_the_helpers_centre(solve):
    """Line design 10.2: fields and forces are invariant under a change of the A_from_B_grid helper's centre (the
    two potentials differ by a gradient; each one's curl is the input B to the helper's reported curl error). The
    blocks carry psi: false (a B-only grid has no free-space potential)."""
    from axionmultiphysics import background as bgh
    lp = ref.Loop(C.LOOP_D0["center"], C.LOOP_D0["axis"], C.LOOP_D0["radius"], C.LOOP_D0["ampere_turns"])
    # rounded: np.arange puts the middle node at 2.8e-16, where the reference's textbook loop form has no digits of
    # B_rho left (it returned B_x = -0.0245 T on the axis, where B_x = 0), so the input B was not a vacuum field there
    xs = np.round(np.arange(-0.33, 0.3301, 0.0275), 12)
    Z, Y, X = np.meshgrid(xs, xs, xs, indexing="ij")
    B = lp.field_textbook(np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1))[0]
    outs = [bgh.A_from_B_grid(xs, xs, xs, B[:, 0], B[:, 1], B[:, 2], center=c) for c in (None, [0.1, -0.15, 0.05])]
    tol = 3 * max(o["checks"]["curl_error"] for o in outs)
    rs = [solve(t8_design(o["block"])) for o in outs]
    Ba, Bb = B_at(rs[0], T8_PROBES), B_at(rs[1], T8_PROBES)
    print("helper centres: probe difference", np.max(np.linalg.norm(Ba - Bb, axis=1)) / np.max(np.linalg.norm(Ba, axis=1)),
          "tolerance", tol)
    assert np.max(np.linalg.norm(Ba - Bb, axis=1)) <= tol * np.max(np.linalg.norm(Ba, axis=1))
    # forces: each vector relative to the body's |F|. The torque of the ball in a field axisymmetric about an axis
    # through its centre is zero, and its computed value is the mesh's noise (measured -4.2e-5 and +4.1e-5 N m for the
    # two centres, which a comparison relative to the torque itself refused): it is compared on the scale |F| R.
    # Measured: |F| 86.6 N, the forces 2.8e-6 of |F| apart, the torques 1.3e-5 of |F| R
    fa, fb = rs[0].data["forces"]["superconductors"], rs[1].data["forces"]["superconductors"]
    assert set(fa) == set(fb)
    for body in fa:
        F = np.linalg.norm(fa[body]["F_N"])
        dF = np.linalg.norm(np.subtract(fb[body]["F_N"], fa[body]["F_N"]))
        dT = np.linalg.norm(np.subtract(fb[body]["torque_Nm"], fa[body]["torque_Nm"]))
        print("helper centres:", body, "|F|", F, "dF/|F|", dF / F, "dT/(|F| R)", dT / (F * 0.08))
        assert dF <= 10 * tol * F
        assert np.linalg.norm(np.subtract(fb[body]["F_surface_N"], fa[body]["F_surface_N"])) <= 10 * tol * F
        assert dT <= 10 * tol * F * 0.08


@slow
def test_source_near_material_3d(solve):
    """background.source_near_material (3D): a mu_r 10 sphere (radius 0.02 m, 4 mm elements) below a point dipole just
    outside the domain sphere (tests/_general_background_cases.py, near_design). The 3D threshold of a magnetic region
    is 1.0 (docs/physics/general_backgrounds.md, "Sources near material"). 0.016 m from the dipole the value is 1.65
    (measured) and the warning names the region with its value and threshold; 0.045 m away it is 0.64,
    reported in static.background.source_resolution with its threshold, and there is no warning."""
    out = {}
    for gap in (0.016, 0.045):
        r = solve(C.near_design(gap, 0.004, axisymmetric=False), ranks=2)
        res = r.data["static"]["background"]["source_resolution"]
        out[gap] = (res, C.near_findings(r))
        print("3D near material, gap", gap, res, [f.get("details") for f in out[gap][1]])
    (hi, f_hi), (lo, f_lo) = out[0.016], out[0.045]
    (r_hi,), (r_lo,) = hi["regions"], lo["regions"]
    assert r_hi["region"] == r_lo["region"] == "ball" and r_hi["threshold"] == r_lo["threshold"] == 1.0
    v_hi, v_lo = r_hi["value"], r_lo["value"]
    assert v_hi > 1.0 > v_lo > 0.3, (v_hi, v_lo)
    assert len(f_hi) == 1 and not f_lo, (f_hi, f_lo)
    (det,) = f_hi[0]["details"]["regions"]
    assert det["region"] == "ball" and det["threshold"] == 1.0 and det["value"] == pytest.approx(v_hi, rel=1e-12)
