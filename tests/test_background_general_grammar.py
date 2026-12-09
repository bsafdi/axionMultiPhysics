"""General background fields: the grammar and the refusals decided when a design is validated (no solve).

The design of general backgrounds: the grammar, the default path and its canonical spellings, when Psi is offered,
the axisymmetric engine's admissibility, full wave, and the codes (docs/design_format.md, "General background kinds";
docs/physics/general_backgrounds.md); T3 and T11 are the test numbers of that design. Fast (seconds; the size-limit
case writes a 70 MB file and is slow). Needs the extension module; the 3D designs only validate.
"""
from __future__ import annotations

import copy
import math
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import axionmultiphysics as axmp
from axionmultiphysics import _core

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import _general_background_cases as C  # noqa: E402

SLOW = bool(os.environ.get("AXMP_SLOW"))
NOT_EST = "background.psi_not_established"


def validate(doc: dict) -> dict:
    return axmp.Design(copy.deepcopy(doc)).validate()


def refusal(doc: dict) -> axmp.AxionMultiPhysicsError:
    with pytest.raises(axmp.AxionMultiPhysicsError) as e:
        validate(doc)
    return e.value


def ring3d(background: dict | None, pickup: bool = True, R1: float = C.R1) -> dict:
    """The pickup ring about z at the origin (3D), domain radius R1."""
    d = C.pickup_design("grammar3d", [0, 0, 0], [0, 0, 1], background, domain_radius=R1)
    if not pickup:
        d.pop("pickup")
    return d


def ring2d(background: dict | None) -> dict:
    """An axisymmetric design: a superconducting ring (r 0.2-0.25 m, |z| < 0.05 m)."""
    d = {"schema": "axionmultiphysics.design/1", "name": "grammar2d",
         "regions": [{"name": "ring", "shape": {"rect": {"r": [0.2, 0.25], "z": [-0.05, 0.05]}},
                      "material": "superconductor"}],
         "superconductors": [{"body": "ring"}]}
    if background is not None:
        d["background"] = copy.deepcopy(background)
    return d


LOOP = {"type": "loop", "center": [0.1, -0.2, 0.9], "axis": [0.2, 0.1, 1.0], "radius": 0.4, "ampere_turns": 2.0e4}
DIPOLE = {"type": "dipole", "center": [1.2, 0.0, 0.0], "moment_A_m2": [0.0, 0.0, 150.0]}
UNIFORM_VEC = {"type": "uniform", "B": [0.0, 0.002, 0.01], "center": [0.05, 0.0, 0.0]}


def placed_grid(center=(0.0, 0.3, 0.0), axis=(0.0, 1.0, 1.0)) -> dict:
    g = C.coil_rz_grid()
    g.update(center=list(map(float, center)), axis=list(map(float, axis)))
    return g


def small_grid_A(half: float = 0.35, h: float = 0.05, **extra) -> dict:
    return C.grid_A_of(C.src9_A, half, h, **extra)


# ======================================================================== every kind is accepted (no pickup)
@pytest.mark.parametrize("name, bg", [
    ("uniform_vector_centre", UNIFORM_VEC),
    ("uniform_Bz_axis", {"type": "uniform", "Bz": 0.01, "axis": [0.0, 1.0, 1.0], "center": [0.0, 0.1, 0.0]}),
    ("placed_grid", None),
    ("loop", LOOP),
    ("dipole", DIPOLE),
    ("grid_A_free_space", None),
    ("grid_A_unspecified", None),
    ("sum", None),
])
def test_each_kind_validates_without_a_pickup(name, bg):
    if name == "placed_grid":
        bg = placed_grid()
    elif name == "grid_A_free_space":
        bg = small_grid_A(gauge="free_space")
    elif name == "grid_A_unspecified":
        bg = small_grid_A()
    elif name == "sum":
        bg = {"type": "sum", "scale": 1.0, "terms": [placed_grid(), {"type": "uniform", "B": [2e-5, 0, -4.5e-5], "psi": False},
                                                     dict(LOOP, ampere_turns=-350.0)]}
    r = validate(ring3d(bg, pickup=False))
    assert r["ok"] is True, r


def test_grid_A_from_a_file(tmp_path):
    blk = small_grid_A(gauge="free_space")
    data = {k: blk[k] for k in ("x", "y", "z", "Ax", "Ay", "Az")}
    (tmp_path / "stray_A.json").write_text(json.dumps(data))
    d = ring3d({"type": "grid_A", "file": str(tmp_path / "stray_A.json"), "gauge": "free_space", "scale": 1.0},
               pickup=False)
    assert validate(d)["ok"] is True
    # inline arrays and a file exclude each other; the file takes exactly the six keys
    both = dict(blk, file=str(tmp_path / "stray_A.json"))
    assert refusal(ring3d(both, pickup=False)).where.startswith("/background")
    (tmp_path / "extra.json").write_text(json.dumps(dict(data, notes="x")))
    e = refusal(ring3d({"type": "grid_A", "file": str(tmp_path / "extra.json")}, pickup=False))
    assert "notes" in str(e), str(e)


# ======================================================================== the grammar's refusals
@pytest.mark.parametrize("bg, where, words", [
    ({"type": "uniform", "Bz": 0.1, "B": [0, 0, 0.1]}, "/background", ["Bz", "B"]),
    ({"type": "uniform", "B": [0.0, 0.1, 0.0], "axis": [0, 1, 0]}, "/background/axis", ["axis"]),
    ({"type": "uniform", "B": [0.0, 0.0, 0.0], "center": [0, 0, 0]}, "/background/B", []),
    ({"type": "loop", "center": [0, 0, 1], "axis": [0, 0, 0], "radius": 0.2, "ampere_turns": 1.0}, "/background/axis", []),
    ({"type": "loop", "center": [0, 0, 1], "axis": [0, 0, 1], "radius": 0.0, "ampere_turns": 1.0}, "/background/radius", []),
    ({"type": "loop", "center": [0, 0, 1], "axis": [0, 0, 1], "radius": 0.2, "ampere_turns": 0.0},
     "/background/ampere_turns", []),
    ({"type": "dipole", "center": [1, 0, 0], "moment_A_m2": [0, 0, 0]}, "/background/moment_A_m2", []),
    ({"type": "dipole", "center": [1, 0], "moment_A_m2": [0, 0, 1]}, "/background/center", []),
    ({"type": "loop", "center": [0, 0, 1], "axis": [0, 0, 1], "radius": 0.2, "ampere_turns": 1.0,
      "interpolation": "hermite"}, "/background", ["'interpolation'"]),
])
def test_grammar_refusals(bg, where, words):
    """Each refused for its own reason: no "unknown field" except `interpolation` on a loop (per-kind keys)."""
    e = refusal(ring3d(bg, pickup=False))
    assert e.where == where, (e.where, str(e))
    for w in words:
        assert w in str(e), str(e)
    if bg.get("interpolation") is None:
        assert "unknown field" not in str(e), str(e)


def test_a_key_of_another_kind_is_refused_with_the_kinds_own_list():
    """Per-kind `only` (design 2): `radius` on a uniform field is refused, and the hint lists the uniform kind's keys
    (center among them), not every kind's."""
    e = refusal(ring3d({"type": "uniform", "Bz": 0.1, "radius": 0.2}, pickup=False))
    text = str(e) + " " + (e.hint or "")
    assert "radius" in text and "center" in text, text
    assert "ampere_turns" not in (e.hint or ""), e.hint
    e = refusal(ring3d(dict(LOOP, Bz=0.1), pickup=False))
    assert "Bz" in str(e) and "ampere_turns" in (str(e) + (e.hint or "")), str(e)


def test_unknown_type_lists_the_six_kinds():
    e = refusal(ring3d({"type": "solenoid", "Bz": 0.1}, pickup=False))
    for k in ("uniform", "grid", "loop", "dipole", "grid_A", "sum"):
        assert k in str(e), str(e)


def test_bilinear_grid_with_a_frame_is_refused():
    g = placed_grid()
    g["interpolation"] = "bilinear"
    e = refusal(ring3d(g, pickup=False))
    assert e.where.startswith("/background"), e.where
    assert "bilinear" in str(e), str(e)


@pytest.mark.parametrize("engine", ["3d", "2d"])
def test_bilinear_grid_in_a_sum_is_refused(engine):
    """The legacy bilinear scheme (its B is not the curl of its A) is kept for the legacy grid given alone: as a term
    of a sum it is refused at its path, even without `center` or `axis`; the same grid alone is accepted."""
    g = C.coil_rz_grid()
    g["interpolation"] = "bilinear"
    make = (lambda bg: ring3d(bg, pickup=False)) if engine == "3d" else ring2d
    assert validate(make(g))["ok"] is True
    e = refusal(make({"type": "sum", "terms": [{"type": "uniform", "Bz": 0.1}, g]}))
    assert e.where == "/background/terms/1/interpolation", (e.where, str(e))
    assert "bilinear" in str(e) and "sum" in str(e), str(e)


@pytest.mark.parametrize("bad", ["arrays", "order", "two_nodes"])
def test_grid_A_shape_refusals(bad):
    blk = small_grid_A(gauge="free_space")
    if bad == "arrays":
        blk["Ax"] = blk["Ax"][:-1]
    elif bad == "order":
        blk["y"] = list(reversed(blk["y"]))
    else:
        blk = C.grid_A_of(C.src9_A, 0.35, 0.05, gauge="free_space")
        blk["z"] = blk["z"][:1]
        n = len(blk["x"]) * len(blk["y"])
        for k in ("Ax", "Ay", "Az"):
            blk[k] = blk[k][:n]
    e = refusal(ring3d(blk, pickup=False))
    assert e.where.startswith("/background"), (e.where, str(e))
    assert "unknown field" not in str(e) and "type must be" not in str(e), str(e)


def test_coulomb_gauge_is_refused_with_the_difference_named():
    """div A = 0 leaves the harmonic gradients free, and those change Psi; the word is refused and the hint says
    what "free_space" means."""
    e = refusal(ring3d(small_grid_A(gauge="coulomb"), pickup=False))
    text = (str(e) + " " + (e.hint or "")).lower()
    assert e.where == "/background/gauge", e.where
    assert "free_space" in text and "harmonic" in text, text


@pytest.mark.parametrize("case", ["nested", "two_grids", "too_many"])
def test_sum_refusals(case):
    loop = dict(LOOP)
    if case == "nested":
        terms = [loop, {"type": "sum", "terms": [loop]}]
    elif case == "two_grids":
        terms = [placed_grid(), small_grid_A()]
    else:
        terms = [dict(loop, ampere_turns=1.0 + i) for i in range(257)]
    e = refusal(ring3d({"type": "sum", "terms": terms}, pickup=False))
    assert e.code == "background.sum_unsupported", (e.code, str(e))
    assert e.where.startswith("/background"), e.where


@pytest.mark.skipif(not SLOW, reason="writes and parses a 70 MB grid_A file; set AXMP_SLOW=1")
def test_grid_A_above_the_memory_limit(tmp_path):
    """24 nx ny nz bytes above 2^28 (11.18 million nodes): background.grid_too_large with its details. The arrays
    are complete (the length check comes first), in a file."""
    n = 225   # 225^3 = 11 390 625 nodes, 273 375 000 bytes
    axis = [round(-1.0 + 2.0 * i / (n - 1), 6) for i in range(n)]
    path = tmp_path / "big_A.json"
    zeros = "[" + ",".join(["0"] * (n ** 3)) + "]"
    with open(path, "w") as f:
        f.write('{"x": %s, "y": %s, "z": %s, "Ax": %s, "Ay": %s, "Az": %s}' % (
            json.dumps(axis), json.dumps(axis), json.dumps(axis), zeros, zeros, zeros))
    e = refusal(ring3d({"type": "grid_A", "file": str(path), "gauge": "unspecified"}, pickup=False))
    assert e.code == "background.grid_too_large", (e.code, str(e))
    assert e.details["nodes"] == n ** 3
    assert e.details["bytes_needed"] == 24 * n ** 3 and e.details["bytes_limit"] == 2 ** 28


def test_grid_A_file_with_an_axis_too_long_for_the_limit(tmp_path):
    """The file reader keeps at most 2^28/96 + 1 = 2 796 203 values of a node axis: more cannot fit the limit (24
    bytes per node) when the other two axes have their 2 nodes, so the values beyond are counted, not stored, and the
    grid is refused as too large with the full count (before, the axis was held whole and the refusal was the
    potential's length). An axis one value longer, two nodes on the others, and short potential arrays."""
    n = 2 ** 28 // 96 + 2
    path = tmp_path / "long_axis_A.json"
    with open(path, "w") as f:
        f.write('{"x": [' + ",".join(map(str, range(n))) + '], "y": [0, 1], "z": [0, 1], '
                '"Ax": [0, 0], "Ay": [0, 0], "Az": [0, 0]}')
    e = refusal(ring3d({"type": "grid_A", "file": str(path), "gauge": "unspecified"}, pickup=False))
    assert e.code == "background.grid_too_large", (e.code, str(e))
    assert e.details["nodes"] == 4 * n and e.details["bytes_needed"] == 96 * n > e.details["bytes_limit"] == 2 ** 28
    # an axis with fewer than two nodes is still named as the problem
    with open(path, "w") as f:
        f.write('{"x": [' + ",".join(map(str, range(n))) + '], "y": [0], "z": [0, 1], "Ax": [], "Ay": [], "Az": []}')
    e = refusal(ring3d({"type": "grid_A", "file": str(path), "gauge": "unspecified"}, pickup=False))
    assert e.where.endswith("/y") and "at least 2 nodes" in str(e), (e.where, str(e))


# ======================================================================== the default path and its spellings (T3)
LEGACY = {"type": "uniform", "Bz": 0.37}
CANONICAL = [
    {"type": "uniform", "B": [0.0, 0.0, 0.37]},
    {"type": "uniform", "Bz": 0.37, "axis": [0.0, 0.0, 2.0], "center": [0.0, 0.0, 0.0]},
    {"type": "uniform", "Bz": 0.37, "center": [0.0, 0.0, 0.7]},
    {"type": "uniform", "B": [0.0, 0.0, -0.37], "center": [0.0, 0.0, -1.2]},
    {"type": "uniform", "Bz": 0.37, "psi": True},
]


def _resolved(doc: dict) -> dict:
    r = json.loads(_core.resolve(json.dumps(doc)))
    r.pop("name", None)
    return r


@pytest.mark.parametrize("i", range(len(CANONICAL)))
def test_default_path_spellings_resolve_as_the_legacy_document(i):
    """A spelling whose A_bg is the legacy potential is canonicalized at parse: `resolve` gives what it gives for
    the legacy spelling (the sign of the field aside, for the reversed vector)."""
    bg = CANONICAL[i]
    legacy = dict(LEGACY, Bz=-0.37) if bg.get("B", [0, 0, 1])[2] < 0 else LEGACY
    assert _resolved(ring3d(bg)) == _resolved(ring3d(legacy))
    assert validate(ring3d(bg))["ok"] is True   # with a pickup: Psi is today's (no centre needed)


def _fullwave_designs():
    import fullwave3d_background as fb
    d3 = fb.design(False, {"type": "uniform", "Bz": 1.0}, fb.R1, (0.02,), boundary="pec")
    d2 = fb.design(False, {"type": "uniform", "Bz": 1.0}, fb.R1, (0.02,), boundary="pec", axisymmetric=True)
    return {"3d": d3, "2d": d2}


@pytest.mark.parametrize("engine", ["3d", "2d"])
def test_default_path_spellings_are_accepted_in_full_wave(engine):
    """A canonical spelling is not "off the default path", so full wave accepts it."""
    base = _fullwave_designs()[engine]
    assert validate(base)["ok"] is True
    for bg in CANONICAL:
        d = copy.deepcopy(base)
        d["background"] = dict(bg, **({"Bz": 1.0} if "Bz" in bg else {"B": [0.0, 0.0, 1.0 if bg["B"][2] > 0 else -1.0]}))
        assert validate(d)["ok"] is True, bg


@pytest.mark.parametrize("engine", ["3d", "2d"])
@pytest.mark.parametrize("bg", [
    {"type": "loop", "center": [0.0, 0.0, 0.9], "axis": [0.0, 0.0, 1.0], "radius": 0.6, "ampere_turns": 1.0e5},
    {"type": "dipole", "center": [0.0, 0.0, 1.5], "moment_A_m2": [0.0, 0.0, 1.0e3]},
    {"type": "uniform", "Bz": 1.0, "psi": False},
])
def test_full_wave_refuses_every_background_off_the_default_path(engine, bg):
    """G7: route.not_implemented at /fullwave, both engines (even for backgrounds the 2D engine admits)."""
    d = _fullwave_designs()[engine]
    d["background"] = copy.deepcopy(bg)
    e = refusal(d)
    assert e.code == "route.not_implemented" and e.where == "/fullwave", (e.code, e.where, str(e))
    assert "background" in (e.details or {}), e.details


# ======================================================================== 2D admissibility (G6)
@pytest.mark.parametrize("bg", [
    {"type": "loop", "center": [0.0, 0.0, 0.6], "axis": [0.0, 0.0, -1.0], "radius": 0.5, "ampere_turns": 1.0e4},
    {"type": "dipole", "center": [0.0, 0.0, -0.8], "moment_A_m2": [0.0, 0.0, 40.0]},
    {"type": "uniform", "B": [0.0, 0.0, 0.2], "center": [0.0, 0.0, 0.3]},
    "grid_shifted_along_z",
    {"type": "sum", "terms": [{"type": "uniform", "Bz": 0.1},
                              {"type": "loop", "center": [0.0, 0.0, 0.6], "axis": [0.0, 0.0, 1.0], "radius": 0.5,
                               "ampere_turns": -2.0e3}]},
])
def test_2d_admits_backgrounds_axisymmetric_about_z(bg):
    if bg == "grid_shifted_along_z":
        bg = placed_grid(center=(0.0, 0.0, 0.05), axis=(0.0, 0.0, 1.0))
    assert validate(ring2d(bg))["ok"] is True


@pytest.mark.parametrize("bg, kind", [
    ({"type": "loop", "center": [0.0, 0.0, 0.6], "axis": [0.1, 0.0, 1.0], "radius": 0.5, "ampere_turns": 1.0e4}, "loop"),
    ({"type": "loop", "center": [0.05, 0.0, 0.6], "axis": [0.0, 0.0, 1.0], "radius": 0.5, "ampere_turns": 1.0e4}, "loop"),
    ({"type": "dipole", "center": [0.3, 0.0, -0.8], "moment_A_m2": [0.0, 0.0, 40.0]}, "dipole"),
    ({"type": "dipole", "center": [0.0, 0.0, -0.8], "moment_A_m2": [1.0, 0.0, 40.0]}, "dipole"),
    ({"type": "uniform", "B": [0.01, 0.0, 0.2]}, "uniform"),
    ("placed_grid_tilted", "grid"),
    ("grid_A", "grid_A"),
])
def test_2d_refuses_backgrounds_not_axisymmetric_about_z(bg, kind):
    if bg == "placed_grid_tilted":
        bg = placed_grid(center=(0.0, 0.0, 0.0), axis=(0.0, 0.1, 1.0))
    elif bg == "grid_A":
        bg = small_grid_A(gauge="free_space")
    e = refusal(ring2d(bg))
    assert e.code == "background.not_axisymmetric", (e.code, str(e))
    assert e.where.startswith("/background"), e.where
    assert e.details["kind"] == kind, e.details
    assert "dimension" in (e.hint or "") or "z axis" in (e.hint or ""), e.hint


def test_2d_refuses_a_term_of_a_sum_at_its_path():
    bg = {"type": "sum", "terms": [{"type": "uniform", "Bz": 0.1},
                                   {"type": "dipole", "center": [0.2, 0.0, 0.0], "moment_A_m2": [0.0, 0.0, 1.0]}]}
    e = refusal(ring2d(bg))
    assert e.code == "background.not_axisymmetric" and e.where == "/background/terms/1", (e.code, e.where)


# ======================================================================== when Psi is offered (5.4; T11)
def test_uniform_vector_without_centre_and_a_pickup_is_refused():
    e = refusal(ring3d({"type": "uniform", "B": [0.01, 0.0, 0.0]}))
    assert e.code == NOT_EST and e.details["reason"] == "uniform_axis_unspecified", (e.code, e.details)
    assert "center" in (e.hint or "") and "psi" in (e.hint or ""), e.hint
    assert validate(ring3d({"type": "uniform", "B": [0.01, 0.0, 0.0], "center": [0.0, 0.15, 0.0]}))["ok"] is True
    assert validate(ring3d({"type": "uniform", "B": [0.01, 0.0, 0.0], "psi": False}))["ok"] is True


def test_grid_A_with_unspecified_gauge_and_a_pickup_is_refused():
    e = refusal(ring3d(small_grid_A()))
    assert e.code == NOT_EST and e.details["reason"] == "gauge_unspecified", (e.code, e.details)
    assert validate(ring3d(small_grid_A(psi=False)))["ok"] is True
    assert validate(ring3d(small_grid_A(gauge="free_space")))["ok"] is True


def test_containment_of_the_domain_sphere_is_closed_form():
    """A box that contains the quadrature points of a 48 x 96 rule on S (their hull misses the sphere by about
    5e-4 R1) but not the sphere itself is refused; the box is the closed-form test."""
    R1 = C.R1
    blk = C.grid_A_of(C.src9_A, R1 * (1 - 2e-4), R1 * (1 - 2e-4) / 6, gauge="free_space")
    xs = np.array(blk["x"])
    assert xs.min() > -R1 and xs.max() < R1
    e = refusal(ring3d(blk))
    assert e.code == NOT_EST and e.details["reason"] == "domain_sphere_outside_grid", (e.code, e.details)
    ok = C.grid_A_of(C.src9_A, R1 * (1 + 1e-9), R1 / 6, gauge="free_space")
    assert validate(ring3d(ok))["ok"] is True


@pytest.mark.parametrize("center, axis", [((0.0, 0.0, 0.01), (0.0, 0.0, 1.0)), ((0.0, 0.4, 0.0), (0.0, 1.0, 1.0))],
                         ids=["axis_through_the_centre", "axis_off_the_centre"])
def test_placed_grid_that_does_not_cover_the_sphere_is_refused(center, axis):
    """A grid with `center` or `axis` must contain the domain sphere, whether or not its axis passes through the
    centre. The table reaches r = 0.6 m and |z| = 0.45 m about its centre; a sphere of 0.5 m is not inside it in
    either placement. The legacy grid (same table, same sphere) keeps today's acceptance (O9)."""
    d = ring3d(placed_grid(center=center, axis=axis), R1=0.5)
    e = refusal(d)
    assert e.code == NOT_EST and e.details["reason"] == "domain_sphere_outside_grid", (e.code, e.details)
    assert validate(ring3d(C.coil_rz_grid(), R1=0.5))["ok"] is True


@pytest.mark.parametrize("gap, ok", [(0.03, False), (0.12, True)])
def test_source_within_a_tenth_of_the_radius_of_the_sphere(gap, ok):
    """Every wire and dipole point at least 0.1 R1 from S (the quadrature of the exterior moments degrades as the
    wire approaches S): a coaxial loop of radius R1/2 above the sphere with its wire gap R1 outside it, and a dipole."""
    R1 = C.R1
    h = R1 * math.sqrt((1 + gap) ** 2 - 0.25)
    loop = {"type": "loop", "center": [0.0, 0.0, h], "axis": [0.0, 0.0, 1.0], "radius": 0.5 * R1, "ampere_turns": 1.0e4}
    dip = {"type": "dipole", "center": [R1 * (1 + gap), 0.0, 0.0], "moment_A_m2": [0.0, 0.0, 10.0]}
    lp = C.ref.Loop(loop["center"], loop["axis"], loop["radius"], 1.0)
    assert C.wire_gap(lp, R1) == pytest.approx(gap * R1, rel=1e-6)
    for bg in (loop, dip):
        if ok:
            assert validate(ring3d(bg))["ok"] is True
        else:
            e = refusal(ring3d(bg))
            assert e.code == NOT_EST and e.details["reason"] == "source_on_domain_sphere", (e.code, e.details)


def test_grid_A_that_is_not_divergence_free_is_refused():
    """5.4: eta = R1 rms(div A)/rms|A| on S above 0.05 is refused (not_divergence_free, with eta and h_over_R1); the
    gradient of a non-harmonic function (x^2/2 scaled to rms|A|) has div A = const (eta 0.86, computed by hand)."""
    pts = C.ref.sphere_rule(16, 32)[0] * C.R1
    scale = float(np.sqrt(np.mean(np.sum(C.src9_A(pts) ** 2, axis=1))))

    def A(P):
        P = np.atleast_2d(P)
        return C.src9_A(P) + scale / C.R1 * np.stack([P[:, 0], 0 * P[:, 0], 0 * P[:, 0]], -1)

    blk = C.grid_A_of(A, C.R1 + 0.02, C.R1 / 8, gauge="free_space")
    e = refusal(ring3d(blk))
    assert e.code == NOT_EST and e.details["reason"] == "not_divergence_free", (e.code, e.details)
    assert e.details["eta"] > 0.05 and 0 < e.details["h_over_R1"] < 1, e.details


def test_divergence_check_warns_on_a_coarse_correct_grid():
    """5.4: 1e-3 < eta <= 0.05 is the warning background.div_check (eta, h_over_R1), the design still accepted: the
    free-space A of a loop (radius 0.5 R1, centred 1.6 R1 above the centre) on a box of half-width R1 at h = R1/4.
    The reference interpolant gives eta = 3.9e-3 there (48 x 96 rule on S; h = R1/8: 2.6e-4, no warning)."""
    R1 = C.R1
    lp = C.ref.Loop([0.0, 0.0, 1.6 * R1], [0.0, 0.0, 1.0], 0.5 * R1, 1.0e4)
    fn = lambda P: lp.field_textbook(P)[1]  # noqa: E731
    r = validate(ring3d(C.grid_A_of(fn, R1, R1 / 4, gauge="free_space")))
    f = [x for x in r.get("findings", []) if x.get("code") == "background.div_check"]
    assert f and f[0]["kind"] == "warning", r
    assert 1e-3 < f[0]["details"]["eta"] <= 0.05 and f[0]["details"]["eta"] == pytest.approx(3.9e-3, rel=0.5), f
    assert f[0]["details"]["h_over_R1"] == pytest.approx(0.25, rel=1e-6)
    r = validate(ring3d(C.grid_A_of(fn, R1, R1 / 8, gauge="free_space")))
    assert "background.div_check" not in [x.get("code") for x in r.get("findings", [])]


@pytest.mark.parametrize("pickup", [True, False])
def test_dipole_inside_the_domain_is_refused_and_just_outside_accepted(pickup):
    """A point dipole inside the meshed domain is refused for every analysis (with or without a pickup), at its path,
    with background.dipole_in_domain and a hint that names the two remedies; just outside the domain sphere (2 % of
    its radius) it is accepted (without a pickup: the 0.1 R1 rule of the pickup flux does not apply)."""
    R1 = C.R1
    inside = {"type": "dipole", "center": [0.0, 0.6 * R1, 0.3 * R1], "moment_A_m2": [0.0, 0.0, 10.0]}
    e = refusal(ring3d(inside, pickup=pickup))
    assert e.code == "background.dipole_in_domain" and e.where == "/background", (e.code, e.where, str(e))
    assert "outside the domain sphere" in (e.hint or "") and "loop" in (e.hint or ""), e.hint
    assert e.details["distance_m"] == pytest.approx(R1 * math.hypot(0.6, 0.3)) and e.details["domain_radius_m"] == R1
    s = {"type": "sum", "terms": [{"type": "uniform", "Bz": 0.1}, inside]}
    assert refusal(ring3d(s, pickup=pickup)).where == "/background/terms/1"
    if not pickup:
        outside = dict(inside, center=[0.0, 0.0, 1.02 * R1])
        assert validate(ring3d(outside, pickup=False))["ok"] is True


def test_dipole_inside_the_2d_domain_is_refused():
    """The axisymmetric engine's domain is the half disc of mesh.domain_radius about (0, mesh.domain_center_z): an
    axial dipole inside it is refused, just outside accepted."""
    def d2(z):
        d = ring2d({"type": "dipole", "center": [0.0, 0.0, z], "moment_A_m2": [0.0, 0.0, 40.0]})
        d["mesh"] = {"domain_radius": 0.6, "domain_center_z": 0.1}
        return d
    e = refusal(d2(0.65))
    assert e.code == "background.dipole_in_domain", (e.code, str(e))
    assert validate(d2(0.72))["ok"] is True


def test_psi_false_on_every_term_is_accepted():
    bg = {"type": "sum", "psi": False, "terms": [small_grid_A(), {"type": "uniform", "B": [0.01, 0.0, 0.0]}]}
    assert validate(ring3d(bg))["ok"] is True


# ======================================================================== schema and code table
def test_schema_lists_the_kinds_and_keys():
    s = json.dumps(axmp.schema())
    bg = axmp.schema()["properties"]["background"]
    kinds = bg["properties"]["type"]["enum"]
    assert set(kinds) == {"uniform", "grid", "loop", "dipole", "grid_A", "sum"}, kinds
    for key in ("B", "axis", "center", "radius", "ampere_turns", "moment_A_m2", "x", "y", "Ax", "Ay", "Az", "file",
                "gauge", "terms", "psi"):
        assert key in bg["properties"], key
    assert '"terms"' in s


def test_code_table_has_the_new_rows():
    table = (ROOT / "docs" / "reference" / "error_codes.md").read_text()
    for code in ("background.not_axisymmetric", "background.psi_exterior_truncated", "background.div_check",
                 "background.psi_term_excluded", "background.source_near_material", "background.source_in_material",
                 "background.grid_too_large", "background.sum_unsupported"):
        assert f"`{code}`" in table, code
