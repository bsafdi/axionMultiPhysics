"""Robustness and reporting of the static Newton solves: the `solver` key, refusals at parse time, the reasons a solve
ends with, automatic and explicit continuation, initial guesses, saturation statistics, and non-convergence as a
results status with exit status 3 (docs/design_format.md, "Static nonlinear solves"). Axisymmetric engine and
engine-independent checks here; the 3D engine in tests/test_newton_robustness_3d.py; the Python and MCP consumers in
tests/test_nonconverged_consumers.py.

References, independent of the code under test: the ellipsoid closed form of benchmarks/nonlinear_magnetic_reference.py
(a sphere in a uniform field is uniformly magnetized for any isotropic law, so every quadrature point of it carries
the closed-form field); the knee law's piecewise-constant permeabilities; the solution of the same design solved
without a cap or from another initial guess (a strictly convex discrete problem has one minimizer); the same design
with every drive multiplied by the stage's factor; the stated rule of the automatic continuation, replayed from the
recorded outcomes.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re

import pytest

import axionmultiphysics as axmp

import _newton_cases as N

SLOW = pytest.mark.skipif(not os.environ.get("AXMP_SLOW"), reason="slow (set AXMP_SLOW=1)")

# Tolerances. Two converged solves of one problem agree to the stopping tolerance times the problem's conditioning,
# not to round-off: the ceilings below follow from the stopping test (a residual of 1e-8 of the drive's), not from
# one platform's measurement (lr7: 8.4e-12 and 1.25e-14), so that another BLAS, thread count or a looser inexact
# Newton does not fail them with nothing wrong. Their teeth: the defects they guard against (a stage left at another
# drive factor, a drive not scaled with the factor) change the compared fields and merits at 1e-3 or more.
TOL_SAME_SOLUTION = 1e-8     # fields of two converged solves (a hundred times the 3D residual tolerance 1e-10)
TOL_SPHERE_B = 1e-3          # ceiling kept: measured 5.5e-4 (B_max at h 0.01; B_mean 2.4e-5), ten times is above it
TOL_SPHERE_H = 1e-2          # ceiling kept: measured 2.2e-3 (H_max at 1 T), ten times is above it (dH/H = 7 dB/B)
TOL_MERIT_STAGE = 1e-10      # a converged stage's merit against the scaled design's (the error is second order in
                             # the residual; the planted unscaled drives change it at O(1))
TOL_VOLUME = 1e-8            # the statistics' volume against the iron mass / density (one quadrature, round-off)


# ------------------------------------------------------------------------------------------------------ helpers
_SOLVED: dict = {}


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    root = tmp_path_factory.mktemp("newton_axi")

    def run(doc: dict, env: dict | None = None):
        key = (json.dumps(doc, sort_keys=True), tuple(sorted((env or {}).items())))
        if key not in _SOLVED:
            old = {k: os.environ.get(k) for k in (env or {})}
            os.environ.update(env or {})
            try:
                _SOLVED[key] = axmp.Design(doc).solve(workdir=str(root / f"s{len(_SOLVED)}"), verbose=0)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return _SOLVED[key]

    return run


def knee_sphere(B0: float = 1.0, **static) -> dict:
    d = N.axi_sphere("knee", B0)
    return N.with_solver(d, **static) if static else d


def poloidal_solver(res) -> dict:
    return res.data["static"]["poloidal"]["solver"]


def check_record(res) -> dict:
    """The engine-independent Newton record of a 2D nonlinear solve."""
    nl = N.nonlinear(res)
    sv = poloidal_solver(res)
    for k in ("converged", "newton_iterations", "relative_residual"):
        assert nl[k] == sv[k], (k, nl[k], sv[k])
    assert nl["line_search"] == "armijo", nl
    assert nl["initial_guess"] in ("zero", "transparent", "linear", "secant_background"), nl
    assert isinstance(nl["total_newton_iterations"], int) and nl["total_newton_iterations"] >= nl["newton_iterations"]
    if nl["converged"]:
        assert "reason" not in nl and "directional_derivative_check" not in nl, nl
    else:
        assert nl["reason"] in N.REASONS, nl
    if "continuation" in nl:
        c = nl["continuation"]
        assert c["mode"] in ("auto", "factors"), c
        assert sum(s["newton_iterations"] for s in c["steps"]) == c["newton_iterations"] == nl["total_newton_iterations"]
        assert c["steps"][-1]["newton_iterations"] == nl["newton_iterations"], c
        for s in c["steps"]:
            assert s["converged"] == (s["reason"] == "converged"), s
            assert math.isfinite(s["merit_J_per_rad"]) and math.isfinite(s["relative_residual"]), s
    else:
        assert nl["total_newton_iterations"] == nl["newton_iterations"], nl
    return nl


# ======================================================================================= 1. the `solver` key
VALID_STATIC = {"initial_guess": "linear", "continuation": {"scale": "sources", "factors": [0.25, 0.5, 1.0]},
                "newton_rtol": 1e-9, "max_iterations": 30}


def test_solver_key_is_accepted(tmp_path):
    """`solver.static` with every key of the design format that applies to the axisymmetric engine validates; so does
    "auto" continuation and each initial guess of the engine."""
    for static in (VALID_STATIC, {"continuation": "auto"}, {"initial_guess": "zero"},
                   {"initial_guess": "transparent"}, {"initial_guess": "secant_background"}, {}):
        code, out = N.validate(knee_sphere(**static) if static else N.with_solver(knee_sphere()), tmp_path)
        assert code == 0 and out["ok"] is True, (static, out)
    d = axmp.Design(knee_sphere(**VALID_STATIC))
    d.validate()   # the Python path: no exception


# (static, where, words in the message or hint)
REFUSED = [
    ({"initial_guess": "bogus"}, "/solver/static/initial_guess", ["zero", "transparent", "linear", "secant_background"]),
    ({"newton_rtol": 0}, "/solver/static/newton_rtol", []),
    ({"newton_rtol": 1e-2}, "/solver/static/newton_rtol", []),
    ({"newton_rtol": -1e-9}, "/solver/static/newton_rtol", []),
    ({"max_iterations": 0}, "/solver/static/max_iterations", []),
    ({"max_iterations": 1001}, "/solver/static/max_iterations", []),
    ({"max_iterations": 2.5}, "/solver/static/max_iterations", []),
    ({"continuation": "sometimes"}, "/solver/static/continuation", ["auto"]),
    ({"continuation": {"scale": "sources", "factors": [0.5]}}, "/solver/static/continuation/factors", []),
    ({"continuation": {"scale": "sources", "factors": [0.5, 0.25, 1.0]}}, "/solver/static/continuation/factors", []),
    ({"continuation": {"scale": "sources", "factors": [0.5, 1.0, 1.0]}}, "/solver/static/continuation/factors", []),
    ({"continuation": {"scale": "sources", "factors": [0.0, 1.0]}}, "/solver/static/continuation/factors", []),
    ({"continuation": {"scale": "sources", "factors": []}}, "/solver/static/continuation/factors", []),
    ({"continuation": {"scale": "viscosity", "factors": [0.5, 1.0]}}, "/solver/static/continuation/scale", ["sources"]),
    ({"continuation": {"factors": [0.5, 1.0]}}, "/solver/static/continuation", ["scale"]),
    ({"gauge_refresh": 2}, "/solver/static/gauge_refresh", ["3D"]),   # the axisymmetric engine has no gauge mass
]


@pytest.mark.parametrize("static,where,words", REFUSED, ids=[f"{i}" for i in range(len(REFUSED))])
def test_solver_key_refusals(tmp_path, static, where, words):
    """Each bad value is refused at parse time (validate, before any mesh) with the JSON pointer of the value."""
    code, out = N.validate(knee_sphere(**static), tmp_path)
    assert code == 1 and out["ok"] is False, out
    assert out["where"] == where, out
    text = out["error"] + " " + out.get("hint", "")
    for w in words:
        assert w in text, (w, out)


def test_solver_key_unknown_fields(tmp_path):
    """Unknown keys inside `solver` and `solver.static` are refused with the allowed ones listed; `steps` belongs to a
    later version and is unknown here."""
    code, out = N.validate(knee_sphere(steps=[{"factor": 1.0}]), tmp_path, "steps")
    assert code == 1 and "unknown field 'steps'" in out["error"], out
    assert out["hint"] == ("Allowed fields here: continuation, gauge_refresh, initial_guess, linear, "
                           "max_iterations, newton_rtol."), out
    d = N.with_solver(knee_sphere())
    d["solver"] = {"dynamic": {}}
    code, out = N.validate(d, tmp_path, "dynamic")
    assert code == 1 and "unknown field 'dynamic'" in out["error"] and out["hint"] == "Allowed fields here: static.", out
    d["solver"] = 3
    code, out = N.validate(d, tmp_path, "notobject")
    assert code == 1 and out["where"] == "/solver", out


def test_solver_initial_guess_needs_its_premise(tmp_path):
    """`secant_background` needs a background; `zero` is the axisymmetric engine's start only (refused in 3D, where
    the transparent and linear starts keep the bodies' offsets; test in the 3D file)."""
    d = knee_sphere(initial_guess="secant_background")
    del d["background"]
    d["windings"] = [{"name": "w", "region": "coil", "type": "azimuthal", "ampere_turns": 1e5}]
    d["regions"].append({"name": "coil", "shape": {"rect": {"r": [0.15, 0.17], "z": [-0.1, 0.1]}}, "material": "winding"})
    code, out = N.validate(d, tmp_path)
    assert code == 1 and out["where"] == "/solver/static/initial_guess" and "background" in out["error"], out


def test_unknown_root_key_lists_solver(tmp_path):
    """A declared change: the root `only` list gains `solver`, so the recorded texts of G0's
    top_unknown_key and top_unknown_key_typo change in this one way (own commit, baseline)."""
    d = knee_sphere()
    d["bogus"] = 1
    code, out = N.validate(d, tmp_path)
    assert code == 1 and out["error"] == "unknown field 'bogus'", out
    assert out["hint"] == ("Allowed fields here: background, benchmarks, cavity, circuits, conductors, cost, curves, "
                           "description, electrostatics, fullwave, hts, materials, mechanics, mesh, name, notes, "
                           "parameters, pickup, regions, scan, schema, solver, superconductors, symmetry, thermal, "
                           "windings."), out


def test_solver_in_a_model_document_is_an_electromagnetic_section(tmp_path):
    """`solver` joins the electromagnetic sections a model document refuses (kEmSections of the model parser)."""
    doc = {"schema": "axionmultiphysics.design/1", "name": "m",
           "regions": [{"name": "box", "shape": {"rect": {"r": [0.0, 0.1], "z": [0.0, 0.1]}}, "material": "air"}],
           "materials": {"air": {"kind": "vacuum", "thermal": {"k_W_mK": 0.025}}},
           "physics": {"heat": {"type": "heat.transfer", "domains": ["box"]}},
           "solver": {"static": {"max_iterations": 5}}}
    code, out = N.validate(doc, tmp_path)
    assert code == 1, out
    codes = [e.get("code") for e in out.get("errors", [])] + [out.get("code")]
    assert "model.em_sections_not_combinable" in codes, out


# =========================================================================== 2. refusals moved into parse_design
def test_bilinear_grid_with_nonlinear_iron_is_refused_at_validate(tmp_path):
    """A combination the document decides is refused by validate, resolve and mesh, and by Design.validate, with the
    engine's code and pointer (it failed only at solve before); the linear counterpart validates as before."""
    import _axi_background_cases as AC
    d = AC.finding_design("bilinear", "knee")
    code, out = N.validate(d, tmp_path, "bilinear")
    assert code == 1 and out.get("code") == "background.bilinear_grid", out
    assert out["where"] == "/background/interpolation", out
    p = N.run_cli(["resolve", N.write_doc(d, tmp_path / "r.json")])
    assert p.returncode == 1 and json.loads(p.stdout).get("code") == "background.bilinear_grid", p.stdout[-400:]
    p = N.run_cli(["mesh", N.write_doc(d, tmp_path / "m.json"), "-o", tmp_path / "mesh"])
    assert p.returncode == 1 and json.loads(p.stdout).get("code") == "background.bilinear_grid", p.stdout[-400:]
    assert not list((tmp_path / "mesh").glob("*.msh"))
    with pytest.raises(axmp.AxionMultiPhysicsError) as ei:
        axmp.Design(d).validate()
    assert getattr(ei.value, "code", None) == "background.bilinear_grid"
    lin = AC.finding_design("bilinear", "lin")
    code, out = N.validate(lin, tmp_path, "bilinear_lin")
    assert code == 0 and out["ok"] is True and "findings" not in out, out   # unchanged for a linear region


def test_mesh_level_checks_are_listed_as_deferred(tmp_path):
    """Section 5.3: what only the mesh decides stays in the engine and validate lists it as a finding of kind
    "deferred" with its code, for designs with a background and a nonlinear law (nothing that solved before gains
    one); results never carry a deferred finding."""
    import _axi_background_cases as AC
    d = AC.finding_design("grid_edge", "knee")
    code, out = N.validate(d, tmp_path, "edge")
    assert code == 0, out
    deferred = [f for f in out.get("findings", []) if f.get("kind") == "deferred"]
    assert [f["code"] for f in deferred] == ["background.grid_edge_in_magnetic_region"], out
    assert deferred[0]["where"] == "/background", deferred
    # a uniform background decides everything from the document: nothing deferred
    code, out = N.validate(knee_sphere(), tmp_path, "uniform")
    assert code == 0 and not [f for f in out.get("findings", []) if f.get("kind") == "deferred"], out
    # a linear region in a grid: validate's output is what it was (no findings key)
    code, out = N.validate(AC.finding_design("grid_edge", "lin"), tmp_path, "edge_lin")
    assert code == 0 and "findings" not in out, out


# ================================================================== 3. reasons, continuation (axisymmetric engine)
def test_iteration_cap_without_continuation(solve):
    """max_iterations 1 with continuation off (one stage at the full drive): reason iteration_cap, the results written
    and marked, the existing warning kept after the first one."""
    res = solve(knee_sphere(max_iterations=1, continuation=N.no_continuation()))
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "iteration_cap" and nl["newton_iterations"] == 1, nl
    c = nl["continuation"]
    assert c["mode"] == "factors" and c["started_after"] is None and len(c["steps"]) == 1, c
    assert c["steps"][0]["factor"] == 1.0 and c["steps"][0]["reason"] == "iteration_cap", c
    N.assert_marked_not_converged(res.data, "iteration_cap")
    assert any("Newton did not converge" in w for w in res.data["warnings"][1:]), res.data["warnings"]
    assert res.status == "not_converged" and res.converged is False and res.reason == "iteration_cap"


def test_converged_solve_is_not_marked(solve):
    """A converged solve with the defaults: no status keys (existing designs keep their bytes), the record of
    section 5 with the default initial guess `zero`, no continuation record (nothing asked for, nothing ran)."""
    res = solve(knee_sphere())
    nl = check_record(res)
    assert nl["converged"] and nl["initial_guess"] == "zero" and "continuation" not in nl, nl
    N.assert_not_marked(res.data)
    assert res.status == "converged" and res.converged is True and res.reason is None


def test_iteration_cap_converges_through_continuation(solve):
    """A cap below what the full drive needs: the automatic continuation reaches the full drive and says so; the
    stages follow the stated rule; the solution is the uncapped one. The table-law sphere in 0.6 T (5 iterations
    uncapped). The cap: the last iteration count after which the residual is still above PROGRESS_RESIDUAL (1e-4) of
    the first, so that the capped stage is not extended (measured: 1.2e-4 after 3 iterations, 1.2e-8 after 4; a capped
    first stage at or below the threshold is in Newton's endgame and gets one more cap of iterations instead). The thin
    shell in deep saturation does not serve here: at its knee drive (about 1/128 of the full one) every stage needs 5
    iterations or more, so a cap at which its first stage is not progressing (4) underflows."""
    d = N.axi_sphere("table", 0.6)
    full = solve(d)
    nf = check_record(full)
    h = poloidal_solver(full)["history"]
    cap = max(k for k, e in enumerate(h) if e["residual"] > N.PROGRESS_RESIDUAL * h[0]["residual"])
    assert nf["converged"] and cap >= 3, (cap, nf)   # precondition: the case needs several iterations at full drive
    res = solve(N.with_solver(d, max_iterations=cap))
    nl = check_record(res)
    assert nl["converged"] and "reason" not in nl, nl
    c = nl["continuation"]
    assert c["mode"] == "auto" and c["started_after"] == "iteration_cap" and c["reached_factor"] == 1.0, c
    steps = c["steps"]
    assert steps[0]["factor"] == 1.0 and steps[0]["reason"] == "iteration_cap", steps[0]
    assert steps[0]["newton_iterations"] == cap, steps[0]
    want, end = N.replay_schedule(steps)
    assert [(s["factor"], s["from_factor"]) for s in steps] == want and end == "converged", (steps, want)
    assert all(s["newton_iterations"] <= cap for s in steps), steps
    assert any(w.startswith(N.CONTINUATION_NOTE) for w in res.data["warnings"]), res.data["warnings"]
    N.assert_not_marked(res.data)
    diff = N.largest_difference(N.sample_axi(res, SPHERE_AXI_POINTS), N.sample_axi(full, SPHERE_AXI_POINTS))
    print("continuation: stages", [(s["factor"], s["reason"], s["newton_iterations"]) for s in steps], "diff", diff)
    assert diff < TOL_SAME_SOLUTION


SPHERE_AXI_POINTS = {"centre": (N.R_AXIS, 0.0), "inside": (0.05, 0.0), "axis_out": (N.R_AXIS, 0.2),
                     "equator_out": (0.2, 0.0)}


def test_a_solve_ending_at_a_partial_factor_writes_that_factor(solve):
    """A solve that ends at a drive factor below 1 writes the state of the design at that factor, never the reaction
    of one factor with the drives of another, and says which (static.nonlinear.state_factor). On the knee sphere in
    1 T with cap 1: the schedule [0.75, 1] caps its first stage (0.75 T drives the sphere across the knee) and nothing
    is accepted, so the written state is that stage's iterate, the design's at three quarters of the drive: the same
    fields as the design in 0.75 T with the same cap and one stage (before, the full background plus that reaction).
    The schedule [0.5, 1]: the half drive (below the knee: linear, its one step meets the stopping test) is accepted
    and the full drive is capped, so the written state is the accepted one, the converged solution in 0.5 T."""
    sched = lambda f: {"scale": "sources", "factors": [f, 1.0]}
    res = solve(knee_sphere(1.0, max_iterations=1, continuation=sched(0.75)))
    nl = check_record(res)
    st = nl["continuation"]["steps"]
    assert [(s["factor"], s["reason"]) for s in st] == [(0.75, "iteration_cap")], st     # premise
    assert nl["reason"] == "iteration_cap" and nl["continuation"]["reached_factor"] == 0.0, nl
    assert nl["state_factor"] == 0.75, nl
    N.assert_marked_not_converged(res.data, "iteration_cap")
    part = solve(knee_sphere(0.75, max_iterations=1, continuation=N.no_continuation()))
    assert check_record(part)["state_factor"] == 1.0
    diff = N.largest_difference(N.sample_axi(res, SPHERE_AXI_POINTS), N.sample_axi(part, SPHERE_AXI_POINTS))
    print("partial factor 0.75: difference from the 0.75 T design", diff)
    assert diff < TOL_SAME_SOLUTION, diff
    s1, s2 = region_stats(res, "ball"), region_stats(part, "ball")       # the statistics are the state's too
    for k in ("B_max_T", "B_mean_T", "H_max_A_m"):
        assert s1[k] == pytest.approx(s2[k], rel=TOL_SAME_SOLUTION), (k, s1, s2)
    res = solve(knee_sphere(1.0, max_iterations=1, continuation=sched(0.5)))
    nl = check_record(res)
    st = nl["continuation"]["steps"]
    assert [(s["factor"], s["reason"]) for s in st] == [(0.5, "converged"), (1.0, "iteration_cap")], st  # premise
    assert nl["reason"] == "iteration_cap" and nl["state_factor"] == 0.5 == nl["continuation"]["reached_factor"], nl
    half = solve(knee_sphere(0.5))
    assert check_record(half)["converged"]
    diff = N.largest_difference(N.sample_axi(res, SPHERE_AXI_POINTS), N.sample_axi(half, SPHERE_AXI_POINTS))
    print("partial factor 0.5 (accepted): difference from the 0.5 T design", diff)
    assert diff < TOL_SAME_SOLUTION, diff
    s1, s2 = region_stats(res, "ball"), region_stats(half, "ball")       # the statistics are the state's (below the knee)
    for k in ("B_max_T", "B_mean_T", "H_max_A_m"):
        assert s1[k] == pytest.approx(s2[k], rel=TOL_SAME_SOLUTION), (k, s1, s2)


def test_a_progressing_capped_stage_is_extended(solve):
    """A full-drive stage capped in Newton's endgame (its residual at most PROGRESS_RESIDUAL, 1e-4, of its drive's) is
    extended once from its own iterate instead of starting the continuation: the thin shell in deep saturation (12
    iterations uncapped) with the cap at the first iteration count that reaches the threshold (measured: 8.7e-6
    after 5). The record lists the capped stage and its extension, no continuation runs (started_after null, no
    continuation note), and the solution is the uncapped one."""
    d = N.thin_shell_design("uniform", N.DRIVES["deep"])
    full = solve(d)
    h = poloidal_solver(full)["history"]
    cap = min(k for k, e in enumerate(h) if e["residual"] <= N.PROGRESS_RESIDUAL * h[0]["residual"])
    assert check_record(full)["converged"] and 3 <= cap < len(h) - 2, (cap, len(h))     # premise: capped short of it
    res = solve(N.with_solver(d, max_iterations=cap))
    nl = check_record(res)
    c = nl["continuation"]
    st = c["steps"]
    print("extension:", [(s["factor"], s.get("extension", False), s["reason"], s["newton_iterations"],
                          s["relative_residual"]) for s in st])
    assert nl["converged"] and c["started_after"] is None and c["mode"] == "auto", c
    assert [(s["factor"], s["from_factor"], s.get("extension", False), s["reason"]) for s in st] == \
        [(1.0, 0.0, False, "iteration_cap"), (1.0, 0.0, True, "converged")], st
    want, end = N.replay_schedule(st)
    assert [(s["factor"], s["from_factor"]) for s in st] == want and end == "converged", st
    assert not any(w.startswith(N.CONTINUATION_NOTE) for w in res.data["warnings"]), res.data["warnings"]
    N.assert_not_marked(res.data)
    diff = N.largest_difference(N.sample_axi(res, N.SHELL_POINTS), N.sample_axi(full, N.SHELL_POINTS))
    assert diff < TOL_SAME_SOLUTION, diff


def test_continuation_step_underflow(solve):
    """One iteration per stage cannot meet the stopping test of a nonlinear stage: every trial hits the cap, the
    step halves down to 2^-10 and the solve ends with continuation_step_underflow (marked results)."""
    d = N.with_solver(N.axi_sphere("table", 0.6), max_iterations=1)
    res = solve(d)
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "continuation_step_underflow", nl
    steps = nl["continuation"]["steps"]
    want, end = N.replay_schedule(steps)
    assert [(s["factor"], s["from_factor"]) for s in steps] == want and end == "continuation_step_underflow", steps
    last = steps[-1]
    assert last["factor"] - last["from_factor"] == N.MIN_STEP, last   # the last trial used the smallest step
    assert all(s["newton_iterations"] <= 1 for s in steps), steps
    N.assert_marked_not_converged(res.data, "continuation_step_underflow")


def _collapse_precondition(res):
    """The unplanted solve's first iteration is a full step that lowers the merit by more than 1e-3 of its size: with
    a convex merit, every trial t in (0, 1] then lowers it by at least t times that, so the negated merit rises at
    every trial beyond its round-off (1e-12 |Pi| at t = 2^-29 needs 5.4e-4)."""
    h = poloidal_solver(res)["history"]
    assert h[0]["step"] == 1.0, h[0]
    drop = h[0]["merit_J_per_rad"] - h[1]["merit_J_per_rad"]
    assert drop > 1e-3 * abs(h[0]["merit_J_per_rad"]), (h[0], h[1])


def test_line_search_collapse_reports_the_directional_check(solve):
    """A merit inconsistent with the residual (the test hook negates the merit, as a law whose energy does not
    integrate its H would mislead it): the Armijo search finds no step, the iterate is kept, the reason is
    line_search_collapsed, the directional-derivative check at that iterate fails (relative difference 2), and no
    continuation runs (continuation never hides this reason)."""
    _collapse_precondition(solve(knee_sphere()))
    res = solve(knee_sphere(), env={N.FAULT: "merit_sign"})
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 1, nl
    h = poloidal_solver(res)["history"]
    assert len(h) == 1 and h[0]["step"] == 0.0, h
    chk = nl["directional_derivative_check"]
    assert chk["passed"] is False and chk["relative_difference"] == pytest.approx(2.0, abs=1e-6), chk
    assert chk["finite_difference_slope"] == pytest.approx(-chk["slope"], rel=1e-6) and chk["slope"] < 0, chk
    assert chk["units"] == "J/rad" and 0 < chk["step"] <= 1e-2 and chk["conclusive"] is True, chk
    assert "continuation" not in nl, nl     # automatic continuation starts only after the iteration cap
    N.assert_marked_not_converged(res.data, "line_search_collapsed")
    N.assert_hook_noted(res.data, "merit_sign")


def test_a_collapse_at_the_residual_floor_is_converged(solve):
    """A line search that finds no step where the kept iterate already meets the stopping test is treated as the
    iteration cap is: converged on that state (test hook collapse:k at the knee sphere's first iteration whose residual
    is at most 1e-8 of the first; measured on lr7: 3.1e-10 at iteration 3). The same hook at iteration 0 (residual 1)
    ends with line_search_collapsed, and the directional check of a consistent merit passes, conclusively."""
    h = poloidal_solver(solve(knee_sphere()))["history"]
    k = min(i for i, e in enumerate(h) if e["residual"] <= 1e-8 * h[0]["residual"])
    assert k >= 1, h                                             # precondition: a later iteration, at the floor
    res = solve(knee_sphere(), env={N.FAULT: f"collapse:{k}"})
    nl = check_record(res)
    assert nl["converged"] and "reason" not in nl and nl["newton_iterations"] == k + 1, nl
    assert poloidal_solver(res)["history"][-1]["step"] == 0.0, poloidal_solver(res)["history"]
    assert "status" not in res.data, res.data.get("status")
    N.assert_hook_noted(res.data, f"collapse:{k}")
    res = solve(knee_sphere(), env={N.FAULT: "collapse:0"})
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "line_search_collapsed" and nl["newton_iterations"] == 1, nl
    chk = nl["directional_derivative_check"]
    assert chk["passed"] is True and chk["conclusive"] is True and chk["relative_difference"] <= 1e-2, chk
    N.assert_marked_not_converged(res.data, "line_search_collapsed")


def test_a_collapse_is_never_swallowed_by_an_explicit_schedule(solve):
    """The same fault under the schedule [0.5, 1]: the first stage collapses and ends the solve; the later factor is
    not run and the reason is the collapse."""
    res = solve(knee_sphere(continuation={"scale": "sources", "factors": [0.5, 1.0]}), env={N.FAULT: "merit_sign"})
    nl = check_record(res)
    assert nl["reason"] == "line_search_collapsed", nl
    steps = nl["continuation"]["steps"]
    assert len(steps) == 1 and steps[0]["factor"] == 0.5 and steps[0]["reason"] == "line_search_collapsed", steps
    assert nl["continuation"]["reached_factor"] == 0.0
    assert nl["directional_derivative_check"]["passed"] is False


def test_linear_solve_failure_is_a_reason(solve):
    """The test hook fails the linear solve of Newton iteration 1: the stage ends with linear_solve_failed, the
    iterate of iteration 0 is written and marked, no continuation runs. (A failure of the first factorization, with
    nothing solved, still raises as before: tests/test_breakdown_mesh_check.py.)"""
    res = solve(knee_sphere(), env={N.FAULT: "linear_solve:1"})
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "linear_solve_failed" and nl["newton_iterations"] == 1, nl
    assert "continuation" not in nl and "directional_derivative_check" not in nl, nl
    N.assert_marked_not_converged(res.data, "linear_solve_failed")


def test_a_non_finite_residual_is_a_reason(solve):
    """The test hook makes the residual of Newton iteration 1 non-finite (as a law returning NaN would): the stage ends
    with law_not_finite, nothing non-finite is propagated (the iterate of iteration 0 is written, its fields finite),
    no continuation runs."""
    res = solve(knee_sphere(), env={N.FAULT: "nonfinite:1"})
    nl = check_record(res)
    assert not nl["converged"] and nl["reason"] == "law_not_finite" and nl["newton_iterations"] == 1, nl
    assert "continuation" not in nl, nl
    s = res.sample([1e-6, 0.05], [0.0, 0.0])
    assert all(math.isfinite(v) for k in ("Br", "Bz") for v in s[k]), s
    assert math.isfinite(nl["relative_residual"]), nl
    N.assert_marked_not_converged(res.data, "law_not_finite")


def test_unknown_fault_values_are_refused(tmp_path, monkeypatch):
    """The test hook is checked before meshing, like AXMP_AXI_MAX_NEWTON."""
    monkeypatch.setenv(N.FAULT, "sometimes")
    with pytest.raises(axmp.AxionMultiPhysicsError, match=N.FAULT):
        axmp.Design(knee_sphere()).solve(workdir=str(tmp_path / "f"), verbose=0)
    assert not list((tmp_path / "f").glob("*.msh"))


def test_continuation_scales_every_drive(solve):
    """Section 4.3: the factor scales every drive together; with a persistent circuit in a background that includes
    the circuit's background linkage. The schedule [0.5, 1]: the first stage's converged merit is the merit of the
    design whose background is halved (its circuit target, total linkage 0, stays 0, so the reduced target -
    background linkage halves with it); the last stage's is the unscaled design's."""
    base = N.axi_circuit_background()
    one = N.with_solver(base, continuation=N.no_continuation())
    half = copy.deepcopy(one)
    half["background"]["Bz"] = 0.5 * base["background"]["Bz"]
    sched = solve(N.with_solver(base, continuation={"scale": "sources", "factors": [0.5, 1.0]}))
    nl = check_record(sched)
    assert nl["converged"], nl
    st = nl["continuation"]["steps"]
    assert [(s["factor"], s["from_factor"], s["reason"]) for s in st] == [(0.5, 0.0, "converged"),
                                                                          (1.0, 0.5, "converged")], st
    m_half = check_record(solve(half))["continuation"]["steps"][0]["merit_J_per_rad"]
    m_one = check_record(solve(one))["continuation"]["steps"][0]["merit_J_per_rad"]
    print("stage merits", st[0]["merit_J_per_rad"], m_half, st[1]["merit_J_per_rad"], m_one)
    assert st[0]["merit_J_per_rad"] == pytest.approx(m_half, rel=TOL_MERIT_STAGE)
    assert st[1]["merit_J_per_rad"] == pytest.approx(m_one, rel=TOL_MERIT_STAGE)
    assert abs(m_half - m_one) > 1e-3 * abs(m_one)          # the comparison has teeth: the two drives differ
    for c in sched.data["static"]["poloidal"]["solver"].get("circuits", []):
        scale = max(abs(c["target_Wb"]), c.get("linkage_scale_Wb", 0.0), 1e-12)
        assert abs(c["flux_linkage_Wb"] - c["target_Wb"]) <= 1e-6 * scale, c


def test_max_iterations_overrides_the_environment_cap(solve):
    """`max_iterations` caps the poloidal Newton per stage and takes precedence over AXMP_AXI_MAX_NEWTON."""
    res = solve(knee_sphere(max_iterations=2, continuation=N.no_continuation()), env={"AXMP_AXI_MAX_NEWTON": "60"})
    nl = check_record(res)
    assert nl["newton_iterations"] == 2 and nl["reason"] == "iteration_cap", nl


def test_newton_rtol(solve):
    """A looser residual tolerance stops no later, and the reported residual meets the tolerance asked for."""
    tight = check_record(solve(knee_sphere(newton_rtol=1e-10)))
    loose = check_record(solve(knee_sphere(newton_rtol=1e-4)))
    assert tight["converged"] and loose["converged"]
    assert loose["relative_residual"] <= 1e-4 and tight["relative_residual"] <= 1e-10, (loose, tight)
    assert loose["newton_iterations"] <= tight["newton_iterations"], (loose, tight)


# ============================================================================== 4. initial guesses (strategy matrix)
GUESSES = ("zero", "transparent", "linear", "secant_background")


def guess_solves(solve, background: str, drive: str) -> dict:
    d = N.thin_shell_design(background, N.DRIVES[drive])
    return {g: solve(N.with_solver(d, initial_guess=g)) for g in GUESSES}


def check_guesses(runs: dict) -> dict:
    """Every initial guess converges to the same solution and is recorded; the starts differ where they must: with a
    background-only drive the transparent start is the zero start (iron at nu_vac and no other source), the linear and
    secant starts are not."""
    ref = N.sample_axi(runs["zero"], N.SHELL_POINTS)
    out = {}
    for g, res in runs.items():
        nl = check_record(res)
        assert nl["converged"] and nl["initial_guess"] == g, nl
        diff = N.largest_difference(N.sample_axi(res, N.SHELL_POINTS), ref)
        out[g] = (nl["newton_iterations"], diff)
        assert diff < TOL_SAME_SOLUTION, (g, diff)
    r0 = {g: poloidal_solver(res)["history"][0]["residual"] for g, res in runs.items()}
    assert r0["transparent"] == pytest.approx(r0["zero"], rel=1e-12), r0
    for g in ("linear", "secant_background"):
        assert abs(r0[g] - r0["zero"]) > 1e-6 * r0["zero"], (g, r0)
    return out


def test_initial_guesses_reach_the_same_solution(solve):
    """The fast cell of the strategy matrix: the thin shell (initial mu_r about 5e4, thickness/radius 1e-2) at its
    knee in a uniform background, from each initial guess."""
    print("iterations, difference:", check_guesses(guess_solves(solve, "uniform", "knee")))


@SLOW
@pytest.mark.parametrize("background", ["uniform", "gradient"])
@pytest.mark.parametrize("drive", ["far_below", "knee", "deep"])
def test_strategy_matrix(solve, background, drive):
    """Every initial guess, uniform and gradient backgrounds, far below the knee to deep saturation (the table of
    iterations goes to docs/validation)."""
    print(background, drive, "iterations, difference:", check_guesses(guess_solves(solve, background, drive)))


# ============================================================================== 5. saturation statistics
def region_stats(res, region: str) -> dict:
    s = N.nonlinear(res)["regions"][region]
    keys = {"volume_m3", "mu_r_initial", "B_max_T", "B_mean_T", "H_max_A_m", "mu_r_secant_min", "mu_r_secant_max",
            "mu_r_differential_min", "mu_r_differential_max", "saturated_fraction", "beyond_data_fraction",
            "extrapolated_points"}
    assert keys <= set(s), s
    assert 0.0 <= s["saturated_fraction"] <= 1.0 and 0.0 <= s["beyond_data_fraction"] <= 1.0, s
    assert s["mu_r_secant_min"] <= s["mu_r_secant_max"] and s["mu_r_differential_min"] <= s["mu_r_differential_max"]
    return s


@pytest.mark.parametrize("B0", [0.3, 1.0])
def test_saturation_statistics_of_a_knee_sphere(solve, B0):
    """The knee sphere (mu_r 1000, B_sat 2 T) is uniformly magnetized: below the knee (B0 0.3 T: B_in 0.898 T) every
    point has mu_r 1000 (secant and differential, exactly: the law is linear there) and nothing is saturated; above it
    (B0 1 T: B_in 2.332 T) every point is saturated with differential mu_r exactly 1, H_in = 2/(mu0 1000) +
    (B_in - 2)/mu0. The volume is the iron mass over the density."""
    ref = N.axi_sphere_reference("knee", B0)
    res = solve(N.axi_sphere("knee", B0, 0.01))
    s = region_stats(res, "ball")
    assert s["mu_r_initial"] == pytest.approx(1000.0, rel=1e-12)
    assert s["B_max_T"] == pytest.approx(ref["B_in_T"], rel=TOL_SPHERE_B), s
    assert s["B_mean_T"] == pytest.approx(ref["B_in_T"], rel=TOL_SPHERE_B), s
    assert s["H_max_A_m"] == pytest.approx(ref["H_in_A_per_m"], rel=TOL_SPHERE_H), s
    assert s["beyond_data_fraction"] == 0.0 and s["extrapolated_points"] == 0, s   # a closed form: no data end
    if ref["B_in_T"] < 2.0:
        assert s["saturated_fraction"] == 0.0, s
        for k in ("mu_r_secant_min", "mu_r_secant_max", "mu_r_differential_min", "mu_r_differential_max"):
            assert s[k] == pytest.approx(1000.0, rel=1e-9), (k, s)
    else:
        assert s["saturated_fraction"] == 1.0, s
        assert s["mu_r_differential_min"] == pytest.approx(1.0, rel=1e-9), s
        assert s["mu_r_differential_max"] == pytest.approx(1.0, rel=1e-9), s
        mu_s = ref["B_in_T"] / (N.MU0 * ref["H_in_A_per_m"])
        assert s["mu_r_secant_min"] == pytest.approx(mu_s, rel=TOL_SPHERE_H), s
    mass = res.data["geometry"]["iron_mass_kg"]
    assert s["volume_m3"] * 7874.0 == pytest.approx(mass, rel=TOL_VOLUME), (s, mass)
    assert s["volume_m3"] == pytest.approx(4.0 / 3.0 * math.pi * 0.1 ** 3, rel=1e-3), s   # quadratic boundary


@pytest.mark.parametrize("B0,beyond", [(0.1, False), (3.0, True)])
def test_saturation_statistics_beyond_the_table(solve, B0, beyond):
    """The table law ends at 2.2 T: at B0 3 T the whole sphere is beyond the data (continued with slope 1/mu0, so
    differential mu_r 1 exactly), every quadrature point counted as extrapolated; at 0.1 T none."""
    ref = N.axi_sphere_reference("table", B0)
    assert (ref["B_in_T"] > 2.2) == beyond, ref
    s = region_stats(solve(N.axi_sphere("table", B0, 0.01)), "ball")
    if beyond:
        assert s["beyond_data_fraction"] == 1.0 and s["extrapolated_points"] > 0, s
        assert s["mu_r_differential_max"] == pytest.approx(1.0, rel=1e-9), s
    else:
        assert s["beyond_data_fraction"] == 0.0 and s["extrapolated_points"] == 0, s


def test_saturated_fraction_of_a_weakly_magnetic_law(solve):
    """A weakly magnetic knee law (mu_r 5, B_sat 0.2 T) in 1 T is saturated everywhere (B_in = B0 + (2/3) B_sat
    (1 - 1/mu_r) = 1.107 T, differential mu_r exactly 1): the saturated fraction is 1, because saturation is judged on
    the differential susceptibility, mu_d - 1 < (mu_i - 1) / 10. (A rule on mu_d < mu_i / 10 can never fire for
    mu_i <= 10.)"""
    d = N.axi_sphere("knee", 1.0)
    d["materials"]["knee"].update(mu_r=5.0, B_sat=0.2)
    s = region_stats(solve(d), "ball")
    assert s["mu_r_initial"] == pytest.approx(5.0, rel=1e-12), s
    assert s["mu_r_differential_max"] == pytest.approx(1.0, rel=1e-9) and s["B_max_T"] > 1.0, s
    assert s["saturated_fraction"] == 1.0, s


def test_statistics_for_an_iron_design_without_a_background(solve):
    """Declared additive change: every nonlinear solve carries the record and the statistics (here G0's knee core with
    a persistent circuit), with the default initial guess and no continuation record."""
    res = solve(N.g0_design("iron_knee_axi"))
    nl = check_record(res)
    assert nl["converged"] and nl["initial_guess"] == "zero" and "continuation" not in nl, nl
    s = region_stats(res, "core")
    assert s["saturated_fraction"] > 0.0 and s["B_max_T"] > 1.5, s    # G0's entry saturates
    N.assert_not_marked(res.data)


# ====================================================================== 6. non-convergence through the command line
def test_not_converged_exit_status_and_status_file(tmp_path):
    """`axmp solve` writes the results, marks them, and exits with status 3; the summary (stdout and the status
    file) is ok, says not_converged with the reason, and lists the warnings with the reason first."""
    d = knee_sphere(max_iterations=1, continuation=N.no_continuation())
    status = tmp_path / "status.json"
    p = N.run_cli(["solve", N.write_doc(d, tmp_path / "d.json"), "-o", tmp_path / "run", "-v", "0",
                   "--status-file", status])
    assert p.returncode == 3, (p.returncode, p.stdout[-600:], p.stderr[-600:])
    out = json.loads(status.read_text())
    assert out["ok"] is True and out["status"] == "not_converged" and out["reason"] == "iteration_cap", out
    assert out["warnings"][0].startswith(N.NOT_CONVERGED_PREFIX.format(reason="iteration_cap")), out["warnings"]
    data = json.loads((tmp_path / "run" / "results.json").read_text())
    N.assert_marked_not_converged(data, "iteration_cap")
    assert data["static"]["nonlinear"]["reason"] == "iteration_cap"
    # a converged solve: exit 0 and none of the new summary keys
    p = N.run_cli(["solve", N.write_doc(knee_sphere(), tmp_path / "c.json"), "-o", tmp_path / "run_c", "-v", "0"])
    assert p.returncode == 0, p.stdout[-600:]
    out = json.loads((tmp_path / "run_c" / "axmp_status.json").read_text())
    assert out["ok"] is True and "status" not in out and "reason" not in out, out


def test_toroidal_secant_iteration_is_a_nonlinear_solve(tmp_path, solve):
    """The pointwise secant fixed point of iron in a static toroidal field (G0's entry, which needs at least two
    passes) capped at one pass: not converged with reason iteration_cap in its own record, results marked, exit 3;
    uncapped it records converged true."""
    d = N.g0_design("iron_toroidal_axi")
    ok = solve(d)
    sv = ok.data["static"]["toroidal"]["solver"]
    assert sv["converged"] is True and "reason" not in sv and sv["iron_secant_iterations"] >= 2, sv
    N.assert_not_marked(ok.data)
    capped = N.with_solver(d, max_iterations=1)
    res = solve(capped)
    sv = res.data["static"]["toroidal"]["solver"]
    assert sv["converged"] is False and sv["reason"] == "iteration_cap" and sv["iron_secant_iterations"] == 1, sv
    N.assert_marked_not_converged(res.data, "iteration_cap")
    p = N.run_cli(["solve", N.write_doc(capped, tmp_path / "t.json"), "-o", tmp_path / "run_t", "-v", "0"])
    assert p.returncode == 3, p.stdout[-600:]


def test_summary_names_the_status(solve):
    """Results.summary(): its first line says that the solve did not converge and why."""
    res = solve(knee_sphere(max_iterations=1, continuation=N.no_continuation()))
    first = res.summary().splitlines()[0]
    assert "not converged" in first.lower() and "iteration_cap" in first, first
    ok = solve(knee_sphere())
    assert "converged" not in ok.summary().splitlines()[0].lower()


# =================================================================================================== 7. docs
def test_documentation_names_the_solver_key_and_the_reasons():
    """The user documentation (design format, command line, Python API) documents the `solver` key, the results
    record and every reason string, and exit status 3; llms.txt names the key; the changelog's Unreleased section names
    exit status 3."""
    docs = "".join((N.ROOT / "docs" / f).read_text("utf-8") for f in ("design_format.md", "cli.md", "api.md"))
    for word in ("`solver`", "initial_guess", "newton_rtol", "max_iterations", "gauge_refresh", "continuation",
                 "static.nonlinear.reason", "directional_derivative_check", "gauge_bias_estimate",
                 "saturated_fraction", "not_converged", "exit status 3") + N.REASONS:
        assert word in docs, word
    assert "solver.static" in (N.ROOT / "llms.txt").read_text("utf-8")
    log = (N.ROOT / "CHANGELOG.md").read_text("utf-8")
    # the notes since 0.2.0: "Unreleased" (or, once released, "0.3.0 (date)") down to the 0.2.0 section
    m = re.search(r"^## (?:Unreleased|0\.3\.0\b[^\n]*)\n(.*?)(?=^## 0\.2\.0)", log, re.S | re.M)
    assert m, "CHANGELOG: no section for the notes since 0.2.0"
    assert re.search(r"exit status 3", m.group(1)), "CHANGELOG notes since 0.2.0"
